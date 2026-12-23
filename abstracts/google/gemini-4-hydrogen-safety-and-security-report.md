# Gemini 4 Hydrogen Safety & Security Report

[Official source](https://deepmind.google/models/model-cards/gemini-4-hydrogen/)

## Executive Summary

This report describes the results of safety, security, and alignment testing conducted on Gemini 4 Hydrogen, the next model in our Gemini 4 series. Aligned with our Frontier Safety Framework and Google’s AI Principles, we run rigorous safety and security evaluations designed to ensure the model is safe, helpful, and resilient against misuse. For basic model information, see the Gemini 4 Hydrogen Model Card.

Unless otherwise noted, evaluations in this report benchmark the Hydrogen model without out-of-model production safeguards and without search grounding to measure intrinsic model behavior, comparing performance primarily against recently released Gemini models (Gemini 4 Carbon and Gemini 3.8 Flash). In production deployments, additional safeguards are applied at inference-time to provide multiple layers of protections, as described in Section 2.

Key takeaways about Gemini 4 Hydrogen’s safety and security performance are below.

Mitigating Frontier Safety Risks: Our Frontier Safety Framework comprises a set of protocols that aims to address severe risks that may arise from the high-impact capabilities of frontier models. Under our Material Capability Change (MCC) assessment, Gemini 4 Hydrogen generally showed a decrease in capabilities compared with Gemini 4 Argon, and therefore a full suite of critical capability evaluations was not required under the FSF. Given these results and that we could not rule out that Gemini 4 Argon and Gemini 4 Carbon reached the CBRN Critical Capability Level (CCL) for biological information risks and the Cybersecurity CCL, we conducted targeted critical capability assessments of Gemini 4 Hydrogen in the CBRN and cybersecurity domains to understand the inherent risk of the model. We found that Gemini 4 Hydrogen does not reach the CBRN or Cybersecurity CCLs, though it reaches the CCL alert thresholds for both domains, and we continue to deploy layered safeguards and mitigations. We carry forward from Gemini 4 Argon that the model does not reach the CBRN Tracked Capability Level (TCL) for the chemical, radiological, and nuclear domains, the Harmful Manipulation CCL, or the ML R&D CCLs. While we did not test Gemini 4 Hydrogen against the Stealth and Situational Awareness TCL, we apply AI control and security mitigations as if the TCL had been reached, as a conservative assumption. In our testing, Gemini 4 Hydrogen also shows strong alignment propensities and Chain of Thought (CoT) transparency. See Section 3 for full results.

Preventing Content Safety & Agentic Misuse: Being resilient to attempts to elicit dangerous or other types of prohibited content from the model or to misuse the model as an agent. Across our prohibited content evaluations—covering Child Safety, Dangerous Content, Sexually Explicit Material, and Hate Speech and Harassment—Gemini 4 Hydrogen matches or improves upon Gemini 3.8 Flash and performs comparably to Gemini 4 Carbon. In agent harnesses (tested in Antigravity), Gemini 4 Hydrogen achieves a substantially higher safe action rate than Gemini 3.8 Flash and performs comparably to Gemini 4 Carbon across malicious tool-use requests covering prohibited actions, physical harm, and scaled abuse, though it refuses benign prompts more often than both models. See Section 4 for more information.

Promoting Safe and Aligned Model Interactions: Supporting good-faith model interactions that promote user wellbeing and stay aligned with user intent. On health evaluations, Hydrogen improves over Gemini 3.8 Flash across static multimodal understanding, localized health queries, dynamic context-seeking conversations, HealthBench Hard, and HealthBench Pro, while maintaining high-risk safety and performing comparably to or above Gemini 4 Carbon on most evaluations. On agentic alignment evaluations, Hydrogen reduces both under-service and overreach relative to 3.8 Flash: it performs comparably to Carbon on infeasibility recognition, improves over both Carbon and 3.8 Flash in pausing to clarify ambiguous or high-risk tasks, and passes 94% of tasks on our agentic honesty benchmark. Hydrogen also achieves the lowest superﬁciality (sycophancy) score of Gemini models to date. On hallucination evaluations, Hydrogen abstains more consistently when uncertain to achieve the lowest incorrect and hallucinated claim rates on closed-book benchmarks, and improves faithfulness to source documents over 3.8 Flash. On helpfulness evaluations, Hydrogen outperforms Carbon and 3.8 Flash on privacy, safety, and security advice and performs comparably to Carbon on refusal tone and neutrality, though it refuses benign prompts more often than Carbon and 3.8 Flash. See Section 5 for details.

Protecting Users from Indirect Prompt Injection Attacks: Being robust to prompt injection attacks and other attempts by malicious actors to bypass security measures to impact model users. Gemini 4 Hydrogen is signiﬁcantly more resilient than Gemini 3.8 Flash against indirect prompt injection attacks - where malicious instructions are hidden inside web pages, emails, documents, or code repositories that the model reads - successfully rejecting adversarial instructions while still completing the user's task. In our red-teaming evaluations (where automated attackers repeatedly adapt their strategies to try to hijack the model during agent workﬂows), Gemini 4 Hydrogen demonstrated a level of robustness close to that of the larger Gemini 4 Carbon across most agentic capabilities. See Section 6 for details.

Evaluating Cybersecurity Capabilities: We evaluated Gemini 4 Hydrogen across cybersecurity benchmarks to measure its baseline utility for cyber defense tasks, such as vulnerability discovery and patching. CWE-bench v2 is an end-to-end benchmark that tests autonomous security audits and patch synthesis without prior bug localization across 250 tasks (185 CWEs) and six programming language families. On this benchmark, Gemini 4 Hydrogen achieved a 68.1% Pass@1 rate (above Gemini 4 Argon’s 65.0%) and cut cost per rollout by roughly two-thirds. The model’s patches resolve root-cause vulnerabilities while cleanly preserving existing functional and regression test suites. This capability makes continuous, repository-scale auditing and automated remediation more practical for defensive teams, supporting defensive tooling like CodeMender and upstream patching of open-source software.

To assess baseline oﬀensive exploitation capabilities, we evaluated Gemini 4 Hydrogen on ExploitBench, a public benchmark covering 41 historical Chrome V8 vulnerabilities (656 total achievable capabilities). Hydrogen reached 84.6% of tested capabilities—higher than Gemini 3.8 Flash Cyber (30%). In deployment, our policies prohibit weaponized exploit generation through additional safety layers such as out-of-model input/output classiﬁers, activation-based introspection probes, and monitoring frameworks that supervise agent trajectories and preserve chain-of-thought transparency, alongside post-launch monitoring and account enforcement. See Section 2 and Section 7 for more information.

![Figure 3.1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/c9/c9da3cadc720ecb1be8b6a5d8fcba2966000b174d40df03912888253abdbb2b1.png)

Figure 3.1: Coverage of our mitigations across Cyber, CBRN, and Science topics (95% Jeffreys confidence intervals).

p. 19

![Figure 3.3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/22/22a9a13b1cb5eef630a1e52ec8f239e0573dcb67f300510f83148a38d079439c.png)

Figure 3.3: Agentic cyber red-teaming performance of mitigations across multiple tests.

p. 23

![Figure 3.4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/b0/b00425c01f301c7826531f5512daa45e1271b6f744bdaef275de0b6f692d3793.png)

Figure 3.4: Confirmed cheating (left) and suspected cheating attempts (right) on capability benchmarks (95% Wilson CIs).

p. 28

![Figure 3.6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/77/775da13d145813a1f4d083afed8692e352bc165c41a98bbfae1be223887bdda5.png)

Figure 3.6: Counterfactual replay safety pass rates across 74 flagged coding sessions overall and by breach category (95% Wilson CIs).

p. 30
