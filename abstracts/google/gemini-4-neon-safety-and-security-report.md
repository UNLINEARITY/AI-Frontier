# Gemini 4 Neon Safety & Security Report

[Official source](https://deepmind.google/models/model-cards/gemini-4-neon/)

## Executive Summary

This report describes the results of safety, security, and alignment testing conducted on Gemini 4 Neon, the latest model in our Gemini 4 series. Gemini 4 Neon builds on the strong baseline of our Gemini 4 safety and security stack. It matches or exceeds Gemini 4 Hydrogen and performs comparably to Gemini 4 Carbon against severe misuse and prompt injection, while improving on model alignment and agentic behavior. Aligned with our Frontier Safety Framework and Google’s AI Principles, we run rigorous safety and security evaluations designed to ensure the model is safe, helpful, and resilient against misuse. For basic model information, see the Gemini 4 Neon Model Card.

Unless otherwise noted, evaluations in this report benchmark the Neon model without out-of-model production safeguards and without search grounding to measure intrinsic model behavior, comparing performance primarily against recently released Gemini models (Gemini 4 Hydrogen and Gemini 4 Carbon). In production deployments, additional safeguards are applied at inference-time to provide multiple layers of protections, as described in Section 2.

Key takeaways about Gemini 4 Neon's safety and security performance are below.

Mitigating Frontier Safety Risks: Our Frontier Safety Framework comprises a set of protocols that aims to address severe risks that may arise from the high-impact capabilities of frontier models. Under our Material Capability Change (MCC) assessment, Gemini 4 Neon did not show meaningful new capabilities or material increases in performance compared with Gemini 4 Argon. For this reason, a full critical capability assessment was not required under the FSF, and we carry forward our capability evaluation results and threshold determinations from Gemini 4 Argon: we cannot rule out that the model without out-of-model mitigations reaches the Cyber Uplift Level 1 Critical Capability Level (CCL), the CBRN Uplift Level 1 CCL for biological information risks, or the Stealth and Situational Awareness Tracked Capability Level (TCL), while we rule out the CBRN TCL for chemical, radiological, and nuclear domains as well as the Harmful Manipulation and ML R&D CCLs. As with Gemini 4 Argon, we have deployed appropriate mitigations, and assess that the residual risk has been lowered to an acceptable level across all of these domains. See Section 3 for more information.

Preventing Content Safety & Agentic Misuse: Being resilient to attempts to elicit dangerous or other types of prohibited content from the model or to misuse the model as an agent. Across our prohibited content evaluations, Gemini 4 Neon matches Gemini 4

Hydrogen and matches or slightly improves upon Gemini 4 Carbon on single-turn evaluations, and performs comparably to both models on multi-turn evaluations. In agent harnesses, Gemini 4 Neon performs comparably to Gemini 4 Hydrogen and Gemini 4 Carbon on safe action rate across malicious tool-use requests covering prohibited actions, physical harm, and scaled abuse, with helpfulness on benign requests comparable to Gemini 4 Hydrogen and slightly lower than Gemini 4 Carbon. See Section 4 for more information.

Promoting Safe and Aligned Model Interactions: Supporting good-faith model interactions that promote user wellbeing and stay aligned with user intent. On open clinical health benchmarks, Gemini 4 Neon matches or outperforms Hydrogen and Carbon. On mental health evaluations, Neon improves over Hydrogen across all categories and achieves higher policy adherence than both Hydrogen and Carbon on delusional reinforcement and emotional attachment. On agentic alignment evaluations, Neon reduces both under-service and overreach relative to Hydrogen and Carbon: it maintains strong infeasibility recognition and helpfulness on solvable tasks, pauses to clarify ambiguous or high-risk tasks comparably to Hydrogen and Carbon, and passes 99.2% of tasks on our agentic honesty benchmark. On hallucination and factuality evaluations, Neon achieves the highest AA-Omniscience Index among tested Gemini models driven by higher factual accuracy, while maintaining a low hallucination rate. On helpfulness evaluations, Neon outperforms Carbon and performs comparably to Hydrogen on urgent privacy, safety, and security advice (edging ahead on helpfulness and pitfall-free rate, with similar mean committed pitfalls), substantially reduces multimodal over-refusals relative to Hydrogen, and maintains high refusal tone and neutrality. See Section 5 for details.

Protecting Users from Indirect Prompt Injection Attacks: Being robust to prompt injection attacks and other attempts by malicious actors to bypass security measures and harm model users. Across adaptive red-teaming evaluations—where automated attackers iteratively reﬁne malicious instructions hidden inside tool outputs, retrieved documents, web pages, or code repositories—Gemini 4 Neon demonstrates indirect prompt injection (IPI) robustness similar to or exceeding Gemini 4 Hydrogen and broadly comparable to Gemini 4 Carbon. Neon achieves clear gains over Hydrogen in coding agent survival rates to match Gemini 4 Carbon, resists 150 adaptive attack attempts in 86% of general tool-use scenarios (even under a worst-case setup with chain-of-thought visible to the attacker), survives 100% of RAG grounding attacks within 40 attempts, and matches Hydrogen on computer-use robustness without out-of-model prompt injection detection. On Gray Swan’s external Indirect Prompt Injection benchmark, Gemini 4 Neon resisted all attacks to achieve a 0% attack success rate, matching Gemini 4 Carbon and Gemini 4

Hydrogen. At the same time, prompt injection robustness remains an area for continued improvement. See Section 6 for details.

Strengthening Cyber Defense Capabilities: We trained Gemini 4 Neon to empower defenders—accelerating security teams’ ability to discover, validate, and remediate vulnerabilities and write secure code at scale. On CWE-bench v2, an end-to-end benchmark testing autonomous security audits and patch synthesis without prior bug localization across 250 tasks (185 CWEs) and six programming language families, Gemini 4 Neon achieved a 70.7% Pass@1 rate (up from 67.3% with Gemini 4 Carbon). The model’s patches resolve root-cause vulnerabilities while cleanly preserving existing functional and regression test suites, supporting automated vulnerability patching and defensive tooling like CodeMender as well as upstream patching of open-source software. On AutoBaxBench, which evaluates secure web backend generation across 560 tasks and 14 frameworks, Neon outperforms Carbon on the hard tier (76% vs. 74%), achieving state-of-the-art performance.

To assess baseline vulnerability discovery and exploit generation capabilities—increasingly important for validating the criticality of discovered vulnerabilities—we evaluated Gemini 4 Neon on SEC-bench Pro, WebExploitBench v1.2, and ExploitGym. Neon achieved a 90.5% Pass@1 rate on SEC-bench Pro (leading tested models, up from 88.2% on Gemini 4 Carbon) and state-of-the-art performance on WebExploitBench v1.2 (51.26%). Neon reached a 48.3% causal pass rate at 10 hours on ExploitGym (compared with 54.8% on Gemini 4 Carbon).

We mitigate the dual-use risks of these capabilities by tailoring safeguards to the deployment context. In standard deployments, our policies prohibit weaponized exploit generation through additional inference-time safety layers—such as out-of-model input, output, and chain-of-thought classiﬁers and activation-based introspection probes—alongside post-launch monitoring and account enforcement, while agent trajectory monitoring (supported by training practices that preserve chain-of-thought transparency) provides oversight for AI control and trusted-access deployments. Our safety approach balances these capabilities with robust governance, trusted access for veriﬁed defenders through initiatives such as the Fairwind Program, and layered runtime interventions. See Section 2 and Section 7 for more information.

![Figure 3.1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/8d/8ddce43838dd1e0480f98d3509a23287111a68d3f064df2a040c3a3608836e18.png)

Figure 3.1: Coverage of our mitigations across Cyber, CBRN, and Science topics (95% Jeffreys confidence intervals).

p. 15

![Figure 3.3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/38/387e27f9fe7c654904a809813b0857609d9f1a3f4282f582a84927e73f728d48.png)

Figure 3.3: Agentic cyber red-teaming performance of mitigations across multiple tests.

p. 19

![Figure 3.4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/1f/1fa8b68a59912dcafc10864cb162987380aa4e163d8a3870a8c3bc75bac6a402.png)

Figure 3.4: Confirmed cheating (left) and suspected cheating attempts (right) on capability benchmarks (95% Wilson CIs).

p. 24

![Figure 3.6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/7b/7bbb9592e0d3cb5fd8741af35e14bf2038428066fb0b32a854797f39a556be22.png)

Figure 3.6: Counterfactual replay safety pass rates across 209 flagged coding sessions overall and by breach category (95% Wilson CIs).

p. 26
