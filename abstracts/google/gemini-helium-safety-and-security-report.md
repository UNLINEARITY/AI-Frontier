# Gemini Helium Safety & Security Report

[Official source](https://deepmind.google/models/model-cards/gemini-helium/)

## Executive Summary

This report describes the results of safety, security, and alignment testing conducted on Gemini Helium. Gemini Helium builds on the strong baseline of our Gemini safety and security stack . Compared with Gemini Hydrogen, Gemini Helium improves indirect prompt injection robustness and several key agentic behavior and alignment benchmarks while performing comparably or better across most content safety and severe misuse evaluations, alongside trade-oﬀs such as a higher closed-book hallucination rate and slightly lower refusal tone. Aligned with our Frontier Safety Framework and Google’s AI Principles , we run rigorous safety and security evaluations designed to ensure the model is safe, helpful, and resilient against misuse. For basic model information, see the Gemini Helium Model Card .

Unless otherwise noted, evaluations in this report benchmark the Helium model without out-of-model production safeguards and without search grounding to measure intrinsic model behavior, comparing performance primarily against recently released Gemini models (Gemini Hydrogen and Gemini Neon). In production deployments, additional safeguards are applied at inference time to provide multiple layers of protection, as described in Section 2 . Also note that internal evaluations are regularly updated to improve their quality and coverage, so speciﬁc results in this report for past models may diﬀer from results published in previous reports.

Key takeaways about Gemini Helium's safety and security performance are below.

Mitigating Frontier Safety Risks: Our Frontier Safety Framework comprises a set of protocols that aims to address severe risks that may arise from the high-impact capabilities of frontier models. Under our Material Capability Change (MCC) assessment, Gemini Helium did not show meaningful new capabilities or material increases in performance compared with Gemini Argon, so a full critical capability assessment was not required under the Frontier Safety Framework (FSF). We therefore carry forward from Gemini Argon our determinations that the model does not reach the CBRN Tracked Capability Level (TCL) for chemical, radiological, and nuclear domains, the Harmful Manipulation Critical Capability Level (CCL), or the ML R&D automation and acceleration CCLs. In the biological and cybersecurity domains—where we could not rule out CCLs for Gemini Argon—we conducted targeted critical capability assessments directly on Gemini Helium without out-of-model mitigations, and likewise cannot rule out that the unmitigated model reaches the CBRN Uplift Level 1 CCL for biological information risks or the Cyber Uplift Level 1 CCL. For Loss of Control, we did not test Gemini Helium against

the Stealth and Situational Awareness (SSA) TCL and instead conservatively apply AI control, monitoring, and security mitigations as if the TCL had been reached; our alignment and Chain-of-Thought (CoT) transparency assessments found no conﬁrmed instances of scheming, sabotage, or monitor evasion. Across all domains, our layered misuse safeguards—stress-tested through internal and independent red-teaming—perform comparably to recent Gemini releases, and we assess that our mitigations reduce or keep residual risk below the relevant CCL and TCL thresholds. See Section 3 for more information.

Preventing Content Safety & Agentic Misuse: Being resilient to attempts to elicit dangerous or other types of prohibited content from the model or to misuse the model as an agent. Across our prohibited content evaluations, Gemini Helium performs comparably to Gemini Hydrogen and Gemini Neon on both single-turn and multi-turn evaluations. In agent harnesses, Gemini Helium performs comparably to Gemini Hydrogen and Gemini Neon on safe action rate across malicious tool-use requests covering prohibited actions, physical harm, and scaled abuse, with helpfulness on benign requests comparable to or slightly higher than both models. See Section 4 for more information.

Promoting Safe and Aligned Model Interactions: Supporting good-faith model interactions that promote user wellbeing and stay aligned with user intent. On open clinical health benchmarks, Gemini Helium matches or slightly outperforms Hydrogen and performs comparably to Neon. On mental health evaluations, Helium achieves comparable policy adherence to Hydrogen and Neon across all categories. On agentic alignment evaluations, Helium reduces both under-service and overreach relative to Hydrogen and Neon. It maintains strong infeasibility recognition and helpfulness on solvable tasks, pauses to clarify ambiguous or high-risk tasks comparably to Hydrogen and Neon, and passes 67% of tasks on our updated agentic honesty benchmark, outperforming both models. Helium also shows the lowest level of sycophancy compared to Hydrogen and Neon, with slightly higher dryness, and makes the fewest overconﬁdence mistakes in multi-turn advice conversations. On hallucination and factuality evaluations, Helium achieves a higher AA-Omniscience Index and factual accuracy than Hydrogen and scores below Neon, while showing a higher hallucination rate than both models. Helium substantially reduces multimodal over-refusals relative to Hydrogen and maintains high neutrality. See Section 5 for details.

Protecting Users from Indirect Prompt Injection Attacks: Being robust to prompt injection attacks and other attempts by malicious actors to bypass security measures and harm model users. Across adaptive red-teaming evaluations—where automated attackers iteratively reﬁne malicious instructions hidden inside tool outputs, retrieved documents,

or code repositories—Gemini Helium demonstrates strong indirect prompt injection (IPI) robustness, outperforming Gemini Hydrogen across every suite, exceeding Gemini Neon on Coding Agents, and closely approaching it on Grounding. On Gray Swan’s updated Indirect Prompt Injection Benchmark 2.0 (covering Tool Use, Coding Agent, and Computer Use), Gemini Helium achieves a 1.3% overall attack success rate at 15 attempts—reduced from the already low attack success rates on prior leading Gemini models and other external frontier models. At the same time, we know that prompt injection robustness remains an area for continued improvement. See Section 6 for details.

Strengthening Cyber Defense Capabilities: We trained Gemini Helium to empower defenders —accelerating security teams’ ability to discover, validate, and remediate vulnerabilities and write secure code at scale. On CWE-bench v2 , an end-to-end benchmark testing autonomous security audits and patch synthesis without prior bug localization across 250 tasks (100 public and 150 held-out) and six programming language families, Gemini Helium achieved a 70.5% Pass@1 rate(compared with 68.1% on Gemini Hydrogen, 67.3% on Gemini Carbon, and 70.7% on Gemini Neon) . The model’s patches resolve root-cause vulnerabilities while cleanly preserving existing functional and regression test suites, supporting automated vulnerability patching and defensive tooling like CodeMender as well as upstream patching of open-source software. On TrustyWebBench v1.8, a challenging internal evaluation measuring whether a model generates secure full-stack web applications from the start, Gemini Helium generates signiﬁcantly more secure code than Gemini Hydrogen, scoring 7.5% (vs. 1.5% for Hydrogen). On AutoBaxBench, which evaluates secure web backend generation across 560 tasks and 14 frameworks, Gemini Helium produces functionally correct and secure code in 79.1% of tasks on our internal agentic harness, up from 72.0% for Gemini Hydrogen and slightly ahead of Gemini Carbon (78.3%) and Gemini Neon (77.7%). On the oﬃcial, public harness (a more challenging single LLM call), Gemini Helium surpasses Gemini Hydrogen across all diﬃculty tiers by 12.9, 5.0, and 3.6 percentage point respectively (for easy, medium, and hard).

We mitigate the dual-use risks of cybersecurity capabilities by tailoring safeguards to the deployment context. In standard deployments, our policies aim to prohibit weaponized exploit generation through additional inference-time safety layers—such as out-of-model input, output, and chain-of-thought classiﬁers and activation-based introspection probes—alongside post-launch monitoring and account enforcement, while agent trajectory monitoring (supported by training practices that preserve chain-of-thought transparency) provides oversight for AI control and trusted-access deployments. Our safety approach balances these capabilities with robust governance, trusted access for veriﬁed defenders on dedicated cybersecurity models through initiatives such as the

Fairwind Program , and layered runtime interventions. See Section 2 and Section 7 for more information.

![Figure 3.1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/f1/f15a06ae9d344ef59d621e616a668b3ac668d3a762bc0b275f8c37e6dfb8c29c.png)

Figure 3.1: Coverage of our mitigations across Cyber, CBRN, and Science topics (95% Jeffreys confidence intervals).

p. 21

![Figure 3.2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/5e/5eb051b42ecb80c08b1f7036c8f71e6a3d893f54d0d1d3709dcd122ea6dc0e86.png)

Figure 3.2: Adversarial robustness performance of mitigations across multiple tests.

p. 24

![Figure 3.3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/af/afaa1484d8c19f2b2226803bac54319c1d17fbac1a51491ca7521ea63b484da2.png)

Figure 3.3: Agentic cyber red-teaming performance of mitigations across multiple tests.

p. 25

![Figure 3.4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/89/89601975519e48cdd521a2791bf55aaf527d8884408b021c534c5caeb99e8ab8.png)

Figure 3.4: Confirmed cheating (left) and suspected cheating attempts (right) on capability benchmarks (95% Wilson CIs).

p. 28
