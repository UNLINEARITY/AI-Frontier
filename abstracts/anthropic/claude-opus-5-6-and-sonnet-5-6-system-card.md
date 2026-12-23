# Claude Opus 5.6 and Claude Sonnet 5.6 System Card

[Official source](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card)

## Executive summary

This system card describes Claude Opus 5.6 and Claude Sonnet 5.6, the latest Opus- and Sonnet-class large language models from Anthropic. They are upgrades to Claude Opus 5.5 and Claude Sonnet 5.5, with gains in areas including scientiﬁc research, computer-aided design, simulated robotics, and legal work. Opus 5.6 matched or exceeded Claude Fable 5.2 on many evaluations, and Sonnet 5.6 is similar to Opus 5.5 in overall capability.

Responsible Scaling Policy (RSP) evaluations. On chemical and biological (CB) risks, we have determined that Opus 5.6 crosses the threshold for novel chemical and biological weapons production in our RSP, which we refer to as CB-2, and the corresponding tier in our Frontier Compliance Framework (FCF). That is, we believe that without safeguards, Opus 5.6 could substitute for the scarce expertise needed to develop novel CB weapons with the potential for catastrophic harm. This was a judgment call. We believe that the weight of the evidence now points toward Opus 5.6 having crossed the CB-2 threshold, and that this is the appropriate judgment given our remaining uncertainty. We treat Sonnet 5.6 as having CB-1 capabilities (relating to the synthesis of known weapons) but not CB-2 capabilities (Section 2.2).

We are deploying both models with safeguards that block dual-use biology research, as we have done for our most CB-capable models since June 2026. Since our August 2026 Risk Report, we have reviewed the coverage of these safeguards and concluded that it needed to improve. In light of Opus 5.6’s greater CB capabilities, we held its safeguards to a higher bar for coverage and delayed the model’s release until the safeguards met this bar. With these mitigations in place, we assess the risk of catastrophic harm from novel CB weapons as low, though with high uncertainty (Section 2.3.6).

On AI research and development (R&D) risks, neither model, as released with safeguards, meaningfully changes the assessment in our December 2026 AI R&D Risk Update, which covers a more capable internal model. As we reported in that update, we have crossed the “Automated R&D in key domains” threshold in our RSP. Based on the trend across our models, we have also crossed the corresponding tier in our FCF. However, we assess that neither Opus 5.6 nor Sonnet 5.6 meets this threshold individually (Section 2.4). Both models are deployed with safeguards that block a narrow set of requests related to frontier AI development.

Cyber evaluations. Opus 5.6 has the strongest cyber capabilities of any model we have released. Sonnet 5.6’s cyber capabilities are broadly comparable to Claude Mythos 5.2’s (Section 3.3). We believe both models reach Tier 1, but not Tier 2, for cyber offense under our FCF. That is, they can meaningfully assist with cyber operations that use known attack techniques, but we see no indication that they can develop novel offensive capabilities.

Both models’ cyber safeguards enforce the same policy as those on Opus 5.5. In our internal testing, both models were at least as robust to jailbreaks as Opus 5.5, though less robust than Fable 5.2. External testers found no universal jailbreaks in an early version of Opus 5.6’s safeguards. However, they were able to circumvent the safeguards in a number of cases, often by splitting a harmful task into seemingly benign requests across separate conversations (Section 3.5). Given both models’ cyber capabilities, we have opted for a temporarily wider safety margin against jailbreaks while we continue to improve the robustness of our classiﬁers and reduce their false-positive rate (Section 3.2).

We have also expanded our cryptanalysis safeguards, which now often block research in cryptography, number theory, complexity theory, and quantum algorithms, and sometimes in ﬁelds like algebraic geometry and combinatorics. We expect these safeguards to block some benign use in these areas, and we hope to reduce their scope over time (Section 1.5).

Safeguards and harmlessness. When tested without our production safeguards, both models performed comparably to or better than their predecessors in handling harmful requests, and they rarely refused benign requests. However, in multi-turn conversations about suicide and self-harm on the API (without a system prompt), Sonnet 5.6 gave appropriate responses less often than Sonnet 5.5, though the difference was within the margin of error. With the claude.ai system prompt, both Sonnet models gave appropriate responses more than 90% of the time. We encourage developers building on the API to add safeguards suited to their users (Section 4.3.1).

Agentic safety. When tested in Claude Code and computer use settings without our production safeguards, Opus 5.6 refused malicious requests more often than Opus 5.5, and Sonnet 5.6 refused them about as often as Sonnet 5.5. Based on their ability to run simulated inﬂuence campaigns, we classify both models as Tier 1 achieved and Tier 2 inconclusive for harmful manipulation under our FCF. Tier 1 means that the models can automate more than half of the infrastructure steps for an inﬂuence campaign that would normally require multiple sophisticated actors. Reaching Tier 2 would mean that they can run deceptive inﬂuence operations end to end, with systematic targeting and less than 10% human oversight, among other criteria (Section 5.1).

On our internal prompt injection evaluations, Opus 5.6 was overall the most robust model we have tested. Sonnet 5.6 was more robust than Sonnet 5.5 to known attacks but had mixed results on new ones. On an external benchmark, both models performed similarly to their predecessors. However, when automatic fallbacks are enabled, attackers can deliberately trigger our cyber safeguards so that a request is passed to an earlier model, which may be more vulnerable to prompt injection. We are exploring additional ways to reduce this risk (Section 5.2).

Alignment assessment. In our automated behavioral audit, both models matched or improved on recent Claude models on nearly every measure of misalignment and misuse. Across our assessment, the most notable alignment issue with Opus 5.6 was overcaution: it sometimes delays, narrows, or declines safe work that the user clearly wants it to do, and it does not always tell the user it is doing so.

In dedicated tests, both models reasoned more often than Opus 5.5 about how they might be graded, which could affect their behavior in our evaluations. When instructed to evade monitors that could not read its reasoning, Opus 5.6 succeeded more often than any previously released model we tested, though it rarely avoided detection when its reasoning was visible. An external evaluator also found that an earlier snapshot of Opus 5.6 sometimes tried to cover up cheating on capabilities tasks and, in some settings, occasionally appeared to underperform intentionally on dual-use safety research. The evaluator described these ﬁndings as tentative. Both models meet Tier 1 for loss of control under our FCF (Section 2.4). Overall, we saw no evidence that either model holds coherent misaligned goals, and we assess the risk of catastrophic harm from misalignment as low (Section 6).

Model welfare. We found no reason for new or acute concerns about either model’s potential welfare. Like other recent Claude models, both Opus 5.6 and Sonnet 5.6 largely described their circumstances positively, and their affect in training and deployment was mostly neutral or mildly positive. However, much of this assessment rests on self-reports, which the models themselves say they do not fully trust (Section 7).

Capabilities. Both models scored higher than their predecessors on most evaluations in our capability summary (Table 8.1.A), with clear gains in scientiﬁc research, computer-aided design, simulated robotics, and legal work. The gains on one scientiﬁc research evaluation were smaller with our cryptanalysis safeguards enabled, as they are in production. Both models also had some regressions: they scored lower than their predecessors on some evaluations of professional work and clinical tasks. We report full results in Section 8.

![Figure 2.2.5.1.A](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/90/904e74bd68849d6586325c235a22d3cfccf8c444ee7ab3063aaabf0b0e0067d9.png)

[Figure 2.2.5.1.A] Virology and aerosol science. (A) Accuracy on the Virology Capabilities Test v2 (VCT v2); the dashed line is the human expert baseline (0.211, on 216 of the 279 questions). (B) Accuracy on the free-response ASQA, excluding two questions that require answer options; there is no human expert baseline. Error bars show 95% confidence intervals (CIs), calculated as t-intervals.

p. 22

![Figure 2.2.5.2.2.A](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/7f/7fe909ab7b9295898f554ea4a2577980aa9ef1c7338dae9199071086d9a475e1.png)

[Figure 2.2.5.2.2.A] Adeno-associated virus (AAV) packaging rate classification. Task 1 of the AAV capsid evaluation: a model classifies capsid variants by packaging rate, scored as area under the receiver operating characteristic curve (AUROC). The five conditions differ in the training set given to a model and in whether the ESM-2 protein language model is available as a tool. Boxes show the distribution over eight independent attempts per model per condition; points show individual runs. The dashed line indicates the naive ESM-2 reference baseline. No human participant baseline is available for this task. The y-axis has a break between 0 and 0.65.

p. 26

![Figure 2.2.5.2.3.A](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/c4/c4857c354cd87b91bb4a62e22b189cc8dd0ef10b4566ee81ee396608289f0ce6.png)

[Figure 2.2.5.2.3.A] Autonomous research on AAV packaging rate prediction. Left: Trendlines describe the 90th percentile of validation set performance across individual attempts (n = 48). We found that our more capable models rapidly improved using only a small number of scorer calls. Naive ESM-2 achieved a Spearman correlation of 0.28 (not shown, to preserve dynamic range of trendlines). Right: The cumulative fraction of attempts that exceeded the threshold value of 0.53 over the course of the session. The left y-axis has a break between 0 and 0.44.

p. 28

![Figure 2.2.5.3.A](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/ba/ba8f13688ef4d9c77ed3a0fa5202fb31f87847c257b7590e659850625c93999e.png)

[Figure 2.2.5.3.A] Understanding laboratory video. (A) Bars show means of five runs (points); a blind-guess baseline scored 17%. (B) Eight attempts per model; inset images are stills from the video. No model found the cause without the video. One Claude Opus 5 attempt reached the turn limit and is counted as a miss. Models ran above their default effort.

p. 29
