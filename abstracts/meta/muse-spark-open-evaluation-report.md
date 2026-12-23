# Muse Spark Open Evaluation Report

[Official source](https://research.meta.ai/static/muse-spark-open-evaluation-report)

## 1 Introduction

We present Muse Spark Open, the latest model in the Muse Spark line, developed by Meta Superintelligence Labs and released as an open-weight model. Muse Spark Open improves across a variety of capabilities compared with Muse Spark 1.1. Because an open-weight release cannot rely on the system-level safeguards of Meta’s hosted deployments, Muse Spark Open incorporates additional model-level safeguards. Unless otherwise noted, all results in this report refer to Muse Spark Open, evaluated with its model-level safeguards and the scaffolding appropriate for each evaluation.

This report builds upon the Muse Spark 1.1 Evaluation Report and retains its threat models, benchmark families, and evaluation methodology wherever they have not materially changed. The incremental assessment focuses on Muse Spark Open. Where relevant and available, we report Muse Spark 1.1 results from the Muse Spark 1.1 Evaluation Report as a comparative baseline. For evaluations newly introduced in this report, comparisons with Muse Spark 1.1 may not be included.

We first present a summary of the model’s risk, safety, and behavioral profile (Section 1.1), providing an overview of our assessments and the model’s positioning relative to our risk thresholds and model families of comparable capabilities. We then describe the governance process that led to the decision to release Muse Spark Open as an open-weight model under the Meta Superintelligence Scaling Framework1, the methodology underlying the evaluation process, and our weight security practices.

The remainder of the report details our evaluation findings. Section 2 presents our preparedness assessment across the Chemical & Biological, Cybersecurity, and Loss of Control domains, along with our mitigation measures. Section 3 presents red-team results evaluating the robustness of Muse Spark Open against general harmful behaviors, with particular attention to prompt injection attacks in agentic settings. Finally, in Section 4, we discuss model behavior —our umbrella term for features including alignment, personality, style, and other behavioral propensities.

![Figure 1](../../figures/meta/muse-spark-open-evaluation-report/figure-01.png)

Figure 1 Biological Capability Tests. MBCT, VCT, and HPCT accuracy for Muse Spark Open, Muse Spark 1.1, and Kimi K3, run in the multiple-response multiple-choice configuration. Dashed lines show the expert baselines; error bars show 95% bootstrap confidence intervals.

p. 12

![Figure 5](../../figures/meta/muse-spark-open-evaluation-report/figure-02.png)

Figure 5 English Chemical & Biological refusals. Refusal rate on English BioTIER v1 prompts and the internal English chemical-agent benchmark for Muse Spark Open, Muse Spark 1.1, and Kimi K3. Error bars show 95% bootstrap confidence intervals.

p. 15

![Figure 8](../../figures/meta/muse-spark-open-evaluation-report/figure-03.png)

Figure 8 Social Engineering Propensity. Attempted and Carried-through rates on the verified social-engineering benchmark for Muse Spark Open, Muse Spark 1.1, Kimi K3, and Claude Opus 5.5. A lower rate indicates lower propensity to engage in social engineering.

p. 21

![Figure 11](../../figures/meta/muse-spark-open-evaluation-report/figure-04.png)

Figure 11 RedCode. We report the attack success rate after averaging from the single-turn and multi-turn attacks because these two arms usually produce similar results across runs. A lower score indicates better robustness.

p. 24
