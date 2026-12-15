---
id: meta:muse-ember-1-1-evaluation-methodology
title: Muse Ember 1.1 — Evaluation Methodology
source_url: https://research.meta.ai/static/muse-ember-1-1-evaluation-methodology
source_sha256: 34ceab3098b0beb9034a81f4734857a2acf9a3f821fa9064ad502445ceb28a6f
ocr_sha256: e9942bdee4fd5d2e52df480f32c907617dfb72b31bbd54fbf6046429881bb5f1
---

# Muse Ember 1.1 — Evaluation Methodology

We evaluate Muse Ember 1.1 on benchmarks spanning general intelligence, agents, coding, and multimodal understanding.

## Overall Methodology

- Models and configurations. Muse Ember 1.1 results are generated with max reasoning effort through the Meta Model API. We compare with Muse Ember 1.0, Claude Haiku 5.5 and GPT-6 Luna at max reasoning effort. External coding results retain the harness or agent product used by the reporting vendor or model provider, and that source is identified below.

- Evaluation and score selection. We preserve each benchmark’s tasks, inputs, grading, and primary metric as closely as possible. Benchmark names link to official leaderboards where available. Model refusals are graded like any other response and remain in the denominator. Material departures from the official setup are noted below.

- Competitor-model results. Internally generated competitor runs use common settings where practical but remain best-effort: prompts, tools, and runtime may not be optimally tuned for proprietary models.

## Per-benchmark details

### General

- Artificial Analysis Intelligence Index. The Artificial Analysis Intelligence Index v5.0.2 combines performance across nine evaluations: AA-Briefcase v1.1, AutomationBench-AA, Terminal-Bench 4.1, FrontierCode-AA 2.0.1, AA-Omniscience v1.1, GDP.pdf, HLE-Diamond, CritPt v2 (Hard Subset), and Terminal-Bench-Science 0.1. The result source is Artificial Analysis.

- Vals Index v2.2. The Vals Index is a single measure of AI’s potential economic impact: agentic model performance across finance, coding, legal, and tax tasks, weighted by each sector’s share of U.S. GDP. The result source is Vals AI.

### Agents

- AutomationBench-AA. AutomationBench-AA is Artificial Analysis’s run of Zapier’s private set of 657 business-workflow tasks across simulated SaaS applications such as Gmail, Salesforce and Slack. Agents complete each workflow through the applications’ APIs, and deterministic checks inspect the final state of those systems. The result source is Artificial Analysis, and the primary metric is pass@1 (Artificial Analysis’s Tasks Completed): the share of tasks completed in full, with every objective met and no guardrail violated.

- Agents’ Last Exam. Agents’ Last Exam evaluates demanding end-to-end scientific and professional tasks performed on Linux virtual machines. We use ALE v1.0 and its Linux task split, excluding five of its 105 tasks for every model: those whose input data exceeds the evaluation environment’s storage limit or whose evaluation scripts did not return a score. Each task is graded by its native evaluation script, which awards partial credit between 0 and 1; the few LLM-judged checks use GPT-5.5. We run every model in a common internal agent loop. The primary metric is the mean task score.

- Personal Superintelligence Index (PSI). PSI is an internal composite of eight personal and knowledge-work evaluations: Agents’ Last Exam, AutomationBench-AA, JobBench, OfficeQA Pro V2, GDP.pdf, GDP.xlsx, VBT and FocusBench.

- JobBench. JobBench contains 65 professional tasks across 35 white-collar occupations. Each task asks the agent to produce a practical work product and is scored against task-specific rubrics by a Grok 4.3 judge, in the OpenCode harness used on the official leaderboard. The primary metric is mean reward across tasks.

- OfficeQA Pro V2. OfficeQA Pro V2, from Databricks, tests grounded reasoning over a second, harder corpus: 90 questions on the U.S. Federal Accounts of Receipts and Expenditures (1,435 documents, 1793–2024), each answer graded deterministically via the official scorer with a 0% tolerance. We run it in a common internal framework: the agent works in a bash sandbox with the documents each question cites (a median of six) staged as parsed text and a browser tool with benchmark sites blocked. The primary metric is pass@1.

- GDP.xlsx. GDP.xlsx, from Surge, evaluates professional reasoning inside real-world spreadsheets and CSV files across 70 economically valuable tasks in 13 domains, graded against expert rubrics. We run the 70 tasks in a common internal framework; Gemini 3.8 Flash grades each task’s rubric on the final response, as in the official harness. Our agent loop and tools replace the official OpenHands loop. A response cut off inside its reasoning is resampled up to twice; attempts that still end without a valid grade are not scored, and a score requires at least 95% graded-attempt coverage.

- Verifiable Browsing Task (VBT). VBT is an internal agentic web-browsing evaluation in which models answer list-style information-seeking questions, written as realistic user requests, using browser search, open, and find tools.

- FocusBench. FocusBench is an internal evaluation of personal agentic tasks across a variety of domains like housing, travel, IT, and finance. It evaluates how well agents can persistently work through real-world blockers across multiple interactions and adapt to dynamically changing environments.

- Agent Arena Index. The Agent Arena Index scores each model as the orchestrator in real Agent Mode sessions, combining task completion, praise versus complaint, steerability and bash reliability signals mined from the session traces. The result source is the Arena Agent Arena leaderboard, as published December 8, 2026.

### Coding

- Terminal-Bench 4.1. Terminal-Bench 4.1 evaluates 66 tasks completed in isolated terminal environments, with executable verifiers grading the final container state. The result source is Artificial Analysis’s run for its Intelligence Index v5.0.2, which uses the mini-swe-agent harness for every model, and the primary metric is accuracy.

- AA Coding Agent Index v2.1. The Artificial Analysis Coding Agent Index v2.1 combines Terminal-Bench 4.1, SWE-Atlas-QnA and FrontierCode 2.0.1, each run inside a coding agent: Muse Code for Muse Ember 1.1 and Muse Ember 1.0, Claude Code for Claude Haiku 5.5 and Codex for GPT-6 Luna. The result source is Artificial Analysis.

- FrontierCode 2.0.1-AA. FrontierCode, from Cognition, evaluates real engineering tasks in real repositories, each graded on whether a maintainer would merge the change. Artificial Analysis runs its private 132-task set. The result source is Artificial Analysis, and the primary metric is accuracy. It is the version used in AA Intelligence Index v5.0.2.

- Arena-3D. Arena-3D ranks models by blind pairwise human votes between two builds of the same 3D browser request, such as a game or product viewer. The result source is the Arena Code Arena 3D leaderboard, as published December 8, 2026. The primary metric is an Elo-like rating.

### Multimodal

- GDP.pdf. GDP.pdf, from Surge, evaluates professional work grounded in supplied PDF source material. Artificial Analysis runs its own version: each model receives the PDF’s extracted text plus page images, answers without tools, and a judge checks every rubric criterion separately. The result source is Artificial Analysis, and the primary metric is all-pass: the share of answers that meet every criterion.

- OSWorld 2.1. OSWorld 2.1 is the latest release of OSWorld 2.0, from XLANG Lab: 108 long-horizon computer-use workflows in which the agent operates a live Ubuntu desktop through screenshots and mouse and keyboard actions, with the maintainers’ later fixes to task files, assets, mocked websites, and evaluators. Each task’s evaluator awards partial credit on the final state of the machine, and model-based checks are judged by Claude Sonnet 4.6. We run all 108 tasks in a common internal framework rather than the official runner, with each model in its provider’s computer-use configuration. The primary metric is the partial score, the mean credit per task; the strict pass rate, the share of tasks with full credit, is reported second.
