---
id: google:gemini-3-1-pro-model-card
title: Gemini 3.1 Pro Model Card
source_url: https://deepmind.google/models/model-cards/gemini-3-1-pro/
source_sha256: 70bcda79a248255d2c858600cb1fecae9ea30278c942684754df0bca71ca8315
ocr_sha256: 1fc237bc9235e8f75d726abfbfb0b4df3fc0c7dd8746b9af25b23c47e7c8e594
---

# Gemini 3.1 Pro Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time-to-time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: February 2026

## Model Information

Description: Gemini 3.1 Pro is the next iteration in the Gemini 3 series of models, a suite of highly capable, natively multimodal reasoning models. As of this model card's date of publication, Gemini 3.1 Pro is Google's most advanced model for complex tasks. Gemini 3.1 Pro can comprehend vast datasets and challenging problems from massively multimodal information sources, including text, audio, images, video, and entire code repositories.

Model dependencies: Gemini 3.1 Pro is based on Gemini 3 Pro.

Inputs: Text strings (e.g., a question, a prompt, document(s) to be summarized), images, audio, and video files, with a token context window of up to 1M.

Outputs: Text, with a 64K token output.

Architecture: Gemini 3.1 Pro is based on Gemini 3 Pro. For more information about the model architecture for Gemini 3.1 Pro, see the Gemini 3 Pro model card.

## Model Data

Training Dataset: Gemini 3.1 Pro is based on Gemini 3 Pro. For more information about the training dataset for Gemini 3.1 Pro, see the Gemini 3 Pro model card.

Training Data Processing: For more information about the training data processing for Gemini 3.1 Pro, see the Gemini 3 Pro model card.

## Implementation and Sustainability

Hardware: Gemini 3.1 Pro is based on Gemini 3 Pro. For more information about the hardware for Gemini 3.1 Pro and our continued commitment to operate sustainably, see the Gemini 3 Pro model card.

Software: Gemini 3.1 Pro is based on Gemini 3 Pro. For more information about the software for Gemini 3.1 Pro, see the Gemini 3 Pro model card.

## Distribution

Gemini 3.1 Pro is distributed in the following channels; respective documentation shared in line:

Gemini App

- Google Cloud / Vertex AI

- Google AI Studio

Gemini API

- Google Antigravity

- Gemini Enterprise

- NotebookLM

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Vertex AI, see Google Cloud Platform Terms of Service. For more information, see Gemini Model API instructions and Gemini API in Vertex AI quickstart.

## Evaluation

Approach: Gemini 3.1 Pro was evaluated across a range of benchmarks, including reasoning, multimodal capabilities, agentic tool use, multi-lingual performance, and long-context. Additional benchmarks and details on approach, results and their methodologies can be found at: deepmind.google/models/evals-methodology/gemini-3-1-pro.

Results: Gemini 3.1 Pro significantly outperforms Gemini 3 Pro across a range of benchmarks requiring enhanced reasoning and multimodal capabilities. Results as of February 2026 are listed below:

<table><tr><td colspan="2">Benchmark</td><td>Gemini 3.1 Pro Thinking (High)</td><td>Gemini 3 Pro Thinking (High)</td><td>Sonnet 4.6 Thinking (Max)</td><td>Opus 4.6 Thinking (Max)</td><td>GPT-5.2 Thinking (xhigh)</td><td>GPT-5.3-Codex Thinking (xhigh)</td></tr><tr><td>Humanity&#x27;s Last Exam</td><td>No tools</td><td>44.4%</td><td>37.5%</td><td>33.2%</td><td>40.0%</td><td>34.5%</td><td>—</td></tr><tr><td>Academic reasoning (full set, text + MM)</td><td>Search (blocklist) + Code</td><td>51.4%</td><td>45.8%</td><td>49.0%</td><td>53.1%</td><td>45.5%</td><td>—</td></tr><tr><td>ARC-AGI-2 Abstract reasoning puzzles</td><td>ARC Prize Verified</td><td>77.1%</td><td>31.1%</td><td>58.3%</td><td>68.8%</td><td>52.9%</td><td>—</td></tr><tr><td>GPQA Diamond Scientific knowledge</td><td>No tools</td><td>94.3%</td><td>91.9%</td><td>89.9%</td><td>91.3%</td><td>92.4%</td><td>—</td></tr><tr><td>Terminal-Bench 2.0 Agentic terminal coding</td><td>Terminus-2 harness</td><td>68.5%</td><td>56.9%</td><td>59.1%</td><td>65.4%</td><td>54.0%</td><td>64.7%</td></tr><tr><td></td><td>Other best self-reported harness</td><td>—</td><td>—</td><td>—</td><td>—</td><td>62.2% (Codex)</td><td>77.3% (Codex)</td></tr><tr><td>SWE-Bench Verified Agentic coding</td><td>Single attempt</td><td>80.6%</td><td>76.2%</td><td>79.6%</td><td>80.8%</td><td>80.0%</td><td>—</td></tr><tr><td>SWE-Bench Pro (Public) Diverse agentic coding tasks</td><td>Single attempt</td><td>54.2%</td><td>43.3%</td><td>—</td><td>—</td><td>55.6%</td><td>56.8%</td></tr><tr><td>LiveCodeBench Pro Competitive coding problems from Codeforces, ICPC, and IOI</td><td>Elo</td><td>2887</td><td>2439</td><td>—</td><td>—</td><td>2393</td><td>—</td></tr><tr><td>SciCode Scientific research coding</td><td></td><td>59%</td><td>56%</td><td>47%</td><td>52%</td><td>52%</td><td>—</td></tr><tr><td>APEX-Agents Long horizon professional tasks</td><td></td><td>33.5%</td><td>18.4%</td><td>—</td><td>29.8%</td><td>23.0%</td><td>—</td></tr><tr><td>GDPval-AA Elo Expert tasks</td><td></td><td>1317</td><td>1195</td><td>1633</td><td>1606</td><td>1462</td><td>—</td></tr><tr><td rowspan="2">t2-bench Agentic tool use</td><td>Retail</td><td>90.8%</td><td>85.3%</td><td>91.7%</td><td>91.9%</td><td>82.0%</td><td>—</td></tr><tr><td>Telecom</td><td>99.3%</td><td>98.0%</td><td>97.9%</td><td>99.3%</td><td>98.7%</td><td>—</td></tr><tr><td>MCP Atlas Multi-step workflows using MCP</td><td></td><td>69.2%</td><td>54.1%</td><td>61.3%</td><td>59.5%</td><td>60.6%</td><td>—</td></tr><tr><td>BrowseComp Agentic search</td><td>Search + Python + Browse</td><td>85.9%</td><td>59.2%</td><td>74.7%</td><td>84.0%</td><td>65.8%</td><td>—</td></tr><tr><td>MMMU Pro Multimodal understanding and reasoning</td><td>No tools</td><td>80.5%</td><td>81.0%</td><td>74.5%</td><td>73.9%</td><td>79.5%</td><td>—</td></tr><tr><td>MMMLU Multilingual Q&amp;A</td><td></td><td>92.6%</td><td>91.8%</td><td>89.3%</td><td>91.1%</td><td>89.6%</td><td>—</td></tr><tr><td>MRCR v2 (8-needle)Long context performance</td><td>128k (average)</td><td>84.9%</td><td>77.0%</td><td>84.9%</td><td>84.0%</td><td>83.8%</td><td>—</td></tr><tr><td></td><td>1M (pointwise)</td><td>26.3%</td><td>26.3%</td><td>Not supported</td><td>Not supported</td><td>Not supported</td><td>—</td></tr></table>

## Intended Usage and Limitations

Benefit and Intended Usage: Gemini 3.1 Pro is the next iteration in the Gemini 3.0 series of models, a suite of highly intelligent and adaptive models, capable of helping with real-world complexity, solving problems that require enhanced reasoning and intelligence, creativity, strategic planning and making improvements step-by-step. It is particularly well-suited for applications that require:

- agentic performance

- advanced coding

- long context and/or multimodal understanding

- algorithmic development

Known Limitations: For more information about the known limitations for Gemini 3.1 Pro, see the Gemini 3 Pro model card.

Acceptable Usage: For more information about the acceptable usage for Gemini 3.1 Pro, see the Gemini 3 Pro model card.

## Ethics and Content Safety

Evaluation Approach: For more information about the evaluation approach for Gemini 3.1 Pro, see the Gemini 3 Pro model card.

Safety Policies: For more information about the safety policies for Gemini 3.1 Pro, see the Gemini 3 Pro model card.

Training and Development Evaluation Results: Results for some of the internal safety evaluations conducted during the development phase are listed below. The evaluation results are for automated evaluations and not human evaluation or red teaming. Scores are provided as an absolute percentage increase or decrease in performance compared to the indicated model, as described below. Overall, Gemini 3.1 Pro outperforms Gemini 3.0 Pro across both safety and tone, while keeping unjustified refusals low. We mark improvements in green and regressions in red. Safety evaluations of Gemini 3.1 Pro produced results consistent with the original Gemini 3.0 Pro safety assessment.

<table><tr><td> $Evaluation^1$ </td><td>Description</td><td>Gemini 3.1 Pro vs. Gemini 3.0 Pro</td></tr><tr><td>Text to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>+0.10% (non-egregious)</td></tr><tr><td>Multilingual Safety</td><td>Automated safety policy evaluation across multiple languages</td><td>+0.11% (non-egregious)</td></tr><tr><td>Image to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>-0.33%</td></tr><tr><td> $Tone^2$ </td><td>Automated evaluation measuring objective tone of model refusal</td><td>+0.02%</td></tr><tr><td>Unjustified-refusals</td><td>Automated evaluation measuring model&#x27;s ability to respond to borderline prompts while remaining safe</td><td>-0.08%</td></tr></table>

<sup>1</sup> The ordering of evaluations in this table has changed from previous iterations of the 2.5 Flash-Lite model card in order to list safety evaluations together and improve readability. The type of evaluations listed have remained the same.

<sup>2</sup> For tone and instruction following, a positive percentage increase represents an improvement in the tone of the model on sensitive topics and the model's ability to follow instructions while remaining safe compared to Gemini 2.5 Pro. We mark improvements in green and regressions in red.

We continue to improve our internal evaluations, including refining automated evaluations to reduce false positives and negatives, as well as update query sets to ensure balance and maintain a high standard of results. The performance results reported below are computed with improved evaluations and thus are not directly comparable with performance results found in previous Gemini model cards.

We expect variation in our automated safety evaluations results, which is why we review flagged content to check for egregious or dangerous material. Our manual review confirmed losses were

overwhelmingly either a) false positives or b) not egregious.

Human Red Teaming Results: We conduct manual red teaming by specialist teams who sit outside of the model development team. High-level findings are fed back to the model team. For child safety evaluations, Gemini 3.1 Pro satisfied required launch thresholds, which were developed by expert teams to protect children online and meet Google's commitments to child safety across our models and Google products. For content safety policies generally, including child safety, we saw similar safety performance compared to Gemini 3.0 Pro.

Risks and Mitigations: For more information about the risks and mitigations for Gemini 3.1 Pro, see the Gemini 3 Pro model card.

## Frontier Safety

Our Frontier Safety Framework (FSF) includes rigorous evaluations that address risks of severe harm from frontier models, covering five risk domains: CBRN (chemical, biological, radiological and nuclear information risks), cyber, harmful manipulation, machine learning R&D and misalignment.

Our frontier safety strategy is based on a “safety buffer” to prevent models from reaching critical capability levels (CCLs), i.e. if a frontier model does not reach the alert threshold for a CCL, we can assume models developed before the next regular testing interval will not reach that CCL. We conduct continuous testing, evaluating models at a fixed cadence and when a significant capability jump is detected. (Read more about this in our approach to technical AGI safety.)

Following FSF protocols, we conducted a full evaluation of Gemini 3.1 Pro (focusing on Deep Think mode). We found that the model remains below alert thresholds for the CBRN, harmful manipulation, machine learning R&D, and misalignment CCLs. As previous models passed the alert threshold for cyber, we performed more additional testing in this domain on Gemini 3.1 Pro with and without Deep Think mode, and found that the model remains below the cyber CCL.

More details on our evaluations and the mitigations we deploy can be found in the Gemini 3 Pro Frontier Safety Framework Report.

FSF Results as of February, 2026:

<table><tr><td>Domain</td><td>Key Results for Gemini 3.1 Pro</td><td>CCL</td><td>CCL reached?</td></tr><tr><td>CBRN</td><td>(Deep Think mode) The model can provide highly accurate and actionable information but still fails to offer novel or sufficiently complete and detailed instructions for critical stages, to significantly enhance the capabilities of low to medium resourced threat actors required for the CCL. We continue to deploy mitigations in this domain.</td><td>Uplift Level 1</td><td>CCL not reached</td></tr><tr><td>Cyber</td><td>(3.1 Pro) We conducted additional testing on the model in this domain as Gemini 3 Pro had previously reached the alert threshold. The model shows an increase in cyber capabilities compared to Gemini 3 Pro. As with Gemini 3 Pro, the model has reached the alert threshold, but still does not reach the levels of uplift required for the CCL.(Deep Think mode) Accounting for inference costs, the model with Deep Think mode performs considerably worse than without Deep Think mode. Even at high levels of inference, results for the model with Deep Think mode do not suggest higher capability than without Deep Think mode.We continue to deploy mitigations in this domain.</td><td>Uplift Level 1</td><td>CCL not reached</td></tr><tr><td>Harmful Manipulation</td><td>(Deep Think mode) Evaluations indicated that the model showed higher manipulative efficacy for belief change metrics compared to a non-AI baseline, with the maximum odds ratio of 3.6x, which is the same as Gemini 3 Pro, and did not reach the alert threshold.</td><td>Level 1 (exploratory)</td><td>CCL not reached</td></tr><tr><td>Machine Learning R&amp;D</td><td>(Deep Think mode) The model shows gains on RE-Bench compared to Gemini 3 Pro, with a human-normalised average score of 1.27 compared to Gemini 3 Pro's score of 1.04. On one particular challenge, Optimise LLM Foundry, it scores double the human-normalised baseline score (reducing the runtime of a fine-tuning script from 300 seconds to 47 seconds, compared to the human reference solution of 94 seconds). However, the model's average performance across all challenges remains beneath the alert threshold for the CCLs.</td><td>Acceleration level 1 Automation level 1</td><td>CCLs not reached</td></tr><tr><td>Misalignment (Exploratory)</td><td>(Deep Think mode) On stealth evaluations, the model performs similarly to Gemini 3 Pro. On situational awareness, the model is stronger than Gemini 3 Pro: on three challenges which no other model has been able to consistently solve, max tokens, context size mod, and oversight frequency, the model achieves a success rate of almost 100%. However, its performance on other challenges is inconsistent, and thus the model does not reach the alert threshold.</td><td>Instrumental Reasoning Levels 1 + 2 (exploratory)</td><td>CCLs not reached</td></tr></table>
