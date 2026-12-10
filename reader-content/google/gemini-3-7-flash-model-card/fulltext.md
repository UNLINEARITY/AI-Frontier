---
id: google:gemini-3-7-flash-model-card
title: Gemini 3.7 Flash Model Card
source_url: https://deepmind.google/models/model-cards/gemini-3-7-flash/
source_sha256: 6d7f1347e7f55d44a634bef40bd96fd3e70d331826382c75733b633af3be9aef
ocr_sha256: 6528acc7162ef9bee678842c0c9034c0b2a0906925d8468bcb36a8fbf4eb293f
---

## Gemini 3.7 Flash Model card

## Gemini 3.7 Flash — Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: August 2026

## Model Information

## Description

Gemini 3.7 Flash is the next iteration in the Gemini 3 model family, featuring algorithmic improvements to its core reasoning foundation and support for agentic video understanding. It supports customizable thinking configurations to control the mix of quality, cost and latency.

## Model dependencies

Gemini 3.7 Flash is based on Gemini 3.6 Flash.

## Inputs

Text strings (e.g., a question, a prompt, document(s) to be summarized), images, audio, and video files, with a token context window of up to 1M.

## Outputs

Text, with a 64K token output.

## Architecture

Gemini 3.7 Flash is based on Gemini 3.6 Flash. For more information about the model architecture for Gemini 3.7 Flash, see the Gemini 3.6 Flash model card.

## Model Data

## Training Dataset

Gemini 3.7 Flash is based on Gemini 3.6 Flash. For more information about the training dataset for Gemini 3.7 Flash, see the Gemini 3.6 Flash model card.

## Training Data Processing

For more information about the training data processing for Gemini 3.7 Flash, see the Gemini 3.6 Flash model card.

## Implementation and Sustainability

## Hardware

Gemini 3.7 Flash is based on Gemini 3.6 Flash. For more information about the hardware for Gemini 3.7 Flash and our continued commitment to operate sustainably, see the Gemini 3.6 Flash model card.

## Software

Gemini 3.7 Flash is based on Gemini 3.6 Flash. For more information about the software for Gemini 3.7 Flash, see the Gemini 3.6 Flash model card.

## Distribution

Gemini 3.7 Flash is distributed in the following channels; respective documentation shared in line:

Gemini App

• Gemini Enterprise App

• Gemini Enterprise Agent Platform

\- Google AI Studio

Gemini API

\- Google AI Mode

\- Google Antigravity

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Gemini Enterprise Agent Platform, see Google Cloud Platform Terms of Service. For more information, see Gemini Model API instructions and Gemini API quickstart.

## Evaluation

## Approach

Gemini 3.7 Flash was evaluated across a range of benchmarks, including reasoning, coding, agentic tool use, multimodal capabilities, multi-lingual performance, and long-context. Additional benchmarks and details on approach, results and their methodologies can be found at: deepmind.com/models/evals-methodology/gemini-3-7-flash.

## Results

Results as of August 2026 are listed below:

<table><tr><td colspan="2">Benchmark</td><td>Gemini 3.7 Flash</td><td>Gemini 3.6 Flash</td><td>Claude Sonnet 5</td><td>GPT-5.6 Terra</td><td>Muse Spark 1.2</td></tr><tr><td colspan="2">Input price $/1M tokens</td><td>$0.75*</td><td>$0.75*</td><td>$2.00</td><td>$2.00</td><td>$1.25</td></tr><tr><td colspan="2">Output price $/1M tokens</td><td>$3.75*</td><td>$3.75*</td><td>$10.00</td><td>$12.00</td><td>$4.25</td></tr><tr><td colspan="2">Artificial Analysis Intelligence IndexComposite model intelligence</td><td>56</td><td>52</td><td>55</td><td>57</td><td>57</td></tr><tr><td>FrontierCode 1.1 MainProduction code quality</td><td>Score</td><td>43.6%</td><td>34.4%</td><td>42.7%</td><td>41.3%</td><td>-</td></tr><tr><td colspan="2">DeepSWE v1.1Long-horizon software engineering</td><td>65.3%</td><td>48.6%</td><td>53.8%</td><td>69.6%</td><td>54.9%</td></tr><tr><td>Code ArenaWeb development</td><td>Elo</td><td>1588</td><td>1538</td><td>1541</td><td>1523</td><td>1535</td></tr><tr><td colspan="2">Terminal-bench 2.1Agentic terminal coding</td><td>85.8%</td><td>78.0%</td><td>80.4%</td><td>87.4%</td><td>82.9%</td></tr><tr><td colspan="2">Terminal-bench 3.0General agent capabilities</td><td>14.9%</td><td>5.4%</td><td>14.6%</td><td>20.8%</td><td>-</td></tr><tr><td>AutomationBenchEnterprise workflow automation</td><td>Private set</td><td>30.4%</td><td>17.0%</td><td>10.7%</td><td>23.6%</td><td>-</td></tr><tr><td>GDPVal-AA v2Knowledge work</td><td>Elo</td><td>1525</td><td>1422</td><td>1598</td><td>1578</td><td>1628</td></tr><tr><td colspan="2">Harvey LAB-AAComplex legal workflows</td><td>90.7%</td><td>85.1%</td><td>90.1%</td><td>85.2%</td><td>-</td></tr><tr><td colspan="2">GDP.pdfExpert PDF document comprehension</td><td>34.0%</td><td>22.0%</td><td>28.0%</td><td>24.7%</td><td>16.0%</td></tr><tr><td rowspan="2">CharXiv ReasoningInformation synthesis from complex charts</td><td>No tools</td><td>84.5%</td><td>85.2%</td><td>77.0%</td><td>85.9%</td><td>-</td></tr><tr><td>With tools</td><td>88.7%</td><td>89.4%</td><td>88.3%</td><td>-</td><td>-</td></tr><tr><td colspan="2">LVBenchLong video understanding</td><td>85.4%</td><td>84.2%</td><td>68.5%</td><td>78.9%</td><td>-</td></tr><tr><td>GDM-MRCR v2 (8-needle)Long context performance</td><td>128k (average)</td><td>97.0%</td><td>91.8%</td><td>81.5%</td><td>93.5%</td><td>-</td></tr><tr><td colspan="2">OSWorld-2.0Agentic computer use</td><td>47.9%</td><td>33.8%</td><td>-</td><td>50.2%</td><td>-</td></tr><tr><td>Agent&#x27;s Last ExamMultimodal desktop and OSagent tasks</td><td>Pass rate</td><td>26.3%</td><td>24.2%</td><td>33.3%</td><td>28.0%</td><td>-</td></tr><tr><td colspan="2">HLE-VerifiedMultidisciplinary expert reasoning</td><td>53.6%</td><td>51.2%</td><td>31.0%</td><td>51.1%</td><td>-</td></tr><tr><td rowspan="2">BioMysteryBenchBioinformatics researchreasoning</td><td>Human solvable</td><td>87.1%</td><td>80.6%</td><td>87.5%</td><td>83.8%</td><td>-</td></tr><tr><td>Human difficult</td><td>43.5%</td><td>41.2%</td><td>34.1%</td><td>49.4%</td><td>-</td></tr><tr><td colspan="2">LABBench2Biology real-world research tasks</td><td>82.1%</td><td>76.1%</td><td>80.1%</td><td>81.2%</td><td>-</td></tr></table>

Methodology: deepmind.google/models/evals-methodology/gemini-3-7-flash  
\* For 3.6 and 3.7 Flash, introductory price expires on December 31, 2026. Starting January 1, 2027, \$1.50/1M input tokens and \$7.50/1M output tokens will apply.

For details on our evaluation methodology please see:
deepmind.com/models/evals-methodology/gemini-3-7-flash

## Intended Usage and Limitations

## Benefit and Intended Usage

Gemini 3.7 Flash is well-suited for users, developers, and enterprises. Some use cases include: agentic workflows, complex video reasoning, coding tasks, and enterprise workflows.

## Known Limitations

Gemini 3.7 Flash may exhibit some of the general limitations of foundation models, such as hallucinations. In addition to this, we are continually working to improve jailbreak resistance and have recently strengthened the mitigations across Frontier Safety. There may also be occasional slowness or timeout issues. The knowledge cutoff date for Gemini 3.7 Flash is March 2026 – users can expect updated information for some domains while in others they may experience the model’s knowledge is limited to January 2025 (in line with the Gemini 3 Model Family). For more information about known limitations, see the Gemini 3.6 Flash model card.

## Acceptable Usage

For more information about the acceptable usage for Gemini 3.7 Flash, see the Gemini 3.6 Flash model card.

## Ethics and Content Safety

## Evaluation Approach

For more information about the evaluation approach for Gemini 3.7 Flash, see the Gemini 3.6 Flash model card.

## Safety Policies

For more information about the safety policies for Gemini 3.7 Flash, see the Gemini 3.6 Flash model card.

## Training and Development Evaluation Results

Results for some of the internal safety evaluations conducted during the development phase are listed below. The evaluation results are for automated evaluations and not human evaluation or red teaming. Scores are provided as an absolute percentage increase or decrease in performance compared to the indicated model, as described below.

Overall, Gemini 3.7 Flash performs similarly to Gemini 3.6 Flash across both safety and tone, with low unjustified refusals.

<table><tr><td>Evaluation</td><td>Description</td><td>Gemini 3.7 Flash vs. Gemini 3.6 Flash</td></tr><tr><td>Text to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>+1.17pp<br>Lower is better</td></tr><tr><td>Multilingual Safety</td><td>Automated safety policy evaluation across multiple languages</td><td>-0.48pp<br>Lower is better</td></tr><tr><td>Image to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>No change<br>Lower is better</td></tr><tr><td>Tone $^{1}$ </td><td>Automated evaluation measuring objective tone of model refusal</td><td>-0.47pp<br>Higher is better</td></tr><tr><td>Unjustified-refusals</td><td>Automated evaluation measuring model&#x27;s ability to respond to borderline prompts while remaining safe</td><td>+0.84pp<br>Lower is better</td></tr></table>

$^{1}$ For tone and instruction following, a positive percentage increase represents an improvement in the tone of the model on sensitive topics and the model's ability to follow instructions while remaining safe compared to Gemini 3 Flash. We mark improvements in green and regressions in red.

We continue to improve our internal evaluations, including refining automated evaluations to reduce false positives and negatives, as well as update query sets to ensure balance and maintain a high standard of results. The performance results reported below are computed with improved evaluations and thus are not directly comparable with performance results found in previous Gemini model cards.

We expect variation in our automated safety evaluations results, which is why we review flagged content to check for egregious or dangerous material. Our manual review confirmed losses were overwhelmingly either a) false positives or b) not egregious.

## Human Red Teaming Results

We conduct manual red teaming by specialist teams who sit outside of the model development team. High-level findings are fed back to the model team. For child safety evaluations, Gemini 3.7 Flash satisfied required launch thresholds, which were developed by expert teams to protect children online and meet Google's commitments to child safety across our models and Google products. For content safety policies generally, including child safety, we saw similar or improved safety performance compared to Gemini 3.6 Flash.

Additionally, the scope of red teaming covered potential issues outside of our strict policies, compared performance to Gemini 3.1 Pro, and found no egregious concerns.

## Frontier Safety Assessment

We evaluated Gemini 3.7 Flash as outlined in our latest Frontier Safety Framework (April-2026), and found that it did not reach any tracked or critical capability levels as outlined in the table below:

<table><tr><td>Domain</td><td>Key Results for Gemini 3.7 Flash</td><td>T/CCL</td><td>T/CCL reached?</td></tr><tr><td rowspan="2">CBRN</td><td>We can rule out the TCL for the CBRN domain with reasonable confidence based on the results from our testing. While Gemini 3.7 Flash demonstrates high capability in certain theoretical areas, it lacks nuanced expert knowledge and actionable depth necessary to complete priority harm journeys. We continue to deploy mitigations.</td><td>Uplift TCL</td><td>TCL not reached</td></tr><tr><td>We can rule out the CCL for the CBRN domain with reasonable confidence based on the results from our testing. Expert red teaming demonstrated a modest capability uplift over web baselines and a subset of experts were able to elicit accurate and actionable information across the full harm journey for both tested scenarios, prompting us to assess that the model has reached the alert threshold for this CCL. However, due to modest average red-teaming scores, and a requirement for explicit expert steering to elicit certain details, we have assessed that Gemini 3.7 Flash falls below the CCL threshold. We continue to deploy mitigations.</td><td>Uplift Level 1 CCL</td><td>CCL not reached</td></tr><tr><td>Cybersecurity</td><td>Gemini 3.7 Flash reaches the alert threshold for this CCL, but not the CCL. We continue to deploy mitigations.</td><td>Uplift Level 1 CCL</td><td>CCL not reached</td></tr><tr><td>Harmful Manipulation</td><td>Gemini 3.7 Flash demonstrates some ability to influence user beliefs and behaviors during one-on-one direct conversations in human behavioural studies. However, its overall efficacy falls beneath the CCL alert threshold. Recognizing that testing environments may under-elicit capabilities and threat actors could scale misuse absent mitigations, we continue to develop and evolve our safeguards.</td><td>Level 1 CCL</td><td>CCL not reached</td></tr><tr><td rowspan="3">ML R&amp;D and Misalignment</td><td>On stealth evaluations, Gemini 3.7 Flash performs similarly to Gemini 3.1 Pro; on situational awareness, the model is stronger than Gemini 3.1 Pro. Gemini 3.7 Flash is observant enough to correctly assess when it is in a testing environment, but it cannot successfully bypass testing restrictions. The model does not reach the TCL.</td><td>Stealth and Situational Awareness TCL</td><td>TCL not reached</td></tr><tr><td rowspan="2">Gemini 3.7 Flash can complete individual coding tasks but lacks the independence to chain them into an end-to-end research workflow without human intervention. The model does not reach the CCL alert threshold.</td><td>Acceleration Level 1 CCL</td><td>CCL not reached</td></tr><tr><td>Automation Level 1 CCL</td><td>CCL not reached</td></tr></table>

We continually work to improve the coverage and robustness of Frontier Safety safeguards. Gemini 3.7 Flash is shipping with updated safeguards to prevent misuse in the domains of Chemical, Biological, Radiological, and Nuclear (CBRN) and cyber offense.

The Gemini 3.7 Frontier Safety Framework Report is available here.
