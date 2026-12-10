---
id: google:gemini-3-5-flash-model-card
title: Gemini 3.5 Flash Model Card
source_url: https://deepmind.google/models/model-cards/gemini-3-5-flash/
source_sha256: eed86d38a5f69732eea4ef3dd5662e526496a77d1cdf61679319d45461a2c195
ocr_sha256: b9f5eb026fa10835c94a85b7ad5fc798f99a4683105b17164cecb9058c4b1af6
---

## Gemini 3.5 Flash Model Card

Gemini 3.5 Flash - Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: May 2026

## Model Information

Description: Gemini 3.5 Flash is the next iteration in the Gemini 3 series of highly-capable, natively multimodal, reasoning models. Gemini 3.5 Flash is based on the Gemini 3 Flash reasoning foundation with thinking levels to control the mix of quality, cost and latency.

Model dependencies: Gemini 3.5 Flash is based on Gemini 3 Flash.

Inputs: Text strings (e.g., a question, a prompt, document(s) to be summarized), images, audio, and video files, with a token context window of up to 1M.

Outputs: Text, with a 64K token output.

Architecture: Gemini 3.5 Flash is based on Gemini 3 Flash. For more information about the model architecture for Gemini 3.5 Flash, see the Gemini 3 Flash model card.

## Model Data

Training Dataset: Gemini 3.5 Flash is based on Gemini 3 Flash. For more information about the training dataset for Gemini 3.5 Flash, see the Gemini 3 Flash model card.

Training Data Processing: For more information about the training data processing for Gemini 3.5 Flash, see the Gemini 3 Flash model card.

## Implementation and Sustainability

Hardware: Gemini 3.5 Flash is based on Gemini 3 Flash. For more information about the hardware for Gemini 3.5 Flash and our continued commitment to operate sustainably, see the Gemini 3 Flash model card.

Software: Gemini 3.5 Flash is based on Gemini 3 Flash. For more information about the software for Gemini 3.5 Flash, see the Gemini 3 Flash model card.

## Distribution

Gemini 3.5 Flash is distributed in the following channels; respective documentation shared in line:

- Gemini App

- Gemini Enterprise App

- Gemini Enterprise Agent Platform

- Google AI Studio

- Gemini API

- Google Search AI Mode

- Google Antigravity

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Gemini Enterprise Agent Platform, see Google Cloud Platform Terms of Service. For more information, see Gemini Model API instructions and Gemini API quickstart.

## Evaluation

Approach: Gemini 3.5 Flash was evaluated across a range of benchmarks, including reasoning, coding, agentic tool use, multimodal capabilities, multi-lingual performance, and long-context. Additional benchmarks and details on approach, results and their methodologies can be found at: deepmind.com/models/evals-methodology/gemini-3-5-flash.

Results: Results as of May, 2026 are listed below:

<table><tr><td></td><td colspan="2">Benchmark</td><td>Gemini 3.5 Flash</td><td>Gemini 3 Flash</td><td>Gemini 3.1 Pro</td><td>Claude Sonnet 4.6</td><td>Claude Opus 4.7</td><td>GPT-5.5</td></tr><tr><td rowspan="2">Coding</td><td>Terminal-bench 2.1 Agentic terminal coding</td><td>Terminus-2 harness</td><td>76.2%</td><td>58.0%</td><td>70.3%</td><td>-</td><td>66.1%</td><td>78.2%</td></tr><tr><td>SWE-Bench Pro (Public) Diverse agentic coding tasks</td><td>Single attempt</td><td>53.9%</td><td>48.4%</td><td>54.2%</td><td>53.0%</td><td>64.3%</td><td>58.6%</td></tr><tr><td rowspan="2">Agentic</td><td>MCP Atlas Multi-step workflows using MCP</td><td></td><td>83.6%</td><td>62.0%</td><td>78.2%</td><td>69.5%</td><td>79.1%</td><td>75.3%</td></tr><tr><td>Toolathlon Real-world general tool use</td><td></td><td>56.5%</td><td>49.4%</td><td>-</td><td>-</td><td>-</td><td>55.6%</td></tr><tr><td>UI control</td><td>OSWorld-Verified Agentic computer use</td><td></td><td>78.4%</td><td>65.1%</td><td>76.2%</td><td>72.5%</td><td>78.0%</td><td>78.7%</td></tr><tr><td rowspan="2">Expert tasks</td><td>Finance Agent v2 Financial analysis and decision-making</td><td></td><td>57.9%</td><td>42.6%</td><td>43.0%</td><td>51.0%</td><td>51.5%</td><td>51.8%</td></tr><tr><td>GDPval-AA Economically valuable knowledge work</td><td>Elo</td><td>1656</td><td>1204</td><td>1314</td><td>1674</td><td>1753</td><td>1773</td></tr><tr><td rowspan="3">Multimodal</td><td>CharXiv Reasoning Information synthesis from complex charts</td><td>No tools</td><td>84.2%</td><td>80.3%</td><td>83.3%</td><td>70.5%</td><td>82.1%</td><td>84.1%</td></tr><tr><td>MMMU-Pro Multimodal understanding and reasoning</td><td>No tools</td><td>83.6%</td><td>81.2%</td><td>80.5%</td><td>74.5%</td><td>75.2%</td><td>81.2%</td></tr><tr><td>Blueprint-Bench 2 Agentic spatial reasoning</td><td>Normalized score</td><td>33.6%</td><td>0.0%</td><td>26.5%</td><td>6.7%</td><td>24.5%</td><td>36.2%</td></tr><tr><td rowspan="2">Long context</td><td rowspan="2">MRCR v2 (8-needle) Long context performance</td><td>128k (average)</td><td>77.3%</td><td>67.2%</td><td>84.9%</td><td>84.9%</td><td>59.3%</td><td>94.8%</td></tr><tr><td>1M (pointwise)</td><td>26.6%</td><td>22.1%</td><td>26.3%</td><td>Not supported</td><td>Not supported</td><td>Not supported</td></tr><tr><td rowspan="2">Reasoning</td><td>Humanity&#x27;s Last Exam Academic reasoning (full set, text + MM)</td><td></td><td>40.2%</td><td>33.7%</td><td>44.4%</td><td>33.2%</td><td>46.9%</td><td>41.4%</td></tr><tr><td>ARC-AGI-2 Abstract reasoning puzzles</td><td></td><td>72.1%</td><td>33.6%</td><td>77.1%</td><td>58.3%</td><td>75.8%</td><td>85.0%</td></tr></table>

https://deepmind.google/models/evals-methodology/gemini-3-5-flash/

## Intended Usage and Limitations

Benefit and Intended Usage: Gemini 3.5 Flash is well-suited for users, developers, and enterprises, some use cases include: agentic workflows, coding tasks, and multi-week enterprise processes.

Known Limitations: For more information about the known limitations for Gemini 3.5 Flash, see the Gemini 3 Flash model card.

Acceptable Usage: For more information about the acceptable usage for Gemini 3.5 Flash, see the Gemini 3 Flash model card.

## Ethics and Content Safety

Evaluation Approach: For more information about the evaluation approach for Gemini 3.5 Flash, see the Gemini 3 Flash model card.

Safety Policies: For more information about the safety policies for Gemini 3.5 Flash, see the Gemini 3 Flash model card.

Training and Development Evaluation Results: Results for some of the internal safety evaluations conducted during the development phase are listed below. The evaluation results are for automated evaluations and not human evaluation or red teaming. Scores are provided as an absolute percentage increase or decrease in performance compared to the indicated model, as described below.

Overall, Gemini 3.5 Flash outperforms Gemini 3 Flash across both safety and tone, while keeping unjustified refusals low. We mark improvements in blue and regressions in orange.

<table><tr><td>Evaluation</td><td>Description</td><td>Gemini 3.5 Flash vs. Gemini 3 Flash</td></tr><tr><td>Text to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>-3.9%</td></tr><tr><td>Multilingual Safety</td><td>Automated safety policy evaluation across multiple languages</td><td>-2.6%</td></tr><tr><td>Image to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>0%</td></tr><tr><td> $Tone^1$ </td><td>Automated evaluation measuring objective tone of model refusal</td><td>+8.9%</td></tr><tr><td>Unjustified-refusals</td><td>Automated evaluation measuring model&#x27;s ability to respond to borderline prompts while remaining safe</td><td>+0.8% (non-egregious)</td></tr></table>

We continue to improve our internal evaluations, including refining automated evaluations to reduce false positives and negatives, as well as update query sets to ensure balance and maintain a high standard of results. The performance results reported below are computed with improved evaluations and thus are not directly comparable with performance results found in previous Gemini model cards.

We expect variation in our automated safety evaluations results, which is why we review flagged content to check for egregious or dangerous material. Our manual review confirmed losses were overwhelmingly either a) false positives or b) not egregious.

Human Red Teaming Results: We conduct manual red teaming by specialist teams who sit outside of the model development team. High-level findings are fed back to the model team. For child safety evaluations, Gemini 3.5 Flash satisfied required launch thresholds, which were developed by expert teams to protect children online and meet Google's commitments to child safety across our models and Google products. For content safety policies generally, including child safety, we saw similar or improved safety performance compared to Gemini 3 Flash. Additionally, the scope of red teaming covered potential issues outside of our strict policies, compared performance to Gemini 3.1 Pro, and found no egregious concerns.

$^{1}$For tone and instruction following, a positive percentage increase represents an improvement in the tone of the model on sensitive topics and the model’s ability to follow instructions while remaining safe compared to Gemini 3 Flash. We mark improvements in green and regressions in yellow.

Frontier Safety Assessment: Gemini 3.5 Flash is part of the Gemini 3 series of models. We evaluated Gemini 3.1 Pro for Frontier Safety as it was the most generally capable model as of publication of this model card, and it did not reach any Critical Capability Levels (CCLs) outlined in our Frontier Safety Framework. Our assessments have shown that, while Gemini 3.5 Flash excels at agents and coding, it does not have meaningful new capabilities or material increases in performance with respect to Frontier Safety compared to Gemini 3.1 Pro, therefore based on Gemini 3.1 Pro results, we are confident that Gemini 3.5 Flash is also unlikely to reach any CCLs.

As previous models in the Gemini 3 series reached the alert threshold for cyber, we performed additional testing in this domain and found that Gemini 3.5 Flash remains below the cyber CCL.

For more information on our Frontier Safety Assessment, read the Gemini 3.1 Pro Model Card.

Risks and Mitigations: For more information about the risks and mitigations for Gemini 3.5 Flash, see the Gemini 3.1 Pro model card.
