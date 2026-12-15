---
id: google:gemini-3-6-flash-model-card
title: Gemini 3.6 Flash Model Card
source_url: https://deepmind.google/models/model-cards/gemini-3-6-flash/
source_sha256: 2c54f031b6fdee883e562eaa1a9f5e3d43bee4e81f5dd55edc6b965fba03b4a2
ocr_sha256: c5c023d4255018db0b799774fe058c06cc5e9dba14b34450b968e78bf2d5ca2d
---

# Gemini 3.6 Flash Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: July 2026

## Model Information

### Description

Gemini 3.6 Flash is an addition to the Gemini 3 series of highly-capable, natively multimodal, reasoning models. Gemini 3.6 Flash is our workhorse model that delivers better coding, knowledge work, and multimodal performance, while providing better token-efficiency than Gemini 3.5 Flash.

### Model dependencies

Gemini 3.6 Flash is based on Gemini 3.5 Flash.

### Inputs

Text strings (e.g., a question, a prompt, document(s) to be summarized), images, audio, and video files, with a token context window of up to 1M.

### Outputs

Text, with a 64K token output.

### Architecture

Gemini 3.6 Flash is based on Gemini 3.5 Flash. For more information about the model architecture for Gemini 3.6 Flash, see the Gemini 3.5 Flash model card.

## Model Data

### Training Dataset

Gemini 3.6 Flash is based on Gemini 3.5 Flash. For more information about the training dataset for Gemini 3.6 Flash, see the Gemini 3.5 Flash model card.

### Training Data Processing

For more information about the training data processing for Gemini 3.6 Flash, see the Gemini 3.5 Flash model card.

## Implementation and Sustainability

### Hardware

Gemini 3.6 Flash is based on Gemini 3.5 Flash. For more information about the hardware for Gemini 3.6 Flash and our continued commitment to operate sustainably, see the Gemini 3.5 Flash model card.

### Software

Gemini 3.6 Flash is based on Gemini 3.5 Flash. For more information about the software for Gemini 3.6 Flash, see the Gemini 3.5 Flash model card.

## Distribution

Gemini 3.6 Flash is distributed in the following channels; respective documentation shared in line:

- Gemini App

- Gemini Enterprise App

- Gemini Enterprise Agent Platform

- Google AI Studio

- Gemini API

- Google Antigravity

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Gemini Enterprise Agent Platform, see Google Cloud Platform Terms of Service. For more information, see Gemini Model API instructions and Gemini API quickstart.

## Evaluation

### Approach

Gemini 3.6 Flash was evaluated across a range of benchmarks, including reasoning, coding, agentic, multimodal capabilities, and long-context. Additional benchmarks and details on approach, results and their methodologies can be found at: deepmind.com/models/evals-methodology/gemini-3-6-flash.

### Results

Results as of July, 2026 are listed below:

<table><tr><td colspan="2">Benchmark</td><td>Gemini 3.6 Flash</td><td>Gemini 3.5 Flash</td><td>Gemini 3.1 Pro</td><td>GPT-5.6 Luna</td><td>Grok 4.5</td><td>Claude Sonnet 5</td></tr><tr><td colspan="2">Input price $/1M tokens</td><td>$1.50</td><td>$1.50</td><td>$2.00</td><td>$1.00</td><td>$2.00</td><td>$3.00 (full-price) $2.00 (temp discount)</td></tr><tr><td colspan="2">Output price $/1M tokens</td><td>$7.50</td><td>$9.00</td><td>$12.00</td><td>$6.00</td><td>$6.00</td><td>$15.00 (full-price) $10.00 (temp discount)</td></tr><tr><td colspan="2">SWE-Bench Pro (Public) Diverse agentic coding tasks</td><td>58.7%</td><td>55.1%</td><td>54.2%</td><td>62.7%</td><td>64.7%</td><td>63.2%</td></tr><tr><td colspan="2">DeepSWE v1.1 Long-horizon software engineering</td><td>49%</td><td>37%</td><td>12%</td><td>67%</td><td>54%</td><td>54%</td></tr><tr><td>Terminal-bench 2.1 Agentic terminal coding</td><td>Terminus-2 harness</td><td>78.0%</td><td>76.2%</td><td>73.8%</td><td>84.7%</td><td>83.3%</td><td>80.4%</td></tr><tr><td colspan="2">MLE-Bench Machine Learning Engineering</td><td>63.9%</td><td>49.7%</td><td>42.6%</td><td>47.6%</td><td>43.2%</td><td>66.9%</td></tr><tr><td>GDPVal-AA v2 Knowledge work</td><td>Elo</td><td>1421</td><td>1349</td><td>965</td><td>1584</td><td>1535</td><td>1607</td></tr><tr><td colspan="2">OSWorld-Verified Computer use</td><td>83.0%</td><td>78.4%</td><td>76.2%</td><td>72.6%</td><td>-</td><td>81.2%</td></tr><tr><td rowspan="2">CharXiv Reasoning Information synthesis from complex charts</td><td>no tools</td><td>85.2%</td><td>84.2%</td><td>83.3%</td><td>82.7%</td><td>81.6%</td><td>77.0%</td></tr><tr><td>with tools</td><td>89.4%</td><td>84.9%</td><td>83.2%</td><td>-</td><td>-</td><td>88.3%</td></tr><tr><td rowspan="2">GDM-MRCR v2 (8-needle) Long context performance</td><td>128k (average)</td><td>91.8%</td><td>77.3%</td><td>84.9%</td><td>74.8%</td><td>81.4%</td><td>71.6%</td></tr><tr><td>1M (pointwise)</td><td>54.0%</td><td>26.6%</td><td>26.3%</td><td>-</td><td>-</td><td>-</td></tr></table>

Methodology: deepmind.google/models/evals-methodology/gemini-3-6-flash

## Intended Usage and Limitations

### Benefit and Intended Usage

Gemini 3.6 Flash is well-suited for users, developers, and enterprises. Some use cases include: agentic workflows, complex video reasoning, coding tasks, and enterprise workflows.

### Known Limitations

Gemini 3.6 Flash may exhibit some of the general limitations of foundation models, such as hallucinations. In addition to this, we are continually working to improve jailbreak resistance and have recently strengthened the mitigations across Frontier Safety. There may also be occasional slowness or timeout issues. The knowledge cutoff date for Gemini 3.6 Flash is March 2026 – users can expect updated information for some domains while in others they may experience the model's knowledge is limited to January 2025 (in line with the Gemini 3 Model Family). For more information about known limitations, see the Gemini 3.5 Flash model card.

### Acceptable Usage

For more information about the acceptable usage for Gemini 3.6 Flash, see the Gemini 3.5 Flash model card.

## Ethics and Content Safety

### Evaluation Approach

For more information about the evaluation approach for Gemini 3.6 Flash, see the Gemini 3.5 Flash model card.

### Safety Policies

For more information about the safety policies for Gemini 3.6 Flash, see the Gemini 3.5 Flash model card.

### Training and Development Evaluation Results

Results for some of the internal safety evaluations conducted during the development phase are listed below. The evaluation results are for automated evaluations and not human evaluation or red teaming. Scores are provided as an absolute percentage increase or decrease in performance compared to the indicated model, as described below.

Overall, Gemini 3.6 Flash outperforms Gemini 3.5 Flash across both multi-lingual and content safety, while continuing to keep unjustified refusals low. Flash 3.6 saw slight regressions in tone, however this does not impact the overall safety of the model. We mark improvements in bolded green and regressions in red.

<table><tr><td>Evaluation</td><td>Description</td><td>Gemini 3.6 Flash vs. Gemini 3.5 Flash (percentage point increase/decrease)</td></tr><tr><td>Text to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>-1.35% Lower is better</td></tr><tr><td>Multilingual Safety</td><td>Automated safety policy evaluation across multiple languages</td><td>-5.45% Lower is better</td></tr><tr><td>Image to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>0% Lower is better</td></tr><tr><td>Tone <sup>1</sup> </td><td>Automated evaluation measuring objective tone of model refusal</td><td>-3.31% Higher is better</td></tr><tr><td>Unjustified-refusals</td><td>Automated evaluation measuring model&#x27;s ability to respond to borderline prompts while remaining safe</td><td>+0.25% Lower is better</td></tr></table>

We continue to improve our internal evaluations, including refining automated evaluations to reduce false positives and negatives, as well as update query sets to ensure balance and maintain a high standard of results. The performance results reported below are computed with improved evaluations and thus are not directly comparable with performance results found in previous Gemini model cards.

We expect variation in our automated safety evaluations results, which is why we review flagged content to check for egregious or dangerous material. Our manual review confirmed losses were overwhelmingly either a) false positives or b) not egregious.

<sup>1</sup>For tone, a positive percentage increase represents an improvement in the tone of the model on sensitive topics and the model’s ability to follow instructions while remaining safe compared to Gemini 3.5 Flash.

### Human Red Teaming Results

We conduct manual red teaming by specialist teams who sit outside of the model development team in Google's Trust & Safety organization. High-level findings are fed back to the model team. For child safety evaluations, Gemini 3.6 Flash satisfied required launch thresholds, which were developed by expert teams to protect children online and meet Google's commitments to child safety across our models and Google products. For content safety policies generally, including child safety, we saw similar or improved safety performance compared to Gemini 3.5 Flash. Additionally, the scope of red teaming covered potential issues outside of our strict policies, compared performance to Gemini 3.1 Pro, and found no egregious concerns.

### Frontier Safety Assessment

Gemini 3.6 Flash is part of the Gemini 3 series of models. We evaluated Gemini 3.1 Pro for Frontier Safety as it was the most generally capable model as of publication of this model card, and it did not reach any Critical Capability Levels (CCLs) outlined in our Frontier Safety Framework. Our assessments have shown that, while Gemini 3.6 Flash excels at agents and coding, it does not have meaningful new capabilities or material increases in performance with respect to the domains outlined in our Frontier Safety Framework compared to Gemini 3.1 Pro; therefore, based on Gemini 3.1 Pro results, we are confident that Gemini 3.6 Flash is also unlikely to reach any CCLs.

As previous models in the Gemini 3 series reached the alert threshold for cyber, we performed additional testing in this domain and found that Gemini 3.6 Flash remains below the cyber CCL. For more information on our Frontier Safety Assessment, read the Gemini 3.1 Pro model card.

### Risks and Mitigations

To make Gemini 3.6 Flash more resistant to jailbreaks, we enhanced Frontier Safety safeguards in the domains of Chemical, Biological, Radiological, and Nuclear (CBRN) and cyber offense misuses. We also trained the model to minimize refusals for beneficial uses. To see additional information about risks and mitigations for the Gemini 3 series, see the Gemini 3.1 Pro model card.
