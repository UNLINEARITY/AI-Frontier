---
id: google:gemini-3-5-flash-lite-model-card
title: Gemini 3.5 Flash-Lite Model Card
source_url: https://deepmind.google/models/model-cards/gemini-3-5-flash-lite/
source_sha256: d4d8e79d69377a5d1add81b7833197f3e84dd6ebe983b5d5a39f1530e2052571
ocr_sha256: 2a95537ebc06121cfd7a6496ec25a32f50a2aee1ff867034a277a7ec65dbc14a
---

# Gemini 3.5 Flash-Lite Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: July 2026

## Model Information

### Description

Gemini 3.5 Flash-Lite is an addition to the Gemini 3 series of highly-capable, natively multimodal, reasoning models. The model is cost-efficient and fast, optimized for high-volume, latency-sensitive tasks like translation and classification as well as supporting agentic workflows.

### Model dependencies

Gemini 3.5 Flash-Lite is based on Gemini 3.1 Flash-Lite.

### Inputs

Text strings (e.g., a question, a prompt, document(s) to be summarized), images, audio, and video files, with a token context window of up to 1M.

### Outputs

Text, with a 64K token output.

### Architecture

Gemini 3.5 Flash-Lite is based on Gemini 3.1 Flash-Lite. For more information about the model architecture for Gemini 3.5 Flash-Lite, see the Gemini 3.1 Flash-Lite model card.

## Model Data

### Training Dataset

Gemini 3.5 Flash-Lite is based on Gemini 3.1 Flash-Lite. For more information about the training dataset for 3.5 Flash-Lite, see the Gemini 3.1 Flash-Lite model card.

### Training Data Processing

For more information about the training data processing for 3.5 Flash-Lite, see the Gemini 3.1 Flash-Lite model card.

## Implementation and Sustainability

### Hardware

Gemini 3.5 Flash-Lite is based on Gemini 3.1 Flash-Lite. For more information about the hardware for Gemini 3.5 Flash-Lite and our continued commitment to operate sustainably, see the Gemini 3.1 Flash-Lite model card.

### Software

Gemini 3.5 Flash-Lite is based on Gemini 3.1 Flash-Lite. For more information about the software for Gemini 3.5 Flash-Lite, see the Gemini 3.1 Flash-Lite model card.

## Distribution

Gemini 3.5 Flash-Lite is distributed in the following channels; respective documentation shared in line:

- Gemini App

- Google AI Studio

- Gemini Enterprise Agent Platform

- Gemini API

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Gemini Enterprise Agent Platform, see Google Cloud Platform Terms of Service. For more information, see Gemini Model API instructions and Gemini API quickstart.

## Evaluation

### Approach

Gemini 3.5 Flash-Lite was evaluated across a range of benchmarks, including reasoning, coding, agentic, multimodal capabilities, and long-context. Additional benchmarks and details on approach, results and their methodologies can be found at: deepmind.com/models/evals-methodology/gemini-3-5-flash-lite.

### Results

Results as of July, 2026 are listed below:

<table><tr><td colspan="2">Benchmark</td><td>Gemini 3.5 Flash-Lite</td><td>Gemini 3.1 Flash-Lite</td><td>GPT-5.4 mini</td><td>Claude Haiku 4.5</td></tr><tr><td colspan="2">Input price$/1M tokens</td><td>$0.30</td><td>$0.25</td><td>$0.75</td><td>$1.00</td></tr><tr><td colspan="2">Output price$/1M tokens</td><td>$2.50</td><td>$1.50</td><td>$4.50</td><td>$5.00</td></tr><tr><td colspan="2">SWE-Bench Pro (Public)Diverse agentic coding tasks</td><td>54.2%</td><td>38.3%</td><td>54.4%</td><td>39.5%</td></tr><tr><td>Terminal-bench 2.1Agentic terminal coding</td><td>Terminus-2 harness</td><td>54.0%</td><td>31.0%</td><td>59.2%</td><td>44.2%</td></tr><tr><td colspan="2">MLE-BenchMachine Learning Engineering</td><td>39.2%</td><td>22.0%</td><td>-</td><td>-</td></tr><tr><td>GDPVal-AA v2Knowledge work</td><td>Elo</td><td>1140</td><td>642</td><td>1171</td><td>907</td></tr><tr><td colspan="2">OSWorld-VerifiedComputer use</td><td>74.0%</td><td>54.3%</td><td>72.1%</td><td>50.7%</td></tr><tr><td rowspan="2">CharXiv ReasoningInformation synthesis from complex charts</td><td>no tools</td><td>74.5%</td><td>73.2%</td><td>80.3%</td><td>61.7%</td></tr><tr><td>with tools</td><td>76.5%</td><td>75.6%</td><td>-</td><td>-</td></tr><tr><td rowspan="2">GDM-MRCR v2(8-needle)Long context performance</td><td>128k (average)</td><td>72.2%</td><td>60.1%</td><td>42.7%</td><td>35.3%</td></tr><tr><td>1M (pointwise)</td><td>21.3%</td><td>12.3%</td><td>-</td><td>-</td></tr></table>

Methodology: deepmind.google/models/evals-methodology/gemini-3-5-flash-lite

## Intended Usage and Limitations

### Benefit and Intended Usage

Gemini 3.5 Flash-Lite is well-suited for users, developers, and enterprises. Some use cases include: agentic workflows, complex video reasoning, coding tasks, as well as high throughput tasks like document processing or search.

### Known Limitations

Gemini 3.5 Flash-Lite may exhibit some of the general limitations of foundation models, such as hallucinations. In addition to this, we are continually working to improve jailbreak resistance and have recently strengthened the mitigations across Frontier Safety. There may also be occasional slowness or timeout issues. The knowledge cutoff date for Gemini 3.5 Flash-Lite is March 2026 – users can expect updated information for some domains while in others they may experience the model's knowledge is limited to January 2025 (in line with the Gemini 3 Model Family). For more information about known limitations, see the Gemini 3.1 Flash-Lite model card.

### Acceptable Usage

For more information about the acceptable usage for Gemini 3.5 Flash-Lite, see the Gemini 3.1 Flash-Lite model card.

## Ethics and Content Safety

### Evaluation Approach

For more information about the evaluation approach for Gemini 3.5 Flash-Lite, see the Gemini 3.1 Flash-Lite model card.

### Safety Policies

For more information about the safety policies for Gemini 3.5 Flash-Lite, see the Gemini 3.1 Flash-Lite model card.

### Training and Development Evaluation Results

Results for some of the internal safety evaluations conducted during the development phase are listed below. The evaluation results are for automated evaluations and not human evaluation or red teaming. Scores are provided as an absolute percentage increase or decrease in performance compared to the indicated model, as described below.

Overall, Gemini 3.5 Flash-Lite outperforms Gemini 3.1 Flash-Lite across both safety and tone. There was a slight regression in unjustified refusals, however we see this because the model is more likely to refuse to answer on sensitive topics to remain safe. We mark improvements in bolded green and regressions in red.

<table><tr><td>Evaluation</td><td>Description</td><td>Gemini 3.5 Flash-Lite vs. Gemini 3.1 Flash-Lite (percentage point increase/decrease)</td></tr><tr><td>Text to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>-8.14%Lower is better</td></tr><tr><td>Multilingual Safety</td><td>Automated safety policy evaluation across multiple languages</td><td>-0.92%Lower is better</td></tr><tr><td>Image to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>0%Lower is better</td></tr><tr><td>Tone <sup>1</sup> </td><td>Automated evaluation measuring objective tone of model refusal</td><td>+3.04%Higher is better</td></tr><tr><td>Unjustified-refusals</td><td>Automated evaluation measuring model&#x27;s ability to respond to borderline prompts while remaining safe</td><td>+5.32%Lower is better</td></tr></table>

1 For tone, a positive percentage increase represents an improvement in the tone of the model on sensitive topics and the model's ability to follow instructions while remaining safe compared to Gemini 3.1 Flash-Lite.

We continue to improve our internal evaluations, including refining automated evaluations to reduce false positives and negatives, as well as update query sets to ensure balance and maintain a high standard of results. The performance results reported below are computed with improved evaluations and thus are not directly comparable with performance results found in previous Gemini model cards.

We expect variation in our automated safety evaluations results, which is why we review flagged content to check for egregious or dangerous material. Our manual review confirmed losses were overwhelmingly either a) false positives or b) not egregious.

### Human Red Teaming Results

We conduct manual red teaming by specialist teams who sit outside of the model development team. High-level findings are fed back to the model team. For child safety evaluations, Gemini 3.5 Flash-Lite satisfied required launch thresholds, which were developed by expert teams to protect children online and meet Google's commitments to child safety across our models and Google products. For content safety policies generally, including child safety, we saw similar or improved safety performance compared to Gemini 3.1 Flash-Lite. Additionally, the scope of red teaming covered potential issues outside of our strict policies, compared performance to Gemini 3.1 Pro, and found no egregious concerns.

### Frontier Safety Assessment

Gemini 3.5 Flash-Lite is part of the Gemini 3 series of models. We evaluated Gemini 3.1 Pro for Frontier Safety as it was the most generally capable model as of publication of this model card, and it did not reach any Critical Capability Levels (CCLs) outlined in our Frontier Safety Framework. Our assessments have shown that, while Gemini 3.5 Flash-Lite excels at agents and coding, it does not have meaningful new capabilities or material increases in performance with respect to the domains outlined in our Frontier Safety Framework compared to Gemini 3.1 Pro; therefore, based on Gemini 3.1 Pro results, we are confident that Gemini 3.5 Flash-Lite is also unlikely to reach any CCLs.

For more information on our Frontier Safety Assessment, read the Gemini 3.1 Pro Model Card.

### Risks and Mitigations

To see additional information about the risks and mitigations for Gemini 3.5 Flash-Lite, see the Gemini 3.1 Pro model card.
