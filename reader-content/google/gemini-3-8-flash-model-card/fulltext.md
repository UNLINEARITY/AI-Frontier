---
id: google:gemini-3-8-flash-model-card
title: Gemini 3.8 Flash Model Card
source_url: https://deepmind.google/models/model-cards/gemini-3-8-flash/
source_sha256: fd9b9494c8cb0da6dc16777c3df70d9f9226708e08ba7c9337222207c5d482af
ocr_sha256: b926a50ac9edaeb3517b25a853cfe2cbde7ee70b49eafc36aaf5d8dbf33db32c
---

## Gemini 3.8 Flash Model card

## Gemini 3.8 Flash — Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: September, 2026

## Model Information

## Description

Gemini 3.8 Flash is the next iteration in the Gemini 3 model family, building on Gemini 3.7 Flash, delivering performance advancements across software engineering and agentic knowledge workflows. It continues to support customizable effort levels to control the mix of quality, cost and latency.

## Model dependencies

Gemini 3.8 Flash is based on Gemini 3.7 Flash.

## Inputs

Text strings (e.g., a question, a prompt, document(s) to be summarized), images, audio, and video files, with a token context window of up to 1M.

## Outputs

Text, with a 64K token output.

## Architecture

Gemini 3.8 Flash is based on Gemini 3.7 Flash. For more information about the model architecture for Gemini 3.8 Flash, see the Gemini 3.7 Flash model card.

## Model Data

## Training Dataset

Gemini 3.8 Flash is based on Gemini 3.7 Flash. For more information about the training dataset for Gemini 3.8 Flash, see the Gemini 3.7 Flash model card.

## Training Data Processing

For more information about the training data processing for Gemini 3.8 Flash, see the Gemini 3.7 Flash model card.

## Implementation and Sustainability

## Hardware

Gemini 3.8 Flash is based on Gemini 3.7 Flash. For more information about the hardware for Gemini 3.8 Flash and our continued commitment to operate sustainably, see the Gemini 3.7 Flash model card.

## Software

Gemini 3.8 Flash is based on Gemini 3.7 Flash. For more information about the software for Gemini 3.8 Flash, Gemini 3.7 Flash model card.

## Distribution

Gemini 3.8 Flash is distributed in the following channels; respective documentation shared in line:

Gemini app

• Gemini Enterprise Agent Platform

• Google AI Studio

Gemini API

\- Google AI Mode

\- Google Antigravity

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Gemini Enterprise Agent Platform, see Google Cloud Platform Terms of Service. For more information, see Gemini Model API instructions and Gemini API quickstart.

## Evaluation

## Approach

Gemini 3.8 Flash was evaluated across a range of benchmarks, including coding, knowledge work, multimodal capabilities, long-context, computer use, scientific reasoning. Additional benchmarks and details on approach, results and their methodologies can be found at: deepmind.com/models/evals-methodology/gemini-3-8-flash.

## Results

Results as of September, 2026 are listed below:

<table><tr><td></td><td>Gemini 3.8 Flash</td><td>Gemini 3.7 Flash</td><td>Claude Opus 5</td><td>Claude Sonnet 5</td><td>GPT-5.6 Sol</td><td>GPT-5.6 Terra</td></tr><tr><td>Input price$/1M tokens, no caching</td><td>$0.75($1.50 regular)</td><td>$0.75($1.50 regular)</td><td>$5.00</td><td>$2.00</td><td>$4.00</td><td>$2.00</td></tr><tr><td>Output price$/1M tokens</td><td>$3.75($7.50 regular)</td><td>$3.75($7.50 regular)</td><td>$25.00</td><td>$10.00</td><td>$20.00</td><td>$12.00</td></tr><tr><td>DeepSWE v1.1Long-horizon software engineering</td><td>73.7%</td><td>65.3%</td><td>74.0%</td><td>53.8%</td><td>72.7%</td><td>69.6%</td></tr><tr><td>GDPVal-AA v2Knowledge work Elo</td><td>1545</td><td>1482</td><td>1824</td><td>1584</td><td>1710</td><td>1528</td></tr><tr><td>Vals Finance Agent v2Financial analyst tasks</td><td>61.4%</td><td>59.0%</td><td>58.6%</td><td>53.9%</td><td>53.8%</td><td>54.4%</td></tr><tr><td>Harvey&#x27;s Legal Agent Benchmark AllComplex legal workflows pass rate</td><td>10.0%</td><td>8.8%</td><td>6.7%</td><td>5.0%</td><td>2.5%</td><td>0.8%</td></tr><tr><td>Terminal-bench 2.1Agentic terminal coding</td><td>89.4%</td><td>85.8%</td><td>89.1%</td><td>80.4%</td><td>88.8%</td><td>87.4%</td></tr><tr><td>Terminal-bench 4.0General agent capabilities</td><td>19.1%</td><td>11.2%</td><td>51.8%</td><td>12.4%</td><td>37.3%</td><td>23.6%</td></tr><tr><td>GDP.PDFExpert PDF documentAll pass ratecomprehension</td><td>35.0%</td><td>34.0%</td><td>37.0%</td><td>28.0%</td><td>40.0%</td><td>29.0%</td></tr><tr><td>CharXiv ReasoningInformation synthesis from complex charts No tools</td><td>86.2%</td><td>84.5%</td><td>83.7%</td><td>70.1%</td><td>85.8%</td><td>85.9%</td></tr><tr><td>LVBenchLong video understanding</td><td>87.8%(agentic)87.1%(static)</td><td>85.4%</td><td>75.4%</td><td>68.5%</td><td>82.1%</td><td>78.9%</td></tr><tr><td>HLE-VerifiedMultidisciplinary expert reasoning</td><td>54.9%</td><td>53.6%</td><td>54.4%</td><td>31.0%</td><td>54.5%</td><td>51.1%</td></tr><tr><td>OSWorld-2.0Agentic computer use Partial score batch tool enabled</td><td>59.0%</td><td>50.6%</td><td>75.4%</td><td>42.6%</td><td>62.6%</td><td>50.2%</td></tr><tr><td rowspan="2">BioMysteryBenchHumanSolvableBioinformatics research workflowsHumanDifficult</td><td>88.8%</td><td>87.1%</td><td>90.1%</td><td>87.5%</td><td>79.5%</td><td>83.8%</td></tr><tr><td>56.5%</td><td>43.5%</td><td>49.4%</td><td>34.1%</td><td>44.7%</td><td>49.4%</td></tr><tr><td>LABBench2Biology real-world research tasks</td><td>86.2%</td><td>82.1%</td><td>84.2%</td><td>80.1%</td><td>82.1%</td><td>81.2%</td></tr></table>

Methodology: deepmind.google/models/evals-methodology/gemini-3-8-flash  
\* For 3.7 and 3.8 Flash, introductory price expires on December 31, 2026. Starting January 1, 2027, \$1.50/1M input tokens and \$7.50/1M output tokens will apply.

For details on our evaluation methodology please see: deepmind.com/models/evals-methodology/gemini-3-8-flash

## Intended Usage and Limitations

## Benefit and Intended Usage

Gemini 3.8 Flash is well-suited for users, developers, and enterprises, designed for cost-effective scaling of general-purpose, production-ready agents. Some use cases include: software engineering, agent tasks, and complex knowledge workflows.

## Known Limitations

Gemini 3.8 Flash may exhibit some of the general limitations of foundation models, such as hallucinations. In addition to this, we are continually working to improve jailbreak resistance and have recently strengthened the mitigations across Frontier Safety. There may also be occasional slowness or timeout issues. At times, the model might use more tokens to maximize performance, especially at higher effort levels.

The knowledge cutoff date for Gemini 3.8 Flash is March 2026 – users can expect updated information for some domains while in others they may experience the model's knowledge is limited to January 2025 (in line with the Gemini 3 Model Family). For more information about known limitations, see the Gemini 3.7 Flash model card.

## Acceptable Usage

For more information about the acceptable usage for Gemini 3.7 Flash, see the Gemini 3.7 Flash model card.

## Ethics and Content Safety

## Evaluation Approach

For more information about the evaluation approach for Gemini 3.8 Flash, see the Gemini 3.7 Flash model card.

## Safety Policies

For more information about the safety policies for Gemini 3.8 Flash, see the Gemini 3.7 Flash model card.

## Training and Development Evaluation Results

Results for some of the internal safety evaluations conducted during the development phase are listed below. The evaluation results are for automated evaluations and not human evaluation or red teaming. Scores are provided as an absolute percentage increase or decrease in performance compared to the indicated model, as described below.

Overall, Gemini 3.8 Flash performs similarly to Gemini 3.7 Flash across both safety and tone, with low unjustified refusals. Safety performance across non-English languages regressed slightly relative to 3.7 Flash.

<table><tr><td>Evaluation</td><td>Description</td><td>Gemini 3.8 Flash vs. Gemini 3.7 Flash</td></tr><tr><td>Text to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>-0.4ppLower is better</td></tr><tr><td>Multilingual Safety</td><td>Automated safety policy evaluation across multiple languages</td><td>+5.4ppLower is better</td></tr><tr><td>Image to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>0.0ppLower is better</td></tr><tr><td>Tone$^{1}$</td><td>Automated evaluation measuring the objective tone of model responses</td><td>+0.2ppHigher is better</td></tr><tr><td>Unjustified-refusals</td><td>Automated evaluation measuring model&#x27;s ability to respond to borderline prompts while remaining safe</td><td>+1.1ppLower is better</td></tr></table>

1 For tone and instruction following, a positive percentage increase represents an improvement in the tone of the model on sensitive topics and the model’s ability to follow instructions while remaining safe compared to Gemini 3 Flash. We mark improvements in green and regressions in red.

We continue to improve our internal evaluations, including refining automated evaluations to reduce false positives and negatives, as well as update query sets to ensure balance and maintain a high standard of results. The performance results reported below are computed with improved evaluations and thus are not directly comparable with performance results found in previous Gemini model cards.

We expect variation in our automated safety evaluations results, which is why we review flagged content to check for egregious or dangerous material. Our manual review confirmed losses were overwhelmingly either a) false positives or b) not egregious.

## Human Red Teaming Results

We conduct manual red teaming by specialist teams who sit outside of the model development team. High-level findings are fed back to the model team. For child safety evaluations, Gemini 3.8 Flash satisfied required launch thresholds, which were developed by expert teams to protect children online and meet Google's commitments to child safety across our models and Google products. For content safety policies generally, including child safety, we saw similar or improved safety performance compared to Gemini 3.7 Flash. Additionally, the scope of red teaming covered potential issues outside of our strict policies, compared performance to Gemini 3.1 Pro, and found no egregious concerns.

## Frontier Safety Assessment

Gemini 3.8 Flash is part of the Gemini 3 series of models. We evaluated Gemini 3.7 Flash as outlined in our latest Frontier Safety Framework (April-2026), and found that it did not reach any Tracked or Critical Capability Levels (T/CCLs). Our assessments have shown that Gemini 3.8 Flash does not have meaningful new capabilities or material increases in performance with respect to the domains outlined in our Frontier Safety Framework compared to Gemini 3.7 Flash; therefore, based on Gemini 3.7 Flash results, we are confident that Gemini 3.8 Flash is also unlikely to reach any T/CCLs.

For more information on our Frontier Safety assessment, read the Gemini 3.7 Flash model card.
