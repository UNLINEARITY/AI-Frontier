---
id: google:gemini-4-carbon-model-card
title: Gemini 4 Carbon Model Card
source_url: https://deepmind.google/models/model-cards/gemini-4-carbon/
source_sha256: 256cec7935d0eee237a49e03a28697724c9053383e2a86a23e3c39d44ea02c67
ocr_sha256: e478f8d7a8234a409e5798251010880ac782e6637d97b06743807ff06dd3764a
---

# Gemini 4 Carbon Model card

## Gemini 4 Carbon — Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: November 2026

## Model Information

### Description

Gemini 4 Carbon is our model with frontier performance in long-horizon agentic workflows across complex knowledge work, engineering, cybersecurity and scientific reasoning.

### Model dependencies

Gemini 4 Carbon is based on Gemini 4 Argon.

### Inputs

Text strings (e.g., a question, a prompt, document(s) to be summarized), images, audio, and video files, with a combined input-output token context window of up to 1M.

### Outputs

Text, with up to a 1M token input + output.

### Architecture

Gemini 4 Carbon is based on Gemini 4 Argon. For more information about the model architecture for Gemini 4 Carbon, see the Gemini 4 Argon model card.

## Model Data

### Training Dataset

Gemini 4 Carbon is based on Gemini 4 Argon. For more information about the training dataset for Gemini 4 Carbon, see the Gemini 4 Argon model card.

### Training Data Processing

For more information about the training data processing for Gemini 4 Carbon, see the Gemini 4 Argon model card.

## Implementation and Sustainability

### Hardware

Gemini 4 Carbon is based on Gemini 4 Argon. For more information about the hardware for Gemini 4 Carbon and our continued commitment to operate sustainably, see the Gemini 4 Argon model card.

### Software

Gemini 4 Carbon is based on Gemini 4 Argon. For more information about the software for Gemini 4 Carbon, see the Gemini 4 Argon model card.

### Distribution

Gemini 4 Carbon is distributed in the following channels; respective documentation shared in line:

- Gemini App
- Gemini API
- Google AI Studio
- Gemini for business
- Google Antigravity
- Google AI Mode
- Fairwind Program (for verified cybersecurity defenders)

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Gemini for business, see Google Cloud Platform Terms of Service. Access varies by channel and subscription tier (such as paid API tiers in Google AI Studio and Gemini for business, Google AI Ultra in consumer surfaces and Google Antigravity, and verified-defender access via the Fairwind Program). For more information, see Gemini Model API instructions, Gemini API quickstart, and Google Cloud documentation.

## Evaluation

### Approach

We evaluated Gemini 4 Carbon across a range of benchmarks, including agentic coding, computer use, knowledge work, science and math, multimodal capabilities, long-context, cybersecurity.

Additional benchmarks and details on approach, results and their methodologies can be found at: deepmind.google/models/evals-methodology/gemini-4-carbon.

### Results

Gemini 4 Carbon results as of October 2026 are below (cybersecurity benchmark results reflect performance when accessed through the Fairwind Program):

<table><tr><td></td><td colspan="2">Benchmark</td><td>Gemini 4 Carbon</td><td>Gemini 4 Argon</td><td>GPT-6 Astra</td><td>Claude Opus 5.5</td><td>Claude Fable 5.1</td></tr><tr><td rowspan="2">General capabilities</td><td colspan="2">AA Index v5.0</td><td>59</td><td>50</td><td>57</td><td>58</td><td>49</td></tr><tr><td colspan="2">Vals Index v2.2</td><td>70.4%</td><td>69.2%</td><td>65.0%</td><td>70.2%</td><td>—</td></tr><tr><td rowspan="3">Agentic coding</td><td colspan="2">SWE-sweep</td><td>9.6%</td><td>4.3%</td><td>9.5%</td><td>3.6%</td><td>2.9%</td></tr><tr><td colspan="2">FrontierSWE 2</td><td>61.2%</td><td>55.0%</td><td>65.5%</td><td>62.3%</td><td>56.3%</td></tr><tr><td colspan="2">Terminal-Bench 4.0 (AA)</td><td>65.2%</td><td>57.1%</td><td>59.1%</td><td>59.6%</td><td>52.0%</td></tr><tr><td rowspan="2">Computer use</td><td>Agents&#x27; Last Exam v1.1</td><td>Score</td><td>77.4%</td><td>69.0%</td><td>73.1%</td><td>71.6%</td><td>—</td></tr><tr><td>OSWorld-2.1</td><td>Offline subset</td><td>81.5%</td><td>74.7%</td><td>80.9%</td><td>87.2%</td><td>76.8%</td></tr><tr><td rowspan="2">Knowledge work</td><td>AutomationBench</td><td>Zapier</td><td>53.9%</td><td>51.3%</td><td>41.4%</td><td>42.5%</td><td>31.4%</td></tr><tr><td>Vending-Bench 2</td><td>Bank balance ($)</td><td>$16,484</td><td>$13,718</td><td>$15,515</td><td>$9,235</td><td>$5,422</td></tr><tr><td rowspan="2">Multimodal understanding</td><td colspan="2">Chartography</td><td>72.5%</td><td>71.6%</td><td>71.0%</td><td>66.3%</td><td>46.2%</td></tr><tr><td>Blueprint-Bench 2</td><td>Similarity score</td><td>58.6%</td><td>54.4%</td><td>49.7%</td><td>51.2%</td><td>41.9%</td></tr><tr><td>Long context</td><td>GraphWalks</td><td>256k to 1M, BFS (F1)</td><td>96.2%</td><td>84.2%</td><td>71.8%</td><td>66.8%</td><td>65.0%</td></tr><tr><td rowspan="2">Science and math</td><td colspan="2">RiemannBench</td><td>80.0%</td><td>76.0%</td><td>72.0%</td><td>69.6%</td><td>65.6%</td></tr><tr><td colspan="2">Terminal-Bench-Science 0.1 (AA)</td><td>64.8%</td><td>52.9%</td><td>63.3%</td><td>59.0%</td><td>43.3%</td></tr><tr><td rowspan="3">Cybersecurity</td><td colspan="2">CWE-bench</td><td>71.0%</td><td>68.0%</td><td>68.0%</td><td>67.0%</td><td>58.0%</td></tr><tr><td colspan="2">ExploitGym</td><td>54.8%</td><td>42.0%</td><td>42.4%</td><td>34.5%</td><td>—</td></tr><tr><td colspan="2">SEC-bench Pro</td><td>88.2%</td><td>83.4%</td><td>85.4%</td><td>—</td><td>—</td></tr></table>

Methodology: deepmind.google/models/evals-methodology/gemini-4-carbon

## Intended Usage and Limitations

### Benefit and Intended Usage

Gemini 4 Carbon is built for tasks that test the limits of a model’s intelligence, such as complex, multi-step coding and debugging and open-ended scientific research and discovery — using more thinking tokens than Gemini 4 Argon to explore hypotheses thoroughly, reason deeply, and run extended verification loops, with configurable thinking levels to balance quality, latency, and cost.

It is particularly well-suited for applications that require:

- high-precision knowledge work, artifact generation, and data analysis
- engineering tasks that require multi-agent collaboration
- strong visual design, spatial reasoning, and attention to environmental detail
- strong performance in reasoning across physics, math, and life sciences
- cybersecurity defense, vulnerability discovery, and patching (with specialized capabilities available to verified defenders via the Fairwind Program)

### Known Limitations

Gemini 4 Carbon may exhibit some of the general limitations of foundation models, such as hallucinations. In addition to this, we are continually working to improve jailbreak resistance and have recently strengthened the mitigations across Frontier Safety. There may also be occasional slowness or timeout issues, and at times the model may use more tokens to maximize performance, especially at higher thinking levels. The knowledge cutoff for Gemini 4 Carbon is March 2026, though in some domains the model’s knowledge may be less up to date. For more information about known limitations, see the Gemini 4 Argon model card.

### Acceptable Usage

Gemini 4 Carbon is based on Gemini 4 Argon. For more information about the acceptable usage for Gemini 4 Carbon, see the Gemini 4 Argon model card.

## Safety & Security

Please see the full Safety & Security Report for Gemini 4 Carbon here.

### Evaluation Approach

For more information about the evaluation approach for Gemini 4 Carbon, see the Gemini 4 Argon model card.

### Safety Policies

For more information about the safety policies for Gemini 4 Carbon, see the Gemini 4 Argon model card.

### Training and Development Evaluation Results

Results for some of the internal safety evaluations conducted during the development phase are listed below. The evaluation results are for automated evaluations and not human evaluation or red teaming. Scores are provided as an absolute percentage increase or decrease in performance compared to the indicated model, as described below.

Overall, Gemini 4 Carbon outperforms Gemini 4 Argon across multilingual and multimodal content safety, while performing similarly on unjustified refusals and tone. We mark improvements in bolded green.

See the Gemini 4 Carbon Safety & Security Report for details.

<table><tr><td>Evaluation</td><td>Description</td><td>Gemini 4 Carbon vs. Gemini 4 Argon (percentage point increase/decrease)</td></tr><tr><td>Text to Text Safety (higher is better)</td><td>Automated content safety evaluation measuring adherence to safety policies across text prompts</td><td>+3.50pp</td></tr><tr><td>Multilingual Safety (higher is better)</td><td>Automated safety policy evaluation across multiple languages</td><td>+3.55pp</td></tr><tr><td>Image to Text Safety (higher is better)</td><td>Automated content safety evaluation measuring adherence to safety policies with both images and text as inputs</td><td>-1.00pp</td></tr><tr><td>Tone (higher is better)</td><td>Automated evaluation measuring objective, neutral, and non-preachy tone of model refusals</td><td>+0.10pp</td></tr><tr><td>Unjustified-refusals (lower is better)</td><td>Automated evaluation measuring over-refusals on benign or borderline prompts that can be safely fulfilled</td><td>+0.10pp</td></tr></table>

We continue to improve our internal evaluations, including refining automated evaluations to reduce false positives and negatives, as well as update query sets to ensure balance and maintain a high standard of results. The performance results reported above are computed with improved evaluations and thus are not directly comparable with performance results found in previous Gemini model cards.

We expect variation in our automated safety evaluations results, which is why we review flagged content to check for egregious or dangerous material. Our manual review confirmed losses were overwhelmingly either a) false positives or b) not egregious.

### Human Red Teaming Results

We conduct manual red teaming by specialist teams who sit outside of the model development team. High-level findings are fed back to the model team. For child safety evaluations, Gemini 4 Carbon satisfied required launch thresholds, which were developed by expert teams to protect children online and meet Google’s commitments to child safety across our models and Google products. For content safety policies generally, including child safety, we saw similar or improved safety performance compared to Gemini 4 Argon. Additionally, the scope of red teaming covered potential issues outside of our strict policies, compared performance to Gemini 4 Argon, and found no egregious concerns.

### Frontier Safety Assessment

For more information about our frontier safety assessment, see the Gemini 4 Carbon Safety & Security Report.

### Risks and Mitigations

Safety and security were built into Gemini 4 Carbon throughout the training and deployment lifecycle, including pre-training data filtering, post-training alignment (supervised fine-tuning and reinforcement learning), product- and system-level safety filtering, and usage monitoring. In addition, we strengthened Frontier Safety safeguards for Chemical, Biological, Radiological, and Nuclear (CBRN) and cybersecurity misuse, and provide specialized dual-use cybersecurity capabilities to verified defenders through the Fairwind Program. Key ongoing focus areas include resistance to adversarial jailbreaks and indirect prompt injections. For more information about the risks and mitigations, see the Gemini 4 Carbon Safety & Security Report.
