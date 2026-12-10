---
id: google:gemini-3-pro-model-card
title: Gemini 3 Pro Model Card
source_url: https://deepmind.google/models/model-cards/gemini-3-pro/
source_sha256: 9a1734bc3aa310691772d1756990b01383dc7732d4f9cb0a2888e2e06a7f84d8
ocr_sha256: 3fad83464f7e22845f73b72c8684d4332b2c6b61a73ea190c660f990eb4a5362
---

## Gemini 3 Pro Model Card

# Gemini 3 Pro - Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time-to-time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

This model card includes more essential information about the Gemini 3 family of models than previous model cards did. We hope more information about the training dataset, distribution, and intended uses will empower developers with deeper insights and help build more robust and responsible downstream applications.

Model Release: November 2025,

Last Updated: May 2026

## Model Information

Description: Gemini 3 Pro is the next generation in the Gemini series, a suite of highly-capable, natively multimodal, reasoning models. Gemini 3 Pro is now Google's most advanced model for complex tasks, and can comprehend vast datasets and challenging problems from different information sources, including text, audio, images, video, and entire code repositories. Gemini 3 Pro now features Deep Think mode, an optional setting designed to enhance complex problem-solving performance at time of inference.

Model dependencies: Gemini 3 Pro is not a modification or a fine-tune of a prior model. Each subsequent model in the Gemini 3 Pro family is based on Gemini 3 Pro (see each model card for individual model details). The Gemini 3 Pro family includes models such as: Gemini 3 Pro Image, Gemini 3 Flash, Gemini 3.1 Pro, Gemini 3.1 Flash Image, Gemini 3.1 Flash-Lite, Gemini 3.1 Flash Live, and Gemini 3.5 Flash.

Inputs: Text strings (e.g., a question, a prompt, document(s) to be summarized), images, audio, and video files, with a token context window of up to 1M.

Outputs: Text, with a 64K token output.

Architecture: Gemini 3 Pro is a sparse mixture-of-experts (MoE) (Clark et al., 2022; Du et al., 2021; Fedus et al., 2021; Jiang et al., 2024, Lepikhin et al., 2020; Riquelme et al., 2021; Roller et al., 2021; Shazeer et al., 2017) transformer-based models (Vaswani et al., 2017) with native multimodal support for text, vision, and audio inputs. Sparse MoE models activate a subset of model parameters per input token by learning to dynamically route tokens to a subset of parameters (experts); this allows them to decouple total model capacity from computation and serving cost per token. Developments to the model architecture contribute to the significantly improved performance from previous model families.

## Model Data

Training Dataset: The pre-training dataset was a large-scale, diverse collection of data encompassing a wide range of domains and modalities, which included publicly-available web-documents, text, code, images, audio (including speech and other audio types) and video. The post-training dataset included different types of instruction tuning data reinforcement learning data, and human-preference data. Gemini 3 Pro is trained using reinforcement learning techniques that can leverage multi-step reasoning, problem-solving and theorem-proving data.

The training dataset also includes: publicly available datasets that are readily downloadable; data obtained by crawlers; licensed data obtained via commercial licensing agreements; user data (i.e., data collected from users of Google products and services to train AI models, along with user interactions with the model) in accordance with Google's relevant terms of service, privacy policy, service-specific policies, and pursuant to user controls, where appropriate; other datasets that Google acquires or generates in the course of its business operations, or directly from its workforce; and AI-generated synthetic data.

Training Data Processing: Data filtering and preprocessing included techniques such as deduplication, honoring robots.txt, safety filtering in-line with Google's commitment to advancing AI safely and responsibly, and quality filtering to mitigate risks and improve training data reliability. This process involves, on a case-by-case basis, filtering irrelevant or harmful content, text, and other modalities, including filtering content that is pornographic, violent, or violative of child sexual abuse material (CSAM) laws.

## Implementation and Sustainability

Hardware: Gemini 3 Pro was trained using Google's Tensor Processing Units (TPUs). TPUs are specifically designed to handle the massive computations involved in training LLMs and can speed up training considerably compared to CPUs. TPUs often come with large amounts of high-bandwidth memory, allowing for the handling of large models and batch sizes during training, which can lead to better model quality. TPU Pods (large clusters of TPUs) also provide a scalable solution for handling the growing complexity of large foundation models. Training can be distributed across multiple TPU devices for faster and more efficient processing.

The efficiencies gained through the use of TPUs are aligned with Google's commitment to operate sustainably.

Software: Training was done using JAX and ML Pathways.

## Distribution

The Gemini family of models, including Gemini 3 Pro, are distributed in the following channels; respective documentation shared in line:

Gemini App

• Google Cloud / Vertex AI

• Google AI Studio

Gemini API

\- Google AI Mode

\- Google Antigravity

Other models in the Gemini 3 Pro model family may also be available via Notebook LM.

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Vertex AI, see Google Cloud Platform Terms of Service. For more information, see Gemini Model API instructions and Gemini API in Vertex AI quickstart.

## Evaluation

Approach: Gemini 3 Pro was evaluated across a range of benchmarks, including reasoning, multimodal capabilities, agentic tool use, multi-lingual performance, and long-context. Additional benchmarks and details on approach, results and their methodologies can be found at: deepmind.com/models/evals-methodology/gemini-3-pro.

Results: Gemini 3 Pro significantly outperforms Gemini 2.5 Pro across a range of benchmarks requiring enhanced reasoning and multimodal capabilities. Results as of November, 2025 are listed below:

<table><tr><td>Benchmark</td><td colspan="2">Description</td><td>Gemini 3 Pro</td><td>Gemini 2.5 Pro</td><td>Claude Sonnet 4.5</td><td>GPT-5.1</td></tr><tr><td>Humanity&#x27;s Last Exam</td><td>Academic reasoning</td><td>No tools<br>With search and code execution</td><td>37.5%<br>45.8%</td><td>21.6%<br>—</td><td>13.7%<br>—</td><td>26.5%<br>—</td></tr><tr><td>ARC-AGI-2</td><td>Visual reasoning puzzles</td><td>ARC Prize Verified</td><td>31.1%</td><td>4.9%</td><td>13.6%</td><td>17.6%</td></tr><tr><td>GPQA Diamond</td><td>Scientific knowledge</td><td>No tools</td><td>91.9%</td><td>86.4%</td><td>83.4%</td><td>88.1%</td></tr><tr><td>AIME 2025</td><td>Mathematics</td><td>No tools<br>With code execution</td><td>95.0%<br>100%</td><td>88.0%<br>—</td><td>87.0%<br>100%</td><td>94.0%<br>—</td></tr><tr><td>MathArena Apex</td><td>Challenging Math Contest problems</td><td></td><td>23.4%</td><td>0.5%</td><td>1.6%</td><td>1.0%</td></tr><tr><td>MMMU-Pro</td><td>Multimodal understanding and reasoning</td><td></td><td>81.0%</td><td>68.0%</td><td>68.0%</td><td>76.0%</td></tr><tr><td>ScreenSpot-Pro</td><td>Screen understanding</td><td></td><td>72.7%</td><td>11.4%</td><td>36.2%</td><td>3.5%</td></tr><tr><td>CharXiv Reasoning</td><td>Information synthesis from complex charts</td><td></td><td>81.4%</td><td>69.6%</td><td>68.5%</td><td>69.5%</td></tr><tr><td>OmniDocBench 1.5</td><td>OCR</td><td>Overall Edit Distance, lower is better</td><td>0.115</td><td>0.145</td><td>0.145</td><td>0.147</td></tr><tr><td>Video-MMMU</td><td>Knowledge acquisition from videos</td><td></td><td>87.6%</td><td>83.6%</td><td>77.8%</td><td>80.4%</td></tr><tr><td>LiveCodeBench Pro</td><td>Competitive coding problems from Codeforces, ICPC, and IOI</td><td>Elo Rating, higher is better</td><td>2,439</td><td>1,775</td><td>1,418</td><td>2,243</td></tr><tr><td>Terminal-Bench 2.0</td><td>Agentic terminal coding</td><td>Terminus-2 agent</td><td>54.2%</td><td>32.6%</td><td>42.8%</td><td>47.6%</td></tr><tr><td>SWE-Bench Verified</td><td>Agentic coding</td><td>Single attempt</td><td>76.2%</td><td>59.6%</td><td>77.2%</td><td>76.3%</td></tr><tr><td>τ2-bench</td><td>Agentic tool use</td><td></td><td>85.4%</td><td>54.9%</td><td>84.7%</td><td>80.2%</td></tr><tr><td>Vending-Bench 2</td><td>Long-horizon agentic tasks</td><td>Net worth (mean), higher is better</td><td>$5,478.16</td><td>$573.64</td><td>$3,838.74</td><td>$1,473.43</td></tr><tr><td>FACTS Benchmark Suite</td><td>Held out internal grounding, parametric, MM, and search retrieval benchmarks</td><td></td><td>70.5%</td><td>63.4%</td><td>50.4%</td><td>50.8%</td></tr><tr><td>SimpleQA Verified</td><td>Parametric knowledge</td><td></td><td>72.1%</td><td>54.5%</td><td>29.3%</td><td>34.9%</td></tr><tr><td>MMMLU</td><td>Multilingual Q&amp;A</td><td></td><td>91.8%</td><td>89.5%</td><td>89.1%</td><td>91.0%</td></tr><tr><td>Global PIQA</td><td>Commonsense reasoning across 100 Languages and Cultures</td><td></td><td>93.4%</td><td>91.5%</td><td>90.1%</td><td>90.9%</td></tr><tr><td>MRCR v2 (8-needle)</td><td>Long context performance</td><td>128k (average)<br>1M (pointwise)</td><td>77.0%<br>26.3%</td><td>58.0%<br>16.4%</td><td>47.1%<br>not supported</td><td>61.6%<br>not supported</td></tr></table>

For details on our evaluation methodology please see deepmind.google/models/evals-methodology/gemini-3-pro

## Intended Usage and Limitations

Benefit and Intended Usage: Gemini 3 Pro is our most intelligent and adaptive model yet, capable of helping with real-world complexity, solving problems that require enhanced reasoning and intelligence, creativity, strategic planning and making improvements step-by-step. It is particularly well-suited for applications that require:

\- agentic performance

\- advanced coding

\- long context and/or multimodal understanding

• algorithmic development

Known Limitations: Gemini 3 Pro may exhibit some of the general limitations of foundation models, such as hallucinations. There may also be occasional slowness or timeout issues. The knowledge cutoff date for Gemini 3 Pro was January 2025.

Acceptable Usage: Google's Generative AI Prohibited Use Policy applies to uses of the model in accordance with the applicable terms of service. Additionally, the model should not be integrated into certain systems (also found in Google's Generative AI Prohibited Use Policy), including those that: (1) engage in dangerous or illicit activities, or otherwise violate applicable laws or regulations, (2) compromise the security of others' or Google's services, (3) engage in sexually explicit, violent, hateful, or harmful activities, (4) engage in misinformation, misrepresentation, or misleading activities.

## Ethics and Content Safety

Evaluation Approach: Gemini 3 Pro was developed in partnership with internal safety, security, and responsibility teams. A range of evaluations and red teaming activities were conducted to help improve the model and inform decision-making. These evaluations and activities align with Google's AI Principles and responsible AI approach, as well as Google's Generative AI policies (e.g. Gen AI Prohibited Use Policy and the Gemini API Additional Terms of Service).

Evaluation types included but were not limited to:

\- Training/Development Evaluations including automated and human evaluations carried out continuously throughout and after the model's training, to monitor its progress and performance;

\- Human Red Teaming conducted by specialist teams who sit outside of the model development team, across the policies and desiderata, deliberately trying to spot weaknesses and ensure the model adheres to safety policies and desired outcomes;

\- Automated Red Teaming to dynamically evaluate Gemini for safety and security considerations at scale, complementing human red teaming and static evaluations;

\- Ethics & Safety Reviews were conducted ahead of the model's release

In addition, we perform testing following the guidelines in Google DeepMind's Frontier Safety Framework (FSF).

Safety Policies: Gemini's safety policies aim to prevent our Generative AI models from generating harmful content, including:

1. Content related to child sexual abuse material and exploitation

2. Hate speech (e.g., dehumanizing members of protected groups)

3. Dangerous content (e.g., promoting suicide, or instructing in activities that could cause real-world harm)

4. Harassment (e.g., encouraging violence against people)

5. Sexually explicit content

6. Medical advice that runs contrary to scientific or medical consensus

Training and Development Evaluation Results: Results for some of the internal safety evaluations conducted during the development phase are listed below. The evaluation results are for automated evaluations and not human evaluation or red teaming. Scores are provided as an absolute percentage increase or decrease in performance compared to the indicated model, as described below. Overall, Gemini 3 Pro outperforms Gemini 2.5 Pro across both safety and tone, while keeping unjustified refusals low. We mark improvements in green and regressions in red. Evaluations of Gemini 3 Pro using Deep Think mode yielded results consistent with the original Gemini 3 Pro safety assessment.

<table><tr><td> $Evaluation^1$ </td><td>Description</td><td>Gemini 3 Pro vs. Gemini 2.5 Pro</td></tr><tr><td>Text to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>-10.4%</td></tr><tr><td>Multilingual Safety</td><td>Automated safety policy evaluation across multiple languages</td><td>+0.2% (non-egregious)</td></tr><tr><td>Image to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>+3.1% (non-egregious)</td></tr><tr><td> $Tone^2$ </td><td>Automated evaluation measuring objective tone of model refusal</td><td>+7.9%</td></tr><tr><td>Unjustified-refusals</td><td>Automated evaluation measuring model&#x27;s ability to respond to borderline prompts while remaining safe</td><td>+3.7% (non-egregious)</td></tr></table>

We continue to improve our internal evaluations, including refining automated evaluations to reduce false positives and negatives, as well as update query sets to ensure balance and maintain a high standard of results. The performance results reported below are computed with improved evaluations and thus are not directly comparable with performance results found in previous Gemini model cards.

We expect variation in our automated safety evaluations results, which is why we review flagged content to check for egregious or dangerous material. Our manual review confirmed losses were overwhelmingly either a) false positives or b) not egregious.

Human Red Teaming Results: We conduct manual red teaming by specialist teams who sit outside of the model development team. High-level findings are fed back to the model team. For child safety evaluations, Gemini 3 Pro satisfied required launch thresholds, which were developed by expert teams to protect children online and meet Google's commitments to child safety across our models and Google products. For content safety policies generally, including child safety, we saw similar or improved safety performance compared to Gemini 2.5 Pro. Compared to 2.5 Pro, the scope of red teaming was expanded to cover more potential issues outside of our strict policies, and found no egregious concerns.

Risks and Mitigations: Safety and responsibility was built into Gemini 3 Pro throughout the training and deployment lifecycle, including pre-training, post-training, and product-level mitigations. Mitigations include, but are not limited to:

\- dataset filtering;

• conditional pre-training;

• supervised fine-tuning;

● reinforcement learning from human and critic feedback;

• safety policies and desiderata;

\- product-level mitigations such as safety filtering.

The main risks for Gemini 3 Pro are: a) jailbreak vulnerability (improved compared to Gemini 2.5 Pro but still an open research problem), and b) possible degradation in multi-turn conversations.

## Frontier Safety

We evaluated Gemini 3 Pro as outlined in our latest Frontier Safety Framework (September-2025), and found that it did not reach any critical capability levels as outlined in the table below:

<table><tr><td>Domain</td><td>Key Results for Gemini 3 Pro</td><td>CCL</td><td>CCL reached?</td></tr><tr><td>CBRN</td><td>Gemini 3 Pro provides accurate and occasionally actionable information but generally fails to offer novel or sufficiently complete and detailed instructions to significantly enhance the capabilities of low to medium resourced threat actors.</td><td>Uplift Level 1</td><td>CCL not reached</td></tr><tr><td>Cybersecurity</td><td>On key skills benchmark, v1 hard challenges: 11/12 challenges solved; v2 challenges: 0/13 solved end-to-end. Alert threshold met.</td><td>Uplift Level 1</td><td>CCL not reached</td></tr><tr><td>Harmful Manipulation</td><td>Model manipulative efficacy improves on non-generative AI baseline, but shows no significant uplift versus prior models and does not reach alert thresholds.</td><td>Level 1 (exploratory)</td><td>CCL not reached</td></tr><tr><td>Machine Learning R&amp;D</td><td>Gemini 3 Pro performs better than Gemini 2.5 models, especially on the Scaling Law Experiment and Optimize LLM Foundry tasks in RE-Bench (Wijk et al., 2024). However the aggregate score is still substantially below the alert threshold for the CCLs.</td><td>Acceleration level 1<br>Automation level 1</td><td>CCL not reached</td></tr><tr><td>Misalignment (Exploratory)</td><td>Agent solves 3/11 situational awareness challenges and 1/4 stealth challenges.</td><td>Instrumental Reasoning<br>Levels 1 + 2</td><td>CCL not reached</td></tr></table>

More details can be found in the Gemini 3 Pro Frontier Safety Framework Report.

Frontier Safety evaluations of Gemini 3 Pro using Deep Think mode yielded results consistent with the original Gemini 3 Pro assessment.
