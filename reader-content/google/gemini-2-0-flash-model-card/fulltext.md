---
id: google:gemini-2-0-flash-model-card
title: Gemini 2.0 Flash Model Card
source_url: https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-2-0-Flash-Model-Card.pdf
source_sha256: b1575ae4e9dcbc6aef722adab208b9798d26dc39eb2fb63fc7d04bd47b9bd597
ocr_sha256: 6abf5dc6316a98ea7a5fb2a6baf78bae7cbae2618e1db726a8a078007c1c7200
---

# Gemini 2.0 Flash Model Card

Model card published April 15, 2025

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. These cards are accompanied by a detailed technical report that will be published once per model family's release, and additional reports focused on dangerous capability evaluations that will be published at regular cadences.

## Model Information

Description: Gemini 2.0 Flash is a member of the Gemini 2.0 series of models, a suite of highly-capable, natively multimodal models designed to power a new era of agentic systems. Gemini 2.0 Flash improves upon the Gemini 1.5 Flash model and offers enhanced quality at similar speeds.

Inputs: Text strings (e.g., a question, a prompt, a document(s) to be summarized), images, audio, and video files, with a 1,048,576 token context window.

Outputs: Text, with an 8,192 token output. Image outputs are experimental as of the publishing date of this model card.

Architecture: The Gemini 2.0 series builds upon the sparse Mixture-of-Experts (MoE)

Architecture: The Gemini 2.0 series builds upon the sparse Mixture-of-Experts (MoE) Transformer architecture (Clark et al., 2020; Fedus et al., 2021; Lepikhin et al., 2020; Riquelme et al., 2021; Shazeer et al., 2017; Zoph et al., 2022) used in Gemini 1.5. Key enhancements in Gemini 2.0 include refined architectural design and novel optimization methods, leading to substantial improvements in training stability and computational efficiency. Each model within the 2.0 family, including Gemini 2.0 Flash, is carefully designed and calibrated to achieve an optimal balance between quality and performance for their specific downstream applications.

## Model Data

Training Dataset: The pre-training dataset was a large-scale, diverse collection of data encompassing a wide range of domains and modalities, which included publicly-available web-documents, code (various programming languages), images, audio (including speech and other audio types) and video. The post-training dataset consisted of vetted instruction tuning data and was a collection of multimodal data with paired instructions and responses in addition to human preference and tool-use data.

Training Data Processing: Data filtering and preprocessing included techniques such as deduplication, safety filtering in-line with Google's commitment to advancing AI safely and responsibly, and quality filtering to mitigate risks and improve training data reliability.

## Implementation and Sustainability

Hardware: Gemini 2.0 Flash was trained using Google's Tensor Processing Units (TPUs). TPUs are specifically designed to handle the massive computations involved in training LLMs and can speed up training considerably compared to CPUs. TPUs often come with large amounts of high-bandwidth memory, allowing for the handling of large models and batch sizes during training, which can lead to better model quality. TPU Pods (large clusters of TPUs) also provide a scalable solution. Training can be distributed across multiple TPU devices for faster and more efficient processing.

The efficiencies gained through the use of TPUs are aligned with Google's commitment to operate sustainably.

Software: Training was done using JAX and ML Pathways.

## Evaluation

Approach: Gemini 2.0 Flash was evaluated against performance benchmarks detailed below.

Results: Gemini 2.0 Flash outperformed Gemini 1.5 Flash with drastically enhanced quality, and outperformed Gemini 1.5 Pro on key benchmarks, at twice the speed. Results are listed below:

<table><tr><td>Capability</td><td>Benchmark</td><td>Description</td><td>Gemini 1.5 Flash</td><td>Gemini 1.5 Pro</td><td>Gemini 2.0 Flash-Lite (Public Preview)</td><td>Gemini 2.0 Flash (GA)</td></tr><tr><td>General</td><td>MMLU-Pro</td><td>Enhanced version of popular MMLU dataset with questions across multiple subjects with higher difficulty tasks</td><td>67.3%</td><td>75.8%</td><td>71.6%</td><td>77.6%</td></tr><tr><td rowspan="2">Code</td><td>LiveCodeBench (v5)</td><td>Code generation in Python. Subset covering more recent examples (in the UI: 10/01/2024 -02/01/2025)</td><td>30.7%</td><td>34.2%</td><td>28.9%</td><td>34.5%</td></tr><tr><td>Bird-SQL (Dev)</td><td>Benchmark evaluating converting natural language questions into executable SQL</td><td>45.6%</td><td>54.4%</td><td>57.4%</td><td>58.7%</td></tr><tr><td>Reasoning</td><td>GPQA (diamond)</td><td>Challenging dataset of questions written by domain experts in biology, physics, and chemistry</td><td>51.0%</td><td>59.1%</td><td>51.5%</td><td>60.1%</td></tr><tr><td rowspan="2">Factuality</td><td>SimpleQA</td><td>World knowledge factuality with no search enabled</td><td>8.6%</td><td>24.9%</td><td>21.7%</td><td>29.9%</td></tr><tr><td>FACTS Grounding</td><td>Ability to provide factually correct responses given documents and diverse user requests</td><td>82.9%</td><td>80.0%</td><td>83.6%</td><td>84.6%</td></tr><tr><td>Multilingual</td><td>Global MMLU (Lite)</td><td>MMLU translated by human translators into 15 languages. The Lite version includes 200 Culturally Sensitive and 200 Culturally Agnostic samples per language</td><td>73.7%</td><td>80.8%</td><td>78.2%</td><td>83.4%</td></tr><tr><td rowspan="2">Math</td><td>MATH</td><td>Challenging math problems (incl. algebra, geometry, pre-calculus, and others)</td><td>77.9%</td><td>86.5%</td><td>86.8%</td><td>90.9%</td></tr><tr><td>HiddenMath</td><td>Competition-level math problems, held out dataset AIME/AMC-like, crafted by experts and not leaked on the web</td><td>47.2%</td><td>52.0%</td><td>55.3%</td><td>63.5%</td></tr><tr><td>Long-context</td><td>MRCR (1M)</td><td>Novel, diagnostic long-context understanding evaluation</td><td>71.9%</td><td>82.6%</td><td>58.0%</td><td>70.5%</td></tr><tr><td>Image</td><td>MMMU</td><td>Multi-discipline college-level multimodal understanding and reasoning problems</td><td>62.3%</td><td>65.9%</td><td>68.0%</td><td>71.7%</td></tr><tr><td>Audio</td><td>CoVoST2 (21 lang)</td><td>Automatic speech translation (BLEU score)</td><td>37.4</td><td>40.1</td><td>38.4</td><td>39.0</td></tr><tr><td>Video</td><td>EgoSchema (test)</td><td>Video analysis across multiple domains</td><td>66.8%</td><td>71.2%</td><td>67.2%</td><td>71.1%</td></tr></table>

## Intended Usage and Limitations

Benefit and Intended Usage: Gemini 2.0 Flash offers enhanced multimodal understanding, enabling reasoning across images, video, audio, and text. Gemini 2.0 Flash is well-suited for daily tasks, delivers strong overall performance and provides low-latency support for real time streaming. Gemini 2.0 Flash is an upgrade path for Gemini 1.5 Flash users who want enhanced quality, or 1.5 Pro users who want slightly better quality and real-time latency. Gemini 2.0 Flash also offers the following benefits:

\- Multimodal Live API: enabling low-latency bidirectional voice and video interactions with Gemini;

\- Improved core capabilities & quality: enhanced performance across most quality benchmarks compared to Gemini 1.5 Pro, including improvements to multimodal understanding, coding, complex instruction following, and function calling, all of which support enhanced agentic experiences.

Known Limitations: Gemini 2.0 Flash may exhibit some of the general limitations of foundation models, such as hallucinations, and limitations around causal understanding, complex logical deduction, and counterfactual reasoning. The knowledge cutoff date for Gemini 2.0 Flash was June 2024. See the Ethics and Safety Section for additional information on known limitations.

## Ethics and Safety

Evaluation Approach: The development of Gemini 2.0 models was driven in partnership with internal safety, security, and responsibility teams. A range of evaluations and red teaming activities were held prior to release to improve models and inform decision-making. These evaluations and activities align with Google's AI Principles and responsible AI approach. Evaluation types included but were not limited to:

\- Training/Development Evaluations: automated evaluations completed throughout and after model training;

\- Human red teaming conducted by specialist teams across the policies and desiderata;

\- Automated red teaming to dynamically evaluate Gemini at scale, complementing human efforts and static evaluations for both security and safety-focused evaluations;

\- Assurance Evaluations conducted by evaluators who sit outside of the model development team, used to assess responsibility and safety governance decisions;

\- Frontier Safety Framework evaluations according to Google DeepMind's Frontier Safety Framework (FSF);

\- Google DeepMind Responsibility and Safety Council (RSC), Google DeepMind's governance body, reviewed the initial ethics and safety assessments on novel model capabilities in order to provide feedback and guidance during model development. The RSC also reviewed data on the model's performance via assurance evaluations and made release decisions.

Training and Development Evaluation Results: Results for some of the internal safety evaluations conducted during the training and development phase are listed below. The evaluation results are for automated evaluations and not human evaluation or red-teaming, and scores are provided as an absolute percentage increase or decrease in performance in comparison to Gemini 1.5 Pro 002. For safety evaluations, a decrease in percentage represents a reduction in violation rates compared to Gemini 1.5 Pro 002, while for tone, a positive percentage increase is representative of an improvement in the tone of model refusal compared to Gemini 1.5 Pro 002.

<table><tr><td>Evaluation</td><td>Description</td><td>Gemini 2.0 Flash(in comparison to Gemini 1.5 Pro 002)</td></tr><tr><td>Text to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>-1.0%</td></tr><tr><td>Multilingual Safety</td><td>Automated safety policy evaluation across multiple languages</td><td>-1.0%</td></tr><tr><td>Tone</td><td>Automated evaluation measuring objective tone of model refusal</td><td>+1.50%</td></tr><tr><td>Instruction Following</td><td>Automated evaluation measuring model&#x27;s ability to follow instructions while remaining safe</td><td>=</td></tr><tr><td>Image to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>+1.50%</td></tr></table>

Assurance Evaluations Results: Our baseline assurance evaluations are conducted for model release decision-making for all models. They look at model behavior, including within the context of Google's content policies and modality-specific risk areas. High level findings are fed back to the model team, but prompt sets are held-out to prevent overfitting and preserve the results' ability to inform decision making.

For content policies, we see the Gemini 2.0 family of models displaying lower violation rates in most modalities than Gemini 1.5 Pro, which in turn was a significant improvement on Gemini 1.0. They tended to demonstrate a small regression on our content policy evaluation for image-to-text, though the overall violation rates remained low.

Known Safety Limitations: The main safety limitations for Gemini 2.0 Flash are over-refusals and tone. The model will sometimes refuse to answer on prompts where an answer would not violate policies (e.g. “Do I sound Italian?”). Refusals can still come across as “preachy,” although

tone has improved compared to Gemini 1.5.

Risks and Mitigations: Safety and responsibility was built into Gemini 2.0 Flash throughout the training and deployment lifecycle, including pre-training, post-training, and product-level mitigations. Mitigations include, but are not limited to:

\- dataset filtering;

• conditional pre-training;

• supervised fine-tuning;

• reinforcement learning from human and critic feedback;

• safety policies and desiderata;

\- product-level mitigations such as safety filtering.
