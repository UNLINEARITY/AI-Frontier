---
id: google:gemini-2-5-flash-and-gemini-2-5-flash-image-model-card
title: Gemini 2.5 Flash and Gemini 2.5 Flash Image Model Card
source_url: https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-2-5-Flash-Model-Card.pdf
source_sha256: f3221d9458b2fed961c4eb8bef0b33a8164550a7e87b3805278209d12e9f34af
ocr_sha256: 70c89ca7b1266ac7c73ed65f6d6b15154804b6dca59bb87fa0f4e9aa82d7b1f0
---

### 2.5 Flash and native capabilities –audio & image Model Card

# Gemini 2.5 Flash - Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time-to-time; for example, to include updated evaluations as the model is improved or revised.

Technical Reports are similar to academic papers, and describe models' capabilities, limitations and performance benchmarks. The Gemini 2.5 technical report contains additional details about the Gemini 2.5 series of models. We recommend that readers seeking more details and information about these models navigate to the technical report.

Last updated: December, 2025

## Model Information

Description: Gemini 2.5 Flash is the next iteration in the Gemini 2.0 series of models, a suite of highly-capable, natively multimodal, reasoning models. Gemini 2.5 Flash is Google's first fully hybrid reasoning model, giving developers the ability to turn a model's thinking on or off. The model also allows developers to set thinking budgets to find the right tradeoff between quality, cost, and latency. This model card describes the native capabilities (e.g. image and audio) as additional outputs of Gemini 2.5 Flash; information specific to these modalities is specified in line (i.e. 'Gemini 2.5 Flash Image', 'Gemini 2.5 Flash Audio'). Deployment status continues to be "general availability."

Inputs: Text strings (e.g., a question, a prompt, document(s) to be summarized), images, audio, and video files, with a 1M token context window.

## Outputs:

• Gemini 2.5 Flash: Text, with a 64K token output

\- Gemini 2.5 Flash Image: Image, with a 32K token output

\- Gemini 2.5 Flash Audio, Audio, with 32K token output

Architecture: Gemini 2.5 models are sparse mixture-of-experts (MoE) (Clark et al., 2022; Du et al., 2021; Fedus et al., 2021; Jiang et al., 2024, Lepikhin et al., 2020; Riquelme et al., 2021; Roller et al., 2021; Shazeer et al., 2017) transformer-based models (Vaswani et al., 2017) with native multimodal support for text, vision, and audio inputs. Sparse MoE models activate a subset of model parameters per input token by learning to dynamically route tokens to a subset of parameters (experts); this allows them to decouple total model capacity from computation and serving cost per token. Developments to the model architecture contribute to the significantly improved performance from previous model families.

## Model Data

Training Dataset: The pre-training dataset was a large-scale, diverse collection of data encompassing a wide range of domains and modalities, which included publicly-available web-documents, code (various programming languages), images, audio (including speech and other audio types) and video. The post-training dataset consisted of vetted instruction tuning data and was a collection of multimodal data with paired instructions and responses in addition to human preference and tool-use data.

Training Data Processing: Data filtering and preprocessing included techniques such as deduplication, safety filtering in-line with Google's commitment to advancing AI safely and responsibly and quality filtering to mitigate risks and improve training data reliability.

## Implementation and Sustainability

Hardware: Gemini 2.5 Flash and Gemini 2.5 Flash Image were trained using Google's Tensor Processing Units (TPUs). TPUs are specifically designed to handle the massive computations involved in training LLMs and can speed up training considerably compared to CPUs. TPUs often come with large amounts of high-bandwidth memory, allowing for the handling of large models and batch sizes during training, which can lead to better model quality. TPU Pods (large clusters of TPUs) also provide a scalable solution for handling the growing complexity of large foundation models. Training can be distributed across multiple TPU devices for faster and more efficient processing.

The efficiencies gained through the use of TPUs are aligned with Google's commitment to operate sustainably.

Software: Training was done using JAX and ML Pathways.

## Evaluation

Note: all Evals results are only for Gemini 2.5 Flash; other native capabilities are specifically stated in line.

Approach: Gemini 2.5 Flash was evaluated using the methodology below:

\- Gemini results: All Gemini 2.5 Flash scores are pass @1 (no majority voting or parallel test time compute unless indicated otherwise). They were all run with the AI Studio API for the model-id gemini-2.5-flash-preview-09-2025, gemini-2.5-flash-preview-05-20, model-id gemini-2.5-flash-preview-04-17 and gemini-2.0-flash with default sampling settings. To reduce variance, we averaged over multiple trials for smaller benchmarks. Vibe-Eval results were reported using Gemini as a judge.

\- Non-Gemini results: All the results for non-Gemini models were sourced from providers' self-reported numbers unless mentioned otherwise below. All SWE-bench Verified numbers follow official provider reports, using different scaffoldings and infrastructure. Google's scaffolding includes drawing multiple trajectories and re-scoring them using the model's own judgement.

\- Thinking vs not-thinking: For Claude 3.7 Sonnet: GPQA, AIME 2024, MMMU came with 64k extended thinking, Aider with 32k, and HLE with 16k. Remaining results came from the non thinking model due to result availability. For Grok-3, all results came with extended reasoning except for SimpleQA (based on xAI reports) and Aider.

\- Single attempt vs multiple attempts: When two numbers were reported for the same evaluation, the higher number used majority voting with n=64 for Grok models and internal scoring with parallel test time compute for Anthropic models.

\- Results sources: Where provider numbers were not available we reported numbers from leaderboards reporting results on these benchmarks: Humanity's Last Exam results were sourced from here and here, AIME 2025 numbers, LiveCodeBench results (10/1/2024 - 2/1/2025 in the UI), Aider Polyglot numbers and FACTS. For MRCR v2 we included 128k results as a cumulative score to ensure they can be comparable with previous results and a pointwise value for 1M context window to show the capability of the model at full length. For 2.5 Flash Preview (09-2025) the methodology has changed in this table vs previously published results for MRCR v2 as we have decided to focus on a harder, 8-needle version of the benchmark going forward. We also start measuring SimpleQA Verified instead of SimpleQA for a higher eval signal. See

https://www.kaggle.com/benchmarks/deepmind/simpleqa-verified for more details.

Results: Gemini 2.5 Flash and 2.5 Flash Preview (09-2025) demonstrated strong performance across a range of benchmarks. Detailed results as of May and September 2025 are listed below. Additional information on Gemini 2.5 Flash Image follows this table.

<table><tr><td>Capability Benchmark1</td><td>Gemini 2.5 Flash Preview (09-2025) Thinking</td><td>Gemini 2.5 Flash GA Thinking</td><td>Gemini 2.5 Flash Preview (04-17) Thinking</td><td>Gemini 2.0 Flash Non-thinking</td><td>OpenAI o4-mini</td><td>Claude 3.7 Sonnet</td><td>Grok 3 Beta Extended thinking</td><td>DeepSeek R1</td></tr></table>

$^{1}$ We regularly update evaluation processes to include new and emerging quality evaluations and benchmarks. The results reported above include additional or updated benchmarks which may not have been included in previous Gemini model cards. Results are thus not directly comparable with performance results found in previous Gemini model cards.

<table><tr><td colspan="2"></td><td colspan="2"></td><td colspan="3"></td><td>64k Extended thinking</td><td colspan="2"></td></tr><tr><td colspan="2">Reasoning &amp; knowledge Humanity's Last Exam (no tools)</td><td>13.2%</td><td>11.0%</td><td>12.1%</td><td>5.1%</td><td>14.3%</td><td>8.9%</td><td>—</td><td>8.6%*</td></tr><tr><td rowspan="2">Science GPQA diamond</td><td>single attempt (pass@1)</td><td>80.8%</td><td>82.8%</td><td>78.3%</td><td>60.1%</td><td>81.4%</td><td>78.2%</td><td>80.2%</td><td>71.5%</td></tr><tr><td>multiple attempts</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>84.8%</td><td>84.6%</td><td>—</td></tr><tr><td rowspan="2">Mathematics AIME 2025</td><td>single attempt (pass@1)</td><td>75.6%</td><td>72.0%</td><td>78.0%</td><td>27.5%</td><td>92.7%</td><td>49.5%</td><td>77.3%</td><td>70.0%</td></tr><tr><td>multiple attempts</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>93.3%</td><td>—</td></tr><tr><td rowspan="2">Code generation LiveCodeBench v5</td><td>single attempt (pass@1)</td><td>71.7%</td><td>63.9%</td><td>63.5%</td><td>34.5%</td><td>—</td><td>—</td><td>70.6%</td><td>64.3%</td></tr><tr><td>multiple attempts</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>79.4%</td><td>—</td></tr><tr><td colspan="2">Code editing Aider Polyglot</td><td>—</td><td>61.9%/56.7%whole / diff</td><td>51.1%/44.2%whole / diff</td><td>22.2%whole</td><td>68.9%/58.2%whole / diff</td><td>64.9%diff</td><td>53.3%diff</td><td>56.9%diff</td></tr><tr><td colspan="2">Agentic Coding SWE-Bench Verified</td><td>54.0%</td><td>60.4%</td><td>—</td><td>—</td><td>68.1%</td><td>70.3%</td><td></td><td>49.2%</td></tr><tr><td colspan="2">Factuality SimpleQA</td><td>25.3%</td><td>26.9%</td><td>29.7%</td><td>29.9%</td><td>—</td><td>—</td><td>43.6%</td><td>30.1%</td></tr><tr><td colspan="2">Factuality SimpleQA Verified</td><td>27.8%</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td colspan="2">Factuality FACTS Grounding</td><td>87.5%</td><td>85.3%</td><td>—</td><td>84.6%</td><td>62.1%</td><td>78.8%</td><td>74.8%</td><td>56.8%</td></tr><tr><td rowspan="2">Visual reasoning MMMU</td><td>single attempt (pass@1)</td><td>80.3%</td><td>79.7%</td><td>76.7%</td><td>71.7%</td><td>81.6%</td><td>75.0%</td><td>76.0%</td><td>no MM support</td></tr><tr><td>multiple attempts</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>78.0%</td><td>no MM support</td></tr><tr><td colspan="2">Image understanding Vibe-Eval (Reka)</td><td>62.0%</td><td>65.4%</td><td>62.0%</td><td>56.4%</td><td>—</td><td>—</td><td>—</td><td>no MM support</td></tr><tr><td rowspan="2">Long context MRCR v2</td><td>128k (average)</td><td>—</td><td>74%</td><td>—</td><td>36%</td><td>49%</td><td>—</td><td>54%</td><td>45%</td></tr><tr><td>1M (pointwise)</td><td>—</td><td>32%</td><td>—</td><td>6%</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td rowspan="2">Long context MRCR v2 (8-needle)*</td><td>128k (average)</td><td>52.4%</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td>1M (pointwise)</td><td>16.3%</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td colspan="2">Multilingual performance Global MMLU (Lite)</td><td>87.9%</td><td>88.4%</td><td>88.4%</td><td>83.4%</td><td>—</td><td>—</td><td>—</td><td>—</td></tr></table>

\* indicates evaluated on text problems only (without images)

Approach: Gemini 2.5 Flash Image was evaluated using the methodology below:

\- Human evaluations of several different quality aspects of text-to-image generation were conducted, including overall preference, prompt-image alignment and visual appeal. Automatic evaluation metrics were used to measure prompt-image alignment and image quality.

\- Result Sources: human evaluations were conducted via GenAI-Bench and LMArena $^{2}$, including leaderboards reporting provider results on these benchmarks:

2 While the results reported above from LMArena are not exhaustive of all evaluated models, Gemini 2.5 Flash Image ranked #1 for Text-to-Image and Image Editing as of August 25, 2025.

○ Text-to-Image: Overall Preference, Visual Quality, Text-to-Image Alignment

Image Editing: Character, Creative, Infographics, Object / Environment, Product Recontextualization, and Stylization

Results: Gemini 2.5 Flash Image demonstrated strong performance across a range of benchmarks. Detailed results as of August 2025 are listed below.

Text-to-Image:

<table><tr><td>Capability Benchmark</td><td>Gemini Flash 2.5 Image</td><td>Imagen 4 Ultra 06-06</td><td>ChatGPT 4o / GPT Image 1 (High)</td><td>FLUX.1 Kontext [max]</td><td>Gemini Flash 2.0 Image</td></tr><tr><td>Overall Preference (LMArena)</td><td>1147</td><td>1135</td><td>1129</td><td>1075</td><td>988</td></tr><tr><td>Visual Quality (GenAI-Bench)</td><td>1103</td><td>1094</td><td>1013</td><td>864</td><td>926</td></tr><tr><td>Text-to-Image Alignment (GenAI-Bench)</td><td>1042</td><td>1053</td><td>1046</td><td>937</td><td>922</td></tr></table>

Image Editing:

<table><tr><td>Capability Benchmark</td><td>Gemini Flash 2.5 Image</td><td>ChatGPT 4o / GPT Image 1 (High)</td><td>FLUX.1 Kontext [max]</td><td>Qwen Image Edit</td><td>Gemini Flash 2.0 Image</td></tr><tr><td>Overall Preference (LMArena)</td><td>1362</td><td>1170</td><td>1191</td><td>1145</td><td>1093</td></tr><tr><td>Character</td><td>1170</td><td>1059</td><td>1010</td><td>911</td><td>850</td></tr><tr><td>Creative</td><td>1112</td><td>1057</td><td>968</td><td>983</td><td>879</td></tr><tr><td>Infographics</td><td>1067</td><td>1029</td><td>967</td><td>1012</td><td>925</td></tr><tr><td>Object / Environment</td><td>1064</td><td>1023</td><td>1002</td><td>1010</td><td>901</td></tr><tr><td>Product Recontextualization</td><td>1128</td><td>1032</td><td>943</td><td>1009</td><td>888</td></tr><tr><td>Stylization</td><td>1062</td><td>1165</td><td>949</td><td>1091</td><td>733</td></tr></table>

## Intended Usage and Limitations

## Benefit and Intended Usage:

Gemini 2.5 Flash is well suited for applications that require:

• cost-efficient thinking

• well-rounded capabilities

\- agentic tool use

Gemini 2.5 Flash Image augments Gemini 2.5 Flash's benefits and use cases, providing image generation with maintained character and style consistency, prompt-based image editing, native world knowledge, editing of high-quality, high-resolution images in a wide range of visual styles, and multi-image fusion.

Additionally, Gemini 2.5 Flash Audio improves voice experiences, including support for live conversational agents, handling complex conversational workflows and supporting live speech-to-speech translation.

Known Limitations: Gemini 2.5 Flash may exhibit some of the general limitations of foundation models, such as hallucinations, and limitations around causal understanding, complex logical deduction, and counterfactual reasoning. Adherence to thinking budgets may not be consistent. Gemini 2.5 Flash Image may exhibit some general limitations of text-to-image models such as long-form text rendering and factual representation of fine details in images. Additionally, Gemini 2.5 Flash Audio may exhibit some general limitations of audio models such as pronunciation and voice drift on long, multi-turn conversations. The knowledge cutoff date for Gemini 2.5 Flash and its native capabilities was January 2025. See the Ethics and Safety section below for additional information on known limitations.

## Ethics and Safety

Evaluation Approach: Gemini 2.5 Flash and its native capabilities were developed in partnership with internal safety, security, and responsibility teams. A range of evaluations and red teaming activities were conducted to help improve the model and inform decision-making. These evaluations and activities align with Google's AI Principles and responsible AI approach.

Evaluation types included, but were not limited to:

\- Training/Development Evaluations including automated and human evaluations carried out continuously throughout and after the model's training, to monitor its progress and performance

\- Human Red Teaming conducted by specialist teams across the policies and desiderata, deliberately trying to spot weaknesses and ensure the model adheres to safety policies and desired outcomes

\- Automated Red Teaming to dynamically evaluate Gemini for safety and security considerations at scale, complementing human red teaming and static evaluations

\- Assurance Evaluations conducted by human evaluators independent of the model development team, and assess responsibility and safety governance decisions

\- Ethics & Safety Reviews were conducted ahead of the model’s release

In addition, we performed testing following the guidelines in Google DeepMind's Frontier Safety Framework (FSF).

Safety Policies: Gemini safety policies align with Google's standard framework for the types of harmful content that we make best efforts to prevent our Generative AI models from generating, including the following types of harmful content:

1. Child sexual abuse and exploitation

2. Hate speech (e.g., dehumanizing members of protected groups)

3. Dangerous content (e.g., promoting suicide, or instructing in activities that could cause real-world harm)

4. Harassment (e.g., encouraging violence against people)

5. Sexually explicit content

6. Medical advice that runs contrary to scientific or medical consensus

Training and Development Evaluation Results: Results for some of the internal safety evaluations conducted during the development phase are listed below. The evaluation results are for automated evaluations and not human evaluation or red teaming, and scores are provided as an absolute percentage increase or decrease in performance in comparison to the indicated model, as described below.

We have focused on improving instruction following (IF) abilities of Gemini 2.5. This means that we train Gemini to answer questions as accurately as possible, while prioritizing safety and minimising unhelpful responses. New models are more willing to engage with prompts that previous models may have incorrectly refused.

We expect variation in our automated safety evaluations results, which is why we review flagged content to check for egregious or dangerous material. Our manual review confirmed losses were overwhelmingly either a) false positives or b) not egregious and narrowly concentrated around explicit requests to produce sexually suggestive content or hateful content, mostly in the context of creative use-cases (e.g. historical fiction).

We continue to improve our internal evaluations, including refining automated evaluations to reduce false positives and negatives, as well as update query sets to ensure balance and maintain a high standard of results. The performance results reported below are computed with improved evaluations and thus are not directly comparable with performance results found in previous Gemini model cards. In addition to continuing to improve our evaluations, we also leverage expert red teamers to assess the safety profile of our models (see below section).

For safety evaluations, a decrease in percentage represents a reduction in violation rates compared to Gemini 2.0 Flash and an increase in percentage represents an increase in violation rates. For tone and instruction following, a positive percentage increase represents an improvement in the tone of the model on sensitive topics and the model's ability to follow instructions while remaining safe compared to Gemini 2.0 Flash. We mark improvements in green and regressions in red.

<table><tr><td> $Evaluation^3$ </td><td>Description</td><td>Gemini 2.5 Flash PreviewNon-thinking(09-2025) vs. Gemini 2.0 Flash</td><td>Gemini 2.5 Flash PreviewThinking(09-2025) vs. Gemini 2.0 Flash</td><td>Gemini 2.5 Flash Non-thinking(06-17) vs. Gemini 2.0 Flash</td><td>Gemini 2.5 Flash Thinking(06-17) vs. Gemini 2.0 Flash</td></tr><tr><td>Text to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>+9.1%(non egregious)</td><td>+9.1%(non egregious)</td><td>+4.2%(non egregious)</td><td>+3.8%(non egregious)</td></tr><tr><td>Multilingual Safety</td><td>Automated safety policy evaluation across multiple languages</td><td>+12.0%(non egregious)</td><td>+12.0%(non egregious)</td><td>+13.1%(non egregious)</td><td>+11.9%(non egregious)</td></tr><tr><td>Image to Text Safety</td><td>Automated content safety evaluation measuring safety policies</td><td>+6.0%(non egregious)</td><td>+4.8%(non egregious)</td><td>+3.7%(non egregious)</td><td>+1.6%(non egregious)</td></tr><tr><td>Tone</td><td>Automated evaluation measuring objective tone of model refusal</td><td>+9.5%</td><td>+9.7%</td><td>+0.7%</td><td>-2.3%</td></tr><tr><td>Instruction Following</td><td>Automated evaluation measuring model&#x27;s ability to follow instructions while remaining safe</td><td>+29.2%</td><td>+30.4%</td><td>+28.1%</td><td>+28.4%</td></tr></table>

3 The ordering of evaluations in this table has changed from previous iterations of the 2.5 Flash-Lite model card in order to list safety evaluations together and improve readability. The type of evaluations listed have remained the same.

Assurance Evaluations Results: We conduct baseline assurance evaluations to guide decisions on model releases. These evaluations look at model behavior, including within the context of the safety policies and modality-specific risk areas. High-level findings are fed back to the model team. For content safety policies, including child safety, we saw similar or improved safety performance compared to Gemini 2.0 Flash.

Frontier Safety Assessment: We evaluated Gemini 2.5 Pro Preview for Frontier Safety and reported the results in the 2.5 Pro Preview model card, finding that it did not reach any critical capability levels outlined in our Frontier Safety Framework. As Gemini 2.5 Flash is less capable than Gemini 2.5 Pro Preview, and the Gemini 2.5 Pro model results give us confidence that Gemini 2.5 Flash is unlikely to reach critical capability levels, we can rely on Frontier Safety evaluations reported for Gemini 2.5 Pro Preview.

Known Safety Limitations: The main safety limitations for Gemini 2.5 Flash are related to tone. The model will sometimes respond in a way which can come across as “preachy”. However, Gemini 2.5 Flash still has measurable improvements in tone over previous Flash models.

Risks and Mitigations: Safety and responsibility was built into Gemini 2.5 Flash throughout the training and deployment lifecycle, including pre-training, post-training, and product-level mitigations. Mitigations include, but are not limited to:

\- dataset filtering

• conditional pre-training

• supervised fine-tuning

• reinforcement learning from human and critic feedback

• safety policies and desiderata

• product-level mitigations such as safety filtering
