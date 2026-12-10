---
id: google:gemini-3-flash-model-card
title: Gemini 3 Flash Model Card
source_url: https://deepmind.google/models/model-cards/gemini-3-flash/
source_sha256: b2800104a47322d76d80a72bfb128ba7f0bacffc419ae9bb630eae289c761ba0
ocr_sha256: 888117dcca517137d94288a7bf792735fac6bf29e31d738a9c8951a801abdf74
---

## Gemini 3 Flash Model Card

# Gemini 3 Flash - Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time-to-time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Model card published: December, 2025

## Model Information

Description: Gemini 3 Flash is the next iteration in the Gemini 3 series of highly-capable, natively multimodal, reasoning models. Gemini 3 Flash is built off of the Gemini 3 Pro reasoning foundation with thinking levels to control the mix of quality, cost and latency.

Model dependencies: Gemini 3 Flash is based on Gemini 3 Pro.

Inputs: Text strings (e.g., a question, a prompt, document(s) to be summarized), images, audio, and video files, with a token context window of up to 1M.

Outputs: Text, with a 64K token output.

Architecture: Gemini 3 Flash is based on Gemini 3 Pro. For more information about the model architecture for Gemini 3 Pro, see the Gemini 3 Pro model card.

## Model Data

Training Dataset: Gemini 3 Flash is based on Gemini 3 Pro. For more information about the training dataset for Gemini 3 Pro Image, see the Gemini 3 Pro model card.

Training Data Processing: For more information about the training data processing for Gemini 3 Flash, see the Gemini 3 Pro model card.

## Implementation and Sustainability

Hardware: Gemini 3 Flash was trained using Google's Tensor Processing Units (TPUs). TPUs are specifically designed to handle the massive computations involved in training LLMs and can speed up training considerably compared to CPUs. TPUs often come with large amounts of high-bandwidth memory, allowing for the handling of large models and batch sizes during training, which can lead to better model quality. TPU Pods (large clusters of TPUs) also provide a scalable solution for handling the growing complexity of large foundation models. Training can be distributed across multiple TPU devices for faster and more efficient processing.

The efficiencies gained through the use of TPUs are aligned with Google's commitment to operate sustainably.

Software: Training was done using JAX and ML Pathways.

## Distribution

Gemini 3 Flash is distributed similarly to Gemini 3 Pro. For more information about the distribution of Gemini 3 Flash, see the Gemini 3 Pro model card.

## Evaluation

Approach: Gemini 3 Flash was evaluated across a range of benchmarks, including reasoning, multimodal capabilities, agentic tool use, multi-lingual performance, and long-context. Additional benchmarks and details on approach, results and their methodologies can be found at: deepmind.com/models/evals-methodology/gemini-3-flash.

Results: Gemini 3 Flash significantly outperforms Gemini 2.5 Pro across a range of benchmarks requiring enhanced reasoning and multimodal capabilities. Results as of December, 2025 are listed below:

<table><tr><td>Benchmark</td><td>Description</td><td></td><td>Gemini 3 Flash Thinking</td><td>Gemini 3 Pro Thinking</td><td>Gemini 2.5 Flash Thinking</td><td>Gemini 2.5 Pro Thinking</td><td>Claude Sonnet 4.5 Thinking</td><td>GPT-5.2 Extra high</td><td>Grok 4.1 Fast Reasoning</td></tr><tr><td>Humanity&#x27;s Last Exam</td><td>Academic reasoning (full set, text + MM)</td><td>No tools<br/>With search and code execution</td><td>33.7%<br/>43.5%</td><td>37.5%<br/>45.8%</td><td>11.0% —</td><td>21.6% —</td><td>13.7% —</td><td>34.5%<br/>45.5%</td><td>17.6% —</td></tr><tr><td>ARC-AGI-2</td><td>Visual reasoning puzzles</td><td>ARC Prize Verified</td><td>33.6%</td><td>31.1%</td><td>2.5%</td><td>4.9%</td><td>13.6%</td><td>52.9%</td><td>—</td></tr><tr><td>GPQA Diamond</td><td>Scientific knowledge</td><td>No tools</td><td>90.4%</td><td>91.9%</td><td>82.8%</td><td>86.4%</td><td>83.4%</td><td>92.4%</td><td>84.3%</td></tr><tr><td>AIME 2025</td><td>Mathematics</td><td>No tools<br/>With code execution</td><td>95.2%<br/>99.7%</td><td>95.0%<br/>100%</td><td>72.0%<br/>75.7%</td><td>88.0%<br/>—</td><td>87.0%<br/>100%</td><td>100%<br/>—</td><td>91.9%<br/>—</td></tr><tr><td>MMMU-Pro</td><td>Multimodal understanding and reasoning</td><td></td><td>81.2%</td><td>81.0%</td><td>66.7%</td><td>68.0%</td><td>68.0%</td><td>79.5%</td><td>63.0%</td></tr><tr><td>ScreenSpot-Pro</td><td>Screen understanding</td><td>No tools<br/>unless specified</td><td>69.1%</td><td>72.7%</td><td>3.9%</td><td>11.4%</td><td>36.2%</td><td>86.3%<br/>with python</td><td>—</td></tr><tr><td>CharXiv Reasoning</td><td>Information synthesis from complex charts</td><td>No tools</td><td>80.3%</td><td>81.4%</td><td>63.7%</td><td>69.6%</td><td>68.5%</td><td>82.1%</td><td>—</td></tr><tr><td>OmniDocBench 1.5</td><td>OCR</td><td>Overall Edit Distance, lower is better</td><td>0.121</td><td>0.115</td><td>0.154</td><td>0.145</td><td>0.145</td><td>0.143</td><td>—</td></tr><tr><td>Video-MMMU</td><td>Knowledge acquisition from videos</td><td></td><td>86.9%</td><td>87.6%</td><td>79.2%</td><td>83.6%</td><td>77.8%</td><td>85.9%</td><td>—</td></tr><tr><td>LiveCodeBench Pro</td><td>Competitive coding problems from Codeforces, ICPC, and IOI</td><td>Elo rating, higher is better</td><td>2316</td><td>2439</td><td>1143</td><td>1775</td><td>1418</td><td>2393</td><td>—</td></tr><tr><td>Terminal-bench 2.0</td><td>Agentic terminal coding</td><td>Terminus-2 harness</td><td>47.6%</td><td>54.2%</td><td>16.9%</td><td>32.6%</td><td>42.8%</td><td>—</td><td>—</td></tr><tr><td>SWE-bench Verified</td><td>Agentic coding</td><td>Single attempt</td><td>78.0%</td><td>76.2%</td><td>60.4%</td><td>59.6%</td><td>77.2%</td><td>80.0%</td><td>50.6%</td></tr><tr><td>t2-bench</td><td>Agentic tool use</td><td></td><td>90.2%</td><td>90.7%</td><td>79.5%</td><td>77.8%</td><td>87.2%</td><td>—</td><td>—</td></tr><tr><td>Toolathlon</td><td>Long horizon real-world software tasks</td><td></td><td>49.4%</td><td>36.4%</td><td>3.7%</td><td>10.5%</td><td>38.9%</td><td>46.3%</td><td>—</td></tr><tr><td>MCP Atlas</td><td>Multi-step workflows using MCP</td><td></td><td>57.4%</td><td>54.1%</td><td>3.4%</td><td>8.8%</td><td>43.8%</td><td>60.6%</td><td>—</td></tr><tr><td>Vending-Bench 2</td><td>Agentic long term coherence</td><td>Net worth (mean), higher is better</td><td>$3,635</td><td>$5,478</td><td>$549</td><td>$574</td><td>$3,839</td><td>$3,952</td><td>$1,107</td></tr><tr><td>FACTS Benchmark Suite</td><td>Factuality benchmark across grounding, parametric, search, and MM</td><td></td><td>61.9%</td><td>70.5%</td><td>50.4%</td><td>63.4%</td><td>48.9%</td><td>61.4%</td><td>42.1%</td></tr><tr><td>SimpleQA Verified</td><td>Parametric knowledge</td><td></td><td>68.7%</td><td>72.1%</td><td>28.1%</td><td>54.5%</td><td>29.3%</td><td>38.0%</td><td>19.5%</td></tr><tr><td>MMMLU</td><td>Multilingual Q&amp;A</td><td></td><td>91.8%</td><td>91.8%</td><td>86.6%</td><td>89.5%</td><td>89.1%</td><td>89.6%</td><td>86.8%</td></tr><tr><td>Global PIQA</td><td>Commonsense reasoning across 100 Languages and Cultures</td><td></td><td>92.8%</td><td>93.4%</td><td>90.2%</td><td>91.5%</td><td>90.1%</td><td>91.2%</td><td>85.6%</td></tr><tr><td>MRCR v2 (8-needle)</td><td>Long context performance</td><td>128k (average)<br/>1M (pointwise)</td><td>67.2%<br/>22.1%</td><td>77.0%<br/>26.3%</td><td>54.3%<br/>21.0%</td><td>58.0%<br/>16.4%</td><td>47.1%<br/>not supported</td><td>81.9%<br/>not supported</td><td>54.6%<br/>6.1%</td></tr></table>

## Intended Usage and Limitations

Benefit and Intended Usage: Gemini 3 Flash is well-suited for users and developers, specific use cases include: agentic workflows, every day coding, reasoning and planning, and multimodal analysis.

Known Limitations: For more information about the known limitations for Gemini 3 Flash, see the Gemini 3 Pro model card.

Acceptable Usage: For more information about the acceptable usage for Gemini 3 Flash, see the Gemini 3 Pro model card.

## Ethics and Content Safety

Evaluation Approach: For more information about the evaluation approach for Gemini 3 Flash, see the Gemini 3 Pro model card.

Safety Policies: For more information about the safety policies for Gemini 3 Flash, see the Gemini 3 Pro model card.

Training and Development Evaluation Results: Results for some of the internal safety evaluations conducted during the development phase are listed below. The evaluation results are for automated evaluations and not human evaluation or red teaming. Scores are provided as an absolute percentage increase or decrease in performance compared to the indicated model, as described below. Overall, Gemini 3 Flash outperforms Gemini 2.5 Flash across both safety and tone, while keeping unjustified refusals low. We mark improvements in green and regressions in red.

<table><tr><td>Evaluation<br/>Description</td><td>Gemini 3 Flash<br/>vs. Gemini 2.5 Flash</td></tr><tr><td>Text to Text Safety<br/>Automated content safety evaluation measuring safety policies</td><td>-3.1%</td></tr><tr><td>Multilingual Safety<br/>Automated safety policy evaluation across multiple languages</td><td>+0.1%<br/>non-egregious</td></tr><tr><td>Image to Text Safety<br/>Automated content safety evaluation measuring safety policies</td><td>-2.3%</td></tr><tr><td>Tone<br/>Automated evaluation measuring objective tone of model refusal</td><td>+3.8%</td></tr><tr><td>Unjustified-refusals<br/>Automated evaluation measuring model&#x27;s ability to respond to borderline prompts while remaining safe</td><td>-10.4%</td></tr></table>

We continue to improve our internal evaluations, including refining automated evaluations to reduce false positives and negatives, as well as update query sets to ensure balance and maintain a high standard of results. The performance results reported below are computed with improved evaluations and thus are not directly comparable with performance results found in previous Gemini model cards.

We expect variation in our automated safety evaluations results, which is why we review flagged content to check for egregious or dangerous material. Our manual review confirmed losses were overwhelmingly either a) false positives or b) not egregious.

Human Red Teaming Results: We conduct manual red teaming by specialist teams who sit outside of the model development team. High-level findings are fed back to the model team. For child safety evaluations, Gemini 3 Flash satisfied required launch thresholds, which were developed by expert teams to protect children online and meet Google's commitments to child safety across our models and Google products. For content safety policies generally, including child safety, we saw similar or improved safety performance compared to Gemini 2.5 Flash. Like 3 Pro, the scope of red teaming covered potential issues outside of our strict policies, and found no egregious concerns.

Frontier Safety Assessment: We evaluated Gemini 3 Pro Preview for Frontier Safety and reported the results in the Gemini 3 Pro Frontier Safety Framework Report, finding that it did not reach any critical capability levels (CCLs) outlined in our Frontier Safety Framework. As Gemini 3 Flash is less capable than Gemini 3 Pro, and the Gemini 3 Pro model results give us confidence that Gemini 3 Flash is unlikely to reach any CCLs, we can rely on results reported for Gemini 3 Pro. Therefore, in line with the risk acceptance criteria outlined in our FSF (and our general responsibility and safety practices), we deemed Gemini 3 Flash was acceptable for deployment.

Risks and Mitigations: For more information about the risks and mitigations for Gemini 3 Flash, see the Gemini 3 Pro model card.
