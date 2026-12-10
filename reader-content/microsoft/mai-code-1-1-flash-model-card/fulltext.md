---
id: microsoft:mai-code-1-1-flash-model-card
title: MAI-Code-1.1-Flash Model Card
source_url: https://microsoft.ai/models/mai-code-1-flash/
source_sha256: 9caf4abe4c8eb6c3b5e1dfd5c61238e42139510bf4c5690d6115d9277f59e22f
ocr_sha256: d6dd4056f3fd5aa2abb837da5e831b1e8f3be80b95907a01bc70c2ff1bab08e8
---

# MAI-Code-1.1-Flash model card

## Model Summary

<table><tr><td>Developer</td><td>Microsoft Corporation<br>Authorized Representative: Microsoft Ireland Operations Limited (MIOL)<br>70 Sir John Rogerson's Quay, Dublin 2, D02 R296, Ireland</td></tr><tr><td>Description</td><td>MAI-Code-1.1-Flash is a text-to-text and image-to-text coding model built for fast, efficient assistance in everyday developer workflows. The model is optimized to deliver high-quality coding help with low latency and low serving cost, making it well-suited for tasks such as agentic coding in real repositories, repository question answering, refactoring, and tool-using developer scenarios.</td></tr><tr><td>Model architecture</td><td>The model uses a transformer architecture with self-attention using sparse Mixture-of-Experts layers.</td></tr><tr><td>Parameters</td><td>138B total, 5B active</td></tr><tr><td>Inputs</td><td>Text, Image</td></tr><tr><td>Context length</td><td>256K tokens</td></tr><tr><td>Outputs</td><td>Text</td></tr><tr><td>Public data summary</td><td>https://microsoft.ai/pdf/MAI-Code-1.1-Flash-Data-Card.PDF</td></tr><tr><td>Training dates</td><td>March 2026 - August 2026</td></tr><tr><td>Release date</td><td>August 11, 2026</td></tr><tr><td>Release date in the EU</td><td>August 11, 2026</td></tr><tr><td>License</td><td>Various product and service terms where the model is deployed, including, for those who purchased through GitHub, the GitHub Customer Agreement or the GitHub Terms of Services and the GitHub Generative AI Services terms, and for those who purchased through Microsoft, the applicable Microsoft license agreement and the Microsoft Product Terms for GitHub Offerings..</td></tr><tr><td>Model dependencies</td><td>MAI-Thinking-1<br>MAI-Code-1-Flash</td></tr><tr><td>Additional related assets</td><td>N/A</td></tr><tr><td>Acceptable use policy</td><td>As described in the License section above and the GitHub Acceptable Use Policies and the Microsoft Enterprise AI Services Code of Conduct. Subsequent integrations of MAI-Code-1.1-Flash may be subject to different terms of service and policies.</td></tr></table>

## Key capabilities

## About this model

MAI-Code-1.1-Flash is a text-to-text and image-to-text coding model built by Microsoft for fast, efficient assistance in everyday developer workflows. The model is optimized to deliver high-quality coding help with low latency and low serving cost, making it well-suited for tasks such as agentic coding in real repositories, repository question answering, refactoring, and tool-using developer scenarios inside GitHub Copilot.

## Key model capabilities

\- Agentic coding in real developer environments, trained directly with the GitHub Copilot harness.

\- Adaptive solution-length control, stays concise for simple requests and spends more reasoning budget on complex tasks.

\- Strong instruction-following across single-turn and multi-turn scenarios.

\- Competitive reasoning across math, science, and visual coding tasks.

## Key use cases

MAI-Code-1.1-Flash is a coding-focused generative model intended for interactive developer assistance and agentic coding tasks inside GitHub Copilot in Visual Studio Code. Primary use cases include code generation and completion, repository question answering, refactoring, telemetry-grounded coding tasks, and agentic tool use. GitHub Copilot CLI support is planned for a later rollout. The relevant terms of service and acceptable use policy for GitHub Copilot Business and Enterprise users can be found here, and the terms of service and acceptable use policy for Copilot Free, Pro, and Pro+ users can be found here.

## Pricing

To be finalized

## Technical specs

## Training cut-off date

Pretraining cut-off date: December 2025

## Supported languages

English

## Optimizing model performance

MAI-Code-1.1-Flash was trained directly with the GitHub Copilot harness used in production, so offline improvements translate into real-world developer quality. It also uses adaptive solution length control, staying concise about simpler requests and spending more reasoning budget on harder problems.

## Training disclosure

## Training, testing and validation

MAI-Code-1.1-Flash was trained end to end by Microsoft on carefully curated data using Microsoft infrastructure and data pipelines. The development pipeline spans pre-training, mid-training, supervised fine-tuning, and reinforcement learning, starting from MAI-Thinking-1's compressed 5B-active-parameter mid-training checkpoint.

A lightweight supervised fine-tuning stage on curated instruction-following and agentic task data was applied on top of that mid-training checkpoint to establish reliable instruction- and format-following behavior. An additional "mid2" training phase used approximately 2 million diverse synthetic agentic tasks, organized into two progressive stages from simpler to more complex scenarios. A final large-scale reinforcement learning stage was conducted on diverse agentic tasks spanning more than 150,000 environments to strengthen per-token intelligence and end-to-end task quality. Synthetic data techniques — including prompt rewriting, rubrics synthesization, process supervision, and repo-level synthesization — were used throughout to maintain learnability as the model improved.

For testing and validation, MAI-Code-1.1-Flash was evaluated using both public benchmarks and internal benchmarks built from real developer scenarios. All evaluations were run with the GitHub Copilot production harness used to serve users, covering software engineering tasks, repository question answering, refactoring, and telemetry-grounded tasks adapted from real GitHub Copilot usage, so offline measurements reflect real-world model behavior.

## Distribution

## Distribution channels

Available in GitHub Copilot for all clients.

## Responsible AI considerations

## Safety techniques

Safety is addressed across the full training pipeline. During pre-training, harmful content is filtered out or demoted in the data mixture to reduce exposure during base model learning. In later training phases, including supervised fine-tuning and reinforcement learning, alignment techniques are applied to shape model behavior, reinforce safe and helpful responses, and discourage harmful, unsafe, or otherwise undesirable outputs.

## Safety evaluations

This model was evaluated for safety using a combination of cybersecurity benchmarks and secure coding assessments, including CyberBench, CyberSecEval, and SecRepo, to assess its ability to withstand real-world security threats, avoid introducing vulnerabilities, and align with secure coding standards. Additional safety evaluations were conducted through a structured release process using production model APIs with safety classifiers and filters applied. These layered methodologies help ensure the model meets rigorous safety and security requirements before deployment.

## Known limitations

As with any large language model, AI-generated text and code from MAI-Code-1.1-Flash may be inaccurate, incomplete, or otherwise incorrect. Developers should review, test, and validate outputs before relying on them in production or other consequential contexts.

## Acceptable use

## Acceptable use policy

MAI-Code-1.1-Flash is intended for commercial use within GitHub Copilot and its supported clients. Use of the model is governed by the applicable GitHub Copilot terms of service and Microsoft's Enterprise AI Code of Conduct, including restrictions on generating harmful, unlawful, or otherwise prohibited content.

## Quality and performance evaluations

MAI-Code-1.1-Flash was evaluated across a broad set of benchmarks covering agentic coding, web app generation, and image-to-code scenarios. Key improvements on top of MAI-Code-1-Flash are:

<table><tr><td></td><td colspan="2">MAI-Code-1.1-Flash</td><td colspan="2">MAI-Code-1-Flash</td><td colspan="2">Haiku 4.5</td><td colspan="2">GPT 5.4 mini</td></tr><tr><td></td><td>Pass rate</td><td>Tokens usage</td><td>Pass rate</td><td>Tokens usage</td><td>Pass rate</td><td>Tokens usage</td><td>Pass rate</td><td>Tokens usage</td></tr><tr><td>SWE-Bench Verified</td><td>72.6</td><td>8.6K</td><td>71.6</td><td>10.8K</td><td>69.8</td><td>20.9K</td><td>69.2</td><td>9.4K</td></tr><tr><td>Terminal Bench 2.1</td><td>62.9</td><td>17.0K</td><td>51.7</td><td>14.2K</td><td>49.4</td><td>25.5K</td><td>60.7</td><td>21.9K</td></tr></table>

Enabling vision capabilities for coding tasks.

<table><tr><td></td><td></td><td colspan="2">MAI-Code-1.1-Flash</td><td colspan="2">Haiku 4.5</td><td colspan="2">GPT 5.4 mini</td></tr><tr><td></td><td></td><td>Pass rate</td><td>Tokens usage</td><td>Pass rate</td><td>Tokens usage</td><td>Pass rate</td><td>Tokens usage</td></tr><tr><td rowspan="2">WebApp development (internal)</td><td>Text2WebApp</td><td>74.1</td><td>17.1K</td><td>11.5</td><td>60.0K</td><td>58.3</td><td>36.4K</td></tr><tr><td>ScreenShot2WebApp</td><td>42.1</td><td>10.5K</td><td>10.0</td><td>33.9K</td><td>39.3</td><td>26.6K</td></tr><tr><td>Vision2Web</td><td>Vision2Web Level3</td><td>11.5</td><td>15.1K</td><td>13.7</td><td>36.5K</td><td>10.1</td><td>3.7K</td></tr></table>

For more general benchmarks, refer to MAI-Code-1-Flash model card here.

## Benchmarking methodology

SWE-Bench Verified, Terminal Bench 2.1 were evaluated in the same VS Code-based harness used to evaluate production GitHub Copilot workflows. Pass rates are measured end to end, with repository context, tool calls, and verification included, rather than in a stripped-down benchmark environment. Solution length is reported as the average number of tokens used per completed task; shorter responses are better when pass rates are comparable. All compared models were evaluated in the same harness with the same settings to keep the comparison consistent.

## Public data summary

Pre-training used a data mixture combining diverse, high-quality sources — including web text, code, books, and technical documents — carefully deduplicated and filtered to maximize knowledge coverage while reducing memorization of low-quality content. Post-training used synthetic and open-source coding datasets spanning SWE task completion (SWE-Bench variants, repository sampling, and bug-bounty data), codebase question answering (repository- and file-level QA), and instruction following for developer workflows (debug, explain, build, and improve). To read more about the data used to train MAI-Code-1.1-Flash, please see the public data summary here.
