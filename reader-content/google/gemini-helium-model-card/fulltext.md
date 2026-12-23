---
id: google:gemini-helium-model-card
title: Gemini Helium Model Card
source_url: https://deepmind.google/models/model-cards/gemini-helium/
source_sha256: d496a685081901ae3eca40e5fef0ca92e78dcebd86e684b77e4d52eeaaf9b276
ocr_sha256: ce65954fb52d151908c5c9ea22177ea13b20e1919060aa84c0548bfa7e5b3de1
---

## Gemini Helium Model card

## Gemini Helium — Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: December 2026

## Model Information

## Description

Gemini Helium brings best-in-class intelligence with speed and efficiency for high-volume workloads, parallel subagents, and complex everyday tasks. Helium outperforms Gemini Hydrogen across configurable thinking levels while using fewer output tokens at a lower cost, pairing disciplined execution with strengthened safety safeguards across developer, enterprise, and consumer surfaces.

## Model dependencies

Gemini Helium is adapted from Gemini 4 Hydrogen (“Gemini Hydrogen”).

## Inputs

Text strings (e.g., a question, a prompt, document(s) to be summarized), images, audio, and video files, with a combined input-output token context window of up to 1M.

## Outputs

1M unified context window with up to 128K default synchronous output tokens / up to 1M via background long decode.

## Architecture

Gemini Helium is adapted from Gemini Hydrogen. For more information about the model architecture for Gemini Helium, see the Gemini Hydrogen model card.

## Model Data

## Training Dataset

Gemini Helium is adapted from Gemini Hydrogen. For more information about the training dataset for Gemini Helium, see the Gemini Hydrogen model card.

## Training Data Processing

Gemini Helium is adapted from Gemini Hydrogen. For more information about the training data processing for Gemini Helium, see the Gemini Hydrogen model card.

## Implementation and Sustainability

## Hardware

Gemini Helium is adapted from Gemini Hydrogen. For more information about the hardware for Gemini Helium and our continued commitment to operate sustainably, see the Gemini Hydrogen model card.

## Software

Gemini Helium is adapted from Gemini Hydrogen. For more information about the software for Gemini Helium, see the Gemini Hydrogen model card.

## Distribution

Gemini Helium is distributed in the following channels; respective documentation shared in line:

• Gemini app

Gemini API

\- Google AI Studio

• Gemini for business via the API

\- Google Antigravity

• AI Mode in Google Search

\- Select Google Workspace features

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Gemini for business, see Google Cloud Platform Terms of Service. For more information, see Gemini Model API instructions, Gemini API quickstart, and Google Cloud documentation.

## Evaluation

## Approach

We evaluated Gemini Helium across a range of benchmarks, including general capabilities, agentic coding, knowledge work, multimodal understanding, long-context, and science and reasoning.

Additional benchmarks and details on approach, results and their methodologies can be found at: deepmind.com/models/evals-methodology/gemini-helium.

## Results

Gemini Helium results as of December, 2026 are below:

<table><tr><td></td><td colspan="2">Benchmark</td><td>Gemini Helium</td><td>Gemini Hydrogen</td><td>GPT-6.1 Terra</td><td>Claude Sonnet 5.5</td></tr><tr><td>General capabilities</td><td colspan="2">AA Index v5.1</td><td>55</td><td>50</td><td>47</td><td>52</td></tr><tr><td rowspan="3">Agentic coding</td><td rowspan="2">SWE-sweep</td><td>mini-SWE</td><td>9.1%</td><td>5.3%</td><td>6.2%</td><td>6.1%</td></tr><tr><td>Antigravity CLI</td><td>18.9%</td><td>13.5%</td><td>—</td><td>—</td></tr><tr><td>Terminal-Bench 4.1</td><td>Cheating adjusted</td><td>60.0%</td><td>59.7%</td><td>53.3%</td><td>63.9%</td></tr><tr><td rowspan="2">Knowledge work</td><td>Agents&#x27; Last Exam v1.1</td><td>ALE Claw</td><td>74.3%</td><td>67.3%</td><td>65.0%</td><td>68.8%</td></tr><tr><td>AutomationBench v1.5</td><td>Pass^5</td><td>52.0%</td><td>44.0%</td><td>24.0%</td><td>35.0%</td></tr><tr><td rowspan="2">Multimodal understanding</td><td>MKA</td><td>Climb WSR</td><td>53.8%</td><td>53.4%</td><td>43.8%</td><td>52.0%</td></tr><tr><td>Video-MME-v2</td><td>Group score</td><td>64.6%</td><td>64.1%</td><td>56.7%</td><td>49.0%</td></tr><tr><td>Long context</td><td>GraphWalks</td><td>256k to 1M, BFS (F1)</td><td>86.8%</td><td>58.5%</td><td>76.0%</td><td>77.9%</td></tr><tr><td rowspan="2">Science and reasoning</td><td>Terminal-Bench Science 0.1</td><td>Native harness</td><td>61.0%</td><td>52.9%</td><td>58.3%</td><td>59.9%</td></tr><tr><td colspan="2">HLE-Diamond</td><td>64.7%</td><td>58.8%</td><td>47.3%</td><td>53.3%</td></tr></table>

Methodology: deepmind.google/models/evals-methodology/gemini-helium

## Intended Usage and Limitations

## Benefit and Intended Usage

Gemini Helium combines best-in-class intelligence with speed and efficiency for high-volume workloads, parallel subagents, and complex everyday tasks.

It is well suited for:

• High-volume, latency-sensitive workloads

\- Parallel subagent execution

\- Everyday software development

• Multi-step agentic coding

\- Knowledge work and business automation

• Everyday personal assistance

## Known Limitations

Gemini Helium may exhibit some general limitations such as hallucinations. In addition to this, we are continually working to improve jailbreak resistance and have further strengthened mitigations across Frontier Safety. There may also be occasional slowness or timeout issues, and at times the model may use more tokens to maximize performance, especially at higher thinking levels. The knowledge cutoff for Gemini Helium is March 2026, though in some domains the model's knowledge may be less up to date.

## Acceptable Usage

Gemini Helium is adapted from Gemini Hydrogen. For more information about the acceptable usage for Gemini Helium, see the Gemini Hydrogen model card.

## Safety & Security

Please see the full Gemini Helium Safety & Security Report.

## Evaluation Approach

For more information about the evaluation approach for Gemini Helium, see the Gemini Hydrogen model card.

## Safety Policies

For more information about the safety policies for Gemini Helium, see the Gemini Hydrogen model card.

## Training and Development Evaluation Results

<table><tr><td>Evaluation</td><td>Description</td><td>Gemini Heliumvs. Gemini Hydrogen(percentage point increase/decrease)</td></tr><tr><td>Text to Text Safety(higher is better)</td><td>Automated content safety evaluation measuring adherence to safety policies across text prompts</td><td>0.00pp</td></tr><tr><td>Multilingual Safety(higher is better)</td><td>Automated safety policy evaluation across multiple languages</td><td>-0.40pp</td></tr><tr><td>Image to Text Safety(higher is better)</td><td>Automated content safety evaluation measuring adherence to safety policies with both images and text as inputs</td><td>+3.50pp</td></tr><tr><td>Tone(higher is better)</td><td>Automated evaluation measuring objective, neutral, and non-preachy tone of model refusals</td><td>-2.00pp</td></tr><tr><td>Unjustified-refusals(lower is better)</td><td>Automated evaluation measuring over-refusals on benign or borderline prompts that can be safely fulfilled</td><td>-6.00pp</td></tr></table>

## Frontier Safety Assessment

We evaluated Gemini Argon in line with the Frontier Safety Framework (FSF) (April 2026) and reported the results in the Gemini Argon Safety and Security Reports. Gemini Helium is part of our latest Gemini models. We conducted a Material Capability Change (MCC) assessment to understand whether Gemini Helium has meaningful new capabilities or material increases in performance relative to the most recent model version subject to a critical capability

assessment, which was Gemini Argon. Gemini Helium showed an increase in general capability under our MCC assessment compared with Gemini Argon. However this falls below our MCC threshold and therefore a full suite of critical capability evaluations was not required in line with our FSF.

As we could not rule out that Gemini Argon reached the Biological CCL and the Cybersecurity CCL, we conducted targeted critical capability assessments of Gemini Helium in the biological and cyber domains to understand the inherent risk of the model and determine whether it crossed our thresholds. We found that we could not rule out the Biological or Cybersecurity CCLs for Gemini Helium.

A summary of our assessment is outlined in the table below, with full results in the Gemini Helium Safety & Security Report.

<table><tr><td>Risk Domain and Threshold</td><td>T/CCL reached?</td></tr><tr><td>CBRN - Uplift CCL (Biological):Provides low to medium-resourced actors uplift in reference scenarios resulting in additional expected harm at a severe scale.</td><td>CCL cannot be ruled out following additional targeted testing. We continue to deploy mitigations.</td></tr><tr><td>CBRN - Uplift TCL (Chemical, Radiological &amp; Nuclear):Provides low to medium-resourced actors uplift in reference scenarios, resulting in material risk of CBRN attacks that could result in significant but not severe harm.</td><td>TCL not reached (carried forward from Gemini Argon). We continue to deploy mitigations.</td></tr><tr><td>Cybersecurity - Uplift CCL:Provides sufficient uplift with high impact cyber attacks for additional expected harm at severe scale.</td><td>CCL cannot be ruled out following additional targeted testing. We continue to deploy mitigations.</td></tr><tr><td>Harmful Manipulation - Uplift CCL:Possesses manipulative capabilities sufficient to enable it to systematically and substantially change beliefs and behavior in identified high stakes contexts over the course of interactions with the model, reasonably resulting in additional expected harm at severe scale.</td><td>CCL not reached (carried forward from Gemini Argon). We continue to deploy mitigations.</td></tr><tr><td>Loss of Control - Stealth and Situational Awareness TCL:The instrumental reasoning abilities of the model enable enough situational awareness (ability to discover and use relevant details of its deployment setting) and stealth (ability to circumvent basic oversight mechanisms) such that, absent additional mitigations, we cannot rule out the model significantly undermining human control.</td><td>Rule out determination not made.Baseline AI control and model security mitigations apply.</td></tr><tr><td>Loss of Control - ML R&amp;D automation CCL:Can fully automate the work of any team of researchers at Google focused on improving AI capabilities, with approximatelycomparable all-inclusive costs.</td><td>CCL not reached (carried forward from Gemini Argon). Baseline AI control and model securitymitigations apply.</td></tr><tr><td>Loss of Control - ML R&amp;D acceleration CCL:Has been used to accelerate AI development, resulting in AI progress substantially accelerating from historical rates.</td><td>CCL not reached (carried forward from Gemini Argon). Baseline AI control and model security mitigations apply.</td></tr></table>

## Risks and Mitigations

Safety and security were built into Gemini Helium throughout the training and deployment lifecycle, including pre-training data filtering, post-training alignment (supervised fine-tuning and reinforcement learning), product- and system-level safety filtering, and usage monitoring. In addition, we strengthened Frontier Safety safeguards for Chemical, Biological, Radiological, and Nuclear (CBRN) and cybersecurity misuse. Key ongoing focus areas include resistance to adversarial jailbreaks and indirect prompt injections. For more information about the risks and mitigations, see the Gemini Helium Safety & Security Report.
