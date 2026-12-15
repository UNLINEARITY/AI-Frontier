---
id: google:nano-banana-3-model-card
title: Nano Banana 3 Model Card
source_url: https://deepmind.google/models/model-cards/nano-banana-3/
source_sha256: 9e368bac80092037b4bb07557f7d38cbf7877c2198a331b6a9f883b6fd293c8f
ocr_sha256: b92032ba1e0ee21df7ff9a8d56a4a7cb56da506ab72f00b660971e1c87e6a25c
---

# Nano Banana 3 Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: December 2026

## Model Information

### Description

Nano Banana 3 is a member of the Gemini 3 series of models, a suite of highly-capable, natively multimodal reasoning models. Nano Banana 3 can comprehend input from different information sources, including text and images. Image and text output is generated in the response.

### Model dependencies

Nano Banana 3 is adapted from Gemini 3.6 Flash.

Certain new extended capabilities are enabled by other Gemini models, e.g. Gemini 4 Hydrogen.

### Inputs

Text strings (e.g., a prompt, document(s)) with a 64K token input and images, with a token context window of up to 1M.

### Outputs

Image, with a 4K token output and text, with a 64K token output.

### Architecture

Nano Banana 3 is adapted from Gemini 3.6 Flash. For more information about the model architecture for Gemini 3.6 Flash, see the Gemini 3.6 Flash model card.

## Model Data

### Training Dataset

Nano Banana 3 is adapted from Gemini 3.6 Flash. For more information about the training dataset for Gemini 3.6 Flash, see the Gemini 3.6 Flash model card.

### Training Data Processing

For more information about the training data processing for Nano Banana 3, see the Gemini 3.6 Flash model card.

## Implementation and Sustainability

### Hardware

Nano Banana 3 is adapted from Gemini 3.6 Flash. For more information about the hardware for Nano Banana 3 and our continued commitment to operate sustainably, see the Gemini 3.6 Flash model card.

### Software

Nano Banana 3 is adapted from Gemini 3.6 Flash. For more information about the software for Gemini 3.6 Flash, see the Gemini 3.6 Flash model card.

### Distribution

Nano Banana 3 is distributed in the following channels; respective documentation shared in line:

● Gemini app

● Google AI Studio

● Gemini API

● Gemini for business (via the API and rolling out to the agent)

● Google Search

● Google Ads

● Google Flow

● Gemini Notebook

● Google Pics

● Google Workspace (Docs, Slides, and Drive)

● Google Antigravity

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Gemini for business, see Google Cloud Platform Terms of Service. For more information, see Gemini Model API instructions and Gemini API quickstart.

## Evaluation

### Approach

Nano Banana 3 was evaluated using the methodology below:

● Capabilities / Benchmarks cover several different quality aspects of image generation, which are in two broad categories:

○ Capability sets: diverse Text-to-Image (T2I) and editing internal evals are used, covering a wide range of capabilities.

■ T2I: i18n Text Rendering, Factuality (world knowledge, EDU, etc), Tool-Use, Visual Design, Transparency, Font and Color control.

■ Editing: Stylization, Character Editing, Ink (doodle) based Editing, Product Recontextualization, Precise local editing, etc.

■ Multi-Turn: Covers both static and dynamic conversations.

○ Regression sets: popular use cases observed on Gemini 2.5 Flash Image (Nano Banana), Gemini 3 Pro Image (Nano Banana Pro), and Nano Banana 2.1 to ensure Nano Banana 3 does not show any noticeable regressions.

● Eval Methodology

○ SxS human eval to get Elo across diverse T2I, Editing on overall preference, design quality, etc.

○ Single sided AutoRater on factuality, text rendering, transparency and agentic tasks.

### Results

Results as of December, 2026 are listed below:

#### Capabilities: Text-to-Image

<table><tr><td>Capability Benchmark</td><td>Nano Banana 3 (Thinking)</td><td>Nano Banana 2.1 (Thinking)</td><td>GPT-Image-2.5 Sunburst</td></tr><tr><td>Visual Design</td><td>1015 ± 19.5</td><td>993 ± 13.0</td><td>1012 ± 13.0</td></tr><tr><td>Color Control</td><td>1033 ± 20.5</td><td>879 ± 14.5</td><td>1146 ± 17.0</td></tr><tr><td>Font Control</td><td>1034 ± 19.5</td><td>926 ± 15.0</td><td>1045 ± 14.0</td></tr><tr><td>World Knowledge</td><td>0.776</td><td>0.600</td><td>0.738</td></tr><tr><td>Text Rendering</td><td>0.716</td><td>0.592</td><td>0.652</td></tr><tr><td>Transparency</td><td>0.93</td><td>0.429</td><td>0.922</td></tr><tr><td>Agentic Thinking</td><td>0.601</td><td>0.201</td><td>0.450</td></tr><tr><td>Layered SVG</td><td>1093 ±14</td><td>-</td><td>994 ± 18</td></tr></table>

#### Capabilities: Editing

<table><tr><td>Capability Benchmark</td><td>Nano Banana 3 (Thinking)</td><td>Nano Banana 2.1 (Thinking)</td><td>GPT-Image-2.5 Sunburst</td></tr><tr><td>Character Consistency</td><td>1053 +/- 14</td><td>960 +/- 20</td><td>1016 +/- 9</td></tr><tr><td>Mask/Ink-Based Editing</td><td>1072 +/- 16</td><td>972 +/- 14</td><td>1065 +/- 16</td></tr><tr><td>Layer Decomposition</td><td>1109 +/- 24</td><td>-</td><td>997 +/- 17</td></tr><tr><td>Product Consistency</td><td>1053 +/- 15</td><td>979 +/- 12</td><td>1003 +/- 11</td></tr><tr><td>Stylization</td><td>1040 ± 17.5</td><td>1098 ± 13.0</td><td>970 ± 11.5</td></tr><tr><td>Precise Edit</td><td>0.824</td><td>0.701</td><td>0.794</td></tr></table>

## Intended Usage and Limitations

### Benefit and Intended Usage

Nano Banana 3 draws on the Gemini model’s real-world knowledge to generate detailed visuals, from complex infographics to real-world concepts. It is well-suited for applications that require:

● creation and editing of images with professional levels of precision and control and multiple, quick iterations

● generation of clear text for posters and intricate diagrams

● real-world knowledge

● localized text rendering across several languages

### Known Limitations

Nano Banana 3 may exhibit some of the general limitations of foundation models, such as hallucinations. There may also be occasional slowness or timeout issues.

Nano Banana 3 still has room for quality improvements in several areas:

● Poor text rendering in small text (often blurry in 1K outputs), long paragraphs, page length

● Character consistency is not always perfect between input images and generated output image

● Partial instruction following and ink persistence in masked/doodle based editing

● During image editing, we observe rare instances of persistent subject pose, where structural alignment from the input image is retained in the generated output image

● Occasional confusion around spatial localisation (e.g. left/right etc.)

● Limitations in using advanced capabilities with world knowledge, 3D reasoning and factuality

In addition to this, we are continually working to improve jailbreak resistance and have recently strengthened the mitigations across Frontier Safety.

The knowledge cutoff date for Gemini 3.6 Flash is March 2026 – users can expect updated information for some domains while in others they may find that the model’s knowledge is limited to January 2025 (in line with the Gemini 3 Model Family). For more information about known limitations, see the Gemini 3.6 Flash model card.

### Acceptable Usage

Google’s Generative AI Prohibited Use Policy applies to uses of the model in accordance with the applicable terms of service. Additionally, the model should not be integrated into certain systems (also found in Google’s Generative AI Prohibited Use Policy), including those that: (1) engage in dangerous or illicit activities, or otherwise violate applicable laws or regulations, (2) compromise the security of others’ or Google’s services, (3) engage in sexually explicit, violent, hateful, or harmful activities, (4) engage in misinformation, misrepresentation, or misleading activities.

## Ethics and Content Safety

### Evaluation Approach

For more information about the evaluation approach for Nano Banana 3, see the Gemini 3.6 Flash model card & Gemini 3.1 Flash Image model card.

### Safety Policies

For more information about the safety policies for Nano Banana 3, see the Gemini 3.6 Flash model card.

### Human Red Teaming Results

We conduct manual red teaming by specialist teams who sit outside of the model development team. High-level findings are fed back to the model team. For child safety evaluations, Nano Banana 3 was evaluated against our rigorous child safety standards, which were developed by expert teams to protect children online and meet Google’s commitments to child safety across our models and Google products. For content safety policies generally, including child safety, we saw similar or improved safety performance compared to Gemini 3 Flash. Additionally, the scope of red teaming covered potential issues outside of our strict policies, compared performance to Gemini 3.1 Pro, and found no egregious concerns.

### Frontier Safety Assessment

Nano Banana 3 is part of the Gemini 3 series of models. To assess Nano Banana 3 for frontier safety, we rely on our evaluations of Gemini 3.1 Pro and Gemini 3.7 Flash as outlined in our Frontier Safety Framework. We found that Gemini 3.1 Pro and Gemini 3.7 Flash did not reach any Tracked or Critical Capability Levels (T/CCLs). Our assessments have shown that Nano Banana 3 does not have meaningful new capabilities or material increases in performance compared to Gemini 3.1 Pro or Gemini 3.7 Flash, therefore based on these results, we are confident that Nano Banana 3 is also unlikely to reach any T/CCLs.

For more information on our Frontier Safety Assessment, read the Gemini 3.1 Pro Model Card and Gemini 3.7 Flash Model Card.

Certain new extended capabilities are enabled by other Gemini models, e.g. Gemini 4 Hydrogen. For more information on our frontier safety for these capabilities, read Gemini 4 Hydrogen Model Card

### Risks and Mitigations

Similar to our safety approach to our other Gemini models, we built safety at the core of Nano Banana 3:

● Pre-training mitigations: We used diverse synthetic captioning to improve the model’s ability to accurately represent a wide variety of concepts.

● Post-training mitigations: To maintain high information integrity and prevent unwanted outputs, we deployed advanced production filters.

Additionally, SynthID watermarks and C2PA Content Credentials enable users to verify AI-generated content and see an image's origin and edit history.

For more information about the risks and mitigations for the Gemini 3 & 4 series, including Nano Banana 3, see the Gemini 3.1 Pro Model Card, Gemini 3.7 Flash Model Card and Gemini 4 Hydrogen Model Card
