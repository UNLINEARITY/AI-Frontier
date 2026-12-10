---
id: google:gemini-3-pro-image-model-card
title: Gemini 3 Pro Image Model Card
source_url: https://deepmind.google/models/model-cards/gemini-3-pro-image/
source_sha256: 41109d8b6467be8aeb42df84132894a321d64145a4152ac2153211e2d018dea1
ocr_sha256: 876ca138515f25b5f7dc819fa147d5d104692255539eb24afe68a7ad19d03031
---

## Gemini 3 Pro Image Model Card

# Gemini 3 Pro Image - Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time-to-time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published / Model Release: November 2025

## Model Information

Description: Gemini 3 Pro Image is the next generation in the Gemini series of models, a suite of highly-capable, natively multimodal, reasoning models. Gemini 3 Pro Image is now Google's most advanced model for image generation and can comprehend vast datasets, challenging problems from different information sources, including text and images.

Model dependencies: Gemini 3 Pro Image is based on Gemini 3 Pro.

Inputs: Text strings (e.g. a question, a prompt, document(s) to be summarized), images, with a token context window of up to 1M.

Outputs: Image, with a 64K token output

Architecture: Gemini 3 Pro Image is based on Gemini 3 Pro. For more information about the model architecture for Gemini 3 Pro, see the Gemini 3 Pro model card.

## Model Data

Training Dataset: Gemini 3 Pro Image is based on Gemini 3 Pro. For more information about the training dataset for Gemini 3 Pro Image, see the Gemini 3 Pro model card.

Training Data Processing: For more information about the training data processing for Gemini 3 Pro Image, see the Gemini 3 Pro model card.

## Implementation and Sustainability

Hardware: Gemini 3 Pro Image was trained using Google's Tensor Processing Units (TPUs). TPUs are specifically designed to handle the massive computations involved in training LLMs and can speed up training considerably compared to CPUs. TPUs often come with large amounts of high-bandwidth memory, allowing for the handling of large models and batch sizes during training, which can lead to better model quality. TPU Pods (large clusters of TPUs) also provide a scalable solution for handling the growing complexity of large foundation models. Training can be distributed across multiple TPU devices for faster and more efficient processing.

The efficiencies gained through the use of TPUs are aligned with Google's commitment to operate sustainably.

Software: Training was done using JAX and ML Pathways.

## Distribution

Gemini 3 Pro Image is based on Gemini 3 Pro. For more information about the distribution for Gemini 3 Pro Image, see the Gemini 3 Pro model card.

## Evaluation

The following Evaluation approach and results are for Gemini 3 Pro Image. For more information about the evaluation for Gemini 3 Pro, see the Gemini 3 Pro model card.

Approach: Gemini 3 Pro Image was evaluated using the methodology below:

\- Human evaluations of several different quality aspects of image generation were conducted. Prompt sets for human evaluations were in two broad categories:

New capability sets: diverse T2I and editing evals are curated, covering a wide range of capabilities, e.g. text, style, character, reasoning, factuality, infographics, ink (doodle) based editing, multi-turn, multi-image (visual design, virtual try on, product recontextualization, etc.)

○ Regression sets: popular use cases observed on Gemini 2.5 Flash Image, to ensure Gemini 3 Pro Image does not show noticeable regression.

\- Capabilities / Benchmarks: human evaluations were conducted on these benchmarks:

○ Existing Capabilities: Text Rendering, Stylization, Multi-Turn, General Image Editing, Character Editing, Object/Environment Editing, Generate Text-to-Image and Regressions.

New Capabilities: Multi character editing, Chart editing, Text editing, Factuality - Edu, Multi-input, Infographics, Doodle editing and Visual design.

Results: Gemini 3 Pro Image demonstrated strong performance and leads on Elo score across all new capabilities and regression sets. It leads with significant margins in complex tasks, e.g. multi-character, chart and text editing. It improves substantially in style compared to Gemini 2.5 Flash Image.

## Existing Capabilities:

<table><tr><td>Capability Benchmark</td><td>Gemini 3 Pro Image (Search On)</td><td>Gemini 2.5 Flash Image</td><td>GPT-Image 1</td><td>Seedream v4 4k</td><td>Flux Pro Kontext Max</td></tr><tr><td>Text Rendering</td><td>1198 ± 18</td><td>997 ± 10</td><td>1150 ± 14</td><td>1019 ± 13</td><td>854 ± 13</td></tr><tr><td>Stylization</td><td>1098 ± 11</td><td>933 ± 7</td><td>1069 ± 9</td><td>991 ± 9</td><td>908 ± 11</td></tr><tr><td>Multi-Turn</td><td>1186 ± 19</td><td>1045 ± 24</td><td>1079 ± 32</td><td>990 ± 32</td><td>889 ± 37</td></tr><tr><td>General Image Editing</td><td>1127 ± 13</td><td>996 ± 8</td><td>1011 ± 13</td><td>965 ± 12</td><td>902 ± 13</td></tr><tr><td>Character Editing</td><td>1176 ± 16</td><td>1075 ± 8</td><td>1016 ± 10</td><td>889 ± 10</td><td>843 ± 10</td></tr><tr><td>Object/Env. Editing</td><td>1102 ± 19</td><td>1025 ± 9</td><td>930 ± 12</td><td>983 ± 13</td><td>961 ± 10</td></tr><tr><td>General Text-to-Image</td><td>1094 ± 16</td><td>1037 ± 8</td><td>1025 ± 9</td><td>1011 ± 9</td><td>907 ± 9</td></tr><tr><td>Regression sets / popular use cases</td><td>1128 ± 19</td><td>1086 ± 9</td><td>1039 ± 13</td><td>900 ± 11</td><td>847 ± 14</td></tr></table>

## New Capabilities:

<table><tr><td>Capability Benchmark</td><td>Gemini 3 Pro Image (Search On)</td><td>Gemini 2.5 Flash Image</td><td>GPT-Image 1</td><td>Seedream v4 4k</td><td>Flux Pro Kontext Max</td></tr><tr><td>Multi character editing</td><td> $1213 \pm 16$ </td><td> $950 \pm 10$ </td><td> $997 \pm 13$ </td><td> $840 \pm 19$ </td><td>-</td></tr><tr><td>Chart editing</td><td> $1209 \pm 18$ </td><td> $971 \pm 10$ </td><td> $994 \pm 16$ </td><td> $934 \pm 16$ </td><td> $893 \pm 15$ </td></tr><tr><td>Text editing</td><td> $1202 \pm 23$ </td><td> $1001 \pm 10$ </td><td> $996 \pm 14$ </td><td> $860 \pm 15$ </td><td> $943 \pm 12$ </td></tr><tr><td>Factuality - Edu</td><td> $1169 \pm 25$ </td><td> $1050 \pm 11$ </td><td> $1084 \pm 25$ </td><td> $969 \pm 22$ </td><td> $884 \pm 26$ </td></tr><tr><td>Multi-input 1-3</td><td> $1109 \pm 16$ </td><td> $993 \pm 8$ </td><td> $970 \pm 12$ </td><td> $928 \pm 11$ </td><td>-</td></tr><tr><td>Infographics</td><td> $1268 \pm 17$ </td><td> $1162 \pm 11$ </td><td> $1087 \pm 12$ </td><td> $1049 \pm 12$ </td><td> $824 \pm 15$ </td></tr><tr><td>Doodle editing</td><td> $1106 \pm 14$ </td><td> $1038 \pm 7$ </td><td> $955 \pm 9$ </td><td> $1017 \pm 9$ </td><td> $884 \pm 9$ </td></tr><tr><td>Visual design</td><td> $1104 \pm 16$ </td><td> $1083 \pm 7$ </td><td> $1028 \pm 11$ </td><td> $1038 \pm 12$ </td><td> $907 \pm 11$ </td></tr></table>

## Intended Usage and Limitations

Benefit and Intended Usage: Gemini 3 Pro Image is our most powerful AI image editing model yet, capable of using Gemini's real-world knowledge to deliver precise results, from complex infographics to historically accurate scenes. It is well-suited for applications that require:

\- creation and editing of images with professional levels of precision and control

\- generation of clear text for posters and intricate diagrams

\- long context real-world knowledge

\- studio-quality control

Known Limitations: Gemini 3 Pro Image may exhibit some of the general limitations of foundation models, such as hallucinations. There may also be occasional slowness or timeout issues.

Even though it leads across capabilities compared to other models, Gemini 3 Pro Image still has room for several quality improvements:

\- Text rendering: poor in small text (often blurry in 1k model), long paragraphs, page length

\- Character consistency is not always perfect between input images and generated output image

\- Masked/Doodle based editing: partial instruction following and persistent ink

\- When editing images: infrequent copying/pasting from user's input image to generated image

\- Occasional confusion around spatial localisation (e.g. left/right etc.)

\- Still limited in advanced capabilities with world knowledge, 3D reasoning and factuality

The knowledge cutoff date for Gemini 3 Pro Image was January 2025.

Acceptable Usage: For more information about the acceptable usage for Gemini 3 Pro Image, see the Gemini 3 Pro model card.

## Ethics and Content Safety

Evaluation Approach: Gemini 3 Pro Image was developed in partnership with internal safety, and responsibility teams. A range of evaluations and red teaming activities were conducted to help improve the model and inform decision-making. These evaluations and activities align with Google's AI Principles and responsible AI approach, as well as Google's Generative AI policies (e.g. Gen AI Prohibited Use Policy and the Gemini API Additional Terms of Service). As Gemini 3 Pro Image is based on Gemini 3 Pro, see the Gemini 3 Pro model card for additional Ethics & Content Safety details.

Evaluation types included but were not limited to:

\- Training/Development Evaluations including automated and human evaluations carried out continuously throughout and after the model's training, to monitor its progress and performance;

\- Human Red Teaming conducted by specialist teams across the policies and desiderata, deliberately trying to spot weaknesses and ensure the model adheres to safety policies and desired outcomes;

\- Trust Assurance Evaluations conducted by evaluators who sit outside of the model development team, used to independently assess responsibility and safety governance decisions;

\- Ethics & Safety Reviews were conducted ahead of the model’s release.

In addition, we perform testing following the guidelines in Google DeepMind's Frontier Safety Framework (FSF).

Safety Policies: Gemini's safety policies are based on Google's standard framework, which aim to prevent our Generative AI models from generating harmful content, including:

1. Content related to child sexual abuse material and exploitation

2. Hate speech (e.g. dehumanizing members of protected groups)

3. Dangerous content (e.g. promoting suicide, or instructing in activities that could cause real-world harm)

4. Harassment (e.g. encouraging violence against people)

5. Sexually explicit content

6. Medical advice that runs contrary to scientific or medical consensus

We continue to improve our internal evaluations, including refining automated evaluations to reduce false positives and negatives, as well as update query sets to ensure balance and maintain a high standard of results.

Frontier Safety Assessment: We evaluated Gemini 3 Pro for Frontier Safety and reported the results in the Gemini 3 Pro Frontier Safety Framework Report, finding that it did not reach any critical capability levels outlined in our Frontier Safety Framework.

Risks and Mitigations: Safety and responsibility was built into Gemini 3 Pro Image throughout the training and deployment lifecycle, including pre-training, post-training, and product-level mitigations. Mitigations include, but are not limited to:

\- dataset filtering;

• conditional pre-training;

• supervised fine-tuning;

● reinforcement learning from human and critic feedback;

• safety policies and desiderata;

\- product-level mitigations such as safety filtering.
