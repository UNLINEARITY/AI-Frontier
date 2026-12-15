---
id: microsoft:mai-image-2-7-model-card
title: MAI-Image-2.7 Model Card
source_url: https://microsoft.ai/news/introducing-mai-image-2-7/
source_sha256: 7e52175a83fb6065d19b26e8cb78b5369650497e4d833679f0f9c0b5481f249e
ocr_sha256: c72629810fa45ab7ab1432ef6c467d821fc7a6f333adb07ce2a96004cebc6e2e
---

# MAI Image 2.7 / MAI Image 2.7 Flash Model Card

Date: Nov 2026

## Model Summary

<table>
<tr><td>Developer</td><td>Microsoft Corporation<br>Authorized Representative: Microsoft Ireland Operations Limited (MIOL)<br>70 Sir John Rogerson's Quay, Dublin 2, D02 R296, Ireland</td></tr>
<tr><td>Description</td><td>MAI Image 2.7 is a diffusion-based generative model designed for both high-quality text-to-image synthesis and precise, controllable image-to-image editing. It progressively transforms random noise into a coherent image aligned with a given text prompt, leveraging a flow-matching loss to learn a continuous transformation between the noise distribution and the data distribution. MAI Image 2.7 excels at precise, surgical edits with consistency - enabling users and developers to make targeted object edits, adapt layouts, update text, clean up artifacts like motion blur, and preserve visual consistency across iterations. Additional models are used for prompt enhancement before inputs are sent to MAI Image 2.7.</td></tr>
<tr><td>Model architecture</td><td>Diffusion-based generative architecture for text-to-image synthesis and image-to-image editing</td></tr>
<tr><td>Parameters</td><td>$2 \times 10^{10}$ (20B) non-embedding parameters</td></tr>
<tr><td>Inputs</td><td>Text input; Image input (for editing workflows)</td></tr>
<tr><td>Context length</td><td>32K tokens</td></tr>
<tr><td>Outputs</td><td>Image output. Maximum total pixel count: 4,194,304 (equivalent to 2048×2048). Either dimension can exceed 2048 as long as the total stays within the limit.</td></tr>
<tr><td>Public data summary</td><td>Public data summary available here</td></tr>
<tr><td>Training dates</td><td>April 2026 – November 2026</td></tr>
<tr><td>Release date</td><td>November 17, 2026 (2.7)</td></tr>
<tr><td>Release date in the EU</td><td>November 17, 2026</td></tr>
<tr><td>License</td><td>Various product and service terms where the model is deployed, such as Arena AI, MAI Labs and Microsoft Foundry.</td></tr>
<tr><td>Model dependencies</td><td>MAI Image 2.7 Flash is an optimized version of MAI Image 2.7.</td></tr>
<tr><td>Additional related assets</td><td>N/A</td></tr>
<tr><td>Acceptable use policy</td><td>As described in the License section above. Subsequent integrations of MAI Image 2.7 may be subject to different terms of service and policies.</td></tr>
</table>

## Model Overview

MAI Image 2.7 is a diffusion-based generative model designed for both text-to-image synthesis and controllable image-to-image editing. It operates by progressively transforming random noise into a coherent image that aligns with a given text prompt. This approach leverages a flow-matching loss to learn a continuous transformation between the noise distribution and the data distribution, ensuring stable and efficient training.

MAI Image 2.7 was rebuilt from the ground up for multimodal editing workflows, with stronger visual context understanding and coherence. It reasons across objects, scene structure, lighting, scale, and spatial positioning to produce consistent edits - even from ambiguous prompts. The model gracefully handles multiple constraints at once, including layout preservation, object changes, text updates, and contextual adaptation.

It supports reliable object removal, replacement, attribute changes, inpainting, and image enhancement without destabilizing composition or layout. The model also maintains strong visual consistency across iterative edits.

This combination of flow-matching objectives and diffusion inference enables the model to produce high-quality, diverse images that maintain strong alignment with the input text, making it suitable for creative generation, design tasks, production editing workflows, and multimodal applications.

## Alignment Approach

Our alignment objective for MAI Image 2.7 is to reduce the generation of harmful or inappropriate (e.g., violent, gory, sexual) images, even when requested by a user. We took a defense-in-depth approach, applying mitigations to the data during model development, and deploying the model with additional safety mitigations. The initial release of MAI Image 2.7 is through integrations with Microsoft products and services, such as Microsoft Foundry and MAI Labs.

## Usage

### Primary Use Cases

MAI Image 2.7 is a general-purpose text-to-image and image-to-image generative model, intended for creative generation, design tasks, and production editing workflows. The model is particularly capable in the following areas:

- Text-to-image generation: Generates high-quality images from natural language prompts, enabling users to translate textual descriptions into visually coherent outputs suitable for a wide range of creative and design use cases.

- Image editing: Supports precise, surgical edits to existing visual assets, including object removal, replacement, attribute changes, inpainting, text updates, and artifact cleanup (e.g., motion blur), while preserving composition and layout.

- Photorealistic & cinematic quality: Produces highly realistic imagery with strong lighting, reflections, natural environments, and fine visual detail.

- High-fidelity portraits: Generates expressive, natural-looking portraits with accurate facial structure, lighting, and texture.

- Product, branding & commercial design: Well suited for product imagery, marketing visuals, brand assets, and commercial creative workflows.

- Text rendering: Improved rendering of text within generated images, including labels, posters, packaging, and signage.

- Creative range: Generates visually diverse outputs across styles and compositions, reducing repetitive or templated results.

- Professional-grade outputs: Trained with carefully curated datasets and evaluated against real creative use cases to support production-quality design workflows.

## Distribution Channels

MAI Image 2.7 is initially available through integrations with Microsoft products and services:

- MAI Labs - Publicly available site for users to interact with MAI models.

- Microsoft Foundry - Public Preview

MAI Image 2.7 and 2.7-Flash are also available in 3P Distribution platforms: OpenRouter, Vercel, Genspark, Fal.

Any future release formats will be accompanied by an update to relevant documentation.

## Out-of-Scope Use Cases

MAI Image 2.7 should not be used to:

- Generate content intended to deceive, mislead, or impersonate real individuals

- Produce content that violates applicable laws or Microsoft’s terms of service

- Create harmful, abusive, or policy-violating content

## Responsible AI Considerations

Despite technical mitigations such as data filtering and content classifiers applied at the system level, image generation models are assumed to be able to produce harmful or unexpected content based on user requests. Common risk areas associated with image generation models include violent or gory content, sexual content or nudity, depictions of public figures, and replication of trademarked or other protected material.

MAI Image 2.7 includes layered safety guardrails, with prompt and output filtering to help detect and block harmful, abusive, or policy-violating content. These mitigations are designed to support safer use across consumer and developer workflows.

## Data Overview

### Training, Testing, and Validation Datasets

The training dataset consists of paired images and text descriptions, where each caption provides a detailed account of the visual content. The data spans a broad, general-purpose domain including everyday objects, natural scenes, people, and abstract concepts, making it suitable for open-domain text-to-image generation and image editing.

The dataset combines visual data (images) with natural language text, enabling multimodal learning. These characteristics — broad domain coverage and multimodal pairing — are directly aligned with the model’s purpose: to generate high-quality, semantically aligned images from text prompts and to perform controllable edits across a wide range of scenarios.

To read more about the data used to train MAI Image 2.7, please see the public data summary.

## Quality and Performance Evaluation

The model was evaluated by human raters alongside comparable models and across a range of capability areas. Specifically, raters were tasked with selecting a preferred model output, in different topic areas based on real user intents (for example, “product/branding,” “cartoon,” “photorealistic”) and by reference to the output’s alignment with the prompt intent as well as the output’s visual appeal. This resulted in an Elo score calculation.

## Safety Evaluation

Image generation models are known to produce potentially harmful or unexpected content based on user requests, with common risk areas including violent or gory content, sexual content or nudity. In addition to technical work on the model such as data filtering, we evaluated the model focusing on safeguards in place in the product deployments.

MAI Image 2.7 was evaluated across a range of adversarial safety scenarios, including higher-severity content. Results indicate safety performance broadly consistent with the prior model version.
