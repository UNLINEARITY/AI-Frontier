---
id: google:gemini-4-audio-model-card
title: Gemini 4 Audio (Live, Live Translate) Model Card
source_url: https://deepmind.google/models/model-cards/gemini-4-audio/
source_sha256: 62974d609d4499101453ebda3759e4063db753b842b57dea209587ffd86743f5
ocr_sha256: 5de21098acdebd24e26ba4b9a102e654503a7d6f663375f5d7920a266ae3fa55
---

# Gemini 4 Audio (Live, Live Translate) Model Card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: December 2026

## Model Information

### Description

Gemini 4 Audio (Live, Live Translate) advances real-time speech and interactive audio capabilities to the Gemini model family.

- Gemini 4 Live: Built for scale and cost efficiency, combining conversational intelligence with fluid dialogue and visual grounding.

- Gemini 4 Live Translate: Real-time speech-to-speech translation in over 70 languages.

This model card describes the native capabilities (e.g., audio) as additional outputs of Gemini. Information specific to these modalities is specified in-line and referred to as Gemini 4 Live and Gemini 4 Live Translate (collectively as Gemini 4 Audio).

### Model dependencies

Gemini 4 Audio is primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen.

### Inputs

- Gemini 4 Live: Audio, images, video, and text with a token context window of up to 128K.

- Gemini 4 Live Translate: Audio with a token context window of up to 128K.

### Outputs

- Gemini 4 Live: Audio and text, with 64K token output.

- Gemini 4 Live Translate: Audio and text, with 64K token output.

### Architecture

Gemini 4 Audio models are primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen. For more information about the model architecture, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Model Data

### Training Dataset

Gemini 4 Audio models are primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen. For more information about the training dataset, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

### Training Data Processing

For more information about the training data processing for Gemini 4 Audio models, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Implementation and Sustainability

### Hardware

Gemini 4 Audio models are primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen. For more information about the hardware for Gemini 3 Pro and our continued commitment to operate sustainably, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

### Software

Gemini 4 Audio models are primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen. For more information about the software for Gemini 3 Pro, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

### Distribution

Gemini 4 Audio is distributed in the following channels; respective documentation shared in line:

**Gemini 4 Live**

- Google Antigravity

- Gemini API

- Gemini App

- Google AI Studio

- Google Search Live

**Gemini 4 Live Translate**

- Google AI Studio

- Gemini API

- Gemini for business

- Google Translate

- Google Meet

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Gemini for business, see Google Cloud Platform Terms of Service. For more information, see Gemini Model API instructions and Gemini API quickstart.

## Evaluation

### Approach

Gemini 4 Audio models were evaluated across a range of benchmarks. For more details, see:

- Evals & Methodology for Gemini 4 Live

- Evals & Methodology for Gemini 4 Live Translate

## Intended Usage and Limitations

### Benefit and Intended Usage

Gemini 4 Audio models process continuous streams of audio, video, and text to deliver spoken responses in real-time to create natural conversational experiences well-suited for users, developers, and enterprises.

### Known Limitations

Gemini 4 Audio may exhibit some of the general limitations of foundation models, such as hallucinations. In addition to this, we are continually working to improve jailbreak resistance and have recently strengthened the mitigations across Frontier Safety. There may also be occasional slowness or timeout issues. At times, Gemini 4 Audio with extended capabilities may use more tokens to maximize performance.

The knowledge cutoff date is January 2025.

For more information about the known limitations for Gemini 4 Audio, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

### Acceptable Usage

For more information about the acceptable usage for Gemini 4 Audio, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Ethics and Content Safety

### Evaluation Approach

Gemini 4 Audio was developed in partnership with internal safety and responsibility teams. A range of evaluations and red teaming activities were conducted to help improve the model and inform decision-making. These evaluations and activities align with Google's AI Principles and responsible AI approach, as well as Google's Generative AI policies (e.g., Generative AI Prohibited Use Policy and the Gemini API Additional Terms of Service).

Evaluation types included, but were not limited to:

- **Training/Development Evaluations** including automated and human evaluations carried out continuously throughout and after the model’s training, to monitor its progress and performance;

- **Human Evaluations** conducted by specialist teams across the policies and desiderata to ensure the model adheres to safety policies and desired outcomes.

- **Child Safety Evaluations** were conducted using techniques developed by expert teams to protect children online and to meet Google’s commitments to child safety across our models and Google products.

Additional information: For more information about the evaluation approach for Gemini 4 Audio, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

### Safety Policies

For more information about the safety policies for Gemini 4 Audio, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

### Frontier Safety Assessment

To assess Gemini 4 Audio for frontier safety, we rely on our evaluations of Gemini 3.7 Flash and Gemini 4 Hydrogen due to the extended capabilities, as outlined in our latest Frontier Safety Framework. We found that Gemini 3.7 Flash and Gemini 4 Hydrogen did not reach any Tracked or Critical Capability Levels (T/CCLs). Our assessments have shown that Gemini 4 Audio models do not have meaningful new capabilities or material increases in performance compared to Gemini 3.7 Flash or Gemini 4 Hydrogen; therefore, based on Gemini 3.7 Flash and Gemini 4 Hydrogen results, we are confident that Gemini 4 Audio is not likely to reach any T/CCLs.

For more information about our frontier safety assessment, see the Gemini 3.7 Flash model card and the Gemini 4 Hydrogen model card.

### Risks and Mitigations

For more information about the risks and mitigations for Gemini 4 Audio, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.
