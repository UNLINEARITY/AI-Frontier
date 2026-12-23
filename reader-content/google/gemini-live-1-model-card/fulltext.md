---
id: google:gemini-live-1-model-card
title: Gemini Live 1 Model Card
source_url: https://deepmind.google/models/model-cards/gemini-live-1/
source_sha256: b3572d6fe4bbb0207913cb7312cbe8264d8f1fdb945dc93541616bba7a509da7
ocr_sha256: 826d4c8d49e474bd7b00e467c54587ec79784b09e32bd05ae60fc7eb7d76cf35
---

## Gemini Live 1 Model card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: December 2026

## Model Information

## Description

Gemini Live 1 advances real-time speech and interactive audio capabilities to the Gemini model family. It is built for scale and cost efficiency, combining conversational intelligence with fluid dialogue and visual grounding.

This model card describes the native capabilities (e.g., audio) as additional outputs of Gemini.

## Model dependencies

Gemini Live 1 is primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen.

## Inputs

Audio, images, video, and text with a token context window of up to 128K.

## Outputs

Audio and text, with 64K token output.

## Architecture

Gemini Live 1 is primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen. For more information about the model architecture, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Model Data

## Training Dataset

Gemini Live 1 is primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen. For more information about the training dataset, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Training Data Processing

For more information about the training data processing for Gemini Live 1 models, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Implementation and Sustainability

## Hardware

Gemini Live 1 is primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen. For more information about the hardware for Gemini 3 Pro and our continued commitment to operate sustainably, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Software

Gemini Live 1 is primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen. For more information about the software for Gemini 3 Pro, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Distribution

Gemini Live 1 is distributed in the following channels; respective documentation is shared in line:

Gemini API

Gemini App

\- Google AI Studio

This model is available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Gemini for business, see Google Cloud Platform Terms of Service. For more information, see Gemini Model API instructions and Gemini API quickstart.

## Evaluation

## Approach

Gemini Live 1 was evaluated across a range of benchmarks. For more details, see:

• Evals & Methodology for Gemini Live 1

## Intended Usage and Limitations

## Benefit and Intended Usage

Gemini Live 1 processes continuous streams of audio, video, and text to deliver spoken responses in real-time to create natural conversational experiences well-suited for users, developers, and enterprises.

## Known Limitations

Gemini Live 1 may exhibit some of the general limitations of foundation models, such as hallucinations. In addition to this, we are continually working to improve jailbreak resistance and have recently strengthened the mitigations across Frontier Safety. There may also be occasional slowness or timeout issues. At times, Gemini Live 1 with extended capabilities may use more tokens to maximize performance.

The knowledge cutoff date is January 2025.

For more information about the known limitations for Gemini Live 1, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Acceptable Usage

For more information about the acceptable usage for Gemini Live 1, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Ethics and Content Safety

## Evaluation Approach

Gemini Live 1 was developed in partnership with internal safety and responsibility teams. A range of evaluations and red teaming activities were conducted to help improve the model and inform decision-making. These evaluations and activities align with Google's AI Principles and responsible AI approach, as well as Google's Generative AI policies (e.g., Generative AI Prohibited Use Policy and the Gemini API Additional Terms of Service).

Evaluation types included, but were not limited to:

\- Training/Development Evaluations including automated and human evaluations carried out continuously throughout and after the model's training, to monitor its progress and performance.

\- Human Evaluations conducted by specialist teams across the policies and desiderata to ensure the model adheres to safety policies and desired outcomes.

\- Child Safety Evaluations were conducted using techniques developed by expert teams to protect children online and to meet Google's commitments to child safety across our models and Google products.

Additional information: For more information about the evaluation approach for Gemini Live 1, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Safety Policies

For more information about the safety policies for Gemini Live 1, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Frontier Safety Assessment

To assess Gemini Live 1 for frontier safety, we rely on our evaluations of Gemini 3.7 Flash and Gemini 4 Hydrogen due to the extended capabilities, as outlined in our latest Frontier

Safety Framework. We found that Gemini 3.7 Flash and Gemini 4 Hydrogen did not reach any Tracked or Critical Capability Levels (T/CCLs). Our assessments have shown that Gemini Live 1 does not have meaningful new capabilities or material increases in performance compared to Gemini 3.7 Flash or Gemini 4 Hydrogen; therefore, based on Gemini 3.7 Flash and Gemini 4 Hydrogen results, we are confident that Gemini Live 1 is not likely to reach any T/CCLs.

For more information about our frontier safety assessment, see the Gemini 3.7 Flash model card and the Gemini 4 Hydrogen model card.

## Risks and Mitigations

For more information about the risks and mitigations for Gemini Live 1, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.
