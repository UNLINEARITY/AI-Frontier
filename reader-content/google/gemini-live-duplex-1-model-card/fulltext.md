---
id: google:gemini-live-duplex-1-model-card
title: Gemini Live Duplex 1 Model Card
source_url: https://deepmind.google/models/model-cards/gemini-live-duplex-1/
source_sha256: 5f77f60cdd0a969df4c20e822e14d1f53eda280765241913680bc7e143076561
ocr_sha256: e032f66ecd52a60270c3069bfa197a6a4e06ab2674d7d6b2eff8765ddc06d506
---

## Gemini Live Duplex 1 Model card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: December 2026

## Model Information

## Description

Gemini Live Duplex 1 brings real-time full-duplex audio and video conversational capabilities to the Gemini model family. Rather than processing input in turns, it simultaneously processes continuous streams of incoming audio and video while speaking, generating low-latency spoken responses with natural overlap, active listening cues, seamless barge-ins, and real-time visual understanding.

This model card describes the native real-time audio and video capabilities of Gemini Live Duplex 1.

## Model dependencies

Gemini Live Duplex 1 is primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen.

## Inputs

Continuous streaming audio and video with a token context window of up to 64K.

## Outputs

Continuous streaming audio and text, with 64K token output.

## Architecture

Gemini Live Duplex 1 is primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen. For more information about the model architecture, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Model Data

## Training Dataset

Gemini Live Duplex 1 is primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen. For more information about the training dataset, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Training Data Processing

For more information about the training data processing for Gemini Live Duplex 1, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Implementation and Sustainability

## Hardware

Gemini Live Duplex 1 is primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen. For more information about the hardware and our continued commitment to operate sustainably, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Software

Gemini Live Duplex 1 is primarily based on Gemini 3 Pro, with extended capabilities from Gemini 4 Hydrogen. For more information about the software, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Distribution

Gemini Live Duplex 1 is distributed in the following channels; respective documentation shared in line:

\- Google AI Studio

Gemini API

This model is available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service. For more information, see Gemini Model API instructions and Gemini API quickstart.

## Evaluation

## Approach

Gemini Live Duplex 1 was evaluated across a range of benchmarks. For more details, see:

• Evals & Methodology for Gemini Live Duplex 1

## Intended Usage and Limitations

## Benefit and Intended Usage

Gemini Live Duplex 1 processes continuous streams of audio and video to deliver spoken responses in real-time to create natural conversational experiences.

## Known Limitations

Gemini Live Duplex 1 may exhibit some of the general limitations of foundation models, such as hallucinations. In addition to this, we are continually working to improve jailbreak resistance and have recently strengthened the mitigations across Frontier Safety. There may also be occasional slowness or timeout issues. At times, Gemini Live Duplex 1 with extended capabilities may use more tokens to maximize performance.

Gemini Live Duplex 1 is primarily optimized for English. Performance, consistency and voice quality in other languages may vary.

The knowledge cutoff date is January 2025.

For more information about the known limitations for Gemini Live Duplex 1, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Acceptable Usage

For more information about the acceptable usage for Gemini Live Duplex 1, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Ethics and Content Safety

## Evaluation Approach

Gemini Live Duplex 1 was developed in partnership with internal safety and responsibility teams. A range of evaluations and red teaming activities were conducted to help improve the model and inform decision-making. These evaluations and activities align with Google's AI Principles and responsible AI approach, as well as Google's Generative AI policies (e.g., Generative AI Prohibited Use Policy and the Gemini API Additional Terms of Service).

Evaluation types included, but were not limited to:

\- Training/Development Evaluations including automated and human evaluations carried out continuously throughout and after the model's training, to monitor its progress and performance.

\- Human Evaluations conducted by specialist teams across the policies and desiderata to ensure the model adheres to safety policies and desired outcomes.

\- Child Safety Evaluations were conducted using techniques developed by expert teams to protect children online and to meet Google's commitments to child safety across our models and Google products.

For more information about the evaluation approach for Gemini Live Duplex 1, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Safety Policies

For more information about the safety policies for Gemini Live Duplex 1, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.

## Frontier Safety Assessment

To assess Gemini Live Duplex 1 for frontier safety, we rely on our evaluations of Gemini 3.7 Flash and Gemini 4 Hydrogen due to the extended capabilities, as outlined in our latest Frontier Safety Framework. We found that Gemini 3.7 Flash and Gemini 4 Hydrogen did not reach any Tracked or Critical Capability Levels (T/CCLs). Our assessments have shown that Gemini Live Duplex 1 does not have meaningful new capabilities or material increases in performance compared to Gemini 3.7 Flash or Gemini 4 Hydrogen; therefore, based on Gemini 3.7 Flash and Gemini 4 Hydrogen results, we are confident that Gemini Live Duplex 1 is not likely to reach any T/CCLs.

For more information about our frontier safety assessment, see the Gemini 3.7 Flash model card and the Gemini 4 Hydrogen model card.

## Risks and Mitigations

For more information about the risks and mitigations for Gemini Live Duplex 1, see the Gemini 3 Pro model card and the Gemini 4 Hydrogen model card.
