---
id: google:gemini-transcribe-1-model-card
title: Gemini Transcribe 1 & Gemini Transcribe Live 1 Model Card
source_url: https://deepmind.google/models/model-cards/gemini-transcribe-1/
source_sha256: 182ae7885177fe1b28048d16bc39d4ff77f9d1e866d3504fcb8e361460b2a8f3
ocr_sha256: daf918de5202eddb01772e8a977033ddffaaef7b1a15e856f4be6999a5cafcfb
---

## Gemini Transcribe 1 & Gemini Transcribe Live 1 Model card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: December 2026

## Model Information

## Description

Gemini Transcribe 1 and Gemini Transcribe Live 1 (referred to collectively as Gemini Transcribe models) bring speech-to-text automatic speech recognition (ASR) and audio transcription capabilities to the Gemini model family.

\- Gemini Transcribe 1: Built for batch transcription on audio up to 8 hours long, offering word-level timestamps and recognition of up to 8 speakers on recordings under 15 minutes.

\- Gemini Transcribe Live 1: Built for real-time streaming for cascaded voice agents and live phone calls (8kHz telephony), and stronger recognition for short, noisy spoken replies and alphanumerics.

This model card describes the native audio-to-text capabilities of Gemini Transcribe 1 and Gemini Transcribe Live 1.

## Model dependencies

Gemini Transcribe 1 and Gemini Transcribe Live 1 are audio-to-text models adapted from Gemini 3 Pro.

## Inputs

\- Gemini Transcribe 1: Audio and text with a token context window of up to 1M.

\- Gemini Transcribe Live 1: Audio and text with a token context window of up to 32K.

## Outputs

\- Gemini Transcribe 1: Text transcripts with a max output of 256K, timestamps, and diarization metadata.

\- Gemini Transcribe Live 1: Text transcripts with a max output of 8K.

## Architecture

Gemini Transcribe 1 and Gemini Transcribe Live 1 are audio-to-text models adapted from Gemini 3 Pro. For more information about the model architecture, see the Gemini 3 Pro model card.

## Model Data

## Training Dataset

Gemini Transcribe models are fine-tuned audio-to-text models adapted from Gemini 3 Pro. For more information about the training dataset, see the Gemini 3 Pro model card.

## Training Data Processing

For more information about the training data processing for Gemini Transcribe models, see the Gemini 3 Pro model card.

## Implementation and Sustainability

## Hardware

Gemini Transcribe models are audio-to-text models adapted from Gemini 3 Pro. For more information about the hardware for Gemini Transcribe models and our continued commitment to operate sustainably, see the Gemini 3 Pro model card.

## Software

Gemini Transcribe models are audio-to-text models adapted from Gemini 3 Pro. For more information about the software for Gemini Transcribe models, see the Gemini 3 Pro model card.

## Distribution

Gemini Transcribe models are distributed in the following channels; respective documentation shared in line:

## Gemini Transcribe 1

\- Google AI Studio

Gemini API

• Gemini for business

\- YouTube

## Gemini Transcribe Live 1

• Google AI Studio

Gemini API

• Gemini for business

\- Gemini app

\- Google Antigravity

\- Google Chrome

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service; for Gemini for business, see Google Cloud Platform Terms of Service. For more information, see Gemini Model API instructions, Gemini API quickstart, and Google Cloud documentation.

## Evaluation

## Approach

Gemini Transcribe models were evaluated across a range of benchmarks. For more details, see:

• Evals & Methodology for Gemini Transcribe 1

## Intended Usage and Limitations

## Benefit and Intended Usage

Gemini Transcribe models are well-suited for users, developers, and enterprises. Some use cases include: real-time context-aware transcription, agentic voice features, and low-latency conversational agents. These models process continuous streams or batch files of audio to deliver high-accuracy text transcripts and timing metadata in real-time or batch workflows.

## Known Limitations

Gemini Transcribe models may exhibit some of the general limitations of foundation models, including potential inaccuracies or hallucinations, as well as occasional latency or timeout issues. While these models support 93 languages for Gemini Transcribe 1 and 88 languages for Gemini Transcribe Live 1, transcription accuracy may vary across low-resource dialects or noisy acoustic environments. Additionally, speaker diarization is supported only for batch transcription on audio under 15 minutes (longer recordings may experience truncation, speaker over-splitting, or timestamp drift), and real-time streaming sessions are subject to connection duration limits. We are continually working to improve jailbreak resistance and have recently strengthened mitigations across speech-to-text tasks.

The knowledge cutoff date is January 2025.

For more information about the known limitations for Gemini Transcribe models, see the Gemini 3 Pro model card.

## Acceptable Usage

For more information about the acceptable usage for Gemini Transcribe models, see the Gemini 3 Pro model card.

## Ethics and Content Safety

## Evaluation Approach

Gemini Transcribe models were developed in partnership with internal safety and responsibility teams. A range of evaluations were conducted to help improve the model and inform decision-making. These evaluations align with Google's AI Principles and responsible AI approach, as well as Google's Generative AI policies (e.g., Generative AI Prohibited Use Policy and the Gemini API Additional Terms of Service).

Evaluation types included, but were not limited to:

\- Training/Development Evaluations including automated and human evaluations carried out continuously throughout and after the model's training, to monitor its progress and performance;

\- Human Evaluations conducted by specialist teams across the policies and desiderata to ensure the model adheres to safety policies and desired outcomes.

\- Child Safety Evaluations were conducted using techniques developed by expert teams to protect children online and to meet Google's commitments to child safety across our models and Google products.

Additional information: For more information about the evaluation approach for Gemini Transcribe models, see the Gemini 3 Pro model card.

## Safety Policies

For more information about the safety policies for Gemini Transcribe models, see the Gemini 3 Pro model card.

## Frontier Safety Assessment

Gemini Transcribe 1 and Gemini Transcribe Live 1 are part of the Gemini 3 series of models. To assess Gemini Transcribe models for frontier safety, we rely on our evaluations of Gemini 3.1 Pro and Gemini 3.7 Flash as outlined in our latest Frontier Safety Framework. We found that Gemini 3.1 Pro and Gemini 3.7 Flash did not reach any Tracked or Critical Capability Levels (T/CCLs). Our assessments have shown that Gemini Transcribe models do not have meaningful new capabilities or material increases in performance compared to Gemini 3.1 Pro or Gemini 3.7 Flash; therefore, based on Gemini 3.1 Pro and Gemini 3.7 Flash results, we are confident that Gemini Transcribe models are not likely to reach any T/CCLs.

For more information about our frontier safety assessment, see the Gemini 3.1 Pro model card and the Gemini 3.7 Flash model card.

## Risks and Mitigations

For more information about the risks and mitigations for Gemini Transcribe models, see the Gemini 3 Pro model card.
