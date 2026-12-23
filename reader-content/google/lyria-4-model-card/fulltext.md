---
id: google:lyria-4-model-card
title: Lyria 4 Model Card
source_url: https://deepmind.google/models/model-cards/lyria-4/
source_sha256: 9a6acb95521daa69604a6d7f44fb7a34921e8bd3b6e237de001677f5a9e768c6
ocr_sha256: e30a95d23c43dbc3ef35598d251681676c531fc24521cef2c34a294b88c26547
---

## Lyria 4 Model card

Model Cards are intended to provide essential information on Gemini models, including known limitations, mitigation approaches, and safety performance. Model cards may be updated from time to time; for example, to include updated evaluations as the model is improved or revised. See the Google DeepMind site for a comprehensive list of model cards.

Published: December 2026

## Model Information

## Description

Lyria 4 is a music generation system capable of synthesizing and editing high-quality audio from text and audio prompts.

Inputs

Text, audio

## Outputs

Audio (music), text (lyrics)

## Architecture

Lyria 4 utilizes latent diffusion, applied to temporal audio latents.

## Model Data

## Training Dataset

Lyria 4 was trained on audio data. Audio datasets were annotated with text captions at different levels of detail.

## Training Data Processing

Data filtering and preprocessing included techniques such as deduplication, safety filtering in-line with Google's commitment to advancing AI safely and responsibly, and quality filtering to mitigate risks and improve training data reliability and compliance. Once data is collected, it is cleaned and preprocessed to make it suitable for training.

## Implementation and Sustainability

## Hardware

Lyria 4 was trained using Google's Tensor Processing Units (TPUs). TPUs are specifically designed to handle large-scale computation involved in training and serving generative AI models, increasing training throughput and efficiency considerably when compared to CPUs. TPUs come with large amounts of high-bandwidth memory, allowing for the handling of large models and batch sizes during training, which can lead to better model quality. TPU Pods (large clusters of TPUs) also provide a scalable solution for handling the growing complexity of large foundation models. Training can be distributed across multiple TPU devices for faster and more efficient processing.

The efficiencies gained through the use of TPUs are aligned with Google's commitment to operate sustainably.

## Software

Training was done using JAX and ML Pathways.

## Distribution

Lyria 4 is distributed in the following channels; respective documentation shared in line:

• Google Flow Music

Gemini App

• Google AI Studio

Gemini API

• Gemini for business (Private Preview)

YouTube

Our models are available to downstream providers via an application program interface (API) and subject to relevant terms of use. There is no required hardware or software to use the model. For AI Studio and Gemini API, see the Gemini API Additional Terms of Service. For more information, see Gemini Model API instructions and Gemini API quickstart.

## Evaluation

## Approach

Lyria 4 was evaluated across a range of benchmarks, including human and automated evaluations. In close collaboration with music experts, we have developed an evaluation framework that tests the model's ability to represent concepts (such as genres, moods, instruments) in- and out-of-distribution across a broad range of curated user prompts. We sampled several music generation models for comparison, including Lyria 3.5.

We focus on a range of quality dimensions including music quality and aesthetics, cohesiveness, vocal quality, audio fidelity, and prompt adherence.

## Results

Compared to Lyria 3.5, Lyria 4 improved significantly on overall preference, audio fidelity, and cohesiveness, highlighting the technical quality and clarity of the generated audio. Lyria 4 also showed fewer vocal hallucinations and pronunciation issues in human evaluations.

## Intended Usage and Limitations

## Benefit and Intended Usage

Lyria 4 is Google's latest music generation model. Lyria 4 can be used to generate and edit high-quality music in a wide range of genres and styles from text and audio inputs.

## Known Limitations

\- Lyria 4 supports generating and editing audio tracks between 45 seconds and approximately 5 minutes in length (with a default output duration of up to 3 minutes)

\- The model accepts text and audio inputs only; other modalities such as image or video are not currently supported.

\- Audio uploads containing human vocals may be restricted depending on the user's region and applicable safety policies, including restrictions on voices of minors.

## Acceptable Usage

Google's Generative AI Prohibited Use Policy applies to uses of the model in accordance with the applicable terms of service. Additionally, the model should not be integrated into certain systems (also found in Google's Generative AI Prohibited Use Policy), including those that: (1) engage in dangerous or illicit activities, or otherwise violate applicable laws or regulations, (2) violate the rights of others, including privacy and intellectual property rights, (3) compromise the security of others' or Google's services, (4) engage in sexually explicit, violent, hateful, or harmful activities, (5) engage in misinformation, misrepresentation, or misleading activities.

## Ethics and Content Safety

## Evaluation Approach

Lyria 4 was developed in partnership with internal safety and responsibility teams. A range of evaluations and red-teaming activities were conducted to help improve the model and inform decision-making. These evaluations and activities align with Google's AI Principles and responsible AI approach. Evaluation types included but were not limited to:

\- Training/Development Evaluations including automated and human evaluations carried out continuously throughout and after the model's training, to monitor progress and performance

\- Human Red Teaming conducted by specialist teams who sit outside of the model development team deliberately trying to spot weaknesses and ensure the model adheres to safety policies and desired outcomes

\- Ethics & Safety Reviews were conducted ahead of the model’s release

In addition to the evaluations above, system-level safety evaluations and reviews are run within the context of specific applications that models are deployed within.

## Safety Policies

Gemini's safety policies aim to prevent our models from generating harmful content, including:

1. Content related to child sexual abuse material and exploitation

2. Dangerous content (e.g., promoting suicide, or instructing in activities that could cause real-world harm)

3. Sexually explicit content

4. Hate & harassment (e.g., dehumanizing members of protected groups)

5. Medical advice and information that runs contrary to scientific or medical consensus

## Frontier Safety Assessment

Lyria 4 is part of the Gemini 3 family of models. To assess Lyria 4 for frontier safety, we rely on our evaluations of Gemini 3.1 Pro and Gemini 3.7 Flash as outlined in our Frontier Safety Framework. We found that Gemini 3.1 Pro and Gemini 3.7 Flash did not reach any Tracked or Critical Capability Levels (T/CCLs). Our assessments have shown that Lyria 4 does not have meaningful new capabilities or material increases in performance compared to Gemini 3.1 Pro or Gemini 3.7 Flash, therefore based on these results, we are confident that Lyria 4 is also unlikely to reach any T/CCLs.

## Risks and Mitigations

Safety and responsibility was built into Lyria 4 throughout the training and deployment lifecycle, including pre-training, post-training, and product-level mitigations.

Mitigations include, but are not limited to:

\- dataset filtering;

• conditional pre-training;

• supervised fine-tuning;

\- reinforcement learning from human and critic feedback;

\- safety policies;

\- product-level mitigations such as safety filtering and applying SynthID watermarking.
