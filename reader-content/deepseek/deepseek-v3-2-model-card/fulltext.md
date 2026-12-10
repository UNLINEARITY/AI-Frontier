---
id: deepseek:deepseek-v3-2-model-card
title: DeepSeek V3.2 Technical Documentation (Model Card)
source_url: https://www.deepseek.com/en/transparency/
source_sha256: f0dcd7a37bda95b167dc5264d9171c3a334544aa39660c7d5e4524738c0098e9
ocr_sha256: 1012621c00a148e04dc5b6a147285b85c4d58c2ca444c194a46833f401369cf6
---

# DeepSeek V3.2 Technical Documentation

Publication date: April 17, 2026

Updated date: January 6, 2026

## General Information

<table><tr><td>Legal name for the model provider</td><td>DeepSeek AI</td></tr><tr><td>Model name</td><td>DeepSeek V3.2</td></tr><tr><td>Release date</td><td>December 1, 2025</td></tr><tr><td>Model dependencies</td><td>N/A</td></tr></table>

## Model properties

<table><tr><td>Model architecture</td><td>DeepSeek-V3.2 uses exactly the same architecture as DeepSeek-V3.2-Exp. Compared with DeepSeek-V3.1-Terminus, the last version of DeepSeek-V3.1, the only architectural modification of DeepSeek-V3.2 is the introduction of DeepSeek Sparse Attention (DSA) through continued training.</td></tr><tr><td>Modalities</td><td>Both input and output are in Text format</td></tr><tr><td>Context length</td><td>128K</td></tr><tr><td>Total model size</td><td>671B parameters, of which 37B are activated for each token</td></tr></table>

## Methods of distribution and licenses

<table><tr><td>Distribution channels</td><td>DeepSeek V3.2 is distributed primarily through two channels to accommodate different deployment needs: Open-source Repositories and application program interface(API).*The distribution method of API deployment may vary due to technical, commercial, or other factors, and is subject to actual availability.</td></tr><tr><td>License</td><td>MIT License: The assets distributed via open-source repositories (including model weights and code) are licensed under the MIT License as a free and open-source license.</td></tr></table>

## Use

<table><tr><td></td><td>API deployment</td><td>Open-source deployment</td></tr><tr><td>Acceptable Use Policy</td><td>Access to the model via the API is governed by the DeepSeek Open Platform Terms of Service.</td><td>This repository and the model weights are licensed under the MIT License.</td></tr><tr><td>Intended uses</td><td colspan="2">DeepSeek-V3.2, as a general-purpose AI model, aims to balance reasoning capabilities with output length, making it suitable for everyday use, such as question-answering scenarios and general agent tasks.</td></tr><tr><td>Technical means for model integration</td><td>The technical means required for the model to be integrated into AI Systems or with models are described in the DeepSeek API Docs.</td><td>Open-source deployment: The technical means required for the model to be integrated into AI Systems or with models are described in the model card available on the relevant open-source repository such as Hugging Face.</td></tr><tr><td>Required hardware</td><td>N/A</td><td>See the model card available on Hugging Face.</td></tr><tr><td>Required software</td><td>N/A</td><td>See the model card available on Hugging Face.</td></tr></table>

## Model data

The capabilities of DeepSeek models are built on high-quality, large-scale, and diverse data sources. We place great emphasis on and strictly comply with laws and regulations related to intellectual property, trade secrets, and personal privacy, ensuring that all data acquisition and usage occur within a legal and compliant framework.

## 1 Pre-training Phase

During the pre-training phase, corpus data is required for training. This phase primarily uses the following two categories of data:

\- Public Data: We use publicly available information on the internet to build the model's broad understanding of world knowledge. We employ technical methods to acquire and filter these freely accessible data to enrich the model's knowledge base.

\- Licensed Data: We collaborate with third-party data providers to obtain proprietary datasets through legally signed agreements. We ensure all collaborations are based on lawful authorization.

The pre-training phase does not require personal information for training. Therefore, we do not intentionally collect personal information to associate with any specific account or individual, nor do we proactively use it to train our models. We exclude sensitive information, credit card numbers, or unique identification information from our training data sources to minimize the risk of collecting any personal information. However, due to the vast scale of pre-training data, some publicly available online content or licensed data from other providers may incidentally contain personal information. We employ technical measures to screen and remove such information from the training data as much as possible and conduct tests before using the data for training.

## 2 Optimization Training Phase

During the optimization training phase, we typically need to construct or annotate a set of question-answer pair data manually or automatically to train the model. These question-answer pairs are produced by our research team, with a small portion potentially based on user input. If user input is used to construct training data, we apply secure encryption, strict de-identification, and anonymization to make it cannot be linked to any specific individual.
