---
id: deepseek:deepseek-v4-model-card
title: DeepSeek V4 Technical Documentation (Model Card)
source_url: https://www.deepseek.com/en/transparency/
source_sha256: c225d71e3d3d21f263f6f4c2fda2f05757c61eb575a9d263cb9fee291576d5b0
ocr_sha256: ec4017b08f5e36bb56083c322e445f9480926bd297db0104948661971a0cfdad
---

# DeepSeek V4 Technical Documentation

Publication date: April 27, 2026

Updated date: April 24, 2026

## General Information

<table><tr><td>Model Provider</td><td>DeepSeek AI</td></tr><tr><td>Model name</td><td>DeepSeek V4, including: DeepSeek-V4-Pro DeepSeek-V4-Flash</td></tr><tr><td>Release date</td><td>April 24, 2026</td></tr><tr><td>Model dependencies</td><td>N/A</td></tr></table>

## Model properties

<table><tr><td>Model architecture</td><td>DeepSeek V4 is a Mixture-of-Experts (MoE) language model series that retains the DeepSeekMoE framework and Multi-Token Prediction (MTP) strategy from DeepSeek-V3, while introducing several key architectural innovations:(1) Hybrid Attention Architecture: combines Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA) to dramatically improve long-context efficiency. CSA compresses KV caches along the sequence dimension and applies DeepSeek Sparse Attention (DSA); HCA applies heavier compressionwith dense attention.(2) Manifold-Constrained Hyper-Connections (mHC): constrains residual mapping onto the manifold of doubly stochastic matrices (Birkhoff polytope), enhancing signal propagation stability while preserving model expressivity.(3) Muon Optimizer: employs the Muon optimizer for faster convergence and improved training stability.</td></tr><tr><td>Modalities</td><td>Text, three reasoning modes available: Non-think: Fast, intuitive responses Think High: Deliberate logical analysis Think Max: Extended reasoning at maximum capacity</td></tr><tr><td>Context length</td><td>1M</td></tr><tr><td>Total model size</td><td>Pro: 1.6T parameters, of which 49B are activated for each token Flash: 285B parameters, of which 13B are activated for each token</td></tr></table>

## Methods of distribution and licenses

<table><tr><td>Distribution channels</td><td>DeepSeek V4 is distributed primarily through two channels to accommodate different deployment needs: Open-source Repositories and application program interface(API).</td></tr><tr><td>License</td><td>MIT License: The assets distributed via open-source repositories (including model weights and code) are licensed under the MIT License as a free and open-source license.</td></tr></table>

## Use

<table><tr><td></td><td>API deployment</td><td>Open-source deployment</td></tr><tr><td>Acceptable Use Policy</td><td>Access to the model via the API is governed by the DeepSeek Open Platform Terms of Service.</td><td>This repository and the model weights are licensed under the MIT License.</td></tr><tr><td>Intended uses</td><td colspan="2">DeepSeek-V4, as a general-purpose AI model, aims to balance reasoning capabilities with output length, making it suitable for everyday use, such as question-answering scenarios and general agent tasks.</td></tr><tr><td>Technical means for model integration</td><td>The technical means required for the model to be integrated into AI Systems or with models are described in the DeepSeek API Docs.</td><td>Open-source deployment: The technical means required for the model to be integrated into AI Systems or with models are described in the model card available on the relevant open-source repository such as Hugging Face.</td></tr><tr><td>Required hardware</td><td>N/A</td><td>See the model card available on Hugging Face.</td></tr><tr><td>Required software</td><td>N/A</td><td>See the model card available on Hugging Face.</td></tr></table>

## Model data

The capabilities of DeepSeek models are built on high-quality, large-scale, and diverse data sources. We place great emphasis on and strictly comply with laws and regulations related to intellectual property, trade secrets, and personal privacy, ensuring that all data acquisition and usage occur within a legal and compliant framework.

## 1 Pre-training Phase

During the pre-training phase, corpus data is required for training. This phase primarily uses the following two categories of data:

\- Public Data: We use publicly available information on the internet to build the model's broad understanding of world knowledge. We employ technical methods to acquire and filter these freely accessible data to enrich the model's knowledge base.

\- Licensed Data: We collaborate with third-party data providers to obtain proprietary datasets through legally signed agreements. We ensure all collaborations are based on lawful authorization.

The pre-training phase does not require personal information for training. Therefore, we do not intentionally collect personal information to associate with any specific account or individual, nor do we proactively use it to train our models. We exclude sensitive information, credit card numbers, or unique identification information from our training data sources to minimize the risk of collecting any personal information. However, due to the vast scale of pre-training data, some publicly available online content or licensed data from other providers may incidentally contain personal information. We employ technical measures to screen and remove such information from the training data as much as possible and conduct tests before using the data for training.

## 2 Optimization Training Phase

During the optimization training phase, we typically need to construct or annotate a set of question-answer pair data manually or automatically to train the model. These question-answer pairs are produced by our research team, with a small portion potentially based on user input. If user input is used to construct training data, we apply secure encryption, strict de-identification, and anonymization to make it cannot be linked to any specific individual.
