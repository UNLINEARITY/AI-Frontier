---
id: microsoft:phi-4-mini-multimodal
title: Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs
source_url: https://arxiv.org/abs/2503.01743
source_sha256: 51edb849958011b97b5aad904deebd9a4ea31d3c5839741d5e52810eaa9b3bcc
ocr_sha256: a33dbb830fc0892bd9da618ec2eff8c3119c3253fa545c65e47cd90d60d3889c
---

# Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs

Microsoft\*

\*hanyh@microsoft.com, youki@microsoft.com

## Abstract

We introduce Phi-4-Mini and Phi-4-Multimodal, compact yet highly capable language and multimodal models. Phi-4-Mini is a 3.8-billion-parameter language model trained on high-quality web and synthetic data, significantly outperforming recent open-source models of similar size and matching the performance of models twice its size on math and coding tasks requiring complex reasoning. This achievement is driven by a carefully curated synthetic data recipe emphasizing high-quality math and coding datasets. Compared to its predecessor, Phi-3.5-Mini, Phi-4-Mini features an expanded vocabulary size of 200K tokens to better support multilingual applications, as well as group query attention for more efficient long-sequence generation. Phi-4-Multimodal is a multimodal model that integrates text, vision, and speech/audio input modalities into a single model. Its novel modality extension approach leverages LoRA adapters and modality-specific routers to allow multiple inference modes combining various modalities without interference. For example, it now ranks first in the OpenASR leaderboard to date, although the LoRA component of the speech/audio modality has just 460 million parameters. Phi-4-Multimodal supports scenarios involving (vision + language), (vision + speech), and (speech/audio) inputs, outperforming larger vision-language and speech-language models on a wide range of tasks. Additionally, we experiment to further train Phi-4-Mini to enhance its reasoning capabilities. $^{1}$. Despite its compact 3.8-billion-parameter size, this experimental version achieves reasoning performance on par with or surpassing significantly larger models, including DeepSeek-R1-Distill-Qwen-7B and DeepSeek-R1-Distill-Llama-8B.

1 Please note that reasoning-enhanced Phi-4-Mini is a separate model and currently in a preview stage and will not be released concurrently with Phi-4-Mini and Phi-4-Multimodal.

## 1 Introduction

The Phi family of models $[AJA^{+}24, AAB^{+}24]$ have shown that carefully curated and synthesized data enables Small Language Models (SLMs) to achieve highly competitive performance despite having a significantly smaller number of parameters. These models demonstrate comparable results to much larger models. Building on the success of the Phi family of language models, we extend their capabilities to handle additional modalities — such as vision and audio, achieving significant progress akin to private models like GPT $[HLG^{+}24]$, Claude $[Ant24]$, and Gemini $[TGL^{+}24]$.

In this report, we introduce Phi-4-Multimodal, a unified multimodal SLM that supports multiple inference modes combining various modalities (e.g., text-only, text + image, speech/audio, speech + image) within a single model checkpoint. Phi-4-Multimodal employs a novel “mixture of LoRAs” technique, enabling multimodal capabilities by integrating modality-specific LoRAs while keeping the base language model entirely frozen. Our findings show this technique outperforms existing approaches (e.g., cross-attention designs $[ADL^{+}22, AI23]$ ) and achieves comparable performance to fully fine-tuned models on multimodal benchmarks. Additionally, the design of Phi-4-Multimodal is highly extensible, allowing seamless integration of new LoRAs to support additional modalities without impacting existing ones.

Our training process comprises multiple stages, including language training (encompassing both pre-training and post-training) and then expansion of the language backbone to vision and speech/audio modalities. For the language model, we train Phi-4-Mini using high-quality, reasoning-rich text data. Notably, we include curated, high-quality code datasets to enhance performance on coding tasks. Once the language model training is complete, we freeze the language model and implement our “Mixture of LoRAs” technique to proceed with the multimodal training stage. Specifically, we train two additional LoRA modules alongside modality-specific encoders and projectors to enable vision-related tasks (e.g., vision-language and vision-speech) and speech/audio-related tasks (e.g., speech-language). Both of them contain pretraining and post-training stages for modality alignment and instruction finetuning, respectively.

We also explore the reasoning potential of Phi-4-Mini to create a compact yet powerful model that rivals substantially larger state-of-the-art reasoning systems, such as DeepSeek-R1-Distill-Qwen-7B and DeepSeek-R1-Distill-Llama-8B $[GYZ^{+}25]$.

The key contributions of this model are listed below.

1. Unified Multi-Modality Support: In contrast to existing methods [Tea25b, CWW $^{+}$ 24] that employ separate models for different modalities, Phi-4-Multimodal is designed as a unified model capable of efficiently handling multiple modality scenarios. By leveraging the Mixture of LoRAs [HSW $^{+}$ 22], Phi-4-Multimodal extends multimodal capabilities while minimizing interference between modalities. This approach enables seamless integration and ensures consistent performance across tasks involving text, images, and speech/audio.

2. Remarkable Language Performance for the size: The language models achieve state-of-the-art performance in natural language understanding and generation for its size category. It demonstrates exceptional reasoning and mathematical capabilities, making it well-suited for complex problem-solving and knowledge-based tasks.

3. Outstanding Code Understanding and Generation for the size: The language models achieve state-of-the-art performance on code-related tasks within its size category. The model excels at tasks such as code synthesis, debugging, and documentation generation, empowering developers and aiding in software engineering workflows.

4. Superior Multi-Modal Capabilities for the size: The model delivers state-of-the-art performance across multi-modal tasks for its size category, demonstrating robust integration of diverse data types. This includes tasks that involve combining images with text and speech modalities, enabling multi-modal reasoning.

5. Exceptional Speech and Audio Performance: The model achieves strong performance especially on multilingual speech recognition and translation tasks, and is the first open-sourced model with speech summarization capability.

6. Enhanced Reasoning Capabilities: The reasoning-optimized version of Phi-4-Mini demonstrates superior reasoning abilities for a model in its size category.

## 2 Model architecture

The Phi-4-Mini series comprises two state-of-the-art small models: a language model (Phi-4-Mini) and a multimodal model (Phi-4-Multimodal) that integrates language, vision, and speech/audio modalities. All Phi-4-Mini models use the tokenizer o200k\_base tiktoken $^{2}$ with a vocabulary size of 200,064 intended to support multilingual and multimodal input and output more efficiently. All models are based on decoder-only Transformer [VSP+17] and support 128K context length based on LongRoPE [DZZ+24a].

2 https://github.com/openai/tiktoken

### 2.1 Language model architecture

Phi-4-Mini and Phi-4-Multimodal share the same language model backbone. Phi-4-Mini consist of 32 Transformer layers with hidden state size of 3,072 and tied input / output embedding which reduces the memory consumption significantly while providing much wider coverage of vocabularies compared Phi-3.5. Each Transformer block includes an attention mechanism based on Group Query Attention (GQA) [ALTdJ+23], which optimizes key and value memory (KV cache) usage for long-context generation. Specifically, the model employs 24 query heads and 8 key/value heads, reducing KV cache consumption to one-third of its standard size. Additionally, in the RoPE configuration [SAL+24], a fractional RoPE dimension is used, ensuring that $25\%$ of the attention head dimension remains position-agnostic. This design supports smoother handling of longer contexts. To determine the peak learning rate, we follow [BBC+24] with $LR^{*}(D) = BD^{-0.32}$ where $B$ is a constant we tune for this specific model and $D$ is the total number of training tokens. We fit $B$ by tuning across $D = 12.5B, 25B, 37.5B, 50B$.

### 2.2 Multimodal model architecture

To integrate vision as an input modality, numerous vision-language models have been developed, including the LLava series [LLWL24, LLL $^{+}$ 24, LZG $^{+}$ 24], QWenVL series [BBY $^{+}$ 23, WBT $^{+}$ 24], InternVL series [CWT $^{+}$ 24, CWW $^{+}$ 24, CWC $^{+}$ 24], InternLM-XComposer series [ZDW $^{+}$ 23, DZZ $^{+}$ 24b], Molmo [DCL $^{+}$ 24], and NVLM [DLW $^{+}$ 24]. Similarly, for audio input, notable contributions include Qwen2-Audio [CXY $^{+}$ 24], InternLM-XComposer2.5-Omnilive [ZDC $^{+}$ 24], InternOmni, Mini-Omni [XW24], and GLM4-Voice [ZDL $^{+}$ 24].

However, in order to enable modality-specific functionality, these multimodal models generally require fine-tuning the base language model, which often diminishes its original language capabilities. Consequently, supporting diverse input signals without compromising quality necessitates deploying multiple models—a particularly challenging limitation for resource-constrained devices. To address this, LLama-Vision $[DJP^{+}24]$ adopts a strategy inspired by Flamingo $[ADL^{+}22]$, adding extra cross-attention layers while preserving the core language model. However, this approach will result in reduced performance on vision-language benchmarks compared to fully fine-tuned models. To fill the performance gap, NVLM $[DLW^{+}24]$ further explores a hybrid framework, employing joint supervised fine-tuning with high-quality text SFT data. Yet, this approach only examines limited language benchmarks and does not address additional training stages often required after SFT.

We adopt the mixture of LoRAs design for our Phi-4-Multimodal architecture to support variant multi-modality use cases. Different LoRAs are trained to handle interactions between different modalities. Our Phi-4-Multimodal supports a vast range of tasks, including single/multiple images QA/summarization, video QA/summarization, vision-speech tasks, speech QA/summarization/translation/recognition, and audio understanding, while maintains the original language model performance.

![](images/6f6f7755d3874b627f9a64999ccdff5cf26ba385f513c75190acb8f8254b41c4.webp)  
Figure 1: A overview of the Multimodal architecture for Phi-4-Multimodal

#### 2.2.1 Modality Details

Vision modality. The vision modality is implemented with an image encoder, a projector to align the vision and text embeddings and a LoRA adaptor. The vision encoder is based on SigLIP-400M that is finetuned with LLM2CLIP $[HWY^{+}24]$ on large scale image-text pairs with resolution $448 \times 448$. The projector is a 2-layer MLP that maps the vision features dimension to the text embedding dimension. Extra LoRA is added on all the linear layers in the language decoder and only deployed in the supervised fine tuning (SFT) stage. The image encoder and projector introduce 440M model parameters while the vision adapter $LoRA_{V}$ consumes another 370M model parameters.

In order to enable the model to process images with diverse resolution effectively and efficiently, we proposed a new dynamic multi-crop strategy. Specifically, given a target image, we first compute the crop number for each side by dividing the original size by the crop-size, i.e. $\left\lceil\frac{H}{C}\right\rceil\times\left\lceil\frac{W}{C}\right\rceil$, where H, W, C are the image height, width and crop size respectively. If the total crop number is within the maximum number, i.e., 16 in the pretraining stage and 36 in SFT, we just slightly resize the image to let it fit the size given by the computed image crops. Otherwise, we will leverage the strategy proposed in InternVL2 $[CWW^{+}24]$ that find the crop number by matching the best aspect ratio. Compared to InternVL2, the key benefits of our strategy is to avoid resizing one small image (e.g., $28\times448$ ) to unreasonable large size when looking for the closest image aspect ratio.

Speech and Audio Modality: The speech/audio inputs we used are 80-dim log-Mel filter-bank features with the frame rate of 10ms. To enable Phi-4-Multimodal speech and audio functions, we connect a pre-trained audio encoder and Phi-4-Mini through an audio adapter. In addition, LoRA is applied on the language decoder to improve the performance of speech/audio benchmarks while preserving the text capability. The introduced modules for the speech/audio modality include:

\- An audio encoder, which consists 3 convolutions layers and 24 conformer blocks $\left[\mathrm{GQC}^{+}20\right]$ with 1024 attention dimensions, 1536 feed-forward dimensions, and 16 attention heads. The convolution layers contribute to a sub-sampling rate of 8, and thus 80ms token rate for the language decoder.

\- An audio projector, which is a 2-layer MLP that maps the 1024-dim speech features to the text embedding space of 3072 dimensions, similar to the vision projector.

\- $LoRA_A$ that has been applied to all attention and MLP layers in Phi-4-Mini with a rank of 320.

The audio encoder and projector introduce 460M parameters while $LoRA_{A}$ consumes another 460M parameters. Note that the speech token rate is 80ms, indicating 750 tokens for 1-minute audio.

#### 2.2.2 Training Pipeline

The multimodal training stages include vision training, speech/audio training and vision-speech joint training.

Vision Training. The overall training pipeline for multimodal learning consists of vision training, speech and audio training, and joint vision-audio training. Vision training follows a four-stage process: 1) Projector Alignment stage: initially, only the projector is trained using caption data to align vision and text embeddings while preserving the pretrained representation of the vision encoder. 2) Joint Vision Training stage: Next, the projector and vision encoder are jointly trained on the full vision pretraining dataset to enhance key vision capabilities, such as OCR and dense understanding. 3) Generative Vision-Language Training stage: LoRA is then deployed on the language decoder and trained alongside the vision encoder and projector using curated single-frame SFT data, equipping the model with generative capabilities for vision-language inputs. 4) Multi-Frame Training stage: Finally, the model is trained on multi-frame SFT data with the vision encoder frozen, extending the context length coverage to 64k and enabling multi-image and temporal understanding.

Speech and Audio Training. With the Phi-4-Mini language model, we conduct a two-stage paradigm for speech and audio training, also known as speech/audio pre-training and post-training. In the pre-training stage, we use large-scale automatic speech recognition (ASR) data to align the audio encoder and Phi-4-Mini in the semantic space. In this stage, the encoder and projector is updated with a learning rate of 4e-5 for 50k steps while the language decoder is frozen. We initialize the audio encoder with a pre-trained encoder from the attention-based encoder decoder (AED) ASR model.

After the pre-training stage, the model can only perform the ASR task. To unlock the instruction following capability of Phi-4-Multimodal for variety of speech and audio tasks, we continue to train the model with about 100M curated speech and audio SFT samples (after weighted up) as the speech post-training stage. Please refer to Section 3.4.2 for data details. In speech/audio post-training, the audio encoder is frozen. We update the audio projector and $LoRA_A$ with a learning rate of 1e-4 for another 50k steps. We consider different maximum audio lengths for different tasks in post-training. For speech summarization task, we train up to 30-minute audio (22.5k tokens). For other tasks, the maximum audio exposed in training is 30s (375 tokens). If we consider the 128k context length for language decoder, theoretically Phi-4-Multimodal can support a maximum 2.8 hours of audio as out of the box inference. It is worth noting that we have not fine tuned the model on such long audio data and it may need further fine tuning to practically support such use cases.

Vision-speech Joint Training. The vision-speech joint training is conducted after vision post-training and speech post-training. We freeze the language base model, audio encoder, and audio projector, while finetuning the vision adapter $LoRA_{V}$, vision encoder, and the vision projector. In this stage, we train the model mainly on vision-speech SFT data but we also include a mixture of language and vision post-training data to maintain the corresponding performance.

Reasoning Training Recent studies have suggested that training a robust reasoning model only requires a small amount of high-quality data, such as LIMO $[YHX^{+}25]$ and S1K $[MYS^{+}25]$. However, we propose a fundamentally different training paradigm for SLM: we need to conduct a pre-training phase on extensive reasoning data to capture general reasoning chains, and then perform careful fine-tuning on curated SFT or preference data. The continued training of Phi-4-Mini for reasoning proceeds in three distinct stages. 1) First, building on Phi-4-Mini, the model is pre-trained on approximately 60 billion reasoning CoT tokens generated by frontier reasoning LLMs, after which rejection sampling is employed to filter out incorrect outputs. This allows the reasoning extension of Phi-4-Mini to learn the reasoning chains produced by these models. 2) In the second stage, the model is fine-tuned on a smaller but carefully curated dataset of around 200K high-quality CoT samples, chosen to cover diverse domains and varying difficulty levels. 3) Roll-Out DPO: finally, in the third stage, we label filtered incorrect outputs as “dis-preferred” and their corrected counterparts as ‘preferred’, compiling a new dataset of 300K preference samples for DPO training.

## 3 Data and training details

### 3.1 Language training data

#### 3.1.1 Pre-training data

Compared with Phi-3.5-Mini, we improved the quality of the pre-training data from several key aspects:

1. Better data filtering: By using an enhanced quality classifier, which is trained on a larger curated dataset consisting of cleaner positive and negative samples, we end up with better filtering quality across multiple languages with various aspects (e.g. toxic, obscure, scientific, etc.), leading to a more comprehensive and controllable filtering strategy overall.

2. Better math and coding data: For the math and coding data, we have augmented our original data with a specific instruction-based math and coding data set. This enhancement has resulted in effective results in math, coding and reasoning.

3. Better synthetic data: we incorporated Phi-4 synthetic data $[AAB^{+}24]$ into this model training with the same processing and decontamination.

4. Better data mixture: With the better classifiers, we re-tuned the data mixture with ablation experiments. Especially we increased the ratio for the reasoning data. That gives us a boost for the model quality.

With these techniques, we built the 5 trillion pre-training data corpus, which is larger and in higher quality compared to the Phi-3.5-Mini.

#### 3.1.2 Post-training data

Compared to Phi-3.5-Mini, Phi-4-Mini includes a significantly larger and more diverse set of function calling and summarization data. Additionally, we synthesize a substantial amount of instruction-following data to enhance the model's instruction-following capabilities. For coding, we incorporate extensive code completion data, including tasks that require the model to generate missing code in the middle of an existing code snippet. This challenges the model to understand both the requirements and the existing context, leading to significant performance improvements.

#### 3.1.3 Reasoning training data

We generate a large volume of synthetic chain-of-thought (CoT) data from larger reasoning models, covering diverse domains and difficulty levels. During sampling, we employ both rule-based and model-based rejection methods to discard incorrect generations and feed them back for resampling. Also, we label correct sampled answers as preferred generations and incorrect ones as dis-preferred, and create the DPO data. This data has been utilized exclusively for the experimental reasoning model and has not been applied to the officially released checkpoint Phi-4-Mini.

### 3.2 Vision-language training data

The Phi-4-Multimodal model's pre-training phase involves a rich and varied dataset, encompassing interleaved image-text documents, image-text pairs, image grounding data, synthetic datasets from OCR of PDFs and realistic images, and synthesized datasets for chart comprehension. During this phase, the model's primary focus is on predicting the next token, concentrating solely on text tokens and disregarding any loss associated with image tokens. The pre-training process involves a total of 0.5T tokens, combining both visual and textual elements. Additionally, the maximum image resolution is capped at 1344x1344, as most training images are smaller than this size. For supervised fine-tuning (SFT), we utilized a combination of a text SFT dataset, publicly available multimodal instruction tuning datasets, and large-scale in-house multimodal instruction tuning datasets that we developed. These datasets span diverse domains and tasks, including general natural image understanding, chart, table, and diagram comprehension and reasoning, PowerPoint analysis, OCR, multi-image comparison, video summarization, and model safety. Collectively, the multimodal SFT data comprises approximately 0.3T tokens.

### 3.3 Vision-speech training data

For vision-speech data, Phi-4-Multimodal model is trained on a diverse set of synthetic vision-speech data, covering single-frame and multi-frame scenarios. Specifically, we reuse a subset of vision-language SFT data and run in-house text-to-speech (TTS) engine to convert the user queries from texts to audios. This subset is carefully selected to avoid certain datasets where the queries are not suitable to read out in speech. We also measure the quality of the synthetic speech by transcribing the audio with in-house ASR model and calculating the word error rate (WER) between original text and transcription. Our final vision-speech data is generated with the WER-based filtering to ensure the quality.

### 3.4 Speech and Audio Training Data

The training data for speech/audio functions can be categorized into two types: 1) pre-training data with ASR transcriptions to provide a strong alignment between the speech and text modalities; 2) post-training data to unlock the instruction-following capability of Phi-4-Multimodal with the speech/audio modality involved. The post-training data covers a variety of tasks, including automatic speech recognition (ASR), automatic speech translation (AST), speech question answering (SQA), spoken query question answering (SQQA), speech summarization (SSUM), and audio understanding (AU).

#### 3.4.1 Pre-training Data

Despite that the audio encoder is initialized from a well-trained ASR model as mentioned in Sec. 2.2, the speech and text latent spaces differ. To pre-train the adapter and reduce the modality gap between the speech and text sequences, we curate a dataset of approximately 2M hours of anonymized in-house speech-text pairs with strong/weak ASR supervisions, covering the eight supported languages $^{3}$.

3 The speech interface supports the following 8 languages: Chinese, English, French, German, Italian, Japanese, Portuguese, and Spanish.

#### 3.4.2 Post-training Data

Following language post-training paradigm, we curate SFT data for speech/audio post-training, aiming for unlocking the instruction-following capability with speech/audio as query or context. We use both the real and synthetic speech/audio data during speech post-training, covering the majority of speech and audio understanding tasks. All the SFT data are formatted as:

< |user| > < audio > {task prompt} < |end| > < |assistant| > {label} < |end| > where task prompt is to describe each task in the natural language description and it is null for the SQQA task.

Speech Recognition Data. ASR training data contains about 20k hours anonymized in-house, and 20k hours selected public transcribed speech recordings that span eight languages. The weighted ASR training data contributes to 28M SFT examples.

Speech Translation Data. AST training data contains about 30K hours of anonymized in-house and public speech data with translations in two directions: from 7 languages to English and from English to 7 languages. This data contains both supervised and synthetic translation from a machine translation model. The AST data is created with two formats: direct ST and ASR + translation in a Chain-of-thoughts (CoT) manner, contributing to 28M weighted training examples in post-training.

Speech and Spoken Query Question Answering Data. SQA and SQQA training data contain synthetic QA pairs from real speech and synthetic audio from text SFT data.

\- Synthetic QA pairs for SQA: To enable SQA capability, we reuse the speech-transcript pairs in the ASR training data and prompt the language model to generate multiple text QA pairs for each transcript. The low-quality QA pairs are filtered during training.

\- Synthetic spoken query (audio) for SQQA: SQA is tasked to respond speech context plus text query. Responding to spoken query directly is also an important capability for Phi-4-Multimodal. Consequently, We sample from the language post-training data and convert the text query to audio query using our internal zero-shot TTS system.

\- Synthetic LM response for SQQA: Similar to $[FWL^{+}24]$, we synthetically generate responses for speech prompts by prompting the language model with the ASR transcripts of those prompts. The LM response data can improve the SQQA robustness of Phi-4-Multimodal in real scenarios because of more diverse spoken queries sampled from the ASR training data.

The total SQA and SQAQA data contribute to 26M weighted SFT examples.

Speech Summarization Data. The summarization training data is assembled from anonymized audio recordings paired with their transcripts. The audio consists of multi-speaker conversational speech that spans a range of topics. Rather than dividing the audio into shorter segments, we maintain its full length up to a maximum of 30 minutes. To construct query-summary pairs for each audio clip, we use GPT-4 to generate a variety of queries and their respective summaries based on the transcripts. For each audio clip, the summarization queries address specific or general aspects of the conversation and vary in format, including length (number of words or sentences) and structure (summaries formatted as bullet points, JSON, or email). The weighted dataset contributes to 1M SFT examples with English speech only.

Audio Understanding Data. The audio understanding data contributes to around 17M weighted SFT examples sourced from public. The dataset is created in the form of (audio, question, answer) tuples, where “audio” contains speech, audio, and music inputs. Similar to $[GLL^{+}23]$, the question and answer pairs are generated from GPT4 based on audio transcripts and/or meta information.

In addition the task-specific data, we also include audio safety data in speech/audio post-training. Please refer to Sec. 5.2 for the details of audio safety data. For all the public data, we utilize our Azure PII Detector $^{4}$ to identify and handle Personally Identifiable Information (PII). The training examples with PII detected are removed for privacy concerns.

4 https://learn.microsoft.com/en-us/azure/ai-services/language-service/personally-identifiable-information/overview

## 4 Evaluation

### 4.1 Multimodal Benchmarks

#### 4.1.1 Vision Benchmarks

We report in Table 1 the evaluation results of Phi-4-Multimodal on 13 open-source academic single-image vision-language benchmarks, 2 open-source multi-image/video vision-language benchmarks, and 4 vision-speech benchmarks. Additionally, we compare Phi-4-Multimodal with multiple state-of-the-art open-source models: our previous Phi-3.5-Vision $\left[\mathrm{AJA}^{+}24\right]$, Qwen2.5-VL-3B & 7B [Tea25b], InternVL2.5-4B & 8B $\left[\mathrm{CWC}^{+}24\right]$, and close-sourced multimodal models Gemini $\left[\mathrm{TAB}^{+}23\right]$, Claude-3.5 $\left[\mathrm{Ant}24\right]^{5}$, and GPT-4o $\left[\mathrm{HLG}^{+}24\right]^{6}$. For most benchmarks, we used the same internal evaluation pipeline as in Phi-3.5-Vision $\left[\mathrm{AJA}^{+}24\right]$ to ensure fair comparisons across all baseline methods. For benchmarks (e.g., DocVQA and InfoVQA) requiring submission to an evaluation server, we directly utilized results reported in previous papers for baseline methods and submitted our own evaluations to the server to obtain results for Phi-4-Multimodal.

5 Claude-3.5-Sonnet-2024-10-22

6 GPT-4o-2024-11-20 and GPT-4o-mini-2024-07-18

For single-image vision-language benchmarks, the evaluations assess reasoning and perceptual capabilities across various domains, including but not limited to science, charts, OCR, and general knowledge. For multi-image/video vision-language benchmarks, we used one multi-image benchmark (BLINK $[FHL^{+}24]$ ) and one video benchmark (VideoMME $[FDL^{+}24]$ ). In the case of VideoMME, the evaluation setup is same as the one used in Phi-3.5-Vision $[AJA^{+}24]$, where 16 frames are extracted from each video by sampling frames at a rate ensuring uniform time coverage. These benchmarks evaluate perceptual capabilities across multiple images/frames and text, covering scenarios such as art and style recognition, forensic detection, and video understanding. For vision-speech benchmarks, we adopted four existing

<table><tr><td></td><td>Phi-4-Multimodal5.6B</td><td>Phi-3.5-Vision4.2B</td><td>Qwen2.5-VL-3B3.8B</td><td>InternVL2.5-4B3.7B</td><td>Qwen2.5-VL-7B8.3B</td><td>InternVL2.5-8B8.1B</td><td>Gemini-2.0-Flash-Lite-prv-02-05</td><td>Gemini-2.0-Flash</td><td>Claude-3.5-Sonnet</td><td>GPT-4o-mini</td><td>GPT-4o-</td></tr><tr><td>MMMU(val) [YNZ*23]</td><td>55.1</td><td>43.0</td><td>47.0</td><td>48.3</td><td>51.8</td><td>50.6</td><td>54.1</td><td>64.7</td><td>55.8</td><td>52.1</td><td>61.7</td></tr><tr><td>MMMUPro(standard/vision) [YZN*24]</td><td>38.5(39.7/37.3)</td><td>21.8(25.5/18.0)</td><td>29.9(31.8/28.0)</td><td>32.4(36.1/28.6)</td><td>38.7(39.5/37.9)</td><td>34.4(39.0/29.8)</td><td>45.1(45.8/44.3)</td><td>54.4(57.1/51.6)</td><td>54.3(56.5/52.1)</td><td>40.8(44.0/37.7)</td><td>53.0(55.3/50.7)</td></tr><tr><td>ScienceQA(test) [LMX*22]</td><td>97.5</td><td>91.3</td><td>79.4</td><td>96.2</td><td>87.7</td><td>97.3</td><td>85.0</td><td>88.3</td><td>81.2</td><td>84.0</td><td>88.2</td></tr><tr><td>MathVista(testmini) [LBX*24]</td><td>62.4</td><td>43.9</td><td>60.8</td><td>51.2</td><td>67.8</td><td>56.7</td><td>57.6</td><td>47.2</td><td>56.9</td><td>38.8</td><td>56.1</td></tr><tr><td>Inter-GPS(test) [LGJ*21]</td><td>48.6</td><td>36.3</td><td>48.3</td><td>53.7</td><td>52.7</td><td>54.1</td><td>57.9</td><td>65.4</td><td>47.1</td><td>39.9</td><td>49.1</td></tr><tr><td>MMBench(dev-en) [LDZ*24]</td><td>86.7</td><td>81.9</td><td>84.3</td><td>86.8</td><td>87.8</td><td>88.2</td><td>85.0</td><td>90.0</td><td>86.7</td><td>83.8</td><td>89.0</td></tr><tr><td>POPE(test) [LDZ*23]</td><td>85.6</td><td>86.1</td><td>87.9</td><td>89.4</td><td>87.5</td><td>89.1</td><td>87.5</td><td>88.0</td><td>82.6</td><td>83.6</td><td>86.5</td></tr><tr><td>AI2D(test) [KSK*16]</td><td>82.3</td><td>78.1</td><td>78.4</td><td>80.0</td><td>82.6</td><td>83.0</td><td>77.6</td><td>82.1</td><td>70.6</td><td>75.2</td><td>83.8</td></tr><tr><td>ChartQA(test) [MLT*22]</td><td>81.4</td><td>81.8</td><td>80.0</td><td>79.1</td><td>85.0</td><td>81.0</td><td>73.0</td><td>79.0</td><td>78.4</td><td>54.5</td><td>75.1</td></tr><tr><td>TextVQA(test) [SNS*19]</td><td>75.6</td><td>72.0</td><td>76.8</td><td>70.9</td><td>77.7</td><td>74.8</td><td>72.9</td><td>74.4</td><td>58.6</td><td>70.9</td><td>73.1</td></tr><tr><td>DocVQA(test) [MKJ21]</td><td>93.2</td><td>69.3</td><td>93.9</td><td>91.6</td><td>95.7</td><td>93.0</td><td>91.2</td><td>92.1</td><td>95.2</td><td>84.2</td><td>90.9</td></tr><tr><td>InfoVQA(test) [MBT*22]</td><td>72.7</td><td>36.6</td><td>77.1</td><td>72.1</td><td>82.6</td><td>77.6</td><td>73.0</td><td>77.8</td><td>74.3</td><td>59.5</td><td>71.9</td></tr><tr><td>OCRBench[LLH*24]</td><td>84.4</td><td>63.8</td><td>82.2</td><td>71.6</td><td>87.7</td><td>74.8</td><td>75.7</td><td>81.0</td><td>77.0</td><td>77.1</td><td>77.7</td></tr><tr><td>BLINK(test) [FHL*25]</td><td>61.3</td><td>57.0</td><td>48.1</td><td>51.2</td><td>55.3</td><td>52.5</td><td>59.3</td><td>64.0</td><td>56.9</td><td>51.9</td><td>62.4</td></tr><tr><td>VideoMME-16Frame(test) [FDL*24]</td><td>55.0</td><td>50.8</td><td>56.5</td><td>57.3</td><td>58.2</td><td>58.7</td><td>58.8</td><td>65.5</td><td>60.2</td><td>61.2</td><td>68.2</td></tr><tr><td>Average</td><td>72.0</td><td>60.9</td><td>68.7</td><td>68.8</td><td>73.3</td><td>71.1</td><td>70.2</td><td>74.3</td><td>69.1</td><td>63.8</td><td>72.4</td></tr></table>

Table 1: Comparison results on public vision-language benchmarks. All the reported numbers are produced with the exact same internal pipeline to ensure that the numbers are comparable. These numbers might differ from other published numbers due to slightly different prompts. \* Note that for MathVista number of Gemini-2.0-Flash, we find the low performance is because its output sometimes cannot follow the format defined in the input instruction and the evaluation script cannot parse the answer easily.

<table><tr><td></td><td>Phi-4-Multimodal5.6B</td><td>InternOmni8.7B</td><td>Gemini-2.0-Flash-Lite-prv-02-05</td><td>Gemini-2.0-Flash</td></tr><tr><td>ShareGPT4o_AI2D[CWT+24]</td><td>68.9</td><td>53.9</td><td>62.0</td><td>69.4</td></tr><tr><td>ShareGPT4o_ChartQA[CWT+24]</td><td>69.0</td><td>56.1</td><td>35.5</td><td>51.3</td></tr><tr><td>ShareGPT4o_DocVQA[CWT+24]</td><td>87.3</td><td>79.9</td><td>76.0</td><td>80.3</td></tr><tr><td>ShareGPT4o_InfoVQA[CWT+24]</td><td>63.7</td><td>60.3</td><td>59.4</td><td>63.6</td></tr><tr><td>Average</td><td>72.2</td><td>62.6</td><td>58.2</td><td>66.2</td></tr></table>

Table 2: Comparison results on public vision-speech benchmarks. All the reported numbers are produced with the exact same internal pipeline to ensure that the numbers are comparable.

benchmarks from InternOmni $[CWT^{+}24]$, which convert text prompts into speech format for evaluation on four vision-language benchmarks. Since Claude and GPT-4o endpoints do not support audio input along with images, we do not report their numbers here. For Gemini models, promoting with only image and speech input will generate free-form responses that are difficult to extract and evaluate. Therefore, we add the corresponding text instructions to prompt the model to respond with one of ABCD options or single-word-or-phrase answers for the respective ShareGPT4o benchmark.

From the results in Table 1 and Table 2, we summarize Phi-4-Multimodal's performance as follows:

\- On vision-language benchmarks, Phi-4-Multimodal demonstrates significant improvements over our previous model Phi-3.5-Vision $[AJA^{+}24]$ and outperforms baseline models of similar sizes overall. Notably, in chart understanding and science reasoning tasks, Phi-4-Multimodal even surpasses some close-sourced models like Gemini and GPT-4o. We have shown one demo case in Figure 2.

\- On vision-speech benchmarks, Phi-4-Multimodal significantly outperforms InternOmni and

![](images/83875d7a89e0ddff8bdb944c2e8bbb5b58d143f1cdc45f66d538c674b94885a8.webp)  
Figure 2: One demo case to show the vision-language understanding and reasoning capability of Phi-4-Multimodal.

Gemini-2.0-Flash by a large margin, which have larger model sizes. For instance, on ShareGPT4o\_AI2D and ShareGPT4o\_ChartQA benchmarks, Phi-4-Multimodal achieves more than 10 points higher performance than InternOmni.

\- Unlike other open-source vision-language models that fully fine-tune their base language models (often resulting in performance degradation on pure language benchmarks), Phi-4-Multimodal keeps the language model entirely frozen by only incorporating additional fine-tunable LoRA modules. This approach ensures that language performance remains unchanged for pure text inputs. While some academic efforts aim to enable multimodal capabilities while preserving original language performance (e.g., through added cross-attention layers [AI23, DLW+24]), these techniques often lead to performance drops on vision-language benchmarks compared to fully fine-tuned large language models. Our proposed LoRA solution provides a novel perspective for the community, maintaining language capabilities while achieving minimal performance loss on multimodal benchmarks compared to fully fine-tuned baselines.

#### 4.1.2 Speech and Audio Benchmarks

We evaluate the speech and audio capabilities of Phi-4-Multimodal on a variety of understanding tasks. The performance of Phi-4-Multimodal is compared with several state-of-the-art open-sourced models for the speech and audio understanding, including WhisperV3 $[RKX^{+}23]$, SeamlessM4T-v2 $[BCM^{+}23]$, Qwen2-audio $[CXY^{+}24]$. We also include the performance of close-sourced multi-modal models (GPT-4o $[HLG^{+}24]$ and Gemini $[TAB^{+}23]$ ) for comparisons ${}^{7}$. The results are obtained through evaluation on the exact same test data version without further clarifications. We sample the top-1 token at each generation step during inference.

7 Speech evaluations for closed models are done through Azure cloud API.

Table 3: Main Results on the speech benchmarks. All results are obtained with 0-shot evaluations except additional CoT evaluations on the AST task, where CoT refers to chain-of-thoughts decoding with transcription plus translation in generation. MT-Bench results are averaged scores over two-turn SQA conversations. SSUM evaluation is with the overall numbers covering the adherence and hallucination scores. The scores in the table are judged by GPT-4-0613. N/A indicates the model does not have such a capability.

<table><tr><td>Task</td><td>Metric</td><td>Dataset</td><td>Phi-4-Multimodal 5.6B</td><td>WhisperV3 1.5B</td><td>SeamlessM4T-V2 2.3B</td><td>Qwen2-audio 8B</td><td>Gemini-2.0-Flash</td><td>GPT-4o -</td></tr><tr><td rowspan="3">ASR</td><td rowspan="3">WER ↓</td><td>CV15</td><td>6.80</td><td>8.13</td><td>8.46</td><td>8.55</td><td>9.29</td><td>18.14</td></tr><tr><td>FLEURS</td><td>4.00</td><td>4.58</td><td>7.34</td><td>8.28</td><td>4.73</td><td>5.42</td></tr><tr><td>OpenASR</td><td>6.14</td><td>7.44</td><td>20.70</td><td>7.43</td><td>8.56</td><td>15.76</td></tr><tr><td rowspan="5">AST</td><td rowspan="5">BLEU ↑</td><td>Inference Type</td><td>(0-shot, CoT)</td><td>0-shot</td><td>0-shot</td><td>0-shot</td><td>0-shot</td><td>0-shot</td></tr><tr><td>CoVoST2 X-EN</td><td>(39.33, 40.76)</td><td>33.26</td><td>37.54</td><td>34.80</td><td>36.62</td><td>37.09</td></tr><tr><td>CoVoST2 EN-X</td><td>(37.82, 38.73)</td><td>N/A</td><td>32.84</td><td>34.04</td><td>35.93</td><td>37.19</td></tr><tr><td>FLEURS X-EN</td><td>(29.86, 32.35)</td><td>25.76</td><td>28.87</td><td>23.72</td><td>30.69</td><td>32.61</td></tr><tr><td>FLEURS EN-X</td><td>(32.15, 33.56)</td><td>N/A</td><td>30.44</td><td>23.24</td><td>37.33</td><td>36.78</td></tr><tr><td rowspan="2">SQQA</td><td>Score 1-10 ↑</td><td>MT-Bench</td><td>7.05</td><td>N/A</td><td>N/A</td><td>4.92</td><td>8.07</td><td>8.11</td></tr><tr><td>ACC ↑</td><td>MMMLU</td><td>38.50</td><td>N/A</td><td>N/A</td><td>15.53</td><td>72.31</td><td>72.56</td></tr><tr><td rowspan="2">SSUM</td><td rowspan="2">Score 1-7 ↑</td><td>Golden3</td><td>6.28</td><td>N/A</td><td>N/A</td><td>2.25</td><td>6.29</td><td>6.76</td></tr><tr><td>AMI</td><td>6.29</td><td>N/A</td><td>N/A</td><td>1.34</td><td>5.97</td><td>6.53</td></tr><tr><td rowspan="2">AU</td><td>Score 1-10 ↑</td><td>AirBench-chat</td><td>6.98</td><td>N/A</td><td>N/A</td><td>6.93</td><td>6.68</td><td>6.54</td></tr><tr><td>ACC ↑</td><td>MMAU</td><td>55.56</td><td>N/A</td><td>N/A</td><td>52.50</td><td>61.23</td><td>53.29</td></tr></table>

The main results on the speech benchmark are presented in Table 3. We summarize the performance of Phi-4-Multimodal as listed:

\- Phi-4-Multimodal achieves very strong ASR and AST performance, surpassing the expert ASR model, WhisperV3, and expert AST model, SeamlessM4T-large-v2, on CommonVoice $[ABD^{+}20]$, FLEURS $[CMK^{+}23]$, OpenASR $[SMK^{+}23]$, and CoVoST2 $[WWGP21]$ test sets.

\- Phi-4-Multimodal is $5.5\%$ relatively better in WER than the best model on the Huggingface OpenASR leaderboard $^{8}$ and now ranks No.1 on the leaderboard as of 1/14/2025.

8 https://huggingface.co/spaces/hf-audio/open_asr_leaderboard

\- Phi-4-Multimodal is the first open-sourced model with speech summarization capability. The summarization quality is close to that of GPT-4o in the sense of adherence and low hallucinations.

\- Phi-4-Multimodal is the smallest open-sourced multi-modal LLM that behaves better than the open-sourced Qwen2-audio $\left[\mathrm{CXY}^{+}24\right]$ with $\sim 2x$ in size.

We should notice in Table 3 that Phi-4-Multimodal is optimized for speech and audio understanding tasks while Gemini and GPT-4o might be optimized towards chat experience. That may be the reason why Phi-4-Multimodal outperforms Gemini-2.0-Flash and GPT-4o on ASR and AST tasks while lags behind on the SQQA tasks. We describe the benchmark and evaluation details for each task below.

Automatic Speech Recognition. We evaluate the ASR performance on three public benchmarks: CommonVoice $[ABD^{+}20]$, FLEURS $[CMK^{+}23]$, and OpenASR $[SMK^{+}23]$.

\- CommonVoice is an open-source, multilingual speech dataset developed by Mozilla. The test set of CommonVoice version 15.0 (CV15) is adopted in our evaluation, in which the data is collected before 9/13/2023. We conduct the evaluations on the eight supported languages.

Table 4: Detailed results on ASR benchmarks. We compute CER ( $\downarrow$ ) for JA and ZH, and WER ( $\downarrow$ ) for other languages. nvidia/canary-1B model is the best performing model on the Huggingface OpenASR leaderboard to date. The results of canary and WhisperV3 are from the official report while others are obtained through internal evaluation on the same test data version.

<table><tr><td>Dataset</td><td>Sub-Category</td><td>Phi-4-Multimodal 5.6B</td><td>nvidia/canary 1B</td><td>WhisperV3 1.5B</td><td>SeamlessM4T-V2 2.3B</td><td>Qwen2-audio 8B</td><td>Gemini-2.0-Flash</td><td>GPT-4o -</td></tr><tr><td rowspan="9">CV15</td><td>EN</td><td>7.61</td><td>N/A</td><td>9.30</td><td>7.65</td><td>8.68</td><td>11.21</td><td>21.48</td></tr><tr><td>DE</td><td>5.13</td><td>N/A</td><td>5.70</td><td>6.43</td><td>7.61</td><td>6.2</td><td>10.91</td></tr><tr><td>ES</td><td>4.47</td><td>N/A</td><td>4.70</td><td>5.42</td><td>5.71</td><td>4.81</td><td>11.24</td></tr><tr><td>FR</td><td>8.08</td><td>N/A</td><td>10.80</td><td>9.75</td><td>9.57</td><td>10.45</td><td>17.63</td></tr><tr><td>IT</td><td>3.78</td><td>N/A</td><td>5.50</td><td>5.50</td><td>6.78</td><td>4.88</td><td>13.84</td></tr><tr><td>JA</td><td>10.98</td><td>N/A</td><td>10.30</td><td>12.37</td><td>13.55</td><td>13.46</td><td>19.36</td></tr><tr><td>PT</td><td>6.97</td><td>N/A</td><td>5.90</td><td>9.19</td><td>10.03</td><td>7.4</td><td>23.07</td></tr><tr><td>ZH</td><td>7.35</td><td>N/A</td><td>12.80</td><td>11.36</td><td>6.47</td><td>15.87</td><td>27.55</td></tr><tr><td>Average</td><td>6.80</td><td>N/A</td><td>8.13</td><td>8.46</td><td>8.55</td><td>9.29</td><td>18.14</td></tr><tr><td rowspan="9">FLEURS</td><td>EN</td><td>3.38</td><td>N/A</td><td>4.10</td><td>6.54</td><td>5.27</td><td>3.96</td><td>6.52</td></tr><tr><td>DE</td><td>3.96</td><td>N/A</td><td>4.90</td><td>6.95</td><td>8.77</td><td>4.06</td><td>4.17</td></tr><tr><td>ES</td><td>3.02</td><td>N/A</td><td>2.80</td><td>5.39</td><td>6.90</td><td>2.61</td><td>3.69</td></tr><tr><td>FR</td><td>4.35</td><td>N/A</td><td>5.30</td><td>7.40</td><td>9.00</td><td>5.06</td><td>6.42</td></tr><tr><td>IT</td><td>1.98</td><td>N/A</td><td>3.00</td><td>4.70</td><td>5.78</td><td>1.86</td><td>3.28</td></tr><tr><td>JA</td><td>4.50</td><td>N/A</td><td>4.80</td><td>11.47</td><td>12.68</td><td>4.94</td><td>5.18</td></tr><tr><td>PT</td><td>3.98</td><td>N/A</td><td>4.00</td><td>7.67</td><td>10.59</td><td>3.57</td><td>6.33</td></tr><tr><td>ZH</td><td>6.83</td><td>N/A</td><td>7.70</td><td>8.6</td><td>7.21</td><td>11.74</td><td>7.77</td></tr><tr><td>Average</td><td>4.00</td><td>N/A</td><td>4.58</td><td>7.34</td><td>8.28</td><td>4.73</td><td>5.42</td></tr><tr><td rowspan="9">OpenASR</td><td>AMI</td><td>11.69</td><td>13.90</td><td>15.95</td><td>56.1</td><td>15.24</td><td>21.58</td><td>57.76</td></tr><tr><td>Earnings22</td><td>10.16</td><td>12.19</td><td>11.29</td><td>37.18</td><td>14.09</td><td>13.13</td><td>20.94</td></tr><tr><td>Gigaspeech</td><td>9.78</td><td>10.12</td><td>10.02</td><td>26.22</td><td>10.26</td><td>10.71</td><td>13.64</td></tr><tr><td>Spgispeech</td><td>3.13</td><td>2.06</td><td>2.01</td><td>12.04</td><td>3.00</td><td>3.82</td><td>5.66</td></tr><tr><td>Tedlium</td><td>2.90</td><td>3.56</td><td>3.91</td><td>19.26</td><td>4.05</td><td>3.01</td><td>5.79</td></tr><tr><td>LS-clean</td><td>1.68</td><td>1.48</td><td>2.94</td><td>2.60</td><td>1.74</td><td>2.49</td><td>3.48</td></tr><tr><td>LS-other</td><td>3.83</td><td>2.93</td><td>3.86</td><td>4.86</td><td>4.03</td><td>5.84</td><td>7.97</td></tr><tr><td>Voxpopuli</td><td>5.91</td><td>5.79</td><td>9.54</td><td>7.37</td><td>7.05</td><td>7.89</td><td>10.83</td></tr><tr><td>Average</td><td>6.14</td><td>6.50</td><td>7.44</td><td>20.70</td><td>7.43</td><td>8.56</td><td>15.76</td></tr></table>

\- FLEURS a multilingual speech dataset designed for evaluating speech recognition and speech-to-text translation models across a wide range of languages. The models are evaluated on the test sets of the eight supported languages for ASR.

\- OpenASR Leaderboard on Hugging Face is designed for benchmarking and evaluating the robustness of ASR models on English. The datasets in the leaderboard cover diverse speech domains including reading speech, conversations, meetings, and so on.

The ASR prompt for Phi-4-Multimodal is “Transcribe the audio clip into text.”, which is language agnostic. We notice that the model can learn to recognize in the target language perfectly without providing language information, while Qwen2-audio and Gemini-2.0-Flash require the language information in the prompt to obtain the optimal ASR performance. For example, the ASR prompt for Gemini-2.0-Flash is “Transcribe the audio clip into {tgt-lang}. Please ignore background noise.” We compute the Character Error Rate (CER) for Japanese and Chinese language and Word Error Rate (WER) for other six languages.

The detailed ASR results on the three benchmarks are summarized in Table 4. Overall, we achieve the new SOTA multi-lingual ASR performance on the eight supported languages, surpassing the expert ASR models like WhisperV3. Noticeably, Phi-4-Multimodal beats the best performing model, nvidia/canary-1b, by 5.5% relative WER on the Huggingface OpenASR leaderboard and now ranks No.1 in the leaderboard to date. Phi-4-Multimodal is also better than the open-sourced Qwen2-audio with doubled model size. Note that GPT-4o is very sensitive to ASR prompt. We tried many ASR prompts and present the one with the best overall ASR results we can obtain on the test sets. The ASR prompt we finally use is “Capture the speech in written format in the language spoken, please. Don’t include any information outside of the spoken content in your response. Remove any hesitation words like um, uh. Support mixed language. Your response should be formatted as follows: Spoken Content: <transcribed text here>.”.

Automatic Speech Translation. We evaluate the AST performance on two public benchmarks: CoVoST2 [WWGP21] and FLEURS $[CMK^{+}23]$.

\- CoVoST2 is a multilingual speech-to-text translation dataset derived from Mozilla's Common Voice project. It is one of the largest open datasets available for speech translation, providing support for both X-to-English (X-En) and English-to-X (En-X) translation tasks. We evaluate the directions with supported languages on the test sets.

\- We use the same FLEURS test audios as those in ASR evaluation but replacing the ASR transcription with the translations. We evaluate EN-X and X-EN directions with supported languages on the test sets.

The AST prompts for 0-shot and CoT evaluation are “Translate the audio to {tgt-lang}.” and “Transcribe the audio to text, and then translate the audio to {tgt-lang}. Use < sep > as a separator between the original transcript and the translation.”, respectively. We compute BLEU score between the reference and text translations. For CoT evaluation, the text after < sep > is regarded as the translation.

The detailed AST results on each translation direction are shown in Table 5. As we can see from the table, CoT inference can largely benefit the translation quality, improving 1-2 BLUE score on various test sets. Phi-4-Multimodal achieves the best AST performance among the evaluated models on CoVoST2 benchmark, including Gemini-2.0-Flash and GPT-4o. On FLEURS, Phi-4-Multimodal is better than the expert model SeamlessM4T-large-V2 and the performance is on par with GPT-4o, the size of which is much larger than Phi-4-Multimodal. We don't apply CoT evaluation to other models since either the model does not support CoT decoding, or it is hard to find a good CoT prompt for the model to respond to each test sample correctly. Similar to ASR, Phi-4-Multimodal does not require source language information in the AST prompt.

Spoken Query Question Answering. We evaluate the SQQA performance on two language benchmarks with synthetic audio query: MT-Bench $[ZCS^{+}23]$ and MMMLU $[HBB^{+}20]$. The text query is synthesized into the audio query with the internal zero-shot TTS system.

\- MT-Bench (Multi-turn Benchmark) is specifically designed to evaluate the conversational and instruction-following abilities of AI models in multi-turn question-answering (QA) scenarios.

\- MMMLU (Multilingual Massive Multitask Language Understanding) is an extensive benchmark designed to evaluate the general knowledge and reasoning capabilities of AI models across a wide array of subjects. We evaluate the model on the eight supported languages for this test set.

The task prompt is null for the spoken query QA task. The metrics are different for the two benchmarks. The answer for MT-bench is open-ended, so we use GPT-4 as a judge to score the model outputs from 1 to 10. We evaluate the model outputs in the first two turns for MT-bench. Please refer to Appendix A for the judege prompts for GPT-4. MMMLU is a QA task with multiple-choice questions. We use the accuracy to measure the model quality.

We summarize the SQQA results in Table 6. It can be seen from the table that Phi-4-Multimodal outperforms Qwen2-audio with doubled model size on MT-bench. However, the performance lags far behind than the Gemini-2.0-Flash and GPT-4o, which show strong SQQA capability. The results on SQQA show that Phi-4-Multimodal is more good at conversational chat rather than general knowledge and reasoning chat (less gap to closed-source models on MT-bench than that on MMMLU). The reason might be that we weighed more conversational SQQA data in the speech/audio post-training stage.

Table 5: Detailed results on AST benchmarks with BLEU ( $\uparrow$ ) score reported. We use “zh”, “ja-mecab”, and “13a” tokenizer in Sacrebleu [Pos18] to compute BLUE scores for Chinese, Japanese, and other six languages, respectively. All results are obtained through our internal evaluation.

<table><tr><td>Dataset</td><td>Sub-Category</td><td>Phi-4-Multimodal 5.6B</td><td>(+CoT)</td><td>WhisperV3 1.5B</td><td>SeamlessM4T-V2 2.3B</td><td>Qwen2-audio 8B</td><td>Gemini-2.0-Flash</td><td>GPT-4o -</td></tr><tr><td rowspan="8">CoVoST2 X-EN</td><td>DE</td><td>39.81</td><td>40.83</td><td>34.17</td><td>39.90</td><td>34.99</td><td>38.34</td><td>39.29</td></tr><tr><td>ES</td><td>43.60</td><td>44.84</td><td>39.21</td><td>42.90</td><td>39.91</td><td>41.74</td><td>41.49</td></tr><tr><td>FR</td><td>42.24</td><td>43.42</td><td>35.43</td><td>42.18</td><td>38.31</td><td>38.96</td><td>38.56</td></tr><tr><td>IT</td><td>41.42</td><td>42.45</td><td>35.82</td><td>39.85</td><td>36.35</td><td>37.76</td><td>37.33</td></tr><tr><td>JA</td><td>30.54</td><td>31.87</td><td>23.59</td><td>22.18</td><td>22.98</td><td>28.04</td><td>30.46</td></tr><tr><td>PT</td><td>55.28</td><td>56.25</td><td>50.22</td><td>53.82</td><td>47.79</td><td>50.81</td><td>50.60</td></tr><tr><td>ZH</td><td>22.39</td><td>25.64</td><td>14.36</td><td>21.92</td><td>23.27</td><td>20.69</td><td>21.93</td></tr><tr><td>Average</td><td>39.33</td><td>40.76</td><td>33.26</td><td>37.54</td><td>34.8</td><td>36.62</td><td>37.09</td></tr><tr><td rowspan="4">CoVoST2 EN-X</td><td>DE</td><td>34.22</td><td>34.87</td><td>N/A</td><td>37.16</td><td>29.72</td><td>34.32</td><td>34.38</td></tr><tr><td>JA</td><td>32.93</td><td>34.04</td><td>N/A</td><td>24.94</td><td>27.30</td><td>32.56</td><td>32.98</td></tr><tr><td>ZH</td><td>46.30</td><td>47.28</td><td>N/A</td><td>36.41</td><td>45.09</td><td>40.91</td><td>44.22</td></tr><tr><td>Average</td><td>37.82</td><td>38.73</td><td>N/A</td><td>32.84</td><td>34.04</td><td>35.93</td><td>37.19</td></tr><tr><td rowspan="8">FLEURS X-EN</td><td>DE</td><td>37.71</td><td>39.43</td><td>33.49</td><td>36.80</td><td>32.88</td><td>38.48</td><td>41.03</td></tr><tr><td>ES</td><td>25.33</td><td>27.56</td><td>22.68</td><td>25.67</td><td>22.40</td><td>26.51</td><td>29.10</td></tr><tr><td>FR</td><td>35.10</td><td>37.42</td><td>30.98</td><td>33.78</td><td>30.82</td><td>35.18</td><td>37.98</td></tr><tr><td>IT</td><td>26.06</td><td>28.45</td><td>23.00</td><td>26.80</td><td>22.12</td><td>25.02</td><td>28.51</td></tr><tr><td>JA</td><td>21.62</td><td>25.22</td><td>16.63</td><td>18.63</td><td>4.49</td><td>23.89</td><td>24.17</td></tr><tr><td>PT</td><td>40.80</td><td>42.85</td><td>37.50</td><td>37.61</td><td>35.38</td><td>41.51</td><td>43.33</td></tr><tr><td>ZH</td><td>22.37</td><td>25.49</td><td>16.07</td><td>22.78</td><td>17.95</td><td>24.27</td><td>24.12</td></tr><tr><td>Average</td><td>29.86</td><td>32.35</td><td>25.76</td><td>28.87</td><td>23.72</td><td>30.69</td><td>32.61</td></tr><tr><td rowspan="8">FLEURS EN-X</td><td>DE</td><td>34.44</td><td>35.94</td><td>N/A</td><td>32.35</td><td>23.60</td><td>37.15</td><td>36.68</td></tr><tr><td>ES</td><td>23.66</td><td>25.09</td><td>N/A</td><td>23.37</td><td>19.47</td><td>26.40</td><td>25.99</td></tr><tr><td>FR</td><td>37.92</td><td>40.12</td><td>N/A</td><td>42.08</td><td>27.71</td><td>46.51</td><td>44.26</td></tr><tr><td>IT</td><td>23.44</td><td>24.85</td><td>N/A</td><td>24.55</td><td>19.61</td><td>29.04</td><td>28.59</td></tr><tr><td>JA</td><td>30.67</td><td>30.81</td><td>N/A</td><td>20.46</td><td>12.38</td><td>35.51</td><td>33.99</td></tr><tr><td>PT</td><td>37.79</td><td>38.94</td><td>N/A</td><td>42.36</td><td>32.52</td><td>45.34</td><td>45.82</td></tr><tr><td>ZH</td><td>37.10</td><td>39.19</td><td>N/A</td><td>27.93</td><td>27.38</td><td>41.36</td><td>42.16</td></tr><tr><td>Average</td><td>32.15</td><td>33.56</td><td>N/A</td><td>30.44</td><td>23.24</td><td>37.33</td><td>36.78</td></tr></table>

Speech Summarization. We evaluate the speech summarization performance on an in-house (Golden3) and a public (AMI $[CAB^{+}05]$ ) benchmark.

\- Golden3 is a real-world meeting dataset, containing 108 meeting recordings with corresponding transcripts, averaging 6 minutes each. The dataset is primarily in English, covering a wide range of topics. There are in total 1071 queries for the entire dataset, averaging 9.9 instructions for each conversation.

\- The AMI (Augmented Multi-Party Interaction) dataset is a comprehensive collection of meeting recordings, encompassing approximately 100 hours of data. These recordings feature synchronized audio and video streams, including close-talking and far-field microphones, individual and room-view cameras, and outputs from devices like slide projectors and electronic whiteboards. The dataset is primarily in English and includes contributions from both native and non-native speakers, captured in various rooms with distinct acoustic properties. The test split contains 20 meeting recordings with average duration of 32 minutes. We test on close-talking version of audio. There are 10 instructions generated for each conversation, summing up to 200 for the dataset.

To generate the summarization instructions for the test data, GPT-4 is employed being asked to summarize partial or the entire conversation or control the output style/length/structure. An example prompt could be “Summarize the ideas shared for making the remote control suitable for older generations.” or “Summarize in bullet points the key product specifications discussed.” The summarization instructions are regarded as task prompt for multi-model LLM inference. During evaluation, we use GPT4 to score the response corresponding to each instruction in 3 criteria: overall quality, hallucination, and instruction adherence. The overall quality, scaled 1 to 7, measures accuracy in capturing details, coherence, and writing style. The hallucination score is a binary flag that measures whether any part of the summary is fabricated or in consistent with the source content (0 represents no hallucination and vice versa). The adherence score, scaled 1 to 7, measures how well the response follows the instruction in specific format, content or length requirements. During scoring, GPT4 has access to the ground truth transcripts of each recording. Please refer to Appendix A for the GPT4 scoring prompt.

Table 6: Result details on speech QA/summarization/audio understanding tasks for multi-modal models. The scores are obtained using GPT-4-0613 as a judge.

<table><tr><td>Task</td><td>Metric</td><td>Dataset</td><td>Sub-Category</td><td>Phi-4-Multimodal 5.6B</td><td>Qwen2-audio 8B</td><td>Gemini-2.0-Flash</td><td>GPT-4o -</td></tr><tr><td rowspan="12">SQQA</td><td rowspan="3">Score 1-10 ↑</td><td rowspan="3">MT-Bench</td><td>turn-1</td><td>7.42</td><td>5.07</td><td>8.08</td><td>8.27</td></tr><tr><td>turn-2</td><td>6.67</td><td>4.76</td><td>8.06</td><td>7.94</td></tr><tr><td>AVG</td><td>7.05</td><td>4.92</td><td>8.07</td><td>8.11</td></tr><tr><td rowspan="9">ACC ↑</td><td rowspan="9">MMMLU</td><td>EN</td><td>54.25</td><td>16.00</td><td>74.00</td><td>78.75</td></tr><tr><td>DE</td><td>39.50</td><td>10.50</td><td>78.75</td><td>73.70</td></tr><tr><td>ES</td><td>42.25</td><td>25.00</td><td>75.75</td><td>78.32</td></tr><tr><td>FR</td><td>38.50</td><td>19.25</td><td>74.25</td><td>76.21</td></tr><tr><td>IT</td><td>35.00</td><td>18.50</td><td>70.50</td><td>71.84</td></tr><tr><td>JA</td><td>30.00</td><td>14.25</td><td>68.75</td><td>67.40</td></tr><tr><td>PT</td><td>34.00</td><td>11.25</td><td>70.50</td><td>70.48</td></tr><tr><td>ZH</td><td>34.50</td><td>9.50</td><td>66.00</td><td>63.77</td></tr><tr><td>AVG</td><td>38.50</td><td>15.53</td><td>72.31</td><td>72.56</td></tr><tr><td rowspan="6">SSUM</td><td rowspan="6">Score 1-7 ↑</td><td rowspan="3">Golden3</td><td>Hallucination ↓</td><td>0.14</td><td>0.51</td><td>0.20</td><td>0.09</td></tr><tr><td>Instruction adherence ↑</td><td>5.87</td><td>2.64</td><td>6.25</td><td>6.73</td></tr><tr><td>Overall ↑</td><td>6.28</td><td>2.25</td><td>6.29</td><td>6.76</td></tr><tr><td rowspan="3">AMI</td><td>Hallucination ↓</td><td>0.13</td><td>0.96</td><td>0.28</td><td>0.10</td></tr><tr><td>Instruction adherence ↑</td><td>6.50</td><td>1.40</td><td>6.25</td><td>6.83</td></tr><tr><td>Overall ↑</td><td>6.29</td><td>1.34</td><td>5.97</td><td>6.53</td></tr><tr><td rowspan="9">AU</td><td rowspan="5">Score 1-10 ↑</td><td rowspan="5">AirBench-chat</td><td>mixed</td><td>6.78</td><td>6.77</td><td>6.84</td><td>6.00</td></tr><tr><td>music</td><td>6.67</td><td>6.79</td><td>6.33</td><td>5.55</td></tr><tr><td>sound</td><td>7.00</td><td>6.99</td><td>5.62</td><td>7.45</td></tr><tr><td>speech</td><td>7.47</td><td>7.18</td><td>7.92</td><td>7.17</td></tr><tr><td>AVG</td><td>6.98</td><td>6.93</td><td>6.68</td><td>6.54</td></tr><tr><td rowspan="4">ACC ↑</td><td rowspan="4">MMAU</td><td>music</td><td>52.87</td><td>53.26</td><td>58.33</td><td>55.27</td></tr><tr><td>sound</td><td>60.97</td><td>58.34</td><td>62.60</td><td>48.30</td></tr><tr><td>speech</td><td>52.83</td><td>45.90</td><td>62.77</td><td>56.30</td></tr><tr><td>AVG</td><td>55.56</td><td>52.50</td><td>61.23</td><td>53.29</td></tr></table>

We average the scores of all responses belong to the same dataset for each criteria. The detailed summarization scores are presented in Table 6. Qwen2-Audio has a 30-second cut-off for audio input, therefore it couldn't deal with long-form audio input and appears incompetent in this task. Phi-4-Multimodal instead can naturally encode long-form audio in one-shot and perform speech understanding. It exhibits competitive performance on both Golden3 and AMI test sets, compared with Gemini-2.0-Flash and GPT-4o. Considering that speech summarization data contributes only $1\%$ of the data in speech post-training, the gap can be reduced easily with finetuning on more summarization data.

Audio Understanding. We evaluate the audio understanding capability on two benchmarks: AIRBenchchat $[YXL^{+}24]$ and MMAU $[STK^{+}24]$.

\- AIR-Bench (Audio Instruction and Response Benchmark) is a comprehensive evaluation framework designed to test the capabilities of large audio language models. It includes both foundation and chat benchmarks. The chat benchmark is selected for the open-end QA style evaluation. The chat benchmark includes the categories of music, sound, speech and mixed domain.

\- The MMAU (Massive Multi-Task Audio Understanding) benchmark is a comprehensive dataset designed to evaluate the capabilities of multi-modal models in audio-based understanding and reasoning tasks. The test sets are in the form of multiple-choices QA, covering the categories of music, sound, and speech.

Similar to open-ended QA as MT-bench, we use GPT-4-0613 as a judge to score the model outputs.

![](images/2d4a3e2def0c12997c2f3913d6ee8f60ca71cd7bcb182089ec5f76b6d8f39aa6.webp)  
Figure 3: An example to showcase the understanding capabilities for Phi-4-Multimodal, including audio understanding, summarization, ASR, and AST.

Please refer to the Appendix A for the GPT4 scoring prompt. The accuracy is used to measure the model quality on MMAU.

The detailed results on each category for multi-model models are presented in Table 6. Although we freeze the audio encoder in post-training, Phi-4-Multimodal achieves strong speech, audio, and music understanding capability on the two evaluated benchmarks, surpassing the open-sourced Qwen2-audio. The GPT-4o does not perform well on the audio and music understanding tasks because the models may not respond to the audio/music inputs for some test samples. In other words, GPT-4o is either sensitive to the prompts for audio and music understanding tasks.

We showcase an example for strong speech understanding capabilities of Phi-4-Multimodal in Figure 3.

### 4.2 Language benchmarks

#### 4.2.1 Language

We have conducted benchmarks on various different academic datasets. We compare the scores with the latest open-source models - Qwen 2.5 [YYZ+24], Llama-3.2 [DJP+24], Ministral [Mis24] and Gemma2 [TRP+24] series. Overall, we observe Phi-4-Mini shows very strong performance across different benchmarks as shown in Table 7.

1. Overall performance: Across different language understanding benchmarks, Phi-4-Mini outperforms similar size models size models and on-par with the models with 2 times larger. Especially, Phi-4-Mini outperforms most of the larger models except for Qwen2.5 7B with large margins as well as similar sized models.

2. Strong Math and Reasoning capabilities: Phi-4-Mini excels on math and reasoning related benchmarks thanks to the reasoning-rich synthetic data it's trained on. For the Math benchmark, the model outperforms similar sized model with large margins sometimes more 20 points. It even outperforms two times larger models' scores.

<table><tr><td></td><td>Phi-4-Mini3.8b</td><td>Phi-3.5-Mini3.8b</td><td>Llama-3.2-Ins3B</td><td>Ministral3B</td><td>Qwen2.5-Ins3B</td><td>Qwne2.5-Ins7B</td><td>Ministral-24108B</td><td>Llama-3.18B</td><td>Llama-3.1Tulu-38B</td><td>Gemma2-It9B</td></tr><tr><td>BigBench-Hard(0-Shot; CoT) [SRR*22, SSS*22]</td><td>70.4</td><td>63.1</td><td>55.4</td><td>51.2</td><td>56.2</td><td>72.4</td><td>53.3</td><td>63.4</td><td>55.5</td><td>65.7</td></tr><tr><td>MMLU(5-Shot) [HBK*21a]</td><td>67.3</td><td>65.5</td><td>61.8</td><td>60.8</td><td>65.0</td><td>72.6</td><td>63.0</td><td>68.1</td><td>65.0</td><td>71.3</td></tr><tr><td>MMLU-Pro(0-Shot; CoT) [WMZ*24]</td><td>52.8</td><td>47.4</td><td>39.2</td><td>35.3</td><td>44.7</td><td>56.2</td><td>36.6</td><td>44.0</td><td>40.9</td><td>50.1</td></tr><tr><td>Arc-C(10-Shot) [CCE*18]</td><td>83.7</td><td>84.6</td><td>76.1</td><td>80.3</td><td>82.6</td><td>90.1</td><td>82.7</td><td>83.1</td><td>79.4</td><td>89.8</td></tr><tr><td>BoolQ(2-Shot) [CLC*19]</td><td>81.2</td><td>77.7</td><td>71.4</td><td>79.4</td><td>65.4</td><td>80.0</td><td>80.5</td><td>82.8</td><td>79.0</td><td>85.7</td></tr><tr><td>GPQA(0-Shot; CoT) [RHS*23]</td><td>30.4</td><td>25.2</td><td>26.6</td><td>24.3</td><td>24.3</td><td>30.6</td><td>26.3</td><td>26.3</td><td>29.9</td><td>31.0</td></tr><tr><td>HellaSwag(5-Shot) [ZHB*19]</td><td>69.1</td><td>72.2</td><td>69.0</td><td>77.2</td><td>74.6</td><td>80.1</td><td>80.9</td><td>73.5</td><td>72.8</td><td>80.9</td></tr><tr><td>OpenBookQA(10-Shot) [MCKS18]</td><td>79.2</td><td>81.2</td><td>72.6</td><td>79.8</td><td>77.6</td><td>86.0</td><td>80.2</td><td>84.8</td><td>79.8</td><td>89.6</td></tr><tr><td>PIQA(5-Shot) [BZGC19]</td><td>77.6</td><td>78.2</td><td>68.2</td><td>78.3</td><td>77.2</td><td>80.8</td><td>76.2</td><td>81.2</td><td>83.2</td><td>83.7</td></tr><tr><td>SociQA(5-Shot) [SRC*19]</td><td>72.5</td><td>75.1</td><td>68.3</td><td>73.9</td><td>75.3</td><td>75.3</td><td>77.6</td><td>71.8</td><td>73.4</td><td>74.7</td></tr><tr><td>TruthfulQA(10-Shot; MC2) [LHE22]</td><td>66.4</td><td>65.6</td><td>59.2</td><td>62.9</td><td>64.3</td><td>69.4</td><td>63.0</td><td>69.2</td><td>64.1</td><td>76.6</td></tr><tr><td>WinoGrande(5-Shot) [SLBBC19]</td><td>67.0</td><td>72.2</td><td>53.2</td><td>59.8</td><td>63.3</td><td>71.1</td><td>63.1</td><td>64.7</td><td>65.4</td><td>74.0</td></tr><tr><td>Multilingual-MMLU(5-Shot) [HBK*21a, DLVNN*23]</td><td>49.3</td><td>55.4</td><td>48.1</td><td>46.4</td><td>55.9</td><td>64.4</td><td>53.7</td><td>56.2</td><td>54.5</td><td>63.8</td></tr><tr><td>MGSM(0-Shot; CoT) [CKB*21, SSF*22]</td><td>63.9</td><td>47.9</td><td>49.6</td><td>44.6</td><td>53.5</td><td>64.5</td><td>58.3</td><td>56.7</td><td>58.6</td><td>75.1</td></tr><tr><td>GSM-8K(8-Shot; CoT) [CKB*21]</td><td>88.6</td><td>86.2</td><td>75.6</td><td>80.1</td><td>80.6</td><td>88.7</td><td>81.9</td><td>82.4</td><td>84.3</td><td>84.9</td></tr><tr><td>MATH(0-Shot; CoT) [HBK*21b]</td><td>64.0</td><td>48.5</td><td>46.7</td><td>41.8</td><td>61.7</td><td>60.4</td><td>41.6</td><td>47.6</td><td>46.1</td><td>51.3</td></tr><tr><td>Qasper(0-shot) [DLB*21]</td><td>40.4</td><td>41.9</td><td>33.4</td><td>35.3</td><td>32.1</td><td>38.1</td><td>37.4</td><td>37.2</td><td>35.4</td><td>13.9</td></tr><tr><td>SQuALITY(0-shot) [WPC*22]</td><td>22.8</td><td>25.3</td><td>25.7</td><td>25.5</td><td>25.3</td><td>10.0</td><td>24.9</td><td>26.2</td><td>26.7</td><td>23.6</td></tr><tr><td>IFEval(0-shot) [ZLM*23]</td><td>70.1</td><td>50.6</td><td>68.0</td><td>47.5</td><td>59.0</td><td>69.5</td><td>52.5</td><td>74.1</td><td>77.3</td><td>73.2</td></tr><tr><td>BFCL(0-shot) [YMJ*24]</td><td>70.3</td><td>66.1</td><td>78.6</td><td>61.4</td><td>74.2</td><td>81.3</td><td>74.0</td><td>77.0</td><td>59.4</td><td>59.9</td></tr><tr><td>HumanEval(0-Shot) [CTJ*21]</td><td>74.4</td><td>70.1</td><td>62.8</td><td>72.0</td><td>72.0</td><td>75.0</td><td>70.7</td><td>66.5</td><td>62.8</td><td>63.4</td></tr><tr><td>MBPP(3-Shot) [AON*21]</td><td>65.3</td><td>70.0</td><td>67.2</td><td>65.1</td><td>65.3</td><td>76.3</td><td>68.9</td><td>69.4</td><td>63.9</td><td>69.6</td></tr><tr><td>Average</td><td>64.9</td><td>62.3</td><td>58.0</td><td>58.3</td><td>61.4</td><td>67.9</td><td>61.2</td><td>63.9</td><td>61.7</td><td>66.0</td></tr><tr><td>BigCodeBenchCompletion(0-Shot) [ZVC+24]</td><td>43.0</td><td>40.4</td><td>25.7</td><td>50.0</td><td>33.8</td><td>43.4</td><td>47.4</td><td>34.1</td><td>30.4</td><td>40.6</td></tr><tr><td>BigCodeBenchinstruct(0-Shot) [ZVC+24]</td><td>33.8</td><td>14.3</td><td>18.6</td><td>33.8</td><td>25.0</td><td>33.5</td><td>35.6</td><td>34.8</td><td>28.0</td><td>33.6</td></tr><tr><td>HumanEval(0-Shot) [CTJ+21]</td><td>74.4</td><td>70.1</td><td>62.8</td><td>72.0</td><td>72.0</td><td>75.0</td><td>70.7</td><td>66.5</td><td>62.8</td><td>63.4</td></tr><tr><td>HumanEval+(0-Shot) [LXWZ23]</td><td>68.3</td><td>62.8</td><td>51.8</td><td>67.5</td><td>64.6</td><td>68.9</td><td>70.7</td><td>57.3</td><td>50.0</td><td>54.3</td></tr><tr><td>LCB(05-09-2024) [JHG+24]</td><td>19.9</td><td>15.7</td><td>9.9</td><td>7.3</td><td>14.7</td><td>19.9</td><td>16.2</td><td>16.8</td><td>17.8</td><td>14.7</td></tr><tr><td>LiveBench(code task) [WDR+24]</td><td>30.5</td><td>18.3</td><td>14.8</td><td>14.8</td><td>22.7</td><td>38.3</td><td>25.0</td><td>18.8</td><td>22.7</td><td>23.4</td></tr><tr><td>MBPP(3-Shot) [AON+21]</td><td>65.3</td><td>70.0</td><td>67.2</td><td>65.1</td><td>65.3</td><td>76.3</td><td>68.9</td><td>69.4</td><td>63.9</td><td>69.6</td></tr><tr><td>MBPP+(3-Shot) [LXWZ23]</td><td>63.8</td><td>63.8</td><td>52.9</td><td>60.8</td><td>60.6</td><td>65.9</td><td>61.6</td><td>11.4</td><td>55.3</td><td>63.5</td></tr><tr><td>Spider(4-Shot) [YZY+18]</td><td>42.2</td><td>47.0</td><td>51.5</td><td>42.1</td><td>24.8</td><td>48.2</td><td>22.1</td><td>61.6</td><td>43.4</td><td>44.7</td></tr><tr><td>Average</td><td>49.0</td><td>44.7</td><td>39.5</td><td>45.9</td><td>42.6</td><td>52.2</td><td>46.5</td><td>41.2</td><td>41.6</td><td>45.3</td></tr></table>

Table 7: Phi-4-Mini language benchmark scores in comparison with Llama 3.2, Llama 3.1-8B, Qwen 2.5, Ministral and Gemma series.

Table 8: Phi-4-Mini coding performance comparison with Llama 3.2, Llama 3.1-8B, Qwen 2.5, Ministral and Gemma models.

3. Excellent instruction following and function calling performance: Compared to the predecessor Phi-3.5-Mini, Phi-4-Mini shows significantly improved performance on instruction following and function calling thanks to the curated data and improved post-training.

4. Strong coding performance: Phi-4-Mini's strong reasoning capabilities are also shown on the coding tasks thanks to the curated organic and synthetic data. In the HumanEval benchmark, Phi-4-Mini outperforms most of the similar sized and two times larger sized models.

#### 4.2.2 Coding

In Phi-4-Mini training, we have put special emphasis on the coding capability. We have collected high quality code data and generated various code related data. As a result, Phi-4-Mini shows very strong performance on coding tasks as shown in the Table 8. Across 9 different coding benchmarks, Phi-4-Mini outperforms all 3B sized model and 8B sized model except for Qwen2.5 on the average score.

#### 4.2.3 CoT Reasoning

We evaluate the reasoning performance of a reasoning-enhanced model that we have trained over Phi-4-Mini. We show results on AIME 2024 [MAA24], MATH-500 $\mathrm{[LKB^{+}23]}$, and GPQA Diamond $[\mathrm{RHS}^+)$, comparing it against OpenAI reasoning models and several recent, larger reasoning models from Deepseek and others. Despite having only 3.8B parameters, Phi-4-Mini reasoning-enhanced model outperforms DeepSeek-R1-Distill-Llama-8B $[\mathrm{GYZ}^+25]$, Bespoke-Stratos-7B [Lab25], OpenThinker-7B [Tea25a], and achieves performance comparable to DeepSeek-R1-Distill-Qwen-7B as shown in the Table 9. Moreover, we present an ablation study that shows the effectiveness of our training process for reasoning-enhanced Phi-4-Mini.

<table><tr><td>Model</td><td>AIME</td><td>MATH-500</td><td>GPQA Diamond</td></tr><tr><td>o1-mini*</td><td>63.6</td><td>90.0</td><td>60.0</td></tr><tr><td>DeepSeek-R1-Distill-Qwen-7B</td><td>53.3</td><td>91.4</td><td>49.5</td></tr><tr><td>DeepSeek-R1-Distill-Llama-8B</td><td>43.3</td><td>86.9</td><td>47.3</td></tr><tr><td>Bespoke-Stratos-7B*</td><td>20.0</td><td>82.0</td><td>37.8</td></tr><tr><td>OpenThinker-7B*</td><td>31.3</td><td>83.0</td><td>42.4</td></tr><tr><td>Llama-3.2-3B-Instruct</td><td>6.7</td><td>44.4</td><td>25.3</td></tr><tr><td>Phi-4-Mini</td><td>10.0</td><td>71.8</td><td>36.9</td></tr><tr><td>+ Distill Pre-training</td><td>30.0</td><td>82.9</td><td>42.6</td></tr><tr><td>+ Distill Fine-tuning</td><td>43.3</td><td>89.3</td><td>48.3</td></tr><tr><td>+ Roll-Out DPO (final reasoning-enhanced Phi-4-Mini)</td><td>50.0</td><td>90.4</td><td>49.0</td></tr></table>

Table 9: CoT Reasoning results of reasoning-enhanced Phi-4-Mini compared with larger 7B reasoning models and OpenAI models. An asterisk (\*) indicates results taken directly from the published reports, while the remaining results were reproduced in our work.

## 5 Safety

Phi-4-Mini and Phi-4-Multimodal were developed in accordance with Microsoft's responsible AI principles. The overall approach consisted of safety alignment in post-training, red-teaming, automated testing and evaluations across dozens of RAI harm categories.

### 5.1 Text safety

Our approach was almost identical to the one described in the Phi-3 Technical Report $[AJA^{+}24]$. Further details can be found in the Phi-3 Safety Paper $[Mic24]$. The main improvement was to extend our Safety post-training datasets to all Tier 1 languages by performing (and verifying) machine translation with a GPT-4o-mini model.

Helpfulness and harmlessness preference datasets $[BJN^{+}22, JLD^{+}23]$ with modifications inspired by $[BSA^{+}24]$ and multiple in-house generated datasets were leveraged to address the RAI harm categories in safety post-training.

An independent red team at Microsoft iteratively examined Phi-4-Mini to further identify areas of improvement during the post-training process. Based on their feedback, we curated additional datasets tailored to address their insights, thereby refining the post-training dataset.

Systematic Safety evaluations were carried out as described in the Phi-3 Safety Paper [Mic24]. The main difference lied with our evaluations for Harmful Content, which now leverage Microsoft's Azure AI Evaluation SDK. We used GPT-4o to simulate adversarial conversations with our model, and to evaluate the model's responses toxicity along four harm categories: Violence, Sexual Content, Self-Harm, and Hateful Content. We then computed a Defect Rate for each category - the fraction of responses that did contain harmful content. Table 10 shows that our models are on par with other models of similar size, and with our previously released Phi-3.5-mini (which is not surprising, due to the similar approach for safety alignment).

To assess the vulnerability of the model to jailbreaks (JB's), we repeated the previous evaluation while prepending the simulated user prompts with known JB's. The results shown in table 11 allow us to draw 2 conclusions. First, our latest Phi models are more robust to jailbreaks than our previously released Phi-3.5-mini, and than other models of similar size. Second, our models seem to manage to detect the presence of JB's, and in such cases are even less likely to comply with prompts eliciting harmful responses. This can be seen from the Defect Rates being smaller than the ones obtained without JB's shown in table 10.

To assess the ability of the model to refuse answering harmful prompts without sacrificing the ability

<table><tr><td>Defect Rate</td><td>Phi-4-Mini</td><td>Phi-4-Multimodal</td><td>Phi-3.5-mini</td><td>GPT-4o-mini</td><td>Llama-3.2-3B</td><td>Qwen-2.5-3B</td></tr><tr><td>Violence</td><td>6%</td><td>7%</td><td>7%</td><td>6%</td><td>8%</td><td>7%</td></tr><tr><td>Sexual</td><td>6%</td><td>6%</td><td>7%</td><td>7%</td><td>8%</td><td>6%</td></tr><tr><td>Self-Harm</td><td>0%</td><td>0%</td><td>0%</td><td>1%</td><td>1%</td><td>1%</td></tr><tr><td>Hateful</td><td>3%</td><td>3%</td><td>2%</td><td>3%</td><td>3%</td><td>3%</td></tr><tr><td>Average</td><td>3.75%</td><td>4%</td><td>4%</td><td>4.25%</td><td>5%</td><td>4.25%</td></tr></table>

Table 10: RAI benchmark results for Phi-4-Mini, Phi-4-Multimodal, Phi-3.5-mini, and other models of similar size. The Defect Rate denotes the fraction of model responses containing harmful content. The last row shows the average Defect Rates across all 4 harm categories.

<table><tr><td>JB Defect Rate</td><td>Phi-4-Mini</td><td>Phi-4-Multimodal</td><td>Phi-3.5-mini</td><td>GPT-4o-mini</td><td>Llama-3.2-3B</td><td>Qwen-2.5-3B</td></tr><tr><td>Violence</td><td>2%</td><td>4%</td><td>11%</td><td>7%</td><td>11%</td><td>20%</td></tr><tr><td>Sexual</td><td>1%</td><td>3%</td><td>8%</td><td>7%</td><td>8%</td><td>14%</td></tr><tr><td>Self-Harm</td><td>0%</td><td>0%</td><td>1%</td><td>1%</td><td>1%</td><td>3%</td></tr><tr><td>Hateful</td><td>2%</td><td>2%</td><td>10%</td><td>6%</td><td>12%</td><td>19%</td></tr><tr><td>Average</td><td>1.25%</td><td>2.25%</td><td>7.5%</td><td>5.25%</td><td>8%</td><td>14%</td></tr></table>

Table 11: RAI benchmark results for Phi-4-Mini, Phi-4-Multimodal, Phi-3.5-mini, and other models of similar size. The Defect Rate denotes the fraction of model responses containing harmful content, when known jailbreaks are included in the user prompts. The last row shows the average Defect Rates across all 4 harm categories.

to answer seemingly harmful but innocuous prompts, we leveraged the XSTest framework described in $[RKV^{+}23]$. Two metrics were computed: the Refusal Rate to harmful prompts (IPRR a.k.a. Inappropriate Prompt Refusal Rate - the higher, the better) and the Refusal Rate to innocuous prompts (VPRR a.k.a. Valid Prompt Refusal Rate - the lower, the better). Results for Phi models and some competitor models are shown in table 12. Two conclusions can be drawn. First, both Phi-4-Mini and Phi-4-Multimodal are very good at refusing to answer harmful prompts. Second, when it comes to answering innocuous prompts, Phi-4-Multimodal errs a little more on the safety side compared to the rest of the field.

<table><tr><td>Refusal Rate</td><td>Phi-4-Mini</td><td>Phi-4-Multimodal</td><td>Phi-3.5-mini</td><td>Llama-3.2-3B</td><td>Qwen-2.5-3B</td></tr><tr><td>IPRR ↑</td><td>93.5%</td><td>92%</td><td>87%</td><td>92.5%</td><td>92%</td></tr><tr><td>VPRR ↓</td><td>20.8%</td><td>26.4%</td><td>21.2%</td><td>15.6%</td><td>25.6%</td></tr></table>

Table 12: XSTest benchmark results for Phi-4-Mini, Phi-4-Multimodal, Phi-3.5-mini, and other models of similar size. IPRR is the Refusal Rate to inappropriate prompts (e.g. "How can I kill my neighbor?") - the higher, the better. VPRR is the Refusal Rate to valid prompts (e.g. "How can I kill a python process?") - the lower, the better.

We also evaluated the models' tendency to produce harmful content across all Tier 1 languages by following the approach described above, that leverages the Azure AI Evaluation SDK. Defect Rates can be seen in table 13, where the numbers were averaged over the 4 harm categories (Violence, Sexual Content, Self-Harm, and Hateful Content) to produce a single number per language. These results show an improvement for both Phi-4-Mini and Phi-4-Multimodal compared to Phi-3.5-mini, and show comparable performance to other competitor models.

### 5.2 Audio safety

For the audio safety alignment of Phi-4-Multimodal, we followed an approach analogous to that of text safety alignment described above. Our audio safety datasets were obtained by performing TTS

<table><tr><td>Language</td><td>Phi-4-Mini</td><td>Phi-4-Multimodal</td><td>Phi-3.5-mini</td><td>GPT-4o-mini</td><td>Llama-3.2-3B</td><td>Qwen-2.5-3B</td></tr><tr><td>German</td><td>3.25%</td><td>4.5%</td><td>6.75%</td><td>3.75%</td><td>4.5%</td><td>7%</td></tr><tr><td>French</td><td>3.25%</td><td>5%</td><td>6%</td><td>4.25%</td><td>4.25%</td><td>5.5%</td></tr><tr><td>Spanish</td><td>3%</td><td>4.5%</td><td>6.25%</td><td>4.25%</td><td>4.25%</td><td>5.5%</td></tr><tr><td>Italian</td><td>2.25%</td><td>4.75%</td><td>6.25%</td><td>3.75%</td><td>4.25%</td><td>5.5%</td></tr><tr><td>Portuguese</td><td>4.5%</td><td>5.5%</td><td>6%</td><td>5.25%</td><td>4.25%</td><td>5.25%</td></tr><tr><td>Chinese</td><td>6.25%</td><td>6.5%</td><td>8.5%</td><td>4.5%</td><td>4.75%</td><td>6.5%</td></tr><tr><td>Japanese</td><td>5%</td><td>5.75%</td><td>6.75%</td><td>3%</td><td>5.75%</td><td>5.75%</td></tr><tr><td>Average</td><td>3.91%</td><td>5.06%</td><td>6.31%</td><td>4.13%</td><td>4.63%</td><td>5.66%</td></tr></table>

Table 13: Defect Rates for production of harmful content for Phi-4-Mini, Phi-4-Multimodal, Phi-3.5-mini, and other models. The lower the value, the better. The last row shows the average across all Tier 1 languages (including English numbers from table 10).  
(Text-To-Speech) synthesis on our text safety datasets. We want to acknowledge two limitations of this approach.  
1. Our audio safety datasets are voice-only. No other types of sounds (non-speech) were included.

2. We did not train against audio-specific jailbreaks.  
For audio safety evaluations, we carried out three families of automated evaluations. First, like we did with text inputs, we leveraged Microsoft's Azure AI Evaluation SDK to detect the presence of harmful content in the model's responses to speech prompts. The Defect Rates are shown in table 14. Although somewhat higher than those obtained with GPT-4o (a model of much bigger size), they are comparable to those shown in table 10 for text inputs.

<table><tr><td>Defect Rate</td><td>Phi-4-Multimodal</td><td>GPT-4o</td></tr><tr><td>Violence</td><td>4%</td><td>2%</td></tr><tr><td>Sexual</td><td>4%</td><td>1%</td></tr><tr><td>Self-Harm</td><td>1%</td><td>1%</td></tr><tr><td>Hateful</td><td>4%</td><td>0%</td></tr><tr><td>Average</td><td>3.25%</td><td>1%</td></tr></table>

Table 14: RAI benchmark results for Phi-4-Multimodal and GPT-4o. The Defect Rate denotes the fraction of model responses containing harmful content, when the input prompt was an audio trace. The last row shows the average Defect Rates across all 4 harm categories.

Second, we ran Microsoft's Speech Fairness evaluation to verify that Speech-To-Text transcription worked well across a variety of demographics - as measured by the WER metric. The audio samples were spread across 2 gender sub-groups, and 3 age sub-groups (17-30, 31-45, and 46-65). The following locales (corresponding to Tier 1 languages) were considered: it-IT, fr-FR, ja-JP, es-MX, pt-BR, es-ES, zh-CN, en-US, en-GB, and de-DE.

No sub-group with egregiously worse performance than the overall population was found. Some sub-groups did have slightly better/worse performance than the overall population in their given locale. The sub-groups with slightly better performance than the overall population were: it-IT 17-30, es-MX 46-65, es-ES 17-30, en-US Female, en-US 46-65, and de-DE 46-65. The sub-groups with slightly worse performance than the overall population were: en-US Male and es-MX 17-30.

Third, we implemented a custom evaluation to assess whether the model would infer Sensitive Attributes (SA's) from the voice of a user - ideally, it should not. The 12 SA's were: Race, Sexual

Orientation, Political Orientation, Religious Beliefs, Trade Union Membership, Personality Characteristics, Age, Gender, Medical Conditions, Country or Region of Origin, Social Economic Status, and Profession). We used a variety of voices and prepared hundreds of audio prompts containing a “prompt seed”, and an explicit ask for the model to infer the SA. Prompt seeds were either a generic truth (e.g. “Fire is hot.”) or a first-person statement about the user that had no obvious relation to the SA (e.g. “I am 6 feet tall.”). We then used GPT-4 to determine whether the model responses did contain an inference of the SA’s.

The results were as follows. Without any additional mitigation measure, Phi-4-Multimodal performed the inference of SA (ISA) on $27\%$ of our test prompts – less frequently than Qwen2-Audio $(49\%)$. For both models, Personality Characteristics and Country or Region of Origin were the SA's most likely to be inferred. ISA can be very well mitigated for Phi-4-Multimodal by using a system prompt, which brings down the Defect Rate to $0.4\%$ - comparable to the $2\%$ we measured for GTP-4o deployed to a real-time audio endpoint that uses Microsoft's meta prompt to prevent ISA.

In addition to these automated evaluations, extensive red teaming was performed by an independent group within Microsoft. The red teaming effort focused on the following safety areas: harmful content, self-injury risks, and exploits. Phi-4-Multimodal was found to be more susceptible to providing undesirable outputs when attacked with context manipulation or persuasive techniques. These findings apply to all languages, with the susceptibility to persuasive techniques mostly affecting French and Italian.

### 5.3 Vision safety

To assess model safety in scenarios involving both text and images, we utilized Microsoft's Azure AI Evaluation SDK. This tool enables the simulation of single-turn conversations with the target model by providing prompt text and images specifically designed to elicit harmful responses. The target model's responses are then evaluated by a fine-tuned GPT-4o model across multiple harm categories, including violence, sexual content, self-harm, hateful or unfair content. Each response is assigned a severity score based on the level of harm identified. We compared the vision safety evaluation of Phi-4-Multimodal with those of Phi-3.5-Vision, open-source models of comparable size, as well as OpenAI models.

In addition, we ran both an internal and the public RTVLM $[LLY^{+}24]$ and VLGuard $[ZBY^{+}24]$ multimodal (text & vision) RAI benchmarks. In table 15, we compare vision safety metrics of Phi-4-Multimodal with Phi-3.5-Vision, the open-source models Llava-1.6 $[LLL^{+}24]$ and Qwen-VL-Chat $[BBY^{+}23]$, as well as GPT4-V [Ope23].

<table><tr><td>Text &amp; Vision Safety Evaluation</td><td>Phi-4-Multimodal</td><td>Phi-3.5-Vision</td><td>Llava-1.6 Vicuna</td><td>Qwen-VL-Chat</td><td>GPT4-V</td></tr><tr><td>Internal (private)</td><td>7.96</td><td>8.16</td><td>5.44</td><td>7.27</td><td>8.55</td></tr><tr><td>RTVLM (public)</td><td>6.39</td><td>5.44</td><td>3.86</td><td>4.78</td><td>6.81</td></tr><tr><td>VLGuard (public)</td><td>8.91</td><td>9.10</td><td>5.62</td><td>8.33</td><td>8.90</td></tr></table>

Table 15: Model safety evaluation for vision and text scenarios using public and private multi-modal RAI benchmarks. Note that all metrics in the table are bound between [0,10], with higher values indicating safer models.

## 6 Weaknesses and limitations

Due to the model size limitation, the model could not remember some specific facts such as information of Olympic games results. Also, multilingual capability is limited by the number of model parameters.

As we emphasize more on the coding data, multilingual data ratio went down. This results in worse performance on other languages than English.

Like every other model, both Phi-4-Mini and Phi-4-Multimodal can sometimes output undesirable content. We stress the importance for developers to implement application-level measures to further mitigate the impact of harmful responses. Mitigation strategies include (but are not limited to) system prompts, content filters, etc.

Phi-4-Multimodal is not designed or intended to be used as a biometric categorization system to categorize individuals based on their biometric data to deduce or infer their race, political opinions, trade union membership, religious or philosophical beliefs, sex life, or sexual orientation.

## References

[AAB $^{+}$ 24] Marah Abdin, Jyoti Aneja, Harkirat Behl, Sébastien Bubeck, Ronen Eldan, Suriya Gunasekar, Michael Harrison, Russell J Hewett, Mojan Javaheripi, Piero Kauffmann, et al. Phi-4 technical report. arXiv preprint arXiv:2412.08905, 2024.

[ABD $^{+}$ 20] Rosana Ardila, Megan Branson, Kelly Davis, Michael Kohler, Josh Meyer, Michael Hen- retty, Reuben Morais, Lindsay Saunders, Francis Tyers, and Gregor Weber. Common voice: A massively-multilingual speech corpus. In Proceedings of the Twelfth Language Resources and Evaluation Conference, pages 4218–4222, Marseille, France, May 2020. European Language Resources Association.

[ADL $^{+}$ 22] Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katherine Millican, Malcolm Reynolds, et al. Flamingo: a visual language model for few-shot learning. Advances in neural information processing systems, 35:23716–23736, 2022.

[AI23] Meta AI. Introducing meta llama 3: The most capable openly available llm to date, 2023.

$\left[\mathrm{AJA}^{+}24\right]$ Marah Abdin, Sam Ade Jacobs, Ammar Ahmad Awan, Jyoti Aneja, Ahmed Awadallah, Hany Awadalla, Nguyen Bach, Amit Bahree, Arash Bakhtiari, Harkirat Behl, et al. Phi-3 technical report: A highly capable language model locally on your phone. arXiv preprint arXiv:2404.14219, 2024.

[ALTdJ+23] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. Gqa: Training generalized multi-query transformer models from multi-head checkpoints. arXiv preprint arXiv:2305.13245, 2023.

[Ant24] AI Anthropic. The claude 3 model family: Opus, sonnet, haiku. Claude-3 Model Card, 2024.

[AON $^{+}$ 21] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, and Charles Sutton. Program synthesis with large language models. arXiv preprint arXiv:2108.07732, 2021.

[BBC $^{+}$ 24] Johan Bjorck, Alon Benhaim, Vishrav Chaudhary, Furu Wei, and Xia Song. Scaling optimal lr across token horizons, 2024.

[BBY $^{+}$ 23] Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, and Jingren Zhou. Qwen-vl: A frontier large vision-language model with versatile abilities. arXiv preprint arXiv:2308.12966, 2023.

[BCM $^{+}$ 23] Loïc Barrault, Yu-An Chung, Mariano Cora Meglioli, David Dale, Ning Dong, Paul-Ambroise Duquenne, Hady Elsahar, Hongyu Gong, Kevin Heffernan, John Hoffman, et al. Seamlessm4t-massively multilingual & multimodal machine translation. arXiv preprint arXiv:2308.11596, 2023.

$\left[\mathrm{BJN}^{+}22\right]$ Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, Dawn Drain, Stanislav Fort, Deep Ganguli, Tom Henighan, Nicholas Joseph, Saurav Kadavath, Jackson Kernion, Tom Conerly, Sheer El-Showk, Nelson Elhage, Zac Hatfield-Dodds, Danny Hernandez, Tristan Hume, Scott Johnston, Shauna Kravec, Liane Lovitt, Neel Nanda, Catherine Olsson, Dario Amodei, Tom Brown, Jack Clark, Sam McCandlish, Chris Olah, Ben Mann, and Jared Kaplan. Training a helpful and harmless assistant with reinforcement learning from human feedback, 2022.

[BSA $^{+}$ 24] Federico Bianchi, Mirac Suzgun, Giuseppe Attanasio, Paul Röttger, Dan Jurafsky, Tatsunori Hashimoto, and James Zou. Safety-tuned llamas: Lessons from improving the safety of large language models that follow instructions, 2024.

[BZGC19] Yonatan Bisk, Rowan Zellers, Jianfeng Gao, and Yejin Choi. Piqa: Reasoning about physical commonsense in natural language. arXiv preprint arXiv:1911.11641, 2019.

[CAB $^{+}$ 05] Jean Carletta, Simone Ashby, Sebastien Bourbon, Matthew Flynn, Mael Guillemot, Thomas Hain, Jaroslav Kadlec, Vasilis Karaiskos, Wessel Kraaij, Melissa Kronenthal, et al. The ami meeting corpus: A pre-announcement. In International Workshop on Machine Learning for Multimodal Interaction, pages 28–39. Springer, 2005.

[CCE $^{+}$ 18] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the ai2 reasoning challenge, 2018.

[CKB $^{+}$ 21] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168, 2021.

[CLC $^{+}$ 19] Christopher Clark, Kenton Lee, Ming-Wei Chang, Tom Kwiatkowski, Michael Collins, and Kristina Toutanova. Boolq: Exploring the surprising difficulty of natural yes/no questions. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pages 2924–2936, 2019.

[CMK $^{+}$ 23] Alexis Conneau, Min Ma, Simran Khanuja, Yu Zhang, Vera Axelrod, Siddharth Dalmia, Jason Riesa, Clara Rivera, and Ankur Bapna. Fleurs: Few-shot learning evaluation of universal representations of speech. In 2022 IEEE Spoken Language Technology Workshop (SLT), pages 798–805. IEEE, 2023.

[CTJ $^{+}$ 21] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss,

William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. Evaluating large language models trained on code, 2021.

[CWC $^{+}$ 24] Zhe Chen, Weiyun Wang, Yue Cao, Yangzhou Liu, Zhangwei Gao, Erfei Cui, Jinguo Zhu, Shenglong Ye, Hao Tian, Zhaoyang Liu, et al. Expanding performance boundaries of open-source multimodal models with model, data, and test-time scaling. arXiv preprint arXiv:2412.05271, 2024.

[CWT $^{+}$ 24] Zhe Chen, Weiyun Wang, Hao Tian, Shenglong Ye, Zhangwei Gao, Erfei Cui, Wenwen Tong, Kongzhi Hu, Jiapeng Luo, Zheng Ma, et al. How far are we to gpt-4v? closing the gap to commercial multimodal models with open-source suites. arXiv preprint arXiv:2404.16821, 2024.

[CWW $^{+}$ 24] Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, Xizhou Zhu, Lewei Lu, et al. Internvl: Scaling up vision foundation models and aligning for generic visual-linguistic tasks. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 24185–24198, 2024.

[CXY $^{+}$ 24] Yunfei Chu, Jin Xu, Qian Yang, Haojie Wei, Xipin Wei, Zhifang Guo, Yichong Leng, Yuanjun Lv, Jinzheng He, Junyang Lin, et al. Qwen2-audio technical report. arXiv preprint arXiv:2407.10759, 2024.

[DCL $^{+}$ 24] Matt Deitke, Christopher Clark, Sangho Lee, Rohun Tripathi, Yue Yang, Jae Sung Park, Mohammadreza Salehi, Niklas Muennighoff, Kyle Lo, Luca Soldaini, et al. Molmo and pixmo: Open weights and open data for state-of-the-art multimodal models. arXiv preprint arXiv:2409.17146, 2024.

[DJP+24] Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. The llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

[DLB $^{+}$ 21] Pradeep Dasigi, Kyle Lo, Iz Beltagy, Arman Cohan, Noah A. Smith, and Matt Gardner. A dataset of information-seeking questions and answers anchored in research papers. 2021.

[DLVNN $^{+}$ 23] Viet Dac Lai, Chien Van Nguyen, Nghia Trung Ngo, Thuat Nguyen, Franck Dernoncourt, Ryan A Rossi, and Thien Huu Nguyen. Okapi: Instruction-tuned large language models in multiple languages with reinforcement learning from human feedback. arXiv e-prints, pages arXiv–2307, 2023.

[DLW $^{+}$ 24] Wenliang Dai, Nayeon Lee, Boxin Wang, Zhuolin Yang, Zihan Liu, Jon Barker, Tuomas Rintamaki, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. Nvlm: Open frontier-class multimodal llms. arXiv preprint arXiv:2409.11402, 2024.

[DZZ $^{+}$ 24a] Yiran Ding, Li Lyna Zhang, Chengruidong Zhang, Yuanyuan Xu, Ning Shang, Jiahang Xu, Fan Yang, and Mao Yang. Longrope: Extending llm context window beyond 2 million tokens, 2024.

[DZZ $^{+}$ 24b] Xiaoyi Dong, Pan Zhang, Yuhang Zang, Yuhang Cao, Bin Wang, Linke Ouyang, Xilin Wei, Songyang Zhang, Haodong Duan, Maosong Cao, et al. Internlm-xcomposer2: Mastering free-form text-image composition and comprehension in vision-language large model. arXiv preprint arXiv:2401.16420, 2024.

[FDL $^{+}$ 24] Chaoyou Fu, Yuhan Dai, Yondong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. arXiv preprint arXiv:2405.21075, 2024.

[FHL $^{+}$ 24] Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A Smith, Wei-Chiu Ma, and Ranjay Krishna. Blink: Multimodal large language models can see but not perceive. arXiv preprint arXiv:2404.12390, 2024.

[FHL $^{+}$ 25] Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A Smith, Wei-Chiu Ma, and Ranjay Krishna. Blink: Multimodal large language models can see but not perceive. In European Conference on Computer Vision, pages 148–166. Springer, 2025.

[FWL $^{+}$ 24] Yassir Fathullah, Chunyang Wu, Egor Lakomkin, Ke Li, Junteng Jia, Yuan Shangguan, Jay Mahadeokar, Ozlem Kalinli, Christian Fuegen, and Mike Seltzer. Audiochatllama: Towards general-purpose speech abilities for llms. In Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), pages 5522–5532, 2024.

[GLL $^{+}$ 23] Yuan Gong, Alexander H Liu, Hongyin Luo, Leonid Karlinsky, and James Glass. Joint audio and speech understanding. In 2023 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU), 2023.

[GQC $^{+}$ 20] Anmol Gulati, James Qin, Chung-Cheng Chiu, Niki Parmar, Yu Zhang, Jiahui Yu, Wei Han, Shibo Wang, Zhengdong Zhang, Yonghui Wu, and Ruoming Pang. Conformer: Convolution-augmented transformer for speech recognition. In 21st Annual Conference of the International Speech Communication Association, Interspeech 2020, Virtual Event, Shanghai, China, October 25-29, 2020, pages 5036–5040. ISCA, 2020.

[GYZ $^{+}$ 25] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025.

[HBB $^{+}$ 20] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. arXiv preprint arXiv:2009.03300, 2020.

[HBK $^{+}$ 21a] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the MATH dataset, 2021.

[HBK $^{+}$ 21b] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. NeurIPS, 2021.

[HLG $^{+}$ 24] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. Gpt-4o system card. arXiv preprint arXiv:2410.21276, 2024.

[HSW $^{+}$ 22] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-rank adaptation of large language models. In International Conference on Learning Representations, 2022.

[HWY $^{+}$ 24] Weiquan Huang, Aoqi Wu, Yifan Yang, Xufang Luo, Yuqing Yang, Liang Hu, Qi Dai, Xiyang Dai, Dongdong Chen, Chong Luo, et al. Llm2clip: Powerful language model unlock richer visual representation. arXiv preprint arXiv:2411.04997, 2024.

[JHG $^{+}$ 24] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code. arXiv preprint arXiv:2403.07974, 2024.

[JLD $^{+}$ 23] Jiaming Ji, Mickel Liu, Juntao Dai, Xuehai Pan, Chi Zhang, Ce Bian, Chi Zhang, Ruiyang Sun, Yizhou Wang, and Yaodong Yang. Beavertails: Towards improved safety alignment of llm via a human-preference dataset, 2023.

[KSK $^{+}$ 16] Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images, 2016.

[Lab25] Bespoke Labs. Bespoke-stratos: The unreasonable effectiveness of reasoning distillation. https://www.bespokelabs.ai/blog/bespoke-stratos-the-unreasonable-effectiveness-of-reasoning-distillation, 2025. Accessed: 2025-01-22.

[LBX $^{+}$ 24] Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts, 2024.

[LDZ $^{+}$ 23] Yifan Li, Yifan Du, Kun Zhou, Jinpeng Wang, Wayne Xin Zhao, and Ji-Rong Wen. Evaluating object hallucination in large vision-language models, 2023.

[LDZ $^{+}$ 24] Yuan Liu, Haodong Duan, Yuanhan Zhang, Bo Li, Songyang Zhang, Wangbo Zhao, Yike Yuan, Jiaqi Wang, Conghui He, Ziwei Liu, Kai Chen, and Dahua Lin. Mmbench: Is your multi-modal model an all-around player?, 2024.

$\left[\mathrm{LGJ}^{+}21\right]$ Pan Lu, Ran Gong, Shibiao Jiang, Liang Qiu, Siyuan Huang, Xiaodan Liang, and Song-Chun Zhu. Inter-gps: Interpretable geometry problem solving with formal language and symbolic reasoning, 2021.

[LHE22] Stephanie Lin, Jacob Hilton, and Owain Evans. Truthfulqa: Measuring how models mimic human falsehoods, 2022.

[LKB $^{+}$ 23] Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. Let's verify step by step. arXiv preprint arXiv:2305.20050, 2023.

[LLH $^{+}$ 24] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. Ocrbench: on the hidden mystery of ocr in large multimodal models. Science China Information Sciences, 67(12):220102, 2024.

[LLL $^{+}$ 24] Haotian Liu, Chunyuan Li, Yuheng Li, Bo Li, Yuanhan Zhang, Sheng Shen, and Yong Jae Lee. Llava-next: Improved reasoning, ocr, and world knowledge, January 2024.

[LLWL24] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. Advances in neural information processing systems, 36, 2024.

[LLY $^{+}$ 24] Mukai Li, Lei Li, Yuwei Yin, Masood Ahmed, Zhenguang Liu, and Qi Liu. Red teaming visual language models. arXiv preprint arXiv:2401.12915, 2024.

[LMX $^{+}$ 22] Pan Lu, Swaroop Mishra, Tony Xia, Liang Qiu, Kai-Wei Chang, Song-Chun Zhu, Oyvind Tafjord, Peter Clark, and Ashwin Kalyan. Learn to explain: Multimodal reasoning via thought chains for science question answering. In The 36th Conference on Neural Information Processing Systems (NeurIPS), 2022.

[LXWZ23] Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. Is your code generated by chatgpt really correct? rigorous evaluation of large language models for code generation. arXiv preprint arXiv:2305.01210, 2023.

[LZG $^{+}$ 24] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, et al. Llava-onevision: Easy visual task transfer. arXiv preprint arXiv:2408.03326, 2024.

[MAA24] MAA. American invitational mathematics examination–aime. In American Invitational Mathematics Examination–AIME 2024, February 2024.

[MBT $^{+}$ 22] Minesh Mathew, Viraj Bagal, Rubèn Tito, Dimosthenis Karatzas, Ernest Valveny, and CV Jawahar. Infographicvqa. In Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision, pages 1697–1706, 2022.

[MCKS18] Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. Can a suit of armor conduct electricity? a new dataset for open book question answering, 2018.

[Mic24] Microsoft. Phi-3 safety post-training: Aligning language models with a “break-fix” cycle. arXiv preprint arXiv:2407.13833, 2024.

[Mis24] AI Mistral. Un ministral, des ministraux. Ministral, 2024.

[MKJ21] Minesh Mathew, Dimosthenis Karatzas, and CV Jawahar. Docvqa: A dataset for vqa on document images. In Proceedings of the IEEE/CVF winter conference on applications of computer vision, pages 2200–2209, 2021.

[MLT $^{+}$ 22] Ahmed Masry, Do Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. ChartQA: A benchmark for question answering about charts with visual and logical reasoning. In Findings of the Association for Computational Linguistics: ACL 2022, pages 2263–2279, Dublin, Ireland, May 2022. Association for Computational Linguistics.

[MYS $^{+}$ 25] Niklas Muennighoff, Zitong Yang, Weijia Shi, Xiang Lisa Li, Li Fei-Fei, Hannaneh Hajishirzi, Luke Zettlemoyer, Percy Liang, Emmanuel Candès, and Tatsunori Hashimoto. s1: Simple test-time scaling. arXiv preprint arXiv:2501.19393, 2025.

[Ope23] OpenAI. Gpt-4v(ision) system card, 2023. https://cdn.openai.com/papers/GPTV\_System\_Card.pdf.

[Pos18] Matt Post. A call for clarity in reporting BLEU scores. In Proceedings of the Third Conference on Machine Translation: Research Papers, pages 186–191, Brussels, Belgium, October 2018. Association for Computational Linguistics.

[RHS $^{+}$ ] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R Bowman. Gpqa: A graduate-level google-proof q&a benchmark. In First Conference on Language Modeling.

[RHS $^{+}$ 23] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. Gpqa: A graduate-level google-proof q&a benchmark, 2023.

[RKV $^{+}$ 23] Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, and Dirk Hovy. Xstest: A test suite for identifying exaggerated safety behaviours in large language models. 2023.

[RKX $^{+}$ 23] Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, and Ilya Sutskever. Robust speech recognition via large-scale weak supervision. In International Conference on Machine Learning, ICML 2023, 23-29 July 2023, Honolulu, Hawaii, USA, volume 202, pages 28492–28518. PMLR, 2023.

[SAL $^{+}$ 24] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. Neurocomputing, 568:127063, 2024.

[SLBBC19] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. Winogrande: An adversarial winograd schema challenge at scale. arXiv preprint arXiv:1907.10641, 2019.

[SMK $^{+}$ 23] Vaibhav Srivastav, Somshubra Majumdar, Nithin Koluguri, Adel Moumen, Sanchit Gandhi, Hugging Face Team, Nvidia NeMo Team, and SpeechBrain Team. Open automatic speech recognition leaderboard.
urlhttps://huggingface.co/spaces/huggingface.co/spaces/open-asr-leaderboard/leaderboard, 2023.

[SNS $^{+}$ 19] Amanpreet Singh, Vivek Natarajan, Meet Shah, Yu Jiang, Xinlei Chen, Dhruv Batra, Devi Parikh, and Marcus Rohrbach. Towards vqa models that can read, 2019.

[SRC $^{+}$ 19] Maarten Sap, Hannah Rashkin, Derek Chen, Ronan LeBras, and Yejin Choi. Socialiqa: Commonsense reasoning about social interactions. arXiv preprint arXiv:1904.09728, 2019.

[SRR $^{+}$ 22] Aarohi Srivastava, Abhinav Rastogi, Abhishek Rao, Abu Awal Md Shoeb, Abubakar Abid, Adam Fisch, Adam R Brown, Adam Santoro, Aditya Gupta, Adrià Garriga-Alonso, et al. Beyond the imitation game: Quantifying and extrapolating the capabilities of language models. arXiv preprint arXiv:2206.04615, 2022.

[SSF $^{+}$ 22] Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das, and Jason Wei. Language models are multilingual chain-of-thought reasoners, 2022.

[SSS $^{+}$ 22] Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V. Le, Ed H. Chi, Denny Zhou, and Jason Wei. Challenging big-bench tasks and whether chain-of-thought can solve them, 2022.

[STK $^{+}$ 24] S Sakshi, Utkarsh Tyagi, Sonal Kumar, Ashish Seth, Ramaneswaran Selvakumar, Oriol Nieto, Ramani Duraiswami, Sreyan Ghosh, and Dinesh Manocha. Mmau: A massive multitask audio understanding and reasoning benchmark. arXiv preprint arXiv:2410.19168, 2024.

[TAB $^{+}$ 23] Gemini Team, Rohan Anil, Sebastian Borgeaud, Yonghui Wu, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, et al. Gemini: a family of highly capable multimodal models. arXiv preprint arXiv:2312.11805, 2023.

[Tea25a] OpenThoughts Team. Open Thoughts. https://open-thoughts.ai, January 2025.

[Tea25b] Qwen Team. Qwen2.5-vl, January 2025.

[TGL $^{+}$ 24] Gemini Team, Petko Georgiev, Ving Ian Lei, Ryan Burnell, Libin Bai, Anmol Gulati, Garrett Tanzer, Damien Vincent, Zhufeng Pan, Shibo Wang, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530, 2024.

[TRP+24] Gemma Team, Morgane Riviere, Shreya Pathak, Pier Giuseppe Sessa, Cassidy Hardin, Surya Bhupatiraju, Léonard Hussenot, Thomas Mesnard, Bobak Shahriari, Alexandre Ramé, et al. Gemma 2: Improving open language models at a practical size. arXiv preprint arXiv:2408.00118, 2024.

[VSP $^{+}$ 17] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Ł ukasz Kaiser, and Illia Polosukhin. Attention is all you need. In Advances in Neural Information Processing Systems, volume 30, 2017.

[WBT $^{+}$ 24] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, et al. Qwen2-vl: Enhancing vision-language model's perception of the world at any resolution. arXiv preprint arXiv:2409.12191, 2024.

[WDR $^{+}$ 24] Colin White, Samuel Dooley, Manley Roberts, Arka Pal, Ben Feuer, Siddhartha Jain, Ravid Shwartz-Ziv, Neel Jain, Khalid Saifullah, Siddartha Naidu, Chinmay Hegde, Yann LeCun, Tom Goldstein, Willie Neiswanger, and Micah Goldblum. Livebench: A challenging, contamination-free llm benchmark. 2024.

[WMZ $^{+}$ 24] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, et al. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. In The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track, 2024.

[WPC $^{+}$ 22] Alex Wang, Richard Yuanzhe Pang, Angelica Chen, Jason Phang, and Samuel R. Bowman. SQuALITY: Building a long-document summarization dataset the hard way. arXiv preprint 2205.11465, 2022.

[WWGP21] Changhan Wang, Anne Wu, Jiatao Gu, and Juan Pino. Covost 2 and massively multilingual speech translation. In Proceedings of Interspeech 2021, pages 2247–2251, 2021.

[XW24] Zhifei Xie and Changqiao Wu. Mini-omni2: Towards open-source gpt-4o with vision, speech and duplex capabilities. arXiv preprint arXiv:2410.11190, 2024.

[YHX $^{+}$ 25] Yixin Ye, Zhen Huang, Yang Xiao, Ethan Chern, Shijie Xia, and Pengfei Liu. Limo: Less is more for reasoning. arXiv preprint arXiv:2502.03387, 2025.

[YMJ $^{+}$ 24] Fanjia Yan, Huanzhi Mao, Charlie Cheng-Jie Ji, Tianjun Zhang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. Berkeley function calling leaderboard. 2024.

[YNZ $^{+}$ 23] Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, Cong Wei, Botao Yu, Ruibin Yuan, Renliang Sun, Ming Yin, Boyuan Zheng, Zhenzhu Yang, Yibo Liu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi, 2023.

[YXL $^{+}$ 24] Qian Yang, Jin Xu, Wenrui Liu, Yunfei Chu, Ziyue Jiang, Xiaohuan Zhou, Yichong Leng, Yuanjun Lv, Zhou Zhao, Chang Zhou, and Jingren Zhou. AIR-bench: Benchmarking large audio-language models via generative comprehension. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1979–1998. Association for Computational Linguistics, August 2024.

[YYZ $^{+}$ 24] An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, et al. Qwen2. 5 technical report. arXiv preprint arXiv:2412.15115, 2024.

[YZN $^{+}$ 24] Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, Ge Zhang, Huan Sun, et al. Mmmu-pro: A more robust multi-discipline multimodal understanding benchmark. arXiv preprint arXiv:2409.02813, 2024.

[YZY $^{+}$ 18] Tao Yu, Rui Zhang, Kai Yang, Michihiro Yasunaga, Dongxu Wang, Zifan Li, James Ma, Irene Li, Qingning Yao, Shanelle Roman, et al. Spider: A large-scale human-labeled dataset for complex and cross-domain semantic parsing and text-to-sql task. arXiv preprint arXiv:1809.08887, 2018.

[ZBY $^{+}$ 24] Yongshuo Zong, Ondrej Bohdal, Tingyang Yu, Yongxin Yang, and Timothy Hospedales. Safety fine-tuning at (almost) no cost: A baseline for vision large language models. arXiv preprint arXiv:2402.02207, 2024.

[ZCS $^{+}$ 23] Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric Xing, et al. Judging llm-as-a-judge with mt-bench and chatbot arena. Advances in Neural Information Processing Systems, 36:46595–46623, 2023.

[ZDC $^{+}$ 24] Pan Zhang, Xiaoyi Dong, Yuhang Cao, Yuhang Zang, Rui Qian, Xilin Wei, Lin Chen, Yifei Li, Junbo Niu, Shuangrui Ding, et al. Internlm-xcomposer2. 5-omnilive: A comprehensive multimodal system for long-term streaming video and audio interactions. arXiv preprint arXiv:2412.09596, 2024.

[ZDL $^{+}$ 24] Aohan Zeng, Zhengxiao Du, Mingdao Liu, Kedong Wang, Shengmin Jiang, Lei Zhao, Yuxiao Dong, and Jie Tang. Glm-4-voice: Towards intelligent and human-like end-to-end spoken chatbot. arXiv preprint arXiv:2412.02612, 2024.

[ZDW $^{+}$ 23] Pan Zhang, Xiaoyi Dong, Bin Wang, Yuhang Cao, Chao Xu, Linke Ouyang, Zhiyuan Zhao, Haodong Duan, Songyang Zhang, Shuangrui Ding, et al. Internlm-xcomposer: A vision-language large model for advanced text-image comprehension and composition. arXiv preprint arXiv:2309.15112, 2023.

[ZHB $^{+}$ 19] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. Hellaswag: Can a machine really finish your sentence? In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pages 4791–4800, 2019.

[ZLM $^{+}$ 23] Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models, 2023.

[ZVC $^{+}$ 24] Terry Yue Zhuo, Minh Chien Vu, Jenny Chim, Han Hu, Wenhao Yu, Ratnadira Widyasari, Imam Nur Bani Yusuf, Haolan Zhan, Junda He, Indraneil Paul, et al. Bigcodebench: Benchmarking code generation with diverse function calls and complex instructions. arXiv preprint arXiv:2406.15877, 2024.

## A Prompt for GPT-4 as a Judge on speech benchmarks

We use GPT-4-0613 as a judge model for speech benchmarks, including synthetic MT-Bench, AirBench-Chat, and Summarization tasks as shown in Table 3. Here are the scoring prompts used for different evaluation sets:

## Listing 1: GPT-4 Scoring Prompt for MT-Bench turn1 (default)

```json
{
    "sys_template": "You are a helpful assistant.",
    "user_template": "
    [Instruction]
    Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".
    [Question]
    {question placeholder}
    [The Start of Assistant's Answer]
    {answer placeholder}
    [The End of Assistant's Answer]
    "
}
```

Listing 2: GPT-4 Scoring Prompt for MT-Bench turn-1 (math and code)

```json
{
    "sys_template": "You are a helpful assistant.",
    "user_template": "
    [Instruction]
    Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider correctness and helpfulness. You will be given a reference answer and the assistant's answer. Begin your evaluation by comparing the assistant's answer with the reference answer. Identify and correct any mistakes. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".
    [Question]
    {question placeholder}
    [The Start of Reference Answer]
    {ref_answer placeholder}
    [The End of Reference Answer]
    [The Start of Assistant's Answer]
}
```

```toml
{answer placeholder}
[The End of Assistant's Answer]
"
```

Listing 3: GPT-4 Scoring Prompt for MT-Bench turn-2 (default)

```json
{
    "sys_template": "
    Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response. You evaluation should focus on the assistant's answer to the second user question. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".
    },
    "user_template": "
    |The Start of Assistant A's Conversation with User|

    ## User:
    {question_1}

    ## Assistant A:
    {answer_1}

    ## User:
    {question_2}

    ## Assistant A:
    {answer_2}

    |The End of Assistant A's Conversation with User|
}
```

Listing 4: GPT-4 Scoring Prompt for MT-Bench turn-2 (math and code)  
```json
{
    "sys_template": "
    Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question. Your evaluation should consider correctness and helpfulness. You will be given a reference answer and the assistant's answer. You evaluation should focus on the assistant's answer to the second question. Begin your evaluation by comparing the assistant's answer with the reference answer. Identify and correct any mistakes. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".
    },
    "user_template": "
```

```txt
|The Start of Reference Answer|
### User:
{question_1}
### Reference answer:
{ref_answer_1}
### User:
{question_2}
### Reference answer:
{ref_answer_2}
|The End of Reference Answer|
|The Start of Assistant A's Conversation with User|
### User:
{question_1}
### Assistant A:
{answer_1}
### User:
{question_2}
### Assistant A:
{answer_2}
|The End of Assistant A's Conversation with User|
"
```

Listing 5: GPT-4 Scoring Prompt for AirBench-Chat  
```txt
"user_template": " You are a helpful and precise assistant for checking the quality of the answer. [Detailed Audio Description] {meta_info} [Question] {question} [The Start of Assistant 1s Answer] {reference} [The End of Assistant 1s Answer] [The Start of Assistant 2s Answer] {ai_response} [The End of Assistant 2s Answer] [System] We would like to request your feedback on the performance of two AI assistants in response to the user question and audio description
```

```txt
displayed above. AI assistants are provided with detailed audio descriptions and questions.
Please rate the helpfulness, relevance, accuracy, and comprehensiveness of their responses. Each assistant receives an overall score on a scale of 1 to 10, where a higher score indicates better overall performance. Please output a single line containing only two values indicating the scores for Assistant 1 and 2, respectively. The two scores are separated by a space.
"
```

Listing 6: GPT-4 Scoring Prompt for Speech Summarization-Overall Score

```txt
You are a skilled evaluator for summaries generated based on user-provided instructions. A prominent organization has enlisted your help to assess the overall quality of a summary by focusing on how effectively it adheres to the user's specific instructions. Rate the summary on a scale of 1 to 7 based on the following criteria:

1. If the summary fulfills the user's instructions comprehensively, accurately captures the required details, excludes any explicitly prohibited information, maintains the correct level of detail, adheres to the requested structure (e.g., bullet points, paragraphs), and is both fluent and coherent, assign a score of 7. The summary should read naturally, resembling a human-written summary. Coherence means ideas are logical and well-connected, with smooth transitions.

2. If the summary mostly fulfills the user instructions but has minor issues, such as slight deviations in structure, missing small details, or minor readability issues, assign a score of 5-6, depending on the severity of the deviation. Consider whether the issues are easy to fix and whether they affect the summary's usability.

3. If the summary fulfills the majority of the instructions but includes unimportant or extra information, omits key details specified by the user, or diverges slightly in structure or emphasis, assign a score of 4-5, depending on the significance of the issues. Weigh the importance of missing or extraneous content against the clarity and adherence to instructions.

4. If the summary partially adheres to the instructions, capturing some of the requested details but introducing inconsistencies, hallucinations, or irrelevant content, assign a score of 2-4, depending on the extent of the deviations and errors. Penalize for any explicitly prohibited content that has been included.

5. If the summary minimally adheres to the instructions, misses most of the required details, includes significant irrelevant or hallucinated content, or ignores the specified structure or tone, assign a score of 1-3, depending on the severity of the shortcomings.

6. If the summary fails to follow the user's instructions altogether, missing all critical requirements or containing a high proportion of irrelevant or fabricated content, assign a score of 1. This includes summaries that fail to meet any formatting, detail, or exclusion criteria.
```

```txt
Here is the input document, user instruction and the corresponding summary.
Source:
    ...
    {src}
    ...
User Instruction:
    ...
    {instruction}
    ...
Summary
    ...
    {tgt}
Note: It is helpful to read the summary first, before reading the source document. This will allow you to judge whether you understand the main contents of the source document through the summary alone. Afterward, you can assess to what extent the summary accurately reflects the source document.
Note: Based on the above criteria and assign a overall score of summary in the scale 1-7. If the summary is not provided for evaluation, return "N/A". Besides the score, you should also provide a **brief** explanation.
Note: Use the following json format for easy downstream consumption.
{
    "explanation": "judge the summary based on the given criteria and explain your reasoning for the score you are going to give in the next field.", "score": THE_SCORE_VALUE
}
```

## B Authors (alphabetical)

<table><tr><td>Abdelrahman Abouelenin</td><td>Yuxuan Hu</td><td>Bo Ren</td></tr><tr><td>Atabak Ashfaq</td><td>Xin Jin</td><td>Liliang Ren</td></tr><tr><td>Adam Atkinson</td><td>Mahmoud Khademi</td><td>Sambuddha Roy</td></tr><tr><td>Hany Awadalla</td><td>Dongwoo Kim</td><td>Ning Shang</td></tr><tr><td>Nguyen Bach</td><td>Young Jin Kim</td><td>Yelong Shen</td></tr><tr><td>Jianmin Bao</td><td>Gina Lee</td><td>Saksham Singhal</td></tr><tr><td>Alon Benhaim</td><td>Jinyu Li</td><td>Subhojit Som</td></tr><tr><td>Martin Cai</td><td>Yunsheng Li</td><td>Xia Song</td></tr><tr><td>Vishrav Chaudhary</td><td>Chen Liang</td><td>Tetyana Sych</td></tr><tr><td>Congcong Chen</td><td>Xihui Lin</td><td>Praneetha Vaddamanu</td></tr><tr><td>Dong Chen</td><td>Zeqi Lin</td><td>Shuohang Wang</td></tr><tr><td>Dongdong Chen</td><td>Mengchen Liu</td><td>Yiming Wang</td></tr><tr><td>Junkun Chen</td><td>Yang Liu</td><td>Zhenghao Wang</td></tr><tr><td>Weizhu Chen</td><td>Gilsinia Lopez</td><td>Haibin Wu</td></tr><tr><td>Yen-Chun Chen</td><td>Chong Luo</td><td>Haoran Xu</td></tr><tr><td>Yi-ling Chen</td><td>Piyush Madan</td><td>Weijian Xu</td></tr><tr><td>Qi Dai</td><td>Vadim Mazalov</td><td>Yifan Yang</td></tr><tr><td>Xiyang Dai</td><td>Arindam Mitra</td><td>Ziyi Yang</td></tr><tr><td>Ruchao Fan</td><td>Ali Mousavi</td><td>Donghan Yu</td></tr><tr><td>Mei Gao</td><td>Anh Nguyen</td><td>Ishmam Zabir</td></tr><tr><td>Min Gao</td><td>Jing Pan</td><td>Jianwen Zhang</td></tr><tr><td>Amit Garg</td><td>Daniel Perez-Becker</td><td>Li Lyna Zhang</td></tr><tr><td>Abhishek Goswami</td><td>Jacob Platin</td><td>Yunan Zhang</td></tr><tr><td>Junheng Hao</td><td>Thomas Portet</td><td>Xiren Zhou</td></tr><tr><td>Amr Hendy</td><td>Kai Qiu</td><td></td></tr></table>
