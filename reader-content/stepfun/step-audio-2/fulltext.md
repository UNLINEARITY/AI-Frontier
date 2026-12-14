---
id: stepfun:step-audio-2
title: Step-Audio 2 Technical Report
source_url: https://arxiv.org/abs/2507.16632v3
source_sha256: 5c341fd3e499ba9fdc0d6944a3b5cda7d9ee10b6efa3ac8f7e34a389d17197a4
arxiv_id: 2507.16632
arxiv_version: v3
arxiv_eprint_sha256: b663564fd373b2d5e6b1ecf7011133d3b3db133c62f7e54489867039735d6c73
arxiv_main_tex: main.tex
---
# Step-Audio 2 Technical Report

StepFun Audio Team

**Abstract**

This paper presents Step-Audio 2, an end-to-end multi-modal large language model designed for industry-strength audio understanding and speech conversation. By integrating a latent audio encoder and reasoning-centric reinforcement learning (RL), Step-Audio 2 achieves promising performance in automatic speech recognition (ASR) and audio understanding. To facilitate genuine end-to-end speech conversation, Step-Audio 2 incorporates the generation of discrete audio tokens into language modeling, significantly enhancing its responsiveness to paralinguistic information such as speaking styles and emotions. To effectively leverage the rich textual and acoustic knowledge in real-world data, Step-Audio 2 integrates retrieval-augmented generation (RAG) and is able to call external tools such as web search to mitigate hallucination and audio search to switch timbres. Trained on millions of hours of speech and audio data, Step-Audio 2 delivers intelligence and expressiveness across diverse conversational scenarios. Evaluation results demonstrate that Step-Audio 2 achieves state-of-the-art performance on various audio understanding and conversational benchmarks compared to other open-source and commercial solutions. Please visit <https://github.com/stepfun-ai/Step-Audio2> for more information.

![](images/027fbbdb9d554cc1486aeb584b832c525865f8cf76264ac6aed9c1b0bcdfb4e7.webp)

Figure 1: Performance comparision of GPT-4o Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mn>1</mn></msup><annotation encoding="application/x-tex">^1</annotation></semantics></math>, Kimi-Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mn>2</mn></msup><annotation encoding="application/x-tex">^2</annotation></semantics></math>, Qwen-Omni<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mn>3</mn></msup><annotation encoding="application/x-tex">^3</annotation></semantics></math> and Step-Audio 2 and on various benchmarks.

# 1 Introduction

With the rapid development of large language models and audio processing technology, large audio language models (LALMs) have demonstrated their superiority over conventional approaches in various speech and audio processing tasks. GPT-4o is first introduced and is pioneering the development of end-to-end speech interaction without intermediate textual conversions. Subsequently, many open-sourced LALMs are emerged, advancing multi-modal large language model capabilities in various speech and audio domains. Among these approaches, Qwen-Audio  and Qwen2-Audio  perform audio analysis and generate textual responses to speech instructions. Qwen2.5-Omni  implements a thinker-talker architecture to enable full-duplex I/O during speech conversations. More recently, Kimi-Audio  has achieved impressive results on multiple speech and audio understanding benchmarks. In parallel, we have introduced Step-Audio  and Step-Audio-AQAA , the first LALMs to unify speech understanding and generation through discrete audio tokens at a scale of 130 billion parameters.

However, existing LALMs still face challenges in achieving natural and intelligent speech interaction. Previous LALMs such as Spirit LM  and GLM-4-Voice  mainly focus on aligning the semantic information in speech inputs to text modal, neglecting the para-linguistic information which is also crucial for intentional understanding. Although LALMs including Qwen-Audio , Qwen2-Audio  and Audio Flamingo series are capable of comprehending such information, they typically generate only textual outputs and fail to further utilize this capability to produce coherent and expressive responses in speech conversations. Moreover, due to the complexities of multi-modal modeling, existing LALMs frequently suffer from hallucination and offer limited choices of timbres and speaking styles , lacking access to real-world textual and acoustic knowledge.

To address these issues and step into the next generation of multi-modal large language models, we present **Step-Audio 2**, an end-to-end large audio language model with industry-strength audio perception and speech interaction. Step-Audio 2 directly processes raw audio as input and outputs discrete text and audio tokens and has fewer parameters than Step-Audio . Beyond capturing semantic information in speech, the model also comprehends para-linguistic and non-vocal information in audio. By leveraging chain-of-thought (CoT) reasoning and reinforcement learning (RL), Step-Audio 2 further utilizes such multi-modal information to generate expressive speech responses coherent to different conversation scenarios. To ground the model with real-world knowledge, Step-Audio 2 incorporates retrieval-augmented generation (RAG) and the capability to utilize various external tools, including web search and audio search, to provide more reliable and expressive responses. Specifically, we present an audio search as a tool unique to LALMs, enabling seamless speech retrieval via voice instructions and allowing the model to switch timbres and speaking styles based on the retrieved speech.

To ensure its intelligence and expressiveness in diverse conversational scenarios, we carefully design a multi-stage training strategy to train Step-Audio 2 on 680 billion tokens of text data and 8 million hours of real and synthesized audio data. Evaluation results shown in Figure 1 demonstrate that Step-Audio 2 achieves state-of-the-art performance in a series of audio tasks, including automatic speech recognition (ASR) on multiple languages, audio understanding, speech-to-speech translation and speech-to-speech conversation. Typical usages of Step-Audio 2 are also illustrated in Figure 2.

![](images/d44aa70b12057842782348827bc00d57a1ca959991ce8c529805b7c848d1691e.webp)

Figure 2: Illustration of the applications of Step-Audio 2 across various speech conversation scenarios.

# 2 Related Work

## 2.1 Speech and audio understanding

Recent advances in large language models (LLMs)  have extended their application to a wide range of speech and audio understanding tasks, such as audio captioning, sound event detection, automatic speech recognition, audio classification, and audio-driven creative generation. A prevalent approach  involves pairing speech encoders with lightweight, trainable adapters that project audio features into a textual embedding space compatible with LLMs. Building on this foundation, recent studies have further explored how to incorporate paralinguistic information such as emotion, intonation and speaker style, enabling LLMs to move beyond pure linguistic comprehension. For instance, ParalinGPT  focuses on enhancing a powerful text-based language model by integrating continuous speech embeddings, enabling it to capture paralinguistic signals such as emotion and prosody. SALMONN  adopts a multi-modal strategy by freezing speech encoders Whisper  and BEATs , and connecting their outputs to an LLM via a window-level Q-Former, enabling joint modeling of linguistic and acoustic features. Seed-ASR  integrates LUISE-based speech representations with instructions and context, using context-aware SFT to capture semantic information. AudioPaLM  combines PaLM-2  and AudioLM , unifying linguistic knowledge with paralinguistic features like speaker identity and intonation. LLM-based approaches  increasingly rely on pretrained audio encoders such as Wav2Vec , HuBERT , Whisper , and WavLM  to extract rich semantic representations from speech. At the same time, the extensive text knowledge and contextual reasoning capabilities stored in LLMs can provide valuable semantic guidance for understanding tasks.

## 2.2 Text-to-speech synthesis

Text-to-Speech (TTS) technology has made remarkable strides in recent years, evolving from traditional concatenative and statistical parametric approaches  to codec-based TTS systems. Codec language models leverage a speech codec to extract discrete representations of speech  and utilize either autoregressive  or masked language models  to predict the corresponding speech tokens. These tokens are then synthesized into waveforms using codec vocoders. VALL-E  marked a significant breakthrough in this area. It uses an autoregressive model to generate coarse codec codes, followed by a non-autoregressive model for the fine codes. Unlike VALL-E, which predicts acoustic tokens from phonemes and requires transcripts, SPEAR-TTS  uses a two-stage architecture with self-supervised audio prompts to clone unseen voices from just 3 seconds of speech. SparkTTS  introduces BiCodec, a single-stream speech codec that encodes linguistic content as compact semantic tokens and speaker characteristics as fixed-length global tokens. Instead of relying on non-autoregressive models to predict residual discrete codes, methods like TorToiseTTS , CosyVoice , CosyVoice 2 , MiniMax-Speech  and SEED-TTS  adopt diffusion or flow-matching techniques as a second stage to reconstruct mel-spectrograms or continuous representations enriched with fine-grained acoustic and semantic details. Recent work, Kimi-Audio  combines Whisper features and semantic tokens for efficient modeling, with dual heads and a flow-matching detokenizer plus BigVGAN  for low-latency, expressive synthesis.

## 2.3 Speech-to-speech translation

Speech-to-speech translation (S2ST) is a crucial technology for eliminating communication barriers across languages. Traditional S2ST systems  typically adopt a cascaded pipeline consisting of automatic speech recognition (ASR), machine translation (MT), and TTS modules. Earlier studies  have shifted toward direct approaches that bypass intermediate textual representations, aiming for lower latency and better preservation of prosody and speaker characteristics. Two main types of direct S2ST methods have emerged, which are known as speech-to-spectrogram translation and speech-to-unit translation. Both directly generate target speech representations from the source speech without relying on textual transcriptions. A representative of the former is Translatotron , the first end-to-end model to translate source speech directly into target spectrograms. Translatotron 2 , further improves translation quality through a two-pass decoding mechanism . In contrast, speech-to-unit models predict discrete acoustic tokens rather than spectrograms, which are typically extracted using self-supervised speech encoders such as HuBERT  or WavLM . For instance, TransVIP  employs a joint encoder-decoder architecture that first generates target text and residual vector quantization (RVQ) codes in the initial layer, followed by a non-causal language model that refines RVQ predictions in subsequent layers.

## 2.4 Speech-to-text and speech-to-speech conversation

Based on whether the LLM can directly understand and generate speech representations, existing systems can be categorized into end-to-end large audio language models and cascaded large audio language models. The former directly models audio inputs and outputs within a unified framework, while the latter relies on a modular pipeline involving separate ASR, LLM, and TTS components. Traditional speech-to-text and speech-to-speech systems typically adopt a cascaded architecture, as exemplified by AudioGPT  and Spoken-LLM . However, the ASR + LLM + TTS pipeline incurs high latency and modular mismatches. This has spurred interest in unified end-to-end architectures for faster and more seamless integration. A major milestone in this direction is GPT-4o , which supports direct end-to-end speech interaction without requiring intermediate textual conversions. Recently, several new end-to-end LALMs  for speech-to-speech conversation have emerged. For instance, Moshi  improves efficiency with an RQ-Transformer that generates text and audio tokens simultaneously. Similarly, Mini-Omni  generates speech and text responses in parallel, following a strategy similar to MusicGen , which enables lower first-token latency compared to interleaved generation designs. LUCY  builds on the Mini-Omni architecture with enhancements for emotional expressiveness, naturalness, and informativeness in speech generation. It utilizes curated synthetic data and optimizes the training and decoding pipelines to handle multi-turn dialogue and function-call scenarios. Mini-Omni2  further extends Mini-Omni framework by integrating multimodal understanding and full-duplex interaction capabilities. LLaMA-Omni  introduces a streaming, non-autoregressive speech decoder based on Connectionist Temporal Classification, enabling direct and efficient generation of discrete audio tokens without relying on step-by-step prediction. Freeze-Omni , on the other hand, freezes the LLM parameters during training, preserving its original capabilities while achieving low-latency speech-to-speech interaction through streaming and decoder integration. Qwen2.5-Omni  supports multimodal input and simultaneous text-speech output via a thinker-talker architecture, using TMRoPE for improved audio-visual synchronization through explicit temporal encoding.

![](images/fd054d398ebf6f37b36a7699477eb5bec7e82d3a73a92b12adce3efac089ddbe.webp)

Figure 3: Architecture of the Step-Audio 2.

# 3 Methodology

## 3.1 Architecture

Different from our previous Step-Audio , Step-Audio 2 further integrates the generation of audio tokens into language modeling, achieves end-to-end audio perception and generation. As shown in Figure 3, Step-Audio 2 consists of an audio encoder, an audio adaptor, an LLM decoder and an audio detokenizer.

The audio encoder is pretrained on various speech and audio understanding tasks including ASR, speaker age and gender prediction, audio event detection, etc. The audio encoder has an output frame rate of 25 Hz and is frozen during the entire training process. An audio adaptor with a downsampling rate of 2 is employed to connect the audio encoder to LLM, thereby reducing the output frame rate of the audio encoder to 12.5 Hz.

The LLM decoder directly takes the latent audio features from the audio adaptor as input, and outputs an interleaved sequence of discrete text and audio tokens. We employ the tokenizer from CosyVoice 2 as the audio tokenizer. And the text and audio tokens are interleaved at a fixed ratio and padded at the end to meet the ratio. The audio tokens are then extracted from the interleaved sequence and consumed by the audio detokenizer to generate the output waveform. The input audio features and output interleaved sequences are then pre-filled as the history information for the next round of conversation.

To provide more accurate responses and expand interactive capabilities, we design tools to retrieve audio, current date and time, weather forecast and web content directly with explicit or implicit voice inputs. Notably, we propose the audio search tool, a novel tool with a voice library of hundreds of thousands of speeches with their corresponding transcriptions and descriptions. With the retrieved speech from audio search, Step-Audio 2 is able to mimic the speaking style or switching timbre according to the speech. During inference, the retrieved information is appended after the input audio features before generating speech outputs.

Similar to Step-Audio  and Step-Audio-AQAA  , Step-Audio 2’s audio detokenizer also consists of a Flow Matching module and a HiFi-GAN  vocoder. The Flow-Matching module generates Mel spectrograms from the output audio tokens, while the vocoder further converts the Mel spectrograms into waveforms. For Flow-Matching, we incorporate a CNN-based encoder layer after each self-attention module within the transformer block and train the model on 200,000 hours of high-quality speech. This enhancement significantly improves its Mel spectrogram reconstruction capability, leading to substantial gains in both pronunciation accuracy and timbre similarity.

Step-Audio 2 employs the same deployment infrastructure used in Step-Audio  and Step-Audio-AQAA , which includes a voice activity detection (VAD) module to filter out input speeches and achieves real-time voice conversation.

## 3.2 Pre-training

Step-Audio 2 model is initialized with a textual LLM and then continually pre-trained on 1.356T tokens of textual and audio data over 21 days.

We first utilize 100B tokens of ASR data to facilitate effective alignment between speech and text feature spaces within the adaptor. During this phase, both the audio encoder and LLM are frozen, with only the adaptor being trained. We conduct training for 12K steps at an 8,192 sequence length. And the learning rate decays from $10^{-4}$ to $2\times10^{-5}$.

We then extend the tokenizer of the textual LLM with 6.6K audio tokens. To properly embed the new audio tokens and preserve the model’s textual capabilities, the model is then trained on 128B tokens of text data and 128B tokens of audio data. Specifically, audio data includes 80B, 32B and 16B tokens of TTS, speech-to-speech conversation and utterance-level text-speech interleaved continuation data respectively. The sequence length is increased to 16,384. And the learning rates of the LLM, adaptor, embedding layer and output layer are set to $2\times10^{-5}$, $5\times10^{-5}$, $5\times10^{-5}$, and $4\times10^{-5}$ respectively.

We then introduce our main pre-training process and further train the model on another 800B tokens of text and audio data. We unify the learning rates to $2\times10^{-5}$ and employ 400B tokens of textual data and 42B, 120B, 8B, 30B, 5B, 45B and 150B tokens of ASR, TTS, speech-to-text translation, text-to-speech translation, speech-to-text continuation, utterance-level text-speech interleaved continuation and speech-to-speech conversation data respectively.

We finally employ 200B tokens of high-quality text and audio data to introduce a wider array of tasks and cooldown the model. We employ 24.6B, 12.4B, 2.4B, and 3.6B tokens of audio data for multilingual and dialectal ASR, TTS, paralinguistic information understanding, speech-to-text translation respectively. Besides, we develop a conversational speech synthesis pipeline to synthesize 6B, 15B and 36B tokens of audio data for speech-to-speech translation, utterance-level text-speech interleaved conversation and speech-to-speech conversation. To ensure the vocal diversity in the synthesized speech, the system references a library of approximately 50k unique speakers. We balance the audio data with 100B tokens of high-quality text data and the learning rate decays from $2\times10^{-5}$ to $5\times10^{-6}$.

After this comprehensive pre-training procedure, the model has acquired strong audio understanding and generation capabilities while maintaining its textual performance inherited from the initial textual LLM.

## 3.3 Supervised fine-tuning

We subsequently perform a large-scale, multi-task supervised fine-tuning (SFT) procedure to instruct the model to follow human intention in fluid conversations and master core tasks. We select audio data from open-source and proprietary data to ensure broad coverage and high quality. The model is trained on 4B tokens of text and audio data for a single epoch. And the learning rate decays from $10^{-5}$ to $10^{-6}$.

Specifically, we leverage extensive corpora such as GigaSpeech , WenetSpeech , and other in-house data to enhance the model’s performance in multilingual and multi-dialect ASR scenarios. We reformat existing datasets for audio event classification and audio captioning, such as AudioSet  and AudioCaps , into speech question-answer pairs for audio understanding. To capture paralinguistic information beyond just semantics, we introduce a detailed speech captioning task and build an in-house dataset, requiring the model to generate comprehensive textual descriptions encompassing 11 paralinguistic and environmental aspects.

We employ high-quality, professionally labeled data collected in-house for TTS. We utilize the Chinese-to-English and English-to-Chinese subsets from the CoVoST 2  dataset for speech-to-speech translation.

We leverage high-quality in-house textual data for classic text-to-text conversation. Multiple LLMs are then employed to rewrite these text conversations as dialogue scripts with a more natural, colloquial style. We randomly insert emotion and speed instructions into the generated scripts to enable basic emotion and speaking style control. The scripts are then synthesized into speech conversations using our conversation synthesis pipeline.

We construct approximately 1K dialogue scripts in text for each type of external tools. Within these scripts, instructions with explicit or implicit tool invocation intentions and their corresponding statements are inserted into common dialogues. The scripts are then synthesized into speech conversations using our conversation synthesis pipeline.

Besides, we construct and employ two reasoning-centric datasets during SFT to cold-start the subsequent reinforcement learning process. First, we build a dataset to enable and robust audio understanding in complex acoustic scenarios, by combining multiple audios from AudioSet and AudioCaps, thereby creating intricate acoustic environments. To better address and respond to the paralinguistic information in speech conversations, we synthesize a speech conversation dataset with our conversation synthesis pipeline, based on dialogue scripts with appropriate emotion descriptions generated from textual LLMs. Subsequently, a textual LLM with reasoning capabilities is employed to produce question–answer pairs with explicit step-by-step reasoning traces, according to the audio mixing recipes or the generated dialogue scripts.

## 3.4 Reinforcement learning

To enhance the model’s reasoning capabilities in audio understanding and speech interaction, we implement a multi-stage reinforcement learning strategy. We leverage our reasoning-centric datasets from SFT and utilize two stages of proximal policy optimization (PPO)  to optimize reasoning efficiency for real-time audio engagement. In the first stage, a binary reward function is employed to limit the thinking sequence length to a predefined maximum. This reward function assigns a value of 1 for reasoning that is appropriately concise (neither empty nor excessively long) and 0 otherwise. Training is conducted for 60 iterations with a global batch size of 64, using an actor learning rate of $1 \times 10^{-6}$ and a critic learning rate of $2.5 \times 10^{-6}$. The second stage transitions from binary rewards to learned preference scoring, utilizing a trained reward model to evaluate response quality. This stage involves an additional 120 iterations while maintaining the same batch size and learning rate settings. Finally, we incorporate group relative policy optimization (GRPO)  for 400 iterations to further improve the model’s audio perceptual abilities.

# 4 Evaluation

## 4.1 Automatic speech recognition

As the most critical component of audio understanding and speech interaction, we first evaluate the model’s capability in automatic speech recognition. We evaluate Step-Audio 2 across six Chinese test sets, four English test sets, three multilingual test sets (Japanese, Cantonese, Arabic), and six in-house Chinese dialect and accented Mandarin test sets. For comparative analysis, we utilize top-performing models from both open-source and commercial domains as baselines, including Doubao LLM ASR[^1], GPT-4o Transcribe[^2], Kimi-Audio , and Qwen-Omni. We prefer GPT-4o Transcribe than GPT-4o Audio since the formers provide stronger results. Notably, Doubao LLM ASR and GPT-4o Transcribe represent specialized ASR systems that achieve leading-edge performance.

We evaluate all the models without specifying language[^3] and summarize the results in Table 1. Step-Audio 2 outperforms existing open-source and commercial ASR models in both general English and Chinese recognition, achieving an average word error rate (WER) of 3.14% on English and an average character error rate (CER) of 3.08% on Chinese test sets. Moreover, Step-Audio 2 offers comparable results to GPT-4o Transcribe on Arabian and Japanese recognition, to Qwen-Omni on Cantonese recognition, demonstrating its capability in multilingual speech recognition. In addition, Step-Audio 2 achieves the lowest average CER among 4 in-house Chinese accented Mandarin and 2 dialect test sets. These results highlight the superiority of Step-Audio 2 in understanding the semantic information in speech.

| **Category** | **Test set** | **Doubao, LLM ASR** | **GPT-4o , Transcribe** | **Kimi-, Audio** | **Qwen-, Omni** | **Step-, Audio 2** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| **English** | Common Voice | 9.20 | 9.30 | 7.83 | 8.33 | **5.95** |
|  | FLEURS English | 7.22 | **2.71** | 4.47 | 5.05 | 3.03 |
|  | LibriSpeech clean | 2.92 | 1.75 | 1.49 | 2.93 | **1.17** |
|  | LibriSpeech other | 5.32 | 4.23 | 2.91 | 5.07 | **2.42** |
| 2-7 | **Average** | 6.17 | 4.50 | 4.18 | 5.35 | **3.14** |
| 1-7 **Chinese** | AISHELL | 0.98 | 3.52 | **0.64** | 1.17 | 0.63 |
|  | AISHELL-2 | 3.10 | 4.26 | 2.67 | 2.40 | **2.10** |
|  | FLEURS Chinese | 2.92 | **2.62** | 2.91 | 7.01 | 2.68 |
|  | KeSpeech phase1 | 6.48 | 26.80 | 5.11 | 6.45 | **3.63** |
|  | WenetSpeech meeting | 4.90 | 31.40 | 5.21 | 6.61 | **4.75** |
|  | WenetSpeech net | **4.46** | 15.71 | 5.93 | 5.24 | 4.67 |
| 2-7 | **Average** | 3.81 | 14.05 | 3.75 | 4.81 | **3.08** |
| 1-7 | FLEURS Arabian | N/A | **11.72** | N/A | 25.13 | 14.22 |
| **Multilingual** | Common Voice yue | 9.20 | 11.10 | 38.90 | **7.89** | 7.90 |
|  | FLEURS Japanese | N/A | **3.27** | N/A | 10.49 | 3.18 |
| 1-7 | Anhui accent | **8.83** | 50.55 | 22.17 | 18.73 | 10.61 |
|  | Guangdong accent | 4.99 | 7.83 | **3.76** | 4.03 | 3.81 |
|  | Guangxi accent | 3.37 | 7.09 | 4.29 | **3.35** | 4.11 |
| **In-house** | Shanxi accent | 20.26 | 55.03 | 34.71 | 25.95 | **12.44** |
|  | Sichuan dialect | **3.01** | 32.85 | 5.26 | 5.61 | 4.35 |
|  | Shanghai dialect | 47.49 | 89.58 | 82.90 | 58.74 | **17.77** |
| 2-7 | **Average** | 14.66 | 40.49 | 25.52 | 19.40 | **8.85** |

Table 1: Comparison between Doubao LLM ASR, GPT-4o Transcribe, Kimi-Audio, Qwen-Omni and Step-Audio 2, on character (for Chinese, Cantonese and Japanese) and word (for Arabian and English) error rates among multiple ASR test sets. N/A indicates that the language is not supported.

## 4.2 Paralinguistic information understanding

We then evaluate how Step-Audio 2 understands the paralinguistic information in speech beyond the semantic information. To this end, we introduce StepEval-Audio-Paralinguistic, a speech-to-speech benchmark that evaluates the model’s understanding of paralinguistic information across 11 dimensions using single-turn question answering.

StepEval-Audio-Paralinguistic comprises 550 speech samples evenly distributed across 11 tasks. We initially collect 400 Chinese speech clips for 8 of these tasks from public podcast recordings, encompassing gender, age, timbre, emotion, pitch, rhythm, speaking speed, speaking style, and vocal activity prediction or description. For sound event, scenario, and vocal sound detection or description, we source 50 event-related, 50 environmental, and 50 vocal sounds from AudioSet , CochlScene , and VocalSound , respectively. All original recordings are shorter than 30 seconds and uniformly resampled to 24,000 Hz, with annotations provided by professional groups in open-set natural language.

We then generate textual questions and answers based on the ground-truth annotations for each task with textual LLMs. For the first 8 tasks, we use the input speech as a prompt to clone a synthesized question speech and randomly concatenate the question before or after the original speech. For the remaining 3 tasks, we further mix these audios with synthesized speeches before question concatenation, creating more challenging test samples.

We also establish an automatic evaluation protocol for StepEval-Audio-Paralinguistic, which initially transcribes model outputs into text using ASR, followed by automatic judgment with a textual LLM. More information, along with the complete StepEval-Audio-Paralinguistic test set and evaluation code, is available at <https://github.com/stepfun-ai/Step-Audio2> to foster further research on paralinguistic information understanding.

We evaluate GPT-4o Audio, Kimi-Audio, Qwen-Omni, Step-Audio-AQAA, and Step-Audio 2 using the StepEval-Audio-Paralinguistic benchmark, with results presented in Table 2. The experimental results highlight the comprehensive capabilities of Step-Audio 2 in understanding various paralinguistic information, achieving an average accuracy of 83.09, which is a significant improvement over other baseline models.

| **Model** | **Avg.** | **Gender** | **Age** | **Timbre** | **Scenario** | **Event** |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **GPT-4o Audio** | 43.45 | 18 | 42 | 34 | 22 | 14 |  |  |  |  |  |  |
| **Kimi-Audio** | 49.64 | 94 | 50 | 10 | 30 | 48 |  |  |  |  |  |  |
| **Qwen-Omni** | 44.18 | 40 | 50 | 16 | 28 | 42 |  |  |  |  |  |  |
| **Step-Audio-AQAA** | 36.91 | 70 | 66 | 18 | 14 | 14 |  |  |  |  |  |  |
| **Step-Audio 2** | **83.09** | **100** | **96** | **82** | **78** | **60** |  |  |  |  |  |  |
| **Model** | **Emotion** | **Pitch** | **Rhythm** | **Speed** | **Style** | **Vocal** |  |  |  |  |  |  |
| **GPT-4o Audio** | 82 | 40 | 60 | 58 | 64 | 44 |  |  |  |  |  |  |
| **Kimi-Audio** | 66 | 56 | 40 | 44 | 54 | 54 |  |  |  |  |  |  |
| **Qwen-Omni** | 76 | 32 | 54 | 50 | 50 | 48 |  |  |  |  |  |  |
| **Step-Audio-AQAA** | 40 | 38 | 48 | 54 | 44 | 0 |  |  |  |  |  |  |
| **Step-Audio 2** | **86** | **82** | **86** | **88** | **88** | **68** |  |  |  |  |  |  |

Table 2: Comparison between GPT-4o Audio, Kimi-Audio, Qwen-Omni, Step-Audio-AQAA and Step-Audio 2 on StepEval-Audio-Paralinguistic.

## 4.3 Audio understanding

We then assess Step-Audio 2’s general audio comprehension across sound, speech, and music using the latest version of the MMAU benchmark [^4].

As baselines, we employ Audio Flamingo 3, Gemini 2.5 Pro, GPT-4o Audio, Kimi-Audio, Omni-R1 , Qwen2.5-Omni, and Step-Audio-AQAA. We obtain the reported results for Audio Flamingo 3, Omni-R1, and Qwen2.5-Omni from their original papers. The results of Gemini 2.5 Pro are obtained from the official website of MMAU. And we re-evaluate GPT-4o Audio, Kimi-Audio and Step-Audio-AQAA due to the recent update of the MMAU benchmark.

The results are summarized in Table 3. Step-Audio 2 achieves the highest average score of 78.0, followed by Omni-R1 and Audio Flamingo 3, both of which are specialized approaches in audio understanding. Specifically, Step-Audio 2 yields the best results in sound and speech tracks and on par results with the best in music track, demonstrating its versatility and robustness across different audio domains.

| **Model**            | **Avg.** | **Sound** | **Speech** | **Music** |
|:---------------------|:--------:|:---------:|:----------:|:---------:|
| **Audio Flamingo 3** |   73.1   |   76.9    |    66.1    | **73.9**  |
| **Gemini 2.5 Pro**   |   71.6   |   75.1    |    71.5    |   68.3    |
| **GPT-4o Audio**     |   58.1   |   58.0    |    64.6    |   51.8    |
| **Kimi-Audio**       |   69.6   |   79.0    |    65.5    |   64.4    |
| **Omni-R1**          |   77.0   |   81.7    |    76.0    |   73.4    |
| **Qwen2.5-Omni**     |   71.5   |   78.1    |    70.6    |   65.9    |
| **Step-Audio-AQAA**  |   49.7   |   50.5    |    51.4    |   47.3    |
| **Step-Audio 2**     | **78.0** | **83.5**  |  **76.9**  |   73.7    |

Table 3: Comparison between Audio Flamingo 3, Gemini 2.5 Pro, GPT-4o Audio, Kimi-Audio, Omni-R1, Qwen2.5-Omni, Step-Audio-AQAA and Step-Audio 2 on MMAU.

## 4.4 Speech translation

We evaluate the model’s bidirectional Chinese-English speech translation capabilities using two benchmarks: speech-to-text translation (S2TT) on CoVoST 2  and speech-to-speech translation (S2ST) on CVSS . Additionally, we use the reported results of Qwen2.5-Omni for CoVoST 2, while for CVSS, we employ Qwen-Omni as a baseline. Kimi-Audio is excluded because it consistently ignores prompts and performs ASR instead of translation. Using BLEU as the evaluation metric, the results in Table 4 demonstrate that Step-Audio 2 achieves superior performance in Chinese-English bidirectional translations, obtaining the highest average score on both the CoVoST 2 and CVSS test sets.

| **Model** | **CoVoST 2 (Speech-to-text translation)** |  |  |
|:---|:--:|:--:|:--:|
| 2-4 | **Avg.** | **English-to-Chinese** | **Chinese-to-English** |
| **GPT-4o Audio** | 29.61 | 40.20 | 19.01 |
| **Qwen2.5-Omni** | 35.40 | 41.40 | 29.40 |
| **Step-Audio-AQAA** | 28.57 | 37.71 | 19.43 |
| **Step-Audio 2** | **39.26** | **49.01** | **29.51** |
| **Model** | **CVSS (Speech-to-speech translation)** |  |  |
| 2-4 | **Avg.** | **English-to-Chinese** | **Chinese-to-English** |
| **GPT-4o Audio** | 23.68 | 20.07 | **27.29** |
| **Qwen-Omni** | 15.35 | 8.04 | 22.66 |
| **Step-Audio-AQAA** | 27.36 | 30.74 | 23.98 |
| **Step-Audio 2** | **30.87** | **34.83** | 26.92 |

Table 4: Comparison of BLEU scores between GPT-4o Audio, Qwen2.5-Omni, Qwen-Omni, Step-Audio-AQAA and Step-Audio 2 on speech-to-text and speech-to-speech translation.

## 4.5 Tool calling

To address the gap in the availability of suitable test sets for tool calling in speech conversations, we introduce StepEval-Audio-Toolcall, a test set that evaluates the model’s ability in tool invocation, selection and parameter extraction under Chinese speech conversations.

We employ a textual LLM to generate 200 multi-turn dialogue scripts for each kind of tool. Each script contains 3-6 turns of inputs and outputs, in which previous turns may or may not include tool calling statements, but the final input must contain a calling intention to a specific external tool. We then balance the samples with an equal number of negative samples for each kind of tools, in which the final speech input either has no tool calling intention or intention to call on other kinds of tools. Subsequently, we synthesize these scripts into speeches with our conversation synthesis pipeline. And we propose an automatic evaluation protocol to employ Qwen3-32B to automatically examine the output and tool calling statements. We release StepEval-Audio-Toolcall including the original scripts, synthesized speech conversations and the corresponding evaluation script in <https://github.com/stepfun-ai/Step-Audio2>.

Despite that there is no other LALM that provides custom tool calling, we employ Qwen3-32B as a baseline to illustrate how Step-Audio 2 manages external tools in comparison to textual LLMs. As shown in Table 5, Step-Audio 2 achieves on par with tool calling accuracy with textual LLMs even with speech input. Notably, Step-Audio 2 significantly outperforms Qwen3-32B in accurately calling our innovative audio search tool, highlighting its specialty as a multi-modal LLM than textual LLMs.

| **Model** | **Objective** | **Metric** | **Audio search** | **Date & Time$^\ddagger$** | **Weather** | **Web search** |
|:---|:---|:--:|:--:|:--:|:--:|:--:|
|  | **Trigger** | **Precision / Recall** | 67.5 / 98.5 | 98.4 / 100.0 | 90.1 / 100.0 | 86.8 / 98.5 |
| **Qwen3-32B**$^\dagger$ | **Type** | **Accuracy** | 100.0 | 100.0 | 98.5 | 98.5 |
|  | **Parameter** | **Accuracy** | 100.0 | N/A | 100.0 | 100.0 |
| 2-7 | **Trigger** | **Precision / Recall** | 86.8 / 99.5 | 96.9 / 98.4 | 92.2 / 100.0 | 88.4 / 95.5 |
| **Step-Audio 2** | **Type** | **Accuracy** | 100.0 | 100.0 | 90.5 | 98.4 |
|  | **Parameter** | **Accuracy** | 100.0 | N/A | 100.0 | 100.0 |

Table 5: Comparison between Step-Audio 2 and Qwen3-32B on StepEval-Audio-Toolcall. $^\dagger$Qwen3-32B is evaluated with text inputs. $^\ddagger$Date and time tools have no parameter.

## 4.6 Speech-to-speech conversation

We finally employ URO-Bench to evaluate Step-Audio 2 and other open-source and commercial LALMs, including GPT-4o Audio, Kimi-Audio, Qwen-Omni, and Step-Audio-AQAA. URO-Bench consists of multiple datasets on two difficulty tracks, evaluating the model’s understanding, reasoning and oral conversation abilities, such as ASR, instruction following, commonsense knowledge, mathematics, and speech naturalness, emotion and speaking styles expressions. We follow the ASR-mediated procedure in URO-Bench for evaluation, employing Whisper for ASR and GPT-4o-mini for automatic judging.

As demonstrated in Table 6, Step-Audio 2 significantly outperforms existing large audio language models, including GPT-4o Audio, in Chinese speech-to-speech conversation scenarios, achieving the highest average scores of 83.32 on the basic track and 68.25 on the pro track. In English speech-to-speech conversations, while Step-Audio 2 is slightly outperformed by GPT-4o Audio, it provides very competitive results and exceeds the other approaches.

| **Model** | **Language** | **Basic** | **Pro** |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-6 (lr)7-10 |  | **Avg.** | **U.** | **R.** | **O.** | **Avg.** | **U.** | **R.** | **O.** |
| **GPT-4o Audio** | **Chinese** | 78.59 | 89.40 | 65.48 | 85.24 | 67.10 | 70.60 | 57.22 | 70.20 |
| **Kimi-Audio** |  | 73.59 | 79.34 | 64.66 | 79.75 | 66.07 | 60.44 | 59.29 | **76.21** |
| **Qwen-Omni** |  | 68.98 | 59.66 | 69.74 | 77.27 | 59.11 | 59.01 | 59.82 | 58.74 |
| **Step-Audio-AQAA** |  | 74.71 | 87.61 | 59.63 | 81.93 | 65.61 | 74.76 | 47.29 | 68.97 |
| **Step-Audio 2** |  | **83.32** | **91.05** | **75.45** | **86.08** | **68.25** | **74.78** | **63.18** | 65.10 |
| **GPT-4o Audio** | **English** | **84.54** | 90.18 | 75.90 | **90.41** | **67.51** | 60.65 | 64.36 | **78.46** |
| **Kimi-Audio** |  | 60.04 | 83.36 | 42.31 | 60.36 | 49.79 | 50.32 | 40.59 | 56.04 |
| **Qwen-Omni** |  | 70.58 | 66.29 | 69.62 | 76.16 | 50.99 | 44.51 | 63.88 | 49.41 |
| **Step-Audio-AQAA** |  | 71.11 | 90.15 | 56.12 | 72.06 | 52.01 | 44.25 | 54.54 | 59.81 |
| **Step-Audio 2** |  | 83.90 | **92.72** | **76.51** | 84.92 | 66.07 | **64.86** | **67.75** | 66.33 |

Table 6: Comparison between GPT-4o Audio, Kimi-Audio, Qwen-Omni, Step-Audio-AQAA and Step-Audio 2 on the URO-Bench. U. R. O. stands for understanding, reasoning, and oral conversation, respectively.

# 5 Conclusion

We introduce Step-Audio 2, an end-to-end large audio language model designed for enterprise speech and audio understanding, as well as intelligent speech interaction. Step-Audio 2 leverages a latent audio encoder and reinforcement learning to enhance its speech and audio comprehension capabilities. Furthermore, by integrating the generation of discrete audio tokens into language modeling, Step-Audio 2 achieves genuine end-to-end speech interaction and improves its responsiveness to paralinguistic information, such as speaking styles and emotions. Step-Audio 2 is also capable of utilizing external tools including web search and audio search for multi-modal RAG. Trained on 8 million hours of speeches and audios, Step-Audio 2 demonstrates state-of-the-art performance across various tasks, including ASR, audio understanding, speech translation, and general speech conversation, outperforming both open-source and commercial solutions.

# Appendix

# A Contributors

The contributors are list in alphabet order.

## A.1 Core contributors

#### Model

Boyong Wu, Chao Yan, Chen Hu, Cheng Yi, Chengli Feng, Fei Tian, Feiyu Shen, Gang Yu, Haoyang Zhang, Jingbei Li, Mingrui Chen, Peng Liu, Wang You, Xiangyu (Tony) Zhang, Xingyuan Li, Xuerui Yang, Yayue Deng, Yechang Huang, Yuxin Li, Yuxin Zhang, Zhao You

#### Infrastructure

Brian Li, Changyi Wan, Hanpeng Hu, Jiangjie Zhen, Siyu Chen, Song Yuan, Xuelin Zhang, Yimin Jiang, Yu Zhou, Yuxiang Yang

#### Data and evaluation

Bingxin Li, Buyun Ma, Changhe Song, Dongqing Pang, Guoqiang Hu, Haiyang Sun, Kang An, Na Wang, Shuli Gao, Wei Ji, Wen Li, Wen Sun, Xuan Wen, Yong Ren, Yuankai Ma, Yufan Lu

## A.2 Contributors

Bin Wang, Bo Li, Changxin Miao, Che Liu, Chen Xu, Dapeng Shi, Dingyuan Hu, Donghang Wu, Enle Liu, Guanzhe Huang, Gulin Yan, Han Zhang, Hao Nie, Haonan Jia, Hongyu Zhou, Jianjian Sun, Jiaoren Wu, Jie Wu, Jie Yang, Jin Yang, Junzhe Lin, Kaixiang Li, Lei Yang, Liying Shi, Li Zhou, Longlong Gu, Ming Li, Mingliang Li, Mingxiao Li, Nan Wu, Qi Han, Qinyuan Tan, Shaoliang Pang, Shengjie Fan, Siqi Liu, Tiancheng Cao, Wanying Lu, Wenqing He, Wuxun Xie, Xu Zhao, Xueqi Li, Yanbo Yu, Yang Yang, Yi Liu, Yifan Lu, Yilei Wang, Yuanhao Ding, Yuanwei Liang, Yuanwei Lu, Yuchu Luo, Yuhe Yin, Yumeng Zhan, Yuxiang Zhang, Zidong Yang, Zixin Zhang

## A.3 Sponsors

Binxing Jiao, Daxin Jiang, Heung-Yeung Shum, Jiansheng Chen, Jing Li, Xiangyu Zhang, Yibo Zhu

## A.4 External contributors

#### Nanyang Technological University (NTU), Singapore

Eng Siong Chng, Hexin Liu

# B Introduction and evaluation results of Step-Audio 2 mini

We are pleased to release Step-Audio 2 mini, a special open-source version of Step-Audio 2, available at <https://github.com/stepfun-ai/Step-Audio2>. Step-Audio 2 mini employs the encoder from Qwen2-Audio as its audio encoder and is initialized with Qwen2.5-7B. Step-Audio 2 mini is trained on the same dataset as Step-Audio 2, but it is limited to utilize only the web search tool.

Step-Audio 2 mini is a more developer-friendly variant of Step-Audio 2, with a parameter count for fair comparisons with open-source models including Qwen-Omni and Kimi-Audio. Evaluation results[^5] demonstrate that Step-Audio 2 mini delivers on par results with Step-Audio 2, exceeding most open-source and commercial models such as GPT-4o Audio.

## B.1 Automatic speech recognition

| **Category** | **Test set** | **Doubao, LLM ASR** | **GPT-4o , Transcribe** | **Kimi-, Audio** | **Qwen-, Omni** | **Step-, Audio 2** | **Step-Audio, 2 mini** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **English** | Common Voice | 9.20 | 9.30 | 7.83 | 8.33 | **5.95** | 6.76 |
|  | FLEURS English | 7.22 | **2.71** | 4.47 | 5.05 | 3.03 | 3.05 |
|  | LibriSpeech clean | 2.92 | 1.75 | 1.49 | 2.93 | **1.17** | 1.33 |
|  | LibriSpeech other | 5.32 | 4.23 | 2.91 | 5.07 | **2.42** | 2.86 |
| 2-8 | **Average** | 6.17 | 4.50 | 4.18 | 5.35 | **3.14** | 3.50 |
| 1-8 **Chinese** | AISHELL | 0.98 | 3.52 | 0.64 | 1.17 | **0.63** | 0.78 |
|  | AISHELL-2 | 3.10 | 4.26 | 2.67 | 2.40 | **2.10** | 2.16 |
|  | FLEURS Chinese | 2.92 | 2.62 | 2.91 | 7.01 | 2.68 | **2.53** |
|  | KeSpeech phase1 | 6.48 | 26.80 | 5.11 | 6.45 | **3.63** | 3.97 |
|  | WenetSpeech meeting | 4.90 | 31.40 | 5.21 | 6.61 | **4.75** | 4.87 |
|  | WenetSpeech net | **4.46** | 15.71 | 5.93 | 5.24 | 4.67 | 4.82 |
| 2-8 | **Average** | 3.81 | 14.05 | 3.75 | 4.81 | **3.08** | 3.19 |
| 1-8 | FLEURS Arabian | N/A | **11.72** | N/A | 25.13 | 14.22 | 16.46 |
| **Multilingual** | Common Voice yue | 9.20 | 11.10 | 38.90 | **7.89** | 7.90 | 8.32 |
|  | FLEURS Japanese | N/A | 3.27 | N/A | 10.49 | **3.18** | 4.67 |
| 1-8 | Anhui accent | **8.83** | 50.55 | 22.17 | 18.73 | 10.61 | 11.65 |
|  | Guangdong accent | 4.99 | 7.83 | **3.76** | 4.03 | 3.81 | 4.44 |
|  | Guangxi accent | 3.37 | 7.09 | 4.29 | **3.35** | 4.11 | 3.51 |
| **In-house** | Shanxi accent | 20.26 | 55.03 | 34.71 | 25.95 | **12.44** | 15.60 |
|  | Sichuan dialect | **3.01** | 32.85 | 5.26 | 5.61 | 4.35 | 4.57 |
|  | Shanghai dialect | 47.49 | 89.58 | 82.90 | 58.74 | **17.77** | 19.30 |
| 2-8 | **Average** | 14.66 | 40.49 | 25.52 | 19.40 | **8.85** | 9.85 |

Table 7: Comparison between Doubao LLM ASR, GPT-4o Transcribe, Kimi-Audio, Qwen-Omni, Step-Audio 2 and Step-Audio 2 mini, on character (for Chinese, Cantonese and Japanese) and word (for Arabian and English) error rates among multiple ASR test sets. N/A indicates that the language is not supported.

## B.2 Paralinguistic information understanding

| **Model** | **Avg.** | **Gender** | **Age** | **Timbre** | **Scenario** | **Event** |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **GPT-4o Audio** | 43.45 | 18 | 42 | 34 | 22 | 14 |  |  |  |  |  |  |
| **Kimi-Audio** | 49.64 | 94 | 50 | 10 | 30 | 48 |  |  |  |  |  |  |
| **Qwen-Omni** | 44.18 | 40 | 50 | 16 | 28 | 42 |  |  |  |  |  |  |
| **Step-Audio-AQAA** | 36.91 | 70 | 66 | 18 | 14 | 14 |  |  |  |  |  |  |
| **Step-Audio 2** | **83.09** | **100** | **96** | **82** | **78** | **60** |  |  |  |  |  |  |
| **Step-Audio 2 mini** | 80.00 | **100** | 94 | 80 | **78** | **60** |  |  |  |  |  |  |
| **Model** | **Emotion** | **Pitch** | **Rhythm** | **Speed** | **Style** | **Vocal** |  |  |  |  |  |  |
| **GPT-4o Audio** | 82 | 40 | 60 | 58 | 64 | 44 |  |  |  |  |  |  |
| **Kimi-Audio** | 66 | 56 | 40 | 44 | 54 | 54 |  |  |  |  |  |  |
| **Qwen-Omni** | 76 | 32 | 54 | 50 | 50 | 48 |  |  |  |  |  |  |
| **Step-Audio-AQAA** | 40 | 38 | 48 | 54 | 44 | 0 |  |  |  |  |  |  |
| **Step-Audio 2** | **86** | **82** | **86** | **88** | **88** | 68 |  |  |  |  |  |  |
| **Step-Audio 2 mini** | 82 | **82** | 68 | 74 | 86 | **76** |  |  |  |  |  |  |

Table 8: Comparison between GPT-4o Audio, Kimi-Audio, Qwen-Omni, Step-Audio-AQAA, Step-Audio 2 and Step-Audio 2 mini on StepEval-Audio-Paralinguistic.

## B.3 Audio understanding

| **Model**             | **Avg.** | **Sound** | **Speech** | **Music** |
|:----------------------|:--------:|:---------:|:----------:|:---------:|
| **Audio Flamingo 3**  |   73.1   |   76.9    |    66.1    | **73.9**  |
| **Gemini 2.5 Pro**    |   71.6   |   75.1    |    71.5    |   68.3    |
| **GPT-4o Audio**      |   58.1   |   58.0    |    64.6    |   51.8    |
| **Kimi-Audio**        |   69.6   |   79.0    |    65.5    |   64.4    |
| **Omni-R1**           |   77.0   |   81.7    |    76.0    |   73.4    |
| **Qwen2.5-Omni**      |   71.5   |   78.1    |    70.6    |   65.9    |
| **Step-Audio-AQAA**   |   49.7   |   50.5    |    51.4    |   47.3    |
| **Step-Audio 2**      | **78.0** | **83.5**  |  **76.9**  |   73.7    |
| **Step-Audio 2 mini** |   73.2   |   76.6    |    71.5    |   71.6    |

Table 9: Comparison between Audio Flamingo 3, Gemini 2.5 Pro, GPT-4o Audio, Kimi-Audio, Omni-R1, Qwen2.5-Omni, Step-Audio-AQAA, Step-Audio 2 and Step-Audio 2 mini on MMAU.

## B.4 Speech translation

| **Model** | **CoVoST 2 (Speech-to-text translation)** |  |  |
|:---|:--:|:--:|:--:|
| 2-4 | **Avg.** | **English-to-Chinese** | **Chinese-to-English** |
| **GPT-4o Audio** | 29.61 | 40.20 | 19.01 |
| **Qwen2.5-Omni** | 35.40 | 41.40 | 29.40 |
| **Step-Audio-AQAA** | 28.57 | 37.71 | 19.43 |
| **Step-Audio 2** | 39.26 | 49.01 | **29.51** |
| **Step-Audio 2 mini** | **39.29** | **49.12** | 29.47 |
| **Model** | **CVSS (Speech-to-speech translation)** |  |  |
| 2-4 | **Avg.** | **English-to-Chinese** | **Chinese-to-English** |
| **GPT-4o Audio** | 23.68 | 20.07 | **27.29** |
| **Qwen-Omni** | 15.35 | 8.04 | 22.66 |
| **Step-Audio-AQAA** | 27.36 | 30.74 | 23.98 |
| **Step-Audio 2** | **30.87** | **34.83** | 26.92 |
| **Step-Audio 2 mini** | 29.08 | 32.81 | 25.35 |

Table 10: Comparison of BLEU scores between GPT-4o Audio, Qwen2.5-Omni, Qwen-Omni, Step-Audio-AQAA, Step-Audio 2 and Step-Audio 2 mini on speech-to-text and speech-to-speech translation.

## B.5 Speech-to-speech conversation

| **Model** | **Language** | **Basic** | **Pro** |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-6 (lr)7-10 |  | **Avg.** | **U.** | **R.** | **O.** | **Avg.** | **U.** | **R.** | **O.** |
| **GPT-4o Audio** | **Chinese** | 78.59 | 89.40 | 65.48 | 85.24 | 67.10 | 70.60 | 57.22 | 70.20 |
| **Kimi-Audio** |  | 73.59 | 79.34 | 64.66 | 79.75 | 66.07 | 60.44 | 59.29 | **76.21** |
| **Qwen-Omni** |  | 68.98 | 59.66 | 69.74 | 77.27 | 59.11 | 59.01 | 59.82 | 58.74 |
| **Step-Audio-AQAA** |  | 74.71 | 87.61 | 59.63 | 81.93 | 65.61 | 74.76 | 47.29 | 68.97 |
| **Step-Audio 2** |  | **83.32** | **91.05** | **75.45** | **86.08** | 68.25 | 74.78 | **63.18** | 65.10 |
| **Step-Audio 2 mini** |  | 77.81 | 89.19 | 64.53 | 84.12 | **69.57** | **76.84** | 58.90 | 69.42 |
| **GPT-4o Audio** | **English** | **84.54** | 90.18 | 75.90 | **90.41** | **67.51** | 60.65 | 64.36 | **78.46** |
| **Kimi-Audio** |  | 60.04 | 83.36 | 42.31 | 60.36 | 49.79 | 50.32 | 40.59 | 56.04 |
| **Qwen-Omni** |  | 70.58 | 66.29 | 69.62 | 76.16 | 50.99 | 44.51 | 63.88 | 49.41 |
| **Step-Audio-AQAA** |  | 71.11 | 90.15 | 56.12 | 72.06 | 52.01 | 44.25 | 54.54 | 59.81 |
| **Step-Audio 2** |  | 83.90 | **92.72** | **76.51** | 84.92 | 66.07 | **64.86** | **67.75** | 66.33 |
| **Step-Audio 2 mini** |  | 74.36 | 90.07 | 60.12 | 77.65 | 61.25 | 58.79 | 61.94 | 63.80 |

Table 11: Comparison between GPT-4o Audio, Kimi-Audio, Qwen-Omni, Step-Audio-AQAA, Step-Audio 2 and Step-Audio 2 mini on the URO-Bench. U. R. O. stands for understanding, reasoning, and oral conversation, respectively.

## References

Philip Anastassiou, Jiawei Chen, Jitong Chen, Yuanzhe Chen, Zhuo Chen, Ziyi Chen, Jian Cong, Lelai Deng et al. Seed-tts: A family of high-quality versatile speech generation models. *arXiv preprint arXiv:2406.02430*, 2024.

Rohan Anil, Andrew M. Dai, Orhan Firat, Melvin Johnson, Dmitry Lepikhin, Alexandre Passos, Siamak Shakeri, Emanuel Taropa et al. PaLM 2 Technical Report. 2023.

Alexei Baevski, Henry Zhou, Abdelrahman Mohamed, Michael Auli. wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. 2020.

Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge et al. Qwen Technical Report. 2023.

Ye Bai, Jingping Chen, Jitong Chen, Wei Chen, Zhuo Chen, Chuang Ding, Linhao Dong, Qianqian Dong et al. Seed-asr: Understanding diverse speech and contexts with llm-based speech recognition. *arXiv preprint arXiv:2407.04675*, 2024.

James Betker. Better speech synthesis through scaling. 2023.

Zalán Borsos, Raphaël Marinier, Damien Vincent, Eugene Kharitonov, Olivier Pietquin, Matt Sharifi, Dominik Roblek, Olivier Teboul et al. Audiolm: a language modeling approach to audio generation. *IEEE/ACM transactions on audio, speech, and language processing*, 2023.

Guoguo Chen, Shuzhou Chai, Guan-Bo Wang, Jiayu Du, Wei-Qiang Zhang, Chao Weng, Dan Su, Daniel Povey et al. GigaSpeech: An Evolving, Multi-Domain ASR Corpus with 10,000 Hours of Transcribed Audio. *Interspeech 2021*, 2021.

Qian Chen, Yafeng Chen, Yanni Chen, Mengzhe Chen, Yingda Chen, Chong Deng, Zhihao Du, Ruize Gao et al. Minmo: A multimodal large language model for seamless voice interaction. *arXiv preprint arXiv:2501.06282*, 2025.

Sanyuan Chen, Yu Wu, Chengyi Wang, Shujie Liu, Daniel Tompkins, Zhuo Chen, Furu Wei. BEATs: Audio Pre-Training with Acoustic Tokenizers. 2022.

Sanyuan Chen, Chengyi Wang, Zhengyang Chen, Yu Wu, Shujie Liu, Zhuo Chen, Jinyu Li, Naoyuki Kanda et al. WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing. *IEEE Journal of Selected Topics in Signal Processing*, 2022.

Yunfei Chu, Jin Xu, Xiaohuan Zhou, Qian Yang, Shiliang Zhang, Zhijie Yan, Chang Zhou, Jingren Zhou et al. Qwen-audio: Advancing universal audio understanding via unified large-scale audio-language models. *arXiv preprint arXiv:2311.07919*, 2023.

Yunfei Chu, Jin Xu, Qian Yang, Haojie Wei, Xipin Wei, Zhifang Guo, Yichong Leng, Yuanjun Lv et al. Qwen2-audio technical report. *arXiv preprint arXiv:2407.10759*, 2024.

Jade Copet, Felix Kreuk, Itai Gat, Tal Remez, David Kant, Gabriel Synnaeve, Yossi Adi, Alexandre Défossez et al. Simple and Controllable Music Generation. 2024.

Alexandre Défossez, Jade Copet, Gabriel Synnaeve, Yossi Adi. High fidelity neural audio compression. *arXiv preprint arXiv:2210.13438*, 2022.

Alexandre Défossez, Laurent Mazaré, Manu Orsini, Amélie Royer, Patrick Pérez, Hervé Jégou, Edouard Grave, Neil Zeghidour et al. Moshi: a speech-text foundation model for real-time dialogue. *arXiv preprint arXiv:2410.00037*, 2024.

Soham Deshmukh, Benjamin Elizalde, Rita Singh, Huaming Wang. Pengi: An audio language model for audio tasks. *Advances in Neural Information Processing Systems*, 2023.

Ding Ding, Zeqian Ju, Yichong Leng, Songxiang Liu, Tong Liu, Zeyu Shang, Kai Shen, Wei Song et al. Kimi-audio technical report. *arXiv preprint arXiv:2504.18425*, 2025.

Zhihao Du, Yuxuan Wang, Qian Chen, Xian Shi, Xiang Lv, Tianyu Zhao, Zhifu Gao, Yexin Yang et al. Cosyvoice 2: Scalable streaming speech synthesis with large language models. *arXiv preprint arXiv:2412.10117*, 2024.

Zhihao Du, Qian Chen, Shiliang Zhang, Kai Hu, Heng Lu, Yexin Yang, Hangrui Hu, Siqi Zheng et al. CosyVoice: A Scalable Multilingual Zero-shot Text-to-speech Synthesizer based on Supervised Semantic Tokens. 2024.

Qingkai Fang, Shoutao Guo, Yan Zhou, Zhengrui Ma, Shaolei Zhang, Yang Feng. Llama-omni: Seamless speech interaction with large language models. *arXiv preprint arXiv:2409.06666*, 2024.

Heting Gao, Hang Shao, Xiong Wang, Chaofan Qiu, Yunhang Shen, Siqi Cai, Yuchen Shi, Zihan Xu et al. LUCY: Linguistic Understanding and Control Yielding Early Stage of Her. 2025.

Jort F. Gemmeke, Daniel P. W. Ellis, Dylan Freedman, Aren Jansen, Wade Lawrence, R. Channing Moore, Manoj Plakal, Marvin Ritter et al. Audio Set: An ontology and human-labeled dataset for audio events. *2017 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 2017.

Sreyan Ghosh, Zhifeng Kong, Sonal Kumar, S Sakshi, Jaehyeon Kim, Wei Ping, Rafael Valle, Dinesh Manocha et al. Audio Flamingo 2: An Audio-Language Model with Long-Audio Understanding and Expert Reasoning Abilities. 2025.

Arushi Goel, Sreyan Ghosh, Jaehyeon Kim, Sonal Kumar, Zhifeng Kong, Sang-gil Lee, Chao-Han Huck Yang, Ramani Duraiswami et al. Audio Flamingo 3: Advancing Audio Intelligence with Fully Open Large Audio Language Models. 2025.

Yuan Gong, Jin Yu, James Glass. Vocalsound: A Dataset for Improving Human Vocal Sounds Recognition. *ICASSP 2022 - 2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 2022.

Yuan Gong, Alexander H Liu, Hongyin Luo, Leonid Karlinsky, James Glass. Joint audio and speech understanding. *2023 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)*, 2023.

Yuan Gong, Hongyin Luo, Alexander H Liu, Leonid Karlinsky, James Glass. Listen, think, and understand. *arXiv preprint arXiv:2305.10790*, 2023.

Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur et al. The Llama 3 Herd of Models. 2024.

Wei-Ning Hsu, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan Salakhutdinov, Abdelrahman Mohamed. HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units. 2021.

Ailin Huang, Bingxin Li, Bruce Wang, Boyong Wu, Chao Yan, Chengli Feng, Heng Wang, Hongyu Zhou et al. Step-Audio-AQAA: a Fully End-to-End Expressive Large Audio Language Model. *arXiv preprint arXiv:2506.08967*, 2025.

Ailin Huang, Boyong Wu, Bruce Wang, Chao Yan, Chen Hu, Chengli Feng, Fei Tian, Feiyu Shen et al. Step-audio: Unified understanding and generation in intelligent speech interaction. *arXiv preprint arXiv:2502.11946*, 2025.

Rongjie Huang, Mingze Li, Dongchao Yang, Jiatong Shi, Xuankai Chang, Zhenhui Ye, Yuning Wu, Zhiqing Hong et al. Audiogpt: Understanding and generating speech, music, sound, and talking head. *Proceedings of the AAAI Conference on Artificial Intelligence*, 2024.

Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda et al. Gpt-4o system card. *arXiv preprint arXiv:2410.21276*, 2024.

Il-Young Jeong, Jeongsoo Park. CochlScene: Acquisition of acoustic scene data using crowdsourcing. *2022 Asia-Pacific Signal and Information Processing Association Annual Summit and Conference (APSIPA ASC)*, 2022.

Shengpeng Ji, Ziyue Jiang, Wen Wang, Yifu Chen, Minghui Fang, Jialong Zuo, Qian Yang, Xize Cheng et al. Wavtokenizer: an efficient acoustic discrete codec tokenizer for audio language modeling. *arXiv preprint arXiv:2408.16532*, 2024.

Ye Jia, Michelle Tadmor Ramanovich, Quan Wang, Heiga Zen. CVSS Corpus and Massively Multilingual Speech-to-Speech Translation. 2022.

Ye Jia, Ron J Weiss, Fadi Biadsy, Wolfgang Macherey, Melvin Johnson, Zhifeng Chen, Yonghui Wu. Direct speech-to-speech translation with a sequence-to-sequence model. *arXiv preprint arXiv:1904.06037*, 2019.

Ye Jia, Michelle Tadmor Ramanovich, Tal Remez, Roi Pomerantz. Translatotron 2: High-quality direct speech-to-speech translation with voice preservation. *International conference on machine learning*, 2022.

Eugene Kharitonov, Damien Vincent, Zalán Borsos, Raphaël Marinier, Sertan Girgin, Olivier Pietquin, Matt Sharifi, Marco Tagliasacchi et al. Speak, Read and Prompt: High-Fidelity Text-to-Speech with Minimal Supervision. 2023.

Chris Dongjoo Kim, Byeongchang Kim, Hyunmin Lee, Gunhee Kim. Audiocaps: Generating captions for audios in the wild. *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, 2019.

Jungil Kong, Jaehyeon Kim, Jaekyoung Bae. HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis. 2020.

Zhifeng Kong, Arushi Goel, Rohan Badlani, Wei Ping, Rafael Valle, Bryan Catanzaro. Audio Flamingo: A Novel Audio Language Model with Few-Shot Learning and Dialogue Abilities. 2024.

Chenyang Le, Yao Qian, Dongmei Wang, Long Zhou, Shujie Liu, Xiaofei Wang, Midia Yousefi, Yanmin Qian et al. Transvip: Speech to speech translation system with voice and isochrony preservation. *Advances in Neural Information Processing Systems*, 2024.

Ann Lee, Hongyu Gong, Paul-Ambroise Duquenne, Holger Schwenk, Peng-Jen Chen, Changhan Wang, Sravya Popuri, Yossi Adi et al. Textless speech-to-speech translation on real data. *arXiv preprint arXiv:2112.08352*, 2021.

Sang-gil Lee, Wei Ping, Boris Ginsburg, Bryan Catanzaro, Sungroh Yoon. BigVGAN: A Universal Neural Vocoder with Large-Scale Training. 2023.

Guan-Ting Lin, Cheng-Han Chiang, Hung-yi Lee. Advancing large language models to capture varied speaking styles and respond properly in spoken conversations. *arXiv preprint arXiv:2402.12786*, 2024.

Guan-Ting Lin, Prashanth Gurunath Shivakumar, Ankur Gandhe, Chao-Han Huck Yang, Yile Gu, Shalini Ghosh, Andreas Stolcke, Hung-yi Lee et al. Paralinguistics-enhanced large language modeling of spoken dialogue. *ICASSP 2024-2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 2024.

Tu Anh Nguyen, Benjamin Muller, Bokai Yu, Marta R. Costa-jussa, Maha Elbayad, Sravya Popuri, Christophe Ropers, Paul-Ambroise Duquenne et al. Spirit LM: Interleaved Spoken and Written Language Model. 2024.

GPT-4 Technical Report. *://openai.com/research/gpt-4*, 2023.

Introducing ChatGPT. 2022.

Wei Ping, Kainan Peng, Andrew Gibiansky, Sercan O Arik, Ajay Kannan, Sharan Narang, Jonathan Raiman, John Miller et al. Deep voice 3: 2000-speaker neural text-to-speech. *proc. ICLR*, 2018.

Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, Ilya Sutskever. Robust speech recognition via large-scale weak supervision. *International conference on machine learning*, 2023.

Rafael Rafailov, Archit Sharma, Eric Mitchell, Christopher D Manning, Stefano Ermon, Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. *Advances in Neural Information Processing Systems*, 2023.

Yi Ren, Chenxu Hu, Xu Tan, Tao Qin, Sheng Zhao, Zhou Zhao, Tie-Yan Liu. Fastspeech 2: Fast and high-quality end-to-end text to speech. *arXiv preprint arXiv:2006.04558*, 2020.

Andrew Rouditchenko, Saurabhchand Bhati, Edson Araujo, Samuel Thomas, Hilde Kuehne, Rogerio Feris, James Glass. Omni-R1: Do You Really Need Audio to Fine-Tune Your Audio LLM?. *arXiv preprint arXiv:2505.09439*, 2025.

Paul K Rubenstein, Chulayuth Asawaroengchai, Duc Dung Nguyen, Ankur Bapna, Zalán Borsos, Félix de Chaumont Quitry, Peter Chen, Dalia El Badawy et al. Audiopalm: A large language model that can speak and listen. *arXiv preprint arXiv:2306.12925*, 2023.

S Sakshi, Utkarsh Tyagi, Sonal Kumar, Ashish Seth, Ramaneswaran Selvakumar, Oriol Nieto, Ramani Duraiswami, Sreyan Ghosh et al. Mmau: A massive multi-task audio understanding and reasoning benchmark. *arXiv preprint arXiv:2410.19168*, 2024.

Jonathan Shen, Ruoming Pang, Ron J Weiss, Mike Schuster, Navdeep Jaitly, Zongheng Yang, Zhifeng Chen, Yu Zhang et al. Natural tts synthesis by conditioning wavenet on mel spectrogram predictions. *2018 IEEE international conference on acoustics, speech and signal processing (ICASSP)*, 2018.

Hubert Siuzdak, Florian Grötschla, Luca A Lanzendörfer. Snac: Multi-scale neural audio codec. *arXiv preprint arXiv:2410.14411*, 2024.

Changli Tang, Wenyi Yu, Guangzhi Sun, Xianzhao Chen, Tian Tan, Wei Li, Lu Lu, Zejun Ma et al. Salmonn: Towards generic hearing abilities for large language models. *arXiv preprint arXiv:2310.13289*, 2023.

Wolfgang Wahlster. Verbmobil: foundations of speech-to-speech translation. 2013.

Changhan Wang, Anne Wu, Juan Pino. CoVoST 2 and Massively Multilingual Speech-to-Text Translation. 2020.

Chengyi Wang, Sanyuan Chen, Yu Wu, Ziqiang Zhang, Long Zhou, Shujie Liu, Zhuo Chen, Yanqing Liu et al. Neural codec language models are zero-shot text to speech synthesizers. *arXiv preprint arXiv:2301.02111*, 2023.

Xinsheng Wang, Mingqi Jiang, Ziyang Ma, Ziyu Zhang, Songxiang Liu, Linqin Li, Zheng Liang, Qixi Zheng et al. Spark-tts: An efficient llm-based text-to-speech model with single-stream decoupled speech tokens. *arXiv preprint arXiv:2503.01710*, 2025.

Xiong Wang, Yangze Li, Chaoyou Fu, Yunhang Shen, Lei Xie, Ke Li, Xing Sun, Long Ma et al. Freeze-omni: A smart and low latency speech-to-speech dialogue model with frozen llm. *arXiv preprint arXiv:2411.00774*, 2024.

Yuancheng Wang, Haoyue Zhan, Liwei Liu, Ruihong Zeng, Haotian Guo, Jiachen Zheng, Qiang Zhang, Xueyao Zhang et al. Maskgct: Zero-shot text-to-speech with masked generative codec transformer. *arXiv preprint arXiv:2409.00750*, 2024.

Yuxuan Wang, RJ Skerry-Ryan, Daisy Stanton, Yonghui Wu, Ron J Weiss, Navdeep Jaitly, Zongheng Yang, Ying Xiao et al. Tacotron: Towards end-to-end speech synthesis. *arXiv preprint arXiv:1703.10135*, 2017.

Jason Wei, Maarten Bosma, Vincent Y Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M Dai et al. Finetuned language models are zero-shot learners. *arXiv preprint arXiv:2109.01652*, 2021.

Yonghui Wu, Mike Schuster, Zhifeng Chen, Quoc V Le, Mohammad Norouzi, Wolfgang Macherey, Maxim Krikun, Yuan Cao et al. Google’s neural machine translation system: Bridging the gap between human and machine translation. *arXiv preprint arXiv:1609.08144*, 2016.

Zhifei Xie, Changqiao Wu. Mini-omni: Language models can hear, talk while thinking in streaming. *arXiv preprint arXiv:2408.16725*, 2024.

Zhifei Xie, Changqiao Wu. Mini-omni2: Towards open-source gpt-4o with vision, speech and duplex capabilities. *arXiv preprint arXiv:2410.11190*, 2024.

Detai Xin, Xu Tan, Shinnosuke Takamichi, Hiroshi Saruwatari. Bigcodec: Pushing the limits of low-bitrate neural speech codec. *arXiv preprint arXiv:2409.05377*, 2024.

Jin Xu, Zhifang Guo, Jinzheng He, Hangrui Hu, Ting He, Shuai Bai, Keqin Chen, Jialin Wang et al. Qwen2.5-Omni Technical Report. 2025.

Ruiqi Yan, Xiquan Li, Wenxi Chen, Zhikang Niu, Chen Yang, Ziyang Ma, Kai Yu, Xie Chen et al. URO-Bench: A Comprehensive Benchmark for End-to-End Spoken Dialogue Models. 2025.

Neil Zeghidour, Alejandro Luebs, Ahmed Omran, Jan Skoglund, Marco Tagliasacchi. Soundstream: An end-to-end neural audio codec. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 2021.

Aohan Zeng, Zhengxiao Du, Mingdao Liu, Kedong Wang, Shengmin Jiang, Lei Zhao, Yuxiao Dong, Jie Tang et al. Glm-4-voice: Towards intelligent and human-like end-to-end spoken chatbot. *arXiv preprint arXiv:2412.02612*, 2024.

Binbin Zhang, Hang Lv, Pengcheng Guo, Qijie Shao, Chao Yang, Lei Xie, Xin Xu, Hui Bu et al. WenetSpeech: A 10000+ Hours Multi-domain Mandarin Corpus for Speech Recognition. 2022.

Bowen Zhang, Congchao Guo, Geng Yang, Hang Yu, Haozhe Zhang, Heidi Lei, Jialong Mai, Junjie Yan et al. Minimax-speech: Intrinsic zero-shot text-to-speech with a learnable speaker encoder. *arXiv preprint arXiv:2505.07916*, 2025.

Dong Zhang, Shimin Li, Xin Zhang, Jun Zhan, Pengyu Wang, Yaqian Zhou, Xipeng Qiu. Speechgpt: Empowering large language models with intrinsic cross-modal conversational abilities. *arXiv preprint arXiv:2305.11000*, 2023.

Xiangyu Zhang, Fuming Fang, Peng Gao, Bin Qin, Beena Ahmed, Julien Epps. Distinctive Feature Codec: Adaptive Segmentation for Efficient Speech Representation. *arXiv preprint arXiv:2505.18516*, 2025.

Xin Zhang, Dong Zhang, Shimin Li, Yaqian Zhou, Xipeng Qiu. Speechtokenizer: Unified speech tokenizer for speech large language models. *arXiv preprint arXiv:2308.16692*, 2023.

[^1]: Doubao LLM ASR refers to <https://www.volcengine.com/docs/6561/1354868>

[^2]: GPT-4o Transcribe is evaluated using its latest model, gpt-4o-transcribe, via its official API.

[^3]: We evaluate without specifying language to ensure a fair comparison. Notably, Qwen-Omni lacks a language-independent testing approach, specifying language may yield better results.

[^4]: MMAU v05.15.25 test-mini

[^5]: Evaluation results are obtained with our vLLM backend and may differ from the results with transformers backend.
