---
id: minimax:minimax-speech
title: MiniMax-Speech: Intrinsic Zero-Shot Text-to-Speech with a Learnable Speaker Encoder
source_url: https://arxiv.org/abs/2505.07916
source_sha256: 534ca76f15fab472059e265cf24162513fa685eda53fc53d3a975373a6591a76
ocr_sha256: a8262bd7dd779791e1c6f82bd8efafae1ccd0b05a5ebbceb8cbc9629a6816242
---

# MiniMax-Speech

Intrinsic Zero-Shot Text-to-Speech with a Learnable Speaker Encoder

MiniMax $^{1}$

$^{1}$ Please send correspondence to model@minimax.io. © 2025 MiniMax. All rights reserved.

We introduce MiniMax-Speech, an autoregressive Transformer-based Text-to-Speech (TTS) model that generates high-quality speech. A key innovation is our learnable speaker encoder, which extracts timbre features from a reference audio without requiring its transcription. This enables MiniMax-Speech to produce highly expressive speech with timbre consistent with the reference in a zero-shot manner, while also supporting one-shot voice cloning with exceptionally high similarity to the reference voice. In addition, the overall quality of the synthesized audio is enhanced through the proposed Flow-VAE. Our model supports 32 languages and demonstrates excellent performance across multiple objective and subjective evaluations metrics. Notably, it achieves state-of-the-art (SOTA) results on objective voice cloning metrics (Word Error Rate and Speaker Similarity) and has secured the top position on the public TTS Arena leaderboard. Another key strength of MiniMax-Speech, granted by the robust and disentangled representations from the speaker encoder, is its extensibility without modifying the base model, enabling various applications such as: arbitrary voice emotion control via LoRA; text to voice (T2V) by synthesizing timbre features directly from text description; and professional voice cloning (PVC) by fine-tuning timbre features with additional data. We encourage readers to visit https://minimax-ai.github.io/tts\_tech\_report for more examples.

## 1 Introduction

The advent of codec-based models has catalyzed significant advancements in TTS. These models, when trained on large-scale datasets, demonstrate the remarkable capability to generate high-quality speech from only a few seconds of reference audio. This proficiency has fostered their widespread adoption across diverse applications, including conversational AI, audio content creation for blogs, interactive voice assistants, and immersive e-book narration.

Two primary modeling methodologies are prevalent in large TTS models: autoregressive (AR) language models and non-autoregressive (NAR) diffusion models. NAR diffusion models have gained attention for their rapid inference capabilities. However, such NAR models often employ duration modeling techniques. One approach is explicit phoneme-duration alignment (Gao et al., 2023a; Ju et al., 2024; Le et al., 2023; Mehta et al., 2024), which can constrain naturalness and diversity. An alternative, global duration modeling (Anastassiou et al., 2024; Chen et al., 2024; Eskimez et al., 2024; Jiang et al., 2025; Lee et al., 2024; Wang et al., 2024; Yang et al., 2024), involves the model learning implicit alignments; this, however, can increase modeling complexity and reduce robustness in challenging cases. Conversely, AR models are renowned for their potent modeling capacity, an inherent strength that allows them to generate speech exhibiting superior prosody, intonation, and overall naturalness (Borsos et al., 2023; Casanova et al., 2024; Guo et al., 2024; Wang et al., 2023a, 2025).

Most previous AR TTS models (Du et al., 2024b; Wang et al., 2023a) have required both speech and transcription as prompts in voice cloning, a methodology categorized as one-shot learning. However, semantic or linguistic mismatches between prompt and target speech, compounded by decoding length limitations, often result in suboptimal generation quality. MiniMax-Speech distinguishes itself by integrating a speaker encoder into its AR model. This key feature, based on concepts explored in works like (Betker, 2023), enables zero-shot voice cloning using only a speech prompt. This approach eliminates the dependency on reference transcription, thus inherently supporting cross-lingual and multilingual synthesis and avoiding issues from text-speech mismatches. By conditioning solely on vocal characteristics, it allows for a wider, more flexible decoding space for prosody and style during generation, leading to richer and more varied outputs. Notably, even in one-shot scenarios where a reference transcription is available, this integrated speaker encoder contributes to superior speaker similarity in the synthesized speech. The strategy employed by MiniMax-Speech thus effectively mitigates these common issues and offers greater flexibility for various extensions, such as T2V and PVC.

Another technical aspect warranting discussion is the inherent learnability of the speaker encoder we adopted (Betker, 2023; Casanova et al., 2024). Some models often utilize modules pre-trained on Speaker Verification (SV) tasks as their fixed speaker encoders (Du et al., 2024a). However, the training data and optimization objectives inherent to SV tasks can differ from the specific requirements of the TTS task itself. In contrast, our learnable approach involves jointly training the speaker encoder with the AR model. This end-to-end optimization strategy allows the speaker encoder to be better tailored to the demands of the TTS task. Subsequent experimental results compellingly demonstrate that employing a learnable speaker encoder yields superior performance in terms of both speaker similarity and intelligibility of the synthesized speech.

Flow matching models (Lipman et al., 2023; Tong et al., 2024), when utilized as decoders, are capable of producing high-fidelity speech outputs (Du et al., 2024a,b). A prevalent paradigm involves flow matching models first predicting mel-spectrogram, which is subsequently converted to an audio waveform by a vocoder. However, the mel-spectrogram can act as an information bottleneck, inherently limiting the ultimate achievable speech quality. In contrast, VAE, benefiting from end-to-end training, demonstrates stronger representation learning capability. Employing VAE-derived representations as the modeling objective for flow matching systems subsequently improves speech quality (Hung et al., 2024; Kim et al., 2021; Tan et al., 2024). Building upon this VAE foundation, MiniMax-Speech innovatively introduces Flow-VAE. This hybrid approach integrates VAE and flow models to enhance the information representation power of the VAE encoder, thereby further improving both audio quality and speaker similarity.

## We summarize our contributions as follows:

1. We present MiniMax-Speech, a TTS model that supports 32 languages and generates high-fidelity speech with near-indistinguishable human resemblance, achieving SOTA results on multiple objective and subjective evaluation metrics.

2. Based on autoregressive Transformer architecture and equipped with a learnable speaker encoder module, our model demonstrates strong expressiveness in zero-shot voice cloning. Furthermore, it enhances speaker similarity in one-shot scenarios when provided with a reference audio prompt.

3. We employ a flow matching model based on our novel Flow-VAE, which further improves the audio quality and speaker similarity of the generated speech.

![](images/274dff99ac1be72d4652cd33e224b14838d9d3a06203786ea72f4c3bd9c139a7.webp)  
Figure 1 | An overview of the architecture of MiniMax-Speech.

4. We also detail several downstream applications of our model, including fine-grained control over emotional expression in synthesized speech, extensive voice library via T2V, and improving synthesis similarity for target speakers by PVC.

## 2 Method

MiniMax-Speech is an innovative TTS system designed for high-fidelity voice cloning, with a particular emphasis on its robust zero-shot capabilities. As shown in Figure 1, it primarily comprises three components: a tokenizer, an autoregressive Transformer, and a latent flow matching model, which consists of flow matching module and Flow-VAE module. The text tokenizer utilizes Byte Pair Encoding (BPE), while the audio tokenizer employs Encoder-VQ-Decoder architecture (Betker, 2023; Van Den Oord et al., 2017) quantization on mel-spectrograms with a rate of 25 tokens per second and connectionist temporal classification (CTC) supervision. This speech tokenizer achieves a high compression rate, while effectively preserving ample acoustic details and semantic information. The details of the autoregressive Transformer and latent flow matching model are as follows.

### 2.1 Zero-Shot Autoregressive Transformer

MiniMax-Speech employs an autoregressive Transformer (Vaswani et al., 2017) architecture to generate discrete audio tokens from textual input. The system excels at high-fidelity speaker cloning, particularly zero-shot voice cloning, where it synthesizes speech emulating a target speaker's distinct timbre and style from only a single, untranscribed audio segment.

To enable this powerful zero-shot capability, MiniMax-Speech incorporates a learnable speaker encoder, inspired by (Betker, 2023). In contrast to other speech synthesis models that use pre-trained speaker encoders (Du et al., 2024a; Łajszczak et al., 2024), the encoder in MiniMax-Speech is trained jointly with the autoregressive Transformer. This joint optimization allows the speaker encoder to be specifically tailored to the speech synthesis task, enhancing the model's synthesis quality by providing richer and more relevant speaker-specific information. Additionally, since the speaker encoder is learnable, it can be trained on all languages within the training dataset. Compared to pre-trained speaker encoders that might not have been exposed to the same diversity of languages, our learnable speaker encoder ensures broader linguistic coverage and potentially enhances generalization.

The speaker encoder extracts salient speaker-specific characteristics, such as vocal timbre and prosodic style, from the reference audio (which differs from the target speech to be generated). Variable-length audio segments serving as voice prompts are transformed by this encoder into a fixed-size conditional vector. This vector subsequently guides the autoregressive model in generating the target speech with the desired speaker identity.

The voice cloning capabilities of Minimax-Speech are best understood through the paradigms of zero-shot and one-shot learning, concepts adapted from the capabilities observed in Large Language

Models (LLMs) like GPT-3 (Brown et al., 2020). In LLMs, zero-shot refers to performing a task based solely on an instruction without any prior examples, while one-shot (or few-shot) involves providing one (or a few) in-context examples to guide the model. We adapt these concepts to TTS as follows:

\- Zero-Shot Voice Cloning: The Core Strength of MiniMax-Speech. In this primary mode, Minimax-Speech synthesizes speech in a target speaker's voice using only a reference audio segment to define the voice characteristics (shown in Figure 2b). Crucially, no explicit examples of that speaker's voice paired with text are provided at inference time as prompts, and no speaker-specific fine-tuning is performed. The reference audio itself acts as the primary "instruction" for the desired vocal timbre and style.

\- One-Shot Voice Cloning: An Optional Enhancement. Building upon the zero-shot foundation, this mode enhances cloning fidelity by providing an additional explicit example. Specifically, a paired text-audio sample from the target speaker is supplied as an "in-context" prompt alongside the standard speaker embedding derived from the reference audio (shown in Figure 2c). This approach mirrors the one-shot prompting strategy in LLMs and is similar to techniques in prior works like VALL-E (Wang et al., 2023a), CosyVoice 2 (Du et al., 2024b) and Seed-TTS (Anastassiou et al., 2024) (their prompting method, which requires a paired text-audio sample, is illustrated in Figure 2a). While these aforementioned models are often described as "zero-shot" in their respective publications, their reliance on a paired text-audio prompt for speaker conditioning categorizes them as "one-shot" methods according to our stricter definition. Our "instrinsic zero-shot" approach (Figure 2b), in contrast, exclusively utilizes an untranscribed reference audio segment to derive speaker characteristics, without any accompanying text prompt.

While the optional one-shot prompting can offer finer-grained stylistic cues in specific scenarios, the system's architecture is fundamentally designed for powerful and flexible zero-shot synthesis. The conditioning encoder in MiniMax-Speech seamlessly supports both methods, but its true innovation lies in enabling high-quality voice cloning without reliance on paired data or fine-tuning. The advantages of this zero-shot-centric design, facilitated by the learnable speaker encoder, are manifold:

\- Text-Free Reference: By operating solely on the reference audio waveform, it eliminates the need for textual transcriptions of the target speaker's audio. This ensures that the speaker identity is learned purely from vocal characteristics, disentangled from the semantic content of any specific reference utterance.

\- Rich Prosodic Variation and Flexible Decoding: The zero-shot approach, conditioned only on the speaker condition extracted by the encoder, allows for the generation of speech with diverse prosodic variations. The model is not constrained by the prosody of a specific text-audio prompt (as in one-shot methods), leading to a wider decoding space and outputs that maintain high fidelity to the target speaker's unique vocal identity while exhibiting a natural range of expression.

\- Robust Cross-Lingual Synthesis: The speaker encoder captures language-agnostic vocal characteristics, enhancing cross-lingual synthesis. This outperforms prompt-based cloning methods that rely on text-speech reference pairs, which struggle when the reference language differs from the target language or when semantic content mismatches.

\- Foundation for Extensibility: The robust and disentangled speaker representation provided by the encoder serves as a flexible foundation for various downstream applications, as detailed in Section 4. Tasks like emotion control, T2V, and PVC can leverage this core speaker identity representation without fundamentally altering the base model.

![](images/ec469e8cd4aaea9faef2732ce937b106fed02fb8452a574005249e4fcc465c29.webp)  
Figure 2 | Different Voice Cloning Approaches in AR Transformer. The dotted line represents a provided example of a text-to-speech pair.

### 2.2 Latent Flow Matching

#### 2.2.1 Overview

In MiniMax-Speech, the flow matching model utilizes a transformer (Vaswani et al., 2017) architecture, which has powerful context modeling capabilities. Our flow matching model is designed to model the distribution of continuous speech features (latent), which are extracted from an encoder-decoder module trained on audio, rather than mel-spectrograms. When training this encoder-decoder module (where its encoder extracts these continuous speech features and its decoder is typically a neural vocoder (Kalchbrenner et al., 2018; Kumar et al., 2019; Valin and Skoglund, 2019; van den Oord et al., 2016; Yang et al., 2021)), the KL divergence is employed as a constraint. This renders the latent distribution easier to predict and more compact. Furthermore, due to the joint training of the latent extraction module (encoder) and the neural vocoder (decoder), the waveform reconstruction error from latent features is smaller compared to that from mel-spectrograms, which elevates the ceiling of latent feature modeling.

Figure 3(a) illustrates the proposed Flow-VAE model, which we use to optimize the encoder-decoder module. Traditional Variational Autoencoders (VAEs) typically assume a standard normal distribution for their latent space. In contrast, Flow-VAE introduces a flow model (Dinh et al., 2015, 2017; Kingma and Dhariwal, 2018; Rezende and Mohamed, 2015), which can flexibly transform the latent space using a series of reversible mappings to learn a more expressive posterior distribution to more accurately capture complex patterns in the data. This fusion solution can make full use of VAE's initial modeling ability of data and the flow model's accurate fitting ability of complex distribution, so as to better capture the complex structure and distribution characteristics in the data, improve the accuracy of data modeling, and thus significantly outperforming the traditional VAE model.

To enhance the audio quality and timbre similarity of the flow matching model, inspired by CosyVoice 2 (Du et al., 2024b), we incorporate both global timbre information and prompt information as mentioned in Figure 3(b). Specifically, the global timbre information is extracted from mel-spectrogram features using the speaker encoder. During the training process, information from the beginning of the current sentence is utilized as a prompt with a certain probability. Consequently, at inference stage, our model supports both zero-shot and one-shot synthesis modalities.

#### 2.2.2 KL-Divergence for Flow-VAE

In the Flow-VAE model, our goal is to provide enough information for the posterior encoder, which is the encoder of the Flow-VAE model, so we use the waveform of the target speech x as input instead of the mel spectrogram, then we apply a flow model $f_{\theta}$ to reversibly transform a normal distribution into a standard normal distribution. The KL divergence is:

![](images/c62ce943bf7f0be2f387d69f3b27cd277d41cda4443084b5489a8fe05594de6a.webp)  
Figure 3 | An overview of the proposed latent flow matching Architecture. (a) The Flow-VAE model consists of an encoder, which is used to extract continuous speech features z, and a decoder, which is used to restore continuous speech features back to waveforms, and a flow model, which converts the distribution of continuous speech features to a standard normal distribution. z represents continuous speech features, which is the target for the flow matching model to generate. (b) The flow matching model, which conditions on AR transformer output c, a speaker embedding v, provided continuous speech features $x_{p}$ and intermediate state $x_{t}$ at timestep t on the probabilistic density path. $c'$ represents the output of AR transformer after upsampling. The dotted box indicates the provided prompt information.

$$
L _ {k l} = D _ {K L} (q _ {\phi} (\tilde {z} | x) | | p (\tilde {z})) = \log q _ {\phi} (\tilde {z} | x) - \log p (\tilde {z})\tag{1}
$$

$$
q _ {\phi} (\tilde {z} | x) = N (f _ {\theta} (\tilde {z}); \mu_ {\phi} (x), \sigma_ {\phi} (x)) \left| d e t \frac {\partial f _ {\theta} (\tilde {z})}{\partial \tilde {z}} \right|\tag{2}
$$

$$
z \sim N (\mu_ {\phi} (x), \sigma_ {\phi} (x))\tag{3}
$$

$$
p (\tilde {z}) = N (\tilde {z}, 0, I)\tag{4}
$$

In our experiment, as show in Figure 3(a), the flow model transforms the normal distribution output by the encoder through a series of reversible transformations. Finally, we calculate the KL loss between the distribution output by the flow model and the standard normal distribution. In this way, the output of the encoder can be constrained to a normal distribution instead of a standard normal distribution, enhancing the information expression ability of the encoder.

## 3 Experiments

This section presents a comprehensive evaluation of MiniMax-Speech, systematically assessing its performance across multiple dimensions. We begin by describing the datasets employed for training and evaluation. Our main analysis focuses on three key aspects: (1) voice cloning fidelity, objectively measured for both zero-shot and one-shot approaches; (2) perceptual naturalness, evaluated through extensive human preference tests; and (3) multilingual and cross-lingual synthesis capabilities, rigorously tested across diverse languages. Additionally, we conduct ablation studies to investigate the impact of key architectural decisions, including speaker conditioning methodology and the Flow-VAE framework.

### 3.1 Datasets

Minimax-Speech is trained on a multilingual speech dataset spanning 32 languages. Throughout the collection process, recognizing the paramount importance of transcription accuracy, we implemented a rigorous dual Automatic Speech Recognition (ASR) verification process. Text punctuation was further refined through the comprehensive consideration of VAD and ASR-generated timestamps. Notably, the original steady-state noise inherent in the recordings was preserved. Furthermore, consistent vocal timbre was maintained within each audio file by a multi-speaker verification model.

### 3.2 Voice Clone Evaluation

The fidelity of voice cloning was quantitatively assessed using WER and SIM metrics on the Seed-TTS-eval (Anastassiou et al., 2024) test set. This dataset comprises two distinct subsets: test-zh (approximately 2,000 Chinese samples) and test-en (approximately 1,000 English samples). Each sample in these subsets includes a reference audio and a corresponding ground-truth audio from the identical speaker. For WER computation, synthesized English and Chinese audio were transcribed using Whisper-large-v3 (Radford et al., 2023) and Paraformer-zh (Gao et al., 2023b), respectively. SIM was determined by calculating the cosine similarity between speaker embeddings, which were extracted using a speaker verification model fine-tuned on WavLM-large. These choices of ASR and speaker verification models align with the established methodology of the Seed-TTS-eval test set.

Table 1 | Objective Evaluation Metrics on the Seed-TTS Test Set. The bolded value indicates the best indicator for each column, and the underlined value indicates the second best. Note that the reference audio is utilized as input to the speaker encoder in both cloning methods of MiniMax-Speech, and it additionally serves as prompt exemplar for the one-shot paradigm.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Cloning Method</td><td colspan="2">test-zh</td><td colspan="2">test-en</td></tr><tr><td>WER ↓</td><td>SIM ↑</td><td>WER ↓</td><td>SIM ↑</td></tr><tr><td>Ground Truth</td><td>-</td><td>1.25</td><td>0.750</td><td>2.14</td><td>0.730</td></tr><tr><td>Seed-TTS</td><td>one-shot</td><td>1.12</td><td>0.796</td><td>2.25</td><td>0.762</td></tr><tr><td>CosyVoice 2</td><td>one-shot</td><td>1.45</td><td>0.748</td><td>2.57</td><td>0.652</td></tr><tr><td>MiniMax-Speech</td><td>zero-shot</td><td>0.83</td><td>0.783</td><td>1.65</td><td>0.692</td></tr><tr><td>MiniMax-Speech</td><td>one-shot</td><td>0.99</td><td>0.799</td><td>1.90</td><td>0.738</td></tr></table>

As presented in Table 1, the MiniMax-Speech model achieved markedly lower WER in both zero-shot and one-shot cloning scenarios compared to Seed-TTS (Anastassiou et al., 2024), CosyVoice 2 (Du et al., 2024b), and ground truth audio. This demonstrates that speech synthesized by MiniMax-Speech during cloning is characterized by clear, stable pronunciation and a reduced incidence of articulation errors. Notably, the WER for MiniMax-Speech in zero-shot cloning was superior to its one-shot counterpart. Furthermore, subjective listener feedback indicated that speech synthesized via zero-shot cloning was perceived as more natural and realistic. The zero-shot approach, empowered by our speaker encoder, directly leverages the reference audio's acoustic properties without the additional influence of a language model prompt exemplar. This leads to superior intelligibility (lower WER) and enhanced naturalness, as the model has greater freedom in generating prosody faithful to the text being synthesized, rather than being biased by the prompt's prosody. The speaker encoder effectively captures the core vocal identity, allowing the autoregressive model to generate diverse and natural speech. While one-shot prompting improves SIM, the zero-shot method demonstrates a compelling balance of clarity and naturalness.

Regarding SIM, the MiniMax-Speech model achieved a SIM score in zero-shot cloning comparable to that of the ground truth audio. This underscores the speaker encoder's efficacy in extracting and preserving speaker identity even without textual or prosodic cues from a prompt. When an exemplar audio was introduced as a prompt in the one-shot cloning setting, the SIM score surpassed that of the ground truth audio, outperformed CosyVoice2, and was on par with Seed-TTS. This finding suggests that the incorporation of a prompt exemplar, building upon the zero-shot approach, can further augment the similarity of the cloned voice, potentially by providing more explicit cues for fine-grained vocal characteristics.

### 3.3 Subjective Evaluation

To comprehensively evaluate MiniMax-Speech in real-world scenarios, we submitted our model to Artificial Arena $^{2}$, a public TTS model leaderboard. Artificial Arena ranks models using ELO scores, derived from human preference judgments as users listen to and compare speech samples from various models. For this demanding evaluation, all speech samples from MiniMax-Speech were generated using its advanced zero-shot speaker cloning capability. This approach, while offering immense flexibility, presents a significant challenge in achieving SOTA quality.

$^{2}$ Artificial Arena: https://artificialanalysis.ai/text-to-speech/arena?tab=leaderboard

As presented in Figure 4, our model, MiniMax-Speech (referred to as Speech-02-HD $^{3}$ on the leaderboard), secured the leading position. This top ranking not only places MiniMax-Speech ahead of a strong field of competitors but also underscores its distinct advantages. Specifically, when compared to other leading models such as those from OpenAI and ElevenLabs, the ELO scores reflect a clear user preference for MiniMax-Speech's superior naturalness and heightened expressiveness.

$^{3}$ The MiniMax-Speech model described in this paper corresponds to the Speech-02-HD model in Artificial Arena. The Speech-02-Turbo model, which also participated in the evaluation, employs a different model architecture primarily to enhance inference speed and reduce operational costs. The T2A-01-HD model is an older version of our model.

Perhaps even more strikingly, MiniMax-Speech demonstrated a considerable ELO score advantage over models from major technology providers like Google, Microsoft, and Amazon. This significant gap suggests that MiniMax-Speech's underlying architecture represents a more advanced, next-generation approach. Critically, our zero-shot generated speech achieved a level of quality and user preference that surpassed systems which often rely on extensive data to individually train models for specific speakers (e.g., requiring tens of hours of audio per voice) to reach their peak performance.

Crucially, achieving this high degree of naturalness and expressiveness—sufficient to outperform leading industry models, including those potentially built on extensive speaker-specific data—while relying exclusively on zero-shot cloned speaker timbres, robustly underscores the advanced capabilities and generalization power of our model. This outstanding performance in a public, preference-based benchmark highlights MiniMax-Speech's ability to deliver a highly compelling and human-like listening experience in real-world applications, even when generating novel voices on the fly.

Artificial Analysis Speech Arena Leaderboard

<table><tr><td>Creator</td><td>Model</td><td>Arena ELO</td><td>95% CI</td><td># Appearances</td></tr><tr><td>MiniMax</td><td>Speech-02-HD</td><td>1153</td><td>-24/+24</td><td>1187</td></tr><tr><td>OpenAI</td><td>TTS-1 HD</td><td>1151</td><td>-14/+12</td><td>6576</td></tr><tr><td>MiniMax</td><td>Speech-02-Turbo</td><td>1136</td><td>-23/+23</td><td>1163</td></tr><tr><td>OpenAI</td><td>TTS-1</td><td>1135</td><td>-14/+14</td><td>6456</td></tr><tr><td>ElevenLabs</td><td>Multilingual v2</td><td>1116</td><td>-13/+13</td><td>7824</td></tr><tr><td>ElevenLabs</td><td>Turbo v2.5</td><td>1112</td><td>-14/+13</td><td>7633</td></tr><tr><td>ElevenLabs</td><td>Flash v2.5</td><td>1110</td><td>-17/+15</td><td>2886</td></tr><tr><td>Cartesia</td><td>Sonic English (Oct &#x27;24)</td><td>1107</td><td>-13/+12</td><td>8109</td></tr><tr><td>OpenAI</td><td>GPT-4o Realtime Preview</td><td>1101</td><td>-29/+31</td><td>644</td></tr><tr><td>K Kokoro</td><td>Kokoro 82M v1.0</td><td>1090</td><td>-17/+16</td><td>2873</td></tr><tr><td>MiniMax</td><td>T2A-01-HD</td><td>1081</td><td>-16/+16</td><td>2946</td></tr><tr><td>OpenAI</td><td>GPT-4o mini TTS</td><td>1066</td><td>-33/+33</td><td>485</td></tr><tr><td>Amazon</td><td>Polly Generative</td><td>1063</td><td>-16/+15</td><td>3042</td></tr><tr><td>Microsoft Azure</td><td>Azure Neural</td><td>1058</td><td>-13/+12</td><td>7899</td></tr><tr><td>Amazon</td><td>Polly Long-Form</td><td>1058</td><td>-15/+15</td><td>4541</td></tr><tr><td>Speechify</td><td>Simba</td><td>1047</td><td>-15/+16</td><td>3148</td></tr><tr><td>Google</td><td>Studio</td><td>1039</td><td>-14/+15</td><td>4797</td></tr></table>

Figure 4 | Artificial Arena Evaluation Results (May 12, 2025).

### 3.4 Multilingual Evaluation

MiniMax-Speech supports synthesis in 32 languages. To assess its multilingual performance, we constructed a dedicated test set comprising 24 languages $^{4}$. For each language, this set includes 100 distinct test sentences. Synthesized speech was generated using the cloned voices of two speakers per language—one male and one female—sourced from the Mozilla Common Voice dataset (Ardila et al., 2020). Each speaker rendered 50 unique sentences from the 100 available for that language. We assessed the performance of MiniMax-Speech against the ElevenLabs Multilingual v2 model in multilingual synthesis. Speech from both models was synthesized using zero-shot voice cloning. The evaluation metrics and methodology are consistent with those described in Section 3.2. For all languages except Chinese, the Whisper-large-v3 model was used for text recognition.

$^{4}$ https://huggingface.co/datasets/MiniMaxAI/TTS-Multilingual-Test-Set

As indicated in Table 2, regarding WER, the performance of MiniMax-Speech is comparable to that of Multilingual v2. For languages such as Chinese, Cantonese, Thai, Vietnamese, and Japanese, where Multilingual v2 exhibited a WER exceeding 10%, MiniMax-Speech consistently outperformed it. This robust performance, particularly in languages with complex tonal structures or diverse phonetic inventories (e.g., Chinese, Cantonese, Thai, Vietnamese), suggests MiniMax-Speech's architecture is adept at capturing and reproducing nuanced acoustic features critical for intelligibility in these languages, an area where Multilingual v2 appears to face greater challenges. Concerning SIM, MiniMax-Speech demonstrated markedly superior SIM scores across all tested languages compared to the Multilingual v2 model. This consistent superiority in SIM across a diverse linguistic landscape underscores the effectiveness of MiniMax-Speech's speaker encoder and synthesis pipeline in preserving speaker identity, irrespective of the target language's phonetic characteristics, a key benefit of its text-agnostic reference processing. This suggests that MiniMax-Speech produces cloned speech that is closer to the ground truth human voice across the 24 evaluated languages.

Table 2 | Objective Evaluation Metrics on the Multilingual Test Set.

<table><tr><td rowspan="2">Language</td><td colspan="2">WER ↓</td><td colspan="2">SIM ↑</td></tr><tr><td>MiniMax</td><td>ElevenLabs</td><td>MiniMax</td><td>ElevenLabs</td></tr><tr><td>Chinese</td><td>2.252</td><td>16.026</td><td>0.780</td><td>0.677</td></tr><tr><td>English</td><td>2.164</td><td>2.339</td><td>0.756</td><td>0.613</td></tr><tr><td>Cantonese</td><td>34.111</td><td>51.513</td><td>0.778</td><td>0.670</td></tr><tr><td>Japanese</td><td>3.519</td><td>10.646</td><td>0.776</td><td>0.738</td></tr><tr><td>Korean</td><td>1.747</td><td>1.865</td><td>0.776</td><td>0.700</td></tr><tr><td>Arabic</td><td>1.665</td><td>1.666</td><td>0.736</td><td>0.706</td></tr><tr><td>Spanish</td><td>1.029</td><td>1.084</td><td>0.762</td><td>0.615</td></tr><tr><td>French</td><td>4.099</td><td>5.216</td><td>0.628</td><td>0.535</td></tr><tr><td>Italian</td><td>1.543</td><td>1.743</td><td>0.699</td><td>0.579</td></tr><tr><td>Vietnamese</td><td>0.880</td><td>73.415</td><td>0.743</td><td>0.369</td></tr><tr><td>Thai</td><td>2.701</td><td>73.936</td><td>0.800</td><td>0.588</td></tr><tr><td>Turkish</td><td>1.520</td><td>0.699</td><td>0.779</td><td>0.596</td></tr><tr><td>Indonesian</td><td>1.237</td><td>1.059</td><td>0.729</td><td>0.660</td></tr><tr><td>Portuguese</td><td>1.877</td><td>1.331</td><td>0.805</td><td>0.711</td></tr><tr><td>Dutch</td><td>1.143</td><td>0.803</td><td>0.738</td><td>0.680</td></tr><tr><td>German</td><td>1.906</td><td>0.572</td><td>0.733</td><td>0.614</td></tr><tr><td>Russian</td><td>4.281</td><td>3.878</td><td>0.761</td><td>0.676</td></tr><tr><td>Ukrainian</td><td>1.082</td><td>0.997</td><td>0.730</td><td>0.647</td></tr><tr><td>Polish</td><td>1.415</td><td>0.766</td><td>0.802</td><td>0.729</td></tr><tr><td>Romanian</td><td>2.878</td><td>1.347</td><td>0.809</td><td>0.699</td></tr><tr><td>Greek</td><td>2.016</td><td>0.991</td><td>0.826</td><td>0.733</td></tr><tr><td>Czech</td><td>3.875</td><td>2.108</td><td>0.796</td><td>0.685</td></tr><tr><td>Finnish</td><td>4.666</td><td>2.964</td><td>0.835</td><td>0.759</td></tr><tr><td>Hindi</td><td>6.962</td><td>5.827</td><td>0.818</td><td>0.730</td></tr></table>

### 3.5 Cross-lingual Evaluation

A significant advantage of MiniMax-Speech, stemming from its speaker encoder architecture, is its inherent support for cross-lingual speech synthesis. This enables the synthesis of speech for any given speaker in all languages supported by the model. Two key aspects contribute to this capability:

Firstly, for zero-shot speaker cloning, MiniMax-Speech requires only a short audio segment from the target speaker, without any corresponding transcription. This minimalist data requirement significantly lowers the barrier to entry and operational complexity for cloning new voices. This contrasts with some one-shot cloning models (Anastassiou et al., 2024; Du et al., 2024b) that necessitate transcribed reference audio. Such a dependency on transcriptions not only complicates the cloning process but also introduces the risk of transcription errors negatively impacting the quality of the cloned voice. MiniMax-Speech's approach, by eliminating the need for transcriptions in its zero-shot cloning, simplifies the workflow and mitigates potential issues arising from inaccurate transcriptions.

Secondly, the speaker encoder module extracts a conditional vector that primarily captures voice timbre while being largely devoid of textual semantic information. This characteristic facilitates the model's ability to decouple voice timbre from linguistic content and subsequently recombine them, thereby enabling each distinct voice timbre to articulate speech across all supported languages.

To validate the cross-lingual synthesis capabilities enabled by the speaker encoder, we conducted evaluations using Chinese speakers from our multilingual test set. This involved synthesizing speech from these Chinese speakers uttering phrases in various other target languages.

Table 3 | Cross-lingual Speech Synthesis Performance of MiniMax-Speech (Zero-shot vs. One-shot).

<table><tr><td rowspan="2">Target Language</td><td colspan="2">WER ↓</td><td colspan="2">SIM ↑</td></tr><tr><td>Zero-Shot</td><td>One-Shot</td><td>Zero-Shot</td><td>One-Shot</td></tr><tr><td>Czech</td><td>2.823</td><td>5.096</td><td>0.605</td><td>0.648</td></tr><tr><td>Romanian</td><td>3.081</td><td>5.353</td><td>0.625</td><td>0.69</td></tr><tr><td>Finnish</td><td>4.527</td><td>8.112</td><td>0.554</td><td>0.655</td></tr><tr><td>Thai</td><td>2.826</td><td>4.107</td><td>0.729</td><td>0.748</td></tr><tr><td>Arabic</td><td>1.446</td><td>2.649</td><td>0.619</td><td>0.632</td></tr><tr><td>French</td><td>4.497</td><td>5.489</td><td>0.586</td><td>0.645</td></tr><tr><td>Vietnamese</td><td>0.659</td><td>1.788</td><td>0.692</td><td>0.725</td></tr></table>

As indicated in Table 3, MiniMax-Speech, when utilizing its zero-shot cloning method, achieves significantly lower WER across all tested languages compared to its one-shot method. Furthermore, the achieved WERs indicate a high level of intelligibility, approaching that of high-quality native synthesis in the target languages. These results demonstrate that the speaker encoder architecture provides MiniMax-Speech with excellent cross-lingual synthesis capabilities.

In contrast, while MiniMax-Speech's one-shot cloning approach yields higher SIM, its pronunciation accuracy in cross-lingual synthesis, as indicated by its notably higher WER, is considerably poorer. Consequently, these findings underscore the advantages of MiniMax-Speech's speaker encoder architecture, highlighting its flexibility in supporting both zero-shot and one-shot cloning paradigms, and particularly its superior performance in zero-shot cross-lingual synthesis, as evidenced by high pronunciation accuracy.

### 3.6 Speaker Condition Evaluation

To evaluate the effectiveness of different speaker conditioning approaches, we conducted an ablation study using three distinct models trained on a substantial subset of our Chinese speech data. The first model implemented our learnable speaker encoder architecture, the second utilized speaker embeddings (SpkEmbed) extracted from a pre-trained speaker verification model (Wang et al., 2023b), and the third employed a one-shot learning strategy with only an example audio prompt. We assessed these configurations using WER and SIM metrics.

Table 4 | Ablation Study on Speaker Conditioning Methods.

<table><tr><td>Method</td><td>Cloning Mode</td><td>WER ↓</td><td>SIM ↑</td></tr><tr><td>Speaker Encoder</td><td>Zero-shot</td><td>1.252</td><td>0.730</td></tr><tr><td>Speaker Encoder</td><td>One-shot</td><td>1.243</td><td>0.746</td></tr><tr><td>SpkEmbed</td><td>Zero-shot</td><td>1.400</td><td>0.746</td></tr><tr><td>SpkEmbed</td><td>One-shot</td><td>1.704</td><td>0.744</td></tr><tr><td>OnlyPrompt</td><td>One-shot</td><td>1.207</td><td>0.726</td></tr></table>

Analysis of Table 4 demonstrates that the speaker encoder method provides the most robust performance, achieving strong results for both WER and SIM. In comparison, utilizing speaker embeddings from a pre-trained speaker model (SpkEmbed), while maintaining reasonable SIM, adversely affects the WER (e.g., 1.400 for SpkEmbed vs. 1.252 for Speaker Encoder in zero-shot), indicating a potential loss of speech clarity. This suggests an advantage of our learnable speaker encoder, which can be optimized jointly with the synthesis model, potentially adapting more effectively to the nuances of the target speech synthesis task compared to a fixed, pre-trained speaker verification model. Conversely, relying solely on the prompt (OnlyPrompt) in a one-shot setting, while achieving the best WER in this specific ablation study (1.207), significantly compromises SIM (0.726).

Our learnable speaker encoder, especially in one-shot mode (WER 1.243, SIM 0.746), strikes an optimal balance, surpassing SpkEmbed in WER and OnlyPrompt in SIM. These results confirm its effectiveness in preserving both speech intelligibility and voice characteristics. It thus offers a more balanced speaker conditioning solution than the alternatives. Its ability to maintain strong speaker identity (SIM 0.730) and good intelligibility (WER 1.252) in zero-shot synthesis further underscores its advantages. However, the reference audio for the speaker encoder must differ from the target audio for AR Transformer synthesis. Using identical audio during training can cause semantic leakage and degrade performance.

### 3.7 Flow-VAE Evaluation

To evaluate the performance of VAE and Flow-VAE, we conducted comparisons in two primary aspects: vocoder resynthesis and TTS synthesis. We randomly selected a portion from the open-source Chinese and English test sets of Seed-TTS (Anastassiou et al., 2024) as our test set.

Vocoder Resynthesis: To compare the waveform reconstruction capabilities of VAE and Flow-VAE, we employed both models to perform resynthesis. Metrics were computed by comparing the synthesized audio with the original audio across multiple dimensions. The results, as presented in Table 5, indicate that the Flow-VAE model demonstrates significant advantages over the VAE model across all evaluated metrics.

TTS Synthesis: To assess the performance of latent features derived from VAE and Flow-VAE within a TTS framework, we trained flow matching models based on VAE latents and Flow-VAE latents, respectively on a substantial subset of our data. Following the WER and SIM evaluation methodologies from Seed-TTS (Anastassiou et al., 2024), we generated test data in two inference settings: zero-shot and one-shot. The calculated WER and SIM scores are presented in Table 6.

It is worth noting that compared to the VAE model, Flow-VAE not only has advantages in the WER and SIM indicators. Upon listening to the synthesized audio, we found that Flow-VAE demonstrated significant advantages in overall stability. We encourage readers to experience through the demo link.

Table 5 | Objective indicators of resynthesis by VAE and Flow-VAE. SELF-SIM represents the similarity between the synthesized audio and the original audio, and PROMPT-SIM represents the similarity between the synthesized audio and the prompt audio.

<table><tr><td>Model</td><td>SELF-SIM ↑</td><td>PROMPT-SIM ↑</td><td>NB PESQ ↑</td><td>WB PESQ ↑</td><td>STOI ↑</td><td>MS-STFT-LOSS ↓</td></tr><tr><td>Dac-Vae</td><td>0.98</td><td>0.748</td><td>4.27</td><td>4.20</td><td>0.993</td><td>0.67</td></tr><tr><td>Dac-Flow-Vae</td><td>0.986</td><td>0.75</td><td>4.34</td><td>4.30</td><td>0.993</td><td>0.62</td></tr></table>

Table 6 | Objective indicators of TTS synthesis by VAE and Flow-VAE.

<table><tr><td rowspan="2"></td><td rowspan="2">Model</td><td colspan="2">test-zh</td><td colspan="2">test-en</td></tr><tr><td>WER ↓</td><td>SIM ↑</td><td>WER ↓</td><td>SIM ↑</td></tr><tr><td rowspan="2">zero-shot</td><td>AR Transformer+FM+VAE</td><td>0.753</td><td>0.747</td><td>1.717</td><td>0.633</td></tr><tr><td>AR Transformer+FM+Flow-VAE</td><td>0.748</td><td>0.751</td><td>1.639</td><td>0.639</td></tr><tr><td rowspan="2">one-shot</td><td>AR Transformer+FM+VAE</td><td>0.873</td><td>0.776</td><td>2.242</td><td>0.707</td></tr><tr><td>AR Transformer+FM+Flow-VAE</td><td>0.901</td><td>0.782</td><td>2.231</td><td>0.709</td></tr></table>

## 4 Extensions

The disentangled and robust speaker representations learned by the integrated speaker encoder endow MiniMax-Speech with notable flexibility, facilitating its straightforward extension to various downstream applications. Because the speaker encoder captures pure vocal identity from reference audio without transcription, it provides a stable and versatile foundation upon which these extensions can be built. In this section, we detail three such extensions: (i) the control of emotional expression in synthesized speech utilizing the Low-Rank Adaptation (LoRA) technique; (ii) the generation of arbitrary and diverse vocal timbres from natural language descriptions; and (iii) professional voice cloning (PVC), a parameter efficient fine-tuning approach designed to enhance synthesis quality and fidelity for specific speakers by optimizing their associated embeddings.

### 4.1 Emotion Control

Emotional expression, conveyed through prosodic features like pitch and duration, is crucial for natural synthesized speech and is primarily modeled by the autoregressive Transformer in Minimax-Speech. We introduce a novel approach using LoRA (Hu et al., 2022) for precise emotional control. We define discrete emotion categories, train independent LoRA modules for each using high-quality emotion-specific datasets, and dynamically load the appropriate module during inference based on user selection. This method offers higher precision and stability in emotional expression compared to natural language control.

The efficacy of this approach depends a lot on the training data, which are formatted as <reference audio, text, target emotive audio>. Reference audio provides speaker identity and establishes an emotional contrast with the target emotive audio, which the LoRA module learns to bridge. We investigated different reference audio types:

\- Emotionally Congruent Reference: Led to output emotion being overly reliant on the refer-

ence's emotion, limiting direct control.

\- Neutral or Random Emotion Reference: Enabled effective control via the specified emotion category. Neutral references yielded higher expressiveness due to clearer emotional contrast, while random emotion references produced robustly natural speech with stable speaker similarity, likely by enhancing the model's ability to disentangle speaker identity from varied expressions.

To decouple synthesized emotion from lexical content, we collected multiple emotive audio samples for the same text, each with a different emotion. This trains the model to articulate identical content with varied emotional inflections, ensuring that the learned emotional rendering is independent of the text's semantic meaning.

A key advantage of this LoRA-based approach is that emotion-specific modules are trained without modifying the pre-trained Minimax-Speech core architecture. This simplifies training and deployment, preserves the original voice cloning performance, and offers excellent scalability. Experimental results show that our method achieves notable enhancements in the accuracy and naturalness of emotional expression compared to existing methodologies, producing more vivid and engaging utterances.

### 4.2 Text to Voice

Generating speech in a desired timbre with most existing TTS methods necessitates providing a reference audio sample of that specific timbre, a requirement that can limit their operational flexibility. In contrast, we introduce a T2V framework that uniquely integrates open-ended natural language descriptions with structured tag information. As a complement to the reference-audio-driven speaker encoder (which excels at cloning existing voices), this approach facilitates highly flexible and controllable timbre generation, thereby significantly enhancing the versatility of TTS systems.

Firstly, we curated a high-quality speech dataset with attributes including speech rate, gender, language, pitch, and volume. Inspired by Spark-TTS (Wang et al., 2025), these attributes were discretized. (e.g., pitch was divided into six bins [0, 1, 2, 3, 4, 5] according to its value in Hertz, with 0 denoting 'unknown'). These structured attributes are then combined with textual descriptions and speech data to form an aligned corpus of text-speech pairs.

Subsequently, timbre representations were extracted from AR transformer and the flow matching model. Principal Component Analysis (PCA) (Maćkiewicz and Ratajczak, 1993) was employed to compress these high-dimensional features into 128 dimensions, retaining core timbre characteristics while reducing the complexity of predicting these representations. These compressed timbre representations, in conjunction with structured attributes and textual descriptions, are subsequently inputted to a compact timbre generation model. This model is trained to map natural language timbre descriptions and discrete speech attributes onto the aforementioned compressed timbre representation space. During the training phase, a random masking augmentation mechanism was introduced: key semantic words within the textual descriptions are randomly masked with a predefined probability, thereby enhancing the model's robustness with incomplete input.

This proposed framework, by combining open-ended textual descriptions with structured tag parameters, establishes a versatile timbre generation system. This system effectively unifies textual descriptions with audio-derived timbre representations for controlling timbre, empowering users to generate desired vocal characteristics using natural language (e.g., "a warm, middle-aged female voice with a slightly fast speech rate"), thereby significantly enhancing the flexibility of audio replication scenarios.

### 4.3 Professional Voice Clone

The learnable speaker encoder in the MiniMax-Speech model not only affords the model enhanced flexibility in zero-shot voice cloning tasks (due to its text-independent operation and ability to capture pure vocal identity), but also critically provides a streamlined pathway for efficient and rapid parameter fine-tuning tailored to individual speakers. Drawing inspiration from contemporary Parameter-Efficient Fine-Tuning (PEFT) methodologies (Li and Liang, 2021; Liu et al., 2021), we introduce a novel fine-tuning strategy. This strategy conceptualizes the conditional embedding, which encapsulates a specific speaker's vocal identity (initially derived from the speaker encoder's understanding of voice characteristics) as a set of learnable parameters. During the fine-tuning phase for a target speaker, this dedicated embedding is optimized, substituting the pre-existing speaker encoder.

Specifically, to optimize the voice timbre for any given target speaker, an initial collection of their speech data is acquired. Throughout the fine-tuning process, the autoregressive Transformer is employed as the underlying base model, and all its parameters are kept fixed (i.e., frozen). Optimization is performed exclusively on the conditional embedding associated with the target speaker, treating it as the only trainable parameter set for this adaptation. Subsequently, during the inference stage, this fine-tuned, speaker-specific conditional embedding is directly invoked to replace the real-time output generated by the standard speaker encoder.

The rationale behind PVC is to refine the speaker representation within the latent space established by the speaker encoder. Although the speaker encoder adeptly captures significant speaker information from reference audio for zero-shot voice cloning, the conditional embedding it generates for a specific speaker can be further optimized for enhanced accuracy if sufficient speech data from that speaker is available. Fine-tuning the compact conditional embedding is more tractable and offers greater flexibility for tailoring to an individual speaker compared to optimizing the entire, already well-generalized speaker encoder. Our experiments demonstrate that, with appropriate hyperparameter tuning, this PVC approach enables the model to synthesize speech exhibiting improved fidelity to the target speaker's unique timbre and superior overall perceptual quality, especially for speakers with strong accents or distinctive vocal characteristics.

This method also offers significant advantages in terms of scalability and efficiency. Because adaptation for each speaker requires optimizing only a singular vector embedding, the system readily facilitates fine-tuning and deployment for potentially thousands of distinct speakers. This is achieved without altering the foundational model's core architecture or necessitating the deployment of complete, individual models per speaker. Compared to Supervised Fine-Tuning (SFT) or even methods like LoRA, our proposed technique demonstrably curtails training complexity and reduces computational resource expenditure. This is achieved while concurrently ensuring enhancements in both the speaker similarity and the naturalness of the synthesized audio, highlighting its superior practicality and extensibility for real-world applications. For instance, its application in education allows for targeted fine-tuning to specific teacher voices, enabling the efficient generation of personalized audio content that enriches instructional materials and boosts learner engagement.

## 5 Conclusion

In this work, we have presented MiniMax-Speech, an autoregressive Transformer-based TTS model. Existing TTS methods, particularly for robust zero-shot voice cloning and high-fidelity synthesis, often face challenges such as a dependency on transcribed reference audio, which can limit cross-lingual capabilities and expressiveness, or they may struggle to achieve optimal audio quality and speaker similarity due to limitations in their generative components. To address these limitations, MiniMax-

Speech introduces key innovations: its learnable speaker encoder and our novel Flow-VAE architecture integrated within a flow matching mechanism. Specifically, the learnable speaker encoder enables robust zero-shot voice cloning by extracting speaker timbre directly from reference audio, crucially without requiring accompanying text, offering superior performance in cross-lingual scenarios and a wider decoding space for generating richer and more natural prosodic variations. Concurrently, our Flow-VAE enhances the information representation power of the audio generation process, further improving both the overall audio quality and speaker similarity of the synthesized speech. Through this combined approach, MiniMax-Speech capably supports synthesis in 32 languages. Furthermore, it has demonstrated SOTA performance on objective and subjective evaluations. Notably, this includes achieving top results on voice cloning metrics and securing the leading position on the public TTS Arena leaderboard. The extensibility granted by the speaker encoder has been showcased through applications like LoRA-based emotion control, text-driven timbre generation, and efficient professional voice cloning, establishing MiniMax-Speech as a powerful and versatile solution for high-fidelity, expressive, and controllable speech synthesis. Future work will explore further enhancements to controllability and efficiency.

## References

Philip Anastassiou, Jiawei Chen, Jitong Chen, Yuanzhe Chen, Zhuo Chen, Ziyi Chen, Jian Cong, Lelai Deng, Chuang Ding, Lu Gao, et al. Seed-tts: A family of high-quality versatile speech generation models. arXiv preprint arXiv:2406.02430, 2024.

Rosana Ardila, Megan Branson, Kelly Davis, Michael Kohler, Josh Meyer, Michael Henretty, Reuben Morais, Lindsay Saunders, Francis M. Tyers, and Gregor Weber. Common voice: A massively-multilingual speech corpus. In Proceedings of The 12th Language Resources and Evaluation Conference, LREC 2020, Marseille, France, May 11-16, 2020, pages 4218–4222. European Language Resources Association, 2020.

James Betker. Better speech synthesis through scaling. arXiv preprint arXiv:2305.07243, 2023.

Zalán Borsos, Raphaël Marinier, Damien Vincent, Eugene Kharitonov, Olivier Pietquin, Matt Sharifi, Dominik Roblek, Olivier Teboul, David Grangier, Marco Tagliasacchi, et al. Audiolm: a language modeling approach to audio generation. IEEE/ACM transactions on audio, speech, and language processing, 31:2523–2533, 2023.

Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. Advances in neural information processing systems, 33:1877–1901, 2020.

Edresson Casanova, Kelly Davis, Eren Gölge, Görkem Göknar, Iulian Gulea, Logan Hart, Aya Aljafari, Joshua Meyer, Reuben Morais, Samuel Olayemi, et al. Xtts: a massively multilingual zero-shot text-to-speech model. arXiv preprint arXiv:2406.04904, 2024.

Yushen Chen, Zhikang Niu, Ziyang Ma, Keqi Deng, Chunhui Wang, Jian Zhao, Kai Yu, and Xie Chen. F5-tts: A fairytaler that fakes fluent and faithful speech with flow matching. arXiv preprint arXiv:2410.06885, 2024.

Laurent Dinh, David Krueger, and Yoshua Bengio. NICE: non-linear independent components estimation. In 3rd International Conference on Learning Representations, ICLR 2015, San Diego, CA, USA, May 7-9, 2015, Workshop Track Proceedings, 2015.

Laurent Dinh, Jascha Sohl-Dickstein, and Samy Bengio. Density estimation using real NVP. In 5th International Conference on Learning Representations, ICLR 2017, Toulon, France, April 24-26, 2017, Conference Track Proceedings. OpenReview.net, 2017.

Zhihao Du, Qian Chen, Shiliang Zhang, Kai Hu, Heng Lu, Yexin Yang, Hangrui Hu, Siqi Zheng, Yue Gu, Ziyang Ma, et al. Cosyvoice: A scalable multilingual zero-shot text-to-speech synthesizer based on supervised semantic tokens. arXiv preprint arXiv:2407.05407, 2024a.

Zhihao Du, Yuxuan Wang, Qian Chen, Xian Shi, Xiang Lv, Tianyu Zhao, Zhifu Gao, Yexin Yang, Changfeng Gao, Hui Wang, et al. Cosyvoice 2: Scalable streaming speech synthesis with large language models. arXiv preprint arXiv:2412.10117, 2024b.

Sefik Emre Eskimez, Xiaofei Wang, Manthan Thakker, Canrun Li, Chung-Hsien Tsai, Zhen Xiao, Hemin Yang, Zirun Zhu, Min Tang, Xu Tan, et al. E2 tts: Embarrassingly easy fully non-autoregressive zero-shot tts. In 2024 IEEE Spoken Language Technology Workshop (SLT), pages 682–689. IEEE, 2024.

Yuan Gao, Nobuyuki Morioka, Yu Zhang, and Nanxin Chen. E3 tts: Easy end-to-end diffusion-based text to speech. In 2023 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU), pages 1–8. IEEE, 2023a.

Zhifu Gao, Zerui Li, Jiaming Wang, Haoneng Luo, Xian Shi, Mengzhe Chen, Yabin Li, Lingyun Zuo, Zhihao Du, and Shiliang Zhang. Funasr: A fundamental end-to-end speech recognition toolkit. In 24th Annual Conference of the International Speech Communication Association, Interspeech 2023, Dublin, Ireland, August 20-24, 2023, pages 1593–1597. ISCA, 2023b.

Hao-Han Guo, Yao Hu, Kun Liu, Fei-Yu Shen, Xu Tang, Yi-Chen Wu, Feng-Long Xie, Kun Xie, and Kai-Tuo Xu. Fireredtts: A foundation text-to-speech framework for industry-level generative speech applications. arXiv preprint arXiv:2409.03283, 2024.

Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, et al. Lora: Low-rank adaptation of large language models. ICLR, 1(2):3, 2022.

Chia-Yu Hung, Navonil Majumder, Zhifeng Kong, Ambuj Mehrish, Amir Ali Bagherzadeh, Chuan Li, Rafael Valle, Bryan Catanzaro, and Soujanya Poria. Tangoflux: Super fast and faithful text to audio generation with flow matching and clap-ranked preference optimization. arXiv preprint arXiv:2412.21037, 2024.

Ziyue Jiang, Yi Ren, Ruiqi Li, Shengpeng Ji, Boyang Zhang, Zhenhui Ye, Chen Zhang, Bai Jionghao, Xiaoda Yang, Jialong Zuo, et al. Megatts 3: Sparse alignment enhanced latent diffusion transformer for zero-shot speech synthesis. arXiv preprint arXiv:2502.18924, 2025.

Zeqian Ju, Yuancheng Wang, Kai Shen, Xu Tan, Detai Xin, Dongchao Yang, Eric Liu, Yichong Leng, Kaitao Song, Siliang Tang, Zhizheng Wu, Tao Qin, Xiangyang Li, Wei Ye, Shikun Zhang, Jiang Bian, Lei He, Jinyu Li, and Sheng Zhao. Naturalspeech 3: Zero-shot speech synthesis with factorized codec and diffusion models. In Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024. OpenReview.net, 2024.

Nal Kalchbrenner, Erich Elsen, Karen Simonyan, Seb Noury, Norman Casagrande, Edward Lockhart, Florian Stimberg, Aäron van den Oord, Sander Dieleman, and Koray Kavukcuoglu. Efficient neural audio synthesis. In Proceedings of the 35th International Conference on Machine Learning, ICML 2018, Stockholmsmässan, Stockholm, Sweden, July 10-15, 2018, volume 80 of Proceedings of Machine Learning Research, pages 2415–2424. PMLR, 2018.

Jaehyeon Kim, Jungil Kong, and Juhee Son. Conditional variational autoencoder with adversarial learning for end-to-end text-to-speech. In International Conference on Machine Learning, pages 5530–5540. PMLR, 2021.

Durk P Kingma and Prafulla Dhariwal. Glow: Generative flow with invertible 1x1 convolutions. Advances in neural information processing systems, 31, 2018.

Kundan Kumar, Rithesh Kumar, Thibault De Boissiere, Lucas Gestin, Wei Zhen Teoh, Jose Sotelo, Alexandre De Brebisson, Yoshua Bengio, and Aaron C Courville. Melgan: Generative adversarial networks for conditional waveform synthesis. Advances in neural information processing systems, 32, 2019.

Mateusz Łajszczak, Guillermo Cámbara, Yang Li, Fatih Beyhan, Arent Van Korlaar, Fan Yang, Arnaud Joly, Álvaro Martín-Cortinas, Ammar Abbas, Adam Michalski, et al. Base tts: Lessons from building a billion-parameter text-to-speech model on 100k hours of data. arXiv preprint arXiv:2402.08093, 2024.

Matthew Le, Apoorv Vyas, Bowen Shi, Brian Karrer, Leda Sari, Rashel Moritz, Mary Williamson, Vimal Manohar, Yossi Adi, Jay Mahadeokar, et al. Voicebox: Text-guided multilingual universal speech generation at scale. Advances in neural information processing systems, 36:14005–14034, 2023.

Keon Lee, Dong Won Kim, Jaehyeon Kim, and Jaewoong Cho. Ditto-tts: Efficient and scalable zero-shot text-to-speech with diffusion transformer. arXiv preprint arXiv:2406.11427, 2024.

Xiang Lisa Li and Percy Liang. Prefix-tuning: Optimizing continuous prompts for generation. In Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing, ACL/IJCNLP 2021, (Volume 1: Long Papers), Virtual Event, August 1-6, 2021, pages 4582–4597. Association for Computational Linguistics, 2021.

Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matthew Le. Flow matching for generative modeling. In The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023. OpenReview.net, 2023.

Xiao Liu, Kaixuan Ji, Yicheng Fu, Weng Lam Tam, Zhengxiao Du, Zhilin Yang, and Jie Tang. P-tuning v2: Prompt tuning can be comparable to fine-tuning universally across scales and tasks. arXiv preprint arXiv:2110.07602, 2021.

Andrzej Maćkiewicz and Waldemar Ratajczak. Principal components analysis (pca). Computers & Geosciences, 19(3):303–342, 1993.

Shivam Mehta, Ruibo Tu, Jonas Beskow, Éva Székely, and Gustav Eje Henter. Matcha-tts: A fast tts architecture with conditional flow matching. In ICASSP 2024-2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 11341–11345. IEEE, 2024.

Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, and Ilya Sutskever. Robust speech recognition via large-scale weak supervision. In International conference on machine learning, pages 28492–28518. PMLR, 2023.

Danilo Rezende and Shakir Mohamed. Variational inference with normalizing flows. In International conference on machine learning, pages 1530–1538. PMLR, 2015.

Xu Tan, Jiawei Chen, Haohe Liu, Jian Cong, Chen Zhang, Yanqing Liu, Xi Wang, Yichong Leng, Yuanhao Yi, Lei He, et al. Naturalspeech: End-to-end text-to-speech synthesis with human-level quality. IEEE Transactions on Pattern Analysis and Machine Intelligence, 46(6):4234–4245, 2024.

Alexander Tong, Kilian Fatras, Nikolay Malkin, Guillaume Huguet, Yanlei Zhang, Jarrid Rector-Brooks, Guy Wolf, and Yoshua Bengio. Improving and generalizing flow-based generative models with minibatch optimal transport. Trans. Mach. Learn. Res., 2024, 2024.

Jean-Marc Valin and Jan Skoglund. LPCNet: Improving Neural Speech Synthesis Through Linear Prediction. In ICASSP 2019-2019 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 5891–5895. IEEE, 2019.

Aäron van den Oord, Sander Dieleman, Heiga Zen, Karen Simonyan, Oriol Vinyals, Alex Graves, Nal Kalchbrenner, Andrew W. Senior, and Koray Kavukcuoglu. Wavenet: A generative model for raw audio. In The 9th ISCA Speech Synthesis Workshop, SSW 2016, Sunnyvale, CA, USA, September 13-15, 2016, page 125. ISCA, 2016.

Aaron Van Den Oord, Oriol Vinyals, et al. Neural discrete representation learning. Advances in neural information processing systems, 30, 2017.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. Advances in neural information processing systems, 30, 2017.

Chengyi Wang, Sanyuan Chen, Yu Wu, Ziqiang Zhang, Long Zhou, Shujie Liu, Zhuo Chen, Yanqing Liu, Huaming Wang, Jinyu Li, et al. Neural codec language models are zero-shot text to speech synthesizers. arXiv preprint arXiv:2301.02111, 2023a.

Hui Wang, Siqi Zheng, Yafeng Chen, Luyao Cheng, and Qian Chen. Cam++: A fast and efficient network for speaker verification using context-aware masking. 2023b.

Xinsheng Wang, Mingqi Jiang, Ziyang Ma, Ziyu Zhang, Songxiang Liu, Linqin Li, Zheng Liang, Qixi Zheng, Rui Wang, Xiaoqin Feng, et al. Spark-tts: An efficient llm-based text-to-speech model with single-stream decoupled speech tokens. arXiv preprint arXiv:2503.01710, 2025.

Yuancheng Wang, Haoyue Zhan, Liwei Liu, Ruihong Zeng, Haotian Guo, Jiachen Zheng, Qiang Zhang, Xueyao Zhang, Shunsi Zhang, and Zhizheng Wu. Maskgct: Zero-shot text-to-speech with masked generative codec transformer. arXiv preprint arXiv:2409.00750, 2024.

Dongchao Yang, Dingdong Wang, Haohan Guo, Xueyuan Chen, Xixin Wu, and Helen Meng. Sim-plespeech: Towards simple and efficient text-to-speech with scalar latent transformer diffusion models. arXiv preprint arXiv:2406.02328, 2024.

Geng Yang, Shan Yang, Kai Liu, Peng Fang, Wei Chen, and Lei Xie. Multi-band melgan: Faster waveform generation for high-quality text-to-speech. In 2021 IEEE Spoken Language Technology Workshop (SLT), pages 492–498. IEEE, 2021.

## A Contributors

The contributors to the report are listed in alphabetical order as follows:

Bowen Zhang, Congchao Guo, Geng Yang, Hang Yu, Haozhe Zhang, Heidi Lei, Jialong Mai, Junjie Yan, Kaiyue Yang, Mingqi Yang, Peikai Huang, Ruiyang Jin, Sitan Jiang, Weihua Cheng, Yawei Li, Yichen Xiao, Yiying Zhou, Yongmao Zhang, Yuan Lu, Yucen He
