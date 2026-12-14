---
id: qwen:qwen2-audio-technical-report
title: Qwen2-Audio Technical Report
source_url: https://arxiv.org/abs/2407.10759v1
source_sha256: 4ddac6d6b779f567efffb06144a4a9030e8524168ca54e504e26c81767758826
arxiv_id: 2407.10759
arxiv_version: v1
arxiv_eprint_sha256: 475f9eb083947b2ab11af8adc1c47db7e5f03afda368e56ca5525d414781f55f
arxiv_main_tex: arxiv.tex
---
# Qwen2-Audio Technical Report

Yunfei Chu$^*$$^{\dag}$ Jin Xu$^*$$^{\dag}$ Qian Yang$^*$ Haojie Wei\
Xipin Wei Zhifang Guo Yichong Leng Yuanjun Lv Jinzheng He\
Junyang Lin Chang Zhou$^{\dag}$ Jingren Zhou\
Qwen Team, Alibaba Group\
\
Code & Demo & Models:   <https://github.com/QwenLM/Qwen2-Audio>

**Abstract**

We introduce the latest progress of Qwen-Audio, a large-scale audio-language model called Qwen2-Audio, which is capable of accepting various audio signal inputs and performing audio analysis or direct textual responses with regard to speech instructions. In contrast to complex hierarchical tags, we have simplified the pre-training process by utilizing natural language prompts for different data and tasks, and have further expanded the data volume. We have boosted the instruction-following capability of Qwen2-Audio and implemented two distinct audio interaction modes for voice chat and audio analysis. In the voice chat mode, users can freely engage in voice interactions with Qwen2-Audio without text input. In the audio analysis mode, users could provide audio and text instructions for analysis during the interaction. Note that we do not use any system prompts to switch between voice chat and audio analysis modes. Qwen2-Audio is capable of intelligently comprehending the content within audio and following voice commands to respond appropriately. For instance, in an audio segment that simultaneously contains sounds, multi-speaker conversations, and a voice command, Qwen2-Audio can directly understand the command and provide an interpretation and response to the audio. Additionally, DPO has optimized the model’s performance in terms of factuality and adherence to desired behavior. According to the evaluation results from AIR-Bench, Qwen2-Audio outperformed previous SOTAs, such as Gemini-1.5-pro, in tests focused on audio-centric instruction-following capabilities. Qwen2-Audio is open-sourced with the aim of fostering the advancement of the multi-modal language community.

![](images/adbc65da17e9cbfb46041ba69f918fbebbaa9ee1d98ac93810fcbd86d6aecf59.webp)

Figure 1: Performance of Qwen2-Audio, Qwen-Audio and previous top-tiers from LALMs such as SpeechT5 [2], SpeechNet [6], SpeechLLaMA [35], SALMONN [31], Whisper [26] Pengi [11], and SpeechVerse [10]. We demonstrate the test set results across the 10 datasets covering Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC), and instruction-following benchmark  [37]. The results of ASR datasets, such as Librispeech and Aishell2 refer to 1 - WER%. The results of CoVoST2 is the average BLEU score of seven translation directions (en-de, de-en, en-zh, zh-en, es-en, fr-en and it-en). The results of the AIR-Bench chat benchmark encompass four dimensions: speech, sound, music, and mixed. Scores for each dimension are automatically assessed by GPT-4, with values ranging from 0 to 10. Qwen2-Audio achieves remarkable performance without requiring any task-specific fine-tuning, surpassing its counterparts.

# 1 Introduction

Audio serves as a crucial medium for interaction and communication among humans and other living beings, carrying rich information content. A comprehensive understanding of various forms of audio signals is paramount to achieving Artificial General Intelligence (AGI). Recently, significant advancements have been made in the development of large audio-language models (LALMs) \[7, 10, 18, 31, 21\], demonstrating remarkable achievements in comprehending diverse speech signals, performing speech signal analysis, and complex reasoning.

In this report, we develop Qwen2-Audio, with a primary focus on enhancing its instruction-following capabilities. Qwen2-Audio is a Large Audio-Language Model (LALM) designed to process both audio and text inputs to generate textual outputs. Compared to previous models, Qwen2-Audio significantly scales up the training dataset. To reduce the gap between pre-training and post-training stages, we simplify the pre-training process by directly using natural language prompts for various data and tasks, as illustrated in figure 2. Following the practices in Large Language Models (LLMs) \[20, 25\], we further conduct instruction tuning and direct preference optimization to align the model’s outputs with human preferences.

Qwen2-Audio operates in two distinct modes: Audio Analysis and Voice Chat. These two modes are differentiated by their functionality, but there is no need for users to distinguish between them during use. In the audio analysis mode, users can leverage Qwen2-Audio to analyze a diverse range of audio types, including speech, sound, music, or various mixed audio forms. Commands can be issued either through audio or text, and Qwen2-Audio will autonomously discern the command segments within the audio. Conversely, in voice chat mode, users can interact with Qwen2-Audio as if it were a conversational agent, engaging in unrestricted dialogue. Audio interaction is available, and users can switch to text interaction at any moment they choose. For instance, if a user inputs an audio clip where the initial part is the sound of typing on a keyboard, followed by the user asking "What is this sound?" in spoken language, Qwen2-Audio is expected to respond directly with "This is the sound of a keyboard."

As shown in Figure 1, extensive evaluation demonstrates that Qwen2-Audio, without any task-specific fine-tuning, outperforms previous LALMs across a diverse range of tasks. Among them, Qwen2-Audio achieves state-of-the-art performance on the test set of Aishell2, FLUERS-zh, VocalSound and AIR-Bench chat benchmark.

# 2 Methodology

![](images/79d928e351cbcf7e9b17952a965b2da58581d9595c43e6f5e1ace32dc74cb41c.webp)

Figure 2: The overview of three-stage training process of Qwen2-Audio.

#### Model Architecture

The training process of Qwen2-Audio is depicted in Figure 2, which contains an audio encoder and a large language model. Given the paired data $(\bm{a}, \bm{x})$, where the $\bm{a}$ and $\bm{x}$ denote the audio sequences and text sequences, the training objective is to maximize the next text token probability as $$\begin{equation}
    \mathcal{P}_{\theta}(x_t|\bm{x}_{<t}, \text{Encoder}_{\phi}(\bm{a})),
\end{equation}$$ conditioning on audio representations and previous text sequences $\bm{x}_{<t}$, where $\theta$ and $\phi$ denote the trainable parameters of the LLM and audio encoder respectively.

Different from Qwen-Audio, the initialization of the audio encoder of Qwen2-Audio is based on the Whisper-large-v3 model \[26\]. To preprocess the audio data, we resamples it to a frequency of 16kHz and converts the raw waveform into 128-channel mel-spectrogram using a window size of 25ms and a hop size of 10ms. Additionally, a pooling layer with a stride of two is incorporated to reduce the length of the audio representation. As a result, each frame of the encoder output approximately corresponds to a 40ms segment of the original audio signal. Qwen2-Audio still incorporates the large language model Qwen-7B \[4\] as its foundational component. The total parameters of Qwen2-Audio is 8.2B parameters.

#### Pre-training

At the pre-training stage, we replace the hierarchical tags \[7\] with the natural language prompts. As shown in Figure 2. We find that using language prompts can improve better generalization ability and better instruction following ability.

![](images/059f9f3521b4c1454141778a4782fd16c76040b86da0ca95e6995f698d0e7312.webp)

Figure 3: Statistics (hours) of pre-training dataset.

#### Supervised Fine-tuning

The thorough pretraining of Qwen2-Audio has equipped the model with a comprehensive understanding of audio content. Building upon this, we employ instruction-based fine-tuning techniques to improve the ability of the model to align with human intent, resulting in an interactive chat model. Our prelimilary study emphasizes the critical influence of the quality and complexity of SFT data on the model’s performance. Accordingly, a meticulously curated set of high-quality SFT data was collected, with rigorous quality control procedures implemented.

We consider two distinct modes for human interactions:

- **Audio Analysis**: In the audio analysis mode, users are afforded the flexibility to have Qwen2-Audio analyze a diverse array of audio. User instructions can be given either through audio or text.

  This mode is often used for offline analysis of audio files.

- **Voice Chat**: In the voice chat mode, users are encouraged to engage in voice conversations with Qwen2-Audio, asking a wide range of questions. Please feel free to consider it your voice chat assistant.

  This mode is often used for online interaction with LALMs.

For consistency and model uniformity, both interaction modes were jointly trained, thus users will not experience mode differentiation during use, nor is it necessary to switch between different modes using separate system prompts. The two modes are seamlessly integrated in actual use.

#### Direct Preference Optimization

We employ DPO \[27\] to further optimize models to follow human preferences. By obtaining the dataset $\mathcal{D}$ with the triplet data $(\bm{x}, \bm{y_w}, \bm{y_l})$, where $\bm{x}$ is the input sequence with input audio, and $\bm{y_w}$ and $\bm{y_l}$ are the human-annotated good and bad responses respectively, we optimize the model $\mathcal{P}_\theta$ as follows: $$\begin{equation}
    \mathcal{L}_{\text{DPO}}(\mathcal{P}_\theta; \mathcal{P}_{\text{ref}}) = -\mathbb{E}_{(\bm{x}, \bm{y_w}, \bm{y_l}) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\mathcal{P}_\theta(\bm{y_w} \mid \bm{x})}{\mathcal{P}_{\text{ref}}(\bm{y_w} \mid \bm{x})} - \beta \log \frac{\mathcal{P}_\theta(\bm{y_l} \mid \bm{x})}{\mathcal{P}_{\text{ref}}(\bm{y_l} \mid \bm{x})} \right) \right],
\end{equation}$$ where $\mathcal{P}_{\text{ref}}$ denotes the reference model initialized with $\mathcal{P}_\theta$, $\sigma$ represents sigmoid function and $\beta$ is a hyperparameter. Figure 2 illustrates the three-stage training process of Qwen2-Audio.

<table>
<caption>Table 3: Summary of Evaluation Benchmarks for Qwen2-Audio.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Task</strong></th>
<th style="text-align: center;"><strong>Description</strong></th>
<th style="text-align: center;"><strong>Dataset</strong></th>
<th style="text-align: center;"><strong>Split</strong></th>
<th style="text-align: center;"><strong>Metric</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">ASR</td>
<td style="text-align: center;">Automatic Speech Recognition</td>
<td style="text-align: center;">Fleurs [9]</td>
<td style="text-align: center;">dev | test</td>
<td style="text-align: center;">WER</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Aishell2 [13]</td>
<td style="text-align: center;">test</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Librispeech [22]</td>
<td style="text-align: center;">dev | test</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Common Voice [3]</td>
<td style="text-align: center;">dev | test</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">S2TT</td>
<td style="text-align: center;">Speech-to-Text Translation</td>
<td style="text-align: center;">CoVoST2 [32]</td>
<td style="text-align: center;">test</td>
<td style="text-align: center;">BLEU <a href="#fn1" class="footnote-ref" id="fnref1" role="doc-noteref"><sup>1</sup></a> [23]</td>
</tr>
<tr>
<td style="text-align: left;">SER</td>
<td style="text-align: center;">Speech Emotion Recognition</td>
<td style="text-align: center;">Meld [24]</td>
<td style="text-align: center;">test</td>
<td style="text-align: center;">ACC</td>
</tr>
<tr>
<td style="text-align: left;">VSC</td>
<td style="text-align: center;">Vocal Sound Classification</td>
<td style="text-align: center;">VocalSound [16]</td>
<td style="text-align: center;">test</td>
<td style="text-align: center;">ACC</td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 3: Summary of Evaluation Benchmarks for Qwen2-Audio.</caption>
<tbody>
<tr>
<td style="text-align: left;">AIR-Bench</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">Chat-Benchmark-Speech</td>
<td style="text-align: center;"><table>
<caption>Table 3: Summary of Evaluation Benchmarks for Qwen2-Audio.</caption>
<tbody>
<tr>
<td style="text-align: center;">Fisher [8]</td>
</tr>
<tr>
<td style="text-align: center;">SpokenWOZ [29]</td>
</tr>
<tr>
<td style="text-align: center;">IEMOCAP [29]</td>
</tr>
<tr>
<td style="text-align: center;">Common voice [3]</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">dev | test</td>
<td style="text-align: center;">GPT-4 Eval</td>
</tr>
<tr>
<td style="text-align: left;"><span>2-5</span></td>
<td style="text-align: center;">Chat-Benchmark-Sound</td>
<td style="text-align: center;">Clotho [12]</td>
<td style="text-align: center;">dev | test</td>
<td style="text-align: center;">GPT-4 Eval</td>
</tr>
<tr>
<td style="text-align: left;"><span>2-5</span></td>
<td style="text-align: center;">Chat-Benchmark-Music</td>
<td style="text-align: center;">MusicCaps [1]</td>
<td style="text-align: center;">dev | test</td>
<td style="text-align: center;">GPT-4 Eval</td>
</tr>
<tr>
<td style="text-align: left;"><span>2-5</span></td>
<td style="text-align: center;">Chat-Benchmark-Mixed-Audio</td>
<td style="text-align: center;"><table>
<caption>Table 3: Summary of Evaluation Benchmarks for Qwen2-Audio.</caption>
<tbody>
<tr>
<td style="text-align: center;">Common voice [3]</td>
</tr>
<tr>
<td style="text-align: center;">AudioCaps [17]</td>
</tr>
<tr>
<td style="text-align: center;">MusicCaps [1]</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">dev | test</td>
<td style="text-align: center;">GPT-4 Eval</td>
</tr>
</tbody>
</table>
<hr />
<ol>
<li id="fn1">https://github.com/mjpost/sacrebleu↩︎</li>
</ol>

# 3 Experiments

## 3.1 Evaluation

In practice, we have found that many previous test datasets are highly limited and cannot adequately reflect performance in real-world scenarios, such as some SLU (Spoken Language Understanding) and SER (Speech Emotion Recognition) datasets. Therefore, we mainly evaluated performance directly on AIR-Bench. We discovered that the scores from AIR-Bench align more closely with the actual user interaction experience. Meanwhile, in order to assess the universal understanding capabilities of Qwen2-Audio, as shown in Table 2, we still perform a comprehensive evaluation that encompasses various tasks, namely Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC). The evaluation is conducted across 13 datasets. The evaluation datasets are rigorously excluded from the training data to avoid data leakage. The models we compare include open-source models and callable APIs, such as Gemini.

<table>
<caption>Table 4: The results of Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC), and AIR-Bench chat benchmark. Note that for Qwen2-Audio, the results for Fleurs are zero-shot, whereas the results for Common Voice are not zero-shot.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Task</strong></th>
<th style="text-align: center;"><strong>Dataset</strong></th>
<th style="text-align: center;"><strong>Model</strong></th>
<th style="text-align: center;"><strong>Performance</strong></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>4-5</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>Metrics</strong></td>
<td style="text-align: center;"><strong>Results</strong></td>
</tr>
<tr>
<td style="text-align: left;">ASR</td>
<td style="text-align: center;"><table>
<caption>Table 4: The results of Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC), and AIR-Bench chat benchmark. Note that for Qwen2-Audio, the results for Fleurs are zero-shot, whereas the results for Common Voice are not zero-shot.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Librispeech</strong></td>
</tr>
<tr>
<td style="text-align: center;"><em>dev-clean</em> | <em>dev-other</em> |</td>
</tr>
<tr>
<td style="text-align: center;"><em>test-clean</em> | <em>test-other</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">SpeechT5 [2]</td>
<td style="text-align: center;">WER <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math></td>
<td style="text-align: center;">2.1 | 5.5 | 2.4 | 5.8</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">SpeechNet [6]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">- | - | 30.7 | -</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">SLM-FT [34]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">- | - | 2.6 | 5.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">SALMONN [31]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">- | - | 2.1 | 4.9</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">SpeechVerse [10]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">- | - | 2.1 | 4.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen-Audio [7]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">1.8 | 4.0 | 2.0 | 4.2</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen2-Audio</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>1.3</strong> | <strong>3.4</strong> | <strong>1.6</strong> | <strong>3.6</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>2-5</span></td>
<td style="text-align: center;"><table>
<caption>Table 4: The results of Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC), and AIR-Bench chat benchmark. Note that for Qwen2-Audio, the results for Fleurs are zero-shot, whereas the results for Common Voice are not zero-shot.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Common Voice 15</strong></td>
</tr>
<tr>
<td style="text-align: center;"><em>en</em> | <em>zh</em> | <em>yue</em> | <em>fr</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">Whisper-large-v3 [26]</td>
<td style="text-align: center;">WER <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math></td>
<td style="text-align: center;">9.3 | 12.8 | 10.9 | 10.8</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen2-Audio</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>8.6</strong> | <strong>6.9</strong> | <strong>5.9</strong> | <strong>9.6</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>2-5</span></td>
<td style="text-align: center;"><table>
<caption>Table 4: The results of Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC), and AIR-Bench chat benchmark. Note that for Qwen2-Audio, the results for Fleurs are zero-shot, whereas the results for Common Voice are not zero-shot.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Fleurs</strong></td>
</tr>
<tr>
<td style="text-align: center;"><em>zh</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">Whisper-large-v3 [26]</td>
<td style="text-align: center;">WER <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math></td>
<td style="text-align: center;">7.7</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen2-Audio</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>7.5</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>2-5</span></td>
<td style="text-align: center;"><table>
<caption>Table 4: The results of Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC), and AIR-Bench chat benchmark. Note that for Qwen2-Audio, the results for Fleurs are zero-shot, whereas the results for Common Voice are not zero-shot.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Aishell2</strong></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mic</em> | <em>iOS</em> | <em>Android</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">MMSpeech-base [39]</td>
<td style="text-align: center;">WER <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math></td>
<td style="text-align: center;">4.5 | 3.9 | 4.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Paraformer-large [15]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">- | <strong>2.9</strong> | -</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen-Audio [7]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">3.3 | 3.1 | 3.3</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen2-Audio</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>3.0</strong> | 3.0 | <strong>2.9</strong></td>
</tr>
<tr>
<td style="text-align: left;">S2TT</td>
<td style="text-align: center;"><table>
<caption>Table 4: The results of Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC), and AIR-Bench chat benchmark. Note that for Qwen2-Audio, the results for Fleurs are zero-shot, whereas the results for Common Voice are not zero-shot.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>CoVoST2</strong></td>
</tr>
<tr>
<td style="text-align: center;"><em>en-de</em> | <em>de-en</em> |</td>
</tr>
<tr>
<td style="text-align: center;"><em>en-zh</em> | <em>zh-en</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">SALMONN [31]</td>
<td style="text-align: center;">BLEU <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math></td>
<td style="text-align: center;">18.6 | - | 33.1 | -</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">SpeechLLaMA [35]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">- | 27.1 | - | 12.3</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">BLSP [33]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">14.1 | - | - | -</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen-Audio [7]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">25.1 | 33.9 | 41.5 | 15.7</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen2-Audio</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>29.9</strong> | <strong>35.2</strong> | <strong>45.2</strong> | <strong>24.4</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>2-5</span></td>
<td style="text-align: center;"><table>
<caption>Table 4: The results of Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC), and AIR-Bench chat benchmark. Note that for Qwen2-Audio, the results for Fleurs are zero-shot, whereas the results for Common Voice are not zero-shot.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>CoVoST2</strong></td>
</tr>
<tr>
<td style="text-align: center;"><em>es-en</em> | <em>fr-en</em> | <em>it-en</em> |</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">SpeechLLaMA [35]</td>
<td style="text-align: center;">BLEU <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math></td>
<td style="text-align: center;">27.9 | 25.2 | 25.9</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen-Audio [7]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>39.7</span> | <strong>38.5</strong> | <span>36.0</span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen2-Audio</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>40.0</strong> | <strong>38.5</strong> | <strong>36.3</strong></td>
</tr>
<tr>
<td style="text-align: left;">SER</td>
<td style="text-align: center;"><strong>Meld</strong></td>
<td style="text-align: center;">WavLM-large [5]</td>
<td style="text-align: center;">ACC <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math></td>
<td style="text-align: center;">0.542</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen-Audio [7]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>0.557</strong></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen2-Audio</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>0.553</span></td>
</tr>
<tr>
<td style="text-align: left;">VSC</td>
<td style="text-align: center;"><strong>VocalSound</strong></td>
<td style="text-align: center;">CLAP [14]</td>
<td style="text-align: center;">ACC <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math></td>
<td style="text-align: center;">0.4945</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Pengi [11]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">0.6035</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen-Audio [7]</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">0.9289</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Qwen2-Audio</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>0.9392</strong></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 4: The results of Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC), and AIR-Bench chat benchmark. Note that for Qwen2-Audio, the results for Fleurs are zero-shot, whereas the results for Common Voice are not zero-shot.</caption>
<tbody>
<tr>
<td style="text-align: left;">AIR-Bench</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: The results of Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC), and AIR-Bench chat benchmark. Note that for Qwen2-Audio, the results for Fleurs are zero-shot, whereas the results for Common Voice are not zero-shot.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Chat Benchmark</strong></td>
</tr>
<tr>
<td style="text-align: center;"><em>Speech</em> | <em>Sound</em> |</td>
</tr>
<tr>
<td style="text-align: center;"><em>Music</em> | <em>Mixed-Audio</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: The results of Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC), and AIR-Bench chat benchmark. Note that for Qwen2-Audio, the results for Fleurs are zero-shot, whereas the results for Common Voice are not zero-shot.</caption>
<tbody>
<tr>
<td style="text-align: center;">SALMONN [31]</td>
</tr>
<tr>
<td style="text-align: center;">BLSP [33]</td>
</tr>
<tr>
<td style="text-align: center;">Pandagpt [30]</td>
</tr>
<tr>
<td style="text-align: center;">Macaw-LLM [19]</td>
</tr>
<tr>
<td style="text-align: center;">SpeechGPT [38]</td>
</tr>
<tr>
<td style="text-align: center;">Next-gpt [36]</td>
</tr>
<tr>
<td style="text-align: center;">Qwen-Audio [7]</td>
</tr>
<tr>
<td style="text-align: center;">Gemini-1.5-pro [28]</td>
</tr>
<tr>
<td style="text-align: center;">Qwen2-Audio</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">GPT-4 <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math></td>
<td style="text-align: center;"><table>
<caption>Table 4: The results of Automatic Speech Recognition (ASR), Speech-to-Text Translation (S2TT), Speech Emotion Recognition (SER), Vocal Sound Classification (VSC), and AIR-Bench chat benchmark. Note that for Qwen2-Audio, the results for Fleurs are zero-shot, whereas the results for Common Voice are not zero-shot.</caption>
<tbody>
<tr>
<td style="text-align: center;">6.16 | 6.28 | 5.95 | 6.08</td>
</tr>
<tr>
<td style="text-align: center;">6.17 | 5.55 | 5.08 | 5.33</td>
</tr>
<tr>
<td style="text-align: center;">3.58 | 5.46 | 5.06 | 4.25</td>
</tr>
<tr>
<td style="text-align: center;">0.97 | 1.01 | 0.91 | 1.01</td>
</tr>
<tr>
<td style="text-align: center;">1.57 | 0.95 | 0.95 | 4.13</td>
</tr>
<tr>
<td style="text-align: center;">3.86 | 4.76 | 4.18 | 4.13</td>
</tr>
<tr>
<td style="text-align: center;">6.47 | 6.95 | 5.52 | 6.08</td>
</tr>
<tr>
<td style="text-align: center;">6.97 | 5.49 | 5.06 | 5.27</td>
</tr>
<tr>
<td style="text-align: center;"><strong>7.18</strong> | <strong>6.99</strong> | <strong>6.79</strong> | <strong>6.77</strong></td>
</tr>
</tbody>
</table></td>
</tr>
</tbody>
</table>

## 3.2 Main Results

In this section, we present a comprehensive evaluation of the Qwen2-Audio model, assessing its performance across various tasks without any task-specific fine-tuning. We begin by examining its English Automatic Speech Recognition (ASR) results, as depicted in Table 4, where Qwen2-Audio exhibits superior performance compared to previous multi-task learning models. Specifically, it achieves a 1.6% and 3.6% WER on the librispeech test-clean and test-other datasets, respectively. Compared with Whisper-large-v3 on Fleurs zh subset, we achieve better results than Whisper-large-v3. One point to note is that Qwen2-Audio is not evaluated in a zero-shot manner on the Common Voice 15 dataset, whereas Whisper’s results are obtained in a zero-shot fashion. However, on the Fleurs dataset, both Qwen2-Audio and Whisper are evaluated in a zero-shot manner. Furthermore, we evaluate Qwen2-Audio’s speech translation performance on the CoVoST2 dataset. The results reveal that Qwen2-Audio outperforms the baselines by a substantial margin across all seven translation directions. For sound, we analyze the performance of Qwen2-Audio on SER, and VSC, as summarized in Table 4. Across these tasks, Qwen2-Audio consistently outperforms the baselines by a significant margin.

Lastly, to objectively evaluate the chat capabilities of Qwen2-Audio, we measured its performance on the chat benchmark of the AIR-Bench \[37\]. Note that since Gemini-1.5 \[28\][^1] cannot correctly return some test samples due to its SAFETY reasons during testing, the number of samples of Gemini-1.5 on AIR-Bench-chat has been reduced by about 1/5. As shown in table 4, Qwen2-Audio demonstrates state-of-the-art (SOTA) instruction-following capabilities across speech, sound music and mixed-Audio subsets. It shows substantial improvements compared to Qwen-Audio and significantly outperforms other LALMs.

# 4 Cases

Here, we present a part of cases to illustrate Qwen2-Audio’s audio-based interaction capabilities. For more impressive examples, please refer to <https://github.com/QwenLM/Qwen2-Audio>.

![](images/b5096b1d36206ad4ef877fd67464565bfb6e5f21c8bc00aec6dfa1ae8365f243.webp)

Figure 4: Example showing Qwen2-Audio’s capability in free chat around speech.

![](images/af9a69ed28b7f7be5133ec99bc79749a3190bb6656e11d698d05522f5b831117.webp)

Figure 5: Example showing Qwen2-Audio’s capability in free chat around speech.

![](images/dafc9662000c643b966dbf2e1107df9f74bb5b815d54b1e76138dc884c2f237c.webp)

Figure 6: Example showing Qwen2-Audio’s capability in free chat around speech and nature sound.

![](images/8c0a49832b4adb03add122e9be2246e58a4b1a608f63e9e35ab128a088ea6440.webp)

Figure 7: Example showing Qwen2-Audio’s capability in speech analysis.

![](images/5625570af90fe1775ba60259fd4d2e9aeb7f2df2b2b98e438aaf4e4f2da1a38e.webp)

Figure 8: Example showing Qwen2-Audio’s capability in sound analysis.

![](images/7a3790d3f4d06b1396115ad51fcea03e6a30e908158bf50bcc87a867dc2da5e1.webp)

Figure 9: Example showing Qwen2-Audio’s capability in music analysis.

![](images/2ea77fa6c72292d7125f82631dd6ccd22ef2a966e4228c4954b5ecc7412adc68.webp)

Figure 10: Example showing Qwen2-Audio’s robustness in mixed audio analysis.

# 5 Conclusion

In this paper, we present Qwen2-Audio, which builds upon Qwen-Audio’s capability to analyze various types of audio while also being endowed with voice interaction abilities. During the pre-training stage, we utilized natural language prompts for different data and tasks and have further expanded the data volume. In the SFT phase, we enhanced Qwen2-Audio’s alignment with human interaction by increasing the quantity, quality, and complexity of SFT data, thereby enabling seamless voice and text interactions. Additionally, we improved Qwen2-Audio’s response quality through the DPO stage. Objective metrics tested on diverse benchmarks demonstrate Qwen2-Audio’s proficiency in audio understanding and dialogue capabilities. The cases presented within the paper also illustrate Qwen2-Audio’s fluent and flexible voice interaction capability.

# 6 Acknowledgements

We express our gratitude to Jinze Bai, Shuai Bai, Peng Wang, Sinan Tan, Shijie Wang, Kai Dang for their insightful discussion.

## References

[1] Andrea Agostinelli, Timo I Denk, Zalán Borsos, Jesse Engel, Mauro Verzetti, Antoine Caillon, Qingqing Huang, Aren Jansen, Adam Roberts, Marco Tagliasacchi, et al. Musiclm: Generating music from text. *arXiv preprint arXiv:2301.11325*, 2023.

[2] Junyi Ao, Rui Wang, Long Zhou, Chengyi Wang, Shuo Ren, Yu Wu, Shujie Liu, Tom Ko, Qing Li, Yu Zhang, et al. Speecht5: Unified-modal encoder-decoder pre-training for spoken language processing. *arXiv:2110.07205*, 2021.

[3] R. Ardila, M. Branson, K. Davis, M. Henretty, M. Kohler, J. Meyer, R. Morais, L. Saunders, F. M. Tyers, and G. Weber. Common voice: A massively-multilingual speech corpus. In *Proceedings of the 12th Conference on Language Resources and Evaluation (LREC 2020)*, pages 4211–4215, 2020.

[4] Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei Huang, et al. Qwen technical report. *arXiv preprint arXiv:2309.16609*, 2023.

[5] Sanyuan Chen, Chengyi Wang, Zhengyang Chen, Yu Wu, Shujie Liu, Zhuo Chen, Jinyu Li, Naoyuki Kanda, Takuya Yoshioka, Xiong Xiao, Jian Wu, Long Zhou, Shuo Ren, Yanmin Qian, Yao Qian, Jian Wu, Michael Zeng, Xiangzhan Yu, and Furu Wei. Wavlm: Large-scale self-supervised pre-training for full stack speech processing. *IEEE J. Sel. Top. Signal Process.*, 2022.

[6] Yi-Chen Chen, Po-Han Chi, Shu-wen Yang, Kai-Wei Chang, Jheng-hao Lin, Sung-Feng Huang, Da-Rong Liu, Chi-Liang Liu, Cheng-Kuang Lee, and Hung-yi Lee. Speechnet: A universal modularized model for speech processing tasks. *arXiv:2105.03070*, 2021.

[7] Yunfei Chu, Jin Xu, Xiaohuan Zhou, Qian Yang, Shiliang Zhang, Zhijie Yan, Chang Zhou, and Jingren Zhou. Qwen-audio: Advancing universal audio understanding via unified large-scale audio-language models. *arXiv preprint arXiv:2311.07919*, 2023.

[8] Christopher Cieri, David Miller, and Kevin Walker. The fisher corpus: A resource for the next generations of speech-to-text. In *LREC*, volume 4, pages 69–71, 2004.

[9] Alexis Conneau, Min Ma, Simran Khanuja, Yu Zhang, Vera Axelrod, Siddharth Dalmia, Jason Riesa, Clara Rivera, and Ankur Bapna. Fleurs: Few-shot learning evaluation of universal representations of speech. *2022 IEEE Spoken Language Technology Workshop (SLT)*, pages 798–805, 2022. URL <https://api.semanticscholar.org/CorpusID:249062909>.

[10] Nilaksh Das, Saket Dingliwal, Srikanth Ronanki, Rohit Paturi, David Huang, Prashant Mathur, Jie Yuan, Dhanush Bekal, Xing Niu, Sai Muralidhar Jayanthi, et al. Speechverse: A large-scale generalizable audio language model. *arXiv preprint arXiv:2405.08295*, 2024.

[11] Soham Deshmukh, Benjamin Elizalde, Rita Singh, and Huaming Wang. Pengi: An audio language model for audio tasks. *CoRR*, 2023.

[12] Konstantinos Drossos, Samuel Lipping, and Tuomas Virtanen. Clotho: an audio captioning dataset. In *2020 IEEE International Conference on Acoustics, Speech and Signal Processing, ICASSP 2020, Barcelona, Spain, May 4-8, 2020*. IEEE, 2020.

[13] Jiayu Du, Xingyu Na, Xuechen Liu, and Hui Bu. transforming mandarin ASR research into industrial scale. abs/1808.10583, 2018.

[14] Benjamin Elizalde, Soham Deshmukh, Mahmoud Al Ismail, and Huaming Wang. learning audio concepts from natural language supervision. abs/2206.04769, 2022.

[15] Zhifu Gao, Zerui Li, Jiaming Wang, Haoneng Luo, Xian Shi, Mengzhe Chen, Yabin Li, Lingyun Zuo, Zhihao Du, Zhangyu Xiao, and Shiliang Zhang. Funasr: A fundamental end-to-end speech recognition toolkit. *CoRR*, abs/2305.11013, 2023.

[16] Yuan Gong, Jin Yu, and James R. Glass. Vocalsound: A dataset for improving human vocal sounds recognition. In *IEEE International Conference on Acoustics, Speech and Signal Processing, ICASSP 2022, Virtual and Singapore, 23-27 May 2022*, pages 151–155. IEEE, 2022. . URL <https://doi.org/10.1109/ICASSP43922.2022.9746828>.

[17] Chris Dongjoo Kim, Byeongchang Kim, Hyunmin Lee, and Gunhee Kim. Audiocaps: Generating captions for audios in the wild. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, 2019.

[18] Zhifeng Kong, Arushi Goel, Rohan Badlani, Wei Ping, Rafael Valle, and Bryan Catanzaro. Audio flamingo: A novel audio language model with few-shot learning and dialogue abilities. *arXiv preprint arXiv:2402.01831*, 2024.

[19] Chenyang Lyu, Minghao Wu, Longyue Wang, Xinting Huang, Bingshuai Liu, Zefeng Du, Shuming Shi, and Zhaopeng Tu. Macaw-llm: Multi-modal language modeling with image, audio, video, and text integration. *CoRR*, abs/2306.09093, 2023.

[20] OpenAI. Gpt-4 technical report, 2023.

[21] OpenAI. Gpt-4o, 2024. URL <https://openai.com/index/hello-gpt-4o/>.

[22] Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur. Librispeech: An ASR corpus based on public domain audio books. In *2015 IEEE International Conference on Acoustics, Speech and Signal Processing, ICASSP 2015, South Brisbane, Queensland, Australia, April 19-24, 2015*. IEEE, 2015.

[23] Kishore Papineni, Salim Roukos, Todd Ward, and Wei-Jing Zhu. Bleu: a method for automatic evaluation of machine translation. In *Proceedings of the 40th annual meeting of the Association for Computational Linguistics*, 2002.

[24] Soujanya Poria, Devamanyu Hazarika, Navonil Majumder, Gautam Naik, Erik Cambria, and Rada Mihalcea. A multimodal multi-party dataset for emotion recognition in conversations. In *Proceedings of the 57th Conference of the Association for Computational Linguistics, ACL 2019, Florence, Italy, July 28- August 2, 2019, Volume 1: Long Papers*. Association for Computational Linguistics, 2019.

[25] Qwen. Introducing qwen-7b: Open foundation and human-aligned models (of the state-of-the-arts), 2023. URL <https://github.com/QwenLM/Qwen-7B>.

[26] Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, and Ilya Sutskever. Robust speech recognition via large-scale weak supervision. In *International Conference on Machine Learning, ICML 2023, 23-29 July 2023, Honolulu, Hawaii, USA*, 2023.

[27] Rafael Rafailov, Archit Sharma, Eric Mitchell, Christopher D Manning, Stefano Ermon, and Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. *Advances in Neural Information Processing Systems*, 36, 2024.

[28] Machel Reid, Nikolay Savinov, Denis Teplyashin, Dmitry Lepikhin, Timothy Lillicrap, Jean-baptiste Alayrac, Radu Soricut, Angeliki Lazaridou, Orhan Firat, Julian Schrittwieser, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. *arXiv preprint arXiv:2403.05530*, 2024.

[29] Shuzheng Si, Wentao Ma, Yuchuan Wu, Yinpei Dai, Haoyu Gao, Ting-En Lin, Hangyu Li, Rui Yan, Fei Huang, and Yongbin Li. Spokenwoz: A large-scale speech-text benchmark for spoken task-oriented dialogue in multiple domains. *arXiv preprint arXiv:2305.13040*, 2023.

[30] Yixuan Su, Tian Lan, Huayang Li, Jialu Xu, Yan Wang, and Deng Cai. Pandagpt: One model to instruction-follow them all. *arXiv:2305.16355*, 2023.

[31] Changli Tang, Wenyi Yu, Guangzhi Sun, Xianzhao Chen, Tian Tan, Wei Li, Lu Lu, Zejun MA, and Chao Zhang. : Towards generic hearing abilities for large language models. In *The Twelfth International Conference on Learning Representations*, 2024. URL <https://openreview.net/forum?id=14rn7HpKVk>.

[32] Changhan Wang, Anne Wu, and Juan Miguel Pino. Covost 2: A massively multilingual speech-to-text translation corpus. abs/2007.10310, 2020. URL <https://arxiv.org/abs/2007.10310>.

[33] Chen Wang, Minpeng Liao, Zhongqiang Huang, Jinliang Lu, Junhong Wu, Yuchen Liu, Chengqing Zong, and Jiajun Zhang. Blsp: Bootstrapping language-speech pre-training via behavior alignment of continuation writing. *arXiv:2309.00916*, 2023.

[34] Mingqiu Wang, Wei Han, Izhak Shafran, Zelin Wu, Chung-Cheng Chiu, Yuan Cao, Yongqiang Wang, Nanxin Chen, Yu Zhang, Hagen Soltau, Paul K. Rubenstein, Lukas Zilka, Dian Yu, Zhong Meng, Golan Pundak, Nikhil Siddhartha, Johan Schalkwyk, and Yonghui Wu. bridge the thin gap between speech and text foundation models. abs/2310.00230, 2023.

[35] Jian Wu, Yashesh Gaur, Zhuo Chen, Long Zhou, Yimeng Zhu, Tianrui Wang, Jinyu Li, Shujie Liu, Bo Ren, Linquan Liu, and Yu Wu. On decoder-only architecture for speech-to-text and large language model integration. abs/2307.03917, 2023.

[36] Shengqiong Wu, Hao Fei, Leigang Qu, Wei Ji, and Tat-Seng Chua. Next-gpt: Any-to-any multimodal LLM. *CoRR*, abs/2309.05519, 2023.

[37] Qian Yang, Jin Xu, Wenrui Liu, Yunfei Chu, Ziyue Jiang, Xiaohuan Zhou, Yichong Leng, Yuanjun Lv, Zhou Zhao, Chang Zhou, and Jingren Zhou. Air-bench: Benchmarking large audio-language models via generative comprehension. In *ACL*, 2024.

[38] Dong Zhang, Shimin Li, Xin Zhang, Jun Zhan, Pengyu Wang, Yaqian Zhou, and Xipeng Qiu. Speechgpt: Empowering large language models with intrinsic cross-modal conversational abilities. *CoRR*, abs/2305.11000, 2023.

[39] Xiaohuan Zhou, Jiaming Wang, Zeyu Cui, Shiliang Zhang, Zhijie Yan, Jingren Zhou, and Chang Zhou. Mmspeech: Multi-modal multi-task encoder-decoder pre-training for speech recognition. abs/2212.00500, 2022.

[^1]: <https://console.cloud.google.com/vertex-ai/generative/multimodal/create>
