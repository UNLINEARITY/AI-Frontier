---
id: meta:perception-encoder-audiovisual-technical-report
title: Pushing the Frontier of Audiovisual Perception with Large-Scale Multimodal Correspondence Learning
source_url: https://arxiv.org/abs/2512.19687
source_sha256: e3f717d0c8c1111cb6c8b07e24390efdf936913d19d0cae3e1967b98402842fd
ocr_sha256: 1447809b744f476b8de56e2594bebe3cb1401a3ab2b5851ab0eabbe7e5957ba4
---

# Pushing the Frontier of Audiovisual Perception with Large-Scale Multimodal Correspondence Learning

Apoorv Vyas $^{*}$, Heng-Jui Chang $^{*}$, Cheng-Fu Yang $^{*}$, Po-Yao Huang $^{*}$, Luya Gao $^{*}$, Julius Richter $^{*}$, Sanyuan Chen $^{\dagger}$, Matt Le $^{\dagger}$, Piotr Dollár $^{\ddagger}$, Christoph Feichtenhofer $^{\ddagger}$, Ann Lee $^{\ddagger}$, Wei-Ning Hsu $^{\ddagger}$

Meta Superintelligence Labs

\*Core contributors (random order from second author onward), †Contributors (random order), ‡Project leads (random order)

We introduce Perception Encoder Audiovisual, $PE_{AV}$, a new family of encoders for audio and video understanding trained with scaled contrastive learning. Built on PE [8], $PE_{AV}$ makes several key contributions to extend representations to audio, and natively support joint embeddings across audio–video, audio–text, and video–text modalities. $PE_{AV}$ 's unified cross-modal embeddings enable novel tasks such as speech retrieval, and set a new state of the art across standard audio and video benchmarks. We unlock this by building a strong audiovisual data engine that synthesizes high-quality captions for $\mathcal{O}(100\mathrm{M})$ audio–video pairs, enabling large-scale supervision consistent across modalities. Our audio data includes speech, music, and general sound effects—avoiding single-domain limitations common in prior work. We exploit ten pairwise contrastive objectives, showing that scaling cross-modality and caption-type pairs strengthens alignment and improves zero-shot performance. We further develop $PE_{A-Frame}$ by fine-tuning $PE_{AV}$ with frame-level contrastive objectives, enabling fine-grained audio-frame-to-text alignment for tasks such as sound event detection.

## Code:

Code:
https://github.com/facebookresearch/perception\_models
https://huggingface.co/collections/facebook/perception-encoder-audio-visual

Meta

## 1 Introduction

Vision, audio, and language are fundamental modalities in human perception. Audio often provides complementary or disambiguating cues for visually subtle or ambiguous actions (e.g., distinguishing “speaking” vs. “whispering”). Audio can also carry distinct visual concepts, such as an ambulance siren warning us of an emergency vehicle before it comes into sight while driving. Perceptual and neuroscience studies further suggest that audio and visual signals are tightly coupled in the brain—as e.g. illustrated by the McGurk effect $[59]$, where listening to an audio clip (e.g., sounding “ba-ba”) while watching fabricated lip movements (indicating “va-va”) changes the perceived sound (from “ba-ba” to “va-va”).

Multimodal correspondences can therefore be used to learn semantic representations that align text, audio, and vision. Consider, e.g., that an ambulance vehicle representation could be learned from any combination of video of an ambulance, its distinctive sound, or a text description. Such representations can, in turn, be directly used for downstream applications such as classification and retrieval.

Contrastive models demonstrate strong performance in aligning individual modalities (e.g., images or audio) to text $[73, 96, 100, 104]$. Recent works like ImageBind $[33]$, LanguageBind $[111]$, and InternVideo2 $[94]$ connect more modalities via an “anchor” modality. However, imbalanced scale and diversity across modality pairs continue to limit performance. While there has been large progress in vision-language learning with CLIP $[73]$ and its follow-up works, the audio-video domain remains underrepresented and lags behind in performance.

In this work, we build Perception Encoder Audiovisual (PE $_{AV}$ ), a family of audio-visual-text aligned encoders trained with a simple contrastive objective across modalities. Our approach is centered on the scale and quality of synthetic data, data types, loss pairs, and model size.

![](images/11d9df9a118ac5feeb82c0415d1e2635315d043f8f712d361be112d5322e9e3d.webp)  
Figure 1 Perception Encoder Audiovisual ( $PE_{AV}$ ) is a family of audio-video-text (AVT) encoders. By scaling coverage of contrastive learning, model size, and training with synthetically aligned video-audio-text pairs across diverse domains, $PE_{AV}$ achieves state-of-the-art performance on a wide range of zero-shot sound, music, speech, and video classification and retrieval tasks.

We build a robust audiovisual data engine that generates high-quality synthetic captions at scale. We start by using an LLM to combine information from multiple weak audio captioning models along with their confidence scores, and video captions to produce captions for audio, visual, and audio-visual information in unlabeled video clips. We train an initial version of $PE_{AV}$ on these synthetic labels. This $PE_{AV}$ is then used with an LLM decoder to generate refined audiovisual captions. Our two-stage data engine yields reliable captions for $\mathcal{O}(100\mathrm{M})$ audio–video pairs, dramatically expanding beyond existing data while producing a corpus well balanced across modalities.

In the modeling part, we scale the contrastive objective to encompass up to ten cross-modal pairs among video, audio, and diverse text captions. Expanding the coverage of modality pairs consistently enhances alignment and enables joint embeddings for audio-text, video-text, and audio-video. For the model architecture, we employ separate audio and vision towers, followed by a joint audio-visual encoder. We use PE [8] as a video frame encoder, followed by a stack of temporal transformer blocks to capture temporal dynamics, as an efficient vision architecture for encoding videos.

We train $PE_{AV}$ 's audio encoder at three scales (0.1-1.1 billion parameters) and see consistent gains in zero-shot retrieval and classification of video, sound, music, and speech. As shown in Fig. 1, $PE_{AV}L$ sets a new state-of-the-art (SoTA) performance on multiple audio–video benchmarks compared to recent audio-text [27, 32, 67, 96], and audio-video-text models [33, 111]. Notably, on AudioCaps, text-to-audio improves from 35.4 R@1 to 45.8 R@1; and on VGGSound, classification accuracy improves from 36.0 to 47.1. $PE_{AV}$ is the only model to enable speech retrieval (85.6 while others are near 0). On video benchmarks, $PE_{AV}L$ improves ActivityNet text-to-video retrieval from 60.4 R@1 to 66.5 R@1, and video classification on Kinetics-400 from 76.9 to 78.9 accuracy, surpassing models 2–4× larger [8, 94].

![](images/4d2199138f340cdff2b4c5a009725297e95bc54e3130b5163ec37cd4729b521c.webp)  
Figure 2 Perception Encoder-AudioVisual ( $PE_{AV}$ ) is composed of an audio encoder, a frame encoder, video encoder, audio-video fusion encoder and a text encoder. For audio we use DAC-VAE to encode raw audio waveforms. For video we directly encode raw RGB frames. We use eight contrastive loss to associate embeddings of eight types of multimodal pairs. We use two extra pairs during fine-tuning stage adding to a total of ten loss pairs.

In summary, $\mathrm{PE}_{\mathrm{AV}}$ 's main contributions are:

\- A strong multimodal data engine. Our audiovisual data engine produces high-quality, diverse synthetic captions at scale that outperform real captions in synthetic vs. real comparisons. Their complementary nature further boosts accuracy when combined.

\- A broad learning paradigm. Ten training objectives improve alignment across modalities and data types.

\- Unprecedented domain coverage. Our audio encoder supports speech, music, and general sound-effects, unlike prior audio models that specialize in a single domain.

\- Unified cross-modal embeddings: Beyond separate audio, video, and text embeddings, $PE_{AV}$ learns to jointly encode audio–video, audio–text, and video–text at scale, achieving SoTA zero-shot performance on video classification and retrieval, sound and music tasks, and speech benchmarks. We release our models and code to support reproducibility and future research and applications.

Finally, we introduce Perception Encoder Audio-Frame (PE $_{A-Frame}$ ), which fine-tunes PE $_{AV}$ using a frame-level contrastive loss. Moving beyond utterance-level, PE $_{AV}$ enables fine-grained frame-level audio-to-text alignments. PE $_{A-Frame}$ performs strongly across open- and closed-vocabulary sound event detection (SED), achieving top results in identifying target-sound events across benchmarks. It yields the best performance on all open-vocabulary tests and real-world benchmark such as the closed-set DESED [89].

## 2 Perception Encoder for Audio and Video

As shown in Fig. 2, $PE_{AV}$ consists of a text encoder, a video-frame encoder, a video encoder, an audio feature extractor, an audio encoder, and an audio-video fusion encoder. $PE_{AV}$ is trained using contrastive objectives on videos with synthetic captions $\mathcal{O}(100M)$ and a few real datasets $\mathcal{O}(5M)$. The synthetic audio, visual, and audio-visual captions are powered by an audiovisual data engine described next.

### 2.1 $PE_{AV}$ Data Engine

For learning audio-video-text representations, conventional single-anchor models struggle when the anchoring modality is absent. For example, text-anchored LanguageBind underperforms in audio-video tasks, while image-anchored ImageBind[33] performs poorly in audio-text tasks (see Tab. 3). These limitations stem from asymmetry due to mismatched cross-modal data scales and the inherent brittleness of binding all modalities to a single hub.

To address this, we develop an audiovisual data engine that generates missing audio, video, and audio-visual captions at scale and strengthens alignments between all modality pairs. Current visual captioners can accurately describe details and enable efficient data scaling while audio captioners remain weak. Therefore, we leverage multiple weak audio captions along with video captions, and apply LLM-rewriting to improve coverage and quality of captions.

This richer supervision enables scaling the contrastive objective to cover more cross-modal pairs; empirically, increasing the number of pairs consistently improves cross-modal alignment (Tab. 10). Practically, we designed a two-stage data engine described below.

Stage-1: Synthetic Captioning Pipeline. As shown in Fig. 3 stage-1 synthetic captioning pipeline uses Llama 3.18B [58] to combine outputs from two weak audio captioning models, EnCLAP [47] and CoNeTTE [49], along with the corresponding confidence scores from Joint-CLAP[91] and video captions. We use the pipeline to generate captions for $O(100\mathrm{M})$ videos chunked at 30-second intervals.

![](images/6bf1a19e27700356e0be475180b5297018d483fe6649a88b60dc313627644493.webp)  
Figure 3 Data Engine: Stage-1 Synthetic Captions: In the first stage we use a synthetic captioning pipeline that uses Llama 3.1 8B to combine information from weak audio captioning models together with confidence using the Joint-CLAP [91] and video captioner to generate audio, visual, and audio-visual captions.

Fig. 4 shows the captions for EnCLAP, CoNeTTE, and our internal video captioning model. We find that (1) EnCLAP and CoNeTTE tend to make different errors, which are reflected in the confidence scores of a CLAP-based model, and (2) video captions can provide useful text context, e.g. TV-show, to help disambiguate audio events and improve caption quality. With these observations, we prompt an LLM to combine information from audio and video captions along with discretized confidence scores (low/medium/high) to rewrite audio, visual, and audio–visual caption. Summarizing the visual captions also reduces some LLM decoding errors present in raw video captions. In a small-scale blind subjective evaluation on $\sim$ 50 utterances, LLM audio captions are strictly better than EnCLAP on 65.2% of utterances, similar on 28.3%, and worse only on 6.5%.

Stage-2: Improved Audio and Visual Captions. Fig. 5 shows the second stage pipeline to fuse and improve the audio and visual captions from the first stage. To improve video captions, we utilize the video data engine-a PLM-based model [22] used in PE [8] that focused on fine-grained spatial-temporal visual events. This model processes video metadata along with 32 sampled frames to produce fine-grained video captions. Next, we employ Llama 3.1 (8B) [58] to summarize both the stage-1 output and the fine-grained PLM captions, resulting in the final improved video captions. Similarly, for audio captions, we follow the PLM recipe [22] to train an early version of PLM-AV, a multimodal LLM with a $\mathrm{PE}_{\mathrm{AV}}$ trained on stage-1 synthetic captions as the audio-visual encoder and Llama [58] as the text decoder. We focus on improving audio understanding with additional visual context.

Furthermore, we include speech-related attributes—transcript, language ID (LID), and accent—to enhance $PE_{AV}$ 's capability in speech processing. We use Whisper Large-v3 and Medium ASR models [74] and keep only English transcripts where the two agree (low word error rate). Similarly, we create LID labels with MMS LID models with 126 and 256 languages [72], and keep the labels where the two models share the top-1 prediction. For accent, we train an English accent classifier on Common Voice 13 [2] and apply it to clips with English LID. During training, we randomly inject transcript, LID, and accent into the audio caption, and assign transcripts to a subset of data, always replacing the original caption; this improves transcript retrieval without degrading other tasks. Fig. 6 presents examples of the raw and two-stage processed captions.

EnCLAP: a train is chugging along and a steam whistle goes off (score: 0.50)

CoNeTTE: a whip is being struck in the distance while birds are chirping in the background (score: 0.43)  
EnCLAP: a man speaks followed by some crinkling and crumpling (score: 0.48)
CoNeTTE: a man is speaking and chewing on something (score: 0.57)
Video: The video shows a close-up shot of a man eating a small, round cane  
![](images/6155a3b6f1bd5fa1a47655045ae6a71e81fa5c2492a6d6c3b86768b2a51da7b4.webp)  
The video shows a close-up shot of a man eating a small, round candy. In the background, he sits at a white table. The man has fair skin, brown hair and a red shirt. He sits at the table with his hands resting on the edge. He holds an orange candy in his hand to the right. The candy has a blue wrapper with white writing on it. The man puts the candy in his mouth. He chews the candy and swallows it. He then picks up a brown candy from the table. He puts the brown candy in his mouth. He chews the candy and swallows it. He then picks up another orange candy from the table. He puts the orange candy in his mouth. He chews the candy and swallows it. He then picks up another brown candy from the table. He puts the brown candy in his mouth. He chews the candy and swallows it. He then picks up another orange candy from the table. He puts the orange candy in his mouth. He chews the candy and swallows it. The video ends with the man chewing the candy.

![](images/2e1a03bcd03cb40bc49e40d8b43707f050c8a1c9c85074ed34e1f27aec7c1dea.webp)

The video shows a train traveling on a track. The train has a large, black engine with a black caboose behind it. The caboose has white lettering on the side that reads "COTTON BELT" and "9605." The train is traveling on a track that runs along the bottom of the frame. The background shows a sandy area with several pieces of farm equipment. The video begins with the train traveling toward the left side of the frame. As the video progresses, the train continues to travel along the track. The video ends with the train moving toward the left side of the frame.  
![](images/275f7ce04e0874d2dcf8dcd8d97257cbb83a325f75508807a20e2fccea2ab331.webp)  
EnCLAP: a toy helicopter is flying around and making a lot of noise (score: -0.02)

Video: The video shows a young man playing with a whip in a grassy field. In the background, there is a gravel path and a line of trees with a house behind them. The man has fair skin and short brown hair. He is wearing a gray t-shirt and red shorts. The whip is long and thin. At the beginning, the man faces the right side of the video while holding the whip in his hand on the left side of the video. He swings the whip over his head and releases it. It whips around the man's body, then moves back toward the camera. The man moves toward the camera as the whip approaches. He catches the whip with his hand on the right side of the video and swings it over his head. The whip whips around the man's body, then moves back toward the camera. The man catches the whip with his hand on the left side of the video. The video is shot by a handheld camera.

Figure 4 EnCLAP and CoNeTTE captions often provide complementary information and the confidence scores reflect the accuracy reasonably, making them favorable to combine with an LLM. Video captions provide strong context. Together this provides strong audio and visual cues for LLM rewriting.

### 2.2 $PE_{AV}$ Model and Training

Architecture. $PE_{AV}$ builds on pre-trained feature extractors—Perception Encoder [8] for video frames, DACVAE [71] for audio, and ModernBERT [95] for text—to obtain video, audio, and text tokens, which are then encoded for contrastive learning. For video encoding, we use PE-L as the frame encoder to extract embeddings at 30 frames-per-second (FPS). For audio encoding, we extract audio tokens using DAC-VAE at 25 Hz. For text encoding, we leverage ModernBERT with a context length of 512 and use the $22^{nd}$ layer, which we found to adapt better to audio and speech tasks than the original PE-L text encoder.

![](images/3512bb7e288d75d6d0a3c916cc21d3eb37d3a3b8cd01a0eb40f6e43c89175e52.webp)  
(a) Improved Video Captions  
(b) Improved Audio Captions  
Figure 5 Data Engine: Stage-2 Improved Captions: We improve both the audio and visual captions in the second stage. For the visual captions, we use PLM [22] to generate the video captions and an LLM to summarize the first stage and PLM captions. For audio captions, we follow the PLM recipe [22] to train a PLM-AV model to generate three different audio caption variants focused on audio events, caption, and acoustic environment.

More formally, let $x^{a}$, $x^{v}$, $x^{t}$ denote raw audio, video, and text inputs, respectively. We first extract the sequential features as follows:

$$
\begin{array}{r l} & {\mathbf {x} ^ {a} = \mathrm{DAC-VAE} (x ^ {a}) \in \mathbb {R} ^ {L _ {a} \times C _ {a}}} \\ & {\mathbf {x} ^ {v} = \mathrm{PE-L} (x ^ {v}) \in \mathbb {R} ^ {L _ {v} \times C _ {v}}} \\ & {\mathbf {x} ^ {t} = \mathrm{ModernBERT} (x ^ {t}) \in \mathbb {R} ^ {L _ {t} \times C _ {t}}} \end{array}
$$

where $C_{a}=128$, $C_{v}=1024$, and $C_{t}=1024$ are the feature dimensions of DAC-VAE, PE-L, and ModernBERT, respectively, and $L_{a}$, $L_{v}$, and $L_{t}$ are the corresponding sequence lengths. For a 30-second clip with 25 Hz audio features and 30 FPS video frames, we have $L_{a}=750$ and $L_{v}=900$.

For text, we use the [CLS] token from ModernBERT. For audio encoding, we first concatenate a learnable [CLS] token to the projected DAC-VAE tokens. We input this sequence into a N-layer audio Transformer $T_{a}(.)$ with rotary positional embeddings (RoPE) [83]. The hidden dimension of the audio Transformer is set to 64N. To further capture temporal context in videos, we concatenate a [CLS] token to the projected frame embeddings, and use a shallow Transformer $T_{v}(.)$ as the video encoder. The video Transformer shares the same configurations as the audio Transformer except for depth. For brevity, we do not formalize the increasing sequence length of one by the [CLS] tokens. The encoded audio and video are denoted as:

$$
\begin{array}{r} \mathbf {e} ^ {a} = \mathrm{T} _ {a} (\mathrm{Proj} (\mathbf {x} ^ {a})) \in \mathbb {R} ^ {L _ {a} \times C _ {e}} \\ \mathbf {e} ^ {v} = \mathrm{T} _ {v} (\mathrm{Proj} (\mathbf {x} ^ {v})) \in \mathbb {R} ^ {L _ {v} \times C _ {e}} \end{array}
$$

where $C_e$ is the dimension of the transformer outputs.

Subsequently, we temporally align the video to the audio tokens using nearest-neighbor interpolation:

$$
\begin{array}{l} \tilde {\mathbf {e}} ^ {v} = \text {NearestNeighbor} (\mathbf {e} ^ {a}, \mathbf {e} ^ {v}) \in \mathbb {R} ^ {L _ {a} \times C _ {e}} \\ \tilde {\mathbf {e}} ^ {a v} = \text {Proj} (\text {ChannelConcat} (\mathbf {e} ^ {a}, \tilde {\mathbf {e}} ^ {v})) \in \mathbb {R} ^ {L _ {a} \times C _ {e}} \end{array}
$$

where $\text{ChannelConcat}(\cdot,\cdot)$ concatenates along the channel dimension, and $\text{Proj}(\cdot)$ produces a audiovisual representation.

We then prepend a learnable [CLS] token and process the sequence with a shallow Transformer $T_{av}(.)$ that models joint audiovisual context and produces the fused audiovisual feature for contrastive learning:

$$
\mathbf {e} ^ {a v} = \mathrm{T} _ {a v} (\tilde {\mathbf {e}} ^ {a v}) \in \mathbb {R} ^ {L _ {a} \times C _ {e}}
$$

To compute the contrastive loss, we extract the [CLS] outputs from each encoder—text, audio, video, and audio-video. For captions, we use three separate text projection heads for audio, video, and audio-visual captions, yielding $h^{t_{a}}$, $h^{t_{v}}$, $h^{t_{av}}$, while the audio, video, and audio–video encoders are projected to $h^{a}$, $h^{v}$, $h^{av}$ in the same shared embedding space. Here, all h vectors are in $R^{C_{h}}$ where $C_{h}$ is the dimension of the shared embedding space set to 1024 for all model variants.

![](images/6977a485917f3e5085a76e049b26cd34ca35ccd2030b4ddc489453e9b1d9747a.webp)  
Figure 6 Examples of Audio, Video, and Audio-Visual captions generated using the data engine.

In addition, to enable text-conditioned cross-modal retrieval $(V+T\rightarrow A, A+T\rightarrow V)$ —where the text supplies cues or intent that may be missing in the raw query—we compose the query modality with text to form jointly encoded features. Specifically, given class embeddings $c^{a}$, $c^{v}$, and $c^{t}$ for audio, video, and text, we perform channel concatenation with text and project to the shared space to obtain

$$
\begin{array}{r l} & {\mathbf {h} ^ {v t} = \mathrm{Proj} \big (\mathrm{ChannelConcat} (\mathbf {c} ^ {v}, \mathbf {c} ^ {t}) \big) \in \mathbb {R} ^ {C _ {h}},} \\ & {\mathbf {h} ^ {a t} = \mathrm{Proj} \big (\mathrm{ChannelConcat} (\mathbf {c} ^ {a}, \mathbf {c} ^ {t}) \big) \in \mathbb {R} ^ {C _ {h}}.} \end{array}
$$

We include these joint features in stage-2 fine-tuning (Tab. 1) and contrast them with $h^{a}$ and $h^{v}$. This enables text-conditioned retrieval such as $V+T\rightarrow A$ (e.g., retrieving the correct music for a video using text describing the mood) and $A+T\rightarrow V$.

Training Objectives. For any modality pair, we pre-train using a sigmoid contrastive objective, similar to [108], to align the corresponding embeddings. Formally, let $\mathbf{h}_b^a$ and $\mathbf{h}_b^v$ denote the embeddings for the $b$ -th sample for the modalities $a$ and $v$, respectively, and let $B$ denote the batch size. We then calculate the following sigmoid contrastive loss for the alignment of the modalities:

$$
\mathcal {L} \big (\mathbf {h} ^ {a}, \mathbf {h} ^ {v} \big) = - \frac {1}{B} \sum_ {b = 1} ^ {B} \sum_ {b ^ {\prime} = 1} ^ {B} \log \sigma \Big (z _ {b b ^ {\prime}} \big (- \alpha_ {a v}   \mathbf {h} _ {b} ^ {a} \cdot \mathbf {h} _ {b ^ {\prime}} ^ {v} + \beta_ {a v} \big) \Big),\tag{1}
$$

where $\alpha_{av}$ and $\beta_{av}$ denote the temperature and the bias for the pair of modalities a and v. $z_{bb'}$ is the indicator function; $z_{bb'} = 1$ when $b = b'$ and $z_{bb'} = -1$ elsewhere.

We compute the contrastive loss across the following pairs: (1) Audio to audio caption; (2) Audio to video; (3) Audio to audio-video caption; (4) Audio-video to audio caption; (5) Audio-video to audio-video caption; (6) Video to audio caption; (7) Video to video caption; (8) Video to audio-video caption. As to be shown in Tab. 10, we observe that maximum performance is achieved when considering all the pairs of modality and caption types.

In the fine-tuning stage, we additionally include two joint embeddings: (9) Audio with video-caption to video; and (10) Video with audio-caption to audio, leading to ten pairs in total. These additional pairs provide finer control over using only text, video, or audio for retrieval and enable applications such as retrieving the correct music for a video using text describing the mood.

Training Data. We employ a 2-stage training recipe. In the stage-1 pre-training, we focus on scaling the training data with a diverse collection of audio and video samples at scale. We exploit an audiovisual data engine developed in §2.1 to generate different types of refined synthetic captions (audio, video, and audiovisual) for audio and video data without annotations. In addition, we incorporate real captions from public datasets for training. In total, we use 92M unique audio and video samples for stage-1.

<table><tr><td rowspan="2">Caption Type</td><td colspan="2">Pre-training</td><td colspan="2">Fine-tuning</td></tr><tr><td>Synthetic</td><td>Real</td><td>Synthetic</td><td>Real</td></tr><tr><td>a) Audio caption (speech)</td><td>2.0M</td><td>1.5M</td><td>2.0M</td><td>5.5M</td></tr><tr><td>b) Audio caption (sound-effects)</td><td>88.3M</td><td>2.3M</td><td>13.9M</td><td>3.0M</td></tr><tr><td>c) Audio caption (music)</td><td>1.5M</td><td>1.5M</td><td>1.5M</td><td>4.3M</td></tr><tr><td>d) Video caption</td><td>2.9M</td><td>-</td><td>1.5M</td><td>8.8M</td></tr><tr><td>e) Audio-Visual caption</td><td>87.8M</td><td>-</td><td>13.1M</td><td>1.5M</td></tr></table>

Table 1 Pre-training and fine-tuning data statistics. In total, $PE_{AV}$ uses 92M unique audios/videos for stage-1 pre-training and additional 32M unique audios/videos for stage-2 fine-tuning.

In the stage-2 fine-tuning, we utilize a smaller training set well-balanced across domains and modalities. We adjust the data distribution with an emphasis on 1) speech data

and the corresponding transcripts, and 2) video data. For the speech data, we include annotated English speech corpora to improve $\mathrm{PE}_{\mathrm{AV}}$ 's capability in speech transcript retrieval. We observe that a short fine-tuning schedule is sufficient to achieve effective speech-to-transcript association. For the video data, inspired by [8, 68, 73, 100], we include a subset of video-text data by curating videos that contain important visual concepts from the stage-1 videos as well as from [8, 22]. We up-sample these videos for fine-tuning. Overall, we use 32M unique audio/video samples for fine-tuning. Tab. 1 summarizes the composition of the training data. In addition, we fine-tune $\mathrm{PE}_{\mathrm{AV}}$ with contrastive objective at audio-frame-level to enable fine-grained sound-to-text alignment, dubbed as $\mathrm{PE}_{\mathrm{A - Frame}}$, for speech event detection (SED) described next.

## 3 $PE_{A-Frame}$: Audio-Frame Level Language Alignment

Typical language–audio models produce a single utterance-level embedding (a global token) for each modality. Then, they apply a contrastive loss to the global class tokens, which achieves coarse-grained cross-modal alignment but overlooks fine-grained interactions. As a result, the correspondence between audio at the frame-level and language remains underexplored, leading to low performance on tasks requiring detailed temporal alignment. To address this limitation, we propose Perception Encoder Audio-Frame (PE $_{A-Frame}$ ), a model fine-tuned from PE $_{AV}$ with a frame-level audio to language contrastive loss.

Training. We train $PE_{A-Frame}$ to predict the specific frames within an audio signal $x^{a}$ that contain the sound described by the free-form text description $x^{t}$. Building on the pre-trained $PE_{AV}$ model, we fine-tune frame-level audio and instance-level text encoders by adopting a frame-level variant of the sigmoid contrastive loss [108]. For each frame l, we compute the logit between the frame-level audio embedding $e_{l}^{a}$ and the global text embedding $h^{t_{a}}$ as $\tilde{h}_{l} = e_{l}^{a} \cdot h^{t_{a}}$.

Input Data and Ground-Truth Label. Each element in a batch of size B consists of an audio sample $x_{b}^{a}$ and a single sound event described by its associated text description $x_{b}^{t}$. Although an audio clip may contain multiple sound events, we sample only one text description per element in each batch to simplify implementation. Nevertheless, we provide all annotated sound events and their corresponding frame-level activity masks for every audio sample. Accordingly, each batch element contains

\- an audio clip $x_{b}^{a}$,

\- a sampled text query $x_{b}^{t}$ describing one sound event in $x_{b}^{a}$, and

\- an event-activity mask $m_b$ encoding all annotated events for $x_b^a$.

For the b-th audio with $K_{b}$ annotated events $\{x_{b,1}^{t},\ldots,x_{b,K_{b}}^{t}\}$, we define $m_{b}\in\{0,1\}^{L_{a}\times K_{b}}$, where $m_{b,l,k}=1$ indicates that event $x_{b,k}^{t}$ is active at frame l. Even though only one text query per audio is used for contrastive learning, we leverage all annotated events and their ontology-aware $^{1}$ semantic expansions to construct frame-level supervision.

$^{1}$ By “ontology” we mean a hierarchical taxonomy of sound event labels, such as the AudioSet ontology.

Let $\text{Ont}(x^t)$ be the set of ontology-linked variants of event $x^t$ (e.g., “speech” includes “female speech”, and “dog” includes “barking”). Then, for each audio frame $l$ in $x_b^a$ and each text query $x_{b'}^t$ in the batch, we assign:

$$
z _ {b, l, b ^ {\prime}} = \left\{ \begin{array}{l l} + 1, & \exists   k \in \{1, \ldots , K _ {b} \}: x _ {b ^ {\prime}} ^ {t} \in \mathrm{Ont} (x _ {b, k} ^ {t}) \text {and} m _ {b, l, k} = 1, \\ - 1, & \text {otherwise.} \end{array} \right.\tag{2}
$$

Thus, semantically equivalent sound expressions activate the same frames in supervision, improving robustness to linguistic variation and reinforcing hierarchical concept generalization.

Frame-Level Objective. For this task, the model must learn not only which sound events are present in an audio clip but also when they occur over time. To capture both aspects, we employ two complementary objectives: a local-activity loss (computed per batch item) that emphasizes fine-grained temporal localization, identifying when events occur within each audio sample, and a global-activity loss (computed across the batch) that introduces contrastive context between samples to determine which events are active. The local-activity loss helps the model detect event boundaries, while the global-activity loss promotes global event understanding and cross-sample alignment.

The resulting local-activity loss (per-batch-item) yields logits of shape $(B,L)$, while the global-activity loss (across-batch) yields $(B,L,B)$:

$$
\tilde {h} _ {b, l (, b ^ {\prime})} = \left\{ \begin{array}{l} \mathbf {e} _ {l} ^ {a} (x _ {b}) \cdot \mathbf {h} ^ {t _ {a}} (x _ {b} ^ {t}) \quad (\text {local - activity}) \\ \mathbf {e} _ {l} ^ {a} (x _ {b}) \cdot \mathbf {h} ^ {t _ {a}} (x _ {b ^ {\prime}} ^ {t})   \forall , b ^ {\prime} \in 1, \ldots , B \quad (\text {global - activity}), \end{array} \right.\tag{3}
$$

A learnable logit scale $\alpha$ and bias $\beta$ are applied to obtain the final scaled logits $h = \alpha\tilde{h} + \beta$. The frame-level SigLIP loss is computed over these logits. For the local-activity case, the loss is defined as

$$
\mathcal {L} = - \frac {1}{B L} \sum_ {b, l} \log \sigma \left(z _ {b, l} \left(\alpha \tilde {h} _ {b, l} + \beta\right)\right),\tag{4}
$$

where $z_{b,l} \in \pm1$ is the binary label indicating whether frame l of audio $x_{b}^{a}$ corresponds to the paired text $x_{b}^{t}$. This formulation naturally generalizes to the global-activity case by computing the loss over $\tilde{h}_{b,l,b'}$ and averaging across all text queries $x_{b'}^{t}$ in the batch. During training, we probabilistically sample between the two objectives at each iteration, with the probability $p_{local}$ for the local-activity loss. This stochastic choice allows the model to balance precise event-boundary detection and global event activity modeling.

Training Data. For training $PE_{A-Frame}$, we use a combination of real-world audio mixtures annotated by humans and synthetic mixtures automatically generated from diverse isolated audio sources. To enhance robustness to reverberation and spatial variability, the audio mixtures are convolved with room impulse responses collected from a variety of acoustic environments. This process allows the model to better generalize across different recording conditions and scene types.

<table><tr><td rowspan="2">Type</td><td colspan="2">Duration [hours]</td><td colspan="2">Sound Events</td></tr><tr><td>Real</td><td>Synthetic</td><td>Real</td><td>Synthetic</td></tr><tr><td>Speech</td><td>0.4 k</td><td>0.3 k</td><td>70.3 k</td><td>108.7 k</td></tr><tr><td>Music</td><td>0.2 k</td><td>0.2 k</td><td>0.4 M</td><td>0.4 M</td></tr><tr><td>General</td><td>0.6 k</td><td>12.3 k</td><td>0.8 M</td><td>4.1 M</td></tr><tr><td>Total</td><td>1.2 k</td><td>12.8 k</td><td>1.3 M</td><td>4.6 M</td></tr></table>

Table 2 PE $_{A-Frame}$ Training Data. Durations and sound event counts for real and synthetic recordings across three sound-type categories.

Table 2 provides a summary of the training data, reporting the total durations and number of sound events for both real and synthetic recordings. The Speech and Music subsets correspond to data explicitly annotated with these categories, whereas the General subset comprises a broader range of sounds, which may also include speech or music instances not specifically labeled as such. We use dataset-specific sampling ratios to ensure a balanced mixture of sound events, avoid over-representation, and maintain comprehensive coverage.

## 4 PE $_{AV}$ Experiments

### 4.1 Experimental Setups

Datasets. We evaluate $PE_{AV}$ under the zero-shot setting across sound, music, speech, and video benchmarks. For sound and music, we use VGGSound [14], GTzan [90], US8K [75], Nsynth [28], ESC50 [70] and CREMA-D [10] classification. AudioCaps [46], Clotho-V2 [25], and VALOR [17] are used for sound-text retrieval. Additionally, we use an internal video dataset for video-to-music retrieval. Unlike public datasets such as VGG-Sound and AudioCaps, where video durations are around 10 seconds, the internal dataset exhibits durations ranging from 5 to 30 seconds. We observe that models trained with a fixed number of frames tend to underperform on audio-to-video retrieval when input durations vary widely. For speech tasks, we use Dynamic-SUPERB [107] to evaluate speech classification on accent, language identification (LID), speech emotion (EMO), and vocal sound detection. VCTK [103] is used for speech-to-transcript retrieval. For video tasks, we have Kinetics-400 [45], Kinetics-700 [11], and HMDB [48] for classification, and MSR-VTT [101], MSVD [13], ActivityNet [9] and DiDemo [1] for video-text retrieval.

Evaluation Protocols. We integrate public baselines and evaluate them using the same evaluation pipeline for a fair comparison,. Following [8, 20], we apply Dual Softmax Loss [21] to re-weight retrieval results. For pre-training, we employ the zero-shot protocol to deduplicate and exclude samples from downstream datasets. For fine-tuning, we consider two protocols: one using only out-of-domain (OOD) data, and another that additionally includes training splits from downstream datasets to match prior setups (e.g., CLAP [96]) for fair comparison on audio benchmarks.

### 4.2 Main Results

Zero-Shot Sound, Music, and Speech Results. Tab. 3 reports zero-shot classification and retrieval results on sound, music, and speech benchmarks. We compare $\mathrm{PE}_{\mathrm{AV}}$ with recent audio encoders including CLAP [96], CLAP-Fusion [47], MS-CLAP [27], M2D-CLAP [67], and AudioFlamingo2 [32], and audio-visual encoders including ImageBind [33] and LanguageBind[111]. As illustrated in the last two rows, the proposed two-stage training improves $\mathrm{PE}_{\mathrm{AV}}$ 's performance, yielding substantial gains in stage-2 fine-tuning when additional speech and video data are incorporated—especially for speech-to-transcript retrieval in VCTK (16.7→85.6 R@1). Notably, the small, base, and large versions of $\mathrm{PE}_{\mathrm{AV}}$ consistently and significantly outperform all baselines across all zero-shot sound, music, and speech benchmarks. Even under the out-of-domain (OOD) setup, $\mathrm{PE}_{\mathrm{AV}}$ outperforms other baselines (e.g. CLAP and AudioFlamingo2) trained with in-domain data. This represents a notable achievement: to the best of our knowledge, $\mathrm{PE}_{\mathrm{AV}}$ is the first audio-video-text encoder to achieve state-of-the-art results on all types of sound tasks, surpassing both audio-focused (e.g. CLAP [27, 67, 96, 104]) and audio-visual models [33, 111].

$\mathrm{PE}_{\mathrm{AV}}$ demonstrates strong zero-shot performance in both retrieval and classification tasks for sound. For instance, $\mathrm{PE}_{\mathrm{AV}}$ achieves a state-of-the-art text-to-audio retrieval score of 45.8 R@1 on AudioCaps and 35.1 R@1 on VALOR. Notably, in the zero-shot setup, where $\mathrm{PE}_{\mathrm{AV}}$ is trained using only out-of-domain (OOD) data, it still significantly outperforms baseline models such as CLAP—even those trained directly on in-domain downstream data like AudioCaps for downstream tasks. $\mathrm{PE}_{\mathrm{AV}}$ also demonstrates superior performance across different audio types: it achieves strong performance in video-to-music retrieval (our internal benchmarks) and speech-to-transcript retrieval in VCTK. For sound classification on NSynth, GTzan, and ESC50, $\mathrm{PE}_{\mathrm{AV}}$ also establishes new state-of-the-art performance. Furthermore, $\mathrm{PE}_{\mathrm{AV}}$ significantly outperforms existing audio-visual baselines in audiovisual retrieval tasks. For example, on AudioCaps video-to-audio retrieval, $\mathrm{PE}_{\mathrm{AV}}$ achieves 88.3 R@1 compared to 9.1 R@1 for LanguageBind [111] and 51.3 R@1 for ImageBind [33]. The similar trend is observed in VGGSound and our internal music benchmark.

<table><tr><td rowspan="2">Model</td><td rowspan="2" colspan="2">A-Enc Params.</td><td colspan="10">Zero-Shot Retrieval</td><td colspan="12">Zero-Shot Classification</td><td></td><td></td></tr><tr><td>Avg Retrieval</td><td>AudioCaps $T \rightarrow A$  [46]</td><td>AudioCaps $T \rightarrow V$  [46]</td><td>AudioCaps $V \rightarrow A$  [46]</td><td>Clotho $T \rightarrow A$  [25]</td><td>Valor $T \rightarrow A$  [17]</td><td>Valor $T \rightarrow A$  [17]</td><td>VCTK $A \rightarrow T$  [103]</td><td>VGGSound $V \rightarrow A$  [14]</td><td>Internal $V \rightarrow A$ </td><td>Avg Class.</td><td>VGGSound $A \rightarrow T$  [14]</td><td>VGGSound $V \rightarrow T$  [14]</td><td>UrbanSound $8K$  [75]</td><td>NSynth $I/K$  [28]</td><td>GTzan $I/O$  [90]</td><td>ESC $50$  [70]</td><td>CREMA-D $\delta$  [10]</td><td>Expresso $emo$  [66]</td><td>CV13 $accent$  [2]</td><td>D-SUPERB $lid$  [107]</td><td>D-SUPERB $mspr$  [107]</td><td>D-SUPERB $emo$  [107]</td><td>D-SUPERB $vocal$  [107]</td></tr><tr><td colspan="25">Baselines</td><td></td><td></td></tr><tr><td>AFlamingo2 [32]</td><td>0.3B</td><td>8</td><td>-</td><td>29.8</td><td>-</td><td>-</td><td>16.9</td><td>7.3</td><td>-</td><td>0.3</td><td>-</td><td>-</td><td>-</td><td>27.4</td><td>-</td><td>78.5</td><td>70.0</td><td>60.9</td><td>93.6</td><td>25.5</td><td>39.2</td><td>2.5</td><td>20.0</td><td>67.5</td><td></td><td></td></tr><tr><td>ImageBind [33]</td><td>.09B</td><td>3</td><td>13.9</td><td>6.6</td><td>7.6</td><td>51.3</td><td>3.9</td><td>5.4</td><td>36.1</td><td>0.4</td><td>10.8</td><td>2.8</td><td>40.8</td><td>28.2</td><td>40.4</td><td>53.3</td><td>31.5</td><td>70.6</td><td>67.4</td><td>24.7</td><td>34.5</td><td>15.1</td><td>39.0</td><td>66.5</td><td></td><td></td></tr><tr><td>CLAP-Fusion [96]</td><td>.03B</td><td>3</td><td>-</td><td>35.4</td><td>-</td><td>-</td><td>17.7</td><td>5.5</td><td>-</td><td>0.3</td><td>-</td><td>-</td><td>-</td><td>23.5</td><td>-</td><td>81.4</td><td>37.3</td><td>35.1</td><td>92.2</td><td>27.8</td><td>36.9</td><td>6.7</td><td>17.5</td><td>62.5</td><td></td><td></td></tr><tr><td>CLAP [96]</td><td>.03B</td><td>3</td><td>-</td><td>31.6</td><td>-</td><td>-</td><td>16.6</td><td>5.8</td><td>-</td><td>0.2</td><td>-</td><td>-</td><td>-</td><td>24.8</td><td>-</td><td>80.3</td><td>39.9</td><td>40.8</td><td>93.3</td><td>28.4</td><td>33.8</td><td>13.5</td><td>23.0</td><td>72.5</td><td></td><td></td></tr><tr><td>LangBind [111]</td><td>0.3B</td><td>10</td><td>12.1</td><td>19.7</td><td>10.6</td><td>9.1</td><td>13.3</td><td>6.5</td><td>46.8</td><td>0.2</td><td>1.6</td><td>1.4</td><td>44.1</td><td>26.0</td><td>45.4</td><td>71.9</td><td>37.6</td><td>66.5</td><td>88.3</td><td>26.6</td><td>23.1</td><td>13.5</td><td>20.5</td><td>89.0</td><td></td><td></td></tr><tr><td>M2D-CLAP [67]</td><td>.09B</td><td>2</td><td>-</td><td>27.4</td><td>-</td><td>-</td><td>10.5</td><td>6.3</td><td>-</td><td>0.1</td><td>-</td><td>-</td><td>-</td><td>29.2</td><td>-</td><td>73.4</td><td>34.5</td><td>68.1</td><td>77.8</td><td>15.8</td><td>41.7</td><td>9.2</td><td>16.5</td><td>57.5</td><td></td><td></td></tr><tr><td>MS-CLAP $^{23'}$ [27]</td><td>.08B</td><td>0.1</td><td>-</td><td>23.4</td><td>-</td><td>-</td><td>17.8</td><td>5.9</td><td>-</td><td>0.3</td><td>-</td><td>-</td><td>-</td><td>36.0</td><td>-</td><td>86.2</td><td>61.2</td><td>43.1</td><td>95.1</td><td>29.1</td><td>26.4</td><td>11.3</td><td>36.0</td><td>74.5</td><td></td><td></td></tr><tr><td colspan="25">16 Frames</td><td></td><td></td></tr><tr><td>PE $_{AV}$ S</td><td>.09B</td><td>124</td><td>45.2</td><td>41.2</td><td>18.6</td><td>75.4</td><td>24.0</td><td>29.8</td><td>70.1</td><td>96.1</td><td>34.1</td><td>17.9</td><td>60.9</td><td>43.0</td><td>46.5</td><td>81.3</td><td>69.9</td><td>73.6</td><td>95.1</td><td>36.7</td><td>63.5</td><td>17.2</td><td>62.0</td><td>69.5</td><td></td><td></td></tr><tr><td>PE $_{AV}$ B</td><td>.2B</td><td>124</td><td>47.0</td><td>43.1</td><td>19.8</td><td>80.6</td><td>23.4</td><td>31.9</td><td>70.0</td><td>94.8</td><td>39.0</td><td>20.4</td><td>61.7</td><td>45.2</td><td>47.3</td><td>82.5</td><td>68.2</td><td>73.9</td><td>95.6</td><td>35.5</td><td>54.4</td><td>24.0</td><td>64.0</td><td>75.5</td><td></td><td></td></tr><tr><td>PE $_{AV}$ L</td><td>1.1B</td><td>124</td><td>48.2</td><td>44.7</td><td>19.5</td><td>86.1</td><td>22.8</td><td>35.0</td><td>70.9</td><td>85.6</td><td>45.2</td><td>23.9</td><td>63.7</td><td>46.7</td><td>47.3</td><td>83.2</td><td>72.8</td><td>72.3</td><td>95.0</td><td>42.0</td><td>70.1</td><td>23.1</td><td>62.0</td><td>80.0</td><td></td><td></td></tr><tr><td colspan="25">30 FPS</td><td></td><td></td></tr><tr><td>PE $_{AV}$ L-OOD</td><td>1.1B</td><td>114</td><td>45.9</td><td>43.4</td><td>18.2</td><td>86.1</td><td>23.7</td><td>34.2</td><td>70.2</td><td>50.7</td><td>36.5</td><td>50.3</td><td>58.5</td><td>43.9</td><td>46.7</td><td>82.6</td><td>35.6</td><td>70.8</td><td>94.7</td><td>42.2</td><td>42.4</td><td>24.4</td><td>59.5</td><td>89.5</td><td></td><td></td></tr><tr><td>PE $_{AV}$ S</td><td>.09B</td><td>124</td><td>48.1</td><td>41.8</td><td>18.8</td><td>77.4</td><td>23.9</td><td>29.3</td><td>70.9</td><td>94.9</td><td>35.4</td><td>40.5</td><td>61.6</td><td>43.0</td><td>47.3</td><td>81.0</td><td>73.5</td><td>74.1</td><td>95.2</td><td>31.5</td><td>62.3</td><td>19.3</td><td>67.5</td><td>72.5</td><td></td><td></td></tr><tr><td>PE $_{AV}$ B</td><td>0.2B</td><td>124</td><td>50.2</td><td>42.7</td><td>19.6</td><td>83.7</td><td>23.8</td><td>30.8</td><td>71.2</td><td>94.9</td><td>40.7</td><td>44.6</td><td>62.1</td><td>44.5</td><td>47.8</td><td>83.3</td><td>73.1</td><td>70.1</td><td>95.1</td><td>36.9</td><td>53.9</td><td>24.0</td><td>66.5</td><td>82.0</td><td></td><td></td></tr><tr><td>PE $_{AV}$ L (PT)</td><td>1.1B</td><td>92</td><td>36.5</td><td>33.7</td><td>14.7</td><td>83.3</td><td>17.5</td><td>24.0</td><td>57.1</td><td>16.7</td><td>33.9</td><td>47.8</td><td>55.7</td><td>42.4</td><td>46.2</td><td>82.2</td><td>39.3</td><td>72.0</td><td>94.4</td><td>40.0</td><td>37.7</td><td>21.0</td><td>47.0</td><td>88.0</td><td></td><td></td></tr><tr><td>PE $_{AV}$ L</td><td>1.1B</td><td>124</td><td>51.6</td><td>45.8</td><td>20.8</td><td>88.3</td><td>23.0</td><td>35.1</td><td>70.9</td><td>85.6</td><td>48.3</td><td>46.5</td><td>63.7</td><td>47.1</td><td>48.0</td><td>83.6</td><td>76.8</td><td>72.2</td><td>96.0</td><td>43.3</td><td>69.4</td><td>25.6</td><td>64.5</td><td>72.0</td><td></td><td></td></tr></table>

Table 3 Zero-Shot Audio Results. A: Audio, V: Video, T: Audio/Video Caption, PT: pre-training only. OOD: fine-tuning with out-of-domain data only (clearn zero-shot setup). We report recall@1 for retrieval tasks and top1 accuracy for classification tasks. Note that for fair comparison, we integrate baselines into our evaluation pipeline and update their improved results under the same evaluation protocol.

These results highlight the limitations of single-anchor training when binding multiple modalities. For example in AudioCaps, text-anchored LanguageBind performs poorly on VGGSound V→A retrieval (1.6 vs 48.3 R@1 by PE $_{AV}$ ) when text input is absent. Also, image-anchored ImageBind underperforms on AudioCaps T→A retrieval (6.6 vs 45.8 R@1 by PE $_{AV}$ ) when video input is missing. By scaling the coverage of cross-modal pairs and caption types with an audiovisual data engine, PE $_{AV}$ closes the modality gap and generalize better.

Another new capability $PE_{AV}$ offers is transcript retrieval. As shown in column VCTK, all the baselines fail to perform this task, leading to a zero recall rate. With transcripts included in the pre-training stage, $PE_{AV}$ shows some capability in transcript retrieval. After fine-tuning, $PE_{AV}$ delivers significant gains (from 16.7 to 85.6 R@1), demonstrating the importance of including speech data in the fine-tuning stage. Furthermore, $PE_{AV}$ outperforms baseline models in most speech-related classification tasks. With pseudo-labeled LID and accent in the pre-training dataset, $PE_{AV}$ offers superior accuracy in language identification and accent classification even without fine-tuning.

Zero-Shot Video Results. We evaluate $PE_{AV}$ on zero-shot video classification and retrieval benchmarks by employing its video-level embedding $h^{v}$ of the video encoder as well as the text embedding $h^{t_{v}}$ of the text encoder. By default $PE_{AV}L$ is trained and evaluated under 30 fps. We also report performance of $PE_{AV}L$ trained and evaluated with a fixed number of 16 frames with improved computational efficiency. $PE_{AV}$ at 30 fps achieved better performance. Note that all video results adhere to the clean zero-shot (OOD) setup, with no samples from downstream datasets used.

As shown in Tab. 4, $\mathrm{PE}_{\mathrm{AV}}\mathrm{L}$ achieves an overall $+10.8\mathrm{R@1}$ improvement in retrieval and a $+5.0$ accuracy gain in classification over PE-L. $\mathrm{PE}_{\mathrm{AV}}\mathrm{L}$ even surpasses PE-G—a model with $4\times$ more parameters—by $+6.5\mathrm{R@1}$ in retrieval and $+1.6$ accuracy in classification. This trend also holds consistently under the 16-frame sampling setting with a lower computation cost. We attribute $\mathrm{PE}_{\mathrm{AV}}$ ’s superior performance to its lightweight temporal Transformers which effectively capture temporal context across longer video frames, and its broader coverage of audio-video data, particularly the inclusion of longer and semantically rich videos. These improvements significantly boost text-video retrieval in ActivityNet ( $+20.1\mathrm{T}\rightarrow \mathrm{V}, +25.6\mathrm{V}\rightarrow \mathrm{T}\mathrm{R@1}$ ) over PE-L.

Compared to other baselines, $PE_{AV}L$ also yields a notable +5.7 accuracy improvement in zero-shot classification compared to prior SOTA model (InternVideo2 [94]) and recent vision encoders such as SigLIP2 [87]. Notably, $PE_{AV}$ achieve these with significantly much fewer parameters compared to baselines such as InternVideo2 [94], VideoPrism [110] and PE-G [8]. $PE_{AV}$ successfully set new state-of-the-art performance in zero-shot classification and retrieval for video, sound, music and speech benchmarks.

<table><tr><td rowspan="2">Model</td><td rowspan="2">V-Enc Params.</td><td rowspan="2">Video Data</td><td rowspan="2">Resolution</td><td rowspan="2">Frame/ fps*</td><td colspan="11">Zero-Shot Retrieval</td><td colspan="6">Zero-Shot Classification</td></tr><tr><td>Avg Retrieval</td><td>VTT $T \rightarrow V$  [101]</td><td>VTT $V \rightarrow T$  [101]</td><td>MSVD $T \rightarrow V$  [13]</td><td>MSVD $V \rightarrow T$  [13]</td><td>ActivityNet $T \rightarrow V$  [9]</td><td>ActivityNet $V \rightarrow T$  [9]</td><td>DiDeMO $T \rightarrow V$  [1]</td><td>DiDeMo $V \rightarrow T$  [1]</td><td>VATEX $T \rightarrow V$  [93]</td><td>VATEX $V \rightarrow T$  [93]</td><td>Avg Class.</td><td>Kinetics400 [45]</td><td>Kinetics600 [45]</td><td>Kinetics700 [45]</td><td>UCF101 [82]</td><td>HMDB51 [48]</td></tr><tr><td colspan="22">Baselines</td></tr><tr><td>UMT-L [51]</td><td>0.3B</td><td>25M</td><td>224</td><td>8</td><td>-</td><td>40.7</td><td>37.1</td><td>49.0</td><td>74.5</td><td>41.9</td><td>39.4</td><td>48.6</td><td>49.9</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>ImageBind [33]</td><td>0.6B</td><td>3M</td><td>224</td><td>16</td><td>48.7</td><td>40.6</td><td>42.9</td><td>47.9</td><td>70.9</td><td>36.6</td><td>34.1</td><td>36.0</td><td>38.2</td><td>69.8</td><td>69.8</td><td>54.4</td><td>55.0</td><td>53.5</td><td>42.7</td><td>77.1</td><td>43.8</td></tr><tr><td>LanguageBind [111]</td><td>0.3B</td><td>10M</td><td>224</td><td>16</td><td>58.3</td><td>48.6</td><td>48.7</td><td>55.6</td><td>78.8</td><td>48.0</td><td>48.8</td><td>43.5</td><td>44.7</td><td>82.9</td><td>83.1</td><td>63.5</td><td>64.3</td><td>63.4</td><td>55.4</td><td>81.3</td><td>53.0</td></tr><tr><td>SigLIP2-L/16 [87]</td><td>0.3B</td><td>n/a</td><td>384</td><td>8</td><td>47.1</td><td>41.5</td><td>31.4</td><td>53.7</td><td>74.2</td><td>35.9</td><td>31.5</td><td>36.6</td><td>37.8</td><td>64.1</td><td>64.3</td><td>64.1</td><td>65.3</td><td>62.5</td><td>56.8</td><td>86.7</td><td>49.3</td></tr><tr><td>InternVL [20]</td><td>5.5B</td><td>n/a</td><td>224</td><td>8</td><td>-</td><td>44.7</td><td>40.2</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>69.1</td><td>68.9</td><td>60.6</td><td>-</td><td>-</td></tr><tr><td>InternVideo2 [94]</td><td>1.0B</td><td>102M</td><td>224</td><td>8</td><td>62.7</td><td>51.9</td><td>50.9</td><td>58.1</td><td>83.3</td><td>60.4</td><td>54.8</td><td>57.0</td><td>54.3</td><td>70.4</td><td>85.4</td><td>70.7</td><td>73.1</td><td>72.8</td><td>64.9</td><td>88.8</td><td>53.9</td></tr><tr><td>SigLIP2-g-opt [87]</td><td>1.1B</td><td>n/a</td><td>384</td><td>8</td><td>49.4</td><td>43.1</td><td>34.2</td><td>55.8</td><td>74.6</td><td>38.3</td><td>33.4</td><td>39.2</td><td>40.1</td><td>67.5</td><td>68.2</td><td>68.2</td><td>69.8</td><td>67.0</td><td>61.8</td><td>90.7</td><td>51.8</td></tr><tr><td>PE-G [8]</td><td>1.9B</td><td>22M</td><td>448</td><td>8</td><td>61.4</td><td>51.2</td><td>49.9</td><td>59.7</td><td>85.4</td><td>54.7</td><td>51.2</td><td>45.8</td><td>46.5</td><td>83.6</td><td>85.5</td><td>74.8</td><td>76.9</td><td>76.1</td><td>69.1</td><td>90.7</td><td>61.1</td></tr><tr><td>PE-L [8]</td><td>0.3B</td><td>22M</td><td>336</td><td>8</td><td>57.1</td><td>50.3</td><td>50.1</td><td>57.2</td><td>82.4</td><td>46.4</td><td>42.1</td><td>42.4</td><td>41.0</td><td>79.0</td><td>80.5</td><td>71.4</td><td>73.4</td><td>72.7</td><td>65.3</td><td>87.1</td><td>58.5</td></tr><tr><td colspan="22">16 Frames</td></tr><tr><td>PEAVS</td><td>0.3B</td><td>124M</td><td>336</td><td>16</td><td>65.7</td><td>46.7</td><td>49.6</td><td>60.1</td><td>86.4</td><td>63.4</td><td>64.8</td><td>48.7</td><td>49.0</td><td>94.2</td><td>93.7</td><td>74.9</td><td>77.4</td><td>77.0</td><td>67.9</td><td>87.8</td><td>64.6</td></tr><tr><td>PEAVB</td><td>0.4B</td><td>124M</td><td>336</td><td>16</td><td>65.8</td><td>48.6</td><td>50.3</td><td>60.8</td><td>87.6</td><td>64.0</td><td>64.9</td><td>46.2</td><td>47.8</td><td>94.3</td><td>93.8</td><td>75.9</td><td>77.9</td><td>77.8</td><td>68.3</td><td>89.7</td><td>65.9</td></tr><tr><td>PEAVL</td><td>0.5B</td><td>124M</td><td>336</td><td>16</td><td>66.9</td><td>49.0</td><td>50.5</td><td>60.5</td><td>88.4</td><td>65.4</td><td>66.5</td><td>48.9</td><td>50.1</td><td>94.9</td><td>94.4</td><td>75.9</td><td>78.4</td><td>77.9</td><td>68.2</td><td>89.2</td><td>66.0</td></tr><tr><td colspan="22">30 fps</td></tr><tr><td>PEAVS</td><td>0.3B</td><td>124M</td><td>336</td><td>30*</td><td>66.4</td><td>49.3</td><td>49.4</td><td>59.8</td><td>87.5</td><td>64.8</td><td>65.5</td><td>50.0</td><td>49.0</td><td>94.5</td><td>94.5</td><td>76.3</td><td>78.7</td><td>78.2</td><td>69.1</td><td>89.2</td><td>66.1</td></tr><tr><td>PEAVB</td><td>0.4B</td><td>124M</td><td>336</td><td>30*</td><td>66.5</td><td>47.7</td><td>48.4</td><td>60.7</td><td>87.6</td><td>65.7</td><td>65.9</td><td>49.3</td><td>50.1</td><td>94.9</td><td>94.4</td><td>76.1</td><td>78.5</td><td>78.2</td><td>68.9</td><td>89.5</td><td>65.7</td></tr><tr><td>PEAVL</td><td>0.5B</td><td>124M</td><td>336</td><td>30*</td><td>67.9</td><td>51.9</td><td>51.2</td><td>60.8</td><td>87.6</td><td>66.5</td><td>67.7</td><td>51.6</td><td>51.7</td><td>95.1</td><td>94.8</td><td>76.4</td><td>78.9</td><td>78.3</td><td>69.0</td><td>90.4</td><td>65.1</td></tr></table>

Table 4 Zero-Shot Video Results. Comparison of $\mathrm{PE}_{\mathrm{AV}}$ with recent video-language encoders. We report recall@1 for retrieval tasks and top1 accuracy for classification tasks. $\mathrm{PE}_{\mathrm{AV}}$ achieves state-of-the-art results on most classification and retrieval tasks with only 0.3-0.5B parameters.

Joint Modal Analysis. Beyond audio-only and video-only benchmarks, $PE_{AV}$ demonstrates strong potential as a step change towards an omni-modal encoder. In Tab. 5, $PE_{AV}$ jointly incorporates information from multiple modalities and improves upon the best result achieved with a single modality (results marked with $\dagger$ ). In all the benchmarks, $PE_{AV}$ significantly outperforms other multimodal baselines, surpassing ImageBind [33] by 42.2% and LanguageBind [111] by 43%, establishing a new state-of-the-art for audio, video, and text encoders.

We observe that joint embeddings are helpful when the input modalities offer complementary information. For audio tasks such as AudioCaps, combining video and text signals $(V+T\rightarrow A)$ clearly outperforms either $V\rightarrow A$ or $T\rightarrow A$, yield-

<table><tr><td rowspan="2">Model</td><td colspan="6">Zero-Shot Retrieval</td><td colspan="4">Zero-Shot Classifi.</td></tr><tr><td>Avg</td><td>AudioCaps $T \rightarrow V \rightarrow A$  [46]</td><td>VALOR $T \rightarrow A \rightarrow V$  [17]</td><td>VALOR $T \rightarrow A \rightarrow V$  [17]</td><td>VALOR $T \rightarrow V \rightarrow A$  [17]</td><td>VTT $T \rightarrow A \rightarrow V$  [101]</td><td>DiDeMo $T \rightarrow A \rightarrow V$  [1]</td><td>VGGSound $A \rightarrow T$  [14]</td><td>VGGSound $V \rightarrow T$  [14]</td><td>VGGSound $A \rightarrow V \rightarrow T$  [14]</td></tr><tr><td>ImageBind [33]</td><td>38.0</td><td>51.3</td><td>36.1</td><td>36.1</td><td>24.2</td><td>41.9</td><td>36.1</td><td>28.2</td><td>40.4</td><td>40.4</td></tr><tr><td>LanguageBind [111]</td><td>37.2</td><td>19.7</td><td>46.8</td><td>46.8</td><td>6.5</td><td>50.9</td><td>44.2</td><td>26.0</td><td>45.4</td><td>45.4</td></tr><tr><td>16 Frames</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td> $PE_{AV}L^†$ </td><td>65.5</td><td>86.1</td><td>70.9</td><td>71.6</td><td>71.1</td><td>50.7</td><td>61.1</td><td>-</td><td>-</td><td>47.3</td></tr><tr><td> $PE_{AV}L$ </td><td>77.5</td><td>94.6</td><td>76.8</td><td>91.6</td><td>76.8</td><td>73.2</td><td>78.3</td><td>46.7</td><td>47.3</td><td>51.0</td></tr><tr><td>30 FPS</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td> $PE_{AV}L^†$ </td><td>69.8</td><td>88.3</td><td>70.9</td><td>73.8</td><td>74.5</td><td>63.6</td><td>69.3</td><td>-</td><td>-</td><td>48.0</td></tr><tr><td> $PE_{AV}L$ </td><td>80.2</td><td>95.2</td><td>76.8</td><td>93.0</td><td>78.8</td><td>85.3</td><td>80.8</td><td>47.1</td><td>48.0</td><td>51.8</td></tr></table>

Table 5 Zero-shot Joint-Modal Results. For the baselines and $PE_{AV}$ marked with $^{\dagger}$, joint queries are approximated via maximum over uni-modal results, i.e., $T+V\rightarrow A=\max(T\rightarrow A,V\rightarrow A)$, $T\rightarrow A+V=\max(T\rightarrow A,T\rightarrow V)$, and $T+A\rightarrow V=\max(T\rightarrow V,A\rightarrow V)$. $PE_{AV}$ enables using native joint embeddings $T+V$, $A+V$, and $T+A$ for retrieval and classification. Using joint embeddings is beneficial when content in different modalities complement each other.

ing a +6.9 R@1 improvement. Similarly, for visual tasks like DiDeMo and VTT, audio-augmented text queries (A+T→V) outperform A→V and T→V, increasing R@1 by 21.7 and 11.5, respectively. Notably, when audiovisual captions are available (e.g. captions in VALOR), PE $_{AV}$ also achieves stronger performance for joint audio-video retrieval compared to single-modal retrieval: 76.8 T→A+V R@1 v.s. 70.9 T→V and 35.1 T→A R@1.

### 4.3 Ablation Studies

In Tab. 6-10, we ablate $\mathrm{PE}_{\mathrm{AV}}\mathrm{B}$ (16-layer audio Transformer) trained for 100K steps with 800 batch size on pre-training data. ACaps, GTZ, and DSUP denote AudioCaps, GTzan, and Dynamic-SUPERB, respectively.

Data Engine. Tab. 6 compares captions generated by weak captioner (EnCLAP [47] and CoNeTTE [49]) to the improved captions by Stage-1 and Stage-2 data engine in §2.1. The proposed data engine jointly leverages video captions and confidence scores to improve the quality of audio captions over the raw EnCLAP and CoNeTTE outputs. Moreover, the improved captions from Stage-2 yield further improvements in most sound, speech, and video tasks.

Real vs Synthetic Data. Tab. 7 compares models trained with different real–synthetic caption ratios under a fixed total number of training samples, and shows that using only real captions (row 2) underperforms using only synthetic captions (row 1), indicating that synthetic captions from our audiovisual data engine are high quality and diverse. Rows 2–5 further show that real and synthetic data are complementary: mixed training (row 4) outperforms either alone (rows 1 and 2), with a 1:10 real-to-synthetic ratio yielding the best results.

Data Scaling. Tab. 8 examines the scaling behavior of the proposed data engine for generating synthetic captions. We fix the data mixing ratio across datasets and data type and scale the data from 2M to 64M. As shown, the model's performance increases monotonically on average as the data size grows, reaching its peak at 64M samples demonstrating the importance of the diverse audio-visual data.

Model Size Scaling. Tab. 9 scales Transformer layers of the audio encoder from 8 to 28 (0.03–1.11B parameters), while keeping the visual and audio-video encoders fixed. As shown, performance consistently improves with larger and deeper models up to 20 layers under the ablation setup. The scaling trend is important, as it implies strong capacity gains with depth; however, the saturation around 20 layers is likely due to shorter training schedule. The 28 layers model performs the best in the full scale experiment.

Scaling Contrastive Objective. Tab. 10 shows how scaling coverage and types of contrastive loss pairs impact model performance. As can be seen, expanding the contrastive objective to cover a greater number of possible alignments between modalities and caption types leads to improved results. For example, the contrastive objective, when applied to all eight modality-caption pairs, outperforms the audio-text only contrastive training, which is limited to only audio to audio caption pairs. Interestingly, we also find that adding cross-modality pairs for example video to audio caption and audio-visual to video caption in row 5 leads to improvements in text to video retrieval

<table><tr><td>Caption</td><td>Avg</td><td>Sound-Ret. Acaps T2A</td><td>Sound-Class. VGG AV2T</td><td>GTZ A2T</td><td>Speech-Class. CV-13 accent</td><td>DSUP lid</td><td>Video-Ret. VTT T2V</td><td>ANet T2V</td><td>Video-Class. K700 V2T</td><td>HMDB V2T</td></tr><tr><td>EnCLAP</td><td>33.1</td><td>23.7</td><td>19.8</td><td>50.5</td><td>10.9</td><td>24.0</td><td>31.3</td><td>55.1</td><td>38.0</td><td>44.7</td></tr><tr><td>CoNeTTE</td><td>35.4</td><td>26.8</td><td>29.3</td><td>55.6</td><td>12.2</td><td>21.5</td><td>31.1</td><td>56.8</td><td>38.7</td><td>46.4</td></tr><tr><td>Stage-1</td><td>38.9</td><td>30.3</td><td>39.3</td><td>57.2</td><td>15.1</td><td>21.5</td><td>36.2</td><td>56.8</td><td>44.9</td><td>49.1</td></tr><tr><td>Stage-2</td><td>41.5</td><td>32.2</td><td>44.3</td><td>59.8</td><td>16.8</td><td>30.0</td><td>36.2</td><td>57.7</td><td>45.3</td><td>51.1</td></tr></table>

Table 6 Data Engine. Compared to off-the-shelf captioners (EnCLAP [47] and CoNeTTE [49]), our data engine significantly improves the data quality by taking into account video context and confidence score.

<table><tr><td>Real Data</td><td>Syn. Data</td><td>Avg</td><td>S-Ret. Acaps T2A</td><td>Sound-Class. VGG AV2T</td><td>GTZ A2T</td><td>Speech-Class. CV-13 accent</td><td>DSUP lid</td><td>Video-Ret. VTT T2V</td><td>ANet T2V</td><td>Video-Class. K700 V2T</td><td>HMDB V2T</td></tr><tr><td>0x</td><td>1x</td><td>43.0</td><td>26.1</td><td>44.3</td><td>60.7</td><td>18.1</td><td>37.5</td><td>32.7</td><td>55.4</td><td>57.2</td><td>55.4</td></tr><tr><td>1x</td><td>0x</td><td>14.9</td><td>16.4</td><td>25.5</td><td>58.4</td><td>11.3</td><td>20.5</td><td>0.1</td><td>0.0</td><td>0.1</td><td>1.4</td></tr><tr><td>1x</td><td>1x</td><td>40.5</td><td>27.1</td><td>41.3</td><td>65.1</td><td>18.5</td><td>36.0</td><td>29.8</td><td>42.3</td><td>51.4</td><td>52.8</td></tr><tr><td>1x</td><td>10x</td><td>45.4</td><td>32.5</td><td>44.8</td><td>62.0</td><td>23.5</td><td>46.0</td><td>32.8</td><td>53.8</td><td>54.9</td><td>58.2</td></tr><tr><td>1x</td><td>20x</td><td>43.5</td><td>30.6</td><td>44.4</td><td>63.0</td><td>16.8</td><td>43.0</td><td>33.5</td><td>56.1</td><td>52.6</td><td>51.5</td></tr><tr><td>1x</td><td>30x</td><td>44.2</td><td>30.8</td><td>43.1</td><td>58.9</td><td>23.1</td><td>51.0</td><td>33.8</td><td>55.1</td><td>50.3</td><td>51.3</td></tr></table>

Table 7 Data Mixing Ratio. Mixing both types of date performs better than using only real or synthetic data. Higher synthetic ratios (till 1:10) further boost performance by improving diversity.

<table><tr><td>Data</td><td>Avg</td><td>Sound-Ret. Acaps T2A</td><td>Sound-Class. VGG AV2T</td><td>GTZ A2T</td><td>Speech-Class. CV-13 accent</td><td>DSUP lid</td><td>Video-Ret. VTT T2V</td><td>ANet T2V</td><td>Video-Class. K700 V2T</td><td>HMDB V2T</td></tr><tr><td> $\mathcal{O}(2M)$ </td><td>38.4</td><td>27.0</td><td>40.4</td><td>60.2</td><td>20.2</td><td>36.0</td><td>32.8</td><td>50.4</td><td>36.9</td><td>41.6</td></tr><tr><td> $\mathcal{O}(4M)$ </td><td>41.8</td><td>29.6</td><td>43.4</td><td>63.9</td><td>17.2</td><td>41.5</td><td>34.9</td><td>53.1</td><td>40.5</td><td>51.7</td></tr><tr><td> $\mathcal{O}(8M)$ </td><td>42.0</td><td>31.3</td><td>44.7</td><td>61.8</td><td>18.9</td><td>39.5</td><td>34.5</td><td>55.5</td><td>42.8</td><td>48.8</td></tr><tr><td> $\mathcal{O}(16M)$ </td><td>42.9</td><td>32.1</td><td>45.2</td><td>62.1</td><td>19.3</td><td>41.0</td><td>36.2</td><td>56.5</td><td>43.0</td><td>50.3</td></tr><tr><td> $\mathcal{O}(32M)$ </td><td>42.8</td><td>32.8</td><td>45.4</td><td>62.0</td><td>18.1</td><td>39.0</td><td>35.6</td><td>56.5</td><td>43.7</td><td>51.9</td></tr><tr><td> $\mathcal{O}(64M)$ </td><td>43.4</td><td>33.6</td><td>46.2</td><td>63.8</td><td>16.0</td><td>43.0</td><td>35.6</td><td>57.7</td><td>43.9</td><td>50.7</td></tr></table>

Table 8 Data Scaling. Performance increases and peaks at 64M, underscoring the value of diverse audio-visual data.

<table><tr><td>A-layers</td><td>A-params</td><td>V-params</td><td>Avg</td><td>S-Ret. Acaps T2A</td><td>Sound-Class. VGG AV2T</td><td>GTZ A2T</td><td>Speech-Class. CV-13 accent</td><td>DSUP lid</td><td>Video-Ret. VTT T2V</td><td>ANet T2V</td><td>Video-Class. K700 V2T</td><td>HMDB V2T</td></tr><tr><td>8</td><td>0.03B</td><td>0.34B</td><td>41.1</td><td>29.5</td><td>45.0</td><td>58.0</td><td>19.3</td><td>32.0</td><td>35.8</td><td>54.9</td><td>44.1</td><td>51.2</td></tr><tr><td>12</td><td>0.09B</td><td>0.35B</td><td>43.3</td><td>32.0</td><td>45.4</td><td>63.1</td><td>21.9</td><td>38.0</td><td>36.6</td><td>56.3</td><td>44.5</td><td>51.6</td></tr><tr><td>16</td><td>0.21B</td><td>0.38B</td><td>42.9</td><td>33.2</td><td>45.4</td><td>61.8</td><td>19.3</td><td>41.0</td><td>36.6</td><td>56.3</td><td>43.6</td><td>48.9</td></tr><tr><td>20</td><td>0.41B</td><td>0.42B</td><td>44.5</td><td>34.4</td><td>46.2</td><td>62.8</td><td>21.9</td><td>44.0</td><td>37.3</td><td>56.7</td><td>44.6</td><td>52.4</td></tr><tr><td>24</td><td>0.70B</td><td>0.45B</td><td>43.1</td><td>34.4</td><td>45.7</td><td>62.6</td><td>22.7</td><td>38.0</td><td>35.2</td><td>55.7</td><td>43.7</td><td>50.1</td></tr><tr><td>28</td><td>1.11B</td><td>0.50B</td><td>42.0</td><td>34.3</td><td>44.9</td><td>65.0</td><td>16.0</td><td>34.0</td><td>35.5</td><td>56.7</td><td>43.0</td><td>49.0</td></tr></table>

Table 9 Scaling Audio Encoder. Scaling audio encoder improves performance, with saturation beyond $\sim$ 20 layers likely due to limited data and training steps.

<table><tr><td rowspan="2">A-V</td><td colspan="2">S-Ret.</td><td colspan="2">Sound-Class.</td><td colspan="2">Speech-Class.</td><td colspan="2">Video-Ret.</td><td colspan="2">Video-Class.</td></tr><tr><td>A-AT</td><td>A-VT</td><td>A-VT</td><td>V-GT</td><td>CV-13</td><td>DSUP</td><td>VTT</td><td>ANet</td><td>K700</td><td>HMDB</td></tr><tr><td>-√</td><td>-√</td><td>-√</td><td>-√</td><td>-√</td><td>accent</td><td>lid</td><td>T2V</td><td>T2V</td><td>V2T</td><td>V2T</td></tr><tr><td>-√</td><td>-√</td><td>-√</td><td>-√</td><td>-√</td><td>32.9</td><td>33.0</td><td>20.6</td><td>33.0</td><td>27.2</td><td>55.5</td></tr><tr><td>√√</td><td>-√</td><td>-√</td><td>-√</td><td>-√</td><td>31.9</td><td>31.4</td><td>21.9</td><td>38.5</td><td>27.3</td><td>47.0</td></tr><tr><td>√√</td><td>-√</td><td>-√</td><td>-√</td><td>-√</td><td>42.6</td><td>45.1</td><td>18.1</td><td>43.5</td><td>34.5</td><td>56.7</td></tr><tr><td>√√</td><td>√√</td><td>√√</td><td>√√</td><td>√√</td><td>43.2</td><td>45.5</td><td>17.2</td><td>47.5</td><td>33.9</td><td>57.2</td></tr></table>

Table 10 Scaling Coverage of Contrastive Objective. A: Audio, V: Video, AT: Audio caption, VT: Video caption. Expanding the coverage of contrastive objectives to more modality pairs strengthens cross-modal alignment and improves zero-shot performance. Performance peaks when the objective includes all eight pairs.

and zero-shot classification, showcasing the value of richer cross-modal alignment strengthens the shared embedding space. These findings highlight the importance of scaling the coverage of cross-modal alignments for learning aligned audio, visual, and text representations. $PE_{AV}$ achieves its peak performance when the contrastive objective considers eight possible cross-modal pairings.

### 4.4 Qualitative Results

Fig. 7 and 8 demonstrate qualitative video→text and text→video retrieval results by $PE_{AV}$. In Fig. 7, the ground truth video is successfully retrieved, while the top 2 and 3 retrieved videos show similar scenarios as well (water sports). Fig. 8 shows a similar phenomenon, but retrieved in the opposite direction. These examples showcase $PE_{AV}$ 's natural capabilities for capturing information from unimodal data and aligning content across modalities.

Query: in the ocean a man on a surfboard rides a wave

![](images/58bc3c7ef56df74e2de4793b88284bde73d585c59509c94170d81ebbe08b29fc.webp)  
Figure 7 Video-caption → Video retrieval results from $PE_{AV}$. Ground truth (if present) is bolded.

![](images/c9ac000b757df89f1d0b7452bd235cdc07d1c23681515d38cc158c8b236e46f9.webp)  
Top 1: a helicopter moving in air and red and yellow dress man hand touching speaking in snow land wearing helmet displaying on screen (ground truth)  
Top 2: a man rides a lift to the top of a mountain  
Top 3: flight is shaken and the pilots trying to land the flight while they opened the air

Figure 8 Video → Video-caption retrieval results from PE $_{AV}$. Ground truth (if present) is bolded.

Next, the following examples demonstrate $PE_{AV}$ 's novel capability to extract and relate multiple modalities. Fig. 9 showcases joint audio+text→video retrieval results. The additional audio context helps break the ties of the video and retrieve the corresponding video correctly compared with using either text or audio as the query. Moreover, in Fig. 10, retrieval based solely on video or audio omits key information. E.g., “audio → text” is unsuccessful because the visual cue of “car” is challenging to extract from the audio. By leveraging joint multimodal retrieval, $PE_{AV}$ incorporates both audio and video context, enabling it to correctly identify the top-1 result.

Furthermore, Fig. 11 demonstrates the speech → audio caption/transcript retrieval capabilities. First, when the audio caption is perturbed (similar and wrong examples), the retrieval score decreases, indicating the success of identifying the correct speaker, speaking style, and recording environment. In the second section, we replace some words in the correct transcript with similar-sounding words and find slightly lower scores. In contrast, rewriting the transcript with different words while preserving meaning significantly decreases scores, implying that $PE_{AV}$ captures pronunciation more than meaning in speech. Moreover, completely irrelevant transcripts lead to even worse scores. The final section shows the case in which both the caption and the transcript are present in the retrieved text. The highest score is achieved when both the caption

Text Query: In the room, a man pressed the alarm with his index finger, and the alarm rang.

![](images/464751011db0d246224319fe7f6d94f71d438393b6647f5a01dfdcb46036a847.webp)

Figure 9 T + A → Video retrieval results from PE $_{AV}$. Ground truth (if present) is bolded.  
![](images/5834c17d7bee0dbfd7cf1cf7111383cb8572b4e8b2f86698009b938d9cf36bf8.webp)  
Audio → Text  
Top 1: A man in a life-saving suit stood beside the manhole cover, directing the rumbling engineering vehicle to reverse, and then angling the vehicle's gear to the sewer.  
Top 2: In the field, a command officer in a fluorescent green work suit was waving a flag to direct a farm machine vehicle, with the sound and beeping of vehicles and the voice of men.  
Top 3: Outside, a man sits in a car talking while driving slowly as the car dribbles. (ground truth)  
Figure 10 A/V/AV → AV-caption retrieval results from PE $_{AV}$. Ground truth (if present) is bolded.

and the transcript are correct, indicating that providing more textual information helps retrieve the desired speech signal. Finally, we replace the captions and transcripts with incorrect ones and find that incorrect transcripts decrease scores the most. The results reveal transcripts have a higher impact on the score than audio descriptions, offering more accurate retrieval between speech and text when the transcript is presented.

Overall, the results strongly suggest the usefulness of $PE_{AV}$ for speech-related tasks.

<table><tr><td>Caption</td><td>Score</td></tr><tr><td>Correct: A middle-aged female voice, spoken at a normal pace, with a normal pitch and quality.</td><td>0.571</td></tr><tr><td>Similar 1: A young female voice, spoken at a normal pace, with a normal pitch and quality.</td><td>0.250</td></tr><tr><td>Similar 2: A middle-aged male voice, spoken at a normal pace, with a normal pitch and quality.</td><td>-0.207</td></tr><tr><td>Similar 3: A middle-aged female voice, spoken at a fast pace, with a normal pitch and quality.</td><td>0.109</td></tr><tr><td>Wrong 1: A young female voice, spoken at a fast pace, with a high pitch and low recording quality.</td><td>-0.538</td></tr><tr><td>Wrong 2: A middle-aged male voice, spoken at a slow pace, with a low pitch and normal quality.</td><td>-0.582</td></tr><tr><td>Wrong 3: A young male voice, spoken at a fast pace, with a normal pitch and quality.</td><td>-0.739</td></tr><tr><td>Transcript</td><td>Score</td></tr><tr><td>Correct: The person says: “The area was surrounded by a wooden fence, later replaced by a concrete wall.”</td><td>0.399</td></tr><tr><td>Similar Pronunciation 1:</td><td></td></tr><tr><td>The person says: “The era was surrounded by a wooden sense, later replayed by a convict call.”</td><td>0.227</td></tr><tr><td>Similar Pronunciation 2:</td><td></td></tr><tr><td>The person says: “The aria was confounded by a warden fence, later replaced by a con fleet wall.”</td><td>0.268</td></tr><tr><td>Similar Pronunciation 3:</td><td></td></tr><tr><td>The person says: “The airy was surrendered by a wooden lens, later rephrased by a concrete mall.”</td><td>0.172</td></tr><tr><td>Similar Meaning 1:</td><td></td></tr><tr><td>The person says: “The yard was enclosed by a timber fence, later swapped for a stone wall.”</td><td>-0.331</td></tr><tr><td>Similar Meaning 2:</td><td></td></tr><tr><td>The person says: “The field was bordered by a wooden fence, which was later rebuilt in concrete.”</td><td>-0.233</td></tr><tr><td>Similar Meaning 3:</td><td></td></tr><tr><td>The person says: “A wooden fence once circled the property, but it was replaced by a solid wall.”</td><td>-0.478</td></tr><tr><td>Wrong 1:</td><td></td></tr><tr><td>The person says: “Man in red t-shirt and baseball cap viewed from above he is has a pile of posters.”</td><td>-0.956</td></tr><tr><td>Wrong 2:</td><td></td></tr><tr><td>The person says: “Hash trees allow efficient and secure verification of the contents of large data structures.”</td><td>-2.469</td></tr><tr><td>Wrong 3:</td><td></td></tr><tr><td>The person says: “Armand immigrated to the United States from France and sold hats as an occupation.”</td><td>-1.981</td></tr><tr><td>Caption + Transcript</td><td>Score</td></tr><tr><td>Correct: A middle-aged female voice, spoken at a normal pace, with a normal pitch and quality. The person says: “The area was surrounded by a wooden fence, later replaced by a concrete wall.”</td><td>0.984</td></tr><tr><td>Wrong Caption + Correct Transcript 1:</td><td></td></tr><tr><td>A young female voice, spoken at a fast pace, with a high pitch and low recording quality. The person says: “The area was surrounded by a wooden fence, later replaced by a concrete wall.”</td><td>0.170</td></tr><tr><td>Wrong Caption + Correct Transcript 2:</td><td></td></tr><tr><td>A middle-aged male voice, spoken at a slow pace, with a low pitch and normal quality. The person says: “The area was surrounded by a wooden fence, later replaced by a concrete wall.”</td><td>0.205</td></tr><tr><td>Wrong Caption + Correct Transcript 3:</td><td></td></tr><tr><td>A young male voice, spoken at a fast pace, with a normal pitch and quality. The person says: “The area was surrounded by a wooden fence, later replaced by a concrete wall.”</td><td>0.018</td></tr><tr><td>Correct Caption + Wrong Transcript 1:</td><td></td></tr><tr><td>A middle-aged female voice, spoken at a normal pace, with a normal pitch and quality. The person says: “Man in red t-shirt and baseball cap viewed from above he is has a pile of posters.”</td><td>-0.536</td></tr><tr><td>Correct Caption + Wrong Transcript 2:</td><td></td></tr><tr><td>A middle-aged female voice, spoken at a normal pace, with a normal pitch and quality. The person says: “Hash trees allow efficient and secure verification of the contents of large data structures.”</td><td>-1.737</td></tr><tr><td>Correct Caption + Wrong Transcript 3:</td><td></td></tr><tr><td>A middle-aged female voice, spoken at a normal pace, with a normal pitch and quality. The person says: “Armand immigrated to the United States from France and sold hats as an occupation.”</td><td>-1.425</td></tr></table>

Figure 11 Speech → Audio-caption and transcript retrieval results from $PE_{AV}$. The scores indicate the embedding similarity scores between the [CLS-A] and [CLS-AT].

### 4.5 Implementation Details

Architecture. Tab. 11 summarize $\mathrm{PE}_{\mathrm{AV}}$ model configurations. We utilize a pre-trained PE-L [8] as the base frame encoder to capture spatial context and stack 4 lightweight temporal Transformer layers as the video encoder to capture temporal context across frames. For the audio, we encode raw audio using a pre-trained DAC-VAE [71] followed by a Transformer audio encoder, which contains 28 layers and 1.11B parameters in $\mathrm{PE}_{\mathrm{AV}}\mathrm{L}$. We scale the hidden dimension proportionally to the number of layers with a factor of 64, and adjust the number of heads with a factor of 0.5. The audio-video transformer comprises of 6 layers with the same scaling principle for its hidden size and number of heads. For the text encoder, to support transcript data which requires long context length, we use pre-trained ModernBERT with 28 layers with 512 context length.

Training. We pre-train $PE_{AV}$ for 250K steps using batch size of 3024 and a learning rate of $10^{-4}$. We leverage pre-trained PE-L [8] and ModernBERT [95] as the frame and text encoder respectively, and randomly initialize the rest of modules (video encoder, audio encoder, and audio-video fusion encoder). The 92M pre-training data composition is in Tab.1 and the synthetic captions are generated using the audiovisual data engine in §2.1. We pre-train $PE_{AV}L$ on 216 GPUs for around 9 days. For fine-tuning, we train with the same learning rate for 50K steps with 32M data composition described in Tab.1 under the fine-tuning data. For the out-of-domain setup we exclude 8M data from the public datasets and internal datasets used in the evaluation in Tab.3-4.

<table><tr><td>Scale</td><td>Tower</td><td>Params</td><td>Width</td><td>Depth</td><td>MLP</td><td>Heads</td><td>Dim</td></tr><tr><td rowspan="5">S</td><td>Audio</td><td>0.09B</td><td>768</td><td>12</td><td>2048</td><td>6</td><td>1024</td></tr><tr><td>Video (Spatial, PE-L)</td><td>0.32B</td><td>1024</td><td>24</td><td>4096</td><td>16</td><td>1024</td></tr><tr><td>Video (Temporal)</td><td>0.03B</td><td>768</td><td>4</td><td>2048</td><td>6</td><td>1024</td></tr><tr><td>Audio-Video</td><td>0.05B</td><td>768</td><td>6</td><td>2048</td><td>6</td><td>1024</td></tr><tr><td>Text</td><td>0.39B</td><td>1024</td><td>28</td><td>5248</td><td>16</td><td>1024</td></tr><tr><td rowspan="5">B</td><td>Audio</td><td>0.21B</td><td>1024</td><td>16</td><td>2752</td><td>8</td><td>1024</td></tr><tr><td>Video (Spatial, PE-L)</td><td>0.32B</td><td>1024</td><td>24</td><td>4096</td><td>16</td><td>1024</td></tr><tr><td>Video (Temporal)</td><td>0.06B</td><td>1024</td><td>4</td><td>2752</td><td>8</td><td>1024</td></tr><tr><td>Audio-Video</td><td>0.08B</td><td>1024</td><td>6</td><td>2752</td><td>8</td><td>1024</td></tr><tr><td>Text</td><td>0.39B</td><td>1024</td><td>28</td><td>5248</td><td>16</td><td>1024</td></tr><tr><td rowspan="5">L</td><td>Audio</td><td>1.11B</td><td>1792</td><td>28</td><td>4800</td><td>14</td><td>1024</td></tr><tr><td>Video (Spatial, PE-L)</td><td>0.32B</td><td>1024</td><td>24</td><td>4096</td><td>16</td><td>1024</td></tr><tr><td>Video (Temporal)</td><td>0.18B</td><td>1792</td><td>4</td><td>4800</td><td>14</td><td>1024</td></tr><tr><td>Audio-Video</td><td>0.25B</td><td>1792</td><td>6</td><td>4800</td><td>14</td><td>1024</td></tr><tr><td>Text</td><td>0.39B</td><td>1024</td><td>28</td><td>5248</td><td>16</td><td>1024</td></tr></table>

Table 11 Model Configurations. Total Parameters: $PE_{AV}S$: 0.9B; $PE_{AV}B$: 1.1B; $PE_{AV}L$: 2.2B.

## 5 Downstream Application of $PE_{A-Frame}$: Sound Event Detection (SED)

We evaluate $PE_{A-Frame}$ on the task of polyphonic sound event detection SED, which is defined as the detection of sound events from multiple classes, where sound events can occur simultaneously [61]. Traditional (closed-vocabulary) SED typically targets a fixed set of classes, predicting a binary label for each class per time frame. In contrast, open-vocabulary SED aims to detect the temporal boundaries of arbitrary sound events conditioned on a free-form textual description [36, 98]. Our model is designed to address both closed- and open-vocabulary SED, supporting free-form textual queries for arbitrary sound events. For closed-vocabulary evaluation, it is prompted with each class from the predefined ontology, and detection proceeds as in the traditional setting. For open-vocabulary evaluation, we assume access to a free-form textual description of the sound events present in the audio, and the model predicts the precise onset and offset boundaries of every instance of the specified events.

Test sets and metrics. To evaluate performance, we employ both open-vocabulary (Internal Bench, ASFX-SED [97]) and closed-vocabulary test sets (AudioSet-Strong [37], DESED [89]—a.k.a. “Youtube” subset in DCASE19 [88], and UrbanSED [76]), where Internal Bench denotes an internal benchmark. We assess model performance using two threshold-independent metrics: the intersection-based polyphonic sound detection score (PSDS) [7] and the segment-based area under the receiver operating characteristic (AUROC). For open-vocabulary SED datasets, AUROC is computed only over the true positive and false positive rates of events that actually occur in each audio clip. For closed-vocabulary test sets, predictions are generated for all classes included in the respective datasets. We apply a median filter of 9 to the raw predictions and use the sed\_scores\_eval package [26] with parameters $\rho_{\mathrm{DTC}} = 0.7$, $\rho_{\mathrm{GTC}} = 0.7$, $\alpha_{\mathrm{ST}} = 1$, $\alpha_{\mathrm{CT}} = 0$, and $e_{\max} = 100$, corresponding to the standard PSDS1 configuration [7]. However, consistent with [53, 78], we omit the variance penalty ( $\alpha_{\mathrm{ST}} = 0$ ) for AudioSet-Strong, as PSDS was originally designed for datasets with fewer and less imbalanced classes [7]. Following [36], we refer to PSDS1 computed across all classes as PSDS1A, which emphasizes accurate temporal alignment but still penalizes false positives, and adopt its variant, PSDS1T, which focuses solely on target sounds.

<table><tr><td rowspan="2"></td><td rowspan="2">Freeform</td><td rowspan="2">Rate [Hz]</td><td colspan="2">Open-vocabulary SED</td><td colspan="3">AudioSet-Strong (407 classes)</td><td colspan="3">Closed-vocabulary SED</td><td colspan="3">UrbanSED (10 classes)</td></tr><tr><td>Internal Bench AUROC</td><td>ASFX-SED AUROC</td><td>PSDS1A</td><td>PSDS1T</td><td>AUROC</td><td>PSDS1A</td><td>PSDS1T</td><td>AUROC</td><td>PSDS1A</td><td>PSDS1T</td><td>AUROC</td></tr><tr><td>PretrainedSED [78]</td><td>X</td><td>25</td><td>-</td><td>-</td><td>0.47</td><td>0.52</td><td>0.98</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td></td></tr><tr><td>FLAM [98]</td><td>√</td><td>3.2</td><td>-</td><td>0.81</td><td>0.35</td><td>-</td><td>0.95</td><td>0.09</td><td>-</td><td>0.92</td><td>0.30</td><td>-</td><td>0.94</td></tr><tr><td>FlexSED [36]</td><td>√</td><td>25</td><td>0.62</td><td>0.74</td><td>0.45</td><td>0.58</td><td>0.96</td><td>0.16</td><td>0.27</td><td>0.93</td><td>0.05</td><td>0.11</td><td>0.71</td></tr><tr><td>PEA-Frame</td><td>√</td><td>25</td><td>0.91</td><td>0.83</td><td>0.43</td><td>0.61</td><td>0.96</td><td>0.34</td><td>0.58</td><td>0.97</td><td>0.12</td><td>0.22</td><td>0.89</td></tr></table>

Table 13 Sound Event Detection Results. Performance of $PE_{A-Frame}$ on open-vocabulary (Internal Bench, ASFX-SED) and closed-vocabulary (AudioSet-Strong, DESED, UrbanSED) SED test sets. $PE_{A-Frame}$ achieves the best PSDS1 $_{T}$ across all benchmarks, indicating superior temporal localization. PretrainedSED is strong but limited to AudioSet-Strong due to its closed-vocabulary design, while FLAM mainly excels on UrbanSED, likely because it is trained on this synthetic dataset and operates at a coarser 3.2 Hz frame rate.

Baselines. We compare our model with Pre-trainedSED $[78]$, FLAM $[98]$, and FlexSED $[36]$. Pre-trainedSED. We use the best-performing checkpoint based on the BEATs transformer $[18]$ as it includes a final task-specific layer that outputs probabilities for the Audioset-Strong classes. Its training pipeline employs a balanced sampler, extensive data augmentation, and ensemble knowledge distillation, making it highly optimized for the Audioset-Strong test set. In contrast, FLAM and FlexSED accept free-form textual descriptions and are therefore also suitable for open-vocabulary SED.

Results. Table 13 presents the results across the different SED test sets, grouped into open-vocabulary and closed-vocabulary categories. Overall, $PE_{A-Frame}$ demonstrates strong performance, achieving the highest scores on all test sets in $PSDS1_{T}$, indicating superior capability in accurately detecting temporal boundaries of target sounds. In particular, $PE_{A-Frame}$ attains the best performance on DESED across all metrics, highlighting its robustness in real-world acoustic environments, as DESED comprises real recordings with fine-grained human annotations [89]. As expected, PretrainedSED performs well on AudioSet-Strong, as it is optimized for that specific ontology; however, its closed-vocabulary nature prevents its application to the other test sets. Finally, FLAM performs best on UrbanSED, which

![](images/67d90f0b900e6bd43fe2bfa31fdf27ce28a4175cec2ea9e1c793ca1f2ce6a5aa.webp)  
(a) Input spectrogram

![](images/e2c71471f8ee8598ad1cd632e05d303faeafe239e8c7d10944f83892fb5353b8.webp)  
(b) Annotated “ground-truth” labels

![](images/21a30ee522a9b02078319097a1b8848bd6d711d5040f6051767537e079045fd2.webp)  
(c) Predicted scores  
Table 12 Sound event detection example using PE $_{A-Frame}$. The model successfully detects all sound events, accurately distinguishing between male and female speech, and capturing short transient events such as “Tick” enabled by its high temporal resolution (25 Hz).

is a synthetic and relatively unrealistic dataset. We hypothesize that this is because, unlike our model, their system was also trained on UrbanSED, giving it an inherent advantage on this benchmark. Moreover, FLAM operates with a coarser frame rate of 3.2 Hz, which limits its ability to perform fine-grained temporal detection and may lead to lower performance on intersection-based metrics.

<table><tr><td rowspan="3"></td><td colspan="2">Open-vocabulary SED</td><td colspan="9">Closed-vocabulary SED</td></tr><tr><td rowspan="2">Internal Bench AUROC</td><td rowspan="2">ASFX-SED AUROC</td><td colspan="3">AudioSet-Strong (407 classes)</td><td colspan="3">DESED (10 classes)</td><td colspan="3">UrbanSED (10 classes)</td></tr><tr><td> $PSDS1_A$ </td><td> $PSDS1_T$ </td><td>AUROC</td><td> $PSDS1_A$ </td><td> $PSDS1_T$ </td><td>AUROC</td><td> $PSDS1_A$ </td><td> $PSDS1_T$ </td><td>AUROC</td></tr><tr><td> $PE_{A-Frame}L$ </td><td>0.91</td><td>0.83</td><td>0.43</td><td>0.61</td><td>0.96</td><td>0.34</td><td>0.58</td><td>0.97</td><td>0.12</td><td>0.22</td><td>0.89</td></tr><tr><td> $PE_{A-Frame}B$ </td><td>0.92</td><td>0.83</td><td>0.42</td><td>0.60</td><td>0.96</td><td>0.39</td><td>0.56</td><td>0.98</td><td>0.12</td><td>0.21</td><td>0.89</td></tr><tr><td> $PE_{A-Frame}S$ </td><td>0.91</td><td>0.83</td><td>0.39</td><td>0.59</td><td>0.96</td><td>0.32</td><td>0.54</td><td>0.96</td><td>0.09</td><td>0.19</td><td>0.88</td></tr><tr><td> $PE_{A-Frame}B$  (from scratch)</td><td>0.89</td><td>0.76</td><td>0.22</td><td>0.55</td><td>0.89</td><td>0.10</td><td>0.52</td><td>0.89</td><td>0.01</td><td>0.08</td><td>0.82</td></tr></table>

Table 14 Ablation results for model sizes small (S), base (B), large (L), and a base model trained from scratch. Larger models give only slight gains, while training from scratch leads to a substantial drop, highlighting the importance of large-scale pretraining.

### 5.1 Ablations studies for $PE_{A-Frame}$

Figure 12 presents an ablation study on the sampling probability $p_{local}$, which controls the ratio between the local-activity and the global-activity objective (see §3), conducted with the base model trained for 10 k steps. We observe that higher values of $p_{local}$ lead to improved PSDS $_{T}$ scores, emphasizing that the local-activity loss benefits the detection of target sounds under the intersection-based evaluation metric. However, this comes at the cost of reduced PSDS $_{A}$, which penalizes false positives that may arise because the model contrasts fewer non-target sound events and instead focuses more narrowly on local alignment. Furthermore, we observe a monotonic increase in AUROC on the internal benchmark and an increase up to $p_{local} = 0.8$ on the ASFX-SED benchmark, followed by a drop thereafter. A value of $p_{local} = 0.7$ provides a favorable trade-off between these metrics, and we therefore adopt it as the default setting in all subsequent experiments.

An optimal value of $p_{local}$ ultimately depends on the intended application of the SED system. If the goal is to precisely detect sound event boundaries for a given set of target events, it is recommended to use a higher $p_{local}$ value. Conversely, if the application prioritizes minimizing false positives, such as in continuous environmental monitoring or safety-critical detection scenarios (e.g., false alarms in smart home or surveillance systems), a lower $p_{local}$ may be more favorable.

Table 14 reports ablation results for different model sizes (large, base, and small), and the base model trained from scratch without pretrained weights. The results show that larger models yield only a slight improvement in performance metrics. However, there is a notable drop when the model is trained from scratch, highlighting the importance of large-scale pretraining for achieving strong performance.

![](images/29d2df87157cbb598ee10d0373e5e6903d1e591b97e8518fc1b145495f3c57d5.webp)  
Figure 12 Effect of local-activity sampling. $p_{local}$ trades off local vs. global activity, with $p_{local} = 0.7$ giving the best balance between PSDS $_{T}$, PSDS $_{A}$, and AUROC.

## 6 Summary

We have presented $PE_{AV}$, a family of audio-video-text encoders trained with contrastive objectives that jointly align information across all modalities at scale. Our audiovisual data engine expands data scale and diversity, and produces high-quality synthetic captions that outperform weak audio captioners while being complementary to real captions. Using this large-scale and diverse data, we scaled the contrastive objective to ten cross-modal pairs, yielding unified audio-video-text representations for perception. Our resulting unified embeddings achieved state-of-the-art zero-shot performance on a broad suite of benchmarks. Our audio encoder shows broad coverage across sound, speech, and music domains. Given the strong performance of $PE_{AV}$, we hope that the community builds upon it as a foundation for future work in omni-modal perception and generation.

## 7 Acknowledgement

We would like to thank Yi-Chiao Wu, Andros Tjandra, Bowen Shi, Dangna Li, Peng-Jen Chen, Robin San Roman, Helin Wang, Carleigh Wood, Andrew Westbury, Vanessa Stark, George Orlin, Anushka Sagar, Vivian Lee, Josh Terry, Helen Klein, Mallika Malhotra, Ty Toledano, Cynthia Gao, Ana Laraia, Mitesh Kumar Singh, John Hoffmann, Andrea Madotto, Muhammad Maaz, Shuming Hu, Daniel Bolya, Vincent Cho, Jianwei Yang, Rafael Valle, Manohar Paluri, Parth Malani, Natacha Supper, Amit Gala, Kyle Bendsen, for their inspiring discussions and timely support throughout this work.

## Appendix

## A Overview

The Appendix is organized as follows. We first discuss the related work in §B. Then we provide the details of building PE-AV's audiovisual data engine and the stage-1 and stage-2 prompts used for generating synthetic captions in §C. Next, in §D, we provide additional implementation details of PE-AV including the full hyperparameter setup, training recipe (§D.1), and an efficient implementation (§D.2) to expand sigmoid contrastive loss for audio-video-text training. We also provide more details for our evaluation protocol to ensure reproducibility in §D.3. Finally, we present additional experiments in §E.

## B Related Work

Learning visual, acoustic, and textual representations has become central to building multimodal foundation models for perception. By aligning images, video, audio, and language in a shared embedding space, contrastive vision-language and audio-language encoders enable strong zero-shot performance across diverse benchmarks: zero-shot audio retrieval on AudioCaps $[27, 94, 96]$, zero-shot image classification on ImageNet $[23]$, and zero-shot text-to-video retrieval $[42, 73, 79]$ on MSR-VTT $[101]$. Furthermore, these encoders now serve as critical perception front-ends for multi-modal large language models (MLLMs) $[5, 6, 57, 60, 69, 85, 102]$.

Vision-Language Representation Learning. Vision-language contrastive pretraining was established by early works such as Virtex $[24]$, ICMLM $[77]$, and ConVIRT $[109]$, and later scaled up by CLIP $[42, 73]$ and ALIGN $[43]$ on significantly larger datasets and models.

Subsequently, a series of open-weight contrastive models $[30, 52, 79, 84, 100, 108]$ have been developed to enhance CLIP's performance and robustness. Notably, SigLIP $[108]$ replaces softmax with a sigmoid objective, and FLIP $[54]$ employs masking to accelerate training. Additionally, researchers have explored incorporating auxiliary objectives, such self-supervised losses $[44, 63, 64]$ and captioning losses $[86, 92, 106]$. In the data part, a series of works $[30, 31, 79, 100]$ have studied large-scale sourcing and filtering of web data. These efforts aim to boost model performance by scaling high-quality data through efficient data curation strategies. To further improve alignment and reduce noise in web-crawled data, several works $[29, 50, 65, 99]$ explore re-captioning training images using MLLMs or VLMs. This strategy seeks to enhance text quality, thereby strengthening the robustness of the learned representations.

Recently, Perception Encoder (PE) [8] modernizes CLIP-style training and, with the Perception Language Model (PLM) [22] as a video data engine, scales image-video-language pretraining. Building upon PE and PLM, in this work, we further extend PE to build $\mathrm{PE}_{\mathrm{AV}}$, an audio-video-text encoder by incorporating the audio modality through model and data scaling with an audio-video data engine.

Audio/Speech Representation Learning. Self-supervised learning (SSL) has become a dominant approach for audio representation learning, leveraging large amounts of unlabeled data. Notable models for speech representation include wav2vec 2.0 [3], HuBERT [38], and WavLM [15]. SSAST [34], Audio-MAE [39], data2vec [4], and BEATs [16] were developed for general audio. Moreover, MERT [55] and MuQ [112] have advanced music-domain audio representations. Recent advancements aim to learn audio representations at lower cost [19, 56] or across multiple domains within a single model [12]. However, these methods are limited to single-modality learning and do not use cross-modal information.

Recently, there has also been growing interest in leveraging paired audio-text data to better align audio and text modalities. Inspired by the success of CLIP in vision-language learning, CLAP $[27]$ introduced a contrastive language–audio pre-training objective; subsequent work such as LAION-CLAP $[96]$, M2D-CLAP $[67]$, FLAP $[105]$, and AF-CLAP $[32]$ scaled this paradigm to more data, added SSL objectives, and incorporated synthetic captions, yielding stronger and more transferable audio encoders (including for LLMs).

Toward Unified Audio-Video-Text Encoders. To move beyond audio-only or audio-text alignment, several works exploit the video modality to learn audiovisual representations. CAV-MAE $[35]$ and MAViL $[40]$ use video as complementary supervision and show strong results on classification and cross-modal retrieval. More recent “hub-style” approaches such as ImageBind $[33]$, LanguageBind $[111]$, and InternVid 2 $[94]$ connect multiple modalities via a single anchor (image or language), but still suffer from scale mismatches between modality-pair datasets, which can hurt less-represented modalities, especially non-speech audio. In contrast, $PE_{AV}$ focuses on large-scale, language-guided audiovisual representation learning by utilizing a robust audio-video data engine. This enables broader coverage of contrastive objectives, facilitating the learning of more robust audiovisual and text representations.

Sound Event Detection. Traditional SED systems operate under a closed-vocabulary setting, targeting a predefined and limited set of sound classes, where each class is assigned a binary label at every time frame $[62]$. The performance of SED models has improved considerably on small-scale datasets centered on domestic environments $[41, 80, 89]$. More recently, self-supervised learning (SSL) and large-scale pretraining of audio spectrogram transformers have dramatically advanced SED capabilities, enabling the detection of diverse and complex acoustic scenes across hundreds of sound categories $[53, 78]$. These developments mark a significant shift from traditional, closed-vocabulary SED to flexible, open-vocabulary paradigms $[36, 98]$, which aim to identify the temporal boundaries of any sound event described by natural language.

## C Audio-Video Data Engine

In the following, we provide details of the prompts and examples for the stage-1 and stage-2 pipelines used to generate audio, video, and audiovisual captions using the audio-video data engine.

### C.1 Stage-1 Prompts

The stage-1 prompt used in the data engine is as follows. We leverage CoNeTTe [49] and ENCLAP [47], as well as an internal video captioner.

## LLM Prompts for Visual Captions

Create primarily visual captions that focus on what can be seen in the video. Video captions are your reliable source - ALWAYS create a caption from them, even if audio doesn't match. Handle repetitive video descriptions by summarizing while preserving all unique details. Audio can optionally enhance but should never drive the caption. Remember: (1) NEVER output an empty caption (2) ALWAYS create a caption from video content (3) If audio doesn't match, use only video details

## Video Caption Principles

\- Primary Source: ALWAYS use video captions

\- Detail Preservation: Keep all distinct visual elements

\- Redundancy: Clean up repetitive descriptions

\- Flow: Create natural, coherent sentences

## Required Output

• Video summary (clean, non-repetitive)

• Audio context (if used)

\- Visual-focused caption between <BOS> and <EOS>

\- Explanation of choices

## Example 1

Input: INPUT FOR AUDIO-VISUAL:

\- VIDEO CAPTIONS:

\- A professional surfer in a black wetsuit performs an aerial maneuver on a bright red surfboard against massive white waves.

\- An experienced surfer wearing dark gear rides along the crest of a towering ocean wave on their red board.

\- A skilled surfer executes a 360-degree turn while surfing on crystal clear blue waters.

\- AUDIO CAPTIONS (WITH CONFIDENCE LABELS):

\- The thunderous crash of ocean waves fills the air. [confidence: HIGH\_CONF]

\- Cat and dog meowing. [confidence: LOW\_CONF]

Main Goal: Create a primarily visual caption that focuses on what can be seen in the video. Video Caption Handling:

\- Video captions are your primary and reliable source - ALWAYS use them

\- Preserve all distinct visual details (colors, actions, numbers, descriptions)

\- If video captions are repetitive, summarize while keeping all unique details

\- Combine multiple video perspectives into natural-flowing sentences

## Audio Caption Handling (Optional):

\- Audio is strictly optional - visual details should stand alone

\- Only consider HIGH\_CONF audio that directly matches video content

\- When using audio, add it at the end of the caption without disrupting visual flow

## Output:

\- Video summary: A professional surfer in a black wetsuit performs aerial maneuvers and a 360-degree turn on a bright red surfboard, riding along the crest of towering white waves in crystal clear blue waters.

\- Audio summary: Wave sounds [HIGH\_CONF] align with visible wave activity.

\- Merged caption: <BOS> A professional surfer in a black wetsuit executes impressive aerial maneuvers and a 360-degree turn on their bright red surfboard, riding along the crest of towering white waves in crystal clear blue waters. <EOS>

\- Explanation: Focused on rich visual details (wetsuit color, specific moves, board color, wave description). Though wave sounds matched, kept focus on visual elements.

## LLM Prompts for Rewriting Audio Captions

Your task is to generate an audio-focused caption from model-generated video and audio captions for the same audio-visual input. All video captions are equally likely to be correct. Audio captions are generated using only audio, and different objects can produce similar sounds (e.g., machine low hum can be confused with crickets, lawn mower cutting grass may sound similar to engine whirring). Sometimes the video and audio may not correspond to each other as the recorded object may be far away. Consider if the described sounds are plausible given the video context. Each audio caption has a confidence label: LOW\_CONF, MED\_CONF, or HIGH\_CONF: This caption is likely incorrect; when only LOW\_CONF captions are present, use details that align with video. MED\_CONF: At least one sound in the caption is correct; others may be incorrect. Only use details aligned with the video. HIGH\_CONF: Generally reliable caption. Include all information with minor video-based adjustments. Prioritize over video caption if clear conflict. Your task is to merge the video and audio captions into a single caption, focusing on details determinable from audio. Summarize redundant captions before merging. If captions conflict, favor HIGH\_CONF audio after verifying plausibility. When only LOW\_CONF captions exist, try using common elements with video to create an audio-focused summary with general details.

## Steps

1. Summarize the video captions.

2. Identify the audio captions relevant to the video scene and summarize them (dropping irrelevant ones). Verify HIGH\_CONF details from given video context.

3. Merge the summarized captions into a single caption, focusing on plausible audio-based details, ignoring non-audio details like color.

Keep your answer succinct. Provide: (1) Summarized video caption.(2) Summarized audio caption. Include all plausible HIGH\_CONF details. (3) A final merged caption enclosed between <BOS> and <EOS>.

## Example 1

Input: INPUT FOR AUDIO-VISUAL:

\- VIDEO CAPTIONS:

\- A person surfing in the clear blue ocean in front of the large white waves.

\- A tan man is surfing in the middle of the vast ocean and it starts to wave in the ocean.

\- A surfer on a bright red surfboard rides in a towering wave, then jumps up and starts surfing.

\- AUDIO CAPTIONS (WITH CONFIDENCE LABELS):

\- The ocean waves can be heard. [confidence: HIGH\_CONF]

\- Men talking. [confidence: HIGH\_CONF]

## YOUR TASK:

\- Write an audio-focused summary caption.

\- Summarize redundant or incomplete captions, focusing on details determinable from audio alone, such as gender, species, or car model, while ignoring vision-specific details like colors.

\- If audio captions conflict, prioritize HIGH\_CONF captions and include details, even if they seem to conflict with video. Make adjustments only when video clearly suggests a more plausible sound source, as the audio source may be off-camera or far away.

\- Ignore LOW\_CONF.

\- Include MED\_CONF details that seem plausible given the video.

\- If no captions remain, create a short summary from the video. Output empty merged caption like <BOS><EOS> when caption cannot be created.

## Output:

\- Video summary: A tan man is surfing in the clear blue ocean with a bright red surfboard in front of large white waves.

\- Audio summary: Sounds of waves and men speaking are heard.

\- Merged caption: <BOS> A man is surfing in the ocean, riding large waves, accompanied by the sounds of waves and men speaking. <EOS>

\- Explanation: Combining 'ocean waves' from first audio caption and 'men talking' from second caption to summarize using both HIGH\_CONF. Added large waves and man details using video caption in the merged caption.

## LLM Prompts for Rewriting Audio-Video Captions

You are tasked with generating comprehensive audio-visual captions that effectively combine information from both modalities. You will receive model-generated video captions and audio captions, each audio caption having a confidence label: LOW\_CONF, MED\_CONF, or HIGH\_CONF.

## Key Guidelines

\- Video captions are generally reliable – ALWAYS use video information.

\- Audio captions are based on only audio, and different objects can produce similar sounds (e.g., lawn mower and car engine). For audio captions: (1) HIGH\_CONF: Include if there's any plausible connection to the video context. (2) MED\_CONF: Use only when clearly complementing video information. (3) LOW\_CONF: Ignore these captions.

\- When HIGH\_CONF audio seems unrelated to video: (1) Include both video and audio information. (2) Add note that they might not correspond.

\- Look for creative ways to interpret audio captions in the video context using generic terms.

\- Be generous in finding plausible connections between modalities by using broader categories. For example: (1) If audio mentions specific vehicles (car/truck) and video shows any vehicle - use generic terms like vehicle engine/sounds. (2) If audio describes water sounds and video shows any liquid - include it. (3) If audio mentions speaking/talking and video shows people - connect them.

## For each input, provide:

\- Video summary: Key visual elements and actions.

\- Audio summary: Relevant sounds and speech from HIGH\_CONF captions.

\- Merged caption: Natural combination of both modalities between <BOS> and <EOS>.

\- Brief explanation of your integration choices.

Remember: (1) NEVER output an empty caption. (2) ALWAYS include video information. (3) Be generous in finding plausible audio-video connections. (4) When using unrelated HIGH\_CONF audio, note the potential mismatch.

## Example 1

## INPUT FOR AUDIO-VISUAL CAPTIONING:

\- VIDEO CAPTIONS:

\- A drain on a tiled floor shows signs of clogging with debris.

\- The metallic drain cover is partially lifted, revealing dirty water inside.

\- The surrounding tiles appear stained and poorly maintained.

\- AUDIO CAPTIONS (WITH CONFIDENCE LABELS):

\- Water is splashing with a scraping sound. [confidence: HIGH\_CONF]

\- People are talking in a foreign language. [confidence: HIGH\_CONF]

## YOUR TASK:

\- Always create a comprehensive caption using the video information as primary source.

\- For audio captions:

\- Use HIGH\_CONF audio captions that seem plausible given the video context.

\- Include MED\_CONF details only when they clearly complement video information.

\- Ignore LOW\_CONF audio captions.

\- When video and HIGH\_CONF audio seem unrelated:

\- Include both video and audio information.

\- Note that they might not correspond to each other.

\- Never output an empty caption - always use at least the video information.

\- Be generous in finding plausible connections between audio and video.

## Output:

\- Video summary: A clogged metallic drain on a tiled floor shows debris and dirty water with a partially lifted cover.

\- Audio summary: Sounds of water splashing and scraping are heard.

\- Merged caption: <BOS> A clogged drain on a tiled floor contains dirty water, with splashing and scraping sounds as the water moves through the debris. <EOS>

\- Explanation: Combined visual details of the drain with relevant HIGH\_CONF audio of water and scraping sounds, ignoring unrelated audio about people talking.

### C.2 PLM-AV Training Details

In the warm-up phase we only train a MLP layer on 4M synthetic captions to project the audio-visual / audio embeddings to the same dimensions as LLM embeddings. In the mid-training phase, we fine-tune the entire model on a 30M synthetic captions previously described. In the final stage, we fine-tune on a curated mix of data focused on audio-visual QA, captioning, instrument recognition, sound tagging, and paralinguistic attributes. Our key goal is to have

<table><tr><td>Dataset</td><td>Ground Truth</td><td>PLM-AV (NPVP)</td><td>PLM-AV (caption)</td></tr><tr><td>Audiocaps</td><td>0.52</td><td>0.54</td><td>0.46</td></tr><tr><td>Clotho-V2</td><td>0.57</td><td>0.34</td><td>0.54</td></tr></table>

Table 15 Performance comparison with ground-truth capptions using CLAP scores from LAION-CLAP model on AudioCaps and Clotho-V2 datasets. We find that PLMAV produces high quality tags and captions even on the out-of-domain datasets.

a model that can produce an audio caption in natural language, or produce a list of sound events in Noun-Verb format. We additionally focus on improving the understanding of the acoustic environment. In Tab. 15, we show the performance of the PLM-AV models when measured on held-out Audiocaps [46] and Clotho-V2 [25] datasets. We use CLAP score from LAION [96] model to measure the quality of audio captions. We find that even in out-of-domain settings the model produces CLAP scores in same ball-park as ground-truth captions.

### C.3 Stage-2 Prompts

## Stage-2: PLM Prompts for Fine-Grained Video Caption

Create a fine-grained caption of a video using the provided metadata (if applicable), video caption, and frame captions.

Task: Extract key information from the captions and combine it into an alt text format using single phrase or set of phrases that includes all relevant details.

\- Review the metadata if (title and description) for general context, you can rely it for entity names but do not rely on it as the primary source of information for your caption.

\- Blend title / description with video caption and frame captions for the main storyline

\- Extract the most relevant and concise information.

\- Combine extracted information into a alt text format using short phrase or set of phrases with approximately 120 tokens, considering special characters like comma as part of the token count.

\- Prioritize including all key information over sentence structure or grammar.

\- Minimize the use of special characters and focus of key information.

## What to Avoid:

\- Avoid adding or inferring information not present in the original metadata and captions.

\- Avoid using complex sentence structures or prioritizing sentence flow.

Create a concise caption with the full details of the video based on the metadata, video caption, and frame captions.

## Stage-2: Final LLM Summarization Prompts for Stage-2 Video Captions

## Task:

You are provided with two types of captions for the same video:

1. Video-level captions: A high-level summary of the entire video.

2. Fine-grained captions: Detailed descriptions of specific events within the video.

## Goal:

Write a single, concise, and coherent summary that:

\- Clearly captures the main events of the video.

\- Preserves important actions, objects, and contextual information from both caption types.

\- Avoids unnecessary repetition of frame-by-frame details.

\- Resolves any inconsistencies by prioritizing the video-level caption, unless the fine-grained caption adds essential information.

\- Is written as a single sentence, not exceeding 72 words.

## Input Format:

\- Video-level captions: <stage1\_vcap>

\- Fine-grained captions: <plm\_vcap>

## Output:

A single-sentence summary describing the video.

## D Implementation Details

### D.1 Architecture and Training Setups

Model Architecture. We provide the detailed parameters of $PE_{AV}$ in Tab. 16. For the frame encoder, we utilize the pre-trained PE-L [8] ( $\sim$ 320M parameters) as the base frame encoder to capture spatial context, and employ a video encoder on top of it to encode temporal context. By default video frames are sampled under 30 frames-per-second (fps) from up to 30 seconds videos. Each frame is transformed into $336\times336$ resolution and then encoded into one CLS token via PE-L. To capture temporal context across frames, we stack 4 additional shallow Transformer layers (30M $\sim$ 180M parameters) as the video encoder on top of the frame encoder outputs. Note that we choose to freeze the frame encoder in $PE_{AV}$ to ensure comparable image-only performance as in PE-L.

For the audio modality, we pre-train a DAC-VAE with in-house audio data. We use it to encode raw audio into $25 \times 128$ -dimensional vectors for a 1-second audio clip (and $750 \times 128$ for a 30-second audio), which serve as input to $PE_{AV}$. For the random-projection quantization module in BEST-RQ, we first project DAC-VAE features to a 16-dimensional latent space and quantize these features with four codebooks, each consisting of 16384 codewords. The base audio encoder, $PE_{AV}B$, is composed of 16 Transformer layers with around 0.21B parameters, while the large variant, $PE_{AV}L$, contains 28 layers and 1.11B parameters. The small model $PE_{AV}S$ contains 12 layers and 0.09B parameters. We scale the hidden dimension proportionally to the number of layers with a factor of 64, and adjust the number of heads with a factor of 0.5.

To integrate audio and video features, we interpolate the video and audio token sequences to the same sequence length for alignment, then concatenate them along the channel dimension. This combined representation is fed into the audio-visual fusion module, which comprises 6 Transformer layers designed to incorporate both audio and video context within the video. The hidden dimension of the fusion tower also scales with the number of layers in the audio encoder, using a factor of 64. For the text encoder, to extend our support to transcript data which requires long context length, instead of using paired text encoder in PE-L, we use pre-trained ModernBERT with 28 layers to accommodate input texts up to 512 tokens. Based on early experiments, we use the 22nd-layer output, and we keep the text tower unfrozen during training.

We employ customized Transformer configurations as detailed in Tab. 16. For pooling, we add an attention pooling block in the last-layer of video, audio, and audio-video Transformer. Regarding positional embedding, we use 2D RoPE [83] for relative positional embeddings. We additionally add a 2D learnable absolute positional embeddings (abs) the same size as the model's input resolution for the frame encoder. Finally, for simplicity, we use an input mean and standard deviation of $(0.5, 0.5, 0.5)$.

<table><tr><td>Scale</td><td>Tower</td><td>Params</td><td>Width</td><td>Depth</td><td>MLP</td><td>Heads</td><td>CLIP Dim</td><td>Pooling</td><td>Positional Embedding</td><td>Resolution &amp; Context Len</td><td>Patch Size</td></tr><tr><td rowspan="5">S</td><td>Audio</td><td>0.09B</td><td>768</td><td>12</td><td>2048</td><td>6</td><td>1024</td><td>Attn Pool</td><td>RoPE</td><td>-</td><td>-</td></tr><tr><td>Frame (PE-L)</td><td>0.32B</td><td>1024</td><td>24</td><td>4096</td><td>16</td><td>-</td><td>Attn Pool</td><td>RoPE+Abs</td><td>336</td><td>14</td></tr><tr><td>Vision (Temporal)</td><td>0.03B</td><td>768</td><td>4</td><td>2048</td><td>6</td><td>1024</td><td>Attn Pool</td><td>RoPE</td><td>-</td><td>-</td></tr><tr><td>Audio-Video</td><td>0.05B</td><td>768</td><td>6</td><td>2048</td><td>6</td><td>1024</td><td>Attn Pool</td><td>RoPE</td><td>-</td><td>-</td></tr><tr><td>Text</td><td>0.39B</td><td>1024</td><td>28</td><td>5248</td><td>16</td><td>1024</td><td>First Token</td><td>RoPE</td><td>512</td><td>-</td></tr><tr><td rowspan="5">B</td><td>Audio</td><td>0.21B</td><td>1024</td><td>16</td><td>2752</td><td>8</td><td>1024</td><td>Attn Pool</td><td>RoPE</td><td>-</td><td>-</td></tr><tr><td>Frame (PE-L)</td><td>0.32B</td><td>1024</td><td>24</td><td>4096</td><td>16</td><td>-</td><td>Attn Pool</td><td>RoPE+Abs</td><td>336</td><td>14</td></tr><tr><td>Vision (Temporal)</td><td>0.06B</td><td>1024</td><td>4</td><td>2752</td><td>8</td><td>1024</td><td>Attn Pool</td><td>RoPE</td><td>-</td><td>-</td></tr><tr><td>Audio-Video</td><td>0.08B</td><td>1024</td><td>6</td><td>2752</td><td>8</td><td>1024</td><td>Attn Pool</td><td>RoPE</td><td>-</td><td>-</td></tr><tr><td>Text</td><td>0.39B</td><td>1024</td><td>28</td><td>5248</td><td>16</td><td>1024</td><td>First Token</td><td>RoPE</td><td>512</td><td>-</td></tr><tr><td rowspan="5">L</td><td>Audio</td><td>1.11B</td><td>1792</td><td>28</td><td>4800</td><td>14</td><td>1024</td><td>Attn Pool</td><td>RoPE</td><td>-</td><td>-</td></tr><tr><td>Frame (PE-L)</td><td>0.32B</td><td>1024</td><td>24</td><td>4096</td><td>16</td><td>-</td><td>Attn Pool</td><td>RoPE+Abs</td><td>336</td><td>14</td></tr><tr><td>Vision (Temporal)</td><td>0.18B</td><td>1792</td><td>4</td><td>4800</td><td>14</td><td>1024</td><td>Attn Pool</td><td>RoPE</td><td>-</td><td>-</td></tr><tr><td>Audio-Video</td><td>0.25B</td><td>1792</td><td>6</td><td>4800</td><td>14</td><td>1024</td><td>Attn Pool</td><td>RoPE</td><td>-</td><td>-</td></tr><tr><td>Text</td><td>0.39B</td><td>1024</td><td>28</td><td>5248</td><td>16</td><td>1024</td><td>First Token</td><td>RoPE</td><td>512</td><td>-</td></tr></table>

Table 16 PE $_{AV}$ Model Configurations.

### D.2 Efficient Scaling of Contrastive Pairs

Fig. 13 sketches our efficient implementation for contrastive loss scaling. The default strategy performs two all\_gather operations for every loss pair, so with P pairs the step performs 2P collectives. As node count grows, the all gather operations dominate runtime.

In our efficient implementation, we reduce the number of all gather calls to two irrespective of the number of loss pairs involved. We stack the first and second arguments of all P pairs along the batch dimension. We then issue a single all\_gather over the stacked tensors to collect all modalities, and then split the result using recorded batch sizes before evaluating each loss.

![](images/2d40f36badfcdbbb611a7b9289b6711baf0aa9644647f79b2684b8fdb54f67c1.webp)  
Figure 13 Efficient implementation for SigLIP scaling. Left: Naïve computation involves two all\_gather calls per loss pair which makes it hard to scale as the number of loss terms increase. Right: Our approach concatenates the first terms across all pairs along the batch axis (and likewise for the second terms), performs a single all\_gather independent of the number of pairs, then splits by batch sizes before computing losses. This reduces collectives and improves throughput; in our setup (4 pairs, 8 nodes) we observe \~40–50% speedup.

Batch-wise concat/split is far cheaper than multiple cross-node collectives, yielding fewer synchronizations and better bandwidth utilization; in practice (4 pairs, 8 nodes) this reduces step time by approximately 40–50%.  
Training Recipe As discussed in §2 in the Main text, the training of $PE_{AV}$ involves two stages: 1) audio-video pre-training; 2) video and speech fine-tuning. These two stages work together to develop a robust and effective $PE_{AV}$ model. We first provide the complete training recipes for 1) audio-video pre-training in Tab. 17 and 2) video and speech fine-tuning in Tab. 18.  
Table 17 Detailed Pre-training Setup.

<table><tr><td>config</td><td>values</td><td>config</td><td>values</td><td>config</td><td>values</td></tr><tr><td>optimizer</td><td>AdamW</td><td>optimizer</td><td>AdamW</td><td>optimizer</td><td>AdamW</td></tr><tr><td> $\beta_1, \beta_2$ </td><td>(0.9, 0.999)</td><td> $\beta_1, \beta_2$ </td><td>(0.9, 0.999)</td><td> $\beta_1, \beta_2$ </td><td>(0.9, 0.999)</td></tr><tr><td>weight decay</td><td>0.0</td><td>weight decay</td><td>0.0</td><td>weight decay</td><td>0.0</td></tr><tr><td>learning rate</td><td>1e-4</td><td>learning rate</td><td>1e-4</td><td>learning rate</td><td>1e-4</td></tr><tr><td>batch size</td><td>3024</td><td>batch size</td><td>1344</td><td>batch size</td><td>800</td></tr><tr><td>warm-up steps</td><td>500</td><td>warm-up steps</td><td>500</td><td>warm-up steps</td><td>500</td></tr><tr><td>training steps</td><td>250K</td><td>training steps</td><td>50K</td><td>training steps</td><td>100K</td></tr><tr><td>data quantity</td><td>92M</td><td>data quantity</td><td>32M(stage2) + 92M(stage1)</td><td>data quantity</td><td>92M</td></tr><tr><td>samples seen</td><td>750M</td><td>samples seen</td><td>67M</td><td>samples seen</td><td>80M</td></tr></table>

Table 18 Detailed Fine-tuning Setup.  
Table 19 Detailed Ablation Setup.

### D.3 Zero-Shot Classification and Retrieval

Zero-Shot Evaluation on Images and Videos. We use CLIPBench $^{2}$ for zero-shot classification and retrieval benchmarking. The benchmark datasets and splits are obtained from the original dataset websites or HuggingFace. We extend zero-shot classification and retrieval in CLIPBench to include additional audio and video datasets such as AudioCaps, MSR-VTT, and Kinetics. We release our model checkpoints, evaluation code, and scripts for reproducibility.

Prompt Design. For zero-shot video-text retrieval, we rely solely on the original captions without any additional prompts. In contrast, for zero-shot classification, we utilize task-specific prompts graciously provided by the InternVL $[20]$ authors. All additional dataset-specific prompts are released for reproducibility. For example, we employ specific prompts for zero-shot video classification on Kinetics datasets (e.g., K400, K600, K700).

a photo of {c}. a photo of a person {c}. a photo of a person using {c}. a photo of a person doing {c}. a photo of a person during {c}. a photo of a person performing {c}. a photo of a person practicing {c}. a video of {c}. a video of a person {c}. a video of a person using {c}. a video of a person doing {c}. a video of a person during {c}. a video of a person performing {c}. a video of a person practicing {c}. a example of {c}. a example of a person {c}. a example of a person using {c}. a example of a person doing {c}. a example of a person during {c}. a example of a person performing {c}. a example of a person practicing {c}. a demonstration of {c}. a demonstration of a person {c}. a demonstration of a person using {c}. a demonstration of a person doing {c}. a demonstration of a person during {c}. a demonstration of a person performing {c}. a demonstration of a person practicing {c}.

Evaluation Method. For all the zero-shot evaluation, we follow $[20]$ in using retrieval reweighting (DSL) to apply normalization over the softmax score distribution to the similarities used for retrieval:

$$
\text {   sims   } = \text {   sims   } * \text {   softmax   (sims,   dim = 0)   }\tag{5}
$$

This slightly improves retrieval for most models, so we do it for all models we evaluate for fairness. Notably, we were able to reproduce the reported numbers for most papers with these techniques, but for cases where we could not, we default to the reported number.

For all retrieval tasks, we use dual-softmax $[21]$ for both our models and other baselines. Empirically, we find that sharpening the final logits by a factor of 10 improves downstream performance. This adjustment aligns with the intuition that the model was trained with a scaled logit space to classify paired samples effectively. We also ignore the bias term, as it does not affect relative rankings and softmax is invariant to additive shifts.

## E Additional Experimental Results

In this section, we provide the complete benchmark results for the data ablation in Tab. 20 (data engine), Tab. 7 (real vs synthetic data), and Tab. 22 (data scaling). The complete model scaling results are shown in Tab. 23 and for contrastive loss in Tab. 24.

Additionally, we include additional ablation studies on (1) choice of the text encoder; (2) impact of video frame rate; and (3) BEST-RQ loss in audio encoder training. Moreover, we provide extensive retrieval results of Tab. 2-3, and joint-modal results of Tab. 4 in the main paper.

<table><tr><td rowspan="3">Caption Type</td><td colspan="4">Sound-Retrieval</td><td colspan="4">Sound-Classification</td><td colspan="4">Speech-Classification</td><td colspan="3">Video-Retrieval</td><td colspan="3">Video-Classification</td></tr><tr><td colspan="2">AudioCaps</td><td>VALOR</td><td>Internal</td><td colspan="2">VGGSound</td><td>GTzan</td><td>Cremad</td><td>CV-13</td><td colspan="3">D-SUPERB</td><td>VTT</td><td>MSVD</td><td>ANet</td><td>K400</td><td>K700</td><td>HMDB</td></tr><tr><td>T→A</td><td>A→V</td><td>T→AV</td><td>A→V</td><td>A→T</td><td>AV→T</td><td>A→T</td><td>A→T</td><td>accent</td><td>lid</td><td>emo</td><td>vocal</td><td>T→V</td><td>T→V</td><td>T→V</td><td>V→T</td><td>V→T</td><td>V→T</td></tr><tr><td>EnCLAP</td><td>23.7</td><td>30.8</td><td>56.8</td><td>24.0</td><td>20.3</td><td>19.8</td><td>50.5</td><td>35.9</td><td>10.9</td><td>24.0</td><td>40.0</td><td>57.1</td><td>31.3</td><td>47.1</td><td>55.1</td><td>49.1</td><td>38.0</td><td>44.7</td></tr><tr><td>CoNeTTE</td><td>26.8</td><td>36.1</td><td>59.6</td><td>24.4</td><td>25.2</td><td>29.3</td><td>55.6</td><td>28.8</td><td>12.2</td><td>21.5</td><td>30.8</td><td>67.4</td><td>31.1</td><td>49.2</td><td>56.8</td><td>49.5</td><td>38.7</td><td>46.4</td></tr><tr><td>Stage-1</td><td>30.3</td><td>31.6</td><td>62.1</td><td>22.6</td><td>28.4</td><td>39.3</td><td>57.2</td><td>38.4</td><td>15.1</td><td>21.5</td><td>32.1</td><td>61.3</td><td>36.2</td><td>53.7</td><td>56.8</td><td>56.6</td><td>44.9</td><td>49.1</td></tr><tr><td>Stage-2</td><td>32.2</td><td>32.0</td><td>64.6</td><td>25.2</td><td>29.7</td><td>44.3</td><td>59.8</td><td>32.8</td><td>16.8</td><td>30.0</td><td>34.2</td><td>73.6</td><td>36.2</td><td>53.9</td><td>57.7</td><td>55.8</td><td>45.3</td><td>51.1</td></tr></table>

Table 20 Data Engine. Compared to off-the-shelf captioners (EnCLAP [47] and CoNeTTE [49]), the proposed data engine significantly improves the data quality by taking into account video context and confidence score.

<table><tr><td rowspan="3">Real Data</td><td rowspan="3">Syn. Data</td><td colspan="4">Sound-Retrieval</td><td colspan="4">Sound-Classification</td><td colspan="4">Speech-Classification</td><td colspan="3">Video-Retrieval</td><td colspan="3">Video-Classification</td></tr><tr><td colspan="2">AudioCaps</td><td>VALOR</td><td>Internal</td><td colspan="2">VGGSound</td><td>GTzan</td><td>Cremad</td><td>CV-13</td><td colspan="3">D-SUPERB</td><td>VTT</td><td>MSVD</td><td>ANet</td><td>K400</td><td>K700</td><td>HMDB</td></tr><tr><td>T→A</td><td>A→V</td><td>T→AV</td><td>A→V</td><td>A→T</td><td>AV→T</td><td>A→T</td><td>A→T</td><td>accent</td><td>lid</td><td>emo</td><td>vocal</td><td>T→V</td><td>T→V</td><td>T→V</td><td>V→T</td><td>V→T</td><td>V→T</td></tr><tr><td>0x</td><td>1x</td><td>26.1</td><td>39.1</td><td>58.4</td><td>31.0</td><td>30.2</td><td>44.3</td><td>60.7</td><td>28.2</td><td>18.1</td><td>37.5</td><td>15.0</td><td>69.7</td><td>32.7</td><td>47.1</td><td>55.4</td><td>68.4</td><td>57.2</td><td>55.4</td></tr><tr><td>1x</td><td>0x</td><td>16.4</td><td>28.1</td><td>0.0</td><td>1.7</td><td>18.3</td><td>25.5</td><td>58.4</td><td>31.1</td><td>11.3</td><td>20.5</td><td>27.9</td><td>54.6</td><td>0.1</td><td>0.3</td><td>0.0</td><td>0.3</td><td>0.1</td><td>1.4</td></tr><tr><td>1x</td><td>1x</td><td>27.1</td><td>34.9</td><td>53.7</td><td>14.4</td><td>27.3</td><td>41.3</td><td>65.1</td><td>28.8</td><td>18.5</td><td>36.0</td><td>25.4</td><td>64.9</td><td>29.8</td><td>46.7</td><td>42.3</td><td>63.7</td><td>51.4</td><td>52.8</td></tr><tr><td>1x</td><td>10x</td><td>32.5</td><td>44.3</td><td>63.2</td><td>25.2</td><td>31.9</td><td>44.8</td><td>62.0</td><td>30.7</td><td>23.5</td><td>46.0</td><td>37.5</td><td>74.2</td><td>32.8</td><td>47.8</td><td>53.8</td><td>66.4</td><td>54.9</td><td>58.2</td></tr><tr><td>1x</td><td>20x</td><td>30.6</td><td>42.9</td><td>63.7</td><td>26.5</td><td>31.2</td><td>44.4</td><td>63.0</td><td>31.3</td><td>16.8</td><td>43.0</td><td>23.8</td><td>77.1</td><td>33.5</td><td>47.2</td><td>56.1</td><td>63.6</td><td>52.6</td><td>51.5</td></tr><tr><td>1x</td><td>30x</td><td>30.8</td><td>43.6</td><td>60.5</td><td>29.0</td><td>30.4</td><td>43.1</td><td>58.9</td><td>30.2</td><td>23.1</td><td>51.0</td><td>30.4</td><td>75.6</td><td>33.8</td><td>46.9</td><td>55.1</td><td>61.7</td><td>50.3</td><td>51.3</td></tr></table>

Table 21 Comparing different mixing ratios of real and synthetic caption data. Mixing both data types outperforms using only real or synthetic data. Higher synthetic ratios (till 1:10) further boost performance by improving diversity.

Text encoder. In Tab. 25, we present an ablation of different choices of text encoders for $\mathrm{PE}_{\mathrm{AV}}$ with PE-L as the default visual encoder. We compare the performance of ModernBERT [95] with the original paired CLIP text encoder from PE-L [8]. After audio-video-text pre-training, we observe that the original PE-L text encoder performs better on video-centric tasks such as VTT [101] and Kinetics [45]. However, its performance lags on out-of-visual-domain concepts, such as audio events, in audio-focused tasks like text-to-audio retrieval in AudioCaps [46], and LID, emotion, vocal classification in Dynamic-SUPERB [107], where ModernBERT excels. Additionally, the PE-L text encoder supports a shorter context length (32 tokens) compared to ModernBERT (512 tokens). Therefore, we choose the pre-trained ModernBERT as our default text encoder. After the later fine-tuning phase, $PE_{AV}$ catches up and outperforms the original PE models as shown in Tab. 3 in the main paper.

<table><tr><td rowspan="3">Data Scale</td><td colspan="4">Sound-Retrieval</td><td colspan="4">Sound-Classification</td><td colspan="4">Speech-Classification</td><td colspan="3">Video-Retrieval</td><td colspan="3">Video-Classification</td></tr><tr><td colspan="2">AudioCaps</td><td>VALOR</td><td>Internal</td><td colspan="2">VGGSound</td><td>GTzan</td><td>Cremad</td><td>CV-13</td><td colspan="3">D-SUPERB</td><td>VTT</td><td>MSVD</td><td>ANet</td><td>K400</td><td>K700</td><td>HMDB</td></tr><tr><td>T→A</td><td>A→V</td><td>T→AV</td><td>A→V</td><td>A→T</td><td>AV→T</td><td>A→T</td><td>A→T</td><td>accent</td><td>lid</td><td>emo</td><td>vocal</td><td>T→V</td><td>T→V</td><td>T→V</td><td>V→T</td><td>V→T</td><td>V→T</td></tr><tr><td> $\mathcal{O}(2M)$ </td><td>27.0</td><td>38.1</td><td>57.8</td><td>18.1</td><td>27.4</td><td>40.4</td><td>60.2</td><td>30.6</td><td>20.2</td><td>36.0</td><td>32.9</td><td>66.3</td><td>32.8</td><td>47.6</td><td>50.4</td><td>48.0</td><td>36.9</td><td>41.6</td></tr><tr><td> $\mathcal{O}(4M)$ </td><td>29.6</td><td>46.1</td><td>64.6</td><td>22.1</td><td>30.1</td><td>43.4</td><td>63.9</td><td>28.6</td><td>17.2</td><td>41.5</td><td>25.8</td><td>66.4</td><td>34.9</td><td>51.6</td><td>53.1</td><td>51.5</td><td>40.5</td><td>51.7</td></tr><tr><td> $\mathcal{O}(8M)$ </td><td>31.3</td><td>44.8</td><td>65.2</td><td>23.9</td><td>32.0</td><td>44.7</td><td>61.8</td><td>29.9</td><td>18.9</td><td>39.5</td><td>39.2</td><td>73.9</td><td>34.5</td><td>52.8</td><td>55.5</td><td>54.0</td><td>42.8</td><td>48.8</td></tr><tr><td> $\mathcal{O}(16M)$ </td><td>32.1</td><td>48.7</td><td>65.9</td><td>24.1</td><td>33.1</td><td>45.2</td><td>62.1</td><td>26.1</td><td>19.3</td><td>41.0</td><td>35.4</td><td>74.4</td><td>36.2</td><td>54.0</td><td>56.5</td><td>54.2</td><td>43.0</td><td>50.3</td></tr><tr><td> $\mathcal{O}(32M)$ </td><td>32.8</td><td>50.6</td><td>67.5</td><td>23.7</td><td>32.9</td><td>45.4</td><td>62.0</td><td>27.9</td><td>18.1</td><td>39.0</td><td>30.4</td><td>76.5</td><td>35.6</td><td>53.7</td><td>56.5</td><td>55.8</td><td>43.7</td><td>51.9</td></tr><tr><td> $\mathcal{O}(64M)$ </td><td>33.6</td><td>47.0</td><td>67.0</td><td>26.2</td><td>34.3</td><td>46.2</td><td>63.8</td><td>33.3</td><td>16.0</td><td>43.0</td><td>24.2</td><td>71.8</td><td>35.6</td><td>53.7</td><td>57.7</td><td>55.1</td><td>43.9</td><td>50.7</td></tr></table>

Table 22 Comparing performance as synthetic-caption data scale increases. Performance increases with synthetic-caption data scale (peaking at 64M), underscoring the value of diverse set of audio-visual-text data.

<table><tr><td rowspan="3">A-layers</td><td rowspan="3">A-params</td><td rowspan="3">V-params</td><td colspan="4">Sound-Retrieval</td><td colspan="4">Sound-Classification</td><td colspan="4">Speech-Classification</td><td colspan="3">Video-Retrieval</td><td colspan="3">Video-Classification</td></tr><tr><td colspan="2">AudioCaps</td><td>VALOR</td><td>Internal</td><td colspan="2">VGGSound</td><td>GTzan</td><td>Cremad</td><td>CV-13</td><td colspan="3">D-SUPERB</td><td>VTT</td><td>MSVD</td><td>ANet</td><td>K400</td><td>K700</td><td>HMDB</td></tr><tr><td>T→A</td><td>A→V</td><td>T→AV</td><td>A→V</td><td>A→T</td><td>AV→T</td><td>A→T</td><td>A→T</td><td>accent</td><td>lid</td><td>emo</td><td>vocal</td><td>T→V</td><td>T→V</td><td>T→V</td><td>V→T</td><td>V→T</td><td>V→T</td></tr><tr><td>8</td><td>0.03B</td><td>0.34B</td><td>29.5</td><td>38.3</td><td>67.1</td><td>16.6</td><td>28.7</td><td>45.0</td><td>58.0</td><td>28.4</td><td>19.3</td><td>32.0</td><td>26.7</td><td>70.7</td><td>35.8</td><td>54.1</td><td>54.9</td><td>55.3</td><td>44.1</td><td>51.2</td></tr><tr><td>12</td><td>0.09B</td><td>0.35B</td><td>32.0</td><td>46.0</td><td>67.8</td><td>23.1</td><td>31.4</td><td>45.4</td><td>63.1</td><td>27.9</td><td>21.9</td><td>38.0</td><td>35.4</td><td>72.2</td><td>36.6</td><td>54.0</td><td>56.3</td><td>55.7</td><td>44.5</td><td>51.6</td></tr><tr><td>16</td><td>0.21B</td><td>0.38B</td><td>33.2</td><td>48.4</td><td>68.1</td><td>25.6</td><td>33.3</td><td>45.4</td><td>61.8</td><td>32.0</td><td>19.3</td><td>41.0</td><td>32.9</td><td>73.5</td><td>36.6</td><td>53.7</td><td>56.3</td><td>55.2</td><td>43.6</td><td>48.9</td></tr><tr><td>20</td><td>0.41B</td><td>0.42B</td><td>34.4</td><td>57.2</td><td>67.9</td><td>27.3</td><td>33.6</td><td>46.2</td><td>62.8</td><td>35.9</td><td>21.9</td><td>44.0</td><td>31.7</td><td>74.0</td><td>37.3</td><td>53.2</td><td>56.7</td><td>56.0</td><td>44.6</td><td>52.4</td></tr><tr><td>24</td><td>0.70B</td><td>0.45B</td><td>34.4</td><td>53.4</td><td>66.9</td><td>24.4</td><td>33.2</td><td>45.7</td><td>62.6</td><td>30.1</td><td>22.7</td><td>38.0</td><td>35.8</td><td>76.9</td><td>35.2</td><td>53.3</td><td>55.7</td><td>54.4</td><td>43.7</td><td>50.1</td></tr><tr><td>28</td><td>1.11B</td><td>0.50B</td><td>34.3</td><td>56.7</td><td>66.6</td><td>24.7</td><td>34.2</td><td>44.9</td><td>65.0</td><td>32.7</td><td>16.0</td><td>34.0</td><td>32.5</td><td>78.1</td><td>35.5</td><td>53.3</td><td>56.7</td><td>53.3</td><td>43.0</td><td>49.0</td></tr></table>

Table 23 Scaling the audio encoder. Scaling from 0.03B to 1.11B parameters shows consistent performance gains with depth. The observed saturation around 20 layers is likely due to limited training steps and data in the ablation setup.

<table><tr><td rowspan="3">Loss</td><td rowspan="3">A-V</td><td rowspan="3">A-AT</td><td rowspan="3">A-VT</td><td rowspan="3">V-AT</td><td rowspan="3">V-VT</td><td rowspan="3">V-AVT</td><td rowspan="3">AV-AVT</td><td colspan="4">Sound-Retrieval</td><td colspan="4">Sound-Classification</td><td colspan="4">Speech-Classification</td><td colspan="3">Video-Retrieval</td><td colspan="3">Video-Classification</td></tr><tr><td colspan="2">AudioCaps</td><td colspan="2">VALOR Internal</td><td colspan="2">VGGSound</td><td>GTzan</td><td>Cremad</td><td colspan="2">CV-13</td><td colspan="2">D-SUPERB</td><td>VTT</td><td>MSVD</td><td>ANet</td><td>K400</td><td>K700</td><td>HMDB</td></tr><tr><td>T→A</td><td>A→V</td><td>T→AV</td><td>A→V</td><td>A→T</td><td>AV→T</td><td>A→T</td><td>A→T</td><td>accent</td><td>lid</td><td>emo</td><td>vocal</td><td>T→V</td><td>T→V</td><td>T→V</td><td>V→T</td><td>V→T</td><td>V→T</td></tr><tr><td>SigLIP</td><td>-</td><td>√</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>31.9</td><td>0.1</td><td>0.0</td><td>0.0</td><td>32.4</td><td>0.5</td><td>60.4</td><td>30.8</td><td>23.5</td><td>52.5</td><td>30.4</td><td>76.1</td><td>0.1</td><td>0.2</td><td>0.0</td><td>0.3</td><td>0.1</td><td>2.2</td></tr><tr><td>SigLIP</td><td>-</td><td>√</td><td>-</td><td>-</td><td>-</td><td>√</td><td>-</td><td>32.2</td><td>0.1</td><td>0.1</td><td>0.0</td><td>31.2</td><td>0.3</td><td>62.2</td><td>27.3</td><td>20.6</td><td>33.0</td><td>32.5</td><td>71.4</td><td>27.2</td><td>44.5</td><td>55.5</td><td>42.2</td><td>33.0</td><td>40.8</td></tr><tr><td>SigLIP</td><td>-</td><td>√</td><td>-</td><td>-</td><td>√</td><td>-</td><td>-</td><td>33.0</td><td>0.0</td><td>47.1</td><td>0.1</td><td>31.9</td><td>0.3</td><td>56.6</td><td>30.6</td><td>18.1</td><td>36.0</td><td>32.1</td><td>71.8</td><td>26.1</td><td>42.5</td><td>53.0</td><td>41.8</td><td>31.3</td><td>42.1</td></tr><tr><td>SigLIP</td><td>√</td><td>√</td><td>-</td><td>-</td><td>√</td><td>-</td><td>-</td><td>31.9</td><td>45.6</td><td>47.5</td><td>24.7</td><td>30.6</td><td>0.4</td><td>53.3</td><td>25.2</td><td>21.9</td><td>38.5</td><td>32.1</td><td>70.0</td><td>27.3</td><td>44.2</td><td>47.0</td><td>39.7</td><td>30.1</td><td>36.4</td></tr><tr><td>SigLIP</td><td>√</td><td>√</td><td>-</td><td>√</td><td>√</td><td>-</td><td>√</td><td>31.4</td><td>49.5</td><td>66.3</td><td>25.1</td><td>32.5</td><td>45.1</td><td>61.0</td><td>26.2</td><td>18.1</td><td>43.5</td><td>32.5</td><td>76.5</td><td>34.5</td><td>53.9</td><td>56.7</td><td>55.8</td><td>43.8</td><td>49.7</td></tr><tr><td>SigLIP</td><td>√</td><td>√</td><td>√</td><td>√</td><td>√</td><td>√</td><td>√</td><td>32.9</td><td>45.7</td><td>68.3</td><td>21.8</td><td>33.3</td><td>45.5</td><td>62.4</td><td>33.2</td><td>17.2</td><td>47.5</td><td>30.4</td><td>74.7</td><td>33.9</td><td>54.1</td><td>57.2</td><td>54.2</td><td>43.1</td><td>48.9</td></tr></table>

Table 24 Scaling the SigLIP objective. A: Audio, V: Video, AT: Audio text caption, VT: Video text caption. Expanding the contrastive objective to cover more modality pairs strengthens cross-modal alignment and improves zero-shot retrieval and classification. Audio-text-only training lags behind, while adding cross-modality pairs (e.g., V→AT, AV→VT) yields further gains. Performance peaks when the objective includes all eight pairs (bottom row).

<table><tr><td rowspan="3">Text Encoder</td><td colspan="4">Sound-Retrieval</td><td colspan="4">Sound-Classification</td><td colspan="4">Speech-Classification</td><td colspan="3">Video-Retrieval</td><td colspan="3">Video-Classification</td></tr><tr><td colspan="2">AudioCaps</td><td>VALOR</td><td>Internal</td><td colspan="2">VGGSound</td><td>GTzan</td><td>Cremad</td><td>CV-13</td><td colspan="3">D-SUPERB</td><td>VTT</td><td>MSVD</td><td>ANet</td><td>K400</td><td>K700</td><td>HMDB</td></tr><tr><td>T→A</td><td>A→V</td><td>T→AV</td><td>A→V</td><td>A→T</td><td>AV→T</td><td>A→T</td><td>A→T</td><td>accent</td><td>lid</td><td>emo</td><td>vocal</td><td>T→V</td><td>T→V</td><td>T→V</td><td>V→T</td><td>V→T</td><td>V→T</td></tr><tr><td>PE-Text</td><td>30.5</td><td>49.1</td><td>66.6</td><td>23.1</td><td>33.3</td><td>47.3</td><td>62.1</td><td>25.9</td><td>19.3</td><td>46.5</td><td>23.3</td><td>59.7</td><td>45.3</td><td>60.4</td><td>52.2</td><td>66.7</td><td>57.6</td><td>55.3</td></tr><tr><td>ModernBERT</td><td>34.1</td><td>49.0</td><td>66.5</td><td>25.3</td><td>34.1</td><td>46.1</td><td>63.0</td><td>29.5</td><td>18.1</td><td>47.0</td><td>37.9</td><td>74.2</td><td>36.2</td><td>53.3</td><td>57.4</td><td>54.6</td><td>44.0</td><td>50.2</td></tr></table>

Table 25 Comparison of text encoder choices for $PE_{AV}$ using the PE-L visual encoder. ModernBERT outperforms the original PE-L text encoder on audio-focused tasks due to its longer context (512 tokens vs. 32) and its support of general text domain, while PE-L performs better on video-centric tasks. As noted in main results, ModernBERT catches up with and surpasses the PE-L text encoder after fine-tuning, making it the preferred choice for $PE_{AV}$.

<table><tr><td rowspan="3">PT frames</td><td rowspan="3">FT frames</td><td colspan="4">Sound-Retrieval</td><td colspan="4">Sound-Classification</td><td colspan="4">Speech-Classification</td><td colspan="3">Video-Retrieval</td><td colspan="3">Video-Classification</td></tr><tr><td colspan="2">AudioCaps</td><td>VALOR</td><td>Internal</td><td colspan="2">VGGSound</td><td>GTzan</td><td>Cremad</td><td>CV-13</td><td colspan="3">D-SUPERB</td><td>VTT</td><td>MSVD</td><td>ANet</td><td>K400</td><td>K700</td><td>HMDB</td></tr><tr><td>T→A</td><td>A→V</td><td>T→AV</td><td>A→V</td><td>A→T</td><td>AV→T</td><td>A→T</td><td>A→T</td><td>accent</td><td>lid</td><td>emo</td><td>vocal</td><td>T→V</td><td>T→V</td><td>T→V</td><td>V→T</td><td>V→T</td><td>V→T</td></tr><tr><td>16</td><td>16</td><td>43.1</td><td>87.1</td><td>80.4</td><td>25.5</td><td>45.7</td><td>51.2</td><td>73.8</td><td>34.2</td><td>24.4</td><td>65.0</td><td>45.4</td><td>85.0</td><td>46.8</td><td>58.6</td><td>63.4</td><td>75.8</td><td>66.2</td><td>62.2</td></tr><tr><td>16</td><td>All</td><td>42.0</td><td>87.5</td><td>79.3</td><td>43.2</td><td>45.9</td><td>51.3</td><td>74.2</td><td>37.5</td><td>21.0</td><td>59.5</td><td>38.3</td><td>85.3</td><td>46.4</td><td>58.9</td><td>63.9</td><td>75.9</td><td>66.5</td><td>62.4</td></tr><tr><td>All</td><td>16</td><td>44.7</td><td>85.9</td><td>83.7</td><td>23.7</td><td>46.7</td><td>51.8</td><td>72.3</td><td>42.0</td><td>23.1</td><td>62.0</td><td>47.9</td><td>85.4</td><td>49.0</td><td>60.5</td><td>65.4</td><td>78.4</td><td>68.2</td><td>66.0</td></tr><tr><td>All</td><td>All</td><td>45.8</td><td>89.0</td><td>83.7</td><td>49.0</td><td>47.1</td><td>52.4</td><td>72.2</td><td>43.3</td><td>25.6</td><td>64.5</td><td>43.8</td><td>86.1</td><td>51.9</td><td>60.8</td><td>66.5</td><td>78.9</td><td>69.0</td><td>65.1</td></tr></table>

Table 26 Impact of video frame rate. “All”: Encode all frames at 30 FPS. “16”: Uniformly sample and encode 16 frames per video. Both configurations yield similar performance overall. However, a notable exception arises in the internal video-music retrieval task, which involves videos with wide variations in duration. In this case, the 30 FPS models capture duration information more effectively and achieve better performance.

Video Frame Rate. Tab. 26 compares different video frame rates—30 FPS versus sampling a fixed set of 16 frames—during pre-training and fine-tuning. Because this ablation addresses a critical design choice and training various models at both frame rates is computationally intensive, we performed this ablation with our largest model $PE_{AV}L$. We train for the full pre-training duration of 250K steps followed by 50K steps of fine-tuning, ensuring that conclusions are drawn from the strongest configuration.

<table><tr><td rowspan="3">SSL Loss</td><td colspan="4">Sound-Retrieval</td><td colspan="4">Sound-Classification</td><td colspan="4">Speech-Classification</td><td colspan="3">Video-Retrieval</td><td colspan="3">Video-Classification</td></tr><tr><td colspan="2">AudioCaps</td><td>VALOR</td><td>Internal</td><td colspan="2">VGGSound</td><td>GTzan</td><td>Cremad</td><td>CV-13</td><td colspan="3">D-SUPERB</td><td>VTT</td><td>MSVD</td><td>ANet</td><td>K400</td><td>K700</td><td>HMDB</td></tr><tr><td>T→A</td><td>A→V</td><td>T→AV</td><td>A→V</td><td>A→T</td><td>AV→T</td><td>A→T</td><td>A→T</td><td>accent</td><td>lid</td><td>emo</td><td>vocal</td><td>T→V</td><td>T→V</td><td>T→V</td><td>V→T</td><td>V→T</td><td>V→T</td></tr><tr><td>None</td><td>30.7</td><td>44.1</td><td>65.7</td><td>25.7</td><td>31.4</td><td>44.6</td><td>61.2</td><td>30.3</td><td>17.7</td><td>35.5</td><td>33.3</td><td>74.9</td><td>34.6</td><td>53.6</td><td>55.6</td><td>54.2</td><td>43.1</td><td>49.3</td></tr><tr><td>NCE</td><td>31.9</td><td>46.9</td><td>67.7</td><td>25.3</td><td>31.6</td><td>45.0</td><td>63.1</td><td>26.3</td><td>14.7</td><td>36.0</td><td>32.9</td><td>72.2</td><td>35.6</td><td>53.9</td><td>56.7</td><td>54.0</td><td>43.0</td><td>48.9</td></tr><tr><td>BEST-RQ</td><td>33.2</td><td>48.4</td><td>68.1</td><td>25.6</td><td>33.3</td><td>45.4</td><td>61.8</td><td>32.0</td><td>19.3</td><td>41.0</td><td>32.9</td><td>73.5</td><td>36.6</td><td>53.7</td><td>56.3</td><td>55.2</td><td>43.6</td><td>50.9</td></tr></table>

Table 27 Audio encoder losses: NCE vs. BEST-RQ. NCE follows wav2vec 2.0 contrastive objective using DAC-VAE features as negatives but skips quantization. BEST-RQ delivers the strongest results, outperforming NCE and no-SSL baselines. Speech and sound tasks benefit the most from the finer-grained representations encouraged by BEST-RQ.

For most tasks, models trained with these different frame rate configurations exhibit similar performance, while 30 FPS sampling provides a modest advantage, especially during in the pre-training phase. However, models operating at higher frame rates achieve better results on downstream tasks that require fine-grained temporal understanding, such as ActivityNet and audio-video retrieval on the internal dataset with a wide duration variation. Notably, models trained with 30 FPS sampling inherently encode duration information, enabling them to retrieve audios or videos of similar length as the query. This also highlights a key limitation of existing audio-video retrieval benchmarks, which do not evaluate robustness to variation in duration. With this, for all other models, we adopt 30 FPS sampling during pre-training and later fine-tune with the same setup or with fixed 16-frame inputs.

BEST-RQ vs NCE Loss. In Tab. 27, we compare different SSL losses for the audio encoder. The NCE loss is similar to the contrastive loss in wav2vec 2.0, except that we skip the quantization step and use the DAC-VAE features as the negative samples directly. BEST-RQ offers the best overall results, significantly outperforming NCE loss and no SSL loss conditions. Video tasks retain performance while some even show slight improvement when the BEST-RQ loss is present. The results demonstrate the necessity of including BEST-RQ loss to enhance the performance of sound and speech tasks without compromising video capabilities, corroborating the hypothesis that encouraging fine-grained representations benefits speech-related tasks.

<table><tr><td>Model</td><td>AudioCaps $A \rightarrow T$ </td><td>AudioCaps $T \rightarrow A$ </td><td>AudioCaps $V \rightarrow T$ </td><td>AudioCaps $T \rightarrow V$ </td><td>AudioCaps $A \rightarrow V$ </td><td>AudioCaps $V \rightarrow A$ </td><td>AudioCaps $A \rightarrow V \rightarrow T$ </td><td>AudioCaps $T \rightarrow A \rightarrow V$ </td><td>AudioCaps $A \rightarrow V \rightarrow T$ </td><td>AudioCaps $V \rightarrow A \rightarrow V$ </td><td>Clotho $T \rightarrow A$ </td><td>Clotho $A \rightarrow T$ </td><td>Valor $A \rightarrow T$ </td><td>Valor $T \rightarrow A$ </td><td>Valor $V \rightarrow T$ </td><td>Valor $T \rightarrow V$ </td><td>Valor $A \rightarrow V \rightarrow T$ </td><td>Valor $T \rightarrow A \rightarrow V$ </td><td>VCTK $A \rightarrow T$ </td><td>VGGSound $V \rightarrow A$ </td><td>VGGSound $A \rightarrow V$ </td><td>Internal $V \rightarrow A$ </td><td>Internal $A \rightarrow V$ </td><td>MSR-VTT $T \rightarrow V$ </td><td>MSR-VTT $V \rightarrow T$ </td><td>MSVD $T \rightarrow V$ </td><td>MSVD $V \rightarrow T$ </td><td>ActivityNet $T \rightarrow V$ </td><td>ActivityNet $V \rightarrow T$ </td><td>DiDeMo $T \rightarrow V$ </td><td>DiDeMo $V \rightarrow T$ </td><td>VATEX $T \rightarrow V$ </td><td>VATEX $V \rightarrow T$ </td></tr><tr><td colspan="33">Baselines</td><td></td></tr><tr><td>AFlamingo2 [32]</td><td>45.7</td><td>29.8</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>20.4</td><td>16.9</td><td>7.4</td><td>7.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td></td></tr><tr><td>ImageBind [33]</td><td>9.6</td><td>6.6</td><td>11.3</td><td>7.6</td><td>51.6</td><td>51.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>5.5</td><td>3.9</td><td>4.9</td><td>5.4</td><td>35.8</td><td>36.1</td><td>-</td><td>-</td><td>0.4</td><td>10.5</td><td>10.8</td><td>2.8</td><td>2.8</td><td>40.6</td><td>42.9</td><td>47.9</td><td>70.9</td><td>36.6</td><td>34.1</td><td>36.0</td><td>38.2</td><td>69.8</td><td>69.8</td></tr><tr><td>CLAP-Fusion [96]</td><td>43.3</td><td>35.4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>20.2</td><td>17.7</td><td>5.4</td><td>5.5</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td></td></tr><tr><td>CLAP [96]</td><td>43.7</td><td>31.6</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>21.0</td><td>16.6</td><td>6.5</td><td>5.8</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.2</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td></td></tr><tr><td>LanguageBind [111]</td><td>27.1</td><td>19.7</td><td>14.2</td><td>10.6</td><td>10.7</td><td>9.1</td><td>-</td><td>-</td><td>-</td><td>-</td><td>17.1</td><td>13.3</td><td>5.6</td><td>6.5</td><td>46.9</td><td>46.8</td><td>-</td><td>-</td><td>0.2</td><td>1.8</td><td>1.6</td><td>1.3</td><td>1.4</td><td>48.6</td><td>48.7</td><td>55.6</td><td>78.8</td><td>48.0</td><td>48.8</td><td>43.5</td><td>44.7</td><td>82.9</td><td>83.1</td></tr><tr><td>M2D-CLAP [67]</td><td>27.4</td><td>27.4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>11.4</td><td>10.5</td><td>5.9</td><td>6.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.1</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td></td></tr><tr><td>MS-CLAP23[27]</td><td>32.4</td><td>23.4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>23.4</td><td>17.8</td><td>8.0</td><td>5.9</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td></td></tr><tr><td colspan="33">16 Frames</td><td></td></tr><tr><td>PEAVS</td><td>59.4</td><td>41.2</td><td>26.2</td><td>18.6</td><td>75.4</td><td>75.4</td><td>56.1</td><td>40.9</td><td>71.9</td><td>89.7</td><td>33.6</td><td>24.0</td><td>30.2</td><td>29.8</td><td>70.3</td><td>70.1</td><td>75.9</td><td>76.3</td><td>96.1</td><td>33.3</td><td>34.1</td><td>17.7</td><td>17.9</td><td>46.7</td><td>49.6</td><td>60.1</td><td>86.4</td><td>63.4</td><td>64.8</td><td>48.7</td><td>49.0</td><td>94.2</td><td>93.7</td></tr><tr><td>PEAVB</td><td>59.7</td><td>43.1</td><td>26.9</td><td>19.8</td><td>81.6</td><td>80.6</td><td>57.1</td><td>41.1</td><td>78.1</td><td>91.6</td><td>33.4</td><td>23.4</td><td>31.2</td><td>31.9</td><td>70.7</td><td>70.0</td><td>76.6</td><td>76.0</td><td>94.8</td><td>38.4</td><td>39.0</td><td>20.4</td><td>20.4</td><td>48.6</td><td>50.3</td><td>60.8</td><td>87.6</td><td>64.0</td><td>64.9</td><td>46.2</td><td>47.8</td><td>94.3</td><td>93.8</td></tr><tr><td>PEAVL</td><td>62.0</td><td>44.7</td><td>26.9</td><td>19.5</td><td>85.9</td><td>86.1</td><td>58.0</td><td>41.6</td><td>83.1</td><td>94.6</td><td>32.6</td><td>22.8</td><td>35.2</td><td>35.0</td><td>70.8</td><td>70.9</td><td>76.0</td><td>76.8</td><td>85.6</td><td>44.6</td><td>45.2</td><td>23.7</td><td>23.9</td><td>49.0</td><td>50.5</td><td>60.5</td><td>88.4</td><td>65.4</td><td>66.5</td><td>48.9</td><td>50.1</td><td>94.9</td><td>94.4</td></tr><tr><td colspan="33">30 FPS</td><td></td></tr><tr><td>PEAVS-OOD</td><td>55.2</td><td>40.2</td><td>25.4</td><td>17.7</td><td>76.6</td><td>75.3</td><td>52.6</td><td>36.8</td><td>73.0</td><td>89.1</td><td>32.3</td><td>23.4</td><td>28.9</td><td>28.0</td><td>70.5</td><td>69.8</td><td>76.0</td><td>76.1</td><td>73.1</td><td>27.7</td><td>28.5</td><td>41.4</td><td>40.8</td><td>50.9</td><td>51.0</td><td>60.8</td><td>87.6</td><td>66.7</td><td>65.9</td><td>51.4</td><td>51.8</td><td>95.1</td><td>94.6</td></tr><tr><td>PEAVB-OOD</td><td>56.8</td><td>40.4</td><td>24.6</td><td>17.7</td><td>81.8</td><td>82.2</td><td>54.0</td><td>38.0</td><td>77.3</td><td>92.6</td><td>32.7</td><td>24.3</td><td>30.5</td><td>30.7</td><td>70.0</td><td>70.0</td><td>76.5</td><td>75.6</td><td>57.3</td><td>31.0</td><td>31.8</td><td>46.7</td><td>45.1</td><td>50.5</td><td>49.7</td><td>61.2</td><td>86.3</td><td>67.3</td><td>67.7</td><td>51.8</td><td>52.4</td><td>94.0</td><td>94.0</td></tr><tr><td>PEAVL-OOD</td><td>60.0</td><td>43.4</td><td>26.2</td><td>18.2</td><td>87.5</td><td>86.1</td><td>53.3</td><td>38.7</td><td>82.9</td><td>93.3</td><td>33.3</td><td>23.7</td><td>34.7</td><td>34.2</td><td>71.4</td><td>70.2</td><td>75.8</td><td>76.0</td><td>50.7</td><td>35.6</td><td>36.5</td><td>52.2</td><td>50.3</td><td>50.4</td><td>51.5</td><td>61.0</td><td>87.5</td><td>67.6</td><td>68.0</td><td>51.9</td><td>51.5</td><td>95.1</td><td>94.4</td></tr><tr><td>PEAVS</td><td>58.2</td><td>41.8</td><td>27.2</td><td>18.8</td><td>77.7</td><td>77.4</td><td>56.5</td><td>40.1</td><td>73.6</td><td>90.3</td><td>33.2</td><td>23.9</td><td>30.1</td><td>29.3</td><td>71.6</td><td>70.9</td><td>76.6</td><td>76.4</td><td>94.9</td><td>35.4</td><td>35.4</td><td>41.0</td><td>40.5</td><td>49.3</td><td>49.4</td><td>59.8</td><td>87.5</td><td>64.8</td><td>65.5</td><td>50.0</td><td>49.0</td><td>94.5</td><td>94.5</td></tr><tr><td>PEAVB</td><td>60.0</td><td>42.7</td><td>28.3</td><td>19.6</td><td>83.5</td><td>83.7</td><td>56.1</td><td>41.0</td><td>79.9</td><td>93.2</td><td>33.7</td><td>23.8</td><td>31.0</td><td>30.8</td><td>72.1</td><td>71.2</td><td>76.9</td><td>76.9</td><td>94.9</td><td>40.7</td><td>40.7</td><td>45.9</td><td>44.6</td><td>47.7</td><td>48.4</td><td>60.7</td><td>87.6</td><td>65.7</td><td>65.9</td><td>49.3</td><td>50.1</td><td>94.9</td><td>94.4</td></tr><tr><td>PEAVL (PT)</td><td>48.5</td><td>33.7</td><td>22.6</td><td>14.7</td><td>83.4</td><td>83.3</td><td>47.9</td><td>33.2</td><td>-</td><td>-</td><td>26.3</td><td>17.5</td><td>24.2</td><td>24.0</td><td>56.1</td><td>57.1</td><td>62.6</td><td>63.3</td><td>16.7</td><td>32.6</td><td>33.9</td><td>50.6</td><td>47.8</td><td>35.5</td><td>36.6</td><td>49.8</td><td>79.6</td><td>62.0</td><td>64.0</td><td>44.8</td><td>46.3</td><td>87.1</td><td>87.2</td></tr><tr><td>PEAVL</td><td>63.3</td><td>45.8</td><td>29.1</td><td>20.8</td><td>89.0</td><td>88.3</td><td>58.2</td><td>42.6</td><td>84.0</td><td>95.2</td><td>32.7</td><td>23.0</td><td>36.4</td><td>35.1</td><td>71.6</td><td>70.9</td><td>76.9</td><td>76.8</td><td>85.6</td><td>47.8</td><td>48.3</td><td>49.0</td><td>46.5</td><td>51.9</td><td>51.2</td><td>60.8</td><td>87.6</td><td>66.5</td><td>67.7</td><td>51.6</td><td>51.7</td><td>95.1</td><td>94.8</td></tr></table>

Table 28 Full Zero-Shot Retrieval Results. Per-dataset Recall@1 for all audio-text, video-text, and audio-video retrieval directions corresponding to the main audio and video tables. PE $_{AV}$ consistently outperforms baseline models across most benchmarks and retrieval directions.

<table><tr><td rowspan="2">Model</td><td colspan="12">Zero-Shot Retrieval</td><td colspan="3">Zero-Shot Classification</td></tr><tr><td>AudioCaps $T \rightarrow A + V$ </td><td>AudioCaps $T \rightarrow A \rightarrow V$ </td><td>AudioCaps $T \rightarrow V \rightarrow A$ </td><td>VALOR $T \rightarrow A + V$ </td><td>VALOR $T \rightarrow A \rightarrow V$ </td><td>VALOR $T \rightarrow V \rightarrow A$ </td><td>VTT $T \rightarrow A + V$ </td><td>VTT $T \rightarrow A \rightarrow V$ </td><td>VTT $T \rightarrow V \rightarrow A$ </td><td>DiDeMo $T \rightarrow A + V$ </td><td>DiDeMo $T \rightarrow A \rightarrow V$ </td><td>DiDeMo $T \rightarrow V \rightarrow A$ </td><td>VGGSound $A \rightarrow T$ </td><td>VGGSound $V \rightarrow T$ </td><td>VGGSound $A + V \rightarrow T$ </td></tr><tr><td>ImageBind $^{\dagger}$ [33]</td><td>7.6</td><td>51.6</td><td>51.3</td><td>36.1</td><td>36.1</td><td>24.2</td><td>41.9</td><td>41.9</td><td>23.9</td><td>36.1</td><td>36.1</td><td>18.3</td><td>28.2</td><td>40.4</td><td>40.4</td></tr><tr><td>LanguageBind $^{\dagger}$ [111]</td><td>19.7</td><td>10.7</td><td>19.7</td><td>46.8</td><td>46.8</td><td>6.5</td><td>50.9</td><td>50.9</td><td>3.7</td><td>44.2</td><td>44.2</td><td>5.5</td><td>26.0</td><td>45.4</td><td>45.4</td></tr><tr><td>PEAVS-OOD $^{\dagger}$ </td><td>40.2</td><td>76.6</td><td>75.3</td><td>69.8</td><td>69.8</td><td>57.7</td><td>52.0</td><td>64.0</td><td>65.3</td><td>53.7</td><td>55.2</td><td>55.5</td><td>40.0</td><td>46.3</td><td>46.3</td></tr><tr><td>PEAVS-OOD</td><td>36.8</td><td>73.0</td><td>89.1</td><td>76.1</td><td>88.8</td><td>65.2</td><td>48.3</td><td>86.7</td><td>63.9</td><td>48.0</td><td>76.2</td><td>51.4</td><td>40.0</td><td>46.3</td><td>52.5</td></tr><tr><td>PEAVB-OOD $^{\dagger}$ </td><td>40.4</td><td>81.8</td><td>82.2</td><td>70.0</td><td>70.0</td><td>63.9</td><td>51.4</td><td>64.4</td><td>66.0</td><td>52.0</td><td>60.6</td><td>62.0</td><td>41.4</td><td>47.0</td><td>47.0</td></tr><tr><td>PEAVB-OOD</td><td>38.0</td><td>77.3</td><td>92.6</td><td>75.6</td><td>90.5</td><td>70.9</td><td>50.1</td><td>87.8</td><td>65.8</td><td>48.0</td><td>81.0</td><td>57.8</td><td>41.4</td><td>47.0</td><td>52.1</td></tr><tr><td>PEAVL-OOD $^{\dagger}$ </td><td>43.4</td><td>87.5</td><td>86.1</td><td>70.2</td><td>72.2</td><td>73.1</td><td>51.5</td><td>70.0</td><td>71.6</td><td>52.7</td><td>66.8</td><td>67.7</td><td>43.9</td><td>46.7</td><td>46.7</td></tr><tr><td>PEAVL-OOD</td><td>38.7</td><td>82.9</td><td>93.3</td><td>76.0</td><td>92.0</td><td>77.2</td><td>49.9</td><td>89.0</td><td>69.8</td><td>48.8</td><td>82.1</td><td>62.1</td><td>43.9</td><td>46.7</td><td>52.0</td></tr><tr><td>PEAVS $^{\dagger}$ </td><td>41.8</td><td>77.7</td><td>77.4</td><td>70.9</td><td>70.9</td><td>60.1</td><td>50.1</td><td>59.6</td><td>61.1</td><td>49.8</td><td>53.2</td><td>56.9</td><td>43.0</td><td>47.3</td><td>47.3</td></tr><tr><td>PEAVS</td><td>40.1</td><td>73.6</td><td>90.3</td><td>76.4</td><td>89.8</td><td>67.6</td><td>48.3</td><td>85.9</td><td>58.6</td><td>40.0</td><td>75.5</td><td>44.5</td><td>43.0</td><td>47.3</td><td>52.2</td></tr><tr><td>PEAVB $^{\dagger}$ </td><td>42.7</td><td>83.5</td><td>83.7</td><td>71.2</td><td>71.2</td><td>65.3</td><td>50.1</td><td>62.3</td><td>63.8</td><td>49.6</td><td>61.6</td><td>63.4</td><td>44.5</td><td>47.8</td><td>47.8</td></tr><tr><td>PEAVB</td><td>41.0</td><td>79.9</td><td>93.2</td><td>76.9</td><td>91.1</td><td>72.0</td><td>48.1</td><td>86.3</td><td>60.2</td><td>39.8</td><td>80.7</td><td>51.9</td><td>44.5</td><td>47.8</td><td>52.7</td></tr><tr><td>PEAVL $^{\dagger}$ </td><td>45.8</td><td>89.0</td><td>88.3</td><td>70.9</td><td>73.8</td><td>74.5</td><td>52.9</td><td>63.6</td><td>67.4</td><td>51.4</td><td>69.3</td><td>69.5</td><td>47.1</td><td>48.0</td><td>48.0</td></tr><tr><td>PEAVL</td><td>42.6</td><td>84.0</td><td>95.2</td><td>76.8</td><td>93.0</td><td>78.8</td><td>49.0</td><td>85.3</td><td>65.1</td><td>43.0</td><td>80.8</td><td>61.6</td><td>47.1</td><td>48.0</td><td>51.8</td></tr></table>

Table 29 Zero-shot joint-modal retrieval and classification. For baselines and $\mathrm{PE}_{\mathrm{AV}}$ variants marked with $\dagger$, joint queries are approximated via the max over unimodal results: $\mathrm{T} + \mathrm{V} \rightarrow \mathrm{A} = \max (\mathrm{T} \rightarrow \mathrm{A}, \mathrm{V} \rightarrow \mathrm{A})$, $\mathrm{T} \rightarrow \mathrm{A} + \mathrm{V} = \max (\mathrm{T} \rightarrow \mathrm{A}, \mathrm{T} \rightarrow \mathrm{V})$, and $\mathrm{T} + \mathrm{A} \rightarrow \mathrm{V} = \max (\mathrm{T} \rightarrow \mathrm{V}, \mathrm{A} \rightarrow \mathrm{V})$. All other $\mathrm{PE}_{\mathrm{AV}}$ variants use native joint embeddings for $\mathrm{T} + \mathrm{V}$, $\mathrm{A} + \mathrm{V}$, and $\mathrm{T} + \mathrm{A}$. For all $\mathrm{PE}_{\mathrm{AV}}$ models, we observe that joint embeddings are helpful when the input modalities are complimentary to each others. Specifically (i) for audio-only captions (AudioCaps) $\mathrm{V} + \mathrm{T} \rightarrow \mathrm{A}$ significantly outperforms $\mathrm{V} \rightarrow \mathrm{A}$ and $\mathrm{T} \rightarrow \mathrm{A}$; (ii) for visual captions (DiDeMo & MSR-VTT) $\mathrm{A} + \mathrm{T} \rightarrow \mathrm{V}$ improves over $\mathrm{A} \rightarrow \mathrm{V}$ and $\mathrm{T} \rightarrow \mathrm{V}$; (iii) for audio-visual captions (VALOR) both $\mathrm{V} + \mathrm{T} \rightarrow \mathrm{A}$ and $\mathrm{A} + \mathrm{T} \rightarrow \mathrm{V}$ help; (iv) VGGSound: $\mathrm{A} + \mathrm{V} \rightarrow \mathrm{T}$ exceeds $\mathrm{A} \rightarrow \mathrm{T}$ and $\mathrm{V} \rightarrow \mathrm{T}$.

## References

[1] Lisa Anne Hendricks, Oliver Wang, Eli Shechtman, Josef Sivic, Trevor Darrell, and Bryan Russell. Localizing moments in video with natural language. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2017. 10, 12

[2] Rosana Ardila, Megan Branson, Kelly Davis, Michael Henretty, Michael Kohler, Josh Meyer, Reuben Morais, Lindsay Saunders, Francis M Tyers, and Gregor Weber. Common voice: A massively-multilingual speech corpus. arXiv preprint arXiv:1912.06670, 2019. 4, 11

[3] Alexei Baevski, Henry Zhou, Abdelrahman Mohamed, and Michael Auli. wav2vec 2.0: A framework for self-supervised learning of speech representations. In Advances in Neural Information Processing Systems (NeurIPS) 33, 2020. 20

[4] Alexei Baevski, Wei-Ning Hsu, Qiantong Xu, Arun Babu, Jiatao Gu, and Michael Auli. Data2vec: A general framework for self-supervised learning in speech, vision and language. In International conference on machine learning, pages 1298–1312. PMLR, 2022. 20

[5] Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, and Jingren Zhou. Qwen-VL: A versatile vision-language model for understanding, localization, text reading, and beyond. arXiv:2308.12966, 2023. 20

[6] Lucas Beyer, Andreas Steiner, André Susano Pinto, Alexander Kolesnikov, Xiao Wang, Daniel Salz, Maxim Neumann, Ibrahim Alabdulmohsin, Michael Tschannen, Emanuele Bugliarello, Thomas Unterthiner, Daniel Keysers, Skanda Koppula, Fangyu Liu, Adam Grycner, Alexey A. Gritsenko, Neil Houlsby, Manoj Kumar, Keran Rong, Julian Eisenschlos, Rishabh Kabra, Matthias Bauer, Matko Bosnjak, Xi Chen, Matthias Minderer, Paul Voigtlaender, Ioana Bica, Ivana Balazevic, Joan Puigcerver, Pinelopi Papalampidi, Olivier J. Hénaff, Xi Xiong, Radu Soricut, Jeremiah Harmsen, and Xiaohua Zhai. PaliGemma: A versatile 3b VLM for transfer. arXiv:2407.07726, 2024. 20

[7] Çağdaş Bilen, Giacomo Ferroni, Francesco Tuveri, Juan Azcarreta, and Sacha Krstulović. A framework for the robust evaluation of sound event detection. In ICASSP, pages 61–65, 2020. 17

[8] Daniel Bolya, Po-Yao Huang, Peize Sun, Jang Hyun Cho, Andrea Madotto, Chen Wei, Tengyu Ma, Jiale Zhi, Jathushan Rajasegaran, Hanoona Rasheed, Junke Wang, Marco Monteiro, Hu Xu, Shiyu Dong, Nikhila Ravi, Daniel Li, Piotr Dollár, and Christoph Feichtenhofer. Perception encoder: The best visual embeddings are not at the output of the network. arXiv:2504.13181, 2025. 1, 2, 4, 5, 8, 10, 11, 12, 17, 20, 26, 28

[9] Fabian Caba Heilbron, Victor Escorcia, Bernard Ghanem, and Juan Carlos Niebles. Activitynet: A large-scale video benchmark for human activity understanding. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 961–970, 2015. 10, 12

[10] H. Cao, D.G. Cooper, M.K. Keutmann, R.C. Gur, A. Nenkova, and R. Verma. Crema-d: Crowd-sourced emotional multimodal actors dataset. IEEE Transactions on Affective Computing, 5(4):377–390, 2014. 10, 11

[11] Joao Carreira, Eric Noland, Chloe Banki-Horvath, Chloe Hillier, and Andrew Zisserman. A short note about kinetics-600/700. In arXiv preprint arXiv:1907.06987, 2019. 10

[12] Heng-Jui Chang, Saurabhchand Bhati, James Glass, and Alexander H Liu. Usad: Universal speech and audio representation via distillation. In IEEE Automatic Speech Recognition and Understanding Workshop (ASRU), 2025. 20

[13] David L. Chen and William B. Dolan. Collecting highly parallel data for paraphrase evaluation. In Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies, pages 190–200, 2011. 10, 12

[14] Honglie Chen, Weidi Xie, Andrea Vedaldi, and Andrew Zisserman. Vggsound: A large-scale audio-visual dataset. In ICASSP 2020-2020 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 721–725. IEEE, 2020. 10, 11, 12

[15] Sanyuan Chen, Chengyi Wang, Zhengyang Chen, Yu Wu, Shujie Liu, Zhuo Chen, Jinyu Li, Naoyuki Kanda, Takuya Yoshioka, Xiong Xiao, et al. Wavlm: Large-scale self-supervised pre-training for full stack speech processing. IEEE Journal of Selected Topics in Signal Processing, 16(6):1505–1518, 2022. 20

[16] Sanyuan Chen, Yu Wu, Chengyi Wang, Shujie Liu, Daniel Tompkins, Zhuo Chen, and Furu Wei. Beats: Audio pre-training with acoustic tokenizers. arXiv preprint arXiv:2212.09058, 2022. 20

[17] Sihan Chen, Xingjian He, Longteng Guo, Xinxin Zhu, Weining Wang, Jinhui Tang, and Jing Liu. Valor: Vision-audio-language omni-perception pretraining model and dataset. arXiv preprint arXiv:2304.08345, 2023. 10, 11, 12

[18] Sanyuan Chen, Yu Wu, Chengyi Wang, Shujie Liu, Daniel Tompkins, Zhuo Chen, Wanxiang Che, Xiangzhan Yu, and Furu Wei. BEATs: Audio pre-training with acoustic tokenizers. In International Conference on Machine Learning, pages 5178–5193, 2023. 18

[19] Wenxi Chen, Yuzhe Liang, Ziyang Ma, Zhisheng Zheng, and Xie Chen. Eat: Self-supervised pre-training with efficient audio transformer. arXiv preprint arXiv:2401.03497, 2024. 20

[20] Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, Xizhou Zhu, Lewei Lu, Bin Li, Ping Luo, Tong Lu, Yu Qiao, and Jifeng Dai. InternVL: Scaling up vision foundation models and aligning for generic visual-linguistic tasks. In CVPR, 2024. 10, 12, 27, 28

[21] Xing Cheng, Hezheng Lin, Xiangyu Wu, Fan Yang, and Dong Shen. Improving video-text retrieval by multi-stream corpus alignment and dual softmax loss. arXiv preprint arXiv:2109.04290, 2021. Version v3, Nov 2021. 10, 28

[22] Jang Hyun Cho, Andrea Madotto, Effrosyni Mavroudi, Triantafyllos Afouras, Tushar Nagarajan, Muhammad Maaz, Yale Song, Tengyu Ma, Shuming Hu, Hanoona Rasheed, Peize Sun, Po-Yao Huang, Daniel Bolya, Suyog Jain, Miguel Martin, Huiyu Wang, Nikhila Ravi, Shashank Jain, Temmy Stark, Shane Moon, Babak Damavandi, Vivian Lee, Andrew Westbury, Salman Khan, Philipp Krähenbühl, Piotr Dollár, Lorenzo Torresani, Kristen Grauman, and Christoph Feichtenhofer. Perceptionlm: Open-access data and models for detailed visual understanding. arXiv:2504.13180, 2025. 4, 6, 8, 20

[23] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. ImageNet: A large-scale hierarchical image database. In CVPR, 2009. 20

[24] Karan Desai and Justin Johnson. VirTex: Learning visual representations from textual annotations. In CVPR, 2021. 20

[25] Konstantinos Drossos, Samuel Lipping, and Tuomas Virtanen. Clotho: an audio captioning dataset. In ICASSP 2020 - 2020 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 736–740, 2020. 10, 11, 25

[26] Janek Ebbers, Reinhold Haeb-Umbach, and Romain Serizel. Threshold independent evaluation of sound event detection scores. In ICASSP, pages 1021-1025, 2022. 17

[27] Benjamin Elizalde, Soham Deshmukh, Mahmoud Al Ismail, and Huaming Wang. CLAP: Learning audio concepts from natural language supervision. In ICASSP 2023-2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 1–5. IEEE, 2023. 2, 10, 11, 20, 30

[28] Jesse Engel, Cinjon Resnick, Adam Roberts, Sander Dieleman, Douglas Eck, Karen Simonyan, and Mohammad Norouzi. Neural audio synthesis of musical notes with wavenet autoencoders. In Proceedings of the 34th International Conference on Machine Learning (ICML), 2017. 10, 11

[29] Lijie Fan, Dilip Krishnan, Phillip Isola, Dina Katabi, and Yonglong Tian. Improving CLIP training with language rewrites. In NeurIPS, 2023. 20

[30] Alex Fang, Albin Madappally Jose, Amit Jain, Ludwig Schmidt, Alexander Toshev, and Vaishaal Shankar. Data filtering networks. In ICLR, 2024. 20

[31] Samir Yitzhak Gadre, Gabriel Ilharco, Alex Fang, Jonathan Hayase, Georgios Smyrnis, Thao Nguyen, Ryan Marten, Mitchell Wortsman, Dhruba Ghosh, Jieyu Zhang, Eyal Orgad, Rahim Entezari, Giannis Daras, Sarah Pratt, Vivek Ramanujan, Yonatan Bitton, Kalyani Marathe, Stephen Mussmann, Richard Vencu, Mehdi Cherti, Ranjay Krishna, Pang Wei Koh, Olga Saukh, Alexander Ratner, Shuran Song, Hannaneh Hajishirzi, Ali Farhadi, Romain Beaumont, Sewoong Oh, Alex Dimakis, Jenia Jitsev, Yair Carmon, Vaishaal Shankar, and Ludwig Schmidt. DataComp: In search of the next generation of multimodal datasets. In NeurIPS, 2023. 20

[32] Sreyan Ghosh, Zhifeng Kong, Sonal Kumar, S Sakshi, Jaehyeon Kim, Wei Ping, Rafael Valle, Dinesh Manocha, and Bryan Catanzaro. Audio Flamingo 2: An audio-language model with long-audio understanding and expert reasoning abilities. In Forty-second International Conference on Machine Learning, 2025. 2, 10, 11, 20, 30

[33] Rohit Girdhar, Alaaeldin El-Nouby, Zhuang Liu, Mannat Singh, Kalyan Vasudev Alwala, Armand Joulin, and Ishan Misra. Imagebind: One embedding space to bind them all. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 15180–15190, 2023. 1, 2, 3, 10, 11, 12, 21, 30, 31

[34] Yuan Gong, Cheng-I Lai, Yu-An Chung, and James Glass. Ssast: Self-supervised audio spectrogram transformer. In Proceedings of the AAAI Conference on Artificial Intelligence, pages 10699–10709, 2022. 20

[35] Yuan Gong, Andrew Rouditchenko, Alexander H. Liu, David Harwath, Leonid Karlinsky, Hilde Kuehne, and James R. Glass. Contrastive audio-visual masked autoencoder. In The Eleventh International Conference on Learning Representations, 2023. 21

[36] Jiarui Hai, Helin Wang, Weizhe Guo, and Mounya Elhilali. Flexsed: Towards open-vocabulary sound event detection. In IEEE Workshop on Applications of Signal Processing to Audio and Acoustics (WASPAA), 2025. 17, 18, 21

[37] Shawn Hershey, Daniel PW Ellis, Eduardo Fonseca, Aren Jansen, Caroline Liu, R Channing Moore, and Manoj Plakal. The benefit of temporally-strong labels in audio event classification. In ICASSP, pages 366–370, 2021. 17

[38] Wei-Ning Hsu, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan Salakhutdinov, and Abdelrahman Mohamed. Hubert: Self-supervised speech representation learning by masked prediction of hidden units. IEEE/ACM transactions on audio, speech, and language processing, 29:3451–3460, 2021. 20

[39] Po-Yao Huang, Hu Xu, Juncheng Li, Alexei Baevski, Michael Auli, Wojciech Galuba, Florian Metze, and Christoph Feichtenhofer. Masked autoencoders that listen. Advances in Neural Information Processing Systems, 35:28708–28720, 2022. 20

[40] Po-Yao Huang, Vasu Sharma, Hu Xu, Chaitanya Ryali, haoqi fan, Yanghao Li, Shang-Wen Li, Gargi Ghosh, Jitendra Malik, and Christoph Feichtenhofer. Mavil: Masked audio-video learners. In Advances in Neural Information Processing Systems, pages 20371–20393. Curran Associates, Inc., 2023. 21

[41] Hyeonuk Nam and Seong-Hu Kim and Byeong-Yun Ko and Yong-Hwa Park. Frequency Dynamic Convolution: Frequency-Adaptive Pattern Recognition for Sound Event Detection. In Interspeech 2022, pages 2763–2767, 2022. 21

[42] Gabriel Ilharco, Mitchell Wortsman, Ross Wightman, Cade Gordon, Nicholas Carlini, Rohan Taori, Achal Dave, Vaishaal Shankar, Hongseok Namkoong, John Miller, Hannaneh Hajishirzi, Ali Farhadi, and Ludwig Schmidt. OpenCLIP, 2021. 20

[43] Chao Jia, Yinfei Yang, Ye Xia, Yi-Ting Chen, Zarana Parekh, Hieu Pham, Quoc Le, Yun-Hsuan Sung, Zhen Li, and Tom Duerig. Scaling up visual and vision-language representation learning with noisy text supervision. In ICML, 2021. 20

[44] Cijo Jose, Théo Moutakanni, Dahyun Kang, Federico Baldassarre, Timothée Darcet, Hu Xu, Daniel Li, Marc Szafraniec, Michaël Ramamonjisoa, Maxime Oquab, Oriane Siméoni, Huy V. Vo, Patrick Labatut, and Piotr Bojanowski. DINOv2 meets text: A unified framework for image- and pixel-level vision-language alignment. In CVPR, 2025. 20

[45] Will Kay, Joao Carreira, Karen Simonyan, Brian Zhang, Chloe Hillier, Sudheendra Vijayanarasimhan, Fabio Viola, Tim Green, Trevor Back, Paul Natsev, Mustafa Suleyman, and Andrew Zisserman. The kinetics human action video dataset. arXiv:1705.06950, 2017. 10, 12, 28

[46] Chris Dongjoo Kim, Byeongchang Kim, Hyunmin Lee, and Gunhee Kim. Audiocaps: Generating captions for audios in the wild. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pages 119–132, 2019. 10, 11, 12, 25, 28

[47] Jaeyeon Kim, Jaeyoon Jung, Jinjoo Lee, and Sang Hoon Woo. Enclap: Combining neural audio codec and audio-text joint embedding for automated audio captioning. arXiv preprint arXiv:2401.17690, 2024. 4, 10, 13, 21, 28

[48] Hildegard Kuehne, Hueihan Jhuang, Estíbaliz Garrote, Tomaso Poggio, and Thomas Serre. HMDB: a large video database for human motion recognition. In ICCV, 2011. 10, 12

[49] Étienne Labbé, Thomas Pellegrini, and Julien Pinquier. Conette: An efficient audio captioning system leveraging multiple datasets with task embedding, 2023. 4, 13, 21, 28

[50] Zhengfeng Lai, Haotian Zhang, Bowen Zhang, Wentao Wu, Haoping Bai, Aleksei Timofeev, Xianzhi Du, Zhe Gan, Jiulong Shan, Chen-Nee Chuah, Yinfei Yang, and Meng Cao. VeCLIP: Improving CLIP training via visual-enriched captions. In ECCV, 2024. 20

[51] Kunchang Li, Yali Wang, Yizhuo Li, Yi Wang, Yinan He, Limin Wang, and Yu Qiao. Unmasked teacher: Towards training-efficient video foundation models. In ICCV, 2023. 12

[52] Xianhang Li, Zeyu Wang, and Cihang Xie. CLIPA-v2: Scaling CLIP training with 81.1% zero-shot imagenet accuracy within a \$10,000 budget; an extra \$4,000 unlocks 81.8% accuracy. arXiv:2306.15658, 2023. 20

[53] Xian Li, Nian Shao, and Xiaofei Li. Self-supervised audio teacher-student transformer for both clip-level and frame-level tasks. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 32:1336–1351, 2024. 17, 21

[54] Yanghao Li, Haoqi Fan, Ronghang Hu, Christoph Feichtenhofer, and Kaiming He. Scaling language-image pre-training via masking. In CVPR, 2023. 20

[55] Yizhi Li, Ruibin Yuan, Ge Zhang, Yinghao Ma, Xingran Chen, Hanzhi Yin, Chenghao Xiao, Chenghua Lin, Anton Ragni, Emmanouil Benetos, et al. Mert: Acoustic music understanding model with large-scale self-supervised training. In International Conference on Learning Representations, 2024. 20

[56] Alexander H Liu, Heng-Jui Chang, Michael Auli, Wei-Ning Hsu, and Jim Glass. Dinosr: Self-distillation and online clustering for self-supervised speech representation learning. In Advances in Neural Information Processing Systems, pages 58346-58362, 2023. 20

[57] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. NeurIPS, 2024. 20

[58] AI @ Meta Llama Team. The llama 3 herd of models. arXiv:2407.21783, 2024. 4

[59] Harry McGurk and John MacDonald. Hearing lips and seeing voices. Nature, 264:746–748, 1976. 1

[60] Brandon McKinzie, Zhe Gan, Jean-Philippe Fauconnier, Sam Dodge, Bowen Zhang, Philipp Dufter, Dhruti Shah, Xianzhi Du, Futang Peng, Floris Weers, Anton Belyi, Haotian Zhang, Karanjeet Singh, Doug Kang, Ankur Jain, Hongyu Hè, Max Schwarzer, Tom Gunter, Xiang Kong, Aonan Zhang, Jianyu Wang, Chong Wang, Nan Du, Tao Lei, Sam Wiseman, Guoli Yin, Mark Lee, Zirui Wang, Ruoming Pang, Peter Grasch, Alexander Toshev, and Yinfei Yang. MM1: methods, analysis and insights from multimodal LLM pre-training. In ECCV, 2024. 20

[61] Annamaria Mesaros, Toni Heittola, and Tuomas Virtanen. Metrics for polyphonic sound event detection. Applied Sciences, 6(6):162, 2016. 17

[62] Annamaria Mesaros, Toni Heittola, Tuomas Virtanen, and Mark D Plumbley. Sound event detection: A tutorial. IEEE Signal Processing Magazine, 38(5):67–83, 2021. 21

[63] Norman Mu, Alexander Kirillov, David Wagner, and Saining Xie. SLIP: Self-supervision meets language-image pre-training. In ECCV, 2022. 20

[64] Muhammad Ferjad Naeem, Yongqin Xian, Xiaohua Zhai, Lukas Hoyer, Luc Van Gool, and Federico Tombari. SILC: Improving vision language pretraining with self-distillation. In ECCV, 2024. 20

[65] Thao Nguyen, Samir Yitzhak Gadre, Gabriel Ilharco, Sewoong Oh, and Ludwig Schmidt. Improving multimodal datasets with image captioning. In NeurIPS, 2023. 20

[66] Tu Anh Nguyen, Wei-Ning Hsu, Antony d'Avirro, Bowen Shi, Itai Gat, Maryam Fazel-Zarani, Tal Remez, Jade Copet, Gabriel Synnaeve, Michael Hassid, et al. Expresso: A benchmark and analysis of discrete expressive speech resynthesis. arXiv preprint arXiv:2308.05725, 2023. 11

[67] Daisuke Niizumi, Daiki Takeuchi, Yasunori Ohishi, Noboru Harada, Masahiro Yasuda, Shunsuke Tsubaki, and Keisuke Imoto. M2D-CLAP: Masked Modeling Duo Meets CLAP for Learning General-purpose Audio-Language Representation. to appear at Interspeech, 2024. 2, 10, 11, 20, 30

[68] Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, Mahmoud Assran, Nicolas Ballas, Wojciech Galuba, Russell Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu, Hervé Jégou, Julien Mairal, Patrick Labatut, Armand Joulin, and Piotr Bojanowski. Dinov2: Learning robust visual features without supervision, 2023. 8

[69] Zhiliang Peng, Wenhui Wang, Li Dong, Yaru Hao, Shaohan Huang, Shuming Ma, and Furu Wei. Kosmos-2: Grounding multimodal large language models to the world. arXiv:2306.14824, 2023. 20

[70] Karol J. Piczak. Esc: Dataset for environmental sound classification. In Proceedings of the 23rd ACM International Conference on Multimedia (ACM MM), pages 1015-1018, 2015. 10, 11

[71] Adam Polyak, Amit Zohar, Andrew Brown, Andros Tjandra, Animesh Sinha, Ann Lee, Apoorv Vyas, Bowen Shi, Chih-Yao Ma, Ching-Yao Chuang, David Yan, Dhruv Choudhary, Dingkang Wang, Geet Sethi, Guan Pang, Haoyu Ma, Ishan Misra, Ji Hou, Jialiang Wang, Kiran Jagadeesh, Kunpeng Li, Luxin Zhang, Mannat Singh, Mary Williamson, Matt Le, Matthew Yu, Mitesh Kumar Singh, Peizhao Zhang, Peter Vajda, Quentin Duval, Rohit Girdhar, Roshan Sumbaly, Sai Saketh Rambhatla, Sam Tsai, Samaneh Azadi, Samyak Datta, Sanyuan Chen, Sean Bell, Sharadh Ramaswamy, Shelly Sheynin, Siddharth Bhattacharya, Simran Motwani, Tao Xu, Tianhe Li, Tingbo Hou, Wei-Ning Hsu, Xi Yin, Xiaoliang Dai, Yaniv Taigman, Yaqiao Luo, Yen-Cheng Liu, Yi-Chiao Wu, Yue Zhao, Yuval Kirstain, Zecheng He, Zijian He, Albert Pumarola, Ali Thabet, Artsiom Sanakoyeu, Arun Mallya, Baishan Guo, Boris Araya, Breena Kerr, Carleigh Wood, Ce Liu, Cen Peng, Dimitry Vengertsev, Edgar Schonfeld, Elliot Blanchard, Felix Juefei-Xu, Fraylie Nord, Jeff Liang, John Hoffman, Jonas Kohler, Kaolin Fire, Karthik Sivakumar, Lawrence Chen, Licheng Yu, Luya Gao, Markos Georgopoulos, Rashel Moritz, Sara K. Sampson, Shikai Li, Simone Parmeggiani, Steve Fine, Tara Fowler, Vladan Petrovic, and Yuming Du. Movie gen: A cast of media foundation models. arXiv preprint arXiv:2410.13720, 2024. 5, 17

[72] Vineel Pratap, Andros Tjandra, Bowen Shi, Paden Tomasello, Arun Babu, Sayani Kundu, Ali Elkahky, Zhaoheng Ni, Apoorv Vyas, Maryam Fazel-Zarandi, et al. Scaling speech technology to 1,000+ languages. Journal of Machine Learning Research, 25(97):1–52, 2024. 4

[73] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning transferable visual models from natural language supervision. In ICML, 2021. 1, 8, 20

[74] Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, and Ilya Sutskever. Robust speech recognition via large-scale weak supervision, 2022. 4

[75] Justin Salamon, Christopher Jacoby, and Juan Pablo Bello. A dataset and taxonomy for urban sound research. In Proceedings of the 22nd ACM International Conference on Multimedia (ACM MM), pages 1041-1044, Orlando, FL, USA, 2014. 10, 11

[76] Justin Salamon, Duncan MacConnell, Mark Cartwright, Peter Li, and Juan Pablo Bello. Scaper: A library for soundscape synthesis and augmentation. In WASPAA, pages 344-348, 2017. 17

[77] Mert Bulent Sariyildiz, Julien Perez, and Diane Larlus. Learning visual representations with caption annotations. In ECCV, 2020. 20

[78] Florian Schmid, Tobias Morocutti, Francesco Foscarin, Jan Schlüter, Paul Primus, and Gerhard Widmer. Effective

pre-training of audio transformers for sound event detection. In IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 2025. 17, 18, 21

[79] Christoph Schuhmann, Romain Beaumont, Richard Vencu, Cade W Gordon, Ross Wightman, Mehdi Cherti, Theo Coombes, Aarush Katta, Clayton Mullis, Mitchell Wortsman, Patrick Schramowski, Srivatsa R Kundurthy, Katherine Crowson, Ludwig Schmidt, Robert Kaczmarczyk, and Jenia Jitsev. LAION-5b: An open large-scale dataset for training next generation image-text models. In NeurIPS Datasets and Benchmarks, 2022. 20

[80] Nian Shao, Xian Li, and Xiaofei Li. Fine-tune the pretrained atst model for sound event detection. In ICASSP 2024-2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 911–915. IEEE, 2024. 21

[81] Bowen Shi, Andros Tjandra, John Hoffman, Helin Wang, Yi-Chiao Wu, Luya Gao, Julius Richter, Matt Le, Apoorv Vyas, Sanyuan Chen, Christoph Feichtenhofer, Piotr Dollár, Wei-Ning Hsu, and Ann Lee. Sam-audio: Segment anything in audio. 2025.

[82] Khurram Soomro, Amir Roshan Zamir, and Mubarak Shah. UCF101: A dataset of 101 human actions classes from videos in the wild. arXiv:1212.0402, 2012. 12

[83] Jianlin Su, Yu Lu, Shengfeng Pan, Bo Wen, and Yunfeng Liu. RoFormer: Enhanced transformer with rotary position embedding. Neurocomputing, 2024. 6, 26

[84] Quan Sun, Yuxin Fang, Ledell Wu, Xinlong Wang, and Yue Cao. EVA-CLIP: Improved training techniques for clip at scale. arXiv:2303.15389, 2023. 20

[85] Shengbang Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Manoj Middepogu, Sai Charitha Akula, Jihan Yang, Shusheng Yang, Adithya Iyer, Xichen Pan, Ziteng Wang, Rob Fergus, Yann LeCun, and Saining Xie. Cambrian-1: A fully open, vision-centric exploration of multimodal llms. In NeurIPS, 2024. 20

[86] Michael Tschannen, Manoj Kumar, Andreas Steiner, Xiaohua Zhai, Neil Houlsby, and Lucas Beyer. Image captioners are scalable vision learners too. In NeurIPS, 2023. 20

[87] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, Olivier Hénaff, Jeremiah Harmsen, Andreas Steiner, and Xiaohua Zhai. SigLIP 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. arXiv:2502.14786, 2025. 11, 12

[88] Nicolas Turpault, Romain Serizel, Ankit Shah, and Justin Salamon. DESED\_public\_eval. https://doi.org/10.5281/zenodo.3588172, 2019. Dataset. Creative Commons Attribution 4.0 International (CC-BY 4.0). 17

[89] Nicolas Turpault, Romain Serizel, Ankit Parag Shah, and Justin Salamon. Sound event detection in domestic environments with weakly labeled data and soundscape synthesis. In Workshop on Detection and Classification of Acoustic Scenes and Events, 2019. 3, 17, 18, 21

[90] George Tzanetakis and Perry Cook. Musical genre classification of audio signals. IEEE Transactions on Speech and Audio Processing, 10(5):293–302, 2002. 10, 11

[91] Apoorv Vyas, Bowen Shi, Matthew Le, Andros Tjandra, Yi-Chiao Wu, Baishan Guo, Jiemin Zhang, Xinyue Zhang, Robert Adkins, William Ngan, Jeff Wang, Ivan Cruz, Bapi Akula, Akinniyi Akinyemi, Brian Ellis, Rashel Moritz, Yael Yungster, Alice Rakotoarison, Liang Tan, Chris Summers, Carleigh Wood, Joshua Lane, Mary Williamson, and Wei-Ning Hsu. Audiobox: Unified audio generation with natural language prompts, 2023. 4

[92] Bo Wan, Michael Tschannen, Yongqin Xian, Filip Pavetic, Ibrahim M Alabdulmohsin, Xiao Wang, André Susano Pinto, Andreas Steiner, Lucas Beyer, and Xiaohua Zhai. LocCa: Visual pretraining with location-aware captioners. In NeurIPS, 2024. 20

[93] Xin Wang, Jiawei Wu, Junkun Chen, Lei Li, Yuan-Fang Wang, and William Yang Wang. Vatex: A large-scale, high-quality multilingual dataset for video-and-language research. In Proceedings of the IEEE/CVF international conference on computer vision, pages 4581–4591, 2019. 12

[94] Yi Wang, Kunchang Li, Xinhao Li, Jiashuo Yu, Yinan He, Guo Chen, Baoqi Pei, Rongkun Zheng, Zun Wang, Yansong Shi, Tianxiang Jiang, Songze Li, Jilan Xu, Hongjie Zhang, Yifei Huang, Yu Qiao, Yali Wang, and Limin Wang. InternVideo2: Scaling foundation models for multimodal video understanding. In ECCV, 2024. 1, 2, 11, 12, 20, 21

[95] Benjamin Warner, Antoine Chaffin, Benjamin Clavié, Orion Weller, Oskar Hallström, Said Taghadouini, Alexis Gallagher, Raja Biswas, Faisal Ladhak, Tom Aarsen, Nathan Cooper, Griffin Adams, Jeremy Howard, and

Iacopo Poli. Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL), Long Papers, Vienna, Austria, 2025. 5, 17, 28

[96] Yusong Wu\*, Ke Chen\*, Tianyu Zhang\*, Yuchen Hui\*, Taylor Berg-Kirkpatrick, and Shlomo Dubnov. Large-scale contrastive language-audio pretraining with feature fusion and keyword-to-caption augmentation. In IEEE International Conference on Acoustics, Speech and Signal Processing, ICASSP, 2023. 1, 2, 10, 11, 20, 25, 30

[97] Yusong Wu, Christos Tsirigotis, Ke Chen, Cheng-Zhi Anna Huang, Aaron Courville, Oriol Nieto, Prem Seetharaman, and Justin Salamon. SED-augmented adobe audition sound effects dataset (ASFX-SED). https://doi.org/10.5281/zenodo.15866339, 2025. Dataset. Adobe Research License. 17

[98] Yusong Wu, Christos Tsirigotis, Ke Chen, Cheng-Zhi Anna Huang, Aaron Courville, Oriol Nieto, Prem Seetharaman, and Justin Salamon. FLAM: Frame-wise language-audio modeling. In ICML, 2025. 17, 18, 21

[99] Hu Xu, Po-Yao Huang, Xiaoqing Ellen Tan, Ching-Feng Yeh, Jacob Kahn, Christine Jou, Gargi Ghosh, Omer Levy, Luke Zettlemoyer, Wen tau Yih, Shang-Wen Li, Saining Xie, and Christoph Feichtenhofer. Altogether: Image captioning via re-aligning alt-text. In EMNLP, 2024. 20

[100] Hu Xu, Saining Xie, Xiaoqing Ellen Tan, Po-Yao Huang, Russell Howes, Vasu Sharma, Shang-Wen Li, Gargi Ghosh, Luke Zettlemoyer, and Christoph Feichtenhofer. Demystifying clip data. In ICLR, 2024. 1, 8, 20

[101] Jun Xu, Tao Mei, Ting Yao, and Yong Rui. MSR-VTT: A large video description dataset for bridging video and language. In CVPR, 2016. 10, 12, 20, 28

[102] Jin Xu, Zhifang Guo, Hangrui Hu, Yunfei Chu, Xiong Wang, Jinzheng He, Yuxuan Wang, Xian Shi, Ting He, Xinfa Zhu, Yuanjun Lv, Yongqi Wang, Dake Guo, He Wang, Linhan Ma, Pei Zhang, Xinyu Zhang, Hongkun Hao, Zishan Guo, Baosong Yang, Bin Zhang, Ziyang Ma, Xipin Wei, Shuai Bai, Keqin Chen, Xuejing Liu, Peng Wang, Mingkun Yang, Dayiheng Liu, Xingzhang Ren, Bo Zheng, Rui Men, Fan Zhou, Bowen Yu, Jianxin Yang, Le Yu, Jingren Zhou, and Junyang Lin. Qwen3-omni technical report. arXiv preprint arXiv:2509.17765, 2025. 20

[103] Junichi Yamagishi, Christophe Veaux, and Kirsten MacDonald. Cstr vctk corpus: English multi-speaker corpus for cstr voice cloning toolkit. In Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 2019. 10, 11

[104] Zhenhui Ye, Rongjie Huang, Yi Ren, Ziyue Jiang, Jinglin Liu, Jinzheng He, Xiang Yin, and Zhou Zhao. CLAPSpeech: Learning prosody from text context with contrastive language-audio pre-training. In Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 9317–9331, Toronto, Canada, 2023. Association for Computational Linguistics. 1, 10

[105] Ching-Feng Yeh, Po-Yao Huang, Vasu Sharma, Shang-Wen Li, and Gargi Gosh. Flap: Fast language-audio pre-training. In 2023 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU), pages 1–8, 2023. 20

[106] Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. CoCa: Contrastive captioners are image-text foundation models. TMLR, 2022. 20

[107] Chien yu Huang, Wei-Chih Chen, Shu wen Yang, Andy T. Liu, Chen-An Li, Yu-Xiang Lin, Wei-Cheng Tseng, Anuj Diwan, Yi-Jen Shih, Jiatong Shi, William Chen, Chih-Kai Yang, Wenze Ren, Xuanjun Chen, Chi-Yuan Hsiao, Puyuan Peng, Shih-Heng Wang, Chun-Yi Kuan, Ke-Han Lu, Kai-Wei Chang, Fabian Ritter-Gutierrez, Kuan-Po Huang, Siddhant Arora, You-Kuan Lin, Ming To Chuang, Eunjung Yeo, Kalvin Chang, Chung-Ming Chien, Kwanghee Choi, Jun-You Wang, Cheng-Hsiu Hsieh, Yi-Cheng Lin, Chee-En Yu, I-Hsiang Chiu, Heitor R. Guimarães, Jionghao Han, Tzu-Quan Lin, Tzu-Yuan Lin, Homu Chang, Ting-Wu Chang, Chun Wei Chen, Shou-Jen Chen, Yu-Hua Chen, Hsi-Chun Cheng, Kunal Dhawan, Jia-Lin Fang, Shi-Xin Fang, Kuan-Yu Fang Chiang, Chi An Fu, Hsien-Fu Hsiao, Ching Yu Hsu, Shao-Syuan Huang, Lee Chen Wei, Hsi-Che Lin, Hsuan-Hao Lin, Hsuan-Ting Lin, Jian-Ren Lin, Ting-Chun Liu, Li-Chun Lu, Tsung-Min Pai, Ankita Pasad, Shih-Yun Shan Kuan, Suwon Shon, Yuxun Tang, Yun-Shao Tsai, Jui-Chiang Wei, Tzu-Chieh Wei, Chengxi Wu, Dien-Ruei Wu, Chao-Han Huck Yang, Chieh-Chi Yang, Jia Qi Yip, Shao-Xiang Yuan, Vahid Noroozi, Zhehuai Chen, Haibin Wu, Karen Livescu, David Harwath, Shinji Watanabe, and Hung yi Lee. Dynamic-superb phase-2: A collaboratively expanding benchmark for measuring the capabilities of spoken language models with 180 tasks, 2025. 10, 11, 28

[108] Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and Lucas Beyer. Sigmoid loss for language image pre-training. In ICCV, 2023. 7, 8, 20

[109] Yuhao Zhang, Hang Jiang, Yasuhide Miura, Christopher D. Manning, and Curtis P. Langlotz. Contrastive learning of medical visual representations from paired images and text. In MLHC, 2022. 20

[110] Long Zhao, Nitesh Bharadwaj Gundavarapu, Liangzhe Yuan, Hao Zhou, Shen Yan, Jennifer J. Sun, Luke Friedman, Rui Qian, Tobias Weyand, Yue Zhao, Rachel Hornung, Florian Schroff, Ming Yang, David A. Ross, Huisheng Wang, Hartwig Adam, Mikhail Sirotenko, Ting Liu, and Boqing Gong. VideoPrism: A foundational visual encoder for video understanding. In ICML, 2024. 11

[111] Bin Zhu, Bin Lin, Munan Ning, Yang Yan, Jiaxi Cui, Wang HongFa, Yatian Pang, Wenhao Jiang, Junwu Zhang, Zongwei Li, Cai Wan Zhang, Zhifeng Li, Wei Liu, and Li Yuan. Languagebind: Extending video-language pretraining to n-modality by language-based semantic alignment, 2023. 1, 2, 10, 11, 12, 21, 30, 31

[112] Haina Zhu, Yizhi Zhou, Hangting Chen, Jianwei Yu, Ziyang Ma, Rongzhi Gu, Yi Luo, Wei Tan, and Xie Chen. Muq: Self-supervised music representation learning with mel residual vector quantization. arXiv preprint arXiv:2501.01108, 2025. 20
