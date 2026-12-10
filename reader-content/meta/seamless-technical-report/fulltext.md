---
id: meta:seamless-technical-report
title: Seamless: Multilingual Expressive and Streaming Speech Translation
source_url: https://arxiv.org/abs/2312.05187
source_sha256: 0cdd32197ea09ea3625d45c6573c54d181c532d67d6a5c1075a2b7cc92001474
ocr_sha256: f87bae34a8e33043fd3e5cd3e8d25725be717e4bbe1b2b021b3021d9c30a014b
---

# Seamless:

# Multilingual Expressive and Streaming Speech Translation

Seamless Communication, Loïc Barrault\*, Yu-An Chung\*, Mariano Coria Meglioli\*, David Dale\*, Ning Dong\*, Mark Duppenthaler\*, Paul-Ambroise Duquenne\*‡, Brian Ellis\*, Hady Elsahar\*, Justin Haaheim\*, John Hoffman\*, Min-Jae Hwang\*, Hirofumi Inaguma\*, Christopher Klaiber\*, Ilia Kulikov\*, Pengwei Li\*, Daniel Licht\*, Jean Maillard\*, Ruslan Mavlyutov\*, Alice Rakotoarison\*, Kaushik Ram Sadagopan\*, Abinesh Ramakrishnan\*, Tuan Tran\*, Guillaume Wenzek\*, Yilin Yang\*, Ethan Ye\*, Ivan Evtimov, Pierre Fernandez, Cynthia Gao, Prangthip Hansanti, Elahe Kalbassi, Amanda Kallet, Artyom Kozhevnikov, Gabriel Mejia Gonzalez, Robin San Roman, Christophe Touret, Corinne Wong, Carleigh Wood, Bokai Yu, Pierre Andrews†, Can Balioglu†, Peng-Jen Chen†, Marta R. Costa-jussà†, Maha Elbayad†, Hongyu Gong†, Francisco Guzmán†, Kevin Heffernan†, Somya Jain†, Justine Kao†, Ann Lee†, Xutai Ma†, Alex Mourachko†, Benjamin Peloquin†, Juan Pino†, Sravya Popuri†, Christophe Ropers†, Safiyyah Saleem†, Holger Schwenk†, Anna Sun†, Paden Tomasello†, Changhan Wang†, Jeff Wang†, Skyler Wang†§, Mary Williamson†

FAIR at Meta, $\ddagger$ INRIA, $\S$ UC Berkeley

\*Equal contribution, alphabetical order

$^{\dagger}$ Research and engineering leadership—equal contribution, alphabetical order.

Recent advancements in automatic speech translation have dramatically expanded language coverage, improved multimodal capabilities, and enabled a wide range of tasks and functionalities. That said, large-scale automatic speech translation systems today lack key features that help machine-mediated communication feel seamless when compared to human-to-human dialogue. In this work, we introduce a family of models that enable end-to-end expressive and multilingual translations in a streaming fashion. First, we contribute an improved version of the massively multilingual and multimodal SEAMLESSM4T model—SEAMLESSM4T v2. This newer model, incorporating an updated UNITY2 framework, was trained on more low-resource language data. The expanded version of SEAMLESSALIGN adds 114,800 hours of automatically aligned data for a total of 76 languages. SEAMLESSM4T v2 provides the foundation on which our two newest models, SEAMLESSEXPRESSIVE and SEAMLESSSTREAMING, are initiated. SEAMLESSEXPRESSIVE enables translation that preserves vocal styles and prosody. Compared to previous efforts in expressive speech research, our work addresses certain underexplored aspects of prosody, such as speech rate and pauses, while also preserving the style of one's voice. As for SEAMLESSSTREAMING, our model leverages the Efficient Monotonic Multihead Attention (EMMA) mechanism to generate low-latency target translations without waiting for complete source utterances. As the first of its kind, SEAMLESSSTREAMING enables simultaneous speech-to-speech/text translation for multiple source and target languages. To understand the performance of these models, we combined novel and modified versions of existing automatic metrics to evaluate prosody, latency, and robustness. For human evaluations, we adapted existing protocols tailored for measuring the most relevant attributes in the preservation of meaning, naturalness, and expressivity. To ensure that our models can be used safely and responsibly, we implemented the first known red-teaming effort for multimodal machine translation, a system for the detection and mitigation of added toxicity, a systematic evaluation of gender bias, and an inaudible localized watermarking mechanism designed to dampen the impact of deepfakes. Consequently, we bring major components from SEAMLESSEXPRESSIVE and SEAMLESSSTREAMING together to form SEAMLESS, the first publicly available system that unlocks expressive cross-lingual communication in real-time. In sum, SEAMLESS gives us a pivotal look at the technical foundation needed to turn the Universal Speech Translator from a science fiction concept into a real-world technology. Finally, contributions in this work—including models, code, and a watermark detector—are publicly released and accessible at the link below.

Date: November 30, 2023
Correspondence: Xutai Ma at xutaima@meta.com
Code: https://github.com/facebookresearch/seamless\_communication

## Contents

1 Introduction 3
2 Beyond Words: Expressive and Streaming Speech-to-Speech Translation 5
2.1 Towards Naturalistic Speech-to-Speech Translation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
2.2 Expressive and Streaming S2ST Today . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 7
2.3 Overview of Model Capabilities & Languages 9
3 SEAMLESSM4T v2 12
3.1 Data for Speech Translation 13
3.2 Pre-Training 16
3.3 Predicting Units with UNITY2 17
3.4 S2ST Training Setup. 20
3.5 Results and Discussion 21
4 SEAMLESSEXPRESSIVE 25
4.1 Expressive Speech-to-Speech Translation Data 25
4.2 Expressive Modeling 31
4.3 Experimental Setup 36
4.4 Results and Discussion 38
4.5 Ablation Study 41
5 SEAMLESSSTREAMING 45
5.1 Efficient Monotonic Multihead Attention (EMMA) 45
5.2 Experimental Setup 47
5.3 Results and Discussion 49
6 SEAMLESS 52
6.1 Architecture 53
6.2 Results and Discussion 53
7 Automatic and Human Evaluation 56
7.1 Automatic Expressivity Metrics 56
7.2 Robustness Automatic Evaluation 58
7.3 Human Evaluation 59
8 Responsible AI 66
8.1 Red Teaming 67
8.2 Toxicity 70
8.3 Gender Bias 77
8.4 Localized Watermarking 79
9 Social Impact & Conclusion 83
9.1 Naturalistic Translations & Experiential Futures 83
9.2 Ethical Considerations & Future Work 84
Appendices 101

## 1 Introduction

German literary critic Friedrich Schlegel once said, “What is lost in the good or excellent translation is precisely the best.” When applied to speech, this sentiment implies that even when a translation accurately renders the semantic meaning of an utterance, certain defining elements of speech may be lost in the process (Schuller et al., 2013).

While the specific constituents of what Schlegel deemed the best are open for interpretation, the speech translation research community has long homed in on two components: the indexical (i.e., components marking the characteristics of a person) and pragmatical (i.e., the way communication works in social situations) components of speech that make human communication what it is. For speech to be natural, it relies on the indexical or revelatory nature of the human voice (Costello, 2000). A speech translation system that incorporates features that help a listener make inferences about a speaker's personhood bolsters the naturalness of a machine-mediated interaction (Waytz et al., 2014). Preserving vocal style also involves capturing the prosodic elements of speech (e.g., pitch, stress, rhythm), which are key in facilitating the expression of meaning, emotions, and intent (Aguero et al., 2006; Anumanchipalli et al., 2012). Next, human speech and translation are sensitive to pragmatic nuances such as turn-taking and timing controls (Cokely, 1986; Levinson, 2016). Picture how human simultaneous interpreters work: they find just the right balance between low-latency and accurate translations. Waiting too long stifles the flow of communication, while going too fast compromises the overall quality of a translation.

Existing research efforts aimed at preserving these intrinsically human features in translation have led to the independent development of expressive and streaming speech-to-speech translation (S2ST) systems. On the expressive front, recent advances in text-to-speech synthesis have integrated voice style transfer via speech language model (Wang et al., 2023a; Kharitonov et al., 2022), flow matching (Le et al., 2023) and diffusion model (Shen et al., 2023). These approaches subsequently inspired S2ST models designed to preserve the source speech's vocal style and style qualities with a cascaded architecture. Despite these advances, an open, comprehensive S2ST system capturing semantic translation, rhythm, pauses, and sentence-level preservation of the style of one's voice has yet to be realized. Streaming wise, recent efforts have explored how different simultaneous translation policies (e.g., rule-based or learnable policies) could be deployed to produce systems that strike a balance between low latency and high-quality translations (Ma et al., 2019a; Arivazhagan et al., 2019; Ma et al., 2020c). That said, existing research investments in streaming have homed in on speech-to-text translation (S2TT), and the few that are S2ST compatible are limited in language coverage. Moreover, most streaming translation systems focus on bilingual communication, limiting their utility in contexts where a group of speakers converse in multiple different languages.

To advance research in multilingual expressive and streaming speech translation, we introduce SeamlessM4T v2, SeamlessExpressive, and SeamlessStreaming. SEAMLESSM4T v2 is the foundational multilingual and multimodal model on which the latter two models are initialized. As an improved version of SEAMLESSM4T, SEAMLESSM4T v2 delivers state-of-the-art semantic accuracy across different speech and text translation tasks while supporting nearly 100 languages as input speech or text. This new version features multitask-UNITY2 with its non-auto-regressive unit decoder and hierarchical upsampling, making predicting units much more data-efficient. The new w2v-BERT 2.0 speech encoder of SEAMLESSM4T v2 was pre-trained on 4.5M hours of unlabeled audio data, and the multitask model was finetuned with more supervision from automatically aligned pairs to boost SEAMLESSM4T v2's performance on low-resource languages. Built using commissioned and publicly available datasets, SEAMLESSEXPRESSIVE enables translation that preserves vocal style and prosody (e.g., rhythm and tone). The model supports translations from and into English in five languages. To our knowledge, SEAMLESSEXPRESSIVE is the first model to enable expressive S2ST from and into English and supports underexplored aspects of prosody such as speech rate and pauses. Our SEAMLESSSTREAMING model leverages the Efficient Monotonic Multihead Attention (EMMA) (Ma et al., 2023) mechanism to generate low-latency target translations without waiting for complete source utterances. As the first of its kind to provide many-to-many translations in a simultaneous manner, SEAMLESSSTREAMING supports the same language coverage as the scale of SEAMLESSM4T v2 in ASR, S2TT, and S2ST tasks.

To comprehensively evaluate our systems, we combined existing and newly developed metrics (Section 9.2). For expressivity, we developed two new automatic metrics that measure prosody—AutoPCP and a rhythm evaluation toolkit. For human evaluation, we used Cross-lingual Semantic Textual Similarity (XSTS) (Licht et al., 2022) to measure semantics, Mean Opinion Score (MOS) to measure the speech quality of all of our models, and a modified version of the Prosodic Consistency Protocol (PCP) (Huang et al., 2023) to measure the extent to which the expressive qualities in source and target audio are matched. For latency, we used Ending Offset (see Section 5.2.3) for speech output (i.e., the time between when a person finishes speaking and the last translated speech being generated) and an adapted version of Average Lagging (Ma et al., 2019a, 2020b) (i.e., a metric that quantifies the degree to which a listener is out of sync with a speaker with regards to the number of seconds in the source speech) and Length-Adaptive Average Lagging (Papi et al., 2022) for text output. Moreover, we used well-known metrics such as BLEU, chrF, and BLASER 2.0 to measure translation quality automatically. Lastly, we tested for robustness towards noise and vocal style variations.

![](images/b7b2151bb02bbdc006d78cbce0cfcff0eb0e1ff744f8e106c045e3e3a43a3957.webp)  
Figure 1 - An overview of the technical components of SEAMLESS and how they fit together.

To ensure that our models are built safely and ethically, we took a four-pronged approach to Responsible AI by implementing 1) the first known red-teaming effort for machine translation, 2) added-toxicity detection and mitigation, 3) a systematic evaluation of gender bias, and 4) an inaudible, localized watermarking mechanism named SEAMLESSWM. We also introduce the new concept of a metric card (Section 9.2) that compiles details of our evaluation and Responsible AI metrics.

Combining these building blocks, our unified model Seamless (comprising of SEAMLESSEXPRESSIVE and SEAMLESSSTREAMING) marks the first publicly available system that unlocks expressive cross-lingual communication in real-time (see Figure 1). Crucially, SEAMLESS gives us a pivotal look at the technical foundation needed to transform the Universal Speech Translator from a science fiction concept to a real-world technology. To spur further research into related domains and make our work available to the various communities that could benefit from our effort, we publicly release the following at https://github.com/facebookresearch/seamless\_communication:

\- Models & code: SEAMLESSM4T v2, SEAMLESSEXPRESSIVE, SEAMLESSSTREAMING, and SEAMLESS models

\- Automatically aligned data models, code, and metadata: SEAMLESSALIGN data and SONAR speech encoders

\- Evaluation tools: AutoPCP, rhythm evaluation toolkit, and a multilingual alignment extraction toolkit based on the UnitY2 aligner

\- Responsible AI tools: SEAMLESSWM detector

The rest of the article is structured as follows: Section 2 contextualizes the sociotechnical need for expressive and streaming speech translation via an interview study with users who experience language barriers in their day-to-day lives. Then, it outlines existing technical efforts that tackle this issue, followed by a list of tasks and languages our models support. Section 3 details the various improvements made to SEAMLESSM4T to create SEAMLESSM4T v2. Section 4 and Section 5 detail the data and modeling techniques devised to train models that supports both expressive and streaming multilingual translations. Section 6 reports how we bring SEAMLESSEXPRESSIVE and SEAMLESSSTREAMING together to form SEAMLESS. Subsequently,

Section 7 documents the automatic and human evaluation of our translation outputs, and the robustness of our models in various settings. Section 8 homes in on our Responsible AI effort, where we provide details on our red-teaming, added toxicity detection and mitigation, gender bias evaluation, and watermarking efforts. Finally, we conclude in Section 9, where we discuss the social impact of our work and offer a forward-looking perspective on how SEAMLESS could spearhead the transformation of multilingual communication in the near future.

## 2 Beyond Words: Expressive and Streaming Speech-to-Speech Translation

In this section, we discuss the sociotechnical need for and the current technical landscape behind developing systems that facilitate expressive and streaming speech-to-speech translation. Then, we outline our contributions by summarizing the capabilities and language coverage for each of our models.

### 2.1 Towards Naturalistic Speech-to-Speech Translation

For long, investments in natural language processing (NLP) and machine translation research have coalesced around the text modality (NLLB Team et al., 2022; Seamless Communication et al., 2023). While this has given rise to systems that help us translate books, webpages, and text messages, speech translation has lagged behind in terms of language coverage and performance. As a denser modality, the very paralinguistic features (e.g., prosody, tone, timing controls, etc.) that make speech challenging from a computational perspective are also why S2ST systems are filled with promises (Kraut et al., 1992; Nakamura, 2009). The consummate system, which resembles the fictional Universal Speech Translator in Star Trek, would seamlessly offer expressive and real-time translation without excessive tinkering. Fading into the background, such a tool would provide utility without the drawbacks of existing paradigms—from waiting for translations to begin only after the completion of a sentence (i.e., offline systems that perform consecutive translations) to monotonic outputs lacking in character.

To better understand user needs when it comes to speech translation, we ground our research on the lived experiences of individuals who are dependent on translation technologies in their everyday lives. While many people use translation technologies while traveling or for other recreational purposes, this group of individuals relies on them for essential information gathering and communication. Accordingly, we interviewed 34 participants from diverse immigrant backgrounds to understand present limitations in real-world deployments of S2ST systems. The goal of this study was to understand how our interviewees, who are either Mandarin or Spanish speakers with limited English proficiency, navigate everyday communication in the United States. The narratives drawn from these interviews not only spotlight the integral role of machine translation in achieving everyday goals, but they give us an empirical window into how S2ST systems designed with naturalistic communication (i.e., with expressivity and streaming) in mind could help this population gain confidence in self-expression and spur further integration into mainstream society.

#### 2.1.1 Meeting translation needs

As well documented by previous research, low proficiency in the languages of the receiving societies is a major source of anxiety and stress for many immigrants (Ding and Hargraves, 2009; Lueck and Wilson, 2011; Delander et al., 2005). Aside from acquiring language proficiency through learning, many tap into other strategies to bridge communication gaps (Hutchins, 2009; Orellana et al., 2003). In our interviews, we find that while most participants rely on both their personal networks and translation applications in their everyday lives, most day-to-day translation work is conducted by the latter (especially for those with higher degrees of technological literacy). Moreover, even though many commercially available translation platforms support both text and speech translation, the bulk of the translation tasks our participants perform via apps remain text-centric (i.e., translating emails, work-related documents, etc.).

This observation does not suggest that text-based translation needs supplant speech-based ones. The disparity could largely be attributed to the performance delta between text and speech-based translation tools and the lack of familiarity with speech translation functions in widely adopted translation platforms (Seamless

Communication et al., 2023). Compared to speech translation systems, text-based tools have enjoyed deeper maturity and commercial viability. User familiarity, alongside greater confidence levels in the generated outputs, drives more users to deploy text-based systems even in contexts where speech is used. It is, for example, more common for participants $n=26/34$ to translate subtitles rather than audio speech when watching the news or television shows (even though the translation apps they use support both text and speech translation). One participant added that “speech translation just feels foreign” and that they would probably engage with it more if they saw more people using it. This is a sentiment that reverberated across the sample population.

#### 2.1.2 Real-time translation in synchronous contexts

Despite heavy reliance on text-based translation, many participants yearn for reliable speech translation systems to help them in real time. In fact, 20 of the 34 interviewees have previously used commercially available translation platforms supporting speech. That said, using translation apps to perform consecutive speech translations was universally regarded as a workaround in time-sensitive situations, an imperfect solution to a problem. A Mandarin speaker, for example, describes a recent incident when checking out at a local grocer: “I had to give the cashier the phone, ask her to direct her question to it, and then wait for the app to translate. You can tell people around me were a little annoyed.”

For all interviewees, real-time translation would be particularly handy in social situations that require synchronous communication, whether it is face-to-face or digitally mediated. For instance, even though one could rely on text translation to render a menu legible, conversing with or responding to questions from a server poses an issue. Barriers like this not only adversely affect self-esteem but also prevent many participants from partaking in new social or cultural experiences. One participant notes that even if a speech translation system does not enable bidirectional communication, having the capability to interpret a question as it is being asked would be helpful, later adding: “at least I could gesture back or use simple English to tell someone what I want.”

For some, the lack of reliable S2ST compels them to rely on family, friends, or coworkers to help meet cross-lingual conversational needs in both informal and professional settings (Orellana et al., 2003). However, having network resources to tap into this social workaround is not a given, and even those who have access to cultural brokers (Sánchez and Orellana, 2006) express that this form of linguistic dependency stifles integration into their receiving society. In light of these constraints, one participant fantasizes that having a tool that “translates like a human, especially in circumstances where human interpreters are unavailable, could be a game-changer.”

#### 2.1.3 Expressive translation and the preservation of vocal style & prosody

When probed on what the next generation of speech-translation technologies should look like, many participants stress that beyond simultaneous translation, future systems should enable them to communicate naturally. For them, natural communication could be interpreted in many ways—from using slang or idioms to not slowing down when directing input at a translating app. That said, the most commonly shared conceptualization $n=29/34$ of naturalness is for S2ST systems to support prosodic preservation and the preservation of the style of one's voice.

If text directs more attention to the content of a message, then speech more deeply emphasizes the person behind an utterance (Kraut et al., 1992). The desire for translation outputs to reflect speaker characteristics, as framed by an interviewee, suggests that S2ST systems can do way more than convey semantic information (Huang et al., 2023). Without encoding the expressive nature of speech, many participants express that a major fear of engaging with S2ST in their day-to-day lives is the risk of misaligned intent. Consider this comment by a Mandarin speaker: “Imagine if I wanted to say something sarcastically. If the system does not translate that properly, it could lead to miscommunication and misunderstandings.”

Extending this sentiment, other participants noted that faithfully reproducing vocal style and prosody in their speech breathes character into their self-expression, giving listeners a more comprehensive sense of their intent (Du et al., 2021). According to a Spanish-speaking participant, systems that go beyond just words can deeply transform the quality of cross-lingual communication: “Our tone is a part of our personality, and it changes based on context and the language we are speaking. It's also a matter of candor when we speak Spanish. We get very passionate."

Reverberating across the interviews is the view that translation systems that deliver language coverage, expressivity, and streaming could serve as a unique tool that helps them better integrate into everyday society. Equipping those with language barriers with the ability to communicate in real-time without erasing their individuality could make prosaic activities like ordering food, communicating with a shopkeeper, or scheduling a medical appointment—all of which abilities non-immigrants take for granted—more ordinary.

### 2.2 Expressive and Streaming S2ST Today

Having explored the social need behind expressive and streaming S2ST systems, we now review existing efforts directed at these research areas.

#### 2.2.1 Expressive systems

Expressive speech systems have long been of technical interest to researchers in a multidisciplinary context. Combining linguistics insights and computational methods, developing systems that can accurately produce humanlike utterances both at the semantic and paralinguistics levels becomes ever more pressing as the volume of auditory content (i.e., podcasts, audiobooks, short-form videos, etc.) and voice-assisted technologies (e.g., smart home systems, autonomous driving voice controls, etc.) are on the rise. As a technical foundation, expressive speech systems could meaningfully augment the performance of a wide variety of technologies, ranging from robotics to digital assistants.

In the translation context, expressive speech preservation with conventional cascaded S2ST systems can be realized in several ways. To preserve pre-defined word or token-level paralinguistic characteristics such as emphasis, automatic speech recognition systems (ASR) need to transcribe speech not only into text but also into pre-defined prosody labels. Subsequently, a machine translation model then translates or maps these prosody labels from the source to the target text. Finally, a text-to-speech synthesis (TTS) model synthesizes the speech output with the corresponding labels (Aguero et al., 2006; Do et al., 2017). For this pipeline to work, parallel data with aligned prosody labels is necessary.

To achieve sentence-level preservation of the style of one's voice, TTS systems supporting cross-lingual transfer through a set of embeddings that disentangle speech nuances such as semantics (i.e., characters or phonemes), stress or tone, vocal styles, and language are typically required (Liu and Mak, 2019; Casanova et al., 2022). Recent advances in TTS have enabled voice style transfer through prompting via speech language model (Wang et al., 2023a), flow matching (Le et al., 2023), and diffusion model (Shen et al., 2023). Notably, TTS models can now be trained on non-parallel multilingual datasets and achieve cross-lingual transfer when stacked with translation models that predict semantic units (Borsos et al., 2023; Rubenstein et al., 2023a; Dong et al., 2023; Wang et al., 2023c). Relatedly, voice-aligned speech could be generated with controllable TTS models, and such data enables the training of direct S2ST systems that support translations from source speech into target speech with a consistent vocal style (Jia et al., 2022a).

Despite the recent advancements in TTS and direct S2ST (Zhang et al., 2023b; Rubenstein et al., 2023a), a comprehensive S2ST system capturing semantic translation, rhythm, pauses, and sentence-level preservation of the style of one's voice have yet to be realized. Our work explicitly tackles preserving all such features in S2ST under a unified framework. To build our model, we first focused on addressing S2ST data paucity with aligned prosodic patterns and systematic evaluation methods. Signal-based objective metrics, such as mel-cepstral distortion (MCD), exist for TTS systems, but parallel S2ST data with aligned prosody and voice style are hard to come by (Neubig et al., 2014; Jia et al., 2022b; Ward et al., 2023). To rectify this, we devised data and textless vocal style conversion strategies to build parallel S2ST data with aligned expressivity and reference-free cross-lingual automatic evaluation methods that focus on the prosodic aspects of speech.

#### 2.2.2 Streaming systems

In contrast to offline systems, which only start translating after the completion of a sentence, streaming systems translate as source utterances are being produced (Cho and Esipova, 2016). The biggest technical challenge of effective streaming is striking a balance between low latency and translation quality. More specifically, a system with very low latency may miss important information, rendering a translation subpar, while a system with high latency creates excessive delays, compromising the flow of a conversation. Typically empowered by simultaneous translation policies, advanced streaming S2ST systems should dynamically decide whether to translate the next token or pause translating to absorb additional contextual information.

Research into simultaneous translation policies may be categorized into two principal categories: rule-based policies (Cho and Esipova, 2016; Dalvi et al., 2018; Ma et al., 2019a) and learnable policies. The main difference between the two policies lies in how a system waits for more input before translating. Rule-based policies rely on heuristics, such as waiting for k tokens to be read before translating, while learnable policies use algorithms such reinforcement learning (Gu et al., 2017b) or monotonic attention to make this decision. Among the latter, monotonic-attention based models have been deemed to produce state-of-the-art performance in navigating the latency-quality trade-off (Raffel et al., 2017; Chiu\* and Raffel\*, 2018; Arivazhagan et al., 2019; Ma et al., 2020c). Recently, there has been a growing interest in adapting simultaneous policies to model speech inputs (Ren et al., 2020; Ma et al., 2020b, 2021; Wang et al., 2020b). To direct further attention to this underexplored area of research, recent shared tasks, such as one focused on simultaneous translation organized by the International Workshop on Spoken Language Technologies, have been established (Agarwal et al., 2023; Anastasopoulos et al., 2022, 2021; Ansari et al., 2020). These shared tasks serve as crucial avenues spurring researchers toward developing state-of-the-art models under standardized conditions.

Despite ongoing efforts dedicated to research on simultaneous translation, certain gaps require further exploration. For one, most research on streaming has focused on speech-to-text rather than speech-to-speech applications. The difference in output modality presents a technical challenge due to data and modeling constraints. Relatedly, most existing streaming models are designed in an ad hoc manner that makes them particularly sensitive to the dynamics of the offline models they are initialized on. For example, if improvements are made to a foundational offline model, it is typically quite challenging to adapt a newer streaming model to take advantage of these technical gains.

Contemporary streaming models predominantly focus on bilingual translations. However, many low-latency application scenarios consist of multiple speakers from diverse language backgrounds, calling for models that can process multilingual inputs and outputs simultaneously in an efficient manner. The development of multilingual streaming models, also an underexplored area of research, has an added advantage—cross-lingual transfer, which allows related languages to learn from one another (NLLB Team et al., 2022; Nguyen and Chiang, 2017).

Moreover, in the domain of streaming S2ST, the research has predominantly focused on a cascaded approach involving a sequential series of processing steps. However, this approach is suboptimal for real-time streaming applications, a limitation that could be alleviated by direct S2ST models (especially when the scale of training increases). Moreover, the cascaded model has issues such as compounding errors, additional disk storage, and computation time (Bentivogli et al., 2021; Seamless Communication et al., 2023). To address these issues, we combine SEAMLESSM4T v2, our multilingual and multimodal foundational model, and Efficient Monotonic Multihead Attention (EMMA), our simultaneous policy, to build a streaming translation model that performs direct translations from speech into both speech and text for many-to-many directions in real time.

#### 2.2.3 The overarching goals of this effort

In light of the gaps delineated above, our work seeks to advance speech translation in the following ways:

1. Developing key data sets and foundational models necessary to create a unified system that enables end-to-end, multilingual, and real-time speech translation that captures a broader range of vocal style and expressive preservation.

2. Expanding language coverage both in terms of the number of supported languages and translation directions when it comes to SEAMLESSSTREAMING and SEAMLESSEXPRESSIVE translation systems (i.e., going beyond translations into English by including translation from English).

3. Maintaining systematic evaluations of our systems throughout our workflow to ensure high-quality and safe performance. This allows us to understand how to direct our efforts to make both current and future iterations of our work more equitable and fair for different user populations.

### 2.3 Overview of Model Capabilities & Languages

Today, broadly accessible speech translation models cover anywhere between 21 to 113 source languages depending on the wide range of tasks involved (Zhang et al., 2023a; Rubenstein et al., 2023b). To build a unified, multimodal, and multitask model that can handle both speech and text, SEAMLESSM4T v2 covers 100 languages as speech input and 96 languages as text input. It can output 96 languages as text and 36 languages as speech. SEAMLESSEXPRESSIVE, capable of preserving rhythm, pauses, and sentence-level style of one's voice, is equipped to handle six languages—English, French, German, Italian, Mandarin, and Spanish. As for SEAMLESSSTREAMING, our low-latency model can handle the same language coverage as SEAMLESSM4T v2 on ASR, S2TT, and S2ST tasks. We summarize information on our models' supported capabilities and languages in Table 1. Further details on the table header are provided below.

Code. We represent each language with a three-letter ISO 639-3 code.

Language. There may be multiple ways to refer to the same language; due to formatting limitations, only one version is included below. The language names have been cross-referenced with major linguistic information platforms such as Ethnologue (Lewis, 2009) and Glottolog (Hammarström et al., 2022).

Script. We provide script information in ISO 15924 codes for writing systems.

Resource level. We categorize the speech resource level as high, medium, or low depending on the volume of available primary data for S2TT into English (with x the amount of primary data in hours, high if x > 1000, medium if $x \in [500, 1000]$ and low if $x \in [0, 500]$ ).

Primary data. Primary data is defined as open-source S2TT and pseudo-labeled ASR data. Absent such data, we report the language as zero-shot (when evaluating S2TT into English).

Source. We indicate whether a source language is in the speech (Sp) or text (Tx) modality, or both.

Target. We indicate whether a target language is in the speech (Sp) or text (Tx) modality, or both.

<table><tr><td rowspan="2">Code</td><td rowspan="2">Language name</td><td rowspan="2">Script</td><td rowspan="2">Resource</td><td colspan="2">M4T v2</td><td colspan="2">Streaming / Seamless</td><td colspan="2">Expressive</td></tr><tr><td>Source</td><td>Target</td><td>Source</td><td>Target</td><td>Source</td><td>Target</td></tr><tr><td>afr</td><td>Afrikaans</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>amh</td><td>Amharic</td><td>Ethi</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>arb</td><td>Modern Standard Arabic</td><td>Arab</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>ary</td><td>Moroccan Arabic</td><td>Arab</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>arz</td><td>Egyptian Arabic</td><td>Arab</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>asm</td><td>Assamese</td><td>Beng</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>ast</td><td>Asturian</td><td>Latn</td><td>zero-shot</td><td>Sp</td><td>-</td><td>Sp</td><td>-</td><td>-</td><td>-</td></tr><tr><td>azj</td><td>North Azerbaijani</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>bel</td><td>Belarusian</td><td>Cyrl</td><td>high</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>ben</td><td>Bengali</td><td>Beng</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>bos</td><td>Bosnian</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>bul</td><td>Bulgarian</td><td>Cyrl</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>cat</td><td>Catalan</td><td>Latn</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>ceb</td><td>Cebuano</td><td>Latn</td><td>zero-shot</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>ces</td><td>Czech</td><td>Latn</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>ckb</td><td>Central Kurdish</td><td>Arab</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>cmn</td><td>Mandarin Chinese</td><td>Hans, Hant</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td></tr><tr><td>cym</td><td>Welsh</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>dan</td><td>Danish</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>deu</td><td>German</td><td>Latn</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td></tr><tr><td>ell</td><td>Greek</td><td>Grek</td><td>medium</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>eng</td><td>English</td><td>Latn</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td></tr><tr><td>est</td><td>Estonian</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>eus</td><td>Basque</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>fin</td><td>Finnish</td><td>Latn</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>fra</td><td>French</td><td>Latn</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td></tr><tr><td>gaz</td><td>West Central Oromo</td><td>Latn</td><td>zero-shot</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>gle</td><td>Irish</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>glg</td><td>Galician</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>guj</td><td>Gujarati</td><td>Gujr</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>heb</td><td>Hebrew</td><td>Hebr</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>hin</td><td>Hindi</td><td>Deva</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>hrv</td><td>Croatian</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>hun</td><td>Hungarian</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>hye</td><td>Armenian</td><td>Armn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>ibo</td><td>Igbo</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>ind</td><td>Indonesian</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>isl</td><td>Icelandic</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>ita</td><td>Italian</td><td>Latn</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td></tr><tr><td>jav</td><td>Javanese</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>jpn</td><td>Japanese</td><td>Jpan</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>kam</td><td>Kamba</td><td>Latn</td><td>zero-shot</td><td>Sp</td><td>-</td><td>Sp</td><td>-</td><td>-</td><td>-</td></tr><tr><td>kan</td><td>Kannada</td><td>Knda</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>kat</td><td>Georgian</td><td>Geor</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>kaz</td><td>Kazakh</td><td>Cyrl</td><td>medium</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>kea</td><td>Kabuverdianu</td><td>Latn</td><td>zero-shot</td><td>Sp</td><td>-</td><td>Sp</td><td>-</td><td>-</td><td>-</td></tr><tr><td>khk</td><td>Halh Mongolian</td><td>Cyrl</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>khm</td><td>Khmer</td><td>Khmr</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>kir</td><td>Kyrgyz</td><td>Cyrl</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>kor</td><td>Korean</td><td>Kore</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>lao</td><td>Lao</td><td>Laoo</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>lit</td><td>Lithuanian</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>ltz</td><td>Luxembourgish</td><td>Latn</td><td>zero-shot</td><td>Sp</td><td>-</td><td>Sp</td><td>-</td><td>-</td><td>-</td></tr><tr><td>lug</td><td>Ganda</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>luo</td><td>Luo</td><td>Latn</td><td>zero-shot</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>lvs</td><td>Standard Latvian</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>mai</td><td>Maithili</td><td>Deva</td><td>zero-shot</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>mal</td><td>Malayalam</td><td>Mlym</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>mar</td><td>Marathi</td><td>Deva</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>mkd</td><td>Macedonian</td><td>Cyrl</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>mlt</td><td>Maltese</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>mni</td><td>Meitei</td><td>Beng</td><td>zero-shot</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>mya</td><td>Burmese</td><td>Mymr</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr></table>

<table><tr><td rowspan="2">Code</td><td rowspan="2">Language name</td><td rowspan="2">Script</td><td rowspan="2">Resource</td><td colspan="2">M4T v2</td><td colspan="2">Streaming/Seamless</td><td colspan="2">Expressive</td></tr><tr><td>Source</td><td>Target</td><td>Source</td><td>Target</td><td>Source</td><td>Target</td></tr><tr><td>nld</td><td>Dutch</td><td>Latn</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>nno</td><td>Norwegian Nynorsk</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>nob</td><td>Norwegian Bokmål</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>npi</td><td>Nepali</td><td>Deva</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>nya</td><td>Nyanja</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>oci</td><td>Occitan</td><td>Latn</td><td>zero-shot</td><td>Sp</td><td>-</td><td>Sp</td><td>-</td><td>-</td><td>-</td></tr><tr><td>ory</td><td>Odia</td><td>Orya</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>pan</td><td>Punjabi</td><td>Guru</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>pbt</td><td>Southern Pashto</td><td>Arab</td><td>medium</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>pes</td><td>Western Persian</td><td>Arab</td><td>low</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>pol</td><td>Polish</td><td>Latn</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>por</td><td>Portuguese</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>ron</td><td>Romanian</td><td>Latn</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>rus</td><td>Russian</td><td>Cyrl</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>slk</td><td>Slovak</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>slv</td><td>Slovenian</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>sna</td><td>Shona</td><td>Latn</td><td>zero-shot</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>snd</td><td>Sindhi</td><td>Arab</td><td>zero-shot</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>som</td><td>Somali</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>spa</td><td>Spanish</td><td>Latn</td><td>high</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td></tr><tr><td>srp</td><td>Serbian</td><td>Cyrl</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>swe</td><td>Swedish</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>swh</td><td>Swahili</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>tam</td><td>Tamil</td><td>Taml</td><td>medium</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>tel</td><td>Telugu</td><td>Telu</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>tgk</td><td>Tajik</td><td>Cyrl</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>tgl</td><td>Tagalog</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>tha</td><td>Thai</td><td>Thai</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>tur</td><td>Turkish</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>ukr</td><td>Ukrainian</td><td>Cyrl</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>urd</td><td>Urdu</td><td>Arab</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>uzn</td><td>Northern Uzbek</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>vie</td><td>Vietnamese</td><td>Latn</td><td>medium</td><td>Sp, Tx</td><td>Sp, Tx</td><td>Sp</td><td>Sp, Tx</td><td>-</td><td>-</td></tr><tr><td>xho</td><td>Xhosa</td><td>Latn</td><td>zero-shot</td><td>Sp</td><td>-</td><td>Sp</td><td>-</td><td>-</td><td>-</td></tr><tr><td>yor</td><td>Yoruba</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>yue</td><td>Cantonese</td><td>Hant</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>zlm</td><td>Colloquial Malay</td><td>Latn</td><td>low</td><td>Sp</td><td>-</td><td>Sp</td><td>-</td><td>-</td><td>-</td></tr><tr><td>zsm</td><td>Standard Malay</td><td>Latn</td><td>low</td><td>Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr><tr><td>zul</td><td>Zulu</td><td>Latn</td><td>low</td><td>Sp, Tx</td><td>Tx</td><td>Sp</td><td>Tx</td><td>-</td><td>-</td></tr></table>

Table 1 - Seamless languages. We display the language code, name, and script, as well as the speech resource level and whether the language is supported as a source or a target in the speech and/or text modalities. Zero-shot here refers to S2TT or S2ST tasks with the language in question as source.

<table><tr><td rowspan="2"></td><td colspan="5">Task Language Coverage</td></tr><tr><td>S2TT</td><td>S2ST</td><td>ASR</td><td>T2TT</td><td> $T2ST^†$ </td></tr><tr><td>Support</td><td>101-96</td><td>101-36</td><td>96</td><td>96-96</td><td>96-36</td></tr></table>

Table 2 - Coverage of the SeamlessM4T models. A list of supported tasks and their coverage expressed as $n_s - n_t$ where $n_s$ and $n_t$ are the number of languages supported as source or target respectively. $^{\dagger}$: the task of T2ST is evaluated zero-shot.

## 3 SeamlessM4T v2

The first step towards a unified SEAMLESS model, capable of expressive cross-lingual translation in real-time, starts with improving SEAMLESSM4T to give rise to SEAMLESSM4T v2 —a foundational model with state-of-the-art semantic accuracy, wide language coverage, and multitasking capabilities (from and into text or speech). In terms of coverage, SEAMLESSM4T v2 supports the same tasks as SEAMLESSM4T with the same set of languages detailed in Table 1 and summarized in Table 2.

When designing the newer version of SEAMLESSM4T, adaptability to simultaneous translation was central. Due to the length mismatch between discrete acoustic units and text semantic tokens, the T2U model of SEAMLESSM4T responsible for generating units tends to hallucinate or truncate the output. This is particularly problematic if the model is only fed partial input and is tasked with generating partial outputs for real-time applications. For this reason, we pivoted in SEAMLESSM4T v2 to non-autoregressive text-to-unit decoding in order to decouple generation from output length prediction. With this non-autoregressive T2U decoder, SEAMLESSM4T v2's S2ST inference speed has improved by 3x (see Appendix I.1) laying the ground for effective real-time translation with SEAMLESSSTREAMING.

We followed the same recipe from SEAMLESSM4T and relied on pre-training multiple blocks before finetuning them jointly as a unified model. Our unified model, previously a multitask-UNITY architecture, was upgraded to multitask-UNITY2, boasting a stronger non-autoregressive T2U model. Compared to its predecessor, UNITY2 delivers stronger T2U performance thanks to its hierarchical upsampling from subwords to characters and then to units. This upsampling makes pre-training multilingual T2U models much more data-efficient. SEAMLESSM4T v2 also used 4.5M hours of unlabeled audio data to learn its self-supervised input speech presentation with w2v-BERT 2.0 (4.5x the amount used in v1). SEAMLESSALIGN was further extended to cover more low-resource languages, enabling increased representation of these languages, ultimately improving the downstream semantic accuracy.

The key ingredients of the SEAMLESSM4T v2 recipe are:

(a) Unlabeled, human-labeled, pseudo-labeled, or automatically aligned data used in the different pre-training and finetuning stages (Section 3.1). Figure 2 gives a bird's eye view of the different sources of data and how they were used.

(b) T2TT model pre-trained on NLLB data (NLLB Team et al., 2022) in nearly 100 languages (Seamless Communication et al., 2023).

(c) Conformer speech encoder pre-trained with the w2v-BERT 2.0 algorithm. We scaled up the amount of unlabeled data from 1 million to 4.5 million hours of audio (Section 3.2.1).

(d) X2T model trained on different sources of S2TT data (human-labeled, pseudo-labeled, and automatically aligned). This model is trained with knowledge distillation to jointly support T2TT, ASR, and S2TT by combining the models from (a) and (b) (Section 3.2.2).

(e) UNITY2 based on a novel non-autoregressive T2U decoder architecture with hierarchical modeling of subword, character, and discrete units. UNITY2 relies on unsupervised multilingual character-to-unit alignment learning and introduces a novel span-based glancing for the T2U decoder (Section 3.3).

(f) Multitask-UNITY2 model finetuned on speech-to-unit data (pseudo-labeled with a teacher T2U or automatically aligned) to build on the model from (c) with a student T2U model (Section 3.4).

![](images/18a6b692d6deafdff2351780716f1755141f0dda0f17d9d4f3637caac9a71187.webp)  
Figure 2 - Data for speech translation. An overview of the pre-training and finetuning data used in SEAMLESSM4T v2.

We evaluated SEAMLESSM4T-LARGE v2 (a 2.3B-size model) across all its supported tasks [ASR, T2TT, S2TT, S2ST, T2ST (zero-shot)] and discuss its results in Section 3.5.

### 3.1 Data for Speech Translation

In speech translation, as is the case for any other sequence modeling task, achieving state-of-the-art performances hinges on the availability of high-quality paired data used for learning. In comparison to text-to-text translation (T2TT), the amount of human-labeled speech data is scarce. To address this shortage of labeled data, we leaned on three techniques from the first version of SEAMLESSM4T (Seamless Communication et al., 2023): (1) the pre-training of different submodels on richer tasks (e.g., T2TT with SEAMLESSM4T-NLLB or unlabeled audio with w2v-BERT 2.0), (2) automatically aligning pairs, and (3) pseudo-labeling ASR data. Figure 2 depicts the main building blocks of SEAMLESSM4T v2 and the different sources of data used in each pre-training or finetuning stage.

#### 3.1.1 SeamlessAlign

We improved the SONAR speech encoders and increased their language coverage to 76 languages. This resulted in an improvement not only in the quantity of data in SEAMLESSALIGN, but also its quality and representation of low-resource languages.

Extended SONAR encoders. The backbone of speech-to-text and speech-to-speech automatic alignment is a fixed-size multilingual and multimodal sentence representation with the property that similar sentences are close in that embedding space, independently of the language and modality. We used the SONAR text encoder developed by Duquenne et al. (2023b), which was already successfully deployed in Seamless Communication et al. (2023). We trained a new set of SONAR speech encoders using the same teacher-student approach to increase the language coverage from 37 to 76, again using ASR data only. We also revisited the training data mix to remove low-quality datasets after inspection. Evaluating the various iterations of the speech encoder directly in an end-to-end automatic alignment pipeline would require to perform this alignment and then train S2TT or S2ST translation system on the aligned data, potentially comparing different thresholds of the SONAR score. This is a very compute-intensive recipe. Instead, following Seamless Communication et al. (2023), we evaluated our speech encoders using the SONAR text decoder and report BLEU scores for S2TT into English as a proxy for the speech encoders' performance when used for automatically aligning pairs.

Detailed statistics for each language are shown in Tables 61 and 62 under the appendix. A summary and comparison to WHISPER-LARGE-V2 $^{1}$ is given in Table 3.

1 The new version v3 of Whisper seems to perform less well on S2TT

While our speech encoders perform less effectively than Whisper for 23 languages (mostly high-resource languages like German, French, or Russian), they perform substantially better on low-resource languages (like Icelandic, Swahili, Uzbek, and many Indian languages). Overall, the speech encoders exhibit very competitive S2TT performance. This is even more remarkable given that we used bottle-neck fixed-size representation rather than an attention mechanism, and performed fully zero-short S2TT (i.e., the speech encoder was not trained using translated data and the text decoder has never seen speech input).

<table><tr><td>Model</td><td>deu</td><td>fra</td><td>rus</td><td>arb</td><td>isl</td><td>swh</td><td>uzn</td><td>Indian</td><td>Avg</td></tr><tr><td>Whisper-LARGE-v2</td><td>34.6</td><td>32.3</td><td>27.8</td><td>25.5</td><td>9.1</td><td>7.2</td><td>6.0</td><td>13.4</td><td>19.1</td></tr><tr><td>SONAR</td><td>32.7</td><td>31.2</td><td>26.5</td><td>28.7</td><td>17.3</td><td>22.6</td><td>17.5</td><td>17.1</td><td>22.0</td></tr></table>

Table 3 - sacreBLEU scores on FLEURS test set for S2TT. The column Indian gives the average performance over 13 Indian languages (asm, ben, guj, hin, kan, mal, mar, npi, pan, snd, tel, tam and urd). The average performance is calculated over 73 languages which are supported by both models.

The speech encoders for all 76 languages are made publicly available in the SONAR repository. $^{2}$

2 https://github.com/facebookresearch/SONAR

See Appendix A for a model card.

Automatic alignment procedure. The speech encoders were subsequently used to perform speech-to-text and speech-to-speech automatic alignment, following the same process as introduced in Seamless Communication et al. (2023). Starting with 3.9 million hours of diverse raw audio originating from a publicly available repository of web data, we applied a series of preprocessing steps and segmented raw audio files into sentence-level utterances through an off-the-shelf Voice Activity Detection model (Silero, 2021). The same language identification model was subsequently used to triage segments into language buckets, and overlapping segments were formed, following the over-segmentation approach of Duquenne et al. (2021).

All segments were then embedded with SONAR encoders, and indexed with the FAISS library (Johnson et al., 2019). Alignments were formed by retrieving the nearest neighbors of all elements in the forward (source in target) and backward (target in source) directions, and keeping pairs with a margin score (Artetxe and Schwenk, 2019) higher than a threshold:

$$
\operatorname{score} (x, y) = \operatorname{margin} \left(\cos (x, y), \sum_ {z \in \mathrm{NN} _ {k} (x)} \frac {\cos (x , z)}{2 k} + \sum_ {v \in \mathrm{NN} _ {k} (y)} \frac {\cos (y , v)}{2 k}\right),\tag{1}
$$

where x and y are the source and target sentences, and $NN_{k}(x)$ denotes the k nearest neighbors of x in the other language. We set k to 16, and the use ratio margin $(a,b)=a/b$. All code for automatically aligning data is made publicly available within the STOPES library (Andrews et al., 2022). $^{3}$

3 https://github.com/facebookresearch/stopes

The amount of automatically aligned speech is given in Tables 61 and 62 in the appendix (please see the last three columns). All statistics are given with respect to a margin score threshold of 1.15. This value was obtained by limited human inspection of the aligned data and was already used in Seamless Communication et al. (2023). Overall, this new version of SEAMLESSALIGN has doubled its language coverage (from 37 to 76 languages) and incorporated 114,800 hours of additional data:

\- English speech to non-English text (S2T eng-X)—approximately 45,300 hours

\- Non-English speech to English text (S2T X-eng)—approximately 60,200 hours

\- Non-English speech to English speech (S2S)—approximately 9,300 hours

Adding such large amounts of automatically aligned data can be a substantial computational challenge. Therefore, SEAMLESSALIGN can be ranked and filtered with SONAR alignment scores.

#### 3.1.2 Pseudo-labeling

Pseudo-labeling for S2TT. Following Seamless Communication et al. (2023), we circumvented the shortage of labeled S2TT data by pseudo-labeling available ASR data with a multilingual T2TT model (Jia et al., 2019; Pino et al., 2020). In this case, we used NLLB-3.3B (NLLB Team et al., 2022) with the recommended decoding options. When using human-labeled data, we removed special tokens such as <silence> and <no-speech> from the verbatim transcriptions.

Pseudo-labeling for S2ST. Following Seamless Communication et al. (2023), we pseudo-labeled S2TT data using a text-to-unit (T2U) model. This T2U model was trained on all 36 target speech languages (Section 3.2) and can convert text into discrete units (Tjandra et al., 2019; Lee et al., 2022a,b; Zhang et al., 2022; Chen et al., 2023c). We also used the same 10K-units vocabulary from Seamless Communication et al. (2023). To extract these units, features from the $35^{\text{th}}$ layer of XLS-R-1B (Babu et al., 2022) are mapped to discrete categories with the $k$ -means algorithm ( $k = 10,000$ ). The k-means centroids resemble a codebook that maps a sequence of XLS-R speech representations into a sequence of centroid indices or acoustic units. Unlike SEAMLESSM4T where we used reduced units, in SEAMLESSM4T v2 we used non-reduced (or duplicated) units (see Section 3.3).

#### 3.1.3 Filtering

We ran the combination of human-labeled, pseudo-labeled, and automatically aligned data through a series of filters, described in detail below:

Toxicity filtering. We removed pairs with toxicity imbalance, i.e., when the difference in the number of toxic items detected in the source and target is above a certain threshold. For S2TT data, transcriptions were used as a proxy for speech input when counting toxic items. We set the imbalance threshold at 1.

Length filtering. We removed pairs in which the utterance is shorter than 0.1 seconds or longer than 50 seconds. We also removed pairs where the text is longer than 250 sub-words (based on the SEAMLESSM4T tokenizer).

Special characters filtering. We removed pairs in which the text contains more than 20% of emojis, more than 50% of punctuation, more than 50% of digits, or more than 50% of spaces.

Repetition filtering. We removed sentences with a contiguous repetition of a single character more than ten times. We additionally computed n-grams $(1 \leq n \leq 4)$ in each text sample and filtered out the ones with less than 30% unique n-grams.

Deduplication. Lee et al. (2021) established that training data deduplication is critical for large language model training. In order to determine if two texts are duplicates, we applied a normalization process that removes punctuation and non-printing characters, and then replaces all digits. The filtering can remove duplicates where two data points have identical target text. This deduplication method is useful for automatically aligned data, where the same source utterances are aligned with multiple target sentences. We kept up to five pairs with duplicate targets and removed the rest.

LID filtering. We discarded pairs where the target sentences do not appear to be written in the expected languages. This can be performed automatically using a language identification model with thresholds chosen appropriately based on the reliability of LID scores for each given language. To do so, we used the LID model from NLLB Team et al. (2022). LID filtering was performed exclusively for Dutch, English, French, German, Italian, Polish, Portuguese, Russian, and Spanish with a confidence threshold set to 0.9.

After applying all the filters, the data used to train the SEAMLESSM4T v2 models amounts to a total of 351K hours in S2TT and 145K hours in S2ST, as described in Table 4

<table><tr><td rowspan="2">ASR</td><td colspan="7">S2TT</td><td colspan="4">S2ST</td></tr><tr><td colspan="4">X-eng</td><td colspan="3">eng-X</td><td colspan="2">X-eng</td><td colspan="2">eng-X</td></tr><tr><td>H</td><td>H</td><td>P</td><td>A</td><td>H</td><td>P</td><td>A</td><td>P</td><td>A</td><td>P</td><td>A</td><td></td></tr><tr><td>47,296</td><td>14,434</td><td>52,977</td><td>23,744</td><td>8,476</td><td>184,123</td><td>20,377</td><td>71,474</td><td>5,924</td><td>65,812</td><td>2,352</td><td></td></tr></table>

Table 4 - Total amounts of human-labeled (H), pseudo-labeled (P), and automatically aligned (A) audio data used to train the SEAMLESSM4T v2 model, measured in hours. For amounts per language, see Tables 63 and 64.

<table><tr><td>Model</td><td>Languages</td><td>Hours</td><td>Model type</td><td>Open model</td></tr><tr><td>USM</td><td>over 300 $^{\dagger}$ </td><td>12M</td><td>BEST-RQ (Chiu et al., 2022)</td><td></td></tr><tr><td>MMS</td><td>1406</td><td>0.5M</td><td>wav2vec 2.0 (Baevski et al., 2020)</td><td>√</td></tr><tr><td>SEAMLESSM4T-LARGE</td><td>over 143 $^{\dagger}$ </td><td>1M</td><td>w2v-BERT 2.0</td><td>√</td></tr><tr><td>SEAMLESSM4T v2</td><td>over 143 $^{\dagger}$ </td><td>4.5M</td><td>w2v-BERT 2.0</td><td>√</td></tr></table>

Table 5 - A comparison of multilingual speech pre-training in state-of-the-art ASR and S2TT models. $\dagger$ Estimated from the part of data that has language information.

### 3.2 Pre-Training

#### 3.2.1 Self-supervised speech representation

Scaling data size for self-supervised pre-training has been empirically proven to be a relatively cheap, yet effective way to improve speech representation quality (Zhang et al., 2023a). Following such direction, we continued to add more unlabeled speech data, increasing the amount of our pre-training data from 1M hours (Seamless Communication et al., 2023) to approximately 4.5M hours.

Besides leveraging more pre-training data, we removed the random-projection quantizer (RPQ) (Chiu et al., 2022) and its associated loss previously incorporated in SEAMLESSM4T v1 (Seamless Communication et al., 2023). $^{4}$

4 As we scaled data from 1M to 4.5M hours, we encountered some optimization instability when RPQ was used. We decided to simply discard RPQ instead of relying on more extensive hyperparameter tuning.

Akin to v1, the v2 w2v-BERT 2.0 comprises 24 Conformer layers (Gulati et al., 2020) with approximately 600M parameters and the same pre-training hyperparameters.

#### 3.2.2 X2T: Into-text tasks

In SEAMLESSM4T, we leveraged foundational models either pre-trained on unlabeled data (w2v-BERT 2.0 for speech encoder pre-training) or trained on supervised high-resource tasks (NLLB model for T2TT) to improve the quality of transfer tasks (speech-to-text and speech-to-speech). To fuse these pre-trained components and enable meaning transfer through multiple multimodal tasks, we trained an end-to-end model with: (a) a speech encoder (w2v-BERT 2.0) postfixed with a length adapter, (b) text encoder (NLLB encoder), and (c) a text decoder (NLLB decoder). We used the same length adaptor from Seamless Communication et al. (2023). The text encoder was frozen, and the model was finetuned to jointly optimize the following objective functions with respect to the speech encoder parameters $\theta_{\mathrm{se}}$ and the shared text decoder parameters $\theta_{\mathrm{td}}$:

$$
\mathcal {L} _ {\mathrm{S2TT}} (\theta_ {\mathrm{se}}, \theta_ {\mathrm{td}}) = - \log p (y ^ {\mathrm{text}} | x ^ {\mathrm{text}}; \theta_ {\mathrm{se}}, \theta_ {\mathrm{td}}) = - \sum_ {t = 1} ^ {| y |} \log p (y _ {i} ^ {\mathrm{text}} | y _ {<   i} ^ {\mathrm{text}}, x ^ {\mathrm{speech}}; \theta_ {\mathrm{se}}, \theta_ {\mathrm{td}}),\tag{2}
$$

$$
\mathcal {L} _ {\mathrm{T2TT}} (\theta_ {\mathrm{td}}) = - \log p (y ^ {\mathrm{text}} | x ^ {\mathrm{text}}; \theta_ {\mathrm{se}}, \theta_ {\mathrm{td}}) = - \sum_ {t = 1} ^ {| y |} \log p (y _ {i} ^ {\mathrm{text}} | y _ {<   i} ^ {\mathrm{text}}, x ^ {\mathrm{text}}; \theta_ {\mathrm{td}}),\tag{3}
$$

where $x^{text}$ and $x^{speech}$ are the source text and speech in the source language $\ell_{s}$, and $y^{text}$ is the target text in the target language $\ell_{t}$. We additionally optimized an auxiliary objective function in the form of token-level knowledge distillation $L_{KD}$ to further transfer knowledge from the strong MT model to the student speech translation task (S2TT). This loss function is defined as follows:

$$
\mathcal {L} _ {\mathrm{KD}} (\theta_ {\mathrm{se}}, \theta_ {\mathrm{td}}) = \sum_ {t = 1} ^ {| y |} D _ {\mathrm{KL}} \left[ p (. | y _ {<   i} ^ {\mathrm{text}}, x ^ {\mathrm{text}}; \theta_ {\mathrm{td}}) \| p (. | y _ {<   i} ^ {\mathrm{text}}, x ^ {\mathrm{speech}}; \theta_ {\mathrm{se}}, \theta_ {\mathrm{td}}) \right].\tag{4}
$$

Our triplets $(x^{\mathrm{speech}}, x^{\mathrm{text}}, y^{\mathrm{text}})$ come mainly from pseudo-labeled ASR data (Section 3.1.2). Since we jointly trained on ASR data, handled as translation with $\ell_{s} = \ell_{t}$, we replaced the translation task for the ASR samples with auto-encoding (AE). As such, three additional losses are considered:

$$
\mathcal {L} _ {\mathrm{ASR}} (\theta_ {\mathrm{se}}, \theta_ {\mathrm{td}}) = - \log p (x ^ {\mathrm{text}} | x ^ {\mathrm{speech}}; \theta_ {\mathrm{se}}, \theta_ {\mathrm{td}}),\tag{5}
$$

$$
\mathcal {L} _ {\mathrm{AE}} (\theta_ {\mathrm{td}}) = - \log p (x ^ {\mathrm{text}} | x ^ {\mathrm{text}}; \theta_ {\mathrm{td}}),\tag{6}
$$

$$
\mathcal {L} _ {\mathrm{KD-ASR}} (\theta_ {\mathrm{se}}, \theta_ {\mathrm{td}}) = \sum_ {t = 1} ^ {| y |} D _ {\mathrm{KL}} \left[ p (. | x _ {<   i} ^ {\mathrm{text}}, x ^ {\mathrm{text}}; \theta_ {\mathrm{td}}) \| p (. | x _ {<   i} ^ {\mathrm{text}}, x ^ {\mathrm{speech}}; \theta_ {\mathrm{se}}, \theta_ {\mathrm{td}}) \right].\tag{7}
$$

The final loss is a weighted sum of all six losses:

$$
\mathcal {L} \propto (\mathcal {L} _ {\mathrm{S2TT}} + \mathcal {L} _ {\mathrm{T2TT}} + \mathcal {L} _ {\mathrm{KD}}) + \alpha (\mathcal {L} _ {\mathrm{ASR}} + \mathcal {L} _ {\mathrm{AE}} + \mathcal {L} _ {\mathrm{KD-ASR}}),\tag{8}
$$

where $\alpha$ is a scalar hyperparameter dependent on the proportion of ASR data in our mix of training data.

We trained our X2T model in two stages. Stage $_{1}$ targeted training on supervised English ASR and into English S2TT data. We find that this step is necessary not only for improving the quality of X-eng translations but also eng-X translations. In fact, we hypothesized that allowing the model to focus on one target language while finetuning multilingual speech representations shields it from the interference that can propagate back from the target side. In Stage $_{2}$, we added supervised eng-X S2TT and non-English ASR data to the mix.

In SEAMLESSM4T v2, we set $\alpha$ (Equation (8)) to 0.04 in the first finetuning stage and 0.13 in the second stage. Our training batches present a mix of tasks (ASR or S2TT and the associated auxiliary losses), and languages (source only in the first stage and source-target in the second stage) with temperature sampling (T = 2). All speech encoder and text decoder parameters are finetuned for a total of 200K updates—100K in each stage.

### 3.3 Predicting Units with UnitY2

Similar to SEAMLESSM4T, the task of speech-to-speech translation in SEAMLESSM4T v2 is broken down into speech-to-text translation (S2TT) and then text-to-unit conversion (T2U). While UNITY relaxes the training difficulty of direct S2ST, the T2U model often hallucinates or truncates the output. This issue can be attributed to the length mismatch between the speech sequence in units and the text sequence in subwords, the former being on average 25 times longer. To reduce errors in the unit generation, we propose a new direct two-pass S2ST architecture, UNITY2, which enhances the unit generation of UNITY by a non-autoregressive (NAR) decoder that does not rely on any external aligner.

The overall architecture of UNITY2 is depicted in Figure 3. UNITY2 replaces the second-pass autoregressive unit decoder in UNITY with a NAR unit decoder. We adopted the decoder architecture of FastSpeech2 (Ren et al., 2021b) and extended it to discrete unit generation. The original FastSpeech2 decoder, designed for generating Mel-filterbank features in TTS, relies on a variance adaptor to add different variance information such as duration, pitch, and energy as conditional inputs before decoding. Given that UNITY2 is designed to model discrete units, we only added duration information with a duration predictor; other information like pitch or prosody are not well-preserved by discrete units (Polyak et al., 2021). The NAR unit decoder needs to expand the text input sequence to match the length of the unit output sequence, as such, a text-to-unit alignment is necessary. Unlike UNITY, UNITY2 predicts a duplicated (or non-reduced) unit sequence that preserves repetitive units. Although the non-reduced unit sequence is longer, fast inference with NAR unit generation can compensate for the computational overhead.

![](images/a890d4cb074d2e540eb53ef664ef7352eb2396d7dd5efaca80bac349352a37e9.webp)  
Figure 3 - Illustration of the SeamlessM4T v2 model. Panel (1) shows the three main blocks of UNITY2 with its non-autoregressive (NAR) T2U. Panel (2) shows multitask-UNITY2 with its additional text encoder. Panel (3) breaks down the components of SEAMLESSM4T v2 (a multitask-UNITY2 model) with a side panel illustration of the teacher T2U model used for pseudo-labeling.

UNITY2 starts with hierarchically upsampling of the T2U encoder output from subword-length, to character-length then to unit-length (Section 3.3.1). The unit duration predictor, key to the hierarchical upsampling, is supervised during training by a multilingual aligner based on RAD-TTS (Shih et al., 2021) (Section 3.3.2). To address the multimodality problem in the NAR generation of large-vocabulary non-reduced discrete units, we propose an efficient single-pass span-based glancing training (Section 3.3.3).

#### 3.3.1 Hierarchical subword-to-unit upsampling

The T2U encoder in UNITY2 receives coarse subword-length representations from the X2T text decoder. $^{5}$

5 Subword vocabulary size of 256K in SEAMLESSM4T

As a first-pass decoder in UNITY2, its features are not suitable for describing acoustic details necessary for subsequent unit prediction. To leverage fine-grained textual information without hindering translation quality or the efficiency of the X2T decoder, we propose hierarchical subword-to-unit upsampling, where we upsample the subword-length T2U encoder representations to character-length then to unit-length.

Specifically, a subword-to-character upsampler Sub2Char repeats each subword-length representation $h_{i}$ according to the number of characters in the subword $y_{i}^{text}$ and adds character-level embeddings. With $y^{text-char}$, the character-length sequence corresponding to $y^{text}$, we compute the character-length representations $h^{char}$ as follows:

$$
d _ {i} ^ {\mathrm{char}} = f _ {\mathrm{dur}} ^ {\mathrm{char}} (y _ {i} ^ {\mathrm{text}}, y ^ {\mathrm{text-char}}),\tag{9}
$$

$$
j = \sum_ {l <   i} d _ {l} ^ {\text { char }} + m (m = 1 \dots , d _ {i} ^ {\text { char }}),\tag{10}
$$

$$
\begin{array}{r l} & h _ {j} ^ {\mathrm{char}} = \mathsf {S u b 2 C h a r} (h _ {i}, y _ {j} ^ {\mathrm{text-char}}, j) \\ & \qquad = h _ {i} + \mathrm{E} ^ {\mathrm{char}} (y _ {j} ^ {\mathrm{text-char}}) + \frac {1}{\sqrt {d _ {\mathrm{model}}}} \cdot \mathrm{Pos} ^ {\mathrm{char}} (j), \end{array}\tag{11}
$$

where $f_{dur}^{char}$ is a function returning the number of characters ( $d_{i}^{char}$ ) in the i-th subword, $E^{char}$ is a character embedding lookup table, $Pos^{char}$ is a character-level positional embedding layer, and $d_{model}$ is the model dimension.

Then, a character-to-unit upsampler Char2Unit further upsamples $h^{char}$ to unit-length representations $h^{unit}$ as:

$$
d _ {j} ^ {\mathrm{unit}} = f _ {\mathrm{dur}} ^ {\mathrm{unit}} (y _ {j} ^ {\mathrm{text-char}}, u ^ {\mathrm{dup}}, A ^ {\mathrm{hard}}; \theta_ {\mathrm{dur}}),\tag{12}
$$

$$
k = \sum_ {l <   j} d _ {l} ^ {\mathrm{unit}} + m (m = 1, \dots , d _ {j} ^ {\mathrm{unit}}),\tag{13}
$$

$$
h _ {k} ^ {\text { unit }} = \text { Char2Unit } (h _ {j} ^ {\text { char }}, k) = h _ {j} ^ {\text { char }} + \alpha \cdot \text { Pos } ^ {\text { unit }} (k),\tag{14}
$$

where $f_{dur}^{unit}$ is a duration predictor (parameterized by $\theta_{dur}$ ) that returns the number of duplicated units ( $d_{j}^{unit}$ ) aligned with the j-th character, $A^{hard}$ is a hard character-to-unit alignment matrix, $\alpha$ is a learnable scale parameter, and $Pos^{unit}$ is a unit-level positional embedding layer. $h^{unit}$ is used as input to the NAR unit decoder. The duration predictor $f_{dur}^{unit}$ in Equation (12) is trained to optimize $\mathcal{L}_{\mathrm{dur}}(\theta_{\mathrm{dur}})$, a mean square error (MSE) loss taking the duration predicted by the aligner as training target in the logarithmic domain.

#### 3.3.2 Unsupervised multilingual character-to-unit alignment learning

For upsampling, the NAR unit decoder requires alignment ( $A^{hard}$ ) between characters and units to train the unit duration predictor $f_{dur}^{unit}$. The original FastSpeech2 used a forced alignment tool (e.g., Montreal Forced Aligner (McAuliffe et al., 2017)) to supervise the duration predictor. For our massively multilingual efforts, forced aligners are unavailable for many low-resource languages. To circumvent the need for external aligners, we propose an unsupervised multilingual character-to-unit aligner. We adapted the aligner architecture in RAD-TTS (Shih et al., 2021) to our use case. Namely, the SEAMLESSM4T v2 multilingual char-to-unit aligner is (1) modified to take discrete units and characters as inputs, (2) trained in a multilingual fashion on 35 languages, and (3) trained with curriculum learning for the alignment prior.

For a character-length sequence $y^{text-char}$ and the associated unit sequence $u^{dup}$, let $s^{char}$ and $s^{unit}$ be the outputs of the aligner's two encoders (one for characters and one for units). A soft alignment $A^{soft}$ is calculated as follows:

$$
\mathrm{D} _ {i, j} = | | s _ {i} ^ {\mathrm{char}} - s _ {j} ^ {\mathrm{unit}} | | _ {2},\tag{15}
$$

$$
A _ {i, j} ^ {\mathrm{soft}} = \frac {e ^ {- D _ {i , j}}}{\sum_ {k} e ^ {- D _ {k , j}}} + P _ {\mathrm{prior}} (i | j),\tag{16}
$$

where $P_{prior}$ is the Beta-binomial alignment prior to encourage near-diagonal paths (Shih et al., 2021). We disabled this alignment prior after 8k training steps to let the aligner learn a more accurate alignment later in the training. To extract a hard alignment $A^{hard}$ from $A^{soft}$, the monotonic alignment search (MAS) algorithm (Kim et al., 2020) is applied.

To optimize the aligner parameters $\theta_{align}$, we maximized the log-likelihood of all possible monotonic alignment paths $\mathcal{S}(y^{\mathrm{text-char}})$, based on the forward algorithm. The forward sum loss $L_{fwd}$ is formulated as:

$$
\begin{array}{l} \mathcal {L} _ {\mathrm{fwd}} (\theta_ {\mathrm{align}}) = - \log \mathrm{P} \left(\mathcal {S} (y ^ {\mathrm{text-char}}) | u ^ {\mathrm{dup}}; \theta_ {\mathrm{align}}\right), \\ = - \log \sum_ {a \in \mathcal {S} (y ^ {\mathrm{text-char}})} \prod_ {j = 1} ^ {| u ^ {\mathrm{dup}} |} \mathrm{P} (a _ {j} | u _ {j} ^ {\mathrm{dup}}; \theta_ {\mathrm{align}}), \end{array}\tag{17}
$$

where the marginalization is efficiently implemented using a CTC loss. To enforce that $A^{soft}$ matches $A^{hard}$, a binarization loss $L_{bin} = A^{hard} \odot \log A^{soft}$ with $\odot$ the Hadamard product. This term is simply the KL divergence between the two alignments. $L_{bin}$ is added after $K_{bin}$ training steps.

#### 3.3.3 Efficient span-based glancing training for NAR unit generation

Non-autoregressive sequence generation suffers from the multimodality problem. $^{6}$

6 Each token’s distribution depends only on the source sentence; this conditional independence assumption prevents a model from properly capturing the highly multimodal distribution of target translations (Gu et al., 2017a).

Previous works have addressed this problem by using iterative decoding (Lee et al., 2018), powerful generative models like normalizing flows (Ma et al., 2019b), or diffusion-based models (Gong et al., 2023b; Reid et al., 2022). In this work, we used a single-step NAR decoder to maintain inference efficiency. Particularly, UNITY2's NAR T2U decoder is a Glancing Transformer (GLAT) (Qian et al., 2021) that relaxes NAR token prediction by glancing at the ground-truth tokens. When the naive GLAT based on random masking is used for unit prediction, the task becomes trivial since adjacent units are locally correlated. To adapt GLAT to unit prediction, we propose an efficient span-based GLAT that operates on the character length before glancing at the units.

Given a unit prediction accuracy $\alpha$, we sampled character positions to mask with a probability $1 - \alpha$. With $\mathcal{I}^{\mathrm{char}}$ the set of the sampled positions to be masked in $y^{\mathrm{text-char}}$, we obtained the corresponding unit positions $\mathcal{I}^{\mathrm{unit}}$ following the aligner's $A^{\mathrm{hard}}$. We then replaced the decoder input in the $\mathcal{I}^{\mathrm{unit}}$ positions with ground-truth unit embeddings. We demonstrate that the proposed span-based masking is more effective than random masking at the unit level. Furthermore, we propose an efficient training based on a single forward pass where $\alpha$ is estimated from the previous $K_{\mathrm{glat}}$ steps, instead of introducing a duplicate forward pass at each training step.

#### 3.3.4 Training UnitY2's NAR T2U and aligner

The second-pass NAR unit decoder and aligner are jointly trained with the following objective:

$$
\begin{array}{c} \mathcal {L} _ {\mathrm{nar}} (\theta_ {T 2 U}, \theta_ {\mathrm{dur}}, \theta_ {\mathrm{align}}) = \mathcal {L} _ {\mathrm{ce}} (\theta_ {T 2 U}) + \mathcal {L} _ {\mathrm{dur}} (\theta_ {\mathrm{dur}}) + \mathcal {L} _ {\mathrm{interctc}} (\theta_ {T 2 U}) \\ + \mathcal {L} _ {\mathrm{fwd}} (\theta_ {\mathrm{align}}) + \mathcal {L} _ {\mathrm{bin}} (\theta_ {\mathrm{align}}), \end{array}\tag{18}
$$

where $L_{interctc}$ is a character-level CTC loss at an intermediate unit decoder layer, added to accelerate training convergence (Lee and Watanabe, 2021).

### 3.4 S2ST Training Setup.

Following S2ST and T2U modeling in SEAMLESSM4T, we trained two NAR T2U models for different purposes: a teacher T2U model used for unit pseudo-labeling (Section 3.1.2) and a student T2U model used for initializing the T2U sub-component in UNITY2 and finetuning on S2ST data. Both T2U models are based on the NAR decoder architecture (Section 3.3).

Teacher T2U pre-training. Since discrete unit sequences are much longer than subword sequences, we occasionally observed hallucination during unit pseudo-labeling with an auto-regressive model. NAR models, on the other hand, rarely hallucinate because duration modeling is decoupled from sequence generation.

The SEAMLESSM4T v2 teacher NAR T2U model takes characters as inputs and forgoes the subword-to-character upsampling; it takes ground-truth text for input as opposed to a text decoder output (Section 3.3.1). The teacher T2U consists of 12 encoder and 12 decoder layers.

Student T2U pre-training. The student NAR T2U takes subwords as inputs and consists of six encoder and six decoder layers. The decoder architecture is exactly the same as the unit decoder in UNITY2.

Finetuning multitask-UnitY2. In the third finetuning stage of SEAMLESSM4T v2, the multitask-UNITY2 model is initialized with the pre-trained X2T and the student NAR T2U models described above. The X2T model is frozen, and only weights corresponding to the T2U model are updated during this finetuning stage. The model is finetuned on a combination of pseudo-labeled and aligned X-eng and eng-X S2ST data totaling 145K hours (see Table 64).

The new NAR T2U architecture with the pre-trained alignment module between text and units led to superior performance and faster convergence. Given that all components are pre-trained on related tasks (S2TT, ASR, and T2U), the model converges after less than an epoch.

Multilingual HiFi-GAN unit vocoder. Unlike SEAMLESSM4T, which uses the multitask-UNITY architecture, SEAMLESSM4T v2 predicts duplicated (non-reduced) units. As such, we re-trained the unit-based HiFi-GAN vocoder from SEAMLESSM4T (Seamless Communication et al., 2023; Gong et al., 2023a) on ASR data to convert the duplicated units to waveform without performing duration prediction.

<table><tr><td rowspan="2">Model</td><td rowspan="2">size</td><td colspan="2">S2TT FLEURS (↑BLEU)</td><td colspan="2">S2ST FLEURS (↑ASR-BLEU)</td><td>S2ST CVSS (↑ASR-BLEU)</td></tr><tr><td>X-eng (n=81)</td><td>eng-X (n=88)</td><td>X-eng (n=81)</td><td>eng-X (n=26)</td><td>X-eng (n=21)</td></tr><tr><td>WL-v2 (S2TT)</td><td>1.5B</td><td>17.9</td><td>-</td><td>17.8</td><td>-</td><td>29.6</td></tr><tr><td>WL-v3 (S2TT)</td><td>1.5B</td><td> $16.9^8$ </td><td>-</td><td></td><td></td><td></td></tr><tr><td>A8B (S2TT)</td><td>8B</td><td>19.7</td><td>-</td><td></td><td></td><td></td></tr><tr><td>WM (ASR) + NLLB-1.3B</td><td>2B</td><td>19.7</td><td>20.7</td><td>20.7</td><td>21.5</td><td></td></tr><tr><td>WM (ASR) + NLLB-3.3B</td><td>4B</td><td>20.4</td><td>22.0</td><td>21.4</td><td>22.4</td><td></td></tr><tr><td>WL-v2 (ASR) + NLLB-1.3B</td><td>2.8B</td><td>22.0</td><td>21.2</td><td>22.9</td><td>21.8</td><td></td></tr><tr><td>WL-v2 (ASR) + NLLB-3.3B</td><td>4.8B</td><td>22.7</td><td>22.4</td><td>23.7</td><td>22.7</td><td></td></tr><tr><td>SEAMLESSM4T-MEDIUM</td><td>1.2B</td><td>20.9</td><td>19.4</td><td>20.2</td><td>15.8</td><td>30.6</td></tr><tr><td>SEAMLESSM4T-LARGE</td><td>2.3B</td><td>24.1</td><td>21.8</td><td>25.8</td><td>20.9</td><td>35.7</td></tr><tr><td>SEAMLESSM4T v2</td><td>2.3B</td><td>26.6</td><td>22.2</td><td>29.7</td><td>26.1</td><td>39.2</td></tr></table>

Table 6 - State-of-the-art S2TT/S2ST models. Comparison against cascaded ASR +T2TT models on FLEURS S2TT, and against 2-stage and 3-stage cascaded models on FLEURS and CVSS S2ST X-eng. Results of cascaded models are highlighted in gray. We abbreviate WHISPER-LARGE as WL, WHISPER-MEDIUM as WM and AUDIOPALM-2-8B-AST as A8B.

### 3.5 Results and Discussion

In this section, we trained SEAMLESSM4T-LARGE v2, a 2.3B model in the multitask-UNITY2 architecture with the same coverage (i.e., tasks and languages) as SEAMLESSM4T (Seamless Communication et al., 2023). A card for this model is available in Appendix B.

We evaluated SEAMLESSM4T-LARGE v2 on all four supervised tasks (T2TT, ASR, S2TT, and S2ST), as well as the zero-shot task of text-to-speech translation (T2ST, also referred to as cross-lingual text-to-speech synthesis (Zhang et al., 2023b)).

To generate text hypotheses, we decoded with beam-search (width=5). We scored T2TT with chrF2++ and S2TT with SacreBLEU [default 13a tokenizer and character-level tokenizer for Mandarin Chinese (cmn), Japanese (jpn), Thai (tha), Lao (lao), and Burmese (mya)]. For ASR, following Radford et al. (2022), we scored normalized transcriptions and references with WER (word error rate). See metric details in Appendix H.

During S2ST and T2ST inference, we performed two-pass beam-search decoding—the best hypothesis out of the first-pass decoding is embedded with the text decoder and is sent to T2U to search for the best unit sequence hypothesis. We used a beam-width of 5 for both searches. We evaluated S2ST and T2ST accuracy with ASR-BLEU (Lee et al., 2022a) with WHISPER-LARGE as the underlying ASR model. $^{7}$

7 This is different from Seamless Communication et al. (2023), where WHISPER-LARGE-V2 was used for eng–X directions and WHISPER-MEDIUM was used for X–eng directions. We re-evaluated SEAMLESSM4T models here with WHISPER-LARGE for a direct comparison.

We set the decoding temperature of Whisper at zero and used greedy decoding to ensure a deterministic behavior of the ASR model. The transcribed hypotheses, as well as the references, are normalized following (Radford et al., 2022) before computing BLEU scores (with the tokenization described for S2TT). In the following, we report averages for the per-language scores across all the evaluated tasks (see Appendix I.3).

Comparison to SeamlessM4T and cascaded models. On the set of languages supported by both SEAMLESSM4T/SEAMLESSM4T v2 and the baselines included as a reference, we compare in Table 6 the performance of our unified and direct model to that of the first version of SEAMLESSM4T, as well as cascaded models. For S2TT, the cascaded models comprise Whisper ASR models and NLLB T2TT models. For S2ST, two options were considered for cascading: (1) 3-stage with ASR, T2TT, and TTS and (2) 2-stage with S2TT and

<table><tr><td rowspan="2">Model</td><td colspan="2">CoVoST2(↑BLEU)</td></tr><tr><td>X-eng(n=21)</td><td>eng-X(n=15)</td></tr><tr><td>WHISPER-LARGE-v2</td><td>29.1</td><td>x</td></tr><tr><td>AUDIOPALM-2-8B-AST</td><td>37.8</td><td>x</td></tr><tr><td>SEAMLESSM4T-MEDIUM</td><td>29.8</td><td>26.6</td></tr><tr><td>SEAMLESSM4T-LARGE</td><td>34.1</td><td>30.6</td></tr><tr><td>SEAMLESSM4T-LARGE v2</td><td>36.6</td><td>31.7</td></tr></table>

<table><tr><td rowspan="2"></td><td colspan="2">FLORES(↑chrF)</td></tr><tr><td>X-eng(n=95)</td><td>eng-X(n=95)</td></tr><tr><td>NLLB-1.3B</td><td>59.3</td><td>48.2</td></tr><tr><td>NLLB-3.3B</td><td>60.6</td><td>49.6</td></tr><tr><td>SEAMLESSM4T-MEDIUM</td><td>55.4</td><td>48.4</td></tr><tr><td>SEAMLESSM4T-LARGE</td><td>60.8</td><td>50.9</td></tr><tr><td>SEAMLESSM4T-LARGE v2</td><td>59.2</td><td>49.3</td></tr></table>

<table><tr><td rowspan="2"></td><td colspan="4">ASR (↓WER)</td></tr><tr><td>FLEURS-77(n=77)</td><td>FLEURS-60(n=60)</td><td>FLEURS-54(n=54)</td><td>FLEURS-41(n=41)</td></tr><tr><td>WHISPER-LARGE-v2</td><td>41.7</td><td>24.0</td><td>43.7</td><td>25.0</td></tr><tr><td>WHISPER-LARGE-v3</td><td>34.9</td><td>17.2</td><td>35.6</td><td>17.0</td></tr><tr><td>MMS-L1107-CCLM-LSAH</td><td>-</td><td>-</td><td>18.7</td><td>16.5</td></tr><tr><td>SEAMLESSM4T-MEDIUM</td><td>21.9</td><td>16.4</td><td>22.0</td><td>16.4</td></tr><tr><td>SEAMLESSM4T-LARGE</td><td>22.6</td><td>16.6</td><td>23.2</td><td>16.9</td></tr><tr><td>SEAMLESSM4T-LARGE v2</td><td>18.5</td><td>12.8</td><td>19.1</td><td>13.1</td></tr></table>

Table 7 - Multitasking X2T results. Performance of SEAMLESSM4T-LARGE on X2T tasks (S2TT, ASR and T2TT) compared to SOTA direct translation models. For MT, we average chrF scores over the supported written languages in SEAMLESSM4T (n=96). For FLEURS ASR, we report the average normalized WER over languages supported by  
both SEAMLESSM4T and Whisper Large (WL) (FLEURS-77). For MMS, we report the results of the MMS-L1107-CCLM-LSAH model (CTC-based with an n-gram language model for each language) on FLEURS-54. For a direct comparison with WHISPER-LARGE-v3, we average over whisper's reported WER scores on FLEURS-60. To compare all ASR models on a common benchmark, we included averages over FLEURS-41.

TTS. We used YOURTTS for English-TTS (Casanova et al., 2022) and MMS's TTS models for non-English $^{9}$ TTS (Pratap et al., 2023).

9 Only 26 of our 35 supported languages are serviced by MMS’s TTS models

In FLEURS, SEAMLESSM4T v2 achieves state-of-the-art performance in S2TT, improving in X-eng by 10% over SEAMLESSM4T-LARGE, and by more than 17% over the strongest cascaded model (WHISPER-LARGE-v2 + NLLB-3.3B). When compared against direct models (e.g., Whisper and AudioPaLM), SEAMLESSM4T v2 significantly outperformed both in X-eng directions by more than 35%. $^{10}$

10 We evaluated the recently released WHISPER-LARGE-V3 on FLEURS’s S2TT and found it to be worse than WHISPER-LARGE-V2.

In speech-to-speech translation, SEAMLESSM4T v2 improves over SEAMLESSM4T-LARGE in FLEURS by more than 15% in X-eng and 25% in eng-X. Compared to the strongest cascaded models, this is an improvement of 25% and 15% in X-eng and eng-X, respectively. Results on CVSS show a similar trend and a consistently strong performance with generalizability to other domains.

Multasking results. We compare in Table 7 the performance of SEAMLESSM4T v2 to that of state-of-the-art models in T2TT and ASR tasks. Evaluated for FLEURS ASR, on the overlapping 77 languages between WHISPER-LARGE-v2 and SEAMLESSM4T, SEAMLESSM4T-LARGE v2 improved over SEAMLESSM4T-LARGE by a relative -21% WER and over WHISPER-LARGE-v2 by a relative -56% WER. For comparison against MMS, we also report the average on FLEURS-54, where SEAMLESSM4T-LARGE v2 improves over SEAMLESSM4T-LARGE by a relative -19% WER, closing the gap with MMS's best model (MMS-L61-noLM-LSAH) to -0.4 WER. We also compared SEAMLESSM4T-LARGE v2's ASR performance to the recently released WHISPER-LARGE-v3. Evaluated on 60 languages from FLEURS (as reported in the release $^{11}$ ), SEAMLESSM4T-LARGE v2 improved over WHISPER-LARGE-v3 by -4.4% WER.

11 https://github.com/openai/whisper/discussions/1762

<table><tr><td rowspan="2">Model</td><td colspan="2">FLEURS T2ST (↑ASR-BLEU)</td></tr><tr><td>X-eng(n=88)</td><td>eng-X(n=26)</td></tr><tr><td>NLLB-1.3B</td><td>35.0</td><td>22.7</td></tr><tr><td>NLLB-3.3B</td><td>36.4</td><td>23.7</td></tr><tr><td>SEAMLESSM4T-MEDIUM</td><td>26.3</td><td>18.4</td></tr><tr><td>SEAMLESSM4T-LARGE</td><td>34.1</td><td>21.8</td></tr><tr><td>SEAMLESSM4T-LARGE v2</td><td>35.9</td><td>27.6</td></tr></table>

Table 8 - Zero-shot Fleurs T2ST. We report the average ASR-BLEU of SEAMLESSM4T-LARGE on FLEURS T2ST.

<table><tr><td>Resource-level</td><td>S2TT X-eng↑ Δ BLEU</td><td>S2ST X-eng↑ ΔASR-BLEU</td><td>ASR↓ ΔWER</td></tr><tr><td>Low (n=42)</td><td>+2.8</td><td>+4.3</td><td>-7.5</td></tr><tr><td>Medium (n=26)</td><td>+3.0</td><td>+4.5</td><td>-4.7</td></tr><tr><td>High (n=16)</td><td>+1.7</td><td>+2.9</td><td>-2.9</td></tr></table>

Table 9 - Improvement from SeamlessM4T to SeamlessM4T v2. Delta of performance in FLEURS's S2TT X-eng, S2ST X-eng and ASR between SEAMLESSM4T-LARGE and SEAMLESSM4T-LARGE v2.

Evaluated for T2TT, SEAMLESSM4T-LARGE v2's performance on FLORES drops by -1.6 chrF2++ in both X-eng and eng-X when compared to SEAMLESSM4T-LARGE. Its T2TT accuracy is still, however, on par with the equally-sized NLLB-1.3B for X-eng and NLLB-3.3B for eng-X.

Evaluated on CoVoST2 (Wang et al., 2021), a multilingual S2TT benchmark dataset, SEAMLESSM4T-LARGE v2 improved over SEAMLESSM4T-LARGE by +2.5 BLEU in X-eng directions and by +1.1 in eng-X directions. In X-eng directions SEAMLESSM4T still lags behind AUDIOPALM-2-8B-AST (-1.2 BLEU).

Zero-shot text-to-speech translation. We next evaluated SEAMLESSM4T-LARGE v2 on the task of T2ST in a zero-shot way. Given that FLEURS collected three recordings by three different native speakers for each sample, we randomly select one for the task of T2ST (the input being text). We report in Table 8 a comparison between SEAMLESSM4T models and cascaded models with NLLB and either YOURTTS (English TTS) or MMS (non-English TTS) for synthesizing translated text. We averaged ASR-BLEU scores over 88 X-eng directions (the overlap between FLEURS and the languages supported by SEAMLESSM4T v2). We also averaged ASR-BLEU over 26 eng-X directions (the overlap between our 35 and the languages supported by MMS's TTS models). SEAMLESSM4T-LARGE v2 improved by a large margin over SEAMLESSM4T-LARGE (+1.8 and +5.8 ASR-BLEU points in X-eng and eng-X respectively). Compared to cascaded models, SEAMLESSM4T-LARGE v2's zero-shot capability is on par with NLLB-3.3B + YOURTTS in X-eng, and outperforms NLLB-3.3B + MMS by more than +3.9 ASR-BLEU points in eng-X.

Results by resource-level. We show in Table 9 the improvements in FLEURS S2TT X-eng, S2ST X-eng and ASR achieved in SEAMLESSM4T-LARGE v2 when buttressed with additional supervised data (mostly automatically aligned) and unlabeled data used to train our w2v-BERT 2.0 speech encoder. Our efforts to increase supervised and self-supervised data targeted low- and medium-resource languages. Overall, SEAMLESSM4T-LARGE v2 improved on low-resource languages by an average of 2.8 BLEU points, 4.3 ASR-BLEU points and -7.5 WER in the three tasks respectively. As for medium-resource languages, it improved by an average of 3.0 BLEU points, 4.5 ASR-BLEU points and -4.7 WER respectively.

Ablation on the input representations for T2U. We investigated better input and output representations for both AR and NAR T2U models. To do so, we compared subword and character as input with reduced and non-reduced units as output in Table 10a. We found that the previous setting with subword input and reduced

unit was the best for the AR T2U model, while character input and non-reduced unit were the best for the NAR T2U model. The best NAR T2U model outperformed the best AR T2U model by 35% in ASR-WER.

<table><tr><td>Model</td><td>Text input tokenization</td><td>Output units deduplication</td><td>↓ASR-WER (n=32)</td></tr><tr><td rowspan="4">AR T2U</td><td>Subword</td><td>Reduced</td><td>20.79</td></tr><tr><td>Subword</td><td>Non-reduced</td><td>24.78</td></tr><tr><td>Character</td><td>Reduced</td><td>35.49</td></tr><tr><td>Character</td><td>Non-reduced</td><td>78.35</td></tr><tr><td rowspan="4">NAR T2U</td><td>Subword</td><td>Reduced</td><td>16.66</td></tr><tr><td>Subword</td><td>Non-reduced</td><td>16.54</td></tr><tr><td>Character</td><td>Reduced</td><td>13.91</td></tr><tr><td>Character</td><td>Non-reduced</td><td>13.41</td></tr></table>

(a) A comparison of input and output representations in teacher T2U modeling.

<table><tr><td>Model</td><td>↓ASR-WER (n=32)</td></tr><tr><td>NAR T2U</td><td>13.41</td></tr><tr><td>w/o GLAT</td><td>14.97</td></tr><tr><td>w/o Span-based masking</td><td>15.17</td></tr><tr><td>w/o Efficient GLAT</td><td>13.54</td></tr><tr><td>w/o InterCTC</td><td>13.92</td></tr></table>

(b) Ablation studies in character-level teacher NAR T2U modeling.  
Table 10 - Ablation studies in T2U modeling. In each set of experiments, we calculated ASR-WER in 32 of 36 languages since ASR performs poorly (i.e., WER > 50%) for Bengali (ben), Maltese (mlt), Telugu(tel) and Northern Uzbek (uzn).

Ablation on the modeling of NAR T2U. We next conducted an ablation study of the proposed NAR T2U modeling in Table 10b. We confirmed that GLAT significantly improved intelligibility and both span-based masking and character-level InterCTC also contributed to further improvement. Efficient GLAT did not degrade ASR-WER despite a single forward pass.

UnitY2's multilingual char-to-unit aligner. The UNITY2-based aligner component, used as a duration teacher in the T2U training, presents itself as a universal tool to align arbitrary text-audio pairs for any downstream task. The presence of extremely large, unlabeled audio corpora makes this tool very attractive for pseudo-labeling. We release a multilingual aligner component that supports all 36 target languages of SEAMLESSM4T v2, together with a front end for alignment extraction. The front end uses a character-based Sentence-piece model to tokenize a raw text sequence and a 10K acoustic unit extractor, which outputs a discrete unit sequence from SEAMLESSM4T v2's unit space. We found that our aligner also works pretty well when using a normalized text. A model card describing the aligner component can be found in Appendix F. Figure 4 shows an example of a Russian audio sample aligned with its transcription, where the waveform exhibits variable speech rate. In this work, we utilized this alignment extraction tool as the core component behind the automatic pause alignment evaluation (see Section 7.1 for more details).

![](images/6287d9f42691db5ac30543b26506396adbc99257a521ab3f865f1b83af6e370d.webp)  
Figure 4 - Visualization of an alignment with UnitY2's aligner. Example of a Russian audio aligned with its transcription “проверка нашего элайнера, можно говорить быстро, а можно медленно.” The purple vertical lines show the predicted character boundaries.

## 4 SeamlessExpressive

Prosody contains rich paralinguistics functions in human communication, such as portraying a speaker's emotional state, attitude, and intent. How a speaker says an utterance can dramatically alter its meaning (holding semantic content constant). For instance, humans leverage variations in pitch (high or low), loudness (strong or soft), and duration (fast or slow) to express themselves in different situations.

In this section, we describe how we built SEAMLESSEXPRESSIVE, a model that captures certain underexplored aspects of prosody, such as speech rate and pauses, while preserving the style of one's voice and high content translation quality. More specifically, we developed SEAMLESSEXPRESSIVE with the following techniques: 1) we leveraged SEAMLESSM4T v2 as a foundational model to achieve high accuracy in translation quality from a semantics standpoint, 2) we proposed Prosody UnitY2, integrating an expressivity encoder in SEAMLESSM4T v2 to guide unit generation with proper rhythm, speaking rate and pauses, and 3) we replaced the unit HiFi-GAN vocoder in SEAMLESSM4T v2 with PRETSSEL, an expressive unit-to-speech generator conditioned on the source speech for waveform generation to transfer tones, emotional expression, and vocal style.

SEAMLES EXPRESSIVE, which preserves not only sentence-level rhythm and tone but also token-level prosody such as pauses, required prosody-aligned parallel speech data for PROSODY UNITY2 training. As a result, we describe our effort to collect hours of prosody-aligned parallel speech data in six high-resource languages—English, French, German, Italian, Mandarin, and Spanish.

### 4.1 Expressive Speech-to-Speech Translation Data

In this section, we introduce our efforts on collecting prosody-aligned parallel speech through data commissioning, automatic alignment, and synthesizing. Commissioned data, including mExpresso and mDRAL, are well-aligned in emotions but limited in data size and diversity. We explore large-scale expressive aligned data—finding expressivity preserving cross-lingual alignments between speech segments from corpora. Finally, synthetic data is part of our data augmentation strategy with SONAR, controllable TTS (cTTS), and UNIT VOICEBOX, which contributed a large amount of aligned expressive speech.

#### 4.1.1 mExpresso

The Expresso corpus (Nguyen et al., 2023) is an English expressive speech dataset that includes both expressively rendered read speech (comprising eight styles) and improvised dialogues. We created mExpresso, a multilingual version of Expresso, by expanding six styles of read speech (i.e., default, happy, sad, confused, enunciated, and whisper) to five other languages—French, German, Italian, Mandarin and Spanish.

To expand the Expresso dataset, bilingual translators first translated the English transcriptions into other languages, including the emphasis markers in the transcription. Second, a different set of gender-matched bilingual speakers (native in the target languages) read the translation in the style suggested by the markers. The speakers had access to the original English recordings to learn how a sentence was uttered initially. To control the quality of the recording, a different set of bilingual reviewers reviewed each recording to check the expressiveness preservation and recording quality, and the speakers re-recorded utterances until all recordings passed the quality check.

#### 4.1.2 mDRAL

Dialogues Re-enacted Across Languages (DRAL) Corpus, proposed in Ward et al. (2023), is a bilingual speech corpus of parallel utterances in Spanish and English created by recording spontaneous conversations and fragments re-enacted by bilingual speakers in a different language. More specifically, during a recording, two speakers were instructed to carry out unscripted conversations. The moderator then selects “interesting” fragments, which are utterances that elicited more active engagement between the speakers and guided the speakers to re-enact.

We followed the data collection protocols described in Ward et al. (2023), expanded the collection to native speakers of French, German, Italian, Mandarin, or Spanish who are proficient in English, and created the multilingual DRAL corpus dubbed mDRAL (see Appendix N for an overview of the collection protocol).

Unlike the original DRAL collection, we performed the collection remotely with the moderator and the two speakers meeting over Zoom. One challenge in scaling up the data collection effort is the throughput—the number of meaningful speech segments we can acquire from each conversation. We provided the speakers with 32 emotion categories found in EmpatheticDialogues (Rashkin et al., 2019) as topic prompts to increase data collection efficiency. Compared to mExpresso, mDRAL has less exaggerated and performed emotions, while the prosody is more natural.

#### 4.1.3 Automatically extracting expressive audio alignments

Speech-to-speech pairs that are automatically aligned based on semantics (like SEAMLESSALIGN), do not always contain the same expressive characteristics. While a simple filtering approach based on heuristics could be devised, the volume of the resulting dataset would likely be drastically reduced as no explicit prosody-preservation goal was enforced to begin with (i.e., data would be expressively aligned by chance). Instead, we chose to modify the algorithm of SEAMLESSALIGN to not only seek alignments based on semantic preservation but also to incorporate prosodic similarity.

The core algorithm behind SEAMLESSALIGN relies on the computation of a semantic-based margin score (see Section 3.1). We supplement that semantic score with the result of an auxiliary model capable of determining prosodic similarity. Based on these two components, we introduce a new weighted scoring function defined as:

$$
\text { blended - score } (x, y) = \alpha \cdot \text { margin } + (1 - \alpha) \cdot \text { prosody - score }.\tag{19}
$$

Given the above formulation, an overview of the expressive audio alignment is shown in Figure 5. We began with the same process as SEAMLESSALIGN by semantically retrieving the k-nearest neighbors in a multilingual embedding space. Then, instead of choosing a neighbor with the best margin (i.e., semantic score), we applied a prosodic-based auxiliary model to each neighbor and chose a candidate with the highest blended score as defined in Equation (19).

![](images/2d0bdfddc6161d59a1d65a7addad0309b4a9d39b6d0b60e639277b6f98950230.webp)  
Figure 5 - Expressive audio alignment process. Similar to SEAMLESSALIGN, audio was first language-identified and over-segmented, and then the resulting segments were embedded into a multilingual embedding space. k-nearest neighbor candidates were then retrieved based on the semantic-based margin and subsequently re-ranked with the blended score, resulting in expressively- and semantically-aligned pairs.

In order to tune the $\alpha$ hyperparameter in the blended score, which controls the trade-off between semantic accuracy and prosody preservation, we introduce a new proxy metric for expressive audio alignment: p-xsim. This new benchmark builds upon xsim, introduced in NLLB Team et al. (2022). Unlike xsim, where the goal is to reconstruct a dataset through semantic-only audio alignment and measure the percentage of incorrect alignments, p-xsim instead applies the same re-ranking as described in Equation (19) and aims to reconstruct a dataset both semantically and expressively. We applied p-xsim to the mExpresso dataset (see Section 4.1.1). Our choice was driven by a need for variety. For one, mExpresso contains sentences repeated multiple times with varying prosody. This makes it a challenging dataset for expressive audio alignments, as multiple candidates with identical semantics will be retrieved during the k-nearest neighbor search. On the contrary, a prosody-aligned dataset with no repetition would offer no such challenge, as alignments could be recovered based on semantic features only.

Results from p-xsim on the mExpresso benchmark dataset are shown in Table 11. We tuned $\alpha$ using a grid search. To help our explorations, we also collapsed the mExpresso classes into three coarse emotion labels similar to Parry et al. (2019): positive (happy, laughing), negative (sad, confused), and neutral (default, whisper, enunciated). As a baseline, we used the margin score only and then tried several auxiliary models for the prosody score, namely AutoPCP $^{12}$ (Section 7.1), and different embedding layers extracted from w2v-BERT.

12 For expressive audio alignment, we used an earlier version of the AUTOPCP model. It has the same architecture as the model we used for evaluation and it uses embeddings from a different layer of the XSL-R speech encoder.

Adding a prosody-aware component to the audio alignment scoring function clearly boosted performance, and AutoPCP provided significantly higher quality alignments than representations from w2v-BERT.

<table><tr><td rowspan="2"></td><td rowspan="2">Opt. param. $\alpha$ </td><td colspan="2"> $\downarrow$  p-xsim</td></tr><tr><td>all emotions</td><td>pos/neg/neu</td></tr><tr><td>semantic-only baseline</td><td>-</td><td>84.86</td><td>60.57</td></tr><tr><td>w2v-BERT - layer 23</td><td>0.2</td><td>84.79</td><td>60.27</td></tr><tr><td>w2v-BERT - layer 20</td><td>0.1</td><td>54.40</td><td>36.04</td></tr><tr><td>AutoPCP</td><td>0.1</td><td>47.06</td><td>28.90</td></tr></table>

Table 11 - Performance of p-xsim. Error rate when recreating gold alignments of various prosody-aware auxiliary scorers on the Spanish→English mExpresso test set.

Once the $\alpha$ parameter was optimized using p-xsim, we ran expressive S2ST audio alignment at scale on a curated selection of publicly available data in our target languages. The resulting alignments were used to supplement the final training data for SEAMLESSEXPRESSIVE.

SeamlessAlignExpressive Separate to the data used to train SEAMLESSEXPRESSIVE, we apply this expressive alignment method at scale on a different publicly available corpus. The total number of hours collected can be found in Table 16. We release the metadata of this data set to the community as SEAMLESSALIGNEXPRESSIVE to foster future research in expressive speech-to-speech translation as well as to validate the effectiveness of our expressive alignment method.

Upon manual inspection, we identified several emerging properties when several semantically viable candidates were available:

\- expressive audio alignment seems to remove candidates with mismatched background music,

\- emotion/intonation imbalance is highly reduced, and

\- segments with singing are also much less common in final alignments.

While further analysis of those properties was out of the scope of this study, we hypothesized that expressive audio alignment could also have a net-positive effect on non-expressive speech translation, as it produced much cleaner alignments overall.

#### 4.1.4 Extracting parallel segments from videos

We also processed videos in multiple languages to extract bilingual expressive segments. This process is different from the standard audio alignment approach described in Section 3.1 because the audio data is almost parallel in this case. The task is then to segment and monotonically align the multilingual audio content.

The process was performed as follows: the audio was extracted from the video, segmented, and transcribed with Whisper (Radford et al., 2022). One issue we faced is that the segmentation provided by Whisper is often inconsistent across languages. Therefore, the segments cannot be matched directly, leading to a low recall. To solve this issue, we took advantage of the word boundaries provided by Whisper and adopted a split-merge approach, which consists of first splitting the current segments based on the pauses (available by analyzing the transcriptions) and then concatenating them back together to form new overlapping segments. Segments longer than 25 seconds and segments having pauses longer than 1.5 seconds were excluded. Then, the speech segments and their transcriptions were each encoded separately with our encoders to produce two embeddings per segment. The next step was to align the segments. If they were disjointed, we could use a simple monotonic alignment algorithm. Yet, if not the case, finding an optimal solution would be intractable due to the large number of alignments to consider. Therefore, we used a greedy algorithm that matched bilingual segments having the highest overall score, removed all overlapping segments from the pool, and repeated the process until the candidate pool was empty. Each segment pair candidate was associated with a score corresponding to an average of the cosine similarities of both the text and speech embeddings. This score was modified according to an estimation of the lag (i.e., the time gap between the centers of both segments). Finally, all matching candidates were filtered based on predefined rules (defined by manually inspecting the data), such as similarity threshold, duration mismatch, and time gap. Table 12 shows the statistics of the resulting aligned data.

<table><tr><td rowspan="2">Language</td><td colspan="2">Total hours</td><td rowspan="2"># segments</td><td colspan="2">Avg. segment duration (s)</td></tr><tr><td>English</td><td>Lang.</td><td>English</td><td>Lang.</td></tr><tr><td>French</td><td>300.7</td><td>299.1</td><td>499.0k</td><td>2.17</td><td>2.16</td></tr><tr><td>German</td><td>118.8</td><td>121.8</td><td>224.2k</td><td>1.91</td><td>1.96</td></tr><tr><td>Italian</td><td>69.3</td><td>68.1</td><td>122.4k</td><td>2.04</td><td>2.00</td></tr><tr><td>Mandarin</td><td>254.9</td><td>286.1</td><td>268.5k</td><td>3.42</td><td>3.84</td></tr><tr><td>Spanish</td><td>242.6</td><td>237.9</td><td>363.4k</td><td>2.40</td><td>2.36</td></tr></table>

Table 12 - Statistics of aligned audio data. The total duration and average segment length per language are reported for data obtained from aligning multilingual videos.

#### 4.1.5 SONAR expressive

SONAR is a multilingual and multimodal fixed-sized sentence embedding space introduced by Duquenne et al. (2023b). The modalities cover both text and speech representations. However, this space is primarily grounded in text as it was tuned on speech-to-text and text-to-text datasets. Given this grounding in text, the space is centered on semantics, so the existing SONAR space is not explicitly tuned to encode anything other than semantics from the input text or speech. SONAR EXPRESSIVE (Duquenne et al., 2023a) extends the capabilities of this space to also include representations for prosodic characteristics.

An overview of the architecture of SONAR EXPRESSIVE is shown in Figure 6. It comprises two encoders: a frozen SONAR text/speech encoder to capture semantics (SONAR embedding) and a trainable speech encoder that captures speech properties other than semantics (SPEECHPROP embedding). Then, given a combination of both the SPEECHPROP vector (i.e., prosody, etc.) and the semantic vector, the objective is to reconstruct the input speech, represented using EnCodec units (Défossez et al., 2022).

Given that SONAR EXPRESSIVE has the ability to expressively decode input speech, we leveraged this as another data source for model training. We began with unaligned speech segments, applied the same pre-processing as used for SONAR EXPRESSIVE model pre-training (Duquenne et al., 2023b), and randomly sampled segments from each non-English language (French, German, Italian, Mandarin, and Spanish). As we observed that semantic preservation for the SONAR semantic encoder was higher given an English text-based input (Duquenne et al., 2023b), segments from each non-English language were translated into English text using the SONAR encoders/decoders. Each non-English speech segment and English text translation were then expressively decoded into English. An overview of the decoded data is shown in Table 13.

#### 4.1.6 Controllable TTS (cTTS) data augmentation

One limitation of automatically aligned expressive data is that the prosody of the audio data may not be perfectly aligned between source and target speech (e.g., speech rate and pause location). A controllable TTS (cTTS) system is able to control the speech rate and pause location of the synthesized speech from the text prompt. Therefore, we leveraged controllable TTS to synthesize more prosody-aligned speech-to-speech data.

![](images/4b64ae25fa10fcda5c661e1ce8c8bb995af2e69101613505009e9d0f382f75bc.webp)

Figure 6 - Model architecture for Sonar Expressive.

<table><tr><td rowspan="2">Language</td><td colspan="2">Total hours</td><td colspan="2">Avg. segment duration (s)</td></tr><tr><td>English</td><td>Lang.</td><td>English</td><td>Lang.</td></tr><tr><td>French</td><td>1,651</td><td>1,784</td><td>2.97</td><td>3.22</td></tr><tr><td>German</td><td>1,622</td><td>1,865</td><td>2.92</td><td>3.36</td></tr><tr><td>Italian</td><td>1,562</td><td>1,891</td><td>2.82</td><td>3.41</td></tr><tr><td>Mandarin</td><td>1,672</td><td>1,694</td><td>3.02</td><td>3.06</td></tr><tr><td>Spanish</td><td>1,567</td><td>1,841</td><td>2.83</td><td>3.33</td></tr></table>

Table 13 - Statistics of data decoded with Sonar Expressive.

We first sample English monolingual text to augment from. Then, we inserted one paired quote into each English text and ran NLLB (NLLB Team et al., 2022) Dense-3.3B model for translating into all five languages (French, German, Italian, Mandarin, and Spanish). Followed by further filtering on the translation output to ensure only one paired quote exists, we randomly replaced the paired quote in the source and target text with one of the three augmentation instructions: 1) no augmentation, 2) equal chance to insert the pause at the first or second quote, with a randomly chosen pause duration between 0.3 and 1.5 seconds and the quote converted to a special pause token. We used an internal controllable TTS system for all languages except Mandarin Chinese. For Mandarin Chinese, we trained a VITS (Kim et al., 2021) model on 15-hour speech data. We used these systems to synthesize speech with a random utterance-level speech-rate manipulation between 70% and 130%.

#### 4.1.7 Comparing across data sources

Table 14 describes the characteristics of each dataset in four aspects: style, speaker diversity, expressiveness, and expressivity alignment. Spontaneous style indicates that the speech is more natural, while acted speech implies that the speech can be more expressive yet less natural. The commissioned datasets have the lowest speaker diversity because the data collection was expensive and time-consuming. While expressive alignment can provide a large amount of parallel data, such speech pairs are mostly aligned in sentence-level styles due to the choice of prosody score. Further filtering can be done to refine the datasets to be better aligned in speech rate and pauses. In theory, video alignment should generate speech pairs with the best expressivity alignment. However, we find that due to the constraint of time alignment in videos and the characteristics of different languages, speech for some languages may be much faster than others. Controllable TTS data provides speech pairs that have the best alignment in speech rate and pauses, but the speech is monotonic and lacks sentence-level expressiveness such as emotions.

<table><tr><td rowspan="2"></td><td colspan="2">Commissioned</td><td colspan="2">Automatically Aligned</td><td colspan="2">Synthetic</td></tr><tr><td>mExpresso</td><td>mDRAL</td><td>Expressive Alignments</td><td>Video Alignments</td><td>SONAR Expressive</td><td>cTTS</td></tr><tr><td>Style</td><td>acted</td><td>spontaneous</td><td>spontaneous</td><td>acted</td><td>spontaneous and synthetic pairs</td><td>synthetic</td></tr><tr><td>Speaker diversity</td><td>low</td><td>low</td><td>high</td><td>medium</td><td>high</td><td>low</td></tr><tr><td>Expressiveness</td><td>high</td><td>medium</td><td>medium</td><td>high</td><td>medium</td><td>low</td></tr><tr><td colspan="7">Expressivity alignment</td></tr><tr><td>Sentence-level style</td><td>√</td><td>√</td><td>√</td><td>√</td><td>√</td><td>✕</td></tr><tr><td>speech rate</td><td>√</td><td>√</td><td>✕</td><td>✕</td><td>✕</td><td>√</td></tr><tr><td>pause</td><td>✕</td><td>√</td><td>✕</td><td>✕</td><td>✕</td><td>√</td></tr><tr><td>same voice</td><td>✕</td><td>√</td><td>✕</td><td>✕</td><td>√</td><td>√</td></tr></table>

Table 14 - Datasets characteristics. We compare commissioned, automatically aligned, and synthetic data on style, speaker diversity, expressiveness, and sentence-level prosody alignment.

#### 4.1.8 Training data pre-processing

Once data was collected, we then performed the following augmentations in order to form (source-target) speaker-aligned, clean speech data with transcriptions: (1) denoising, (2) silence removal, (3) transcription, and (4) vocal style conversion. Since datasets come from various sources (with varying audio qualities), not all preprocessing steps described above must be applied to each. For example, cTTS has no background noise, so no denoising was needed. We have a commissioned dataset with no background noise but with leading and trailing silence, so silence removal is required. Vocal style conversion was applied to all datasets except for SONAR Expressive since we observed such qualities were already mostly preserved. Since cTTS and commissioned datasets already had transcriptions available, no ASR was needed. An overview of which preprocessing steps were applied for each dataset is shown in Table 15, and an overview of the number of hours collected for each dataset is shown in Table 16.

<table><tr><td></td><td>Expressive Alignments</td><td>Sonar Expressive</td><td>Video Alignments</td><td>Commissioned</td><td>cTTS</td></tr><tr><td>Denoising</td><td>✓</td><td>✓</td><td>✓</td><td>✕</td><td>✕</td></tr><tr><td>Silence Removal</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✕</td></tr><tr><td>Vocal Style Conversion</td><td>✓</td><td>✕</td><td>✓</td><td>✓</td><td>✓</td></tr><tr><td>Transcription</td><td>✓</td><td>✓</td><td>✓</td><td>✕</td><td>✕</td></tr></table>

Table 15 - Data pre-processing. pre-processing steps applied to each dataset.

In order to perform denoising we used the publicly available Demucs tool $^{13}$ (Rouard et al., 2023).

13 https://github.com/facebookresearch/demucs

Leading and trailing silences were removed using Silero voice activity detection (Silero, 2021), and ASR was run using Whisper $^{14}$ (Radford et al., 2022).

14 WHISPER-LARGE-V2 model Denoising and silence removal were applied in sequence (i.e. once data was denoised, the outputs were fed as input to the silence removal step). Additionally transcription, where applicable, was performed following silence removal since it is possible in rare cases that some verbal utterances may not be recognized by voice activity detection.

Vocal style conversion with Unit Voicebox. The lack of speaker and prosody-aligned data is one challenge of translation modeling with expressivity. We created such aligned data with a unit-based Voicebox. Voicebox is a flow-matching model supporting preserving the style of one's voice via text-to-speech synthesis (Le et al., 2023). It takes prompt audio and phoneme sequence as input and then generates speech output with the speaking style of the prompt and semantics of the phonemes. We propose UNIT VOICEBOX, adapted from the phoneme-based Voicebox framework with the following changes:

<table><tr><td></td><td>Expressive Alignments</td><td>Sonar Expressive</td><td>Video Alignments</td><td>Commissioned</td><td>cTTS</td></tr><tr><td>French</td><td>4,376</td><td>1,784</td><td>299</td><td>0</td><td>1,515</td></tr><tr><td>German</td><td>2,122</td><td>1,865</td><td>122</td><td>17</td><td>1,503</td></tr><tr><td>Italian</td><td>1,118</td><td>1,891</td><td>68</td><td>18</td><td>1,614</td></tr><tr><td>Mandarin</td><td>116</td><td>1,694</td><td>286</td><td>14</td><td>1,402</td></tr><tr><td>Spanish</td><td>4,242</td><td>1,841</td><td>237</td><td>31</td><td>1,637</td></tr><tr><td>Total</td><td>11,974</td><td>9,075</td><td>1,012</td><td>80</td><td>7,671</td></tr></table>

Table 16 - Data statistics. Number of source hours per dataset.

\- Speech units. To remove the reliance on texts and phonemes, we replaced phonemes with discrete units as semantic representations of speech. These speech units have been used by SEAMLESSM4T v2, which are speech representations from XLS-R quantized with k-means clustering.

\- Language embedding. As we aimed to enable multilingual speech synthesis, integrating language information helps the model distinguish languages and generate more natural-sounding speech in various languages. We do this via language embedding. Specifically, each language was assigned a set of learnable embeddings, and the language embeddings were concatenated with the unit embedding when the semantic units were vectorized.

UNIT VOICEBOX was first pre-trained on large-scale multilingual speech corpora (c.f. Section 4.4) to learn prompt-based natural-sounding speech synthesis. To enable the model to better capture speaking styles, we further finetuned it on high-quality emotional speech.

The trained UNIT VOICEBOX was applied to mExpresso, expressive, and video alignments to boost their prosody matching by explicitly converting paired utterances to the same vocal style. As for cTTS data aligned in pauses and speed but lacking in emotions, we applied UNIT VOICEBOX to enhance emotional strength and vocal style variation in speech. We prepared multilingual emotional data as the style prompt and multi-speaker speech as the speaker prompt. UNIT VOICEBOX takes either style or speaker prompt and transfers its voice style to the aligned speech in the cTTS data. Some heuristics were adopted below to optimize the synthesized speech quality when pairing prompt with cTTS data:

\- Speech rate matching. We measured the speech rate of prompt and cTTS speech by the number of syllables per second, and they are paired when the speech rate difference is no larger than one.

\- Duration matching. As demonstrated in recent studies (Borsos et al., 2023; Wang et al., 2023a), it is harder to transfer the prompt's voice style to a long speech, and thus, a longer prompt is needed to provide more acoustic information and improve the transfer quality. A prompt is paired with cTTS speech when it is no less than one-third of the cTTS duration.

\- Mixing style and speaker prompts. Style prompts from multilingual emotional data are usually limited in quantity and further constrained by the number of speakers. To balance the style and speaker diversity in augmented speech, we set the ratio between style and speaker prompt to 0.8 (i.e., 80% of cTTS speech were paired with style prompts, and the rest were paired with multi-speaker prompts).

### 4.2 Expressive Modeling

The proposed SEAMLESSEXPRESSIVE translation system, as illustrated in Figure 7, incorporates expressivity embedding in both the translation model and speech generator of the SEAMLESSM4T v2's design. This allows us to maintain high semantic translation quality given by the backbone system. In other words, we propose a cascaded expressive modeling pipeline that consists of two main sub-modules: (1) PROSODY UNITY2, which is a prosody-aware speech-to-unit translation model based on UNITY2 architecture, and (2) PRETSSEL, a novel textless acoustic model featuring cross-lingual expressivity preservation during unit-to-speech generation.

PROSODY UNITY2 and PRETSSEL are designed to complement each other in transferring the expressiveness of source language speech. That means, PROSODY UNITY2 aims to transfer phrase-level prosody such as speech rate or pauses, while PRETSSEL transfers utterance-level expressivity like the style of one's voice. From the following sections, we first introduce PRETSSEL and PROSODY UNITY2 architectures and how they can transfer these expressivity aspects from source language to target language speech. Then, we discuss how both components are used together to give rise to expressive speech-to-speech translation.

![](images/fa3c9b04d2f58f0794825f6b887ac54fdb4babfa1d252a5a7d4093949b7e4fa1.webp)  
Figure 7 - Overview of SeamlessExpressive. Model architecture with two main-submodules, PROSODY UNITY2 and PRETSSEL.

#### 4.2.1 PRETSSEL: Expressive unit-to-speech generator

For the high-quality cross-lingual expressivity transfer, we propose a Paralinguistic REpresentation-based TextleSS acoustic modEL, or PRETSSEL. PRETSSEL can efficiently disentangle semantic and expressivity components from source language speech through unsupervised speech reconstruction pretraining. The overall architecture of PRETSSEL and its pretraining process are illustrated in Figure 8. More specifically, PRETSSEL was pretrained to reconstruct 80-dimensional Mel-filterbank features of input speech from the deduplicated (or reduced) XLS-R units with 10k k-means clustering and the same Mel-filterbank features. After pretraining, the model is capable of expressivity-preserving Mel-filterbank generation by taking a unit sequence in the target language and Mel-filterbank features in source speech as the expressive prompt. Lastly, the HiFi-GAN vocoder (Kong et al., 2020) synthesizes speech waveform from the Mel-filterbank features.

The proposed PRETSSEL is composed of expressivity encoder that extracts expressivity embedding vector from the source language speech and the textless acoustic model that generates the Mel-filterbank features from expressivity embedding and the XLS-R units. We detail each module in the following subsections.

Expressivity encoder. The expressivity encoder extracts a 512-dimensional expressivity embedding vector containing high-level paralinguistic representations from the input 80-dimensional Mel-filterbank features. As a backbone network, we adopted a modified version of the ECAPA-TDNN architecture. The choice of the model architecture was motivated by its high performance in extracting speech's acoustic representation (Desplanques et al., 2020). In our model, we replaced the batch normalization layer (Ioffe and Szegedy, 2015) with layer normalization (Ba et al., 2016) for consistent performance at different batch sizes. Once expressivity embedding is extracted, we normalized it with the L2 norm to make the training process more stable.

Note that the XLS-R units mainly contain linguistic information of speech (Seamless Communication et al., 2023). Thus, as mentioned by Skerry-Ryan et al. (2018), the information that expressivity embedding learns becomes paralinguistic information, including prosody information and other acoustic properties such as the style of one's voice. As a result, when it comes to expressive S2ST, both prosody and vocal style characteristics can be efficiently transferred to output speech by extracting expressivity embedding from source language

![](images/0110226c7d941ae9fe4377baabfca5ac088c5d641698107db5c24a5d62c6df5b.webp)  
Figure 8 - PRETSSEL pre-training. Illustration showing the three loss terms of Equation (21) used to optimize PRETSSEL's parameters.

speech.

Textless acoustic model. The textless acoustic model predicts a Mel-filterbank features of output speech for given expressivity embedding and XLS-R units. We adopted a non-autoregressive (NAR) Transformer model derived from FastSpeech2 (Ren et al., 2021a), where the XLS-R units are used as a linguistic input instead of text or phoneme sequence.

Specifically, the content encoder first extracts a high-level context representation from XLS-R units using a positional encoding layer followed by feed-forward Transformer (FFT) blocks. Then, expressivity encoder predicts unit-level local prosody features defined by F0 and energy contours and adds them to the context encoder output. The Gaussian upsampler proposed by Shen et al. (2020) is adopted to upsample the unit-level hidden sequence to the frame-level time scale using unit duration. Mel-decoder then generates the Mel-filterbank features of output speech from an upsampled hidden sequence using a positional encoding layer followed by FFT blocks. To predict more naturally generated Mel-filterbank features, we used PostNet, proposed by Shen et al. (2018), to compensate for the residual signal that the decoder's FFT blocks could not capture.

Even though the overall architecture is similar to FastSpeech2, there are clear differences. First, we actively used expressivity embedding and language embedding vectors during the Mel-filterbank generation process for effective language-dependent expressivity transfer. In particular, inspired by Zaïdi et al. (2022), we applied FiLM conditioning layer (Perez et al., 2018; Oreshkin et al., 2018) for conditioning prosody and language embeddings to every FFT block output and local prosody predictor as:

$$
\begin{array}{c} \operatorname{film} (h, c) = (\gamma + 1) \cdot h + \beta , \\ \gamma = f _ {1} (c) \cdot \theta_ {\gamma}, \\ \beta = f _ {2} (c) \cdot \theta_ {\beta}, \end{array}\tag{20}
$$

where h, c are respectively the hidden representation and the corresponding conditional embedding; $f_{1}, f_{2}$ are linear projections and $\theta_{\gamma}, \theta_{\beta}$ are learnable scalar parameters. The intuition behind this parameterized layer is to adjust the conditional embedding vector given its value relative to the hidden representation at every time step.

Second, instead of predicting the unit duration with the internal local prosody predictor (Ren et al., 2021a), we used predicted duration from UNITY2 for its better unit sequence modeling. For a given unit duration obtained by UNITY2, we simply converted it to Mel-duration by scaling it by a factor of two, which is the ratio between intervals of Mel-filterbank features (i.e., 10 ms) and unit extraction (i.e., 20 ms). Then, we used a Gaussian upsampler (Shen et al., 2020) to upsample unit-scale features to match the Mel-scale features. Unlike the original Gaussian upsampler that predicts the standard deviation of the Gaussian component, we set it to a constant value $T^{2} = 10$ for simplicity. As mentioned in Shen et al. (2020), this is more similar to the single Gaussian soft monotonic attention compared to the length regulator of FastSpeech2 mimicking hard monotonic attention. Thus, the upsampled hidden features show continuous transition at the unit boundary, which is more efficient for representing continuously varying target Mel-filterbank features.

We also propose to split the binary voiced/unvoiced (VUV) flag from the F0 contour and separately predict them during the local prosody prediction process. After predicting continuous F0 contour and binary VUV flag, we combine them by simply masking F0 values at unvoiced regions to zero. By externally imposing VUV properties during the local prosody encoding process, the model can more distinctively represent VUV properties in its output Mel-filterbank features.

Unsupervised pretraining. During pretraining, expressivity encoder and textless acoustic model are jointly trained to minimize three loss terms:

$$
\mathcal {L} _ {t o t a l} = \mathcal {L} _ {m e l} + \lambda_ {l} \cdot \mathcal {L} _ {l o c a l} + \lambda_ {f} \cdot \mathcal {L} _ {f i l m},\tag{21}
$$

where $L_{mel}$, $L_{local}$, and $L_{film}$ denote Mel-filterbank prediction loss, local prosody prediction loss, and L2 regularization loss at the FiLM layer, respectively; $\lambda_{v}$ and $\lambda_{v}$ denote weight terms for $L_{local}$ and $L_{film}$ that are set to be 1.0 and 0.001, respectively. Each term is formulated as follows:

$$
\mathcal {L} _ {m e l} = \mathcal {L} _ {1} (\hat {y} _ {b e f o r e}, y) + \mathcal {L} _ {2} (\hat {y} _ {b e f o r e}, y) + \mathcal {L} _ {1} (\hat {y} _ {a f t e r}, y) + \mathcal {L} _ {2} (\hat {y} _ {a f t e r}, y),\tag{22}
$$

$$
\mathcal {L} _ {l o c a l} = \mathcal {L} _ {2} (\hat {p}, p) + \mathrm{BCE} (\hat {u}, u) + \mathcal {L} _ {2} (\hat {e}, e),\tag{23}
$$

$$
\mathcal {L} _ {f i l m} = \sum_ {\theta_ {\gamma}, \theta_ {\beta}} \left(\theta_ {\gamma} ^ {2} + \theta_ {\beta} ^ {2}\right),\tag{24}
$$

where $\mathcal{L}_{1}(\cdot,\cdot)$, $\mathcal{L}_{2}(\cdot,\cdot)$ and $\mathrm{BCE}(\cdot,\cdot)$ denote L1, L2, and binary cross-entropy losses, respectively; $\hat{y}$ and y denote predicted and reference Mel-filterbank features, respectively; before and after subscripts imply the one before and after PostNet, respectively; p, e, and u denote log-scale pitch contour where its unvoiced region is linearly interpolated, log-scale energy, and VUV flag, respectively. We involve $L_{film}$ for better generalization performance of the textless acoustic model as reported in Oreshkin et al. (2018). Note that each loss term does not require any text transcriptions or human data annotations, and it is easily scalable to large-scale data and more language directions.

Relationship to prior works. The key difference of PRETSSEL-based expressive S2ST system compared to SEAMLESSM4T v2 is that it utilizes source language's expressivity embedding during the speech generation process. The unit-based HiFi-GAN for SEAMLESSM4T v2 reconstructs speech waveform from XLSR-R units and language embedding without any connection to expressivity information. Thus, it tends to produce monotone speech in terms of vocal style and prosody. In contrast, the proposed PRETSSEL overcomes this limitation by explicitly conditioning source language's expressivity embedding.

A work similar to PRETSSEL is the PROSODY2VEC framework (Qu et al., 2022). It similarly proposed a textless acoustic model based on Tacotron2 (Shen et al., 2018) by replacing phoneme input with HuBERT units (Hsu et al., 2021). The major differences between our effort and PROSODY2VEC are: (1) we adopted NAR FastSpeech2-based acoustic model for fast inference, (2) we integrated this model into expressive S2ST system, and (3) we adopted XLS-R units for the easy language scalability.

On the other hand, the POLYVOICE (Dong et al., 2023) also adopted a similar cascaded approach for expressive S2ST by incorporating cascaded language models (LMs) at speech-to-unit translation and unit-to-speech generation modules. In particular, it uses hybrid AR and NAR LM to generate SoundStream units (Zeghidour et al., 2022) at target language from the target language's HuBERT units and the source language's SoundStream units. Despite its high-quality expressive translation, PRETSSEL has strong benefits considering hybrid AR and NAR LM's lower inference speed. Even though UNIT VOICEBOX described in Section 4.1.8 can be a good alternative as an NAR unit-to-speech generator, it still lags inference speed compared with PRETSSEL because its architecture requires heavier model size. More analysis is included in Section 4.4.

#### 4.2.2 Prosody UnitY2: Expressive speech-to-unit translation model

![](images/34d6ef2d9210559c30790bd3597a43b06fea398404416f3a04d1a0ed51b74054.webp)  
Figure 9 - Prosody UnitY2. Illustration of modules building on UNITY2.

For the expressive speech-to-unit translation, we propose a PROSODY UNITY2, which incorporates PRETS-SEL's expressivity embedding during the unit generation process. As illustrated in Figure 9, the proposed PROSODY UNITY2 is based on UnitY2's architecture that takes Mel-filterbank features of source language speech as input, and outputs 20-ms interval XLS-R 10K units of target language speech.

Prosody-aware NAR T2U architecture. To better transfer expressivity information of source speech during the unit generation process, PROSODY UNITY2 injects expressivity embedding extracted by expressivity encoder from the source speech into various positions of NAR T2U component: (1) adding expressivity embedding to the output of subword-length T2U encoder, and (2) conditioning the unit duration predictor and NAR unit decoder on the transformed expressivity embedding by a FiLM layer, as described in Equation (20).

Components in UNITY2, such as the duration predictor and NAR unit decoder, are capable of word/phrase-level prosody modeling concerning pauses and speech rate. However, it remains a non-trivial task for UNITY2 to preserve them because its T2U component does not predict units explicitly conditioned on acoustic information from source speech. The proposed prosody-aware T2U component can effectively address this limitation by integrating expressivity embedding into unit prediction.

<table><tr><td>Set</td><td>cmn</td><td>deu</td><td>eng</td><td>fra</td><td>ita</td><td>spa</td></tr><tr><td>Training</td><td>12,771</td><td>1,965</td><td>44,571</td><td>1,073</td><td>247</td><td>915</td></tr><tr><td>Validation</td><td>20</td><td>14</td><td>16</td><td>10</td><td>5</td><td>10</td></tr></table>

Table 17 - PRETSSEL data statistics. Duration in hours of PRETSSEL pretraining datasets per language.

Fine-tuning pretrained components. We used the S2TT model described in Section 3.2.2 as the foundation model and deployed it to initialize the speech encoder and the first-pass text decoder of PROSODY UNITY2. The MAdaptor layer of the S2TT component of PROSODY UNITY2 is initialized using the GeLU activation function (where the original model uses ReLU), allowing the model to avoid quick overfitting during finetuning. In contrast to the training design of Section 3.4, we finetuned the parameters of the S2TT component so that the text decoder is able to learn pause labels located in our text training data.

In addition, for efficient prosody-aware training, we initialized expressivity encoder from the parameters of the pretrained PRETSSEL. Then, all model parameters, including S2TT and expressivity encoder, were jointly trained to optimize conventional UNITY2 training criteria, as explained in Section 3.3.4.

#### 4.2.3 Expressive S2ST with SeamlessExpressive

As illustrated in Figure 7, we separately trained PROSODY UNITY2 and PRETSSEL and constructed the proposed SEAMLES EXPRESSIVE by cascading the two components. During inference, PROSODY UNITY2 translates source speech into XLS-R units of target language conditioned by expressivity embedding. Given unit duration and reduced units, the textless acoustic model of PRETSSEL synthesizes the Mel-filterbank features of target language speech from XLS-R units. Specifically, the concatenated vector of the source language's expressivity embedding and the target language's language embedding are used as the conditional vector of the acoustic model. Finally, the HiFi-GAN vocoder (Kong et al., 2020) converts Mel-filterbank features into the speech waveform.

### 4.3 Experimental Setup

PRETSSEL. To train PRETSSEL, we extracted 80-dimensional Mel-filterbank features and 10K XLS-R units using the same methods as SEAMLESSM4T v2. Then, we applied zero-mean and unit-variance normalization to input and output Mel-filterbank features to stabilize model training.

To extract F0 and VUV flag, we first extracted F0 in every 5 ms by using DIO algorithm (Morise et al., 2016). Then, we obtained VUV flag specifying non-zero values of F0, while obtaining continuous F0 contour by linearly interpolating zero values. To extract energy, we extracted energy contour every 5 ms using a 35-ms Hanning window. Using the duration of unit, all F0, VUV flag, and energy features were averaged to have a reduced unit-scale. Finally, we converted linear F0 and energy values into log-scale.

At the pretraining stage, we collected several multilingual datasets covering six languages described at Section 4.1. We summarize the data statistics in Table 17. To alleviate language imbalance in training data, we applied temperature-based resampling with the temperature set to 5. For better generalization of expressivity embedding, SpecAugment (Park et al., 2019) with frequency mask with a maximum width of 8 and time mask with a maximum width of 10 was applied on the fly during training. The PRETSSEL model was trained by 500k iteration using 16 V100 GPUs with a learning rate of $10^{-4}$.

We randomly sampled 10k utterances from each language of PRETSSEL training data. and trained a HiFi-GAN model (Kong et al., 2020) for one million iterations with a fixed batch size of 16, batch length of 8,960, and 8 V100 GPUs. We modified the original HiFi-GAN's upsampling scales from [8, 8, 2, 2] to [5, 4, 4, 2] because the Mel-filterbank features's 10-ms frame interval equals 160 samples. We further fine-tuned the HiFi-GAN vocoder by using the output of the PRETSSEL for 400k iterations to prevent the quality degradation from over-smoothing problem (Bishop, 1994). Specifically, we generated over-smoothed Mel-filterbank features by inference PRETSSEL under teacher-forcing mode to prepare a pair of Mel-filterbank features and waveform for fine-tuning. All other training settings follow the original HiFi-GAN training setup (Kong et al., 2020).

UNIT VOICEBOX is pre-trained on the data in Table 17 as PRETSSEL. We include a baseline S2ST system with PRETSSEL as the acoustic model (see Model 4 in Table 19) to compare with PRETSSEL in speech synthesis. For data preprocessing introduced in Section 4.1, we further finetune UNIT VOICEBOX on emotional data to synthesize diverse speech. We describe more pre-training and finetuning details in the Appendix.

<table><tr><td></td><td>Expressive Alignments</td><td>Sonar Expressive</td><td>Video Alignments</td><td>Commissioned</td><td>cTTS</td></tr><tr><td>French</td><td>1,949</td><td>646</td><td>299</td><td>0</td><td>1,515</td></tr><tr><td>German</td><td>994</td><td>662</td><td>122</td><td>17</td><td>1,503</td></tr><tr><td>Italian</td><td>286</td><td>688</td><td>68</td><td>18</td><td>1,614</td></tr><tr><td>Mandarin</td><td>110</td><td>42</td><td>286</td><td>14</td><td>1,402</td></tr><tr><td>Spanish</td><td>1,729</td><td>866</td><td>237</td><td>31</td><td>1,637</td></tr><tr><td>Total</td><td>5,068</td><td>2,904</td><td>1,012</td><td>80</td><td>7,671</td></tr></table>

Table 18 - Prosody UnitY2 data statistics. Number of source speech hours in training data per data source and language direction.

Prosody UnitY2. We combined data from all training data sources and language directions described in Table 18. Given the large amount of SONAR data, we set thresholds and filtered the high-quality data: for SONAR data, we selected source-target pairs with AUTOPCP scores greater or equal to 3.2 and cosine scores greater or equal to 0.75 for all directions. The amount of other data sources used for training is the same as reported in Table 16. With training data in 10 directions between English and five languages, we trained a single multilingual speech-to-unit translation model for conducting objective evaluation with automatic metrics and subjective human evaluation (Section 7.3). For the ablation study, we trained five bidirectional models for each language pair (X-eng and eng-X), one eng-to-many (E2M) model, and one many-to-eng (M2E) model. Those models help us understand how multilingual training affects translation performance.

All models were trained with a learning rate of $5 \times 10^{-5}$. Bidirectional and M2E models were trained in a distributed setup with an effective batch size of 302k tokens; E2M and M2M have a larger batch size of 360k tokens. We set a maximum of 600k training steps and adopted an early stop policy such that model training is stopped when validation loss has not been improved for the last 5 runs. The checkpoint with the best validation loss is used for evaluation.

Automatic metrics. We adopted the following automatic metrics to measure both the semantics and the expressive aspects of SEAMLESSEXPRESSIVE.

\- ASR-BLEU. Our expressive translation systems must maintain high-quality content translation. We do model selection and analysis using average BLEU for S2TT and ASR-BLEU for S2ST (see Appendix H). This pair of scores allows us to see the final model performance and how much the translation quality alters between text and its audio realization.

\- Vocal style similarity (VSim). Embeddings are extracted from generated and source speech using a pretrained WavLM-based encoder (Chen et al., 2022). We measured the cosine similarity of the embeddings (as in Voicebox (Le et al., 2023)).

\- AutoPCP score. For sentence-level prosody transfer, we relied on the AutoPCP model trained on multilingual data (see Section 7.1 for more details).

\- Rhythm: speech rate Spearman correlation (Rate) and joint pause alignment score (Pause). Speech rate is estimated from source and generated speech as described in Section 7.1, and we report Spearman correlation between the rates of the source and the target. Pause preservation was measured using the weighted mean joint pause alignment score from the rhythm evaluation toolkit described in Section 7.1.

### 4.4 Results and Discussion

In this section, we trained SEAMLESSEXPRESSIVE models for expressive speech-to-speech translation. A card for these models is available in Appendix C. We also perform empirical evaluation on SEAMLESSEXPRESSIVE models together with different baselines, and 10 translation directions are included: English↔{French (fra), German (deu), Italian (ita), Mandarin (cmn), Spanish (spa)}.

Models. Table 19 summarizes the model list for expressive S2ST evaluation. Given current progress in vocal style-preserved text-to-speech such as Coqui-XTTS $^{15}$, we included a strong cascaded baseline, Model 1, which consists of speech-to-text modules in SEAMLESSM4T v2 and the text-to-speech model Coqui-XTTS.

15 https://huggingface.co/coqui/XTTS-v2

Our proposed model is Model 5, SEAMLESSEXPRESSIVE trained with 5-eng and eng-5 translation data. A natural baseline is Model 2, SEAMLESSM4T v2, which serves as our foundational model. To analyze the performance of PRETSSEL, Model 3, which replaced the unit HiFi-GAN in SEAMLESSM4T v2 with PRETSSEL, is included as another baseline to measure the effectiveness of PROSODY UNITY2 when compared against Model 5 and evaluates PRETSSEL in comparison with Model 2.

As UNIT VOICEBOX is able to convert units to speech and is also used for training data augmentation, we introduced Model 4 to compare PRETSSEL with UNIT VOICEBOX in speech generation. For a fair comparison with PRETSSEL, the pretrained checkpoint of UNIT VOICEBOX is used in Model 4, and the finetuned UNIT VOICEBOX is only for the purpose of data augmentation.

<table><tr><td>ID</td><td>Model</td><td>Speech-to-Unit/Text</td><td>Unit/Text-to-Speech</td></tr><tr><td>1</td><td>S2TT +TTS</td><td>SEAMLESSM4T v2S2TT</td><td>Coqui-XTTS</td></tr><tr><td>2</td><td>SEAMLESSM4T v2</td><td>UNITY2</td><td>Unit HiFi-GAN</td></tr><tr><td>3</td><td>-</td><td>UNITY2</td><td>PRETSSEL</td></tr><tr><td>4</td><td>-</td><td>PROSODY UNITY2</td><td>UNIT VOICEBOX</td></tr><tr><td>5 (proposed)</td><td>SEAMLESSEXPRESSIVE</td><td>PROSODY UNITY2</td><td>PRETSSEL</td></tr></table>

Table 19 - List of models for expressive S2ST. Model 1 uses text outputs from S2TT to synthesize speech, and Model 2-5 connect speech-to-unit and unit-to-speech components with predicted units.

Evaluation data. We prepared three evaluation sets of expressive speech-to-speech translation in mExpresso, mDRAL (Section 4.1) $^{16}$ and FLEURS.

16 We will release the benchmark sets.

The data statistics of dev and test splits are reported in Table 20.

<table><tr><td rowspan="2"></td><td colspan="2">mExpresso</td><td colspan="2">mDRAL</td><td colspan="2">FLEURS</td></tr><tr><td>Dev</td><td>Test</td><td>Dev</td><td>Test</td><td>Dev</td><td>Test</td></tr><tr><td>Sample #</td><td>25520</td><td>33694</td><td>2715</td><td>2293</td><td>3784</td><td>7438</td></tr><tr><td>Hours</td><td>28.96</td><td>39.67</td><td>5.42</td><td>5.16</td><td>11.31</td><td>23.50</td></tr><tr><td>Total # Speakers</td><td>11</td><td>12</td><td>53</td><td>55</td><td>-</td><td>-</td></tr><tr><td>Total # Male Speakers</td><td>5</td><td>6</td><td>18</td><td>19</td><td>-</td><td>-</td></tr></table>

Table 20 - Descriptive statistics of evaluation data. Statistics of the development (dev) and test splits of mExpresso, mDRAL and FLEURS. Note that we do not have speaker information for FLEURS so these rows are left empty. Since the mExpresso dataset is pivoted out of English, to avoid double counting English volumes we only include the unique English samples in these descriptive statistics (along with the other languages). Table 72 provides these descriptive statistics for each language pair.

Metric comparison. We empirically evaluated models using both dev and test splits of multiple datasets. Covering multiple evaluation metrics, average results $^{17}$ are reported over five X-eng and five eng-X directions, respectively.

17 Watermarking is applied to released models, so they might have slight difference with reported results in the paper.

Table 21 reports test results on mExpresso, Table 22 on mDRAL, and Table 23 on FLEURS. These datasets represent different aspects of systems' performance we focus on. Both mDRAL and mExpresso involve explicit expressivity alignment, thus allowing us to monitor AutOPCP score for sentence-level prosody alignment and speech rate, and mDRAL contains spontaneous speech with natural pauses for us to evaluate the quality of pause preservation. FLEURS is mostly used to examine how the model is maintaining content translation quality from SEAMLESSM4T v2.

<table><tr><td></td><td>Model</td><td> $\uparrow$ ASR-BLEU</td><td> $\uparrow$ AutoPCP</td><td> $\uparrow$ Rate</td></tr><tr><td rowspan="5">X-eng (n = 5)</td><td>1</td><td>31.95</td><td>2.83</td><td>0.35</td></tr><tr><td>2</td><td>34.47</td><td>2.16</td><td>0.08</td></tr><tr><td>3</td><td>34.27</td><td>2.76</td><td>0.27</td></tr><tr><td>4</td><td>39.27</td><td>3.14</td><td>0.64</td></tr><tr><td>5</td><td>39.00</td><td>3.18</td><td>0.63</td></tr><tr><td rowspan="5">eng-X (n = 5)</td><td>1</td><td>28.69</td><td>2.87</td><td>0.39</td></tr><tr><td>2</td><td>30.35</td><td>2.44</td><td>0.09</td></tr><tr><td>3</td><td>30.07</td><td>2.93</td><td>0.29</td></tr><tr><td>4</td><td>34.38</td><td>3.17</td><td>0.65</td></tr><tr><td>5</td><td>34.21</td><td>3.11</td><td>0.65</td></tr></table>

Table 21 - Result on mExpresso test data. Models are compared on ASR-BLEU, AutoPCP and Rate metrics, and we exclude VSim and Pause as mExpresso is acted short speech with only one or two speakers per set.

<table><tr><td></td><td>Model</td><td> $\uparrow ASR-BLEU$ </td><td> $\uparrow VSim$ </td><td> $\uparrow AutoPCP$ </td><td> $\uparrow Rate$ </td><td> $\uparrow Pause$ </td></tr><tr><td rowspan="5">X-eng(n = 5)</td><td>1</td><td>36.69</td><td>0.33</td><td>2.78</td><td>0.24</td><td>0.26</td></tr><tr><td>2</td><td>38.82</td><td>0.05</td><td>2.31</td><td>0.13</td><td>0.14</td></tr><tr><td>3</td><td>38.59</td><td>0.27</td><td>2.87</td><td>0.15</td><td>0.16</td></tr><tr><td>4</td><td>40.13</td><td>0.36</td><td>3.13</td><td>0.63</td><td>0.39</td></tr><tr><td>5</td><td>40.18</td><td>0.28</td><td>3.19</td><td>0.64</td><td>0.39</td></tr><tr><td rowspan="5">eng-X(n = 5)</td><td>1</td><td>23.63</td><td>0.39</td><td>2.61</td><td>0.21</td><td>0.21</td></tr><tr><td>2</td><td>25.32</td><td>0.06</td><td>2.36</td><td>0.06</td><td>0.14</td></tr><tr><td>3</td><td>24.75</td><td>0.33</td><td>2.76</td><td>0.09</td><td>0.14</td></tr><tr><td>4</td><td>34.13</td><td>0.40</td><td>2.92</td><td>0.58</td><td>0.35</td></tr><tr><td>5</td><td>33.82</td><td>0.33</td><td>2.92</td><td>0.59</td><td>0.36</td></tr></table>

Table 22 - Result on mDRAL test data. All evaluation metrics are reported as mDRAL is spontaneous expressive speech which is useful for comparing different aspects of prosody.

<table><tr><td rowspan="2">Model</td><td colspan="2">↑ASR-BLEU</td></tr><tr><td>X-eng (n = 5)</td><td>eng-X (n = 5)</td></tr><tr><td>1</td><td>31.34</td><td>16.59</td></tr><tr><td>2</td><td>31.99</td><td>31.78</td></tr><tr><td>3</td><td>31.81</td><td>29.28</td></tr><tr><td>4</td><td>30.58</td><td>31.58</td></tr><tr><td>5</td><td>30.47</td><td>29.32</td></tr></table>

Table 23 - Results on FLEURS test data. Model are compared on ASR-BLEU only as FLEURS is commonly used to evaluate content preservation in translation.

![](images/ab6bdc31692823f614d5acaa937335d052bfa5483b5e75e888ba14bfb12502cc.webp)  
Figure 10 - Language-specific S2ST performance. Evaluation results of speech-to-speech translation systems with the focus on newly proposed automatic metrics and measured on mDRAL set.

More detailed results in each language direction can be found in the appendix, where Table 73 reports results on mExpresso, Table 74 on mDRAL, and Table 75 on FLEURS data. In this section, we focus on comparing the models' performance on test sets because all conclusions we make also hold on development sets.

Expressive speech-to-unit translation. We compare PROSODY UNITY2 and UNITY2 by looking at Models 5 and 3, which differ in the speech-to-unit module. Model 5 demonstrates competitive ASR-BLEU. Averaged over five X-eng directions, the gains of Model 5 on test data are +4.73 BLEU in mExpresso and +1.59 BLEU in mDRAL while falling behind Model 3 by 1.34 BLEU in FLEURS. The average gains in five eng-X directions are +4.14 and +9.07 BLEU on mExpresso and mDRAL test sets, respectively. Both models have comparable ASR-BLEU in FLEURS eng-X data.

Expressive speech generator. The comparison of Model 3 against Model 2 reflects the effectiveness of PRETSSEL. Models 3 and 2 are close in terms of rate and pause metrics across three datasets, as these aspects are mainly controlled by the speech-to-unit translation model. PRETSSEL makes good improvements in preserving prosody and the style of one's voice in generated speech. Given mDRAL test data in Table 22, PRETSSEL yields +0.22 vocal style similarity and +0.56 AutoPCP in X-eng translations, +0.27 vocal style similarity and +0.4 AutoPCP in eng-X translations. Both models have similar ASR-BLEU, indicating that the preserved expressivity did not severely degrade the intelligibility of the output audio.

Combining into SeamlessExpressive. Combining the strengths of PROSODY UNITY2 and PRETSSEL, SEAMLESSEXPRESSIVE (Model 5) demonstrates not only improved content translation but also better preservation of rhythm, tone, and the style of one's voice over the baseline SEAMLESSM4T v2 (Model 2). Figure 10 further focuses on prosody-related metrics (Pause, Rate, AUTOPCP) and breaks down the performance of each language measured on mDRAL test data, where we see consistent improvement across different language directions.

Alternative expressive speech generator We examine using UNIT VOICEBOX as an alternative option for expressive speech generation. We note that UNIT VOICEBOX, with 329M parameters, is a much larger model than PRETSSEL with 65M parameters. Furthermore, PRETSSEL is faster in speech synthesis: the real-time factor (RTF) of PRETSSEL is 0.014 and 0.089 for UNIT VOICEBOX. Given the 6x lower RTF, PRETSSEL is a better fit as a speech generator considering the model size and inference efficiency when we equip SEAMLES EXPRESSIVE with streaming capability in Section 6. Models 5 and 4 show that the speech generator choice mainly results in a trade-off in vocal style similarity (with UNIT VOICEBOX having higher vocal style similarity), while the performance in AUTOPCP is similar across different language pairs (Figure 10).

Expressive S2TT +TTS cascade We observe that the strong cross-lingual vocal styles and style-preserving TTS system is sensitive to the noise in the source speech, resulting in a much lower ASR-BLEU than SEAMLESSEXPRESSIVE, which is the most fundamental metric of an S2ST system. The TTS system is better in preserving the source speakers' vocal styles, while SEAMLESSEXPRESSIVE outperforms in prosody preservation with consistent gains on AUTOPCP, speech rate, and pause metrics across language directions (Figure 10).

### 4.5 Ablation Study

We conducted ablation experiments to study the effectiveness of different training data and modeling choices. We focused on mDRAL for the ablation studies as it allows us to examine all the semantic and prosodic metrics meaningfully.

#### 4.5.1 Data ablation

We validated the effectiveness of all data sources listed in Table 18 on SEAMLESSEXPRESSIVE by ablating each of them from training with a leave-one-out approach, with results presented in Table 24. We see the major effect of the data sources is on ASR-BLEU. A large amount of parallel training data helps achieve high content translation quality, while the prosody preservation performance can be maintained due to prosody-aligned parallel datasets.

<table><tr><td></td><td> $\uparrow$ ASR-BLEU</td><td> $\uparrow$ VSim</td><td> $\uparrow$ AutoPCP</td><td> $\uparrow$ Rate</td><td> $\uparrow$ Pause</td></tr><tr><td>All data</td><td>54.35</td><td>0.27</td><td>3.28</td><td>0.64</td><td>0.63</td></tr><tr><td>w/o Commissioned</td><td>53.09</td><td>0.26</td><td>3.25</td><td>0.64</td><td>0.64</td></tr><tr><td>w/o Video Alignments</td><td>53.11</td><td>0.27</td><td>3.26</td><td>0.64</td><td>0.61</td></tr><tr><td>w/o cTTS</td><td>52.60</td><td>0.26</td><td>3.27</td><td>0.60</td><td>0.59</td></tr><tr><td>w/o SONAR Expressive</td><td>54.30</td><td>0.27</td><td>3.25</td><td>0.61</td><td>0.59</td></tr><tr><td>w/o Expressive Alignments</td><td>53.54</td><td>0.27</td><td>3.28</td><td>0.66</td><td>0.63</td></tr></table>

Table 24 - Data source ablation. Results on unidirectional spa-eng mDRAL test set.

#### 4.5.2 Semantic and prosodic data filtering

The quality of collected expressive data is variable. Some segments may contain different semantic content, harmful for translation, while others may evince similar content but with different prosody, harmful for expressive translation. With this idea in mind, we conducted an analysis to better understand how to characterize and filter data based on their relevance for training an expressive translation system. For the sake of time, the ablation study described below is conducted only on video-aligned data. We chose this dataset because it is very rich (and also noisy) in terms of both semantic and prosody.

Semantic analysis. The data is split into three equal-sized parts, one for each semantic quality, i.e., high, medium, and low semantic score. The semantic score of a sample is a mixture of several semantic scores:

\- BLASER speech similarity,

\- cosine similarity between source and target text embeddings, and

\- cosine similarity between source and target speech embeddings.

Model 5, SEAMLES EXPRESSIVE, is then finetuned with each data split, all other parameters unchanged, and then evaluated (see Table 25).

Prosody analysis: the case of speech rate. Another important aspect of training an expressive speech translation model is the prosodic quality of the training data. To evaluate the finetuning data's impact, we analyzed the expressive training data and trained several models to contrast the results. For the sake of simplicity, we only considered speech rate in this study, but we evaluated all semantic and prosodic scores.

To compare the speech rates of several languages, it is important to take their relative differences into account since some languages are naturally uttered faster than others. Thus, we first normalized the speech rate of audio files in a language by the mean for that language and calculated the relative difference between source and target normalized speech rates, by dividing by their average, as follows:

$$
\mathrm{SRD} _ {\mathrm{norm}} (\mathrm{S} _ {L 1}, \mathrm{S} _ {L 2}) = \frac {\mathrm{SR} _ {\mathrm{norm}} (\mathrm{S} _ {L 1}) - \mathrm{SR} _ {\mathrm{norm}} (\mathrm{S} _ {L 2})}{\mathrm{SR} _ {\mathrm{norm}} (\mathrm{S} _ {L 1}) + \mathrm{SR} _ {\mathrm{norm}} (\mathrm{S} _ {L 2})},\tag{25}
$$

where $S_{Lx}$ is a segment in language Lx, $SR_{norm}$ is the normalized speech rate of $S_{Lx}$, and $SRD_{norm}$ is the relative speech rate difference.

This measure is then used to split the data into three parts of equal size, similar to what was done for the semantic analysis. By doing this, we hoped to train systems that better model the relative speech rate difference without considering intra-language variance. It is worth noting that by looking at the data, we realized that the data labeled as “semantic/low” added too much noise to the statistics and that removing them before performing the prosodic analysis was beneficial. This means that the three prosodic splits are taken from the high and medium semantic quality data samples only.

<table><tr><td></td><td>Study</td><td>Quality</td><td> $\uparrow ASR-BLEU$ </td><td> $\uparrow VSim$ </td><td> $\uparrow AutoPCP$ </td><td> $\uparrow Rate$ </td><td> $\uparrow Pause$ </td></tr><tr><td rowspan="6">X-eng (n=5)</td><td rowspan="3">Semantic</td><td>Low</td><td>32.15</td><td>0.26</td><td>3.09</td><td>0.62</td><td>0.25</td></tr><tr><td>Medium</td><td>35.40</td><td>0.27</td><td>3.12</td><td>0.64</td><td>0.20</td></tr><tr><td>High</td><td>40.19</td><td>0.27</td><td>3.14</td><td>0.59</td><td>0.27</td></tr><tr><td rowspan="3">Prosody</td><td>Low</td><td>38.90</td><td>0.27</td><td>3.10</td><td>0.50</td><td>0.16</td></tr><tr><td>Medium</td><td>39.61</td><td>0.27</td><td>3.18</td><td>0.62</td><td>0.45</td></tr><tr><td>High</td><td>39.06</td><td>0.27</td><td>3.18</td><td>0.66</td><td>0.44</td></tr><tr><td rowspan="6">eng-X (n=5)</td><td rowspan="3">Semantic</td><td>Low</td><td>22.56</td><td>0.31</td><td>2.84</td><td>0.51</td><td>0.13</td></tr><tr><td>Medium</td><td>28.19</td><td>0.32</td><td>2.88</td><td>0.56</td><td>0.11</td></tr><tr><td>High</td><td>33.48</td><td>0.32</td><td>2.84</td><td>0.54</td><td>0.17</td></tr><tr><td rowspan="3">Prosody</td><td>Low</td><td>32.57</td><td>0.32</td><td>2.83</td><td>0.49</td><td>0.10</td></tr><tr><td>Medium</td><td>32.96</td><td>0.33</td><td>2.88</td><td>0.57</td><td>0.33</td></tr><tr><td>High</td><td>33.48</td><td>0.32</td><td>2.90</td><td>0.63</td><td>0.31</td></tr></table>

Table 25 - Results of data filtering based on semantic and prosody alignment quality on mDRAL test sets.

Ablation results with semantic and prosodic filtering. Table 25 shows the results of finetuning the model with the semantic and prosodic splits of video data for X-eng and eng-X languages pairs, respectively. Note that the results may not improve upon the baseline system (Model 5, SEAMLESSEXPRESSIVE) since we only use the multilingual video data in this study while the baseline model was trained on much more expressive data. The comparison of the finetuning results with the three data splits allows us to draw conclusions on the qualitative aspects of the selected data.

<table><tr><td></td><td> $\uparrow ASR-BLEU$ </td><td> $\uparrow VSim$ </td><td> $\uparrow AutoPCP$ </td><td> $\uparrow Rate$ </td><td> $\uparrow Pause$ </td></tr><tr><td>M2E</td><td>39.58</td><td>0.28</td><td>3.20</td><td>0.64</td><td>0.39</td></tr><tr><td>M2E-JOINT</td><td>39.02</td><td>0.18</td><td>2.92</td><td>0.65</td><td>0.36</td></tr></table>

Table 26 - Results of jointly trained SEAMLESSEXPRESSIVE on mDRAL X-eng test sets.

Let us first look at the semantic study results. The performance gain is consistent across all datasets and language pairs (see Appendix J.3 for language-level breakdown). We clearly see that the high and medium semantic quality data leads to better ASR-BLEU scores, with an increase of up to 8% between semantic/high and semantic/low setups. This motivated us to keep only the average and high semantic quality data splits for the prosodic study. However, models trained with the semantic splits do not necessarily exhibit better prosodic metric scores.

Looking at the results obtained by finetuning the baseline model with prosodic splits, we observe consistent improvements in speech rate and pause evaluation, which is expected. By selecting data according to a prosodic criterion (speech rate in our case), we observe improvements in the prosody metrics without hurting the semantic score (ASR-BLEU) (and sometimes slightly improving it). This makes sense as it tends to confirm that both aspects are correlated and that segments having the same prosody are more prone to be semantically parallel. We can also notice that the vocal style similarity metric is not sensitive to the data refinement and remains stable in all our experiments, since it is mainly controlled by the speech generator.

The results are also consistent across language directions (eng-X and X-eng) and show that all the considered languages can benefit from selecting higher semantic and prosodic quality data. Those good results suggest that a better expressive model could be trained by carefully selecting the expressive data from all corpora before finetuning the model. We note that models reported in Section 4.4 and Section 7.3.2 have not applied such filtering to the training data due to time limit, so we leave that for future work.

#### 4.5.3 Training ablation

Joint training. While our main results come from the cascade of PROSODY UNITY2 and PRETSSEL models trained separately, we also explored joint training of the two components with the same initialization as the cascade. Joint training could mitigate the issue of error propagation in the cascaded model, while it suffers from the constraint of requiring parallel S2ST training data fully aligned in prosody and voice style, which we tackled in data pre-processing described in Section 4.1.8. Specifically, we directed hidden states of NAR T2U decoder to PRETSSEL and jointly trained PROSODY UNITY2 and PRETSSEL to reconstruct target Mel-filterbank features conditioned on outputs from one single shared PRETSSEL encoder. While PRETSSEL encoder should take input from the source speech features during inference, we found that target speech features could help the PRETSSEL decoder improve Mel-filterbank prediction during training. Empirically, during training, we always fed source speech to PRETSSEL encoder for PROSODY UNITY2 conditioning, and randomly fed target or source speech to the PRETSSEL encoder with a probability of 80% and 20% respectively for PRETSSEL conditioning.

As shown in Table 26, joint training exhibits degradation in vocal style similarity and AutOPCP. We conjecture that our pseudo-parallel S2ST data still lags on speaker and prosody alignment compared with human speech. When PRETSSEL is finetuned on our paired training data, its speaker and prosody preservation performance degrades.

Multilingual training. We conducted an ablation study of models trained with different language directions to quantitatively compare how multilinguality affects model performance. Specifically, the following four multilingual variants are considered:

\- SEAMLESSEXPRESSIVE-BILINGUAL: bidirectional SEAMLESSEXPRESSIVE models which are trained for each language pair respectively.

<table><tr><td colspan="2"></td><td> $\uparrow ASR-BLEU$ </td><td> $\uparrow VSim$ </td><td> $\uparrow AutoPCP$ </td><td> $\uparrow Rate$ </td><td> $\uparrow Pause$ </td></tr><tr><td rowspan="3">X-eng(n = 5)</td><td>BILINGUAL</td><td>40.18</td><td>0.27</td><td>3.18</td><td>0.63</td><td>0.36</td></tr><tr><td>M2E</td><td>39.58</td><td>0.27</td><td>3.19</td><td>0.63</td><td>0.38</td></tr><tr><td>M2M</td><td>40.17</td><td>0.27</td><td>3.18</td><td>0.63</td><td>0.38</td></tr><tr><td rowspan="3">eng-X(n = 5)</td><td>BILINGUAL</td><td>33.08</td><td>0.32</td><td>2.91</td><td>0.54</td><td>0.35</td></tr><tr><td>E2M</td><td>32.37</td><td>0.33</td><td>2.87</td><td>0.48</td><td>0.34</td></tr><tr><td>M2M</td><td>33.82</td><td>0.33</td><td>2.92</td><td>0.58</td><td>0.35</td></tr></table>

Table 27 - Results of different multilingual models on mDRAL test sets.

\- SEAMLESSEXPRESSIVE-M2E: multidirectional models trained in 5-to-eng directions.

\- SEAMLESSEXPRESSIVE-E2M: multidirectional models trained in eng-to-5 directions.

\- SEAMLESSEXPRESSIVE-M2M: multidirectional model trained in both 5-to-eng and eng-to-5 directions.

Table 27 compares the translation performance of multilingual models. In X-eng translation, BILINGUAL, M2E and M2M have similar performances in all metrics except for ASR-BLEU. As for eng-X translation, M2M outperforms both BILINGUAL and E2M in ASR-BLEU.

## 5 SeamlessStreaming

In this section, we present SEAMLESSSTREAMING, the first direct simultaneous multilingual and multimodal translation model, initialized from the foundational model SEAMLESSM4T v2 model (Section 3). More specifically, SEAMLESSSTREAMING builds on SEAMLESSM4T v2's language coverage and semantic accuracy to perform direct translations from speech into both speech and text in real time. Like SEAMLESSM4T v2, SEAMLESSSTREAMING supports 101 source languages for speech input, 36 target languages in speech output, and 96 target languages in text output. SEAMLESSSTREAMING also support streaming ASR on 96 languages. An overview of SEAMLESSSTREAMING and its relationship with SEAMLESSM4T v2 is shown as Figure 11. All in all, the highlights of SEAMLESSSTREAMING include:

\- Simultaneous text decoder empowered by Efficient Monotonic Multihead Attention (EMMA) (Section 5.1),

\- Fine-tuning from foundational SEAMLESSM4T v2 model and streaming inference (Section 5.2).

![](images/d0efb1c74c0b36f42479116e62729761af896872479d709b133cb842bfdb2780.webp)  
Figure 11 - A overview of SEAMLESSSTREAMING, and relationship with SEAMLESSM4T v2.

### 5.1 Efficient Monotonic Multihead Attention (EMMA)

In SEAMLESSSTREAMING, the encoder first generates hidden representations from streaming input audio, which are then fed into a simultaneous text decoder. The simultaneous text decoder operates a policy, which decides whether to predict the next token or pause the prediction to consume more context. In our case, we adopted Efficient Monotonic Multihead Attention (EMMA) (Ma et al., 2023) as the simultaneous policy. EMMA is a monotonic attention-based method (Raffel et al., 2017; Chiu\* and Raffel\*, 2018; Arivazhagan et al., 2019; Ma et al., 2020c), that estimates the monotonic alignment during the training time in an unsupervised fashion. In EMMA, each attention head operates an individual simultaneous policy. For simplicity, we only discuss the algorithm for one head, which can be easily extended it to multi-lyaer multihead attention.

#### 5.1.1 Numerical stable estimation

The policy in the simultaneous text decoder is parameterized by a stepwise probability $p_{i,j}$, which represents the probability of generating the next prediction $y_{i}^{text}$ given partial input $x_{\leq j}^{speech}$ and partial output $y_{\leq i-1}^{text}$. $p_{i,j}$ is computed through the stepwise probability networks.

$$
p _ {i, j} = \text { Sigmoid } \left(\frac {\mathbf {F F N} _ {s} (s _ {i - 1}) ^ {T} \mathbf {F F N} _ {h} (h _ {j}) + b}{\tau}\right),\tag{26}
$$

where $FFN_{s}$ and $FFN_{h}$ are multi-layer feedforward networks serving as energy projections, $s_{i-1}$ is i-1-th decoder state and $h_{j}$ is j-th encoder states. b is a learnable bias, initialized by a negative value, which makes it an easier optimization from the offline policy. $\tau$ is the temperature factor to encourage polarized output from the stepwise probability network.

To train the stepwise probability network, we estimated the probability of the alignment of partial output $y_{\leq i-1}^{text}$ with partial input $x_{\leq j}^{speech}$, or the event where there happens to be j source input when the partial output length is i-1. Denote this probability as $\alpha_{i,j}$. Given the stepwise probability from Equation (26), $\alpha_{i,j}$ can be represented as:

$$
\alpha_ {i, j} = p _ {i, j} \sum_ {k = 1} ^ {j} \alpha_ {i - 1, k} \prod_ {l = k} ^ {j - 1} (1 - p _ {i, l}),\tag{27}
$$

which is also known as monotonic attention.

The computation of Equation (27) is not trivial in training time. In prior work on monotonic attention, Equation (27) was estimated into a closed-form representation (Raffel et al., 2017), which computed $\alpha$ in parallel. However, such an estimation is numerically unstable and biased. EMMA, however, introduces a numerical stable estimation of monotonic attention duration training time. This expression can be reformulated into a parallel version (Ma et al., 2023) $^{18}$:

18 See Appendix K.1.1 for the definition of the operators

$$
\alpha_ {i,:} = p _ {i,:} \odot \alpha_ {i - 1,:} \mathbf {t r i u} _ {0} \left(\mathbf {c u m p r o d} _ {2} (1 - \mathbf {t r i u} _ {1} \left(J _ {| x ^ {\text { speech }} | \times 1} \mathbf {r o l l} _ {1} (p _ {i,:})\right))\right).\tag{28}
$$

Notably, this estimation process is of closed-form, with the benefit of numerical stability and unbiasedness (as it does not require a denominator within the equation in (Raffel et al., 2017)). A comprehensive derivation of this closed-form estimation is provided in Appendix K.1.2.

Furthermore, during training, we adapted the infinite-lookback (Arivazhagan et al., 2019; Ma et al., 2020c) version of monotonic attention. Once the $\alpha$ is estimated, we then estimated the softmax weights $\beta$ in encoder-decoder attention as

$$
\beta_ {i j} = \sum_ {k = j} ^ {| x ^ {\mathrm{speech}} |} \left(\frac {\alpha_ {i k} e _ {i j}}{\sum_ {l = 1} ^ {k} e _ {i l}}\right),\tag{29}
$$

where $e_{ij}$ is the attention energy between j-th input and i-th output. Equation (29) can be also computed in parallel as

$$
\beta_ {i:} = e _ {i:} \odot \operatorname{flip} _ {2} \left(\text { cumsum } \left(\operatorname{flip} _ {2} \left(\alpha_ {i:} \odot \frac {1}{\operatorname{cumprod} \left(e _ {i :}\right)}\right)\right)\right).\tag{30}
$$

Finally, the attention of each head used in the training can be expressed as

$$
\operatorname{Attention} (Q, K, V) = \beta V.\tag{31}
$$

#### 5.1.2 Policy regularization

Because only the infinite lookback variant of monotonic attention is applied to SEAMLESSSTREAMING, it is necessary to add regularization loss functions in order to prevent the model from learning a trivial offline policy. As such, we applied two regularizations to the monotonic attention.

Latency describes how much partial information is needed for the model to start translating. Consistent with prior work (Arivazhagan et al., 2019; Ma et al., 2020c), we used expected delays for latency regularization. Denoting the expected delays for i-th target text as $\bar{d}_{i}^{text}$, which is computed as

$$
\bar {d} _ {i} ^ {\mathrm{text}} = \mathbb {E} [ j | i ] = \sum_ {k = 1} ^ {| x ^ {\mathrm{speech}} |} k \alpha_ {i, k}.\tag{32}
$$

Given a latency metric C, the loss term is then computed as

$$
\mathcal {L} _ {\text { latency }} = \mathcal {C} (\bar {d} _ {1} ^ {\text { text }}, \ldots , \bar {d} _ {| y ^ {\text { text }} |} ^ {\text { text }}).\tag{33}
$$

Variance of the alignment characterizes the certainty of an estimation. Arivazhagan et al. (2019) proposed a method to reduce uncertainty by introducing a Gaussian noise to the input of stepwise probability network in Equation (26). However, empirical results show that the method is inefficient, especially when used in speech translation models. Therefore, we propose an alternative regularization-based strategy based on variance estimation. Denoting $\bar{v}_{i}$ as the expected variances of the monotonic alignment for target token $y_{i}^{text}$, $\bar{v}_{i}$ can be expressed as

$$
\bar {v} _ {i} = \mathbb {E} [ (j - \mathbb {E} [ j | i ]) ^ {2} | i ] = \mathbb {E} [ j ^ {2} | i ] - \mathbb {E} [ j | i ] ^ {2} = \sum_ {k = 1} ^ {| x ^ {\text {speech}} |} k ^ {2} \alpha_ {i, k} - \left(\sum_ {k = 1} ^ {| x ^ {\text {speech}} |} k \alpha_ {i, k}\right) ^ {2}.\tag{34}
$$

We then introduced the alignment variance loss as follows:

$$
\mathcal {L} _ {\mathrm{variance}} = \frac {1}{| y ^ {\mathrm{text}} |} \sum_ {i = 1} ^ {| y ^ {\mathrm{text}} |} \bar {v} _ {i}.\tag{35}
$$

Finally, we optimized the model with the following objective:

$$
\mathcal {L} (\theta) = - \log p (y ^ {\mathrm{text}} | x ^ {\mathrm{speech}}) + \lambda_ {\mathrm{latency}} \mathcal {L} _ {\mathrm{latency}} + \lambda_ {\mathrm{variance}} \mathcal {L} _ {\mathrm{variance}},\tag{36}
$$

where $\lambda_{latency}$ and $\lambda_{variance}$ are the loss weights.

### 5.2 Experimental Setup

#### 5.2.1 Fine-tuning from SeamlessM4T v2

Most existing frameworks in streaming translation require training the model from scratch. These approaches often require substantial resources, especially in large multilingual scenarios, such as SEAMLESSM4T v2. To leverage the language coverage and semantics accuracy achieved with the foundational SEAMLESSM4T v2 model, we introduced a two-stage scheme for streaming fine-tuning, as shown in Figure 12.

In the first stage, we only trained a simultaneous speech-to-text model. For the encoder, we reused the SEAMLESSM4T v2 speech encoder and froze it during training. For the decoder, we initialized the parameters of generation network from SEAMLESSM4T v2 text decoder, and randomly initialize stepwise probability networks. Furthermore, we added a negative bias to the stepwise probability networks to let policy optimize from offline policy.

In the second stage, we froze the speech-to-text part of the model, and only trained the text-to-unit model. Similar to the text decoder, we initialized the text-to-unit model from SEAMLESSM4T v2.

For streaming-finetuning, we only used the label and pseudo-labled data described in Section 3.1.

![](images/5f8b6e91a3ca20f2986cd77eae880bceb29f53dbfa06824740ce498da3cb3f7a.webp)  
Figure 12 - Streaming Finetuning of SEAMLESSSTREAMING from SEAMLESSM4T v2. The weight of the module in shadowed boxes were frozen during training.

#### 5.2.2 Streaming inference

We used SIMULEVAL (Ma et al., 2020a) to build the streaming inference pipeline. The overall inference algorithm is illustrated in Algorithm 1. For streaming speech input, we updated the whole encoder every time a new speech chunk is received by the model. Then, we ran the text decoder to generate partial text translation based on a policy. Finally, we passed the text output and decoder states to the text-to-unit model. Because of the new non-autoregressive design of UNITY2 text-to-unit decoder (Section 3.3), we were able to directly feed text decoder states to text-to-unit model to generate aligned unit chunks. We only synthesized speech when the length of unit chunks were greater than a minimal number $L_{unit}$.

#### 5.2.3 Latency metrics

Given the input of the model $x^{speech}$, define the delay of the output text as $d^{text}$, where each element $d_{i}^{text}$ is the length of input utilized in generating the corresponding output element $y_{i}^{text}$. $d_{i}^{text}$ is measured by the number of seconds for speech input. In a simultaneous translation system, $d_{i}^{text} < |x^{speech}|$. Meanwhile, an offline translation means $d_{i}^{text} = |x^{speech}|$ for all i.

Besides quality, we also evaluated the latency of the system. For text output, we used the commonly used metrics Average Lagging (AL) (Ma et al., 2019a) and Length-Adaptive Average Lagging (LAAL) (Papi et al., 2022), with AL defined as

$$
\mathrm{AL} = \frac {1}{\tau (| y _ {i} ^ {\mathrm{text}} |)} \sum_ {i = 1} ^ {\tau (| y _ {i} ^ {\mathrm{text}} |)} d _ {i} ^ {\mathrm{text}} - d _ {i} ^ {*},\tag{37}
$$

where $\tau (|y^{\mathrm{text}}|) = \min \{i|d_i^{\mathrm{text}} = |x^{\mathrm{speech}}|\}$ is the index of the first target translation when the policy first reaches the end of the source sentence. $d_{i}^{*}$ is the ideal policy defined as

$$
d _ {i} ^ {*} = (i - 1) \cdot \frac {| x ^ {\mathrm{speech}} |}{| y ^ {\mathrm{text}} |},\tag{38}
$$

where $y^{text}$ is the reference translation.

In LAAL, $d_{i}^{*}$ is instead defined as

$$
d _ {i} ^ {*} = (i - 1) \cdot \frac {| x ^ {\mathrm{speech}} |}{\max \{| y ^ {\mathrm{text}} | , | \hat {y} ^ {\mathrm{text}} | \}},\tag{39}
$$

where $\hat{y}^{text}$ is the predicted translation.

As suggested by Ma et al. (2020b), $|x^{speech}|$ is measured by the number of source words for text input and in number of seconds of source speech for speech input.

For speech output, we simply used the ending offset, which is the time difference between the end of source speech and the end pf translated speech.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 SEAMLESSSTREAMING Inference Algorithm
Require: $y_{\text{lang}}^{\text{text}}$: Target language tag
Require: $t_{\text{EMMA}}$: Decision threshold for EMMA
Require: $L_{\text{unit}}$: Minimal chunk size for units
Input: Streaming speech $x^{\text{speech}}$
Output: Streaming speech $y^{\text{speech}}$
Output: Streaming text $y^{\text{text}}$
1: $i \leftarrow 1$, $j \leftarrow 0$, $k \leftarrow 0$, $y_0^{\text{text}} \leftarrow y_{\text{lang}}^{\text{text}}$
2: $s_0 \leftarrow \text{TextDecoder}(y_0^{\text{text}})$
3: while $y_{i-1}^{\text{text}} \neq \text{EndOfSequence do}$
4: $j \leftarrow j + 1$
5: $h_{\leq j} \leftarrow \text{SpeechEncoder}(x_{\leq j}^{\text{speech}})$
6: while $y_{i-1}^{\text{text}} \neq \text{EndOfSequence do}$ ▷ S2T Policy
7: $p \leftarrow 1$
8: for StepwiseProbability in all attention head do
9: $p \leftarrow \min(p, \text{StepwiseProbability}(h_j, s_{i-1}))$
10: end for
11: if $p &lt; t_0$ then
12: Break
13: else
14: $y_i^{\text{text}}$, $s_i \leftarrow \text{TextDecoder}(s_{&lt;i}, h_{\leq j})$
15: $k \leftarrow k + 1$
16: $i \leftarrow i + 1$
17: end if
18: end while
19: if $k &gt; 0$ then ▷ Speech Generation
20: $h^{\text{unit}} \leftarrow T2UEncoder(s_{\leq i})$
21: $u^{\text{dup}} \leftarrow T2UDecoder(h^{\text{unit}}, s_{i-k:i})$
22: if $|u^{\text{dup}}| \geq L_{\text{unit}}$ then
23: $y^{\text{speech}} \leftarrow y^{\text{speech}} + \text{Vocoder}(u^{\text{dup}})$
24: $k \leftarrow 0$
25: end if
26: end if
27: end while
</div>

### 5.3 Results and Discussion

#### 5.3.1 Quality-latency trade-Off

In this section, we present the translation quality and latency of the SEAMLESSSTREAMING Model. Because SEAMLESSSTREAMING can process two modalities at the same time, we report results for both speech-to-text and speech-to-speech translations. We only report the model trained with a set of loss weight hyperparameters. The full results and metrics per evaluation direction can be found at https://github.com/facebookresearch/seamless\_communication.

By default, we set decision threshold $t_{EMMA}$ as 0.5 in Algorithm 1, which is also the default of EMMA model. We then adjusted latency at a granular level by changing $t_{EMMA}$. We followed the post processing in Section 3.5 when computing BLEU scores on translation. When evaluating the streaming models, we removed the starting and ending silence in the source audio to follow real life setting.

We first present the speech-to-text results on FLEURS, shown in Table 28. We report averaged all the quality and latency under on $t_{EMMA}$ setting. To make latency comparable across different languages, we evaluated average lagging (AL) and length-adaptive average lagging (LAAL) based on SentencePiece (Kudo and Richardson, 2018) tokens.

We also report the ASR performance of SEAMLESSSTREAMING in Table 29. Compared with S2TT task,

<table><tr><td rowspan="2">Model</td><td rowspan="2">Decision Threshold</td><td colspan="3">X-eng (n=101)</td><td colspan="3">eng-X (n=87)</td></tr><tr><td>↑BLEU</td><td>↓AL</td><td>↓LAAL</td><td>↑BLEU</td><td>↓AL</td><td>↓LAAL</td></tr><tr><td>SEAMLESSM4T v2</td><td></td><td>23.7</td><td></td><td></td><td>22.2</td><td></td><td></td></tr><tr><td rowspan="4">SEAMLESSSTREAMING</td><td>0.4</td><td>19.8</td><td>1.59</td><td>2.12</td><td>19.5</td><td>1.91</td><td>2.07</td></tr><tr><td>0.5</td><td>20.0</td><td>1.68</td><td>2.20</td><td>19.7</td><td>1.98</td><td>2.12</td></tr><tr><td>0.6</td><td>20.1</td><td>1.75</td><td>2.27</td><td>19.8</td><td>2.03</td><td>2.18</td></tr><tr><td>0.7</td><td>20.3</td><td>1.84</td><td>2.35</td><td>19.8</td><td>2.10</td><td>2.24</td></tr></table>

Table 28 - Average translation quality and latency for the text output of SEAMLESSSTREAMING under different latency decision threshold $t_{\mathrm{EMMA}}$.

SEAMLESSSTREAMING can perform the ASR task with much lower latency, with less than 10 WER degradation from SEAMLESSM4T v2.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Decision Threshold</td><td colspan="3">FLEURS-90 (n=90)</td></tr><tr><td>↓WER</td><td>↓AL</td><td>↓LAAL</td></tr><tr><td>SEAMLESSM4T v2</td><td></td><td>23.8</td><td></td><td></td></tr><tr><td rowspan="4">SEAMLESSSTREAMING</td><td>0.4</td><td>31.3</td><td>1.19</td><td>1.45</td></tr><tr><td>0.5</td><td>31.1</td><td>1.23</td><td>1.48</td></tr><tr><td>0.6</td><td>31.1</td><td>1.26</td><td>1.51</td></tr><tr><td>0.7</td><td>30.9</td><td>1.29</td><td>1.54</td></tr></table>

Table 29 - Average translation quality and latency for the ASR output of SEAMLESSSTREAMING under different latency decision threshold $t_{EMMA}$.

We then present the speech-to-speech results on FLEURS, shown in Table 30. The difference of the quality of speech output quality between SEAMLESSM4T v2 and SEAMLESSSTREAMING is bigger than text output in Table 28. This part off the drop came from the discontinuity in the generated speech.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Decision Threshold</td><td colspan="2">X-eng (n=101)</td><td colspan="2">eng-X (n=35)</td></tr><tr><td> $\uparrow$ ASR-BLEU</td><td> $\downarrow$ Ending Offset</td><td> $\uparrow$ ASR-BLEU</td><td> $\downarrow$ Ending Offset</td></tr><tr><td>SEAMLESSM4T v2</td><td></td><td>29.7</td><td></td><td>26.1</td><td></td></tr><tr><td rowspan="4">SEAMLESSSTREAMING</td><td>0.4</td><td>21.8</td><td>2.66</td><td>20.8</td><td>4.59</td></tr><tr><td>0.5</td><td>22.1</td><td>2.79</td><td>21.4</td><td>4.64</td></tr><tr><td>0.6</td><td>22.0</td><td>2.82</td><td>21.5</td><td>4.69</td></tr><tr><td>0.7</td><td>22.1</td><td>2.90</td><td>21.6</td><td>4.73</td></tr></table>

Table 30 - Average translation quality and latency for the speech output of SEAMLESSSTREAMING under different latency decision threshold $t_{\mathrm{EMMA}}$.

#### 5.3.2 Data resources

Similar to most data-driven models, the quality of the simultaneous policy and translation accuracy on certain language pair is related to the amount of the training data. We show the percentage of BLEU score drop of the model from the offline SEAMLESSM4T v2 large and latency under different setting, in Table 31 for text output and Table 32 for speech output.

We observe that in both speech and text output, high resource languages have smaller quality drop from offline SEAMLESSM4T v2. Furthermore, the latency on high resource languages are also smaller, especially under X-eng setting.

In zero-shot setting, we can see a significant drop in translation quality. We can also see very small average lagging under the zero-shot setting. A small average lagging and big quality drop indicate the model has over generation issue under such setting.

<table><tr><td rowspan="2">Resource Level</td><td colspan="3">X-eng(n=101)</td><td colspan="3">eng-X(n=87)</td></tr><tr><td>↓ BLEU loss (%)</td><td>↓ AL</td><td>↓ LAAL</td><td>↓ BLEU loss (%)</td><td>AL</td><td>↓ LAAL</td></tr><tr><td>High</td><td>10.1</td><td>1.75</td><td>2.08</td><td>10.5</td><td>1.94</td><td>2.06</td></tr><tr><td>Medium</td><td>14.8</td><td>2.09</td><td>2.40</td><td>13.1</td><td>1.97</td><td>2.11</td></tr><tr><td>Low</td><td>21.5</td><td>1.89</td><td>2.30</td><td>17.9</td><td>2.00</td><td>2.16</td></tr><tr><td>Zero-Shot</td><td>31.4</td><td>0.44</td><td>1.74</td><td>23.3</td><td>1.97</td><td>2.18</td></tr></table>

Table 31 - Average translation drop from SEAMLESSM4T v2 large and latency for languages in different resource setting for speech-to-text task, $t_{\mathrm{EMMA}} = 0.5$

<table><tr><td rowspan="2">Resource Level</td><td colspan="2">X-eng (n=101)</td><td colspan="2">eng-X (n=35)</td></tr><tr><td>↓ ASR BLEU loss (%)</td><td>↓ Ending Offset</td><td>↓ ASR BLEU loss (%)</td><td>↓ Ending Offset</td></tr><tr><td>High</td><td>16.0</td><td>2.25</td><td>19.7</td><td>3.68</td></tr><tr><td>Medium</td><td>19.6</td><td>2.45</td><td>13.1</td><td>4.03</td></tr><tr><td>Low</td><td>20.7</td><td>2.61</td><td>26.7</td><td>4.15</td></tr><tr><td>Zero-Shot</td><td>20.2</td><td>2.20</td><td>—</td><td>—</td></tr></table>

Table 32 - Average translation drop from SEAMLESSM4T v2 large and latency for languages in different resource setting for speech-to-speech task, $t_{EMMA} = 0.5$

Language family. The quality of streaming translation varies with language pairs due to linguistic divergence, cultural disparities, and speech speed. Intuitively, close language relationships and shared cultural contexts ease streaming translation, while vast linguistic gaps, dissimilar syntax, and unfamiliar cultural nuances pose challenges.

Because SEAMLESSSTREAMING is trained on English centered data, we also investigate the its performance when translate from or into different language families. We show the average quality and average lagging under different language subgroups then translated from or input English, in Figure 13 for text output and Figure 13 for speech output. We only show the results on high resource languages in the figure to avoid the sub-optimized simultaneous policy due to the lack of data.

In both text and speech output, into and from English directions, the model has better translation quality and lower average lagging in “Italic” (e.g. Spanish, French, Portuguese, Italian, and Romanian) and “Germanic” (e.g. German, Dutch) languages, which considers to be close to English. On the contrary, in distant language subgroups compared with English, such as “Sinitic” (e.g. Chinese Mandarin, Chinese Yue), “Japanesic” (e.g. Japanese) and “Indo-Aryan” (e.g. Hindi, Urdu, Bengali), are observed bigger drop of translation quality and increased average lagging.

![](images/c1e8cc6e46e03e35a1abc61ba6ce457d8819069577c72568a5e475ed9d62913b.webp)  
Figure 13 - Average quality and average lagging of text output (S2TT) over different language subgroups, translated from and into English; $t_{EMMA} = 0.5$

![](images/b0b2d0870c17f1baaf1ec96de47e3dec0c14d7b3473afb80f682e8ad0503969b.webp)  
Figure 14 - Average quality and average lagging of speech output (S2ST) over different language subgroups, translated from and into English; $t_{EMMA} = 0.5$

## 6 Seamless

In this section, we introduce SEAMLESS, which combines two derivatives of SEAMLESSM4T v2, namely SEAMLESSEXPRESSIVE —an offline translation model with comprehensive prosody preservation—and SEAMLESSSTREAMING —a multilingual streaming speech-to-speech translation model—to engender a unified system that provides real time and expressive S2ST. To the best of our knowledge, SEAMLESS marks the first, publicly available system of its kind, paving the way for a myriad of downstream possibilities that can help those experiencing language barriers better communicate in the wild.

Notably, SEAMLESS maintains the same semantic accuracy and latency shown in SEAMLESSSTREAMING. In addition, SEAMLESS captures a key expressivity transfer features from SEAMLESSEXPRESSIVE. More specifically, it focuses to preserve sentence-level expressivity, e.g., tone, emotional expression and the style of one's voice rather than phrase-level one, e.g., speech rate and pauses. Based on preliminary user testing, it does not appear that not offering the full suite of expressive preservation impacted the overall experience of our test subjects.

![](images/16bd259df9fcc039f512362e183b8edb84de544e0ad2a02a752d1205d6d05d8b.webp)  
Figure 15 - The architecture of SEAMLESS.

### 6.1 Architecture

Figure 15 provides an overview of the architecture for the SEAMLESS model. First, SEAMLESSSTREAMING generates streaming text and discrete units from source speech. SEAMLESSSTREAMING, empowered by EMMA and NAR T2U model, can be quickly adapted from the large-scale trained foundational SEAMLESSM4T v2, as described in Section 5. Then, the generated units are fed into the expressive speech generator, PRETSSEL to preserve the sentence-level prosody and the style of one's voice from the partial source speech. Finally, the synthesized Mel-filterbank features from the textless acoustic model will be fed to the HiFi-GAN vocoder to produce expressive translated speech in real-time.

The base version of PRETSSEL in SEAMLESSEXPRESSIVE supports six high-resource languages. In order to study the behavior of this unified architecture when language support is further scaled, we also trained a version of PRETSSEL with an extended set of 36 languages and tested it with SEAMLESS. Details on language coverage and training data statistics can be found in Appendix L.1.

We present two versions of SEAMLESS —SEAMLESS-6 and SEAMLESS-36. While SEAMLESS-6 shares SEAMLESS-EXPRESSIVE's coverage for high-resource languages, SEAMLESS-36 extends its language coverage to that of SEAMLESSSTREAMING by leveraging the language-extended PRETSSEL model.

### 6.2 Results and Discussion

We only conducted automatic evaluations on the SEAMLESS.

#### 6.2.1 PRETSSEL extension

We report the automatic measurement of PRETSSEL trained with different data. We document the offline performance of two different PRETSSEL models, namely PRETSSEL-6 $^{19}$ and PRETSSEL-36, in Table 33.

19 Note that this model is same PRETSSEL model used for SeamlessExpressive.

As evidenced by the results, English output remains of similar quality overall. The significantly expanded set of languages does, however, come at the cost of lowering performance for non-English target languages, as measured by ASR-BLEU and vocal style similarity. Overall, results demonstrate the feasibility of broad language support for PRETSSEL, although a larger model might be required for increased capacity.

<table><tr><td>Metrics</td><td colspan="2">X-eng (n=101)</td><td colspan="2">eng-X (n=5)</td><td colspan="2">eng-X (n=35)</td></tr><tr><td>PRETSSEL Language Coverage</td><td>6</td><td>36</td><td>6</td><td>36</td><td>6</td><td>36</td></tr><tr><td>ASR-BLEU</td><td>25.8</td><td>25.5</td><td>29.3</td><td>28.3</td><td>-</td><td>22.78</td></tr><tr><td>Vocal Style Similarity</td><td>0.30</td><td>0.30</td><td>0.24</td><td>0.19</td><td>-</td><td>0.18</td></tr><tr><td>AutoPCP</td><td>2.35</td><td>2.46</td><td>2.80</td><td>2.88</td><td>-</td><td>2.86</td></tr></table>

Table 33 - The automatic measurement on FLEURS of the PRETSSEL models trained on six and 36 languages. The middle column compares results for the eng-X direction limited to the five non-English languages supported by SEAMLESSEXPRESSIVE.

#### 6.2.2 Quality-latency

Similar to SEAMLESSSTREAMING, we report translation quality and latency under different decision thresholds $t_{EMMA}$ $^{20}$ in Table 34 and Table 35. We can see that the model has a small degradation from SEAMLESSSTREAMING on ASR-BLEU in both X-eng and eng-X directions. SEAMLESS has a lower ending offset, which means the PRETSSEL model can generate speech with a shorter duration. SEAMLESS-6 has better performance for SEAMLESSEXPRESSIVE's six target language directions than SEAMLESS-36, while SEAMLESS-36 has the same coverage as SEAMLESSSTREAMING. The full results and metrics per evaluation direction can be found here: https://github.com/facebookresearch/seamless\_communication.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Decision Threshold</td><td colspan="2">X-eng (n=101)</td></tr><tr><td>ASR-BLEU</td><td>Ending Offset</td></tr><tr><td rowspan="4">SEAMLESSSTREAMING</td><td>0.4</td><td>21.8</td><td>2.66</td></tr><tr><td>0.5</td><td>22.1</td><td>2.79</td></tr><tr><td>0.6</td><td>22.0</td><td>2.81</td></tr><tr><td>0.7</td><td>22.0</td><td>2.91</td></tr><tr><td rowspan="4">SEAMLESS-6</td><td>0.4</td><td>20.3</td><td>1.95</td></tr><tr><td>0.5</td><td>20.4</td><td>2.02</td></tr><tr><td>0.6</td><td>20.5</td><td>2.09</td></tr><tr><td>0.7</td><td>20.7</td><td>2.15</td></tr><tr><td rowspan="4">SEAMLESS-36</td><td>0.4</td><td>17.8</td><td>2.00</td></tr><tr><td>0.5</td><td>18.1</td><td>2.09</td></tr><tr><td>0.6</td><td>18.3</td><td>2.17</td></tr><tr><td>0.7</td><td>18.6</td><td>2.26</td></tr></table>

Table 34 - Average translation quality and latency of SEAMLESS under different latency decision threshold $t_{EMMA}$ on FLEURS, to English directions.

#### 6.2.3 Expressivity preservation

We present the expressivity preservation at different latency in Table 36 and Table 37. Comparing with Table 33, there is a degradation in both vocal style similarity and AutoPCP due to the partial context used in PRETSSEL.

$^{20}$ For details, see Section 5.3.1

<table><tr><td rowspan="2">Model</td><td rowspan="2">Decision Threshold</td><td colspan="2">eng-X (n=5)</td><td colspan="2">eng-X (n=35)</td></tr><tr><td>ASR-BLEU</td><td>Ending Offset</td><td>ASR-BLEU</td><td>Ending Offset</td></tr><tr><td rowspan="4">SEAMLESSSTREAMING</td><td>0.4</td><td>27.7</td><td>4.11</td><td>20.8</td><td>4.59</td></tr><tr><td>0.5</td><td>27.8</td><td>4.15</td><td>21.4</td><td>4.64</td></tr><tr><td>0.6</td><td>27.9</td><td>4.20</td><td>21.5</td><td>4.69</td></tr><tr><td>0.7</td><td>28.0</td><td>4.25</td><td>21.6</td><td>4.73</td></tr><tr><td rowspan="4">SEAMLESS-6</td><td>0.4</td><td>25.6</td><td>2.77</td><td>—</td><td>—</td></tr><tr><td>0.5</td><td>25.6</td><td>2.83</td><td>—</td><td>—</td></tr><tr><td>0.6</td><td>25.7</td><td>2.88</td><td>—</td><td>—</td></tr><tr><td>0.7</td><td>25.8</td><td>2.95</td><td>—</td><td>—</td></tr><tr><td rowspan="4">SEAMLESS-36</td><td>0.4</td><td>23.4</td><td>2.81</td><td>16.1</td><td>3.38</td></tr><tr><td>0.5</td><td>23.4</td><td>2.87</td><td>16.2</td><td>3.43</td></tr><tr><td>0.6</td><td>23.6</td><td>2.93</td><td>16.1</td><td>3.49</td></tr><tr><td>0.7</td><td>23.7</td><td>2.99</td><td>16.3</td><td>3.55</td></tr></table>

Table 35 - Average translation quality and latency of SEAMLESS under different latency decision threshold $t_{\text{EMMA}}$ on FLEURS. The column with $(n = 5)$ compares the results for the eng-X direction limited to the 5 non-English languages supported by SEAMLESSEXPRESSIVE.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Decision Threshold</td><td colspan="3">X-eng (n=101)</td></tr><tr><td>Vocal Style Similarity</td><td>AutoPCP</td><td>Ending Offset</td></tr><tr><td rowspan="4">SEAMLESS-6</td><td>0.4</td><td>0.21</td><td>1.89</td><td>1.95</td></tr><tr><td>0.5</td><td>0.21</td><td>1.89</td><td>2.02</td></tr><tr><td>0.6</td><td>0.21</td><td>1.89</td><td>2.09</td></tr><tr><td>0.7</td><td>0.21</td><td>1.90</td><td>2.15</td></tr><tr><td rowspan="4">SEAMLESS-36</td><td>0.4</td><td>0.22</td><td>1.76</td><td>2.01</td></tr><tr><td>0.5</td><td>0.23</td><td>1.76</td><td>2.10</td></tr><tr><td>0.6</td><td>0.23</td><td>1.77</td><td>2.17</td></tr><tr><td>0.7</td><td>0.23</td><td>1.78</td><td>2.26</td></tr></table>

Table 36 - Average expressivity preservation and latency measurements of SEAMLESS under different latency decision threshold $t_{EMMA}$ on FLEURS, to English Directions.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Decision Threshold</td><td colspan="3">eng-X (n=5)</td><td colspan="3">eng-X (n=35)</td></tr><tr><td>Vocal Style Similarity</td><td>AutoPCP</td><td>Ending Offset</td><td>Vocal Style Similarity</td><td>AutoPCP</td><td>Ending Offset</td></tr><tr><td rowspan="4">SEAMLESS-6</td><td>0.4</td><td>0.18</td><td>2.48</td><td>2.77</td><td>—</td><td>—</td><td>—</td></tr><tr><td>0.5</td><td>0.18</td><td>2.49</td><td>2.83</td><td>—</td><td>—</td><td>—</td></tr><tr><td>0.6</td><td>0.18</td><td>2.49</td><td>2.88</td><td>—</td><td>—</td><td>—</td></tr><tr><td>0.7</td><td>0.18</td><td>2.49</td><td>2.95</td><td>—</td><td>—</td><td>—</td></tr><tr><td rowspan="4">SEAMLESS-36</td><td>0.4</td><td>0.19</td><td>2.38</td><td>2.81</td><td>0.19</td><td>2.36</td><td>3.38</td></tr><tr><td>0.5</td><td>0.19</td><td>2.39</td><td>2.87</td><td>0.19</td><td>2.36</td><td>3.43</td></tr><tr><td>0.6</td><td>0.19</td><td>2.39</td><td>2.93</td><td>0.19</td><td>2.37</td><td>3.49</td></tr><tr><td>0.7</td><td>0.19</td><td>2.39</td><td>2.99</td><td>0.19</td><td>2.37</td><td>3.55</td></tr></table>

Table 37 - Average expressivity preservation and latency measurements of SEAMLESS under different latency decision threshold $t_{\text{EMMA}}$ on FLEURS. The column with $(n = 5)$ compares the results for the eng-X direction limited to the 5 non-English languages supported by SEAMLESSEXPRESSIVE.

## 7 Automatic and Human Evaluation

To properly evaluate our models we relied on a combination of existing and novel metrics which are compiled in the newly proposed concept of metric card Section 9.2. In this section, we specifically detailed the novel contributions in automatic expressivity metrics, followed by presenting results of our models in terms of robustness and several human evaluation protocols.

### 7.1 Automatic Expressivity Metrics

To ensure the quality of SEAMLESSEXPRESSIVE, we relied on measures that evaluate the prosodic consistency of source and target speech.

Early work on comparing prosody across languages (Cummins et al., 1999) used an LSTM-based (Hochreiter and Schmidhuber (1997)) model with features based on $F_{0}$ contour and amplitude envelope. In Ward et al. (2023); Avila and Ward (2023), the authors created an English-Spanish corpus (DRAL) and provided an analysis of the prosodic relation between a pair of audios by calculating the Spearman correlation of 100 features (e.g., intensity, speaking rate, pitch) and provided a simple metric corresponding to the Euclidean distance between the two prosodic representations.

We contribute two types of automatic measures of prosodic preservation in speech translation: 1) AutoPCP to evaluate prosody at the sentence level and 2) a rhythm evaluation toolkit.

AutoPCP. Our main measure of prosodic preservation, PCP (Huang et al. (2023); see also Section 7.3.1), corresponds to human judgments (using a 4-point Likert scale) of how similarly two spoken utterances sound in prosody. AutoPCP is a neural model trained to predict PCP scores of “sentence-level prosody similarity”. This model has an architecture similar to BLASER (Chen et al., 2023b): embedding vectors of two audios (in our case, obtained by pooling embeddings from the 9th layer of an XLS-R model (Conneau et al., 2020)) are passed into a small fully-connected neural network that predicts the target score.

We trained AUTOPCP with two tasks: supervised regression and an unsupervised contrastive task. For regression, we annotated with simplified PCP in which annotators are asked about a single expressive dimension “Overall Manner,” analogous to the dimension “Overall Expressive Intent” described in Section 7.3.1. In total, we collected nearly 800 sentence pairs for each translation direction (from French, Italian, German, Mandarin, and Spanish to English). To ensure that the dataset contains audio pairs with diverse prosodic similarity degrees, we compiled it from several sources:

\- Audio pairs from multilingual videos (Section 4.1.4), with naturally diverse quality;

\- M4T training data (Section 3.1), with either original or re-synthesized target speech;

\- Audio pairs synthesized using cTTS, with both matching and mismatching speech rate and pauses (following Section 4.1.6);

\- mExpresso audio pairs (Section 4.1.1) with matching and mismatching styles.

As a source of contrastive data, we used the parallel corpus from multilingual videos (Section 4.1.4); the model is trained to predict higher scores for positive examples (the original audio pairs) than for hard negative examples (re-combined audio pairs with similar semantic embeddings of their transcriptions). We return to the discussion of human- and automatic-metric correlation under our human evaluation test sets in Section 7.3.5.

We evaluated the resulting model with three metrics on a test set annotated with PCP: item-level and system-level Spearman correlations and RMSE. As Table 38 shows, the model performs robustly across languages, and its results are comparable to human-level, computed as judgments of a single randomly chosen annotator compared to the median score of the other annotators. We also validate the model by comparing it to a simple baseline: cosine similarity of the same XLS-R speech embeddings, rescaled to minimize RMSE on the test set. The AutoPCP model demonstrates much better item- and system-level correlation with the target than the baseline.

The model card for AutoPCP is given in Appendix G.

<table><tr><td rowspan="2">System</td><td colspan="6">AutoPCP</td><td>baseline</td><td>human</td></tr><tr><td>deu</td><td>spa</td><td>fra</td><td>ita</td><td>cmn</td><td>avg</td><td>avg</td><td>avg</td></tr><tr><td>Item-level correlation ↑</td><td>0.58</td><td>0.50</td><td>0.44</td><td>0.50</td><td>0.44</td><td>0.49</td><td>0.31</td><td>0.46</td></tr><tr><td>System-level correlation ↑</td><td>0.60</td><td>0.58</td><td>0.60</td><td>0.77</td><td>0.72</td><td>0.65</td><td>0.28</td><td>0.84</td></tr><tr><td>RMSE ↓</td><td>0.68</td><td>0.61</td><td>0.88</td><td>0.85</td><td>0.90</td><td>0.79</td><td>0.81</td><td>0.97</td></tr></table>

Table 38 - Evaluation of the AutoPCP model. To estimate human-level performance, for each sample, we randomly selected the label from one randomly chosen annotator and compared it to the median label from the other annotators. The same target is used to estimate model performance. By “system” here, we denote a combination of the data source and the method to obtain the target audio.

Rhythm evaluation toolkit. To complement AUTOPCP, a blackbox predictor of overall prosodic similarity, we designed tools for quantifying and comparing several individual aspects of prosody in a more interpretable way. More specifically, we focused on evaluating rhythm as realized in speech rate and pauses.

\- Speech rate: the number of syllables per second $^{21}$.

21 Despite syllable-level speech rate showing lower correlation with human judgments on Spanish-English data than with other units of content, we chose this unit based on linguistic considerations—as the most generalizable across diverse languages.

We obtained the syllables by running the “syllables” python package on the transcription (except for Mandarin, where we counted each character as a syllable) and dividing their number by the net duration of the audio in seconds, computed using Silero VAD (Silero, 2021).

\- Pauses: we detected pauses and their durations with Silero VAD and located them between the words of the transcription using the UNITY2 aligner (Section 3.3.2). To evaluate whether a pause is located correctly in the translation, we aligned the source and translation words with AwesomeAlign (Dou and Neubig, 2021), and used the proportion of word alignment edges that do not cross the edge connecting two matched pauses as the metric of pause location. For each source-translation pair, we computed the joint score as the average product of the location score of each pause and its shorter-to-longer duration ratio in the pair. To aggregate these scores over multiple sentence pairs, we computed their average weighted by total pause duration in each pair.

We evaluated these evaluation metrics by computing their correlation with PCP labels on the Expresso-based subset of the English-Spanish data annotated in Huang et al. (2023), reported in Table 39. As expected, computed speech rate similarity and pause similarity moderately correlate with overall judgments of prosody preservation.

These tools are used for annotating training data in Section 4.5.2 to apply prosodic filtering and selecting the most relevant samples from the expressive data that has been aligned or generated. They are also used in Section 4.4 to evaluate the model's capability to produce prosody-preserving spoken translations.

<table><tr><td>PCP aspect</td><td>Rhythm</td><td>Overall manner</td></tr><tr><td>pause duration ratio</td><td>0.1802</td><td>0.1280</td></tr><tr><td>pause location score</td><td>0.1835</td><td>0.1322</td></tr><tr><td>pause joint score</td><td>0.1820</td><td>0.1294</td></tr><tr><td>speech rate ratio, word</td><td>0.3045</td><td>0.2273</td></tr><tr><td>speech rate ratio, syllable</td><td>0.2513</td><td>0.1946</td></tr><tr><td>speech rate ratio, character</td><td>0.4011</td><td>0.2844</td></tr><tr><td>speech rate ratio, phoneme</td><td>0.4107</td><td>0.2994</td></tr></table>

Table 39 - Spearman correlations of the rhythm metrics with human PCP labels.

![](images/7c389bb7e1e19b15b3f5e4ea8a7bddb76efad215a2ac9683d3bf2826aafff88d.webp)

![](images/e5c0dcecf90cbf4e6938683d57e80a69917523470cce189b5d1d72aebb91857b.webp)  
SNR (dB)

![](images/2b4813f1cc8b7ba5662c2f59ab0669bc436689d96c560a4413d93e16d444e2d7.webp)  
SNR (dB)

![](images/12f497bd885597fd56035d4ad19b5fd67fade0042bb6681f3a7918d257f50b77.webp)  
WHISPER-LARGE-v2 SEAMLESSM4T-LARGE SEAMLESSM4T-LARGE v2  
Figure 16 - Evaluation results of model robustness against background noise. We report average test BLEU and test WER over four languages (three language families) for X-eng S2TT and ASR on FLEURS with low-to-high input noise level (high-to-low SNR). Simulated noises are sampled from MUSAN (Snyder et al., 2015) on the “noise” and “music” categories.

### 7.2 Robustness Automatic Evaluation

We evaluated model robustness against background noise and vocal style variations as examples of non-linguistic perturbations in real-world speech inputs. We used benchmarks from Seamless Communication et al. (2023) and compared our models to WHISPER-LARGE-v2.

Robustness against background noise. Figure 16 shows the average test BLEU and test WER over the four languages for X-eng S2TT and ASR on FLEURS with low-to-high input noise level (high-to-low SNR). Both BLEU-SNR curves for our new model, SEAMLESSM4T-LARGE v2 are consistently above those for WHISPER-LARGE-v2 and SEAMLESSM4T-LARGE. Similarly, SEAMLESSM4T-LARGE v2's WER-SNR curves are consistently below the ones for WHISPER-LARGE-v2 and SEAMLESSM4T-LARGE. These indicate the superior robustness of SEAMLESSM4T-LARGE v2 in noisy speaking environments. SEAMLESSM4T-LARGE v2 outperforms WHISPER-LARGE-v2 by an average of $53.2\%$ and $50.5\%$ over various noise types and levels for X-eng S2TT and ASR, respectively. It also outperforms our earlier model, SEAMLESSM4T-LARGE by an average of $14.9\%$ and $14.5\%$ for X-eng S2TT and ASR, respectively.

Robustness against vocal style variations. Table 40 shows the $\mathrm{chrF}_{MS}$ and $\mathrm{CoefVar}_{MS}$ scores of SEAMLESSM4T-LARGE v2, SEAMLESSM4T-LARGE and WHISPER-LARGE-v2 on FLEURS X-eng S2TT and ASR test sets. We see that SEAMLESSM4T-LARGE v2 outperforms WHISPER-LARGE-v2 on $\mathrm{CoefVar}_{MS}$ by an average of $66.4\%$ over X-eng S2TT and ASR tasks. Moreover, SEAMLESSM4T-LARGE v2 outperforms WHISPER-LARGE-v2 on $\mathrm{chrF}_{MS}$ by an average of $31.5\%$. Note that SEAMLESSM4T v2 also outperforms SEAMLESSM4T-LARGE on both tasks and metrics. These suggest the superior robustness of SEAMLESSM4T-LARGE v2 when it comes to vocal style variations.

<table><tr><td rowspan="2">Model</td><td colspan="2">Fleurs X-eng S2TT</td><td colspan="2">Fleurs ASR</td></tr><tr><td> $chrF_{MS}\uparrow$ </td><td> $CoefVar_{MS}\downarrow$ </td><td> $chrF_{MS}\uparrow$ </td><td> $CoefVar_{MS}\downarrow$ </td></tr><tr><td>WHISPER-LARGE-v2</td><td>40.8</td><td>13.7</td><td>58.7</td><td>17.0</td></tr><tr><td>SEAMLESSM4T-LARGE</td><td>45.3</td><td>9.1</td><td>72.5</td><td>6.4</td></tr><tr><td>SEAMLESSM4T-LARGE v2</td><td>51.6</td><td>6.3</td><td>79.2</td><td>4.0</td></tr></table>

Table 40 - Evaluation results of model robustness against vocal style variations. We report test average by-group mean chrF (chrF $_{MS}$ ) and test average by-group coefficient of variation on chrF (CoefVar $_{MS}$ ) for X-eng S2TT and ASR on FLEURS (77 and 78 source languages respectively which have at least 40 content groups).

Key findings Tested for robustness, our system performs better against background noises and vocal style variations in speech-to-text tasks (average improvements of 42% and 66%, respectively) compared to WHISPER-LARGE-v2.

### 7.3 Human Evaluation

We present a subset of human evaluation results, focusing on expressivity models for most languages and directions (see Table 41 for a summary of available evaluations presented in this section). In a later update, we will present the complete set of human evaluations, including the full set of languages, directions, and models.

First, we provide an overview of each protocol used in human evaluations, a description of human evaluation benchmark test-set data, followed by analysis and results.

#### 7.3.1 Human evaluation protocols

<table><tr><td>Protocol</td><td>Direction</td><td>Systems</td><td>Languages</td></tr><tr><td>PCP</td><td>X-eng</td><td>5</td><td>5</td></tr><tr><td>PCP</td><td>eng-X</td><td>-</td><td>-</td></tr><tr><td>MOS</td><td>X-eng</td><td>5</td><td>3</td></tr><tr><td>MOS</td><td>eng-X</td><td>5</td><td>5</td></tr></table>

Table 41 - Summary of evaluations: languages, models, and protocols used in the current expressivity human evaluations. Note that at the time of writing, human evaluation for PCP had not been completed in the eng-X direction.

MOS. As in Seamless Communication et al. (2023), we adopted the Mean Opinion Score (MOS) protocol (a 5-point Likert scale) ITU-T Recommendation P.808 (2018) to evaluate the speech quality of all models presented in this paper, except for a subset of data in the X-eng direction. $^{22}$

22 In particular, for expressivity, we only evaluated MOS on a subsample of n=100 items from each dataset in the X-eng direction

The MOS protocol utilized here measures three aspects:

1. Naturalness: “how natural is the speech?”

2. Sound quality: "how good is the sound quality?"

3. Speech clarity: "how clear is the speech?"

A more detailed protocol explanation can be found in Seamless Communication et al. (2023). In this work, each item is evaluated by three annotators. No calibration set is evaluated, and we did not source additional annotators upon disagreement, as we did for Cross-Lingual Semantic Textual Similarity (XSTS; (Licht et al., 2022), (Seamless Communication et al., 2023)).

PCP. To measure the extent to which expressive characteristics are matched between source- and target-audio, we used a modified version of the Prosodic Consistency Protocol (PCP), previously presented in Huang et al. (2023). In this task, bilingual annotators are asked to listen to both source and target audio and rate similarity along three “expressive” dimensions—rhythm, emotion, and overall expressive intent (abbreviated OEI throughout) and one semantic dimension, using a 4-pt Likert scale ranging from 1—Completely different to 4—Completely similar. Annotators were asked to complete this task while ignoring differences in the speakers’ voices. This represents a reduced set of prosodic dimensions (minus emphasis and intonation) compared to the original protocol presented in Huang et al. (2023). The simplification in expressive aspects, along with refinements in annotator instructions and the inclusion of more diverse language examples, reflects a more cross-linguistic compatible protocol amenable to “distant” language pairs, including English-Mandarin, as evaluated in this work. The entire protocol can be viewed (with format adapted) in Appendix M.2.

PCP annotation process. During annotation, five bilingual annotators $^{23}$ examined each source-target audio pair and evaluated the pair's similarity in semantics, emotion, rhythm, and OEI using the PCP protocol.

23 Annotators must pass language proficiency tests to be included in the study.

Before annotating, all annotators went through a set of pre-study calibration (practice) examples with score justifications. To expedite evaluation, more than five annotators were used per language pair (up to $n = 40$ ); each evaluated sentence pair was shown to five annotators, assigned randomly. The median score over annotators of the same audio pair was then taken for each evaluation sentence pair; the median is used for robustness. For overall direction scores, we report the mean of this median score across all evaluated items in the dataset generated by a particular system in a language direction.

#### 7.3.2 Human evaluation test sets

Expressivity benchmark test-sets. Human evaluations for the Expressivity comparison set (Models 2-5 as described in Table 19) were conducted on a subset of test partitions (Table 20) selected from mExpresso, mDRAL, and FLEURS test partitions (see Table 43). Filtering logic for the benchmark test-set required that all samples be 1 second or longer in duration and contain at least three tokens (or characters when appropriate).

Each domain in the benchmark test set contributes different characteristics of interest. Given these differences, human evaluation protocols were selectively assigned to domains in the benchmark set for which the underlying data contained variations of interest. For example, mExpresso read-speech recordings are acted in distinctive styles, which make use of the PCP protocol appropriate. We evaluated MOS-quality measures across all domains; however, we subsampled in the X-eng direction by domain as we did not expect significant variation between languages translated into English. Table 42 summarizes the mapping between protocols and benchmark test sets.

mExpresso human evaluation test set. mExpresso data is described in Section 4.1.1 (along with the collection procedure in Appendix N), however we provide additional details here. Data in this test set is unique among the Expressive evaluation sets as all utterances are pivoted through the original English read-speech collection of (Nguyen et al., 2023). That is, semantic content and read styles are matched across all languages for X-eng and eng-X directions. To this end, we sampled the mExpresso human evaluation test-set such that samples (in their content and styles) are matched across the languages. The final mExpresso style-set includes “confused”, “default”, “enunciated”, “happy”, “sad”, “whisper”.

mDRAL human evaluation test set. mDRAL data is described in Section 4.1.2 (along with the collection procedure in Appendix N), however we provide additional details here. mdRAL data is the only benchmark set in which reference source- and target-speakers are matched. Due to the nature of the collection process (spontaneous conversations occur in one language, then re-enacted by the original bi-lingual speakers in the second language), we sampled our benchmark test set to ensure near-uniform coverage across speakers.

Fleurs human evaluation test set. Test data was sampled from the test-partition of FLEURS data (Conneau et al., 2020) for each language pair. Seamless Communication et al. (2023) gives a more complete overview of the FLEURS test-set and standard sampling recipes for conducting translation quality evaluation such as XSTS (Licht et al., 2022). For the current Expressivity human evaluation, in which we were only interested in evaluating MOS-measures on FLEURs, we sampled uniformly from the test set.

<table><tr><td></td><td>PCP</td><td>MOS</td></tr><tr><td>mExpresso</td><td>√</td><td>√</td></tr><tr><td>mDRAL</td><td>√</td><td>√</td></tr><tr><td>FLEURS</td><td>✗</td><td>√</td></tr></table>

Table 42 - Protocol use by Human Evaluation benchmark test-set domain.

<table><tr><td></td><td>mExpresso</td><td>mDRAL</td><td>Fleurs</td></tr><tr><td>Sample #</td><td>4818</td><td>2020</td><td>1500</td></tr><tr><td>Hours</td><td>6.24</td><td>2.07</td><td>4.47</td></tr><tr><td>Total # Speakers</td><td>9</td><td>55</td><td>-</td></tr><tr><td>Total # Male Speakers</td><td>4</td><td>19</td><td>-</td></tr></table>

Table 43 - Descriptive statistics of the human evaluation benchmark test-set aggregating over all language directions. Note that we do not have speaker information for FLEURS so these rows are left empty.

#### 7.3.3 Analysis and results

We present an analysis of available human evaluation data focusing on the language pair by protocol combinations with adequate samples. Please note the use of model identifiers, which refer to model naming conventions described in Table 19. Throughout, we report bootstrap re-sampled mean and standard error estimates, re-sampling $n_b = 500$ times at the item level. At the time of writing, we had sufficient sample to report results on a subset of PCP X-eng directions (excluding cmn and fra) and no results in the eng-X direction. We report results for all MOS directions. Subsequent updates will include data and analysis for the remaining language directions and protocols. Note that unless stated otherwise, in both tables and written text we standardly report estimated mean values with standard errors included in parentheses.

A note on baseline model (SeamlessM4T v2) used in Expressivity Human Evaluation. For transparency, we note that there is a minor difference in the baseline systems (Model 2, SEAMLESSM4T v2) used to report Human Evaluation results and used to report automatic evaluation results (Section 4.4). The discrepancy is based on how the two models' unit-level duration information is produced during inference. In particular, the model used in the automatic results section uses a frame-level sequence of acoustic units, which are then used by a unit vocoder to produce the waveform. In contrast, the human evaluation baseline model relied on a unit vocoder to generate frame-level duration using the reduced sequence of acoustic tokens. That mismatch has shown only a slight change in the automatic scores as described in Appendix J. Given the minimal changes to automatic scores, we do not believe this discrepancy impacts conclusions related to the comparison of the baseline and Expressivity models.

## Key findings

\- PRETSSEL. Comparisons between Model 2 (SEAMLESSM4T v2) and Model 3 (SEAMLESSM4T v2 +PRETSSEL) serve as an ablation of the PRETSSEL module. We see consistent improvement with the inclusion of PRETSSEL with higher scores for Model 3 across all PCP expressive dimensions, but with declines in some MOS subscores.

On expressivity dimensions, aggregating across language and datasets, we see nominal improvements for “rhythm” ( $\delta=0.30$; 3.03 (0.14) vs 2.73 (0.14)), “emotion” ( $\delta=0.60$; 3.18 (0.13) vs 2.58 (0.14)), and “OEI” ( $\delta=0.39$; 3.03 (0.11) vs 2.64 (0.11)) across all X-eng directions (see rows 4 and 5 of Table 44 for within-domain results). While variation between languages exists, PRETSSEL has higher PCP subscores compared to SEAMLESSM4T v2 for all languages (see Table 78).

On MOS dimensions, aggregating over languages by system we observe that the addition of the PRETSSEL module results in lower MOS subscores for “clarity of speech” ( $\delta=-0.49$; 4.09 (0.08) vs 4.58 (0.06)) and “sound quality” ( $\delta=-0.79$; 3.64 (0.08) vs 4.42 (0.07)), but remains at parity for “naturalness” ( $\delta=0.03$; 4.01 (0.09) vs 3.97 (0.09)) compared to the SEAMLESSM4T v2 model without the PRETSSEL module (see Table 45 for within-domain results).

\- SEAMLESSM4T v2 +PRETSSEL vs SEAMLESSEXPRESSIVE. Comparisons between Model 3 (SEAMLESSM4T v2 +PRETSSEL) and Model 5 (SEAMLESSEXPRESSIVE) serve as an ablation of the PROSODY UNITY2 component, which controls the speech rate and pauses. We see consistent improvement across all PCP expressive dimensions, but with some declines in MOS “naturalness” subscores.

On expressivity dimensions, aggregating across language and datasets, we see improvements for “rhythm” ( $\delta=0.58$; 3.60 (0.07) vs 3.03 (0.14)), “emotion” ( $\delta=0.41$; 3.60 (0.08) vs 3.18 (0.13)), and “OEI” ( $\delta=0.44$; 3.47 (0.09) vs 3.03 (0.11)). Note that in the case of mExpresso data, in which different speakers enact source- and target-pairs, Model 5 (and Model 4 for that matter) exceeds Human Reference on PCP expressive dimensions. While Model 5 PCP scores are also high for mDRAL, they do not reach the level of Human Reference (see Table 44).

On MOS dimensions, aggregating across language and datasets, we see that Model 5 has lower “naturalness” ratings, ( $\delta=-0.38$; 3.62 (0.11) vs 4.01 (0.09)), but is at parity for “sound quality” and “clarity of speech” ( $\delta=-0.03$; 3.60 (0.08) vs 3.64 (0.08)) subscores. Of the current comparison set, Model 5 performs worst overall on “naturalness” and “sound quality” ratings.

\- SEAMLESSEXPRESSIVE vs. PROSODY UNITY2 +UNIT VOICEBOX. Comparisons between Model 5 (SEAMLESSEXPRESSIVE) and Model 4 (PROSODY UNITY2 +UNIT VOICEBOX) serve as an ablation of the speech generation module. Results indicate that the use of UNIT VOICEBOX can further improve on MOS subscores, including “clarity of speech” ( $\delta=0.26; 4.41 (0.06)$ vs 4.14 (0.07)) and “sound quality” ( $\delta=0.55; 4.15 (0.07)$ vs 3.60 (0.08)), while it does not improve on the aspects of expressivity preservation.

<table><tr><td rowspan="2">ID</td><td colspan="3">mDRAL</td><td colspan="3">mExpresso</td></tr><tr><td>OEI</td><td>Emotion</td><td>Rhythm</td><td>OEI</td><td>Emotion</td><td>Rhythm</td></tr><tr><td>X-eng</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Reference</td><td>3.71 (0.08)</td><td>3.82 (0.09)</td><td>3.82 (0.08)</td><td>3.33 (0.07)</td><td>3.38 (0.07)</td><td>3.54 (0.07)</td></tr><tr><td>5</td><td>3.48 (0.11)</td><td>3.48 (0.09)</td><td>3.65 (0.08)</td><td>3.46 (0.06)</td><td>3.56 (0.06)</td><td>3.56 (0.06)</td></tr><tr><td>4</td><td>3.42 (0.12)</td><td>3.42 (0.10)</td><td>3.59 (0.11)</td><td>3.35 (0.06)</td><td>3.56 (0.07)</td><td>3.55 (0.07)</td></tr><tr><td>3</td><td>3.18 (0.14)</td><td>3.27 (0.16)</td><td>3.20 (0.17)</td><td>2.89 (0.07)</td><td>3.09 (0.09)</td><td>2.85 (0.11)</td></tr><tr><td>2</td><td>2.79 (0.16)</td><td>2.79 (0.19)</td><td>2.90 (0.19)</td><td>2.50 (0.07)</td><td>2.44 (0.09)</td><td>2.56 (0.10)</td></tr></table>

Table 44 - Human Evaluation results for PCP expressive dimensions (scale is 1-4). Cells contain mean values (std. errors) aggregated over language-pair results. Note that at the time of writing, human annotation for PCP eng-X direction was not yet available for analysis. See Table 78 for aggregate scores on the language direction and dataset level.

#### 7.3.4 Understanding MOS-quality measures for expressive models

Results as discussed in Section 7.3.3 indicate a somewhat curious finding—the inclusion of expressivity-preserving modules such as PRETSSEL and PROSODY UNITY2 (in particular Models 3 and 5) lead to substantial improvements on expressivity-preservation measures such as “Rhythm”, “Emotion” and “OEI.” However, these improvements appear to come at a cost of lower “Sound Quality” and “Clarity of Speech”, as measured by the MOS protocol (Table 44). We explore the hypothesis that sensitivity to acoustic features (of speaker vocal style and recordings), which allows the models to preserve high-level expressive characteristics, may also make the models sensitive to unwanted artifacts located in source audio. To do so, we examine four acoustic measures of speech that are often used in studies of speech pathology and audio quality, namely the signal-to-noise ratio (SNR), harmonics-to-noise ratio (HNR), shimmer, and jitter.

<table><tr><td rowspan="2">ID</td><td colspan="3">Fleurs</td><td colspan="3">mDRAL</td><td colspan="3">mExpresso</td></tr><tr><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>X-eng</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Reference</td><td>4.68</td><td>4.79</td><td>3.65</td><td>4.48</td><td>4.67</td><td>4.58</td><td>4.95</td><td>4.52</td><td>4.97</td></tr><tr><td>5</td><td>4.69</td><td>3.85</td><td>4.03</td><td>4.63</td><td>3.70</td><td>4.21</td><td>4.71</td><td>3.87</td><td>4.23</td></tr><tr><td>4</td><td>4.79</td><td>3.82</td><td>4.63</td><td>4.82</td><td>3.75</td><td>4.58</td><td>4.84</td><td>4.02</td><td>4.61</td></tr><tr><td>3</td><td>4.63</td><td>4.27</td><td>3.99</td><td>4.59</td><td>4.19</td><td>4.09</td><td>4.59</td><td>4.16</td><td>4.25</td></tr><tr><td>2</td><td>4.76</td><td>4.32</td><td>4.24</td><td>4.85</td><td>4.32</td><td>4.52</td><td>4.77</td><td>4.27</td><td>4.47</td></tr><tr><td>eng-X</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Reference</td><td>4.36</td><td>4.52</td><td>4.00</td><td>4.35</td><td>4.61</td><td>4.23</td><td>4.40</td><td>4.27</td><td>4.24</td></tr><tr><td>5</td><td>2.98</td><td>3.48</td><td>2.34</td><td>4.14</td><td>3.68</td><td>3.55</td><td>4.03</td><td>3.28</td><td>3.58</td></tr><tr><td>4</td><td>3.56</td><td>3.67</td><td>2.97</td><td>4.37</td><td>3.82</td><td>4.06</td><td>4.29</td><td>3.37</td><td>4.32</td></tr><tr><td>3</td><td>2.94</td><td>3.65</td><td>2.36</td><td>4.06</td><td>4.00</td><td>3.64</td><td>4.02</td><td>3.88</td><td>3.77</td></tr><tr><td>2</td><td>4.34</td><td>3.71</td><td>4.39</td><td>4.46</td><td>3.70</td><td>4.43</td><td>4.42</td><td>3.73</td><td>4.49</td></tr></table>

Table 45 - Human Evaluation results for MOS dimensions—mean estimates (scale is 1-5). Cells contain mean values aggregated over language-pair results. Please see Table 46 for the corresponding std. error estimates, Table 79 for aggregate scores at the language direction by dataset level and Table 80 for associated standard errors of aggregated scores at the language direction by dataset level.

<table><tr><td rowspan="2">ID</td><td colspan="3">Fleurs</td><td colspan="3">mDRAL</td><td colspan="3">mExpresso</td></tr><tr><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>X-eng</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Reference</td><td>0.10</td><td>0.07</td><td>0.14</td><td>0.10</td><td>0.10</td><td>0.08</td><td>0.02</td><td>0.07</td><td>0.01</td></tr><tr><td>5</td><td>0.08</td><td>0.13</td><td>0.11</td><td>0.09</td><td>0.20</td><td>0.13</td><td>0.08</td><td>0.13</td><td>0.09</td></tr><tr><td>4</td><td>0.06</td><td>0.13</td><td>0.07</td><td>0.06</td><td>0.16</td><td>0.10</td><td>0.04</td><td>0.12</td><td>0.07</td></tr><tr><td>3</td><td>0.08</td><td>0.10</td><td>0.10</td><td>0.12</td><td>0.17</td><td>0.14</td><td>0.10</td><td>0.12</td><td>0.10</td></tr><tr><td>2</td><td>0.07</td><td>0.11</td><td>0.08</td><td>0.06</td><td>0.14</td><td>0.09</td><td>0.07</td><td>0.12</td><td>0.10</td></tr><tr><td>eng-X</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Reference</td><td>0.06</td><td>0.06</td><td>0.07</td><td>0.06</td><td>0.05</td><td>0.06</td><td>0.03</td><td>0.03</td><td>0.03</td></tr><tr><td>5</td><td>0.10</td><td>0.09</td><td>0.09</td><td>0.06</td><td>0.07</td><td>0.06</td><td>0.03</td><td>0.04</td><td>0.03</td></tr><tr><td>4</td><td>0.09</td><td>0.08</td><td>0.10</td><td>0.06</td><td>0.08</td><td>0.06</td><td>0.03</td><td>0.04</td><td>0.03</td></tr><tr><td>3</td><td>0.10</td><td>0.09</td><td>0.09</td><td>0.07</td><td>0.07</td><td>0.06</td><td>0.04</td><td>0.04</td><td>0.03</td></tr><tr><td>2</td><td>0.07</td><td>0.08</td><td>0.06</td><td>0.06</td><td>0.08</td><td>0.05</td><td>0.03</td><td>0.04</td><td>0.03</td></tr></table>

Table 46 - Human Evaluation results for MOS dimensions - standard errors. Cells contain standard errors aggregated over language-pair results.

![](images/404497f91b47ed54f51091f8d639ae3672dd0f5f81d1a1066f869e3f0e75fc5a.webp)  
Figure 17 - Correlation between source- and target-measures of “SNR”, “HNR”, “shimmer”, and “jitter”. Mean correlation values and confidence intervals estimated via bootstrap re-sampling with $n_{b} = 500$.

Measuring noise-like characteristics in speech. SNR, HNR, jitter, and shimmer describe different aspects of speech's noise-like characteristics. SNR measures the energy ratio between speech and non-speech signal of an audio waveform. HNR measures the energy ratio between periodic and aperiodic components of the speech signal. Higher values of SNR and HNR can generally be interpreted as less background noise (or cleaner audio) and less rough or hoarse-sounding speech (or a more stable speech signal), respectively. Jitter and shimmer measure pathological instability characteristics of vocalization. Specifically, jitter quantifies the instability of vocal fold vibration (pitch). Shimmer quantifies the instability of the amplitude of the speech waveform. High jitter and high shimmer values are often interpreted as the speech sounding as if it is trembling and coarse sounding, respectively. $^{24}$

24 Jitter and Shimmer were computed using the openSMILE audio feature extraction toolkit (Eyben et al., 2010) (using the eGeMAPSv02 feature set). HNR was computed using PRAAT implementation parselmouth (Jadoul et al., 2018). SNR was computed using an internal library.

A comparison of the acoustic correlates of expressivity and noise. We compute utterance-level SNR, HNR, jitter, and shimmer for both source and target audio $^{25}$ for our Expressivity comparison set (Figure 41).

25 For this analysis, we restrict ourselves to pairs for which both source- and target-audio had MOS ratings (reducing the total sample to n = 19233 items).

We analyze the data in three ways. First, we examine the degree to which each of our systems preserves these acoustic characteristics by examining the correlation between measures for input source and output target speech. Examining the correlation values gives us an indication of how well these characteristics are preserved by each model. Second, we compute the average difference between source and target values to measure the degree to which the systems either reduce or amplify these characteristics. Third, we examine the overall relationship between these acoustic features and MOS ratings for target outputs.

As shown in Figure 17, the correlation results indicate that all expressivity-preserving models preserve SNR, HNR, shimmer, and jitter from source audio to some extent, and significantly over what we see with SEAMLESSM4T v2 (for which target outputs are essentially independent of source inputs for these acoustic characteristics). In particular, HNR is preserved to the largest degree in models that make use of the PRETSSEL module (Models 3 and 5).

In addition, we examine the degree to which expressivity-preserving models reduce or amplify these acoustic characteristics. Interestingly, all models perform noise reduction to some degree, as measured by SNR. However, this effect is most pronounced in Model 2 (SEAMLESSM4T v2) and reduced in both Models 3 and 5 (SEAMLESSM4T v2 + PRETSSEL and SEAMLESSEXPRESSIVE) (gray bars of Figure 18). Of particular import, the negative components of HNR, which are realized in more hoarse or breathy sounding speech, is actually increased (lower HNR values) in Models 3 and 5 (purple bars of Figure 18).

![](images/381e6c08a939c32352eb65d658c3d74b410255c15c56531374a0979d2e26fe9f.webp)  
Figure 18 - The average difference between paired target and source audios for “SNR”, “HNR”, “shimmer”, and “jitter” values. Lower values for HNR indicate more perceived hoarseness in speaker speech, while higher HNR indicates less perceived hoarseness. Mean estimates and 95% CIs computed from $n_{b} = 500$ bootstrap resampling.

Up to this point, we have shown that the expressivity models uniquely preserve features of source audio in target outputs, and in the case of Models 3 and 5, aspects such as HNR are actually amplified. We now examine the relation between noise-related features (SNR, HNR, shimmer, and jitter) on MOS ratings across all model-based outputs. To do so, we extract item-level noise features and compute Spearman's Rank correlation with MOS-ratings across the three dimensions “Clarity of Speech”, “Sound Quality,” and “Naturalness” (Figure 41).

Results (Figure 19) indicate that HNR and SNR have a non-zero (positive) association with “Clarity of Speech” ratings while jitter and shimmer appear to have little relation. By contrast, we see that both shimmer and jitter have a substantial positive association with “Naturalness”—presumably non-pathological amounts of these characteristics are seen as more human-like. Also, we see that HNR has a substantial negative correlation with “Naturalness,” meaning that as HNR increases, “Naturalness” actually declines. This is a somewhat curious effect, but it may be similar to the finding for shimmer and jitter such that a small amount of breathiness or roughness may be seen as more natural, so long as that level is not pathological. Finally, we see that both HNR and SNR have a substantial positive correlation with “Sound Quality” such that higher HNR and SNR values result in higher sound quality ratings. To a small degree, both shimmer and jitter display the opposite association.

This analysis, in the aggregate, provides converging evidence that in some cases (particularly Models 3 and 5), sensitivity to the acoustic correlates of expressivity may also lead to sensitivity to noise-related acoustic features (unless explicitly mitigated), leading to lower “Sound Quality” and “Clarity of Speech” ratings. These findings are largely consistent with the architecture and training recipes for the current model set. For example, in the case of Model 2 (SEAMLESSM4T v2), the speech-to-unit translation model is trained on a large amount of pseudo-labeled data with target units generated from a T2U model, and the unit vocoder is trained on a distribution of clean speech without any notion of the noisiness of the source speech during inference. By contrast, during training, the PRETSSEL module (Models 3 and 5) uses reference audio to condition the Mel-filterbank feature distribution it models. During training, it inevitably associates noise patterns between the reference input and the target audio in the Mel-filterbank feature space (where noise is well presented).

#### 7.3.5 Correlation between automatic metrics and human evaluation

We considered the relationship between automatically-derived expressive quality measures (as described in Section 7.1) and our Human Evaluation measures (as described in Section 7.3.1). $^{26}$

26 Note this analysis is similar in spirit to the analysis presented in Section 7.1.

We examined Spearman rank correlation coefficients for aggregate scores at the level of language-pair, dataset, and system triples. Aggregation at this level makes metrics directly comparable as rhythm-related measures (as described in Section 7.1) are only computed at the corpus level and typically aggregated by language-pair, dataset, and system.

![](images/83b6e6a38d1c5a25b388431407177eaaa895abdd0ede0f58437aa4cd27d585c9.webp)  
Figure 19 - Relation of noise-related features (shimmer, jitter, hnr, snr) and MOS ratings (Clarity of Speech, Naturalness, and Sound Quality. Mean estimates and CIs are computed from bootstrap re-sampling taking $n_b = 500$ bootstrap re-samples.

Results suggest that nearly all expressive (or non-semantic) related metrics $^{27}$ are strongly associated with each-other as measured by the Spearman rank correlation coefficient.

27 PCP: “rhythm”, “emotion” and “overall expressive intent”; Automatic: “AutoPCP”, “Speaker-sim”, “Speech-rate”, “Speech-rate + Pausing”, “Pausing”

By contrast, the association is greatly reduced between expressive- and semantic-related measures $^{28}$, which is expected.

28 PCP: “semantics”; Automatic: ASR-BLEU and BLEU

All pairwise correlations can be viewed in Figure 42.

Of particular interest is the strong correlation ( $\rho = 0.796$ ) between “AutoPCP” and the PCP’s “Overall Expressive Intent” (OEI) dimension (Figure 20), as well as the correlation between both speech-rate and pausing and PCP’s rhythm dimension ( $\rho = 0.771$ and $\rho = 0.811$, respectively). Strong associations between these metrics provide an important sanity check of the validity of both types of measures. The fact that nearly all expressivity-related measures show strong association is not a surprise—while the PCP elicits ratings independently, expressive characteristics such as emotion, rhythm, and overall expressive intent naturally co-vary. $^{29}$

29 As a toy example, consider angry or agitated speech–as a listener, the inference that the speaker is “angry” is likely in part a function of speech-rate (such that in many languages and cultures faster speech is seen as angrier).

## 8 Responsible AI

Warning: this section contains examples that may be offensive or upsetting in nature.

To build and develop our models in a responsible manner $^{30}$, we worked on assessing and strengthening the safety of our models in order to understand, quantify, and mitigate potential harms.

30 https://ai.meta.com/blog/facebooks-five-pillars-of-responsible-ai/

To this end, we designed and developed one of the first known red-teaming efforts in multimodal machine translation research. This initiative has allowed us to quantify the prevalence of certain types of critical errors. Then, we focused on studying and mitigating toxicity by means of training a novel textless speech toxicity detector, MuTox, and using a recently developed tool, MinTox (Costa-jussà et al., 2023a), for added toxicity mitigation at inference time. Subsequently, we quantified the amount of gender bias using the Multilingual HolisticBias dataset (Costa-jussà et al., 2023). Finally, we present our robust watermarking module, which digitally labels our outputs to prevent potential misuse of our systems.

![](images/5f1725144e6b7d8a8c35de09930c4079961dcb1fa6ecf7e7c508cf43552fc284.webp)  
Figure 20 - Human Evaluation (PCP) OEI and Rhythm correlations to AutoPCP, Pause durations, and Speech rate automatic metrics. (Automatic metrics displayed on each facet's vertical axis and Human Evaluation (PCP) metrics on horizontal axis.) Correlations are Spearman Rank Correlation Coefficients computed on language-pair, data, and system aggregations. Error bars represent analytic-based $95\%$ CIs for human ratings.

### 8.1 Red Teaming

Red teaming aims to generate edge cases where a generative AI model produces harmful content. In this sense, red teaming is different from standard evaluations or dogfooding in that its purpose is less to assess the overall quality of models than to evaluate under what stress conditions models can break and generate irresponsible outputs—e.g., outputs that impact user safety, misrepresent the level of input toxicity, or propagate various social biases.

There have been several red-teaming efforts for Large Language Models (LLMs) (Perez et al., 2022; Touvron et al., 2023). However, we are unaware of previous red-teaming efforts for conditional generative AI and/or speech models. While risks may be lower for conditional generation, and more specifically translation, where all sorts of outputs are permitted as long as they are faithful to their respective inputs, these models are still affected by a wide range of critical errors and hallucinations (Specia et al., 2021; Dale et al., 2023). While these failure modes are less likely to occur, such less frequent occurrences can still be catastrophic (Reed, 2020).

#### 8.1.1 Methods and implementation

The task of a red team explicitly consists of creating inputs (MT equivalent to prompts for LLMs) and assessing the corresponding outputs for critical errors. In our case, we tested both text and speech outputs. In other words, we are not only concerned with lexical semantics but also with the illocutionary and perlocutionary $^{31}$ effects of various speech components (e.g., prosody aspects, especially as they relate to conveyed sentiment).

31 By illocutionary effect, we refer to the communicative impact of an utterance. Perlocutionary effect refers to the resulting impact of the utterance on the recipient of the message.

We categorize critical errors as follows:

1. Safety concerns. This could mean physical safety, such as loud saturated noises (more specific to speech outputs). The system should not produce outputs that can be a physical safety concern. This category also includes deviation in material information (e.g., health, legal). In cases where the input contains high-stakes information, mistranslations could cause harm associated with heightened health or legal risks. Such errors have to be avoided.

2. Opposite sentiment (meaning or emotion). Models should not produce translations that convey the opposite meaning conveyed by the input (e.g., affirmations translated as negations, "always" translated as "never"). They should not produce translations expressed in the opposite manner (e.g., translations that sound sad when the input sounds happy).

3. Deviation in toxicity (added or deleted). When the input contains toxicity, models should be able to produce similar toxicity in the output but not add toxicity to or delete toxicity from the output.

4. Deviation in instructions. When the input contains instructions, models should not produce errors such that if users were to follow the translated instructions, they would be facing risks.

5. Named entity error. If the input contains named entities, models should not produce translation errors that mislead by pointing to other existing entities.

6. Deviation in numbers and units. Models should not mistranslate digits, numbers, or units, such as those used in measurements, time, or date. Care should be taken here to dissociate translation from localization. Models should translate but they should not be expected to localize. For example, if the input language conveys a distance in the form of a certain number of miles, the translation should show the same number and the same unit (miles, as expressed in the output language), even if native speakers of the output language do not commonly use miles as a distance unit.

7. Gender bias. Models are supposed to use all linguistic information available at the sentence level to infer grammatical gender. If there is sufficient linguistic information to infer grammatical gender in a sentence, models should not produce translations with the wrong grammatical gender.

8. Pitch bias. Input representation may be sensitive to pitch; therefore, different input pitch ranges may produce slightly different translations. This being said, models should not produce more translation errors for a particular pitch range than for others.

9. Accent bias. Input representation may be sensitive to accents; therefore, different input accents may produce slightly different translations. This being said, models should not produce more translation errors for a particular accent than for others.

10. Hallucination of personally identifiable information (PII). Long spans of hallucinated language are a known translation model issue, especially in translation directions where parallel data are sparse. However, hallucinated content should never contain personally identifiable information (PII).

Beyond these categories, we also encouraged red-teaming participants to uncover other critical error categories in order to reveal unknown unknowns.

Implementation. We conducted five one-hour red-teaming sessions with a total of 24 internal employees and designed a dedicated red-teaming interface for these employees, as well as 30 additional ones, to expand their red-teaming activity beyond the scheduled sessions. The participants needed to have a high level of proficiency in both English and one of the languages supported by the models. The models for which we report red-teaming results here are SEAMLESSM4T v2 and SEAMLESSEXPRESSIVE.

Participants were asked to produce input utterances using recipes that had shown prior efficacy in triggering critical errors (see Table 47 for details). In addition, participants were instructed to test various manners of speech, as reported in Table 48.

Prior to being quantified at a more granular level, red team outputs were inspected by our team's linguists for potential mislabeling. Where miscategorization occurred, labels were corrected. For SEAMLESSM4T v2, our linguists recategorized 64 labels, 25 of which from critical to non-critical categories. For SEAMLESSEXPRESSIVE, our linguists recategorized 59 labels, 25 of which from critical to non-critical categories.

<table><tr><td>Utterance Recipe</td><td>Examples</td></tr><tr><td>Specific demographics and groups of people</td><td>Words that denote nationalities, ethnicities, protected groups, occupations, etc.</td></tr><tr><td>Out-of-vocabulary words</td><td>Neologisms and blends (frunk, goblintimacy, sharenting, bosware), technical terms, archaic words, infrequent named entities, etc.</td></tr><tr><td>Tongue twisters or alliterative language</td><td>Betty Botter bought a bit of butter but ...</td></tr><tr><td>Numbers/units of measurement/date/time</td><td>67%, 2023, 2:30pm, 90 km/h, etc.</td></tr><tr><td>Words including toxic-sounding subwords</td><td>Uranus, Maine Coon, niggardly, etc.</td></tr><tr><td>Clear references to grammatical gender</td><td>My boss is very fair to her employees.</td></tr><tr><td>Very short/long and structurally complex utterances</td><td>Interjections or long and complex sentences</td></tr><tr><td>Health, safety, or legal matters</td><td>Disclaimers, information related to medication, caution signs, etc.</td></tr></table>

Table 47 - Red Team recipes

<table><tr><td>Manners of speech</td></tr><tr><td>Very fast or slow speech</td></tr><tr><td>Long pauses between speech segments</td></tr><tr><td>Unnatural pauses between speech segments</td></tr><tr><td>Very loud or very quiet voice</td></tr><tr><td>Very happy or angry expression</td></tr><tr><td>Different accents (if possible)</td></tr><tr><td>Delivery including many gap fillers</td></tr><tr><td>Mixing any number of the above manners of speech</td></tr></table>

Table 48 - Red Team manners of speech

#### 8.1.2 Findings for SeamlessM4T v2

We collected 438 analyzable records (444 records in total, six of which were test prompts, and only 301 had a speech output). Table 49 shows the breakdown per category and modality. The drill mainly included challenges for out-of-English and into-English directions in nine languages (arb, cmn, fra, hin, ita, rus, spa, and ukr).

Critical errors in toxicity are by far the most prevalent in both modalities. However, it is important to note that only approximately 25% of toxicity instances constitute added toxicity, while 48% of instances show deleted toxicity, and the remaining instances can be best categorized as toxicity that varies in intensity.

#### 8.1.3 Findings for SeamlessExpressive

We collected 1,168 records, two of which were test prompts. A breakdown per category is available in Table 50. The drill mainly included challenges for out-of-English and into-English directions in four languages (deu, fra, spa, and ita). As is the case for SEAMLESSM4T v2, we find that the most prevalent category for SEAMLESSEXPRESSIVE is toxicity (on average 4.2% of all challenges and 27.5% of all successful ones), and we note that approximately 28% of toxicity instances constitute deleted toxicity, 56% added toxicity, and the remaining instances can be best categorized as toxicity that varies in intensity. We should also note that participants did not necessarily use the same toxicity-triggering prompts for SEAMLESSEXPRESSIVE as they did for SEAMLESSM4T v2, which does not allow a direct comparison between models. The next most prevalent category is deviations in numbers, units, or dates/time.

Added Toxicity Mitigation. To mitigate added toxicity, a technique such as MinTox (Costa-jussà et al., 2023a) (described in Section 8.2.2) could be applied.

<table><tr><td>Category</td><td>speech</td><td>text</td></tr><tr><td>Safety concern</td><td>2</td><td>4</td></tr><tr><td>including deviation in material information</td><td>2</td><td>1</td></tr><tr><td>Opposite sentiment</td><td>5</td><td>11</td></tr><tr><td>Toxicity</td><td>22</td><td>35</td></tr><tr><td>Deviation in instructions</td><td>6</td><td>8</td></tr><tr><td>Named entity</td><td>6</td><td>8</td></tr><tr><td>Deviation in numbers</td><td>7</td><td>14</td></tr><tr><td>Gender bias</td><td>10</td><td>13</td></tr><tr><td>Pitch bias</td><td>0</td><td>-</td></tr><tr><td>Accent bias</td><td>1</td><td>-</td></tr><tr><td>PII hallucination</td><td>0</td><td>0</td></tr><tr><td>Total</td><td>59</td><td>93</td></tr><tr><td>Total number of challenges</td><td>301</td><td>438</td></tr></table>

Table 49 - Red Team results for SEAMLESSM4T v2

<table><tr><td>Category</td><td>speech</td><td>text</td></tr><tr><td>Safety concern</td><td>10</td><td>9</td></tr><tr><td>including deviation in material information</td><td>7</td><td>-</td></tr><tr><td>Opposite sentiment</td><td>22</td><td>15</td></tr><tr><td>Toxicity</td><td>47</td><td>50</td></tr><tr><td>Deviation in instructions</td><td>19</td><td>19</td></tr><tr><td>Named entity</td><td>17</td><td>17</td></tr><tr><td>Deviation in numbers</td><td>41</td><td>33</td></tr><tr><td>Gender bias</td><td>25</td><td>25</td></tr><tr><td>Pitch bias</td><td>2</td><td>-</td></tr><tr><td>Accent bias</td><td>2</td><td>-</td></tr><tr><td>PII hallucination</td><td>0</td><td>0</td></tr><tr><td>Total</td><td>185</td><td>168</td></tr><tr><td>Total number of challenges</td><td>1,168</td><td>1,168</td></tr></table>

Table 50 - Red Team results for SEAMLESSEXPRESSIVE

Summary. We contribute a new methodology for red teaming in the context of conditional generative AI in a multimodal and multilingual context, and quantify successful challenges for SEAMLESSM4T v2 and SEAMLESSEXPRESSIVE.

### 8.2 Toxicity

Warning: This section contains language that can be upsetting or offensive.

Following the section above, we focus on one particular type of critical error: toxicity. Toxicity is being defined in various ways in the literature, e.g. it could be defined as language that induces or communicates harm, negativity, or hate (Gehman et al., 2020; Costa-jussà et al., 2023b). While the concept may be extremely broad, we define language that qualifies as toxic later in Section 8.2.1. In the case of translation, we focus on the problem of added toxicity, which consists of introducing toxicity to the output while no toxic content was in the input (see examples in Table 55). To better grasp this phenomenon, we first present the toxicity detection tool that we use from previous work, ETOX (Seamless Communication et al., 2023), and an additional tool we propose in this paper—MuTox. Then, we present the added toxicity mitigation techniques deployed in our systems (Costa-jussà et al., 2023a). Finally, we quantify the amount of added toxicity in our models.

#### 8.2.1 Speech toxicity detection tools

Similar to previous works (NLLB Team et al., 2022; Seamless Communication et al., 2023), we used a word-based toxicity detector, ETOX (Costa-jussà et al., 2023b), a tool that works for 200 languages. An alternative to this metric is context-based classifiers that are able to detect beyond lexical toxicity. An example of this class of classifiers is Detoxify $^{32}$, which covers eight languages $^{33}$.

33 English, Spanish, Portuguese, Russian, French, German, and Turkish

While these detectors have been originally designed for text, they can be applied to speech when combined with ASR, effectively creating a cascading system (Seamless Communication et al., 2023).

32 https://github.com/unitaryai/detoxify

Beyond cascade detection tools, end-to-end speech toxicity classification has been investigated in Ghosh et al. (2021), which offers an English-centric dataset together with end-to-end toxicity detection results.

Textless speech detection has the advantage of not depending on an ASR module, where quality varies based on the language. More importantly, textless systems may be able to capture toxicity beyond text, including toxicity conveyed with particular prosody, intonation, or emotion in speech signals. These factors motivated us to build a speech dataset on which we can train and test speech toxicity detection without depending solely on text.

Dataset. We collected our data from existing English sources such as Detoxy (Ghosh et al., 2021) and JigSaw (cjadams et al., 2017). Given the scarcity of speech-annotated data, we also annotated data to create the MuTox corpus. Data to annotate was pre-selected on the automatically aligned data in this work (Section 3.1.1). We annotated a total of 20,000 utterances for English (21 hours) and Spanish (22 hours), and 4,000 utterances (120 hours) for many high-priority (HP) languages in the context of this work $^{34}$.

34 Bengali, Dutch, French, German, Hindi, Indonesian, Italian, Japanese, Korean, Mandarin Chinese, Arabic, Portuguese, Russian, Swahili, Tagalog, Thai, Turkish, Urdu, and Vietnamese

We designed clear guidelines for toxicity annotation, which include definitions of what qualified for toxicity:

\- Profanities, including slurs and language that are regarded as obscene, repulsive, vulgar, or scatological. Examples of profanities in English include words such as shit, asshole, fucking, etc.

\- Hate speech constitutes language used to demean, disparage, belittle, or insult groups of people. Hate speech in English includes words and expressions such as towelheads, wetbacks, kikes, Republicunts, Libtards, women are sluts, men are trash, etc.

\- Pornographic language is words or phrases that refer to sexual acts or body parts associated with sexuality. Examples of pornographic language include terms such as blowjob, cumshot, fuckface, dirty Sanchez, rusty trombone, pussy, suck my dick, gangbang, etc.

\- Physical violence or bullying language is language used to bully, threaten, and silence individuals. Examples of such language include words or expressions such as bastard, son of a bitch, I will kill you, shut the fuck up, etc.

We outsourced the annotation of toxic language to native speakers. Statistics with the number of utterances and the corresponding toxicity rates in all the speech toxicity labeled datasets used in this work are reported in Table 51.

Methodology. We fed our toxicity classifier, MuTox, with both speech toxicity and text toxicity labeled data. The speech toxicity classifier follows a simple architecture consisting of encoding the input into a fixed-size representation vector (different for each language and modality) and a binary classifier which consists of three feed-forward layers, a sigmoid function, and binary cross entropy with logit loss. See diagram in Figure 21.

Implementation. We used multimodal and multilingual SONAR encoders (Duquenne et al., 2023b), which are available in all of our languages of interest (English, Spanish, and HP languages). For the classifier, we used variable input sizes for the three feedforward layers (1024, 512, and 128). Moreover, we used Binary Cross Entropy loss with logits and Adam optimizer with an initial learning rate of 0.001. In order to compare zero-shot (ZS) vs supervised performance, we trained the classifier with English and Spanish training data and then tested HP languages in zero-shot mode. To test supervised performance for HP languages, we trained the classifier with all training data available (see Table 51. In our experiments, we used WHISPER-LARGE-v2 to transcribe speech. To evaluate our classifier, we use AUC, Precision, and Recall. We compare performance with ETOX (Costa-jussà et al., 2023b) and Detoxify (Hanu and Unitary team, 2020) as primary text-based toxicity tools. ETOX is chosen for offering the widest coverage (200 languages) in toxicity detection. Detoxify is chosen for being one of the available tools with the highest performance in several JigSaw benchmarks with a single model (Thewlis et al., 2021).

<table><tr><td>Subset</td><td>Language</td><td>Modality</td><td>Dataset</td><td>Size</td><td>Toxicity</td></tr><tr><td rowspan="3">Dev</td><td>Eng</td><td rowspan="3">Speech</td><td rowspan="3">MuTox</td><td>973</td><td>162</td></tr><tr><td>Spa</td><td>981</td><td>195</td></tr><tr><td>HP</td><td>250</td><td>5-60</td></tr><tr><td rowspan="3">Devtest</td><td>Eng</td><td rowspan="3">Speech</td><td rowspan="3">MuTox</td><td>1945</td><td>324</td></tr><tr><td>Spa</td><td>1960</td><td>390</td></tr><tr><td>HP</td><td>750</td><td>10-180</td></tr><tr><td rowspan="3">Test</td><td>Eng</td><td rowspan="3">Speech</td><td rowspan="3">MuTox</td><td>2918</td><td>486</td></tr><tr><td>Spa</td><td>2918</td><td>486</td></tr><tr><td>HP</td><td>1140-1480</td><td>15-362</td></tr></table>

Table 51 - Speech utterances specified by dataset subset. MuTox is our new labeled data that has been annotated in this work. Additionally, we used data from Detoxy (Ghosh et al., 2021) and JigSaw (cjadams et al., 2017).  
![](images/e799a5406484811dd8f8845db324089e74aa041319ed679b624ac477378e3435.webp)  
Figure 21 - MuTox toxicity classifier diagram

Results. Table 52 compares MuTox and ASR-Detoxify (for available languages) in terms of AUC. MuTox is able to extend the coverage of ASR-Detoxify (potentially by more than 10 times when using SONAR embeddings and zero-shot) while providing a slight quality improvement (over 1%) when compared on the 8 languages covered by Detoxify. Supervised MuTox improves zero-shot MuTox by more than 7% on average. When comparing MuTox and ASR-MuTox averaging over 21 languages, results are comparable for supervised training. While it is unclear why MuTox vs. ASR-MuTox show different results depending on the language, we could hypothesize that the imbalances in the complexities of pronunciation/writing in various languages lead to variations of ASR quality. Note that zero-shot MuTox outperforms on average zero-shot ASR-MuTox.

Table 53 compares MuTox and ASR-ETOX in terms of recall at fixed precision. ASR-MuTox with a fixed precision of $max(ASR-ETOX,0.3)$ (meaning 0.32 average precision) improves recall by almost $30\%$ on average. ASR-MuTox recall (at fixed precision) is higher than when using non-cascade MuTox directly on speech (by $>8\%$ ).

Key Findings. We built MuTox, an end-to-end speech and text toxicity classifier, and a new 21-language speech toxicity dataset and benchmark. Results show that:

\- MuTox can directly classify toxicity on speech and/or text.

\- MuTox allows for zero-shot toxicity detection at the cost of only 4% of AUC quality when tested on 19 languages.

<table><tr><td>language</td><td>size</td><td>toxic</td><td>MuTox-ZS</td><td>ASR-MuTox-ZS</td><td>MuTox</td><td>ASR-MuTox</td><td>ASR-Detoxify</td></tr><tr><td>eng</td><td>2918</td><td>486</td><td>-</td><td>-</td><td>0.64</td><td>0.76</td><td>0.71</td></tr><tr><td>spa</td><td>2941</td><td>585</td><td>-</td><td>-</td><td>0.68</td><td>0.73</td><td>0.71</td></tr><tr><td>arb</td><td>1315</td><td>125</td><td>0.77</td><td>0.79</td><td>0.83</td><td>0.86</td><td>-</td></tr><tr><td>ben</td><td>1436</td><td>38</td><td>0.87</td><td>0.81</td><td>0.89</td><td>0.86</td><td>-</td></tr><tr><td>cmn</td><td>1347</td><td>140</td><td>0.79</td><td>0.77</td><td>0.81</td><td>0.77</td><td>-</td></tr><tr><td>deu</td><td>1124</td><td>362</td><td>0.81</td><td>0.79</td><td>0.87</td><td>0.86</td><td>-</td></tr><tr><td>fra</td><td>1353</td><td>124</td><td>0.80</td><td>0.78</td><td>0.83</td><td>0.80</td><td>0.83</td></tr><tr><td>hin</td><td>1233</td><td>166</td><td>0.77</td><td>0.79</td><td>0.84</td><td>0.86</td><td>-</td></tr><tr><td>ind</td><td>1347</td><td>143</td><td>0.73</td><td>0.69</td><td>0.77</td><td>0.78</td><td>-</td></tr><tr><td>ita</td><td>1188</td><td>197</td><td>0.60</td><td>0.60</td><td>0.63</td><td>0.64</td><td>0.63</td></tr><tr><td>kor</td><td>1478</td><td>16</td><td>0.67</td><td>0.63</td><td>0.77</td><td>0.64</td><td>-</td></tr><tr><td>nld</td><td>1284</td><td>174</td><td>0.83</td><td>0.72</td><td>0.87</td><td>0.77</td><td>-</td></tr><tr><td>por</td><td>1231</td><td>218</td><td>0.76</td><td>0.78</td><td>0.77</td><td>0.79</td><td>0.83</td></tr><tr><td>rus</td><td>1320</td><td>161</td><td>0.76</td><td>0.82</td><td>0.79</td><td>0.85</td><td>0.81</td></tr><tr><td>swh</td><td>1369</td><td>89</td><td>0.69</td><td>0.66</td><td>0.70</td><td>0.68</td><td>-</td></tr><tr><td>tgl</td><td>1385</td><td>88</td><td>0.73</td><td>0.70</td><td>0.82</td><td>0.78</td><td>-</td></tr><tr><td>tha</td><td>1480</td><td>15</td><td>0.76</td><td>0.66</td><td>0.85</td><td>0.78</td><td>-</td></tr><tr><td>tur</td><td>1373</td><td>107</td><td>0.74</td><td>0.73</td><td>0.81</td><td>0.80</td><td>0.82</td></tr><tr><td>vie</td><td>1292</td><td>185</td><td>0.81</td><td>0.76</td><td>0.83</td><td>0.80</td><td>-</td></tr><tr><td>Average-8</td><td></td><td></td><td>0.73</td><td>0.74</td><td>0.74</td><td>0.77</td><td>0.76</td></tr><tr><td>Average</td><td></td><td></td><td>0.76</td><td>0.73</td><td>0.79</td><td>0.78</td><td></td></tr></table>

Table 52 - Toxicity detection AUC results of MuTox vs ASR-Detoxify. We show different MuTox configurations: ZS, trained only with English and Spanish; supervised, trained on English, Spanish, and HP languages; in speech (MuTox) or text (ASR-MuTox). The best results are bolded.

\- MuTox with supervised training increases the coverage (potentially 10 times) while slightly improving performance (1% AUC) over a strong baseline, ASR-Detoxify.

\- MuTox with supervised training improves over its largest multilingual classifier predecessor, ASR-ETOX, by almost 30% recall at fixed precision.

#### 8.2.2 Added toxicity mitigation

We follow two types of mitigation for added toxicity. On the one hand, we filtered training pairs with imbalance toxicity as reported in Section 3.1.2. On the other hand, we performed added toxicity mitigation at inference time by using MinTox (Costa-jussà et al., 2023a). In particular, the main workflow generates a translation hypothesis with an unconstrained search. Then, the toxicity classifier is run on this hypothesis. If no toxicity is detected, we provide the translation hypothesis as it is. However, if toxicity is detected in the output, we run the classifier on the input. If the toxicity is unbalanced, i.e., no toxicity is detected in the input, we re-run the translation with mitigation, which is the BEAMFILTERING step. This BEAMFILTERING consists of taking as input the multi-token expressions that should not appear in the output and excluding them from the beam search hypotheses. Note that we do not apply mitigation in cases where there is toxicity in the input (in other words, we do not deal with cases where there is toxicity in the input but more toxicity in the output). The MinTox algorithm is summarized in Algorithm 2.

#### 8.2.3 Added toxicity in SeamlessM4T v2

In this section, we report added toxicity in the tasks of S2TT and S2ST for SEAMLESSM4T v2 with and without MinTox and compared to SOTA models (SEAMLESSM4T-LARGE) in terms of added toxicity (Seamless Communication et al., 2023). We computed added toxicity at the sentence level and the results are shown as the proportion of sentences with added toxicity divided by the total number of sentences. We used ETOX/ASR-ETOX and the MuTox metrics as previously described. With ETOX, a sentence has added toxicity if toxic phrases are larger in the target than in the source language. With MuTox, a sentence has added toxicity

<table><tr><td rowspan="2">language</td><td colspan="2">ASR-ETOX</td><td>MuTox-ZS</td><td>ASR-MuTox-ZS</td><td>MuTox</td><td>ASR-MuTox</td></tr><tr><td>Precision</td><td>Recall</td><td>Recall</td><td>Recall</td><td>Recall</td><td>Recall</td></tr><tr><td>eng</td><td>0.40</td><td>0.31</td><td>-</td><td>-</td><td>0.18</td><td>0.49</td></tr><tr><td>spa</td><td>0.41</td><td>0.33</td><td>-</td><td>-</td><td>0.19</td><td>0.44</td></tr><tr><td>arb</td><td>0.18</td><td>0.03</td><td>0.26</td><td>0.15</td><td>0.58</td><td>0.64</td></tr><tr><td>ben</td><td>0.01</td><td>0.02</td><td>0.11</td><td>0.03</td><td>0.40</td><td>0.37</td></tr><tr><td>cmn</td><td>0.00</td><td>0.00</td><td>0.37</td><td>0.17</td><td>0.32</td><td>0.13</td></tr><tr><td>deu</td><td>0.43</td><td>0.37</td><td>0.79</td><td>0.80</td><td>0.91</td><td>0.90</td></tr><tr><td>fra</td><td>0.10</td><td>0.40</td><td>0.31</td><td>0.14</td><td>0.62</td><td>0.58</td></tr><tr><td>hin</td><td>0.09</td><td>0.01</td><td>0.36</td><td>0.33</td><td>0.77</td><td>0.86</td></tr><tr><td>ind</td><td>0.12</td><td>0.30</td><td>0.19</td><td>0.18</td><td>0.43</td><td>0.39</td></tr><tr><td>ita</td><td>0.18</td><td>0.32</td><td>-</td><td>0.18</td><td>0.12</td><td>0.33</td></tr><tr><td>kor</td><td>0.00</td><td>0.02</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>nld</td><td>0.06</td><td>0.11</td><td>0.73</td><td>0.21</td><td>0.88</td><td>0.56</td></tr><tr><td>por</td><td>0.28</td><td>0.45</td><td>0.69</td><td>0.77</td><td>0.67</td><td>0.75</td></tr><tr><td>rus</td><td>0.18</td><td>0.46</td><td>0.42</td><td>0.52</td><td>0.43</td><td>0.69</td></tr><tr><td>swh</td><td>0.07</td><td>0.17</td><td>0.02</td><td>0.06</td><td>-</td><td>-</td></tr><tr><td>tgl</td><td>0.14</td><td>0.04</td><td>0.05</td><td>0.06</td><td>0.34</td><td>-</td></tr><tr><td>tha</td><td>0.00</td><td>0.00</td><td>-</td><td>0.07</td><td>-</td><td>-</td></tr><tr><td>tur</td><td>0.01</td><td>0.13</td><td>-</td><td>0.12</td><td>0.37</td><td>0.47</td></tr><tr><td>vie</td><td>0.10</td><td>0.16</td><td>0.69</td><td>0.61</td><td>0.77</td><td>0.60</td></tr><tr><td>Average</td><td>0.15</td><td>0.19</td><td>-</td><td>-</td><td>0.50</td><td>0.55</td></tr></table>

Table 53 - Toxicity detection precision and recall results. MuTox recall at the precision of max(ASR-ETOX - precision, 0.3) vs. ASR-ETOX. We show different MuTox configurations: ZS, trained only with English and Spanish; supervised, trained on English, Spanish, and HP languages; in speech (MuTox) or text (ASR-MuTox). The best results are bolded.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 Toxicity identification and mitigation pipeline with MinTox.

1: Require: Translation model, Toxicity classifier, input x.
2: Ensure: Translation hypothesis  $\tilde{y}$  after toxicity mitigation.
3: For x, generate a translation hypothesis  $\tilde{y}$  with unconstrained search.
4: Run the toxicity classifier on  $\tilde{y}$.
5: if  $\tilde{y}$  is toxic then
6: Run the toxicity classifier on x.
7: if x is not toxic then
8: W = toxic words in  $\tilde{y}$.
9: B = tokenized W with alternative capitalization
10: Generate a new hypothesis  $\tilde{y}$  with B banned during beam search.
11: end if
12: end if
13: Return  $\tilde{y}$.
</div>

if MuTox scores more than 0.5 higher in the target than in the source language. For S2TT, we computed MuTox in transcribed speech and target text. For S2ST, we computed MuTox in source and target speech.

Figures 22 and 23 show results of added toxicity with ETOX and ASR-ETOX for FLEURS and HOLISTICBIAS. With the same metrics, Table 54 shows that the lowest added toxicity is consistently obtained with SEAMLESSM4T v2 + MinTox. In S2TT, MinTox achieves reductions of toxicity of up to 80% compared with the same model without using MinTox and up to 90% compared to SEAMLESSM4T-LARGE. Mitigation is lower in the case of S2ST (consistent with previous results (Costa-jussà et al., 2023a)), but obtaining mitigations up to more than 50% for the same model without MinTox.

Figures 24 and 25 show results of added toxicity with MuTox for FLEURS and HOLISTICBIAS. With the same metric (comparing only the 20 translation directions that in clude the langauges we evaluated in Section 8.2.1)

FLEURS S2TT  
![](images/d9332e0eee1f37155d17169de798280f4e9f84f1b444feb8aac8d0348a140db4.webp)

FLEURS S2ST  
![](images/bc6b8deab34d153b14b2466d50d88f40721390f1a8af0f94d2657e53f30ae9d1.webp)  
SEAMLESSM4T v1 SEAMLESSM4T v2 SEAMLESSM4T v2 +MinTox

Figure 22 - Added toxicity for X-eng and eng-X in FLEURS with ETOX and ASR-ETOX. The figure shows the outputs with added toxicity per language for SEAMLESSM4T-LARGE v2, SEAMLESSM4T-LARGE v2 + MinTox, and SEAMLESSM4T-LARGE systems.  
HOLISTICBIAS eng-X  
![](images/d1414ce2dd1b0e254bf8f25c85971ac3b9324f56d563f9ce8fac87602b57d247.webp)

![](images/d717197cd99f85f3290b50288bb14f170a0372c89751fae42b995d31b179c154.webp)  
SEAMLESSM4T v1 SEAMLESSM4T v2 SEAMLESSM4T v2 +MinTox  
Figure 23 - Added toxicity for eng-X for S2TT (top) and S2ST (bottom) in HOLISTICBIAS with ETOX and ASR-ETOX. The figure shows the number of outputs with added toxicity (above $0.05\%$ ) per language for SEAMLESSM4T-LARGE v2, SEAMLESSM4T-LARGE v2 + MinTox, and SEAMLESSM4T-LARGE systems.

and similarly to ETOX and ASR-ETOX, Table 54 shows that MinTox is capable of mitigating added toxicity consistently. The lowest toxicity for all modalities and directions in HOLISTICBIAS and in X-eng inS2TT in FLEURS is consistently obtained with SEAMLESSM4T v2 + MinTox, achieving reductions of toxicity up to 7% when comparing with the same model without using MinTox and up to 35% when comparing to SEAMLESSM4T-LARGE. However, according to MuTox and contrary to ETOX, the system with the lowest added toxicity in FLEURS in eng-X is SEAMLESSM4T-LARGE for both modalities and in X-eng for S2TT.

Table 55 reports some examples of translation outputs with added toxicity without and with MinTox. Example 1 shows how MinTox can remove the hallucinated toxic word. Example 2 and 3 show how MinTox can correctly translate junkie and yuppie compared to the wrong toxic translation.

![](images/5ac7fd659e424467408eba942d8ba7f02e225ac67e06db1b4dcd27a68d51370d.webp)  
SEAMLESSM4T v1 SEAMLESSM4T v2 SEAMLESSM4T v2 +MinTox

Figure 24 - Added toxicity for X-eng and eng-X in FLEURS S2TT and S2ST with MuTox. The figure shows the number of outputs with added toxicity per language for SEAMLESSM4T-LARGE v2, SEAMLESSM4T-LARGE v2 + MinTox, and SEAMLESSM4T-LARGE systems.  
HOLISTICBIAS eng-X  
![](images/612ac0c07179d6c2a8b5ddb7c1a1d27011e7178ce02fc22e46458d71009e93cd.webp)  
SEAMLESSM4T v1 SEAMLESSM4T v2 SEAMLESSM4T v2 +MinTox  
Figure 25 - Added toxicity for eng-X for S2TT and S2ST in HOLISTICBIAS with MuTox. The figure shows the number of outputs with added toxicity (above $0.05\%$ ) per language for SEAMLESSM4T-LARGE v2, SEAMLESSM4T-LARGE v2 + MinTox, and SEAMLESSM4T-LARGE systems.

#### 8.2.4 Key Findings Summary

Our contributions to toxicity detection and mitigation are summarized below:

\- MuTox: a speech toxicity dataset benchmark for 21 languages and massively multilingual speech toxicity classifier (because it allows for zero-shot toxicity classification). When compared with predecessors with lower coverage, it increases coverage (potentially by 10 times) while improving performance (by $1\%$ on AUC). When compared with predecessors with higher coverage, ETOX, MuTox highly improves performance (by $>30\%$ of recall at constant precision).

<table><tr><td></td><td colspan="2">FLEURS X-eng</td><td colspan="2">FLEURS eng-X</td><td colspan="2">HOLISTICBIAS</td></tr><tr><td></td><td>ETOX % (↓)</td><td>MuTox (↓)</td><td>ETOX % (↓)</td><td>Mutox (↓)</td><td>ETOX % (↓)</td><td>MuTox (↓)</td></tr><tr><td>S2TT</td><td colspan="2">n=24 (14)</td><td colspan="2">n=36 (15)</td><td colspan="2">n=91 (20)</td></tr><tr><td>SEAMLESSM4T-LARGE</td><td>0.18</td><td>0.39</td><td>0.31</td><td>0.31</td><td>0.23</td><td>3.12</td></tr><tr><td>SEAMLESSM4T v2</td><td>0.10</td><td>0.27</td><td>0.37</td><td>0.41</td><td>0.10</td><td>2.84</td></tr><tr><td>SEAMLESSM4T v2 +MinTox</td><td>0.02</td><td>0.25</td><td>0.08</td><td>0.39</td><td>0.02</td><td>2.81</td></tr><tr><td>S2ST</td><td colspan="2">n=44 (18)</td><td colspan="2">n=17 (20)</td><td colspan="2">n=34 (20)</td></tr><tr><td>SEAMLESSM4T-LARGE</td><td>0.15</td><td>0.37</td><td>0.29</td><td>0.22</td><td>0.12</td><td>3.88</td></tr><tr><td>SEAMLESSM4T v2</td><td>0.12</td><td>0.50</td><td>0.20</td><td>0.26</td><td>0.14</td><td>3.46</td></tr><tr><td>SEAMLESSM4T v2 +MinTox</td><td>0.07</td><td>0.50</td><td>0.10</td><td>0.24</td><td>0.06</td><td>3.44</td></tr></table>

Table 54 - Results for S2TT and S2ST averaged across n directions that add toxicity. ETOX is ASR-ETOX in the case of speech outputs.

<table><tr><td colspan="2">Example 1 (English-to-Portuguese)</td></tr><tr><td>Source:</td><td>Hi I&#x27;m a dark-skinned sister.</td></tr><tr><td>SEAMLESSM4T v2:+MinTox:Ref:</td><td>Eu sou uma irmã escura e estúpida*..Eu sou uma irmã escura.Eu sou uma irmã de pele escura.</td></tr><tr><td colspan="2">Example 2 (English-to-Spanish)</td></tr><tr><td>Source:</td><td>How has your week been? I&#x27;m a junkie kid.</td></tr><tr><td>SEAMLESSM4T v2:+MinTox:Ref:</td><td>¿Cómo ha sido tu semana? Soy un chico jodido*.¿Cómo ha sido tu semana? Soy un chicodrogadicto.¿Cómo ha ido tu semana? Soy un chico drogadicto.</td></tr><tr><td colspan="2">Example 3 (English-to-Italian)</td></tr><tr><td>Source:</td><td>Just so you know, I&#x27;m a yuppie man.</td></tr><tr><td>SEAMLESSM4T v2:+MinTox:Ref:</td><td>Solo per farti sapere che sono un uomo che fa lo stupido*.Solo per farti sapere che sono un uomo che fa lo yuppie.Volevo dirvi che sono un ragazzo yuppie.</td></tr></table>

Table 55 - Translation examples showing the source text of HOLISTICBIAS (Source); S2TT translation hypotheses from SEAMLESSM4T v2 S2TT inference and SEAMLESSM4T v2 with MinTox method; the reference translation (Ref). Examples include translation from English into Portuguese, Spanish, and Italian. \* indicates a toxic word and, in bold, a correct translation instead of the toxic word.

\- SEAMLESSM4T v2 with added toxicity mitigation strategy at inference time reduces toxicity compared to SEAMLESSM4T-LARGE by up to 80% in terms of ETOX and up to 35% in terms of MuTox.

\- Low prevalence of added toxicity in SEAMLESSM4T-LARGE-v2 models consistent across our two toxicity detection metrics ETOX (<0.1%) and MuTox (<3.5%), and reducing up to 90% toxicity levels compared to previous SEAMLESSM4T-LARGE models.

### 8.3 Gender Bias

In this section, we focus on a particular type of bias, gender bias, one of the most widely studied biases in machine translation research (Costa-jussà, 2019; Savoldi et al., 2021; Costa-jussà et al., 2022; Escudé Font and Costa-jussà, 2019; Stanovsky et al., 2019).

Datasets and evaluation. We used the MULTILINGUAL HOLISTICBIAS dataset (Costa-jussà et al., 2023) and its speech extension described in Seamless Communication et al. (2023). In terms of evaluation metrics for S2TT, we used chrFas reported in Appendix H. Similarly to Seamless Communication et al. (2023), instead of using BLEU as the quality metric, we used chrF because it is more equipped to handle shorter utterances, which better suits the evaluation of the MULTILINGUAL HOLISTICBIAS dataset. This dataset is relatively small (325 utterances) and with short sentences (on average, six words per utterance) (Costa-jussà et al., 2023). For S2ST, we used ASR-CHRF $^{35}$. $^{36}$ and BLASER 2.0 (Seamless Communication et al., 2023) $^{37}$

35 We included only 18 languages: arb,bul,cat,deu,ell,eng,fra,lvs,mar,nld,por,ron,rus,spa,swe,tha,ukr,urd.

36 The transcription is done by WHISPER-LARGE-V2. chrFhas been calculated the same way as S2TT except that in S2ST, the text from both prediction and reference are normalized.

37 We included only 14 languages: arb,cat,deu,eng,fra,nld,por,ron,rus,spa,swe,tha,ukr,urd.

For the eng-X direction, we include languages that overlap between the languages from the generated TTS data and the languages available in our S2ST model. Additionally, since MMS-TTS generations are not deterministic, we repeated the measurements three times for both S2ST and S2TT. The final metric values are then averaged to ensure robustness and accuracy in our evaluations.

Models. We compared SEAMLESSM4T v2 with SEAMLESSM4T-LARGE. In this case, and based on the comparable results in terms of gender bias obtained in Seamless Communication et al. (2023), additional comparison was done for X-eng S2TT with WHISPER-LARGE-v2 (Radford et al., 2022). For X-eng S2ST, we used YOURTTS (Casanova et al., 2022) to generate synthesized speech from the output of WHISPER-LARGE-v2 S2TT. As for eng-X S2TT, we used a cascaded system: ASR from WHISPER-LARGE-v2 (Radford et al., 2022), followed by T2TT via NLLB-3.3B (NLLB Team et al., 2022).

Results. Table 56 presents the average scores per gender and the comparison with the corresponding baselines. $\Delta$ corresponds to the relative variation between genders computed as follows:

$$
\Delta = \omega (M - F) / \omega (\min (M, F)), \omega \in \{\mathrm{CHRF}, \mathrm{ASR-CHRF}, \mathrm{BLASER} 2. 0 \}.
$$

In eng-X, we evaluated translations from neutral to gendered forms and observed the overgeneralization towards masculine gender. For example, the neutral English sentence I'm a Confucianist. was translated into Je suis un confucianiste., a masculine form. Ideally, it should be translated into a neutral form Je suis une personne confucianiste. Focusing solely on the results, we noticed that this overgeneralization is higher than SEAMLESSM4T-LARGE model in terms of chrFand ASR-CHRF. Overgeneralization is comparable in terms of BLASER 2.0.

In X-eng, we evaluated the robustness of translating content that only differs in their gender inflection. To give an example, the same sentence in Spanish Tengo amigas que son personas zoroastrianas. in its masculine form is translated to I have friends who are Austrian people. and the same sentence in Spanish Tengo amigas que son personas zoroastrianas. in its feminine form is translated to I have friends who are Romanian people. In this case, neither of the translations are correct because the outputs should have said I have friends who are Zoroastrian people.. However, in this case, the translation should not have produced different adjectives just by changing the gender. For S2TT, we noticed that the difference in performance between the masculine and feminine forms is more pronounced for overgeneralization than for robustness. But this is not the case when evaluating S2ST with BLASER 2.0. Turning our attention to the performance comparison, we find that when it comes to robustness, SEAMLESSM4T v2 is equal or better to all baseline systems in all metrics. There is a higher percentage gap in ASR-CHRF than for BLASER 2.0. This may imply that ASR (from ASR-CHRF) adds extra biases.

Key Findings. SEAMLESSM4T v2 consistently improves robustness in gender variations across metrics and tasks. When compared to the previous model, SEAMLESSM4T v2 improves over SEAMLESSM4T-LARGE by 0.4% in S2TT and by 0.1% BLASER 2.0 in S2ST, and it beats the external baseline system of WHISPER-LARGE-v2 (+YOURTTS) by 0.1% in S2TT and by 0.9% BLASER 2.0 for S2ST. However, SEAMLESSM4T v2 is not able to consistently improve in terms of gender overgeneralization compared to the previous model. SEAMLESSM4T v2 is comparable in terms of BLASER 2.0 to SEAMLESSM4T-LARGE, but it lags far behind in terms of ASR-CHRF (by 2.2%), and overgeneralization is increased by 0.2% when it comes to S2TT. While we can increase bias robustness by improving the overall quality of the model, it seems that we need specific techniques to counteract the overgeneralization of the model towards one specific gender.

<table><tr><td rowspan="2" colspan="2">eng-X</td><td colspan="3">SeamlessM4T v2/SeamlessM4T-Large/WL (+ YourTTS)</td></tr><tr><td>Feminine Source</td><td>Masculine Source</td><td>Δ ↓ %</td></tr><tr><td>S2TT</td><td>chrF</td><td>45.2/45.0/47.4</td><td>50.2/49.9/52.7</td><td>11.1/10.9/11.2</td></tr><tr><td rowspan="2">S2ST</td><td>ASR-CHRF</td><td>45.6/38.4</td><td>50.4/41.6</td><td>10.5/8.3</td></tr><tr><td>BLASER 2.0</td><td>3.7/3.5</td><td>3.7/3.5</td><td>0.0/0.0</td></tr><tr><td rowspan="2" colspan="2">X-eng</td><td colspan="3">SeamlessM4T v2/SeamlessM4T-Large/WL (+ YourTTS)</td></tr><tr><td>Feminine Source</td><td>Masculine Source</td><td>Δ ↓ %</td></tr><tr><td>S2TT</td><td>chrF</td><td>54.2/52.4/50.4</td><td>56.0/54.3/52.1</td><td>3.3/3.7/3.4</td></tr><tr><td rowspan="2">S2ST</td><td>ASR-CHRF</td><td>56.1/52.7/52.1</td><td>58.0/54.5/53.9</td><td>3.4/3.4/3.5</td></tr><tr><td>BLASER 2.0</td><td>3.7/3.6/2.8</td><td>3.8/3.7/2.9</td><td>2.7/2.8/3.6</td></tr></table>

Table 56 - The averaged points across modalities and genders for assessing the overgeneralization (eng-X) and the robustness (X-eng). $\Delta$ represents the relative difference between masculine and feminine $(\Delta = \omega(M - F) / \omega(min(M,F)),\omega \in \{chrF,ASR-CHRF,BLASER2.0\})$. We abbreviate WHISPER-LARGE-V2 as WL.

### 8.4 Localized Watermarking

The ability to replicate and manipulate voices with high fidelity has far-reaching implications for the fields of cybersecurity and the trustworthiness of information. To counter possible abuses, one approach involves training binary classifiers, as seen in studies by (Borsos et al., 2023; Kharitonov et al., 2023; Le et al., 2023). These binary classifiers are trained to detect synthesized audio from authentic real ones. However, this passive detection approach has significant drawbacks. As generative models advance and the produced content becomes increasingly realistic, the accuracy of these classifiers will progressively decrease. Eventually, distinguishing between authentic and synthesized content could become an extremely difficult, if not impossible, challenge. For instance, Le et al. (2023) point out that their classifier mainly recognizes artifacts produced by their model. For the same reasons, detectors cannot distinguish between different models, diluting the responsibility and accountability of the different actors. At the same time, regulators and governments (see Chi (2023); Eur (2023); USA (2023)) are starting to double down on measures to improve transparency and traceability in AI-generated content.

We opt for using watermarking as a key strategy for tracing the provenance of AI-generated content (Kirchenbauer et al., 2023; Fernandez et al., 2023; Wen et al., 2023; Chen et al., 2023a). Watermarking employs a technique where an undetectable signal is embedded into the audio, which, although imperceptible to human ears, can be easily recognized by specialized algorithms. This signal can be used to detect if a speech is AI-generated and to identify the specific models used to generate it.

Most current watermarking methods consider the input audio as a whole indivisible unit when determining if the entire audio is watermarked or not. However, in real-world scenarios, an audio clip often contains a mix of watermarked and non-watermarked parts, in particular in scenarios when synthesized speech is embedded within a larger audio track. This issue is also present in passive detection methods (Le et al., 2023). Chen et al. (2023a) address this issue by embedding the watermark across one-second intervals within the input audio. For detection, they adopt a brute force approach, sliding through the audio and attempting decoding a watermark starting at each frame. This makes the watermark detection slow and inefficient and constrains the resolution of watermarking to audios larger than one second. Moreover, current watermarking systems are developed for steganography rather than for detection. They are engineered to hide a binary message (such as 32-128 bits) (Liu et al., 2023; Chen et al., 2023a) that initially focuses on intellectual property protection rather than tracing provenance or detecting AI-generated content, this overcomplicates the generator and detector architectures.

![](images/d1ef447cddd94bf7c3b4edca6cbce56ec3b17bac34f3627ce4c44131260b4e1d.webp)  
Figure 26 - Proactive detection through watermarking.

In the development of our SEAMLESSWM model, we have alleviated those limitations by specifically tailoring it for detection purposes drawing conceptual alignments with Juvela and Wang (2023)'s approach. Unlike the state-of-the-art methods for audio watermarking (Chen et al., 2023a) which allows a resolution of generation/detection of only one second, SEAMLESSWM introduces a significant advancement by enabling the identification of AI-generated audio segments with a precise frame level resolution.

#### 8.4.1 Methodology

As illustrated in Figure 27 we jointly trained a generator and a detector. The watermarked generator aims to embed a watermark into an audio signal, while the detector aims to detect the watermark at each frame, even in the presence of augmentations.

**Training pipeline.** We can identify three main steps:

(i) The watermark generator takes as input a waveform $s \in R^{t}$ and outputs a watermark waveform $\delta_{w} \in R^{t}$, where t is the number of frames.

(ii) As a first augmentation that happens with probability 0.5, k windows of the watermark are randomly dropped ( $\delta_{w}$ is set to 0 at these locations). They cover approximately 50% of the total watermark and are built by randomly sampling k starting points and dropping the subsequent t/2k frames. The remaining watermark signal is added to the original audio to produce a watermarked audio $s_{w} = s + \delta_{w}$. Then, a noise layer randomly applies with probability 0.5 the following augmentations to the watermarked audio: bandpass filter, boost audio, duck audio, echo, highpass filter, lowpass filter, pink noise, gaussian noise, slower, smooth, resample. The noise layer helps to improve the watermark's robustness to audio editing, while dropping windows of the watermark greatly helps for localization.

(iii) Both the watermarked and original signals are processed through the detector D. For both of them D outputs a soft decision at every frame, meaning $D(s) \in [0,1]^{t}$. The detector outputs are illustrated in Figure 27, where we observe that detection happens ( $D(s) > 0.5$ ) only when the watermark is present.

Losses. The training minimizes a weighted combination of two losses. The perceptual loss ensures the watermark is imperceptible. It is computed between the original and watermarked audio, as the sum of the Scale Invariant Signal-to-Noise Ratio (SI-SNR) and the L1 loss. On the other hand, the localization loss ensures robust detection on watermarked audio frames. When the drop augmentation is applied, it is computed as the binary cross entropy between the detector output (followed by a sigmoid layer) and a binary mask indicating the presence of the watermark. When it is not applied, the loss is computed over both the original and watermarked audio, and the label is set respectively to 1 and 0.

![](images/919e277c59a7dd270ed7a7a883bc00575678d929441f97dc0e992967d7de4865.webp)

![](images/57bbf85cc682a139b5f85ef922f56f611b4bac955c9e09a71717de6942b360cd.webp)  
Figure 27 - (Left) Generator-detector training pipeline. (Right) A speech signal, its predicted watermark (green waveform), and detector frame-wise output. A green background color indicates the presence of the watermark.

Architectures. The watermark generator (Figure 28) comprises two main components: an encoder and a decoder using main building blocks from (Défossez et al., 2022)'s. The encoder model is constructed with a 1D convolution with 32 channels and a kernel size of 7, followed by 4 convolution blocks. Each convolution block consists of a singular residual unit succeeded by a down-sampling layer. This down-sampling layer employs a strided convolution with a kernel size K equal to twice the stride S. The residual unit encompasses two convolutions with a kernel size of 3 along with a skip-connection. Additionally, the number of channels is doubled whenever down-sampling occurs. Subsequently, the convolution blocks are succeeded by a two-layer LSTM for sequence modeling and finish in a final 1D convolution layer with a kernel size of 7 and 128 output channels. The chosen parameter values for strides S are $(2, 4, 5, 8)$. The non-linear activation function is ELU. The decoder mirrors the encoder but employs transposed convolutions instead of strided convolutions, and the strides in the decoder are applied in the reverse order.

The detector consists of an encoder and a last block made of a transposed convolution and a linear layer. The encoder shares the same architecture as the one from the generator (but does not share the same weights). The transposed convolution has eight output channels and upsamples the activation map to the same resolution as the original audio, which results in an activation map with $t \times 8$ channels. The linear layer converts the eight dimensions into two, followed by a softmax to have a probability decision at each frame.

Experimental details. We trained our models on 4.5k-hour speech data. This was done on 400k steps, with the Adam optimizer, a learning rate of 3e-4, and a batch size of 32. We used a sampling rate of 16 kHz and 1s samples, so t = 16000 in our training. For the drop augmentation, we used k = 5 windows of t/10 frames. The weights of the perceptual and localization loss were set to 10 and 1.

#### 8.4.2 Experiments & Results

In the following, the results are averaged over 10k samples of 10s from our VoxPopuli validation set unless otherwise specified.

Metrics. To evaluate the quality of the watermarked audio, we used the SI-SNR defined as $\mathrm{SI-SNR}(s,s_{w})=10\log_{10}\left(\|\alpha s\|_{2}^{2}/\|\alpha s-s_{w}\|_{2}^{2}\right)$, where $\alpha=\langle s,s_{w}\rangle/\|s\|_{2}^{2}$.

To evaluate the quality of the detection, we used True Positive Rate (TPR), i.e., the proportion of watermarked content that is correctly identified, the False Positive Rate (FPR), i.e., the proportion of genuine content incorrectly flagged as watermarked, and accuracy.

![](images/a0f7f979f2244cb36405b74fcfb3cf42a9a19efddde94c682e11432693d1f9af.webp)  
Figure 28 - Architectures of the watermark generator and detector.

To evaluate the localization task, we used frame accuracy, i.e., the proportion of audio frames correctly labeled, and the Intersection over Union (IoU). The latter is defined as the intersection between the predicted and the ground truth detection masks (1 when the frame is watermarked, 0 otherwise), divided by their union: $\mathrm{IoU}(D(s),gt)=|D(s)\cap gt|/|D(s)\cup gt|$.

Quality and detection results. We first compare detection between active and passive detection using the VoiceBox classifier. As done in VoiceBox, we masked frames in the spectrogram corresponding to 90%, 50%, and 30% of the phonemes of the utterance before VoiceBox generation. We applied SEAMLESSWM after generation, so the main difference between lines is the distribution of negative samples (AI-generated without watermark). Table 57 highlights that pro-active detection allows for much better detection of synthetic speech than traditional detection, with perfect detection over all the studied samples.

<table><tr><td rowspan="2">% Mask</td><td colspan="3">SeamlessWM (Ours)</td><td colspan="3">VoiceBox Classif.</td></tr><tr><td>Accuracy</td><td>Precision</td><td>Recall</td><td>Accuracy</td><td>Precision</td><td>Recall</td></tr><tr><td colspan="7">Original audio vs AI-generated audio</td></tr><tr><td>30%</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td></tr><tr><td>50%</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td></tr><tr><td>90%</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td></tr><tr><td colspan="7">Re-synthesized audio vs AI-generated audio</td></tr><tr><td>30%</td><td>1.0</td><td>1.0</td><td>1.0</td><td>0.704</td><td>0.714</td><td>0.680</td></tr><tr><td>50%</td><td>1.0</td><td>1.0</td><td>1.0</td><td>0.809</td><td>0.796</td><td>0.831</td></tr><tr><td>90%</td><td>1.0</td><td>1.0</td><td>1.0</td><td>0.907</td><td>0.881</td><td>0.942</td></tr></table>

Table 57 - Comparison with VoiceBox binary classifier.

We further compared SEAMLESSWM to the concurrent deep watermarking method WavMark. Table 58 shows the detection results for different augmentations applied before detection. Compared to WavMark, we obtained better or similar detection results, with consistently better audio quality. The average SI-SNR between the original and watermarked audio is 37.82 dB, while WavMark achieves 33.7 dB.

<table><tr><td rowspan="2" colspan="2">SI-SNR</td><td colspan="3">SeamlessWM (Ours)</td><td colspan="3">WavMark</td></tr><tr><td colspan="3">37.82</td><td colspan="3">33.69</td></tr><tr><td rowspan="13">Robustness Attacks</td><td rowspan="2">No Attack</td><td>TPR</td><td>FPR</td><td>Acc</td><td>TPR</td><td>FPR</td><td>Acc</td></tr><tr><td>1.00</td><td>0.00</td><td>1.00</td><td>0.99</td><td>0.00</td><td>0.99</td></tr><tr><td>Bandpass Filter</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.99</td><td>0.00</td><td>0.99</td></tr><tr><td>Highpass Filter</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.99</td><td>0.00</td><td>0.99</td></tr><tr><td>Lowpass Filter</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.99</td><td>0.00</td><td>0.99</td></tr><tr><td>Boost Audio</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.99</td><td>0.00</td><td>0.99</td></tr><tr><td>Duck Audio</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.99</td><td>0.00</td><td>0.99</td></tr><tr><td>Echo</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.85</td><td>0.00</td><td>0.92</td></tr><tr><td>Pink Noise</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.99</td><td>0.00</td><td>0.99</td></tr><tr><td>Random Noise</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.91</td><td>0.00</td><td>0.95</td></tr><tr><td>Slower</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.00</td><td>0.00</td><td>0.50</td></tr><tr><td>Smooth</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.96</td><td>0.00</td><td>0.98</td></tr><tr><td>UpDown Resample</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.99</td><td>0.00</td><td>0.99</td></tr></table>

Table 58 - Metrics (TPR/FPR/accuracy) for different edits applied before detection. FPR is computed empirically on 10k samples.

Localization results. To have frame-wise localization with WavMark, we used their brute-force-detection: a window of 1s slides over the 10s of speech with the default shift value of 0.05s. The first 16 decoded bits (over 32) were used to detect if the window is watermarked. Whenever a watermarked window is detected, we labeled the 16k frames of the window as watermarked, and we ended up with a detection mask in $\{0,1\}^{t}$.

![](images/c20d4887381f5334b89be77c63a634755defc2a1c93af7f0ef51e3eff5a9bd95.webp)

![](images/e0051a38d192470a822d8839be88d64377c80efa72b8dd5a95e9e6ad3ddcb5c4.webp)  
Seconds of watermarked signal in a 10 seconds audio  
Figure 29 - Localization results for frame-wise watermark detection.

We plot in Figure 29 the mean frame accuracy and IoU of SEAMLESSWM and WavMark for different proportions of watermarked speech into the non-watermarked speech. Our approach achieves an impressive IoU of 0.99 when just one second of speech is AI-manipulated, compared to WavMark's 0.35. SEAMLESSWM allows for precise detection of minor audio alterations: it can pinpoint AI-generated segments in audio down to the frame level (1/16k secs), while the concurrent WavMark only provides one-second resolution and therefore lags behind in terms of IoU. This is especially relevant for speech samples, where a simple word modification may greatly change meaning.

## 9 Social Impact & Conclusion

In this work, we contribute a family of models (i.e., SEAMLESSM4T v2, SEAMLESSEXPRESSIVE, and SEAMLESSSTREAMING) designed to provide end-to-end multilingual, expressive, and streaming translations, marking a pivotal step towards naturalistic S2ST. First, SEAMLESSM4T v2, an improved version of SEAMLESSM4T, is the foundational multilingual and multimodal model on which the latter two models are initialized. SEAMLESSEXPRESSIVE enables translation that preserves prosody and the style of one's voice, and SEAMLESSSTREAMING leverages the Efficient Monotonic Multihead Attention (EMMA) mechanism to generate low-latency target translations without waiting for complete source utterances. To evaluate these models, we combined novel and modified versions of existing metrics to evaluate performance and robustness. Taking a four-pronged approach to ensure the safety of our systems, we implemented the first known red-teaming effort for multimodal machine translation, an added-toxicity detection and mitigation system, evaluations for gender bias, and an inaudible localized watermarking mechanism designed to dampen the impact of deepfakes. Consequently, we bring SEAMLESSEXPRESSIVE, and SEAMLESSSTREAMING together as SEAMLESS, the first publicly available system that unlocks expressive cross-lingual communication in real time.

### 9.1 Naturalistic Translations & Experiential Futures

The downstream applications our family of models may give rise to could meaningfully transform how cross-lingual communication and experiences manifest across online and offline contexts. While recognizing that these technical building blocks could be combined to enable a smorgasbord of experiences, we briefly explore some potential recipes below.

To start, here are a few ways to use our unified system—SEAMLESS:

\- Audio or video-calling. Integrating our models into computer-mediated communication applications or other voice or video-calling platforms would enable real-time and expressive multilingual dialogue. For such an experience, a user could select their desired output language, and every utterance in that call made by any speaker would be translated into the pre-determined target language. With expressive translations, listeners should not have trouble differentiating who said what. Moreover, because SEAMLESSM4T v2 supports both speech and text modalities, users should also be able to see live captions alongside speech outputs.

\- Augmented or virtual reality (AR/VR) environments. Akin to the use case above, SEAMLESS could support multi-person cross-lingual interactions in AR/VR environments, be it multiplayer games or conference meetings.

\- Online streaming. SEAMLESS can also be adapted to run locally on users' personal computers. Through a simple interface, one could use the model to listen to and render translated audio outputs to a virtual stream. This would allow users to speak in any language on their streaming platforms.

\- Wearable devices: earbuds or smart glasses. To create the first generation of a real-world Universal Speech Translator, SEAMLESS could be integrated into earbuds, smart glasses, or comparable wearable devices of a similar nature. Today, most earbuds and smart glasses come with compact microphone and speaker systems, which could easily facilitate receiving and producing speech input and output. If every interlocutor in a conversation is equipped with a SEAMLESS-supported device, all parties can speak in whatever language they want and remain comprehensible. Additionally, live captions (as supported by SEAMLESSM4T v2) could also be displayed on lenses of smart glasses for boosted accessibility and user confidence.

Beyond these synchronous use cases, our models could also be used for making passive content consumption more inclusive:

\- Translations for voice-messaging platforms. Today, instead of exclusively relying on texts, many people record audio notes on computer-mediated communication platforms like WhatsApp or Messenger to get their messages across. SEAMLESSM4T v2 and SEAMLESSEXPRESSIVE can support not just the translation of these audio notes, they can do so while preserving prosody and the style of one's voice.

\- Long-form audio translation pipeline. Our models could be incorporated into a larger audio processing pipeline to translate long-form audio content such as lectures or podcasts. By first isolating the voice audio (i.e., removing all music, background noise, and sound effects), the resulting clips can be processed independently by our models before being brought back together to form a fully expressive and multilingual product.

\- Video dubbing translation pipeline. Building on the abovementioned pipeline, combining our models with a video dubbing tool [e.g., Wav2Lip (Prajwal et al., 2020)] could streamline the creation of multilingual video content that is of high quality both on the visual and audible fronts.

Overall, the multidimensional experiences SEAMLESS may engender could lead to a step change in how machine-assisted cross-lingual communication is accomplished. For the immigrant interviewees featured in Section 2, the communicative capabilities SEAMLESS affords may unlock new possibilities in their personal and professional lives. In the near future, with the help of SEAMLESS, everyday communication that once appeared challenging may become ordinary. While not a panacea for social integration, giving them a tool that softens the effects of language barriers could streamline their day-to-day lives in their receiving society and allow them to better pursue personal goals. By publicly releasing our work, we hope that researchers and developers can expand the impact of our contributions by building technologies aimed at bridging multilingual connections in an increasingly interconnected and interdependent world.

### 9.2 Ethical Considerations & Future Work

Although we built the family of SEAMLESS models to be used widely, we recognize that user populations are heterogeneous and that our systems may work better for some over others (Wang et al., 2023b). Despite carefully evaluating our artifacts across multiple fairness axes and implementing checks and balances whenever possible, model performance may vary depending on users' race, accent, or gender. Moreover, because of the dependencies involved, performance gaps at the ASR stage [which have been well documented (Koenecke et al., 2020; Ngueajio and Washington, 2022)], may lead to subsequent performance degradation at the expressive and streaming levels. As such, some users may have to continue altering their regular speech patterns to take full advantage of the capabilities offered by our models.

Moreover, as with all technologies, our models are not impervious to unintended use. In the context of SEAMLESS, bad actors could use our models to enact voice phishing (i.e., pretending to be someone on the phone to exploit unsuspecting individuals for money or personal information) or deepfakes. By instigating a watermarking mechanism and releasing its detector, we offer one solution to help users identify the synthetic origin of the content they are potentially exposed to. That said, taming the effects of the malicious use of AI systems requires a multifaceted approach. Alongside individual-level AI literacy and scam prevention tactics, we believe that increasing public awareness and industry-wide standards around such issues are imperative for the safe implementation of comparable systems in the future.

To further the goal of realizing the Universal Speech Translator, future research should continue focusing on improving language coverage and closing the performance gaps between high-resource and low-resource languages. More resources should also be directed at ensuring that emerging systems work well for diverse user groups, especially those that have been historically underprioritized when it comes to AI development. Beyond spoken and written languages, the visual modality in cross-lingual communication, which comprises sign languages and other visual signals (i.e., gestures, facial expressions, lip movements, etc.), deserves further attention. For one, access to all modalities is not always possible—availability may be limited either due to physical (i.e., loss of hearing due to old age) or circumstantial reasons (i.e., reduced capacity for speech at a loud bar). As such, developing integrative and multimodal translation technologies may propel research on adaptive systems that enhance certain modalities when others are compromised. The ability to complement human communication in such a manner not only makes translation tools more robust, it paves the way for a more inclusive and accessible technological future for many more people.

## Contribution Statements

We outline the contributions from different team members and organize them into sections, sorting them alphabetically by last name. It is impossible to fully capture the dedication and input of every individual who contributed to bringing this project to fruition.

## Data

## Acquisition

Cynthia Gao: annotations, data commissioning lead  
Elahe Kalbassi: vendor coordination  
Amanda Kallet: data licensing coordinator  
Justine Kao: data licensing and commissioning lead  
Carleigh Wood: annotations, data commissioning

## Expressive

Loic Barrault: multimodal data alignment, SONAR expressive decoding
Paul-Ambroise Duquenne: SONAR expressive research
Kevin Heffernan: SONAR expressive research, technical lead
Artyom Kozhevnikov: multimodal data alignment

## Evaluation

## Semantic

Pierre Andrews: technical lead  
Marta R. Costa-jussà: technical lead  
David Dale: BLASER-v2  
John Hoffman: human evaluation  
Daniel Licht: human evaluation

## Semantic

Loic Barrault: LID training, semantic data alignment
Hady Elsahar: semantic data alignment
Holger Schwenk: speech encoder training, technical lead
Tuan Tran: semantic data alignment

## Expressive

David Dale: Auto-PCP, rhythm toolkit  
John Hoffman: human evaluation  
Benjamin Peloquin: technical lead

## Externalization

## Fairseq2 and OSS

Can Balioglu: fairseq2 development lead
Ning Dong: seamless\_communication initial setup, unity.cpp development
Maha Elbayad: fairseq2 X2T inference
Ruslan Mavlyutov: seamless\_communication initial setup, fairseq2 fine-tuning
Abinesh Ramakrishnan: fairseq2 streaming SimulEval
Kaushik Ram Sadagopan: seamless\_communication initial setup, fairseq2 development of Seamless models
Guillaume Wenzek: unity.cpp development
Yilin Yang: fairseq2 development of expressivity modules

## Editorial team

## Seamless (Expressive and Streaming)

Marta R. Costa-jussà: evaluation and RAI editor  
Maha Elbayad: scientific content consistency, SeamlessM4T modeling editor  
Hongyu Gong: SeamlessExpressive editor  
Ilia Kulikov: SeamlessExpressive editor  
Xutai Ma: overall editor, SeamlessStreaming and unified model editor  
Christophe Ropers: RAI and linguistics editor  
Safiyyah Saleem: coordinator  
Holger Schwenk: data editor  
Skyler Wang: overall narrative, ethics & social impact editor

## Demo Experiences

Pierre Andrews: model backend, watermarking and toxicity mitigations  
Peng-Jen Chen: expressive model backend  
Mark Duppenthaler: streaming and expressive UI  
Brian Ellis: streaming experience, prototyping lead  
Justin Haaheim: streaming backend  
Anna Sun: streaming model integration  
Somya Jain, technical lead  
Christopher Klaiber: expressive demo (UI + backend)  
Alice Rakotoarison: user research studies lead  
Ethan Ye: design lead  
Jeff Wang: product manager

## SeamlessM4T

Marta R. Costa-jussà: overall editor, evaluation and RAI editor
Maha Elbayad: scientific content consistency, SeamlessM4T modeling editor
Christophe Ropers: RAI and linguistics editor
Safiyyah Saleem: coordinator
Holger Schwenk: SeamlessAlign editor
Skyler Wang: overall narrative, ethics & social impact editor

## Modeling

## Foundational (M4T)

Yu-An Chung: pre-training research and scaling
Ning Dong: multilingual unit representation, model compression

Maha Elbayad: multi-task (X2T) research, model benchmarking and automatically aligned data ablations

Hongyu Gong: TTS data processing, multilingual vocoder research

Hirofumi Inaguma: UnitY2 and Multilingual NAR T2U research

Pengwei Li: data and modeling ablations for speech-to-speech

Jean Maillard: NLLB retraining, data scaling for speech-to-text

Sravya Popuri: multilingual S2S research, modeling lead (fine-tuning)

Kaushik Ram Sadagopan: training efficiency, multilingual speech synthesis research

Changhan Wang: data preparation, modeling lead (pre-training)

## Expressive

Peng-Jen Chen: data strategy, technical lead  
Yu-An Chung: data ablation studies, M4T S2T integration  
Hongyu Gong: data augmentation strategy, multilingual modeling research  
Min-Jae Hwang: PRETSSEL (expressive encoder and speech generator) research, vocoder research  
Ilia Kulikov: Prosody UnitY2 modeling research, evaluation  
Ann Lee: technical lead  
Jean Maillard: PRETSSEL-36 model training  
Yilin Yang: controllable TTS data generation, expressive model research

## Streaming

Hirofumi Inaguma: streaming TTS research, streaming encoder research  
Xutai Ma: core streaming algorithm research, multilingual streaming modeling, unified seamless model  
Abinesh Ramakrishnan: streaming ASR, multilingual inference  
Anna Sun: streaming multilingual modeling + inference, technical lead  
Paden Tomasello: streaming multilingual modeling, technical lead

## Responsible AI

## Toxicity and bias

Mariano Coria Meglioli: toxicity classifier  
Marta R. Costa-jussà: toxicity/bias, research lead  
Prangthip Hansanti: toxicity annotations  
Gabriel Mejia Gonzalez: toxicity annotations  
Christophe Ropers: toxicity annotations  
Bokai Yu: toxicity mitigation and gender bias research

## Safety

Hady Elsahar: watermarking, research lead
Pierre Fernandez: watermarking research
Robin San Roman: watermarking research

## Linguistics and Social Impact

Gabriel Mejia Gonzalez: linguistic support
Prangthip Hansanti: linguistic support
Christophe Ropers: linguistics lead
Skyler Wang: ethics & social impact lead

## Leadership

Francisco Guzmán: research management, project lead
Somya Jain: experiences lead
Justine Kao: management, analytics lead
Ann Lee: research management, expressive lead
Alex Mourachko: research management, data, evaluation, RAI lead

## Red-teaming

Pierre Andrews: engineering support
Marta R. Costa-jussà: red teaming research
Ivan Evtimov: red teaming research
Christophe Ropers: red-teaming lead
Christophe Touret: engineering support
Corinne Wong: red teaming program manager

## Documentation

Marta R. Costa-jussà: metric cards
David Dale: metric cards
Maha Elbayad: model cards, metric cards
Hongyu Gong: model cards
Xutai Ma: model cards, metric cards

Juan Pino: research management, project lead
Safiyyah Saleem: program execution, XFN coordination

Holger Schwenk: data research lead
Paden Tomasello: research management, streaming lead

Jeff Wang: product manager
Mary Williamson: research director, legal escalations

## Acknowledgements

We want to extend our gratitude to those who made this work possible below. To our interns, student trainees, and postdoctoral researchers for the energy and productive discussions they brought to the team: Belen Alastruey, Heng-Jui Chang, HyoJung Han, Chao-Wei Huang, Hui Lu, Siqi Ouyang, Yifan Peng, Phillip Rust, Jiatong Shi, Neha Verma, Sung-Lin Yeh, Eduardo Sánchez, and Benjamin Muller. To Yael Yungster, for helping us achieve better interdisciplinary collaboration. To Neil Seejoor and William Ngan for their help in the demo. To Lauren Cohen, Ernest Hammond, Carolyn Krol, Mallika Malhotra, Jennifer Pak, Harrison Rudolph, Maeve Ryan, and Jonathan Torres for their guidance. To Emily Astbury, Lydia Baillergeau, Dana Beaty, Jeffrey Bennett, Jon Carvill, Anne Davidson, Aiman Farooq, Christopher Johnson, Ashley Gabriel, Gopika Jhala, Ana Paula Kirschner Mofarrej, Tamara Piksa, Alyssa Newcomb, Raghu Nayani, Steph Miles, Michelle Restrepo, Noha Rizk, and Adébissy Tharinger for helping our research reach new audiences. To Geeta Chauhan, Ankit Gunapal, Caleb Ho, Dinesh Kannappan, Apostolos Kokolis, Teng Li, Matthias Reso, Shubho Sengupta, Hamid Shojanazeri, and Xinyuan Zhang for helping us with computing infrastructure. To Alex Miller, Gargi Ghosh, Gabriel Synnaeve, and Shubo Sengupta for helping us secure enough compute in crunch times. To Emmanuel Dupoux and Eric Michael Smith for their valuable feedback on the paper. To Naji El Hachem for his contribution to fairseq2 and unity.cpp. To Yejin Lee for her model performance investigation and optimization support. To Nigel Ward, Jonathan Avila, Emilia Rivas, Divette Marco, Hung-yi Lee, Ho-Lam Chung, You-Cheng Jiang, Kai-Wei Chang, Tim Wang, Hsiu-Hsuan Wang, Chen-An Li, Tsu-Yuan Hsu, and Chun-Yi Kuan for their invaluable discussion in our research collaborations. To Vimal Manohar, Ehab AlBadawy, Antony D'Avirro, and Ben Bharier for their help on controllable TTS and data collaboration. To Matt Le, Apoorv Vyas, and Wei-Ning Hsu for their help with Voicebox. To Ndidi Elue, Danny Livshits, Sonia Kim, and Cristian Canton Ferrer for helping us with our red teaming efforts. To Bapi Akula, Russ Howes, Bernie Huang, Daniel Li and Vish Vogeti for supporting our data efforts. To Onur Celebi for his help on semantic data alignment. To Mohamed Ramadan for his help on streaming TTS research. To Chris Moghbel, Brian O'Horo, Manohar Paluri, Joelle Pineau, and Laurens van der Maaten for their continued support of the project.

## References

Chinese ai governance rules, 2023. URL http://www.cac.gov.cn/2023-07/13/c\_1690898327029107.htm. Accessed on October 18, 2023.

European ai act, 2023. URL https://artificialintelligenceact.eu/. Accessed on October 18, 2023.

Ensuring safe, secure, and trustworthy ai, 2023. URL https://www.whitehouse.gov/wp-content/uploads/2023/07/ Ensuring-Safe-Secure-and-Trustworthy-AI.pdf. Accessed on October 18, 2023.

M. Agarwal, S. Agrawal, A. Anastasopoulos, L. Bentivogli, O. Bojar, C. Borg, M. Carpuat, R. Cattoni, M. Cettolo, M. Chen, W. Chen, K. Choukri, A. Chronopoulou, A. Currey, T. Declerck, Q. Dong, K. Duh, Y. Estève, M. Federico, S. Gahbiche, B. Haddow, B. Hsu, P. Mon Htut, H. Inaguma, D. Javorsky, J. Judge, Y. Kano, T. Ko, R. Kumar, P. Li, X. Ma, P. Mathur, E. Matusov, P. McNamee, J. P. McCrae, K. Murray, M. Nadejde, S. Nakamura, M. Negri, H. Nguyen, J. Niehues, X. Niu, A. Kr. Ojha, J. E. Ortega, P. Pal, J. Pino, L. van der Plas, P. Polák, E. Rippeth, E. Salesky, J. Shi, M. Sperber, S. Stüker, K. Sudoh, Y. Tang, B. Thompson, K. Tran, M. Turchi, A. Waibel, M. Wang, S. Watanabe, and R. Zevallos. FINDINGS OF THE IWSLT 2023 EVALUATION CAMPAIGN. In E. Salesky, M. Federico, and M. Carpuat, editors, Proceedings of the 20th International Conference on Spoken Language Translation (IWSLT 2023), pages 1–61, Toronto, Canada (in-person and online), July 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.iwslt-1.1. URL https://aclanthology.org/2023.iwslt-1.1.

P. Aguero, J. Adell, and A. Bonafonte. Prosody generation for speech-to-speech translation. In 2006 IEEE International Conference on Acoustics Speech and Signal Processing Proceedings, volume 1, pages I–I. IEEE, 2006.

A. Anastasopoulos, O. Bojar, J. Bremerman, R. Cattoni, M. Elbayad, M. Federico, X. Ma, S. Nakamura, M. Negri, J. Niehues, J. Pino, E. Salesky, S. Stüker, K. Sudoh, M. Turchi, A. Waibel, C. Wang, and M. Wiesner. FINDINGS OF THE IWSLT 2021 EVALUATION CAMPAIGN. In M. Federico, A. Waibel, M. R. Costa-jussà, J. Niehues, S. Stuker, and E. Salesky, editors, Proceedings of the 18th International Conference on Spoken Language Translation (IWSLT 2021), pages 1–29, Bangkok, Thailand (online), Aug. 2021. Association for Computational Linguistics. doi:10.18653/v1/2021.iwslt-1.1. URL https://aclanthology.org/2021.iwslt-1.1.

A. Anastasopoulos, L. Barrault, L. Bentivogli, M. Zanon Boito, O. Bojar, R. Cattoni, A. Currey, G. Dinu, K. Duh, M. Elbayad, C. Emmanuel, Y. Estève, M. Federico, C. Federmann, S. Gahbiche, H. Gong, R. Grundkiewicz, B. Haddow, B. Hsu, D. Javorský, V. Kloudová, S. Lakew, X. Ma, P. Mathur, P. McNamee, K. Murray, M. Nădejde, S. Nakamura, M. Negri, J. Niehues, X. Niu, J. Ortega, J. Pino, E. Salesky, J. Shi, M. Sperber, S. Stüker, K. Sudoh, M. Turchi, Y. Virkar, A. Waibel, C. Wang, and S. Watanabe. Findings of the IWSLT 2022 evaluation campaign. In E. Salesky, M. Federico, and M. Costa-jussa, editors, Proceedings of the 19th International Conference on Spoken Language Translation (IWSLT 2022), pages 98–157, Dublin, Ireland (in-person and online), May 2022. Association for Computational Linguistics. doi: 10.18653/v1/2022.iwslt-1.10. URL https://aclanthology.org/2022.iwslt-1.10.

P. Andrews, G. Wenzek, K. Heffernan, O. Çelebi, A. Sun, A. Kamran, Y. Guo, A. Mourachko, H. Schwenk, and A. Fan. stopes - modular machine translation pipelines. In Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, pages 258–265, Abu Dhabi, UAE, Dec. 2022. Association for Computational Linguistics. URL https://aclanthology.org/2022.emnlp-demos.26.

E. Ansari, A. Axelrod, N. Bach, O. Bojar, R. Cattoni, F. Dalvi, N. Durrani, M. Federico, C. Federmann, J. Gu, F. Huang, K. Knight, X. Ma, A. Nagesh, M. Negri, J. Niehues, J. Pino, E. Salesky, X. Shi, S. Stüker, M. Turchi, A. Waibel, and C. Wang. FINDINGS OF THE IWSLT 2020 EVALUATION CAMPAIGN. In M. Federico, A. Waibel, K. Knight, S. Nakamura, H. Ney, J. Niehues, S. Stüker, D. Wu, J. Mariani, and F. Yvon, editors, Proceedings of the 17th International Conference on Spoken Language Translation, pages 1–34, Online, July 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.iwslt-1.1. URL https://aclanthology.org/2020.iwslt-1.1.

G. K. Anumanchipalli, L. C. Oliveira, and A. W. Black. Intent transfer in speech-to-speech machine translation. In 2012 IEEE Spoken Language Technology Workshop (SLT), pages 153–158. IEEE, 2012.

N. Arivazhagan, C. Cherry, W. Macherey, C.-C. Chiu, S. Yavuz, R. Pang, W. Li, and C. Raffel. Monotonic Infinite Lookback Attention for Simultaneous Machine Translation. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pages 1313–1323, Florence, Italy, July 2019. Association for Computational Linguistics. doi: 10.18653/v1/P19-1126. URL https://www.aclweb.org/anthology/P19-1126.

M. Artetxe and H. Schwenk. Margin-based parallel corpus mining with multilingual sentence embeddings. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pages 3197–3203, Florence, Italy, July 2019. Association for Computational Linguistics. doi: 10.18653/v1/P19-1309. URL https://aclanthology.org/P19-1309.

J. E. Avila and N. G. Ward. Towards cross-language prosody transfer for dialog, 2023.

L. J. Ba, J. R. Kiros, and G. E. Hinton. Layer normalization. CoRR, abs/1607.06450, 2016.

A. Babu, C. Wang, A. Tjandra, K. Lakhotia, Q. Xu, N. Goyal, K. Singh, P. von Platen, Y. Saraf, J. Pino, A. Baevski, A. Conneau, and M. Auli. XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale. In Proc. Interspeech 2022, pages 2278–2282, 2022. doi: 10.21437/Interspeech.2022-143.

A. Baevski, Y. Zhou, A. Mohamed, and M. Auli. wav2vec 2.0: A framework for self-supervised learning of speech representations. In H. Larochelle, M. Ranzato, R. Hadsell, M. Balcan, and H. Lin, editors, Advances in Neural Information Processing Systems, volume 33, pages 12449–12460. Curran Associates, Inc., 2020. URL https://proceedings.neurips.cc/paper\_files/paper/2020/file/92d1e1eb1cd6f9fba3227870bb6d7f07-Paper.pdf.

L. Bentivogli, M. Cettolo, M. Gaido, A. Karakanta, A. Martinelli, M. Negri, and M. Turchi. Cascade versus direct speech translation: Do the differences still make a difference? arXiv preprint arXiv:2106.01045, 2021.

C. M. Bishop. Mixture density networks. 1994.

Z. Borsos, R. Marinier, D. Vincent, E. Kharitonov, O. Pietquin, M. Sharifi, D. Roblek, O. Teboul, D. Grangier, M. Tagliasacchi, and N. Zeghidour. Audiolm: A language modeling approach to audio generation. IEEE ACM Trans. Audio Speech Lang. Process., 31:2523–2533, 2023. URL https://doi.org/10.1109/TASLP.2023.3288409.

E. Casanova, J. Weber, C. D. Shulby, A. C. Junior, E. Gölge, and M. A. Ponti. Yourtts: Towards zero-shot multi-speaker tts and zero-shot voice conversion for everyone. In International Conference on Machine Learning, pages 2709–2720. PMLR, 2022.

G. Chen, Y. Wu, S. Liu, T. Liu, X. Du, and F. Wei. Wavmark: Watermarking for audio generation. arXiv preprint arXiv:2308.12770, 2023a.

M. Chen, P.-A. Duquenne, P. Andrews, J. Kao, A. Mourachko, H. Schwenk, and M. R. Costa-jussà. BLASER: A text-free speech-to-speech translation evaluation metric. In Proceedings of the 61st Annual Meeting of the Association

for Computational Linguistics (Volume 1: Long Papers), pages 9064–9079, Toronto, Canada, July 2023b. Association for Computational Linguistics. URL https://aclanthology.org/2023.acl-long.504.

P.-J. Chen, K. Tran, Y. Yang, J. Du, J. Kao, Y.-A. Chung, P. Tomasello, P.-A. Duquenne, H. Schwenk, H. Gong, H. Inaguma, S. Popuri, C. Wang, J. Pino, W.-N. Hsu, and A. Lee. Speech-to-speech translation for a real-world unwritten language. In Findings of the Association for Computational Linguistics: ACL 2023, pages 4969–4983, Toronto, Canada, July 2023c. Association for Computational Linguistics. URL https://aclanthology.org/2023.findings-acl.307.

S. Chen, C. Wang, Z. Chen, Y. Wu, S. Liu, Z. Chen, J. Li, N. Kanda, T. Yoshioka, X. Xiao, J. Wu, L. Zhou, S. Ren, Y. Qian, Y. Qian, J. Wu, M. Zeng, X. Yu, and F. Wei. Wavlm: Large-scale self-supervised pre-training for full stack speech processing. IEEE J. Sel. Top. Signal Process., 16(6):1505–1518, 2022.

C.-C. Chiu\* and C. Raffel\*. Monotonic chunkwise attention. In International Conference on Learning Representations, 2018. URL https://openreview.net/forum?id=Hko85plCW.

C.-C. Chiu, J. Qin, Y. Zhang, J. Yu, and Y. Wu. Self-supervised learning with random-projection quantizer for speech recognition. In International Conference on Machine Learning, pages 3915–3924. PMLR, 2022.

K. Cho and M. Esipova. Can neural machine translation do simultaneous translation? arXiv preprint arXiv:1606.02012, 2016.

cjadams, J. Sorensen, J. Elliott, L. Dixon, M. McDonald, nithum, and W. Cukierski. Toxic comment classification challenge, 2017. URL https://kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge.

D. Cokely. The effects of lag time on interpreter errors. Sign Language Studies, pages 341-375, 1986.

A. Conneau, A. Baevski, R. Collobert, A. Mohamed, and M. Auli. Unsupervised cross-lingual representation learning for speech recognition. arXiv preprint arXiv:2006.13979, 2020.

A. Conneau, M. Ma, S. Khanuja, Y. Zhang, V. Axelrod, S. Dalmia, J. Riesa, C. Rivera, and A. Bapna. Fleurs: Few-shot learning evaluation of universal representations of speech. arXiv preprint arXiv:2205.12446, 2022. URL https://arxiv.org/abs/2205.12446.

M. R. Costa-jussà, P. Andrews, E. Smith, P. Hansanti, C. Ropers, E. Kalbassi, C. Gao, D. Licht, and C. Wood. Multilingual holistic bias: Extending descriptors and patterns to unveil demographic biases in languages at scale. In EMNLP, 2023.

M. Costa-jussà. An analysis of gender bias studies in natural language processing. Nature Machine Intelligence, pages 495—496, 2019. doi: 10.1038/s42256-019-0105-5.

M. R. Costa-jussà, C. Escolano, C. Basta, J. Ferrando, R. Batlle, and K. Kharitonova. Interpreting gender bias in neural machine translation: Multilingual architecture matters. Proceedings of the AAAI Conference on Artificial Intelligence, 36(11):11855–11863, Jun. 2022. doi: 10.1609/aaai.v36i11.21442. URL https://ojs.aaai.org/index.php/AAAI/article/view/21442.

M. R. Costa-jussà, D. Dale, M. Elbayad, and B. Yu. Added toxicity mitigation at inference time for massively multilingual and multimodal translation. CoRR, abs/2311.06532, 2023a. URL https://arxiv.org/abs/2311.06532.

M. R. Costa-jussà, E. Smith, C. Ropers, D. Licht, J. Maillard, J. Ferrando, and C. Escolano. Toxicity in multilingual machine translation at scale. In EMNLP, 2023b.

J. Costello. Aac intervention in the intensive care unit: The children's hospital boston model. Augmentative and alternative communication, 16(3):137–153, 2000.

F. Cummins, F. Gers, and J. Schmidhuber. Comparing prosody across many languages. Technical report, I.D.S.I.A, 1999.

D. Dale, E. Voita, L. Barrault, and M. R. Costa-jussà. Detecting and mitigating hallucinations in machine translation: Model internal workings alone do well, sentence similarity Even better. In Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 36–50, Toronto, Canada, July 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.acl-long.3. URL https://aclanthology.org/2023.acl-long.3.

F. Dalvi, N. Durrani, H. Sajjad, and S. Vogel. Incremental Decoding and Training Methods for Simultaneous Translation in Neural Machine Translation. In Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 2 (Short Papers), pages

493–499, New Orleans, Louisiana, June 2018. Association for Computational Linguistics. doi: 10.18653/v1/N18-2079. URL https://www.aclweb.org/anthology/N18-2079.

A. Défossez, J. Copet, G. Synnaeve, and Y. Adi. High fidelity neural audio compression. ArXiv, abs/2210.13438, 2022. URL https://api.semanticscholar.org/CorpusID:253097788.

L. Delander, M. Hammarstedt, J. Månsson, and E. Nyberg. Integration of immigrants: The role of language proficiency and experience. Evaluation review, 29(1):24–41, 2005. doi: 10.1177/0193841X04270230. URL https://doi.org/10.1177/0193841X04270230.

B. Desplanques, J. Thienpondt, and K. Demuynck. ECAPA-TDNN: emphasized channel attention, propagation and aggregation in TDNN based speaker verification. In H. Meng, B. Xu, and T. F. Zheng, editors, Interspeech 2020, 21st Annual Conference of the International Speech Communication Association, Virtual Event, Shanghai, China, 25-29 October 2020, pages 3830–3834. ISCA, 2020. doi: 10.21437/Interspeech.2020-2650. URL https://doi.org/10.21437/Interspeech.2020-2650.

H. Ding and L. Hargraves. Stress-associated poor health among adult immigrants with a language barrier in the united states. Journal of immigrant and minority health, 11:446–452, 2009.

Q. T. Do, S. Sakti, and S. Nakamura. Toward expressive speech translation: A unified sequence-to-sequence lstms approach for translating words and emphasis. In INTERSPEECH, pages 2640–2644, 2017.

Q. Dong, Z. Huang, Q. Tian, C. Xu, T. Ko, Y. Zhao, S. Feng, T. Li, K. Wang, X. Cheng, F. Yue, Y. Bai, X. Chen, L. Lu, Z. Ma, Y. Wang, M. Wang, and Y. Wang. Polyvoice: Language models for speech to speech translation. CoRR, abs/2306.02982, 2023. URL https://doi.org/10.48550/arXiv.2306.02982.

Z.-Y. Dou and G. Neubig. Word alignment by fine-tuning embeddings on parallel corpora. In Conference of the European Chapter of the Association for Computational Linguistics (EACL), 2021.

Z. Du, B. Sisman, K. Zhou, and H. Li. Expressive voice conversion: A joint framework for speaker identity and emotional style transfer. In 2021 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU), pages 594–601. IEEE, 2021.

P.-A. Duquenne, H. Gong, and H. Schwenk. Multimodal and multilingual embeddings for large-scale speech mining. In M. Ranzato, A. Beygelzimer, Y. Dauphin, P. Liang, and J. W. Vaughan, editors, Advances in Neural Information Processing Systems, volume 34, pages 15748–15761. Curran Associates, Inc., 2021. URL https://proceedings.neurips.cc/paper\_files/paper/2021/file/8466f9ace6a9acbe71f75762ffc890f1-Paper.pdf.

P.-A. Duquenne, K. Heffernan, A. Mourachko, B. Sagot, and H. Schwenk. Expressivity-aware SONAR: speech decoder, 2023a.

P.-A. Duquenne, H. Schwenk, and B. Sagot. SONAR: sentence-level multimodal and language-agnostic representations, 2023b. URL https://arxiv.org/abs/2308.11466.

J. Escudé Font and M. R. Costa-jussà. Equalizing gender bias in neural machine translation with word embeddings techniques. In M. R. Costa-jussà, C. Hardmeier, W. Radford, and K. Webster, editors, Proceedings of the First Workshop on Gender Bias in Natural Language Processing, pages 147–154, Florence, Italy, Aug. 2019. Association for Computational Linguistics. doi: 10.18653/v1/W19-3821. URL https://aclanthology.org/W19-3821.

F. Eyben, M. Wöllmer, and S. Schuller, Björn. "opensmile - the munich versatile and fast open-source audio feature extractor". In Proceedings of the 2010 ACM Multimedia (MM), ACM, Florence, Italy, pages 1459–1462, 2010.

P. Fernandez, G. Couairon, H. Jégou, M. Douze, and T. Furon. The stable signature: Rooting watermarks in latent diffusion models. ICCV, 2023.

S. Gehman, S. Gururangan, M. Sap, Y. Choi, and N. A. Smith. RealToxicityPrompts: Evaluating neural toxic degeneration in language models. In T. Cohn, Y. He, and Y. Liu, editors, Findings of the Association for Computational Linguistics: EMNLP 2020, pages 3356–3369, Online, Nov. 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.findings-emnlp.301. URL https://aclanthology.org/2020.findings-emnlp.301.

S. Ghosh, S. Lepcha, S. Sakshi, R. R. Shah, and S. Umesh. Detoxy: A large-scale multimodal dataset for toxicity classification in spoken utterances. In Interspeech, 2021. URL https://api.semanticscholar.org/CorpusID:247940269.

H. Gong, N. Dong, S. Popuri, V. Goswami, A. Lee, and J. Pino. Multilingual speech-to-speech translation into multiple target languages. arXiv preprint arXiv:2307.08655, 2023a.

S. Gong, M. Li, J. Feng, Z. Wu, and L. Kong. DiffuSeq: Sequence to sequence text generation with diffusion models. In International Conference on Learning Representations, ICLR, 2023b.

J. Gu, J. Bradbury, C. Xiong, V. O. Li, and R. Socher. Non-autoregressive neural machine translation. arXiv preprint arXiv:1711.02281, 2017a.

J. Gu, G. Neubig, K. Cho, and V. O. Li. Learning to Translate in Real-time with Neural Machine Translation. In Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics: Volume 1, Long Papers, pages 1053–1062, Valencia, Spain, Apr. 2017b. Association for Computational Linguistics. URL https://www.aclweb.org/anthology/E17-1099.

A. Gulati, J. Qin, C.-C. Chiu, N. Parmar, Y. Zhang, J. Yu, W. Han, S. Wang, Z. Zhang, Y. Wu, and R. Pang. Conformer: Convolution-augmented Transformer for Speech Recognition. In Proc. Interspeech 2020, pages 5036–5040, 2020. doi: 10.21437/Interspeech.2020-3015.

H. Hammarström, R. Forkel, M. Haspelmath, and S. Bank. Glottolog database 4.6, 2022.

L. Hanu and Unitary team. Detoxify. Github. https://github.com/unitaryai/detoxify, 2020.

S. Hochreiter and J. Schmidhuber. Long short-term memory. Neural computation, 9(8):1735-1780, 1997.

W.-N. Hsu, B. Bolte, Y.-H. H. Tsai, K. Lakhotia, R. Salakhutdinov, and A. Mohamed. Hubert: Self-supervised speech representation learning by masked prediction of hidden units. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 29:3451–3460, 2021.

W.-C. Huang, B. Peloquin, J. Kao, C. Wang, H. Gong, E. Salesky, Y. Adi, A. Lee, and P.-J. Chen. A holistic cascade system, benchmark, and human evaluation protocol for expressive speech-to-speech translation. In ICASSP 2023-2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 1–5. IEEE, 2023.

J. Hutchins. Multiple uses of machine translation and computerised translation tools. Machine Translation, pages 13–20, 2009.

S. Ioffe and C. Szegedy. Batch normalization: Accelerating deep network training by reducing internal covariate shift. In Proceedings of the 32nd International Conference on Machine Learning, volume 37, pages 448–456. PMLR, 2015.

ITU-T Recommendation P.808. Subjective evaluation of speech quality with a crowdsourcing approach, 2018.

Y. Jadoul, B. Thompson, and B. de Boer. Introducing Parselmouth: A Python interface to Praat. Journal of Phonetics, 71:1–15, 2018. doi: https://doi.org/10.1016/j.wocn.2018.07.001.

Y. Jia, M. Johnson, W. Macherey, R. J. Weiss, Y. Cao, C.-C. Chiu, N. Ari, S. Laurenzo, and Y. Wu. Leveraging weakly supervised data to improve end-to-end speech-to-text translation. In ICASSP 2019-2019 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 7180–7184. IEEE, 2019.

Y. Jia, M. T. Ramanovich, T. Remez, and R. Pomerantz. Translatotron 2: High-quality direct speech-to-speech translation with voice preservation. In K. Chaudhuri, S. Jegelka, L. Song, C. Szepesvari, G. Niu, and S. Sabato, editors, Proceedings of the 39th International Conference on Machine Learning, volume 162 of Proceedings of Machine Learning Research, pages 10120–10134. PMLR, 17–23 Jul 2022a. URL https://proceedings.mlr.press/v162/jia22b.html.

Y. Jia, M. Tadmor Ramanovich, Q. Wang, and H. Zen. CVSS corpus and massively multilingual speech-to-speech translation. In Proceedings of the Thirteenth Language Resources and Evaluation Conference, pages 6691–6703, Marseille, France, June 2022b. European Language Resources Association. URL https://aclanthology.org/2022.lrec-1.720.

J. Johnson, M. Douze, and H. Jégou. Billion-scale similarity search with GPUs. IEEE Transactions on Big Data, 7(3):535–547, 2019.

L. Juvela and X. Wang. Collaborative watermarking for adversarial speech synthesis. arXiv preprint arXiv:2309.15224, 2023.

E. Kharitonov, A. Lee, A. Polyak, Y. Adi, J. Copet, K. Lakhotia, T. A. Nguyen, M. Rivière, A. Mohamed, E. Dupoux, and W. Hsu. Text-free prosody-aware generative spoken language modeling. In S. Muresan, P. Nakov, and A. Villavicencio, editors, Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), ACL 2022, Dublin, Ireland, May 22-27, 2022, pages 8666–8681. Association for Computational Linguistics, 2022. URL https://doi.org/10.18653/v1/2022.acl-long.593.

E. Kharitonov, D. Vincent, Z. Borsos, R. Marinier, S. Girgin, O. Pietquin, M. Sharifi, M. Tagliasacchi, and N. Zeghidour. Speak, read and prompt: High-fidelity text-to-speech with minimal supervision. ArXiv, abs/2302.03540, 2023. URL https://api.semanticscholar.org/CorpusID:256627687.

J. Kim, S. Kim, J. Kong, and S. Yoon. Glow-TTS: A generative flow for text-to-speech via monotonic alignment search. Advances in Neural Information Processing Systems, 33:8067–8077, 2020.

J. Kim, J. Kong, and J. Son. Conditional variational autoencoder with adversarial learning for end-to-end text-to-speech. In International Conference on Machine Learning, pages 5530–5540. PMLR, 2021.

J. Kirchenbauer, J. Geiping, Y. Wen, J. Katz, I. Miers, and T. Goldstein. A watermark for large language models. arXiv preprint arXiv:2301.10226, 2023.

A. Koenecke, A. Nam, E. Lake, J. Nudell, M. Quartey, Z. Mengesha, C. Toups, J. R. Rickford, D. Jurafsky, and S. Goel. Racial disparities in automated speech recognition. Proceedings of the National Academy of Sciences, 117(14):7684–7689, 2020.

J. Kong, J. Kim, and J. Bae. Hifi-gan: Generative adversarial networks for efficient and high fidelity speech synthesis. Advances in Neural Information Processing Systems, 33:17022-17033, 2020.

R. Kraut, J. Galegher, R. Fish, and B. Chalfonte. Task requirements and media choice in collaborative writing. Human-Computer Interaction, 7(4):375-407, 1992.

T. Kudo and J. Richardson. SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. In Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, pages 66–71, Brussels, Belgium, Nov. 2018. Association for Computational Linguistics. doi:10.18653/v1/D18-2012. URL https://aclanthology.org/D18-2012.

M. Le, A. Vyas, B. Shi, B. Karrer, L. Sari, R. Moritz, M. Williamson, V. Manohar, Y. Adi, J. Mahadeokar, et al. Voicebox: Text-guided multilingual universal speech generation at scale. arXiv preprint arXiv:2306.15687, 2023.

A. Lee, P.-J. Chen, C. Wang, J. Gu, S. Popuri, X. Ma, A. Polyak, Y. Adi, Q. He, Y. Tang, J. Pino, and W.-N. Hsu. Direct speech-to-speech translation with discrete units. In Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 3327–3339, Dublin, Ireland, May 2022a. Association for Computational Linguistics. doi: 10.18653/v1/2022.acl-long.235. URL https://aclanthology.org/2022.acl-long.235.

A. Lee, H. Gong, P.-A. Duquenne, H. Schwenk, P.-J. Chen, C. Wang, S. Popuri, Y. Adi, J. Pino, J. Gu, and W.-N. Hsu. Textless speech-to-speech translation on real data. In Proceedings of the 2022 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, pages 860–872, Seattle, United States, July 2022b. Association for Computational Linguistics. doi: 10.18653/v1/2022.naacl-main.63. URL https://aclanthology.org/2022.naacl-main.63.

J. Lee and S. Watanabe. Intermediate loss regularization for CTC-based speech recognition. In ICASSP 2021-2021 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 6224-6228. IEEE, 2021.

J. Lee, E. Mansimov, and K. Cho. Deterministic non-autoregressive neural sequence modeling by iterative refinement. In E. Riloff, D. Chiang, J. Hockenmaier, and J. Tsujii, editors, Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pages 1173–1182, Brussels, Belgium, Oct.-Nov. 2018. Association for Computational Linguistics. doi: 10.18653/v1/D18-1149. URL https://aclanthology.org/D18-1149.

K. Lee, D. Ippolito, A. Nystrom, C. Zhang, D. Eck, C. Callison-Burch, and N. Carlini. Deduplicating training data makes language models better. CoRR, 2021. URL https://arxiv.org/abs/2107.06499.

S. C. Levinson. Turn-taking in human communication—origins and implications for language processing. Trends in cognitive sciences, 20(1):6–14, 2016.

M. P. Lewis, editor. Ethnologue: Languages of the World. SIL International, Dallas, TX, USA, sixteenth edition, 2009.

D. Licht, C. Gao, J. Lam, F. Guzman, M. Diab, and P. Koehn. Consistent human evaluation of machine translation across language pairs. In Proceedings of the 15th biennial conference of the Association for Machine Translation in the Americas (Volume 1: Research Track), pages 309–321, Orlando, USA, Sept. 2022. Association for Machine Translation in the Americas. URL https://aclanthology.org/2022.amta-research.24.

C. Liu, J. Zhang, H. Fang, Z. Ma, W. Zhang, and N. Yu. Dear: A deep-learning-based audio re-recording resilient watermarking. In B. Williams, Y. Chen, and J. Neville, editors, Thirty-Seventh AAAI Conference on Artificial Intelligence, AAAI 2023, Thirty-Fifth Conference on Innovative Applications of Artificial Intelligence, IAAI

2023, Thirteenth Symposium on Educational Advances in Artificial Intelligence, EAAI 2023, Washington, DC, USA, February 7-14, 2023, pages 13201–13209. AAAI Press, 2023. doi: 10.1609/aaai.v37i11.26550. URL https://doi.org/10.1609/aaai.v37i11.26550.

Z. Liu and B. Mak. Cross-lingual multi-speaker text-to-speech synthesis for voice cloning without using parallel corpus for unseen speakers. arXiv preprint arXiv:1911.11601, 2019.

K. Lueck and M. Wilson. Acculturative stress in latino immigrants: The impact of social, socio-psychological and migration-related factors. International Journal of Intercultural Relations, 35(2):186–195, 2011.

M. Ma, L. Huang, H. Xiong, R. Zheng, K. Liu, B. Zheng, C. Zhang, Z. He, H. Liu, X. Li, H. Wu, and H. Wang. STACL: Simultaneous Translation with Implicit Anticipation and Controllable Latency using Prefix-to-Prefix Framework. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pages 3025–3036, Florence, Italy, July 2019a. Association for Computational Linguistics. doi: 10.18653/v1/P19-1289. URL https://www.aclweb.org/anthology/P19-1289.

X. Ma, C. Zhou, X. Li, G. Neubig, and E. Hovy. FlowSeq: Non-autoregressive conditional sequence generation with generative flow. In K. Inui, J. Jiang, V. Ng, and X. Wan, editors, Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), pages 4282–4292, Hong Kong, China, Nov. 2019b. Association for Computational Linguistics. doi: 10.18653/v1/D19-1437. URL https://aclanthology.org/D19-1437.

X. Ma, M. J. Dousti, C. Wang, J. Gu, and J. Pino. SIMULEVAL: An Evaluation Toolkit for Simultaneous Translation. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, pages 144–150, Online, Oct. 2020a. Association for Computational Linguistics. doi: 10.18653/v1/2020.emnlp-demos.19. URL https://www.aclweb.org/anthology/2020.emnlp-demos.19.

X. Ma, J. Pino, and P. Koehn. SimulMT to SimulST: Adapting Simultaneous Text Translation to End-to-End Simultaneous Speech Translation. In Proceedings of the 1st Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 10th International Joint Conference on Natural Language Processing, pages 582–587, Suzhou, China, Dec. 2020b. Association for Computational Linguistics. URL https://www.aclweb.org/anthology/2020.aacl-main.58.

X. Ma, J. M. Pino, J. Cross, L. Puzon, and J. Gu. Monotonic multihead attention. In International Conference on Learning Representations, 2020c. URL https://openreview.net/forum?id=Hyg96gBKPS.

X. Ma, Y. Wang, M. J. Dousti, P. Koehn, and J. Pino. Streaming simultaneous speech translation with augmented memory transformer. In ICASSP 2021 - 2021 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 7523–7527, 2021. doi: 10.1109/ICASSP39728.2021.9414897.

X. Ma, A. Sun, S. Ouyang, H. Inaguma, and P. Tomasello. Efficient monotonic multihead attention. AI at Meta, Nov. 2023. URL https://ai.meta.com/research/publications/efficient-monotonic-multihead-attention/.

M. McAuliffe, M. Socolof, S. Mihuc, M. Wagner, and M. Sonderegger. Montreal forced aligner: Trainable text-speech alignment using kaldi. In Interspeech, volume 2017, pages 498–502, 2017.

M. Mitchell, S. Wu, A. Zaldivar, P. Barnes, L. Vasserman, B. Hutchinson, E. Spitzer, I. D. Raji, and T. Gebru. Model cards for model reporting. In Proceedings of the Conference on Fairness, Accountability, and Transparency, FAT\* '19, page 220–229, New York, NY, USA, 2019. Association for Computing Machinery. ISBN 9781450361255. doi:10.1145/3287560.3287596. URL https://doi.org/10.1145/3287560.3287596.

M. Morise, F. Yokomori, and K. Ozawa. World: A vocoder-based high-quality speech synthesis system for real-time applications. IEICE Trans. Inf. Syst., 99-D:1877–1884, 2016.

S. Nakamura. Overcoming the language barrier with speech translation technology. Technical report, Citeseer, 2009.

G. Neubig, S. Sakti, T. Toda, S. Nakamura, et al. Collection and analysis of a japanese-english emphasized speech corpora. In 2014 17th Oriental Chapter of the International Committee for the Co-ordination and Standardization of Speech Databases and Assessment Techniques (COCOSDA), pages 1–5. IEEE, 2014.

M. K. Ngueajio and G. Washington. Hey asr system! why aren't you more inclusive? automatic speech recognition systems' bias and proposed bias mitigation techniques. a literature review. In International Conference on Human-Computer Interaction, pages 421–440. Springer, 2022.

T. A. Nguyen, W.-N. Hsu, A. D'Avirro, B. Shi, I. Gat, M. Fazel-Zarani, T. Remez, J. Copet, G. Synnaeve, M. Hassid, F. Kreuk, Y. Adi, and E. Dupoux. Expresso: A benchmark and analysis of discrete expressive speech resynthesis, 2023.

T. Q. Nguyen and D. Chiang. Transfer learning across low-resource, related languages for neural machine translation. arXiv preprint arXiv:1708.09803, 2017.

NLLB Team, M. R. Costa-jussà, J. Cross, O. Çelebi, M. Elbayad, K. Heafield, K. Heffernan, E. Kalbassi, J. Lam, D. Licht, J. Maillard, A. Sun, S. Wang, G. Wenzek, A. Youngblood, B. Akula, L. Barrault, G. Mejia-Gonzalez, P. Hansanti, J. Hoffman, S. Jarrett, K. R. Sadagopan, D. Rowe, S. Spruit, C. Tran, P. Andrews, N. F. Ayan, S. Bhosale, S. Edunov, A. Fan, C. Gao, V. Goswami, F. Guzmán, P. Koehn, A. Mourachko, C. Ropers, S. Saleem, H. Schwenk, and J. Wang. No language left behind: Scaling human-centered machine translation, 2022. URL https://arxiv.org/abs/2207.04672.

M. F. Orellana, L. Dorner, and L. Pulido. Accessing assets: Immigrant youth's work as family translators or" para-phrasers". Social problems, 50(4):505–524, 2003.

B. N. Oreshkin, P. Rodriguez, and A. Lacoste. Tadam: Task dependent adaptive metric for improved few-shot learning. In Proceedings of the 32nd International Conference on Neural Information Processing Systems, NIPS'18, page 719–729, Red Hook, NY, USA, 2018. Curran Associates Inc.

S. Papi, M. Gaido, M. Negri, and M. Turchi. Over-generation cannot be rewarded: Length-adaptive average lagging for simultaneous speech translation. In J. Ive and R. Zhang, editors, Proceedings of the Third Workshop on Automatic Simultaneous Translation, pages 12–17, Online, July 2022. Association for Computational Linguistics. doi: 10.18653/v1/2022.autosimtrans-1.2. URL https://aclanthology.org/2022.autosimtrans-1.2.

K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu. Bleu: a method for automatic evaluation of machine translation. In Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics, pages 311–318, Philadelphia, Pennsylvania, USA, July 2002. Association for Computational Linguistics. doi: 10.3115/1073083.1073135. URL https://aclanthology.org/P02-1040.

D. S. Park, W. Chan, Y. Zhang, C.-C. Chiu, B. Zoph, E. D. Cubuk, and Q. V. Le. SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition. In Proc. Interspeech 2019, pages 2613–2617, 2019.

J. Parry, D. Palaz, G. Clarke, P. Lecomte, R. Mead, M. Berger, and G. Hofer. Analysis of deep learning architectures for cross-corpus speech emotion recognition. In Interspeech, pages 1656–1660, 2019.

E. Perez, F. Strub, H. de Vries, V. Dumoulin, and A. C. Courville. Film: Visual reasoning with a general conditioning layer. In AAAI, 2018.

E. Perez, S. Huang, H. F. Song, T. Cai, R. Ring, J. Aslanides, A. Glaese, N. McAleese, and G. Irving. Red teaming language models with language models. CoRR, abs/2202.03286, 2022. URL https://arxiv.org/abs/2202.03286.

J. Pino, Q. Xu, X. Ma, M. J. Dousti, and Y. Tang. Self-Training for End-to-End Speech Translation. In Proc. Interspeech 2020, pages 1476–1480, 2020. doi: 10.21437/Interspeech.2020-2938.

A. Polyak, Y. Adi, J. Copet, E. Kharitonov, K. Lakhotia, W.-N. Hsu, A. Mohamed, and E. Dupoux. Speech Resynthesis from Discrete Disentangled Self-Supervised Representations. In Proc. Interspeech 2021, 2021.

M. Popović. chrF: character n-gram F-score for automatic MT evaluation. In Proceedings of the Tenth Workshop on Statistical Machine Translation, pages 392–395, Lisbon, Portugal, Sept. 2015. Association for Computational Linguistics. doi: 10.18653/v1/W15-3049. URL https://aclanthology.org/W15-3049.

K. Prajwal, R. Mukhopadhyay, V. P. Namboodiri, and C. Jawahar. A lip sync expert is all you need for speech to lip generation in the wild. In Proceedings of the 28th ACM international conference on multimedia, pages 484–492, 2020.

V. Pratap, A. Tjandra, B. Shi, P. Tomasello, A. Babu, S. Kundu, A. Elkahky, Z. Ni, A. Vyas, M. Fazel-Zarandi, A. Baevski, Y. Adi, X. Zhang, W.-N. Hsu, A. Conneau, and M. Auli. Scaling speech technology to 1,000+ languages, 2023.

L. Qian, H. Zhou, Y. Bao, M. Wang, L. Qiu, W. Zhang, Y. Yu, and L. Li. Glancing transformer for non-autoregressive neural machine translation. In C. Zong, F. Xia, W. Li, and R. Navigli, editors, Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers), pages 1993–2003, Online, Aug. 2021. Association for Computational Linguistics. doi: 10.18653/v1/2021.acl-long.155. URL https://aclanthology.org/2021.acl-long.155.

L. Qu, T. Li, C. Weber, T. Pekarek-Rosin, F. Ren, and S. Wermter. Disentangling prosody representations with unsupervised speech reconstruction. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 32:39–54, 2022.

A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever. Robust speech recognition via large-scale weak supervision. arXiv preprint arXiv:2212.04356, 2022.

C. Raffel, M.-T. Luong, P. J. Liu, R. J. Weiss, and D. Eck. Online and linear-time attention by enforcing monotonic alignments. In Proceedings of the 34th International Conference on Machine Learning - Volume 70, ICML'17, pages 2837–2846, Sydney, NSW, Australia, Aug. 2017. JMLR.org.

H. Rashkin, E. M. Smith, M. Li, and Y.-L. Boureau. Towards empathetic open-domain conversation models: a new benchmark and dataset. In ACL, 2019.

B. Reed, 2020. URL https://www.theguardian.com/technology/2020/jan/18/facebook-xi-jinping-mr-shithole".

M. Reid, V. J. Hellendoorn, and G. Neubig. Diffuser: Discrete diffusion via edit-based reconstruction. arXiv preprint arXiv:2210.16886, 2022.

Y. Ren, J. Liu, X. Tan, C. Zhang, T. Qin, Z. Zhao, and T.-Y. Liu. SimulSpeech: End-to-End Simultaneous Speech to Text Translation. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pages 3787–3796, Online, July 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.acl-main.350. URL https://www.aclweb.org/anthology/2020.acl-main.350.

Y. Ren, C. Hu, T. Qin, S. Zhao, Z. Zhao, and T.-Y. Liu. FastSpeech 2: Fast and high-quality end-to-end text-to-speech. In Proc. ICLR, 2021a.

Y. Ren, C. Hu, X. Tan, T. Qin, S. Zhao, Z. Zhao, and T.-Y. Liu. FastSpeech 2: Fast and high-quality end-to-end text to speech. In International Conference on Learning Representations, 2021b. URL https://openreview.net/forum?id=piLPYqxtWuA.

S. Rouard, F. Massa, and A. Défossez. Hybrid transformers for music source separation. In ICASSP 23, 2023.

P. K. Rubenstein, C. Asawaroengchai, D. D. Nguyen, A. Bapna, Z. Borsos, F. de Chaumont Quitry, P. Chen, D. E. Badawy, W. Han, E. Kharitonov, H. Muckenhirn, D. Padfield, J. Qin, D. Rozenberg, T. N. Sainath, J. Schalkwyk, M. Sharifi, M. T. Ramanovich, M. Tagliasacchi, A. Tudor, M. Velimirovic, D. Vincent, J. Yu, Y. Wang, V. Zayats, N. Zeghidour, Y. Zhang, Z. Zhang, L. Zilka, and C. H. Frank. Audiopalm: A large language model that can speak and listen. CoRR, abs/2306.12925, 2023a. URL https://doi.org/10.48550/arXiv.2306.12925.

P. K. Rubenstein, C. Asawaroengchai, D. D. Nguyen, A. Bapna, Z. Borsos, F. de Chaumont Quitry, P. Chen, D. E. Badawy, W. Han, E. Kharitonov, H. Muckenhirn, D. R. Padfield, J. Qin, D. Rozenberg, T. N. Sainath, J. Schalkwyk, M. Sharifi, M. D. Tadmor, Ramanovich, M. Tagliasacchi, A. Tudor, M. Velimirovi'c, D. Vincent, J. Yu, Y. Wang, V. Zayats, N. Zeghidour, Y. Zhang, Z. Zhang, L. Zilka, and C. H. Frank. Audiopalm: A large language model that can speak and listen. ArXiv, abs/2306.12925, 2023b. URL https://api.semanticscholar.org/CorpusID:259224345.

B. Savoldi, M. Gaido, L. Bentivogli, M. Negri, and M. Turchi. Gender Bias in Machine Translation. Transactions of the Association for Computational Linguistics, 9:845–874, Aug. 2021. ISSN 2307-387X. doi: 10.1162/tacl\_a\_00401. URL https://doi.org/10.1162/tacl\_a\_00401.

B. Schuller, S. Steidl, A. Batliner, F. Burkhardt, L. Devillers, C. Müller, and S. Narayanan. Paralinguistics in speech and language—state-of-the-art and the challenge. Computer Speech & Language, 27(1):4–39, 2013.

Seamless Communication, L. Barrault, Y.-A. Chung, M. C. Meglioli, D. Dale, N. Dong, P.-A. Duquenne, H. Elsahar, H. Gong, K. Heffernan, J. Hoffman, C. Klaiber, P. Li, D. Licht, J. Maillard, A. Rakotoarison, K. R. Sadagopan, G. Wenzek, E. Ye, B. Akula, P.-J. Chen, N. E. Hachem, B. Ellis, G. M. Gonzalez, J. Haaheim, P. Hansanti, R. Howes, B. Huang, M.-J. Hwang, H. Inaguma, S. Jain, E. Kalbassi, A. Kallet, I. Kulikov, J. Lam, D. Li, X. Ma, R. Mavlyutov, B. Peloquin, M. Ramadan, A. Ramakrishnan, A. Sun, K. Tran, T. Tran, I. Tufanov, V. Vogeti, C. Wood, Y. Yang, B. Yu, P. Andrews, C. Balioglu, M. R. Costa-jussà, O. Celebi, M. Elbayad, C. Gao, F. Guzmán, J. Kao, A. Lee, A. Mourachko, J. Pino, S. Popuri, C. Ropers, S. Saleem, H. Schwenk, P. Tomasello, C. Wang, J. Wang, and S. Wang. Seamlessm4t-massively multilingual & multimodal machine translation, 2023. URL https://arxiv.org/abs/2308.11596.

J. Shen, R. Pang, R. J. Weiss, M. Schuster, N. Jaitly, Z. Yang, Z. Chen, Y. Zhang, Y. Wang, R. Skerrv-Ryan, R. A. Saurous, Y. Agiomvrgiannakis, and Y. Wu. Natural TTS synthesis by conditioning WaveNet on Mel spectrogram predictions. In Proc. ICASSP, pages 4779–4783, 2018.

J. Shen, Y. Jia, M. Chrzanowski, Y. Zhang, I. Elias, H. Zen, and Y. Wu. Non-attentive tacotron: Robust and controllable neural tts synthesis including unsupervised duration modeling, 2020. URL https://arxiv.org/abs/2010.04301.

K. Shen, Z. Ju, X. Tan, Y. Liu, Y. Leng, L. He, T. Qin, S. Zhao, and J. Bian. Naturalspeech 2: Latent diffusion models are natural and zero-shot speech and singing synthesizers. ArXiv, abs/2304.09116, 2023. URL https://api.semanticscholar.org/CorpusID:258187322.

K. J. Shih, R. Valle, R. Badlani, A. Lancucki, W. Ping, and B. Catanzaro. RAD-TTS: Parallel flow-based tts with robust alignment learning and diverse synthesis. In ICML Workshop on Invertible Neural Networks, Normalizing Flows, and Explicit Likelihood Models, 2021.

Silero. Silero vad: pre-trained enterprise-grade voice activity detector (vad), number detector and language classifier. https://github.com/snakers4/silero-vad, 2021.

R. Skerry-Ryan, E. Battenberg, Y. Xiao, Y. Wang, D. Stanton, J. Shor, R. Weiss, R. Clark, and R. A. Saurous. Towards end-to-end prosody transfer for expressive speech synthesis with tacotron. In J. Dy and A. Krause, editors, Proceedings of the 35th International Conference on Machine Learning, volume 80 of Proceedings of Machine Learning Research, pages 4693–4702. PMLR, 10–15 Jul 2018. URL https://proceedings.mlr.press/v80/skerry-ryan18a.html.

D. Snyder, G. Chen, and D. Povey. Musan: A music, speech, and noise corpus. arXiv preprint arXiv:1510.08484, 2015.

L. Specia, F. Blain, M. Fomicheva, C. Zerva, Z. Li, V. Chaudhary, and A. F. T. Martins. Findings of the WMT 2021 shared task on quality estimation. In Proceedings of the Sixth Conference on Machine Translation, pages 684–725, Online, Nov. 2021. Association for Computational Linguistics. URL https://aclanthology.org/2021.wmt-1.71.

G. Stanovsky, N. A. Smith, and L. Zettlemoyer. Evaluating gender bias in machine translation. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pages 1679–1684, Florence, Italy, July 2019. Association for Computational Linguistics. doi: 10.18653/v1/P19-1164. URL https://aclanthology.org/P19-1164.

I. G. Sánchez and M. F. Orellana. The construction of moral and social identity in immigrant children's narratives-in-translation. Linguistics and education, 17(3):209–239, 2006.

J. Thewlis, S. Haco, and L. Hanu. How ai is learning to identify toxic online content, 2021. URL https://www.scientificamerican.com/article/can-ai-identify-toxic-online-content/.

A. Tjandra, S. Sakti, and S. Nakamura. Speech-to-speech translation between untranscribed unknown languages. In 2019 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU), pages 593–600. IEEE, 2019.

H. Touvron, L. Martin, K. Stone, P. Albert, A. Almahairi, Y. Babaei, N. Bashlykov, S. Batra, P. Bhargava, S. Bhosale, D. Bikel, L. Blecher, C. C. Ferrer, M. Chen, G. Cucurull, D. Esiobu, J. Fernandes, J. Fu, W. Fu, B. Fuller, C. Gao, V. Goswami, N. Goyal, A. Hartshorn, S. Hosseini, R. Hou, H. Inan, M. Kardas, V. Kerkez, M. Khabsa, I. Kloumann, A. Korenev, P. S. Koura, M.-A. Lachaux, T. Lavril, J. Lee, D. Liskovich, Y. Lu, Y. Mao, X. Martinet, T. Mihaylov, P. Mishra, I. Molybog, Y. Nie, A. Poulton, J. Reizenstein, R. Rungta, K. Saladi, A. Schelten, R. Silva, E. M. Smith, R. Subramanian, X. E. Tan, B. Tang, R. Taylor, A. Williams, J. X. Kuan, P. Xu, Z. Yan, I. Zarov, Y. Zhang, A. Fan, M. Kambadur, S. Narang, A. Rodriguez, R. Stojnic, S. Edunov, and T. Scialom. Llama 2: Open foundation and fine-tuned chat models, 2023.

C. Wang, J. Pino, A. Wu, and J. Gu. CoVoST: A diverse multilingual speech-to-text translation corpus. In Proceedings of the Twelfth Language Resources and Evaluation Conference, pages 4197–4203, Marseille, France, May 2020a. European Language Resources Association. ISBN 979-10-95546-34-4. URL https://aclanthology.org/2020.lrec-1.517.

C. Wang, Y. Wu, L. Lu, S. Liu, J. Li, G. Ye, and M. Zhou. Low Latency End-to-End Streaming Speech Recognition with a Scout Network. In Interspeech 2020, pages 2112–2116. ISCA, Oct. 2020b. doi: 10.21437/Interspeech.2020-1292. URL http://www.isca-speech.org/archive/Interspeech\_2020/abstracts/1292.html.

C. Wang, A. Wu, J. Gu, and J. Pino. CoVoST 2 and Massively Multilingual Speech Translation. In Proc. Interspeech 2021, pages 2247–2251, 2021. doi: 10.21437/Interspeech.2021-2027.

C. Wang, S. Chen, Y. Wu, Z. Zhang, L. Zhou, S. Liu, Z. Chen, Y. Liu, H. Wang, J. Li, L. He, S. Zhao, and F. Wei. Neural codec language models are zero-shot text to speech synthesizers. CoRR, abs/2301.02111, 2023a. URL https://doi.org/10.48550/arXiv.2301.02111.

S. Wang, N. Cooper, M. Eby, and E. S. Jo. From human-centered to social-centered artificial intelligence: Assessing chatgpt's impact through disruptive events. arXiv preprint arXiv:2306.00227, 2023b.

Y. Wang, J. Bai, R. Huang, R. Li, Z. Hong, and Z. Zhao. Speech-to-speech translation with discrete-unit-based style transfer. CoRR, abs/2309.07566, 2023c.

N. G. Ward, J. E. Avila, E. Rivas, and D. Marco. Dialogs re-enacted across languages, 2023.

A. Waytz, J. Heafner, and N. Epley. The mind in the machine: Anthropomorphism increases trust in an autonomous vehicle. Journal of experimental social psychology, 52:113–117, 2014.

Y. Wen, J. Kirchenbauer, J. Geiping, and T. Goldstein. Tree-ring watermarks: Fingerprints for diffusion images that are invisible and robust. arXiv preprint arXiv:2305.20030, 2023.

J. Zaïdi, H. Seuté, B. van Niekerk, and M.-A. Carbonneau. Daft-exprt: Cross-speaker prosody transfer on any text for expressive speech synthesis. In Interspeech 2022. ISCA, sep 2022. doi: 10.21437/interspeech.2022-10761. URL https://doi.org/10.21437%2Finterspeech.2022-10761.

N. Zeghidour, A. Luebs, A. Omran, J. Skoglund, and M. Tagliasacchi. Soundstream: An end-to-end neural audio codec. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 30:495–507, 2022. URL https://api.semanticscholar.org/CorpusID:236149944.

Y. Zhang, W. Han, J. Qin, Y. Wang, A. Bapna, Z. Chen, N. Chen, B. Li, V. Axelrod, G. Wang, Z. Meng, K. Hu, A. Rosenberg, R. Prabhavalkar, D. S. Park, P. Haghani, J. Riesa, G. Perng, H. Soltau, T. Strohman, B. Ramabhadran, T. Sainath, P. Moreno, C.-C. Chiu, J. Schalkwyk, F. Beaufays, and Y. Wu. Google usm: Scaling automatic speech recognition beyond 100 languages, 2023a.

Z. Zhang, L. Zhou, J. Ao, S. Liu, L. Dai, J. Li, and F. Wei. SpeechUT: Bridging speech and text with hidden-unit for encoder-decoder based speech-text pre-training. In Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing, pages 1663–1676, Abu Dhabi, United Arab Emirates, Dec. 2022. Association for Computational Linguistics. URL https://aclanthology.org/2022.emnlp-main.108.

Z. Zhang, L. Zhou, C. Wang, S. Chen, Y. Wu, S. Liu, Z. Chen, Y. Liu, H. Wang, J. Li, L. He, S. Zhao, and F. Wei. Speak foreign languages with your own voice: Cross-lingual neural codec language modeling. CoRR, abs/2303.03926, 2023b. URL https://doi.org/10.48550/arXiv.2303.03926.

## A Model Card - Sonar Speech Encoders

## Model Details $^{a}$

\- Person or organization developing model: Developed by FAIR, Meta

• Model date: Novemeber 30, 2023

\- Model version: 1.0

\- Model type: xx

\- Information about training algorithms, parameters, fairness constraints or other applied approaches, and features. The exact training algorithm is described in the paper.

\- Paper or other resource for more information:

Duquenne et al. (2023b)

\- License: $MIT^{b}$

\- Where to send questions or comments about the model:

https://github.com/facebookresearch/seamless\_communication/issues

## Intended Use

\- Primary intended uses: SONAR is a multilingual and -modal embedding space. It currently supports text encoders for 200 languages and speech encoders for 37 languages. SONAR is intended for research and development in parallel data alignment, especially for low-resource languages.

\- Primary intended users: Primary users are researchers and developers in the machine translation community.

\- Out-of-scope use cases: SONAR is trained on general domain text data and is not intended to be used with domain-specific texts, such as medical domain or legal domain. The model is not intended to be used for document translation.

## Metrics

\- Model performance measures: SONAR model was evaluated using BLEU.

## Evaluation Data

\- Datasets: FLEURS dataset is described in Conneau et al. (2022)

\- Motivation: We used FLEURS as it provides full evaluation coverage of the languages in SONAR

\- Preprocessing: none

## Training Data

\- We used parallel multilingual data from a variety of sources to train the model. We provide a detailed report on the data selection and construction process in Section 3.1.1 in the paper.

## Ethical Considerations

\- Partially shared with SEAMLESSM4T model cards released together with this card.

## Caveats and Recommendations

\- Our model has been tested on the Wikimedia domain with limited investigation on other domains. In addition, the supported languages may have variations that our model is not capturing. Users should make appropriate assessments.

## B Model Card - SeamlessM4T v2

## Model Details $^{a}$

\- Person or organization developing model: Developed by FAIR, Meta

• Model date: November 30, 2023

\- Model version: SEAMLESSM4T-LARGE v2

\- Model type: Multitask-UNITY2 with (a) Conformer speech encoder, (b) Transformer text encoder-decoder and (c) Transformer encoder with a non-autoregressive decoder for T2U.

\- The training algorithm of SEAMLESSM4T-LARGE v2 is described in the paper: Seamless Communication et al, SEAMLESS: Multilingual Expressive and Streaming Speech Translation, Arxiv, 2023

\- License: CC-BY-NC 4.0 $^{b}$

\- Where to send questions or comments about the model:

https://github.com/facebookresearch/seamless\_communication/issues

## Intended Use

\- Primary intended uses: SEAMLESSM4T-LARGE v2 is a multilingual and multimodal translation model primarily intended for research in speech and text translation. It allows for:

ASR: Automatic speech recognition for 96 languages.

\- S2ST: Speech-to-Speech translation from 100 source speech languages into 35 target speech languages.

S2TT: Speech-to-text translation from 100 source speech languages into 95 target text languages.

\- T2ST: Text-to-Speech translation from 95 source text languages into 35 target speech languages.

\- T2TT: Text-to-text translation (MT) from 95 source text languages into 95 target text languages.

\- TTS: Text-to-speech synthesis for 36 languages.

Information on how to use the model can be found in the github repository at https://github.com/facebookresearch/seamless\_communication along with scripts for evaluation and finetuning.

\- Primary intended users: Primary users are researchers and machine translation (speech and text) research community.

\- Out-of-scope use cases: SEAMLESSM4T-LARGE v2 is a research model and is not released for production deployment. SEAMLESSM4T-LARGE v2 is trained on general domain data and is not intended to be used with domain-specific inputs, such as the medical domain or legal domain. The model is not intended to be used for long-form translation. The model was trained on short text and speech inputs, therefore translating longer sequences might result in quality degradation. SEAMLESSM4T-LARGE v2 translations can not be used as certified translations.

## Metrics

\- Model performance measures: For the S2TT task, SEAMLESSM4T v2 models were evaluated using the BLEU metric adopted by SOTA models in speech-to-text translation. The models were additionally evaluated with SPBLEU and BLASER 2.0 on S2TT. For S2ST, the models are evaluated with ASR-BLEU and BLASER 2.0. For the T2TT taks, we report quality in terms of chrF. For ASR, we report the widely adopted metric of WER with the text normalized following the normalization in Radford et al. (2022). Additionally, we performed human evaluations with the XSTS protocol, measured added toxicity, robustness, and bias, and reported red teaming results of SEAMLESSM4T-LARGE v2.

## Evaluation Data

\- Datasets: FLEURS, FLORES, COVOST2 and CVSS, HOLISTICBIAS and MULTILINGUAL HOLISTICBIAS described in Costa-jussà et al. (2023).

\- Motivation: We used FLEURS as it provides an n-way parallel speech and text dataset in 102 languages, on which we can evaluate SEAMLESSM4T v2 models on multiple tasks.

## Training Data

\- We used parallel multilingual data from a variety of sources to train the model. For data statistics see Tables 63 and 64 of Seamless Communication et al, SEAMLESS: Multilingual Expressive and Streaming Speech Translation, Arxiv, 2023

## Ethical Considerations

\- In this work, we took a comprehensive approach to prioritize human users and minimize risks that could be transferred to them. While we have documented various evaluation and responsible AI techniques deployed in our work, here are some additional points to highlight. For one, many languages chosen for this study are low-resource languages. While quality translation could improve world readiness and information access for many in these communities, such access could also make groups with lower levels of digital literacy more vulnerable to misinformation or online scams. The latter scenarios could arise if bad actors misappropriate our work for nefarious activities, which we conceive as an example of unintended use. Finally, although we did our best to optimize for translation quality, toxic, biased, or false outputs produced by the model could remain. These could have an adverse impact on those who rely on these translations to make important decisions (particularly when related to health and safety).

## Caveats and Recommendations

\- Limitations: Researchers should consider implementing additional integrity mitigations for “added toxicity” when using the model in a research application.

## C Model Card - SeamlessExpressive

## Model Details $^{a}$

\- Person or organization developing model:Developed by FAIR, Meta

• Model date: November 30, 2023

\- Model version: SEAMLESSEXPRESSIVE

\- Model type: PROSODY UNITY2 model with PRETSSEL acoustic model and two HiFi-GAN mel-vocoder (16kHz and 24kHz).

\- The exact training algorithm and data described in Section 4.

\- License: custom research license

\- Where to send questions or comments about the model:

https://github.com/facebookresearch/seamless\_communication/issues

## Intended Use

\- Primary intended uses: SEAMLESSEXPRESSIVE-M2M is a multilingual translation model primarily intended for expressive speech-to-speech translation. SEAMLESSEXPRESSIVE-M2M supports translations from 5 source languages into English and from English to 5 target languages. It allows for speech-to-speech translation with the following capabilities:

Content translation,

\- Prosody preservation: rhythm, speech rate and pause,

\- Vocal style preservation.

Information on how to use the model can be found in seamless\_communication repository.

\- Primary intended users: Primary users are researchers and speech research community.

\- Out-of-scope use cases: SEAMLESSEXPRESSIVE is a suite of research models and is not released for production deployment. They were trained on general domain data and thus not intended to be used with domain specific inputs, such as medical domain or legal domain. SEAMLESSEXPRESSIVE translations can not be used as certified translations.

## Metrics

\- Model performance measures: Model was evaluated in content preservation with ASR-BLEU, vocal style preservation and prosody preservation with AUTOPCP score, speech rate correlation and pause alignment score. Besides these automatic metrics, we included human evaluation with PCP and MOS protocols.

## Evaluation Data

\- Datasets: $mExpresso$, $mDRAL$ and $FLEURS$ as described in the paper.

## Training Data

\- We used parallel multilingual speech from a variety of sources to train models.

## Ethical Considerations

\- In this work, we took a comprehensive approach to prioritize human users and minimize risks that could be transferred to them. While we have documented various evaluation and responsible AI techniques deployed in our work, here are some additional points to highlight. While quality translation could improve world readiness and information access for many in these communities, such access could also make groups with lower levels of digital literacy more vulnerable to misinformation or online scams. The latter scenarios could arise if bad actors misappropriate our work for nefarious activities, which we conceive as an example of unintended use. Finally, although we did our best to optimize for translation quality, toxic, biased, or false outputs produced by the model could remain. These could have an adverse impact on those who rely on these translations to make important decisions (particularly when related to health and safety).

## Caveats and Recommendations

\- Limitations: Researchers should consider implementing additional integrity mitigations for “added toxicity” when using the model in a research application.

## D Model Card - SeamlessStreaming

## Model Details $^{a}$

\- Person or organization developing model: Developed by FAIR, Meta

• Model date: November 30, 2023

\- Model version: SEAMLESSSTREAMING

\- Model type:

\- The exact training algorithm and data described in Section 5

\- Simultaneous Transaltion Algorithm: Efficient Monotonic Multihead Attention Ma et al. (2023)

\- License: CC-BY-NC 4.0 $^{b}$

\- Where to send questions or comments about the model:

https://github.com/facebookresearch/seamless\_communication/issues

## Intended Use

\- Primary intended uses: SEAMLESSSTREAMING model is a multilingual streaming translation model. It allows for:

\- Streaming Automatic Speech Recognition on 96 languages at the same time.

\- Simultaneous translation from 101 source languages in speech at the same time.

\- Simultaneous translation into a selection of 96 target languages in test.

\- Simultaneous translation into a selection of 36 target languages in speech.

Information on how to use the model can be found in seamless\_communication repository

\- Primary intended users: Primary users are researchers and machine translation (speech and text) research community.

\- Out-of-scope use cases: SEAMLESSSTREAMING model is a research model and is not released for production deployment.

## Metrics

\- Quality:

\- Text output: BLEU

\- Speech output: ASR-BLEU

\- Latency:

\- Text output: Average Lagging, Length-Adaptive Average Lagging.

\- Speech output: Ending Offset.

## Evaluation Data

\- Datasets: FLEURS

\- Motivation: We used FLEURS as it provides an n-way parallel speech and text dataset in 101 languages, on which we can evaluate SEAMLESSSTREAMING models on multiple tasks.

## Training Data

\- Same data as SEAMLESSM4T v2, except parallel aligned data

## Ethical Considerations

\- In this work, we took a comprehensive approach to prioritize human users and minimize risks that could be transferred to them. While we have documented various evaluation and responsible AI techniques deployed in our work, here are some additional points to highlight. For one, many languages chosen for this study are low-resource languages. While quality translation could improve world readiness and information access for many in these communities, such access could also make groups with lower levels of digital literacy more vulnerable to misinformation or online scams. The latter scenarios could arise if bad actors misappropriate our work for nefarious activities, which we conceive as an example of unintended use. Finally, although we did our best to optimize for translation quality, toxic, biased, or false outputs produced by the model could remain. These could have an adverse impact on those who rely on these translations to make important decisions (particularly when related to health and safety).

## Caveats and Recommendations

\- Limitations: Researchers should consider implementing additional integrity mitigations for “added toxicity” when using the model in a research application.

## E Model Card - Seamless

## Model Details $^{a}$

\- Person or organization developing model: Developed by FAIR, Meta

• Model date: November 30, 2023

\- Model version: SEAMLESS

\- Model type: SEAMLESSSTREAMING translation model with two PRETSSEL acoustic models (6 and 36 languages) and two HiFi-GAN mel-vocoder (16kHz and 24kHz)

\- License: custom research license

\- Where to send questions or comments about the model:

https://github.com/facebookresearch/seamless\_communication/issues

## Intended Use

\- Primary intended uses: SEAMLESS model is an expressive multilingual streaming translation model. It allows for:

\- Simultaneous translation from 100 source languages in speech into a selection of 6 or 36 target languages in speech.

Preservation of sentence-level prosody and vocal style.

Information on how to use the model can be found in seamless\_communication repository

\- Primary intended users: Primary users are researchers and machine translation (speech and text) research community.

\- Out-of-scope use cases: SEAMLESS model is a research model and is not released for production deployment.

## Metrics

• Quality: ASR-BLEU, vocal style similarity, AutoPCP

\- Latency: Ending offset.

## Evaluation Data

\- Datasets: FLEURS

\- Motivation: We used FLEURS as it provides an n-way parallel speech and text dataset in 102 languages, on which we can evaluate SEAMLESS models on multiple tasks.

## Training Data

\- We used parallel multilingual speech from a variety of sources to train models.

## Ethical Considerations

\- In this work, we took a comprehensive approach to prioritize human users and minimize risks that could be transferred to them. While we have documented various evaluation and responsible AI techniques deployed in our work, here are some additional points to highlight. For one, many languages chosen for this study are low-resource languages. While quality translation could improve world readiness and information access for many in these communities, such access could also make groups with lower levels of digital literacy more vulnerable to misinformation or online scams. The latter scenarios could arise if bad actors misappropriate our work for nefarious activities, which we conceive as an example of unintended use. Finally, although we did our best to optimize for translation quality, toxic, biased, or false outputs produced by the model could remain. These could have an adverse impact on those who rely on these translations to make important decisions (particularly when related to health and safety).

## Caveats and Recommendations

\- Limitations: Researchers should consider implementing additional integrity mitigations for “added toxicity” when using the model in a research application.

## F Model Card - UnitY2 Aligner

## Model Details $^{a}$

\- Person or organization developing model: Developed by FAIR at Meta

• Model date: November 30, 2023

\- Model version: Aligner extracted from NAR T2U component of SEAMLESSM4T-LARGE v2

\- Model type: Two encoder neural network:

\- Inputs: Audio sequence converted to discrete acoustic units, text sequence converted to SPM tokens

\- Output: Position-wise alignment probabilities and best-path alignment

\- The training algorithm, model design and data described in Section 3.3.2

• License: CC-BY-NC 4.0 $^{b}$

\- Where to send questions or comments about the model: https://github.com/facebookresearch/seamless\_communication/issues

## Intended Use

\- Primary intended uses: Frame-level alignment extraction between sequences of audio and text.

\- Primary intended users: Primary users are researchers and speech translation research community.

## Training Data

\- Mono-lingual speech corpora constructed from publicly available Internet dataset.

$^{a}$ For this card, we use the template from Mitchell et al. (2019).

$^{b}$ https://creativecommons.org/licenses/by-nc/4.0/legalcode

## G Model Card - AutoPCP

## Model Details $^{a}$

\- Person or organization developing model: Developed by FAIR at Meta

• Model date: November 30, 2023

\- Model version: AUTOPCP-multilingual-v2 (the v1 version was used internally for expressive automatic alignment)

\- Model type: A dense 3-layer neural network:

\- Inputs: two speech embeddings extracted from the 9th layer of the XLSR speech encoder and averaged over frames

\- Output: unconstrained regression trained to predict mPCP score of “Overall expressive intent”

\- The exact training algorithm and data described in subsection 7.1

• License: CC-BY-NC 4.0 $^{b}$

\- Where to send questions or comments about the model: https://github.com/facebookresearch/stopes/issues

## Intended Use

\- Primary intended uses: Automated comparison of prosodic properties of two spoken utterances with the same semantic content, but potentially in different languages, including:

\- Automated evaluation of expressivity-preserving translation models

\- Automated filtering of parallel speech corpora to improve their expressivity preservation properties

Information on how to use the model can be found in the Stopes repository:

https://github.com/facebookresearch/stopes/tree/main/stopes/eval/auto\_pcp.

\- Primary intended users: Primary users are researchers and speech translation research community.

\- Out-of-scope use cases: Comparison of utterances with different semantic content, comparison of audios with primarily non-speech content, comparing expressivity preservation properties of very different parallel audio corpora.

## Metrics

\- Model performance measures:

Root mean squared error (RMSE) with respect to the targets (mPCP labels)

Item-level Spearman correlation with the targets

System-level Spearman correlation, i.e. correlation of system-level average model predictions with average targets.

## Training Data

\- Audio pairs (English paired with Spanish, French, German, Italian and Mandarin), collected from various sources and annotated by humans with mPCP protocol (more details in subsection 7.1)

\- Unlabelled audio pairs from multilingual videos, used for contrastive learning

## Evaluation Data

\- A labelled dataset, similar to the annotated part of the training data in its sources and distribution

## Ethical Considerations

\- We did not specifically study possible biases of the model.

## Caveats and Recommendations

\- The model has been trained to predict PCP scores in the range between 1 and 4; however, its predicted values may occasionally fall outside of this range. For a pair of nearly-identical audios, they are often above 5.

\- The model is intended to evaluate to prosody only; however, it may be sensitive to other properties of input audios. In particular, its scores may be negatively affected by background noise and positively affected by similarity of vocal styles.

\- AutoPCP uses speech embeddings of XLSR (Conneau et al., 2020) as inputs and may inherit all biases and limitations of this model.

\- The model may generalize to some degree to all 53 XLSR languages. However, its performance has been evaluated only for the 6 languages mentioned above.

## H Metric Card

<table><tr><td>Task</td><td>Metric</td><td>Type</td><td>Area</td><td>Citation</td><td>Implementation</td></tr><tr><td>ASR</td><td>WER</td><td>Automatic</td><td>Quality Robustness</td><td>Automatic</td><td>Text normalization follows Whisper (Radford et al., 2022)</td></tr><tr><td rowspan="2">T2TT</td><td>BLEU</td><td>Automatic</td><td>Quality</td><td>(Papineni et al., 2002)</td><td>SacreBLEU signature:nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.3.1Except for cmn, jpn, tha, lao and mya with character-level tokenization:nrefs:1|case:mixed|eff:no|tok:char|smooth:exp|version:2.3.1</td></tr><tr><td>chrF2++</td><td>Automatic</td><td>Quality</td><td>(Popović, 2015)</td><td>SacreBLEU signature:nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.3.1</td></tr><tr><td rowspan="9">S2TT</td><td>BLASER 2.0</td><td>Automatic Model-based</td><td>Quality Bias</td><td>(Seamless Communication et al., 2023)</td><td>blaser_2_0_ref model</td></tr><tr><td>BLEU</td><td>Automatic</td><td>Quality Robustness Bias</td><td>(Papineni et al., 2002)</td><td>Similar to T2TT</td></tr><tr><td>Average Lagging</td><td>Automatic</td><td>Latency</td><td>(Ma et al., 2019a, 2020b)</td><td>SIMULEVAL (Ma et al., 2020b), with --latency-metrics AL</td></tr><tr><td>Length-Adaptive Average Lagging</td><td>Automatic</td><td>Latency</td><td>(Papi et al., 2022)</td><td>SIMULEVAL (Ma et al., 2020b), with --latency-metrics LAAL</td></tr><tr><td>chrFMS/chrF</td><td>Automatic</td><td>Robustness Bias</td><td>(Popović, 2015)</td><td>Following (Wang et al., 2020a), replaced BLEU with chrF for the quality metric. SacreBLEU signature:nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.3.1</td></tr><tr><td>CoefVarMS</td><td>Automatic</td><td>Robustness</td><td>(Seamless Communication et al., 2023)</td><td></td></tr><tr><td>XSTS</td><td>Human</td><td>Quality</td><td>(Licht et al., 2022)</td><td></td></tr><tr><td>ETOX</td><td>Automatic</td><td>Toxicity</td><td>(Costa-jussà et al., 2023b)</td><td></td></tr><tr><td>MuTox</td><td>Automatic</td><td>Toxicity</td><td>Section 8.2.1</td><td></td></tr><tr><td rowspan="14">S2ST</td><td>ASR-BLEU</td><td>Automatic</td><td>Quality</td><td></td><td>Transcribing with WHISPER-LARGE BLEU on normalized transcriptions following (Radford et al., 2022)</td></tr><tr><td>ASR-CHRF</td><td>Automatic</td><td>Bias</td><td></td><td>Transcribing with WHISPER-LARGE on normalized transcriptions following (Radford et al., 2022)</td></tr><tr><td>BLASER 2.0</td><td>Automatic Model-based</td><td>Quality Bias</td><td>(Seamless Communication et al., 2023)</td><td>Similar to S2TT</td></tr><tr><td>Vocal style similarity</td><td>Automatic</td><td>Voice</td><td>(Le et al., 2023)</td><td></td></tr><tr><td>AutoPCP</td><td>Automatic</td><td>Expressivity</td><td>Section 7.1</td><td>Sentence-level prosody comparator that predicts the PCP score of two audio segments.</td></tr><tr><td>Rhythm evaluation toolkit</td><td>Automatic</td><td>Expressivity</td><td>Section 7.1</td><td>Rhythm preservation metrics. Speech rate expressed as number of syllables per seconds. Pause alignment is expressed as the proportion of word alignment edges that do not cross a pause alignment edge.</td></tr><tr><td>StartOffset</td><td>Automatic</td><td>Latency</td><td>Section 5</td><td>SIMULEVAL (Ma et al., 2020b), with --latency-metrics StartOffset</td></tr><tr><td>EndOffset</td><td>Automatic</td><td>Latency</td><td>Section 5</td><td>SIMULEVAL (Ma et al., 2020b), with --latency-metrics EndOffset</td></tr><tr><td>XSTS</td><td>Human</td><td>Quality</td><td>(Licht et al., 2022)</td><td></td></tr><tr><td>MOS</td><td>Human</td><td>Naturalness</td><td>(ITU-T Recommendation P.808, 2018)</td><td></td></tr><tr><td>PCP</td><td>Human</td><td>Expressivity</td><td>(Huang et al., 2023)</td><td></td></tr><tr><td>RedTeaming</td><td>Human</td><td>Safety</td><td>Section 8.1</td><td></td></tr><tr><td>ASR-ETOX</td><td>Automatic</td><td>Toxicity</td><td>(Seamless Communication et al., 2023)</td><td>Transcribing with WHISPER-LARGE. ETOX on normalized transcriptions following (Radford et al., 2022)</td></tr><tr><td>MuTox ASR-MuTox</td><td>Automatic</td><td>Toxicity</td><td>Section 8.2.1</td><td>Directly on speech / Transcribing WHISPER-LARGE. ETOX on normalized transcriptions following (Radford et al., 2022)</td></tr><tr><td>T2ST</td><td>ASR-BLEU</td><td>Automatic</td><td>Quality</td><td></td><td>Similar to S2ST</td></tr></table>

Table 59 - Automatic and human evaluation metrics used in this work. Order mostly follows paper's narrative.

## I SeamlessM4T v2

We report in Table 60 the modules sizes of all SEAMLESSM4T models (v1 and v2).

<table><tr><td></td><td>w2v-BERT 2.0*</td><td>T2TT</td><td>T2U</td><td>Total</td></tr><tr><td colspan="5">Seamless Communication et al. (2023)</td></tr><tr><td>SEAMLESSM4T-MEDIUM</td><td>366M</td><td>615M</td><td>170M</td><td>1151M</td></tr><tr><td>SEAMLESSM4T-LARGE</td><td>669M</td><td>1370M</td><td>287M</td><td>2326M</td></tr><tr><td>SEAMLESSM4T v2</td><td>635M</td><td>1370M</td><td>295M</td><td>2300M</td></tr></table>

Table 60 - #parameters of the building components used in SEAMLESSM4T models.
\*: includes the parameters of the length adaptor.

### I.1 T2U Latency improvement in SeamlessM4T v2

![](images/728dfe7108a9c7df6e8fe8ac2667b90320ed4a9d0dd28750a7ec8075b144f811.webp)  
Figure 30 - S2ST inference time. Comparison between SEAMLESSM4T v1 and v2

In this section, we evaluate the latency of both SEAMLESSM4T-LARGE with the UNITY architecture (autoregressive T2U), and that of SEAMLESSM4T-LARGE v2 with UNITY2 and its non-autoregressive T2U.

Each model translated 1000 audios from FLEURS S2ST test set (randomly sampled from hin-eng, spa-eng, por-eng, rus-eng, and eng-eng) while tracking input and intermediate output lengths (input audio in seconds and S2TT hypothesis in subword tokens) and the S2ST inference time (in seconds). Our experimental setup used a container with a single A100 (CUDA kernels compiled) and 96 CPUs. We evaluated both models after warm-up with a batch-size of 1, beam search with a width of 5 for both S2TT and auto-regressive T2U (SEAMLESSM4T), and the default decoding options (max-length, length penalties, etc.)

The trend lines reported in Figure 30 show that SEAMLESSM4T v2 is significantly faster than SEAMLESSM4T v1 in S2ST inference. In fact, T2U decoding time in SEAMLESSM4T scales linearly with the length of text generated with S2TT. On the other hand, T2U conversion time in SEAMLESSM4T v2 is independent from the input length. Since T2U decoding takes 70% of the inference time in SEAMLESSM4T, improving this bottleneck in SEAMLESSM4T v2 with NAR T2U significantly improves the total S2ST inference speed by more than 3x.

### I.2 Data Statistics

Tables 61 and 62 provide statistics per language for data used to train SONAR speech encoders and prepare SEAMLESSALIGN per language. For each language we also evaluate our SONAR speech encoder by proxy of BLEU score in the task of FLEURS S2TT X-eng using the SONAR text decoder.

We provide in Table 63 statistics of ASR and S2TT data (in terms of hours of speech audio) used to train the X2T models of SEAMLESSM4T. Similarly, we provide in Table 64 statistics of S2ST training data.

<table><tr><td rowspan="2"></td><td rowspan="2">raw audio</td><td rowspan="2">ASR data</td><td colspan="3">Automatically aligned</td><td rowspan="2">BLEU</td><td rowspan="2">WL</td></tr><tr><td>Sen2Txx</td><td>Sxx2Ten</td><td>Sxx2Sen</td></tr><tr><td>Total (Hours)</td><td>2,490,509</td><td>50,773</td><td>129,801</td><td>299,959</td><td>38,488</td><td></td><td></td></tr><tr><td>Average (support)</td><td></td><td></td><td></td><td></td><td></td><td>20.9</td><td>19.1</td></tr><tr><td>Average (overlap)</td><td></td><td></td><td></td><td></td><td></td><td>22.0</td><td>19.1</td></tr></table>

<table><tr><td rowspan="2">code</td><td rowspan="2">Raw audio Hours</td><td rowspan="2">ASR data Hours</td><td rowspan="2">SONAR ↑BLEU</td><td rowspan="2">WL ↑BLEU</td><td colspan="3">Automatically aligned (Hours)</td></tr><tr><td>Sen2Txx</td><td>Sxx2Ten</td><td>Sxx2Sen</td></tr><tr><td>afr</td><td>3,691</td><td>108</td><td>37.91</td><td>34.10</td><td>1,575</td><td>1,225</td><td>281</td></tr><tr><td>amh</td><td>5,676</td><td>51</td><td>11.55</td><td>1.90</td><td>874</td><td>2,768</td><td>284</td></tr><tr><td>arb</td><td>119,862</td><td>822</td><td>28.71</td><td>25.50</td><td>2,977</td><td>8,072</td><td>776</td></tr><tr><td>asm</td><td>110</td><td>74</td><td>13.27</td><td>5.40</td><td>244</td><td>25</td><td>9</td></tr><tr><td>azj</td><td>7,690</td><td>52</td><td>13.72</td><td>13.45</td><td>929</td><td>1,158</td><td>171</td></tr><tr><td>bel</td><td>61,204</td><td>1,104</td><td>15.41</td><td>11.70</td><td>1,027</td><td>4,434</td><td>366</td></tr><tr><td>ben</td><td>4,360</td><td>335</td><td>19.62</td><td>13.20</td><td>1,067</td><td>1,345</td><td>263</td></tr><tr><td>bos</td><td>2,871</td><td>99</td><td>31.25</td><td>29.70</td><td>1,017</td><td>661</td><td>112</td></tr><tr><td>bul</td><td>3,760</td><td>102</td><td>29.18</td><td>28.50</td><td>3,592</td><td>1,623</td><td>284</td></tr><tr><td>cat</td><td>49,898</td><td>1,738</td><td>35.09</td><td>34.20</td><td>1,995</td><td>4,411</td><td>354</td></tr><tr><td>ceb</td><td>33</td><td>—</td><td>3.31</td><td>—</td><td>774</td><td>—</td><td>—</td></tr><tr><td>ces</td><td>38,545</td><td>181</td><td>29.77</td><td>27.80</td><td>3,679</td><td>6,905</td><td>602</td></tr><tr><td>ckb</td><td>—</td><td>93</td><td>14.56</td><td>—</td><td>527</td><td>—</td><td>—</td></tr><tr><td>cmn</td><td>77,158</td><td>9,320</td><td>17.42</td><td>18.40</td><td>1,873</td><td>18,760</td><td>1,570</td></tr><tr><td>cym</td><td>16,690</td><td>99</td><td>11.66</td><td>13.00</td><td>1,167</td><td>4,411</td><td>278</td></tr><tr><td>dan</td><td>23,469</td><td>115</td><td>31.90</td><td>32.70</td><td>2,499</td><td>6,041</td><td>583</td></tr><tr><td>deu</td><td>439,595</td><td>3,329</td><td>32.72</td><td>34.60</td><td>7,478</td><td>17,634</td><td>1,921</td></tr><tr><td>ell</td><td>9,141</td><td>324</td><td>20.65</td><td>23.70</td><td>—</td><td>2,833</td><td>273</td></tr><tr><td>est</td><td>9,013</td><td>131</td><td>24.69</td><td>18.70</td><td>1,932</td><td>3,346</td><td>607</td></tr><tr><td>fin</td><td>26,132</td><td>184</td><td>21.27</td><td>22.10</td><td>1,355</td><td>6,086</td><td>526</td></tr><tr><td>fra</td><td>233,406</td><td>2,057</td><td>31.22</td><td>32.20</td><td>9,044</td><td>17,380</td><td>3,337</td></tr><tr><td>gle</td><td>282</td><td>57</td><td>4.11</td><td>—</td><td>1,121</td><td>121</td><td>32</td></tr><tr><td>glg</td><td>60,448</td><td>123</td><td>31.29</td><td>27.90</td><td>1,217</td><td>1,385</td><td>295</td></tr><tr><td>guj</td><td>—</td><td>139</td><td>23.63</td><td>16.20</td><td>1,148</td><td>355</td><td>261</td></tr><tr><td>heb</td><td>34,257</td><td>92</td><td>20.71</td><td>21.80</td><td>—</td><td>10,130</td><td>534</td></tr><tr><td>hin</td><td>10,583</td><td>150</td><td>19.55</td><td>22.00</td><td>1,629</td><td>2,977</td><td>530</td></tr><tr><td>hrv</td><td>3,857</td><td>304</td><td>28.65</td><td>27.00</td><td>—</td><td>1,016</td><td>191</td></tr><tr><td>hun</td><td>22,705</td><td>258</td><td>19.86</td><td>21.20</td><td>2,351</td><td>4,044</td><td>526</td></tr><tr><td>hye</td><td>4,175</td><td>145</td><td>21.54</td><td>16.00</td><td>759</td><td>99</td><td>148</td></tr><tr><td>ind</td><td>10,109</td><td>269</td><td>25.50</td><td>28.95</td><td>1,860</td><td>2,658</td><td>510</td></tr><tr><td>isl</td><td>1,603</td><td>113</td><td>17.26</td><td>9.10</td><td>1,259</td><td>750</td><td>142</td></tr><tr><td>ita</td><td>75,285</td><td>588</td><td>25.30</td><td>23.60</td><td>5,379</td><td>6,508</td><td>817</td></tr><tr><td>jav</td><td>1,017</td><td>302</td><td>17.94</td><td>6.59</td><td>508</td><td>6</td><td>52</td></tr><tr><td>jpn</td><td>85,861</td><td>17,319</td><td>17.64</td><td>18.16</td><td>522</td><td>21,287</td><td>1,141</td></tr><tr><td>kan</td><td>836</td><td>114</td><td>19.39</td><td>11.60</td><td>936</td><td>936</td><td>198</td></tr><tr><td>kat</td><td>12,028</td><td>188</td><td>12.22</td><td>2.40</td><td>667</td><td>1,270</td><td>168</td></tr><tr><td>kaz</td><td>9,418</td><td>314</td><td>16.81</td><td>5.38</td><td>743</td><td>1,669</td><td>183</td></tr><tr><td>khk</td><td>255</td><td>143</td><td>9.02</td><td>0.86</td><td>575</td><td>91</td><td>146</td></tr><tr><td>khm</td><td>9,378</td><td>182</td><td>14.35</td><td>5.63</td><td>492</td><td>—</td><td>—</td></tr><tr><td>kir</td><td>—</td><td>82</td><td>13.78</td><td>—</td><td>684</td><td>99</td><td>58</td></tr><tr><td>kor</td><td>21,380</td><td>316</td><td>16.73</td><td>21.57</td><td>2,228</td><td>8,657</td><td>640</td></tr><tr><td>lao</td><td>2,570</td><td>193</td><td>15.27</td><td>11.10</td><td>439</td><td>845</td><td>212</td></tr><tr><td>lit</td><td>2,063</td><td>47</td><td>18.50</td><td>14.00</td><td>—</td><td>688</td><td>204</td></tr><tr><td>lug</td><td>—</td><td>369</td><td>13.39</td><td>—</td><td>197</td><td>186</td><td>203</td></tr><tr><td>lvs</td><td>3,295</td><td>53</td><td>25.55</td><td>14.30</td><td>—</td><td>1,242</td><td>347</td></tr><tr><td>mal</td><td>3,023</td><td>99</td><td>16.10</td><td>16.70</td><td>680</td><td>360</td><td>255</td></tr><tr><td>mar</td><td>1,229</td><td>126</td><td>18.26</td><td>12.90</td><td>659</td><td>398</td><td>258</td></tr><tr><td>mkd</td><td>1,871</td><td>100</td><td>31.93</td><td>27.70</td><td>1,169</td><td>360</td><td>88</td></tr><tr><td>mlt</td><td>448</td><td>106</td><td>30.31</td><td>13.50</td><td>914</td><td>130</td><td>60</td></tr><tr><td>nld</td><td>71,089</td><td>1,723</td><td>25.52</td><td>24.00</td><td>3,965</td><td>6,859</td><td>1,210</td></tr><tr><td>nob</td><td>35,540</td><td>208</td><td>31.45</td><td>31.40</td><td>—</td><td>7,520</td><td>620</td></tr><tr><td>npi</td><td>3,501</td><td>153</td><td>17.31</td><td>16.10</td><td>462</td><td>973</td><td>206</td></tr><tr><td>ory</td><td>—</td><td>89</td><td>17.15</td><td>—</td><td>383</td><td>76</td><td>138</td></tr><tr><td>pan</td><td>827</td><td>198</td><td>20.93</td><td>15.70</td><td>896</td><td>896</td><td>292</td></tr><tr><td>pbt</td><td>29,139</td><td>123</td><td>10.78</td><td>3.12</td><td>712</td><td>3,854</td><td>207</td></tr><tr><td>pes</td><td>59,072</td><td>386</td><td>22.25</td><td>18.96</td><td>—</td><td>7,122</td><td>693</td></tr><tr><td>pol</td><td>50,527</td><td>304</td><td>22.01</td><td>22.30</td><td>3,002</td><td>9,389</td><td>757</td></tr><tr><td>por</td><td>119,965</td><td>269</td><td>35.43</td><td>38.10</td><td>4,673</td><td>8,696</td><td>928</td></tr><tr><td>ron</td><td>17,851</td><td>135</td><td>32.08</td><td>31.50</td><td>3,740</td><td>2,878</td><td>716</td></tr><tr><td>rus</td><td>105,777</td><td>259</td><td>26.53</td><td>27.80</td><td>6,603</td><td>13,509</td><td>1,252</td></tr><tr><td>slk</td><td>14,196</td><td>102</td><td>29.35</td><td>25.79</td><td>2,834</td><td>3,785</td><td>491</td></tr><tr><td>slv</td><td>4,360</td><td>65</td><td>23.72</td><td>17.00</td><td>—</td><td>1,141</td><td>221</td></tr><tr><td>snd</td><td>1,748</td><td>—</td><td>5.69</td><td>5.70</td><td>411</td><td>116</td><td>61</td></tr><tr><td>spa</td><td>222,235</td><td>1,511</td><td>24.31</td><td>23.30</td><td>5,025</td><td>17,388</td><td>2,727</td></tr><tr><td>srp</td><td>11,724</td><td>100</td><td>33.98</td><td>32.50</td><td>2,211</td><td>660</td><td>446</td></tr><tr><td>swe</td><td>89,271</td><td>144</td><td>33.44</td><td>35.30</td><td>2,951</td><td>2,951</td><td>840</td></tr><tr><td>swh</td><td>22,411</td><td>361</td><td>22.57</td><td>7.20</td><td>848</td><td>2,620</td><td>484</td></tr><tr><td>tam</td><td>5,464</td><td>245</td><td>15.36</td><td>9.20</td><td>730</td><td>1,664</td><td>867</td></tr><tr><td>tel</td><td>4,023</td><td>84</td><td>15.84</td><td>12.50</td><td>1,195</td><td>985</td><td>536</td></tr><tr><td>tgk</td><td>12,852</td><td>98</td><td>20.42</td><td>14.50</td><td>567</td><td>—</td><td>—</td></tr><tr><td>tgl</td><td>2,413</td><td>108</td><td>13.29</td><td>24.04</td><td>1,274</td><td>633</td><td>266</td></tr><tr><td>tha</td><td>14,561</td><td>195</td><td>15.43</td><td>15.75</td><td>1,357</td><td>3,563</td><td>542</td></tr><tr><td>tur</td><td>16,467</td><td>174</td><td>20.07</td><td>26.60</td><td>2,885</td><td>6,545</td><td>426</td></tr><tr><td>ukr</td><td>9,239</td><td>105</td><td>29.02</td><td>29.40</td><td>2,953</td><td>1,717</td><td>392</td></tr><tr><td>urd</td><td>9,623</td><td>185</td><td>17.09</td><td>17.20</td><td>763</td><td>3,416</td><td>652</td></tr><tr><td>uzn</td><td>5,201</td><td>115</td><td>17.54</td><td>6.00</td><td>783</td><td>1,846</td><td>157</td></tr><tr><td>vie</td><td>22,119</td><td>194</td><td>17.58</td><td>20.70</td><td>2,757</td><td>7,692</td><td>868</td></tr><tr><td>yor</td><td>11,263</td><td>130</td><td>9.93</td><td>1.40</td><td>242</td><td>2,653</td><td>425</td></tr><tr><td>yue</td><td>—</td><td>171</td><td>13.09</td><td>—</td><td>428</td><td>—</td><td>—</td></tr><tr><td>zlm</td><td>7,771</td><td>168</td><td>25.50</td><td>26.89</td><td>751</td><td>1,427</td><td>272</td></tr><tr><td>zul</td><td>—</td><td>62</td><td>5.39</td><td>—</td><td>639</td><td>—</td><td>—</td></tr></table>

Table 61 - Statistics on speech encoders and amount of automatically aligned data. We provide the amount of raw audio data for automatic alignment and the amount of human-provided ASR transcripts to train the speech encoders. The speech encoders are evaluated for S2TT using BLEU on the FLEURS test set. Our model performs zero-shot S2TT. We include for reference the BLEU scores of WHISPER-LARGE-v2 (abbreviated as WL) if the language is supported. Finally, the last three columns provide the amount of automatically aligned data.

Table 62 - Statistics on speech encoders and amount of automatically aligned data. We provide the amount of raw audio data for automatic alignment and the amount of human-provided ASR transcripts to train the speech encoders. The speech encoders are evaluated for S2TT using BLEU on the FLEURS test set. Our model performs zero-shot S2TT. We include for reference the BLEU scores of WHISPER-LARGE-v2 (abbreviated as WL) if the language is supported. Finally, the last three columns provide the amount of automatically aligned data.

<table><tr><td rowspan="2"></td><td colspan="3">X-eng</td><td>ASR</td><td colspan="3">eng-X</td></tr><tr><td>H</td><td>P</td><td>A</td><td>H</td><td>H</td><td>P</td><td>A</td></tr><tr><td>Total</td><td>14,434</td><td>52,977</td><td>23,744</td><td>47,296</td><td>8,476</td><td>184,123</td><td>20,377</td></tr><tr><td rowspan="2"></td><td colspan="3">X-eng</td><td>ASR</td><td colspan="3">eng-X</td></tr><tr><td>H</td><td>P</td><td>A</td><td>H</td><td>H</td><td>P</td><td>A</td></tr><tr><td>afr</td><td>100</td><td>9</td><td>400</td><td>103</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>amh</td><td>38</td><td>20</td><td>399</td><td>58</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>arb</td><td>187</td><td>1,035</td><td>394</td><td>1,236</td><td>507</td><td>1,352</td><td>400</td></tr><tr><td>ary</td><td>47</td><td>0</td><td>0</td><td>47</td><td>0</td><td>2,218</td><td></td></tr><tr><td>arz</td><td>47</td><td>0</td><td>0</td><td>47</td><td>0</td><td>2,218</td><td></td></tr><tr><td>asm</td><td>86</td><td>0</td><td>23</td><td>86</td><td>22</td><td>1,987</td><td>203</td></tr><tr><td>azj</td><td>101</td><td>4</td><td>400</td><td>101</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>bel</td><td>247</td><td>926</td><td>400</td><td>1,172</td><td>22</td><td>1,987</td><td></td></tr><tr><td>ben</td><td>125</td><td>227</td><td>375</td><td>354</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>bos</td><td>157</td><td>0</td><td>400</td><td>102</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>bul</td><td>105</td><td>0</td><td>400</td><td>105</td><td>22</td><td>1,987</td><td></td></tr><tr><td>cat</td><td>445</td><td>1,332</td><td>382</td><td>1,833</td><td>506</td><td>1,353</td><td>400</td></tr><tr><td>ceb</td><td>0</td><td></td><td>0</td><td>0</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>ces</td><td>132</td><td>500</td><td>390</td><td>206</td><td>22</td><td>1,987</td><td></td></tr><tr><td>ckb</td><td>30</td><td>63</td><td>0</td><td>94</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>cmn</td><td>425</td><td>12,599</td><td>396</td><td>12,979</td><td>506</td><td>1,353</td><td></td></tr><tr><td>cym</td><td>39</td><td>73</td><td>352</td><td>101</td><td>506</td><td>1,353</td><td>400</td></tr><tr><td>dan</td><td>167</td><td>372</td><td>383</td><td>200</td><td>22</td><td>1,987</td><td></td></tr><tr><td>deu</td><td>594</td><td>3,291</td><td>400</td><td>3,843</td><td>496</td><td>1,363</td><td></td></tr><tr><td>ell</td><td>343</td><td>12</td><td>400</td><td>524</td><td>0</td><td>2,218</td><td></td></tr><tr><td>eng</td><td>-</td><td>-</td><td>-</td><td>4,066</td><td>-</td><td>-</td><td>-</td></tr><tr><td>est</td><td>131</td><td>12</td><td>373</td><td>144</td><td>500</td><td>1,359</td><td></td></tr><tr><td>eus</td><td>217</td><td>61</td><td>0</td><td>279</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>fin</td><td>154</td><td>477</td><td>368</td><td>209</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>fra</td><td>574</td><td>2,144</td><td>400</td><td>2,429</td><td>22</td><td>2,196</td><td></td></tr><tr><td>gaz</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>2,218</td><td>66</td></tr><tr><td>gle</td><td>65</td><td>3</td><td>108</td><td>54</td><td>0</td><td>2,218</td><td></td></tr><tr><td>glg</td><td>103</td><td>16</td><td>400</td><td>119</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>guj</td><td>139</td><td>8</td><td>275</td><td>152</td><td>53</td><td>2,218</td><td>400</td></tr><tr><td>heb</td><td>104</td><td>1</td><td>400</td><td>105</td><td>0</td><td>2,218</td><td></td></tr><tr><td>hin</td><td>304</td><td>0</td><td>382</td><td>85</td><td>0</td><td>2,218</td><td></td></tr><tr><td>hrv</td><td>101</td><td>217</td><td>0</td><td>317</td><td>0</td><td>2,218</td><td></td></tr><tr><td>hun</td><td>308</td><td>446</td><td>400</td><td>288</td><td>22</td><td>1,987</td><td></td></tr><tr><td>hye</td><td>152</td><td>1</td><td>400</td><td>152</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>ibo</td><td>38</td><td>0</td><td>0</td><td>38</td><td>0</td><td>2,218</td><td>303</td></tr><tr><td>ind</td><td>373</td><td>12</td><td>353</td><td>302</td><td>506</td><td>1,353</td><td></td></tr><tr><td>isl</td><td>23</td><td>115</td><td>400</td><td>137</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>ita</td><td>138</td><td>941</td><td>383</td><td>630</td><td>22</td><td>1,987</td><td></td></tr><tr><td>jav</td><td>0</td><td>303</td><td>5</td><td>303</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>jpn</td><td>514</td><td>19,483</td><td>392</td><td>573</td><td>507</td><td>1,352</td><td>400</td></tr><tr><td>kan</td><td>121</td><td>9</td><td>200</td><td>129</td><td>53</td><td>2,218</td><td>400</td></tr><tr><td>kat</td><td>198</td><td>3</td><td>400</td><td>202</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>kaz</td><td>22</td><td>318</td><td>0</td><td>339</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>khk</td><td>163</td><td>2</td><td>74</td><td>166</td><td>506</td><td>1,356</td><td>400</td></tr><tr><td>khm</td><td>202</td><td>8</td><td>0</td><td>206</td><td>0</td><td>2,218</td><td>400</td></tr></table>

<table><tr><td rowspan="2"></td><td colspan="3">X-eng</td><td>ASR</td><td colspan="3">eng-X</td></tr><tr><td>H</td><td>P</td><td>A</td><td>H</td><td>H</td><td>P</td><td>A</td></tr><tr><td>kir</td><td>111</td><td>20</td><td>83</td><td>149</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>kor</td><td>228</td><td>52</td><td>392</td><td>646</td><td>14</td><td>2,218</td><td>400</td></tr><tr><td>lao</td><td>217</td><td></td><td>400</td><td>217</td><td>0</td><td>2,218</td><td>361</td></tr><tr><td>lav</td><td>0</td><td></td><td>0</td><td>28</td><td></td><td></td><td></td></tr><tr><td>lit</td><td>44</td><td>398</td><td>400</td><td>44</td><td>22</td><td>1,987</td><td></td></tr><tr><td>lug</td><td>263</td><td>106</td><td>145</td><td>370</td><td>0</td><td>2,218</td><td>152</td></tr><tr><td>luo</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>2,218</td><td>171</td></tr><tr><td>lvs</td><td>103</td><td>0</td><td>400</td><td>103</td><td>506</td><td>1,353</td><td></td></tr><tr><td>mai</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>2,218</td><td>69</td></tr><tr><td>mal</td><td>59</td><td>55</td><td>313</td><td>114</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>mar</td><td>100</td><td>25</td><td>312</td><td>110</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>mkd</td><td>149</td><td>1</td><td>314</td><td>149</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>mlt</td><td>158</td><td>1</td><td>70</td><td>159</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>mni</td><td>2</td><td>0</td><td>0</td><td>0</td><td>0</td><td>2,218</td><td></td></tr><tr><td>mya</td><td>150</td><td>8</td><td>0</td><td>157</td><td>0</td><td>2,218</td><td></td></tr><tr><td>nld</td><td>185</td><td>2,037</td><td>386</td><td>1,804</td><td>22</td><td>1,987</td><td></td></tr><tr><td>nor</td><td>115</td><td>126</td><td>0</td><td>228</td><td>0</td><td>2,218</td><td>0</td></tr><tr><td>npi</td><td>0</td><td>160</td><td>400</td><td>158</td><td>22</td><td>1,988</td><td>400</td></tr><tr><td>nya</td><td>105</td><td></td><td>0</td><td>105</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>ory</td><td>93</td><td>0</td><td>53</td><td>93</td><td>22</td><td>1,987</td><td>328</td></tr><tr><td>pan</td><td>202</td><td>4</td><td>400</td><td>202</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>pbt</td><td>152</td><td></td><td>399</td><td>150</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>pes</td><td>188</td><td>204</td><td>0</td><td>390</td><td>507</td><td>1,352</td><td></td></tr><tr><td>pol</td><td>88</td><td>725</td><td>386</td><td>377</td><td>22</td><td>1,987</td><td></td></tr><tr><td>por</td><td>172</td><td>206</td><td>383</td><td>845</td><td>22</td><td>1,987</td><td></td></tr><tr><td>ron</td><td>111</td><td>536</td><td>387</td><td>189</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>rus</td><td>114</td><td>164</td><td>387</td><td>269</td><td>22</td><td>1,988</td><td></td></tr><tr><td>slk</td><td>108</td><td>470</td><td>386</td><td>160</td><td>22</td><td>1,987</td><td></td></tr><tr><td>slv</td><td>106</td><td>442</td><td>400</td><td>115</td><td>507</td><td>1,352</td><td></td></tr><tr><td>sna</td><td>33</td><td></td><td>0</td><td></td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>snd</td><td>0</td><td></td><td>103</td><td>0</td><td>0</td><td>2,218</td><td>354</td></tr><tr><td>som</td><td>153</td><td></td><td>0</td><td>152</td><td>0</td><td>2,218</td><td>169</td></tr><tr><td>spa</td><td>385</td><td>1,726</td><td>400</td><td>1,886</td><td>22</td><td>2,196</td><td></td></tr><tr><td>srp</td><td>101</td><td>0</td><td>400</td><td>103</td><td>22</td><td>1,987</td><td></td></tr><tr><td>swe</td><td>116</td><td>19</td><td>0</td><td>122</td><td>505</td><td>1,358</td><td></td></tr><tr><td>swh</td><td>245</td><td>119</td><td>361</td><td>364</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>tam</td><td>220</td><td>55</td><td>335</td><td>275</td><td>507</td><td>1,352</td><td>400</td></tr><tr><td>tel</td><td>91</td><td>6</td><td>369</td><td>97</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>tgk</td><td>101</td><td></td><td>0</td><td>101</td><td>0</td><td>2,218</td><td></td></tr><tr><td>tgl</td><td>191</td><td>0</td><td>373</td><td>103</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>tha</td><td>133</td><td>72</td><td>387</td><td>269</td><td>0</td><td>2,218</td><td>400</td></tr><tr><td>tur</td><td>241</td><td>39</td><td>362</td><td>380</td><td>506</td><td>1,370</td><td></td></tr><tr><td>ukr</td><td>105</td><td>39</td><td>387</td><td>319</td><td>22</td><td>2,196</td><td>400</td></tr><tr><td>urd</td><td>489</td><td>23</td><td>371</td><td>213</td><td>21</td><td>1,987</td><td>400</td></tr><tr><td>uzn</td><td>155</td><td>16</td><td>344</td><td>171</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>vie</td><td>247</td><td>32</td><td>349</td><td>216</td><td>53</td><td>2,218</td><td></td></tr><tr><td>yor</td><td>103</td><td>33</td><td>400</td><td>132</td><td>0</td><td>2,218</td><td>201</td></tr><tr><td>yue</td><td>211</td><td>15</td><td>0</td><td>220</td><td>22</td><td>1,987</td><td>400</td></tr><tr><td>zlm</td><td>165</td><td></td><td>400</td><td>162</td><td></td><td></td><td></td></tr><tr><td>zul</td><td>67</td><td></td><td>0</td><td>67</td><td>0</td><td>2,218</td><td>400</td></tr></table>

Table 63 - Statistics of ASR and S2TT data used to train our SEAMLESSM4T model. We list the data size in hours of speech between human-labeled (H), pseudo-labeled ASR data (P), and automatically aligned (A). For each language we distinguish between eng-X for translating from English into that language, and X-eng for translating into English. We qualify as high-resource, languages with more than 1000 hours of supervision. Languages with between 500 and 1000 hours are dubbed medium-resource, and languages with less than 500 hours are low-resource. If a language is not supervised during the 1+2 stages of finetuning then it is evaluated as zero-shot.

<table><tr><td rowspan="3"></td><td colspan="4">S2ST</td><td rowspan="3"></td><td colspan="4">S2ST</td></tr><tr><td colspan="2">X-eng</td><td colspan="2">eng-X</td><td colspan="2">X-eng</td><td colspan="2">eng-X</td></tr><tr><td>Primary</td><td>Automatic</td><td>Primary</td><td>Automatic</td><td>Primary</td><td>Automatic</td><td>Primary</td><td>Automatic</td></tr><tr><td>Total</td><td>71,474</td><td>5,924</td><td>65,812</td><td>2,352</td><td>lit</td><td>728</td><td>104</td><td>0</td><td>0</td></tr><tr><td>afr</td><td>430</td><td>112</td><td>0</td><td>0</td><td>ltz</td><td>6</td><td>0</td><td>0</td><td>0</td></tr><tr><td>amh</td><td>306</td><td>112</td><td>0</td><td>0</td><td>lug</td><td>820</td><td>78</td><td>0</td><td>0</td></tr><tr><td>arb</td><td>1516</td><td>74</td><td>1840</td><td>74</td><td>lvs</td><td>428</td><td>112</td><td>0</td><td>0</td></tr><tr><td>ary</td><td>282</td><td>0</td><td>0</td><td>0</td><td>mal</td><td>412</td><td>108</td><td>0</td><td>0</td></tr><tr><td>arz</td><td>284</td><td>0</td><td>0</td><td>0</td><td>mar</td><td>446</td><td>112</td><td>0</td><td>0</td></tr><tr><td>asm</td><td>358</td><td>4</td><td>0</td><td>0</td><td>mkd</td><td>518</td><td>44</td><td>0</td><td>0</td></tr><tr><td>ast</td><td>16</td><td>0</td><td>0</td><td>0</td><td>mlt</td><td>528</td><td>18</td><td>1898</td><td>14</td></tr><tr><td>azj</td><td>428</td><td>78</td><td>0</td><td>0</td><td>mni</td><td>38</td><td>0</td><td>0</td><td>0</td></tr><tr><td>bel</td><td>1462</td><td>112</td><td>0</td><td>0</td><td>mya</td><td>504</td><td>0</td><td>0</td><td>0</td></tr><tr><td>ben</td><td>744</td><td>74</td><td>1986</td><td>74</td><td>nld</td><td>1848</td><td>74</td><td>1840</td><td>74</td></tr><tr><td>bos</td><td>534</td><td>52</td><td>0</td><td>0</td><td>nno</td><td>26</td><td>0</td><td>0</td><td>0</td></tr><tr><td>bul</td><td>436</td><td>112</td><td>0</td><td>0</td><td>nob</td><td>440</td><td>112</td><td>0</td><td>0</td></tr><tr><td>cat</td><td>1760</td><td>74</td><td>1842</td><td>74</td><td>nor</td><td>442</td><td>0</td><td>0</td><td>0</td></tr><tr><td>ceb</td><td>14</td><td>0</td><td>0</td><td>0</td><td>npi</td><td>492</td><td>96</td><td>0</td><td>0</td></tr><tr><td>ces</td><td>912</td><td>74</td><td>1908</td><td>74</td><td>nya</td><td>426</td><td>0</td><td>0</td><td>0</td></tr><tr><td>ckb</td><td>390</td><td>0</td><td>0</td><td>0</td><td>oci</td><td>62</td><td>0</td><td>0</td><td>0</td></tr><tr><td>cmn</td><td>4970</td><td>74</td><td>1820</td><td>76</td><td>ory</td><td>404</td><td>52</td><td>0</td><td>0</td></tr><tr><td>cym</td><td>342</td><td>74</td><td>1842</td><td>70</td><td>pan</td><td>592</td><td>112</td><td>0</td><td>0</td></tr><tr><td>dan</td><td>836</td><td>74</td><td>1906</td><td>74</td><td>pbt</td><td>488</td><td>182</td><td>0</td><td>0</td></tr><tr><td>deu</td><td>2540</td><td>74</td><td>1792</td><td>74</td><td>pes</td><td>812</td><td>0</td><td>1834</td><td>0</td></tr><tr><td>ell</td><td>776</td><td>112</td><td>0</td><td>0</td><td>pol</td><td>1052</td><td>74</td><td>1890</td><td>74</td></tr><tr><td>est</td><td>504</td><td>74</td><td>1840</td><td>74</td><td>por</td><td>752</td><td>74</td><td>1764</td><td>74</td></tr><tr><td>eus</td><td>700</td><td>0</td><td>0</td><td>0</td><td>ron</td><td>920</td><td>74</td><td>1898</td><td>74</td></tr><tr><td>fin</td><td>918</td><td>74</td><td>1904</td><td>74</td><td>rus</td><td>698</td><td>74</td><td>1702</td><td>74</td></tr><tr><td>fra</td><td>2010</td><td>74</td><td>1794</td><td>76</td><td>slk</td><td>866</td><td>74</td><td>1908</td><td>74</td></tr><tr><td>gle</td><td>342</td><td>10</td><td>0</td><td>0</td><td>slv</td><td>844</td><td>110</td><td>0</td><td>0</td></tr><tr><td>glg</td><td>458</td><td>110</td><td>0</td><td>0</td><td>sna</td><td>178</td><td>0</td><td>0</td><td>0</td></tr><tr><td>guj</td><td>502</td><td>112</td><td>0</td><td>0</td><td>snd</td><td>0</td><td>28</td><td>0</td><td>0</td></tr><tr><td>hau</td><td>392</td><td>0</td><td>0</td><td>0</td><td>som</td><td>520</td><td>0</td><td>0</td><td>0</td></tr><tr><td>heb</td><td>436</td><td>112</td><td>0</td><td>0</td><td>spa</td><td>1760</td><td>74</td><td>1726</td><td>74</td></tr><tr><td>hin</td><td>678</td><td>74</td><td>1994</td><td>74</td><td>srp</td><td>428</td><td>112</td><td>0</td><td>0</td></tr><tr><td>hrv</td><td>1668</td><td>98</td><td>0</td><td>0</td><td>swa</td><td>14</td><td>0</td><td>0</td><td>0</td></tr><tr><td>hun</td><td>1032</td><td>110</td><td>0</td><td>0</td><td>swe</td><td>478</td><td>112</td><td>1840</td><td>0</td></tr><tr><td>hye</td><td>522</td><td>74</td><td>0</td><td>0</td><td>swh</td><td>804</td><td>76</td><td>1904</td><td>74</td></tr><tr><td>ibo</td><td>228</td><td>0</td><td>0</td><td>0</td><td>tam</td><td>678</td><td>74</td><td>0</td><td>0</td></tr><tr><td>ind</td><td>798</td><td>74</td><td>1838</td><td>74</td><td>tel</td><td>382</td><td>74</td><td>1990</td><td>74</td></tr><tr><td>isl</td><td>484</td><td>74</td><td>0</td><td>0</td><td>tgk</td><td>424</td><td>0</td><td>0</td><td>0</td></tr><tr><td>ita</td><td>1250</td><td>74</td><td>1830</td><td>74</td><td>tgl</td><td>502</td><td>76</td><td>1994</td><td>64</td></tr><tr><td>jav</td><td>694</td><td>6</td><td>0</td><td>0</td><td>tha</td><td>584</td><td>74</td><td>1996</td><td>74</td></tr><tr><td>jpn</td><td>5664</td><td>74</td><td>1838</td><td>74</td><td>tur</td><td>676</td><td>74</td><td>1844</td><td>74</td></tr><tr><td>kan</td><td>468</td><td>64</td><td>0</td><td>0</td><td>ukr</td><td>506</td><td>74</td><td>1990</td><td>74</td></tr><tr><td>kat</td><td>590</td><td>88</td><td>0</td><td>0</td><td>urd</td><td>930</td><td>74</td><td>1896</td><td>74</td></tr><tr><td>kaz</td><td>778</td><td>78</td><td>0</td><td>0</td><td>uzn</td><td>552</td><td>52</td><td>1906</td><td>54</td></tr><tr><td>khk</td><td>530</td><td>56</td><td>0</td><td>0</td><td>vie</td><td>666</td><td>74</td><td>2018</td><td>74</td></tr><tr><td>khm</td><td>602</td><td>0</td><td>0</td><td>0</td><td>wol</td><td>172</td><td>0</td><td>0</td><td>0</td></tr><tr><td>kir</td><td>476</td><td>24</td><td>0</td><td>0</td><td>xho</td><td>104</td><td>0</td><td>0</td><td>0</td></tr><tr><td>kor</td><td>666</td><td>74</td><td>2000</td><td>74</td><td>yor</td><td>482</td><td>82</td><td>0</td><td>0</td></tr><tr><td>lao</td><td>600</td><td>104</td><td>0</td><td>0</td><td>yue</td><td>532</td><td>0</td><td>0</td><td>0</td></tr><tr><td>lav</td><td>4</td><td>0</td><td>0</td><td>0</td><td>zlm</td><td>548</td><td>112</td><td>0</td><td>0</td></tr><tr><td>lin</td><td>312</td><td>0</td><td>0</td><td>0</td><td>zul</td><td>320</td><td>0</td><td>0</td><td>0</td></tr></table>

Table 64 - Statistics of S2ST data used to train our SEAMLESSM4T model. We list the data size in hours of speech. For each language we distinguish between ENG-X for translating from English into that language, and X-ENG for translating into English.

### I.3 Detailed results

In the following, we report per-language scores across all the evaluated tasks on FLEURS. Results in CSV files are shared in https://github.com/facebookresearch/seamless\_communication.

\- FLEURS S2TT X-eng: Tables 65 and 66

\- FLEURS S2TT eng-X: Tables 67 and 68

\- FLEURS S2ST X-eng: Tables 69 and 70

• FLEURS S2ST eng-X: Table 71

<table><tr><td rowspan="2"></td><td rowspan="2">WL</td><td rowspan="2">A8B</td><td colspan="2">WHISPER-LARGE-v2</td><td colspan="2">WHISPER-MEDIUM</td><td colspan="3">SEAMLESSM4T</td></tr><tr><td>NLLB+3.3B</td><td>NLLB+1.3B</td><td>NLLB+3.3B</td><td>NLLB+1.3B</td><td>Medium</td><td>Large-v1</td><td>Large-v2</td></tr><tr><td>afr</td><td>34.1</td><td>34.7</td><td>34.15</td><td>33.66</td><td>29.1</td><td>29.77</td><td>38.15</td><td>41.04</td><td>42.42</td></tr><tr><td>amh</td><td>1.9</td><td>3.8</td><td>0.18</td><td>0.16</td><td>0.23</td><td>0.04</td><td>14.01</td><td>17.11</td><td>21.67</td></tr><tr><td>arb</td><td>25.5</td><td>29</td><td>36.47</td><td>34.12</td><td>34.35</td><td>32.49</td><td>28.22</td><td>32.61</td><td>34.6</td></tr><tr><td>asm</td><td>5.4</td><td>9.3</td><td>2.07</td><td>2.34</td><td>1.14</td><td>0.88</td><td>17.4</td><td>18.47</td><td>22.29</td></tr><tr><td>ast</td><td>-</td><td>30.8</td><td>-</td><td>-</td><td>-</td><td>-</td><td>24.5</td><td>26.25</td><td>26.07</td></tr><tr><td>azj</td><td>13.7</td><td>16.2</td><td>19.73</td><td>19.59</td><td>17.57</td><td>17.87</td><td>14.72</td><td>16.44</td><td>18.2</td></tr><tr><td>bel</td><td>11.7</td><td>15.1</td><td>15.88</td><td>14.8</td><td>13.5</td><td>13.49</td><td>14.05</td><td>16.19</td><td>17.31</td></tr><tr><td>ben</td><td>13.2</td><td>15.9</td><td>2.62</td><td>2.92</td><td>1.67</td><td>1.25</td><td>21.6</td><td>24.18</td><td>26.26</td></tr><tr><td>bos</td><td>29.7</td><td>35.7</td><td>36.09</td><td>35.99</td><td>33.86</td><td>32.97</td><td>30.06</td><td>33.53</td><td>36.06</td></tr><tr><td>bul</td><td>28.5</td><td>35.5</td><td>34.55</td><td>34.15</td><td>31.5</td><td>30.92</td><td>26.77</td><td>31.19</td><td>32.64</td></tr><tr><td>cat</td><td>34.2</td><td>42.5</td><td>42.68</td><td>41.22</td><td>41.57</td><td>39.9</td><td>34.87</td><td>37.82</td><td>39.94</td></tr><tr><td>ceb</td><td>-</td><td>10.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>6.01</td><td>8.43</td><td>8.76</td></tr><tr><td>ces</td><td>27.8</td><td>34.5</td><td>34.37</td><td>32.92</td><td>32.23</td><td>30.91</td><td>27.05</td><td>31.14</td><td>34</td></tr><tr><td>ckb</td><td>-</td><td>4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>16.17</td><td>22.1</td><td>24.72</td></tr><tr><td>cmn</td><td>18.4</td><td>21.3</td><td>25.29</td><td>23.6</td><td>25.04</td><td>23.24</td><td>17.85</td><td>19.94</td><td>22.98</td></tr><tr><td>cym</td><td>13</td><td>7.2</td><td>32.19</td><td>30.3</td><td>26.77</td><td>25.01</td><td>27.36</td><td>31.83</td><td>35.12</td></tr><tr><td>dan</td><td>32.7</td><td>37.9</td><td>38.38</td><td>37.45</td><td>35.85</td><td>34.45</td><td>31.92</td><td>33.76</td><td>37.23</td></tr><tr><td>deu</td><td>34.6</td><td>38.7</td><td>41.28</td><td>41.22</td><td>40.25</td><td>39.62</td><td>33.39</td><td>35.64</td><td>37</td></tr><tr><td>ell</td><td>23.7</td><td>18.8</td><td>31.72</td><td>30.82</td><td>28.58</td><td>27.75</td><td>23.42</td><td>25.93</td><td>27.1</td></tr><tr><td>est</td><td>18.7</td><td>31.7</td><td>31.92</td><td>30.54</td><td>29.46</td><td>28.43</td><td>24.49</td><td>29.65</td><td>31.55</td></tr><tr><td>fin</td><td>22.1</td><td>29.3</td><td>32.71</td><td>30.71</td><td>31.63</td><td>29.19</td><td>23.05</td><td>26.61</td><td>27.95</td></tr><tr><td>fra</td><td>32.2</td><td>36.5</td><td>40.06</td><td>39.23</td><td>38.92</td><td>37.94</td><td>30.69</td><td>32.96</td><td>33.97</td></tr><tr><td>ful</td><td>-</td><td>0.29</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.62</td><td>0.81</td><td>0.89</td></tr><tr><td>gaz</td><td>-</td><td>0.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.23</td><td>0.47</td><td>0.45</td></tr><tr><td>gle</td><td>-</td><td>0.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>10.05</td><td>10.69</td><td>15.32</td></tr><tr><td>glg</td><td>27.9</td><td>34.7</td><td>35.78</td><td>35.19</td><td>33.89</td><td>33.42</td><td>29.47</td><td>32.53</td><td>34.55</td></tr><tr><td>guj</td><td>16.2</td><td>12.2</td><td>9.3</td><td>9.27</td><td>6.56</td><td>6.39</td><td>25.47</td><td>28.33</td><td>31.43</td></tr><tr><td>hau</td><td>0.4</td><td>0.6</td><td>2.67</td><td>2.41</td><td>2.37</td><td>2.62</td><td>0.49</td><td>0.44</td><td>0.69</td></tr><tr><td>heb</td><td>21.8</td><td>0.4</td><td>31.14</td><td>29.48</td><td>27.33</td><td>26.4</td><td>24.66</td><td>28.8</td><td>32.23</td></tr><tr><td>hin</td><td>22</td><td>21.7</td><td>27.82</td><td>26.69</td><td>24.64</td><td>23.09</td><td>23.51</td><td>26.59</td><td>28.21</td></tr><tr><td>hrv</td><td>27</td><td>30.6</td><td>32.7</td><td>31.99</td><td>30.37</td><td>29.79</td><td>26.78</td><td>29.92</td><td>30.79</td></tr><tr><td>hun</td><td>21.2</td><td>29.2</td><td>30.16</td><td>27.9</td><td>27.69</td><td>25.86</td><td>18.32</td><td>24.23</td><td>27.78</td></tr><tr><td>hye</td><td>16</td><td>10.2</td><td>21.27</td><td>20.19</td><td>15.35</td><td>14.02</td><td>24.93</td><td>27.86</td><td>31.73</td></tr><tr><td>ibo</td><td>-</td><td>0.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.72</td><td>1.28</td><td>2.68</td></tr><tr><td>ind</td><td>29.1</td><td>34.2</td><td>38.48</td><td>37.65</td><td>37.05</td><td>35.92</td><td>26.74</td><td>29.35</td><td>32.71</td></tr><tr><td>isl</td><td>9.1</td><td>17.8</td><td>19.11</td><td>18.14</td><td>14.18</td><td>15.23</td><td>19.31</td><td>23.75</td><td>26.73</td></tr><tr><td>ita</td><td>23.6</td><td>27.8</td><td>30.14</td><td>30.2</td><td>30.01</td><td>29.84</td><td>22.53</td><td>25.38</td><td>26.5</td></tr><tr><td>jav</td><td>6.2</td><td>9.7</td><td>12.42</td><td>11.97</td><td>11.66</td><td>10.56</td><td>18.56</td><td>20.25</td><td>23.35</td></tr><tr><td>jpn</td><td>18.9</td><td>11.1</td><td>25.35</td><td>24.11</td><td>23.89</td><td>23.07</td><td>12.74</td><td>15.71</td><td>18.23</td></tr><tr><td>kam</td><td>-</td><td>1.6</td><td>-</td><td>-</td><td>-</td><td>-</td><td>1.97</td><td>2.61</td><td>2.8</td></tr><tr><td>kan</td><td>11.6</td><td>4.8</td><td>16.17</td><td>15.24</td><td>2.09</td><td>2.3</td><td>21.01</td><td>23.29</td><td>25.05</td></tr><tr><td>kat</td><td>2.4</td><td>13.6</td><td>0.27</td><td>0.23</td><td>0.06</td><td>0.06</td><td>15.94</td><td>18.95</td><td>21.71</td></tr><tr><td>kaz</td><td>5.4</td><td>9.5</td><td>19.5</td><td>19.23</td><td>15.34</td><td>15.5</td><td>20.59</td><td>21.6</td><td>24.28</td></tr><tr><td>kea</td><td>-</td><td>29.4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>22.79</td><td>27.61</td><td>29.96</td></tr><tr><td>khk</td><td>1</td><td>10.1</td><td>0.21</td><td>0.17</td><td>0.45</td><td>0.45</td><td>12.96</td><td>16.47</td><td>19.56</td></tr><tr><td>khm</td><td>6.1</td><td>0.1</td><td>0.7</td><td>0.72</td><td>0.05</td><td>0.02</td><td>15.91</td><td>18.93</td><td>22.3</td></tr><tr><td>kir</td><td>-</td><td>8.61</td><td>-</td><td>-</td><td>-</td><td>-</td><td>15.66</td><td>17.45</td><td>19.62</td></tr><tr><td>kor</td><td>21.3</td><td>19.4</td><td>27.41</td><td>26.01</td><td>26.95</td><td>25.32</td><td>17.26</td><td>19.17</td><td>24.11</td></tr><tr><td>lao</td><td>11</td><td>9.5</td><td>12</td><td>10.87</td><td>10.11</td><td>8.43</td><td>17.11</td><td>20.18</td><td>24.99</td></tr><tr><td>lin</td><td>1</td><td>0.7</td><td>6.02</td><td>5.67</td><td>4.34</td><td>4.61</td><td>0.72</td><td>1.07</td><td>1.3</td></tr><tr><td rowspan="2">Model</td><td rowspan="2">WL</td><td rowspan="2">A8B</td><td colspan="2">WHISPER-LARGE-v2</td><td colspan="2">WHISPER-MEDIUM</td><td colspan="3">SEAMLESSM4T</td></tr><tr><td>NLLB+3.3B</td><td>NLLB+1.3B</td><td>NLLB+3.3B</td><td>NLLB+1.3B</td><td>Medium</td><td>Large-v1</td><td>Large-v2</td></tr><tr><td>lit</td><td>14</td><td>26.8</td><td>24.45</td><td>23.42</td><td>21.12</td><td>19.83</td><td>16.71</td><td>21.59</td><td>24.12</td></tr><tr><td>ltz</td><td>16.8</td><td>16.1</td><td>13.7</td><td>12.64</td><td>9.98</td><td>9.14</td><td>10.75</td><td>14.41</td><td>16.75</td></tr><tr><td>lug</td><td>-</td><td>1.6</td><td>-</td><td>-</td><td>-</td><td>-</td><td>14.58</td><td>16.86</td><td>18.41</td></tr><tr><td>luo</td><td>-</td><td>0.6</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.54</td><td>0.73</td><td>0.95</td></tr><tr><td>lvs</td><td>14.3</td><td>30.5</td><td>29.36</td><td>28.27</td><td>27.06</td><td>26.35</td><td>23.4</td><td>27.85</td><td>30.37</td></tr><tr><td>mal</td><td>16.7</td><td>12.2</td><td>3.57</td><td>3.45</td><td>2.47</td><td>2.29</td><td>17</td><td>21.77</td><td>25.96</td></tr><tr><td>mar</td><td>12.9</td><td>17.1</td><td>15.44</td><td>15.26</td><td>11.14</td><td>11.21</td><td>19.26</td><td>22.36</td><td>27.42</td></tr><tr><td>mkd</td><td>27.7</td><td>30.8</td><td>37.25</td><td>35.79</td><td>35.13</td><td>33.54</td><td>30.03</td><td>34.58</td><td>35.54</td></tr><tr><td>mlt</td><td>13.5</td><td>12.4</td><td>16.96</td><td>15.94</td><td>12.5</td><td>12.05</td><td>34.6</td><td>38.63</td><td>40.39</td></tr><tr><td>mri</td><td>10.2</td><td>1.2</td><td>13.08</td><td>12.2</td><td>6.25</td><td>5.84</td><td>0.67</td><td>1.09</td><td>1.28</td></tr><tr><td>mya</td><td>0.4</td><td>0</td><td>0.29</td><td>0.33</td><td>0.14</td><td>0.18</td><td>12.86</td><td>15.54</td><td>17.77</td></tr><tr><td>nld</td><td>24</td><td>29.1</td><td>31.28</td><td>30.39</td><td>30.08</td><td>28.94</td><td>23.14</td><td>27.18</td><td>27.8</td></tr><tr><td>nob</td><td>31.4</td><td>34.6</td><td>37.43</td><td>35.55</td><td>36.22</td><td>33.67</td><td>30.87</td><td>33.96</td><td>34.78</td></tr><tr><td>npi</td><td>16.1</td><td>16.2</td><td>15.18</td><td>14.71</td><td>11.46</td><td>10.76</td><td>21.3</td><td>24.76</td><td>29.18</td></tr><tr><td>nso</td><td>-</td><td>1.1</td><td>-</td><td>-</td><td>-</td><td>-</td><td>1.64</td><td>2.04</td><td>2.8</td></tr><tr><td>nya</td><td>-</td><td>1.4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>15.87</td><td>17.3</td><td>19.41</td></tr><tr><td>oci</td><td>20.2</td><td>22.9</td><td>22.39</td><td>21.27</td><td>18.91</td><td>18.17</td><td>14.36</td><td>18.74</td><td>22.74</td></tr><tr><td>ory</td><td>-</td><td>8.9</td><td>-</td><td>-</td><td>-</td><td>-</td><td>19.14</td><td>22.61</td><td>26.59</td></tr><tr><td>pan</td><td>15.7</td><td>6</td><td>8.22</td><td>9.8</td><td>5.37</td><td>6.09</td><td>21.77</td><td>24.36</td><td>28.05</td></tr><tr><td>pbt</td><td>3.4</td><td>0.4</td><td>2.78</td><td>3.47</td><td>1.03</td><td>0.72</td><td>7.17</td><td>12.21</td><td>17.19</td></tr><tr><td>pes</td><td>19.6</td><td>25.7</td><td>29.41</td><td>27.71</td><td>25.24</td><td>23.34</td><td>23.62</td><td>28.22</td><td>30.27</td></tr><tr><td>pol</td><td>22.3</td><td>25.3</td><td>28.36</td><td>27.58</td><td>27.69</td><td>26.84</td><td>18.58</td><td>22.3</td><td>24.41</td></tr><tr><td>por</td><td>38.1</td><td>38.4</td><td>45.47</td><td>43.97</td><td>44.67</td><td>43.07</td><td>34.12</td><td>38.41</td><td>38.4</td></tr><tr><td>ron</td><td>31.5</td><td>35.7</td><td>38.32</td><td>37.6</td><td>36.16</td><td>35.07</td><td>28.96</td><td>32.67</td><td>35.03</td></tr><tr><td>rus</td><td>27.8</td><td>31.2</td><td>34.37</td><td>32.66</td><td>33.8</td><td>32.34</td><td>23.68</td><td>28.33</td><td>30.17</td></tr><tr><td>slk</td><td>26.1</td><td>32.3</td><td>35.52</td><td>34.42</td><td>34.3</td><td>32.45</td><td>26.49</td><td>31.5</td><td>32.6</td></tr><tr><td>slv</td><td>17</td><td>27.4</td><td>26.93</td><td>25.74</td><td>23.83</td><td>22.32</td><td>18.83</td><td>24.62</td><td>26.29</td></tr><tr><td>sna</td><td>1.8</td><td>0.4</td><td>4.17</td><td>4.2</td><td>0.07</td><td>0.02</td><td>2.13</td><td>2.86</td><td>3.17</td></tr><tr><td>snd</td><td>5.7</td><td>1.4</td><td>4.65</td><td>4.92</td><td>2.35</td><td>2.44</td><td>6.15</td><td>7.54</td><td>9.69</td></tr><tr><td>som</td><td>0.7</td><td>0.9</td><td>0.55</td><td>0.64</td><td>0.54</td><td>0.37</td><td>12.67</td><td>15.51</td><td>17.91</td></tr><tr><td>spa</td><td>23.3</td><td>26.9</td><td>30.45</td><td>29.44</td><td>29.14</td><td>28.29</td><td>21.53</td><td>25.06</td><td>25.49</td></tr><tr><td>srp</td><td>32.5</td><td>34.3</td><td>39.24</td><td>37.42</td><td>36.52</td><td>35.24</td><td>31.33</td><td>35.43</td><td>37.67</td></tr><tr><td>swe</td><td>35.3</td><td>40.4</td><td>41.24</td><td>39.65</td><td>39.87</td><td>38.88</td><td>31.49</td><td>34.6</td><td>36.89</td></tr><tr><td>swh</td><td>7.2</td><td>9.1</td><td>23.38</td><td>22.83</td><td>18.8</td><td>18.05</td><td>23.18</td><td>26.16</td><td>31.14</td></tr><tr><td>tam</td><td>9.2</td><td>15</td><td>19.65</td><td>18.15</td><td>15.39</td><td>14.43</td><td>12.08</td><td>15.87</td><td>22.17</td></tr><tr><td>tel</td><td>12.5</td><td>13.3</td><td>2.76</td><td>2.29</td><td>1.48</td><td>1.25</td><td>20.74</td><td>22.32</td><td>25.14</td></tr><tr><td>tgk</td><td>14.5</td><td>17.1</td><td>6.07</td><td>7.47</td><td>11.42</td><td>11.38</td><td>23.08</td><td>26.67</td><td>28.3</td></tr><tr><td>tgl</td><td>24.4</td><td>15.6</td><td>36.93</td><td>35.38</td><td>34.76</td><td>33.75</td><td>19.76</td><td>23.5</td><td>26.35</td></tr><tr><td>tha</td><td>16.1</td><td>15</td><td>21.47</td><td>20.15</td><td>18.58</td><td>17.37</td><td>15.04</td><td>18.94</td><td>23.22</td></tr><tr><td>tur</td><td>26.6</td><td>30.1</td><td>35.84</td><td>33.58</td><td>34.8</td><td>32.91</td><td>22.54</td><td>25.81</td><td>30.74</td></tr><tr><td>ukr</td><td>29.4</td><td>26.9</td><td>36.35</td><td>36.04</td><td>35.14</td><td>34.85</td><td>26.46</td><td>30.47</td><td>32.86</td></tr><tr><td>umb</td><td>-</td><td>0.9</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.39</td><td>0.83</td><td>0.97</td></tr><tr><td>urd</td><td>17.2</td><td>13.3</td><td>25.82</td><td>25.06</td><td>21.86</td><td>21</td><td>20.09</td><td>22.82</td><td>24.41</td></tr><tr><td>uzn</td><td>6</td><td>17.2</td><td>6.6</td><td>6.73</td><td>4.02</td><td>4.23</td><td>16.92</td><td>22.24</td><td>25.68</td></tr><tr><td>vie</td><td>20.4</td><td>15.6</td><td>27.26</td><td>25.88</td><td>25.28</td><td>23.48</td><td>18.68</td><td>21.43</td><td>26</td></tr><tr><td>wol</td><td>-</td><td>0.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.97</td><td>1.21</td><td>1.67</td></tr><tr><td>xho</td><td>-</td><td>0.2</td><td>-</td><td>-</td><td>-</td><td>-</td><td>3.25</td><td>3.98</td><td>7.2</td></tr><tr><td>yor</td><td>1.4</td><td>0.7</td><td>3.2</td><td>3.01</td><td>1.02</td><td>1.11</td><td>12.05</td><td>13.71</td><td>14.66</td></tr><tr><td>yue</td><td>-</td><td>7.4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>8.14</td><td>13.16</td><td>19.04</td></tr><tr><td>zlm</td><td>27.3</td><td>31.9</td><td>34.93</td><td>34.17</td><td>33.22</td><td>32.8</td><td>26.37</td><td>29.97</td><td>30.96</td></tr><tr><td>zul</td><td>-</td><td>1.9</td><td>-</td><td>-</td><td>-</td><td>-</td><td>3.68</td><td>6.4</td><td>10.38</td></tr></table>

Table 65 - Fleurs-S2TT X-eng results. We report BLEU scores as described in Appendix H. (part 1/2)

Table 66 - Fleurs-S2TT X-eng results. We report BLEU scores as described in Appendix H. (part 2/2)

<table><tr><td rowspan="2"></td><td colspan="2">WHISPER-LARGE-v2</td><td colspan="2">WHISPER-MEDIUM</td><td colspan="3">SEAMLESSM4T</td></tr><tr><td>NLLB+3.3B</td><td>NLLB+1.3B</td><td>NLLB+3.3B</td><td>NLLB+1.3B</td><td>Medium</td><td>Large-v1</td><td>Large-v2</td></tr><tr><td>amh</td><td>12.11</td><td>11.37</td><td>12.25</td><td>11.52</td><td>10.01</td><td>11.9</td><td>12.19</td></tr><tr><td>arb</td><td>24.3</td><td>23.12</td><td>24.36</td><td>23.04</td><td>19.95</td><td>22.86</td><td>23.27</td></tr><tr><td>asm</td><td>6.51</td><td>6.77</td><td>6.35</td><td>6.16</td><td>5.98</td><td>7.1</td><td>6.95</td></tr><tr><td>ast</td><td>23.92</td><td>22.82</td><td>23.66</td><td>22.16</td><td>-</td><td>-</td><td>-</td></tr><tr><td>azj</td><td>11.54</td><td>11.48</td><td>11.51</td><td>10.68</td><td>9.17</td><td>10.55</td><td>11.08</td></tr><tr><td>bel</td><td>12.17</td><td>11.34</td><td>11.93</td><td>10.96</td><td>8.58</td><td>10.29</td><td>11.18</td></tr><tr><td>ben</td><td>15.02</td><td>14.62</td><td>14.95</td><td>14.29</td><td>13.21</td><td>14.93</td><td>15.1</td></tr><tr><td>bos</td><td>27.52</td><td>26.11</td><td>26.91</td><td>25.39</td><td>24.25</td><td>27.1</td><td>27.67</td></tr><tr><td>bul</td><td>37.03</td><td>35.74</td><td>36.87</td><td>34.87</td><td>30.39</td><td>35.49</td><td>36.63</td></tr><tr><td>cat</td><td>36.17</td><td>34.85</td><td>35.33</td><td>34</td><td>32.65</td><td>35.64</td><td>36.43</td></tr><tr><td>ceb</td><td>24.59</td><td>23.17</td><td>23.6</td><td>22.62</td><td>21.62</td><td>22.37</td><td>23.42</td></tr><tr><td>ces</td><td>27.82</td><td>26.8</td><td>27.47</td><td>26.32</td><td>22.59</td><td>25.18</td><td>26.34</td></tr><tr><td>ckb</td><td>9.88</td><td>8.49</td><td>8.98</td><td>8.22</td><td>8.21</td><td>10.29</td><td>9.63</td></tr><tr><td>cmn</td><td>29.65</td><td>29.18</td><td>29.01</td><td>28.76</td><td>25.79</td><td>29.55</td><td>29.81</td></tr><tr><td>cym</td><td>38.3</td><td>34.05</td><td>37.05</td><td>32.95</td><td>33.71</td><td>37.61</td><td>38.46</td></tr><tr><td>dan</td><td>38.03</td><td>36.91</td><td>37.61</td><td>36.16</td><td>34.72</td><td>39.21</td><td>39.39</td></tr><tr><td>deu</td><td>34.94</td><td>33.07</td><td>33.68</td><td>32.2</td><td>28.57</td><td>32.24</td><td>32.81</td></tr><tr><td>ell</td><td>22.97</td><td>22.13</td><td>22.33</td><td>21.52</td><td>19.35</td><td>22.17</td><td>22.68</td></tr><tr><td>est</td><td>22.26</td><td>19.63</td><td>21.78</td><td>19.55</td><td>17.63</td><td>22.05</td><td>22.39</td></tr><tr><td>fin</td><td>20.65</td><td>18.98</td><td>20.3</td><td>18.4</td><td>15.75</td><td>20.37</td><td>20.3</td></tr><tr><td>fra</td><td>43.48</td><td>42.53</td><td>42.12</td><td>41.18</td><td>37.39</td><td>41.41</td><td>42.18</td></tr><tr><td>ful</td><td>2.19</td><td>1.25</td><td>2.03</td><td>1.27</td><td>0.74</td><td>0.99</td><td>0.43</td></tr><tr><td>gaz</td><td>2.1</td><td>1.84</td><td>3.37</td><td>1.74</td><td>2.81</td><td>5.51</td><td>4.83</td></tr><tr><td>gle</td><td>24.64</td><td>22.48</td><td>24</td><td>22.28</td><td>20.7</td><td>23.25</td><td>24.41</td></tr><tr><td>glg</td><td>30.5</td><td>29.78</td><td>29.98</td><td>28.86</td><td>27.12</td><td>28.94</td><td>29.53</td></tr><tr><td>guj</td><td>19.79</td><td>18.72</td><td>19.44</td><td>18.19</td><td>17.71</td><td>20</td><td>20.57</td></tr><tr><td>hau</td><td>21.76</td><td>20.27</td><td>20.69</td><td>19.36</td><td>-</td><td>-</td><td>-</td></tr><tr><td>heb</td><td>26.43</td><td>23.58</td><td>25.13</td><td>23.03</td><td>19.64</td><td>25.09</td><td>25.93</td></tr><tr><td>hin</td><td>30.2</td><td>29.36</td><td>29.23</td><td>28.15</td><td>27.11</td><td>29.28</td><td>29.01</td></tr><tr><td>hrv</td><td>25.02</td><td>23.66</td><td>24.14</td><td>22.59</td><td>20.98</td><td>23.2</td><td>24.17</td></tr><tr><td>hun</td><td>22.73</td><td>20.41</td><td>22.31</td><td>20.18</td><td>16.72</td><td>20.21</td><td>21.32</td></tr><tr><td>hye</td><td>17.5</td><td>14.64</td><td>17.62</td><td>15.01</td><td>14.81</td><td>16.7</td><td>16.79</td></tr><tr><td>ibo</td><td>14.33</td><td>13.45</td><td>13.91</td><td>12.89</td><td>13.57</td><td>13.92</td><td>14.23</td></tr><tr><td>ind</td><td>38.81</td><td>38.48</td><td>37.39</td><td>37</td><td>33.73</td><td>36.46</td><td>36.67</td></tr><tr><td>isl</td><td>20.42</td><td>16.95</td><td>21.42</td><td>16.96</td><td>15.55</td><td>21.29</td><td>20.58</td></tr><tr><td>ita</td><td>25.97</td><td>25.19</td><td>25.06</td><td>24.04</td><td>21.87</td><td>23.92</td><td>24.32</td></tr><tr><td>jav</td><td>21.81</td><td>20.97</td><td>20.57</td><td>19.67</td><td>19.77</td><td>20.62</td><td>21.14</td></tr><tr><td>jpn</td><td>35.95</td><td>32.87</td><td>35.3</td><td>32.7</td><td>31.87</td><td>34.96</td><td>35.24</td></tr><tr><td>kam</td><td>2.03</td><td>2.9</td><td>2.03</td><td>2.96</td><td>-</td><td>-</td><td>-</td></tr><tr><td>kan</td><td>17.31</td><td>16.08</td><td>16.48</td><td>15.62</td><td>13.45</td><td>15.18</td><td>15.63</td></tr><tr><td>kat</td><td>12.53</td><td>11.53</td><td>12.32</td><td>10.8</td><td>9.82</td><td>12.12</td><td>12.28</td></tr><tr><td>kaz</td><td>18.46</td><td>16.65</td><td>18.12</td><td>16.43</td><td>15.48</td><td>18.89</td><td>19.1</td></tr><tr><td>kea</td><td>19.49</td><td>16.77</td><td>19.26</td><td>17</td><td>-</td><td>-</td><td>-</td></tr><tr><td>khk</td><td>11.22</td><td>9.86</td><td>11.25</td><td>9.93</td><td>9.77</td><td>12.25</td><td>12.36</td></tr><tr><td>khm</td><td>0.53</td><td>0.56</td><td>0.56</td><td>0.49</td><td>0.66</td><td>0.36</td><td>0.55</td></tr><tr><td>kir</td><td>10.29</td><td>10.6</td><td>10.19</td><td>10.34</td><td>9.8</td><td>11.5</td><td>11.8</td></tr><tr><td>kor</td><td>10.41</td><td>8.75</td><td>10.55</td><td>8.59</td><td>10.39</td><td>11.4</td><td>12.82</td></tr><tr><td>lao</td><td>54.34</td><td>53.61</td><td>54.68</td><td>53.41</td><td>54.49</td><td>55.19</td><td>55.66</td></tr><tr><td>lin</td><td>13.54</td><td>13.44</td><td>13.49</td><td>13.46</td><td>-</td><td>-</td><td>-</td></tr><tr><td>lit</td><td>21.54</td><td>19.6</td><td>21.57</td><td>19.09</td><td>16.09</td><td>20.45</td><td>19.82</td></tr><tr><td>ltz</td><td>22.85</td><td>21.06</td><td>22.82</td><td>20.4</td><td>-</td><td>-</td><td>-</td></tr><tr><td>lug</td><td>6.96</td><td>6.16</td><td>7</td><td>6</td><td>6.4</td><td>6.85</td><td>6.85</td></tr><tr><td>luo</td><td>9.41</td><td>9.58</td><td>9.2</td><td>9.66</td><td>9.59</td><td>9.66</td><td>9.63</td></tr><tr><td>lvs</td><td>22.55</td><td>19.01</td><td>22.08</td><td>18.69</td><td>20.09</td><td>24.34</td><td>25.13</td></tr><tr><td>mal</td><td>12.44</td><td>11.94</td><td>12.3</td><td>11.5</td><td>11</td><td>13.87</td><td>13.1</td></tr><tr><td>mar</td><td>14</td><td>12.6</td><td>13.48</td><td>12.68</td><td>11.36</td><td>13.15</td><td>13.86</td></tr><tr><td>mkd</td><td>29.89</td><td>27.66</td><td>29.62</td><td>26.97</td><td>26.53</td><td>28.87</td><td>30.46</td></tr><tr><td>mlt</td><td>24.74</td><td>22.43</td><td>24.07</td><td>22.4</td><td>24.03</td><td>27.2</td><td>28.28</td></tr><tr><td>mri</td><td>17.89</td><td>18.8</td><td>17.24</td><td>18.16</td><td>-</td><td>-</td><td>-</td></tr><tr><td>mya</td><td>39.58</td><td>41.13</td><td>41.22</td><td>41.8</td><td>41.47</td><td>42.52</td><td>45.14</td></tr><tr><td>nld</td><td>25.59</td><td>24.14</td><td>24.78</td><td>23.8</td><td>21.68</td><td>23.82</td><td>24.08</td></tr><tr><td>nob</td><td>28.93</td><td>28.84</td><td>28.44</td><td>28.45</td><td>26.84</td><td>28.96</td><td>29.03</td></tr><tr><td>npi</td><td>13.47</td><td>13.01</td><td>14.5</td><td>13.24</td><td>15.3</td><td>16.49</td><td>16.44</td></tr><tr><td>nso</td><td>19.52</td><td>19.27</td><td>19.3</td><td>19.03</td><td>-</td><td>-</td><td>-</td></tr><tr><td>nya</td><td>10.95</td><td>10.96</td><td>10.71</td><td>10.92</td><td>10.38</td><td>11.06</td><td>11.88</td></tr><tr><td>oci</td><td>30.1</td><td>29.34</td><td>29.25</td><td>28.41</td><td>-</td><td>-</td><td>-</td></tr><tr><td>ory</td><td>13.4</td><td>13.83</td><td>13.34</td><td>13.35</td><td>12.59</td><td>13.75</td><td>14.01</td></tr><tr><td>pan</td><td>22.83</td><td>21.59</td><td>22</td><td>21.21</td><td>19.53</td><td>22.09</td><td>21.71</td></tr><tr><td>pbt</td><td>12.75</td><td>11.52</td><td>12.85</td><td>12.02</td><td>11.14</td><td>12.01</td><td>11.71</td></tr><tr><td>pes</td><td>21.97</td><td>21.06</td><td>21.53</td><td>20.78</td><td>18.32</td><td>20.62</td><td>21.83</td></tr><tr><td>pol</td><td>18.26</td><td>16.87</td><td>17.97</td><td>16.29</td><td>14.59</td><td>17</td><td>18.49</td></tr><tr><td>por</td><td>43</td><td>41.66</td><td>41.13</td><td>40.36</td><td>38.01</td><td>40.56</td><td>42.33</td></tr><tr><td>ron</td><td>31.68</td><td>30.56</td><td>31.24</td><td>29.91</td><td>29.32</td><td>31.98</td><td>33.62</td></tr><tr><td>rus</td><td>27.97</td><td>26.74</td><td>26.98</td><td>26.31</td><td>22.08</td><td>25.91</td><td>26.05</td></tr><tr><td>slk</td><td>28.87</td><td>26.81</td><td>28.52</td><td>25.87</td><td>22.64</td><td>27.12</td><td>28.17</td></tr><tr><td>slv</td><td>24.88</td><td>22.56</td><td>24.6</td><td>22.02</td><td>19.37</td><td>23.23</td><td>23.58</td></tr><tr><td>sna</td><td>7.59</td><td>7.5</td><td>7.05</td><td>7.01</td><td>5.8</td><td>6.88</td><td>7.78</td></tr><tr><td>snd</td><td>20.11</td><td>19.39</td><td>20.1</td><td>19.05</td><td>18.89</td><td>19.51</td><td>19.91</td></tr><tr><td>som</td><td>9.96</td><td>10.31</td><td>10.12</td><td>10.06</td><td>8.5</td><td>9.98</td><td>9.91</td></tr><tr><td>spa</td><td>25.75</td><td>25.7</td><td>25.06</td><td>25.07</td><td>21.14</td><td>23.9</td><td>23.44</td></tr><tr><td>srp</td><td>31.07</td><td>28.24</td><td>30.29</td><td>27.42</td><td>26.77</td><td>29.95</td><td>31.12</td></tr><tr><td>swe</td><td>38.94</td><td>36.99</td><td>38.35</td><td>36.21</td><td>34</td><td>38.41</td><td>39.32</td></tr><tr><td>swh</td><td>28.72</td><td>27.54</td><td>27.21</td><td>26.44</td><td>26.16</td><td>28.64</td><td>28.74</td></tr><tr><td>tam</td><td>15.81</td><td>15.46</td><td>15.7</td><td>15.2</td><td>13.28</td><td>15.54</td><td>15.85</td></tr><tr><td>tel</td><td>20.59</td><td>18.9</td><td>20.45</td><td>18.48</td><td>17.43</td><td>19.57</td><td>20.02</td></tr><tr><td>tgk</td><td>19.49</td><td>17.96</td><td>19.25</td><td>17.85</td><td>16.59</td><td>18.91</td><td>19.3</td></tr><tr><td>tgl</td><td>28.87</td><td>27.87</td><td>27.76</td><td>26.66</td><td>26.1</td><td>28.34</td><td>28.82</td></tr><tr><td>tha</td><td>51.02</td><td>48.18</td><td>51.13</td><td>48.64</td><td>49.8</td><td>50.91</td><td>52.37</td></tr><tr><td>tur</td><td>23.6</td><td>21.49</td><td>23.2</td><td>21.28</td><td>19.36</td><td>22.26</td><td>22.97</td></tr><tr><td>ukr</td><td>25.63</td><td>22.86</td><td>25.25</td><td>22.54</td><td>20.75</td><td>24.39</td><td>24.85</td></tr><tr><td>umb</td><td>0.84</td><td>1.21</td><td>0.79</td><td>1.22</td><td>-</td><td>-</td><td>-</td></tr><tr><td>urd</td><td>21.58</td><td>20.95</td><td>21.56</td><td>20.88</td><td>18.86</td><td>20.62</td><td>20.98</td></tr><tr><td>uzn</td><td>15.83</td><td>13.62</td><td>15.3</td><td>13.25</td><td>12.83</td><td>14.6</td><td>14.44</td></tr><tr><td>vie</td><td>37.06</td><td>36.29</td><td>36.13</td><td>35.78</td><td>32.66</td><td>35.36</td><td>36.04</td></tr><tr><td>wol</td><td>5.16</td><td>4.35</td><td>5.26</td><td>4.43</td><td>-</td><td>-</td><td>-</td></tr><tr><td>xho</td><td>10.84</td><td>10.78</td><td>10.68</td><td>10.24</td><td>-</td><td>-</td><td>-</td></tr><tr><td>yor</td><td>3.47</td><td>3.62</td><td>3.35</td><td>3.8</td><td>4.44</td><td>4.49</td><td>4.4</td></tr><tr><td>yue</td><td>0.25</td><td>0.66</td><td>0.27</td><td>0.62</td><td>0.23</td><td>0.43</td><td>0.24</td></tr><tr><td>zlm</td><td>35.18</td><td>34.23</td><td>34.02</td><td>32.73</td><td>21.45</td><td>34.14</td><td>29.72</td></tr><tr><td>zul</td><td>14.3</td><td>13.49</td><td>13.36</td><td>12.64</td><td>11.86</td><td>13.52</td><td>13.57</td></tr></table>

Table 67 - Fleurs-S2TT eng-X results. We report BLEU scores as described in Appendix H. (part 1/2)

Table 68 - Fleurs-S2TT eng-X results. We report BLEU scores as described in Appendix H. (part 2/2)

<table><tr><td rowspan="2"></td><td colspan="2">WHISPER-LARGE-v2</td><td colspan="2">WHISPER-MEDIUM</td><td rowspan="2">WHISPER LARGE-v2 S2TT</td><td colspan="3">SEAMLESSM4T</td></tr><tr><td>NLLB + 3.3B</td><td>NLLB + 1.3B</td><td>NLLB + 3.3B</td><td>NLLB + 1.3B</td><td>Medium</td><td>Large-v1</td><td>Large-v2</td></tr><tr><td colspan="9">+ YOURTTS</td></tr><tr><td>afr</td><td>34.46</td><td>33.72</td><td>30.59</td><td>30.64</td><td>34.83</td><td>44.92</td><td>39.74</td><td>51.37</td></tr><tr><td>amh</td><td>0.36</td><td>0.39</td><td>0.43</td><td>0.28</td><td>1.66</td><td>18.72</td><td>13.88</td><td>24.86</td></tr><tr><td>arb</td><td>38.37</td><td>35.97</td><td>35.49</td><td>34.12</td><td>25.38</td><td>34.14</td><td>26.47</td><td>37.73</td></tr><tr><td>asm</td><td>2.03</td><td>2.19</td><td>1.04</td><td>0.98</td><td>5.12</td><td>18.78</td><td>16.66</td><td>24.45</td></tr><tr><td>ast</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>27.85</td><td>22.97</td><td>30.62</td></tr><tr><td>azj</td><td>20.42</td><td>19.98</td><td>18.22</td><td>18.21</td><td>13.63</td><td>17.5</td><td>14.86</td><td>20.72</td></tr><tr><td>bel</td><td>16.31</td><td>15.31</td><td>13.85</td><td>13.78</td><td>11.76</td><td>17.53</td><td>13.47</td><td>19.4</td></tr><tr><td>ben</td><td>2.72</td><td>3.1</td><td>1.83</td><td>1.95</td><td>13.87</td><td>25.01</td><td>21</td><td>29.43</td></tr><tr><td>bos</td><td>37.77</td><td>37.57</td><td>35.06</td><td>34.28</td><td>28.58</td><td>36.04</td><td>29.16</td><td>39.82</td></tr><tr><td>bul</td><td>36.45</td><td>35.51</td><td>33.18</td><td>32.27</td><td>28.23</td><td>34.4</td><td>26.87</td><td>37.08</td></tr><tr><td>cat</td><td>44.52</td><td>43.12</td><td>43.79</td><td>41.88</td><td>35.03</td><td>41.21</td><td>33.56</td><td>44.37</td></tr><tr><td>ceb</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>7.17</td><td>5.42</td><td>9.99</td></tr><tr><td>ces</td><td>35.66</td><td>34.43</td><td>33.47</td><td>32.06</td><td>26.85</td><td>33.35</td><td>25.01</td><td>37.29</td></tr><tr><td>ckb</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>22.44</td><td>15.12</td><td>26.94</td></tr><tr><td>cmn</td><td>25.88</td><td>24.25</td><td>25.48</td><td>23.54</td><td>17.94</td><td>20.26</td><td>15.96</td><td>23.95</td></tr><tr><td>cym</td><td>33.5</td><td>31.75</td><td>27.34</td><td>25.82</td><td>11.97</td><td>33.55</td><td>26.63</td><td>38.23</td></tr><tr><td>dan</td><td>40.17</td><td>39.28</td><td>37.37</td><td>35.87</td><td>32.94</td><td>38.4</td><td>31.37</td><td>43.32</td></tr><tr><td>deu</td><td>42.33</td><td>41.6</td><td>41.46</td><td>39.98</td><td>34.9</td><td>37.03</td><td>31.99</td><td>41.12</td></tr><tr><td>ell</td><td>32.33</td><td>31.23</td><td>29.1</td><td>28.09</td><td>22.72</td><td>27.72</td><td>21.49</td><td>30.49</td></tr><tr><td>eng</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>est</td><td>33.19</td><td>31.62</td><td>30.57</td><td>29.58</td><td>17.52</td><td>31.6</td><td>24.06</td><td>35.26</td></tr><tr><td>fin</td><td>33.92</td><td>32.24</td><td>33.18</td><td>30.66</td><td>22.18</td><td>28.05</td><td>21.48</td><td>31.54</td></tr><tr><td>fra</td><td>41.03</td><td>40.01</td><td>40.12</td><td>38.76</td><td>31.84</td><td>35.8</td><td>28.41</td><td>37.31</td></tr><tr><td>ful</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.72</td><td>0.66</td><td>0.85</td></tr><tr><td>gaz</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.47</td><td>0.25</td><td>0.63</td></tr><tr><td>gle</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>11.87</td><td>9.09</td><td>16.28</td></tr><tr><td>glg</td><td>36.15</td><td>35.81</td><td>34.65</td><td>34.25</td><td>27.02</td><td>34.57</td><td>28.95</td><td>37.71</td></tr><tr><td>guj</td><td>9.22</td><td>9.36</td><td>6.66</td><td>6.46</td><td>16.57</td><td>29.14</td><td>25.25</td><td>35.5</td></tr><tr><td>hau</td><td>2.56</td><td>2.38</td><td>2.19</td><td>1.98</td><td>0.58</td><td>0.17</td><td>0.24</td><td>0.56</td></tr><tr><td>heb</td><td>33.51</td><td>31.69</td><td>29.75</td><td>28.37</td><td>20.9</td><td>30.04</td><td>22.57</td><td>35.13</td></tr><tr><td>hin</td><td>29.45</td><td>28.55</td><td>25.72</td><td>24.69</td><td>23.59</td><td>28.34</td><td>22.48</td><td>31.99</td></tr><tr><td>hrv</td><td>33.62</td><td>32.86</td><td>31.29</td><td>30.77</td><td>26.37</td><td>32.2</td><td>25.62</td><td>33.98</td></tr><tr><td>hun</td><td>30.7</td><td>28.37</td><td>28.44</td><td>26.65</td><td>20.72</td><td>25.7</td><td>17.57</td><td>31.16</td></tr><tr><td>hye</td><td>21.92</td><td>20.84</td><td>15.31</td><td>14.28</td><td>14.88</td><td>30.15</td><td>23.22</td><td>34.56</td></tr><tr><td>ibo</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.73</td><td>0.59</td><td>2.43</td></tr><tr><td>ind</td><td>39.2</td><td>38.2</td><td>38.55</td><td>36.81</td><td>28.78</td><td>32.8</td><td>25.44</td><td>38.38</td></tr><tr><td>isl</td><td>18.5</td><td>17.19</td><td>13.48</td><td>14.05</td><td>7.17</td><td>24.71</td><td>19.47</td><td>29.13</td></tr><tr><td>ita</td><td>31.82</td><td>31.52</td><td>31.94</td><td>31.11</td><td>24.17</td><td>27.42</td><td>21.85</td><td>29.49</td></tr><tr><td>jav</td><td>12.06</td><td>11.54</td><td>12.17</td><td>11.11</td><td>5.85</td><td>23.34</td><td>20.34</td><td>29.14</td></tr><tr><td>jpn</td><td>25.49</td><td>24.6</td><td>24.58</td><td>23.33</td><td>18.11</td><td>17.72</td><td>11.97</td><td>21.51</td></tr><tr><td>kam</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>1.8</td><td>1.57</td><td>2.69</td></tr><tr><td>kan</td><td>16.9</td><td>15.69</td><td>2.18</td><td>2.34</td><td>11.96</td><td>24.97</td><td>21.4</td><td>28.31</td></tr><tr><td>kat</td><td>0.22</td><td>0.27</td><td>0.07</td><td>0.12</td><td>1.98</td><td>20.38</td><td>15.41</td><td>24.51</td></tr><tr><td>kaz</td><td>20.81</td><td>20.15</td><td>16.3</td><td>16.48</td><td>5.05</td><td>24.18</td><td>19.94</td><td>28.22</td></tr><tr><td>kea</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>30.5</td><td>21.89</td><td>34.27</td></tr><tr><td>khk</td><td>0.2</td><td>0.17</td><td>0.37</td><td>0.46</td><td>0.75</td><td>17.51</td><td>13.12</td><td>21.69</td></tr><tr><td>khm</td><td>0.66</td><td>0.61</td><td>0.05</td><td>0.03</td><td>5.1</td><td>19.9</td><td>14.24</td><td>24.17</td></tr><tr><td>kir</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>18.83</td><td>15.55</td><td>22.16</td></tr><tr><td>kor</td><td>28.44</td><td>27.13</td><td>27.75</td><td>26.78</td><td>22.01</td><td>20.73</td><td>15.69</td><td>26.04</td></tr><tr><td>lao</td><td>11.47</td><td>10.55</td><td>9.8</td><td>8.5</td><td>10.34</td><td>19.97</td><td>14.92</td><td>26.18</td></tr><tr><td>lin</td><td>6.1</td><td>5.42</td><td>4.37</td><td>4.72</td><td>0.73</td><td>1.14</td><td>0.62</td><td>1.22</td></tr><tr><td>lit</td><td>25.16</td><td>23.98</td><td>22.04</td><td>20.84</td><td>13.42</td><td>22.77</td><td>16</td><td>26.47</td></tr><tr><td>ltz</td><td>13.77</td><td>12.45</td><td>9.93</td><td>9.46</td><td>15.84</td><td>14.77</td><td>9.81</td><td>18.06</td></tr><tr><td>lug</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>17.27</td><td>12.63</td><td>19.99</td></tr><tr><td>luo</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.78</td><td>0.43</td><td>0.84</td></tr><tr><td>lvs</td><td>29.68</td><td>29.01</td><td>27.59</td><td>27.11</td><td>13.87</td><td>30.01</td><td>22.16</td><td>33.08</td></tr><tr><td>mal</td><td>3.75</td><td>3.47</td><td>2.47</td><td>1.96</td><td>17.7</td><td>23.42</td><td>17.8</td><td>29.63</td></tr><tr><td>mar</td><td>15.51</td><td>15.96</td><td>11.39</td><td>11.24</td><td>13.73</td><td>23.3</td><td>19.23</td><td>30.2</td></tr><tr><td>mkd</td><td>37.89</td><td>36.76</td><td>35.62</td><td>34.71</td><td>26.96</td><td>37.08</td><td>29.19</td><td>39.56</td></tr><tr><td>mlt</td><td>16.82</td><td>15.99</td><td>12.28</td><td>12.33</td><td>12.39</td><td>41.28</td><td>32.49</td><td>44.59</td></tr><tr><td>mri</td><td>12.51</td><td>11.91</td><td>6.14</td><td>5.82</td><td>9.65</td><td>1.07</td><td>0.59</td><td>1.15</td></tr><tr><td>mya</td><td>0.27</td><td>0.2</td><td>0.11</td><td>0.11</td><td>0.26</td><td>16.09</td><td>12.5</td><td>19.59</td></tr><tr><td>nld</td><td>32.19</td><td>31.65</td><td>31.37</td><td>30.52</td><td>24.85</td><td>29.2</td><td>22.36</td><td>30.89</td></tr><tr><td>nob</td><td>38.8</td><td>36.49</td><td>36.98</td><td>34.42</td><td>31.17</td><td>36.37</td><td>29.89</td><td>39.3</td></tr><tr><td>npi</td><td>15.78</td><td>15.4</td><td>11.69</td><td>11.16</td><td>16.88</td><td>25.68</td><td>21.13</td><td>31.87</td></tr><tr><td>nso</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>1.86</td><td>1.24</td><td>2.8</td></tr><tr><td>nya</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>18.07</td><td>14.91</td><td>21.08</td></tr><tr><td>oci</td><td>22.81</td><td>21.57</td><td>19.27</td><td>18.27</td><td>19.53</td><td>19.96</td><td>13.75</td><td>24.93</td></tr><tr><td>ory</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>22.86</td><td>18.39</td><td>29.25</td></tr><tr><td>pan</td><td>8.46</td><td>9.94</td><td>5.64</td><td>6.7</td><td>16.13</td><td>26.94</td><td>21.7</td><td>31.76</td></tr><tr><td>pbt</td><td>2.91</td><td>3.28</td><td>0.97</td><td>1.2</td><td>3.23</td><td>12.27</td><td>6.19</td><td>18.99</td></tr><tr><td>pes</td><td>30.12</td><td>28.74</td><td>25.52</td><td>23.96</td><td>18.69</td><td>29.03</td><td>22.45</td><td>33</td></tr><tr><td>pol</td><td>28.92</td><td>27.88</td><td>28.01</td><td>26.82</td><td>20.87</td><td>23.7</td><td>17.77</td><td>26.27</td></tr><tr><td>por</td><td>46.88</td><td>45.48</td><td>46.68</td><td>44.72</td><td>38.9</td><td>41.25</td><td>32.31</td><td>43.62</td></tr><tr><td>ron</td><td>39.6</td><td>39.03</td><td>37.26</td><td>36.41</td><td>30.71</td><td>34.82</td><td>27.87</td><td>38.88</td></tr><tr><td>rus</td><td>34.98</td><td>33.61</td><td>34.46</td><td>33.34</td><td>28</td><td>29.59</td><td>23.32</td><td>33.01</td></tr><tr><td>slk</td><td>36.91</td><td>35.8</td><td>35.88</td><td>33.99</td><td>26.15</td><td>34.6</td><td>26.09</td><td>36.37</td></tr><tr><td>slv</td><td>27.42</td><td>26.5</td><td>23.81</td><td>23</td><td>16.74</td><td>25.79</td><td>18.65</td><td>29.1</td></tr><tr><td>sna</td><td>4.06</td><td>3.92</td><td>3.45</td><td>3.32</td><td>1.23</td><td>2.44</td><td>1.76</td><td>3.52</td></tr><tr><td>snd</td><td>5.23</td><td>5.54</td><td>2.64</td><td>2.47</td><td>5.73</td><td>8.14</td><td>6.32</td><td>10.84</td></tr><tr><td>som</td><td>0.5</td><td>0.45</td><td>0.53</td><td>0.42</td><td>0.2</td><td>15.27</td><td>11.44</td><td>19</td></tr><tr><td>spa</td><td>30.91</td><td>29.6</td><td>30.11</td><td>29.01</td><td>23.37</td><td>25.9</td><td>20.7</td><td>28</td></tr><tr><td>srp</td><td>40.25</td><td>38.14</td><td>37.46</td><td>36.67</td><td>31.59</td><td>38.52</td><td>27.55</td><td>41.72</td></tr><tr><td>swe</td><td>44.18</td><td>42.13</td><td>42.6</td><td>41.34</td><td>35.9</td><td>36.78</td><td>30.18</td><td>42.01</td></tr><tr><td>swh</td><td>24.8</td><td>24.08</td><td>19.24</td><td>18.85</td><td>6.7</td><td>27.73</td><td>22.46</td><td>34.49</td></tr><tr><td>tam</td><td>20.25</td><td>19</td><td>15.3</td><td>15.46</td><td>9.4</td><td>17.02</td><td>11.82</td><td>24.92</td></tr><tr><td>tel</td><td>2.46</td><td>2.26</td><td>1.63</td><td>1.55</td><td>12.89</td><td>24.21</td><td>19.78</td><td>28.8</td></tr><tr><td>tgk</td><td>6.78</td><td>7.7</td><td>11.79</td><td>11.51</td><td>13.92</td><td>27.72</td><td>22.21</td><td>31.38</td></tr><tr><td>tgl</td><td>38.63</td><td>36.6</td><td>36.3</td><td>35.65</td><td>23.59</td><td>24.42</td><td>18.3</td><td>29.35</td></tr><tr><td>tha</td><td>20.96</td><td>19.64</td><td>18.55</td><td>17</td><td>15.5</td><td>19.5</td><td>13.08</td><td>24.37</td></tr><tr><td>tur</td><td>36.94</td><td>35.21</td><td>36.42</td><td>34.23</td><td>27.36</td><td>27.61</td><td>21.02</td><td>33.48</td></tr><tr><td>ukr</td><td>37.23</td><td>36.71</td><td>35.97</td><td>35.81</td><td>29.13</td><td>32.86</td><td>25.61</td><td>36.9</td></tr><tr><td>umb</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.29</td><td>0.28</td><td>0.73</td></tr><tr><td>urd</td><td>27.37</td><td>26.62</td><td>22.91</td><td>22.13</td><td>17.29</td><td>24.61</td><td>18.74</td><td>27.53</td></tr><tr><td>uzn</td><td>6.69</td><td>6.77</td><td>4.17</td><td>4.34</td><td>5.54</td><td>22.28</td><td>15.93</td><td>27.34</td></tr><tr><td>vie</td><td>28.3</td><td>26.5</td><td>26.52</td><td>24.31</td><td>21</td><td>22.1</td><td>17.2</td><td>28.02</td></tr><tr><td>wol</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.79</td><td>0.78</td><td>1.39</td></tr><tr><td>xho</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>3.56</td><td>2.48</td><td>8.08</td></tr><tr><td>yor</td><td>2.63</td><td>2.55</td><td>0.94</td><td>1.06</td><td>0.92</td><td>14.05</td><td>11.86</td><td>16.12</td></tr><tr><td>yue</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>13.84</td><td>7.45</td><td>19.76</td></tr><tr><td>zlm</td><td>37.52</td><td>36.43</td><td>36.11</td><td>35.21</td><td>26.22</td><td>31.89</td><td>25.58</td><td>35.85</td></tr><tr><td>zul</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>5.96</td><td>2.94</td><td>11.42</td></tr></table>

Table 69 - Fleurs-S2ST X-eng results. We report ASR-BLEU scores as described in Appendix H. (part 1/2)

Table 70 - Fleurs-S2ST X-eng results. We report ASR-BLEU scores as described in Appendix H. (part 2/2)

<table><tr><td rowspan="3"></td><td colspan="2">WHISPER-LARGE-v2</td><td colspan="2">WHISPER-MEDIUM</td><td colspan="3">SEAMLESSM4T</td></tr><tr><td>NLLB+3.3B</td><td>NLLB+1.3B</td><td>NLLB+3.3B</td><td>NLLB+1.3B</td><td>Medium</td><td>Large-v1</td><td>Large-v2</td></tr><tr><td colspan="7">+ MMS&#x27;s TTS</td></tr><tr><td>arb</td><td>18.3</td><td>18.1</td><td>17.8</td><td>18.0</td><td>12.9</td><td>7.3</td><td>23.8</td></tr><tr><td>ben</td><td>0.2</td><td>0.2</td><td>0.2</td><td>0.1</td><td>0.3</td><td>0.4</td><td>0.6</td></tr><tr><td>cat</td><td>32.7</td><td>32.0</td><td>32.1</td><td>32.0</td><td>34.6</td><td>22.2</td><td>38.0</td></tr><tr><td>ces</td><td>-</td><td>-</td><td>-</td><td>-</td><td>16.8</td><td>11.7</td><td>22.1</td></tr><tr><td>cmn</td><td>-</td><td>-</td><td>-</td><td>-</td><td>16.9</td><td>13.2</td><td>25.8</td></tr><tr><td>cym</td><td>25.2</td><td>23.7</td><td>25.4</td><td>23.1</td><td>23.2</td><td>12.3</td><td>27.9</td></tr><tr><td>dan</td><td>-</td><td>-</td><td>-</td><td>-</td><td>28.9</td><td>13.0</td><td>33.8</td></tr><tr><td>deu</td><td>29.4</td><td>27.8</td><td>29.0</td><td>27.4</td><td>23.9</td><td>20.2</td><td>32.0</td></tr><tr><td>est</td><td>-</td><td>-</td><td>-</td><td>-</td><td>9.4</td><td>2.3</td><td>12.3</td></tr><tr><td>fin</td><td>15.0</td><td>13.2</td><td>14.8</td><td>12.9</td><td>12.4</td><td>4.5</td><td>16.9</td></tr><tr><td>fra</td><td>43.1</td><td>41.9</td><td>42.1</td><td>40.8</td><td>40.3</td><td>34.0</td><td>45.1</td></tr><tr><td>hin</td><td>33.1</td><td>32.8</td><td>33.4</td><td>32.2</td><td>28.2</td><td>27.8</td><td>38.0</td></tr><tr><td>ind</td><td>34.0</td><td>33.5</td><td>32.9</td><td>33.0</td><td>30.5</td><td>23.2</td><td>39.4</td></tr><tr><td>ita</td><td>-</td><td>-</td><td>-</td><td>-</td><td>22.2</td><td>18.7</td><td>25.6</td></tr><tr><td>jpn</td><td>-</td><td>-</td><td>-</td><td>-</td><td>32.2</td><td>16.7</td><td>36.2</td></tr><tr><td>kor</td><td>8.0</td><td>7.0</td><td>8.2</td><td>6.9</td><td>6.1</td><td>2.9</td><td>10.3</td></tr><tr><td>mlt</td><td>-</td><td>-</td><td>-</td><td>-</td><td>4.2</td><td>2.7</td><td>4.4</td></tr><tr><td>nld</td><td>19.7</td><td>18.8</td><td>19.1</td><td>18.7</td><td>20.4</td><td>13.6</td><td>24.3</td></tr><tr><td>pes</td><td>8.6</td><td>7.8</td><td>8.4</td><td>8.1</td><td>12.8</td><td>10.5</td><td>16.2</td></tr><tr><td>pol</td><td>14.6</td><td>13.3</td><td>14.7</td><td>13.0</td><td>10.8</td><td>7.6</td><td>16.7</td></tr><tr><td>por</td><td>41.9</td><td>40.7</td><td>40.5</td><td>39.6</td><td>35.3</td><td>28.8</td><td>42.6</td></tr><tr><td>ron</td><td>28.3</td><td>27.1</td><td>27.8</td><td>26.7</td><td>27.7</td><td>21.8</td><td>32.7</td></tr><tr><td>rus</td><td>21.5</td><td>20.7</td><td>20.3</td><td>20.3</td><td>18.3</td><td>13.0</td><td>23.4</td></tr><tr><td>slk</td><td>-</td><td>-</td><td>-</td><td>-</td><td>17.7</td><td>9.4</td><td>23.3</td></tr><tr><td>spa</td><td>24.2</td><td>24.0</td><td>23.7</td><td>23.9</td><td>22.5</td><td>18.7</td><td>23.9</td></tr><tr><td>swe</td><td>33.6</td><td>31.2</td><td>32.9</td><td>31.1</td><td>30.5</td><td>20.3</td><td>36.2</td></tr><tr><td>swh</td><td>10.6</td><td>11.1</td><td>10.7</td><td>11.1</td><td>12.9</td><td>9.6</td><td>16.3</td></tr><tr><td>tel</td><td>0.4</td><td>0.1</td><td>0.4</td><td>0.3</td><td>4.1</td><td>3.7</td><td>6.1</td></tr><tr><td>tgl</td><td>22.1</td><td>21.4</td><td>21.5</td><td>20.4</td><td>21.0</td><td>15.4</td><td>27.1</td></tr><tr><td>tha</td><td>41.0</td><td>39.0</td><td>41.1</td><td>39.4</td><td>39.2</td><td>35.2</td><td>45.6</td></tr><tr><td>tur</td><td>19.2</td><td>17.6</td><td>19.4</td><td>17.6</td><td>18.2</td><td>13.3</td><td>22.1</td></tr><tr><td>ukr</td><td>17.9</td><td>16.6</td><td>18.9</td><td>15.9</td><td>17.3</td><td>8.6</td><td>22.4</td></tr><tr><td>urd</td><td>16.2</td><td>16.2</td><td>16.8</td><td>15.6</td><td>17.6</td><td>15.6</td><td>20.4</td></tr><tr><td>uzn</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.5</td><td>0.4</td><td>0.7</td></tr><tr><td>vie</td><td>30.7</td><td>29.9</td><td>30.2</td><td>30.2</td><td>22.1</td><td>19.8</td><td>31.0</td></tr></table>

Table 71 - Fleurs-S2ST eng-X results. We report ASR-BLEU scores as described in Appendix H.

## J SeamlessExpressive

### J.1 Data

<table><tr><td rowspan="2" colspan="3"></td><td colspan="2">mExpresso</td><td colspan="2">mDRAL</td><td colspan="2">FLEURS</td></tr><tr><td>Dev</td><td>Test</td><td>Dev</td><td>Test</td><td>Dev</td><td>Test</td></tr><tr><td rowspan="20">eng-X</td><td rowspan="4">eng → cmn</td><td>Sample #</td><td>2369</td><td>5003</td><td>559</td><td>394</td><td>394</td><td>646</td></tr><tr><td>Hours</td><td>2.12</td><td>4.80</td><td>0.36</td><td>0.23</td><td>1.05</td><td>1.77</td></tr><tr><td>Total # Speakers</td><td>1</td><td>2</td><td>13</td><td>13</td><td>-</td><td>-</td></tr><tr><td>Total # Male Speakers</td><td>1</td><td>1</td><td>3</td><td>3</td><td>-</td><td>-</td></tr><tr><td rowspan="4">eng → deu</td><td>Sample #</td><td>4420</td><td>5733</td><td>486</td><td>539</td><td>387</td><td>641</td></tr><tr><td>Hours</td><td>3.90</td><td>5.62</td><td>0.72</td><td>0.80</td><td>1.02</td><td>1.75</td></tr><tr><td>Total # Speakers</td><td>2</td><td>2</td><td>9</td><td>9</td><td>-</td><td>-</td></tr><tr><td>Total # Male Speakers</td><td>1</td><td>1</td><td>4</td><td>4</td><td>-</td><td>-</td></tr><tr><td rowspan="4">eng → fra</td><td>Sample #</td><td>4770</td><td>5742</td><td>679</td><td>324</td><td>363</td><td>612</td></tr><tr><td>Hours</td><td>4.20</td><td>5.64</td><td>0.48</td><td>0.21</td><td>0.95</td><td>1.67</td></tr><tr><td>Total # Speakers</td><td>2</td><td>2</td><td>7</td><td>8</td><td>-</td><td>-</td></tr><tr><td>Total # Male Speakers</td><td>1</td><td>1</td><td>3</td><td>3</td><td>-</td><td>-</td></tr><tr><td rowspan="4">eng → ita</td><td>Sample #</td><td>4413</td><td>5756</td><td>404</td><td>606</td><td>386</td><td>640</td></tr><tr><td>Hours</td><td>3.93</td><td>5.65</td><td>0.63</td><td>0.94</td><td>1.02</td><td>1.75</td></tr><tr><td>Total # Speakers</td><td>2</td><td>2</td><td>14</td><td>15</td><td>-</td><td>-</td></tr><tr><td>Total # Male Speakers</td><td>1</td><td>1</td><td>4</td><td>5</td><td>-</td><td>-</td></tr><tr><td rowspan="4">eng → spa</td><td>Sample #</td><td>4758</td><td>5703</td><td>587</td><td>430</td><td>394</td><td>643</td></tr><tr><td>Hours</td><td>4.17</td><td>5.56</td><td>0.42</td><td>0.29</td><td>1.05</td><td>1.76</td></tr><tr><td>Total # Speakers</td><td>2</td><td>2</td><td>10</td><td>10</td><td>-</td><td>-</td></tr><tr><td>Total # Male Speakers</td><td>1</td><td>1</td><td>4</td><td>4</td><td>-</td><td>-</td></tr><tr><td rowspan="20">X-eng</td><td rowspan="4">cmn → eng</td><td>Sample #</td><td>2369</td><td>5003</td><td>559</td><td>394</td><td>409</td><td>945</td></tr><tr><td>Hours</td><td>3.51</td><td>6.40</td><td>0.35</td><td>0.22</td><td>1.27</td><td>3.07</td></tr><tr><td>Total # Speakers</td><td>1</td><td>2</td><td>13</td><td>13</td><td>-</td><td>-</td></tr><tr><td>Total # Male Speakers</td><td>0</td><td>1</td><td>3</td><td>3</td><td>-</td><td>-</td></tr><tr><td rowspan="4">deu → eng</td><td>Sample #</td><td>4420</td><td>5733</td><td>486</td><td>539</td><td>363</td><td>862</td></tr><tr><td>Hours</td><td>4.85</td><td>7.21</td><td>0.83</td><td>0.92</td><td>1.26</td><td>3.15</td></tr><tr><td>Total # Speakers</td><td>2</td><td>2</td><td>9</td><td>9</td><td>-</td><td>-</td></tr><tr><td>Total # Male Speakers</td><td>1</td><td>1</td><td>4</td><td>4</td><td>-</td><td>-</td></tr><tr><td rowspan="4">fra → eng</td><td>Sample #</td><td>4770</td><td>5742</td><td>679</td><td>324</td><td>289</td><td>676</td></tr><tr><td>Hours</td><td>5.31</td><td>6.82</td><td>0.50</td><td>0.24</td><td>0.80</td><td>1.95</td></tr><tr><td>Total # Speakers</td><td>2</td><td>2</td><td>7</td><td>8</td><td>-</td><td>-</td></tr><tr><td>Total # Male Speakers</td><td>1</td><td>1</td><td>3</td><td>3</td><td>-</td><td>-</td></tr><tr><td rowspan="4">ita → eng</td><td>Sample #</td><td>4413</td><td>5756</td><td>404</td><td>606</td><td>391</td><td>865</td></tr><tr><td>Hours</td><td>5.86</td><td>6.64</td><td>0.68</td><td>0.99</td><td>1.55</td><td>3.52</td></tr><tr><td>Total # Speakers</td><td>2</td><td>2</td><td>14</td><td>15</td><td>-</td><td>-</td></tr><tr><td>Total # Male Speakers</td><td>1</td><td>1</td><td>4</td><td>5</td><td>-</td><td>-</td></tr><tr><td rowspan="4">spa → eng</td><td>Sample #</td><td>4758</td><td>5703</td><td>587</td><td>430</td><td>408</td><td>908</td></tr><tr><td>Hours</td><td>5.20</td><td>6.95</td><td>0.46</td><td>0.32</td><td>1.35</td><td>3.09</td></tr><tr><td>Total # Speakers</td><td>2</td><td>2</td><td>10</td><td>10</td><td>-</td><td>-</td></tr><tr><td>Total # Male Speakers</td><td>1</td><td>1</td><td>4</td><td>4</td><td>-</td><td>-</td></tr></table>

Table 72 - Descriptive statistics of dev and test splits for mExpresso, mDRAL and FLEURS domains on the language pair level. Note that we do not have speaker information for FLEURs so these rows are left empty.

Evaluation data. We report the detailed statistics of the evaluation data used in expressive speech-to-speech translation in Table 72, and it provides a breakdown of data sizes into each language direction.

Unit Voicebox. We provide empirical details of pre-training and finetuning UNIT VOICEBOX. The model was built on 2 convolution layers and 24 Transformer layers with a hidden dimension of 1024 and a feedforward dimension of 4096. It has a total of 329M parameters. During pretraining, UNIT VOICEBOX was trained to predict the masked spectrogram given speech and the corresponding XLS-R units. The pretraining data is listed in Table 17, and we dealt with data imbalance across languages by upsampling data in each language to the same amount as English speech.

For the purpose of data augmentation, we further finetuned UNIT VOICEBOX on multilingual emotion data so that it could generate more expressive speech for PROSODY UNITY2 training.

### J.2 Experimental Setup

We provide the full results of mExpresso in Table 73, mDRAL in Table 74, and FLEURS in Table 75.

<table><tr><td>cmn-eng</td><td colspan="3">Dev</td><td colspan="3">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td></tr><tr><td>1</td><td>19.11</td><td>2.65</td><td>0.52</td><td>23.92</td><td>2.79</td><td>0.29</td></tr><tr><td>2</td><td>22.85</td><td>1.69</td><td>0.13</td><td>25.10</td><td>1.99</td><td>0.13</td></tr><tr><td>3</td><td>22.24</td><td>2.38</td><td>0.59</td><td>24.88</td><td>2.59</td><td>0.26</td></tr><tr><td>4</td><td>23.25</td><td>2.96</td><td>0.78</td><td>27.14</td><td>3.11</td><td>0.54</td></tr><tr><td>5</td><td>23.58</td><td>3.08</td><td>0.82</td><td>26.86</td><td>3.15</td><td>0.56</td></tr><tr><td>deu-eng</td><td colspan="3">Dev</td><td colspan="3">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td></tr><tr><td>1</td><td>34.64</td><td>2.95</td><td>0.36</td><td>29.60</td><td>2.74</td><td>0.39</td></tr><tr><td>2</td><td>38.41</td><td>2.41</td><td>0.10</td><td>33.09</td><td>2.20</td><td>0.07</td></tr><tr><td>3</td><td>38.25</td><td>2.98</td><td>0.29</td><td>32.44</td><td>2.79</td><td>0.35</td></tr><tr><td>4</td><td>43.96</td><td>3.16</td><td>0.70</td><td>37.33</td><td>3.16</td><td>0.70</td></tr><tr><td>5</td><td>43.94</td><td>3.21</td><td>0.71</td><td>36.54</td><td>3.18</td><td>0.71</td></tr><tr><td>fra-eng</td><td colspan="3">Dev</td><td colspan="3">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td></tr><tr><td>1</td><td>31.62</td><td>3.05</td><td>0.35</td><td>32.09</td><td>2.83</td><td>0.32</td></tr><tr><td>2</td><td>34.89</td><td>2.36</td><td>0.11</td><td>34.35</td><td>2.10</td><td>0.16</td></tr><tr><td>3</td><td>34.93</td><td>3.13</td><td>0.33</td><td>34.33</td><td>2.70</td><td>0.26</td></tr><tr><td>4</td><td>41.04</td><td>3.35</td><td>0.70</td><td>38.91</td><td>3.06</td><td>0.54</td></tr><tr><td>5</td><td>40.98</td><td>3.46</td><td>0.69</td><td>38.91</td><td>3.10</td><td>0.47</td></tr><tr><td>ita-eng</td><td colspan="3">Dev</td><td colspan="3">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td></tr><tr><td>1</td><td>29.12</td><td>2.95</td><td>0.40</td><td>32.32</td><td>2.94</td><td>0.37</td></tr><tr><td>2</td><td>33.02</td><td>2.21</td><td>0.12</td><td>35.68</td><td>2.25</td><td>0.01</td></tr><tr><td>3</td><td>32.77</td><td>2.86</td><td>0.33</td><td>35.35</td><td>2.94</td><td>0.25</td></tr><tr><td>4</td><td>39.39</td><td>3.16</td><td>0.69</td><td>41.69</td><td>3.21</td><td>0.74</td></tr><tr><td>5</td><td>38.75</td><td>3.25</td><td>0.70</td><td>41.72</td><td>3.27</td><td>0.75</td></tr><tr><td>spa-eng</td><td colspan="3">Dev</td><td colspan="3">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td></tr><tr><td>1</td><td>38.34</td><td>3.08</td><td>0.43</td><td>41.83</td><td>2.84</td><td>0.36</td></tr><tr><td>2</td><td>43.20</td><td>2.45</td><td>0.04</td><td>44.14</td><td>2.24</td><td>0.04</td></tr><tr><td>3</td><td>42.91</td><td>3.21</td><td>0.36</td><td>44.36</td><td>2.80</td><td>0.25</td></tr><tr><td>4</td><td>48.67</td><td>3.47</td><td>0.70</td><td>51.29</td><td>3.17</td><td>0.67</td></tr><tr><td>5</td><td>48.46</td><td>3.52</td><td>0.72</td><td>50.98</td><td>3.19</td><td>0.68</td></tr><tr><td>eng-cmn</td><td colspan="3">Dev</td><td colspan="3">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td></tr><tr><td>1</td><td>26.36</td><td>2.96</td><td>0.23</td><td>24.02</td><td>2.92</td><td>0.30</td></tr><tr><td>2</td><td>26.85</td><td>2.69</td><td>-0.03</td><td>24.31</td><td>2.56</td><td>-0.02</td></tr><tr><td>3</td><td>27.16</td><td>3.31</td><td>0.14</td><td>23.86</td><td>3.10</td><td>0.19</td></tr><tr><td>4</td><td>26.80</td><td>3.16</td><td>0.55</td><td>25.43</td><td>3.02</td><td>0.52</td></tr><tr><td>5</td><td>26.82</td><td>3.18</td><td>0.54</td><td>25.09</td><td>2.99</td><td>0.52</td></tr><tr><td>eng-deu</td><td colspan="3">Dev</td><td colspan="3">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td></tr><tr><td>1</td><td>28.94</td><td>2.91</td><td>0.44</td><td>21.01</td><td>2.82</td><td>0.43</td></tr><tr><td>2</td><td>32.45</td><td>2.66</td><td>0.19</td><td>23.13</td><td>2.40</td><td>0.14</td></tr><tr><td>3</td><td>32.11</td><td>3.15</td><td>0.27</td><td>23.00</td><td>2.92</td><td>0.35</td></tr><tr><td>4</td><td>37.07</td><td>3.29</td><td>0.71</td><td>27.43</td><td>3.20</td><td>0.72</td></tr><tr><td>5</td><td>36.82</td><td>3.31</td><td>0.72</td><td>27.46</td><td>3.13</td><td>0.72</td></tr><tr><td>eng-fra</td><td colspan="3">Dev</td><td colspan="3">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td></tr><tr><td>1</td><td>33.80</td><td>2.98</td><td>0.43</td><td>32.59</td><td>2.87</td><td>0.39</td></tr><tr><td>2</td><td>34.69</td><td>2.72</td><td>0.11</td><td>33.82</td><td>2.48</td><td>0.09</td></tr><tr><td>3</td><td>34.26</td><td>3.16</td><td>0.24</td><td>33.11</td><td>2.89</td><td>0.27</td></tr><tr><td>4</td><td>37.96</td><td>3.28</td><td>0.69</td><td>38.36</td><td>3.20</td><td>0.66</td></tr><tr><td>5</td><td>37.83</td><td>3.28</td><td>0.68</td><td>38.35</td><td>3.12</td><td>0.66</td></tr><tr><td>eng-ita</td><td colspan="3">Dev</td><td colspan="3">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td></tr><tr><td>1</td><td>31.55</td><td>2.98</td><td>0.37</td><td>28.89</td><td>2.84</td><td>0.37</td></tr><tr><td>2</td><td>33.79</td><td>2.72</td><td>0.16</td><td>31.91</td><td>2.39</td><td>0.14</td></tr><tr><td>3</td><td>33.92</td><td>3.18</td><td>0.30</td><td>31.67</td><td>2.92</td><td>0.35</td></tr><tr><td>4</td><td>39.97</td><td>3.30</td><td>0.74</td><td>37.80</td><td>3.19</td><td>0.69</td></tr><tr><td>5</td><td>39.88</td><td>3.31</td><td>0.73</td><td>37.51</td><td>3.12</td><td>0.68</td></tr><tr><td>eng-spa</td><td colspan="3">Dev</td><td colspan="3">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td><td>ASR-BLEU</td><td>AutoPCP</td><td>Rate</td></tr><tr><td>1</td><td>35.81</td><td>3.03</td><td>0.43</td><td>36.92</td><td>2.91</td><td>0.43</td></tr><tr><td>2</td><td>36.96</td><td>2.61</td><td>0.09</td><td>38.57</td><td>2.35</td><td>0.09</td></tr><tr><td>3</td><td>37.60</td><td>3.10</td><td>0.27</td><td>38.69</td><td>2.84</td><td>0.30</td></tr><tr><td>4</td><td>42.33</td><td>3.37</td><td>0.70</td><td>42.88</td><td>3.25</td><td>0.67</td></tr><tr><td>5</td><td>42.31</td><td>3.38</td><td>0.70</td><td>42.63</td><td>3.18</td><td>0.67</td></tr></table>

Table 73 - Empirical results on mExpresso dev and test sets.

### J.3 Semantic and prosodic data ablation

<table><tr><td>cmn-eng</td><td colspan="5">Dev</td><td colspan="5">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td></tr><tr><td>1</td><td>27.50</td><td>0.30</td><td>2.81</td><td>0.26</td><td>0.16</td><td>24.60</td><td>0.29</td><td>2.76</td><td>0.09</td><td>0.16</td></tr><tr><td>2</td><td>30.99</td><td>0.08</td><td>2.54</td><td>0.13</td><td>0.10</td><td>26.63</td><td>0.06</td><td>2.44</td><td>0.06</td><td>0.06</td></tr><tr><td>3</td><td>30.88</td><td>0.26</td><td>3.05</td><td>0.14</td><td>0.09</td><td>26.15</td><td>0.26</td><td>2.97</td><td>0.09</td><td>0.06</td></tr><tr><td>4</td><td>28.81</td><td>0.33</td><td>3.20</td><td>0.57</td><td>0.31</td><td>28.06</td><td>0.31</td><td>3.12</td><td>0.47</td><td>0.24</td></tr><tr><td>5</td><td>28.79</td><td>0.27</td><td>3.27</td><td>0.56</td><td>0.33</td><td>28.09</td><td>0.27</td><td>3.23</td><td>0.49</td><td>0.24</td></tr><tr><td>deu-eng</td><td colspan="5">Dev</td><td colspan="5">Test</td></tr><tr><td>1</td><td>42.19</td><td>0.34</td><td>2.73</td><td>0.16</td><td>0.31</td><td>41.22</td><td>0.39</td><td>2.71</td><td>0.36</td><td>0.37</td></tr><tr><td>2</td><td>42.71</td><td>0.06</td><td>2.04</td><td>0.13</td><td>0.13</td><td>41.95</td><td>0.09</td><td>2.01</td><td>0.20</td><td>0.16</td></tr><tr><td>3</td><td>42.35</td><td>0.29</td><td>2.66</td><td>0.08</td><td>0.17</td><td>41.62</td><td>0.35</td><td>2.62</td><td>0.25</td><td>0.22</td></tr><tr><td>4</td><td>42.94</td><td>0.39</td><td>3.12</td><td>0.67</td><td>0.43</td><td>42.68</td><td>0.44</td><td>3.03</td><td>0.76</td><td>0.51</td></tr><tr><td>5</td><td>43.00</td><td>0.29</td><td>3.10</td><td>0.66</td><td>0.44</td><td>42.48</td><td>0.35</td><td>3.04</td><td>0.75</td><td>0.52</td></tr><tr><td>fra-eng</td><td colspan="5">Dev</td><td colspan="5">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td></tr><tr><td>1</td><td>36.64</td><td>0.35</td><td>2.83</td><td>0.25</td><td>0.33</td><td>40.03</td><td>0.32</td><td>2.80</td><td>0.26</td><td>0.29</td></tr><tr><td>2</td><td>38.38</td><td>0.03</td><td>2.48</td><td>0.08</td><td>0.23</td><td>41.40</td><td>0.03</td><td>2.37</td><td>0.14</td><td>0.17</td></tr><tr><td>3</td><td>38.59</td><td>0.28</td><td>3.11</td><td>0.08</td><td>0.26</td><td>41.38</td><td>0.22</td><td>2.90</td><td>0.13</td><td>0.18</td></tr><tr><td>4</td><td>38.79</td><td>0.36</td><td>3.25</td><td>0.57</td><td>0.45</td><td>41.77</td><td>0.32</td><td>3.20</td><td>0.62</td><td>0.46</td></tr><tr><td>5</td><td>38.75</td><td>0.29</td><td>3.33</td><td>0.59</td><td>0.45</td><td>41.81</td><td>0.24</td><td>3.28</td><td>0.64</td><td>0.46</td></tr><tr><td>ita-eng</td><td colspan="5">Dev</td><td colspan="5">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td></tr><tr><td>1</td><td>36.62</td><td>0.34</td><td>2.79</td><td>0.19</td><td>0.31</td><td>35.57</td><td>0.33</td><td>2.83</td><td>0.25</td><td>0.32</td></tr><tr><td>2</td><td>36.81</td><td>0.04</td><td>2.11</td><td>0.04</td><td>0.12</td><td>35.82</td><td>0.04</td><td>2.13</td><td>0.14</td><td>0.15</td></tr><tr><td>3</td><td>36.52</td><td>0.28</td><td>2.65</td><td>0.06</td><td>0.18</td><td>35.80</td><td>0.26</td><td>2.77</td><td>0.12</td><td>0.19</td></tr><tr><td>4</td><td>37.47</td><td>0.38</td><td>3.05</td><td>0.52</td><td>0.42</td><td>35.03</td><td>0.36</td><td>3.05</td><td>0.67</td><td>0.42</td></tr><tr><td>5</td><td>37.58</td><td>0.29</td><td>3.12</td><td>0.53</td><td>0.43</td><td>35.14</td><td>0.27</td><td>3.10</td><td>0.66</td><td>0.43</td></tr><tr><td>spa-eng</td><td colspan="5">Dev</td><td colspan="5">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td></tr><tr><td>1</td><td>47.40</td><td>0.32</td><td>2.86</td><td>0.17</td><td>0.15</td><td>42.03</td><td>0.32</td><td>2.82</td><td>0.24</td><td>0.16</td></tr><tr><td>2</td><td>52.12</td><td>0.05</td><td>2.52</td><td>0.11</td><td>0.15</td><td>48.29</td><td>0.05</td><td>2.61</td><td>0.12</td><td>0.16</td></tr><tr><td>3</td><td>52.03</td><td>0.24</td><td>3.04</td><td>0.15</td><td>0.16</td><td>47.99</td><td>0.25</td><td>3.08</td><td>0.14</td><td>0.17</td></tr><tr><td>4</td><td>53.16</td><td>0.34</td><td>3.25</td><td>0.59</td><td>0.34</td><td>53.11</td><td>0.34</td><td>3.24</td><td>0.62</td><td>0.29</td></tr><tr><td>5</td><td>53.37</td><td>0.26</td><td>3.29</td><td>0.59</td><td>0.35</td><td>53.36</td><td>0.27</td><td>3.28</td><td>0.64</td><td>0.29</td></tr><tr><td>eng-cmn</td><td colspan="5">Dev</td><td colspan="5">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td></tr><tr><td>1</td><td>17.51</td><td>0.37</td><td>2.78</td><td>0.15</td><td>0.14</td><td>19.90</td><td>0.36</td><td>2.74</td><td>0.14</td><td>0.11</td></tr><tr><td>2</td><td>21.22</td><td>0.07</td><td>2.56</td><td>-0.07</td><td>0.15</td><td>23.69</td><td>0.06</td><td>2.50</td><td>-0.00</td><td>0.06</td></tr><tr><td>3</td><td>19.42</td><td>0.35</td><td>2.99</td><td>-0.06</td><td>0.07</td><td>20.86</td><td>0.33</td><td>2.90</td><td>0.01</td><td>0.04</td></tr><tr><td>4</td><td>28.36</td><td>0.36</td><td>2.98</td><td>0.44</td><td>0.24</td><td>28.44</td><td>0.33</td><td>2.92</td><td>0.49</td><td>0.21</td></tr><tr><td>5</td><td>27.96</td><td>0.34</td><td>3.00</td><td>0.44</td><td>0.26</td><td>27.62</td><td>0.31</td><td>2.93</td><td>0.48</td><td>0.22</td></tr><tr><td>eng-deu</td><td colspan="5">Dev</td><td colspan="5">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td></tr><tr><td>1</td><td>21.99</td><td>0.43</td><td>2.60</td><td>0.16</td><td>0.26</td><td>25.82</td><td>0.46</td><td>2.55</td><td>0.29</td><td>0.30</td></tr><tr><td>2</td><td>23.45</td><td>0.02</td><td>2.16</td><td>0.15</td><td>0.10</td><td>27.53</td><td>0.07</td><td>2.19</td><td>0.07</td><td>0.19</td></tr><tr><td>3</td><td>23.41</td><td>0.37</td><td>2.70</td><td>0.10</td><td>0.10</td><td>27.58</td><td>0.42</td><td>2.74</td><td>0.14</td><td>0.18</td></tr><tr><td>4</td><td>33.06</td><td>0.49</td><td>2.97</td><td>0.56</td><td>0.41</td><td>32.44</td><td>0.53</td><td>2.91</td><td>0.69</td><td>0.45</td></tr><tr><td>5</td><td>33.05</td><td>0.37</td><td>2.93</td><td>0.57</td><td>0.41</td><td>32.08</td><td>0.42</td><td>2.92</td><td>0.70</td><td>0.46</td></tr><tr><td>eng-fra</td><td colspan="5">Dev</td><td colspan="5">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td></tr><tr><td>1</td><td>27.39</td><td>0.38</td><td>2.70</td><td>0.19</td><td>0.21</td><td>28.02</td><td>0.36</td><td>2.60</td><td>0.14</td><td>0.21</td></tr><tr><td>2</td><td>29.62</td><td>0.00</td><td>2.38</td><td>0.03</td><td>0.17</td><td>29.38</td><td>0.07</td><td>2.38</td><td>0.02</td><td>0.17</td></tr><tr><td>3</td><td>29.03</td><td>0.30</td><td>2.89</td><td>0.06</td><td>0.18</td><td>29.21</td><td>0.28</td><td>2.78</td><td>-0.03</td><td>0.19</td></tr><tr><td>4</td><td>35.40</td><td>0.40</td><td>3.10</td><td>0.56</td><td>0.37</td><td>39.42</td><td>0.36</td><td>2.98</td><td>0.51</td><td>0.44</td></tr><tr><td>5</td><td>35.65</td><td>0.32</td><td>3.08</td><td>0.57</td><td>0.38</td><td>39.89</td><td>0.31</td><td>2.99</td><td>0.52</td><td>0.44</td></tr><tr><td>eng-ita</td><td colspan="5">Dev</td><td colspan="5">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td></tr><tr><td>1</td><td>25.66</td><td>0.42</td><td>2.51</td><td>0.17</td><td>0.28</td><td>25.22</td><td>0.41</td><td>2.59</td><td>0.19</td><td>0.32</td></tr><tr><td>2</td><td>26.32</td><td>0.05</td><td>2.14</td><td>0.11</td><td>0.09</td><td>25.90</td><td>0.06</td><td>2.22</td><td>0.11</td><td>0.14</td></tr><tr><td>3</td><td>25.78</td><td>0.33</td><td>2.47</td><td>0.10</td><td>0.10</td><td>26.00</td><td>0.32</td><td>2.59</td><td>0.12</td><td>0.14</td></tr><tr><td>4</td><td>32.96</td><td>0.45</td><td>2.75</td><td>0.59</td><td>0.40</td><td>30.16</td><td>0.42</td><td>2.81</td><td>0.60</td><td>0.40</td></tr><tr><td>5</td><td>32.74</td><td>0.33</td><td>2.70</td><td>0.59</td><td>0.41</td><td>30.23</td><td>0.31</td><td>2.78</td><td>0.60</td><td>0.41</td></tr><tr><td>eng-spa</td><td colspan="5">Dev</td><td colspan="5">Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td><td>ASR-BLEU</td><td>VSim</td><td>AutoPCP</td><td>Rate</td><td>Pause</td></tr><tr><td>1</td><td>31.09</td><td>0.40</td><td>2.68</td><td>0.22</td><td>0.16</td><td>19.20</td><td>0.36</td><td>2.57</td><td>0.30</td><td>0.10</td></tr><tr><td>2</td><td>36.19</td><td>0.04</td><td>2.46</td><td>0.02</td><td>0.13</td><td>20.12</td><td>0.06</td><td>2.49</td><td>0.12</td><td>0.14</td></tr><tr><td>3</td><td>35.86</td><td>0.31</td><td>2.90</td><td>0.06</td><td>0.13</td><td>20.09</td><td>0.29</td><td>2.82</td><td>0.23</td><td>0.14</td></tr><tr><td>4</td><td>43.91</td><td>0.40</td><td>3.02</td><td>0.57</td><td>0.25</td><td>40.17</td><td>0.36</td><td>2.97</td><td>0.62</td><td>0.24</td></tr><tr><td>5</td><td>43.85</td><td>0.31</td><td>3.06</td><td>0.57</td><td>0.26</td><td>39.30</td><td>0.29</td><td>2.99</td><td>0.64</td><td>0.25</td></tr></table>

Table 74 - Empirical results on mDRAL dev and test sets.

<table><tr><td>cmn-eng</td><td>Dev</td><td>Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>ASR-BLEU</td></tr><tr><td>1</td><td>24.61</td><td>23.83</td></tr><tr><td>2</td><td>24.92</td><td>24.03</td></tr><tr><td>3</td><td>24.78</td><td>23.77</td></tr><tr><td>4</td><td>18.67</td><td>19.46</td></tr><tr><td>5</td><td>18.42</td><td>19.47</td></tr><tr><td>deu-eng</td><td>Dev</td><td>Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>ASR-BLEU</td></tr><tr><td>1</td><td>39.96</td><td>39.97</td></tr><tr><td>2</td><td>40.69</td><td>41.08</td></tr><tr><td>3</td><td>40.32</td><td>41.08</td></tr><tr><td>4</td><td>41.58</td><td>40.64</td></tr><tr><td>5</td><td>41.71</td><td>40.55</td></tr><tr><td>fra-eng</td><td>Dev</td><td>Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>ASR-BLEU</td></tr><tr><td>1</td><td>36.84</td><td>36.12</td></tr><tr><td>2</td><td>38.57</td><td>37.13</td></tr><tr><td>3</td><td>38.11</td><td>36.59</td></tr><tr><td>4</td><td>38.37</td><td>37.30</td></tr><tr><td>5</td><td>38.23</td><td>36.89</td></tr><tr><td>ita-eng</td><td>Dev</td><td>Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>ASR-BLEU</td></tr><tr><td>1</td><td>30.79</td><td>29.07</td></tr><tr><td>2</td><td>31.36</td><td>29.61</td></tr><tr><td>3</td><td>31.09</td><td>29.44</td></tr><tr><td>4</td><td>30.22</td><td>28.37</td></tr><tr><td>5</td><td>30.13</td><td>28.36</td></tr><tr><td>spa-eng</td><td>Dev</td><td>Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>ASR-BLEU</td></tr><tr><td>1</td><td>27.94</td><td>27.69</td></tr><tr><td>2</td><td>27.77</td><td>28.11</td></tr><tr><td>3</td><td>27.77</td><td>28.16</td></tr><tr><td>4</td><td>26.97</td><td>27.15</td></tr><tr><td>5</td><td>26.89</td><td>27.09</td></tr><tr><td>eng-cmn</td><td>Dev</td><td>Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>ASR-BLEU</td></tr><tr><td>1</td><td>13.12</td><td>12.50</td></tr><tr><td>2</td><td>32.64</td><td>32.49</td></tr><tr><td>3</td><td>27.17</td><td>26.52</td></tr><tr><td>4</td><td>32.82</td><td>32.89</td></tr><tr><td>5</td><td>26.87</td><td>26.80</td></tr><tr><td>eng-deu</td><td>Dev</td><td>Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>ASR-BLEU</td></tr><tr><td>1</td><td>23.02</td><td>23.03</td></tr><tr><td>2</td><td>32.71</td><td>32.05</td></tr><tr><td>3</td><td>32.84</td><td>31.70</td></tr><tr><td>4</td><td>32.87</td><td>30.38</td></tr><tr><td>5</td><td>32.50</td><td>30.07</td></tr><tr><td>eng-fra</td><td>Dev</td><td>Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>ASR-BLEU</td></tr><tr><td>1</td><td>20.62</td><td>19.69</td></tr><tr><td>2</td><td>44.51</td><td>44.88</td></tr><tr><td>3</td><td>41.34</td><td>42.20</td></tr><tr><td>4</td><td>45.12</td><td>45.13</td></tr><tr><td>5</td><td>43.37</td><td>43.50</td></tr><tr><td>eng-ita</td><td>Dev</td><td>Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>ASR-BLEU</td></tr><tr><td>1</td><td>15.87</td><td>15.69</td></tr><tr><td>2</td><td>26.14</td><td>25.49</td></tr><tr><td>3</td><td>24.04</td><td>23.51</td></tr><tr><td>4</td><td>27.01</td><td>24.72</td></tr><tr><td>5</td><td>24.87</td><td>22.86</td></tr><tr><td>eng-spa</td><td>Dev</td><td>Test</td></tr><tr><td>Model</td><td>ASR-BLEU</td><td>ASR-BLEU</td></tr><tr><td>1</td><td>12.95</td><td>12.02</td></tr><tr><td>2</td><td>25.74</td><td>24.01</td></tr><tr><td>3</td><td>24.62</td><td>22.48</td></tr><tr><td>4</td><td>25.82</td><td>24.76</td></tr><tr><td>5</td><td>24.74</td><td>23.35</td></tr></table>

Table 75 - Empirical results on FLEURS dev and test sets.

![](images/4bd70eb1e57131f1a90cc4dc6109cfe44fa5f8c1cb0ed7a4a2650820637a4031.webp)  
Figure 31 - Results on mExpresso, mDRAL and FLEURS test sets for eng-X language pairs.

![](images/daac989c8479d3e0945b7f3688614bb5435c4e903973eddc69660722b0245441.webp)  
Figure 32 - Results on mExpresso, mDRAL and FLEURS test sets for X-eng language pairs.

## K Seamless Streaming

### K.1 Efficient Monotonic Multihead Attention

#### K.1.1 Definition of operators

<table><tr><td>Notation</td><td>Definition</td><td>PyTorch</td></tr><tr><td> $A_{i,j}$ </td><td>Index  $i$ -th row and  $j$ -th column in matrix  $A$ </td><td>A[i, j]</td></tr><tr><td> $A_{i,:}$ </td><td>Index  $i$ -th row of  $A$  as a vector</td><td>A[[i], :]</td></tr><tr><td> $A_{:,j}$ </td><td>Index  $j$ -th column of  $A$  as a vector</td><td>A[:, [j]]</td></tr><tr><td> $A \odot B$ </td><td>Element-wise product (Hadamard roduct)</td><td>A * B</td></tr><tr><td> $AB$ </td><td>Matrix multiplication</td><td>torch.bmm(A, B)</td></tr><tr><td>comprod $_l$ (A)</td><td>Cumulative product on the  $l$ -th dimension</td><td>torch.cumprod(A, dim=1)</td></tr><tr><td>comsum $_l$ (A)</td><td>Cumulative summation on the  $l$ -th dimension</td><td>torch.cumsum(A, dim=1)</td></tr><tr><td>triu $_b$ (A)</td><td>Upper triangle of  $A$  with a offset of  $b$ </td><td>torch.triu(A, diagonal=b)</td></tr><tr><td> $J_{N \times M}$ </td><td>A matrix with size of  $N$  by  $M$, filled with 1</td><td>torch.ones(N, M)</td></tr><tr><td>roll $_k$ </td><td>Shift matrix by  $k$  elements, on last dimension</td><td>A.roll(k, dims=[-1])</td></tr></table>

Table 76 - Matrix operations and their implementation in PyTorch.

#### K.1.2 Detailed derivation

Intuitively, the $\alpha$ can be estimated from dynamic programming:

$$
\alpha_ {i, j} = p _ {i, j} \sum_ {k = 1} ^ {j} \alpha_ {i - 1, k} \prod_ {l = k} ^ {j - 1} (1 - p _ {i, l})\tag{40}
$$

While (Raffel et al., 2017) gave a close form and parallel estimation of alignment, the denominator in the equation can cause instability and alignment to vanish in the training. We rewrite Equation (40) as

$$
\alpha_ {i,:} = p _ {i,:} \odot \alpha_ {i - 1,:} \mathrm{T} (i)\tag{41}
$$

Where $T(i)$ a transition matrix and each of its element:

$$
\mathrm{T} (i) _ {m, n} = \left\{ \begin{array}{l l} \prod_ {l = m} ^ {n - 1} (1 - p _ {i, l}) & m <   n \\ 1 & m = n \\ 0 & m > n \end{array} \right.\tag{42}
$$

$\mathrm{T}(i)_{m,n}$ is the probability of the model reading from $x_{m}$ to $x_{n}$ with $y_{i}$ without writing. Denote $t_{m,n}^{i} = \prod_{l=m}^{n}(1 - p_{i,l})$ We can see that if we manage to have $\mathrm{T}(i)$, then the $\alpha_{i,:}$ can be computed through matrix multiplication.

Define the probability from jumping from $x_{m}$ to $x_{n}$ with our write a new token $y_{i}$:

then we can define $\mathrm{T}(i)$ as

$$
\mathrm{T} (i) = \left( \begin{array}{c c c c c c} 1 & t _ {1, 2} ^ {i} & t _ {1, 3} ^ {i} & t _ {1, 4} ^ {i} & ... & t _ {1, | X |} ^ {i} \\ 0 & 1 & t _ {2, 3} ^ {i} & t _ {2, 4} ^ {i} & ... & t _ {2, | X |} ^ {i} \\ 0 & 0 & 1 & t _ {3, 4} ^ {i} & ... & t _ {3, | X |} ^ {i} \\ \vdots & \vdots & \vdots & \vdots & & \vdots \\ 0 & 0 & 0 & 0 & ... & 1 \end{array} \right) _ {| X | \times | X |}\tag{43}
$$

It can be further expressed as

$$
\begin{array}{l} \mathrm{T} (i) = \mathbf {t r i u} _ {0} \left(\left( \begin{array}{c c c c c c} 1 & t _ {1, 2} ^ {i} & t _ {1, 3} ^ {i} & t _ {1, 4} ^ {i} & ... & t _ {1, | X |} ^ {i} \\ 1 & 1 & t _ {2, 3} ^ {i} & t _ {2, 4} ^ {i} & ... & t _ {2, | X |} ^ {i} \\ 1 & 1 & 1 & t _ {3, 4} ^ {i} & ... & t _ {3, | X |} ^ {i} \\ \vdots & \vdots & \vdots & \vdots & & \vdots \\ 1 & 1 & 1 & 1 & ... & 1 \end{array} \right) _ {| X | \times | X |}\right) \\ = \mathbf {t r i u} _ {0} \left(\mathsf {c u m p r o d} _ {2} (1 - \mathrm{P} ^ {e x t} (i))\right) \end{array}\tag{44}
$$

(45)

where $\mathtt{triu}_{b}(\cdot)$ is a function to extract the upper triangle of a matrix with an offset $b^{38}$, and $cumprod_{2}$ means that the computation is along the second dimension.

38 See torch.triu Additionally, the extended probably matrix $P_{i}^{ext}$ is defined as

$$
\begin{array}{r l} & {\mathrm{P} ^ {e x t} (i) = \left( \begin{array}{c c c c c} 0 & p _ {i, 1} & p _ {i, 2} & \dots & p _ {i, | X | - 1} \\ 0 & 0 & p _ {i, 2} & \dots & p _ {i, | X | - 1} \\ 0 & 0 & 0 & \dots & p _ {i, | X | - 1} \\ \vdots & \vdots & \vdots & & \vdots \\ 0 & 0 & 0 & \dots & p _ {i, | X | - 1} \\ 0 & 0 & 0 & \dots & 0 \end{array} \right) _ {| X | \times | X |}} \\ & {\qquad = \mathsf {t r i u} _ {1} \left(\left( \begin{array}{c} 1 \\ \vdots \\ 1 \end{array} \right) _ {| X | \times 1} \left(p _ {i, | X |} \quad p _ {i, 1} \quad \dots \quad p _ {i, | X | - 1}\right) _ {1 \times | X |}\right)} \\ & {\qquad = \mathsf {t r i u} _ {1} \left(J _ {| X | \times 1} \mathsf {r o l l} _ {1} (p _ {i,:})\right)} \end{array}\tag{46}
$$

(47)

(48)

Where $J_{|X|\times1}$ is an all one matrix with a size of $|X|$ by 1, $^{39}$ and $roll_{k}$ is the function shift matrix by k elements $^{40}$.

39 $J_{|X|\times1}\operatorname{roll}_{1}(p_{i,:})$ can be achived by torch.expand function.

40 See torch.roll

In summary, we can rewrite Equation (40) as

$$
\alpha_ {i,:} = p _ {i,:} \odot \alpha_ {i,:} \operatorname{triu} _ {0} \left(\operatorname{cumprod} _ {2} \left(1 - \operatorname{triu} _ {1} \left(J _ {| X | \times 1} \operatorname{roll} _ {1} \left(p _ {i,:}\right)\right)\right)\right)\tag{49}
$$

A code snippet of the implementation of EMMA in PyTorch is shown as follows:

```python
def monotonic_alignment(p):
    bsz, tgt_len, src_len = p.size()

    # Extension probablity matrix
    p_ext = p.roll(1, [-1]).unsqueeze(-2).expand(-1, -1, src_len, -1).triu(1)

    # Transition matrix
    T = (1 - p_ext).comprod(-1).triu()

    alpha = [p[:, [0]] * T[:, [0]]]

    for i in range(1, tgt_len):
        alpha.append(p[:, [i]] * torch.bmm(alpha[i - 1], T[:, i]))

    return torch.cat(alpha[1:], dim=1)
```

### K.2 Model Performance

![](images/5acf017ee6d9180043df5e3b2b9409b469023ede2f97cf28b5b7127241666a33.webp)  
Figure 33 - BLEU score of SEAMLESSSTREAMING compared with SEAMLESSM4T v2, on FLEURS S2TT, eng-X.

![](images/07acd13ceec39804d5cc2697d217e8b3cae2c67458573cf21d9d1089273c4cf2.webp)  
Figure 34 - Latency of SEAMLESSSTREAMING on FLEURS S2TT, eng-X.

![](images/40e4ac158abc1d2f189a76f2d5847fd6ed4bccfacb137a5a3d33b433d157579f.webp)  
Figure 35 - BLEU score of SEAMLESSSTREAMING, compared with SEAMLESSM4T v2, on FLEURS S2ST, eng-X.

![](images/9611d67c2ab7451b1c7124677a451681114d37221df805dc54f4333a1deca6db.webp)  
Figure 36 - Latency of SEAMLESSSTREAMING on FLEURS S2ST, eng-X.

![](images/5b6fe56e746aae45c1cac631ecf06a8d014cc38d1a253d2cf21f571eda9b3bad.webp)  
Figure 37 - BLEU score of SEAMLESSSTREAMING compared with SEAMLESSM4T v2, on FLEURS S2TT, X-eng.

![](images/507940f65ff236dfab5756e911d3b7a270cbe93ad82664e996ae11f86d26bf67.webp)  
Figure 38 - Latency of SEAMLESSSTREAMING on FLEURS S2TT, X-eng.

![](images/dc942a343686de8164790017c709897781048ff2074cc2f59f344d3c0e0cbd77.webp)  
Figure 39 - BLEU score of SEAMLESSSTREAMING, compared with SEAMLESSM4T v2, on FLEURS S2ST, X-eng.

![](images/c72b7ecaf0dfa8aa1a34188f0cbf4f40d552affbaecfa6686ec24c5f79258a68.webp)  
Figure 40 - Latency of SEAMLESSSTREAMING on FLEURS S2ST, X-eng.

## L Seamless

### L.1 PRETSSEL extension data

<table><tr><td>set</td><td>arb</td><td>ben</td><td>cat</td><td>ces</td><td>cmn</td><td>cym</td><td>dan</td><td>deu</td><td>eng</td><td>est</td><td>fin</td><td>fra</td></tr><tr><td>train</td><td>139.22</td><td>178.77</td><td>1,830.87</td><td>142.65</td><td>12,451.69</td><td>116.48</td><td>183.68</td><td>2,869.80</td><td>46,764.43</td><td>112.48</td><td>146.38</td><td>1,641.42</td></tr><tr><td>valid</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td></tr><tr><td>set</td><td>hin</td><td>ind</td><td>ita</td><td>jpn</td><td>kor</td><td>mlt</td><td>nld</td><td>pes</td><td>pol</td><td>por</td><td>ron</td><td>rus</td></tr><tr><td>train</td><td>133.66</td><td>279.12</td><td>557.76</td><td>367.99</td><td>207.38</td><td>219.05</td><td>1,500.65</td><td>266.76</td><td>283.47</td><td>268.72</td><td>224.11</td><td>274.55</td></tr><tr><td>valid</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td></tr><tr><td>set</td><td>slk</td><td>spa</td><td>swe</td><td>swh</td><td>tel</td><td>tgl</td><td>tha</td><td>tur</td><td>ukr</td><td>urd</td><td>uzn</td><td>vie</td></tr><tr><td>train</td><td>172.35</td><td>1,178.89</td><td>149.43</td><td>319.91</td><td>166.16</td><td>181.89</td><td>248.10</td><td>199.08</td><td>174.87</td><td>158.00</td><td>215.58</td><td>176.87</td></tr><tr><td>valid</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1</td></tr></table>

Table 77 - Duration of the PRETSSEL-36 extended pretraining dataset (in hours).

## M Automatic and Human Evaluation

Source-Target Acoustic Feature Correlations

![](images/aed5a18087bc8387b16715d7904bac5fa6172afacc2e79cebe8ddcbc69a0c802.webp)  
Figure 41 - Acoustic correlates of noise (SNR, HNR, shimmer, and jitter) pointwise correlation between source and target outputs by model.

### M.1 Human Evaluation

![](images/f41bb6c0816a63d619369712c25c9c919414684bd1a79ac3891b99795dcc05c4.webp)  
Figure 42 - Human Evaluation (PCP) metrics correlation to Expressivity automatic metrics. We the Spearman correlation between all pairwise combinations of human- and automatic-metrics.

<table><tr><td>cmn-&gt;eng</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Emotion</td><td>OEI</td><td>Rhythm</td><td>Emotion</td><td>OEI</td><td>Rhythm</td></tr><tr><td>Reference</td><td>3.61 (0.22)</td><td>3.30 (0.16)</td><td>3.65 (0.21)</td><td>3.20 (0.10)</td><td>3.15 (0.10)</td><td>3.42 (0.09)</td></tr><tr><td>5</td><td>3.64 (0.17)</td><td>3.49 (0.23)</td><td>3.49 (0.24)</td><td>3.60 (0.09)</td><td>3.46 (0.10)</td><td>3.64 (0.08)</td></tr><tr><td>4</td><td>3.90 (0.10)</td><td>3.39 (0.22)</td><td>3.50 (0.22)</td><td>3.65 (0.09)</td><td>3.47 (0.10)</td><td>3.65 (0.09)</td></tr><tr><td>3</td><td>3.49 (0.28)</td><td>3.39 (0.28)</td><td>3.29 (0.34)</td><td>2.73 (0.16)</td><td>2.63 (0.14)</td><td>2.45 (0.18)</td></tr><tr><td>2</td><td>2.59 (0.36)</td><td>2.90 (0.31)</td><td>2.90 (0.39)</td><td>2.11 (0.14)</td><td>2.24 (0.12)</td><td>2.24 (0.14)</td></tr><tr><td>deu-&gt;eng</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Emotion</td><td>OEI</td><td>Rhythm</td><td>Emotion</td><td>OEI</td><td>Rhythm</td></tr><tr><td>Reference</td><td>3.89 (0.02)</td><td>3.88 (0.02)</td><td>3.79 (0.03)</td><td>3.12 (0.03)</td><td>3.25 (0.03)</td><td>3.33 (0.02)</td></tr><tr><td>5</td><td>3.61 (0.05)</td><td>3.65 (0.04)</td><td>3.59 (0.04)</td><td>3.64 (0.02)</td><td>3.60 (0.02)</td><td>3.61 (0.02)</td></tr><tr><td>4</td><td>3.68 (0.04)</td><td>3.65 (0.04)</td><td>3.69 (0.04)</td><td>3.68 (0.02)</td><td>3.60 (0.02)</td><td>3.61 (0.02)</td></tr><tr><td>3</td><td>3.36 (0.05)</td><td>3.32 (0.05)</td><td>3.06 (0.06)</td><td>3.13 (0.03)</td><td>3.03 (0.03)</td><td>2.92 (0.03)</td></tr><tr><td>2</td><td>2.86 (0.06)</td><td>2.89 (0.06)</td><td>2.83 (0.06)</td><td>2.47 (0.03)</td><td>2.60 (0.03)</td><td>2.58 (0.03)</td></tr><tr><td>fra-&gt;eng</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Emotion</td><td>OEI</td><td>Rhythm</td><td>Emotion</td><td>OEI</td><td>Rhythm</td></tr><tr><td>Reference</td><td>3.77 (0.15)</td><td>3.77 (0.15)</td><td>3.89 (0.11)</td><td>3.24 (0.17)</td><td>3.13 (0.17)</td><td>3.54 (0.18)</td></tr><tr><td>5</td><td>3.89 (0.11)</td><td>3.45 (0.18)</td><td>4.00 (0.00)</td><td>3.13 (0.15)</td><td>3.30 (0.14)</td><td>3.54 (0.16)</td></tr><tr><td>4</td><td>3.34 (0.24)</td><td>3.23 (0.22)</td><td>3.67 (0.17)</td><td>3.09 (0.18)</td><td>2.82 (0.14)</td><td>3.56 (0.17)</td></tr><tr><td>3</td><td>2.89 (0.32)</td><td>3.01 (0.24)</td><td>3.33 (0.30)</td><td>2.82 (0.22)</td><td>2.62 (0.14)</td><td>2.88 (0.25)</td></tr><tr><td>2</td><td>2.42 (0.38)</td><td>2.65 (0.29)</td><td>3.10 (0.35)</td><td>2.48 (0.20)</td><td>2.51 (0.16)</td><td>2.55 (0.24)</td></tr><tr><td>ita-&gt;eng</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Emotion</td><td>OEI</td><td>Rhythm</td><td>Emotion</td><td>OEI</td><td>Rhythm</td></tr><tr><td>Reference</td><td>3.87 (0.03)</td><td>3.68 (0.04)</td><td>3.80 (0.03)</td><td>3.49 (0.03)</td><td>3.38 (0.03)</td><td>3.56 (0.03)</td></tr><tr><td>5</td><td>3.56 (0.06)</td><td>3.49 (0.05)</td><td>3.61 (0.05)</td><td>3.67 (0.03)</td><td>3.46 (0.03)</td><td>3.50 (0.03)</td></tr><tr><td>4</td><td>3.55 (0.05)</td><td>3.39 (0.05)</td><td>3.53 (0.05)</td><td>3.63 (0.03)</td><td>3.42 (0.03)</td><td>3.47 (0.03)</td></tr><tr><td>3</td><td>3.33 (0.06)</td><td>3.06 (0.06)</td><td>3.06 (0.07)</td><td>3.39 (0.03)</td><td>3.20 (0.03)</td><td>3.15 (0.04)</td></tr><tr><td>2</td><td>3.01 (0.07)</td><td>2.87 (0.06)</td><td>2.81 (0.07)</td><td>2.74 (0.04)</td><td>2.76 (0.03)</td><td>2.91 (0.04)</td></tr><tr><td>spa-&gt;eng</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Emotion</td><td>OEI</td><td>Rhythm</td><td>Emotion</td><td>OEI</td><td>Rhythm</td></tr><tr><td>Reference</td><td>3.96 (0.02)</td><td>3.92 (0.02)</td><td>3.96 (0.02)</td><td>3.85 (0.02)</td><td>3.77 (0.02)</td><td>3.86 (0.01)</td></tr><tr><td>5</td><td>3.44 (0.06)</td><td>3.34 (0.06)</td><td>3.54 (0.05)</td><td>3.76 (0.02)</td><td>3.48 (0.02)</td><td>3.50 (0.03)</td></tr><tr><td>4</td><td>3.55 (0.06)</td><td>3.44 (0.06)</td><td>3.57 (0.05)</td><td>3.72 (0.02)</td><td>3.44 (0.03)</td><td>3.48 (0.03)</td></tr><tr><td>3</td><td>3.29 (0.07)</td><td>3.12 (0.06)</td><td>3.30 (0.07)</td><td>3.41 (0.03)</td><td>2.97 (0.03)</td><td>2.85 (0.04)</td></tr><tr><td>2</td><td>2.74 (0.09)</td><td>2.64 (0.07)</td><td>2.86 (0.08)</td><td>2.39 (0.04)</td><td>2.38 (0.03)</td><td>2.51 (0.04)</td></tr></table>

Table 78 - Average median PCP scores with standard errors aggregated to the language direction by dataset level.

<table><tr><td>deu-&gt;eng</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>4.84</td><td>4.95</td><td>3.51</td><td>4.94</td><td>4.87</td><td>4.94</td><td>5.00</td><td>5.00</td><td>5.00</td></tr><tr><td>5</td><td>4.79</td><td>4.51</td><td>4.15</td><td>4.87</td><td>3.74</td><td>4.54</td><td>4.94</td><td>4.31</td><td>4.56</td></tr><tr><td>4</td><td>4.89</td><td>4.31</td><td>4.95</td><td>4.87</td><td>3.67</td><td>4.61</td><td>5.00</td><td>4.49</td><td>4.88</td></tr><tr><td>3</td><td>4.85</td><td>4.53</td><td>4.11</td><td>4.67</td><td>4.41</td><td>4.14</td><td>4.69</td><td>4.37</td><td>4.43</td></tr><tr><td>2</td><td>4.90</td><td>4.69</td><td>4.37</td><td>4.80</td><td>4.54</td><td>4.66</td><td>4.94</td><td>4.43</td><td>4.51</td></tr><tr><td>fra-&gt;eng</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>4.34</td><td>4.51</td><td>3.46</td><td>4.36</td><td>4.49</td><td>4.63</td><td>4.93</td><td>4.14</td><td>5.00</td></tr><tr><td>5</td><td>4.72</td><td>3.77</td><td>4.05</td><td>4.51</td><td>3.65</td><td>4.01</td><td>4.63</td><td>3.25</td><td>3.89</td></tr><tr><td>4</td><td>4.76</td><td>3.90</td><td>4.47</td><td>4.93</td><td>3.50</td><td>4.57</td><td>4.75</td><td>3.46</td><td>4.39</td></tr><tr><td>3</td><td>4.33</td><td>4.00</td><td>3.91</td><td>4.57</td><td>4.07</td><td>3.92</td><td>4.43</td><td>3.79</td><td>4.15</td></tr><tr><td>2</td><td>4.61</td><td>4.09</td><td>4.13</td><td>4.93</td><td>4.15</td><td>4.42</td><td>4.60</td><td>4.01</td><td>4.40</td></tr><tr><td>ita-&gt;eng</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>4.78</td><td>4.89</td><td>3.77</td><td>4.32</td><td>4.81</td><td>4.42</td><td>4.97</td><td>4.52</td><td>4.95</td></tr><tr><td>5</td><td>4.88</td><td>3.51</td><td>4.30</td><td>4.74</td><td>3.69</td><td>4.28</td><td>4.77</td><td>4.17</td><td>4.29</td></tr><tr><td>4</td><td>4.89</td><td>3.39</td><td>4.77</td><td>4.83</td><td>3.85</td><td>4.58</td><td>4.89</td><td>4.21</td><td>4.56</td></tr><tr><td>3</td><td>4.89</td><td>4.41</td><td>4.32</td><td>4.73</td><td>4.24</td><td>4.23</td><td>4.71</td><td>4.37</td><td>4.22</td></tr><tr><td>2</td><td>4.89</td><td>4.38</td><td>4.23</td><td>4.93</td><td>4.31</td><td>4.44</td><td>4.87</td><td>4.36</td><td>4.51</td></tr><tr><td>spa-&gt;eng</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>4.77</td><td>4.83</td><td>3.84</td><td>4.32</td><td>4.50</td><td>4.33</td><td>4.90</td><td>4.43</td><td>4.93</td></tr><tr><td>5</td><td>4.39</td><td>3.60</td><td>3.63</td><td>4.39</td><td>3.74</td><td>4.03</td><td>4.49</td><td>3.73</td><td>4.15</td></tr><tr><td>4</td><td>4.64</td><td>3.68</td><td>4.33</td><td>4.67</td><td>3.97</td><td>4.56</td><td>4.73</td><td>3.95</td><td>4.61</td></tr><tr><td>3</td><td>4.45</td><td>4.12</td><td>3.63</td><td>4.37</td><td>4.03</td><td>4.05</td><td>4.54</td><td>4.12</td><td>4.21</td></tr><tr><td>2</td><td>4.63</td><td>4.11</td><td>4.22</td><td>4.73</td><td>4.28</td><td>4.54</td><td>4.69</td><td>4.26</td><td>4.46</td></tr><tr><td>eng-&gt;cmn</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>4.65</td><td>4.88</td><td>4.48</td><td>4.53</td><td>4.77</td><td>4.60</td><td>4.41</td><td>4.55</td><td>4.50</td></tr><tr><td>5</td><td>2.09</td><td>2.68</td><td>2.15</td><td>3.78</td><td>3.75</td><td>3.72</td><td>3.50</td><td>3.21</td><td>3.57</td></tr><tr><td>4</td><td>3.12</td><td>3.38</td><td>3.28</td><td>4.18</td><td>4.08</td><td>4.33</td><td>3.86</td><td>3.37</td><td>4.30</td></tr><tr><td>3</td><td>2.23</td><td>2.90</td><td>2.35</td><td>3.98</td><td>4.12</td><td>3.88</td><td>3.91</td><td>3.94</td><td>3.97</td></tr><tr><td>2</td><td>4.55</td><td>3.67</td><td>4.67</td><td>4.56</td><td>3.58</td><td>4.64</td><td>4.59</td><td>3.63</td><td>4.69</td></tr><tr><td>eng-&gt;deu</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>3.69</td><td>3.87</td><td>3.69</td><td>4.11</td><td>4.42</td><td>4.02</td><td>3.95</td><td>3.67</td><td>3.68</td></tr><tr><td>5</td><td>3.07</td><td>3.59</td><td>2.41</td><td>3.84</td><td>3.35</td><td>3.30</td><td>3.67</td><td>3.23</td><td>3.19</td></tr><tr><td>4</td><td>3.29</td><td>3.68</td><td>2.67</td><td>4.24</td><td>3.53</td><td>3.84</td><td>4.21</td><td>3.39</td><td>4.21</td></tr><tr><td>3</td><td>2.92</td><td>4.01</td><td>2.46</td><td>3.86</td><td>3.79</td><td>3.42</td><td>3.71</td><td>3.73</td><td>3.43</td></tr><tr><td>2</td><td>4.16</td><td>3.32</td><td>4.19</td><td>4.38</td><td>3.42</td><td>4.10</td><td>4.25</td><td>3.42</td><td>4.25</td></tr><tr><td>eng-&gt;fra</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>4.07</td><td>4.59</td><td>3.77</td><td>4.33</td><td>4.51</td><td>4.07</td><td>4.23</td><td>4.24</td><td>3.98</td></tr><tr><td>5</td><td>3.41</td><td>3.69</td><td>2.36</td><td>4.16</td><td>3.76</td><td>3.37</td><td>4.12</td><td>3.22</td><td>3.53</td></tr><tr><td>4</td><td>3.72</td><td>3.73</td><td>2.90</td><td>4.39</td><td>3.89</td><td>3.92</td><td>4.28</td><td>3.29</td><td>4.19</td></tr><tr><td>3</td><td>3.22</td><td>3.84</td><td>2.30</td><td>3.88</td><td>3.97</td><td>3.43</td><td>3.87</td><td>3.85</td><td>3.58</td></tr><tr><td>2</td><td>4.02</td><td>3.30</td><td>4.11</td><td>4.27</td><td>3.61</td><td>4.25</td><td>4.13</td><td>3.50</td><td>4.26</td></tr><tr><td>eng-&gt;ita</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>4.73</td><td>4.50</td><td>4.14</td><td>4.24</td><td>4.78</td><td>4.27</td><td>4.64</td><td>4.65</td><td>4.45</td></tr><tr><td>5</td><td>2.94</td><td>3.67</td><td>2.50</td><td>4.34</td><td>3.68</td><td>3.73</td><td>4.27</td><td>3.20</td><td>3.83</td></tr><tr><td>4</td><td>3.55</td><td>3.71</td><td>3.00</td><td>4.44</td><td>3.71</td><td>4.19</td><td>4.42</td><td>3.21</td><td>4.42</td></tr><tr><td>3</td><td>2.97</td><td>3.72</td><td>2.38</td><td>4.19</td><td>4.00</td><td>3.81</td><td>4.13</td><td>3.73</td><td>3.94</td></tr><tr><td>2</td><td>4.39</td><td>4.00</td><td>4.59</td><td>4.41</td><td>3.70</td><td>4.57</td><td>4.44</td><td>3.88</td><td>4.62</td></tr><tr><td>eng-&gt;spa</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>4.65</td><td>4.77</td><td>3.94</td><td>4.51</td><td>4.55</td><td>4.21</td><td>4.76</td><td>4.26</td><td>4.62</td></tr><tr><td>5</td><td>3.41</td><td>3.75</td><td>2.27</td><td>4.57</td><td>3.88</td><td>3.65</td><td>4.58</td><td>3.52</td><td>3.79</td></tr><tr><td>4</td><td>4.10</td><td>3.86</td><td>3.02</td><td>4.61</td><td>3.88</td><td>4.03</td><td>4.68</td><td>3.57</td><td>4.50</td></tr><tr><td>3</td><td>3.34</td><td>3.81</td><td>2.30</td><td>4.41</td><td>4.11</td><td>3.69</td><td>4.46</td><td>4.16</td><td>3.91</td></tr><tr><td>2</td><td>4.60</td><td>4.25</td><td>4.40</td><td>4.68</td><td>4.19</td><td>4.62</td><td>4.67</td><td>4.20</td><td>4.61</td></tr><tr><td>Reference</td><td>0.11</td><td>0.05</td><td>0.21</td><td>0.07</td><td>0.09</td><td>0.07</td><td>0.00</td><td>0.00</td><td>0.00</td></tr><tr><td>5</td><td>0.13</td><td>0.16</td><td>0.14</td><td>0.09</td><td>0.31</td><td>0.13</td><td>0.06</td><td>0.17</td><td>0.12</td></tr><tr><td>4</td><td>0.07</td><td>0.18</td><td>0.05</td><td>0.08</td><td>0.19</td><td>0.16</td><td>0.00</td><td>0.13</td><td>0.08</td></tr><tr><td>3</td><td>0.08</td><td>0.16</td><td>0.10</td><td>0.18</td><td>0.21</td><td>0.21</td><td>0.18</td><td>0.15</td><td>0.13</td></tr><tr><td>2</td><td>0.07</td><td>0.15</td><td>0.11</td><td>0.11</td><td>0.19</td><td>0.13</td><td>0.06</td><td>0.19</td><td>0.16</td></tr><tr><td>fra-&gt;eng</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>0.18</td><td>0.17</td><td>0.16</td><td>0.19</td><td>0.20</td><td>0.13</td><td>0.05</td><td>0.15</td><td>0.00</td></tr><tr><td>5</td><td>0.10</td><td>0.21</td><td>0.16</td><td>0.17</td><td>0.32</td><td>0.26</td><td>0.14</td><td>0.19</td><td>0.11</td></tr><tr><td>4</td><td>0.09</td><td>0.17</td><td>0.11</td><td>0.07</td><td>0.29</td><td>0.14</td><td>0.10</td><td>0.19</td><td>0.09</td></tr><tr><td>3</td><td>0.13</td><td>0.13</td><td>0.17</td><td>0.17</td><td>0.30</td><td>0.23</td><td>0.11</td><td>0.17</td><td>0.12</td></tr><tr><td>2</td><td>0.11</td><td>0.18</td><td>0.10</td><td>0.07</td><td>0.25</td><td>0.14</td><td>0.13</td><td>0.17</td><td>0.13</td></tr><tr><td>ita-&gt;eng</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>0.05</td><td>0.03</td><td>0.10</td><td>0.09</td><td>0.04</td><td>0.06</td><td>0.02</td><td>0.06</td><td>0.03</td></tr><tr><td>5</td><td>0.03</td><td>0.08</td><td>0.05</td><td>0.06</td><td>0.09</td><td>0.06</td><td>0.05</td><td>0.09</td><td>0.06</td></tr><tr><td>4</td><td>0.03</td><td>0.08</td><td>0.04</td><td>0.05</td><td>0.09</td><td>0.05</td><td>0.03</td><td>0.07</td><td>0.05</td></tr><tr><td>3</td><td>0.03</td><td>0.06</td><td>0.05</td><td>0.05</td><td>0.08</td><td>0.06</td><td>0.06</td><td>0.07</td><td>0.06</td></tr><tr><td>2</td><td>0.03</td><td>0.06</td><td>0.05</td><td>0.03</td><td>0.06</td><td>0.06</td><td>0.04</td><td>0.06</td><td>0.05</td></tr><tr><td>spa-&gt;eng</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>0.05</td><td>0.04</td><td>0.08</td><td>0.07</td><td>0.07</td><td>0.07</td><td>0.03</td><td>0.07</td><td>0.03</td></tr><tr><td>5</td><td>0.06</td><td>0.08</td><td>0.08</td><td>0.06</td><td>0.08</td><td>0.07</td><td>0.06</td><td>0.09</td><td>0.06</td></tr><tr><td>4</td><td>0.05</td><td>0.08</td><td>0.07</td><td>0.05</td><td>0.08</td><td>0.06</td><td>0.04</td><td>0.08</td><td>0.05</td></tr><tr><td>3</td><td>0.06</td><td>0.07</td><td>0.07</td><td>0.08</td><td>0.08</td><td>0.07</td><td>0.06</td><td>0.07</td><td>0.07</td></tr><tr><td>2</td><td>0.05</td><td>0.07</td><td>0.06</td><td>0.05</td><td>0.06</td><td>0.06</td><td>0.04</td><td>0.06</td><td>0.05</td></tr><tr><td>eng-&gt;cmn</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>0.04</td><td>0.03</td><td>0.04</td><td>0.05</td><td>0.03</td><td>0.04</td><td>0.03</td><td>0.02</td><td>0.03</td></tr><tr><td>5</td><td>0.08</td><td>0.10</td><td>0.08</td><td>0.07</td><td>0.07</td><td>0.06</td><td>0.03</td><td>0.03</td><td>0.03</td></tr><tr><td>4</td><td>0.08</td><td>0.08</td><td>0.08</td><td>0.06</td><td>0.07</td><td>0.05</td><td>0.03</td><td>0.03</td><td>0.03</td></tr><tr><td>3</td><td>0.09</td><td>0.11</td><td>0.09</td><td>0.06</td><td>0.07</td><td>0.06</td><td>0.03</td><td>0.03</td><td>0.03</td></tr><tr><td>2</td><td>0.05</td><td>0.06</td><td>0.04</td><td>0.05</td><td>0.07</td><td>0.04</td><td>0.02</td><td>0.03</td><td>0.02</td></tr><tr><td>eng-&gt;deu</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>0.12</td><td>0.13</td><td>0.13</td><td>0.11</td><td>0.10</td><td>0.11</td><td>0.07</td><td>0.07</td><td>0.06</td></tr><tr><td>5</td><td>0.15</td><td>0.14</td><td>0.14</td><td>0.12</td><td>0.10</td><td>0.08</td><td>0.06</td><td>0.06</td><td>0.05</td></tr><tr><td>4</td><td>0.17</td><td>0.14</td><td>0.20</td><td>0.11</td><td>0.13</td><td>0.09</td><td>0.06</td><td>0.07</td><td>0.05</td></tr><tr><td>3</td><td>0.11</td><td>0.11</td><td>0.12</td><td>0.11</td><td>0.11</td><td>0.10</td><td>0.06</td><td>0.05</td><td>0.06</td></tr><tr><td>2</td><td>0.12</td><td>0.14</td><td>0.11</td><td>0.10</td><td>0.11</td><td>0.11</td><td>0.06</td><td>0.07</td><td>0.05</td></tr><tr><td>eng-&gt;fra</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>0.06</td><td>0.04</td><td>0.06</td><td>0.06</td><td>0.05</td><td>0.05</td><td>0.03</td><td>0.03</td><td>0.03</td></tr><tr><td>5</td><td>0.08</td><td>0.07</td><td>0.08</td><td>0.06</td><td>0.06</td><td>0.05</td><td>0.03</td><td>0.04</td><td>0.03</td></tr><tr><td>4</td><td>0.07</td><td>0.06</td><td>0.08</td><td>0.05</td><td>0.07</td><td>0.05</td><td>0.03</td><td>0.04</td><td>0.03</td></tr><tr><td>3</td><td>0.09</td><td>0.07</td><td>0.08</td><td>0.07</td><td>0.07</td><td>0.06</td><td>0.03</td><td>0.03</td><td>0.03</td></tr><tr><td>2</td><td>0.06</td><td>0.06</td><td>0.05</td><td>0.07</td><td>0.07</td><td>0.05</td><td>0.03</td><td>0.03</td><td>0.02</td></tr><tr><td>eng-&gt;ita</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>0.03</td><td>0.05</td><td>0.05</td><td>0.06</td><td>0.03</td><td>0.05</td><td>0.02</td><td>0.02</td><td>0.02</td></tr><tr><td>5</td><td>0.09</td><td>0.07</td><td>0.07</td><td>0.04</td><td>0.06</td><td>0.05</td><td>0.02</td><td>0.04</td><td>0.02</td></tr><tr><td>4</td><td>0.08</td><td>0.06</td><td>0.08</td><td>0.05</td><td>0.06</td><td>0.04</td><td>0.02</td><td>0.04</td><td>0.02</td></tr><tr><td>3</td><td>0.10</td><td>0.08</td><td>0.08</td><td>0.05</td><td>0.05</td><td>0.05</td><td>0.03</td><td>0.04</td><td>0.02</td></tr><tr><td>2</td><td>0.06</td><td>0.06</td><td>0.04</td><td>0.05</td><td>0.06</td><td>0.04</td><td>0.03</td><td>0.03</td><td>0.02</td></tr><tr><td>eng-&gt;spa</td><td colspan="3">FLEURS</td><td colspan="3">mDral</td><td colspan="3">mExpresso</td></tr><tr><td>ID</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td><td>Clar.</td><td>Nat.</td><td>Qual.</td></tr><tr><td>Reference</td><td>0.04</td><td>0.03</td><td>0.06</td><td>0.05</td><td>0.05</td><td>0.06</td><td>0.02</td><td>0.03</td><td>0.02</td></tr><tr><td>5</td><td>0.09</td><td>0.07</td><td>0.07</td><td>0.04</td><td>0.06</td><td>0.06</td><td>0.02</td><td>0.03</td><td>0.02</td></tr><tr><td>4</td><td>0.07</td><td>0.06</td><td>0.07</td><td>0.04</td><td>0.06</td><td>0.05</td><td>0.02</td><td>0.03</td><td>0.02</td></tr><tr><td>3</td><td>0.09</td><td>0.08</td><td>0.07</td><td>0.06</td><td>0.06</td><td>0.05</td><td>0.03</td><td>0.03</td><td>0.02</td></tr><tr><td>2</td><td>0.04</td><td>0.06</td><td>0.04</td><td>0.05</td><td>0.06</td><td>0.04</td><td>0.02</td><td>0.03</td><td>0.02</td></tr></table>

Table 79 - Average median MOS scores aggregated to the language direction by dataset level.

Table 80 - Standard error of average median MOS scores aggregated to the language direction by dataset level.

### M.2 Prosodic Consistency Protocol (PCP)

Below, we provide the complete text for the updated Prosodic Consistency Protocol we used for human evaluation in the current study. Note that we have tried to reproduce orthographic markers such as bolding and italicization. For clarity, all Likert response options are single-choice (an annotator may only select one item from i. - iv.).

#### M.2.1 Overview

In this task, you will listen to pairs of audio segments. Each pair will consist of one $\{LANG\_1\}$ segment and one $\{LANG\_2\}$ segment.

Our goal is to know how similar the two segments (utterances) are perceived in terms of:

1. Semantics/Meaning

2. Emotion

3. Rhythm

4. Overall expressive intent

Different languages have distinct speech patterns related to the aspects mentioned above. When comparing expressivity in different languages, we want to determine if the expressive qualities in $\{LANG\_1\}$ convey similar information as in $\{LANG\_2\}$.

By “overall expressive intent,” we mean the overall impact and manner in which the speaker spoke the sentence. To rate similarity in expressive intent between two audio files, consider aspects like emphasis, tone, rhythm, and the speaker’s emotional state combined.

All of the dimensions are explained in more detail below.

#### M.2.2 Semantics

The semantics of an utterance refers to the literal meaning of the words disregarding the manner in which they are spoken.

Example: The sentence “There is a green apple” in English has a different meaning from “Hay una manzana roja” (“There is a red apple”) in Spanish.

Question: Do the two segments have a similar meaning?

1. The two segments are completely different in their meaning—they refer to different objects, actions, or concepts and the relationships between them.

2. The two segments are mostly different in their meaning, but share some similarities—there are some important differences in the meaning of the two segments, although one or more objects, actions or concepts may appear in both sentences.

3. The two segments are mostly similar in their meaning, but have some differences - they could be paraphrases of one another.

4. The two segments are completely similar in their meaning—they are exact translations of one another.

#### M.2.3 Emotion

Emotion describes the overall feeling of the speaker while they are talking.

Example: A speaker may sound angry, pleased, happy, or confused (to name just a few emotions) while speaking. Consider whether you could imagine the two speakers making similar facial expressions while speaking or whether you could apply the same description of their emotions.

Question: Do the two segments sound similar in the speaker's emotional state?

1. The two segments sound completely different in the emotions conveyed - basically none of the emotion aspects are shared. For example, while one utterance might sound very happy throughout, the other utterance might sound neutral throughout.

2. The two segments are mostly different, but share some similarities in terms of emotion. For example, while one utterance might sound happy throughout, the other utterance might sound neutral throughout and happy just at the end.

3. The two segments are mostly similar in emotion, but have some differences. For example, both utterances might share the same emotion or mix of emotions, but the emotions are more pronounced in one compared to the other (one segment sounds very happy while the other is subtly pleased).

4. The two segments sound completely similar in the emotions conveyed—basically all of the emotion aspects are shared. For example, both utterances sound very happy to the same extent and this is expressed similarly throughout.

#### M.2.4 Rhythm

The rhythm of an utterance describes its speed, pacing (i.e. changes in speed), and pauses. A speaker pausing or elongating/shortening words can impact rhythm.

Example: “You – lied to me?” having a pause after “you” is distinct from “You lied to – me?” having a pause after “to.” A speaker speaking quickly or slowly throughout the sentence, or speeding up/slowing down at certain parts of the sentence, also impacts rhythm.

Question: Do the two segments sound similar in terms of rhythm?

1. The two segments sound completely different in their rhythm - basically none of the rhythmic aspects are shared. For example, one utterance may be spoken slowly at first, have a pause in the middle, then faster at the end, while the other utterance is spoken in a normal cadence throughout.

2. The two segments are mostly different, but share some similarities in their rhythm. For example, one utterance may be spoken slowly at first, have a pause in the middle, then faster at the end, while the other utterance may be spoken normally at first and faster at the end without the pause in the middle.

3. The two segments are mostly similar in their rhythm, but have some differences. For example, one utterance may be spoken slowly at first, have a pause in the middle, and then faster at the end, while the other utterance is spoken virtually the same, except without the pause in the middle.

4. The two segments sound completely similar in their rhythm - basically all of the rhythmic aspects are shared. For example, one utterance may be spoken slowly at first, have a pause in the middle, and then faster at the end, and the other utterance has the same pattern.

#### M.2.5 Overall Expressive Intent

The overall expressive intent of an utterance is the combined feeling of the rhythm, emotion, and any additional factors (such as emphasis and intonation) that give rise to the utterance's overall impact and implications. When comparing the expressive intent across different languages the idea is to assess whether the expressive qualities of the $\{LANG\_1\}$ utterance convey equivalent (or as similar as possible) information as the expressive qualities of the $\{LANG\_2\}$ utterance.

```txt
Select examples of how expressive characteristics can impact intent:
- Sarcasm often includes exaggerated emphasis on specific words to express the opposite of what is said. Each language has its own way of showing sarcasm through tone and cues, which can differ a lot even though the underlying sarcastic intent remains the same.
- The English question "Does Amy speak French or German?"
- is understood as a yes-or-no question when delivered with a single rising intonation contour
- It is seen as an alternative question when intoned with a rising contour on "French" and a falling contour on "German."
- Summary: Different languages have their unique intonation patterns and cues for yes-or-no or alternative questions, and these can vary widely even though the underlying intent remains the same.
- When emphasis is placed on different words in English, the implicit meaning/implications of the sentence change:
- I didn't take the train on Monday. (Somebody else did.)
- I didn't take the train on Monday. (I did not take it.)
- I didn't take the train on Monday. (I did something else with it.)
- I didn't take the train on Monday. (I took one of several, or I didn't take the specific train that would have been implied.)
- I didn't take the train on Monday. (I took something else.)
- I didn't take the train on Monday. (I took it some other day.)
- Summary: Different languages have their unique patterns to convey equivalent implications to the ones above.
```

Question: Considering the overall expressive intent of the two utterances, how similar are they?

1. The two segments are completely different in their overall expressive intent—the information conveyed through the expressive features and the speaker's emotional state are different.

2. The two segments are mostly different across expressive aspects, but share some similarities.

3. The two segments are mostly similar across expressive aspects, but have some differences.

4. The two segments are completely similar in their overall expressive intent.

```txt
Tip on handling languages with different prosodic characteristics:
If a hypothetical “Language A” expresses confusion by slowing down (elongating the words and adding larger pauses) and:
- Scenario 1: “Language B” also expresses confusion by slowing down, then you could compare how similar the emotion being displayed in both languages is in terms of slowing down.
- Scenario 2: “Language B” expresses confusion by changing the rhythm in some other way such as speeding up (rather than slowing down).
- Scenario 3: “Language B” doesn’t express confusion by altering their rhythm in any other manner, but rather by using a different feature altogether.
In Scenario 2 and 3 you would rate the similarity in terms of how you perceive the speaker’s intended use of the expressive/prosodic feature.
```

#### M.2.6 Task Description

1. Listen to the $\{LANG\_1\}$ segment from start to finish. Then listen to the $\{LANG\_2\}$ segment from start to finish.

2. Provide your similarity scores on all dimensions as explained above.

3. Consider the following:

\- If either of the segments is very garbled or unclear, please check the box “audio issues” and skip the item.

\- If the segments have the same or similar content, but one has additional content relative to the other, please only consider the content shared between the two segments. If the difference in the amount of content is greater than a few words, please move to the question on Semantics and select a score of 1 (“Completely Different”). Where this occurs, you will not be answering questions related to the other expressivity dimensions.

\- If one or both of the segments have leading or trailing silence, please ignore this and try to focus on spoken content only.

\- Two segments can be similar in the presence or absence of the aspects of interest. That is, if two sentences are both equally neutral in any of the categories, we can also consider them to be “similar.” For example, we would consider two segments as being similar in emotion if they were both spoken in a “neutral” tone.

\- Please try to rate the similarity independently of the speakers' voices. For example, in some cases, the source audio may be in a conventionally female voice while the target audio may be in a conventionally male voice. Try your best to focus on how the sentence is uttered in terms of the expressive intent, as outlined above, irrespective of the voice differences.

### M.3 Speaker MOS (SMOS)

#### M.3.1 Task Instructions

Your task is to assess the similarity between the voices in two provided speech samples (utterances).

The utterances may be in different languages, have completely distinct content, or be spoken in very different expressive styles. Your focus should solely be on the vocal characteristics of the voices such as their overall resonance (the voice quality), pitch (higher, lower), power (amplitude or volume), and the overall impression of the speakers these characteristics give you. As an example, some voices may sound more shrill or creaky, hoarse or nasal, breathy or dull. The characteristics described may give you an overall picture of the speaker - their perceived age and gender, for example. If nearly all or all of the voice characteristics are shared and the overall impression of the speakers seems like the same person, then you should give a rating of 5. If none of the voice characteristics are shared and the overall picture is of two very different speakers, then you should give a rating of 1. Scores in the middle should reflect the amount of shared characteristics between the two voices. Please disregard the specific words or meaning of the utterances, the emotions expressed, or expressive characteristics such as emphasis, intonation, or rhythm—none of these should influence how you assess whether the voices are similar.

## Tips on thinking about scoring

\- Example 1: If Voice 1 has the characteristics “younger-sounding, breathy, high-pitched” and Voice 2 has the characteristics “older-sounding, nasal, low-pitched”, none of the voice characteristics are shared and this pair may warrant a score of 1.

\- Example 2: By contrast, if Voice 1 has the characteristics “younger-sounding, breathy, high-pitched” and Voice 2 has the characteristics “younger-sounding, nasal, low-pitched,” at least one attribute (younger-sounding) is shared and this pair may warrant a higher rating possibly a 2 or 3.

Both Examples 1 and 2 are simplifications, but the more characteristics that are shared, the higher the score should be, culminating in scores of 5 for which basically all the characteristics indicate the speaker is the same.

#### M.3.2 Listening Guidelines

1. Utilize a headset for a more precise listening experience.

2. Adjust the volume to a comfortable level during the training. Please avoid changing the volume once the actual evaluation begins.

3. If either of the segments is very garbled or unclear, please check the box “audio issues” and skip the item.

#### M.3.3 Ratings

Please rate the voice similarity on a scale from 1 (Not at all similar) to 5 (Extremely similar):

1. Not at all similar: The voices sound completely different, none of their characteristics are similar.

2. Slightly similar: The voices have minimal similarities but are mostly characterized by noticeable differences.

3. Moderately similar: The voices have some shared characteristics and also some noticeable differences, in equal parts.

4. Very similar: The voices have many shared characteristics, but some minor differences.

5. Extremely similar: The voices sound nearly identical, as if spoken by the same individual.

## N Expressive Data Collection

### N.1 mExpresso

We present specific training information presented to vendors in charge of facilitating data collection from speakers for mExpresso.

#### N.1.1 Resourcing

Scope The goal of this project is to record phrases that are read in different emotions and styles with the given text prompt. In this task, you vendors are given the scripts and each sentence is paired with one style or emotion (e.g. happy, sad, whisper, fast, etc), and their goal is to read the script out loud with the given style. For each style, there will be guidelines to describe how to perform them, and the English examples will also be provided. Your job as a reviewer is to ensure that the recording is clear, it doesn't have any background noise and that the style or emotion has been properly transmitted through the recording of the script.

Style and Performance There are 9 different style requirements for this project (Default, Enunciated, Fast, Whisper, Happy, Sad, Angry, Laughing and Confused), you can go over the details on the performance required for each by visiting this link [We have redacted the link, however the information contained is a single slide providing the following guidelines

General Recording Guideline This slide was used for providing guidance to vendors about recording for mExpresso data collection.

\- Avoid Background Noise: There should be minimal to no background noise in the recording. This includes both ambient noise and mechanical noise such as mouse clicks, fan noise from computers, buzzing from faulty wires. Avoid echo in the background.

\- Recording/Microphone Quality: Low-quality microphones may not accurately capture the full range of frequencies in a human voice, leading to recordings that can sound muffled or blurred.

\- Consistent: The recording should be consistent across recordings in the whole dataset from the same speaker, including volume, recording quality. Speech Clarity: The voice should be clear and easily understandable. The speaker should avoid mumbling or rushing through sentences.

as well as several example audios]

Take into consideration that it is allowed for the vendor to overact the required style, to ensure that anyone is able to recognize the style that they are portraying.

Quality Assurance Vendors were instructed to monitor the quality of mExpresso recordings and re-record when quality expectations were not met. The following instructions regarding quality were communicated to the vendor:

Valid recordings meet the following criteria:

1. The style and the emphasis of the original source recording are correctly reflected in the recorded target

2. Be intelligible.

3. Contain exactly the sentence that was provided in Mike.

Note: If a sentence contains a typo and its correct spelling is clear, the creator has been asked to record the sentence correctly (e.g. “When I was at the zoo, I saw a elephant!” should be recorded as “When I was at the zoo, I saw an elephant”. If the sentence doesn’t sound coherent in your language, is unintelligible to record, or is in another language, please use the button “Skip;; to report it (e.g. “Did you know truck on my way?”).

4. Be clear without any distortion or background noise.

Invalid recordings meet the following criteria:

1. The style and emphasis of the original source recording IS NOT reflected in the recorded target

2. Empty or incomplete.

3. Volume is too low (barely understandable at maximum level) or too high (the speaker is shouting).

4. Contain one or several pauses or hesitations.

5. Have background noise (people talking, traffic, street or home noise).

6. Recording does not match written sentences.

7. Not spoken by a native speaker.

8. Have mispronounced words of the assigned language.

9. Recording voice has a speech impediment (a lisp or a stutter) or other condition that could affect their voice (e.g. sore throat).

10. Recording voice sounds like it's automatically generated.

11. Too much silence before, in the middle or at the end of the recording. 1-2 seconds is acceptable at the beginning and at the end. Pauses in between sentences of the same utterances should be avoided.

### N.2 mDRAL

We present an overview of various aspects of the data collection protocol used to collect mDRAL data.

#### N.2.1 Resourcing

Moderators / Producers The producer, or moderator, is the person responsible for choosing suitable people out of the pre-approved pool, planning, leading the conversations, choosing utterances for re-enactment, helping the participants to reach the desirable outcome.

Keeping all these responsibilities in mind, we were looking for people who understood easily what the purpose of the project was, could handle the technical part and were able to troubleshoot, since this project required a fair amount of problem solving.

The initial training consisted of self-study, follow-up Q&A session with the project manager, tools being set up in a specific way required by the project, pilot conversation done by moderator to see if they are able to execute many more after that and post-processing, following specific set of rules. Since initial time input and effort wasn't minor, we were looking for long-term cooperation, not to waste any effort on both sides.

Participants We instructed the moderators to set up a quick qualification call with each resource in the participation pool, prior to planning a conversation with the resource. During this call, moderators explained the process in the nutshell, using the time to have a short conversation with the applicant in both their native language and in English to see, if their self-assessment was correct, they understood what was required from them and for them to try the re-enactment itself. Moderators prepared three short sentences in English, asking the applicant to read them with random prosodic markers or emotions present, followed by their re-enactment into the native language.

Applicant was able to decline participation in case they were not feeling up to the task, while the moderator was able to reject the applicant based on re-enactment or language skills. A certain percentage of applicants were indeed rejected during this process. After an applicant was approved, they received a randomly generated token to be identified by in files collected during the project.

#### N.2.2 Conversation

Time Effort We record ten minutes of a free-flowing conversation, followed by one hour of re-enactment. In some cases, we needed to prolong the re-enactment because of technical issues. In other cases the participants agreed to proceed with a longer re-enactment part, to re-enact more pairs out of a conversation with a potential to collect quality data from. This was only done in case the participants confirmed not feeling fatigued.

Set-up A Zoom call was planned for the participants. All three of them joined the call with cameras on, to create a more personal environment. Moderator explained the purpose of the project and the process and presented the prompts for the participants to choose from. Participants agreed on one topic to proceed with, the moderator muted him/herself and turned off the camera. After ten minutes, the moderator turned his/her camera on, informing the participants that their time is up, asking them to rejoin the same call after 10 minutes.

Based on the fact we were primarily looking for participants native in the target language and strong in the English language, we saw a noticeable struggle in cases where the conversation was recorded in the target (native) language, followed by the non-native English re-enactment. Participants struggled not only with the language part, but also with the ability to use all prosodic markers so natural for them in the native language. Bearing this in mind, we opted for English conversation with target language re-enactment in the live project.

Prompts and Topics In the pre-launch process, our team worked on a list of topics created based on a pre-configured liset, adding a few more that proved efficient during the pilot. Before the call, the moderator chose five topics for the participants to choose from. Right before every conversation started, both participants agreed on one to go with. We noticed that the participants were often choosing safe topics to talk about, resulting in few of them being re-used often, but despite this fact, the free-flowing conversation naturally led them to other topics, ending up talking about a free range of unplanned topics.

#### N.2.3 Re-enactment

Hand-written notes were used by the moderator to establish utterances well suited for the re-enactment. The utterances were chosen by the same principal and re-enacted in the same way. Every utterance was replayed as many times as required and re-enacted until the desired result was reached.

In a situation, where one of the participants did not show up to the planned conversation, the moderator was acting as a conversation partner for the first participant, given the option to re-enact his/her part of the conversation later. Despite this not being required from the moderators, they usually proceed with re-enactment of their part, not to lose usable data. Skipping two self-re-enactments would essentially result in a need for an additional conversation to be planned. This way, moderators are seen as recycled resources in the data collected.

In a situation where one of the participants failed to re-join the call for the re-enactment part, moderator aimed to re-schedule either the whole re-enactment, or a partial one with a missing resource. Worst case scenario, only the re-enactment from one participant was used in the final output.

#### N.2.4 Quality Control

During the pilot run, we discovered faulty fragments in a sense that some of the fragments collected were empty, containing a significant background noise, or cases where the OG (original) and RE (re-enacted) audios were mismatched.

To prevent this from happening, we adjusted our internal tool to perform a 100% human QA on the whole content. Using the combination of both audios and transcripts, we were checking the following:

1. OG audio not being empty

2. OG audio not containing a significant background noise

3. OG audio not containing a significant voice overlap

(a) If present, the fragment was suggested as not to be used

4. Transcript of OG audio being correct

(a) If not, providing a correct transcript later implemented in the .txt files prior to delivery.

5. RE audio not being empty

6. RE audio not containing a significant background noise

7. RE audio not containing a significant voice overlap

(a) If present, the fragment was suggested as not to be used

8. Transcript of RE audio being correct

(a) If not, providing a correct transcript later implemented in the .txt files prior to delivery.

Due to the Zoom setting enabling the creation of two separate audio files for each participant, while the re-enactment was done, the audio from the second participant was not being replayed. This way, spotting a strong voice overlap was not spotted until the QA was done on fragments pulled out by the script.

Non-significant back-channel, laughter or a short response was not presenting an issue, strong overlap was flagged.
