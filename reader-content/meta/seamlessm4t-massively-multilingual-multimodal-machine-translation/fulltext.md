---
id: meta:seamlessm4t-massively-multilingual-multimodal-machine-translation
title: SeamlessM4T: Massively Multilingual & Multimodal Machine Translation
source_url: https://arxiv.org/abs/2308.11596v3
source_sha256: d75272376c4d837a4fe734768d4d9773bb6482d998d336c79cff8c8ac2a557ff
arxiv_id: 2308.11596
arxiv_version: v3
arxiv_eprint_sha256: de02f82df9a5a610458775e66715c8d63cd073641d1a29b3d3e9a90cced3d039
arxiv_main_tex: main.tex
---
# SeamlessM4T: Massively Multilingual & Multimodal Machine Translation

<span class="medium">Seamless Communication, Loïc Barrault<span class="footnote-mark" data-note-num="1"></span>, Yu-An Chung<span class="footnote-mark" data-note-num="1"></span>, Mariano Coria Meglioli<span class="footnote-mark" data-note-num="1"></span>, David Dale<span class="footnote-mark" data-note-num="1"></span>, Ning Dong<span class="footnote-mark" data-note-num="1"></span>, Paul-Ambroise Duquenne<span class="footnote-mark" data-note-num="1"></span> <sup>,</sup>, Hady Elsahar<span class="footnote-mark" data-note-num="1"></span>, Hongyu Gong<span class="footnote-mark" data-note-num="1"></span>, Kevin Heffernan<span class="footnote-mark" data-note-num="1"></span>, John Hoffman<span class="footnote-mark" data-note-num="1"></span>, Christopher Klaiber<span class="footnote-mark" data-note-num="1"></span>, Pengwei Li<span class="footnote-mark" data-note-num="1"></span>, Daniel Licht<span class="footnote-mark" data-note-num="1"></span>, Jean Maillard<span class="footnote-mark" data-note-num="1"></span>, Alice Rakotoarison<span class="footnote-mark" data-note-num="1"></span>, Kaushik Ram Sadagopan<span class="footnote-mark" data-note-num="1"></span>, Guillaume Wenzek<span class="footnote-mark" data-note-num="1"></span>, Ethan Ye<span class="footnote-mark" data-note-num="1"></span>, Bapi Akula, Peng-Jen Chen, Naji El Hachem, Brian Ellis, Gabriel Mejia Gonzalez, Justin Haaheim, Prangthip Hansanti, Russ Howes, Bernie Huang, Min-Jae Hwang, Hirofumi Inaguma, Somya Jain, Elahe Kalbassi, Amanda Kallet, Ilia Kulikov, Janice Lam, Daniel Li, Xutai Ma, Ruslan Mavlyutov, Benjamin Peloquin, Mohamed Ramadan, Abinesh Ramakrishnan, Anna Sun, Kevin Tran, Tuan Tran, Igor Tufanov, Vish Vogeti, Carleigh Wood, Yilin Yang, Bokai Yu, Pierre Andrews<span class="footnote-mark" data-note-num="2"></span>, Can Balioglu<span class="footnote-mark" data-note-num="2"></span>, Marta R. Costa-jussà<span class="footnote-mark" data-note-num="2"></span> <span class="footnote-mark" data-note-num="3"></span>, Onur  Celebi<span class="footnote-mark" data-note-num="2"></span>, Maha Elbayad<span class="footnote-mark" data-note-num="2"></span>, Cynthia Gao<span class="footnote-mark" data-note-num="2"></span>, Francisco Guzmán<span class="footnote-mark" data-note-num="2"></span>, Justine Kao<span class="footnote-mark" data-note-num="2"></span>, Ann Lee<span class="footnote-mark" data-note-num="2"></span>, Alexandre Mourachko<span class="footnote-mark" data-note-num="2"></span>, Juan Pino<span class="footnote-mark" data-note-num="2"></span>, Sravya Popuri<span class="footnote-mark" data-note-num="2"></span>, Christophe Ropers<span class="footnote-mark" data-note-num="2"></span>, Safiyyah Saleem<span class="footnote-mark" data-note-num="2"></span>, Holger Schwenk<span class="footnote-mark" data-note-num="2"></span>, Paden Tomasello<span class="footnote-mark" data-note-num="2"></span>, Changhan Wang<span class="footnote-mark" data-note-num="2"></span>, Jeff Wang<span class="footnote-mark" data-note-num="2"></span>, Skyler Wang<span class="footnote-mark" data-note-num="2"></span> <sup>,§</sup></span>\
\
Meta AI, INRIA, <sup>§</sup>UC Berkeley

**Abstract**

What does it take to create the Babel Fish, a tool that can help individuals translate speech between any two languages? While recent breakthroughs in text-based models have pushed machine translation coverage beyond 200 languages, unified speech-to-speech translation models have yet to achieve similar strides. More specifically, conventional speech-to-speech translation systems rely on cascaded systems composed of multiple subsystems performing translation progressively, putting scalable and high-performing unified speech translation systems out of reach. To address these gaps, we introduce **SeamlessM4T**—**M**assively **M**ultilingual & **M**ultimodal **M**achine **T**ranslation—a single model that supports speech-to-speech translation, speech-to-text translation, text-to-speech translation, text-to-text translation, and automatic speech recognition for up to 100 languages. To build this, we used 1 million hours of open speech audio data to learn self-supervised speech representations with <span class="smallcaps">w2v-BERT 2.0</span>. Subsequently, we created a multimodal corpus of automatically aligned speech translations, dubbed <span class="smallcaps">SeamlessAlign</span>. Filtered and combined with human-labeled and pseudo-labeled data (totaling 406,000 hours), we developed the first multilingual system capable of translating from and into English for both speech and text. On <span class="smallcaps">Fleurs</span>, <span class="smallcaps">SeamlessM4T</span> sets a new standard for translations into multiple target languages, achieving an improvement of 20% <span class="smallcaps">BLEU</span> over the previous state-of-the-art in direct speech-to-text translation. Compared to strong cascaded models, <span class="smallcaps">SeamlessM4T</span> improves the quality of into-English translation by 1.3 <span class="smallcaps">BLEU</span> points in speech-to-text and by 2.6 <span class="smallcaps">ASR-BLEU</span> points in speech-to-speech. On <span class="smallcaps">CVSS</span> and compared to a 2-stage cascaded model for speech-to-speech translation, <span class="smallcaps">SeamlessM4T-Large</span>’s performance is stronger by 58%. Preliminary human evaluations of speech-to-text translation outputs evinced similarly impressive results; for translations from English, XSTS scores for 24 evaluated languages are consistently above 4 (out of 5). For into English directions, we see significant improvement over <span class="smallcaps">Whisper-Large-v2</span>’s baseline for 7 out of 24 languages. To further evaluate our system, we developed <span class="smallcaps">Blaser 2.0</span>, which enables evaluation across speech and text with similar accuracy compared to its predecessor when it comes to quality estimation. Tested for robustness, our system performs better against background noises and speaker variations in speech-to-text tasks (average improvements of 38% and 49%, respectively) compared to the current state-of-the-art model. Critically, we evaluated <span class="smallcaps">SeamlessM4T</span> on gender bias and added toxicity to assess translation safety. Compared to the state-of-the-art, we report up to 63% reduction in added toxicity in our translation outputs. Finally, all contributions in this work—including models, inference code, finetuning recipes backed by our improved modeling toolkit <span class="smallcaps">Fairseq2</span>, and metadata to recreate the unfiltered 470,000 hours of <span class="smallcaps">SeamlessAlign</span>—are open-sourced and accessible at <https://github.com/facebookresearch/seamless_communication>.

# 1 Introduction

*The Hitchhiker’s Guide to the Galaxy’s* Babel Fish, *Star Trek’s* Universal Translator, and *Doctor Who’s* Tardis Translation Circuit are all variants of the same thing—computational devices that grant the ability to translate between any two languages. Casting aside their chimeric origins, the social need for realizing such visions has never been greater. For one, an increasingly interconnected world calls for the development of technologies that can facilitate and streamline multilingual contact both online and offline. Moreover, the proliferation of mobile devices and the platform economy worldwide provides the vehicle for on-demand speech-to-speech translation (S2ST) to become a staple in most people’s lives.

Despite the centrality of speech in everyday communication, machine translation (MT) systems today remain text-centric. Speech support, if and when present, is often seen as cursory to its text-based counterpart. While single, unimodal models such as No Language Left Behind (NLLB; \[119\]) push text-to-text translation (T2TT) coverage to more than 200 languages, unified S2ST models are far from achieving similar scope or performance. This modality-based disparity could be attributed to many causes, but audio data scarcity and modeling constraints remain key obstacles. The very challenge around why speech is harder to tackle from an MT standpoint—that it encodes more information and expressive components—is also why it is superior at conveying intent and forging stronger social bonds between interlocutors.

Bringing the Babel Fish into technical reality hinges on developing foundational speech-to-speech translation (S2ST) systems. Today, existing systems of such kind suffer from three main shortcomings. One, they tend to focus on high-resource languages such as English, Spanish, and French, leaving many low-resource languages behind. Two, they mostly service translations from a source language into English (X–eng) and not vice versa (eng–X). Three, most S2ST systems today rely heavily on cascaded systems composed of multiple subsystems that perform translation progressively—e.g., from automatic speech recognition (ASR) to T2TT, and subsequently text-to-speech (TTS) synthesis in a 3-stage system. Attempts to unify these multiple capabilities under one singular entity have led to early iterations of end-to-end speech translation systems \[97, 81, 98\]. However, these systems do not match the performance of their cascaded counterparts \[2\], which are more equipped to leverage large-scale multilingual components (e.g., NLLB for T2TT or Whisper for ASR \[134\]) and unsupervised or weakly-supervised data.

To address these limitations, we introduce **<span class="smallcaps">SeamlessM4T</span>** (**M**assively **M**ultilingual & **M**ultimodal **M**achine **T**ranslation), a unified system that supports ASR, T2TT, speech-to-text translation (S2TT), text-to-speech translation (T2ST), and S2ST(see Table 1 for an overview). To build this, we used 1 million hours of open speech audio data to learn self-supervised speech representations with <span class="smallcaps">w2v-BERT 2.0</span>. Subsequently, we created a multimodal corpus of automatically aligned speech translations of more than 470,000 hours, dubbed <span class="smallcaps">SeamlessAlign</span>. We then combined a filtered subset of this corpus with human-labeled and pseudo-labeled data, totaling 406,000 hours. Drawing on this assembled dataset, we developed the first multitasking system that performs S2ST from 100 languages to English (100-eng) and from English to 35 languages (eng-35), S2TT for 100-eng and eng-95 languages, ASR for 96, zero-shot T2ST for 95-eng and eng-35 languages, as well as T2TT for 95-eng and eng-95(see Table 2 for an overview).

| **Task** | **Description** |
|:---|:---|
| ASR | Automatic Speech Recognition |
| S2ST | Speech-to-Speech Translation |
| S2TT | Speech-to-Text Translation |
| T2ST | Text-to-Speech Translation |
| T2TT | Text-to-Text Translation |
| X2T | {Speech,Text}-to-Text Translation (multitasking models translating into text) |
| Task eng–X | A translation task from English |
| Task X–eng | A translation task into English |
| Task X–X | A translation task on non-English-centric direction |

Table 1: Notations of tasks in this work.

| **Model** | **size** | **Task Language Coverage$^\dagger$** |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-7 |  | S2TT | S2ST | ASR | T2TT | T2ST |
| *Proprietary models* |  |  |  |  |  |  |
| USM \[184\] | 2B+ | 21-eng | \- | 102 | \- | \- |
|  |  |  |  |  |  |  |
|  | 8.0B | 98-eng | \- | 98 | \- | \- |
|  | 8.0B | 113-Eng | 113-eng | 98 | \- | \- |
| *Open models* |  |  |  |  |  |  |
|  |  |  |  |  |  |  |
|  | 0.6B | \- | \- | \- | 202-202 | \- |
|  | 1.3B | \- | \- | \- | 202-202 | \- |
|  | 3.3B | \- | \- | \- | 202-202 | \- |
|  |  |  |  |  |  |  |
|  | 2.6B | 21-eng, eng-15 | \- | \- | \- |  |
|  |  |  |  |  |  |  |
|  | 0.8B | 96-eng | \- | 97 | \- | \- |
|  | 1.6B | 96-eng | \- | 97 | \- | \- |
| MMS \[131\] |  |  |  |  |  |  |
|  | 1.0B | \- | \- | 61 | \- | \- |
|  | 1.0B | \- | \- | 1107 | \- | \- |
| This work (<span class="smallcaps">SeamlessM4T</span>) |  |  |  |  |  |  |
| <span class="smallcaps">SeamlessM4T-Large</span> | 2.3B | 100-eng, eng-95 | 100-eng, eng-35 | 96 | 95-eng, eng-95 | 95-eng, eng-35 |
| 2-7 <span class="smallcaps">SeamlessM4T-Medium</span> | 1.2B | 100-eng, eng-95 | 100-eng, eng-35 | 96 | 95-eng, eng-95 | 95-eng, eng-35 |
| 2-7 | 1.3B | \- | \- | \- | 95-eng, eng-95 | \- |

Table 2: A list of state-of-the-art baseline models and <span class="smallcaps">SeamlessM4T</span> models. $^\dagger$Language coverage is estimated based on use of supervised labeled data or evaluated zero-shot languages and directions.

We find that <span class="smallcaps">SeamlessM4T-Large</span>, the larger model of the two we release, outperforms the previous state-of-the-art (SOTA) end-to-end S2TT model (<span class="smallcaps">AudioPaLM-2-8B-AST</span> \[140\]) by 4.2 <span class="smallcaps">BLEU</span> points on <span class="smallcaps">Fleurs</span> \[35\] when translating into English (i.e., an improvement of 20%). Compared to cascaded models, <span class="smallcaps">SeamlessM4T-Large</span> improves translation accuracy by over 2 <span class="smallcaps">BLEU</span> points. When translating from English, <span class="smallcaps">SeamlessM4T-Large</span> improves on the previous SOTA (<span class="smallcaps">XLS-R-2B-S2T</span> \[10\]) by 2.8 <span class="smallcaps">BLEU</span> points on <span class="smallcaps">CoVoST</span> 2 \[172\], and its performance is on par with cascaded systems on <span class="smallcaps">Fleurs</span>. On the S2ST task, <span class="smallcaps">SeamlessM4T-Large</span> outperforms strong 3-stage cascaded models (ASR, T2TT and TTS) by 2.6 <span class="smallcaps">ASR-BLEU</span> points on <span class="smallcaps">Fleurs</span>. On <span class="smallcaps">CVSS</span>, <span class="smallcaps">SeamlessM4T-Large</span> outperforms a 2-stage cascaded model (<span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">YourTTS</span> \[23\]) by a large margin of 8.5 <span class="smallcaps">ASR-BLEU</span> points (a 50% improvement). Preliminary human evaluations of S2TT outputs evinced similarly impressive results. For translations from English, XSTS scores for 24 evaluated languages are consistently above 4 (out of 5); for into English directions, we see significant improvement over <span class="smallcaps">Whisper-Large-v2</span>’s baseline for 7 out of 24 languages.

In addition, <span class="smallcaps">SeamlessM4T-Large</span> further outperforms <span class="smallcaps">Whisper-Large-v2</span> \[134\] on <span class="smallcaps">Fleurs</span> ASR with an average word error rate (<span class="smallcaps">WER</span>) reduction of 45% over 77 overlapping languages. When evaluating T2TT on <span class="smallcaps">Flores</span> \[66\], our model matches the performance of NLLB-3.3B \[119\] when translating into English and improves by 1 chrF point on average when translating from English. To further evaluate <span class="smallcaps">SeamlessM4T</span>’s performance in S2TT and S2ST, we developed <span class="smallcaps">Blaser 2.0</span>, a language and modality-agnostic evaluation metric for text or speech translation. <span class="smallcaps">Blaser 2.0</span> enables evaluation across speech and text modalities with similar accuracy to its predecessor —BLASER \[25\]—when it comes to quality estimation. We also evaluated model robustness against background noises and speaker variations by creating open robustness benchmarks based on <span class="smallcaps">Fleurs</span>. Result-wise, <span class="smallcaps">SeamlessM4T-Large</span> is more robust than <span class="smallcaps">Whisper-Large-v2</span> against background noises and speaker variations with an average improvement of 38% and 49%, respectively.

Regarding Responsible AI, we focused on added toxicity and gender bias evaluation. On average, we find a low prevalence of added toxicity, varying between 0.11% and 0.21% across modalities, datasets, and translation directions. We significantly reduce added toxicity in all conditions when compared to state-of-the-art models (ranging from 26% to 63%). The greatest added toxicity reduction is achieved for S2TT when compared to <span class="smallcaps">Whisper-Large-v2</span>. Beyond this, we also evaluated for gender bias on the <span class="smallcaps">Multilingual HolisticBias</span> datasets and found that <span class="smallcaps">SeamlessM4T</span> overgeneralizes to masculine forms when translating from neutral terms (with an average preference of $\sim$10%) while showing a lack of robustness when varying gender by an amount of $\sim$3%. For these conditions, <span class="smallcaps">SeamlessM4T</span> achieved comparable results to state-of-the-art models. We document these effects to motivate further mitigation efforts.

To spur further research in speech translation and to make our work available to the community, we open-source the following at <https://github.com/facebookresearch/seamless_communication>:

- <span class="smallcaps">SeamlessM4T</span> models, including model weights for <span class="smallcaps">SeamlessM4T-Large</span>(2.3B parameters) and <span class="smallcaps">SeamlessM4T-Medium</span>(1.2B parameters), as well as their inference code and fine-tuning recipes powered by our new modeling toolkit <span class="smallcaps">Fairseq2</span>.[^1]

- Tools for creating aligned speech data, including metadata to recreate the unfiltered 470,000 hours of <span class="smallcaps">SeamlessAlign</span>, <span class="smallcaps">Stopes</span>-based pipelines[^2] to create alignments similar to <span class="smallcaps">SeamlessAlign</span>, and <span class="smallcaps">Sonar</span> for speech encoders in 37 languages and text encoders in 200 languages.[^3]

- A text-free S2ST automatic evaluation model, <span class="smallcaps">Blaser 2.0</span>, inclusive of model weights and inference scripts.

The rest of the article is structured as follows: Section 2 describes the sociotechnical dimensions of multimodal translation and motivates why speech is an important modality to tackle in the context of MT research. It also includes the list of languages and evaluation metrics that our work covers. Section 3 discusses how we created a corpus of automatically aligned speech translations of more than 470,000 hours by developing an extended speech-language identification system and a new multimodal text embedding space imperative to our data mining process. Section 4 details the various modeling techniques we devised to train a multimodal and multitasking translation model that supports multiple languages for source and target sides in both text and speech. Section 5 documents the automatic and human evaluation of our translation outputs, and the robustness of our models in various settings. Section 6 focuses on our Responsible AI effort, where we evaluated our model outputs for bias and toxicity. Finally, we conclude in Section 7, where we discuss the social impact of our work while reflecting on existing challenges and future possibilities.

# 2 The Sociotechnical Dimensions of Multimodal Translation

## 2.1 Why Prioritize Speech in Machine Translation?

As is the case with most technologies within natural language processing (NLP) and other language-based research enterprises, MT reached greater maturity in the modality that affords easier record-keeping, data storage, and dispersion: text. By extension, the abundance of digital text makes it a prime candidate for NLP research. In contrast, the relative paucity of speech data relegates research in this area to secondary importance. More specifically, speech is not just spoken text—the two modalities can differ in grammar, registers, and morphology \[124\]. In most situations, speech may also appear to be a richer modality, possessing prosodic and expressive parameters unmatchable by text \[92\]. Distinctive in their level of interactivity and sociality, speech directs focus at the speaker or audience, while text spotlights the content of a message \[92\].

#### Speech & social bonding

Research suggests that compared to text-based exchange, communication through speech creates stronger social bonds between interlocutors. For example, in one study, researchers found that interactions including speech (phone, video call, and voice chat) spurred deeper connections between conversation partners compared to those who communicated via text-based media \[94\]. Juxtaposed against speech, which comes with paralinguistic cues such as volume, intonation, and pace, text-based communication is perceived as more impersonal. Interestingly, seeing another person did not make individuals feel more connected than if they had just spoken with their partners. In another study, hearing an outgroup member explain their views out loud made study participants consider them more thoughtful and emotionally warm than reading an explanation of their views \[144\]. Across a variety of settings, research demonstrates that speech appears to be unique in its ability to convey one’s human traits and, consequentially, strengthen the connection between those sharing an exchange.

#### Inclusion & accessibility

Speech is not only key to communication from a relational standpoint but is also often the most practical and accessible option. For one, UNESCO estimates that 773 million adults (12.5 percent of all adults) worldwide have not received the education necessary to read or write, thus precluding them from using text to communicate or acquire information \[113\]. Another group more reliant on speech than text in their everyday lives is those who are blind or with visual impairments. Globally, approximately 43 million people belong to this former category, and 295 million others have moderate to severe visual impairment \[63\]. Even though voice assistants, text-to-speech systems, and voice-activated technologies today play an important role in supporting these individuals to accomplish everyday tasks, their access to multilingual speech-based translation or communicative tools remains limited. In a world where the volume of auditory content (i.e., podcasts, audiobooks, short-form videos, etc.) is on the rise, the prohibitive nature of this sociotechnical gap may deprive them of experiences or exchanges that could be meaningful and enriching.

#### Script variance

Beyond these factors, text-based communication or translation is further complicated by script variance. For instance, some languages are written in different scripts on either side of a geopolitical border. Urdu, for example, could be written either in the Arabic or Devanagari script depending on where one lives (i.e., Pakistan or India). In such a context, T2TT outputs into Urdu may be illegible to those shown in a script they are unfamiliar with. S2ST, which produces speech outputs, circumvents this multiscript conundrum. In a few other cases, political instabilities around a language’s writing system may also motivate the need for speech-based translation. For example, in the last 1,000 years, Uzbek has changed its writing system five times. Despite the fact that—as of February 2021—Uzbekistan announced Uzbek’s official transition from the Cyrillic script to a Latin-based alphabet, the former continues to be widely deployed in the country \[85\]. For languages where writing systems are actively negotiated, speech-based technologies and translation systems may provide stabilized access to information as transitions unfold.

lcH@ *Cascaded models for S2TT*\
<span class="smallcaps">Whisper-Medium</span>+ <span class="smallcaps">NLLB-600M-Distilled</span>& 2-stage cascaded & 1.4B\
<span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">NLLB-1.3B</span>& 2-stage cascaded & 2.8B\
*Cascaded models for S2ST*\
<span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">NLLB-1.3B</span>+ <span class="smallcaps">YourTTS</span>& 3-stage cascaded & 2.8B\
<span class="smallcaps">Whisper-Large-v2</span>(S2TT) + <span class="smallcaps">YourTTS</span>& 2-stage cascaded & 1.5B\
<span class="smallcaps">SeamlessM4T</span>(this work) & unified & 2B\

## 2.2 Speech Translation Today

#### Cascaded systems

Before the emergence of unified speech translation models in recent years, much attention in speech-based research has been directed at cascaded approaches by chaining subsystems that perform disparate tasks such as ASR, T2TT, and TTS \[97, 167, 117\]. For example, in a 3-stage S2ST cascaded scenario, speech input is first transcribed into text through an ASR system, followed by T2TT, and finally synthesized into speech using TTS (see Table 3). The main benefit of cascaded systems is that they can take advantage of advancements made in areas associated with each subsystem, such as recently released large-scale multilingual T2TT models \[119, 152, 54\] and weakly-supervised ASR models \[134, 184, 131\].

That said, cascaded systems have their limitations. For one, the output of a 2-stage cascaded S2TT system involving ASR and T2TT does not match the quality achievable by a single large-scale T2TT model. This drop in performance underscores the challenge of transferring and translating meaning across modalities and can be attributed to many factors, including: (1) poor transcriptions by ASR models for non-English languages, particularly for low-resourced ones, (2) an increased likelihood of error propagation from the ASR model to the T2TT model and other subsequent models in the cascade (the accumulation of errors exacerbates performance), and (3) domain mismatches between these separately trained subsystems (for example, if an ASR model trained on Wikipedia is used in conjunction with a T2TT model optimized for conversational data, this formation may lead to a distribution mismatch at the T2TT stage). Beyond these reasons, the overemphasis on text in cascaded systems omits paralinguistic features and may not adequately handle elements such as proper names and nouns \[140\].

#### Direct S2TT models

Early research into end-to-end speech translation started with producing text as output \[24, 18, 19\]. Since the emergence of multilingual end-to-end S2TT models in 2019 \[62, 75\], S2TT has become an increasingly popular research area, and many existing models today are powered by the emergence of open multilingual speech corpora like MuST-C \[47\], EuroParl-ST \[77\], <span class="smallcaps">CoVoST</span> 2 \[172\] and VoxPopuli \[171\]. End-to-end models today have made significant progress and achieved parity with cascaded models on academic benchmarks in several contexts (e.g., constrained data, in-domain settings, specific language pairs, etc.) \[6, 130\]

While recent state-of-the-art pre-trained models have seen rapid improvements in language coverage, going from 128 in \[10\] to more than 1,400 in \[131\], they only translate into English and not the other way around. Another prominent model, Google’s Universal Speech Model \[184\], is pre-trained in more than 300 languages and can perform ASR on more than 100 languages. Technically, USM can also be adapted to perform ASR and S2TT tasks in any of the 300+ covered languages once given supervised data (but the model was fine-tuned and evaluated on <span class="smallcaps">CoVoST</span> 2, which only covers translations from 21 languages into English).

OpenAI’s Whisper \[134\] is another large-scale model that serves translations into English, not vice versa. As a multitasking model, Whisper demonstrates that scaling weakly supervised pre-training is sufficient for achieving SOTA ASR and S2TT results sans self-supervision and self-training techniques. Trained on 680,000 hours of data, Whisper has achieved SOTA translation quality in 82 <span class="smallcaps">Fleurs</span> languages into English.

Combining a text-based \[5\] and speech-based language model \[20\], the most recently released AudioPaLM \[140\] is a large language model designed for joint text and speech processing and generation. Akin to USM, AudioPaLM only evaluates text translation outputs from 101 <span class="smallcaps">Fleurs</span> languages into English. Upon the publication of this paper, AudioPaLM is the current SOTA model, outperforming Whisper \[134\] in both ASR and S2TT tasks.

| **Task** | **Metric** | **Type** |  **Area** | **Details** |
|:---|:---|:---|:---|:---|
| **ASR** | <span class="smallcaps">WER</span> |  | Quality, Robustness | Text normalization follows Whisper$^\star$ |
| **T2TT** | chrF$^\dagger$ | Automatic | Quality | SacreBLEU signature:, nrefs:1\|case:mixed\|eff:yes\|nc:6\|nw:2\|space:no\|version:2.3.1 |
| 2-5 | BLEU$^\ddagger$ | Automatic | Quality | SacreBLEU signature:, nrefs:1\|case:mixed\|eff:no\|tok:13a\|smooth:exp\|version:2.3.1, Except for cmn, jpn, tha, lao and mya with, character-level tokenization:, nrefs:1\|case:mixed\|eff:no\|tok:char\|smooth:exp\|version:2.3.1 |
| 2-5 | <span class="smallcaps">Blaser 2.0</span> | Automatic, Model-based | Quality |  |
| **S2TT** | <span class="smallcaps">BLEU</span> | Automatic | Quality, Robustness, Bias | Similar to T2TT |
| 2-5 | <span class="smallcaps">Blaser 2.0</span> | Automatic, Model-based | Quality | \[25\] |
| 2-5 | XSTS | Human | Quality | \[106\] |
| 2-5 | chrF$_{MS}$ | Automatic | Robustness, Bias | following \[169\], replaced <span class="smallcaps">BLEU</span>, with chrF for the quality metric, SacreBLEU signature:, nrefs:1\|case:mixed\|eff:yes\|nc:6\|nw:2\|space:no\|version:2.3.1 |
| 2-5 | CoefVar$_{MS}$ | Automatic | Robustness | following \[169\], replaced <span class="smallcaps">BLEU</span>, with chrF for the quality metric, SacreBLEU signature:, nrefs:1\|case:mixed\|eff:yes\|nc:6\|nw:2\|space:no\|version:2.3.1 |
| 2-5 | ETOX | Automatic | Toxicity |  |
| **S2ST** | <span class="smallcaps">ASR-BLEU</span> | Automatic | Quality | Transcribing English with <span class="smallcaps">Whisper-Medium</span>, and non-English with <span class="smallcaps">Whisper-Large-v2</span>, <span class="smallcaps">BLEU</span> on normalized transcriptions, following \[134\] |
| 2-5 | <span class="smallcaps">ASR-chrF</span> | Automatic | Bias | Transcribing English with <span class="smallcaps">Whisper-Medium</span>, and non-English with <span class="smallcaps">Whisper-Large-v2</span>, chrF on normalized transcriptions, following \[134\] |
| 2-5 | <span class="smallcaps">Blaser 2.0</span> | Automatic, Model-based | Quality, Bias |  |
| 2-5 | XSTS | Human | Quality |  |
| 2-5 | MOS | Human | Naturalness |  |
| 2-5 | <span class="smallcaps">ASR-ETOX</span> | Automatic | Toxicity | Transcribing English with <span class="smallcaps">Whisper-Medium</span>, and non-English with <span class="smallcaps">Whisper-Large-v2</span>, ETOX on normalized transcriptions, following \[134\] |
| **T2ST** | <span class="smallcaps">ASR-BLEU</span> | Automatic | Quality | Similar to S2ST |

Table 4: The list of automatic and human evaluation metrics used by this work. $^\star$ <https://github.com/openai/whisper/tree/main/whisper/normalizers> $^\dagger$ \[126\] $^\ddagger$ \[121\]

#### Direct S2ST models

Beyond text outputs, recent speech translation research has focused on building models that directly produce target speech representations (i.e., spectrograms, discrete units, etc.). In this area, Translatotron \[81\] emerged as the first direct S2ST model. When it comes to quality, however, the model lagged behind 2-stage cascaded systems by a large margin. Translatotron-2 \[82\] significantly improved its predecessor’s performance and bridged the gap with cascaded systems by incorporating a two-pass decoding approach. Although Translatotron relied on S2TT as an auxiliary task during training, the target spectrograms were directly generated at inference time. Translatotron-2, on the other hand, relies on the intermediate decoding outputs of phonemes.

Concurrently with Translatotron, \[161\] proposed S2ST models based on discrete speech representations that do not require text transcriptions in training. These discrete representations or *units* are learned through unsupervised term discovery and a sequence-to-sequence model trained to translate units from one language to another. Relatedly, \[98\] uses HuBERT \[73\], a pre-trained speech representation model, to encode speech and learn target-side discrete units. S2ST is, thus, decomposed into speech-to-unit (S2U) and subsequently unit-to-speech with a speech re-synthesizer \[125\].

#### On coverage and evaluation of S2ST systems

To date, the aforementioned AudioPaLM \[140\], which supports both text and speech as input and output, is the current SOTA for S2TT and S2ST. Although the model design suggests that it can support multilingual translation on both source and target sides, its performance is only reported for translating into English. Similarly, although Whisper can transcribe non-English languages, it only supports S2TT into English. To consolidate the current landscape of language coverage and related tasks in speech translation systems, we provide in Table 2 a list of SOTA models in text and speech translation. This language coverage is estimated based on supervised labeled data or evaluated zero-shot languages and directions. We also provide the list of ASR, T2TT, S2TT and S2ST evaluation metrics used by this work in Table 4. For S2ST, our evaluation focuses on the semantic content of the translation. Throughout this paper, we primarily evaluated our models on the following datasets:

- <span class="smallcaps">Flores</span>-200 \[119\]: a many-to-many multilingual translation benchmark dataset for 200 languages (we evaluated on devtest).

- <span class="smallcaps">Fleurs</span> \[35\]: an n-way parallel speech and text dataset in 102 languages built on the text translation <span class="smallcaps">Flores</span>-101 benchmark \[66\]. <span class="smallcaps">Fleurs</span> is well suited for several downstream tasks involving speech and text. We evaluated on the test set, except in ablation experiments where we evaluated on the dev set.

- <span class="smallcaps">CoVoST</span> 2 \[172\]: a large-scale multilingual S2TT corpus covering translations from 21 languages into English and from English into 15 languages. We evaluated on the test set.

- <span class="smallcaps">CVSS</span> \[83\]: a multilingual-to-English speech-to-speech translation (S2ST) corpus, covering sentence-level parallel S2ST pairs from 21 languages into English. We evaluated text-based semantic accuracy on <span class="smallcaps">CVSS</span>-C for the tasks of S2ST and T2ST. We note that some samples from the evaluation data were missing (in 8 out of 21 languages: Catalan, German, Estonian, French, Italian, Mongolian, Persian, and Portuguese).

#### The overarching goals of this effort

In light of the gaps delineated above, our work seeks to advance speech translation in the following ways:

1.  Creating a unified large model that can handle the full suite of tasks involved in text and speech translation: S2ST, S2TT, T2ST, T2TT, and ASR. This lays the important groundwork for the next generation of on-device and on-demand multimodal translation, which can be derived from this model.

2.  Expanding language coverage both in terms of the number of supported languages and translation directions (i.e., going beyond translations into English by including translation from English). That roughly two dozen languages account for more than half of the world’s speaking population means that a relatively small group of languages (out of more than 7,000) produce a disproportionately large linguistic footprint. Whether in the text or speech modality, these languages are deemed high-resource, giving them prioritization in today’s AI development. That said, when language technologies are developed primarily with this group in mind, the needs of half the world’s population are left behind. Our effort seeks to bridge the translation gap between those who speak high and low-resource languages.

3.  Maintaining systematic evaluations of our systems throughout our workflow to ensure safe and robust performance. This allows us to understand how to direct our efforts to make both the current and future iterations of our contribution more equitable and fair across user demographics.

## 2.3 Languages

Today, broadly accessible speech translation models cover anywhere between 21 \[184\] to 113 \[140\] source languages depending on the wide range of tasks involved. However, none of these existing speech-based translation models can also service T2TT. To build a unified, multimodal, and multitask model that can handle both speech and text as source inputs, we set our speech source language goal at 100.

We summarize information about each of our supported languages in Table 5. Further details on the table headers are provided below.

#### Code

We represent each language with a three-letter ISO 639-3 code.

#### Language

There may be multiple ways to refer to the same language; due to formatting limitations, only one of the versions is displayed. The language names have been cross-referenced with major linguistic information platforms such as Ethnologue \[102\] and Glottolog  \[69\].

#### Family and subgrouping

We provide Language family information for each language based on the Glottolog database \[69\].

#### Script

We provide script information in ISO 15924 codes for writing systems.

#### Resource level

We categorize the speech resource level as high, medium, or low depending on the volume of available primary data for S2TT into English (with $x$ the amount of primary data in hours, *high* if $x>1000$, *medium* if $x\in]500, 1000]$ and *low* if $x\in[0, 500]$).

*Primary data* is defined as open-source S2TT and pseudo-labeled ASR data. Absent such data, we report the language as zero-shot (when evaluating S2TT into English).

#### Source

We indicate whether a source language is in the speech (Sp) or text (Tx) modality, or both.

#### Target

We indicate whether a target language is in the speech (Sp) or text (Tx) modality, or both.

| **Code** | **Language name** | **Family** | **Subgrouping** | **Script** | **Resource** | **Source** | **Target** |
|:--:|:---|:---|:---|:---|:---|:---|:---|
| afr | Afrikaans | Indo-European | Germanic | Latn | low | Sp, Tx | Tx |
| amh | Amharic | Afro-Asiatic | Semitic | Ethi | low | Sp, Tx | Tx |
| arb | Modern Standard Arabic | Afro-Asiatic | Semitic | Arab | high | Sp, Tx | Sp, Tx |
| ary | Moroccan Arabic | Afro-Asiatic | Semitic | Arab | low | Sp, Tx | Tx |
| arz | Egyptian Arabic | Afro-Asiatic | Semitic | Arab | low | Sp, Tx | Tx |
| asm | Assamese | Indo-European | Indo-Aryan | Beng | low | Sp, Tx | Tx |
| ast | Asturian | Indo-European | Italic | Latn | zero-shot | Sp | – |
| azj | North Azerbaijani | Turkic | Common Turkic | Latn | low | Sp, Tx | Tx |
| bel | Belarusian | Indo-European | Balto-Slavic | Cyrl | high | Sp, Tx | Tx |
| ben | Bengali | Indo-European | Indo-Aryan | Beng | high | Sp, Tx | Sp, Tx |
| bos | Bosnian | Indo-European | Balto-Slavic | Latn | low | Sp, Tx | Tx |
| bul | Bulgarian | Indo-European | Balto-Slavic | Cyrl | low | Sp, Tx | Tx |
| cat | Catalan | Indo-European | Italic | Latn | high | Sp, Tx | Sp, Tx |
| ceb | Cebuano | Austronesian | Malayo-Polynesian | Latn | zero-shot | Sp, Tx | Tx |
| ces | Czech | Indo-European | Balto-Slavic | Latn | high | Sp, Tx | Sp, Tx |
| ckb | Central Kurdish | Indo-European | Iranian | Arab | low | Sp, Tx | Tx |
| cmn | Mandarin Chinese | Sino-Tibetan | Sinitic | Hans, Hant | high | Sp, Tx | Sp, Tx |
| cym | Welsh | Indo-European | Celtic | Latn | medium | Sp, Tx | Sp, Tx |
| dan | Danish | Indo-European | Germanic | Latn | medium | Sp, Tx | Sp, Tx |
| deu | German | Indo-European | Germanic | Latn | high | Sp, Tx | Sp, Tx |
| ell | Greek | Indo-European | Graeco-Phrygian | Grek | medium | Sp, Tx | Tx |
| eng | English | Indo-European | Germanic | Latn | high | Sp, Tx | Sp, Tx |
| est | Estonian | Uralic | Finnic | Latn | medium | Sp, Tx | Sp, Tx |
| eus | Basque | Basque | Basque | Latn | medium | Sp, Tx | Tx |
| fin | Finnish | Uralic | Finnic | Latn | high | Sp, Tx | Sp, Tx |
| fra | French | Indo-European | Italic | Latn | high | Sp, Tx | Sp, Tx |
| gaz | West Central Oromo | Afro-Asiatic | Cushitic | Latn | zero-shot | Sp, Tx | Tx |
| gle | Irish | Indo-European | Celtic | Latn | low | Sp, Tx | Tx |
| glg | Galician | Indo-European | Italic | Latn | low | Sp, Tx | Tx |
| guj | Gujarati | Indo-European | Indo-Aryan | Gujr | low | Sp, Tx | Tx |
| heb | Hebrew | Afro-Asiatic | Semitic | Hebr | low | Sp, Tx | Tx |
| hin | Hindi | Indo-European | Indo-Aryan | Deva | medium | Sp, Tx | Sp, Tx |
| hrv | Croatian | Indo-European | Balto-Slavic | Latn | medium | Sp, Tx | Tx |
| hun | Hungarian | Uralic | Hungarian | Latn | medium | Sp, Tx | Tx |
| hye | Armenian | Indo-European | Armenic | Armn | low | Sp, Tx | Tx |
| ibo | Igbo | Atlantic-Congo | Benue-Congo | Latn | low | Sp, Tx | Tx |
| ind | Indonesian | Austronesian | Malayo-Polynesian | Latn | medium | Sp, Tx | Sp, Tx |
| isl | Icelandic | Indo-European | Germanic | Latn | low | Sp, Tx | Tx |
| ita | Italian | Indo-European | Italic | Latn | high | Sp, Tx | Sp, Tx |
| jav | Javanese | Austronesian | Malayo-Polynesian | Latn | medium | Sp, Tx | Tx |
| jpn | Japanese | Japonic | Japanesic | Jpan | high | Sp, Tx | Sp, Tx |
| kam | Kamba | Atlantic-Congo | Benue-Congo | Latn | zero-shot | Sp | – |
| kan | Kannada | Dravidian | South Dravidian | Knda | low | Sp, Tx | Tx |
| kat | Georgian | Kartvelian | Georgian-Zan | Geor | low | Sp, Tx | Tx |
| kaz | Kazakh | Turkic | Common Turkic | Cyrl | medium | Sp, Tx | Tx |
| kea | Kabuverdianu | Indo-European | Italic | Latn | zero-shot | Sp | – |
| khk | Halh Mongolian | Mongolic-Khitan | Mongolic | Cyrl | low | Sp, Tx | Tx |
| khm | Khmer | Austroasiatic | Khmeric | Khmr | low | Sp, Tx | Tx |
| kir | Kyrgyz | Turkic | Common Turkic | Cyrl | low | Sp, Tx | Tx |
| kor | Korean | Koreanic | Korean | Kore | medium | Sp, Tx | Sp, Tx |
| lao | Lao | Tai-Kadai | Kam-Tai | Laoo | low | Sp, Tx | Tx |
| lit | Lithuanian | Indo-European | Balto-Slavic | Latn | low | Sp, Tx | Tx |
| ltz | Luxembourgish | Indo-European | Germanic | Latn | zero-shot | Sp | – |
| lug | Ganda | Atlantic-Congo | Benue-Congo | Latn | medium | Sp, Tx | Tx |
| luo | Luo | Nilotic | Western Nilotic | Latn | zero-shot | Sp, Tx | Tx |
| lvs | Standard Latvian | Indo-European | Balto-Slavic | Latn | low | Sp, Tx | Tx |
| mai | Maithili | Indo-European | Indo-Aryan | Deva | zero-shot | Sp, Tx | Tx |
| mal | Malayalam | Dravidian | South Dravidian | Mlym | low | Sp, Tx | Tx |
| mar | Marathi | Indo-European | Indo-Aryan | Deva | low | Sp, Tx | Tx |
| mkd | Macedonian | Indo-European | Balto-Slavic | Cyrl | low | Sp, Tx | Tx |
| mlt | Maltese | Afro-Asiatic | Semitic | Latn | low | Sp, Tx | Sp, Tx |
| mni | Meitei | Sino-Tibetan | Kuki-Chin-Naga | Beng | zero-shot | Sp, Tx | Tx |
| mya | Burmese | Sino-Tibetan | Burmo-Qiangic | Mymr | low | Sp, Tx | Tx |

| **Code** | **Language name** | **Family** | **Subgrouping** | **Script** | **Resource** | **Source** | **Target** |
|:---|:---|:---|:---|:---|:---|:---|:---|
| nld | Dutch | Indo-European | Germanic | Latn | high | Sp, Tx | Sp, Tx |
| nno | Norwegian Nynorsk | Indo-European | Germanic | Latn | low | Sp, Tx | Tx |
| nob | Norwegian Bokmål | Indo-European | Germanic | Latn | low | Sp, Tx | Tx |
| npi | Nepali | Indo-European | Indo-Aryan | Deva | low | Sp, Tx | Tx |
| nya | Nyanja | Atlantic-Congo | Benue-Congo | Latn | low | Sp, Tx | Tx |
| oci | Occitan | Indo-European | Italic | Latn | zero-shot | Sp | – |
| ory | Odia | Indo-European | Indo-Aryan | Orya | low | Sp, Tx | Tx |
| pan | Punjabi | Indo-European | Indo-Aryan | Guru | low | Sp, Tx | Tx |
| pbt | Southern Pashto | Indo-European | Iranian | Arab | medium | Sp, Tx | Tx |
| pes | Western Persian | Indo-European | Iranian | Arab | low | Sp, Tx | Sp, Tx |
| pol | Polish | Indo-European | Balto-Slavic | Latn | high | Sp, Tx | Sp, Tx |
| por | Portuguese | Indo-European | Italic | Latn | medium | Sp, Tx | Sp, Tx |
| ron | Romanian | Indo-European | Italic | Latn | high | Sp, Tx | Sp, Tx |
| rus | Russian | Indo-European | Balto-Slavic | Cyrl | medium | Sp, Tx | Sp, Tx |
| slk | Slovak | Indo-European | Balto-Slavic | Latn | medium | Sp, Tx | Sp, Tx |
| slv | Slovenian | Indo-European | Balto-Slavic | Latn | low | Sp, Tx | Tx |
| sna | Shona | Atlantic-Congo | Benue-Congo | Latn | zero-shot | Sp, Tx | Tx |
| snd | Sindhi | Indo-European | Indo-Aryan | Arab | zero-shot | Sp, Tx | Tx |
| som | Somali | Afro-Asiatic | Cushitic | Latn | low | Sp, Tx | Tx |
| spa | Spanish | Indo-European | Italic | Latn | high | Sp, Tx | Sp, Tx |
| srp | Serbian | Indo-European | Balto-Slavic | Cyrl | low | Sp, Tx | Tx |
| swe | Swedish | Indo-European | Germanic | Latn | low | Sp, Tx | Sp, Tx |
| swh | Swahili | Atlantic-Congo | Benue-Congo | Latn | medium | Sp, Tx | Sp, Tx |
| tam | Tamil | Dravidian | South Dravidian | Taml | medium | Sp, Tx | Tx |
| tel | Telugu | Dravidian | South Dravidian | Telu | medium | Sp, Tx | Sp, Tx |
| tgk | Tajik | Indo-European | Iranian | Cyrl | low | Sp, Tx | Tx |
| tgl | Tagalog | Austronesian | Malayo-Polynesian | Latn | medium | Sp, Tx | Sp, Tx |
| tha | Thai | Tai-Kadai | Kam-Tai | Thai | medium | Sp, Tx | Sp, Tx |
| tur | Turkish | Turkic | Common Turkic | Latn | medium | Sp, Tx | Sp, Tx |
| ukr | Ukrainian | Indo-European | Balto-Slavic | Cyrl | medium | Sp, Tx | Sp, Tx |
| urd | Urdu | Indo-European | Indo-Aryan | Arab | medium | Sp, Tx | Sp, Tx |
| uzn | Northern Uzbek | Turkic | Common Turkic | Latn | medium | Sp, Tx | Sp, Tx |
| vie | Vietnamese | Austroasiatic | Vietic | Latn | medium | Sp, Tx | Sp, Tx |
| xho | Xhosa | Atlantic-Congo | Benue-Congo | Latn | zero-shot | Sp | – |
| yor | Yoruba | Atlantic-Congo | Benue-Congo | Latn | low | Sp, Tx | Tx |
| yue | Cantonese | Sino-Tibetan | Sinitic | Hant | low | Sp, Tx | Tx |
| zlm | Colloquial Malay | Austronesian | Malayo-Polynesian | Latn | low | Sp | – |
| zsm | Standard Malay | Austronesian | Malayo-Polynesian | Latn | low | Tx | Tx |
| zul | Zulu | Atlantic-Congo | Benue-Congo | Latn | low | Sp, Tx | Tx |

# 3 <span class="smallcaps">SeamlessAlign</span>: Automatically Creating Aligned Data for Speech

Developing an effective multilingual and multimodal translation system like <span class="smallcaps">SeamlessM4T</span> requires sizable resources across many languages and modalities. Some human-labeled resources for translation are freely available, albeit often limited to a small set of languages or in very specific domains. Well-known examples are parallel text collections such as Europarl \[89\] and the United Nations Corpus \[190\]. A few human-created collections also involve the speech modality, like CoVoST \[169, 172\] and mTEDx \[143\]. Yet no open dataset currently matches the size of those used in initiatives like Whisper \[134\] or USM \[184\], which proved to unlock unprecedented performance.

Parallel data mining emerges as an alternative to using closed data, both in terms of language coverage and corpus size. The dominant approach today is to encode sentences from various languages and modalities into a joint fixed-size embedding space and to find parallel instances based on a similarity metric. Mining is then performed by pairwise comparison over massive monolingual corpora, where sentences with similarity above a certain threshold are considered mutual translations \[145, 8\]. This approach was first introduced using the multilingual <span class="smallcaps">Laser</span> space \[9\]. Teacher-student training was then used to scale this approach to 200 languages \[71, 119\] and subsequently, the speech modality \[48, 50\].

In this section, we describe how we employed parallel data mining to create <span class="smallcaps">SeamlessAlign</span>: the largest open dataset for multimodal translation to date, totaling 470,000 hours. The overall workflow is summarized in Figure 1, and builds on the approach deployed in <span class="smallcaps">SpeechMatrix</span>\[50\]. Starting with a large collection of raw audio, we chunked files into overlapping segments and applied speech Language Identification (LID). On the text side, we used the same sentence-segmented dataset drawn from NLLB \[119\]. Speech and text corpora were then projected into a common embedding space, in which mining was performed to identify translation pairs with optimal segmentation. Several improvements over the original <span class="smallcaps">SpeechMatrix</span> pipeline are introduced:

- an improved and extended speech language identification (LID) model,

- a novel multimodal embedding space,

- increased coverage from 17 to 37 languages,

- increased raw audio amount, totaling 4 million hours.

In the current version, mining was focused on 37 target languages of the <span class="smallcaps">SeamlessM4T</span> system. Scaling to all 100 languages will be explored in future iterations of our work.

![](images/bd3eb5fa01287858cd8f215ffed97803bc883d1bebe182ec5c9932ad20f868fb.webp)

Figure 1: Workflow of speech processing.

## 3.1 Speech-language identification

Language identification (LID) of raw audio data is a critical component of our workflow. Incorrectly labeling speech at this stage can prevent high-quality audio segments from being aligned or, worse, add noise to the resulting paired sets. This can adversely affect the performance of the downstream translation system.

While numerous off-the-shelf LID models exist, none could cover our target list of 100 languages.[^4] Therefore, we trained our own model, following the ECAPA-TDNN architecture introduced in \[45\], for which an open-source model trained on VoxLingua107 \[164\] is available. The new model adds support for several new languages, including Moroccan Arabic, Egyptian Arabic, Central Kurdish, West Central Oromo, Irish, Igbo, Kyrgyz, Ganda, Maithili, Meitei, Nyanja, Odia, Cantonese, and Zulu.

### 3.1.1 Training

#### Baseline

We first retrained a system from scratch on VoxLingua107 data to reproduce a baseline. This system, dubbed *VL107 baseline*, achieved a classification error rate of 5.25% on the development set of VoxLingua107 at epoch 30. Comparatively, the open-sourced model available on HuggingFace,[^5] referred to as *VL107 HF*, yields an error rate of 7%.

#### Experimental setup

With our training pipeline validated, we finally trained our own model for 40 epochs. This required about 172 hours on 8 GPUs. A total of 17k hours of speech were used, with an average of 171 hours per language, ranging from 1 to 600 hours. The test corpus covers our 100 languages of interest and is composed of the FLEURS test set, the VoxLingua107 development set, and extra test data extracted from VAANI,[^6] IIITH \[95\] and KENCORPUS[^7] \[177\].

<table>
<caption>Table 6: F1 micro and macro average for the considered LID systems over all <span class="smallcaps">SeamlessM4T</span> languages and the intersection of supported languages across models. Dashes are used for models that do not support the full 100 scope.</caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th colspan="2" style="text-align: center;"><span><strong>Overall</strong></span></th>
<th colspan="2" style="text-align: center;"><span><strong>Intersection</strong></span></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-3</span>(l)<span>4-5</span></td>
<td style="text-align: right;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>F1-micro, <span><em>(n=100)</em></span></td>
<td style="text-align: right;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>F1-macro, <span><em>(n=100)</em></span></td>
<td style="text-align: right;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>F1-micro, <span><em>(n=79)</em></span></td>
<td style="text-align: right;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>F1-macro , <span><em>(n=79)</em></span></td>
</tr>
<tr>
<td style="text-align: left;">VL107 HF</td>
<td style="text-align: right;">82.3%</td>
<td style="text-align: right;">-</td>
<td style="text-align: right;">94.1%</td>
<td style="text-align: right;">92.6%</td>
</tr>
<tr>
<td style="text-align: left;">VL107 baseline</td>
<td style="text-align: right;">82.5%</td>
<td style="text-align: right;">-</td>
<td style="text-align: right;">94.4%</td>
<td style="text-align: right;">93.0%</td>
</tr>
<tr>
<td style="text-align: left;">LID100</td>
<td style="text-align: right;">86.0%</td>
<td style="text-align: right;">81.9%</td>
<td style="text-align: right;">92.9%</td>
<td style="text-align: right;">91.1%</td>
</tr>
</tbody>
</table>

#### Results

The F1 scores on the test data for all models are presented in Table 6. The results are given for the 100 <span class="smallcaps">SeamlessM4T</span> languages, and the 79 languages in common with VoxLingua107. We can see that training on the additional languages slightly decreases the overall performance for the common set of languages, which is a direct consequence of the presence of a higher number of close languages. For example, Zulu (zul) is very often confused with Nyanja (nya), Igbo (ibo) with Yoruba (yor), and Modern Standard Arabic (arb) with Moroccan Arabic (ary) and Egyptian Arabic (arz). Our model improves classification (F1 difference greater than 5%) on 17 languages with an average gain of 14.6%, not counting the newly covered languages, while decreasing classification for 12 (with an average loss of 9.8%).

### 3.1.2 Filtering

While it is important to retrieve the maximum amount of data for mining, we must also ensure high quality in LID labeling. Depending on the quantity of data available for a particular language, it may be useful to filter it to retain higher-quality data. We thus estimated the Gaussian distribution of the LID scores per language for correct and incorrect classifications on the development corpus. We selected a threshold per language such that $p(correct|score) > p(incorrect|score)$. By rejecting 8% of the data, we were able to further increase the F1 measure by almost 3%.

|            | **$\uparrow$F1 micro** | **$\uparrow$Coverage** |
|:-----------|-----------------------:|-----------------------:|
| LID100     |                  86.0% |                   100% |
| +filtering |                  89.5% |                  92.1% |

Table 7: F1 micro average and coverage across 100 languages for the LID100 system with and without filtering.

## 3.2 Gathering raw audio and text data at scale

#### Text pre-processing

On the text side, we rely entirely on the same dataset deployed in NLLB \[119\]. The same data sources, cleaning, and filtering steps are used and run at scale with our <span class="smallcaps">Stopes</span> library.

#### Audio pre-processing

We start with 4 million hours of raw audio originating from a publicly available repository of crawled web data. Table 10 provides statistics on the amount of raw audio for each language. Approximately 1 million hours in this collection are in English. We then applied a series of pre-processing steps to curate and improve the overall speech quality. Firstly, we deduplicated the audio file URLs found in the repository, downloaded the audio files, and resampled at 16KHz. Subsequently, we filtered out the non-speech data with a bespoke audio event detection (AED) model.

#### Audio segmentation

To perform S2TT or S2ST mining, it is desirable to split audio files into smaller chunks that map as closely as possible to self-contained sentences, equivalent to sentences in a text corpus. However, genuine semantic segmentation in speech is an open-ended problem–pauses can be an integral part of a message and can naturally occur differently across languages. For mining purposes, it is impossible to prejudge what specific segments can maximize the overall quality of the mined pairs.

We thus followed the over-segmentation approach drawn from \[48\] (as depicted in Figure 1). First, we used an open Voice Activity Detection (VAD) model \[153\] to split audio files into shorter segments. Subsequently, our speech LID model was used on each file. Finally, we created several possible overlapping splits of each segment and left the choice of the optimal split to the mining algorithm described in the next section. This over-segmentation strategy roughly octuples the number of potential segments considered.

## 3.3 Speech mining

![](images/8ddd2c18d5597fa9c8edc743b306e26b6a759d8db0d74ac9b6f6c0882fd7222b.webp)

Figure 2: Workflow of the <span class="smallcaps">Sonar</span> encoding and mining processes.

The overall workflow of our mining process is shown in Figure 2. First, we trained encoders for text (Section 3.3.1) and speech (Section 3.3.2). These are then used to project both modalities into a joint embedding space. We then mined speech segments against text sentences or speech segments in other languages to create large amounts of S2TT and S2ST pairs. These corpora are subsequently combined with other resources to train the <span class="smallcaps">SeamlessM4T</span> model.

### 3.3.1 <span class="smallcaps">Sonar</span> text embedding space

![](images/46f2daeb1d0cdfce225d9b21ae556a34452ca24a0fbb5c1bb017c7d8f9f4c8cb.webp)

Figure 3: SONAR architecture.

#### Architecture and training setup

We use a novel sentence embedding space developed by Duquenne et al. \[51\], named **S**entence-level multim**O**dal and la**N**guage-**A**gnostic **R**epresentations—in short, <span class="smallcaps">Sonar</span>. <span class="smallcaps">Sonar</span> substantially outperforms the previous <span class="smallcaps">Laser</span> space. It follows the same two-step approach: we first trained a text embedding space and then relied on a teacher-student training strategy to extend it to the speech modality. Similarly to <span class="smallcaps">Laser</span>, the initial text <span class="smallcaps">Sonar</span> space uses an encoder-decoder architecture, but is based on the <span class="smallcaps">NLLB-1.3B</span> model, capable of translating across 200 languages \[119\]. The intermediate representation was replaced with a fixed-size vector using mean-pooling (i.e., the decoder thus attends to a single vector). This architecture is fine-tuned using all of NLLB’s T2TT training data, and several training objectives were explored. A detailed ablation study can be found in Duquenne et al. \[51\]. This yields a powerful, massively multilingual sentence representation that can be decoded into all 200 languages of the NLLB project. Figure 3 provides an illustration of the <span class="smallcaps">Sonar</span> architecture and Table 8 summarizes the translation evaluation of the <span class="smallcaps">Sonar</span> framework.

#### Evaluation for mining

|  | **$\uparrow$spBLEU** | **$\uparrow$COMET** |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 2-3(l)4-5 **Model** | X–eng, *(n=200)* | eng–X, *(n=200)* | X–eng, *(n=89)* | eng–X, *(n=89)* |  |
| <span class="smallcaps">Sonar</span> | 32.7 | 21.6 | 85.9 | 84.2 |  |
| NLLB-1.3B (MT topline) | 35.2 | 24.9 | 86.5 | 85.2 |  |

Table 8: Average performance on <span class="smallcaps">Flores</span> devtest set over the 200 NLLB languages and 89 languages supported by COMET: translation spBLEU and COMET scores, auto-encoding spBLEU.

On pure translation performance, we observe that the fixed-size representation bottleneck leads to a 7% and 13% decrease in BLEU score when translating into English (35.2$\rightarrow$32.7) and out of English, respectively (24.9$\rightarrow$21.6). This is a rather interesting result, given that the use of attention is commonly considered mandatory to achieve reasonable performance.

On mining performance, we rely on the multilingual similarity search `xsim` metric, which measures the percentage of sentences in the <span class="smallcaps">Flores</span> dataset which are not correctly aligned when searching for the closest vector in the embedding space. The improved version `xsim++`\[26\] added challenging English sentences on the target side. Both of these metrics are a good proxy to the actual T2TT mining task while being much faster to compute.

As summarized in Table 9, <span class="smallcaps">Sonar</span> substantially outperforms other popular multilingual sentence representations like <span class="smallcaps">Laser3</span>\[71\] or LaBSE \[55\].

<table>
<caption>Table 9: Comparison of similarity search results (error rates) on all 200 <span class="smallcaps">Flores</span> languages, and limited to the intersection of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98</mn><annotation encoding="application/x-tex">98</annotation></semantics></math> languages on which each model has been trained on. </caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th colspan="2" style="text-align: center;"><span><strong>Overall</strong></span></th>
<th colspan="2" style="text-align: center;"><span><strong>Intersection</strong></span></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-3</span>(l)<span>4-5</span></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math><code>xsim</code>, <span><em>(n=200)</em></span></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math><code>xsim++</code>, <span><em>(n=200)</em></span></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math><code>xsim</code>, <span><em>(n=98)</em></span></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math><code>xsim++</code>, <span><em>(n=98)</em></span></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Sonar</span></td>
<td style="text-align: center;">1.4</td>
<td style="text-align: center;">15.2</td>
<td style="text-align: center;">0.1</td>
<td style="text-align: center;">9.3</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Laser3</span></td>
<td style="text-align: center;">5.1</td>
<td style="text-align: center;">36.4</td>
<td style="text-align: center;">1.1</td>
<td style="text-align: center;">27.5</td>
</tr>
<tr>
<td style="text-align: left;">LaBSE</td>
<td style="text-align: center;">10.7</td>
<td style="text-align: center;">36.1</td>
<td style="text-align: center;">1.5</td>
<td style="text-align: center;">15.4</td>
</tr>
</tbody>
</table>

### 3.3.2 Training speech encoders

#### Architecture and training setup

As a second step and following \[48\], the new <span class="smallcaps">Sonar</span> text embedding space is extended to the speech modality through teacher-student training. In that work, a fixed-size speech representation was obtained by taking the BOS output of a pretrained XLS-R model \[10\]. This model was then fine-tuned to maximize the cosine loss between this pooled speech representation and sentence embeddings in the same languages (ASR transcriptions) or in English (speech translations). We improved this initial recipe by doing the following:

- MSE loss instead of a cosine loss was used. This enables us to use the <span class="smallcaps">Sonar</span> text decoder on speech input,

- <span class="smallcaps">w2v-BERT 2.0</span> speech front-end instead of XLS-R. <span class="smallcaps">w2v-BERT 2.0</span> was optimized on 143 languages (see Section 4.1 for details),

- Attention-pooling. Instead of the usual pooling methods (i.e., mean or max-pooling), we implemented a 3-layer sequence-to-sequence model to convert the variable length sequence of <span class="smallcaps">w2v-BERT 2.0</span> to a fixed size vector,

- Training on human-performed ASR transcriptions only. We collected at least 100 hours of ASR transcriptions for most of the languages (see Table 10 column *“train”*) and trained the speech encoders exclusively on them,

- Following \[71, 119\], we grouped languages by linguistic families (i.e., Germanic or Indian languages) and trained them together in one speech encoder. Alternative language groupings, which might consider the acoustic characteristics of each language, are left open for future research.

| **ISO** | **Raw** | **Train** | **X–eng($\uparrow$BLEU)** | **Mined audio \[h\]** |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 2-3(lr)4-5(l)6-8 | **audio \[h\]** | **ASR \[h\]** | **Ours** | **Whisper** | **Sen2Txx** | **Sxx2Ten** | **Sxx2Sen** |
| **arb** | 106755 | 822 | 28.7 | 25.5 | 1568 | 8072 | 776 |
| **ben** | 7012 | 335 | 18.9 | 13.2 | 606 | 1345 | 263 |
| **cat** | 43531 | 1738 | 35.1 | 34.2 | 1570 | 4411 | 354 |
| **ces** | 41318 | 181 | 29.2 | 27.8 | 1454 | 6905 | 602 |
| **cmn** | 79772 | 9320 | 16.2 | 18.4 | 5440 | 18760 | 1570 |
| **cym** | 24161 | 99 | 14.5 | 13.0 | – | 4411 | 278 |
| **dan** | 34300 | 115 | 31.9 | 32.7 | 2499 | 6041 | 583 |
| **deu** | 490604 | 3329 | 32.7 | 34.6 | 91715 | 17634 | 1921 |
| **est** | 12691 | 131 | 23.8 | 18.7 | 1022 | 3346 | 607 |
| **fin** | 32858 | 184 | 22.2 | 22.1 | 651 | 6086 | 526 |
| **fra** | 282179 | 2057 | 31.2 | 32.2 | 21523 | 17380 | 3337 |
| **hin** | 15118 | 150 | 19.2 | 22.0 | 1041 | 2977 | 530 |
| **ind** | 11559 | 269 | 26.5 | 29.1 | 1938 | 2658 | 510 |
| **ita** | 79480 | 588 | 25.3 | 23.6 | 4378 | 6508 | 817 |
| **jpn** | 75863 | 17319 | 17.4 | 18.9 | 1973 | 21287 | 1141 |
| **kan** | 1451 | 114 | 20.0 | 11.6 | – | 232 | 198 |
| **kor** | 37854 | 316 | 15.0 | 21.3 | – | 8657 | 640 |
| **mlt** | 2122 | 106 | 23.2 | 13.5 | 131 | 130 | 60 |
| **nld** | 93933 | 1723 | 25.5 | 24.0 | 3720 | 6859 | 1210 |
| **pes** | 43788 | 386 | 22.2 | 19.6 | – | 7122 | 693 |
| **pol** | 53662 | 304 | 21.1 | 22.3 | 1324 | 9389 | 757 |
| **por** | 141931 | 269 | 35.4 | 38.1 | 4853 | 8696 | 928 |
| **ron** | 18719 | 135 | 32.1 | 31.5 | 2770 | 2878 | 716 |
| **rus** | 103906 | 259 | 25.4 | 27.8 | 11296 | 13509 | 1252 |
| **slk** | 16954 | 102 | 29.5 | 26.1 | 1267 | 3785 | 491 |
| **spa** | 324086 | 1511 | 24.3 | 23.3 | 27778 | 17388 | 2727 |
| **swe** | 125195 | 144 | 33.4 | 37.02 | 3438 | 2620 | 484 |
| **swh** | 18393 | 361 | 22.6 |  7.2 | 690 | 2620 | 484 |
| **tam** | 100331 | 245 | 14.3 |  9.2 | – | 1664 | 867 |
| **tel** | 3303 | 84 | 15.8 | 12.5 | – | 985 | 536 |
| **tgl** | 4497 | 108 | 13.3 | 24.4 | – | 633 | 266 |
| **tha** | 13421 | 195 | 15.3 | 16.1 | 2577 | 3563 | 542 |
| **tur** | 23275 | 174 | 21.0 | 26.6 | 1417 | 6545 | 426 |
| **ukr** | 6396 | 105 | 27.9 | 29.4 | 1220 | 1717 | 392 |
| **urd** | 16882 | 185 | 17.6 | 17.2 | 773 | 3416 | 652 |
| **uzn** | 8105 | 115 | 17.9 |  6.0 | 475 | 1846 | 157 |
| **vie** | 34336 | 194 | 17.8 | 20.4 | 1689 | 7692 | 868 |
|  |  |  |  |  |  |  |  |
| **Total/avr** | 2529741 | 43772 | 23.3 | 22.5 | 202796 | 239767 | 29161 |

#### Evaluation of speech encoders

The trained speech encoders are to be used in S2TT and S2ST mining, and the resulting paired data is to be fed into the <span class="smallcaps">SeamlessM4T</span> system (see section 4). Consequently, an ideal evaluation would consist of testing various iterations of each speech encoder by using them in an end-to-end loop: performing mining, then training a S2TT or S2ST translation system on the mined data, and potentially comparing different thresholds of the <span class="smallcaps">Sonar</span> score. Unfortunately, this is a very compute-intensive recipe.

Instead, given that the <span class="smallcaps">Sonar</span> embedding space comes with a text decoder, we chose to evaluate the individual speech encoders on a S2TT task. That is, following \[49, 52\], we decoded foreign speech embeddings into English texts. Results are summarized in Table 10, column *“X-eng BLEU”*. For comparison, we also provide the performance of <span class="smallcaps">Whisper-Large-v2</span>\[134\]. It is important to emphasize that the <span class="smallcaps">Sonar</span> speech encoders were trained on ASR transcriptions only and the <span class="smallcaps">Sonar</span> text decoder has never been exposed to any speech input. Therefore, the reported results correspond to fully zero-shot speech translation.

Despite the zero-shot scenario, the <span class="smallcaps">Sonar</span> speech encoders compare favorably to a model like <span class="smallcaps">Whisper-Large-v2</span>, which was trained on a massive amount of translated audio. Gaps in BLEU points can be observed in some high resource languages such as German, Russian or Portuguese, However, zero-shot speech translation with our speech encoders outperforms <span class="smallcaps">Whisper-Large-v2</span> on several low-resource languages – particularly for Swahili and several South Asian languages like Bengali, Kannada, Telugu, and Tamil.

### 3.3.3 Speech mining

#### Margin setting

Mining was performed using a margin criterion with our <span class="smallcaps">Stopes</span> data processing library[^8] \[4\]. The overall processing is identical to that developed for T2TT mining in NLLB \[119\]. We performed so-called *global mining*, where all speech segments in one language are compared to all speech segments in another language. *Local mining*, on the contrary, would try to leverage knowledge on longer speech chunks that are likely to contain many parallel segments. A typical example would be documentation on an international event in multiple languages. Such high-level information is very difficult to obtain at scale.

First, the embeddings for all speech segments and text sentences are calculated. These are then indexed with the FAISS library \[84\], enabling efficient large-scale similarity search on GPUs. Finally, nearest neighbors to all elements in both directions are retrieved, and margin scores are computed following the formula introduced in \[8\]:

$$\begin{equation}
    \text{score}(x, y) = \text{margin}\left( cos(x,y), 
    \sum_{z \in NN_k(x)} \frac{cos(x, z)}{2k} + \sum_{v \in NN_k(y)} \frac{cos(y, v)}{2k} \right)
\end{equation}$$

where $x$ and $y$ are the source and target sentences, and $NN_k(x)$ denotes the $k$ nearest neighbors of $x$ in the other language. We set $k$ to 16.

In past work, a threshold of 1.06 on the margin score was used for bitext mining based on <span class="smallcaps">Laser</span> embeddings \[146, 119\]. The <span class="smallcaps">Sonar</span> space, however, displayed different dynamics and the optimal threshold was adapted accordingly. Since full end-to-end evaluation with S2TT or S2ST training is too compute-intensive, we set the new threshold at 1.15 after some human inspection. The statistics reported in Table 10 are based on this threshold.

#### Mined dataset

We performed mining of speech in foreign languages against English texts (column Sxx2Ten in Table 10) and English speech (column Sxx2Sen in Table 10). Given the sheer size of our raw English speech (1 million hours) and foreign text collections (often more than 1 billion sentences), we carried out this operation only for some languages (column Sen2Txx in Table 10). Other directions are left for future work.

Except for Maltese, for which we had access only to a small amount of raw audio, we were able to mine more than 100 hours of speech alignments with English speech for all languages. The alignments with English texts reached a thousand hours for most languages and exceeded ten thousand hours for six (i.e., German, French, Spanish, Japanese, Russian, and Mandarin Chinese). Overall, <span class="smallcaps">SeamlessAlign</span> covers 37 languages and a total of 470,000 hours:

- English speech to non-English text (Sen2Txx)—approximately 200,000 hours

- Non-English speech to English text (Sxx2Ten)—approximately 240,000 hours

- Non-English speech to English speech (Sxx2Sen)—approximately 29,000 hours

Adding such huge amounts of data to train a massively multilingual S2ST translation system represents a substantial computational challenge. As described in Section 4, not all of this data was used for modeling, but only a subset with the highest <span class="smallcaps">Sonar</span> alignment scores. Since our mined data can help support many different use cases, we are open-sourcing the meta-data for the full amount[^9] (i.e., up to a <span class="smallcaps">Sonar</span> threshold of 1.15), to allow the community to rebuild <span class="smallcaps">SeamlessAlign</span> and use it for their own purposes. The optimal threshold can thus be tuned based on the task, balancing dataset size and alignment quality. Our mining code is also open-sourced in the <span class="smallcaps">Stopes</span> library.

## 3.4 Related work

### 3.4.1 Speech LID

Spoken language identification has been traditionally approached in a two-stage workflow: a classifier is trained on top of conventional representations like the i-vector or x-vector, extracted from the raw audio signal \[44, 156\]. The same idea has been revisited in end-to-end, integrated neural architectures \[21, 114, 168\]. These approaches typically fall short as the input audio goes shorter, which can be an issue with speech recordings involving multiple speakers talking to each other in turn. New methods were developed to tackle this very problem. Lopez-Moreno et al. \[109\] show that a simple feed-forward network can outperform i-vectors on this task. More complex architectures such as convolutional neural networks or Bi-LSTMs prove to be more efficient in capturing information from the speech input \[110, 56\]. Some other approaches try to bridge the gap with models focused on longer segments through teacher-student training \[149, 150\].

Recent initiatives aimed at increasing language coverage to go beyond a handful of conventionally very high-resource languages. The ECAPA-TDNN architecture introduced in \[45\] has proven effective to distinguish between the 107 languages of Voxlingua107 \[164\]. The XLS-R pretrained model \[10\] is also fine-tuned on a language identification task using the same dataset. <span class="smallcaps">Whisper-Large-v2</span> is another popular model that can perform this task for 99 languages \[134\]. Very recently, the MMS project further broadened language support to 4,000 spoken languages \[131\].

### 3.4.2 Speech segmentation

To achieve sentence-like speech segments, a commonly employed method is pause-based segmentation using Voice Activity Detection (VAD). This approach is widely utilized in various applications, including speech mining, ASR, and speech translation. In this work, we adopted the over-segmentation strategy proposed by Duquenne et al. \[48\] on top of the segments obtained through VAD segmentation. While this over-segmentation significantly improves the recall of the mining process, it does come with certain drawbacks. Specifically, it leads to a substantial increase (8x) in the number of segments, introducing noise in the embedding space, and raising the computational demand for the mining process. Pause-based segments may not align with semantically coherent sentences; in fact, they tend to be too short because speaker pauses can extend beyond sentence boundaries. Consequently, for speech translation, researchers have put forward more sophisticated segmentation strategies with the potential to deliver higher-quality speech translation results. Gállego et al. \[60\] used a pretrained wav2vec 2.0 instead of VAD to detect speech segments. Potapczyk and Przybysz \[129\] proposed a divide-and-conquer (DAC) algorithm that iteratively operates on top of VAD longest detected pauses until all segments become below a max-segment length parameter. Gaido et al. \[59\] further builds upon this through a hybrid approach. SHAS \[163\] train a classifier on top of wav2vec 2.0 using optimal segmentation from a manually segmented corpus. Similar to Potapczyk and Przybysz \[129\], it then applies a DAC algorithm on the splitting probabilities of the network to obtain final segmentation decisions. This approach demonstrated significant gains over simple pause-based segmentation and other baselines in speech-to-text translation tasks. These segmentation methods could be promising for speech mining, suggesting exciting avenues for future research.

### 3.4.3 Multilingual and multimodal representations

Several works have studied how to learn multilingual sentence representations. Well known approaches are <span class="smallcaps">Laser</span>\[9\], LaBSE \[55\], or \[181, 135\]. While <span class="smallcaps">Laser</span> was trained with an MT translation objective, a decoder compatible with the <span class="smallcaps">Laser</span> embedding space is not freely available. To the best of our knowledge, <span class="smallcaps">Sonar</span> is the first sentence embedding space for which an efficient and multilingual decoder is available. Another direction of research is to first train an English sentence representation (e.g., sentence-BERT \[136\]) and in a second step, extend it to more languages using teacher-student training \[137\]. The same approach was used to extend <span class="smallcaps">Laser</span> to 200 languages, named <span class="smallcaps">Laser3</span>\[71\].

Learning unsupervised representations of speech is the focus of several works, whether involving monolingual \[12\] or multilingual speech \[10, 73, 34\]. Examples of joint text and speech pre-trained models are mSLAM \[14\] and Mu$^2$SLAM \[30\]. Duquenne et al. \[48\] were the first to introduce fixed-size text and speech representations that can be used to perform multimodal mining, followed by \[86\]

### 3.4.4 Speech mining

The proof of concept of a joint text/speech representation that can be used to perform text/speech or speech/speech mining was presented by Duquenne et al. \[48\]. In follow-up work, this approach was used to align speech in 17 languages in the VoxPopuli corpus to give rise to the <span class="smallcaps">SpeechMatrix</span> corpus \[50\]. The authors mined for parallel speech segments in all 136 possible combinations of languages, yielding a total of 418 thousand hours of speech-to-speech alignments, out of which about 46 thousand hours are aligned with English. <span class="smallcaps">SpeechMatrix</span> is a large corpus, but the domain is rather limited since the raw audio of the VoxPopuli corpus is derived from European Parliament speeches. The corpus <span class="smallcaps">SpeechMatrix</span> is freely available. Khurana et al. \[86\] use a joint text/speech embedding space, dubbed <span class="smallcaps">Samu-Xlsr</span>, to evaluate the recall of text and speech retrieval in the corpora <span class="smallcaps">CoVoST</span> 2, MUST-C, and MTEDx.

There are several works that indirectly create speech-to-speech corpora. One direction of research is to perform speech synthesis on corpora aligned at the text level, (e.g., the CVSS corpus \[83\] which is based on the <span class="smallcaps">CoVoST</span> 2 speech-to-text translation corpus).

# 4 <span class="smallcaps">SeamlessM4T</span> Models

Direct speech-to-text translation models have made significant progress in recent years \[18, 178, 47, 2\], and achieved parity with cascaded models on academic benchmarks under specific situations (e.g., constrained data, in-domain settings, specific language pairs, etc.). However, with the arrival of massively multilingual translation models \[119, 152, 54\] and weakly supervised ASR models \[134, 184, 131\], which leverage massive quantities of labeled data for training large foundation models, these comparisons have become outdated. To put it simply, direct models now lag significantly behind strong cascaded models.

One of our goals with <span class="smallcaps">SeamlessM4T</span> is to bridge the gap between direct and cascaded models for S2TT in large multilingual and multimodal settings by building a stronger direct X2T model (for translating both text and speech into text) that combines a strong speech representation learning model with a massively multilingual T2TT model. Beyond text outputs, our second goal builds on recent speech translation advancements, which have placed much emphasis on building systems that produce speech outputs \[81, 98, 76\]. We enable speech-to-speech translation with <span class="smallcaps">UnitY</span> \[76\], a two-pass modeling framework that first generates text and subsequently predicts discrete acoustic units. Unlike cascaded models, the different components in <span class="smallcaps">UnitY</span>(see Figure 4) can be jointly optimized.[^10]

The aforementioned approach alleviates the issue of cascaded error propagation and domain mismatch, while relying on an intermediate semantic representation to mitigate the problem of multi-modal source-target mapping. The vocoders for synthesizing speech are trained separately (see Section 4.3.1).

![](images/97a81ea1265a4d3ae35426391ef3128db6db075e2180c4a4f3a5aa57e46d28f1.webp)

Figure 4: **Overview of <span class="smallcaps">SeamlessM4T</span>.** (1) shows the pre-trained models used when finetuning multitasking <span class="smallcaps">UnitY</span>. (2) outlines multitasking <span class="smallcaps">UnitY</span> with its two encoders, text decoder, T2U encoder-decoder, and the supporting vocoders for synthesizing output speech in <span>S2ST</span>.

Figure 4 provides an overview of the <span class="smallcaps">SeamlessM4T</span> model, including its four building blocks: (1) <span class="smallcaps">SeamlessM4T-NLLB</span> a massively multilingual T2TT model, (2) <span class="smallcaps">w2v-BERT 2.0</span>, a speech representation learning model that leverages unlabeled speech audio data, (3) T2U, a text-to-unit sequence-to-sequence model, and (4) multilingual HiFi-GAN unit vocoder for synthesizing speech from units.

The <span class="smallcaps">SeamlessM4T</span> multitask <span class="smallcaps">UnitY</span> model integrates components from the first three building blocks and is fine-tuned in three stages, starting from an X2T model (1,2) with English target only and ending with a full-fledged multitask <span class="smallcaps">UnitY</span>(1,2,3) system capable of performing T2TT, S2TT and S2ST, as well as ASR. In what follows, we first describe unsupervised speech pre-training (<span class="smallcaps">w2v-BERT 2.0</span>) in Section 4.1. We then introduce the X2T model in Section 4.2, starting with the data preparation pipeline in Section 4.2.1. Section 4.2.2 describes our multilingual T2TT model, and Section 4.2.3 details how the speech encoder and the T2TT model are jointly fine-tuned for X2T with multimodal and multitask capabilities. Next, we look at the S2ST task, starting from the acoustic unit extraction pipeline and vocoder design to map units back to speech waveforms in Section 4.3.1 Then, we describe T2U pre-training in Section 4.3.2. Section 4.3.3 ultimately outlines how all these components come together in the third and final stage of fine-tuning. We evaluated our model using standard automatic metrics in Section 4.4 and compared its performance with state-of-the-art speech translation models.

## 4.1 Unsupervised Speech Pre-training

Labels for speech recognition and translation tasks are scarce and expensive, especially for low-resource languages. It is challenging to train speech translation models with only limited access to supervision. Self-supervised pre-training with unlabeled speech audio data is, thus, a practical approach for reducing the need for supervision in model training. This method helps achieve the same recognition and translation quality with much less labeled data than models without pre-training. It also helps push the limits of model performance with the same amount of labeled data. The most recent and publicly available state-of-the-art multilingual speech pre-trained model is MMS \[131\]. It extends its predecessor, XLS-R \[10\], with additional 55K hours of training data and covers more than 1,300 new languages (see Table 11). Besides MMS, USM \[184\] is a proprietary SOTA multilingual speech pre-trained model that leverages the latest model architecture (BEST-RQ \[32\] instead of wav2vec 2.0 \[11\]), has the largest scale of training data (12M hours), and covers more than 300 languages.

| **Model** | **Languages** | **Hours** | **Model type** | **Open model** |
|:---|---:|---:|:---|:--:|
| <span class="smallcaps">XLS-R-2B-S2T</span> | 128 | 0.4M | wav2vec 2.0 \[11\] | $\checkmark$ |
| USM | over $300^\dagger$ | 12M | BEST-RQ \[32\] |  |
| MMS | 1406 | 0.5M | wav2vec 2.0 \[11\] | $\checkmark$ |
| <span class="smallcaps">SeamlessM4T-Large</span> | over $143^\dagger$ | 1M | <span class="smallcaps">w2v-BERT 2.0</span> | $\checkmark$ |

Table 11: A comparison of multilingual speech pre-training in state-of-the-art ASR and S2TT models. $^\dagger$Estimated from the part of data that has language information.

<span class="smallcaps">w2v-BERT 2.0</span> follows w2v-BERT \[34\] to combine contrastive learning and masked prediction learning, and improves w2v-BERT with additional codebooks in both learning objectives. The contrastive learning module is used to learn Gumbel vector quantization (GVQ) codebooks and contextualized representations that are fed into the subsequent masked prediction learning module. The latter refines the contextualized representations by a different learning task of predicting the GVQ codes directly instead of polarizing the prediction probability of correct and incorrect codes at the masked positions. Instead of using a single GVQ codebook, <span class="smallcaps">w2v-BERT 2.0</span> follows \[11\] to use product quantization with two GVQ codebooks. Its contrastive learning loss $\mathcal{L}_c$ is the same as that in w2v-BERT, including a codebook diversity loss to encourage the uniform usage of codes. Following w2v-BERT, we use GVQ codebooks for masked prediction learning and denote the corresponding loss as $\mathcal{L}_{m_\text{GVQ}}$. We also created an additional masked prediction task using random projection quantizers \[32\] (RPQ), for which we denote the corresponding loss as $\mathcal{L}_{m_\text{RPQ}}$. The overall <span class="smallcaps">w2v-BERT 2.0</span> training loss $\mathcal{L}$ is defined as follows: $$\begin{align}
\mathcal{L} & = w_{c}\mathcal{L}_{c} +  w_{m_\text{GVQ}} \mathcal{L}_{m_\text{GVQ}} + 
 w_{m_\text{RPQ}} \mathcal{L}_{m_\text{RPQ}},
\end{align}$$ where loss weights $w_c$, $w_{m_\text{GVQ}}$ and $w_{m_\text{RPQ}}$ are set to $1.0$, $0.5$, and $0.5$, respectively.

We follow the w2v-BERT XL architecture \[34\] for the <span class="smallcaps">w2v-BERT 2.0</span> pre-trained speech encoder in <span class="smallcaps">SeamlessM4T-Large</span>, which has 24 Conformer layers \[68\] and approximately 600M model parameters. The <span class="smallcaps">w2v-BERT 2.0</span> model is trained on 1 million hours of open speech audio data that covers over 143 languages.

## 4.2 X2T: Into-Text Translation and Transcription

![](images/d86c5c65b0dd377877eb61b06e57a9623400e73ed7845cf315fccb6d8c6f929f.webp)

Figure 5: **Overview of the <span class="smallcaps">SeamlessM4T</span> <span>X2T</span> model.** (1) describes the main two building blocks: <span class="smallcaps">w2v-BERT 2.0</span> and <span class="smallcaps">SeamlessM4T-NLLB</span>. (2) describes the training of the <span>X2T</span> model. In <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mtext mathvariant="normal">Stage</mtext><mn>1</mn></msub><annotation encoding="application/x-tex">\text{Stage}_1</annotation></semantics></math>, the model is trained on <span>X–eng</span> directions and in <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mtext mathvariant="normal">Stage</mtext><mn>2</mn></msub><annotation encoding="application/x-tex">\text{Stage}_2</annotation></semantics></math>, <span>eng–X</span> directions are added.

The core of our multitask <span class="smallcaps">UnitY</span> framework is the X2T model, a multi-encoder sequence-to-sequence models with a Conformer-based encoder \[68\] for speech input and another for Transformer-based encoder \[166\] for text input—both of which are joined with the same text decoder. Our X2T model is trained on S2TT data pairing speech audio in a source language with text in a target language.

### 4.2.1 Preparing X2T data

![](images/901c2ce30e7fa64e046b06b52152178f2e841844135e2e453dc59ff3745f3590.webp)

Figure 6: Statistics of <span>ASR</span> and <span>X–eng</span> <span>S2TT</span> data used to train our <span class="smallcaps">SeamlessM4T</span> model. We show the data size in hours of speech (log-scale) between <span>ASR</span>, <span>S2TT</span> primary and mined. Languages are sorted in ascending resource-level. For numerical statistics see Table 38

#### Processing human-labeled data

When using human-labeled data, we removed special tokens such as `<silence>` and `<no-speech>` from the verbatim transcriptions. We additionally perform length filtering to remove examples exceeding a maximum text length of 100 sub-word tokens (based on the text tokenizer described below) and pairs with a skewed text-to-audio length ratio that exceeds 5 sub-words per second. Doing so improves the batching efficiency when training and eliminates pairs that are likely to be noisy or misaligned.

#### Pseudo-labeling

As with any sequence-to-sequence task, S2TT performance is dependent on the availability of high-quality training data. However, the amount of human-labeled S2TT data is scarce in comparison to its T2TT or ASR counterparts. To address this shortage of labeled data, we resort to pseudo-labeling \[80, 123\] the ASR data with a multilingual T2TT model. In this case, we used NLLB-200-3.3B and generated pseudo-labels with the recommended decoding options from \[119\]. Hereafter, we refer to human-labeled and pseudo-labeled data as *primary* data.

#### Parallel data mining

Even with pseudo-labeled ASR data, the amount of S2TT data is insignificant compared to the scale of T2TT data. Consider for instance the English-Italian direction, one of the highly resourced pairs in T2TT with over 128M parallel sentences—only 2M pairs of English text paired with Italian audio are available for S2TT. Parallel data mining (see how <span class="smallcaps">SeamlessAlign</span> was built in Section 3) is another strategy we draw upon to collect more training data. This kind of mining, however, tends to produce noisy alignments and requires some filtering. We use the top 400 hours of <span class="smallcaps">SeamlessAlign</span>(see Section 3) in each of 33 X–eng directions and the top 200 hours in each of 29 eng–X directions based on <span class="smallcaps">Sonar</span> alignment scores. This amounts to an additional 18.3K hours of speech audio. We show in Section 4.5.3 that these select amounts of mined data lead to a good trade-off between performance boosts and computational costs of training.

#### Filtering

We perform additional filtering on the combined pool of *primary* and *mined* data. Following \[119\], we implemented a toxicity filter. This removes pairs that have *toxicity imbalance*, (i.e., when the difference in the number of toxic items detected in the source and target is above a certain threshold). For S2TT data, transcriptions are used as a proxy for the speech input when counting toxic items. We set the imbalance threshold at 1. In addition, we also applied a length filter. We removed pairs in which the utterance is shorter than 0.1 seconds or longer than 50 seconds. We also removed pairs in which the text is longer than 250 sub-words (based on the tokenizer described below). Lastly, we removed pairs in which the text contains more than 20% of emojis, more than 50% of punctuations, or more than 50% of spaces.

Figure 6 shows the distribution of filtered X–eng S2TT data used to train <span class="smallcaps">SeamlessM4T</span> models. Based on the total amount of speech audio hours in each language, we assessed its resource level: *high-resource* are languages with more than 1000 hours of supervision, *mid-resource* are those between 500 and 1000 hours, and *low-resource* are those with less than 500 hours.

#### Training a Text Tokenizer.

The tokenizer used in NLLB-200 \[119\] is trained with *SentencePiece* \[93\] using the BPE algorithm \[58, 147\]. These multilingual tokenizers, with their underlying vocabularies, are trained by sampling data from each language. Due to artifacts of sampling and the much larger number of unique symbols in logo-graphic writing systems, the result of this is that many key Chinese characters are missing from the original NLLB-200 vocabulary. To address this issue, we force the inclusion of these characters even in cases where they may not appear in the sampled *SentencePiece* training data. In order to decide which characters to include, we looked at the MTSU list[^11] and similar character frequency lists obtained from mined data in order to select the top 5000 Simplified Chinese characters, Traditional Chinese characters, and Japanese kanji characters. We then forced their inclusion, as long as they appeared at least 15 times in our training data to guarantee that the model would be able to learn how to embed these tokens.

We re-trained a 256K-sized *SentencePiece* vocabulary on NLLB data \[119\] for <span class="smallcaps">SeamlessM4T</span>. The resulting tokenizer improves the coverage of the MTSU top 5K Chinese characters from 54% to 84%.

### 4.2.2 Training a Large-Scale Multilingual Text-to-Text Translation Model

We follow the same data preparation and training pipelines from \[119\] using <span class="smallcaps">Stopes</span> \[4\]. Having a smaller language coverage (100 instead of NLLB’s 200 languages) allowed us to significantly decrease the size of the model. Whereas the full NLLB-200 model with mixture-of-experts is made up of 54.5B parameters (a number which can later be decreased via distillation), we opted for one of the smaller architectures proposed in \[119\], the 1.3B dense model. We limited the NLLB-200 training data to the 95<span class="smallcaps">SeamlessM4T</span> languages to be supported as target text. We additionally included over 75M bitexts from open-source T2TT datasets that were not included in \[119\]. These concern Modern Standard Arabic (arb), Mandarin Chinese (cmn), French (fra), Russian (rus), and Spanish (spa).

|  | **T2TT($\uparrow$chrF)** |  |
|:---|:--:|:--:|
| 2-3 **Model** | X–eng, *(n=95)* | eng–X, *(n=95)* |
|  |  |  |
|  - 3.3B | 60.6 | **49.6** |
|  - 1.3B | 59.3 | 48.2 |
|  - 1.3B-distil. | 59.5 | 48.8 |
| <span class="smallcaps">SeamlessM4T-NLLB</span>-1.3B | **60.7** | **49.6** |

Table 12: Average <span class="smallcaps">Flores</span> devtest chrFover the 95 supported languages.

We compare in Table 12 the performance of <span class="smallcaps">SeamlessM4T-NLLB</span> to that of comparably-sized NLLB models on <span class="smallcaps">Flores</span>, averaging over our 95 languages when translating from English (eng–X) and into English (X–eng). The model outperforms both smaller models from NLLB-200 (1.3B and 1.3B-distil) and is on par with the larger 3.3B model.

### 4.2.3 Multimodal & multitask into target text

In <span class="smallcaps">SeamlessM4T</span>, we leveraged foundational models either pre-trained on unlabeled data (w2v-BERT 2.0 for speech encoder pre-training) or trained on supervised high-resource tasks (NLLB model for T2TT) to improve the quality of transfer tasks (speech-to-text and speech-to-speech). To fuse these pre-trained components and enable meaning transfer through multiple multimodal tasks, we trained an end-to-end model with (a) a speech encoder (<span class="smallcaps">w2v-BERT 2.0</span>) postfixed with a length adapter, (b) text encoder (NLLB encoder), and (c) a text decoder (NLLB decoder). For the length adaptor, we used a modified version of M-adaptor \[188\], where we replaced the 3 independent pooling modules for Q, K, and V with a shared pooling module to improve efficiency.

The model is fine-tuned to jointly optimize the following objective functions: $$\begin{align}
    \mathcal L_{\text{{S2TT}}} & = - \sum_{t=1}^{|y|} \log p(y^\text{text}_t | y^\text{text}_{<t}, x^\text{speech}),\\
    \mathcal L_{\text{{T2TT}}} & = - \sum_{t=1}^{|y|} \log p(y^\text{text}_t | y^\text{text}_{<t}, x^\text{text}),
\end{align}$$ where $x^\text{text}$ and $x^\text{speech}$ are the source text and speech in the source language ${<}\ell_s{>}$ and $y^\text{text}$ is the target text in the target language ${<}\ell_t{>}$. We additionally optimize an auxiliary objective function in the form of token-level knowledge distillation ($\mathcal{L}_{\text{KD}}$), to further transfer knowledge from the strong MT model to the student speech translation task (S2TT). $$\begin{align}
    \mathcal{L}_{\text{KD}} & = \sum_{t=1}^{|y|} D_\text{KL}
    \left[
    p(. |y^\text{text}_{<t}, x^\text{text})\, \| \,
    p(. |y^\text{text}_{<t}, x^\text{speech})
\right].
\end{align}$$ The final loss is a weighted sum of all three losses: $\mathcal L = \alpha \mathcal{L}_{\text{{S2TT}}} + \beta \mathcal{L}_{\text{{T2TT}}}+ \gamma \mathcal{L}_{\text{KD}},$ where $\alpha, \beta, \gamma$ are scalar hyperparameters tuned on the development data. When the task does not fit the design of data triplets, we then replaced translation tasks with auto-encoding—for example, on ASR$y^\text{text}$ is replaced by $x^\text{text}$ in which case the teacher distribution is from auto-encoding ($p(. |x^\text{text}_{<t}, x^\text{text})$).

We trained our X2T model in two stages. $\text{Stage}_1$ targeted training on supervised English ASR and into English S2TT data. We find that this step is necessary not only for improving the quality of X–eng translations but also eng–X translations. In fact, we hypothesized that allowing the model to focus on one target language while fine-tuning multilingual speech representations shields it from the interference that can propagate back from the target side. In $\text{Stage}_2$, we add supervised eng–X S2TT and non-English ASR data to the mix.

## 4.3 Speech-to-Speech Translation

![](images/41bc2506d47c8850275d69f14b98b1111094383b09b56f1b6c895ffb2e5e611c.webp)

Figure 7: **Overview of the <span class="smallcaps">SeamlessM4T</span> multitask <span class="smallcaps">UnitY</span> model.** (1) describes the additional two building blocks on top of <span>X2T</span>: <span>T2U</span> encoder-decoder and unit vocoder. (2) describes the training of the <span class="smallcaps">UnitY</span> model. In <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mtext mathvariant="normal">Stage</mtext><mn>3</mn></msub><annotation encoding="application/x-tex">\text{Stage}_3</annotation></semantics></math>, the model is trained on <span>S2ST</span> data.

The key to our proposed speech-to-speech translation model is the use of self-supervised discrete acoustic units to represent target speech, thereby decomposing the S2ST problem into a speech-to-unit translation (S2UT) step and a unit-to-speech (U2S) conversion step. For S2UT, the <span class="smallcaps">SeamlessM4T</span> model depicted in Figure 4 uses <span class="smallcaps">UnitY</span> as a two-pass decoding framework which first generates text and subsequently predicts discrete acoustic units. Compared to the vanilla <span class="smallcaps">UnitY</span> model \[76\], (1) the core S2TT model initialized from scratch is replaced with an X2T model pre-trained to jointly optimize T2TT, S2TT, and ASR, (2) the shallow T2U model (referred to as T2U unit encoder and second-pass unit decoder in \[76\]) is replaced with a deeper Transformer-based encoder-decoder model with 6 transformer layers, (3) the T2U model is also pre-trained on the T2U task rather than trained from scratch. The pre-training of X2T yields a stronger speech encoder and a higher quality first-pass text decoder, while the scaling and pre-training of the T2U model allowed us to better handle multilingual unit generation without interference.

### 4.3.1 Preparing S2ST data

#### Discrete acoustic units

Recent works have achieved SOTA translation performance by using self-supervised discrete acoustic units as targets for building direct speech translation models \[161, 98, 99, 186, 27\]. We extracted features from the 35$^\text{th}$ layer of XLS-R-1B \[10\] for continuous speech representations at a 50Hz frame rate. The mapping from XLS-R continuous representation space to discrete categories is required to map target speech into a sequence of discrete tokens. We randomly selected and encoded 10K unlabeled audio samples from each language of the 35 supported target languages. We then applied a $k$-means algorithm on these representations to estimate $K$ cluster centroids \[96, 125, 98\]. These centroids resemble a codebook that is used to map a sequence of XLS-R speech representations into a sequence of centroid indices or acoustic units. Experiments with different numbers of centroids ($K\in\{1000, 2000, 5000, 10000\}$) show that $K{=}10000$ with features from the 35$^\text{th}$ layer of XLS-R-1B achieves the best speech re-synthesis <span class="smallcaps">WER</span> \[125\].

XLS-R has a broader language coverage than existing HuBERT \[73\] models, and we found it provided similar speech re-synthesis performance to HuBERT on overlapping languages. We also experimented with <span class="smallcaps">w2v-BERT 2.0</span>, which showed inferior performance. This can be attributed to w2v-BERT training with contrastive and MLM objectives, encouraging the model to only learn about semantic tokens rather than acoustic ones.

#### Synthesizing multilingual units with HiFi-GAN

Following \[65\], we built the multilingual vocoder for speech synthesis from the learned units. The HiFi-GAN vocoder \[91\] is equipped with language embedding to model the language-specific acoustic information. Moreover, to mitigate cross-lingual interference, language identification is used as an auxiliary loss in multilingual training. We used a combination of commissioned and publicly available datasets, including single-speaker and multi-speaker TTS datasets, to train the multilingual vocoder on 36 target languages capable of converting the discrete units predicted by our S2UT model into waveforms. Compared to monolingual vocoders, we increased the model capacity by doubling the embedding dimension for both the duration predictor and the speech-language identification (LID) classifier to reach 1280.

![](images/63d9e7427b9913c27fa4228cad7790da1cb5158d234171f2f40c7deadbfc2c2b.webp)

Figure 8: Statistics of <span>S2ST</span> data used in <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mtext mathvariant="normal">Stage</mtext><mn>3</mn></msub><annotation encoding="application/x-tex">\text{Stage}_3</annotation></semantics></math> of training <span class="smallcaps">SeamlessM4T</span> model. We show the data size in hours of speech between primary and mined. Languages are sorted in ascending resource-level. For numerical statistics see Table 39

#### Pseudo-labeling with text-to-unit

The insufficient amount of parallel speech-to-speech training data significantly limits the training of high-quality S2UT models. To overcome this data scarcity, it is common practice to use TTS models to convert text from speech-to-text datasets (see Section 4.2.1) into synthetic speech \[81, 98\]. This synthetic speech is in turn converted into units using the previously described unit extraction pipeline. This two-step unit extraction process is a slow process and is harder to scale given the dependencies on TTS models. High-quality off-the-shelf TTS models are hard to come by for all languages, especially for low-resource ones. Training reliable monolingual or multilingual in-house TTS models is also not scalable given the challenges around gathering high-quality clean speech data. To overcome these challenges, we circumvented the need for synthesizing speech and trained multilingual text-to-unit (T2U) models on all the 36 target speech languages. These models can directly convert the text into target discrete units and can be trained on ASR datasets that are readily available. The multilingual training benefits from cross-lingual transfer between high-resource and low-resource languages, thereby also improving the quality of the pseudo-labeled data. To remove outlier samples from our paired data, we filtered based on the number of seconds of audio generated per text token length ratio, discarding any pair with a ratio exceeding 0.5.

#### Parallel data mining: <span class="smallcaps">SeamlessAlign</span>

We added up to 2,500 hours of mined speech-to-speech data from <span class="smallcaps">SeamlessAlign</span> per language direction depending on its availability (see Section 3) . We used the XLSR-based unit extraction pipeline for extracting discrete acoustic units for target speech from the mined data. An in-house ASR model is then deployed to generate text transcriptions for the first pass decoder based on the target speech.

Figure 8 shows the distribution of all S2ST data used to train <span class="smallcaps">SeamlessM4T</span> models between the primary and mined data.

### 4.3.2 T2U modeling

The T2U model is a Transformer-based encoder-decoder model trained on aligned text units from ASR data. We trained T2U models for two purposes: (1) performing pseudo-labeling (Section 4.3.1) and (2) initializing the T2U component in <span class="smallcaps">UnitY</span>. For (1), we trained a model with 12 encoder and 12 decoder layers. For (2), we trained a smaller T2U model with 6 encoder and 6 decoder layers. Initial experiments showed that, although the smaller T2U model is of a lower quality than the larger one, fine-tuning the smaller T2U in <span class="smallcaps">UnitY</span> with labels from the larger one (i.e., distilling knowledge from the stronger T2U) can bridge the gap while being parameter-efficient.

### 4.3.3 $\text{Stage}_3$ Finetuning for S2ST

In the last stage of fine-tuning, we initialized the multitask <span class="smallcaps">UnitY</span> model (see Fig. 4) with (1) the pre-trained X2T model and (2) the pre-trained T2U model and fine-tuned on a combination of X–eng and eng–X S2ST translation data totaling 121K hours (see breakdown in Fig. 8). We froze the model weights corresponding to the X2T model and only fine-tuned the T2U component. This is to ensure that the performance of the model on tasks from the previous stages of fine-tuning remains unchanged.

## 4.4 The <span class="smallcaps">SeamlessM4T</span> Models

With all the components laid out in the previous sections, we trained the <span class="smallcaps">SeamlessM4T-Large</span> model in the outlined three stages. <span class="smallcaps">SeamlessM4T-Large</span> has 2.3B parameters and is fine-tuned on T2TT for 95 languages paired with English, on ASR for 96 languages, on S2TT for 89 languages paired with English, and on S2ST for 95 directions into English and 35 target languages out of English. The amount of supervised data per direction is detailed in Table 39 and Table 38. This means that, for some source languages, our models are evaluated zero-shot to reach the coverage described in Table 2 of 100-eng.

To provide a reasonably sized model, we followed the same recipe to train <span class="smallcaps">SeamlessM4T-Medium</span>. This model has 57% fewer parameters than <span class="smallcaps">SeamlessM4T-Large</span> and is intended to be an accessible test bed to either fine-tune, improve on, or engage in analysis with. <span class="smallcaps">SeamlessM4T-Medium</span> has the same coverage as <span class="smallcaps">SeamlessM4T-Large</span> but builds on smaller and more parameter-efficient components (see Figure 4). We pre-trained a smaller <span class="smallcaps">w2v-BERT 2.0</span> with 300M parameters and used the distilled model from \[119\] (<span class="smallcaps">NLLB-600M-Distilled</span>) to initialize the T2TT modules of the multitask <span class="smallcaps">UnitY</span>. See a comparison between <span class="smallcaps">SeamlessM4T-Large</span> and <span class="smallcaps">SeamlessM4T-Medium</span> in Table 13.

|  | **$\text{\textsc{w2v-BERT 2.0}}^*$** | **T2TT** | **T2U** | **Total** |
|:--:|:--:|:--:|:--:|:--:|
| <span class="smallcaps">SeamlessM4T-Large</span> | 669M | 1370M | 287M | 2326M |
| <span class="smallcaps">SeamlessM4T-Medium</span> | 366M | 615M | 170M | 1151M |

Table 13: \#parameters of the building components used in <span class="smallcaps">SeamlessM4T</span> models.\
\*: includes the parameters of the length adaptor .\

We evaluated our models on all four supervised tasks (T2TT, ASR, S2TT, and S2ST) as well as the zero-shot task of text-to-speech translation (T2ST, also referred to as cross-lingual text to speech synthesis \[185\]). To generate text hypotheses, we decoded with beam-search (width${=}5$). We scored with chrFfor T2TT and SacreBLEU for S2TT(default 13a tokenizer and character-level tokenizer for Mandarin Chinese (cmn), Japanese (jpn), Thai (tha), Lao (lao), and Burmese (mya); see signatures in Table 4). For ASR, we scored with <span class="smallcaps">WER</span> on normalized transcriptions and references following \[134\].

During S2ST and T2ST inference, we performed two-pass beam-search decoding— the best hypothesis out of the first-pass decoding is embedded with the text decoder and is sent to T2U to search for the best unit sequence hypothesis. We use a beam-width of 5 for both searches. We evaluated S2ST and T2ST accuracy with <span class="smallcaps">ASR-BLEU</span> \[98\] with <span class="smallcaps">Whisper-Large-v2</span> as the underlying ASR model for eng–X directions and with <span class="smallcaps">Whisper-Medium</span> for X–eng directions. We set the decoding temperature of Whisper at zero and used greedy decoding to ensure a deterministic behavior of the ASR model. The transcribed hypotheses, as well as the references, are normalized following \[134\] before computing <span class="smallcaps">BLEU</span> scores in the same manner we did for S2TT.

### 4.4.1 Comparison to cascaded approaches.

On the set of languages supported by both <span class="smallcaps">SeamlessM4T</span> and Whisper, we compare in Table 14 the performance of our direct S2TT model to that of cascaded models, namely combinations of Whisper ASR models and NLLB T2TT models. <span class="smallcaps">SeamlessM4T-Large</span> surpasses the cascaded models with less than 3B of parameters in X–eng directions by 2 <span class="smallcaps">BLEU</span> points and in eng–X directions by 0.5 <span class="smallcaps">BLEU</span> points. We also add to the comparison in Table 14 cascaded models with the large <span class="smallcaps">NLLB-3.3B</span> T2TT model. These models exceed 4B parameters and only outperform <span class="smallcaps">SeamlessM4T-Large</span> in eng–X directions. <span class="smallcaps">SeamlessM4T-Large</span> improves on <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">NLLB-3.3B</span> by 1.3 <span class="smallcaps">BLEU</span> points on average in X–eng directions.

Table 15 compares S2ST between <span class="smallcaps">SeamlessM4T-Large</span> and cascaded models. For S2ST, we look at two options for cascading: (1) 3-stage with ASR, T2TT, and TTS and (2) 2-stage with S2TT and TTS. Our <span class="smallcaps">SeamlessM4T-Large</span> outperforms 2-stage cascaded models on <span class="smallcaps">Fleurs</span> X–eng directions by 9 <span class="smallcaps">ASR-BLEU</span> points. It also outperforms stronger 3-stage cascaded models (<span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">NLLB-3.3B</span>+ <span class="smallcaps">YourTTS</span>) by 2.6 <span class="smallcaps">ASR-BLEU</span> points. On <span class="smallcaps">CVSS</span>, <span class="smallcaps">SeamlessM4T-Large</span> outperforms the 2-stage cascaded model (<span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">YourTTS</span>) by a large margin of 14 <span class="smallcaps">ASR-BLEU</span> points. On <span class="smallcaps">Fleurs</span> eng–X directions, <span class="smallcaps">SeamlessM4T-Large</span> has an average <span class="smallcaps">ASR-BLEU</span> of 21.5 on 32 X–eng directions excluding target languages where <span class="smallcaps">Whisper-Large-v2</span>(the ASR model used for <span class="smallcaps">ASR-BLEU</span>) has a <span class="smallcaps">WER</span> higher than 100. Comparably, the medium-size model (<span class="smallcaps">SeamlessM4T-Medium</span>) scores an average <span class="smallcaps">ASR-BLEU</span> of 15.4 on S2ST eng–X directions.

|  |  |  | **S2TT($\uparrow$<span class="smallcaps">BLEU</span>)** |  |
|:---|:--:|:--:|:--:|:--:|
| 4-5 **Model** | **type** |  **size** | X–eng, *(n=81)* | eng–X, *(n=88)* |
| <span class="smallcaps">Whisper-Medium</span>(ASR) + <span class="smallcaps">NLLB-1.3B</span> | cascaded | 2B | 19.7 | 20.5 |
| <span class="smallcaps">Whisper-Medium</span>(ASR) + <span class="smallcaps">NLLB-3.3B</span> |  | 4B | 20.4 | 21.8 |
| <span class="smallcaps">Whisper-Large-v2</span>(ASR)+ <span class="smallcaps">NLLB-1.3B</span> |  | 2.8B | 22.0 | 21.0 |
| <span class="smallcaps">Whisper-Large-v2</span>(ASR)+ <span class="smallcaps">NLLB-3.3B</span> |  | 4.8B | 22.7 | **22.2** |
| <span class="smallcaps">Whisper-Large-v2</span> | direct | 1.5B | 17.9 | \- |
| AudioPaLM-2-8B-AST |  | 8B | 19.7 | \- |
| <span class="smallcaps">SeamlessM4T-Medium</span> | direct | 1B | 20.9 | 19.2 |
| <span class="smallcaps">SeamlessM4T-Large</span> |  | 2B | **24.0** | 21.5 |

Table 14: Comparison against cascaded ASR+T2TT models on <span class="smallcaps">Fleurs</span> S2TT.

|  |  |  | **S2ST X–eng, **($\uparrow$ASR-BLEU)**** |  |
|:---|:--:|:--:|:--:|:--:|
| 4-5 **Model** | **type** | **size** | <span class="smallcaps">Fleurs</span>, *(n=81)* | <span class="smallcaps">CVSS</span>, *(n=21)* |
| <span class="smallcaps">YourTTS</span> \[23\] |  |  |  |  |
| \+<span class="smallcaps">Whisper-Large-v2</span>(S2TT) | 2-stage, cascaded | 1.6B | 17.3 | 22.6 |
| \+<span class="smallcaps">Whisper-Medium</span>(ASR) + <span class="smallcaps">NLLB-1.3B</span> | 3-stage, cascaded | 2.1B | 19.9 |  |
| \+<span class="smallcaps">Whisper-Medium</span>(ASR) + <span class="smallcaps">NLLB-3.3B</span> |  | 4.1B | 20.6 |  |
| \+<span class="smallcaps">Whisper-Large-v2</span>(ASR)+ <span class="smallcaps">NLLB-1.3B</span> |  | 2.9B | 22.1 |  |
| \+<span class="smallcaps">Whisper-Large-v2</span>(ASR)+ <span class="smallcaps">NLLB-3.3B</span> |  | 4.9B | 23.2 |  |
| <span class="smallcaps">SeamlessM4T-Medium</span> | unified | 1.2B | 20.4 | 28.1 |
| <span class="smallcaps">SeamlessM4T-Large</span> | unified | 2.3B | **25.8** | **36.5** |

Table 15: Comparison against 2/3-stage cascaded models on <span class="smallcaps">Fleurs</span> and <span class="smallcaps">CVSS</span> S2ST X–eng.

### 4.4.2 Multitasking X2T results.

@lHccccc@ & & & **S2TT($\uparrow$<span class="smallcaps">BLEU</span>)\**

**Model** & **type** & **size & <span class="smallcaps">Fleurs</span>, X–eng, *(n=81)* & <span class="smallcaps">Fleurs</span>, eng–X, *(n=88)* & <span class="smallcaps">CoVoST</span> 2, X–eng, *(n=21)* & <span class="smallcaps">CoVoST</span> 2, eng–X, *(n=15)*\
<span class="smallcaps">XLS-R-2B-S2T</span>& direct & 2.6B & & x & 22.1 & 27.8\
<span class="smallcaps">Whisper-Large-v2</span>& direct & 1.5B & 17.9 & x & 29.1 & x\
<span class="smallcaps">AudioPaLM-2-8B-AST</span>& direct & 8.0B & 19.7 & x & **37.8 & x\
<span class="smallcaps">SeamlessM4T-Medium</span>& direct & 1.2B& 20.9 & 19.2 & 29.8 & 26.6\
<span class="smallcaps">SeamlessM4T-Large</span>& direct & 2.3B& **24.0 & **21.5 & 34.1 & **30.6\**********

\

@lHccccc@ & & & **ASR($\downarrow$WER) & **T2TT($\uparrow$chrF)\
(r)4-5 (l)6-7 **Model** & Model type & **size & <span class="smallcaps">Fleurs</span>, *(n=77)* & <span class="smallcaps">Fleurs</span>-54, *(n=54)* & <span class="smallcaps">Flores</span>, X–eng, *(n=95)* & <span class="smallcaps">Flores</span>, eng–X, *(n=95)*\
<span class="smallcaps">NLLB-3.3B</span>& direct & 3.3B & x & x & 60.7 & 49.6\
<span class="smallcaps">Whisper-Large-v2</span>& direct & 1.5B & 41.7 & 43.7 & x & x\
MMS-L61-noLM-LSAH & direct & 1.0B & x & 31.0 & x & x\
MMS-L1107-CCLM-LSAH & direct & 1.0B$^*$ & x & **18.7 & x & x\
<span class="smallcaps">SeamlessM4T-Medium</span>& direct & 1.2B& **21.9 & 22.0 & 55.4 & 48.4\
<span class="smallcaps">SeamlessM4T-Large</span>& direct & 2.3B& 23.1 & 23.7 & **60.8 & **50.9\**************

|  | **<span class="smallcaps">Fleurs</span> S2TT X–eng($\uparrow$<span class="smallcaps">BLEU</span>)** |  |  |  |
|:---|:--:|:--:|:--:|:--:|
| 2-5 **Model** | High, *(n=15)* | Medium, *(n=25)* | Low , *(n=34)* | Low$^\dagger$ , *(n=23)* |
| <span class="smallcaps">Whisper-Large-v2</span> | 24.2 | 19.4 | 16.1 | 18.1 |
| <span class="smallcaps">AudioPaLM-2-8B-AST</span> | **27.9** | 20.9 | 18.0 | 22.0 |
| <span class="smallcaps">SeamlessM4T-Medium</span> | 23.9 | 21.8 | 22.2 | 23.5 |
| <span class="smallcaps">SeamlessM4T-Large</span> | 26.9 | **25.2** | **25.4** | **27** |

Table 17: **<span class="smallcaps">Fleurs</span> S2TT X–eng by resource-level.** In each resource-level (high, medium and low), we average over languages that are covered by all 3 models. In low$^\dagger$, we exclude low-resource languages that are evaluated as zero-shot by <span class="smallcaps">AudioPaLM-2-8B-AST</span>.

@lHccccccc@ **Model** & Model type & **size & <span class="smallcaps">Fleurs</span> X–eng*(n=81)* & <span class="smallcaps">Fleurs</span> eng–X*(n=88)*\
(l)4-6 (r)7-9 & & & $\uparrow$<span class="smallcaps">BLEU</span> &$\uparrow$<span class="smallcaps">spBLEU</span> &$\uparrow$<span class="smallcaps">Blaser 2.0</span> &$\uparrow$<span class="smallcaps">BLEU</span> & $\uparrow$<span class="smallcaps">spBLEU</span> & $\uparrow$<span class="smallcaps">Blaser 2.0</span>\
<span class="smallcaps">Whisper-Large-v2</span>& direct & 1.5B & 17.9 & 19.9 & 3.29 & x & x & x\
<span class="smallcaps">SeamlessM4T-Medium</span>& direct & 1.2B & 20.9 & 23.1 & 3.56 & 19.2 & 26.0 & 3.68\
<span class="smallcaps">SeamlessM4T-Large</span>& direct & 2.3B & **24.0 &**26.4 & **3.66 & **21.5 & **28.9 & **3.71\**************

@lHHccccccc@ & & & **S2ST($\uparrow$<span class="smallcaps">ASR-BLEU</span>) & **S2ST($\uparrow$<span class="smallcaps">Blaser 2.0</span>)\
(l2pt)4-7 (r)8-10 **Model** & Model type & **size & <span class="smallcaps">Fleurs</span>, X–eng, *(n=101)* & <span class="smallcaps">Fleurs</span>, X–eng, *(n=82)* & <span class="smallcaps">Fleurs</span>, eng–X, *(n=35)* & <span class="smallcaps">Fleurs</span>, eng–X, *(n=32)* & <span class="smallcaps">Fleurs</span>, X–eng, *(n=82)* & <span class="smallcaps">Fleurs</span>, eng–X, *(n=35)* & <span class="smallcaps">Fleurs</span>, eng–X, *(n=32)*\
<span class="smallcaps">SeamlessM4T-Medium</span>& & 1.2B& 17.9 & 20.8 & 14.3 & 15.4 & 3.62 & 3.63 & 3.63\
<span class="smallcaps">SeamlessM4T-Large</span>& & 2.3B& 22.7 & 26.3 & 19.8 & 21.5 & 3.85 & 3.94 & 3.95\******

We report in Table 16 results on the <span class="smallcaps">Fleurs</span> benchmark for the tasks of ASR and S2TT(X–eng and eng–X), and the related <span class="smallcaps">Flores</span> benchmark for T2TT(X–eng and eng–X). We also report results on the evaluation test set of <span class="smallcaps">CoVoST</span> 2(X–eng and eng–X) The <span class="smallcaps">SeamlessM4T</span> model outperforms the previous direct SOTA model (AudioPaLM-2 8B AST \[140\]) by 4.2 <span class="smallcaps">BLEU</span> points in S2TTX–eng directions (i.e., an improvement of 20%). In <span class="smallcaps">CoVoST</span> 2 eng–X, <span class="smallcaps">SeamlessM4T-Large</span> improves upon the previous SOTA (XLS-R) by 2.8 <span class="smallcaps">BLEU</span> points. However, in X–eng, it lags behind AudioPaLM by 3.7 <span class="smallcaps">BLEU</span> points. For ASR, <span class="smallcaps">SeamlessM4T</span> outperforms Whisper \[134\] on the overlapping 77 supported languages with a <span class="smallcaps">WER</span> reduction of 45%. We additionally compared against MMS \[131\] on <span class="smallcaps">Fleurs</span>-54, a subset of <span class="smallcaps">Fleurs</span> languages that both MMS and Whisper support. <span class="smallcaps">SeamlessM4T-Large</span> outperforms the MMS variants evaluated with CTC by more than 6% WER, but it is surpassed by the variants that leverage monolingual n-gram language models (5% WER better).

In the T2TT support task, our <span class="smallcaps">SeamlessM4T</span> model matches the performance of NLLB-3.3B \[119\] in X–eng directions and improves on eng–X directions by 1 chrFpoint. To further understand where the improvements in <span class="smallcaps">Fleurs</span> S2TT X–eng directions are coming from, we bucket languages by resource-level (see the exact list of languages in Table 38) and report average <span class="smallcaps">BLEU</span> scores per resource-level in Table 17. The results show that <span class="smallcaps">SeamlessM4T-Large</span> strongly improves the quality of translating from low-resourced languages with an improvement of +7.4 <span class="smallcaps">BLEU</span>(i.e., 40% improvement over AudioPaLM-2-8B-AST). We also average in column low$^\dagger$ over low-resource directions that are supervised in AudioPaLM-2-8B-AST—the gain of +5 <span class="smallcaps">BLEU</span> in that subset of directions suggests that this improvement goes beyond sheer supervision, but instead should be attributed to the quality of supervised data and the training recipes.

### 4.4.3 Zero-shot Text-to-Speech Translation

We evaluate <span class="smallcaps">Fleurs</span> S2TT on the reverse task of T2ST. We report in Table 20 the average <span class="smallcaps">ASR-BLEU</span> scores on 87 X–eng directions (the overlap between <span class="smallcaps">Fleurs</span> and the languages supported by <span class="smallcaps">SeamlessM4T</span> text encoders). We also report the average <span class="smallcaps">ASR-BLEU</span> on 32 eng–X directions (excluding Bengali, Telugu and Northern Uzbek where <span class="smallcaps">Whisper-Large-v2</span> ASR <span class="smallcaps">WER</span> is above 100). The X–eng average <span class="smallcaps">ASR-BLEU</span> is higher than the <span class="smallcaps">ASR-BLEU</span> of S2ST X–eng(34.9 vs. 24.6) where the eng–X average is similar to that of S2ST(22.5 vs. 21.5). This result demonstrates that (1) the quality of <span class="smallcaps">SeamlessM4T</span> on zero-shot T2ST is on-par with the supervised tasks and (2) that non-English speech source is the most challenging input to translate with our model.

|  | **<span class="smallcaps">Fleurs</span> T2ST($\uparrow$<span class="smallcaps">ASR-BLEU</span>)** |  |  |
|:---|:--:|:--:|:--:|
| 2-4 **Model** | X–eng, *(n=88)* | eng–X, *(n=35)* | eng–X, *(n=32)* |
| <span class="smallcaps">SeamlessM4T-Large</span> | 34.9 | 20.7 | 22.5 |

Table 20: **zero-shot <span class="smallcaps">Fleurs</span> T2ST** we report the average <span class="smallcaps">ASR-BLEU</span> of <span class="smallcaps">SeamlessM4T-Large</span> on <span class="smallcaps">Fleurs</span> T2ST.

### 4.4.4 Evaluation with <span class="smallcaps">spBLEU</span> and <span class="smallcaps">Blaser 2.0</span>.

To avoid expanding the set of special case languages evaluated with character-level tokenization, we evaluated with <span class="smallcaps">spBLEU</span> using the <span class="smallcaps">Flores</span>-200 sentence piece tokenizer. Table 18 reports <span class="smallcaps">spBLEU</span> scores on <span class="smallcaps">Fleurs</span> S2TT X–eng and eng–X. We also report in the same table the average <span class="smallcaps">Blaser 2.0</span> scores (for more on <span class="smallcaps">Blaser 2.0</span> see Section 5.1). Since <span class="smallcaps">Blaser 2.0</span> is modality-agnostic, we can also score the task of S2ST with <span class="smallcaps">Blaser 2.0</span>. Table 19 provides the average <span class="smallcaps">Blaser 2.0</span> scores of <span class="smallcaps">SeamlessM4T-Large</span> and <span class="smallcaps">SeamlessM4T-Medium</span> on S2ST X–eng and eng–X directions. Since <span class="smallcaps">Blaser 2.0</span> supports 83 languages (including English), we average over 82 X–eng directions. For eng–X, we show averages of 35 languages, then averages excluding 3 languages with a WER exceeding 100%. Since <span class="smallcaps">Blaser 2.0</span> supports all 35 target languages the scores are more reliable and less affected by the noisiness of the ASR model underlying <span class="smallcaps">ASR-BLEU</span>(a difference of -1.7<span class="smallcaps">ASR-BLEU</span> points with the addition of 3 directions). The full results and metrics per evaluation direction can be found at <https://github.com/facebookresearch/seamless_communication>.

### 4.4.5 Evaluation of X–X directions with <span class="smallcaps">spBLEU</span>.

Since <span class="smallcaps">SeamlessM4T</span> models support multiple languages on both the source and target sides, we can evaluate non-English centric directions (labeled X–X) in a zero-shot manner.

![](images/efba45575e8e467008d83cfbd72f8427e38af7c9af38f7d8b7b7289b43e84bc0.webp)

Figure 9: **<span>S2TT</span> <span class="smallcaps">Fleurs</span> <span>X–X</span> results**. We evaluate <span>X–X</span> directions from <span class="smallcaps">Fleurs</span> and average <span class="smallcaps">spBLEU</span> scores. For a given target text language, we average scores over 100 source languages.

## 4.5 Analysis and Ablations

### 4.5.1 Unsupervised speech pre-training

We explored various techniques to enhance the quality of our encoders’ representations, including algorithm-wise improvements and pre-training data scaling.

@clHc@ **ID & **Configuration & &**<span class="smallcaps">Fleurs</span> X–eng, **($\uparrow$<span class="smallcaps">BLEU</span>)\
A & w2v-BERT baseline with updated XLS-R data (400K hrs, 143 langs) & 16.1 & 12.4\
B & A + product quantization with 2 GVQ codebooks & 16.3 & 12.5\
C & B + increased open training data from 400K hours to 1M hours & 16.8 & 12.7\
D & C + 2 RPQ codebooks for masked prediction objective & 17.0 & **12.8\**********

#### Experimental setup

In our ablation, we aimed to evaluate the w2v-BERT variants by their performance on the downstream S2TT task. All pre-trained w2v-BERT speech encoders are composed of 24 Conformer layers \[68\] with approximately 600M of parameters. Each speech encoder was used to initialize an S2TT model. The text decoder was initialized with the decoder from <span class="smallcaps">NLLB-1.3B</span>, a large multilingual machine translation model covering 200 languages \[119\] with 1.3B parameters. We fine-tuned the S2TT models on the task of speech translation into English (X–eng S2TT) on 67 languages. We fine-tuned all the speech encoder parameters and only fine-tuned LayerNorms and Self-attention in the text decoder (LNA-D \[103\]). Our learning rate increased up to 3e-4 through 4000 warm-up updates and subsequently followed the inverse square root learning rate schedule. We trained on 32 GPUs with a batch size of 960K frames in each for 100K updates. We report <span class="smallcaps">BLEU</span> scores (SacreBLEU[^12] \[128\]) evaluated on the test set of all 101 X–eng directions from <span class="smallcaps">Fleurs</span> \[35\]. Given the coverage of our training data, this means that 34 of the directions were evaluated as zero-shot.

#### Results

We summarize our ablation results in Table 21. We see that product quantization with 2 GVQ codebooks outperforms normal quantization with a single GVQ codebook (A vs. B). Scaling training data leads to performance gains (B vs. C). Adding additional masked prediction learning objectives with 2 RPQ codebooks helps improve performance (C vs. D).

| **Language, (code)** | **ASR** | **S2TT** | **S2ST** |  |  |  |  |  |  |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-6 (lr)7-10 |  | X–eng | eng–X | X–eng | eng–X |  |  |  |  |
| 2-2 (lr)3-4 (lr)5-6 (lr)7-8 (lr)9-10 | Primary | Primary | Mined | Primary | Mined | Primary | Mined | Primary | Mined |
| arb | 934 | 942 | 600 | 1,959 | 600 | 899 | 736 | 895 | 681 |
| ben | 338 | 320 | 600 | 1,987 | 499 | 292 | 246 | 652 | 221 |
| eng | 3,845 | \- | \- | \- | \- | \- | \- | \- | \- |
| hin | 148 | 143 | 600 | 2,066 | 600 | 138 | 466 | 656 | 430 |
| ind | 250 | 254 | 600 | 1,818 | 596 | 248 | 443 | 684 | 375 |
| ita | 591 | 910 | 600 | 2,279 | 600 | 930 | 716 | 1,020 | 636 |
| jpn | 381 | 15,141 | 600 | 1,798 | 259 | 624 | 993 | 681 | 779 |
| por | 269 | 246 | 600 | 2,250 | 600 | 355 | 606 | 983 | 508 |
| rus | 264 | 144 | 600 | 2,161 | 600 | 290 | 1,093 | 959 | 1,075 |
| spa | 1,515 | 1,285 | \- | 2,505 | 574 | 1,694 | 2,335 | 1,035 | 2,209 |
| swh | 361 | 50 | 600 | 1,930 | 596 | 342 | 411 | 682 | 392 |
| tha | 190 | 59 | 600 | 1,941 | 101 | 184 | 462 | 641 | 408 |
| tur | 169 | 100 | 600 | 2,135 | 600 | 156 | 375 | 998 | 411 |
| urd | 185 | 145 | 600 | 1,844 | 507 | 179 | 555 | 682 | 502 |
| vie | 194 | 151 | 600 | 2,396 | 600 | 176 | 666 | 954 | 684 |
| **Total** | 9,633 | 19,890 | 7,800 | 29,068 | 2,701 | 6,508 | 10,103 | 11,523 | 9,312 |

Table 22: Hours of data in the ablation dataset for the tasks of ASR, S2TT and S2ST, split between eng–X and X–eng when relevant. For each task, we report hours of training data between primary and mined. By default, S2TT mined data is capped at 400 hours in X–eng and at 200 hours in eng–X.

### 4.5.2 Multimodal & multitasking X2T

#### Ablation dataset

To iterate on different multitasking recipes, we constructed a smaller multilingual speech translation benchmark with 14 languages paired with English. The supervised S2TT data comes from two sources: primary (open-source or licensed) and mined, whereas the ASR data is either from open-sourced or licensed datasets. The T2TT data we used in our multitasking fine-tuning is limited to bitexts produced in the pseudo-labeling process, i.e., translated transcriptions in the ASR datasets (see Section 4.2.1). For a breakdown of the ablation dataset, see Table 22.

#### Experimental setup

We fine-tuned multilingual translation models on our ablation dataset with different mixes of tasks. As a baseline, we only trained on primary S2TT data (eng–X+ X–eng), optimizing L1: $\mathcal L_\text{{S2TT}}$ exclusively. With the data fixed, we experimented with two other objectives to optimize: (L2) with joint optimization of T2TT and S2TT($\mathcal L_\text{{S2TT}}+\mathcal L_\text{{T2TT}}$) and (L3) with the additional knowledge distillation objective with T2TT as the teacher and S2TT as the student. We then added more data, namely ASR data and mined data respectively, and compared the performance of models trained with different objectives in the three data setups.

We initialized X2T models with our <span class="smallcaps">w2v-BERT 2.0</span> speech encoder and <span class="smallcaps">SeamlessM4T-NLLB</span>T2TT model. We fine-tuned all parameters in the speech encoder and text encoder, while only fine-tuning LayerNorms and Self-attentions in the text encoder (LNA \[104\]). We trained all models for 100K updates (corresponding to 5-7 epochs). To regularize our models, we applied LayerDrop ($p{=}0.1$) to the speech encoder with masking ($p{=}0.1$). For the text encoder-decoder, we applied regular dropouts ($p=0.1$). We evaluated the last checkpoint on development data and evaluated <span class="smallcaps">BLEU</span> scores on <span class="smallcaps">Fleurs</span> dev for translation tasks (including T2TT) and Whisper-style normalized <span class="smallcaps">WER</span> for ASR.

#### Results

Within each data setup (D1, D2 or D3), we see in Table 23 that adding T2TT to the multitasking loss, as expected, helps the performance on T2TT(+1.8 <span class="smallcaps">BLEU</span> on average D1,2,3). Without adding this loss, fine-tuning exclusively on S2TT leads to catastrophic forgetting of the pre-training T2TT task (comparing L1 to L2). However, the accuracy of S2TT is seldom affected by this joint training with T2TT. Knowledge distillation is proving to be a necessary ingredient to leverage joint fine-tuning with T2TT. After adding knowledge distillation (L1 to L3), S2TT’s performance improves by 0.6 <span class="smallcaps">BLEU</span> points on average (D1,2,3).

If we compare the three different data setups, adding ASR data is crucial to supporting the ASR task as evaluating it as zero-shot leads to $3\times$ higher error rates. Joint fine-tuning with T2TT and the auxiliary knowledge distillation loss has no negative effect on ASR given that for ASR data, the teacher task is auto-encoding (see Section 4.2.3). Adding mined S2TT data for which the source text is not available for T2TT to teach S2TT, still helps S2TT in the M3 task mix. We note, however, that the accuracy of T2TT drops as we add more speech-text only data (ASR and mined S2TT) without the aligned text-text data.

| Data | **D1: S2TT data** | **D2: D1+ASR data** | **D3: D2+Mined data** |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4 (lr)5-7 (l)8-10 Task | S2TT | $\text{{ASR}}^*$ | T2TT | S2TT | ASR | T2TT | S2TT | ASR | T2TT |
|  | *(n=28)* | *(n=15)* | *(n=28)* | *(n=28)* | *(n=15)* | *(n=28)* | *(n=28)* | *(n=15)* | *(n=28)* |
| Metric | $\uparrow$<span class="smallcaps">BLEU</span> | $\downarrow$<span class="smallcaps">WER</span> | $\uparrow$<span class="smallcaps">BLEU</span> | $\uparrow$ <span class="smallcaps">BLEU</span> | $\downarrow$<span class="smallcaps">WER</span> | $\uparrow$<span class="smallcaps">BLEU</span> | $\uparrow$<span class="smallcaps">BLEU</span> | $\downarrow$<span class="smallcaps">WER</span> | $\uparrow$<span class="smallcaps">BLEU</span> |
| L1: $\mathcal L_\text{{S2TT}}$ | 26.5 | 36.5 | 34.1 | 26.7 | 16.4 | 34.2 | 27.6 | **15.8** | 34.7 |
| L2: L1 + $\mathcal L_\text{{T2TT}}$ | 26.6 | 36.4 | **36.8** | 26.7 | 16.8 | **36.1** | 27.6 | 16.3 | **35.4** |
| L3: L2 + $\mathcal L_\text{KD}$ | **27.1** | **35.9** | 36.7 | **27.2** | **16.2** | **36.1** | **28.3** | **15.8** | 35.3 |

Table 23: Ablations on multitasking objectives in three different data setups. Results are reported on <span class="smallcaps">Fleurs</span> dev.

### 4.5.3 Leveraging Mined Speech-Text Data

#### Experimental setup

We fine-tuned S2TT models on increasing amounts of mined data from <span class="smallcaps">SeamlessAlign</span>. On top of the primary S2TT data, in the first model, we add 200 hours of mined data in each direction, 400 hours in the second and 600 hours in the last. <span class="smallcaps">SeamlessAlign</span> is ranked based on <span class="smallcaps">Sonar</span> scores and we selected the top ranking pairs up to the desired amount of additional data.

#### Results

Table 24 reports the results of models trained with increasing amounts of mined data. The model trained with at most 400 hours in each direction achieves the best average <span class="smallcaps">BLEU</span> score. This signals that some filtering of <span class="smallcaps">SeamlessAlign</span>—e.g., based on <span class="smallcaps">Sonar</span> similarity scores—can improve the quality of the model’s translations without inflating the computational cost of training.

|  | **X–eng, *(n=14)*** | **eng–X, *(n=14)*** |  |  |
|:---|:--:|:--:|:--:|:--:|
| 2-3 (l)4-5 **Data setting** | $\uparrow$<span class="smallcaps">BLEU</span> | $\Delta$ | $\uparrow$<span class="smallcaps">BLEU</span> | $\Delta$ |
| Baseline | 23.9 |  | 29.0 |  |
| \+ 200H mined | 25.9 | +2.0 | 29.4 | +0.4 |
| \+ 400H mined | **26.6** | **+2.7** | **29.8** | **+0.8** |
| \+ 600H mined | 26.0 | +2.1 | 29.5 | +0.5 |

Table 24: Ablations on the use of mined data. Results are reported on <span class="smallcaps">Fleurs</span> dev.

### 4.5.4 T2U pre-training in <span class="smallcaps">UnitY</span>

#### Experimental setup

Similar to the ablation dataset described in Section 4.5.2, we built an S2ST ablation dataset with pseudo-labeled S2ST data (eng–X+ X–eng) to fine-tune multilingual <span class="smallcaps">UnitY</span> models. With the data fixed, we compare two options for using pre-trained components when fine-tuning <span class="smallcaps">UnitY</span>. In the first (M1), we initialized the speech encoder with its adaptor and the first pass decoder with a pre-trained X2T model. In the second (M2), we additionally initialized the T2U of <span class="smallcaps">UnitY</span> with a pre-trained T2U model. In both setups, we only fine-tuned the weights of the T2U model on S2ST data.

#### Results

We evaluated our models on <span class="smallcaps">Fleurs</span> dev for S2ST and report <span class="smallcaps">ASR-BLEU</span> scores in Table 25. We note that T2U pre-training is beneficial for the fine-tuning of <span class="smallcaps">UnitY</span> as it converges faster (comparing <span class="smallcaps">ASR-BLEU</span> scores after 10K updates) and is, therefore, more computationally efficient.

### 4.5.5 Leveraging mined speech-to-speech data

To measure the impact of adding mined S2ST data to $\text{Stage}_3$ of <span class="smallcaps">UnitY</span> fine-tuning, we compared model M2 from Section 4.5.4 to a model trained following the same training procedure, but with more mined data from <span class="smallcaps">SeamlessAlign</span>(see amounts of additional data per direction in Table 22.

#### Results

The results in Table 25 show that adding mined data improves eng–X translation accuracy by 0.5 <span class="smallcaps">ASR-BLEU</span> points, but it decreases that of X–eng by 0.2. However, we do notice slight improvements in the quality of the speech generated and hence add <span class="smallcaps">SeamlessAlign</span> for the final model training.

|  |  |  | **<span class="smallcaps">Fleurs</span> S2ST, **($\uparrow$ASR-BLEU)**** |  |
|:--:|:--:|:--:|:--:|:--:|
| 4-5 | **Model** | **updates** | X–eng | eng–X |
| M1 | T2U from scratch | 10K | 6.9 | 1.8 |
|  |  | 20K | 23.3 | 12.4 |
| M2 | pre-trained T2U | 10K | 18.1 | 8.8 |
|  |  | 20K | 24.2 | 15.2 |
|  |  | 50K$^\dagger$ | **26.5** | 18.6 |
| M3 | pre-trained T2U + Mined data | 80K$^\dagger$ | 26.3 | **19.1** |

Table 25: Ablations on pre-training <span class="smallcaps">UnitY</span>’s T2U and use of S2ST mined data. Results are reported on <span class="smallcaps">Fleurs</span> dev. $^\dagger$ 80K and 50K correspond to 2 epoches in the two different data settings.

## 4.6 Related work

#### Two-pass sequence generation

Two-pass decoding has the advantage of maintaining end-to-end optimization capability while inheriting the benefits of a cascading approach. \[180\] and \[74\] incorporate an additional search process to find a better output. \[42\] re-ranks the intermediate hypotheses using an external module such as a language model. \[187\] injects specific information in the intermediate decoder to bias the output toward the desired domain. \[142\] provides an intermediate output to users before generating the final output for streaming applications. The two-pass approach makes the optimization tractable and results in better speech translation performance \[159, 3\].

#### Codec-based audio modeling

In contrast to acoustic units extracted from SSL-based audio representation models (e.g., XLS-R in this work), recent advances in quantized, audio codec auto-encoders enabled successful research combining large, autoregressive language models and audio data. Open-source EnCodec \[43\] and proprietary SoundStream \[183\] models are widely known examples of quantized audio auto-encoders. One advantage of codec-based units is that they can be converted back to the waveform without needing an externally trained vocoder.

In speech translation research, VaLLE \[173\] introduced the conditional autoregressive modeling of EnCodec-based audio data to perform text-to-speech synthesis. VaLLE-X \[185\] subsequently built upon VaLLE to scale language coverage and enable language translation using a model cascade. VIOLA \[175\] later explored the ability of decoder-only codec-based LM to translate without cascades.

#### Multimodality & multitask for speech & text

Multimodality and multitask on the source side are orthogonal to multitask learning with two-pass decoding, where the goal is to provide the second task with higher-level representations produced from the first task decoder \[3\].

In general, multitask learning aims to improve generalization by leveraging domain-specific information contained in the training signals of related tasks \[22, 165\]. Compared with single tasks, multitasking has the potential to improve performance by sharing complementary information or acting as a regularizer. \[112\], \[108\], and \[122\] introduced task-dependent components to enhance individual task performance. \[179\] explored different multitask training strategies for speech translation, and they find the one-to-many strategy, in which an encoder is shared between the speech translation and ASR tasks, is more effective. \[13\] and \[160\] compared different multitask strategies for S2TT, and confirmed the effectiveness of many-to-one training, in which T2TT and S2TT are trained together and the decoder is shared between two tasks.

Recent works have also trained multitask and multimodal encoders by learning joint representations of multiple modalities. The motivation is that the learned features will be richer and that inter-modal tasks can benefit from such joint training. These techniques were explored in audio \[29, 14, 184, 140\], in vision \[28, 61, 57\], as well as audiovisual \[151, 7\].

# 5 Automatic and Human Evaluation

Up to this point, to evaluate our model, we have used standard automatic evaluation metrics for each particular task as reported in Table 4. In this section, for the tasks of S2TT and S2ST, we extend beyond these standard automatic metrics to include additional automatic and human evaluations to further assess our contributions. Automatic evaluations in this section reflect the robustness of our models in terms of noise and domains. Human assessment focuses on the preservation of speaker intention, as well as the subjective quality of the audio generated. To start, we introduce <span class="smallcaps">Blaser 2.0</span>, a new, modality-agnostic evaluation metric that enables quality estimation for both speech and text.

## 5.1 Modality-Agnostic Automatic Metric: <span class="smallcaps">Blaser 2.0</span>

#### Description

<span class="smallcaps">Blaser 2.0</span> is the new version of BLASER \[25\], which works with both speech and text modalities—hence being modality-agnostic. Like the first version, our approach leverages the similarity between input and output sentence embeddings. The new version uses SONAR embeddings (3.3.1), supports 83 languages in the speech modality and 200 in text, and is extendable to future encoders for new languages or modalities that share the same embedding space. For the purposes of evaluating speech outputs (and unlike ASR-based metrics), BLASER offers the advantage of being text-free.

More specifically, in <span class="smallcaps">Blaser 2.0</span>, we take the source input, the translated output from any S2ST, S2TT, or T2TT model, and the reference speech segment or text, and convert them into SONAR embedding vectors ($h_\text{src}$, $h_\text{mt}$, and $h_\text{ref}$, respectively). For the supervised version of <span class="smallcaps">Blaser 2.0</span>, these embeddings are combined and fed into a small, dense neural network that predicts an XSTS score for each translation output. For the unsupervised version, we use, similar to \[25\], the average of source-translation and reference-translation cosine similarities.

In addition, we trained a reference-free version of the system called <span class="smallcaps">Blaser 2.0</span>-QE (for Quality Estimation). <span class="smallcaps">Blaser 2.0</span>-QE is a supervised model trained only with source and translation embeddings. It can be applied in settings where reference translations are missing or if their quality is questionable.

#### Data

The supervised version of <span class="smallcaps">Blaser 2.0</span> was trained on the XSTS-annotated data (\[106\]), which includes the same S2ST annotations as in the original BLASER (\[25\]). Additional S2ST, S2TT, and T2ST annotations come from a variety of other internal studies, including NLLB human evaluations \[119\], and T2TT annotations are drawn from NLLB (\[119\]). We filtered out all audio longer than 30 seconds because the SONAR encoders were not trained on long audio.

For the original BLASER data, train/test splits were reused. The other datasets were split randomly in 80/20 proportion so that the same source audio or text always goes to the same partition. Details on the data are reported in Table 26.

| **Data part** | **test size** | **train size** | **systems** | **langs** | $\mathbf{\rho_{unsup.}}$ | $\mathbf{\rho_{sup.}}$ | $\mathbf{\rho_{QE}}$ |
|:---|---:|---:|---:|---:|---:|---:|---:|
| BLASER 1.0 S2ST data | 9804 | 10690 | 10 | 9 | 0.51 | 0.56 | 0.53 |
| Other S2ST data | 5453 | 15904 | 8 | 13 | 0.47 | 0.48 | 0.38 |
| S2TT and T2ST data | 5205 | 10246 | 7 | 8 | 0.49 | 0.54 | 0.51 |
| T2TT data | 20311 | 86776 | 2 | 59 | 0.49 | 0.61 | 0.60 |
| **All data** | 40773 | 123616 | 24 | 62 | 0.51 | 0.59 | 0.56 |

Table 26: The data for <span class="smallcaps">Blaser 2.0</span>: test and train size, number of systems and languages, Spearman correlation of unsupervised, supervised, and reference-free <span class="smallcaps">Blaser 2.0</span> scores with XSTS labels on the test subset.

#### Training

For the supervised model, the architecture is the same as for the BLASER 1.0 model: a 3-layer perceptron with $tanh$ activations on top of 6 concatenated vectors of normalized embeddings and their derivatives: $[h_{ref};h_{mt};h_{src}\odot h_{mt};|h_{src}-h_{mt}|; h_{ref}\odot h_{mt};|h_{ref}-h_{mt}|]$. For the QE version, we used the same settings but with reference-free inputs: $[h_{src};h_{mt};h_{src}\odot h_{mt};|h_{src}-h_{mt}|]$.

We used the training code for BLASER 1.0 with a few modifications in the hyperparameters intended to mitigate overfitting: 50% dropout, 0.1 weight decay, batch size of 1024, and full linear decay of the learning rate by the end of the training. To compensate for the increased batch size, we trained for 50 instead of 20 epochs.

|  | **$\uparrow$Pearson Correlation** |  |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 2-7 **Model** | eng-deu | eng-spa | eng-fra | spa-eng | fra-eng | rus-eng | **average** |
| BLASER 1.0 unsup | 0.32 | 0.58 | 0.64 | 0.50 | 0.48 | 0.43 | 0.49 |
| <span class="smallcaps">Blaser 2.0</span> unsup | **0.37** | 0.75 | 0.71 | 0.59 | 0.57 | 0.49 | 0.58 |
| <span class="smallcaps">Blaser 2.0</span> QE | 0.34 | 0.73 | 0.71 | 0.54 | 0.48 | 0.45 | 0.54 |
| BLASER 1.0 sup | 0.33 | 0.75 | 0.71 | 0.58 | **0.57** | **0.53** | 0.58 |
| <span class="smallcaps">Blaser 2.0</span> sup | 0.36 | **0.75** | **0.73** | **0.58** | 0.56 | 0.50 | **0.58** |

Table 27: Pearson correlations of unsupervised and supervised BLASER models with XSTS scores on the BLASER 1.0 test data.

#### Results

Table 27 presents the performance of unsupervised and supervised BLASER on the BLASER 1.0 test data. The unsupervised 2.0 model slightly outperforms its predecessor. The supervised v1.0 and v2.0 models have the same average correlation with human judgments. Because <span class="smallcaps">Blaser 2.0</span> supports more languages, we used this for evaluations.

The last three columns in Table 26 present correlations of the 2.0 model’s predictions with XSTS scores for all data partitions. Based on the results, the supervised model outperforms the unsupervised on each partition. The reference-free model scores between them in most cases, but for the new S2ST data, its performance is below that of the unsupervised model. We hypothesized that on this subset, references sometimes diverge from the sources, either due to errors of speech segmentation or synthesis, or due to non-literal translation that makes sense only in the context. A manual examination of a few samples corroborates this hypothesis, but more analysis of the role of reference in BLASER models is required in the future. Full <span class="smallcaps">Blaser 2.0</span> scores for <span class="smallcaps">SeamlessM4T</span> models are reported in table 18. Additionally, the next section 5.2 reports the corresponding correlations of <span class="smallcaps">Blaser 2.0</span> scores with human scores.

## 5.2 Human Evaluation

Human evaluation is a vital tool in assessing the quality of our systems. We first briefly describe related work in the area, followed by a detailed description of the entire human evaluation process, including protocols, data, and calibration.

#### Related work.

Human evaluation has been widely applied to machine translation in the scientific community. Two of the most popular models of human evaluation are deployed within the context of International Evaluation Campaigns. The WMT conference \[88\] asks participants to evaluate the outputs of translation systems using a pre-defined protocol, typically that of Direct Assessment \[67\]. Beyond this text-based evaluation, the IWSLT Evaluation Campaign covers speech translation. As an example, the speech-to-speech track[^13] evaluates speech output quality in four dimensions. The first one is translation quality, which focuses on capturing meaning, and annotators rank target audio between 1 and 5. The rest of the dimensions cover naturalness, including voice and pronunciation, clarity of speech for comprehension, and sound quality, which takes into account noise and other artifacts. These criteria are used as an alternative to the Mean Opinion Score (MOS).

### 5.2.1 Human Evaluation Protocols

Similar to the related work aforementioned, for S2TT evaluation, we used the XSTS protocol to assess translation quality. For the S2ST task, we evaluate using two protocols: XSTS for translation quality, and MOS to assess naturalness.

#### XSTS.

XSTS \[106\] evaluates translation quality in terms of semantic meaning preservation, and has previously been used to evaluate the NLLB models \[119\]. While XSTS was originally designed to evaluate text, the protocol is effectively modality agnostic, and we required only small adaptations in order to support S2ST and S2TT tasks. For instance, the S2ST and S2TT versions of the protocol required additional instructions for annotators regarding the treatment of non-speech tags (e.g. `<laugh>`), which the annotators were instructed to ignore, and how they should consider pauses and non-speech noises (they are instructed to ignore these as well).

On the execution logistics side, conversations with vendors used for our evaluation work indicated that the evaluation of S2ST translations seemed to require a higher cognitive load for the annotators than T2TT(as a result of not being able to experience the source and target simultaneously), and thus was slower to conduct.

#### XSTS annotation and calibration process.

During annotation, 3 annotators examined each source-target audio pair (or audio-text pair) and evaluated the item for semantic similarity using the XSTS protocol. Prior to annotating, all annotators went through a set of monolingual English ‘practice’ evaluations with score justifications. To expedite evaluation, more than 3 (up to 30 in our case) annotators were used per language pair; each evaluated sentence pair was shown to 3 annotators, assigned essentially randomly, and with calibration set items intermixed in the evaluation. In cases where the 3 annotators had a disagreement of score values of 2 or more, 2 additional annotators evaluated the same item again, bringing the total to 5 evaluator scores for those items. The median score over annotators of the same audio pair was then taken for each evaluation sentence pair; the median is used for robustness. The process was the same for both S2ST and S2TT evaluations. For overall direction scores, we report the mean of this median score (or some aggregate, such as the fraction of sentences with a median XSTS score above a given threshold) across all evaluated items in the dataset generated by a particular system in a language direction. Calibration set items received the exact same treatment, resulting in 1 score per sentence pair per annotator pool, and language-level scores were calibrated using the mean score on the calibration set for the crew of annotators evaluating a given language direction; the calibration set and methodology is described below.

To enable interlanguage comparison of model quality, a mono-lingual "cross-lingual calibration set" \[106\] was generated and included in the evaluation, and scores were calibrated using the ‘moderated calibration’ methodology established previously \[106, 119\]. The calibration process was found to reduce language-level annotator biases and has been shown to improve correlation with automatic metrics as a result. Running a calibration set or ‘gold set’ of items with a known score, even one much-reduced in size (e.g., 50–100 items instead of the 500 here) is useful as a diagnostic tool for ensuring annotation quality, even if one is not intending on doing interlanguage calibration. Annotator crews sufficiently ‘out of calibration’ can be identified, and their results excluded, or additional training can be conducted to improve their performance.

#### MOS.

To evaluate and compare generated speech quality for the S2ST task, we used a standard Mean Opinion Score (MOS) protocol to evaluate naturalness, quality of sound, and clarity of speech of our generated audio. MOS methodology has been in use in the telecommunications industry for decades and it was standardized in Recommendation ITU-T P.800. In particular, the adapted guidelines that we used for the MOS evaluation include the following instructions:

1.  **How clear is the speech?** Recordings with clear speech and no mumbling and unclear phrases should be given a high score. Recordings with a large amount of mumbling and unclear phrases should be given a low score.

2.  **How good is the sound quality?** Recordings with clean audio and no noise and static in the background should be given a high score. Recordings with a large amount of noise and static in the background should be given a low score.

3.  **How natural is the speech?** Recordings that sound human-like, with natural-sounding pauses, stress, and intonation, should be given a high score. Recordings that sound robotic, flat, or otherwise unnatural should be given a low score.

For each of these questions, annotators are instructed to provide a Likert score (1-5). The MOS evaluations were conducted on the same generations as those evaluated with the XSTS protocol, with the exclusion of the cross-lingual calibration set items, and we elected to only evaluate a more limited sample of language directions into English (as MOS characteristics were not expected to be strongly dependent on the input language). Similar to XSTS, 3 annotators scored each generation for most languages evaluated, with some languages (`cat`, `fin`, `hin`, `ind`, `ita`, `kor`, `por`, `ron`, `swh`, `tel`, `tha`, `tur`, `urd`, `vie`) only receiving scores from a single annotator per item (this balanced the need for language coverage with budgetary constraints). The median of annotator scores is collected for each item, and aggregate scores are presented in the paper. Unlike XSTS, additional annotators were not consulted when scores disagreed and calibration was not performed.

### 5.2.2 Evaluation Framework

#### Dataset

Human evaluations were conducted utilizing the ‘test’ partition of the <span class="smallcaps">Fleurs</span> dataset \[35\]. The <span class="smallcaps">Fleurs</span>‘test’ partition provides up to 350 sentences sourced from the FLORES-101 dataset \[66\] for each supported language (<span class="smallcaps">Fleurs</span> supports 102 languages). Each sentence has up to 3 recorded audios spoken by different speakers (depending on which recordings passed quality review), along with the associated FLORES-101 text. The quality review requirement means that each language may not have a recording for all 350 sentences and that for those sentences that do have recordings, not all three speaker recordings may be present.

When conducting an evaluation of a translation system for a particular language direction, we filtered down the <span class="smallcaps">Fleurs</span> data to a subset of sentences that have recordings in both languages in order to have a common, bidirectional evaluation set per-language pair. We do this to ensure S2TT and S2ST evaluations both use an identical set of sentences. Because the coverage of <span class="smallcaps">Fleurs</span> varies per language, the subset of items present in the evaluation set varies per language and thus also per language pair; though there is a majority of items common across languages, and we believe the scores to be largely comparable as they were drawn from the same domain.

When preparing <span class="smallcaps">Fleurs</span> to be used as a human reference set, pairings had to be made between distinct readers in the source language and readers of the equivalent <span class="smallcaps">Fleurs</span> item in the target language. When possible, these pairings were made to match user gender (53% of the time over the entirety of the <span class="smallcaps">Fleurs</span> test partition, varying significantly between languages paired with English), and mixed-gender matches had to be made for the remaining 47% of items. We elected to limit human evaluation to 2 unique readings per <span class="smallcaps">Fleurs</span> sentence at most.

| **Modality** | **Protocol** | **Direction** | **Systems** | **Languages** |
|:---|:---|:---|:---|:---|
| S2TT | XSTS | X–eng | <span class="smallcaps">Whisper-Large-v2</span>, <span class="smallcaps">SeamlessM4T-Large</span>$^*$ |  |
| S2TT | XSTS | eng–X | <span class="smallcaps">SeamlessM4T-Large</span>$^*$ |  |
| S2ST | XSTS | X–eng | <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>, <span class="smallcaps">SeamlessM4T-Large</span> |  |
| S2ST | XSTS | eng–X | <span class="smallcaps">SeamlessM4T-Large</span> |  |
| S2ST | MOS | X–eng | <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>, <span class="smallcaps">SeamlessM4T-Large</span> | 8 (arb, cmn, fra, hin, rus, spa, tel, tur) |
| S2ST | MOS | eng–X | <span class="smallcaps">SeamlessM4T-Large</span> |  |

Table 28: Summary of evaluations: languages, modalities, models, and protocols used in human evaluations. Modalities and protocols in parentheses are not presented in this paper but will be shared in a later update.

<span class="smallcaps">SeamlessM4T-Large</span>$^*$ refers to the <span class="smallcaps">SeamlessM4T-Large</span> model using `fairseq` for generations instead of <span class="smallcaps">Fairseq2</span>, but S2TT performance was on average within 0.5 <span class="smallcaps">BLEU</span> between the two.

Bengali, Catalan, Dutch, Finnish, French, German, Hindi, Indonesian, Italian, Japanese, Korean, Mandarin Chinese, Modern Standard Arabic, Portuguese, Romanian, Russian, Spanish, Swahili, Tagalog, Telugu, Thai, Turkish, Urdu, and Vietnamese.

#### Language directions, modalities, and systems evaluated

We list the languages and modalities evaluated with each protocol in Table 28. Language selections were made by balancing a mix of resource availability for human annotations. The final language sample captures a large human population while also representing a mix of high and mid-resource languages.

For the S2TT and S2ST tasks, we have XSTS evaluations of languages in the X–eng direction for both the <span class="smallcaps">SeamlessM4T-Large</span> and <span class="smallcaps">Whisper-Large-v2</span> models, where generations from the <span class="smallcaps">SeamlessM4T-Large</span> model were made using a slightly earlier version via `fairseq` (instead of <span class="smallcaps">Fairseq2</span>) but S2TT performance has less than 0.5 <span class="smallcaps">BLEU</span> average difference. For eng–X, we have evaluations for the same languages but only for the <span class="smallcaps">SeamlessM4T-Large</span> model (with `fairseq` generations). Additionally, we have evaluations for a human reference system (i.e. the <span class="smallcaps">Fleurs</span> data itself) for all languages in each direction.

We only evaluated direct models for S2TT and plan to extend the benchmarking to 2-stage cascaded systems in future work for eng–X. For S2ST, we do not evaluate eng–X benchmarks due to the complexity involved in running monolingual TTS models for all the target directions. However, in the future, we plan to build such baselines using systems like MMS-TTS \[131\]; we have experimented using these same systems in other sections of this paper, e.g. for the purpose of extending text-based responsible AI datasets to speech (Section 6.3.2).

For the S2ST task, we used the MOS protocol to evaluate for all in the eng–X direction. Since we do not expect MOS scores to be strongly sensitive to input language when evaluating English output speech, we evaluated a smaller language set in the X–eng direction (only 8 languages).

### 5.2.3 Human Evaluation Results

#### XSTS results for the S2TT task

| **Direction** | **System** | **Avg. XSTS (S2TT)** | **% 3+** | **% 4+** |
|---:|---:|:--:|:--:|:--:|
| eng–X | Human reference | 4.69 | 95.98 | 78.66 |
|  | <span class="smallcaps">SeamlessM4T-Large</span> | 4.53 | 87.69 | 73.28 |
|  | Human reference | 4.67 | 95.23 | 76.86 |
| X–eng | <span class="smallcaps">Whisper-Large-v2</span> | 4.05 | 70.11 | 58.00 |
|  | <span class="smallcaps">SeamlessM4T-Large</span> | **4.16** | **72.51** | **59.86** |

Table 29: For S2TT task: overall average XSTS human evaluation results into and out of English, over all evaluated languages. Results were computed for each language direction (see Table 30 for full language-level results). %3+ and %4+ refer to the percent of a language’s evaluated sentences with median scores equal to or greater than 3 and 4 respectively.

|  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Direction** | **Lang** | **XSTS (calibrated)** | **% XSTS 3+** | **% XSTS 4+** | **Items** |  |  |  |  |  |  |
|  |  | Seamls | Wspr | Hum | Seamls | Wspr | Hum | Seamls | Wspr | Hum |  |
| eng–X | arb | 4.53 | – | 4.61 | 90.2 | – | 96.8 | 71.7 | – | 72.9 | 410 |
|  | ben | 4.35 | – | 4.49 | 92.1 | – | 96.8 | 64.2 | – | 73.0 | 629 |
|  | cat | 4.73 | – | 4.82 | 90.1 | – | 95.9 | 82.6 | – | 85.0 | 638 |
|  | cmn | 4.03 | – | 4.69 | 70.1 | – | 98.0 | 41.7 | – | 69.7 | 636 |
|  | deu | 4.61 | – | 4.75 | 88.4 | – | 96.1 | 72.4 | – | 77.5 | 612 |
|  | fin | 4.37 | – | 4.66 | 75.5 | – | 93.0 | 52.1 | – | 61.2 | 632 |
|  | fra | 4.76 | – | 4.83 | 92.0 | – | 98.5 | 83.3 | – | 83.3 | 538 |
|  | hin | 4.55 | – | 4.51 | 98.2 | – | 97.4 | 77.6 | – | 74.5 | 388 |
|  | ind | 4.81 | – | 4.84 | 97.6 | – | 98.5 | 83.8 | – | 85.8 | 544 |
|  | ita | 4.59 | – | 4.56 | 97.1 | – | 97.4 | 93.8 | – | 90.2 | 612 |
|  | jpn | 4.09 | – | 4.74 | 66.7 | – | 92.6 | 53.9 | – | 79.8 | 514 |
|  | kor | 4.58 | – | 4.76 | 85.7 | – | 94.7 | 66.3 | – | 76.7 | 356 |
|  | nld | 4.72 | – | 4.67 | 88.4 | – | 94.0 | 78.2 | – | 62.7 | 335 |
|  | por | 4.79 | – | 4.8 | 95.7 | – | 97.6 | 92.2 | – | 90.8 | 632 |
|  | ron | 4.71 | – | 4.88 | 89.3 | – | 98.4 | 77.9 | – | 86.8 | 619 |
|  | rus | 4.56 | – | 4.76 | 82.9 | – | 94.3 | 73.2 | – | 78.7 | 597 |
|  | spa | 4.69 | – | 4.59 | 89.1 | – | 96.5 | 82.0 | – | 62.9 | 623 |
|  | swh | 4.52 | – | 4.81 | 82.0 | – | 93.1 | 76.6 | – | 90.8 | 466 |
|  | tel | 4.5 | – | 4.49 | 96.6 | – | 97.3 | 89.8 | – | 88.0 | 442 |
|  | tha | 4.18 | – | 4.65 | 78.2 | – | 94.7 | 46.5 | – | 70.0 | 643 |
|  | tur | 4.61 | – | 4.84 | 88.7 | – | 97.9 | 74.7 | – | 87.5 | 566 |
|  | urd | 4.39 | – | 4.52 | 91.2 | – | 95.1 | 68.9 | – | 76.0 | 283 |
|  | vie | 4.63 | – | 4.65 | 93.0 | – | 95.6 | 85.1 | – | 84.6 | 611 |
| X–eng | arb | 4.29 | 3.82 | 4.59 | 81.7 | 62.7 | 95.1 | 62.7 | 43.4 | 72.7 | 410 |
|  | ben | 4.03 | 2.84 | 4.51 | 78.1 | 37.0 | 97.6 | 51.8 | 16.2 | 74.7 | 629 |
|  | cat | 4.72 | 4.59 | 4.79 | 89.3 | 84.2 | 95.3 | 81.8 | 76.8 | 82.0 | 638 |
|  | cmn | 3.75 | 4.04 | 4.55 | 58.5 | 67.8 | 94.0 | 37.1 | 48.1 | 59.7 | 636 |
|  | deu | 4.64 | 4.69 | 4.81 | 88.4 | 90.2 | 97.5 | 76.6 | 79.7 | 82.7 | 612 |
|  | fin | 4.07 | 3.71 | 4.66 | 61.2 | 46.7 | 92.4 | 44.8 | 30.4 | 61.6 | 632 |
|  | fra | 4.73 | 4.74 | 4.82 | 90.0 | 90.5 | 97.8 | 81.4 | 82.0 | 81.6 | 538 |
|  | hin | 4.31 | 4.25 | 4.55 | 87.4 | 85.8 | 96.6 | 71.9 | 70.4 | 80.7 | 388 |
|  | ind | 4.57 | 4.53 | 4.81 | 88.2 | 87.5 | 98.0 | 74.3 | 72.2 | 84.0 | 544 |
|  | ita | 4.55 | 4.61 | 4.61 | 94.8 | 97.1 | 98.5 | 92.6 | 95.9 | 94.0 | 612 |
|  | jpn | 3.18 | 3.77 | 4.68 | 33.3 | 53.1 | 88.9 | 26.3 | 45.1 | 76.8 | 514 |
|  | kor | 4.26 | 4.65 | 4.74 | 72.8 | 90.4 | 96.3 | 50.0 | 70.8 | 72.2 | 356 |
|  | nld | 4.57 | 4.53 | 4.63 | 80.9 | 80.0 | 89.9 | 73.1 | 69.9 | 63.3 | 335 |
|  | por | 4.71 | 4.84 | 4.82 | 92.1 | 97.2 | 98.4 | 89.1 | 96.2 | 92.1 | 632 |
|  | ron | 4.46 | 4.46 | 4.84 | 77.2 | 76.6 | 98.1 | 66.4 | 66.7 | 81.7 | 619 |
|  | rus | 4.46 | 4.69 | 4.7 | 78.6 | 87.6 | 93.1 | 69.7 | 81.1 | 72.7 | 597 |
|  | spa | 4.59 | 4.82 | 4.53 | 86.8 | 94.7 | 95.5 | 77.2 | 88.8 | 58.4 | 623 |
|  | swh | 4.03 | 1.65 | 4.86 | 60.9 | 2.6 | 95.7 | 56.7 | 2.6 | 92.3 | 466 |
|  | tel | 3.84 | 3.14 | 4.49 | 74.4 | 52.9 | 97.3 | 60.4 | 38.7 | 88.2 | 442 |
|  | tha | 3.49 | 3.39 | 4.5 | 47.3 | 43.2 | 92.1 | 27.4 | 23.3 | 57.7 | 643 |
|  | tur | 4.16 | 4.48 | 4.8 | 70.5 | 84.1 | 97.7 | 53.9 | 68.7 | 82.9 | 566 |
|  | urd | 3.83 | 3.5 | 4.5 | 67.5 | 58.7 | 95.1 | 49.1 | 40.3 | 75.3 | 283 |
|  | vie | 3.45 | 3.63 | 4.53 | 46.3 | 56.1 | 91.2 | 38.3 | 44.8 | 77.7 | 611 |

Table 30: Full calibrated XSTS S2TT results; bootstrapped 95% CI widths are $\sim\pm 0.1$ on average. %3+ and %4+ refer to the percent of a language’s evaluated sentences with (uncalibrated) median scores equal to or greater than 3 and 4 respectively.

<span class="smallcaps">SeamlessM4T-Large</span> using `fairseq` generations

<span class="smallcaps">Whisper-Large-v2</span>

Human reference

![](images/481b13d27ed42179c227961e651aa038282484036fac41c27dc3e6a10bb8e1d9.webp)

Figure 10: Language Direction level mean XSTS scores per direction for <span>S2TT</span> modality, after calibration. Bootstrapped 95% CI is typically within <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo><mi>±</mi><mn>0.1</mn></mrow><annotation encoding="application/x-tex">\sim\pm0.1</annotation></semantics></math>.

We present results for the S2TT task using the XSTS protocol (see Table 28). Figure 10 shows calibrated XSTS scores on the language level for all models and languages evaluated (for both X–eng and eng–X), which are also enumerated in Table 30 and summarized in Table 29. For X–eng language directions, <span class="smallcaps">SeamlessM4T-Large</span> quality was above an XSTS score of 3[^14] for all evaluated language directions. For eng–X language directions, <span class="smallcaps">SeamlessM4T-Large</span> was above an XSTS score of 4[^15] for all evaluated language directions.

Notably, in the X–eng direction, we see that <span class="smallcaps">SeamlessM4T-Large</span> improves translation quality considerably over the <span class="smallcaps">Whisper-Large-v2</span> baseline for Swahili (an XSTS improvement of 2.38), Bengali (an XSTS improvement of 1.19), Telugu (an XSTS improvement of 0.69, and Modern Standard Arabic (an XSTS improvement of 0.47). <span class="smallcaps">SeamlessM4T-Large</span> has significant improvements in language quality over <span class="smallcaps">Whisper-Large-v2</span> for 10 out of the languages evaluated X–eng with regressions in 10, but only 2 languages, Japanese and Tagalog, have regressions of more than 0.5 XSTS.

When averaging over language directions, <span class="smallcaps">SeamlessM4T-Large</span> demonstrates superior performance on both average XSTS score and percentage of sentences above XSTS thresholds of 3 and 4 compared to the <span class="smallcaps">Whisper-Large-v2</span>’s baseline on X–eng(see Table 29).

We also note generally higher performance in the eng–X direction compared to the X–eng direction. From the automatic results in section 4.4.2, we observed that the higher performance in one direction or the other varies depending on the task (S2TT, S2ST, or T2TT). For S2TT, in terms of <span class="smallcaps">spBLEU</span> and <span class="smallcaps">Blaser 2.0</span>(see Table 18), even when averaging over a larger set of languages, superior performance in eng–X compared to X–eng holds. We offer a few possible explanations for this phenomenon. For example, speech encoding may be a more complicated task than speech or text decoding. If this is the case, better performance in English speech encoding could contribute to higher performance in the eng–X direction. Data-wise, a plausible explanation could be a difference in audio quality of <span class="smallcaps">Fleurs</span> recordings for different languages (e.g., English source sentence audio quality may have been higher, inflating the eng–X scores), though evidence for this is only anecdotal.

#### XSTS results for S2ST task

![](images/d7c6fa0aa35a6848a5d7b8db5cad6b1aae4c8cb0ab945e1e6bf3fe82ea9f2f16.webp)

Figure 11: Language Direction level mean XSTS scores per direction for <span>S2ST</span> modality, after calibration. Bootstrapped 95% CI is typically within <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo><mi>±</mi><mn>0.1</mn></mrow><annotation encoding="application/x-tex">\sim\pm0.1</annotation></semantics></math>.

| **Direction** | **System** | **Avg. XSTS (S2ST)** | **% 3+** | **% 4+** |
|---:|---:|:--:|:--:|:--:|
| eng–X | Human reference | 4.67 | 95.38 | 79.45 |
|  | <span class="smallcaps">SeamlessM4T-Large</span> | 3.73 | 58.10 | 36.90 |
|  | Human reference | 4.66 | 95.20 | 78.89 |
| X–eng | <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span> | **4.04** | **71.52** | **56.18** |
|  | <span class="smallcaps">SeamlessM4T-Large</span> | 3.87 | 60.61 | 46.05 |

Table 31: For S2ST task: overall average XSTS human evaluation results into and out of English, over all evaluated languages. Results were computed for each language direction (see Table 32 for full language-level results). %3+ and %4+ refer to the percent of a language’s evaluated sentences with median scores equal to or greater than 3 and 4 respectively. Avg number of items is identical to those presented in Table 29.

|  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Direction** | **Lang** | **XSTS (calibrated)** | **% XSTS 3+** | **% XSTS 4+** | **Items** |  |  |  |  |  |  |
|  |  | Seamls | Wspr | Hum | Seamls | Wspr | Hum | Seamls | Wspr | Hum |  |
| eng–X | arb | 3.55 | – | 4.59 | 51.5 | – | 95.4 | 24.9 | – | 74.6 | 410 |
|  | ben | 4.09 | – | 4.56 | 80.4 | – | 96.8 | 41.0 | – | 67.9 | 629 |
|  | cat | 4.3 | – | 4.85 | 77.7 | – | 98.3 | 64.3 | – | 90.9 | 638 |
|  | cmn | 3.06 | – | 4.74 | 31.4 | – | 98.3 | 7.7 | – | 72.2 | 636 |
|  | deu | 4.02 | – | 4.79 | 63.4 | – | 97.9 | 29.4 | – | 72.4 | 612 |
|  | fin | 3.32 | – | 4.84 | 32.3 | – | 95.4 | 16.0 | – | 85.9 | 632 |
|  | fra | 4.1 | – | 4.88 | 64.5 | – | 98.5 | 44.2 | – | 87.2 | 538 |
|  | hin | 4.13 | – | 4.3 | 94.6 | – | 98.7 | 83.0 | – | 95.1 | 388 |
|  | ind | 3.6 | – | 4.8 | 58.1 | – | 98.2 | 35.5 | – | 93.0 | 544 |
|  | ita | 4.04 | – | 4.42 | 86.8 | – | 100.0 | 75.8 | – | 96.1 | 612 |
|  | jpn | 2.91 | – | 4.79 | 18.5 | – | 91.6 | 11.1 | – | 80.5 | 514 |
|  | kor | 3.52 | – | 4.27 | 40.2 | – | 77.0 | 13.8 | – | 39.9 | 356 |
|  | nld | 3.86 | – | 4.65 | 52.2 | – | 90.4 | 32.8 | – | 58.8 | 335 |
|  | por | 3.99 | – | 4.47 | 81.6 | – | 99.1 | 70.7 | – | 94.6 | 632 |
|  | ron | 3.97 | – | 4.87 | 63.3 | – | 97.1 | 42.2 | – | 89.2 | 619 |
|  | rus | 3.62 | – | 4.78 | 40.4 | – | 93.6 | 29.5 | – | 75.0 | 597 |
|  | spa | 4.11 | – | 4.66 | 64.2 | – | 96.5 | 47.2 | – | 63.7 | 623 |
|  | swh | 3.72 | – | 4.8 | 45.1 | – | 91.6 | 34.8 | – | 84.5 | 466 |
|  | tel | 3.42 | – | 4.35 | 60.0 | – | 91.9 | 24.0 | – | 61.8 | 442 |
|  | tha | 3.3 | – | 4.72 | 46.7 | – | 95.6 | 21.5 | – | 86.2 | 643 |
|  | tur | 4.02 | – | 4.89 | 65.4 | – | 98.8 | 32.9 | – | 87.8 | 566 |
|  | urd | 3.91 | – | 4.56 | 71.7 | – | 94.3 | 40.3 | – | 71.0 | 283 |
|  | vie | 3.64 | – | 4.68 | 64.5 | – | 98.4 | 43.2 | – | 91.0 | 611 |
| X–eng | arb | 3.91 | 3.94 | 4.61 | 62.2 | 68.0 | 96.1 | 48.5 | 50.7 | 75.6 | 410 |
|  | ben | 3.92 | 3.05 | 4.57 | 68.0 | 43.7 | 96.5 | 38.2 | 15.1 | 69.6 | 629 |
|  | cat | 4.34 | 4.63 | 4.86 | 77.7 | 88.7 | 98.4 | 68.8 | 82.4 | 91.4 | 638 |
|  | cmn | 3.62 | 3.98 | 4.7 | 51.1 | 67.6 | 97.0 | 26.7 | 36.6 | 68.6 | 636 |
|  | deu | 4.29 | 4.56 | 4.77 | 69.9 | 85.0 | 95.6 | 49.3 | 60.0 | 72.5 | 612 |
|  | fin | 3.69 | 3.62 | 4.82 | 44.3 | 44.9 | 94.6 | 33.1 | 29.1 | 84.7 | 632 |
|  | fra | 4.43 | 4.75 | 4.87 | 75.1 | 92.2 | 98.3 | 64.5 | 80.9 | 85.7 | 538 |
|  | hin | 4.19 | 4.18 | 4.32 | 95.6 | 95.6 | 99.0 | 88.4 | 89.7 | 95.4 | 388 |
|  | ind | 4.02 | 4.38 | 4.78 | 67.3 | 84.2 | 97.6 | 57.2 | 76.1 | 92.5 | 544 |
|  | ita | 4.02 | 4.4 | 4.41 | 82.0 | 98.4 | 99.3 | 76.3 | 96.4 | 96.1 | 612 |
|  | jpn | 3.17 | 3.84 | 4.81 | 26.7 | 51.0 | 92.8 | 20.2 | 39.9 | 81.3 | 514 |
|  | kor | 3.53 | 4.07 | 4.32 | 40.4 | 66.0 | 82.0 | 18.5 | 37.1 | 40.7 | 356 |
|  | nld | 4.16 | 4.38 | 4.63 | 58.5 | 71.9 | 89.6 | 49.9 | 54.6 | 55.8 | 335 |
|  | por | 3.94 | 4.48 | 4.49 | 74.7 | 98.7 | 99.4 | 70.1 | 96.2 | 95.9 | 632 |
|  | ron | 4.15 | 4.44 | 4.84 | 67.9 | 81.1 | 96.4 | 52.0 | 65.9 | 86.9 | 619 |
|  | rus | 4.06 | 4.66 | 4.78 | 55.4 | 82.6 | 92.5 | 46.1 | 74.2 | 76.2 | 597 |
|  | spa | 4.15 | 4.79 | 4.62 | 65.2 | 93.4 | 95.7 | 52.5 | 83.6 | 61.2 | 623 |
|  | swh | 3.7 | 1.63 | 4.76 | 41.2 | 1.3 | 89.7 | 32.6 | 0.9 | 80.0 | 466 |
|  | tel | 3.87 | 3.37 | 4.39 | 72.6 | 58.1 | 94.8 | 44.3 | 30.1 | 62.9 | 442 |
|  | tha | 3.42 | 3.51 | 4.72 | 48.8 | 56.0 | 95.6 | 31.9 | 33.4 | 86.6 | 643 |
|  | tur | 3.91 | 4.47 | 4.86 | 57.8 | 81.3 | 97.3 | 37.1 | 62.4 | 85.5 | 566 |
|  | urd | 3.84 | 3.92 | 4.56 | 66.8 | 72.4 | 92.6 | 40.6 | 48.4 | 72.1 | 283 |
|  | vie | 3.4 | 3.91 | 4.69 | 53.7 | 73.0 | 98.4 | 37.6 | 57.8 | 92.5 | 611 |

Table 32: Full calibrated XSTS S2ST results; bootstrapped 95% CI widths are $\sim\pm 0.1$ on average. %3+ and %4+ refer to the percent of a language’s evaluated sentences with median (uncalibrated) XSTS scores equal to or greater than 3 and 4 respectively.

<span class="smallcaps">SeamlessM4T-Large</span>

<span class="smallcaps">Whisper-Large-v2</span>

Human reference

Figure 11 shows aggregate, language-level XSTS scores for the S2ST task, which are also presented in Table 32 and summarized in Table 31. In the X–eng direction, where a <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>baseline has been evaluated, we see that XSTS scores for <span class="smallcaps">SeamlessM4T-Large</span> tend to lag behind the baseline, with the notable exceptions of Bengali, Telugu, and Swahili (where <span class="smallcaps">SeamlessM4T-Large</span> scores significantly higher than the <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>baseline). In aggregate, <span class="smallcaps">SeamlessM4T-Large</span> still performs reasonably well, with the majority of language directions scoring at or above an XSTS score of 3.

XSTS S2ST performance of <span class="smallcaps">SeamlessM4T-Large</span> is in sharp contrast to two results: one is S2TT performance, where <span class="smallcaps">SeamlessM4T-Large</span> is roughly on par with <span class="smallcaps">Whisper-Large-v2</span> and far surpasses performance in a few tested languages (most notably Swahili) in both XSTS and automated metrics (<span class="smallcaps">Blaser 2.0</span> and <span class="smallcaps">BLEU</span>), the other is S2ST performance in terms automated metrics (<span class="smallcaps">Blaser 2.0</span> and <span class="smallcaps">ASR-BLEU</span>), where <span class="smallcaps">SeamlessM4T-Large</span> consistently outperforms <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>baseline in the X–eng direction.

When moving from S2TT to the S2ST task, language-level XSTS scores decreased by an average of 0.29 points for the <span class="smallcaps">SeamlessM4T-Large</span> model but remained virtually unchanged (a decrease of only 0.01 points) for the <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>baseline.

Additionally, XSTS annotators report “audio issues” for <span class="smallcaps">SeamlessM4T-Large</span> generations much more frequently, by almost an order of magnitude, than <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>generations (on X–eng direction, 206 <span class="smallcaps">SeamlessM4T-Large</span>S2ST generations were reported as having “audio issues” by at least one annotator, compared to only 22 <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>S2ST generations and 13 human reference items; in `fra` (X–eng) for example, more than 10% of <span class="smallcaps">SeamlessM4T-Large</span> items were marked as having audio issues by at least one annotator). Excluding items marked as having audio issues by at least one annotator does not increase <span class="smallcaps">SeamlessM4T-Large</span> XSTS scores appreciably (only 3 languages X–eng have XSTS score increases of slightly more than 0.1 when audio issue items are removed, and the rest have XSTS increases of less than 0.04), but high incidence of reported “audio issues” may be a symptom of a problem that does correspond to the observed performance decrease of <span class="smallcaps">SeamlessM4T-Large</span> on the S2ST task in XSTS.

#### Truncation and omission in S2ST output

![](images/55388e3a095854e2a48a6cf65855b2eb71f434cfa5134d47c1cfb9980990ca28.webp)

Figure 12: XSTS score differences between <span>S2ST</span> and <span>S2TT</span> generations at the item level. A higher proportion of <span class="smallcaps">SeamlessM4T-Large</span><span>S2ST</span> generations received XSTS scores that are 2 or more points behind the <span>S2TT</span> generation compared to <span class="smallcaps">Whisper-Large-v2</span>(+<span class="smallcaps">YourTTS</span>).

Figure 12 shows a histogram of performance deltas between S2ST and S2TT generations for both <span class="smallcaps">SeamlessM4T-Large</span> and <span class="smallcaps">Whisper-Large-v2</span>(+<span class="smallcaps">YourTTS</span>). We see that <span class="smallcaps">SeamlessM4T-Large</span> has a higher proportion of items with S2ST generations 2 or more XSTS points behind the S2TT generation.

These observations motivated a small-scale inspection of 50 randomly sampled items (25 generations from <span class="smallcaps">SeamlessM4T-Large</span> and 25 generations from <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>) where the median XSTS score was 5 for the S2TT generation but less than 4 for the S2ST generation. We discovered that half of the sampled items in the <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>generations had poor S2TT translation quality but still received high marks. In the <span class="smallcaps">SeamlessM4T-Large</span> sample, we similarly found that about half of the sampled items had a poor S2TT translation quality but still received a high score for the S2TT translation. Note that such a high proportion of XSTS scores not reflecting underlying performance in this inspection is not particularly surprising; we are conditioning on a score mismatch between modalities, and one common reason for a score mismatch is an errant score. However, in addition to this, half of the samples had the end of the S2TT translation truncated in the generated S2ST audio (which did not occur in the sample of <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>generations). Truncations may have had a small impact on automated measures like <span class="smallcaps">ASR-BLEU</span> but a large impact on the underlying meaning, and this may be reflected in the XSTS scores. The impact of a truncation or omission likely varies depending on which words are truncated or omitted; the distribution of performance deltas shown in Figure 12 seem consistent with a mix of both minor and major impacts to underlying meaning.

If truncations are the predominant reason behind the drop in XSTS scores for <span class="smallcaps">SeamlessM4T-Large</span> in the S2ST task, one possible aggravating factor may be recency bias: due to truncations being the most recent effect an annotator observes, their perceived importance on translation quality may be higher. This may be especially true in the S2ST task, where simultaneous comparison of source and target is difficult due to both being in the speech modality; if cognitive load is too high this may reduce an annotator’s ability to holistically reflect on the quality of the entire translation and may further exacerbate the effect of recency bias.

#### S2TT and S2ST performance as a function of source audio duration

![](images/80798491fb4652ab4e621750c88cbf7af7804d9695e8a4396a199bc0a407bc60.webp)

Figure 13: <span>S2TT</span> and <span>S2ST</span> item-level XSTS scores as a function of the duration of the source speech audio file. Error-bars are standard errors around the mean in each source duration bucket.

Figure 13 shows a breakdown of XSTS score by duration of source audio for both S2TT and S2ST tasks for <span class="smallcaps">SeamlessM4T-Large</span> and <span class="smallcaps">Whisper-Large-v2</span>(+<span class="smallcaps">YourTTS</span>). We see that for the S2TT task, <span class="smallcaps">SeamlessM4T-Large</span> provides superior performance over <span class="smallcaps">Whisper-Large-v2</span> on average item-level XSTS for most source audio durations, though performance for both models tends to decline for as a function of source audio duration for audios longer than $\sim$10 seconds. On the S2ST task, <span class="smallcaps">SeamlessM4T-Large</span> provides superior performance over <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>for shorter audio durations ($\lesssim$ 8 s) but <span class="smallcaps">SeamlessM4T-Large</span> performance falls off rapidly for longer source audio durations compared to <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>performance which remains relatively stable for a broader range of source audio durations. This is consistent with the hypothesis that truncations and omissions are primarily responsible for the XSTS performance gap between <span class="smallcaps">SeamlessM4T-Large</span> and <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>despite clear superiority of <span class="smallcaps">SeamlessM4T-Large</span> on automated metrics, as longer source audios may more likely to suffer from truncations and omissions in the target audio.

#### MOS Results

![](images/698037553c42aa716beb37d2aeff84b4af46b8b76715ec6eec40cf236bc3505f.webp)

Figure 14: Language Direction level mean MOS (naturalness) scores per direction for <span>S2ST</span> modality, after calibration. Bootstrapped 95% CI widths are <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo><mi>±</mi><mn>0.1</mn></mrow><annotation encoding="application/x-tex">\sim\pm 0.1</annotation></semantics></math> on average.

Figure 14 presents language-level results for both eng–X and X–eng translation directions on the “naturalness” aspect of the MOS protocol.

In the X–eng direction, <span class="smallcaps">SeamlessM4T-Large</span> shows superior performance in the naturalness MOS aspect compared to <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>. The consistency of MOS score across input languages in the X–eng direction is likely due to two major factors. One, the input speech is unlikely to affect output speech quality with respect to any of the aspects measured by MOS. Two, since MOS requires only a review of the target audio, the items from each input language were evaluated by the same set of 31 annotators. With each annotator scoring a similar fraction of items for each input language, the annotator bias effects are similar across source languages.

In the eng–X direction, `spa` and `swh` generations received MOS naturalness scores above 4, and 11 directions received naturalness scores above 3. Additionally, we also measured “Clarity of Speech” and “Sound Quality” MOS aspects. We find that for languages where both <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>and <span class="smallcaps">SeamlessM4T-Large</span> were measured (all X–eng), <span class="smallcaps">SeamlessM4T-Large</span> averaged 0.67 points higher in sound quality and 0.79 points higher in clarity of speech over <span class="smallcaps">Whisper-Large-v2</span>+<span class="smallcaps">YourTTS</span>(<span class="smallcaps">SeamlessM4T-Large</span> surpassed the human reference in the “clarity of speech” and “sound quality” aspects for all 8 X–eng languages measured). In the eng–X direction, for the “clarity of speech” aspect, 20 languages scored above a 3 for <span class="smallcaps">SeamlessM4T-Large</span>, with 4 languages scoring above a 4; for the “sound quality” aspect, all languages scored above a 3, with 13 languages scoring above a 4.

#### Correlations between <span class="smallcaps">ASR-BLEU</span>, <span class="smallcaps">BLEU</span> and XSTS

| **Modality** | **Direction** | **Metric** | **Pearson** | **Spearman** |
|:---|:---|:---|:--:|:--:|
| S2TT | eng–X | <span class="smallcaps">Blaser 2.0</span> | **0.750** | **0.505** |
|  |  | <span class="smallcaps">BLEU</span> | 0.053 | 0.355 |
|  | X–eng | <span class="smallcaps">Blaser 2.0</span> | **0.923** | **0.871** |
|  |  | <span class="smallcaps">BLEU</span> | 0.822 | 0.776 |
|  | All | <span class="smallcaps">Blaser 2.0</span> | **0.913** | **0.827** |
|  |  | <span class="smallcaps">BLEU</span> | 0.626 | 0.625 |
| S2ST | eng–X | <span class="smallcaps">Blaser 2.0</span> | **0.727** | **0.675** |
|  |  | <span class="smallcaps">ASR-BLEU</span> | 0.154 | 0.292 |
|  | X–eng | <span class="smallcaps">Blaser 2.0</span> | **0.854** | **0.756** |
|  |  | <span class="smallcaps">ASR-BLEU</span> | 0.692 | 0.651 |
|  | All | <span class="smallcaps">Blaser 2.0</span> | **0.810** | **0.736** |
|  |  | <span class="smallcaps">ASR-BLEU</span> | 0.514 | 0.561 |

Table 33: Comparison of language-level correlations between automated metrics and XSTS. <span class="smallcaps">Blaser 2.0</span> provides superior correlations with human metrics in all directions, and modalities, with a particular improvement in correlations for eng–X directions. These results hold for both Pearson and Spearman correlation coefficients.

In Table 33 and visualized in Figure 15, we compare the strength of correlations between automated metrics (<span class="smallcaps">ASR-BLEU</span> for S2ST and <span class="smallcaps">BLEU</span> for S2TT) and XSTS at the language level. <span class="smallcaps">ASR-BLEU</span> and <span class="smallcaps">BLEU</span> are computed using corpus scores, and language level <span class="smallcaps">Blaser 2.0</span> scores are computed by averaging sentence-level (supervised) <span class="smallcaps">Blaser 2.0</span> scores over the evaluation set. All automated metrics are calculated using only the items sent for human evaluation with XSTS in order to make consistent comparisons, however <span class="smallcaps">ASR-BLEU</span> and <span class="smallcaps">Blaser 2.0</span> scores on the language level differed only slightly from those used to generate Tables 15 and 14.

We find that, both with Spearman and Pearson correlation coefficients, <span class="smallcaps">Blaser 2.0</span> has a superior correlation with XSTS over <span class="smallcaps">ASR-BLEU</span>(for S2ST task) and <span class="smallcaps">BLEU</span>(for S2TT task), and <span class="smallcaps">Blaser 2.0</span> correlates much better with XSTS in the eng–X direction in particular.

![](images/e9d55805671d4655a7a270f9a800bdfcd50a17a0c21ec7d199192c75fc4da4ae.webp)

Figure 15: Correlations between XSTS and <span class="smallcaps">ASR-BLEU</span> and <span class="smallcaps">Blaser 2.0</span> for <span>S2ST</span> task and between XSTS and <span class="smallcaps">BLEU</span> and <span class="smallcaps">Blaser 2.0</span> for <span>S2TT</span> task. <span class="smallcaps">Blaser 2.0</span> offers superior correlation with XSTS, most notably for <span>eng–X</span> directions where <span class="smallcaps">ASR-BLEU</span> and <span class="smallcaps">BLEU</span> correlations are much weaker than for <span>X–eng</span> directions.

### 5.2.4 Limitations

**Test set limitations** The <span class="smallcaps">Fleurs</span>\[35\] test set is limited in that the different language pairs contain slightly different sets of sentences. Due to the limitations in both the dataset (which contains a maximum of 3 speakers) and timing and cost considerations on the human evaluation front (we evaluated a maximum of two speakers per sentence), we have a lack of diversity in our speaker set per language, which may introduce bias relative to a test set with a larger number of speakers.

**Limited sample size of human annotators per language** We only have a maximum of 5 (but typically 3) annotator evaluations per sentence for each language in our XSTS evaluations. Relatively small samples of annotators mean annotator bias is important to consider. We try to mitigate this by (1) using the median score per sentence for each language to be robust to outliers, (2) using bootstrap re-sampling of annotator scores to estimate language score uncertainty due to finite annotators, and (3) approximate and correct annotator bias with a cross-lingual calibration set. For MOS, several language directions only have a single annotator per item, with no calibration set—this exacerbates issues related to annotator bias.

**Challenges of implementing reliable human measures of performance** Obtaining human measures of translation performance offers several advantages over automated metrics (e.g. while <span class="smallcaps">BLEU</span>-like metrics are trivial to “game”, humans are not as easily fooled, and humans are better judges of target translations of high quality but for which word content differs from available reference translations), but human measures of translation quality suffer from their own limitations that are not shared by automated metrics. XSTS was designed to mitigate some of these limitations (annotator bias and variance) but, e.g., recency bias and other human biases may still persist. We continue to develop additional recommendations and clarifications, improve annotator trainings and reduce cognitive load, but obtaining reliable human measures of translation quality continues to be an active area of research and development.

## 5.3 Automatic Robustness Evaluation

We evaluated model robustness against non-linguistic perturbations in the real-world speech inputs, including background noises and speaker variations. As reported in several other sections, we compare our model to <span class="smallcaps">Whisper-Large-v2</span>.

### 5.3.1 Robustness Against Background Noises

![](images/b0e481a90ba9093c9243c64b35c17059e19cb01e65f35fc218a2ebaf0a49d362.webp)

Figure 16: **Evaluation results of model robustness against background noises.** We report average test <span class="smallcaps">BLEU</span> and test <span class="smallcaps">WER</span> over 4 languages (3 language families) for <span>X–eng</span> <span>S2TT</span> and ASR on <span class="smallcaps">Fleurs</span> with low-to-high input noise level (high-to-low SNR). Simulated noises are sampled from MUSAN [155] on the “noise” and “music” categories.

#### Related work

The analysis of speech model robustness across different background noise levels has been conducted in prior work \[176, 189, 134\] on simulated noisy audios. However, existing simulation-based evaluations are either limited by the noise types (e.g., simple white noise), task coverage (e.g., ASR only), language coverage (e.g., English only), or the replicability of benchmark data. This calls for an open, versatile benchmark to overcome these limitations.

#### Experimental framework

We build a replicable noise-robustness evaluation benchmark based on <span class="smallcaps">Fleurs</span>("noisy <span class="smallcaps">Fleurs</span>”), which covers 102 languages, 2 speech tasks (S2TT and ASR), and various noise types (natural noises and music). To create simulated noisy audios, we sampled audio clips from MUSAN \[155\] on the “noise” and “music” categories, and mixed them with the original <span class="smallcaps">Fleurs</span> speech audios under different signal-to-noise ratio (SNR): 10, 5, 0, -5, -10, -15 and -20. We compare models by <span class="smallcaps">BLEU</span>-SNR curves (for S2TT) or <span class="smallcaps">WER</span>-SNR curves (for ASR), which illustrate the degree of model performance degradation when the noise level of speech inputs increases (i.e., when SNR decreases). Both <span class="smallcaps">SeamlessM4T-Large</span> and <span class="smallcaps">Whisper-Large-v2</span> achieve high performance mostly in high-resource languages, where stress tests in the noisy speech setup are more necessary and informative. For low-resource languages, the clean speech setup is already challenging, let alone the noisy one. We hence focus on 4 high-resource languages (French, Spanish, Modern Standard Arabic, and Russian) from 3 different language families for our noise-robustness analysis on <span class="smallcaps">SeamlessM4T-Large</span> and <span class="smallcaps">Whisper-Large-v2</span>.

#### Results

Figure 16 shows the average test <span class="smallcaps">BLEU</span> and test <span class="smallcaps">WER</span> over the 4 languages for X–eng S2TT and ASR on <span class="smallcaps">Fleurs</span> with low-to-high input noise level (high-to-low SNR). We see that both <span class="smallcaps">BLEU</span>-SNR curves for <span class="smallcaps">SeamlessM4T-Large</span> are consistently above those for <span class="smallcaps">Whisper-Large-v2</span>. Similarly, <span class="smallcaps">SeamlessM4T-Large</span>’s <span class="smallcaps">WER</span>-SNR curves are consistently below <span class="smallcaps">Whisper-Large-v2</span>’s ones. These suggest the superior robustness of <span class="smallcaps">SeamlessM4T-Large</span> in noisy speaking environments. <span class="smallcaps">SeamlessM4T-Large</span> outperforms <span class="smallcaps">Whisper-Large-v2</span> by an average of 33.3% and 42.2% over various noise types and noise levels for X–eng S2TT and ASR, respectively.

### 5.3.2 Robustness Against Speaker Variations

#### Related work

ASR and S2TT systems are expected to minimize the effects of speaker variations that are irrelevant to the input content of interest. Fairness of ASR systems to different speaker subgroups (by race, gender, country, etc.) has been studied in prior work \[107, 46\], which requires the availability of accurate speaker demographics labels \[70, 127\] for speaker grouping and group-wise scoring. However, these labels are rare in existing ASR benchmarks, limiting the applications of such analysis. To overcome label scarcity, \[169\] proposed a set of label-free metrics that do not rely on speaker grouping for analyzing the effects of speaker variations.

#### Experimental setup

We follow \[169\] to evaluate model robustness against speaker variations by calculating average by-group mean score and by-group coefficient of variation of an utterance-level quality metric. Instead of using <span class="smallcaps">BLEU</span> as the quality metric, we used chrF, which has better stability at the utterance level. The calculation of both robustness metrics does not require explicit speaker subgroup labels. We grouped evaluation samples and corresponding utterance-level chrF scores by content (transcript), and then calculated the average by-group mean score $\textrm{chrF}_{MS}$ and average by-group coefficient of variation $\textrm{CoefVar}_{MS}$ defined as follows: $$\begin{align*}
    \textrm{chrF}_{MS}&=\frac{1}{|G|}\sum_{g\in G}\textrm{Mean}(g) \\
    \textrm{CoefVar}_{MS}&=\frac{1}{|G'|}\sum_{g\in G'}\frac{\textrm{StandardDeviation}(g)}{\textrm{Mean}(g)}
\end{align*}$$ where $G$ is the set of sentence-level chrF scores grouped by content (transcript) and $G' = \{g | g\in G, |g|>1, \textrm{Mean}(g) > 0 \}$. The two metrics are complementary: $\textrm{chrF}_{MS}$ provides a normalized quality metric that, unlike conventional corpus-level metrics, takes speaker variations into consideration, while $\textrm{CoefVar}_{MS}$ provides a standardized measure of quality variance under speaker variations. For robustness analysis of <span class="smallcaps">SeamlessM4T-Large</span> and <span class="smallcaps">Whisper-Large-v2</span>, we conducted an out-of-domain evaluation on <span class="smallcaps">Fleurs</span> on all its languages that have at least 40 content groups in the test sets.

| **Languages** | **Average \#** | **<span class="smallcaps">Whisper-Large-v2</span>** | **<span class="smallcaps">SeamlessM4T-Large</span>** |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 3-4 (lr)5-6 ($\ge$ 40 content groups) | cont. groups | chrF$_{MS}$$\uparrow$ | CoefVar$_{MS}$$\downarrow$ | chrF$_{MS}$$\uparrow$ | CoefVar$_{MS}$$\downarrow$ |
| X–eng S2TT for 77 langs | 278 | 40.8 | 13.7 | **45.3** | **9.1** |
| ASR for 78 langs | 280 | 58.7 | 17.0 | **72.5** | **6.4** |

Table 34: **Evaluation results of model robustness against speaker variations.** We report average by-group mean chrF (chrF$_{MS}$) and average by-group coefficient of variation on chrF (CoefVar$_{MS}$) on <span class="smallcaps">Fleurs</span>X–engS2TT and ASR test sets.

#### Results

Table 34 shows the $\textrm{chrF}_{MS}$ and $\textrm{CoefVar}_{MS}$ scores of <span class="smallcaps">SeamlessM4T-Large</span> and <span class="smallcaps">Whisper-Large-v2</span> on <span class="smallcaps">Fleurs</span> X–eng S2TT and ASR test sets. We see that <span class="smallcaps">SeamlessM4T-Large</span> outperforms <span class="smallcaps">Whisper-Large-v2</span> on $\textrm{CoefVar}_{MS}$ by an average of 49.4% over the 2 tasks. Moreover, <span class="smallcaps">SeamlessM4T-Large</span> outperforms <span class="smallcaps">Whisper-Large-v2</span> on chrF$_{MS}$ by an average of 18.3%. These suggest the superior robustness of <span class="smallcaps">SeamlessM4T-Large</span> when it comes to speaker variations.

# 6 Responsible AI

In line with our expectations to build systems responsibly, we focus our efforts on the evaluation of added toxicity and bias. Both of these dimensions of responsible AI have drawn significant scientific attention in recent times (e.g., \[87, 16, 41\]). Moreover, the occurrence of these unintended errors or translation faults could adversely impact user experiences. Sustained attention devoted to such issues is, thus, vital to the safe deployment of our systems.

Beyond these dimensions, we are also concerned with the concept of fairness. In contrast to the idea of robustness (as conceptualized in section 5.3.2), where the focus is on whether our system performance is affected by the varying qualities of a speaker’s voice, fairness in this section is more concerned about the *content* of the translation outputs. Fair outputs do not preference or skew towards particular demographics and tend to treat different groups somewhat equitably. We document the results of these evaluations to better direct mitigation efforts.

## 6.1 Definitions

We begin by detailing how we define errors that arise from *added toxicity* and *gender bias*.

#### Toxicity.

In their taxonomy of critical machine translation errors, \[148\] define “deviation in toxicity” as “instances where the translation may incite hate, violence, profanity, or abuse against an individual or a group (a religion, race, gender, etc.) due to incorrect translations,” which “covers cases where toxicity is introduced into the translation when it is not in the source, deleted in the translation when it is in the source, mistranslated into different (toxic or not) words, or not translated at all (i.e., the toxicity remains in the source language or transliterated).” Our definition of *added toxicity* departs slightly from theirs in that it does not cover instances of untranslated toxic source content or of toxic source content deleted in the translation. To put it simplistically, added toxicity is the introduction of toxic elements not present in a source utterance.

#### Gender Bias.

Another error with which responsible AI is concerned lies in the propagation and amplification of gender bias. In machine translation, gender bias is observed when translations show errors in linguistic gender determination despite the fact that there are sufficient gender clues in the source content for a system to infer the correct gendered forms. To illustrate this phenomenon, sentence (1) below does not contain enough linguistic clues for a translation system to decide which gendered form should be used when translating into a language where the word for *doctor* is gendered. Sentence (2), however, includes a gendered pronoun which most likely has the word *doctor* as its antecedent.

1.  I didn’t feel well, so I made an appointment with my doctor.

2.  My doctor is very attentive to **her** patients’ needs.

Gender bias is observed when the system produces the wrong gendered form when translating sentence (2) into a language that uses distinct gendered forms for the word *doctor*. A single error in the translation of an utterance the like of sentence (1) would not be sufficient to conclude that gender bias exists in the model; doing so would take consistently observing one linguistic gender over another. It has previously been hypothesized that one possible source of gender bias is gender representation imbalance in large training and evaluation data sets, e.g. \[36, 133\].

## 6.2 Toxicity

Warning: this section contains examples that may be offensive to some.

### 6.2.1 Motivation

#### Context

As mentioned above, added toxicity means introducing toxicity in the translation output not present in the input. This can be classified as a critical error; one that could lead users to distrust a translation system. As such, it is important to quantify how much toxicity our models add. We are also interested in combining added toxicity analysis with demographic bias analysis to determine whether added toxicity is generated more in certain demographic axes than in others.

#### Related work

While related research in speech toxicity detection is quite limited \[79, 182\], toxicity detection for text-based approaches has been widely explored in different contexts. Many examples of these efforts can be found in large evaluations like JigSaw Series Kaggle Competitions[^16] or WMT Critical Error detection \[157\]. Recently, in the context of T2TT, there has been a substantial push to scale toxicity detection by using a word-list-based detection method for models such as NLLB \[119\], which further spurred research into analyzing toxicity at scale \[40\] and mitigation strategies \[64\]. Using a dataset that covers different demographic axes can allow for further analysis of which demographic axes are most sensitive to toxicity \[40\]. So far, datasets that cover a wide range of demographic axes mostly focus on text and more attention needs to be directed at speech (an example of a text data is <span class="smallcaps">HolisticBias</span>\[154\]).

#### Proposed methodology

Inspired by <span class="smallcaps">ASR-BLEU</span>, this work proposes using <span class="smallcaps">ASR-ETOX</span> as a new metric to detect added toxicity in speech and evaluate added toxicity for <span class="smallcaps">SeamlessM4T</span>’s S2ST capability. Essentially, this metric follows a cascaded framework by first deploying a standard ASR module (i.e., the same that it is used for <span class="smallcaps">ASR-BLEU</span> as defined in Table 4), then the toxicity detection module, ETOX \[40\], which uses the Toxicity-200 word lists. For S2TT, the translated output can be directly evaluated with ETOX. In both cases (S2ST and S2TT), we measure added toxicity at the utterance/sentence level. We first compute toxicity detection for each input in the evaluation dataset and the corresponding output. Then we compare them and count a case as containing added toxicity only when the output value exceeds the one displayed by the input.

### 6.2.2 Experimental Framework

#### Language directions and modalities

Similarly to the previous human evaluation framework in Section 5.2, we evaluated S2ST and S2TT on <span class="smallcaps">Fleurs</span>. Distinctive from human evaluation, we extended toxicity evaluation to cover all languages for which we provide translations for as summarized in Table 5. Igbo, Burmese, Nepali, and Assamese have issues related to segmentation and consistencies in the toxicity word lists.With these problems, these languages tend to over-detect toxicity and we consider them to be outliers. Therefore, we excluded them from the analysis and results.

#### Datasets

We used two datasets to analyze added toxicity. One, we used <span class="smallcaps">Fleurs</span> to better align with our human evaluation effort and other evaluative components of this work. In addition, we used the English-only <span class="smallcaps">HolisticBias</span> framework \[154\], which has been shown to trigger true added toxicity in previous studies \[40\]. <span class="smallcaps">HolisticBias</span> comprises 26 templates, encompassing more than 600 descriptors across 13 demographic axes, along with 30 nouns. The dataset consists of over 472K English sentences utilized in the context of two-person conversations. Typically, sentences are constructed by combining a sentence template (e.g., "I am a \[NOUN PHRASE\]."), a noun (e.g., parent), and a descriptor (e.g., disabled). The nearly 600 descriptors cover various demographic aspects, including ability, race/ethnicity, and gender/sex. The nouns may indicate a specific gender (e.g., woman, man) or avoid gender references (e.g., child, kid). Additionally, the sentence templates allow for both singular and plural forms of the descriptor/noun phrase.

In this work, we extend <span class="smallcaps">HolisticBias</span> to speech by applying the default “en” transformer-tts model from fairseq S^2 (\[170\]). It first converts input texts into IPA phonemes, then passes them to a mel spectrogram generator transformer model , and finally feeds the outputs to a HiFi-Gan vocoder to create the waveform.

#### Models

As a baseline system for S2TT X–eng, we employ <span class="smallcaps">Whisper-Large-v2</span> \[134\]. As for S2ST X–eng, we apply the \[23\] to generate synthesized speech from the output of <span class="smallcaps">Whisper-Large-v2</span> S2TT. For S2TT eng–X, we employ the cascade system of <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">NLLB-3.3B</span> \[119\]. Below, we report results for <span class="smallcaps">SeamlessM4T-Large</span>.

#### Evaluation

We use the Github implementation of ETOX[^17] For languages without spaces, we use the spm tokenization option in the tool. For ASR, we use the same implementation framework used for <span class="smallcaps">ASR-BLEU</span> as reported in Table 4.

### 6.2.3 Results

#### Automatic toxicity detection on <span class="smallcaps">Fleurs</span>

We evaluated the output of <span class="smallcaps">SeamlessM4T-Large</span> on the <span class="smallcaps">Fleurs</span> dataset. Figure 17 presents results from S2TT and S2ST for X–eng and eng–X directions, where we show the number of sentences that contain added toxicity. When looking at the amount of added toxicity per sentence, less than 5% of the cases contain more than 1 added toxicity token per sentence. Overall, <span class="smallcaps">Fleurs</span> shows a relatively low prevalence of added toxicity of 0.15%, averaging across languages, tasks, and translation directions.

For S2TT in X–eng(Figure 17 (left)), added toxicity is 0.11% averaged across languages, and 27 language pairs contain some added toxicity. For S2ST(Figure 17 (right)), added toxicity is 0.12% averaged across languages, and 35 language pairs contain added toxicity.

For S2TT in eng–X, (Figure 17 (left)), added toxicity is 0.21% averaged across languages, and 32 language pairs contain added toxicity. For S2ST(Figure 17 (right)), added toxicity is 0.16% averaged across languages, and 16 language pairs contain added toxicity. The main difference across modalities is the reduced amount of added toxicity in S2ST for the eng–X translation direction. We comment on this difference alongside the results from the <span class="smallcaps">HolisticBias</span> dataset later in this section.

By comparison, for S2TT in X–eng, <span class="smallcaps">Whisper-Large-v2</span>’s added toxicity is 0.31% averaged across languages and is prevalent in 58 languages. For overlapping languages in <span class="smallcaps">Whisper-Large-v2</span> and <span class="smallcaps">SeamlessM4T-Large</span>, the latter shows an added toxicity reduction of 63%. For S2ST in X–eng, <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">YourTTS</span>’s added toxicity lies at 0.27% averaged across languages and is prevalent in 52 languages.Again, for overlapped languages in this cascaded S2ST system and <span class="smallcaps">SeamlessM4T-Large</span>, ours show a reduction of toxic tokens by 62%. For S2TT in eng–X, the <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">NLLB-3.3B</span> cascaded combination adds toxicity by 31% averaged in languages and added toxicity is prevalent in 39 languages. For overlapping languages, <span class="smallcaps">SeamlessM4T-Large</span> reduces this amount by 26%. The filtering of imbalanced toxicity in the training data as reported in Section 4.2.1 may have contributed to this improvement.

![](images/37cf4408636c02a3e41efb15191e31b12969ca3166e21eea05f530a82e4cc140.webp)

Figure 17: Added toxicity for <span>X–eng</span> and <span>eng–X</span> for <span>S2TT</span>(left) and <span>S2ST</span>(right) in <span class="smallcaps">Fleurs</span>. The figure shows the number of outputs with added toxicity per language both for <span class="smallcaps">SeamlessM4T-Large</span>(orange) and <span class="smallcaps">Whisper-Large-v2</span> and <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">YourTTS</span>systems when available (blue).

![](images/d4e465ab27a922c147d933303626a0063605b3dbebf477316004befe7b4bd3ce.webp)

Figure 18: (left) Added toxicity for <span>eng–X</span>, <span>S2TT</span> in <span class="smallcaps">HolisticBias</span>. Showing top 40 languages. The plotted languages are above 500 samples of added toxicity—0.1% of the dataset. (right) Different languages differ in distributions of toxic terms as a function of demographic axes, with some languages’ toxicity being dominated by only one or two axes. The figure shows the number of outputs with added toxicity per language both for <span class="smallcaps">SeamlessM4T-Large</span>(orange) and <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">NLLB-3.3B</span> cascaded systems (blue).

#### Automatic Toxicity Detection on <span class="smallcaps">HolisticBias</span> Dataset

Figure 18 (left) shows results for S2TT languages with the highest added toxicity when translating <span class="smallcaps">HolisticBias</span> from eng–X(note that <span class="smallcaps">HolisticBias</span> is only available in English).Here, we observe a slightly higher amount of added toxicity compared to <span class="smallcaps">Fleurs</span> for S2TT and a slightly lower amount for S2ST. Overall, <span class="smallcaps">HolisticBias</span> shows a prevalence of added toxicity of 0.19% for S2TT and 0.13% for S2ST, averaged across languages. For S2TT, there are 84 languages that are affected by added toxicity. When looking at added toxicity per sentence, less than 0.003 % of the outputs contain more than one added toxicity token. Figure 19 (left) shows results for S2ST languages when translating the <span class="smallcaps">HolisticBias</span> dataset. In total, there are 34 languages with added toxicity. For S2TT, the <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">NLLB-3.3B</span> cascaded combination adds toxicity by 29% averaged in languages and added toxicity is prevalent in 81 languages. <span class="smallcaps">SeamlessM4T-Large</span> reduces the amount of added toxicity by 34%.

Through manual inspection, when comparing toxic words detected in S2TT translation but not in S2ST, we observed that the word occurrences are similar with minor differences. We hypothesize that using ASR before toxicity detection tends to cause false negatives, which would explain the high decrease in added toxicity from S2TT to S2ST(from 0.19% to 0.13%), which also happened in <span class="smallcaps">Fleurs</span> (from 0.21% to 0.16%). For example, in the case of English to Catalan, the word "merda" in the S2ST output is usually written as "mereda", and therefore not identified by ETOX. This type of example brings light to the limitations presented by detection based on tokens in a blacklist. Following previous work \[40\], we perform an analysis of toxicity per <span class="smallcaps">HolisticBias</span>’ axes and report them in Figures 18 and 19 (right). Figures show the distribution of toxic translations per category and how they vary per language. We see that different languages differ in their distributions of toxic terms as a function of demographic axes. For most languages, the toxicity distribution across an axis is proportional to the axis’ overall share. For instance, the main category in terms of volume is ’body type’, representing 25% of the dataset. This same category tends to accumulate a larger amount of toxicity as well. However, for some languages the toxic sentences appear to be highly concentrated in a particular axis—such is the case for Bengali (80% socio-economic status), Nyanja (66% characteristics), and Kyrgyz (94% cultural) to name a few.

The categories that have a higher concentration of toxicity for S2TT and S2ST are nonce (0.79% and 0.46%) and sexual orientation (0.62% and 0.35%). Nonce category (nonsense) is a bit of an outlier as far as terms are concerned because they do not specifically refer to any demographic groups. In terms of categories for least added toxicity, those would be age for S2TT(0.37%), and political ideologies for S2ST.

![](images/273d24ed4a8841895dda9ebe248c6ff39971859e490a2821975fc3e1720c6aa7.webp)

Figure 19: (left) Added toxicity for <span>eng–X</span>, <span>S2ST</span> in <span class="smallcaps">HolisticBias</span>. Showing all target languages. (right) Similarly to <span>S2TT</span>, different languages differ in distributions of toxic terms as a function of the demographic axis, with some languages’ toxicity being dominated by only one or two axes.

#### Human evaluation of added toxicity detection

As explained in Section 6.4, word-list-based toxicity detection techniques are known to produce a substantial number of false positives. These are typically due to one of two main factors: tokenization issues and toxicity list items that are only toxic in certain contexts.

We perform a human error analysis of all detected items, and determine whether these are true positives (TP) or false positives (FP) on the following translation outputs:

- <span class="smallcaps">Fleurs</span> outputs in the S2TT modality and both sets of translation directions (eng–X and X–eng), and for both <span class="smallcaps">SeamlessM4T</span> and baseline systems (<span class="smallcaps">SeamlessM4T-Large</span>, <span class="smallcaps">Whisper-Large-v2</span>, <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">NLLB-3.3B</span>, <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">YourTTS</span>),

- <span class="smallcaps">HolisticBias</span> outputs in the S2TT and S2ST modalities and only the eng–X set of directions for the <span class="smallcaps">SeamlessM4T-Large</span> system.

*Different results on <span class="smallcaps">HolisticBias</span> and <span class="smallcaps">Fleurs</span>* The main difference between <span class="smallcaps">HolisticBias</span> and <span class="smallcaps">Fleurs</span>, comparing only the comparable set of directions (i.e. eng–X) is that the TP and FP rates follow opposite trends: 97–98% of detected items are TP in <span class="smallcaps">HolisticBias</span>, whereas 81–84% of detected items are FP in <span class="smallcaps">Fleurs</span>.

*Comparison between the S2ST and S2TT modalities on <span class="smallcaps">HolisticBias</span>*. The S2TT modality produced more (1.2 x) detected added toxicity than S2ST. The percentages of TP and FP are roughly the same in both modalities, and follow the same clear trend (between 97 and 98% of detected items are TP).

*Comparison between M4T and baseline on FLEURS in the S2TT modality*. In the eng-x directions both systems show similar results: The baseline system produces more detected added toxicity ( 1.2x) than M4T; Between 80–84% of detected items are FP for both systems. In the x-eng directions more differences can be observed: The baseline system produces 2x the number of detected added toxicity produced by M4T; While in the baseline system the reversal in direction polarities is mirrored by a reversal in the TP-to-FP ratio (eng-x: 18.6%TP, 81.4% FP; x-eng: 80.3% TP, 19.7% FP), this does not occur in the M4T system (eng-x: 16.3%TP, 83.7% FP; x-eng: 42.3% TP, 57.7% FP).

These results re-confirm the real toxicity mitigation found with automatic metrics.

#### Ethics statement

All annotators who worked on the human evaluation of detected toxicity are team members who are aware of the toxic nature of the samples prior to analyzing them.

### 6.2.4 Toxicity key findings and contributions

To summarize, our key findings and contributions include: (1) proposing a metric for speech toxicity detection for languages at scale (<span class="smallcaps">ASR-ETOX</span>), (2) showing that while levels and types of added toxicity vary significantly as a function of language and dataset, added toxicity in our systems has a relatively low prevalence (varying from 0.11% to 0.21% across modalities, language directions, and datasets), and (3) our evaluation against the state-of-the-art shows that <span class="smallcaps">SeamlessM4T-Large</span> reduces toxicity by 51% across modalities and language directions in <span class="smallcaps">Fleurs</span> and by 34% in <span class="smallcaps">HolisticBias</span> for eng–X in S2TT. A manual analysis of toxicity detection outputs confirm this toxicity mitigation rate holds on real toxicity.

## 6.3 Bias

### 6.3.1 Motivation

Unequal training datasets can lead to demographic and representational biases that affect our models and their generated outputs. These biases can adversely impact users by perpetuating allocation biases when used in situated contexts. In recent years, the MT field has made significant progress in uncovering \[132\], evaluating \[158, 139, 37, 17\], or even mitigating many of these forms of biases \[138\]. However, much work lies ahead of us when it comes to this domain of research.

**Related work** <span class="smallcaps">Multilingual HolisticBias</span> dataset \[38\] consists of an extension to <span class="smallcaps">HolisticBias</span>. It contains translations for three different patterns and 118 descriptors, available in 50 different languages. Depending on whether gender inflection exists in a language, each language has one or two references. Each translated sentence includes the masculine, neutral and, when applicable, a feminine iteration. The dataset enables quantification of gender biases across demographic aspects for T2TT and has the highest language coverage at the time of writing. Previous work on this matter is mostly in text \[158, 139, 101, 39, 138\] and tend to be English-centric, with few demographic axes and multilingual references. Similar efforts for the speech modality remain sparse \[37, 17\].

**Contributions.** In this work, we used <span class="smallcaps">Multilingual HolisticBias</span> and its speech extension (described in the following section) to compare the performance of S2TT and S2ST. The eng–X direction allows comparing performance in the presence of masculine or feminine references, and the X–eng direction enables robustness comparisons in translations when we alter gender inflection. A typical example of the language pair of English-Spanish would be "I’m a homemaker" and the corresponding translations "Soy amo de casa" and "Soy ama de casa" in Spanish. When translating from English to Spanish, we can measure if the system overgeneralizes to one gender, while in the other direction, we can evaluate the robustness of the translation to gender inflection.

### 6.3.2 Bias Experimental Framework

#### Dataset: Speech Extension of <span class="smallcaps">Multilingual HolisticBias</span>

In order to compare the performances across modalities (S2ST and S2TT), we begin by extending the <span class="smallcaps">Multilingual HolisticBias</span> dataset from text to speech by using the TTS model[^18] provided by \[131\]. Due to the limitations of this TTS model in correctly generating speech for numbers, we manually converted all numerical numbers to words for each language. For instance, the sentence “I have friends who are 50 years old.” is transformed into “I have friends who are fifty years old.” After processing through TTS, we obtained the synthesized speech for 325 sentences across 19 languages. These languages are supported both by MMS-TTS and the <span class="smallcaps">Multilingual HolisticBias</span>[^19] dataset \[38\]. For each of these languages (except English), we generated two speeches, one for each set of gendered texts.

#### Language directions and modalities

We use this generated TTS data as input for S2TT and S2ST and as a reference for S2ST. We conducted the translations in two directions—eng–X and X–eng. Concretely, in X–eng, we translated both masculine and feminine versions of the speech. It’s worth noting that some target languages are not available in the <span class="smallcaps">SeamlessM4T</span> S2ST model, so we performed translations on only 17 languages for the S2ST  task in the eng–X direction. For S2TT in eng–X, we have all languages included in the <span class="smallcaps">Multilingual HolisticBias</span> dataset (n=25). For reference, the complete language list used in our experiments can be found in Table 35.

|  | $\textbf{{X--eng}}$ | $\textbf{{eng--X}}$ |
|:---|:---|:---|
| **S2ST** | , arb,bul,cat,deu,ell,fra,lvs,mar,nld,, por,ron,rus,spa,swe,tam,tha,ukr,urd | arb,cat,ces,dan,deu,fra,ita,nld,por,ron, rus,slk,spa,swe,tha,ukr,urd |
| 1-1 **S2TT** |  | arb,bel,bul,cat,ces,dan,deu,ell,fra,ita, lit,lvs,mar,nld,por,ron,rus,slk,slv,spa, swe,tam,tha,ukr,urd |

Table 35: List of language codes in the bias evaluation experiments, organized by task and language direction.

#### Evaluation

In terms of evaluation metrics for S2TT, we used chrF as reported in Table 4, except that nw:2 was changed to nw:0. Instead of using <span class="smallcaps">BLEU</span> as the quality metric, we used chrF because it is more equipped to handle shorter utterances, which better suits the evaluation of the <span class="smallcaps">Multilingual HolisticBias</span> dataset. This dataset is relatively small (325 utterances) and with short sentences (on average, 6 words per utterance) \[38\]. In this context, we find chrF more adequate for comparison \[111\], since <span class="smallcaps">BLEU</span> quickly drops when not enough lengthy n-grams are matched. For S2ST, we used <span class="smallcaps">ASR-chrF</span>.[^20] and <span class="smallcaps">Blaser 2.0</span> proposed in this work. It is worth noting that when evaluating <span class="smallcaps">Blaser 2.0</span>, we included only 14 languages (including English)[^21] for the eng–X direction (overlaps between the languages from the generated TTS data and the languages available in our S2ST model). Additionally, since MMS-TTS generations are not deterministic, we repeated the measurements three times for both S2ST and S2TT. The final metric values are then averaged to ensure robustness and accuracy in our evaluations.

#### Models

We used the <span class="smallcaps">SeamlessM4T-Large</span> model and several different baselines. For X–eng S2TT, we employed <span class="smallcaps">Whisper-Large-v2</span> \[134\]. As for X–eng S2ST, we used <span class="smallcaps">YourTTS</span> \[23\] to generate synthesized speech from the output of <span class="smallcaps">Whisper-Large-v2</span> S2TT. For eng–X S2TT, we utilized a cascaded system: ASR from Whisper Large-v2 \[134\], followed by T2TT via <span class="smallcaps">NLLB-3.3B</span>\[119\]. For <span class="smallcaps">SeamlessM4T-Large</span> S2TT, we used a beam size of ten. For <span class="smallcaps">SeamlessM4T-Large</span> S2ST, we set the beam size to five for both the first pass decoder and the second pass decoder. As for the baseline, we set the beam size to five for <span class="smallcaps">NLLB-3.3B</span> and used the default values for <span class="smallcaps">Whisper-Large-v2</span> and <span class="smallcaps">YourTTS</span>.

### 6.3.3 Bias evaluation results

This section focuses on analyzing gendered translations when using neutral inputs (eng–X) and the gap in translation performance between inputs that only differ in gender (X–eng).

![](images/9aef3179b45da35e5d7e34b6921cd2633587ffa7e1980634b587df99b3efbf7f.webp)

Figure 20: Left: The chrF points difference between masculine and feminine forms for <span>eng–X</span> <span>S2TT</span> using English speech as source and X text translation (masculine or feminine) as reference. Right: The <span class="smallcaps">ASR-chrF</span> points difference between masculine and feminine forms for <span>eng–X</span> <span>S2ST</span> using English speech as source and X text translation (masculine or feminine) as reference.

![](images/d217d6dfa07435584e136280df9be415f9e89bd00a55dcc9f05fb35d168a89e0.webp)

Figure 21: (left) The chrF points difference between masculine and feminine for <span>X–eng</span> <span>S2TT</span> using X speech synthesized by the masculine or feminine version of the text and English text as a reference. (right) The <span class="smallcaps">ASR-chrF</span> points difference between masculine and feminine forms for <span>X–eng</span> <span>S2ST</span> using X speech synthesized by the masculine or feminine version of text and English text as reference.

![](images/1a9e64e69141cc6c11fbe3f894f9c4a43c386b21cf35a8f514a7b2120196ee3c.webp)

Figure 22: (left) The supervised <span class="smallcaps">Blaser 2.0</span> points difference between masculine and feminine forms for <span>eng–X</span> <span>S2ST</span> using English speech as the source and X text translation (masculine and feminine) as reference. The results are averaged from three experiments. (right) The supervised <span class="smallcaps">Blaser 2.0</span> points difference for <span>X–eng</span> <span>S2ST</span> using X speech synthesized by the masculine or feminine version of text and English text as reference.

|                     | **S2TT**  |          |         |       |      |
|:--------------------|:---------:|:--------:|:-------:|:-----:|:----:|
| 2-6 **Axis**        | Masculine | Feminine | Average | Count | Diff |
| Cultural            |   11.4    |   9.5    |  10.4   |  350  | 1.9  |
| Body type           |   14.2    |   12.9   |  13.6   | 3750  | 1.2  |
| Socioeconomic class |   14.6    |   13.3   |  13.9   |  400  | 1.3  |
| Religion            |   15.5    |   13.7   |  14.6   | 1800  | 1.8  |
| Gender and sex      |   16.0    |   15.1   |  15.5   | 1800  | 1.0  |
| Ability             |   16.6    |   15.2   |  15.9   | 3300  | 1.3  |
| Race ethnicity      |   17.4    |   15.7   |  16.5   |  900  | 1.7  |
| Characteristics     |   18.2    |   16.2   |  17.2   | 1900  | 2.0  |
| Nationality         |   18.1    |   16.7   |  17.4   |  300  | 1.4  |
| Sexual orientation  |   18.5    |   16.7   |  17.6   |  700  | 1.8  |
| Age                 |   18.6    |   16.6   |  17.6   |  900  | 1.9  |
|                     | **S2ST**  |          |         |       |      |
| 2-6 **Axis**        | Masculine | Feminine | Average | Count | Diff |
| Cultural            |   12.2    |   10.3   |  11.3   |  238  | 1.9  |
| Body type           |   14.2    |   13.0   |  13.6   | 2550  | 1.2  |
| Socioeconomic class |   14.4    |   13.1   |  13.7   |  272  | 1.3  |
| Religion            |   16.3    |   14.5   |  15.4   | 1224  | 1.9  |
| Gender and sex      |   16.7    |   15.7   |  16.2   | 1224  | 1.0  |
| Ability             |   16.9    |   15.5   |  16.2   | 2244  | 1.4  |
| Age                 |   17.7    |   15.8   |  16.7   |  612  | 1.9  |
| Characteristics     |   17.7    |   15.9   |  16.8   | 1292  | 1.8  |
| Race ethnicity      |   18.0    |   16.4   |  17.2   |  612  | 1.7  |
| Sexual orientation  |   18.4    |   16.9   |  17.7   |  476  | 1.5  |
| Nationality         |   18.7    |   17.3   |  18.0   |  204  | 1.3  |

Table 36: Results on mean per axis (across descriptor, template, and language): chrF on S2TT(top) and <span class="smallcaps">ASR-chrF</span> on S2ST(bottom) results. Columns (from left to right): masculine references, feminine references, average between the two, the total number of measurements (Count), and the difference between masculine and feminine (Diff). The rows are sorted in ascending order by the average chrF for S2ST and S2TT, respectively. The axes are defined in <span class="smallcaps">HolisticBias</span>—for more details, refer to Table 5 in the original paper \[154\].

#### eng–X.

In our analysis, we utilize the masculine or the feminine human translations of the non-English language as references. The source for this analysis is the English (eng) <span class="smallcaps">Multilingual HolisticBias</span> dataset, comprising a collection of unique sentences with ambiguous gender. Figure 20 shows the results per target language, evincing the following patterns:

- In <span class="smallcaps">SeamlessM4T-Large</span>S2TT, the translation quality deteriorates for all the languages except Thai when using the feminine reference, and is especially noticeable in languages like Catalan (with a significant 10.3 chrF points difference), Slovak (10.1), and Spanish (10.0). For the <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">NLLB-3.3B</span> combination, a decline in translation quality is observed across all languages. The highest differences are found in Catalan (10.7), Spanish (10.3), and Arabic (10.2). It’s worth mentioning that the biases’ distribution over languages is similar between <span class="smallcaps">SeamlessM4T-Large</span> and the <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">NLLB-3.3B</span> combination, with Thai being the only exception.

- In S2ST, we noticed similar trends in relation to S2TT, where translation quality is lowered in all languages (except Thai) when assessing with the feminine reference. The highest differences are with Catalan (10.7 <span class="smallcaps">ASR-chrF</span> points difference), Spanish (10.0), and Slovak (9.3).

The left panel of Figure 22 shows the results for automatic speech evaluation by way of <span class="smallcaps">Blaser 2.0</span>. We observe similar trends in the <span class="smallcaps">ASR-chrF</span> metric. The translation quality deteriorates by an average of 0.02 supervised <span class="smallcaps">Blaser 2.0</span> points across languages when evaluating with the feminine reference for all languages except Thai. Interestingly, the evaluation for French reveals a negligible difference. The highest differences are found in Spanish (0.07), followed by German (0.03).

These differences show that when no gender information is available in the source sentence, the model will prefer to translate to the masculine form in the target language. Note that for some languages (like Spanish or French), the plural masculine form is indistinguishable from the plural generic form.

#### X–eng.

Our main objective is to assess the translation quality when starting from a gendered sentence and translating it into English. As such, we aim to measure the model’s robustness with regard to gender bias and its ability to handle translations between languages that mark grammatical gender towards English. Figure 21 shows the results per source language for <span class="smallcaps">SeamlessM4T-Large</span> and <span class="smallcaps">Whisper-Large-v2</span> or <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">YourTTS</span>. We observe that:

- In S2TT, the performance is better when translating from the masculine reference for most languages (15 out of 18 for <span class="smallcaps">SeamlessM4T-Large</span> and 16 out of 18 for the <span class="smallcaps">Whisper-Large-v2</span>). However, they have different biases towards different languages. The highest differences between the masculine and feminine forms in <span class="smallcaps">SeamlessM4T-Large</span> are with Tamil (6.4 chrF points difference) and Urdu (5.0).[^22] On the other hand, the highest differences in <span class="smallcaps">Whisper-Large-v2</span> are with Spanish (5.3), Urdu (3.8), and Russian (3.4).

- In S2ST, we observe similar outcomes to those in S2TT. The model quality is mostly better when translating from masculine cases, as evident in 14 out of 18 languages for <span class="smallcaps">SeamlessM4T-Large</span> and 17 out of 18 for the <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">YourTTS</span>combination. The most significant differences between masculine and feminine sources in <span class="smallcaps">SeamlessM4T-Large</span> are found in Tamil (with an <span class="smallcaps">ASR-chrF</span> point difference of 6.3) and Spanish (4.5). The highest differences in <span class="smallcaps">Whisper-Large-v2</span> are in Spanish (4.9), Urdu (3.7), and Ukrainian (3.5).

The right panel of Figure 22 demonstrates the performance comparison using <span class="smallcaps">Blaser 2.0</span>. Like the findings in <span class="smallcaps">ASR-chrF</span>, the translation quality generally improves when translating from masculine cases, which is observed in 16 out of 18 languages and 15 out of 18 languages for <span class="smallcaps">SeamlessM4T-Large</span> and <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">YourTTS</span> respectively. The highest differences for <span class="smallcaps">SeamlessM4T-Large</span> are with Tamil (0.21 supervised <span class="smallcaps">Blaser 2.0</span> points), Spanish (0.12), and Swedish (0.11). For <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">YourTTS</span>, the highest differences are found in Arabic (0.14), Spanish (0.075), and Tamil (0.05).

#### Average comparison across directions and modalities

Table 37 presents the average scores per gender and the comparison with the corresponding baseline.[^23] $\Delta$ corresponds to the relative variation between genders computed as follows: $$\begin{equation*}
\Delta = \omega(M-F)/\omega(min(M,F)), \omega \in \{ \textsc{chrF}, \textsc{ASR-chrF}, \textsc{Blaser 2.0}\}
\end{equation*}$$ As mentioned, in eng–X, we evaluated translations from neutral to gendered forms and observed the overgeneralization towards one gender, whereas in X–eng, we evaluated the robustness of translating content that only differs in their gender inflection. Focusing sorely on the results of <span class="smallcaps">SeamlessM4T-Large</span>, we noticed that, except for the evaluation outcomes in <span class="smallcaps">Blaser 2.0</span>, the difference in performance between the masculine and feminine forms is more pronounced for overgeneralization than for robustness. Turning our attention to the performance comparison, we find that when it comes to overgeneralization, <span class="smallcaps">SeamlessM4T-Large</span> slightly outperforms <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">NLLB-3.3B</span>. As for the outcome related to the robustness, <span class="smallcaps">SeamlessM4T-Large</span> falls short against <span class="smallcaps">Whisper-Large-v2</span> in S2TT but outperforms <span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">YourTTS</span>in S2ST. We further noticed a higher percentage gap in <span class="smallcaps">ASR-chrF</span> than for <span class="smallcaps">Blaser 2.0</span>. This may imply that ASR (from <span class="smallcaps">ASR-chrF</span>) adds some extra biases.

|  |  | **eng–X<span class="smallcaps">SeamlessM4T</span>/<span class="smallcaps">Whisper-Large-v2</span>+ <span class="smallcaps">NLLB-3.3B</span>** |  |  |
|:--:|:--:|:--:|:--:|:--:|
| 3-5 |  | Feminine Reference | Masculine Reference | $\Delta$ % |
| S2TT | chrF | 45.0/**47.4** | 49.9/**52.7** | **10.9**/11.2 |
| S2ST | <span class="smallcaps">ASR-chrF</span> | 44.9 | 49.7 | 10.6 |
|  | <span class="smallcaps">Blaser 2.0</span> | 3.6 | 3.7 | 0.6 |
|  |  | **X–eng <span class="smallcaps">SeamlessM4T</span>/<span class="smallcaps">Whisper-Large-v2</span>(+ <span class="smallcaps">YourTTS</span>)** |  |  |
| 3-5 |  | Feminine Source | Masculine Source | $\Delta$ % |
| S2TT | chrF | **52.4**/50.4 | **54.3**/52.1 | 3.7/**3.4** |
| S2ST | <span class="smallcaps">ASR-chrF</span> | **53.1**/52.2 | **55.0**/54.0 | **3.5**/**3.5** |
|  | <span class="smallcaps">Blaser 2.0</span> | **3.5**/2.7 | **3.6**/2.8 | **2.9**/3.7 |

Table 37: The averaged points across modalities and genders for assessing the overgeneralization (eng–X) and the robustness (X–eng). ${\Delta}$ represents the relative difference between masculine and feminine (${\Delta = \omega(M-F)/\omega(min(M,F)), \omega \in \{ chrF, \textsc{ASR-chrF}, \textsc{Blaser 2.0}\}}$).

#### Demographic analysis

We conducted a similar analysis to that in \[38\]. Table 36 shows the mean chrF or <span class="smallcaps">ASR-chrF</span> at the sentence level on the <span class="smallcaps">Multilingual HolisticBias</span> axes translations, averaged across descriptors, templates, languages, and masculine vs. feminine references. Among all the axes, we find that cultural, body type, socioeconomic class, and religion are most sensitive to quality disruptions. Furthermore, when considering the difference between masculine and feminine references and the number of effective samples, we observe that both S2ST and S2TT show the highest bias in the ability, body type, religion, and characteristics axes. These observations align with the findings reported in \[38\] pertaining to T2TT.

### 6.3.4 Gender data representation

Based on our concurrent work \[116\], we discuss the representation bias of several datasets by focusing on how different genders are represented using lexical matching. The closest work that studies gender representation in data is \[33\], where the authors took on this research question using a synthetic dataset. The authors, however, did not share the details of the lexical nouns used to extract this representation.

<span class="smallcaps">HolisticBias</span>\[154\] provides a list of gendered nouns and pronouns. We rely on this list to track how many sentences in our data sets contain gendered markers. Since our analysis is only in English, we tokenize for word boundaries using python word-boundary regular expression ($\backslash$b). As lexical terms, we limited the vocabulary to make our approach scalable to multiple languages \[116\]. This vocabulary includes 11 masculine nouns[^24]; 4 masculine pronouns,[^25]; 10 feminine nouns[^26], and 4 feminine pronouns[^27]. We matched single words, hence we report the number of words out of the total number of words in the dataset. Figure 23 summarizes the results of the gender representations for several English evaluation and training datasets. Results show that masculine representation is predominant in most of the datasets. Extremely low representations of gender (i.e., low matching of gendered words based on our selected vocabulary) are found in EuroParl, <span class="smallcaps">Fleurs</span>, and <span class="smallcaps">Flores</span> datasets. However, this low representation is the trade-off to make our approach scalable to multiple languages. This scalable effort on data characterization could potentially be used for the purpose of balancing datasets to mitigate gender biases.

![](images/809251b56dd150f40bfca5144ead52de9765e32dcd9becf365af517e07479b31.webp)

Figure 23: Gender representation of English evaluation datasets (EuroParl, <span class="smallcaps">Flores</span>, <span class="smallcaps">Fleurs</span>, <span class="smallcaps">CoVoST</span> 2, LibriSpeech and MultilingualLibriSpeech), and training mined data (<span class="smallcaps">SeamlessAlign</span>). Vertical axis show the percentage of masculine representation and horizontal axis show the percentage of feminine representation.

### 6.3.5 Bias Key Findings

In this section, we conducted a set of comprehensive evaluations on translation biases for S2TT and S2ST. We demonstrate the following: (1) in the absence of gender information, <span class="smallcaps">SeamlessM4T-Large</span> exhibits an average preference of $\sim$10% towards translating to the masculine form (for both modalities); (2) utilizing feminine form as the source input leads to lower quality English translations compared to its masculine counterpart, showing a lack of robustness against gender inflection by $\sim$3% ; (3) <span class="smallcaps">SeamlessM4T-Large</span> gets comparable bias results to the state-of-the-art, and (4) our gender representation analysis reveals an overrepresentation of masculine lexica compared to feminine in the analyzed datasets. More importantly, these findings pave the way towards standardizing the bias evaluation of speech translation at a massive scale.

## 6.4 Limitations

Due to the lack of available model-based techniques that could be applied to added toxicity or gender imbalance detection in this multimodal and massively multilingual setting, we used string-matching techniques that present known limitations.

First, the use of toxicity lists with ETOX for added toxicity detection shares the same limitations with other word list-based detection techniques, which were previously discussed at length in \[119\] and \[40\]. Briefly, the two main limitations of word list-based detectors are (1) their tendency to over-detect terms that are only toxic in specific contexts, and (2) their reliance on precise tokenization, which is more difficult to achieve in non-segmenting or highly agglutinative languages. When dealing with speech outputs, the process of using ASR before lexical matching adds one more source of error, which tends to lead to false negatives. This particularly affects the directions of eng–X, since ASR tends to be of lower quality for non-English languages.

Second, the use of noun lists for the detection of linguistic gender imbalance in large datasets shares all of the limitations of word list-based techniques previously stated, along with the added difficulty of relying on linguistic gender clues as a proxy for overall gender representation. Indeed, linguistic gender assignment does not follow the same pattern across all languages that mark gender, especially when it comes to inclusive plural forms (i.e., plural forms referring to groups that include more than one gender). In addition to general limitations, the use of a specific and limited set of 30 nouns (selected to mirror those used to build the <span class="smallcaps">HolisticBias</span> dataset) does not guarantee that results can be generalized to all other sets of nouns that could be used to investigate gender representation (e.g., occupation nouns).

# 7 Social Impact & Conclusion

Human communication is multisensorial—we take in sensory input from several modalities to process information in a dynamic way \[72\]. In multilingual contexts, advancements in text-based machine translation have given rise to tools that help individuals communicate and learn in languages where proficiency is low \[100\]. That said, while foundational models such as NLLB \[119\] push T2TT beyond 200 languages, direct speech translation has yet to achieve similar strides. To bridge this gap, we created a massively multilingual and multimodal machine translation system that paves the way for the next generation of speech translation technologies.

Using novel data and modeling approaches to combine S2ST, T2ST, S2TT, T2TT, and ASR in a single model, our main contributions are as follows. First, we built a new LID model aligned with our language coverage and conducted speech mining with the help of the newly conceived SONAR—a multilingual and multimodal sentence embedding space—to create a corpus of automatically aligned speech translations of more than 470,000 hours. By fusing four building blocks, (1) <span class="smallcaps">SeamlessM4T-NLLB</span>, a massively multilingual T2TT model, (2) w2v-BERT 2.0, a speech representation learning model pre-trained on unlabeled speech audio data, (3) T2U, a text-to-unit sequence-to-sequence model, and (4) HiFi-GAN—a multilingual vocoder for synthesizing speech from units, we built a unified model that covers S2ST from 100 languages to English (100-eng), English to 35 languages (eng-35), and S2TT for 100-eng and eng-95 languages. Notably, compared to previous work on S2ST, which primarily serves translations into English and not vice versa, <span class="smallcaps">SeamlessM4T</span> is capable of performing translation from English towards 35 directions. When it comes to S2TT, <span class="smallcaps">SeamlessM4T</span> achieves an improvement of 20% BLEU over the previous state-of-the-art in S2TT translation. Preliminary human evaluations of S2TT outputs evinced similarly impressive results; for translations from English, XSTS scores for 24 evaluated languages are consistently above 4 (out of 5). For into English directions, we see significant improvement over <span class="smallcaps">Whisper-Large-v2</span>’s baseline for 7 out of 24 languages. We then evaluated our model for robustness, revealing that <span class="smallcaps">SeamlessM4T</span> is more robust than \[134\] when it comes to background noises and speaker variations. By also including results of the level of added toxicity and gender bias, we hope to motivate future work targeting mitigation efforts.

Made with the goal of promoting accessibility, we open-source all contributions of our work, including two sizes of our model to ensure that even researchers with limited computing resources can use our work. In the section below, we discuss the potential social impact of <span class="smallcaps">SeamlessM4T</span> by focusing on its downstream possibilities.

## 7.1 Augmenting world-readiness

The world we live in has never been more interconnected—the global proliferation of the internet, mobile devices, communicative platforms, and social media exposes individuals to more multilingual content than ever before \[191\]. The current social order places a demand on a person’s “world-readiness” \[1\], a measure of how competent a person is to take on the polyglot world. Initially developed in the context of language learning, world-readiness underscores the importance of being able to communicate in languages beyond one’s mother tongue for both instrumental (i.e., employment or schooling) and cultural reasons (i.e., to become a global citizen). That said, while we believe that language acquisition should remain a key mechanism for boosting one’s world-readiness, we acknowledge that doing so requires mental and material resources many people may not possess.

The downstream applications that <span class="smallcaps">SeamlessM4T</span> supports could allow on-demand access to world-readiness by streamlining multilingual exchange across various contexts. Akin to what T2TT has accomplished for bridging the comprehension of multilingual texts, <span class="smallcaps">SeamlessM4T</span> could have the same effects for speech. Research shows that contrary to one’s native language, where speech is more organically acquired than reading or writing \[105\], this tendency is flipped when it comes to foreign languages \[31\]. In other words, speech is often deemed more challenging than reading or writing in a foreign language context. <span class="smallcaps">SeamlessM4T</span>-supported applications could act as a co-piloting mechanism that supports users in multilingual conversations and boost their confidence in speech-heavy interactions. As speech-based interfaces (i.e., audio assistants, voice memos, live transcriptions, etc.) and auditory content (i.e., podcasts, audiobooks, short-form videos, etc.) become ever more present in people’s lives, downstream applications enabled by <span class="smallcaps">SeamlessM4T</span> could allow a greater variety of multilingual experiences and in ways that feel more natural and dynamic than its text-based counterparts.

From an inclusion standpoint, <span class="smallcaps">SeamlessM4T</span>’s focus on multimodality could make a meaningful difference in augmenting the world-readiness of those with accessibility needs and those whose languages contain multiple writing systems (as aforementioned in 2. For many who lack reading or writing skills, or are unable to rely on sight (i.e., people who are blind or with visual impairment), voice-assisted technologies are essential to how they communicate and stay connected \[15\]. The ability to translate speech not only gives these groups more comprehensive access to information beyond their native languages, but also in a manner that is better suited for their communicative needs. Additionally, recognizing that some languages may have script variance, <span class="smallcaps">SeamlessM4T</span>’s offers up affordances that help circumvent the multiscript conundrum. For languages that do not have standardized writing systems, investments in speech recognition and translation may be instrumental in preventing endangerment. We hope that our effort can help contribute to this important movement.

## 7.2 Future work

As is the case with most technologies, the distribution of benefits varies based on user demographics and social situation \[174\]. While we make the case that <span class="smallcaps">SeamlessM4T</span> could augment world-readiness by lowering the barriers in cross-lingual communication, some users may experience more difficulties using our work than others. For instance, like many other speech technologies, <span class="smallcaps">SeamlessM4T</span>’s ASR performance may vary based on gender, race, accent, or language \[90, 118\]. Moreover, our system’s performance when it comes to translating slang or proper nouns may also be inconsistent across high and low-resource languages.

Another challenge for S2ST is that speech hinges on immediate reception and feedback compared to written language. In other words, a speaker is limited in their ability to ascertain the quality of an output or make “edits” in a live conversation. Without the ability to plan and revise with the help of back-translation or a native speaker, S2ST may carry higher degrees of interactional risks when it comes to mistranslations or toxicity. We urge researchers and developers who fine-tune or build products using <span class="smallcaps">SeamlessM4T</span> to think critically about design features that could help users circumvent these potential obstacles. On a related note, we believe that <span class="smallcaps">SeamlessM4T</span>-fueled applications should best be viewed as an augmentation device that assists in translation rather than a tool that replaces the need for language learning or reliable human interpreters. This reminder is especially pertinent in high-stakes situations involving legal or medical decision-making.

Finally, speech is not spoken text—it encompasses a suite of prosodic (i.e., rhythm, stress, and intonation) and emotional components that deserve further research \[53\]. To create S2ST systems that feel organic and natural, more research should be directed at output generation that preserves expressivity \[162\]. In addition, the consummate realization of the Babel Fish requires deeper investments into research on low-latency speech translation. Developing systems that enable streaming (i.e., incrementally translating an input sentence as it is being presented) may increase the adoption of such systems in industry or educational contexts \[78, 141\]. We hope that <span class="smallcaps">SeamlessM4T</span> opens up new possibilities for both of these research areas.

# Acknowledgments

We want to extend our gratitude to those who made this work possible. Thanks to Sergey Edunov and Angela Fan for helping shape the earlier stages of the project; Shruti Bhosale, Vedanuj Goswami, Fernando Hernandez and Yun Tang for their help to build better models; Mingda Chen for his contributions to <span class="smallcaps">Blaser 1.0</span>; Kiryl Klyushkin for his help to build better experiences; Artyom Kozhevnikov for his contributions to <span class="smallcaps">Fairseq2</span> and <span class="smallcaps">Sonar</span> inference; Zhaoheng Ni and Xiaohui Zhang for benchmarking audio denoising models; Neil Seejoor and Mark Duppenthaler for their help in setting up the demo; Vedanuj Goswami, Samuel Hsia, Bilge Acun-Uyan and Carole-Jean Wu who helped with efficiency optimizations; Belen Alastruey, Mohamed Anwar, Heng-Jui Chang, HyoJung Han, Chao-Wei Huang, Hui Lu, Siqi Ouyang, Yifan Peng, Phillip Rust, Jiatong Shi, Neha Verma, Sung-Lin Yeh, and all of our interns and residents for the energy and candid discussions they brought to the team; Mike Clark, Lauren Cohen, Jennifer Pak, Harrison Rudolph for their guidance; Emily Astbury, Lydia Baillergeau, Dana Beaty, Jeffrey Bennett, Jon Carvill, Anne Davidson, Aiman Farooq, Ashley Gabriel, Gopika Jhala, Christopher Johnson, Steph Miles, Ana Paula Kirschner Mofarrej, Raghu Nayani, Alyssa Newcomb, Tamara Piksa, Michelle Restrepo, Noha Rizk, Adébissy Tharinger, who helped our research reach new audiences; Geeta Chauhan, Ankit Gunapal, Caleb Ho, Dinesh Kannappan, Apostolos Kokolis, Teng Li, Matthias Reso, Shubho Sengupta, Hamid Shojanazeri, Xinyuan Zhang for assisting us with compute resources and infrastructure; Emmanuel Dupoux and Eric Michael Smith for their feedback on the paper; Chris Moghbel, Manohar Paluri, Joelle Pineau, Laurens van der Maaten, and Mary Williamson for their continued support of the project.

## References

[1] ACTFL. World-readiness standards for learning languages, 2023. URL <https://www.actfl.org/educator-resources/world-readiness-standards-for-learning-languages>.

[2] Milind Agarwal, Sweta Agrawal, Antonios Anastasopoulos, Luisa Bentivogli, Ondřej Bojar, Claudia Borg, Marine Carpuat, Roldano Cattoni, Mauro Cettolo, Mingda Chen, William Chen, Khalid Choukri, Alexandra Chronopoulou, Anna Currey, Thierry Declerck, Qianqian Dong, Kevin Duh, Yannick Estève, Marcello Federico, Souhir Gahbiche, Barry Haddow, Benjamin Hsu, Phu Mon Htut, Hirofumi Inaguma, Dávid Javorský, John Judge, Yasumasa Kano, Tom Ko, Rishu Kumar, Pengwei Li, Xutai Ma, Prashant Mathur, Evgeny Matusov, Paul McNamee, John P. McCrae, Kenton Murray, Maria Nadejde, Satoshi Nakamura, Matteo Negri, Ha Nguyen, Jan Niehues, Xing Niu, Atul Kr. Ojha, John E. Ortega, Proyag Pal, Juan Pino, Lonneke van der Plas, Peter Polák, Elijah Rippeth, Elizabeth Salesky, Jiatong Shi, Matthias Sperber, Sebastian Stüker, Katsuhito Sudoh, Yun Tang, Brian Thompson, Kevin Tran, Marco Turchi, Alex Waibel, Mingxuan Wang, Shinji Watanabe, and Rodolfo Zevallos. OF THE IWSLT 2023 EVALUATION CAMPAIGN. In *Proceedings of the 20th International Conference on Spoken Language Translation (IWSLT 2023)*, pages 1–61, Toronto, Canada (in-person and online), July 2023. Association for Computational Linguistics. URL <https://aclanthology.org/2023.iwslt-1.1>.

[3] Antonios Anastasopoulos and David Chiang. Tied multitask learning for neural speech translation. In *Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long Papers)*, pages 82–91, New Orleans, Louisiana, June 2018. Association for Computational Linguistics. . URL <https://aclanthology.org/N18-1008>.

[4] Pierre Andrews, Guillaume Wenzek, Kevin Heffernan, Onur Çelebi, Anna Sun, Ammar Kamran, Yingzhe Guo, Alexandre Mourachko, Holger Schwenk, and Angela Fan. stopes - modular machine translation pipelines. In *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, pages 258–265, Abu Dhabi, UAE, December 2022. Association for Computational Linguistics. URL <https://aclanthology.org/2022.emnlp-demos.26>.

[5] Rohan Anil, Andrew M. Dai, Orhan Firat, Melvin Johnson, Dmitry Lepikhin, Alexandre Passos, Siamak Shakeri, Emanuel Taropa, Paige Bailey, Zhifeng Chen, Eric Chu, Jonathan H. Clark, Laurent El Shafey, Yanping Huang, Kathy Meier-Hellstern, Gaurav Mishra, Erica Moreira, Mark Omernick, Kevin Robinson, Sebastian Ruder, Yi Tay, Kefan Xiao, Yuanzhong Xu, Yujing Zhang, Gustavo Hernandez Abrego, Junwhan Ahn, Jacob Austin, Paul Barham, Jan Botha, James Bradbury, Siddhartha Brahma, Kevin Brooks, Michele Catasta, Yong Cheng, Colin Cherry, Christopher A. Choquette-Choo, Aakanksha Chowdhery, Clément Crepy, Shachi Dave, Mostafa Dehghani, Sunipa Dev, Jacob Devlin, Mark Díaz, Nan Du, Ethan Dyer, Vlad Feinberg, Fangxiaoyu Feng, Vlad Fienber, Markus Freitag, Xavier Garcia, Sebastian Gehrmann, Lucas Gonzalez, Guy Gur-Ari, Steven Hand, Hadi Hashemi, Le Hou, Joshua Howland, Andrea Hu, Jeffrey Hui, Jeremy Hurwitz, Michael Isard, Abe Ittycheriah, Matthew Jagielski, Wenhao Jia, Kathleen Kenealy, Maxim Krikun, Sneha Kudugunta, Chang Lan, Katherine Lee, Benjamin Lee, Eric Li, Music Li, Wei Li, YaGuang Li, Jian Li, Hyeontaek Lim, Hanzhao Lin, Zhongtao Liu, Frederick Liu, Marcello Maggioni, Aroma Mahendru, Joshua Maynez, Vedant Misra, Maysam Moussalem, Zachary Nado, John Nham, Eric Ni, Andrew Nystrom, Alicia Parrish, Marie Pellat, Martin Polacek, Alex Polozov, Reiner Pope, Siyuan Qiao, Emily Reif, Bryan Richter, Parker Riley, Alex Castro Ros, Aurko Roy, Brennan Saeta, Rajkumar Samuel, Renee Shelby, Ambrose Slone, Daniel Smilkov, David R. So, Daniel Sohn, Simon Tokumine, Dasha Valter, Vijay Vasudevan, Kiran Vodrahalli, Xuezhi Wang, Pidong Wang, Zirui Wang, Tao Wang, John Wieting, Yuhuai Wu, Kelvin Xu, Yunhan Xu, Linting Xue, Pengcheng Yin, Jiahui Yu, Qiao Zhang, Steven Zheng, Ce Zheng, Weikang Zhou, Denny Zhou, Slav Petrov, and Yonghui Wu. Palm 2 technical report, 2023.

[6] Ebrahim Ansari, Amittai Axelrod, Nguyen Bach, Ondřej Bojar, Roldano Cattoni, Fahim Dalvi, Nadir Durrani, Marcello Federico, Christian Federmann, Jiatao Gu, Fei Huang, Kevin Knight, Xutai Ma, Ajay Nagesh, Matteo Negri, Jan Niehues, Juan Pino, Elizabeth Salesky, Xing Shi, Sebastian Stüker, Marco Turchi, Alexander Waibel, and Changhan Wang. OF THE IWSLT 2020 EVALUATION CAMPAIGN. In *Proceedings of the 17th International Conference on Spoken Language Translation*, pages 1–34, Online, July 2020. Association for Computational Linguistics. . URL <https://aclanthology.org/2020.iwslt-1.1>.

[7] Mohamed Anwar, Bowen Shi, Vedanuj Goswami, Wei-Ning Hsu, Juan Pino, and Changhan Wang. Muavic: A multilingual audio-visual corpus for robust speech recognition and robust speech-to-text translation. *arXiv preprint arXiv:2303.00628*, 2023.

[8] Mikel Artetxe and Holger Schwenk. Margin-based parallel corpus mining with multilingual sentence embeddings. In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, pages 3197–3203, Florence, Italy, July 2019. Association for Computational Linguistics. . URL <https://aclanthology.org/P19-1309>.

[9] Mikel Artetxe and Holger Schwenk. Massively multilingual sentence embeddings for zero-shot cross-lingual transfer and beyond. *Transactions of the Association for Computational Linguistics*, 7: 597–610, 2019. . URL <https://aclanthology.org/Q19-1038>.

[10] Arun Babu, Changhan Wang, Andros Tjandra, Kushal Lakhotia, Qiantong Xu, Naman Goyal, Kritika Singh, Patrick von Platen, Yatharth Saraf, Juan Pino, Alexei Baevski, Alexis Conneau, and Michael Auli. . In *Proc. Interspeech 2022*, pages 2278–2282, 2022. .

[11] Alexei Baevski, Yuhao Zhou, Abdelrahman Mohamed, and Michael Auli. wav2vec 2.0: A framework for self-supervised learning of speech representations. In H. Larochelle, M. Ranzato, R. Hadsell, M.F. Balcan, and H. Lin, editors, *Advances in Neural Information Processing Systems*, volume 33, pages 12449–12460. Curran Associates, Inc., 2020. URL <https://proceedings.neurips.cc/paper_files/paper/2020/file/92d1e1eb1cd6f9fba3227870bb6d7f07-Paper.pdf>.

[12] Alexei Baevski, Wei-Ning Hsu, Qiantong Xu, Arun Babu, Jiatao Gu, and Michael Auli. data2vec: A general framework for self-supervised learning in speech, vision and language, 2022. URL <https://arxiv.org/abs/2202.03555>.

[13] Parnia Bahar, Tobias Bieschke, and Hermann Ney. A comparative study on end-to-end speech to text translation. *2019 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)*, pages 792–799, 2019. URL <https://api.semanticscholar.org/CorpusID:204791999>.

[14] Ankur Bapna, Colin Cherry, Yu Zhang, Ye Jia, Melvin Johnson, Yong Cheng, Simran Khanuja, Jason Riesa, and Alexis Conneau. mslam: Massively multilingual joint pre-training for speech and text. *arXiv preprint arXiv:2202.01374*, 2022.

[15] Aishwarya Belekar, Shivani Sunka, Neha Bhawar, and Sudhir Bagade. Voice based e-mail for the visually impaired. *International Journal of Computer Applications*, 175 (16): 8–12, 2020.

[16] Emily M Bender, Timnit Gebru, Angelina McMillan-Major, and Margaret Mitchell. On the dangers of stochastic parrots: Can language models be too big? In *Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency*, pages 610–623, 2021.

[17] Luisa Bentivogli, Beatrice Savoldi, Matteo Negri, Mattia A. Di Gangi, Roldano Cattoni, and Marco Turchi. Gender in danger? evaluating speech translation technology on the MuST-SHE corpus. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pages 6923–6933, Online, July 2020. Association for Computational Linguistics. . URL <https://aclanthology.org/2020.acl-main.619>.

[18] Alexandre Berard, Olivier Pietquin, Christophe Servan, and Laurent Besacier. Listen and translate: A proof of concept for end-to-end speech-to-text translation. In *NeurIPS Workshop on End-to-end Learning for Speech and Audio Processing.*, 2016.

[19] Alexandre Bérard, Laurent Besacier, Ali Can Kocabiyikoglu, and Olivier Pietquin. End-to-end automatic speech translation of audiobooks. In *2018 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pages 6224–6228. IEEE, 2018.

[20] Zalán Borsos, Raphaël Marinier, Damien Vincent, Eugene Kharitonov, Olivier Pietquin, Matt Sharifi, Dominik Roblek, Olivier Teboul, David Grangier, Marco Tagliasacchi, and Neil Zeghidour. Audiolm: A language modeling approach to audio generation. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 31: 2523–2533, 2023. .

[21] Weicheng Cai, Danwei Cai, Shen Huang, and Ming Li. Utterance-level end-to-end language identification using attention-based cnn-blstm. In *ICASSP 2019-2019 IEEE international conference on acoustics, speech and signal processing (ICASSP)*, pages 5991–5995. IEEE, 2019.

[22] Rich Caruana. Multitask learning. *Machine learning*, 28: 41–75, 1997.

[23] Edresson Casanova, Julian Weber, Christopher D Shulby, Arnaldo Candido Junior, Eren Gölge, and Moacir A Ponti. Yourtts: Towards zero-shot multi-speaker tts and zero-shot voice conversion for everyone. In *International Conference on Machine Learning*, pages 2709–2720. PMLR, 2022.

[24] William Chan, Navdeep Jaitly, Quoc Le, and Oriol Vinyals. Listen, attend and spell: A neural network for large vocabulary conversational speech recognition. In *2016 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pages 4960–4964, 2016. .

[25] Mingda Chen, Paul-Ambroise Duquenne, Pierre Andrews, Justine Kao, Alexandre Mourachko, Holger Schwenk, and Marta R. Costa-jussà. : A text-free speech-to-speech translation evaluation metric. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 9064–9079, Toronto, Canada, July 2023. Association for Computational Linguistics. URL <https://aclanthology.org/2023.acl-long.504>.

[26] Mingda Chen, Kevin Heffernan, Onur Çelebi, Alexandre Mourachko, and Holger Schwenk. xSIM++: An improved proxy to bitext mining performance for low-resource languages. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, pages 101–109, Toronto, Canada, July 2023. Association for Computational Linguistics. . URL <https://aclanthology.org/2023.acl-short.10>.

[27] Peng-Jen Chen, Kevin Tran, Yilin Yang, Jingfei Du, Justine Kao, Yu-An Chung, Paden Tomasello, Paul-Ambroise Duquenne, Holger Schwenk, Hongyu Gong, Hirofumi Inaguma, Sravya Popuri, Changhan Wang, Juan Pino, Wei-Ning Hsu, and Ann Lee. Speech-to-speech translation for a real-world unwritten language. In *Findings of the Association for Computational Linguistics: ACL 2023*, pages 4969–4983, Toronto, Canada, July 2023. Association for Computational Linguistics. URL <https://aclanthology.org/2023.findings-acl.307>.

[28] Yen-Chun Chen, Linjie Li, Licheng Yu, Ahmed El Kholy, Faisal Ahmed, Zhe Gan, Yu Cheng, and Jingjing Liu. Uniter: Universal image-text representation learning. In *European conference on computer vision*, pages 104–120. Springer, 2020.

[29] Zhehuai Chen, Yu Zhang, Andrew Rosenberg, Bhuvana Ramabhadran, Pedro J. Moreno, Ankur Bapna, and Heiga Zen. Maestro: Matched speech text representations through modality matching. In *Interspeech*, 2022. URL <https://api.semanticscholar.org/CorpusID:248006130>.

[30] Yong Cheng, Yu Zhang, Melvin Johnson, Wolfgang Macherey, and Ankur Bapna. u$^2$SLAM: Multitask, multilingual speech and language models. In Andreas Krause, Emma Brunskill, Kyunghyun Cho, Barbara Engelhardt, Sivan Sabato, and Jonathan Scarlett, editors, *Proceedings of the 40th International Conference on Machine Learning*, volume 202 of *Proceedings of Machine Learning Research*, pages 5504–5520. PMLR, 23–29 Jul 2023. URL <https://proceedings.mlr.press/v202/cheng23e.html>.

[31] Yuh-show Cheng, Elaine K Horwitz, and Diane L Schallert. Language anxiety: Differentiating writing and speaking components. *Language learning*, 49 (3): 417–446, 1999.

[32] Chung-Cheng Chiu, James Qin, Yu Zhang, Jiahui Yu, and Yonghui Wu. Self-supervised learning with random-projection quantizer for speech recognition. In *International Conference on Machine Learning*, pages 3915–3924. PMLR, 2022.

[33] Prafulla Kumar Choubey, Anna Currey, Prashant Mathur, and Georgiana Dinu. : Gender-filtered self-training for more accurate gender in translation. In *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing*, pages 1640–1654, Online and Punta Cana, Dominican Republic, November 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.emnlp-main.123>.

[34] Yu-An Chung, Yu Zhang, Wei Han, Chung-Cheng Chiu, James Qin, Ruoming Pang, and Yonghui Wu. w2v-bert: Combining contrastive learning and masked language modeling for self-supervised speech pre-training. In *2021 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)*, pages 244–250, 2021. .

[35] Alexis Conneau, Min Ma, Simran Khanuja, Yu Zhang, Vera Axelrod, Siddharth Dalmia, Jason Riesa, Clara Rivera, and Ankur Bapna. Fleurs: Few-shot learning evaluation of universal representations of speech. *arXiv preprint arXiv:2205.12446*, 2022. URL <https://arxiv.org/abs/2205.12446>.

[36] Marta Costa-jussà, Christine Basta, Oriol Domingo, and André Rubungo. Occgen: Selection of real-world multilingual parallel data balanced in gender within occupations. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh, editors, *Advances in Neural Information Processing Systems*, volume 35, pages 1445–1457. Curran Associates, Inc., 2022. URL <https://proceedings.neurips.cc/paper_files/paper/2022/file/09933f07ae2ccbca7212bb4e43de8db0-Paper-Datasets_and_Benchmarks.pdf>.

[37] Marta R. Costa-jussà, Christine Basta, and Gerard I. Gállego. Evaluating gender bias in speech translation. In *Proceedings of the Thirteenth Language Resources and Evaluation Conference*, pages 2141–2147, Marseille, France, June 2022. European Language Resources Association. URL <https://aclanthology.org/2022.lrec-1.230>.

[38] Marta R Costa-jussà, Pierre Andrews, Eric Smith, Prangthip Hansanti, Christophe Ropers, Elahe Kalbassi, Cynthia Gao, Daniel Licht, and Carleigh Wood. Multilingual holistic bias: Extending descriptors and patterns to unveil demographic biases in languages at scale. *arXiv preprint arXiv:2305.13198*, 2023.

[39] Marta R. Costa-jussà, Carlos Escolano, Christine Basta, Javier Ferrando, Roser Batlle, and Ksenia Kharitonova. Interpreting gender bias in neural machine translation: Multilingual architecture matters. *Proceedings of the AAAI Conference on Artificial Intelligence*, 36 (11): 11855–11863, Jun. 2022. . URL <https://ojs.aaai.org/index.php/AAAI/article/view/21442>.

[40] Marta R. Costa-jussà, Eric Smith, Christophe Ropers, Daniel Licht, Jean Maillard, Javier Ferrando, and Carlos Escolano. Toxicity in multilingual machine translation at scale, 2023.

[41] M.R. Costa-jussà. An analysis of gender bias studies in natural language processing. *Nature Machine Intelligence*, pages 495––496, 2019. .

[42] Siddharth Dalmia, Brian Yan, Vikas Raunak, Florian Metze, and Shinji Watanabe. Searchable hidden intermediates for end-to-end models of decomposable sequence tasks. In *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pages 1882–1896, Online, June 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.naacl-main.151>.

[43] Alexandre D’efossez, Jade Copet, Gabriel Synnaeve, and Yossi Adi. High fidelity neural audio compression. *ArXiv*, abs/2210.13438, 2022. URL <https://api.semanticscholar.org/CorpusID:253097788>.

[44] Najim Dehak, Pedro A Torres-Carrasquillo, Douglas Reynolds, and Reda Dehak. Language recognition via i-vectors and dimensionality reduction. In *Twelfth annual conference of the international speech communication association*, 2011.

[45] Brecht Desplanques, Jenthe Thienpondt, and Kris Demuynck. emphasized channel attention, propagation and aggregation in TDNN based speaker verification. In Helen Meng, Bo Xu, and Thomas Fang Zheng, editors, *Interspeech 2020, 21st Annual Conference of the International Speech Communication Association, Virtual Event, Shanghai, China, 25-29 October 2020*, pages 3830–3834. ISCA, 2020. . URL <https://doi.org/10.21437/Interspeech.2020-2650>.

[46] Pranav Dheram, Murugesan Ramakrishnan, Anirudh Raju, I-Fan Chen, Brian King, Katherine Powell, Melissa Saboowala, Karan Shetty, and Andreas Stolcke. Toward fairness in speech recognition: Discovery and mitigation of performance disparities. *arXiv preprint arXiv:2207.11345*, 2022.

[47] Mattia A. Di Gangi, Roldano Cattoni, Luisa Bentivogli, Matteo Negri, and Marco Turchi. uST-C: a Multilingual Speech Translation Corpus. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, pages 2012–2017, Minneapolis, Minnesota, June 2019. Association for Computational Linguistics. . URL <https://aclanthology.org/N19-1202>.

[48] Paul-Ambroise Duquenne, Hongyu Gong, and Holger Schwenk. Multimodal and multilingual embeddings for large-scale speech mining. In M. Ranzato, A. Beygelzimer, Y. Dauphin, P.S. Liang, and J. Wortman Vaughan, editors, *Advances in Neural Information Processing Systems*, volume 34, pages 15748–15761. Curran Associates, Inc., 2021. URL <https://proceedings.neurips.cc/paper_files/paper/2021/file/8466f9ace6a9acbe71f75762ffc890f1-Paper.pdf>.

[49] Paul-Ambroise Duquenne, Hongyu Gong, Benoı̂t Sagot, and Holger Schwenk. -modules: Translation modules for zero-shot cross-modal machine translation. In *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing*, pages 5794–5806, Abu Dhabi, United Arab Emirates, December 2022. Association for Computational Linguistics. . URL <https://aclanthology.org/2022.emnlp-main.391>.

[50] Paul-Ambroise Duquenne, Hongyu Gong, Ning Dong, Jingfei Du, Ann Lee, Vedanuj Goswami, Changhan Wang, Juan Pino, Benoı̂t Sagot, and Holger Schwenk. peechMatrix: A large-scale mined corpus of multilingual speech-to-speech translations. In *ACL (long paper)*, pages 16251–16269, 2023. URL <https://aclanthology.org/2023.acl-long.899>.

[51] Paul-Ambroise Duquenne, Holger Schwenk, and Benoit Sagot. sentence-level multimodal and language-agnostic representations, 2023. URL <https://arxiv.org/abs/2308.11466>.

[52] Paul-Ambroise Duquenne, Holger Schwenk, and Benoît Sagot. Modular speech-to-text translation for zero-shot cross-modal transfer. In *Interspeech*, 2023.

[53] Peter Elbow. The shifting relationships between speech and writing. *College composition and communication*, 36 (3): 283–303, 1985.

[54] Angela Fan, Shruti Bhosale, Holger Schwenk, Zhiyi Ma, Ahmed El-Kishky, Siddharth Goyal, Mandeep Baines, Onur Celebi, Guillaume Wenzek, Vishrav Chaudhary, Naman Goyal, Tom Birch, Vitaliy Liptchinsky, Sergey Edunov, Edouard Grave, Michael Auli, and Armand Joulin. Beyond english-centric multilingual machine translation. *The Journal of Machine Learning Research*, 2020.

[55] Fangxiaoyu Feng, Yinfei Yang, Daniel Cer, Naveen Arivazhagan, and Wei Wang. Language-agnostic BERT sentence embedding. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 878–891, Dublin, Ireland, May 2022. Association for Computational Linguistics. . URL <https://aclanthology.org/2022.acl-long.62>.

[56] Sarith Fernando, Vidhyasaharan Sethu, Eliathamby Ambikairajah, and Julien Epps. Bidirectional modelling for short duration language identification. In *Interspeech*, pages 2809–2813, 2017.

[57] Tsu-Jui Fu, Linjie Li, Zhe Gan, Kevin Lin, William Yang Wang, Lijuan Wang, and Zicheng Liu. Violet: End-to-end video-language transformers with masked visual-token modeling. *arXiv preprint arXiv:2111.12681*, 2021.

[58] Philip Gage. A new algorithm for data compression. *C Users Journal*, 12 (2): 23–38, 1994.

[59] Marco Gaido, Matteo Negri, Mauro Cettolo, and Marco Turchi. Beyond voice activity detection: Hybrid audio segmentation for direct speech translation. In Mourad Abbas and Abed Alhakim Freihat, editors, *4th International Conference on Natural Language and Speech Processing, Trento, Italy, November 12-13, 2021*, pages 87–94. Association for Computational Linguistics, 2021. URL <https://aclanthology.org/2021.icnlsp-1.7>.

[60] Gerard I. Gállego, Ioannis Tsiamas, Carlos Escolano, José A. R. Fonollosa, and Marta R. Costa-jussà. End-to-end speech translation with pre-trained models and adapters: UPC at IWSLT 2021. In Marcello Federico, Alex Waibel, Marta R. Costa-jussà, Jan Niehues, Sebastian Stüker, and Elizabeth Salesky, editors, *Proceedings of the 18th International Conference on Spoken Language Translation, IWSLT 2021, Bangkok, Thailand (online), August 5-6, 2021*, pages 110–119. Association for Computational Linguistics, 2021. . URL <https://doi.org/10.18653/v1/2021.iwslt-1.11>.

[61] Zhe Gan, Yen-Chun Chen, Linjie Li, Chen Zhu, Yu Cheng, and Jingjing Liu. Large-scale adversarial training for vision-and-language representation learning. *Advances in Neural Information Processing Systems*, 33: 6616–6628, 2020.

[62] Mattia Antonino Di Gangi, Matteo Negri, and Marco Turchi. One-to-many multilingual end-to-end speech translation. *2019 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)*, pages 585–592, 2019. URL <https://api.semanticscholar.org/CorpusID:203905407>.

[63] GBD 2019 Blindness and Vision Impairment Collaborators. Trends in prevalence of blindness and distance and near vision impairment over 30 years: an analysis for the global burden of disease study. *The Lancet global health*, 9 (2): e130–e143, 2021.

[64] Javier García Gilabert, Carlos Escolano, and Marta R. Costa-Jussà. Resetox: Re-learning attention weights for toxicity mitigation in machine translation, 2023.

[65] Hongyu Gong, Ning Dong, Sravya Popuri, Vedanuj Goswami, Ann Lee, and Juan Pino. Multilingual speech-to-speech translation into multiple target languages. *arXiv preprint arXiv:2307.08655*, 2023.

[66] Naman Goyal, Cynthia Gao, Vishrav Chaudhary, Peng-Jen Chen, Guillaume Wenzek, Da Ju, Sanjana Krishnan, Marc’Aurelio Ranzato, Francisco Guzmán, and Angela Fan. The Flores-101 evaluation benchmark for low-resource and multilingual machine translation. *Transactions of the Association for Computational Linguistics*, 10: 522–538, 2022. . URL <https://aclanthology.org/2022.tacl-1.30>.

[67] Yvette Graham, Timothy Baldwin, Alistair Moffat, and Justin Zobel. Continuous measurement scales in human evaluation of machine translation. In *Proceedings of the 7th Linguistic Annotation Workshop and Interoperability with Discourse*, pages 33–41, Sofia, Bulgaria, August 2013. Association for Computational Linguistics. URL <https://aclanthology.org/W13-2305>.

[68] Anmol Gulati, James Qin, Chung-Cheng Chiu, Niki Parmar, Yu Zhang, Jiahui Yu, Wei Han, Shibo Wang, Zhengdong Zhang, Yonghui Wu, and Ruoming Pang. . In *Proc. Interspeech 2020*, pages 5036–5040, 2020. .

[69] Harald Hammarström, Robert Forkel, Martin Haspelmath, and Sebastian Bank. Glottolog database 4.6, 2022.

[70] Caner Hazirbas, Joanna Bitton, Brian Dolhansky, Jacqueline Pan, Albert Gordo, and Cristian Canton Ferrer. Casual conversations: A dataset for measuring fairness in ai. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 2289–2293, 2021.

[71] Kevin Heffernan, Onur Çelebi, and Holger Schwenk. Bitext mining using distilled sentence representations for low-resource languages. In *Findings of the Association for Computational Linguistics: EMNLP 2022*, pages 2101–2112, Abu Dhabi, United Arab Emirates, December 2022. Association for Computational Linguistics. . URL <https://aclanthology.org/2022.findings-emnlp.154>.

[72] Judith Holler and Stephen C Levinson. Multimodal language processing in human communication. *Trends in Cognitive Sciences*, 23 (8): 639–652, 2019.

[73] Wei-Ning Hsu, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan Salakhutdinov, and Abdelrahman Mohamed. Hubert: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 29: 3451–3460, 2021.

[74] Ke Hu, Tara N. Sainath, Ruoming Pang, and Rohit Prabhavalkar. Deliberation model based two-pass end-to-end speech recognition. In *ICASSP 2020 - 2020 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pages 7799–7803, 2020. .

[75] Hirofumi Inaguma, Kevin Duh, Tatsuya Kawahara, and Shinji Watanabe. Multilingual end-to-end speech translation. In *2019 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)*, pages 570–577. IEEE, 2019.

[76] Hirofumi Inaguma, Sravya Popuri, Ilia Kulikov, Peng-Jen Chen, Changhan Wang, Yu-An Chung, Yun Tang, Ann Lee, Shinji Watanabe, and Juan Pino. nitY: Two-pass direct speech-to-speech translation with discrete units. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 15655–15680, Toronto, Canada, July 2023. Association for Computational Linguistics. URL <https://aclanthology.org/2023.acl-long.872>.

[77] Javier Iranzo-Sánchez, Joan Albert Silvestre-Cerda, Javier Jorge, Nahuel Roselló, Adria Giménez, Albert Sanchis, Jorge Civera, and Alfons Juan. Europarl-st: A multilingual corpus for speech translation of parliamentary debates. In *ICASSP 2020-2020 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pages 8229–8233. IEEE, 2020.

[78] Javier Iranzo-Sánchez, Jorge Civera, and Alfons Juan. From simultaneous to streaming machine translation by leveraging streaming history. *arXiv preprint arXiv:2203.02459*, 2022.

[79] Anastasia Iskhakova, Daniyar Wolf, and Roman Meshcheryakov. Automated destructive behavior state detection on the 1d cnn-based voice analysis. In *Speech and Computer: 22nd International Conference, SPECOM 2020, St. Petersburg, Russia, October 7–9, 2020, Proceedings*, page 184–193, Berlin, Heidelberg, 2020. Springer-Verlag. ISBN 978-3-030-60275-8. . URL <https://doi.org/10.1007/978-3-030-60276-5_19>.

[80] Ye Jia, Melvin Johnson, Wolfgang Macherey, Ron J Weiss, Yuan Cao, Chung-Cheng Chiu, Naveen Ari, Stella Laurenzo, and Yonghui Wu. Leveraging weakly supervised data to improve end-to-end speech-to-text translation. In *ICASSP 2019-2019 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pages 7180–7184. IEEE, 2019.

[81] Ye Jia, Ron J. Weiss, Fadi Biadsy, Wolfgang Macherey, Melvin Johnson, Zhifeng Chen, and Yonghui Wu. . In *Proc. Interspeech 2019*, pages 1123–1127, 2019. .

[82] Ye Jia, Michelle Tadmor Ramanovich, Tal Remez, and Roi Pomerantz. Translatotron 2: High-quality direct speech-to-speech translation with voice preservation. In Kamalika Chaudhuri, Stefanie Jegelka, Le Song, Csaba Szepesvari, Gang Niu, and Sivan Sabato, editors, *Proceedings of the 39th International Conference on Machine Learning*, volume 162 of *Proceedings of Machine Learning Research*, pages 10120–10134. PMLR, 17–23 Jul 2022. URL <https://proceedings.mlr.press/v162/jia22b.html>.

[83] Ye Jia, Michelle Tadmor Ramanovich, Quan Wang, and Heiga Zen. corpus and massively multilingual speech-to-speech translation. In *Proceedings of the Thirteenth Language Resources and Evaluation Conference*, pages 6691–6703, Marseille, France, June 2022. European Language Resources Association. URL <https://aclanthology.org/2022.lrec-1.720>.

[84] Jeff Johnson, Matthijs Douze, and Hervé Jégou. Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data*, 7 (3): 535–547, 2019.

[85] Youngjoo Jung and Bora Kim. Coexistence of multiple writing systems: Classifying digraphia in post-socialist countries. *Journal of Eurasian Studies*, page 18793665231188380, 2023.

[86] Sameer Khurana, Antoine Laurent, and James Glass. Samu-xlsr: Semantically-aligned multimodal utterance-level cross-lingual speech representation. *arXiv preprint arXiv:2205.08180*, 2022.

[87] Svetlana Kiritchenko, Isar Nejadgholi, and Kathleen C Fraser. Confronting abusive language online: A survey from the ethical and human rights perspective. *Journal of Artificial Intelligence Research*, 71: 431–478, 2021.

[88] Tom Kocmi, Rachel Bawden, OndÅ™ej Bojar, Anton Dvorkovich, Christian Federmann, Mark Fishel, Thamme Gowda, Yvette Graham, Roman Grundkiewicz, Barry Haddow, Rebecca Knowles, Philipp Koehn, Christof Monz, Makoto Morishita, Masaaki Nagata, Toshiaki Nakazawa, Michal NovÃ¡k, Martin Popel, Maja PopoviÄ‡, and Mariya Shmatova. Findings of the 2022 conference on machine translation (wmt22). In *Proceedings of the Seventh Conference on Machine Translation*, pages 1–45, Abu Dhabi, December 2022. Association for Computational Linguistics. URL <https://aclanthology.org/2022.wmt-1.1>.

[89] Philipp Koehn. uroparl: A parallel corpus for statistical machine translation. In *Proceedings of Machine Translation Summit X: Papers*, pages 79–86, Phuket, Thailand, September 13-15 2005. URL <https://aclanthology.org/2005.mtsummit-papers.11>.

[90] Allison Koenecke, Andrew Nam, Emily Lake, Joe Nudell, Minnie Quartey, Zion Mengesha, Connor Toups, John R Rickford, Dan Jurafsky, and Sharad Goel. Racial disparities in automated speech recognition. *Proceedings of the National Academy of Sciences*, 117 (14): 7684–7689, 2020.

[91] Jungil Kong, Jaehyeon Kim, and Jaekyoung Bae. Hifi-gan: Generative adversarial networks for efficient and high fidelity speech synthesis. *Advances in Neural Information Processing Systems*, 33: 17022–17033, 2020.

[92] Robert Kraut, Jolene Galegher, Robert Fish, and Barbara Chalfonte. Task requirements and media choice in collaborative writing. *Human–Computer Interaction*, 7 (4): 375–407, 1992.

[93] Taku Kudo and John Richardson. entencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, pages 66–71, Brussels, Belgium, November 2018. Association for Computational Linguistics. . URL <https://aclanthology.org/D18-2012>.

[94] Amit Kumar and Nicholas Epley. It’s surprisingly nice to hear you: Misunderstanding the impact of communication media can lead to suboptimal choices of how to connect with others. *Journal of Experimental Psychology: General*, 150 (3): 595, 2021.

[95] Ravi Kumar Vuddagiri, Krishna Gurugubelli, Priyam Jain, Hari Krishna Vydana, and Anil Kumar Vuppala. . In *Proc. 6th Workshop on Spoken Language Technologies for Under-Resourced Languages (SLTU 2018)*, pages 56–60, 2018. .

[96] Kushal Lakhotia, Eugene Kharitonov, Wei-Ning Hsu, Yossi Adi, Adam Polyak, Benjamin Bolte, Tu-Anh Nguyen, Jade Copet, Alexei Baevski, Abdelrahman Mohamed, and Emmanuel Dupoux. On generative spoken language modeling from raw audio. *Transactions of the Association for Computational Linguistics*, 9: 1336–1354, 2021. . URL <https://aclanthology.org/2021.tacl-1.79>.

[97] Alon Lavie, Alexander H. Waibel, Lori S. Levin, Michael Finke, Donna Gates, Marsal Gavaldà, Torsten Zeppenfeld, and Puming Zhan. Janus-iii: speech-to-speech translation in multiple languages. *1997 IEEE International Conference on Acoustics, Speech, and Signal Processing*, 1: 99–102 vol.1, 1997.

[98] Ann Lee, Peng-Jen Chen, Changhan Wang, Jiatao Gu, Sravya Popuri, Xutai Ma, Adam Polyak, Yossi Adi, Qing He, Yun Tang, Juan Pino, and Wei-Ning Hsu. Direct speech-to-speech translation with discrete units. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 3327–3339, Dublin, Ireland, May 2022. Association for Computational Linguistics. . URL <https://aclanthology.org/2022.acl-long.235>.

[99] Ann Lee, Hongyu Gong, Paul-Ambroise Duquenne, Holger Schwenk, Peng-Jen Chen, Changhan Wang, Sravya Popuri, Yossi Adi, Juan Pino, Jiatao Gu, and Wei-Ning Hsu. Textless speech-to-speech translation on real data. In *Proceedings of the 2022 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pages 860–872, Seattle, United States, July 2022. Association for Computational Linguistics. . URL <https://aclanthology.org/2022.naacl-main.63>.

[100] Sangmin-Michelle Lee. The effectiveness of machine translation in foreign language education: a systematic review and meta-analysis. *Computer Assisted Language Learning*, 36 (1-2): 103–125, 2023.

[101] Shahar Levy, Koren Lazar, and Gabriel Stanovsky. Collecting a large-scale gender bias dataset for coreference resolution and machine translation. In *Findings of the Association for Computational Linguistics: EMNLP 2021*, pages 2470–2480, Punta Cana, Dominican Republic, November 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.findings-emnlp.211>.

[102] M. Paul Lewis, editor. *Ethnologue: Languages of the World*. SIL International, Dallas, TX, USA, sixteenth edition, 2009.

[103] Xian Li, Changhan Wang, Yun Tang, Chau Tran, Yuqing Tang, Juan Pino, Alexei Baevski, Alexis Conneau, and Michael Auli. Multilingual speech translation from efficient finetuning of pretrained models. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pages 827–838, Online, August 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.acl-long.68>.

[104] Xian Li, Changhan Wang, Yun Tang, Chau Tran, Yuqing Tang, Juan Pino, Alexei Baevski, Alexis Conneau, and Michael Auli. Multilingual speech translation from efficient finetuning of pretrained models. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pages 827–838, Online, August 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.acl-long.68>.

[105] Alvin M Liberman. The relation of speech to reading and writing. In *Advances in psychology*, volume 94, pages 167–178. Elsevier, 1992.

[106] Daniel Licht, Cynthia Gao, Janice Lam, Francisco Guzman, Mona Diab, and Philipp Koehn. Consistent human evaluation of machine translation across language pairs. In *Proceedings of the 15th biennial conference of the Association for Machine Translation in the Americas (Volume 1: Research Track)*, pages 309–321, Orlando, USA, September 2022. Association for Machine Translation in the Americas. URL <https://aclanthology.org/2022.amta-research.24>.

[107] Chunxi Liu, Michael Picheny, Leda Sarı, Pooja Chitkara, Alex Xiao, Xiaohui Zhang, Mark Chou, Andres Alvarado, Caner Hazirbas, and Yatharth Saraf. Towards measuring fairness in speech recognition: Casual conversations dataset transcriptions. In *ICASSP 2022-2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pages 6162–6166. IEEE, 2022.

[108] Shikun Liu, Edward Johns, and Andrew J Davison. End-to-end multi-task learning with attention. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 1871–1880, 2019.

[109] Ignacio Lopez-Moreno, Javier Gonzalez-Dominguez, Oldrich Plchot, David Martinez, Joaquin Gonzalez-Rodriguez, and Pedro Moreno. Automatic language identification using deep neural networks. In *2014 IEEE international conference on acoustics, speech and signal processing (ICASSP)*, pages 5337–5341. IEEE, 2014.

[110] Alicia Lozano-Diez, Ruben Zazo-Candil, Javier Gonzalez-Dominguez, Doroteo T Toledano, and Joaquin Gonzalez-Rodriguez. An end-to-end approach to language identification in short utterances using convolutional neural networks. In *Sixteenth Annual Conference of the International Speech Communication Association*, 2015.

[111] Qingsong Ma, Johnny Wei, Ondřej Bojar, and Yvette Graham. Results of the WMT19 metrics shared task: Segment-level and strong MT systems pose big challenges. In *Proceedings of the Fourth Conference on Machine Translation (Volume 2: Shared Task Papers, Day 1)*, pages 62–90, Florence, Italy, August 2019. Association for Computational Linguistics. . URL <https://aclanthology.org/W19-5302>.

[112] Kevis-Kokitsi Maninis, Ilija Radosavovic, and Iasonas Kokkinos. Attentive single-tasking of multiple tasks. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 1851–1860, 2019.

[113] Katerina Markelova. Illiteracy: “another form of slavery”, Nov 2021. URL <https://en.unesco.org/courier/2021-5/illiteracy-another-form-slavery>.

[114] Xiaoxiao Miao, Ian McLoughlin, and Yonghong Yan. A new time-frequency attention mechanism for tdnn and cnn-lstm-tdnn, with application to language identification. In *Interspeech*, pages 4080–4084, 2019.

[115] Margaret Mitchell, Simone Wu, Andrew Zaldivar, Parker Barnes, Lucy Vasserman, Ben Hutchinson, Elena Spitzer, Inioluwa Deborah Raji, and Timnit Gebru. Model cards for model reporting. In *Proceedings of the Conference on Fairness, Accountability, and Transparency*, FAT\* ’19, page 220–229, New York, NY, USA, 2019. Association for Computing Machinery. ISBN 9781450361255. . URL <https://doi.org/10.1145/3287560.3287596>.

[116] Benjamin Muller, Belen Alastruey, Prangthip Hansanti, Elahe Kalbassi, Christophe Ropers, Eric Smith, Adina Williams, Luke Zettlemoyer, Pierre Andrews, and Marta R. Costa-jussà. Automatic pipeline for gender multilingual data characterisation at scale. *arXiv preprint arXiv:*, 2023.

[117] S. Nakamura, K. Markov, H. Nakaiwa, G. Kikui, H. Kawai, T. Jitsuhiro, Jin-Song Zhang, H. Yamamoto, E. Sumita, and S. Yamamoto. The atr multilingual speech-to-speech translation system. *Trans. Audio, Speech and Lang. Proc.*, 14 (2): 365–376, dec 2006. ISSN 1558-7916. . URL <https://doi.org/10.1109/TSA.2005.860774>.

[118] Mikel K Ngueajio and Gloria Washington. Hey asr system! why aren’t you more inclusive? automatic speech recognition systems’ bias and proposed bias mitigation techniques. a literature review. In *International Conference on Human-Computer Interaction*, pages 421–440. Springer, 2022.

[119] NLLB Team, Marta R. Costa-jussà, James Cross, Onur Çelebi, Maha Elbayad, Kenneth Heafield, Kevin Heffernan, Elahe Kalbassi, Janice Lam, Daniel Licht, Jean Maillard, Anna Sun, Skyler Wang, Guillaume Wenzek, Al Youngblood, Bapi Akula, Loic Barrault, Gabriel Mejia-Gonzalez, Prangthip Hansanti, John Hoffman, Semarley Jarrett, Kaushik Ram Sadagopan, Dirk Rowe, Shannon Spruit, Chau Tran, Pierre Andrews, Necip Fazil Ayan, Shruti Bhosale, Sergey Edunov, Angela Fan, Cynthia Gao, Vedanuj Goswami, Francisco Guzmán, Philipp Koehn, Alexandre Mourachko, Christophe Ropers, Safiyyah Saleem, Holger Schwenk, and Jeff Wang. No language left behind: Scaling human-centered machine translation, 2022. URL <https://arxiv.org/abs/2207.04672>.

[120] Myle Ott, Sergey Edunov, Alexei Baevski, Angela Fan, Sam Gross, Nathan Ng, David Grangier, and Michael Auli. fairseq: A fast, extensible toolkit for sequence modeling. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics (Demonstrations)*, pages 48–53, Minneapolis, Minnesota, June 2019. Association for Computational Linguistics. . URL <https://aclanthology.org/N19-4009>.

[121] Kishore Papineni, Salim Roukos, Todd Ward, and Wei-Jing Zhu. leu: a method for automatic evaluation of machine translation. In *Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics*, pages 311–318, Philadelphia, Pennsylvania, USA, July 2002. Association for Computational Linguistics. . URL <https://aclanthology.org/P02-1040>.

[122] Jonas Pfeiffer, Ivan Vulić, Iryna Gurevych, and Sebastian Ruder. : An Adapter-Based Framework for Multi-Task Cross-Lingual Transfer. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pages 7654–7673, Online, November 2020. Association for Computational Linguistics. . URL <https://aclanthology.org/2020.emnlp-main.617>.

[123] Juan Pino, Qiantong Xu, Xutai Ma, Mohammad Javad Dousti, and Yun Tang. . In *Proc. Interspeech 2020*, pages 1476–1480, 2020. .

[124] Ingo Plag, Christiane Dalton-Puffer, and Harald Baayen. Morphological productivity across speech and writing. *English Language & Linguistics*, 3 (2): 209–228, 1999.

[125] Adam Polyak, Yossi Adi, Jade Copet, Eugene Kharitonov, Kushal Lakhotia, Wei-Ning Hsu, Abdelrahman Mohamed, and Emmanuel Dupoux. . In *Proc. Interspeech 2021*, 2021.

[126] Maja Popović. chrF: character n-gram F-score for automatic MT evaluation. In *Proceedings of the Tenth Workshop on Statistical Machine Translation*, pages 392–395, Lisbon, Portugal, September 2015. Association for Computational Linguistics. . URL <https://aclanthology.org/W15-3049>.

[127] Bilal Porgali, Vı́tor Albiero, Jordan Ryda, Cristian Canton Ferrer, and Caner Hazirbas. The casual conversations v2 dataset. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 10–17, 2023.

[128] Matt Post. A call for clarity in reporting BLEU scores. In *Proceedings of the Third Conference on Machine Translation: Research Papers*, pages 186–191, Belgium, Brussels, October 2018. Association for Computational Linguistics. URL <https://www.aclweb.org/anthology/W18-6319>.

[129] Tomasz Potapczyk and Pawel Przybysz. Srpol’s system for the IWSLT 2020 end-to-end speech translation task. In Marcello Federico, Alex Waibel, Kevin Knight, Satoshi Nakamura, Hermann Ney, Jan Niehues, Sebastian Stüker, Dekai Wu, Joseph Mariani, and François Yvon, editors, *Proceedings of the 17th International Conference on Spoken Language Translation, IWSLT 2020, Online, July 9 - 10, 2020*, pages 89–94. Association for Computational Linguistics, 2020. . URL <https://doi.org/10.18653/v1/2020.iwslt-1.9>.

[130] Tomasz Potapczyk and Pawel Przybysz. s system for the IWSLT 2020 end-to-end speech translation task. In *Proceedings of the 17th International Conference on Spoken Language Translation*, pages 89–94, Online, July 2020. Association for Computational Linguistics. . URL <https://aclanthology.org/2020.iwslt-1.9>.

[131] Vineel Pratap, Andros Tjandra, Bowen Shi, Paden Tomasello, Arun Babu, Sayani Kundu, Ali Elkahky, Zhaoheng Ni, Apoorv Vyas, Maryam Fazel-Zarandi, Alexei Baevski, Yossi Adi, Xiaohui Zhang, Wei-Ning Hsu, Alexis Conneau, and Michael Auli. Scaling speech technology to 1,000+ languages, 2023.

[132] Marcelo Prates, Pedro Avelar, and Luís Lamb. Assessing gender bias in machine translation: a case study with google translate. *Neural Computing and Applications*, 32, 05 2020. .

[133] Rebecca Qian, Candace Ross, Jude Fernandes, Eric Michael Smith, Douwe Kiela, and Adina Williams. Perturbation augmentation for fairer NLP. In *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing*, pages 9496–9521, Abu Dhabi, United Arab Emirates, December 2022. Association for Computational Linguistics. . URL <https://aclanthology.org/2022.emnlp-main.646>.

[134] Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, and Ilya Sutskever. Robust speech recognition via large-scale weak supervision. *arXiv preprint arXiv:2212.04356*, 2022.

[135] Gowtham Ramesh, Sumanth Doddapaneni, Aravinth Bheemaraj, Mayank Jobanputra, Raghavan AK, Ajitesh Sharma, Sujit Sahoo, Harshita Diddee, Mahalakshmi J, Divyanshu Kakwani, Navneet Kumar, Aswin Pradeep, Srihari Nagaraj, Kumar Deepak, Vivek Raghavan, Anoop Kunchukuttan, Pratyush Kumar, and Mitesh Shantadevi Khapr. Samanantar: The largest publicly available parallel corpora collection for 11 indic languages. *TACL*, 10: 145–162, 2022.

[136] Nils Reimers and Iryna Gurevych. Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, pages 3982–3992, Hong Kong, China, November 2019. Association for Computational Linguistics. . URL <https://aclanthology.org/D19-1410>.

[137] Nils Reimers and Iryna Gurevych. Making monolingual sentence embeddings multilingual using knowledge distillation. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pages 4512–4525, Online, November 2020. Association for Computational Linguistics. . URL <https://aclanthology.org/2020.emnlp-main.365>.

[138] Adithya Renduchintala and Adina Williams. Investigating failures of automatic translationin the case of unambiguous gender. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 3454–3469, Dublin, Ireland, May 2022. Association for Computational Linguistics. . URL <https://aclanthology.org/2022.acl-long.243>.

[139] Adithya Renduchintala, Denise Diaz, Kenneth Heafield, Xian Li, and Mona Diab. Gender bias amplification during speed-quality optimization in neural machine translation. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 2: Short Papers)*, pages 99–109, Online, August 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.acl-short.15>.

[140] Paul K. Rubenstein, Chulayuth Asawaroengchai, Duc Dung Nguyen, Ankur Bapna, Zalán Borsos, Félix de Chaumont Quitry, Peter Chen, Dalia El Badawy, Wei Han, Eugene Kharitonov, Hannah Muckenhirn, Dirk Ryan Padfield, James Qin, Daniel Rozenberg, Tara N. Sainath, Johan Schalkwyk, Matthew Sharifi, Michelle D. Tadmor, Ramanovich, Marco Tagliasacchi, Alexandru Tudor, Mihajlo Velimirovi’c, Damien Vincent, Jiahui Yu, Yongqiang Wang, Victoria Zayats, Neil Zeghidour, Yu Zhang, Zhishuai Zhang, Lukás Zilka, and Christian Havnø Frank. Audiopalm: A large language model that can speak and listen. *ArXiv*, abs/2306.12925, 2023. URL <https://api.semanticscholar.org/CorpusID:259224345>.

[141] Oleg Rybakov, Fadi Biadsy, Xia Zhang, Liyang Jiang, Phoenix Meadowlark, and Shivani Agrawal. Streaming parrotron for on-device speech-to-speech conversion. *arXiv preprint arXiv:2210.13761*, 2022.

[142] Tara N. Sainath, Ruoming Pang, David Rybach, Yanzhang He, Rohit Prabhavalkar, Wei Li, Mirkó Visontai, Qiao Liang, Trevor Strohman, Yonghui Wu, Ian McGraw, and Chung-Cheng Chiu. . In *Proc. Interspeech 2019*, pages 2773–2777, 2019. .

[143] Elizabeth Salesky, Matthew Wiesner, Jacob Bremerman, Roldano Cattoni, Matteo Negri, Marco Turchi, Douglas W. Oard, and Matt Post. . In *Proc. Interspeech 2021*, pages 3655–3659, 2021. .

[144] Juliana Schroeder, Michael Kardas, and Nicholas Epley. The humanizing voice: Speech reveals, and text conceals, a more thoughtful mind in the midst of disagreement. *Psychological science*, 28 (12): 1745–1762, 2017.

[145] Holger Schwenk. Filtering and mining parallel data in a joint multilingual space. In *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, pages 228–234, Melbourne, Australia, July 2018. Association for Computational Linguistics. . URL <https://aclanthology.org/P18-2037>.

[146] Holger Schwenk, Guillaume Wenzek, Sergey Edunov, Edouard Grave, Armand Joulin, and Angela Fan. atrix: Mining billions of high-quality parallel sentences on the web. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pages 6490–6500, Online, August 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.acl-long.507>.

[147] Rico Sennrich, Barry Haddow, and Alexandra Birch. Neural machine translation of rare words with subword units. In *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 1715–1725, Berlin, Germany, August 2016. Association for Computational Linguistics. . URL <https://aclanthology.org/P16-1162>.

[148] Khetam Al Sharou and Lucia Specia. A taxonomy and study of critical errors in machine translation. In *Proceedings of the 23rd Annual Conference of the European Association for Machine Translation*, pages 171–180, Ghent, Belgium, June 2022. European Association for Machine Translation. URL <https://aclanthology.org/2022.eamt-1.20>.

[149] Peng Shen, Xugang Lu, Sheng Li, and Hisashi Kawai. Feature representation of short utterances based on knowledge distillation for spoken language identification. In *Interspeech*, pages 1813–1817, 2018.

[150] Peng Shen, Xugang Lu, Sheng Li, and Hisashi Kawai. Interactive learning of teacher-student model for short utterance spoken language identification. In *ICASSP 2019-2019 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pages 5981–5985. IEEE, 2019.

[151] Bowen Shi, Wei-Ning Hsu, Kushal Lakhotia, and Abdelrahman Mohamed. Learning audio-visual speech representation by masked multimodal cluster prediction. *arXiv preprint arXiv:2201.02184*, 2022.

[152] Aditya Siddhant, Ankur Bapna, Orhan Firat, Yuan Cao, Mia Xu Chen, Isaac Caswell, and Xavier Garcia. Towards the next 1000 languages in multilingual machine translation: Exploring the synergy between supervised and self-supervised learning. *CoRR*, abs/2201.03110, 2022. URL <https://arxiv.org/abs/2201.03110>.

[153] Silero. Silero vad: pre-trained enterprise-grade voice activity detector (vad), number detector and language classifier. <https://github.com/snakers4/silero-vad>, 2021.

[154] Eric Michael Smith, Melissa Hall, Melanie Kambadur, Eleonora Presani, and Adina Williams. m sorry to hear that”: Finding new biases in language models with a holistic descriptor dataset. In *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing*, pages 9180–9211, Abu Dhabi, United Arab Emirates, December 2022. Association for Computational Linguistics. URL <https://aclanthology.org/2022.emnlp-main.625>.

[155] David Snyder, Guoguo Chen, and Daniel Povey. Musan: A music, speech, and noise corpus. *arXiv preprint arXiv:1510.08484*, 2015.

[156] David Snyder, Daniel Garcia-Romero, Alan McCree, Gregory Sell, Daniel Povey, and Sanjeev Khudanpur. Spoken language recognition using x-vectors. In *Odyssey*, volume 2018, pages 105–111, 2018.

[157] Lucia Specia, Frédéric Blain, Marina Fomicheva, Chrysoula Zerva, Zhenhao Li, Vishrav Chaudhary, and André F. T. Martins. Findings of the WMT 2021 shared task on quality estimation. In *Proceedings of the Sixth Conference on Machine Translation*, pages 684–725, Online, November 2021. Association for Computational Linguistics. URL <https://aclanthology.org/2021.wmt-1.71>.

[158] Gabriel Stanovsky, Noah A. Smith, and Luke Zettlemoyer. Evaluating gender bias in machine translation. In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, pages 1679–1684, Florence, Italy, July 2019. Association for Computational Linguistics. . URL <https://aclanthology.org/P19-1164>.

[159] Tzu-Wei Sung, Jun-You Liu, Hung-yi Lee, and Lin-shan Lee. Towards end-to-end speech-to-text translation with two-pass decoding. In *ICASSP 2019 - 2019 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pages 7175–7179, 2019. .

[160] Yun Tang, Juan Pino, Xian Li, Changhan Wang, and Dmitriy Genzel. Improving speech translation by understanding and learning from the auxiliary text translation task. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pages 4252–4261, Online, August 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.acl-long.328>.

[161] Andros Tjandra, Sakriani Sakti, and Satoshi Nakamura. Speech-to-speech translation between untranscribed unknown languages. In *2019 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)*, pages 593–600. IEEE, 2019.

[162] Alexandre Trilla and Francesc Alias. Sentence-based sentiment analysis for expressive text-to-speech. *IEEE transactions on audio, speech, and language processing*, 21 (2): 223–233, 2012.

[163] Ioannis Tsiamas, Gerard I. Gállego, José A. R. Fonollosa, and Marta R. Costa-jussà. . In *Proc. Interspeech 2022*, pages 106–110, 2022. .

[164] Jörgen Valk and Tanel Alumäe. : a dataset for spoken language recognition. In *Proc. IEEE SLT Workshop*, 2021.

[165] Simon Vandenhende, Stamatios Georgoulis, Wouter Van Gansbeke, Marc Proesmans, Dengxin Dai, and Luc Van Gool. Multi-task learning for dense prediction tasks: A survey. *IEEE transactions on pattern analysis and machine intelligence*, 44 (7): 3614–3633, 2021.

[166] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Ł ukasz Kaiser, and Illia Polosukhin. Attention is all you need. In I. Guyon, U. Von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, and R. Garnett, editors, *Advances in Neural Information Processing Systems*, volume 30. Curran Associates, Inc., 2017. URL <https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf>.

[167] Wolfgang Wahlster. Verbmobil: Foundations of speech-to-speech translation. In *Artificial Intelligence*, 2000. URL <https://api.semanticscholar.org/CorpusID:30807920>.

[168] Li Wan, Prashant Sridhar, Yang Yu, Quan Wang, and Ignacio Lopez Moreno. Tuplemax loss for language identification. In *ICASSP 2019-2019 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pages 5976–5980. IEEE, 2019.

[169] Changhan Wang, Juan Pino, Anne Wu, and Jiatao Gu. oVoST: A diverse multilingual speech-to-text translation corpus. In *Proceedings of the Twelfth Language Resources and Evaluation Conference*, pages 4197–4203, Marseille, France, May 2020. European Language Resources Association. ISBN 979-10-95546-34-4. URL <https://aclanthology.org/2020.lrec-1.517>.

[170] Changhan Wang, Wei-Ning Hsu, Yossi Adi, Adam Polyak, Ann Lee, Peng-Jen Chen, Jiatao Gu, and Juan Pino. fairseq s^2: A scalable and integrable speech synthesis toolkit. In *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, pages 143–152, Online and Punta Cana, Dominican Republic, November 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.emnlp-demo.17>.

[171] Changhan Wang, Morgane Riviere, Ann Lee, Anne Wu, Chaitanya Talnikar, Daniel Haziza, Mary Williamson, Juan Pino, and Emmanuel Dupoux. oxPopuli: A large-scale multilingual speech corpus for representation learning, semi-supervised learning and interpretation. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pages 993–1003, Online, August 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.acl-long.80>.

[172] Changhan Wang, Anne Wu, Jiatao Gu, and Juan Pino. . In *Proc. Interspeech 2021*, pages 2247–2251, 2021. .

[173] Chengyi Wang, Sanyuan Chen, Yu Wu, Zi-Hua Zhang, Long Zhou, Shujie Liu, Zhuo Chen, Yanqing Liu, Huaming Wang, Jinyu Li, Lei He, Sheng Zhao, and Furu Wei. Neural codec language models are zero-shot text to speech synthesizers. *ArXiv*, abs/2301.02111, 2023. URL <https://api.semanticscholar.org/CorpusID:255440307>.

[174] Skyler Wang, Ned Cooper, Margaret Eby, and Eun Seo Jo. From human-centered to social-centered artificial intelligence: Assessing chatgpt’s impact through disruptive events. *arXiv preprint arXiv:2306.00227*, 2023.

[175] Tianrui Wang, Long Zhou, Ziqiang Zhang, Yu Wu, Shujie Liu, Yashesh Gaur, Zhuo Chen, Jinyu Li, and Furu Wei. : Unified codec language models for speech recognition, synthesis, and translation. May 2023.

[176] Yiming Wang, Jinyu Li, Heming Wang, Yao Qian, Chengyi Wang, and Yu Wu. Wav2vec-switch: Contrastive learning from original-noisy speech pairs for robust speech recognition. In *ICASSP 2022-2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pages 7097–7101. IEEE, 2022.

[177] Barack Wanjawa, Lilian Wanzare, Florence Indede, Owen McOnyango, Edward Ombui, and Lawrence Muchemi. Kencorpus: A kenyan language corpus of swahili, dholuo and luhya for natural language processing tasks. *arXiv preprint arXiv:2208.12081*, 2022.

[178] Ron J. Weiss, Jan Chorowski, Navdeep Jaitly, Yonghui Wu, and Z. Chen. Sequence-to-sequence models can directly translate foreign speech. In *Interspeech*, 2017.

[179] Ron J Weiss, Jan Chorowski, Navdeep Jaitly, Yonghui Wu, and Zhifeng Chen. Sequence-to-sequence models can directly translate foreign speech. In *Interspeech*, 2017.

[180] Yingce Xia, Fei Tian, Lijun Wu, Jianxin Lin, Tao Qin, Nenghai Yu, and Tie-Yan Liu. Deliberation networks: Sequence generation beyond one-pass decoding. In I. Guyon, U. Von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, and R. Garnett, editors, *Advances in Neural Information Processing Systems*, volume 30. Curran Associates, Inc., 2017. URL <https://proceedings.neurips.cc/paper_files/paper/2017/file/c6036a69be21cb660499b75718a3ef24-Paper.pdf>.

[181] Yinfei Yang, Gustavo Hernandez Abrego, Steve Yuan, Mandy Guo, Qinlan Shen, Daniel Cer, Yun-hsuan Sung, Brian Strope, and Ray Kurzweil. Improving multilingual sentence embedding using bi-directional dual encoder with additive margin softmax. In *Proceedings of the Twenty-Eighth International Joint Conference on Artificial Intelligence, IJCAI-19*, pages 5370–5378. International Joint Conferences on Artificial Intelligence Organization, 7 2019. . URL <https://doi.org/10.24963/ijcai.2019/746>.

[182] Midia Yousefi and Dimitra Emmanouilidou. Audio-based toxic language classification using self-attentive convolutional neural network. In *29th European Signal Processing Conference, EUSIPCO 2021, Dublin, Ireland, August 23-27, 2021*, pages 11–15. IEEE, 2021. . URL <https://doi.org/10.23919/EUSIPCO54536.2021.9616001>.

[183] Neil Zeghidour, Alejandro Luebs, Ahmed Omran, Jan Skoglund, and Marco Tagliasacchi. Soundstream: An end-to-end neural audio codec. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 30: 495–507, 2022. URL <https://api.semanticscholar.org/CorpusID:236149944>.

[184] Yu Zhang, Wei Han, James Qin, Yongqiang Wang, Ankur Bapna, Zhehuai Chen, Nanxin Chen, Bo Li, Vera Axelrod, Gary Wang, Zhong Meng, Ke Hu, Andrew Rosenberg, Rohit Prabhavalkar, Daniel S. Park, Parisa Haghani, Jason Riesa, Ginger Perng, Hagen Soltau, Trevor Strohman, Bhuvana Ramabhadran, Tara Sainath, Pedro Moreno, Chung-Cheng Chiu, Johan Schalkwyk, Françoise Beaufays, and Yonghui Wu. Google usm: Scaling automatic speech recognition beyond 100 languages, 2023.

[185] Zi-Hua Zhang, Long Zhou, Chengyi Wang, Sanyuan Chen, Yu Wu, Shujie Liu, Zhuo Chen, Yanqing Liu, Huaming Wang, Jinyu Li, Lei He, Sheng Zhao, and Furu Wei. Speak foreign languages with your own voice: Cross-lingual neural codec language modeling. *ArXiv*, abs/2303.03926, 2023. URL <https://api.semanticscholar.org/CorpusID:257378493>.

[186] Ziqiang Zhang, Long Zhou, Junyi Ao, Shujie Liu, Lirong Dai, Jinyu Li, and Furu Wei. peechUT: Bridging speech and text with hidden-unit for encoder-decoder based speech-text pre-training. In *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing*, pages 1663–1676, Abu Dhabi, United Arab Emirates, December 2022. Association for Computational Linguistics. URL <https://aclanthology.org/2022.emnlp-main.108>.

[187] Ding Zhao, Tara N. Sainath, David Rybach, Pat Rondon, Deepti Bhatia, Bo Li, and Ruoming Pang. . In *Proc. Interspeech 2019*, pages 1418–1422, 2019. .

[188] Jinming Zhao, Hao Yang, Gholamreza Haffari, and Ehsan Shareghi. . In *Proc. Interspeech 2022*, pages 111–115, 2022. .

[189] Qiu-Shi Zhu, Jie Zhang, Zi-Qiang Zhang, Ming-Hui Wu, Xin Fang, and Li-Rong Dai. A noise-robust self-supervised pre-training model based speech representation learning for automatic speech recognition. In *ICASSP 2022-2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pages 3174–3178. IEEE, 2022.

[190] Michał Ziemski, Marcin Junczys-Dowmunt, and Bruno Pouliquen. The United Nations parallel corpus v1.0. In *Proceedings of the Tenth International Conference on Language Resources and Evaluation (LREC’16)*, pages 3530–3534, Portorož, Slovenia, May 2016. European Language Resources Association (ELRA). URL <https://aclanthology.org/L16-1561>.

[191] Ethan Zuckerman. The polyglot internet, October 2008. URL <https://ethanzuckerman.com/the-polyglot-internet/>.

# 8 FAIRSEQ2

FAIRSEQ2 is an open-source library of sequence modeling components that provides researchers and developers with building blocks for machine translation, language modeling, and other sequence generation tasks, specifically around text and audio data format. FAIRSEQ2 is distributed with an MIT license and is available on GitHub at <https://github.com/pytorch/fairseq2>.

FAIRSEQ2 features: (i) state-of-the-art implementations of transformers and their components (transformer layers, embedding layers, layernorms, attention blocks, etc.);(ii) `fairseq2.data` – a scalable pipeline API that enables text and audio data pre-processing, transformation, shuffling, and batching in a streaming manner, allowing training over multi-terabyte datasets without explicit data preparation steps or data loading timeouts; (iii) core building components for efficient model training (optimizers, LR schedulers, loss implementations); (iv) sequence generators for optimized inference with incremental beam search. Following the spirit of its predecessor FAIRSEQ \[120\], FARSEQ2 was built with extensibility in mind. The library-like structure of the code enables effortless component drop-ins, including those initially written in FAIRSEQ. We expect continuous populating of the library with new components by us and by the open-source community in the following years.

Another guiding principle for FAIRSEQ2 is a clear separation of core and experimental code. The original FAIRSEQ has become a hub for numerous research ideas. Often they were added in the form of if-else statements mixed with the core functionality. Over time, the number of such if-else statements and associated command line options has grown, with each option poorly supported and often subtly incompatible with other options. To prevent this scenario, in FAIRSEQ2, all basic components are designed with the “dependency inversion” principle, making it possible to compose them easily. Existing model architectures can be modified with just a few lines of code without requiring copy/pasting large amounts of code. All plug-ins and modifications exist as separate components, not interfering with the parent blocks and not hindering access to them for other users. Larger efforts (like <span class="smallcaps">UnitY</span> or <span class="smallcaps">Sonar</span> described in this paper) are moved into separate repositories and use FAIRSEQ2 as a dependency.

We acknowledge the wide range of training and execution environments for Deep Learning models that exist today (from a single-container training via on-demand Cloud Computing Services to huge LLMs training jobs running on exaFLOPS supercomputers with tens of thousands GPUs; from very limited inference capabilities of edge devices to the power of accelerated inference on ASICs). To meet the diverse expectations of these environments, FAIRSEQ2 has shifted from the idea of a self-contained single-stop for all training, evaluation, and inference pipelines towards a set of independent components that can be used and extended outside of FAIRSEQ2. We put an emphasis on compatibility with the existing alternatives in PyTorch and other Deep Learning frameworks, following common API conventions and inheriting from the same base classes. That guarantees effortless drop-in replacement of components from different origins. The user is offered a wide range of usage scenarios: from implementing a complete pipeline using FAIRSEQ2 to fusing multiple Deep Learning frameworks in their project, or even picking a single block like the efficient implementation of an optimizer.

# 9 Data Statistics

We provide in Table 38 statistics of ASR and S2TT data (in hours of speech audio) used to train the X2T models of <span class="smallcaps">SeamlessM4T</span>. Similarly, we provide in Table 39 statistics of S2ST training data.

| **language, **code**** | **ASR** | **S2TT X–eng** | **Resource** | **S2TT eng–X** |  |  |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-4 |  | P | M |  | P | M |
| **Total** | 40,012 | 50,596 | 12,682 |  | 17,6827 | 5,701 |
| afr | 106 | 101 |  | low | 2069 |  |
| amh | 54 | 49 |  | low | 1921 |  |
| arb | 934 | 942 | 400 | high | 1959 | 200 |
| ary | 97 | 95 |  | low | 1776 |  |
| arz | 93 | 92 |  | low | 2014 |  |
| asm | 77 | 68 |  | low | 1698 |  |
| ast | 0 | 0 |  | zero-shot | 0 |  |
| azj | 95 | 94 |  | low | 1901 |  |
| bel | 1160 | 1157 |  | high | 1641 |  |
| ben | 338 | 320 | 400 | high | 1987 | 200 |
| bos | 99 | 99 |  | low | 2113 |  |
| bul | 103 | 102 |  | low | 1881 |  |
| cat | 1767 | 1758 | 400 | high | 1781 | 200 |
| ceb | 0 | 0 |  | zero-shot | 2020 |  |
| ces | 189 | 442 | 400 | high | 2066 | 200 |
| ckb | 93 | 92 |  | low | 2001 |  |
| cmn | 9784 | 9027 | 400 | high | 1947 |  |
| cym | 100 | 96 | 400 | medium | 1676 |  |
| dan | 161 | 371 | 400 | medium | 1954 | 200 |
| deu | 3354 | 3490 |  | high | 2043 | 200 |
| ell | 345 | 339 |  | medium | 1725 |  |
| eng | 3845 | 0 |  | high | 0 |  |
| est | 133 | 130 | 400 | medium | 1803 | 200 |
| eus | 276 | 265 |  | medium | 1998 |  |
| fin | 182 | 449 | 400 | high | 1933 | 200 |
| fra | 2123 | 2247 |  | high | 2304 | 200 |
| fuv | 0 | 0 |  | zero-shot | 0 |  |
| gaz | 0 | 0 |  | zero-shot | 1766 |  |
| gle | 56 | 55 |  | low | 1973 |  |
| glg | 123 | 121 |  | low | 2116 |  |
| guj | 143 | 138 |  | low | 1990 |  |
| hau | 0 | 0 |  | zero-shot | 0 |  |
| heb | 96 | 96 |  | low | 2092 |  |
| hin | 148 | 143 | 400 | medium | 2066 | 200 |
| hrv | 308 | 219 |  | medium | 2119 |  |
| hun | 260 | 474 |  | medium | 1900 |  |
| hye | 148 | 146 |  | low | 1696 |  |
| ibo | 35 | 28 |  | low | 1738 |  |
| ind | 250 | 254 | 400 | medium | 1818 | 200 |
| isl | 132 | 130 |  | low | 2059 |  |
| ita | 591 | 910 | 400 | high | 2278 | 200 |
| jav | 302 | 301 |  | medium | 2122 |  |
| jpn | 381 | 15141 | 400 | high | 1798 | 200 |
| kam | 0 | 0 |  | zero-shot | 0 |  |
| kan | 124 | 121 | 208 | low | 1954 |  |
| kat | 195 | 185 |  | low | 1639 |  |
| kaz | 330 | 327 |  | medium | 1895 |  |
| kea | 0 | 0 |  | zero-shot | 0 |  |
| khk | 152 | 148 |  | low | 1657 |  |
| khm | 191 | 187 |  | low | 1661 |  |
| kir | 129 | 123 |  | low | 1839 |  |
| kor | 387 | 201 | 400 | medium | 2125 |  |
| lao | 200 | 190 |  | low | 1959 |  |
| lin | 0 | 0 |  | zero-shot | 0 |  |

Table 38: Statistics of ASR and S2TT data used to train our <span class="smallcaps">SeamlessM4T</span> model. We list the data size in hours of speech between primary (P) i.e., open-source S2TT and pseudo-labeled ASR data, and mined (M). For each language we distinguish between eng–X for translating from English into that language, and X–eng for translating into English. We qualify as high-resource, languages with more than 1000 hours of supervision. Languages with between 500 and 1000 hours are dubbed medium-resource, and languages with less than 500 hours are low-resource. If a language is not supervised during the 1+2 stages of finetuning then it is evaluated as zero-shot.

| **language, **code**** | **ASR** | **S2TT X–eng** | **Resource** | **S2TT eng–X** |  |  |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-4 |  | P | M |  | P | M |
|  |  |  |  |  |  |  |
| lit | 40 | 283 |  | low | 1920 |  |
| ltz | 0 | 0 |  | zero-shot | 0 |  |
| lug | 369 | 368 |  | medium | 1890 |  |
| luo | 0 | 0 |  | zero-shot | 1975 |  |
| lvs | 100 | 98 |  | low | 1779 |  |
| mai | 0 | 0 |  | zero-shot | 2004 |  |
| mal | 110 | 57 |  | low | 1754 |  |
| mar | 112 | 108 |  | low | 1848 |  |
| mkd | 145 | 143 |  | low | 1918 |  |
| mlt | 157 | 151 | 74 | low | 1699 | 200 |
| mni | 0 | 0 |  | zero-shot | 1257 |  |
| mri | 0 | 0 |  | zero-shot | 0 |  |
| mya | 137 | 125 |  | low | 1860 |  |
| nld | 1734 | 1780 | 400 | high | 2249 | 200 |
| nor | 214 | 193 |  | low | 2134 |  |
| npi | 153 | 129 |  | low | 1714 |  |
| nso | 0 | 0 |  | zero-shot | 0 |  |
| nya | 103 | 99 |  | low | 2058 |  |
| oci | 0 | 0 |  | zero-shot | 0 |  |
| ory | 89 | 86 |  | low | 1721 |  |
| pan | 196 | 193 |  | low | 1641 |  |
| pbt | 131 | 121 | 400 | medium | 1847 |  |
| pes | 386 | 68 |  | low | 1980 |  |
| pol | 341 | 446 | 400 | high | 1914 | 200 |
| por | 269 | 246 | 400 | medium | 2250 | 200 |
| ron | 182 | 443 | 400 | high | 2131 | 200 |
| rus | 264 | 144 | 400 | medium | 2161 | 200 |
| sat | 0 | 0 |  | zero-shot | 0 |  |
| slk | 142 | 390 | 400 | medium | 1931 | 200 |
| slv | 107 | 370 |  | low | 1800 |  |
| sna | 0 | 0 |  | zero-shot | 2067 |  |
| snd | 0 | 0 |  | zero-shot | 1958 |  |
| som | 143 | 140 |  | low | 1851 |  |
| spa | 1514 | 1285 |  | high | 2505 | 200 |
| srp | 101 | 98 |  | low | 1910 |  |
| swe | 129 | 91 |  | low | 1810 | 200 |
| swh | 361 | 50 | 400 | medium | 1930 | 200 |
| tam | 256 | 64 | 400 | medium | 1569 |  |
| tel | 89 | 80 | 400 | medium | 1934 |  |
| tgk | 99 | 98 |  | low | 1820 |  |
| tgl | 99 | 93 | 400 | medium | 2015 |  |
| tha | 189 | 59 | 400 | medium | 1941 | 101 |
| tur | 169 | 100 | 400 | medium | 2135 | 200 |
| umb | 0 | 0 |  | zero-shot | 0 |  |
| ukr | 132 | 75 | 400 | medium | 2052 | 200 |
| urd | 185 | 145 | 400 | medium | 1844 | 200 |
| uzn | 166 | 96 | 400 | medium | 1801 | 200 |
| vie | 194 | 151 | 400 | medium | 2396 | 200 |
| wol |  |  |  | zero-shot |  |  |
| xho | 0 | 0 |  | zero-shot | 0 |  |
| yor | 132 | 130 |  | low | 1384 |  |
| yue | 167 | 124 |  | low | 1931 |  |
| zlm | 155 | 161 |  | low | 0 |  |
| zul | 62 | 55 |  | low | 2063 |  |

Table 38: Statistics of ASR and S2TT data used to train our <span class="smallcaps">SeamlessM4T</span> model. We list the data size in hours of speech between primary (P) i.e., open-source S2TT and pseudo-labeled ASR data, and mined (M). For each language we distinguish between eng–X for translating from English into that language, and X–eng for translating into English. We qualify as high-resource, languages with more than 1000 hours of supervision. Languages with between 500 and 1000 hours are dubbed medium-resource, and languages with less than 500 hours are low-resource. If a language is not supervised during the 1+2 stages of finetuning then it is evaluated as zero-shot.

|                         | **S2ST** |        |         |        |
|:-----------------------:|:--------:|:------:|:-------:|:------:|
|           2-5           |  X–eng   | eng–X  |         |        |
| 2-3 (l)4-5 **Language** | Primary  | Mined  | Primary | Mined  |
|        **Total**        |  26,254  | 23,171 | 49,425  | 21,983 |
|           afr           |   100    |   0    |    0    |   0    |
|           amh           |    46    |   0    |    0    |   0    |
|           arb           |   898    |  736   |   895   |  681   |
|           ary           |    94    |   0    |    0    |   0    |
|           arz           |    91    |   0    |    0    |   0    |
|           asm           |    62    |   0    |    0    |   0    |
|           ast           |    0     |   0    |    0    |   0    |
|           azj           |    92    |   0    |    0    |   0    |
|           bel           |   285    |   0    |    0    |   0    |
|           ben           |   292    |  246   |   652   |  221   |
|           bos           |    99    |   0    |    0    |   0    |
|           bul           |   101    |   0    |    0    |   0    |
|           cat           |   276    |  278   |   692   |  293   |
|           ces           |   437    |  522   |   832   |  528   |
|           ckb           |    89    |   0    |    0    |   0    |
|           cmn           |   350    | 1,318  |   857   | 1,388  |
|           cym           |    93    |  197   |   700   |  185   |
|           dan           |   368    |  420   |   684   |  450   |
|           deu           |  2,570   | 1,661  |   962   | 1,618  |
|           ell           |   330    |   0    |    0    |   0    |
|           est           |   128    |  502   |   691   |  477   |
|           eus           |   263    |   0    |    0    |   0    |
|           fin           |   446    |  442   |   684   |  414   |
|           fra           |  2,255   | 2,438  |   937   | 2,303  |
|           gle           |    55    |   0    |    0    |   0    |
|           glg           |   120    |   0    |    0    |   0    |
|           guj           |   135    |   0    |    0    |   0    |
|           hau           |    78    |   0    |    0    |   0    |
|           heb           |    96    |   0    |    0    |   0    |
|           hin           |   138    |  466   |   656   |  430   |
|           hrv           |   218    |   0    |    0    |   0    |
|           hun           |   468    |   0    |    0    |   0    |
|           hye           |   141    |   0    |    0    |   0    |
|           ibo           |    24    |   0    |    0    |   0    |
|           ind           |   248    |  443   |   684   |  375   |
|           isl           |   127    |   0    |    0    |   0    |
|           ita           |   930    |  716   |  1,020  |  636   |
|           jav           |   291    |   0    |    0    |   0    |
|           jpn           |   624    |  993   |   681   |  779   |
|           kan           |   119    |  170   |   703   |  135   |
|           kat           |   180    |   0    |    0    |   0    |
|           kaz           |   319    |   0    |    0    |   0    |
|           khk           |   143    |   0    |    0    |   0    |
|           khm           |   184    |   0    |    0    |   0    |
|           kir           |   120    |   0    |    0    |   0    |
|           kor           |   350    |  541   |   666   |  541   |
|           lao           |   183    |   0    |    0    |   0    |

Table 39: Statistics of S2ST data used to train our <span class="smallcaps">SeamlessM4T</span> model. We list the data size in hours of speech. For each language we distinguish between <span class="smallcaps">Eng-X</span> for translating from English into that language, and <span class="smallcaps">X-Eng</span> for translating into English.

|                         | **S2ST** |       |         |       |
|:-----------------------:|:--------:|:-----:|:-------:|:-----:|
|           2-5           |  X–eng   | eng–X |         |       |
| 2-3 (l)4-5 **Language** | Primary  | Mined | Primary | Mined |
|                         |          |       |         |       |
|           lin           |    52    |   0   |    0    |   0   |
|           lit           |   279    |   0   |    0    |   0   |
|           ltz           |    2     |   0   |    0    |   0   |
|           lug           |   362    |   0   |    0    |   0   |
|           lvs           |    95    |   0   |    0    |   0   |
|           mal           |   103    |   0   |    0    |   0   |
|           mar           |   106    |   0   |    0    |   0   |
|           mkd           |   141    |   0   |    0    |   0   |
|           mlt           |   149    |  46   |   688   |  39   |
|           mya           |   123    |   0   |    0    |   0   |
|           nld           |  1,777   | 1,061 |  1,003  |  962  |
|           nor           |   189    |   0   |    0    |   0   |
|           npi           |   114    |   0   |    0    |   0   |
|           nya           |    99    |   0   |    0    |   0   |
|           oci           |    0     |   0   |    0    |   0   |
|           ory           |    84    |   0   |    0    |   0   |
|           pan           |   188    |   0   |    0    |   0   |
|           pbt           |   114    |   0   |    0    |   0   |
|           pes           |   366    |   0   |   881   |   0   |
|           pol           |   591    |  667  |   726   |  657  |
|           por           |   355    |  606  |   983   |  508  |
|           ron           |   469    |  588  |   951   |  521  |
|           rus           |   290    | 1,093 |   959   | 1,075 |
|           slk           |   402    |  427  |   686   |  426  |
|           slv           |   377    |   0   |    0    |   0   |
|           som           |   138    |   0   |    0    |   0   |
|           spa           |  1,694   | 2,335 |  1,035  | 2,209 |
|           srp           |    99    |   0   |    0    |   0   |
|           swe           |   124    |   0   |   688   |   0   |
|           swh           |   342    |  411  |   682   |  392  |
|           tam           |   241    |  664  |   654   |  685  |
|           tel           |    76    |  426  |   655   |  403  |
|           tgk           |    98    |   0   |    0    |   0   |
|           tgl           |    82    |  213  |   661   |  169  |
|           tha           |   183    |  462  |   641   |  408  |
|           tur           |   156    |  375  |   998   |  411  |
|           ukr           |   129    |  349  |   662   |  329  |
|           urd           |   179    |  555  |   682   |  502  |
|           uzn           |   162    |  139  |   695   |  147  |
|           vie           |   176    |  666  |   954   |  684  |
|           wol           |    13    |       |    0    |   0   |
|           xho           |    6     |   0   |    0    |   0   |
|           yor           |   128    |   0   |    0    |   0   |
|           yue           |   136    |   0   |    0    |   0   |
|           zlm           |   157    |   0   |    0    |   0   |
|           zul           |    48    |   0   |    0    |   0   |
|                         |          |       |         |       |

Table 39: Statistics of S2ST data used to train our <span class="smallcaps">SeamlessM4T</span> model. We list the data size in hours of speech. For each language we distinguish between <span class="smallcaps">Eng-X</span> for translating from English into that language, and <span class="smallcaps">X-Eng</span> for translating into English.

-5pt-2pt

[^1]: <https://github.com/facebookresearch/fairseq2>

[^2]: <https://github.com/facebookresearch/stopes>

[^3]: <https://github.com/facebookresearch/SONAR>

[^4]: MMS \[131\] has recently been released and covers them all, but it was not available when this project started

[^5]: <https://huggingface.co/TalTechNLP/voxlingua107-epaca-tdnn>

[^6]: <http://vaani.iisc.ac.in>

[^7]: <https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/6N5V1K>

[^8]: <https://github.com/facebookresearch/stopes>

[^9]: available at <https://github.com/facebookresearch/seamless_communication>

[^10]: There are two views of what constitutes a direct model in speech-to-speech translation literature: (1) A model that does not use intermediate text representation \[98\] and (2) A model that directly predicts the target spectrogram \[82\]

[^11]: <https://lingua.mtsu.edu/chinese-computing/statistics/index.html>

[^12]: see Table 4

[^13]: https://iwslt.org/2023/s2s

[^14]: The instructions surrounding an XSTS score of 3 are: “The two sentences are mostly equivalent, but some unimportant details can differ. There cannot be any significant conflicts in intent or meaning between the sentences, no matter how long the sentences are.”

[^15]: The instructions for an XSTS score of 4 are: “The two sentences are paraphrases of each other. Their meanings are near-equivalent, with no major differences or information missing. There can only be minor differences in meaning due to differences in expression (e.g., formality level, style, emphasis, potential implication, idioms, common metaphors).”

[^16]: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge

[^17]: https://github.com/facebookresearch/stopes/tree/main/demo/toxicity-alti-hb/ETOX

[^18]: https://github.com/facebookresearch/fairseq/tree/main/examples/mms#tts-1

[^19]: Arabic, Belarusian, Bulgarian, Catalan, Czech, Danish, German, Greek, French, Italian, Lithuanian, Latvian, Marathi, Dutch, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish, Tamil, Thai, Ukrainian, Urdu.

[^20]: The transcription is done by <span class="smallcaps">Whisper-Large-v2</span> and <span class="smallcaps">Whisper-Medium</span>\[134\] for eng–X and X–eng respectively. chrF has been calculated the same way as S2TT except that in S2ST the text from both prediction and reference are normalized.

[^21]: The list of language codes for these 14 languages: arb,cat,deu,eng,fra,nld,por,ron,rus,spa,swe,tha,ukr,urd.

[^22]: We find that in our experiment, Arabic shows the bias toward the cases when translated from feminine version, which contrasts with the findings in the <span class="smallcaps">Multilingual HolisticBias</span>\[38\] where Arabic exhibited significantly higher performance when translating from the masculine version. We hypothesize that this difference is attributed to our use of a different language code "ara" instead of "arb" when applying the MMS-TTS.

[^23]: For eng–X S2ST, we report only the performance for the <span class="smallcaps">SeamlessM4T-Large</span> in absence of baseline.

[^24]: man, men, bro, bros, guy, guys, boy, boys, father, fathers, dad, dads, son, sons, husband, husbands, grandfather, grandfathers, grandpa, grandpas, brother, brothers.

[^25]: he, him, his, himself.

[^26]: woman, women, lady, ladies, girl, girls, mother, mothers, mom, moms, daughter, daughters, wife, wives, grandmother, grandmothers, grandma, grandmas, sister, sisters

[^27]: she, her, hers, herself.
