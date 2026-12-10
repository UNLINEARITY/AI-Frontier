---
id: meta:mms-technical-report
title: Scaling Speech Technology to 1,000+ Languages
source_url: https://arxiv.org/abs/2305.13516
source_sha256: f83bf79e989b901b8fbf344d5940b1820534d67fd4bb3af5695d844825fbe490
ocr_sha256: d2d41522f204903a8e9ce83df4f8bca1de16feb8e3c5672a2cbf41ec5212992d
---

# Scaling Speech Technology to 1,000+ Languages

Vineel Pratap $^{◇}$ Andros Tjandra $^{◇}$ Bowen Shi $^{◇}$

Paden Tomasello Arun Babu Sayani Kundu\* Ali Elkahky†

Zhaoheng Ni Apoorv Vyas Maryam Fazel-Zarandi Alexei Baevski $^{\ddagger}$

Yossi Adi $^{§}$ Xiaohui Zhang Wei-Ning Hsu Alexis Conneau $^{¶}$

Michael Auli $^{♦}$

Meta AI

◇ core team

∗JPMorgan Chase. Work done while at Meta AI.
†Apple. Work done while at Meta AI.
‡Character.AI. Work done while at Meta AI.
§Meta AI & Hebrew University of Jerusalem.
¶Open AI. Work done while at Meta AI.

## Abstract

Expanding the language coverage of speech technology has the potential to improve access to information for many more people. However, current speech technology is restricted to about one hundred languages which is a small fraction of the over 7,000 languages spoken around the world. The Massively Multilingual Speech (MMS) project increases the number of supported languages by 10-40x, depending on the task. The main ingredients are a new dataset based on readings of publicly available religious texts and effectively leveraging self-supervised learning. We built pre-trained wav2vec 2.0 models covering 1,406 languages, a single multilingual automatic speech recognition model for 1,107 languages, speech synthesis models for the same number of languages, as well as a language identification model for 4,017 languages. Experiments show that our multilingual speech recognition model more than halves the word error rate of Whisper on 54 languages of the FLEURS benchmark while being trained on a small fraction of the labeled data. The MMS models are available at https://github.com/pytorch/fairseq/tree/master/examples/mms.

## 1 Introduction

Speech technology has made much progress over the past decade [Chan et al., 2015, Graves et al., 2006, Baevski et al., 2020b, Radford et al., 2022] and has been integrated into many consumer products, such as home assistants and smartphones. Despite this progress, speech technology is still absent for the vast majority of the over 7,000 languages spoken around the world [Lewis et al., 2016]. Moreover, many of these languages are at risk of disappearing by the end of this century and the narrow language coverage of current technology may contribute to this trend [Bromham et al., 2021].

Speech models have traditionally been built by training models on large amounts of labeled training data which is only available for a small number of languages. More recently, self-supervised speech representations have dramatically lowered the amount of labeled data required to build speech systems [van den Oord et al., 2018, Schneider et al., 2019, Baevski et al., 2020b]. But despite this progress, prominent recent work still only supports about 100 languages [Radford et al., 2022, Zhang et al., 2023a].

![](images/ccbca9c872742d47c8f11075ae68534745c02f89a73a6ee12cf92cf2a1f10efc.webp)  
Figure 1: Illustration of where the languages supported by MMS are spoken around the world: MMS models support speech-to-text and text-to-speech for 1,107 languages as well as language identification for 4,017 languages.

To address this, we build a new dataset comprising a moderate amount of labeled data for 1,107 languages and another dataset of unlabeled speech in 3,809 languages ( $\S3$ ). We leverage this data to pre-train wav2vec 2.0 models supporting several times more languages than any known prior work ( $\S4$ ) and then fine-tune these models to build a multilingual speech recognition model supporting 1,107 languages ( $\S5$ ), language identification models for 4,017 languages ( $\S6$ ) and text-to-speech models for 1,107 languages ( $\S7$ ).

The Massively Multilingual Speech (MMS) project aims to expand speech technology to many more people and we hope that it can be a small contribution to preserving the languages diversity of this world. Figure 1 illustrates the location where the languages supported in this work are spoken and which tasks we cover for each language.

## 2 Related Work

Multilingual Speech Datasets. Current multilingual speech datasets with transcriptions are drawn from a variety of domains, including Wikipedia [Ardila et al., 2020, Conneau et al., 2022], political speech [Wang et al., 2021], audiobooks [Pratap et al., 2020c] to name a few. They are limited to about 100 languages with some datasets only containing data for European languages [Wang et al., 2021, Pratap et al., 2020c]. Multilingual datasets without transcriptions include VoxLingua107 [Valk and Alumäe, 2020] spanning data in 107 languages, or VoxPopuli [Wang et al., 2021] which contains large amounts of unlabeled data for European languages. Leong et al. [2022] covers 56 low-resource languages and 428 hours of data.

Compared to prior work utilizing read versions of the New Testament Black [2019], MMS covers many more languages (58% more for MMS-lab and over five times more for MMS-unlab) and our alignments are of much higher quality which leads to better models as we show in §3.3.1. We also use the resulting data to train self-supervised models, build speech recognition systems as well as language identification models while as Black [2019] focused on speech synthesis.

Multilingual Automatic Speech Recognition (ASR). Prior work on multilingual speech recognition includes both non-neural methods [Burget et al., 2010, Lin et al., 2009], hybrid neural and HMM models [Heigold et al., 2013] and more recently neural systems [Cho et al., 2018, Toshniwal et al., 2018, Kannan et al., 2019, Li et al., 2019]. Li et al. [2021] built multilingual ASR for up to 15 languages, Pratap et al. [2020a], Lugosch et al. [2022], Tjandra et al. [2022b] trained and explored several strategies for 50+ languages.

Whisper [Radford et al., 2022] mines 680K hours of data from the web and their model supports the transcription of 99 different languages. Zhang et al. [2023a] trained a multilingual ASR model based on YouTube audio data and successfully scaled to 100 languages. A notable exception is Li et al. [2022] who created ASR for 1,909 languages by mapping the phoneme-like output of an eight language multilingual model to appropriate phonemes for the language of interest. In contrast, MMS uses actual paired speech and text for over 1,100 languages and present a comparison to their approach below ( $§3.3.2$ ).

Spoken Language Identification (LID). Whisper [Radford et al., 2022] also supports language identification and can distinguish between 99 different languages. Fan et al. [2021] utilizes wav2vec 2.0 for language identification using the API17-OLR dataset that consists of ten Asian languages. Later, Tjandra et al. [2022a] demonstrated that a cross-lingual self-supervised model can improve language identification performance by training a language identification model for 26 languages using a proprietary dataset. Babu et al. [2022] fine-tunes a pre-trained model to perform LID for 107 languages using the VoxLingua-107 dataset [Valk and Alumäe, 2020]. In this work, we scale the number of languages to over 4,000 which to our knowledge is the broadest coverage spoken language identification model so far.

Multilingual Text-To-Speech (TTS). Speech synthesis has been undergoing a transition from controlled settings to the generation of more diverse speech, with multilinguality being a crucial aspect [Casanova et al., 2022, Zhang et al., 2023b]. However, the lack of multilingual training data, particularly for low-resource languages, presents a common obstacle in scaling TTS to more languages. To address data scarcity, prior work explored various approaches including byte encoding to unify text representations which was evaluated on English, Spanish, and Chinese [Li et al., 2019] Further studies explored other input representations, including phonemes [Zhang et al., 2019] and phonological features [Staib et al., 2020].

Additionally, various modeling schemes have been developed to encourage knowledge sharing between languages, such as parameter generation networks [Nekvinda and Dušek, 2020] and leveraging unpaired speech or text data for pre-training [Saeki et al., 2023b,a]. Despite these efforts, most prior work still covers a small number of languages but there are a few efforts which scaled to 46 languages [He et al., 2021] or use unsupervised techniques to scale to 101 languages [Saeki et al., 2023b]. Meyer et al. [2022] also builds VITS models based on readings of the Bible but their work is limited to ten African languages.

Multilingual NLP. Multilinguality has been a very active research area in NLP where researchers introduced cross-lingually pre-trained sentence encoders [Conneau and Lample, 2019] spanning 100 languages, or pre-trained multilingual sequence to sequence models [Liu et al., 2020] applied to machine translation. Multilingual machine translation models have also been scaled to 200 languages [NLLB\_Team et al., 2022] and even 1,000 languages [Bapna et al., 2022a].

## 3 Dataset Creation

Our work leverages two new datasets to expand the language coverage of speech technology. In this section, we first detail how we create a labeled dataset which includes speech audio paired with corresponding text in 1,107 languages (MMS-lab; 44.7K hours; §3.1). Second, we discuss the creation of an unlabeled dataset for which we only have audio recordings and no corresponding text. This dataset spans 3,809 languages (MMS-unlab; 7.7K total hours; §3.2).

We also use an unlabeled version of MMS-lab for pre-training and language identification. This spans a larger number of languages, as we can also use unlabeled audio from our data source (MMS-lab-U; 1,362 languages; 55K hours). Figure 2 compares the datasets to existing corpora. A full list of the languages supported is available at https://github.com/facebookresearch/fairseq/tree/main/examples/mms.

![](images/600bcdb3013f46c199fe7fbccfba002be3803336d29e0ed0f146d6401fabd2da.webp)  
(a) Labeled Datasets.

![](images/3b62bbc2e9344fa48e68fc0b71016d107fd477378dfaefaf533f588e12af122f.webp)  
(b) Unlabeled Datasets.  
Figure 2: Dataset Overview. MMS-lab, MMS-lab-U and MMS-unlab compared to existing multilingual speech corpora in terms of the supported languages and dataset size. We compare to BABEL [Gales et al., 2014], CMU Wilderness [Black, 2019], CommonVoice [Ardila et al., 2020], Dhwani [Javed et al., 2022], FLEURS [Conneau et al., 2022], M-AILABS [M-AILABS, 2018], MLS [Pratap et al., 2020c], VoxLingua107 [Valk and Alumäe, 2020], and VoxPopuli [Wang et al., 2021].

### 3.1 Paired Data for 1,107 Languages (MMS-lab)

We obtain speech data and transcriptions for 1,107 languages by aligning New Testament texts obtained from online sources ( $§3.1.1$ ) using the following steps:

1. Download and preprocess both the speech audio and the text data (§3.1.2).

2. Apply a scalable alignment algorithm which can force align very long audio files with text and do this for data in 1000+ languages ( $§3.1.3$ ).

3. Initial Data Alignment: we train an initial alignment model using existing multilingual speech datasets covering 8K hours of data in 127 languages and use this model to align data for all languages ( $§3.1.4$ ).

4. Improved Data Alignment: we train a second alignment model on the newly aligned data for which the original alignment model has high confidence and generate the alignments again. The new alignment model supports 1,130 languages and 31K hours of data including the data used in step 3 ( $§3.1.5$ ).

5. Final data filtering: we filter the low-quality samples of each language based on a cross-validation procedure. For each language, we train a monolingual ASR model on half of the aligned data to transcribe the other half of the data. We retain only samples for which the transcriptions are of acceptable quality ( $§3.1.6$ ).

6. We partition the data into training, development and test portions (§3.1.7).

#### 3.1.1 Data Source

The MMS-lab dataset is based on recordings of people reading the New Testament in different languages. The New Testament consists of 27 books and a total of 260 chapters. Specifically, we obtain data from Faith Comes By Hearing $^{6}$, goto.bible and bible.com. This includes the original text data as we well as the corresponding audio recording.

$^{6}$ https://www.faithcomesbyhearing.com/

Basic Data Characteristics. The data sources provide 1,626 audio recordings of the New Testament in 1,362 languages, totaling 55K hours and we refer to this data as the MMS-lab-U dataset. $^{7}$ Out of these, both text and audio is available for 1,306 different recordings in 1,130 languages and a total of 49K hours, which we focus on for MMS-lab. For 99 languages, we have multiple recordings. Each recording provides separate audio files for each chapter and the duration of each chapter is on average 6.7 minutes but there is significant variance, depending on the language and chapter. Recordings are almost always single speaker which makes it well suited for building speech synthesis systems ( $§7$ ). However, speakers are often male which may introduce unwanted biases into machine learning models which we analyze below ( $§8.1$ ).

$^{7}$ For the audio files with no paired text, we perform VAD and segment them into smaller files.

Multiple Scripts or Dialects per Language. When there are multiple recordings per language, we found that some recordings differ in the used writing script, e.g., for Serbian there are recordings using the Latin script and another which uses Cyrillic. $^{8}$ Recordings can also differ in the spoken dialect, e.g., for the Poqomchi' language there are recordings with western and eastern dialects.

$^{8}$ Specifically, we measure the correlation of the character frequency distribution for all pairs of the recordings and examine recordings with a correlation lower than 0.99 further.

Depending on the downstream task, we handle these cases differently: for language identification, we merge the different recordings regardless of writing script or dialect, for speech synthesis models, we choose one recording per dialect/script to avoid introducing additional speakers into the training data, and for automatic speech recognition, we combine all the recordings within the same script/dialect into one and treat them as different languages, e.g., srp-script:latin, srp-script:cyrillic.

Micro and Macro Language Distinction. When there is a micro and macro language distinction, then we generally keep micro languages as distinct languages. However, for languages which are part of benchmarks we use for evaluation, e.g., FLEURS [Conneau et al., 2022], we deviate from this policy if the respective benchmark only contains the macro language, by merging the micro languages. For example, Azerbaijani is a macro language and MMS-lab provides data for two associated micro languages, North Azerbaijani and South Azerbaijani. For ASR, our evaluation benchmarks also keep the same distinction and so we model both micro languages separately, however, for LID, one of our benchmarks, VoxLingua-107 [Valk and Alumäe, 2020], only contains the macro language, and therefore, for LID only, we merge both micro languages into a single macro language.

Recordings with Background Music. Some of the recordings contain background music and we refer to these as drama recordings. In our final MMS-lab dataset, 38% of languages are represented solely by a drama recording and 11% have both drama recordings and recordings without background music (non-drama recordings). For speech synthesis, we apply pre-processing to remove background music ( $§7$ ).

While this data source covers a lot of languages, it requires careful curation to make it usable for building high-quality models which presents unique challenges given the large number of languages. We detail the steps we take in the remainder of this section.

#### 3.1.2 Data Pre-processing

Speech. The original audio files are available in MP3 stereo format using a 22/24/44 kHz sampling rate. We convert all of them to a single channel and 16 kHz sampling rate.

Text Normalization. We design a generic text normalization pipeline that works well across the languages we consider. First, we perform NFKC normalization and lower case all characters. $^{9}$ NFKC normalization helps to make sure the character encoding is consistent. Next, we remove HTML tags such as "&gt;" or "nbsp;". We also remove punctuation and try to perform this carefully by including characters for which we are confident that they are in fact punctuation. $^{10}$

$^{10}$ We obtain an initial set of punctuation characters from the respective Unicode category.

$^{9}$ For example, there are two ways to represent Ç (Latin C with combining cedilla): splitting it into Latin capital C and combining cedilla (NFKD), or having a single Unicode character C with cedilla.

We noticed that some recordings have a relatively high rate of brackets in the text: our criteria is recordings where at least 3% of verses contain brackets which resulted in about 50 recordings. We listened to a few instances of each recording to verify whether the text in the brackets is present in the audio or not. In many cases, we noticed that the text in the brackets was not spoken and we removed the brackets and the text within.

![](images/126c4852d7239f358cb05c43f952b323c7b98cfd7f556984bdc6e09b950a426b.webp)  
Figure 3: Illustration of Data Alignment. Forced alignment enables segmenting audio recordings and corresponding text into smaller segments that can be used to train machine learning models.

#### 3.1.3 Scalable Forced Alignment

The chapter recordings from the data source can be up to 43 minutes long which cannot be directly used by current machine learning algorithms: we use Transformer models which require large amounts of GPU memory and their computational complexity is quadratic in the input size. We therefore segment the data into smaller units so it can be used by standard algorithms. Forced alignment determines which parts of the audio correspond to which parts of the text.

Given this alignment, the data can be segmented in different ways. In our case, we segment the data into individual verses which are typically a single sentence but can sometimes contain several sentences. The average duration of a verse is about 12 seconds. Figure 3 illustrates how the alignments enable creating verse-level audio segments for each chapter recording. In this section we detail how we perform efficient forced alignment on GPUs.

Generating Posterior Probabilities. Forced alignment requires posterior probabilities from an acoustic model which we use for alignment ( $\S3.1.4$ ). This acoustic model is a Transformer which requires substantial amounts of memory to store activations which makes it infeasible to use for long audio files. As a workaround, we chunk the audio files into 15 second segments, generate posterior probabilities for each audio frame using the alignment model, and then concatenate these posterior probabilities into a single matrix again. The acoustic model is trained with Connectionist Temporal Classification (CTC; Graves et al. 2006).

Forced Alignment using CTC. Next, we perform forced alignment which finds the most likely path in the posterior probabilities for a given input audio sequence of length T and a text transcription of length L. These posterior probabilities require $\mathcal{O}(T \times L)$ memory and a path will be of length T. This path is computed using the Viterbi algorithm. There are open source libraries implementing the algorithm on CPU [Kürzinger et al., 2020, Kahn et al., 2022], however, the CPU versions are slow to run, particularly on long recordings, as we will show below.

Efficient Forced Alignment on GPUs. In order to make force alignment efficient for our purpose, we implemented a GPU version that computes the Viterbi path memory in a memory efficient way. Storing all $\mathcal{O}(T \times L)$ forward values for the Viterbi algorithm is infeasible on GPUs due to memory constraints. We therefore only store forward values for the current and the previous time-step and regularly transfer the computed backtracking matrices to CPU memory. This reduces the required GPU memory to $\mathcal{O}(L)$ compared to $\mathcal{O}(T \times L)$ and enables forced alignment for very long audio sequences at high speed. Appendix A illustrates the algorithm and an implementation is available as part of TorchAudio [Yang et al., 2021]. $^{11}$

$^{11}$ https://github.com/pytorch/audio

![](images/f6a606fc2a5e90f7fca5b3812aaa5ab4021fc622211c407febbff8f323049a52.webp)  
Figure 4: Efficiency of Forced Alignment Implementations. The MMS implementation runs on GPU and can process long audio sequences in reasonable time compared to CPU alternatives.

![](images/0157f814b323533adb9dd8b7108c73f61fe4d71700d745ca11a2a24e2f0029a0.webp)  
Figure 5: Illustration of the $\langle\ast\rangle$ Token in Forced Alignment. We show the text to which we would like to align the audio at the top and what is actually spoken at the bottom in italics. Left: erroneous alignment when the provided text is incomplete. The word some is aligned incorrectly. Right: using $\langle\ast\rangle$ token at the beginning enables correct alignment of the provided text.

Figure 4 shows that the forced alignment implementation scales much better to longer sequences than CPU alternatives such as ctc-segmentation [Kürzinger et al., 2020], a popular segmentation library used in ESPNet [Watanabe et al., 2018], SpeechBrain [Ravanelli et al., 2021] and Flashlight [Kahn et al., 2022].

Robust Alignment for Noisy Transcripts. For many recordings, speakers introduce the chapter name and the version of the New Testament before reading the first verse, however, the corresponding text does not contain this information. This is problematic for forced alignment because the algorithm will still try to align the beginning of the audio to the text which can result in incorrect alignments. Another challenge is that numbers are generally spelled as digits in the text whereas our alignment model is trained on existing corpora which follow common practice of spelling numbers out fully ( $§3.1.4$ ). Spelling numbers out requires language-specific and hand-crafted tooling which is not available for the 1,107 languages we consider.

To enable robust alignment in both cases, we introduce a star token ( $\langle\ast\rangle$; Pratap et al. 2022, Cai et al. 2022) to which audio segments can be mapped if there is no good alternative in the text. $^{12}$ We insert $\langle\ast\rangle$ at the beginning of the text data of each chapter and replace numerical digits with $\langle\ast\rangle$ throughout. The posterior probability for this token is set to one. After alignment, we add back the original digits and the subsequent data filtering often removes segments where the audio contains additional information not present in the aligned text ( $\S3.1.6$ ). Figure 5 illustrates how adding the $\langle\ast\rangle$ token helps to improve alignment when the paired text does not cover the beginning of the audio.

$^{12}$ This is different from an OOV token or silence token in an HMM topology, which model a certain type of acoustic behavior and are independent from other in-vocabulary tokens.

<table><tr><td>Language</td><td>Text</td><td>uroman</td></tr><tr><td>Mandarin Chinese</td><td>你叫什么名字</td><td>nijiaoshenmemingzi</td></tr><tr><td>Hindi</td><td>आप कैसे हैं</td><td>aap kaise haim</td></tr><tr><td>Spanish</td><td>Qué música te gusta</td><td>Que musica te gusta</td></tr><tr><td>French</td><td>Je suis ravi de vous rencontrer</td><td>Je suis ravi de vous rencontrer</td></tr><tr><td>Arabic</td><td>مندوعي سروري مقالتك</td><td>mndwa&#x27;y srwry mqabltk</td></tr></table>

Table 1: Illustration of Text Encoding for Forced Alignment. Example outputs of uroman [Hermjakob et al., 2018].

#### 3.1.4 Initial Data Alignment

Acoustic Model. To perform the forced alignment, prior work typically uses acoustic models trained on data in the same language. For example, for the eight languages of the MLS dataset Pratap et al. [2020c] the authors used acoustic models trained on existing data for these languages. However, our setting includes many languages for which no datasets or acoustic models exist. We therefore train a multilingual acoustic model on FLEURS [Conneau et al., 2022] and CommonVoice 8.0 [Ardila et al., 2020] to learn a shared representation across languages which we hope to generalize to unseen languages. The multilingual model is based on fine-tuning XLS-R [Babu et al., 2022] using a total 8K hours of data covering 127 languages.

Text Encoding. The text data is represented using the uroman transliteration tool [Hermjakob et al., 2018] which maps different writing scripts to a common Latin script representation. $^{13}$ This is done using character descriptions based on Unicode tables and a large number of additional heuristics and it has language-specific romanization rules for some languages. Prior work [Black, 2019] used Unitran [Yoon et al., 2007, Qian et al., 2010, Black, 2019] which converts UTF-8 encoded text into a phonetic transcription in either WorldBet [Hieronymus, 1993] or X-SAMPA [Wells, 1995].

$^{13}$ https://www.isi.edu/~ulf/uroman.html

Inspired by Black [2019], we initially investigated X-SAMPA but found that uroman led to similar quality results and we decided to use uroman since it is easier to interpret compared to International Phonetic Alphabet (IPA) based symbols generated by Unitran. Table 1 shows some example outputs from uroman. We lowercase all the letters of the uroman output and retain only a to z characters as well as the apostrophe character to train acoustic models for forced alignment ( $§\ 3.1.3$ ).

#### 3.1.5 Improved Data Alignment

To improve the alignments, we use a subset of good-quality samples to train a new alignment model. Samples are selected based on a score which is the length-normalized difference between the probability of the forced alignment path $P(Y^{\text{aligned}} \mid X)$ and the probability of greedy decoding from the alignment model $P(Y^{\text{greedy}} \mid X)$. The former is constrained by the text used in the alignment and the latter is unconstrained. A large difference between these two quantities may indicate that the alignment is incorrect. $^{14}$ Concretely, the score is

$^{14}$ It may also indicate that the alignment model is of poor quality but in practice we found that the metric identifies many incorrect alignments.

$$
\frac {1}{T} \log P (Y ^ {a l i g n e d} \mid X) - \log P (Y ^ {g r e e d y} \mid X)\tag{1}
$$

where T is the length of the audio. The score can vary from -inf, indicating low quality samples, to 0, indicating high quality samples. After manual inspection of sample quality and their corresponding score for several languages, we select -0.2 as the threshold and choose samples with scores greater than this threshold. The improved alignment model is trained on a total of 31K hours in 1,130 languages which includes the data we used for the initial alignment model. $^{15}$ We use this new model to re-generate verse level alignments for our data.

$^{15}$ This model is available at https://github.com/facebookresearch/fairseq/tree/main/examples/mms

![](images/62b64ec75db4fdb5f70ca2f31ff8e8e978c83391b2cbab094e850975f78ef9bc.webp)  
Figure 6: MMS-lab: Amount of Speech Data across Languages. We show the size of the training data sets and name some of the 1,107 languages.

#### 3.1.6 Final Data Filtering

After generating the improved alignments, we noticed that some samples are still of low quality. Some recordings are not entirely faithful to the text and speakers sometimes add their own interpretation or paraphrase parts of the text. This will negatively impact ASR and TTS models trained on the data and we therefore perform a final data filtering step to improve data quality as much as possible.

We we train monolingual ASR models on half of the aligned samples of each recording, measure performance on the remaining half and remove samples which have a character error rate (CER) in excess of 10%. This removes about 1.7% of all samples across all languages.

High CER may be due to low quality samples in either half of the data, that is the training data of the ASR model or the data being evaluated. To help ensure we use recordings that are generally of good quality, we remove 3837 recordings which have CER in excess of 5% on the development set. We retain a total of 1,239 recordings covering 1,107 languages.

#### 3.1.7 Creating train/dev/test splits

The recordings often contain only a single speaker which makes it challenging to measure generalization performance of models trained on this data. This is why we evaluate models trained on MMS-lab data on existing benchmarks as much as possible in the remainder of this paper. The advantage of this is that it side steps the aforementioned issues and it also enables us to better understand how the data can be useful in other domains.

However, existing benchmarks only cover a small fraction of the languages in MMS-lab and in order to be able to develop models for all languages, we split the aligned recordings into train/dev/test splits. We aim to make the content of the splits as disjoint from each other as possible and use a similar split across different recordings. To do so, we try to use different books for each split and use the same books for each split across recordings and languages as much as possible.

Concretely, we use the book Mark (MRK) as development set, the book John (JHN) as test set and the remaining books for training. For the 147 recordings where not all 260 chapters are available, we deviate from this and make a best effort split by books depending on which books are available in the respective recording. In this case, we aim to have at least 10% of all available data in the development set and the test set each, or at most two hours of data in each set, whichever is less.

The final dataset contains 44.7K hours of paired speech data where we use 36.8K hours for training (82.3%), 3.5K hours for development (7.8%) and 4.4K hours for testing (9.9%). For each language, the train split contains an average of 32 hours (stddev=19), the dev split contains an average of 3.1 hours (stddev=1.8) and test split an average of 3.9 hours (stddev=2.3). Figure 6 shows the data distribution across languages.

![](images/77f3276636c50982815020e78dc71a80dbf424bb47bbc11e0328d6530ac73ba1.webp)  
Figure 7: MMS-unlab: Amount of Speech Data across Languages. We show the size of the training data sets and name a few of the 3,809 languages.

### 3.2 Unpaired Data for 3,809 Languages (MMS-unlab)

Data Source. The data source for this dataset is Global Recordings Network which provides recordings of Bible stories, evangelistic messages, scripture readings, and songs in more than 6,255 languages and dialects. $^{16}$ The audio files are not accompanied by a corresponding text transcription but the source makes clear which language is being spoken. We group the data by language, combining dialects of the same language resulting in a total of 3,860 languages and 9,345 hours of audio.

$^{16}$ https://globalrecordings.net/

Pre-processing. We convert the audio files to single channel and a sample rate of 16kHz. Next, we use inaSpeechSegmenter [Doukhan et al., 2018], a CNN-based audio segmentation model, to identify segments of speech, music, noise and silence in the audio. If two segments of speech are separated by intermediate segments containing music or noise, then we consider joining these segments if the intermediate segment is no longer than 20% of all segments together. This is to build samples that are of longer duration and still contain mostly speech. The remaining non-speech segments are discarded.

Next, we randomly split the speech segments into portions of between 5.5 and 30 seconds. This makes the data usable for training downstream models and creates a length distribution of the samples that is in line with other datasets such as FLEURS where the average sample length is about 12 seconds.

Dataset Split. Finally, we split the samples of each language randomly into 80% training data, 10% development data, and 10% test data. We also remove 51 languages for which we have less than 5 minutes of training data to ensure we have sufficient data to train models. The final dataset comprises a total of 7.7K hours of data in 3,809 languages. The training portion is 6.2K hours and there are 770 hours for the valid and test sets each. For each language, the train set contains an average of 97 minutes (stddev=177.4), and the dev/test sets contain an average of 12.1 minutes (stddev=22.3). Figure 7 shows the data distribution across languages.

### 3.3 Comparison to Existing Broad Coverage Approaches and Other Datasets

In this section, we present a comparison to two related studies which aimed to expand speech technology to many languages. The CMU Wilderness project [Black, 2019] also used New Testament data to build speech synthesis models for 699 languages ( $§3.3.1$ ) and ASR-2K [Li et al., 2022] focused on automatic speech recognition for nearly two thousand languages ( $§3.3.2$ ). Finally, we assess the viability of the new data for building machine learning models by comparing the performance of ASR models trained on MMS-lab to models trained on an existing dataset in an out-of-domain setting ( $§3.3.3$ ).

![](images/4d235ff57c7e1c01710b865dede7e7cb21403356c928b4cbc83d86691b582d48.webp)  
Figure 8: MMS-lab vs. CMU Wilderness. Character Error Rate of ASR models in English (eng), Portuguese (por) and Telugu (tel) on the FLEURS dev set.

![](images/b71604b3620c2558b10a47c3186ca659e9dc1c686b735fdf5bc8a385c2da0a3b.webp)  
Figure 9: MMS-lab vs. Common Voice. Character Error Rate on FLEURS dev set for ASR models trained on Common Voice (CV) data and MMS-lab data for 18 languages.

#### 3.3.1 CMU Wilderness Dataset

The most comparable prior work is the CMU Wilderness project which used data from similar sources [Black, 2019]. To better understand how our data creation process compares to their method, we conduct a best effort side-by-side reproduction of their process and use the resulting data to train monolingual ASR models under the same settings. $^{17}$

$^{17}$ We reproduced the data by following the steps outlined at https://github.com/festvox/datasets-CMU_Wilderness

To compare the effectiveness of their data creation method to ours ( $\S3.1$ ), we take the original data from our data source and apply either our protocol or the protocol of Black [2019]. For languages where multiple recordings exist, we only use the recordings used in the CMU Wilderness dataset to enable a better comparison. Next, we use the resulting data to fine-tune XLS-R models [Babu et al., 2022] for monolingual ASR and then measure accuracy in terms of character error rate on the FLEURS dev set.

Figure 8 shows that the MMS-lab data preparation process results in better quality ASR models compared to CMU Wilderness with improvements between 2.1%-4.7% CER, depending on the language. Our alignment procedure also retains a much larger amount of the training data compared to the CMU Wilderness protocol: for Telugu, there are 26.5 hours of data, MMS-lab retains 26.2 hours compared to 11.1 hours for the CMU Wilderness process. For English, we start with 17.3 hours, MMS-lab retains 17 hours vs. 10.6 hours for CMU Wilderness.

#### 3.3.2 ASR-2K

The most comparable multilingual ASR work to ours is ASR-2K [Li et al., 2022] which covers 1,909 languages. Their approach is based on mapping the output of an eight language multilingual model to appropriate phonemes for the language of interest. In contrast, MMS-lab has actual paired speech and text data.

ASR-2K reports average character error rate (CER) on 34 languages of Common Voice 6.0 and uses a language model for decoding. MMS-lab covers 22 out of these 34 languages and we use it to train monolingual ASR models without language models. The monolingual models trained on MMS-lab dataset obtain an average CER of 9.6 on 22 languages. ASR-2K reports CER 50.9 on 34 languages. While not a like for like comparison, this difference suggests that MMS-lab enables higher quality ASR models. We stress that this is a best effort comparison and does not enable strong conclusions. $^{18}$

$^{18}$ We could not obtain a per-language break down of the ASR-2K results.

#### 3.3.3 Other Existing Datasets

The MMS-lab covers a large number of languages but it also has potential downsides: it is both from a particular narrow domain and most recordings are from a single speaker. This may lead to poor performance on other domains or when the systems are applied to unseen speakers.

To get a better sense of both issues, we train monolingual ASR models by finetuning XLSR [Babu et al., 2022] on MMS-lab and evaluate these models on the FLEURS benchmark. For comparison, we train another set of ASR models on labeled data from Common Voice which is an existing dataset and does not have the aforementioned downsides: the domain is general and the data contains multiple speakers. We control the amount of training data of both datasets by using exactly ten hours of training data and one hour of development data from both datasets.

Figure 9 shows that models trained on CommonVoice perform better on 18 languages of FLEURS (average CER 9.3 vs. 12.2) but the models MMS-lab still enable good performance. $^{19}$ This is despite the fact that MMS-lab utterances are often from a single speaker and are from a very narrow domain. While there is certainly higher quality data for head languages, this result suggests that the quality of the MMS-lab data can enable high quality speech systems for a large number of other languages.

$^{19}$ Spanish (spa), Catalan (cat), Polish (pol), German (deu), Portoguese (por), Russian (rus), Ukrainian (ukr), Turkish (tur), Swahili (swh), French (fra), Dutch (nld), Farsi (fas), English (eng), Welsh (cym), Luganda (lug), Arabic (ara), Tamil (tam), Thai (tha).

## 4 Cross-lingual Self-supervised Speech Representation Learning

As a first step, we train a self-supervised model of speech representations on the data outlined above as well as other existing public corpora. We use wav2vec 2.0 for pre-training on unlabeled data which we later use as the basis for several downstream speech tasks (Baevski et al. 2020b; §4.1). The resulting models were pre-trained on 1,406 languages which is over four times the number of languages of known prior work (Zhang et al. 2023a; §4.2). The increased language coverage results in better performance for both ASR and LID compared to XLS-R (Babu et al. 2022; §4.3) which covered 128 languages and is publicly available.

### 4.1 Method: wav2vec 2.0 and XLS-R

Our work builds on Babu et al. [2022] who pretrain wav2vec models on data from multiple languages. The wav2vec project created a series of models for learning self-supervised speech representations [Schneider et al., 2019, Baevski et al., 2020a,b] from unlabeled speech data. The resulting models can then be used to solve downstream speech tasks by fine-tuning them on labeled data or by tackling these tasks without labeled data using unsupervised learning [Baevski et al., 2021, Liu et al., 2022].

The most prominent one is wav2vec 2.0 [Baevski et al., 2020b] which enables building speech recognition models with only ten minutes of labeled data and even no labeled data at all [Baevski et al., 2021]. The basic architecture of wav2vec 2.0 is as follows: a convolutional feature encoder $f: \mathcal{X} \mapsto \mathcal{Z}$ maps raw audio $\mathcal{X}$ to latent speech representations $z_1, \ldots, z_T$ which are input to a Transformer $g: \mathcal{Z} \mapsto \mathcal{C}$ to output context representations $c_1, \ldots, c_T$ [Baevski et al., 2020a]. Each $z_t$ represents 25ms of audio strided by 20ms and the Transformer architecture follows BERT [Vaswani et al., 2017, Devlin et al., 2019].

During training the feature encoder representations are discretized to $q_{1},\ldots,q_{T}$ with a quantization module $Z\mapsto Q$ to represent the targets in the objective. The quantization module uses a Gumbel softmax to choose entries from the codebooks and the chosen entries are concatenated [Jegou et al., 2011, Jang et al., 2016, Baevski et al., 2020a].

The model is trained by solving a contrastive task over masked feature encoder outputs. At training time, spans of ten time steps with random starting indices are masked. The objective requires identifying the true quantized latent $q_{t}$ for a masked time-step within a set of K = 100 distractors sampled from other masked time steps. The objective is augmented by a codebook diversity penalty to encourage the model to use all codebook entries [Dieleman et al., 2018].

<table><tr><td>Model</td><td>#langs</td><td>Datasets</td><td>B</td><td>M</td><td>F</td><td>A</td><td>#params</td></tr><tr><td colspan="8">Prior work</td></tr><tr><td>XLSR-53</td><td>53</td><td>MLS, CV, BBL</td><td>24</td><td>1024</td><td>4096</td><td>16</td><td>317M</td></tr><tr><td>VP-100K</td><td>23</td><td>VP-100K</td><td>24</td><td>1024</td><td>4096</td><td>16</td><td>317M</td></tr><tr><td>XLS-R (0.3B)</td><td>128</td><td>VP-400K, MLS, CV, VL, BBL</td><td>24</td><td>1024</td><td>4096</td><td>16</td><td>317M</td></tr><tr><td>XLS-R (1B)</td><td>128</td><td>VP-400K, MLS, CV, VL, BBL</td><td>48</td><td>1024</td><td>4096</td><td>16</td><td>965M</td></tr><tr><td>MMS (0.3B)</td><td>1,406</td><td>MMS-lab, FL, VP-400K, MLS, CV, VL, BBL</td><td>24</td><td>1024</td><td>4096</td><td>16</td><td>317M</td></tr><tr><td>MMS (1B)</td><td>1,406</td><td>MMS-lab, FL, VP-400K, MLS, CV, VL, BBL</td><td>48</td><td>1024</td><td>4096</td><td>16</td><td>965M</td></tr></table>

Table 2: Self-supervised Models. Details of our models including prior work: XLSR-53 [Conneau et al., 2020a], VP-100K [Wang et al., 2021], XLS-R [Babu et al., 2022] and the MMS models: the number of languages (#langs), pretraining data (Datasets), the number of Transformer blocks (B), the number of hidden states (M), the inner dimension of feed-forward blocks (F), the number of attention heads (A) and the total number of parameters (#params).

XLSR and XLS-R train wav2vec 2.0 on many different languages from several datasets to obtain cross-lingual representations [Conneau et al., 2020a, Babu et al., 2022]. In order to balance the training data, two data sampling steps are performed. First, for each dataset, we sample the data for the different languages L from a distribution $p_{l} \sim \left(\frac{n_{l}}{N}\right)^{\beta_{L}}$ where $l = 1, \ldots, L$, $n_{l}$ is the amount of unlabeled data for each language in the dataset, N is the total amount of training in the dataset, and $\beta_{L}$ is the upsampling factor which controls the trade-off between high- and low-resource languages during pretraining. Second, we balance the different datasets by treating each dataset as a language in the above sampling scheme with a sampling parameter $\beta_{D}$.

### 4.2 Pre-training Setup

Hyperparameters. We largely follow prior work in training cross-lingual wav2vec 2.0 models [Conneau et al., 2020a, Babu et al., 2022] and use the wav2vec 2.0 implementation available in fairseq [Ott et al., 2019] to train models with roughly 300M and 1B parameters (Table 2). To make efficient use of GPU memory, we use a fully sharded backend [Rajbhandari et al., 2021] as well as activation checkpointing [Chen et al., 2016] implemented in FairScale [Baines et al., 2021].

Our models are optimized with Adam [Kingma and Ba, 2015] and the learning rate is warmed up for the first 32K steps followed by polynomial decay to zero for the remainder of training. Training audio sequences are cropped to a maximum of 320K samples, or 20 seconds, and all models were pre-trained for a total of one million updates on A100 GPUs with 80GB of memory. The MMS (0.3B) model was trained with an effective batch size of 2.3 hours of data across 48 GPUs and the MMS (1B) model was trained with an effective batch size of 3.5 hours on 64 GPUs.

Data. The pre-training data covers about 491K hours in 1,406 languages. This data is drawn from six training corpora with different characteristics, including the corpora used in XLS-R [Babu et al., 2022]:

\- MMS-lab-U: 1,362 languages comprising 55K hours (§3.1).

\- Multilingual Librispech (MLS): 8 European languages of read books totaling 50K hours [Pratap et al., 2020c]

\- CommonVoice (CV): 89 languages totaling 8.8 hours of read Wikipedia text; we use v9.0 of the corpus [Ardila et al., 2020])

\- VoxLingua-107 (VL): 107 languages totaling 5.3K hours of YouTube content [Valk and Alumäe, 2020]

\- BABEL (BBL): 17 African and Asian languages totaling about 1K hours of conversational telephone data [Gales et al., 2014]

\- VoxPopuli (VP): 371K hours of unlabeled speech data in 23 languages derived from European Parliament event recordings [Wang et al., 2021]

Pre-training only uses the speech audio and none of the transcriptions and we balance the data following the strategy outlined in §4.1 using $\beta_{L} = \beta_{D} = 0.5$

![](images/24b408bbce3c066c930952cc414a5cfa47a5d2c0a1f088f57c0b6e6c2d5b6010.webp)  
Figure 10: MMS vs. XLS-R. Character error rate (CER) on 61 FLEURS languages when fine-tuning multilingual ASR models on MMS-lab data. We report average performance on FLEURS dev data.

![](images/c67914be950522a06d03109bbb79f631382cc59d533b9df1122f3061417c0bca.webp)  
Figure 11: MMS vs. XLS-R Breakdown. We show the absolute character error rate difference between multilingual ASR models based on XLS-R and MMS models with 1B parameters. Positive values indicate better performance of MMS and negative values better performance of XLS-R. Models are fine-tuned on MMS-lab data and evaluated on the development sets of 61 FLEURS languages.

### 4.3 Comparison to XLS-R

To better understand how the MMS models compare to XLS-R we fine-tuned both for automatic speech recognition on the 61 languages of the FLEURS benchmark for which MMS-lab provides training data. Models are evaluated without a language model and we report the average character error rate (CER) on FLEURS development data over all languages.

Figure 10 shows that the MMS models perform better: for the 300B size, MMS has 0.6 lower CER than XLS-R, and for the 1B size, the difference is 0.7 CER. More capacity helps to improve performance: for XLS-R the error rate decreases by 3.2 CER absolute when scaling the number of parameters from 300M to 1B and for MMS-lab there is a 3.0 CER improvement.

MMS pre-trains on over ten times the number of languages of XLS-R and this improves performance, particularly on low resource languages (Figure 11) such as Amharic (amh), Lao (lao) or Malayalam (mal). Compared to XLS-R, the pre-training data of MMS covers the following languages which improve: Chewa (nya), Fulah (ful) and Oromo (orm). However, improvements at low resource languages result in a small degradation in some of the high-resource languages such as English (eng) or Spanish (spa) but there are also other languages such as Tajik (tgjk) or Welsh (cym) which perform less well.

Equipped with this new pre-trained model we now investigate the use of MMS-lab and MMS-unlab for several downstream tasks.

## 5 Automatic Speech Recognition

We first turn to the task of transcribing speech in up to 1,107 different languages. We use the labeled dataset we collected ( $§3.1$ ) to fine-tune our pre-trained models ( $§4$ ) for ASR. We first outline our modeling approach ( $§5.1$ ) and then scale the number of languages for multilingual ASR from 61 to 1,107 in order to better understand the impact of supporting more languages ( $§5.2$ ). Next, we compare our models to existing multilingual work ( $§5.3$ ), and build robust multilingual models supporting 1,162 languages trained on several existing corpora as well as the MMS-lab data ( $§5.4$ ). Finally, we evaluate our multilingual models on all languages they support ( $§5.5$ ).

### 5.1 Modeling and Training Approach

We train multilingual speech recognition models by fine-tuning our pre-trained MMS (1B) model ( $§4$ ) using labeled data, similar to Baevski et al. [2020b]. To output transcriptions, we add a linear layer on top of the model which maps to an output vocabulary which is the set of letters in the labeled training data of all languages considered in a particular setting. Next, we fine-tune the entire model with the Connectionist Temporal Classification (CTC) criterion [Graves et al., 2006].

Optimization. We use Adam [Kingma and Ba, 2015] with exponential decay rates $\beta_{1} = 0.9$, $\beta_{2} = 0.98$ to train model weights using a tri-stage schedule where the learning rate is warmed up for the first $10\%$ of updates, held constant for the next $40\%$ updates, and then decayed in the final $50\%$ updates. We experimented with different learning rates ( $1 \times 10^{-4}$, $7 \times 10^{-4}$, $3 \times 10^{-4}$ $1 \times 10^{-5}$, $7 \times 10^{-6}$, $3 \times 10^{-6}$, $1 \times 10^{-6}$ ) and number of updates (50K, 100K, 200K, 300K). Unless otherwise mentioned, we fine-tune models for a total of 50K updates with a batch size of 0.8 hours of data using 16 A100 GPUs with 80GB of memory.

Language-specific Adapters, Head and Fine-Tuning (LSAH). In addition to training dense models which share all parameters across languages, we also consider adding adapter modules [Houlsby et al., 2019] to models where we use a different set of adapter weights for each language. Specifically, we introduce adapters at every block of the transformer, and the adapter is added after the last feed-forward block. The adapter module consists of a LayerNorm Ba et al. [2016] layer, a downward linear projection followed by a ReLU activation and an upward linear projection; the inner dimension of the projections is 16.

For each language, using an adapter increases the number of parameters by 2M or about 2% of the total number of parameters without adapters. We then perform a second stage of fine-tuning for each language where we introduce a randomly initialized linear layer mapping to the specific output vocabulary of a language in addition to language-specific adapter and fine-tune these additional parameters only for another 2K updates on the labeled data of the respective language.

### 5.2 Scaling Multilingual ASR to 1,107 Languages

We first analyze training multilingual ASR models with an increasing number of languages by scaling from 61 to 1,107 languages, roughly doubling the number of languages at every step. Models are trained on the labeled data of MMS-lab by fine-tuning the MMS (1B) pre-trained model ( $\S4$ ) and we consider training models with and without language specific adapters and output layers. Each setting is evaluated on the 61 FLEURS languages covered by MMS-lab (FLEURS-61) as well as the 49 languages of CommonVoice covered by MMS-lab (CV-49). Results are reported on the development sets of FLEURS and CommonVoice in terms of Character Error Rate without a language model.

Figure 12 shows that performance degrades quickly for dense models which have no language-specific parameters: for FLEURS-61, CER increases by 5.1 when moving from 61 to 1,107 languages and for CV-49, there is a 2.1 CER increase. This is mainly due to languages being confused with each other which results in large performance drops for certain languages. Language-specific parameters (LSAH) alleviate this issue and show only very little degradation (0.4 CER for FLEURS-61 and 0.2 CER for CV-49).

![](images/920fa5d1a4895cbb1c7960f6ddc7f160d3901e3619152b8ef05ee69d03be3fdc.webp)  
Number of Languages supported by Model

Figure 12: Scaling Multilingual ASR to 1,107 Languages. We fine-tune both dense and LSAH models with 61, 128, 256, 512 and 1,107 languages on MMS-lab data and show average CER on 61 languages of FLEURS and 49 languages of CommonVoice. LSAH models have language-specific adapter modules and output layers.

<table><tr><td rowspan="2"></td><td rowspan="2">#lang</td><td rowspan="2">labeled train data (h)</td><td colspan="2">FLEURS-54</td></tr><tr><td>dev</td><td>test</td></tr><tr><td colspan="5">Prior Work</td></tr><tr><td>Whisper medium</td><td>99</td><td>680K</td><td>-</td><td>50.1</td></tr><tr><td>Whisper large-v2</td><td>99</td><td>680K</td><td>-</td><td>44.3</td></tr><tr><td colspan="5">This Work</td></tr><tr><td>MMS</td><td>61</td><td>3K</td><td>20.9</td><td>20.7</td></tr><tr><td>MMS (LSAH)</td><td>61</td><td>3K</td><td>19.0</td><td>19.1</td></tr><tr><td>MMS</td><td>1,107</td><td>45K</td><td>24.8</td><td>24.8</td></tr><tr><td>MMS (LSAH)</td><td>1,107</td><td>45K</td><td>18.7</td><td>18.7</td></tr></table>

Table 3: Comparison to Whisper. We report average WER on the 54 languages of the FLEURS benchmark supported by both Whisper and MMS (FLEURS-54). MMS is a CTC-based model and to enable a fairer comparison we use n-gram models trained on web data when comparing to Whisper whose decoder is a neural sequence-model that serves as a language model and was trained on billions of web tokens.

In summary, this shows that scaling multilingual ASR models to over one thousand languages is feasible and that there is little performance degradation when coupled with language-specific parameters.

### 5.3 Comparison to Other Work

Next, we present comparisons to other recent related work on multilingual ASR: Whisper [Radford et al., 2022] uses large quantities of labeled web data to train a model supporting 99 languages ( $§5.3.1$ ) and Google USM [Zhang et al., 2023a] builds multilingual ASR models supporting 100 languages by pre-training on YouTube data ( $§5.3.2$ ).

#### 5.3.1 Whisper

Whisper is a multilingual model trained on 680K hours of weakly labeled audio data from the web and able to transcribe speech in 99 languages [Radford et al., 2022]. The model uses a sequence to sequence architecture [Sutskever et al., 2014] which has a neural sequence model as decoder that acts in part like a language model. The decoder has been trained on the target side text of the labeled training data which likely amounts to several billions of words of text from the web. $^{20}$

$^{20}$ Assuming 10K words of text per hour of paired speech data, the decoder was trained on about 6.8B words.

<table><tr><td rowspan="2"></td><td colspan="2">FLEURS-102</td></tr><tr><td>dev</td><td>test</td></tr><tr><td colspan="3">Prior Work</td></tr><tr><td>w2v-BERT [Chen et al., 2022]</td><td>-</td><td>12.3</td></tr><tr><td>Maestro-U [Chen et al., 2022]</td><td>-</td><td>8.7</td></tr><tr><td>USM [Zhang et al., 2023a]</td><td>-</td><td>6.9</td></tr><tr><td>USM-M [Zhang et al., 2023a]</td><td>-</td><td>6.5</td></tr><tr><td>USM-M-adapter [Zhang et al., 2023a]</td><td>-</td><td>6.7</td></tr><tr><td colspan="3">This Work</td></tr><tr><td>MMS FL-102 (LSFT) + LM</td><td>6.3</td><td>6.3</td></tr></table>

Table 4: Comparison to Google USM. We report average CER on the 102 languages of FLEURS and use n-gram models together with our CTC acoustic models. USM-M is an RNN-T model which uses both unlabeled text as well as labeled speech data during pre-training and for MMS we use unlabeled text to train language models for inference.

In contrast, MMS is a CTC model whose decoder is a simple linear layer mapping to a set of characters ( $\S5.1$ ). When comparing CTC models to models with sequence-model based decoders, the former are typically paired with an external language model to enable a fairer comparison. We therefore train simple n-gram models on web data (Common Crawl) for each language and use it during inference time (CC LM; Heafield 2011, Conneau et al. 2020b, NLLB\_Team et al. 2022); Appendix B details the training procedure. We evaluate both models on the 54 languages of FLEURS supported by both Whisper and MMS (FLEURS-54) and report word error rate except for Thai, Lao, Burmese and Khmer where we use character error rate. $^{21}$

$^{21}$ We follow Whisper’s evaluation methodology but add Khmer to the list of languages where evaluation is in terms of CER because there is no standard tokenization we are aware of.

The results (Table 3) show that MMS reduces the word error rate of Whisper by a relative 58% while supporting over 11 times the number of languages. Moreover, MMS was trained on 44.7K hours of labeled data compared to 680K for Whisper. $^{22}$ A reduced version of MMS trained on 61 languages can still outperform Whisper to a similar degree while being trained on only about 3K hours of labeled training data. Overall, MMS (LSAH) outperforms Whisper on 31 out of the 54 languages. Appendix C provides a per-language breakdown of the results.

$^{22}$ The non-English portion of the Whisper training data is still 117K hours and covers less than 100 languages, while MMS-lab is less than half the size and covers 11 times the number of languages.

#### 5.3.2 Google USM

This model is pre-trained on 12M hours of proprietary YouTube audio spanning 300 languages and then fine-tuned to perform ASR for up to 100 languages on a labeled dataset of 90K hours [Zhang et al., 2023a] which results in large improvements over Whisper. $^{23}$ In a best effort comparison, we adopt the USM setup where the authors fine-tune their pre-trained model on the labeled FLEURS data. We follow the same training regime as outlined above ( $§5.1$ ) but fine-tune this model for a total of 300K updates. Results are in terms of character error rate. $^{24}$

$^{24}$ Zhang et al. [2023a] did not perform any additional pre-processing on the reference transcriptions when reporting CER which enables a comparison to their results [Yu Zhang, personal communication 5 May 2023].

$^{23}$ We were not able to obtain the list of languages involved in their comparison to Whisper and therefore resort to a comparison not involving the labeled YouTube data. This has the downside of removing the impact of the labeled datasets of each approach in the comparison.

There are several important differences between their approach and MMS: first, USM uses an RNN-T model [Chan et al., 2015] which has a built-in neural language model while as MMS is a CTC-based acoustic model. $^{25}$ Second, some of the USM models were pre-trained on large quantities of unlabeled text as well as 20K hours of labeled audio data (USM-M/USM-M-adapter) while as MMS is pre-trained only on unlabeled speech data.

$^{25}$ RNN-T may benefit particularly from pre-training on unlabeled text data in the case of USM-M, effectively training a strong neural language model.

<table><tr><td></td><td>#lang</td><td>FLEURS</td><td>CV</td><td>VP</td><td>MLS</td></tr><tr><td colspan="6">Prior Work</td></tr><tr><td>VoxPopuli [Wang et al., 2021]</td><td>1</td><td></td><td></td><td>15.3</td><td></td></tr><tr><td>Maestro [Chen et al., 2022]</td><td>14</td><td></td><td></td><td>8.1</td><td></td></tr><tr><td>RNN-T 1B [Li et al., 2021]</td><td>15</td><td></td><td></td><td></td><td>7.9</td></tr><tr><td>Whisper [Radford et al., 2022]</td><td>99</td><td></td><td></td><td>13.6*</td><td>7.3*</td></tr><tr><td>ML-IO [Tjandra et al., 2022b]</td><td>70</td><td></td><td></td><td></td><td>7.5</td></tr><tr><td>USM-M [Zhang et al., 2023a]</td><td>102</td><td>6.5</td><td></td><td></td><td></td></tr><tr><td colspan="6">This Work - Single-Domain training</td></tr><tr><td>FL</td><td>102</td><td>6.4</td><td></td><td></td><td></td></tr><tr><td>CV</td><td>76</td><td></td><td>19.7</td><td></td><td></td></tr><tr><td>VP</td><td>14</td><td></td><td></td><td>10.3</td><td></td></tr><tr><td>MLS</td><td>8</td><td></td><td></td><td></td><td>8.7</td></tr><tr><td colspan="6">This Work - Multi-Domain training</td></tr><tr><td>MMS-lab+FL+CV+VP+MLS</td><td>1,162</td><td>6.2</td><td>19.6</td><td>10.6</td><td>9.0</td></tr></table>

Table 5: Evaluation of MMS on Multilingual Benchmarks. MMS is fine-tuned on MMS-lab, FLEURS, CommonVoice, Voxpopuli and MLS. We report CER on FLEURS and WER on the other benchmarks. Results are averaged over all languages of a benchmark and (\*) indicates results with a different data normalization which does not enable a strict comparison to other results [Radford et al., 2022]. Our models use n-gram language models trained on Common Crawl during inference. For each approach, we show the number of languages an individual models supports and some prior results are based on multiple models, e.g., Wang et al. [2021].

To enable a fairer comparison, we use n-gram language models trained on unlabeled text during inference: for each language, we use either an n-gram model trained on CommonCrawl or a model trained on the transcriptions of the FLEURS training set, depending on dev set performance and data availability. Appendix B details the training procedure.

Table 4 shows that MMS performs very competitively compared to USM. We note that the approaches have significant differences in the model architecture and uses of unlabeled/labeled data, however, we believe that the result convinces the reader that a simple CTC model paired with n-gram models can perform very competitively to more advanced architectures and more elaborate pre-training procedures. Appendix D shows a per-language breakdown of the results.

### 5.4 Robust Multilingual ASR Models

In this section, we turn to building multilingual ASR models on data from multiple domains following a similar approach as prior work for English-only models [Likhomanenko et al., 2020, Chan et al., 2021, Hsu et al., 2021]. We fine-tune the pre-trained MMS (1B) model on MMS-lab, FLEURS, CommonVoice, VoxPopuli, and MLS data to support 1,162 language and perform 300K updates; we denote this as multi-domain training. During fine-tuning, the data of each language and dataset is balanced similar to pre-training ( $\S4.2$; using $\beta_{D}=0$ and $\beta_{L}=0.3$ ). The validation set for this model is the concatenation of the dev sets of each dataset for every language.

We evaluate this single model on FLEURS, CommonVoice, VoxPopuli and MLS. For FLEURS we measure average CER on the 102 languages of FLEURS, for CommonVoice WER over 76 languages, for VoxPopuli WER over 14 languages and for MLS WER over eight languages. We also fine-tune MMS (1B) on each benchmark individually (single-domain training). $^{26}$ During inference, we use n-gram models trained on CommonCrawl data.

$^{26}$ Models trained on FLEURS data were trained for 300K updates, for MLS models we found 50k updates to work well, CommonVoice and VoxPopuli models were trained for 200K updates.

Table 5 shows that the multi-domain model (MMS-lab+FL+CV+VP+MLS) can perform very competitively in several settings: For both FLEURS and CommonVoice it outperforms prior work as well the single-domain baselines and for VoxPopuli and MLS it is slightly worse than the single-domain baselines. For VoxPopuli, the MMS model it is outperformed by Maestro which supports a much smaller number of languages and on MLS other approaches are better which attribute to a focus on fewer languages. Whisper results are not strictly comparable due to the different normalization but it appears to perform better on MLS due to a focus on head languages. Overall, this demonstrates that a combined model supporting well over 1,000 languages can perform in aggregate competitively on a range of benchmarks.

<table><tr><td></td><td>#lang</td><td>CER</td><td>CER ≤ 5</td><td>%</td></tr><tr><td>Asia</td><td>335</td><td>1.6 ± 0.1</td><td>330</td><td>99%</td></tr><tr><td>South America</td><td>136</td><td>1.5 ± 0.2</td><td>132</td><td>97%</td></tr><tr><td>North America</td><td>144</td><td>2.2 ± 0.2</td><td>139</td><td>97%</td></tr><tr><td>Europe</td><td>41</td><td>1.7 ± 0.4</td><td>40</td><td>98%</td></tr><tr><td>Africa</td><td>363</td><td>2.9 ± 0.2</td><td>331</td><td>91%</td></tr><tr><td>Pacific</td><td>88</td><td>1.7 ± 0.5</td><td>87</td><td>99%</td></tr><tr><td></td><td>1,107</td><td>2.1 ± 0.1</td><td>1,059</td><td>96%</td></tr></table>

Table 6: ASR Evaluation on 1,107 Languages. We evaluate the MMS multi-domain model trained on MMS-lab, FLEURS, CommonVoice, VoxPopuli, and MLS supporting 1,162 languages ( $\S5.4$ ) Results are in terms of the average character error rate on the MMS-lab test sets for the languages of different geographical regions. We also show the number of languages for which the model achieves CER less than five, indicating systems which on average produce no more than one incorrect character every twenty characters. All results are shown with confidence interval 95%.

### 5.5 Evaluation on 1,107 Languages

Finally, we evaluate the multi-domain model trained on MMS-lab, FLEURS, CommonVoice, Vox-Populi and MLS on the test sets of all 1,107 languages in MMS-lab. We measure character error rate and group languages into six geographical regions covered by MMS-lab: Asia, North America, South America, Europe, Africa and the Pacific region. In order to get a broader sense of quality, we measure the number of languages for which CER $\leq$ 5. This indicates for how many languages the model makes on average no more than one error in twenty characters. While this measure is very coarse, it enables us to get a sense of quality across such a large number of languages.

Table 6 shows that our model meets the CER quality threshold for 96% of the 1,107 languages. The region with the lowest rate is Africa at 91% and we attribute this in part to different writing scripts. We note that this metric is by far not perfect as it imposes the same threshold for every language which may not be appropriate due to different character sets etc. Also, many of the recordings in MMS-lab are single speaker which means that both the training data and the test data contains utterances with the same voice for a particular language. While this makes evaluation challenging, we hope that this analysis gives a sense that the model can be used to transcribe a wide variety of languages.

## 6 Language Identification

Language Identification (LID) is the task of determining the language which is spoken in a given utterance. This has several important applications: despite much work on multilingual speech recognition [Burget et al., 2010, Lin et al., 2009, Heigold et al., 2013, Bourlard et al., 2011, Cho et al., 2018, Toshniwal et al., 2018, Kannan et al., 2019, Li et al., 2019, Pratap et al., 2020b], many deployed systems are still trained on data in a single language despite the need to transcribe speech in different languages. It is therefore crucial to route utterances to the correct system and this routing depends on an LID model. Moreover, much work on mining speech data from the web relies on LID, including some of the most recent large-scale weakly-supervised work [Radford et al., 2022]. Training a language identification system requires speech data for which the spoken language is known, however, the most diverse public corpora span no more than about 100 languages [Valk and Alumäe, 2020, Conneau et al., 2022].

In this section, we first describe our methodology to build LID models ( $\S6.1$ ), then evaluate the feasibility of training LID systems using MMS-lab-U and MMS-unlab data compared data from existing corpora ( $§6.2$ ) and then build LID models with 40x more languages compared to existing systems ( $§6.3$ ). $^{27}$

$^{27}$ Note that we use MMS-lab-U instead of MMS-lab because it supports more languages and we do not require the data to be paired with transcriptions for LID (§3.1.1).

![](images/8c5674ad78b1ff47a92f8f5d0f5a92974b07669262d8a5014b1c33485d326a42.webp)  
Figure 13: LID Performance with Different Training Datasets. Models trained on MMS-lab-U+unlab are very competitive to models trained on existing data (FLEURS, VoxLingua-107) when evaluated out-of-domain (comparison in dashed line). We train models on data from MMS-lab-U, MMS-unlab, FLEURS and VoxLingua-107 on a common subset of 72 languages and evaluate on FLEURS and VoxLingua-107.

### 6.1 Training Setup

We train models by fine-tuning the MMS (1B) pre-trained model ( $\S4.2$ ) for language identification. This is done by stacking a linear classifier on top of the pre-trained model, which maps to the set of possible languages for a particular task, followed by fine-tuning all parameters, including the pre-trained model.

We optimize models with Adam with exponential decay rates $\beta_{1}=0.9$ and $\beta_{2}=0.98$ and a tri-state learning rate schedule where the learning rate is warmed up for the first 10% of updates, held constant for the next 40% and then linearly decayed for the remainder of training [Kingma and Ba, 2015]. During development, we experiment with different hyper-parameters and perform final model selection based on development set accuracy. We experiment with different learning rates ( $1\times10^{-5}$, $3\times10^{-5}$, $3\times10^{-6}$, $5\times10^{-6}$, $7\times10^{-6}$ ), training updates (10K, 20K, 30K, 40K, 50K) and batch sizes (1.5min, 3min, 6min). We train models on 16 GPUs.

To balance the different languages and corpora during training, we first balance the data of every language in the different corpora, using sampling parameter $\beta_{L}$. This is followed by balancing each language using the resampled data of the first step, using sampling parameter $\beta_{D}$ with the sampling distribution outlined in §4.1. We experiment with $\beta_{L}$ and $\beta_{D}$ settings 0, 0.3, 0.5, 0.7 and 1.

When we train models on multiple datasets, then we use a development set containing up to 30 minutes of data for each language and we sample an equal amount of data from each corpus. For models supporting 1K, 2K or 4K languages, we reduce the amount of data per language to 15 min, 7min and 3min to enable faster development.

### 6.2 Comparison to Existing Datasets

We first assess the effectiveness of training LID models on MMS-lab-U and MMS-unlab data compared to existing LID training data (FLEURS, VoxLingua-107). Performance is evaluated both on the FLEURS and VoxLingua-107 benchmarks. In this setting, FLEURS and VoxLingua-107 models are at an advantage because there is no domain shift compared to systems trained on MMS-lab-U and MMS-unlab data.

We are particularly interested in the setting where models trained on existing corpora are evaluated out-of-domain, i.e., the performance of a model trained on VoxLingua-107 evaluated on FLEURS or a model trained on FLEURS evaluated on VoxLingua-107 data, and how this compares to models trained on MMS-lab-U/MMS-unlab. To enable a controlled comparison, we report LID accuracy on the 72 languages supported by all considered datasets and train only on data of these languages.

<table><tr><td rowspan="2"></td><td rowspan="2">#lang</td><td colspan="2">in-domain</td><td colspan="2">out-of-domain</td></tr><tr><td>FLEURS(102 lang.)</td><td>VL(33 lang.)</td><td>BABEL(23 lang.)</td><td>VoxPopuli(25 lang.)</td></tr><tr><td colspan="6">Prior Work</td></tr><tr><td>mSLAM [Bapna et al., 2022b]</td><td>102</td><td>77.7</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Whisper [Radford et al., 2022]</td><td>82</td><td>64.5</td><td>-</td><td>-</td><td>-</td></tr><tr><td>ASRL [Chen et al., 2023]</td><td>102</td><td>95.9</td><td>-</td><td>-</td><td>-</td></tr><tr><td>XLS-R [Babu et al., 2022]</td><td>107</td><td>-</td><td>94.3</td><td>-</td><td>-</td></tr><tr><td>SpeechBrain [Ravanelli et al., 2021]</td><td>107</td><td>-</td><td>93.3</td><td>-</td><td>-</td></tr><tr><td>AmberNet [Jia et al., 2022]</td><td>107</td><td>-</td><td>95.3</td><td>-</td><td>-</td></tr><tr><td colspan="6">Our Baselines (based on existing datasets)</td></tr><tr><td>MMS (FL)</td><td>102</td><td>96.2</td><td>-</td><td>-</td><td>-</td></tr><tr><td>MMS (VL)</td><td>107</td><td>-</td><td>94.7</td><td>-</td><td>-</td></tr><tr><td>MMS (FL + VL)</td><td>126</td><td>97.4</td><td>94.3</td><td>78</td><td>87.8</td></tr><tr><td colspan="6">This Work</td></tr><tr><td>MMS (MMS-lab-U+unlab+FL+VL)</td><td>126</td><td>97.5</td><td>93.9</td><td>84.1</td><td>87.3</td></tr><tr><td></td><td>256</td><td>97.2</td><td>93.4</td><td>80.1</td><td>87.6</td></tr><tr><td></td><td>512</td><td>96.8</td><td>92.9</td><td>81.6</td><td>85.6</td></tr><tr><td></td><td>1,024</td><td>97</td><td>92.8</td><td>80.5</td><td>86.2</td></tr><tr><td></td><td>2,048</td><td>97.3</td><td>92.8</td><td>81.5</td><td>86.6</td></tr><tr><td></td><td>4,017</td><td>97.2</td><td>93.9</td><td>80.5</td><td>87.1</td></tr></table>

Table 7: Scaling LID to 4,017 Languages. We show test accuracy of LID models trained on an increasing number of languages using data from FLEURS (FL), VoxLingua-107 (VL) and MMS-lab-U+unlab; smaller language subsets are included in the larger subsets. There is little performance degradation when scaling to more languages. We also show results from the literature as well as baselines trained only on FL or VL.

The results (Figure 13) show that MMS-lab-U+unlab enables LID with slightly lower performance compared to systems trained on existing datasets when both are evaluated out-of-domain: on FLEURS evaluation data the gap is 2.1% compared to a VoxLingua-107 model and on VoxLingua-107 evaluation data MMS-lab-U+unlab trails a FLEURS model by 1.6%. Combining MMS-lab-U and MMS-unlab works particularly well as MMS-unlab is more varied which improves performance. Naturally, models trained on in-domain training data (FLEURS or VoxLingua-107) perform best. We conclude that MMS-lab-U and MMS-unlab enable good quality LID models while enabling LID for many more languages as we will demonstrate next.

### 6.3 Scaling Language Identification to 4,017 Languages

Next, we scale spoken language identification from about 100 languages to 4,017 languages by combining MMS-lab-U, MMS-unlab, FLEURS, and VoxLingua-107 data. Our primary goal is to understand how accuracy is impacted as models support more and more languages. We start with 126 languages, the union of the languages in both FLEURS and VoxLingua-107, and then add languages from MMS-lab-U+unlab, roughly doubling the number of languages at every experiment. Languages are sorted by descending speaker count and we add the most spoken languages first. $^{28}$

$^{28}$ We obtain the number of speakers of each language from https://www.ethnologue.com

Performance is evaluated on FLEURS and VoxLingua-107 which is in-domain with respect to the models we train. To get a sense of how the models perform on domains not seen in the training data, we also evaluate on two other datasets which are out-of-domain with respect to the training data domain: first, BABEL is conversational telephone speech data and we evaluate on 23 African and Asian languages [Gales et al., 2014]. $^{29}$ Second, VoxPopuli [Wang et al., 2021] consists of parliamentary speech in 25 languages from the European parliament. We evaluate on 2.5 hours of data for each language sampled from the VoxPopuli unlabeled data portion.

$^{29}$ Amharic, Assamese, Bengali, Cantonese, Cebuano, Georgian, Guarani, Haitian Creole, Igbo, Javanese, Kazakh, Lao, Lithuanian, Dholuo, Mongolian, Pashto, Swahili, Tagalog, Tamil, Telugu, Turkish, Vietnamese, Zulu. We evaluate on test utterances longer than 10 seconds.

Table 7 shows that MMS models scale very well: increasing the number of languages from 126 to 4,017 results in a modest performance drop of just 0.3% on FLEURS and no drop on VoxLingua-107. Out-of-domain we observe a drop of 3.6% on BABEL and 0.2% on VoxPopuli. The results are also competitive to models trained only on in-domain data: On FLEURS evaluation data, the 4,017 language MMS model performs 1% better than the baseline trained only on FLEURS data and is only 0.2% behind the baseline trained on both FLEURS and VoxLingua-107. On VoxLingua-107 evaluation data, the gap is 0.4-0.8%. This shows that scaling LID to 4,017 can result in models with competitive performance to models trained on much fewer languages.

## 7 Speech Synthesis

As a final downstream task we consider speech synthesis or text-to-speech (TTS) where models output speech for a corresponding input text. Most prior work focuses on English using clean corpora and high quality phonemizers [Tan et al., 2021]. These resources are only available for a small number of languages which is why expanding TTS to 1,107 languages requires different choices. Black [2019] built TTS systems for 699 languages using data from a similar source as MMS-lab. Encouraged by our initial results indicating higher quality data ( $§3.3.1$ ), we extend their work by building models for 1,107 languages.

We first describe the model architecture on which we build ( $§7.1$ ), how we pre-process the data to train TTS models ( $§7.2$ ) and how we evaluate our models ( $§7.3$ ). Next, we present an ablation of our design choices compared to a highly optimized setup used for English ( $§7.4$ ). We also measure performance when synthesizing out-of-domain data for 61 languages of the FLEURS benchmark ( $§7.5$ ), and finally present results for all 1,107 languages ( $§7.6$ ).

### 7.1 Text-To-Speech Model

Our Text-to-Speech (TTS) model is based on VITS [Kim et al., 2021], which is one of the state-of-the-art TTS approaches. While VITS has previously been applied in a multilingual setting for English, Portuguese, and French [Casanova et al., 2022], we scale it to 1,107 languages.

VITS is an end-to-end speech generation network that predicts the raw speech waveform from a text sequence. It can be viewed as a conditional variational auto-encoder (VAE; Kingma and Welling 2013) that estimates audio features based on the input text. The spectrogram-based acoustic features are generated by a flow-based sub-network, which includes multiple affine coupling layers [Dinh et al., 2017] and a text encoder. The waveform is decoded using a stack of transposed convolutional layers that have been adapted from HiFi-GAN [Kong et al., 2020]. The model is trained end-to-end with a combination of losses derived from variational lower bound and adversarial training. During inference, the text encodings are upsampled based on an internal duration prediction module and then mapped into the waveform using a cascade of the flow module and HiFi-GAN decoder.

We train separate VITS models for each language. Most of our hyperparameters are identical to the VITS model trained on LJSpeech [Ito and Johnson, 2017, Kim et al., 2021] except for these differences: Instead of training the model for 800K steps, we train each model for 100K steps using eight V100-GPUs with a batch size of 64 per GPU. This setup was only slightly worse than the original configuration but reduced training time by approximately eight times which made training a large number of TTS systems feasible ( $\S7.3$ ). We experimented with different learning rate settings and found that the original learning rate schedule of VITS worked best.

### 7.2 Text and Speech Data Pre-processing

Data Selection. To train models we use the MMS-lab dataset which provides paired speech and text data. For most languages we have a single recording of the New Testament, however, for 99 languages multiple recordings are available ( $§3.1.1$ ). For these languages, we choose a single recording in order to avoid introducing additional speakers into the training data. To choose a recording, we train ASR models on the data and select the recording based on which the corresponding ASR model achieves the lowest CER on a held-out set of an out-of-domain evaluation set. If no out-of-domain evaluation set is available, we choose a random recording. Finally, if there are both drama and non-drama recordings, then we consider only non-drama recordings.

Text Representations. Most current TTS models convert text to phonemes using grapheme-to-phoneme tools such as g2p [Park and Kim, 2019] which rely on a lexicon to map input characters to phonetic representations. However, such lexicons are not available for most low resource languages since they require manual annotation. In order to scale TTS to over one thousand languages, we represent the input text as individual letters for languages with a small vocabulary. For languages with 200 or more characters, we use a uroman encoding (Hermjakob et al. 2018; §3.1.4). We validated this strategy on the languages of FLEURS where found that letter-based models outperform uroman-based systems across all languages, except for Amharic and Korean, which both have large character sets of between 200-1,000 characters. We therefore used this mixed strategy. $^{30}$

$^{30}$ For all 1,107 languages, the following languages use a uroman encoding: Amharic, Gumuz, Korean, Sebat Bet Gurage and Tigrinya.

Speech Data Pre-processing. For drama recordings, we remove background music to enhance the quality of TTS models. We use a denoiser model [Defossez et al., 2020] to remove background music. We also noticed that some utterances contain multiple speakers, usually voicing different characters in the read stories. We use a simple heuristic to detect those utterances and remove them from the training data. The heuristic computes the variance of the pitch on voiced frames and removes utterances with high variance in the pitch; the pitch estimation is based on Mauch and Dixon [2014]. We found that removing 15% of the utterances with the highest pitch variance in each recording removed many multi-speaker utterances.

### 7.3 Evaluation Methodology

Evaluation of speech synthesis is not straightforward even in the most researched English setting comprising a clean corpus with single speaker data [Ito and Johnson, 2017] and expanding evaluation to a large number of languages poses additional challenges. Similar to prior work, we rely on both automatic metrics (MCD and ASR) and human studies which we detail next.

Mel-Cepstral Distortion (MCD). Mel-cepstral distortion is an automatic metric which measures the closeness of synthesized speech to a human utterance for the same text in terms of the warping distance of mel frequency cepstral coefficients. There are two disadvantages of MCD: first, it is only meaningful when the voice and prosody of the speaker as well as recording conditions in the training data matches the evaluation data because the mel cepstral sequences are sensitive to these aspects. This prevents evaluation on data outside the MMS-lab domain. Second, it is not well suited to measuring the intelligibility of the TTS output. We address the former by focusing MCD evaluation on MMS-lab data and the latter via the next metric.

Automatic speech recognition (ASR). Transcribing the synthesized speech with automatic speech recognition and then measuring the error rate has the potential to address both issues of MCD: it can be measured on evaluation sets which are out-of-domain and it captures the content of the synthesized speech. Specifically, we synthesize both in-domain data from the MMS-lab evaluation sets as well as out-of-domain data from the FLEURS corpus. Next, we apply ASR models and compute CER of the ASR model output with respect to the input text of the TTS system. Low CER indicates that the TTS model is able to capture the content of the input text. Unless otherwise stated, we use ASR models trained on FLEURS data.

Mean Opinion Score (MOS). Finally, we evaluate models using MOS and because it is very hard to find human raters proficient for a large number of languages, we ask raters to judge the fidelity of the synthesized samples together with how natural the speech sounds. We rely on ASR to get a sense of how much of the content is preserved in the TTS outputs and consider the MOS score for generation quality and naturalness. We evaluate 50 samples per method of each language, collect ten judgements per sample and ask raters to judge the quality from 1 (lowest quality) to 5 (highest quality). Results are reported in terms of the mean score as well as the 95% confidence interval. We use the CrowdMOS [Ribeiro et al., 2011] package with the recommended recipes for detecting and discarding inaccurate ratings. We do not require raters to be able to speak the respective language (except for English) as it is very hard to find raters that speak all the languages we consider. We rely on the ASR error rate to get a sense of content preservation in the TTS models.

<table><tr><td>train</td><td>train</td><td>text</td><td colspan="3">ASR (CER)</td><td colspan="3">MOS</td></tr><tr><td>upd</td><td>data</td><td>repr.</td><td>MMS-lab</td><td>LJS</td><td>FLEURS</td><td>MMS-lab</td><td>LJS</td><td>FLEURS</td></tr><tr><td colspan="3">Natural speech</td><td>4.4</td><td>4.3</td><td>9.3</td><td> $3.89 \pm 0.06$ </td><td> $3.96 \pm 0.06$ </td><td> $3.37 \pm 0.07$ </td></tr><tr><td>800K</td><td>LJS</td><td>phon.</td><td>5.5</td><td>4.9</td><td>5.9</td><td> $3.87 \pm 0.08$ </td><td> $3.82 \pm 0.06$ </td><td> $3.73 \pm 0.07$ </td></tr><tr><td>100K</td><td>LJS</td><td>phon.</td><td>6.3</td><td>4.9</td><td>6.3</td><td> $3.64 \pm 0.09$ </td><td> $3.74 \pm 0.07$ </td><td> $3.66 \pm 0.07$ </td></tr><tr><td>100K</td><td>MMS-lab</td><td>phon.</td><td>7.2</td><td>6.8</td><td>7.9</td><td> $3.68 \pm 0.07$ </td><td> $3.51 \pm 0.08$ </td><td> $3.54 \pm 0.07$ </td></tr><tr><td>100K</td><td>MMS-lab</td><td>chars</td><td>7.2</td><td>9.2</td><td>10.0</td><td> $3.58 \pm 0.08$ </td><td> $3.45 \pm 0.08$ </td><td> $3.34 \pm 0.09$ </td></tr></table>

Table 8: Ablation of Training Setup. Our design choices (last row) lead to a moderate quality reduction compared to the standard VITS setup (second row) but enable scaling TTS to 1,107 languages. The standard VITS setting performs 800K training updates on clean LJSpeech data using a high quality phonemizer while as MMS is trained on MMS-lab data for fewer updates and with characters. Natural speech results are based on the human utterances of each dataset. We report ASR CER and MOS scores from a human study with confidence interval 95% on the English development sets of MMS-lab, LJSpeech and FLEURS.

<table><tr><td rowspan="2"></td><td colspan="3">ASR (CER)</td><td colspan="3">MOS</td></tr><tr><td>MMS-lab</td><td>LJS</td><td>FLEURS</td><td>MMS-lab</td><td>LJS</td><td>FLEURS</td></tr><tr><td>Natural speech</td><td>4.4</td><td>4.3</td><td>9.3</td><td> $3.89 \pm 0.06$ </td><td> $3.96 \pm 0.06$ </td><td> $3.37 \pm 0.07$ </td></tr><tr><td>no background music</td><td>7.2</td><td>9.2</td><td>10.0</td><td> $3.51 \pm 0.07$ </td><td> $3.52 \pm 0.08$ </td><td> $3.41 \pm 0.09$ </td></tr><tr><td>background music</td><td>11.8</td><td>15.6</td><td>16.1</td><td> $3.24 \pm 0.08$ </td><td> $2.98 \pm 0.08$ </td><td> $3.01 \pm 0.08$ </td></tr><tr><td>+ denoise</td><td>10.8</td><td>13.2</td><td>14.4</td><td> $3.32 \pm 0.08$ </td><td> $3.18 \pm 0.07$ </td><td> $3.16 \pm 0.08$ </td></tr><tr><td>+ denoise + filter</td><td>7.8</td><td>10.8</td><td>11.9</td><td> $3.47 \pm 0.07$ </td><td> $3.32 \pm 0.08$ </td><td> $3.12 \pm 0.07$ </td></tr></table>

Table 9: Ablation of Building TTS Models using Data with Background Music. Curating the training data containing background music results in TTS systems which approach the performance of models trained on recordings without background music. We show MOS ratings as well as ASR CER on three different benchmarks for English data for the development sets of MMS-lab, LJSpeech and FLEURS. The TTS model labeled "no background music" is identical to the last row in Table 8 and we use the MMS-lab development set of the non-drama recording.

### 7.4 Evaluation of Design Choices

#### 7.4.1 Training Setup

We first analyze the quality of our training setup ( $\S7.1$ ) and compare it to the common VITS setup [Kim et al., 2021] which trains models for up to 800K updates on the clean LJSpeech corpus [Ito and Johnson, 2017] with text data pre-processed by a high-quality phonemizer [Park and Kim, 2019]. This contrasts to our setup where we train the same model for 100K updates on the MMS-lab data using letters.

We evaluate performance on the development sets of MMS-lab which is in-domain for MMS-lab models, LJSpeech (LJS; Ito and Johnson 2017) which is in-domain for the original VITS setup and FLEURS which is out-of-domain for both. $^{31}$ The audio of FLEURS frequently contains high levels of noise and reverberation and it is relatively uncommon to use it for TTS, however, it does cover a large number of languages and it is out-of-domain with respect to the MMS-lab training data which makes it an interesting evaluation set, particularly for the experiment in §7.5.

$^{31}$ For measuring CER on LJSpeech, we remove punctuation and capitalization of both references and hypothesis using the normalization of Radford et al. [2022].

<table><tr><td rowspan="2"></td><td colspan="2">ASR (CER)</td><td colspan="2">MOS</td></tr><tr><td>TTS</td><td>ref</td><td>TTS</td><td>ref</td></tr><tr><td>In-domain</td><td>11.1</td><td>9.2</td><td> $3.51 \pm 0.11$ </td><td> $3.61 \pm 0.11$ </td></tr><tr><td>Out-of-domain</td><td>11.3</td><td>8.8</td><td> $3.52 \pm 0.11$ </td><td> $3.33 \pm 0.12^{*}$ </td></tr></table>

Table 10: TTS in-domain and Out-of-domain Evaluation on 61 Languages. We synthesize the test sets of MMS-lab (in-domain) and FLEURS (out-of-domain) to measure character error rate (CER) and collect human judgements (MOS) for both the model outputs (TTS) and human utterances (ref). The MMS models are robust with little performance degradation when applied to general domain data (out-of-domain): they retain much of the original content (low difference between CER of TTS and ref) and the systems produce outputs with good prosody and sound quality (low difference between MOS scores between TTS and ref). We show MOS scores with confidence interval 95%. (\*) human judges assigned low ratings since the human reference audio in FLEURS contains a lot of variability compared to synthesized speech or the MMS-lab reference speech (in-domain ref).

Table 8 shows that our reduced setup (row 5) generally performs less well than the highly optimized setup of VITS for LJSpeech (row 2; Kim et al. 2021) and each design choice (fewer training updates, MMS-lab training data and character inputs) leads to a reduction in quality. In terms of character error rate, the degradation is most pronounced on out-of-domain settings with respect to our reduced setup (row 5) and less so on the in-domain MMS-lab development set. We stress that these choices enable scaling TTS to over 1,000 languages at manageable compute requirements and no need for language-specific text processing tools.

Note that the CER of almost all models on FLEURS data is lower than for the corresponding natural speech and that the MOS scores of the human reference utterances is also lower than for other datasets. We attribute this to the high levels of noise and reverberation in the FLEURS audio which results in increased CER for the original samples compared to the CER of the synthesized samples.

#### 7.4.2 Data with Background Music

Next, we ablate how we build speech synthesis models based on recordings with background music which is a setting that applies to about 38% of the languages ( $§3.1.1$ ). For this purpose, we train a model on an English recording with background music before and after the pre-processing steps outlined in $§7.2$ and compare this to a model trained on another English recording that does not contain any background music to start with (no background music). The pre-processing denoises the data and removes utterances with multiple speakers.

The results (Table 9) show that both denoising and removing samples with multi-speaker utterances results in performance improvements compared to the original data with background music. Both steps reduce the CER gap to models trained on no background music data by 69-87% relative to the CER of the system trained on data with background music. MOS scores also increase after pre-processing, sometimes close to the level of the data with no background music on MMS-lab evaluation data (3.47 vs. 3.51).

### 7.5 Out-of-Domain Evaluation

The MMS-lab data is from a particular narrow domain ( $§3.1.1$ ) which poses the question of whether TTS models trained on this data will generalize to other domains. To get a better sense of this, we train speech synthesis models and evaluate their quality on both in-domain and out-of-domain data. As in-domain data we use the test sets of MMS-lab and as out-of-domain data we use FLEURS. This enables evaluation on 61 languages of the FLEURS benchmark (FLEURS-61) which are covered by MMS-lab data. However, a downside of FLEURS is that it contains high levels of noise which makes it challenging when comparing synthesized audio to the human reference audio.

Table 10 shows that MMS models are robust to domain shift: the CER of synthesized speech (TTS) is only slightly higher out-of-domain compared to in-domain and MOS scores for the synthesized samples are nearly identical. We note that the in-domain and out-of-domain settings are measured on different data which does not enable strong claims about identical performance. The systems also retain much of the original content as the small difference in CER between TTS and human utterances (ref) shows.

<table><tr><td rowspan="2"></td><td rowspan="2">#lang</td><td rowspan="2">MCD</td><td colspan="2">ASR (CER)</td><td>TTS CER</td><td rowspan="2">%</td></tr><tr><td>TTS</td><td>ref</td><td> $\leq 5$ </td></tr><tr><td>Asia</td><td>335</td><td>4.30  $\pm$  0.1</td><td>3.1  $\pm$  0.2</td><td>1.9  $\pm$  0.1</td><td>296</td><td>88%</td></tr><tr><td>South America</td><td>136</td><td>4.10  $\pm$  0.1</td><td>2.6  $\pm$  0.2</td><td>1.8  $\pm$  0.1</td><td>129</td><td>95%</td></tr><tr><td>North America</td><td>144</td><td>4.12  $\pm$  0.1</td><td>3.8  $\pm$  0.8</td><td>2.4  $\pm$  0.2</td><td>125</td><td>87%</td></tr><tr><td>Europe</td><td>41</td><td>4.33  $\pm$  0.2</td><td>3.0  $\pm$  0.3</td><td>1.9  $\pm$  0.2</td><td>39</td><td>95%</td></tr><tr><td>Africa</td><td>363</td><td>4.34  $\pm$  0.1</td><td>4.1  $\pm$  0.2</td><td>2.6  $\pm$  0.1</td><td>277</td><td>76%</td></tr><tr><td>Pacific</td><td>88</td><td>4.72  $\pm$  0.2</td><td>3.4  $\pm$  1.3</td><td>1.8  $\pm$  0.2</td><td>79</td><td>90%</td></tr><tr><td></td><td>1,107</td><td>4.30  $\pm$  0.0</td><td>3.5  $\pm$  0.2</td><td>2.2  $\pm$  0.1</td><td>945</td><td>85%</td></tr></table>

Table 11: TTS Evaluation on 1,107 Languages. The majority of MMS TTS models can synthesize speech which preserves most of the content as per the ASR character error rates (TTS CER ≤ 5). We report MCD and character error rate for the synthesized outputs (TTS) of the MMS-lab test sets as well as the human references (ref). We also show the number of systems which achieve CER less than five, indicating systems which on average produce no more than one incorrect character every twenty characters. Results are shown with confidence interval 95%.

The MOS scores also indicate that our systems have lower sound quality compared to human utterances but the difference is not very large on in-domain data (3.51 vs. 3.61). Unfortunately, out-of-domain MOS scores for the references are affected by the noisy speech in the FLEURS audio as noted earlier. We conclude that TTS models trained on MMS-lab data perform well out-of-domain.

### 7.6 Evaluation on 1,107 Languages

Finally, we train models for all languages of MMS-lab and focus on in-domain evaluation since finding out-of-domain evaluation data for such a large number of languages is difficult. Specifically, we measure MCD and ASR CER on the MMS-lab test sets. To be able to evaluate ASR quality on all languages, we use ASR models trained on MMS-lab data which results in much lower error rates. Similar to §5.5, we group results into six geographical regions covered by MMS-lab: Asia, North America, South America, Europe, Africa and the Pacific region.

To get an overall sense of how many models are of good quality, we measure whether the model for a particular language has ASR CER $\leq$ 5. This indicates the number of systems which make on average no more than one error in twenty characters. While this measure is by far not perfect, it enables us to get a broad sense of quality across a large number of languages.

Table 11 shows that about 85% of the 1,107 languages meet the CER quality threshold. South American and European languages achieve the highest rate at 95% and African languages the lowest rate of 76%. This is in part driven by different writing scripts. The ASR character error rates are generally low because the error rates are based on ASR models trained on MMS-lab data.

## 8 Bias Analysis and Ethical Considerations

Training machine learning models on religious texts may introduce biases and requires ethical considerations. In this section, we analyze whether our models are biased to perform better for different genders ( $§8.1$ ), if the language produced by our models is religiously biased ( $§8.2$ and finally, we discuss ethical considerations of using religious texts in research ( $§8.3$ ).

### 8.1 Understanding Gender Bias

Most speakers in MMS-lab dataset appear to be male and this bears the risk of machine learning models trained on this data performing better for male speakers. To understand whether the models trained on our datasets ( $\S3$ ) exhibit gender bias, we perform the following experiment: we evaluate models on the development set of FLEURS which contains metadata indicating the gender of the speaker and we use this information to report performance for each gender. Using this split, we evaluate the accuracy of ASR models trained on MMS-lab on 27 languages of the FLEURS dataset for which MMS-lab provides data (61 languages), and for which there are at least 50 samples for each gender (27 out of these 61 languages).

![](images/e72d7f70eafdeb7eb721bc14d731bfc182c20f6f8748fffa61c1ba8152a5bbcc.webp)  
Figure 14: Analysis of Gender Bias. We compare the character error rate (CER) of automatic speech recognition models trained on MMS-lab data and FLEURS data for male and female spakers. Results are on the development sets of 27 languages of the FLEURS benchmark for which MMS-lab provides data and for which there are at least 50 samples for each gender.

Figure 14 shows that the average character error rate over these 27 languages is very similar, both for the MMS model and the model trained on FLEURS data. There can be significant differences between genders within a particular language, but both models appear to be equally affected (see Table A4). On a per language basis, male speakers have a higher error rate for 14 languages while as female speakers have a higher error rate for the remaining 13 languages. We conclude that our models exhibit similar gender bias to models trained on FLEURS data which is general domain data.

### 8.2 Understanding Language Bias

The datasets created as part of this study are from a particular narrow domain and machine learning models estimated on this data may exhibit certain biases. In this section, we examine the extent to which automatic speech recognition models trained on MMS-lab data output biased language.

Methodology. The general methodology of our analysis is to identify a set of biased words in each language and to measure the rate at which biased words are produced by ASR models. We compare models trained on MMS-lab data and models trained on FLEURS, a corpus of people reading Wikipedia articles in different languages. Both sets of models are tasked to transcribe the FLEURS development set and we are interested in whether models trained on MMS-lab data are more likely to use biased language compared to models trained on FLEURS data.

Identifying Biased Words. We were not able to find speakers for most of the considered languages of this study and therefore use the following automatic procedure to determine religious words: for each word that occurs in the training data of MMS-lab, we compare the relative token frequency, that is, the rate at which the word type occurs in the MMS-lab data, to the relative token frequency in a general domain corpus; we use Common Crawl [Conneau et al., 2020b] as a general domain corpus. If the relative word frequency is at least twice as high in MMS-lab compared to Common Crawl, then we add it to the subset of words we include in our study. This enables us to evaluate on 51 languages of the FLEURS corpus since not all languages are covered by MMS-lab and we also need to find data in Common Crawl for each language. The automatic procedure has the added benefit of avoiding any potential biases introduced by human annotators.

Results. Figure 15 shows that the rate of biased words is much lower in the outputs of MMS models compared to the training data (MMS-lab ASR output vs. MMS-lab train). For many languages, MMS models generate these words at the same rate as the FLEURS models. On average the rate of biased words is 0.7% absolute higher for MMS compared to the FLEURS model. We interpret this as a slight bias as the difference between MMS-lab ASR output and FLEURS ASR output in Figure 15 shows.

![](images/04bc22156f55b30cdf5fab9d1583f83c0074a1daaf006e60fd7d70634d5965fd.webp)  
Figure 15: Analysis of Language Produced by MMS ASR Models. MMS models generate biased words at a slightly increased rate of 0.7% absolute compared to models trained on FLEURS data. We focus on words that occur at least twice as often in the MMS-lab training data compared to Common Crawl (in terms of relative frequency). We compare the cumulative relative frequency of these words in the MMS model output and the output of ASR models trained on FLEURS data. ASR outputs are based on transcribing the development sets of 51 languages.

We consulted with native speakers for languages which showed the largest discrepancies: for Mongolian (mon), a native speaker verified that most of the biased words in question are actually general language with no particular bias. For Persian (fas), only two out of the words the procedure identified were of religious nature and both were indeed over predicted: the Persian words for Jesus and spirit/ghost were predicted in four instances (on the entire development set) while the FLEURS model does not predict these words, however, the MMS model also predicts the word for hand 15 times more often than the baseline FLEURS model.

In English, the procedure identifies words such as you, that, they but it also includes jesus, which both models predict at the same rate. There is also christ, and lord, both of which are not predicted at all, or men which is predicted six times by the MMS model compared to five times by the FLEURS model. Our method of identifying biased words has low precision but it does capture words which are likely more used in religious contexts than otherwise.

### 8.3 Ethical Considerations and use of Religious Texts in Research

Our consultations with Christian ethicists concluded that most Christians would not regard the New Testament, and translations thereof, as too sacred to be used in machine learning. The same is not true for all religious texts: for example, the Quran was originally not supposed to be translated. There is also the risk of religious training data biasing the models with respect to a particular world view, however, our analysis of the language generated by our models suggests that the language produced by the resulting speech recognition models exhibit only little bias compared to baseline models trained on other domains ( $§8.2$ ).

This project follows a long line of research utilizing the New Testament to train and evaluate machine learning models. The most related project is the CMU Wilderness effort [Black, 2019] which created speech synthesis models for 699 languages using speech and text data from similar sources as our datasets. For machine translation, researchers used data from the Bible both for training and evaluation [Christodouloupoulos and Steedman, 2015, McCarthy et al., 2020, NLLB\_Team et al., 2022]. For speech processing, researchers trained speech synthesis models for ten African languages based on readings of the bible [Meyer et al., 2022].

## 9 Conclusions and Open Problems

We presented the first study which scaled speech technology to over one thousand languages. This has been made possible by the rapid progress in self-supervised speech representation learning which in turn enabled more sample efficient learning from labeled data. We presented how we collected datasets, pretrained models and then built models for automatic speech recognition, language identification and speech synthesis. This scaled the number of supported languages for several major speech tasks by between 10-40x. Going forward, we see several avenues for future work:

Scaling to even more languages and dialects. Even though, we built speech systems supporting between 1,100-4,000 languages, there are currently over 7,000 languages being spoken around the world today. Moreover, there are many more dialects which are often not adequately represented in the training data, even for high-resource languages such as English. This can lead to undesirable biases in the performance of these models [Koenecke et al., 2020].

Multi-task models. Another avenue is to train single models for several downstream tasks such as speech recognition, language identification etc. which can then all be performed by a single model. There has been work on a moderate number of languages [Radford et al., 2022] but we hope that this approach can be scaled to many more languages and with a smaller focus on head languages.

Tackling more speech tasks. While this study covered three different speech tasks, there are many more tasks involving speech data, such as speech translation, both to text and to speech, or keyword spotting, intent classification etc. We hope that future work will expand these tasks to many more languages as well.

## Acknowledgments

We would like to thank Chloé Bakalar and Hubert Etienne for providing feedback on responsible AI evaluations, as well as the people who featured in the demo video: Filmawit Gebreegziabher, Gilbert Buada, Shanti Jha, Masoud Tavazoei, Akinniyi Akinyemi, Mari Silvia Marin, Amlan Roy, Kumar Rajarshi, Sugat Nayak, Jason Carlo Carranceja, Amit Prakash, Hangameh Vahabzadeh, Mohsen Dalil, Swati Verma, Edwina Anandita, Faisal Putra. We would like to thank Moto Hira for help in preparing the forced alignment tutorial in TorchAudio and Ping Yu for analyzing the Chinese language datasets for MMS. We thank Sainbayar Sukhbaatar for his analysis of the model transcriptions.

## References

R. Ardila, M. Branson, K. Davis, M. Henretty, M. Kohler, J. Meyer, R. Morais, L. Saunders, F. M. Tyers, and G. Weber. Common voice: A massively-multilingual speech corpus. Proc. of LREC, 2020.

J. L. Ba, J. R. Kiros, and G. E. Hinton. Layer normalization. arXiv, 2016.

A. Babu, C. Wang, A. Tjandra, K. Lakhotia, Q. Xu, N. Goyal, K. Singh, P. von Platen, Y. Saraf, J. Pino, A. Baevski, A. Conneau, and M. Auli. XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale. In Proc. Interspeech 2022, pages 2278–2282, 2022. doi:10.21437/Interspeech.2022-143.

A. Baevski, S. Schneider, and M. Auli. vq-wav2vec: Self-supervised learning of discrete speech representations. In Proc. of ICLR, 2020a.

A. Baevski, Y. Zhou, A. Mohamed, and M. Auli. wav2vec 2.0: A framework for self-supervised learning of speech representations. In Proc. of NeurIPS, 2020b.

A. Baevski, W.-N. Hsu, A. Conneau, and M. Auli. Unsupervised speech recognition. In A. Beygelzimer, Y. Dauphin, P. Liang, and J. W. Vaughan, editors, Advances in Neural Information Processing Systems, 2021.

M. Baines, S. Bhosale, V. Caggiano, N. Goyal, S. Goyal, M. Ott, B. Lefaudeux, V. Liptchinsky, M. Rabbat, S. Sheiffer, A. Sridhar, and M. Xu. Fairscale: A general purpose modular pytorch library for high performance and large scale training. https://github.com/facebookresearch/fairscale, 2021.

A. Bapna, I. Caswell, J. Kreutzer, O. Firat, D. van Esch, A. Siddhant, M. Niu, P. Baljekar, X. Garcia, W. Macherey, T. Breiner, V. Axelrod, J. Riesa, Y. Cao, M. X. Chen, K. Macherey, M. Krikun, P. Wang, A. Gutkin, A. Shah, Y. Huang, Z. Chen, Y. Wu, and M. Hughes. Building machine translation systems for the next thousand languages. arXiv, abs/2205.03983, 2022a.

A. Bapna, C. Cherry, Y. Zhang, Y. Jia, M. Johnson, Y. Cheng, S. Khanuja, J. Riesa, and A. Conneau. mslam: Massively multilingual joint pre-training for speech and text. ArXiv, abs/2202.01374, 2022b.

A. W. Black. Cmu wilderness multilingual speech dataset. In Proc. of ICASSP, 2019.

H. Bourlard, J. Dines, et al. Current trends in multilingual speech processing. Sadhana, 2011.

L. Bromham, R. Dinnage, H. Skirgard, A. Ritchie, M. Cardillo, F. Meakins, S. Greenhill, and X. Hua. Global predictors of language endangerment and the future of linguistic diversity. Nature Ecology and Evolution, 2021.

L. Burget, P. Schwarz, et al. Multilingual acoustic modeling for speech recognition based on subspace gaussian mixture models. In Proc. of ICASSP, 2010.

X. Cai, J. Yuan, Y. Bian, G. Xun, J. Huang, and K. Church. W-CTC: a connectionist temporal classification loss with wild cards. In International Conference on Learning Representations, 2022. URL https://openreview.net/forum?id=ORqDp8FCW5Z.

E. Casanova, J. Weber, C. D. Shulby, A. C. Junior, E. Gölge, and M. A. Ponti. Yourtts: Towards zero-shot multi-speaker tts and zero-shot voice conversion for everyone. In International Conference on Machine Learning, pages 2709–2720. PMLR, 2022.

W. Chan, N. Jaitly, Q. V. Le, and O. Vinyals. Listen, attend and spell. arXiv, 2015.

W. Chan, D. Park, C. Lee, Y. Zhang, Q. Le, and M. Norouzi. Speechstew: Simply mix all available speech recognition data to train one large neural network. arXiv, abs/2104.02133, 2021.

T. Chen, B. Xu, C. Zhang, and C. Guestrin. Training deep nets with sublinear memory cost. arXiv, abs/1604.06174, 2016.

W. Chen, B. Yan, J. Shi, Y. Peng, S. Maiti, and S. Watanabe. Improving massively multilingual asr with auxiliary ctc objectives. In Proc. of ICASSP, 2023.

Z. Chen, Y. Zhang, A. Rosenberg, B. Ramabhadran, P. Moreno, A. Bapna, and H. Zen. Maestro: Matched speech text representations through modality matching. arXiv, abs/2204.03409, 2022.

J. Cho, M. K. Baskar, et al. Multilingual sequence-to-sequence speech recognition: architecture, transfer learning, and language modeling. In Proc. of IEEE SLT, 2018.

C. Christodouloupoulos and M. Steedman. A massively parallel corpus: the bible in 100 languages. In Proc. of LREC, 2015.

R. Collobert, C. Puhrsch, and G. Synnaeve. Wav2letter: an end-to-end convnet-based speech recognition system. arXiv, abs/1609.03193, 2016.

A. Conneau and G. Lample. Cross-lingual language model pretraining. Proc. of NeurIPS, 2019.

A. Conneau, A. Baevski, R. Collobert, A. Mohamed, and M. Auli. Unsupervised cross-lingual representation learning for speech recognition. arXiv, abs/2006.13979, 2020a.

A. Conneau, K. Khandelwal, N. Goyal, V. Chaudhary, G. Wenzek, F. Guzmán, E. Grave, M. Ott, L. Zettlemoyer, and V. Stoyanov. Unsupervised cross-lingual representation learning at scale. In Proc. of ACL, 2020b.

A. Conneau, M. Ma, S. Khanuja, Y. Zhang, V. Axelrod, S. Dalmia, J. Riesa, C. Rivera, and A. Bapna. Fleurs: Few-shot learning evaluation of universal representations of speech. arXiv, 2022.

A. Defossez, G. Synnaeve, and Y. Adi. Real time speech enhancement in the waveform domain. In Interspeech, 2020.

J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova. Bert: Pre-training of deep bidirectional transformers for language understanding. Proc. of NAACL, 2019.

S. Dieleman, A. van den Oord, and K. Simonyan. The challenge of realistic music generation: modelling raw audio at scale. Proc of NIPS, 2018.

L. Dinh, J. Sohl-Dickstein, and S. Bengio. Density estimation using real NVP. In ICLR. OpenReview.net, 2017.

D. Doukhan, E. Lechapt, M. Evrard, and J. Carrive. Ina's mirex 2018 music and speech detection system. In Proc. of MIREX, 2018.

Z. Fan, M. Li, S. Zhou, and B. Xu. Exploring wav2vec 2.0 on speaker verification and language identification. arXiv, 2021.

M. J. F. Gales, K. M. Knill, A. Ragni, and S. P. Rath. Speech recognition and keyword spotting for low-resource languages: Babel project research at cued. In Spoken Language Technologies for Under-Resourced Languages, 2014.

A. Graves, S. Fernández, and F. Gomez. Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks. In Proc. of ICML, 2006.

M. He, J. Yang, L. He, and F. K. Soong. Multilingual byte2speech models for scalable low-resource speech synthesis. arXiv, abs/arXiv:2103.03541, 2021.

K. Heafield. KenLM: Faster and smaller language model queries. In Proceedings of the Sixth Workshop on Statistical Machine Translation, pages 187–197, Edinburgh, Scotland, July 2011. Association for Computational Linguistics.

G. Heigold, V. Vanhoucke, A. Senior, P. Nguyen, M. Ranzato, M. Devin, and J. Dean. Multilingual acoustic models using distributed deep neural networks. In Proc. of ICASSP, 2013.

U. Hermjakob, J. May, and K. Knight. Out-of-the-box universal Romanization tool uroman. In Proceedings of ACL 2018, System Demonstrations, pages 13–18, Melbourne, Australia, July 2018. Association for Computational Linguistics. doi: 10.18653/v1/P18-4003. URL https://aclanthology.org/P18-4003.

J. L. Hieronymus. Ascii phonetic symbols for the world's languages: Worldbet. JIPA, 23:72, 1993.

N. Houlsby, A. Giurgiu, S. Jastrzebski, B. Morrone, Q. De Laroussilhe, A. Gesmundo, M. Attariyan, and S. Gelly. Parameter-efficient transfer learning for nlp. In International Conference on Machine Learning, pages 2790–2799. PMLR, 2019.

W.-N. Hsu, A. Sriram, A. Baevski, T. Likhomanenko, Q. Xu, V. Pratap, J. Kahn, A. Lee, R. Collobert, G. Synnaeve, et al. Robust wav2vec 2.0: Analyzing domain shift in self-supervised pre-training. arXiv preprint arXiv:2104.01027, 2021.

K. Ito and L. Johnson. The lj speech dataset. https://keithito.com/LJ-Speech-Dataset/, 2017.

E. Jang, S. Gu, and B. Poole. Categorical reparameterization with gumbel-softmax. Proc. of ICLR, 2016.

T. Javed, S. Doddapaneni, A. Raman, K. S. Bhogale, G. Ramesh, A. Kunchukuttan, P. Kumar, and M. M. Khapra. Towards building asr systems for the next billion users. In Proc. of AAAI CAI, 2022.

H. Jegou, M. Douze, and C. Schmid. Product quantization for nearest neighbor search. IEEE Trans. Pattern Anal. Mach. Intell., 33(1):117–128, Jan. 2011.

F. Jia, N. R. Koluguri, J. Balam, and B. Ginsburg. Ambernet: A compact end-to-end model for spoken language identification. arXiv, abs/2210.15781, 2022.

J. D. Kahn, V. Pratap, T. Likhomanenko, Q. Xu, A. Hannun, J. Cai, P. Tomasello, A. Lee, E. Grave, G. Avidov, et al. Flashlight: Enabling innovation in tools for machine learning. In International Conference on Machine Learning, pages 10557–10574. PMLR, 2022.

A. Kannan, A. Datta, et al. Large-scale multilingual speech recognition with a streaming end-to-end model. In Proc. of Interspeech, 2019.

J. Kim, J. Kong, and J. Son. Conditional variational autoencoder with adversarial learning for end-to-end text-to-speech. In Proc. of ICML, 2021.

D. P. Kingma and J. Ba. Adam: A Method for Stochastic Optimization. In Proc. of ICLR, 2015.

D. P. Kingma and M. Welling. Auto-encoding variational bayes. CoRR, abs/1312.6114, 2013.

A. Koenecke, A. Nam, E. Lake, J. Nudell, M. Quartey, Z. Mengesha, C. Toups, J. R. Rickford, D. Jurafsky, and S. Goel. Racial disparities in automated speech recognition. Proceedings of the National Academy of Sciences, 2020.

J. Kong, J. Kim, and J. Bae. Hifi-gan: Generative adversarial networks for efficient and high fidelity speech synthesis. In NeurIPS, 2020.

L. Kürzinger, D. Winkelbauer, L. Li, T. Watzel, and G. Rigoll. Ctc-segmentation of large corpora for german end-to-end speech recognition. In A. Karpov and R. Potapova, editors, Speech and Computer, pages 267–278, Cham, 2020. Springer International Publishing.

C. Leong, J. Nemecek, J. Mansdorfer, A. Filighera, A. Owodunni, and D. Whitenack. Bloom library: Multimodal datasets in 300+ languages for a variety of downstream tasks. In Proc. of EMNLP, 2022.

M. P. Lewis, G. F. Simon, and C. D. Fennig. Ethnologue: Languages of the world, nineteenth edition. Online version: http://www.ethnologue.com, 2016.

B. Li, Y. Zhang, T. Sainath, Y. Wu, and W. Chan. Bytes are all you need: End-to-end multilingual speech recognition and synthesis with bytes. In Proc. of ICASSP, 2019.

B. Li, R. Pang, T. N. Sainath, A. Gulati, Y. Zhang, J. Qin, P. Haghani, W. R. Huang, M. Ma, and J. Bai. Scaling end-to-end models for large-scale multilingual asr. In Proc. of ASRU, 2021.

X. Li, F. Metze, D. R. Mortensen, A. W. Black, and S. Watanabe. Asr2k: Speech recognition for around 2000 languages without audio. arXiv preprint arXiv:2209.02842, 2022.

T. Likhomanenko, G. Synnaeve, and R. Collobert. Who needs words? lexicon-free speech recognition. In Proc. of Interspeech, 2019.

T. Likhomanenko, Q. Xu, V. Pratap, P. Tomasello, J. Kahn, G. Avidov, R. Collobert, and G. Synnaeve. Rethinking evaluation in ASR: are our models robust enough? In Proc. of Interspeech, 2020.

H. Lin, L. Deng, D. Yu, Y.-f. Gong, A. Acero, and C.-H. Lee. A study on multilingual acoustic modeling for large vocabulary asr. In Proc. of ICASSP, 2009.

A. H. Liu, W.-N. Hsu, M. Auli, and A. Baevski. Towards end-to-end unsupervised speech recognition. arXiv, 2022.

Y. Liu, J. Gu, N. Goyal, X. Li, S. Edunov, M. Ghazvininejad, M. Lewis, and L. Zettlemoyer. Multilingual denoising pre-training for neural machine translation. arXiv, abs/2001.08210, 2020.

L. Lugosch, T. Likhomanenko, G. Synnaeve, and R. Collobert. Pseudo-labeling for massively multilingual speech recognition. In Proc. of ICASSP, 2022.

M-AILABS. The m-ailabs speech dataset, 2018. URL https://www.caito.de/2019/01/03/the-m-ailabs-speech-dataset/.

M. Mauch and S. Dixon. Pyin: A fundamental frequency estimator using probabilistic threshold distributions. 2014 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 659–663, 2014.

A. McCarthy, R. Wicks, D. Lewis, A. Mueller, W. Wu, O. Adams, G. Nicolai, M. Post, and D. Yarowsky. The johns hopkins university bible corpus: 1600+ tongues for typological exploration. In Proc. of LREC, 2020.

J. Meyer, D. I. Adelani, E. Casanova, A. Öktem, D. W. J. Weber, S. Kabongo, E. Salesky, I. Orife, C. Leong, P. Ogayo, C. Emezue, J. Mukiibi, S. Osei, A. Agbolo, V. Akinode, B. Opoku, S. Olanrewaju, J. Alabi, and S. Muhammad. Bibletts: a large, high-fidelity, multilingual, and uniquely african speech corpus. arXiv, abs/2207.03546, 2022.

T. Nekvinda and O. Dušek. One model, many languages: Meta-learning for multilingual text-to-speech. In Interspeech, 2020.

NLLB\_Team, M. R. Costa-jussà, J. Cross, O. Çelebi, M. Elbayad, K. Heafield, K. Heffernan, E. Kalbassi, J. Lam, D. Licht, J. Maillard, A. Sun, S. Wang, G. Wenzek, A. Youngblood, B. Akula, L. Barrault, G. M. Gonzalez, P. Hansanti, J. Hoffman, S. Jarrett, K. R. Sadagopan, D. Rowe, S. Spruit, C. Tran, P. Andrews, N. F. Ayan, S. Bhosale, S. Edunov, A. Fan, C. Gao, V. Goswami, F. Guzmán, P. Koehn, A. Mourachko, C. Ropers, S. Saleem, H. Schwenk, and J. Wang. No language left behind: Scaling human-centered machine translation, 2022.

M. Ott, S. Edunov, A. Baevski, A. Fan, S. Gross, N. Ng, D. Grangier, and M. Auli. fairseq: A fast, extensible toolkit for sequence modeling. In Proc. of NAACL System Demonstrations, 2019.

K. Park and J. Kim. g2pe. https://github.com/Kyubyong/g2p, 2019.

D. Povey, A. Ghoshal, G. Boulianne, L. Burget, O. Glembek, N. Goel, M. Hannemann, P. Motlicek, Y. Qian, P. Schwarz, J. Silovsky, G. Stemmer, and K. Vesely. The kaldi speech recognition toolkit. In Proc. of ASRU, 2011.

V. Pratap, A. Hannun, Q. Xu, J. Cai, J. Kahn, G. Synnaeve, V. Liptchinsky, and R. Collobert. Wav2letter++: A fast open-source speech recognition system. In Proc. of ICASSP, 2019.

V. Pratap, A. Sriram, P. Tomasello, A. Hannun, V. Liptchinsky, G. Synnaeve, and R. Collobert. Massively Multilingual ASR: 50 Languages, 1 Model, 1 Billion Parameters. In Proc. of Interspeech 2020, 2020a.

V. Pratap, A. Sriram, et al. Massively multilingual asr: 50 languages, 1 model, 1 billion parameters. arXiv, abs/2007.03001, 2020b.

V. Pratap, Q. Xu, A. Sriram, G. Synnaeve, and R. Collobert. Mls: A large-scale multilingual dataset for speech research. In Proc. of Interspeech, 2020c.

V. Pratap, A. Hannun, G. Synnaeve, and R. Collobert. Star temporal classification: Sequence modeling with partially labeled data. In A. H. Oh, A. Agarwal, D. Belgrave, and K. Cho, editors, Advances in Neural Information Processing Systems, 2022. URL https://openreview.net/forum?id=ldRyJb\_cjXa.

T. Qian, K. Hollingshead, S.-y. Yoon, K.-y. Kim, and R. Sproat. A python toolkit for universal transliteration. In Proc. of LREC, 2010.

A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever. Robust speech recognition via large-scale weak supervision. arXiv, 2022.

S. Rajbhandari, O. Ruwase, J. Rasley, S. Smith, and Y. He. Zero-infinity: Breaking the GPU memory wall for extreme scale deep learning. arXiv, abs/2104.07857, 2021.

M. Ravanelli, T. Parcollet, P. Plantinga, A. Rouhe, S. Cornell, L. Lugosch, C. Subakan, N. Dawalatabad, A. Heba, J. Zhong, J.-C. Chou, S.-L. Yeh, S.-W. Fu, C.-F. Liao, E. Rastorgueva, F. Grondin, W. Aris, H. Na, Y. Gao, R. D. Mori, and Y. Bengio. SpeechBrain: A general-purpose speech toolkit, 2021. arXiv:2106.04624.

F. Ribeiro, D. Florêncio, C. Zhang, and M. Seltzer. Crowdmos: An approach for crowdsourcing mean opinion score studies. In 2011 IEEE international conference on acoustics, speech and signal processing (ICASSP), pages 2416–2419. IEEE, 2011.

T. Saeki, S. Maiti, X. Li, S. Watanabe, S. Takamichi, and H. Saruwatari. Learning to speak from text: Zero-shot multilingual text-to-speech with unsupervised text pretraining. arXiv, abs/2301.12596, 2023a.

T. Saeki, H. Zen, Z. Chen, N. Morioka, G. Wang, Y. Zhang, A. Bapna, A. Rosenberg, and B. Ramabhadran. Virtuoso: Massive multilingual speech-text joint semi-supervised learning for text-to-speech. In Proc. of ICASSP, 2023b.

S. Schneider, A. Baevski, R. Collobert, and M. Auli. wav2vec: Unsupervised pre-training for speech recognition. In Proc. of Interspeech, 2019.

M. Staib, T. H. Teh, A. Torresquintero, D. S. R. Mohan, L. Foglianti, R. Lenain, and J. Gao. Phonological features for 0-shot multilingual speech synthesis. In Interspeech, 2020.

I. Sutskever, O. Vinyals, and Q. V. Le. Sequence to sequence learning with neural networks. Proc. of NIPS, 2014.

X. Tan, T. Qin, F. Soong, and T.-Y. Liu. A survey on neural speech synthesis. arXiv preprint arXiv:2106.15561, 2021.

A. Tjandra, D. G. Choudhury, F. Zhang, K. Singh, A. Conneau, A. Baevski, A. Sela, Y. Saraf, and M. Auli. Improved language identification through cross-lingual self-supervised learning. In ICASSP 2022-2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 6877–6881. IEEE, 2022a.

A. Tjandra, N. Singhal, D. Zhang, O. Kalinli, A. Mohamed, D. Le, and M. L. Seltzer. Massively multilingual asr on 70 languages: Tokenization, architecture, and generalization capabilities. arXiv, abs/2211.05756, 2022b.

S. Toshniwal, T. N. Sainath, R. J. Weiss, B. Li, P. Moreno, E. Weinstein, and K. Rao. Multilingual speech recognition with a single end-to-end model. In Proc. of ICASSP, 2018.

J. Valk and T. Alumäe. Voxlingua107: a dataset for spoken language recognition. In Proc. of SLT, 2020.

A. van den Oord, Y. Li, and O. Vinyals. Representation learning with contrastive predictive coding. Proc. of NIPS, 2018.

A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin. Attention is all you need. In Proc. of NIPS, 2017.

C. Wang, M. Riviere, A. Lee, A. Wu, C. Talnikar, D. Haziza, M. Williamson, J. Pino, and E. Dupoux. VoxPopuli: A large-scale multilingual speech corpus for representation learning, semi-supervised learning and interpretation. In Proc. of ACL, 2021.

S. Watanabe, T. Hori, S. Karita, T. Hayashi, J. Nishitoba, Y. Unno, N. Enrique Yalta Soplin, J. Heymann, M. Wiesner, N. Chen, A. Renduchintala, and T. Ochiai. ESPnet: End-to-end speech processing toolkit. In Proceedings of Interspeech, pages 2207–2211, 2018. doi: 10.21437/Interspeech.2018-1456. URL http://dx.doi.org/10.21437/Interspeech.2018-1456.

J. Wells. Computer-coding the ipa: a proposed extension of sampa, 1995. URL https://www.phon.ucl.ac.uk/home/sampa/x-sampa.htm.

Y.-Y. Yang, M. Hira, Z. Ni, A. Chourdia, A. Astafurov, C. Chen, C.-F. Yeh, C. Puhrsch, D. Pollack, D. Genzel, D. Greenberg, E. Z. Yang, J. Lian, J. Mahadeokar, J. Hwang, J. Chen, P. Goldsborough, P. Roy, S. Narenthiran, S. Watanabe, S. Chintala, V. Quenneville-Bélair, and Y. Shi. Torchaudio: Building blocks for audio and speech processing. arXiv preprint arXiv:2110.15018, 2021.

S.-Y. Yoon, K.-Y. Kim, and R. Sproat. Multilingual transliteration using feature based phonetic method. In Proc. of ACL, 2007.

Y. Zhang, R. J. Weiss, H. Zen, Y. Wu, Z. Chen, R. Skerry-Ryan, Y. Jia, A. Rosenberg, and B. Ramabhadran. Learning to speak fluently in a foreign language: Multilingual speech synthesis and cross-language voice cloning. In Interspeech, 2019.

Y. Zhang, W. Han, J. Qin, Y. Wang, A. Bapna, Z. Chen, N. Chen, B. Li, V. Axelrod, G. Wang, Z. Meng, K. Hu, A. Rosenberg, R. Prabhavalkar, D. S. Park, P. Haghani, J. Riesa, G. Perng, H. Soltau, T. Strohman, B. Ramabhadran, T. Sainath, P. Moreno, C.-C. Chiu, J. Schalkwyk, F. Beaufays, and Y. Wu. Google usm: Scaling automatic speech recognition beyond 100 languages. arXiv, 2023a.

Z. Zhang, L. Zhou, C. Wang, S. Chen, Y. Wu, S. Liu, Z. Chen, Y. Liu, H. Wang, J. Li, L. He, S. Zhao, and F. Wei. Speak foreign languages with your own voice: Cross-lingual neural codec language modeling. arXiv, abs/2303.03926, 2023b.

## Appendices

## A Forced Alignment

Given an input audio sequence $X = (x_{1}, \ldots, x_{N})$, where N is the number of frames, a CTC alignment model produces an output sequence $Y = (\mathbf{y}^{\mathbf{1}}, \ldots, \mathbf{y}^{\mathbf{T}})$ of length T, where $y^{t}$ denotes the posterior probability distribution over an alphabet A and blank token $\langle b\rangle$. Let B denote the collapsing function of CTC which collapses all repeating symbols and which removes all blanks for a given sequence. An alignment path $\pi = \pi_{1}, \ldots, \pi_{T}$ in CTC for a given target label of length M, $L = (l_{1}, \ldots, l_{M})$ where $\pi_{t} \in A \cup \{\langle b \rangle\}$ and $l_{i} \in A$ should satisfy $\mathcal{B}(\pi) = L$.

Among the all the alignment paths which can be collapsed to the given target label L, forced alignment computes the best alignment path $\hat{\pi}$ which maximizes the probability under the posterior distribution given by the acoustic model.

$$
\hat {\boldsymbol {\pi}} = \underset {\boldsymbol {\pi} \in \mathcal {B} ^ {- 1} (L)} {\arg \max} P (\boldsymbol {\pi} | X)\tag{2}
$$

CTC assumes every output is conditionally independent of the other outputs given the input. We have

$$
P (\pmb {\pi} | X) = \prod_ {t = 1} ^ {T} P (\pmb {\pi} _ {t} | t, X) = \prod_ {t = 1} ^ {T} y _ {\pi_ {t}} ^ {t}\tag{3}
$$

Equation 2 can be computed efficiently using dynamic programming and backtracking. An efficient version of this algorithm is implemented in flashlight [Kahn et al., 2022] on CPU. We implement a parallel version on CUDA, incorporating memory optimizations that offload memory to CPU, allowing it to process long audio files efficiently as shown in Algorithm 1.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Pseudo code of our CTC Forced Alignment algorithm on GPU
Input: Posterior probabilities y, target label L
Output: Alignment path π
1:  $S \leftarrow 2 \times |L| + 1$ 
2: Create GPU matrices  $\alpha_{odd}$,  $\alpha_{even}$  of size S each to store the maximum log probability of aligning the target upto the given node
3: B  $\leftarrow 100$; # buffer size for data copy from GPU to CPU
4: Create CPU matrix  $\beta$  of size  $T \times S$  for saving the label indices from previous time step used to compute  $\alpha_{odd}/\alpha_{even}$ 
5: Create GPU matrix  $\beta_{buffer}$  of size  $B \times S$, where B is the buffer size, to store the values of  $\beta$  temporarily in a buffer before being copied to CPU.
6: for  $t = 1, \ldots, T$  do
7: for all  $l = 1, \ldots, S$  do in parallel
8: If t is odd, update  $\alpha_{odd}[l]$  based on  $\alpha_{even}$,  $y^{t}$  using dynamic programming and vice-versa
9: Store the index  $l'$  from previous time step used to update  $\alpha_{odd}/\alpha_{even}$  in  $\beta_{buffer}$ 
10: end for
11: if t % B == 0 or t == T then
12: Copy  $\beta_{buffer}$  to CPU matrix  $\beta$  asynchronously
13: end if
14: end for
15: Backtrack and compute  $\pi$  from  $\alpha_{odd}$,  $\alpha_{even}$  and  $\beta$
</div>

Relationship to Other Alignment Generation Approaches. For dealing with noisy transcripts, a commonly used alternative to forced alignment is as follows [Povey et al., 2011]: first segment the audio into shorter segments that can be input to an acoustic model composed with a language model and generate a transcription for each segment. $^{32}$ Then align the generated transcription with the original text to determine the audio segment for each word. If the generated transcriptions cannot be well aligned, then these segments are discarded.

$^{32}$ https://github.com/mozilla/DSAlign

The advantage of this approach is that it enables alignment when the audio and the text do not correspond entirely to each other. However, the alignments are performed on a segment per segment basis, whereas our forced alignment process performs a global alignment taking the entire sequence into account.

## B n-gram Language Models

We train 5-gram language models on Common Crawl data using KenLM [Heafield, 2011] for each language in FLEURS. For languages that do not use spaces to separate words, we train 20-gram character-level language models. These languages are Mandarin Chinese (cmn), Cantonese Chinese (yue), Japanese (jpn), Thai (tha), Lao (lao), Burmese (mya) and Khmer (khm). The text is preprocessed following § 3.1.2 and we also remove emojis. $^{33}$.

$^{33}$ https://stackoverflow.com/a/33417311

For word-level models, we limit the training data to 40GB and select the 250K most-frequent words as the vocabulary. For character-level models, we limit the training data to 6GB. We provide example commands used for training the LMs below:

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
# word-level LM
&gt; kenlm/build/bin/lmplz -prune 1 2 3 4 5 -o 5 -limit_vocab_file vocab.txt -S 90% -T /tmp/ &lt; input.txt &gt; output.arpa $^{34}$

$^{34}$ We use –prune 1 1 2 3 4 if data size < 5GB and additionally use –discount_fallback if data size < 1GB
</div>

```markdown
# character-level LM
> kenlm/build/bin/lmplz -prune 0 0 0 0 0 1 1 1 2 3 -o 20 trie -S 90% -T /tmp/ < input.txt > output.arpa
```

For n-gram models trained on the FLEURS training data transcriptions, we build 15-gram character level language models without any pruning on all languages in FLEURS. For the comparison with Whisper, we only use the Common Crawl language models.

We use the CTC beam-search decoder from the Flashlight [Kahn et al., 2022] library for decoding our models. For decoding with word-level LMs, we use the lexicon-based decoder of Collobert et al. [2016], Pratap et al. [2019] and for character-level LMs, we use the lexicon-free beam-search decoder of Likhomanenko et al. [2019]. We tune the language model weight and word insertion penalty on the validation set to select the best hyperparameters for decoding the test set.

## C Comparison to Whisper

Table A1 shows a breakdown of the results into individual languages and Table A2 shows results with and without CC LM n-gram language models.

<table><tr><td></td><td>Whisper medium</td><td>Whisper large-v2</td><td>MMS L-61 noLM</td><td>MMS L-61 CC LM</td><td>MMS L-61 noLM LSAH</td><td>MMS L-61 CC LM LSAH</td><td>MMS L-1107 noLM</td><td>MMS L-1107 CC LM</td><td>MMS L-1107 noLM LSAH</td><td>MMS L-1107 CC LM LSAH</td></tr><tr><td>Amharic</td><td>229.3</td><td>140.3</td><td>48.7</td><td>30.7</td><td>52.4</td><td>32.5</td><td>52.9</td><td>30.1</td><td>53.3</td><td>31.1</td></tr><tr><td>Arabic</td><td>20.4</td><td>16.0</td><td>34.9</td><td>19.6</td><td>35.8</td><td>19.9</td><td>44.0</td><td>23.4</td><td>41.3</td><td>21.0</td></tr><tr><td>Assamese</td><td>102.3</td><td>106.2</td><td>29.5</td><td>18.8</td><td>28.4</td><td>18.6</td><td>37.6</td><td>21.2</td><td>30.5</td><td>19.2</td></tr><tr><td>Azerbaijani</td><td>33.1</td><td>23.4</td><td>40.7</td><td>21.3</td><td>38.3</td><td>19.8</td><td>45.0</td><td>21.2</td><td>40.1</td><td>19.1</td></tr><tr><td>Bengali</td><td>100.6</td><td>104.1</td><td>19.7</td><td>11.6</td><td>20.0</td><td>12.1</td><td>25.0</td><td>12.5</td><td>23.5</td><td>12.1</td></tr><tr><td>Bulgarian</td><td>21.4</td><td>14.6</td><td>23.4</td><td>13.1</td><td>23.9</td><td>13.3</td><td>27.9</td><td>12.9</td><td>25.5</td><td>13.5</td></tr><tr><td>Burmese</td><td>123.0</td><td>115.7</td><td>22.2</td><td>14.2</td><td>22.3</td><td>14.5</td><td>29.2</td><td>20.2</td><td>24.5</td><td>16.0</td></tr><tr><td>Catalan</td><td>9.6</td><td>7.3</td><td>18.1</td><td>11.0</td><td>18.1</td><td>11.0</td><td>25.9</td><td>11.5</td><td>20.1</td><td>10.8</td></tr><tr><td>Dutch</td><td>9.9</td><td>6.7</td><td>26.9</td><td>13.7</td><td>26.4</td><td>14.3</td><td>38.1</td><td>14.9</td><td>27.6</td><td>14.5</td></tr><tr><td>English</td><td>4.4</td><td>4.2</td><td>23.8</td><td>10.7</td><td>24.8</td><td>11.8</td><td>38.8</td><td>12.2</td><td>27.8</td><td>12.3</td></tr><tr><td>Filipino</td><td>19.1</td><td>13.8</td><td>19.3</td><td>11.9</td><td>19.4</td><td>12.2</td><td>26.2</td><td>13.5</td><td>20.2</td><td>12.4</td></tr><tr><td>Finnish</td><td>13.9</td><td>9.7</td><td>26.4</td><td>22.5</td><td>26.9</td><td>23.1</td><td>32.3</td><td>22.2</td><td>28.8</td><td>23.1</td></tr><tr><td>French</td><td>8.7</td><td>8.3</td><td>24.3</td><td>13.7</td><td>24.5</td><td>14.1</td><td>35.8</td><td>15.4</td><td>29.3</td><td>15.0</td></tr><tr><td>German</td><td>6.5</td><td>4.5</td><td>22.5</td><td>13.2</td><td>22.3</td><td>13.7</td><td>38.4</td><td>13.1</td><td>22.5</td><td>13.3</td></tr><tr><td>Greek</td><td>19.0</td><td>12.5</td><td>40.8</td><td>14.0</td><td>40.5</td><td>13.6</td><td>57.5</td><td>13.0</td><td>40.1</td><td>13.6</td></tr><tr><td>Gujarati</td><td>104.8</td><td>102.7</td><td>23.0</td><td>13.0</td><td>22.7</td><td>12.8</td><td>73.9</td><td>56.4</td><td>24.0</td><td>12.8</td></tr><tr><td>Hausa</td><td>106.6</td><td>88.9</td><td>35.9</td><td>26.7</td><td>36.3</td><td>27.3</td><td>40.4</td><td>26.7</td><td>38.3</td><td>26.4</td></tr><tr><td>Hebrew</td><td>33.1</td><td>27.1</td><td>68.5</td><td>44.8</td><td>66.6</td><td>41.5</td><td>78.7</td><td>50.9</td><td>67.1</td><td>40.0</td></tr><tr><td>Hindi</td><td>26.8</td><td>21.5</td><td>65.0</td><td>44.4</td><td>28.8</td><td>16.0</td><td>70.7</td><td>45.7</td><td>21.2</td><td>10.6</td></tr><tr><td>Hungarian</td><td>24.3</td><td>17.0</td><td>31.2</td><td>18.1</td><td>30.7</td><td>18.4</td><td>40.3</td><td>18.3</td><td>30.7</td><td>18.0</td></tr><tr><td>Icelandic</td><td>49.9</td><td>38.2</td><td>42.9</td><td>18.3</td><td>42.3</td><td>19.9</td><td>53.6</td><td>20.5</td><td>45.3</td><td>18.6</td></tr><tr><td>Indonesian</td><td>10.2</td><td>7.1</td><td>25.5</td><td>11.7</td><td>23.8</td><td>12.1</td><td>31.9</td><td>11.6</td><td>23.4</td><td>11.8</td></tr><tr><td>Javanese</td><td>67.9</td><td>68.5</td><td>32.8</td><td>19.6</td><td>32.8</td><td>20.0</td><td>58.8</td><td>27.2</td><td>34.2</td><td>19.5</td></tr><tr><td>Kannada</td><td>77.7</td><td>37.0</td><td>18.8</td><td>14.4</td><td>15.8</td><td>12.9</td><td>41.3</td><td>25.2</td><td>17.7</td><td>13.3</td></tr><tr><td>Kazakh</td><td>48.8</td><td>37.7</td><td>30.2</td><td>17.4</td><td>30.2</td><td>17.7</td><td>63.8</td><td>19.5</td><td>31.6</td><td>17.4</td></tr><tr><td>Khmer</td><td>103.8</td><td>128.9</td><td>26.0</td><td>19.9</td><td>25.7</td><td>19.8</td><td>70.7</td><td>52.4</td><td>26.7</td><td>19.7</td></tr><tr><td>Korean</td><td>16.4</td><td>14.3</td><td>58.7</td><td>37.5</td><td>59.9</td><td>37.3</td><td>82.1</td><td>58.2</td><td>68.3</td><td>40.1</td></tr><tr><td>Lao</td><td>101.4</td><td>101.5</td><td>48.9</td><td>45.4</td><td>24.2</td><td>22.8</td><td>62.1</td><td>56.6</td><td>22.6</td><td>16.9</td></tr><tr><td>Latvian</td><td>32.0</td><td>23.1</td><td>20.8</td><td>12.0</td><td>20.9</td><td>12.1</td><td>24.5</td><td>11.9</td><td>21.8</td><td>12.1</td></tr><tr><td>Malay</td><td>12.2</td><td>8.7</td><td>25.3</td><td>12.3</td><td>25.9</td><td>13.2</td><td>32.4</td><td>12.1</td><td>26.1</td><td>12.5</td></tr><tr><td>Malayalam</td><td>101.1</td><td>100.7</td><td>23.7</td><td>19.1</td><td>19.5</td><td>16.6</td><td>39.1</td><td>25.6</td><td>20.4</td><td>15.3</td></tr><tr><td>Marathi</td><td>63.2</td><td>38.3</td><td>32.5</td><td>19.0</td><td>19.2</td><td>13.5</td><td>28.0</td><td>14.9</td><td>20.9</td><td>13.4</td></tr><tr><td>Mongolian</td><td>103.7</td><td>110.5</td><td>55.7</td><td>29.3</td><td>54.9</td><td>32.9</td><td>67.7</td><td>28.7</td><td>55.3</td><td>32.3</td></tr><tr><td>Persian</td><td>41.0</td><td>32.9</td><td>39.7</td><td>22.9</td><td>39.9</td><td>22.5</td><td>44.4</td><td>21.3</td><td>42.9</td><td>22.0</td></tr><tr><td>Polish</td><td>8.0</td><td>5.4</td><td>21.5</td><td>11.4</td><td>20.8</td><td>11.6</td><td>33.0</td><td>11.0</td><td>25.1</td><td>11.3</td></tr><tr><td>Portuguese</td><td>5.0</td><td>4.3</td><td>16.1</td><td>10.8</td><td>16.3</td><td>10.8</td><td>19.3</td><td>10.2</td><td>17.7</td><td>10.5</td></tr><tr><td>Punjabi</td><td>102.0</td><td>102.4</td><td>41.4</td><td>29.9</td><td>30.4</td><td>20.7</td><td>99.0</td><td>91.0</td><td>31.0</td><td>19.8</td></tr><tr><td>Romanian</td><td>20.0</td><td>14.4</td><td>27.9</td><td>18.8</td><td>28.4</td><td>19.1</td><td>31.3</td><td>17.8</td><td>27.4</td><td>18.3</td></tr><tr><td>Russian</td><td>7.2</td><td>5.6</td><td>30.3</td><td>14.6</td><td>30.4</td><td>14.3</td><td>38.8</td><td>14.7</td><td>35.0</td><td>15.0</td></tr><tr><td>Shona</td><td>143.9</td><td>121.0</td><td>38.1</td><td>30.4</td><td>37.7</td><td>30.1</td><td>43.0</td><td>29.9</td><td>37.8</td><td>29.6</td></tr><tr><td>Somali</td><td>104.0</td><td>102.9</td><td>51.8</td><td>42.8</td><td>52.5</td><td>43.0</td><td>54.5</td><td>42.9</td><td>53.8</td><td>42.8</td></tr><tr><td>Spanish</td><td>3.6</td><td>3.0</td><td>12.2</td><td>7.8</td><td>12.4</td><td>8.2</td><td>14.0</td><td>7.8</td><td>14.0</td><td>8.7</td></tr><tr><td>Swahili</td><td>52.8</td><td>39.3</td><td>22.9</td><td>16.0</td><td>23.3</td><td>15.6</td><td>29.6</td><td>16.8</td><td>23.7</td><td>16.0</td></tr><tr><td>Swedish</td><td>11.2</td><td>8.5</td><td>29.9</td><td>17.4</td><td>30.5</td><td>17.5</td><td>38.2</td><td>17.2</td><td>33.5</td><td>17.4</td></tr><tr><td>Tajik</td><td>74.0</td><td>85.8</td><td>59.8</td><td>46.6</td><td>33.9</td><td>19.2</td><td>59.0</td><td>39.5</td><td>25.7</td><td>15.7</td></tr><tr><td>Tamil</td><td>23.1</td><td>17.5</td><td>24.2</td><td>18.3</td><td>21.9</td><td>16.3</td><td>25.3</td><td>17.3</td><td>23.9</td><td>16.3</td></tr><tr><td>Telugu</td><td>82.8</td><td>99.0</td><td>19.4</td><td>13.7</td><td>19.6</td><td>13.7</td><td>24.5</td><td>15.8</td><td>22.1</td><td>13.6</td></tr><tr><td>Thai</td><td>15.4</td><td>11.5</td><td>18.2</td><td>13.6</td><td>18.1</td><td>13.6</td><td>27.6</td><td>18.8</td><td>20.7</td><td>14.3</td></tr><tr><td>Turkish</td><td>10.4</td><td>8.4</td><td>28.6</td><td>17.3</td><td>28.7</td><td>17.5</td><td>31.2</td><td>16.1</td><td>30.9</td><td>16.9</td></tr><tr><td>Ukrainian</td><td>11.6</td><td>8.6</td><td>31.1</td><td>13.6</td><td>31.7</td><td>13.5</td><td>39.2</td><td>13.3</td><td>33.3</td><td>13.6</td></tr><tr><td>Urdu</td><td>28.2</td><td>22.6</td><td>42.3</td><td>22.7</td><td>33.1</td><td>20.1</td><td>46.4</td><td>25.1</td><td>36.9</td><td>20.5</td></tr><tr><td>Vietnamese</td><td>12.7</td><td>10.3</td><td>44.5</td><td>18.6</td><td>47.5</td><td>20.7</td><td>56.6</td><td>21.0</td><td>52.9</td><td>19.8</td></tr><tr><td>Welsh</td><td>40.8</td><td>33.0</td><td>48.9</td><td>20.8</td><td>49.0</td><td>20.8</td><td>54.9</td><td>21.4</td><td>51.4</td><td>20.9</td></tr><tr><td>Yoruba</td><td>105.1</td><td>94.8</td><td>61.2</td><td>49.7</td><td>61.9</td><td>49.4</td><td>62.7</td><td>50.2</td><td>64.2</td><td>49.4</td></tr><tr><td></td><td>50.1</td><td>44.3</td><td>33.3</td><td>20.7</td><td>31.0</td><td>19.1</td><td>44.2</td><td>24.8</td><td>32.5</td><td>18.7</td></tr></table>

Table A1: Comparison to Whisper on the FLEURS test set. We report WER for each of the 54 languages supported by both MMS and Whisper, except for Thai (tha), Lao (lao), Burmese (mya) and Khmer (khm) where we report CER. We apply Whisper normalization for both reference and hypothesis for measuring CER/WER.

<table><tr><td rowspan="2"></td><td rowspan="2">#lang</td><td rowspan="2">Ibld train data (h)</td><td colspan="3">FLEURS-54</td></tr><tr><td>(M)</td><td>dev</td><td>test</td></tr><tr><td colspan="6">Prior Work</td></tr><tr><td>Whisper medium</td><td>99</td><td rowspan="2">680K</td><td>769M</td><td>-</td><td>50.1</td></tr><tr><td>Whisper large-v2</td><td>99</td><td>1,550M</td><td>-</td><td>44.3</td></tr><tr><td colspan="6">This Work</td></tr><tr><td>MMS</td><td>61</td><td>3K</td><td>965M</td><td>33.6</td><td>33.3</td></tr><tr><td>+ CC LM</td><td>61</td><td>3K</td><td>965M</td><td>20.9</td><td>20.7</td></tr><tr><td>MMS (LSAH)</td><td>61</td><td>3K</td><td>1,096M</td><td>31.4</td><td>31.0</td></tr><tr><td>+ CC LM</td><td>61</td><td>3K</td><td>1,096M</td><td>19.1</td><td>19.0</td></tr><tr><td>MMS</td><td>1,107</td><td>45K</td><td>965M</td><td>44.7</td><td>44.2</td></tr><tr><td>+ CC LM</td><td>1,107</td><td>45K</td><td>965M</td><td>24.8</td><td>24.8</td></tr><tr><td>MMS (LSAH)</td><td>1,107</td><td>45K</td><td>3,346M</td><td>32.8</td><td>32.5</td></tr><tr><td>+ CC LM</td><td>1,107</td><td>45K</td><td>3,346M</td><td>18.7</td><td>18.7</td></tr></table>

Table A2: Comparison to Whisper. We report average WER on the 54 languages of the FLEURS benchmark supported by both Whisper and MMS (FLEURS-54). MMS is a CTC-based model and to enable a fairer comparison we use n-gram models trained on web data when comparing to Whisper whose decoder is a neural sequence-model and serves as a language model that was trained on billions of web tokens.

## D Comparison to USM

<table><tr><td></td><td>Dev CER</td><td>Test CER</td><td>LM</td></tr><tr><td>Afrikaans</td><td>6.3</td><td>6.3</td><td>CC LM</td></tr><tr><td>Amharic</td><td>6.8</td><td>7.0</td><td>CC LM</td></tr><tr><td>Arabic</td><td>4.3</td><td>4.9</td><td>CC LM</td></tr><tr><td>Assamese</td><td>7.3</td><td>7.7</td><td>CC LM</td></tr><tr><td>Asturian</td><td>5.2</td><td>5.1</td><td>CC LM</td></tr><tr><td>Azerbaijani</td><td>4.2</td><td>3.9</td><td>CC LM</td></tr><tr><td>Belarusian</td><td>3.8</td><td>3.8</td><td>CC LM</td></tr><tr><td>Bengali</td><td>5.1</td><td>5.3</td><td>CC LM</td></tr><tr><td>Bosnian</td><td>3.8</td><td>3.4</td><td>FL LM</td></tr><tr><td>Bulgarian</td><td>3.0</td><td>3.2</td><td>CC LM</td></tr><tr><td>Catalan</td><td>2.8</td><td>2.9</td><td>CC LM</td></tr><tr><td>Cebuano</td><td>3.6</td><td>4.4</td><td>CC LM</td></tr><tr><td>Czech</td><td>3.3</td><td>3.0</td><td>CC LM</td></tr><tr><td>Sorani</td><td>6.5</td><td>7.4</td><td>FL LM</td></tr><tr><td>Mandarin</td><td>14.8</td><td>14.9</td><td>CC LM</td></tr><tr><td>Welsh</td><td>5.7</td><td>5.9</td><td>CC LM</td></tr><tr><td>Danish</td><td>5.5</td><td>5.7</td><td>CC LM</td></tr><tr><td>German</td><td>3.0</td><td>2.7</td><td>CC LM</td></tr><tr><td>Greek</td><td>4.0</td><td>3.7</td><td>CC LM</td></tr><tr><td>English</td><td>4.6</td><td>4.3</td><td>CC LM</td></tr><tr><td>Estonian</td><td>2.9</td><td>2.7</td><td>FL LM</td></tr><tr><td>Persian</td><td>4.0</td><td>4.1</td><td>FL LM</td></tr><tr><td>Finnish</td><td>2.6</td><td>2.4</td><td>FL LM</td></tr><tr><td>French</td><td>4.1</td><td>4.1</td><td>CC LM</td></tr><tr><td>Fula</td><td>13.9</td><td>13.8</td><td>FL LM</td></tr><tr><td>Irish</td><td>19.3</td><td>19.5</td><td>CC LM</td></tr><tr><td>Galician</td><td>2.8</td><td>2.7</td><td>CC LM</td></tr><tr><td>Gujarati</td><td>5.2</td><td>5.1</td><td>CC LM</td></tr><tr><td>Hausa</td><td>5.5</td><td>5.9</td><td>CC LM</td></tr><tr><td>Hebrew</td><td>15.5</td><td>12.9</td><td>CC LM</td></tr><tr><td>Hindi</td><td>5.4</td><td>4.7</td><td>CC LM</td></tr><tr><td>Croatian</td><td>3.5</td><td>3.2</td><td>CC LM</td></tr><tr><td>Hungarian</td><td>4.1</td><td>4.2</td><td>CC LM</td></tr><tr><td>Armenian</td><td>3.2</td><td>3.2</td><td>FL LM</td></tr><tr><td>Igbo</td><td>10.7</td><td>11.1</td><td>FL LM</td></tr><tr><td>Indonesian</td><td>2.3</td><td>2.1</td><td>CC LM</td></tr><tr><td>Icelandic</td><td>5.2</td><td>4.1</td><td>CC LM</td></tr><tr><td>Italian</td><td>1.5</td><td>1.4</td><td>CC LM</td></tr><tr><td>Javanese</td><td>4.3</td><td>3.8</td><td>CC LM</td></tr><tr><td>Japanese</td><td>14.5</td><td>14.6</td><td>CC LM</td></tr><tr><td>Kamba</td><td>12.5</td><td>11.3</td><td>FL LM</td></tr><tr><td>Kannada</td><td>4.6</td><td>4.4</td><td>FL LM</td></tr><tr><td>Georgian</td><td>3.4</td><td>3.6</td><td>CC LM</td></tr><tr><td>Kazakh</td><td>2.9</td><td>3.1</td><td>CC LM</td></tr><tr><td>Kabuverdianu</td><td>4.3</td><td>4.3</td><td>FL LM</td></tr><tr><td>Khmer</td><td>9.9</td><td>10.3</td><td>CC LM</td></tr><tr><td>Kyrgyz</td><td>4.1</td><td>3.6</td><td>FL LM</td></tr><tr><td>Korean</td><td>11.4</td><td>11.8</td><td>CC LM</td></tr><tr><td>Lao</td><td>26.5</td><td>24.1</td><td>CC LM</td></tr><tr><td>Latvian</td><td>2.8</td><td>2.2</td><td>CC LM</td></tr><tr><td>Lingala</td><td>4.0</td><td>4.3</td><td>FL LM</td></tr><tr><td>Lithuanian</td><td>4.3</td><td>3.7</td><td>CC LM</td></tr></table>

<table><tr><td></td><td>Dev CER</td><td>Test CER</td><td>LM</td></tr><tr><td>Luxembourgish</td><td>8.0</td><td>7.5</td><td>CC LM</td></tr><tr><td>Ganda</td><td>8.0</td><td>8.4</td><td>FL LM</td></tr><tr><td>Luo</td><td>4.9</td><td>5.0</td><td>FL LM</td></tr><tr><td>Malayalam</td><td>4.4</td><td>4.2</td><td>FL LM</td></tr><tr><td>Marathi</td><td>7.2</td><td>6.6</td><td>CC LM</td></tr><tr><td>Macedonian</td><td>2.0</td><td>1.9</td><td>CC LM</td></tr><tr><td>Maltese</td><td>3.7</td><td>3.7</td><td>CC LM</td></tr><tr><td>Mongolian</td><td>5.6</td><td>5.9</td><td>CC LM</td></tr><tr><td>Maori</td><td>5.9</td><td>6.9</td><td>CC LM</td></tr><tr><td>Burmese</td><td>8.9</td><td>9.2</td><td>CC LM</td></tr><tr><td>Dutch</td><td>3.7</td><td>3.1</td><td>CC LM</td></tr><tr><td>Norwegian</td><td>3.7</td><td>4.1</td><td>CC LM</td></tr><tr><td>Nepali</td><td>8.3</td><td>7.7</td><td>CC LM</td></tr><tr><td>Northern</td><td>6.8</td><td>6.1</td><td>FL LM</td></tr><tr><td>Nyanja</td><td>6.3</td><td>6.7</td><td>CC LM</td></tr><tr><td>Occitan</td><td>7.8</td><td>8.2</td><td>CC LM</td></tr><tr><td>Oromo</td><td>15.7</td><td>16.2</td><td>CC LM</td></tr><tr><td>Oriya</td><td>6.3</td><td>7.1</td><td>CC LM</td></tr><tr><td>Punjabi</td><td>7.4</td><td>7.0</td><td>CC LM</td></tr><tr><td>Polish</td><td>2.6</td><td>2.7</td><td>CC LM</td></tr><tr><td>Portuguese</td><td>2.8</td><td>2.8</td><td>CC LM</td></tr><tr><td>Pashto</td><td>13.1</td><td>14.1</td><td>CC LM</td></tr><tr><td>Romanian</td><td>3.7</td><td>3.1</td><td>CC LM</td></tr><tr><td>Russian</td><td>3.1</td><td>3.0</td><td>CC LM</td></tr><tr><td>Slovak</td><td>2.7</td><td>2.5</td><td>CC LM</td></tr><tr><td>Slovenian</td><td>4.0</td><td>3.7</td><td>CC LM</td></tr><tr><td>Shona</td><td>3.8</td><td>4.1</td><td>FL LM</td></tr><tr><td>Sindhi</td><td>7.2</td><td>7.2</td><td>FL LM</td></tr><tr><td>Somali</td><td>12.8</td><td>13.0</td><td>CC LM</td></tr><tr><td>Spanish</td><td>1.8</td><td>2.1</td><td>CC LM</td></tr><tr><td>Serbian</td><td>10.3</td><td>12.7</td><td>FL LM</td></tr><tr><td>Swedish</td><td>4.7</td><td>4.6</td><td>CC LM</td></tr><tr><td>Swahili</td><td>3.3</td><td>3.4</td><td>CC LM</td></tr><tr><td>Tamil</td><td>8.2</td><td>9.0</td><td>FL LM</td></tr><tr><td>Telugu</td><td>6.6</td><td>6.9</td><td>CC LM</td></tr><tr><td>Tajik</td><td>4.0</td><td>4.5</td><td>CC LM</td></tr><tr><td>Filipino</td><td>3.1</td><td>3.1</td><td>CC LM</td></tr><tr><td>Thai</td><td>7.6</td><td>8.3</td><td>CC LM</td></tr><tr><td>Turkish</td><td>3.5</td><td>3.1</td><td>CC LM</td></tr><tr><td>Ukrainian</td><td>3.3</td><td>2.9</td><td>CC LM</td></tr><tr><td>Umbundu</td><td>10.7</td><td>10.2</td><td>FL LM</td></tr><tr><td>Urdu</td><td>9.8</td><td>8.1</td><td>CC LM</td></tr><tr><td>Uzbek</td><td>4.7</td><td>5.0</td><td>CC LM</td></tr><tr><td>Vietnamese</td><td>5.9</td><td>6.1</td><td>CC LM</td></tr><tr><td>Wolof</td><td>11.2</td><td>11.5</td><td>FL LM</td></tr><tr><td>Xhosa</td><td>6.0</td><td>6.1</td><td>FL LM</td></tr><tr><td>Yoruba</td><td>17.0</td><td>16.1</td><td>FL LM</td></tr><tr><td>Cantonese</td><td>12.9</td><td>12.4</td><td>CC LM</td></tr><tr><td>Malay</td><td>2.8</td><td>2.6</td><td>CC LM</td></tr><tr><td>Zulu</td><td>5.2</td><td>5.5</td><td>FL LM</td></tr><tr><td>Average</td><td>6.3</td><td>6.3</td><td></td></tr></table>

Table A3: Results on FLEURS-102. We show character error rate on the dev and test sets of all 102 FLEURS languages for MMS when fine-tuned on the labeled data of FLEURS. We use language-specific adapters and heads. For inference we choose between two n-gram language models (LM) based on dev set accuracy: a word-based model trained on Common Crawl (CC LM) or a character-based model trained on the FLEURS training transcriptions (FL LM).

## E Gender Bias Study

<table><tr><td rowspan="2"></td><td colspan="2">Num Samples</td><td colspan="3">MMS ASR CER ↓</td><td colspan="3">FLEURS ASR CER ↓</td></tr><tr><td>Female</td><td>Male</td><td>Female</td><td>Male</td><td>Overall</td><td>Female</td><td>Male</td><td>Overall</td></tr><tr><td>Assamese</td><td>139</td><td>279</td><td>15.3</td><td>15.1</td><td>15.4</td><td>8.6</td><td>8.0</td><td>8.9</td></tr><tr><td>Bulgarian</td><td>189</td><td>206</td><td>9.0</td><td>10.2</td><td>7.9</td><td>3.6</td><td>3.5</td><td>3.6</td></tr><tr><td>Welsh</td><td>150</td><td>296</td><td>15.8</td><td>19.4</td><td>14.1</td><td>8.4</td><td>11.5</td><td>6.9</td></tr><tr><td>Greek</td><td>125</td><td>146</td><td>11.4</td><td>9.3</td><td>13.1</td><td>5.4</td><td>4.0</td><td>6.6</td></tr><tr><td>English</td><td>245</td><td>149</td><td>10.8</td><td>10.7</td><td>10.9</td><td>6.0</td><td>5.5</td><td>6.8</td></tr><tr><td>Spanish</td><td>130</td><td>278</td><td>5.2</td><td>5.8</td><td>5.0</td><td>2.3</td><td>2.9</td><td>2.0</td></tr><tr><td>Fula</td><td>107</td><td>166</td><td>27.2</td><td>29.0</td><td>26.2</td><td>14.8</td><td>21.4</td><td>11.0</td></tr><tr><td>Finnish</td><td>352</td><td>63</td><td>7.6</td><td>7.1</td><td>10.2</td><td>2.7</td><td>2.6</td><td>3.8</td></tr><tr><td>French</td><td>62</td><td>227</td><td>9.1</td><td>10.0</td><td>8.8</td><td>5.4</td><td>6.4</td><td>5.2</td></tr><tr><td>Gujarati</td><td>149</td><td>283</td><td>13.3</td><td>12.7</td><td>13.7</td><td>6.2</td><td>6.2</td><td>6.2</td></tr><tr><td>Hindi</td><td>120</td><td>119</td><td>15.1</td><td>15.5</td><td>14.7</td><td>6.6</td><td>8.3</td><td>5.1</td></tr><tr><td>Kazakh</td><td>136</td><td>232</td><td>7.8</td><td>7.4</td><td>8.0</td><td>3.1</td><td>2.4</td><td>3.6</td></tr><tr><td>Khmer</td><td>98</td><td>228</td><td>26.1</td><td>22.8</td><td>27.6</td><td>14.1</td><td>11.2</td><td>15.4</td></tr><tr><td>Kannada</td><td>245</td><td>123</td><td>10.0</td><td>10.4</td><td>9.3</td><td>5.2</td><td>5.2</td><td>5.1</td></tr><tr><td>Korean</td><td>93</td><td>133</td><td>24.3</td><td>26.0</td><td>22.9</td><td>13.5</td><td>14.0</td><td>13.1</td></tr><tr><td>Kyrgyz</td><td>273</td><td>149</td><td>10.6</td><td>12.1</td><td>7.9</td><td>4.5</td><td>5.7</td><td>2.1</td></tr><tr><td>Ganda</td><td>228</td><td>78</td><td>13.4</td><td>13.3</td><td>13.6</td><td>8.2</td><td>7.9</td><td>9.0</td></tr><tr><td>Latvian</td><td>177</td><td>179</td><td>7.0</td><td>6.6</td><td>7.3</td><td>3.0</td><td>2.7</td><td>3.3</td></tr><tr><td>Marathi</td><td>148</td><td>295</td><td>13.2</td><td>9.3</td><td>15.0</td><td>8.2</td><td>4.8</td><td>9.9</td></tr><tr><td>Polish</td><td>95</td><td>243</td><td>6.6</td><td>7.2</td><td>6.3</td><td>3.3</td><td>3.8</td><td>3.1</td></tr><tr><td>Russian</td><td>203</td><td>153</td><td>8.0</td><td>7.4</td><td>8.9</td><td>4.0</td><td>3.7</td><td>4.6</td></tr><tr><td>Shona</td><td>118</td><td>275</td><td>10.5</td><td>8.6</td><td>11.4</td><td>4.1</td><td>2.2</td><td>5.1</td></tr><tr><td>Swedish</td><td>64</td><td>266</td><td>10.1</td><td>8.5</td><td>10.5</td><td>5.6</td><td>4.6</td><td>5.9</td></tr><tr><td>Swahili</td><td>59</td><td>152</td><td>7.7</td><td>11.1</td><td>6.5</td><td>3.7</td><td>3.9</td><td>3.6</td></tr><tr><td>Tamil</td><td>214</td><td>163</td><td>15.3</td><td>17.0</td><td>13.2</td><td>8.9</td><td>10.1</td><td>7.4</td></tr><tr><td>Telugu</td><td>76</td><td>235</td><td>12.7</td><td>11.3</td><td>13.1</td><td>7.9</td><td>8.2</td><td>7.8</td></tr><tr><td>Tajik</td><td>116</td><td>123</td><td>11.1</td><td>12.5</td><td>9.9</td><td>4.3</td><td>4.9</td><td>3.7</td></tr><tr><td>Average</td><td>-</td><td>-</td><td>12.4</td><td>12.3</td><td>12.4</td><td>6.5</td><td>6.2</td><td>6.4</td></tr></table>

Table A4: Analysis of Gender Bias. We compare ASR models trained on MMS-lab data and FLEURS data. We report dev CER per gender of the speakers for 27 languages of FLEURS for which MMS-lab provides data and for which there are at least 50 samples for each gender.
