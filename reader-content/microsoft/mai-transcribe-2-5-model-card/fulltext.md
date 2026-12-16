---
id: microsoft:mai-transcribe-2-5-model-card
title: MAI-Transcribe-2.5 Model Card
source_url: https://microsoft.ai/news/mai-transcribe-2-5/
source_sha256: 9eeb03c341e6535fd41c441d8e52a3d5f0a0a050c3b92ba7a836a21f70769eeb
ocr_sha256: cc6359369e0f480534245fb22a92d7303cf3b292e0e32512ec3457fb97cbb1ca
---

# MAI-Transcribe-2.5 Model Card

Last updated: December 1, 2026

## Model summary

MAI-Transcribe-2.5 is the newest model in our speech-to-text family. It makes fewer errors than MAI-Transcribe-2 in every language we benchmark, separates speakers more accurately, and now covers 65 languages with automatic language detection for multilingual recordings. Keyword biasing accepts up to 10,000 words, so a full product catalog, customer list, or clinical vocabulary can guide a single transcription.

## Overview

### About this model

MAI-Transcribe-2.5 is a speech-to-text model built in-house by the Microsoft AI team. It transcribes reliably across 65 languages, accents, speaking styles, and noisy environments. It powers video captions, meeting transcription, accessibility tools, call analysis, content creation workflows, and voice agents. Speaker diarization separates and labels each speaker in a recording, and word-level timestamps show exactly who spoke and when. Keyword biasing makes transcription domain-aware, so industry and scientific terms, proper names, and other specialized vocabulary come out right.

### Key capabilities

- Lowest mean error rate in our 21-language accuracy benchmark, with lower WER than MAI-Transcribe-2 in all 21 languages.

- Transcription across 65 languages, with automatic language identification that also handles multilingual recordings.

- Improved speaker diarization that identifies and separates multiple speakers within the same audio recording.

- Keyword biasing with up to 10,000 words to recognize domain-specific terminology, abbreviations, and ambiguous terms.

- Word-level timestamps with precise timing for every word, enabling alignment, search, and editing workflows.

- Configurable transcription style. Verbatim captures speech exactly as spoken, including fillers and false starts, for compliance and analysis. Clean removes disfluencies for readable captions, notes, and published transcripts.

- Holds up in noisy, real-world conditions and across diverse accents and dialects.

- Faster inference with lower latency, especially for long-form audio, with up to 10× faster processing than competitors.

## Performance and quality

### Best transcription accuracy across 21 languages

On our 21-language accuracy benchmark, MAI-Transcribe-2.5 has the best average rank (1.05) and the lowest mean error rate (7.45%). That is about 22% fewer errors than MAI-Transcribe-2 (9.50%). It has the lowest error rate in 20 of the 21 languages. The exception is English, where ElevenLabs Scribe v2 scores 2.75% against 3.01% for MAI-Transcribe-2.5.

**MAI Transcribe 2.5 has the lowest average error rate across 21 languages**

Word error rate (WER) by language on David AI's multilingual leaderboard, with character error rate (CER) for Japanese, Korean, Thai and Chinese. Separated audio channels. Lower is better; darker cells are lower within each column.

Lower □ Higher error rate

| Model | Avg. rank | Mean | AR WER | BN WER | DE WER | EN WER | ES WER | FR WER | HI WER | ID WER | IT WER | JA CER | KO CER | MR WER | PT WER | RU WER | TA WER | TE WER | TH CER | TL WER | TR WER | VI WER | ZH CER |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MAI Transcribe 2.5 | 1.05 | 7.45 | 7.58 | 13.70 | 4.64 | 3.01 | 3.59 | 5.21 | 5.32 | 7.30 | 5.28 | 4.55 | 2.95 | 8.58 | 5.04 | 6.87 | 22.62 | 22.93 | 4.19 | 9.47 | 5.02 | 5.31 | 3.20 |
| MAI Transcribe 2 | 2.38 | 9.50 | 9.59 | 15.99 | 6.39 | 4.20 | 4.92 | 7.25 | 8.76 | 8.91 | 7.09 | 5.64 | 4.10 | 11.63 | 6.07 | 8.09 | 25.62 | 28.83 | 5.33 | 12.52 | 6.95 | 7.02 | 4.60 |
| Scribe v3 | 5.67 | 14.02 | 22.65 | 18.82 | 7.68 | 3.22 | 5.08 | 12.28 | 15.60 | 15.47 | 9.92 | 6.53 | 5.11 | 21.55 | 8.26 | 16.59 | 35.73 | 44.53 | 7.04 | 14.72 | 10.76 | 8.37 | 4.59 |
| Scribe v2 | 6.05 | 14.26 | 19.23 | 19.80 | 7.44 | 2.75 | 5.22 | 12.61 | 17.85 | 14.98 | 9.85 | 7.01 | 6.19 | 22.13 | 8.27 | 15.94 | 40.93 | 44.27 | 7.23 | 16.74 | 7.27 | 9.34 | 4.36 |
| Nemotron 3.5 Transcribe | 6.95 | 14.72 | 15.58 | 22.56 | 8.59 | 4.93 | 5.39 | 12.35 | 11.17 | 18.06 | 9.18 | 7.33 | 5.04 | 19.76 | 8.78 | 12.88 | 39.23 | 35.32 | 7.69 | 30.18 | 13.03 | 15.30 | 6.84 |
| Grok Voice Transcribe 2.0 | 8.19 | 9.36 | 16.21 | — | 7.99 | 3.91 | 5.66 | 11.20 | 11.15 | 11.32 | 10.45 | 6.48 | 4.43 | — | 8.07 | 10.34 | — | — | 7.03 | 15.73 | 14.35 | 9.05 | 5.72 |
| Azure LLM Speech | 8.52 | 14.72 | 18.72 | — | 9.01 | 4.20 | 8.27 | 15.71 | 13.10 | 14.60 | 10.66 | 8.69 | 5.81 | 19.60 | 8.34 | 14.26 | 43.34 | 39.20 | 11.62 | 16.06 | 12.99 | 11.74 | 8.58 |
| Gemini 3.5 Transcribe | 8.71 | 13.76 | 23.40 | 18.34 | 10.95 | 4.81 | 7.16 | 13.19 | 15.71 | 14.33 | 11.16 | 7.55 | 5.77 | 18.20 | 8.78 | 14.28 | — | 37.97 | 10.06 | 17.90 | 14.82 | 11.11 | 9.70 |
| Muse Voice Transcribe 1.0 | 10.10 | 15.42 | 20.55 | 17.06 | 14.26 | 5.87 | 10.43 | 18.09 | 11.63 | 15.32 | 12.94 | 7.59 | 5.81 | 19.61 | 12.39 | — | 32.70 | 46.66 | 8.86 | 17.25 | 14.49 | 11.51 | 5.38 |
| Voxtral Small Transcribe 3.0 | 10.52 | 26.08 | 26.35 | 66.79 | 9.88 | 3.70 | 7.86 | 14.34 | 89.09 | 17.84 | 10.94 | 9.78 | 7.08 | 35.55 | 11.51 | 14.08 | 29.97 | 35.31 | 10.89 | 75.93 | 48.60 | 14.17 | 7.93 |
| GPT-Transcribe | 10.52 | 16.16 | 22.20 | 24.23 | 13.90 | 5.79 | 10.06 | 15.82 | 13.22 | 15.79 | 12.78 | 8.10 | 6.98 | 20.97 | 11.22 | 15.65 | 33.25 | 39.41 | 10.40 | 20.79 | 16.97 | 14.14 | 7.79 |

### Consistently high quality across 64 FLEURS languages

On the FLEURS benchmark (test split, language specified), MAI-Transcribe-2.5 reaches a mean word error rate of 4.5% across 64 languages. ElevenLabs Scribe v3 follows at 5.2%, then Gemini 3.5 Transcribe at 6.5% and GPT-Transcribe at 12.4%. Serbian is left out of the average because the models output it in different scripts, which makes WER unreliable.

**MAI Transcribe 2.5 has the lowest word error rate on FLEURS across 64 languages**

Mean per-example word error rate (WER) on the FLEURS test split, with the spoken language specified. Lower is better.

![](images/f29d8e25f0a69880d33b6c478a79add9899a21ec3c976386cc88dfb48623dc10.webp)  
Serbian is excluded from the average because models output different scripts. Whisper large-v3 does not support Odia and is scored at 0% for that language.

### Knowing who said what

Across our diarization and multi-speaker evaluations, MAI-Transcribe-2.5 is consistently one of the best models at working out who said what. On the David.ai ASR benchmark, MAI-Transcribe-2.5:

- is among the models with the lowest diarization error rate (DER). Its overall DER is 21.23%, third behind two NVIDIA Nemotron models and ahead of ElevenLabs Scribe, pyannote, Gemini, and Azure LLM Speech.

- leads on cpWER (concatenated minimum-permutation word error rate), which scores transcription and speaker attribution together. It captures how well the model transcribes what each speaker said.

Compared with MAI-Transcribe-2, overall DER falls from 22.85% to 21.23% and the average rank across languages improves from 6.38 to 4.62. Per-language DER for MAI-Transcribe-2.5 ranges from 18.05% in Thai to 25.27% in Korean. For call center interactions, podcasts, and meetings, getting the speaker right is as important as getting the words right.

**MAI Transcribe 2.5 is among the models with the lowest diarization error rate**

Overall diarization error rate (DER) by language on David AI's leaderboard, all overlap levels. Lower is better; darker cells are lower within each column.

Lower □ Higher error rate

| Model | Avg. rank | Overall | AR | BN | DE | EN | ES | FR | HI | ID | IT | JA | KO | MR | PT | RU | TA | TE | TH | TL | TR | VI | ZH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nemotron 3.5 Transcribe | 2.00 | 18.45 | 17.43 | 15.48 | 14.60 | 16.59 | 17.84 | 18.13 | 17.29 | 21.18 | 21.95 | 22.20 | 19.35 | 18.33 | 15.76 | 17.17 | 14.86 | 17.53 | 12.08 | 21.76 | 17.83 | 29.06 | 22.89 |
| Nemotron 3 Diarization | 2.43 | 18.38 | 17.44 | 15.53 | 14.62 | 16.54 | 17.87 | 18.16 | 17.32 | 21.19 | 21.94 | 22.20 | 19.32 | 18.40 | 15.75 | 17.21 | 14.88 | 17.10 | 12.30 | 21.76 | 17.85 | 27.35 | 23.02 |
| MAI Transcribe 2.5 | 4.62 | 21.23 | 20.94 | 18.81 | 18.99 | 20.41 | 22.02 | 21.38 | 19.73 | 24.28 | 22.34 | 24.61 | 25.27 | 19.96 | 21.15 | 22.55 | 19.10 | 22.18 | 18.05 | 21.95 | 19.75 | 23.32 | 19.64 |
| Scribe v2 | 5.81 | 23.37 | 20.72 | 23.31 | 20.65 | 20.82 | 20.07 | 23.31 | 23.96 | 25.25 | 20.13 | 36.04 | 33.05 | 20.83 | 20.39 | 20.79 | 18.90 | 22.26 | 26.32 | 21.40 | 18.66 | 23.32 | 29.37 |
| Scribe v3 | 5.95 | 23.39 | 21.71 | 22.93 | 20.88 | 20.67 | 20.15 | 23.71 | 23.07 | 23.78 | 20.47 | 34.88 | 33.24 | 20.83 | 20.67 | 20.93 | 18.43 | 23.92 | 26.13 | 20.99 | 19.22 | 23.04 | 30.38 |
| MAI Transcribe 2 | 6.38 | 22.85 | 20.81 | 20.06 | 20.93 | 22.41 | 22.05 | 22.97 | 20.11 | 24.39 | 20.49 | 31.36 | 29.50 | 21.09 | 22.22 | 22.41 | 17.38 | 23.15 | 27.37 | 22.06 | 20.64 | 23.69 | 23.90 |
| Grok Voice Transcribe 2.0 | 9.67 | 24.69 | 21.52 | — | 23.12 | 22.25 | 20.60 | 25.26 | 18.79 | 23.60 | 19.74 | 47.49 | 29.56 | — | 24.20 | 22.01 | — | — | 36.65 | 19.87 | 19.83 | 22.44 | 19.56 |
| Gemini 3.5 Transcribe | 12.48 | 28.76 | 29.24 | 25.13 | 27.49 | 26.99 | 30.59 | 30.80 | 29.21 | 29.40 | 23.90 | 36.40 | 33.89 | 26.39 | 23.24 | 26.00 | — | 26.80 | 29.23 | 30.51 | 24.90 | 32.93 | 32.29 |
| Voxtral Mini Transcribe 3.0 | 13.43 | 30.73 | 32.33 | 26.01 | 28.56 | 30.68 | 30.88 | 31.12 | 31.54 | 32.24 | 28.85 | 41.40 | 37.37 | 28.16 | 28.84 | 29.73 | 22.33 | 28.40 | 32.86 | 30.17 | 26.26 | 32.50 | 34.84 |
| Azure LLM Speech | 13.57 | 30.95 | 28.28 | — | 27.65 | 28.40 | 29.43 | 28.39 | 27.02 | 32.48 | 30.04 | 40.50 | 39.54 | 31.82 | 31.70 | 31.61 | 27.43 | 33.93 | 31.22 | 28.25 | 25.57 | 32.35 | 32.51 |
| Voxtral Small Transcribe 3.0 | 14.00 | 30.91 | 33.81 | 25.54 | 28.82 | 31.00 | 31.15 | 31.48 | 31.81 | 32.61 | 29.65 | 40.98 | 37.49 | 27.72 | 28.93 | 30.00 | 22.50 | 28.23 | 31.05 | 30.26 | 26.18 | 32.68 | 37.53 |
| Muse Voice Transcribe 1.0 | 17.10 | 35.91 | 32.89 | 29.28 | 34.92 | 38.42 | 38.26 | 38.72 | 32.74 | 37.77 | 34.46 | 41.32 | 42.08 | 33.92 | 38.53 | — | 28.94 | 33.59 | 33.08 | 39.15 | 32.42 | 41.35 | 36.94 |
| AssemblyAI STT 3.7 | 17.43 | 36.37 | 33.88 | — | 28.33 | 26.23 | 26.60 | 28.73 | 60.88 | — | 25.15 | 42.22 | 41.46 | 52.56 | 31.24 | 37.14 | — | — | — | — | 32.53 | 40.94 | 35.48 |
| Reson8 Rumble-2 | 17.48 | 39.79 | 38.64 | 51.30 | 32.49 | 35.89 | 37.11 | 36.61 | 51.43 | 37.41 | 35.90 | 41.36 | 40.00 | 49.71 | 36.18 | 36.26 | 50.28 | — | 39.54 | 37.23 | 30.20 | 40.34 | 36.37 |
| gpt-4o-transcribe-diarize | 18.14 | 37.55 | 32.80 | 31.47 | 37.93 | 39.79 | 39.59 | 38.99 | 33.95 | 40.20 | 35.40 | 43.90 | 42.64 | 34.79 | 40.54 | 40.28 | 30.55 | 37.55 | 37.55 | 39.98 | 32.82 | 41.11 | 37.35 |
| Voxtral Mini Transcribe 2.0 | 18.14 | 33.14 | 37.91 | — | 28.88 | 31.20 | 31.63 | 31.91 | 33.08 | — | 31.49 | 41.39 | 37.28 | — | 29.63 | 30.17 | — | — | — | — | — | — | 32.28 |

### Keyword biasing with up to 10,000 words

Acronyms, product names, and people's names are some of the hardest things to transcribe and format correctly. Keyword biasing lets you tell the model which terms to expect, so it detects them in the audio and spells them the way you need. MAI-Transcribe-2.5 accepts keyword lists of up to 10,000 words, large enough for an entire product catalog, a customer directory, or a medical formulary.

## Use cases

### Key use cases

| Use case | Scenario | Solution |
| --- | --- | --- |
| Contact center transcription | A contact center needs accurate transcripts of every customer call for quality assurance, agent coaching, and compliance. | Transcribe calls with diarization to separate agent and customer turns, and apply keyword biasing for product, policy, and account terminology. |
| Clinical note taking | A healthcare provider wants clinicians to spend less time on documentation after patient visits. | Transcribe consultations with keyword biasing for medications, procedures, and clinical terms, using diarization to distinguish clinician from patient before generating structured notes. |
| Meeting transcription | An enterprise wants searchable, attributed records of internal meetings. | Transcribe recordings with speaker labels and word-level timestamps, producing transcripts ready for summarization and action-item extraction. |
| Sales conversation intelligence | A revenue team analyzes sales calls to track objections, competitor mentions, and coaching opportunities. | Transcribe calls with speaker separation and word-level timing so keywords and talk-time ratios can be measured per participant. |
| Voice agent transcripts and evaluation | A team operating voice agents needs reliable transcripts to evaluate, debug, and improve agent behavior. | Transcribe recorded agent sessions with speaker labels and timestamps to score task completion, interruptions, and error cases. |
| Video subtitling and localization | A video platform needs subtitles for uploaded content and a base for translation. | Transcribe full video audio with word-level timestamps to produce precisely aligned subtitle tracks ready for localization. |
| Accessibility and compliance | An organization must make audio content accessible to deaf and hard-of-hearing users. | Transcribe meetings, announcements, and media to provide text alternatives that support accessibility regulations and inclusive access. |
| Media archiving and search | A media company needs searchable metadata across a large video and audio archive. | Transcribe files in bulk, generating time-aligned, speaker-attributed transcripts that make archives searchable down to the word. |
| E-learning and lecture capture | An education platform provides transcripts and captions for course content. | Process prerecorded lectures into text transcripts, using keyword biasing to capture technical and scientific terminology. |
| Podcast and content production | A studio needs transcripts to power show notes, clips, and text-based audio editing. | Generate speaker-labeled transcripts with word-level timing so editors can cut, quote, and repurpose audio directly from text. |
| Legal and financial documentation | A legal or financial services provider needs accurate records of hearings, depositions, and advisory calls. | Transcribe with keyword biasing for legal and financial terminology and diarization to attribute each statement to the correct speaker. |
| Dictation and voice notes | A productivity application lets users capture notes, emails, and reports by voice. | Transcribe short-form audio quickly and accurately, with keyword biasing for user-specific names and jargon. |
| Live captions | A virtual event platform provides near-real-time captions for webinars. | Chunk audio and transcribe spoken content into captions displayed during the event. |
| Market research | A research firm analyzes customer feedback from interviews and focus groups. | Convert recordings into speaker-separated text, enabling easier analysis and insights extraction. |
| Multilingual content operations | A global team processes recordings in many languages without knowing the language in advance. | Rely on automatic language identification to route and transcribe each file across 65 supported languages. |

## Pricing

$0.10 per hour of audio.

## Technical specs

### Input formats

WAV, MP3, FLAC

Max file size: 300 MB / 2 hours.

### Supported languages

65 languages:

Afrikaans, Arabic, Armenian, Assamese, Azerbaijani, Bengali, Bosnian, Bulgarian, Burmese, Cantonese, Catalan, Chinese, Croatian, Czech, Danish, Dutch, English, Estonian, Filipino, Finnish, French, Galician, German, Greek, Gujarati, Hebrew, Hindi, Hungarian, Icelandic, Indonesian, Italian, Japanese, Javanese, Kannada, Kazakh, Korean, Latvian, Lithuanian, Macedonian, Malay, Malayalam, Marathi, Nepali, Norwegian Bokmål, Odia, Persian (Farsi), Polish, Portuguese, Punjabi, Romanian, Russian, Serbian, Slovak, Slovenian, Spanish, Swahili, Swedish, Tamil, Telugu, Thai, Turkish, Ukrainian, Urdu, Vietnamese, Welsh.

### Model architecture

Autoregressive speech-to-text model.

### Sample JSON response

```json
{
    "durationMilliseconds": 4000,
    "combinedPhrases": [
    { "text": "Gotcha.\nThat makes sense.\nDifferent classification.\nYeah, they they kind of..." }
    ],
    "phrases": [
    { "speaker": 0, "offsetMilliseconds": 80, "durationMilliseconds": 339,
    "text": "Gotcha.", "locale": "en", "confidence": 0 },
    { "speaker": 1, "offsetMilliseconds": 800, "durationMilliseconds": 460,
    "text": "That makes sense.", "locale": "en", "confidence": 0 },
    { "speaker": 0, "offsetMilliseconds": 1360, "durationMilliseconds": 860,
    "text": "Different classification.", "locale": "en", "confidence": 0 },
    { "speaker": 1, "offsetMilliseconds": 2320, "durationMilliseconds": 1200,
    "text": "Yeah, they they kind of...", "locale": "en", "confidence": 0 }
    ]
}
```

## Supported Azure regions

MAI-Transcribe-2.5 is available in the following Azure regions:

- Central India

- North Europe

- West Europe

- Central US

- Southeast Asia

- West US

- East US

- Sweden Central

- West US 2

## Distribution

You can call the model in one of two ways, depending on your preferred setup:

- Azure Speech SDK: access MAI-Transcribe-2.5 through the Azure Speech SDK.

- REST API: use the REST API directly to access the Speech service. For an example, see LLM Speech.

## More information

Learn more in the full Azure Speech Service documentation.
