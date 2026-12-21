---
id: microsoft:mai-transcribe-2-model-card
title: MAI-Transcribe-2 Model Card
source_url: https://microsoft.ai/models/mai-transcribe-2/
source_sha256: 88eaab3cd6cffeb3793c835c1d24cbff2f30c88e931c970b0c61cf094c5d8987
ocr_sha256: b03d5f27f66bc36cb1857579992254a2c63e731e84a5d16d9265ea6461f6dc47
---
# MAI-Transcribe-2 Model Card

Date: September 3, 2026

## Model summary

The second generation of our speech-to-text model family: more accurate, faster, and built to handle a wider range of real-world audio. MAI-Transcribe-2 transcribes reliably across accents, speaking styles, and noisy environments, and now covers 60 languages with automatic language detection for multilingual recordings. This generation adds speaker diarization and word-level timestamps, along with keyword biasing for domain-aware transcription that better recognizes industry and scientific terms, proper names, and other domain-specific terminology.

## Overview

## About this model

MAI-Transcribe-2 is a speech-to-text model built in-house by the Microsoft AI team, delivering reliable transcription across 60 languages. It powers video captions, meeting transcription, clinical and call center documentation, accessibility tools, content creation workflows, and voice agents. Beyond raw transcription, this generation adds speaker diarization to separate and label multiple speakers in a single recording, and word-level timestamps that pinpoint exactly who spoke and when. Keyword biasing makes transcription domain-aware, improving recognition of specialized vocabulary.

## Key capabilities

- Best-in-class transcription accuracy across 60 languages.

- Speaker diarization: identifies and separates multiple speakers within the same audio recording.

- Word-level timestamps: precise timing for every word, enabling alignment, search, and editing workflows.

- Robust in noisy, real-world conditions.

- Faster inference with substantially lower latency, especially for long-form audio, with up to 10× faster processing than competitors.

- Automatic language identification.

- Keyword biasing to handle domain specific terminology, abbreviations or disambiguating terms.

- Configurable transcription style: verbatim captures speech exactly as spoken, including fillers and false starts, for compliance and analysis workloads; clean removes disfluencies for readable captions, notes, and published transcripts.

## Performance and quality

## Consistently high quality across 60 languages

MAI-Transcribe-2 transcribes with high accuracy across all 60 supported languages, making it particularly interesting for global products. This is reflected by the FLEURS benchmark where MAI-Transcribe-2 achieves the lowest average word error rate (WER) across languages when compared to comparable transcription systems, without needing the language to be specified in advance.

FLEURS Benchmark results (test split, inferred language, across 60 languages):

Average Word-Error-Rate across 60 Languages

![](images/1ea878a7fe89890107e741d6480c69cfe188871b6444e0e994f544d68fdc2d5e.webp)

## Improved noise robustness

Even on common languages like English, there were notable improvements driven by targeted quality gains and better noise robustness. This is demonstrated by the English-only speech-to-text benchmark of Artificial Analysis (AA), where MAI-Transcribe-2 ranks #2 on the Artificial Analysis speech-to-text leaderboard.

## Boosting transcription quality via keyword biasing

Transcribing and formatting acronyms or names correctly is very challenging. MAI-Transcribe-2 features keyword biasing which allows users to improve transcription accuracy by informing the model about domain-specific terminology or names. By adding important terms and names to the model's keyword context, we ensure that the model detects them in the audio and transcribes them correctly.

## Faster long-form transcription

Thanks to improvements on how the model handles long audios, it transcribes long-form much faster, for example, 1 hour of audio in about 10 secs.

## Use cases

## Key use cases

<table><tr><td>Use case</td><td>Scenario</td><td>Solution</td></tr><tr><td>Contact center transcription</td><td>A contact center needs accurate transcripts of every customer call for quality assurance, agent coaching, and compliance.</td><td>Transcribe calls with diarization to separate agent and customer turns, and apply keyword biasing for product, policy, and account terminology.</td></tr><tr><td>Clinical note taking</td><td>A healthcare provider wants clinicians to spend less time on documentation after patient visits.</td><td>Transcribe consultations with keyword biasing for medications, procedures, and clinical terms, using diarization to distinguish clinician from patient before generating structured notes. (example)</td></tr><tr><td>Meeting transcription</td><td>An enterprise wants searchable, attributed records of internal meetings.</td><td>Transcribe recordings with speaker labels and word-level timestamps, producing transcripts ready for summarization and action-item extraction.</td></tr><tr><td>Sales conversation intelligence</td><td>A revenue team analyzes sales calls to track objections, competitor mentions, and coaching opportunities.</td><td>Transcribe calls with speaker separation and word-level timing so keywords and talk-time ratios can be measured per participant.</td></tr><tr><td>Voice agent transcripts and evaluation</td><td>A team operating voice agents needs reliable transcripts to evaluate, debug, and improve agent behavior.</td><td>Transcribe recorded agent sessions with speaker labels and timestamps to score task completion, interruptions, and error cases. (example)</td></tr><tr><td>Video subtitling and localization</td><td>A video platform needs subtitles for uploaded content and a base for translation.</td><td>Transcribe full video audio with word-level timestamps to produce precisely aligned subtitle tracks ready for localization.</td></tr><tr><td>Accessibility and compliance</td><td>An organization must make audio content accessible to deaf and hard-of-hearing users.</td><td>Transcribe meetings, announcements, and media to provide text alternatives that support accessibility regulations and inclusive access.</td></tr><tr><td>Media archiving and search</td><td>A media company needs searchable metadata across a large video and audio archive.</td><td>Transcribe files in bulk, generating time-aligned, speaker-attributed transcripts that make archives searchable down to the word.</td></tr><tr><td>E-learning and lecture capture</td><td>An education platform provides transcripts and captions for course content.</td><td>Process prerecorded lectures into text transcripts, using keyword biasing to capture technical and scientific terminology.</td></tr><tr><td>Podcast and content production</td><td>A studio needs transcripts to power show notes, clips, and text-based audio editing.</td><td>Generate speaker-labeled transcripts with word-level timing so editors can cut, quote, and repurpose audio directly from text.</td></tr><tr><td>Legal and financial documentation</td><td>A legal or financial services provider needs accurate records of hearings, depositions, and advisory calls.</td><td>Transcribe with keyword biasing for legal and financial terminology and diarization to attribute each statement to the correct speaker.</td></tr><tr><td>Dictation and voice notes</td><td>A productivity application lets users capture notes, emails, and reports by voice.</td><td>Transcribe short-form audio quickly and accurately, with keyword biasing for user-specific names and jargon.</td></tr><tr><td>Live captions</td><td>A virtual event platform provides real-time captions for webinars.</td><td>Chunk audio and transcribe spoken content into captions displayed live during the event.</td></tr><tr><td>Market research</td><td>A research firm analyzes customer feedback from interviews and focus groups.</td><td>Convert recordings into speaker-separated text, enabling easier analysis and insights extraction.</td></tr><tr><td>Multilingual content operations</td><td>A global team processes recordings in many languages without knowing the language in advance.</td><td>Rely on automatic language identification to route and transcribe each file across 60 supported languages.</td></tr></table>

## Pricing

MAI-Transcribe-2 will be priced at $0.10 per hour as a limited-time offer.

## Input formats

WAV, MP3, FLAC

Max file size: 300 MB / 2 hours.

## Supported languages

Afrikaans, Arabic, Armenian, Assamese, Azerbaijani, Bengali, Bosnian, Bulgarian, Cantonese, Catalan, Chinese, Czech, Danish, Dutch, English, Estonian, Filipino, Finnish, French, Galician, German, Greek, Gujarati, Hebrew, Hindi, Hungarian, Icelandic, Indonesian, Italian, Japanese, Kannada, Kazakh, Korean, Latvian, Lithuanian, Macedonian, Malay, Malayalam, Marathi, Nepali, Norwegian Bokmål, Odia, Persian (Farsi), Polish, Portuguese, Punjabi, Romanian, Russian, Slovak, Slovenian, Spanish, Swahili, Swedish, Tamil, Telugu, Thai, Turkish, Ukrainian, Urdu, Vietnamese.

Per-language word error rate

Lower is better

FLEURS test set, forced language · All 60 languages · The lowest score in each language is shown in bold.

<table><tr><td>Language</td><td>MAI-Transcribe-2</td><td>Gemini 3.1 Pro</td><td>Gemini 3.5 Transcribe*</td><td>Scribe v2</td><td>Gemini 3.6 Flash*</td><td>GPT-transcribe</td><td>Whisper v3-large</td></tr><tr><td>Afrikaans AF</td><td>13.1%</td><td>11.7%</td><td>12.7%</td><td>10.6%</td><td>16.4%</td><td>18.8%</td><td>33.0%</td></tr><tr><td>Arabic AR</td><td>8.7%</td><td>9.8%</td><td>8.9%</td><td>9.6%</td><td>10.1%</td><td>10.3%</td><td>14.7%</td></tr><tr><td>Armenian HY</td><td>12.6%</td><td>6.1%</td><td>6.9%</td><td>6.1%</td><td>8.9%</td><td>11.2%</td><td>48.1%</td></tr><tr><td>Assamese AS</td><td>8.7%</td><td>8.7%</td><td>10.3%</td><td>11.4%</td><td>11.1%</td><td>21.5%</td><td>108.9%</td></tr><tr><td>Azerbaijani AZ</td><td>9.4%</td><td>6.6%</td><td>7.4%</td><td>9.1%</td><td>8.2%</td><td>10.9%</td><td>21.3%</td></tr><tr><td>Bengali BN</td><td>4.8%</td><td>5.1%</td><td>5.0%</td><td>6.9%</td><td>6.0%</td><td>8.9%</td><td>46.4%</td></tr><tr><td>Bosnian BS</td><td>4.7%</td><td>4.8%</td><td>14.1%</td><td>4.9%</td><td>6.9%</td><td>53.4%</td><td>13.5%</td></tr><tr><td>Bulgarian BG</td><td>5.1%</td><td>4.5%</td><td>5.2%</td><td>4.5%</td><td>4.5%</td><td>6.7%</td><td>13.1%</td></tr><tr><td>Cantonese YUE</td><td>6.6%</td><td>5.6%</td><td>9.9%</td><td>21.2%</td><td>13.1%</td><td>7.8%</td><td>21.9%</td></tr><tr><td>Catalan CA</td><td>2.8%</td><td>2.6%</td><td>3.4%</td><td>2.9%</td><td>5.3%</td><td>3.8%</td><td>5.0%</td></tr><tr><td>Chinese ZH</td><td>4.5%</td><td>9.2%</td><td>6.1%</td><td>5.6%</td><td>8.9%</td><td>6.2%</td><td>7.0%</td></tr><tr><td>Czech CS</td><td>3.9%</td><td>3.3%</td><td>5.3%</td><td>4.3%</td><td>6.1%</td><td>5.3%</td><td>10.7%</td></tr><tr><td>Danish DA</td><td>5.4%</td><td>5.3%</td><td>7.5%</td><td>5.3%</td><td>9.3%</td><td>8.2%</td><td>13.2%</td></tr><tr><td>Dutch NL</td><td>3.6%</td><td>3.4%</td><td>3.8%</td><td>3.7%</td><td>4.8%</td><td>4.0%</td><td>5.7%</td></tr><tr><td>English EN</td><td>2.7%</td><td>2.6%</td><td>2.8%</td><td>2.6%</td><td>3.0%</td><td>3.2%</td><td>4.2%</td></tr><tr><td>Estonian ET</td><td>5.9%</td><td>4.6%</td><td>6.6%</td><td>6.6%</td><td>7.1%</td><td>8.3%</td><td>18.8%</td></tr><tr><td>Filipino FIL</td><td>5.9%</td><td>7.7%</td><td>6.3%</td><td>7.6%</td><td>10.9%</td><td>8.9%</td><td>11.0%</td></tr><tr><td>Finnish FI</td><td>3.9%</td><td>3.1%</td><td>5.4%</td><td>3.1%</td><td>5.5%</td><td>4.9%</td><td>7.9%</td></tr><tr><td>French FR</td><td>2.8%</td><td>2.9%</td><td>3.7%</td><td>3.6%</td><td>3.7%</td><td>3.7%</td><td>5.4%</td></tr><tr><td>Galician GL</td><td>3.9%</td><td>4.1%</td><td>4.8%</td><td>4.4%</td><td>5.9%</td><td>6.5%</td><td>13.6%</td></tr><tr><td>German DE</td><td>2.8%</td><td>2.8%</td><td>2.9%</td><td>3.6%</td><td>3.3%</td><td>3.2%</td><td>4.1%</td></tr><tr><td>Greek EL</td><td>4.2%</td><td>5.1%</td><td>7.0%</td><td>4.8%</td><td>9.6%</td><td>6.5%</td><td>12.2%</td></tr><tr><td>Gujarati GU</td><td>4.9%</td><td>5.3%</td><td>5.4%</td><td>6.5%</td><td>6.1%</td><td>12.6%</td><td>28.0%</td></tr><tr><td>Hebrew HE</td><td>13.7%</td><td>13.9%</td><td>18.0%</td><td>16.0%</td><td>19.7%</td><td>22.2%</td><td>26.8%</td></tr><tr><td>Hindi HI</td><td>3.7%</td><td>4.3%</td><td>4.0%</td><td>9.5%</td><td>4.7%</td><td>6.2%</td><td>17.4%</td></tr><tr><td>Hungarian HU</td><td>5.1%</td><td>5.0%</td><td>7.6%</td><td>4.9%</td><td>8.6%</td><td>7.0%</td><td>13.8%</td></tr><tr><td>Icelandic IS</td><td>4.9%</td><td>4.3%</td><td>7.6%</td><td>6.1%</td><td>6.4%</td><td>15.6%</td><td>32.9%</td></tr><tr><td>Indonesian ID</td><td>2.5%</td><td>2.8%</td><td>2.5%</td><td>2.9%</td><td>3.5%</td><td>4.5%</td><td>6.3%</td></tr><tr><td>Italian IT</td><td>1.1%</td><td>1.4%</td><td>1.1%</td><td>1.3%</td><td>1.6%</td><td>1.9%</td><td>2.2%</td></tr><tr><td>Japanese JA</td><td>1.8%</td><td>2.5%</td><td>3.1%</td><td>2.3%</td><td>3.7%</td><td>3.9%</td><td>5.3%</td></tr><tr><td>Kannada KN</td><td>4.2%</td><td>6.5%</td><td>5.2%</td><td>7.2%</td><td>6.3%</td><td>9.5%</td><td>26.1%</td></tr><tr><td>Kazakh KK</td><td>5.7%</td><td>4.6%</td><td>5.6%</td><td>5.6%</td><td>7.3%</td><td>22.2%</td><td>33.1%</td></tr><tr><td>Korean KO</td><td>3.4%</td><td>3.3%</td><td>3.8%</td><td>3.3%</td><td>4.1%</td><td>4.0%</td><td>4.6%</td></tr><tr><td>Latvian LV</td><td>5.6%</td><td>3.5%</td><td>5.1%</td><td>3.9%</td><td>5.6%</td><td>7.4%</td><td>19.2%</td></tr><tr><td>Lithuanian LT</td><td>6.4%</td><td>5.6%</td><td>7.5%</td><td>6.5%</td><td>10.5%</td><td>11.4%</td><td>25.3%</td></tr><tr><td>Macedonian MK</td><td>5.3%</td><td>3.7%</td><td>3.6%</td><td>4.0%</td><td>5.3%</td><td>6.5%</td><td>15.4%</td></tr><tr><td>Malay MS</td><td>4.0%</td><td>3.1%</td><td>3.6%</td><td>3.8%</td><td>4.3%</td><td>6.3%</td><td>7.9%</td></tr><tr><td>Malayalam ML</td><td>5.0%</td><td>5.6%</td><td>5.5%</td><td>8.6%</td><td>6.7%</td><td>8.4%</td><td>103.6%</td></tr><tr><td>Marathi MR</td><td>4.9%</td><td>5.6%</td><td>5.1%</td><td>7.7%</td><td>6.7%</td><td>9.3%</td><td>34.4%</td></tr><tr><td>Nepali NE</td><td>8.5%</td><td>9.9%</td><td>8.6%</td><td>11.2%</td><td>11.2%</td><td>16.8%</td><td>40.9%</td></tr><tr><td>Norwegian Bokmål NB</td><td>4.5%</td><td>4.7%</td><td>5.9%</td><td>5.4%</td><td>7.8%</td><td>5.5%</td><td>8.9%</td></tr><tr><td>Odia OR</td><td>6.0%</td><td>6.4%</td><td>8.4%</td><td>8.4%</td><td>7.9%</td><td>20.3%</td><td>106.1%</td></tr><tr><td>Persian FA</td><td>10.3%</td><td>16.0%</td><td>8.8%</td><td>10.5%</td><td>10.3%</td><td>10.0%</td><td>30.3%</td></tr><tr><td>Polish PL</td><td>2.0%</td><td>2.8%</td><td>3.3%</td><td>3.8%</td><td>4.7%</td><td>3.3%</td><td>4.9%</td></tr><tr><td>Portuguese PT</td><td>2.5%</td><td>2.8%</td><td>2.7%</td><td>3.1%</td><td>3.2%</td><td>3.4%</td><td>4.0%</td></tr><tr><td>Punjabi PA</td><td>6.4%</td><td>6.1%</td><td>7.2%</td><td>10.6%</td><td>8.1%</td><td>38.7%</td><td>53.2%</td></tr><tr><td>Romanian RO</td><td>3.1%</td><td>3.0%</td><td>3.0%</td><td>2.7%</td><td>4.6%</td><td>4.2%</td><td>9.5%</td></tr><tr><td>Russian RU</td><td>3.1%</td><td>3.5%</td><td>3.4%</td><td>4.2%</td><td>3.6%</td><td>4.3%</td><td>5.0%</td></tr><tr><td>Slovak SK</td><td>3.0%</td><td>2.8%</td><td>3.8%</td><td>3.1%</td><td>3.9%</td><td>4.7%</td><td>9.5%</td></tr><tr><td>Slovenian SL</td><td>5.0%</td><td>6.0%</td><td>7.8%</td><td>6.9%</td><td>9.3%</td><td>9.8%</td><td>19.6%</td></tr><tr><td>Spanish ES</td><td>2.1%</td><td>2.3%</td><td>2.2%</td><td>2.6%</td><td>2.7%</td><td>2.3%</td><td>2.8%</td></tr><tr><td>Swahili SW</td><td>11.3%</td><td>10.5%</td><td>9.2%</td><td>11.2%</td><td>11.6%</td><td>19.8%</td><td>35.4%</td></tr><tr><td>Swedish SV</td><td>4.0%</td><td>4.2%</td><td>5.4%</td><td>4.8%</td><td>6.3%</td><td>5.9%</td><td>8.0%</td></tr><tr><td>Tamil TA</td><td>5.2%</td><td>8.7%</td><td>6.7%</td><td>10.9%</td><td>8.8%</td><td>12.0%</td><td>19.1%</td></tr><tr><td>Telugu TE</td><td>6.7%</td><td>7.1%</td><td>7.4%</td><td>11.8%</td><td>8.2%</td><td>11.3%</td><td>99.2%</td></tr><tr><td>Thai TH</td><td>3.4%</td><td>4.7%</td><td>3.8%</td><td>6.1%</td><td>5.1%</td><td>5.4%</td><td>8.7%</td></tr><tr><td>Turkish TR</td><td>3.9%</td><td>4.1%</td><td>4.3%</td><td>4.0%</td><td>4.5%</td><td>4.6%</td><td>6.4%</td></tr><tr><td>Ukrainian UK</td><td>3.2%</td><td>3.2%</td><td>3.6%</td><td>3.1%</td><td>6.1%</td><td>4.5%</td><td>6.5%</td></tr><tr><td>Urdu UR</td><td>13.3%</td><td>12.1%</td><td>12.1%</td><td>16.3%</td><td>12.7%</td><td>131.2%</td><td>22.3%</td></tr><tr><td>Vietnamese VI</td><td>3.5%</td><td>2.9%</td><td>3.2%</td><td>3.6%</td><td>3.9%</td><td>4.4%</td><td>8.9%</td></tr></table>

\* Gemini 3.5 Transcribe: Urdu uses Gemini 3.1 Pro. \* Gemini 3.6 Flash: Bulgarian and Swahili use Gemini 3.1 Pro. Source: MAI-Transcribe FLEURS release comparison, forced language

## Sample JSON response

```json
{
    "durationMilliseconds": 4000,
    "combinedPhrases": [
        {
            "text": "Gotcha.\nThat makes sense.\nDifferent classification.\nYeah, they they kind of..."
        }
    ],
    "phrases": [
        {
            "speaker": 0,
            "offsetMilliseconds": 80,
            "durationMilliseconds": 339,
            "text": "Gotcha.",
            "locale": "en",
            "confidence": 0
        },
        {
            "speaker": 1,
            "offsetMilliseconds": 800,
            "durationMilliseconds": 460,
            "text": "That makes sense.",
            "locale": "en",
            "confidence": 0
        },
        {
            "speaker": 0,
            "offsetMilliseconds": 1360,
            "durationMilliseconds": 860,
            "text": "Different classification.",
            "locale": "en",
            "confidence": 0
        },
        {
            "speaker": 1,
            "offsetMilliseconds": 2320,
            "durationMilliseconds": 1200,
            "text": "Yeah, they they kind of...",
            "locale": "en",
            "confidence": 0
        }
    ]
}
```

## Supported Azure regions

MAI-Transcribe-2 can be accessed globally. The model is currently served from following regions

- East US

- West US

- West US2

- North Europe

- Central India

- Southeast Asia

to which the requests are routed.

## Distribution

You can access MAI-Transcribe-2 via Azure Speech Fast API or via OpenRouter (coming soon).

## Artificial Analysis Evaluations

![](images/359609850632674725945fa5080f32e8106f6822baeef5b7f547f4f14094f56b.webp)

![](images/f23265dd3283ff445f326010cc37c81b3669f3168711675ff6ff85f8a87c8141.webp)

## More information

Learn more in the full Azure Speech Service documentation.
