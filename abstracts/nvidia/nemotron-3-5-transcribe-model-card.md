# NVIDIA-Nemotron-3.5-Transcribe-30B-A4B model card

[Official source](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8)

Nemotron 3.5 Transcribe is an open-weight, offline speech and audio model for transcription in 40 languages, with support for recordings up to one hour and a 65,536-token context. Its hybrid mixture-of-experts architecture activates approximately 4.3B parameters, including the audio encoder, and it is released in BF16, FP8, and NVFP4 precision.

FP8 quantized variant. This checkpoint is the FP8 quantized version of NVIDIA-Nemotron-3.5-Transcribe-30B-A4B. All benchmark results reported in this model card were computed for the BF16 model. Averaged over the transcription benchmarks, its error rate is 1.0% higher in relative terms than that of the BF16 model.

NVIDIA developed this Speech-Augmented Language Model (SALM) for multilingual transcription, speech translation, contextual transcription, speaker-attributed transcription, rich transcription, timestamp prediction, language identification, and audio question answering. The training mixture also includes a small amount of text instruction following and PII tagging/redaction tasks.

With the optimized vLLM implementation in the Nemotron Transcribe NIM, one RTX PRO 6000 Blackwell Server Edition GPU transcribes up to 2,238 seconds of audio per second (NVFP4 with DFlash2 speculative decoding) and returns the transcript of a 30-second recording in 0.13 seconds. These serving optimizations are not yet part of the open-source release; we aim to upstream them to NeMo Speech and vLLM at a later date. The vLLM integration shipped in NeMo Speech on the release day is intended for model development and is expected to be roughly two times slower.

Intended users are developers and researchers building speech interfaces, transcription and translation tools, meeting and media processing, customer-service analytics, and audio-understanding applications. Text context can supply task instructions and vocabulary hints. Speaker labels are intended to distinguish speakers within a recording; they do not establish real-world identity.

Design: Audio perception module consisting of transformer ASR encoder and Nemotron-3-Diarization speaker encoder, a connectionist temporal classification (CTC) timestamp alignment head, and NVIDIA Nemotron-3.5 Lightning 30B-A3B language backbone. The perception configuration uses a 1,280-dimensional identity connector followed by a learned projection to 2,688 dimensions. Audio features are combined with the text prompt for text generation. The model enables joint multi-token prediction (MTP), with two trained next-token prediction depths using a repeated layer and retaining the existing head. Reusing the repeated layer during inference supports up to eight speculative tokens. A dedicated DFlash2 draft model, a block-diffusion drafter based on DFlash, is also provided as an option for speculative decoding.

Properties: Approximately 372 million unique audio examples (1.72 million hours) and 5.6 billion unique text tokens. Audio is paired with text instructions and targets: transcripts, translations, speaker-attributed transcripts, captions, answers, and labels; a small share of the data is text-only. The content comprises public and third-party speech corpora (read speech, conversations, meetings, broadcasts, and earnings calls), web-derived speech, sound, and music, pseudo-labeled transcripts and translations, constructed multi-speaker mixtures, and synthetic data such as synthetic PII text and speech. The data covers the 40 supported languages, with the largest share in English, as well as code-switched speech.

Audio figures estimate cumulative training exposure, excluding text-only data and pretraining of the base language model and audio encoder. “Unique” counts each indexed record within a source once; the same recording can appear in multiple records or sources, so these are not deduplicated recording hours.

Training prompts are developer-authored or generated task instructions associated with prepared training examples. User interactions with a deployed product or model were not used to train the model.

Pseudo-labeled ASR and translation examples retain source audio and use model-generated labels; they should not be described as synthetic audio. Constructed multi-speaker mixtures likewise combine source recordings rather than generating new speaker identities.

Data count: more than 330,000 test examples from public benchmarks, including approximately 243,000 for English, multilingual, multi-speaker, and contextual transcription; 29,000 for language identification; and 57,000 for audio understanding, voice instruction following, and text-only reasoning. Speech translation, long-form, code-switched, and entity benchmarks are evaluated in addition.

Evaluation settings. Transcription, translation, and language identification use reasoning disabled and temperature 0. Audio/voice understanding and text reasoning use reasoning enabled, temperature 0.6, top-p 0.95, top-k disabled, and seed 0. The reasoning preset allows 20,480 completion tokens, including a 16,384-token reasoning budget and 1,024 additional tokens to finish reasoning. The context limit is 65,536 tokens. Task instructions are listed under Evaluation Prompts.

Reasoning is enabled for all results in this section, using the evaluation settings above. These tests ask the model to answer questions about audio or follow an instruction spoken aloud. All of them are in English; these capabilities may not work reliably in other languages.

NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. Developers should work with their internal model team to ensure this model meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

The datasets used to train Nemotron-3.5-Transcribe included personal data. NVIDIA collected and used this data in compliance with applicable data protection and privacy laws. NVIDIA uses a combination of filters, data minimization techniques, and other guardrails to help prevent personal data from being recited by our models. In addition, we employ automated tools and data processing techniques during pre-training or training to identify and filter certain categories of personal data. The datasets used to train this model were reviewed; the dataset is initially reviewed upon addition, and subsequent reviews are conducted as needed or upon request for changes. Please review NVIDIA’s Privacy Policy (https://www.nvidia.com/en-us/about-nvidia/privacy-policy/) for more information.

![Architecture of Nemotron 3.5 Transcribe: a Parallel Expert Encoder with ASR and diarization branches feeds the hybrid Mamba-Transformer MoE language model, with MTP and CTC timestamp heads](../../figures/nvidia/nemotron-3-5-transcribe-model-card/figure-01.png)

![Throughput versus median request latency of the Nemotron Transcribe NIM on one RTX PRO 6000 Blackwell Server Edition GPU for BF16, FP8, and NVFP4 with and without speculative decoding](../../figures/nvidia/nemotron-3-5-transcribe-model-card/figure-02.png)

![Nemotron 3.5 Transcribe overview: one speech LLM transcribes a recording in the style selected by the instruction](../../figures/nvidia/nemotron-3-5-transcribe-model-card/figure-03.png)
