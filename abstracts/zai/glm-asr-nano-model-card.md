# GLM-ASR-Nano

[Official source](https://github.com/zai-org/GLM-ASR)

GLM-ASR-Nano-2512 is a robust, open-source speech recognition model with 1.5B parameters. Designed for real-world complexity, it outperforms OpenAI Whisper V3 on multiple benchmarks while maintaining a compact size.

Beyond standard Mandarin and English, the model is highly optimized for Cantonese (粤语) and other dialects, effectively bridging the gap in dialectal speech recognition.

Specifically trained for "Whisper/Quiet Speech" scenarios. It captures and accurately transcribes extremely low-volume audio that traditional models often miss.

Achieves the lowest average error rate (4.10) among comparable open-source models, showing significant advantages in Chinese benchmarks (Wenet Meeting, Aishell-1, etc..).

We evaluated GLM-ASR-Nano against leading open-source and closed-source models. The results demonstrate that GLM-ASR-Nano (1.5B) achieves superior performance, particularly in challenging acoustic environments.

Wenet Meeting reflects real-world meeting scenarios with noise and overlapping speech.

Aishell-1 is a standard Mandarin benchmark.

GLM-ASR-Nano supports 17 languages with high usability (WER ≤ 20%), specifically optimized for the following regions:

Please note that the model weight format has changed after adapting to transformers and SGLang. If your model was downloaded before December 27, 2025, please pull the latest version of the model.

We provide two test audio clips, in Chinese and English versions respectively.

transformers 5.0.0, requires installation from source, refer to requirements.txt

Currently, no release version is available. Please use the latest development docker image.

transformers 4.51.3 (for models that have not been updated)

For the two example audio clips above, the model is able to produce accurate transcription results. They are:

be careful not to allow fabric to become too hot which can cause shrinkage or in extreme cases scorch

We evaluated GLM-ASR-Nano against leading open-source and closed-source models. The results demonstrate that GLM-ASR-Nano (1.5B) achieves superior performance, particularly in challenging acoustic environments.

![Benchmark results](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/25a51d39d6831538e093ca1f493367a28bc01aeb/objects/sha256/02/028c3c7aa8f47a1e73f468ba81f25a4a7cc1f9efdaca69593336ebdab893cfd0.png)

GLM-ASR-Nano supports 17 languages with high usability (WER ≤ 20%), specifically optimized for the following regions:

![Supported Languages List](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/950756bd9c197187301451eaf652cc31b0cfbbd0/objects/sha256/3e/3e4b29567b91afdeaad9e7491322e2462b37b4f9f9b94105849e44b0cdc5135a.png)
