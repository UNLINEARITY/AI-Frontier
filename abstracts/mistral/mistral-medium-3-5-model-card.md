# Mistral Medium 3.5

[Official source](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B)

## Key Features

Mistral Medium 3.5 is our first flagship merged model. It is a dense 128B model with a 256k context window, handling instruction-following, reasoning, and coding in a single set of weights. Mistral Medium 3.5 replaces its predecessor Mistral Medium 3.1 and Magistral in Le Chat. It also replaces Devstral 2 in our coding agent Vibe. Concretely, expect better performance for instruct, reasoning and coding tasks in a new unified model in comparison with our previous released models.

Reasoning effort is configurable per request, so the same model can answer a quick chat reply or work through a complex agentic run. We trained the vision encoder from scratch to handle variable image sizes and aspect ratios.

Multimodal input: Accepts both text and image input, with text output.

Instruct and Reasoning functionalities with function calls (reasoning effort configurable per request).

Reasoning Mode: Toggle between fast instant reply mode and reasoning mode, boosting performance with test-time compute when requested.

Vision: Analyzes images and provides insights based on visual content, in addition to text.

Multilingual: Supports dozens of languages, including English, French, Spanish, German, Italian, Portuguese, Dutch, Chinese, Japanese, Korean, and Arabic.

System Prompt: Strong adherence and support for system prompts.

Agentic: Best-in-class agentic capabilities with native function calling and JSON output.

Large Context Window: Supports a 256k context window.

We release this model under a Modified MIT License: Open-source license for both commercial and non-commercial use with exceptions for companies with large revenue.

The Transformers config originally had an incorrect entry that caused long-context performance degradation. This has been fixed in this commit. GGUFs generated using the Transformers config prior to this commit are also affected. Please use the correct config for best performance.

Mistral Medium 3.5 supersedes all our previous coding models, namely Devstral, across all benchmarks. It scores 91.4% on τ³-Telecom and 77.6% on SWE-Bench Verified. Due to its stronger agentic capabilities, Mistral Medium 3.5 replaces Devstral 2 in our coding agent, Vibe CLI.

We compared Mistral Medium 3.5 with competing models on instruction following, reasoning (math), and coding benchmarks. Thanks to its unified capabilities, it achieves strong results across all these tasks and Mistral Medium 3.5 is now powering Le Chat.

![Mistral agentic benchmark](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d51cc92eb2101e09f9b88aa601dab3e0ef912c07/objects/sha256/74/747d444807c82cfb2afe13b1faedf5d0421e351066febcba4a9a9e6356d663bc.png)

![Mistral agentic benchmark SWE-bench](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/df1c4f641296430d17d89e53f3df44064f4545e6/objects/sha256/bc/bcab7507cc80e9fb02d69cb7735ad037392e8d3138b270baef7cdf9324b9f473.png)

![Mistral agentic vs competiting models benchmark](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/25a51d39d6831538e093ca1f493367a28bc01aeb/objects/sha256/02/02e490d392dd987612db1cc6e6851f89acff06b3a1d9f8ce8465f687ae988a4a.png)

![instruct reasoning and agentic benchmark](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/950756bd9c197187301451eaf652cc31b0cfbbd0/objects/sha256/20/204ead2c7c0b088379b3402c53bfdae1bcd6b09cb14b0cc71d10176582183fa2.png)
