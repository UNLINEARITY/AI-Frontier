# Mistral Small 4

[Official source](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603)

Mistral Small 4 is a powerful hybrid model capable of acting as both a general instruction model and a reasoning model. It unifies the capabilities of three different model families—Instruct, Reasoning (previously called Magistral), and Devstral—into a single, unified model.

With its multimodal capabilities, efficient architecture, and flexible mode switching, it is a powerful general-purpose model for any task. In a latency-optimized setup, Mistral Small 4 achieves a 40% reduction in end-to-end completion time, and in a throughput-optimized setup, it handles 3x more requests per second compared to Mistral Small 3.

Speculative decoding thanks to our trained eagle head mistralai/Mistral-Small-4-119B-2603-eagle.

4 bit float precision quantization thanks to our NVFP4 checkpoint mistralai/Mistral-Small-4-119B-2603-NVFP4.

MoE: 128 experts, 4 active.

119B parameters, with 6.5B activated per token.

256k context length.

Multimodal input: Accepts both text and image input, with text output.

Reasoning Mode: Toggle between fast instant reply mode and reasoning mode, boosting performance with test-time compute when requested.

Vision: Analyzes images and provides insights based on visual content, in addition to text.

Multilingual: Supports dozens of languages, including English, French, Spanish, German, Italian, Portuguese, Dutch, Chinese, Japanese, Korean, and Arabic.

Agentic: Best-in-class agentic capabilities with native function calling and JSON output.

reasoning_effort="none": Fast, lightweight responses for everyday tasks, equivalent to the same chat style of mistralai/Mistral-Small-3.2-24B-Instruct-2506.

reasoning_effort="high": Deep, step-by-step reasoning for complex problems, with equivalent verbosity to previous Magistral models such as mistralai/Magistral-Small-2509.

Mistral Small 4 with reasoning achieves competitive scores, matching or surpassing GPT-OSS 120B across all three benchmarks while generating significantly shorter outputs. On AA LCR, Mistral Small 4 scores 0.72 with just 1.6K characters, whereas Qwen models require 3.5-4x more output (5.8-6.1K) for comparable performance. On LiveCodeBench, Mistral Small 4 outperforms GPT-OSS 120B while producing 20% less output. This efficiency reduces latency, inference costs, and improves user experience.

![Internal benchmark](../../figures/mistral/mistral-small-4-model-card/figure-01.png)

![Internal benchmark - Reasoning](../../figures/mistral/mistral-small-4-model-card/figure-02.png)
