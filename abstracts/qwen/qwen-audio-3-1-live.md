# Qwen-Audio-3.1-Live real-time full-duplex voice model

[Official source](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-3-1-live)

## Alibaba Cloud Model Studio:qwen-audio-3.1-live

Qwen-Audio-3.1-Live supports real-time duplex voice conversations. While the application or a backend model is processing tasks, the voice model can still talk with the user and announce task progress and results. In Client mode, the application processes tasks; in Responses mode, Bailian calls the specified backend model. Both modes can connect to business tools through function calling.

The inference service provider for the qwen-audio-3.1-live model is Alibaba Cloud Bailian.

The model is designed for frontend real-time voice interaction, focusing on low-latency, natural, and smooth real-time conversation capabilities; complex reasoning and other tasks can be completed in collaboration with a backend model.

The system instructions and function configuration text of the frontend model can total up to 65,536 tokens.
