# Qwen3.8-Omni-Flash-Realtime

[Official source](https://www.alibabacloud.com/help/en/model-studio/qwen3-8-omni-flash-realtime)

## qwen3.8-omni-flash-realtime

Designed for real-time audio and video interaction, supporting text and audio output, multi-channel audio, and tool calls.

The inference service provider of the qwen3.8-omni-flash-realtime model is Alibaba Cloud Model Studio.

Supported regions: China (Beijing) and Singapore. You must use the API Key of the corresponding region.

WebSocket, WebRTC, and AOQ access are supported. For call examples and SDK configuration, see the realtime calling guide.

When connecting through WebSocket, you must use the WebSocket address bound to your workspace. For configuration instructions, see Establish a connection.

When the history turn limit or the cumulative media duration limit is exceeded, earlier history information is automatically discarded. The cumulative media duration is not the duration of the entire session.
