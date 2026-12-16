# qwen-audio-3.1-realtime-flash - Alibaba Cloud Model Studio

[Official source](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-3-1-realtime-flash)

A real-time duplex voice conversation model that supports text and audio input and output, tool calling, web search, and voice cloning.

Capability Description Input Modality Text, Audio Output Modality Text, Audio Voice Cloning Supported Access protocol WebSocket, WebRTC, AOQ Default Voices longanqian_v3.1 thinking mode Does not support enable_thinking Interaction Mode server_vad, smart_turn, smart_turn_v2 (recommended), push-to-talk Function Calling Supported web search Supported Speech interruption Supported Speaker enhancement Supported (smart_turn, smart_turn_v2 modes) Web search is enabled via enable_search and can be used together with Function Calling.

Parameter Limit (Tokens) Context Length 262,144 Maximum Input 245,760 Maximum Output 16,384

Audio history context limit Limit Maximum turns 50 Cumulative audio duration 300 s
