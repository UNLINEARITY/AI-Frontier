# qwen-audio-3.1-realtime-flash - Alibaba Cloud Model Studio

[Official source](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-3-1-realtime-flash)

A real-time duplex voice conversation model that supports text and audio input and output, tool calling, web search, and voice cloning.

CapabilityDescriptionInput ModalityText, AudioOutput ModalityText, AudioVoice CloningSupportedAccess protocolWebSocket, WebRTC, AOQDefault Voiceslonganqian_v3.1thinking modeDoes not support enable_thinkingInteraction Modeserver_vad, smart_turn, smart_turn_v2 (recommended), push-to-talkFunction CallingSupportedweb searchSupportedSpeech interruptionSupportedSpeaker enhancementSupported (smart_turn, smart_turn_v2 modes)Web search is enabled via enable_search and can be used together with Function Calling.

ParameterLimit (Tokens)Context Length262,144Maximum Input245,760Maximum Output16,384

Audio history context limitLimitMaximum turns50Cumulative audio duration300 s
