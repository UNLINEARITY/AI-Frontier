# Qwen3.8-Omni-Flash-Realtime

[Official source](https://help.aliyun.com/zh/model-studio/qwen3-8-omni-flash-realtime)

面向实时音视频交互，支持文本与音频输出、多通道音频和工具调用。

qwen3.8-omni-flash-realtime 模型的推理服务供应商为阿里云百炼。

支持地域：华北2（北京）、新加坡。需使用对应地域的 API Key。

输入模态文本、流式音频、视频（连续图像帧）输出模态文本、音频Function Calling支持自定义工具调用MCP 工具支持远程 MCP 工具，详见MCP 交互流程

多通道音频WebSocket 接入支持 1、2、4 声道；多通道使用 16 kHz PCM

视频聚合通过 session.video.input.representation_compact 配置，默认为 none，可设为 normal

支持 WebSocket、WebRTC 和 AOQ 接入，调用示例和 SDK 配置见实时调用指南。

通过 WebSocket 接入时，必须使用绑定业务空间的 WebSocket 地址，配置方法见建立连接。

全部输入 Token 总数上限196608音频历史最多 100 轮，累计 600 秒视频历史最多 50 轮，累计 240 秒最大输出 Token 数65536

超过历史轮次或媒体累计时长上限时，自动丢弃更早的历史信息。媒体累计时长不是整个会话的持续时间。

输出语音时，qwen3.8-omni-flash-realtime 的音频及对应文本分别按音频输出和文本输出单价计费

北京、新加坡的限流均为 60 RPM、2,000,000 TPM。模型调用的限流说明请参见限流。
