# Qwen3.8-Omni-Flash

[Official source](https://help.aliyun.com/zh/model-studio/qwen3-8-omni-flash)

面向音视频理解和内容分析，支持文本、图片、音频、视频输入及文本输出。

qwen3.8-omni-flash 模型的推理服务供应商为阿里云百炼。

支持地域：华北2（北京）、新加坡、中国香港、日本（东京）、德国（法兰克福）、美国（弗吉尼亚）。需使用对应地域的 API Key。

输入模态文本、图片、音频、视频输出模态文本Function Calling支持自定义工具调用

联网搜索支持联网搜索；Responses 内置工具为 web_searchcache缓存支持自动生效的隐式缓存及Responses Session缓存

深度思考默认开启，支持调节思考强度，详见深度思考

音频输入语种113 种语言和方言，与 Qwen3.5-Omni 一致，完整列表见模型选型

多通道音频支持空间音频输入；Chat Completions 通过 use_multichannel 开启

上下文长度1M Token最大输入长度（非思考模式）991808 Token最大输入长度（思考模式）983616 Token最大输出长度131072 Token

通过 Chat Completions 或 Responses 调用，示例见非实时调用指南。
