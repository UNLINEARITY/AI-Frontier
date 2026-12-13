# 万相3.0 视频生成 API 参考

[Official source](https://help.aliyun.com/zh/model-studio/wan3-video-generation-api-reference)

## 请求体（Request Body）

wan3.0-video-prime：高速版，能力对齐标准版，端到端速度显著提升。

万相3.0是全能参考视频生成模型（All-in-One），统一支持 文生视频 、 图生视频 （首帧/首尾帧）和 参考生视频 等多种用法。最长可生成30秒视频，输出帧率为30fps。

在全能参考模式下，prompt中可以用"图1""视频1""音频1"等指代 media 数组中对应顺序的媒体素材。

媒体素材数组，支持图像、视频、音频、文件和网页作为输入。和 prompt 必填其一。

reference_image：参考图像。最多10张。

reference_video：参考视频。最多5段，总时长不大于15秒。

reference_audio：参考音频。最多5段，总时长不大于15秒。

生成视频的分辨率档位。默认值为 1080P。

生成视频的时长，单位为秒。默认值为5。

有视频输入时：输入视频总时长 + 输出视频时长不超过30秒。

传 -1 时：智能时长模式，模型根据输入的 prompt、内容和富媒体自动推荐合适时长生成。

是否开启prompt智能改写。开启后使用大模型对输入prompt进行智能改写。对于较短的prompt生成效果提升明显，但会增加耗时。

通过 input.media 传入参考图片、视频、音频、文件或网页链接，模型自动理解意图生成视频。

仅通过 prompt 生成视频，不传入任何媒体文件。

通过 reference_video 类型传入待编辑视频，结合 prompt 指令编辑视频内容。

通过 reference_video 类型传入原始视频，结合含延长意图关键词的 prompt 延长视频内容。需将 ratio 设为 adaptive。

万相3.0 的首帧/首尾帧模式仅支持传入 first_frame 和 last_frame，不可同时传入音频等其他类型（详见素材组合）。
