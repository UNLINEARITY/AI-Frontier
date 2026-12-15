# Wan3.0 Video Generation API Reference

[Official source](https://www.alibabacloud.com/help/en/model-studio/wan3-video-generation-api-reference)

## Wan3.0 - Video Generation API Reference

Wan3.0 is an All-in-One reference-based video generation model that supports Text-to-Video , Image-to-Video (first frame/first-last frame), and Reference-based Video Generation . It can generate videos up to 30 seconds long at 30fps. Currently in preview .

wan3.0-video-prime: Its capabilities are aligned with the standard version. When resources are constrained, some tasks may run at the standard inference rate. The system automatically identifies these tasks and charges them at the standard-rate model price.

Supports both Chinese and English. Each Chinese character or letter counts as one character, with a maximum of 20,000 characters. Content exceeding this limit will be automatically truncated.

In reference mode, you can use "Image 1", "Video 1", etc. in the prompt to refer to media assets in the corresponding order within the media array.

In reference-based video generation mode, the array order defines the reference order of assets in the prompt. Images and videos are counted separately, meaning Image 1 and Video 1 can coexist.

first_frame: First frame image. Maximum 1 image, strictly used as the first frame of the video.

last_frame: Last frame image. Maximum 1 image, strictly used as the last frame of the video.

reference_image: Reference image. Maximum 10 images.

reference_video: Reference video. Maximum 5 clips, with a total duration of no more than 15 seconds.

reference_audio: Reference audio. Maximum 5 clips, with a total duration of no more than 15 seconds.
