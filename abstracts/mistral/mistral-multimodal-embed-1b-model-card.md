# Mistral-Multimodal-Embed-1B Model Card (Clipstral / Mistral Multimodal Embed)

[Official source](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)

Mistral Multimodal Embed (codename Clipstral) is a 1.24B-parameter open-weight dual encoder that embeds images, videos and multilingual text into one shared 1,024-dimensional space. Matching text and visuals lie close together, so the same embeddings serve text-to-image and text-to-video search (and the reverse), visual search with an image or video as the query, zero-shot image and video classification, and dataset curation such as deduplication and filtering of mismatched pairs.

Native resolution and aspect ratio. The vision transformer processes each image at its native size and aspect ratio, and accuracy stays stable from 224 to 1036 px.

Video. A lightweight spatio-temporal encoder attends jointly to the patch tokens of all frames (16 frames per clip in training and evaluation).

Long, multilingual text. The text tower has a 131k-entry multilingual tokenizer and no fixed context limit.

Compact and fast. 1.24B parameters in total. Videos add only a 4-layer encoder on top of the per-frame vision transformer, so large image and video collections can be indexed on a single NVIDIA H100.

This repository is a self-contained package: the weights, tokenizer, image processor and all custom inference code are included. The GitHub repository adds a Gradio demo, an example notebook and the example media used below.

We compared Clipstral with 13 open-weight encoders up to 4B parameters, plus Qwen3-VL-Embedding-8B as a larger reference, under one zero-shot protocol: 37 benchmarks (6 image retrieval, 18 image classification, 5 video retrieval, 8 video classification), each model evaluated at 224, 336, 672 and 1036 px with three input transforms, keeping its best score per dataset (best over resolutions and transforms). Retrieval is recall at rank 1 (R@1), averaged over both directions; classification is top-1 accuracy.

Among models up to 4B parameters, Clipstral is the best image and video retriever and ranks second on image and video classification, behind models 1.7–2x its size.

Long captions. On a long-caption retrieval suite (DOCCI, ActivityNet Captions, PVD and DiDeMo), Clipstral has the highest mean R@1 among models up to 4B parameters (71.2, vs 69.8 for Qwen3-VL-Embedding-2B and 69.7 for EmbeddingGemma 2).

Multilingual retrieval. On XM3600 (36 languages), Clipstral reaches 59.7 R@1 over all languages, the best among models up to 4B parameters, and 59.7 on the 35 non-English languages vs 57.8 in English.

Resolution robustness. Clipstral's performance remains consistent across resolutions, from 224 to 1036 pixels. For instance, on video retrieval, its mean R@1 varies by less than one point (62.9 to 63.8). Other models lose accuracy significantly at high or low resolutions: PE-Core-L drops by 17 points at 1036 px (from 55.2 to 38.2) and VideoPrism-LvT-L by 11 (from 58.3 to 47.3), while TIPSv2-g drops by 16 points at 224 px (from 47.4 to 31.8) and EmbeddingGemma 2 by 8 (from 61.0 to 52.7).

Vision tower: 24-layer ViT, hidden size 1,024, patch size 14, 2D RoPE, and 2x2 patch merging. Images are pooled with a global max (amax).

Video path: each frame goes through the vision tower. A 4-layer temporal encoder with 3D RoPE then attends across all frames' tokens jointly, and a global max pool produces one embedding per clip.

Text tower: 14 layers, hidden size 1,792, causal attention with RoPE. The text embedding is taken at the end-of-sequence token.

Default transform: keep_ratio at 448 px. The longer side is resized to 448 and the aspect ratio is preserved. Each side is rounded to a multiple of 28 (patch size 14 x patch merge 2). Resizing uses OpenCV INTER_AREA.

Short videos. Video training uses clips of up to about one minute, represented by 16 frames. Longer videos likely need more frames or segment-level aggregation.

One input at a time. Each input is embedded on its own (an image, a video, or a text); mixed inputs such as image plus text are not encoded jointly. Late fusion is possible: embed each input separately and combine the embeddings, for example by averaging them.

Content. The model targets natural images and videos. Documents, OCR-heavy content and code are out of scope for this release.

![Clipstral maps multilingual text, images and videos into one shared embedding space, used for retrieval, zero-shot classification and deduplication](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/df1c4f641296430d17d89e53f3df44064f4545e6/objects/sha256/b9/b96495e7d275950d3004371cfb0c49ba149daca8a72aa154017a1867797ce2be.png)
