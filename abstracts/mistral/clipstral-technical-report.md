# Clipstral: Image, Video, and Multilingual Text Embedder

[Official source](https://arxiv.org/abs/2611.40240)

![Figure 1](../../figures/mistral/clipstral-technical-report/figure-01.png)

Figure 1: Clipstral overview. The text and vision towers map text in many languages, images at any resolution and aspect ratio, and videos into one shared embedding space, where matching text and visuals lie close together. On the right, use cases of Clipstral: text-to-image/video retrieval, zero-shot classification

p. 2

![Figure 2](../../figures/mistral/clipstral-technical-report/figure-02.png)

Figure 2: Performance vs. model size. We include open-weight models from Mistral, Meta, Google, NVIDIA and Alibaba. The dashed line traces the Pareto frontier of performance vs. size. No model smaller than Clipstral scores higher on image and video retrieval and zero-shot classification. Among larger models,

p. 3

![Figure 4](../../figures/mistral/clipstral-technical-report/figure-03.png)

Figure 4: Vision paths of Clipstral. Left: an image is encoded by the ViT and its patch tokens are max-pooled. Right: T video frames are encoded separately by the ViT, and their tokens are then processed jointly by the spatio-temporal encoder and finally max-pooled. A linear head maps the pooled token to the

p. 6

![Figure 7](../../figures/mistral/clipstral-technical-report/figure-04.png)

Figure 7: Performance vs. resolution. We show Clipstral and, for each of Meta, Google, NVIDIA and Alibaba, the models up to 4B parameters that are the best of their company in at least one task (VideoPrism-LvT-L is video-only). At each resolution (224, 336, 672 and 1036 px), we average benchmark

p. 16
