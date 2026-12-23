# Clipstral: Image, Video, and Multilingual Text Embedder

[Official source](https://arxiv.org/abs/2611.40240)

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/62/627f884e9bd6fad3615c118ce4138e940c5cfb82335753483b99ce8b73173db2.png)

Figure 1: Clipstral overview. The text and vision towers map text in many languages, images at any resolution and aspect ratio, and videos into one shared embedding space, where matching text and visuals lie close together. On the right, use cases of Clipstral: text-to-image/video retrieval, zero-shot classification

p. 2

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/0d/0dee8e2f9a0196d08beec068413aebaf7f0fc9ac1289d8baf374d2b0ba69ff2a.png)

Figure 2: Performance vs. model size. We include open-weight models from Mistral, Meta, Google, NVIDIA and Alibaba. The dashed line traces the Pareto frontier of performance vs. size. No model smaller than Clipstral scores higher on image and video retrieval and zero-shot classification. Among larger models,

p. 3

![Figure 4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/21/21b90748cddd83fb76d51129dac65c8e925862abee6953dba493daae228c6410.png)

Figure 4: Vision paths of Clipstral. Left: an image is encoded by the ViT and its patch tokens are max-pooled. Right: T video frames are encoded separately by the ViT, and their tokens are then processed jointly by the spatio-temporal encoder and finally max-pooled. A linear head maps the pooled token to the

p. 6

![Figure 7](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/30/30861741b6fbe56c6f2c175ddb20a404bf93dd4d2c6dc8a5173f8974bcee0172.png)

Figure 7: Performance vs. resolution. We show Clipstral and, for each of Meta, Google, NVIDIA and Alibaba, the models up to 4B parameters that are the best of their company in at least one task (VideoPrism-LvT-L is video-only). At each resolution (224, 336, 672 and 1036 px), we average benchmark

p. 16
