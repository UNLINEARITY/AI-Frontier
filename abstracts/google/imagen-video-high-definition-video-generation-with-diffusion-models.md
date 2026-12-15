# Imagen Video: High Definition Video Generation with Diffusion Models

[Official source](https://arxiv.org/abs/2210.02303)

## ABSTRACT

We present Imagen Video, a text-conditional video generation system based on a cascade of video diffusion models. Given a text prompt, Imagen Video generates high deﬁnition videos using a base video generation model and a sequence of interleaved spatial and temporal video super-resolution models. We describe how we scale up the system as a high deﬁnition text-to-video model including design decisions such as the choice of fully-convolutional temporal and spatial super-resolution models at certain resolutions, and the choice of the v-parameterization of diffusion models. In addition, we conﬁrm and transfer ﬁndings from previous work on diffusion-based image generation to the video generation setting. Finally, we apply progressive distillation to our video models with classiﬁer-free guidance for fast, high quality sampling. We ﬁnd Imagen Video not only capable of generating videos of high ﬁdelity, but also having a high degree of controllability and world knowledge, including the ability to generate diverse videos and text animations in various artistic styles and with 3D object understanding. See imagen.research.google/video for samples.

![Figure 6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d51cc92eb2101e09f9b88aa601dab3e0ef912c07/objects/sha256/72/727754d7e9e8f24b38ac0c9761359d0654f6a82f685f19f6038e86a1d401a7f3.png)

Figure 6: The cascaded sampling pipeline starting from a text prompt input to generating a 5.3-second, 1280×768 video at 24fps. “SSR” and “TSR” denote spatial and temporal super-resolution respectively, and videos are labeled as frames×width×height. In practice, the text embeddings are injected into all models, not just the base model.

p. 8

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/25a51d39d6831538e093ca1f493367a28bc01aeb/objects/sha256/02/02fb5a8cd3e5d913ab44454308647201284742d80409d1a33d4c638bd4354fa9.png)

Figure 3: Videos generated from various text prompts. Imagen Video produces diverse and temporally-coherent videos that are well-aligned with the given prompt.

p. 3
