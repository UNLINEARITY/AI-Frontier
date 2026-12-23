# Thinker: A vision-language foundation model for embodied intelligence

[Official source](https://arxiv.org/abs/2601.21199)

## Abstract—

When large vision-language models (VLMs) are applied in the field of robotics, they encounter problems that are simple for humans yet error-prone for the models. Such issues include confusion between third-person and first-person perspectives, and a tendency to overlook information in video endings during video reasoning. To address these challenges, we propose Thinker, a large vision language foundation model designed for embodied intelligence. We tackle the aforementioned issues from two perspectives. Firstly, we construct a large- scale dataset tailored for robotic perception and reasoning, which encompasses ego-view videos, visual grounding, spatial understanding and chain-of-thought data. Secondly, we introduce a simple yet effective approach that substantially enhances the model’s capacity for video comprehension by jointly incorporat- ing the key frame and video as inputs. Our models achieved state- of-the-art results on two of the most commonly used benchmark datasets in the field of task planning.

Index Terms—foundation model, vision language model, multi-

modal, embodied intelligence, spatial Intelligence

![Fig. 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/d4/d4901ca67c915491e298e37f3d17bb3d57bb049c679990b85481cb86a9171d8b.png)

Fig. 2. Our model supports images, videos, and complex language instructions. Video sequences, along with their last frames, are processed through a vision encoder and an adapter. All input tokens are subsequently concatenated and fed into the Thinker decoder.

p. 3
