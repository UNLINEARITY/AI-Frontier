# VLA Foundry: A Unified Framework for Training Vision-Language-Action Models

[Official source](https://arxiv.org/abs/2604.19728)

We present VLA Foundry, an open-source framework that unifies LLM, VLM, and VLA training in a single codebase. Most open-source VLA efforts specialize on the action training stage, often stitching together incompatible pretraining pipelines. VLA Foundry instead provides a shared training stack with end-to-end control, from language pretraining to action-expert fine-tuning. VLA Foundry supports both from-scratch training and pretrained backbones from Hugging Face. To demonstrate the utility of our framework, we train and release two types of models: the first trained fully from scratch through our LLM→VLM→VLA pipeline and the second built on the pretrained Qwen3-VL [4] backbone. We evaluate closed-loop policy performance of both models on LBM Eval [66], an open-data, open-source simulator. We also contribute usability improvements to the simulator and the STEP [63] analysis tools for easier public use. In the nominal evaluation setting, our fully-open from-scratch model is on par with our prior closed-source work [65] and substituting in the Qwen3-VL backbone leads to a strong multi-task table top manipulation policy outperforming our baseline by a wide margin.

The VLA Foundry codebase is available at https://github.com/TRI-ML/vla_foundry and all multi- task model weights are released on https://huggingface.co/collections/TRI-ML/vla-foundry. Addi- tional qualitative videos are available on the project website https://tri-ml.github.io/vla_foundry.

Date: April 22, 2026 Correspondence: Jean Mercat and Katherine Liu at firstname.lastname@tri.global Project page: https://tri-ml.github.io/vla_foundry/

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/f5/f593c8029d95fa59ab248f51b278ee79272176ccd420cdbf981615482b76b9dd.png)

p. 3

![Figure 4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/21/2149317897063e7c093dada0daa2f6b8de4d0d904cfb31fbc2f43f85d009bfd4.png)

Figure 4 Foundry-VLA-1.7B architecture. Four images over two timesteps each are fed into the same ViT image encoder. For each of the 8 images, the result is pooled with “pixel-shuffle” [41] (see appendix C.4) and projected into the embedding space of the LLM. An additional observation token is appended to the sequence. The LLM embedding of

p. 9

![Figure 5](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/e3/e36ea337f42b519e7765f11dbc9051996414ed719a8bc219f51cad4e7f0fd846.png)

Figure 5

p. 10

![Figure 6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/6d/6d79e4f851dd027b0b25e6596cf97b9930a849665720cb7266dd231c9bb64cb5.png)

Figure 6 Overview of seen simulation evaluation tasks. The lbm_eval_oss task suite spans tasks that require different qualities of manipulation capabilities: from pick-and-place to non-prehensile manipulation to bimanual coordination. Here, we show a single still from about the midpoint of a successful rollout from Foundry-Qwen3VLA-2.1B-MT.

p. 11
