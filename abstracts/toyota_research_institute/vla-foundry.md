# VLA Foundry: A Unified Framework for Training Vision-Language-Action Models

[Official source](https://arxiv.org/abs/2604.19728)

We present VLA Foundry, an open-source framework that unifies LLM, VLM, and VLA training in a single codebase. Most open-source VLA efforts specialize on the action training stage, often stitching together incompatible pretraining pipelines. VLA Foundry instead provides a shared training stack with end-to-end control, from language pretraining to action-expert fine-tuning. VLA Foundry supports both from-scratch training and pretrained backbones from Hugging Face. To demonstrate the utility of our framework, we train and release two types of models: the first trained fully from scratch through our LLM→VLM→VLA pipeline and the second built on the pretrained Qwen3-VL [4] backbone. We evaluate closed-loop policy performance of both models on LBM Eval [66], an open-data, open-source simulator. We also contribute usability improvements to the simulator and the STEP [63] analysis tools for easier public use. In the nominal evaluation setting, our fully-open from-scratch model is on par with our prior closed-source work [65] and substituting in the Qwen3-VL backbone leads to a strong multi-task table top manipulation policy outperforming our baseline by a wide margin.

The VLA Foundry codebase is available at https://github.com/TRI-ML/vla_foundry and all multi- task model weights are released on https://huggingface.co/collections/TRI-ML/vla-foundry. Addi- tional qualitative videos are available on the project website https://tri-ml.github.io/vla_foundry.

Date: April 22, 2026 Correspondence: Jean Mercat and Katherine Liu at firstname.lastname@tri.global Project page: https://tri-ml.github.io/vla_foundry/
