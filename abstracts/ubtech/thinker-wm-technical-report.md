# Thinker-WM: A Unified World Model with Shared Multimodal Backbone for Embodied Intelligence

[Official source](https://arxiv.org/abs/2610.18447)

## Abstract

World models have emerged as a promising paradigm for embodied AI, yet existing systems often remain fragmented in the modalities they model and the functions they support. In particular, visual dynamics, geometric structure, and executable action are commonly coupled through separate interfaces or downstream modules rather than being jointly represented and evolved within a shared dynamics model.

In this work, we present Thinker-WM, a unified multimodal world model that jointly models and generates RGB, metric depth, and robot action through a shared intermediate Unified Dynamics Transformer with modality-specific encoders and decoders. The model performs multimodal unification at the representation level: appearance, geometry, and action are transformed into a common dynamic representation and jointly evolved by shared parameters, while their distinct output structures are preserved. The same parameterization supports multiple functions, including joint video–action generation, world prediction, policy inference, action- conditioned generation, video-to-action generation, and inverse dynamics. To examine whether the shared representation captures action-related information, we introduce a lightweight motion probe that shows the frozen visual representation contains recoverable motion information.

Thinker-WM is trained on a heterogeneous corpus comprising approximately 20K hours of egocentric video, 10K hours of real-robot data, and 1K hours of simulation data, including approximately 4K hours of real-robot data with aligned depth supervision. Extensive experiments demonstrate strong performance across embodied world-model evaluations. Thinker-WM ranks first on EWMBench, WorldOlympiad and WorldArena, while controlled studies further demonstrate the benefits of action conditioning, geometric interaction, and multi-function training within the shared representation.

Code is available at GitHub and Project Page.

![Figure 1](../../figures/ubtech/thinker-wm-technical-report/figure-01.png)

Figure 1: Thinker-WM overview. Left: the pre-training mixture, which combines egocentric, robot, and simulation data. Middle: every modality is lifted into and decoded back from one unified representation by its own encoder and decoder, while a shared Unified Dynamic Transformer (UDT) models the future world within that representation using

p. 2

![Figure 2](../../figures/ubtech/thinker-wm-technical-report/figure-02.png)

Figure 2: Multimodal encoding and decoding pipelines. RGB video, metric depth, and action are mapped into the unified latent space through modality-specific encoders and processed back into their respective output spaces through modality-specific decoders. The frozen Qwen3-VL-2B converts the structured prompt into the conditioning sequence

p. 8

![Figure 12](../../figures/ubtech/thinker-wm-technical-report/figure-03.png)

Figure 12: Overall EWMBench score across the four training stages of Section 6, with the final checkpoint of each stage as a point. The dashed lines are four reference baselines from Table 4, namely Wan2.6, Sora2 as the strongest general video model, LVP, and the strongest overall, Qwen-RobotWorld.

p. 23

![Figure 16](../../figures/ubtech/thinker-wm-technical-report/figure-04.png)

Figure 16: Long-horizon generation on three recorded episodes. Each block samples the frames of the model’s rollout of one episode. Only the first frame of a rollout is a ground-truth observation; every later conditioning frame is produced by the model, so the 115.2 seconds shown are generated without any test-time supervision.

p. 30
