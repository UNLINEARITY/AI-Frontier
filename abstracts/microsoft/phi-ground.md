# Phi-Ground Tech Report: Advancing Perception in GUI Grounding

[Official source](https://arxiv.org/abs/2507.23779)

## ABSTRACT

With the development of multimodal reasoning models, Computer Use Agents (CUAs), akin to Jarvis from "Iron Man", are becoming a reality. GUI grounding is a core component for CUAs to execute actual actions, similar to mechanical control in robotics, and it directly leads to the success or failure of the system. It determines actions such as clicking and typing, as well as related parameters like the coordinates for clicks. Current end-to-end grounding models still achieve less than 65% accuracy on challenging benchmarks like ScreenSpot-pro and UI-Vision, indicating they are far from being ready for deployment. In this work, we conduct an empirical study on the training of grounding models, examining details from data collection to model training. Ultimately, we developed the Phi-Ground model family, which achieves state-of-the-art performance across all five grounding benchmarks for models under 10B parameters in agent settings. In the end-to-end model setting, our model still achieves SOTA results with scores of 43.2 on ScreenSpot-pro and 27.2 on UI-Vision. We believe that the various details discussed in this paper, along with our successes and failures, not only clarify the construction of grounding models but also benefit other perception tasks. Project homepage: https://zhangmiaosen2000.github.io/Phi-Ground/

Keywords GUI grounding · AI agent · Large multi-modal model

![Figure 1](../../figures/microsoft/phi-ground/figure-01.png)

p. 1

![Figure 4](../../figures/microsoft/phi-ground/figure-02.png)

p. 4

![Figure 5](../../figures/microsoft/phi-ground/figure-03.png)

p. 5

![Figure 13](../../figures/microsoft/phi-ground/figure-04.png)

Figure 13: Illustration of the evaluation results in relation to the training computation load. The Y-axis represents the benchmark scores in click accuracy, while the X-axis denotes the training computation per sample in TFLOPs. This training computation is estimated using the formula FLOPs = 6ND, where N is the number of image tokens and D

p. 16
