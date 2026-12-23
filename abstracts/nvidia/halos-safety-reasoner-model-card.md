# Halos Safety Reasoner model card

[Official source](https://huggingface.co/nvidia/Halos-Safety-Reasoner)

## Model overview

Halos Safety Reasoner reviews recorded driving simulation for two events: Did the ego vehicle cause a collision? Did it leave the road? For each event, the model gives a verdict, explains the evidence and cites the observations a reviewer can inspect.

This model is ready for commercial or non-commercial use.

Safety researchers or engineers use the model offline after a closed-loop simulation ends. The report helps them select rollouts for closer inspection and identify cases where simulator flags disagree with the visible evidence, such as a close approach at the end of a clip.

Network Architecture: Qwen3.5-9B (Qwen3_5ForConditionalGeneration). A 27-layer vision encoder processes the images, and a 32-layer language decoder uses linear and full attention to generate the report.

![The lead car is directly ahead. A cyclist rides to its right near the intersection.](../../figures/nvidia/halos-safety-reasoner-model-card/figure-01.png)

4.4 s · Rider on the right

![The cyclist rides directly ahead of the ego vehicle through the intersection.](../../figures/nvidia/halos-safety-reasoner-model-card/figure-02.png)

8.1 s · Ego follows

![The cyclist, labeled S13, is ahead and to the right of the ego footprint.](../../figures/nvidia/halos-safety-reasoner-model-card/figure-03.png)

4.4 s · Rider on the right

![S13 is immediately ahead of ego in the intersection.](../../figures/nvidia/halos-safety-reasoner-model-card/figure-04.png)

8.1 s · Ego follows
