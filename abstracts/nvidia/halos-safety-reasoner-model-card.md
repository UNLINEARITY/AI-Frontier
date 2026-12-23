# Halos Safety Reasoner model card

[Official source](https://huggingface.co/nvidia/Halos-Safety-Reasoner)

## Model overview

Halos Safety Reasoner reviews recorded driving simulation for two events: Did the ego vehicle cause a collision? Did it leave the road? For each event, the model gives a verdict, explains the evidence and cites the observations a reviewer can inspect.

This model is ready for commercial or non-commercial use.

Safety researchers or engineers use the model offline after a closed-loop simulation ends. The report helps them select rollouts for closer inspection and identify cases where simulator flags disagree with the visible evidence, such as a close approach at the end of a clip.

Network Architecture: Qwen3.5-9B (Qwen3_5ForConditionalGeneration). A 27-layer vision encoder processes the images, and a 32-layer language decoder uses linear and full attention to generate the report.

![The lead car is directly ahead. A cyclist rides to its right near the intersection.](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/e0/e076ad2563ec2ccd5a1fe1fc3c105f5762e8b717701099fd8be1890d2719fd4d.png)

4.4 s · Rider on the right

![The cyclist rides directly ahead of the ego vehicle through the intersection.](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/bd/bd7984e4ea4dacb8811fa0c2df8db5809d483d1eacb5cc9f679fa9a859e52ff2.png)

8.1 s · Ego follows

![The cyclist, labeled S13, is ahead and to the right of the ego footprint.](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/7a/7a9994552a211bb1cafe1a6f84322795384b7bce039672d2d5c008e985d4eabc.png)

4.4 s · Rider on the right

![S13 is immediately ahead of ego in the intersection.](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/63/63385c425f5f31b803f4bc6e6c1de7a2ffe3408a43c07288db0b735741184885.png)

8.1 s · Ego follows
