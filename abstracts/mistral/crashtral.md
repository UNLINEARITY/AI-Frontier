# Crashtral: A Foundation Model for Full-Vehicle Crash Simulation

[Official source](https://arxiv.org/abs/2612.04257)

## Abstract

Explicit finite-element analysis is the main tool for assessing crash safety in vehicle development. Simulations reduce the need for physical crash tests, but they remain expensive. A single full-vehicle run takes hours or days on hundreds to thousands of CPU cores, and tens of thousands of virtual crash tests are needed before a new vehicle reaches production. AI models that approximate the solver output in seconds rather than hours would enable engineers to accelerate this development cycle by orders of magnitude. We introduce Crashtral, the first foundation model for frontal full-vehicle crash simulation. It generalizes across vehicles and across their variations in shape, materials, and part thicknesses. As with large language models, this generalization is unlocked by data and scale. We train on the largest crash dataset to date, with 55k simulations (40k for pretraining), and find that generalization emerges as the model grows: with enough capacity, a single Crashtral model outperforms per-vehicle specialists at equal compute. Crashtral is based on the Armadillo architecture, a novel multi-scale transformer using geodesic patches, which advances the accuracy– compute Pareto frontier beyond previous state-of-the-art architectures. In industrial settings, AI models are limited by data. Each new vehicle or mesh resolution requires new simulations to train on. On meshes ten times finer than in pretraining, close to industrial fidelity, fine-tuning Crashtral reaches 3% relative error with 18× fewer simulations than training from scratch. The more vehicle designs Crashtral is pretrained on, the more data-efficient fine- tuning becomes, opening a scalable path toward crash simulation models for industrial use.

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/2e/2e66084e2433f673324e45ece269f02f760b7d4e3207a7d8f74a994323043b06.png)

Figure 2: Armadillo architecture overview. Mesh elements are embedded and grouped into geodesic patches, one token per patch as illustrated in Figure 3; connectors are separate tokens that exchange information with the patches through cross-attention. Patch attention mixes information across the vehicle, and part attention

p. 7

![Figure 8](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/24/2448a3eb2e39ddbf60f2d463a0701b5d58bfcb14debc994dc013a6dec49d1f9b.png)

Figure 8: Crashtral is pretrained once and fine-tuned to finer meshes and new vehicles with few simulations. (a) Pretraining on 40K frontal crash simulations of eight vehicles from four classes. (b) Resolution transfer to Large 2 with a 12M-node mesh (∼1M in pretraining): Crashtral reaches 3% relative displacement error with

p. 12

![Figure 9](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/cc/cce733a3e0c506f37ce6c94498890e9b324c20f255e4dd3cc81ec2be3d1bce31.png)

Figure 9: Armadillo achieves the lowest displacement and bending errors at the lowest training compute. (a) Displacement L2 error against training FLOPs for every model at sizes S, M and L (marker size), with the bending error of each model’s largest size relative to Armadillo beside its name. MGN-T is shown at size S only,

p. 13

![Figure 11](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/01/01076c26651017b8786d6177b80acd3410f9197194084447f0d6be49e4babd57.png)

Figure 11: Fine-tuning Crashtral versus training from scratch on new vehicles and on a fine mesh. (a, d) Data-efficiency multiplier: training simulations each model needs to reach a relative displacement L2 error of 4 % on the new vehicles (a) and 3 % on the fine mesh (d), read off the fitted trends in (b) and (e), and how

p. 15
