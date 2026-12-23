# Interactive World Simulation with Cosmos for Physical AI

[Official source](https://arxiv.org/abs/2611.06627)

## Abstract

We present a shared framework that adapts Cosmos world foundation models for real-time interactive world simulation in Physical AI. By streaming visual observations in response to actions and scene controls, the framework enables users and embodied agents to interact with evolving virtual environments. It supports both predicting the visual consequences of actions and generating observations from physical state maintained by an external simulator. We demonstrate this approach across camera navigation and robot manipulation, controllable video transfer, and multi-view autonomous vehicle (AV) simulation. These examples provide a shared foundation for developing interactive virtual environments for Physical AI training and evaluation. Our code and model checkpoints are available at github.com/nvidia/cosmos and huggingface.co/collections/nvidia/cosmos3-examples. The project website is available at research. nvidia.com/labs/cosmos-lab/cosmos-simulation.

![Figure 4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/bb/bb7e1ef328d05085d157f8729e4e8334e14619aa41f4fd5aa8a38532c2089c98.png)

Figure 4: Shared post-training stages for interactive world simulation. Stages follow Causal-rCM (Zheng et al., 2026c) from top to bottom, with context and purpose alongside. Solid arrows initialize the next stage. Dashed paths supply the frozen stage-1 causal teacher for TF-dCM and the frozen stage-0 bidirectional teacher

p. 11

![Figure 6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/e7/e739899d1f8879019beff5d5d18f9f383bdf320b55fe768ab2a7f68ca03e40ae.png)

Figure 6: State and dependencies in one streaming generation step. Initial context supplies language and any available observed history, while streaming inputs provide the current conditions 𝒰𝑗. Denoising reads these inputs without modifying retained K/V. Completed latents feed the cache update and stateful decoding,

p. 18

![Figure 11](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/82/82399f5492f836c4d43c31b7645d41b0ada0aa6a51b2340ce9ef8ae87d049ba3.png)

Figure 11: Robot manipulation comparison. Rows show the reference video, DreamDojo 2B, DreamDojo 14B, and Cosmos3-Nano-Sim-Bimanual from the same initial image and robot actions. Columns show frames at 0, 10, 20, 25.9, and 28 s, progressing from the initial view through base motion, tissue grasp, motion over the bin,

p. 28

![Figure 12](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/bf/bf0a45ac8326605c2d35da736b5d82c316753c67651fbb3552ae5108619e1751.png)

Figure 12: Camera navigation comparison. The top row shows the supplied camera trajectory and the current camera pose. The remaining rows show LingBot-World 2.0, Sana-WM, and Cosmos3-Nano-Sim-Bimanual from the same initial image and trajectory. Columns show positions at 0.125, 10, 20, 40, and 59 s along the looping

p. 29
