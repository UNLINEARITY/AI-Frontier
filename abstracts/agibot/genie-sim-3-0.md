# Genie Sim 3.0 : A High-Fidelity Comprehensive Simulation Platform for Humanoid Robot

[Official source](https://arxiv.org/abs/2601.02078)

## Abstract—

The development of robust and generalizable robot learning models is critically contingent upon the avail- ability of large-scale, diverse training data and reliable eval- uation benchmarks. Collecting data in the physical world poses prohibitive costs and scalability challenges, and prevailing simulation benchmarks frequently suffer from fragmentation, narrow scope, or insufficient fidelity to enable effective sim-to- real transfer. To address these challenges, we introduce Genie Sim 3.0, a unified simulation platform for robotic manipulation. We present Genie Sim Generator, a large language model

(LLM)-powered tool that constructs high-fidelity scenes from natural language instructions. Its principal strength resides in rapid and multi-dimensional generalization, facilitating the synthesis of diverse environments to support scalable data collection and robust policy evaluation. We introduce the first benchmark that pioneers the application of LLM for automated evaluation. It leverages LLM to mass-generate eval- uation scenarios and employs Vision-Language Model (VLM) to establish an automated assessment pipeline. We also release an open-source dataset comprising more than 10,000 hours

of synthetic data across over 200 tasks. Through systematic experimentation, we validate the robust zero-shot sim-to-real transfer capability of our open-source dataset, demonstrating that synthetic data can server as an effective substitute for real-world data under controlled conditions for scalable policy training. For code and dataset details, please refer to: https: //github.com/AgibotTech/genie_sim.

![Fig. 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/67/671df5f1801f750c479b2e31bda55b40b0043d2d03a0fcb3e3d1b74374ef5ff6.png)

Fig. 1: Overview of Genie Sim 3.0. Genie Sim 3.0 is a full-cycle robotic simulation platform that integrates environment reconstruction, scene generalization, data collection, and automated evaluation. We plan to open-source 5,140 object assets of simulation, more than 10,000 hours of synthetic dataset and 100,000 evaluation scenarios.

p. 1

![Fig. 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/cf/cf425c3c2b4701b18788e6282582aaabf24530a8c497663e6a807c06e73ea9b5.png)

Fig. 2: The Automated Workflow of Genie Sim Generator. This module captures user intent via multi-round conversation, translates it into executable Python code, and compiles the final scene graph with assets for Isaac Sim.

p. 4

![Fig. 4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/7b/7b1d6077df3b4c5525ad0a5d8799b9279c33428d382377e425c961cd76d714a1.png)

Fig. 4: Automated Data Collection. A complete task parsing and execution pipeline, which improves task success rate through waypoint filtering and a robust retry mechanism.

p. 5

![Fig. 7](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/9f/9fed9eb57e2002e7e41bae9af643a3346a877fb7a9edaab863160aa8fed2ce1a.png)

Fig. 7: Correlation Analysis of Sim and Real Perfor- mance. All 16 model configurations show a strong linear relationship between simulated and real-world scores (R2 =

p. 7
