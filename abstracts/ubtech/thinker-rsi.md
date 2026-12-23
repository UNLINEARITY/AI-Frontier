# Thinker-RSI: A Self-Improving Agentic Harness for Humanoid Robot

[Official source](https://arxiv.org/abs/2612.18668)

## Abstract

Building autonomous humanoid robots requires not only diverse motor skills but also the ability to reason, coordinate, and improve through experience. We introduce Thinker-RSI, a self-improving agentic robot harness that unifies high-level reasoning, skill orchestration, and real-time control for tabletop manipulation and whole-body loco-manipulation.

Thinker-RSI adopts a three-system architecture, integrating a reasoning agent (S2), a heterogeneous skill library (S1), and a real-time control system (S0). By combining vision- language-action models, world-action models, geometry-conditioned motion generation, and direct inverse kinematics, Thinker-RSI enables predictive action review, geometry-grounded motion planning, and closed-loop execution. At its core is a dual-loop recursive self-improvement mechanism: Harness RSI refines task strategies, skill orchestration, and recovery behaviors through accumulated experience, while Policy RSI improves the underlying models through learning from execution feedback.

We evaluate Thinker-RSI across multiple simulation benchmarks, including RoboDojo, RoboColiseum, and DexJoCo, as well as real-world tasks on UBTECH robots. On RoboDojo tasks, dual-loop RSI improves the success rate from 60% to 90%, while reducing token consumption and reasoning calls by 58.6% and 23.4%, respectively. In real-world experiments, iterative system refinement achieves reductions of up to 96% in token consumption, and 88% in task completion time. These results demonstrate the effectiveness of Thinker-RSI in skill orchestration, adaptive execution, and experience-driven improvement, paving the way toward general-purpose humanoid robots capable of continuous self-improvement. Project Page: https://thinkercosmos.ubtrobot.com/thinker-rsi/

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/75/7547320800539cf1386482c3eb4897c922b4c3d638515895e2f71b13d0e16438.png)

Figure 1: Thinker-RSI architecture and feedback loops. S2 invokes and reviews S1 skills, while S0 executes approved commands and returns measured feedback. Harness RSI updates reusable experience in HMR; Policy RSI uses execution data to train action-generation and world-prediction models.

p. 2

![Figure 6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/72/7234ef4cbb13edec12eb85785de8772ade75b014e8b6f4370ca9e745ab263ad6.png)

Figure 6: Harness RSI and Policy RSI from execution records. The failed and recovered RoboDojo continuations share the same measured bowl-stacking state in Random Layout 2. (A) Harness RSI validates and updates HMR for S2 review. (B) Policy RSI uses annotated subtask segments to train the VLA and action-aligned measured observations

p. 9

![Figure 14](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/a7/a702dd405f22556df6b9c86779bd5cb9c36afd6c5cf733436c6fac2b50e992ec.png)

Figure 14: C1 squat tracking across six target conditions in SONIC–MuJoCo. Targets combine pelvis descents of 10, 20, and 30 cm with left yaw angles of 0 and 20 degrees. Small translucent points show five paired initial-state perturbations per condition; connected markers show their means. Each condition reuses one reference across the

p. 21

![Figure 17](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/c5/c5abc9fb453e89c354bfd2df36c0a41a251143c5579748865666f989e49c4c2e.png)

Figure 17: T2 recovery from a wrong grasp. S2 detects that S1 grasped the white distractor, releases it before transport, and redirects the arm to the instructed yellow toy.

p. 25
