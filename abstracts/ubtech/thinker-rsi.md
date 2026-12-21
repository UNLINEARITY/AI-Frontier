# Thinker-RSI: A Self-Improving Agentic Harness for Humanoid Robot

[Official source](https://arxiv.org/abs/2612.18668)

## Abstract

Building autonomous humanoid robots requires not only diverse motor skills but also the ability to reason, coordinate, and improve through experience. We introduce Thinker-RSI, a self-improving agentic robot harness that unifies high-level reasoning, skill orchestration, and real-time control for tabletop manipulation and whole-body loco-manipulation.

Thinker-RSI adopts a three-system architecture, integrating a reasoning agent (S2), a heterogeneous skill library (S1), and a real-time control system (S0). By combining vision- language-action models, world-action models, geometry-conditioned motion generation, and direct inverse kinematics, Thinker-RSI enables predictive action review, geometry-grounded motion planning, and closed-loop execution. At its core is a dual-loop recursive self-improvement mechanism: Harness RSI refines task strategies, skill orchestration, and recovery behaviors through accumulated experience, while Policy RSI improves the underlying models through learning from execution feedback.

We evaluate Thinker-RSI across multiple simulation benchmarks, including RoboDojo, RoboColiseum, and DexJoCo, as well as real-world tasks on UBTECH robots. On RoboDojo tasks, dual-loop RSI improves the success rate from 60% to 90%, while reducing token consumption and reasoning calls by 58.6% and 23.4%, respectively. In real-world experiments, iterative system refinement achieves reductions of up to 96% in token consumption, and 88% in task completion time. These results demonstrate the effectiveness of Thinker-RSI in skill orchestration, adaptive execution, and experience-driven improvement, paving the way toward general-purpose humanoid robots capable of continuous self-improvement. Project Page: https://thinkercosmos.ubtrobot.com/thinker-rsi/
