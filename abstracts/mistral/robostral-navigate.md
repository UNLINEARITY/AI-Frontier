# Robostral Navigate

[Official source](https://arxiv.org/abs/2607.20785)

## Abstract

Deploying navigation systems at scale requires a recipe that minimizes sensor assumptions, generalizes across robot embodiments, and trains efficiently. Yet, today’s best systems depend on depth sensors, multi-camera rigs, or pre-built maps, limiting the hardware they support and increasing deployment cost. We introduce Robostral Navigate, an 8B vision-language model built around this scalability objective. The model consumes only a stream of monocular RGB images—the most ubiquitous sensor across robotic platforms—and predicts waypoints by pointing to the next target location in the current camera view. Operating purely in image space, rather than robot-specific coordinates, makes the policy naturally robust to changes in camera intrinsics and scene scale, enabling deployment across wheeled, legged, and aerial robots without recalibration. We generate 2.4 million trajectories across 350k simulated scenes to reduce the reliance on real-world data collection and scale easily. We further introduce a prefix-caching training recipe that packs entire episodes into single training sequences, reducing training tokens by 22× and cutting training time from months to days. A tree-based attention mask prevents conditioning on previous ground-truth actions, encouraging visually grounded action prediction, and reinforcement learning is used to further improve exploration and recovery capabilities. On the Room-to-Room and Room-Across-Room in Continuous Environments (R2R-CE and RxR-CE) benchmarks, Robostral Navigate sets a new state of the art. On R2R-CE, it achieves a 77.4% success rate, surpassing the best monocular method by 10.5 points and the strongest depth- or multi-camera system by 5.3 points despite using only a single RGB camera. On RxR-CE, it reaches 75.1% success rate, outperforming all monocular baselines.

## 2.1 Architecture Overview

Robostral Navigate takes a language instruction and history of monocular RGB frames as inputs, and outputs navigation waypoints in the form of pixel coordinates or displacement commands. The model is initialized from a dense 8B-parameter VLM designed for spatial grounding tasks such as pointing, counting, and object localization. Navigation is a natural extension of these grounding capabilities: once the model understands where things are in an image, it learns how to move toward them.

p. 3

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/524959f22c3c2d51996bae667d87bf0ddaac511e/objects/sha256/8c/8cd861a3bae4c319c27c75780bfc783e8de208ce16ef91c814746a05c796c0cc.png)

Figure 1: System Architecture. Given a natural language instruction and a stream of RGB observations, the VLM predicts the next waypoint at 0.5 hertz via pointing, metric displacement and orientation upon arrival. When the target lies outside the field of view, pointing is omitted. A diffusion policy takes the waypoint, the context frame (frame at which the waypoint has been inferred) and the current frame to produce a dense trajectory at 10 hertz. Finally, a motion-tracking controller turns this trajectory into high-frequency actuator torques.

p. 3

![Figure 5](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/03941de820976d0796807abab8baa8107c3786a2/objects/sha256/45/45c2c49b3641d66efa088d91301c076d2e161e65ad1e5c8c00dbf6a72aa47974.png)

Figure 5: Overview of our online reinforcement learning pipeline. The trainer orchestrates the prompt sampling, physical simulator, and action generator (vLLM) in an asynchronous loop, updating the policy via CISPO using the −max(2, dist_to_goal) reward signal upon episode termination.

p. 7
