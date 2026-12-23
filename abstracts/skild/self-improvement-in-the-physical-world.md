# Self-Improvement in the Physical World

[Official source](https://skild.ai/blogs/self-improvement-physical-world)

## Self-Improvement in the Physical World

In a one-hour uncut run, two Franka arms worked through 25 AirPods cases back to back, 50 earbuds in all, with no human intervention. The policy was trained with FlowDPG, a reinforcement learning method for flow-matching policies, and without any DAgger data (human corrections recorded while the policy runs).

In Introducing S1, we drew a parallel to robotics’ GPT-3 moment: a model that can take on a new task from an example in context, without task-specific fine-tuning. That capability raises the next question: once a robot can perform a task, how does it keep getting better at it?

For language models, GPT-3’s in-context learning was followed by advances in post-training. RLHF helped turn broad capabilities into behavior that better followed user intentions. Robotics needs its own way to turn feedback into better performance: learning which actions lead to successful outcomes, and using that experience to improve the policy.

At Skild, this is the goal of self-improvement via reinforcement learning, in simulation and in deployment. Physical Self-Play explored the simulation path. Here, we focus on learning from real-world manipulation. Following the development of LLMs, the next step for robotics is RL post-training. But applying RL to real-world manipulation is challenging. Every attempt takes real time, failures can require human resets, and success may depend on a long sequence of precise contacts. Policy optimization adds another challenge: modern flow-matching policies generate actions through multiple iterative steps, making direct gradient-based RL updates expensive and fragile.
