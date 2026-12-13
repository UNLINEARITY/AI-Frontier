# Self-Improvement in the Physical World

[Official source](https://skild.ai/blogs/self-improvement-physical-world)

In a one-hour uncut run, two Franka arms worked through 25 AirPods cases back to back, 50 earbuds in all, with no human intervention. The policy was trained with FlowDPG, a reinforcement learning method for flow-matching policies, and without any DAgger data (human corrections recorded while the policy runs).

In Introducing S1, we drew a parallel to robotics’ GPT-3 moment: a model that can take on a new task from an example in context, without task-specific fine-tuning. That capability raises the next question: once a robot can perform a task, how does it keep getting better at it?

For language models, GPT-3’s in-context learning was followed by advances in post-training. RLHF helped turn broad capabilities into behavior that better followed user intentions. Robotics needs its own way to turn feedback into better performance: learning which actions lead to successful outcomes, and using that experience to improve the policy.

At Skild, this is the goal of self-improvement via reinforcement learning, in simulation and in deployment. Physical Self-Play explored the simulation path. Here, we focus on learning from real-world manipulation. Following the development of LLMs, the next step for robotics is RL post-training. But applying RL to real-world manipulation is challenging. Every attempt takes real time, failures can require human resets, and success may depend on a long sequence of precise contacts. Policy optimization adds another challenge: modern flow-matching policies generate actions through multiple iterative steps, making direct gradient-based RL updates expensive and fragile.

A flow-matching policy generates a short sequence of robot motions by refining a candidate action over several steps. FlowDPG estimates the final action from an intermediate step. A learned critic, which predicts how an action will affect the outcome, then suggests a small adjustment. Training teaches the policy to produce that adjustment itself. The robot still generates actions the same way at runtime, and training can skip backpropagation through the full sequence of refinement steps.

Training starts with recorded demonstrations. The reward model scores progress along the way, such as opening the case or seating an earbud, as well as whether the task finishes successfully. In the online phase of the AirPods experiment, the robot collects new attempts. Training mixes those attempts with the original demonstrations and sends updated policies back to the robot periodically.

We tested FlowDPG on two tasks that need several precise steps in sequence. In each task, one policy controls both arms from camera observations through the entire run.

Two Franka arms open the case, seat both earbuds, close the lid, and put the case down. The evaluation counted a case as successful when both earbuds were correctly seated. Each method ran on 25 cases in Table 1 of the paper.

Two YAM arms crack eggs, whisk them with a fork, cook them in a pan, and serve them with a spatula. The paper scores each of the task’s 14 stages from zero to three. The percentages show the share of available points achieved after training on recorded data. Figure 4 reports 50 runs per condition.

In a separate AirPods test, we changed the scene while the robot was working. When we moved objects on the tray mid-reach, the robot recovered in 70% of trials before training on its own attempts and 88% afterward. When we put an object it had already picked up back on the tray, recovery rose from 78% to 92%. Each disturbance was tested 50 times per condition. Table 2 shows the full comparison.

Both policies also recovered from some of their own errors. In AirPods assembly, the robot re-grasped an earbud, and after picking up two earbuds by accident it still inserted one. In cooking, it re-grasped a dropped eggshell and retried a misplaced spatula. The clips show individual examples.

We’re applying these ideas to warehouse pick-and-place. When a robot misses a pick and the item is still in the bin, it can try again. Both attempts give us experience to learn from when we update the policy.

The cost of a failed attempt determines where we start. A missed pick may cost only the time it takes to retry. On a production line, a failed attempt can damage a part or interrupt the line. We’re starting with tasks like these, where the robot can recover and get back to work quickly.

Over RL post-training from April to June, all three items ended closer to or above their customer throughput targets. By the end, Item A reached about 94% of its target, Item B reached 109%, and Item C was at about 100%.

Skild’s goal is general-purpose robot intelligence that can acquire new skills and keep improving in the physical world. Pre-training provides broad capabilities; in-context learning enables rapid task adaptation; reinforcement learning offers a path to further improvement through practice, in simulation and in deployment.

This work focuses on the real-world part of that vision: turning execution experience into more reliable behavior. The next step is to bring learning from individual deployments back into a stronger general model, so future robots begin with more capable policies. That is the broader ambition behind self-improvement in the physical world.
