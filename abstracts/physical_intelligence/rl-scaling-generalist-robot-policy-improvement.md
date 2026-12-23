# Reinforcement Learning Enables Scaling Generalist Robot Policy Improvement

[Official source](https://arxiv.org/abs/2611.06905)

## ABSTRACT

The introduction of generalist robot policies has enabled a single, large model to learn to perform a variety of tasks from a vast pre-training corpus. While these models often exhibit powerful zero-shot generalization capabilities, they typically require an adaptation phase to achieve sufficient performance in deployment. Iter- ated self-improvement via reinforcement learning (RL) has demonstrated promise in enabling this adaptation, yet such approaches have been largely explored in single-task settings – where the goal is to simply improve on a narrow deploy- ment task – which lies in stark contrast to the multi-task capabilities of the base policy. In this work we ask whether generalist robot policies are capable of multi- task, generalist improvement in deployment – targeting many diverse tasks simul- taneously – and what algorithmic recipe enables this. To answer this question, we first develop a set of structured evaluations to test generalist improvement ca- pabilities, and systematically evaluate algorithmic and practical design choices regarding value estimation, policy extraction and resource allocation. We show that not only can generalist policies be improved online across diverse tasks, but that the right recipe can enable generalization and increase performance on tasks not considered during online training. We characterize when this generalization occurs and show that both the training task distribution and the use of value-based RL are critical. To the best of our knowledge, this is among the first evidence for online generalist improvement for robot foundation models.

![Figure 1](../../figures/physical_intelligence/rl-scaling-generalist-robot-policy-improvement/figure-01.png)

Figure 1: Scaling the number of RL training tasks enables generalist improvement of generalist robot

p. 2

![Figure 2](../../figures/physical_intelligence/rl-scaling-generalist-robot-policy-improvement/figure-02.png)

Figure 2: Generalist improvement and evaluation. (1) A generalist policy collects K rollouts τn,k

p. 5

![Figure 4](../../figures/physical_intelligence/rl-scaling-generalist-robot-policy-improvement/figure-03.png)

Figure 4: Value-based generalist improvement generalizes beyond the training tasks. Final

p. 8

![Figure 6](../../figures/physical_intelligence/rl-scaling-generalist-robot-policy-improvement/figure-04.png)

Figure 6: Diversification transfers better along its own axis.

p. 9
