# LinkAgent 1.0: Bridging Continuous Human-Robot Interaction and Long-Horizon Embodied Task Execution

[Official source](https://arxiv.org/abs/2612.22771)

## ABSTRACT

As robots are deployed at scale in real-world services, they must track evolving requirements from multiple users across interleaved topics and execute long-horizon tasks from environmental feedback. However, speaker switching and interruptions often cause requirements to be misattributed and unfinished topics to be lost, while long-horizon execution demands tracking step dependencies, adapting to mid-task changes, and verifying goal completion. Existing personal agents, designed for single-user devices, often overlook the multi-user and physical execution capabilities required by embodied robotics. To bridge this gap, we propose LinkAgent 1.0, an embodied multi-agent framework that closes the loop between user interaction and physical execution. Within LinkAgent, an Omni Agent tracks associations across users, topics, and tasks to attribute multi-user requirements, resume interrupted topics, and route follow-up inputs to active tasks. In parallel, a Task Agent organizes long-horizon execution as a hierarchical task graph, dynamically replanning actions from visual observations, task memory, and goal verification while returning execution feedback to guide subsequent dialogue. Regarding voice interaction, LinkAgent attains a mean two-speaker score of 79.12% on FDB v3, surpassing the 74.02% achieved by Gemini Live, and records a timing recall of 85.00% on RealTalk-CN, whereas the Qwen3.8 Omni Flash Realtime baseline yields 51.80%. On voice-based service tasks, LinkAgent achieves an average task success rate of 58.11% on τ 2-Bench Voice and VitaBench, compared to 52.14% by the strongest integrated baseline, Qwen-Audio-Agent. Furthermore, LinkAgent reaches a success rate of 32.74% on ServiceFlowBench, notably higher than the 23.72% observed for the GPT-Live and Qwen-Audio-Agent baselines. In the TARSphere-Bench Navigate-and-Report and Fetch-and-Deliver tasks, LinkAgent achieves average success rates of 31.67% and 36.11%, respectively, outperforming general-purpose agents such as Codex and OpenClaw, and exceeding the 28.89% and 28.33% performance of the strongest embodied baseline, PhyAgentOS. Finally, real-robot deployments on the AgiBot A3 Ultra humanoid robot in hotel reception and guided tour scenarios demonstrate the feasibility of coordinating continuous interaction with long-horizon execution in practice.

![Figure 2](../../figures/agibot/linkagent-1-0/figure-01.png)

Figure 2. Overview of the LinkAgent architecture. LinkAgent connects continuous user interaction to skill execution across the Agent, Communication, Runtime, and Backend Layers. In the Agent Layer, the Omni Agent binds each speaker and topic to a task ID to delegate or update tasks, while the Task Agent expands goals and adapts plans using the Vision Agent, Memory Agent, and

p. 5

![Figure 3](../../figures/agibot/linkagent-1-0/figure-02.png)

Figure 3. User-aware interaction and topic resumption. (a) The Omni Agent associates speech with the active user, topic, and task before routing requests or feedback. (b) In the illustrative interruption sequence, it retains undelivered content and resumes the interrupted topic after addressing the new one.

p. 7

![Figure 4](../../figures/agibot/linkagent-1-0/figure-03.png)

Figure 4. Task planning and closed-loop execution over the hierarchical task graph. The upper panel shows how the Task Agent coordinates with the Omni Agent, Vision Agent, Memory Agent, Dual-Evidence Verifier, and Task Runtime, while the lower panels illustrate an object-delivery example: (a) expanding a branch when the necessary information becomes available, (b) revising the

p. 9

![Figure 8](../../figures/agibot/linkagent-1-0/figure-04.png)

Figure 8. Score differences between LinkAgent and the top four baselines on TARSphere-Bench. Each value is LinkAgent’s score minus the corresponding baseline’s score, in percentage points. Panels (a)–(d) are ordered from left to right by mean success rate across the two tasks, in descending order. Within each pair, the upper bar shows the difference in task progress (

p. 17
