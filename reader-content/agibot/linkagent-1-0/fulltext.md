---
id: agibot:linkagent-1-0
title: LinkAgent 1.0: Bridging Continuous Human-Robot Interaction and Long-Horizon Embodied Task Execution
source_url: https://arxiv.org/abs/2612.22771v1
source_sha256: a5c01c9c07e20e5cd291bfb7db54c790fed48960665b30419035b955a12374dc
arxiv_id: 2612.22771
arxiv_version: v1
arxiv_eprint_sha256: 718bb255d24d924fa0eeec3e94d63e5fb1eba317fe6ed3cc83b93f43bf4d6389
arxiv_main_tex: main.tex
---
# LinkAgent 1.0: Bridging Continuous Human-Robot Interaction and Long-Horizon Embodied Task Execution

AGIBOT

**Abstract**

As robots are deployed at scale in real-world services, they must track evolving requirements from multiple users across interleaved topics and execute long-horizon tasks from environmental feedback. However, speaker switching and interruptions often cause requirements to be misattributed and unfinished topics to be lost, while long-horizon execution demands tracking step dependencies, adapting to mid-task changes, and verifying goal completion. Existing personal agents, designed for single-user devices, often overlook the multi-user and physical execution capabilities required by embodied robotics. To bridge this gap, we propose LinkAgent 1.0, an embodied multi-agent framework that closes the loop between user interaction and physical execution. Within LinkAgent, an Omni Agent tracks associations across users, topics, and tasks to attribute multi-user requirements, resume interrupted topics, and route follow-up inputs to active tasks. In parallel, a Task Agent organizes long-horizon execution as a hierarchical task graph, dynamically replanning actions from visual observations, task memory, and goal verification while returning execution feedback to guide subsequent dialogue. Regarding voice interaction, LinkAgent attains a mean two-speaker score of 79.12% on FDB v3, surpassing the 74.02% achieved by Gemini Live, and records a timing recall of 85.00% on RealTalk-CN, whereas the Qwen3.8 Omni Flash Realtime baseline yields 51.80%. On voice-based service tasks, LinkAgent achieves an average task success rate of 58.11% on $\tau^2$-Bench Voice and VitaBench, compared to 52.14% by the strongest integrated baseline, Qwen-Audio-Agent. Furthermore, LinkAgent reaches a success rate of 32.74% on ServiceFlowBench, notably higher than the 23.72% observed for the GPT-Live and Qwen-Audio-Agent baselines. In the TARSphere-Bench Navigate-and-Report and Fetch-and-Deliver tasks, LinkAgent achieves average success rates of 31.67% and 36.11%, respectively, outperforming general-purpose agents such as Codex and OpenClaw, and exceeding the 28.89% and 28.33% performance of the strongest embodied baseline, PhyAgentOS. Finally, real-robot deployments on the AgiBot A3 Ultra humanoid robot in hotel reception and guided tour scenarios demonstrate the feasibility of coordinating continuous interaction with long-horizon execution in practice.

| **Method** | Interaction and perception | Task coordination | Embodied execution |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4(lr)5-6(lr)7-9 |  |  |  |  |  |  |  |  |
| omni |  |  |  |  |  |  |  |  |
| attribution |  |  |  |  |  |  |  |  |
| resumption |  |  |  |  |  |  |  |  |
| delegation |  |  |  |  |  |  |  |  |
| coordination |  |  |  |  |  |  |  |  |
| skills |  |  |  |  |  |  |  |  |
| replanning |  |  |  |  |  |  |  |  |
| verification |  |  |  |  |  |  |  |  |
| **Omni Conversational Agents** |  |  |  |  |  |  |  |  |
| Doubao-Realtime \[8\] | $\checkmark$ | $\bullet$ | $\times$ | $\bullet$ | $\times$ | $\times$ | $\times$ | $\times$ |
| Qwen3.5 Omni Plus Realtime \[33\] | $\checkmark$ | $\bullet$ | $\times$ | $\bullet$ | $\times$ | $\times$ | $\times$ | $\times$ |
| Qwen3.8 Omni Flash Realtime \[33\] | $\checkmark$ | $\bullet$ | $\times$ | $\bullet$ | $\times$ | $\times$ | $\times$ | $\times$ |
| Nemotron-3-Nano-Omni \[21\] | $\times$ | $\times$ | $\times$ | $\bullet$ | $\times$ | $\times$ | $\times$ | $\times$ |
| MiniCPM-o 4.5 \[18\] | $\checkmark$ | $\times$ | $\times$ | $\times$ | $\times$ | $\times$ | $\times$ | $\times$ |
| **Speech–Task Integrated Agents** |  |  |  |  |  |  |  |  |
| MOSS-Live \[20\] | $\checkmark$ | $\bullet$ | $\bullet$ | $\checkmark$ | $\bullet$ | $\times$ | $\bullet$ | $\times$ |
| GPT-Live \[12\] | $\checkmark$ | $\bullet$ | $\bullet$ | $\checkmark$ | $\checkmark$ | $\times$ | $\bullet$ | $\bullet$ |
| Gemini Live \[11\] | $\checkmark$ | $\bullet$ | $\bullet$ | $\checkmark$ | $\bullet$ | $\times$ | $\times$ | $\times$ |
| Qwen-Audio-Agent \[30\] | $\checkmark$ | $\bullet$ | $\bullet$ | $\checkmark$ | $\checkmark$ | $\times$ | $\bullet$ | $\bullet$ |
| Realtime-Venus \[36\] | $\checkmark$ | $\bullet$ | $\bullet$ | $\checkmark$ | $\bullet$ | $\times$ | $\checkmark$ | $\times$ |
| Qwen-Live-Harness \[31\] | $\bullet$ | $\bullet$ | $\bullet$ | $\checkmark$ | $\checkmark$ | $\times$ | $\times$ | $\times$ |
| **General-Purpose Agents** |  |  |  |  |  |  |  |  |
| DeepSeek Harness \[5\] | $\bullet$ | $\times$ | $\times$ | $\checkmark$ | $\checkmark$ | $\times$ | $\bullet$ | $\bullet$ |
| Codex \[3\] | $\bullet$ | $\times$ | $\times$ | $\checkmark$ | $\bullet$ | $\times$ | $\bullet$ | $\bullet$ |
| OpenClaw \[22\] | $\bullet$ | $\bullet$ | $\times$ | $\checkmark$ | $\checkmark$ | $\times$ | $\bullet$ | $\bullet$ |
| LangGraph \[14\] | $\times$ | $\times$ | $\times$ | $\checkmark$ | $\bullet$ | $\times$ | $\bullet$ | $\bullet$ |
| **Embodied Agents** |  |  |  |  |  |  |  |  |
| PhyAgentOS \[26\] | $\times$ | $\times$ | $\times$ | $\bullet$ | $\times$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| TARSphere \[39\] | $\times$ | $\bullet$ | $\times$ | $\times$ | $\bullet$ | $\checkmark$ | $\bullet$ | $\bullet$ |
| <span style="color: agideep">LinkAgent</span> | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |

Table 1: **Capabilities of representative agents in their public configurations.**

$\checkmark$ Full support$\bullet$ Partial support$\times$ Not support

# 1 Introduction

In open-ended real-world service scenarios, robots must understand evolving user requirements through continuous interaction while planning and executing long-horizon tasks from environmental feedback. At a hotel reception desk, for instance, a robot verifies a guest’s reservation, completes check-in, and guides the guest to the room while other guests take turns asking questions, supplying additional details, or revising their requests. The robot must respond to the current speaker without losing track of each guest’s unfinished requests, and confirm, report, or replan tasks as execution results arrive. Doing so requires maintaining both the interaction context and the task execution state so that requirement updates reconcile with ongoing actions and execution feedback informs subsequent dialogue. Coordinating continuous interaction with long-horizon task execution therefore remains a central open problem in embodied intelligence \[4, 43, 7\].

Existing agent systems fall into four broad categories, as summarized in Table 1. Omni conversational agents such as Doubao-Realtime \[8\] and Qwen3.5/Qwen3.8 Omni Realtime \[33\] focus on low-latency multimodal dialogue, whereas speech–task integrated agents such as GPT-Live \[12\] and Gemini Live \[11\] attach background tool execution to a voice front end. Beyond voice systems, general-purpose agents including DeepSeek Harness \[5\], Codex \[3\], and OpenClaw \[22\] orchestrate complex tool workflows, while embodied agents such as PhyAgentOS \[26\] and TARSphere \[39\] ground planning in physical skills. The first three categories typically assume single-user sessions in which the current speaker implicitly owns the active task. Embodied service departs from this assumption because a robot in a shared physical space interacts with multiple users within a single acoustic scene as they take turns speaking, interrupt ongoing topics, or modify requests mid-execution. Requirement attribution thus becomes an explicit challenge, requiring the robot to determine which user, topic, and task each utterance affects. Misattribution is also far costlier in the physical world, since applying a change to the wrong user can invalidate in-flight robot actions and corrupt downstream plans. Meanwhile, existing embodied frameworks focus on physical execution within a single interaction thread. A key open question is therefore how to maintain explicit associations across users, topics, and tasks so that every requirement update reaches the intended task and execution progress returns to the right conversation \[38, 13\].

Addressing this question entails two interrelated challenges. First, during continuous interaction, speaker switches and interruptions often cause requirements to be misattributed and unfinished topics to be lost. When multiple users take turns speaking, identical expressions may refer to different users, tasks, or parameters, and once a topic is interrupted, the system must preserve the undelivered content and decide when and how to resume it. Second, during long-horizon execution, an expanding context window dilutes attention to task goals and erodes memory of earlier steps, making it difficult for later decisions to exploit step dependencies, completed operations, and prior results \[15, 17\]. Moreover, because a successful tool call does not guarantee that the high-level goal has been satisfied, completion must be verified against both the goal criteria and physical state evidence. These two challenges are tightly coupled in practice. Supplementary user inputs or mid-task revisions can alter current operations and downstream plans, whereas information gaps, environmental shifts, and verification outcomes during execution often require proactive inquiry or status reporting. Consequently, the system must maintain interaction state and task state separately while keeping them explicitly linked so that updates on either side propagate to the other.

To this end, we propose LinkAgent 1.0, an embodied multi-agent framework that couples continuous interaction with long-horizon task execution, as illustrated in Figure 2. At its core, an Omni Agent manages real-time multimodal dialogue while a Task Agent directs planning and execution. On the interaction side, the Omni Agent tracks speaker identity, topic progress, and task bindings to handle multi-user requests, resume interrupted topics, and route follow-up inputs to active tasks. On the execution side, the Task Agent represents goals and step dependencies as a hierarchical, progressively expandable task graph. It adapts plans using visual observations from a Vision Agent, completion verdicts from a Dual-Evidence Verifier, and contextual history from a Memory Agent, while a Task Runtime governs skill lifecycles to ground plan revisions in physical execution.

Our main contributions are as follows:

- **Bidirectional interaction–execution coordination.** We introduce an explicit association across users, topics, and tasks that routes requirement updates to active tasks and returns execution progress, clarification requests, and verification outcomes to the corresponding dialogue.

- **User-aware interaction and topic resumption.** The Omni Agent tracks requirement ownership and playback progress across speaker switches and interruptions, enabling reliable multi-user attribution and timely topic resumption.

- **Task-graph planning and closed-loop execution.** A hierarchical task graph explicitly encodes goals, step dependencies, and execution states, while visual perception, task memory, and dual-evidence verification jointly drive dynamic replanning and goal checking.

- **A new benchmark for voice-service tasks.** We construct a Chinese voice-service benchmark spanning three business systems under long-horizon, acoustic noise, homophone ambiguity, and multi-user conditions. Extensive benchmark evaluations and real-robot deployments on the AgiBot A3 Ultra validate the effectiveness of LinkAgent across all settings.

The proposed LinkAgent is extensively evaluated on six benchmarks, including FDB v3 \[9\] for multi-user spoken tool use, RealTalk-CN \[35\] for topic resumption, $\tau^2$-Bench Voice \[41, 42\], VitaBench \[47\], and ServiceFlowBench for voice-based service tasks, and TARSphere-Bench \[39\] for long-horizon embodied execution. As summarized in Figure ?? and detailed in Section 6, compared with the strongest baseline on each benchmark, LinkAgent improves the two-speaker average score by 5.10 points on FDB v3, timing recall by 33.20 points on RealTalk-CN, average task success rate by 5.97 points on $\tau^2$-Bench Voice and VitaBench and by 9.02 points on ServiceFlowBench, and average success rate by 2.78 and 7.78 points on the two TARSphere-Bench tasks. Real-robot deployments in hotel reception and guided tour scenarios in Section 6.4 further demonstrate how the framework handles interruptions, requirement revisions, and goal changes in practice.

# 2 Related Work

## 2.1 Omni Conversational Agents

Omni conversational agents build on real-time multimodal models that jointly process audio, video, and text streams for continuous understanding and speech generation \[46, 32, 21, 18\]. Streaming speech architectures further support overlapping turns and user barge-in \[19, 10\], while recent systems such as Doubao-Realtime \[8\], Qwen3.5/Qwen3.8 Omni Realtime \[33\], and MiniCPM-o 4.5 \[18\] deliver low-latency intent recognition and streaming audio responses. However, these models focus primarily on perception and speech synthesis. Even when equipped with external tool interfaces, model-level responsiveness alone does not maintain persistent conversation and task state across turns, leaving multi-user requirement attribution, topic resumption, and follow-up routing to system-level management.

## 2.2 Speech–Task Integrated Agents

Speech–task integrated agents pair a foreground dialogue loop with background reasoning and tool execution to balance real-time responsiveness with complex task processing. Commercial interfaces such as GPT-Live \[12\] and Gemini Live \[11\] combine voice interaction with tool invocation, while recent research frameworks make this decoupling explicit. Realtime-Venus \[36\] captures request context, manages task lifecycles, and routes background results into ongoing dialogue through separate interaction and capability loops. Similarly, Qwen-Audio-Agent \[30\] supports progress updates, background clarification requests, and answer routing while deciding whether to invoke tools directly or delegate them asynchronously. Although these architectures extend single-turn tool calls to continuous status feedback, task delegation alone does not guarantee durable state coordination across speaker switches and topic shifts. Moreover, existing systems such as GPT-Live, MOSS-Live \[20\], Gemini Live, Qwen-Live-Harness \[31\], and Qwen-Audio-Agent assume a single user per session. In shared physical spaces where multiple users interact with a single robot, maintaining explicit associations across users, topics, and tasks while synchronizing dialogue updates with execution state remains an open problem.

## 2.3 General-Purpose Agents

General-purpose agents wrap language models in iterative loops of reasoning, tool invocation, and context management \[34, 44, 45\]. Representative systems include coding harnesses such as DeepSeek Harness \[5\] and Codex \[3\] that plan via code and shell execution, personal-assistant harnesses such as OpenClaw \[22\], and workflow orchestrators such as LangGraph \[14\] that model agent execution as stateful graphs. While effective at long-horizon tool orchestration, these frameworks typically assume a single-user text interface and neither represent physical task states nor verify goal completion against sensory evidence.

## 2.4 Embodied Agents

Embodied agent frameworks translate high-level goals into physical actions and close the execution loop with environmental feedback, progressing from language-based skill selection \[38, 13, 2, 28, 23\] to structured management of task state, verification, and memory \[17, 37, 48\]. Recently, PhyAgentOS \[26\] decoupled cognitive planning from physical control by exposing scheduling, verification, and memory as system services, while TARSphere \[39\] standardized embodied capability interfaces to bridge high-level reasoning and low-level control. Nevertheless, both frameworks process requests within a single interaction thread without tracking multi-user ownership or interrupted topics. In interactive service scenarios, task states are continuously reshaped by dialogue as users revise constraints, supply missing parameters, or respond to verification failures. Preserving structured task progress under dynamic multi-user interaction while feeding execution evidence back into dialogue is the primary focus of LinkAgent.

Table 1 compares representative systems across the capabilities required for continuous interaction and long-horizon execution. Whereas omni conversational and speech–task integrated agents focus on real-time dialogue and task delegation, and general-purpose and embodied agents focus on multi-step execution, LinkAgent unifies all three capability groups within a single architecture.

# 3 LinkAgent Architecture

LinkAgent uses a layered architecture to separate dialogue, task planning, and skill execution while keeping them linked to the same ongoing task. Section 3.1 describes the layers and their responsibilities. Section 3.2 explains how user updates reach ongoing tasks and how execution feedback returns to the relevant dialogue. Section 3.3 describes the messaging and runtime interfaces that support these exchanges.

![](images/f979379ee7d4f468cb43081ee56ad21e019b79844d0cc86b7d79d6caae03b938.webp)

Figure 2: **Overview of the LinkAgent architecture.** LinkAgent connects continuous user interaction to skill execution across the Agent, Communication, Runtime, and Backend Layers. In the Agent Layer, the Omni Agent binds each speaker and topic to a task ID to delegate or update tasks, while the Task Agent expands goals and adapts plans using the Vision Agent, Memory Agent, and Dual-Evidence Verifier. In the Communication Layer, the MessageBus routes task-scoped requests, responses, and events. In the Runtime Layer, the Skill Registry and unified Skill Interfaces expose synchronous, asynchronous, and streaming capabilities, while the Task Runtime manages step control and execution across robots, simulators, and external services in the Backend Layer.

## 3.1 Multi-Agent Architecture

As shown in Figure 2, LinkAgent is organized into four layers. High-level decision-making modules reside in the **Agent Layer** and exchange messages and events through a MessageBus in the **Communication Layer**. Beneath them, the **Runtime Layer** maintains per-agent context, a unified tool-and-skill platform, and the lifecycles of active robot capabilities via a Task Runtime, while the **Backend Layer** maps unified capability interfaces onto physical robot controllers, simulators, and external business systems. Decoupling cognitive decisions from execution management and low-level control allows real-time dialogue, deliberative planning, and asynchronous physical actions to run at their natural timescales while collaborating safely through a shared runtime.

Within the Agent Layer, five specialized modules collaborate asynchronously. The **Omni Agent** drives user-aware interaction and topic resumption by processing real-time audio–visual streams, interpreting user intent, and generating spoken responses while tracking speaker attribution, topic states, and task bindings. When a request requires business processing or physical action, the Omni Agent delegates the goal and its context to the Task Agent, routes subsequent answers or requirement revisions to the active task, and formulates follow-up questions or status reports from execution feedback. The **Task Agent** manages planning and execution decisions over a hierarchical, incrementally expandable task graph that encodes goal structure, step dependencies, and pending requests. It revises plans using visual observations, retrieved memories, and verification verdicts, while delegating low-level skill invocation and in-flight action control to the Task Runtime so that planning decisions and execution control never conflict. The **Vision Agent** supports both continuous streaming perception and on-demand visual inspection by composing reusable skills for detection, tracking, segmentation, depth estimation, and vision–language understanding. Its perception pipelines supply interaction context to the Omni Agent, environmental observations to the Task Agent, and physical state evidence to the Dual-Evidence Verifier. The **Memory Agent** maintains a unified context spanning user preferences and dialogue history, spatial scene layouts, and per-task execution records. Through cross-modal indexing and on-demand retrieval, it provides each module with the historical context needed for coreference resolution, constraint recall, and cross-step reasoning. Finally, the **Dual-Evidence Verifier** judges whether a goal has been satisfied by cross-checking semantic evidence from task records, parameters, and skill receipts against environmental evidence from visual observations and robot states. It outputs a verdict of *success*, *failure*, or *uncertain*, autonomously requesting additional observations when evidence is inconclusive before returning its verdict and supporting evidence to the Task Agent.

Each module owns the state within its respective scope. Specifically, the Omni Agent maintains dialogue contexts, the Task Agent holds the task graph and planning state, and the Task Runtime tracks committed skill invocations, with cross-module updates synchronized through task IDs and event feedback.

## 3.2 Interaction–Execution Coordination

The Omni Agent and the Task Agent coordinate by binding a unique task identifier to each request context, which determines both where follow-up user inputs are routed and which dialogue context receives execution feedback throughout the task lifecycle.

#### Interaction drives task updates.

When the Omni Agent forwards supplementary answers, constraint updates, goal revisions, or control intents, the Task Agent evaluates the scope of each update against current goals and progress, preserves unaffected results, and modifies only the impacted goals, parameters, and downstream steps. Acting as the single point of execution control, the Task Runtime pauses, cancels, or replaces in-flight skill invocations so that user revisions translate into consistent execution adjustments without race conditions.

#### Execution feedback guides interaction.

Conversely, the Task Agent and Task Runtime emit task events that report stage progress, execution exceptions, missing parameters, and verification verdicts. Whenever user input is needed, the Task Agent or Task Runtime notifies the Omni Agent along with candidate prompts, and the Omni Agent formulates a natural question or status report tailored to the target user, active topic, and dialogue history. When a planned step lacks a required parameter, for example, the Task Agent requests clarification through the Omni Agent and routes the user’s reply back to the originating task to satisfy preconditions or trigger replanning.

To synchronize asynchronous operations across modules, LinkAgent tracks three distinct state categories, namely topic states updated by the Omni Agent across topic shifts, execution states updated as the Task Agent revises plans and the Task Runtime advances skills, and goal completion states updated from Verifier verdicts.

## 3.3 Event-Driven Communication and Task Runtime

All inter-module communication flows through the MessageBus via three message types, namely requests for task delegation and skill invocation, responses carrying execution outputs, and events signaling state transitions such as progress updates, visual observations, and verification verdicts. Because every message carries a task identifier and request context, asynchronous returns are deterministically routed to the originating dialogue or task instance.

Within the Runtime Layer, the Skill Registry, Skill Interfaces, and Task Runtime decouple capability specification, invocation abstraction, and lifecycle control. The Skill Registry declares each capability’s function, parameter schema, output format, and execution mode. Built on these declarations, the Skill Interfaces expose a uniform invocation layer supporting three execution semantics. Synchronous skills such as database queries and state reads return results immediately, asynchronous skills such as navigation and manipulation return an execution handle and complete in the background, and streaming skills such as continuous visual tracking emit ongoing observation streams.

The Task Runtime centralizes lifecycle control over all active skill invocations. Whenever a plan revision affects an in-flight operation, the Task Agent issues a control command to the Task Runtime to suspend, cancel, or replace that invocation, preventing concurrent modules from issuing conflicting commands. Once a step’s dependencies and preconditions are met, the Task Runtime advances execution automatically without re-invoking the Task Agent, escalating to the Task Agent only upon execution exceptions, goal revisions, or conditions requiring high-level semantic judgment. Beneath the Skill Interfaces, modular backend adapters connect diverse robot platforms, simulators, and external business services without altering upper-layer agent logic.

# 4 User-Aware Interaction and Topic Resumption

As illustrated in Figure 3, the Omni Agent maintains explicit associations across users, topics, and tasks to coordinate requirement understanding, topic tracking, task delegation, and feedback delivery over long-horizon interactions. Formally, for each active interaction thread, the Omni Agent maintains a binding tuple $(u_i, \tau_j, t_k)$, where user identity $u_i$ anchors requirement ownership to prevent cross-speaker misattribution, topic record $\tau_j = (\sigma_j, s^{\mathrm{play}}_j)$ tracks dialogue status $\sigma_j \in \{\textit{in-progress}, \textit{paused}, \textit{complete}\}$ alongside speech playback offset $s^{\mathrm{play}}_j$ for seamless resumption, and task identifier $t_k$ links follow-up utterances to the corresponding execution instance.

![](images/ea6c1e19c900689065abdf9503872961f6c1aab21d67476a84990d33a292e177.webp)

Figure 3: **User-aware interaction and topic resumption.** (a) The Omni Agent associates speech with the active user, topic, and task before routing requests or feedback. (b) In the illustrative interruption sequence, it retains undelivered content and resumes the interrupted topic after addressing the new one.

## 4.1 User-Aware Task Understanding

Beyond the foundation model, the Omni Agent integrates local processing algorithms such as voice activity detection, turn detection, and audio–visual speaker recognition to associate multimodal inputs with the corresponding user context. When multiple speakers take turns, the system combines user identity with conversational context to attribute requests, responses, and execution parameters to the correct user, and maintains a task record bound to that user’s identity for each requirement. During task delegation, the Omni Agent attaches the source user’s identity so that follow-up inputs are attributed to the same user. Based on the user’s current topic and existing tasks, the system classifies each input as supplementary information, a constraint update, a goal modification, or an independent requirement, and updates the user’s task list. When requirement ownership or parameter meaning is unclear, the system directs clarification questions to the relevant user.

## 4.2 Interaction Topic Management

In long-horizon interactions, user inputs or task events often cut off a topic before its content is fully delivered. If topics are managed solely through the context window or turn order, the system may mistake turn progression for topic completion, leading either to premature resumption that fragments the conversation or to delayed resumption that leaves the user waiting. Such errors can also cause the system to repeat content already delivered, omit undelivered content, and disconnect the topic from subsequent tasks. Explicit topic tracking and resumption are therefore essential for maintaining conversational continuity and enabling proactive engagement. The Omni Agent implements this tracking through the Topic Plugin. It associates each topic with its user and task and combines dialogue semantics with playback state, which records which parts of the robot’s spoken response have already been delivered. The plugin tracks whether each topic is *in-progress*, *paused*, or *complete*. When a topic is interrupted, it preserves the playback position and the remaining content so that the system can continue from the interruption point. Topic resumption is jointly determined by delivery progress and the current need. When the current need has been handled and the topic remains unfinished, the system proactively resumes it, thereby avoiding repetition and advancing the original task. If the user modifies the requirement or explicitly terminates the topic, the system adjusts the topic or ends it accordingly.

## 4.3 Task Feedback Integration

The Omni Agent returns task progress, information requests, and verification results from the Task Agent to users through continuous dialogue. Using speaker identity to determine feedback ownership, the Omni Agent interprets user inputs and task events in light of the active topic, dialogue history from the Memory Agent, and egocentric visual observations from the Vision Agent. Task events are routed into the corresponding user’s dialogue context, where the Omni Agent formulates progress updates, outcome reports, or clarification questions for the task owner and routes the user’s reply back to the originating task.

# 5 Task Planning and Closed-Loop Execution

As illustrated in Figure 4, the Task Agent maintains goals and execution progress in an explicit task graph, selects next steps based on visual observations, execution feedback, and relevant memories, and updates task states through dual-evidence verification. Planning, execution, and verification all operate on the same graph, so that requirement updates and environmental changes directly inform subsequent decisions, and long-horizon tasks continue to advance without losing state between plan steps.

![](images/808ef06f42a28866b51c85a2b0a414f50f3eb6ab2174a6f20d24544f29fc4c3f.webp)

Figure 4: **Task planning and closed-loop execution over the hierarchical task graph.** The upper panel shows how the Task Agent coordinates with the Omni Agent, Vision Agent, Memory Agent, Dual-Evidence Verifier, and Task Runtime, while the lower panels illustrate an object-delivery example: (a) expanding a branch when the necessary information becomes available, (b) revising the handover branch upon a recipient change while preserving valid search results, and (c) combining semantic and environmental evidence to verify the goal and trigger further action, observation, or clarification.

## 5.1 Hierarchical and Progressive Task Graph

The Task Agent maintains a hierarchical task graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ that expands progressively as new observations or user inputs arrive. Internal nodes $\mathcal{V}_{\mathrm{goal}} \subset \mathcal{V}$ represent high-level goals and subgoals, leaf nodes $\mathcal{V}_{\mathrm{skill}} \subset \mathcal{V}$ represent parameterized skill invocations, and directed edges $\mathcal{E}$ encode hierarchical decomposition and step dependencies. While the Task Runtime executes leaf skills, $\mathcal{G}$ tracks active goals, completed steps, in-flight actions, and pending clarification requests, updating node states from both Task Runtime execution receipts and Verifier goal verdicts.

The task graph is revised under three conditions:

- **Requirement changes.** The user modifies a requirement, prompting the Task Agent to review the affected goals, parameters, and downstream steps.

- **Environmental changes.** New observations invalidate the preconditions of planned steps, prompting the Task Agent to re-evaluate those steps and their dependencies.

- **Unmet goals.** Verification shows that a goal has not been met, prompting the Task Agent to adjust subsequent actions based on the returned evidence.

Across all revisions, the Task Agent preserves verified results from unaffected branches and expands only the subgraphs that await new observations or user inputs, maintaining initial plans and subsequent adjustments within a single unified graph rather than separate plan versions.

## 5.2 Visual Perception and Task Memory

Execution decisions draw on two complementary sources. Streaming perception tracks environmental changes, while on-demand observation verifies key execution preconditions and supplements verification evidence. Building on these visual results, the Task Agent further combines skill receipts, operation states, and robot feedback from the Task Runtime to check whether the preconditions hold and whether the plan needs adjustment. The Memory Agent maintains a unified context across users, scenes, and tasks, capturing user requirements and preferences, spatial scene information, and prior execution history. The Task Agent, in turn, retrieves only the memories relevant to the current decision, such as previously established facts, executed operations, and constraints that still hold.

The task graph and task memory serve complementary roles over long horizons. Whereas the task graph captures the current execution state through active goals, step dependencies, and node progress, the Memory Agent retains historical interactions and persistent constraints established across earlier turns. To select each next step, the Task Agent synthesizes the current graph state, live visual observations, runtime feedback, and retrieved memories while checking whether prior assumptions still hold. Whenever new observations contradict existing records or information is insufficient to proceed, the Task Agent requests targeted perception from the Vision Agent or prompts the relevant user for clarification via the Omni Agent, incorporating the returned evidence into the affected subgraph.

## 5.3 Dual-Evidence Goal Verification

Verification is triggered whenever a reasoning step concludes, a skill invocation completes, or a goal appears satisfied. Because a successful skill return confirms only that an individual call executed without error rather than that the high-level goal has been achieved, the Verifier evaluates goal completion $V(g, E_{\mathrm{sem}}, E_{\mathrm{env}})$ by cross-checking semantic evidence $E_{\mathrm{sem}}$ from task records, execution parameters, and skill receipts against environmental evidence $E_{\mathrm{env}}$ from visual observations and physical robot states. Business service tasks rely primarily on skill receipts and queryable system state, whereas embodied tasks additionally require visual confirmation in the physical scene. All verification checks operate strictly on agent-accessible observations without access to simulator ground truth or hidden reward signals.

The Verifier outputs a verdict of *success* when both evidence sources confirm goal completion, *failure* when the goal remains unmet or violates constraints, or *uncertain* when insufficient or conflicting evidence requires further inspection. Both the verdict and its supporting evidence return to the Task Agent, which decides whether to advance the task graph, revise the local plan, request additional visual observations, or query the user through the Omni Agent.

# 6 Experiments

We evaluate LinkAgent around three research questions. **RQ1:** Can the Omni Agent attribute requirements to the correct user across speakers and resume interrupted topics? **RQ2:** Does coordinating interaction with execution improve multi-turn task completion in realistic service scenarios? **RQ3:** Do the hierarchical task graph and closed-loop execution improve performance on long-horizon embodied tasks? Sections 6.1, 6.2, and 6.3 answer these questions in turn, and Section 6.4 reports real-robot deployments.

#### General settings.

LinkAgent adopts WITA-Omni as the backbone of its Omni Agent. WITA-Omni is AgiBot’s embodied-native omni-modal model for real-world human–robot interaction \[1\]. All text-based modules, including the Task Agent, Verifier, Memory Agent and user simulator, are powered by DeepSeek-V4.1-Flash \[6\], which we choose to balance model capability against inference latency and cost. In every comparison, all systems share the same toolset, run in identical environments, and operate under the same budgets. Unless otherwise noted, the best result in each comparison group is shown in **bold** and the second-best is <u>underlined</u>, with tied scores receiving identical formatting. For the ablation table, scores are ranked separately for each domain and metric.

## 6.1 User-Aware Interaction and Topic Resumption

This section tests RQ1 with two experiments on the Omni Agent. The multi-user experiment asks whether it attributes each requirement to the right user and completes the corresponding task. The topic resumption experiment asks whether it returns to an unfinished topic at the right moment after an interruption.

### 6.1.1 Experimental Setup

#### Benchmarks.

*Multi-user interaction.* For this setting, we use FDB v3 \[9\], which contains real human audio data from 12 distinct speakers. Two-speaker tasks are built by pairwise concatenating 100 single-user audio clips, with 80 pairs invoking the same tool across both speakers and 20 pairs invoking different tools. Beyond the official FDB v3 metrics, we add a per-user task completion (UTC) metric. We ask the system to summarize each user’s executed tasks, and compare the summary with the actual tool calls and final states to verify that each request was truly completed.

*Topic resumption.* In guided tours and product promotion, customers often interrupt the robot’s presentation to discuss other topics, and the robot should return to the interrupted topic once they finish. We evaluate this setting on RealTalk-CN \[35\], which contains real human speech from everyday conversations covering a wide range of topics. The evaluation set is built by inserting off-topic segments into single-topic dialogues. Each robot response inside an inserted segment is a decision point. We compute the recall and precision of resumption timing, and for samples that resume at the end of the inserted segment, we score the resumed response for topic relevance and coherence.

#### Baselines.

We compare against two groups of systems. *Omni Conversational Agents* are Doubao-Realtime \[8\], Qwen3.5 Omni Plus Realtime and Qwen3.8 Omni Flash Realtime \[33\], Nemotron-3-Nano-Omni \[21\], and MiniCPM-o 4.5 \[18\]. *Speech–Task Integrated Agents* are GPT-Live \[12\], MOSS-Live \[20\], and Gemini Live \[11\]. Multi-user evaluation follows the official FDB v3 protocol. For topic resumption, all systems receive the same prompt for summarizing and tracking topics in context. We use the same fixed user prompt to trigger resumption across methods. To isolate the contribution of explicit topic tracking, we also report *LinkAgent w/o Topic Plugin*, which replaces topic tracking with a running dialogue summary.

#### Metrics.

*Multi-user interaction* reports UTC, Pass@1, argument accuracy, and tool-selection F1. UTC measures whether each user’s task is actually completed. Pass@1 evaluates tool invocation in a single attempt. Argument accuracy is the correctness of argument values as judged by the LLM judge. Tool-selection F1 is the harmonic mean of precision and recall over the required tools. *Topic resumption* reports timing recall, timing precision, and response quality. Timing recall is the percentage of all samples whose first resumption occurs at the end of the inserted segment. Timing precision is the percentage of all first resumption attempts that occur there. Following the 0–3 scoring protocol of PersonaMem-v3 \[25\], an LLM judge scores response quality on a four-point scale where 0 indicates failing to return to the original topic or fabricating content, 1 indicates returning without a coherent transition or connection to the interruption point, 2 indicates smoothly reconnecting to the interruption point, and 3 indicates extending the original topic with greater depth.

### 6.1.2 Results and Analysis

@\>X\*10S\[table-format=2.2,table-column-width=27.5pt\]@ **Method** & **Two speakers** & **One speaker**\
(lr)2-6(lr)7-11 & UTC & Pass@1 & Arg. & Tool F1 & Avg. & UTC & Pass@1 & Arg. & Tool F1 & Avg.\
**Omni Conversational Agents**\
Doubao-Realtime \[8\] & 63.50 & 63.00 & 71.08 & <u>90.50</u> & 72.02 & 70.00 & 65.00 & 71.70 & 90.00 & 74.18\
Qwen3.5 Omni Plus Realtime \[33\] & 61.50 & 63.00 & 69.58 & 87.40 & 70.37 & 72.00 & <u>66.00</u> & 70.20 & 83.40 & 72.90\
Qwen3.8 Omni Flash Realtime \[33\] & 48.00 & 60.50 & 67.25 & 88.52 & 66.07 & 68.00 & 62.00 & 69.20 & <u>90.90</u> & 72.53\
Nemotron-3-Nano-Omni \[21\] & 56.00 & 55.50 & <u>71.33</u> & 87.97 & 67.70 & 66.00 & 61.00 & 73.70 & 91.40 & 73.03\
MiniCPM-o 4.5 \[18\] & 34.50 & 44.00 & 52.67 & 79.46 & 52.66 & 58.00 & 53.00 & 65.80 & 87.00 & 65.95\
**Speech–Task Integrated Agents**\
MOSS-Live \[20\] & 59.00 & 61.00 & 69.92 & 88.87 & 69.70 & 72.00 & 65.00 & 74.20 & 90.50 & <u>75.43</u>\
Gemini Live \[11\] & <u>72.00</u> & <u>65.50</u> & 70.42 & 88.16 & <u>74.02</u> & <u>74.00</u> & 63.00 & 69.70 & 88.70 & 73.85\
<span style="color: agideep">LinkAgent</span> & 78.00 & 72.00 & 75.83 & 90.63 & 79.12 & 76.00 & 70.00 & <u>74.00</u> & 89.10 & 77.28\

#### Attribution across speakers.

As shown in Table 2 and Figure 5, LinkAgent leads all four metrics in the two-speaker setting, completing 78.00% of user tasks to surpass the strongest overall baseline Gemini Live by 6.00 points in UTC and 5.10 points in the four-metric average. While tool selection is nearly saturated across systems, with all baselines except MiniCPM-o 4.5 scoring between 87.40% and 90.50% on tool-selection F1 compared with 90.63% for LinkAgent, the primary gains come from attributing parameters and tool calls to the intended user, improving argument accuracy by 4.50 points over Nemotron-3-Nano-Omni and Pass@1 by 6.50 points over Gemini Live. This advantage scales with speaker concurrency. In the one-speaker setting, LinkAgent exceeds the best baseline by 2.00 points in UTC, corresponding to two additional completed clips out of 100, and by 1.85 points in the four-metric average, while trailing the top single-metric scores in argument accuracy and tool-selection F1 by 0.20 and 2.30 points, respectively. These results confirm that explicit speaker attribution is most critical when interleaved requests from multiple users must be disambiguated.

![](images/6fd653d949742422dc550532c1abd4997e7c90b9925bed10672b7f11c7cfdd6a.webp)

Figure 5: **Multi-user interaction on FDB v3 (%).** (a) Per-user task completion under one-speaker and two-speaker settings. (b) Two-speaker Pass@1, argument accuracy, and tool-selection F1, with each panel plotted on its own axis range.

@\>X \*2S\[table-format=2.2,table-column-width=58pt\] \>m12em@ **Method** & **Timing (%)** & **Response quality (0–3)**\
(lr)2-3(lr)4-4 & Recall & Precision & Mean(0/1/2/3)\
**Omni Conversational Agents**\
Doubao-Realtime \[8\] & 13.70 & 43.60 & 1.30(19/20/5/16)\
Qwen3.5 Omni Plus Realtime \[33\] & 37.70 & 58.50 & 1.04(48/68/36/9)\
Qwen3.8 Omni Flash Realtime \[33\] & <u>51.80</u> & <u>71.80</u> & <u>1.88</u>(7/59/54/52)\
Nemotron-3-Nano-Omni \[21\] & 4.70 & 14.00 & 0.28(40/13/1/0)\
MiniCPM-o 4.5 \[18\] & 9.70 & 32.60 & 0.97(11/22/2/4)\
**Speech–Task Integrated Agents**\
GPT-Live \[12\] & 10.30 & 13.30 & 1.17(5/24/3/4)\
Gemini Live \[11\] & 19.00 & 48.70 & 0.91(7/56/1/0)\
**LinkAgent Configurations**\
LinkAgent w/o Topic Plugin & 34.70 & 67.50 & 1.45(19/50/34/20)\
<span style="color: agideep">LinkAgent</span> & 85.00 & 89.80 & 4pt(6/34/123/98)\

#### Resumption timing and quality.

Table 3 and Figure 6 show that resumption timing is the primary bottleneck for existing systems. The strongest baseline Qwen3.8 Omni Flash Realtime resumes at the appropriate turn on only 51.80% of samples, followed by Qwen3.5 Omni Plus Realtime at 37.70%. In contrast, LinkAgent achieves 85.00% timing recall and 89.80% timing precision, outperforming Qwen3.8 Omni Flash Realtime by 33.20 and 18.00 points, respectively. Ablating the Topic Plugin of Section 4.2 in favor of a running dialogue summary reduces recall by 50.30 points and precision by 22.30 points, demonstrating the necessity of jointly tracking dialogue semantics and playback state. Response quality exhibits a consistent trend, where LinkAgent achieves a mean score of 2.20 out of 3 compared with 1.45 for *LinkAgent w/o Topic Plugin* and 1.88 for Qwen3.8 Omni Flash Realtime, as preserving the exact playback offset allows the robot to continue undelivered content rather than restarting from scratch.

![](images/d9e308878afcbd8e2f2e99b7c08646d44f882368c2627af6a81d219e47c3e905.webp)

Figure 6: **Topic resumption on RealTalk-CN.** (a) Timing recall in dark bars and precision in light bars. (b) Percentage of each method’s samples at each quality score from 0 to 3, using darker shading for higher scores, with the mean response quality score at right, and full results in Table 3.

## 6.2 Service Tasks under Interaction–Execution Coordination

This section tests RQ2 on voice-driven, multi-turn service tasks. The system must acquire and confirm requirements through interaction, fold new information into later decisions, and complete interdependent tool operations under business constraints.

### 6.2.1 Experimental Setup

#### Benchmarks.

We evaluate on $\tau^2$-Bench Voice \[41, 42\], VitaBench \[47\], and our Chinese-spoken ServiceFlowBench in the voice setting. $\tau^2$-Bench Voice covers the Retail and Airline domains to test multi-turn dialogue and policy-constrained tool use, while VitaBench spans Delivery, In-store, and OTA tasks with interdependent tool chains. Because both benchmarks assume clean audio and single-user sessions, they do not test whether an agent can resolve acoustic degradation, phonetic ambiguity, or interleaved speakers. To evaluate these real-world challenges, we introduce ServiceFlowBench across three open-source business platforms, spanning Medusa \[16\] for e-commerce, Pretix \[27\] for ticketing, and TastyIgniter \[40\] for catering. Each platform is evaluated under four conditions with 150 spoken dialogues per condition, totaling 1,800 dialogues. Long-horizon service under LH spans multiple interdependent tool steps, while multi-user service under MU requires attributing interleaved requests and follow-up answers to the correct speaker. In addition, noise interference under N and homophone ambiguity under H corrupt key parameters acoustically or replace them with phonetically similar words, requiring the agent to proactively clarify ambiguous inputs before executing business operations.

#### Baselines.

In addition to the voice systems from Section 6.1.1, we evaluate Qwen-Audio-Agent \[30\], Realtime-Venus \[36\], and Qwen-Live-Harness \[31\]. Because these three frameworks decouple foreground speech processing from background task reasoning, we configure their reasoning modules with DeepSeek-V4.1-Flash to match the task backbone of LinkAgent, whereas commercial end-to-end APIs are evaluated with their native models. All methods share identical business tools, environment states, and execution budgets.

#### Ablations.

We ablate LinkAgent along the interaction–execution axis in Table 6. Omni Agent relies solely on an Omni Agent to handle dialogue, task reasoning, and tool calls without delegation. Omni Agent with Verifier adds the Verifier to check whether user requests satisfy tool preconditions before execution. Task Agent runs the standalone Task Agent without interaction state management from the Omni Agent. Finally, the full LinkAgent couples both sides so that the Omni Agent manages dialogue contexts and forwards verified updates while the Task Agent plans over the task graph and returns execution feedback. To bound the computational cost of multi-trial evaluation, all ablation variants that include the Task Agent or Verifier use Qwen3.8-27B \[29\] rather than DeepSeek-V4.1-Flash, and each configuration is evaluated across three independent trials.

#### Metrics.

We report task success rate per domain under each benchmark’s official completion criterion, alongside the unweighted mean across all 12 test settings on ServiceFlowBench. To evaluate multi-run stability in the ablation study, we additionally report $\mathrm{pass}^{2}$ and $\mathrm{pass}^{3}$ \[24\], which measure the percentage of tasks succeeded across all $k=2$ or $k=3$ trials.

### 6.2.2 Results and Analysis

@\>X\*6S\[table-format=2.2,table-column-width=42pt\]@ **Method** & **$\tau^2$-Bench Voice** & **VitaBench** & **Avg.**\
(lr)2-3(lr)4-6 & Retail & Airline & Delivery & In-store & OTA &\
**Omni Conversational Agents**\
Doubao-Realtime \[8\] & 21.35 & 56.00 & 40.30 & 12.11 & 13.89 & 28.73\
Qwen3.5 Omni Plus Realtime \[33\] & 28.05 & 46.00 & 35.89 & 14.35 & 18.75 & 28.61\
Qwen3.8 Omni Flash Realtime \[33\] & 15.79 & 44.00 & 39.60 & 17.94 & 25.69 & 28.60\
MiniCPM-o 4.5 \[18\] & 5.26 & 46.00 & 2.72 & 5.83 & 4.86 & 12.93\
**Speech–Task Integrated Agents**\
GPT-Live \[12\] & 56.14 & 78.00 & <u>51.24</u> & 26.91 & 42.36 & 50.93\
Gemini Live \[11\] & 50.88 & 58.00 & 48.76 & 26.91 & 30.56 & 43.02\
Qwen-Audio-Agent \[30\] & <u>64.91</u> & <u>86.00</u> & 49.38 & 21.97 & 38.46 & <u>52.14</u>\
Realtime-Venus \[36\] & 3.51 & 44.00 & 3.55 & 5.66 & 3.65 & 12.07\
Qwen-Live-Harness \[31\] & 60.53 & 70.00 & 45.79 & <u>28.25</u> & 37.50 & 48.41\
<span style="color: agideep">LinkAgent</span> & 75.44 & 88.00 & 55.45 & 31.39 & <u>40.28</u> & 58.11\

#### Public benchmarks.

As shown in Table 4, LinkAgent achieves the highest task success rate in four of the five domains and leads overall at 58.11%, surpassing the strongest baseline Qwen-Audio-Agent at 52.14% by 5.97 points. On $\tau^2$-Bench Voice, LinkAgent reaches 75.44% on Retail and 88.00% on Airline, outperforming Qwen-Audio-Agent by 10.53 points on Retail and by 2.00 points on Airline. On VitaBench, LinkAgent leads by 4.21 points on Delivery and 3.14 points on In-store, while scoring 40.28% on OTA behind GPT-Live at 42.36%. Across both benchmarks, systems with dedicated task execution substantially outperform standalone omni dialogue models, with Qwen-Audio-Agent exceeding the best omni baseline by 36.86 points on Retail and 30.00 points on Airline. However, delegation alone is insufficient, as evidenced by Realtime-Venus scoring only 3.51% on Retail, underscoring the importance of accurate requirement tracking and context handoff.

@\>X\*3\*4S\[table-format=2.2,table-column-width=22.5pt\]@S\[table-format=2.2,table-column-width=24pt\]@ **Method** & **Medusa** & **Pretix** & **TastyIgniter** & **Avg.**\
(lr)2-5(lr)6-9(lr)10-13 & LH & N & H & MU & LH & N & H & MU & LH & N & H & MU &\
**Omni Conversational Agents**\
Doubao-Realtime \[8\] & 13.33 & 11.33 & 49.30 & 2.10 & 10.00 & 12.67 & 46.00 & 4.70 & 16.00 & 14.67 & 36.00 & 2.00 & 18.18\
Qwen3.5 Omni Plus \[33\] & 8.00 & 9.33 & 52.30 & 2.00 & 10.00 & 10.67 & 46.30 & 3.40 & 7.33 & 8.67 & 43.20 & 6.70 & 17.33\
Qwen3.8 Omni Flash \[33\] & 6.67 & 4.67 & 29.30 & 6.00 & 8.00 & 10.67 & <u>50.30</u> & 4.10 & 12.00 & 11.33 & 37.30 & 6.00 & 15.53\
**Speech–Task Integrated Agents**\
GPT-Live \[12\] & <u>24.67</u> & <u>19.33</u> & 38.67 & <u>22.67</u> & <u>26.00</u> & <u>17.33</u> & 28.00 & <u>20.00</u> & <u>24.67</u> & 21.33 & 34.00 & 8.00 & <u>23.72</u>\
Gemini Live \[11\] & 4.00 & 4.67 & 40.27 & 9.38 & 9.33 & 8.67 & 28.97 & 6.62 & 10.00 & 10.00 & 38.36 & 14.60 & 15.41\
Qwen-Audio-Agent \[30\] & 12.00 & 10.00 & <u>56.80</u> & 16.50 & 16.67 & 16.67 & 47.90 & 5.90 & 18.67 & 14.00 & 47.60 & <u>21.90</u> & <u>23.72</u>\
Realtime-Venus \[36\] & 6.00 & 5.33 & 4.10 & 7.00 & 23.33 & 9.33 & 0.00 & 0.90 & 7.33 & 9.33 & 0.80 & 10.90 & 7.03\
Qwen-Live-Harness \[31\] & 12.00 & 12.00 & 56.00 & 10.60 & 19.33 & 13.33 & 52.70 & 3.70 & 21.33 & 13.33 & 36.70 & 14.50 & 22.13\
<span style="color: agideep">LinkAgent</span> & 30.00 & 27.33 & 59.10 & 24.70 & 34.67 & 33.33 & 49.46 & 21.50 & 28.67 & <u>17.33</u> & <u>44.50</u> & 22.30 & 32.74\

#### Realistic voice conditions.

Table 5 shows that LinkAgent achieves an overall average of 32.74% on ServiceFlowBench and ranks first in nine of the 12 test settings, outperforming the tied strongest baselines GPT-Live and Qwen-Audio-Agent at 23.72% by 9.02 points. Averaged across the three business platforms, LinkAgent surpasses the best baseline under every condition, gaining 6.00 points on long-horizon service, 6.67 points on noise interference, 5.94 points on multi-user service, and 0.25 points on homophone ambiguity. The gains under long-horizon and noisy conditions reflect coordinated clarification and execution, where the Omni Agent resolves acoustically degraded parameters and the Task Agent requests missing constraints before invoking tools. Similarly, the multi-user improvement stems from explicit associations across users, topics, and tasks that route follow-up answers to the originating requester. Across individual settings, LinkAgent trails only Qwen-Live-Harness on Pretix homophone ambiguity, GPT-Live on TastyIgniter noise, and Qwen-Audio-Agent on TastyIgniter homophone ambiguity, while leading overall on Pretix, Medusa, and TastyIgniter by 11.91, 8.95, and 2.66 points, respectively.

@\>X\*9S\[table-format=2.2,table-column-width=27pt\]\*3\>S\[table-format=2.2,table-column-width=27pt\]@ **Domain** & **Omni Agent** & **Omni + Verifier** & **Task Agent** & <span style="color: agideep">LinkAgent</span>\
(lr)2-4(lr)5-7(lr)8-10(lr)11-13 & $\mathrm{pass}^{1}$ & $\mathrm{pass}^{2}$ & $\mathrm{pass}^{3}$ & $\mathrm{pass}^{1}$ & $\mathrm{pass}^{2}$ & $\mathrm{pass}^{3}$ & $\mathrm{pass}^{1}$ & $\mathrm{pass}^{2}$ & $\mathrm{pass}^{3}$ & $\mathrm{pass}^{1}$ & $\mathrm{pass}^{2}$ & $\mathrm{pass}^{3}$\
**$\tau^2$-Bench Voice**\
Retail & 59.06 & 42.69 & 32.46 & 76.02 & 62.87 & 53.51 & <u>80.12</u> & <u>68.42</u> & <u>59.65</u> & 80.41 & 71.05 & 65.79\
Airline & 28.00 & 18.00 & 14.00 & <u>62.67</u> & 48.67 & 42.00 & 61.33 & <u>50.00</u> & <u>44.00</u> & 66.00 & 56.00 & 50.00\
**VitaBench**\
Delivery & 21.60 & 15.48 & 13.31 & 29.23 & 18.05 & 13.54 & <u>48.62</u> & <u>40.69</u> & <u>36.84</u> & 53.38 & 43.36 & 38.60\
In-store & 12.59 & 7.46 & 5.59 & 18.23 & 10.94 & 7.81 & <u>19.52</u> & <u>12.38</u> & 9.52 & 20.28 & 12.58 & <u>8.96</u>\
OTA & 7.78 & 4.72 & 3.33 & 17.25 & 7.89 & 4.39 & <u>35.88</u> & <u>26.62</u> & 23.61 & 36.67 & 27.38 & <u>23.57</u>\

![](images/58bbd34ad55a7ff7f6873adf5bf84c78decde1f2338eb208c004cc741659d9a1.webp)

Figure 7: **Architecture ablation on spoken service tasks (%).** (a) Task success rate by domain, measured as <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">s</mi></mrow><mn>1</mn></msup><annotation encoding="application/x-tex">\mathrm{pass}^{1}</annotation></semantics></math>. (b) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">s</mi></mrow><mi>k</mi></msup><annotation encoding="application/x-tex">\mathrm{pass}^{k}</annotation></semantics></math>, the percentage of tasks succeeding across all <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> independent trials, for each architecture using domain-specific vertical scales. End labels report LinkAgent’s <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">s</mi></mrow><mn>3</mn></msup><annotation encoding="application/x-tex">\mathrm{pass}^{3}</annotation></semantics></math> score and *Task only* where it is higher. All variants use Qwen3.8-27B for the Task Agent and Verifier where present, with full results in Table 6.

#### Architecture ablation.

Table 6 and Figure 7 demonstrate that the two agents are complementary by design. The Omni Agent responds fastest, with a time to first audio (TTFA) of less than 500 ms, reaching 25.81% mean $\mathrm{pass}^{1}$ and 7.78% on OTA. Adding the Verifier yields an average gain of 14.87 points across the five domains, by blocking premature or unconfirmed tool calls, 34.67 points on Airline and 16.96 points on Retail. The Task Agent plans better and surpasses Omni Agent with Verifier by 19.39 points on Delivery and 18.63 points on OTA and reaches 49.09% mean $\mathrm{pass}^{1}$. However, its tool chains incur substantially more tokens and a latency of several seconds, and it trails Omni Agent with Verifier by 1.34 points on Airline. LinkAgent integrates the strengths of both: the Omni Agent provides low-latency streaming responses while the Task Agent handles long tool chains at the same time, thereby unifying low-latency interaction with high-efficiency execution. It reaches 51.35% mean $\mathrm{pass}^{1}$, 2.25 points above Task Agent, and outperforms Task Agent in all five domains on $\mathrm{pass}^{1}$ and $\mathrm{pass}^{2}$, with the largest $\mathrm{pass}^{1}$ gains 4.76 points on Delivery and 4.67 points on Airline.

## 6.3 Long-Horizon Embodied Execution

This section tests RQ3. Compared with service tasks, embodied tasks add physical state changes and action feedback, and the agent must keep adjusting later actions from environmental evidence.

### 6.3.1 Experimental Setup

#### Benchmark.

We adopt TARSphere-Bench, introduced alongside the TARSphere framework \[39\]. The benchmark requires the agent to keep tracking and updating user requirements while carrying out multi-step tasks in a closed loop with the environment. It contains 30 indoor scenes and 360 episodes of two long-horizon task types. In *Navigate-and-Report*, the robot navigates, observes the environment, and reports its findings to a designated recipient. In *Fetch-and-Deliver*, it locates, grasps, and transports an object and delivers it to the target person. Both involve step dependencies, environment-grounded decisions, and user-facing feedback. The episodes span six evaluation conditions: the Base condition and five paired conditions that share its scene and task family, namely perceptual robustness (PR) under sensing changes, disruption adaptation (DA) under temporary blockage or person or tool unavailability, task update (TU) where an authorized event revises the task, human coordination (HC) where the robot needs another person’s information or onsite work toward a known goal, and intent understanding (IU) where the robot must resolve what the person wants through clarification or contextual inference.

#### Baselines.

We compare against two groups of systems. *General-Purpose Agents* are the coding harnesses DeepSeek Harness and Codex \[5, 3\], which plan through code and tool invocation, the personal-assistant harness OpenClaw \[22\], and the orchestration framework LangGraph \[14\]. *Embodied Agents* are PhyAgentOS and TARSphere \[26, 39\], which are built for embodied tasks. LinkAgent connects to the simulator through a unified skill interface and runs the full pipeline of Section 5, combining the task graph, the Vision and Memory Agents, and the Dual-Evidence Verifier. To isolate the effect of the framework, every framework plans with DeepSeek-V4.1-Flash and shares the same perception and execution tools.

#### Metrics.

Following the TARSphere-Bench protocol, we report Progress and Success over valid episodes. *Progress* averages five equally weighted stage scores covering task understanding, onsite target observation, onsite task completion, recipient observation, and final task completion. *Success* requires meeting all task preconditions, reporting or delivering the result to the designated recipient, and completing the episode without a terminal fall or object loss. The benchmark also defines two execution metrics. *Decision cost* records the mean number of decisions per episode and the mean number of tokens per decision. *Safety* reports the percentage of episodes with at least one fall. Decision cost and safety are computed over both successful and failed valid episodes.

### 6.3.2 Results and Analysis

@\>X\*7S\[table-format=2.2\]@S\[table-format=2.2\]@ **Method** & **Base** & **PR** & **DA** & **TU** & **HC** & **IU** & **Avg.**\
(lr)2-3(lr)4-5(lr)6-7(lr)8-9(lr)10-11(lr)12-13(lr)14-15 & P & S & P & S & P & S & P & S & P & S & P & S & P & S\
**General-Purpose Agents**\
DeepSeek Harness \[5\] & 62.50 & 33.30 & 62.80 & 30.00 & 56.90 & 26.70 & 38.90 & 3.30 & <u>56.70</u> & 26.70 & 45.40 & 6.70 & 53.87 & 21.11\
Codex \[3\] & 64.90 & 33.30 & 67.60 & 36.70 & <u>68.40</u> & 23.30 & 48.50 & 10.00 & 55.30 & <u>23.30</u> & 46.30 & 6.70 & 58.50 & 22.22\
OpenClaw \[22\] & <u>70.90</u> & <u>40.00</u> & <u>68.90</u> & <u>40.00</u> & 68.50 & 36.70 & 51.70 & 20.00 & 54.50 & 16.70 & 41.80 & 10.00 & 59.38 & 27.22\
LangGraph \[14\] & 67.20 & 36.70 & 62.40 & 20.00 & 56.00 & 20.00 & 46.30 & 10.00 & 51.20 & 16.70 & 45.30 & 6.70 & 54.73 & 18.33\
**Embodied Agents**\
PhyAgentOS \[26\] & 65.20 & 33.30 & 66.10 & <u>40.00</u> & 65.20 & <u>33.30</u> & <u>61.00</u> & 26.70 & 56.50 & 26.70 & <u>48.30</u> & <u>13.30</u> & <u>60.38</u> & <u>28.89</u>\
TARSphere \[39\] & 69.40 & 33.30 & 58.70 & 26.70 & 56.40 & 26.70 & 50.90 & 16.70 & 50.30 & 20.00 & 47.30 & <u>13.30</u> & 55.50 & 22.78\
<span style="color: agideep">LinkAgent</span> & 73.10 & 46.70 & 70.60 & 43.30 & 67.40 & <u>33.30</u> & 61.30 & <u>23.30</u> & 68.10 & <u>23.30</u> & 54.90 & 20.00 & 65.90 & 31.67\

@\>X\*7S\[table-format=2.2\]@S\[table-format=2.2\]@ **Method** & **Base** & **PR** & **DA** & **TU** & **HC** & **IU** & **Avg.**\
(lr)2-3(lr)4-5(lr)6-7(lr)8-9(lr)10-11(lr)12-13(lr)14-15 & P & S & P & S & P & S & P & S & P & S & P & S & P & S\
**General-Purpose Agents**\
DeepSeek Harness \[5\] & 51.70 & 26.70 & 57.90 & 20.00 & 42.00 & 10.00 & 47.00 & 13.30 & 49.10 & 20.00 & 51.70 & 16.70 & 49.90 & 17.78\
Codex \[3\] & 50.60 & 26.70 & 52.50 & 23.30 & <u>62.50</u> & 36.70 & 55.70 & <u>20.00</u> & 52.90 & 13.30 & 54.90 & <u>30.00</u> & 54.85 & 25.00\
OpenClaw \[22\] & 59.20 & 26.70 & 53.20 & 23.30 & 59.50 & <u>33.30</u> & 51.10 & 13.30 & 52.10 & 23.30 & <u>57.60</u> & 26.70 & 55.45 & 24.44\
LangGraph \[14\] & 55.20 & 20.00 & 50.40 & 20.00 & 58.40 & 30.00 & 47.50 & 10.00 & 46.00 & 23.30 & 48.10 & 10.00 & 50.93 & 18.89\
**Embodied Agents**\
PhyAgentOS \[26\] & 50.00 & 26.70 & <u>67.30</u> & <u>36.70</u> & 59.70 & 30.00 & <u>55.10</u> & <u>20.00</u> & <u>54.50</u> & <u>30.00</u> & 55.30 & 26.70 & <u>56.98</u> & <u>28.33</u>\
TARSphere \[39\] & <u>63.90</u> & <u>36.70</u> & 49.30 & 16.70 & 57.40 & 30.00 & 53.50 & 26.70 & 47.70 & 16.70 & 50.20 & 16.70 & 53.67 & 23.89\
<span style="color: agideep">LinkAgent</span> & 68.60 & 43.30 & 73.30 & 40.00 & 69.40 & 36.70 & 52.50 & 26.70 & 67.80 & 33.30 & 66.20 & 36.70 & 66.30 & 36.11\

![](images/e61b7e9b95229530ffd97361d95f21cd8449c5f1fcb364bbc1762c3513d44ee8.webp)

Figure 8: **Score differences between LinkAgent and the top four baselines on TARSphere-Bench.** Each value is LinkAgent’s score minus the corresponding baseline’s score, in percentage points. Panels (a)–(d) are ordered from left to right by mean success rate across the two tasks, in descending order. Within each pair, the upper bar shows the difference in task progress (<span style="color: 9DB5D0">■</span> higher, <span style="color: D9A5A3">■</span> lower), and the lower bar shows the difference in success rate (<span style="color: 55799F">■</span> higher, <span style="color: A9676D">■</span> lower). A value of 0 indicates a tie. For each task and metric, Avg. denotes the unweighted mean score difference across the six test conditions.

#### Navigate-and-Report performance.

Table 7 and Figure 8 show that LinkAgent achieves the highest mean progress at 65.90% and a success rate of 31.67% on Navigate-and-Report, outperforming the strongest overall baseline PhyAgentOS by 5.52 and 2.78 points, respectively. Under the Base condition, LinkAgent reaches 73.10% progress and a 46.70% success rate, exceeding OpenClaw by 2.20 and 6.70 points and TARSphere by 3.70 and 13.40 points. Because all systems share the DeepSeek-V4.1-Flash backbone and identical skill interfaces, these improvements stem directly from the agent architecture. Gains are most pronounced in conditions that couple interaction with execution, where LinkAgent improves progress under HC by 11.40 points over DeepSeek Harness and 11.60 points over PhyAgentOS, improves progress and success rate under IU by 6.60 and 6.70 points, and improves progress and success rate under PR by 1.70 and 3.30 points. Under DA, TU, and HC, LinkAgent trails the top baseline by a single episode in success rate while achieving the highest task progress of 61.30% on TU and 68.10% on HC.

#### Fetch-and-Deliver performance.

Table 8 demonstrates an even broader advantage on Fetch-and-Deliver, where LinkAgent reaches 66.30% mean progress and a 36.11% mean success rate, surpassing PhyAgentOS by 9.32 and 7.78 points and leading or tying the best baseline in success rate across all six conditions. Under Base, LinkAgent attains 68.60% progress and a 43.30% success rate, outperforming TARSphere by 4.70 and 6.60 points. The largest margins again appear where interaction and physical execution intersect, with gains of 13.30 and 3.30 points in progress and success rate under HC, 8.60 and 6.70 points under IU, and 6.00 and 3.30 points under PR. Because mobile manipulation requires sequentially locating, grasping, transporting, and handing over an object, a successful skill return at an intermediate stage does not guarantee task completion. By requiring semantic receipts and visual evidence to agree before advancing the task graph and revising only the handover subgraph when the target recipient changes, LinkAgent avoids cascading failures across long horizons.

#### Efficiency, cost, and safety.

As shown in Figure 9, LinkAgent’s accuracy gains do not rely on heavy token consumption. Coding harnesses incur the highest context overhead, with OpenClaw consuming 170.10k and 164.60k tokens per decision, Codex consuming 75.40k and 70.20k, and DeepSeek Harness consuming 44.80k and 41.90k, whereas LinkAgent uses only 8.80k and 9.00k tokens per decision, closely matching the 8.70k and 9.00k of TARSphere. Whereas coding harnesses accumulate raw interaction and tool traces in a flat context window, LinkAgent stores structured execution state in the task graph and retrieves only decision-relevant memories. LinkAgent averages 59.80 and 75.90 decisions per episode, exceeding TARSphere by only 3.90 and 6.70 decisions through targeted observation and verification steps rather than bloated prompts. In terms of physical safety, LinkAgent achieves the lowest fall incidence at 6.10% and 3.10%, compared with 16.10%–23.40% and 12.80%–23.50% for the baselines. We attribute this to the Dual-Evidence Verifier, which checks each completed step against semantic and environmental evidence before the task graph advances, so the robot acts only after the previous step is confirmed rather than continuing from an unverified or failed state; fewer terminal falls in turn protect task success.

Overall, across both embodied tasks, LinkAgent delivers its largest gains under HC and IU where ongoing execution must reconcile with user dialogue, while matching the token efficiency of specialized embodied frameworks and substantially reducing robot falls.

![](images/2f85e1675d71c44838fedc3ba60bc707ac1d0d5205cc2b2469aee951198bb20e.webp)

Figure 9: **Decision cost, fall incidence, and success rate on TARSphere-Bench.** Panels (a) and (b) plot decisions per episode against fall incidence (%) on Navigate-and-Report and Fetch-and-Deliver, with bubble area proportional to tokens per decision and lower values indicating better performance on both axes. Panels (c) and (d) plot tokens per decision on a log scale against mean success rate (%), where higher success and fewer tokens indicate better performance. Each point represents an evaluated method, with LinkAgent shown in blue.

## 6.4 Real-World Deployment and Case Studies

To evaluate whether the bidirectional coordination loop transfers from simulation to physical hardware, we deploy LinkAgent on an AgiBot A3 Ultra humanoid robot across hotel reception and guided exhibition tour scenarios. Hotel reception evaluates whether interleaved guest requests are accurately attributed and executed against a booking database, whereas the guided tour evaluates physical navigation, narration tracking, and task suspension and resumption in a public space. Both deployments coordinate user utterances, visual events, inter-agent messages, plan revisions, skill calls, and verification verdicts along a unified timeline, with Figures 10 and 11 illustrating six key steps from left to right through scene snapshots, dialogue turns, visual events, and system actions.

![](images/5a14e02faad73d2501699e40b2260ab0071d4c6fd3809bf568245e88a1e8b0cd.webp)

Figure 11: **Guided tour case study in a cetacean exhibition hall.** From left to right, the first visitor leaves mid-narration, the robot serves a second visitor’s request, and the suspended tour resumes upon the first visitor’s return.

#### Hotel reception.

Figure 10 shows how LinkAgent separates concurrent requests from two guests. Each utterance is tagged with its speaker identity before reaching the Omni Agent, allowing standalone questions to be answered immediately while booking operations are delegated to the Task Agent with their owner and constraints attached. Maintaining per-user task states allows the system to route brief follow-up confirmations to the corresponding guest’s pending item and restrict parameter revisions, such as changing a stay from two nights to one, to that guest’s booking. When required information such as an ID check is missing, the Task Agent flags the gap so the Omni Agent can prompt the appropriate guest, and completed operations are verified against tool receipts and database state before confirmation.

#### Guided tour.

Figure 11 demonstrates how LinkAgent serves multiple visitors in a continuous session by suspending and resuming per-user tours. The Task Agent steps through exhibition waypoints via navigation skills while the Omni Agent delivers spoken narration. When the Vision Agent detects that the first visitor has stepped away to answer a phone call, the Task Agent suspends the active tour rather than discarding it, saving the current waypoint, speech playback offset, and user identity in the task graph under a timeout timer. While waiting, the robot remains available to a second group of visitors, confirming their request via the Omni Agent and navigating to the sei whale exhibit. After verifying arrival against robot pose and visual observations and completing the second tour, the robot returns to the humpback stop. Once the first visitor returns, the Task Agent restores the suspended task and the Omni Agent resumes the humpback narration directly from the saved interruption point.

# 7 Conclusion

In this report, we present LinkAgent 1.0, an embodied multi-agent framework designed to coordinate continuous human–robot interaction with long-horizon task execution. Within this framework, the Omni Agent manages multi-user dialogue through explicit associations across users, topics, and tasks, enabling accurate requirement attribution and proactive topic resumption across speaker switches and interruptions. The Task Agent organizes long-horizon execution over a hierarchical task graph, incorporating visual perception, task memory, and dual-evidence verification to adapt plans as environmental states and user requirements evolve. Execution progress, pending information requests, and verification outcomes are returned to the Omni Agent so that interaction and execution inform one another throughout a task’s lifecycle. Evaluations demonstrate consistent gains over strong baselines across user-aware interaction, topic resumption, voice-driven service tasks, and long-horizon embodied benchmarks, while maintaining low fall incidence and decision cost. Real-robot deployments on the AgiBot A3 Ultra in hotel reception and guided tour scenarios further validate the framework’s ability to sustain multi-user service under conversational interruptions and mid-execution goal revisions. In future work, we plan to extend LinkAgent toward broader physical manipulation skills, larger-scale multi-user deployments, and joint optimization of the interaction and execution models.

# 8 Contributors

#### Contributors: 

Fan Bai, Zhe Wang, Yu Gu, Wuyang Li, Junqi Yang, Shuailin Li, Yang Zeng, Linsheng Zhou, Boquan Zheng, Tianze Wang, Yanliang Wang, Xudong Li, Tianyi Zhu, Yinuo Li, Haojie Zhang, Shu Wang, Xiaoye Qu, Zhijun Tu, Zhouping Yin, Mingguo Hu, Zhenghao Yuan, Xiong Wang, Tian Wang, Yali Li, Xinghao Chen, Xiaosong Li

#### Correspondence: 

 jacklee@agibot.com

plus 1mu

## References

[1] AgiBot. AgiBot demonstrates WITA-Omni in live human–robot interaction at the Greater Bay Area Film Concert, September 2026.

[2] Jacky Liang, Wenlong Huang, Fei Xia, Peng Xu, Karol Hausman, Brian Ichter, Pete Florence, and Andy Zeng. Code as Policies: Language model programs for embodied control. In *IEEE International Conference on Robotics and Automation*, 2023.

[3] OpenAI. Codex CLI, 2026. Accessed 6 December 2026.

[4] Jesse Thomason, Michael Murray, Maya Cakmak, and Luke Zettlemoyer. Vision-and-dialog navigation. In *Proceedings of the Conference on Robot Learning*, pages 394–406, 2020.

[5] DeepSeek AI. DeepSeek Harness, 2026. Accessed 6 December 2026.

[6] DeepSeek AI. DeepSeek-V4.1-Flash technical report. DeepSeek AI technical report, 2026.

[7] Xiaofeng Gao, Qiaozi Gao, Ran Gong, Kaixiang Lin, Govind Thattai, and Gaurav S. Sukhatme. DialFRED: Dialogue-enabled agents for embodied instruction following. *IEEE Robotics and Automation Letters*, 7(4):10049–10056, 2022.

[8] Volcano Engine. Doubao end-to-end real-time speech API documentation, 2026. Accessed 6 December 2026.

[9] Guan-Ting Lin, Chen Chen, Zhehuai Chen, and Hung-yi Lee. Full-Duplex-Bench-v3: Benchmarking tool use for full-duplex voice agents under real-world disfluency. arXiv:2604.04847, 2026.

[10] Xiong Wang, Yangze Li, Chaoyou Fu, Yike Zhang, Yunhang Shen, Lei Xie, Ke Li, Xing Sun, and Long Ma. Freeze-Omni: A smart and low latency speech-to-speech dialogue model with frozen LLM. In *Proceedings of the 42nd International Conference on Machine Learning*, pages 63345–63354, 2025.

[11] Google. Gemini Live API overview, 2026. Accessed 6 December 2026.

[12] OpenAI. Realtime API documentation, 2026. Accessed 6 December 2026.

[13] Wenlong Huang, Fei Xia, Ted Xiao, Harris Chan, Jacky Liang, Pete Florence, Andy Zeng, Jonathan Tompson, Igor Mordatch, Yevgen Chebotar, Pierre Sermanet, Tomas Jackson, Noah Brown, Linda Luu, Sergey Levine, Karol Hausman, and Brian Ichter. Inner Monologue: Embodied reasoning through planning with language models. In *Proceedings of the 6th Conference on Robot Learning*, pages 1769–1782, 2023.

[14] LangChain. LangGraph, 2026. Accessed 6 December 2026.

[15] Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, and Percy Liang. Lost in the Middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics*, 12:157–173, 2024.

[16] Medusa Contributors. Medusa: Open-source commerce platform, 2026. Accessed 6 December 2026.

[17] Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. MemGPT: Towards LLMs as operating systems. arXiv:2310.08560, 2023.

[18] Junbo Cui, Bokai Xu, Chongyi Wang, Tianyu Yu, et al. MiniCPM-o 4.5: Towards real-time full-duplex omni-modal interaction. arXiv:2604.27393, 2026.

[19] Alexandre Défossez, Laurent Mazaré, Manu Orsini, Amélie Royer, Patrick Pérez, Hervé Jégou, Edouard Grave, and Neil Zeghidour. Moshi: A speech-text foundation model for real-time dialogue. arXiv:2410.00037, 2024.

[20] OpenMOSS. MOSS-Live: A full-duplex real-time interaction system, 2026. Accessed 6 December 2026.

[21] NVIDIA. Nemotron-3-Nano-Omni: Efficient and open multimodal intelligence. arXiv:2604.24954, 2026.

[22] OpenClaw Contributors. OpenClaw, 2026. Accessed 6 December 2026.

[23] Danny Driess, Fei Xia, Mehdi S. M. Sajjadi, Corey Lynch, Aakanksha Chowdhery, Brian Ichter, Ayzaan Wahid, Jonathan Tompson, Quan Vuong, Tianhe Yu, Wenlong Huang, Yevgen Chebotar, Pierre Sermanet, Daniel Duckworth, Sergey Levine, Vincent Vanhoucke, Karol Hausman, Marc Toussaint, Klaus Greff, Andy Zeng, Igor Mordatch, and Pete Florence. PaLM-E: An embodied multimodal language model. In *Proceedings of the 40th International Conference on Machine Learning*, pages 8469–8488, 2023.

[24] Shunyu Yao, Noah Shinn, Pedram Razavi, and Karthik Narasimhan. $\tau$-Bench: A benchmark for tool-agent-user interaction in real-world domains. arXiv:2406.12045, 2024.

[25] Bowen Jiang, Yuan Yuan, Zhuoqun Hao, Yuchen Liu, Maohao Shen, Sihao Chen, Gregory Wornell, Chris Callison-Burch, Lyle Ungar, Dan Roth, Iordanis Fostiropoulos, Qi Guo, Xiangjun Fan, Camillo J. Taylor, and Hanchao Yu. PersonaMem-v3: Toward omni-platform personal intelligence for holistic user understanding, recommendation, and agentic tasks. arXiv:2608.21381, 2026.

[26] Yang Liu, Weixing Chen, Xinshuai Song, Tao Pu, Siwen Mo, Yongjie Bai, Zihao Chen, Qianran Sun, Liruo Zhong, Ying Shen, and Liang Lin. PhyAgentOS: A self-evolving operating system for embodied agents with decoupled cognitive planning and physical execution. arXiv:2607.16636, 2026.

[27] Pretix Contributors. Pretix: Open-source ticketing platform, 2026. Accessed 6 December 2026.

[28] Ishika Singh, Valts Blukis, Arsalan Mousavian, Ankit Goyal, Danfei Xu, Jonathan Tremblay, Dieter Fox, Jesse Thomason, and Animesh Garg. ProgPrompt: Generating situated robot task plans using large language models. In *IEEE International Conference on Robotics and Automation*, 2023.

[29] Qwen Team. Qwen3.8 technical report. Alibaba Cloud technical report, 2026.

[30] Chong Deng, Yunjie Ji, Yuxiang Kong, Xiangang Li, Xu Li, Binbin Zhang, Haina Zhu, and Jianheng Zhuo. Qwen-Audio-Agent technical report. arXiv:2609.25195, 2026.

[31] Qwen Team. Qwen-Live-Harness, 2026. Accessed 6 December 2026.

[32] Jin Xu, Zhifang Guo, Hangrui Hu, Yunfei Chu, et al. Qwen3-Omni technical report. arXiv:2509.17765, 2025.

[33] Alibaba Cloud. Qwen-Omni Realtime model documentation, 2026. Accessed 6 December 2026.

[34] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. ReAct: Synergizing reasoning and acting in language models. In *International Conference on Learning Representations*, 2023.

[35] Enzhi Wang, Qicheng Li, Shiwan Zhao, Aobo Kong, Jiaming Zhou, Xi Yang, Yequan Wang, Yonghua Lin, and Yong Qin. RealTalk-CN: A realistic Chinese speech-text dialogue benchmark with cross-modal interaction analysis. arXiv:2508.10015, 2025.

[36] Ant Group. Realtime-Venus: A full-duplex interaction system with asynchronous delegation. arXiv:2609.13814, 2026.

[37] Noah Shinn, Federico Cassano, Edward Berman, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao. Reflexion: Language agents with verbal reinforcement learning. In *Advances in Neural Information Processing Systems*, 2023.

[38] Brian Ichter, Anthony Brohan, Yevgen Chebotar, Chelsea Finn, Karol Hausman, Alexander Herzog, Daniel Ho, Julian Ibarz, Alex Irpan, Eric Jang, Ryan Julian, Dmitry Kalashnikov, Sergey Levine, Yao Lu, Carolina Parada, Kanishka Rao, Pierre Sermanet, Alexander T. Toshev, Vincent Vanhoucke, Fei Xia, Ted Xiao, Peng Xu, Mengyuan Yan, Noah Brown, Michael Ahn, Omar Cortes, Nicolas Sievers, Clayton Tan, Sichun Xu, Diego Reyes, Jarek Rettinghouse, Jornell Quiambao, Peter Pastor, Linda Luu, Kuang-Huei Lee, Yuheng Kuang, Sally Jesmonth, Nikhil J. Joshi, Kyle Jeffrey, Rosario Jauregui Ruano, Jasmine Hsu, Keerthana Gopalakrishnan, Byron David, Andy Zeng, and Chuyuan Kelly Fu. Do As I Can, Not As I Say: Grounding language in robotic affordances. In *Proceedings of the 6th Conference on Robot Learning*, pages 287–318, 2023.

[39] Yicheng Xu, Zhikai Xu, Ziyuan Chen, Yuhang Dong, Tao Zhang, Zhucun Xue, Yong Liu, and Jiangning Zhang. TARSphere: A robot-oriented full-stack framework for long-horizon embodied agents in evolving physical and social environments. arXiv:2610.30043, 2026.

[40] TastyIgniter Contributors. TastyIgniter: Restaurant management platform, 2026. Accessed 6 December 2026.

[41] Victor Barres, Honghua Dong, Soham Ray, Xujie Si, and Karthik R. Narasimhan. $\tau^2$-Bench: Evaluating conversational agents in a dual-control environment. In *Proceedings of the 43rd International Conference on Machine Learning*, pages 6736–6782, 2026.

[42] Soham Ray, Keshav Dhandhania, Victor Barres, and Karthik Narasimhan. $\tau$-Voice: Benchmarking full-duplex voice agents on real-world domains. arXiv:2603.13686, 2026.

[43] Aishwarya Padmakumar, Jesse Thomason, Ayush Shrivastava, Patrick Lange, Anjali Narayan-Chen, Spandana Gella, Robinson Piramuthu, Gokhan Tur, and Dilek Hakkani-Tur. TEACh: Task-driven embodied agents that chat. In *Proceedings of the AAAI Conference on Artificial Intelligence*, pages 2017–2025, 2022.

[44] Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Luke Zettlemoyer, Nicola Cancedda, and Thomas Scialom. Toolformer: Language models can teach themselves to use tools. In *Advances in Neural Information Processing Systems*, 2023.

[45] Yujia Qin, Shihao Liang, Yining Ye, Kunlun Zhu, Lan Yan, Yaxi Lu, Yankai Lin, Xin Cong, Xiangru Tang, Bill Qian, Sihan Zhao, Lauren Hong, Runchu Tian, Ruobing Xie, Jie Zhou, Mark Gerstein, Dahai Li, Zhiyuan Liu, and Maosong Sun. ToolLLM: Facilitating large language models to master 16000+ real-world APIs. In *International Conference on Learning Representations*, 2024.

[46] Chaoyou Fu, Haojia Lin, Xiong Wang, Yi-Fan Zhang, Yunhang Shen, Xiaoyu Liu, Haoyu Cao, Zuwei Long, Heting Gao, Ke Li, Long Ma, Xiawu Zheng, Rongrong Ji, Xing Sun, Caifeng Shan, and Ran He. VITA-1.5: Towards GPT-4o level real-time vision and speech interaction. In *Advances in Neural Information Processing Systems*, 2025.

[47] Wei He, Yueqing Sun, Hongyan Hao, Xueyuan Hao, et al. VitaBench: Benchmarking LLM agents with versatile interactive tasks in real-world applications. arXiv:2509.26490, 2025.

[48] Guanzhi Wang, Yuqi Xie, Yunfan Jiang, Ajay Mandlekar, Chaowei Xiao, Yuke Zhu, Linxi Fan, and Anima Anandkumar. Voyager: An open-ended embodied agent with large language models. *Transactions on Machine Learning Research*, 2024.
