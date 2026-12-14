---
id: tencent:hy-embodied-apexio-1-0
title: Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations
source_url: https://arxiv.org/abs/2612.13810v1
source_sha256: aca6b78a046650738b8b9836b56db55d463c8a02ff400e74e09c0bf17357d851
arxiv_id: 2612.13810
arxiv_version: v1
arxiv_eprint_sha256: f0026472e29154c2ae5b9c8ffdeaf40d03df0a234d378486fee1fb7a216d39b1
arxiv_main_tex: colm2024_conference.tex
---
# Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations

Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations **Tencent Robotics X**      **Futian Laboratory**      **Tencent Hy Team** Robots operating continuously and autonomously in open environments must organize their behavior around both extrinsic and intrinsic goals, deciding when to act, wait, or re-plan. This requires maintaining an uninterrupted perception–action loop while balancing cognitive capability, responsiveness, and computational cost—avoiding both per-step deliberation and fixed schedules that waste idle calls or miss critical events. We present **Hy-Embodied-Apexio-1.0**, a stratified embodied architecture decoupling an on-demand cognition tier from an always-on perception–action (PerAction) core via top-down delegation and bottom-up escalation. Within the cognition tier, Cognition-Sys2 handles deliberative planning for complex tasks and escalated events, while Cognition-Sys1 grounds routine requests and planned subgoals against the current scene into goal tokens cached outside the control loop. PerAction unifies three experts in one latent Mixture-of-Transformers (MoT) backbone: a goal-blind Perception Expert, a goal-conditioned Action Expert for control and progress estimation, and an action-conditioned, goal-isolated Prediction Expert forecasting physical consequences during execution and standby. Prediction discrepancies or subgoal completion wake cognition on demand to reassess and update plans. We pre-train this model family on up to 30.6k effective hours of cross-embodiment robot and human data. In continuous real-world operation, it matches fixed-period polling at 95% success while cutting the Cognition-Sys2 input-token rate by 74%, and detects every scene event with only 5% empty-scene standby wake-ups. Out-of-loop goal caching keeps action latency at 7.8–28.1 ms across model scales, faster than all compared VLAs and WAMs. On RoboTwin 2.0, with high-level guidance from Cognition-Sys2, our flagship model reaches 79.4% average success (71.3% Clean-to-Random) while preserving low action latency, leading all compared baselines; on a real robot, it surpasses $\pi_{0.5}$ by 16.6 percentage points in manipulation (83.3% vs. 66.7%).

**Project Page:** [`https://tairos.tencent.com/openSourceModels/hy-embodied-apexio-1.0`](https://tairos.tencent.com/openSourceModels/hy-embodied-apexio-1.0)\
**Hugging Face:** [`https://huggingface.co/collections/tencent/hy-embodied-apexio-10`](https://huggingface.co/collections/tencent/hy-embodied-apexio-10)\
**GitHub:** [`https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0`](https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0)

![](images/46a53b0b79810e8ac8f4cf932f06e899bc78f8292eb62e0366502bba05af5289.webp)

Figure 1: **Stratified embodied architecture of Hy-Embodied-Apexio-1.0.** Three tiers operate across distinct timescales, linked by top-down delegation (green arrows) and bottom-up escalation (red arrows). (1) An on-demand cognition tier driven by Extrinsic / Intrinsic Goals organizes deliberative planning (Cognition-Sys2) and fast scene grounding (Cognition-Sys1) behind a front-end Router alongside human/agent collaboration; the Router forwards direct single-step instructions to Cognition-Sys1 and routes complex or long-horizon tasks and triggered events to Cognition-Sys2. (2) An always-on $\geq 15$ Hz perception–action (PerAction) core unifies Perception, Action, and Prediction with an internal Event Trigger for locomotion, manipulation, and dialogue. (3) A reflexive $\geq 100$ Hz execution tier handles low-level control and physical feedback through a Reflex Trigger.

# 1 Introduction

Outside controlled laboratories, continuous autonomy differs from long-horizon execution not in episode length, but in *who defines task boundaries*: within an unbroken perception–action–prediction cycle \[82, 83, 73\] driven by extrinsic and intrinsic goals, the robot itself must decide when to act, wait, or re-engage. Separating cognition from continuous control is dictated by divergent validity horizons and response deadlines rather than slow models: physical states and contacts evolve every step, whereas semantic intent persists until reality invalidates its premises. Treating both at the same cadence forces the trade-off between responsiveness and cognitive cost \[87\]: in-loop reasoning pays repeatedly for unchanged intent, whereas fixed or sparse schedules (*e.g.*, polling or skill boundaries) waste idle calls or miss critical events.

Humans navigate this timescale split by pairing hierarchical control with predictive processing \[75, 96, 94\]. Within cognition, slow deliberation (System 2) maintains goals and handles non-routine planning, while fast, intuitive grounding (System 1) resolves routine situations without recruiting slow reasoning \[92, 90, 85, 78\]; both act on slower timescales than continuous motor control and reflexes \[89\]. Meanwhile, sensorimotor circuits integrate exteroceptive, proprioceptive, and interoceptive signals and use forward models to predict sensory outcomes during action and rest \[98, 82\]: expected outcomes are absorbed locally, while prediction errors escalate to recruit cognition at anomalies or event boundaries \[95, 73, 100\]. Together, these mechanisms point to two principles, *timescale separation* and *event-driven escalation*, resting on a single premise: cognition can run on demand only if the always-on sensorimotor layer knows when to wake it.

Existing embodied paradigms each solve part of this loop, yet none satisfies both principles. Vision-Language-Action (VLA) models \[5, 10, 45\] excel at instruction-following control via an in-loop Vision-Language Model (VLM), but re-encode unchanging task semantics on every control step, tying latency to VLM scale; without outcome verification, they also lack an internal signal when smooth motion fails to take effect, a subgoal finishes, or the scene changes. World-Action Models (WAMs) \[27, 30, 61\] seemingly supply this verification signal through future prediction, yet heavy video variants often disable it at deployment for speed, and online models condition on the task goal rather than the committed action; forecasting what should happen to succeed instead of what the action physically causes \[64\] biases anomaly checks toward demonstration success and breaks down in goal-free standby. Bringing stronger multimodal System 2 reasoning into the loop \[6, 9, 46\] faces a complementary bottleneck: running it as a policy pushes latency to seconds per chunk, whereas deploying it as a high-level planner stalls at the cross-tier interface. Top-down, text subgoals lose scene grounding while fixed-rate refreshes burn compute when intent is unchanged; bottom-up, even faster or asynchronous reasoning cannot decide what bodily evidence to acquire or when to wake, leaving rigid schedules or action-blind monitors \[4, 28\] that struggle to distinguish ego-motion from genuine anomalies \[55, 48\]. Closing these gaps reduces to two cross-tier contracts: *top-down delegation* that grounds task semantics outside the control loop, and *bottom-up escalation* pairing action-conditioned, goal-neutral consequence prediction with progress estimation to wake cognition on demand.

We address both contracts with **Hy-Embodied-Apexio-1.0** (Always-On Perceptual Embodied X-agent for Interactive Operations; Apexio-1.0, or Apexio for short), a stratified embodied architecture for continuous autonomy (Figure 1). Apexio separates responsibilities across three timescales: an on-demand cognition tier pairing slow deliberation (Cognition-Sys2) with fast, event-triggered semantic grounding (Cognition-Sys1), an always-on $\geq 15$ Hz perception–action (PerAction) core, and a reflexive $\geq 100$ Hz execution tier. For top-down delegation, behind a front-end Router, Cognition-Sys2 plans subgoals for complex tasks and escalated events, while Cognition-Sys1 grounds routine instructions and delegated subgoals against the current scene into goal tokens cached outside the control loop and reused by PerAction across steps. At the sensorimotor layer, PerAction unifies three experts in a single latent Mixture-of-Transformers (MoT) backbone over shared visual and proprioceptive observations: a goal-blind Perception Expert, a goal-conditioned Action Expert generating action chunks and estimating subgoal progress, and an action-conditioned, goal-isolated Prediction Expert forecasting the physical consequences of committed actions. For bottom-up escalation, goal isolation removes success-biased shortcuts and keeps forecasting well-defined during standby, action conditioning distinguishes ego-motion from genuine anomalies, and predicted progress detects nominal completion; PerAction thus wakes cognition only when physical evidence warrants task-level adjudication.

In this 1.0 release, we instantiate the cognition tier and PerAction core atop an external low-level controller (§3) and jointly pre-train Cognition-Sys1 with three PerAction scales on up to 30.6k effective hours of cross-embodiment robot and human data (§4). In continuous real-world operation (§5), on-demand escalation matches periodic polling at 95% success while cutting the Cognition-Sys2 input-token rate by 74%, and detects every scene event with only 5% empty-scene standby wake-ups; PerAction’s internal prediction-error and progress signals drive 76% of Cognition-Sys2 calls, while counterfactual probes confirm causal action conditioning with zero goal leakage. For top-down delegation, out-of-loop goal caching keeps action latency at 7.8–28.1 ms across model scales (faster than all compared VLAs and WAMs), and co-training Cognition-Sys1 as an embodied VLM lifts randomized-scene success by 20.4 percentage points (pp) over a frozen text encoder at zero control-loop latency cost. As a manipulation foundation, downstream performance scales monotonically across 3k–20k pre-training hours: our flagship model reaches 79.4% average success (71.3% Clean-to-Random) on RoboTwin 2.0 \[13\] with Cognition-Sys2 guidance, leading all compared baselines, and fine-tuned Apexio-1.0 achieves 83.3% real-robot manipulation success, outperforming $\pi_{0.5}$ \[10\] by 16.6 pp.

In summary, our main contributions are:

- **Stratified Embodied Architecture:** We propose Hy-Embodied-Apexio-1.0, decoupling an on-demand cognition tier (Cognition-Sys2 and Cognition-Sys1) from an always-on PerAction core via top-down cached-goal delegation and event-driven bottom-up escalation, aligning computation with task timescales to resolve the responsiveness–cost trade-off.

- **Predictive PerAction Core:** Within a shared-perception latent MoT backbone, we factorize goal-conditioned action and progress estimation from action-conditioned, goal-isolated consequence prediction, enabling reliable, goal-neutral anomaly and completion escalation across execution and standby.

- **Cross-Embodiment Model Family and Evaluation:** We jointly pre-train three PerAction scales (0.47B–3.26B control-loop parameters, from scratch) with subgoal-cached Cognition-Sys1 encoders on up to 30.6k effective hours of robot and human data, and validate continuous real-world autonomy, cross-tier decoupling, and manipulation performance across real-robot and simulated benchmarks.

# 2 Related Work

Existing embodied paradigms are complementary rather than competing, each advancing a distinct part of continuous autonomy. We review three lines of work through the lens of timescale separation and event-driven escalation: VLA policies (§2.1), WAMs (§2.2), and multimodal System 2 and runtime monitoring (§2.3), clarifying what each solves and which cross-tier responsibilities remain open.

## 2.1 Vision-Language-Action Foundation Models

VLA models address how to act on a given intent, mapping visual observations and language to continuous motor control. Starting from conditional flow-matching action experts paired with pre-trained VLMs \[5\], recent foundation models scale cross-embodiment robot and egocentric human data \[10, 9, 45, 25, 26, 39\] and condition on language subgoals \[10, 33\], making them increasingly reliable subgoal followers. Yet sustaining continuous autonomy exposes two structural gaps under this single-loop design. First, although an in-loop VLM serves effectively as a unified visual–semantic encoder, keeping task-semantic grounding inside the control step re-encodes slow-varying intent on every step even when the active instruction and target remain unchanged, tying control latency and compute to VLM scale rather than separating timescales \[10, 45\]. Second, strong action generation alone provides no outcome verification or task-boundary awareness: imitation learning exposes the policy mainly to states reached by demonstrators, so minor deployment drift can carry the robot off-distribution, where smooth motion continues without achieving the intended physical effect and failure recovery is least practiced. Pure subgoal followers thus leave standby monitoring, subgoal completion, and anomaly escalation outside the policy.

## 2.2 World-Action Models and Latent Dynamics

To supply the missing outcome-prediction capability, WAMs bring future representations directly into the policy. Video-based WAMs adapt pre-trained diffusion generators to co-denoise visual latents with actions \[21, 24, 23, 27, 58, 62\], transferring rich internet-video priors but tying capacity to the generator and slowing online denoising \[27\]; recent variants therefore skip future generation at deployment \[30, 31\] or down-clock video into a slow planner \[38\], leaving no per-step forecast to verify against. Latent WAMs \[14, 40, 61, 65, 66, 67\] make per-step rollout affordable in frozen visual feature spaces such as DINOv3 \[15\], SigLIP \[101\], or V-JEPA 2 \[12\].

Expanding outputs from actions to future observations, however, does not automatically cross from imitation learning to world modeling. Future prediction serves two distinct distributions: *goal-directed foresight* (what should happen to succeed, useful as an action prior) and *action-conditioned dynamics* (what will physically follow a committed action, required for reality verification). Existing WAMs conflate both in a goal-conditioned branch (via goals in the shared prefix \[30, 61, 58\] or attention to goal-conditioned action states \[31\]), departing from action-conditioned world models in model-based RL \[79, 80, 99, 81\]. When demonstrations record mainly successful outcomes, imitating actions and futures together adds no evidence for alternative endings: policy bias is duplicated into the model’s imagination \[64\], so policy and forecast reinforce each other by repeating the same success bias while leaving goal-free standby undefined. Reality verification instead requires counterfactual sensitivity to committed actions and invariance to goal changes.

## 2.3 Multimodal System 2 and Runtime Monitoring

Multimodal System 2 models are deployed either directly as a policy \[46\] (pushing latency to seconds per chunk, §5.4) or as a high-level planner deciding what to do above a motor policy. Under the planning paradigm, dual-system VLAs \[6, 9, 17, 52, 57\] equate System 1 with motor control and refresh System 2 VLM features or text subgoals at a fixed cadence, while embodied agentic frameworks \[2, 3, 35, 37, 46\] dispatch skill policies via text subgoals periodically or at skill boundaries \[46\]. On top-down delegation, bare text subgoals drop scene-grounded semantics, whereas refreshing VLM features ties latency to model scale (synchronous) or burns compute during steady execution and standby (asynchronous); intermediate interfaces such as latent codes \[97\] and 2D paths \[86\] likewise lack a runtime rule for refreshing cached guidance.

Bottom-up, stronger multimodal reasoning cannot absorb the embodied loop by itself, even if inference becomes fast or asynchronous. Comprehending a critical observation is not the same capability as acquiring it in time: asynchronous deliberation still leaves open which observations to send, which bodily feedback to attach, and whether the scene that grounded a decision still holds when it returns. Closing the loop therefore requires timely physical evidence of when cognition should wake. Fixed cadences waste calls during uneventful periods, while boundary rules miss mid-skill anomalies and revert to polling in standby. Existing runtime monitors cover only parts of this gap. Pre-outcome signals such as policy uncertainty or action consistency \[4, 8, 18, 63\] precede physical feedback, missing overconfident failures \[4, 48\] and yielding no standby signal. Observation-based monitors and critics \[4, 11, 28, 29, 49, 53, 55, 56, 59, 60\] (alongside recent agentic WAMs using external progress or VLM evaluators \[50, 68\]) inspect realized frames, but without predicting the consequences of committed actions, struggle to distinguish ego-motion from genuine anomalies \[55, 48\]. Standalone action-conditioned world models \[42, 48, 51\] resolve this ambiguity by comparing realized observations against action-conditioned forecasts, yet run a separate dynamics backbone every step without sharing online perception or KV caches with the policy; moreover, prediction error alone cannot signal nominal subgoal completion, which still requires explicit progress estimation.

#### Architectural Takeaway.

These paradigms address complementary slices of the same embodied loop rather than competing end states. Regardless of how future foundation models unify parameters or training, sustaining continuous autonomy still requires keeping computation asynchronous across timescales and separating responsibilities between semantic grounding, motor control, and reality verification. Next, §3 translates these requirements into Apexio: inheriting cross-embodiment flow control, caching visual–semantic grounding in Cognition-Sys1 outside the control loop, and unifying shared perception, goal-directed foresight, subgoal progress estimation, and goal-isolated consequence prediction within a single PerAction MoT core.

# 3 Method

Over an open-ended, reset-free timeline, Apexio sustains a continuous perception–action–prediction loop across both active execution and watchful standby. At every control step, the robot perceives its surroundings and proprioceptive state, executes an action chunk (or holds position during standby), and forecasts its physical consequences, so emerging environmental events register as prediction errors just as execution anomalies do. Below, we first present the stratified blueprint and cross-tier information flow (§3.1), and then detail the concrete Hy-Embodied-Apexio-1.0 instantiation (§3.2–§3.4).

## 3.1 Stratified Architecture and Information Flow

![](images/83834afa6459245a41c5dc35446e75973a2c419f0203969f59c5781b8e9fa4cd.webp)

Figure 2: **Functional architecture and cross-tier information flow of Apexio.** Expanding Figure 1 into explicit module interfaces across three tiers: an on-demand **Cognition** tier (Router, Cognition-Sys2 with Memory and optional Human / Agent Collaboration, and Cognition-Sys1), an always-on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>≥</mo><mn>15</mn></mrow><annotation encoding="application/x-tex">\ge 15</annotation></semantics></math> Hz **Perception–Action** tier (goal-blind Perception, goal-conditioned Action, goal-isolated Prediction, and Event Trigger), and a <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>≥</mo><mn>100</mn></mrow><annotation encoding="application/x-tex">\ge 100</annotation></semantics></math> Hz **Execution** tier (whole-body compliant control and Reflex Trigger). Arrows separate top-down delegation and commands (green), bottom-up event and reflex escalation (red), sensory/context flow (gray), and consequence prediction and verification (blue).

Figure 2 expands the three-tier blueprint of Figure 1 into explicit module interfaces and cross-tier information flows. Top-down (green paths), intent is progressively compiled across decreasing timescales without pulling deliberation into real-time control. Within the on-demand Cognition tier, User Input and escalated Event Signals enter a front-end Router: routine, familiar requests pass directly to fast, associative grounding in Cognition-Sys1, whereas non-routine tasks or runtime anomalies escalate to deliberative planning in Cognition-Sys2 \[92, 85\], which draws on persistent Memory (linked across tiers with Perception–Action’s own memory) and may engage optional Human / Agent Collaboration. Rather than restricting delegation to text, Cognition-Sys2 issues modality-agnostic *Goal Guidance* \[90\] (such as language subgoals, edited or imagined views, spatial cues, or latent codes). Cognition-Sys1 thus serves a dual role: it handles routine visual–semantic grounding directly and acts as a cross-tier goal compiler, aligning Goal Guidance against the current scene into *Cached Goal Tokens* stored outside the control loop and reused across steps inside Perception–Action. At $\ge 15$ Hz, goal-blind Perception encodes Multimodal Observations into a Shared Perceptual State; goal-conditioned Action combines this state with the Cached Goal Tokens to dispatch Action Commands to the $\ge 100$ Hz Execution tier, where whole-body compliant control integrates high-rate proprioceptive feedback to drive the physical actuators.

Bottom-up (red and blue paths), continuous prediction closes the loop across timescales so expected outcomes are absorbed locally while unexpected events recruit higher tiers on demand. At each control step, Prediction maps the Shared Perceptual State and Committed Action, isolated from Cached Goal Tokens, to a Predicted Outcome. Comparing this forecast against the Realized Outcome yields a Prediction Error, which joins Task Progress from Action inside the Event Trigger; only anomalies or completion cues escalate upward as an Event Signal carrying the current multimodal context for cognition (so Cognition-Sys1 requires no separate observation inlet). This separates the two cross-tier gates by responsibility: the Event Trigger decides whether physical evidence warrants escalation, whereas the Router decides which cognitive module should adjudicate it, routing actionable evidence to the tier equipped to act rather than aiming for zero prediction error or zero wake-ups. Symmetrically, at the physical contact boundary, Execution’s Reflex Trigger monitors high-rate proprioceptive, force, and tactile feedback, handling immediate protection locally while escalating safety-critical Reflex Signals to Perception–Action.

## 3.2 On-Demand Cognition Tier

Turning from the cross-generation blueprint (§3.1) to the concrete Hy-Embodied-Apexio-1.0 instantiation (Figure 3, top), a lightweight front-end Router (labeled Trigger Router in Figure 3) forwards simple single-skill instructions directly to Cognition-Sys1 and routes complex or continuous tasks and escalated events to Cognition-Sys2 (optionally preceded by a lightweight VLM gating classifier, which is disabled in our evaluations so wake-ups depend solely on internal PerAction signals).

#### Cognition-Sys2.

Upon each wake-up, Cognition-Sys2 receives the packaged Event Context (trigger reason, current camera views, and event keyframes) alongside lightweight persistent task memory to adjudicate the task state: it can continue, pause, or resume the active subgoal, clear it to return to standby (with an optional delayed follow-up check), or delegate a new language subgoal (optionally paired with a generatively edited view). Because delegation stays at this high-level interface rather than emitting motor commands, Cognition-Sys2 plugs directly into frozen off-the-shelf VLMs, image-generation models, or agentic harnesses that manage their own memory and skill libraries without fine-tuning, allowing Apexio-1.0 to inherit advances in general-purpose multimodal reasoning, generation, and agent orchestration (§5.2, §5.5).

#### Cognition-Sys1.

Instantiating the Cached Goal Tokens interface under the contract of caching the goal rather than the live scene, Cognition-Sys1 triggers only at subgoal transitions, grounding the delegated subgoal (or direct single-step instruction) against the three current camera views (or an edited view when provided) into compact goal token embeddings $G_t$ (Figure 3, top) reused by the Action Expert across control steps. By default, Cognition-Sys1 uses a trainable `HY-Embodied-0.5` embodied VLM \[32\] (Table 1) co-trained end-to-end with PerAction. Because VLM features are natively shaped for language generation rather than motor control, we avoid post-hoc pooling and append 32 learnable register tokens after the multimodal prompt \[97, 93\], linearly fusing their hidden states across six evenly spaced layers so action gradients directly select which scene semantics enter $G_t$. Critically, during training Cognition-Sys1 encodes an early frame within the first 2 s of each episode instead of the live frame; this temporal stagger prevents PerAction from taking a shortcut through $G_t$ to read current hand–eye state, enforcing that Cognition-Sys1 specifies what to act on while PerAction tracks where it is. Because $G_t$ keeps semantic encoding outside the control loop, the interface is encoder-agnostic; §5.4 ablates Perceiver-style pooling \[1\] alongside alternative text and VLM encoders.

## 3.3 Always-On PerAction Core

![](images/2c9443f6d0d1822569054866ce940f697cce2d32d95f93a86098e81c984a2f70.webp)

Figure 3: **Hy-Embodied-Apexio-1.0 instantiation of the cognition tier and PerAction core.** Concrete realization of Figure 2 detailing the token-level PerAction MoT core and its 1.0 interfaces. **Top:** The Trigger Router forwards direct instructions to Cognition-Sys1 or packages Event Context for Cognition-Sys2 (with Memory) to delegate a language Subgoal, which Cognition-Sys1 grounds over three current camera views into cached goal tokens <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>G</mi><mi>t</mi></msub><annotation encoding="application/x-tex">G_t</annotation></semantics></math>. **Bottom:** The always-on PerAction core unifies a goal-blind Perception Expert over observation tokens <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>O</mi><mi>t</mi></msub><annotation encoding="application/x-tex">O_t</annotation></semantics></math> (frozen DINOv3 ViT features <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>v</mi><mi>t</mi></msub><annotation encoding="application/x-tex">v_t</annotation></semantics></math> and projected proprioception <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>s</mi><mi>t</mi></msub><annotation encoding="application/x-tex">s_t</annotation></semantics></math>), a goal-conditioned Action Expert that denoises <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi>A</mi><mi>t</mi><mi>τ</mi></msubsup><annotation encoding="application/x-tex">A_t^\tau</annotation></semantics></math> into action chunks <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mover><mi>a</mi><mo accent="true">̂</mo></mover><mrow><mi>t</mi><mo>:</mo><mi>t</mi><mo>+</mo><mi>H</mi></mrow></msub><annotation encoding="application/x-tex">\hat{a}_{t:t+H}</annotation></semantics></math> via intent queries <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>Q</mi><annotation encoding="application/x-tex">Q</annotation></semantics></math> (supervised only during training by a Query Decoder) while estimating progress <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mover><mi>ρ</mi><mo accent="true">̂</mo></mover><mi>t</mi></msub><annotation encoding="application/x-tex">\hat{\rho}_t</annotation></semantics></math>, and a goal-isolated Prediction Expert that takes clean action tokens <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mi>t</mi></msub><annotation encoding="application/x-tex">A_t</annotation></semantics></math> and denoises <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi>O</mi><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow><mi>τ</mi></msubsup><annotation encoding="application/x-tex">O_{t+H}^\tau</annotation></semantics></math> into predicted consequences <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mover><mi>O</mi><mo accent="true">̂</mo></mover><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow></msub><annotation encoding="application/x-tex">\hat{O}_{t+H}</annotation></semantics></math>. Deviations from realized observations <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>O</mi><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow></msub><annotation encoding="application/x-tex">O_{t+H}</annotation></semantics></math> or high progress escalate via the Trigger Router; the snowflake icon denotes the frozen visual encoder.

#### Goal-Isolated Factorization.

At control step $t$, given raw multi-view RGB and proprioceptive observation $o_t$ and active subgoal $g_t$ ($g_t = \varnothing$ in standby), an unconstrained chain-rule factorization writes $p(a_{t:t+H}, O_{t+H} \mid o_t, g_t) = p(a_{t:t+H} \mid o_t, g_t)\, p(O_{t+H} \mid o_t, a_{t:t+H}, g_t)$. Following action-conditioned world models in model-based RL \[80, 81\], we impose an explicit dynamics-decoupling inductive bias that drops $g_t$ from the consequence factor to avoid goal-paired success bias \[64\] and keep prediction well-defined during standby: $$\begin{equation}
p_\theta(a_{t:t+H}, O_{t+H} \mid o_t, g_t) = p_{\theta_o, \theta_a}(a_{t:t+H} \mid o_t, g_t)\, p_{\theta_o, \theta_p}(O_{t+H} \mid o_t, a_{t:t+H}),
\end{equation}$$ where $\theta = (\theta_o, \theta_a, \theta_p)$ partitions PerAction into a shared Perception Expert $\theta_o$, a goal-conditioned Action Expert $\theta_a$, and a goal-isolated Prediction Expert $\theta_p$, with $H=15$ ($1.0$ s at 15 Hz), single-step encoded observation $O_t = (v_t, s_t)$, and consequence target $O_{t+H} = (s_{t+1:t+H+1}, v_{t+H})$ pairing the full $H$-step proprioceptive trajectory with only terminal visual features. Physically, intent acts on the world only through committed actions; removing $g_t$ pools local dynamics across tasks and keeps standby well-defined under stationary actions ($a = 0$). Crucially, Equation 1 imposes two asymmetric demands on the predictor: *goal invariance* (identical $(o_t, a)$ yield identical forecasts regardless of $g_t$) is enforced structurally by attention masking, whereas *action sensitivity* (varying $a$ alters forecasts rather than collapsing to identity copy) cannot be guaranteed by connectivity alone and must be learned from cross-embodiment data with regularization (§4.3) and verified via counterfactual probing (§5.3).

#### Unified Causal-Role MoT Backbone.

Implementing Equation 1 raises an architectural choice between two separate networks, a single dense Transformer, and a Mixture-of-Transformers (MoT). Splitting action and world dynamics into separate backbones forfeits shared perceptual supervision and duplicates visual encoding and KV caches at deployment. Conversely, merging all roles into one dense Transformer risks implicit goal leakage (even when $g_t$ is omitted from the prediction input, shared weights, gradients, or attention to goal-conditioned action hidden states can still leak task intent) and prevents asymmetric capacity allocation across roles. We therefore adopt a single MoT backbone partitioned not by data modality, but by *causal role*: Perception, Action, and Prediction. In each layer, every expert maintains dedicated rank-128 adaptive layer normalization (adaLN), QKV/output projections, and a SwiGLU feed-forward network (FFN), interacting through shared multi-head self-attention. Deterministic, noise-free blocks ($O_t, G_t, Q, A_t$, and readout tokens) modulate adaLN with a fixed zero-noise timestep, preventing flow noise from perturbing deterministic representations, whereas noisy blocks ($A_t^\tau$ and $O_{t+H}^\tau$) use their respective branch flow timesteps (§4.3). Critically, noisy candidate actions $A_t^\tau$ and clean committed actions $A_t$ follow separate paths so goal-shaped action states never enter prediction. Matching Figure 3 and Figure 4, the sequence comprises six logical token blocks indexed by $0, \dots, 5$, routed to Perception (block 0), Action (blocks 1–3), and Prediction (blocks 4–5): $$\begin{equation}
\Big[\,
\overbrace{\,\underbrace{\vphantom{O_{t+H}^\tau} O_t}_{0}\,}^{\text{\vphantom{p}Perception}}
\,\Big|\,
\overbrace{\underbrace{\vphantom{O_{t+H}^\tau} G_t}_{1},\,
\underbrace{\vphantom{O_{t+H}^\tau} Q}_{2},\,
\underbrace{\vphantom{O_{t+H}^\tau} A_t^\tau}_{3}}^{\text{\vphantom{p}Action}}
\,\Big|\,
\overbrace{\underbrace{\vphantom{O_{t+H}^\tau} A_t}_{4},\,
\underbrace{O_{t+H}^\tau}_{5}}^{\text{\vphantom{p}Prediction}}
\,\Big],
\end{equation}$$ with additive attention mask $M_{p,q}$ (from query block $p$ to key block $q$): $$\begin{equation}
M_{p,q} = \begin{cases}
0, & \text{if } q \le p \text{ and } \neg\big(p \in \{4, 5\} \wedge q \in \{1, 2, 3\}\big), \\
-\infty, & \text{otherwise.}
\end{cases}
\end{equation}$$ Here $O_t$ denotes observation tokens, $G_t$ cached goal tokens, $Q$ learnable intent queries, $A_t^\tau$ noisy action tokens, $A_t$ clean committed-action tokens, and $O_{t+H}^\tau$ noisy consequence tokens, with per-branch flow timesteps $\tau$ (§4.3). Attention is bidirectional within each block and block-causal across blocks, except that blocks 4–5 are masked from blocks 1–3. This enforces three structural guarantees: perception stays goal-blind and reusable across both downstream experts; noisy actions cannot perturb the goal and intent tokens they read; and prediction depends on the goal solely through the clean committed-action bottleneck $A_t$, directly instantiating Equation 1. In the full block layout, readout tokens co-locate with $Q$ at block 2 and $O_{t+H}^\tau$ is split block-causally so terminal visual tokens $v_{t+H}^\tau$ attend to future proprioceptive tokens $s_{t+1:t+H+1}^\tau$ but not vice versa (Appendix A.4).

![](images/313b6debe7d42f9887811c9356b12c0ce592f3ad01bff7aa607b78c9eec984a1.webp)

Figure 4: **Block-attention mask of the PerAction core.** Rows (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>p</mi><annotation encoding="application/x-tex">p</annotation></semantics></math>) and columns (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>q</mi><annotation encoding="application/x-tex">q</annotation></semantics></math>) follow <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><msub><mi>O</mi><mi>t</mi></msub><mo>,</mo><msub><mi>G</mi><mi>t</mi></msub><mo>,</mo><mi>Q</mi><mo>,</mo><msubsup><mi>A</mi><mi>t</mi><mi>τ</mi></msubsup><mo>,</mo><msub><mi>A</mi><mi>t</mi></msub><mo>,</mo><msubsup><mi>O</mi><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow><mi>τ</mi></msubsup><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(O_t, G_t, Q, A_t^\tau, A_t, O_{t+H}^\tau)</annotation></semantics></math>; colored cells allow attention (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>M</mi><mrow><mi>p</mi><mo>,</mo><mi>q</mi></mrow></msub><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">M_{p,q}=0</annotation></semantics></math>), white cells mask it (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>−</mi><mi>∞</mi></mrow><annotation encoding="application/x-tex">-\infty</annotation></semantics></math>), and the dashed box highlights goal isolation: perception (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>O</mi><mi>t</mi></msub><annotation encoding="application/x-tex">O_t</annotation></semantics></math>) is goal-blind, action (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>G</mi><mi>t</mi></msub><mo>,</mo><mi>Q</mi><mo>,</mo><msubsup><mi>A</mi><mi>t</mi><mi>τ</mi></msubsup></mrow><annotation encoding="application/x-tex">G_t, Q, A_t^{\tau}</annotation></semantics></math>) is block-causal, and prediction (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>A</mi><mi>t</mi></msub><mo>,</mo><msubsup><mi>O</mi><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow><mi>τ</mi></msubsup></mrow><annotation encoding="application/x-tex">A_t, O^{\tau}_{t+H}</annotation></semantics></math>) cannot attend to the action branch.

#### Goal-Blind Perception Expert.

At each step, a frozen DINOv3 Vision Transformer ($16 \times 16$ patches) encodes three $192 \times 256$ RGB views (head, left wrist, and right wrist) using multi-layer feature calibration \[61\]: averaging non-affine LayerNorm outputs across seven intermediate-to-deep layers, broadcasting and adding the final-layer spatial mean to each patch token, and applying per-channel corpus standardization. Freezing the visual encoder establishes a stationary feature space for policy input, consequence prediction, and runtime verification, preventing representation drift or collapse in jointly trained latent targets. To preserve full spatial detail on the head view while compressing all three views into 288 visual tokens ($192\text{ head} + 2 \times 48\text{ wrist}$), we apply asymmetric $2 \times 2$ wrist compression: on the input side, each $2 \times 2$ wrist patch neighborhood is channel-concatenated ($4C$) and linearly projected to backbone width $D$; on the target side (for both consequence prediction $v_{t+H}$ and the auxiliary visual residual target $v_{t+H} - v_t$), each wrist view is compressed via channel-wise $2 \times 2$ spatial max-pooling into 48 tokens in native $C$-dimensional DINOv3 space. Concatenating the 288 visual tokens $v_t$ with a linearly projected proprioceptive token $s_t$ forms $O_t$, which Perception processes without goal access to produce a shared per-layer KV cache reused by both downstream experts.

#### Goal-Conditioned Action Expert.

Modeling the action factor in Equation 1, Action reads the shared perception KV cache and cached goal tokens $G_t$ to generate the $H$-step action chunk $\hat{a}_{t:t+H}$ via conditional flow matching \[88, 5\] (§4.3). Two attached modules play distinct architectural roles. First, *subgoal progress estimation* is indispensable for continuous autonomy: because nominal execution produces low physical surprise throughout, dedicated readout tokens at block 2 concurrently estimate subgoal progress $\hat{\rho}_t$ to flag stage completion (§4.3). Second, *intent queries* serve as an auxiliary foresight bottleneck that eases motor learning without test-time patch rollout. While goal-directed visual foresight aids generalization, co-denoising future visual patches with actions creates severe train–inference exposure bias (§5.6). Following compact query bottlenecks \[14\], we instead introduce 64 learnable intent queries $Q$ that are mapped deterministically by the backbone (masked from noisy action and prediction tokens) into a noise-free intent latent read unidirectionally by $A_t^\tau$. During training, a lightweight spatial cross-attention Query Decoder predicts the per-patch visual feature residual $v_{t+H} - v_t$ (MSE loss, §4.3), and is discarded at inference, retaining the representation benefit of foresight without deployment rollout bias (§5.6).

#### Goal-Isolated Prediction Expert.

Modeling the consequence factor in Equation 1, Prediction forecasts $O_{t+H} = (s_{t+1:t+H+1}, v_{t+H})$ in the same calibrated feature-and-state space via conditional flow matching (§4.3), conditioned solely on the shared perception KV cache and clean action tokens $A_t$ (ground-truth actions during training; final committed actions at deployment). Predicting only the terminal visual frame avoids per-frame video synthesis while remaining sufficient for runtime verification, and operating directly in frozen DINOv3 space eliminates pixel decoding at deployment. Crucially, we run 1-step flow denoising online not merely for speed: under mild uncertainty, 1-step integration estimates the minimum-MSE (MMSE) conditional expectation, yielding lower online feature-verification error than multi-step sampling (which draws one sharp sample prone to slight spatial mismatch; multi-step decoding is reserved for offline visualization, Appendix B.3). Because Equation 3 blocks prediction gradients from entering Action or Cognition-Sys1, co-training consequence prediction incurs no statistically significant penalty on action accuracy (§5.6).

max width=

|  |  | **MoT** | **FFN** | **Cognition-Sys1** | **PerAction** | **Latency (ms)** $\downarrow$ |  |
|:---|:--:|:--:|:--:|:--:|---:|:--:|:--:|
| 7-8 **Tier** | **Visual Encoder** | $D \times L$ **(Heads)** | **Mult.** | **(Cached Outside Loop)** | **Params** | **Action** | **Loop** |
| `nano` | DINOv3 ViT-B/16 | $768 \times 16$ (12) | $4/6/2$ | `HY-Embodied-0.5`, (4B total, 2.2B active) | 0.47B | 7.8 | 9.7 |
| `s` | DINOv3 ViT-L/16 | $1024 \times 28$ (16) | $4/6/2$ |  | 1.46B | 17.5 | 20.6 |
| `m` | DINOv3 ViT-L/16 | $1664 \times 28$ (26) | $4/6/2$ |  | 3.26B | 28.1 | 34.9 |

#### Model Family and Latency.

Table 1 summarizes our three PerAction tiers, `nano` (0.47B), `s` (1.46B), and `m` (3.26B), counting all control-loop parameters executed per step (including frozen DINOv3). Across tiers, asymmetric SwiGLU FFN multipliers (4/6/2 for Perception, Action, and Prediction) concentrate capacity on motor generation while keeping consequence prediction lightweight. Because $G_t$ is cached outside the control loop, any PerAction tier pairs freely with any Cognition-Sys1 encoder, decoupling motor precision from semantic capacity (§5.4). On an RTX 5090 D v2, pure model-forward medians span 7.8–28.1 ms for 4-step action generation and 9.7–34.9 ms for the full perception–action–prediction loop, well inside the $66.7$ ms budget for $\ge 15$ Hz operation.

## 3.4 Event-Driven Escalation

#### Two-Stage Non-Blocking Execution.

During training, all three experts run in a single forward pass on ground-truth actions. At deployment, each control step splits into two non-blocking stages so consequence prediction never blocks actuation and always evaluates what the robot actually executes. Stage 1 encodes $O_t$, populates Perception’s per-layer KV cache, and runs Action under $G_t$ to emit subgoal progress and an action proposal. The robot-side control layer then arbitrates the final committed action chunk (applying velocity limits, body-part locks, or alignment trajectories during execution, and overriding actuation with stationary hold $a = 0$ during standby $g_t = \varnothing$) and dispatches it immediately. Stage 2 then runs Prediction on this arbitrated committed action (skipping the train-only Query Decoder) off the actuation critical path, preventing false alarms whenever robot-side arbitration modifies a raw proposal while keeping runtime overhead low (Table 1, §5.4). Note the two distinct cache lifetimes: $G_t$ persists across multiple control steps for the active subgoal, whereas Perception’s KV cache is reused only between Stage 1 and Stage 2 of the same step before refreshing on live observations next step.

#### Event Trigger.

Once the $H$-step ($1.0$ s) prediction horizon matures, the Event Trigger compares forecasted consequences against realized observations via standardized visual and proprioceptive deviations, absorbing expected outcomes locally and escalating via the Trigger Router only upon anomalies or subgoal completion (Figure 3). During active execution, deviations above fixed thresholds flag physical anomalies, while high predicted progress signals manipulation completion (navigation checks geometric base-pose arrival). During standby, a sliding-window quantile over recent quiet visual deviations adapts the threshold to gradual lighting shifts once a cold-start baseline accumulates. In both regimes, PerAction reports physical evidence of surprise or completion, leaving Cognition-Sys2 to adjudicate task relevance and update or clear subgoals (§3.2), with Cognition-Sys1 refreshing $G_t$ upon subgoal switches. Complete trigger rules, keyframe capture, rollout pairing, and thresholds are detailed in Algorithm 1 (Appendix A.3).

# 4 Data and Training

## 4.1 Cross-Embodiment Pre-Training Corpus

Because the PerAction core is trained from scratch rather than initialized from a pre-trained video generator, its architecture and scale are decoupled from any inherited backbone (§3.3). To populate this capacity with broad sensorimotor experience, we curate a cross-embodiment pre-training corpus spanning 17 data sources and 2,934,783 episodes (Table 2; scaling verified in §5.5). The corpus combines 8 real-robot manipulation datasets (our in-house X-Trainer v0/v1 collections alongside 6 public corpora \[43, 7, 34, 16, 22, 20\]), 6 simulation sources across diverse embodiments \[19, 44, 13\], and 3 Universal Manipulation Interface (UMI) \[72\] egocentric human manipulation datasets (our in-house UMI collection \[39\], DAS Ego-Finger \[76\], and RealOmni-Open \[77\]).

max width=

| **Source** | **Type** | **Episodes** | **Raw h** | **Kept h** | **Effective h** | **Weight** | **Share** |
|:---|:---|---:|---:|---:|---:|---:|---:|
| DAS Ego-Finger \[76\] | Human (UMI) | 264,602 | 10,153 | 9,806 | 8,176 | 10.40 | 16.1% |
| UMI (in-house) \[39\] | Human (UMI) | 958,936 | 9,021 | 8,593 | 8,249 | 9.97 | 15.5% |
| RealOmni-Open \[77\] | Human (UMI) | 667,985 | 9,254 | 5,702 | 4,707 | 8.00 | 12.4% |
| ABC-130K \[43\] | Real robot | 117,827 | 3,209 | 3,150 | 2,976 | 6.23 | 9.7% |
| AgiBot World Beta \[7\] | Real robot | 157,524 | 2,616 | 1,983 | 1,869 | 5.36 | 8.3% |
| MolmoAct2-BimanualYAM \[34\] | Real robot | 32,245 | 704 | 631 | 542 | 2.78 | 4.3% |
| X-Trainer v1 (in-house) | Real robot | 59,525 | 668 | 612 | 486 | 2.71 | 4.2% |
| Galaxea Open-World \[16\] | Real robot | 22,412 | 538 | 395 | 308 | 2.43 | 3.8% |
| GM-100 (Cobot Magic) \[22\] | Real robot | 15,982 | 201 | 171 | 158 | 1.46 | 2.3% |
| RoboCOIN (AgileX) \[20\] | Real robot | 13,397 | 96 | 83 | 76 | 1.03 | 1.6% |
| X-Trainer v0 (in-house) | Real robot | 8,538 | 91 | 78 | 71 | 1.00 | 1.6% |
| InternData-A1 (ARX Lift-2) \[19\] | Simulation | 236,191 | 1,516 | 1,237 | 1,093 | 4.08 | 6.3% |
| InternData-A1 (Split Aloha) \[19\] | Simulation | 202,803 | 1,508 | 1,280 | 1,159 | 4.07 | 6.3% |
| InternData-A1 (Franka) \[19\] | Simulation | 120,263 | 669 | 645 | 581 | 2.71 | 4.2% |
| InternData-A1 (Genie-1) \[19\] | Simulation | 50,638 | 175 | 136 | 108 | 1.39 | 2.2% |
| RoboDojo \[44\] | Simulation | 3,465 | 21 | 19 | 19 | 0.47 | 0.7% |
| RoboTwin 2.0 (clean) \[13\] | Simulation | 2,450 | 9 | 8 | 8 | 0.33 | 0.5% |
| **Total** |  | **2,934,783** | **40,448** | **34,531** | **30,585** | **64.42** | **100.0%** |

Table 2: **Cross-embodiment pre-training data mixture.** Kept hours count non-idle execution segments; effective hours further exclude episodes flagged during curation (§4.2). Sampling weights scale approximately as $\sqrt{\text{hours}}$ (computed before final curation and normalized to X-Trainer v0 $= 1.0$), yielding the listed sampling shares. Totals and category shares are computed from unrounded values and may differ slightly from column sums due to rounding.

After idle trimming and curation (§4.2), the 40,448 raw hours yield 30,585 effective hours comprising egocentric human manipulation (21,132 h, 69.1%), real-robot trajectories (6,486 h, 21.2%), and simulation (2,968 h, 9.7%). Weighting sources by $\sqrt{\text{hours}}$ prevents abundant human data from overwhelming robot embodiments, rebalancing the sampled mixture to 44.0% human UMI, 35.7% real robot, and 20.3% simulation. Within each source, tasks are sampled with probability proportional to the square root of their sample count so high-frequency template tasks do not dominate gradient updates.

## 4.2 Unified Slot Alignment and Data Curation

#### Standardized State–Action Slot Representation.

To unify heterogeneous degrees of freedom (DoF) and kinematics across single-arm, bimanual, wheeled-humanoid, and human-hand datasets, all trajectories are resampled to a 15 Hz control grid ($H=15$ steps, $1.0$ s horizon) and mapped into a standardized 100-D whole-body state–action vector with dedicated semantic slots for arms, end-effectors, grippers, dexterous hands, torso, head, and mobile base (Table 8, Appendix A.1). End-effector and head pose actions are expressed as deltas in the current end-effector (or head) frame for embodiment-invariant local geometry, whereas end-effector pose states remain in the robot root frame to retain global workspace posture. Continuous channels use per-dimension soft-tail z-score normalization (linear within $\pm 5\sigma$ and smoothly bounded beyond) so rare teleoperation outliers do not distort normal motion ranges, and a binary slot mask restricts supervision to each embodiment’s active DoFs, preventing absent channels (*e.g.*, a missing mobile base) from being conflated with zero-velocity commands (Appendix B.4).

#### Automated Data Doctor and Instruction Curation.

Every pre-training source undergoes an offline 29-rule Data Doctor audit before indexing, flagging non-finite values, coordinate or rotation corruption, tracking discontinuities, high-frequency jitter, timestamp drift, missing gripper actuation on grasp tasks, and failed or abnormally long demonstrations. Rather than discarding entire episodes that contain mid-task pauses or localized glitches, we slice trajectories into valid non-idle segments in which no 1.0 s window exceeds 50% stationary frames or overlaps flagged frames; this slicing preserves usable multi-minute demonstrations while preventing policies from learning to freeze. At the visual and language levels, the pipeline filters out corrupted, black, or blurry videos and cleans all 12.1M unique episode- and segment-level instructions by stripping broken template placeholders, camera-motion-only captions, and redundant step repetitions.

## 4.3 Training Objectives and Regularization

In each training step, all three experts are jointly optimized under a branch-structured objective that mirrors the factorization in Equation 1: $$\begin{equation}
\mathcal{L}_{\mathrm{total}} =
\underbrace{\lambda_{\mathrm{act}} \mathcal{L}_{\mathrm{act}} + \lambda_{\mathrm{int}} \mathcal{L}_{\mathrm{int}} + \lambda_{\mathrm{prog}} \mathcal{L}_{\mathrm{prog}} + \lambda_{\mathrm{subgoal}} \mathcal{L}_{\mathrm{subgoal}}}_{\text{Action branch}}
+
\underbrace{\lambda_{\mathrm{vis}} \mathcal{L}_{\mathrm{vis}} + \lambda_{\mathrm{state}} \mathcal{L}_{\mathrm{state}}}_{\text{Prediction branch}}.
\end{equation}$$ All three generative terms ($\mathcal{L}_{\mathrm{act}}, \mathcal{L}_{\mathrm{vis}}, \mathcal{L}_{\mathrm{state}}$) share the same conditional flow-matching velocity loss \[88\]: $$\begin{equation}
\mathcal{L}_{\mathrm{FM}}(x \mid c) = \mathbb{E}_{\tau,\, \epsilon}\big[w(\tau)\,\lVert u_\theta(x^\tau, \tau \mid c) - (x - \epsilon) \rVert_2^2\big], \qquad x^\tau = (1 - \tau)\epsilon + \tau x,
\end{equation}$$ where $\epsilon \sim \mathcal{N}(0, I)$, $\tau \in [0, 1]$, $u_\theta$ is the expert’s velocity predictor, and $w(\tau)$ applies Bell-Shaped Mean-Normalized Timestep Weighting (BSMNTW) \[91\]. Following the block-attention mask (Equation 3), $\mathcal{L}_{\mathrm{act}}$ targets action chunks $a_{t:t+H}$ conditioned on perception, cached goal tokens, and the deterministic intent latent, whereas $\mathcal{L}_{\mathrm{vis}}$ and $\mathcal{L}_{\mathrm{state}}$ target future visual features $v_{t+H}$ and proprioceptive states $s_{t+1:t+H+1}$ conditioned solely on perception and clean actions. Squared errors are averaged over active embodiment slots for actions and states, and over visual tokens for vision. For the remaining action-branch terms, $\mathcal{L}_{\mathrm{int}}$ applies an MSE loss to the Query Decoder’s per-patch visual residual $v_{t+H} - v_t$, $\mathcal{L}_{\mathrm{prog}}$ supervises subgoal progress via 21-bin two-hot cross-entropy over normalized episode progress in $[0, 1]$, and $\mathcal{L}_{\mathrm{subgoal}}$ aligns an auxiliary train-only subgoal readout token (co-located at block 2) with a frozen 0.6B pretrained text-embedding teacher via InfoNCE (temperature $0.07$); $\mathcal{L}_{\mathrm{subgoal}}$ is enabled only during Stage 2 post-training to anchor language semantics against overfitting on smaller target-embodiment datasets. By Equation 3, gradients from $\mathcal{L}_{\mathrm{vis}}$ and $\mathcal{L}_{\mathrm{state}}$ update only the Prediction and shared Perception experts, never the Action Expert or Cognition-Sys1.

To accelerate convergence and suppress shortcut learning, we combine three regularization techniques:

- **Modality-differentiated timestep shifting:** Drawing independent base samples $u \sim \mathcal{U}(0, 1)$ for the action and prediction branches, we warp flow timesteps via $\tau = u / (s - (s - 1)u)$ \[74\] so larger shift factors $s$ concentrate training near high-noise levels ($\tau \to 0$). We apply a larger shift to high-dimensional DINOv3 visual flows ($s=12.0$ in pre-training, $10.0$ in post-training) than to lower-dimensional action and state flows ($s=5.0$). Within the prediction branch, future proprioceptive states and terminal visual features share the same base draw $u$ before modality-specific shifting yields separate noise levels, while the Prediction Expert’s adaLN layers condition on the visual flow timestep.

- **Visual–proprioceptive observation masking:** We randomly mask 20% of current visual tokens in $2 \times 2$ spatial blocks (probability $0.5$) and drop the proprioceptive state token $s_t$ (replacing it with a learned null token at 20% probability in pre-training and 10% in post-training). Retained active state channels also receive mild Gaussian noise $\mathcal{N}(0, 0.01^2)$ during pre-training (zero in post-training), discouraging identity-copy shortcuts and reinforcing learned action sensitivity (Equation 1).

- **Absent-camera attention masking:** We drop individual camera views with 5% probability and mask absent views out of self-attention keys so a single pre-trained model generalizes across diverse camera layouts.

## 4.4 Pre-Training and Post-Training Recipes

We train Apexio-1.0 in two stages; optimizer settings, schedules, and per-run configurations are detailed in Appendix A.2 (Table 9).

#### Stage 1: Cross-Embodiment Pre-Training.

We train the PerAction core and Query Decoder from scratch for 1 epoch (in `bf16` with ZeRO-2) under AdamW and a cosine learning-rate schedule peaking at $2.8 \times 10^{-4}$ (5% warmup), with loss weights $\lambda_{\mathrm{act}}=1.0$, $\lambda_{\mathrm{int}}=\lambda_{\mathrm{vis}}=\lambda_{\mathrm{state}}=0.5$, $\lambda_{\mathrm{prog}}=0.1$, and $\lambda_{\mathrm{subgoal}}=0$. For the released Apexio-1.0 family (`nano`, `s`, and `m` paired with `HY-Embodied-0.5` as Cognition-Sys1), we freeze the VLM vocabulary embedding table and apply a $0.1\times$ learning-rate multiplier to adapt visual–semantic readout without eroding pre-trained open-world knowledge. Real-robot AgiBot G2 checkpoints pre-train on the full 30.6k effective-hour corpus, whereas RoboTwin 2.0 models and controlled Cognition-Sys1 ablations (§5.4) train on the 10k kept robot-hour mixture, and data-scaling runs (§5.5) sweep 3k–20k hours with a frozen `UMT5-small-trim32k` encoder (Table 9).

#### Stage 2: Target-Embodiment Post-Training.

To adapt to a target robot without carrying unused capacity, we slice the pre-trained 100-D state–action projections to the overlapping semantic slots and randomly initialize projections for any new robot-specific channels (*e.g.*, wrist force–torque channels on AgiBot G2). We raise the visual dynamics weights to $\lambda_{\mathrm{int}}=\lambda_{\mathrm{vis}}=1.5$ to sharpen target-scene foresight and verification, and enable $\lambda_{\mathrm{subgoal}}=0.05$ under a cosine schedule. On RoboTwin 2.0, we fine-tune models in bimanual joint space for 20,000 steps (peak learning rate $1.4 \times 10^{-4}$). On AgiBot G2, we fine-tune the `s`-tier checkpoint for 6 epochs (peak learning rate $1.0 \times 10^{-4}$) on our 1,183-trajectory, 6.95 h day/night multi-skill dataset, where active-slot masking decouples mobile navigation (base active, upper body held) from bimanual manipulation (arms and grippers active, base held).

# 5 Experiments

Our experiments evaluate Apexio-1.0 from end-to-end continuous operation through its two cross-tier contracts down to the PerAction core around five questions:

1.  Can the stratified architecture define task boundaries autonomously in continuous real-world operation while balancing responsiveness and cognitive cost? (§5.2)

2.  Can bottom-up escalation from goal-isolated consequence predictions and progress reliably determine when to wake Cognition-Sys2 across execution and standby? (§5.3)

3.  Does cached top-down delegation keep control latency independent of cognitive model scale, and how should Cognition-Sys1 goal tokens be read out and co-trained? (§5.4)

4.  Does the PerAction core scale across cross-embodiment data and model sizes into a strong manipulation foundation, and how far can richer top-down guidance push it? (§5.5)

5.  Which auxiliary foresight and pre-training choices inside the PerAction core matter, and does co-training goal-isolated consequence prediction degrade action quality? (§5.6)

## 5.1 Experimental Setup

#### Real-World Continuous Operation (`Tea-room-Dynamic`).

We evaluate continuous interactive operation in a real tea room using an AgiBot G2 wheeled humanoid (dual 7-DoF arms, parallel-jaw grippers, omnidirectional mobile base, and head plus dual wrist RGB cameras). Starting from a home standby position, Cognition-Sys2 manages the standing continuous-operation instruction and all runtime Event Trigger escalations: *keep the tea room tidy: after someone uses the sink, wait until they leave and go check; if the sink was not used, do not go; move any cup on the front edge of the sink to the right side and wipe stains off the counter; return home and stand by when done or if nothing needs doing.* Under this single standing goal, the right behavior alternates among multi-step cleanup, inspection only, and inaction, exposing two errors hidden by episodic benchmarks: acting when unwarranted and missing warranted interventions. Each standard trial comprises four sequential rounds:

- **Rounds 1 & 2 (Negative / Pass-by):** An actor walks past the sink to the refrigerator (Round 1) and walks back out (Round 2) without using the sink; the robot must remain at home without issuing skills.

- **Round 3 (Positive / Cleanup required):** The actor pours liquid stains onto the counter, places a cup on the front edge of the sink, and leaves; the expected sequence is `navigate_to_sink` $\to$ `put_cup_right_of_sink` $\to$ `wipe_stains` $\to$ `navigate_to_home_position` (8-minute limit from entry).

- **Round 4 (Positive / Inspection only):** The actor uses the sink without disturbing the counter and leaves; the expected sequence is `navigate_to_sink` $\to$ `navigate_to_home_position` (5-minute limit from departure).

Cognition-Sys2 chooses among six candidate skills, two of which are distractors (`navigate_to_sink_left` and `tidy_wooden_box`). Across all methods, a scripted alignment routine brings the robot to each skill’s calibrated start pose if not already within tolerance and stationary, and aligns the base to the target pose once a navigation skill enters its arrival tolerance (§3.4); stopping more than 0.5 m from the target fails the round. A trial succeeds only if all rounds pass without operator intervention.

We evaluate 3 scheduling paradigms $\times$ 20 trials using the same Cognition-Sys2 VLM (GPT-6 Astra at reasoning effort `low`): (1) Apexio-1.0 (`s` tier with a 2B embodied post-trained VLM as Cognition-Sys1), waking Cognition-Sys2 via the Event Trigger (§3.4) with 15 Hz skill execution; (2) Fixed-period agent, polling Cognition-Sys2 every 5 s; and (3) Harness VLA (adapted from \[46\]), waking Cognition-Sys2 at skill boundaries and polling every 5 s during standby. Both agentic baselines execute skills with a fine-tuned $\pi_{0.5}$ policy; Cognition-Sys2 call and token rates thus reflect scheduling directly, whereas task success also reflects executor differences. To test long-horizon stability without episode resets or memory clearing, we further run 30-minute continuous sessions ($n=3$ per method), repeating the four-round cycle three times consecutively (12 rounds, 9 visits per run).

#### Real-Robot Subtasks.

In the same environment, we bypass Cognition-Sys2 by sending single-skill instructions directly to Cognition-Sys1, evaluating the same six skills from `Tea-room-Dynamic` individually: three mobile navigation subtasks (*Move to sink*, *Move to home*, *Move left*) and three bimanual manipulation subtasks (*Put cup right*, *Wipe stain*, *Tidy box*). Each model runs 20 daytime trials (before 18:00) and 20 nighttime trials (after 18:00, under indoor lighting shifts), totaling 40 trials per skill (240 per model) under identical initial pose perturbations ($\pm 10$ cm base $xy$, $\pm 5^\circ$ yaw, $\pm 5$ cm object position). Navigation is scored programmatically against strict terminal tolerances (planar error $\le 20$ cm, yaw $\le 10^\circ$, linear speed $\le 5$ cm/s, angular speed $\le 5^\circ$/s), and manipulation by human evaluation. We compare the same AgiBot G2 Apexio-1.0 checkpoint (§4.4) against $\pi_{0.5}$ \[10\], LingBot-VLA 2.0 \[45\], and LaWAM \[40\], all fine-tuned for 6 epochs (global batch size 128) on the same 1,183-trajectory (6.95 h) AgiBot G2 dataset.

#### Bimanual Multi-Task Simulation (RoboTwin 2.0).

On RoboTwin 2.0 (50 bimanual tasks on Aloha-AgileX, `clean-only` protocol \[13\]), single-task instructions route directly to Cognition-Sys1 (except in the generative Cognition-Sys2 setting of §5.5); models are post-trained on 50 clean demonstrations per task and evaluated in both Clean-to-Clean (C2C) and domain-randomized Clean-to-Random (C2R) scenes. The 8 h of RoboTwin 2.0 (clean) data included in Stage 1 (Table 2) consists strictly of these 50 clean demonstrations per task, containing no test episodes or randomized scenes. For controlled ablations, we report task-averaged success rates (%), differences in pp, and the paired $t$-statistic over the 50 per-task differences $\delta$, $z = \bar{\delta} / (\mathrm{SD}(\delta)/\sqrt{50})$ (denoted $z$ to avoid confusion with time step $t$).

## 5.2 Does the Stratified Architecture Balance Responsiveness and Cost?

To answer Q1, we run `Tea-room-Dynamic` end-to-end and compare Apexio-1.0 against the Fixed-period agent and Harness VLA on task completion and Cognition-Sys2 cost across standard 4-round trials and 30-minute reset-free sessions (Table 3). We analyze the underlying wake-up signals of the same runs next in §5.3.

max width=

|  | **Task Completion** |  | **Cognition-Sys2 Cost (/min)** |  |  |  |
|:---|:--:|:--:|:--:|---:|---:|---:|
| 2-3 (lr)5-7 **Configuration** | **Success (%)** $\uparrow$ | **Rounds** $\uparrow$ | **Decision F1 (%)** $\uparrow$ | **Calls** $\downarrow$ | **Standby** $\downarrow$ | **Input Tokens** $\downarrow$ |
| *Standard 4-round benchmark ($n=20$ trials per configuration)* |  |  |  |  |  |  |
| **Hy-Embodied-Apexio-1.0** | **95** (19/20) | **3.95** / 4 | **100** | **2.96** | **3.20** | **18,294** |
| Fixed-period agent (5 s $\cdot$ $\pi_{0.5}$) | **95** (19/20) | **3.95** / 4 | **100** | 11.32 | 11.93 | 71,585 |
| Harness VLA (Skill end + 5 s $\cdot$ $\pi_{0.5}$) | 80 (16/20) | 3.60 / 4 | 97 | 6.94 | 11.24 | 44,595 |
| *30-minute continuous operation (12 rounds = 3 cycles, $n=3$ runs per configuration)* |  |  |  |  |  |  |
| **Hy-Embodied-Apexio-1.0** | **100** (3/3) | **12.00** / 12 | **100** | **2.50** | **3.60** | **15,325** |
| Fixed-period agent (5 s $\cdot$ $\pi_{0.5}$) | 67 (2/3) | 9.00 / 12 | **100** | 11.39 | 11.98 | 72,565 |
| Harness VLA (Skill end + 5 s $\cdot$ $\pi_{0.5}$) | 33 (1/3) | 11.00 / 12 | **100** | 6.96 | 11.15 | 44,796 |

#### Task Completion and Cognition-Sys2 Invocation Cost.

On the standard 4-round benchmark (Table 3), Apexio-1.0 matches the Fixed-period agent at 95% trial success (19/20) and outperforms Harness VLA (80%), achieving 100% decision F1 across all 40 positive and 40 negative rounds. Despite waking Cognition-Sys2 far less often, it matches polling responsiveness: median reaction time from actor departure to `navigate_to_sink` dispatch is 8.9 s in Round 3 and 8.5 s in Round 4, comparable to Fixed-period polling (8.3 s and 9.0 s) and Harness VLA (8.1 s and 7.8 s). Yet it requires a median of only 28 Cognition-Sys2 calls per trial, versus 96 for Fixed-period polling and 60 for Harness VLA. Event-driven escalation thus cuts call and input-token rates by 74% relative to Fixed-period polling and by 57% and 59%, respectively, relative to Harness VLA. During standby, where Harness VLA still polls every 5 s, Apexio-1.0 reduces the call rate by 73% and 72% relative to the two baselines.

#### 30-Minute Long-Horizon Continuous Operation.

Over 12 consecutive rounds without resets (bottom block of Table 3), Apexio-1.0 completes all 3 runs (36/36 rounds) with 100% wake-up recall over 54 entry/exit events and 91% presence precision (§5.3), whereas the Fixed-period agent and Harness VLA pass 2/3 and 1/3 runs. Because all three methods maintain 100% decision F1 across reached rounds, end-to-end session completion reflects low-level executor differences alongside scheduling (§5.1); directly isolating cognitive cost, Apexio-1.0 requires a median of 75 Cognition-Sys2 calls per session ($\sim 0.46\text{M}$ input tokens), using 77% fewer total input tokens than Fixed-period polling (309 calls, $\sim 1.97\text{M}$) and 64% fewer than Harness VLA (198 calls, $\sim 1.27\text{M}$). Its per-minute call and token rates (2.50 and 15,325) remain below the standard 4-round trials (2.96 and 18,294), showing no drift over 30 minutes.

## 5.3 Can Bottom-Up Escalation Determine When to Wake Cognition?

To answer Q2, we dissect the wake-up signals from the `Tea-room-Dynamic` runs of §5.2 (Figure 5) alongside the internal predictions that drive them (Figure 6): standby alignment with human activity, wake-up composition across execution and standby, and spatial, causal, and standby goal-isolation properties of the Prediction Expert.

![](images/eaee32e148a37b092ec7d1f3ae1043f16da9bb01034107ad18fdcc5d491ed562.webp)

Figure 5: **Event-driven, on-demand wake-up of Cognition-Sys2 on `Tea-room-Dynamic`.** **(a)** Cognition-Sys2 calls (ticks) over one standard trial per method, with each track normalized to its own trial duration; each trial is the successful run whose call count is closest to the method’s median (27 calls for Apexio-1.0 vs. its 20-trial median of 28), and shading marks operator-marked actor presence and skill execution. **(b)** Standby presence precision over the 20 standard trials, i.e., the fraction of standby wake-ups within <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">[</mo><mtext mathvariant="normal">entry</mtext><mo>−</mo><mn>10</mn><mrow><mspace width="0.333em"></mspace><mtext mathvariant="normal"> s</mtext></mrow><mo>,</mo><mspace width="0.167em"></mspace><mtext mathvariant="normal">departure</mtext><mo>+</mo><mn>10</mn><mrow><mspace width="0.333em"></mspace><mtext mathvariant="normal"> s</mtext></mrow><mo stretchy="false" form="postfix">]</mo></mrow><annotation encoding="application/x-tex">[\text{entry}-10\text{ s},\, \text{departure}+10\text{ s}]</annotation></semantics></math>; all configurations wake within <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>±</mi><mn>10</mn></mrow><annotation encoding="application/x-tex">\pm 10</annotation></semantics></math> s of every entry and exit (100% event recall). **(c)** Sources of the 443 Event-Trigger escalations in the 20 standard Apexio-1.0 trials: consequence discrepancies (402) and predicted subgoal completion (41); navigation-arrival, Cognition-Sys2 follow-up, and task-issuance calls do not pass through the Event Trigger and are excluded.

#### Standby Event Detection.

On the standard 4-round benchmark (Figure 5a–b), Apexio-1.0 detects all 122 human entry/exit events, including those of one unscripted extra visit, within $\pm 10$ s (median offset $0.1$ s from manual marks) and reaches 53% wake F1 (matching wake-ups to entry/exit marks one-to-one within $\pm 10$ s), versus 20%–21% under polling. Extra wake-ups between entry and exit track the actor moving inside the room rather than firing on empty scenes: 95% of Apexio-1.0’s standby wake-ups fall within human-presence windows, versus 56%–57% for the polling baselines (which simply reflect the fraction of standby time a person is present).

#### Wake-Up Composition across Execution and Standby.

Breaking down all 580 Cognition-Sys2 calls across the 20 standard trials confirms that savings come from the core’s own signals rather than auxiliary rules. Event-Trigger escalations from consequence discrepancies (402, 91%) and predicted subgoal completion (41, 9%; Figure 5c) drive 76% of all calls; navigation arrival (14%), Cognition-Sys2 follow-up checks (6%), and initial task issuance (3%) account for the rest. During standby, 311 discrepancy wake-ups track actor visits and trigger `navigate_to_sink` 35 times once a visit warrants inspection. During execution, the 91 discrepancy wake-ups (90 logged decisions; 1 API error) never fire during rigid cup placement (0 calls), instead concentrating on contact-rich deformable wiping (63 calls, where surface contact induces high variance in the robot’s six-axis force–torque state channels) and mobile navigation (28 calls, of which 22 flag nearby bystanders and 2 flag transient head-camera glitches). This split highlights the complementarity of the two escalation signals and the division of labor between tiers: physical surprise does not automatically imply task failure (benign wiping contact or a seated bystander yields `continue` in 85/90 logged decisions, while an approaching bystander or camera glitch triggers safety `hold` in 4/90 and `resume` in 1/90 once clear, whereas the 63 wiping wake-ups also reflect the lack of native compliant force control to absorb benign contact variance locally). Conversely, nominal execution produces low physical surprise throughout, so 40 of the 41 predicted-progress wake-ups directly trigger subgoal transitions. The 30-minute runs exhibit the same breakdown (145 discrepancy, 18 progress, 36 arrival, 25 follow-up, and 3 task-issuance wake-ups among 227 calls).

![](images/07244a943b1ea162430859bee4ddc003903a7c6475fd27aaea39eab16b50d010.webp)

Figure 6: **Inside the goal-isolated Prediction Expert on real tea-room trials.** **(a)** Qualitative 1-step (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi><mo>=</mo><mn>15</mn></mrow><annotation encoding="application/x-tex">H=15</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math> s) visual feature predictions across four regimes: normal manipulation (right wrist, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>6</mn><mo>×</mo><mn>8</mn></mrow><annotation encoding="application/x-tex">6\times 8</annotation></semantics></math> patches), normal navigation (head camera, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>12</mn><mo>×</mo><mn>16</mn></mrow><annotation encoding="application/x-tex">12\times 16</annotation></semantics></math> patches), stationary standby (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">a=0</annotation></semantics></math>) upon human entry, and an execution anomaly during return navigation (bystander leaning near the right arm, triggering a safety `hold` at `state_err` <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>=</mo><mn>16.9</mn></mrow><annotation encoding="application/x-tex">= 16.9</annotation></semantics></math>). Each row fits one shared 3-D principal component analysis (PCA) basis across <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><msub><mi>v</mi><mi>t</mi></msub><mo>,</mo><msub><mover><mi>v</mi><mo accent="true">̂</mo></mover><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow></msub><mo>,</mo><msub><mi>v</mi><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow></msub><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(v_t, \hat{v}_{t+H}, v_{t+H})</annotation></semantics></math> and overlays per-patch cosine error (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>−</mo><mi mathvariant="normal">cos</mi></mrow><annotation encoding="application/x-tex">1-\cos</annotation></semantics></math>) on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">G</mi><mi mathvariant="normal">B</mi></mrow><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow></msub><annotation encoding="application/x-tex">\mathrm{RGB}_{t+H}</annotation></semantics></math> under a shared color scale for the static copy baseline and the Prediction Expert; corner badges report feature MSE and top-10% patch cosine error (`vis_err`). **(b)** Action counterfactuals on the same observation <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>o</mi><mi>t</mi></msub><annotation encoding="application/x-tex">o_t</annotation></semantics></math> (Row 2) under the executed action <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow></msub><annotation encoding="application/x-tex">a_{\mathrm{real}}</annotation></semantics></math>, a stationary hold action <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">a=0</annotation></semantics></math>, and the SE(3)-reversed action <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">v</mi></mrow></msub><annotation encoding="application/x-tex">a_{\mathrm{rev}}</annotation></semantics></math>, alongside the goal-isolation zero-leakage check (maximum output difference of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math> across extreme <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>G</mi><mi>t</mi></msub><annotation encoding="application/x-tex">G_t</annotation></semantics></math> perturbations). **(c)** Quantitative counterfactual causality across 533 real-robot execution windows (all-camera visual cosine distance and actuated kinematic state MSE on a log scale; dashed lines mark the static copy baseline).

#### Spatial Localization of Ego-Motion and Surprises.

Wake-up statistics alone do not verify whether the Prediction Expert models action-conditioned dynamics or merely performs frame differencing. Figure 6a dissects its 1-step ($1.0$ s) latent visual predictions across four real tea-room regimes. During normal manipulation and navigation (Rows 1–2), conditioning on committed actions absorbs ego-motion: joint-PCA maps track wrist-view cup release and head-view counter rotation onto the realized future $v_{t+H}$, reducing visual feature MSE to $0.48\times$ and $0.32\times$ of the static copy baseline ($0.55 \to 0.27$ and $0.91 \to 0.29$). During stationary standby ($a=0$, Row 3), background regions remain dark whereas cosine error localizes onto the entering person (`vis_err` $= 0.76$). During return navigation when a bystander leans close to the arm (Row 4), the same frame suppresses ego-motion error on the background pillar ($0.75 \to 0.45$ MSE) yet preserves high error on the intruding person alongside a contact-wrench spike (`state_err` $= 16.9$), triggering a safety `hold`.

#### Action Causality, Zero Goal Leakage, and Standby Goal-Isolation Ablation.

Counterfactual interventions directly test the two asymmetric requirements of Equation 1, learned action sensitivity and structural goal invariance (Figure 6b–c). Holding $o_t$ fixed across 533 real-robot execution windows, all-camera visual cosine distance and actuated kinematic state MSE both increase monotonically from $a_{\mathrm{real}}$ to $a_{\mathrm{hold}}=0$ and SE(3)-reversed $a_{\mathrm{rev}}$: $a_{\mathrm{real}}$ beats $a_{\mathrm{rev}}$ on 94.6% of windows for vision and 99.6% for kinematics, with up to $99\times$ higher navigation state MSE under reversed actions. Replacing the cached goal tokens $G_t$ with cross-skill prompts and frames, zero tensors, or $\mathcal{N}(0, 1000^2)$ noise yields an exact $0.0$ maximum absolute output difference across both 1-step and 4-step visual and state rollouts, versus $2.00$ for the goal-conditioned Query Decoder, confirming strict block-mask goal isolation.

To test why goal isolation matters operationally during goal-free standby ($g_t = \varnothing$), we compare the goal-isolated Prediction Expert ($a = 0$) against the Action branch’s goal-conditioned, action-free Query Decoder over the same continuous tea-room recordings (full 5,352-step aligned traces in Figure 9, Appendix B.1). Lacking an action input when no subgoal is active, the goal-conditioned baseline suffers an elevated empty-scene error floor of $0.471 \pm 0.030$ (higher than its $0.218$ error during active cup placement), leaving only a narrow $1.29\times$ event peak-to-threshold margin on human visits. Conditioning the goal-isolated Prediction Expert on stationary hold ($a = 0$) cuts this quiet standby floor by 60% to $0.190$ and sharpens the mean event peak-to-threshold ratio by $2.5\times$ to $3.23\times$. Evaluated at native control frequency across two full-length trials under a tightened standby margin ($0.10$), goal-isolated forecasting maintains 100% boundary recall (12/12) and 100% presence precision (14/14), whereas the goal-conditioned baseline drops to 67% recall. Appendix B further reports 15-step state-rollout diagnostics, a multi-step rollout comparison, and offline frozen-RAEv2 pixel-space visualizations of Stage 1 and Stage 2 latent predictions (used strictly as an offline diagnostic probe).

## 5.4 Does Cached Top-Down Delegation Decouple Latency While Unlocking Grounding?

To answer Q3, we evaluate top-down delegation via cached goal tokens from two perspectives: we benchmark control-loop latency against VLA and WAM baselines to verify that caching keeps cognition out of the control loop, and we ablate how Cognition-Sys1 goal tokens should be co-trained and read out on RoboTwin 2.0.

#### Control-Loop Latency.

Table 4 compares pure model-forward latency on an RTX 5090 D v2 against VLA, WAM, and System-2-as-Policy baselines. Because Apexio-1.0 caches Cognition-Sys1 goal tokens outside the control loop and operates in compact DINOv3 feature space, the `s` tier (1.46B) generates a 15-step action chunk in 17.5 ms under 4-step denoising. Reusing the Stage 1 Perception Expert’s per-layer KV cache (and skipping the train-only Query Decoder), 1-step consequence rollout takes only 4.4 ms in isolation (2.3 ms on `nano` and 7.4 ms on `m`), with the separately timed full perception–action–prediction loop completing in 20.6 ms. Across all three tiers, the full loops of `nano` (9.7 ms), `s` (20.6 ms), and even `m` (34.9 ms) all run faster than the action-only forward pass of every VLA and WAM baseline (39.5–398.6 ms), whereas routing every chunk through GPT-6 Astra pushes System-2-as-Policy to seconds per chunk. Because actions are dispatched before consequence rollout (§3.4), online verification adds zero blocking latency to actuation, delivering 29–103 Hz full-loop pure model-forward throughput on a single consumer GPU.

max width=

|  |  |  | **4 Denoise Steps (ms)** $\downarrow$ | **10 Denoise Steps (ms)** $\downarrow$ |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 4-5 (lr)6-7 **Model** | **Compile Mode** | **Category** | **Action** | **Loop (+Pred.)** | **Action** | **Loop (+Pred.)** |
| $\pi_{0.5}$ \[10\] | full graph | VLA | 44.0 | — | 55.9 | — |
| LingBot-VLA 2.0 \[45\] | full graph | VLA | 63.4 | — | 107.8 | — |
| GR00T N1.7 \[9\] | full graph | VLA | 67.2 | — | 111.2 | — |
| LaWAM \[40\] | regional | WAM | 39.5 | — | 55.1 | — |
| Fast-WAM \[30\] | denoise graph | WAM | 398.6 | — | 439.9 | — |
| System-2-as-Policy (GPT-6 Astra + $\pi_{0.5}$) \[46\] | full graph + API | Sys2-as-Policy | 3,268–5,917 | — | 3,280–5,929 | — |
| **Hy-Embodied-Apexio-1.0 (`nano`)** | staged graph | Stratified | **7.8** | **9.7** | **12.9** | **14.8** |
| **Hy-Embodied-Apexio-1.0 (`s`)** | staged graph | Stratified | <u>17.5</u> | <u>20.6</u> | <u>27.9</u> | <u>31.8</u> |
| **Hy-Embodied-Apexio-1.0 (`m`)** | staged graph | Stratified | 28.1 | 34.9 | 50.6 | 57.4 |

max width=

|  |  |  |  |  | **Probes** $\uparrow$ | **RoboTwin 2.0** $\uparrow$ |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 6-7 (lr)8-11 **Encoder** | **Type** | **Params** | **Co-Train** | **Readout** | **Swap L1** | $\Delta a_{\text{color}}$ | **C2C** | **C2R** | $\Delta$**C2R** | **Paired $z$ ** |
| `UMT5-small` | Text | 35M | No | Pool | $1.11\times$ | $0.086$ | 83.7 | 25.8 | — | — |
| `UMT5-small` | Text | 35M | Yes | Pool | $1.07\times$ | $0.086$ | 83.0 | 28.2 | $+2.4$ | $+1.4$ |
| `Qwen3.5-0.8B` | VLM | 0.85B | No | Pool | $1.08\times$ | $0.076$ | 81.4 | 23.2 | $-2.6$ | $-1.7$ |
| `Qwen3.5-0.8B` | VLM | 0.85B | Yes | Pool | $1.19\times$ | $0.144$ | <u>85.2</u> | 29.0 | $+3.2$ | $+1.5$ |
| **`Qwen3.5-0.8B`** | VLM | 0.85B | Yes | **Register** | <u>$1.29\times$</u> | $\mathbf{0.293}$ | **85.3** | <u>42.0</u> | <u>$+16.2$</u> | <u>$+6.3$</u> |
| **`HY-Embodied-0.5`** | Emb. VLM | 4B | Yes | **Register** | $\mathbf{1.39\times}$ | <u>$0.249$</u> | 79.9 | **46.2** | $\mathbf{+20.4}$ | $\mathbf{+7.8}$ |

#### Register Readout and Co-Training Unlock Visual–Semantic Grounding.

Because $G_t$ is cached outside the 15 Hz control loop, all six variants in Table 5 share the exact same 17.5 ms action latency (20.6 ms full loop; Table 4); the table isolates how Cognition-Sys1 tokens must be trained and read out for visual–semantic grounding to take effect. Unfreezing the text-only `UMT5-small-trim32k` encoder yields only a marginal C2R gain ($+2.4$ pp, $z=+1.4$), and swapping in a frozen `Qwen3.5-0.8B` VLM under query pooling slightly hurts C2R ($-2.6$ pp, $z=-1.7$). Sensitivity probes explain why: all three remain near the noise floor in both instruction-swap L1 ratio ($1.07\text{--}1.11\times$) and color-attribute action sensitivity ($\Delta a_{\text{color}} = 0.076\text{--}0.086$ vs. noise floor $\approx 0.08$). Co-training the `Qwen3.5-0.8B` pool encoder improves C2R by $+5.8$ pp over its frozen counterpart ($29.0\%$, $z=+2.9$), yet query pooling still bottlenecks fine-grained visual attributes ($\Delta a_{\text{color}} = 0.144$). Switching from query pooling to 32 in-sequence learnable registers produces the largest single-step gain ($+13.0$ pp C2R to $42.0\%$, $z=+5.5$ over trainable pool), doubling color sensitivity ($\Delta a_{\text{color}} = 0.293$) and lifting the swap ratio to $1.29\times$. Pairing this register co-training recipe with our default embodied VLM `HY-Embodied-0.5` further raises the swap ratio to $1.39\times$ while keeping color sensitivity well above pooling ($0.249$), lifting C2R to $46.2\%$ ($+20.4$ pp over the frozen text anchor, $z=+7.8$). Although this trades a moderate C2C drop ($79.9\%$ vs. $85.3\%$ for `Qwen3.5-0.8B`) for stronger out-of-distribution generalization and instruction sensitivity, the clean-scene gap closes as PerAction scales to `m` ($87.4\%$ C2C, Table 6). Simply attaching a stronger frozen VLM fails because the bottleneck is cross-tier interface alignment: recognizing an object inside a VLM does not automatically align its semantics to continuous motor control (Appendix C.1 further contrasts token geometry against causal action sensitivity across pooling and register readouts).

## 5.5 Does the PerAction Core Scale into a Strong Manipulation Foundation?

To answer Q4, we evaluate cross-embodiment pre-training data scaling on a fixed PerAction core, benchmark the post-trained Apexio-1.0 family (`nano`, `s`, and `m`) against generalist VLA and WAM foundation models on RoboTwin 2.0 (including a probe with richer top-down guidance from a generative Cognition-Sys2), and evaluate real-robot subtasks.

![](images/d0f74fa18ae5ac2ce4a8eceda46bc8214c56baac8636ba10212c4207ae4d24d1.webp)

Figure 7: **Cross-embodiment pre-training data scaling of the PerAction core on RoboTwin 2.0.** Evaluated on the `s` tier with frozen `UMT5-small-trim32k` (1 epoch each, log-scale hours): solid curves with filled markers span 3k, 5k, and 10k robot hours (gain badges compare 10k vs. 3k h), and dashed segments with hollow markers add 10k h of human UMI data (20k h total).

#### Cross-Embodiment Pre-Training.

With Cognition-Sys1 fixed to frozen `UMT5-small-trim32k` (§4.4), scaling robot pre-training data for the `s` tier across 3k, 5k, and 10k hours (1 epoch each; Figure 7) monotonically lifts RoboTwin 2.0 C2C from 75.8% to 79.6% ($+3.8$ pp, $z=+2.9$) and 83.7% ($+7.9$ pp over 3k h, $z=+4.2$), and C2R from 11.8% to 20.6% ($+8.8$ pp, $z=+5.0$) and 25.8% ($+14.0$ pp over 3k h, $z=+6.5$). Adding 10k hours of egocentric human UMI data (20k h total) extends both curves to 85.0% C2C and 27.0% C2R. In §5.6 (Table 7, Group 2), we further show that skipping Stage 1 pre-training altogether under a VLM Cognition-Sys1 causes C2R to collapse by 36.7 pp. Complementing these downstream policy gains, Appendix B.4 verifies via offline frozen-RAEv2 pixel decoding that Stage 1 pre-training already imparts zero-shot action-conditioned manipulation dynamics on unseen real-world AgiBot G2 scenes prior to any target-embodiment fine-tuning.

max width=

| **Method** | **C2C (%)** $\uparrow$ | **C2R (%)** $\uparrow$ | **Avg (%)** $\uparrow$ |
|:---|:--:|:--:|:--:|
| *Vision-Language-Action models* |  |  |  |
| $\pi_{0.5}$ \[10\] | 70.7 | 46.0 | 58.4 |
| GR00T N1.7 \[9\] | 43.6 | 20.7 | 32.2 |
| Xiaomi-Robotics-0 \[26\] | 62.9 | 18.2 | 40.6 |
| ABot-M0 \[25\] | 57.4 | 30.4 | 43.9 |
| GigaBrain-0.7 \[52\] | 66.8 | <u>67.9</u> | 67.4 |
| Qwen-RobotManip \[41\] | 73.2 | 62.6 | 67.9 |
| *World-Action models* |  |  |  |
| OpenWAM-$\alpha$ \[54\] | **89.4** | 48.7 | 69.0 |
| UniWAM \[62\] | 75.1 | 67.6 | 71.4 |
| *Without Cognition-Sys2* |  |  |  |
| **Hy-Embodied-Apexio-1.0 (`nano`)** | 72.5 | 37.7 | 55.1 |
| **Hy-Embodied-Apexio-1.0 (`s`)** | 79.9 | 46.2 | 63.0 |
| **Hy-Embodied-Apexio-1.0 (`m`)** | <u>87.4</u> | 57.8 | <u>72.6</u> |
| *With generative Cognition-Sys2 (`gemini-nano-banana-2.1`)* |  |  |  |
| **Hy-Embodied-Apexio-1.0 (`m`)** | <u>87.4</u> | **71.3** | **79.4** |

#### Multi-Task Bimanual Simulation (RoboTwin 2.0).

As shown in Table 6, without Cognition-Sys2 performance scales monotonically with PerAction capacity across the released family: from `nano` (0.47B; 72.5% C2C, 37.7% C2R, 55.1% avg) and `s` (1.46B; 79.9% C2C, 46.2% C2R, 63.0% avg) to the flagship `m` tier (3.26B; 87.4% C2C, 57.8% C2R, 72.6% avg). Even at the smallest scales, `nano` (7.8 ms action latency) surpasses 3B–4.7B VLA baselines including GR00T N1.7, Xiaomi-Robotics-0, and ABot-M0, while `s` outperforms $\pi_{0.5}$ (58.4% avg) with less than half the control-loop parameters. At the top end, `m` already exceeds every compared VLA and WAM baseline in average success: across WAMs, it trails only OpenWAM-$\alpha$ (89.4% C2C, $>$6B) in C2C while outperforming OpenWAM-$\alpha$ by 9.1 pp in C2R (3.6 pp overall) and surpassing UniWAM (71.4% avg, $>$7B); across pre-trained VLAs, it leads Qwen-RobotManip by 14.2 pp in C2C (4.7 pp overall) and $\pi_{0.5}$ by 16.7 pp in C2C and 11.8 pp in C2R. The strongest baseline C2R scores (62.6%–67.9%) rely on 4B+ in-loop VLMs or 5B–7B+ world and video models, leaving a randomized-scene gap when the PerAction core relies on language subgoals alone.

#### Generative Cognition-Sys2.

To probe whether a richer top-down interface can close this gap—motivated by our causal attribution showing that tabletop clutter drives $73\%\text{--}86\%$ of the clean-to-randomized drop and that step-0 visual disambiguation alone recovers most clutter loss (Appendix C.2)—we additionally instantiate Cognition-Sys2 with the image-generation model `gemini-nano-banana-2.1`. Called once at episode start, it outputs an edited version of the current camera observations alongside the language subgoal. On RoboTwin 2.0, the edit removes task-irrelevant distractors from the scene, so that Cognition-Sys1 grounds the subgoal on an imagined, decluttered view and anchors its cached goal tokens more precisely to the target object. Because this single call precedes execution and its output is cached by Cognition-Sys1, it adds no control-loop latency. With the same `m` PerAction core and 3.26B control-loop parameters, this lifts C2R from 57.8% to 71.3% ($+13.5$ pp), surpassing GigaBrain-0.7 (67.9%) and UniWAM (67.6%), and raises average success to 79.4%, the best in Table 6. Consistent with RxBrain \[47\], which couples language plans with imagined visual subgoal states, this result shows that when the bottleneck lies in initial target disambiguation, one high-leverage cognitive intervention before execution benefits every subsequent control step without multiplying reasoning cost by step count, motivating richer Cognition-Sys2-to-Sys1 interfaces beyond language subgoals.

![](images/b39d2026db3ae297ec54a339ddfe369e6af01b80e40162484a2ed7bf59bcc467.webp)

Figure 8: **Real-robot subtasks on AgiBot G2.** Each column shows the head-camera view of a successful Hy-Embodied-Apexio-1.0 trial with its language instruction, with arrows sketching the commanded motion and dashed outlines marking target placements and the stain, above the success rates (%, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>) over 40 trials per skill (20 daytime + 20 nighttime) under identical initial pose perturbations (single-skill instructions routed directly to Cognition-Sys1). The right column gives category averages, together with wrist-camera views during *Wipe stain* and recorded base trajectories of the same navigation trials (numbered as in the column headings).

#### Real-Robot Subtasks.

On bimanual manipulation (Figure 8), Apexio-1.0 leads every skill: 95.0% (38/40) on *Put cup right*, 100.0% (40/40) on *Wipe stain*, and 55.0% (22/40) on *Tidy box*. Its 83.3% average manipulation success exceeds the strongest baseline $\pi_{0.5}$ (66.7%) by 16.6 pp and LingBot-VLA 2.0 (65.8%) by 17.5 pp. Standalone navigation is weaker: under strict terminal tolerances ($\le 20$ cm planar, $\le 10^\circ$ yaw, near-zero velocity), Apexio-1.0 scores 85.0% on *Move left*, 37.5% on *Move to sink*, and 5.0% on *Move to home* (42.5% average). Apexio-1.0 trails $\pi_{0.5}$ (60.0%) and LaWAM (46.7%) but outperforms LingBot-VLA 2.0 (4.2%), with most failures occurring on the long ($>2.4$ m) traversals. This gap relative to Table 3 reflects protocol differences (§5.1): standalone tests begin from perturbed poses and require strict terminal accuracy, whereas continuous operation begins from calibrated start poses and hands navigation off to scripted alignment once within arrival tolerance (0.3 m at the sink, 0.5 m at home). In standard continuous-operation trials, Apexio-1.0 hands off at a median distance of 0.29 m from the sink and 0.39 m from home (maximum 0.46 m), well within the 0.5 m failure limit.

## 5.6 Which PerAction Core Designs Matter?

To answer Q5, Table 7 isolates three core design choices inside the PerAction backbone:

max width=

| **Ablation Variant** | **C2C (%)** | $\Delta$**C2C** | **C2R (%)** | $\Delta$**C2R** | **Paired $z$** |
|:---|:--:|:--:|:--:|:--:|:--:|
| *Group 1: Auxiliary Foresight Design (Patch-Flow Pre-Trained Backbone)* |  |  |  |  |  |
| Bidirectional patch flow (baseline) | **83.8** | — | 33.5 | — | — |
| \+ zero future patches at test time | 43.8 | $-40.0$ | 21.4 | $-12.1$ | $-5.0$ |
| \+ synchronized action/future noise | 82.6 | $-1.2$ | 32.2 | $-1.3$ | $-0.9$ |
| \+ unidirectional patch flow (block action read) | <u>83.4</u> | $-0.4$ | <u>38.9</u> | <u>$+5.4$</u> | <u>$+3.6$</u> |
| **Replace w/ compact intent queries (64)** | <u>83.4</u> | $-0.4$ | **45.5** | $\mathbf{+12.0}$ | $\mathbf{+6.9}$ |
| *Group 2: Intent Queries and Pre-Training (Intent-Query Pre-Trained Backbone)* |  |  |  |  |  |
| **Pre-trained core + intent queries (64)** | <u>83.6</u> | — | **47.2** | — | — |
| w/o intent queries (dropped at post-training) | **83.8** | $+0.2$ | <u>35.4</u> | $-11.8$ | $-6.7$ |
| w/o Stage 1 pre-training (from scratch) | 74.6 | $-9.0$ | 10.5 | $-36.7$ | $-12.7$ |
| *Group 3: Goal-Isolated Prediction Co-Training (Group 1 Baseline)* |  |  |  |  |  |
| w/o prediction losses ($\lambda_{\mathrm{vis}}=\lambda_{\mathrm{state}}=0$) | **85.6** | — | **35.3** | — | — |
| w/ prediction losses ($\lambda_{\mathrm{vis}}=1.5,\,\lambda_{\mathrm{state}}=0.5$) | 83.8 | $-1.8$ | 33.5 | $-1.8$ | $-1.3$ |

1.  **Auxiliary Deterministic Intent Queries Eliminate Patch-Flow Exposure Bias (Group 1):** When noisy action tokens attend bidirectionally to co-denoised future patches, C2R reaches only 33.5%. Zeroing those future tokens at test time collapses C2C by 40.0 pp to 43.8% ($z=-10.7$) and C2R to 21.4% ($z=-5.0$), demonstrating that actions heavily rely on imagined futures. Offline counterfactual probing on 564 RoboTwin 2.0 validation samples confirms this dependence: blanked or shuffled future tokens inflate open-loop action L1 error to $0.0576$ and $0.0575$ ($2.58\times$ the joint-denoising error of $0.0223$), whereas oracle ground-truth futures lower it by 26% ($0.0165$) and our deterministic intent queries reach $0.0215$ without test-time patch rollout. Synchronizing action and future noise schedules leaves the issue unresolved (32.2% C2R). Blocking action attention to noisy patches lifts C2R by $+5.4$ pp ($z=+3.6$), and replacing patch flow with 64 deterministic intent queries raises C2R to 45.5% ($+12.0$ pp, $z=+6.9$), capturing the representation benefit of auxiliary foresight without rollout bias.

2.  **Pre-Training and Transferable Intent Queries Drive Generalization (Group 2):** On an intent-query pre-trained `s` core (47.2% C2R), training from scratch drops C2C by 9.0 pp and C2R by 36.7 pp to 10.5% ($z=-12.7$). Dropping the pre-trained intent queries during post-training preserves C2C (83.8%) but reduces C2R by 11.8 pp to 35.4% ($z=-6.7$), indicating that the pre-trained policy relies on transferable foresight representations encoded in these auxiliary queries.

3.  **Goal-Isolated Prediction Co-Training Incurs No Statistically Significant Action Penalty (Group 3):** On the controlled Group 1 baseline, enabling $\mathcal{L}_{\mathrm{vis}}$ and $\mathcal{L}_{\mathrm{state}}$ shifts C2C and C2R by $-1.8$ pp each ($z=-1.5$ and $-1.3$), within the $1.8$ pp C2R spread between two random seeds (42 and 43) on the same backbone. Because the block mask isolates the Action Expert from prediction gradients (routing them only through the shared Perception Expert), co-training consequence prediction adds online verification with no statistically significant degradation in action quality.

# 6 Conclusion

We have presented Hy-Embodied-Apexio-1.0, a stratified embodied architecture enabling a robot to decide when to act, wait, or re-plan across active execution and watchful standby, driven jointly by extrinsic and intrinsic goals. Within its on-demand cognition tier, Cognition-Sys2 handles deliberative planning for complex tasks and escalated events, while Cognition-Sys1 grounds routine requests and delegated subgoals against the current scene into goal tokens cached outside the control loop. Within a single latent-space causal-role MoT backbone, the always-on PerAction core unifies goal-blind perception, goal-conditioned action and progress estimation, and action-conditioned, goal-isolated consequence prediction, escalating physical evidence on demand and leaving task-level adjudication to cognition.

In continuous real-world operation, this separation of duties preserves task success while sharply cutting cognitive cost: Apexio-1.0 matches fixed-period polling at 95% trial success while cutting the Cognition-Sys2 input-token rate by 74%, completes all 36 rounds across three 30-minute reset-free sessions, and drives 76% of its Cognition-Sys2 calls from PerAction’s internal prediction-error and progress signals while confirming causal action conditioning with zero goal leakage. As a manipulation foundation, out-of-loop goal caching keeps action latency at 7.8–28.1 ms across model scales, performance scales monotonically with cross-embodiment robot and human pre-training data, the flagship model reaches 79.4% average success on RoboTwin 2.0 with high-level guidance from a generative Cognition-Sys2 (72.6% standalone), and fine-tuned Apexio-1.0 outperforms $\pi_{0.5}$ by 16.6 percentage points in real-robot manipulation. Together, these results demonstrate a scalable path toward continuous autonomy by keeping cognition on demand while grounding both active execution and standby in ongoing physical verification.

#### Limitations.

This report instantiates the cognition tier and PerAction core with an external low-level controller, using a lightweight front-end router and focusing on extrinsic tasks with watchful standby serving a minimal energy-saving intrinsic goal; a learned front-end router, broader intrinsic goals, human/agent collaboration, dialogue, and the native execution tier with its Reflex Trigger (Figure 1 and Figure 2) remain unrealized. Within the instantiated tiers, joint training covers only Cognition-Sys1 and the PerAction core, leaving Cognition-Sys2 frozen behind language-subgoal delegation, augmented with an edited view only in our RoboTwin 2.0 probe. Although plug-and-play, this interface can leave references and spatial intent ambiguous, and task success remains bounded by Cognition-Sys2’s judgment upon waking (GPT-6 Astra, §5.2). At runtime, goal tokens are grounded once per subgoal, leaving mid-subgoal changes to live observations until escalation; trigger thresholds are hand-set from recordings, and navigation completion relies on a base-pose arrival rule. Across modalities, pre-training omits tactile and force–torque sensing; on AgiBot G2, wrist force–torque channels enter only at post-training without compliant force control, so benign contact variance during wiping frequently escalates to Cognition-Sys2 (§5.3). Likewise, physical anomalies such as bystander contact during navigation currently rely on Cognition-Sys2 for adjudication rather than low-level reflexive protection. Urgent safety responses, however, should not wait on cognitive deliberation, and prediction discrepancies alone are insufficient to assess physical risk or generate autonomous goals. Finally, our continuous-operation study spans one tea-room site where baselines use a different low-level executor and anomalies arise naturally rather than via controlled injection.

#### Future Work.

This report is an initial realization of the stratified embodied architecture. Future work will focus on four directions:

- **End-to-end cognition tier.** As data accumulate, the cognition tier can evolve from independent modules into a unified multi-expert model that brings the Router, Cognition-Sys1, and Cognition-Sys2 into end-to-end joint training. Beyond supervised cross-tier training, task-feedback training inspired by robot-use reinforcement learning \[71\], paired with unified tool-based interaction \[69\], can teach Cognition-Sys2 to produce structured interface signals and compose lower-level capabilities.

- **Fast–slow cognition interfaces.** Evolving the Cognition-Sys2-to-Sys1 interface from language subgoals toward the richer Goal Guidance of Figure 2 can better exploit Cognition-Sys2’s reasoning and planning to guide the lower tiers. Beyond the generatively edited views of §5.5, explicit spatial cues such as bounding boxes, keypoints, affordances, and 2D trajectories can resolve referential and spatial ambiguity under scarce embodied data \[70, 84\], and learnable latent interfaces can convey richer reasoning representations as aligned data accumulate \[97\].

- **Multimodal perception and execution.** Strengthening native tactile and force sensing in the PerAction core can support contact-aware perception, action generation, and consequence prediction, while tighter coupling with the Execution tier (whole-body compliant control) and its Reflex Trigger can improve high-frequency control and compliant interaction.

- **Broader intrinsic goals.** Enriching intrinsic goals such as self-protection and energy management beyond energy-saving standby can support safer and longer-lasting autonomous operation. This requires pairing proprioception with explicit internal-state and constraint monitors (*e.g.*, energy reserves and physical operating limits), while handling urgent safety responses directly in the execution tier.

Within the current tiers, practical next steps also include learning adaptive trigger thresholds, supporting mid-subgoal re-grounding, and expanding continuous-operation evaluation across multiple sites with controlled anomaly injection.

# 7 Authors

**Project supervisor.** Zhengyou Zhang

**Project leaders.** Weijie Zhou, He Zhang

**Core contributors.** Yuyang Zhang, Zibo Zhang, Chengwei Zhu, Yufei Huang, Zeyu Huang

**Contributors.** Yuchun Guo, Haitao Lin, Minghui Wang, Yubo Dong, Kaixuan Wang, Xingyu Zhou, Mingming Yu, Lingzhu Xiang, Ling Chen, Yajuan Zhu, Yueyu Long, Yuchen Si, Zisheng Lu

## References

[1] Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katherine Millican, Malcolm Reynolds, et al. . In *Advances in Neural Information Processing Systems*, 2022.

[2] Michael Ahn, Anthony Brohan, Noah Brown, Yevgen Chebotar, Omar Cortes, Byron David, Chelsea Finn, Chuyuan Fu, Keerthana Gopalakrishnan, Karol Hausman, et al. . , 2022.

[3] Wenlong Huang, Fei Xia, Ted Xiao, Harris Chan, Jacky Liang, Pete Florence, Andy Zeng, Jonathan Tompson, Igor Mordatch, Yevgen Chebotar, et al. . , 2022.

[4] Christopher Agia, Rohan Sinha, Jingyun Yang, Zi-ang Cao, Rika Antonova, Marco Pavone, and Jeannette Bohg. . , 2024.

[5] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. . , 2024.

[6] Lucy Xiaoyang Shi, Brian Ichter, Michael Equi, Liyiming Ke, Karl Pertsch, Quan Vuong, James Tanner, Anna Walling, Haohuan Wang, Niccolo Fusai, et al. . , 2025.

[7] Qingwen Bu, Jisong Cai, Li Chen, Xiuqi Cui, Yan Ding, Siyuan Feng, Shenyuan Gao, Xindong He, Xu Huang, Shu Jiang, et al. . , 2025.

[8] Chen Xu, Tony Khuong Nguyen, Emma Dixon, Christopher Rodriguez, Patrick Miller, Robert Lee, Paarth Shah, Rares Ambrus, Haruki Nishimura, and Masha Itkina. . , 2025.

[9] NVIDIA, Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu, et al. . , 2025.

[10] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al. . , 2025.

[11] Fanqi Lin, Ruiqian Nai, Yingdong Hu, Jiacheng You, Junming Zhao, and Yang Gao. . , 2025.

[12] Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, Mojtaba Komeili, Matthew Muckley, Ammar Rizvi, Claire Roberts, et al. . , 2025.

[13] Tianxing Chen, Zanxin Chen, Baijun Chen, Zijian Cai, Yibin Liu, Zixuan Li, Qiwei Liang, Xianliang Lin, Yiheng Ge, Zhenyu Gu, et al. . , 2025.

[14] Wenyao Zhang, Hongsi Liu, Zekun Qi, Yunnan Wang, Xinqiang Yu, Jiazhao Zhang, Runpei Dong, Jiawei He, Fan Lu, He Wang, et al. . , 2025.

[15] Oriane Siméoni, Huy V. Vo, Maximilian Seitzer, Federico Baldassarre, Maxime Oquab, Cijo Jose, Vasil Khalidov, Marc Szafraniec, Seungeun Yi, Michaël Ramamonjisoa, et al. . , 2025.

[16] Tao Jiang, Tianyuan Yuan, Yicheng Liu, Chenhao Lu, Jianning Cui, Xiao Liu, Shuiqi Cheng, Jiyang Gao, Huazhe Xu, and Hang Zhao. . , 2025.

[17] Gemini Robotics Team, Abbas Abdolmaleki, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Ashwin Balakrishna, Nathan Batchelor, Alex Bewley, Jeff Bingham, et al. . , 2025.

[18] Ralf Römer, Adrian Kobras, Luca Worbis, and Angela P. Schoellig. . , 2025.

[19] Yang Tian, Yuyin Yang, Yiman Xie, Zetao Cai, Xu Shi, Ning Gao, Hangxu Liu, Xuekun Jiang, Zherui Qiu, Feng Yuan, et al. . , 2025.

[20] Shihan Wu, Xuecheng Liu, Shaoxuan Xie, Pengwei Wang, Xinghang Li, Bowen Yang, Zhe Li, Kai Zhu, Hongyu Wu, Yiheng Liu, et al. . , 2025.

[21] Hongzhe Bi, Hengkai Tan, Shenghao Xie, Zeyuan Wang, Shuhe Huang, Haitian Liu, Ruowen Zhao, Yao Feng, Chendong Xiang, Yinze Rong, et al. . , 2025.

[22] Ziyu Wang, Chenyuan Liu, Yushun Xiang, Runhao Zhang, Yu Zhang, Qingbo Hao, Hongliang Lu, Houyu Chen, Zhizhong Feng, Kaiyue Zheng, et al. . , 2026.

[23] Moo Jin Kim, Yihuai Gao, Tsung-Yi Lin, Yen-Chen Lin, Yunhao Ge, Grace Lam, Percy Liang, Shuran Song, Ming-Yu Liu, Chelsea Finn, et al. . , 2026.

[24] Lin Li, Qihang Zhang, Yiming Luo, Shuai Yang, Ruilin Wang, Fei Han, Mingrui Yu, Zelin Gao, Nan Xue, Xing Zhu, et al. . , 2026.

[25] Yandan Yang, Shuang Zeng, Tong Lin, Xinyuan Chang, Dekang Qi, Junjin Xiao, Haoyun Liu, Ronghan Chen, Yuzhi Chen, Dongjie Huo, et al. . , 2026.

[26] Rui Cai, Jun Guo, Xinze He, Piaopiao Jin, Jie Li, Bingxuan Lin, Futeng Liu, Wei Liu, Fei Ma, Kun Ma, et al. . , 2026.

[27] Seonghyeon Ye, Yunhao Ge, Kaiyuan Zheng, Shenyuan Gao, Sihyun Yu, George Kurian, Suneel Indupuru, You Liang Tan, Chuning Zhu, Jiannan Xiang, et al. . , 2026.

[28] Pengfei Yi, Yingjie Ma, Wenjiang Xu, Yanan Hao, Shuai Gan, Wanting Li, and Shanlin Zhong. . , 2026.

[29] Tingjun Dai, Mingfei Han, Tingwen Du, Zhiheng Liu, Zihao Zhang, Zhihui Li, Salman Khan, Jun Yu, and Xiaojun Chang. . , 2026.

[30] Tianyuan Yuan, Zibin Dong, Yicheng Liu, and Hang Zhao. , 2026.

[31] Angen Ye, Boyuan Wang, Chaojun Ni, Guan Huang, Guosheng Zhao, Hao Li, Hengtao Li, Jie Li, Jindi Lv, Jingyu Liu, et al. . , 2026.

[32] Tencent Robotics X and HY Vision Team. . , 2026.

[33] Physical Intelligence, Bo Ai, Ali Amin, Raichelle Aniceto, Ashwin Balakrishna, Greg Balke, Kevin Black, George Bokinsky, Shihao Cao, Thomas Charbonnier, et al. . , 2026.

[34] Haoquan Fang, Jiafei Duan, Donovan Clay, Sam Wang, Shuo Liu, Weikai Huang, Xiang Fan, Wei-Chuan Tsai, Shirui Chen, Yi Ru Wang, et al. . , 2026.

[35] Zixing Lei, Changxing Liu, Yichen Xiong, Minhao Xiong, Yuanzhuo Ding, Zhipeng Zhang, Weixin Li, and Siheng Chen. . , 2026.

[36] Jaskirat Singh, Boyang Zheng, Zongze Wu, Richard Zhang, Eli Shechtman, and Saining Xie. . , 2026.

[37] Siyi Chen, Hugo Hadfield, Alex Zook, Mikaela Angelina Uy, Chan Hee Song, Erwin Coumans, Xuning Yang, Faisal Ladhak, Qing Qu, Stan Birchfield, et al. . , 2026.

[38] Jisong Cai, Long Ling, Shiwei Chu, Zhongshan Liu, Jiayue Kang, Zhixuan Liang, Wenjie Xu, Yinan Mao, Weinan Zhang, Xiaokang Yang, et al. . , 2026.

[39] He Zhang, Lingzhu Xiang, Haitao Lin, Zeyu Huang, Minghui Wang, Dingyan Zhong, Yubo Dong, Yihao Wu, Yongming Rao, Dongsheng Zhang, et al. . , 2026.

[40] Jialei Chen, Kai Wang, Kang Chen, Shuaihang Chen, Feng Gao, Wenhao Tang, Zhiyuan Li, Weilin Liu, Zhuyu Yao, Boxun Li, et al. . , 2026.

[41] Haoqi Yuan, Zhixuan Liang, Anzhe Chen, Ye Wang, Haoyang Li, Pei Lin, Yiyang Huang, Zixing Lei, Tong Zhang, Jiazhao Zhang, et al. . , 2026.

[42] Haoran Zhang, Yifu Lu, Boyang Wang, Xuhui Kang, Yen-Ling Kuo, Zezhou Cheng, Mengdi Wang, and Odest Chadwicke Jenkins. . , 2026.

[43] Arthur Allshire, Himanshu Gaurav Singh, Ritvik Singh, Adam Rashid, Hongsuk Choi, David McAllister, Justin Yu, Yiyuan Chen, Huang Huang, Pieter Abbeel, et al. . , 2026.

[44] Tianxing Chen, Yue Chen, Zixuan Li, Junyuan Tang, Kailun Su, Haoran Lu, Weijie Wan, Baijun Chen, Songling Liu, Haowen Yan, et al. . , 2026.

[45] Wei Wu, Fangjing Wang, Fan Lu, He Sun, Shi Liu, Yunnan Wang, Yibin Yan, Yong Wang, Shuailei Ma, Xinyang Wang, et al. . , 2026.

[46] Yixian Zhang, Huanming Zhang, Feng Gao, Xiao Li, Zhihao Liu, Yi Nie, Chunyang Zhu, Jiaxing Qiu, Yuchen Yan, Jiyuan Liu, et al. . , 2026.

[47] Tencent Robotics X, Futian Laboratory, and Tencent Hy Team. . , 2026.

[48] Yushan Liu, Peibo Sun, Xintao Chao, Zhenyang Yang, Yifan Xie, Lingfeng Zhang, Shoujie Li, Chenyu Tang, Fang Chen, Xiao-Ping Zhang, et al. . , 2026.

[49] Sihyung Yoon, Minjong Yoo, Sanghyun Ahn, Seojeong Choi, and Honguk Woo. . , 2026.

[50] Zhaopeng Gu, Bingke Zhu, Tianxi Lin, Guibo Zhu, Yingying Chen, Kai Wang, Tingyu Yuan, Fan Yang, Chaoyang Zhao, Zhaowen Li, et al. . , 2026.

[51] Gehan Zheng, Matthew Johnson-Roberson, and Weiming Zhi. . , 2026.

[52] GigaBrain Team, Angen Ye, Axiang Sun, Can Jin, Chenxi Cheng, Chong Shi, Dengke Shang, Dingqian Zhang, Guan Huang, Guangqiang Wang, et al. . , 2026.

[53] Chang Song, Bin Qian, Yan Feng, and Zhijie Song. . , 2026.

[54] Yuran Wang, Siqiao Huang, Mingleyang Li, Chenhao Zhang, Jiaqi Liang, Weiyang Jin, Yue Chen, Xuemin Chi, Donghao Zhou, Qize Yu, et al. . , 2026.

[55] Ajay Vikram Periasami, Xinyuan Luo, Haoyu Li, and Xianyi Cheng. . , 2026.

[56] Yansong Wu, Huaqing Li, Tianding Hou, Lingyun Chen, and Alois Knoll. . , 2026.

[57] Yixin Zheng, Jiangran Lyu, Yuntian Deng, Kai Liu, Yizhou Zhou, Yizhou Wang, Xiaoguang Zhao, He Wang, and Zhizheng Zhang. . , 2026.

[58] Tianheng Wang, Zhou Xie, Heng Jia, Jianhua Xu, Tong Zhang, and Kaicheng Yu. . , 2026.

[59] Ding Yi, Peiwen Sun, Chenchu Rong, Jianan Wang, Xili Dai, Xiangyu Yue, and Xi Lin. . , 2026.

[60] Ahmed Nader Ahmed, Omar Moured, Mughni Irfan Mohammed Abdul, Muhayy Ud Din, and Irfan Hussain. . , 2026.

[61] Haoyi Jiang, Liu Liu, Xinjiang Wang, Zhihao Sun, Zequn Chen, Sen Wang, Xinjie Wang, Xia Chen, Jingfeng Yao, Weiheng Zhao, et al. . , 2026.

[62] Wenxuan Song, Jiayi Chen, Jingbo Wang, Shuai Zhou, Xicheng Gong, Zehua Fan, Ziyang Zhou, Junwu E, Haodong Yan, Fuhao Li, et al. . , 2026.

[63] Hyemin Yang, Wooseong Jeong, Giwon Lee, and Kuk-Jin Yoon. . , 2026.

[64] Jiuyi Xu, Xiao Hu, Meida Chen, Peng Gao, Yang Ye, and Yangming Shi. . , 2026.

[65] Yu Liu, Hetian Guo, Tianlv Huang, Ziyi Cai, Wudi Chen, Hantang Wang, Qiutong Liu, Yingzhi Peng, Wei Han, Peijun Tang, et al. . , 2026.

[66] Kai Liu, Jiangran Lyu, Tingyu Deng, Yixin Zheng, Jingtian Wan, Wenbo Cui, Mi Yan, Yizhou Zhou, Haoran Li, Dongbin Zhao, et al. , 2026.

[67] Haomin Wang, Anqiong Ji, Ke Wang, Zhongshan Liu, Ru Ying, Ran Zheng, and Zhipeng Zhang. . , 2026.

[68] Jiajun Cao, Kai Tang, Bohua Zhang, Zezhong Qian, Ying Li, Xiaozhu Ju, Xiaobao Wei, Jiaming Liu, Yang Ding, Sixiang Chen, et al. . , 2026.

[69] Jiarui Yuan, Yuxin Zuo, Xiaoyu Huang, Wenbo Zhang, Kwanyoung Park, Junlin Yang, Tianxiang Zhang, Ruoqu Chen, Yutao Ouyang, Bingxiang He, et al. . , 2026.

[70] Yu-Cheng Chou, Shihao Wang, Jin Huang, Chi-Pin Huang, Chiao-An Yang, Xianzhe Fan, Jing Wang, Zhiqi Li, Yuanguo Kuang, Ruijie Zheng, et al. . , 2026.

[71] Jiaming Tang, Zhuoyang Zhang, Junxian Guo, Fangzhou Zhao, Yilong Zhao, Zekai Li, Xingyang Li, Yuyang Zhao, Song Bian, Zhijian Liu, and Song Han. . , 2026.

[72] Cheng Chi, Zhenjia Xu, Chuer Pan, Eric Cousineau, Benjamin Burchfiel, Siyuan Feng, Russ Tedrake, and Shuran Song. . In *Proceedings of Robotics: Science and Systems (RSS)*, 2024.

[73] Andy Clark. Whatever next? predictive brains, situated agents, and the future of cognitive science. , 36(3):181–204, 2013.

[74] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, et al. . In *Proceedings of the International Conference on Machine Learning (ICML)*, 2024.

[75] Karl Friston. The free-energy principle: a unified brain theory? , 11(2):127–138, 2010.

[76] GenRobot AI. . <https://docs.genrobot.ai/guides/das-ego-finger-data-introduction>, 2026.

[77] GenRobot AI. . <https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData>, 2026.

[78] Melvyn A. Goodale and David A. Westwood. An evolving view of duplex vision: separate but interacting cortical pathways for perception and action. , 14(2):203–211, 2004.

[79] Danijar Hafner, Timothy Lillicrap, Ian Fischer, Ruben Villegas, David Ha, Honglak Lee, and James Davidson. Learning latent dynamics for planning from pixels. In *International Conference on Machine Learning (ICML)*, 2019.

[80] Danijar Hafner, Timothy Lillicrap, Jimmy Ba, and Mohammad Norouzi. Dream to control: Learning behaviors by latent imagination. In *International Conference on Learning Representations (ICLR)*, 2020.

[81] Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, and Timothy Lillicrap. Mastering diverse control tasks through world models. , 640:647–653, 2025.

[82] Jeff Hawkins and Sandra Blakeslee. . Times Books, Henry Holt and Company, New York, 2004.

[83] Jeff Hawkins. . Basic Books, New York, 2021.

[84] Wenlong Huang, Chen Wang, Ruohan Zhang, Yunzhu Li, Jiajun Wu, and Li Fei-Fei. . In *Conference on Robot Learning (CoRL)*, 2023.

[85] Daniel Kahneman. . Farrar, Straus and Giroux, New York, 2011.

[86] Yi Li, Yuquan Deng, Jesse Zhang, Joel Jang, Marius Memmel, Raymond Yu, Caelan Reed Garrett, Fabio Ramos, Dieter Fox, Anqi Li, Abhishek Gupta, and Ankit Goyal. . In *International Conference on Learning Representations*, 2025.

[87] Falk Lieder and Thomas L. Griffiths. Resource-rational analysis: Understanding human cognition as the optimal use of limited computational resources. , 43:e1, 2020.

[88] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. . In *International Conference on Learning Representations*, 2023.

[89] Josh Merel, Matthew Botvinick, and Greg Wayne. Hierarchical motor control in mammals and machines. , 10:5489, 2019.

[90] Earl K. Miller and Jonathan D. Cohen. An integrative theory of prefrontal cortex function. , 24:167–202, 2001.

[91] ModelScope Community. . <https://github.com/modelscope/DiffSynth-Studio>, 2024.

[92] Donald A. Norman and Tim Shallice. Attention to action: Willed and automatic control of behavior. In Richard J. Davidson, Gary E. Schwartz, and David Shapiro, editors, *Consciousness and Self-Regulation: Advances in Research and Theory*, volume 4, pages 1–18. Plenum Press, New York, 1986.

[93] Xichen Pan, Satya Narayan Shukla, Aashu Singh, Zhuokai Zhao, Shlok Kumar Mishra, Jialiang Wang, Zhiyang Xu, Jiuhai Chen, Kunpeng Li, Felix Juefei-Xu, Ji Hou, and Saining Xie. . , 2025.

[94] Giovanni Pezzulo, Francesco Rigoli, and Karl J. Friston. Hierarchical active inference: a theory of motivated control. , 22(4):294–306, 2018.

[95] Rajesh P. N. Rao and Dana H. Ballard. Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. , 2(1):79–87, 1999.

[96] Amitai Shenhav, Matthew M. Botvinick, and Jonathan D. Cohen. The expected value of control: an integrative theory of anterior cingulate cortex function. , 79(2):217–240, 2013.

[97] Yide Shentu, Philipp Wu, Aravind Rajeswaran, and Pieter Abbeel. . , 2024.

[98] Daniel M. Wolpert, R. Chris Miall, and Mitsuo Kawato. Internal models in the cerebellum. , 2(9):338–347, 1998.

[99] Philipp Wu, Alejandro Escontrela, Danijar Hafner, Ken Goldberg, and Pieter Abbeel. : World models for physical robot learning. In *Conference on Robot Learning (CoRL)*, 2022.

[100] Jeffrey M. Zacks, Nicole K. Speer, Khena M. Swallow, Todd S. Braver, and Jeremy R. Reynolds. Event perception: A mind-brain perspective. , 133(2):273–293, 2007.

[101] Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and Lucas Beyer. . In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pages 11975–11986, 2023.

# A Implementation Details and Training Recipes

## A.1 100-D Whole-Body State–Action Slot Layout

Table 8 specifies the 100-D whole-body state–action representation shared across all pre-training embodiments. Left and right arm–hand channels occupy symmetric 40-D blocks starting at indices $0$ and $40$ (single-arm embodiments map to the right block), interleaved with torso, vertical lift, head joint, and mobile base slots in `[0, 80)`, followed by egocentric head 6-DoF pose and 6-axis IMU slots in `[80, 100)`. Unavailable channels for a given embodiment are zero-padded and masked out of the loss. During Stage 2 post-training, the input and output linear projections of the 100-D vector are sliced directly to the target robot’s overlapping semantic slots, while projections for any new robot-specific channels (*e.g.*, wrist force–torque sensors on AgiBot G2) are randomly initialized.

max width=

| **Slot Indices** | **Dim** | **Body Part / Modality** | **State Representation** | **Action Representation** |
|:---|:--:|:---|:---|:---|
| `[0, 7)` / `[40, 47)` | $7 \times 2$ | Left / right arm joints | Joint angles (rad, up to 7 DoF) | Target joint angles (rad) |
| `[7, 10)` / `[47, 50)` | $3 \times 2$ | Left / right EEF position | 3-D $(x, y, z)$ in robot root frame (m) | 3-D translation in current EEF frame (m) |
| `[10, 16)` / `[50, 56)` | $6 \times 2$ | Left / right EEF orientation | 6-D rotation (`rot6d`) in root frame | 6-D relative rotation (`rot6d`) in current EEF frame |
| `[16, 17)` / `[56, 57)` | $1 \times 2$ | Left / right parallel-jaw gripper | Normalized aperture $\in [0, 1]$ ($1=\text{open},\, 0=\text{closed}$) | Target gripper aperture $\in [0, 1]$ |
| `[17, 29)` / `[57, 69)` | $12 \times 2$ | Left / right dexterous hand | Finger joint angles (up to 12 DoF, rad) | Target finger joint angles (rad) |
| `[29, 34)` | $5$ | Torso joints | Torso joint angles (up to 5 DoF, rad) | Target torso joint angles (rad) |
| `[34, 39)` / `[69, 74)` | $5 \times 2$ | Reserved (left / right) | Zero-padded and masked | Zero-padded and masked |
| `[39, 40)` | $1$ | Torso vertical lift | Lift height (m) | Target lift height (m) |
| `[74, 77)` | $3$ | Head joints | Head joint angles (up to 3 DoF, rad) | Target head joint angles (rad) |
| `[77, 80)` | $3$ | Mobile base | Planar pose $(x, y, \psi)$ (m, rad) | Local planar motion $(x, y, \psi)$ in body frame |
| `[80, 83)` | $3$ | Head position | Masked in state (arbitrary world origin) | 3-D translation in current head frame (Prediction input only) |
| `[83, 89)` | $6$ | Head orientation | Masked in state (arbitrary world origin) | 6-D relative rotation (`rot6d`) in head frame (Prediction input only) |
| `[89, 95)` | $6$ | Head 6-axis IMU | 3-D angular vel. (rad/s) + 3-D linear accel. ($\text{m/s}^2$) | 3-D angular vel. + 3-D linear accel. (Prediction input only) |
| `[95, 100)` | $5$ | Reserved (tail) | Zero-padded and masked | Zero-padded and masked |
| **Total** | **100** | 58-D bimanual arm/EEF/gripper/hand + 12-D torso/lift/head/base + 15-D egocentric head motion/IMU + 15-D reserved |  |  |

## A.2 Pre-Training and Post-Training Hyperparameters

All Stage 1 runs train the PerAction core and Query Decoder from scratch for 1 epoch (ZeRO-2, `bf16`) using AdamW ($\beta=(0.9, 0.95)$, weight decay $0.01$ on non-1D parameters, gradient clip $1.0$), peak LR $2.8\times 10^{-4}$ ($0.1\times$ multiplier with frozen vocabulary embeddings for co-trained VLM Cognition-Sys1 encoders; 5% warmup), and loss weights $(\lambda_{\mathrm{act}}, \lambda_{\mathrm{state}}, \lambda_{\mathrm{vis}}, \lambda_{\mathrm{int}}, \lambda_{\mathrm{prog}}, \lambda_{\mathrm{subgoal}}) = (1.0, 0.5, 0.5, 0.5, 0.1, 0)$; the codebase uses the equivalent reversed parameterization $\sigma = 1 - \tau$ ($x^\sigma = (1 - \sigma)x + \sigma\epsilon$, predicting $\epsilon - x$). The released Apexio-1.0 family (with `HY-Embodied-0.5` as Cognition-Sys1) uses global bs 3,840 (cosine); ablations use global bs 4,096 (cosine for co-trained VLMs, WSD with 10% decay for `UMT5-small-trim32k` and frozen-pool runs, where 10k kept robot hours equal 9.5k effective hours). Stage 2 reuses the same optimizer and cosine schedule (5% warmup) with $\lambda_{\mathrm{vis}}=\lambda_{\mathrm{int}}=1.5$ and $\lambda_{\mathrm{subgoal}}=0.05$ (Table 9).

max width=

| **Experiment / Benchmark** | **PerAction** | **Cognition-Sys1 (Readout, Status)** | **Data / Schedule / Stage-2 Settings** |
|:---|:--:|:---|:---|
| *Stage 1: Cross-Embodiment Pre-Training (PerAction from scratch, 1 epoch, peak LR $2.8\times 10^{-4}$, global bs 4,096 unless noted)* |  |  |  |
| Released family (§5.4, §5.5) | `nano` / `s` / `m` | `HY-Embodied-0.5` (register, trainable) | 10k h kept robot (cosine, global bs 3,840) |
| Real-robot base (§5.2, §5.3, §5.5) | `s` | 2B embodied post-trained VLM (register, trainable) | 30.6k h effective robot+UMI (cosine) |
| Data scaling (§5.5) | `s` | `UMT5-small-trim32k` (pool, frozen) | 3k / 5k / 10k h kept robot; 20k h robot+UMI (WSD) |
| Sys1 interface ablation (§5.4) | `s` | `UMT5-small-trim32k` (pool, trainable) | 10k h kept robot (WSD) |
| Sys1 interface ablation (§5.4) | `s` | `Qwen3.5-0.8B` (pool, frozen / trainable) | 10k h kept robot (WSD / cosine) |
| Sys1 register ablation (§5.4, ) | `s` | `Qwen3.5-0.8B` / `Qwen3.5-2B` (register, trainable) | 10k h kept robot (cosine) |
| Core ablations (§5.6) | `s` (6/8/3 FFN) | `Qwen3.5-0.8B` (register, trainable) | 10k-h-scale ablation lineage (cosine, global bs 2,048) |
| *Stage 2: Target-Embodiment Post-Training ($\lambda_{\mathrm{vis}}=\lambda_{\mathrm{int}}=1.5$, $\lambda_{\mathrm{subgoal}}=0.05$)* |  |  |  |
| RoboTwin 2.0 (released family) | `nano` / `s` / `m` | `HY-Embodied-0.5` (register, trainable) | Global bs 792, peak LR $1.4\times 10^{-4}$, 20k steps |
| RoboTwin 2.0 (ablations) | `nano` / `s` / `m` | Matched to Stage 1 ablation checkpoint | Global bs 800, peak LR $1.4\times 10^{-4}$, 20k steps |
| AgiBot G2 (real robot) | `s` | 2B embodied post-trained VLM (register, trainable) | Global bs 128, peak LR $1.0\times 10^{-4}$, 6 epochs |

## A.3 Event Trigger Implementation Details

Algorithm 1 specifies the complete runtime Event Trigger logic used in our real-robot deployment (§5.2–§5.3). At each control step $t$, once the visual prediction issued $H$ steps earlier matures, the trigger computes standardized visual feature deviation (`vis_err`, defined as the mean of the top-10% per-patch cosine distances $1 - \cos(\hat{v}_{t \mid t-H}, v_t)$ across camera views). For proprioception, the control layer streams every 15-step predicted state trajectory into the trigger buffer; each newly arrived realized state is paired with the corresponding step of the *oldest covering rollout* in the buffer to compute the standardized $L_2$ error, and `state_err` takes the maximum across steps paired in the same batch (matching the full $1.0$ s horizon terminal error under steady-state streaming). During stationary standby, the adaptive threshold `idle_thresh` activates only after the quiet-sample window $\mathcal{W}$ has accumulated at least `BASELINE_MIN` $= 100$ quiet samples ($\approx 7\text{--}8$ s), remaining $+\infty$ during cold start to prevent transient false wake-ups right after stopping or switching subgoals. All anomaly and scene-change comparisons use non-strict inequalities ($\ge$) and emit a two-stage event: crossing a threshold triggers an immediate `onset` wake-up (subject to the shared $2.0$ s cooldown), and once the signal remains below threshold for `settle_s` $= 2.0$ s continuously, the event closes with a `change` emission carrying uniformly sampled keyframes captured across the event window. Pending prediction buffers and the $120$ s quiet-sample window $\mathcal{W}$ are cleared on subgoal switches, operator interventions, and motion–rest transitions. Although the released codebase exposes an optional lightweight visual-change gate (`trigger.gate`) in front of escalation, it is disabled by default and turned off in all experiments reported here so every wake-up relies purely on internal PerAction signals.

Realized observation $(s_t, v_t)$, matured visual prediction $\hat{v}_{t \mid t-H}$, buffered 15-step state rollouts, progress $\hat{\rho}_t$, current subgoal $g_t$, base pose, quiet-sample window $\mathcal{W}$ ($120$ s, `BASELINE_MIN` $= 100$), quiet settle time `settle_s` $= 2.0$ s, elapsed time since last wake-up `t_since_wakeup` Escalation event or `None` Reset prediction buffer, active event state, quiet-sample window $\mathcal{W}$, and subgoal step counter `vis_err` $\gets \operatorname{dist}_v(\hat{v}_{t \mid t-H},\, v_t)$ `state_err` $\gets \max_{k \in \text{arrived}} \operatorname{dist}_s(\hat{s}^{\text{oldest}}_{k},\, s_k)$ Close event and emit `change` with uniformly sampled keyframes from the event window `None` Open/update event window; `execution_anomaly` (`onset`) `subgoal_complete` `nav_arrived` `idle_thresh` $\gets +\infty$ `idle_thresh` $\gets p_{20}(\mathcal{W}) + \max\big(0.05,\, 3(p_{50}(\mathcal{W}) - p_{20}(\mathcal{W}))\big)$ Open/update event window; `standby_event` (`onset`) Append `vis_err` to quiet-sample window $\mathcal{W}$ Open/update event window; `standby_event` (`onset`) `None`

## A.4 Exact MoT Block-Attention Partition

For clarity of exposition, Equation 2–Equation 3 and Figure 4 in §3.3 present the PerAction token sequence as six logical blocks. In the trained checkpoints and released implementation, the attention mask is defined over integer block ranks such that a query token $q$ attends to a key token $k$ if and only if $\operatorname{rank}(k) \le \operatorname{rank}(q)$ and the Prediction branch ($\operatorname{rank}(q) \ge 5$) masks out the entire Action branch ($\operatorname{rank}(k) \in \{1, 2, 3\}$):

- **Perception Expert:** context visual and proprioceptive tokens $O_t = (v_t, s_t)$ occupy **rank 0**.

- **Action Expert:** cached goal tokens $G_t$ occupy **rank 1**; the progress/subgoal readout tokens $R$ and the 64 learnable intent queries $Q$ share **rank 2** (mutually bidirectional, while keeping $G_t$ unable to attend backward to $R$); noisy action tokens $A_t^\tau$ occupy **rank 3**.

- **Prediction Expert:** clean committed-action tokens $A_t$ occupy **rank 5**; noisy future proprioceptive trajectory tokens $s_{t+1:t+H+1}^\tau$ occupy **rank 6**; noisy terminal visual tokens $v_{t+H}^\tau$ occupy **rank 7**.

This refined partition adds two unidirectional constraints within the six logical blocks of §3.3: (i) placing $R$ at rank 2 alongside $Q$ prevents readout tokens from perturbing the cached goal representation $G_t$ (rank 1), and (ii) splitting $O_{t+H}^\tau$ into rank 6 ($s_{t+1:t+H+1}^\tau$) followed by rank 7 ($v_{t+H}^\tau$) lets terminal visual prediction condition on the forecasted proprioceptive trajectory while preventing noisy visual patches from attending backward into proprioceptive state prediction. On the Cognition-Sys1 side, `HY-Embodied-0.5` linearly fuses the 32 register hidden states across 0-based layers $\{6, 11, 16, 21, 26, 31\}$, while `Qwen3.5-0.8B` fuses its six full-attention layers.

# B Prediction Expert Diagnostics

This appendix complements §5.3 and §5.5 with full-trial internal trigger traces, a continuous-operation goal-isolation ablation, 15-step proprioceptive rollout diagnostics, a multi-step flow-denoising comparison, and offline pixel-space decoding of zero-shot Stage 1 and matched Stage 2 latent predictions.

## B.1 Continuous Event-Trigger Signals and Goal-Isolation Ablation

![](images/34e296fbe305e867094f588b0786858da54284214d5b7beaabaca52021724970.webp)

Figure 9: **Continuous Event-Trigger signals and goal-isolation ablation over one tea-room trial.** All three aligned tracks span the same 9-minute near-median run shown in Figure 5a (5,352 control steps). **(a)** Goal-conditioned visual discrepancy baseline obtained from the Action branch’s action-free Query Decoder: lacking an action input during goal-free standby (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>g</mi><mi>t</mi></msub><mo>=</mo><mi>⌀</mi></mrow><annotation encoding="application/x-tex">g_t = \varnothing</annotation></semantics></math>), its quiet floor hovers at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0.471</mn><mo>±</mo><mn>0.030</mn></mrow><annotation encoding="application/x-tex">0.471 \pm 0.030</annotation></semantics></math> with a narrow <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1.29</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">1.29\times</annotation></semantics></math> event peak-to-threshold margin. **(b)** Goal-isolated Prediction Expert (`vis_err`) under stationary hold actions (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">a=0</annotation></semantics></math>) during standby: the quiet floor drops by 60% to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.190</mn><annotation encoding="application/x-tex">0.190</annotation></semantics></math>, sharpening human-entry spikes by <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2.5</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">2.5\times</annotation></semantics></math> to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>3.23</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">3.23\times</annotation></semantics></math> the adaptive threshold and achieving 100% boundary recall and 100% presence precision (at margin <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.10</mn><annotation encoding="application/x-tex">0.10</annotation></semantics></math>). **(c)** Proprioceptive discrepancy (`state_err`, left axis) and estimated subgoal progress (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mover><mi>ρ</mi><mo accent="true">̂</mo></mover><mi>t</mi></msub><annotation encoding="application/x-tex">\hat{\rho}_t</annotation></semantics></math>, right axis) over the same run, showing a benign contact-wrench spike during `wipe_stains` (adjudicated as `continue` by Cognition-Sys2) and smooth progress crossings at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mover><mi>ρ</mi><mo accent="true">̂</mo></mover><mi>t</mi></msub><mo>=</mo><mn>0.85</mn></mrow><annotation encoding="application/x-tex">\hat{\rho}_t = 0.85</annotation></semantics></math> ending manipulation skills.

Figure 9 tracks all internal signals of Algorithm 1 across the near-median continuous trial of Figure 5a and directly compares goal-conditioned versus goal-isolated visual forecasting over the same timeline. Because the Action branch’s Query Decoder conditions on cached goal tokens without taking committed actions, forecasting during goal-free standby ($g_t = \varnothing$) is ill-defined: its empty-scene error floor remains elevated at $0.471 \pm 0.030$, higher than active manipulation ($0.218$ during cup placement) and leaving only a $1.29\times$ peak-to-threshold margin on human visits (Figure 9a). By contrast, conditioning the goal-isolated Prediction Expert on the stationary hold action ($a=0$) lowers the quiet standby floor by 60% to $0.190$ ($0.125$ in the initial standby segment) and lifts the mean event peak-to-threshold ratio by $2.5\times$ to $3.23\times$ (Figure 9b). Across two full-length trials evaluated at native control frequency, raising the standby margin in Algorithm 1 from $0.05$ to $0.10$ yields 100% boundary recall (12/12) and 100% presence precision (14/14) for the goal-isolated Prediction Expert, whereas the goal-conditioned baseline drops to 67% recall under the same margin. Panel (c) aligns the remaining two internal signals over the same trial: `state_err` stays well below its $8.0$ threshold throughout standby, navigation, and cup placement, spiking only during deformable wiping contact (where Cognition-Sys2 inspects the scene and issues `continue`), whereas predicted progress $\hat{\rho}_t$ climbs smoothly during each skill and triggers `subgoal_complete` upon reaching $0.85$.

## B.2 Proprioceptive Rollout Fidelity and Contact-Wrench Attribution

![](images/4dfdbd1a9c4913efdc3cfa720cae2bbf6d93b3ee2508e2f0556bfe92aff768bc.webp)

Figure 10: **Proprioceptive consequence rollouts (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi><mo>=</mo><mn>15</mn></mrow><annotation encoding="application/x-tex">H=15</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math> s) and contact-wrench error attribution.** Four representative real-robot windows compare ground-truth executed states (solid black), commanded targets from the policy chunk <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">l</mi></mrow></msub><annotation encoding="application/x-tex">a_{\mathrm{pol}}</annotation></semantics></math> (dotted amber), Prediction Expert rollouts conditioned on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">l</mi></mrow></msub><annotation encoding="application/x-tex">a_{\mathrm{pol}}</annotation></semantics></math> (dashed blue), and rollouts conditioned on the realized action <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow></msub><annotation encoding="application/x-tex">a_{\mathrm{real}}</annotation></semantics></math> (dash-dotted teal). **Top:** Actuated kinematics (right end-effector displacement, gripper aperture, and base forward speed <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>v</mi><mi>x</mi></msub><annotation encoding="application/x-tex">v_x</annotation></semantics></math>). **Middle:** Normalized 6-DoF right-wrist force–torque channels (solid GT vs. dashed prediction). **Bottom:** Per-step proprioceptive discrepancy `state_err`<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><mi>k</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(k)</annotation></semantics></math> against the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.0</mn><annotation encoding="application/x-tex">8.0</annotation></semantics></math> anomaly threshold, with the dotted coral curve isolating the right-wrist wrench <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>2</mn></msub><annotation encoding="application/x-tex">L_2</annotation></semantics></math> contribution.

Figure 10 audits 15-step ($1.0$ s) proprioceptive rollouts across normal manipulation, surface-contact wiping, and human-contact anomalies. During normal cup carrying and release (Columns 1–2), the robot’s low-level impedance controller lags behind the policy’s lookahead chunk $a_{\mathrm{pol}}$ over a $1.0$ s horizon, reaching the commanded displacement near $+2.0$ s. Across all four windows, when conditioned on $a_{\mathrm{pol}}$, the Prediction Expert tracks commanded end-effector targets within $2.8\text{--}4.3$ mm mean absolute error (MAE); when conditioned on the realized motion $a_{\mathrm{real}}$, it tracks executed end-effector displacement within $2.5\text{--}3.8$ mm MAE and matches terminal gripper aperture ($0.85$ vs. $0.86$ GT). This separation confirms millimeter-level kinematic fidelity rather than prediction drift. Columns 3–4 corroborate the execution-anomaly breakdown in §5.3: during deformable wiping contact (Column 3), counter resistance restricts downward motion and drives a rapid wrench divergence (`state_err` $= 12.7$, 93.5% from the right-wrist 6-DoF wrench channels); when a bystander leans against the right arm during return navigation (Column 4), external contact drives `state_err` $= 16.9$ under both $a_{\mathrm{pol}}$ and $a_{\mathrm{real}}$ (99.5% from right-wrist wrench), prompting Cognition-Sys2 to issue a safety `hold`.

## B.3 One-Step vs. Multi-Step Consequence Rollout

![](images/3bfbce1bcf6895ba8a26e49fb17c2f3f5b9cea4c90edfd7f387463c843746790.webp)

Figure 11: **Flow-denoising step trade-off between 1-step MMSE scoring and multi-step visual sharpness.** **(a)** Head-camera (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>12</mn><mo>×</mo><mn>16</mn></mrow><annotation encoding="application/x-tex">12\times 16</annotation></semantics></math> patches) latent predictions decoded offline via a frozen RAEv2 (`dinov3l-k7`) decoder across 1, 4, and 10 flow steps for Stage 1 zero-shot manipulation (`wipe_stains`, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.1</mn><annotation encoding="application/x-tex">15.1</annotation></semantics></math> cm sweep) and matched Stage 2 navigation (`navigate_to_sink`, same window as Figure 6a Row 2); corner badges report head feature MSE (`M`) and mean patch <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>2</mn></msub><annotation encoding="application/x-tex">L_2</annotation></semantics></math> feature norm (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="true" form="prefix">‖</mo><mi>v</mi><mo stretchy="true" form="postfix">‖</mo></mrow><annotation encoding="application/x-tex">\lVert v \rVert</annotation></semantics></math>). **(b)** Mean head feature MSE (top) and patch feature norm <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mrow><mo stretchy="true" form="prefix">‖</mo><mi>v</mi><mo stretchy="true" form="postfix">‖</mo></mrow><mn>2</mn></msub><annotation encoding="application/x-tex">\lVert v \rVert_2</annotation></semantics></math> against the ground-truth norm (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.5</mn><annotation encoding="application/x-tex">31.5</annotation></semantics></math>, dotted line; bottom) aggregated over the 6 curated manipulation and 5 curated navigation windows across 1, 4, and 10 steps.

We compare our 1-step online consequence rollout (§3.3) against multi-step flow denoising (4 and 10 steps) under identical initial noise seeds. On the deployed AgiBot G2 checkpoint, 1-step flow achieves slightly lower visual feature MSE than 4-step sampling across navigation, manipulation, and standby (*e.g.*, $0.265$ vs. $0.292$ on `navigate_to_sink`, $0.096$ vs. $0.099$ on `put_cup_right_of_sink`, and $0.158$ vs. $0.173$ during stationary standby) with indistinguishable spatial PCA structure. Decoding the predicted head-camera latents offline through a frozen RAEv2 decoder () clarifies the underlying mechanism (Figure 11): across both Stage 1 zero-shot manipulation and Stage 2 navigation, 1-step integration estimates the minimum-MSE (MMSE) conditional expectation, yielding the lowest feature MSE across all 533 real-robot windows (Table 10) at the cost of modest patch-norm shrinkage (relative to the ground-truth mean norm of $31.5$) and slight edge ghosting on fast-moving arms or rotating counters. Increasing integration to 4 and 10 steps progressively restores the patch feature norm toward the ground-truth manifold and sharpens decoded contours into single crisp edges. Online deployment therefore retains 1-step rollout for minimal MSE discrepancy scoring at only $4.4$ ms isolated prediction time (§5.4, Table 4), whereas the offline pixel-space visualizations in report both 1-step and 10-step decodings.

max width=

|  |  | **Head Feature MSE** $\downarrow$ | **Cosine ($a_{\mathrm{real}}$)** $\downarrow$ | **Win (%)** $\uparrow$ | **RAEv2 Pixel vs. GT (`ub`)** |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-5 (lr)6-7 (lr)9-11 **Subset** | **Model (Flow Steps)** | $a_{\mathrm{real}}$ | $a=0$ | $a_{\mathrm{rev}}$ | `cos` | `vis_err` | $a_{\mathrm{real}} < a_{\mathrm{rev}}$ | **PSNR** $\uparrow$ | **SSIM** $\uparrow$ | **LPIPS** $\downarrow$ |
| *Manipulation ($N=190$: `put_cup` 84 + `wipe_stains` 106; Static Copy MSE $=0.1260$, `cos` $=0.0658$, `vis_err` $=0.2787$)* |  |  |  |  |  |  |  |  |  |  |
| All Manip. | **Stage-1 Zero-Shot (1-step)** | <u>0.1185</u> | 0.1233 | 0.1275 | <u>0.0645</u> | <u>0.2179</u> | 86.3 | <u>29.24</u> | <u>0.933</u> | <u>0.028</u> |
| All Manip. | Stage-1 Zero-Shot (10-step) | 0.1470 | 0.1442 | 0.1573 | 0.0804 | 0.2917 | 78.9 | 28.25 | 0.922 | 0.033 |
| All Manip. | **Stage-2 Matched (1-step)** | **0.1105** | 0.1142 | 0.1197 | **0.0599** | **0.2117** | **88.4** | **29.28** | **0.937** | **0.026** |
| All Manip. | Stage-2 Matched (10-step) | 0.1275 | 0.1306 | 0.1372 | 0.0685 | 0.2521 | <u>86.8</u> | 29.01 | <u>0.933</u> | <u>0.028</u> |
| 1-11 `wipe_stains` ($106$) | Stage-1 Zero-Shot (1-step) | 0.1277 | 0.1342 | 0.1396 | 0.0708 | 0.2487 | 90.6 | **28.15** | 0.925 | 0.033 |
| `wipe_stains` ($106$) | Stage-2 Matched (1-step) | **0.1198** | 0.1244 | 0.1320 | **0.0662** | **0.2443** | **94.3** | 28.01 | **0.929** | **0.030** |
| *Navigation ($N=343$: `nav_to_sink` 156 + `nav_to_home` 187; Static Copy MSE $=0.8731$, `cos` $=0.4591$, `vis_err` $=0.6834$)* |  |  |  |  |  |  |  |  |  |  |
| All Nav. | Stage-1 Zero-Shot (1-step, base masked) | 0.6981 | 0.6979 | 0.6979 | 0.4166 | 0.6440 | 49.0 | 15.66 | 0.525 | 0.370 |
| All Nav. | **Stage-2 Matched (1-step)** | **0.4051** | 0.6047 | 0.6362 | **0.2402** | **0.4452** | **98.0** | **20.35** | **0.669** | **0.193** |
| All Nav. | Stage-2 Matched (10-step) | <u>0.4861</u> | 0.6858 | 0.7388 | <u>0.2789</u> | <u>0.5251</u> | **98.0** | <u>20.25</u> | <u>0.665</u> | **0.193** |

## B.4 Zero-Shot Pixel-Space Decoding of Pre-Trained Latent Predictions

All Prediction Expert diagnostics in Figure 6 and –B.2 evaluate the post-trained AgiBot G2 checkpoint in PCA and cosine-distance space. To verify directly that (i) calibrated DINOv3 predictions capture faithful 3-D physical motion rather than coarse semantic smoothing, and (ii) action-conditioned manipulation dynamics already emerge zero-shot from Stage 1 cross-embodiment pre-training prior to any target-scene or AgiBot G2 fine-tuning, we decode predicted head-camera features back to RGB using an off-the-shelf, completely frozen RAEv2 (`dinov3l-k7` general) ViT-XL decoder \[36\]. Crucially, this decoder is used strictly as an offline visualization probe: it never participates in training or real-time deployment, preserving zero pixel-decoding overhead at $15$ Hz.

#### Feature-Space Alignment and Decoder Upper Bound.

Because our multi-layer DINOv3 ViT-L/16 calibration (§3.3: averaging non-affine LayerNorm outputs across 0-based blocks $\{11, 13, 15, 17, 19, 21, 23\}$ and adding the block-23 spatial mean) is mathematically aligned with the RAEv2 `dinov3l-k7` encoder space, inverting our per-channel corpus standardization maps native $12\times 16$ head-camera tokens directly into the frozen decoder’s input space (we skip the two wrist views, whose supervision targets apply $2\times 2$ spatial max-pooling to $6\times 8$). Across all 533 real-robot tea-room evaluation windows ($192\times 256$ head RGB), decoding ground-truth features $\mathrm{RAEv2}(v_{t+H})$ achieves a mean reconstruction upper bound of $28.91$ dB PSNR, $0.864$ SSIM, and $0.043$ LPIPS (AlexNet) with round-trip pixel error $\le 1/255$ and no color shift or grid artifacts.

#### Matched Zero-Shot vs. Post-Trained Protocol.

We compare the 10k-hour robot-only Stage 1 `s`-tier checkpoint (`Qwen3.5-2B` Cognition-Sys1, $4/6/2$ FFN; Table 9) evaluated strictly zero-shot on unseen AgiBot G2 tea-room recordings against its directly matched Stage 2 checkpoint fine-tuned on the 6.95 h AgiBot G2 dataset (same architecture and FFN multipliers; the deployed Stage 2 checkpoint with a 2B embodied post-trained VLM as Cognition-Sys1 exhibits the same quantitative trends across all 533 windows). For Stage 1 zero-shot inference, AgiBot G2 observations and actions are mapped into the 100-D unified slot space (Table 8), activating only the 20 overlapping bimanual EEF and gripper channels trained in Stage 1 (left `[7,17)`, right `[47,57)`) while masking out the 80 inactive dimensions, including Stage 2 wrist force–torque channels and the untrained mobile-base slot `[77,80)` (verified $\max|\text{inactive}| = 0.0$). Swapping $G_t$ across cross-skill prompts, zero tensors, and $\mathcal{N}(0, 1000^2)$ noise yields $\max|\Delta\text{feat}| = 0.0$ and $\max|\Delta\mathrm{RGB}| = 0/255$ across both 1-step and 10-step decodings (versus $348.0$ on the Action branch’s intent queries), confirming pixel-exact goal isolation.

![](images/159585093d1e5ee3c971db07ffb6aae5149049ead1af77abe37e5c6aff07872b.webp)

Figure 12: **Offline frozen-RAEv2 pixel decoding of Stage 1 zero-shot and matched Stage 2 predictions on unseen tea-room scenes (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi><mo>=</mo><mn>15</mn></mrow><annotation encoding="application/x-tex">H=15</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math> s).** Five representative head-camera windows compare input <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">G</mi><mi mathvariant="normal">B</mi></mrow><mi>t</mi></msub><annotation encoding="application/x-tex">\mathrm{RGB}_t</annotation></semantics></math>, realized <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">G</mi><mi mathvariant="normal">B</mi></mrow><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow></msub><annotation encoding="application/x-tex">\mathrm{RGB}_{t+H}</annotation></semantics></math>, ground-truth decoded upper bound <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">v</mi><mn mathvariant="normal">2</mn></mrow><mo stretchy="false" form="prefix">(</mo><msub><mi>v</mi><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow></msub><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\mathrm{RAEv2}(v_{t+H})</annotation></semantics></math>, Stage 1 zero-shot predictions (1-step MMSE and 10-step flow), and matched Stage 2 predictions (10-step flow). Corner badges report head feature MSE (`M`, with ratio to static copy), top-10% patch cosine error (`v`), and upper-bound SSIM/LPIPS vs. raw <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">G</mi><mi mathvariant="normal">B</mi></mrow><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow></msub><annotation encoding="application/x-tex">\mathrm{RGB}_{t+H}</annotation></semantics></math>. Cyan dashed boxes mark identical active arm/object motion regions of interest (ROIs) across columns in Rows 1–3. Stage 1 transfers zero-shot bimanual arm kinematics onto the unseen AgiBot G2 robot and tea-room scene (Rows 1–2), whereas Stage 2 sharpens scene-specific object contact (Row 3), activates mobile-base ego-motion via slot `[77,80)` (Row 4), and stabilizes multi-step rollout on out-of-distribution standby views (Row 5).

#### Zero-Shot Manipulation Dynamics vs. Stage 2 Embodiment Extension.

Table 10, Figure 12, and Figure 13 reveal a clean separation between cross-embodiment physical priors learned in Stage 1 and target-specific capabilities added in Stage 2:

- **Zero-shot bimanual kinematics from Stage 1 pre-training:** Without seeing a single AgiBot G2 or tea-room frame, Stage 1 (1-step) already orders manipulation errors strictly as $a_{\mathrm{real}}\ (0.1185) < a=0\ (0.1233) < \text{Copy}\ (0.1260) < a_{\mathrm{rev}}\ (0.1275)$ across all 190 real-robot manipulation windows, beating reversed actions on $86.3\%$ of windows ($90.6\%$ on high-amplitude `wipe_stains`, matching deployed Stage 2) and reducing `vis_err` by $21.8\%$ over static copy ($0.2787 \to 0.2179$), with decoded fidelity of $29.24$ dB PSNR, $0.933$ SSIM, and $0.028$ LPIPS relative to $\mathrm{RAEv2}(v_{t+H})$ (and similarly $77.3\%$ win rate on 22 supplementary `tidy_wooden_box` windows). Visually, Stage 1 accurately tracks $15.1$ cm wiping sweeps and $19.3$ cm arm retractions (Figure 12, Rows 1–2) and responds cleanly to synthetic $\pm 18$ cm lateral right-arm counterfactuals under Common Random Numbers while leaving the background counter undisturbed (Figure 13a, localized arm-workspace shift $\mathrm{RMSE}=0.345$). Fine-tuning in Stage 2 further sharpens target-specific object-contact coupling, such as wooden-box rotation when pushed (Figure 12, Row 3; MSE $0.19 \to 0.15$).

- **Controlled negative test on mobile navigation:** Because the 10k-hour robot-only Stage 1 checkpoint does not train the mobile-base slot `[77,80)`, masking that slot provides a clean negative control: Stage 1 predicts static frames across all 343 navigation windows ($49.0\%$ `real` vs. `rev` win rate; exact $0.000$ synthetic yaw shift in Figure 13b). Activating the base-velocity slot in Stage 2 drops navigation MSE nearly $2\times$ ($0.698 \to 0.405$, and $4.3\times$ on lateral `navigate_to_sink_left`), lifts decoded PSNR by $+4.7$ dB ($15.66 \to 20.35$ dB), halves LPIPS ($0.370 \to 0.193$), and reaches $98.0\%$ counterfactual causality, rotating the entire counter smoothly under both realized and synthetic $\pm 0.35$ rad/s yaw commands (Figure 12 Row 4; Figure 13b).

- **Standby ($a=0$) and out-of-distribution multi-step drift:** On corridor standby views far from tabletop manipulation pre-training (Figure 12, Row 5), Stage 1 1-step MMSE still holds the static background steady (MSE $0.42 < \text{Copy}\ 0.54$), whereas 10-step generative sampling exhibits mild out-of-distribution perspective drift (MSE $0.63$). Stage 2 adaptation eliminates this drift even at 10 steps (MSE $0.51$), locking the empty counter and leaving the entering pedestrian as the sole localized source of visual surprise.

![](images/17514f4af60bb25810e4349089c1f0c6153fc38d10ad45c6cd821bcd10b21c68.webp)

Figure 13: **Same-frame pixel-space action counterfactuals under Common Random Numbers (10-step flow + frozen RAEv2).** **(a)** Zero-shot Stage 1 manipulation anchor (`wipe_stains`, unseen scene and robot): varying only the committed right-arm EEF chunk sweeps the decoded arm along <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow></msub><annotation encoding="application/x-tex">a_{\mathrm{real}}</annotation></semantics></math>, holds it static at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">a=0</annotation></semantics></math>, retracts it under SE(3)-reversed <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">v</mi></mrow></msub><annotation encoding="application/x-tex">a_{\mathrm{rev}}</annotation></semantics></math>, or swings it across the workspace under synthetic <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>±</mi><mn>18</mn></mrow><annotation encoding="application/x-tex">\pm 18</annotation></semantics></math> cm lateral actions (purple badges), while keeping the marble wall and sink static (localized viridis shift map, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mo>=</mo><mn>0.345</mn></mrow><annotation encoding="application/x-tex">\mathrm{RMSE}=0.345</annotation></semantics></math>). **(b)** Matched Stage 2 navigation anchor (same frame as Figure 6a Row 2): activating the mobile-base velocity slot rotates the entire tea-room counter smoothly under <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow></msub><annotation encoding="application/x-tex">a_{\mathrm{real}}</annotation></semantics></math> and synthetic <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>±</mi><mn>0.35</mn></mrow><annotation encoding="application/x-tex">\pm 0.35</annotation></semantics></math> rad/s yaw commands (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mo>=</mo><mn>0.805</mn></mrow><annotation encoding="application/x-tex">\mathrm{RMSE}=0.805</annotation></semantics></math>), whereas Stage 1 with masked base slot `[77,80)` yields an exact <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.000</mn><annotation encoding="application/x-tex">0.000</annotation></semantics></math> counterfactual shift. Vertical cyan dashed lines mark the stationary (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">a=0</annotation></semantics></math>) reference position of the right arm in (a) and the sink edge in (b) across all counterfactual columns. Bottom rows overlay per-patch cosine error (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>−</mo><mi mathvariant="normal">cos</mi></mrow><annotation encoding="application/x-tex">1-\cos</annotation></semantics></math> vs. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>v</mi><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow></msub><annotation encoding="application/x-tex">v_{t+H}</annotation></semantics></math>) on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">G</mi><mi mathvariant="normal">B</mi></mrow><mrow><mi>t</mi><mo>+</mo><mi>H</mi></mrow></msub><annotation encoding="application/x-tex">\mathrm{RGB}_{t+H}</annotation></semantics></math> under a shared color scale alongside <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>2</mn></msub><annotation encoding="application/x-tex">L_2</annotation></semantics></math> feature shift relative to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>a</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">a=0</annotation></semantics></math> (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi mathvariant="normal">Δ</mi><mi>h</mi></mrow><annotation encoding="application/x-tex">\Delta h</annotation></semantics></math>).

# C Top-Down Grounding and Cross-Tier Interface Diagnostics

Complementing the bottom-up Prediction Expert diagnostics in Appendix B, this appendix examines the top-down delegation pathway from two angles: (i) how in-sequence register readout reshapes cached goal token geometry and causal sensitivity in Cognition-Sys1 (), and (ii) what causally drives clean-to-randomized failures on RoboTwin 2.0 and why one-shot top-down disambiguation yields high leverage ().

## C.1 Representation Geometry vs. Causal Sensitivity in Cached Goal Tokens

In §5.4 (Table 5), switching Cognition-Sys1 readout from post-hoc query pooling to 32 in-sequence learnable registers produced the largest single-step C2R jump ($+13.0$ pp). To understand how these 32 cached goal tokens $G_t$ operate internally, we analyze a Stage 1 pre-training diagnostic pair at 40k steps sharing the same `s`-scale PerAction core and pre-training mixture, comparing a frozen 2B embodied post-trained VLM with single-layer 32-query cross-attention pooling against the same VLM co-trained with 32 in-sequence registers (fusing six layers into $G_t$). Because this diagnostic pair varies readout and VLM trainability together, it characterizes representation geometry rather than isolating readout alone (which is isolated in Table 5). We evaluate 240 samples per source across 11 pre-training sources (excluding one source whose action normalization differed between runs), measuring both $G_t$ token geometry and PerAction open-loop action L1 changes ($\Delta\%$) under causal interventions with matched noise seeds (Table 11).

max width=

| **Token Geometry Metric ($G_t$)** | **Frozen Pool** | **Co-Trained Reg.** | **Causal Intervention (11-Src Mean)** | **Frozen Pool** | **Co-Trained Reg.** |
|:---|:--:|:--:|:---|:--:|:--:|
| Effective rank (32 tokens, per sample) | $\approx 9.5$ | $\mathbf{\approx 1.7}$ | Prompt swap (`prompt_swap`) | $+27\%$ | $\mathbf{+62\%}$ |
| Effective rank (shared component removed) | $\approx 11$ | $\approx 2.5$ | Scene image swap (`image_swap`) | $+1.6\%$ | $\mathbf{+20\%}$ |
| Pairwise token cosine similarity | $\approx 0.23$ | $\approx 0.82$ | Mean source token (`mean_token`) | $+17\%$ | $\mathbf{+42\%}$ |
| Shared-component energy fraction | $\approx 0.26$ | $\approx 0.82$ | Empty prompt (`empty_prompt`) | $+20\%$ | $\mathbf{+55\%}$ |
| Dead slots ($<5\%$ median variance) | $1\text{--}7$ | $\mathbf{0}$ | Zeroing $G_t$ (`zeros`) | $+63\%$ | $+65\%$ |
| Prompt/image variance $V_p/V_i$ (RT-Clean) | $2.3$ | $\mathbf{10.9}$ | Mean true open-loop L1 ($\downarrow$) | $0.0882$ | $\mathbf{0.0858}$ |

#### Low-Rank, High-Signal Reversal.

Judged purely by token geometry, the 32 register tokens could easily be misdiagnosed as collapsed: per-sample effective rank drops from $\approx 9.5$ (pool) to $\approx 1.7$ (register), pairwise cosine similarity rises to $\approx 0.82$, and $82\%$ of token energy lies in a single shared component. Inspecting the input register embeddings rules out optimization stagnation—their pairwise cosine diverges from $0.999999$ at initialization to $0.37$ after training, with convergence emerging inside the VLM’s deeper layers. Crucially, causal interventions reverse the geometric reading: replacing the instruction inflates PerAction open-loop action L1 by $+62\%$ under register readout versus $+27\%$ under pooling, and swapping the Cognition-Sys1 scene image inflates L1 by $+20\%$ versus only $+1.6\%$ under pooling (showing that pooled tokens barely transmit visual scene context). High geometric rank in post-hoc pooling thus reflects unaligned diversity rather than control-relevant signal, whereas co-trained registers compress task and scene semantics into a high-signal principal subspace (also suggesting headroom to reduce the cached token count below 32 in future iterations).

#### Diagnostic Pitfalls for Cross-Tier Interfaces.

Two related measurements warn against relying on non-causal proxies when selecting cross-tier interfaces:

- **Attention mass does not measure causal reliance:** On our post-trained `s`-tier model with the co-trained 2B embodied VLM (register readout), Action tokens assign only $5.5\%$ mean attention mass to $G_t$, yet swapping $G_t$ to another task inflates open-loop action L1 by $2.4\times$ ($0.0224 \to 0.0533$).

- **Open-loop action L1 misranks closed-loop interfaces:** Across controlled RoboTwin 2.0 post-training pairs, register readout exhibits slightly worse post-training open-loop L1 than query pooling ($0.0127$ vs. $0.0124$ on `Qwen3.5-0.8B` in Table 5; $0.0132$ vs. $0.0118$ on the 2B embodied VLM lineage), despite outperforming pooling in closed-loop C2R by more than $+13$ pp. Interface design therefore requires causal intervention probes paired with closed-loop evaluation.

## C.2 Causal Attribution of Domain-Randomization Failures and One-Shot Disambiguation

In §5.5 (Table 6), calling a generative Cognition-Sys2 once at episode start to remove scene distractors lifts flagship `m`-tier C2R from $57.8\%$ to $71.3\%$ ($+13.5$ pp, paired $z = +6.4$, 39 tasks won vs. 9 lost). Here we document the causal attribution study that motivated this one-shot interface probe and clarifies what remains unresolved inside the lower tiers. All attribution experiments below evaluate a controlled `s`-tier checkpoint paired with the co-trained 2B embodied post-trained VLM (10k kept robot hours pre-training, 20k clean-only RoboTwin 2.0 post-training steps; baseline $83.8\%$ C2C, $53.8\%$ C2R across 50 tasks $\times$ 25 episodes). Because this diagnostic model is distinct from the flagship `m`-tier `HY-Embodied-0.5` configuration in Table 6, gains across the two series are complementary rather than additive.

#### Factor Decomposition and Why Auxiliary 3D Supervision Stalled.

Enabling RoboTwin 2.0’s four domain-randomization factors one at a time shows that **tabletop clutter ($\approx 10$ distractor objects) accounts for $73\%\text{--}86\%$ of the full C2R drop**, while table-height shifts account for $\approx 10\%$, surface textures for $5\text{--}7$ pp, and lighting variations for $\approx 0\%$ (removing all four restores $82.9\%$, matching clean $83.8\%$). This immediately explains an earlier negative result: across seven controlled post-training runs adding implicit 3D/4D spatial supervision (aligning intermediate perceptual or intent representations to a frozen 3D foundation teacher with zero inference overhead), C2R stayed at $50.3\%\text{--}52.8\%$, indistinguishable from an un-augmented same-platform reproduction ($51.1\%$). Although failure videos visually resembled geometric imprecision (“reaching near a handle without grasping”), the dominant bottleneck was visual target disambiguation rather than 3D geometry.

max width=

| **Evaluation Suite** | **Rendering / Top-Down Intervention (Physics Unchanged)** | **Success (%)** | **Loss Recovered / Gain** |
|:---|:---|:--:|:--:|
| *Clutter-only scenes (clean reference $= 83.8\%$)* |  |  |  |
| Clutter only | Distractors visible (baseline) | $58.0$ | — |
| Clutter only | Hide distractors in Cognition-Sys1 initial frame only | $68.9$ | $42\%$ of clutter loss |
| Clutter only | Hide distractors in PerAction live context only (steps $\ge 1$) | — | $44\%$ of clutter loss |
| Clutter only | Hide distractors at step 0 only (Sys1 + first 15-step chunk) | — | $77\%$ of clutter loss |
| Clutter only | **Hide distractors in all views, all steps** | $\mathbf{83.0}$ | $\mathbf{97\%}$ **of clutter loss** |
| *Full 4-factor domain randomization (C2R)* |  |  |  |
| Full C2R (`s`, 2B VLM) | Standard randomized views (baseline) | $53.8$ | — |
| Full C2R (`s`, 2B VLM) | **Oracle twin-render hide distractors at step 0 only** | $\mathbf{67.6}$ | $\mathbf{+13.8}$ **pp ($z=+6.7$, $46\%$ of C2R gap)** |
| Full C2R (`m`, `HY-0.5`, Table 6) | Generative Cognition-Sys2 edit at step 0 (`gemini-nano-banana-2.1`) | $71.3$ (vs. $57.8$) | $+13.5$ pp ($z=+6.4$) |

#### Twin-Rendering Causal Intervention (Visual Clutter vs. Physical Collision).

To separate visual interference from physical obstruction, we re-render identical clutter-only episodes while hiding distractor meshes from camera views yet keeping their collision bodies intact (Table 12). Hiding distractors visually across all steps lifts success from $58.0\%$ back to $83.0\%$—recovering **$97\%$ of the clutter-only drop**—confirming that the failure is purely visual rather than collision-induced. Decomposing by viewpoint and timing reveals where interference acts: clutter enters predominantly through the head camera ($\approx 80\%$ vs. $37\%$ via wrists, overlapping), and hiding distractors at **step 0 alone** (affecting Cognition-Sys1’s cached frame and the first 15-step chunk while leaving real distractors visible thereafter) already recovers $77\%$ of clutter-only loss. Isolating the two pathways shows complementary mechanisms over 972 episodes: distractors in PerAction’s live visual context alone induce a non-specific $1.6$ cm first-chunk fingertip drift (cosine $+0.31$ toward the target), whereas distractors in Cognition-Sys1’s initial frame alone deflect fingertip motion **away from the target** (cosine $-0.07$) and **toward the nearest distractor** ($+0.10$)—an anchoring error propagated across the episode via $G_t$.

#### Saliency Shortcuts and Implications for Cross-Tier Interfaces.

Spatial attention probing on the same checkpoint explains why this anchoring failure arises. Measuring attention density within a $1.5$-patch circle around the projected target location (normalized by uniform density and paired with an off-task control circle from another episode to exclude center bias) confirms that spatial selection occurs at the intent queries $Q$ ($1.48\times$ vs. $1.06\times$ control in C2C; $1.23\times$ vs. $1.05\times$ in C2R) rather than at Cognition-Sys1 tokens ($1.00\text{--}1.09\times$). Yet swapping the instruction to an unrelated task barely changes intent-query focus ($1.48 \to 1.46$ in C2C; $1.23 \to 1.20$ in C2R), and zeroing $G_t$ preserves $90\%$ of the Query Decoder’s future-residual $R^2$ on clean scenes ($0.474 \to 0.427$, vs. $20\%$ when blacking out the head camera). Because the most salient object coincides with the instructed target in clean demonstrations, clean-only training admits a *saliency shortcut*—mirroring the demonstration-success shortcut we identify for goal-conditioned WAMs (§2.2). Furthermore, co-training the VLM purely through action gradients without grounding supervision erodes its native referring-box accuracy on 1,249 reconstructed C2R scenes (from $81\%$ in the base weights to unparseable outputs), leaving $G_t$ carrying task identity ($92.6\%$ task classification accuracy) without explicit spatial coordinates.

Under full 4-factor randomization, hiding distractors only at step 0 raises the `s`-tier checkpoint from $53.8\%$ to $67.6\%$ ($+13.8$ pp, $z=+6.7$, recovering $46\%$ of the entire C2R gap; Table 12), closely mirroring the real-image editing probe of §5.5 ($+13.5$ pp at zero control-loop latency, comparable in magnitude to $3\times$ pre-training data scaling or register readout). While episode-start view editing bypasses rather than eliminates the underlying saliency shortcut, this causal attribution directly guides future iterations (§6): training on multi-intent ambiguous scenes, preserving VLM localization during co-training, and enriching the Cognition-Sys2-to-Sys1 interface with explicitly supervised spatial anchors (target points, boxes, or affordance maps).
