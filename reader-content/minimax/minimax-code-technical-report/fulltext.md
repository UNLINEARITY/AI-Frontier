---
id: minimax:minimax-code-technical-report
title: MiniMax Code: Harness Engineering for Agent Efficiency
source_url: https://arxiv.org/abs/2612.13801v1
source_sha256: 921d66d2bab94c7e8decc4f3576f71f0acf64212550f8b10b11372f3e5eebe87
arxiv_id: 2612.13801
arxiv_version: v1
arxiv_eprint_sha256: d3f11568d8af0b259265263016d6983d1da907a40817508e81d34f1d8710fb8f
arxiv_main_tex: main.tex
---
# MiniMax Code: Harness Engineering for Agent Efficiency

MiniMax Code<sup>1</sup><span style="color: gray"></span>[-AI/minimax-code](https://github.com/MiniMax-AI/minimax-code)

Figure 1: Whole-system efficiency in MiniMax Code. (a) Efficiency is engineered across three human-centered layers—Token, Attention, and Leverage—where savings propagate forward, packaged workflows compound across later tasks, and every gain must pass a non-inferiority quality gate (Section 2). (b) Running the same M4 checkpoint across eight coding-agent harnesses on 230 tasks, MiniMax Code stands on the Pareto frontier, matching Claude Code’s frontier score with 57% fewer tokens per task (Section 6.5).

# 1 Introduction

Agent harnesses are often treated as thin wrappers around a frontier model—craftwork assembled by intuition while real science happens in model training. Yet when we run the same M4 checkpoint inside eight widely used coding-agent harnesses across 230 tasks, the top six finish within 1.31 percentage points of one another ($56.87\%$–$58.18\%$) while spending up to $2.3\times$ as many tokens ($20.68$M vs. $48.23$M per task, and $2.8\times$ across all eight; Section 6.5). Model training sets capability—whether an agent can finish a job—whereas harness engineering governs agent efficiency: what each accepted job costs. Moreover, people—not machines—pay the final bill: an agent that trims machine tokens while leaving a developer exhausted from babysitting windows and repeating instructions has merely shifted compute spend into a human attention tax. We therefore study the model-and-harness pair as an experimental system optimizing *delivered accepted work divided by consumed scarce resource* under a non-inferiority quality gate across three human-centered layers (Figure 1): *Token Efficiency* for machine tokens, *Attention Efficiency* for human attention, and *Leverage Efficiency* for reusable capability.

## 1.1 Why Efficiency, Not Capability

For the past two years, agent benchmarks have primarily rewarded capability ceilings: whether a model can solve a harder problem or sustain a longer horizon on its own. On the suites tracked by \[27\], the task horizon that frontier agents complete at 50% reliability has doubled roughly every seven months since 2019. Yet capability parity on everyday work exposes a stark cost variance across harnesses, turning the deployment bottleneck from *whether* frontier intelligence can finish a job to *whether each accepted task is economical enough—in compute, human supervision, and team reuse—to run across a working day*.

Building MiniMax Code, and using MiniMax Code every day to build MiniMax Code, we meet that cost in three forms:

- **Expensive in tokens and turns.** A successful task can still take a hundred requests, each re-reading a growing context. Tool definitions alone can dominate early turns: 162 connected MCP tools occupy about 46k tokens per request before any work starts (Section 3.2).

- **Tiring.** An agent can finish the job while a person restates constraints, checks progress, and relays context across sessions.

- **Repetitive.** A good workflow stays trapped inside one session; the next teammate or repository starts over.

These costs are not cosmetic. In a randomized trial with experienced open-source maintainers, early-2025 AI tools *increased* completion time by 19% even though participants believed AI had sped them up \[8\]; OpenAI’s account of agent-native engineering likewise names human time and attention as the binding resource \[29\]. Following \[47\], we treat cost alongside quality as a first-class result, extending the denominator beyond machine compute to human attention and reusable capability, and evaluating the full system—a single model or role-assigned model pair inside a harness—against a verifier.

This report makes three contributions, with deliberately uneven empirical maturity across layers:

- **A unified efficiency model** (Section 2): value over resource as a ratio of suite totals, per-layer denominators (including multi-model price-weighted cost), cross-layer propagation equations, and a pre-specified non-inferiority quality gate.

- **Controlled token-layer and cross-harness evidence** (Sections 3 and 6): mechanisms targeting each term of the repeated context bill—Tool Search, programmatic tool calling (PTC), prefix-cache-friendly windows, compaction and memory, and compact browser- and computer-use perception—evaluated on an M4 checkpoint and across Flash-tier models (M3.1-Flash and DeepSeek-V4.1-Flash-1017), alongside an eight-harness comparison on 230 tasks.

- **Attention and leverage protocols, plus cost-efficient model pairing** (Sections 4 and 5): an attention conversion protocol and eight-group evaluation across concurrency caps ($K\in\{3,5\}$) and a 45-setting sensitivity grid; a 111-task coordinator–worker study showing that pairing an M4 coordinator with M3.1-Flash or DeepSeek-V4.1-Flash-1017 workers cuts price-weighted cost by 55%–77% vs. M4 High + M4 Medium under the API pricing scenario while retaining high coordinator rubric scores; and a break-even reuse account for skills, plugins, and Mini Apps.

To support inspection and reproduction of the harness mechanisms studied here, the standalone terminal client, headless CLI, and in-process runtime of MiniMax Code are open-sourced under the MIT license at <https://github.com/MiniMax-AI/minimax-code>.

## 1.2 Three Scarce Resources

L2.5cm L2.6cm L5.6cm L3.6cm Layer & Scarce resource (who pays) & Typical waste & Metric & denominator (Section 2)\
Token Efficiency & Machine tokens (the machine) & Unused tool definitions; full tool outputs pasted back; prefix mutations that miss cache & $\eta_{\mathrm{tok}}=W/\tau$, Eq. (3); $\eta_{\mathrm{cost}}=W/C_{\mathrm{cost}}$, Eq. (4)\
Attention Efficiency & Human attention (the individual) & Restating constraints; relaying between sessions; polling progress; avoidable rework & $E=W/A$, attention minutes $A$, Eq. (6)\
Leverage Efficiency & Reusable capability (the team) & Know-how stays in one session; large context holding cost per installed tool & $\Lambda_c=\sum\Delta/(B+M)$, build & upkeep $B+M$, Eq. (8)\

Figure 2: Where an agent workflow spends each resource (schematic; heights and lengths are not measurements). Every request re-reads its context, human attention handles sessions one at a time, and a reusable capability is built once to lower the cost of later tasks.

Table 1 and Figure 2 contrast the three resources. Machine tokens are billed on every request, so static prefixes and accumulated tool outputs are paid repeatedly. Human attention cannot be parallelized across concurrent sessions without switching overhead ($A_{\mathrm{recap}}$) and repeated steering. Reusable capabilities—skills, plugins, and Mini Apps—require up-front attention to build and add per-request holding cost unless the harness bounds their context footprint. The order token $\rightarrow$ attention $\rightarrow$ leverage runs from the most frequent machine cost to team-level compounding, matching how gains propagate (Section 2.3).

## 1.3 Harness and Model, Tuned Together

Figure 3: Whole-system architecture of MiniMax Code ordered along the three efficiency layers (Token <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Attention <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Leverage). Inside each session, five mechanisms bound token and observation costs; across sessions, an M4 coordinator (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>∼</mo><annotation encoding="application/x-tex">\sim</annotation></semantics></math>10% of delegated tokens) manages one human thread and external state, pairing with Flash workers on routine work while keeping M4 solo for tightly coupled tasks; across tasks, packaged capabilities compound savings under a system-wide quality gate.

This report is written from the harness side. In MiniMax Code, the open-source terminal interface and turn loop (first-party code under the MIT license, retaining upstream notices) build on MIT-licensed `pi` (`pi-mono`) \[68\] and Apache-2.0 `sandbox-runtime` \[6\], with context, tool-discovery, programmatic-calling, perception, coordination, and capability layers built on top (Figure 3). Because interface choices alter what the same model achieves \[63\], we treat efficiency as a property of the pair $(\mathbf{m}, h)$—model policy $\mathbf{m}$ and harness $h$—under four working rules: (1) validate every change against the quality gate of Section 2.4; (2) recalibrate harness thresholds when models change; (3) test whether harness gains transfer across model generations (M3.1-Flash to M4) and external Flash families (DeepSeek-V4.1-Flash-1017, Section 6.4); and (4) exploit role asymmetry—delegated workers consume roughly 90% of tokens while the coordinator consumes roughly 10% yet governs constraint preservation and acceptance—by pairing an M4 coordinator with Flash-tier workers on routine and delegated work while keeping M4 solo for complex single-session tasks (Section 4.4). We apply the same efficiency discipline to developing the harness itself, iterating rapidly with lightweight terminal builds on small human-reviewed diagnostic slices before validating suite-wide quality and cost gains on full and held-out benchmarks (Section 6.1). We do not describe model training; all claims concern how the harness behaves with a given model checkpoint.

# 2 Efficiency Modeling

ifundefineddefinition

This section formalizes value, per-layer resource denominators, cross-layer propagation, and the non-inferiority quality gate shared across Sections 3–6 (full notation summary in Appendix 9.2, Table 17).

## 2.1 Definition

We evaluate a system $s=(m,h)$—a single model $m$ or multi-model policy $\mathbf{m}$ inside harness $h$—on a task suite $\mathcal{X}$. Each task $x$ ends with a normalized verifier score $q(x;s)\in[0,1]$, inducing binary acceptance $a(x;s)\in\{0,1\}$ (pass/fail on binary suites, or strict full credit $a(x;s)=\mathbf{1}[q(x;s)=1]$ on partial-credit suites; Appendix 9.2.2), with task weight $w(x)>0$ (such as professional completion time \[27\]; $w(x)\equiv 1$ in all experiments here, summing over scheduled runs).

Let $c_k(x;s)\ge 0$ be the amount of scarce resource $k$ consumed on task $x$ (accepted or not), and $c_k^{\mathrm{sh}}(s)\ge 0$ be shared consumption not attributable to a single task (such as cross-task switching $A_{\mathrm{recap}}$ or global coordinator overhead). Delivered value and resource-$k$ efficiency are $$\begin{equation}
  W(s)=\sum_{x\in\mathcal{X}} w(x)\,a(x;s),
  \qquad
  \eta_k(s)
  \;=\;
  \frac{W(s)}{\sum_{x\in\mathcal{X}} c_k(x;s) \;+\; c_k^{\mathrm{sh}}(s)}.
\end{equation}$$

Three properties govern all later measurements. First, $\eta_k$ is a *ratio of totals*, not a mean of per-task ratios: rejected runs add zero to $W$ and their full cost to the denominator, so failing cheaply never looks efficient; at $w\equiv 1$, $1/\eta_{\mathrm{tok}}$ is tokens per accepted task (on continuous-score suites without a binary pass threshold, we pair mean quality $Q(s)=\frac{1}{|\mathcal{X}|}\sum_{x\in\mathcal{X}} q(x;s)$ with per-task spend $C_k(s)/|\mathcal{X}|$, matching quality-weighted value $W_Q=|\mathcal{X}|Q$ via $(C_k/|\mathcal{X}|)/Q=C_k/W_Q$). Second, the token and attention layers share the numerator $W(s)$, while the leverage layer prices reusable capabilities by dimensionless return $\Lambda_c$ in saved tokens or minutes per unit of capability cost, allowing gains across all three layers to compose over a task stream (Section 2.3). Third, holding $m$ fixed across harnesses $h_1$ and $h_0$ defines the harness gain ratio and cross-model interaction: $$\begin{equation}
  G_k(h_1\,|\,h_0;\,m)\;=\;\frac{\eta_k(m,h_1)}{\eta_k(m,h_0)} ,
  \qquad
  I_k\;=\;\frac{G_k(h_1\,|\,h_0;\,m_{\text{new}})}{G_k(h_1\,|\,h_0;\,m_{\text{old}})} ,
\end{equation}$$ where $G_k>1$ indicates a transferable harness gain and $I_k$ measures whether that gain grows or shrinks on a stronger or external model (Section 6.4).

## 2.2 Three Layers: Denominators and Metrics

#### Token layer.

Across all $N_{\mathrm{tot}}=\sum_{x\in\mathcal{X}} N_x$ model requests of the suite (including any shared coordinator calls), request $j$ reads $L_j$ input tokens ($\kappa_j$ from prefix cache) and generates $o_j$ output tokens. Single-model weighted token cost normalizes uncached input to $\alpha_{\mathrm{u}}=1$: $$\begin{equation}
  \tau \;=\; \sum_{j=1}^{N_{\mathrm{tot}}}\Big[\,\alpha_{\mathrm{u}}\,(L_j-\kappa_j) \;+\; \alpha_{\mathrm{c}}\,\kappa_j \;+\; \alpha_{\mathrm{o}}\,o_j\,\Big],
  \qquad
  \eta_{\mathrm{tok}} = \frac{W}{\tau},
\end{equation}$$ reported alongside raw components ($\sum L_j$, $\sum\kappa_j$, $\sum o_j$, and per-run request count $N$) so readers can re-weight. When a workflow pairs models of different price and capability—such as an M4 coordinator over M3.1-Flash or DeepSeek-V4.1-Flash-1017 workers (Sections 3.5 and 4.4)—let $m_j$ be the model serving request $j$ with unit prices $(p_m^{\mathrm{u}}, p_m^{\mathrm{c}}, p_m^{\mathrm{o}})$: $$\begin{equation}
  C_{\mathrm{cost}} \;=\; \sum_{j=1}^{N_{\mathrm{tot}}}\Big[\,p_{m_j}^{\mathrm{u}}\,(L_j-\kappa_j) \;+\; p_{m_j}^{\mathrm{c}}\,\kappa_j \;+\; p_{m_j}^{\mathrm{o}}\,o_j\,\Big],
  \qquad
  \eta_{\mathrm{cost}} \;=\; \frac{W}{C_{\mathrm{cost}}},
\end{equation}$$ whose reciprocal $C_{\mathrm{cost}}/W$ is *cost per accepted task*. Cross-model comparisons report dimensionless cost ratios normalized to the all-M4 reference ($1.00\times$, such as M4 High + M4 Medium in Section 4.4) alongside explicit API rate-card schedules and CNY totals.

Within a single run of $N$ requests, decomposing request $j$ into system prompt $S$, tool declarations $D_j$, accumulated history $H_j\approx (j-1)g$, and turn input $u_j$ (Figure 4), $$\begin{equation}
  L_j \;=\; S \;+\; D_j \;+\; H_j \;+\; u_j ,
  \qquad
  \sum_{j=1}^{N} L_j \;\approx\; N\,(S+\bar D+\bar u) \;+\; g\,\frac{N(N-1)}{2}.
\end{equation}$$ Static prefixes are paid $N$ times and history grows quadratically in $N$. Each mechanism in Section 3 targets a distinct term: Tool Search shrinks $D_j$, PTC and action batching cut $N$ and $g$, compaction and compact perception bound $g$, and compaction-window freezing preserves cache hits $\kappa_j$.

Figure 4: Anatomy of the repeated context bill of one run (schematic), Eq. (5). (a) Without bounding, inline declarations <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>D</mi><mi>j</mi></msub><annotation encoding="application/x-tex">D_j</annotation></semantics></math> are re-billed across all <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math> requests and raw history <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>H</mi><mi>j</mi></msub><mo>≈</mo><mo stretchy="false" form="prefix">(</mo><mi>j</mi><mo>−</mo><mn>1</mn><mo stretchy="false" form="postfix">)</mo><mi>g</mi></mrow><annotation encoding="application/x-tex">H_j\approx(j-1)g</annotation></semantics></math> compounds quadratically. (b) Section 3 bounds each term: compaction-window freezing preserves the byte-identical cached prefix <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>κ</mi><mi>j</mi></msub><annotation encoding="application/x-tex">\kappa_j</annotation></semantics></math>, PTC and compact perception bound per-step growth <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>g</mi><annotation encoding="application/x-tex">g</annotation></semantics></math>, Tool Search shrinks <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>D</mi><mi>j</mi></msub><annotation encoding="application/x-tex">D_j</annotation></semantics></math>, and multi-step programs and batches cut request count <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math>.

#### Attention layer.

Human attention $A$ counts active goal minutes across the $|\mathcal{X}|$ tasks—on-task reading $A_{\mathrm{read},i}$, on-task writing $A_{\mathrm{write},i}$, and between-task recap $A_{\mathrm{recap}}$ (re-orienting, polling, switching, cross-task finding)—excluding passive waiting: $$\begin{equation}
  A = \sum_{i=1}^{|\mathcal{X}|}\big(A_{\mathrm{read},i}+A_{\mathrm{write},i}\big) + A_{\mathrm{recap}},\quad
  \gamma = 1-\frac{A_{\mathrm{recap}}}{A},\quad
  Y = \frac{W}{\sum_{i}(A_{\mathrm{read},i}+A_{\mathrm{write},i})},\quad
  E = \eta_{\mathrm{att}} = \frac{W}{A} = \gamma\,Y .
\end{equation}$$ Here $\gamma$ is on-task share, $Y$ is on-task return, and $E$ is accepted work per attention minute (Section 4 also reports hourly throughput $E_{\mathrm{hr}}=60\,E$ in tasks/h). Comparing coordinator harness $h_1$ against single-session baseline $h_0$ at matched worker model $m$ factors into amplification and retention: $$\begin{equation}
  G_{\mathrm{att}}(h_1\,|\,h_0;\,m) \;=\; \frac{E_1}{E_0} \;=\; \underbrace{\frac{\gamma_1}{\gamma_0}}_{\text{amplification}} \times \underbrace{\frac{Y_1}{Y_0}}_{\text{retention}}
  \;\;\le\;\; \frac{1}{\gamma_0}\cdot\frac{Y_1}{Y_0},
\end{equation}$$ bounded at unchanged $Y$ by $1/\gamma_0$ as in Amdahl’s law \[2\]. Because $\gamma$ and $Y$ interact—absorbing switches raises $\gamma$, condensing reports raises $Y$ even if $\gamma$ falls, whereas lossy relay lowers $Y$—$E$ is the headline metric and $(\gamma,Y)$ are read together alongside quality.

#### Leverage layer.

Evaluated within one resource ledger—either weighted tokens or attention minutes, without adding across units—a reusable capability $c$ (skill, plugin, or Mini App) with build cost $B_c$, cumulative upkeep $M_c$, and per-reuse saving $\Delta_{c,i}$ (mean $\bar\Delta_c$) over $n_c$ uses at non-inferior quality has dimensionless leverage, amortized task cost, and break-even reuse count: $$\begin{equation}
  \Lambda_c \;=\; \frac{\sum_{i=1}^{n_c}\Delta_{c,i}}{B_c+M_c},
  \qquad
  \bar c(n) \;=\; c_0-\bar\Delta_c+\frac{B_c+M_c}{n},
  \qquad
  n_c^\ast \;=\; \frac{B_c+M_c}{\bar\Delta_c}.
\end{equation}$$ When $M_c$ consists only of fixed revision upkeep $M_c^{\mathrm{upkeep}}$ (as on the attention ledger, or for zero-footprint capabilities), $\bar c(n)$ approaches $c_0-\bar\Delta_c$ past finite break-even $n_c^\ast$ (Figure 5); when $M_c$ also accrues per-request token holding cost across unrelated turns, that ongoing tax shifts the asymptote and requires a minimum per-request reuse rate to break even (Section 5.3).

Figure 5: Amortized cost per task of a reusable capability under fixed build and revision upkeep <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi><mo>+</mo><mi>M</mi></mrow><annotation encoding="application/x-tex">B+M</annotation></semantics></math>, Eq. (8) (ongoing token holding cost shifts the asymptote as derived in Section 5.3). Past break-even <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi>n</mi><mo>*</mo></msup><annotation encoding="application/x-tex">n^\ast</annotation></semantics></math>, each further reuse yields a net saving approaching <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>c</mi><mn>0</mn></msub><mo>−</mo><mover><mi mathvariant="normal">Δ</mi><mo accent="true">‾</mo></mover></mrow><annotation encoding="application/x-tex">c_0-\bar\Delta</annotation></semantics></math>.

## 2.3 Propagation Across Layers

Because the token and attention layers share $W$, attention efficiency factors through token efficiency (Figure 6): $$\begin{equation}
  E \;=\; \underbrace{\frac{W}{\tau}}_{\eta_{\mathrm{tok}}}\times\underbrace{\frac{\tau}{A}}_{\rho}
    \;=\; \gamma\;\eta_{\mathrm{tok}}\;\rho^{\mathrm{task}},
  \qquad
  G_{\mathrm{att}} \;=\; \frac{\gamma_1}{\gamma_0}\times G_{\mathrm{tok}}\times\frac{\rho^{\mathrm{task}}_1}{\rho^{\mathrm{task}}_0},
\end{equation}$$ where $A^{\mathrm{task}}=\sum_i(A_{\mathrm{read},i}+A_{\mathrm{write},i})$ and $\rho^{\mathrm{task}}=\tau/A^{\mathrm{task}}$ measures weighted agent tokens sustained per on-task human minute. With $n_{\mathrm{int}}$ interventions of mean writing time $\bar w$ and $n_{\mathrm{sw}}$ switches of resumption cost $\bar r$, $$\begin{equation}
  \sum_i A_{\mathrm{write},i} \;\approx\; n_{\mathrm{int}}\,\bar w,
  \qquad
  A_{\mathrm{recap}} \;\approx\; n_{\mathrm{sw}}\,\bar r.
\end{equation}$$ Leaner, cleaner contexts lengthen autonomous spans and reduce lost-in-the-middle constraint drift \[28\], lowering $n_{\mathrm{int}}$, while simply burning more tokens for unchanged $W$ raises $\rho$ and lowers $\eta_{\mathrm{tok}}$ identically without moving $E$. On the attention ledger, freed minutes fund capability creation and revision upkeep ($B_c+M_c$, with attention-layer return $\Lambda_c$), closing the loop over a task stream of value $W_P$ and baseline attention $A_P^{0}$: $$\begin{equation}
  E_P \;=\; \frac{W_P}{A_P^{0} \;-\; \sum_c\,(\Lambda_c-1)\,(B_c+M_c)}.
\end{equation}$$ Capabilities with $\Lambda_c>1$ compound efficiency across future tasks; unused capabilities ($\Lambda_c<1$) lower it.

Figure 6: Serial transmission across the three layers, Eqs. (9)–(11). Every transfer must clear the same quality gate (Section 2.4).

## 2.4 Quality Constraint

Abandoning hard, below-average-efficiency tasks $F$ artificially inflates $W/C$ whenever $$\begin{equation}
  \frac{W-W_F}{C-C_F} \;>\; \frac{W}{C}
  \quad\Longleftrightarrow\quad
  \frac{W_F}{C_F} \;<\; \frac{W}{C}.
\end{equation}$$ Every harness optimization is therefore posed subject to an explicit quality gate: $$\begin{equation}
  \max_{h}\;\; \eta_k(m,h)
  \qquad\text{subject to}\qquad
  Q(m,h)\;\ge\; Q(m,h_0)-\varepsilon ,
\end{equation}$$ with $\varepsilon=0.05$ on the native $0$–$1$ scale—equivalent to $5$ points on $100$-point suites and $5$ percentage points on pass-rate suites—fixed *before* execution and tested via the lower bound $\ell$ of the 95% paired task-bootstrap interval $[\ell,u]$ for $\widehat{\Delta Q}=Q(m,h)-Q(m,h_0)$ \[17\] (one-sided $\alpha=0.025$; Table 2 and Figure 7). Comparisons run without a pre-specified margin report intervals without claiming a formal optimization verdict, reporting resource savings accompanied by a score drop separately as cost–quality trade-offs.

max width=,center

L5.1cm L2.9cm L6.0cm Quality ($\widehat{\Delta Q}$ with 95% CI $[\ell,u]$) & Target resource ($C_k$) & Verdict\
Superior ($\ell>0$) & Not higher & Valid optimization\
Non-inferior ($-\varepsilon<\ell\le 0$) & Lower & Valid optimization\
Superior ($\ell>0$) & Higher & Quality–cost trade-off; reported separately\
Inferior ($u\le-\varepsilon$) & Lower & Cost–quality trade-off (not a valid optimization); reported separately\
Crosses margin ($\ell\le-\varepsilon<u$), or $\ell\le 0$ without fixed $\varepsilon$ & Lower & Inconclusive gate (not claimed as optimization; add runs or report trade-off)\
Not superior ($\ell\le 0$) & Not lower & Not an optimization (equal/higher cost or regression)\

Figure 7: The quality-constrained decision plane (schematic). Savings count as valid optimizations only when the 95% CI stays above <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>Q</mi><mn>0</mn></msub><mo>−</mo><mi>ε</mi></mrow><annotation encoding="application/x-tex">Q_0-\varepsilon</annotation></semantics></math>.

# 3 Token Efficiency

Token efficiency seeks the same accepted work with fewer weighted tokens $\tau$, Eq. (3). Section 3.1 diagnoses the repeated context bill of an agent loop; Sections 3.2–3.6 present the five harness mechanisms that bound each term—Tool Search, programmatic tool calling, prefix-cache-friendly windows, compaction and memory, and compact browser and desktop perception. Following Section 6.1, each mechanism was iterated rapidly via offline request-assembly replays or lightweight terminal builds on small human-reviewed diagnostic traces before locked evaluations—primarily full-suite runs on an M4 checkpoint, complemented by deterministic skill-catalog replay (Section 3.4) and a long-conversation compaction-threshold sweep on M3.1-Flash (Section 3.5).

## 3.1 Problem: The Invisible Context Tax

An agent pays for its context on every request, not once. By Eq. (5), system instructions, tool declarations, and accumulated tool outputs are re-billed across all $N$ requests of a run—at the cached weight $\alpha_{\mathrm{c}}$ while the prefix stays byte-identical, and at the full uncached weight $\alpha_{\mathrm{u}}$ after the first differing byte. Two components grow without doing task work: tool definitions scale with connected servers rather than with the user’s goal (46,168 estimated tokens per request across 162 MCP tools), and verbose intermediate tool outputs remain in $H_j$ to be re-read on every later turn. Short sessions pay primarily for the static prefix; long sessions pay quadratically for accumulated history. Tool Search bounds $D_j$ (Section 3.2), window freezing preserves $\kappa_j$ (Section 3.4), and PTC, compaction, and compact perception jointly cut request count $N$ and per-step history growth $g$ (Sections 3.3, 3.5, and 3.6).

## 3.2 Tool Search

Tool Search targets the declaration term $D_j$ in interleaved reasoning–acting loops \[66, 46\]. While a harness can keep its built-in tools lean, user-connected MCP servers \[32\] and plugins inject full JSON Schemas into every turn. Across the 32 MCP servers (162 tools) of our tool-use suite, inline declarations occupy 46,168 estimated tokens before work starts (Figure 9). Even though prefix caching discounts repeated reads, cached input is not free: with all tools inline in Table 3, tool schemas account for roughly 60% of total input tokens and—at $\alpha_{\mathrm{c}}=0.2$—remain the single largest share of weighted cost $\tau$ (about 40%).

#### What is deferred.

Core file, search, and shell tools used on nearly every turn stay inline. Extension tools from MCP servers and plugins stay inline while their schemas total at most 27.5k estimated tokens and at most 64 tools (respecting provider function-count limits); beyond either cap, all extension tools are *deferred* together (using window-relative caps on smaller contexts and PTC turns; Appendix 9.4.1).

#### Discovery, catalog, and lossless repair.

Two client-side discovery tools replace deferred declarations across any model API (unlike provider-specific server-side search \[3\]): `tool_search` ranks deferred schemas with BM25 \[45\] over names, descriptions, and parameters (contrasting with learned API retrievers \[44\]), returning exact single-tool matches or paged `mcp__<server>` listings; `mcp_invoke` executes a deferred tool under the same validation, hooks, and permission gates as a direct call. Because cross-lingual Chinese queries over English schemas reached only 0.111 Recall@5 offline (versus 24/24 exact-name hits), every request carries a $\le 2{,}000$-token server-grouped *catalog* (listing each server in full or as a one-line tool count so partial listings never imply missing tools). Because deferred arguments travel without an inline JSON Schema, `mcp_invoke` applies lossless round-trip type coercion (such as numeric strings or object-wrapped arrays) before schema validation; on M3.1-Flash repair lowered call errors from 3.15% to 0.46%, whereas M4 already sits near a 0.41%–0.31% floor.

#### Prefix stability within a compaction window.

Re-planning the tool list whenever MCP servers connect or disconnect mid-session would mutate the prefix and incur an extra $(\alpha_{\mathrm{u}}-\alpha_{\mathrm{c}})\,\kappa$ cache miss—roughly $4\times$ the input cost of a cached turn at 150k context and $\alpha_{\mathrm{c}}=0.2$. Tool Search instead freezes inline declarations and the catalog across each compaction window (Figure 8): schemas fetched via `tool_search` stay in conversation tool results rather than mutating the tool list, removed tools return an explicit unavailable notice, and mid-window tool changes arrive as user-message notices appended after the cached prefix.

Figure 8: Request layout within one compaction window. Mid-session tool changes arrive as trailing notices rather than mutating declarations or catalog bytes, preserving the cached prefix.

Figure 9: Tool-definition tokens per request as 32 MCP servers (162 tools) connect one by one (offline count; core tools excluded). Inline declarations grow to 46.2k tokens at 162 tools; under the 27.5k fixed budget (512k/1M windows), the 64-tool cap defers all MCP tools from the 12th server on (66 tools) to roughly 2.0k tokens per request (on a 128k window, the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0.15</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">0.15\times</annotation></semantics></math> cap of 19.2k triggers one server earlier).

#### Evaluation and process trade-offs.

We evaluated Tool Search on an M4 checkpoint (direct tool calls, five epochs, pre-specified margins \[43\]; Appendix 9.2.3) across a 42-task bilingual suite over 32 MCP-Atlas servers \[7\] ($-5$ pt margin) and a 16-task threshold suite across seven 25k–44k pools ($-3$ pt margin), pricing $\tau$ at $\alpha_{\mathrm{c}}=0.2, \alpha_{\mathrm{o}}=4$ (Table 3, Figure 10). With 162 tools, deferral halves input tokens ($1{,}016$k to $545$k) and cuts estimated cost $\tau$ by 44% \[26, 64\] ($-43.8\%$ point estimate) at $+4.5$ pt non-inferior pass rate: the first request carries 43k fewer tool tokens while uncached input barely moves, because the saving comes from cached prefix that every request re-reads. On the threshold suite, the 27.5k budget saves 45% of input and 39.2% of cost across 25k–44k pools (38%–64% at each pool size); the 1.3k-token catalog cuts total input by 11% by moving the first valid tool call 39% earlier (request 6.3 to 3.8); and the window freeze raises post-change byte-identical prefixes from 0% to 100% across 54 paired sessions, cutting uncached input by 95.9% (matching M3.1-Flash’s $-94.7\%$). Deferral’s overhead shows up in process metrics rather than pass rate: searching shifts the first valid tool call about one request later ($2.9\to 3.9$ on the main suite, $2.0\to 2.8$ on the threshold suite), adds 3.5 requests per session ($13.3\to 16.8$, $+26\%$), doubles call errors from 0.13 to 0.26/session, and triggers benign searches on 2 of 30 no-tool sessions—yet total input still falls by half because every request re-reads 43k fewer prefix tokens.

max width=,center

|  | Tool Search, 162 tools | Catalog | Budget, 25k–44k sets |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-5 (lr)6-7 Per session (mean) | All inline | On | Without | With | All inline | 27.5k |
| Pass rate (%) | 88.5 | 93.0 | 92.0 | 93.0 | 84.7 | 87.4 |
| $\Delta$ pass, pt \[95% CI\] | $+4.5$ \[$-0.5$, $+10.5$\] | $+1.0$ \[$-3.5$, $+5.5$\] | $+2.7$ \[$-1.1$, $+7.9$\] |  |  |  |
| Margin, pt | $-5$ | $-5$ | $-3$ |  |  |  |
| Input tokens | 1,016k | 545k | 613k | 545k | 1,165k | 636k |
| Uncached input tokens | 34.9k | 29.0k<sup>†</sup> | 35.5k | 29.0k | 38.2k | 30.3k |
| Requests | 13.3 | 16.8 | 18.0 | 16.8<sup>†</sup> | 16.5 | 15.1<sup>†</sup> |
| Input tokens per pass | 1,148k | 586k | 666k | 586k | 1,376k | 727k |
| Est. cost, relative \[95% CI\] | $-43.8\%$ \[$-64.3$, $-25.8$\] | $-11.6\%$ \[$-21.3$, $-2.5$\] | $-39.2\%$ \[$-57.7$, $-23.0$\] |  |  |  |
| $G_{\mathrm{tok}}$, Eq. (2) | 1.87 | 1.14 | 1.70 |  |  |  |

Table 3: Tool Search on an M4 checkpoint, direct tool calls, mean per session (200 main-suite pairs across 40 gradable tasks; 555 threshold-suite pairs; Appendix 9.2.3). All three comparisons clear their pre-specified non-inferiority margins; paired resource differences are significant (95% CI excludes zero) except †.

![](images/e8d2be6ab196e1e350b1bff8d27e04bb200accc7cc60bedeff9254003d775a50.webp)

Figure 10: Controlled Tool Search evaluations on M4. (a) Pass-rate change with 95% CI and pre-specified margin. (b) Variant-to-baseline resource or error ratios (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">1\times</annotation></semantics></math> = no change). Four of five components pass; argument repair is absorbed by M4’s low baseline error rate.

## 3.3 PTC

While Tool Search shrinks $D_j$, programmatic tool calling (PTC) targets request count $N$ and history growth $H_j$ in Eq. (5), building on executable code actions \[56\] and typed code APIs over tools \[53, 4, 3\].

#### Programs over tools and cache interaction.

With PTC active, the model writes an async JavaScript body for `run_code` that invokes `tools.*` inside a sandboxed worker with no ambient filesystem, network, or process globals. Every `tools.*` call traverses the host’s standard schema validation, hooks, and permission approvals, returning structured error values instead of throwing so one failed call does not discard sibling results. User-interaction, session-control, skill-loading, `tool_search`, and subagent-dispatch tools remain top-level so the model loads deferred schemas before generating a program. Inside `run_code`, tools appear as compact TypeScript signatures (13k–17k tokens for 25k–44k JSON Schemas, setting the deferral threshold to $0.15\times\text{window}$); toggling PTC mode starts a fresh compaction window (one cache miss), after which batching parallel reads and filtering outputs inside JS avoids dozens of cached-context re-reads—for example, collecting 25 product records in 3 program requests (14 total) versus 69 single-step collection requests (93 total).

#### Evaluation and the GDPval trade-off.

On an M4 checkpoint at max reasoning effort across our 150-task internal coding benchmark and 63 GDPval tasks \[42\] (three runs per task; Table 4 and Figure 11), PTC cuts tokens per run by 23% and 44% ($0.77\times$ and $0.56\times$) and model requests by 28% and 36% ($0.72\times$ and $0.64\times$), mainly by eliminating repeated reads of cached context. Coding score rises by $+2.0$ pt ($49.1\to 51.1$, 95% CI $[-0.2,+4.7]$, with no pre-registered margin). On GDPval, mean score shifts by $-1.7$ pt ($81.9\to 80.2$, 95% CI $[-4.6,+0.7]$). Timed-out and prematurely terminated zero-score runs (four vs. two) account for most of that difference (excluding affected pairs leaves $-0.7$ pt across 184 matched runs), but post-hoc exclusion violates Section 2.4 and no margin was fixed in advance: under Table 2, PTC on GDPval cannot be claimed as a valid optimization and is reported separately as a cost-saving quality trade-off. An earlier matched-build M3.1-Flash round on the same suites similarly cut tokens by 13% and 35% and requests by 11% and 31% without significant score change (Appendix 9.2.5, Table 18).

max width=,center

| Benchmark | Score (0–100) | Tokens/run (M) | Requests/run |
|:---|:---|:---|:---|
| Internal coding benchmark (150 tasks) | 49.1 $\rightarrow$ 51.1 | 8.08 $\rightarrow$ 6.24 ($-23\%$) | 73.4 $\rightarrow$ 52.8 ($-28\%$) |
| GDPval (63 tasks) | 81.9 $\rightarrow$ 80.2 | 14.92 $\rightarrow$ 8.36 ($-44\%$) | 93.9 $\rightarrow$ 59.7 ($-36\%$) |

Table 4: PTC off $\rightarrow$ on with an M4 checkpoint at max effort (three runs per task; scores over all scheduled runs with failures scored zero; tokens, including cache reads, and requests over completed runs, 450/450 and 189/188; judge excluded; Appendix 9.2.5).

![](images/4a4412dee62c67a1626be12ffbfcd4f75259b997617da2ddb0ae32aab2750ec9.webp)

Figure 11: Illustrative request timelines on the median-request runs of two coding and GDPval tasks on an M4 checkpoint: median requests fell from 134 to 64 on a Zulip Mobile coding task (6/6 passed) and from 96 to 44 on a GDPval procedure task (three-run mean score <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0.875</mn><mo>→</mo><mn>0.845</mn></mrow><annotation encoding="application/x-tex">0.875\to 0.845</annotation></semantics></math>; plotted median-request runs <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0.87</mn><mo>→</mo><mn>0.87</mn></mrow><annotation encoding="application/x-tex">0.87\to 0.87</annotation></semantics></math>).

## 3.4 Prefix-Cache-Friendly Design

Serving prefix caches \[19\] match only up to the first differing byte; every subsequent token pays an extra $(\alpha_{\mathrm{u}}-\alpha_{\mathrm{c}})$ in Eq. (3). MiniMax Code enforces one layout invariant: session-mutable fields never precede immutable prefix blocks, and unavoidable early catalogs—both the MCP tool list (Section 3.2) and the system-prompt `<available_skills>` catalog—are frozen per compaction window, reporting mid-window changes as trailing user-message notices (Appendix 9.4.1).

Replaying request assembly across 61 installed skills (17 built-in, 44 user; 512k window, stub provider; Appendix 9.2.4) shows that mutating skills without freezing alters the 6.8k system prompt starting at token 863–4,531 and invalidates the entire conversation history—adding $\sim 120$k weighted tokens on a 150k history at $\alpha_{\mathrm{c}}=0.2$—whereas freezing keeps the system prompt byte-identical in every scenario for a one-turn 140–296-token notice (Table 5). To bound catalog size when users install hundreds of skills, every enabled skill appears by name while whole descriptions fill a $\min(2\%\text{ of window}, 5{,}000)$-token budget ranked by 30-day-decayed usage: from 25 to 2,000 skills, the catalog grows only from 3.1k to 9.6k tokens on a 128k window (3.3k to 12.6k on 1M), capping marginal skill holding cost to its name (Section 5).

max width=,center

|  | Freeze off | Freeze on |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 2-4 (lr)5-6 Change between two turns | Identical | First differing token | System prompt after it | Identical | Notice |
| Add one skill | no | 1,068 | 5,737 | yes | 142 |
| Remove one skill | no | 4,352 | 2,404 | yes | 140 |
| Edit one description | no | 4,531 | 2,257 | yes | 296 |
| Install a plugin with five skills | no | 863 | 5,934 | yes | 245 |
| No change | yes | — | 0 | yes | 0 |

Table 5: Request-assembly replay after a skill change (61 skills, 512k window, estimated tokens). Freezing keeps the system prompt byte-identical and appends a single notice after the cached prefix.

## 3.5 Compaction and Memory

For long-horizon sessions, MiniMax Code bounds $H_j$ at two levels (building on multi-agent delegation \[60\] and paged context memory \[39\]): splitting execution into isolated task sessions so the persistent coordinator (Bunny, Section 4.1) never ingests raw tool outputs, and compacting the coordinator asynchronously with on-demand transcript retrieval (Figure 12).

#### Coordinator–worker hand-offs and two-model routing.

The coordinator interprets requests, dispatches project-scoped task sessions (runtime-capped at depth one), and reviews structured completion reports (goal, criteria, status, and head/tail excerpts), passing the user’s verbatim words and $\le 500$-token active ledger constraints downward as non-persisted reminders while shared workspace conventions live in `AGENTS.md`. Because coordinator and worker contexts are disjoint, they bind models independently: keeping M4 on coordination ($\sim$10% of tokens) while routing bounded worker execution ($\sim$90% of tokens) to M3.1-Flash or DeepSeek-V4.1-Flash-1017 shifts optimization from single-model $\tau$ to multi-model $C_{\mathrm{cost}}$, Eq. (4) (evaluated in Section 4.4), trading a per-worker static-prefix start cost against bounded coordinator history (Section 8.1).

Figure 12: Coordinator and task sessions in MiniMax Code. Task sessions never inherit coordinator history; the coordinator receives structured reports rather than intermediate tool traces.

#### Asynchronous compaction, retrieval, and long-term memory.

When coordinator input crosses $L_{\mathrm{soft}}=0.6\,L_{\max}$, the runtime summarizes covered turns in the background ($\le\min(0.2\,L_{\mathrm{soft}},25\text{k})$ tokens) and swaps the header before the next turn without rewriting the constraint ledger, while older details remain searchable on demand and cross-session notes are extracted during idle/archive windows. On an audited 8-conversation, 144-question subset of BEAM’s 1M tier \[51\] with M3.1-Flash (Appendix 9.2.4; Table 6 and Figure 13), lowering the compaction trigger from $0.95\,L_{\max}$ to $0.6\,L_{\max}$ with retrieval cuts main-request cost by 28% ($1.03\times\to 0.74\times$, $-26\%$ vs. default compaction) at unchanged score ($+0.033$, 95% CI $[-0.03,+0.09]$), whereas turning retrieval off drops score from $0.65$ back to $0.47$. Main-request cost excludes background compaction calls: although lowering the trigger from $0.95\,L_{\max}$ to $0.6\,L_{\max}$ raises compactions per conversation from $4.25$ (default) to $7.9$, each call summarizes a proportionally shorter segment ($1.55\text{M}$–$1.62\text{M}$ vs. $1.40\text{M}$ cumulative compactor input tokens), keeping uncached upper-bound compactor spend flat across all four thresholds (\$0.23–\$0.27 per conversation, or $11\%$–$12\%$ of main-request cost at $0.6\,L_{\max}$) for a combined replay-plus-compaction cost of $0.77\times$ ($-23\%$ vs. default compaction).

max width=,center

| Configuration | Compaction line | On-demand retrieval | Main-request cost | Per-turn context | Mean score (95% CI) |
|:---|:---|:---|:---|:---|:---|
| Default compaction | $0.95\,L_{\max}$ | None | 1.00$\times$ | 185k | 0.47 (0.41–0.52) |
| Coordinator | $0.95\,L_{\max}$ | On | 1.03$\times$ | 181k | 0.62 (0.53–0.69) |
| Coordinator | $0.8\,L_{\max}$ | On | 0.92$\times$ | 164k | 0.66 (0.59–0.71) |
| Coordinator | $0.7\,L_{\max}$ | On | 0.83$\times$ | 148k | 0.65 (0.58–0.72) |
| Coordinator | $0.6\,L_{\max}$ | On | **0.74$\times$** | 130k | **0.65** (0.59–0.71) |
| Coordinator | $0.6\,L_{\max}$ | Off | 0.74$\times$<sup>†</sup> | 130k<sup>†</sup> | 0.47 (0.43–0.52) |

Table 6: **Not comparable to public BEAM leaderboards.** Compaction-line sweep on adapted BEAM (M3.1-Flash; scores and per-turn context over 8 conversations, shadow-billed main-request costs over 3 excluding background compaction and idle memory extraction; Appendix 9.2.4). <sup>†</sup>Shares the $0.6\,L_{\max}$ replay trajectory with Retrieval On; retrieval is toggled only during post-replay probing.

![](images/172ae3b21457bc73b730ca84e961d7e596c89d20c2defea152e5954db536495a.webp)

Figure 13: Main-request cost versus mean score across compaction thresholds on adapted BEAM (M3.1-Flash; Table 6).

## 3.6 Efficient Perception for Computer and Browser Use

Browser-use and computer-use agents expose the context tax of Section 3.1 at its largest. An agent that inspects a page or window through a DOM, accessibility tree, or screenshot after nearly every click inflates both terms of Eq. (5) at once: request count $N$, because every look and action costs a round trip, and history growth $g$, because raw state dumps stay in $H_j$ to be re-read on every later request. Across MiniMax Code’s three product surfaces—the desktop app’s embedded browser, the TUI’s headless Chrome, and the user’s Chrome extension—all browser tasks share one Browser Core, while computer-use tasks run on our accessibility and screenshot driver.

On both substrates we cut $N$ with multi-step execution and $g$ with decision-scoped observations. Figure 14 illustrates the resulting shift on two representative tasks: long chains of alternating single actions and full-state reads collapse into short sequences of page programs or action batches. The following subsections detail the three mechanisms behind this shift: browser programs and compact page observations for browser use, followed by action batches with semantic change feedback for computer use.

Figure 14: Request traces before and after perception optimizations. (a) Browser use, forking GitLab repositories: single steps vs. browser programs (M3.1-Flash, both passed). (b) Computer use, dashboard selection and Overleaf editing: original vs. optimized computer-use interfaces (M4 checkpoint, both full credit).

#### Browser programs.

Wrapping single-step browser calls inside outer `run_code` programs (Section 3.3) failed to cut $N$: snapshot element references expire whenever a click navigates or re-renders the page, and prose receipts cannot be looped over, so most programs still issued a single browser call. With PTC enabled, the browser tool’s `run_script` instead executes JavaScript in an isolated worker against a Playwright-style API whose role-, label-, and text-based locators resolve against the live page on each step with built-in waiting. Because the model already knows Playwright idioms, it writes one program per sub-goal—look, act, and read back—without inspecting the page first. Intermediate reads remain inside the worker; only the return value or failure point enters $H_j$ (Figure 15).

Figure 15: Abridged M4 browser program for the four-repository fork step of the GitLab task in Figure 14(a), completing all four forks in a single model turn.

#### Compact observations.

When an observation does enter $H_j$, a full browser dump emits every interactive element with attributes, geometry, and children. Our compact format writes one line per actionable element—reference, role, name, only decision-relevant states (disabled, checked, expanded, values), and link targets \[64\]—shrinking per-call `inspect` output to $0.10\times$ on WA60 ($40.5\text{k}\to 4.2\text{k}$ characters; $7{,}035\to 925$ on the row in Figure 16a) and cumulative `inspect` characters to $0.18\times$ ($0.10\times$ with short instructions, as lighter reads are called more often). Keeping link targets (`href`) inline lets the model navigate directly to target URLs in one step rather than falling back to screenshots and coordinate clicks, while truncated pages report remaining element counts and retain complete element records in Browser Core for targeted follow-up queries.

Figure 16: Compact perception payloads entering <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>H</mi><mi>j</mi></msub><annotation encoding="application/x-tex">H_j</annotation></semantics></math>: (a) full vs. compact browser-use row; (b) post-click computer-use semantic diff enabling immediate form entry without an extra window read.

#### Computer use: batches and change feedback.

Computer-use agents operate over an accessibility tree and pixels rather than a DOM. `computer_batch` executes a sequence of GUI actions and waits in one request, stopping at the first failure with progress recorded so far. Instead of returning an unverified receipt that forces a separate window read, any action on a previously read window re-reads the window and returns a semantic diff—added, removed, and changed elements keyed by short references such as `e12` (Figure 16b)—computed across before-and-after accessibility snapshots rather than driver events or pixels \[58\]. To bound $g$ on complex windows with thousands of nodes (such as spreadsheets or IDEs), default window reads cap node count with explicit truncation notices; when controls lack accessibility labels or sit in dense layouts, `computer_zoom` crops and enlarges only the target region with coordinates mapped back to the window, avoiding repeated full-screen screenshots and misclick retries.

|  |  |  | Resources |  |  |
|:---|:---|---:|---:|---:|---:|
| 4-6 Suite | Configuration | Score | Tokens (M) | Requests |  |
| success (M) |  |  |  |  |  |
| WebArena Verified | Programs off | 81.0 | 1.974 | 31.8 | 2.44 |
| hard subset, 210 $\times$ 1 | Programs on | 82.9 | 1.192 | 17.5 | 1.44 |
|  | *Change* | $+1.9$ | $-40\%$ | $-45\%$ | $-41\%$ |
| OSWorld 2.1 | Original interfaces | 62.8 | 64.56 | 299.1 | 201.75 |
| 108 tasks $\times$ 2 | Optimized interfaces | 69.2 | 31.45 | 165.0 | 101.92 |
|  | *Change* | $+6.4$ | $-51\%$ | $-45\%$ | $-49\%$ |

Table 7: End-to-end browser-use and computer-use perception results on an M4 checkpoint. Score covers all scheduled runs ($210$ WebArena tasks, $170\to 174$ passed; $216$ OSWorld 2.1 runs, failed executions scored zero), whereas resource columns cover runs with complete usage in both arms (all $210$ WebArena tasks; $175$ OSWorld 2.1 pairs across $93$ tasks, where strict full-credit runs $z_i=\mathbf{1}[q_i=1]$ in Eq. (18) move $56\to 54$ while partial-credit gains raise overall Score; Appendix 9.2.5).

#### Evaluation.

Table 7 and Figure 17 report end-to-end and frozen-build ablation results on an M4 checkpoint (full ledgers in Appendix 9.5). On the 210-task WebArena Verified hard subset \[71, 18\], browser programs raise pass rate from 81.0% to 82.9% while cutting tokens per run by 40% and requests by 45% ($-41\%$ tokens per pass). On OSWorld 2.1 \[62, 67\] (108 tasks $\times$ 2), optimized computer-use interfaces raise mean score from 62.8 to 69.2 while cutting tokens per run by 51% and requests by 45% ($-49\%$ tokens per full-credit run).

Figure 17: Request-count ratio versus tokens-per-request ratio on M4 across WebArena Verified (210 tasks), WA60 factorial, 24-task computer-use ablation, and OSWorld 2.1 (175 pairs). Dotted curves mark equal total-token ratios.

Pairing these end-to-end runs with two frozen-build ablations on M4—a $2\times 2$ factorial on WA60 ($60\times 2$ runs crossing observation format with instruction length) and a 24-task computer-use ablation ($24\times 2$ runs)—isolates the two orthogonal levers of Eq. (5) (Figure 17): browser programs cut request counts despite a 9.6% rise in tokens per request, computer-use batches cut request counts at nearly unchanged request size (within 3%), and compact observations shrink total tokens to $0.73\times$ at unchanged request count ($1.01\times$, $98/120$ passes in both). Interface changes selected via trajectory inspection \[63\] on WA60 and the 24 diagnostic tasks retain their token savings—and, in computer use, raise score—across full suites and disjoint held-out splits \[25\] (instantiating the two-speed loop of Section 6.1; Appendix 9.3.1).

# 4 Attention Efficiency

Attention efficiency is about the human’s scarce attention, not the model’s attention mechanism. Section 2.2 fixes the denominator: of the $A$ minutes a person spends on a goal, $A_{\mathrm{read},i}$ and $A_{\mathrm{write},i}$ go to reading for and writing to task $i$, while $A_{\mathrm{recap}}$ goes to between-task overhead—re-orienting, polling, scheduling, and relaying—that a better harness can absorb, giving $E=W/A=\gamma\,Y$. Whereas single-session coding agents scale one task at a time and leave multi-task switching on the person, this chapter presents four parts of our response: how Bunny’s coordinator runtime acts on each term of $A$ (Section 4.1), how run transcripts are converted into attention minutes across a parameterized rate grid (Section 4.2), what an eight-group benchmark across $K\in\{3,5\}$ (384 task runs) shows under that protocol (Section 4.3), and how pairing an M4 coordinator with Flash-tier workers eliminates the monetary token premium of multi-session coordination (Section 4.4).

## 4.1 Coordinator Architecture and Attention Mechanisms

Bunny sits between one person and many isolated agent sessions. Rather than manually juggling $K$ separate chat tabs and remembering what each session knows, the person interacts with a single persistent main conversation while Bunny decomposes requests into bounded tasks, dispatches each task to an isolated project session, tracks execution, reviews deliverables, and reports consolidated outcomes. Four runtime mechanisms map directly onto the terms of Eqs. (6) and (10).

#### Chief role, assignment authority, and persistent constraint ledger.

Bunny’s ownership boundary is enforced in tool availability and state routing rather than left to convention. Only Bunny holds the task-lifecycle tools—create, send, cancel, stop, summarize—and only Bunny can conclude a task, sending follow-up instructions exclusively to tasks it dispatched itself. In the main conversation, the person sees only what Bunny emits through `send_to_user`, which validates payloads rather than silently dropping malformed fields; conversely, browser, phone, and computer-use tools are removed from the coordinator’s tool surface so environment interaction always executes inside delegated task sessions under the host permission gate. To carry the working state that a person would otherwise hold in memory, each task space maintains a shared context file (`AGENTS.md`) alongside a compaction-persistent ledger of user corrections, active constraints, and open questions—each recorded with expiry conditions, supersession links, and closing reasons. Active global constraints from the ledger, capped at 500 tokens, are injected automatically into every task Bunny dispatches. In Eq. (6), paying workspace and rule setup once per space shortens $A_{\mathrm{write},i}$ and raises on-task return $Y$, while conversing with one coordinator thread instead of $K$ separate sessions removes cross-session switching $A_{\mathrm{recap}}$ and raises $\gamma$. This indirection has an explicit floor cost: when only a single task is active ($K=1$), the coordinator is pure token and turn overhead (Table 9).

#### Selective interruption and high-stakes escalation.

A coordinator saves attention only if it does not turn every background event into a fresh interruption. Bunny interrupts the person only when progress is blocked on a decision that only the person can make; everything else waits for the next natural reporting point. At the start of each Bunny turn, an ordered state block surfaces tasks waiting for approval or an answer, failed, stopped, or failing review ahead of running tasks, so a child task’s question reaches the person inside Bunny’s next consolidated report rather than as an asynchronous alert of its own. Stalls—repeated identical errors, lack of progress, or hung commands—are flagged on the task record for inspection in the next state block without waking either Bunny or the person; incoming task reports never preempt an in-flight coordinator turn and are rate-limited across rolling 60-second windows; dispatching a child task requires no separate approval click; and turns initiated directly by the user inside a child session are not re-queued for Bunny approval. For delegated browser and computer-use tasks, human escalation is restricted to three high-stakes boundaries: *login* (where the user enters credentials privately and the agent never asks for passwords or verification codes), *payment*, and *submission* (any irreversible or externally visible commit such as publishing, sending, purchasing, or deleting), while navigation, reading, and reversible form filling proceed within granted permissions. Each avoided interruption spares at least one writing interval $\bar w$ in Eq. (10), and folding unavoidable questions into a report the user is already reading spares a context-resumption lag $\bar r$.

#### Non-blocking execution, turn-boundary batching, and crash recovery.

In an ordinary single-session agent, the user either waits on blocking tool loops or mentally tracks when to check back on background work. Non-blocking execution removes both burdens through four runtime guarantees: (1) *admission and automatic queueing* run up to twenty concurrent tasks per user across spaces and dequeue waiting tasks in FIFO order as slots free, while tasks awaiting human input release their concurrency slot so new work never stalls behind a pending question (at the trade-off that human decision backlogs can accumulate); (2) *turn-boundary report merging* holds child completions that arrive mid-turn and merges all reports of the same window into a single delivery once Bunny’s turn finishes; (3) *persisted restart recovery* records delivery watermarks on disk so an unreported completion before a restart is delivered once afterwards, an interrupted round is reported once as failed without silent re-execution, and queued tasks resume cleanly; and (4) *non-overlapping hand-over* stops and closes a superseded task before its replacement starts. In Eq. (10), these mechanisms act directly on $A_{\mathrm{recap}}$ even if reading fraction $\phi$ approaches zero, predicting that Bunny’s converted attention remains nearly flat as concurrency $K$ rises from $3$ to $5$ (tested in Section 4.3).

#### Pre-delivery self-check and closure authority.

Before a deliverable reaches the person, every task completion arrives at Bunny in a fixed schema—task identity, initiator, status, goal, item-by-item completion criteria, final reply, and delivered artifact paths—with replies exceeding 4,000 tokens truncated to their first and last 800 tokens alongside a pointer to the full transcript so Bunny can inspect details on demand without flooding its window. When Bunny dispatches an independent review, the runtime copies the goal, criteria, reply, and artifact references directly from the checked round’s stored state rather than relying on coordinator retyping, ensuring reviewers never evaluate stale or paraphrased outputs; where foreground helper checks are active, closure waits until checking finishes. Closure authority rests exclusively with Bunny: a task closes only when the coordinator turn receiving its report explicitly concludes it. Bounding user-facing delivery text lowers $A_{\mathrm{read},i}$, while catching missing files or unmet criteria before user delivery reduces corrective interventions $n_{\mathrm{int}}$; Table 9 always pairs converted attention with verifier quality so brevity never disguises incomplete work.

## 4.2 Converting Boundary Text into Attention Minutes

Rather than timing human subjects directly, this report converts the text crossing the human–system boundary and simulated-user session returns into minutes at parameterized human-factors rates (Figure 18, Table 8): $$\begin{equation}
  \begin{aligned}
  A_{\mathrm{read},i} &= \phi\,\frac{\lambda\,O^{\mathrm{vis}}_i}{\nu_r},
  \qquad
  A_{\mathrm{write},i} = \frac{\lambda\,\mu_i}{\nu_w},
  \qquad
  A_{\mathrm{recap}} = \phi\,\frac{\lambda\,O^{\mathrm{rec}}}{\nu_r} + n_{\mathrm{sw}}\,\bar r,\\
  a_i &= A_{\mathrm{read},i}+A_{\mathrm{write},i},
  \qquad
  A = \sum_{i} a_i + A_{\mathrm{recap}}.
  \end{aligned}
\end{equation}$$ All text counts are tokenized from run records with `tiktoken 0.12.0` (`o200k_base`).

l L11.2cm Symbol & Meaning\
$a_i$ & On-task attention of task $i$, $A_{\mathrm{read},i}+A_{\mathrm{write},i}$, in minutes, Eq. (14)\
$O^{\mathrm{vis}}_i$ & Tokens of text about task $i$ shown to the person at first exposure (`o200k_base`), including a per-task 4-file inspection quota with cross-submission hash deduplication\
$O^{\mathrm{rec}}$ & Tokens of shown text covering several tasks at once (e.g., status summaries), booked to $A_{\mathrm{recap}}$\
$\mu_i$ & Tokens of follow-up messages the simulated user sends after the shared initial task prompt\
$\lambda,\ \phi$ & Words per token ($\lambda=1$ in Example A token-rate units) and read fraction ($\phi\in[0,1]$; $\phi=1$ in main analysis)\
$\nu_r,\ \nu_w,\ \bar r$ & Reading and composing rates (tok/min) and per-switch resumption time in minutes (Example A: $300$ and $30$ tok/min; $\bar r=5$ s $=1/12$ min)\
$A,\ E_{\mathrm{hr}}$ & Total converted attention (minutes over all 24 tasks) and hourly attention efficiency $E_{\mathrm{hr}}=60\,E=W/(A/60)$ (binary tasks/h; Eq. (6) rescaled by $60$)\
$\tau_{\mathrm{raw}}$ & Raw solver tokens (Eq. (3) with unit weights), summing uncached input, cache writes, cache reads, and output\
$G_{\mathrm{att}}-1$ & Percentage change in $E$ (equivalently $E_{\mathrm{hr}}$) of a candidate arm over its control arm, $(E_{\mathrm{cand}}/E_{\mathrm{ctrl}}-1)\times 100\%$\

#### Counting rules and 45-point sensitivity grid.

First-exposure reading $O^{\mathrm{vis}}_i$ sums public assistant messages displayed in the user-facing conversation (Bunny’s main thread, the shared batch session, or each individual task session) plus inspected deliverable files up to a fixed four-file quota per task, deduplicated by content hash across submissions so unchanged files are never billed twice. Because initial task prompts are identical across all arms, $\mu_i$ counts only follow-up user messages sent after initial dispatch. In Bunny and batch arms, all main-thread messages are booked to $O^{\mathrm{vis}}$ ($O^{\mathrm{rec}}=0$), and remaining inside one user-facing thread yields $n_{\mathrm{sw}}=0$ under session-return counting (even though product UIs allow optional side-panel inspection; Section 8.2). Because GDPval tasks are scored continuously on $[0,1]$ without a binary pass threshold whereas shared coordinator and batch threads span the whole suite, $W$ counts accepted tasks among the 16 binary tasks while $A$ and $\tau_{\mathrm{raw}}$ sum across all 24 tasks (making $E_{\mathrm{hr}}$ a conservative suite-wide binary throughput rather than a 16-task-only rate); pairwise ratios $G_{\mathrm{att}}$ compare arms over the identical 24-task mix and are read alongside GDPval mean score $Q$ in every row. Our primary proxy (*Example A*) sets $\nu_r=300$ tokens/min, $\nu_w=30$ tokens/min, and $\bar r=5$ s ($1/12$ min) per session return ($\lambda=\phi=1$, literature bounds in Appendix 9.6.1). To ensure conclusions do not rest on one rate choice, every pairwise comparison is evaluated across all 45 combinations of $\nu_r\in\{200,300,500\}$ tokens/min $\times\ \nu_w\in\{20,30,60\}$ tokens/min $\times\ \bar r\in\{0,5,15,30,60\}$ s ($0$–$1$ min in Eq. (14); Table 26), and a saving is called directionally robust only if $A_{\mathrm{cand}}/A_{\mathrm{ctrl}}<1$ across all 45 points.

Figure 18: The denominator of Eq. (6). Reading and writing are booked to the task they serve; recap belongs to no single task and is booked once for the run; a cross-task relay splits into recap in the source task and writing in the target task (schematic; box sizes are not durations).

## 4.3 Eight-Group Benchmark Evaluation

#### Design, models, and measurement controls.

We ran an eight-group evaluation across two concurrency caps, $K=3$ and $K=5$ (16 conditions total, reported separately without cross-$K$ pooling), in MiniMax Code `0.8.0` with M4 checkpoints (Medium and High reasoning effort) and fixed M3.1-Flash endpoints (Medium and High effort). Every condition executes the same 24-task suite—16 binary-acceptance tasks (Terminal-Bench 2.1 \[33\], SWE-bench Verified \[12\], LiveSQLBench \[9\], and OfficeQA from OfficeQA Pro \[38\]) plus 8 continuous-score GDPval tasks \[42\]—for 384 native task evaluations (Figure 19). Single-task controls are G1 (Flash Medium), G2 (Flash High), G3 (M4 Medium), and G4 (M4 High); Bunny coordinator arms are G5 (Flash coordinator + Flash workers, paired against G2), G6 (M4 coordinator + M4 workers, paired against G4), and G7 (Flash coordinator + M4 High workers, paired against G4 and G6); G8 batches $K$ tasks into one shared-context M4 session (paired against G3). Four controls hold across all 16 conditions: mount-isolated GDPval artifact resolution from coordinator preview paths back to sandbox files, locked static rubric denominators with deterministic Python grading across all 128 GDPval runs, per-task 4-file observer quotas with hash deduplication, and single-task retry on transient infrastructure faults (zero missing solver-usage calls across all 16 conditions; single run per condition with a fixed simulated user and no pre-registered non-inferiority margin).

Figure 19: Attention routing in <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>K</mi><annotation encoding="application/x-tex">K</annotation></semantics></math> independent task sessions (left) versus Bunny’s single coordinator conversation (right; schematic).

#### Results ($K=3$ and $K=5$ reported separately).

Figure 20 and Table 9 report all 16 conditions (full 45-point grid in Appendix 9.6.1, Table 26). First, *Bunny’s attention reduction holds across all 45 sensitivity settings with zero sign reversals*: under Example A at $K=3$, converted attention drops to $0.352\times$ for G5/G2 ($60.01$ vs. $170.71$ min, $G_{\mathrm{att}}-1=+164.2\%$), $0.803\times$ for G6/G4 ($152.75$ vs. $190.33$ min, $+15.7\%$), and $0.600\times$ for G7/G4 ($114.15$ vs. $190.33$ min, $+66.7\%$); at $K=5$, reductions widen to $0.316\times$ for G5/G2 ($78.04$ vs. $246.68$ min, $+193.5\%$), $0.667\times$ for G6/G4 ($136.34$ vs. $204.43$ min, $+29.9\%$), and $0.509\times$ for G7/G4 ($104.06$ vs. $204.43$ min, $+70.3\%$), with G7 also below full-M4 G6 ($0.747\times$ and $0.763\times$). By contrast, shared-session batching G8 swings with unstructured reply batching—inflating attention to $2.055\times$ G3 at $K=3$ ($78{,}781$ vs. $35{,}927$ first-read tokens) when per-task outputs concatenate verbosely, then dropping to $0.364\times$ at $K=5$ ($33{,}413$ tokens) when five tasks compress into one shared summary.

Figure 20: Planned pairwise attention ratios (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>A</mi><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">d</mi></mrow></msub><mi>/</mi><msub><mi>A</mi><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">l</mi></mrow></msub></mrow><annotation encoding="application/x-tex">A_{\mathrm{cand}}/A_{\mathrm{ctrl}}</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>&lt;</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">&lt;1</annotation></semantics></math> favors candidate) at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><mo>=</mo><mn>3</mn></mrow><annotation encoding="application/x-tex">K=3</annotation></semantics></math> (left) and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><mo>=</mo><mn>5</mn></mrow><annotation encoding="application/x-tex">K=5</annotation></semantics></math> (right) on the 24-task suite (MiniMax Code `0.8.0`, M4 and M3.1-Flash), showing Example A points and 45-setting sensitivity bars.

Second, *cross-$K$ scaling stays flat under Bunny*: raising concurrency from $K=3$ to $K=5$ yields $A_{K=5}/A_{K=3}$ of $1.300\times$ (G5), $0.893\times$ (G6), and $0.912\times$ (G7), whereas single-task controls G2 and G3 climb to $1.445\times$ and $2.392\times$. Third, *quality holds close while raw solver tokens expose role asymmetry*: binary passes total $217/256$ ($84.8\%$) and GDPval averages $0.8136$ across all 128 runs (at $K=3$, G7 matches G4 at $14/16$ binary passes with $0.8380$ vs. $0.8571$ GDPval, while G6’s single-run $8$-task GDPval dip to $0.7804$ reflects small-sample variance without paired intervals and recovers to $0.8124$ at $K=5$, where all Bunny arms score $13/16$ and $0.8028$–$0.8138$ GDPval). However, Flash Bunny G5 spends $2.00\times$–$2.27\times$ G2’s solver tokens, and while G7 (Flash coordinator + M4 High workers) shortens user-facing summaries, leaving $\sim 90\%$ of multi-session tokens on M4 High fails to lower monetary cost $C_{\mathrm{cost}}$ and risks weaker coordinator judgment on subtle constraints—motivating the role-flipped evaluation in Section 4.4.

max width=,center

|  |  |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| $K$ | Group | Binary $W$ | GDPval $Q$ | Example $A$ | Write+sw | $E_{\mathrm{hr}}$ | First-read | Raw $\tau_{\mathrm{raw}}$ | $\tau_{\mathrm{raw}}/W$ |
|  | (Architecture / Model) | (of 16) | (8 tasks) | (min) | (min) | (tasks/h) | (tokens) | (Mtok) | (Mtok) |
| *$K=3$ (up to 3 concurrent tasks, 24 tasks per condition)* |  |  |  |  |  |  |  |  |  |
| 3 | G1 (Single, Flash Med) | 12 | 0.7127 | 206.73 | 12.84 | 3.483 | 58,168 | 42.31 | 3.53 |
| 3 | G2 (Single, Flash High) | 14 | 0.8409 | 170.71 | 15.08 | 4.921 | 46,688 | 46.55 | 3.33 |
| 3 | G3 (Single, M4 Med) | 15 | 0.8200 | 127.79 | 8.03 | 7.043 | 35,927 | 33.61 | 2.24 |
| 3 | G4 (Single, M4 High) | 14 | 0.8571 | 190.33 | 14.50 | 4.413 | 52,748 | 52.55 | 3.75 |
| 3 | G5 (Bunny, Flash) | 13 | 0.8280 | 60.01 | 0.00 | 12.998 | 18,003 | 93.23 | 7.17 |
| 3 | G6 (Bunny, M4) | 13 | 0.7804 | 152.75 | 0.00 | 5.106 | 45,825 | 58.75 | 4.52 |
| 3 | G7 (Bunny, Flash+M4 High) | 14 | 0.8380 | 114.15 | 0.00 | 7.359 | 34,246 | 63.64 | 4.55 |
| 3 | G8 (Batch, M4) | 15 | 0.7886 | 262.60 | 0.00 | 3.427 | 78,781 | 39.49 | 2.63 |
| *$K=5$ (up to 5 concurrent tasks, 24 tasks per condition)* |  |  |  |  |  |  |  |  |  |
| 5 | G1 (Single, Flash Med) | 11 | 0.8195 | 176.12 | 13.37 | 3.747 | 48,825 | 52.32 | 4.76 |
| 5 | G2 (Single, Flash High) | 14 | 0.8408 | 246.68 | 16.83 | 3.405 | 68,954 | 67.58 | 4.83 |
| 5 | G3 (Single, M4 Med) | 15 | 0.8191 | 305.67 | 11.70 | 2.944 | 88,191 | 33.26 | 2.22 |
| 5 | G4 (Single, M4 High) | 15 | 0.8321 | 204.43 | 9.75 | 4.402 | 58,404 | 49.27 | 3.28 |
| 5 | G5 (Bunny, Flash) | 13 | 0.8138 | 78.04 | 3.60 | 9.995 | 22,333 | 153.12 | 11.78 |
| 5 | G6 (Bunny, M4) | 13 | 0.8124 | 136.34 | 0.00 | 5.721 | 40,902 | 70.66 | 5.44 |
| 5 | G7 (Bunny, Flash+M4 High) | 13 | 0.8028 | 104.06 | 0.00 | 7.496 | 31,219 | 53.95 | 4.15 |
| 5 | G8 (Batch, M4) | 13 | 0.8110 | 111.38 | 0.00 | 7.003 | 33,413 | 33.17 | 2.55 |

Table 9: Eight-group benchmark results at $K=3$ and $K=5$ on the 24-task suite (16 binary + 8 GDPval tasks; MiniMax Code `0.8.0`, M4 checkpoints and fixed M3.1-Flash endpoints; 0 missing-usage calls across all 16 conditions). Example $A$ uses 300 tok/min read, 30 tok/min write, and 5 s return; Write+sw is $A-O^{\mathrm{vis}}/300$.

## 4.4 Cost-Efficient Model Pairing and Operating Regimes

Across delegated workflows, workers consume roughly 90% of total tokens on bounded exploration and execution, whereas the coordinator consumes roughly 10% yet governs implicit-constraint recognition, unambiguous task decomposition, deliverable verification against acceptance criteria, and status reporting that separates verified results from open issues. Because those cross-task judgments cannot be delegated further, they depend directly on the coordinator model’s own capability.

#### Coordinator evaluation and choice.

Evaluating coordinator choice on our 59-task product suite and three-dimension behavioral rubric confirms this sensitivity (Figure 21). Holding DeepSeek-V4.1-Flash-1017 High fixed as the worker across 68 matched evaluations under identical runtime, simulated user, and judge settings, M4 Medium leads DeepSeek-V4.1-Flash-1017 High and M3.1-Flash High overall ($73.2$ vs. $69.6$ and $65.1$) and on every behavioral dimension: requirements interpretation ($75.3$ vs. $71.7$ and $67.9$), delegation and verification ($75.6$ vs. $70.8$ and $64.3$), and status reporting ($68.4$ vs. $66.1$ and $62.6$). Replicating the single-factor comparison with first-party M3.1-Flash High fixed as the worker across 69 matched evaluations reproduces the same asymmetry: M4 High ($73.1$) and M4 Medium ($72.9$) outperform M3.1-Flash High ($65.3$) by $+7.6$ to $+7.8$ points overall, led by requirements interpretation ($78.7$ and $76.5$ vs. $68.6$) and delegation and verification ($72.0$ and $74.3$ vs. $61.1$; status reporting $67.8$ and $67.5$ vs. $65.8$), with M4 Medium tracking M4 High within $2.3$ pt on every dimension at lower cost.

Figure 21: Single-factor coordinator rubric comparison (0–100 scale) holding DeepSeek-V4.1-Flash-1017 High fixed as worker across 68 matched evaluations (25 requirements interpretation, 21 delegation and verification, 22 status reporting).

#### Worker evaluation and cost–quality comparison.

Figure 22 and Table 10 compare six Bunny coordinator–worker pairings across 111 engineering and knowledge-work tasks in MiniMax Code `0.8.0` (four scheduled rounds per task; protocol in Appendix 9.6.2). Shifting roughly 90% of delegated tokens onto Flash workers while keeping M4 on coordination cuts price-weighted cost $C_{\mathrm{cost}}$ (Eq. (4)) to $0.23\times$–$0.28\times$ the M4 High + M4 Medium pairing on DeepSeek-V4.1-Flash-1017 and $0.37\times$–$0.45\times$ on M3.1-Flash under API list pricing with DeepSeek peak rates ($55\%$–$77\%$ lower cost), while retaining high coordinator behavioral rubric scores across the 69-evaluation worker cohort ($72.9$–$73.9$ on the four M4 + Flash arms versus $72.6$ on M4 High + M4 Medium). With an M4 High coordinator, benchmark means are $0.688$–$0.689$ ($0.676$–$0.681$ on M4 Medium), compared with $0.700$ for M4 High + M4 Medium; these point estimates do not establish equivalence. The DeepSeek + DeepSeek point retains its original online score of $0.658$, without the BrowseComp delivery-extraction rerun applied to the other pairings (Appendix 9.6.2).

Figure 22: API price-weighted cost versus benchmark mean <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>Q</mi><annotation encoding="application/x-tex">Q</annotation></semantics></math> for six Bunny pairings, normalized to M4 High + M4 Medium <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>=</mo><mn>1.00</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">=1.00\times</annotation></semantics></math>. Labels use coordinator + worker order; `f` abbreviates Flash, DS denotes DeepSeek-V4.1-Flash-1017, and Flash models use High reasoning effort. The line marks the upper convex-hull boundary; M4 High + M3.1-f remains nondominated below it. Segments are visual guides, not measured configurations or statistical dominance claims. DeepSeek + DeepSeek retains original online scores without the BrowseComp delivery-extraction rerun used for the other pairings; its score is not fully harmonized.

| Coordinator | Worker | Rel. $C_{\mathrm{cost}}$ | CNY / task | $Q$ |
|:---|:---|---:|---:|---:|
| DeepSeek-V4.1-Flash-1017 High | DeepSeek-V4.1-Flash-1017 High | $0.18\times$ | 2.28 | 0.658 |
| M4 Medium | DeepSeek-V4.1-Flash-1017 High | $0.23\times$ | 2.97 | 0.681 |
| M4 High | DeepSeek-V4.1-Flash-1017 High | $0.28\times$ | 3.63 | 0.688 |
| M4 Medium | M3.1-Flash High | $0.37\times$ | 4.73 | 0.676 |
| M4 High | M3.1-Flash High | $0.45\times$ | 5.73 | 0.689 |
| M4 High | M4 Medium | $1.00\times$ | 12.87 | 0.700 |

Table 10: Six Bunny pairings under the same API pricing scenario as Figure 22. Costs use ordinary-input/cache-read/output rates per million tokens of CNY $5/0.30/20$ for M4, $1/0.10/4$ for M3.1-Flash, and DeepSeek peak rates $2/0.04/8$. Relative costs use M4 High + M4 Medium as the denominator; no MPlan discount is applied.

Reversing the role assignment—placing DeepSeek-V4.1-Flash-1017 High on the coordinator and M4 High on worker execution, analogous to G7’s direction—leaves over 94% of tokens on M4 High, raising cost above M4 High + M4 Medium ($1.08\times$) while dropping both benchmark quality ($0.654$) and behavioral rubric ($68.0$). In the propagation chain of Section 2.3, keeping M4 on root coordination preserves intent fidelity and deliverable verification ($Y$) while Flash-tier workers eliminate the monetary premium of multi-session token expansion. Together with the single-task coordination floor ($K=1$ in Section 4.1, where a separate coordinator adds pure turn and prefix overhead) and MiniMax Code’s low single-model token footprint (Section 6.5), these results support two complementary operating regimes without a fragile matrix of task-specific models: within multi-task or delegable workflows, *M4 + Flash pairing* handles routine codebase exploration and bounded subtask execution at $55\%$–$77\%$ lower API cost than all-M4 delegation (Table 10), whereas on tightly coupled, ambiguous, or single-thread long-horizon work that does not benefit from multi-session fan-out, *M4 solo* avoids coordination indirection and retains the full frontier ceiling.

# 5 Leverage Efficiency

The machine tokens and human minutes saved by the first two layers are spent once, on the current task. A packaged capability—a skill, a plugin, or a Mini App that encodes an effective workflow—is paid for once ($B_c+M_c$) and yields savings $\Delta_{c,i}$ across every subsequent task it serves, Eq. (8). Two structural forces work against this compounding in practice: a capability that users or agents cannot discover is never reused ($n_c\approx 0$), and an installed capability that injects verbose schemas or instructions into every request taxes the many turns it never serves. This chapter examines the packaging vehicles in MiniMax Code (Sections 5.1–5.2), derives how bounding context holding cost lowers the break-even reuse threshold 23-fold while stating why counterfactual $\Lambda_c$ ratios remain open (Section 5.3), and traces two shipped team and product workflows against Eq. (8) (Section 5.4).

## 5.1 Mini Apps: Dual-Surface Packaging for Humans and Agents

A Mini App packages a working domain solution into an installable application inside MiniMax Code. Each Mini App is a versioned plugin whose manifest declares an interactive web view rendered by the host alongside a Node backend managed in a separate process, and can bundle skills, subagent definitions, and MCP server tools within the same unit. Users can author a Mini App conversationally via `/miniapp-creator` from a task description or concrete workflow: local publishing installs the package and starts its runtime immediately, while sharing through the public community repository and official marketplaces separates local prototyping from team-wide or public distribution.

Once installed, the host registers the Mini App’s skills in `<available_skills>` and its MCP tools in the agent’s tool list, while gating calls from the app backend into host or agent capabilities behind user-revocable permissions. Consequently, the reusable artifact is no longer a one-off chat transcript or static export, but an installed dual-surface package that humans operate visually and agents invoke programmatically across later sessions. In Eq. (8), authoring, runtime maintenance, and marketplace review contribute to $B_c+M_c^{\mathrm{upkeep}}$, whereas the prompt footprint of registered skills and MCP tools enters per-request holding cost $h_c$ below (distinct from OS process memory). Installation and tool-call logs capture distribution reach and invocation frequency, not counterfactual per-task savings $\Delta_{c,i}$, so we evaluate Mini App leverage structurally rather than claiming unmeasured $\Lambda_c$ ratios.

## 5.2 Plugins, Marketplaces, and Context Holding Cost

A plugin is MiniMax Code’s atomic distribution unit: a single versioned package can bundle skills, MCP servers, hosted-application connectors, lifecycle hooks, subagents, and a Mini App, published from official China and overseas catalog repositories without waiting for a client binary release. Each term of Eq. (8) maps to concrete harness machinery.

#### Lowering build cost $B_c$ and sharing upkeep $M_c^{\mathrm{upkeep}}$.

Authors write against one declarative package contract checked by a deterministic validator before review; merging into the catalog branch distributes the package to every client at its next sync. External contributions traverse the same contract through an intake pipeline—deterministic schema and hygiene checks, automated pre-review, and human merge-request review—while built-in creator skills let the agent scaffold plugins and Mini Apps itself, shifting part of $B_c$ from human attention to machine tokens. Similarly, publishing a bug fix or workflow refinement once updates every holder automatically: for example, when internal reviewers found conclusions hard to extract from two product-instrumentation analyses produced with our data-analytics plugin, updating the plugin’s reporting skill once to place headline findings ahead of appendix queries and tables propagated that structure to all subsequent analyses without per-user retraining.

#### Bounding context holding cost and raising discovery.

On the token ledger of Eq. (8)—keeping human authoring and revision minutes in their separate attention-layer ledger so units never mix—every installed capability carries an implicit *context holding cost* alongside any machine tokens spent scaffolding or updating it ($B_c+M_c^{\mathrm{upkeep}}$). If capability $c$ adds $h_c$ tokens to the request prefix across $N_P$ total requests from its holders—including the vast majority of turns that never invoke $c$—cumulative token-layer upkeep becomes $$\begin{equation}
  M_c \;=\; M_c^{\mathrm{upkeep}} \;+\; \alpha_{\mathrm{c}}\, h_c\, N_P ,
\end{equation}$$ billed at the cached-input weight $\alpha_{\mathrm{c}}$ of Eq. (3) while the prefix remains cached. Without harness bounds, a rich ecosystem defeats itself: a capability with large $h_c$ can burn more weighted tokens idling in prefixes than it saves on the occasions it runs. MiniMax Code bounds $h_c$ through the token-layer mechanisms of Section 3: Tool Search shrinks average MCP tool footprint in our 162-tool suite from 285 tokens per request (46,168 inline) to roughly 12 tokens ($\sim 2.0$k total, independent of server count); skill budgeting caps total skill descriptions so additional skills cost only their name; and compaction-window freezing ensures mid-session plugin installation causes zero prefix-cache misses. On the numerator side ($n_c$), capabilities are discovered both in the marketplace UI and inline inside active conversations, where the agent searches the official catalog when a task needs an uninstalled integration and offers a non-blocking setup card.

## 5.3 Break-even Reuse and Measurement Boundaries

Combining Eqs. (8) and (15) on the token ledger (with $B_c$, $M_c^{\mathrm{upkeep}}$, and $\bar\Delta_c$ all in weighted tokens $\tau$), a capability achieves net positive token leverage ($\Lambda_c>1$) when $$\begin{equation}
  n_c\,\bar\Delta_c \;>\; B_c + M_c^{\mathrm{upkeep}} + \alpha_{\mathrm{c}}\,h_c\,N_P .
\end{equation}$$ At sustained per-request *reuse rate* $r_c=n_c/N_P$ (so $N_P=n_c/r_c$ grows with $n_c$), each reuse absorbs $\alpha_{\mathrm{c}}h_c/r_c$ in background holding tax, shifting the amortized task-cost asymptote of Eq. (8) from $c_0-\bar\Delta_c$ to $c_0-(\bar\Delta_c-\alpha_{\mathrm{c}}h_c/r_c)$ and finite break-even to $n_c^\ast=(B_c+M_c^{\mathrm{upkeep}})/(\bar\Delta_c-\alpha_{\mathrm{c}}h_c/r_c)$. Because $B_c$ is paid once and $M_c^{\mathrm{upkeep}}$ once per revision whereas $\alpha_{\mathrm{c}}h_c N_P$ grows with every request, breaking even at all requires exceeding the asymptotic reuse-rate threshold: $$\begin{equation}
  r_c \;>\; r_c^\ast \;=\; \frac{\alpha_{\mathrm{c}}\,h_c}{\bar\Delta_c} .
\end{equation}$$ Because $r_c^\ast$ scales linearly with $h_c$, shrinking $h_c$ by a factor $k$ (at unchanged $\bar\Delta_c$) lowers the reuse frequency a capability needs to pay for itself $k$-fold. For MCP tools, deferring schemas from $\sim 285$ to $\sim 12$ tokens cuts $r_c^\ast$ roughly **23-fold**: at $\alpha_{\mathrm{c}}=0.2$, a tool saving a hypothetical $1{,}000$ weighted tokens per use must be invoked in roughly $1$ of $18$ requests when declared inline, versus roughly $1$ of $400$ requests when deferred (modulo one search round trip in $\bar\Delta_c$, Section 3.2). Table 11 summarizes what the harness changes on each term and what remains unmeasured.

max width=,center

l L4.6cm L4.8cm L3.4cm Term & What the harness changes & Evidence in this report & Open measurement\
$B_c$ & Declarative contract, validator, client-decoupled catalog publish, intake pipeline, creator skills & Official China and overseas catalogs populated without client releases & Authoring effort per capability\
$M_c^{\mathrm{upkeep}}$ & Single catalog merge updates all holders at next sync & Multi-version plugin updates shared across all installations & Maintenance effort per revision\
$\alpha_{\mathrm{c}}h_cN_P$ & Tool Search deferral; skill description budget; compaction-window freeze & $\sim 285\rightarrow 12$ tok/MCP tool ($23\times$ lower $r_c^\ast$); marginal skill costs its name; zero miss on install & Active request volume $N_P$ per capability\
$n_c$ & Marketplace search and inline conversation setup cards & Installation coverage records & Completed task-level reuse counts\
$\bar\Delta_c$ & — & — & Paired counterfactual token and attention savings\

We refrain from reporting empirical $\Lambda_c$ values for three methodological reasons. First, $\bar\Delta_c$ is counterfactual: naive before-and-after comparisons on users who install a plugin confound capability value with task selection, user expertise, and concurrent model or harness updates, so valid estimates require paired fixed-margin evaluations with and without $c$ (Sections 2.4 and 4.2). Second, telemetry records installations (coverage) and raw tool invocations rather than completed independent task reuses $n_c$. Third, human authoring minutes ($B_c$ on the attention ledger) are not instrumented per package.

## 5.4 Team and Product Case Studies

Two shipped artifacts illustrate how packaging acts on Eq. (8) across engineering habits and multimodal editing without claiming measured $\Lambda_c$.

#### MiniMax Code Stack: turning engineering habits into portable skills.

The MiniMax Code Stack[^1] packages the workflows our team uses to build MiniMax Code—when to delegate to a subagent, how long to wait on background commands, when to compact context, and how to audit agent-authored diffs—into contributor *stacks* containing `SKILL.md` skills, plain-text checklists, and day-to-day `WORKFLOW.md` guides. Four stacks ship in the repository, including a 19-skill daily engineering stack, an evidence-backed merge-request review stack whose pass/fail verdict is enforced by a deterministic script tuned weekly on team MRs (which, in one merge request, caught a batched update path that truncated a tool’s input preview and prompted a regression test), a requirement-management stack, and an architecture-walkthrough slide skill; several skills directly operationalize mechanisms from Section 3 (context-bill audits, prefix-cache inspection, and compaction selection) alongside engineering-notes articles. Templates and CI runs of the official plugin validator bound $B_c$; version-gated marketplace updates share $M_c$ while costing one catalog line per skill until loaded; and strict hygiene checks forbidding internal hostnames, codenames, metrics, or secrets let $n_c$ expand from one author to the team, external developers, and other `SKILL.md`-compatible agents.

Figure 23: Shared work surface in MiniMax Video: the graphical editor and the agent’s tools operate on the same persistent timeline, and both inspect previews before export.

#### MiniMax Video: co-editing a persistent project surface.

MiniMax Video[^2] illustrates how a Mini App changes rework between human and agent by preserving an editable multi-track timeline across turns (Figure 23). Unlike an exported MP4 where lettering is baked into pixels, motion-graphic title cards retain wording, typography, and color as object-level properties that the person can tweak directly during playback (with undo) and the agent can read, batch-update via `edit_item`, and preview frame by frame before the user approves a proposal.

Figure 24: Revising one opening title and propagating its style across five later cards: (a) chat-only export review requires describing the local tweak in prose; (b) shared-project co-editing lets the person adjust the opening card directly during playback and delegate batch style propagation to the agent (schematic; block widths are not measured durations).

Figure 24 contrasts revising a six-title sequence in chat-only export mode versus the shared project surface. In chat-only review, even a minor wording and pacing tweak on the opening card must be translated into natural-language coordinates, executed by the agent on a fresh turn, and re-inspected in a re-exported file before style propagation is verified. With the shared project open, the person adjusts the opening card directly during playback without an agent round trip, then asks the agent to propagate matching typography and color across the remaining five cards in one reviewable draft. In Eq. (8), the packaged Video editor is the capability $c$ and the saved timeline is the task artifact: reopening yesterday’s timeline to finish the same assignment counts as a single task, whereas producing a new cut for a separate assignment increments $n_c$ by one even when starting from an existing template. Packaging and maintaining the editor enter $B_c+M_c$, while quantifying net token and attention savings $\bar\Delta_c$ requires paired multi-task timing at matched output quality.

# 6 Benchmark

This chapter presents whole-system evaluation methods and cross-suite results: our two-speed iteration loop and decision rules (Section 6.1), public benchmarks on an M4 checkpoint (Section 6.2), our 79-task general-work suite and kernel regressions (Section 6.3), cross-generation and cross-family transfer of harness gains (Section 6.4), and an eight-harness comparison across 230 tasks (Section 6.5).

## 6.1 Evaluation Principles

Frontier agent benchmarks consist of high-difficulty, long-horizon tasks whose full execution consumes billions of tokens and multi-hour sandbox runs, making full-suite reruns impractical for multi-round trial and error on an evolving harness. We therefore apply the same efficiency discipline to developing the harness itself through a two-speed loop (Figure 25). Because our terminal (TUI) and desktop clients share one core agent runtime, prompt assembly, and tool layer, day-to-day iteration packages a lightweight TUI build for fast container execution—reserving heavier desktop VM builds for GUI-specific paths—and iterates rapidly on a small, human-reviewed slice of high-value diagnostic cases chosen to expose general prompt, tool-contract, context, or runtime flaws rather than benchmark-specific quirks. Only after a mechanism converges on this diagnostic slice do we promote the build to full benchmarks and disjoint held-out splits against versioned verifiers (Appendix 9.2.1); across browser, desktop, and tool-use suites, general fixes refined on small reviewed slices consistently translate into suite-wide score and token-efficiency gains (Sections 3 and 6.2–6.5). When PTC is active, verifiers inspect executed tool operations inside `run_code` rather than top-level tool names alone; alongside agent evaluations, each release also gates desktop and CLI responsiveness—startup, idle CPU/RSS, long-history scrolling, streaming latency, and multi-hour soak stability—across 50 client scenarios so runtime regressions never ship behind unchanged task scores.

Figure 25: Two-speed harness iteration and full-suite validation. Rapid inner-loop iterations pair a lightweight TUI build (sharing the core runtime) with a small human-reviewed diagnostic slice; converged mechanisms are promoted to full and held-out suites under frozen verifiers (verifier updates replay over archived trajectories without overwriting prior verdicts).

Quality $Q$ averages normalized verifier scores over all scheduled runs (execution failures scored zero), paired with raw tokens, requests, and retries per accepted run (Eq. (18); Appendix 9.2.2). Under Table 2, an optimization must either improve quality without raising resources or cut resources within a pre-specified margin $\varepsilon$; comparisons lacking a pre-registered margin report paired bootstrap intervals without claiming a formal optimization verdict.

## 6.2 Public Benchmarks

Table 12 summarizes end-to-end scores across twelve public suites integrated into MiniMax Code spanning software engineering, web research, professional knowledge work, and GUI use. Software engineering, BrowseComp, DRACO, and GDPval run MiniMax Code `0.8.0` on one M4 checkpoint at max reasoning effort; WebArena Verified reports the programs-on arm of Table 7; and APEX-Agents, AutomationBench, and OSWorld 2.1 use suite-specific configurations. The suite spans established agent benchmarks alongside recent unsaturated CLI and scientific-workflow suites (Terminal-Bench 4.0 CPU and Terminal-Bench-Science 0.1) to anchor frontier capability across difficulty regimes; because task horizons, scoring rules, and suite-specific harnesses differ across rows, cross-row token totals are not pooled here and paired resource ledgers are reported in Sections 3–4 and 6.3–6.5.

| Benchmark | Evaluation scope | Score (0–100) |
|:---|:---|---:|
| *Software engineering and terminal execution* |  |  |
| DeepSWE \[13\] | $\times$ 4 | 68.14 |
| ProgramBench \[65\] | $\times$ 1 | 74.81 |
| Terminal-Bench 2.1 \[33\] | $\times$ 5 | 92.13 |
| Terminal-Bench 4.0 CPU \[31\] | $\times$ 3 | 35.98 |
| Terminal-Bench-Science 0.1 \[52\] | $\times$ 3 | 15.24 |
| *Web research and professional work* |  |  |
| BrowseComp \[59\] | $\times$ 1 | 87.44 |
| DRACO \[70\] | $\times$ 1 | 69.36 |
| GDPval \[42\] | $\times$ 1 | 88.33 |
| APEX-Agents \[54\] | $\times$ 1 | 48.33 |
| AutomationBench \[48\] | $\times$ 1 | 46.17 |
| *Computer and browser use* |  |  |
| OSWorld 2.1 \[62, 67\] | $\times$ 2 | 69.21 |
| WebArena Verified \[71, 18\] | $\times$ 1 (hard subset) | 82.86 |

Table 12: Internal evaluations on public benchmarks integrated into MiniMax Code on an M4 checkpoint (tasks $\times$ repeats; execution failures scored zero; BrowseComp and DRACO use an M4 judge).

## 6.3 Self-Built Efficiency Benchmark

To evaluate end-to-end deliverables alongside mechanism-specific suites, we maintain a 79-task internal general-work regression suite spanning software construction, debugging, data analysis, and business/scientific/legal document production (three capabilities and at least one non-obvious failure mode per task; protocol in Appendix 9.3.1). Each task averages equally weighted binary rubric checks fixed before execution and gates releases at $\varepsilon=5$ pt paired-bootstrap non-inferiority (Section 2.4). Table 13 reports quality and token ledgers by expected artifact type on an M4 checkpoint at max reasoning effort; spreadsheets account for 52 of 79 tasks and 71.6% of total weighted cost $\tau$, with a suite-wide cache-hit rate of 98.1%. Addressing general edit and truncation failure modes identified on small human-reviewed diagnostic traces and then measuring on fixed targeted kernel suites on M4 (Table 19), cumulative improvements to the file-edit kernel raised pass rate from $0.925$ to $0.978$ across 93 tasks, and result-handling with truncation-recovery guidance raised retrieval accuracy from $0.706$ to $0.754$.

|                        |       |             |             |           |              |
|:-----------------------|:------|:------------|:------------|:----------|:-------------|
| Artifact type (tasks)  | Score | Raw tokens  | $\tau$      | Cache-hit | Share of     |
|                        | (%)   | per run (M) | per run (M) | rate      | suite $\tau$ |
| Spreadsheet (52)       |       |             |             | %         | %            |
| Document (20)          |       |             |             | %         | %            |
| Workspace (4)          |       |             |             | %         | %            |
| Web page or slides (3) |       |             |             | %         | %            |
| Whole suite (79)       |       |             |             | %         | %            |

Table 13: 79-task general-work suite by artifact type on an M4 checkpoint at max effort (three runs/task, 237 scheduled runs; five execution failures scored zero; resources over 232 usage-complete runs at $\alpha_{\mathrm{c}}=0.2,\alpha_{\mathrm{o}}=4$; Appendix 9.3.1).

## 6.4 Harness Gains Across Model Generations and Families

A harness mechanism tuned on one model may persist, shrink, or be absorbed on a stronger or third-party model (Eq. (2)). Table 14 compares five token-layer mechanisms across M3.1-Flash, DeepSeek-V4.1-Flash-1017, and an M4 checkpoint (historical M3.1-Flash build notes and `0.8.0` cross-family protocols in Appendices 9.2.3 and 9.5.1).

| Component | Measure | M3.1-Flash | DeepSeek-V4.1-Flash-1017 | M4 | Reading |
|:---|:---|:---|:---|:---|:---|
| Tool Search deferral (§3.2) | $G_{\mathrm{tok}}$, 162-tool main suite |  |  |  | Persists across tiers |
| Argument repair (§3.2) | Call-error rate, without $\to$ with repair | % $\to$ 0.46% | % $\to$ 0.51% (n.s.) | % $\to$ 0.31% (n.s.) | Absorbed by newer models |
| Window freeze (§3.2) | Byte-identical prefix after tool change; $\Delta$ uncached input | % $\to$ 98%; $-94.7\%$ | % $\to$ 100%; $-95.9\%$ | % $\to$ 100%; $-95.9\%$ | Model-independent |
| Compact browser observations (§3.6) | $G_{\mathrm{raw}}$ on WA60 |  |  |  | Persists |
| Compact observations + programs (§3.6) | $G_{\mathrm{raw}}$ on WA60 |  |  |  | Persists across families |

Table 14: Token-layer gains across M3.1-Flash, DeepSeek-V4.1-Flash-1017, and M4 ($G_{\mathrm{tok}}$ uses weighted cost $\tau$, Eq. (3); $G_{\mathrm{raw}}$ uses unit-weight raw tokens $\eta_{\mathrm{raw}}$, Eq. (18); protocols in Appendices 9.2.3 and 9.5.1).

The rows illustrate all three regimes of Eq. (2). *Context-bounding mechanisms persist*: in MiniMax Code `0.8.0`, 162-tool deferral yields $G_{\mathrm{tok}}=2.02$ on M3.1-Flash ($95\%$ CI $[1.58,2.57]$; pass rate $87.8\%\to 94.9\%$, $+7.1$ pt $[+1.0,+14.5]$; input tokens $-36.6\%$, weighted cost $-46.6\%$) and $G_{\mathrm{tok}}=1.85$ on DeepSeek-V4.1-Flash-1017 ($[1.48,2.30]$; pass rate $83.0\%\to 91.0\%$, $+8.0$ pt $[+2.0,+15.0]$; input tokens $-42.9\%$, weighted cost $-40.7\%$), matching $1.87$ on M4. On WA60 in `0.8.0`—where single-step baselines already defer the browser schema via Tool Search—compact observations on DeepSeek-V4.1-Flash-1017 yield $G_{\mathrm{raw}}=1.38$ ($95\%$ CI $[1.17,1.64]$; $96/120$ vs. $100/120$ passes, raw tokens $0.694\times$, requests $0.998\times$; weighted $G_{\mathrm{tok}}=1.38$) and adding browser programs yields $G_{\mathrm{raw}}=2.37$ ($[1.94,2.89]$; $101/120$ passes, raw tokens $0.427\times$, requests $0.622\times$; weighted $G_{\mathrm{tok}}=2.10$), tracking the M4-to-M3.1-Flash $G_{\mathrm{raw}}$ ratios ($0.98$ and $0.92$). *Model-error shims get absorbed*: lossless argument repair cut call errors nearly sevenfold on M3.1-Flash ($3.15\%\to 0.46\%$), whereas both DeepSeek-V4.1-Flash-1017 ($0.45\%\to 0.51\%$, $33/7{,}324$ vs. $40/7{,}858$ calls; pass rate $-0.9$ pt $[-4.7,+2.7]$) and M4 ($0.41\%\to 0.31\%$) already sit near a $0.4\%$–$0.5\%$ floor. *Pure runtime invariants are model-independent*: compaction-window freezing yields $0\%\to 100\%$ byte-identical prefixes across $54$ changed-tool pairs and $-95.9\%$ ($[-96.3,-95.3]$) uncached input at $+0.0$ pt pass-rate change on DeepSeek-V4.1-Flash-1017, identical to M4.

## 6.5 Comparison with Other Harnesses

Because many public benchmarks test standalone model intelligence rather than joint model-and-harness capability, we curate 230 tasks that heavily exercise the harness from public suites across software engineering, terminal and collaborative workflows, computer and artifact use, cybersecurity, deep web search, tool-assisted reasoning, and multimodal understanding (hereafter the *230-task benchmark*). We compare MiniMax Code against seven external harnesses—Claude Code \[5\], oh-my-pi (omp) \[50\], OpenCode \[37\], Codex \[36\], DeepSeek Harness \[14\], standalone pi \[68\], and Hermes Agent \[35\]—on the 230-task benchmark using one M4 checkpoint and frozen verifiers, each under its native default configuration (Appendix 9.4.2; Table 15 and Figure 26).

max width=,center

|  |  |  | Raw candidate tokens | Weighted cost |  |
|:---|:---|---:|---:|---:|---:|
| 4-5 Harness | Version | Score (%) | Total (B) | Per task (M) | $\tau$ per task (M) |
| claude-code | 2.1.280 | 58.18 | 11.092 | 48.23 | 11.16 |
| omp | 18.2.7 | 57.64 | 5.478 | 23.82 | 6.14 |
| minimax-code | 0.8.0 | 57.59 | 4.755 | 20.68 | 5.01 |
| opencode | 1.18.32 | 56.96 | 5.911 | 25.70 | 6.04 |
| codex | 0.153.4 | 56.90 | 4.901 | 21.31 | 5.03 |
| deepseek-harness | 0.2.0-rc.2 | 56.87 | 5.522 | 24.01 | 6.03 |
| pi | 0.80.7 | 54.19 | 3.991 | 17.35 | 4.21 |
| hermes | 0.18.2 | 53.89 | 5.433 | 23.62 | 5.62 |

Table 15: Eight harnesses on the 230-task benchmark with one M4 checkpoint (single snapshot; execution failures scored zero and one trailing in-flight task each in `minimax-code` and `pi` excluded from Score at capture \[$229/230$; Appendix 9.4.2\], while per-task token columns divide total M4 gateway uncached input, cache reads, and output by all $230$ assigned tasks; $\tau$ uses $\alpha_{\mathrm{c}}=0.2,\alpha_{\mathrm{o}}=4$).

![](images/364e762ec891b966854ef7bf9e7ff6f2e8545b54d5fa608988c60406451449a2.webp)

Figure 26: Score versus candidate tokens per assigned task across eight harnesses on one M4 checkpoint (230 tasks, single run). The dashed line connects observed non-dominated points.

Scores among the top six harnesses span just 1.31 points ($58.18\%$ vs. $56.87\%$), whereas candidate tokens vary nearly threefold ($17.35$M to $48.23$M per task). MiniMax Code scores $57.59\%$—with paired task-cluster 95% bootstrap intervals spanning zero against every top-tier peer ($\Delta Q=-0.59$ pt $[-3.65,+2.46]$ vs. Claude Code, $-0.05$ pt $[-3.93,+3.76]$ vs. oh-my-pi, $+0.62$ pt $[-3.27,+4.56]$ vs. OpenCode, $+0.69$ pt $[-3.39,+4.73]$ vs. Codex, and $+0.71$ pt $[-3.26,+4.63]$ vs. DeepSeek Harness; Appendix 9.4.2)—while consuming $57.1\%$ fewer raw candidate tokens than Claude Code, $19.6\%$ fewer than OpenCode, $13.9\%$ fewer than DeepSeek Harness, $13.2\%$ fewer than oh-my-pi, $12.5\%$ fewer than Hermes, and $3.0\%$ fewer than Codex; standalone pi uses $16.1\%$ fewer raw tokens ($16.0\%$ lower $\tau$) but trails by $3.40$ pt ($[-0.45,+7.46]$; $+3.70$ pt $[-0.22,+7.60]$ vs. Hermes), so *no harness scores higher with fewer raw or weighted candidate tokens than MiniMax Code*. Gateway cache reads account for $94.5\%$ (oh-my-pi) to $97.7\%$ (Claude Code) of candidate tokens across all eight harnesses ($96.4\%$ in MiniMax Code: $4.582$B cache reads, $152.73$M uncached input, and $20.75$M output, $\tau\approx 1.15$B or $5.01$M/task), so weighted cost $\tau$ preserves the advantage: even against Claude Code’s $97.7\%$ cache-hit rate, MiniMax Code cuts $\tau$ by $55.1\%$ ($5.01$M vs. $11.16$M/task), and by $18.5\%$ vs. oh-my-pi ($6.14$M), $17.0\%$ vs. OpenCode ($6.04$M), $16.9\%$ vs. DeepSeek Harness ($6.03$M), $10.8\%$ vs. Hermes ($5.62$M), and $0.4\%$ vs. Codex ($5.03$M). Because Claude Code, MiniMax Code, DeepSeek Harness, Hermes, OpenCode, and Codex route subagents to the M4 checkpoint while role-routed harnesses omit non-M4 auxiliary calls from candidate totals, MiniMax Code’s token advantage against role-routed setups is conservative. Combined with Section 4.4, whole-system cost per accepted task ($C_{\mathrm{cost}}/W$) drops through two multiplicative levers: MiniMax Code cuts single-model token volume on M4, and M4 + Flash pairing cuts per-token price across delegated execution.

# 7 Related Work

#### Cost-aware evaluation of agents.

\[47\] argued for reporting compute cost alongside accuracy; in agent evaluation, \[25\] and the Holistic Agent Leaderboard \[26\] expose cost–accuracy trade-offs, FrugalGPT routes queries across model cascades \[11\], and task-horizon and developer-productivity studies measure capability growth and human steering cost \[27, 8\]. We extend this line by evaluating $(\mathbf{m},h)$ jointly across model generations and families (Eq. (2)) under multi-model cost per accepted task (Eq. (4)), accounting for human attention and reusable capability alongside tokens, and gating efficiency claims on pre-specified non-inferiority margins \[43\].

#### Tool and context cost in agent loops.

Interleaved tool loops \[46, 66\] pay repeatedly for growing schemas and histories. Learned tool retrieval \[44, 41\], server-side tool search \[3\], and code-action interfaces \[56, 53, 4\] shrink schemas or round trips; prompt/context compression \[23, 24\], trajectory reduction \[61\], paged memory \[39\], and serving prefix caches \[19, 69\] cut per-request compute; and compact browser- and computer-use action spaces improve GUI agent efficiency \[64, 58, 63\]. We unify these mechanisms as targeted levers on Eq. (5), enforce byte-identical prefixes across compaction windows (Section 3.4), and evaluate every lever on an M4 checkpoint under one quality gate.

#### Human attention and multi-session coordination.

Mixed-initiative design \[21\] and interruption research \[1, 30, 22, 40\] quantify switching and resumption cost, while multi-agent and human-in-the-loop systems \[60, 34\] and subjective workload scales \[20\] study oversight. Concurrently, the DeepSeek Harness team’s Super-agent architecture identifies the same three-to-five-session human attention bottleneck in multi-task engineering and decouples a persistent router session from isolated worker sessions \[15\]. We complement architectural decoupling with a quantitative decomposition of attention into reading, writing, and recap ($E=\gamma\,Y$, Eq. (7)), a 45-point rate-grid conversion protocol, and a 111-task cost–quality study showing that frontier coordination over Flash-tier workers eliminates the multi-session cost premium (Section 4.4).

#### Reusable capability and plugin composition.

Skill-accumulating agents improve benchmark reuse \[55, 57\], while \[49\] formalize spatiotemporal plugin composability via revertible effects and reactive coeffects in Cordis underneath DeepSeek Harness \[14\]. Whereas Cordis guarantees clean runtime mounting and unloading, Section 5 prices what installed capabilities cost in model context across every unrelated turn ($\alpha_{\mathrm{c}}h_c N_P$, Eq. (15)) and shows how Tool Search and skill budgeting lower the break-even reuse rate 23-fold (Eq. (17)).

# 8 Discussion

## 8.1 Trade-offs Between Layers

The model of Section 2 is useful partly because it shows where the three layers pull against one another (Table 16). Spending tokens on pre-delivery verification pays only when the gain in $\rho$ exceeds the cost in $\tau$; skipping verification saves machine tokens only until human rework inflates $A^{\mathrm{task}}$ and lowers $Y$. Delegating work to isolated task sessions bounds the coordinator’s context and human switching $A_{\mathrm{recap}}$, but each worker pays its own static prefix and misses the coordinator’s cache on its first turn unless worker volume is routed onto Flash-tier models (Section 4.4). Suppressing user questions raises $\gamma$ at the risk of intent drift ($Y$ down), so both factors of Eq. (7) must be read together; and because large instruction files and plugins “rot” without upkeep \[29\], any capability with $\Lambda_c<1$ lowers composed efficiency in Eq. (11).

max width=,center

L3.1cm L3.0cm L3.4cm L4.6cm Lever & Helps & Can hurt & What to report\
Less verification & $\tau$ down & Rework: $A^{\mathrm{task}}$ up, $Y$ down & First-pass rate and interventions next to token savings\
Delegation to task sessions & Coordinator context down & Total $\sum L_j$ up (static prefix per session) & Tokens of all sessions, not only the coordinator\
Routing workers to Flash & $C_{\mathrm{cost}}$ down (Eq. (4)) & Quality drop on tightly coupled tasks & Rate-card schedule, $C_{\mathrm{cost}}$ vs. all-M4, and $\Delta Q$\
Fewer questions to the user & $A_{\mathrm{recap}}$ down, $\gamma$ up & Intent drift: $Y$ down & Both factors of Eq. (7), not only $\gamma$\
Building a capability & Later $c_{\mathrm{tok}}$, $c_{\mathrm{att}}$ down & Up-front $B+M$; $\Lambda<1$ if rarely reused & $\Lambda_c$ and $n_c^\ast$ per capability\

## 8.2 Limitations

Six boundaries govern how our model and empirical results should be read:

- **Verifier and value proxies.** $W$ counts verifier-accepted tasks ($w\equiv 1$) rather than economic worth or baseline human completion time ($5$–$18\times$ variance across maintainers and contractors \[27\]), and Eq. (13) inherits any blind spot of the verifier; wall-clock latency enters only indirectly through attention.

- **Converted rather than human-timed attention.** Section 4 converts boundary text and simulated-user returns across a 45-point rate grid rather than timing human participants (self-reports alone are unreliable \[8\]), $W$ in Table 9 counts the 16 binary tasks alongside continuous GDPval $Q$, and M4 + Flash pairing is evaluated on single-turn cost and quality in Section 4.4 rather than jointly timed for multi-turn attention.

- **Observational leverage.** Table 11 bounds context holding cost offline ($285\to 12$ tokens/tool) and tracks catalog coverage, without paired counterfactual estimates of $\bar\Delta_c$ or completed task reuse $n_c$.

- **Pre-specified margins vs. post-hoc intervals.** Only the Tool Search suite (and the 79-task release gate) fixed $\varepsilon$ prior to execution; PTC, perception ablations, BEAM, the single-run attention and eight-harness evaluations, and the 111-task pairing study report point differences or paired intervals without a pre-registered non-inferiority verdict (Table 2).

- **Development overlap and summary aggregates.** Parts of WebArena Verified (92/210 template overlap with WA60) and OSWorld 2.1 (24/108 diagnostic tasks) informed iteration, though held-out subsets preserve token savings (Appendix 9.3.1); Table 18, BEAM, and file-edit/retrieval rows come from evaluation summaries, and the eight-harness snapshot reflects a single run where each harness keeps its native defaults and task-level gateway totals include any automatically retried attempts (Appendix 9.4.2).

- **Price schedules and build evolution.** Multi-model $C_{\mathrm{cost}}$ (Eq. (4)) reflects a point-in-time API list-price scenario (with DeepSeek peak rates and no MPlan subscription discount), so explicit per-million-token rate schedules are stated alongside $C_{\mathrm{cost}}$; historical M3.1-Flash rows in Section 6.4 also span earlier client builds (Appendix 9.2.3).

## 8.3 Next Steps

Closing these gaps requires five concrete extensions under the same quality gate: (1) wiring per-layer efficiency metrics (Table 1) and Table 2 directly into every client release gate; (2) calibrating converted attention against instrumented human dwell times and cross-task focus switches with repeated multi-epoch runs; (3) logging per-capability build cost and running paired counterfactuals to measure $\Lambda_c$ directly; (4) freezing two harness builds across M3.1-Flash, DeepSeek-V4.1-Flash-1017, and M4 on one shared suite to estimate $I_k$ (Eq. (2)) and learned complexity routing between M4 + Flash and M4 solo; and (5) linking multi-session rework in field studies so shorter failed sessions are never miscounted as lower cost per accepted task.

# 9 Conclusion

Capability decides whether an agent can finish a task; efficiency—accepted work per unit of machine tokens, human attention, and reusable capability under a non-inferiority quality gate—decides what each finished task costs. Across our evaluations, three empirical principles govern how whole-system agent efficiency behaves and scales:

1.  **The Harness Cost Gap, and What Persists Across Models.** Once multiple systems can solve the task, the model sets the capability ceiling while the harness governs a $2\times$–$3\times$ spread in cost: on 230 tasks with one M4 checkpoint, the top six harnesses land within $1.31$ pt ($56.87\%$–$58.18\%$) yet spend $20.68$M to $48.23$M candidate tokens per task, with MiniMax Code cutting raw tokens by $57.1\%$ ($55.1\%$ in weighted cost $\tau$) relative to Claude Code and no harness scoring higher on fewer tokens (Section 6.5). Cross-tier and cross-family ablations across M3.1-Flash, DeepSeek-V4.1-Flash-1017, and M4 explain which investments endure: shims that patch local model mistakes (such as lossless argument repair) are absorbed as models improve, whereas mechanisms that bound the quadratic context bill—prefix-window freezing ($100\%$ byte-identical prefixes after tool updates, $-95.9\%$ uncached input), Tool Search ($-46.4\%$ input across 162 MCP tools, $G_{\mathrm{tok}}=1.85$–$2.02$), browser programs and computer-use interfaces ($-40\%$ tokens on WebArena Verified and $-51\%$ on OSWorld 2.1 at higher scores), and PTC—persist across model generations and families (Sections 3 and 6.4).

2.  **The 90/10 Role Asymmetry of Multi-Agent Coordination.** In delegated multi-task execution, workers consume roughly $90\%$ of tokens while the coordinator consumes roughly $10\%$ yet governs constraint preservation, verification, and human interruptions. Routing multi-task supervision through one Bunny coordinator thread lowers converted human attention across all 45 reading, writing, and switch settings at $K\in\{3,5\}$ (Section 4.3), while placing M4 on the $10\%$ coordinator role and M3.1-Flash or DeepSeek-V4.1-Flash-1017 on the $90\%$ worker volume cuts API list-price cost to $0.23\times$–$0.45\times$ M4 High + M4 Medium ($-55\%$ to $-77\%$) across 111 tasks ($Q=0.688$–$0.689$ on M4 High + Flash vs. $0.700$, reported as point estimates without claiming formal equivalence; Section 4.4). Reversing that assignment—Flash coordinator over M4 High workers—leaves over $94\%$ of tokens on M4, raising cost to $1.08\times$ while dropping quality to $0.654$, whereas *M4 solo* remains the complementary regime for tightly coupled single-thread frontier work.

3.  **The Holding-Cost Paradox of Reusable Capabilities.** Skills, plugins, and Mini Apps compound team efficiency ($\Lambda_c>1$) only when cumulative per-reuse savings exceed build cost plus ongoing context holding tax ($\alpha_{\mathrm{c}}h_c N_P$) across the many turns that never invoke them. Declaring 162 MCP tools inline taxes every request by roughly 46k tokens before work begins, pricing rarely used tools out of net positive return; deferring schemas from ${\sim}285$ to ${\sim}12$ tokens per tool alongside skill-description budgets and window freezing lowers the break-even reuse-rate threshold roughly $23$-fold (from ${\sim}1/18$ to ${\sim}1/400$ requests in our reference example; Section 5.3), making a broad long-tail capability ecosystem economical while human-timed attention and paired counterfactual $\Lambda_c$ measurements remain open next steps (Section 8).

Lowering the cost of each accepted task across tokens, human minutes, and reusable know-how is what turns frontier capability into everyday engineering practice. The open-source terminal client, headless CLI, and in-process runtime of MiniMax Code are available at <https://github.com/MiniMax-AI/minimax-code>.

## References

[1] Erik M. Altmann and J. Gregory Trafton. Task interruption: Resumption lag and the role of cues. In *Proceedings of the 26th Annual Conference of the Cognitive Science Society*, 2004.

[2] Gene M. Amdahl. Validity of the single processor approach to achieving large scale computing capabilities. In *Proceedings of the April 18–20, 1967, Spring Joint Computer Conference (AFIPS ’67 Spring)*, pages 483–485, 1967.

[3] Anthropic. Introducing advanced tool use on the Claude developer platform. Anthropic engineering blog, 2025. Published 24 November 2025.

[4] Adam Jones and Conor Kelly. Code execution with MCP: Building more efficient agents. Anthropic Engineering Blog, November 2025.

[5] Anthropic. . Software, version 2.1.280, 2026.

[6] Anthropic. . Software, version 0.0.74, 2026.

[7] Chaithanya Bandi, Razvan-Gabriel Dumitru, Ben Hertzberg, Divyansh Agarwal, Geobio Boo, Tejas Polakam, Sami Hassaan, Jeff Da, HiJae Kim, Vipul Gupta, Manasi Sharma, Andrew Park, Martin Dimakis, Ernesto Gabriel Hernandez Montoya, Dan Rambado, Ivan Salazar, Rafael Cruz, MohammadHossein Rezaei, Chetan Rane, Ben Levin, Daniel Yue Zhang, Brad Kenstler, and Bing Liu. : A large-scale benchmark for tool-use competency with real MCP servers. , 2026.

[8] Joel Becker, Nate Rush, Elizabeth Barnes, and David Rein. Measuring the impact of early-2025 AI on experienced open-source developer productivity. , 2025.

[9] BIRD Team. : A dynamic and contamination-free benchmark for evaluating LLMs on real-world text-to-SQL tasks. Public benchmark repository, 2025.

[10] Marc Brysbaert. How many words do we read per minute? A review and meta-analysis of reading rate. , 109:104047, 2019.

[11] Lingjiao Chen, Matei Zaharia, and James Zou. : How to use large language models while reducing cost and improving performance. , 2023.

[12] Neil Chowdhury, James Aung, Chan Jun Shern, Oliver Jaffe, Dane Sherburn, Giulio Starace, Evan Mays, Rachel Dias, Marwan Aljubeh, Mia Glaese, Carlos E. Jimenez, John Yang, Leyton Ho, Tejal Patwardhan, Kevin Liu, and Aleksander Madry. Introducing SWE-bench Verified, 2024.

[13] Datacurve. . Public benchmark repository, 2026. Accessed 2026-11-23.

[14] DeepSeek-AI. . Software, version 0.2.0-rc.2, 2026.

[15] DeepSeek Harness Team. Exploring super-agent design: Towards a more autonomous agent system. DeepSeek Technical Article and Open-Source Prototype, 2026.

[16] Vivek Dhakal, Anna Maria Feit, Per Ola Kristensson, and Antti Oulasvirta. Observations on typing from 136 million keystrokes. In *Proceedings of the 2018 CHI Conference on Human Factors in Computing Systems*, 2018.

[17] Bradley Efron. Bootstrap methods: Another look at the jackknife. , 7(1):1–26, 1979.

[18] Amine El Hattami, Megh Thakkar, Nicolas Chapados, and Chris Pal. : Reliable evaluation for web agents. NeurIPS 2025 Workshop on Scaling Environments for Agents, 2025.

[19] In Gim, Guojun Chen, Seung-seob Lee, Nikhil Sarda, Anurag Khandelwal, and Lin Zhong. Prompt cache: Modular attention reuse for low-latency inference. In *Proceedings of Machine Learning and Systems*, volume 6, 2024.

[20] Sandra G. Hart. (NASA-TLX); 20 years later. In *Proceedings of the Human Factors and Ergonomics Society Annual Meeting*, volume 50, pages 904–908, 2006.

[21] Eric Horvitz. Principles of mixed-initiative user interfaces. In *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems*, pages 159–166, 1999.

[22] Shamsi T. Iqbal and Eric Horvitz. Disruption and recovery of computing tasks: Field study, analysis, and directions. In *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems*, pages 677–686, 2007.

[23] Huiqiang Jiang, Qianhui Wu, Chin-Yew Lin, Yuqing Yang, and Lili Qiu. : Compressing prompts for accelerated inference of large language models. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, 2023.

[24] Minki Kang, Wei-Ning Chen, Dongge Han, Huseyin A. Inan, Lukas Wutschitz, Yanzhi Chen, Robert Sim, and Saravan Rajmohan. : Optimizing context compression for long-horizon LLM agents. In *Proceedings of the 43rd International Conference on Machine Learning*, volume 306 of *Proceedings of Machine Learning Research*, pages 55321–55375. PMLR, 2026.

[25] Sayash Kapoor, Benedikt Stroebl, Zachary S. Siegel, Nitya Nadgir, and Arvind Narayanan. agents that matter. , 2025.

[26] Sayash Kapoor, Benedikt Stroebl, Peter Kirgis, Nitya Nadgir, Zachary S. Siegel, Boyi Wei, Tianci Xue, Ziru Chen, Felix Chen, Saiteja Utpala, Franck Ndzomga, Dheeraj Oruganty, Sophie Luskin, Kangheng Liu, Botao Yu, Amit Arora, Dongyoon Hahm, Harsh Trivedi, Huan Sun, Juyong Lee, Tengjun Jin, Yifan Mai, Yifei Zhou, Yuxuan Zhu, Rishi Bommasani, Daniel Kang, Dawn Song, Peter Henderson, Yu Su, Percy Liang, and Arvind Narayanan. Holistic agent leaderboard: The missing infrastructure for AI agent evaluation. In *International Conference on Learning Representations*, pages 98778–98849, 2026.

[27] Thomas Kwa, Ben West, Joel Becker, Amy Deng, Katharyn Garcia, Max Hasin, Sami Jawhar, Megan Kinniment, Nate Rush, Sydney Von Arx, Ryan Bloom, Thomas Broadley, Haoxing Du, Brian Goodrich, Nikola Jurkovic, Luke Harold Miles, Seraphina Nix, Tao Lin, Chris Painter, Neev Parikh, David Rein, Lucas Jun Koba Sato, Hjalmar Wijk, Daniel M. Ziegler, Elizabeth Barnes, and Lawrence Chan. Measuring AI ability to complete long tasks. , 2025.

[28] Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, and Percy Liang. Lost in the middle: How language models use long contexts. , 12:157–173, 2024.

[29] Ryan Lopopolo. Harness engineering: Leveraging Codex in an agent-first world. OpenAI blog, 2026. Published 11 February 2026.

[30] Gloria Mark, Victor M. Gonzalez, and Justin Harris. No task left behind? Examining the nature of fragmented work. In *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems*, pages 321–330, 2005.

[31] Ryan Marten. , 2026. Release v4.0.0; the CPU-only subset contains 63 tasks.

[32] Anthropic and Model Context Protocol contributors. (MCP). Specification / documentation, 2024.

[33] Mike A. Merrill, Alexander G. Shaw, Nicholas Carlini, Boxuan Li, Harsh Raj, Ivan Bercovich, Lin Shi, Jeong Yeon Shin, Thomas Walshe, E. Kelly Buchanan, Junhong Shen, Guanghao Ye, Haowei Lin, Jason Poulos, Maoyu Wang, Marianna Nezhurina, Jenia Jitsev, Di Lu, Orfeas Menis Mastromichalakis, Zhiwei Xu, Zizhao Chen, Yue Liu, Robert Zhang, Leon Liangyu Chen, Anurag Kashyap, Jan-Lucas Uslu, Jeffrey Li, Jianbo Wu, Minghao Yan, Song Bian, Vedang Sharma, Ke Sun, Steven Dillmann, Akshay Anand, Andrew Lanpouthakoun, Bardia Koopah, Changran Hu, Etash Guha, Gabriel H. S. Dreiman, Jiacheng Zhu, Karl Krauth, Li Zhong, Niklas Muennighoff, Robert Amanfu, Shangyin Tan, Shreyas Pimpalgaonkar, Tushar Aggarwal, Xiangning Lin, Xin Lan, Xuandong Zhao, Yiqing Liang, Yuanli Wang, Zilong Wang, Changzhi Zhou, David Heineman, Hange Liu, Harsh Trivedi, John Yang, Junhong Lin, Manish Shetty, Michael Yang, Nabil Omi, Negin Raoof, Shanda Li, Terry Yue Zhuo, Wuwei Lin, Yiwei Dai, Yuxin Wang, Wenhao Chai, Shang Zhou, Dariush Wahdany, Ziyu She, Jiaming Hu, Zhikang Dong, Yuxuan Zhu, Sasha Cui, Ahson Saiyed, Arinbjörn Kolbeinsson, Jesse Hu, Christopher Michael Rytting, Ryan Marten, Yixin Wang, Alex Dimakis, Andy Konwinski, and Ludwig Schmidt. : Benchmarking agents on hard, realistic tasks in command line interfaces. In *The Fourteenth International Conference on Learning Representations*, 2026.

[34] Hussein Mozannar, Gagan Bansal, Cheng Tan, Adam Fourney, Victor Dibia, Jingya Chen, Jack Gerrits, Tyler Payne, Matheus Kunzler Maldaner, Madeleine Grunde-McLaughlin, Eric Zhu, Griffin Bassman, Jacob Alber, Peter Chang, Ricky Loynd, Friederike Niedtner, Ece Kamar, Maya Murad, Rafah Hosn, and Saleema Amershi. Magentic-UI: Towards human-in-the-loop agentic systems. , 2025.

[35] Nous Research. . Software, version 0.18.2, 2026.

[36] OpenAI. Codex CLI. Software, version 0.153.4, 2026.

[37] OpenCode contributors. . Software, version 1.18.32, 2026.

[38] Krista Opsahl-Ong, Arnav Singhvi, Jasmine Collins, Ivan Zhou, Cindy Wang, Ashutosh Baheti, Owen Oertell, Jacob Portes, Sam Havens, Erich Elsen, Michael Bendersky, Matei Zaharia, and Xing Chen. : An enterprise benchmark for end-to-end grounded reasoning. , 2026.

[39] Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. : Towards LLMs as operating systems. , 2023.

[40] Chris Parnin and Spencer Rugaber. Resumption strategies for interrupted programming tasks. , 19(1):5–34, 2011.

[41] Shishir G. Patil, Tianjun Zhang, Xin Wang, and Joseph E. Gonzalez. Gorilla: Large language model connected with massive APIs. In *Advances in Neural Information Processing Systems*, 2024.

[42] Tejal Patwardhan, Rachel Dias, Elizabeth Proehl, Grace Kim, Michele Wang, Olivia Watkins, Simón Posada Fishman, Marwan Aljubeh, Phoebe Thacker, Laurance Fauconnet, Natalie S. Kim, Samuel Miserendino, Gildas Chabot, David Li, Patrick Chao, Michael Sharman, Alexandra Barr, Amelia Glaese, and Jerry Tworek. val: Evaluating AI model performance on real-world economically valuable tasks. In *The Fourteenth International Conference on Learning Representations*, 2026.

[43] Gilda Piaggio, Diana R. Elbourne, Stuart J. Pocock, Stephen J. W. Evans, Douglas G. Altman, and CONSORT Group. Reporting of noninferiority and equivalence randomized trials: Extension of the CONSORT 2010 statement. , 308(24):2594–2604, 2012.

[44] Yujia Qin, Shihao Liang, Yining Ye, Kunlun Zhu, Lan Yan, Yaxi Lu, Yankai Lin, Xin Cong, Xiangru Tang, Bill Qian, Sihan Zhao, Lauren Hong, Runchu Tian, Ruobing Xie, Jie Zhou, Mark Gerstein, Dahai Li, Zhiyuan Liu, and Maosong Sun. : Facilitating large language models to master 16000+ real-world APIs. In *International Conference on Learning Representations*, 2024.

[45] Stephen Robertson and Hugo Zaragoza. The probabilistic relevance framework: BM25 and beyond. , 2009.

[46] Timo Schick, Jane Dwivedi-Yu, Roberto Dessí, Roberta Raileanu, Maria Lomeli, Luke Zettlemoyer, Nicola Cancedda, and Thomas Scialom. Toolformer: Language models can teach themselves to use tools. In *Advances in Neural Information Processing Systems*, volume 36, 2023.

[47] Roy Schwartz, Jesse Dodge, Noah A. Smith, and Oren Etzioni. Green AI. , 63(12):54–63, 2020.

[48] Daniel Shepard and Robin Salimans. . , 2026.

[49] Yifan Shi, Wei Zhang, and Tianyi Cui. A programming paradigm for spatiotemporal composability. , 2026.

[50] Stencil Labs. oh-my-pi (omp). Software, version 18.2.7, 2026.

[51] Mohammad Tavakoli, Alireza Salemi, Carrie Ye, Mohamed Abdalla, Hamed Zamani, and J. Ross Mitchell. Beyond a million tokens: Benchmarking and enhancing long-term memory in LLMs. , 2025.

[52] Terminal-Bench-Science Team. : Evaluating AI agents on research workflows across scientific domains, 2026. Version v0.1.0.

[53] Kenton Varda and Sunil Pai. Code mode: the better way to use MCP. Cloudflare Blog, September 2025.

[54] Bertie Vidgen, Austin Mann, Abby Fennelly, John Wright Stanly, Lucas Rothman, Marco Burstein, Julien Benchek, David Ostrofsky, Anirudh Ravichandran, Debnil Sur, Neel Venugopal, Alannah Hsia, Isaac Robinson, Calix Huang, Olivia Varones, Daniyal Khan, Michael Haines, Austin Bridges, Jesse Boyle, Koby Twist, Zach Richards, Chirag Mahapatra, Brendan Foody, and Osvald Nitski. . , 2026.

[55] Guanzhi Wang, Yuqi Xie, Yunfan Jiang, Ajay Mandlekar, Chaowei Xiao, Yuke Zhu, Linxi Fan, and Anima Anandkumar. Voyager: An open-ended embodied agent with large language models. , 2023.

[56] Xingyao Wang, Yangyi Chen, Lifan Yuan, Yizhe Zhang, Yunzhu Li, Hao Peng, and Heng Ji. Executable code actions elicit better LLM agents. In *International Conference on Machine Learning*, 2024.

[57] Zora Zhiruo Wang, Jiayuan Mao, Daniel Fried, and Graham Neubig. Agent workflow memory. In *Proceedings of the 42nd International Conference on Machine Learning*, 2025.

[58] Haoqing Wang, Xiaoyi Zhang, Sicheng Fan, Zhexin Zhang, Xinjie Zhang, Jiahao Li, Bin Li, and Yan Lu. : A unified programmatic, semantic, and visual interface for general agents. , 2026.

[59] Jason Wei, Zhiqing Sun, Spencer Papay, Scott McKinney, Jeffrey Han, Isa Fulford, Hyung Won Chung, Alex Tachard Passos, William Fedus, and Amelia Glaese. : A simple yet challenging benchmark for browsing agents. , 2025.

[60] Qingyun Wu, Gagan Bansal, Jieyu Zhang, Yiran Wu, Beibin Li, Erkang Zhu, Li Jiang, Xiaoyun Zhang, Shaokun Zhang, Jiale Liu, Ahmed Hassan Awadallah, Ryen W White, Doug Burger, and Chi Wang. : Enabling next-gen LLM applications via multi-agent conversation. , 2023.

[61] Yuan-An Xiao, Pengfei Gao, Chao Peng, and Yingfei Xiong. Reducing cost of LLM agents with trajectory reduction. , 3(FSE):1241–1263, 2026.

[62] Tianbao Xie, Danyang Zhang, Jixuan Chen, Xiaochuan Li, Siheng Zhao, Ruisheng Cao, Toh Jing Hua, Zhoujun Cheng, Dongchan Shin, Fangyu Lei, Yitao Liu, Yiheng Xu, Shuyan Zhou, Silvio Savarese, Caiming Xiong, Victor Zhong, and Tao Yu. : Benchmarking multimodal agents for open-ended tasks in real computer environments. In *The Thirty-eighth Conference on Neural Information Processing Systems Datasets and Benchmarks Track*, 2024.

[63] John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir Press. -agent: Agent-computer interfaces enable automated software engineering. In *Advances in Neural Information Processing Systems*, volume 37, pages 50528–50652, 2024.

[64] Ke Yang, Yao Liu, Sapana Chaudhary, Rasool Fakoor, Pratik Chaudhari, George Karypis, and Huzefa Rangwala. : A simple yet strong baseline for LLM-based web agents. In *International Conference on Learning Representations*, pages 97533–97565, 2025.

[65] John Yang, Kilian Lieret, Jeffrey Ma, Parth Thakkar, Dmitrii Pedchenko, Sten Sootla, Emily McMilin, Pengcheng Yin, Rui Hou, Gabriel Synnaeve, Diyi Yang, and Ofir Press. : Can language models rebuild programs from scratch? , 2026.

[66] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. : Synergizing reasoning and acting in language models. In *International Conference on Learning Representations*, 2023.

[67] Mengqi Yuan, Zilong Zhou, Xinzhuang Xiong, Weiming Wu, Jiayang Sun, Jiamin Song, Kaiqian Cui, Bowen Wang, Haoyuan Wu, Yitong Li, Dunjie Lu, Haikong Lu, Qi Zhen, Xinyuan Wang, Jiaqi Deng, Yuhao Yang, Cheng Chen, Boyuan Zheng, Alex Su, Xiao Yu, Hao Zou, Saaket Agashe, Xing Han Lu, Manpreet Kaur, Zhengyang Qi, Vincent Sunn Chen, Frederic Sala, Dayiheng Liu, Junyang Lin, Zhou Yu, Yu Su, Siva Reddy, Xin Eric Wang, Peng Qi, Tianbao Xie, and Tao Yu. 2.0: Benchmarking computer use agents on long-horizon real-world tasks. , 2026.

[68] Mario Zechner. Pi coding agent. Software, version 0.80.7, 2026.

[69] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. : Efficient execution of structured language model programs. In *Advances in Neural Information Processing Systems*, 2024.

[70] Joey Zhong, Hao Zhang, Clare Southern, Jeremy Yang, Thomas Wang, Kate Jung, Shu Zhang, Denis Yarats, Johnny Ho, and Jerry Ma. : A cross-domain benchmark for deep research accuracy, completeness, and objectivity. , 2026.

[71] Shuyan Zhou, Frank F. Xu, Hao Zhu, Xuhui Zhou, Robert Lo, Abishek Sridhar, Xianyi Cheng, Tianyue Ou, Yonatan Bisk, Daniel Fried, Uri Alon, and Graham Neubig. : A realistic web environment for building autonomous agents. In *The Twelfth International Conference on Learning Representations*, 2024.

# Appendix

## 9.1 Contributors

The contributors to the report are listed in alphabetical order as follows:

Bowen Mao, Canyu Cai, Chenhao Zhang, Chunfu Zhou, Dian Li, Dongyang Lian, Fanjing Luo, Guang Zheng, Hanyu Wang, Haotian Long, Hezijian Xiao, Honglin Wang, Hongyan Li, Jiachen Yu, Jiahao Zheng, Jue Dong, Junjie Yan, Kewei Li, Li Xiong, Lirui Wang, Minlong Zhou, Peng Yu, Qihua Han, Qiyue Sun, Shijie Xie, Shuangyuan Wang, Sijie Tong, Tao He, Wenhui Gu, Xiaojie Wu, Xiaoyu Que, Xihao Song, Yan Zhang, Yixuan Diao, Yonghong Duan, Yuan He, Yuan Li, Yuping Guo, Yuting Tao, Zhen Wang, Zhixuan Li, Zijie Han.

## 9.2 Experimental Setup

Table 17 summarizes the notation shared across Sections 2–8.

max width=,center

l L12.6cm Symbol & Meaning\
$s=(m,h),\ (\mathbf{m},h)$ & Single model $m$ or multi-model policy $\mathbf{m}$ inside harness $h$ ($h_0$: reference harness)\
$x\in\mathcal{X},\ q(x;s),\ a(x;s),\ w(x)$ & Task in suite $\mathcal{X}$, normalized score in $[0,1]$, binary acceptance in $\{0,1\}$, and task weight ($w\equiv 1$ here)\
$W(s),\ C_k(s),\ \eta_k(s)$ & Accepted work $\sum_x w(x)a(x;s)$, total resource-$k$ cost (incl. shared $c_k^{\mathrm{sh}}$), and efficiency $W/C_k$\
$N_{\mathrm{tot}},\ N,\ L_j,\ \kappa_j,\ o_j$ & Suite-total and per-run model requests; total input, cached input, and output tokens of request $j$\
$\tau,\ C_{\mathrm{cost}}$ & Suite-total single-model weighted tokens, Eq. (3), and multi-model price-weighted cost, Eq. (4)\
$A_{\mathrm{read},i},\ A_{\mathrm{write},i},\ A_{\mathrm{recap}},\ A$ & On-task reading/writing minutes, between-task recap minutes (with $n_{\mathrm{int}}$ interventions, $n_{\mathrm{sw}}$ switches), and total attention, Eqs. (6), (10)\
$\gamma,\ Y,\ E,\ E_{\mathrm{hr}},\ G_{\mathrm{att}}$ & On-task share $1-A_{\mathrm{recap}}/A$, on-task return, attention efficiency $\gamma Y$ (tasks/min), hourly $60E$ (tasks/h), and gain ratio, Eq. (7)\
$B_c,\ M_c,\ \Delta_{c,i},\ \Lambda_c$ & Same-unit capability build cost, upkeep ($M_c^{\mathrm{upkeep}}+\alpha_{\mathrm{c}}h_c N_P$ on token ledger), per-reuse saving, and dimensionless leverage, Eqs. (8), (15)\
$Q(s),\ \varepsilon$ & Suite quality score and pre-specified non-inferiority margin ($\varepsilon=0.05$ default)\

### 9.2.1 Evaluation system (Section 6.1)

All experiments run on one internal evaluation platform holding versioned task stores, container/VM sandbox images (Linux, Windows, macOS), and frozen verifiers. Over the same versioned task stores, the platform decouples fast inner-loop runs—executing lightweight TUI builds on small curated diagnostic slices in container sandboxes—from full-suite and multi-platform evaluations scheduled across hundreds of concurrent sandboxes on identical task images after environment readiness checks. Revised verifiers never overwrite historical verdicts and are validated by archive replay (one replay across 1,687 trajectories changed two verdicts).

### 9.2.2 Metrics, statistics, and reporting (Section 6.1)

For run $i\in\mathcal{P}$ with normalized score $q_i(h)\in[0,1]$, binary acceptance $z_i(h)\in\{0,1\}$ ($z_i=\mathbf{1}[q_i=1]$ on partial-credit suites), raw tokens $\tau_{\mathrm{raw},i}(h)$, requests $N_i(h)$, and retries $r_i(h)$: $$\begin{equation}
  Q(h) = \frac{1}{|\mathcal{P}|}\sum_{i\in\mathcal{P}} q_i(h),\quad
  \mathrm{TPS}(h)=\frac{\sum_{i}\tau_{\mathrm{raw},i}(h)}{\sum_{i} z_i(h)},\quad
  \mathrm{RPS}(h)=\frac{\sum_{i}N_i(h)}{\sum_{i} z_i(h)},\quad
  \mathrm{RtPS}(h)=\frac{\sum_{i}r_i(h)}{\sum_{i} z_i(h)}.
\end{equation}$$ At $w\equiv 1$, the unit-weight raw-token gain is $G_{\mathrm{raw}}=\eta_{\mathrm{raw}}(h_1)/\eta_{\mathrm{raw}}(h_0)=\mathrm{TPS}(h_0)/\mathrm{TPS}(h_1)$ ($\alpha_{\mathrm{u}}=\alpha_{\mathrm{c}}=\alpha_{\mathrm{o}}=1$), whereas $G_{\mathrm{tok}}$ in Eq. (2) uses weighted cost $\tau$ from Eq. (3). Quality averages all scheduled runs (execution failures scored zero); resource means cover runs with complete usage across compared arms (judge and simulated-user calls excluded). Confidence intervals use 95% task-cluster bootstrap percentiles \[17\]. Pre-specified non-inferiority margins are $\varepsilon=0.05$ ($5$ pt; $-3$ pt on the Tool Search threshold suite) and are never reconstructed post hoc.

### 9.2.3 Tool Search evaluation (Section 3.2)

Main, threshold, and freeze evaluations used an M4 checkpoint (1M window, Anthropic-compatible API, direct tool calls, web search disabled) in MCP-Atlas sandboxes \[7\], with all M4 arms executed concurrently and graded by an M4 rubric judge (claims scored $1/0.5/0$, pass at $\ge 0.5$; exact file match on the freeze suite). Argument repair and window freeze pair the shipped build against builds immediately preceding each feature; other arms toggle configuration only (inline cap $10^9$ vs. deferred cap $1$). Weighted cost uses $\alpha_{\mathrm{u}}=1,\alpha_{\mathrm{c}}=0.2,\alpha_{\mathrm{o}}=4$ over 10,000 task-bootstrap replicates. Excluding two main-suite tasks with unobtainable sandbox Bitcoin prices leaves 40 tasks (200 pairs across five epochs; 36 full 162-tool tasks and 4 medium-pool tasks); all 2,439 M4 sessions finished and all 2,295 judged sessions received valid first-attempt verdicts. For Table 14, eight cross-family arms (2,094 scheduled sessions, 2,089 terminal: 207 and 209 of 210 on M3.1-Flash deferral \[196 pairs\], all 210 in both arms on DeepSeek-V4.1-Flash-1017 deferral \[200 pairs\], 554 and 555 of 555 on DeepSeek-V4.1-Flash-1017 argument repair \[554 pairs\], and all 72 in both arms on DeepSeek-V4.1-Flash-1017 window freeze \[54 changed-tool and 18 unchanged-tool pairs\]; 1,945/1,945 valid M4-judge verdicts) ran in MiniMax Code `0.8.0` at 1M context on M3.1-Flash and DeepSeek-V4.1-Flash-1017 (high effort, 128k output cap); earlier M3.1-Flash threshold/repair/freeze figures come from 512k-window development rounds.

### 9.2.4 Skill-catalog replay and BEAM memory setup (Sections 3.4–3.5)

The skill-catalog replay runs the production local configuration builder and window hooks against a stub provider across 61 real skills (17 built-in, 44 user; 512k window, three turns per mutation) and 25–2,000 synthetic skills (128k and 1M windows), counting four ASCII characters per estimated token. The memory sweep uses M3.1-Flash on 8 conversations (144 questions) from BEAM’s 1M tier \[51\] after auditing $\sim$20% of reference rubrics; scripted assistant replays bound cache-hit rates from above, retrieval tools are toggled during post-replay probing in coordinator arms, and shadow-billed main-request costs cover 3 conversations excluding background compaction and idle memory-extraction calls (Section 3.5).

### 9.2.5 Benchmark cohorts and historical rounds

*Computer-use and browser-use cohorts.* OSWorld 2.1 schedules $108\times 2$ runs on an M4 checkpoint (800-step cap, 16 h timeout): completed/failed runs are 191/25 (original) vs. 204/12 (optimized), yielding 175 usage-complete final-trajectory pairs across 93 tasks ($64.56$M $\to 31.45$M tokens/run, $-51\%$, 95% CI $[-57.9,-43.7]\%$, 20,000 task-bootstrap draws). WebArena Verified schedules all 210 hard-subset tasks with complete final ledgers in both arms, passing 170 vs. 174 tasks ($+1.9$ pp, 95% CI $[-2.4,6.7]$).

*PTC historical M3.1-Flash round and summary aggregates.* Table 18 records the matched-build M3.1-Flash PTC evaluation referenced in Section 3.3 (reported, like BEAM and the kernel suites, from evaluation summaries; Table 4 uses 10,000 paired task-cluster bootstrap resamples over per-run records).

max width=,center

| Benchmark | Score (0–100) | Tokens/run (M) | Requests/run |
|:---|:---|:---|:---|
| Internal coding benchmark (150 tasks $\times$ 3) | 45.1 $\rightarrow$ 46.0 | 10.96 $\rightarrow$ 9.54 ($-13\%$) | 104.3 $\rightarrow$ 92.6 ($-11\%$) |
| GDPval (63 tasks $\times$ 3) | 70.5 $\rightarrow$ 69.2 | 12.55 $\rightarrow$ 8.18 ($-35\%$) | 101.8 $\rightarrow$ 70.1 ($-31\%$) |

Table 18: Historical PTC off $\rightarrow$ on round with M3.1-Flash on a fixed harness build (scores over all 450 and 189 runs; resource means over 448 and 114 matched completed first-attempt runs, verifier excluded).

## 9.3 Evaluation Task Sets

Table 19 indexes the task suites not detailed in Table 12.

max width=,center

@L3.2cm L3.1cm L4.4cm L3.1cm@ Task set & Size & Source & Used in\
Internal coding benchmark & 150 tasks & Internal & §3.3\
GDPval & 63 / 8 / 25 / 220 tasks & Public \[42\] & §3.3, §4.3, §4.4, §6.2\
BEAM (1M-tier subset) & 8 conv., 144 questions & Adapted BEAM \[51\] & §3.5\
WA60 / WebArena Verified & 60 / 210 tasks & Public \[71, 18\] & §3.6, §6.2\
OSWorld 2.1 / diag. subset & 108 / 24 tasks & Public \[62, 67\] & §3.6, §6.2\
Eight-group attention suite & 24 tasks (16 bin. + 8 GDPval) & Public \[33, 12, 9, 38, 42\] & §4.3\
Product coordination suite & 59 tasks & Internal rubric & §4.4\
Coordinator–worker suite & 111 tasks & 9 suites (App. 9.6.2) & §4.4\
File-edit / retrieval suites & 93 / internal tasks & Internal & §6.3\
230-task benchmark & 230 tasks & Curated from public suites & §6.5\

### 9.3.1 Tool Search, perception holdout, and 79-task general-work suites

*Tool Search suites.* The 42-task bilingual main suite spans seven groups over 32 MCP-Atlas servers (162 tools, $\sim$48k tokens incl. core tools); the 16-task threshold suite crosses seven nested pools (25k–44k tokens, $\le 64$ tools, 111 records $\times$ 5 epochs); the 24-record three-turn freeze suite mutates local stub servers between turns 2 and 3; and the 120-query offline retrieval set splits English and Chinese exact/keyword queries equally.

*Perception development vs. held-out splits.* In WebArena Verified (210 tasks), 92 tasks share templates with WA60 and 118 use disjoint held-out templates; in OSWorld 2.1 (108 tasks), 24 diagnostic tasks informed iteration and 84 were held out from selection. Table 20 confirms substantial request and token reductions on both held-out subsets with no statistically significant score drop.

| Set | Tasks | Requests | Tokens | Score (difference) |
|:---|---:|:---|:---|:---|
| *Browser use, 210-task set (M3.1-Flash)* |  |  |  |  |
| All tasks | 210 | 0.54 \[0.51, 0.58\] | 0.38 \[0.34, 0.41\] | 170 $\to$ 166 ($-1.9$ \[$-7.1$, 3.3\]) |
| Shared WA60 templates | 92 | 0.57 \[0.52, 0.62\] | 0.41 \[0.36, 0.47\] | 74 $\to$ 76 ($+2.2$ \[$-6.5$, 10.9\]) |
| Held-out templates | 118 | 0.53 \[0.48, 0.58\] | 0.35 \[0.31, 0.41\] | 96 $\to$ 90 ($-5.1$ \[$-11.0$, 0.8\]) |
| *Computer use, OSWorld 2.1 (M4, tasks / runs)* |  |  |  |  |
| All tasks | 101 (189) | 0.57 \[0.51, 0.64\] | 0.51 \[0.44, 0.58\] | 70.8 $\to$ 73.7 ($+2.9$ \[$-1.1$, 7.3\]) |
| Diagnostic set | 24 (45) | 0.46 \[0.37, 0.56\] | 0.36 \[0.28, 0.47\] | 77.4 $\to$ 81.7 ($+4.2$ \[$-6.4$, 15.8\]) |
| Held-out tasks | 77 (144) | 0.61 \[0.53, 0.69\] | 0.56 \[0.47, 0.65\] | 68.6 $\to$ 71.2 ($+2.5$ \[$-1.5$, 7.0\]) |

Table 20: Optimized-over-reference request and token ratios ($<1$ saves resources) with 95% task-cluster bootstrap intervals on development-overlap versus held-out subsets (202 usage-complete M3.1-Flash browser-use tasks; 189 complete per-request M4 computer-use runs, distinct from the 175 pairs of Appendix 9.2.5).

*79-task general-work protocol.* Tasks span eleven workflow families and nine capability tags, with goals, inputs, deliverable contracts, and executable/rubric binary items ($q_i=\sum_{j=1}^{m_i}b_{ij}/m_i$) locked prior to agent execution; evaluator-script faults are separated from agent execution failures. The baseline snapshot in Table 13 was recorded in MiniMax Code `0.8.0` on the M4 checkpoint (max effort).

## 9.4 Implementation Details

### 9.4.1 Tool Search and Skill Catalog (Sections 3.2 and 3.4)

User, project, and plugin MCP tools are deferred together when count $>64$ or estimated schema tokens exceed $\min(27{,}500,\ 0.15\times\text{window})$ on direct-call turns ($0.15\times\text{window}$ on PTC turns); native tools stay inline and built-in on-demand tools stay deferred. Both the MCP tool list/catalog and `<available_skills>` freeze their bytes from the first answered request of each compaction window until compaction or a model/prefix change rebuilds the window; mid-window tool or skill updates arrive as cumulative user-message notices that supersede earlier notices within the same window. In `<available_skills>`, two core guides keep full descriptions, all enabled skills appear by name, and whole descriptions ($\le 1{,}024$ chars) fill a $\min(2\%\text{ of window},\ 5{,}000)$-token budget prioritized by 30-day half-life usage score.

### 9.4.2 Eight-Harness Configuration (Section 6.5)

All eight harnesses in Table 15 share the same M4 checkpoint, 230-task specification, task timeouts, frozen verifiers, and scheduler concurrency 250. Context windows were 1M tokens (pi declared 1.5M client-side); output caps were 128k (unbounded in Codex). Claude Code binds subagents to M4; DeepSeek Harness, MiniMax Code, Hermes, OpenCode, and Codex inherit the parent M4 model by default; oh-my-pi routes by role; and pi uses extensions. Configured compaction thresholds were 800k (DeepSeek Harness), 850k–872k (oh-my-pi), 828.4k (MiniMax Code, Hermes), 872k (OpenCode, Codex, Claude Code override), and overflow-retry compaction (pi). Candidate tokens sum M4 gateway uncached input, cache reads, and output across all task attempts per harness (excluding judge and non-M4 auxiliary models). Score differences $\Delta Q$ in Section 6.5 report 95% percentile intervals over 10,000 paired task-cluster bootstrap resamples of the 230 tasks; at snapshot capture one trailing task each in MiniMax Code and pi was still running ($229/230$ completed; once both finished, full 230-task scores are $57.75\%$ and $53.99\%$, giving $\Delta Q=-0.43$ pt $[-3.47,+2.61]$ vs. Claude Code).

## 9.5 Perception Experiment Details

### 9.5.1 Frozen-build ablation tables, mechanism indicators, and cross-family rounds

Both ablations run all arms from one frozen build on an M4 checkpoint at max effort with PTC disabled (10,000 task-cluster bootstrap draws, seed 20261112; ratios over all runs including failures). On WA60 ($60\times 2$ runs/arm; Table 21), switching from Full/Long to Compact/Long cuts raw tokens to $0.730\times$ at identical pass count ($98/120$), and Compact/Short reaches $0.597\times$ ($100/120$ passes). On the 24-task computer-use diagnostic set ($24\times 2$ runs/arm; 39 tools in Full and No auto-feedback, 38 without `computer_batch` in No batch; Table 22), removing batching inflates requests by $51.3\%$ and raw tokens by $54.6\%$, while removing post-action semantic diffs inflates requests by $11.6\%$ and tokens by $15.8\%$. Table 23 confirms the underlying mechanism shifts: compact browser observations shrink per-call `inspect` output from $40.5\text{k}$ to $4.2\text{k}$ characters ($0.104\times$) and total `inspect` output characters to $0.179\times$ ($0.104\times$ with short instructions), while removing computer-use batching halves GUI actions per request ($0.527\times$) and triples explicit `app_state` reads per action ($3.154\times$).

| Observation | Instructions | $W$/120 | $\Delta$ pass rate (pp) | Raw-token ratio | $\eta_{\mathrm{raw}}$ gain |
|:---|:---|---:|---:|---:|---:|
| Full | Long | 98 | reference | 1.000 | 1.000 |
| Compact | Long | 98 | $+0.00$ \[$-5.00$, 5.00\] | 0.730 \[0.644, 0.830\] | 1.371 \[1.179, 1.595\] |
| Full | Short | 95 | $-2.50$ \[$-8.33$, 3.33\] | 0.815 \[0.643, 1.020\] | 1.189 \[0.942, 1.495\] |
| Compact | Short | 100 | $+1.67$ \[$-3.33$, 6.67\] | 0.597 \[0.514, 0.674\] | 1.710 \[1.459, 2.046\] |

Table 21: WA60 $2\times 2$ browser perception factorial on an M4 checkpoint (120 runs/arm, 95% task-bootstrap CIs).

| Measure | Full | No batch | No auto-fb | No batch / Full | No auto-fb / Full |
|:---|---:|---:|---:|---:|---:|
| Platform Binary (of 48) / Partial | 27 / 0.789 | 23 / 0.784 | 27 / 0.814 | $-4$ \[$-10$, 2\] | 0 \[$-4$, 4\] |
| Model requests $N$ | 8,204 | 12,410 | 9,155 | 1.513 \[1.320, 1.738\] | 1.116 \[1.018, 1.235\] |
| Raw tokens (M) | 1,455.54 | 2,249.98 | 1,685.43 | 1.546 \[1.298, 1.888\] | 1.158 \[1.018, 1.344\] |
| $\eta_{\mathrm{raw}}$ ($W$ per $10^9$ tok) | 18.55 | 10.22 | 16.02 | 0.551 \[0.403, 0.726\] | 0.864 \[0.674, 1.098\] |

Table 22: 24-task computer-use ablation on an M4 checkpoint (48 runs/arm; binary differences and resource ratios with 95% CIs).

| Browser use, ratio to Full/Long (120 runs/arm) | Compact/Long | Compact/Short |
|:---|---:|---:|
| Model requests $N$ | 1.010 \[0.941, 1.079\] | 0.932 \[0.854, 1.008\] |
| Mean input per request $\bar L$ | 0.722 \[0.671, 0.786\] | 0.640 \[0.592, 0.679\] |
| Total `inspect` output characters | 0.179 \[0.149, 0.215\] | 0.104 \[0.084, 0.126\] |
| Total browser result characters | 0.385 \[0.338, 0.438\] | 0.365 \[0.320, 0.414\] |
| Computer use, ratio to Full (19 trace-complete tasks) | No batch | No auto-feedback |
| GUI actions per model request | 0.527 \[0.460, 0.595\] | 0.998 \[0.846, 1.151\] |
| `app_state` reads per GUI action | 3.154 \[2.519, 4.156\] | 2.004 \[1.459, 2.817\] |
| Explicit images | 0.850 \[0.743, 0.998\] | 1.274 \[1.067, 1.537\] |

Table 23: Mechanism-level indicator ratios with 95% task-cluster bootstrap intervals.

Table 24 records the WA60 development rounds underlying the M3.1-Flash and M4 browser entries of Table 14 (aggregate program-to-full token ratios $0.285$ and $0.302$ in rounds 7 and 8). For the DeepSeek-V4.1-Flash-1017 column of Table 14, matched $60\times 2$ WA60 runs in MiniMax Code `0.8.0` (all 360 runs completed) passed $100/120$ (full single steps), $96/120$ (compact single steps; $-3.3$ pt, 95% CI $[-9.2,1.7]$; raw-token ratio $0.694$ $[0.596,0.805]$, request ratio $0.998$, $G_{\mathrm{raw}}=1.38$ $[1.17,1.64]$), and $101/120$ (compact + programs; $+0.8$ pt $[-5.0,6.7]$; raw-token ratio $0.427$ $[0.362,0.507]$, request ratio $0.622$, $G_{\mathrm{raw}}=2.37$ $[1.94,2.89]$).

| Round | Model      |    Full | Compact | Program | Compact / Full token ratio |
|:------|:-----------|--------:|--------:|--------:|---------------------------:|
| 5 / 6 | M3.1-Flash | 47 / 50 | 51 / 44 | 50 / 51 |              0.650 / 0.841 |
| 7     | M3.1-Flash |      50 |      49 |      51 |                      0.602 |
| 8     | M4         |      49 |      50 |      49 |                      0.641 |

Table 24: WA60 development rounds (passed tasks out of 60; rounds 7–8 supply the M3.1-Flash and M4 browser $G_{\mathrm{raw}}$ cells in Table 14).

### 9.5.2 Exact token ledger

Table 25 reports exact summed request and token components ($U$: uncached input, $R$: cache reads, $O$: output; cache-write counts are zero; evaluator calls $<0.01\%$ excluded) across all scheduled runs of the WA60 M4 factorial, the WA60 DeepSeek-V4.1-Flash-1017 cross-family evaluation, and the 24-task M4 desktop ablation.

| Configuration | $N$ | Uncached $U$ | Cached $R$ | Output $O$ | Raw tokens |
|:---|---:|---:|---:|---:|---:|
| Browser Full/Long | 3,985 | 8,658,012 | 325,216,888 | 1,141,186 | 335,016,086 |
| Browser Compact/Long | 4,023 | 4,732,656 | 238,547,148 | 1,115,568 | 244,395,372 |
| Browser Full/Short | 3,593 | 8,903,804 | 263,106,128 | 1,015,549 | 273,025,481 |
| Browser Compact/Short | 3,713 | 4,404,554 | 194,527,760 | 944,641 | 199,876,955 |
| Browser Full (DeepSeek-V4.1-Flash-1017) | 3,407 | 8,139,754 | 239,883,904 | 981,667 | 249,005,325 |
| Browser Compact (DeepSeek-V4.1-Flash-1017) | 3,401 | 4,599,140 | 167,224,820 | 948,418 | 172,772,378 |
| Browser Program (DeepSeek-V4.1-Flash-1017) | 2,119 | 4,861,382 | 100,472,576 | 984,478 | 106,318,436 |
| Computer use Full | 8,204 | 25,435,356 | 1,425,700,616 | 4,406,713 | 1,455,542,685 |
| Computer use No batch | 12,410 | 22,418,518 | 2,223,464,764 | 4,096,406 | 2,249,979,688 |
| Computer use No auto-feedback | 9,155 | 23,375,114 | 1,657,702,040 | 4,356,282 | 1,685,433,436 |

Table 25: Exact summed token ledger of the perception experiments on M4 and DeepSeek-V4.1-Flash-1017 (including failed/timed-out runs; evaluator calls excluded).

## 9.6 Attention Sensitivity, Reference Rates, and Pairing Protocol

### 9.6.1 Sensitivity grid, reference rates, and record fields (Sections 4.2–4.3)

Table 26 evaluates all 10 planned pairwise comparisons from Table 9 across the 45-combination session-switch sensitivity grid ($\nu_r\in\{200,300,500\}$ tok/min $\times\ \nu_w\in\{20,30,60\}$ tok/min $\times\ \bar r\in\{0,5,15,30,60\}$ s, i.e., $0$–$1$ min in Eq. (14)). Every core Bunny comparison (G5/G2, G6/G4, G7/G4, G7/G6) stays strictly below $1.0$ across all 45 settings at both $K=3$ and $K=5$, with non-reading overhead equal to $0.00$ min in five of six Bunny cells ($3.60$ min on G5 at $K=5$) versus $8.03$–$16.83$ min on single-task controls. Tables 27 and 28 document the human-factors literature rates and exact run-log record fields behind Eq. (14).

max width=,center

|  |  |  |  |  |  |  |  |
|:--:|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| $K$ | Control $\to$ Candidate | Example $A$ | Session-switch | $\Delta W$ | GDPval | $G_{\mathrm{att}}-1$ | Direction |
|  |  | ratio | range (45 pts) | (of 16) | $\Delta Q$ | (%) | stable? |
| 3 | G2 $\to$ G5 (Flash Bunny) | 0.352 | 0.131–0.386 | $-1$ | $-0.0129$ | $+164.2$ | Yes ($<1$) |
| 3 | G4 $\to$ G6 (M4 Bunny) | 0.803 | 0.328–0.869 | $-1$ | $-0.0767$ | $+15.7$ | Yes ($<1$) |
| 3 | G4 $\to$ G7 (Flash+M4 Bunny) | 0.600 | 0.245–0.649 | $0$ | $-0.0191$ | $+66.7$ | Yes ($<1$) |
| 3 | G6 $\to$ G7 (Mixed vs. M4) | 0.747 | 0.747–0.747 | $+1$ | $+0.0576$ | $+44.1$ | Yes ($<1$) |
| 3 | G3 $\to$ G8 (M4 Batch) | 2.055 | 0.958–2.191 | $0$ | $-0.0314$ | $-51.3$ | No (crosses 1) |
| 5 | G2 $\to$ G5 (Flash Bunny) | 0.316 | 0.137–0.363 | $-1$ | $-0.0270$ | $+193.5$ | Yes ($<1$) |
| 5 | G4 $\to$ G6 (M4 Bunny) | 0.667 | 0.350–0.700 | $-2$ | $-0.0197$ | $+29.9$ | Yes ($<1$) |
| 5 | G4 $\to$ G7 (Flash+M4 Bunny) | 0.509 | 0.267–0.535 | $-2$ | $-0.0293$ | $+70.3$ | Yes ($<1$) |
| 5 | G6 $\to$ G7 (Mixed vs. M4) | 0.763 | 0.763–0.763 | $0$ | $-0.0096$ | $+31.0$ | Yes ($<1$) |
| 5 | G3 $\to$ G8 (M4 Batch) | 0.364 | 0.228–0.378 | $-2$ | $-0.0081$ | $+137.8$ | Yes ($<1$) |

Table 26: Pairwise attention ratios ($A_{\mathrm{cand}}/A_{\mathrm{ctrl}}$, $<1$ favors candidate) and 45-combination sensitivity ranges at $K=3$ and $K=5$.

max width=,center

L3.2cm L1.8cm L4.5cm L6.2cm Action & Term & Example A \[grid / lit. range\] & Literature basis\
Read result / artifact & $A_{\mathrm{read},i}$ & 300 tok/min \[200–500; 175–300 wpm\] & Adult non-fiction silent reading meta-analysis (238 wpm) \[10\]\
Compose instruction & $A_{\mathrm{write},i}$ & 30 tok/min \[20–60; 15–35 wpm\] & Copy-typing 52 wpm across 168,960 users \[16\]; composition at half keying rate\
Session-return switch & $A_{\mathrm{recap}}$ & 5 s ($1/12$ min) \[0–60 s; lit. 3.8 s–5 min\] & Lab resumption lag \[1\] to IDE task resumption \[40\]\

max width=,center

L2.0cm L5.4cm L6.4cm Term & What is counted & Source log / grader\
$A_{\mathrm{read},i},\ A_{\mathrm{write},i}$ & First-exposure shown text + 4-file quota (hash-deduplicated); follow-up user messages after initial prompt & User-facing thread and observer logs, `tiktoken 0.12.0` (`o200k_base`)\
$A_{\mathrm{recap}}$ & Session-return switches $\times\ \bar r$ across 45-point grid ($O^{\mathrm{rec}}=0$ in Bunny/batch) & Simulated-user observation log\
$W,\ Q,\ \tau_{\mathrm{raw}}$ & Binary passes (of 16); deterministic GDPval mean (8 tasks); unit-weight solver tokens over all 24 tasks & Native graders, Python GDPval scorer, and provider usage logs (0 missing calls)\

### 9.6.2 Coordinator–worker pairing protocol (Section 4.4)

The 111-task suite spans DeepSWE (25), GDPval (25), DRACO (14), BrowseComp (14), $\pi$-Bench (14), Terminal-Bench 2.1 (10), ProgramBench (5), GAIA2 (3), and Async (1) \[33, 13, 42, 59\], evaluated for four scheduled rounds per task in MiniMax Code `0.8.0` on an M4 checkpoint, M3.1-Flash, and DeepSeek-V4.1-Flash-1017 with equal task weights (execution failures scored zero, platform faults excluded: 434–442 valid task-rounds of 444 per arm; complete-usage resource means exclude simulated-user and grader calls). Single-turn Bunny runs project coordinator `send_to_user` deliveries to the benchmark grader, except that the reversed-role comparison and the DeepSeek + DeepSeek pairing retain original runs. The latter has not received the BrowseComp delivery-extraction rerun, so its reported $Q=0.6582$ is not fully harmonized with the other plotted pairings; no offline substring-matching projection or estimated bias adjustment is applied. Behavioral rubric extraction ignores projection markers. The behavioral rubric study uses the 69-evaluation cross-provider worker cohort ($73.9$ on M4 Medium + DeepSeek-V4.1-Flash-1017 High, versus $73.2$ on the 68-evaluation three-coordinator intersection of Figure 21) and the 69-evaluation first-party M3.1-Flash cohort, whose 65-evaluation joint intersection agrees within 1.3 points across all arms (the reversed-role arm used a separate M4 judge endpoint).

[^1]: <https://github.com/MiniMax-AI/mcode-stack>, released under the MIT license.

[^2]: MiniMax Video 1.1.6, `plugins/minimax-video` in the official China marketplace catalog.
