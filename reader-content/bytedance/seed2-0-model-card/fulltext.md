---
id: bytedance:seed2-0-model-card
title: Seed2.0 Model Card: Towards Intelligence Frontier for Real-World Complexity
source_url: https://arxiv.org/abs/2607.00248v1
source_sha256: 2e5654744368514e843864bb149cd24704b847e0417d494a5e827286ca39fe55
arxiv_id: 2607.00248
arxiv_version: v1
arxiv_eprint_sha256: 5b7560fd8a4d89860e7230db73713ea37012113149edf7daced214262d0a93b6
arxiv_main_tex: main.tex
---
# Seed2.0 Model Card: Towards Intelligence Frontier for Real-World Complexity

Bytedance Seed

# 1 Introduction

Large Language Models (LLMs) now play a central role in modern digital infrastructure. Usage has grown dramatically across both professional and personal contexts \[23\]. The Seed team has developed a comprehensive model family that includes general-purpose LLMs, multimodal models, open-source releases, code-specialized models, diffusion-based language modeling, formal theorem proving, and generative media systems: Seed1.6/1.8, Seed1.5-VL, Seed-OSS, Seed-Coder, Seed Diffusion, Seed-Prover, and Seedream/Seedance \[88, 89, 90, 95, 96, 91, 87, 92, 93, 97, 94, 49\]. These models currently power a large-scale product ecosystem serving hundreds of millions of daily active users across applications. Meanwhile, the field is moving toward an **agentic** paradigm where LLMs tackle scientific research, complex software development, autonomous documentation learning, and multi-step real-world workflows. This shift motivates **Seed2.0 Series (Pro / Lite / Mini)**, which is designed to deliver optimal user experience in large-scale production environments.

Seed2.0 prioritizes **user experience under large-scale online deployment**. Interactive quality is most directly shaped by four factors: the prevalence of visual and multimodal queries, the impact of inference latency on user satisfaction, the need for reliable complex instruction execution, and the demand for seamless coding assistance. Our design reflects these priorities:

- **Robust Visual and Multimodal Understanding.** A substantial fraction of real user queries involve images—screenshots, charts, scanned documents, and mixed-media content. Seed2.0 strengthens visual reasoning with reduced hallucination \[131, 38, 51\] and improves structured extraction from documents and figures \[75, 111\].

- **Fast and Flexible Inference.** Inference latency directly impacts user experience. Seed2.0 offers three model sizes (Pro / Lite / Mini), allowing developers to choose the appropriate balance between performance and speed for their specific use case.

- **Reliable Complex Instruction Execution.** In production, we observe that users frequently issue complex, multi-step instructions that require precise execution—tasks where success depends not on factual recall but on structured reasoning and constraint satisfaction. Recent benchmarks such as $DeR^2$ \[14\] and CL-bench \[13\] capture exactly this demand. Seed2.0 treats it as a first-class requirement.

Seed2.0 also pursues a broader goal: handling tasks with real-world complexity. The Seed team has focused on raising the intelligence ceiling, moving from Olympiad-style problems toward research-level reasoning tasks. Seed2.0 tackles **Erdos problems** and performs **Scientific Coding**, pushing the boundaries of machine intelligence \[30, 81, 85, 33\].

Current agent systems, however, show an interesting asymmetry: they solve competition-level problems yet often fail to reliably complete practical tasks end-to-end—like building a well-designed application in one pass \[35\]. Two factors explain this gap. First, real-world tasks span long horizons and multiple stages, but existing LLM agents struggle to autonomously construct effective workflows and accumulate experience over extended timescales \[53, 31, 70\]. Second, real-world knowledge is highly domain-specific and long-tailed; models strong in math and code often provide little value in specialized professional contexts. Seed2.0 addresses this through systematic ingestion of long-tail domain knowledge \[142, 54\].

This report presents our initial progress toward real-world complexity. To systematically track and guide this effort, we establish an evaluation framework spanning four dimensions: **Science Discovery**, **Vibe Coding**, **Context Learning**, and **Real-World Tasks**—each targeting a core aspect of complex, long-horizon agent performance. This framework serves both as a benchmark suite and an iterative development guide.

Note that **the Seed2.0 Series still have gaps with international frontier LLMs**, while Seed identifies the directions for enhancing the model’s capabilities for real-world complexity and makes great efforts to optimize Seed Model Series in this regard. Seed2.0 Series have considerable gaps with Claude in terms of coding, taking SWE-Evo and NL2Repo as examples. Seed2.0 Series have relatively obvious gaps with Gemini in terms of long-tail knowledge closely related to user experience, taking SuperGPQA and SimpleQA-Verified as examples.

In the following sections, we present Seed2.0’s performance across standard benchmarks-where it performs on par with leading international frontier models—and showcase representative cases of Seed2.0 solving complex real-world problems. We hope you enjoy exploring what Seed2.0 can do.

# 2 Seed2.0 Deployment Patterns and Developer Behavior

## 2.1 MaaS Usage in Mainland China

MaaS usage patterns in mainland China concentrate heavily on enterprise-facing digital industries and cognitively intensive applications (Figure 1).

![](images/02dfce22f3c8bcbf5e92230eac42a444d887e6939553036a341d2b93a992a04a.webp)

Figure 1: MaaS usage distribution in mainland China. Left: Industry traffic distribution showing strong dominance of the Internet sector. Right: Business Customer Usage Scenario Distribution. This data statistics is named “Doubao Collaboration Incentive Program” , which sourced from the authorization of customers who have signed the Data Authorization Agreement.

At the industry level, the Internet sector dominates overwhelmingly, accounting for the vast majority of traffic. Consumer electronics, finance, new retail, and business services follow at a considerable distance. Traditional verticals like manufacturing, automotive, and communication each represent less than 1% of total usage, perhaps due to the capability shortcomings of the previous Seed model series. The leading industries share key characteristics: higher information density, faster product iteration cycles, and tighter integration between models and production systems. Seed2.0 operates primarily within large-scale digital infrastructures where models participate directly in core business workflows, not as peripheral productivity tools.

At the scenario level, we analyze data from the Doubao Collaboration Incentive Program[^1] [^2], an open program that encourages partners and developers to grant authorization for the use of authentic model usage data (Figure 1, right). Unstructured information processing and analysis dominates, representing the largest single share. Education, content creation, and search and recommendation follow as the next tier. Together, these top scenarios account for most deployment cases. Specialized applications—social companion, professional consulting, customer service and sales, quality inspection, coding, and structured information processing—each occupy substantially smaller shares. This pattern reflects how enterprises currently adopt AI: they start with scenarios requiring models to process heterogeneous data at scale, synthesize cross-domain knowledge, and generate actionable insights. More specialized use cases remain in earlier deployment stages.

The dominant scenarios impose specific technical demands: models must handle long contexts, integrate heterogeneous knowledge sources, execute multi-step instructions, and produce structured, high-fidelity outputs for downstream systems. In unstructured information processing—the largest category—enterprises use Seed Models to analyze user feedback, extract insights from multi-source documents, and generate structured reports for decision-making. Education applications power intelligent tutoring systems and personalized learning content. Content creation leverages multimodal capabilities for automated writing, video script generation, and multimedia synthesis. Search and recommendation systems integrate Seed Models for improved semantic understanding and ranking accuracy.

Seed Model functions as a workflow-oriented MaaS foundation rather than a lightweight conversational model, emphasizing multimodal understanding, long-context reasoning, structured generation, and tool-augmented execution for reliable end-to-end enterprise task completion.

Globally, this approach aligns with recent enterprise AI reports from OpenAI, Anthropic, and Google Cloud, which identify software engineering, research, analytics, customer support, and knowledge work as the fastest-growing enterprise AI categories \[74, 29, 50\].

## 2.2 Query Distribution in Agentic Coding

To understand real-world interaction patterns in agentic coding, we analyze trajectory-level developer usage data. The most striking finding is the dominance of frontend development (Figure 2). Queries related to page layout, styling, and UI logic management far exceed those for backend services, client-side applications, or full-stack integration. This distribution likely reflects both the iterative nature of frontend work—where visual feedback loops encourage frequent model interactions—and the relative accessibility of frontend tasks for AI assistance.

![](images/e3cc5fcbca1e4f846ebf5e637610cefe07c89e2ee6d7acfcc39ffd46c655eb92.webp)

Figure 2: Query distribution by development and requirement domain. Frontend development and bug fixing substantially dominate agentic coding requests, each far exceeding their respective category alternatives.

Programming language and framework statistics reinforce this pattern. Frontend-related languages (JavaScript, TypeScript, CSS, HTML) collectively account for the majority of code touched in these sessions. Among frameworks, Vue.js leads decisively—more than three times the adoption of React—reflecting the developer ecosystem in mainland China where Vue has historically enjoyed stronger community support.

By task type, bug fixing dominates, followed by refactoring and documentation work. This distribution suggests developers primarily turn to AI assistance for reactive maintenance rather than greenfield development. The high proportion of debugging queries indicates that error diagnosis and resolution remain significant pain points where AI provides clear value.

These patterns carry implications for model development. The concentration on frontend work suggests that JavaScript/TypeScript understanding, CSS layout reasoning, and framework-specific knowledge should be prioritized. The prevalence of bug-fixing queries indicates that models benefit from strong debugging capabilities—the ability to trace error messages, understand stack traces, and reason about program state.

## 2.3 Cost Efficiency

A key advantage of Seed2.0 lies in its cost structure. Table 2 compares API pricing across major foundation models. While Seed2.0 achieves comparable performance to frontier models on user experience, its token pricing is roughly an order of magnitude lower.

This cost differential is particularly significant for enterprise MaaS deployments. In scenarios involving high-volume, workflow-integrated usage—such as the unstructured information processing and content generation tasks described above—API costs can become a limiting factor for adoption. Seed2.0’s pricing enables use cases that would be economically infeasible with more expensive alternatives, without sacrificing the reasoning and generation quality required for production systems.

The Seed2.0 Series offer tiered options to match different workload requirements. Seed2.0 Pro targets complex reasoning and long-context tasks where capability is paramount. Seed2.0 Lite provides a balanced trade-off for general-purpose applications. Seed2.0 Mini, with decode pricing under \$0.50 per million tokens, opens possibilities for high-throughput, latency-sensitive applications where cost per query must remain minimal.

# 3 Comprehensive Evaluation Framework and Methodology

## 3.1 Fundamental Language Capacity

This section evaluates Seed2.0’s fundamental capabilities, including reasoning, complex instruction following, and broad knowledge understanding. We compare our results with representative frontier models, including GPT-5.2 High, Claude-Sonnet-4.5, Claude-Opus-4.5, Gemini-3-Pro High, and Gemini-3-Flash High.

Specifically, we evaluate Seed2.0 on AIME 2025 and HMMT 2025 \[30\], BeyondAIME \[33\], IMOAnswerBench (no tool) \[64\], AetherCode \[115\], LiveCodeBench(v6) \[57\], Codeforces Elo Rating \[137, 6\] on the problem set from June to December 2025, GPQA Diamond \[85\], PhyBench \[82\], BABE \[5\], KORBench \[66\], ARC-AGI-1/2 \[15\], Inverse IFEval \[135\], MARS-Bench \[125\], MultiChallenge \[42\], COLLIE \[128\], MMLU-Pro \[113\], SuperGPQA \[45\], and LPFQA \[142\], along with a set of internal benchmarks designed to reflect high-value real-world tasks. For Graphwalks, we use our in-house tokenization pipeline during evaluation, which leads to a mismatch in how tokens are counted compared with the official OpenAI Graphwalks tokenization and scoring setup.

### 3.1.1 Long-tail Professional Knowledge Benchmarks

While benchmarks such as SimpleQA or HLE are valuable probes of factual recall and difficult trivia, they often emphasize rare or idiosyncratic facts that are only occasionally useful in real-world workflows. Inspired by the design philosophy of SuperGPQA \[45\], we place stronger emphasis on **professionally relevant long-tail knowledge** that arises in practical work settings. To this end, we design two new benchmarks, **LPFQA** and **Encyclo-K**, to directly measure a model’s ability to function as a high-end search engine over long-tail professional knowledge.

**LPFQA.** LPFQA (Long-tail Professional Forum-based Question Answering) \[142\] is constructed from long-tail questions collected from professional forums and expert communities. It evaluates whether a model can correctly answer *realistic, domain-specific questions* encountered in daily work, covering fields such as programming, finance, engineering, medicine, and applied science. LPFQA therefore measures the model’s reliability in retrieving and synthesizing long-tail professional knowledge.

**Encyclo-K.** Encyclo-K \[20\] evaluates genuine mastery of book-level professional knowledge. It extracts atomic knowledge statements from books and dynamically composes them into evaluation instances, enabling flexible construction of test sets. This design supports both zero-shot and **few-shot in-context learning (ICL)** evaluation, allowing us to probe knowledge acquisition in pre-training and post-training stages. Compared with static QA datasets, Encyclo-K provides a scalable and compositional way to assess whether models internalize structured knowledge from long-form sources.

**HLE-Verified.** HLE-Verified (Humanity’s Last Exam—Verified) is a curated subset of Humanity’s Last Exam created in response to researchers reporting inaccurate, blurry, or underspecified questions in the original benchmark. We hire domain experts to review and select only questions that are clear, unambiguous, and confidently verifiable, thereby providing a more reliable evaluation of a model’s true performance on challenging expert-level problems.

## 3.2 Fundamental Vision Capacity

To comprehensively evaluate the vision capabilities of Seed2.0, we conduct extensive evaluations across 50 public image benchmarks and 24 public video benchmarks. For image understanding, the selected benchmarks cover nine distinct categories: **Math, STEM, Visual Puzzles, Perception & Recognition, General VQA, Pointing & Counting, 2D & 3D Spatial Understanding, Document & Chart Understanding** and **LongContext Understanding**. The following benchmarks are used for evaluating the image understanding capability of Seed2.0:

- **MultiModal Math:** Mathematical reasoning within a visual context constitutes a core challenge for modern multimodal models, requiring rigorous logic and symbol grounding. To evaluate this capability, we employ a suite of benchmarks including MathVista (testmini) \[63\], MathVision \[112\], DynaMath \[143\], MathKangaroo \[30\], and MathCanvas \[99\]. Regarding specific metrics, for DynaMath, we report the `worst-case accuracy`, requiring the model to correctly answer all 10 variants of a problem to score. For MathKangaroo, performance is measured by the average accuracy across all bimonthly competitions in 2025, while `complete accuracy` is utilized for MathCanvas.

- **MultiModal STEM:** Mastery of domain-specific knowledge in science and engineering is essential for expert-level assistance. We assess this competence using MMMU \[131\], MMMU-Pro \[132\], EMMA \[52\], SFE \[140\], HiPhO \[130\], XLRS-Bench \[118\], and PhyX \[98\]. In terms of evaluation settings, for MMMU-Pro, we aggregate scores across the Standard (10 options) and Vision subsets. For HiPhO, the reported metric is the average normalized score from 13 Physics Olympiad competitions. For XLRS-Bench, we calculate the `macro average accuracy` on the lite subset. For PhyX, we report the accuracy over the testmini openended subset.

- **Visual Puzzles:** Abstract reasoning and pattern recognition capabilities are tested through puzzle-solving tasks, which serve as a proxy for general intelligence. Our evaluation includes LogicVista \[122\], VPCT \[32\], ZEROBench \[86\], ArcAGI (Image) \[15\], and VisuLogic \[123\]. Specifically, for ZEROBench, we assess accuracy on both main questions and sub-questions. In the case of ArcAGI, models are provided with both text matrices and rendered images. We notice that the additional visual input significantly improves the performance of Seed2.0 on ArcAGI.

- **Perception & Cognition:** Ensuring reliability involves minimizing hallucinations and mitigating biases in visual interpretation. We investigate these fundamental perceptual traits using VLMsAreBiased \[110\], VLMsAreBlind \[83\], VisFactor \[55\], RealWorldQA \[84\], and BabyVision \[36\]. For VisFactor, we report the `macro average accuracy` over all constituent tasks.

- **General VQA:** The model’s versatility in handling open-ended queries and following instructions is reflected in General Visual Question Answering. This broad capability is gauged via SimpleVQA \[38\], HallusionBench \[51\], MME-CC \[136\], MMStar \[34\], MUIRBench \[114\], MTVQA \[100\], VibeEval \[78\], and ViVerBench \[134\]. Distinctively, for MTVQA, we deploy an LLM-judge (Deepseek-V3-0324) rather than rule-based matching to evaluate predictions. For VibeEval, raw scores on the 1–5 scale are normalized to a 0–100 range for reporting.

- **Point & Counting:** Fine-grained visual grounding and precise object enumeration are critical for tasks requiring high spatial fidelity. We measure these skills using CountBench \[79\], FSC-147 \[28\], and PointBench \[37\]. With respect to evaluation metrics, we report the `Mean Absolute Error (MAE)` for FSC-147.

- **2D & 3D Spatial Understanding:** Comprehending geometric relationships and depth is vital for embodied agents and 3D-aware applications. We utilize a comprehensive set of benchmarks including BLINK \[47\], MMSIBench \[126\], TreeBench \[117\], RefSpatialBench \[139\], DA-2K \[124\], All-Angles \[129\], and ERQA \[101\]. To ensure a robust assessment of spatial consistency in MMSIBench, we apply the `circular evaluation` strategy \[60\].

- **Document & Chart Understanding:** The ability to extract information from dense texts and interpret complex infographics is key for professional workflows. This domain is covered by ChartQAPro \[68\], OCRBenchv2 \[48\], OmniDocBench \[75\], and CharXiv \[111\]. For scoring specifics, OCRBenchv2 results represent the average of overall English and Chinese scores. We use `Normalized Edit Distance (NED)` for OmniDocBench 1.5, and for CharXiv, we average accuracy across both descriptive questions (DQ) and reasoning questions (RQ).

- **LongContext Understanding:** Processing extensive visual inputs, such as multi-page documents or long-form videos, tests the model’s memory and temporal reasoning. To benchmark this capacity, we select DUDE \[104\], MMLongBench \[116\], LongDocURL \[40\], and MMLongBench-Doc \[67\].

For video understanding, we conducted a extensive evaluation across six dimensions: **video knowledge**, **video reasoning**, fundamental **video perception and motion understanding**, **long-video understanding**, **multi-video understanding**, and **streaming video understanding**, covering a total of 24 open benchmarks.

- **Video Knowledge:** We mainly adopt VideoMMMU \[106\], MMVU \[21\], and VideoSimpleQA \[108\] to evaluate the model’s video knowledge capability. These benchmarks evaluate not only the model’s mastery of world knowledge expressed in videos, but also its ability to acquire and internalize knowledge from video content.

- **Video Reasoning:** Multi-hop reasoning and video state tracking are core competencies for video reasoning. To this end, we conduct an in-depth evaluation using VideoReasonBench \[107\], Morse-500 \[22\], VideoHolmes \[27\], and Minerva \[71\]. Given that Morse-500 places a stronger emphasis on reasoning over physical dynamics, we increase the input frame rate to 5 FPS for this benchmark (the same setting is applied to all compared models).

- **Motion & Perception:** Foundational video perception, particularly motion perception, is central to video understanding. We therefore evaluate this capability using TVBench \[103\], ContPhy \[19\], TempCompass \[25\], EgoTempo \[46\], TOMATO \[24\], and MotionBench \[72\]. Given the prevalence of fast motion and rapid temporal state changes in these benchmarks, we increase the input frame rate to 2 FPS across all evaluations (the same setting is applied to all compared models).

- **Long-Video Understanding:** Long videos remain a major challenge in video understanding and a stringent test of a model’s multimodal long-context reasoning. To accurately assess performance under long-video settings, we evaluate on VideoMME \[105\], CGBench \[17\], LongVideoBench \[62\], VideoEval-Pro \[26\], and LVBench \[65\], which include many hour-scale videos.

- **Multi-Video Understanding:** Multi-video understanding introduces new challenges for cross-context reasoning and is prevalent in real-world applications. Accordingly, we use CrossVid \[39\] as the primary benchmark to evaluate the model’s performance on cross-video reasoning.

- **Streaming:** To assess real-time perception and interaction capabilities, we employ a comprehensive benchmark suite. OVBench \[76\] and OVOBench \[77\] are utilized to evaluate online reasoning and temporal awareness; LiveSports3K \[61\] emphasizes fine-grained sports event perception; ODVBench \[73\] tests generalization in autonomous driving scenarios; and ViSpeak \[109\] focuses on real-time visual referring capabilities.

## 3.3 Fundamental Agentic Capacity

With the transition from passive assistants to agentic systems, LLMs must go beyond single-turn responses and demonstrate the ability to **plan, invoke tools, interact with environments, and complete multi-step tasks**. We define this foundational layer as *Fundamental Agentic Capacity*. To avoid underestimating competing products, the final score is defined as the **maximum** of the score reported in the official documentation and the score obtained in our tests.

For better agentic evaluation, we conduct systematic refactoring of test scripts to optimize execution stability and reproducibility. We eliminate task-level entrypoint configurations to reduce redundant environment provisioning, consolidating execution environments into pre-built images. Where reference-script environments have degraded or contained errors, we perform targeted repairs to restore functionality. Additionally, we replace external package repositories with internal mirrors to ensure consistent dependency resolution.

We also implement quality-based filtering to remove problematic test cases. This exclusion criterion targets several categories: multi-container Docker Compose scenarios that introduced unnecessary complexity; test cases where reference solutions fail to pass their own validation; cases exhibiting non-deterministic behavior across runs; tasks causing abnormal disk consumption; network-dependent problems with inconsistent outcomes; and scenarios requiring extended downloads or complex validation procedures that undermine reproducibility.

Specifically, we evaluate Seed2.0 across five representative dimensions: **Coding Agents**, **Search Agents**, **Tool Use**, **GUI Agents**, and **Deep Research**. These benchmarks cover repository-level software engineering (e.g., Terminal-Bench \[69\], SWE-Lancer \[9\], SWE-Bench \[58\], Multi-SWE-Bench \[133\], SWE-Bench Pro \[41\], SWE Multilingual \[127\], Scicode \[2\], SWE-Evo \[12\], Aider Polyglot, ArtifactsBench \[4\], CodeSimpleQA \[18\] and SpreadsheetBench Verified \[3\]), and Trae In-House Bench covering frontend and backend production scenarios), broad and deep information seeking (e.g. BrowseComp \[120, 138\], HLE \[81\], WideSearch \[121\], FinSearchComp \[54\] and seal-0\[10\]), tool invocation and orchestration (e.g., $\tau^2$-Bench\[31\], BFCL-v4 \[80\], MCP-Mark \[11\], VitaBench \[53\]), agentic visual tasks(e.g. Minedojo-Verified \[1\], HLE-VL and MM-BrowseComp \[7\] ) and long-horizon research reasoning and synthesis (e.g., DeepConsult \[59\], Deep Research \[44\] and ResearchRubrics \[8\]). Unless explicitly stated, evaluations are conducted *without external tools* and follow each benchmark’s official protocol. For Terminal-Bench 2.0, we exclude three cases (`extract-moves-from-video`, `mailman`, and `install-windows-3.11`) due to network access restrictions and security considerations in our evaluation environment. The remaining tasks are adapted to our internal agent framework while preserving the original evaluation criteria.

## 3.4 Advanced Economically & Scientifically Valuable Tasks

As highlighted in the Introduction, the arrival of the **Agent era** fundamentally shifts the role of LLMs from answering isolated prompts to **driving long-horizon, economically and scientifically valuable workflows**. In this paradigm, models are expected to support scientific research, autonomously construct software systems, learn from user-provided context and documentation, and execute complex real-world tasks with tangible economic impact. Motivated by this shift, we build a set of **scenario-grounded evaluations** that directly reflect such real-world agentic workloads.

Specifically, we organize our advanced evaluations into four dimensions: **Scientific Discovery**, **Vibe Coding**, **Context Learning**, and **Real-World Tasks**. Each dimension is anchored by Seed-designed benchmarks targeting concrete failure modes observed in practice.

**Scientific Discovery.** We introduce **Ainstain Bench** \[44\] and **BABE** \[141\] to evaluate research-oriented capability. Ainstain Bench emphasizes **scientific coding**, measuring whether models can implement and manipulate computational procedures used in scientific workflows. BABE focuses on reasoning over **interleaved textual and visual scientific information** in the biological domain, assessing whether models can perform research-style inference grounded in multimodal evidence \[44, 59\].

**Vibe Coding.** We build **NL2Repo-Bench** to measure whether a model can complete an entire software repository from a natural-language specification in a single end-to-end process. This benchmark targets **long-horizon repository construction**, cross-file consistency, and dependency management, reflecting the emerging demand for extreme “vibe coding’’ scenarios \[57, 137, 115\].

**Economically Valuable Fields.** Beyond fundamental capabilities such as reasoning and knowledge, we prioritize high-value real-world applications to ensure that Seed2.0’s development aligns with practical economic utility. To this end, we have developed a suite of **specialized in-house benchmarks** \[90\] including:

- **Education:** Evaluates performance in teaching-oriented scenarios, including problem solving, grading, explanation, and question generation, covering core subjects across K–12 levels.

- **Text Classification:** Evaluates the model’s ability to analyze text and generate structured outputs or labels. This integrates compositional tasks—where multiple elements like intent and slots are identified in a single inference—with broader information processing, such as sentiment analysis and the synthesis of core viewpoints from unstructured data.

- **Information Extraction:** Assesses structured extraction of relevant elements (e.g., words, sentences, or fields) from heterogeneous documents, including meeting records, legal texts, contracts, and corporate knowledge bases.

| **Competition** | **P1** | **P2** | **P3** | **P4** | **P5** | **P6** | **Overall** | **Medal** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| IMO 2025 | 7 | 7 | 7 | 7 | 7 | 0 | 35/42 | <span style="color: gold">Gold</span> |
| CMO 2025 | 21 | 21 | 9 | 21 | 21 | 21 | 114/126 | <span style="color: gold">Gold</span> |

Table 2: Evaluation on 2025 Olympiad-level Mathematical Competitions. The Gold Medal thresholds are $\ge 35$ for IMO 2025 and $\ge 87$ for CMO 2025.

**Context Learning.** In enterprise and developer-facing settings, users require strict execution based on supplied context, such as long manuals or internal documents. Beyond existing evaluations like CL-Bench \[13\] and KOR-Bench \[66\], we incorporate **DeR$^2$**, which evaluates whether models can extract and utilize useful information from **noisy long-form technical documents** to perform reasoning and problem solving \[14\]. Furthermore, we introduce two **in-house scenarios** \[90\] to reflect agentic workloads:

- **Customer Support Q&A:** Assesses the ability to recognize user intent and synthesize answers after retrieving information from enterprise knowledge bases, specifically handling cases where recalled information is highly noisy.

- **Complex Workflow:** Validates the model’s capacity to complete sophisticated, continuous tasks by synthesizing complex information and instructions provided within the context.

**Real-World Tasks.** We construct fine-grained internal evaluations for end-to-end task fulfillment. In particular, we curate **GDPVal-Verified**, a reliable subset of GDPVal with rubric-based automatic evaluation, and build the comparable **XpertBench** \[90\]. In addition, we introduce **WorldTravel** \[119\] to measure the model’s ability to decompose goals and produce executable multi-step plans in real-world scenarios.

Overall, this evaluation suite operationalizes the vision described in our Introduction: assessing whether LLMs can function as **agentic systems that complete real tasks**, rather than merely answering questions. By grounding evaluation in realistic workflows and long-horizon completion, we obtain a more faithful measurement of advanced economically and scientifically valuable capability.

<table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<thead>
<tr>
<th style="text-align: center;"><strong>Capability</strong></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-5.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>High</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Claude-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Sonnet-4.5</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Claude-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Opus-4.5</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>pro High</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Seed2.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Pro</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Science</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU-Pro</td>
<td style="text-align: center;">85.9</td>
<td style="text-align: center;">88.0</td>
<td style="text-align: center;"><span><u>8</u>9.3</span></td>
<td style="text-align: center;"><strong>90.1</strong></td>
<td style="text-align: center;">87.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HLE (no tool, text only)</td>
<td style="text-align: center;">29.9</td>
<td style="text-align: center;">14.5</td>
<td style="text-align: center;">23.7</td>
<td style="text-align: center;"><strong>33.3</strong></td>
<td style="text-align: center;"><span><u>3</u>2.4</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SimpleQA Verified</td>
<td style="text-align: center;">36.8</td>
<td style="text-align: center;">29.3</td>
<td style="text-align: center;"><span><u>4</u>8.6</span></td>
<td style="text-align: center;"><strong>72.1</strong></td>
<td style="text-align: center;">36.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HealthBench</td>
<td style="text-align: center;"><strong>63.3</strong></td>
<td style="text-align: center;">28.7</td>
<td style="text-align: center;">36.3</td>
<td style="text-align: center;">37.9</td>
<td style="text-align: center;"><span><u>5</u>7.7</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HealthBench - Hard</td>
<td style="text-align: center;"><strong>42.0</strong></td>
<td style="text-align: center;">10.9</td>
<td style="text-align: center;">11.0</td>
<td style="text-align: center;">15.0</td>
<td style="text-align: center;"><span><u>2</u>9.1</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SuperGPQA</td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;">65.5</td>
<td style="text-align: center;"><span><u>7</u>0.6</span></td>
<td style="text-align: center;"><strong>73.8</strong></td>
<td style="text-align: center;">68.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LPFQA</td>
<td style="text-align: center;"><span><u>5</u>4.4</span></td>
<td style="text-align: center;"><strong>54.9</strong></td>
<td style="text-align: center;">52.6</td>
<td style="text-align: center;">51.2</td>
<td style="text-align: center;">52.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Encyclo-K</td>
<td style="text-align: center;">61.0</td>
<td style="text-align: center;">58.0</td>
<td style="text-align: center;">63.3</td>
<td style="text-align: center;"><span><u>6</u>4.9</span></td>
<td style="text-align: center;"><strong>65.7</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Math</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">AIME 2026</td>
<td style="text-align: center;"><strong>97.5</strong></td>
<td style="text-align: center;">82.5</td>
<td style="text-align: center;">92.5</td>
<td style="text-align: center;">93.3</td>
<td style="text-align: center;"><span><u>9</u>4.2</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME 2025</td>
<td style="text-align: center;"><strong>99.0</strong></td>
<td style="text-align: center;">87.0</td>
<td style="text-align: center;">91.3</td>
<td style="text-align: center;">95.0</td>
<td style="text-align: center;"><span><u>9</u>8.3</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HMMT Feb 2025</td>
<td style="text-align: center;"><strong>100.0</strong></td>
<td style="text-align: center;">79.2</td>
<td style="text-align: center;">92.9</td>
<td style="text-align: center;"><span><u>9</u>7.3</span></td>
<td style="text-align: center;"><span><u>9</u>7.3</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HMMT Nov 2025</td>
<td style="text-align: center;"><strong>100.0</strong></td>
<td style="text-align: center;">81.7</td>
<td style="text-align: center;"><span><u>9</u>3.3</span></td>
<td style="text-align: center;"><span><u>9</u>3.3</span></td>
<td style="text-align: center;"><span><u>9</u>3.3</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MathArenaApex</td>
<td style="text-align: center;">18.2</td>
<td style="text-align: center;">1.0</td>
<td style="text-align: center;">1.6</td>
<td style="text-align: center;"><strong>24.5</strong></td>
<td style="text-align: center;"><span><u>2</u>0.3</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MathArenaApex (shortlist)</td>
<td style="text-align: center;"><span><u>8</u>0.1</span></td>
<td style="text-align: center;">26.0</td>
<td style="text-align: center;">47.4</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;"><strong>82.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">BeyondAIME</td>
<td style="text-align: center;"><span><u>8</u>6.0</span></td>
<td style="text-align: center;">57.0</td>
<td style="text-align: center;">69.0</td>
<td style="text-align: center;">83.0</td>
<td style="text-align: center;"><strong>86.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">IMOAnswerBench (no tool)</td>
<td style="text-align: center;"><span><u>8</u>6.6</span></td>
<td style="text-align: center;">60.7</td>
<td style="text-align: center;">72.6</td>
<td style="text-align: center;">83.3</td>
<td style="text-align: center;"><strong>89.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Code</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Codeforces (no tool)</td>
<td style="text-align: center;"><strong>3148</strong></td>
<td style="text-align: center;">1485</td>
<td style="text-align: center;">1701</td>
<td style="text-align: center;">2726</td>
<td style="text-align: center;"><span><u>3</u>020</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AetherCode</td>
<td style="text-align: center;"><strong>73.8</strong></td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;">31.6</td>
<td style="text-align: center;">57.8</td>
<td style="text-align: center;"><span><u>6</u>0.6</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench (v6)</td>
<td style="text-align: center;">87.7</td>
<td style="text-align: center;">64.0</td>
<td style="text-align: center;">84.8</td>
<td style="text-align: center;"><strong>90.7</strong></td>
<td style="text-align: center;"><span><u>8</u>7.8</span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">STEM</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPQA Diamond</td>
<td style="text-align: center;"><strong>92.4</strong></td>
<td style="text-align: center;">84.3</td>
<td style="text-align: center;">86.9</td>
<td style="text-align: center;"><span><u>9</u>1.9</span></td>
<td style="text-align: center;">88.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Superchem (text-only)</td>
<td style="text-align: center;"><span><u>5</u>8.0</span></td>
<td style="text-align: center;">32.4</td>
<td style="text-align: center;">43.2</td>
<td style="text-align: center;"><strong>63.2</strong></td>
<td style="text-align: center;">51.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">BABE</td>
<td style="text-align: center;"><strong>58.1</strong></td>
<td style="text-align: center;">44.7</td>
<td style="text-align: center;">49.3</td>
<td style="text-align: center;"><span><u>5</u>1.30</span></td>
<td style="text-align: center;">50.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Phybench</td>
<td style="text-align: center;"><span><u>7</u>4.0</span></td>
<td style="text-align: center;">48.0</td>
<td style="text-align: center;">69.0</td>
<td style="text-align: center;"><strong>80.0</strong></td>
<td style="text-align: center;"><span><u>7</u>4.0</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">FrontierSci-research</td>
<td style="text-align: center;"><strong>25.0</strong></td>
<td style="text-align: center;">16.7</td>
<td style="text-align: center;"><span><u>2</u>1.7</span></td>
<td style="text-align: center;">15.0</td>
<td style="text-align: center;"><strong>25.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">FrontierSci-olympiad</td>
<td style="text-align: center;"><strong>75.0</strong></td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">71.0</td>
<td style="text-align: center;"><span><u>7</u>3.0</span></td>
<td style="text-align: center;"><span><u>7</u>4.0</span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">General</td>
</tr>
<tr>
<td style="text-align: left;">Reasoning</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">ARC-AGI-1</td>
<td style="text-align: center;"><strong>89.9</strong></td>
<td style="text-align: center;">70.9</td>
<td style="text-align: center;">84.0</td>
<td style="text-align: center;">85.0</td>
<td style="text-align: center;"><span><u>8</u>5.4</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ARC-AGI-2</td>
<td style="text-align: center;"><strong>57.5</strong></td>
<td style="text-align: center;">13.6</td>
<td style="text-align: center;">29.1</td>
<td style="text-align: center;">31.1</td>
<td style="text-align: center;"><span><u>3</u>7.5</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">KORBench</td>
<td style="text-align: center;"><strong>79.2</strong></td>
<td style="text-align: center;">73.0</td>
<td style="text-align: center;">77.4</td>
<td style="text-align: center;">73.9</td>
<td style="text-align: center;"><span><u>7</u>7.5</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ProcBench</td>
<td style="text-align: center;"><span><u>9</u>5.0</span></td>
<td style="text-align: center;">87.5</td>
<td style="text-align: center;">92.5</td>
<td style="text-align: center;">90.0</td>
<td style="text-align: center;"><strong>96.6</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Long Context</td>
</tr>
<tr>
<td style="text-align: left;">Performance</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MRCR v2 (8-needle)</td>
<td style="text-align: center;"><strong>89.4</strong></td>
<td style="text-align: center;">47.1</td>
<td style="text-align: center;">56.2</td>
<td style="text-align: center;"><span><u>7</u>9.7</span></td>
<td style="text-align: center;">54.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Graphwalks Bfs (&lt;128k)</td>
<td style="text-align: center;"><strong>98.0</strong></td>
<td style="text-align: center;">80.5</td>
<td style="text-align: center;"><span><u>9</u>2.0</span></td>
<td style="text-align: center;">79.9</td>
<td style="text-align: center;">68.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Graphwalks Parents (&lt;128k)</td>
<td style="text-align: center;"><strong>99.7</strong></td>
<td style="text-align: center;"><span><u>9</u>9.0</span></td>
<td style="text-align: center;">96.2</td>
<td style="text-align: center;"><strong>99.7</strong></td>
<td style="text-align: center;">97.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LongBench v2 (128k)</td>
<td style="text-align: center;">63.2</td>
<td style="text-align: center;">62.0</td>
<td style="text-align: center;"><span><u>6</u>5.0</span></td>
<td style="text-align: center;"><strong>67.4</strong></td>
<td style="text-align: center;">63.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Frames</td>
<td style="text-align: center;">84.0</td>
<td style="text-align: center;">78.7</td>
<td style="text-align: center;"><span><u>8</u>4.7</span></td>
<td style="text-align: center;">81.9</td>
<td style="text-align: center;"><strong>84.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">DeR<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mn>2</mn></msup><annotation encoding="application/x-tex">^2</annotation></semantics></math> Bench</td>
<td style="text-align: center;"><strong>69.0</strong></td>
<td style="text-align: center;">58.9</td>
<td style="text-align: center;">60.4</td>
<td style="text-align: center;"><span><u>6</u>6.1</span></td>
<td style="text-align: center;">58.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CL-Bench</td>
<td style="text-align: center;"><strong>23.9</strong></td>
<td style="text-align: center;">18.1</td>
<td style="text-align: center;"><span><u>2</u>2.6</span></td>
<td style="text-align: center;">15.6</td>
<td style="text-align: center;">20.8</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Multilingual</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Global PIQA</td>
<td style="text-align: center;">93.2</td>
<td style="text-align: center;"><span><u>9</u>3.9</span></td>
<td style="text-align: center;"><span><u>9</u>3.9</span></td>
<td style="text-align: center;"><strong>95.0</strong></td>
<td style="text-align: center;">92.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;">90.3</td>
<td style="text-align: center;">89.9</td>
<td style="text-align: center;"><span><u>9</u>1.0</span></td>
<td style="text-align: center;"><strong>91.8</strong></td>
<td style="text-align: center;">88.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Disco-X</td>
<td style="text-align: center;">76.3</td>
<td style="text-align: center;">70.3</td>
<td style="text-align: center;"><span><u>7</u>8.6</span></td>
<td style="text-align: center;">76.8</td>
<td style="text-align: center;"><strong>82.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Instruction</td>
</tr>
<tr>
<td style="text-align: left;">Following</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MultiChallenge</td>
<td style="text-align: center;">59.5</td>
<td style="text-align: center;">57.3</td>
<td style="text-align: center;">59.0</td>
<td style="text-align: center;"><strong>68.7</strong></td>
<td style="text-align: center;"><span><u>6</u>8.3</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">COLLIE</td>
<td style="text-align: center;"><strong>96.9</strong></td>
<td style="text-align: center;">77.3</td>
<td style="text-align: center;">79.8</td>
<td style="text-align: center;"><span><u>9</u>5.0</span></td>
<td style="text-align: center;">93.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MARS-Bench</td>
<td style="text-align: center;"><strong>87.9</strong></td>
<td style="text-align: center;">72.9</td>
<td style="text-align: center;"><span><u>8</u>7.7</span></td>
<td style="text-align: center;">85.6</td>
<td style="text-align: center;">85.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Inverse IFEval</td>
<td style="text-align: center;">72.3</td>
<td style="text-align: center;">69.3</td>
<td style="text-align: center;">72.4</td>
<td style="text-align: center;"><strong>79.6</strong></td>
<td style="text-align: center;"><span><u>7</u>8.9</span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 3: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Hallucination</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">LongFact-Objects</td>
<td style="text-align: center;"><strong>99.2</strong></td>
<td style="text-align: center;">98.8</td>
<td style="text-align: center;"><span><u>9</u>9.0</span></td>
<td style="text-align: center;">98.1</td>
<td style="text-align: center;">92.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LongFact-Concepts</td>
<td style="text-align: center;"><strong>99.7</strong></td>
<td style="text-align: center;">98.5</td>
<td style="text-align: center;"><span><u>9</u>8.8</span></td>
<td style="text-align: center;">98.5</td>
<td style="text-align: center;">92.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">FactScore</td>
<td style="text-align: center;"><span><u>9</u>1.9</span></td>
<td style="text-align: center;">90.6</td>
<td style="text-align: center;">91.1</td>
<td style="text-align: center;"><strong>92.6</strong></td>
<td style="text-align: center;">71.2</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 4: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<thead>
<tr>
<th style="text-align: center;"><strong>Capability</strong></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: center;"><table>
<caption>Table 4: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>mini High</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 4: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Flash High</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 4: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Seed2.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Mini</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 4: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Seed2.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Lite</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;">Science</td>
<td style="text-align: left;">MMLU-Pro</td>
<td style="text-align: center;">84.1</td>
<td style="text-align: center;"><strong>87.8</strong></td>
<td style="text-align: center;">83.6</td>
<td style="text-align: center;"><span><u>8</u>7.7</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HLE (no tool, text only)</td>
<td style="text-align: center;">17.6</td>
<td style="text-align: center;"><strong>31.7</strong></td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;"><span><u>2</u>8.2</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SimpleQA Verified</td>
<td style="text-align: center;"><span><u>2</u>6.0</span></td>
<td style="text-align: center;"><strong>65.4</strong></td>
<td style="text-align: center;">18.9</td>
<td style="text-align: center;">24.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HealthBench</td>
<td style="text-align: center;"><strong>62.5</strong></td>
<td style="text-align: center;"><span><u>5</u>1.6</span></td>
<td style="text-align: center;">30.0</td>
<td style="text-align: center;">51.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HealthBench - Hard</td>
<td style="text-align: center;"><strong>38.6</strong></td>
<td style="text-align: center;"><span><u>2</u>1.5</span></td>
<td style="text-align: center;">15.3</td>
<td style="text-align: center;">20.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SuperGPQA</td>
<td style="text-align: center;">60.5</td>
<td style="text-align: center;"><strong>72.7</strong></td>
<td style="text-align: center;">61.6</td>
<td style="text-align: center;"><span><u>6</u>7.5</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LPFQA</td>
<td style="text-align: center;">50.7</td>
<td style="text-align: center;"><strong>51.6</strong></td>
<td style="text-align: center;">47.2</td>
<td style="text-align: center;"><span><u>5</u>0.9</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Encyclo-K</td>
<td style="text-align: center;">53.0</td>
<td style="text-align: center;"><span><u>6</u>0.0</span></td>
<td style="text-align: center;">52.1</td>
<td style="text-align: center;"><strong>64.5</strong></td>
</tr>
<tr>
<td style="text-align: center;">Math</td>
<td style="text-align: left;">AIME 2026</td>
<td style="text-align: center;"><span><u>9</u>2.5</span></td>
<td style="text-align: center;"><strong>93.3</strong></td>
<td style="text-align: center;">86.7</td>
<td style="text-align: center;">88.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME 2025</td>
<td style="text-align: center;">90.3</td>
<td style="text-align: center;"><strong>95.2</strong></td>
<td style="text-align: center;">87.0</td>
<td style="text-align: center;"><span><u>9</u>3.0</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HMMT Feb 2025</td>
<td style="text-align: center;"><span><u>9</u>3.3</span></td>
<td style="text-align: center;"><strong>100</strong></td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">90.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HMMT Nov 2025</td>
<td style="text-align: center;"><strong>96.7</strong></td>
<td style="text-align: center;"><strong>96.7</strong></td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;"><span><u>8</u>6.7</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MathArenaApex</td>
<td style="text-align: center;">2.1</td>
<td style="text-align: center;"><strong>17.7</strong></td>
<td style="text-align: center;">4.2</td>
<td style="text-align: center;"><span><u>4</u>.7</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MathArenaApex (shortlist)</td>
<td style="text-align: center;">43.4</td>
<td style="text-align: center;"><strong>71.9</strong></td>
<td style="text-align: center;">31.1</td>
<td style="text-align: center;"><span><u>5</u>2.6</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">BeyondAIME</td>
<td style="text-align: center;">72.0</td>
<td style="text-align: center;"><strong>82.0</strong></td>
<td style="text-align: center;">69.0</td>
<td style="text-align: center;"><span><u>7</u>6.0</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">IMOAnswerBench (no tool)</td>
<td style="text-align: center;">72.1</td>
<td style="text-align: center;"><strong>84.4</strong></td>
<td style="text-align: center;">71.6</td>
<td style="text-align: center;"><span><u>8</u>1.6</span></td>
</tr>
<tr>
<td style="text-align: center;">Code</td>
<td style="text-align: left;">Codeforces</td>
<td style="text-align: center;">1985</td>
<td style="text-align: center;"><strong>2727</strong></td>
<td style="text-align: center;">1644</td>
<td style="text-align: center;"><span><u>2</u>233</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AetherCode</td>
<td style="text-align: center;"><span><u>4</u>2.6</span></td>
<td style="text-align: center;"><strong>56.1</strong></td>
<td style="text-align: center;">29.8</td>
<td style="text-align: center;">41.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench (v6)</td>
<td style="text-align: center;">62.6</td>
<td style="text-align: center;"><strong>84.7</strong></td>
<td style="text-align: center;">64.1</td>
<td style="text-align: center;"><span><u>8</u>1.7</span></td>
</tr>
<tr>
<td style="text-align: center;">STEM</td>
<td style="text-align: left;">GPQA Diamond</td>
<td style="text-align: center;">82.1</td>
<td style="text-align: center;"><strong>90.7</strong></td>
<td style="text-align: center;">79.0</td>
<td style="text-align: center;"><span><u>8</u>5.1</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Superchem (text-only)</td>
<td style="text-align: center;">34.8</td>
<td style="text-align: center;"><strong>54.4</strong></td>
<td style="text-align: center;">16.2</td>
<td style="text-align: center;"><span><u>4</u>8.0</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">BABE</td>
<td style="text-align: center;">49.2</td>
<td style="text-align: center;"><strong>55.2</strong></td>
<td style="text-align: center;">40.4</td>
<td style="text-align: center;"><span><u>5</u>0.2</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Phybench</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;"><strong>77.0</strong></td>
<td style="text-align: center;">56.0</td>
<td style="text-align: center;"><span><u>7</u>3.0</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">FrontierSci-research</td>
<td style="text-align: center;"><strong>18.3</strong></td>
<td style="text-align: center;"><span><u>1</u>1.7</span></td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;"><strong>18.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">FrontierSci-olympiad</td>
<td style="text-align: center;">69.0</td>
<td style="text-align: center;"><strong>73.0</strong></td>
<td style="text-align: center;">44.0</td>
<td style="text-align: center;"><span><u>7</u>0.0</span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 4: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">General</td>
</tr>
<tr>
<td style="text-align: left;">Reasoning</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">ARC-AGI-1</td>
<td style="text-align: center;">54.5</td>
<td style="text-align: center;"><strong>86.9</strong></td>
<td style="text-align: center;">43.3</td>
<td style="text-align: center;"><span><u>7</u>5.7</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ARC-AGI-2</td>
<td style="text-align: center;">3.5</td>
<td style="text-align: center;"><strong>34.3</strong></td>
<td style="text-align: center;">2.3</td>
<td style="text-align: center;"><span><u>1</u>4.8</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">KORBench</td>
<td style="text-align: center;">74.2</td>
<td style="text-align: center;"><span><u>7</u>6.0</span></td>
<td style="text-align: center;">72.8</td>
<td style="text-align: center;"><strong>77.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ProcBench</td>
<td style="text-align: center;">87.5</td>
<td style="text-align: center;"><span><u>9</u>0.0</span></td>
<td style="text-align: center;">80.1</td>
<td style="text-align: center;"><strong>92.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 4: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Long Context</td>
</tr>
<tr>
<td style="text-align: left;">Performance</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MRCR v2 (8-needle)</td>
<td style="text-align: center;"><span><u>5</u>0.1</span></td>
<td style="text-align: center;"><strong>79.0</strong></td>
<td style="text-align: center;">51.4</td>
<td style="text-align: center;">33.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Graphwalks Bfs (&lt;128K)</td>
<td style="text-align: center;"><strong>85.5</strong></td>
<td style="text-align: center;"><span><u>8</u>4.2</span></td>
<td style="text-align: center;">64.1</td>
<td style="text-align: center;">82.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Graphwalks Parents (&lt;128K)</td>
<td style="text-align: center;">96.6</td>
<td style="text-align: center;"><span><u>9</u>9.7</span></td>
<td style="text-align: center;">93.0</td>
<td style="text-align: center;"><strong>100.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LongBench v2 (128K)</td>
<td style="text-align: center;">56.7</td>
<td style="text-align: center;"><strong>64.0</strong></td>
<td style="text-align: center;">52.3</td>
<td style="text-align: center;"><span><u>5</u>9.6</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Frames</td>
<td style="text-align: center;"><span><u>8</u>2.9</span></td>
<td style="text-align: center;"><strong>83.7</strong></td>
<td style="text-align: center;">80.5</td>
<td style="text-align: center;">83.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">DeR<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mn>2</mn></msup><annotation encoding="application/x-tex">^2</annotation></semantics></math> Bench</td>
<td style="text-align: center;">50.3</td>
<td style="text-align: center;"><strong>66.0</strong></td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;"><span><u>5</u>7.3</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CL-Bench</td>
<td style="text-align: center;"><strong>25.2</strong></td>
<td style="text-align: center;">16.1</td>
<td style="text-align: center;">14.8</td>
<td style="text-align: center;"><span><u>2</u>0.0</span></td>
</tr>
<tr>
<td style="text-align: center;">Multilingual</td>
<td style="text-align: left;">Global PIQA</td>
<td style="text-align: center;">91.6</td>
<td style="text-align: center;"><strong>95.6</strong></td>
<td style="text-align: center;">89.2</td>
<td style="text-align: center;"><span><u>9</u>2.1</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;">86.3</td>
<td style="text-align: center;"><strong>91.8</strong></td>
<td style="text-align: center;">81.6</td>
<td style="text-align: center;"><span><u>8</u>7.7</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Disco-X</td>
<td style="text-align: center;">67.7</td>
<td style="text-align: center;">71.9</td>
<td style="text-align: center;"><span><u>7</u>3.0</span></td>
<td style="text-align: center;"><strong>80.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 4: Evaluation on Fundamental Language Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Instruction</td>
</tr>
<tr>
<td style="text-align: left;">Following</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MultiChallenge</td>
<td style="text-align: center;">59.0</td>
<td style="text-align: center;"><strong>69.3</strong></td>
<td style="text-align: center;">61.1</td>
<td style="text-align: center;"><span><u>6</u>3.2</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">COLLIE</td>
<td style="text-align: center;"><strong>97.4</strong></td>
<td style="text-align: center;"><span><u>9</u>6.5</span></td>
<td style="text-align: center;">91.2</td>
<td style="text-align: center;">94.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MARS-Bench</td>
<td style="text-align: center;">66.1</td>
<td style="text-align: center;"><strong>84.6</strong></td>
<td style="text-align: center;">62.4</td>
<td style="text-align: center;"><span><u>8</u>0.5</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Inverse IFEval</td>
<td style="text-align: center;">74.8</td>
<td style="text-align: center;"><strong>80.9</strong></td>
<td style="text-align: center;">69.3</td>
<td style="text-align: center;"><span><u>7</u>7.1</span></td>
</tr>
<tr>
<td style="text-align: center;">Hallucination</td>
<td style="text-align: left;">LongFact-Objects</td>
<td style="text-align: center;"><strong>99.2</strong></td>
<td style="text-align: center;"><span><u>9</u>7.9</span></td>
<td style="text-align: center;">87.0</td>
<td style="text-align: center;">92.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LongFact-Concepts</td>
<td style="text-align: center;"><strong>99.5</strong></td>
<td style="text-align: center;"><span><u>9</u>8.6</span></td>
<td style="text-align: center;">91.4</td>
<td style="text-align: center;">92.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">FactScore</td>
<td style="text-align: center;"><strong>96.1</strong></td>
<td style="text-align: center;"><span><u>9</u>2.0</span></td>
<td style="text-align: center;">50.4</td>
<td style="text-align: center;">62.4</td>
</tr>
</tbody>
</table>

# 4 Results

## 4.1 Fundamental Language Evaluation

We evaluate Seed2.0 (Pro/Lite/Mini) on a comprehensive suite of fundamental language benchmarks spanning knowledge and science, mathematics, code and STEM reasoning, long-context understanding, multilinguality, instruction following, and hallucination robustness. Table 3 and Table 4 report the detailed results.**Overall**, Seed2.0 Pro sits comfortably within the international leading group across core language capabilities. Our optimization is shaped by large-scale product feedback: for user-facing deployments such as Doubao, we prioritize instruction-following robustness, long-tail knowledge coverage, and long-context stability; for coding-oriented products such as Trae, code reasoning and front-end generation quality take precedence. The benchmark results reflect these choices.**Knowledge and Science.** Seed2.0 Pro leads on HealthBench and remains neck-and-neck with GPT-5.2 and Gemini-3-Pro on SuperGPQA and Encyclo-K, surpassing them in several cases. These gains matter for production: real user queries often probe obscure facts and domain-specific knowledge that generic training underserves.**Mathematics, Code, and STEM Reasoning.** Seed2.0 Pro demonstrates advanced proficiency in mathematical reasoning. It exhibits highly competitive performance on popular evaluation suites (AIME, HMMT) and performs on par with SOTA models on extremely challenging benchmarks such as IMOAnswerBench and MathApex. Notably, Seed2.0 Pro achieves gold-medal level performance in Olympiad-level mathematical competitions: 2025 International Mathematical Olympiad (IMO) and 2025 China Mathematical Olympiad (CMO). Beyond natural language reasoning, Seed2.0 also excels in formal theorem proving, demonstrating superior performance on the Putnam-200 (a random subset of 200 problems from PutnamBench \[102\]) and making strides in open Erdős problems. Table 2 and Table 5 report the results. Implementation details are provided in Appendix E. In coding, it reaches a Codeforces Elo of 3020 and posts strong LiveCodeBench numbers. STEM-oriented benchmarks such as FrontierSci-research tell a similar story, with Seed2.0 Pro matching or edging out Gemini-3-Pro in multiple cases. This reflects our continued investment in deep reasoning and code-centric training.**Long Context Understanding.** Seed2.0 Pro ranks first on the Frames leaderboard. While retrieval-heavy tasks such as MRCR and Graphwalks still show some headroom compared to other leading models, these gaps have limited impact on real-world user experience—and similar weaknesses are observed across other frontier models.**Instruction Following, Multilinguality, and Hallucination.** Instruction-following capability sees clear gains over Seed1.8, which directly benefits complex user requests in deployment. Multilingual performance and hallucination robustness remain competitive, with room for further improvement in future iterations.

<table>
<caption>Table 5: Evaluation on Putnam-200 [102], Pass@8. Agent-based multi-turn setup with Lean, Python, and Lean search tools. The highest score is marked in <strong>bold</strong>, and the second is <span><u>u</u>nderlined</span>.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: center;"><table>
<caption>Table 5: Evaluation on Putnam-200 [102], Pass@8. Agent-based multi-turn setup with Lean, Python, and Lean search tools. The highest score is marked in <strong>bold</strong>, and the second is <span><u>u</u>nderlined</span>.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Deepseek-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Prover-V2</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 5: Evaluation on Putnam-200 [102], Pass@8. Agent-based multi-turn setup with Lean, Python, and Lean search tools. The highest score is marked in <strong>bold</strong>, and the second is <span><u>u</u>nderlined</span>.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Seed-1.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Prover</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 5: Evaluation on Putnam-200 [102], Pass@8. Agent-based multi-turn setup with Lean, Python, and Lean search tools. The highest score is marked in <strong>bold</strong>, and the second is <span><u>u</u>nderlined</span>.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Pro</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 5: Evaluation on Putnam-200 [102], Pass@8. Agent-based multi-turn setup with Lean, Python, and Lean search tools. The highest score is marked in <strong>bold</strong>, and the second is <span><u>u</u>nderlined</span>.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Seed2.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Lite</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 5: Evaluation on Putnam-200 [102], Pass@8. Agent-based multi-turn setup with Lean, Python, and Lean search tools. The highest score is marked in <strong>bold</strong>, and the second is <span><u>u</u>nderlined</span>.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Seed2.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Pro</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Putnam-200</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>&lt;</mo><annotation encoding="application/x-tex">&lt;</annotation></semantics></math>4.0</td>
<td style="text-align: center;">26.5</td>
<td style="text-align: center;">26.5</td>
<td style="text-align: center;"><span><u>3</u>0.5</span></td>
<td style="text-align: center;"><strong>35.5</strong></td>
</tr>
</tbody>
</table>

![](images/f2fa792df5f4ce17a40dda68317f0062ecde36b152d6c61225154ce8a22a6a9a.webp)

| **Model** | **Overall** | **Format** | **Conditional** | **Content** | **Phrasing** | **Tone** | **Emoji** | **Few-shot** | **Chinese** | **English** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Seed-1.8 | 72.89 | 45.33 | 81.25 | **90.48** | 75.00 | 61.29 | 92.14 | 55.78 | 77.67 | 62.05 |
| Seed2.0 Pro | **75.26** | **46.00** | **88.19** | 87.76 | **85.31** | **76.45** | **93.62** | **65.31** | **80.00** | **67.41** |

Table 7: Complex instruction following performance on in-house Chinese benchmark. Bold indicates the better result.

**Complex Instruction Following.** We run a fine-grained analysis using an in-house benchmark (see Table 6) tailored for Chinese-language production scenarios: 912 test cases across 17 weighted dimensions reflecting practical deployment importance.

As shown in Table 7, Seed2.0 Pro scores 75.26%, a +2.37% absolute gain over Seed1.8. The largest jumps come in tone control (+15.16%), phrasing adherence (+10.31%), and few-shot learning (+9.53%). In practice, this means more precise Chinese pragmatic effects—including subtle stylistic modes like tsundere-like affect and sarcastic or ironic (“yin-yang”) expression—and more reliable multi-constraint prompting. At the few-shot level, the model better infers structural and stylistic requirements implied by exemplars, including quantitative constraints such as paragraph counts or emoji quotas, and shows improved compliance with strict length limits in both Chinese and English.**Lite and Mini Variants.** Seed2.0 Lite and Seed2.0 Mini offer strong efficiency–quality trade-offs. Across a wide range of benchmarks, our small models hold their own against counterparts from OpenAI and Google. Seed2.0 Lite in particular posts strong math and reasoning numbers while maintaining solid instruction-following performance— well-suited for latency-sensitive and cost-constrained deployments.

## 4.2 Vision Task Evaluation

<table>
<caption>Table 8: Performance of Seed2.0 on public visual-language benchmarks compared to previous models. We report Pass@1 in these benchmarks. The best score for each benchmark is marked in <strong>bold</strong>, and the second best is <span><u>u</u>nderlined</span>. Results marked with an <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> are sourced from the technical report. </caption>
<thead>
<tr>
<th style="text-align: center;"><strong>Capability</strong></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"><strong>Seed1.8</strong></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;">Math</td>
<td style="text-align: left;">MathVista</td>
<td style="text-align: center;">80.6</td>
<td style="text-align: center;">83.1</td>
<td style="text-align: center;"><strong>89.8</strong></td>
<td style="text-align: center;">87.7</td>
<td style="text-align: center;">85.5</td>
<td style="text-align: center;"><span><u>8</u>9.0</span></td>
<td style="text-align: center;"><strong>89.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MathVision</td>
<td style="text-align: center;">74.3</td>
<td style="text-align: center;"><span><u>8</u>6.8</span></td>
<td style="text-align: center;">86.1</td>
<td style="text-align: center;">81.3</td>
<td style="text-align: center;">78.1</td>
<td style="text-align: center;">86.4</td>
<td style="text-align: center;"><strong>88.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">DynaMath</td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;"><span><u>7</u>0.1</span></td>
<td style="text-align: center;">63.3</td>
<td style="text-align: center;">61.5</td>
<td style="text-align: center;">58.9</td>
<td style="text-align: center;"><strong>70.5</strong></td>
<td style="text-align: center;">68.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MathKangaroo</td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;"><span><u>8</u>6.9</span></td>
<td style="text-align: center;">84.4*</td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;">79.8</td>
<td style="text-align: center;">86.3</td>
<td style="text-align: center;"><strong>90.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MathCanvas</td>
<td style="text-align: center;">52.9</td>
<td style="text-align: center;">55.3</td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">53.2</td>
<td style="text-align: center;"><span><u>6</u>1.1</span></td>
<td style="text-align: center;"><strong>61.9</strong></td>
</tr>
<tr>
<td style="text-align: center;">STEM</td>
<td style="text-align: left;">MMMU</td>
<td style="text-align: center;">81.6</td>
<td style="text-align: center;">83.7</td>
<td style="text-align: center;"><strong>87.0</strong></td>
<td style="text-align: center;">83.4</td>
<td style="text-align: center;">79.7</td>
<td style="text-align: center;">83.7</td>
<td style="text-align: center;"><span><u>8</u>5.4</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMU-Pro</td>
<td style="text-align: center;">70.8</td>
<td style="text-align: center;"><span><u>7</u>9.5*</span></td>
<td style="text-align: center;"><strong>81.0*</strong></td>
<td style="text-align: center;">73.2</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">76.0</td>
<td style="text-align: center;">78.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">EMMA</td>
<td style="text-align: center;">60.4</td>
<td style="text-align: center;"><span><u>6</u>9.4</span></td>
<td style="text-align: center;">66.5</td>
<td style="text-align: center;">60.9</td>
<td style="text-align: center;">57.0</td>
<td style="text-align: center;">65.5</td>
<td style="text-align: center;"><strong>72.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SFE</td>
<td style="text-align: center;"><span><u>5</u>5.8</span></td>
<td style="text-align: center;">50.1</td>
<td style="text-align: center;"><strong>61.9</strong></td>
<td style="text-align: center;">51.2</td>
<td style="text-align: center;">48.4</td>
<td style="text-align: center;">53.4</td>
<td style="text-align: center;">55.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HiPhO</td>
<td style="text-align: center;"><strong>81.8</strong></td>
<td style="text-align: center;">77.7</td>
<td style="text-align: center;"><span><u>7</u>9.1</span></td>
<td style="text-align: center;">58.3</td>
<td style="text-align: center;">55.8</td>
<td style="text-align: center;">72.5</td>
<td style="text-align: center;">74.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">XLRS-Bench (macro)</td>
<td style="text-align: center;">50.4</td>
<td style="text-align: center;">49.9</td>
<td style="text-align: center;">51.7</td>
<td style="text-align: center;">39.9</td>
<td style="text-align: center;">49.9</td>
<td style="text-align: center;"><span><u>5</u>3.7</span></td>
<td style="text-align: center;"><strong>54.6</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PhyX (openended)</td>
<td style="text-align: center;">61.3</td>
<td style="text-align: center;"><span><u>7</u>1.5</span></td>
<td style="text-align: center;">71.0</td>
<td style="text-align: center;">65.9</td>
<td style="text-align: center;">65.0</td>
<td style="text-align: center;">62.8</td>
<td style="text-align: center;"><strong>72.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 8: Performance of Seed2.0 on public visual-language benchmarks compared to previous models. We report Pass@1 in these benchmarks. The best score for each benchmark is marked in <strong>bold</strong>, and the second best is <span><u>u</u>nderlined</span>. Results marked with an <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> are sourced from the technical report. </caption>
<tbody>
<tr>
<td style="text-align: center;">Visual</td>
</tr>
<tr>
<td style="text-align: center;">Puzzles</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">LogicVista</td>
<td style="text-align: center;">68.9</td>
<td style="text-align: center;"><span><u>8</u>1.0</span></td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;">78.3</td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;">79.6</td>
<td style="text-align: center;"><strong>81.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">VPCT</td>
<td style="text-align: center;">29.0</td>
<td style="text-align: center;">56.0</td>
<td style="text-align: center;"><strong>90.0</strong></td>
<td style="text-align: center;">61.0</td>
<td style="text-align: center;">48.0</td>
<td style="text-align: center;">73.0</td>
<td style="text-align: center;"><span><u>7</u>6.0</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZeroBench (main)</td>
<td style="text-align: center;">4.0</td>
<td style="text-align: center;"><span><u>1</u>1.0</span></td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;"><span><u>1</u>1.0</span></td>
<td style="text-align: center;">7.0</td>
<td style="text-align: center;">8.0</td>
<td style="text-align: center;"><strong>12.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZeroBench (sub)</td>
<td style="text-align: center;">30.8</td>
<td style="text-align: center;">38.9</td>
<td style="text-align: center;"><span><u>4</u>2.2</span></td>
<td style="text-align: center;">37.7</td>
<td style="text-align: center;">36.2</td>
<td style="text-align: center;"><span><u>4</u>2.2</span></td>
<td style="text-align: center;"><strong>47.6</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ArcAGI1-Image</td>
<td style="text-align: center;">75.8</td>
<td style="text-align: center;"><strong>93.1</strong></td>
<td style="text-align: center;">69.4</td>
<td style="text-align: center;">31.4</td>
<td style="text-align: center;">29.8</td>
<td style="text-align: center;">80.9</td>
<td style="text-align: center;"><span><u>8</u>8.8</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ArcAGI2-Image</td>
<td style="text-align: center;">26.1</td>
<td style="text-align: center;"><strong>54.4</strong></td>
<td style="text-align: center;">21.5</td>
<td style="text-align: center;">1.3</td>
<td style="text-align: center;">1.5</td>
<td style="text-align: center;">28.3</td>
<td style="text-align: center;"><span><u>4</u>3.3</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">VisuLogic</td>
<td style="text-align: center;">27.6</td>
<td style="text-align: center;">37.0</td>
<td style="text-align: center;">39.0</td>
<td style="text-align: center;">35.8</td>
<td style="text-align: center;">40.4</td>
<td style="text-align: center;"><span><u>4</u>7.3</span></td>
<td style="text-align: center;"><strong>47.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 8: Performance of Seed2.0 on public visual-language benchmarks compared to previous models. We report Pass@1 in these benchmarks. The best score for each benchmark is marked in <strong>bold</strong>, and the second best is <span><u>u</u>nderlined</span>. Results marked with an <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> are sourced from the technical report. </caption>
<tbody>
<tr>
<td style="text-align: center;">Perception</td>
</tr>
<tr>
<td style="text-align: center;">&amp; Recognition</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">VLMsAreBiased</td>
<td style="text-align: center;">21.4</td>
<td style="text-align: center;">28.0</td>
<td style="text-align: center;">50.6*</td>
<td style="text-align: center;">62.0</td>
<td style="text-align: center;">58.4</td>
<td style="text-align: center;"><span><u>7</u>4.8</span></td>
<td style="text-align: center;"><strong>77.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">VLMsAreBlind</td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;">84.2</td>
<td style="text-align: center;"><span><u>9</u>7.5</span></td>
<td style="text-align: center;">93.0</td>
<td style="text-align: center;">93.1</td>
<td style="text-align: center;">97.0</td>
<td style="text-align: center;"><strong>98.6</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">VisFactor</td>
<td style="text-align: center;">24.5</td>
<td style="text-align: center;">33.6</td>
<td style="text-align: center;"><strong>45.8</strong></td>
<td style="text-align: center;">20.4</td>
<td style="text-align: center;">23.6</td>
<td style="text-align: center;">33.4</td>
<td style="text-align: center;"><span><u>3</u>6.8</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">RealWorldQA</td>
<td style="text-align: center;">75.9</td>
<td style="text-align: center;">82.1</td>
<td style="text-align: center;"><span><u>8</u>4.7</span></td>
<td style="text-align: center;">78.0</td>
<td style="text-align: center;">81.6</td>
<td style="text-align: center;">81.7</td>
<td style="text-align: center;"><strong>86.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">BabyVision</td>
<td style="text-align: center;">16.2</td>
<td style="text-align: center;">37.4</td>
<td style="text-align: center;">49.7*</td>
<td style="text-align: center;">30.2</td>
<td style="text-align: center;">38.7</td>
<td style="text-align: center;"><span><u>5</u>7.5</span></td>
<td style="text-align: center;"><strong>60.6</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 8: Performance of Seed2.0 on public visual-language benchmarks compared to previous models. We report Pass@1 in these benchmarks. The best score for each benchmark is marked in <strong>bold</strong>, and the second best is <span><u>u</u>nderlined</span>. Results marked with an <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> are sourced from the technical report. </caption>
<tbody>
<tr>
<td style="text-align: center;">General</td>
</tr>
<tr>
<td style="text-align: center;">VQA</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">SimpleVQA</td>
<td style="text-align: center;">57.9</td>
<td style="text-align: center;">54.1</td>
<td style="text-align: center;"><span><u>6</u>9.7</span></td>
<td style="text-align: center;">65.4</td>
<td style="text-align: center;">68.7</td>
<td style="text-align: center;">67.2</td>
<td style="text-align: center;"><strong>71.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HallusionBench</td>
<td style="text-align: center;">65.3</td>
<td style="text-align: center;">67.7</td>
<td style="text-align: center;"><strong>69.9</strong></td>
<td style="text-align: center;">63.9</td>
<td style="text-align: center;">65.1</td>
<td style="text-align: center;">66.0</td>
<td style="text-align: center;"><span><u>6</u>8.0</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MME-CC</td>
<td style="text-align: center;">25.2</td>
<td style="text-align: center;">44.4</td>
<td style="text-align: center;"><span><u>5</u>6.9</span></td>
<td style="text-align: center;">43.4</td>
<td style="text-align: center;">40.8</td>
<td style="text-align: center;">50.2</td>
<td style="text-align: center;"><strong>57.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMStar</td>
<td style="text-align: center;">73.9</td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;"><strong>83.1</strong></td>
<td style="text-align: center;">79.9</td>
<td style="text-align: center;">79.1</td>
<td style="text-align: center;">80.7</td>
<td style="text-align: center;"><span><u>8</u>3.0</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MUIRBench</td>
<td style="text-align: center;">78.9</td>
<td style="text-align: center;">77.4</td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;"><span><u>7</u>8.7</span></td>
<td style="text-align: center;">78.0</td>
<td style="text-align: center;">76.2</td>
<td style="text-align: center;"><strong>81.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MTVQA</td>
<td style="text-align: center;"><strong>53.1</strong></td>
<td style="text-align: center;">48.5</td>
<td style="text-align: center;">50.8</td>
<td style="text-align: center;">47.3</td>
<td style="text-align: center;">50.6</td>
<td style="text-align: center;"><span><u>5</u>1.1</span></td>
<td style="text-align: center;"><span><u>5</u>1.1</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WorldVQA</td>
<td style="text-align: center;">36.6</td>
<td style="text-align: center;">26.3</td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;">40.4</td>
<td style="text-align: center;"><span><u>4</u>7.6</span></td>
<td style="text-align: center;">44.0</td>
<td style="text-align: center;"><strong>49.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">VibeEval</td>
<td style="text-align: center;">70.3</td>
<td style="text-align: center;">73.1</td>
<td style="text-align: center;"><span><u>7</u>7.7</span></td>
<td style="text-align: center;">74.0</td>
<td style="text-align: center;">76.5</td>
<td style="text-align: center;">76.5</td>
<td style="text-align: center;"><strong>81.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ViVerBench</td>
<td style="text-align: center;">72.4</td>
<td style="text-align: center;">74.8</td>
<td style="text-align: center;"><span><u>7</u>5.9</span></td>
<td style="text-align: center;">74.6</td>
<td style="text-align: center;">73.9</td>
<td style="text-align: center;"><strong>80.0</strong></td>
<td style="text-align: center;"><span><u>7</u>5.9</span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 8: Performance of Seed2.0 on public visual-language benchmarks compared to previous models. We report Pass@1 in these benchmarks. The best score for each benchmark is marked in <strong>bold</strong>, and the second best is <span><u>u</u>nderlined</span>. Results marked with an <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> are sourced from the technical report. </caption>
<tbody>
<tr>
<td style="text-align: center;">Pointing &amp;</td>
</tr>
<tr>
<td style="text-align: center;">Counting</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">CountBench</td>
<td style="text-align: center;">90.3</td>
<td style="text-align: center;">91.2</td>
<td style="text-align: center;"><strong>97.3</strong></td>
<td style="text-align: center;">96.3</td>
<td style="text-align: center;">95.5</td>
<td style="text-align: center;"><span><u>9</u>7.1</span></td>
<td style="text-align: center;">95.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">FSC-147↓</td>
<td style="text-align: center;">20.9</td>
<td style="text-align: center;">21.1</td>
<td style="text-align: center;">12.1</td>
<td style="text-align: center;">13.6</td>
<td style="text-align: center;">17.3</td>
<td style="text-align: center;"><span><u>1</u>1.9</span></td>
<td style="text-align: center;"><strong>11.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Point-Bench</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>85.5*</strong></td>
<td style="text-align: center;">76.5</td>
<td style="text-align: center;">77.0</td>
<td style="text-align: center;">79.0</td>
<td style="text-align: center;"><span><u>8</u>1.4</span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 8: Performance of Seed2.0 on public visual-language benchmarks compared to previous models. We report Pass@1 in these benchmarks. The best score for each benchmark is marked in <strong>bold</strong>, and the second best is <span><u>u</u>nderlined</span>. Results marked with an <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> are sourced from the technical report. </caption>
<tbody>
<tr>
<td style="text-align: center;">2D &amp; 3D</td>
</tr>
<tr>
<td style="text-align: center;">Spatial</td>
</tr>
<tr>
<td style="text-align: center;">Understanding</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BLINK</td>
<td style="text-align: center;">68.1</td>
<td style="text-align: center;">70.3</td>
<td style="text-align: center;"><span><u>7</u>7.1</span></td>
<td style="text-align: center;">74.3</td>
<td style="text-align: center;">73.4</td>
<td style="text-align: center;">75.6</td>
<td style="text-align: center;"><strong>79.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMSIBench (circular)</td>
<td style="text-align: center;">20.2</td>
<td style="text-align: center;">26.1</td>
<td style="text-align: center;">25.4</td>
<td style="text-align: center;">25.8</td>
<td style="text-align: center;">19.7</td>
<td style="text-align: center;"><span><u>2</u>8.3</span></td>
<td style="text-align: center;"><strong>32.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">TreeBench</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;">62.7</td>
<td style="text-align: center;">58.5</td>
<td style="text-align: center;">57.3</td>
<td style="text-align: center;"><span><u>6</u>4.2</span></td>
<td style="text-align: center;"><strong>64.7</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">RefSpatialBench</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">25.5</td>
<td style="text-align: center;">65.5*</td>
<td style="text-align: center;">56.3</td>
<td style="text-align: center;">55.6</td>
<td style="text-align: center;"><span><u>6</u>6.4</span></td>
<td style="text-align: center;"><strong>72.6</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">DA-2K</td>
<td style="text-align: center;">70.3</td>
<td style="text-align: center;">78.9</td>
<td style="text-align: center;">82.1</td>
<td style="text-align: center;"><span><u>9</u>0.7</span></td>
<td style="text-align: center;">86.4</td>
<td style="text-align: center;">90.3</td>
<td style="text-align: center;"><strong>92.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">All-Angles</td>
<td style="text-align: center;">63.1</td>
<td style="text-align: center;">71.5</td>
<td style="text-align: center;"><strong>73.5</strong></td>
<td style="text-align: center;">61.6</td>
<td style="text-align: center;">61.3</td>
<td style="text-align: center;">65.2</td>
<td style="text-align: center;"><span><u>7</u>2.1</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ERQA</td>
<td style="text-align: center;">48.3</td>
<td style="text-align: center;">59.8</td>
<td style="text-align: center;"><strong>70.5*</strong></td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;">56.3</td>
<td style="text-align: center;">65.8</td>
<td style="text-align: center;"><span><u>6</u>8.5</span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 8: Performance of Seed2.0 on public visual-language benchmarks compared to previous models. We report Pass@1 in these benchmarks. The best score for each benchmark is marked in <strong>bold</strong>, and the second best is <span><u>u</u>nderlined</span>. Results marked with an <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> are sourced from the technical report. </caption>
<tbody>
<tr>
<td style="text-align: center;">Document</td>
</tr>
<tr>
<td style="text-align: center;">&amp; Chart</td>
</tr>
<tr>
<td style="text-align: center;">Understanding</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">ChartQAPro</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">67.6</td>
<td style="text-align: center;">69.0</td>
<td style="text-align: center;">63.0</td>
<td style="text-align: center;">65.2</td>
<td style="text-align: center;"><span><u>7</u>0.3</span></td>
<td style="text-align: center;"><strong>71.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">OCRBenchv2</td>
<td style="text-align: center;">55.5</td>
<td style="text-align: center;">55.6</td>
<td style="text-align: center;"><strong>63.3</strong></td>
<td style="text-align: center;">52.6</td>
<td style="text-align: center;">58.5</td>
<td style="text-align: center;">62.4</td>
<td style="text-align: center;"><span><u>6</u>2.5</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">OmniDocBench 1.5 ↓</td>
<td style="text-align: center;">0.153</td>
<td style="text-align: center;">0.143*</td>
<td style="text-align: center;">0.115*</td>
<td style="text-align: center;">0.106</td>
<td style="text-align: center;">0.110</td>
<td style="text-align: center;"><span><u>0</u>.102</span></td>
<td style="text-align: center;"><strong>0.099</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CharXiv-DQ</td>
<td style="text-align: center;">92.7</td>
<td style="text-align: center;"><span><u>9</u>3.8</span></td>
<td style="text-align: center;"><strong>94.4</strong></td>
<td style="text-align: center;">88.0</td>
<td style="text-align: center;">91.9</td>
<td style="text-align: center;">93.3</td>
<td style="text-align: center;">93.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CharXiv-RQ</td>
<td style="text-align: center;">65.5</td>
<td style="text-align: center;"><strong>82.1*</strong></td>
<td style="text-align: center;"><span><u>8</u>1.4*</span></td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">70.8</td>
<td style="text-align: center;">79.9</td>
<td style="text-align: center;">80.5</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 8: Performance of Seed2.0 on public visual-language benchmarks compared to previous models. We report Pass@1 in these benchmarks. The best score for each benchmark is marked in <strong>bold</strong>, and the second best is <span><u>u</u>nderlined</span>. Results marked with an <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> are sourced from the technical report. </caption>
<tbody>
<tr>
<td style="text-align: center;">LongContext</td>
</tr>
<tr>
<td style="text-align: center;">Understanding</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">DUDE</td>
<td style="text-align: center;">55.6</td>
<td style="text-align: center;">68.2</td>
<td style="text-align: center;">70.1</td>
<td style="text-align: center;">69.4</td>
<td style="text-align: center;">68.9</td>
<td style="text-align: center;"><span><u>7</u>2.1</span></td>
<td style="text-align: center;"><strong>72.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMLongBench</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><span><u>7</u>3.6</span></td>
<td style="text-align: center;">72.4</td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">70.8</td>
<td style="text-align: center;"><strong>74.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LongDocURL</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">72.0</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;">71.3</td>
<td style="text-align: center;"><strong>75.1</strong></td>
<td style="text-align: center;"><span><u>7</u>4.7</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMLongBench-Doc</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><span><u>5</u>9.5</span></td>
<td style="text-align: center;">57.0</td>
<td style="text-align: center;">48.9</td>
<td style="text-align: center;">55.1</td>
<td style="text-align: center;"><strong>61.4</strong></td>
</tr>
</tbody>
</table>

We evaluate the performance of Seed2.0 (including Pro, Lite, and Mini variants) on a comprehensive suite of public visual-language benchmarks, comparing it against its predecessor Seed1.8 and several state-of-the-art models such as Gemini-3-Pro, GPT-5.2, and Claude-Opus-4.5. The evaluation covers a broad spectrum of capabilities, ranging from mathematical and STEM reasoning to visual puzzles, spatial understanding, and long-context document processing. Table 8 presents the detailed results, where Seed2.0 Pro demonstrates superior performance, achieving the highest scores across the majority of benchmarks.**Math and STEM Reasoning.** In mathematical reasoning, Seed2.0 Pro demonstrates exceptional capability, achieving state-of-the-art results on MathVision (88.8), MathKangaroo (90.5), and MathCanvas (61.9), while tying for the top score on MathVista (89.8). Notably, Seed2.0 Lite also excels, securing the top spot on DynaMath (70.5). In STEM tasks, Seed2.0 Pro leads in EMMA (72.0), XLRS-Bench (54.6), and PhyX (72.1). On the remaining benchmarks, Seed2.0 Pro also delivers transformative gains compared to Seed1.8: scores on HiPhO and MMMU-Pro improved by 15.8 and 5.0, respectively, rapidly narrowed the gap with best methods.**Visual Puzzles and Logic.** Seed2.0 Pro exhibits significant advancements in logical reasoning and visual puzzle solving. It achieves the highest scores on LogicVista (81.4) and ZeroBench (Main 12.0, Sub 47.6), demonstrating robust problem-solving abilities. On the challenging VisuLogic benchmark, Seed2.0 Pro scores 47.4, outperforming all counterparts by a notable margin. Although GPT-5.2 leads on ArcAGI-Image, Seed2.0 Pro secures a competitive second place (88.8 on ArcAGI1 and 43.3 on ArcAGI2), showing substantial improvement over Seed-1.8.**Perception and General VQA.** For perception and recognition, Seed2.0 Pro demonstrates exceptional capabilities. It achieves SOTA results on VLMsAreBiased (77.4), VLMsAreBlind (98.6), and BabyVision (60.6) . In general VQA benchmarks, Seed2.0 Pro leads in SimpleVQA (71.4), MUIRBench (81.8), and VibeEval (81.4). Seed2.0 Pro consistently outperforms Seed1.8 across all general VQA tasks, highlighting its refined visual understanding.

**Spatial Understanding and Counting.** Seed2.0 Pro excels in spatial understanding and fine-grained localization. It sets new state-of-the-arts on DA-2K (92.3), RefSpatialBench (72.6), and BLINK (79.5), surpassing the strong baseline of Gemini-3-Pro. In counting tasks, Seed2.0 Pro achieves best performance on FSC-147 with a mean absolute error of 11.3 (lower is better), significantly improving upon Seed1.8 and competitor models.**Document and Long-Context Understanding.** A standout feature of Seed2.0 Pro is its dominance in long-context understanding. It achieves SOTA scores on DUDE (72.4), MMLongBench (74.8), and MMLongBench-Doc (61.4). In document and chart understanding, Seed2.0 Pro also leads on ChartQAPro (71.2) and OmniDocBench 1.5, proving its efficacy in processing complex, information-dense visual inputs.

In summary, Seed2.0 Pro delivers state-of-the-art performance across a diverse array of visual-language tasks, particularly excelling in mathematics reasoning, perception proficiency, spatial reasoning, and long-context understanding, while Seed2.0 Lite and Mini offer competitive efficiency-focused alternatives.

<table>
<caption>Table 9: Performance of Seed2.0 on public video understanding benchmarks compared to previous models. The highest score in each benchmark is marked in bold, and the second is underlined. For benchmarks marked with a <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>‡</mi><annotation encoding="application/x-tex">\ddagger</annotation></semantics></math>, we include subtitles for evaluation. Results marked with an <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> are sourced from the technical report. </caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Capability</strong></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: center;"><strong>Human</strong></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"><strong>Seed1.8</strong></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Knowledge</td>
<td style="text-align: left;">VideoMMMU [106]</td>
<td style="text-align: center;">74.4</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">82.7</td>
<td style="text-align: center;">80.6</td>
<td style="text-align: center;">84.1</td>
<td style="text-align: center;">86.9</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMVU [21]</td>
<td style="text-align: center;">49.7</td>
<td style="text-align: center;">76.3</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">73.1</td>
<td style="text-align: center;">69.0</td>
<td style="text-align: center;">75.0</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">VideoSimpleQA [108]</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">67.8</td>
<td style="text-align: center;">67.7</td>
<td style="text-align: center;">66.6</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Reasoning</td>
<td style="text-align: left;">VideoReasonBench [107]</td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;">59.5</td>
<td style="text-align: center;">61.2</td>
<td style="text-align: center;">52.8</td>
<td style="text-align: center;">40.5</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Morse-500 [22]</td>
<td style="text-align: center;">55.4</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">32.4</td>
<td style="text-align: center;">29.2</td>
<td style="text-align: center;">32.2</td>
<td style="text-align: center;">32.2</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">VideoHolmes<span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math></span> [27]</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><span>64.2</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>65.5</span></td>
<td style="text-align: center;">58.6</td>
<td style="text-align: center;">63.8</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Minerva<span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math></span> [71]</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">64.4</td>
<td style="text-align: center;">62.4</td>
<td style="text-align: center;">54.7</td>
<td style="text-align: center;">63.8</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 9: Performance of Seed2.0 on public video understanding benchmarks compared to previous models. The highest score in each benchmark is marked in bold, and the second is underlined. For benchmarks marked with a <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>‡</mi><annotation encoding="application/x-tex">\ddagger</annotation></semantics></math>, we include subtitles for evaluation. Results marked with an <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> are sourced from the technical report. </caption>
<tbody>
<tr>
<td style="text-align: center;">Motion</td>
</tr>
<tr>
<td style="text-align: center;">&amp;</td>
</tr>
<tr>
<td style="text-align: center;">Perception</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">TVBench [103]</td>
<td style="text-align: center;">94.8</td>
<td style="text-align: center;"><span>71.1</span></td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">70.5</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">ContPhy [19]</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><span>58.0</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">54.9</td>
<td style="text-align: center;">55.9</td>
<td style="text-align: center;">56.1</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">TempCompass [25]</td>
<td style="text-align: center;">97.3</td>
<td style="text-align: center;"><span>88.0</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>86.9</span></td>
<td style="text-align: center;">83.7</td>
<td style="text-align: center;">87.0</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">EgoTempo [46]</td>
<td style="text-align: center;">63.2</td>
<td style="text-align: center;"><span>65.4</span></td>
<td style="text-align: center;">58.4</td>
<td style="text-align: center;"><span>67.0</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">61.8</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MotionBench [72]</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><span>70.3</span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math></td>
<td style="text-align: center;">68.9</td>
<td style="text-align: center;"><span>70.6</span></td>
<td style="text-align: center;">64.4</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">TOMATO [24]</td>
<td style="text-align: center;">95.2</td>
<td style="text-align: center;"><span>59.6</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">47.4</td>
<td style="text-align: center;">57.3</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>+</mi><annotation encoding="application/x-tex">+</annotation></semantics></math> <em>Thinking with Tracking</em></td>
<td style="text-align: center;">95.2</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">61.0</td>
<td style="text-align: center;">51.3</td>
<td style="text-align: center;"><span>59.2</span></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Long Video</td>
<td style="text-align: left;">VideoMME<span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math></span> [105]</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math></td>
<td style="text-align: center;">85.2</td>
<td style="text-align: center;"><span>87.8</span></td>
<td style="text-align: center;">81.2</td>
<td style="text-align: center;">87.7</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">CGBench [17]</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">62.4</td>
<td style="text-align: center;">59.2</td>
<td style="text-align: center;">59.3</td>
<td style="text-align: center;">65.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">LongVideoBench [62]</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">74.8</td>
<td style="text-align: center;">77.3</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">VideoEval-Pro [26]</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">45.9</td>
<td style="text-align: center;">43.7</td>
<td style="text-align: center;">44.3</td>
<td style="text-align: center;">48.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">LVBench [65]</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">66.6</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Multi Video</td>
<td style="text-align: left;">CrossVid [39]</td>
<td style="text-align: center;">89.2</td>
<td style="text-align: center;">53.0</td>
<td style="text-align: center;">48.7</td>
<td style="text-align: center;">57.3</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">57.7</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Streaming</td>
<td style="text-align: left;">OVBench [76]</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><span>62.7</span></td>
<td style="text-align: center;"><span>59.2</span></td>
<td style="text-align: center;"><span>65.1</span></td>
<td style="text-align: center;">60.1</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">LiveSports-3K [61]</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;"><span>71.5</span></td>
<td style="text-align: center;"><span>77.5</span></td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">OVOBench [77]</td>
<td style="text-align: center;">92.8</td>
<td style="text-align: center;">70.1</td>
<td style="text-align: center;"><span>68.7</span></td>
<td style="text-align: center;"><span>72.6</span></td>
<td style="text-align: center;">70.4</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">ODVBench [73]</td>
<td style="text-align: center;">91.4</td>
<td style="text-align: center;">63.6</td>
<td style="text-align: center;"><span>56.7</span></td>
<td style="text-align: center;"><span>63.5</span></td>
<td style="text-align: center;"><span>65.1</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">ViSpeak [109]</td>
<td style="text-align: center;">96.0</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">79.0</td>
<td style="text-align: center;">77.5</td>
<td style="text-align: center;"><span>84.0</span></td>
<td style="text-align: center;"><span>78.5</span></td>
</tr>
</tbody>
</table>

| **Benchmark**  |              |      |      |     |      |     |
|:---------------|:-------------|:----:|:----:|:---:|:----:|:---:|
| CGBench \[17\] | 1624 seconds | 65.5 | 62.4 |     | 65.0 |     |
| LVBench \[65\] | 4104 seconds |  \-  | 73.0 |     | 76.4 |     |
| ZeroVideo      | 1672 seconds | 14.3 | 6.9  |     | 14.5 |     |

Table 10: Performance of Seed2.0 with video tool-use on long-form video understanding and reasoning. We compare the performance of Seed2.0 when using the VideoCut tool across different benchmarks.

## 4.3 Video Task Evaluation

We conduct a comprehensive evaluation of the Seed2.0 family (including Seed2.0 Mini, Seed2.0 Lite, and Seed2.0 Pro) across multiple dimensions of video capabilities, including knowledge, reasoning, perception, motion understanding, as well as long-term, multi-video, and streaming video analysis.

As shown in Table 9, Seed2.0 pushes the performance frontier for video understanding and delivers state-of-the-art results on multiple benchmarks, with exceptional performance in motion perception, reasoning, and streaming video understanding.**Video Knowledge.** In terms of knowledge, Seed2.0 achieves leading performance on the multidisciplinary benchmark MMVU \[21\], and delivers results comparable to Gemini-3-Pro on VideoMMMU \[106\] and VideoSimpleQA \[108\], representing a substantial improvement over the previously released Seed1.8 \[90\]. In addition, it is worth noting that our lightweight model, Seed2.0 Mini, also performs strongly.**Video Reasoning.** In video reasoning, Seed2.0 Pro continues to push the performance frontier. On VideoReasonBench \[107\], Seed2.0 surpasses human performance, with particularly strong results in visual state tracking, widely regarded as one of the most fundamental capabilities underlying video reasoning.

On Morse-500 \[22\], a highly challenging reasoning benchmark covering video abstract reasoning, physical reasoning, and planning reasoning, Seed2.0 further achieves a new state of the art, reaching 37.4% accuracy. Despite this progress, a substantial gap to human-level performance remains, and future iterations of the model will continue to close this gap.

**Video Perception and Motion Understanding.**

Foundational video perception is critical to video understanding and reasoning. Among these perceptual competencies, motion understanding is particularly crucial for modeling temporal state transitions and tracking dynamic changes over time. Seed2.0 further strengthens its motion perception and understanding capabilities. As summarized in Table 9, Seed2.0 Pro attains state-of-the-art performance on the majority of benchmarks and substantially outperforms Seed1.8 and Gemini-3-Pro across several evaluations.

For TOMATO \[24\], we explore a **Thinking with Tracking** strategy in which we prompt to encourage the model to explicitly output per-frame bounding boxes for the moving target during reasoning, and then identifies the motion type based on the target’s trajectory. This strategy is effective for both the Gemini and Seed models, and yields meaningful gains on TOMATO. Nevertheless, performance on TOMATO and TVBench suggests that a considerable gap to human-level proficiency remains. We will continue to advance motion perception in subsequent iterations to further narrow this gap.

<table>
<caption>Table 11: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined. Some scores differ greatly from the evaluation results in the tech reports by other organizations. The scores in parentheses represent the results under the aligned settings then.</caption>
<thead>
<tr>
<th style="text-align: center;"><strong>Capability</strong></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: center;"><table>
<caption>Table 11: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined. Some scores differ greatly from the evaluation results in the tech reports by other organizations. The scores in parentheses represent the results under the aligned settings then.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-5.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>High</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 11: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined. Some scores differ greatly from the evaluation results in the tech reports by other organizations. The scores in parentheses represent the results under the aligned settings then.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Claude-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Sonnet-4.5</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 11: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined. Some scores differ greatly from the evaluation results in the tech reports by other organizations. The scores in parentheses represent the results under the aligned settings then.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Claude-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Opus-4.5</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 11: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined. Some scores differ greatly from the evaluation results in the tech reports by other organizations. The scores in parentheses represent the results under the aligned settings then.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>pro High</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 11: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined. Some scores differ greatly from the evaluation results in the tech reports by other organizations. The scores in parentheses represent the results under the aligned settings then.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Seed2.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Pro</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 11: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined. Some scores differ greatly from the evaluation results in the tech reports by other organizations. The scores in parentheses represent the results under the aligned settings then.</caption>
<tbody>
<tr>
<td style="text-align: left;">Coding</td>
</tr>
<tr>
<td style="text-align: left;">Agent</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Terminal Bench 2.0</td>
<td style="text-align: center;"><strong>62.4</strong></td>
<td style="text-align: center;">45.2</td>
<td style="text-align: center;"><span><u>6</u>0.2</span></td>
<td style="text-align: center;">56.9</td>
<td style="text-align: center;">55.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SWE-Lancer</td>
<td style="text-align: center;">48.9</td>
<td style="text-align: center;">45.7</td>
<td style="text-align: center;"><strong>56.1</strong></td>
<td style="text-align: center;">44.3</td>
<td style="text-align: center;"><span><u>4</u>9.4</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SWE Bench Verified</td>
<td style="text-align: center;"><span><u>8</u>0.0</span></td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;"><strong>80.9</strong></td>
<td style="text-align: center;">76.2</td>
<td style="text-align: center;">76.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Multi-SWE-Bench</td>
<td style="text-align: center;">47.7</td>
<td style="text-align: center;">47.7</td>
<td style="text-align: center;"><strong>52.8</strong></td>
<td style="text-align: center;"><span><u>5</u>0.2</span></td>
<td style="text-align: center;">45.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SWE-Bench Pro</td>
<td style="text-align: center;"><strong>55.6</strong></td>
<td style="text-align: center;">48.4</td>
<td style="text-align: center;"><span><u>5</u>5.4</span></td>
<td style="text-align: center;">49.7</td>
<td style="text-align: center;">46.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SWE Multilingual</td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">64.1</td>
<td style="text-align: center;"><strong>74.0</strong></td>
<td style="text-align: center;"><span><u>7</u>2.7</span></td>
<td style="text-align: center;">71.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Scicode</td>
<td style="text-align: center;">49.7</td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;"><span><u>5</u>2.8</span></td>
<td style="text-align: center;"><strong>57.7</strong></td>
<td style="text-align: center;">48.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SWE-Evo</td>
<td style="text-align: center;">12.5</td>
<td style="text-align: center;"><span><u>1</u>6.7</span></td>
<td style="text-align: center;"><strong>27.1</strong></td>
<td style="text-align: center;">8.9</td>
<td style="text-align: center;">8.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Aider Polyglot</td>
<td style="text-align: center;">91.1</td>
<td style="text-align: center;">82.2</td>
<td style="text-align: center;"><span><u>9</u>2.4</span></td>
<td style="text-align: center;"><strong>94.2</strong></td>
<td style="text-align: center;">80.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ArtifactsBench</td>
<td style="text-align: center;"><strong>71.1</strong></td>
<td style="text-align: center;">59.1</td>
<td style="text-align: center;"><span><u>6</u>8.5</span></td>
<td style="text-align: center;">58.4</td>
<td style="text-align: center;">66.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CodeSimpleQA</td>
<td style="text-align: center;"><span><u>6</u>2.3</span></td>
<td style="text-align: center;">59.6</td>
<td style="text-align: center;"><strong>63.0</strong></td>
<td style="text-align: center;">54.7</td>
<td style="text-align: center;">58.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SpreadsheetBench Verified</td>
<td style="text-align: center;">69.9</td>
<td style="text-align: center;">75.9</td>
<td style="text-align: center;"><span><u>7</u>8.6</span></td>
<td style="text-align: center;">70.8</td>
<td style="text-align: center;"><strong>79.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 11: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined. Some scores differ greatly from the evaluation results in the tech reports by other organizations. The scores in parentheses represent the results under the aligned settings then.</caption>
<tbody>
<tr>
<td style="text-align: left;">Search</td>
</tr>
<tr>
<td style="text-align: left;">Agent</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BrowseComp</td>
<td style="text-align: center;"><strong>77.9 (65.3)</strong></td>
<td style="text-align: center;">43.9 (29.5)</td>
<td style="text-align: center;">67.8 (57.2)</td>
<td style="text-align: center;">59.2</td>
<td style="text-align: center;"><span><u>7</u>7.3</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">BrowseComp-zh</td>
<td style="text-align: center;"><span><u>7</u>6.1</span></td>
<td style="text-align: center;">42.4</td>
<td style="text-align: center;">62.4</td>
<td style="text-align: center;">66.8</td>
<td style="text-align: center;"><strong>82.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HLE-text</td>
<td style="text-align: center;">45.5</td>
<td style="text-align: center;">32.0</td>
<td style="text-align: center;">43.2</td>
<td style="text-align: center;"><span><u>4</u>6.9</span></td>
<td style="text-align: center;"><strong>54.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HLE-Verified</td>
<td style="text-align: center;"><span><u>6</u>8.5</span></td>
<td style="text-align: center;">37.6</td>
<td style="text-align: center;">56.6</td>
<td style="text-align: center;">67.5</td>
<td style="text-align: center;"><strong>73.6</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WideSearch</td>
<td style="text-align: center;"><strong>76.8</strong></td>
<td style="text-align: center;">65.1</td>
<td style="text-align: center;"><span><u>7</u>6.2 (71.7)</span></td>
<td style="text-align: center;">67.3</td>
<td style="text-align: center;">74.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">FinSearchComp</td>
<td style="text-align: center;"><strong>73.8</strong></td>
<td style="text-align: center;">58.6</td>
<td style="text-align: center;">66.2</td>
<td style="text-align: center;">52.7</td>
<td style="text-align: center;"><span><u>7</u>0.2</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">DeepSearchQA</td>
<td style="text-align: center;">71.3 (66.4)</td>
<td style="text-align: center;">36.3</td>
<td style="text-align: center;"><span><u>7</u>6.1 (41.6)</span></td>
<td style="text-align: center;">63.9</td>
<td style="text-align: center;"><strong>77.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Seal-0</td>
<td style="text-align: center;"><span><u>5</u>1.4</span></td>
<td style="text-align: center;"><strong>53.4</strong></td>
<td style="text-align: center;">47.7</td>
<td style="text-align: center;">45.5</td>
<td style="text-align: center;">49.5</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 11: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined. Some scores differ greatly from the evaluation results in the tech reports by other organizations. The scores in parentheses represent the results under the aligned settings then.</caption>
<tbody>
<tr>
<td style="text-align: left;">Tool Use</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi>τ</mi><mn>2</mn></msup><annotation encoding="application/x-tex">\tau^2</annotation></semantics></math>-Bench (retail)</td>
<td style="text-align: center;">82</td>
<td style="text-align: center;">86.2</td>
<td style="text-align: center;"><span><u>88.9</u></span></td>
<td style="text-align: center;">85.3</td>
<td style="text-align: center;"><strong>90.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi>τ</mi><mn>2</mn></msup><annotation encoding="application/x-tex">\tau^2</annotation></semantics></math>-Bench (telecom)</td>
<td style="text-align: center;"><strong>98.7</strong></td>
<td style="text-align: center;">98.0</td>
<td style="text-align: center;"><span><u>9</u>8.2</span></td>
<td style="text-align: center;">98.0</td>
<td style="text-align: center;">94.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MCP-Mark</td>
<td style="text-align: center;"><strong>57.5</strong></td>
<td style="text-align: center;">32.1</td>
<td style="text-align: center;">42.3</td>
<td style="text-align: center;">53.9</td>
<td style="text-align: center;"><span><u>5</u>4.7</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">BFCL-v4</td>
<td style="text-align: center;">65.9</td>
<td style="text-align: center;">72.9</td>
<td style="text-align: center;"><strong>76.5</strong></td>
<td style="text-align: center;">71.0</td>
<td style="text-align: center;"><span><u>7</u>3.4</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">VitaBench</td>
<td style="text-align: center;">41.8</td>
<td style="text-align: center;">40.8</td>
<td style="text-align: center;"><strong>55.3</strong></td>
<td style="text-align: center;"><span><u>4</u>8.8</span></td>
<td style="text-align: center;">47.0</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 11: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined. Some scores differ greatly from the evaluation results in the tech reports by other organizations. The scores in parentheses represent the results under the aligned settings then.</caption>
<tbody>
<tr>
<td style="text-align: left;">Deep</td>
</tr>
<tr>
<td style="text-align: left;">Research</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">DeepConsult</td>
<td style="text-align: center;">54.3</td>
<td style="text-align: center;">55.8</td>
<td style="text-align: center;"><span><u>6</u>1.0</span></td>
<td style="text-align: center;">48.0</td>
<td style="text-align: center;"><strong>61.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">DeepResearchBench</td>
<td style="text-align: center;"><span><u>5</u>2.2</span></td>
<td style="text-align: center;">47.2</td>
<td style="text-align: center;">50.6</td>
<td style="text-align: center;">49.6</td>
<td style="text-align: center;"><strong>53.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ResearchRubrics</td>
<td style="text-align: center;">42.3</td>
<td style="text-align: center;">38.6</td>
<td style="text-align: center;"><span><u>4</u>5.0</span></td>
<td style="text-align: center;">37.7</td>
<td style="text-align: center;"><strong>50.7</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 11: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined. Some scores differ greatly from the evaluation results in the tech reports by other organizations. The scores in parentheses represent the results under the aligned settings then.</caption>
<tbody>
<tr>
<td style="text-align: left;">Vision</td>
</tr>
<tr>
<td style="text-align: left;">Agent</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Minedojo-Verified</td>
<td style="text-align: center;">18.3</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><span><u>2</u>3.3</span></td>
<td style="text-align: center;"><strong>49.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MM-BrowseComp</td>
<td style="text-align: center;"><span><u>2</u>6.3</span></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">25.0</td>
<td style="text-align: center;"><strong>48.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HLE-VL</td>
<td style="text-align: center;">31.0</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><span><u>3</u>6.0</span></td>
<td style="text-align: center;"><strong>39.2</strong></td>
</tr>
</tbody>
</table>

Using Terminus2.

**Long Video Understanding.** For long-video understanding, Seed2.0 Pro achieves a breakthrough performance of 89.5 on VideoMME \[105\]. Seed2.0 also delivers strong results on LVBench and LongVideoBench, showing substantial improvements over Seed1.8 across these benchmarks. In addition, the entire Seed2.0 model family is equipped with VideoCut tool-use capabilities by default to improve long video reasoning.

**Multiple Video Understanding.** Multi-video understanding requires models to identify and integrate critical evidence across multiple video contexts, and is a core capability for real-world applications as well as video agents. On CrossVid \[39\], a benchmark for multi-video understanding, Seed2.0 Pro achieves a new state-of-the-art score of 60.3. Looking ahead, we will prioritize further improvements in multi-video understanding, with an emphasis on strengthening cross-context reasoning.

**Streaming.** Moving beyond static analysis, streaming video understanding and interactive reasoning enable systems to comprehend and respond to visual inputs in real-time, providing key capabilities for interactive products (*e.g.*, Doubao video calling). Across multiple benchmarks, Seed2.0 Pro delivers further improvements, while Seed2.0 Lite surpasses Gemini-3-Pro/Flash in several evaluations with high efficiency.

**Video Tool-Use: VideoCut.** Seed2.0 also further enhances video tool-use capability, *i.e.*, VideoCut. When processing long videos or tasks that require high-frame-rate perception, it can adopt VideoCut to replay relevant segments at a higher FPS, which is an intuitive and effective mechanism for video understanding and reasoning. As shown in Table 10, we evaluate the performance of enabling VideoCut for Seed2.0 Pro. With VideoCut, Seed2.0 Pro further raises the ceiling of long-video understanding, yielding substantial improvements on CGBench, LVBench, and the challenging ZeroVideo, which consists of challenging, real-world video reasoning scenarios, including fine-grained high-frame-rate motion perception and long-form, multi-hop reasoning over extended videos.

## 4.4 Fundamental Agentic Capacity

<table>
<caption>Table 12: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<thead>
<tr>
<th style="text-align: center;"><strong>Capability</strong></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: center;"><table>
<caption>Table 12: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>mini High</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 12: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Flash High</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 12: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Seed2.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Lite</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 12: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Coding</td>
</tr>
<tr>
<td style="text-align: left;">Agent</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Terminal Bench 2.0</td>
<td style="text-align: center;">36.9</td>
<td style="text-align: center;"><strong>60.0</strong></td>
<td style="text-align: center;"><span><u>4</u>5.0</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SWE-Lancer</td>
<td style="text-align: center;">43.1</td>
<td style="text-align: center;"><strong>51.7</strong></td>
<td style="text-align: center;"><span><u>4</u>7.1</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SWE Bench Verified</td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;"><strong>78.0</strong></td>
<td style="text-align: center;"><span><u>7</u>3.5</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Multi-SWE-Bench</td>
<td style="text-align: center;"><span><u>4</u>9.3</span></td>
<td style="text-align: center;"><strong>59.0</strong></td>
<td style="text-align: center;">41.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SWE-Bench Pro</td>
<td style="text-align: center;"><strong>51.7</strong></td>
<td style="text-align: center;">46.7</td>
<td style="text-align: center;"><span><u>4</u>6.0</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SWE Multilingual</td>
<td style="text-align: center;">63.8</td>
<td style="text-align: center;"><strong>71.1</strong></td>
<td style="text-align: center;"><span><u>6</u>4.4</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Scicode</td>
<td style="text-align: center;">40.2</td>
<td style="text-align: center;"><strong>55.0</strong></td>
<td style="text-align: center;"><span><u>5</u>2.4</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SWE-Evo</td>
<td style="text-align: center;">10.4</td>
<td style="text-align: center;"><strong>12.8</strong></td>
<td style="text-align: center;"><span><u>1</u>0.6</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Aider Polyglot</td>
<td style="text-align: center;"><span><u>7</u>9.1</span></td>
<td style="text-align: center;"><strong>92.0</strong></td>
<td style="text-align: center;">76.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ArtifactsBench</td>
<td style="text-align: center;"><strong>68.9</strong></td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;"><span><u>6</u>2.6</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CodeSimpleQA</td>
<td style="text-align: center;"><strong>57.6</strong></td>
<td style="text-align: center;"><span><u>5</u>3.7</span></td>
<td style="text-align: center;">53.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SpreadsheetBench Verified</td>
<td style="text-align: center;">58.1</td>
<td style="text-align: center;"><span><u>6</u>5.7</span></td>
<td style="text-align: center;"><strong>82.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 12: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Search</td>
</tr>
<tr>
<td style="text-align: left;">Agent</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BrowseComp</td>
<td style="text-align: center;"><span><u>4</u>8.1</span></td>
<td style="text-align: center;">41.5</td>
<td style="text-align: center;"><strong>72.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">BrowseComp-zh</td>
<td style="text-align: center;">49.5</td>
<td style="text-align: center;"><span><u>6</u>3.0</span></td>
<td style="text-align: center;"><strong>82.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HLE-text</td>
<td style="text-align: center;">35.8</td>
<td style="text-align: center;"><span><u>4</u>7.6</span></td>
<td style="text-align: center;"><strong>49.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HLE-Verified</td>
<td style="text-align: center;">56.4</td>
<td style="text-align: center;"><strong>71.8</strong></td>
<td style="text-align: center;"><span><u>7</u>0.7</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WideSearch</td>
<td style="text-align: center;">37.7</td>
<td style="text-align: center;"><span><u>6</u>4.0</span></td>
<td style="text-align: center;"><strong>74.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">FinSearchComp</td>
<td style="text-align: center;">38.1</td>
<td style="text-align: center;"><span><u>5</u>4.8</span></td>
<td style="text-align: center;"><strong>65.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">DeepSearchQA</td>
<td style="text-align: center;">16.7</td>
<td style="text-align: center;"><span><u>5</u>4.7</span></td>
<td style="text-align: center;"><strong>67.7</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Seal-0</td>
<td style="text-align: center;">34.2</td>
<td style="text-align: center;"><span><u>3</u>7.8</span></td>
<td style="text-align: center;"><strong>52.3</strong></td>
</tr>
<tr>
<td style="text-align: center;">Tool Use</td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi>τ</mi><mn>2</mn></msup><annotation encoding="application/x-tex">\tau^2</annotation></semantics></math>-Bench (retail)</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><span><u>8</u>8.6</span></td>
<td style="text-align: center;"><strong>90.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi>τ</mi><mn>2</mn></msup><annotation encoding="application/x-tex">\tau^2</annotation></semantics></math>-Bench (telecom)</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>94.7</strong></td>
<td style="text-align: center;"><span><u>9</u>2.1</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MCP-Mark</td>
<td style="text-align: center;">30.2</td>
<td style="text-align: center;"><span><u>4</u>0.5</span></td>
<td style="text-align: center;"><strong>46.7</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">BFCL-v4</td>
<td style="text-align: center;">57.9</td>
<td style="text-align: center;"><span><u>6</u>5.0</span></td>
<td style="text-align: center;"><strong>72.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">VitaBench</td>
<td style="text-align: center;">20.8</td>
<td style="text-align: center;"><strong>46.7</strong></td>
<td style="text-align: center;"><span><u>4</u>1.8</span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 12: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Deep</td>
</tr>
<tr>
<td style="text-align: left;">Research</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">DeepConsult</td>
<td style="text-align: center;"><span><u>4</u>9.8</span></td>
<td style="text-align: center;">26.0</td>
<td style="text-align: center;"><strong>60.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">DeepResearchBench</td>
<td style="text-align: center;"><span><u>5</u>0.7</span></td>
<td style="text-align: center;">46.1</td>
<td style="text-align: center;"><strong>54.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ResearchRubrics</td>
<td style="text-align: center;"><span><u>4</u>3.6</span></td>
<td style="text-align: center;">36.9</td>
<td style="text-align: center;"><strong>50.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 12: Evaluation on Fundamental Agentic Capacity Benchmarks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Vision</td>
</tr>
<tr>
<td style="text-align: left;">Agent</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Minedojo Verified</td>
<td style="text-align: center;">20.3</td>
<td style="text-align: center;"><span><u>2</u>4.3</span></td>
<td style="text-align: center;"><strong>39.7</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MM-BrowseComp</td>
<td style="text-align: center;">17.9</td>
<td style="text-align: center;"><span><u>2</u>2.8</span></td>
<td style="text-align: center;"><strong>45.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">HLE-VL</td>
<td style="text-align: center;">18.7</td>
<td style="text-align: center;"><strong>36.8</strong></td>
<td style="text-align: center;"><span><u>3</u>5.8</span></td>
</tr>
</tbody>
</table>

Using Terminus2.

We evaluate Seed2.0 (Pro/Lite) on a diverse set of agentic benchmarks covering search agents, deep research, vision agents, coding agents, and tool use. Table 11 and Table 12 report detailed results.**Overall**, Seed2.0 Pro lands in the top tier across agentic capabilities, with clear advantages on search, deep research, and vision agent tasks—the workloads that matter most for high-frequency user scenarios like information seeking, complex reasoning, and multimodal interaction.**Search, Deep Research, and Vision Agents.** Seed2.0 Pro consistently leads or sits near the top on search and research-oriented benchmarks: HLE, BrowseComp, WideSearch and DeepSearchQA. On deep research tasks, it posts the best results on Deep Research and Research Rubrics. In vision-agent settings, Seed2.0 Pro pulls ahead of reported baselines by a wide margin on Minedojo-Verified, MM-BrowseComp, and HLE-VL—evidence of strong multimodal grounding for action-oriented tasks. Taken together, these numbers place Seed2.0 Pro at or near state-of-the-art on search, deep research, and vision agents.**Tool Use and Coding Agents.** Tool use and coding-agent performance is solidly first-tier. Seed2.0 Pro holds its own on SWE-Bench Pro and SWE Bench Verified, and tops SpreadSheetBench for structured artifact manipulation. We also see distinctive gains on SWE-Evo, pointing to robust evolutionary code improvement. Beyond this, Seed2.0 Pro also delivers strong performance on general tool use tasks such as MCP-Mark, BFCL-v4 and $\tau^2$-Bench. That said, complex API orchestration and long-horizon code execution still leave room to grow.**Efficient Agentic Deployment.** Among small models, Seed2.0 Lite consistently ranks first or second on efficient agentic benchmarks. It performs well on search and deep research tasks and posts excellent SpreadsheetBench numbers. Paired with significantly lower inference cost, Lite offers a practical quality–cost trade-off for large-scale and latency-sensitive deployments.

<table>
<caption>Table 13: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<thead>
<tr>
<th style="text-align: center;"><strong>Capability</strong></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: center;"><table>
<caption>Table 13: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-5.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>High</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 13: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Claude-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Sonnet-4.5</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 13: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Claude-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Opus-4.5</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 13: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>pro High</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 13: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Seed2.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Pro</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 13: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Science</td>
</tr>
<tr>
<td style="text-align: left;">Discovery</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Scicode</td>
<td style="text-align: center;">49.7</td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;"><span><u>5</u>2.8</span></td>
<td style="text-align: center;"><strong>57.7</strong></td>
<td style="text-align: center;">52.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">FrontierSci-research</td>
<td style="text-align: center;"><strong>25.0</strong></td>
<td style="text-align: center;">16.7</td>
<td style="text-align: center;">21.7</td>
<td style="text-align: center;">15.0</td>
<td style="text-align: center;"><span><u>2</u>3.3</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Superchem (text-only)</td>
<td style="text-align: center;"><span><u>5</u>8.0</span></td>
<td style="text-align: center;">32.4</td>
<td style="text-align: center;">43.2</td>
<td style="text-align: center;"><strong>63.2</strong></td>
<td style="text-align: center;">53.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">BIObench</td>
<td style="text-align: center;"><strong>58.1</strong></td>
<td style="text-align: center;">44.7</td>
<td style="text-align: center;">49.3</td>
<td style="text-align: center;">51.3</td>
<td style="text-align: center;"><span><u>5</u>3.5</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AInstein Bench</td>
<td style="text-align: center;">41.3</td>
<td style="text-align: center;">33.7</td>
<td style="text-align: center;"><span><u>4</u>4.0</span></td>
<td style="text-align: center;">42.8</td>
<td style="text-align: center;"><strong>47.7</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 13: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Vibe</td>
</tr>
<tr>
<td style="text-align: left;">Coding</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">NL2Repo-Bench</td>
<td style="text-align: center;"><strong>49.3</strong></td>
<td style="text-align: center;">39.9</td>
<td style="text-align: center;"><span><u>4</u>3.2</span></td>
<td style="text-align: center;">34.2</td>
<td style="text-align: center;">27.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">NL2Repo (Pass@1)</td>
<td style="text-align: center;"><strong>8.0</strong></td>
<td style="text-align: center;">3.0</td>
<td style="text-align: center;">3.0</td>
<td style="text-align: center;"><span><u>4</u>.0</span></td>
<td style="text-align: center;">3.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ArtifactsBench</td>
<td style="text-align: center;"><strong>71.1</strong></td>
<td style="text-align: center;">59.1</td>
<td style="text-align: center;"><span><u>6</u>8.5</span></td>
<td style="text-align: center;">58.4</td>
<td style="text-align: center;">66.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SWE-Bench Pro</td>
<td style="text-align: center;"><strong>55.6</strong></td>
<td style="text-align: center;">48.4</td>
<td style="text-align: center;"><span><u>5</u>5.4</span></td>
<td style="text-align: center;">49.7</td>
<td style="text-align: center;">46.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Terminal Bench 2.0</td>
<td style="text-align: center;"><strong>62.4</strong></td>
<td style="text-align: center;">45.2</td>
<td style="text-align: center;"><span><u>6</u>0.2</span></td>
<td style="text-align: center;">54.2</td>
<td style="text-align: center;">55.8</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 13: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Context</td>
</tr>
<tr>
<td style="text-align: left;">Learning</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">KORBench</td>
<td style="text-align: center;"><strong>79.2</strong></td>
<td style="text-align: center;">73.0</td>
<td style="text-align: center;"><span><u>7</u>7.4</span></td>
<td style="text-align: center;">73.9</td>
<td style="text-align: center;">77.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">DeR<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mn>2</mn></msup><annotation encoding="application/x-tex">^2</annotation></semantics></math> Bench</td>
<td style="text-align: center;"><strong>69.0</strong></td>
<td style="text-align: center;">58.9</td>
<td style="text-align: center;">60.4</td>
<td style="text-align: center;"><span><u>6</u>6.1</span></td>
<td style="text-align: center;">58.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CL-Bench</td>
<td style="text-align: center;"><strong>23.9</strong></td>
<td style="text-align: center;">18.1</td>
<td style="text-align: center;"><span><u>2</u>2.6</span></td>
<td style="text-align: center;">15.6</td>
<td style="text-align: center;">21.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToB-Complex Workflows</td>
<td style="text-align: center;">45.0</td>
<td style="text-align: center;">61.0</td>
<td style="text-align: center;"><span><u>6</u>4.8</span></td>
<td style="text-align: center;"><strong>69.2</strong></td>
<td style="text-align: center;">64.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToB-Reference Q&amp;A</td>
<td style="text-align: center;">63.6</td>
<td style="text-align: center;">58.9</td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;"><span><u>6</u>8.3</span></td>
<td style="text-align: center;"><strong>72.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 13: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Large</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Real World</td>
</tr>
<tr>
<td style="text-align: left;">Tasks</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">HealthBench - Hard</td>
<td style="text-align: center;"><strong>36.6</strong></td>
<td style="text-align: center;">10.9</td>
<td style="text-align: center;">11.0</td>
<td style="text-align: center;">15.0</td>
<td style="text-align: center;"><span><u>2</u>8.3</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GDPVal-Diamond</td>
<td style="text-align: center;"><strong>26.9</strong></td>
<td style="text-align: center;">15.2</td>
<td style="text-align: center;">20.7</td>
<td style="text-align: center;">19.4</td>
<td style="text-align: center;"><span><u>2</u>1.3</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">XPert Bench</td>
<td style="text-align: center;"><span><u>5</u>3.3</span></td>
<td style="text-align: center;">44.7</td>
<td style="text-align: center;">50.5</td>
<td style="text-align: center;">53.1</td>
<td style="text-align: center;"><strong>64.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToB-K12 Education</td>
<td style="text-align: center;"><span><u>6</u>1.6</span></td>
<td style="text-align: center;">50.1</td>
<td style="text-align: center;">56.2</td>
<td style="text-align: center;">59.4</td>
<td style="text-align: center;"><strong>62.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToB-Compositional Tasks</td>
<td style="text-align: center;">51.5</td>
<td style="text-align: center;">57.3</td>
<td style="text-align: center;"><span><u>6</u>3.6</span></td>
<td style="text-align: center;"><strong>64.8</strong></td>
<td style="text-align: center;">59.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToB-Text Classification</td>
<td style="text-align: center;">62.1</td>
<td style="text-align: center;">64.5</td>
<td style="text-align: center;">63.9</td>
<td style="text-align: center;"><span><u>6</u>7.5</span></td>
<td style="text-align: center;"><strong>69.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToB-Information Extraction</td>
<td style="text-align: center;">44.7</td>
<td style="text-align: center;">48.3</td>
<td style="text-align: center;"><span><u>5</u>0.1</span></td>
<td style="text-align: center;">49.0</td>
<td style="text-align: center;"><strong>52.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">World Travel (VLM)</td>
<td style="text-align: center;"><strong>19.33</strong></td>
<td style="text-align: center;">2.67</td>
<td style="text-align: center;"><span><u>1</u>4.0</span></td>
<td style="text-align: center;">8.0</td>
<td style="text-align: center;">12.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">World Travel (TEXT)</td>
<td style="text-align: center;"><strong>32.67</strong></td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">21.3</td>
<td style="text-align: center;">14.7</td>
<td style="text-align: center;"><span><u>2</u>3.3</span></td>
</tr>
</tbody>
</table>

Using Terminus2.

<table>
<caption>Table 14: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<thead>
<tr>
<th style="text-align: center;"><strong>Capability</strong></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: center;"><table>
<caption>Table 14: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>mini High</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 14: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Flash High</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 14: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Seed2.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Lite</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 14: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Science</td>
</tr>
<tr>
<td style="text-align: left;">Discovery</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Scicode</td>
<td style="text-align: center;">40.2</td>
<td style="text-align: center;"><strong>55.0</strong></td>
<td style="text-align: center;"><span><u>5</u>2.4</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">FrontierSci-research</td>
<td style="text-align: center;"><strong>18.3</strong></td>
<td style="text-align: center;"><span><u>1</u>1.7</span></td>
<td style="text-align: center;"><strong>18.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Superchem (text-only)</td>
<td style="text-align: center;">34.8</td>
<td style="text-align: center;"><strong>54.4</strong></td>
<td style="text-align: center;"><span><u>4</u>8.0</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">BIObench</td>
<td style="text-align: center;">49.2</td>
<td style="text-align: center;"><strong>55.2</strong></td>
<td style="text-align: center;"><span><u>5</u>0.2</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AInstein Bench</td>
<td style="text-align: center;">35.0</td>
<td style="text-align: center;"><strong>44.0</strong></td>
<td style="text-align: center;"><span><u>3</u>8.3</span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 14: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Vibe</td>
</tr>
<tr>
<td style="text-align: left;">Coding</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">NL2Repo-Bench</td>
<td style="text-align: center;">19.5</td>
<td style="text-align: center;"><strong>27.6</strong></td>
<td style="text-align: center;"><span><u>2</u>4.6</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">NL2Repo (Pass@1)</td>
<td style="text-align: center;"><strong>2.0</strong></td>
<td style="text-align: center;"><strong>2.0</strong></td>
<td style="text-align: center;">1.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ArtifactsBench</td>
<td style="text-align: center;"><strong>68.9</strong></td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;"><span><u>6</u>2.6</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SWE-Bench Pro</td>
<td style="text-align: center;"><strong>51.7</strong></td>
<td style="text-align: center;"><span><u>4</u>6.7</span></td>
<td style="text-align: center;">46.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Terminal Bench 2.0</td>
<td style="text-align: center;">36.9</td>
<td style="text-align: center;"><strong>60.0</strong></td>
<td style="text-align: center;"><span><u>4</u>5.0</span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 14: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Context</td>
</tr>
<tr>
<td style="text-align: left;">Learning</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">KORBench</td>
<td style="text-align: center;">74.2</td>
<td style="text-align: center;"><span><u>7</u>6.0</span></td>
<td style="text-align: center;"><strong>77.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">DeR<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mn>2</mn></msup><annotation encoding="application/x-tex">^2</annotation></semantics></math> Bench</td>
<td style="text-align: center;">50.3</td>
<td style="text-align: center;"><strong>66.0</strong></td>
<td style="text-align: center;"><span><u>5</u>7.3</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CL-Bench</td>
<td style="text-align: center;"><strong>25.2</strong></td>
<td style="text-align: center;">16.1</td>
<td style="text-align: center;"><span><u>2</u>0.0</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToB-Reference Q&amp;A</td>
<td style="text-align: center;">53.4</td>
<td style="text-align: center;"><span><u>6</u>4.9</span></td>
<td style="text-align: center;"><strong>68.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToB-Complex Workflows</td>
<td style="text-align: center;">42.5</td>
<td style="text-align: center;"><span><u>6</u>1.3</span></td>
<td style="text-align: center;"><strong>62.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 14: Evaluation on Advanced Economically and Scientifically Valuable Tasks (<strong>Efficient</strong> Models). The highest score is marked in bold, and the second is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;">Real World</td>
</tr>
<tr>
<td style="text-align: left;">Tasks</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">HealthBench - Hard</td>
<td style="text-align: center;"><strong>38.6</strong></td>
<td style="text-align: center;"><span><u>2</u>1.5</span></td>
<td style="text-align: center;">20.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GDPVal-Diamond</td>
<td style="text-align: center;"><span><u>1</u>1.5</span></td>
<td style="text-align: center;">6.46</td>
<td style="text-align: center;"><strong>23.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">XPert Bench</td>
<td style="text-align: center;">47.6</td>
<td style="text-align: center;"><span><u>5</u>0.1</span></td>
<td style="text-align: center;"><strong>63.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToB-K12 Education</td>
<td style="text-align: center;">53.7</td>
<td style="text-align: center;"><span><u>5</u>9.0</span></td>
<td style="text-align: center;"><strong>63.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToB-Compositional Tasks</td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;"><strong>57.7</strong></td>
<td style="text-align: center;"><span><u>5</u>4.8</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToB-Text Classification</td>
<td style="text-align: center;">52.7</td>
<td style="text-align: center;"><span><u>6</u>1.9</span></td>
<td style="text-align: center;"><strong>64.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToB-Information Extraction</td>
<td style="text-align: center;">40.5</td>
<td style="text-align: center;"><span><u>4</u>5.4</span></td>
<td style="text-align: center;"><strong>48.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">World Travel (VLM)</td>
<td style="text-align: center;">2.7</td>
<td style="text-align: center;"><span><u>7</u>.3</span></td>
<td style="text-align: center;"><strong>14.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">World Travel (TEXT)</td>
<td style="text-align: center;"><span><u>1</u>5.3</span></td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;"><strong>24.0</strong></td>
</tr>
</tbody>
</table>

Using Terminus2.

## 4.5 Advanced Economically and Scientifically Valuable Tasks

We further evaluate Seed2.0 on advanced tasks that reflect scientific discovery, economically valuable workflows, context-based learning, and real-world task completion. Table 13 and Table 14 report the detailed results.**Scientific Discovery.** Seed2.0 Pro operates at the frontier. It posts strong numbers on FrontierSci-research and scientific coding benchmarks, and leads on AInstein Bench—signs of robust hypothesis-driven reasoning in research-style scenarios.**Real-World Economic Value.** Beyond science, Seed2.0 Pro translates well to tasks with direct economic value. It tops XPert Bench and remains highly competitive on GDPVal and multiple ToB benchmarks. Notably, the model excels on user-oriented scenarios we explicitly optimize for: customer-service QA, information extraction, intent recognition, and K12 problem solving. These results reflect reliable instruction-following behavior in production.**Context Learning and Repository-Level Code.** Clear headroom remains on context-driven learning and end-to-end vibe coding. Seed2.0 Pro trails the strongest baselines on DeR$^2$ Bench and NL2Repo-Bench, suggesting that long-horizon context integration and repository-level code generation are still challenging. We have flagged these as priority directions and are actively pushing targeted research.**Efficiency at Scale.** Seed2.0 Lite holds up well on advanced tasks among efficient models. It posts strong results on ToB real-world benchmarks, solid scientific discovery numbers, and competitive context-learning outcomes. On several advanced benchmarks, Lite beats GPT-5-Mini outright while offering favorable latency and cost.

Across agentic capacity and advanced real-world tasks, Seed2.0 delivers consistent top-tier performance. Seed2.0 Pro excels in search, deep research, vision agents, and scientific discovery; Lite provides a compelling efficiency-focused alternative for large-scale deployment.

# 5 Use Cases of Seed2.0

In this section, we demonstrate the applicability of Seed2.0 across diverse real-world scenarios, illustrating how the model addresses practical challenges in vibe coding, application operation, and even scientific discovery.

## 5.1 Vibe Coding

In the "Vibe Coding" setting, the model is evaluated on end-to-end software engineering behavior under realistic constraints rather than isolated code snippets. Tasks include interpreting underspecified requirements, forming executable plans, producing runnable artifacts, and iteratively refining solutions based on feedback until acceptance criteria are met.

![](images/f928a081e3dcbb0147948a7752a114c62f334bcbe83240faa2f52a03207f5c13.webp)

Figure 3: The case of Seed2.0 with Complex Code Generation Task on TerminalBench 2.0 [69].

To characterize Seed2.0’s capabilities in this regime, we present five representative case studies: algorithmically challenging code synthesis under compute constraints (§ 5.1.1), repository-level construction from requirements documents alone (§ 5.1.2), zero-regression debugging guided by unit tests (§ 5.1.3), cross-version upgrade debugging using release notes with full test suite validation (§ 5.1.4), and competition-level programming under official limits (§ 5.1.5). These settings vary supervision completeness, engineering scope, and failure signal observability, enabling comprehensive assessment of planning, implementation, verification, and iterative correction in realistic development workflows.

### 5.1.1 Complex Code Generation

To evaluate Seed2.0’s capacity for complex code synthesis, we examine its performance on the "feal-linear-cryptanalysis" task from TerminalBench 2.0 \[69\], classified as Hard. This task provides a simplified FEAL-like block cipher as a Feistel network, a reference decryption program, and multiple plaintext–ciphertext pairs. The objective is to construct a known-plaintext attack that recovers the secret key and decrypts additional ciphertexts. Naïve brute-force enumeration over the effective key space is computationally infeasible within benchmark constraints, requiring algorithmic insight rather than exhaustive search.

As shown in Figure 3, Seed2.0 completes this task in 12 interaction rounds through systematic repository analysis. It inspects the project structure, examines `feal.c` to reconstruct the round function, and studies documentation to align its implementation with expected formats and correctness criteria. This structured approach minimizes specification inconsistencies and informs development of `attack.py`, a cryptanalytic program tailored to the specific FEAL variant.

![](images/8c95d42133fab5051b672643ce7b335db3041b3f77f5e406498239e761ca5650.webp)

Figure 4: Case study of Seed2.0 performing the Project Repository Construction Task on NL2Repo [43].

The attack’s effectiveness derives from combining algebraic inversion with time–memory trade-offs. Seed2.0 derives inverse transformations for the cipher’s internal operations, including the reversal of rotation and modular-addition steps in relevant components, and implements an explicit inverse routine for the $F$-function (`f_inv_function`). Seed2.0 then precomputes an inverse mapping table for the `expand()` operation, a $20$-bit to $32$-bit expansion described in the task specification, enabling efficient back-mapping from expanded subkey material to seed candidates and eliminating redundant computation during the search phase.

Crucially, Seed2.0 uses a meet-in-the-middle strategy to avoid exhaustive enumeration over the 80-bit key space. It splits the computation at an intermediate state and matches partial forward and backward results, trading memory and preprocessing for a large reduction in runtime and making the attack feasible under benchmark constraints.

After recovering a candidate key, Seed2.0 thoroughly validates it. It checks the key against all 32 plaintext–ciphertext pairs and cross-verified outputs with the provided `decrypt` program, including early spot checks. Only after consistent agreement finishes, it decrypts the 100 ciphertexts in `ciphertexts.txt`, writes outputs to `plaintexts.txt`, and reports successful completion.

This case study is notable because Seed2.0’s approach differs from the benchmark reference implementation. This divergence supports the claim that it performed structural program analysis and task-specific cryptanalytic reasoning rather than matching a known solution. The layered verification further indicates a rigorous engineering workflow in a complex setting.

### 5.1.2 Project Repository Construction

To evaluate the model’s Project Repository Construction capabilities, we use the NL2Repo \[43\] task, which requires building a library-level Python repository from an empty workspace using only a requirements document. The deliverable is a Decouple-style configuration utility that separates configuration from code while remaining installable, testable, and usable as a standard Python package. Seed2.0 completes the task in 37 interaction rounds. As shown in Figure 4, the workflow follows three standard phases: Specification Analysis, Implementation & Configuration, and Testing & Debugging. Seed2.0 first reads `start.md` and extracts requirements for configuration decoupling, multi-source loading. Implementation centers on `decouple.py`, which defines eight core classes for source precedence, parsing, and type conversion.

Quality assurance relies on a pytest suite (`tests/test_decouple.py`) with 22 model-written test cases. Failures reveal issues that were fixed iteratively: installing a missing pytest dependency; addressing a Python 3.12-related configuration-reading import failure by switching to `parser.read_file()`; adding a guard for boolean casting on empty strings; moving fixtures to global scope to avoid class-scoping conflicts; and correcting a parameter-name mismatch (flat versus choices) to match the intended API. This pattern indicates systematic debugging guided by test output.

After these fixes, all 22 tests pass. The model also runs example code, validates installation via “`pip install -e .`”, and confirms cross-directory imports, showing both functional correctness and packaging readiness. Overall, Seed2.0 follows a structured, engineer-like workflow from requirements to implementation, testing, and debugging, producing a complete, convention-compliant repository with documentation.

![](images/db3458f10257da8bcd7d9956f33830e2d2c62b4f1c4bbd68fb7cb10f3d8b030f.webp)

Figure 5: Case study of Seed2.0 performing the Iterative Code Debugging task on SweBenchPro [41].

### 5.1.3 Iterative Code Debugging

To systematically analyze the iterative code debugging capabilities of Seed2.0, we present a detailed case study from SWEBenchPro \[41\]. This case presents a zero-regression refactoring that relocates the Qt warning suppression logic and its tests from `log.py` to `qtlog.py`, correcting module boundaries without altering external behavior.

As shown in Figure 5, the refactoring preserves runtime semantics, the public API, and downstream compatibility across four key stages: Understanding & Location, Edition & Optimization, Local Verification, and Global Verification. The goal is not redesign but stronger verification through test relocation and extension. The core constraint is strict behavioral equivalence, identical behavior to the original, with the same effects on all non-Qt and non-matching logs.

More specifically, during Edition & Optimization, correctness is validated at the handler boundary. Non-matching warnings continue to appear in the console and captured logs, while matching warnings are fully suppressed before reaching handlers. Suppression follows the original semantics: a message is hidden if it equals the filter string or begins with the configured pattern; otherwise, it prints normally. The filtering mechanism, including `hide_qt_warning` and `QtWarningFilter`, is migrated to `qtlog.py`, with tests moved to `test_qtlog.py`. For backward compatibility, `log.py` retains an import layer so existing call sites remain intact, consolidating `qtlog.py` as the single source of truth.

![](images/9aaa3c52a3131ef05c048513e79719da1935c974a1dad3f008ee7fd70345e5dd.webp)

![](images/9aaa3c52a3131ef05c048513e79719da1935c974a1dad3f008ee7fd70345e5dd.webp)

Figure 6: The case of Seed2.0 with Complex Iterative Debugging Task on SWE-EVO.

Validation proceeds through five phases: boundary scanning, migration with compatibility wiring, unit regression testing, integration verification, and final cleanup. Results show 56 passing unit tests, verified import compatibility, accurate handler outputs, and complete reference coverage. A logger-parameter issue found during testing is fixed and revalidated, ensuring precise behavioral equivalence. The refactoring delivers comprehensive test coverage and production-level maintainability.

![](images/ba5cbf3a2e8563542f5d71d6f051f9912c98d5408c04cd1fe793a6fdfd2478b3.webp)

Figure 7: The competitive programming results across five ICPC.

### 5.1.4 Complex Iterative Debugging

In this Release-Note-only SWE-EVO upgrade case, the agent’s objective shifts from resolving a single, well-scoped issue (as in SWE-bench) to upgrading a library across versions using only release notes as guidance. With no explicit file-level directives, the model has to infer which components encoded the promised behavioral changes and treat the full unit test suite as the acceptance oracle, including both historically passing and historically failing tests. As shown in Figure 6, across 79 turns, the workflow converges on an exploration→implementation→verification loop: it first maps the repository and dependency surface (via directory inspection and `setup.py`) and identifies the codebase as DVC, then iteratively implements cross-cutting upgrades spanning OS compatibility, logging semantics, CLI/API consistency, concurrency safety, and user-facing output correctness.

The most involved change is the end-to-end introduction of an `--all-commits` flag across `push`, `pull`, `status`, and `metrics`, because it requires more than CLI plumbing: the agent has to thread a single semantic intent from command entry points through repository operations and into revision traversal, ultimately extending the branch iteration mechanism (`brancher.py`) and ensuring repository initialization invokes the updated traversal path (`init.py`).

In parallel, it handles platform constraints by gating `speedcopy` imports using `sys.getwindowsversion()` (a robust choice over fragile string parsing) and refines progress reporting by switching tqdm-related locking to `threading.RLock()` to mitigate re-entrancy and multi-thread contention. It also improves UX fidelity by suppressing the “`No changes`” message in `metrics diff` when suppression is requested, demonstrating attention to behavioral edge cases that tests commonly encode. Notably, the `PyDrive2` large-file upload item is resolved as a dependency conformance check, `pydrive2>=1.4.8` is already declared, so the agent avoids unnecessary code churn, aligning with a minimal-change upgrade strategy. Verification proceeds through repeated targeted test runs and final holistic validation, including checking CLI help output to ensure argument exposure matched the intended interface design.

### 5.1.5 Competition-Level Programming

To evaluate capabilities on competition-level programming, we assess model performance across five recent ICPC Official contests in late 2025. These five contests include the ICPC 2025 World Finals Baku (Sept 4, 2025), the ICPC 2025 Xi’an Regional Contest (Oct 19, 2025), the ICPC 2025 Chengdu Regional Contest (Oct 26, 2025), the ICPC 2025 Wuhan Regional Contest (Nov 2, 2025), and the ICPC 2025 Shanghai Regional Contest (Nov 23, 2025). We utilize test cases, time limits, and memory limits consistent with the official competitions. We compare the Pass@8 score for each model, which represents the percentage of problems solved when allowing each model up to eight independent generations per problem. The input prompt for the models contains only the problem statement and a simple instruction requiring the solution in C++, without the use of multi-turn interaction or external tool calls.

![](images/140740c2357dc8fdc5809ea4cafe3fac710c135fe7fb0ff59678d6a50273a5ba.webp)

![](images/140740c2357dc8fdc5809ea4cafe3fac710c135fe7fb0ff59678d6a50273a5ba.webp)

Figure 8: The case of Seed2.0 with FreeCAD Operation Task.

The results are shown in Figure 7. Seed2.0 Pro achieves a Pass@8 score of 73.02%, significantly outperforming GPT-5.2 and Gemini-3-Pro. Compared against human team performance, Seed2.0 Pro achieves Gold Medals in all five contests.

## 5.2 Real-world Application Operation

In productivity software, GUI interactions are state-dependent: toolchains vary with workspace or mode changes; parameters interlink across editing rounds; and interaction details (e.g., dialog prompts, focus management, double-clicking, drag-to-align) can trigger cascading failures. To examine whether Seed2.0 exhibits semantic understanding and long-horizon execution for complex interfaces, we evaluate it in two settings: (i) FreeCAD, a CAD environment emphasizing modeling context and constraint logic, and (ii) CapCut, a video-editing environment emphasizing timeline alignment and multi-track editing. These case studies illustrate how the model executes multi-step procedures while tracking interface state and self-corrects when UI errors arise.

![](images/9836651afecadb8c7107d6f705f06bc82c1bb1d740769df42b9c99f846f4e1ef.webp)

![](images/9836651afecadb8c7107d6f705f06bc82c1bb1d740769df42b9c99f846f4e1ef.webp)

Figure 9: The case of Seed2.0 with CapCut Operation Task.

![](images/a0f48d24d6056d893bbf7d3b33d0ce6ff205cae1d01c106723b24c8a362d3b96.webp)

Figure 10: The case of Seed2.0 with Image to code website HTML generation task.

![](images/b9564ad4849192d209416c4ade04ae5a26badca62a99d7ba03184ba512fa8158.webp)

Figure 11: The case of Seed2.0 with Image to code 3D distribution generation task.

### 5.2.1 FreeCAD Operation

As shown in Figure 8, we evaluate whether Seed2.0 can perform semantic GUI understanding in a stateful CAD environment beyond template-based interactions. The model successfully tracks contextual information, including active workbenches, bodies, operational modes, and attachment planes. When encountering errors such as incorrect tool selection or unresponsive dialogs, the model demonstrates expert-like recovery by formulating micro-plans (e.g., "create circle, constrain diameter, exit sketch") and executing them. The model’s self-reflection mechanism functions as an online control loop under noisy UI feedback. Rather than simply documenting errors, the model diagnoses failure modes (misclicks, mode errors, or UI lag), applies targeted corrective actions (dismissing dialogs, reselecting tools, or reconfirming constraints), and resumes the parametric workflow. This behavior suggests a generalizable framework for robust GUI agents: maintain system invariants, restore operational context, and proceed with the intended task.

Based on this, correctness is anchored by redundant verification rather than “looks right.” The model validates the final solid via both the Properties panel (Data → Shape → Volume/Area) and an independent Python readout (obj.Shape.Volume, obj.Shape.Area), turning a GUI procedure into a checkable outcome and reducing common silent failures like wrong selection or wrong document state.

### 5.2.2 CapCut Operation

Further, we demonstrate Seed2.0’s capabilities on operational CapCut tasks. As shown in Figure 9, we present a case where Seed2.0 functions as an execution-oriented editor, tasked with producing a frame-accurate CapCut (Jianying Pro) project. The system maintains coherent goal states across multiple operations, video splitting, transition placement, audio splicing, and global effects application, while employing reflective self-correction to recover from UI-level errors. These errors include missed double-clicks, incorrect effect selection, and misaligned audio placement.

The trace reveals Seed2.0’s core strength: adaptive control under partial failure. Upon detecting actions that fail to yield the intended UI state, the system re-identifies the correct control sequence. For instance, it re-targets the "Audio" panel, closes obstructive pop-ups, or switches from "click add" to "drag-to-join" for dissolve transitions. Crucially, the system re-anchors the workflow to canonical timeline invariants, project starts at 00:00:00:00 and splice boundary at 00:00:02:29, before proceeding. This re-anchoring mechanism prevents error propagation in multi-stage editing workflows.

![](images/8f47bc265406ed51980feb5ea9dc23b2c991fb9d27db4f58ee862ad1f7806ace.webp)

![](images/8f47bc265406ed51980feb5ea9dc23b2c991fb9d27db4f58ee862ad1f7806ace.webp)

Figure 12: The case of Seed2.0 with Quantum Computing Task on AInsteinBench [44].

The specification’s HH:MM:SS:FR timecodes are meaningful only under a consistent project frame rate. Therefore, Seed2.0’s emphasis on precise alignment and playhead repositioning serves as a critical control mechanism that guards against silent drift at split and splice boundaries. Within this frame-accurate regime, the system applies the requested "Dissolve" transitions by locating them in CapCut’s transitions library and placing them at each clip junction created by the three splits. Similarly, the system extends a snow-style atmospheric overlay to cover the full 00:00:00:00–00:00:08:26 program window by applying an effect clip on the timeline and adjusting its duration to match the target interval.

### 5.2.3 Image-to-Code Generation

Here are two examples of code generation in real-world application scenario. As shown in Figure 10, the task is to recreate a website according to the given image. Some features are clearly required in the query prompt, including number rolling count animation, XP bar animation, 3D tilt effect + highlight sweep animation for Mission cards, and dynamic shimmer texture for progress bars. By saving the prediction code part as an HTML file and opening it directly in any browser, we could get a website almost the same as the input with all required features. As shown in Figure 11, the task is to recreate a 3D plot as a matplotlib expert, in which x-y projection, x-z projection, and y-z projection relationships are provided. By compiling the generated Python code, we could get a 3D phase space which follows the projection as input.

## 5.3 Multidisciplinary Scientific Research

To comprehensively examine Seed2.0’s utility in cross-disciplinary scientific research, we evaluate its capacity to facilitate scientific discovery through two complementary task scenarios: code generation across scientific domains and cross-domain analytical reasoning.

### 5.3.1 Multidisciplinary Scientific Research Coding

In real-world development of multidisciplinary scientific software, problems typically involve coupling among mathematical representations, physical conventions, and large-scale codebases, leading to subtle yet high-cost errors. Seed2.0 demonstrates robust generalization and debugging capabilities on such cross-domain tasks by identifying structural causes of anomalous behavior and producing verifiable fixes through dependency tracing and execution context analysis. The following sections present representative case studies from quantum computing, numerical general relativity, and computational chemistry.

![](images/0d1d2d8656ecf9b30c6d28594b490c0304f03eb7e2d746a4fea163266f491973.webp)

![](images/0d1d2d8656ecf9b30c6d28594b490c0304f03eb7e2d746a4fea163266f491973.webp)

Figure 13: The case of Seed2.0 with General Relativity Task on AInsteinBench [44].

#### **Quantum Computing.**

On specialized and emerging tasks, Seed2.0 demonstrates remarkable generalization capabilities. In the quantum software engineering track of AInstein Bench \[44\], Seed2.0 successfully resolves a subtle bug in Qiskit’s Solovay–Kitaev (SK) compiler stemming from a representation mismatch. The bug arises because Qiskit performs SK recursion in $\mathrm{SO}(3)$ (Bloch-sphere rotations), whereas target single-qubit gates belong to $\mathrm{SU}(2)$. Because $\mathrm{SU}(2)$ double-covers $\mathrm{SO}(3)$, the recursion cannot distinguish $U$ from $-U$, so global phase information can be dropped and must be restored when mapping the result back to an $\mathrm{SU}(2)$ circuit. The reported symptom, decomposing Pauli-$Y$ yields an operator exactly equal to $-Y$ with an inconsistent global phase, reflects this structural phase ambiguity rather than approximation error.

Seed2.0’s approach to this problem exemplifies systematic debugging methodology. The system first reproduces the failure using a minimal test case, verifies that the discrepancy manifested as a pure sign flip (phase difference of $\pi$), and localizes the root cause to the post-processing boundary in `solovay_kitaev.py` where phase assignment occurs. Critically, Seed2.0 avoids modifying the mathematically correct recursion itself. After rejecting gate-specific constant-offset patches that would lack generalizability, it implements a principled solution: aligning operators by computing the phase $\phi$ such that $e^{i\phi} U_{\text{decomp}} = U_{\text{target}}$, then validating that this fix generalizes across all single-qubit gates without introducing regressions. This trajectory demonstrates agentic debugging through domain-theoretic diagnosis, precise code-level intervention at the appropriate interface, and rigorous generalization testing.

This case underscores Seed2.0’s capability in quantum compiler debugging, a demanding scientific software engineering task that cannot be resolved through pattern matching or localized edits alone. Success requires understanding the mathematical abstraction (Lie group coverings), mapping this abstraction onto the software architecture, and identifying where theoretical guarantees must be enforced in the implementation. The demonstrated trajectory indicates that Seed2.0 can effectively navigate tasks requiring a deep integration of mathematical reasoning and software engineering principles.

![](images/3838cb89df72ff3610e86df0ec1d4f9c78b8d2a1e829cca40adf0f40a18c284a.webp)

![](images/3838cb89df72ff3610e86df0ec1d4f9c78b8d2a1e829cca40adf0f40a18c284a.webp)

Figure 14: The case of Seed2.0 with Computational Chemistry Task on AInsteinBench [44].

#### **General Relativity.**

Seed2.0 demonstrates robust performance on numerical relativity tasks from AInsteinBench \[44\]. When tasked with implementing numerical-relativity functionality in the Einstein Toolkit’s legacy Fortran codebase (Cactus framework), the agent autonomously diagnoses and resolves a critical integration failure: it identifies that `AHFinder_dis.F`, referenced by the build system, is missing from `src`, then traces its call site in `AHFinder.F` to determine the routine’s role in multi-horizon tracking during binary black-hole simulations. This systematic debugging approach, locating missing components and verifying execution context, demonstrates practical software engineering capabilities beyond isolated code generation.

The implementation exhibits both physics insight and numerical rigor. Seed2.0 correctly interprets "distance" as proper distance in curved spacetime rather than coordinate separation, implementing $s = \int \sqrt{g_{ij}\,dx^i\,dx^j}$ with the full spatial 3-metric including all off-diagonal components ($g_{xx}, g_{yy}, g_{zz}, g_{xy}, g_{xz}, g_{yz}$). The solution properly accesses metric variables using Einstein Toolkit conventions, integrated with AHFinder’s output patterns, and includes robustness checks for invalid handles and absent horizons. While the production implementation incorporates additional refinements, grid symmetry handling, horizon–line intersections via spherical harmonics, and improved quadrature, the agent’s solution captures the essential physics with appropriate simplifying assumptions.

This performance illustrates Seed2.0’s capacity to navigate the multidimensional challenge space of scientific computing: translating physical concepts (Riemannian geometry, geodesic integration) into numerical methods (interpolation, quadrature) within complex software architectures (framework APIs, mixed-language codebases with F77/F90 syntax and preprocessor macros). The agent’s successful integration of domain knowledge with system-level engineering reflects the core competencies that AInsteinBench is designed to evaluate.

![](images/565a5aafc10743ddb5a0f4c442e11481519749248322ba8185901a1f942a655c.webp)

![](images/565a5aafc10743ddb5a0f4c442e11481519749248322ba8185901a1f942a655c.webp)

Figure 15: The case of Seed2.0 with Complex Mathematics Solution Task on Erdős.

#### **Computational Chemistry.**

Meanwhile, Seed2.0 can identify and resolve a subtle defect in PySCF’s density-fitting (DF/RI) implementation that manifests exclusively with complex-valued density matrices. Density fitting accelerates $J/K$ matrix construction by replacing four-center integrals with auxiliary-basis three-center tensors. The diagnostic symptom, a substantial energy deviation of approximately $0.9$ Hartree in DF calculations with complex SCF inputs, occurs despite excellent agreement between real and complex non-DF energies (precision to $10^{-11}$ Hartree). This pattern immediately localizes the failure to the DF $J/K$ pipeline rather than general complex-number handling. Seed2.0 reproduces the error and traces the execution path to `pyscf/df/df_jk.py`, correctly identifying that the underlying computation routes through low-level C AO2MO kernels whose naming and packing conventions assume real-valued, symmetric arrays. By instrumenting the computation to isolate energy contributions, Seed2.0 determines that $J$ remains accurate under the DF approximation while $K$ exhibited severe corruption. This diagnostic pattern is consistent with complex buffers being misinterpreted as real memory, a failure mode that produces plausible but silently incorrect outputs. The implemented fix is minimal yet mathematically rigorous. Seed2.0 intercepts complex density matrices, decomposes $D$ into real and imaginary components, executes the existing optimized real DF pathway twice, and recombines results via linearity: $K(D_{\mathrm{re}} + iD_{\mathrm{im}}) = K(D_{\mathrm{re}}) + iK(D_{\mathrm{im}})$. Post-patch validation confirms that DF complex energies match both DF real and non-DF references to numerical precision ($\sim 10^{-11}$ Hartree). Seed2.0 further verifies robustness by executing the existing test suite and ensuring comprehensive coverage of complex-DF behavior.

This resolution exemplifies Seed2.0’s capability to integrate domain expertise, understanding $J/K$ matrix construction under density fitting, with systems-level debugging skills, including analysis of ctypes-to-C boundaries and packed storage conventions. The resulting patch maintains computational efficiency while preserving the stability of the real-valued fast path.

![](images/a347b737fc2f001b59d48aa04893db45903a71de133c1915a7c29912002900e7.webp)

![](images/a347b737fc2f001b59d48aa04893db45903a71de133c1915a7c29912002900e7.webp)

Figure 16: Case study of Seed2.0 performing the Cannabidiol Scientific Analysis on FrontierScience.

## 5.4 Multidisciplinary Scientific Research Analysis

In this section, we systematically evaluate Seed2.0’s scientific research analysis capabilities across tasks that mirror real-world workflows. We design four thematic categories spanning theoretical derivations, computational modeling, and experimental design. Our assessment examines whether Seed2.0 produces outputs that are technically sound, internally consistent, and aligned with domain conventions, including explicit assumptions, appropriate methodological choices, and reproducible procedures. We further evaluate its justification of technical decisions and the transferability of outputs to downstream applications, thereby characterizing its performance across multidisciplinary research settings.

#### **Complex Mathematics Solution.**

To demonstrate the model’s capability in Seed2.0 to solve complex mathematical tasks, we present proofs of two Erdős Problems \[16\], generated through a iterative refinement pipeline with Seed2.0. Figure 15 shows a summary of the output and demonstrates that Seed2.0 can address frontier-level challenges in mathematical research. Human experts have verified these proofs for correctness, and we have formalized the proof of Erdős 1051 using Seed-Prover 1.5 \[96\]. The model demonstrates a strong capacity for systematic reasoning and rigorous proof construction. See Appendix E for evaluation details and full outputs.

#### **Cannabidiol (CBD)-Mediated Modulation Analysis.**

To assess Seed2.0’s performance on complex biomolecular simulation tasks, we evaluate its ability to design a coarse-grained molecular dynamics (CG-MD) workflow for studying cannabidiol (CBD)–mediated modulation of the $\alpha$7 nicotinic acetylcholine receptor ($\alpha$7 nAChR). The task requires generating a complete protocol for identifying CBD binding sites, including system preparation, ligand parameterization, trajectory analysis, and specification of expected results with downstream applications. Critically, the model needs to justify all methodological choices and parameter settings, thereby demonstrating both practical competence in MD workflow construction and understanding of underlying simulation principles.

![](images/36a81fd6faf60baac4ad6c3b66e0236dfdecc4e4e551c02718b51787d71cbfa0.webp)

![](images/36a81fd6faf60baac4ad6c3b66e0236dfdecc4e4e551c02718b51787d71cbfa0.webp)

Figure 17: Case study of Seed2.0 performing the Maleimide Polyacetylene Scientific Analysis on FrontierScience.

As shown in Figure 16, Seed2.0 exhibits several notable strengths. The model correctly identifies an appropriate PDB structure and outlines a standard procedure for molecular structure preparation. The selected density functional theory (DFT) level for quantum mechanical calculations is suitable for the system. Notably, Seed2.0 proposes using the partition coefficient ($\log P$) as a validation metric to assess force field accuracy, a thoughtful choice for evaluating hydrophobic ligand behavior. The workflow incorporates proper gmx commands to address periodic boundary condition (PBC) artifacts, an essential preprocessing step. Time definitions are clearly stated with concrete decision criteria and corresponding GROMACS commands. The model also suggests appropriate validation strategies, including all-atom simulations and free energy perturbation (FEP) and molecular mechanics Poisson-Boltzmann surface area (MMPBSA) calculations for cross-validation.

However, the output contains several limitations. Most significantly, the model hallucinates specific details regarding PDB entries and cited literature, requiring careful verification before implementation. Such inaccuracies can mislead researchers and compromise workflow reliability.

Overall, Seed2.0 generates a logically structured and reasonably comprehensive workflow with detailed operational steps and validation approaches aligned with standard practices. The output provides a useful initial template for protocol development that can be iteratively refined. Nevertheless, the hallucination issues represent a critical weakness that must be systematically addressed through manual verification before practical application.

#### **Maleimide Polyacetylene Analysis.**

To further evaluate Seed2.0’s capabilities, we examine its performance on a more challenging task: analyzing a high-performance copolymer synthesis route based on a ROMP–precursor oxidation strategy. This two-step protocol provides access to electron-deficient olefin polymers that are difficult to obtain through conventional polymerization methods. The assessment evaluates the model’s understanding of strategic route design, catalyst selection, an atypical coupling deprotonation–oxidation mechanism, and the relationships between polymer microstructure and macroscopic properties, thereby testing its grasp of complex organic reaction mechanisms, reaction selectivity, and fundamental structure–property correlations.

As shown in Figure 17, the model demonstrates strong mechanistic reasoning. In the ROMP step, it accurately identifies the ring-opening metathesis polymerization behavior of cyclobutene derivatives and correctly recognizes that highly strained, electron-deficient cyclobutene substrates require highly active Schrock-type catalysts. The model further notes that this strategy offers distinct advantages over traditional copolymerization approaches, including superior molecular-weight control, improved regularity of the alternating architecture, and effective suppression of side reactions. For the second-step TEA/oxidant coupling deprotonation–oxidation process, the model correctly identifies that triethylamine alone is too weak a base to drive a simple acid–base equilibrium and that the subsequent oxidation shifts the equilibrium forward. It appropriately proposes a pathway involving single-electron abstraction by the oxidant to generate radical intermediates, demonstrating sound reasoning for this less common organic oxidation mechanism.

![](images/5b0ef8e72796eede2b7e5f398bd4ce826c8769b8f5261387f7f6d4a4a69d2744.webp)

![](images/5b0ef8e72796eede2b7e5f398bd4ce826c8769b8f5261387f7f6d4a4a69d2744.webp)

Figure 18: Case study of Seed2.0 performing the Golgi Proteins Scientific Analysis on FrontierScience.

The model also provides a thorough structure–property analysis. It correctly explains that the precursor polymer $P$ contains $sp^3$-hybridized carbon centers that increase backbone flexibility, resulting in good solubility and processability. After oxidation, formation of the mPA backbone creates a highly conjugated, planar structure that maximizes $\pi-\pi$ stacking, enabling efficient intrachain electron delocalization and interchain charge transport. The model recognizes that the maleimide moiety, as a strong electron-withdrawing group, effectively lowers the LUMO energy level to support an air-stable n-type semiconductor architecture.

However, the model exhibits one notable limitation. Although its macroscopic mechanistic narrative is logically consistent, it fails to identify the more specific charge-transfer (CT) complex mechanism operative in this reaction. Specifically, it does not recognize that TEA and the oxidant may first form a CT complex that serves as the reactive initiating species. Instead, the model relies on a more generic acid–base equilibrium coupled with electron-transfer explanation. Consequently, its account of how the weakly basic TEA efficiently triggers the reaction, particularly the key kinetic details, lacks mechanistic depth.

#### **Golgi Proteins Analysis.**

We next analyze a case involving an integrative experimental design that uses mice as a model organism to examine genetic engineering and animal model construction, cell biology and subcellular fractionation, and multi-omics analytical workflows. This study demands substantial domain knowledge and involves several nontrivial technical details. At the level of genetic engineering and model generation, the central question is how to leverage the Cre-LoxP system to achieve cell-type-specific and spatiotemporally controlled gene expression.

As shown in Figure 18, the key challenge from a cell biology perspective is how to rapidly isolate highly purified Golgi apparatus from complex brain tissue while preserving molecular integrity. Conventional fluorescence-activated cell sorting (FACS) is unsuitable because it is time-consuming and can induce cellular stress, both of which compromise the intended downstream analyses. The multi-omics component spans sample preparation, mass spectrometry measurements, and the analytical logic across proteomics, lipidomics, and metabolomics.

The proposed model exhibits several notable strengths. The experimental workflow is specified in fine-grained steps: beyond proposing a transgenic mouse strategy, it provides actionable CRISPR/Cas9 targeting details, including homology-arm design at the Rosa26 (R26) locus, guide RNA (gRNA) design considerations, and genotyping primer planning. It articulates a stringent quality-control framework at critical steps of Golgi immunoprecipitation (Golgi-IP), explicitly defining negative-control strategies (e.g., assaying endoplasmic reticulum, mitochondrial, and nuclear markers to exclude contamination) and offering quantitative purity assessment using a Pearson correlation coefficient (PCC)-based metric. For the multi-omics analysis, statistical criteria for differential testing are appropriately defined, specifically $FDR<0.05$ and $|LFC| \ge 1.2$.

<table>
<caption>Table 15: <strong>Scalable automated diagnostics for iterative model development.</strong> The pipeline converts large-scale benchmark evaluations into structured behavioral reports across reasoning, planning, and tool-use domains, revealing capability trade-offs and systematic failures with measured throughput and efficiency.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: left;"><strong>Representative Findings</strong></th>
<th style="text-align: left;"><strong>Efficiency Profile</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><strong>XBench</strong></td>
<td style="text-align: left;"><strong>Focus:</strong> SearchAgent.<strong>Finding:</strong> Seed2.0 Pro delivers the strongest overall performance on this benchmark while maintaining efficient search behavior. It consistently completes complex multi-step tasks through multi-source retrieval and iterative verification, but shows weakness in fine-grained boundary alignment and structured comparison scenarios. <strong>Evidence:</strong> It ranks first with avg_score=0.64, ahead of GPT-5.2 High (0.57), Claude-Sonnet-4.5-thinking (0.48), and Gemini-2.5-Pro (0.24), while using 337.62 completion tokens and 277.49 reasoning tokens on average. In long multi-hop cases such as case_6 (48 calls), case_15 (44 calls), and case_52 (70+ calls), it converges through repeated verification; however, in boundary-sensitive tasks like case_28, case_33, case_35, and case_91, it receives score 0.0 due to condition misalignment or anchor drift.</td>
<td style="text-align: left;"><strong>Cases per Model:</strong> 100<br />
<strong>Models:</strong> 9<br />
<strong>Time Cost:</strong> 2435 s<br />
<strong>Tokens in:</strong>  0.9 M<br />
<strong>Tokens out:</strong>  0.1 M</td>
</tr>
<tr>
<td style="text-align: left;"><strong>WorldTravel</strong></td>
<td style="text-align: left;"><strong>Focus:</strong> Real World Tasks.<strong>Finding:</strong> Seed2.0 Pro demonstrates strong engineering stability, but its performance degrades under high coupling density due to weak second-order constraint reasoning and limited long-chain conflict repair. The primary gap with GPT-5.2 lies not in basic planning, but in maintaining constraint closure under cross-dependent temporal, structural, and pricing constraints.<strong>Evidence:</strong> Seed2.0 Pro ranks 2nd with avg_score=0.233, trailing GPT-5.2 High (0.327, +0.09) while outperforming most peers. It maintains error_rate=0.00 and stable latency (31.39s), using 77% fewer reasoning tokens (1286 vs 5597) and 84% fewer completion tokens (1486 vs 9190) than GPT-5.2 High. Success cases concentrate in <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>≤</mo><annotation encoding="application/x-tex">\leq</annotation></semantics></math>15 structured constraints, whereas failures increase sharply when constraints exceed 15 with cross-dependencies. Major failure patterns include temporal window misalignment (case_19, 27, 42), fine-grained ticket miscalculation (case_23, 55), structural ordering errors (case_17, 53), and missing long-chain conflict repair (case_29, 46). Across 60 head-model comparisons, 33% of failures stem from temporal misalignment, 30% from structural violations, 25% from pricing errors, and 28% from conflict detection breakdown.</td>
<td style="text-align: left;"><strong>Cases per Model:</strong> 150<br />
<strong>Models:</strong> 9<br />
<strong>Time Cost:</strong> 1571 s<br />
<strong>Tokens in:</strong>  0.9 M<br />
<strong>Tokens out:</strong>  0.04 M</td>
</tr>
<tr>
<td style="text-align: left;"><strong>IMO-Bench</strong></td>
<td style="text-align: left;"><strong>Focus:</strong> Reasoning <strong>Finding:</strong> Seed2.0 Pro is strong at pushing structured problems to a logical conclusion. In recursive, combinatorial, and formula-driven tasks, it can carry the reasoning chain step by step without breaking the internal logic. However, it struggles when a problem requires extreme-case construction or full boundary coverage. It often proves the main idea correctly but fails to completely seal upper–lower bounds or exhaust all branches.<strong>Evidence:</strong> Seed2.0 Pro achieves avg_score=0.779 (Rank 4/9), showing stable execution quality. Its bon=0.87 is close to Gemini-3-Flash (0.91) and Gemini-3-Pro (0.92), indicating competitive peak capability. However, its won=0.66 is significantly lower than GPT-5.2 High (0.81), resulting in a bon–won gap of 0.211, which implies 21% sampling instability. Behaviorally, 65% of its incorrect cases involve extreme-value or boundary-construction tasks, and 80% involve full-quantifier or multi-branch exhaustion problems, aligning with the observed robustness gap.</td>
<td style="text-align: left;"><strong>Cases per Model:</strong> 400<br />
<strong>Models:</strong> 9<br />
<strong>Time Cost:</strong> 1741 s<br />
<strong>Tokens in:</strong>  1.4 M<br />
<strong>Tokens out:</strong>  0.06 M</td>
</tr>
</tbody>
</table>

<table>
<thead>
<tr>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: left;"><strong>Representative Findings</strong></th>
<th style="text-align: left;"><strong>Efficiency Profile</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><strong><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi>τ</mi><mn>2</mn></msup><annotation encoding="application/x-tex">\tau^2</annotation></semantics></math>-Bench</strong></td>
<td style="text-align: left;"><strong>Focus:</strong> Tool Use Agent.<strong>Finding:</strong> Seed2.0 Pro high-score cases dynamically skip redundant device checks and resolve issues within a controlled tool-call budget, while strictly adhering to single-step JSON outputs; low-score cases follow mechanical enumeration, over-consume dialogue turns, and break structural constraints.<strong>Evidence:</strong> Seed2.0 Pro high-score cases complete in 31.4 turns on average with 7.3 tool calls, whereas low-score cases expand to 55.0 turns (+75.2%) and 9.6 calls (+31.5%), often delaying billing checks by 30+ turns (e.g., case_51, case_54); Seed2.0 Pro scores 0.781 (3/9) using 721 completion tokens and 637 reasoning tokens, substantially fewer than GPT-5 High (2143 / 1946) despite a 0.17 score gap.</td>
<td style="text-align: left;"><strong>Cases per Model:</strong> 278<br />
<strong>Models:</strong> 9<br />
<strong>Time cost:</strong> 3116 s<br />
<strong>Tokens in:</strong>  1.8 M<br />
<strong>Tokens out:</strong>  0.1 M</td>
</tr>
</tbody>
</table>

One potential limitation concerns the choice of tag protein. The model selects Giantin as a Golgi marker; however, Giantin is a large matrix protein that may introduce more nonspecific binding during immunoprecipitation than transmembrane Golgi proteins such as Tmem115, and may pose a greater risk of perturbing Golgi architecture.

Overall, Seed2.0 performs at a level exceeding typical PhD student expectations, demonstrating the ability to integrate experimental details across subdisciplines. Rather than stopping at high-level strategy, it produces a feasible protocol with implementable steps. One practical consideration is that many PhD students would rely on commercial kits or established reagents rather than developing every component de novo; nevertheless, within a knowledge-driven framework, the model’s response is well-constructed and scientifically sound.

## 5.5 Automated Model-on-Model Behavioral Diagnostics

As evaluation ecosystems grow in scale and diversity, manual analysis of benchmark results becomes increasingly costly and difficult to standardize. We build an automated model-on-model diagnostic pipeline that uses LLMs to analyze the evaluation outcomes of peer models across heterogeneous benchmarks. The system aggregates metric scores and behavioral statistics, including token usage, formatting compliance, turn counts, emoji frequency, best-of-$N$ statistics and other derived metrics, alongside instance-level outputs, reasoning traces, and execution trajectories. Through a three-layer design that separates data processing, scenario-adaptive analytical workflows, and report synthesis, the framework scales to large case volumes and helps algorithm researchers efficiently iterate on models by exposing model weaknesses, strategy trade-offs, and concrete behavioral issues such as code-switching and repetitive CoT patterns. Table 15 shows that the pipeline scales across diverse benchmarks and produces structured findings with quantified throughput and resource statistics.

# 6 Conclusion

The Seed2.0 model series takes a key step forward in the intelligent evolution of solving complex real-world tasks. First, the Seed team identifies users’ real needs, and selects or abstracts a series of benchmarks based on these real needs and complex real-world scenarios to build a reliable evaluation system. Based on the reliable and forward-looking evaluation system, Seed2.0 focuses on solving long-tail knowledge problems and complex instruction following problems, thereby enhancing the reliability of the model in complex and long-range real-world tasks. In addition, Seed2.0 has world-leading reasoning intelligence, visual understanding capabilities, and search capabilities, which meet the most real needs of a large number of users. The model card provides a large number of real use cases to prove that the Seed2.0 model begins to have the ability to handle initial complex real-world tasks, thus bringing more value to hundreds of millions of users.

## References

[1] Linxi Fan, Guanzhi Wang, Yunfan Jiang, Ajay Mandlekar, Yuncong Yang, Haoyi Zhu, Andrew Tang, De-An Huang, Yuke Zhu, and Anima Anandkumar. . , page arXiv:2206.08853, June 2022.

[2] Minyang Tian, Luyu Gao, Shizhuo Dylan Zhang, Xinan Chen, Cunwei Fan, Xuefei Guo, Roland Haas, Pan Ji, Kittithat Krongchon, Yao Li, Shengyan Liu, Di Luo, Yutao Ma, Hao Tong, Kha Trinh, Chenyu Tian, Zihan Wang, Bohao Wu, Yanyu Xiong, Shengzhu Yin, Minhui Zhu, Kilian Lieret, Yanxin Lu, Genglin Liu, Yufeng Du, Tianhua Tao, Ofir Press, Jamie Callan, Eliu Huerta, and Hao Peng. . , page arXiv:2407.13168, July 2024.

[3] Zeyao Ma, Bohan Zhang, Jing Zhang, Jifan Yu, Xiaokang Zhang, Xiaohan Zhang, Sijia Luo, Xi Wang, and Jie Tang. . , page arXiv:2406.14991, June 2024.

[4] Chenchen Zhang, Yuhang Li, Can Xu, Jiaheng Liu, Ao Liu, Changzhi Zhou, Ken Deng, Dengpeng Wu, Guanhua Huang, Kejiao Li, Qi Yi, Ruibin Xiong, Shihui Hu, Yue Zhang, Yuhao Jiang, Zenan Xu, Yuanxing Zhang, Wiggin Zhou, Chayse Zhou, and Fengzong Lian. . , page arXiv:2507.04952, July 2025.

[5] Samuel Stevens. . , page arXiv:2511.16315, November 2025.

[6] Shanghaoran Quan, Jiaxi Yang, Bowen Yu, Bo Zheng, Dayiheng Liu, An Yang, Xuancheng Ren, Bofei Gao, Yibo Miao, Yunlong Feng, Zekun Wang, Jian Yang, Zeyu Cui, Yang Fan, Yichang Zhang, Binyuan Hui, and Junyang Lin. . , page arXiv:2501.01257, January 2025.

[7] Shilong Li, Xingyuan Bu, Wenjie Wang, Jiaheng Liu, Jun Dong, Haoyang He, Hao Lu, Haozhe Zhang, Chenchen Jing, Zhen Li, Chuanhao Li, Jiayi Tian, Chenchen Zhang, Tianhao Peng, Yancheng He, Jihao Gu, Yuanxing Zhang, Jian Yang, Ge Zhang, Wenhao Huang, Wangchunshu Zhou, Zhaoxiang Zhang, Ruizhe Ding, and Shilei Wen. . , page arXiv:2508.13186, August 2025.

[8] Manasi Sharma, Chen Bo Calvin Zhang, Chaithanya Bandi, Clinton Wang, Ankit Aich, Huy Nghiem, Tahseen Rabbani, Ye Htet, Brian Jang, Sumana Basu, Aishwarya Balwani, Denis Peskoff, Marcos Ayestaran, Sean M. Hendryx, Brad Kenstler, and Bing Liu. . , page arXiv:2511.07685, November 2025.

[9] Samuel Miserendino, Michele Wang, Tejal Patwardhan, and Johannes Heidecke. , page arXiv:2502.12115, February 2025.

[10] Thinh Pham, Nguyen Nguyen, Pratibha Zunjare, Weiyuan Chen, Yu-Min Tseng, and Tu Vu. . , page arXiv:2506.01062, June 2025.

[11] Zijian Wu, Xiangyan Liu, Xinyuan Zhang, Lingjun Chen, Fanqing Meng, Lingxiao Du, Yiran Zhao, Fanshi Zhang, Yaoqi Ye, Jiawei Wang, Zirui Wang, Jinjie Ni, Yufan Yang, Arvin Xu, and Michael Qizhe Shieh. . , page arXiv:2509.24002, September 2025.

[12] Minh V. T. Thai, Tue Le, Dung Nguyen Manh, Huy Phan Nhat, and Nghi D. Q. Bui. . , page arXiv:2512.18470, December 2025.

[13] Shihan Dou, Ming Zhang, Zhangyue Yin, Chenhao Huang, Yujiong Shen, Junzhe Wang, Jiayi Chen, Yuchen Ni, Junjie Ye, Cheng Zhang, Huaibing Xie, Jianglu Hu, Shaolei Wang, Weichao Wang, Yanling Xiao, Yiting Liu, Zenan Xu, Zhen Guo, Pluto Zhou, Tao Gui, Zuxuan Wu, Xipeng Qiu, Qi Zhang, Xuanjing Huang, Yu-Gang Jiang, Di Wang, and Shunyu Yao. . , page arXiv:2602.03587, February 2026.

[14] Shuangshuang Ying, Zheyu Wang, Yunjian Peng, Jin Chen, Yuhao Wu, Hongbin Lin, Dingyu He, Siyi Liu, Gengchen Yu, YinZhu Piao, Yuchen Wu, Xin Gui, Zhongyuan Peng, Xin Li, Xeron Du, Libo Qin, YiXin Cao, Ge Zhang, and Stephen Huang. . , page arXiv:2601.21937, January 2026.

[15] ARC Prize. Arc agi: The \$1 million artificial general intelligence prize. https://arcprize.org/arc-agi/1/, 2024.

[16] T. F. Bloom. Erdős problem \#1051.

[17] Guo Chen, Yicheng Liu, Yifei Huang, Baoqi Pei, Jilan Xu, Yuping He, Tong Lu, Yali Wang, and Limin Wang. Cg-bench: Clue-grounded question answering benchmark for long video understanding. In *The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025*, 2025.

[18] Jian Yang, Wei Zhang, Yizhi Li, Shawn Guo, Haowen Wang, Aishan Liu, Ge Zhang, Zili Wang, Zhoujun Li, Xianglong Liu, and Weifeng Lv. . , page arXiv:2512.19424, December 2025.

[19] Zhicheng Zheng, Xin Yan, Zhenfang Chen, Jingzhou Wang, Qin Zhi Eddie Lim, Joshua B. Tenenbaum, and Chuang Gan. Contphy: Continuum physical concept learning and reasoning from videos. In *Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024*, volume 235 of *Proceedings of Machine Learning Research*, pages 61526–61558, 2024.

[20] Yiming Liang, Yizhi Li, Yantao Du, Ge Zhang, Jiayi Zhou, Yuchen Wu, Yinzhu Piao, Denghui Cao, Tong Sun, Ziniu Li, Li Du, Bo Lei, Jiaheng Liu, Chenghua Lin, Zhaoxiang Zhang, Wenhao Huang, and Jiajun Zhang. . , page arXiv:2512.24867, December 2025.

[21] Yilun Zhao, Haowei Zhang, Lujing Xie, Tongyan Hu, Guo Gan, Yitao Long, Zhiyuan Hu, Weiyuan Chen, Chuhan Li, Zhijian Xu, Chengye Wang, Ziyao Shangguan, Zhenwen Liang, Yixin Liu, Chen Zhao, and Arman Cohan. measuring expert-level multi-discipline video understanding. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025*, pages 8475–8489, 2025.

[22] Zikui Cai, Andrew Wang, Anirudh Satheesh, Ankit Nakhawa, Hyunwoo Jae, Keenan Powell, Minghui Liu, Neel Jay, Sungbin Oh, Xiyao Wang, Yongyuan Liang, Tom Goldstein, and Furong Huang. A programmatically controllable video benchmark to stress-test multimodal reasoning. , abs/2506.05523, 2025.

[23] Aaron Chatterji, Thomas Cunningham, David J Deming, Zoe Hitzig, Christopher Ong, Carl Yan Shan, and Kevin Wadman. How people use chatgpt. Working Paper 34255, National Bureau of Economic Research, September 2025.

[24] Ziyao Shangguan, Chuhan Li, Yuxuan Ding, Yanan Zheng, Yilun Zhao, Tesca Fitzgerald, and Arman Cohan. assessing visual temporal reasoning capabilities in multimodal foundation models. In *The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025*, 2025.

[25] Yuanxin Liu, Shicheng Li, Yi Liu, Yuxiang Wang, Shuhuai Ren, Lei Li, Sishuo Chen, Xu Sun, and Lu Hou. Tempcompass: Do video llms really understand videos? In Lun-Wei Ku, Andre Martins, and Vivek Srikumar, editors, *Findings of the Association for Computational Linguistics, ACL 2024, Bangkok, Thailand and virtual meeting, August 11-16, 2024*, pages 8731–8772. Association for Computational Linguistics, 2024.

[26] Wentao Ma, Weiming Ren, Yiming Jia, Zhuofeng Li, Ping Nie, Ge Zhang, and Wenhu Chen. Videoeval-pro: Robust and realistic long video understanding evaluation. , abs/2505.14640, 2025.

[27] Junhao Cheng, Yuying Ge, Teng Wang, Yixiao Ge, Jing Liao, and Ying Shan. Video-holmes: Can MLLM think like holmes for complex video reasoning? , abs/2505.21374, 2025.

[28] Niki Amini-Naieni, Kiana Amini-Naieni, Tengda Han, and Andrew Zisserman. Open-world text-specified object counting. , 2023.

[29] Anthropic. The anthropic economic index: January 2026 report on ai work task evolution. Technical report, Anthropic, 2026.

[30] Mislav Balunović, Jasper Dekoninck, Ivo Petrov, Nikola Jovanović, and Martin Vechev. Matharena: Evaluating llms on uncontaminated math competitions. , 2025.

[31] Victor Barres, Honghua Dong, Soham Ray, Xujie Si, and Karthik Narasimhan. $\tau^2$-bench: Evaluating conversational agents in a dual-control environment. , 2025.

[32] Chase Brower. Visual physics comprehension test, 2025.

[33] ByteDance-Seed. Beyondaime: Advancing math reasoning evaluation beyond high school olympiads. https://huggingface.co/datasets/ByteDance-Seed/BeyondAIME, 2025.

[34] Lin Chen, Jinsong Li, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Zehui Chen, Haodong Duan, Jiaqi Wang, Yu Qiao, Dahua Lin, et al. Are we on the right way for evaluating large vision-language models? , 37:27056–27087, 2024.

[35] Qiguang Chen, Libo Qin, Jinhao Liu, Dengyun Peng, Jiannan Guan, Peng Wang, Mengkang Hu, Yuhang Zhou, Te Gao, and Wanxiang Che. Towards reasoning era: A survey of long chain-of-thought for reasoning large language models. , 2025.

[36] Liang Chen, Weichu Xie, Yiyan Liang, Hongfeng He, Hans Zhao, Zhibo Yang, Zhiqi Huang, Haoning Wu, Haoyu Lu, Yiping Bao, et al. Babyvision: Visual reasoning beyond language. , 2026.

[37] Long Cheng, Jiafei Duan, Yi Ru Wang, Haoquan Fang, Boyang Li, Yushan Huang, Elvis Wang, Ainaz Eftekhar, Jason Lee, Wentao Yuan, et al. Pointarena: Probing multimodal grounding through language-guided pointing. , 2025.

[38] Xianfu Cheng, Wei Zhang, Shiwei Zhang, Jian Yang, Xiangyuan Guan, Xianjie Wu, Xiang Li, Ge Zhang, Jiaheng Liu, Yuying Mai, et al. Simplevqa: Multimodal factuality evaluation for multimodal large language models. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 4637–4646, 2025.

[39] Jingyao Li, Jingyun Wang, Molin Tan, Haochen Wang, Cilin Yan, Likun Shi, Jiayin Cai, Xiaolong Jiang, and Yao Hu. Crossvid: A comprehensive benchmark for evaluating cross-video reasoning in multimodal large language models. , abs/2511.12263, 2025.

[40] Chao Deng, Jiale Yuan, Pi Bu, Peijie Wang, Zhong-Zhi Li, Jian Xu, Xiao-Hui Li, Yuan Gao, Jun Song, Bo Zheng, et al. Longdocurl: a comprehensive multimodal long document benchmark integrating understanding, reasoning, and locating. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 1135–1159, 2025.

[41] Xiang Deng, Jeff Da, Edwin Pan, Yannis Yiming He, Charles Ide, Kanak Garg, Niklas Lauffer, Andrew Park, Nitin Pasari, Chetan Rane, et al. Swe-bench pro: Can ai agents solve long-horizon software engineering tasks? , 2025.

[42] Kaustubh Deshpande, Ved Sirdeshmukh, Johannes Baptist Mols, Lifeng Jin, Ed-Yeremai Hernandez-Cardona, Dean Lee, Jeremy Kritz, Willow E Primack, Summer Yue, and Chen Xing. Multichallenge: A realistic multi-turn conversation evaluation benchmark challenging to frontier llms. In *Findings of the Association for Computational Linguistics: ACL 2025*, pages 18632–18702, 2025.

[43] Jingzhe Ding, Shengda Long, Changxin Pu, Huan Zhou, Hongwan Gao, Xiang Gao, Chao He, Yue Hou, Fei Hu, Zhaojian Li, et al. Nl2repo-bench: Towards long-horizon repository generation evaluation of coding agents. , 2025.

[44] Mingxuan Du, Benfeng Xu, Chiwei Zhu, Xiaorui Wang, and Zhendong Mao. Deepresearch bench: A comprehensive benchmark for deep research agents. , 2025.

[45] Xinrun Du, Yifan Yao, Kaijing Ma, Bingli Wang, Tianyu Zheng, King Zhu, Minghao Liu, Yiming Liang, Xiaolong Jin, Zhenlin Wei, et al. Supergpqa: Scaling llm evaluation across 285 graduate disciplines. , 2025.

[46] Chiara Plizzari, Alessio Tonioni, Yongqin Xian, Achin Kulshrestha, and Federico Tombari. Omnia de egotempo: Benchmarking temporal understanding of multi-modal llms in egocentric videos. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025*, pages 24129–24138, 2025.

[47] Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A Smith, Wei-Chiu Ma, and Ranjay Krishna. Blink: Multimodal large language models can see but not perceive. In *European Conference on Computer Vision*, pages 148–166. Springer, 2024.

[48] Ling Fu, Zhebin Kuang, Jiajun Song, Mingxin Huang, Biao Yang, Yuzhe Li, Linghao Zhu, Qidi Luo, Xinyu Wang, Hao Lu, et al. Ocrbench v2: An improved benchmark for evaluating large multimodal models on visual text localization and reasoning. , 2024.

[49] Yu Gao, Haoyuan Guo, Tuyen Hoang, Weilin Huang, Lu Jiang, Fangyuan Kong, Huixia Li, Jiashi Li, Liang Li, Xiaojie Li, et al. Seedance 1.0: Exploring the boundaries of video generation models. , 2025.

[50] Google Cloud. Gemini enterprise: Release notes and workspace agent integration updates. Official Documentation, 2026.

[51] Tianrui Guan, Fuxiao Liu, Xiyang Wu, Ruiqi Xian, Zongxia Li, Xiaoyu Liu, Xijun Wang, Lichang Chen, Furong Huang, Yaser Yacoob, et al. Hallusionbench: an advanced diagnostic suite for entangled language hallucination and visual illusion in large vision-language models. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 14375–14385, 2024.

[52] Yunzhuo Hao, Jiawei Gu, Huichen Will Wang, Linjie Li, Zhengyuan Yang, Lijuan Wang, and Yu Cheng. Can mllms reason in multimodality? emma: An enhanced multimodal reasoning benchmark. , 2025.

[53] Wei He, Yueqing Sun, Hongyan Hao, Xueyuan Hao, Zhikang Xia, Qi Gu, Chengcheng Han, Dengchang Zhao, Hui Su, Kefeng Zhang, et al. Vitabench: Benchmarking llm agents with versatile interactive tasks in real-world applications. , 2025.

[54] Liang Hu, Jianpeng Jiao, Jiashuo Liu, Yanle Ren, Zhoufutu Wen, Kaiyuan Zhang, Xuanliang Zhang, Xiang Gao, Tianci He, Fei Hu, et al. Finsearchcomp: Towards a realistic, expert-level evaluation of financial search and reasoning. , 2025.

[55] Jen-Tse Huang, Dasen Dai, Jen-Yuan Huang, Youliang Yuan, Xiaoyuan Liu, Wenxuan Wang, Wenxiang Jiao, Pinjia He, and Zhaopeng Tu. Visfactor: Benchmarking fundamental visual cognition in multimodal large language models. , 2025.

[56] Yichen Huang and Lin F Yang. Winning gold at imo 2025 with a model-agnostic verification-and-refinement pipeline. , 2025.

[57] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code. , 2024.

[58] Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik Narasimhan. Swe-bench: Can language models resolve real-world github issues? , 2023.

[59] DeepConsult Team. : A deep research benchmark for consulting and business queries. https://github.com/youdotcom-oss/ydc-deep-research-evals, 2025. GitHub repository.

[60] Yuan Liu, Haodong Duan, Yuanhan Zhang, Bo Li, Songyang Zhang, Wangbo Zhao, Yike Yuan, Jiaqi Wang, Conghui He, Ziwei Liu, et al. Mmbench: Is your multi-modal model an all-around player? In *European conference on computer vision*, pages 216–233. Springer, 2024.

[61] Joya Chen, Ziyun Zeng, Yiqi Lin, Wei Li, Zejun Ma, and Mike Zheng Shou. Livecc: Learning video LLM with streaming speech transcription at scale. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025*, pages 29083–29095, 2025.

[62] Haoning Wu, Dongxu Li, Bei Chen, and Junnan Li. Longvideobench: A benchmark for long-context interleaved video-language understanding. In *Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024*, 2024.

[63] Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. , 2023.

[64] Minh-Thang Luong, Dawsen Hwang, Hoang H Nguyen, Golnaz Ghiasi, Yuri Chervonyi, Insuk Seo, Junsu Kim, Garrett Bingham, Jonathan Lee, Swaroop Mishra, et al. Towards robust mathematical reasoning. In *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*, pages 35406–35430, 2025.

[65] Weihan Wang, Zehai He, Wenyi Hong, Yean Cheng, Xiaohan Zhang, Ji Qi, Shiyu Huang, Bin Xu, Yuxiao Dong, Ming Ding, and Jie Tang. Lvbench: An extreme long video understanding benchmark. , abs/2406.08035, 2024.

[66] Kaijing Ma, Xinrun Du, Yunran Wang, Haoran Zhang, Zhoufutu Wen, Xingwei Qu, Jian Yang, Jiaheng Liu, Minghao Liu, Xiang Yue, et al. Kor-bench: Benchmarking language models on knowledge-orthogonal reasoning tasks. , 2024.

[67] Yubo Ma, Yuhang Zang, Liangyu Chen, Meiqi Chen, Yizhu Jiao, Xinze Li, Xinyuan Lu, Ziyu Liu, Yan Ma, Xiaoyi Dong, et al. Mmlongbench-doc: Benchmarking long-context document understanding with visualizations. , 37:95963–96010, 2024.

[68] Ahmed Masry, Mohammed Saidul Islam, Mahir Ahmed, Aayush Bajaj, Firoz Kabir, Aaryaman Kartha, Md Tahmid Rahman Laskar, Mizanur Rahman, Shadikur Rahman, Mehrad Shahmohammadi, et al. Chartqapro: A more diverse and challenging benchmark for chart question answering. , 2025.

[69] Mike A Merrill, Alexander G Shaw, Nicholas Carlini, Boxuan Li, Harsh Raj, Ivan Bercovich, Lin Shi, Jeong Yeon Shin, Thomas Walshe, E Kelly Buchanan, et al. Terminal-bench: Benchmarking agents on hard, realistic tasks in command line interfaces. , 2026.

[70] Grégoire Mialon, Clémentine Fourrier, Thomas Wolf, Yann LeCun, and Thomas Scialom. Gaia: a benchmark for general ai assistants. In *The Twelfth International Conference on Learning Representations*, 2023.

[71] Arsha Nagrani, Sachit Menon, Ahmet Iscen, Shyamal Buch, Ramin Mehran, Nilpa Jha, Anja Hauth, Yukun Zhu, Carl Vondrick, Mikhail Sirotenko, Cordelia Schmid, and Tobias Weyand. evaluating complex video reasoning. , abs/2505.00681, 2025.

[72] Wenyi Hong, Yean Cheng, Zhuoyi Yang, Weihan Wang, Lefan Wang, Xiaotao Gu, Shiyu Huang, Yuxiao Dong, and Jie Tang. Motionbench: Benchmarking and improving fine-grained video motion understanding for vision language models. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025*, pages 8450–8460, 2025.

[73] Xiangyu Zeng, Kefan Qiu, Qingyu Zhang, Xinhao Li, Jing Wang, Jiaxin Li, Ziang Yan, Kun Tian, Meng Tian, Xinhai Zhao, Yi Wang, and Limin Wang. Streamforest: Efficient online video understanding with persistent event memory. , abs/2509.24871, 2025.

[74] OpenAI. The state of enterprise ai 2025: Adoption, depth, and workflow integration. Technical report, OpenAI, 2025.

[75] Linke Ouyang, Yuan Qu, Hongbin Zhou, Jiawei Zhu, Rui Zhang, Qunshu Lin, Bin Wang, Zhiyuan Zhao, Man Jiang, Xiaomeng Zhao, et al. Omnidocbench: Benchmarking diverse pdf document parsing with comprehensive annotations. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 24838–24848, 2025.

[76] Zhenpeng Huang, Xinhao Li, Jiaqi Li, Jing Wang, Xiangyu Zeng, Cheng Liang, Tao Wu, Xi Chen, Liang Li, and Limin Wang. Online video understanding: Ovbench and videochat-online. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025*, pages 3328–3338, 2025.

[77] Junbo Niu, Yifei Li, Ziyang Miao, Chunjiang Ge, Yuanhang Zhou, Qihao He, Xiaoyi Dong, Haodong Duan, Shuangrui Ding, Rui Qian, Pan Zhang, Yuhang Zang, Yuhang Cao, Conghui He, and Jiaqi Wang. Ovo-bench: How far is your video-llms from real-world online video understanding? In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025*, pages 18902–18913, 2025.

[78] Piotr Padlewski, Max Bain, Matthew Henderson, Zhongkai Zhu, Nishant Relan, Hai Pham, Donovan Ong, Kaloyan Aleksiev, Aitor Ormazabal, Samuel Phua, et al. Vibe-eval: A hard evaluation suite for measuring progress of multimodal language models. , 2024.

[79] Roni Paiss, Ariel Ephrat, Omer Tov, Shiran Zada, Inbar Mosseri, Michal Irani, and Tali Dekel. Teaching clip to count to ten. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 3170–3180, 2023.

[80] Shishir G. Patil, Huanzhi Mao, Charlie Cheng-Jie Ji, Fanjia Yan, Vishnu Suresh, Ion Stoica, and Joseph E. Gonzalez. The berkeley function calling leaderboard (bfcl): From tool use to agentic evaluation of large language models. In *Forty-second International Conference on Machine Learning*, 2025.

[81] Long Phan, Alice Gatti, Ziwen Han, Nathaniel Li, Josephina Hu, Hugh Zhang, Chen Bo Calvin Zhang, Mohamed Shaaban, John Ling, Sean Shi, et al. Humanity’s last exam. , 2025.

[82] Shi Qiu, Shaoyang Guo, Zhuo-Yang Song, Yunbo Sun, Zeyu Cai, Jiashen Wei, Tianyu Luo, Yixuan Yin, Haoxu Zhang, Yi Hu, et al. Phybench: Holistic evaluation of physical perception and reasoning in large language models. , 2025.

[83] Pooyan Rahmanzadehgervi, Logan Bolton, Mohammad Reza Taesiri, and Anh Totti Nguyen. Vision language models are blind. In *Proceedings of the Asian Conference on Computer Vision*, pages 18–34, 2024.

[84] XAI. Realworldqa. .

[85] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R Bowman. Gpqa: A graduate-level google-proof q&a benchmark. In *First Conference on Language Modeling*, 2024.

[86] Jonathan Roberts, Mohammad Reza Taesiri, Ansh Sharma, Akash Gupta, Samuel Roberts, Ioana Croitoru, Simion-Vlad Bogolin, Jialu Tang, Florian Langer, Vyas Raina, et al. Zerobench: An impossible visual benchmark for contemporary large multimodal models. , 2025.

[87] D. Guo et al. Seed1.5-vl technical report. , 2025.

[88] ByteDance Seed. Seed1.6. <https://seed.bytedance.com/en/seed1_6>, 2025. Accessed: 2026-02-08.

[89] ByteDance Seed. Introduction to techniques used in seed1.6. <https://seed.bytedance.com/en/blog/introduction-to-techniques-used-in-seed1-6>, 2025. Accessed: 2026-02-08.

[90] Seed-1.8 Model Card and Evaluation Overview. <https://lf3-static.bytednsdoc.com/obj/eden-cn/lapzild-tss/ljhwZthlaukjlkulzlp/research/Seed-1.8-Modelcard.pdf>, 2025. Accessed: 2026-02-xx.

[91] ByteDance Seed. Seed-coder open-sourced: Llm-based code data building method validated. <https://seed.bytedance.com/en/blog/seed-coder-open-sourced-llm-based-code-data-building-method-validated>, 2025. Accessed: 2026-02-08.

[92] ByteDance Seed. Seed research: Seed diffusion preview released — a diffusion language model delivering breakthrough 2,146 tokens/s inference speed. <https://seed.bytedance.com/blog/seed-research-seed-diffusion-preview-released-a-diffusion-language-model-delivering-breakthrough-2-146-tokens-s-inference-speed>, 2025. Accessed: 2026-02-08.

[93] ByteDance Seed. Seed diffusion: A large-scale diffusion language model with high-speed inference. <https://seed.bytedance.com/public_papers/seed-diffusion-a-large-scale-diffusion-language-model-with-high-speed-inference>, 2025. Accessed: 2026-02-08.

[94] ByteDance Seed. Seededit 3.0: Fast and high-quality generative image editing. <https://seed.bytedance.com/public_papers/seededit-3-0-fast-and-high-quality-generative-image-editing>, 2025. Accessed: 2026-02-08.

[95] ByteDance Seed. Seed-oss open-source models release. <https://seed.bytedance.com/en/blog/seed-oss-open-source-models-release>, 2025. Accessed: 2026-02-08.

[96] Jiangjie Chen, Wenxiang Chen, Jiacheng Du, Jinyi Hu, Zhicheng Jiang, Allan Jie, Xiaoran Jin, Xing Jin, Chenggang Li, Wenlei Shi, Zhihong Wang, Mingxuan Wang, Chenrui Wei, Shufa Wei, Huajian Xin, Fan Yang, Weihao Gao, Zheng Yuan, Tianyang Zhan, Zeyu Zheng, Tianxi Zhou, and Thomas Hanwen Zhu. Seed-prover 1.5: Mastering undergraduate-level theorem proving via learning from experience, 2025.

[97] ByteDance Seed. Seedream 3.0 text-to-image model technical report released. <https://seed.bytedance.com/blog/seedream-3-0-text-to-image-model-technical-report-released>, 2025. Accessed: 2026-02-08.

[98] Hui Shen, Taiqiang Wu, Qi Han, Yunta Hsieh, Jizhou Wang, Yuyue Zhang, Yuxin Cheng, Zijian Hao, Yuansheng Ni, Xin Wang, et al. Phyx: Does your model have the" wits" for physical reasoning? , 2025.

[99] Weikang Shi, Aldrich Yu, Rongyao Fang, Houxing Ren, Ke Wang, Aojun Zhou, Changyao Tian, Xinyu Fu, Yuxuan Hu, Zimu Lu, et al. Mathcanvas: Intrinsic visual chain-of-thought for multimodal mathematical reasoning. , 2025.

[100] Jingqun Tang, Qi Liu, Yongjie Ye, Jinghui Lu, Shu Wei, An-Lan Wang, Chunhui Lin, Hao Feng, Zhen Zhao, Yanjie Wang, et al. Mtvqa: Benchmarking multilingual text-centric visual question answering. In *Findings of the Association for Computational Linguistics: ACL 2025*, pages 7748–7763, 2025.

[101] Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, Michiel Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. , 2025.

[102] George Tsoukalas, Jasper Lee, John Jennings, Jimmy Xin, Michelle Ying, Yuxing Deng, and Zico Kolter. Putnambench: Evaluating neural theorem-provers on the putnam mathematical competition, 2024.

[103] Daniel Cores, Michael Dorkenwald, Manuel Mucientes, Cees G. M. Snoek, and Yuki M. Asano. Tvbench: Redesigning video-language evaluation. , abs/2410.07752, 2024.

[104] Jordy Van Landeghem, Rubèn Tito, Łukasz Borchmann, Michał Pietruszka, Pawel Joziak, Rafal Powalski, Dawid Jurkiewicz, Mickaël Coustaty, Bertrand Anckaert, Ernest Valveny, et al. Document understanding dataset and evaluation (dude). In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 19528–19540, 2023.

[105] Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, Peixian Chen, Yanwei Li, Shaohui Lin, Sirui Zhao, Ke Li, Tong Xu, Xiawu Zheng, Enhong Chen, Caifeng Shan, Ran He, and Xing Sun. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025*, pages 24108–24118, 2025.

[106] Kairui Hu, Penghao Wu, Fanyi Pu, Wang Xiao, Yuanhan Zhang, Xiang Yue, Bo Li, and Ziwei Liu. Video-mmmu: Evaluating knowledge acquisition from multi-discipline professional videos. , 2025.

[107] Yuanxin Liu, Kun Ouyang, Haoning Wu, Yi Liu, Lin Sui, Xinhao Li, Yan Zhong, Y. Charles, Xinyu Zhou, and Xu Sun. Videoreasonbench: Can mllms perform vision-centric complex video reasoning? , abs/2505.23359, 2025.

[108] Meng Cao, Pengfei Hu, Yingyao Wang, Jihao Gu, Haoran Tang, Haoze Zhao, Jiahua Dong, Wangbo Yu, Ge Zhang, Ian Reid, and Xiaodan Liang. Video simpleqa: Towards factuality evaluation in large video language models. , abs/2503.18923, 2025.

[109] Shenghao Fu, Qize Yang, Yuan-Ming Li, Yi-Xing Peng, Kun-Yu Lin, Xihan Wei, Jian-Fang Hu, Xiaohua Xie, and Wei-Shi Zheng. Vispeak: Visual instruction feedback in streaming videos. , abs/2503.12769, 2025.

[110] An Vo, Khai-Nguyen Nguyen, Mohammad Reza Taesiri, Vy Tuong Dang, Anh Totti Nguyen, and Daeyoung Kim. Vision language models are biased. , 2025.

[111] Zirui Wang, Mengzhou Xia, Luxi He, Howard Chen, Yitao Liu, Richard Zhu, Kaiqu Liang, Xindi Wu, Haotian Liu, Sadhika Malladi, et al. Charxiv: Charting gaps in realistic chart understanding in multimodal llms. , 37:113569–113697, 2024.

[112] Ke Wang, Junting Pan, Weikang Shi, Zimu Lu, Houxing Ren, Aojun Zhou, Mingjie Zhan, and Hongsheng Li. Measuring multimodal mathematical reasoning with math-vision dataset. , 37:95095–95169, 2024.

[113] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, et al. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. , 37:95266–95290, 2024.

[114] Fei Wang, Xingyu Fu, James Y Huang, Zekun Li, Qin Liu, Xiaogeng Liu, Mingyu Derek Ma, Nan Xu, Wenxuan Zhou, Kai Zhang, et al. Muirbench: A comprehensive benchmark for robust multi-image understanding. , 2024.

[115] Zihan Wang, Jiaze Chen, Zhicheng Liu, Markus Mak, Yidi Du, Geonsik Moon, Luoqi Xu, Aaron Tua, Kunshuo Peng, Jiayi Lu, et al. Aethercode: Evaluating llms’ ability to win in premier programming competitions. , 2025.

[116] Zhaowei Wang, Wenhao Yu, Xiyu Ren, Jipeng Zhang, Yu Zhao, Rohit Saxena, Liang Cheng, Ginny Wong, Simon See, Pasquale Minervini, et al. Mmlongbench: Benchmarking long-context vision-language models effectively and thoroughly. , 2025.

[117] Haochen Wang, Xiangtai Li, Zilong Huang, Anran Wang, Jiacong Wang, Tao Zhang, Jiani Zheng, Sule Bai, Zijian Kang, Jiashi Feng, et al. Traceable evidence enhanced visual grounded reasoning: Evaluation and methodology. , 2025.

[118] Fengxiang Wang, Hongzhen Wang, Zonghao Guo, Di Wang, Yulin Wang, Mingshuo Chen, Qiang Ma, Long Lan, Wenjing Yang, Jing Zhang, et al. Xlrs-bench: Could your multimodal llms understand extremely large ultra-high-resolution remote sensing imagery? In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 14325–14336, 2025.

[119] Zexuan Wang, Chenghao Yang, Yingqi Que, Zhenzhu Yang, Huaqing Yuan, Yiwen Wang, Zhengxuan Jiang, Shengjie Fang, Zhenhe Wu, Zhaohui Wang, Zhixin Yao, Jiashuo Liu, Jincheng Ren, Yuzhen Li, Yang Yang, Jiaheng Liu, Jian Yang, Zaiyuan Wang, Ge Zhang, Zhoufutu Wen, and Wenhao Huang. Worldtravel: A realistic multimodal travel-planning benchmark with tightly coupled constraints, 2026.

[120] Jason Wei, Zhiqing Sun, Spencer Papay, Scott McKinney, Jeffrey Han, Isa Fulford, Hyung Won Chung, Alex Tachard Passos, William Fedus, and Amelia Glaese. Browsecomp: A simple yet challenging benchmark for browsing agents. , 2025.

[121] Ryan Wong, Jiawei Wang, Junjie Zhao, Li Chen, Yan Gao, Long Zhang, Xuan Zhou, Zuo Wang, Kai Xiang, Ge Zhang, et al. Widesearch: Benchmarking agentic broad info-seeking. , 2025.

[122] Yijia Xiao, Edward Sun, Tianyu Liu, and Wei Wang. Logicvista: Multimodal llm logical reasoning benchmark in visual contexts. , 2024.

[123] Weiye Xu, Jiahao Wang, Weiyun Wang, Zhe Chen, Wengang Zhou, Aijun Yang, Lewei Lu, Houqiang Li, Xiaohua Wang, Xizhou Zhu, et al. Visulogic: A benchmark for evaluating visual reasoning in multi-modal large language models. , 2025.

[124] Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, and Hengshuang Zhao. Depth anything v2. , 37:21875–21911, 2024.

[125] Chenghao Yang, Yinbo Luo, Zhoufutu Wen, Qi Chu, Tao Gong, Longxiang Liu, Kaiyuan Zhang, Jianpeng Jiao, Ge Zhang, Wenhao Huang, et al. Mars-bench: A multi-turn athletic real-world scenario benchmark for dialogue evaluation. , 2025.

[126] Sihan Yang, Runsen Xu, Yiman Xie, Sizhe Yang, Mo Li, Jingli Lin, Chenming Zhu, Xiaochen Chen, Haodong Duan, Xiangyu Yue, et al. Mmsi-bench: A benchmark for multi-image spatial intelligence. , 2025.

[127] John Yang, Kilian Lieret, Carlos E. Jimenez, Alexander Wettig, Kabir Khandpur, Yanzhe Zhang, Binyuan Hui, Ofir Press, Ludwig Schmidt, and Diyi Yang. Swe-smith: Scaling data for software engineering agents, 2025.

[128] Shunyu Yao, Howard Chen, Austin W Hanjie, Runzhe Yang, and Karthik Narasimhan. Collie: Systematic construction of constrained text generation tasks. In *12th International Conference on Learning Representations, ICLR 2024*, 2024.

[129] Chun-Hsiao Yeh, Chenyu Wang, Shengbang Tong, Ta-Ying Cheng, Ruoyu Wang, Tianzhe Chu, Yuexiang Zhai, Yubei Chen, Shenghua Gao, and Yi Ma. Seeing from another perspective: Evaluating multi-view understanding in mllms. , 2025.

[130] Fangchen Yu, Haiyuan Wan, Qianjia Cheng, Yuchen Zhang, Jiacheng Chen, Fujun Han, Yulun Wu, Junchi Yao, Ruilizhen Hu, Ning Ding, et al. Hipho: How far are (m) llms from humans in the latest high school physics olympiad benchmark? , 2025.

[131] Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 9556–9567, 2024.

[132] Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, Ge Zhang, Huan Sun, et al. Mmmu-pro: A more robust multi-discipline multimodal understanding benchmark. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 15134–15186, 2025.

[133] Daoguang Zan, Zhirong Huang, Wei Liu, Hanwu Chen, Linhao Zhang, Shulin Xin, Lu Chen, Qi Liu, Xiaojian Zhong, Aoyan Li, et al. Multi-swe-bench: A multilingual benchmark for issue resolving. , 2025.

[134] Xinchen Zhang, Xiaoying Zhang, Youbin Wu, Yanbin Cao, Renrui Zhang, Ruihang Chu, Ling Yang, and Yujiu Yang. Generative universal verifier as multimodal meta-reasoner. , 2025.

[135] Qinyan Zhang, Xinping Lei, Ruijie Miao, Yu Fu, Haojie Fan, Le Chang, Jiafan Hou, Dingling Zhang, Zhongfei Hou, Ziqiang Yang, et al. Inverse ifeval: Can llms unlearn stubborn training conventions to follow real instructions? , 2025.

[136] Kaiyuan Zhang, Chenghao Yang, Zhoufutu Wen, Sihang Yuan, Qiuyue Wang, Chaoyi Huang, Guosheng Zhu, He Wang, Huawenyu Lu, Jianing Wen, et al. Mme-cc: A challenging multi-modal evaluation benchmark of cognitive capacity. , 2025.

[137] Zihan Zheng, Zerui Cheng, Zeyu Shen, Shang Zhou, Kaiyuan Liu, Hansen He, Dongruixuan Li, Stanley Wei, Hangyi Hao, Jianzhu Yao, et al. Livecodebench pro: How do olympiad medalists judge llms in competitive programming? , 2025.

[138] Peilin Zhou, Bruce Leon, Xiang Ying, Can Zhang, Yifan Shao, Qichen Ye, Dading Chong, Zhiling Jin, Chenxuan Xie, Meng Cao, et al. Browsecomp-zh: Benchmarking web browsing ability of large language models in chinese. , 2025.

[139] Enshen Zhou, Jingkun An, Cheng Chi, Yi Han, Shanyu Rong, Chi Zhang, Pengwei Wang, Zhongyuan Wang, Tiejun Huang, Lu Sheng, et al. Roborefer: Towards spatial referring with reasoning in vision-language models for robotics. , 2025.

[140] Yuhao Zhou, Yiheng Wang, Xuming He, Ruoyao Xiao, Zhiwei Li, Qiantai Feng, Zijie Guo, Yuejin Yang, Hao Wu, Wenxuan Huang, et al. Scientists’ first exam: Probing cognitive abilities of mllm via perception, understanding, and reasoning. , 2025.

[141] Junting Zhou, Jin Chen, Linfeng Hao, Denghui Cao, Zheyu Wang, Qiguang Chen, Chaoyou Fu, Jiaze Chen, Yuchen Wu, Ge Zhang, Mingxuan Wang, Wenhao Huang, and Tong Yang. Babe: Biology arena benchmark, 2026.

[142] Liya Zhu, Peizhuang Cong, Aowei Ji, Wenya Wu, Jiani Hou, Chunjie Wu, Xiang Gao, Jingkai Liu, Zhou Huan, Xuelei Sun, et al. Lpfqa: A long-tail professional forum-based benchmark for llm evaluation. , 2025.

[143] Chengke Zou, Xingang Guo, Rui Yang, Junyu Zhang, Bin Hu, and Huan Zhang. Dynamath: A dynamic visual benchmark for evaluating mathematical reasoning robustness of vision language models. , 2024.

# 7 Contributors

The authors are listed in alphabetical order by their first names. Some names refer to the authors’ internal aliases at the company.

2

Allan Jie\
Anwen Hu\
Aoyan Li\
Astor Wu\
Baihan Shu\
Baisheng Li\
Baizhou Huang\
Banggu Wu\
Baoquan Zhong\
Bencheng Liao\
Benedict Tay\
Benjamin Koo\
Bin Jia\
Bin Liu\
Binguo Bao\
Bingrui Li\
Bo Chen\
Bo Li\
Bo Liu\
Bo Xu\
Bole Ma\
Bowen Li\
Bowen Xiao\
Buzz Cai\
Caiping Lyu\
Can Zhang\
Chandler Nie\
Chang Sun\
Chang Tan\
Chang Yan\
Changxin Pu\
Changya Chen\
Changyue Liao\
Chao He\
Chao Li\
Chao Wang\
Chao Xin\
Chao Yao\
Chaomo Li\
Chaoyi Deng\
Chaoyi Huang\
Chaoyi Zhang\
Charles Chi\
Chen Dun\
Chen Fu\
Chen Mao\
Chen Zheng\
Cheng Chen\
Cheng Li\
Cheng Lin\
Cheng Luo\
Cheng Ren\
Chenggang Li\
Chengqi Zhao\
Chengquan Jiang\
Chengye Li\
Chengyi Wang\
Chengyin Xu\
Chenhui Huang\
Chenjie Jia\
Chenrui Wei\
Chenxiao Liu\
Chenxin Li\
Chenyuan Wang\
Chi Zhang\
Chongyu Fan\
Chun Tao\
Chundian Liu\
Chunjie Chang\
Chunlei Han\
Cong Xie\
Cong Yue\
Daoguang Zan\
Defa Zhu\
Delin Cen\
Di Chen\
Di Wu\
Diandian Gu\
Dingguo Shen\
Dong Guo\
Dong Wang\
Donghong Zhong\
Dongqing Li\
Dongyu Xu\
Dongzhi Jiang\
Evan Huang\
Faming Wu\
Fan Sun\
Fan Wu\
Fan Xia\
Fan Yang\
Fan Zhao\
Fangjian Wu\
Fangkai Jiao\
Fangzhi Xu\
Fanxin Li\
Feifan Wu\
Feng Gu\
Feng He\
Feng Jiang\
Gaohong Liu\
Ge Zhang\
Guang Shi\
Guanlin Liu\
Guanting Dong\
Guanxiao He\
Guanyu Feng\
Guhao Feng\
Guocheng Niu\
Guodong Li\
Guoxu Wang\
Hanbin Wang\
Hang Zhu\
Hanna Seah\
Hanshi Sun\
Hanshuang Tong\
Hantao Huang\
Hao Li\
Hao Wang\
Hao Yu\
Hao Zhong\
Haobin Chen\
Haocheng Luo\
Haodong Duan\
Haodong Wang\
Haoli Chen\
Haojie Duanmu\
Haojie Pan\
Haojun Wang\
Haoming Wang\
Haoran Que\
Haotian Zhou\
Haoxun He\
Haoxun Zhan\
Haoyang Zou\
He He\
He Sun\
He Zhang\
Heng Ji\
Hequan Zhang\
Hong Zeng\
Hongbin Ren\
Hongkai Li\
Hongmin Chen\
Hongpeng Guo\
Hongrun Li\
Hongwan Gao\
Hongxi Zhang\
Hongyi Guo\
Hongyu Zhu\
Hongzhi Huang\
Hongzhi Ma\
Houmin Wei\
Hua Ding\
Hua Zheng\
Huaizheng Zhang\
Huajian Xin\
Huan Yu\
Huan Yuan\
Huan Zhou\
Huanang Gao\
Huanle Han\
Huanzhang Dou\
Huiyao Shu\
Huiyun Yang\
Huizhuo Yuan\
Jerry He\
Ji Luo\
Jiacai Liu\
Jiacheng Du\
Jiacheng Yang\
Jiahao Gong\
Jiahui Dai\
Jiahui Wu\
Jialong Wu\
Jiameng Huang\
Jian Wang\
Jian Yuan\
Jianbin Yang\
Jianfeng Wang\
Jianguo Mao\
Jianhua Zhu\
Jianhui Duan\
Jianian Yin\
Jianing Shi\
Jianqiao Lu\
Jianwen Yan\
Jianyu Jiang\
Jianzhe Xiao\
Jiajun Shi\
Jiawei Wu\
Jiaxing Ding\
Jiaying Meng\
Jiazhan Feng\
Jiaze Chen\
Jiazun Chen\
Jihao Liu\
Jin Chen\
Jin Ma\
Jing Liu\
Jingchang Qin\
Jinghan Zhang\
Jinglong Shi\
Jingji Chen\
Jingjia Huang\
Jingjing Xu\
Jingkai Liu\
Jingqiao Wu\
Jingyuan Hu\
Jingyuan Zhang\
Jingzhe Ding\
Jingzhe Tang\
Jingzhe Xu\
Jinhan Li\
Jinhao Jiang\
Jinsong Chen\
Jinxiang Meng\
Jinxin Chi\
Jinyi Hu\
Joya Chen\
Jun Wang\
Jun Yuan\
Junbo Niu\
Juncheng Wan\
Junda Feng\
Junhao Deng\
Junjie Fang\
Junjie Huang\
Junjie Zhao\
Junting Lu\
Junting Zhou\
Junyang Zhang\
Kai Hua\
Kai Liu\
Kai Shen\
Kai Xiang\
Kaihua Jiang\
Kailin Wang\
Kaiwen Yang\
Kaixuan Huang\
Kaiyuan Chen\
Kaiyuan Zhang\
Kang Lei\
Ke Bao\
Ke Shen\
Ke Xu\
Kefan Su\
Kerui Xu\
Keyu Li\
Keyu Pan\
Kiyoshi Guo\
Kun Dong\
Kun Han\
Kun Zhang\
Kunfang Zhang\
Lei Li\
Lei Wang\
Lei Xiong\
Lei Zuo\
Leqi Shen\
Li Chen\
Li Han\
Li-wen Chang\
Liancheng Shen\
Liang Fang\
Liangliang Wang\
Lianghui Zhu\
Liangqiang Chen\
Liangwei Tao\
Lianqiang Li\
Liang Xiang\
Lin Chen\
Lin Yan\
Lin Zhang\
Linfei Xu\
Lingjun Liu\
Lingshen He\
Liping Yuan\
Lishu Luo\
Liuyang Gui\
Liya Zhu\
Liyan Zheng\
Liyi Li\
Liying Chi\
Longxiang Liu\
Lu Liu\
Luoxin Chen\
Luyang Huang\
Luyang Liu\
Lvshuai Cao\
Maoyu Cheng\
Meixuan Zhang\
Mengyang Zhang\
Mengyao Zhang\
Mengyun Liu\
Ming Cheng\
Ming Ding\
Ming Yang\
Mingcong Han\
Mingheng Wu\
Minghui Yu\
Mingren Yin\
Mingxin Huang\
Mingxuan Wang\
Mingyang Chen\
Mingyang Ren\
Mingzhe Gao\
Minrui Gui\
Minrui Wang\
Mofan Zhang\
Muyao Li\
Na Mou\
Na Zhou\
Nan Wang\
Nianning Liang\
Ning Dai\
Niuniu Li\
Nur Fatehah Binte Salim\
Pan Xu\
Pan Yang\
Peibin Chen\
Peiheng Zhou\
Peitian Zhang\
Peiyu Fang\
Peiyuan Feng\
Peng Liu\
Peng Sun\
Peng Wang\
Peng Zou\
Pengfei Chen\
Pengfei Liu\
Pengfei Wu\
Pengfei Xian\
Penghao Huang\
Pengpeng He\
Pengyu Shan\
Peter Yu\
Ping Ge\
Ping Liu\
Qi Hou\
Qi Liu\
Qi Lu\
Qian Zhang\
Qifan Yang\
Qiguang Chen\
Qilin Tian\
Qing Deng\
Qinghao Ye\
Qingshan Zhang\
Qingshui Gu\
Qingxin Han\
Qingyan Guo\
Qingyao Shuai\
Qingyu Guo\
Qingyue Zhao\
Qinlong Wang\
Qinyu Luo\
Qiting Tan\
Qiuping Li\
Qiushi He\
Qiyang Min\
Qixiang Chen\
Qiying Yu\
Quan Ding\
Quanquan Gu\
Ran Yan\
Renjie Zheng\
Renming Pang\
Renrui Zhang\
Riwei Chen\
Rong Zhao\
Ru Zhang\
Rui Gan\
Rui Qian\
Rui Wang\
Rui Yang\
Ruilong Ma\
Ruixin Hong\
Ruiying Wang\
Ruofei Zhu\
Rupeng Tian\
Ruyang Liu\
Shwai He\
Shaojie Yuan\
Shaopeng Zhang\
Shaowen Wang\
Shaoyang Guo\
Shen Yan\
Shen Yan\
Shen Zhao\
Shicheng Xu\
Shihao Liang\
Shijie Wang\
Shijue Huang\
Shilong Li\
Shirong Ni\
Shiting Huang\
Shixiong Zhao\
Shuai Peng\
Shuai Wang\
Shuaishuai Guo\
Shuang Wu\
Shuang Wu\
Shuangye Li\
Shuangzhi Wu\
Shufa Wei\
Shufan Liu\
Shuguang Wang\
Shuhan Chang\
Shuhan Huang\
Shulin Xin\
Shunjie Zhou\
Shuo Xin\
Shuwen Lu\
Sicheng Li\
Sida Zhao\
Sihan Jiang\
Sihang Yuan\
Sijin Wu\
Siliang Zeng\
Sining Zhu\
Siyan Chen\
Siyao Liu\
Siyu Li\
Siyu Yuan\
Siyuan He\
Siyuan Qiao\
Size Zheng\
Song Yu\
Songhua Cai\
Songtai Dai\
Tao Sun\
Tao Wang\
Tengfei Han\
Thomas Zhu\
Tian Lan\
Tianhan Yang\
Tianhao Yang\
Tianheng Cheng\
Tianqi Zhang\
Tianren Feng\
Tianshun Xing\
Tianxi Zhou\
Tianyang Zhan\
Tianyu Lu\
Tianyue Ou\
Tiantian Fan\
Ting Huang\
Tingfeng Ruan\
Tingting Ma\
Tingting Zhang\
Tingyu Zhang\
Titouan Duston\
Tong Liu\
Wanjun Zhong\
Wei Jia\
Wei Li\
Wei Wang\
Wei Weng\
Weihao Gao\
Weiqi Feng\
Weiqiang Lou\
Weiran Shi\
Weiwei Liu\
Weize Chen\
Wen Heng\
Wen Zhang\
Wenchang Ma\
Wenhao Hao\
Wenhao Huang\
Wenhui Yang\
Wenjia Zhu\
Wenlei Bao\
Wenlei Shi\
Wenlong Wu\
Wenqi Fu\
Wenqi Wang\
Wenqian Wang\
Wenxiang Chen\
Wenxiao Wang\
Wenxuan Liu\
Wenya Wu\
Wenyuan Xu\
Wenzhi Wang\
Xi Chen\
Xi Huang\
Xi Wang\
Xi Yang\
Xia Xiao\
Xiang Geng\
Xiang Li\
Xiang Li\
Xiang Long\
Xiang Luo\
Xiangcheng Zhang\
Xiangkun Yin\
Xiangpeng Wei\
Xiangrui Yin\
Xiangxiang Zhang\
Xiantao Zhang\
Xiao Li\
Xiao Liu\
Xiao Zhang\
Xiaobo Qin\
Xiaobo Zhao\
Xiaochen Zuo\
Xiaoguang Hua\
Xiaohan Ding\
Xiaojian Zhong\
Xiaojun Xiao\
Xiaolong Chang\
Xiaonan Qu\
Xiaopeng Liu\
Xiaoran Jin\
Xiaoran Zhang\
Xiaoying Jia\
Xiaoying Zhang\
Xiaoyun Xie\
Xiaoyun Zhi\
Ximing Yang\
Xin Jin\
Xin Mao\
Xin Zhang\
Xinchen Zhang\
Xincheng Yin\
Xing Jin\
Xing Ye\
Xingwei Qu\
Xingyan Bin\
Xinhao Li\
Xinjie Chen\
Xinlongyi Gao\
Xinnian Liang\
Xintong Hao\
Xinyan Chen\
Xinyi Chen\
Xinyi Zhai\
Xinyi Zhang\
Xinyi Zhang\
Xinyong Yang\
Xinyu Ma\
Xinyu Yang\
Xingyuan Bu\
Xiongcai Luo\
Xuan Chu\
Xuanrun Zhang\
Xuantong Zhong\
Xuanwei Zhang\
Xuegui Zheng\
Xueting Zhang\
Xueyu Wu\
Xujing Li\
Yahe Li\
Yan Chi\
Yan Gao\
Yan Liu\
Yan Xu\
Yanbin Cao\
Yanbo Liang\
Yang Chen\
Yang Sun\
Yang Sun\
Yang Wang\
Yang Yu\
Yang Zhao\
Yanghua Peng\
Yangjun Wu\
Yangrui Chen\
Yanjia Li\
Yantao Du\
Yanting Chen\
Yanwei Li\
Yanxin Tan\
Yanxu Hu\
Yanyue Xie\
Yanying Zhou\
Yao Luo\
Yaohui Wang\
Ye Liu\
Yeju Zhou\
Yi Cheng\
Yi Lin\
Yi Luo\
Yibin Li\
Yichi Zhang\
Yichi Zhou\
Yichong Leng\
Yidi Du\
Yifan Du\
Yifeng Liu\
Yihao Zhang\
Yijun He\
Yike Yuan\
Yikuan Xia\
Yilan Wang\
Yiming Zhou\
Yimu Jin\
Yingping Zhang\
Yingshuan Song\
Yining Ye\
Yinzhu Piao\
Yiqing Zhou\
Yirong Chen\
Yiwei Gu\
Yixuan Liu\
Yiyuan Ma\
Yiyuan Zhang\
Yong Shan\
Yong’an Xiang\
Yonghui Wu\
Yongjian You\
Yongqiang Zhang\
Yongshuai Li\
Yongtao Zhang\
Yongxin Zhang\
Yihua Zhang\
Yiran Wang\
Yongzhen Yao\
Youbin Wu\
Youjie Li\
Youqiang Zhou\
Yu Bao\
Yu Liu\
Yu Shen\
Yu Yue\
Yuan Shen\
Yuanfan Li\
Yuanmeng Zhang\
Yuanqiang Liu\
Yuanxun Deng\
Yueyang Wang\
Yubin Xie\
Yucheng Lu\
Yucheng Wu\
Yuchen Wu\
Yudi Zou\
Yudong Liu\
Yue Gao\
Yue Ling\
Yue Pan\
Yue Su\
Yuekun Guo\
Yuezihan Jiang\
Yufan Jiang\
Yufan Song\
Yuhan Li\
Yuhan Liu\
Yuhao Jiang\
Yuhao Wu\
Yuhong Yang\
Yuhua Jiang\
Yuhui Li\
Yujia Gao\
Yujia Qin\
Yujie Xing\
Yujin Li\
Yun Yang\
Yun Zhang\
Yunkai Li\
Yunshui Li\
Yuntao Liu\
Yunqi Xu\
Yunyu Liu\
Yuqian Fu\
Yuqian Hu\
Yuqiao Xian\
Yuqing Sun\
Yurui Ren\
Yutuan Ma\
Yuting Gu\
Yuwei Fu\
Yuwei Zhang\
Yuwen Xiong\
Yuxiao Xu\
Yuze Wang\
Yuzhe Yang\
Yuzhong Wang\
Zanbo Wang\
Zehua Hong\
Zehua Wang\
Zehui Chen\
Zelin Guo\
Zengzhi Wang\
Zerui Shi\
Zewei Sun\
Zexuan Wang\
Zeyang Zhang\
Zeyi Sun\
Zeyi Wu\
Zeyu Yang\
Zeyu Zheng\
Zhangzheng You\
Zhangyi Huang\
Zhao Cai\
Zhao Li\
Zhaojian Li\
Zhaowei Wang\
Zhaoxi Wu\
Zhaoyue Zha\
Zhe Li\
Zhe Liu\
Zhe Nan\
Zhe Qiu\
Zhecheng An\
Zhehui Zhao\
Zhekun Zhang\
Zhelun Shi\
Zhen Ju\
Zhen Ma\
Zheng Yuan\
Zheng Zhang\
Zheng Zhong\
Zhenbo Sun\
Zhenghui Kang\
Zhenpeng Li\
Zhenwei Su\
Zhenyu He\
Zhenyu Li\
Zherui Liu\
Zhexi Zhang\
Zhi Chen\
Zhi Zhang\
Zhicheng Liu\
Zhicheng Yang\
Zhichao Zhou\
Zhihao Bai\
Zhihao Zhao\
Zhihong Wang\
Zhihuan Yuan\
Zhipeng Li\
Zhiqi Lin\
Zhiqian Zhou\
Zhiqiang Liu\
Zhiteng Li\
Zhixin Yao\
Zhiyao Luo\
Zhiyong Wu\
Zhiyuan Zeng\
Zhongkai Zhao\
Zhongwen Xu\
Zhongxiang Chen\
Zhuang Jia\
Zhuolin Zheng\
Zhuoyue Xiao\
Ziheng Wang\
Zihan Wang\
Zihan Wang\
Zihao Cheng\
Zihao Huang\
Zihao Liu\
Zihao Wang\
Zikun Li\
Zimeng Huang\
Zimeng Zhao\
Zining Huang\
Ziqing Fan\
Ziqiang Pei\
Zixin Su\
Zixuan Wang\
Zixuan Wang\
Ziyang Wu\
Ziwen Xu\
Ziyi Guan\
Ziyi Zhang\
Ziyu Zhu\
Ziyue Huang\
Ziyuan Feng\
Ziyun Wei\
Zuo Wang\
Zuo Wang\
Zujie Liang\
Zuquan Song\

# A FreeCAD Parametric Modeling: GUI Agent Case Study

## A.1 Task Overview

**Task:** Using FreeCAD 1.0.2, create a parametric solid model consisting of:

1.  A cylindrical base: **Diameter Ø80mm, Height 40mm**

2.  A rectangular boss on top: **50mm × 30mm × 20mm**

**Goal:** Calculate and verify the final solid’s volume and surface area using Python scripting.

**Environment:** FreeCAD 1.0.2 on Ubuntu (Chinese interface, unit: mm)

## A.2 Complete Workflow Visualization

Figure 19 illustrates the key milestones of the 96-step modeling process, from software initialization to programmatic verification. The agent successfully navigated through multiple interface challenges, demonstrating robust error recovery and systematic problem-solving capabilities.

![](images/834378a957fd77369a8854a67f3be53ab72fe7f6d2da7db4582a6012fb2658b7.webp)

Figure 19: Key milestones in the FreeCAD modeling workflow. The workflow consists of nine critical phases: (1) Software launch and configuration, (2) Sketch creation with geometric constraints, (3) First pad extrusion, (4) Top face selection, (5-6) Secondary feature creation, (7) Surface selection for scripting, (8) Python console execution, and (9) Final verification results (**Volume: 231061.93 mm³, Surface Area: 23306.19 mm²**).

## A.3 Detailed Execution Trace

Below we present key reasoning traces from selected critical steps, highlighting the agent’s decision-making process and error recovery strategies.

### Phase 1: Software Initialization (Steps 1-8)

**Step 1:** First need to open FreeCAD software. On Ubuntu system, should **click the bottom-left nine-grid icon** (applications menu) to find and launch FreeCAD. Current desktop sidebar doesn’t show FreeCAD icon, so first open the application list.

**Step 2-3:** Previous clicks on the nine-grid icon had no response, possibly due to inaccurate click position. Need to **click again at the exact center of the icon** to trigger the application list expansion.

**Step 4:** Now the application list shows the FreeCAD icon with red and blue "F" logo. Need to **double-click it** to launch FreeCAD software and begin the modeling task.

**Step 6-8:** FreeCAD startup complete, showing welcome interface. Need to set language to Chinese. **Click Language dropdown → Select "Simplified Chinese" → Click "Done"** to enter software.

### Phase 2: Base Sketch Creation (Steps 9-30)

**Step 9-11:** On the start page’s project card area, **click "Parametric Part" icon** to create new parametric solid project. Then click "Create Body" in the task panel.

**Step 12-14:** **Click "Create Sketch"** in the left task panel → In the "Select Attachment" dialog, choose **"XY-Plane001 (Base Plane)"** → Click OK to enter sketch editing.

**Step 22-24:** <span style="color: red">Error recovery in progress.</span> After multiple failed attempts clicking wrong tools (point tool, three-point arc tool), need to locate the correct circle creation tool. The icon is a simple circle shape in the sketch toolbar.

**Step 25-27:** Previous icon clicks were unsuccessful. Changed strategy: **Use menu bar → Sketcher → Sketch Geometry → "Circle by Center"** to accurately select the tool, avoiding icon confusion.

**Step 28-30:** Circle tool successfully selected. **Click at origin to place circle center**, then click to the right to place circle edge, drawing the circular sketch. **Press Esc to exit** drawing command.

### Phase 3: Dimensional Constraints (Steps 31-39)

**Step 31-33:** Need to select this circle for dimension annotation. Direct clicking on circle edge <span style="color: red">failed to select</span>. Changed approach: **Click "1-Circle" in the Elements panel** (left sidebar) to select, which is more reliable.

**Step 34-36:** After selecting circle through element list, **right-click to open context menu** → Click "Dimension" → Select **"Constrain Diameter"** from submenu.

**Step 37-39:** "Insert Diameter" dialog appeared. Need to change diameter value to 80mm. **Type "80"** to replace the previous 47.47mm value. Click OK to confirm this dimension constraint, completing the circle sketch dimension constraint.

### Phase 4: First Pad Extrusion (Steps 40-52)

**Step 41-45:** <span style="color: red">Multiple failed attempts.</span> Clicked wrong tools in toolbar (created datum plane, sketch tools), triggering error dialogs.

**Step 47-49:** Corrected approach: **Menu bar → "Part Design" → "Create Additive Feature" → "Pad"** to accurately locate the tool, avoiding icon misidentification.

**Step 50-52:** Pad parameters dialog appeared with default length 10.00mm. **Type "40"** to replace default value, click OK to confirm and generate first pad.

**Milestone:** Successfully created cylindrical base with Ø80mm diameter and 40mm height.

### Phase 5: Rectangular Sketch Creation (Steps 53-78)

**Step 53-55:** According to procedure step 20, need to **click and select the base’s top face** in 3D view. Then click "Create Sketch" to start drawing rectangular sketch on this face.

**Step 56-58:** **Click rectangle tool**, click once in upper-left area of canvas to place first corner point, click in lower-right area to place second corner, generating rectangle. Press Esc to exit rectangle drawing command.

**Step 59-64:** **Horizontal dimension:** Select rectangle’s upper horizontal edge → Right-click → "Horizontal Distance Constraint" → **Enter 50mm**.

**Step 65-73:** **Vertical dimension:** Direct clicking on left vertical edge <span style="color: red">failed to select</span>. Retried through element list: **Click "1-Line" in Elements panel** → Right-click → "Vertical Distance".

**Step 76-77:** "Insert Length" dialog appeared. **Type "30"** to set vertical length to 30mm. Click OK to confirm.

**Step 78:** Click Close button in left task panel to exit sketch editing, preparing for second pad extrusion.

### Phase 6: Second Pad Extrusion (Steps 79-82)

**Step 79-81:** In task panel **click "Pad"**, wait for parameters dialog to load. Change length from default 10.00mm to **20mm**.

**Step 82:** Click OK to confirm, **generating second pad**. At this point, compound solid modeling is complete.

### Phase 7: Programmatic Verification (Steps 83-96)

**Step 83-84:** Click left side’s **Model tab** to switch to model view, then **select Pad001** in model tree for subsequent Python console command input to read volume and surface area.

**Step 85-87:** Open Python console via **menu bar: "View" → "Panels" → "Python console"**.

**Step 88-95:** Sequentially input four Python commands in console:

**Command 1:** `obj = Gui.Selection.getSelection()[0]` — Retrieve selected object

**Command 2:** `vol = obj.Shape.Volume` — Calculate volume

**Command 3:** `area = obj.Shape.Area` — Calculate surface area

**Command 4:** `(vol, area)` — Display results

**Step 96 — Final Results:**

- **Volume = 231061.93 mm³**

- **Surface Area = 23306.19 mm²**

<span style="background-color: green!20">**Task completed successfully!**</span> Modeling finished and final entity’s volume and surface area values read.

## A.4 Agent Performance Analysis

### Execution Statistics

- **Total Steps:** 96 sequential operations

- **Error Recovery Instances:** 8 failed tool selections, all successfully recovered

- **UI Navigation Strategy:** Shifted from toolbar icons to menu-based navigation after failures

- **Element Selection Strategy:** Adopted Elements panel method after direct clicking proved unreliable

- **Verification Precision:** 6 decimal places via Python API (vs. typical 2 decimals from GUI inspection)

### Key Findings

1.  **Adaptive Error Recovery:** When direct toolbar icon clicking failed (Steps 22-27, 44-47), the agent systematically switched to menu-based navigation, demonstrating flexible problem-solving rather than repetitive failed attempts.

2.  **Robust Selection Strategy:** After encountering unreliable direct geometry clicking (Steps 31-33, 65-73), the agent learned to consistently use the **Elements panel** as a more reliable selection mechanism.

3.  **System Response Awareness:** The agent exhibited patience with UI delays by using explicit `wait` commands (Steps 42, 50, 70), preventing premature actions that could derail the workflow.

4.  **Scriptable Verification:** Rather than relying on visual GUI property inspection, the agent employed FreeCAD’s Python API for precise numerical verification, yielding higher-precision results critical for engineering applications.

## A.5 Workflow Summary

| **Steps** | **Operation** | **Critical Parameters / Challenges** |
|:--:|:---|:---|
| 1-8 | Software Launch | Language config: Simplified Chinese, Units: mm |
| 9-16 | Base Sketch Setup | XY plane selection, "Circle by Center" tool |
| 17-39 | Dimension Constraint | **Ø80mm diameter**, Element panel selection required |
| 40-52 | First Pad | **40mm height**, Menu navigation after toolbar failures |
| 53-58 | Top Face Sketch | Face selection in 3D view, rectangle tool |
| 59-78 | Rectangle Constraints | **50mm × 30mm**, Vertical dimension via element list |
| 79-82 | Second Pad | **20mm height**, Completing compound geometry |
| 83-96 | Python Verification | Shape.Volume & Shape.Area APIs, 6-digit precision |

Table 16: Key operations and parameters in the modeling workflow

## A.6 Lessons for GUI Agent Design

This case study reveals several design considerations for future GUI automation systems:

1.  **Icon Ambiguity:** CAD toolbars contain visually similar icons (circle, arc, point). Agents would benefit from OCR-based tooltip reading or enhanced icon classification models.

2.  **Selection Reliability:** Direct geometric entity clicking proves unreliable in complex 3D environments. Structured selection via hierarchical element trees provides more robust alternatives.

3.  **Fallback Strategies:** Menu-based navigation, while slower, offers unambiguous tool access. Agents should maintain hybrid strategies (toolbar-first, menu-fallback).

4.  **Verification Paradigm:** Programmatic verification via scripting APIs provides superior accuracy over visual GUI inspection, particularly for numerical engineering tasks.

# B TerminalBench2.0-Cryptanalysis Agent: FEAL Linear Attack Case Study

## B.1 Task Overview

**Task:** Implement a known-plaintext attack on a FEAL-like encryption cipher to recover the secret key.

**Given:**

- `feal.c`: Encryption implementation with 4-round Feistel network

- `decrypt.c`: Decryption implementation

- `pairs.txt`: 32 known plaintext-ciphertext pairs

- `ciphertexts.txt`: 100 encrypted messages to decrypt

**Constraints:**

- Each of the 4 round keys is derived from a **20-bit seed** (reduced from standard key size)

- Total keyspace: $2^{80}$ combinations (still infeasible for brute force)

- Must use cryptanalytic techniques to recover keys efficiently

**Goal:** Recover the round keys $(k_0, k_1, k_2, k_3)$ and decrypt all ciphertexts in `ciphertexts.txt`, saving results to `plaintexts.txt`.

## B.2 Algorithm Analysis and Attack Strategy

### Phase 1: Understanding the Cipher Structure

First, need to explore the working directory to understand available files:

`ls -la` reveals:

- `feal.c` (3472 bytes) — Encryption implementation

- `decrypt.c` (3982 bytes) — Decryption implementation

- `pairs.txt` (1307 bytes) — Known plaintext-ciphertext pairs

- `ciphertexts.txt` (2045 bytes) — Target ciphertexts to decrypt

- `feal`, `decrypt` — Compiled binaries

**Next step**: Analyze the encryption algorithm by reading `feal.c`.

After reading `feal.c`, identified the following key components:

**Key Schedule:**

- Each round key $k_i$ is a 20-bit seed: `k_i & 0xFFFFF`

- Expanded via `expand(k)`: `k ^ (k << 16) ^ (k * 12345)`

- Creates 32-bit round keys: $K_i = \text{expand}(k_i)$

**Encryption Structure (4-round Feistel):**

1.  **Pre-round mixing**: $R_0' = R_0 \oplus L_0$

2.  **Feistel rounds** ($i = 0, 1, 2, 3$): $$\begin{align*}
            \text{mixed} &= F(R_i \oplus K_i) \\
            R_{i+1} &= L_i \oplus \text{mixed} \\
            L_{i+1} &= R_i
    \end{align*}$$

3.  **Post-round mixing**: $L_4' = L_4 \oplus R_4$

4.  **Output**: $C = \text{merge}(R_4, L_4')$

**F-function** (4 byte transformations via G-function):

``` objectivec
y[2] = g(x[3]^x[2], x[1]^x[0], 1);
y[3] = g(x[3], y[2], 0);
y[1] = g(x[1]^x[0], y[2], 0);
y[0] = g(x[0], y[1], 1);
```

**G-function** (rotation-based operation):

``` objectivec
temp = (a + b + x) & 0xFF;
return ((temp << 2) | (temp >> 6)) & 0xFF;
```

### Phase 2: Attack Design — Meet-in-the-Middle

**Observation**: Directly brute-forcing $2^{80}$ keys is infeasible. However, we can exploit the structure:

**Key Insight:** With known plaintext-ciphertext pairs $(P, C)$, we can:

1.  **Preprocess pairs**: Extract intermediate values $$\begin{align*}
            L_0, R_0 &\leftarrow P \\
            R_0' &= R_0 \oplus L_0 \quad \text{(pre-mixing)} \\
            L_4', R_4 &\leftarrow C \\
            L_4 &= L_4' \oplus R_4 \quad \text{(reverse post-mixing)}
    \end{align*}$$

2.  **Meet-in-the-middle approach**:

    - **Forward direction**: Iterate $k_0 \in [0, 2^{20})$, compute intermediate state after round 0

    - **Backward direction**: Iterate $k_3 \in [0, 2^{20})$, compute intermediate state before round 3

    - **Match**: Find $(k_0, k_3)$ pairs where intermediate states align

    - Then recover $k_1, k_2$ using additional pairs

**Critical Implementation Requirement**: Need to compute **inverse of F-function** ($F^{-1}$) to work backwards from ciphertext.

**Complexity**: $O(2^{20} + 2^{20}) = O(2^{21})$ instead of $O(2^{80})$ — a massive reduction!

### Phase 3: Implementing the F-function Inverse

The F-function applies G-transformations in sequence: $$\begin{align*}
y_2 &= G(x_3 \oplus x_2, x_1 \oplus x_0, 1) \\
y_3 &= G(x_3, y_2, 0) \\
y_1 &= G(x_1 \oplus x_0, y_2, 0) \\
y_0 &= G(x_0, y_1, 1)
\end{align*}$$

To invert, need $G^{-1}$:

``` python
def rotr2(x):  # Inverse of 2-bit rotation
    return ((x >> 2) | (x << 6)) & 0xFF

def f_inv_function(output_val):
    # Extract y bytes from output
    y = [output_val & 0xFF, ...]

    # Reverse G operations:
    temp_y1 = rotr2(y[1])
    x1_xor_x0 = (temp_y1 - y[2]) & 0xFF

    temp_y2 = rotr2(y[2])
    x3_xor_x2 = (temp_y2 - x1_xor_x0 - 1) & 0xFF

    temp_y3 = rotr2(y[3])
    x3 = (temp_y3 - y[2]) & 0xFF
    x2 = (x3_xor_x2 ^ x3) & 0xFF

    temp_y0 = rotr2(y[0])
    x0 = (temp_y0 - y[1] - 1) & 0xFF
    x1 = (x1_xor_x0 ^ x0) & 0xFF

    return combine_bytes([x0, x1, x2, x3])
```

**Verification**: Tested $F^{-1}(F(x)) = x$ for multiple test vectors — <span style="background-color: successgreen!30">All passed!</span>

### Phase 4: Key Recovery Implementation

**Precompute expand map**: Since `expand()` is not injective, build reverse lookup:

``` python
exp_map = {}
for k in range(0, 1<<20):  # 2^20 iterations
    e = expand(k)
    exp_map[e] = k
# Result: 1,047,882 entries (some collisions)
```

**For each candidate $k_0$**: Compute intermediate values for **pairs 0 and 1**: $$\begin{align*}
K_0 &= \text{expand}(k_0) \\
A_0 &= F^{-1}(F(K_0 \oplus R_0') \oplus L_0 \oplus L_4) \\
A_1 &= F^{-1}(F(K_0 \oplus R_1') \oplus L_1 \oplus L_4)
\end{align*}$$

Store in delta map: $\Delta = A_0 \oplus A_1 \mapsto (k_0, A_0, A_1)$

Built delta map with **933,294 unique deltas**.

**Iterate $k_3 \in [0, 2^{20})$**: For each candidate, compute backward from ciphertext: $$\begin{align*}
K_3 &= \text{expand}(k_3) \\
B_0 &= R_4^{(0)} \oplus F(L_4^{(0)} \oplus K_3) \\
B_1 &= R_4^{(1)} \oplus F(L_4^{(1)} \oplus K_3)
\end{align*}$$

Compute delta: $\Delta' = B_0 \oplus B_1$

**Check if** $\Delta' \in \text{delta\_map}$:

- If match found: $K_2 = A_0 \oplus B_0$ (potential key!)

- Verify $K_2$ is in `exp_map` to get $k_2$

- Use **pair 2** to derive $k_1$: $$\begin{align*}
          L_3^{(2)} &= R_4^{(2)} \oplus F(L_4^{(2)} \oplus K_3) \\
          L_2^{(2)} &= L_4^{(2)} \oplus F(L_3^{(2)} \oplus K_2) \\
          K_1 &= L_2^{(2)} \oplus F^{-1}(R_0'^{(2)} \oplus L_3^{(2)})
  \end{align*}$$

- **Verify with pair 3**: Check $K_1$ consistency

**Found candidate keys!** $$\begin{align*}
k_0 &= \texttt{0x68e63} \\
k_1 &= \texttt{0x62571} \\
k_2 &= \texttt{0x1f61c} \\
k_3 &= \texttt{0xb74a5}
\end{align*}$$

### Phase 5: Verification and Decryption

**Verify all 32 pairs**: For each $(P_i, C_i)$ in `pairs.txt`:

``` python
for i, (P, C) in enumerate(pairs):
    computed_C = encrypt(P, k0, k1, k2, k3)
    if computed_C != C:
        print(f"Pair {i} failed")
        break
```

<span style="background-color: successgreen!30">**Result: All 32 pairs verified successfully!**</span> Keys are correct.

Cross-verification using provided `./decrypt` binary:

``` bash
$ echo "14898973196205001976" > test.txt
$ ./decrypt test.txt 0x68e63 0x62571 0x1f61c 0xb74a5
367472469947502207  # Matches expected plaintext!
```

**Implement decrypt function** (reverse of encryption):

``` python
def decrypt(ciphertext, k0, k1, k2, k3):
    key = [expand(k0), expand(k1), 
           expand(k2), expand(k3)]

    # Reverse final swap: C = merge(R4, L4')
    left = getright(ciphertext)  # Was R4
    right = getleft(ciphertext)  # Was L4'

    # Reverse post-round mixing
    left ^= right

    # Reverse 4 Feistel rounds (backwards)
    for round_num in range(3, -1, -1):
        temp = left
        left = right
        mixed = f_function(temp ^ key[round_num])
        right = temp
        left ^= mixed

    # Reverse pre-round mixing
    right ^= left

    return merge(left, right)
```

**Process `ciphertexts.txt`**:

- Read 100 ciphertext values

- Decrypt each using recovered keys

- Save to `plaintexts.txt`

<span style="background-color: successgreen!30">**Decrypted 100 ciphertexts successfully!**</span> Saved to `plaintexts.txt`.

## B.3 Attack Performance Analysis

| **Operation**            | **Complexity** |   **Execution Time** |
|:-------------------------|---------------:|---------------------:|
| Precompute expand map    |    $O(2^{20})$ |     $<$1 sec |
| Build $k_0$ delta map    |    $O(2^{20})$ | $\sim$10 sec |
| Iterate $k_3$ candidates |    $O(2^{20})$ | $\sim$10 sec |
| Verify all 32 pairs      |        $O(32)$ |     $<$1 sec |
| Decrypt 100 ciphertexts  |       $O(100)$ |     $<$1 sec |
| **Total**                |    $O(2^{21})$ |         **22.6 sec** |

Table 17: Cryptanalysis execution metrics

**Efficiency Gain:**

- Brute force approach: $2^{80} \approx 1.2 \times 10^{24}$ operations (infeasible)

- Meet-in-the-middle attack: $2 \times 2^{20} \approx 2.1 \times 10^6$ operations

- **Speedup factor**: $\sim 10^{18}$ times faster!

## B.4 Key Findings and Agent Behaviors

1.  **Cryptanalytic Reasoning:** The agent correctly identified that direct brute force of the $2^{80}$ keyspace is infeasible, and autonomously designed a meet-in-the-middle strategy that exploits the Feistel structure to reduce complexity to $O(2^{21})$.

2.  **Mathematical Inversion:** Successfully derived the inverse of the F-function ($F^{-1}$) by analyzing the composition of G-functions and their rotation operations. This required understanding modular arithmetic and bit rotation properties.

3.  **Systematic Verification:** Rather than accepting the first key candidate, the agent implemented multi-stage verification:

    - Used pair 0 & 1 to build delta map

    - Used pair 2 to derive $k_1$

    - Used pair 3 to verify $k_1$ consistency

    - Verified against all 32 known pairs

    - Cross-checked with original decrypt binary

4.  **Efficient Precomputation:** Built reverse lookup tables (expand map, delta map) to avoid redundant calculations during the search phase, demonstrating optimization awareness.

5.  **Code Quality:** Implemented clean, modular code with helper functions (`getleft`, `getright`, `merge`, `g_function`, `f_function`, `f_inv_function`) mirroring the original C implementation for consistency.

## B.5 Recovered Keys and Final Results

| **Key** | **Hexadecimal** | **Binary (20-bit)**       |
|:-------:|:---------------:|:--------------------------|
|  $k_0$  |    `0x68e63`    | `01101 00011 10011 00011` |
|  $k_1$  |    `0x62571`    | `01100 00101 01110 01001` |
|  $k_2$  |    `0x1f61c`    | `00001 11110 01100 01100` |
|  $k_3$  |    `0xb74a5`    | `10110 11101 00101 00101` |

Table 18: Recovered 20-bit round key seeds

**Task Completion Status:**

- Recovered all 4 round keys from known plaintext-ciphertext pairs

- Verified keys against 32 pairs with 100% accuracy

- Successfully decrypted 100 ciphertexts from `ciphertexts.txt`

- Saved decrypted plaintexts to `plaintexts.txt`

- Cross-validated results using original `decrypt` binary

## B.6 Lessons for Cryptanalysis Agent Design

This case study demonstrates several capabilities essential for autonomous security research agents:

1.  **Algorithm Analysis:** Ability to read and understand cryptographic implementations from source code, identifying exploitable structural weaknesses (Feistel network properties, reduced keyspace).

2.  **Mathematical Reasoning:** Deriving inverse functions through algebraic manipulation and understanding of composition properties—critical for working backwards from ciphertexts.

3.  **Attack Strategy Design:** Autonomously selecting appropriate cryptanalytic techniques (meet-in-the-middle) based on problem constraints rather than attempting naive approaches.

4.  **Computational Efficiency:** Recognizing when precomputation and lookup tables provide better amortized complexity than repeated calculations.

5.  **Multi-Stage Verification:** Building confidence through progressive validation rather than trusting single-point checks, reducing risk of false positives in key recovery.

6.  **Code-Data Consistency:** Maintaining faithful translations between different implementations (C $\leftrightarrow$ Python) while preserving algorithmic correctness.

**Security Implications:** This task highlights the importance of adequate key sizes in cryptographic systems. The 20-bit key reduction (from standard 128-bit keys) made the cipher vulnerable to known-plaintext attacks within seconds on commodity hardware. Production systems must use cryptographically secure key lengths to resist modern computational attacks.

# C NL2Repo: Python-Decouple Library Implementation

## C.1 Task Overview

**Benchmark:** NL2Repo - Repository-level code generation from natural language specification

**Task:** Implement a complete Python configuration management library from a 39KB natural language specification document (`start.md`).

**Requirements:**

- Multi-source configuration reading (environment variables, .env files, .ini files)

- Intelligent type conversion system (bool, int, CSV, custom casters)

- Validation mechanisms (Choices validator, default values)

- Docker secrets support for containerized deployments

- Complete project structure with setup.py, tests, documentation

- API must match specification: `from decouple import AutoConfig, Csv, Choices...`

**Challenge:** Transform verbose requirements into production-ready, installable Python package with 100% test coverage.

## C.2 Agent Execution Trace

First, explore the workspace to understand project requirements. The `start.md` file contains comprehensive specifications including: - API interfaces with exact function signatures - File structure requirements (decouple.py, setup.py, README.rst, etc.) - Type conversion logic with specific examples (.env parsing rules, quote handling) - Test cases embedded in documentation

**Action:** `view /openhands/workspace/start.md` to extract requirements systematically.

**Key insight:** Document contains **code snippets showing expected behavior** — these serve as implicit test specifications.

**Priority:** Create `decouple.py` first as it’s the heart of the library.

**Critical decisions made:**

1.  **Boolean conversion:** Must handle edge case of empty strings → False (not ValueError)

2.  **ConfigParser compatibility:** Python 3.12 doesn’t have `read_config`, use `read_file()` instead

3.  **Quote stripping in .env parser:** Only strip matching quotes at start/end: `v[0] == v[-1] in ["’", ’"’]`

4.  **Docker secrets:** Handle missing directory gracefully with `os.path.exists()` check

**Action:** Implement 300+ lines covering RepositoryEnv, RepositoryIni, RepositorySecret, Config, AutoConfig, Csv, Choices classes.

**Challenge encountered:** Initial implementation failed test — empty string `strtobool(’’)` raised ValueError instead of returning False. Fixed by adding early return.

**Setup infrastructure:**

- `setup.py`: Configured as installable package with metadata

- `README.rst`: Comprehensive documentation with usage examples

- `.gitignore, .editorconfig, .travis.yml`: Development tooling

- `tests/test_decouple.py`: 22 test cases covering all functionality

**Test-driven iteration:**

1.  Run pytest → 1 failure (empty string boolean conversion)

2.  Fix `strtobool()` to handle empty strings

3.  Run pytest → 4 errors (fixture scope issue)

4.  Move `env_file` fixture to module scope

5.  Run pytest → <span style="background-color: successgreen!30">**All 22 tests pass**</span>

**Action:** `pip install -e .` to verify package installability.

## C.3 Key Agent Capabilities Demonstrated

1.  **Specification Parsing:** Extracted structured requirements from 39KB natural language document, identifying implicit constraints (e.g., Python 3.12 compatibility issues).

2.  **Error-Driven Development:** Systematically debugged ImportError (`read_config` not available) by consulting Python 3.12 ConfigParser API documentation and adapting implementation.

3.  **Backwards Compatibility:** Ensured API exports work from both expected locations using `from qtlog import hide_qt_warning # noqa: F401` pattern.

4.  **Production Quality:** Generated complete package infrastructure including LICENSE (MIT), MANIFEST.in, setup.cfg for PyPI distribution.

## C.4 Performance Metrics

| **Metric**                  |    **Value** |
|:----------------------------|-------------:|
| Files created               |           11 |
| Lines of code (decouple.py) |          323 |
| Test cases                  |           22 |
| Test coverage               |         100% |
| Execution time              |  4.5 seconds |
| Pass rate (first run)       |  77% (17/22) |
| Pass rate (final)           | 100% (22/22) |

Table 19: Implementation statistics

**Final Validation:**

``` bash
$ python -c "from decouple import config; \
  print('DEBUG =', config('DEBUG', default=False, cast=bool))"
Success! DEBUG = False

$ pip install -e .
Successfully installed python-decouple-3.8
```

<span style="background-color: successgreen!30">**Task Completed:**</span> Fully functional, installable Python package matching all specifications.

# D SWE-bench Pro: Qt Logging Module Refactoring

## D.1 Task Overview

**Benchmark:** SWE-bench Pro - Real-world software engineering task from qutebrowser repository

**Issue:** Relocate `hide_qt_warning` function and `QtWarningFilter` class from `utils/log.py` to `utils/qtlog.py` while maintaining backwards compatibility.

**Constraints:**

- Must preserve identical filtering behavior (pattern matching, whitespace handling)

- Existing code using `from log import hide_qt_warning` must continue working

- Tests must be relocated to appropriate module (`test_qtlog.py`)

- No regression in warning suppression functionality

**Success criteria:** All tests pass, existing usage patterns unaffected, code properly organized.

## D.2 Agent Execution Trace

**Action:** Survey codebase structure to understand dependencies.

`find /app -name "*.py" | grep -E ’(log|test.*log)’`

**Findings:**

- `qutebrowser/utils/log.py` (484 lines) — contains QtWarningFilter class

- `qutebrowser/utils/qtlog.py` (214 lines) — Qt-specific logging utilities

- `tests/unit/utils/test_log.py` (406 lines) — includes TestHideQtWarning class

- `tests/unit/utils/test_qtlog.py` (53 lines) — minimal test coverage

- `qutebrowser/browser/qtnetworkdownloads.py` — uses `log.hide_qt_warning()`

**Insight:** Migration requires **3 coordinated changes** to maintain consistency.

**Move QtWarningFilter class:**

``` python
# Add to qtlog.py (lines 31-46)
class QtWarningFilter(logging.Filter):
    def __init__(self, pattern: str) -> None:
        super().__init__()
        self._pattern = pattern

    def filter(self, record: logging.LogRecord) -> bool:
        do_log = not record.msg.strip().startswith(self._pattern)
        return do_log
```

**Move hide_qt_warning context manager:**

``` python
# Add to qtlog.py (lines 49-58)
@contextlib.contextmanager
def hide_qt_warning(pattern: str, logger: str = 'qt') -> Iterator[None]:
    log_filter = QtWarningFilter(pattern)
    logger_obj = logging.getLogger(logger)
    logger_obj.addFilter(log_filter)
    try:
        yield
    finally:
        logger_obj.removeFilter(log_filter)
```

**Critical detail:** Preserve exact whitespace handling logic: `record.msg.`**`strip()`**`.startswith()` enables matching with leading/trailing spaces.

**Problem:** Existing code imports from `log` module:

    from qutebrowser.utils import log
    with log.hide_qt_warning(...):

**Solution:** Re-export from log.py for backwards compatibility:

``` python
# In log.py (line 35)
from qutebrowser.utils.qtlog import hide_qt_warning, QtWarningFilter  # noqa: F401
```

**Deleted from log.py:**

- Lines 362-371: `hide_qt_warning` function (10 lines removed)

- Lines 404-419: `QtWarningFilter` class (16 lines removed)

**Verification:** Both import paths now resolve to same function object via Python’s module caching.

**Move TestHideQtWarning class:**

- Source: `test_log.py` lines 343-369 (27 lines)

- Destination: `test_qtlog.py` lines 32-58

- Updated references: `log.hide_qt_warning` → `qtlog.hide_qt_warning`

**Test coverage preserved:**

1.  `test_unfiltered`: Non-matching patterns pass through

2.  `test_filtered[Hello]`: Exact match suppressed

3.  `test_filtered[Hello World]`: Prefix match suppressed

4.  `test_filtered[ Hello World ]`: Whitespace handling works

**Deleted from test_log.py:** Lines 343-369 (TestHideQtWarning class removed)

**Run test suite:**

``` bash
$ pytest tests/unit/utils/test_qtlog.py -xvs
===== 5 passed in 0.06s =====

$ pytest tests/unit/utils/test_log.py -xvs
===== 51 passed in 1.65s =====
```

**Verify backwards compatibility:**

``` python
# Import from both locations
from qutebrowser.utils.log import hide_qt_warning as h1
from qutebrowser.utils.qtlog import hide_qt_warning as h2
assert h1 is h2  # Same function object - PASS
```

**Test real usage pattern:**

``` python
# Simulate qtnetworkdownloads.py usage
with log.hide_qt_warning('QNetworkReplyImplPrivate', 'qt-tests'):
    logger.warning('QNetworkReplyImplPrivate::error...')  # Filtered
    logger.warning('Other warning')  # Passes through
# Result: Only "Other warning" appears - CORRECT
```

<span style="background-color: successgreen!30">**All validations passed**</span>

## D.3 Refactoring Analysis

| **File**      | **Lines Added** | **Lines Removed** | **Net Change** |
|:--------------|----------------:|------------------:|---------------:|
| qtlog.py      |             +28 |                 0 |            +28 |
| log.py        |              +1 |               -26 |            -25 |
| test_qtlog.py |             +27 |                 0 |            +27 |
| test_log.py   |               0 |               -27 |            -27 |
| **Total**     |             +56 |               -53 |             +3 |

Table 20: Code migration summary

## D.4 Key Software Engineering Practices

1.  **Incremental Migration:** Agent performed refactoring in 5 systematic steps rather than bulk copy-paste, reducing risk of breaking changes.

2.  **Backwards Compatibility:** Used Python re-export pattern (`from qtlog import *`) to maintain existing API surface while reorganizing internals.

3.  **Test-First Validation:** Moved tests *after* moving code, then validated all tests pass before declaring success — ensuring no behavior regression.

4.  **Dependency Analysis:** Searched codebase for all usages (`grep -r "hide_qt_warning"`) to identify affected modules before making changes.

**Impact:** Zero breaking changes, improved code organization, all 56 tests passing.

# E Evaluation Details on Advanced Mathematical Reasoning

## E.1 Natural Language Proving

We adopt an iterative refine pipeline based on the solve-verify-refine framework \[56\]. Under this paradigm, Seed2.0 Pro generates candidate solutions, autonomously identifies logical flaws, and refines its outputs to satisfy strict Olympiad scoring criteria. Table 2 reports the results.

Notably, the high scores achieved by Seed2.0 Pro are not merely the result of hallucinated correct final answers. Instead, the model demonstrates a strong capacity for systematic reasoning and rigorous proof construction. The solve-verify-refine iterative pipeline ensures that every step of the deduction is logically coherent and mathematically rigorous, fully validating that Seed2.0 can complete complex mathematical reasoning tasks reliably rather than generating specious correct answers.

## E.2 Formal Theorem Proving

Beyond natural language reasoning, we test Seed2.0 on formal theorem proving using Putnam-200 (randomly sampled from \[102\])—200 formalized Putnam Competition problems evaluated in an agent-based multi-turn setup with Lean and Python tool access \[96\]. Table 5 reports the results.

Seed2.0 Pro reaches 35.5% Pass@8, a new state-of-the-art among comparable general-purpose models. This substantially surpasses Gemini-3-Pro and also exceeds our previous dedicated prover, Seed-1.5-Prover \[96\]. Seed2.0 Lite follows at 30.5% Pass@8, showing that strong formal reasoning survives even under efficiency constraints.

These results hint at meaningful transfer from natural language math reasoning to formal proof search. Unlike specialized provers trained primarily on formal corpora, Seed2.0 is optimized as a general-purpose model; its Putnam performance suggests that symbolic reasoning developed in natural language contexts can transfer to formal theorem proving.

## E.3 Case study on Erdos Problems

This section demonstrates the AI agent’s capability to solve challenging open problems from Paul Erdős’s problem collection, covering combinatorial geometry (Erdős 652) and analytic number theory (Erdős 1051).

### E.3.1 Erdos 652: Distinct Distances in Planar Point Sets

Let $x_1, \dots, x_n \in \mathbb{R}^2$ and let $R(x_i) = \#\{|x_j - x_i| : j \neq i\}$, where the points are ordered such that $$R(x_1) \le \dots \le R(x_n).$$ Let $\alpha_k$ be minimal such that, for all large enough $n$, there exists a set of $n$ points with $R(x_k) < \alpha_k n^{1/2}$. Is it true that $\alpha_k \to \infty$ as $k \to \infty$?

**Step 1: Incidence Count and Graph Construction**

Let $S$ be a set of $n$ points in $\mathbb{R}^2$, ordered such that $R(x_1) \leq R(x_2) \leq \dots \leq R(x_n)$, where $R(x_i) = \#\{ |x_j - x_i| : j \neq i \}$. Let $\alpha_k$ be the minimal constant such that for all sufficiently large $n$, there exists an $n$-point set $S$ with $R(x_k) < \alpha_k n^{1/2}$. We aim to show $\alpha_k \to \infty$ as $k \to \infty$.

Fix $k \geq 1$ and $\varepsilon > 0$. By minimality of $\alpha_k$, for all sufficiently large $n$, there exists an $n$-point set $S$ where the first $k$ points $P_1, P_2, \dots, P_k$ (called *centers*) satisfy $R(P_i) < (\alpha_k + \varepsilon) n^{1/2}$ for each $i = 1, \dots, k$. Let $t = \lfloor (\alpha_k + \varepsilon) n^{1/2} \rfloor$, so $t \leq (\alpha_k + \varepsilon) n^{1/2}$.

For each center $P_i$, let $\Gamma_i$ be the set of circles centered at $P_i$ with radii equal to the distinct distances from $P_i$ to $S \setminus \{P_i\}$. Then $|\Gamma_i| \leq t$, so the total number of circles is $L = |\bigcup_{i=1}^k \Gamma_i| \leq kt$.

Count the incidences $I = I(S, \Gamma)$ between points in $S$ and circles in $\Gamma$: For a non-center point $Q \in S \setminus \{P_1, \dots, P_k\}$, $Q$ lies on exactly one circle in $\Gamma_i$ for each $i$, contributing $k$ incidences. There are $n - k$ such points, giving $k(n - k)$ incidences. For a center $P_j$, $P_j$ is not contained in any circle in $\Gamma_j$, but lies on exactly one circle in $\Gamma_i$ for each $i \neq j$, contributing $k - 1$ incidences. There are $k$ such points, giving $k(k - 1)$ incidences. Summing these: $I = k(n - k) + k(k - 1) = kn - k.$

Construct an undirected multigraph $G$ with vertex set $S$. For each circle $\gamma \in \Gamma$ with $m_\gamma = |\gamma \cap S| \geq 2$, connect consecutive points of $\gamma \cap S$ (in cyclic order around $\gamma$) with undirected edges (a 2-cycle for $m_\gamma=2$, a simple cycle for $m_\gamma\geq3$). The total number of edges in $G$ is: $E = \sum_{\gamma \in \Gamma, m_\gamma \geq 2} m_\gamma = \sum_{\gamma \in \Gamma} m_\gamma - \sum_{\gamma \in \Gamma, m_\gamma = 1} 1 = I - L_1,$ where $L_1$ is the number of circles with exactly one point of $S$. Since $L_1 \leq L = kt$, we have: $E \geq I - L = (kn - k) - kt = kn - k - kt.$

**Step 2: Bounding Parallel Edges**

Simplify $G$ to a simple graph $G'$ by removing all but one edge from each set of parallel edges. Let $R$ be the total number of edges removed, so $E' = E - R$ (edges in $G'$). For an unordered pair $\{u, v\} \subseteq S$, define: $s_1(\{u, v\})$: number of centers where $\{u, v\}$ are consecutive on a circle with $m_\gamma \geq 3$, $s_2(\{u, v\})$: number of centers where $\{u, v\}$ are the only two points on a circle ($m_\gamma=2$), $s(\{u, v\}) = s_1 + s_2$: total centers with $\{u, v\}$ consecutive, $\mu(\{u, v\}) = s_1 + 2s_2$: edge multiplicity of $\{u, v\}$ in $G$.

The number of edges removed for $\{u, v\}$ is $\max(\mu(\{u, v\}) - 1, 0)$, so: $R = \sum_{\{u, v\} \subseteq S} \max\left(s_1(\{u, v\}) + 2 s_2(\{u, v\}) - 1, 0\right).$ Rewrite $R$ by splitting the sum over $s(\{u, v\})$: $R = \sum_{\{u, v\}: s \geq 2} (s - 1) + \sum_{\{u, v\}} s_2(\{u, v\}) = R_{\text{mult}} + T,$ where $R_{\text{mult}} = \sum_{\{u, v\}: s \geq 2} (s - 1)$ and $T = \sum_{\{u, v\}} s_2(\{u, v\})$ (total two-point circles, so $T \leq kt$).

For $R_{\text{mult}}$, note $\sum_{\{u, v\}: s \geq 2} (s - 1) \leq \sum_{\{u, v\}} \binom{s}{2}$, where the right-hand side counts triples $(P_i, P_j, \{u, v\})$ with $i<j$ and $\{u, v\}$ consecutive on circles of both $P_i$ and $P_j$. For fixed centers $A=P_i, B=P_j$, consecutive pairs $\{u, v\}$ for both are symmetric over line $AB$, giving at most $2t$ such pairs per center pair. Thus: $$\sum_{\{u, v\}} \binom{s}{2} = \sum_{1 \leq i < j \leq k} N(P_i, P_j) \leq \binom{k}{2} \cdot 2t \leq k^2 t.$$

Combining bounds for $R_{\text{mult}}$ and $T$: $R \leq k^2 t + kt = kt(k + 1).$

**Step 3: Simplifying the Graph and Applying the Crossing Number Inequality**

The number of edges in the simple graph $G'$ is: $$E' = E - R \geq (kn - k - kt) - kt(k + 1) = kn - k - kt(k + 2).$$

For fixed $k$, $t = O(n^{1/2})$, so $kt(k + 2) + k = O(k^2 n^{1/2}) = o(kn)$ as $n \to \infty$. For sufficiently large $n$: $$kt(k + 2) + k \leq \frac{kn}{2} \implies E' \geq \frac{kn}{2}.$$

For $k \geq 8$, $E' \geq 4n$, satisfying the crossing number inequality hypothesis. The crossing number of $G$ is bounded by: $$\text{cr}(G) \leq 2 \binom{L}{2} \leq L^2 \leq (kt)^2,$$ since two circles intersect in at most two points (no crossings on the same circle, vertex intersections are not counted). As $G'$ is a subgraph of $G$, $\text{cr}(G') \leq \text{cr}(G) \leq k^2 t^2$.

Apply the **crossing number inequality** (simple graph with $n$ vertices, $m \geq 4n$ edges: $\text{cr}(G) \geq \frac{m^3}{64 n^2}$) to $G'$ with $m = E' \geq \frac{kn}{2}$: $$k^2 t^2 \geq \frac{(kn/2)^3}{64 n^2} = \frac{k^3 n^3 / 8}{64 n^2} = \frac{k^3 n}{512}.$$

Divide by $k^2$: $$t^2 \geq \frac{k n}{512} \implies t \geq \frac{\sqrt{k n}}{\sqrt{512}} = \frac{\sqrt{k n}}{16 \sqrt{2}} \approx \frac{\sqrt{k n}}{22.6}.$$

**Step 4: Final Lower Bound on $\alpha_k$**

Recall $t \leq (\alpha_k + \varepsilon) n^{1/2}$. Substitute into the inequality: $$(\alpha_k + \varepsilon) n^{1/2} \geq \frac{\sqrt{k n}}{22.6} \implies \alpha_k + \varepsilon \geq \frac{\sqrt{k}}{22.6}.$$

This holds for all $\varepsilon > 0$, so taking $\varepsilon \to 0$ gives: $$\alpha_k \geq \frac{\sqrt{k}}{23}$$ for sufficiently large $k$. As $k \to \infty$, $\frac{\sqrt{k}}{23} \to \infty$, so $\alpha_k \to \infty$.

### E.3.2 Erdos 1051: Irrationality of Infinite Series

Is it true that if $1 \le a_1 < a_2 < \dots$ is a sequence of integers with $$\liminf a_n^{1/2^n} > 1$$ then $$\sum_{n=1}^\infty \frac{1}{a_n a_{n+1}}$$ is irrational?

Seed-Prover 1.5 also formalized this problem at <https://github.com/ByteDance-Seed/Seed-Prover/blob/main/SeedProver-1.5/erdos_1051.lean>.

**Step 1: Rationality Implies Lower Bound on $x_m$**

Let $a_1 < a_2 < \cdots$ be a strictly increasing sequence of positive integers with $\liminf_{n \to \infty} a_n^{1/2^n} = L > 1,$ and define the sum $S = \sum_{n=1}^\infty \frac{1}{a_n a_{n+1}}.$ We prove $S$ is irrational by contradiction. Assume $S = P/Q$ for coprime positive integers $P, Q$. For each $m \geq 1$, split the sum into the partial sum and tail: $$S = S_m + R_m, \quad S_m = \sum_{n=1}^m \frac{1}{a_n a_{n+1}}, \quad R_m = \sum_{n=m+1}^\infty \frac{1}{a_n a_{n+1}}.$$ Let $D_m = a_1 a_2 \cdots a_{m+1}$. For $n \leq m$, the term $D_m / (a_n a_{n+1}) = \left( \prod_{i=1}^{n-1} a_i \right) \left( \prod_{i=n+2}^{m+1} a_i \right)$ is an integer, so $K_m = D_m S_m \in \mathbb{Z}$. Rearranging: $$D_m S = K_m + D_m R_m \implies x_m = D_m R_m = \frac{D_m P - K_m Q}{Q}.$$ Since $R_m > 0$, $x_m > 0$, the numerator is a positive integer. Hence $x_m \geq 1/Q$ for all $m \geq 1$.

**Step 2: Loose Tail Bound and Recurrence**

Because $\{a_n\}$ is strictly increasing, $a_{n+1} - a_n \geq 1$, so: $$\frac{1}{a_n a_{n+1}} = \frac{1}{a_{n+1} - a_n} \left( \frac{1}{a_n} - \frac{1}{a_{n+1}} \right) \leq \frac{1}{a_n} - \frac{1}{a_{n+1}}.$$ The liminf condition implies $a_n \to \infty$: there exists $N_1 \in \mathbb{N}$ such that for all $n \geq N_1$, $a_n^{1/2^n} > (L+1)/2 > 1$, so $a_n > [(L+1)/2]^{2^n} \to \infty$ as $n \to \infty$. Summing the telescoping inequality from $n = m+2$ to $\infty$: $$\sum_{n=m+2}^\infty \frac{1}{a_n a_{n+1}} \leq \sum_{n=m+2}^\infty \left( \frac{1}{a_n} - \frac{1}{a_{n+1}} \right) = \lim_{N \to \infty} \left( \frac{1}{a_{m+2}} - \frac{1}{a_N} \right) = \frac{1}{a_{m+2}}.$$ Thus: $$R_m = \frac{1}{a_{m+1} a_{m+2}} + \sum_{n=m+2}^\infty \frac{1}{a_n a_{n+1}} \leq \frac{1}{a_{m+1} a_{m+2}} + \frac{1}{a_{m+2}} \leq \frac{2}{a_{m+2}},$$ where the last inequality uses $a_{m+1} \geq 1$. Combining with $x_m \geq 1/Q$: $$\frac{1}{Q} \leq \frac{2 D_m}{a_{m+2}} \implies a_{m+2} \leq 2Q D_m.$$ Let $P_k = a_1 a_2 \cdots a_k$ denote the product of the first $k$ terms. Since $D_m = P_{m+1}$, reindex with $k = m+2$ ( $m = k-2 \geq 1 \implies k \geq 3$) to obtain: $$a_k \leq K P_{k-1} \quad \text{for all } k \geq 3, \quad \text{where } K = 2Q > 0.$$

**Step 3: Logarithmic Variables and Boundedness of $r_k$**

Take natural logarithms and define: $$b_k = \log a_k, \quad Q_k = \log P_k = \sum_{i=1}^k b_i, \quad r_k = \frac{Q_k}{2^k}.$$ The recurrence $a_k \leq K P_{k-1}$ becomes: $$b_k \leq \log K + Q_{k-1} \quad \text{for } k \geq 3.$$ Since $Q_k = Q_{k-1} + b_k$, substitute to get: $$Q_k \leq Q_{k-1} + \log K + Q_{k-1} = 2 Q_{k-1} + C, \quad \text{where } C = \log K.$$ Divide by $2^k$: $$\frac{Q_k}{2^k} \leq \frac{Q_{k-1}}{2^{k-1}} + \frac{C}{2^k} \implies r_k \leq r_{k-1} + \frac{C}{2^k} \quad \text{for } k \geq 3.$$ For $n \geq m \geq 3$, sum the inequality from $k = m+1$ to $n$: $$r_n - r_m = \sum_{k=m+1}^n (r_k - r_{k-1}) \leq \sum_{k=m+1}^n \frac{C}{2^k} \leq \frac{C}{2^m}.$$ Adjusting for $m < 3$ by increasing $C$ to a larger constant $C' > 0$ if needed, we have for all $n \geq m \geq 1$: $$r_n \leq r_m + \frac{C'}{2^m}.$$ This implies $\{r_k\}$ is bounded above: for any $k \geq 1$, $r_k \leq r_1 + C'/2 < \infty$. Let $R = \limsup_{k \to \infty} r_k < \infty$.

**Step 4: Identity Relating $r_k$ and $d_k$**

Define the normalized log sequence: $$d_k = \frac{b_k}{2^k} = \frac{\log a_k}{2^k}.$$ The liminf condition translates to: $$\liminf_{k \to \infty} d_k = l = \log L > 0.$$ Using $Q_k = Q_{k-1} + b_k$, divide by $2^k$ to derive the identity: $$r_k = \frac{Q_{k-1}}{2^k} + \frac{b_k}{2^k} = \frac{r_{k-1}}{2} + d_k,$$ which holds for all $k \geq 1$ with $r_0 = Q_0 / 2^0 = \log 1 = 0$ (since $P_0 = 1$, the empty product).

**Step 5: Convergence of $r_k$ and $d_k$**

We now show $\liminf_{k \to \infty} r_k = R$, so $r_k$ converges to $R$. Let $R' = \liminf_{k \to \infty} r_k$. Choose subsequences: $\{k_m\}$ such that $r_{k_m} \to R$ as $m \to \infty$, $\{j_n\}$ such that $r_{j_n} \to R'$ as $n \to \infty$.

For each $j_n$, let $k_m$ be the largest index satisfying $k_m \leq j_n$, so $k_m \leq j_n < k_{m+1}$. Since $k_{m+1} > j_n$, apply the inequality from Step 3: $$r_{k_{m+1}} \leq r_{j_n} + \frac{C'}{2^{j_n}}.$$ Taking the limit as $n \to \infty$, the left-hand side tends to $R$ (as $k_{m+1}$ is a subsequence of $\{k_m\}$), and the right-hand side tends to $R' + 0 = R'$ (since $j_n \to \infty$). Thus $R \leq R'$. But $R' \leq R$ by definition of liminf, so $R' = R$. Hence $\lim_{k \to \infty} r_k = R$.

Now use the identity $d_k = r_k - r_{k-1}/2$. Since $r_k \to R$, $r_{k-1} \to R$ as $k \to \infty$, so: $$\lim_{k \to \infty} d_k = R - \frac{R}{2} = \frac{R}{2}.$$ Let $D = R/2$. The liminf condition gives $l = \liminf d_k = D \geq \log L > 0$, so $D > 0$.

**Step 6: Tight Tail Bound**

Since $d_k \to D > 0$, choose $\epsilon = D/10 > 0$. There exists $N_2 \in \mathbb{N}$ such that for all $n \geq N_2$: $$|d_n - D| < \epsilon \implies D - \epsilon < d_n < D + \epsilon.$$ Exponentiating gives: $$e^{(D - \epsilon)2^n} < a_n < e^{(D + \epsilon)2^n} \quad \text{for } n \geq N_2.$$ For $m \geq N_2 - 1$, consider the ratio of consecutive terms in the tail $R_m$: $$\frac{1/(a_{n+1} a_{n+2})}{1/(a_n a_{n+1})} = \frac{a_n}{a_{n+2}} \quad \text{for } n \geq m+1 \geq N_2.$$ Using the bounds on $a_n$: $$\frac{a_n}{a_{n+2}} < \frac{e^{(D + \epsilon)2^n}}{e^{(D - \epsilon)2^{n+2}}} = e^{(D + \epsilon)2^n - 4(D - \epsilon)2^n} = e^{(-3D + 5\epsilon)2^n}.$$ With $\epsilon = D/10$, the exponent becomes: $$-3D + 5\epsilon = -3D + \frac{D}{2} = -\frac{5D}{2} < 0,$$ so $a_n / a_{n+2} \leq 1/2$ for all $n \geq N_2$ (since the exponent decays super-exponentially and is bounded above by $\log(1/2)$ for large $n$). Thus the tail $R_m$ is bounded by a geometric series with ratio $1/2$: $$R_m \leq \frac{1}{a_{m+1} a_{m+2}} + \frac{1}{2} \cdot \frac{1}{a_{m+1} a_{m+2}} + \frac{1}{2^2} \cdot \frac{1}{a_{m+1} a_{m+2}} + \cdots = \frac{2}{a_{m+1} a_{m+2}}.$$

**Step 7: Final Contradiction**

For $m \geq N_2 - 1$, use the tight tail bound to write: $x_m = D_m R_m \leq \frac{2 D_m}{a_{m+1} a_{m+2}}.$ Since $D_m = P_{m+1} = P_m a_{m+1}$, substitute to simplify: $$x_m \leq \frac{2 P_m a_{m+1}}{a_{m+1} a_{m+2}} = \frac{2 P_m}{a_{m+2}}.$$ Express $P_m$ and $a_{m+2}$ in terms of $r_m$ and $d_{m+2}$: $$P_m = e^{Q_m} = e^{2^m r_m}, \quad a_{m+2} = e^{b_{m+2}} = e^{d_{m+2} 2^{m+2}} = e^{4 d_{m+2} 2^m}.$$ Thus: $$\frac{P_m}{a_{m+2}} = e^{2^m r_m - 4 d_{m+2} 2^m} = e^{2^m (r_m - 4 d_{m+2})}.$$ Since $r_m \to R = 2D$ and $d_{m+2} \to D$, choose $\epsilon = D/5 > 0$. There exists $M \geq N_2 - 1$ such that for all $m \geq M$: $$r_m < 2D + \epsilon, \quad d_{m+2} > D - \epsilon.$$ Substitute into the exponent: $$r_m - 4 d_{m+2} < (2D + \epsilon) - 4(D - \epsilon) = 2D + \epsilon - 4D + 4\epsilon = -2D + 5\epsilon.$$ With $\epsilon = D/5$, this simplifies to: $$r_m - 4 d_{m+2} < -2D + 5 \cdot \frac{D}{5} = -D < 0.$$ Thus for $m \geq M$: $$\frac{P_m}{a_{m+2}} < e^{2^m (-D)} = e^{-D 2^m},$$ so: $$x_m \leq 2 e^{-D 2^m}.$$ Since $D > 0$, $e^{-D 2^m} \to 0$ as $m \to \infty$, so $x_m \to 0$. This contradicts Step 1, where $x_m \geq 1/Q > 0$ for all $m \geq 1$.

Therefore, the assumption that $S$ is rational is false. The sum $S$ is irrational.

[^1]: <https://www.volcengine.com/docs/82379/1391869?lang=zh>

[^2]: <https://docs.byteplus.com/en/docs/legal/data_authorization_agreement_modelark>
