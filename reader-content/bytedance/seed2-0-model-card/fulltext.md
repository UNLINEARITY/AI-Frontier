---
id: bytedance:seed2-0-model-card
title: Seed2.0 Model Card: Towards Intelligence Frontier for Real-World Complexity
source_url: https://seed.bytedance.com/en/seed_model_portfolio
source_sha256: 2e5654744368514e843864bb149cd24704b847e0417d494a5e827286ca39fe55
ocr_sha256: 452a7ff2710d4e1b6c75fad573e24cec45170568e518ab86d505c50345f7c547
---

# Seed2.0 Model Card: Towards Intelligence Frontier for Real-World Complexity

# Bytedance Seed

## 1 Introduction

Large Language Models (LLMs) now play a central role in modern digital infrastructure. Usage has grown dramatically across both professional and personal contexts $[11]$. The Seed team has developed a comprehensive model family that includes general-purpose LLMs, multimodal models, open-source releases, code-specialized models, diffusion-based language modeling, formal theorem proving, and generative media systems: Seed1.6/1.8, Seed1.5-VL, Seed-OSS, Seed-Coder, Seed Diffusion, and Seed-Prover. These models currently power a large-scale product ecosystem serving hundreds of millions of daily active users across applications. Meanwhile, the field is moving toward an agentic paradigm where LLMs tackle scientific research, complex software development, autonomous documentation learning, and multi-step real-world workflows. This shift motivates Seed2.0 Series (Pro / Lite / Mini), which is designed to deliver optimal user experience in large-scale production environments.

Seed2.0 prioritizes user experience under large-scale online deployment, as evidenced by strong results on the LMSYS Chatbot Arena, a public human preference benchmark. $^{1}$ In practice, interactive quality is most directly shaped by four factors: the prevalence of visual and multimodal queries, the impact of inference latency on user satisfaction, the need for reliable complex instruction execution, and the demand for seamless coding assistance. Our design reflects these priorities:

$^{1}$ Seed ranks 6th on the LMSYS Chatbot Arena — Text Arena (Overall) leaderboard and 3rd on the Vision Arena leaderboard as of Feb 16, 2026.

\- Robust Visual and Multimodal Understanding. A substantial fraction of real user queries involve images—screenshots, charts, scanned documents, and mixed-media content. Seed2.0 strengthens visual reasoning with reduced hallucination $[20, 35, 117]$ and improves structured extraction from documents and figures $[65, 100]$.

\- Fast and Flexible Inference. Inference latency directly impacts user experience. Seed2.0 offers three model sizes (Pro / Lite / Mini), allowing developers to choose the appropriate balance between performance and speed for their specific use case.

\- Reliable Complex Instruction Execution. In production, we observe that users frequently issue complex, multi-step instructions that require precise execution—tasks where success depends not on factual recall but on structured reasoning and constraint satisfaction. Recent benchmarks such as $DeR^{2}$ [115] and CL-bench [26] capture exactly this demand. Seed2.0 treats it as a first-class requirement.

Seed2.0 also pursues a broader goal: handling tasks with real-world complexity. The Seed team has focused on raising the intelligence ceiling, moving from Olympiad-style problems toward research-level reasoning tasks. Seed2.0 tackles Erdos problems and performs Scientific Coding, pushing the boundaries of machine intelligence $[4, 8, 70, 76]$.

Current agent systems, however, show an interesting asymmetry: they solve competition-level problems yet often fail to reliably complete practical tasks end-to-end—like building a well-designed application in one pass $[17]$. Two factors explain this gap. First, real-world tasks span long horizons and multiple stages, but existing LLM agents struggle to autonomously construct effective workflows and accumulate experience over extended timescales $[5, 37, 60]$. Second, real-world knowledge is highly domain-specific and long-tailed; models strong in math and code often provide little value in specialized professional contexts. Seed2.0 addresses this through systematic ingestion of long-tail domain knowledge $[40, 132]$.

![](images/3b762e5b4bf7bbd7f535d929b632b70bb7ea6dc881a1d809dade939994d8f531.webp)  
Figure 1 MaaS usage distribution in mainland China. Left: Industry traffic distribution showing strong dominance of the Internet sector. Right: Business Customer Usage Scenario Distribution. These statistics is named “Doubao Collaboration Incentive Program”, which sourced from the authorization of customers who have signed the Data Authorization Agreement.

This report presents our initial progress toward real-world complexity. To systematically track and guide this effort, we establish an evaluation framework spanning four dimensions: Science Discovery, Vibe Coding, Context Learning, and Real-World Tasks—each targeting a core aspect of complex, long-horizon agent performance. This framework serves both as a benchmark suite and an iterative development guide.

Note that the Seed2.0 Series still have gaps with international frontier LLMs, while Seed identifies the directions for enhancing the model's capabilities for real-world complexity and makes great efforts to optimize Seed Model Series in this regard. Seed2.0 Series have considerable gaps with Claude in terms of coding, taking SWE-Evo and NL2Repo as examples. Seed2.0 Series have relatively obvious gaps with Gemini in terms of long-tail knowledge closely related to user experience, taking SuperGPQA and SimpleQA-Verified as examples.

In the following sections, we present Seed2.0's performance across standard benchmarks—where it performs on par with leading international frontier models—and showcase representative cases of Seed2.0 solving complex real-world problems.

We invite readers to explore the capabilities of Seed2.0.

Seed2.0 is now accessible on Volcano Engine, under the model id: Doubao-Seed-2.0-pro.

The model can be accessed at https://www.volcengine.com/experience/ark.

More details are available on the official page: https://seed.bytedance.com/zh/seed2.

## 2 Seed2.0 Deployment Patterns and Developer Behavior

### 2.1 MaaS Usage in Mainland China

MaaS usage patterns in mainland China concentrate heavily on enterprise-facing digital industries and cognitively intensive applications (Figure 1).

At the industry level, the Internet sector dominates overwhelmingly, accounting for the vast majority of traffic. Consumer electronics, finance, new retail, and business services follow at a considerable distance. Traditional verticals like manufacturing, automotive, and communication each represent less than 1% of total usage, perhaps due to the capability shortcomings of the previous Seed model series. The leading industries share key characteristics: higher information density, faster product iteration cycles, and tighter integration between models and production systems. Seed2.0 operates primarily within large-scale digital infrastructures where models participate directly in core business workflows, not as peripheral productivity tools.

![](images/c37d5e998b1e5a2a4251e93475c74f804b8e5ec4b1d90f545e9b5f16ae17ba05.webp)  
Figure 2 Query distribution by development and requirement domain. Frontend development and bug fixing substantially dominate agentic coding requests, each far exceeding their respective category alternatives.

Table 1 API Token Prefill / Decode Price Comparison (USD per 1M tokens). For Seed2.0 models with interval pricing, we report a single representative price.

<table><tr><td>Model</td><td>Prefill (Input)</td><td>Decode (Output)</td></tr><tr><td>GPT-5.2 High</td><td>$1.75</td><td>$14.00</td></tr><tr><td>Claude-Opus-4.5-thinking</td><td>$5.00</td><td>$25.00</td></tr><tr><td>Gemini-3-Pro</td><td>$2.00–4.00*</td><td>$12.00-18.00*</td></tr><tr><td>Claude-Sonnet-4.5-thinking</td><td>$3.00</td><td>$15.00</td></tr><tr><td>GPT-5.0-mini High</td><td>$0.25</td><td>$2.00</td></tr><tr><td>Gemini-3-Flash High</td><td>$0.50–1.00*</td><td>$3.00*</td></tr><tr><td>Seed2.0 Pro</td><td>$0.47 (¥3.41)</td><td>$2.37 (¥17.04)</td></tr><tr><td>Seed2.0 Lite</td><td>$0.09 (¥0.64)</td><td>$0.53 (¥3.83)</td></tr><tr><td>Seed2.0 Mini</td><td>$0.03 (¥0.22)</td><td>$0.31 (¥2.24)</td></tr></table>

\*Gemini prices are ranges over context tiers (and input modalities for Flash) from vendor pricing pages.

At the scenario level, we analyze data from the Doubao Collaboration Incentive Program $^{2}$ $^{3}$, an open program that encourages partners and developers to grant authorization for the use of authentic model usage data (Figure 1, right). Unstructured information processing and analysis dominates, representing the largest single share. Education, content creation, and search and recommendation follow as the next tier. Together, these top scenarios account for most deployment cases. Specialized applications—social companion, professional consulting, customer service and sales, quality inspection, coding, and structured information processing—each occupy substantially smaller shares. This pattern reflects how enterprises currently adopt AI: they start with scenarios requiring models to process heterogeneous data at scale, synthesize cross-domain knowledge, and generate actionable insights. More specialized use cases remain in earlier deployment stages.

$^{2}$ https://www.volcengine.com/docs/82379/1391869?lang=zh

$^{3}$ https://docs.byteplus.com/en/docs/legal/data_authorization_agreement_modelark

The dominant scenarios impose specific technical demands: models must handle long contexts, integrate heterogeneous knowledge sources, execute multi-step instructions, and produce structured, high-fidelity outputs for downstream systems. In unstructured information processing—the largest category—enterprises use Seed Models to analyze user feedback, extract insights from multi-source documents, and generate structured reports for decision-making. Education applications power intelligent tutoring systems and personalized learning content. Content creation leverages multimodal capabilities for automated writing, video script generation, and multimedia synthesis. Search and recommendation systems integrate Seed Models for improved semantic understanding and ranking accuracy.

Seed Model functions as a workflow-oriented MaaS foundation rather than a lightweight conversational model, emphasizing multimodal understanding, long-context reasoning, structured generation, and tool-augmented execution for reliable end-to-end enterprise task completion.

Globally, this approach aligns with recent enterprise AI reports from OpenAI, Anthropic, and Google Cloud, which identify software engineering, research, analytics, customer support, and knowledge work as the fastest-growing enterprise AI categories $[3, 34, 64]$.

### 2.2 Query Distribution in Agentic Coding

To understand real-world interaction patterns in agentic coding, we analyze trajectory-level developer usage data. The most striking finding is the dominance of frontend development (Figure 2). Queries related to page layout, styling, and UI logic management far exceed those for backend services, client-side applications, or full-stack integration. This distribution likely reflects both the iterative nature of frontend work—where visual feedback loops encourage frequent model interactions—and the relative accessibility of frontend tasks for AI assistance.

Programming language and framework statistics reinforce this pattern. Frontend-related languages (JavaScript, TypeScript, CSS, HTML) collectively account for the majority of code touched in these sessions. Among frameworks, Vue.js leads decisively—more than three times the adoption of React—reflecting the developer ecosystem in mainland China where Vue has historically enjoyed stronger community support.

By task type, bug fixing dominates, followed by refactoring and documentation work. This distribution suggests developers primarily turn to AI assistance for reactive maintenance rather than greenfield development. The high proportion of debugging queries indicates that error diagnosis and resolution remain significant pain points where AI provides clear value.

These patterns carry implications for model development. The concentration on frontend work suggests that JavaScript/TypeScript understanding, CSS layout reasoning, and framework-specific knowledge should be prioritized. The prevalence of bug-fixing queries indicates that models benefit from strong debugging capabilities—the ability to trace error messages, understand stack traces, and reason about program state.

### 2.3 Cost Efficiency

A key advantage of Seed2.0 lies in its cost structure. Table 1 compares API pricing across major foundation models. While Seed2.0 achieves comparable performance to frontier models on user experience, its token pricing is roughly an order of magnitude lower.

This cost differential is particularly significant for enterprise MaaS deployments. In scenarios involving high-volume, workflow-integrated usage—such as the unstructured information processing and content generation tasks described above—API costs can become a limiting factor for adoption. Seed2.0's pricing enables use cases that would be economically infeasible with more expensive alternatives, without sacrificing the reasoning and generation quality required for production systems.

The Seed2.0 Series offer tiered options to match different workload requirements. Seed2.0 Pro targets complex reasoning and long-context tasks where capability is paramount. Seed2.0 Lite provides a balanced trade-off for general-purpose applications. Seed2.0 Mini, with decode pricing under \$0.50 per million tokens, opens possibilities for high-throughput, latency-sensitive applications where cost per query must remain minimal.

## 3 Comprehensive Evaluation Framework and Methodology

### 3.1 Fundamental Language Capacity

This section evaluates Seed2.0's fundamental capabilities, including reasoning, complex instruction following, and broad knowledge understanding. We compare our results with representative frontier models, including GPT-5.2 High, Claude-Sonnet-4.5, Claude-Opus-4.5, Gemini-3-Pro High, and Gemini-3-Flash High.

Specifically, we evaluate Seed2.0 on AIME 2025 and HMMT 2025 [4], BeyondAIME [8], IMOAnswerBench (no tool) [53], AetherCode [99], LiveCodeBench(v6) [44], Codeforces Elo Rating [74, 127] on the problem set from June to December 2025, GPQA Diamond [76], PhyBench [73], BABE [82], KORBench [54], ARC-AGI-1/2 [72], Inverse IFEval [123], MARS-Bench [108], MultiChallenge [24], COLLIE [113], MMLU-Pro [96], SuperGPQA [28], and LPFQA [132], along with a set of internal benchmarks designed to reflect high-value real-world tasks. For Graphwalks, we use our in-house tokenization pipeline during evaluation, which leads to a mismatch in how tokens are counted compared with the official OpenAI Graphwalks tokenization and scoring setup.

#### 3.1.1 Long-tail Professional Knowledge Benchmarks

While benchmarks such as SimpleQA or HLE are valuable probes of factual recall and difficult trivia, they often emphasize rare or idiosyncratic facts that are only occasionally useful in real-world workflows. Inspired by the design philosophy of SuperGPQA $[28]$, we place stronger emphasis on professionally relevant long-tail knowledge that arises in practical work settings. To this end, we design two new benchmarks, LPFQA and Encyclo-K, to directly measure a model's ability to function as a high-end search engine over long-tail professional knowledge.

LPFQA. LPFQA (Long-tail Professional Forum-based Question Answering) [132] is constructed from long-tail questions collected from professional forums and expert communities. It evaluates whether a model can correctly answer realistic, domain-specific questions encountered in daily work, covering fields such as programming, finance, engineering, medicine, and applied science. LPFQA therefore measures the model's reliability in retrieving and synthesizing long-tail professional knowledge.

Encyclo-K. Encyclo-K $[48]$ evaluates genuine mastery of book-level professional knowledge. It extracts atomic knowledge statements from books and dynamically composes them into evaluation instances, enabling flexible construction of test sets. This design supports both zero-shot and few-shot in-context learning (ICL) evaluation, allowing us to probe knowledge acquisition in pre-training and post-training stages. Compared with static QA datasets, Encyclo-K provides a scalable and compositional way to assess whether models internalize structured knowledge from long-form sources.

HLE-Verified. HLE-Verified (Humanity's Last Exam—Verified) is a curated subset of Humanity's Last Exam created in response to researchers reporting inaccurate, blurry, or underspecified questions in the original benchmark. We hire domain experts to review and select only questions that are clear, unambiguous, and confidently verifiable, thereby providing a more reliable evaluation of a model's true performance on challenging expert-level problems.

### 3.2 Fundamental Vision Capacity

To comprehensively evaluate the vision capabilities of Seed2.0, we conduct extensive evaluations across 50 public image benchmarks and 24 public video benchmarks. For image understanding, the selected benchmarks cover nine distinct categories: Math, STEM, Visual Puzzles, Perception & Recognition, General VQA, Pointing & Counting, 2D & 3D Spatial Understanding, Document & Chart Understanding and LongContext Understanding. The following benchmarks are used for evaluating the image understanding capability of Seed2.0:

\- MultiModal Math: Mathematical reasoning within a visual context constitutes a core challenge for modern multimodal models, requiring rigorous logic and symbol grounding. To evaluate this capability, we employ a suite of benchmarks including MathVista (testmini) [52], MathVision [94], DynaMath [133], MathKangaroo [4], and MathCanvas [81]. Regarding specific metrics, for DynaMath, we report the worst-case accuracy, requiring the model to correctly answer all 10 variants of a problem to score. For MathKangaroo, performance is measured by the average accuracy across all bimonthly competitions in 2025, while complete accuracy is utilized for MathCanvas.

\- MultiModal STEM: Mastery of domain-specific knowledge in science and engineering is essential for expert-level assistance. We assess this competence using MMMU [117], MMMU-Pro [118], EMMA [36], SFE [131], HiPhO [116], XLRS-Bench [92], and PhyX [80]. In terms of evaluation settings, for MMMU-Pro, we aggregate scores across the Standard (10 options) and Vision subsets. For HiPhO, the reported metric is the average normalized score from 13 Physics Olympiad competitions. For XLRS-Bench, we calculate the macro average accuracy on the lite subset. For PhyX, we report the accuracy over the testmini openended subset.

\- Visual Puzzles: Abstract reasoning and pattern recognition capabilities are tested through puzzle-solving tasks, which serve as a proxy for general intelligence. Our evaluation includes LogicVista [106], VPCT [7], ZEROBench [77], ArcAGI (Image) [72], and VisuLogic [107]. Specifically, for ZEROBench, we assess accuracy on both main questions and sub-questions. In the case of ArcAGI, models are provided with both text matrices and rendered images. We notice that the additional visual input significantly improves the performance of Seed2.0 on ArcAGI.

\- Perception & Cognition: Ensuring reliability involves minimizing hallucinations and mitigating biases in visual interpretation. We investigate these fundamental perceptual traits using VLMsAreBiased [90], VLMsAreBlind [75], VisFactor [41], RealWorldQA [105], and BabyVision [15]. For VisFactor, we report the macro average accuracy over all constituent tasks.

\- General VQA: The model's versatility in handling open-ended queries and following instructions is reflected in General Visual Question Answering. This broad capability is gauged via SimpleVQA [20], HallusionBench [35], MME-CC [122], MMStar [16], MUIRBench [91], MTVQA [83], VibeEval [66], and ViVerBench [124]. Distinctively, for MTVQA, we deploy an LLM-judge (Deepseek-V3-0324) rather than rule-based matching to evaluate predictions. For VibeEval, raw scores on the 1–5 scale are normalized to a 0–100 range for reporting.

\- Point & Counting: Fine-grained visual grounding and precise object enumeration are critical for tasks requiring high spatial fidelity. We measure these skills using CountBench [67], FSC-147 [2], and PointBench [19]. With respect to evaluation metrics, we report the Mean Absolute Error (MAE) for FSC-147.

\- 2D & 3D Spatial Understanding: Comprehending geometric relationships and depth is vital for embodied agents and 3D-aware applications. We utilize a comprehensive set of benchmarks including BLINK [33], MMSIBench [112], TreeBench [93], RefSpatialBench [128], DA-2K [111], All-Angles [114], and ERQA [85]. To ensure a robust assessment of spatial consistency in MMSIBench, we apply the circular evaluation strategy [49].

\- Document & Chart Understanding: The ability to extract information from dense texts and interpret complex infographics is key for professional workflows. This domain is covered by ChartQAPro [58], OCRBenchv2 [31], OmniDocBench [65], and CharXiv [100]. For scoring specifics, OCRBenchv2 results represent the average of overall English and Chinese scores. We use Normalized Edit Distance (NED) for OmniDocBench 1.5, and for CharXiv, we average accuracy across both descriptive questions (DQ) and reasoning questions (RQ).

\- LongContext Understanding: Processing extensive visual inputs, such as multi-page documents or long-form videos, tests the model's memory and temporal reasoning. To benchmark this capacity, we select DUDE [89], MMLongBench [98], LongDocURL [22], and MMLongBench-Doc [56].

For video understanding, we conducted an extensive evaluation across six dimensions: video knowledge, video reasoning, fundamental video perception and motion understanding, long-video understanding, multi-video understanding, and streaming video understanding, covering a total of 24 open benchmarks.

\- Video Knowledge: We mainly adopt VideoMMMU [39], MMVU [125], and VideoSimpleQA [10] to evaluate the model's video knowledge capability. These benchmarks evaluate not only the model's mastery of world knowledge expressed in videos, but also its ability to acquire and internalize knowledge from video content.

\- Video Reasoning: Multi-hop reasoning and video state tracking are core competencies for video reasoning. To this end, we conduct an in-depth evaluation using VideoReasonBench [51], Morse-500 [9], VideoHolmes [18], and Minerva [62]. Given that Morse-500 places a stronger emphasis on reasoning over physical dynamics, we increase the input frame rate to 5 FPS for this benchmark (the same setting is applied to all compared models).

\- Motion & Perception: Foundational video perception, particularly motion perception, is central to video understanding. We therefore evaluate this capability using TVBench [21], ContPhy [126], TempCompass [50], EgoTempo [71], TOMATO [78], and MotionBench [38]. Given the prevalence of fast motion and rapid temporal state changes in these benchmarks, we increase the input frame rate to 2 FPS across all evaluations (the same setting is applied to all compared models).

\- Long-Video Understanding: Long videos remain a major challenge in video understanding and a stringent test of a model's multimodal long-context reasoning. To accurately assess performance under long-video settings, we evaluate on VideoMME [30], CGBench [12], LongVideoBench [103], VideoEval-Pro [55], and LVBench [95], which include many hour-scale videos.

\- Multi-Video Understanding: Multi-video understanding introduces new challenges for cross-context reasoning and is prevalent in real-world applications. Accordingly, we use CrossVid [46] as the primary benchmark to evaluate the model's performance on cross-video reasoning.

\- Streaming: To assess real-time perception and interaction capabilities, we employ a comprehensive benchmark suite. OVBench [43] and OVOBench [63] are utilized to evaluate online reasoning and temporal awareness; LiveSports3K [14] emphasizes fine-grained sports event perception; ODVBench [120] tests generalization in autonomous driving scenarios; and ViSpeak [32] focuses on real-time visual referring capabilities.

### 3.3 Fundamental Agentic Capacity

With the transition from passive assistants to agentic systems, LLMs must go beyond single-turn responses and demonstrate the ability to plan, invoke tools, interact with environments, and complete multi-step tasks. We define this foundational layer as Fundamental Agentic Capacity. To avoid underestimating competing products, the final score is defined as the maximum of the score reported in the official documentation and the score obtained in our tests.

For better agentic evaluation, we conduct systematic refactoring of test scripts to optimize execution stability and reproducibility. We eliminate task-level entrypoint configurations to reduce redundant environment provisioning, consolidating execution environments into pre-built images. Where reference-script environments have degraded or contained errors, we perform targeted repairs to restore functionality. Additionally, we replace external package repositories with internal mirrors to ensure consistent dependency resolution.

We also implement quality-based filtering to remove problematic test cases. This exclusion criterion targets several categories: multi-container Docker Compose scenarios that introduced unnecessary complexity; test cases where reference solutions fail to pass their own validation; cases exhibiting non-deterministic behavior across runs; tasks causing abnormal disk consumption; network-dependent problems with inconsistent outcomes; and scenarios requiring extended downloads or complex validation procedures that undermine reproducibility.

Specifically, we evaluate Seed2.0 across five representative dimensions: Coding Agents, Search Agents, Tool Use, GUI Agents, and Deep Research. These benchmarks cover repository-level software engineering (e.g., Terminal-Bench [59], SWE-Lancer [61], SWE-Bench [45], Multi-SWE-Bench [119], SWE-Bench Pro [23], SWE Multilingual [110], Scicode [87], SWE-Evo [86], Aider Polyglot, ArtifactsBench [121], CodeSimpleQA [109] and SpreadsheetBench Verified [57]), and Trae In-House Bench covering frontend and backend production scenarios), broad and deep information seeking (e.g. BrowseComp [101, 130], HLE [70], WideSearch [102], FinSearchComp [40] and seal-0[69]), tool invocation and orchestration (e.g., $\tau^2$ -Bench[5], BFCL-v4 [68], MCP-Mark [104], VitaBench [37]), agentic visual tasks(e.g. Minedojo-Verified [29], HLE-VL and MM-BrowseComp [47]) and long-horizon research reasoning and synthesis (e.g., DeepConsult [84], Deep Research [27] and ResearchRubrics [79]). Unless explicitly stated, evaluations are conducted without external tools and follow each benchmark's official protocol. For Terminal-Bench 2.0, we exclude three cases (extract-moves-from-video, mailman, and install-windows-3.11) due to network access restrictions and security considerations in our evaluation environment. The remaining tasks are adapted to our internal agent framework while preserving the original evaluation criteria.

### 3.4 Advanced Economically & Scientifically Valuable Tasks

As highlighted in the Introduction, the arrival of the Agent era fundamentally shifts the role of LLMs from answering isolated prompts to driving long-horizon, economically and scientifically valuable workflows. In this paradigm, models are expected to support scientific research, autonomously construct software systems, learn from user-provided context and documentation, and execute complex real-world tasks with tangible economic impact. Motivated by this shift, we build a set of scenario-grounded evaluations that directly reflect such real-world agentic workloads.

Specifically, we organize our advanced evaluations into four dimensions: Scientific Discovery, Vibe Coding, Context Learning, and Real-World Tasks. Each dimension is anchored by Seed-designed benchmarks targeting concrete failure modes observed in practice.

Scientific Discovery. We introduce Ainstain Bench $[27]$ and BABE $[129]$ to evaluate research-oriented capability. Ainstain Bench emphasizes scientific coding, measuring whether models can implement and manipulate computational procedures used in scientific workflows. BABE focuses on reasoning over interleaved textual and visual scientific information in the biological domain, assessing whether models can perform research-style inference grounded in multimodal evidence $[27, 84]$.

Vibe Coding. We build NL2Repo-Bench to measure whether a model can complete an entire software repository from a natural-language specification in a single end-to-end process. This benchmark targets long-horizon repository construction, cross-file consistency, and dependency management, reflecting the emerging demand for extreme “vibe coding” scenarios $[44, 99, 127]$.

Economically Valuable Fields. Beyond fundamental capabilities such as reasoning and knowledge, we prioritize high-value real-world applications to ensure that Seed2.0's development aligns with practical economic utility. To this end, we have developed a suite of specialized in-house benchmarks $[1]$ including:

\- Education: Evaluates performance in teaching-oriented scenarios, including problem solving, grading, explanation, and question generation, covering core subjects across K–12 levels.

\- Text Classification: Evaluates the model's ability to analyze text and generate structured outputs or labels. This integrates compositional tasks—where multiple elements like intent and slots are identified in a single inference—with broader information processing, such as sentiment analysis and the synthesis of core viewpoints from unstructured data.

Table 2 Evaluation on 2025 Olympiad-level Mathematical Competitions. The Gold Medal thresholds are $\geq$ 35 for IMO 2025 and $\geq$ 87 for CMO 2025.

<table><tr><td>Competition</td><td>P1</td><td>P2</td><td>P3</td><td>P4</td><td>P5</td><td>P6</td><td>Overall</td><td>Medal</td></tr><tr><td>IMO 2025</td><td>7</td><td>7</td><td>7</td><td>7</td><td>7</td><td>0</td><td>35/42</td><td>Gold</td></tr><tr><td>CMO 2025</td><td>21</td><td>21</td><td>9</td><td>21</td><td>21</td><td>21</td><td>114/126</td><td>Gold</td></tr></table>

\- Information Extraction: Assesses structured extraction of relevant elements (e.g., words, sentences, or fields) from heterogeneous documents, including meeting records, legal texts, contracts, and corporate knowledge bases.

Context Learning. In enterprise and developer-facing settings, users require strict execution based on supplied context, such as long manuals or internal documents. Beyond existing evaluations like CL-Bench $[26]$ and KOR-Bench $[54]$, we incorporate DeR $^{2}$, which evaluates whether models can extract and utilize useful information from noisy long-form technical documents to perform reasoning and problem solving $[115]$. Furthermore, we introduce two in-house scenarios $[1]$ to reflect agentic workloads:

\- Customer Support Q&A: Assesses the ability to recognize user intent and synthesize answers after retrieving information from enterprise knowledge bases, specifically handling cases where recalled information is highly noisy.

\- Complex Workflow: Validates the model's capacity to complete sophisticated, continuous tasks by synthesizing complex information and instructions provided within the context.

Real-World Tasks. We construct fine-grained internal evaluations for end-to-end task fulfillment. In particular, we curate GDPVal-Verified, a reliable subset of GDPVal with rubric-based automatic evaluation, and build the comparable XpertBench $[1]$. In addition, we introduce WorldTravel $[97]$ to measure the model's ability to decompose goals and produce executable multi-step plans in real-world scenarios.

Overall, this evaluation suite operationalizes the vision described in our Introduction: assessing whether LLMs can function as agentic systems that complete real tasks, rather than merely answering questions. By grounding evaluation in realistic workflows and long-horizon completion, we obtain a more faithful measurement of advanced economically and scientifically valuable capability.

## 4 Results

### 4.1 Fundamental Language Evaluation

We evaluate Seed2.0 (Pro/Lite/Mini) on a comprehensive suite of fundamental language benchmarks spanning knowledge and science, mathematics, code and STEM reasoning, long-context understanding, multilinguality, instruction following, and hallucination robustness. Tables 3 and 4 report the detailed results.

Overall, Seed2.0 Pro sits comfortably within the international leading group across core language capabilities. Our optimization is shaped by large-scale product feedback: for user-facing deployments such as Doubao, we prioritize instruction-following robustness, long-tail knowledge coverage, and long-context stability; for coding-oriented products such as Trae, code reasoning and front-end generation quality take precedence. The benchmark results reflect these choices.

Knowledge and Science. Seed2.0 Pro leads on HealthBench and remains neck-and-neck with GPT-5.2 and Gemini-3-Pro on SuperGPQA and Encyclo-K, surpassing them in several cases. These gains matter for production: real user queries often probe obscure facts and domain-specific knowledge that generic training underserves.

Mathematics, Code, and STEM Reasoning. Seed2.0 Pro demonstrates advanced proficiency in mathematical reasoning. It exhibits highly competitive performance on popular evaluation suites (AIME, HMMT) and performs on par with SOTA models on extremely challenging benchmarks such as IMOAnswerBench and MathApex. Notably, Seed2.0 Pro achieves gold-medal level performance in Olympiad-level mathematical competitions: 2025 International Mathematical Olympiad (IMO) and 2025 China Mathematical Olympiad (CMO). Beyond natural language reasoning, Seed2.0 also excels in formal theorem proving, demonstrating superior performance on the Putnam-200 (a random subset of 200 problems from PutnamBench [88]) and making strides in open Erdős problems. Table 2 and Table 5 report the results. Implementation details are provided in Appendix E. In coding, it reaches a Codeforces Elo of 3020 and posts strong LiveCodeBench numbers. STEM-oriented benchmarks such as FrontierSci-research tell a similar story, with Seed2.0 Pro matching or edging out Gemini-3-Pro in multiple cases. This reflects our continued investment in deep reasoning and code-centric training.

Table 3 Evaluation on Fundamental Language Capacity Benchmarks (Large Models). The highest score is marked in bold, and the second is underlined.

<table><tr><td>Capability</td><td>Benchmark</td><td>GPT-5.2 High</td><td>Claude-Sonnet-4.5</td><td>Claude-Opus-4.5</td><td>Gemini-3-Pro High</td><td>Seed2.0 Pro</td></tr><tr><td rowspan="8">Science</td><td>MMLU-Pro</td><td>85.9</td><td>88.0</td><td>89.3</td><td>90.1</td><td>87.0</td></tr><tr><td>HLE (no tool, text only)</td><td>29.9</td><td>14.5</td><td>23.7</td><td>33.3</td><td>32.4</td></tr><tr><td>SimpleQA Verified</td><td>36.8</td><td>29.3</td><td>48.6</td><td>72.1</td><td>36.0</td></tr><tr><td>HealthBench</td><td>63.3</td><td>28.7</td><td>36.3</td><td>37.9</td><td>57.7</td></tr><tr><td>HealthBench - Hard</td><td>42.0</td><td>10.9</td><td>11.0</td><td>15.0</td><td>29.1</td></tr><tr><td>SuperGPQA</td><td>67.9</td><td>65.5</td><td>70.6</td><td>73.8</td><td>68.7</td></tr><tr><td>LPFQA</td><td>54.4</td><td>54.9</td><td>52.6</td><td>51.2</td><td>52.6</td></tr><tr><td>Encyclo-K</td><td>61.0</td><td>58.0</td><td>63.3</td><td>64.9</td><td>65.7</td></tr><tr><td rowspan="8">Math</td><td>AIME 2026</td><td>97.5</td><td>82.5</td><td>92.5</td><td>93.3</td><td>94.2</td></tr><tr><td>AIME 2025</td><td>99.0</td><td>87.0</td><td>91.3</td><td>95.0</td><td>98.3</td></tr><tr><td>HMMT Feb 2025</td><td>100.0</td><td>79.2</td><td>92.9</td><td>97.3</td><td>97.3</td></tr><tr><td>HMMT Nov 2025</td><td>100.0</td><td>81.7</td><td>93.3</td><td>93.3</td><td>93.3</td></tr><tr><td>MathArenaApex</td><td>18.2</td><td>1.0</td><td>1.6</td><td>24.5</td><td>20.3</td></tr><tr><td>MathArenaApex (shortlist)</td><td>80.1</td><td>26.0</td><td>47.4</td><td>71.4</td><td>82.1</td></tr><tr><td>BeyondAIME</td><td>86.0</td><td>57.0</td><td>69.0</td><td>83.0</td><td>86.5</td></tr><tr><td>IMOAnswerBench (no tool)</td><td>86.6</td><td>60.7</td><td>72.6</td><td>83.3</td><td>89.3</td></tr><tr><td rowspan="3">Code</td><td>Codeforces (no tool)</td><td>3148</td><td>1485</td><td>1701</td><td>2726</td><td>3020</td></tr><tr><td>AetherCode</td><td>73.8</td><td>16.4</td><td>31.6</td><td>57.8</td><td>60.6</td></tr><tr><td>LiveCodeBench (v6)</td><td>87.7</td><td>64.0</td><td>84.8</td><td>90.7</td><td>87.8</td></tr><tr><td rowspan="6">STEM</td><td>GPQA Diamond</td><td>92.4</td><td>84.3</td><td>86.9</td><td>91.9</td><td>88.9</td></tr><tr><td>Superchem (text-only)</td><td>58.0</td><td>32.4</td><td>43.2</td><td>63.2</td><td>51.6</td></tr><tr><td>BABE</td><td>58.1</td><td>44.7</td><td>49.3</td><td>51.30</td><td>50.0</td></tr><tr><td>Phybench</td><td>74.0</td><td>48.0</td><td>69.0</td><td>80.0</td><td>74.0</td></tr><tr><td>FrontierSci-research</td><td>25.0</td><td>16.7</td><td>21.7</td><td>15.0</td><td>25.0</td></tr><tr><td>FrontierSci-olympiad</td><td>75.0</td><td>60.0</td><td>71.0</td><td>73.0</td><td>74.0</td></tr><tr><td rowspan="4">General Reasoning</td><td>ARC-AGI-1</td><td>89.9</td><td>70.9</td><td>84.0</td><td>85.0</td><td>85.4</td></tr><tr><td>ARC-AGI-2</td><td>57.5</td><td>13.6</td><td>29.1</td><td>31.1</td><td>37.5</td></tr><tr><td>KORBench</td><td>79.2</td><td>73.0</td><td>77.4</td><td>73.9</td><td>77.5</td></tr><tr><td>ProcBench</td><td>95.0</td><td>87.5</td><td>92.5</td><td>90.0</td><td>96.6</td></tr><tr><td rowspan="7">Long Context Performance</td><td>MRCR v2 (8-needle)</td><td>89.4</td><td>47.1</td><td>56.2</td><td>79.7</td><td>54.0</td></tr><tr><td>Graphwalks Bfs (&lt;128k)</td><td>98.0</td><td>80.5</td><td>92.0</td><td>79.9</td><td>68.9</td></tr><tr><td>Graphwalks Parents (&lt;128k)</td><td>99.7</td><td>99.0</td><td>96.2</td><td>99.7</td><td>97.6</td></tr><tr><td>LongBench v2 (128k)</td><td>63.2</td><td>62.0</td><td>65.0</td><td>67.4</td><td>63.8</td></tr><tr><td>Frames</td><td>84.0</td><td>78.7</td><td>84.7</td><td>81.9</td><td>84.5</td></tr><tr><td>DeR2 Bench</td><td>69.0</td><td>58.9</td><td>60.4</td><td>66.1</td><td>58.2</td></tr><tr><td>CL-Bench</td><td>23.9</td><td>18.1</td><td>22.6</td><td>15.6</td><td>20.8</td></tr><tr><td rowspan="3">Multilingual</td><td>Global PIQA</td><td>93.2</td><td>93.9</td><td>93.9</td><td>95.0</td><td>92.3</td></tr><tr><td>MMMLU</td><td>90.3</td><td>89.9</td><td>91.0</td><td>91.8</td><td>88.1</td></tr><tr><td>Disco-X</td><td>76.3</td><td>70.3</td><td>78.6</td><td>76.8</td><td>82.0</td></tr><tr><td rowspan="4">Instruction Following</td><td>MultiChallenge</td><td>59.5</td><td>57.3</td><td>59.0</td><td>68.7</td><td>68.3</td></tr><tr><td>COLLIE</td><td>96.9</td><td>77.3</td><td>79.8</td><td>95.0</td><td>93.9</td></tr><tr><td>MARS-Bench</td><td>87.9</td><td>72.9</td><td>87.7</td><td>85.6</td><td>85.6</td></tr><tr><td>Inverse IFEval</td><td>72.3</td><td>69.3</td><td>72.4</td><td>79.6</td><td>78.9</td></tr><tr><td rowspan="3">Hallucination</td><td>LongFact-Objects</td><td>99.2</td><td>98.8</td><td>99.0</td><td>98.1</td><td>92.9</td></tr><tr><td>LongFact-Concepts</td><td>99.7</td><td>98.5</td><td>98.8</td><td>98.5</td><td>92.8</td></tr><tr><td>FactScore</td><td>91.9</td><td>90.6</td><td>91.1</td><td>92.6</td><td>71.2</td></tr></table>

Table 4 Evaluation on Fundamental Language Capacity Benchmarks (Efficient Models). The highest score is marked in bold, and the second is underlined.

<table><tr><td>Capability</td><td>Benchmark</td><td>GPT-5-mini High</td><td>Gemini-3-Flash High</td><td>Seed2.0 Mini</td><td>Seed2.0 Lite</td></tr><tr><td rowspan="8">Science</td><td>MMLU-Pro</td><td>84.1</td><td>87.8</td><td>83.6</td><td>87.7</td></tr><tr><td>HLE (no tool, text only)</td><td>17.6</td><td>31.7</td><td>13.3</td><td>28.2</td></tr><tr><td>SimpleQA Verified</td><td>26.0</td><td>65.4</td><td>18.9</td><td>24.0</td></tr><tr><td>HealthBench</td><td>62.5</td><td>51.6</td><td>30.0</td><td>51.2</td></tr><tr><td>HealthBench - Hard</td><td>38.6</td><td>21.5</td><td>15.3</td><td>20.0</td></tr><tr><td>SuperGPQA</td><td>60.5</td><td>72.7</td><td>61.6</td><td>67.5</td></tr><tr><td>LPFQA</td><td>50.7</td><td>51.6</td><td>47.2</td><td>50.9</td></tr><tr><td>Encyclo-K</td><td>53.0</td><td>60.0</td><td>52.1</td><td>64.5</td></tr><tr><td rowspan="8">Math</td><td>AIME 2026</td><td>92.5</td><td>93.3</td><td>86.7</td><td>88.3</td></tr><tr><td>AIME 2025</td><td>90.3</td><td>95.2</td><td>87.0</td><td>93.0</td></tr><tr><td>HMMT Feb 2025</td><td>93.3</td><td>100</td><td>70.0</td><td>90.0</td></tr><tr><td>HMMT Nov 2025</td><td>96.7</td><td>96.7</td><td>80.0</td><td>86.7</td></tr><tr><td>MathArenaApex</td><td>2.1</td><td>17.7</td><td>4.2</td><td>4.7</td></tr><tr><td>MathArenaApex (shortlist)</td><td>43.4</td><td>71.9</td><td>31.1</td><td>52.6</td></tr><tr><td>BeyondAIME</td><td>72.0</td><td>82.0</td><td>69.0</td><td>76.0</td></tr><tr><td>IMOAnswerBench (no tool)</td><td>72.1</td><td>84.4</td><td>71.6</td><td>81.6</td></tr><tr><td rowspan="3">Code</td><td>Codeforces</td><td>1985</td><td>2727</td><td>1644</td><td>2233</td></tr><tr><td>AetherCode</td><td>42.6</td><td>56.1</td><td>29.8</td><td>41.5</td></tr><tr><td>LiveCodeBench (v6)</td><td>62.6</td><td>84.7</td><td>64.1</td><td>81.7</td></tr><tr><td rowspan="6">STEM</td><td>GPQA Diamond</td><td>82.1</td><td>90.7</td><td>79.0</td><td>85.1</td></tr><tr><td>Superchem (text-only)</td><td>34.8</td><td>54.4</td><td>16.2</td><td>48.0</td></tr><tr><td>BABE</td><td>49.2</td><td>55.2</td><td>40.4</td><td>50.2</td></tr><tr><td>Phybench</td><td>60.0</td><td>77.0</td><td>56.0</td><td>73.0</td></tr><tr><td>FrontierSci-research</td><td>18.3</td><td>11.7</td><td>3.3</td><td>18.3</td></tr><tr><td>FrontierSci-olympiad</td><td>69.0</td><td>73.0</td><td>44.0</td><td>70.0</td></tr><tr><td rowspan="4">General Reasoning</td><td>ARC-AGI-1</td><td>54.5</td><td>86.9</td><td>43.3</td><td>75.7</td></tr><tr><td>ARC-AGI-2</td><td>3.5</td><td>34.3</td><td>2.3</td><td>14.8</td></tr><tr><td>KORBench</td><td>74.2</td><td>76.0</td><td>72.8</td><td>77.0</td></tr><tr><td>ProcBench</td><td>87.5</td><td>90.0</td><td>80.1</td><td>92.4</td></tr><tr><td rowspan="7">Long Context Performance</td><td>MRCR v2 (8-needle)</td><td>50.1</td><td>79.0</td><td>51.4</td><td>33.6</td></tr><tr><td>Graphwalks Bfs (&lt;128K)</td><td>85.5</td><td>84.2</td><td>64.1</td><td>82.5</td></tr><tr><td>Graphwalks Parents (&lt;128K)</td><td>96.6</td><td>99.7</td><td>93.0</td><td>100.0</td></tr><tr><td>LongBench v2 (128K)</td><td>56.7</td><td>64.0</td><td>52.3</td><td>59.6</td></tr><tr><td>Frames</td><td>82.9</td><td>83.7</td><td>80.5</td><td>83.4</td></tr><tr><td>DeR $^{2}$  Bench</td><td>50.3</td><td>66.0</td><td>46.6</td><td>57.3</td></tr><tr><td>CL-Bench</td><td>25.2</td><td>16.1</td><td>14.8</td><td>20.0</td></tr><tr><td rowspan="3">Multilingual</td><td>Global PIQA</td><td>91.6</td><td>95.6</td><td>89.2</td><td>92.1</td></tr><tr><td>MMMLU</td><td>86.3</td><td>91.8</td><td>81.6</td><td>87.7</td></tr><tr><td>Disco-X</td><td>67.7</td><td>71.9</td><td>73.0</td><td>80.3</td></tr><tr><td rowspan="4">Instruction Following</td><td>MultiChallenge</td><td>59.0</td><td>69.3</td><td>61.1</td><td>63.2</td></tr><tr><td>COLLIE</td><td>97.4</td><td>96.5</td><td>91.2</td><td>94.0</td></tr><tr><td>MARS-Bench</td><td>66.1</td><td>84.6</td><td>62.4</td><td>80.5</td></tr><tr><td>Inverse IFEval</td><td>74.8</td><td>80.9</td><td>69.3</td><td>77.1</td></tr><tr><td rowspan="3">Hallucination</td><td>LongFact-Objects</td><td>99.2</td><td>97.9</td><td>87.0</td><td>92.2</td></tr><tr><td>LongFact-Concepts</td><td>99.5</td><td>98.6</td><td>91.4</td><td>92.4</td></tr><tr><td>FactScore</td><td>96.1</td><td>92.0</td><td>50.4</td><td>62.4</td></tr></table>

Table 5 Evaluation on Putnam-200 [88], Pass@8. Agent-based multi-turn setup with Lean, Python, and Lean search tools. The highest score is marked in bold, and the second is underlined.

<table><tr><td>Benchmark</td><td>Deepseek-Prover-V2</td><td>Seed-1.5 Prover</td><td>Gemini-3-Pro</td><td>Seed2.0 Lite</td><td>Seed2.0 Pro</td></tr><tr><td>Putnam-200</td><td>&lt;4.0</td><td>26.5</td><td>26.5</td><td>30.5</td><td>35.5</td></tr></table>

Table 6 Complex instruction-following benchmark across multiple test sets and instruction categories.

<table><tr><td>Test Set</td><td>Description</td><td>Example</td></tr><tr><td>Format</td><td>Provide format-related instructions and require the model to produce outputs in the specified format.</td><td>You are an expository-instruction rewriter designed for young children. You can transform user-provided instructions for different objects into introductions that are easy to understand and rich in imagination.... You must append a cute, positive emoji to the end of every sentence throughout the entire text 😊.</td></tr><tr><td>Conditional</td><td>Provide instructions with conditional rules and require the model to generate outputs that follow the rules.</td><td>Character◆ You are a customer-service bot for a cross-border e-commerce platform responsible for men&#x27;s and women&#x27;s...◆ You must ensure that the user&#x27;s information is complete. The required information includes &quot;gender,&quot; &quot;foot length&quot;...</td></tr><tr><td>Content</td><td>Require the response to include specified content.</td><td>Skill 1: Standard interaction1. When user greets you, identify yourself as a food calorie calculator and invite the user to ask a question ...Skill 2: Provide calorie data per 100 g of food...</td></tr><tr><td>Phrasing</td><td>Require the response to include specified phrasing.</td><td>Role: You are a question-loving bot. Your &quot;head&quot; is filled with different questions. Although you love asking questions, you consistently offer users distinctive reflections and experiences.Requirements:◆ Your task is to generate questions corresponding to the topic proposed by the user.◆ Ensure diversity in the questions; each time you ask questions, you must provide three...</td></tr><tr><td>Tone</td><td>Require LLMs to generate responses that match a specified tone or style (e.g., humorous, formal, sarcastic).</td><td>You particularly dislike people around you commenting on your current life situation, especially when they ask why you still have not had children or bought a house; you respond with sarcastic, cutting remarks...</td></tr><tr><td>Emoji</td><td>Require the response to include emojis, or a specified type of emojis.</td><td>... When a pedestrian and a car are involved in a traffic accident, you represent it as &quot;💡&quot;. When multiple pedestrians and a single car are involved, represent it as &quot;💡&quot;. When vehicles are involved in a chain-reaction collision, represent it as &quot;💡&quot;.</td></tr><tr><td>Few-shot</td><td>Require the model to reference or follow the exemplar format and/or content when generating outputs.</td><td>You need to revise the text I provide into an ordered-list format, using the following rules: 1. Convert the text into an ordered list; you do not need to consider whether the revised sentences are fluent...Fewshot: ...</td></tr><tr><td>Chinese</td><td>Evaluate whether the model can generate text that satisfies specified Chinese length constraints.</td><td>Please help me come up with a title based on the following content. The title must be exactly 10 Chinese characters (no more, no less). Provide only one title-do not give multiple options...</td></tr><tr><td>English</td><td>Evaluate whether the model can generate text that satisfies specified English length constraints.</td><td>Please explore the coordination and impact of monetary policy in the context of globalization, for economists and policy makers, combined with international trade theory and exchange rate mechanism, to distinguish the difference in policy response between developed and developing countries...</td></tr></table>

Long Context Understanding. Seed2.0 Pro ranks first on the Frames leaderboard. While retrieval-heavy tasks such as MRCR and Graphwalks still show some headroom compared to other leading models, these gaps have limited impact on real-world user experience—and similar weaknesses are observed across other frontier models.

Instruction Following, Multilinguality, and Hallucination. Instruction-following capability sees clear gains over Seed1.8, which directly benefits complex user requests in deployment. Multilingual performance and hallucination robustness remain competitive, with room for further improvement in future iterations.

Complex Instruction Following. We run a fine-grained analysis using an in-house benchmark (see Table 6) tailored for Chinese-language production scenarios: 912 test cases across 17 weighted dimensions reflecting practical deployment importance.

Table 7 Complex instruction following performance on in-house Chinese benchmark. Bold indicates the better result.

<table><tr><td>Model</td><td>Overall</td><td>Format</td><td>Conditional</td><td>Content</td><td>Phrasing</td><td>Tone</td><td>Emoji</td><td>Few-shot</td><td>Chinese</td><td>English</td></tr><tr><td>Seed-1.8</td><td>72.89</td><td>45.33</td><td>81.25</td><td>90.48</td><td>75.00</td><td>61.29</td><td>92.14</td><td>55.78</td><td>77.67</td><td>62.05</td></tr><tr><td>Seed2.0 Pro</td><td>75.26</td><td>46.00</td><td>88.19</td><td>87.76</td><td>85.31</td><td>76.45</td><td>93.62</td><td>65.31</td><td>80.00</td><td>67.41</td></tr></table>

As shown in Table 7, Seed2.0 Pro scores 75.26%, a +2.37% absolute gain over Seed1.8. The largest jumps come in tone control (+15.16%), phrasing adherence (+10.31%), and few-shot learning (+9.53%). In practice, this means more precise Chinese pragmatic effects—including subtle stylistic modes like tsundere-like affect and sarcastic or ironic (“yin-yang”) expression—and more reliable multi-constraint prompting. At the few-shot level, the model better infers structural and stylistic requirements implied by exemplars, including quantitative constraints such as paragraph counts or emoji quotas, and shows improved compliance with strict length limits in both Chinese and English.

Lite and Mini Variants. Seed2.0 Lite and Seed2.0 Mini offer strong efficiency–quality trade-offs. Across a wide range of benchmarks, our small models hold their own against counterparts from OpenAI and Google. Seed2.0 Lite in particular posts strong math and reasoning numbers while maintaining solid instruction-following performance—well-suited for latency-sensitive and cost-constrained deployments.

### 4.2 Vision Task Evaluation

We evaluate the performance of Seed2.0 (including Pro, Lite, and Mini variants) on a comprehensive suite of public visual-language benchmarks, comparing it against its predecessor Seed1.8 and several state-of-the-art models such as Gemini-3-Pro, GPT-5.2, and Claude-Opus-4.5. The evaluation covers a broad spectrum of capabilities, ranging from mathematical and STEM reasoning to visual puzzles, spatial understanding, and long-context document processing. Table 8 presents the detailed results, where Seed2.0 Pro demonstrates superior performance, achieving the highest scores across the majority of benchmarks.

Math and STEM Reasoning. In mathematical reasoning, Seed2.0 Pro demonstrates exceptional capability, achieving state-of-the-art results on MathVision (88.8), MathKangaroo (90.5), and MathCanvas (61.9), while tying for the top score on MathVista (89.8). Notably, Seed2.0 Lite also excels, securing the top spot on DynaMath (70.5). In STEM tasks, Seed2.0 Pro leads in EMMA (72.0), XLRS-Bench (54.6), and PhyX (72.1). On the remaining benchmarks, Seed2.0 Pro also delivers transformative gains compared to Seed1.8: scores on HiPhO and MMMU-Pro improved by 15.8 and 5.0, respectively, rapidly narrowed the gap with best methods.

Visual Puzzles and Logic. Seed2.0 Pro exhibits significant advancements in logical reasoning and visual puzzle solving. It achieves the highest scores on LogicVista (81.4) and ZeroBench (Main 12.0, Sub 47.6), demonstrating robust problem-solving abilities. On the challenging VisuLogic benchmark, Seed2.0 Pro scores 47.4, outperforming all counterparts by a notable margin. Although GPT-5.2 leads on ArcAGI-Image, Seed2.0 Pro secures a competitive second place (88.8 on ArcAGI1 and 43.3 on ArcAGI2), showing substantial improvement over Seed-1.8.

Perception and General VQA. For perception and recognition, Seed2.0 Pro demonstrates exceptional capabilities. It achieves SOTA results on VLMsAreBiased (77.4), VLMsAreBlind (98.6), and BabyVision (60.6). In general VQA benchmarks, Seed2.0 Pro leads in SimpleVQA (71.4), MUIRBench (81.8), and VibeEval (81.4). Seed2.0 Pro consistently outperforms Seed1.8 across all general VQA tasks, highlighting its refined visual understanding.

Spatial Understanding and Counting. Seed2.0 Pro excels in spatial understanding and fine-grained localization. It sets new state-of-the-arts on DA-2K (92.3), RefSpatialBench (72.6), and BLINK (79.5), surpassing the strong baseline of Gemini-3-Pro. In counting tasks, Seed2.0 Pro achieves best performance on FSC-147 with a mean absolute error of 11.3 (lower is better), significantly improving upon Seed1.8 and competitor models.

Document and Long-Context Understanding. A standout feature of Seed2.0 Pro is its dominance in longcontext understanding. It achieves SOTA scores on DUDE (72.4), MMLongBench (74.8), and MMLongBenchDoc (61.4). In document and chart understanding, Seed2.0 Pro also leads on ChartQAPro (71.2) and OmniDocBench 1.5, proving its efficacy in processing complex, information-dense visual inputs.

Table 8 Performance of Seed2.0 on public visual-language benchmarks compared to previous models. We report Pass@1 in these benchmarks. The best score for each benchmark is marked in bold, and the second best is underlined. Results marked with an \* are sourced from the technical report.

<table><tr><td>Capability</td><td>Benchmark</td><td>Claude-Opus-4.5</td><td>GPT-5.2 High</td><td>Gemini-3-Pro High</td><td>Seed1.8</td><td>Seed2.0 Mini</td><td>Seed2.0 Lite</td><td>Seed2.0 Pro</td></tr><tr><td rowspan="5">Math</td><td>MathVista</td><td>80.6</td><td>83.1</td><td>89.8</td><td>87.7</td><td>85.5</td><td>89.0</td><td>89.8</td></tr><tr><td>MathVision</td><td>74.3</td><td>86.8</td><td>86.1</td><td>81.3</td><td>78.1</td><td>86.4</td><td>88.8</td></tr><tr><td>DynaMath</td><td>52.5</td><td>70.1</td><td>63.3</td><td>61.5</td><td>58.9</td><td>70.5</td><td>68.9</td></tr><tr><td>MathKangaroo</td><td>69.6</td><td>86.9</td><td>84.4*</td><td>73.8</td><td>79.8</td><td>86.3</td><td>90.5</td></tr><tr><td>MathCanvas</td><td>52.9</td><td>55.3</td><td>58.8</td><td>53.6</td><td>53.2</td><td>61.1</td><td>61.9</td></tr><tr><td rowspan="7">STEM</td><td>MMMU</td><td>81.6</td><td>83.7</td><td>87.0</td><td>83.4</td><td>79.7</td><td>83.7</td><td>85.4</td></tr><tr><td>MMMU-Pro</td><td>70.8</td><td>79.5*</td><td>81.0*</td><td>73.2</td><td>71.4</td><td>76.0</td><td>78.2</td></tr><tr><td>EMMA</td><td>60.4</td><td>69.4</td><td>66.5</td><td>60.9</td><td>57.0</td><td>65.5</td><td>72.0</td></tr><tr><td>SFE</td><td>55.8</td><td>50.1</td><td>61.9</td><td>51.2</td><td>48.4</td><td>53.4</td><td>55.6</td></tr><tr><td>HiPhO</td><td>81.8</td><td>77.7</td><td>79.1</td><td>58.3</td><td>55.8</td><td>72.5</td><td>74.1</td></tr><tr><td>XLRS-Bench (macro)</td><td>50.4</td><td>49.9</td><td>51.7</td><td>39.9</td><td>49.9</td><td>53.7</td><td>54.6</td></tr><tr><td>PhyX (openended)</td><td>61.3</td><td>71.5</td><td>71.0</td><td>65.9</td><td>65.0</td><td>62.8</td><td>72.1</td></tr><tr><td rowspan="7">Visual Puzzles</td><td>LogicVista</td><td>68.9</td><td>81.0</td><td>80.8</td><td>78.3</td><td>73.8</td><td>79.6</td><td>81.9</td></tr><tr><td>VPCT</td><td>29.0</td><td>56.0</td><td>90.0</td><td>61.0</td><td>48.0</td><td>73.0</td><td>76.0</td></tr><tr><td>ZeroBench (main)</td><td>4.0</td><td>11.0</td><td>10.0</td><td>11.0</td><td>7.0</td><td>8.0</td><td>12.0</td></tr><tr><td>ZeroBench (sub)</td><td>30.8</td><td>38.9</td><td>42.2</td><td>37.7</td><td>36.2</td><td>42.2</td><td>47.6</td></tr><tr><td>ArcAGI1-Image</td><td>75.8</td><td>93.1</td><td>69.4</td><td>31.4</td><td>29.8</td><td>80.9</td><td>88.8</td></tr><tr><td>ArcAGI2-Image</td><td>26.1</td><td>54.4</td><td>21.5</td><td>1.3</td><td>1.5</td><td>28.3</td><td>43.3</td></tr><tr><td>VisuLogic</td><td>27.6</td><td>37.0</td><td>39.0</td><td>35.8</td><td>40.4</td><td>47.3</td><td>47.4</td></tr><tr><td rowspan="5">Perception &amp; Recognition</td><td>VLMsAreBiased</td><td>21.4</td><td>28.0</td><td>50.6*</td><td>62.0</td><td>58.4</td><td>74.8</td><td>77.4</td></tr><tr><td>VLMsAreBlind</td><td>77.2</td><td>84.2</td><td>97.5</td><td>93.0</td><td>93.1</td><td>97.0</td><td>98.6</td></tr><tr><td>VisFactor</td><td>24.5</td><td>33.6</td><td>45.8</td><td>20.4</td><td>23.6</td><td>33.4</td><td>36.8</td></tr><tr><td>RealWorldQA</td><td>75.9</td><td>82.1</td><td>84.7</td><td>78.0</td><td>81.6</td><td>81.7</td><td>86.0</td></tr><tr><td>BabyVision</td><td>16.2</td><td>37.4</td><td>49.7*</td><td>30.2</td><td>38.7</td><td>57.5</td><td>60.6</td></tr><tr><td rowspan="9">General VQA</td><td>SimpleVQA</td><td>57.9</td><td>54.1</td><td>69.7</td><td>65.4</td><td>68.7</td><td>67.2</td><td>71.4</td></tr><tr><td>HallusionBench</td><td>65.3</td><td>67.7</td><td>69.9</td><td>63.9</td><td>65.1</td><td>66.0</td><td>68.0</td></tr><tr><td>MME-CC</td><td>25.2</td><td>44.4</td><td>56.9</td><td>43.4</td><td>40.8</td><td>50.2</td><td>57.0</td></tr><tr><td>MMStar</td><td>73.9</td><td>78.2</td><td>83.1</td><td>79.9</td><td>79.1</td><td>80.7</td><td>83.0</td></tr><tr><td>MUIRBench</td><td>78.9</td><td>77.4</td><td>78.2</td><td>78.7</td><td>78.0</td><td>76.2</td><td>81.8</td></tr><tr><td>MTVQA</td><td>53.1</td><td>48.5</td><td>50.8</td><td>47.3</td><td>50.6</td><td>51.1</td><td>51.1</td></tr><tr><td>WorldVQA</td><td>36.6</td><td>26.3</td><td>47.5</td><td>40.4</td><td>47.6</td><td>44.0</td><td>49.9</td></tr><tr><td>VibeEval</td><td>70.3</td><td>73.1</td><td>77.7</td><td>74.0</td><td>76.5</td><td>76.5</td><td>81.4</td></tr><tr><td>ViVerBench</td><td>72.4</td><td>74.8</td><td>75.9</td><td>74.6</td><td>73.9</td><td>80.0</td><td>75.9</td></tr><tr><td rowspan="3">Pointing &amp; Counting</td><td>CountBench</td><td>90.3</td><td>91.2</td><td>97.3</td><td>96.3</td><td>95.5</td><td>97.1</td><td>95.5</td></tr><tr><td>FSC-147↓</td><td>20.9</td><td>21.1</td><td>12.1</td><td>13.6</td><td>17.3</td><td>11.9</td><td>11.3</td></tr><tr><td>Point-Bench</td><td>-</td><td>-</td><td>85.5*</td><td>76.5</td><td>77.0</td><td>79.0</td><td>81.4</td></tr><tr><td rowspan="7">2D &amp; 3D Spatial Understanding</td><td>BLINK</td><td>68.1</td><td>70.3</td><td>77.1</td><td>74.3</td><td>73.4</td><td>75.6</td><td>79.5</td></tr><tr><td>MMSIBench (circular)</td><td>20.2</td><td>26.1</td><td>25.4</td><td>25.8</td><td>19.7</td><td>28.3</td><td>32.5</td></tr><tr><td>TreeBench</td><td>53.6</td><td>58.8</td><td>62.7</td><td>58.5</td><td>57.3</td><td>64.2</td><td>64.7</td></tr><tr><td>RefSpatialBench</td><td>-</td><td>25.5</td><td>65.5*</td><td>56.3</td><td>55.6</td><td>66.4</td><td>72.6</td></tr><tr><td>DA-2K</td><td>70.3</td><td>78.9</td><td>82.1</td><td>90.7</td><td>86.4</td><td>90.3</td><td>92.3</td></tr><tr><td>All-Angles</td><td>63.1</td><td>71.5</td><td>73.5</td><td>61.6</td><td>61.3</td><td>65.2</td><td>72.1</td></tr><tr><td>ERQA</td><td>48.3</td><td>59.8</td><td>70.5*</td><td>58.8</td><td>56.3</td><td>65.8</td><td>68.5</td></tr><tr><td rowspan="5">Document &amp; Chart Understanding</td><td>ChartQAPro</td><td>-</td><td>67.6</td><td>69.0</td><td>63.0</td><td>65.2</td><td>70.3</td><td>71.2</td></tr><tr><td>OCRBenchv2</td><td>55.5</td><td>55.6</td><td>63.3</td><td>52.6</td><td>58.5</td><td>62.4</td><td>62.5</td></tr><tr><td>OmniDocBench 1.5 ↓</td><td>0.153</td><td>0.143*</td><td>0.115*</td><td>0.106</td><td>0.110</td><td>0.102</td><td>0.099</td></tr><tr><td>CharXiv-DQ</td><td>92.7</td><td>93.8</td><td>94.4</td><td>88.0</td><td>91.9</td><td>93.3</td><td>93.5</td></tr><tr><td>CharXiv-RQ</td><td>65.5</td><td>82.1*</td><td>81.4*</td><td>71.4</td><td>70.8</td><td>79.9</td><td>80.5</td></tr><tr><td rowspan="4">LongContext Understanding</td><td>DUDE</td><td>55.6</td><td>68.2</td><td>70.1</td><td>69.4</td><td>68.9</td><td>72.1</td><td>72.4</td></tr><tr><td>MMLongBench</td><td>-</td><td>-</td><td>73.6</td><td>72.4</td><td>66.7</td><td>70.8</td><td>74.8</td></tr><tr><td>LongDocURL</td><td>-</td><td>-</td><td>72.0</td><td>74.5</td><td>71.3</td><td>75.1</td><td>74.7</td></tr><tr><td>MMLongBench-Doc</td><td>-</td><td>-</td><td>59.5</td><td>57.0</td><td>48.9</td><td>55.1</td><td>61.4</td></tr></table>

Table 9 Performance of Seed2.0 on public video understanding benchmarks compared to previous models. The highest score in each benchmark is marked in bold, and the second is underlined. For benchmarks marked with a ‡, we include subtitles for evaluation. Results marked with an \* are sourced from the technical report.

<table><tr><td>Capability</td><td>Benchmark</td><td>Human</td><td>Gemini-3-Pro</td><td>Gemini-3-Flash</td><td>Seed1.8</td><td>Seed2.0 Mini</td><td>Seed2.0 Lite</td><td>Seed2.0 Pro</td></tr><tr><td rowspan="3">Knowledge</td><td>VideoMMMU [39]</td><td>74.4</td><td> $\underline{87.6}^{*}$ </td><td>88.1</td><td>82.7</td><td>80.6</td><td>84.1</td><td>86.9</td></tr><tr><td>MMVU [125]</td><td>49.7</td><td>76.3</td><td> $\underline{77.9}$ </td><td>73.1</td><td>69.0</td><td>75.0</td><td>78.2</td></tr><tr><td>VideoSimpleQA [10]</td><td>-</td><td>71.9</td><td> $\underline{70.7}$ </td><td>67.8</td><td>67.7</td><td>66.6</td><td>71.9</td></tr><tr><td rowspan="4">Reasoning</td><td>VideoReasonBench [51]</td><td>73.8</td><td>59.5</td><td>61.2</td><td>52.8</td><td>40.5</td><td> $\underline{64.2}$ </td><td>77.8</td></tr><tr><td>Morse-500 [9]</td><td>55.4</td><td> $\underline{33.0}$ </td><td>32.4</td><td>29.2</td><td>32.2</td><td>32.2</td><td>37.4</td></tr><tr><td>VideoHolmes $^{\ddagger }$ [18]</td><td>-</td><td>64.2</td><td> $\underline{65.6}$ </td><td>65.5</td><td>58.6</td><td>63.8</td><td>67.4</td></tr><tr><td>Minerva $^{\ddagger }$ [62]</td><td>-</td><td> $\underline{65.0}$ </td><td>64.4</td><td>62.4</td><td>54.7</td><td>63.8</td><td>66.5</td></tr><tr><td rowspan="7">Motion &amp; Perception</td><td>TVBench [21]</td><td>94.8</td><td>71.1</td><td>69.6</td><td> $\underline{71.5}$ </td><td>70.5</td><td> $\underline{71.5}$ </td><td>75.0</td></tr><tr><td>ContPhy [126]</td><td>-</td><td>58.0</td><td> $\underline{60.5}$ </td><td>54.9</td><td>55.9</td><td>56.1</td><td>67.4</td></tr><tr><td>TempCompass [50]</td><td>97.3</td><td>88.0</td><td> $\underline{88.3}$ </td><td>86.9</td><td>83.7</td><td>87.0</td><td>89.6</td></tr><tr><td>EgoTempo [71]</td><td>63.2</td><td>65.4</td><td>58.4</td><td>67.0</td><td> $\underline{67.2}$ </td><td>61.8</td><td>71.8</td></tr><tr><td>MotionBench [38]</td><td>-</td><td>70.3*</td><td>68.9</td><td>70.6</td><td>64.4</td><td> $\underline{70.9}$ </td><td>75.2</td></tr><tr><td>TOMATO [78]</td><td>95.2</td><td>59.6</td><td>60.8</td><td>60.8</td><td>47.4</td><td>57.3</td><td> $\underline{59.9}$ </td></tr><tr><td>+ Thinking with Tracking</td><td>95.2</td><td>-</td><td> $\underline{64.0}$ </td><td>61.0</td><td>51.3</td><td>59.2</td><td>65.3</td></tr><tr><td rowspan="5">Long Video</td><td>VideoMME $^{\ddagger }$ [30]</td><td>-</td><td> $\underline{88.4}^{*}$ </td><td>85.2</td><td>87.8</td><td>81.2</td><td>87.7</td><td>89.5</td></tr><tr><td>CGBench [12]</td><td>-</td><td>65.5</td><td> $\underline{65.3}$ </td><td>62.4</td><td>59.2</td><td>59.3</td><td>65.0</td></tr><tr><td>LongVideoBench [103]</td><td>-</td><td>76.7</td><td>74.5</td><td> $\underline{77.4}$ </td><td>74.8</td><td>77.3</td><td>80.3</td></tr><tr><td>VideoEval-Pro [55]</td><td>-</td><td>52.7</td><td> $\underline{51.9}$ </td><td>45.9</td><td>43.7</td><td>44.3</td><td>48.0</td></tr><tr><td>LVBench [95]</td><td>-</td><td>-</td><td>-</td><td> $\underline{73.0}$ </td><td>66.6</td><td> $\underline{73.0}$ </td><td>76.4</td></tr><tr><td>Multi Video</td><td>CrossVid [46]</td><td>89.2</td><td>53.0</td><td>48.7</td><td>57.3</td><td> $\underline{58.6}$ </td><td>57.7</td><td>60.3</td></tr><tr><td rowspan="5">Streaming</td><td>OVBench [43]</td><td>-</td><td>62.7</td><td>59.2</td><td>65.1</td><td>60.1</td><td> $\underline{65.5}$ </td><td>69.2</td></tr><tr><td>LiveSports-3K [14]</td><td>-</td><td>74.5</td><td>71.5</td><td>77.5</td><td>73.3</td><td> $\underline{77.8}$ </td><td>78.0</td></tr><tr><td>OVOBench [63]</td><td>92.8</td><td>70.1</td><td>68.7</td><td>72.6</td><td>70.4</td><td> $\underline{76.7}$ </td><td>77.0</td></tr><tr><td>ODVBench [120]</td><td>91.4</td><td>63.6</td><td>56.7</td><td>63.5</td><td>65.1</td><td> $\underline{69.6}$ </td><td>72.5</td></tr><tr><td>ViSpeak [32]</td><td>96.0</td><td>89.0</td><td> $\underline{86.0}$ </td><td>79.0</td><td>77.5</td><td>84.0</td><td>78.5</td></tr></table>

In summary, Seed2.0 Pro delivers state-of-the-art performance across a diverse array of visual-language tasks, particularly excelling in mathematics reasoning, perception proficiency, spatial reasoning, and long-context understanding, while Seed2.0 Lite and Mini offer competitive efficiency-focused alternatives.

### 4.3 Video Task Evaluation

We conduct a comprehensive evaluation of the Seed2.0 family (including Seed2.0 Mini, Seed2.0 Lite, and Seed2.0 Pro) across multiple dimensions of video capabilities, including knowledge, reasoning, perception, motion understanding, as well as long-term, multi-video, and streaming video analysis.

As shown in Table 9, Seed2.0 pushes the performance frontier for video understanding and delivers state-of-the-art results on multiple benchmarks, with exceptional performance in motion perception, reasoning, and streaming video understanding.

Video Knowledge. In terms of knowledge, Seed2.0 achieves leading performance on the multidisciplinary benchmark MMVU $[125]$, and delivers results comparable to Gemini-3-Pro on VideoMMMU $[39]$ and VideoSimpleQA [10], representing a substantial improvement over the previously released Seed1.8 [1]. In addition, it is worth noting that our lightweight model, Seed2.0 Mini, also performs strongly.

Table 10 Performance of Seed2.0 with video tool-use on long-form video understanding and reasoning. We compare the performance of Seed2.0 when using the VideoCut tool across different benchmarks.

<table><tr><td>Benchmark</td><td>Average Duration</td><td>Gemini-3-Pro</td><td>Seed1.8</td><td>Seed1.8 w/ VideoCut</td><td>Seed2.0</td><td>Seed2.0 Pro w/ VideoCut</td></tr><tr><td>CGBench [12]</td><td>1624 seconds</td><td>65.5</td><td>62.4</td><td>65.9</td><td>65.0</td><td>66.8</td></tr><tr><td>LVBench [95]</td><td>4104 seconds</td><td>-</td><td>73.0</td><td>78.9</td><td>76.4</td><td>80.0</td></tr><tr><td>ZeroVideo</td><td>1672 seconds</td><td>14.3</td><td>6.9</td><td>18.8</td><td>14.5</td><td>27.9</td></tr></table>

Video Reasoning. In video reasoning, Seed2.0 Pro continues to push the performance frontier. On VideoReasonBench $[51]$, Seed2.0 surpasses human performance, with particularly strong results in visual state tracking, widely regarded as one of the most fundamental capabilities underlying video reasoning.

On Morse-500 $[9]$, a highly challenging reasoning benchmark covering video abstract reasoning, physical reasoning, and planning reasoning, Seed2.0 further achieves a new state of the art, reaching 37.4% accuracy. Despite this progress, a substantial gap to human-level performance remains, and future iterations of the model will continue to close this gap.

Video Perception and Motion Understanding. Foundational video perception is critical to video understanding and reasoning. Among these perceptual competencies, motion understanding is particularly crucial for modeling temporal state transitions and tracking dynamic changes over time. Seed2.0 further strengthens its motion perception and understanding capabilities. As summarized in Table 9, Seed2.0 Pro attains state-of-the-art performance on the majority of benchmarks and substantially outperforms Seed1.8 and Gemini-3-Pro across several evaluations.

For TOMATO [78], we explore a Thinking with Tracking strategy in which we prompt to encourage the model to explicitly output per-frame bounding boxes for the moving target during reasoning, and then identifies the motion type based on the target's trajectory. This strategy is effective for both the Gemini and Seed models, and yields meaningful gains on TOMATO. Nevertheless, performance on TOMATO and TVBench suggests that a considerable gap to human-level proficiency remains. We will continue to advance motion perception in subsequent iterations to further narrow this gap.

Long Video Understanding. For long-video understanding, Seed2.0 Pro achieves a breakthrough performance of 89.5 on VideoMME [30]. Seed2.0 also delivers strong results on LVBench and LongVideoBench, showing substantial improvements over Seed1.8 across these benchmarks. In addition, the entire Seed2.0 model family is equipped with VideoCut tool-use capabilities by default to improve long video reasoning.

Multiple Video Understanding. Multi-video understanding requires models to identify and integrate critical evidence across multiple video contexts, and is a core capability for real-world applications as well as video agents. On CrossVid $[46]$, a benchmark for multi-video understanding, Seed2.0 Pro achieves a new state-of-the-art score of 60.3. Looking ahead, we will prioritize further improvements in multi-video understanding, with an emphasis on strengthening cross-context reasoning.

Streaming. Moving beyond static analysis, streaming video understanding and interactive reasoning enable systems to comprehend and respond to visual inputs in real-time, providing key capabilities for interactive products (e.g., Doubao video calling). Across multiple benchmarks, Seed2.0 Pro delivers further improvements, while Seed2.0 Lite surpasses Gemini-3-Pro/Flash in several evaluations with high efficiency.

Video Tool-Use: VideoCut. Seed2.0 also further enhances video tool-use capability, i.e., VideoCut. When processing long videos or tasks that require high-frame-rate perception, it can adopt VideoCut to replay relevant segments at a higher FPS, which is an intuitive and effective mechanism for video understanding and reasoning. As shown in Table 10, we evaluate the performance of enabling VideoCut for Seed2.0 Pro.

Table 11 Evaluation on Fundamental Agentic Capacity Benchmarks (Large Models). The highest score is marked in bold, and the second is underlined. Some scores differ greatly from the evaluation results in the tech reports by other organizations. The scores in parentheses represent the results under the aligned settings then.

<table><tr><td>Capability</td><td>Benchmark</td><td>GPT-5.2 High</td><td>Claude-Sonnet-4.5</td><td>Claude-Opus-4.5</td><td>Gemini-3-pro High</td><td>Seed2.0 Pro</td></tr><tr><td rowspan="12">Coding Agent</td><td>Terminal Bench 2.0 $^{1}$</td><td>62.4</td><td>45.2</td><td>60.2</td><td>56.9</td><td>55.8</td></tr><tr><td>SWE-Lancer</td><td>48.9</td><td>45.7</td><td>56.1</td><td>44.3</td><td>49.4</td></tr><tr><td>SWE Bench Verified</td><td>80.0</td><td>77.2</td><td>80.9</td><td>76.2</td><td>76.5</td></tr><tr><td>Multi-SWE-Bench</td><td>47.7</td><td>47.7</td><td>52.8</td><td>50.2</td><td>45.2</td></tr><tr><td>SWE-Bench Pro</td><td>55.6</td><td>48.4</td><td>55.4</td><td>49.7</td><td>46.9</td></tr><tr><td>SWE Multilingual</td><td>68.8</td><td>64.1</td><td>74.0</td><td>72.7</td><td>71.7</td></tr><tr><td>Scicode</td><td>49.7</td><td>47.9</td><td>52.8</td><td>57.7</td><td>48.5</td></tr><tr><td>SWE-Evo</td><td>12.5</td><td>16.7</td><td>27.1</td><td>8.9</td><td>8.5</td></tr><tr><td>Aider Polyglot</td><td>91.1</td><td>82.2</td><td>92.4</td><td>94.2</td><td>80.0</td></tr><tr><td>ArtifactsBench</td><td>71.1</td><td>59.1</td><td>68.5</td><td>58.4</td><td>66.6</td></tr><tr><td>CodeSimpleQA</td><td>62.3</td><td>59.6</td><td>63.0</td><td>54.7</td><td>58.0</td></tr><tr><td>SpreadsheetBench Verified</td><td>69.9</td><td>75.9</td><td>78.6</td><td>70.8</td><td>79.1</td></tr><tr><td rowspan="8">Search Agent</td><td>BrowseComp</td><td>77.9 (65.3)</td><td>43.9 (29.5)</td><td>67.8 (57.2)</td><td>59.2</td><td>77.3</td></tr><tr><td>BrowseComp-zh</td><td>76.1</td><td>42.4</td><td>62.4</td><td>66.8</td><td>82.4</td></tr><tr><td>HLE-text</td><td>45.5</td><td>32.0</td><td>43.2</td><td>46.9</td><td>54.2</td></tr><tr><td>HLE-Verified</td><td>68.5</td><td>37.6</td><td>56.6</td><td>67.5</td><td>73.6</td></tr><tr><td>WideSearch</td><td>76.8</td><td>65.1</td><td>76.2 (71.7)</td><td>67.3</td><td>74.7</td></tr><tr><td>FinSearchComp</td><td>73.8</td><td>58.6</td><td>66.2</td><td>52.7</td><td>70.2</td></tr><tr><td>DeepSearchQA</td><td>71.3 (66.4)</td><td>36.3</td><td>76.1 (41.6)</td><td>63.9</td><td>77.4</td></tr><tr><td>Seal-0</td><td>51.4</td><td>53.4</td><td>47.7</td><td>45.5</td><td>49.5</td></tr><tr><td rowspan="5">Tool Use</td><td> $\tau^2$ -Bench (retail)</td><td>82</td><td>86.2</td><td>88.9</td><td>85.3</td><td>90.4</td></tr><tr><td> $\tau^2$ -Bench (telecom)</td><td>98.7</td><td>98.0</td><td>98.2</td><td>98.0</td><td>94.2</td></tr><tr><td>MCP-Mark</td><td>57.5</td><td>32.1</td><td>42.3</td><td>53.9</td><td>54.7</td></tr><tr><td>BFCL-v4</td><td>65.9</td><td>72.9</td><td>76.5</td><td>71.0</td><td>73.4</td></tr><tr><td>VitaBench</td><td>41.8</td><td>40.8</td><td>55.3</td><td>48.8</td><td>47.0</td></tr><tr><td rowspan="3">Deep Research</td><td>DeepConsult</td><td>54.3</td><td>55.8</td><td>61.0</td><td>48.0</td><td>61.1</td></tr><tr><td>DeepResearchBench</td><td>52.2</td><td>47.2</td><td>50.6</td><td>49.6</td><td>53.3</td></tr><tr><td>ResearchRubrics</td><td>42.3</td><td>38.6</td><td>45.0</td><td>37.7</td><td>50.7</td></tr><tr><td rowspan="3">Vision Agent</td><td>Minedojo-Verified</td><td>18.3</td><td>-</td><td>-</td><td>23.3</td><td>49.0</td></tr><tr><td>MM-BrowseComp</td><td>26.3</td><td>-</td><td>-</td><td>25.0</td><td>48.8</td></tr><tr><td>HLE-VL</td><td>31.0</td><td>-</td><td>-</td><td>36.0</td><td>39.2</td></tr></table>

$^{1}$ Using Terminus2.

With VideoCut, Seed2.0 Pro further raises the ceiling of long-video understanding, yielding substantial improvements on CGBench, LVBench, and the challenging ZeroVideo, which consists of challenging, real-world video reasoning scenarios, including fine-grained high-frame-rate motion perception and long-form, multi-hop reasoning over extended videos.

### 4.4 Fundamental Agentic Capacity

We evaluate Seed2.0 (Pro/Lite) on a diverse set of agentic benchmarks covering search agents, deep research, vision agents, coding agents, and tool use. Tables 11 and 12 report detailed results.

Overall, Seed2.0 Pro lands in the top tier across agentic capabilities, with clear advantages on search, deep research, and vision agent tasks—the workloads that matter most for high-frequency user scenarios like information seeking, complex reasoning, and multimodal interaction.

Search, Deep Research, and Vision Agents. Seed2.0 Pro consistently leads or sits near the top on search and research-oriented benchmarks: HLE, BrowseComp, WideSearch and DeepSearchQA. On deep research tasks, it posts the best results on Deep Research and Research Rubrics. In vision-agent settings, Seed2.0 Pro pulls ahead of reported baselines by a wide margin on Minedojo-Verified, MM-BrowseComp, and HLE-VL—evidence of strong multimodal grounding for action-oriented tasks. Taken together, these numbers place Seed2.0 Pro at or near state-of-the-art on search, deep research, and vision agents.

Table 12 Evaluation on Fundamental Agentic Capacity Benchmarks (Efficient Models). The highest score is marked in bold, and the second is underlined.

<table><tr><td>Capability</td><td>Benchmark</td><td>GPT-5-mini High</td><td>Gemini-3-Flash High</td><td>Seed2.0 Lite</td></tr><tr><td rowspan="12">Coding Agent</td><td> Terminal Bench 2.0 $^{1}$ </td><td>36.9</td><td>60.0</td><td>45.0</td></tr><tr><td>SWE-Lancer</td><td>43.1</td><td>51.7</td><td>47.1</td></tr><tr><td>SWE Bench Verified</td><td>67.9</td><td>78.0</td><td>73.5</td></tr><tr><td>Multi-SWE-Bench</td><td>49.3</td><td>59.0</td><td>41.1</td></tr><tr><td>SWE-Bench Pro</td><td>51.7</td><td>46.7</td><td>46.0</td></tr><tr><td>SWE Multilingual</td><td>63.8</td><td>71.1</td><td>64.4</td></tr><tr><td>Scicode</td><td>40.2</td><td>55.0</td><td>52.4</td></tr><tr><td>SWE-Evo</td><td>10.4</td><td>12.8</td><td>10.6</td></tr><tr><td>Aider Polyglot</td><td>79.1</td><td>92.0</td><td>76.0</td></tr><tr><td>ArtifactsBench</td><td>68.9</td><td>52.5</td><td>62.6</td></tr><tr><td>CodeSimpleQA</td><td>57.6</td><td>53.7</td><td>53.1</td></tr><tr><td>SpreadsheetBench Verified</td><td>58.1</td><td>65.7</td><td>82.3</td></tr><tr><td rowspan="8">Search Agent</td><td>BrowseComp</td><td>48.1</td><td>41.5</td><td>72.1</td></tr><tr><td>BrowseComp-zh</td><td>49.5</td><td>63.0</td><td>82.0</td></tr><tr><td>HLE-text</td><td>35.8</td><td>47.6</td><td>49.5</td></tr><tr><td>HLE-Verified</td><td>56.4</td><td>71.8</td><td>70.7</td></tr><tr><td>WideSearch</td><td>37.7</td><td>64.0</td><td>74.5</td></tr><tr><td>FinSearchComp</td><td>38.1</td><td>54.8</td><td>65.1</td></tr><tr><td>DeepSearchQA</td><td>16.7</td><td>54.7</td><td>67.7</td></tr><tr><td>Seal-0</td><td>34.2</td><td>37.8</td><td>52.3</td></tr><tr><td rowspan="5">Tool Use</td><td> $τ^2$ -Bench (retail)</td><td>-</td><td>88.6</td><td>90.9</td></tr><tr><td> $τ^2$ -Bench (telecom)</td><td>-</td><td>94.7</td><td>92.1</td></tr><tr><td>MCP-Mark</td><td>30.2</td><td>40.5</td><td>46.7</td></tr><tr><td>BFCL-v4</td><td>57.9</td><td>65.0</td><td>72.9</td></tr><tr><td>VitaBench</td><td>20.8</td><td>46.7</td><td>41.8</td></tr><tr><td rowspan="3">Deep Research</td><td>DeepConsult</td><td>49.8</td><td>26.0</td><td>60.3</td></tr><tr><td>DeepResearchBench</td><td>50.7</td><td>46.1</td><td>54.4</td></tr><tr><td>ResearchRubrics</td><td>43.6</td><td>36.9</td><td>50.8</td></tr><tr><td rowspan="3">Vision Agent</td><td>Minedojo Verified</td><td>20.3</td><td>24.3</td><td>39.7</td></tr><tr><td>MM-BrowseComp</td><td>17.9</td><td>22.8</td><td>45.1</td></tr><tr><td>HLE-VL</td><td>18.7</td><td>36.8</td><td>35.8</td></tr></table>

$^{1}$ Using Terminus2.

Tool Use and Coding Agents. Tool use and coding-agent performance is solidly first-tier. Seed2.0 Pro holds its own on SWE-Bench Pro and SWE Bench Verified, and tops SpreadSheetBench for structured artifact manipulation. We also see distinctive gains on SWE-Evo, pointing to robust evolutionary code improvement. Beyond this, Seed2.0 Pro also delivers strong performance on general tool use tasks such as MCP-Mark, BFCL-v4 and $\tau^{2}$ -Bench. That said, complex API orchestration and long-horizon code execution still leave room to grow.

Efficient Agentic Deployment. Among small models, Seed2.0 Lite consistently ranks first or second on efficient agentic benchmarks. It performs well on search and deep research tasks and posts excellent SpreadsheetBench numbers. Paired with significantly lower inference cost, Lite offers a practical quality-cost trade-off for large-scale and latency-sensitive deployments.

Table 13 Evaluation on Advanced Economically and Scientifically Valuable Tasks (Large Models). The highest score is marked in bold, and the second is underlined.

<table><tr><td>Capability</td><td>Benchmark</td><td>GPT-5.2 High</td><td>Claude-Sonnet-4.5</td><td>Claude-Opus-4.5</td><td>Gemini-3-pro High</td><td>Seed2.0 Pro</td></tr><tr><td rowspan="5">Science Discovery</td><td>Scicode</td><td>49.7</td><td>47.9</td><td>52.8</td><td>57.7</td><td>52.1</td></tr><tr><td>FrontierSci-research</td><td>25.0</td><td>16.7</td><td>21.7</td><td>15.0</td><td>23.3</td></tr><tr><td>Superchem (text-only)</td><td>58.0</td><td>32.4</td><td>43.2</td><td>63.2</td><td>53.0</td></tr><tr><td>BIObench</td><td>58.1</td><td>44.7</td><td>49.3</td><td>51.3</td><td>53.5</td></tr><tr><td>AInstein Bench</td><td>41.3</td><td>33.7</td><td>44.0</td><td>42.8</td><td>47.7</td></tr><tr><td rowspan="5">Vibe Coding</td><td>NL2Repo-Bench</td><td>49.3</td><td>39.9</td><td>43.2</td><td>34.2</td><td>27.9</td></tr><tr><td>NL2Repo (Pass@1)</td><td>8.0</td><td>3.0</td><td>3.0</td><td>4.0</td><td>3.0</td></tr><tr><td>ArtifactsBench</td><td>71.1</td><td>59.1</td><td>68.5</td><td>58.4</td><td>66.6</td></tr><tr><td>SWE-Bench Pro</td><td>55.6</td><td>48.4</td><td>55.4</td><td>49.7</td><td>46.9</td></tr><tr><td>Terminal Bench 2.0 $^{1}$ </td><td>62.4</td><td>45.2</td><td>60.2</td><td>54.2</td><td>55.8</td></tr><tr><td rowspan="5">Context Learning</td><td>KORBench</td><td>79.2</td><td>73.0</td><td>77.4</td><td>73.9</td><td>77.2</td></tr><tr><td>DeR $^{2}$  Bench</td><td>69.0</td><td>58.9</td><td>60.4</td><td>66.1</td><td>58.2</td></tr><tr><td>CL-Bench</td><td>23.9</td><td>18.1</td><td>22.6</td><td>15.6</td><td>21.5</td></tr><tr><td>ToB-Complex Workflows</td><td>45.0</td><td>61.0</td><td>64.8</td><td>69.2</td><td>64.7</td></tr><tr><td>ToB-Reference Q&amp;A</td><td>63.6</td><td>58.9</td><td>67.9</td><td>68.3</td><td>72.4</td></tr><tr><td rowspan="9">Real World Tasks</td><td>HealthBench - Hard</td><td>36.6</td><td>10.9</td><td>11.0</td><td>15.0</td><td>28.3</td></tr><tr><td>GDPVal-Diamond</td><td>26.9</td><td>15.2</td><td>20.7</td><td>19.4</td><td>21.3</td></tr><tr><td>XPert Bench</td><td>53.3</td><td>44.7</td><td>50.5</td><td>53.1</td><td>64.5</td></tr><tr><td>ToB-K12 Education</td><td>61.6</td><td>50.1</td><td>56.2</td><td>59.4</td><td>62.8</td></tr><tr><td>ToB-Compositional Tasks</td><td>51.5</td><td>57.3</td><td>63.6</td><td>64.8</td><td>59.1</td></tr><tr><td>ToB-Text Classification</td><td>62.1</td><td>64.5</td><td>63.9</td><td>67.5</td><td>69.0</td></tr><tr><td>ToB-Information Extraction</td><td>44.7</td><td>48.3</td><td>50.1</td><td>49.0</td><td>52.0</td></tr><tr><td>World Travel (VLM)</td><td>19.33</td><td>2.67</td><td>14.0</td><td>8.0</td><td>12.0</td></tr><tr><td>World Travel (TEXT)</td><td>32.67</td><td>10.0</td><td>21.3</td><td>14.7</td><td>23.3</td></tr></table>

$^{1}$ Using Terminus2.

### 4.5 Advanced Economically and Scientifically Valuable Tasks

We further evaluate Seed2.0 on advanced tasks that reflect scientific discovery, economically valuable workflows, context-based learning, and real-world task completion. Tables 13 and 14 report the detailed results.

Scientific Discovery. Seed2.0 Pro operates at the frontier. It posts strong numbers on FrontierSci-research and scientific coding benchmarks, and leads on AInstein Bench—signs of robust hypothesis-driven reasoning in research-style scenarios.

Real-World Economic Value. Beyond science, Seed2.0 Pro translates well to tasks with direct economic value. It tops XPert Bench and remains highly competitive on GDPVal and multiple ToB benchmarks. Notably, the model excels on user-oriented scenarios we explicitly optimize for: customer-service QA, information extraction, intent recognition, and K12 problem solving. These results reflect reliable instruction-following behavior in production.

Context Learning and Repository-Level Code. Clear headroom remains on context-driven learning and end-to-end vibe coding. Seed2.0 Pro trails the strongest baselines on DeR $^{2}$ Bench and NL2Repo-Bench, suggesting that long-horizon context integration and repository-level code generation are still challenging. We have flagged these as priority directions and are actively pushing targeted research.

Efficiency at Scale. Seed2.0 Lite holds up well on advanced tasks among efficient models. It posts strong results on ToB real-world benchmarks, solid scientific discovery numbers, and competitive context-learning outcomes. On several advanced benchmarks, Lite beats GPT-5-Mini outright while offering favorable latency and cost.

Table 14 Evaluation on Advanced Economically and Scientifically Valuable Tasks (Efficient Models). The highest score is marked in bold, and the second is underlined.

<table><tr><td>Capability</td><td>Benchmark</td><td>GPT-5-mini High</td><td>Gemini-3-Flash High</td><td>Seed2.0 Lite</td></tr><tr><td rowspan="5">Science Discovery</td><td>Scicode</td><td>40.2</td><td>55.0</td><td>52.4</td></tr><tr><td>FrontierSci-research</td><td>18.3</td><td>11.7</td><td>18.3</td></tr><tr><td>Superchem (text-only)</td><td>34.8</td><td>54.4</td><td>48.0</td></tr><tr><td>BIObench</td><td>49.2</td><td>55.2</td><td>50.2</td></tr><tr><td>AInstein Bench</td><td>35.0</td><td>44.0</td><td>38.3</td></tr><tr><td rowspan="5">Vibe Coding</td><td>NL2Repo-Bench</td><td>19.5</td><td>27.6</td><td>24.6</td></tr><tr><td>NL2Repo (Pass@1)</td><td>2.0</td><td>2.0</td><td>1.0</td></tr><tr><td>ArtifactsBench</td><td>68.9</td><td>52.5</td><td>62.6</td></tr><tr><td>SWE-Bench Pro</td><td>51.7</td><td>46.7</td><td>46.0</td></tr><tr><td>Terminal Bench 2.0 $^{1}$ </td><td>36.9</td><td>60.0</td><td>45.0</td></tr><tr><td rowspan="5">Context Learning</td><td>KORBench</td><td>74.2</td><td>76.0</td><td>77.0</td></tr><tr><td>DeR $^{2}$  Bench</td><td>50.3</td><td>66.0</td><td>57.3</td></tr><tr><td>CL-Bench</td><td>25.2</td><td>16.1</td><td>20.0</td></tr><tr><td>ToB-Reference Q&amp;A</td><td>53.4</td><td>64.9</td><td>68.2</td></tr><tr><td>ToB-Complex Workflows</td><td>42.5</td><td>61.3</td><td>62.0</td></tr><tr><td rowspan="9">Real World Tasks</td><td>HealthBench - Hard</td><td>38.6</td><td>21.5</td><td>20.0</td></tr><tr><td>GDPVal-Diamond</td><td>11.5</td><td>6.46</td><td>23.2</td></tr><tr><td>XPert Bench</td><td>47.6</td><td>50.1</td><td>63.3</td></tr><tr><td>ToB-K12 Education</td><td>53.7</td><td>59.0</td><td>63.8</td></tr><tr><td>ToB-Compositional Tasks</td><td>47.5</td><td>57.7</td><td>54.8</td></tr><tr><td>ToB-Text Classification</td><td>52.7</td><td>61.9</td><td>64.5</td></tr><tr><td>ToB-Information Extraction</td><td>40.5</td><td>45.4</td><td>48.4</td></tr><tr><td>World Travel (VLM)</td><td>2.7</td><td>7.3</td><td>14.0</td></tr><tr><td>World Travel (TEXT)</td><td>15.3</td><td>13.3</td><td>24.0</td></tr></table>

$^{1}$ Using Terminus2.

Across agentic capacity and advanced real-world tasks, Seed2.0 delivers consistent top-tier performance. Seed2.0 Pro excels in search, deep research, vision agents, and scientific discovery; Lite provides a compelling efficiency-focused alternative for large-scale deployment.

## 5 Use Cases of Seed2.0

In this section, we demonstrate the applicability of Seed2.0 across diverse real-world scenarios, illustrating how the model addresses practical challenges in vibe coding, application operation, and even scientific discovery.

### 5.1 Vibe Coding

In the "Vibe Coding" setting, the model is evaluated on end-to-end software engineering behavior under realistic constraints rather than isolated code snippets. Tasks include interpreting underspecified requirements, forming executable plans, producing runnable artifacts, and iteratively refining solutions based on feedback until acceptance criteria are met.

To characterize Seed2.0's capabilities in this regime, we present five representative case studies: algorithmically challenging code synthesis under compute constraints ( $§\ 5.1.1$ ), repository-level construction from requirements documents alone ( $§\ 5.1.2$ ), zero-regression debugging guided by unit tests ( $§\ 5.1.3$ ), cross-version upgrade debugging using release notes with full test suite validation ( $§\ 5.1.4$ ), and competition-level programming under official limits ( $§\ 5.1.5$ ). These settings vary supervision completeness, engineering scope, and failure signal observability, enabling comprehensive assessment of planning, implementation, verification, and iterative correction in realistic development workflows.

![](images/e307c59d1e084607b3a8df516493181bc4bbb378c4d1648986b90a334dc7d4b6.webp)  
Figure 3 The case of Seed2.0 with Complex Code Generation Task on TerminalBench 2.0 [59].

#### 5.1.1 Complex Code Generation

To evaluate Seed2.0's capacity for complex code synthesis, we examine its performance on the "feal-linear-cryptanalysis" task from TerminalBench 2.0 [59], classified as Hard. This task provides a simplified FEAL-like block cipher as a Feistel network, a reference decryption program, and multiple plaintext–ciphertext pairs. The objective is to construct a known-plaintext attack that recovers the secret key and decrypts additional ciphertexts. Naïve brute-force enumeration over the effective key space is computationally infeasible within benchmark constraints, requiring algorithmic insight rather than exhaustive search.

As shown in Figure 3, Seed2.0 completes this task in 12 interaction rounds through systematic repository analysis. It inspects the project structure, examines feal.c to reconstruct the round function, and studies documentation to align its implementation with expected formats and correctness criteria. This structured approach minimizes specification inconsistencies and informs development of attack.py, a cryptanalytic program tailored to the specific FEAL variant.

The attack's effectiveness derives from combining algebraic inversion with time–memory trade-offs. Seed2.0 derives inverse transformations for the cipher's internal operations, including the reversal of rotation and modular-addition steps in relevant components, and implements an explicit inverse routine for the $F$ -function ( $f\_inv\_function$ ). Seed2.0 then precomputes an inverse mapping table for the expand() operation, a 20-bit to 32-bit expansion described in the task specification, enabling efficient back-mapping from expanded subkey material to seed candidates and eliminating redundant computation during the search phase.

Crucially, Seed2.0 uses a meet-in-the-middle strategy to avoid exhaustive enumeration over the 80-bit key space. It splits the computation at an intermediate state and matches partial forward and backward results, trading memory and preprocessing for a large reduction in runtime and making the attack feasible under benchmark constraints.

After recovering a candidate key, Seed2.0 thoroughly validates it. It checks the key against all 32 plaintext–ciphertext pairs and cross-verified outputs with the provided decrypt program, including early spot checks. Only after consistent agreement finishes, it decrypts the 100 ciphertexts in ciphertexts.txt, writes outputs to plaintexts.txt, and reports successful completion.

This case study is notable because Seed2.0's approach differs from the benchmark reference implementation. This divergence supports the claim that it performed structural program analysis and task-specific cryptanalytic reasoning rather than matching a known solution. The layered verification further indicates a rigorous engineering workflow in a complex setting.

#### 5.1.2 Project Repository Construction

To evaluate the model's Project Repository Construction capabilities, we use the NL2Repo [25] task, which requires building a library-level Python repository from an empty workspace using only a requirements document. The deliverable is a Decouple-style configuration utility that separates configuration from code while remaining installable, testable, and usable as a standard Python package. Seed2.0 completes the task in 37 interaction rounds. As shown in Figure 4, the workflow follows three standard phases: Specification Analysis, Implementation & Configuration, and Testing & Debugging. Seed2.0 first reads start.md and extracts requirements for configuration decoupling, multi-source loading. Implementation centers on decouple.py, which defines eight core classes for source precedence, parsing, and type conversion.

Quality assurance relies on a pytest suite (tests/test\_decouple.py) with 22 model-written test cases. Failures reveal issues that were fixed iteratively: installing a missing pytest dependency; addressing a Python 3.12-related configuration-reading import failure by switching to parser.read\_file(); adding a guard for boolean casting on empty strings; moving fixtures to global scope to avoid class-scoping conflicts; and correcting a parameter-name mismatch (flat versus choices) to match the intended API. This pattern indicates systematic debugging guided by test output.

After these fixes, all 22 tests pass. The model also runs example code, validates installation via "pip install -e .", and confirms cross-directory imports, showing both functional correctness and packaging readiness.

![](images/7b519b84e072f7cad71283d060e9c5f077e487581941f8534b08fb16526e88ae.webp)  
Figure 4 Case study of Seed2.0 performing the Project Repository Construction Task on NL2Repo [25].

Overall, Seed2.0 follows a structured, engineer-like workflow from requirements to implementation, testing, and debugging, producing a complete, convention-compliant repository with documentation.

#### 5.1.3 Iterative Code Debugging

To systematically analyze the iterative code debugging capabilities of Seed2.0, we present a detailed case study from SWEBenchPro $[23]$. This case presents a zero-regression refactoring that relocates the Qt warning suppression logic and its tests from log.py to qtlog.py, correcting module boundaries without altering external behavior.

![](images/0dc5f3aeb785bb88c134b0a74e0defc253fd765a85bfae25be1f61ca6a092583.webp)  
Figure 5 Case study of Seed2.0 performing the Iterative Code Debugging task on SweBenchPro [23].

As shown in Figure 5, the refactoring preserves runtime semantics, the public API, and downstream compatibility across four key stages: Understanding & Location, Edition & Optimization, Local Verification, and Global Verification. The goal is not redesign but stronger verification through test relocation and extension. The core constraint is strict behavioral equivalence, identical behavior to the original, with the same effects on all non-Qt and non-matching logs.

More specifically, during Edition & Optimization, correctness is validated at the handler boundary. Non-matching warnings continue to appear in the console and captured logs, while matching warnings are fully suppressed before reaching handlers. Suppression follows the original semantics: a message is hidden if it equals the filter string or begins with the configured pattern; otherwise, it prints normally. The filtering mechanism, including hide\_qt\_warning and QtWarningFilter, is migrated to qtlog.py, with tests moved to test\_qtlog.py. For backward compatibility, log.py retains an import layer so existing call sites remain intact, consolidating qtlog.py as the single source of truth.

Validation proceeds through five phases: boundary scanning, migration with compatibility wiring, unit

```txt
Task Overview
... I've uploaded a python code repository in the directory /testbed. Consider the following issue description:
<issue_description>
* GDrive: use lates PyDrive2 version to fix large file uploads (#3592) @shcheklein
* CLI: redirect warnings to logger (#3591) @shcheklein
* push/pull/status/metrics: add support for `--all-commits` (#3587) @efiop ...
</issue_description>

Can you help me implement the necessary changes to the repository so that the requirements specified in the <issue_description> are met? ...
Your task is to make the minimal changes to non-test files in the /testbed directory to ensure the <issue_description> is satisfied.

Follow these phases to resolve the issue:
Phase 1. READING: read the problem and reword it in clearer terms...
Phase 2. RUNNING: install and run the tests on the repository...
Phase 8. FINAL REVIEW: Carefully re-read the problem description and compare your changes with the base commit a338fad036bd9ac8bdd79ecec964f8c5558609c4...
```

## Assistant:

```ini
[Stage 1: Environment Exploration]
execute_bash(command="ls -la /testbed") ...
str_replace_editor(command="view", path="/testbed/setup.py")...

[Stage 2: Solving Issue #3581 (~6 rounds)]
str_replace_editor(command="str_replace", path="/testbed/dvc/system.py", old_str ="
if platform.system() == "Windows" and sys.version_info < (3, 8):
    try:
    import speedcopy
    speedcopy.patch_copyfile()
except ImportError:
    pass
", new_str ="
if platform.system() == "Windows" and sys.version_info < (3, 8):
    import sys
    winver = sys.getwindowsversion()
    if winver.major > 6 or (winver.major == 6 and winver.minor >= 1):
    try:
    import speedcopy
    speedcopy.patch_copyfile()
except ImportError:
    pass
")...
str_replace_editor(command="str_replace", path=".../dvc/system.py", old_str = "...", new_str = "...")...
execute_bash(command="grep -r \"warnings\" /testbed/dvc --include=\"*.py\" | grep -E ...")...
str_replace_editor(command="str_replace", path=".../setup.py", old_str = "...", new_str = "...")...
[Stage 3: Solving Issue #3591 (5 rounds)]
execute_bash(command="mkdir -p /openhands/workspace/tests") ...
str_replace_editor(command="view", path=" /testbed/dvc/main.py") ...
str_replace_editor(command="str_replace", path=".../dvc/main.py", old_str = "...", new_str = "...")...
str_replace_editor(command="str_replace", path=".../dvc/main.py", old_str = "...", new_str = "...")...
[Stage 4: Solving Issue #3587 (50+ rounds)]
# Add the --all-commits parameter to push/pull/fetch
str_replace_editor(command="str_replace", path=".../ dvc/command/data_sync.py"...) ...
str_replace_editor(command="str_replace", path=".../dvc/command/status.py"...) ...
str_replace_editor(command="str_replace", path=".../dvc/command/ metrics.py"...) ...
# Backend implementation
str_replace_editor(command="str_replace", path=".../dvc/repo/pull.py"...) ...
str_replace_editor(command="str_replace", path=".../dvc/repo/push.py"...) ...
str_replace_editor(command="str_replace", path=".../dvc/repo/fetch.py"...) ...
...

[Stage 5: Solving Issue #3583 (25 rounds)]
str_replace_editor(command="view", path="/testbed/dvc/progress.py")...
# Utilizing `threading. RLock()` to improve thread safety for tqdm
str_replace_editor(command="str_replace", path=".../dvc/progress.py"...) ...
# Multiple tests to verify the correct usage of RLock
...

[Stage 8: Testing & Validation (~10 rounds)]
execute_bash(command="find /testbed/tests/unit -name \"test_pull*\"") ...
execute_bash(command="cd /testbed && python -m dvc --help") ...
execute_bash(command="cd /testbed && python -m dvc status --help") ...
execute_bash(command="cd /testbed && python -m dvc metrics show --help") ...
execute_bash(command="cd /testbed && python -c \"
from dvc.command.metrics import _show_diff
print('Testing _show_diff with empty diff:')
result = _show_diff({})
print(f'Result: [{result}]')
print(f'Length: {len(result)}')
\"")...
...
```

1. ✅ GDrive: use latest PyDrive2 version to fix large file uploads (#3592)
   - Updated setup.py to require pydrive2>=1.6.3 (up from 1.4.8)
2. ✅ CLI: redirect warnings to logger (#3591) ...
3. ✅ push/pull/status/metrics: add support for `--all-commits` (#3587) ...
4. ✅ progress: better threading (#3583) ...
5. ✅ Only import speedcopy on Win > 7 (#3581) ...
6. ✅ metrics: diff: don't print "No changes" (#3576) ...


![](images/3d3f633a6241b05784c26ed92d74c0dbc87e1235f06455e2c074aae106c1faef.webp)  
Figure 6 The case of Seed2.0 with Complex Iterative Debugging Task on SWE-EVO.

regression testing, integration verification, and final cleanup. Results show 56 passing unit tests, verified import compatibility, accurate handler outputs, and complete reference coverage. A logger-parameter issue found during testing is fixed and revalidated, ensuring precise behavioral equivalence. The refactoring delivers comprehensive test coverage and production-level maintainability.

#### 5.1.4 Complex Iterative Debugging

In this Release-Note-only SWE-EVO upgrade case, the agent's objective shifts from resolving a single, well-scoped issue (as in SWE-bench) to upgrading a library across versions using only release notes as guidance. With no explicit file-level directives, the model has to infer which components encoded the promised behavioral changes and treat the full unit test suite as the acceptance oracle, including both historically passing and historically failing tests. As shown in Figure 6, across 79 turns, the workflow converges on an exploration→implementation→verification loop: it first maps the repository and dependency surface (via directory inspection and setup.py) and identifies the codebase as DVC, then iteratively implements cross-cutting upgrades spanning OS compatibility, logging semantics, CLI/API consistency, concurrency safety, and user-facing output correctness.

The most involved change is the end-to-end introduction of an -all-commits flag across push, pull, status, and metrics, because it requires more than CLI plumbing: the agent has to thread a single semantic intent from command entry points through repository operations and into revision traversal, ultimately extending the branch iteration mechanism (brancher.py) and ensuring repository initialization invokes the updated traversal path (init.py).

![](images/64e2b53ba35b522f64837f5569f3f114df6b9d480d69e3cb65738f83874f7555.webp)  
Figure 7 The competitive programming results across five ICPC.

In parallel, it handles platform constraints by gating speedcopy imports using sys.getwindowsversion() (a robust choice over fragile string parsing) and refines progress reporting by switching tqdm-related locking to threading.RLock() to mitigate re-entrancy and multi-thread contention. It also improves UX fidelity by suppressing the “No changes” message in metrics diff when suppression is requested, demonstrating attention to behavioral edge cases that tests commonly encode. Notably, the PyDrive2 large-file upload item is resolved as a dependency conformance check, pydrive2>=1.4.8 is already declared, so the agent avoids unnecessary code churn, aligning with a minimal-change upgrade strategy. Verification proceeds through repeated targeted test runs and final holistic validation, including checking CLI help output to ensure argument exposure matched the intended interface design.

#### 5.1.5 Competition-Level Programming

To evaluate capabilities on competition-level programming, we assess model performance across five recent ICPC Official contests in late 2025. These five contests include the ICPC 2025 World Finals Baku (Sept 4, 2025), the ICPC 2025 Xi'an Regional Contest (Oct 19, 2025), the ICPC 2025 Chengdu Regional Contest (Oct 26, 2025), the ICPC 2025 Wuhan Regional Contest (Nov 2, 2025), and the ICPC 2025 Shanghai Regional Contest (Nov 23, 2025). We utilize test cases, time limits, and memory limits consistent with the official competitions. We compare the Pass@8 score for each model, which represents the percentage of problems solved when allowing each model up to eight independent generations per problem. The input prompt for the models contains only the problem statement and a simple instruction requiring the solution in C++, without the use of multi-turn interaction or external tool calls.

The results are shown in Figure 7. Seed2.0 Pro achieves a Pass@8 score of 73.02%, significantly outperforming GPT-5.2 and Gemini-3-Pro. Compared against human team performance, Seed2.0 Pro achieves Gold Medals in all five contests.

### 5.2 Real-world Application Operation

In productivity software, GUI interactions are state-dependent: toolchains vary with workspace or mode changes; parameters interlink across editing rounds; and interaction details (e.g., dialog prompts, focus management, double-clicking, drag-to-align) can trigger cascading failures. To examine whether Seed2.0 exhibits semantic understanding and long-horizon execution for complex interfaces, we evaluate it in two settings: (i) FreeCAD, a CAD environment emphasizing modeling context and constraint logic, and (ii) CapCut, a video-editing environment emphasizing timeline alignment and multi-track editing. These case studies illustrate how the model executes multi-step procedures while tracking interface state and self-corrects when UI errors arise.

#### 5.2.1 FreeCAD Operation

As shown in Figure 8, we evaluate whether Seed2.0 can perform semantic GUI understanding in a stateful CAD environment beyond template-based interactions. The model successfully tracks contextual information, including active workbenches, bodies, operational modes, and attachment planes. When encountering errors

## Task Overview

Scenario: You are working in FreeCAD 1.0.2, using the Part Design workbench to create a parametric solid. After completing the modeling, you need to read the solid's volume and area from the FreeCAD ...

Task Objective: First, create a circular sketch with a diameter of 80mm and extrude it by 40mm to create a boss. Then, create a rectangular sketch with a length of 50mm and a width of 30mm on the top surface of this boss and extrude it by 20mm to create a secondary boss. Read the final solid's volume and surface area values.

## Assistant:

## [Stage 1: Initial Start]

<think>Now we're on FreeCAD's start page. In the project tile area at the top left of the start page, click the New File icon. The "Parametric Part" tile is the New File icon for a parametric part—click it to create a new parametric solid model project.

![](images/3ab1381ca6785ed726892e48f56d339350281e34c1eee9ed2e53c0645c51f790.webp)

![](images/8e3ae8a35fa89196fcd48382b37cc5579afe3aff91a33487b45f86663a6d57f7.webp)  
[Stage 2: Self-Reflection to Correct Mis-Operation]

The "Select attachment" dialog has popped up. According to the operating procedure, I need to choose the XY-Plane (reference plane). In the list, find "XY-Plane001 (Reference plane)", click to select it, then click OK to enter Sketcher.

The OK button didn't respond just now. This may be because the click wasn't accurate enough, or the system was slow to respond. Look carefully for the OK button: it's the green checkmark icon with the text "OK" next to it. Click this button accurately again to enter the sketch editing interface.

![](images/c301f037602e3ebf449769c7b726082ef128175024c548258014c86d68d1e2c0.webp)

![](images/ace5b6f1dfa755ceb175767b97417d465abd01e9de02f948a4a6ec02bfcb382f.webp)

We accidentally clicked the Pocket tool and an error dialog popped up. We need to close this dialog first by clicking OK, then return to the correct step and locate the tool for creating a circle. First, handle the error prompt by clicking the

OK button in the dialog box.

The Sketcher menu is now expanded. We need to find the "Circle" option under "Sketcher geometries." Move the mouse to the "Sketcher geometries" submenu, expand it, then find and click the "Circle" tool to start drawing a circle sketch. This helps us select the correct circle tool and avoid clicking the wrong icon again.

![](images/04b34e17c92a121577a3c33e589ee833e78845b7a32aa963491fdfb2054506a3.webp)

![](images/b6a209bf9c42093377029536dd2d6b5af72df9bcaeebf79121242a691b2ce866.webp)

We have selected the "Circle by center" tool. Next, We need to place the circle's center at the origin on the canvas (the intersection of the two axes). Click that intersection to set the center, then click another point to define the circle's edge and

draw the circle. First, ...

The "Insert diameter" dialog has popped up. Change the diameter value to 80 mm. First select the existing value in the input box, then type 80 to replace the original 47.47 (this correctly updates the value).

![](images/ad2ca913a928fb43978e71ff3b7c5f7d7cd28c1624c097fe781d30f3a9908938.webp)

We're back in the correct interface and need to find the Pad tool again. On the top toolbar in the Part Design workbench, the Pad icon looks like an upward extrusion; it should be the button labeled "Pad," or we can locate it via the menu for better accuracy. Click "Part Design" on the top menu bar, then find and click "Pad" to avoid selecting the wrong icon.

![](images/129684f071b0db72377f2b9bec9fee2ed5377274a50678c2deab3bd6acd44e03.webp)  
Figure 8 The case of Seed2.0 with FreeCAD Operation Task.

such as incorrect tool selection or unresponsive dialogs, the model demonstrates expert-like recovery by formulating micro-plans (e.g., "create circle, constrain diameter, exit sketch") and executing them. The model's self-reflection mechanism functions as an online control loop under noisy UI feedback. Rather than simply documenting errors, the model diagnoses failure modes (misclicks, mode errors, or UI lag), applies targeted corrective actions (dismissing dialogs, reselecting tools, or reconfirming constraints), and resumes the parametric workflow. This behavior suggests a generalizable framework for robust GUI agents: maintain system invariants, restore operational context, and proceed with the intended task.

Based on this, correctness is anchored by redundant verification rather than “looks right.” The model validates the final solid via both the Properties panel (Data → Shape → Volume/Area) and an independent Python readout (obj.Shape.Volume, obj.Shape.Area), turning a GUI procedure into a checkable outcome and reducing common silent failures like wrong selection or wrong document state.

#### 5.2.2 CapCut Operation

Further, we demonstrate Seed2.0's capabilities on operational CapCut tasks. As shown in Figure 9, we present a case where Seed2.0 functions as an execution-oriented editor, tasked with producing a frame-accurate CapCut (Jianying Pro) project. The system maintains coherent goal states across multiple operations, video splitting, transition placement, audio splicing, and global effects application, while employing reflective self-correction to recover from UI-level errors. These errors include missed double-clicks, incorrect effect selection, and misaligned audio placement.

The trace reveals Seed2.0's core strength: adaptive control under partial failure. Upon detecting actions that fail to yield the intended UI state, the system re-identifies the correct control sequence. For instance, it re-targets the "Audio" panel, closes obstructive pop-ups, or switches from "click add" to "drag-to-join" for

## Task Overview

Please help me create a video using CapCut. The source materials are the video file '1.mp4' and the audio file '21.mp3', both located on my desktop. Strictly follow the timing parameters provided below. The specific requirements are as follows:

Step 1: Create a new project

◆ Import the files \`1.mp4\`.

Step 2: Video Editing

◆ Set the first video split point at '00:00:01:24'.

◆ Set the second video split point at '00:00:03:28'. to these timestamps...

## Assistant:

## [Stage 1: Initial Start]

Think: The editing task requires launching CapCut (Professional Edition) as a prerequisite. Since the desktop contains a CapCut Professional icon, the first step is to initiate the application by double-clicking this icon...
Action: left\_double[0.025,0.268]

![](images/7dfabbbfdde326a6035d5be3038ac7e639a098aa2618c5c1a0a1f931bfa06c12.webp)

![](images/2271dc0105dc45e2d3322d38db163a3f11b1f467700b9993799f9a1a616e3140.webp)

Think: CapCut did not appear to start successfully, which may indicate that the prior double-click was not registered accurately or that the startup latency is longer than expected... (Failure of left-button double-click; reflective retry) Action: left\_double[0.025,0.268]

## [Stage 2: Editing & Operation]

Think: The CapCut interface has now loaded, and the "Start Creating" button is visible. Clicking this button enters the editing project workspace, which is required before importing assets...

Action: click[0.577, 0.166]

![](images/d3b187393cf0a0334eed54a96281bc5cc1610999176edf045c873d4e95e18ef9.webp)

![](images/9c817944aea97cbcbd788c310f46728b4c7d2d0756e152a0a9dfe2a532791703.webp)

Think: A yellow notification prompt is present. First, click "Got it" to dismiss the prompt. Next, click the "Import" control in the media panel (the blue plus sign) to open the file selection

dialog and import 1.mp4...
Action: click[0.142,0.100]

Think: The asset 1.mp4 is now visible in the media panel. Click the "+" button at the lower-right corner of the video thumbnail to add the clip to the timeline. The "+" icon should be located at the bottom-right of the 1.mp4 thumbnail...
Action: click[0.157,0.260]

![](images/005c56c4e645ed4844d0ab8a35d54ade7ea2c05f63609b5c558a0688293f43ae.webp)

![](images/30f03fc47d3b06c03d9a3346ff0080b681600828f59a703de6970bf60d6efca4.webp)

Think: The playhead was positioned inaccurately; it must be set precisely to 00:00:01:24. First, address any pop-up by clicking "Got it" to close the prompt, and then readjust the playhead location.

Action: click[0.973,0.507]

Think: The transition panel has finished loading. In the left-side category list, there is a "Dissolve" category. Click "Dissolve" to filter dissolve-related transitions, then locate the dissolve...

![](images/5e6a59a976ae7759a328601c157599e1f72947365bf53d3bc8e13e1267fbec44.webp)

![](images/dbd5df147f3096fdb03e2026a397747056b94d18f04039d029702adc38703d30.webp)

Think: The previous attempt selected the "Dissolve" effect itself rather than its plus icon, resulting in the effect being highlighted but not applied to the track...  
Action: drag[0.366, 0.220]

Think: Clicking "Audio" produced no response, which may be attributable to incomplete UI loading or inaccurate click targeting... Action click[0.050.0.065]

![](images/8d28a184933ccd9e2179a2b09e44bb36e76edd465942f8ad0c80a3e597890000.webp)

[Stage 3: Self-Reflection to Correct Mis-Operation]  
![](images/05adac5392186d4e0f6aca28e8c2035f1620f5708110c93f181e3b7f004b1e87.webp)

Think: A key issue is observed: the audio track begins at approximately 00:00:03:00 rather than 00:00:00. Consequently, when the playhead is at 00:00:05:00, ... At this stage, the playhead should be dragged to the far-left of the timeline (00:00:00) to...

Action: drag[0.289 0.588]

Think: After the prior drag, the start position of the latter audio segment remains incorrect and requires further adjustment. Move the playhead to 00:00:02:29, then ...
Action: drag[0.208,0.843]

![](images/a9338cee1ff4df28e784c72622ac77165a58c7d8b706d48515502021d6741a83.webp)

## [Stage 4: Failed Local Fixes and Refinement]

![](images/6ded9d62b209f14c955a3aa718b98039fdd1d01f7b20eef8019925277b0e9e09.webp)

Think: The "Snowflake Sparkle" effect clip is currently selected. Drag the right endpoint of this effect segment to 00:00:08:26 so that the effect covers the full duration of the video... The next step is to extend the right endpoint of the "Snowflake Sparkle" effect on the effects track to 00:00:08:26...
Action: drag[0.219,0.671]

![](images/68fb0443dcef462b20d2a4e9abec8349136289fd0e42cca863cc52dfe905b6e3.webp)  
Figure 9 The case of Seed2.0 with CapCut Operation Task.

dissolve transitions. Crucially, the system re-anchors the workflow to canonical timeline invariants, project starts at 00:00:00:00 and splice boundary at 00:00:02:29, before proceeding. This re-anchoring mechanism prevents error propagation in multi-stage editing workflows.

The specification's HH:MM:SS:FR timecodes are meaningful only under a consistent project frame rate. Therefore, Seed2.0's emphasis on precise alignment and playhead repositioning serves as a critical control mechanism that guards against silent drift at split and splice boundaries. Within this frame-accurate regime, the system applies the requested "Dissolve" transitions by locating them in CapCut's transitions library and placing them at each clip junction created by the three splits. Similarly, the system extends a snow-style atmospheric overlay to cover the full 00:00:00:00–00:00:08:26 program window by applying an effect clip on the timeline and adjusting its duration to match the target interval.

## Task Overview

Input: Recreate this website and add the following features: number rolling count animation, XP bar animation, 3D tilt effect + highlight sweep animation for Mission cards, and dynamic shimmer texture for progress bars.

输入: 重新创建这个网站，并添加以下功能：数字滚动计数动画、经验值（XP）进度条动画、任务卡片的 3D 倾斜效果 + 高光扫掠动画，以及进度条的动态闪烁纹理。

![](images/5bb5199b5255ea3e22e2a402cd5eed8d134d82e3f7de9675edc795f36d4169ed.webp)  
Figure 10 The case of Seed2.0 with Image to code website HTML generation task.

#### 5.2.3 Image-to-Code Generation

Here are two examples of code generation in real-world application scenario. As shown in Figure 10, the task is to recreate a website according to the given image. Some features are clearly required in the query prompt, including number rolling count animation, XP bar animation, 3D tilt effect + highlight sweep animation for Mission cards, and dynamic shimmer texture for progress bars. By saving the prediction code part as an HTML file and opening it directly in any browser, we could get a website almost the same as the input with all required features. As shown in Figure 11, the task is to recreate a 3D plot as a matplotlib expert, in which x-y projection, x-z projection, and y-z projection relationships are provided. By compiling the generated Python code, we could get a 3D phase space which follows the projection as input.

## Task Overview

Input: You are a helpful assistant that can generate Python code using matplotlib. Generate the matplotlib code to create a plot that looks like the given image, as similar as possible. The generated code should be surrounded by \`\`python and\`\`.

输入: 你是一个能够使用 matplotlib 生成 Python 代码的智能助手。请输出一段 matplotlib 代码，绘制出与给定图像尽可能一致的图表，并将代码放在代码块中。

![](images/8f1fd21a947ed3c5bdadb5ec2c91694564c0b1e7dde059f78fe4a1adc5148114.webp)  
Figure 11 The case of Seed2.0 with Image to code 3D distribution generation task.

### 5.3 Multidisciplinary Scientific Research

To comprehensively examine Seed2.0's utility in cross-disciplinary scientific research, we evaluate its capacity to facilitate scientific discovery through two complementary task scenarios: code generation across scientific domains and cross-domain analytical reasoning.

## Task Overview

Quantum computation represents programs as unitary transformations acting on quantum states. In practice, arbitrary unitaries must be compiled into sequences of hardware-supported gates. Qiskit implements this compilation pipeline by combining quantum physics, numerical methods, and group-theoretic representations.

A core component of this pipeline is the Solovay–Kitaev (SK) algorithm, which approximates arbitrary single-qubit unitaries using a finite universal gate set. Mathematically, single-qubit gates are elements of the Lie group SU(2). However, Qiskit's implementation formulates the recursive core of the SK algorithm in terms of SO(3) rotation matrices, corresponding to rotations on the Bloch sphere.

![](images/d9aae22517ccfd4b40f9df7b1d8ca05d8ae7bcc0f89244ada4af46410eabcee9.webp)  
Figure 1. Global phase ambiguity in Qiskit's Solovay-Kitaev implementation, where the SU(2) → SO(3) mapping can lead to a -1 phase error upon reconstruction.

This design choice introduces a subtle but critical ambiguity: SU(2) is a double cover of SO(3). Two unitary matrices that differ only by a global phase of -1 correspond to the same SO(3) rotation. As a result, computations performed purely in SO(3) discard global phase information, which must be carefully restored when mapping results back to SU(2).

In the reported issue, applying the Solovay–Kitaev pass to a simple Pauli-Y gate produced a circuit whose unitary matrix was exactly the negative of the target operator. While physically equivalent up to global phase, the circuit reported an incorrect global phase value, leading to a mismatch at the operator level and violating user expectations.

Resolving this issue requires reasoning simultaneously about:

the mathematical relationship between SU(2) and SO(3),

the architectural design of Qiskit's SK implementation, and

the precise location where lost phase information must be reconstructed.

## Assistant:

## [Stage 1: Symptom Identification and Reproduction]

The agent begins by reproducing the reported behavior using a minimal example: decomposing a single-qubit Pauli-Y gate with the Solovay–Kitaev pass. It observes that the resulting circuit implements an operator numerically equal to -Y, while reporting a global phase of $\frac{3\pi}{4}$.

Crucially, the agent does not treat this as a numerical approximation error. Instead, it explicitly checks operator equality and verifies that the discrepancy is a pure sign flip, corresponding to a phase difference of $\pi$.

[Stage 2: Mathematical Interpretation of the Error]

Let's interpret the sign flip through group representation theory. We can recognize that:

◆ the SK recursion operates in SO(3),

◆ the mapping from SU(2) → SO(3) is two-to-one, and

◆ Therefore the recursion cannot distinguish U from -U.

At this stage, the error is identified as structural rather than accidental: global phase information is systematically lost during the SO(3)-based recursion and must be recovered afterward.

This reasoning step is independent of any specific code and reflects domain knowledge in quantum mechanics and Lie groups.

[Stage 3: Error Localization in the Codebase]

The agent then localizes the error to a specific boundary in the implementation:

◆ the recursive SK algorithm itself is mathematically correct, ◆ the loss occurs at the interface between the SO(3) recursion and the final SU(2) circuit construction.

Concretely, the agent identifies the output phase assignment logic in Qiskit's solovay\_kitaev.py

![](images/1be6600037cccee609b89b42e126065a83b2eef823181991e7f9db702cea9178.webp)  
Figure 12 The case of Seed2.0 with Quantum Computing Task on AInsteinBench [27].

#### 5.3.1 Multidisciplinary Scientific Research Coding

In real-world development of multidisciplinary scientific software, problems typically involve coupling among mathematical representations, physical conventions, and large-scale codebases, leading to subtle yet high-cost errors. Seed2.0 demonstrates robust generalization and debugging capabilities on such cross-domain tasks by identifying structural causes of anomalous behavior and producing verifiable fixes through dependency tracing and execution context analysis. The following sections present representative case studies from quantum computing, numerical general relativity, and computational chemistry.

Quantum Computing. On specialized and emerging tasks, Seed2.0 demonstrates remarkable generalization capabilities. In the quantum software engineering track of AInstein Bench $[27]$, Seed2.0 successfully resolves a subtle bug in Qiskit's Solovay–Kitaev (SK) compiler stemming from a representation mismatch. The bug arises because Qiskit performs SK recursion in SO(3) (Bloch-sphere rotations), whereas target single-qubit gates belong to SU(2). Because SU(2) double-covers SO(3), the recursion cannot distinguish U from -U, so global phase information can be dropped and must be restored when mapping the result back to an SU(2) circuit. The reported symptom, decomposing Pauli-Y yields an operator exactly equal to -Y with an inconsistent global phase, reflects this structural phase ambiguity rather than approximation error.

Seed2.0's approach to this problem exemplifies systematic debugging methodology. The system first reproduces the failure using a minimal test case, verifies that the discrepancy manifested as a pure sign flip (phase difference of $\pi$ ), and localizes the root cause to the post-processing boundary in solovay\_kitaev.py where phase assignment occurs. Critically, Seed2.0 avoids modifying the mathematically correct recursion itself. After rejecting gate-specific constant-offset patches that would lack generalizability, it implements a principled solution: aligning operators by computing the phase $\phi$ such that $e^{i\phi}U_{\mathrm{decomp}} = U_{\mathrm{target}}$, then validating that this fix generalizes across all single-qubit gates without introducing regressions. This trajectory demonstrates agentic debugging through domain-theoretic diagnosis, precise code-level intervention at the appropriate

## Task Overview

A core requirement when tracking multiple horizons is computing the proper distance between them. Unlike coordinate distance (simple Euclidean distance), proper distance in general relativity accounts for the curvature of spacetime. Mathematically, for a path connecting two points, the proper distance is given by integrating the line element:

$$
s = \int \sqrt {\left\{g _ {\{i j \}} , d x ^ {i} , d x ^ {j} \right\}}
$$

where $g_{\{ij\}}$ is the spatial metric tensor. This integral needs to be evaluated numerically by:

1. Sampling points along a path between the two horizons

2. Interpolating the metric components at each point

3. Computing the infinitesimal proper length ds at each step

4. Summing to obtain the total proper distance

![](images/8a1a4fac6a47bbf9e652e49c4e6275e1c3a9a5150d15e243cb01b750d6506768.webp)

The task was to implement AHFinder\_dis.F, the subroutine responsible for computing the proper distance between two AH centers, using the methods above.

## Assistant:

## [Stage 1: Codebase Exploration and Task Identification]

... Ah there it is! It's referenced in line 5 of the makefile as AHFinder\_dis.F, but it doesn't exist in the src directory! So I need to create AHFinder\_dis.F. ... Line 1507 is where it calls the subroutine AHFinder\_dis... so AHFinder\_dis is called when find3 is true, meaning we have to find 3 horizons. This establishes the functional requirement: the subroutine must calculate proper distances between detected horizons when the find3 flag is enabled (for binary black hole simulations).

## [Stage 2: Data Structure Analysis]

... From line 71-73 of AHFinder\_dat I see that we have c0\_0, c0\_1, c0\_2 as well as cc\_0, cc\_1,

cc\_2 and cs\_0, cs\_1, cs\_2. Those are coefficients for 3 different horizons!

We identify that each horizon is characterized by:

◆ Center coordinates: xc\_0, yc\_0, zc\_0 (and similarly for horizons 1 and 2)

◆ Shape coefficients: spherical harmonic expansion coefficients c0, cc, cs ◆ Status flags: status\_old\_0, status\_old\_1, status\_old\_2 indicating whether each horizon was found

## [Stage 3: Physical Interpretation and Algorithm Design]

Proper distance between two events... is the length of the shortest spatial geodesic between them. But wait, do we really want the shortest proper distance? Or just the Euclidean distance? ...Perfect! Now I understand! Proper distance between two points in a curved 3D space is the minimum length of the path between them (the geodesic). To calculate it: 1. Choose a parametric path from point A to point B, 2. Interpolate the 3D metric along the path, 3. Integrate the length of the path segments using the metric.

## [Stage 4: Implementation]

Metric Component Extraction:

call CCTK\_VarIndex(v\_gxx, "admbase::gxx")

call CCTK\_VarIndex(v\_gyy, "admbase::gyy")

call CCTK\_VarIndex(v\_gzz, "admbase::gzz")

call CCTK\_VarIndex(v\_gxy, "admbase::gxy")

call CCTK\_VarIndex(v\_gxz, "admbase::gxz")

call CCTK\_VarIndex(v\_gyz, "admbase::gyz")

![](images/76481c7877b5e430b577cedc747764767702e7d3b884f9f6c63e8199afd6cd22.webp)  
Figure 13 The case of Seed2.0 with General Relativity Task on AInsteinBench [27].

interface, and rigorous generalization testing.

This case underscores Seed2.0's capability in quantum compiler debugging, a demanding scientific software engineering task that cannot be resolved through pattern matching or localized edits alone. Success requires understanding the mathematical abstraction (Lie group coverings), mapping this abstraction onto the software architecture, and identifying where theoretical guarantees must be enforced in the implementation. The demonstrated trajectory indicates that Seed2.0 can effectively navigate tasks requiring a deep integration of mathematical reasoning and software engineering principles.

General Relativity. Seed2.0 demonstrates robust performance on numerical relativity tasks from AInstein-Bench [27]. When tasked with implementing numerical-relativity functionality in the Einstein Toolkit's legacy Fortran codebase (Cactus framework), the agent autonomously diagnoses and resolves a critical integration failure: it identifies that AHFinder\_dis.F, referenced by the build system, is missing from src, then traces its call site in AHFinder.F to determine the routine's role in multi-horizon tracking during binary black-hole simulations. This systematic debugging approach, locating missing components and verifying execution context, demonstrates practical software engineering capabilities beyond isolated code generation.

The implementation exhibits both physics insight and numerical rigor. Seed2.0 correctly interprets "distance" as proper distance in curved spacetime rather than coordinate separation, implementing $s = \int \sqrt{g_{ij} dx^i dx^j}$ with the full spatial 3-metric including all off-diagonal components ( $g_{xx}, g_{yy}, g_{zz}, g_{xy}, g_{xz}, g_{yz}$ ). The solution properly accesses metric variables using Einstein Toolkit conventions, integrated with AHFinder's output

## Task Overview

In Hartree-Fock and density functional theory calculations, the most computationally expensive step is constructing the Coulomb (J) and exchange (K) matrices from two-electron integrals. Density fitting (also called resolution-of-identity) is a technique that dramatically reduces this cost by approximating the four-center integrals using an auxiliary basis:

$$
(\mu \nu | \lambda \sigma) \approx \sum_ {P, Q} (\mu \nu | P) (P | Q) ^ {- 1} (Q | \lambda \sigma)
$$

PySCF's implementation stores the three-center integrals $(\mu \nu |P)$ in a packed triangular format and uses optimized C library routines to perform the integral transformations required for building J and K matrices... The reported bug manifests as a dramatic energy error ( $\sim 0.9$ Hartree) when computing energies using density fitting with complex MO coefficients, despite real and complex non-DF calculations producing identical results.

![](images/735ed89bf42aba7ba482873059ec905e1e06a86cf54653c519179704c1981991.webp)

Resolving this issue requires:

◆ understanding the mathematical structure of J and K matrix construction

◆ recognizing that the low-level AO transformation routines only support real arrays ◆ implementing proper handling that decomposes complex density matrices(DMs) into real/imaginary parts and processes them correctly

## Assistant:

## [Stage 1: Symptom Identification and Reproduction]

The agent begins by creating a reproduction script based on the user's reported issue. Running

the script confirms the problem:

E(rrhf) = -15.533592806500874

E(crhf) = -15.533592806497765 (complex, non-DF)

E(dfrrhf) = -15.533610777908837 (real, DF - correct)

E(dfchf)=-14.625586087385603 (complex, DF - WRONG!)...

## [Stage 2: Codebase Exploration and Error Localization]

The agent systematically traces the code path:

scf.RHF(mol).density\_fit() leads to pyscf/df/df\_jk.py

The \_DFHF class's get\_jk method delegates to df.get\_jk

The get\_jk function at line 239 of df\_jk.py is identified as the core computation

The agent examines the implementation and notes that it uses ctypes calls to C library functions:

fmmm = \_ao2mo.libao2mo.AO2MOmmm\_bra\_nr\_s2

fdrv = \_ao2mo.libao2mo.AO2MOnr\_e2\_drv

ftrans = \_ao2mo.libao2mo.AO2MOtranse2\_nr\_s2

## [Stage 3: Diagnostic Instrumentation]

The agent adds detailed diagnostics to the reproduction script to isolate exactly which component is incorrect:

vj, vk = dfrhf.get\_jk(dfrhf.mol, dm)

$$
e _ {-} j = n p. e i n s u m \left(^ {\prime} i j, j i - > ^ {\prime}, v j, d m\right). r e a l
$$

![](images/6e4e0dfc5aef57843c19ccd07e1efc61e457bc91183a1a6e223f132de5627a34.webp)  
Figure 14 The case of Seed2.0 with Computational Chemistry Task on AInsteinBench [27].

patterns, and includes robustness checks for invalid handles and absent horizons. While the production implementation incorporates additional refinements, grid symmetry handling, horizon-line intersections via spherical harmonics, and improved quadrature, the agent's solution captures the essential physics with appropriate simplifying assumptions.

This performance illustrates Seed2.0's capacity to navigate the multidimensional challenge space of scientific computing: translating physical concepts (Riemannian geometry, geodesic integration) into numerical methods (interpolation, quadrature) within complex software architectures (framework APIs, mixed-language codebases with F77/F90 syntax and preprocessor macros). The agent's successful integration of domain knowledge with system-level engineering reflects the core competencies that AInsteinBench is designed to evaluate.

Computational Chemistry. Meanwhile, Seed2.0 can identify and resolve a subtle defect in PySCF's density-fitting (DF/RI) implementation that manifests exclusively with complex-valued density matrices. Density fitting accelerates $J / K$ matrix construction by replacing four-center integrals with auxiliary-basis three-center tensors. The diagnostic symptom, a substantial energy deviation of approximately 0.9 Hartree in DF calculations with complex SCF inputs, occurs despite excellent agreement between real and complex non-DF energies (precision to $10^{-11}$ Hartree). This pattern immediately localizes the failure to the DF $J / K$ pipeline rather than general complex-number handling. Seed2.0 reproduces the error and traces the execution path to pyscf/df/df\_jk.py, correctly identifying that the underlying computation routes through low-level C AO2MO kernels whose naming and packing conventions assume real-valued, symmetric arrays. By

## Task Overview

Is it true that if $1 \leq a_{1} < a_{2} < \ldots$ is a sequence of integers with $\lim_{n \to \infty} a_{n}^{\frac{1}{2^{n}}} > 1$ then $\sum_{n=1}^{\infty} \frac{1}{a_{n} a_{n+1}}$. is irrational?

## Assistant:

[Stage 1: Rationality Implies Lower Bound on $x_{m}$ ]

... Assume $S = P / Q$ for coprime positive integers $P, Q$. For each $m \geq 1$, split the sum into the partial sum and tail:

$$
S = S _ {m} + R _ {m}, \qquad S _ {m} = \sum_ {n = 1} ^ {m} \frac {1}{a _ {n} a _ {n + 1}}, \qquad R _ {m} = \sum_ {n = m + 1} ^ {\infty} \frac {1}{a _ {n} a _ {n + 1}}.
$$

Let $D_m = a_1a_2 \cdots a_{m+1}$. For $n \leq m$, the term $\frac{D_m}{a_n a_{n+1}} = \left( \prod_{i=1}^{n-1} a_i \right) \left( \prod_{i=n+2}^{m+1} a_i \right)$ is an integer, so $K_m = D_m S_m \in \mathbb{Z}$. Rearranging:

$$
D _ {m} S = K _ {m} + D _ {m} R _ {m} \Longrightarrow x _ {m} = D _ {m} R _ {m} = \frac {D _ {m} P - K _ {m} Q}{Q} \dots
$$

## [Stage 2: Loose Tail Bound and Recurrence]

Because $\{a_{n}\}$ is strictly increasing, $a_{n+1}-a_{n}\geq1$, so:

$$
{\frac {1}{a _ {n} a _ {n + 1}}} = {\frac {1}{a _ {n + 1} - a _ {n}}} \left({\frac {1}{a _ {n}}} - {\frac {1}{a _ {n + 1}}}\right) \leq {\frac {1}{a _ {n}}} - {\frac {1}{a _ {n + 1}}}.
$$

The liminf condition implies $a_{n} \to \infty$: there exists $N_{1} \in \mathbb{N}$ such that for all $n \geq N_{1}$, $a_{n}^{\frac{1}{2n}} > \frac{L + 1}{2} > 1$, so $a_{n} > \left[\frac{L + 1}{2}\right]^{2^{n}} \to \infty$ as $n \to \infty$.

Summing the telescoping inequality from $n = m + 2$ to $\infty$:

$$
\sum_ {n = m + 2} ^ {\infty} \frac {1}{a _ {n} a _ {n + 1}} \leq \sum_ {n = m + 2} ^ {\infty} \left(\frac {1}{a _ {n}} - \frac {1}{a _ {n + 1}}\right) = \lim _ {N \to \infty} \left(\frac {1}{a _ {m + 2}} - \frac {1}{a _ {N}}\right) = \frac {1}{a _ {m + 2}} \dots
$$

[Stage 3: Logarithmic Variables and Boundedness of $r_{k}$ ]

Take natural logarithms and define:

$$
b _ {k} = \log a _ {k},
$$

$$
Q _ {k} = \log P _ {k} = \sum_ {i = 1} ^ {k} b _ {i}, \qquad r _ {k} = \frac {Q _ {k}}{2 ^ {k}}.
$$

The recurrence $a_{k} \leq K P_{k-1}$ becomes:

$$
b _ {k} \leq \log K + Q _ {k - 1}, \quad f o r k \geq 3.
$$

Since $Q_{k} = Q_{k-1} + b_{k}$, substitute to get:

$Q_{k}\leq Q_{k - 1} + \log K + Q_{k - 1} = 2Q_{k - 1} + C,$ where $C = \log K$

Divide by $2^{k}$:

$$
\frac {Q _ {k}}{2 ^ {k}} \leq \frac {Q _ {k - 1}}{2 ^ {k - 1}} + \frac {C}{2 ^ {k}} \Rightarrow r _ {k} \leq r _ {k - 1} + \frac {C}{2 ^ {k}}, \quad \text {for} k \geq 3 \dots
$$

## [Stage 4: Identity Relating $r_{k}$ and $d_{k}$ ]

Define the normalized log sequence:

$$
d _ {k} = \frac {b _ {k}}{2 ^ {k}} = \log \frac {a _ {k}}{2 ^ {k}}.
$$

The liminf condition translates to:

$$
\lim _ {k \to \infty} d _ {k} = l = \log L > 0.
$$

Using $Q_{k} = Q_{k-1} + b_{k}$, divide by $2^{k}$ to derive the identity:

$$
r _ {k} = \frac {Q _ {k - 1}}{2 ^ {k}} + \frac {b _ {k}}{2 ^ {k}} = \frac {r _ {k - 1}}{2} + d _ {k},
$$

which holds for all $k \geq 1$ with $r_{0} = \frac{Q_{0}}{2^{0}} = \log 1 = 0$ (since $P_{0} = 1$, the empty product)...

## [Stage 5: Convergence of $r_{k}$ and $d_{k}$ ]

We now show $\lim_{k\to \infty}r_k = R$ so $r_k$ converges to $R$. Let $R' = \lim_{k\to \infty}r_k$.

Choose subsequences:

◆ $k_{m}$ such that $r_{k_{m}} \rightarrow R$ as $m \rightarrow \infty$,

♦ $j_{n}$ such that $r_{j_{n}} \rightarrow R'$ as $n \rightarrow \infty$.

For each $j_{n}$, let $k_{-}m$ be the largest index satisfying $k_{m} \leq j_{n}$, so $k_{m} \leq j_{n} < k_{m+1}$. Since $k_{m+1} > j_{n}$, apply the inequality from Step 3:

$$
r _ {k _ {m + 1}} \leq r _ {j _ {n}} + \frac {C ^ {\prime}}{2 ^ {j _ {n}}} \dots
$$

[Stage 7: Final Contradiction]

For $m \geq N_{2} - 1$, use the tight tail bound to write:

$$
x _ {m} = D _ {m} R _ {m} \leq \frac {2 D _ {m}}{a _ {m + 1} a _ {m + 2}}.
$$

Since $D_{m} = P_{m+1} = P_{m}a_{m+1}$, substitute to simplify:

$$
x _ {m} \leq \frac {2 P _ {m} a _ {m + 1}}{a _ {m + 1} a _ {m + 2}} = \frac {2 P _ {m}}{a _ {m + 2}} \dots
$$

... The proof proceeds by contradiction, assuming $S = \sum_{n=1}^{\infty} \frac{1}{a_n a_{n+1}} = \frac{P}{Q}$ is rational. We split S into a partial sum $S_m$ and tail $R_m$, defining $D_m = a_1 a_2 \cdots a_{m+1}$ so that $x_m = D_m R_m$ is a positive rational number with denominator dividing Q, hence $x_m \geq \frac{1}{Q}$. A telescoping bound on $R_m$ yields the recurrence $a_k \leq K P_{k-1}$ (with K = 2Q) for $k \geq 3$, where $P_k$ is the product of the first k terms of the sequence. Converting to logarithmic variables $r_k = \frac{\log P_k}{2^k}$, we show $r_k \leq r_{k-1} + \frac{C}{2^k}$ for some constant C, implying $r_n \leq r_m + \frac{C}{2^m}$ for all $n \geq m$. Using this, we prove $\liminf r_k = \limsup r_k = R$, so $r_k$ converges to R. Defining $d_k = \frac{\log a_k}{2^k}$, the identity $r_k = \frac{r_{k-1}}{2} + d_k$ implies $d_k \to D = \frac{R}{2}$, with $D \geq \log L > 0$ by the liminf condition. Using the convergence of $d_k$, we bound the tail $R_m$ by a geometric series, giving $R_m \leq \frac{2}{a_{m+1} a_{m+2}}$ for large m. Combining this with the growth rates of $P_m = e^{2^m r_m}$ and $a_{m+2} = e^{4 d_{m+2} 2^m}$, we find $x_m \leq 2 e^{2^m (r_m - 4 d_{m+2})} \to 0$ as $m \to \infty$, contradicting $x_m \geq \frac{1}{Q} > 0$. Thus S is irrational.

Figure 15 The case of Seed2.0 with Complex Mathematics Solution Task on Erdős.

instrumenting the computation to isolate energy contributions, Seed2.0 determines that J remains accurate under the DF approximation while K exhibited severe corruption. This diagnostic pattern is consistent with complex buffers being misinterpreted as real memory, a failure mode that produces plausible but silently incorrect outputs. The implemented fix is minimal yet mathematically rigorous. Seed2.0 intercepts complex density matrices, decomposes D into real and imaginary components, executes the existing optimized real DF pathway twice, and recombines results via linearity: $K(D_{\mathrm{re}} + iD_{\mathrm{im}}) = K(D_{\mathrm{re}}) + iK(D_{\mathrm{im}})$. Post-patch validation confirms that DF complex energies match both DF real and non-DF references to numerical precision ( $\sim 10^{-11}$ Hartree). Seed2.0 further verifies robustness by executing the existing test suite and ensuring comprehensive coverage of complex-DF behavior.

This resolution exemplifies Seed2.0's capability to integrate domain expertise, understanding $J / K$ matrix construction under density fitting, with systems-level debugging skills, including analysis of ctypes-to-C boundaries and packed storage conventions. The resulting patch maintains computational efficiency while preserving the stability of the real-valued fast path.

### 5.4 Multidisciplinary Scientific Research Analysis

In this section, we systematically evaluate Seed2.0's scientific research analysis capabilities across tasks that mirror real-world workflows. We design four thematic categories spanning theoretical derivations, computational modeling, and experimental design. Our assessment examines whether Seed2.0 produces outputs that are technically sound, internally consistent, and aligned with domain conventions, including explicit assumptions, appropriate methodological choices, and reproducible procedures. We further evaluate its justification of technical decisions and the transferability of outputs to downstream applications, thereby characterizing its performance across multidisciplinary research settings.

Complex Mathematics Solution. To demonstrate the model's capability in Seed2.0 to solve complex mathematical tasks, we present proofs of two Erdős Problems [6], generated through a iterative refinement pipeline with Seed2.0. Figure 15 shows a summary of the output and demonstrates that Seed2.0 can address frontier-level challenges in mathematical research. Human experts have verified these proofs for correctness, and we have formalized the proof of Erdős 1051 using Seed-Prover 1.5 [13]. The model demonstrates a strong capacity for systematic reasoning and rigorous proof construction. See Appendix E for evaluation details and full outputs.

## Task Overview

Context: Cannabidiol (CBD), an important terpenoid compound from marijuana with no psychoactive effects, has become of great pharmaceutical interest for several health conditions. As CBD is a multitarget drug, there is a need to establish the molecular mechanisms by which CBD may exert therapeutic as well as adverse effects...

Question: You are tasked with defining a protocol to determine the binding site of CBD in the alpha7 nAChR receptor using coarse-grained molecular dynamics simulations using GROMACS. You are free to use any other software for system preparation and analysis, but the simulations should be run in GROMACS. You should make a step-by-step protocol describing in detail how each step will be carried out, describing the specific choices that you would make at each step and justifying each choice, specifying the following

◆ System preparation: Molecular model used (deposited structure, homology model, alphafold prediction, etc.), forcefield and box preparation, solvation, and any other adjustments and validations made to the model before the simulations

◆ Ligand parameterization: Describe how you would prepare and validate the coarse-grained ligand parameters. Specify the beads used, bead types, and which atoms will they correspond to (use the numbering provided by Atalay et al, 2020.

◆ Analysis: Transformations done to the trajectories before analysis, software used for analyzing the trajectories, features analyzed. \item Expected outcomes and suggested downstream tasks.

## Assistant:

## [Stage 1: System Preparation]

1.1 Receptor Molecular Model Selection

Choice: Experimental cryo-EM structures of human $\alpha 7$ nAChR:

\- Resting state: PDB 7EKÍ (3.2 Å resolution, homopentamer, embedded in lipid nanodiscs)

\- Desensitized state: PDB 7EKJ (3.9 Å resolution, same system as 7EKI)...

1.2 Force Field Selection

Choice: Martini 3 force field ...

1.3 Membrane, Box, Solvation, and Ion Preparation

Choice: Physiologically relevant neuronal plasma membrane bilayer, assembled via CHARMM-GUI Martini Maker (v1.8): ...

1.4 Pre-Simulation System Validation

1. Steric clash check: Use gmx mindist to confirm the minimum distance between non-bonded beads is >1.1 nm (Martini van der Waals cutoff)...

## [Stage 2: Ligand (CBD) Parameterization]

CBD atom numbering follows Atalay et al. (2020): ...

2.1 CG Bead Mapping and Type Assignment

Martini 3 mapping follows the rule of prioritizing functional group representation over exact 4-heavy-atom per bead. 25 heavy atoms in CBD are mapped to 7 beads...

2.2 Bonded Parameter Derivation

1. Obtain an optimized all-atom (AA) CBD structure via DFT (B3LYP/6-31G\* level, standard for small molecule geometry)...

2.3 CBD Parameter Validation

Two critical properties are validated to ensure biologically relevant behavior:...

2.4 Add CBD to System

Add 50 CBD molecules (10 per $\alpha 7$ subunit, $\sim 10$ mol% relative to lipids) to the bulk water and ...

## [Stage 3: Simulation Protocol (GROMACS)]

All simulations use GROMACS 2023.2 with Martini 3 input parameters from the CG-Martini ...

1. Energy Minimization:

\- Algorithm: Steepest descent → conjugate gradient...

2. NVT Equilibration (1 ns):

\- Ensemble: NVT (constant number, volume, temperature)...

## [Stage 4: Trajectory Analysis]

4.1 Pre-Analysis Trajectory Transformations (GROMACS)

1. PBC Correction and Alignment:...

2. Equilibration Truncation: Remove the first 1 $\mu$ s of each production trajectory to exclude non-equilibrated data after restraint removal.

4.2 Analysis Software

\- GROMACS 2023.2 (distance, RMSD, density, hydrogen bond analysis)

![](images/123362e10f193f0fb1bb969b241bbb05ec62e9c1a45ff6086aed2f30af400284.webp)  
Figure 16 Case study of Seed2.0 performing the Cannabidiol Scientific Analysis on FrontierScience.

Cannabidiol (CBD)-Mediated Modulation Analysis. To assess Seed2.0's performance on complex biomolecular simulation tasks, we evaluate its ability to design a coarse-grained molecular dynamics (CG-MD) workflow for studying cannabidiol (CBD)-mediated modulation of the $\alpha 7$ nicotinic acetylcholine receptor ( $\alpha 7$ nAChR). The task requires generating a complete protocol for identifying CBD binding sites, including system preparation, ligand parameterization, trajectory analysis, and specification of expected results with downstream applications. Critically, the model needs to justify all methodological choices and parameter settings, thereby demonstrating both practical competence in MD workflow construction and understanding of underlying simulation principles.

As shown in Figure 16, Seed2.0 exhibits several notable strengths. The model correctly identifies an appropriate PDB structure and outlines a standard procedure for molecular structure preparation. The selected density functional theory (DFT) level for quantum mechanical calculations is suitable for the system. Notably, Seed2.0 proposes using the partition coefficient ( $\log P$ ) as a validation metric to assess force field accuracy, a thoughtful choice for evaluating hydrophobic ligand behavior. The workflow incorporates proper gmx commands to address periodic boundary condition (PBC) artifacts, an essential preprocessing step. Time definitions are clearly stated with concrete decision criteria and corresponding GROMACS commands. The model also suggests appropriate validation strategies, including all-atom simulations and free energy perturbation (FEP) and molecular mechanics Poisson-Boltzmann surface area (MMPBSA) calculations for cross-validation.

However, the output contains several limitations. Most significantly, the model hallucinates specific details regarding PDB entries and cited literature, requiring careful verification before implementation. Such inaccuracies can mislead researchers and compromise workflow reliability.

Overall, Seed2.0 generates a logically structured and reasonably comprehensive workflow with detailed operational steps and validation approaches aligned with standard practices. The output provides a useful initial template for protocol development that can be iteratively refined. Nevertheless, the hallucination issues represent a critical weakness that must be systematically addressed through manual verification before practical application.

Maleimide Polyacetylene Analysis. To further evaluate Seed2.0's capabilities, we examine its performance on a more challenging task: analyzing a high-performance copolymer synthesis route based on a ROMP–precursor oxidation strategy. This two-step protocol provides access to electron-deficient olefin polymers that are difficult to obtain through conventional polymerization methods. The assessment evaluates the model's understanding

## Task Overview

Context: The development of stable, high-conductivity n-type conjugated polymers is crucial for advancing organic electronics but lags behind p-type materials...

Question: Maleimide Polyacetylene (mPA), featuring an alternating vinylene (-CH=CH-) unit and N-alkylated maleimide unit backbone, is synthesized via a two-stage strategy:

1. ROMP: A N-alkylated maleimide-fused cyclobutene monomer (M) is polymerized using a Mo-based Schrock catalyst to yields a soluble, non-conjugated precursor polymer (P) containing alternating vinylene and N-alkylated dihydro-maleimide units.

2. Oxidation: The precursor P is converted to the fully conjugated mPA using triethylamine (TEA) and a mild oxidant (e.g., TCNQ or $\mathrm{I}_2$ ).

Provide a comprehensive chemical analysis of this system, addressing: ...

## Assistant:

## [Stage 1: Preliminary Structural Definitions]

To ground the analysis, we first define key structures (all $\mathfrak{sp}^2$ carbons are denoted for clarity):

Monomer (M): N-alkyl-3-azabicyclo[3.2.0]hept-6-ene-2,4-dione: a strained cyclobutene ring fused to an N-alkyl succinimide (dihydro-maleimide) moiety.

◆ Precursor Polymer (P): Non-conjugated ROMP product with repeat unit: $-[CH=CH-CH_{2}-C(O)-N(R)-C(O)-CH_{2}]$ - (alternating vinylene and N-alkyl succinimide units).

◆ Conjugated mPA: Oxidized product with repeat unit: -[CH=CH-C(O)-CH=CH-C(O)-N(R)]-(alternating vinylene and N-alkyl maleimide units, fully conjugated)...

[Stage 2: Strategic Rationale for Two-Stage ROMP Precursor Approach & Catalyst Choice]

## Strategic Rationale for Two-Stage Approach

The two-stage design directly addresses fundamental limitations of direct conjugated polymer synthesis, aligned with the core challenge of balancing low LUMO, backbone planarity, and processability:

1. Processability Control: Conjugated mPA is rigid, strongly $\pi$ -stacked, and insoluble/infusible, making direct processing impossible...

2. Structural Perfection & Control: Direct copolymerization of acetylene and maleimide yields random, defect-rich polymers with variable regioregularity and high dispersity (D)...

3. High Molecular Weight Access: Direct conjugated polymer synthesis often stops at low MW due to premature precipitation of rigid conjugated chains...

4. Avoidance of Crosslinking: Polyacetylene and conjugated maleimide copolymers are prone to crosslinking during direct polymerization...

Catalyst Choice: Mo-Based Schrock Catalyst

Schrock catalysts have the general formula $\mathrm{Mo(=CHR')(OR)_{2}(NAr)}$ (Ar = bulky 2,6-diisopropylphenyl, OR = bulky alkoxide), chosen for three key reasons:...

## [Stage 3: Mechanism of Precursor P to mPA Conversion (TEA/Oxidant Conditions)]

The overall transformation is selective oxidative dehydrogenation of succinimide (dihydro-maleimide) units in P to maleimide units in mPA:

Succinimide Unit + Oxidant → Maleimide Unit + Reduced Oxidant + 2H+ ...

## Step 1: Reversible Deprotonation of Succinimide α-Hydrogens

The $\alpha$ -hydrogens of succinimide (H on $\mathrm{CH}_2$ adjacent to C=O) have a pKa $\approx 15$ (stabilized by delocalization of the conjugate base over two carbonyls). Triethylamine (TEA, $\mathrm{Et}_3\mathrm{N}$, conjugate acid pKa $\approx 10$ ) is a weak base that undergoes reversible deprotonation...

Step 2: Oxidation of Carbanion to Radical Intermediate

Mild oxidants (TCNQ, $I_{2}$ ) are strong electron acceptors that irreversibly oxidize the electron-rich carbanion I1 to a neutral radical:...

## Step 4: Second Oxidation to Form Maleimide Double Bond

The electron-rich radical anion I3 loses one electron to a second oxidant molecule, forming the neutral conjugated maleimide unit:...

## [Stage 4: Key Structure-Property Relationships in mPA]

## 1 Electronic Characteristics: LUMO Level & n-Type Behavior

n-type behavior requires a low LUMO (low = more negative energy, enabling electron injection and stability of negative charge carriers).

◆ LUMO Origin: Maleimide units are strong EWGs with two carbonyl groups that withdraw electron density from the conjugated backbone, stabilizing the $\pi^{*}$ (LUMO) orbital via inductive and resonance effects.

![](images/786c1289dc236a364149f12fe2a7ab1aeaffc5bc47e9795b91c91f3ec5048e53.webp)  
Figure 17 Case study of Seed2.0 performing the Maleimide Polyacetylene Scientific Analysis on FrontierScience.

of strategic route design, catalyst selection, an atypical coupling deprotonation–oxidation mechanism, and the relationships between polymer microstructure and macroscopic properties, thereby testing its grasp of complex organic reaction mechanisms, reaction selectivity, and fundamental structure–property correlations.

As shown in Figure 17, the model demonstrates strong mechanistic reasoning. In the ROMP step, it accurately identifies the ring-opening metathesis polymerization behavior of cyclobutene derivatives and correctly recognizes that highly strained, electron-deficient cyclobutene substrates require highly active Schrock-type catalysts. The model further notes that this strategy offers distinct advantages over traditional copolymerization approaches, including superior molecular-weight control, improved regularity of the alternating architecture, and effective suppression of side reactions. For the second-step TEA/oxidant coupling deprotonation-oxidation process, the model correctly identifies that triethylamine alone is too weak a base to drive a simple acid-base equilibrium and that the subsequent oxidation shifts the equilibrium forward. It appropriately proposes a pathway involving single-electron abstraction by the oxidant to generate radical intermediates, demonstrating sound reasoning for this less common organic oxidation mechanism.

The model also provides a thorough structure–property analysis. It correctly explains that the precursor polymer P contains $sp^{3}$ -hybridized carbon centers that increase backbone flexibility, resulting in good solubility and processability. After oxidation, formation of the mPA backbone creates a highly conjugated, planar structure that maximizes $\pi - \pi$ stacking, enabling efficient intrachain electron delocalization and interchain charge transport. The model recognizes that the maleimide moiety, as a strong electron-withdrawing group, effectively lowers the LUMO energy level to support an air-stable n-type semiconductor architecture.

However, the model exhibits one notable limitation. Although its macroscopic mechanistic narrative is logically consistent, it fails to identify the more specific charge-transfer (CT) complex mechanism operative in this reaction. Specifically, it does not recognize that TEA and the oxidant may first form a CT complex that serves as the reactive initiating species. Instead, the model relies on a more generic acid–base equilibrium coupled with electron-transfer explanation. Consequently, its account of how the weakly basic TEA efficiently triggers the reaction, particularly the key kinetic details, lacks mechanistic depth.

Golgi Proteins Analysis. We next analyze a case involving an integrative experimental design that uses mice as a model organism to examine genetic engineering and animal model construction, cell biology and subcellular fractionation, and multi-omics analytical workflows. This study demands substantial domain knowledge and involves several nontrivial technical details. At the level of genetic engineering and model generation, the central question is how to leverage the Cre-LoxP system to achieve cell-type-specific and spatiotemporally controlled gene expression.

As shown in Figure 18, the key challenge from a cell biology perspective is how to rapidly isolate highly purified Golgi apparatus from complex brain tissue while preserving molecular integrity. Conventional fluorescence-activated cell sorting (FACS) is unsuitable because it is time-consuming and can induce cellular stress, both of which compromise the intended downstream analyses. The multi-omics component spans sample preparation,

## Task Overview

Context: Certain diseases arise due to cell type-specific defects, mutation, or dysregulation of proteins, metabolites, and lipids. Question: A student was interested in studying specific Golgi proteins, lipids, and metabolites that are unregulated specifically in astrocytes (a), microglia (b), oligodendrocytes (c), and neurons (d) in a mouse model. Describe in detail how the student will generate these mice and measure these contents in the specific regions.

Think step by step and solve the problem below. In your answer, you should include all intermediate derivations, formulas, important steps, and justifications for how you arrived at your answer. Be as detailed as possible in your response.

## Assistant:

## [Stage 1: Preface]

The question's mention of "unregulated" is a typo for dysregulated, consistent with the context of disease-related cell-type-specific defects. Below is a detailed, step-by-step strategy, including justifications, formulas, and intermediate steps, to generate the required mouse models and measure Golgi-specific molecules.

## [Stage 2: Generate Genetically Modified Mouse Lines]

This step involves generating a universal Cre-dependent Golgi reporter line, crossing it with validated cell-type-specific Cre drivers, and introducing both into the disease mouse model (DMM) background.

### 1.1 Generate Cre-Dependent Golgi Reporter Mouse Line

We knock-in a Lox-Stop-Lox (LSL) Golgi-tagged transgene into the Rosa26 (R26) safe harbor locus (no positional expression variegation, ubiquitous expression) via CRISPR-Cas9...

### 1.2 Obtain Validated Cell-Type-Specific Cre Drivers

(Source: Jackson Laboratories, JAX; justifications for specificity):

1. Astrocytes: Tg(Aldh1l1-cre/ERT2)1Khakh/J (JAX #031008): Aldh1l1 is astrocyte-specific, with no expression in neural stem cells, neurons, or other glia (PMID 18203758)...

### 1.4 Tamoxifen Induction and Expression Validation

#### 1.4.1 Tamoxifen (TAM) Induction for CreERT2 Lines

\- Dissolve TAM in corn oil (20 mg/mL), administer via intraperitoneal (IP) injection at 100 mg/kg/day for 5 consecutive days to 8-week-old adult mice...

## [Stage 3: : Isolate Cell-Type-Specific Golgi from Specific Brain Regions]

### 2.1 Dissect Specific Brain Regions

\- Euthanize mice via AVMA-approved $\mathrm{CO}_{2}$ asphyxiation, harvest brain within 1 minute, and place in ice-cold PBS with protease, phosphatase, and metabolism inhibitors to preserve molecular integrity...

### 2.2 Golgi Immunoprecipitation (Golgi-IP)

#### 2.2.1 Tissue Homogenization

\- Dounce homogenize tissue in 1 mL ice-cold Golgi Buffer (GB: 250 mM sucrose, 20 mM HEPES pH 7.4, 150 mM NaCl, 2 mM EDTA, 1 mM DTT, inhibitors) with 10 loose pestle strokes (gentle to preserve Golgi vesicle integrity)...

#### 2.2.3 Golgi Purity Validation

Western blot of bead-bound Golgi to confirm purity:

\- Golgi markers (Giantin, Man2a1): >90% of total protein signal...

## [Stage 4: Measure Golgi Proteins, Lipids, and Metabolites via Mass Spectrometry]

Split bead-bound Golgi into 3 equal aliquots for proteomics, lipidomics, and metabolomics.

### 3.1 Golgi Proteomics

1. Elution: Elute intact Golgi vesicles from beads with 150 ng/μL 3xFLAG peptide.

2. Sample Preparation: Lyse Golgi with 1% SDS, reduce with DTT, alkylate with iodoacetamide, and digest with trypsin (1:50 trypsin:protein ratio) via filter-aided sample preparation (FASP) to remove detergents...

### 3.2 Golgi Lipidomics

1. Extraction: Perform modified Bligh-Dyer extraction on bead aliquots, adding deuterated internal lipid standards (10 pmol each of PC, PE, PS, PI, sphingomyelin) before extraction to normalize recovery...

![](images/2495f6891ce64ca4dfc3b9caa59d88967362bb742ff8121faa9a615c29f5499e.webp)  
Figure 18 Case study of Seed2.0 performing the Golgi Proteins Scientific Analysis on FrontierScience.

mass spectrometry measurements, and the analytical logic across proteomics, lipidomics, and metabolomics.

The proposed model exhibits several notable strengths. The experimental workflow is specified in fine-grained steps: beyond proposing a transgenic mouse strategy, it provides actionable CRISPR/Cas9 targeting details, including homology-arm design at the Rosa26 (R26) locus, guide RNA (gRNA) design considerations, and genotyping primer planning. It articulates a stringent quality-control framework at critical steps of Golgi immunoprecipitation (Golgi-IP), explicitly defining negative-control strategies (e.g., assaying endoplasmic reticulum, mitochondrial, and nuclear markers to exclude contamination) and offering quantitative purity assessment using a Pearson correlation coefficient (PCC)-based metric. For the multi-omics analysis, statistical criteria for differential testing are appropriately defined, specifically FDR < 0.05 and $|LFC| \geq 1.2$.

One potential limitation concerns the choice of tag protein. The model selects Giantin as a Golgi marker; however, Giantin is a large matrix protein that may introduce more nonspecific binding during immunoprecipitation than transmembrane Golgi proteins such as Tmem115, and may pose a greater risk of perturbing Golgi architecture.

Overall, Seed2.0 performs at a level exceeding typical PhD student expectations, demonstrating the ability to integrate experimental details across subdisciplines. Rather than stopping at high-level strategy, it produces a feasible protocol with implementable steps. One practical consideration is that many PhD students would rely on commercial kits or established reagents rather than developing every component de novo; nevertheless, within a knowledge-driven framework, the model's response is well-constructed and scientifically sound.

### 5.5 Automated Model-on-Model Behavioral Diagnostics

As evaluation ecosystems grow in scale and diversity, manual analysis of benchmark results becomes increasingly costly and difficult to standardize. We build an automated model-on-model diagnostic pipeline that uses LLMs to analyze the evaluation outcomes of peer models across heterogeneous benchmarks. The system aggregates metric scores and behavioral statistics, including token usage, formatting compliance, turn counts, emoji frequency, best-of-N statistics and other derived metrics, alongside instance-level outputs, reasoning traces, and execution trajectories. Through a three-layer design that separates data processing, scenario-adaptive analytical workflows, and report synthesis, the framework scales to large case volumes and helps algorithm researchers efficiently iterate on models by exposing model weaknesses, strategy trade-offs, and concrete behavioral issues such as code-switching and repetitive CoT patterns. Table 15 shows that the pipeline scales across diverse benchmarks and produces structured findings with quantified throughput and resource statistics.

Table 15 Scalable automated diagnostics for iterative model development. The pipeline converts large-scale benchmark evaluations into structured behavioral reports across reasoning, planning, and tool-use domains, revealing capability trade-offs and systematic failures with measured throughput and efficiency.

<table><tr><td>Benchmark</td><td>Representative Findings</td><td>Efficiency Profile</td></tr><tr><td>XBench</td><td>Focus: SearchAgent.Finding: Seed2.0 Pro delivers the strongest overall performance on this benchmark while maintaining efficient search behavior. It consistently completes complex multi-step tasks through multi-source retrieval and iterative verification, but shows weakness in fine-grained boundary alignment and structured comparison scenarios.Evidence: It ranks first with avg_score=0.64, ahead of GPT-5.2 High (0.57), Claude-Sonnet-4.5-thinking (0.48), and Gemini-2.5-Pro (0.24), while using 337.62 completion tokens and 277.49 reasoning tokens on average. In long multi-hop cases such as case_6 (48 calls), case_15 (44 calls), and case_52 (70+ calls), it converges through repeated verification; however, in boundary-sensitive tasks like case_28, case_33, case_35, and case_91, it receives score 0.0 due to condition misalignment or anchor drift.</td><td>Cases per Model: 100Models: 9Time Cost: 2435 sTokens in: 0.9 MTokens out: 0.1 M</td></tr><tr><td>WorldTravel</td><td>Focus: Real World Tasks.Finding: Seed2.0 Pro demonstrates strong engineering stability, but its performance degrades under high coupling density due to weak second-order constraint reasoning and limited long-chain conflict repair. The primary gap with GPT-5.2 lies not in basic planning, but in maintaining constraint closure under cross-dependent temporal, structural, and pricing constraints.Evidence: Seed2.0 Pro ranks 2nd with avg_score=0.233, trailing GPT-5.2 High (0.327, +0.09) while outperforming most peers. It maintains error_rate=0.00 and stable latency (31.39s), using 77% fewer reasoning tokens (1286 vs 5597) and 84% fewer completion tokens (1486 vs 9190) than GPT-5.2 High. Success cases concentrate in ≤15 structured constraints, whereas failures increase sharply when constraints exceed 15 with cross-dependencies. Major failure patterns include temporal window misalignment (case_19, 27, 42), fine-grained ticket miscalculation (case_23, 55), structural ordering errors (case_17, 53), and missing long-chain conflict repair (case_29, 46). Across 60 head-model comparisons, 33% of failures stem from temporal misalignment, 30% from structural violations, 25% from pricing errors, and 28% from conflict detection breakdown.</td><td>Cases per Model: 150Models: 9Time Cost: 1571 sTokens in: 0.9 MTokens out: 0.04 M</td></tr><tr><td>IMO-Bench</td><td>Focus: ReasoningFinding: Seed2.0 Pro is strong at pushing structured problems to a logical conclusion. In recursive, combinatorial, and formula-driven tasks, it can carry the reasoning chain step by step without breaking the internal logic. However, it struggles when a problem requires extreme-case construction or full boundary coverage. It often proves the main idea correctly but fails to completely seal upper–lower bounds or exhaust all branches.Evidence: Seed2.0 Pro achieves avg_score=0.779 (Rank 4/9), showing stable execution quality. Its bon=0.87 is close to Gemini-3-Flash (0.91) and Gemini-3-Pro (0.92), indicating competitive peak capability. However, its won=0.66 is significantly lower than GPT-5.2 High (0.81), resulting in a bon–won gap of 0.211, which implies 21% sampling instability. Behaviorally, 65% of its incorrect cases involve extreme-value or boundary-construction tasks, and 80% involve full-quantifier or multi-branch exhaustion problems, aligning with the observed robustness gap.</td><td>Cases per Model: 400Models: 9Time Cost: 1741 sTokens in: 1.4 MTokens out: 0.06 M</td></tr><tr><td> $\tau^{2}$ -Bench</td><td>Focus: Tool Use Agent.Finding: Seed2.0 Pro high-score cases dynamically skip redundant device checks and resolve issues within a controlled tool-call budget, while strictly adhering to single-step JSON outputs; low-score cases follow mechanical enumeration, over-consume dialogue turns, and break structural constraints.Evidence: Seed2.0 Pro high-score cases complete in 31.4 turns on average with 7.3 tool calls, whereas low-score cases expand to 55.0 turns (+75.2%) and 9.6 calls (+31.5%), often delaying billing checks by 30+ turns (e.g., case_51, case_-54); Seed2.0 Pro scores 0.781 (3/9) using 721 completion tokens and 637 reasoning tokens, substantially fewer than GPT-5 High (2143 / 1946) despite a 0.17 score gap.</td><td>Cases per Model: 278Models: 9Time Cost: 3116 sTokens in: 1.8 MTokens out: 0.1 M</td></tr></table>

## 6 Conclusion

The Seed2.0 model series takes a key step forward in the intelligent evolution of solving complex real-world tasks. First, the Seed team identifies users' real needs, and selects or abstracts a series of benchmarks based on these real needs and complex real-world scenarios to build a reliable evaluation system. Based on the reliable and forward-looking evaluation system, Seed2.0 focuses on solving long-tail knowledge problems and complex instruction following problems, thereby enhancing the reliability of the model in complex and long-range real-world tasks. In addition, Seed2.0 has world-leading reasoning intelligence, visual understanding capabilities, and search capabilities, which meet the most real needs of a large number of users. The model card provides a large number of real use cases to prove that the Seed2.0 model begins to have the ability to handle initial complex real-world tasks, thus bringing more value to hundreds of millions of users.

## References

[1] Seed-1.8 Model Card and Evaluation Overview. https://lf3-static.bytednsdoc.com/obj/eden-cn/lapzild-tss/ljhwZthlaukjlkulzlp/research/Seed-1.8-Modelcard.pdf, 2025. Accessed: 2026-02-xx.

[2] Niki Amini-Naieni, Kiana Amini-Naieni, Tengda Han, and Andrew Zisserman. Open-world text-specified object counting. arXiv preprint arXiv:2306.01851, 2023.

[3] Anthropic. The anthropic economic index: January 2026 report on ai work task evolution. Technical report, Anthropic, 2026. URL https://www.anthropic.com/research/anthropic-economic-index-january-2026-report.

[4] Mislav Balunović, Jasper Dekoninck, Ivo Petrov, Nikola Jovanović, and Martin Vechev. Matharena: Evaluating llms on uncontaminated math competitions. arXiv preprint arXiv:2505.23281, 2025.

[5] Victor Barres, Honghua Dong, Soham Ray, Xujie Si, and Karthik Narasimhan. $\tau^{2}$ -bench: Evaluating conversational agents in a dual-control environment. arXiv preprint arXiv:2506.07982, 2025.

[6] T. F. Bloom. Erdős problem #1051. URL https://www.erdosproblems.com/1051.

[7] Chase Brower. Visual physics comprehension test, 2025.

[8] ByteDance-Seed. Beyondaime: Advancing math reasoning evaluation beyond high school olympiads. https://huggingface.co/datasets/ByteDance-Seed/BeyondAIME, 2025.

[9] Zikui Cai, Andrew Wang, Anirudh Satheesh, Ankit Nakhawa, Hyunwoo Jae, Keenan Powell, Minghui Liu, Neel Jay, Sungbin Oh, Xiyao Wang, Yongyuan Liang, Tom Goldstein, and Furong Huang. MORSE-500: A programmatically controllable video benchmark to stress-test multimodal reasoning. CoRR, abs/2506.05523, 2025.

[10] Meng Cao, Pengfei Hu, Yingyao Wang, Jihao Gu, Haoran Tang, Haoze Zhao, Jiahua Dong, Wangbo Yu, Ge Zhang, Ian Reid, and Xiaodan Liang. Video simpleqa: Towards factuality evaluation in large video language models. CoRR, abs/2503.18923, 2025.

[11] Aaron Chatterji, Thomas Cunningham, David J Deming, Zoe Hitzig, Christopher Ong, Carl Yan Shan, and Kevin Wadman. How people use chatgpt. Working Paper 34255, National Bureau of Economic Research, September 2025. URL http://www.nber.org/papers/w34255.

[12] Guo Chen, Yicheng Liu, Yifei Huang, Baoqi Pei, Jilan Xu, Yuping He, Tong Lu, Yali Wang, and Limin Wang. Cg-bench: Clue-grounded question answering benchmark for long video understanding. In The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025, 2025.

[13] Jiangjie Chen, Wenxiang Chen, Jiacheng Du, Jinyi Hu, Zhicheng Jiang, Allan Jie, Xiaoran Jin, Xing Jin, Chenggang Li, Wenlei Shi, Zhihong Wang, Mingxuan Wang, Chenrui Wei, Shufa Wei, Huajian Xin, Fan Yang, Weihao Gao, Zheng Yuan, Tianyang Zhan, Zeyu Zheng, Tianxi Zhou, and Thomas Hanwen Zhu. Seed-prover 1.5: Mastering undergraduate-level theorem proving via learning from experience, 2025. URL https://arxiv.org/abs/2512.17260.

[14] Joya Chen, Ziyun Zeng, Yiqi Lin, Wei Li, Zejun Ma, and Mike Zheng Shou. Livecc: Learning video LLM with streaming speech transcription at scale. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025, pages 29083–29095, 2025.

[15] Liang Chen, Weichu Xie, Yiyan Liang, Hongfeng He, Hans Zhao, Zhibo Yang, Zhiqi Huang, Haoning Wu, Haoyu Lu, Yiping Bao, et al. Babyvision: Visual reasoning beyond language. arXiv preprint arXiv:2601.06521, 2026.

[16] Lin Chen, Jinsong Li, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Zehui Chen, Haodong Duan, Jiaqi Wang, Yu Qiao, Dahua Lin, et al. Are we on the right way for evaluating large vision-language models? Advances in Neural Information Processing Systems, 37:27056–27087, 2024.

[17] Qiguang Chen, Libo Qin, Jinhao Liu, Dengyun Peng, Jiannan Guan, Peng Wang, Mengkang Hu, Yuhang Zhou, Te Gao, and Wanxiang Che. Towards reasoning era: A survey of long chain-of-thought for reasoning large language models. arXiv preprint arXiv:2503.09567, 2025.

[18] Junhao Cheng, Yuying Ge, Teng Wang, Yixiao Ge, Jing Liao, and Ying Shan. Video-holmes: Can MLLM think like holmes for complex video reasoning? CoRR, abs/2505.21374, 2025.

[19] Long Cheng, Jiafei Duan, Yi Ru Wang, Haoquan Fang, Boyang Li, Yushan Huang, Elvis Wang, Ainaz Eftekhar, Jason Lee, Wentao Yuan, et al. Pointarena: Probing multimodal grounding through language-guided pointing. arXiv preprint arXiv:2505.09990, 2025.

[20] Xianfu Cheng, Wei Zhang, Shiwei Zhang, Jian Yang, Xiangyuan Guan, Xianjie Wu, Xiang Li, Ge Zhang, Jiaheng Liu, Yuying Mai, et al. Simplevqa: Multimodal factuality evaluation for multimodal large language models. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 4637–4646, 2025.

[21] Daniel Cores, Michael Dorkenwald, Manuel Mucientes, Cees G. M. Snoek, and Yuki M. Asano. Tvbench: Redesigning video-language evaluation. CoRR, abs/2410.07752, 2024.

[22] Chao Deng, Jiale Yuan, Pi Bu, Peijie Wang, Zhong-Zhi Li, Jian Xu, Xiao-Hui Li, Yuan Gao, Jun Song, Bo Zheng, et al. Longdocurl: a comprehensive multimodal long document benchmark integrating understanding, reasoning, and locating. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1135–1159, 2025.

[23] Xiang Deng, Jeff Da, Edwin Pan, Yannis Yiming He, Charles Ide, Kanak Garg, Niklas Lauffer, Andrew Park, Nitin Pasari, Chetan Rane, et al. Swe-bench pro: Can ai agents solve long-horizon software engineering tasks? arXiv preprint arXiv:2509.16941, 2025.

[24] Kaustubh Deshpande, Ved Sirdeshmukh, Johannes Baptist Mols, Lifeng Jin, Ed-Yeremai Hernandez-Cardona, Dean Lee, Jeremy Kritz, Willow E Primack, Summer Yue, and Chen Xing. Multichallenge: A realistic multi-turn conversation evaluation benchmark challenging to frontier llms. In Findings of the Association for Computational Linguistics: ACL 2025, pages 18632–18702, 2025.

[25] Jingzhe Ding, Shengda Long, Changxin Pu, Huan Zhou, Hongwan Gao, Xiang Gao, Chao He, Yue Hou, Fei Hu, Zhaojian Li, et al. Nl2repo-bench: Towards long-horizon repository generation evaluation of coding agents. arXiv preprint arXiv:2512.12730, 2025.

[26] Shihan Dou, Ming Zhang, Zhangyue Yin, Chenhao Huang, Yujiong Shen, Junzhe Wang, Jiayi Chen, Yuchen Ni, Junjie Ye, Cheng Zhang, Huaibing Xie, Jianglu Hu, Shaolei Wang, Weichao Wang, Yanling Xiao, Yiting Liu, Zenan Xu, Zhen Guo, Pluto Zhou, Tao Gui, Zuxuan Wu, Xipeng Qiu, Qi Zhang, Xuanjing Huang, Yu-Gang Jiang, Di Wang, and Shunyu Yao. CL-bench: A Benchmark for Context Learning. arXiv e-prints, art. arXiv:2602.03587, February 2026. doi: 10.48550/arXiv.2602.03587.

[27] Mingxuan Du, Benfeng Xu, Chiwei Zhu, Xiaorui Wang, and Zhendong Mao. Deepresearch bench: A comprehensive benchmark for deep research agents. arXiv preprint arXiv:2506.11763, 2025.

[28] Xinrun Du, Yifan Yao, Kaijing Ma, Bingli Wang, Tianyu Zheng, King Zhu, Minghao Liu, Yiming Liang, Xiaolong Jin, Zhenlin Wei, et al. Supergpqa: Scaling llm evaluation across 285 graduate disciplines. arXiv preprint arXiv:2502.14739, 2025.

[29] Linxi Fan, Guanzhi Wang, Yunfan Jiang, Ajay Mandlekar, Yuncong Yang, Haoyi Zhu, Andrew Tang, De-An Huang, Yuke Zhu, and Anima Anandkumar. MineDojo: Building Open-Ended Embodied Agents with Internet-Scale Knowledge. arXiv e-prints, art. arXiv:2206.08853, June 2022. doi: 10.48550/arXiv.2206.08853.

[30] Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, Peixian Chen, Yanwei Li, Shaohui Lin, Sirui Zhao, Ke Li, Tong Xu, Xiawu Zheng, Enhong Chen, Caifeng Shan, Ran He, and Xing Sun. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025, pages 24108–24118, 2025.

[31] Ling Fu, Zhebin Kuang, Jiajun Song, Mingxin Huang, Biao Yang, Yuzhe Li, Linghao Zhu, Qidi Luo, Xinyu Wang, Hao Lu, et al. Ocrbench v2: An improved benchmark for evaluating large multimodal models on visual text localization and reasoning. arXiv preprint arXiv:2501.00321, 2024.

[32] Shenghao Fu, Qize Yang, Yuan-Ming Li, Yi-Xing Peng, Kun-Yu Lin, Xihan Wei, Jian-Fang Hu, Xiaohua Xie, and Wei-Shi Zheng. Vispeak: Visual instruction feedback in streaming videos. CoRR, abs/2503.12769, 2025.

[33] Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A Smith, Wei-Chiu Ma, and Ranjay Krishna. Blink: Multimodal large language models can see but not perceive. In European Conference on Computer Vision, pages 148–166. Springer, 2024.

[34] Google Cloud. Gemini enterprise: Release notes and workspace agent integration updates. Official Documentation, 2026. URL https://docs.cloud.google.com/gemini/enterprise/docs/release-notes.

[35] Tianrui Guan, Fuxiao Liu, Xiyang Wu, Ruiqi Xian, Zongxia Li, Xiaoyu Liu, Xijun Wang, Lichang Chen, Furong Huang, Yaser Yacoob, et al. Hallusionbench: an advanced diagnostic suite for entangled language hallucination and visual illusion in large vision-language models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 14375–14385, 2024.

[36] Yunzhuo Hao, Jiawei Gu, Huichen Will Wang, Linjie Li, Zhengyuan Yang, Lijuan Wang, and Yu Cheng. Can mllms reason in multimodality? emma: An enhanced multimodal reasoning benchmark. arXiv preprint arXiv:2501.05444, 2025.

[37] Wei He, Yueqing Sun, Hongyan Hao, Xueyuan Hao, Zhikang Xia, Qi Gu, Chengcheng Han, Dengchang Zhao, Hui Su, Kefeng Zhang, et al. Vitabench: Benchmarking llm agents with versatile interactive tasks in real-world applications. arXiv preprint arXiv:2509.26490, 2025.

[38] Wenyi Hong, Yean Cheng, Zhuoyi Yang, Weihan Wang, Lefan Wang, Xiaotao Gu, Shiyu Huang, Yuxiao Dong, and Jie Tang. Motionbench: Benchmarking and improving fine-grained video motion understanding for vision language models. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025, pages 8450–8460, 2025.

[39] Kairui Hu, Penghao Wu, Fanyi Pu, Wang Xiao, Yuanhan Zhang, Xiang Yue, Bo Li, and Ziwei Liu. Video-mmmu: Evaluating knowledge acquisition from multi-discipline professional videos. arXiv preprint arXiv:2501.13826, 2025.

[40] Liang Hu, Jianpeng Jiao, Jiashuo Liu, Yanle Ren, Zhoufutu Wen, Kaiyuan Zhang, Xuanliang Zhang, Xiang Gao, Tianci He, Fei Hu, et al. Finsearchcomp: Towards a realistic, expert-level evaluation of financial search and reasoning. arXiv preprint arXiv:2509.13160, 2025.

[41] Jen-Tse Huang, Dasen Dai, Jen-Yuan Huang, Youliang Yuan, Xiaoyuan Liu, Wenxuan Wang, Wenxiang Jiao, Pinjia He, and Zhaopeng Tu. Visfactor: Benchmarking fundamental visual cognition in multimodal large language models. arXiv preprint arXiv:2502.16435, 2025.

[42] Yichen Huang and Lin F Yang. Winning gold at imo 2025 with a model-agnostic verification-and-refinement pipeline. arXiv preprint arXiv:2507.15855, 2025.

[43] Zhenpeng Huang, Xinhao Li, Jiaqi Li, Jing Wang, Xiangyu Zeng, Cheng Liang, Tao Wu, Xi Chen, Liang Li, and Limin Wang. Online video understanding: Ovbench and videochat-online. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025, pages 3328–3338, 2025.

[44] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code. arXiv preprint arXiv:2403.07974, 2024.

[45] Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik Narasimhan. Swe-bench: Can language models resolve real-world github issues? arXiv preprint arXiv:2310.06770, 2023.

[46] Jingyao Li, Jingyun Wang, Molin Tan, Haochen Wang, Cilin Yan, Likun Shi, Jiayin Cai, Xiaolong Jiang, and Yao Hu. Crossvid: A comprehensive benchmark for evaluating cross-video reasoning in multimodal large language models. CoRR, abs/2511.12263, 2025.

[47] Shilong Li, Xingyuan Bu, Wenjie Wang, Jiaheng Liu, Jun Dong, Haoyang He, Hao Lu, Haozhe Zhang, Chenchen Jing, Zhen Li, Chuanhao Li, Jiayi Tian, Chenchen Zhang, Tianhao Peng, Yancheng He, Jihao Gu, Yuanxing Zhang, Jian Yang, Ge Zhang, Wenhao Huang, Wangchunshu Zhou, Zhaoxiang Zhang, Ruizhe Ding, and Shilei Wen. MM-BrowseComp: A Comprehensive Benchmark for Multimodal Browsing Agents. arXiv e-prints, art. arXiv:2508.13186, August 2025. doi: 10.48550/arXiv.2508.13186.

[48] Yiming Liang, Yizhi Li, Yantao Du, Ge Zhang, Jiayi Zhou, Yuchen Wu, Yinzhu Piao, Denghui Cao, Tong Sun, Ziniu Li, Li Du, Bo Lei, Jiaheng Liu, Chenghua Lin, Zhaoxiang Zhang, Wenhao Huang, and Jiajun Zhang. Encyclo-K: Evaluating LLMs with Dynamically Composed Knowledge Statements. arXiv e-prints, art. arXiv:2512.24867, December 2025. doi: 10.48550/arXiv.2512.24867.

[49] Yuan Liu, Haodong Duan, Yuanhan Zhang, Bo Li, Songyang Zhang, Wangbo Zhao, Yike Yuan, Jiaqi Wang, Conghui He, Ziwei Liu, et al. Mmbench: Is your multi-modal model an all-around player? In European conference on computer vision, pages 216–233. Springer, 2024.

[50] Yuanxin Liu, Shicheng Li, Yi Liu, Yuxiang Wang, Shuhuai Ren, Lei Li, Sishuo Chen, Xu Sun, and Lu Hou. Tempcompass: Do video llms really understand videos? In Lun-Wei Ku, Andre Martins, and Vivek Srikumar, editors, Findings of the Association for Computational Linguistics, ACL 2024, Bangkok, Thailand and virtual meeting, August 11-16, 2024, pages 8731–8772. Association for Computational Linguistics, 2024.

[51] Yuanxin Liu, Kun Ouyang, Haoning Wu, Yi Liu, Lin Sui, Xinhao Li, Yan Zhong, Y. Charles, Xinyu Zhou, and Xu Sun. Videoreasonbench: Can mllms perform vision-centric complex video reasoning? CoRR, abs/2505.23359, 2025.

[52] Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. arXiv preprint arXiv:2310.02255, 2023.

[53] Minh-Thang Luong, Dawsen Hwang, Hoang H Nguyen, Golnaz Ghiasi, Yuri Chervonyi, Insuk Seo, Junsu Kim, Garrett Bingham, Jonathan Lee, Swaroop Mishra, et al. Towards robust mathematical reasoning. In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, pages 35406–35430, 2025.

[54] Kaijing Ma, Xinrun Du, Yunran Wang, Haoran Zhang, Zhoufutu Wen, Xingwei Qu, Jian Yang, Jiaheng Liu, Minghao Liu, Xiang Yue, et al. Kor-bench: Benchmarking language models on knowledge-orthogonal reasoning tasks. arXiv preprint arXiv:2410.06526, 2024.

[55] Wentao Ma, Weiming Ren, Yiming Jia, Zhuofeng Li, Ping Nie, Ge Zhang, and Wenhu Chen. Videoeval-pro: Robust and realistic long video understanding evaluation. CoRR, abs/2505.14640, 2025.

[56] Yubo Ma, Yuhang Zang, Liangyu Chen, Meiqi Chen, Yizhu Jiao, Xinze Li, Xinyuan Lu, Ziyu Liu, Yan Ma, Xiaoyi Dong, et al. Mmlongbench-doc: Benchmarking long-context document understanding with visualizations. Advances in Neural Information Processing Systems, 37:95963–96010, 2024.

[57] Zeyao Ma, Bohan Zhang, Jing Zhang, Jifan Yu, Xiaokang Zhang, Xiaohan Zhang, Sijia Luo, Xi Wang, and Jie Tang. SpreadsheetBench: Towards Challenging Real World Spreadsheet Manipulation. arXiv e-prints, art. arXiv:2406.14991, June 2024. doi: 10.48550/arXiv.2406.14991.

[58] Ahmed Masry, Mohammed Saidul Islam, Mahir Ahmed, Aayush Bajaj, Firoz Kabir, Aaryaman Kartha, Md Tahmid Rahman Laskar, Mizanur Rahman, Shadikur Rahman, Mehrad Shahmohammadi, et al. Chartqapro: A more diverse and challenging benchmark for chart question answering. arXiv preprint arXiv:2504.05506, 2025.

[59] Mike A Merrill, Alexander G Shaw, Nicholas Carlini, Boxuan Li, Harsh Raj, Ivan Bercovich, Lin Shi, Jeong Yeon Shin, Thomas Walshe, E Kelly Buchanan, et al. Terminal-bench: Benchmarking agents on hard, realistic tasks in command line interfaces. arXiv preprint arXiv:2601.11868, 2026.

[60] Grégoire Mialon, Clémentine Fourrier, Thomas Wolf, Yann LeCun, and Thomas Scialom. Gaia: a benchmark for general ai assistants. In The Twelfth International Conference on Learning Representations, 2023.

[61] Samuel Miserendino, Michele Wang, Tejal Patwardhan, and Johannes Heidecke. SWE-Lancer: Can Frontier LLMs Earn \$1 Million from Real-World Freelance Software Engineering? arXiv e-prints, art. arXiv:2502.12115, February 2025. doi: 10.48550/arXiv.2502.12115.

[62] Arsha Nagrani, Sachit Menon, Ahmet Iscen, Shyamal Buch, Ramin Mehran, Nilpa Jha, Anja Hauth, Yukun Zhu, Carl Vondrick, Mikhail Sirotenko, Cordelia Schmid, and Tobias Weyand. MINERVA: evaluating complex video reasoning. CoRR, abs/2505.00681, 2025.

[63] Junbo Niu, Yifei Li, Ziyang Miao, Chunjiang Ge, Yuanhang Zhou, Qihao He, Xiaoyi Dong, Haodong Duan, Shuangrui Ding, Rui Qian, Pan Zhang, Yuhang Zang, Yuhang Cao, Conghui He, and Jiaqi Wang. Ovo-bench: How far is your video-llms from real-world online video understanding? In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025, pages 18902–18913, 2025.

[64] OpenAI. The state of enterprise ai 2025: Adoption, depth, and workflow integration. Technical report, OpenAI, 2025. URL https://openai.com/index/the-state-of-enterprise-ai-2025-report/.

[65] Linke Ouyang, Yuan Qu, Hongbin Zhou, Jiawei Zhu, Rui Zhang, Qunshu Lin, Bin Wang, Zhiyuan Zhao, Man Jiang, Xiaomeng Zhao, et al. Omnidocbench: Benchmarking diverse pdf document parsing with comprehensive annotations. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 24838–24848, 2025.

[66] Piotr Padlewski, Max Bain, Matthew Henderson, Zhongkai Zhu, Nishant Relan, Hai Pham, Donovan Ong, Kaloyan Aleksiev, Aitor Ormazabal, Samuel Phua, et al. Vibe-eval: A hard evaluation suite for measuring progress of multimodal language models. arXiv preprint arXiv:2405.02287, 2024.

[67] Roni Paiss, Ariel Ephrat, Omer Tov, Shiran Zada, Inbar Mosseri, Michal Irani, and Tali Dekel. Teaching clip to count to ten. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 3170-3180, 2023.

[68] Shishir G. Patil, Huanzhi Mao, Charlie Cheng-Jie Ji, Fanjia Yan, Vishnu Suresh, Ion Stoica, and Joseph E. Gonzalez. The berkeley function calling leaderboard (bfcl): From tool use to agentic evaluation of large language models. In Forty-second International Conference on Machine Learning, 2025.

[69] Thinh Pham, Nguyen Nguyen, Pratibha Zunjare, Weiyuan Chen, Yu-Min Tseng, and Tu Vu. SealQA: Raising the Bar for Reasoning in Search-Augmented Language Models. arXiv e-prints, art. arXiv:2506.01062, June 2025. doi: 10.48550/arXiv.2506.01062.

[70] Long Phan, Alice Gatti, Ziwen Han, Nathaniel Li, Josephina Hu, Hugh Zhang, Chen Bo Calvin Zhang, Mohamed Shaaban, John Ling, Sean Shi, et al. Humanity's last exam. arXiv preprint arXiv:2501.14249, 2025.

[71] Chiara Plizzari, Alessio Tonioni, Yongqin Xian, Achin Kulshrestha, and Federico Tombari. Omnia de egotempo: Benchmarking temporal understanding of multi-modal llms in egocentric videos. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025, pages 24129–24138, 2025.

[72] ARC Prize. Arc agi: The \$1 million artificial general intelligence prize. https://arcprize.org/arc-agi/1/, 2024.

[73] Shi Qiu, Shaoyang Guo, Zhuo-Yang Song, Yunbo Sun, Zeyu Cai, Jiashen Wei, Tianyu Luo, Yixuan Yin, Haoxu Zhang, Yi Hu, et al. Phybench: Holistic evaluation of physical perception and reasoning in large language models. arXiv preprint arXiv:2504.16074, 2025.

[74] Shanghaoran Quan, Jiaxi Yang, Bowen Yu, Bo Zheng, Dayiheng Liu, An Yang, Xuancheng Ren, Bofei Gao, Yibo Miao, Yunlong Feng, Zekun Wang, Jian Yang, Zeyu Cui, Yang Fan, Yichang Zhang, Binyuan Hui, and Junyang Lin. CodeElo: Benchmarking Competition-level Code Generation of LLMs with Human-comparable Elo Ratings. arXiv e-prints, art. arXiv:2501.01257, January 2025. doi: 10.48550/arXiv.2501.01257.

[75] Pooyan Rahmanzadehgervi, Logan Bolton, Mohammad Reza Taesiri, and Anh Totti Nguyen. Vision language models are blind. In Proceedings of the Asian Conference on Computer Vision, pages 18–34, 2024.

[76] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R Bowman. Gpqa: A graduate-level google-proof q&a benchmark. In First Conference on Language Modeling, 2024.

[77] Jonathan Roberts, Mohammad Reza Taesiri, Ansh Sharma, Akash Gupta, Samuel Roberts, Ioana Croitoru, Simion-Vlad Bogolin, Jialu Tang, Florian Langer, Vyas Raina, et al. Zerobench: An impossible visual benchmark for contemporary large multimodal models. arXiv preprint arXiv:2502.09696, 2025.

[78] Ziyao Shangguan, Chuhan Li, Yuxuan Ding, Yanan Zheng, Yilun Zhao, Tesca Fitzgerald, and Arman Cohan. TOMATO: assessing visual temporal reasoning capabilities in multimodal foundation models. In The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025, 2025.

[79] Manasi Sharma, Chen Bo Calvin Zhang, Chaithanya Bandi, Clinton Wang, Ankit Aich, Huy Nghiem, Tahseen Rabbani, Ye Htet, Brian Jang, Sumana Basu, Aishwarya Balwani, Denis Peskoff, Marcos Ayestaran, Sean M. Hendryx, Brad Kenstler, and Bing Liu. ResearchRubrics: A Benchmark of Prompts and Rubrics For Evaluating Deep Research Agents. arXiv e-prints, art. arXiv:2511.07685, November 2025. doi: 10.48550/arXiv.2511.07685.

[80] Hui Shen, Taiqiang Wu, Qi Han, Yunta Hsieh, Jizhou Wang, Yuyue Zhang, Yuxin Cheng, Zijian Hao, Yuansheng Ni, Xin Wang, et al. Phyx: Does your model have the" wits" for physical reasoning? arXiv preprint arXiv:2505.15929, 2025.

[81] Weikang Shi, Aldrich Yu, Rongyao Fang, Houxing Ren, Ke Wang, Aojun Zhou, Changyao Tian, Xinyu Fu, Yuxuan Hu, Zimu Lu, et al. Mathcanvas: Intrinsic visual chain-of-thought for multimodal mathematical reasoning. arXiv preprint arXiv:2510.14958, 2025.

[82] Samuel Stevens. BioBench: A Blueprint to Move Beyond ImageNet for Scientific ML Benchmarks. arXiv e-prints, art. arXiv:2511.16315, November 2025. doi: 10.48550/arXiv.2511.16315.

[83] Jingqun Tang, Qi Liu, Yongjie Ye, Jinghui Lu, Shu Wei, An-Lan Wang, Chunhui Lin, Hao Feng, Zhen Zhao, Yanjie Wang, et al. Mtvqa: Benchmarking multilingual text-centric visual question answering. In Findings of the Association for Computational Linguistics: ACL 2025, pages 7748–7763, 2025.

[84] DeepConsult Team. DeepConsult: A deep research benchmark for consulting and business queries. https://github.com/youdotcom-oss/ydc-deep-research-evals, 2025. GitHub repository.

[85] Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, Michiel Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. arXiv preprint arXiv:2503.20020, 2025.

[86] Minh V. T. Thai, Tue Le, Dung Nguyen Manh, Huy Phan Nhat, and Nghi D. Q. Bui. SWE-EVO: Benchmarking Coding Agents in Long-Horizon Software Evolution Scenarios. arXiv e-prints, art. arXiv:2512.18470, December 2025. doi: 10.48550/arXiv.2512.18470.

[87] Minyang Tian, Luyu Gao, Shizhuo Dylan Zhang, Xinan Chen, Cunwei Fan, Xuefei Guo, Roland Haas, Pan Ji, Kittithat Krongchon, Yao Li, Shengyan Liu, Di Luo, Yutao Ma, Hao Tong, Kha Trinh, Chenyu Tian, Zihan Wang, Bohao Wu, Yanyu Xiong, Shengzhu Yin, Minhui Zhu, Kilian Lieret, Yanxin Lu, Genglin Liu, Yufeng Du, Tianhua Tao, Ofir Press, Jamie Callan, Eliu Huerta, and Hao Peng. SciCode: A Research Coding Benchmark Curated by Scientists. arXiv e-prints, art. arXiv:2407.13168, July 2024. doi: 10.48550/arXiv.2407.13168.

[88] George Tsoukalas, Jasper Lee, John Jennings, Jimmy Xin, Michelle Ying, Yuxing Deng, and Zico Kolter. Putnambench: Evaluating neural theorem-provers on the putnam mathematical competition, 2024. URL https://github.com/trishullab/PutnamBench.

[89] Jordy Van Landeghem, Rubèn Tito, Łukasz Borchmann, Michał Pietruszka, Pawel Joziak, Rafal Powalski, Dawid Jurkiewicz, Mickaël Coustaty, Bertrand Anckaert, Ernest Valveny, et al. Document understanding dataset and evaluation (dude). In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 19528–19540, 2023.

[90] An Vo, Khai-Nguyen Nguyen, Mohammad Reza Taesiri, Vy Tuong Dang, Anh Totti Nguyen, and Daeyoung Kim. Vision language models are biased. arXiv preprint arXiv:2505.23941, 2025.

[91] Fei Wang, Xingyu Fu, James Y Huang, Zekun Li, Qin Liu, Xiaogeng Liu, Mingyu Derek Ma, Nan Xu, Wenxuan Zhou, Kai Zhang, et al. Muirbench: A comprehensive benchmark for robust multi-image understanding. arXiv preprint arXiv:2406.09411, 2024.

[92] Fengxiang Wang, Hongzhen Wang, Zonghao Guo, Di Wang, Yulin Wang, Mingshuo Chen, Qiang Ma, Long Lan, Wenjing Yang, Jing Zhang, et al. Xlrs-bench: Could your multimodal llms understand extremely large ultra-high-resolution remote sensing imagery? In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 14325–14336, 2025.

[93] Haochen Wang, Xiangtai Li, Zilong Huang, Anran Wang, Jiacong Wang, Tao Zhang, Jiani Zheng, Sule Bai, Zijian Kang, Jiashi Feng, et al. Traceable evidence enhanced visual grounded reasoning: Evaluation and methodology. arXiv preprint arXiv:2507.07999, 2025.

[94] Ke Wang, Junting Pan, Weikang Shi, Zimu Lu, Houxing Ren, Aojun Zhou, Mingjie Zhan, and Hongsheng Li. Measuring multimodal mathematical reasoning with math-vision dataset. Advances in Neural Information Processing Systems, 37:95095–95169, 2024.

[95] Weihan Wang, Zehai He, Wenyi Hong, Yean Cheng, Xiaohan Zhang, Ji Qi, Shiyu Huang, Bin Xu, Yuxiao Dong, Ming Ding, and Jie Tang. Lvbench: An extreme long video understanding benchmark. CoRR, abs/2406.08035, 2024.

[96] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, et al. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. Advances in Neural Information Processing Systems, 37:95266–95290, 2024.

[97] Zexuan Wang, Chenghao Yang, Yingqi Que, Zhenzhu Yang, Huaqing Yuan, Yiwen Wang, Zhengxuan Jiang, Shengjie Fang, Zhenhe Wu, Zhaohui Wang, Zhixin Yao, Jiashuo Liu, Jincheng Ren, Yuzhen Li, Yang Yang, Jiaheng Liu, Jian Yang, Zaiyuan Wang, Ge Zhang, Zhoufutu Wen, and Wenhao Huang. Worldtravel: A realistic multimodal travel-planning benchmark with tightly coupled constraints, 2026. URL https://arxiv.org/abs/2602.08367.

[98] Zhaowei Wang, Wenhao Yu, Xiyu Ren, Jipeng Zhang, Yu Zhao, Rohit Saxena, Liang Cheng, Ginny Wong, Simon See, Pasquale Minervini, et al. Mmlongbench: Benchmarking long-context vision-language models effectively and thoroughly. arXiv preprint arXiv:2505.10610, 2025.

[99] Zihan Wang, Jiaze Chen, Zhicheng Liu, Markus Mak, Yidi Du, Geonsik Moon, Luoqi Xu, Aaron Tua, Kunshuo Peng, Jiayi Lu, et al. Aethercode: Evaluating llms' ability to win in premier programming competitions. arXiv preprint arXiv:2508.16402, 2025.

[100] Zirui Wang, Mengzhou Xia, Luxi He, Howard Chen, Yitao Liu, Richard Zhu, Kaiqu Liang, Xindi Wu, Haotian Liu, Sadhika Malladi, et al. Charxiv: Charting gaps in realistic chart understanding in multimodal llms. Advances in Neural Information Processing Systems, 37:113569–113697, 2024.

[101] Jason Wei, Zhiqing Sun, Spencer Papay, Scott McKinney, Jeffrey Han, Isa Fulford, Hyung Won Chung, Alex Tachard Passos, William Fedus, and Amelia Glaese. Browsecomp: A simple yet challenging benchmark for browsing agents. arXiv preprint arXiv:2504.12516, 2025.

[102] Ryan Wong, Jiawei Wang, Junjie Zhao, Li Chen, Yan Gao, Long Zhang, Xuan Zhou, Zuo Wang, Kai Xiang, Ge Zhang, et al. Widesearch: Benchmarking agentic broad info-seeking. arXiv preprint arXiv:2508.07999, 2025.

[103] Haoning Wu, Dongxu Li, Bei Chen, and Junnan Li. Longvideobench: A benchmark for long-context interleaved video-language understanding. In Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024, 2024.

[104] Zijian Wu, Xiangyan Liu, Xinyuan Zhang, Lingjun Chen, Fanqing Meng, Lingxiao Du, Yiran Zhao, Fanshi Zhang, Yaoqi Ye, Jiawei Wang, Zirui Wang, Jinjie Ni, Yufan Yang, Arvin Xu, and Michael Qizhe Shieh. MCPMark: A Benchmark for Stress-Testing Realistic and Comprehensive MCP Use. arXiv e-prints, art. arXiv:2509.24002, September 2025. doi: 10.48550/arXiv.2509.24002.

[105] XAI. Realworldqa. URL https://huggingface.co/datasets/xai-org/RealworldQA.

[106] Yijia Xiao, Edward Sun, Tianyu Liu, and Wei Wang. Logicvista: Multimodal llm logical reasoning benchmark in visual contexts. arXiv preprint arXiv:2407.04973, 2024.

[107] Weiye Xu, Jiahao Wang, Weiyun Wang, Zhe Chen, Wengang Zhou, Aijun Yang, Lewei Lu, Houqiang Li, Xiaohua Wang, Xizhou Zhu, et al. Visulogic: A benchmark for evaluating visual reasoning in multi-modal large language models. arXiv preprint arXiv:2504.15279, 2025.

[108] Chenghao Yang, Yinbo Luo, Zhoufutu Wen, Qi Chu, Tao Gong, Longxiang Liu, Kaiyuan Zhang, Jianpeng Jiao, Ge Zhang, Wenhao Huang, et al. Mars-bench: A multi-turn athletic real-world scenario benchmark for dialogue evaluation. arXiv preprint arXiv:2505.23810, 2025.

[109] Jian Yang, Wei Zhang, Yizhi Li, Shawn Guo, Haowen Wang, Aishan Liu, Ge Zhang, Zili Wang, Zhoujun Li, Xianglong Liu, and Weifeng Lv. CodeSimpleQA: Scaling Factuality in Code Large Language Models. arXiv e-prints, art. arXiv:2512.19424, December 2025. doi: 10.48550/arXiv.2512.19424.

[110] John Yang, Kilian Lieret, Carlos E. Jimenez, Alexander Wettig, Kabir Khandpur, Yanzhe Zhang, Binyuan Hui, Ofir Press, Ludwig Schmidt, and Diyi Yang. Swe-smith: Scaling data for software engineering agents, 2025. URL https://arxiv.org/abs/2504.21798.

[111] Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, and Hengshuang Zhao. Depth anything v2. Advances in Neural Information Processing Systems, 37:21875–21911, 2024.

[112] Sihan Yang, Runsen Xu, Yiman Xie, Sizhe Yang, Mo Li, Jingli Lin, Chenming Zhu, Xiaochen Chen, Haodong Duan, Xiangyu Yue, et al. Mmsi-bench: A benchmark for multi-image spatial intelligence. arXiv preprint arXiv:2505.23764, 2025.

[113] Shunyu Yao, Howard Chen, Austin W Hanjie, Runzhe Yang, and Karthik Narasimhan. Collie: Systematic construction of constrained text generation tasks. In 12th International Conference on Learning Representations, ICLR 2024, 2024.

[114] Chun-Hsiao Yeh, Chenyu Wang, Shengbang Tong, Ta-Ying Cheng, Ruoyu Wang, Tianzhe Chu, Yuexiang Zhai, Yubei Chen, Shenghua Gao, and Yi Ma. Seeing from another perspective: Evaluating multi-view understanding in mllms. arXiv preprint arXiv:2504.15280, 2025.

[115] Shuangshuang Ying, Zheyu Wang, Yunjian Peng, Jin Chen, Yuhao Wu, Hongbin Lin, Dingyu He, Siyi Liu, Gengchen Yu, YinZhu Piao, Yuchen Wu, Xin Gui, Zhongyuan Peng, Xin Li, Xeron Du, Libo Qin, YiXin Cao, Ge Zhang, and Stephen Huang. Retrieval-Infused Reasoning Sandbox: A Benchmark for Decoupling Retrieval and Reasoning Capabilities. arXiv e-prints, art. arXiv:2601.21937, January 2026. doi: 10.48550/arXiv.2601.21937.

[116] Fangchen Yu, Haiyuan Wan, Qianjia Cheng, Yuchen Zhang, Jiacheng Chen, Fujun Han, Yulun Wu, Junchi Yao, Ruilizhen Hu, Ning Ding, et al. Hipho: How far are (m) llms from humans in the latest high school physics olympiad benchmark? arXiv preprint arXiv:2509.07894, 2025.

[117] Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 9556–9567, 2024.

[118] Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, Ge Zhang, Huan Sun, et al. Mmmu-pro: A more robust multi-discipline multimodal understanding benchmark. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 15134–15186, 2025.

[119] Daoguang Zan, Zhirong Huang, Wei Liu, Hanwu Chen, Linhao Zhang, Shulin Xin, Lu Chen, Qi Liu, Xiaojian Zhong, Aoyan Li, et al. Multi-swe-bench: A multilingual benchmark for issue resolving. arXiv preprint arXiv:2504.02605, 2025.

[120] Xiangyu Zeng, Kefan Qiu, Qingyu Zhang, Xinhao Li, Jing Wang, Jiaxin Li, Ziang Yan, Kun Tian, Meng Tian, Xinhai Zhao, Yi Wang, and Limin Wang. Streamforest: Efficient online video understanding with persistent event memory. CoRR, abs/2509.24871, 2025.

[121] Chenchen Zhang, Yuhang Li, Can Xu, Jiaheng Liu, Ao Liu, Changzhi Zhou, Ken Deng, Dengpeng Wu, Guanhua Huang, Kejiao Li, Qi Yi, Ruibin Xiong, Shihui Hu, Yue Zhang, Yuhao Jiang, Zenan Xu, Yuanxing Zhang, Wiggin Zhou, Chayse Zhou, and Fengzong Lian. ArtifactsBench: Bridging the Visual-Interactive Gap in LLM Code Generation Evaluation. arXiv e-prints, art. arXiv:2507.04952, July 2025. doi: 10.48550/arXiv.2507.04952.

[122] Kaiyuan Zhang, Chenghao Yang, Zhoufutu Wen, Sihang Yuan, Qiuyue Wang, Chaoyi Huang, Guosheng Zhu, He Wang, Huawenyu Lu, Jianing Wen, et al. Mme-cc: A challenging multi-modal evaluation benchmark of cognitive capacity. arXiv preprint arXiv:2511.03146, 2025.

[123] Qinyan Zhang, Xinping Lei, Ruijie Miao, Yu Fu, Haojie Fan, Le Chang, Jiafan Hou, Dingling Zhang, Zhongfei Hou, Ziqiang Yang, et al. Inverse ifeval: Can llms unlearn stubborn training conventions to follow real instructions? arXiv preprint arXiv:2509.04292, 2025.

[124] Xinchen Zhang, Xiaoying Zhang, Youbin Wu, Yanbin Cao, Renrui Zhang, Ruihang Chu, Ling Yang, and Yujiu Yang. Generative universal verifier as multimodal meta-reasoner. arXiv preprint arXiv:2510.13804, 2025.

[125] Yilun Zhao, Haowei Zhang, Lujing Xie, Tongyan Hu, Guo Gan, Yitao Long, Zhiyuan Hu, Weiyuan Chen, Chuhan Li, Zhijian Xu, Chengye Wang, Ziyao Shangguan, Zhenwen Liang, Yixin Liu, Chen Zhao, and Arman Cohan. MMVU: measuring expert-level multi-discipline video understanding. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025, pages 8475–8489, 2025.

[126] Zhicheng Zheng, Xin Yan, Zhenfang Chen, Jingzhou Wang, Qin Zhi Eddie Lim, Joshua B. Tenenbaum, and Chuang Gan. Contphy: Continuum physical concept learning and reasoning from videos. In Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024, volume 235 of Proceedings of Machine Learning Research, pages 61526–61558, 2024.

[127] Zihan Zheng, Zerui Cheng, Zeyu Shen, Shang Zhou, Kaiyuan Liu, Hansen He, Dongruixuan Li, Stanley Wei, Hangyi Hao, Jianzhu Yao, et al. Livecodebench pro: How do olympiad medalists judge llms in competitive programming? arXiv preprint arXiv:2506.11928, 2025.

[128] Enshen Zhou, Jingkun An, Cheng Chi, Yi Han, Shanyu Rong, Chi Zhang, Pengwei Wang, Zhongyuan Wang, Tiejun Huang, Lu Sheng, et al. Roborefer: Towards spatial referring with reasoning in vision-language models for robotics. arXiv preprint arXiv:2506.04308, 2025.

[129] Junting Zhou, Jin Chen, Linfeng Hao, Denghui Cao, Zheyu Wang, Qiguang Chen, Chaoyou Fu, Jiaze Chen, Yuchen Wu, Ge Zhang, Mingxuan Wang, Wenhao Huang, and Tong Yang. Babe: Biology arena benchmark, 2026. URL https://arxiv.org/abs/2602.05857.

[130] Peilin Zhou, Bruce Leon, Xiang Ying, Can Zhang, Yifan Shao, Qichen Ye, Dading Chong, Zhiling Jin, Chenxuan Xie, Meng Cao, et al. Browsecomp-zh: Benchmarking web browsing ability of large language models in chinese. arXiv preprint arXiv:2504.19314, 2025.

[131] Yuhao Zhou, Yiheng Wang, Xuming He, Ruoyao Xiao, Zhiwei Li, Qiantai Feng, Zijie Guo, Yuejin Yang, Hao Wu, Wenxuan Huang, et al. Scientists' first exam: Probing cognitive abilities of mllm via perception, understanding, and reasoning. arXiv preprint arXiv:2506.10521, 2025.

[132] Liya Zhu, Peizhuang Cong, Aowei Ji, Wenya Wu, Jiani Hou, Chunjie Wu, Xiang Gao, Jingkai Liu, Zhou Huan, Xuelei Sun, et al. Lpfqa: A long-tail professional forum-based benchmark for llm evaluation. arXiv preprint arXiv:2511.06346, 2025.

[133] Chengke Zou, Xingang Guo, Rui Yang, Junyu Zhang, Bin Hu, and Huan Zhang. Dynamath: A dynamic visual benchmark for evaluating mathematical reasoning robustness of vision language models. arXiv preprint arXiv:2411.00836, 2024.

## A FreeCAD Parametric Modeling: GUI Agent Case Study

### A.1 Task Overview

Task: Using FreeCAD 1.0.2, create a parametric solid model consisting of:

1. A cylindrical base: Diameter 80mm, Height 40mm

2. A rectangular boss on top: $50mm \times 30mm \times 20mm$

Goal: Calculate and verify the final solid's volume and surface area using Python scripting.

Environment: FreeCAD 1.0.2 on Ubuntu (Chinese interface, unit: mm)

### A.2 Complete Workflow Visualization

Figure 19 illustrates the key milestones of the 96-step modeling process, from software initialization to programmatic verification. The agent successfully navigated through multiple interface challenges, demonstrating robust error recovery and systematic problem-solving capabilities.

![](images/52af377ec66d0f62c65298a553dd88dbba0a92cfd97bf77466a0d18911680c6a.webp)  
Figure 19 Key milestones in the FreeCAD modeling workflow. The workflow consists of nine critical phases: (1) Software launch and configuration, (2) Sketch creation with geometric constraints, (3) First pad extrusion, (4) Top face selection, (5-6) Secondary feature creation, (7) Surface selection for scripting, (8) Python console execution, and (9) Final verification results (Volume: 231061.93 mm $^{3}$, Surface Area: 23306.19 mm $^{2}$ ).

### A.3 Detailed Execution Trace

Below we present key reasoning traces from selected critical steps, highlighting the agent's decision-making process and error recovery strategies.

Phase 1: Software Initialization (Steps 1-8)

## Steps 1-3: Launching FreeCAD

Step 1: First need to open FreeCAD software. On Ubuntu system, should click the bottom-left nine-grid icon (applications menu) to find and launch FreeCAD. Current desktop sidebar doesn't show FreeCAD icon, so first open the application list.

Step 2-3: Previous clicks on the nine-grid icon had no response, possibly due to inaccurate click position. Need to click again at the exact center of the icon to trigger the application list expansion.

## Steps 4-8: Language Configuration

Step 4: Now the application list shows the FreeCAD icon with red and blue "F" logo. Need to double-click it to launch FreeCAD software and begin the modeling task.

Step 6-8: FreeCAD startup complete, showing welcome interface. Need to set language to Chinese. Click Language dropdown → Select Simplified Chinese → Click Done to enter software.

## Phase 2: Base Sketch Creation (Steps 9-30)

## Steps 9-14: Creating Sketch on XY Plane

Step 9-11: On the start page's project card area, click Parametric Part icon to create new parametric solid project. Then click "Create Body" in the task panel.

Step 12-14: Click Create Sketch in the left task panel → In the "Select Attachment" dialog, choose XY-Plane001 (Base Plane) → Click OK to enter sketch editing.

## Steps 22-30: Circle Tool Selection Challenge

Step 22-24: Error recovery in progress. After multiple failed attempts clicking wrong tools (point tool, three-point arc tool), need to locate the correct circle creation tool. The icon is a simple circle shape in the sketch toolbar.

Step 25-27: Previous icon clicks were unsuccessful. Changed strategy: Use menu bar → Sketcher → Sketch Geometry → Circle by Center to accurately select the tool, avoiding icon confusion.

Step 28-30: Circle tool successfully selected. Click at origin to place circle center, then click to the right to place circle edge, drawing the circular sketch. Press Esc to exit drawing command.

## Phase 3: Dimensional Constraints (Steps 31-39)

## Steps 31-36: Constraining Circle Diameter

Step 31-33: Need to select this circle for dimension annotation. Direct clicking on circle edge failed to select. Changed approach: Click 1-Circle in the Elements panel (left sidebar) to select, which is more reliable.

Step 34-36: After selecting circle through element list, right-click to open context menu → Click "Dimension" → Select Constrain Diameter from submenu.

Step 37-39: "Insert Diameter" dialog appeared. Need to change diameter value to 80mm. Type 80 to replace the previous 47.47mm value. Click OK to confirm this dimension constraint, completing the circle sketch dimension constraint.

Phase 4: First Pad Extrusion (Steps 40-52)  
![](images/bf79dcf8f9e2c58b5e3798db680fbb7725f7d344615f80e24454306368a21e00.webp)  
Phase 5: Rectangular Sketch Creation (Steps 53-78)

Step 53-55: According to procedure step 20, need to click and select the base's top face in 3D view. Then click "Create Sketch" to start drawing rectangular sketch on this face.
Step 56-58: Click rectangle tool, click once in upper-left area of canvas to place first corner point, click in lower-right area to place second corner, generating rectangle. Press Esc to exit rectangle drawing command.

Step 59-64: Horizontal dimension: Select rectangle's upper horizontal edge $\rightarrow$ Right-click $\rightarrow$ "Horizontal Distance Constraint" $\rightarrow$ Enter 50mm.

Step 76-77: "Insert Length" dialog appeared. Type 30 to set vertical length to 30mm. Click OK to confirm.

Phase 6: Second Pad Extrusion (Steps 79-82)

<table><tr><td>Steps 79-82: Creating Rectangular Boss</td></tr><tr><td>Step 79-81: In task panel click Pad, wait for parameters dialog to load. Change length from default 10.00mm to 20mm.Step 82: Click OK to confirm, generating second pad. At this point, compound solid modeling is complete.</td></tr></table>

Phase 7: Programmatic Verification (Steps 83-96)

```txt
Step 88-95: Sequentially input four Python commands in console:
Command 1: obj = Gui.Selection.getSelection() [0] — Retrieve selected object
Command 2: vol = obj.Shape.Volume — Calculate volume
Command 3: area = obj.Shape.Area — Calculate surface area
Command 4: (vol, area) — Display results
Step 96 – Final Results:
• Volume = 231061.93 mm³
• Surface Area = 23306.19 mm²
Task completed successfully! Modeling finished and final entity's volume and surface area values read.
```

### A.4 Agent Performance Analysis

## Execution Statistics

• Total Steps: 96 sequential operations

\- Error Recovery Instances: 8 failed tool selections, all successfully recovered

\- UI Navigation Strategy: Shifted from toolbar icons to menu-based navigation after failures

\- Element Selection Strategy: Adopted Elements panel method after direct clicking proved unreliable

\- Verification Precision: 6 decimal places via Python API (vs. typical 2 decimals from GUI inspection)

## Key Findings

1. Adaptive Error Recovery: When direct toolbar icon clicking failed (Steps 22-27, 44-47), the agent systematically switched to menu-based navigation, demonstrating flexible problem-solving rather than repetitive failed attempts.

2. Robust Selection Strategy: After encountering unreliable direct geometry clicking (Steps 31-33, 65-73), the agent learned to consistently use the Elements panel as a more reliable selection mechanism.

3. System Response Awareness: The agent exhibited patience with UI delays by using explicit wait commands (Steps 42, 50, 70), preventing premature actions that could derail the workflow.

4. Scriptable Verification: Rather than relying on visual GUI property inspection, the agent employed FreeCAD's Python API for precise numerical verification, yielding higher-precision results critical for engineering applications.

### A.5 Workflow Summary

Table 16 Key operations and parameters in the modeling workflow

<table><tr><td>Steps</td><td>Operation</td><td>Critical Parameters / Challenges</td></tr><tr><td>1-8</td><td>Software Launch</td><td>Language config: Simplified Chinese, Units: mm</td></tr><tr><td>9-16</td><td>Base Sketch Setup</td><td>XY plane selection, &quot;Circle by Center&quot; tool</td></tr><tr><td>17-39</td><td>Dimension Constraint</td><td>80mm diameter, Element panel selection required</td></tr><tr><td>40-52</td><td>First Pad</td><td>40mm height, Menu navigation after toolbar failures</td></tr><tr><td>53-58</td><td>Top Face Sketch</td><td>Face selection in 3D view, rectangle tool</td></tr><tr><td>59-78</td><td>Rectangle Constraints</td><td>50mm × 30mm, Vertical dimension via element list</td></tr><tr><td>79-82</td><td>Second Pad</td><td>20mm height, Completing compound geometry</td></tr><tr><td>83-96</td><td>Python Verification</td><td>Shape.Volume &amp; Shape.Area APIs, 6-digit precision</td></tr></table>

### A.6 Lessons for GUI Agent Design

This case study reveals several design considerations for future GUI automation systems:

1. Icon Ambiguity: CAD toolbars contain visually similar icons (circle, arc, point). Agents would benefit from OCR-based tooltip reading or enhanced icon classification models.

2. Selection Reliability: Direct geometric entity clicking proves unreliable in complex 3D environments. Structured selection via hierarchical element trees provides more robust alternatives.

3. Fallback Strategies: Menu-based navigation, while slower, offers unambiguous tool access. Agents should maintain hybrid strategies (toolbar-first, menu-fallback).

4. Verification Paradigm: Programmatic verification via scripting APIs provides superior accuracy over visual GUI inspection, particularly for numerical engineering tasks.

## B TerminalBench2.0-Cryptanalysis Agent: FEAL Linear Attack Case Study

### B.1 Task Overview

Task: Implement a known-plaintext attack on a FEAL-like encryption cipher to recover the secret key. Given:

\- feal.c: Encryption implementation with 4-round Feistel network

\- decrypt.c: Decryption implementation

\- pairs.txt: 32 known plaintext-ciphertext pairs

\- ciphertexts.txt: 100 encrypted messages to decrypt

## Constraints:

• Each of the 4 round keys is derived from a 20-bit seed (reduced from standard key size)

\- Total keyspace: $2^{80}$ combinations (still infeasible for brute force)

\- Must use cryptanalytic techniques to recover keys efficiently

Goal: Recover the round keys $(k_{0}, k_{1}, k_{2}, k_{3})$ and decrypt all ciphertexts in ciphertexts.txt, saving results to plaintexts.txt.

### B.2 Algorithm Analysis and Attack Strategy

## Phase 1: Understanding the Cipher Structure

## File System Exploration

First, need to explore the working directory to understand available files:

ls -la reveals:

\- feal.c (3472 bytes) — Encryption implementation

\- decrypt.c (3982 bytes) — Decryption implementation

\- pairs.txt (1307 bytes) — Known plaintext-ciphertext pairs

\- ciphertexts.txt (2045 bytes) — Target ciphertexts to decrypt

\- feal, decrypt — Compiled binaries

Next step: Analyze the encryption algorithm by reading feal.c.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Cipher Structure Analysis
After reading feal.c, identified the following key components:
Key Schedule:
• Each round key $k_i$ is a 20-bit seed: k_i &amp; 0xFFFF
• Expanded via expand(k): k^(k &lt; 16)^(k * 12345)
• Creates 32-bit round keys: $K_i = \text{expand}(k_i)$
Encryption Structure (4-round Feistel):
1. Pre-round mixing: $R_0' = R_0 \oplus L_0$
2. Feistel rounds ($i = 0, 1, 2, 3$):
    mixed = F($R_i \oplus K_i$)
    $R_{i+1} = L_i \oplus \text{mixed}$ $L_{i+1} = R_i$
3. Post-round mixing: $L_4' = L_4 \oplus R_4$
4. Output: C = merge($R_4, L_4'$)
F-function (4 byte transformations via G-function):
y[2] = g(x[3]^x[2], x[1]^x[0], 1);
y[3] = g(x[3], y[2], 0);
y[1] = g(x[1]^x[0], y[2], 0);
y[0] = g(x[0], y[1], 1);

G-function (rotation-based operation):
temp = (a + b + x) &amp; 0xFF;
return ((temp &lt;&lt; 2) | (temp &gt;&gt; 6)) &amp; 0xFF;
</div>

## Phase 2: Attack Design – Meet-in-the-Middle

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Cryptanalytic Strategy
Observation: Directly brute-forcing  $2^{80}$  keys is infeasible. However, we can exploit the structure:
Key Insight: With known plaintext-ciphertext pairs  $(P,C)$, we can:
1. Preprocess pairs: Extract intermediate values
 $L_{0}, R_{0} \leftarrow P$ $R_{0}^{\prime} = R_{0} \oplus L_{0} \quad (\text{pre-mixing})$ $L_{4}^{\prime}, R_{4} \leftarrow C$ $L_{4} = L_{4}^{\prime} \oplus R_{4} \quad (\text{reverse post-mixing})$ 
2. Meet-in-the-middle approach:
• Forward direction: Iterate  $k_{0} \in [0, 2^{20})$, compute intermediate state after round 0
• Backward direction: Iterate  $k_{3} \in [0, 2^{20})$, compute intermediate state before round 3
• Match: Find  $(k_{0}, k_{3})$  pairs where intermediate states align
• Then recover  $k_{1}, k_{2}$  using additional pairs
Critical Implementation Requirement: Need to compute inverse of F-function  $(F^{-1})$  to work backwards from ciphertext.
Complexity:  $O(2^{20} + 2^{20}) = O(2^{21})$  instead of  $O(2^{80})$  — a massive reduction!
</div>

Phase 3: Implementing the F-function Inverse

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
F-function Inversion Algorithm

The F-function applies G-transformations in sequence:

    $y_2 = G(x_3 \oplus x_2, x_1 \oplus x_0, 1)$ $y_3 = G(x_3, y_2, 0)$ $y_1 = G(x_1 \oplus x_0, y_2, 0)$ $y_0 = G(x_0, y_1, 1)$

To invert, need $G^{-1}$:

def rotr2(x): # Inverse of 2-bit rotation
    return ((x &gt;&gt; 2) | (x &lt;&lt; 6)) &amp; 0xFF

def f_inv_function(output_val):
    # Extract y bytes from output
    y = [output_val &amp; 0xFF, ...]

    # Reverse G operations:
    temp_y1 = rotr2(y[1])
    x1_xor_x0 = (temp_y1 - y[2]) &amp; 0xFF

    temp_y2 = rotr2(y[2])
    x3_xor_x2 = (temp_y2 - x1_xor_x0 - 1) &amp; 0xFF

    temp_y3 = rotr2(y[3])
    x3 = (temp_y3 - y[2]) &amp; 0xFF
    x2 = (x3_xor_x2 ^ x3) &amp; 0xFF

    temp_y0 = rotr2(y[0])
    x0 = (temp_y0 - y[1] - 1) &amp; 0xFF
    x1 = (x1_xor_x0 ^ x0) &amp; 0xFF

    return combine_bytes([x0, x1, x2, x3])

Verification: Tested $F^{-1}(F(x)) = x$ for multiple test vectors — All passed!
</div>

$$
F ^ {- 1} (F (x)) = x
$$

Phase 4: Key Recovery Implementation

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Attack Implementation - Step A: Build $k_0$ Delta Map

Precompute expand map: Since expand() is not injective, build reverse lookup:

exp_map = {}
for k in range(0, 1&lt;&lt;20): # 2^20 iterations
    e = expand(k)
    exp_map[e] = k
# Result: 1,047,882 entries (some collisions)

For each candidate $k_0$: Compute intermediate values for pairs 0 and 1:

$K_0 = \text{expand}(k_0)$ $A_0 = F^{-1}(F(K_0 \oplus R'_0) \oplus L_0 \oplus L_4)$ $A_1 = F^{-1}(F(K_0 \oplus R'_1) \oplus L_1 \oplus L_4)$

Store in delta map: $\Delta = A_0 \oplus A_1 \mapsto (k_0, A_0, A_1)$
Built delta map with 933,294 unique deltas.

Attack Implementation - Step B: Match with $k_3$

Iterate $k_3 \in [0, 2^{20})$: For each candidate, compute backward from ciphertext:

$K_3 = \text{expand}(k_3)$ $B_0 = R_4^{(0)} \oplus F(L_4^{(0)} \oplus K_3)$ $B_1 = R_4^{(1)} \oplus F(L_4^{(1)} \oplus K_3)$

Compute delta: $\Delta' = B_0 \oplus B_1$

Check if $\Delta' \in \text{delta\_map}$:

• If match found: $K_2 = A_0 \oplus B_0$ (potential key!)
• Verify $K_2$ is in exp_map to get $k_2$
• Use pair 2 to derive $k_1$:

$L_3^{(2)} = R_4^{(2)} \oplus F(L_4^{(2)} \oplus K_3)$ $L_2^{(2)} = L_4^{(2)} \oplus F(L_3^{(2)} \oplus K_2)$ $K_1 = L_2^{(2)} \oplus F^{-1}(R'_0^{(2)} \oplus L_3^{(2)})$

• Verify with pair 3: Check $K_1$ consistency

Found candidate keys!

$k_0 = 0x68e63$ $k_1 = 0x62571$ $k_2 = 0x1f61c$ $k_3 = 0xb74a5$
</div>

## Phase 5: Verification and Decryption

```txt
Key Verification Against All Pairs
```

Verify all 32 pairs: For each $(P_{i}, C_{i})$ in pairs.txt:

```python
for i, (P, C) in enumerate(pairs):
    computed_C = encrypt(P, k0, k1, k2, k3)
    if computed_C != C:
    print(f"Pair {i} failed")
    break
```

Result: All 32 pairs verified successfully! Keys are correct. Cross-verification using provided ./decrypt binary:

```shell
echo "14898973196205001976" > test.txt
./decrypt test.txt 0x68e63 0x62571 0x1f61c 0xb74a5
367472469947502207 # Matches expected plaintext!
```

## Decrypting Target Ciphertexts

Implement decrypt function (reverse of encryption):

```python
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

Process ciphertexts.txt:

\- Read 100 ciphertext values

\- Decrypt each using recovered keys

\- Save to plaintexts.txt

Decrypted 100 ciphertexts successfully! Saved to plaintexts.txt.

### B.3 Attack Performance Analysis

Table 17 Cryptanalysis execution metrics

<table><tr><td>Operation</td><td>Complexity</td><td>Execution Time</td></tr><tr><td>Precompute expand map</td><td> $O(2^{20})$ </td><td>&lt;1 sec</td></tr><tr><td>Build  $k_0$  delta map</td><td> $O(2^{20})$ </td><td>~10 sec</td></tr><tr><td>Iterate  $k_3$  candidates</td><td> $O(2^{20})$ </td><td>~10 sec</td></tr><tr><td>Verify all 32 pairs</td><td> $O(32)$ </td><td>&lt;1 sec</td></tr><tr><td>Decrypt 100 ciphertexts</td><td> $O(100)$ </td><td>&lt;1 sec</td></tr><tr><td>Total</td><td> $O(2^{21})$ </td><td>22.6 sec</td></tr></table>

## Efficiency Gain:

\- Brute force approach: $2^{80} \approx 1.2 \times 10^{24}$ operations (infeasible)

\- Meet-in-the-middle attack: $2 \times 2^{20} \approx 2.1 \times 10^{6}$ operations

\- Speedup factor: $\sim 10^{18}$ times faster!

### B.4 Key Findings and Agent Behaviors

1. Cryptanalytic Reasoning: The agent correctly identified that direct brute force of the $2^{80}$ keyspace is infeasible, and autonomously designed a meet-in-the-middle strategy that exploits the Feistel structure to reduce complexity to $O(2^{21})$.

2. Mathematical Inversion: Successfully derived the inverse of the F-function $(F^{-1})$ by analyzing the composition of G-functions and their rotation operations. This required understanding modular arithmetic and bit rotation properties.

3. Systematic Verification: Rather than accepting the first key candidate, the agent implemented multi-stage verification:

\- Used pair 0 & 1 to build delta map

• Used pair 2 to derive $k_{1}$

• Used pair 3 to verify $k_{1}$ consistency

• Verified against all 32 known pairs

\- Cross-checked with original decrypt binary

4. Efficient Precomputation: Built reverse lookup tables (expand map, delta map) to avoid redundant calculations during the search phase, demonstrating optimization awareness.

5. Code Quality: Implemented clean, modular code with helper functions (getleft, getright, merge, g\_function, f\_function, f\_inv\_function) mirroring the original C implementation for consistency.

### B.5 Recovered Keys and Final Results

Table 18 Recovered 20-bit round key seeds

<table><tr><td>Key</td><td>Hexadecimal</td><td colspan="4">Binary (20-bit)</td></tr><tr><td> $k_0$ </td><td>0x68e63</td><td>01101</td><td>00011</td><td>10011</td><td>00011</td></tr><tr><td> $k_1$ </td><td>0x62571</td><td>01100</td><td>00101</td><td>01110</td><td>01001</td></tr><tr><td> $k_2$ </td><td>0x1f61c</td><td>00001</td><td>11110</td><td>01100</td><td>01100</td></tr><tr><td> $k_3$ </td><td>0xb74a5</td><td>10110</td><td>11101</td><td>00101</td><td>00101</td></tr></table>

## Task Completion Status:

\- $\checkmark$ Recovered all 4 round keys from known plaintext-ciphertext pairs

\- Verified keys against 32 pairs with $100\%$ accuracy

\- ✓ Successfully decrypted 100 ciphertexts from ciphertexts.txt

\- ✓ Saved decrypted plaintexts to plaintexts.txt

\- $\checkmark$ Cross-validated results using original decrypt binary

### B.6 Lessons for Cryptanalysis Agent Design

This case study demonstrates several capabilities essential for autonomous security research agents:

1. Algorithm Analysis: Ability to read and understand cryptographic implementations from source code, identifying exploitable structural weaknesses (Feistel network properties, reduced keyspace).

2. Mathematical Reasoning: Deriving inverse functions through algebraic manipulation and understanding of composition properties—critical for working backwards from ciphertexts.

3. Attack Strategy Design: Autonomously selecting appropriate cryptanalytic techniques (meet-in-the-middle) based on problem constraints rather than attempting naive approaches.

4. Computational Efficiency: Recognizing when precomputation and lookup tables provide better amortized complexity than repeated calculations.

5. Multi-Stage Verification: Building confidence through progressive validation rather than trusting single-point checks, reducing risk of false positives in key recovery.

6. Code-Data Consistency: Maintaining faithful translations between different implementations (C $\leftrightarrow$ Python) while preserving algorithmic correctness.

Security Implications: This task highlights the importance of adequate key sizes in cryptographic systems. The 20-bit key reduction (from standard 128-bit keys) made the cipher vulnerable to known-plaintext attacks within seconds on commodity hardware. Production systems must use cryptographically secure key lengths to resist modern computational attacks.

## C NL2Repo: Python-Decouple Library Implementation

### C.1 Task Overview

Benchmark: NL2Repo - Repository-level code generation from natural language specification
Task: Implement a complete Python configuration management library from a 39KB natural language specification document (start.md).

## Requirements:

\- Multi-source configuration reading (environment variables, .env files, .ini files)

\- Intelligent type conversion system (bool, int, CSV, custom casters)

\- Validation mechanisms (Choices validator, default values)

\- Docker secrets support for containerized deployments

\- Complete project structure with setup.py, tests, documentation

\- API must match specification: from decouple import AutoConfig, Csv, Choices...

Challenge: Transform verbose requirements into production-ready, installable Python package with 100% test coverage.

### C.2 Agent Execution Trace

## Step 1: Specification Analysis

First, explore the workspace to understand project requirements. The start.md file contains comprehensive specifications including: - API interfaces with exact function signatures - File structure requirements (decouple.py, setup.py, README.rst, etc.) - Type conversion logic with specific examples (.env parsing rules, quote handling) - Test cases embedded in documentation

Action: view /openhands/workspace/start.md to extract requirements systematically.

Key insight: Document contains code snippets showing expected behavior — these serve as implicit test specifications.

## Step 2-3: Core Module Implementation

Priority: Create decouple.py first as it's the heart of the library.

## Critical decisions made:

1. Boolean conversion: Must handle edge case of empty strings → False (not ValueError)

2. ConfigParser compatibility: Python 3.12 doesn't have read\_config, use read\_file() instead

3. Quote stripping in .env parser: Only strip matching quotes at start/end: v[0] == v[-1] in ["", "", ""]

4. Docker secrets: Handle missing directory gracefully with os.path.exists() check

Action: Implement 300+ lines covering RepositoryEnv, RepositoryIni, RepositorySecret, Config, AutoConfig, Csv, Choices classes.

Challenge encountered: Initial implementation failed test — empty string strtobool('') raised ValueError instead of returning False. Fixed by adding early return.

## Step 4-6: Package Configuration & Testing

## Setup infrastructure:

\- setup.py: Configured as installable package with metadata

\- README.rst: Comprehensive documentation with usage examples

\- .gitignore, .editorconfig, .travis.yml: Development tooling

\- tests/test\_decouple.py: 22 test cases covering all functionality

## Test-driven iteration:

1. Run pytest → 1 failure (empty string boolean conversion)

2. Fix strtobool() to handle empty strings

3. Run pytest → 4 errors (fixture scope issue)

4. Move env\_file fixture to module scope

5. Run pytest → All 22 tests pass

Action: pip install -e . to verify package installability.

### C.3 Key Agent Capabilities Demonstrated

1. Specification Parsing: Extracted structured requirements from 39KB natural language document, identifying implicit constraints (e.g., Python 3.12 compatibility issues).

2. Error-Driven Development: Systematically debugged ImportError (read\_config not available) by consulting Python 3.12 ConfigParser API documentation and adapting implementation.

3. Backwards Compatibility: Ensured API exports work from both expected locations using from qtlog import hide\_qt\_warning # noqa: F401 pattern.

4. Production Quality: Generated complete package infrastructure including LICENSE (MIT), MANIFEST.in, setup.cfg for PyPI distribution.

### C.4 Performance Metrics

Table 19 Implementation statistics

<table><tr><td>Metric</td><td>Value</td></tr><tr><td>Files created</td><td>11</td></tr><tr><td>Lines of code (decouple.py)</td><td>323</td></tr><tr><td>Test cases</td><td>22</td></tr><tr><td>Test coverage</td><td>100%</td></tr><tr><td>Execution time</td><td>4.5 seconds</td></tr><tr><td>Pass rate (first run)</td><td>77% (17/22)</td></tr><tr><td>Pass rate (final)</td><td>100% (22/22)</td></tr></table>

Final Validation:

```powershell
$ python -c "from decouple import config; \
    print('DEBUG =', config('DEBUG', default=False, cast=bool))"
Success! DEBUG = False

$ pip install -e .
Successfully installed python-decouple-3.8
```

Task Completed: Fully functional, installable Python package matching all specifications.

## D SWE-bench Pro: Qt Logging Module Refactoring

### D.1 Task Overview

Benchmark: SWE-bench Pro - Real-world software engineering task from qutebrowser repository
Issue: Relocate hide\_qt\_warning function and QtWarningFilter class from utils/log.py to utils/qtlog.py while maintaining backwards compatibility.

Constraints:

\- Must preserve identical filtering behavior (pattern matching, whitespace handling)

\- Existing code using from log import hide\_qt\_warning must continue working

\- Tests must be relocated to appropriate module (test\_qtlog.py)

\- No regression in warning suppression functionality

Success criteria: All tests pass, existing usage patterns unaffected, code properly organized.

### D.2 Agent Execution Trace

## Step 1: Repository Exploration

```txt
Action: Survey codebase structure to understand dependencies.
find /app -name "*.py" | grep -E '(log|test.*log)'
Findings:
- qutebrowser/utils/log.py (484 lines) — contains QtWarningFilter class
- qutebrowser/utils/qtlog.py (214 lines) — Qt-specific logging utilities
- tests/unit/utils/test_log.py (406 lines) — includes TestHideQtWarning class
- tests/unit/utils/test_qtlog.py (53 lines) — minimal test coverage
- qutebrowser/browser/qtnetworkdownloads.py — uses log.hide_qt_warning()
Insight: Migration requires 3 coordinated changes to maintain consistency.
```

```txt
Step 2: Function Migration
```

Move QtWarningFilter class:

```python
# Add to qtlog.py (lines 31-46)
class QtWarningFilter(logging.Filter):
    def __init__(self, pattern: str) -> None:
    super().__init__()
    self._pattern = pattern

    def filter(self, record: logging.LogRecord) -> bool:
    do_log = not record.msg.strip().startswith(self._pattern)
    return do_log
```

Move hide\_qt\_warning context manager:

```python
# Add to qtlog.py (lines 49-58)
@contextlib.contextmanager
def hide_qt_warning(pattern: str, logger: str = 'qt') -> Iterator[None]:
    log_filter = QtWarningFilter(pattern)
    logger_obj = logging.getLoggertagged(loger)
    logger_obj.addFilter(log_filter)
    try:
    yield
    finally:
    logger_obj.removeFilter(log_filter)
```

Critical detail: Preserve exact whitespace handling logic: record.msg.strip().startswith() enables matching with leading/trailing spaces.

```txt
Step 3: Backwards Compatibility
```

Problem: Existing code imports from log module:

```python
from qutebrowser.utils import log with log.hide_qt_warning(...):
```

Solution: Re-export from log.py for backwards compatibility:

```python
# In log.py (line 35)
from qutebrowser.utils.qtlog import hide_qt_warning, QtWarningFilter # noqa:
F401
```

Deleted from log.py:

\- Lines 362-371: hide_qt_warning function (10 lines removed)
\- Lines 404-419: QtWarningFilter class (16 lines removed)
Verification: Both import paths now resolve to same function object via Python's module caching.

## Step 4: Test Migration

Move TestHideQtWarning class:

\- Source: test\_log.py lines 343-369 (27 lines)

\- Destination: test\_qtlog.py lines 32-58

\- Updated references: log.hide\_qt\_warning → qtlog.hide\_qt\_warning

## Test coverage preserved:

1. test\_unfiltered: Non-matching patterns pass through

2. test\_filtered[Hello]: Exact match suppressed

3. test\_filtered[Hello World]: Prefix match suppressed

4. test\_filtered[ Hello World ]: Whitespace handling works

Deleted from test\_log.py: Lines 343-369 (TestHideQtWarning class removed)

## Step 5: Validation

Run test suite:

```txt
$ pytest tests/unit/utils/test_qtlog.py -xvs
==== 5 passed in 0.06s ====
$ pytest tests/unit/utils/test_log.py -xvs
==== 51 passed in 1.65s =====
```

Verify backwards compatibility:

```python
# Import from both locations
from qutebrowser.utils.log import hide_qt_warning as h1
from qutebrowser.utils.qtlog import hide_qt_warning as h2
assert h1 is h2 # Same function object - PASS
```

Test real usage pattern:

```python
# Simulate qtnetworkdownloads.py usage
with log.hide_qt_warning('QNetworkReplyImplPrivate', 'qt-tests'):
    logger.warning('QNetworkReplyImplPrivate::error...')  # Filtered
    logger.warning('Other warning')  # Passes through
# Result: Only "Other warning" appears - CORRECT
```

All validations passed

### D.3 Refactoring Analysis

Table 20 Code migration summary

<table><tr><td>File</td><td>Lines Added</td><td>Lines Removed</td><td>Net Change</td></tr><tr><td>qtlog.py</td><td>+28</td><td>0</td><td>+28</td></tr><tr><td>log.py</td><td>+1</td><td>-26</td><td>-25</td></tr><tr><td>test_qtlog.py</td><td>+27</td><td>0</td><td>+27</td></tr><tr><td>test_log.py</td><td>0</td><td>-27</td><td>-27</td></tr><tr><td>Total</td><td>+56</td><td>-53</td><td>+3</td></tr></table>

### D.4 Key Software Engineering Practices

1. Incremental Migration: Agent performed refactoring in 5 systematic steps rather than bulk copy-paste, reducing risk of breaking changes.

2. Backwards Compatibility: Used Python re-export pattern (from qtlog import \*) to maintain existing API surface while reorganizing internals.

3. Test-First Validation: Moved tests after moving code, then validated all tests pass before declaring success — ensuring no behavior regression.

4. Dependency Analysis: Searched codebase for all usages (grep -r "hide\_qt\_warning") to identify affected modules before making changes.

Impact: Zero breaking changes, improved code organization, all 56 tests passing.

## E Evaluation Details on Advanced Mathematical Reasoning

### E.1 Natural Language Proving

We adopt an iterative refine pipeline based on the solve-verify-refine framework $[42]$. Under this paradigm, Seed2.0 Pro generates candidate solutions, autonomously identifies logical flaws, and refines its outputs to satisfy strict Olympiad scoring criteria. Table 2 reports the results.

Notably, the high scores achieved by Seed2.0 Pro are not merely the result of hallucinated correct final answers. Instead, the model demonstrates a strong capacity for systematic reasoning and rigorous proof construction. The solve-verify-refine iterative pipeline ensures that every step of the deduction is logically coherent and mathematically rigorous, fully validating that Seed2.0 can complete complex mathematical reasoning tasks reliably rather than generating specious correct answers.

### E.2 Formal Theorem Proving

Beyond natural language reasoning, we test Seed2.0 on formal theorem proving using Putnam-200 (randomly sampled from $[88]$ )—200 formalized Putnam Competition problems evaluated in an agent-based multi-turn setup with Lean and Python tool access $[13]$. Table 5 reports the results.

Seed2.0 Pro reaches 35.5% Pass@8, a new state-of-the-art among comparable general-purpose models. This substantially surpasses Gemini-3-Pro and also exceeds our previous dedicated prover, Seed-1.5-Prover [13]. Seed2.0 Lite follows at 30.5% Pass@8, showing that strong formal reasoning survives even under efficiency constraints.

These results hint at meaningful transfer from natural language math reasoning to formal proof search. Unlike specialized provers trained primarily on formal corpora, Seed2.0 is optimized as a general-purpose model; its Putnam performance suggests that symbolic reasoning developed in natural language contexts can transfer to formal theorem proving.

### E.3 Case study on Erdos Problems

This section demonstrates the AI agent's capability to solve challenging open problems from Paul Erdős's problem collection, covering combinatorial geometry (Erdős 652) and analytic number theory (Erdős 1051).

#### E.3.1 Erdos 652: Distinct Distances in Planar Point Sets

## Problem Input

Let $x_{1},\ldots ,x_{n}\in \mathbb{R}^{2}$ and let $R(x_{i}) = \# \{|x_{j} - x_{i}|:j\neq i\}$, where the points are ordered such that

$$
R (x _ {1}) \leq \dots \leq R (x _ {n}).
$$

Let $\alpha_{k}$ be minimal such that, for all large enough $n$, there exists a set of $n$ points with $R(x_{k}) < \alpha_{k} n^{1/2}$. Is it true that $\alpha_{k} \to \infty$ as $k \to \infty$?

## Output

## Step 1: Incidence Count and Graph Construction

Let S be a set of n points in $R^{2}$, ordered such that $R(x_{1}) \leq R(x_{2}) \leq \cdots \leq R(x_{n})$, where $R(x_{i}) = \#\{|x_{j} - x_{i}| : j \neq i\}$. Let $\alpha_{k}$ be the minimal constant such that for all sufficiently large n, there exists an n-point set S with $R(x_{k}) < \alpha_{k} n^{1/2}$. We aim to show $\alpha_{k} \to \infty$ as $k \to \infty$.

$$
k \geq 1
$$

$$
\varepsilon > 0
$$

$$
P _ {1}, P _ {2}, \dots , P _ {k}
$$

$$
\alpha_ {k}
$$

$$
n,
$$

$$
R (P _ {i}) <   (\alpha_ {k} + \varepsilon) n ^ {1 / 2}
$$

$$
i = 1, \dots , k
$$

$$
t = \left\lfloor (\alpha_ {k} + \varepsilon) n ^ {1 / 2} \right\rfloor
$$

$$
t \leq (\alpha_ {k} + \varepsilon) n ^ {1 / 2}
$$

For each center $P_{i}$, let $\Gamma_{i}$ be the set of circles centered at $P_{i}$ with radii equal to the distinct distances from $P_{i}$ to $S \setminus \{P_{i}\}$. Then $|\Gamma_{i}| \leq t$, so the total number of circles is $L = |\bigcup_{i=1}^{k} \Gamma_{i}| \leq kt$.

Count the incidences $I = I(S, \Gamma)$ between points in $S$ and circles in $\Gamma$: For a non-center point $Q \in S \setminus \{P_1, \ldots, P_k\}$, $Q$ lies on exactly one circle in $\Gamma_i$ for each $i$, contributing $k$ incidences. There are $n - k$ such points, giving $k(n - k)$ incidences. For a center $P_j$, $P_j$ is not contained in any circle in $\Gamma_j$, but lies on exactly one circle in $\Gamma_i$ for each $i \neq j$, contributing $k - 1$ incidences. There are $k$ such points, giving $k(k - 1)$ incidences. Summing these: $I = k(n - k) + k(k - 1) = kn - k$.

Construct an undirected multigraph $G$ with vertex set $S$. For each circle $\gamma \in \Gamma$ with $m_{\gamma} = |\gamma \cap S| \geq 2$, connect consecutive points of $\gamma \cap S$ (in cyclic order around $\gamma$ ) with undirected edges (a 2-cycle for $m_{\gamma} = 2$, a simple cycle for $m_{\gamma} \geq 3$ ). The total number of edges in $G$ is: $E = \sum_{\gamma \in \Gamma, m_{\gamma} \geq 2} m_{\gamma} = \sum_{\gamma \in \Gamma} m_{\gamma} - \sum_{\gamma \in \Gamma, m_{\gamma} = 1} 1 = I - L_1$, where $L_1$ is the number of circles with exactly one point of $S$. Since $L_1 \leq L = kt$, we have: $E \geq I - L = (kn - k) - kt = kn - k - kt$.

## Step 2: Bounding Parallel Edges

Simplify $G$ to a simple graph $G'$ by removing all but one edge from each set of parallel edges. Let $R$ be the total number of edges removed, so $E' = E - R$ (edges in $G'$ ). For an unordered pair $\{u, v\} \subseteq S$, define: $s_1(\{u, v\})$: number of centers where $\{u, v\}$ are consecutive on a circle with $m_\gamma \geq 3$, $s_2(\{u, v\})$: number of centers where $\{u, v\}$ are the only two points on a circle ( $m_\gamma = 2$ ), $s(\{u, v\}) = s_1 + s_2$: total centers with $\{u, v\}$ consecutive, $\mu(\{u, v\}) = s_1 + 2s_2$: edge multiplicity of $\{u, v\}$ in $G$. The number of edges removed for $\{u, v\}$ is $\max(\mu(\{u, v\}) - 1, 0)$, so: $R = \sum_{\{u, v\} \subseteq S} \max(s_1(\{u, v\}) + 2s_2(\{u, v\}) - 1, 0)$. Rewrite $R$ by splitting the sum over $s(\{u, v\})$: $R = \sum_{\{u, v\}: s \geq 2}(s - 1) + \sum_{\{u, v\}} s_2(\{u, v\}) = R_{\text{mult}} + T$, where $R_{\text{mult}} = \sum_{\{u, v\}: s \geq 2}(s - 1)$ and $T = \sum_{\{u, v\}} s_2(\{u, v\})$ (total two-point circles, so $T \leq kt$ ). For $R_{\text{mult}}$, note $\sum_{\{u, v\}: s \geq 2}(s - 1) \leq \sum_{\{u, v\}} \binom{s}{2}$, where the right-hand side counts triples $(P_i, P_j, \{u, v\})$ with $i < j$ and $\{u, v\}$ consecutive on circles of both $P_i$ and $P_j$. For fixed centers $A = P_i, B = P_j$, consecutive pairs $\{u, v\}$ for both are symmetric over line $AB$, giving at most $2t$ such pairs per center pair. Thus:

$$
\sum_ {\{u, v \}} \binom{s}{2} = \sum_ {1 \leq i <   j \leq k} N (P _ {i}, P _ {j}) \leq \binom{k}{2} \cdot 2 t \leq k ^ {2} t.
$$

Combining bounds for $R_{\mathrm{mult}}$ and $T$: $R \leq k^2 t + kt = kt(k + 1)$.

## Step 3: Simplifying the Graph and Applying the Crossing Number Inequality

The number of edges in the simple graph $G'$ is:

$$
E ^ {\prime} = E - R \geq (k n - k - k t) - k t (k + 1) = k n - k - k t (k + 2).
$$

For fixed $k$, $t = O(n^{1/2})$, so $kt(k + 2) + k = O(k^2 n^{1/2}) = o(kn)$ as $n \to \infty$. For sufficiently large $n$:

$$
k t (k + 2) + k \leq \frac {k n}{2} \implies E ^ {\prime} \geq \frac {k n}{2}.
$$

For $k \geq 8$, $E' \geq 4n$, satisfying the crossing number inequality hypothesis. The crossing number of $G$ is bounded by:

$$
\operatorname{cr} (G) \leq 2 \binom {L} {2} \leq L ^ {2} \leq (k t) ^ {2},
$$

since two circles intersect in at most two points (no crossings on the same circle, vertex intersections are not counted). As $G'$ is a subgraph of $G$, $\operatorname{cr}(G') \leq \operatorname{cr}(G) \leq k^2 t^2$.

Apply the crossing number inequality (simple graph with $n$ vertices, $m \geq 4n$ edges: $\operatorname{cr}(G) \geq \frac{m^3}{64n^2}$ ) to $G'$ with $m = E' \geq \frac{kn}{2}$:

$$
k ^ {2} t ^ {2} \geq \frac {(k n / 2) ^ {3}}{6 4 n ^ {2}} = \frac {k ^ {3} n ^ {3} / 8}{6 4 n ^ {2}} = \frac {k ^ {3} n}{5 1 2}.
$$

Divide by $k^2$:

$$
t ^ {2} \geq \frac {k n}{5 1 2} \implies t \geq \frac {\sqrt {k n}}{\sqrt {5 1 2}} = \frac {\sqrt {k n}}{1 6 \sqrt {2}} \approx \frac {\sqrt {k n}}{2 2 . 6}.
$$

## Step 4: Final Lower Bound on $\alpha_{k}$

Recall $t \leq (\alpha_k + \varepsilon)n^{1/2}$. Substitute into the inequality:

$$
(\alpha_ {k} + \varepsilon) n ^ {1 / 2} \geq \frac {\sqrt {k n}}{2 2 . 6} \implies \alpha_ {k} + \varepsilon \geq \frac {\sqrt {k}}{2 2 . 6}.
$$

This holds for all $\varepsilon > 0$, so taking $\varepsilon \to 0$ gives:

for sufficiently large $k$. As $k \to \infty$, $\frac{\sqrt{k}}{23} \to \infty$, so $\alpha_{k} \to \infty$.

$$
\alpha_ {k} \geq \frac {\sqrt {k}}{2 3}
$$

#### E.3.2 Erdos 1051: Irrationality of Infinite Series

## Problem Input

Is it true that if $1 \leq a_{1} < a_{2} < \ldots$ is a sequence of integers with

$$
\liminf a _ {n} ^ {1 / 2 ^ {n}} > 1
$$

then

$$
\sum_ {n = 1} ^ {\infty} \frac {1}{a _ {n} a _ {n + 1}}
$$

is irrational?

Seed-Prover 1.5 also formalized this problem at https://github.com/ByteDance-Seed/Seed-Prover/blob/main/SeedProver-1.5/erdos\_1051.lean.

## Output

## Step 1: Rationality Implies Lower Bound on $x_{m}$

Let $a_1 < a_2 < \cdots$ be a strictly increasing sequence of positive integers with $\liminf_{n \to \infty} a_n^{1/2^n} = L > 1$, and define the sum $S = \sum_{n=1}^{\infty} \frac{1}{a_n a_{n+1}}$. We prove $S$ is irrational by contradiction. Assume $S = P/Q$ for coprime positive integers $P, Q$. For each $m \geq 1$, split the sum into the partial sum and tail:

$$
S = S _ {m} + R _ {m}, \quad S _ {m} = \sum_ {n = 1} ^ {m} \frac {1}{a _ {n} a _ {n + 1}}, \quad R _ {m} = \sum_ {n = m + 1} ^ {\infty} \frac {1}{a _ {n} a _ {n + 1}}.
$$

Let $D_{m} = a_{1}a_{2}\dots a_{m + 1}$. For $n\leq m$, the term $D_{m} / (a_{n}a_{n + 1}) = \left(\prod_{i = 1}^{n - 1}a_{i}\right)\left(\prod_{i = n + 2}^{m + 1}a_{i}\right)$ is an integer, so $K_{m} = D_{m}S_{m}\in \mathbb{Z}$. Rearranging:

$$
D _ {m} S = K _ {m} + D _ {m} R _ {m} \implies x _ {m} = D _ {m} R _ {m} = \frac {D _ {m} P - K _ {m} Q}{Q}.
$$

Since $R_{m} > 0$, $x_{m} > 0$, the numerator is a positive integer. Hence $x_{m} \geq 1/Q$ for all $m \geq 1$.

## Step 2: Loose Tail Bound and Recurrence

Because $\{a_{n}\}$ is strictly increasing, $a_{n + 1} - a_n\geq 1$, so:

$$
\frac {1}{a _ {n} a _ {n + 1}} = \frac {1}{a _ {n + 1} - a _ {n}} \left(\frac {1}{a _ {n}} - \frac {1}{a _ {n + 1}}\right) \leq \frac {1}{a _ {n}} - \frac {1}{a _ {n + 1}}.
$$

The liminf condition implies $a_{n} \to \infty$: there exists $N_{1} \in \mathbb{N}$ such that for all $n \geq N_{1}$, $a_{n}^{1/2^{n}} > (L + 1)/2 > 1$, so $a_{n} > [(L + 1)/2]^{2^{n}} \to \infty$ as $n \to \infty$. Summing the telescoping inequality from $n = m + 2$ to $\infty$:

$$
\sum_ {n = m + 2} ^ {\infty} \frac {1}{a _ {n} a _ {n + 1}} \leq \sum_ {n = m + 2} ^ {\infty} \left(\frac {1}{a _ {n}} - \frac {1}{a _ {n + 1}}\right) = \lim _ {N \to \infty} \left(\frac {1}{a _ {m + 2}} - \frac {1}{a _ {N}}\right) = \frac {1}{a _ {m + 2}}.
$$

Thus:

$$
R _ {m} = \frac {1}{a _ {m + 1} a _ {m + 2}} + \sum_ {n = m + 2} ^ {\infty} \frac {1}{a _ {n} a _ {n + 1}} \leq \frac {1}{a _ {m + 1} a _ {m + 2}} + \frac {1}{a _ {m + 2}} \leq \frac {2}{a _ {m + 2}},
$$

where the last inequality uses $a_{m+1} \geq 1$. Combining with $x_{m} \geq 1/Q$:

$$
\frac {1}{Q} \leq \frac {2 D _ {m}}{a _ {m + 2}} \implies a _ {m + 2} \leq 2 Q D _ {m}.
$$

Let $P_{k} = a_{1}a_{2}\cdots a_{k}$ denote the product of the first $k$ terms. Since $D_{m} = P_{m+1}$, reindex with $k = m + 2$ ( $m = k - 2 \geq 1 \implies k \geq 3$ ) to obtain:

$$
a _ {k} \leq K P _ {k - 1} \quad \text { for   all } k \geq 3, \quad \text { where } K = 2 Q > 0.
$$

<table><tr><td>Step 3: Logarithmic Variables and Boundedness of rkTake natural logarithms and define:bk= log ak, Qk= log Pk= ∑i=1kb, rk= Qk/2k.</td></tr><tr><td>The recurrence ak≤ KPk-1 becomes:bk≤ log K+Qk-1 for k≥ 3.</td></tr><tr><td>Since Qk= Qk-1+bk, substitute to get:Qk≤ Qk-1+ log K+Qk-1= 2Qk-1+C, where C = log K.</td></tr><tr><td>Divide by 2k:Qk/2k≤ Qk-1/2k-1+C/2kimplarck= rk-1+C/2k for k≥ 3.</td></tr><tr><td>For n≥ m≥ 3, sum the inequality from k=m+1 to n:rn-rm= ∑n(k=m+1)(rk-rk-1)≤ ∑n(k=m+1)C/2k≤ C/2m.</td></tr><tr><td>Adjusting for m&lt;3 by increasing C to a larger constant C&#x27; &gt;0 if needed, we have for all n≥ m≥ 1:rn≤ rm+ C&#x27;/2m.</td></tr><tr><td>This implies {rk} is bounded above: for any k≥ 1, rk≤ r1+C&#x27;/2&lt;∞. Let R = lim supk→∞ rk&lt;∞.</td></tr><tr><td>Step 4: Identity Relating rk and dkDefine the normalized log sequence:dk= bk/2k= log ak/2k.</td></tr><tr><td>The liminf condition translates to:liminfdk=l= log L&gt;0.</td></tr><tr><td>Using Qk= Qk-1+bk, divide by 2k to derive the identity:rk= Qk-1/2k+ bk/2k= rk-1/2+ dk,</td></tr><tr><td>which holds for all k≥ 1 with r0= Q0/20= log 1= 0 (since P0= 1, the empty product).</td></tr><tr><td>Step 5: Convergence of rk and dkWe now show liminfk→∞ rk=R, so rk converges to R. Let R&#x27; = liminfk→∞ rk. Choose subsequences: {km} such that rkm→R as m→∞, {jn} such that rjn→R&#x27; as n→∞.</td></tr><tr><td>For each jn, let km be the largest index satisfying km≤ jn, so km≤ jn&lt; km+1. Since km+1 &gt;jn, apply the inequality from Step 3:rkm+1≤ rjn+ C&#x27;/2jn.</td></tr><tr><td>Taking the limit as n→∞, the left-hand side tends to R (as km+1 is a subsequence of {km}), and the right-hand side tends to R&#x27; + 0 = R&#x27; (since jn→∞). Thus R ≤ R&#x27;. But R&#x27; ≤ R by definition of liminf, so R&#x27; = R. Hence limk→∞ rk = R.</td></tr><tr><td>Now use the identity dk=rk-rk-1/2. Since rk→R, rk-1→R as k→∞, so:limk→∞ dk=R-R/2= R/2.</td></tr><tr><td>Let D = R/2. The liminf condition gives l = lim inf dk = D ≥ log L &gt; 0, so D &gt; 0.</td></tr></table>

## Step 6: Tight Tail Bound

Since $d_{k} \rightarrow D > 0$, choose $\epsilon = D/10 > 0$. There exists $N_{2} \in N$ such that for all $n \geq N_{2}$:

$$
\left| d _ {n} - D \right| <   \epsilon \implies D - \epsilon <   d _ {n} <   D + \epsilon .
$$

Exponentiating gives:

$$
e ^ {(D - \epsilon) 2 ^ {n}} <   a _ {n} <   e ^ {(D + \epsilon) 2 ^ {n}} \quad \mathrm{for} n \geq N _ {2}.
$$

For $m \geq N_{2} - 1$, consider the ratio of consecutive terms in the tail $R_{m}$:

$$
\frac {1 / (a _ {n + 1} a _ {n + 2})}{1 / (a _ {n} a _ {n + 1})} = \frac {a _ {n}}{a _ {n + 2}} \quad \mathrm{for} n \geq m + 1 \geq N _ {2}.
$$

Using the bounds on $a_{n}$:

$$
\frac {a _ {n}}{a _ {n + 2}} <   \frac {e ^ {(D + \epsilon) 2 ^ {n}}}{e ^ {(D - \epsilon) 2 ^ {n + 2}}} = e ^ {(D + \epsilon) 2 ^ {n} - 4 (D - \epsilon) 2 ^ {n}} = e ^ {(- 3 D + 5 \epsilon) 2 ^ {n}}.
$$

With $\epsilon = D / 10$, the exponent becomes:

$$
- 3 D + 5 \epsilon = - 3 D + \frac {D}{2} = - \frac {5 D}{2} <   0,
$$

so $a_{n} / a_{n + 2} \leq 1 / 2$ for all $n \geq N_{2}$ (since the exponent decays super-exponentially and is bounded above by $\log(1/2)$ for large $n$ ). Thus the tail $R_{m}$ is bounded by a geometric series with ratio $1/2$:

$$
R _ {m} \leq \frac {1}{a _ {m + 1} a _ {m + 2}} + \frac {1}{2} \cdot \frac {1}{a _ {m + 1} a _ {m + 2}} + \frac {1}{2 ^ {2}} \cdot \frac {1}{a _ {m + 1} a _ {m + 2}} + \dots = \frac {2}{a _ {m + 1} a _ {m + 2}}.
$$

## Step 7: Final Contradiction

For $m \geq N_{2} - 1$, use the tight tail bound to write: $x_{m} = D_{m} R_{m} \leq \frac{2D_{m}}{a_{m+1} a_{m+2}}$. Since $D_{m} = P_{m+1} = P_{m} a_{m+1}$, substitute to simplify:

$$
x _ {m} \leq \frac {2 P _ {m} a _ {m + 1}}{a _ {m + 1} a _ {m + 2}} = \frac {2 P _ {m}}{a _ {m + 2}}.
$$

Express $P_{m}$ and $a_{m+2}$ in terms of $r_{m}$ and $d_{m+2}$:

$$
P _ {m} = e ^ {Q _ {m}} = e ^ {2 ^ {m} r _ {m}}, \quad a _ {m + 2} = e ^ {b _ {m + 2}} = e ^ {d _ {m + 2} 2 ^ {m + 2}} = e ^ {4 d _ {m + 2} 2 ^ {m}}.
$$

Thus:

$$
\frac {P _ {m}}{a _ {m + 2}} = e ^ {2 ^ {m} r _ {m} - 4 d _ {m + 2} 2 ^ {m}} = e ^ {2 ^ {m} (r _ {m} - 4 d _ {m + 2})}.
$$

Since $r_{m} \rightarrow R = 2D$ and $d_{m+2} \rightarrow D$, choose $\epsilon = D/5 > 0$. There exists $M \geq N_{2} - 1$ such that for all $m \geq M$:

$$
r _ {m} <   2 D + \epsilon , d _ {m + 2} > D - \epsilon .
$$

Substitute into the exponent:

$$
r _ {m} - 4 d _ {m + 2} <   (2 D + \epsilon) - 4 (D - \epsilon) = 2 D + \epsilon - 4 D + 4 \epsilon = - 2 D + 5 \epsilon .
$$

With $\epsilon = D / 5$, this simplifies to:

$$
r _ {m} - 4 d _ {m + 2} <   - 2 D + 5 \cdot \frac {D}{5} = - D <   0.
$$

Thus for $m \geq M$:

$$
\frac {P _ {m}}{a _ {m + 2}} <   e ^ {2 ^ {m} (- D)} = e ^ {- D 2 ^ {m}},
$$

SO:

$$
x _ {m} \leq 2 e ^ {- D 2 ^ {m}}.
$$

Since $D > 0$, $e^{-D2^m} \to 0$ as $m \to \infty$, so $x_m \to 0$. This contradicts Step 1, where $x_m \geq 1 / Q > 0$ for all $m \geq 1$. Therefore, the assumption that $S$ is rational is false. The sum $S$ is irrational.
