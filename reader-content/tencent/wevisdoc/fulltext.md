---
id: tencent:wevisdoc
title: WeVisDoc: From Coverage to Capability for Robust End-to-End Document Parsing
source_url: https://arxiv.org/abs/2609.20423v1
source_sha256: 9b3cf6c80d20ba93f3d94d14426511dfa1d9b196944110687e7e57a98725badc
arxiv_id: 2609.20423
arxiv_version: v1
arxiv_eprint_sha256: 0e1e6ed9f9d50cb9736ff0caa65d624022dc7a550cbad4d1a62d12c1cc638349
arxiv_main_tex: main.tex
---
# WeVisDoc: From Coverage to Capability for Robust End-to-End Document Parsing

Hao Yu<sup>\*</sup>, Kang Liu<sup>\*</sup>, Linnan Zhao<sup>\*</sup>, Jiabo Zhan<sup>\*</sup>, Chong Sun<sup>$\dagger$</sup>, Chen Li<sup>$\ddagger$</sup>, Jing LYU

![](images/71f99d583ff39a96.webp)

Figure 1: **WeVisDoc-4B leads the compared end-to-end parsers across all four reported settings.** Bars show scores on OmniDocBench v1.6 and the three PureDocBench robustness tracks; WeVisDoc-2B delivers top-tier end-to-end performance at half the parameter count.

# 1 Introduction

Document parsing maps a document image to structured text while preserving textual content, element types, structural organization, and reading order. Modern parsers either decode an entire page directly \[20, 3\] or combine global layout understanding with regional recognition \[12, 37\]. Despite rapid architectural progress, reliable parsing remains challenging because documents vary simultaneously in language, layout, content density, element composition, and acquisition condition. These variations produce distinct failure modes that extend beyond character recognition. Benchmarks such as OmniDocBench \[39\] and PureDocBench \[27\] evaluate complementary aspects of this variation and underscore the importance of training-data composition alongside parser architecture.

Recent work has therefore devoted substantial effort to improving document training data. Large-scale curation, annotation repair, and controllable synthesis broaden linguistic and structural diversity \[53, 51, 23, 19\]. Degradation pipelines expand appearance variation for training \[16\], while source-aligned acquisition tracks measure robustness under such variation \[27\]. Model-aware strategies in document parsing and language-model pretraining use output divergence, proxy mixture search, or representation-space diagnostics to prioritize training data or optimize data mixtures \[5, 7, 61\]. A central challenge for refinement is to distinguish weaknesses that reflect missing data support from those associated with insufficient exposure to patterns already represented in the training distribution.

Expanding empirical support and increasing exposure to existing support are distinct interventions. Collecting, retrieving, or synthesizing records expands empirical support, whereas replaying or reweighting existing records changes their exposure. For autoregressive parsers, we characterize the supervised optimization budget in terms of loss-bearing target tokens rather than record count because records vary substantially in target length. Residual error alone is also insufficient evidence of a coverage deficit: it may arise from unreliable targets, low visual observability, decoding failure, or model limitations that additional nearby examples cannot resolve. Effective allocation therefore requires an explicit assessment of whether the relevant training support is absent.

We organize document-data scaling into two stages: coverage construction followed by capability-aware refinement. The first stage establishes broad training support; the second diagnoses residual weaknesses, validates targeted additions, and reallocates supervised exposure over the revised pool. We introduce WeVisDoc, a two-stage data-centric framework that implements this procedure for document parsing, with a separate target-token budget for each stage.

Stage I constructs broad, validated coverage from approximately 40 million records spanning supervision granularities, layouts, languages, data sources, and acquisition conditions. It combines heterogeneous supervision, executable page synthesis, and source-conditioned appearance generation using unified parsing targets and annotation-quality checks. Source-aware balancing limits domination by large corpora, while appearance variants expand visual coverage without being treated as additional semantic support. Stage II then refines the parser according to its residual weaknesses. A diagnostic probe, disjoint from training, hard-example mining, and final evaluation, measures residual parsing errors. Together with audits of existing support, these measurements guide the choice between adding validated data and increasing exposure to available records. Validated additions, Stage I replay, and separately audited hard examples form a refinement pool of approximately 5 million records, with all exposure counted against a fixed Stage II target-token budget.

We instantiate WeVisDoc from Qwen3-VL-Instruct \[1\] at 2B and 4B scales, keeping the backbone, output serialization, and autoregressive objective fixed within each scale. Figure 1 compares the resulting models with five representative end-to-end systems on OmniDocBench v1.6 and the three PureDocBench tracks. On OmniDocBench v1.6, the final 2B and 4B models achieve Overall scores of 95.06 and 95.38, respectively; their corresponding $\mathrm{Avg}_3$ scores on PureDocBench are 73.86 and 75.54. The 4B model ranks first among the compared end-to-end parsers in all four settings, while the 2B model remains competitive with half as many parameters. The complete Stage II protocol improves both benchmarks at both scales, with larger gains on degraded pages than on clean pages. These stage-wise results are consistent with the benefit of the complete refinement protocol, particularly under degraded acquisition conditions; because Stage II combines several interventions, they do not identify the effect of residual-aware allocation in isolation.

# 2 Related Work

## 2.1 Parsing Architectures

Generative document parsers convert document images into structured text, providing a common output interface for text, tables, and formulas. Early image-to-sequence methods, including Donut \[20\], Pix2Struct \[22\], and Nougat \[3\], established this direction through document understanding, screenshot pretraining, and scientific page conversion. More recent systems improve how page information is represented and encoded: SmolDocling \[36\] uses DocTags to express content and structure, while DeepSeek-OCR \[54\] and DeepSeek-OCR 2 \[55\] explore visual context compression and semantic reordering of visual tokens, respectively.

Another line of work uses page layout to organize regional recognition. Dolphin \[12\] and MonkeyOCR \[26\] decompose parsing into structural analysis and content recognition, while MinerU2.5 \[37\] and PaddleOCR-VL- \[5\] combine page-level layout analysis with high-resolution regional processing. PaDoc \[59\] connects parallel regional decoding with shared full-page visual context. These approaches explore different ways to coordinate global structure and local recognition. WeVisDoc adopts end-to-end parsing and studies how training-data coverage and allocation improve a parser within the same backbone architecture at each model scale.

## 2.2 Data Coverage and Curation for Document Specialists

The coverage and quality of supervision shape which document patterns a specialist can learn. Vary \[53\] emphasizes dense document perception, including non-English content; mPLUG-DocOwl 1.5 \[17\] combines structural supervision with text localization across diverse visual domains; and dots.ocr \[25\] uses multilingual data to jointly learn layout, content, and relations. Together, these works highlight complementary dimensions of document supervision. Benchmarks such as OmniDocBench \[39\] make this diversity visible through evaluation across heterogeneous pages and element types.

Recent data-centric systems make corpus construction an explicit part of parser development. MinerU2.5-Pro \[51\] combines diversity-aware sampling with annotation verification and repair. DocHumming \[23\] and Infinity-Parser2 \[19\] broaden supervision through layout composition and controllable rendering, respectively, while Infinity-Parser \[49\] pairs a curated parsing corpus with layout-aware reinforcement learning. These efforts motivate broad, reliable coverage, but effective training also requires deciding which patterns need additional data or greater exposure. WeVisDoc connects these decisions through two stages: broad coverage construction followed by refinement guided by the trained parser’s remaining weaknesses.

## 2.3 Robustness to Document Degradation

Beyond content and layout diversity, document parsers must remain reliable under degradations introduced by scanning, photography, and reproduction. Document unwarping methods such as DewarpNet \[6\] and UVDoc \[48\] correct geometric distortions to recover a flat view before recognition. Data augmentation offers a complementary route: Augraphy \[16\] simulates artifacts from printing, scanning, and related processes to expose models to degraded document images during training.

Recent parsing studies evaluate how document degradation affects parsing quality. PaddleOCR-VL-1.5 \[5\] and DocHumming \[23\] cover geometric distortions and degradation in photographed or screen-mediated documents. PureDocBench \[27\] evaluates aligned clean and degraded views using a common source-derived target. For supervised parser training, degraded views provide valid supervision only when their content remains readable and consistent with the target. WeVisDoc incorporates degradation-based augmentation into Stage I coverage, validating degraded image–target pairs and controlling their training exposure to improve robustness while preserving semantic and structural supervision.

## 2.4 Model-Aware Data Allocation

Data selection and weighting seek to use finite training budgets more effectively. Curriculum learning \[2\] organizes exposure by difficulty, while DoReMi \[57\] and Nemotron-CLIMB \[7\] use proxy models to optimize domain or cluster mixtures. Rho-1 \[28\] instead selects tokens according to excess loss relative to a reference model. At the sample level, Core-Set \[43\], JTT \[29\], and LESS \[56\] prioritize representation coverage, initial-model errors, and gradient similarity to target examples, respectively. These methods provide complementary ways to decide where training effort should be spent.

Document-specific methods increasingly connect such decisions to diagnosed parsing weaknesses. Uncertainty-Aware Cluster Sampling \[5\] uses stochastic-output divergence to allocate samples across visual clusters. MinerU2.5-Pro \[51\] and PaddleOCR-VL-1.6 \[61\] combine data grouping and model feedback with targeted data expansion or annotation repair, while HunyuanOCR-1.5 \[24\] turns long-tail weaknesses into data-construction requirements. Training feedback can also shape optimization directly: Infinity-Parser \[49\] and FD-RL \[65\] use reinforcement learning with document-specific rewards. Together, these approaches motivate connecting model diagnosis to both data construction and subsequent training.

WeVisDoc combines broad coverage with model-aware refinement in two-stage supervised training. Stage I trains the parser on diverse document content, structures, and degradations. Stage II uses the resulting model’s remaining weaknesses to guide further data construction and training. We measure page and component errors against ground-truth targets on a diagnostic probe disjoint from training, hard-example mining, and final evaluation, and aggregate them over representation-space groups. Combined with checks on existing data coverage, these signals guide targeted additions and exposure allocation under a fixed budget of supervised output tokens. Pool expansion and exposure reallocation are therefore separate interventions in supervised model training. Within each model scale, training updates model parameters while preserving the backbone architecture, output serialization, and autoregressive objective.

# 3 Method

Our method first builds broad data coverage, then adds data and adjusts training to address remaining parsing errors. Section 3.1 defines the task and training objective; Sections 3.2 and 3.3 describe the two stages, and Section 3.4 gives the experimental configuration.

## 3.1 Task Formulation and Method Overview

#### Unified document parsing.

Document parsing converts document images into readable text while preserving their structure and reading order. For record $i$, the input image $x_i$ may contain a complete page, a text crop, a mixed-content region, an isolated formula, or a table. Its target $y_i$ represents the visible content in reading order: text uses Markdown, formulas use LaTeX, and tables use HTML. Full pages and mixed-content regions combine these representations in one sequence; crops use the corresponding format for the content they contain.

A parser with parameters $\theta$ models the target sequence $y_i=(y_{i,1},\ldots,y_{i,T_i})$ autoregressively: $$\begin{equation}
  p_\theta(y_i\mid x_i)
  =\prod_{t=1}^{T_i}p_\theta(y_{i,t}\mid x_i,y_{i,<t}).
\end{equation}$$ where $T_i$ is the target length, $t$ indexes its tokens, and $y_{i,<t}$ denotes the preceding tokens. The same parser and output formats apply to pages, regions, and components. During evaluation, the target is represented as a decoded, normalized string.

#### Supervision and training exposure.

Let $m_{i,t}\in\{0,1\}$ indicate whether target position $t$ contributes to training. The effective target length $L_i$ and summed negative log-likelihood $\ell_i(\theta)$ are $$\begin{equation}
\begin{aligned}
  L_i&=\sum_{t=1}^{T_i}m_{i,t}>0,\\
  \ell_i(\theta)&=-\sum_{t=1}^{T_i}m_{i,t}
  \log p_\theta(y_{i,t}\mid x_i,y_{i,<t}).
\end{aligned}
\end{equation}$$ Only target tokens included in the loss count toward $L_i$; input tokens, padding, and discarded target positions do not. For a record-sampling distribution $q$, where $q(i)$ is the probability of drawing record $i$, the training objective, normalized by supervised target length, is $$\begin{equation}
  \mathcal L(\theta;q)=
  \frac{\mathbb E_{i\sim q}[\ell_i(\theta)]}
       {\mathbb E_{i\sim q}[L_i]}.
\end{equation}$$ This defines loss per supervised token rather than an equal average of per-record losses. Long pages contribute more supervised tokens per sampled record than short components, so pool size and record-sampling probability do not directly determine training exposure. Section 3.2.1 describes how desired token shares are converted into record-sampling probabilities.

#### From coverage to capability.

Starting from pretrained parameters $\theta_0$, Stage I produces checkpoint $\theta_1$ by sampling from distribution $q_1$ under a supervised-token budget $B_1$. It establishes broad parsing capability across content, layouts, languages, and acquisition conditions, with appearance augmentation adding visual variation while keeping the content readable (Section 3.2).

Stage II diagnoses the remaining errors of $\theta_1$, separates annotation errors from verified model errors, and adds supervision for insufficiently covered patterns. It then trains under a revised distribution $q_2$ and token budget $B_2$ to obtain $\theta_2$. The revised mixture assigns more training tokens to examples with verified model errors while retaining Stage I examples to reduce forgetting. Sections 3.3.1–3.3.4 describe verification, diagnosis, targeted additions, and rebalancing. Both stages use Equation 3; Stage II freezes the visual encoder and updates the language model (Section 3.4).

## 3.2 Stage I: Broad-Coverage Data Construction

Stage I builds a pool of approximately 40 million records by combining data sources, converting annotations, filtering low-quality data, and generating new examples. *Supervision conversion* turns source annotations into training pairs for complete pages, regions, or components (Section 3.2.1). Coverage spans document domains, layouts, output structures, languages, and acquisition conditions, with these attributes tracked separately. Figure 2 summarizes the construction process.

![](images/1c68190132016e2b02fb717a48cd388c836756c1182c5f92827c73bdb1383b46.webp)

Figure 2: Stage I data construction. Collected sources are normalized through multi-model labeling, while general synthesis generates exact semantic and structural targets. Both data sources enter a shared clean pool. Appearance augmentation is then applied according to the source to form the Stage I mixture.

### 3.2.1 Data Sources and Coverage

#### Diverse data sources.

The corpus combines open-source datasets, in-house collections, targeted web and PDF crawling, and generated documents. Public datasets provide broad OCR coverage and reusable annotations for articles, books, forms, receipts, tables, and formulas. In-house collections add production documents and acquisition conditions underrepresented in benchmarks. Targeted crawling adds examples from underrepresented domains and patterns, including educational material, newspapers, handwriting, and mixed-language pages.

Real documents preserve the relationships among content, layout, fonts, and visual effects introduced during capture or scanning. Synthetic data systematically vary structures that are rare in collected sources. Source information keeps collected and synthetic data separately traceable for analysis. Appearance variants remain linked to their source page, separating visual augmentation from new document content.

Source and generation metadata support split construction, deduplication (removing or grouping repeated content), source-aware sampling, and error analysis.

#### Page, region, and component supervision.

The corpus includes complete pages, pure-text crops, mixed-content regions, isolated tables, and isolated formulas. Full pages teach global reading order and relations among text, tables, formulas, and captions. Text crops preserve recognition resolution for small or densely packed characters; mixed-content regions retain local interactions, such as formulas with explanations or figures with captions.

Tables and formulas receive dedicated supervision for their structural requirements. HTML tables encode cell content and structure, including row and column spans. LaTeX formulas encode symbols, operator hierarchy, and grouping. Component records provide more training on these structures.

Supervision conversion uses each source’s most informative reliable annotation. Verified page elements and reading order yield a Markdown target and, where valid, corresponding text, mixed-region, table, or formula crops. Sources containing only table or formula annotations use the corresponding component representation without invented page context. Crops receive only visible-content targets, normalized consistently with their page-level counterparts. Source and conversion identifiers link derived records, keeping page, region, and component targets consistent and limiting repeated exposure from one page.

Before training-specific sampling, roughly 40% of records provide full-page supervision, 25% text or mixed regions, 25% isolated tables, and 10% isolated formulas.

#### Diverse document layouts.

Layout coverage includes single- and multi-column pages, changing column counts, sidebars, floating elements, footnotes, and forms with field-based reading order. Handwritten notes, posters, and presentation material add layouts without a regular grid. These examples require local grouping and reading-order inference beyond a fixed top-to-bottom template.

Density and scale vary within each layout family, from sparse title pages to dense academic or legal documents. Tables may occupy a full page or be embedded in prose. Layout labels and component statistics support coverage analysis and batching, while all inputs retain the shared output representation.

#### Image sources and languages.

Acquisition coverage spans born-digital pages, scans, photographs, screenshots, and screen recaptures, introducing variations in geometry, illumination, resolution, noise, and compression. Languages include Simplified Chinese, English, Traditional Chinese, and mixed-language pages.

Quality checks remove corrupt or unreadable images and route uncertain targets to annotation review. Image hashes detect exact duplicates; normalized visual embeddings identify near duplicates under source-aware thresholds. Deduplication precedes supervision conversion, and derived views retain their duplicate-group identity so repeated content does not overstate data coverage or dominate training.

These attributes guide source-aware sampling and later residual analysis.

#### Source allocation and token accounting.

To retain source diversity without letting large sources dominate, we balance sources using their available supervised-token counts. Let $s$ index data sources and $\mathcal I_s$ contain the eligible record indices from source $s$ after filtering and duplicate control. Using $L_i$ from Section 3.1, we define $$\begin{equation}
  M_s=\sum_{i\in\mathcal I_s}L_i,
  \qquad
  \omega_s=\frac{M_s^{\rho}}{\sum_{s'}M_{s'}^{\rho}},
  \quad 0\leq\rho\leq1.
\end{equation}$$ where $M_s$ counts the supervised tokens in eligible records once, and $\omega_s$ is the desired source token share. The index $s'$ runs over nonempty sources. Setting $\rho=1$ follows available token counts; $\rho=0$ gives equal shares; intermediate values reduce the influence of large sources.

Token shares require length correction to become record-sampling probabilities. A stream is a subset sampled for a particular role, such as clean pages or hard examples. For $G$ nonempty streams indexed by $g$, with $h$ a summation index, let $q^{(g)}(i)$ be the within-stream record probability, $\bar L_g=\sum_iq^{(g)}(i)L_i$ its mean target length, and $v_g\geq0$ its desired token share, with $\sum_gv_g=1$. The resulting record-sampling distribution is $$\begin{equation}
  q(i)=\sum_{g=1}^{G}\alpha_g q^{(g)}(i),
  \qquad
  \alpha_g=\frac{v_g/\bar L_g}{\sum_{h=1}^{G}v_h/\bar L_h}.
\end{equation}$$ The stream-selection probability $\alpha_g$ yields expected token share $\alpha_g\bar L_g/\sum_{h=1}^{G}\alpha_h\bar L_h=v_g$. Thus a stream of shorter targets requires more record draws to supply the same token share.

For source balancing, stream $g$ corresponds to source $s$, with $v_g=\omega_s$; the resulting sampler is $q_{\mathrm{clean}}$. Records have one sampling role per mixture. Duplicate-group caps limit repeated exposure, and actual token shares are monitored against planned shares.

### 3.2.2 Unified Expert Annotation and Difficulty Assessment

The Stage I pool combines converted source labels with model-generated annotation. Both are mapped to common element categories and representations. Categories identify content such as text, headings, tables, and formulas; page and region instead describe how much of a document the input contains. Text symbols, whitespace, and equivalent markup are normalized consistently, with shared HTML-table, LaTeX-formula, and reading-order Markdown conventions.

When source labels are incomplete, inconsistent, or unavailable, we obtain candidate targets from three expert systems. The expert parsers are MinerU2.5-Pro \[51\], PaddleOCR-VL-1.6 \[61\], and dots.mocr \[63\]. The multi-model labeling branch in Figure 2 shows how normalized agreement determines whether a target enters Stage I directly, requires review, or becomes a difficult candidate for Stage II.

#### Multi-model joint annotation and difficulty control.

Expert outputs first undergo common normalization and representation-specific syntax checks. Let $m,n$ index expert parsers and $\widetilde y_i^{(m)},\widetilde y_i^{(n)}$ be their normalized predictions for image $x_i$: candidate annotations for $y_i$, not verified references. Their normalized edit distance (NED) is $$\begin{equation}
  d_i^{(m,n)}=
  \frac{\operatorname{ED}(\widetilde y_i^{(m)},\widetilde y_i^{(n)})}
  {\max\{1,|\widetilde y_i^{(m)}|,|\widetilde y_i^{(n)}|\}}.
\end{equation}$$ Here $\operatorname{ED}$ is character-level Levenshtein distance and $|\cdot|$ counts characters. High-confidence annotation requires predictions from all three experts, with every pair’s NED below the annotation-agreement threshold $\delta_{\mathrm{ann}}$ ($\mathrm{ann}$ denotes annotation).

Agreement is combined with HTML/LaTeX parseability and structural checks. Converted source ground truth remains preferred when valid; otherwise a valid representative of agreeing expert outputs is selected.

If two experts agree and the third differs, the agreed output requires image-based review before inclusion in training. If all three differ, the record is withheld from ordinary Stage I supervision and reviewed by a stronger multimodal model and human reviewers for possible Stage II use. Missing predictions or unresolved disagreements likewise require review: agreement alone does not establish correctness.

Confidence concerns target reliability; difficulty concerns visible content, characterized by structural complexity, component density, and expert disagreement. Reliable records are stratified into Easy, Medium, and Hard levels according to these attributes; the strata guide Stage I sampling and Stage II hard-example mining. Corrupt images, invalid markup, incorrect reading order, severe repetition, and duplicates are filtered or reviewed. Hashes, visual embeddings, recognized content, and layout support duplicate control. Unresolved image–target disagreements enter the audit in Section 3.3.1.

### 3.2.3 Broad-Coverage Data Synthesis

Broad-coverage synthesis creates executable page programs—structured specifications that produce both a page image and its target—for combinations rarely found in collected data. Content and structure are generated before appearance augmentation in Section 3.2.4. Related work also uses compositional synthesis for controllable full-page supervision \[23\].

#### Compositional document programs.

A page program specifies content dependencies, language, layout, reading order, elements, and visual style. Its source and random state permit regeneration. Joint semantic and rendering constraints require consistent table structure, formulas compatible with their explanations, and visible content.

Source and structural metadata identify underrepresented combinations after duplicate control. The annotation review in Section 3.2.2 identifies uncertain targets, while generator-family limits prevent a few templates from dominating.

Programs establish semantic relations before layout: claims connect to evidence, line items to totals, and concepts to equations. These relations determine headings, tables, caption attachment, and cross-region reading order. Content and style vary within the resulting constraints.

#### Dual compilation from semantic HTML.

Semantic HTML is the executable intermediate representation. Each block becomes a Document Object Model (DOM) node with an element type and unique identifier; CSS controls its visual layout. One compilation path renders the image and node geometry, while another traverses the same tree to produce element labels, reading-order Markdown, HTML tables, and source LaTeX. Shared identifiers align image regions and structured targets, yielding exact supervision from the generating source.

Generated pages undergo the same normalization, validation, and duplicate control as collected data. Failed rendering, clipped content, invalid tables or formulas, and unreadable text are rejected. Complexity and expert disagreement characterize difficulty, with program-level caps preserving diversity. Figure 3 shows representative outputs.

![](images/90e9ff8e58736aa55b396c7825cc34c7e23d3b7b47195abdb71591138ac46807.webp)

Figure 3: Representative pages produced by general data synthesis. The gallery spans a structured technical report, an equation-rich educational page, and a long-form scholarly page, illustrating joint variation in semantic context, element composition, page density, typography, and layout organization.

### 3.2.4 Appearance Degradation and Augmentation

Appearance augmentation follows source-specific acquisition paths: born-digital pages may be resized or recaptured, paper documents printed or scanned, and historical material affected by aging. Applied to collected pages and the clean synthesis in Section 3.2.3, it expands acquisition coverage while retaining valid semantic targets. We group compatible degradation operators by acquisition path into operator families, each specifying the operation order and parameter ranges. This organization draws on document-image augmentation and source-aware robustness comparisons \[16, 27\].

An acquisition scenario combines compatible operator families, their parameters, and their physical order. For example, a photocopied photograph passes through paper and ink formation, device reproduction, and camera capture. Source media constrain valid paths; content density, symbol size, formula strokes, and table-rule width constrain severity.

A transformed view retains its source target only while all supervised content remains visible and readable. Views that lose content are rejected or assigned visible-content crop targets following Section 3.2.1.

#### Paper, copying, and transmission effects.

Paper texture, aging, stains, and ink fading or bleeding simulate changes to the paper and print. Printing, photocopying, and scanning introduce halftone patterns, blur, stripes, and contrast loss, while digital transmission adds resizing, re-encoding, and compression artifacts. Effects are scaled to resolution and stroke width, preserving relevant differences among text, formulas, and table rules.

#### Physical acquisition.

Surface maps and constrained meshes vary perspective, page curvature, and creases, following document-unwarping representations \[6, 48\]. Illumination follows the sampled geometry to produce spatially consistent shadows and exposure variation. Screen recapture models the display-to-camera sampling chain, producing moiré and colored edges; camera effects also include motion or depth-dependent blur.

#### Difficulty and observability control.

Content retention and local legibility determine admission; expert disagreement indicates difficulty but does not establish target validity. Variants retain their clean page’s duplicate-group identity, so semantic-support statistics count the source once while sampling controls variant exposure. Figure 4 illustrates the transformations.

![](images/6ea12f775de591c73f03e5c0001467c30b7e867e288ab77e0fc1d8c55cd4e3b0.webp)

(a) Paper tone, texture, and signal noise

![](images/d3866c6613c21245439d81283e933c057649e5774d9d79c771c260b7c4b6fb43.webp)

(b) Scan bands and partial signal dropout

![](images/e1b86e5ed1bb19bf97ef4de00701c8fbd5e8e394446e1d699fe884c4b6d8ccf1.webp)

(c) Perspective and handheld capture

![](images/db1eb373143693ccd27fea8de5b5426603a0299f43dbe3fc2a379ab8a7cbf978.webp)

(d) Curvature and uneven illumination

Figure 4: Representative appearance transformations. Each cell shows the source page on the left and the transformed view on the right: (a–b) paper, copying, and transmission effects, and (c–d) physical acquisition effects.

Stage I combines the clean-data sampler $q_{\mathrm{clean}}$ from Section 3.2.1 with validated appearance variants. The degraded stream samples a clean record and a transformation that preserves its target. The desired degraded-token share is selected by internal validation; Equation 5 converts the clean and degraded shares into record-selection probabilities, defining $q_1$. Duplicate-group caps limit repeated views, and actual token exposure is monitored separately from record draws.

The resulting parser $\theta_1$ supports the Stage II diagnosis of whether remaining weaknesses require replay, new collection, or targeted synthesis.

## 3.3 Stage II: Capability Diagnosis and Targeted Refinement

Stage II constructs an approximately 5M-record refinement pool around the weaknesses of $\theta_1$. *Residual error* is parsing error remaining after Stage I; *replay* is continued training on high-quality Stage I examples. We call a record high-error when its page- or component-level error exceeds the review threshold; because this may reflect annotation errors or unreadable content, refinement verifies target reliability before treating it as a hard example.

Diagnosis combines document-level errors with component metrics that reveal failures occupying little page area. The photographed contract in Figure 12(b), for example, contains formulas missing from the Stage I output despite readable surrounding text. Record-level mining selects verified hard examples; group-level analysis identifies recurring errors with insufficient data coverage. Figure 5 links diagnosis (Section 3.3.2) to targeted construction (Section 3.3.3) and allocation.

Each model scale is diagnosed with its frozen Stage I checkpoint. Hard examples come from training-pool mining or separately audited annotation candidates. A held-out allocation probe, $\mathcal D_{\mathrm{probe}}$, estimates group-level weaknesses and is excluded from training, mining, and final benchmark evaluation. Pages and derived crops stay within the same content split. Targets must pass image–target correspondence, format, and structural checks; Sections 3.3.1 and 3.3.2 describe verification and group-level aggregation.

![](images/b0901f49bf1dd05ac9bb49456d27a815ebc9594504f77f0f45002f874423ecc0.webp)

Figure 5: Stage II data construction. A disjoint allocation probe determines cluster-level residual priorities, while training-pool mining supplies a separately audited hard-example stream. Verified retrieval and targeted page-program synthesis then add examples for underrepresented patterns before training tokens are allocated according to residual errors under a fixed budget.

### 3.3.1 Hard-Example Mining and Verification

#### Document-level mining.

Let $\mathcal D_{\mathrm{mine}}$ be the analysis sample from the Stage I training pool, disjoint in content from $\mathcal D_{\mathrm{probe}}$. Annotation candidates withheld in Section 3.2.2 follow a separate verification queue; they are not Stage I training records. Both routes exclude probe and benchmark content.

For a full-page image $x_i$, let $\widehat y_i$ be the Stage I prediction and $y_i$ the reliable full-page target. Both are reading-order Markdown strings containing text, HTML tables, and LaTeX formulas. Their complete-page error is $d_{i,\mathrm{page}}=\operatorname{NED}(\widehat y_i,y_i)$, using Equation 6. This compares complete serialized content and reading order, not an average of element scores. The score selects review candidates rather than certifying hard examples, and scores are recomputed for each Stage I checkpoint.

The representation in Section 3.3.2 groups related failures for review. Training-pool scores select hard examples; held-out probe errors determine allocation across document groups.

#### Component-level mining.

Whole-page NED includes tables and formulas, but a small failed region can contribute little to the page score. We therefore examine text, tables, and formulas separately; figures and charts are excluded from these component metrics. For record $i$, let $c$ denote a component type and let $y_{i,c}$ and $\widehat y_{i,c}$ denote its reference and predicted content. The corresponding error is $$\begin{equation}
  e_{i,c}=\begin{cases}
    \operatorname{NED}(\widehat y_{i,c},y_{i,c}), & c=\mathrm{text},\\
    1-\operatorname{TEDS}_{[0,1]}(\widehat y_{i,c},y_{i,c}), & c=\mathrm{table},\\
    1-\operatorname{CDM}_{[0,1]}(\widehat y_{i,c},y_{i,c}), & c=\mathrm{formula}.
  \end{cases}
\end{equation}$$ The subscript $[0,1]$ indicates a similarity score expressed on the unit scale. Tree-Edit-Distance-based Similarity (TEDS) \[64\] measures table content and tree structure, while Character Detection Matching (CDM) \[50\] compares rendered formulas through character detection and matching. Subtracting either similarity from one makes all three metrics increase with error. Component correspondence and aggregation follow a consistent type-specific evaluation protocol. Reading-order consistency is evaluated with the serialized page target, while Equation 7 characterizes localized errors for text, tables, and formulas.

Separate page and component thresholds retrieve review candidates; they do not certify target correctness. For allocation, $e_i(\theta_1)\in[0,1]$ summarizes record $i$’s available page and component errors under checkpoint $\theta_1$. The scoring protocol is fixed across groups and applied to the held-out probe. Component channels remain available separately to reveal weaknesses hidden by the combined score.

#### High-error audit.

High-error candidates are checked for three other possible causes of error. Incorrect targets may omit content, misorder regions, or contain invalid markup. OCR-EDR’s rendering-aware diagnosis and repair uses DocEDR to compare the image, editable target, and rendered output \[62\]; repairs must remain structurally valid and visually consistent. Repetitive or outputs that fail to stop receive a decoding-failure label. Content that cannot be read because of cropping, blur, occlusion, or low resolution is excluded from hard-example training but may still help assess robustness.

Human reviewers and a stronger multimodal model verify difficult image–target pairs and structured outputs. The model supplies a second interpretation, not automatic ground truth; unresolved disagreements require review or exclusion. Accepted records retain scores, checkpoint, error type, verification route, and target revision.

Let $\mathcal H$ be the verified hard set. A record is included only if the mining checkpoint still makes substantial errors against the final reliable target. If repair removes the apparent error, the record may enter ordinary supervision but not hard-example oversampling. Duplicate and exposure caps limit repeated templates and decoding failures.

### 3.3.2 Visual–Structural Clustering and Coverage Diagnosis

Clustering groups Stage I records by visual structure and component composition to reveal recurring failures. These groups are described after fitting using content, language, layout, and acquisition metadata.

#### Visual–structural representation.

Each clustering record is a complete page or supervised region, with features describing its actual input content. Let $h_i$ be the unit-length embedding of $x_i$ from a frozen SigLIP2 encoder \[47\]. Its clustering feature is $$\begin{equation}
  z_i=\left[\operatorname{PCA}(h_i);\eta_{\mathrm{str}}\widetilde b_i\right].
\end{equation}$$ Here PCA denotes principal component analysis, which reduces the visual embedding dimension; brackets and the semicolon denote concatenation. The normalized metadata vector $\widetilde b_i$ describes component composition, content density, language, layout, acquisition condition, and target length. The subscript $\mathrm{str}$ denotes structural metadata, whose weight $\eta_{\mathrm{str}}\geq0$ controls its contribution relative to the image embedding.

The transform is fitted on a Stage I dataset after deduplication; records retain input-granularity metadata and source-page links. A cluster center is the mean feature of its fitting records. Features are grouped by squared distance to centers, with groups split further when their features vary widely. After fitting, clusters are indexed by $k$ and their centers and transform are frozen. Training, probe, and new records are assigned to the nearest center without refitting.

#### Coverage and residual diagnosis.

Before targeted additions, $p_k^{\mathrm{rec}}$ denotes the fraction of deduplicated fitting records assigned to cluster $k$; here, a record is a sampling unit that may be a page or a derived crop. Coverage priority combines the negative logarithm of the cluster’s record fraction with its within-cluster feature dispersion. Small or diffuse clusters are flagged for coverage review, while residual error is measured separately on reliable probe records.

Errors from the held-out allocation probe provide complementary evidence. Let $\mathcal D_{\mathrm{probe},k}$ contain the probe records assigned to cluster $k$ whose image–target pairs pass the reliability checks in Section 3.3.1. Their record errors $e_i(\theta_1)$ are defined in that section. Let $w_i>0$ be the fixed evaluation weight of record $i$. Equal weights summarize the observed probe; sampling-correction weights instead summarize a specified reference population. Let $\bar R$ denote the weighted mean error over all reliable probe records. For a nonempty group, its raw and stabilized residuals are $$\begin{equation}
\begin{aligned}
  R_k&=\frac{\sum_{i\in\mathcal D_{\mathrm{probe},k}}w_i e_i(\theta_1)}
                  {\sum_{i\in\mathcal D_{\mathrm{probe},k}}w_i},\\
  R_k^{\mathrm{sh}}&=\gamma_k R_k+(1-\gamma_k)\bar R.
\end{aligned}
\end{equation}$$ The superscript $\mathrm{sh}$ denotes shrinkage toward the pooled mean. The support coefficient is $\gamma_k=n_k^{\mathrm{eff}}/(n_k^{\mathrm{eff}}+\lambda_{\mathrm{sh}})$, where $\lambda_{\mathrm{sh}}>0$ controls pooling strength and $n_k^{\mathrm{eff}}$ is the effective ($\mathrm{eff}$) probe count: the square of the sum of weights divided by the sum of squared weights within the group. With equal weights it is simply the record count. Small groups rely more heavily on the pooled estimate; empty groups use $\bar R$ as a prior, not as an observed group-specific error. At least one reliable probe record is required.

Let $g_k$ be the stabilized residual after subtracting its across-cluster mean, dividing by its across-cluster standard deviation with a positive numerical floor, and clipping to a fixed symmetric interval. A positive value indicates above-average estimated error. For a group without local probe evidence, this value reflects the pooled prior rather than a measured parsing weakness. Applying the same aggregation and stabilization separately to each component channel reveals concentrated text, table, or formula errors. Let $D_k^{\mathrm{elem}}$ be the largest positive standardized component residual, or zero when none is positive; $\mathrm{elem}$ denotes element-level error. Only channels with reliable probe support are used; prior-based estimates are distinguished from locally observed failures.

Priorities for data review combine standardized coverage priority, overall residual $g_k$, and component residual $D_k^{\mathrm{elem}}$ through a nonnegative weighted sum. The ranking guides review rather than automatic inclusion in training. New data require an audited failure pattern and insufficient existing supervision; groups with enough data but persistent errors may instead need more training. Rare groups without local probe evidence remain coverage-audit candidates.

Representative failures turn group priorities into data requests, such as Chinese mathematical text, nested tables, or cross-region reading relations. Requests are met through real-data retrieval or targeted synthesis (Section 3.3.3), with additions passing supervision, reliability, and duplicate checks before reassignment. Figure 6 shows two example clusters.

![](images/ebef59dabf59982fe755120728cb05d4967586875653ed196bae82e456e67bd4.webp)

(a) Handwriting and notes

![](images/93e1466fd71afb8c606803aee0af80f410965de0dfe940b0a27cd39d388f3d71.webp)

(b) Colorful textbooks

Figure 6: Representative groups obtained by global unsupervised clustering. Handwritten pages share ruled-paper texture, stroke organization, and free-form annotation patterns, whereas colorful textbooks are grouped by section frames, worked examples, exercise blocks, diagrams, and illustrated explanations.

### 3.3.3 Residual-Driven Targeted Data Synthesis

Targeted synthesis generates examples for verified requests from Section 3.3.2 using the page-program family in Section 3.2.3. It focuses on structures the model still parses poorly rather than broad coverage.

Requests specify failed element relations, layouts, or language combinations. Candidates are rendered, validated, and assigned using the frozen representation and cluster centers from Section 3.3.2; after rendering, each candidate is re-encoded and assigned to the nearest frozen cluster center. Priority guides construction, while content and style variation preserve diversity. When the generator cannot meet a request, new real data or an extended generator is needed, with the same validation checks.

#### Page programs for difficult element families.

Formula programs combine inline notation, display equations, derivations, piecewise expressions, and explanations with consistent variable meanings, including Chinese mathematical text. Table programs vary borders, nested headers, merged cells, and mixed cell content. Cross-element programs connect captions, notes, references, and equations. Layout controls vary columns, density, adjacency, and reading order, while content and style diversity prevent repeated templates.

#### Co-generated supervision and cluster validation.

The semantic-HTML compiler jointly produces the image, element regions and categories, reading-order Markdown, HTML tables, and source LaTeX. Examples are accepted only when their targets match the visible content, they contain the requested structure, and they address the identified weakness. Fixed-cluster assignment alone does not establish that the target difficulty has been reproduced.

Synthetic records retain source information and program identifiers, with family-, program-, and duplicate-group caps. Their contribution can therefore be distinguished from new real data, hard examples, and replay. Figure 7 illustrates representative constructions.

![](images/19f616eedb0fa3a817fd9054c0e3831cf425ec83326a7935590277f33a713241.webp)

(a) Formula-intensive pages

![](images/0620a020b2b9d6ed7ea9b7b5c9ef50c14db7120bf6159eee4ca48df0822d4b5f.webp)

(b) Table-intensive pages

![](images/efdaffe4aa6f7c9cb7f6a612e188c916acbd493dac399df5ca5df15b03c64152.webp)

(c) Dense examination layouts

![](images/532b2cec800d26a138825f84d73d3ff7877e7fb7131342e8979bfe8b9b8aa798.webp)

(d) Dense newspaper layouts

Figure 7: Representative targeted constructions for diagnosed low-coverage capabilities: (a) formula-rich composition, (b) table-rich composition, (c) multi-region examination structure, and (d) dense newspaper structure.

### 3.3.4 Training Rebalancing after Targeted Data Addition

Validated additions retain their assignments to the fixed cluster centers. Let $\mathcal C_{\mathrm{res}}$ be the residual-stream pool: eligible Stage I replay records, newly collected records, and validated targeted synthesis. Records assigned to the separately controlled hard stream are excluded from this pool for that sampling role.

For each cluster $k$, sum the effective target lengths $L_i$ of its records in $\mathcal C_{\mathrm{res}}$ and normalize by the pool total. The resulting fraction, $p_k^{\mathrm{tok}}$, is its natural token share after data addition ($\mathrm{tok}$ denotes tokens). It differs from the pre-addition record fraction $p_k^{\mathrm{rec}}$ used for coverage diagnosis. Let $\mathcal K_+$ be the set of clusters with a positive number of eligible target tokens. Empty clusters keep their identities and frozen centers but receive no allocation; they are not merged or refitted.

The proposed training token share combines the updated pool composition with the standardized residual $g_k$ defined in Section 3.3.2: $$\begin{equation}
  \widetilde v_k=
  \frac{(p_k^{\mathrm{tok}})^{\alpha_{\mathrm{nat}}}
        \exp(\beta_{\mathrm{alloc}}g_k)}
       {\sum_{j\in\mathcal K_+}(p_j^{\mathrm{tok}})^{\alpha_{\mathrm{nat}}}
        \exp(\beta_{\mathrm{alloc}}g_j)},\qquad k\in\mathcal K_+.
\end{equation}$$ Here $\widetilde v_k$ is the unconstrained token-share proposal. The nonnegative coefficients $\alpha_{\mathrm{nat}}$ and $\beta_{\mathrm{alloc}}$ weight the natural token share ($\mathrm{nat}$) and residual-driven allocation ($\mathrm{alloc}$), respectively. To prevent extreme changes, we choose the closest distribution satisfying relative exposure bounds: $$\begin{equation}
\begin{aligned}
  \boldsymbol v^{\star}
  &=\underset{\boldsymbol v}{\operatorname{arg\,min}}\,
    \sum_{k\in\mathcal K_+}v_k\log\frac{v_k}{\widetilde v_k},\\
  &\text{subject to }\quad \sum_{k\in\mathcal K_+}v_k=1,\qquad
    \vartheta_{\min}p_k^{\mathrm{tok}}\leq v_k\leq
    \vartheta_{\max}p_k^{\mathrm{tok}}.
\end{aligned}
\end{equation}$$ The vector $\boldsymbol v$ contains candidate token shares, and $\boldsymbol v^{\star}$ is the selected distribution. The objective is Kullback–Leibler divergence from the proposal. The lower and upper multipliers satisfy $0\leq\vartheta_{\min}\leq1\leq\vartheta_{\max}$, so the natural token-share vector is feasible. These bounds limit each cluster’s training share, while Stage I replay provides broad supervision to reduce forgetting.

Within the residual-stream pool ($\mathrm{pool}$), let $q_k^{\mathrm{pool}}(i)$ be the conditional record sampler for cluster $k$, after source, program-family, and duplicate-group exposure limits. Equation 5 converts $v_k^{\star}$ and the mean target lengths of these samplers into record-selection coefficients $\alpha_k^{\mathrm{pool}}$. Let $q_{\mathrm{hard}}$ sample verified hard records from $\mathcal H$. Its desired token share is $\lambda_{\mathrm{hard}}\in[0,1]$, and the same length correction gives the hard-stream selection probability $\alpha_{\mathrm{hard}}$. The two levels of sampling are $$\begin{equation}
\begin{aligned}
  q_{\mathrm{residual}}(i)
    &=\sum_{k\in\mathcal K_+}\alpha_k^{\mathrm{pool}}q_k^{\mathrm{pool}}(i),\\
  q_2(i)&=(1-\alpha_{\mathrm{hard}})q_{\mathrm{residual}}(i)+\alpha_{\mathrm{hard}}q_{\mathrm{hard}}(i).
\end{aligned}
\end{equation}$$ Here $q_{\mathrm{residual}}$ samples the rebalanced pool and $q_2$ is the Stage II distribution introduced in Section 3.1. When both streams contribute, $\alpha_{\mathrm{hard}}$ equals $\lambda_{\mathrm{hard}}$ only if their mean effective target lengths are equal. Actual token shares are monitored separately from the planned shares.

Reallocation holds the Stage II token budget $B_2$ fixed, not the cumulative training of both checkpoints. Stage-wise experiments assess the complete Stage II training procedure rather than isolating rebalancing under equal total training budgets.

The process combines diagnosis, targeted additions, fixed-center reassignment, and bounded rebalancing; Section 3.4.1 describes how training exposure is recorded. Figure 8 shows the allocation shifts across page elements, layouts, and acquisition conditions.

![](images/ee135fe5d2ddb5af216eecb136fa82d62175bf6eb4589bf315cfda1eefd36f87.webp)

Figure 8: Equal-budget cluster rebalancing. (a) Page-element cluster support, (b) layout and structural difficulty, and (c) appearance and acquisition conditions before and after residual-aware allocation. Gray dashed and green solid profiles denote the pre- and post-rebalancing mixtures, respectively; the light-gray unit contour denotes uniform support. Within each panel, expected target-token support is normalized to a mean of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math>, and the values in the two profiles have the same sum.

## 3.4 Experimental Setup and Controls

We use matched model and optimization settings for the two-stage method. Comparisons within each model scale assess complete training protocols rather than isolating the effects of individual data changes.

### 3.4.1 Training Stages and Data Allocation

Stage I uses the approximately 40M-record broad-coverage pool; Stage II uses the approximately 5M-record refinement pool with high-quality Stage I replay. Before training, records undergo quality checks, cross-source deduplication, and benchmark-overlap screening. Pages and derived views share a content-group identity for split assignment. The allocation probe is excluded from training, mining, and final evaluation, while the mining sample belongs to the training split.

#### Stage I broad-coverage training.

Stage I jointly updates the visual encoder and language model using the page- and component-level supervision in Section 3.2. Source and appearance shares are specified in target tokens included in the loss and converted to record probabilities with Equation 5. Optimization follows Equation 3, with training shares tracked by input granularity and limits on repeated sampling from each duplicate group. The resulting checkpoint initializes diagnosis and the controlled Stage II comparisons.

#### Stage II capability refinement.

Stage II combines verified hard examples, targeted real and synthetic additions, and broad replay. Hard examples originate from training-pool mining or separately reviewed annotation candidates and are assessed against final targets. Additions address audited gaps in Stage I coverage. Additions and replay form the residual stream; records assigned to the separately capped hard stream are excluded from that sampling role. Equations 10–12 define rebalancing and stream combination, with Equation 5 providing token-to-record conversion. Sampling roles change exposure without changing targets.

Pool sizes count unique eligible records and exclude the probe; repeated draws do not increase these counts. The budgets $B_1$ and $B_2$ instead constrain supervised target tokens consumed in each stage.

#### Exposure.

Training logs record source, input-granularity, and duplicate-group identifiers, target shares and sampling probabilities, replay and augmentation policies, and total token budgets. Planned and actual token shares are tracked alongside record-draw counts to distinguish corpus size from training exposure.

### 3.4.2 Backbones, Output Representation, and Training Controls

WeVisDoc uses 2B and 4B Qwen3-VL-Instruct backbones \[1\]. Both scales retain the native dynamic-resolution vision transformer (ViT), autoregressive large language model (LLM), tokenizer, and positional encoding, and neither introduces an external document detector, OCR engine, table parser, or specialized decoder.

Training targets and predictions share the representations in Section 3.1: reading-order Markdown, HTML tables, and LaTeX formulas. Crops retain their visible-content representation. Training normalization remains separate from benchmark-specific scoring conversion.

Table 1 reports the shared optimization settings used for the 2B and 4B runs and labels only the settings that differ by stage. Stage I updates the full model, whereas Stage II freezes the visual encoder and refines the language model from a Stage I checkpoint of the same model size. The different device and accumulation configurations preserve a global batch of 512 sequences at both scales.

|  |  |
|:---|:---|
| Initialization | **Stage I:** Qwen3-VL-Instruct; **Stage II:** corresponding Stage I checkpoint |
| Trainable modules | **Stage I:** ViT and LLM Backbone; **Stage II:** LLM Backbone only (ViT frozen) |
| Optimizer | Fused AdamW, $\beta_1=0.9$, $\beta_2=0.95$, $\epsilon=10^{-8}$ |
| Learning rate | $5\!\times\!10^{-6}$, cosine decay, 500-step warmup |
| Weight decay / gradient clip | $0.1$ / $1.0$ |
| Global batch size | 512 |
| Sequence length | 8,192 |
| Numerical and systems setup | bfloat16, gradient checkpointing, FlashAttention, DeepSpeed ZeRO-2 |

Table 1: Training settings for the reported checkpoints. Stage-specific settings are labeled explicitly; all unlabeled settings are shared by Stage I and Stage II.

Here $\beta_1$ and $\beta_2$ are AdamW’s first- and second-moment decay rates, and $\epsilon$ provides numerical stabilization.

### 3.4.3 Inference and Evaluation

Training-pool inference supports error analysis and hard-example mining; the separate allocation probe estimates group residuals (Section 3.3.2). Thresholds and mixture settings are calibrated on pre-specified training-pool folds, not final benchmarks. These diagnostic results guide data construction and are not an additional evaluation set.

Public-benchmark inference is performed only after the dataset contents and training configuration are fixed. Across reported benchmarks, models of the same scale use the common document-parsing system prompt reproduced in Appendix A, together with a shared image-preprocessing policy and deterministic decoding configuration. Predictions are generated directly in the shared parsing representation without external reranking or content-level correction, and each benchmark is scored with its official protocol under the same evaluator for every controlled variant. For robustness, we repeat inference three times for each checkpoint and report the mean benchmark scores.

# 4 Experiments

We evaluate WeVisDoc at two complementary levels. First, we compare the final 2B and 4B models with existing systems on OmniDocBench v1.6 and PureDocBench. Second, we assess the aggregate effect of capability-aware refinement through Stage I–Stage II comparisons at both model scales and examine the corresponding changes in representative predictions from each benchmark split.

## 4.1 Evaluation Setup

#### OmniDocBench v1.6: coverage under document diversity.

OmniDocBench v1.6 \[39\] contains 1,651 document pages spanning diverse document types, layouts, languages, and combinations of text, formulas, tables, and reading-order structures. We use this benchmark to assess document parsing under heterogeneous, naturally occurring content and layout conditions.

#### PureDocBench: paired degradation robustness.

PureDocBench \[27\] complements annotation-based evaluation with source-derived ground truth. Its audit found 2,580 confirmed annotation errors among 21,353 evaluator-scored blocks in OmniDocBench v1.5; this finding does not estimate the error rate of v1.6, but it motivates evaluation against independently generated, exactly traceable targets. PureDocBench comprises 1,475 HTML/CSS source pages from 10 domains and 66 subcategories. Each source is rendered into aligned *Clean*, *Digital Degraded*, and *Real Degraded* views that share the same ground truth; the latter two tracks cover ten synthetic degradation scenarios and four physical or screen-mediated acquisition pipelines, respectively.

#### Metrics.

Both benchmarks report TextEdit$\downarrow$, FormulaCDM$\uparrow$, TableTEDS$\uparrow$, and ROEdit$\downarrow$, together with an Overall score. Equation 13 defines Overall as the arithmetic mean of text accuracy, FormulaCDM, and TableTEDS: $$\begin{equation}
  \operatorname{Overall} = \frac{100\bigl(1-\operatorname{TextEdit}\bigr) + \operatorname{FormulaCDM} + \operatorname{TableTEDS}}{3}.
\end{equation}$$ ROEdit is reported separately and does not enter Overall. Equation 14 defines the PureDocBench mean Overall across the three tracks: $$\begin{equation}
  \mathrm{Avg}_3 = \frac{\operatorname{Overall}_{\mathrm{clean}} + \operatorname{Overall}_{\mathrm{digital}} + \operatorname{Overall}_{\mathrm{real}}}{3}.
\end{equation}$$

#### Baselines.

We compare against three complementary classes of document parsing systems: general-purpose VLMs, pipeline-based parsers, and specialized end-to-end OCR models. This grouping separates general multimodal scale, modular parsing, and document-specific end-to-end specialization. The end-to-end group includes FD-RL \[65\], which uses format-decoupled reinforcement learning. Among the baselines, a superscript $*$ denotes a result produced with our evaluation pipeline under the stated benchmark protocol; unmarked results are taken from previous work.

## 4.2 Main Results

Table 2 reports the OmniDocBench v1.6 comparison. WeVisDoc-4B establishes a new state of the art among the compared end-to-end specialists, achieving 95.38 Overall and improving the previous leading result by 0.64 points. It also leads this series in TextEdit (0.036), FormulaCDM (96.81), TableTEDS_S (95.34), and ROEdit (0.125). WeVisDoc-2B delivers top-tier end-to-end performance with 95.06 Overall, together with 95.94 FormulaCDM, 93.03 TableTEDS, and 95.26 TableTEDS_S. These results place both scales on the leading end-to-end parsing frontier, with the 4B model setting the strongest aggregate result. Because OmniDocBench uses annotation-derived ground truth, this comparison is conditioned on the frozen v1.6 benchmark and evaluator revisions.

|  |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  |  |  |  |  |  |  |  |  |
| VLMs | InternVL3.5-241B \[52\] | 241B | 83.76 | 0.130 | 89.95 | 74.35 | 79.78 | 0.215 |
|  | Kimi K2.5 \[46\] | 1T | 84.53 | 0.107 | 83.50 | 80.76 | 84.00 | 0.211 |
|  | GPT-5.2 \[38\] | – | 86.59 | 0.114 | 88.21 | 82.95 | 87.93 | 0.193 |
|  | Qwen3-VL-235B \[1\] | 235B | 89.78 | <u>0.063</u> | 92.55 | 83.07 | 86.75 | 0.166 |
|  | Gemini 3 Flash \[9\] | – | 92.62 | 0.066 | 95.16 | <u>89.29</u> | **93.51** | 0.172 |
|  | Gemini 3 Pro \[14\] | – | <u>92.91</u> | 0.064 | **95.99** | 89.15 | <u>92.96</u> | <u>0.165</u> |
|  | Ovis2.6-30B-A3B \[32\] | 30B | **93.70** | **0.035** | <u>95.17</u> | **89.44** | 92.40 | **0.135** |
|  |  |  |  |  |  |  |  |  |
| systems | Dolphin-1.5 \[12\] | 0.3B | 86.52 | 0.094 | 87.49 | 81.43 | 84.82 | 0.167 |
|  | MonkeyOCR-pro-3B \[26\] | 3B | 88.57 | 0.074 | 88.74 | 84.35 | 88.62 | 0.189 |
|  | Dolphin-v2 \[13\] | 3B | 89.50 | 0.069 | 91.01 | 84.40 | 87.44 | 0.150 |
|  | OpenDoc-0.1B \[10\] | 0.1B | 90.67 | 0.049 | 93.02 | 83.88 | 87.45 | 0.140 |
|  | MinerU2.5 \[37\] | 1.2B | 93.04 | 0.045 | 95.77 | 87.88 | 91.47 | 0.130 |
|  | Youtu-Parsing \[21\] | 2.5B | 93.74 | 0.044 | 93.63 | 92.02 | 95.00 | **0.116** |
|  | PaddleOCR-VL-1.5 \[5\] | 0.9B | 94.93 | 0.038 | 96.89 | 91.67 | 94.37 | 0.130 |
|  | GLM-OCR \[11\] | 0.9B | 95.22 | 0.044 | 97.18 | 92.83 | 95.39 | 0.133 |
|  | MinerU2.5-Pro \[51\] | 1.2B | <u>95.75</u> | <u>0.036</u> | <u>97.45</u> | <u>93.42</u> | <u>95.92</u> | <u>0.120</u> |
|  | PaddleOCR-VL-1.6 \[61\] | 0.9B | **96.33** | **0.033** | **97.49** | **94.76** | **97.11** | 0.127 |
|  |  |  |  |  |  |  |  |  |
| specialists | Nanonets-OCR2 \[34\] | 3B | 83.20 | 0.108 | 80.35 | 80.10 | 85.26 | 0.211 |
|  | OCRFlux-3B \[4\] | 3B | 83.31 | 0.126 | 88.75 | 73.78 | 77.98 | 0.217 |
|  | POINTS-Reader \[30\] | 3B | 83.37 | 0.096 | 85.72 | 73.98 | 77.40 | 0.198 |
|  | Nanonets-OCR-s \[33\] | 3B | 83.61 | 0.108 | 81.46 | 80.18 | 84.51 | 0.213 |
|  | olmOCR-2-7B \[41\] | 7B | 85.51 | 0.106 | 88.84 | 78.32 | 82.81 | 0.223 |
|  | olmOCR \[40\] | 7B | 85.74 | 0.139 | 88.10 | 83.00 | 87.17 | 0.216 |
|  | DeepSeek-OCR \[54\] | 3B | 86.31 | 0.077 | 84.71 | 81.87 | 86.07 | 0.171 |
|  | OCRVerse \[66\] | 4B | 88.60 | 0.063 | 89.61 | 82.44 | 86.27 | 0.163 |
|  | UniRec-0.1B \[10\] | 0.1B | 88.91 | 0.088 | 92.14 | 83.40 | 86.79 | 0.146 |
|  | DeepSeek-OCR 2 \[55\] | 3B | 90.25 | 0.050 | 91.84 | 83.89 | 87.75 | 0.144 |
|  | dots.ocr \[25\] | 3B | 90.77 | 0.048 | 89.95 | 87.18 | 90.58 | 0.138 |
|  | FD-RL \[65\] | 4B | 91.21 | 0.055 | 92.92 | 86.22 | 90.92 | 0.145 |
|  | HunyuanOCR \[45\] | 1B | 92.03 | 0.048 | 88.60 | 92.37 | 93.99 | 0.138 |
|  | dots.mocr \[63\] | 3B | 92.57 | 0.042 | 92.09 | 89.78 | 92.92 | 0.133 |
|  | FireRed-OCR \[44\] | 2B | 93.26 | <u>0.037</u> | 95.44 | 88.04 | 91.06 | 0.131 |
|  | Logics-Parsing-v2 \[31\] | 4B | 93.33 | 0.041 | 95.65 | 88.42 | 91.98 | 0.137 |
|  | Qianfan-OCR \[8\] | 4B | 93.90 | 0.040 | 95.08 | 90.53 | 93.31 | 0.130 |
|  | Unlimited-OCR \[58\] | 3B-A0.5B | 93.92 | 0.042 | 95.79 | 90.16 | 93.32 | <u>0.129</u> |
|  | HunyuanOCR-1.5 \[24\] | 1B | 94.74 | 0.039 | 94.50 | **93.67** | 94.71 | <u>0.129</u> |
| 2-9 | WeVisDoc (Ours) | 2B | <u>95.06</u> | 0.038 | <u>95.94</u> | <u>93.03</u> | <u>95.26</u> | 0.130 |
|  | WeVisDoc (Ours) | 4B | **95.38** | **0.036** | **96.81** | 92.95 | **95.34** | **0.125** |

Table 2: Comparison of document parsing results on OmniDocBench v1.6. We report Overall together with text, formula, table, and reading-order metrics; our results are means over three inference runs. A superscript $*$ marks baseline results obtained with our evaluation pipeline, whereas unmarked baseline results are taken from previous work \[61, 24\]. Bold and underlining highlight the two leading results within each model series. Baseline rows are ordered by Overall from low to high; our models are reported separately at the end of the end-to-end series.

Table 3 reports the PureDocBench comparison. WeVisDoc-4B establishes the highest reported $\mathrm{Avg}_3$ at 75.54, exceeding the leading broad-domain baseline, Qwen3.5-122B-A10B, by 1.43 points. It also achieves the highest Overall scores on Clean (79.81) and Digital Degraded (77.74), while its 69.08 on Real Degraded advances the previous end-to-end state of the art by 1.44 points. WeVisDoc-2B delivers top-tier end-to-end performance with 73.86 $\mathrm{Avg}_3$, including 79.36 on Clean and 76.62 on Digital Degraded. Scaling from 2B to 4B yields gains of 0.45, 1.12, and 3.48 points on Clean, Digital Degraded, and Real Degraded, respectively, indicating that additional capacity is most beneficial under stronger appearance shifts.

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 4-8(lr)9-13(lr)14-18 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| MiniCPM-V-4.5 \[60\] | 8B | 46.26 | 51.81 | 0.439 | 45.97 | 53.36 | 0.481 | 49.38 | 0.461 | 42.79 | 51.50 | 0.489 | 37.59 | 0.583 | 32.01 | 39.06 | 0.552 |
| Step3-VL \[18\] | 10B | 50.48 | 53.65 | 0.496 | 53.41 | 57.16 | 0.509 | 52.74 | 0.516 | 53.62 | 56.15 | 0.529 | 45.06 | 0.579 | 45.42 | 47.66 | 0.573 |
| Qwen3.5-0.8B \[42\] | 0.8B | 55.99 | 60.77 | 0.376 | 54.39 | 65.54 | 0.500 | 59.28 | 0.386 | 54.22 | 62.22 | 0.510 | 47.93 | 0.498 | 44.60 | 48.98 | 0.557 |
| Qwen3-VL-2B \[1\] | 2B | 62.09 | 66.37 | 0.300 | 59.04 | 70.03 | 0.439 | 65.81 | 0.314 | 60.25 | 68.52 | 0.448 | 54.09 | 0.428 | 51.05 | 53.99 | 0.511 |
| Qwen3.5-2B \[42\] | 2B | 62.46 | 66.24 | 0.348 | 62.84 | 70.70 | 0.473 | 65.22 | 0.350 | 58.30 | 72.36 | 0.477 | 55.92 | 0.440 | 50.99 | 60.79 | 0.521 |
| Qwen3.5-35B-A3B \[42\] | 35B-A3B | 65.68 | 68.40 | 0.232 | 64.94 | 63.45 | 0.374 | 68.04 | 0.245 | 64.78 | 63.86 | 0.379 | 60.59 | 0.310 | 59.68 | 53.07 | 0.419 |
| Qwen3.5-397B-A17B \[42\] | 397B-A17B | 66.72 | 69.12 | 0.233 | 65.26 | 65.40 | <u>0.366</u> | 68.34 | 0.244 | 63.91 | 65.53 | 0.376 | 62.70 | 0.287 | 60.70 | 56.12 | 0.399 |
| Qwen3-VL-4B \[1\] | 4B | 67.50 | 72.04 | 0.262 | 65.10 | 77.17 | 0.418 | 70.84 | 0.272 | 63.54 | 76.13 | 0.425 | 59.61 | 0.378 | 55.15 | 61.47 | 0.480 |
| Qwen3-VL-8B \[1\] | 8B | 69.07 | 72.44 | 0.261 | 65.10 | 78.35 | 0.411 | 72.03 | 0.266 | 64.88 | 77.82 | 0.409 | 62.73 | 0.342 | 55.55 | 66.81 | 0.448 |
| Qwen3.5-27B \[42\] | 27B | 69.57 | 72.07 | <u>0.227</u> | 66.36 | 72.51 | **0.362** | 70.73 | <u>0.236</u> | 64.61 | 71.17 | <u>0.367</u> | 65.92 | <u>0.283</u> | 61.23 | 64.82 | <u>0.390</u> |
| Qwen3.5-4B \[42\] | 4B | 69.82 | 73.45 | 0.276 | **69.96** | 78.02 | 0.410 | 72.53 | 0.281 | **68.88** | 76.78 | 0.412 | 63.47 | 0.380 | 61.27 | 67.17 | 0.477 |
| Kimi-K2.6 \[35\] | 1T-A32B | 70.10 | 72.32 | 0.303 | 66.93 | <u>80.30</u> | 0.466 | 69.95 | 0.322 | 64.69 | 77.31 | 0.475 | 68.02 | 0.335 | <u>62.44</u> | 75.14 | 0.481 |
| Gemini-3.1-Pro \[15\] | – | 70.43 | 70.04 | 0.306 | 65.63 | 75.08 | 0.409 | 69.28 | 0.322 | 65.81 | 74.24 | 0.417 | **71.98** | 0.300 | **68.62** | **77.26** | **0.386** |
| Qwen3.5-9B \[42\] | 9B | <u>70.89</u> | <u>73.87</u> | 0.254 | 67.60 | 79.39 | 0.388 | <u>73.34</u> | 0.260 | 67.00 | <u>79.01</u> | 0.396 | 65.45 | 0.332 | 60.91 | 68.59 | 0.437 |
| Qwen3.5-122B-A10B \[42\] | 122B-A10B | **74.11** | **76.14** | **0.226** | <u>67.96</u> | **83.03** | 0.375 | **76.34** | **0.220** | <u>67.82</u> | **83.21** | **0.366** | <u>69.85</u> | **0.281** | 62.19 | <u>75.44</u> | 0.401 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| OpenDoc-0.1B \[10\] | 0.1B | 52.34 | 60.28 | 0.411 | 53.09 | 68.86 | 0.519 | 52.46 | 0.501 | 48.41 | 59.04 | 0.577 | 44.27 | 0.547 | 38.46 | 49.06 | 0.603 |
| MonkeyOCR-pro-1.2B \[26\] | 1.2B | 53.54 | 61.09 | 0.358 | 47.43 | 71.60 | 0.498 | 55.72 | 0.416 | 43.91 | 64.83 | 0.529 | 43.82 | 0.556 | 36.94 | 50.07 | 0.609 |
| MonkeyOCR-pro-3B \[26\] | 3B | 55.37 | 62.23 | 0.346 | 48.46 | 72.83 | 0.492 | 57.40 | 0.397 | 45.57 | 66.32 | 0.526 | 46.49 | 0.511 | 38.18 | 52.43 | 0.600 |
| Dolphin-v2 \[13\] | 3B | 57.02 | 65.90 | 0.342 | 59.80 | 72.12 | 0.429 | 60.24 | 0.393 | 52.20 | 67.86 | 0.461 | 44.92 | 0.553 | 39.98 | 50.04 | 0.558 |
| GLM-OCR \[11\] | 0.9B | 63.34 | 68.65 | 0.314 | 57.89 | 79.44 | 0.470 | 63.06 | 0.383 | 53.23 | 74.21 | 0.520 | 58.31 | 0.433 | 50.34 | 67.83 | 0.543 |
| Dolphin-1.5 \[12\] | 0.3B | 64.15 | 72.51 | 0.260 | 62.78 | 80.75 | 0.383 | 65.37 | 0.347 | 57.96 | 72.83 | 0.441 | 54.59 | 0.459 | 46.93 | 62.75 | 0.507 |
| PaddleOCR-VL-1.5 \[5\] | 0.9B | 66.75 | 73.01 | 0.266 | 63.53 | <u>82.12</u> | 0.428 | 66.73 | 0.339 | 58.03 | <u>76.07</u> | 0.478 | 60.50 | 0.398 | <u>54.00</u> | <u>67.33</u> | 0.510 |
| PaddleOCR-VL-1.6 \[61\] | 0.9B | 66.98 | 72.15 | 0.263 | 64.80 | 77.92 | 0.422 | 67.17 | 0.314 | <u>61.53</u> | 71.35 | 0.455 | <u>61.63</u> | 0.383 | **56.44** | 66.71 | 0.500 |
| MinerU2.5 \[37\] | 1.2B | 67.66 | 74.90 | **0.184** | 62.08 | 81.04 | **0.327** | 68.92 | **0.245** | 56.99 | 74.24 | **0.374** | 59.15 | <u>0.370</u> | 49.01 | 65.41 | <u>0.446</u> |
| Youtu-Parsing \[21\] | 2.5B | <u>68.32</u> | <u>75.02</u> | 0.230 | **67.34** | 80.74 | 0.358 | <u>69.66</u> | <u>0.270</u> | 61.44 | 74.49 | 0.388 | 60.29 | **0.360** | 52.20 | 64.69 | **0.430** |
| MinerU2.5-Pro \[51\] | 1.2B | **70.07** | **75.87** | <u>0.222</u> | <u>65.14</u> | **84.68** | <u>0.346</u> | **71.77** | 0.272 | **61.79** | **80.73** | <u>0.378</u> | **62.56** | 0.375 | 52.70 | **72.47** | <u>0.446</u> |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| OCRFlux-3B \[4\] | 3B | 42.06 | 47.14 | 0.454 | 38.35 | 48.46 | 0.424 | 41.82 | 0.486 | 31.90 | 42.17 | 0.437 | 37.21 | 0.559 | 32.65 | 34.87 | 0.491 |
| DeepSeek-OCR \[54\] | 3B | 46.98 | 53.50 | 0.419 | 45.39 | 57.06 | 0.514 | 46.95 | 0.478 | 39.99 | 48.64 | 0.548 | 40.48 | 0.537 | 34.04 | 41.12 | 0.575 |
| UniRec-0.1B \[10\] | 0.1B | 48.59 | 58.91 | 0.422 | 51.31 | 67.60 | 0.526 | 52.42 | 0.501 | 48.37 | 59.04 | 0.578 | 34.44 | 0.658 | 30.97 | 38.16 | 0.685 |
| POINTS-Reader \[30\] | 3B | 49.24 | 53.78 | 0.405 | 55.27 | 46.53 | 0.542 | 51.24 | 0.431 | 52.49 | 44.38 | 0.544 | 42.69 | 0.517 | 41.60 | 38.14 | 0.575 |
| DeepSeek-OCR 2 \[55\] | 3B | 49.51 | 55.53 | 0.354 | 46.00 | 56.01 | 0.466 | 49.41 | 0.412 | 40.78 | 48.67 | 0.493 | 43.60 | 0.486 | 37.30 | 42.06 | 0.533 |
| Qianfan-OCR \[8\] | 4B | 51.04 | 57.22 | 0.370 | 49.79 | 58.83 | 0.443 | 50.85 | 0.438 | 44.41 | 51.96 | 0.485 | 45.06 | 0.494 | 39.08 | 45.53 | 0.509 |
| olmOCR \[40\] | 7B | 55.90 | 62.56 | 0.388 | 58.69 | 67.77 | 0.466 | 57.84 | 0.436 | 55.44 | 61.66 | 0.499 | 47.30 | 0.542 | 46.26 | 49.80 | 0.568 |
| Nanonets-OCR2 \[34\] | 3B | 58.36 | 64.83 | 0.254 | 44.98 | 74.94 | 0.377 | 61.23 | 0.307 | 45.40 | 68.97 | 0.408 | 49.03 | 0.435 | 35.50 | 55.09 | 0.468 |
| HunyuanOCR \[45\] | 1B | 60.56 | 65.61 | 0.269 | 55.74 | 68.02 | 0.382 | 61.49 | 0.308 | 51.62 | 63.68 | 0.400 | 54.58 | 0.421 | 48.30 | 57.54 | 0.459 |
| Unlimited-OCR \[58\] | 3B-A0.5B | 62.76 | 71.28 | 0.248 | 62.68 | 75.95 | 0.374 | 63.62 | 0.317 | 54.91 | 67.71 | 0.418 | 53.39 | 0.440 | 46.89 | 57.22 | 0.470 |
| olmOCR-2-7B \[41\] | 7B | 63.78 | 69.36 | 0.284 | 56.89 | 79.59 | 0.358 | 65.87 | 0.318 | 54.57 | 74.81 | 0.378 | 56.10 | 0.417 | 48.79 | 61.25 | 0.439 |
| dots.ocr \[25\] | 3B | 64.55 | 72.01 | 0.248 | 61.37 | 79.51 | 0.379 | 65.95 | 0.307 | 56.67 | 71.86 | 0.417 | 55.68 | 0.403 | 47.70 | 59.63 | 0.467 |
| Nanonets-OCR-s \[33\] | 3B | 65.37 | 71.26 | 0.271 | 62.20 | 78.65 | 0.388 | 66.56 | 0.307 | 58.31 | 72.09 | 0.409 | 58.28 | 0.417 | 53.63 | 62.87 | 0.467 |
| FireRed-OCR \[44\] | 2B | 65.57 | 70.81 | 0.287 | 63.86 | 77.23 | 0.396 | 68.49 | 0.319 | 62.64 | 74.77 | 0.422 | 57.42 | 0.415 | 51.60 | 62.16 | 0.474 |
| HunyuanOCR-1.5 \[24\] | 1B | 68.79 | 73.98 | 0.243 | 68.69 | 77.55 | 0.391 | 70.81 | 0.271 | 66.68 | 72.87 | 0.407 | 61.59 | 0.365 | 57.50 | 63.81 | 0.461 |
| OCRVerse \[66\] | 4B | 69.40 | 73.18 | 0.273 | 63.78 | 83.09 | 0.393 | 71.36 | 0.302 | 63.95 | 80.36 | 0.415 | 63.66 | 0.363 | 57.03 | 70.30 | 0.452 |
| dots.mocr \[63\] | 3B | 70.39 | 76.27 | **0.151** | 66.23 | 77.65 | **0.273** | 73.16 | **0.198** | 64.32 | 74.95 | **0.309** | 61.73 | 0.312 | 54.39 | 61.97 | <u>0.393</u> |
| Logics-Parsing-v2 \[31\] | 4B | 72.61 | 76.35 | 0.213 | 67.67 | 82.67 | 0.342 | 73.85 | 0.248 | 67.33 | 79.02 | 0.375 | <u>67.64</u> | <u>0.304</u> | <u>61.65</u> | 71.64 | 0.416 |
| FD-RL \[65\] | 4B | <u>73.92</u> | 78.38 | <u>0.193</u> | 68.21 | 86.22 | <u>0.334</u> | 76.33 | <u>0.214</u> | 67.16 | 83.22 | <u>0.350</u> | 67.04 | **0.298** | 58.82 | 72.08 | **0.391** |
| WeVisDoc (Ours) | 2B | 73.86 | <u>79.36</u> | 0.214 | <u>71.63</u> | <u>87.79</u> | 0.347 | <u>76.62</u> | 0.247 | <u>70.74</u> | <u>83.84</u> | 0.370 | 65.60 | 0.361 | 58.90 | <u>74.05</u> | 0.437 |
| WeVisDoc (Ours) | 4B | **75.54** | **79.81** | 0.213 | **71.90** | **88.81** | 0.340 | **77.74** | 0.241 | **71.31** | **85.99** | 0.361 | **69.08** | 0.336 | **63.14** | **77.64** | 0.416 |

Table 3: Three-track leaderboard on PureDocBench. Each track reports Overall (Ovr), TextEdit (TxE), FormulaCDM (FCM), TableTEDS (TDS), and ROEdit; our results are means over three inference runs. $\mathrm{Avg}_3$ is the mean of the three track-level Overall scores. A superscript $*$ marks baseline results obtained with our evaluation pipeline, whereas unmarked baseline results are taken from previous work \[27\]. Bold and underlining highlight the two leading results within each model series. Baseline rows are ordered by $\mathrm{Avg}_3$ from low to high; our models are reported separately at the end of the end-to-end series.

## 4.3 Effect of Stage II Capability-Aware Refinement

We assess the aggregate effect of the complete capability-refinement stage by comparing the checkpoints obtained after broad-coverage Stage I training with their Stage II continuations at both model scales. Within each scale, the backbone, output representation, and evaluation protocol are held constant. Stage II nevertheless combines continued optimization, residual-aware allocation, curated hard examples, targeted additions, and replay, so this comparison does not isolate the contribution of any individual component. Accordingly, “stage-wise ablation” in Table 4 refers to comparing the model before and after the complete Stage II protocol rather than to a component-wise ablation. Each entry is the mean of the three reported inference runs.

|  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|
| 4-7 |  |  |  |  |  |  |
| 2B | Stage I: broad coverage | 93.50 | 78.90 | 74.24 | 63.23 | 72.12 |
| 2B | Stage II: capability-aware refinement | **95.06** | **79.36** | **76.62** | **65.60** | **73.86** |
|  | Gain | $+1.56$ | $+0.46$ | $+2.38$ | $+2.37$ | $+1.74$ |
| 4B | Stage I: broad coverage | 94.22 | 79.32 | 75.19 | 65.05 | 73.19 |
| 4B | Stage II: capability-aware refinement | **95.38** | **79.81** | **77.74** | **69.08** | **75.54** |
|  | Gain | $+1.16$ | $+0.49$ | $+2.55$ | $+4.03$ | $+2.35$ |

Table 4: Stage-wise ablation at both model scales. Values are Overall scores averaged over three inference runs; $\mathrm{Avg}_3$ is the mean over the three PureDocBench tracks. Gains are computed as Stage II minus Stage I using the displayed two-decimal scores.

At both scales, Stage II improves OmniDocBench Overall and all three PureDocBench tracks. The 2B model gains 1.56 points on OmniDocBench and 1.74 points in $\mathrm{Avg}_3$, while the 4B model gains 1.16 and 2.35 points, respectively. Improvements are largest on Digital Degraded ($+2.38$ and $+2.55$ for 2B and 4B) and Real Degraded ($+2.37$ and $+4.03$). Clean performance changes by only $+0.46$ at 2B and $+0.49$ at 4B. This pattern is consistent with the intended emphasis of Stage II on distributional tails and acquisition-induced appearance shifts, but the stage-wise comparison does not isolate residual-aware allocation from the other Stage II interventions.

Stage-wise qualitative comparisons that localize representative structural and recognition errors are provided in Appendix [app:stage-case-studies]. In particular, Figure 12(b) shows the correction of a name transcription error and the restoration of formula serialization in a photographed Chinese contract. Additional end-to-end predictions across general, formula-rich, table-rich, and scanned or photographed documents are provided in Appendix [app:multiscene-case-studies].

# 5 Conclusion and Future Work

We have presented WeVisDoc, a data-centric framework for specializing end-to-end document parsers through semantic coverage, structure-preserving degradation, and capability-aware refinement. Instantiated at 2B and 4B scales, WeVisDoc achieves Overall scores of 95.06 and 95.38 on OmniDocBench v1.6 and $\mathrm{Avg}_3$ scores of 73.86 and 75.54 on PureDocBench. The 4B model establishes state-of-the-art performance among the compared end-to-end parsers across all four settings, while the 2B model delivers top-tier performance at half the parameter count. Stage-wise comparisons show consistent gains after the complete capability-refinement stage, although they do not isolate its individual interventions. Together, these results support treating the training mixture as a measurable interface between corpus coverage and model capability rather than as a static collection of datasets.

The current evidence remains bounded by benchmark coverage and by the fidelity of synthetic degradations. Although the 4B model establishes a new end-to-end state of the art on Real Degraded pages, handwriting, historical scans, severely damaged documents, and broader acquisition conditions remain insufficiently measured. Residual rebalancing also depends on the probe set, representation model, clustering choices, and evaluator, and introduces additional computation. Future work will therefore prioritize broader authentic acquisition data, more stable and interpretable capability estimation, and lower-cost mixture updates, alongside evaluation across additional languages and document domains. High-stakes deployment should continue to pair model outputs with provenance controls and appropriate human review.

## References

[1] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, et al. technical report. *arXiv preprint arXiv:2511.21631*, 2025.

[2] Yoshua Bengio, Jérôme Louradour, Ronan Collobert, and Jason Weston. Curriculum learning. In *Proceedings of the 26th annual international conference on machine learning*, pages 41–48, 2009.

[3] Lukas Blecher, Guillem Cucurull Preixens, Thomas Scialom, and Robert Stojnic. : Neural optical understanding for academic documents. In *International Conference on Learning Representations*, 2024.

[4] ChatDOC Team. . <https://huggingface.co/ChatDOC/OCRFlux-3B>, 2025. Hugging Face model card.

[5] Cheng Cui, Ting Sun, Suyin Liang, Tingquan Gao, Zelun Zhang, Jiaxuan Liu, Xueqing Wang, Changda Zhou, Hongen Liu, Manhui Lin, et al. : Towards a multi-task 0.9b VLM for robust in-the-wild document parsing. *arXiv preprint arXiv:2601.21957*, 2026.

[6] Sagnik Das, Ke Ma, Zhixin Shu, Dimitris Samaras, and Roy Shilkrot. : Single-image document unwarping with stacked 3D and 2D regression networks. In *2019 IEEE/CVF International Conference on Computer Vision (ICCV)*, pages 131–140. IEEE, 2019.

[7] Shizhe Diao, Yu Yang, Yonggan Fu, Xin Dong, Dan Su, Markus Kliegl, Zijia Chen, Peter Belcak, Yoshi Suhara, Hongxu Yin, et al. : Clustering-based iterative data mixture bootstrapping for language model pre-training. In *Advances in Neural Information Processing Systems*, volume 38, 2025. .

[8] Daxiang Dong, Mingming Zheng, Dong Xu, Chunhua Luo, Bairong Zhuang, Yuxuan Li, Ruoyun He, Haoran Wang, Wenyu Zhang, Wenbo Wang, Yicheng Wang, Xue Xiong, Ayong Zheng, Xiaoying Zuo, Ziwei Ou, Jingnan Gu, Quanhao Guo, Jianmin Wu, Dawei Yin, and Dou Shen. Qianfan-ocr: A unified end-to-end model for document intelligence, 2026. URL <https://arxiv.org/abs/2603.13398>.

[9] Tulsee Doshi. : Frontier intelligence built for speed. <https://blog.google/products-and-platforms/products/gemini/gemini-3-flash/>, December 2025. Google Blog post, on behalf of the Gemini team.

[10] Yongkun Du, Zhineng Chen, Yazhen Xie, Weikang Bai, Hao Feng, Wei Shi, Yuchen Su, Can Huang, and Yu-Gang Jiang. Unirec-0.1b: Unified text and formula recognition with 0.1b parameters. *arXiv preprint arXiv:2512.21095*, 2025.

[11] Shuaiqi Duan, Yadong Xue, Weihan Wang, Zhe Su, Huan Liu, Sheng Yang, Guobing Gan, Guo Wang, Zihan Wang, Shengdong Yan, Dexin Jin, Yuxuan Zhang, Guohong Wen, Yanfeng Wang, Yutao Zhang, Xiaohan Zhang, Wenyi Hong, Yukuo Cen, Da Yin, Bin Chen, Wenmeng Yu, Xiaotao Gu, and Jie Tang. Glm-ocr technical report, 2026. URL <https://arxiv.org/abs/2603.10910>.

[12] Hao Feng, Shu Wei, Xiang Fei, Wei Shi, Yingdong Han, Lei Liao, Jinghui Lu, Binghong Wu, Qi Liu, Chunhui Lin, et al. : Document image parsing via heterogeneous anchor prompting. In *Findings of the Association for Computational Linguistics: ACL 2025*, pages 21919–21936, 2025.

[13] Hao Feng, Wei Shi, Ke Zhang, Xiang Fei, Lei Liao, Dingkang Yang, Yongkun Du, Xuecheng Wu, Jingqun Tang, Yang Liu, Hong Chen, and Can Huang. : Universal document parsing via scalable anchor prompting. *arXiv preprint arXiv:2602.05384*, 2026. URL <https://arxiv.org/abs/2602.05384>.

[14] Gemini Team. A new era of intelligence with Gemini 3. <https://blog.google/products-and-platforms/products/gemini/gemini-3/>, November 2025. Google Blog post.

[15] Gemini Team. : A smarter model for your most complex tasks. <https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-1-pro/>, February 2026. Google Blog post.

[16] Alexander Groleau, Kok Wei Chee, Stefan Larson, Samay Maini, and Jonathan Boarman. : A data augmentation library for document images. In *International Conference on Document Analysis and Recognition*, pages 384–401. Springer, 2023.

[17] Anwen Hu, Haiyang Xu, Jiabo Ye, Ming Yan, Liang Zhang, Bo Zhang, Ji Zhang, Qin Jin, Fei Huang, and Jingren Zhou. : Unified structure learning for OCR-free document understanding. In *Findings of the Association for Computational Linguistics: EMNLP 2024*, pages 3096–3120, 2024.

[18] Ailin Huang, Chengyuan Yao, Chunrui Han, Fanqi Wan, Hangyu Guo, Haoran Lv, Hongyu Zhou, Jia Wang, Jian Zhou, Jianjian Sun, Jingcheng Hu, Kangheng Lin, Liang Zhao, Mitt Huang, Song Yuan, Wenwen Qu, Xiangfeng Wang, Yanlin Lai, Yingxiu Zhao, Yinmin Zhang, Yukang Shi, Yuyang Chen, Zejia Weng, Ziyang Meng, Ang Li, Aobo Kong, Bo Dong, Changyi Wan, David Wang, Di Qi, Dingming Li, En Yu, Guopeng Li, Haiquan Yin, Han Zhou, Hanshan Zhang, Haolong Yan, Hebin Zhou, Hongbo Peng, Jiaran Zhang, Jiashu Lv, Jiayi Fu, Jie Cheng, Jie Zhou, Jisheng Yin, Jingjing Xie, Jingwei Wu, Jun Zhang, Junfeng Liu, Kaijun Tan, Kaiwen Yan, Liangyu Chen, Lina Chen, Mingliang Li, Qian Zhao, Quan Sun, Shaoliang Pang, Shengjie Fan, Shijie Shang, Siyuan Zhang, Tianhao You, Wei Ji, Wuxun Xie, Xiaobo Yang, Xiaojie Hou, Xiaoran Jiao, Xiaoxiao Ren, Xiangwen Kong, Xin Huang, Xin Wu, Xing Chen, Xinran Wang, Xuelin Zhang, Yana Wei, Yang Li, Yanming Xu, Yeqing Shen, Yuang Peng, Yue Peng, Yu Zhou, Yusheng Li, Yuxiang Yang, Yuyang Zhang, Zhe Xie, Zhewei Huang, Zhenyi Lu, Zhimin Fan, Zihui Cheng, Daxin Jiang, Qi Han, Xiangyu Zhang, Yibo Zhu, and Zheng Ge. Step3-vl-10b technical report. *arXiv preprint arXiv: 2601.09668*, 2026.

[19] Zuming Huang, Jun Huang, Kexuan Ren, Baode Wang, Weizhen Li, Jianming Feng, Yu Wang, Yichen Yao, Shijun Lin, Yige Tang, et al. technical report. *arXiv preprint arXiv:2607.07836*, 2026.

[20] Geewook Kim, Teakgyu Hong, Moonbin Yim, JeongYeon Nam, Jinyoung Park, Jinyeong Yim, Wonseok Hwang, Sangdoo Yun, Dongyoon Han, and Seunghyun Park. -free document understanding transformer. In *European Conference on Computer Vision*, pages 498–517. Springer, 2022.

[21] Tencent Youtu Lab. Youtu-parsing: Perception, structuring and recognition via high-parallelism decoding. *arXiv preprint arXiv:2601.20430*, 2026. URL <https://arxiv.org/abs/2601.20430>.

[22] Kenton Lee, Mandar Joshi, Iulia Raluca Turc, Hexiang Hu, Fangyu Liu, Julian Martin Eisenschlos, Urvashi Khandelwal, Peter Shaw, Ming-Wei Chang, and Kristina Toutanova. : Screenshot parsing as pretraining for visual language understanding. In *International Conference on Machine Learning*, pages 18893–18912. PMLR, 2023.

[23] Gengluo Li, Pengyuan Lyu, Chengquan Zhang, Huawen Shen, Liang Wu, Xingyu Wan, Gangyan Zeng, Han Hu, Can Ma, and Yu Zhou. Towards real-world document parsing via realistic scene synthesis and document-aware training. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 23709–23719, 2026.

[24] Gengluo Li, Xingyu Wan, Shangpin Peng, Weinong Wang, Hao Feng, Yongkun Du, Binghong Wu, Zheng Ruan, Zhiqiong Lu, Liang Wu, et al. : Making lightweight OCR VLMs faster and better. *arXiv preprint arXiv:2607.04884*, 2026.

[25] Yumeng Li, Guang Yang, Hao Liu, Bowen Wang, and Colin Zhang. : Multilingual document layout parsing in a single vision-language model. *arXiv preprint arXiv:2512.02498*, 2025.

[26] Zhang Li, Yuliang Liu, Qiang Liu, Zhiyin Ma, Ziyang Zhang, Shuo Zhang, Biao Yang, Zidun Guo, Jiarui Zhang, Xinyu Wang, et al. : Document parsing with a structure-recognition-relation triplet paradigm. *arXiv preprint arXiv:2506.05218*, 2025.

[27] Zhiheng Li, Zongyang Ma, Jiaxian Chen, Jianing Zhang, Zhaolong Su, Yutong Zhang, Zhiyin Yu, Ruiqi Liu, Xiaolei Lv, Bo Li, et al. How far is document parsing from solved? PureDocBench: A source-traceable benchmark across clean, degraded, and real-world settings. *arXiv preprint arXiv:2605.07492*, 2026.

[28] Zhenghao Lin, Zhibin Gou, Yeyun Gong, Xiao Liu, Yelong Shen, Ruochen Xu, Chen Lin, Yujiu Yang, Jian Jiao, Nan Duan, et al. : Not all tokens are what you need for pretraining. In *Advances in Neural Information Processing Systems*, volume 37, 2024. .

[29] Evan Z Liu, Behzad Haghgoo, Annie S Chen, Aditi Raghunathan, Pang Wei Koh, Shiori Sagawa, Percy Liang, and Chelsea Finn. Just train twice: Improving group robustness without training group information. In *International conference on machine learning*, pages 6781–6792. PMLR, 2021.

[30] Yuan Liu, Zhongyin Zhao, Le Tian, Haicheng Wang, Xubing Ye, Yangxiu You, Zilin Yu, Chuhan Wu, Xiao Zhou, Yang Yu, and Jie Zhou. Points-reader: Distillation-free adaptation of vision-language models for document conversion. *arXiv preprint arXiv:2509.01215*, 2025.

[31] Logics-MLLM Team. . <https://huggingface.co/Logics-MLLM/Logics-Parsing-v2>, 2026. Hugging Face model card.

[32] Shiyin Lu, Yang Li, Yu Xia, Yuwei Hu, Shanshan Zhao, Yanqing Ma, Zhichao Wei, Yinglun Li, Lunhao Duan, Jianshan Zhao, Yuxuan Han, Haijun Li, Wanying Chen, Junke Tang, Chengkun Hou, Zhixing Du, Tianli Zhou, Wenjie Zhang, Huping Ding, Jiahe Li, Wen Li, Gui Hu, Yiliang Gu, Siran Yang, Jiamang Wang, Hailong Sun, Yibo Wang, Hui Sun, Jinlong Huang, Yuping He, Shengze Shi, Weihong Zhang, Guodong Zheng, Junpeng Jiang, Sensen Gao, Yi-Feng Wu, Sijia Chen, Yuhui Chen, Qing-Guo Chen, Zhao Xu, Weihua Luo, and Kaifu Zhang. Ovis2.5 technical report. *arXiv preprint arXiv: 2508.11737*, 2025.

[33] Souvik Mandal, Ashish Talewar, Paras Ahuja, and Prathamesh Juvatkar. Nanonets-ocr-s: A model for transforming documents into structured markdown with intelligent content recognition and semantic tagging, 2025.

[34] Souvik Mandal, Ashish Talewar, Siddhant Thakuria, Paras Ahuja, and Prathamesh Juvatkar. : A model for transforming documents into structured markdown with intelligent content recognition and semantic tagging. <https://huggingface.co/nanonets/Nanonets-OCR2-3B>, 2025. Hugging Face model card.

[35] Moonshot AI. . <https://huggingface.co/moonshotai/Kimi-K2.6>, 2026. Hugging Face model card.

[36] Ahmed Nassar, Matteo Omenetti, Maksym Lysak, Nikolaos Livathinos, Christoph Auer, Lucas Morin, Rafael Teixeira de Lima, Yusik Kim, A Said Gurbuz, Michele Dolfi, et al. : An ultra-compact vision-language model for end-to-end multi-modal document conversion. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 21972–21983, 2025.

[37] Junbo Niu, Zheng Liu, Zhuangcheng Gu, Bin Wang, Linke Ouyang, Zhiyuan Zhao, Tao Chu, Tianyao He, Fan Wu, Qintong Zhang, et al. : A decoupled vision-language model for efficient high-resolution document parsing. In *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 6: Industry Track)*, pages 13–42. Association for Computational Linguistics, 2026. .

[38] OpenAI. Introducing GPT-5.2. <https://openai.com/index/introducing-gpt-5-2/>, December 2025. OpenAI Blog post.

[39] Linke Ouyang, Yuan Qu, Hongbin Zhou, Jiawei Zhu, Rui Zhang, Qunshu Lin, Bin Wang, Zhiyuan Zhao, Man Jiang, Xiaomeng Zhao, et al. : Benchmarking diverse PDF document parsing with comprehensive annotations. In *2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 24838–24848. IEEE, 2025.

[40] Jake Poznanski, Jon Borchardt, Jason Dunkelberger, Regan Huff, Daniel Lin, Aman Rangapur, Christopher Wilhelm, Kyle Lo, and Luca Soldaini. , 2025. URL <https://arxiv.org/abs/2502.18443>.

[41] Jake Poznanski, Luca Soldaini, and Kyle Lo. olmocr 2: Unit test rewards for document ocr, 2025. URL <https://arxiv.org/abs/2510.19817>.

[42] Qwen Team. : Towards native multimodal agents, February 2026. URL <https://qwen.ai/blog?id=qwen3.5>.

[43] Ozan Sener and Silvio Savarese. Active learning for convolutional neural networks: A core-set approach. In *International Conference on Learning Representations*, 2018.

[44] Xiaohongshu Inc. Super Intelligence Team. Firered-ocr technical report. *arXiv preprint arXiv:2603.01840*, 2026. URL <https://arxiv.org/abs/2603.01840>.

[45] Hunyuan Vision Team, Pengyuan Lyu, Xingyu Wan, Gengluo Li, Shangpin Peng, Weinong Wang, Liang Wu, Huawen Shen, Yu Zhou, Canhui Tang, Qi Yang, Qiming Peng, Bin Luo, Hower Yang, Xinsong Zhang, Jinnian Zhang, Houwen Peng, Hongming Yang, Senhao Xie, Longsha Zhou, Ge Pei, Binghong Wu, Rui Yan, Kan Wu, Jieneng Yang, Bochao Wang, Kai Liu, Jianchen Zhu, Jie Jiang, Linus, Han Hu, and Chengquan Zhang. . *arXiv preprint arXiv:2511.19575*, 2025.

[46] Kimi Team, Tongtong Bai, Yifan Bai, Yiping Bao, S. H. Cai, Yuan Cao, Ziwei Chai, Y. Charles, H. S. Che, Cheng Chen, Guanduo Chen, Huarong Chen, Jia Chen, Jianlong Chen, Jun Chen, Kefan Chen, Liang Chen, Ruijue Chen, Xinhao Chen, Yanru Chen, Yanxu Chen, Yicun Chen, Yimin Chen, Yingjiang Chen, Yuankun Chen, Yujie Chen, Yutian Chen, Zhirong Chen, Ziwei Chen, Dazhi Cheng, Yean Cheng, Minghan Chu, Jialei Cui, Jiaqi Deng, Muxi Diao, Hao Ding, Mengfan Dong, Mengnan Dong, Yuxin Dong, Yuhao Dong, Angang Du, Chenzhuang Du, Dikang Du, Lingxiao Du, Yulun Du, Yu Fan, Shengjun Fang, Qiulin Feng, Yichen Feng, Garimugai Fu, Kelin Fu, Hongcheng Gao, Tong Gao, Yuyao Ge, Shangyi Geng, Chengyang Gong, Xiaochen Gong, Zhuoma Gongque, Qizheng Gu, Xinran Gu, Yicheng Gu, Longyu Guan, Shuhao Guan, Yuanying Guo, Xiaoru Hao, Dailan He, Tianhong He, Weiran He, Wenyang He, Yibo He, Yunjia He, Chao Hong, Hao Hu, Jiaxi Hu, Yangyang Hu, Zhenxing Hu, Ke Huang, Ruiyuan Huang, Weixiao Huang, Zhiqi Huang, Chaobo Jia, Tao Jiang, Zhejun Jiang, Xinyi Jin, Yu Jing, Guokun Lai, Aidi Li, C. Li, Cheng Li, Fang Li, Guanghe Li, Guanyu Li, Haitao Li, Haoyang Li, Jia Li, Jingwei Li, Junxiong Li, Lincan Li, Mo Li, Weihong Li, Wentao Li, Xinhang Li, Xinhao Li, Yang Li, Yanhao Li, Yiwei Li, Yuxiao Li, Zhaowei Li, Zhaoxi Li, Zheming Li, Weilong Liao, Jiawei Lin, Xiaohan Lin, Yibo Lin, Zhishan Lin, Zichao Lin, Cheng Liu, Chenyu Liu, Hongzhang Liu, Liang Liu, Shaowei Liu, Shudong Liu, Shuran Liu, Tianwei Liu, Tianyu Liu, Weizhou Liu, Xiangyan Liu, Yangyang Liu, Yanming Liu, Yibo Liu, Yuanxin Liu, Zhengying Liu, Zhongnuo Liu, Enzhe Lu, Haoyu Lu, Zhiyuan Lu, G. Luo, Junyu Luo, Tongxu Luo, Yashuo Luo, Long Ma, Shaoguang Mao, Yuan Mei, Xin Men, Fanqing Meng, Zhiyong Meng, Yibo Miao, Minqing Ni, Kun Ouyang, Siyuan Pan, Bo Pang, Yuchao Qian, Ruoyu Qin, Zeyu Qin, Jiezhong Qiu, Bowen Qu, Zeyu Shang, Youbo Shao, Tianxiao Shen, Zhennan Shen, Juanfeng Shi, Lidong Shi, Shengyuan Shi, Feifan Song, Pengwei Song, Tianhui Song, Xiaoxi Song, Hongjin Su, Jianlin Su, Zhaochen Su, Lin Sui, Jinsong Sun, Junyao Sun, Tongyu Sun, Flood Sung, Yunpeng Tai, Chuning Tang, Heyi Tang, Xiaojuan Tang, Zhengyang Tang, Jiawen Tao, Shiyuan Teng, Chaoran Tian, Pengfei Tian, Bowen Wang, Chensi Wang, Chuang Wang, Congcong Wang, Dingkun Wang, Dinglu Wang, Dongliang Wang, Feng Wang, Hailong Wang, Haiming Wang, Hao Wang, Hengzhi Wang, Huaqing Wang, Hui Wang, Jiahao Wang, Jinhong Wang, Jiuzheng Wang, Kaixin Wang, Linian Wang, Qibin Wang, Shengjie Wang, Shuyi Wang, Si Wang, Wei Wang, Xiaochen Wang, Xinyuan Wang, Yao Wang, Yejie Wang, Yipu Wang, Yiqin Wang, Yucheng Wang, Yuzhi Wang, Zhaoji Wang, Zhaowei Wang, Zhengtao Wang, Zhexu Wang, Zifan Wang, Zihan Wang, Zizhe Wang, Chu Wei, Ming Wei, Chuan Wen, Zichen Wen, Chengjie Wu, Haoning Wu, Junyan Wu, Rucong Wu, Wenhao Wu, Yuefeng Wu, Yuhao Wu, Yuxin Wu, Zijian Wu, Chenjun Xiao, Jin Xie, Xiaotong Xie, Yuchong Xie, Bowei Xing, Boyu Xu, Jianfan Xu, Jing Xu, Jinjing Xu, L. H. Xu, Lin Xu, Suting Xu, Weixin Xu, Xinbo Xu, Xinran Xu, Yangchuan Xu, Yichang Xu, Yuemeng Xu, Zelai Xu, Ziyao Xu, Junjie Yan, Yuzi Yan, Guangyao Yang, Hao Yang, Junwei Yang, Kai Yang, Ningyuan Yang, Xiaofei Yang, Xinlong Yang, Xinyu Yang, Ying Yang, Yi Yang, Yi Yang, Zhen Yang, Zhilin Yang, Zonghan Yang, Haotian Yao, Dan Ye, Haoran Ye, Wenjie Ye, Zhuorui Ye, Peng Yebo, Bohong Yin, Chengzhen Yu, Longhui Yu, Tao Yu, Tianxiang Yu, Enming Yuan, Mengjie Yuan, Xiaokun Yuan, Yang Yue, Weihao Zeng, Dunyuan Zha, Haobing Zhan, Dehao Zhang, Hao Zhang, Jin Zhang, Puqi Zhang, Qiao Zhang, Rui Zhang, Xiaobin Zhang, Xiaoyun Zhang, Y. Zhang, Yadong Zhang, Yangkun Zhang, Yichi Zhang, Yizhi Zhang, Yongting Zhang, Yu Zhang, Yushun Zhang, Yutao Zhang, Yutong Zhang, Zheng Zhang, Chenguang Zhao, Feifan Zhao, Jinxiang Zhao, Shuai Zhao, Xiangyu Zhao, Xuanle Zhao, Yikai Zhao, Zijia Zhao, Huabin Zheng, Ruihan Zheng, Shaojie Zheng, Tengyang Zheng, Junfeng Zhong, Longguang Zhong, Weiming Zhong, M. Zhou, Runjie Zhou, Xinyu Zhou, Zaida Zhou, Jinguo Zhu, Liya Zhu, Xinhao Zhu, Yuxuan Zhu, Zhen Zhu, Jingze Zhuang, Weiyu Zhuang, Ying Zou, and Xinxing Zu. Kimi k2.5: Visual agentic intelligence. *arXiv preprint arXiv: 2602.02276*, 2026.

[47] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, et al. : Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. *arXiv preprint arXiv:2502.14786*, 2025.

[48] Floor Verhoeven, Tanguy Magne, and Olga Sorkine-Hornung. : Neural grid-based document unwarping. In *SIGGRAPH Asia 2023 Conference Papers*, pages 1–11, 2023.

[49] Baode Wang, Biao Wu, Weizhen Li, Meng Fang, Zuming Huang, Jun Huang, Yanjie Liang, Haozhe Wang, Ling Chen, Wei Chu, and Yuan Qi. : Layout-aware reinforcement learning with high-quality document parsing dataset. In *Findings of the Association for Computational Linguistics: ACL 2026*, pages 1647–1667. Association for Computational Linguistics, 2026. . URL <https://aclanthology.org/2026.findings-acl.82/>.

[50] Bin Wang, Fan Wu, Linke Ouyang, Zhuangcheng Gu, Rui Zhang, Renqiu Xia, Botian Shi, Bo Zhang, and Conghui He. Image over text: Transforming formula recognition evaluation with character detection matching. In *2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 19681–19690. IEEE, 2025.

[51] Bin Wang, Tianyao He, Linke Ouyang, Fan Wu, Zhiyuan Zhao, Tao Chu, Yuan Qu, Zhenjiang Jin, Weijun Zeng, Ziyang Miao, et al. : Pushing the limits of data-centric document parsing at scale. *arXiv preprint arXiv:2604.04771*, 2026.

[52] Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui, Xingguang Wei, Zhaoyang Liu, Linglin Jing, Shenglong Ye, Jie Shao, Zhaokai Wang, Zhe Chen, Hongjie Zhang, Ganlin Yang, Haomin Wang, Qi Wei, Jinhui Yin, Wenhao Li, Erfei Cui, Guanzhou Chen, Zichen Ding, Changyao Tian, Zhenyu Wu, Jingjing Xie, Zehao Li, Bowen Yang, Yuchen Duan, Xuehui Wang, Zhi Hou, Haoran Hao, Tianyi Zhang, Songze Li, Xiangyu Zhao, Haodong Duan, Nianchen Deng, Bin Fu, Yinan He, Yi Wang, Conghui He, Botian Shi, Junjun He, Yingtong Xiong, Han Lv, Lijun Wu, Wenqi Shao, Kaipeng Zhang, Huipeng Deng, Biqing Qi, Jiaye Ge, Qipeng Guo, Wenwei Zhang, Songyang Zhang, Maosong Cao, Junyao Lin, Kexian Tang, Jianfei Gao, Haian Huang, Yuzhe Gu, Chengqi Lyu, Huanze Tang, Rui Wang, Haijun Lv, Wanli Ouyang, Limin Wang, Min Dou, Xizhou Zhu, Tong Lu, Dahua Lin, Jifeng Dai, Weijie Su, Bowen Zhou, Kai Chen, Yu Qiao, Wenhai Wang, and Gen Luo. Internvl3.5: Advancing open-source multimodal models in versatility, reasoning, and efficiency, 2025. URL <https://arxiv.org/abs/2508.18265>.

[53] Haoran Wei, Lingyu Kong, Jinyue Chen, Liang Zhao, Zheng Ge, Jinrong Yang, Jianjian Sun, Chunrui Han, and Xiangyu Zhang. : Scaling up the vision vocabulary for large vision-language models. In *European Conference on Computer Vision*, pages 408–424. Springer, 2024.

[54] Haoran Wei, Yaofeng Sun, and Yukun Li. Deepseek-ocr: Contexts optical compression. *arXiv preprint arXiv:2510.18234*, 2025.

[55] Haoran Wei, Yaofeng Sun, and Yukun Li. Deepseek-ocr 2: Visual causal flow. *arXiv preprint arXiv:2601.20552*, 2026.

[56] Mengzhou Xia, Sadhika Malladi, Suchin Gururangan, Sanjeev Arora, and Danqi Chen. : Selecting influential data for targeted instruction tuning. In *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 54104–54132. PMLR, 2024.

[57] Sang Michael Xie, Hieu Pham, Xuanyi Dong, Nan Du, Hanxiao Liu, Yifeng Lu, Percy S Liang, Quoc V Le, Tengyu Ma, and Adams Wei Yu. : Optimizing data mixtures speeds up language model pretraining. *Advances in Neural Information Processing Systems*, 36: 69798–69818, 2023.

[58] Youyang Yin, Huanhuan Liu, YY, Qunyi Xie, Chaorun Liu, Shiqi Yang, Shaohua Wang, Zhanlong Liu, Hao Zou, Jinyue Chen, Shu Wei, Jingjing Wu, Mingxin Huang, Zhen Wu, Guibin Wang, Tengyu Du, and Lei Jia. Unlimited ocr works, 2026. URL <https://arxiv.org/abs/2606.23050>.

[59] Hao Yu, Jiabo Zhan, Kang Liu, Linnan Zhao, Dongxu Yue, Rui Chen, Jinglin Wang, Chong Sun, Chen Li, Jing Lyu, et al. : Layout-grounded parallel decoding for document parsing. *arXiv preprint arXiv:2608.06146*, 2026.

[60] Tianyu Yu, Zefan Wang, Chongyi Wang, Fuwei Huang, Wenshuo Ma, Zhihui He, Tianchi Cai, Weize Chen, Yuxiang Huang, Yuanqian Zhao, et al. : Cooking efficient MLLMs via architecture, data, and training recipe. *arXiv preprint arXiv:2509.18154*, 2025. URL <https://arxiv.org/abs/2509.18154>.

[61] Zelun Zhang, Hongen Liu, Suyin Liang, Yubo Zhang, Yiqing Xiang, Jiaxuan Liu, Ting Sun, Manhui Lin, Yue Zhang, Changda Zhou, et al. : Expanding the frontier of document parsing with under-optimized region refinement and progressive post-training. *arXiv preprint arXiv:2606.03264*, 2026.

[62] Linnan Zhao, Kang Liu, Hao Yu, Jiabo Zhan, Chong Sun, and Chen Li. : Rendering-aware diagnosis and repair for closed-loop OCR improvement. *arXiv preprint arXiv:2609.03445*, 2026. URL <https://arxiv.org/abs/2609.03445>.

[63] Handong Zheng, Yumeng Li, Kaile Zhang, Liang Xin, Guangwei Zhao, Hao Liu, Jiayu Chen, Jie Lou, Qi Fu, Rui Yang, et al. Multimodal OCR: Parse anything from documents. *arXiv preprint arXiv:2603.13032*, 2026.

[64] Xu Zhong, Elaheh ShafieiBavani, and Antonio Jimeno Yepes. Image-based table recognition: Data, model, and evaluation. In *European Conference on Computer Vision*, pages 564–580. Springer, 2020.

[65] Yufeng Zhong, Lei Chen, Zhixiong Zeng, Xuanle Zhao, Deyang Jiang, Liming Zheng, Jing Huang, Haibo Qiu, Peng Shi, Siqi Yang, and Lin Ma. Reading or reasoning? format decoupled reinforcement learning for document OCR. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 33164–33173, 2026.

[66] Yufeng Zhong, Lei Chen, Xuanle Zhao, Wenkang Han, Liming Zheng, Jing Huang, Deyang Jiang, Yilin Cao, Lin Ma, and Zhixiong Zeng. Ocrverse: Towards holistic ocr in end-to-end vision-language models. *arXiv preprint arXiv:2601.21639*, 2026.

# A Document Parsing System Prompt

The following fixed system prompt is used for document-parsing training and inference across all controlled variants.

```text
You are an AI assistant specialized in converting PDF images to Markdown format. Please follow these instructions for the conversion:

1. Text Processing:
- Accurately recognize all text content in the PDF image without guessing or inferring.
- Convert the recognized text into Markdown format.
- Maintain the original document structure, including headings, paragraphs, lists, etc.

2. Mathematical Formula Processing:
- Convert all mathematical formulas to LaTeX format.
- Enclose inline formulas with \( \). For example: This is an inline formula \( E = mc^2 \)
- Enclose block formulas with \[ \]. For example: \[ \frac{-b \pm \sqrt{b^2 - 4ac}}{2a} \]

3. Table Processing:
- Convert tables to HTML format.
- Wrap the entire table with <table> and </table>.

4. Figure Handling:
- Ignore figure content in the PDF image. Do not attempt to describe or convert images.

5. Output Format:
- Ensure the output Markdown document has a clear structure with appropriate line breaks between elements.
- For complex layouts, try to maintain the original document's structure and format as closely as possible.

Please strictly follow these guidelines to ensure accuracy and consistency. Your task is to accurately convert the content of the PDF image into Markdown format without adding any extra explanations or comments.
```

# B Qualitative Case Studies

## B.1 Stage-wise Comparisons

For qualitative analysis, pages are ranked within each benchmark split by the Stage II per-page Overall score, averaged over the same three inference runs. We scan each ranking in descending order and retain three pages with a Stage I Overall below 70, subject to the additional requirement that the scored discrepancy be attributable to a localized and unambiguous error mechanism. The displayed prediction for each stage is taken from its median-scoring run. The resulting examples complement the aggregate comparison by separating recurrent structural failures from isolated recognition errors; they are not intended to estimate error prevalence.

Figures 9, 10, 11, and 12 present the twelve stage-wise examples. Across these cases, Stage II corrects several failure modes: omitted tabular regions, column-major reading order, unpaired field–value labels, omitted diagram and peripheral content, page-wide or local overuse of table markup, loss of mathematical serialization, and cross-document hallucination. Residual numeric and character-level transcription errors remain in the Real Degraded examples, showing that stronger structural recovery does not eliminate recognition errors under physical acquisition conditions. These observations are consistent with the larger aggregate gains on the degraded PureDocBench tracks in Table 4.

![](images/1db5948c7b8cc1ef.webp)

Figure 9: **OmniDocBench v1.6.** Stage I omits the Sudoku grid in (a), drops a semantic hierarchy in (b), and misses peripheral title and footer text in (c); Stage II restores the corresponding structure and coverage.

![](images/98ed1f682b448f79.webp)

Figure 10: **PureDocBench Clean.** Stage I collapses page hierarchy in (a), reads a 3-column pickup grid in column-major order in (b), and omits both carotid hemodynamics tables in (c). Stage II restores the document hierarchy, intended reading order, and measurement grids.

![](images/c6e37fd6473bedab.webp)

Figure 11: **PureDocBench Digital Degraded.** Stage I loses display-math serialization in (a), extends a table across non-tabular notes in (b), and splits metadata labels from their values in (c). Stage II restores formula serialization and table boundaries and re-pairs the firmware fields.

![](images/b3b15487ca14e06f.webp)

Figure 12: **PureDocBench Real Degraded.** Stage I diverges into unrelated Chinese disclosure text and repeated mathematics in (a), loses formula serialization in (b), and overtabularizes a clinical form in (c). Stage II restores page-consistent newspaper content, mathematical serialization, and linear section structure, while localized recognition errors remain under physical acquisition conditions.

## B.2 Results across Document Scenarios

Figures 13, 14, 15, and 16 show the model’s predictions across diverse document scenarios. Each comparison contains the input, the complete predicted Markdown, and its rendering; a display-only transcription correction is disclosed in the corresponding caption.

Across these scenarios, the model preserves reading order while representing tables with HTML and mathematical expressions with LaTeX.

![](images/8f392a6ce29749a5106760b591c3fd728580896a16b6d25bb8d3231dc6502c76.webp)

Figure 13: Qualitative examples on formula-rich documents. Each row shows the input, the predicted Markdown and its rendered output.

![](images/45ae39ce9cc2a277c4f0c3ebf349dcea391fe4d803cdb38b3c54859f720eb830.webp)

Figure 14: Qualitative examples on general documents. Each row shows the input, the predicted Markdown and its rendered output.

![](images/b07f33a313567359744f04718e3195aa90922d7f995848ab9e558cf9e5df6456.webp)

Figure 15: Qualitative examples on scanned and photographed documents. Each row shows the input, the predicted Markdown and its rendered output.

![](images/5a8f2c3b4bdfb5f65c94315df046bbaf6a994ed8e89b196232d6da64b4e64519.webp)

Figure 16: Qualitative examples on table-rich documents. Each row shows the input, the predicted Markdown and its rendered output. The school-name typo in the roster is manually corrected for display.
