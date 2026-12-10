---
id: tencent:wevisdoc
title: WeVisDoc: From Coverage to Capability for Robust End-to-End Document Parsing
source_url: https://huggingface.co/tencent/WeVisDoc-4B
source_sha256: 9b3cf6c80d20ba93f3d94d14426511dfa1d9b196944110687e7e57a98725badc
ocr_sha256: fcea44dafacc14147fe908e1fc0ea259158e57380e8b0151c62fbbb5f389050e
---

# WeVisDoc: From Coverage to Capability for Robust End-to-End Document Parsing

Hao Yu $^{*}$, Kang Liu $^{*}$, Linnan Zhao $^{*}$, Jiabo Zhan $^{*}$, Chong Sun $^{\dagger}$, Chen Li $^{\ddagger}$, Jing LYU WeChat Vision, Tencent Inc.

*Equal contribution. †Project leader. ‡Corresponding author.

## Abstract

Document parsing converts document images into structured content and requires reliable performance across diverse layouts and acquisition conditions. Yet training corpora are biased toward common document types and clean digital pages, while expanding coverage alone does not specify how to address a parser's remaining weaknesses. We present WeVisDoc, a two-stage data-centric framework for robust end-to-end document parsing. Stage I broadens semantic, structural, and appearance coverage through heterogeneous data and structure-preserving degradation synthesis. Stage II uses a held-out probe to measure the Stage I parser's residual errors within fixed visual-structural clusters. These diagnostics guide targeted data construction and reallocation of the target-token budget. WeVisDoc-4B achieves an Overall score of 95.38 on OmniDocBench v1.6 and a mean Overall score of 75.54 across the three PureDocBench tracks, ranking first among the compared end-to-end parsers in all four settings. Compared with Stage I, Stage II improves Overall scores for the 2B and 4B models on both benchmarks, with larger gains on the degraded PureDocBench tracks, including a 4.03-point gain for the 4B model on the Real Degraded track.

Project Page: https://tencent.github.io/WeVisDoc

GitHub: https://github.com/Tencent/WeVisDoc

WeVisDoc-4B: https://huggingface.co/Tencent/WeVisDoc-4B

WeVisDoc-2B: https://huggingface.co/Tencent/WeVisDoc-2B

OmniDocBench v1.6  
![](images/79efec9871491064b20292d6b13f38e0d8dbdb9e3f8d0d83ea5e1adde457c510.webp)

PureDocBench Clean  
![](images/611d78cc3c576c6baaa2e8adb0c13151484d2f681adcbfa8da5d9667f104cdff.webp)

PureDocBench Digital  
![](images/c94a0c5752d8de8d2756de1294443ca7c3eb22cfba1a4b2022c89b756629472b.webp)

PureDocBench Real  
![](images/c4c54c09112648c8dd502a9d6a408ad57cbb6f924fe9e353e1b6d03bbf31a54f.webp)  
WeVisDoc-2B WeVisDoc-4B HunyuanOCR-1.5 Unlimited-OCR FD-RL Logics-Parsing-v2 Qianfan-OCR

Figure 1 WeVisDoc-4B leads the compared end-to-end parsers across all four reported settings. Bars show scores on OmniDocBench v1.6 and the three PureDocBench robustness tracks; WeVisDoc-2B delivers top-tier end-to-end performance at half the parameter count.

## 1 Introduction

Document parsing maps a document image to structured text while preserving textual content, element types, structural organization, and reading order. Modern parsers either decode an entire page directly $[3, 20]$ or combine global layout understanding with regional recognition $[12, 37]$. Despite rapid architectural progress, reliable parsing remains challenging because documents vary simultaneously in language, layout, content density, element composition, and acquisition condition. These variations produce distinct failure modes that extend beyond character recognition. Benchmarks such as OmniDocBench $[39]$ and PureDocBench $[27]$ evaluate complementary aspects of this variation and underscore the importance of training-data composition alongside parser architecture.

Recent work has therefore devoted substantial effort to improving document training data. Large-scale curation, annotation repair, and controllable synthesis broaden linguistic and structural diversity $[19, 23, 51, 53]$. Degradation pipelines expand appearance variation for training $[16]$, while source-aligned acquisition tracks measure robustness under such variation $[27]$. Model-aware strategies in document parsing and language-model pretraining use output divergence, proxy mixture search, or representation-space diagnostics to prioritize training data or optimize data mixtures $[5, 7, 61]$. A central challenge for refinement is to distinguish weaknesses that reflect missing data support from those associated with insufficient exposure to patterns already represented in the training distribution.

Expanding empirical support and increasing exposure to existing support are distinct interventions. Collecting, retrieving, or synthesizing records expands empirical support, whereas replaying or reweighting existing records changes their exposure. For autoregressive parsers, we characterize the supervised optimization budget in terms of loss-bearing target tokens rather than record count because records vary substantially in target length. Residual error alone is also insufficient evidence of a coverage deficit: it may arise from unreliable targets, low visual observability, decoding failure, or model limitations that additional nearby examples cannot resolve. Effective allocation therefore requires an explicit assessment of whether the relevant training support is absent.

We organize document-data scaling into two stages: coverage construction followed by capability-aware refinement. The first stage establishes broad training support; the second diagnoses residual weaknesses, validates targeted additions, and reallocates supervised exposure over the revised pool. We introduce WeVisDoc, a two-stage data-centric framework that implements this procedure for document parsing, with a separate target-token budget for each stage.

Stage I constructs broad, validated coverage from approximately 40 million records spanning supervision granularities, layouts, languages, data sources, and acquisition conditions. It combines heterogeneous supervision, executable page synthesis, and source-conditioned appearance generation using unified parsing targets and annotation-quality checks. Source-aware balancing limits domination by large corpora, while appearance variants expand visual coverage without being treated as additional semantic support. Stage II then refines the parser according to its residual weaknesses. A diagnostic probe, disjoint from training, hard-example mining, and final evaluation, measures residual parsing errors. Together with audits of existing support, these measurements guide the choice between adding validated data and increasing exposure to available records. Validated additions, Stage I replay, and separately audited hard examples form a refinement pool of approximately 5 million records, with all exposure counted against a fixed Stage II target-token budget.

We instantiate WeVisDoc from Qwen3-VL-Instruct $[1]$ at 2B and 4B scales, keeping the backbone, output serialization, and autoregressive objective fixed within each scale. Figure 1 compares the resulting models with five representative end-to-end systems on OmniDocBench v1.6 and the three PureDocBench tracks. On OmniDocBench v1.6, the final 2B and 4B models achieve Overall scores of 95.06 and 95.38, respectively; their corresponding Avg $_{3}$ scores on PureDocBench are 73.86 and 75.54. The 4B model ranks first among the compared end-to-end parsers in all four settings, while the 2B model remains competitive with half as many parameters. The complete Stage II protocol improves both benchmarks at both scales, with larger gains on degraded pages than on clean pages. These stage-wise results are consistent with the benefit of the complete refinement protocol, particularly under degraded acquisition conditions; because Stage II combines several interventions, they do not identify the effect of residual-aware allocation in isolation.

## 2 Related Work

### 2.1 Parsing Architectures

Generative document parsers convert document images into structured text, providing a common output interface for text, tables, and formulas. Early image-to-sequence methods, including Donut $[20]$, Pix2Struct $[22]$, and Nougat $[3]$, established this direction through document understanding, screenshot pretraining, and scientific page conversion. More recent systems improve how page information is represented and encoded: SmolDocling $[36]$ uses DocTags to express content and structure, while DeepSeek-OCR $[54]$ and DeepSeek-OCR 2 $[55]$ explore visual context compression and semantic reordering of visual tokens, respectively.

Another line of work uses page layout to organize regional recognition. Dolphin $[12]$ and MonkeyOCR $[26]$ decompose parsing into structural analysis and content recognition, while MinerU2.5 $[37]$ and PaddleOCR-VL-1.5 $[5]$ combine page-level layout analysis with high-resolution regional processing. PaDoc $[59]$ connects parallel regional decoding with shared full-page visual context. These approaches explore different ways to coordinate global structure and local recognition. WeVisDoc adopts end-to-end parsing and studies how training-data coverage and allocation improve a parser within the same backbone architecture at each model scale.

### 2.2 Data Coverage and Curation for Document Specialists

The coverage and quality of supervision shape which document patterns a specialist can learn. Vary $[53]$ emphasizes dense document perception, including non-English content; mPLUG-DocOwl 1.5 $[17]$ combines structural supervision with text localization across diverse visual domains; and dots.ocr $[25]$ uses multilingual data to jointly learn layout, content, and relations. Together, these works highlight complementary dimensions of document supervision. Benchmarks such as OmniDocBench $[39]$ make this diversity visible through evaluation across heterogeneous pages and element types.

Recent data-centric systems make corpus construction an explicit part of parser development. MinerU2.5-Pro [51] combines diversity-aware sampling with annotation verification and repair. DocHumming [23] and Infinity-Parser2 [19] broaden supervision through layout composition and controllable rendering, respectively, while Infinity-Parser [49] pairs a curated parsing corpus with layout-aware reinforcement learning. These efforts motivate broad, reliable coverage, but effective training also requires deciding which patterns need additional data or greater exposure. WeVisDoc connects these decisions through two stages: broad coverage construction followed by refinement guided by the trained parser's remaining weaknesses.

### 2.3 Robustness to Document Degradation

Beyond content and layout diversity, document parsers must remain reliable under degradations introduced by scanning, photography, and reproduction. Document unwarping methods such as DewarpNet $[6]$ and UVDoc $[48]$ correct geometric distortions to recover a flat view before recognition. Data augmentation offers a complementary route: Augraphy $[16]$ simulates artifacts from printing, scanning, and related processes to expose models to degraded document images during training.

Recent parsing studies evaluate how document degradation affects parsing quality. PaddleOCR-VL-1.5 $[5]$ and DocHumming $[23]$ cover geometric distortions and degradation in photographed or screen-mediated documents. PureDocBench $[27]$ evaluates aligned clean and degraded views using a common source-derived target. For supervised parser training, degraded views provide valid supervision only when their content remains readable and consistent with the target. WeVisDoc incorporates degradation-based augmentation into Stage I coverage, validating degraded image–target pairs and controlling their training exposure to improve robustness while preserving semantic and structural supervision.

### 2.4 Model-Aware Data Allocation

Data selection and weighting seek to use finite training budgets more effectively. Curriculum learning $[2]$ organizes exposure by difficulty, while DoReMi $[57]$ and Nemotron-CLIMB $[7]$ use proxy models to optimize domain or cluster mixtures. Rho-1 $[28]$ instead selects tokens according to excess loss relative to a reference model. At the sample level, Core-Set $[43]$, JTT $[29]$, and LESS $[56]$ prioritize representation coverage, initial-model errors, and gradient similarity to target examples, respectively. These methods provide complementary ways to decide where training effort should be spent.

Document-specific methods increasingly connect such decisions to diagnosed parsing weaknesses. Uncertainty-Aware Cluster Sampling $[5]$ uses stochastic-output divergence to allocate samples across visual clusters. MinerU2.5-Pro $[51]$ and PaddleOCR-VL-1.6 $[61]$ combine data grouping and model feedback with targeted data expansion or annotation repair, while HunyuanOCR-1.5 $[24]$ turns long-tail weaknesses into data-construction requirements. Training feedback can also shape optimization directly: Infinity-Parser $[49]$ and FD-RL $[65]$ use reinforcement learning with document-specific rewards. Together, these approaches motivate connecting model diagnosis to both data construction and subsequent training.

WeVisDoc combines broad coverage with model-aware refinement in two-stage supervised training. Stage I trains the parser on diverse document content, structures, and degradations. Stage II uses the resulting model's remaining weaknesses to guide further data construction and training. We measure page and component errors against ground-truth targets on a diagnostic probe disjoint from training, hard-example mining, and final evaluation, and aggregate them over representation-space groups. Combined with checks on existing data coverage, these signals guide targeted additions and exposure allocation under a fixed budget of supervised output tokens. Pool expansion and exposure reallocation are therefore separate interventions in supervised model training. Within each model scale, training updates model parameters while preserving the backbone architecture, output serialization, and autoregressive objective.

## 3 Method

Our method first builds broad data coverage, then adds data and adjusts training to address remaining parsing errors. Section 3.1 defines the task and training objective; Sections 3.2 and 3.3 describe the two stages, and Section 3.4 gives the experimental configuration.

### 3.1 Task Formulation and Method Overview

Unified document parsing. Document parsing converts document images into readable text while preserving their structure and reading order. For record i, the input image $x_{i}$ may contain a complete page, a text crop, a mixed-content region, an isolated formula, or a table. Its target $y_{i}$ represents the visible content in reading order: text uses Markdown, formulas use LaTeX, and tables use HTML. Full pages and mixed-content regions combine these representations in one sequence; crops use the corresponding format for the content they contain.

A parser with parameters $\theta$ models the target sequence $y_{i} = (y_{i,1}, \ldots, y_{i,T_{i}})$ autoregressively:

$$
p _ {\theta} (y _ {i} \mid x _ {i}) = \prod_ {t = 1} ^ {T _ {i}} p _ {\theta} (y _ {i, t} \mid x _ {i}, y _ {i, <   t}).\tag{1}
$$

where $T_{i}$ is the target length, t indexes its tokens, and $y_{i,<t}$ denotes the preceding tokens. The same parser and output formats apply to pages, regions, and components. During evaluation, the target is represented as a decoded, normalized string.

Supervision and training exposure. Let $m_{i,t} \in \{0,1\}$ indicate whether target position t contributes to training. The effective target length $L_{i}$ and summed negative log-likelihood $\ell_{i}(\theta)$ are

$$
L _ {i} = \sum_ {t = 1} ^ {T _ {i}} m _ {i, t} > 0,
$$

$$
\ell_ {i} (\theta) = - \sum_ {t = 1} ^ {T _ {i}} m _ {i, t} \log p _ {\theta} (y _ {i, t} \mid x _ {i}, y _ {i, <   t}).\tag{2}
$$

Only target tokens included in the loss count toward $L_{i}$; input tokens, padding, and discarded target positions do not. For a record-sampling distribution q, where $q(i)$ is the probability of drawing record i, the training

objective, normalized by supervised target length, is

$$
\mathcal {L} (\theta ; q) = \frac {\mathbb {E} _ {i \sim q} [ \ell_ {i} (\theta) ]}{\mathbb {E} _ {i \sim q} [ L _ {i} ]}.\tag{3}
$$

This defines loss per supervised token rather than an equal average of per-record losses. Long pages contribute more supervised tokens per sampled record than short components, so pool size and record-sampling probability do not directly determine training exposure. Section 3.2.1 describes how desired token shares are converted into record-sampling probabilities.

From coverage to capability. Starting from pretrained parameters $\theta_{0}$, Stage I produces checkpoint $\theta_{1}$ by sampling from distribution $q_{1}$ under a supervised-token budget $B_{1}$. It establishes broad parsing capability across content, layouts, languages, and acquisition conditions, with appearance augmentation adding visual variation while keeping the content readable (Section 3.2).

Stage II diagnoses the remaining errors of $\theta_{1}$, separates annotation errors from verified model errors, and adds supervision for insufficiently covered patterns. It then trains under a revised distribution $q_{2}$ and token budget $B_{2}$ to obtain $\theta_{2}$. The revised mixture assigns more training tokens to examples with verified model errors while retaining Stage I examples to reduce forgetting. Sections 3.3.1–3.3.4 describe verification, diagnosis, targeted additions, and rebalancing. Both stages use Equation 3; Stage II freezes the visual encoder and updates the language model (Section 3.4).

### 3.2 Stage I: Broad-Coverage Data Construction

Stage I builds a pool of approximately 40 million records by combining data sources, converting annotations, filtering low-quality data, and generating new examples. Supervision conversion turns source annotations into training pairs for complete pages, regions, or components (Section 3.2.1). Coverage spans document domains, layouts, output structures, languages, and acquisition conditions, with these attributes tracked separately. Figure 2 summarizes the construction process.

#### 3.2.1 Data Sources and Coverage

Diverse data sources. The corpus combines open-source datasets, in-house collections, targeted web and PDF crawling, and generated documents. Public datasets provide broad OCR coverage and reusable annotations for articles, books, forms, receipts, tables, and formulas. In-house collections add production documents and acquisition conditions underrepresented in benchmarks. Targeted crawling adds examples from underrepresented domains and patterns, including educational material, newspapers, handwriting, and mixed-language pages.

Real documents preserve the relationships among content, layout, fonts, and visual effects introduced during capture or scanning. Synthetic data systematically vary structures that are rare in collected sources. Source information keeps collected and synthetic data separately traceable for analysis. Appearance variants remain linked to their source page, separating visual augmentation from new document content.

Source and generation metadata support split construction, deduplication (removing or grouping repeated content), source-aware sampling, and error analysis.

Page, region, and component supervision. The corpus includes complete pages, pure-text crops, mixed-content regions, isolated tables, and isolated formulas. Full pages teach global reading order and relations among text, tables, formulas, and captions. Text crops preserve recognition resolution for small or densely packed characters; mixed-content regions retain local interactions, such as formulas with explanations or figures with captions.

Tables and formulas receive dedicated supervision for their structural requirements. HTML tables encode cell content and structure, including row and column spans. LaTeX formulas encode symbols, operator hierarchy, and grouping. Component records provide more training on these structures.

Supervision conversion uses each source's most informative reliable annotation. Verified page elements and reading order yield a Markdown target and, where valid, corresponding text, mixed-region, table, or formula crops. Sources containing only table or formula annotations use the corresponding component representation without invented page context. Crops receive only visible-content targets, normalized consistently with their page-level counterparts. Source and conversion identifiers link derived records, keeping page, region, and component targets consistent and limiting repeated exposure from one page.

![](images/f666f1db667bd3a1dbeadfc0a94ddf29366feadb60e5f4f0a5e70f719f0502fc.webp)  
Figure 2 Stage I data construction. Collected sources are normalized through multi-model labeling, while general synthesis generates exact semantic and structural targets. Both data sources enter a shared clean pool. Appearance augmentation is then applied according to the source to form the Stage I mixture.

Before training-specific sampling, roughly 40% of records provide full-page supervision, 25% text or mixed regions, 25% isolated tables, and 10% isolated formulas.

Diverse document layouts. Layout coverage includes single- and multi-column pages, changing column counts, sidebars, floating elements, footnotes, and forms with field-based reading order. Handwritten notes, posters, and presentation material add layouts without a regular grid. These examples require local grouping and reading-order inference beyond a fixed top-to-bottom template.

Density and scale vary within each layout family, from sparse title pages to dense academic or legal documents. Tables may occupy a full page or be embedded in prose. Layout labels and component statistics support coverage analysis and batching, while all inputs retain the shared output representation.

Image sources and languages. Acquisition coverage spans born-digital pages, scans, photographs, screenshots, and screen recaptures, introducing variations in geometry, illumination, resolution, noise, and compression. Languages include Simplified Chinese, English, Traditional Chinese, and mixed-language pages.

Quality checks remove corrupt or unreadable images and route uncertain targets to annotation review. Image hashes detect exact duplicates; normalized visual embeddings identify near duplicates under source-aware thresholds. Deduplication precedes supervision conversion, and derived views retain their duplicate-group identity so repeated content does not overstate data coverage or dominate training.

These attributes guide source-aware sampling and later residual analysis.

Source allocation and token accounting. To retain source diversity without letting large sources dominate, we balance sources using their available supervised-token counts. Let s index data sources and $I_{s}$ contain the eligible record indices from source s after filtering and duplicate control. Using $L_{i}$ from Section 3.1, we define

$$
M _ {s} = \sum_ {i \in \mathcal {I} _ {s}} L _ {i}, \qquad \omega_ {s} = \frac {M _ {s} ^ {\rho}}{\sum_ {s ^ {\prime}} M _ {s ^ {\prime}} ^ {\rho}}, \quad 0 \leq \rho \leq 1.\tag{4}
$$

where $M_{s}$ counts the supervised tokens in eligible records once, and $\omega_{s}$ is the desired source token share. The index $s'$ runs over nonempty sources. Setting $\rho = 1$ follows available token counts; $\rho = 0$ gives equal shares; intermediate values reduce the influence of large sources.

Token shares require length correction to become record-sampling probabilities. A stream is a subset sampled for a particular role, such as clean pages or hard examples. For G nonempty streams indexed by g, with h a summation index, let $q^{(g)}(i)$ be the within-stream record probability, $\bar{L}_{g} = \sum_{i} q^{(g)}(i)L_{i}$ its mean target length, and $v_{g} \geq 0$ its desired token share, with $\sum_{g} v_{g} = 1$. The resulting record-sampling distribution is

$$
q (i) = \sum_ {g = 1} ^ {G} \alpha_ {g} q ^ {(g)} (i), \quad \alpha_ {g} = \frac {v _ {g} / \bar {L} _ {g}}{\sum_ {h = 1} ^ {G} v _ {h} / \bar {L} _ {h}}.\tag{5}
$$

The stream-selection probability $\alpha_{g}$ yields expected token share $\alpha_{g}\bar{L}_{g}/\sum_{h=1}^{G}\alpha_{h}\bar{L}_{h}=v_{g}$. Thus a stream of shorter targets requires more record draws to supply the same token share.

For source balancing, stream g corresponds to source s, with $v_{g} = \omega_{s}$; the resulting sampler is $q_{clean}$. Records have one sampling role per mixture. Duplicate-group caps limit repeated exposure, and actual token shares are monitored against planned shares.

#### 3.2.2 Unified Expert Annotation and Difficulty Assessment

The Stage I pool combines converted source labels with model-generated annotation. Both are mapped to common element categories and representations. Categories identify content such as text, headings, tables, and formulas; page and region instead describe how much of a document the input contains. Text symbols, whitespace, and equivalent markup are normalized consistently, with shared HTML-table, LaTeX-formula, and reading-order Markdown conventions.

When source labels are incomplete, inconsistent, or unavailable, we obtain candidate targets from three expert systems. The expert parsers are MinerU2.5-Pro $[51]$, PaddleOCR-VL-1.6 $[61]$, and dots.mocr $[63]$. The multi-model labeling branch in Figure 2 shows how normalized agreement determines whether a target enters Stage I directly, requires review, or becomes a difficult candidate for Stage II.

Multi-model joint annotation and difficulty control. Expert outputs first undergo common normalization and representation-specific syntax checks. Let m, n index expert parsers and $\widetilde{y}_{i}^{(m)}$, $\widetilde{y}_{i}^{(n)}$ be their normalized predictions for image $x_{i}$: candidate annotations for $y_{i}$, not verified references. Their normalized edit distance (NED) is

$$
d _ {i} ^ {(m, n)} = \frac {\mathrm{ED} (\widetilde {y} _ {i} ^ {(m)} , \widetilde {y} _ {i} ^ {(n)})}{\max \{1 , | \widetilde {y} _ {i} ^ {(m)} | , | \widetilde {y} _ {i} ^ {(n)} | \}}.\tag{6}
$$

Here ED is character-level Levenshtein distance and $|\cdot|$ counts characters. High-confidence annotation requires predictions from all three experts, with every pair's NED below the annotation-agreement threshold $\delta_{\mathrm{ann}}$ (ann denotes annotation).

Agreement is combined with HTML/LaTeX parseability and structural checks. Converted source ground truth remains preferred when valid; otherwise a valid representative of agreeing expert outputs is selected.

If two experts agree and the third differs, the agreed output requires image-based review before inclusion in training. If all three differ, the record is withheld from ordinary Stage I supervision and reviewed by a stronger multimodal model and human reviewers for possible Stage II use. Missing predictions or unresolved disagreements likewise require review: agreement alone does not establish correctness.

Confidence concerns target reliability; difficulty concerns visible content, characterized by structural complexity, component density, and expert disagreement. Reliable records are stratified into Easy, Medium, and Hard levels according to these attributes; the strata guide Stage I sampling and Stage II hard-example mining. Corrupt images, invalid markup, incorrect reading order, severe repetition, and duplicates are filtered or reviewed. Hashes, visual embeddings, recognized content, and layout support duplicate control. Unresolved image–target disagreements enter the audit in Section 3.3.1.

#### 3.2.3 Broad-Coverage Data Synthesis

Broad-coverage synthesis creates executable page programs—structured specifications that produce both a page image and its target—for combinations rarely found in collected data. Content and structure are generated before appearance augmentation in Section 3.2.4. Related work also uses compositional synthesis for controllable full-page supervision [23].

Compositional document programs. A page program specifies content dependencies, language, layout, reading order, elements, and visual style. Its source and random state permit regeneration. Joint semantic and rendering constraints require consistent table structure, formulas compatible with their explanations, and visible content.

Source and structural metadata identify underrepresented combinations after duplicate control. The annotation review in Section 3.2.2 identifies uncertain targets, while generator-family limits prevent a few templates from dominating.

Programs establish semantic relations before layout: claims connect to evidence, line items to totals, and concepts to equations. These relations determine headings, tables, caption attachment, and cross-region reading order. Content and style vary within the resulting constraints.

Dual compilation from semantic HTML. Semantic HTML is the executable intermediate representation. Each block becomes a Document Object Model (DOM) node with an element type and unique identifier; CSS controls its visual layout. One compilation path renders the image and node geometry, while another traverses the same tree to produce element labels, reading-order Markdown, HTML tables, and source LaTeX. Shared identifiers align image regions and structured targets, yielding exact supervision from the generating source.

Generated pages undergo the same normalization, validation, and duplicate control as collected data. Failed rendering, clipped content, invalid tables or formulas, and unreadable text are rejected. Complexity and expert disagreement characterize difficulty, with program-level caps preserving diversity. Figure 3 shows representative outputs.

#### 3.2.4 Appearance Degradation and Augmentation

Appearance augmentation follows source-specific acquisition paths: born-digital pages may be resized or recaptured, paper documents printed or scanned, and historical material affected by aging. Applied to collected pages and the clean synthesis in Section 3.2.3, it expands acquisition coverage while retaining valid semantic targets. We group compatible degradation operators by acquisition path into operator families, each specifying the operation order and parameter ranges. This organization draws on document-image augmentation and source-aware robustness comparisons $[16, 27]$.

An acquisition scenario combines compatible operator families, their parameters, and their physical order. For example, a photocopied photograph passes through paper and ink formation, device reproduction, and camera capture. Source media constrain valid paths; content density, symbol size, formula strokes, and table-rule width constrain severity.

A transformed view retains its source target only while all supervised content remains visible and readable. Views that lose content are rejected or assigned visible-content crop targets following Section 3.2.1.

![](images/42e631b1c02ff29357454206528f70bc7e29e5b0a178e99a6cb3a286e05833f6.webp)  
Figure 3 Representative pages produced by general data synthesis. The gallery spans a structured technical report, an equation-rich educational page, and a long-form scholarly page, illustrating joint variation in semantic context, element composition, page density, typography, and layout organization.

Paper, copying, and transmission effects. Paper texture, aging, stains, and ink fading or bleeding simulate changes to the paper and print. Printing, photocopying, and scanning introduce halftone patterns, blur, stripes, and contrast loss, while digital transmission adds resizing, re-encoding, and compression artifacts. Effects are scaled to resolution and stroke width, preserving relevant differences among text, formulas, and table rules.

Physical acquisition. Surface maps and constrained meshes vary perspective, page curvature, and creases, following document-unwarping representations $[6, 48]$. Illumination follows the sampled geometry to produce spatially consistent shadows and exposure variation. Screen recapture models the display-to-camera sampling chain, producing moiré and colored edges; camera effects also include motion or depth-dependent blur.

Difficulty and observability control. Content retention and local legibility determine admission; expert disagreement indicates difficulty but does not establish target validity. Variants retain their clean page's duplicate-group identity, so semantic-support statistics count the source once while sampling controls variant exposure. Figure 4 illustrates the transformations.

Stage I combines the clean-data sampler $q_{clean}$ from Section 3.2.1 with validated appearance variants. The degraded stream samples a clean record and a transformation that preserves its target. The desired degraded-token share is selected by internal validation; Equation 5 converts the clean and degraded shares into record-selection probabilities, defining $q_{1}$. Duplicate-group caps limit repeated views, and actual token exposure is monitored separately from record draws.

The resulting parser $\theta_{1}$ supports the Stage II diagnosis of whether remaining weaknesses require replay, new collection, or targeted synthesis.

### 3.3 Stage II: Capability Diagnosis and Targeted Refinement

Stage II constructs an approximately 5M-record refinement pool around the weaknesses of $\theta_{1}$. Residual error is parsing error remaining after Stage I; replay is continued training on high-quality Stage I examples. We call a record high-error when its page- or component-level error exceeds the review threshold; because this may reflect annotation errors or unreadable content, refinement verifies target reliability before treating it as a hard example.

![](images/be7e8fcffd03ecdb21da033539b1f123f1000e59d0cc00daa59d5867b2e37338.webp)

![](images/03c5bcc00f96c9df54709985948f6888bb947a07e2636f21926cc2d37f718693.webp)  
(a) Paper tone, texture, and signal noise

![](images/9aa39fd57815d02368379342c4462d37211a5979c460ec0b6c03be7ce87b2669.webp)

![](images/ad25af898758e5500f0f8fc3ff41e68dab1924792ad5586b12b0aada2c085259.webp)  
(b) Scan bands and partial signal dropout

![](images/b06d70ff1e1c9656399c2a1e575651c628af2c9ee5101a8c9eb02e0c8b138f0c.webp)  
(c) Perspective and handheld capture

![](images/f4f419b0eed5e7ed1107317525b9565afb53569de2227b5b96a5430795fa25d9.webp)  
(d) Curvature and uneven illumination  
Figure 4 Representative appearance transformations. Each cell shows the source page on the left and the transformed view on the right: (a–b) paper, copying, and transmission effects, and (c–d) physical acquisition effects.

Diagnosis combines document-level errors with component metrics that reveal failures occupying little page area. The photographed contract in Figure 12(b), for example, contains formulas missing from the Stage I output despite readable surrounding text. Record-level mining selects verified hard examples; group-level analysis identifies recurring errors with insufficient data coverage. Figure 5 links diagnosis (Section 3.3.2) to targeted construction (Section 3.3.3) and allocation.

Each model scale is diagnosed with its frozen Stage I checkpoint. Hard examples come from training-pool mining or separately audited annotation candidates. A held-out allocation probe, $D_{probe}$, estimates group-level weaknesses and is excluded from training, mining, and final benchmark evaluation. Pages and derived crops stay within the same content split. Targets must pass image–target correspondence, format, and structural checks; Sections 3.3.1 and 3.3.2 describe verification and group-level aggregation.

#### 3.3.1 Hard-Example Mining and Verification

Document-level mining. Let $D_{mine}$ be the analysis sample from the Stage I training pool, disjoint in content from $D_{probe}$. Annotation candidates withheld in Section 3.2.2 follow a separate verification queue; they are not Stage I training records. Both routes exclude probe and benchmark content.

For a full-page image $x_{i}$, let $\widehat{y}_{i}$ be the Stage I prediction and $y_{i}$ the reliable full-page target. Both are reading-order Markdown strings containing text, HTML tables, and LaTeX formulas. Their complete-page error is $d_{i,\text{page}} = \text{NED}(\widehat{y}_{i}, y_{i})$, using Equation 6. This compares complete serialized content and reading order, not an average of element scores. The score selects review candidates rather than certifying hard examples, and scores are recomputed for each Stage I checkpoint.

The representation in Section 3.3.2 groups related failures for review. Training-pool scores select hard examples; held-out probe errors determine allocation across document groups.

Component-level mining. Whole-page NED includes tables and formulas, but a small failed region can contribute little to the page score. We therefore examine text, tables, and formulas separately; figures and charts are excluded from these component metrics. For record i, let c denote a component type and let $y_{i,c}$ and $\widehat{y}_{i,c}$ denote its reference and predicted content. The corresponding error is

![](images/693b9d9a8c96050e99192d6ca5f871931807c83f6d40d2f59373edfcc1dd2417.webp)  
Figure 5 Stage II data construction. A disjoint allocation probe determines cluster-level residual priorities, while training-pool mining supplies a separately audited hard-example stream. Verified retrieval and targeted page-program synthesis then add examples for underrepresented patterns before training tokens are allocated according to residual errors under a fixed budget.

$$
e _ {i, c} = \left\{ \begin{array}{l l} \mathrm{NED} (\widehat {y} _ {i, c}, y _ {i, c}), & c = \text {text}, \\ 1 - \mathrm{TEDS} _ {[ 0, 1 ]} (\widehat {y} _ {i, c}, y _ {i, c}), & c = \text {table}, \\ 1 - \mathrm{CDM} _ {[ 0, 1 ]} (\widehat {y} _ {i, c}, y _ {i, c}), & c = \text {formula}. \end{array} \right.\tag{7}
$$

The subscript $[0,1]$ indicates a similarity score expressed on the unit scale. Tree-Edit-Distance-based Similarity (TEDS) $[64]$ measures table content and tree structure, while Character Detection Matching (CDM) $[50]$ compares rendered formulas through character detection and matching. Subtracting either similarity from one makes all three metrics increase with error. Component correspondence and aggregation follow a consistent type-specific evaluation protocol. Reading-order consistency is evaluated with the serialized page target, while Equation 7 characterizes localized errors for text, tables, and formulas.

Separate page and component thresholds retrieve review candidates; they do not certify target correctness. For allocation, $e_{i}(\theta_{1}) \in [0,1]$ summarizes record i's available page and component errors under checkpoint $\theta_{1}$. The scoring protocol is fixed across groups and applied to the held-out probe. Component channels remain available separately to reveal weaknesses hidden by the combined score.

High-error audit. High-error candidates are checked for three other possible causes of error. Incorrect targets may omit content, misorder regions, or contain invalid markup. OCR-EDR's rendering-aware diagnosis and repair uses DocEDR to compare the image, editable target, and rendered output $[62]$; repairs must remain structurally valid and visually consistent. Repetitive or outputs that fail to stop receive a decoding-failure label. Content that cannot be read because of cropping, blur, occlusion, or low resolution is excluded from hard-example training but may still help assess robustness.

Human reviewers and a stronger multimodal model verify difficult image–target pairs and structured outputs.

The model supplies a second interpretation, not automatic ground truth; unresolved disagreements require review or exclusion. Accepted records retain scores, checkpoint, error type, verification route, and target revision.

Let H be the verified hard set. A record is included only if the mining checkpoint still makes substantial errors against the final reliable target. If repair removes the apparent error, the record may enter ordinary supervision but not hard-example oversampling. Duplicate and exposure caps limit repeated templates and decoding failures.

#### 3.3.2 Visual-Structural Clustering and Coverage Diagnosis

Clustering groups Stage I records by visual structure and component composition to reveal recurring failures. These groups are described after fitting using content, language, layout, and acquisition metadata.

Visual-structural representation. Each clustering record is a complete page or supervised region, with features describing its actual input content. Let $h_i$ be the unit-length embedding of $x_i$ from a frozen SigLIP2 encoder [47]. Its clustering feature is

$$
z _ {i} = \left[ \mathrm{PCA} (h _ {i}); \eta_ {\mathrm{str}} \widetilde {b} _ {i} \right].\tag{8}
$$

Here PCA denotes principal component analysis, which reduces the visual embedding dimension; brackets and the semicolon denote concatenation. The normalized metadata vector $\widetilde{b}_{i}$ describes component composition, content density, language, layout, acquisition condition, and target length. The subscript str denotes structural metadata, whose weight $\eta_{str} \geq 0$ controls its contribution relative to the image embedding.

The transform is fitted on a Stage I dataset after deduplication; records retain input-granularity metadata and source-page links. A cluster center is the mean feature of its fitting records. Features are grouped by squared distance to centers, with groups split further when their features vary widely. After fitting, clusters are indexed by k and their centers and transform are frozen. Training, probe, and new records are assigned to the nearest center without refitting.

Coverage and residual diagnosis. Before targeted additions, $p_{k}^{rec}$ denotes the fraction of deduplicated fitting records assigned to cluster k; here, a record is a sampling unit that may be a page or a derived crop. Coverage priority combines the negative logarithm of the cluster's record fraction with its within-cluster feature dispersion. Small or diffuse clusters are flagged for coverage review, while residual error is measured separately on reliable probe records.

Errors from the held-out allocation probe provide complementary evidence. Let $D_{probe,k}$ contain the probe records assigned to cluster k whose image–target pairs pass the reliability checks in Section 3.3.1. Their record errors $e_{i}(\theta_{1})$ are defined in that section. Let $w_{i}>0$ be the fixed evaluation weight of record i. Equal weights summarize the observed probe; sampling-correction weights instead summarize a specified reference population. Let $\bar{R}$ denote the weighted mean error over all reliable probe records. For a nonempty group, its raw and stabilized residuals are

$$
\begin{array}{l} R _ {k} = \frac {\sum_ {i \in \mathcal {D} _ {\mathrm{probe} , k}} w _ {i} e _ {i} (\theta_ {1})}{\sum_ {i \in \mathcal {D} _ {\mathrm{probe} , k}} w _ {i}}, \\ R _ {k} ^ {\mathrm{sh}} = \gamma_ {k} R _ {k} + (1 - \gamma_ {k}) \bar {R}. \end{array}\tag{9}
$$

The superscript sh denotes shrinkage toward the pooled mean. The support coefficient is $\gamma_{k}=n_{k}^{\mathrm{eff}}/(n_{k}^{\mathrm{eff}}+\lambda_{\mathrm{sh}})$, where $\lambda_{sh}>0$ controls pooling strength and $n_{k}^{eff}$ is the effective (eff) probe count: the square of the sum of weights divided by the sum of squared weights within the group. With equal weights it is simply the record count. Small groups rely more heavily on the pooled estimate; empty groups use $\bar{R}$ as a prior, not as an observed group-specific error. At least one reliable probe record is required.

Let $g_{k}$ be the stabilized residual after subtracting its across-cluster mean, dividing by its across-cluster standard deviation with a positive numerical floor, and clipping to a fixed symmetric interval. A positive value indicates above-average estimated error. For a group without local probe evidence, this value reflects the pooled prior rather than a measured parsing weakness. Applying the same aggregation and stabilization separately to each component channel reveals concentrated text, table, or formula errors. Let $D_{k}^{\mathrm{elem}}$ be the largest positive standardized component residual, or zero when none is positive; elem denotes element-level error. Only channels with reliable probe support are used; prior-based estimates are distinguished from locally observed failures.

Priorities for data review combine standardized coverage priority, overall residual $g_{k}$, and component residual $D_{k}^{elem}$ through a nonnegative weighted sum. The ranking guides review rather than automatic inclusion in training. New data require an audited failure pattern and insufficient existing supervision; groups with enough data but persistent errors may instead need more training. Rare groups without local probe evidence remain coverage-audit candidates.

Representative failures turn group priorities into data requests, such as Chinese mathematical text, nested tables, or cross-region reading relations. Requests are met through real-data retrieval or targeted synthesis (Section 3.3.3), with additions passing supervision, reliability, and duplicate checks before reassignment. Figure 6 shows two example clusters.

![](images/82d10ebed4c67665253b2052d66460ca51a0e58c1040a534901807e1c994f225.webp)  
(a) Handwriting and notes  
(b) Colorful textbooks  
Figure 6 Representative groups obtained by global unsupervised clustering. Handwritten pages share ruled-paper texture, stroke organization, and free-form annotation patterns, whereas colorful textbooks are grouped by section frames, worked examples, exercise blocks, diagrams, and illustrated explanations.

#### 3.3.3 Residual-Driven Targeted Data Synthesis

Targeted synthesis generates examples for verified requests from Section 3.3.2 using the page-program family in Section 3.2.3. It focuses on structures the model still parses poorly rather than broad coverage.

Requests specify failed element relations, layouts, or language combinations. Candidates are rendered, validated, and assigned using the frozen representation and cluster centers from Section 3.3.2; after rendering, each candidate is re-encoded and assigned to the nearest frozen cluster center. Priority guides construction, while content and style variation preserve diversity. When the generator cannot meet a request, new real data or an extended generator is needed, with the same validation checks.

Page programs for difficult element families. Formula programs combine inline notation, display equations, derivations, piecewise expressions, and explanations with consistent variable meanings, including Chinese mathematical text. Table programs vary borders, nested headers, merged cells, and mixed cell content.

Cross-element programs connect captions, notes, references, and equations. Layout controls vary columns, density, adjacency, and reading order, while content and style diversity prevent repeated templates.

Co-generated supervision and cluster validation. The semantic-HTML compiler jointly produces the image, element regions and categories, reading-order Markdown, HTML tables, and source LaTeX. Examples are accepted only when their targets match the visible content, they contain the requested structure, and they address the identified weakness. Fixed-cluster assignment alone does not establish that the target difficulty has been reproduced.

Synthetic records retain source information and program identifiers, with family-, program-, and duplicate-group caps. Their contribution can therefore be distinguished from new real data, hard examples, and replay. Figure 7 illustrates representative constructions.

![](images/a44912144bc42dc98077ce7ae28416ee877776ac5bb7848363ee4c36f009abef.webp)  
(a) Formula-intensive pages

![](images/de26a4f20282317f1e1c1cf89950b717ec08fa96199ae7a72c46f80e651716d5.webp)  
(b) Table-intensive pages

![](images/6704f076010422ff744433d45a71f596ba8141fde2f0da1862f533b597eeaa4a.webp)  
(c) Dense examination layouts

![](images/c1c4a2143f3c11033586bff5da2a7f1d796a2d16f362f54e2c96e96d3ec549d2.webp)  
(d) Dense newspaper layouts  
Figure 7 Representative targeted constructions for diagnosed low-coverage capabilities: (a) formula-rich composition, (b) table-rich composition, (c) multi-region examination structure, and (d) dense newspaper structure.

#### 3.3.4 Training Rebalancing after Targeted Data Addition

Validated additions retain their assignments to the fixed cluster centers. Let $C_{res}$ be the residual-stream pool: eligible Stage I replay records, newly collected records, and validated targeted synthesis. Records assigned to the separately controlled hard stream are excluded from this pool for that sampling role.

For each cluster k, sum the effective target lengths $L_{i}$ of its records in $C_{res}$ and normalize by the pool total. The resulting fraction, $p_{k}^{tok}$, is its natural token share after data addition (tok denotes tokens). It differs from the pre-addition record fraction $p_{k}^{rec}$ used for coverage diagnosis. Let $K_{+}$ be the set of clusters with a positive number of eligible target tokens. Empty clusters keep their identities and frozen centers but receive no allocation; they are not merged or refitted.

The proposed training token share combines the updated pool composition with the standardized residual $g_{k}$ defined in Section 3.3.2:

$$
\widetilde {v} _ {k} = \frac {(p _ {k} ^ {\mathrm{tok}}) ^ {\alpha_ {\mathrm{nat}}} \exp (\beta_ {\mathrm{alloc}} g _ {k})}{\sum_ {j \in \mathcal {K} _ {+}} (p _ {j} ^ {\mathrm{tok}}) ^ {\alpha_ {\mathrm{nat}}} \exp (\beta_ {\mathrm{alloc}} g _ {j})}, \qquad k \in \mathcal {K} _ {+}.\tag{10}
$$

Here $\widetilde{v}_{k}$ is the unconstrained token-share proposal. The nonnegative coefficients $\alpha_{nat}$ and $\beta_{alloc}$ weight the natural token share (nat) and residual-driven allocation (alloc), respectively. To prevent extreme changes, we choose the closest distribution satisfying relative exposure bounds:

$$
\begin{array}{l} \boldsymbol {v} ^ {\star} = \underset {\boldsymbol {v}} {\arg \min} \sum_ {k \in \mathcal {K} _ {+}} v _ {k} \log \frac {v _ {k}}{\widetilde {v} _ {k}}, \\ \text { subject   to } \quad \sum_ {k \in \mathcal {K} _ {+}} v _ {k} = 1, \qquad \vartheta_ {\min} p _ {k} ^ {\mathrm{tok}} \leq v _ {k} \leq \vartheta_ {\max} p _ {k} ^ {\mathrm{tok}}. \end{array}\tag{11}
$$

The vector $\pmb{v}$ contains candidate token shares, and $\pmb{v}^{\star}$ is the selected distribution. The objective is Kullback-Leibler divergence from the proposal. The lower and upper multipliers satisfy $0 \leq \vartheta_{\mathrm{min}} \leq 1 \leq \vartheta_{\mathrm{max}}$, so the natural token-share vector is feasible. These bounds limit each cluster's training share, while Stage I replay provides broad supervision to reduce forgetting.

Within the residual-stream pool (pool), let $q_{k}^{\mathrm{pool}}(i)$ be the conditional record sampler for cluster k, after source, program-family, and duplicate-group exposure limits. Equation 5 converts $v_{k}^{\star}$ and the mean target lengths of these samplers into record-selection coefficients $\alpha_{k}^{pool}$. Let $q_{hard}$ sample verified hard records from H. Its desired token share is $\lambda_{hard} \in [0,1]$, and the same length correction gives the hard-stream selection probability $\alpha_{hard}$. The two levels of sampling are

$$
\begin{array}{c} q _ {\text {residual}} (i) = \sum_ {k \in \mathcal {K} _ {+}} \alpha_ {k} ^ {\text {pool}} q _ {k} ^ {\text {pool}} (i), \\ q _ {2} (i) = (1 - \alpha_ {\text {hard}}) q _ {\text {residual}} (i) + \alpha_ {\text {hard}} q _ {\text {hard}} (i). \end{array}\tag{12}
$$

Here $q_{residual}$ samples the rebalanced pool and $q_{2}$ is the Stage II distribution introduced in Section 3.1. When both streams contribute, $\alpha_{hard}$ equals $\lambda_{hard}$ only if their mean effective target lengths are equal. Actual token shares are monitored separately from the planned shares.

Reallocation holds the Stage II token budget $B_{2}$ fixed, not the cumulative training of both checkpoints. Stage-wise experiments assess the complete Stage II training procedure rather than isolating rebalancing under equal total training budgets.

The process combines diagnosis, targeted additions, fixed-center reassignment, and bounded rebalancing; Section 3.4.1 describes how training exposure is recorded. Figure 8 shows the allocation shifts across page elements, layouts, and acquisition conditions.

### 3.4 Experimental Setup and Controls

We use matched model and optimization settings for the two-stage method. Comparisons within each model scale assess complete training protocols rather than isolating the effects of individual data changes.

#### 3.4.1 Training Stages and Data Allocation

Stage I uses the approximately 40M-record broad-coverage pool; Stage II uses the approximately 5M-record refinement pool with high-quality Stage I replay. Before training, records undergo quality checks, cross-source deduplication, and benchmark-overlap screening. Pages and derived views share a content-group identity for split assignment. The allocation probe is excluded from training, mining, and final evaluation, while the mining sample belongs to the training split.

Stage I broad-coverage training. Stage I jointly updates the visual encoder and language model using the page- and component-level supervision in Section 3.2. Source and appearance shares are specified in target tokens included in the loss and converted to record probabilities with Equation 5. Optimization follows Equation 3, with training shares tracked by input granularity and limits on repeated sampling from each duplicate group. The resulting checkpoint initializes diagnosis and the controlled Stage II comparisons.

Stage II capability refinement. Stage II combines verified hard examples, targeted real and synthetic additions, and broad replay. Hard examples originate from training-pool mining or separately reviewed annotation candidates and are assessed against final targets. Additions address audited gaps in Stage I coverage.

![](images/3fd20dad12524c6ebc6317da1066fe88416d1697e8537576306593ad719dfbd8.webp)  
Figure 8 Equal-budget cluster rebalancing. (a) Page-element cluster support, (b) layout and structural difficulty, and (c) appearance and acquisition conditions before and after residual-aware allocation. Gray dashed and green solid profiles denote the pre- and post-rebalancing mixtures, respectively; the light-gray unit contour denotes uniform support. Within each panel, expected target-token support is normalized to a mean of 1.0, and the values in the two profiles have the same sum.

Additions and replay form the residual stream; records assigned to the separately capped hard stream are excluded from that sampling role. Equations 10–12 define rebalancing and stream combination, with Equation 5 providing token-to-record conversion. Sampling roles change exposure without changing targets.

Pool sizes count unique eligible records and exclude the probe; repeated draws do not increase these counts. The budgets $B_{1}$ and $B_{2}$ instead constrain supervised target tokens consumed in each stage.

Exposure. Training logs record source, input-granularity, and duplicate-group identifiers, target shares and sampling probabilities, replay and augmentation policies, and total token budgets. Planned and actual token shares are tracked alongside record-draw counts to distinguish corpus size from training exposure.

#### 3.4.2 Backbones, Output Representation, and Training Controls

WeVisDoc uses 2B and 4B Qwen3-VL-Instruct backbones [1]. Both scales retain the native dynamic-resolution vision transformer (ViT), autoregressive large language model (LLM), tokenizer, and positional encoding, and neither introduces an external document detector, OCR engine, table parser, or specialized decoder.

Training targets and predictions share the representations in Section 3.1: reading-order Markdown, HTML tables, and LaTeX formulas. Crops retain their visible-content representation. Training normalization remains separate from benchmark-specific scoring conversion.

Table 1 reports the shared optimization settings used for the 2B and 4B runs and labels only the settings that differ by stage. Stage I updates the full model, whereas Stage II freezes the visual encoder and refines the language model from a Stage I checkpoint of the same model size. The different device and accumulation configurations preserve a global batch of 512 sequences at both scales.

Here $\beta_{1}$ and $\beta_{2}$ are AdamW's first- and second-moment decay rates, and $\epsilon$ provides numerical stabilization.

#### 3.4.3 Inference and Evaluation

Training-pool inference supports error analysis and hard-example mining; the separate allocation probe estimates group residuals (Section 3.3.2). Thresholds and mixture settings are calibrated on pre-specified training-pool folds, not final benchmarks. These diagnostic results guide data construction and are not an additional evaluation set.

Table 1 Training settings for the reported checkpoints. Stage-specific settings are labeled explicitly; all unlabeled settings are shared by Stage I and Stage II.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Item Setting
Initialization Stage I: Qwen3-VL-Instruct; Stage II: corresponding Stage I checkpoint
Trainable modules Stage I: ViT and LLM Backbone; Stage II: LLM Backbone only (ViT frozen)
Optimizer Fused AdamW,  $\beta_{1}=0.9$,  $\beta_{2}=0.95$,  $\epsilon=10^{-8}$ 
Learning rate  $5\times10^{-6}$, cosine decay, 500-step warmup
Weight decay / gradient clip 0.1 / 1.0
Global batch size 512
Sequence length 8,192
Numerical and systems setup bfloat16, gradient checkpointing, FlashAttention, DeepSpeed ZeRO-2
</div>

Public-benchmark inference is performed only after the dataset contents and training configuration are fixed. Across reported benchmarks, models of the same scale use the common document-parsing system prompt reproduced in Appendix A, together with a shared image-preprocessing policy and deterministic decoding configuration. Predictions are generated directly in the shared parsing representation without external reranking or content-level correction, and each benchmark is scored with its official protocol under the same evaluator for every controlled variant. For robustness, we repeat inference three times for each checkpoint and report the mean benchmark scores.

## 4 Experiments

We evaluate WeVisDoc at two complementary levels. First, we compare the final 2B and 4B models with existing systems on OmniDocBench v1.6 and PureDocBench. Second, we assess the aggregate effect of capability-aware refinement through Stage I–Stage II comparisons at both model scales and examine the corresponding changes in representative predictions from each benchmark split.

### 4.1 Evaluation Setup

OmniDocBench v1.6: coverage under document diversity. OmniDocBench v1.6 [39] contains 1,651 document pages spanning diverse document types, layouts, languages, and combinations of text, formulas, tables, and reading-order structures. We use this benchmark to assess document parsing under heterogeneous, naturally occurring content and layout conditions.

PureDocBench: paired degradation robustness. PureDocBench $[27]$ complements annotation-based evaluation with source-derived ground truth. Its audit found 2,580 confirmed annotation errors among 21,353 evaluator-scored blocks in OmniDocBench v1.5; this finding does not estimate the error rate of v1.6, but it motivates evaluation against independently generated, exactly traceable targets. PureDocBench comprises 1,475 HTML/CSS source pages from 10 domains and 66 subcategories. Each source is rendered into aligned Clean, Digital Degraded, and Real Degraded views that share the same ground truth; the latter two tracks cover ten synthetic degradation scenarios and four physical or screen-mediated acquisition pipelines, respectively.

Metrics. Both benchmarks report TextEdit↓, FormulaCDM↑, TableTEDS↑, and ROEdit↓, together with an Overall score. Equation 13 defines Overall as the arithmetic mean of text accuracy, FormulaCDM, and TableTEDS:

$$
\text { Overall } = \frac {1 0 0 (1 - \text { TextEdit }) + \text { FormulaCDM } + \text { TableTEDS }}{3}.\tag{13}
$$

ROEdit is reported separately and does not enter Overall. Equation 14 defines the PureDocBench mean Overall across the three tracks:

$$
\mathrm{Avg} _ {3} = \frac {\mathrm{Overall} _ {\mathrm{clean}} + \mathrm{Overall} _ {\mathrm{digital}} + \mathrm{Overall} _ {\mathrm{real}}}{3}.\tag{14}
$$

Baselines. We compare against three complementary classes of document parsing systems: general-purpose VLMs, pipeline-based parsers, and specialized end-to-end OCR models. This grouping separates general multimodal scale, modular parsing, and document-specific end-to-end specialization. The end-to-end group includes FD-RL $[65]$, which uses format-decoupled reinforcement learning. Among the baselines, a superscript \* denotes a result produced with our evaluation pipeline under the stated benchmark protocol; unmarked results are taken from previous work.

### 4.2 Main Results

Table 2 reports the OmniDocBench v1.6 comparison. WeVisDoc-4B establishes a new state of the art among the compared end-to-end specialists, achieving 95.38 Overall and improving the previous leading result by 0.64 points. It also leads this series in TextEdit (0.036), FormulaCDM (96.81), TableTEDS\_S (95.34), and ROEdit (0.125). WeVisDoc-2B delivers top-tier end-to-end performance with 95.06 Overall, together with 95.94 FormulaCDM, 93.03 TableTEDS, and 95.26 TableTEDS\_S. These results place both scales on the leading end-to-end parsing frontier, with the 4B model setting the strongest aggregate result. Because OmniDocBench uses annotation-derived ground truth, this comparison is conditioned on the frozen v1.6 benchmark and evaluator revisions.

Table 2 Comparison of document parsing results on OmniDocBench v1.6. We report Overall together with text, formula, table, and reading-order metrics; our results are means over three inference runs. A superscript \* marks baseline results obtained with our evaluation pipeline, whereas unmarked baseline results are taken from previous work [24, 61]. Bold and underlining highlight the two leading results within each model series. Baseline rows are ordered by Overall from low to high; our models are reported separately at the end of the end-to-end series.

<table><tr><td>Model Type</td><td>Model</td><td>Size</td><td>Overall↑</td><td> $Text^{Edit}$  ↓</td><td> $Formula^{CDM}$  ↑</td><td> $Table^{TEDS}$  ↑</td><td> $Table^{TEDS\_S}$  ↑</td><td>ROEdit↓</td></tr><tr><td rowspan="7">General-purpose VLMs</td><td>InternVL3.5-241B [52]</td><td>241B</td><td>83.76</td><td>0.130</td><td>89.95</td><td>74.35</td><td>79.78</td><td>0.215</td></tr><tr><td>Kimi K2.5 [46]</td><td>1T</td><td>84.53</td><td>0.107</td><td>83.50</td><td>80.76</td><td>84.00</td><td>0.211</td></tr><tr><td>GPT-5.2 [38]</td><td>-</td><td>86.59</td><td>0.114</td><td>88.21</td><td>82.95</td><td>87.93</td><td>0.193</td></tr><tr><td>Qwen3-VL-235B [1]</td><td>235B</td><td>89.78</td><td>0.063</td><td>92.55</td><td>83.07</td><td>86.75</td><td>0.166</td></tr><tr><td>Gemini 3 Flash [9]</td><td>-</td><td>92.62</td><td>0.066</td><td>95.16</td><td>89.29</td><td>93.51</td><td>0.172</td></tr><tr><td>Gemini 3 Pro [14]</td><td>-</td><td>92.91</td><td>0.064</td><td>95.99</td><td>89.15</td><td>92.96</td><td>0.165</td></tr><tr><td>Ovis2.6-30B-A3B [32]</td><td>30B</td><td>93.70</td><td>0.035</td><td>95.17</td><td>89.44</td><td>92.40</td><td>0.135</td></tr><tr><td rowspan="10">Pipeline-based systems</td><td>Dolphin-1.5 [12]</td><td>0.3B</td><td>86.52</td><td>0.094</td><td>87.49</td><td>81.43</td><td>84.82</td><td>0.167</td></tr><tr><td>MonkeyOCR-pro-3B [26]</td><td>3B</td><td>88.57</td><td>0.074</td><td>88.74</td><td>84.35</td><td>88.62</td><td>0.189</td></tr><tr><td>Dolphin-v2 [13]</td><td>3B</td><td>89.50</td><td>0.069</td><td>91.01</td><td>84.40</td><td>87.44</td><td>0.150</td></tr><tr><td>OpenDoc-0.1B [10]</td><td>0.1B</td><td>90.67</td><td>0.049</td><td>93.02</td><td>83.88</td><td>87.45</td><td>0.140</td></tr><tr><td>MinerU2.5 [37]</td><td>1.2B</td><td>93.04</td><td>0.045</td><td>95.77</td><td>87.88</td><td>91.47</td><td>0.130</td></tr><tr><td>Youtu-Parsing [21]</td><td>2.5B</td><td>93.74</td><td>0.044</td><td>93.63</td><td>92.02</td><td>95.00</td><td>0.116</td></tr><tr><td>PaddleOCR-VL-1.5 [5]</td><td>0.9B</td><td>94.93</td><td>0.038</td><td>96.89</td><td>91.67</td><td>94.37</td><td>0.130</td></tr><tr><td>GLM-OCR [11]</td><td>0.9B</td><td>95.22</td><td>0.044</td><td>97.18</td><td>92.83</td><td>95.39</td><td>0.133</td></tr><tr><td>MinerU2.5-Pro [51]</td><td>1.2B</td><td>95.75</td><td>0.036</td><td>97.45</td><td>93.42</td><td>95.92</td><td>0.120</td></tr><tr><td>PaddleOCR-VL-1.6 [61]</td><td>0.9B</td><td>96.33</td><td>0.033</td><td>97.49</td><td>94.76</td><td>97.11</td><td>0.127</td></tr><tr><td rowspan="19">End-to-end specialists</td><td>Nanonets-OCR2* [34]</td><td>3B</td><td>83.20</td><td>0.108</td><td>80.35</td><td>80.10</td><td>85.26</td><td>0.211</td></tr><tr><td>OCRFlux-3B* [4]</td><td>3B</td><td>83.31</td><td>0.126</td><td>88.75</td><td>73.78</td><td>77.98</td><td>0.217</td></tr><tr><td>POINTS-Reader [30]</td><td>3B</td><td>83.37</td><td>0.096</td><td>85.72</td><td>73.98</td><td>77.40</td><td>0.198</td></tr><tr><td>Nanonets-OCR-s [33]</td><td>3B</td><td>83.61</td><td>0.108</td><td>81.46</td><td>80.18</td><td>84.51</td><td>0.213</td></tr><tr><td>olmOCR-2-7B* [41]</td><td>7B</td><td>85.51</td><td>0.106</td><td>88.84</td><td>78.32</td><td>82.81</td><td>0.223</td></tr><tr><td>olmOCR [40]</td><td>7B</td><td>85.74</td><td>0.139</td><td>88.10</td><td>83.00</td><td>87.17</td><td>0.216</td></tr><tr><td>DeepSeek-OCR* [54]</td><td>3B</td><td>86.31</td><td>0.077</td><td>84.71</td><td>81.87</td><td>86.07</td><td>0.171</td></tr><tr><td>OCRVerse [66]</td><td>4B</td><td>88.60</td><td>0.063</td><td>89.61</td><td>82.44</td><td>86.27</td><td>0.163</td></tr><tr><td>UniRec-0.1B* [10]</td><td>0.1B</td><td>88.91</td><td>0.088</td><td>92.14</td><td>83.40</td><td>86.79</td><td>0.146</td></tr><tr><td>DeepSeek-OCR 2 [55]</td><td>3B</td><td>90.25</td><td>0.050</td><td>91.84</td><td>83.89</td><td>87.75</td><td>0.144</td></tr><tr><td>dots.ocr [25]</td><td>3B</td><td>90.77</td><td>0.048</td><td>89.95</td><td>87.18</td><td>90.58</td><td>0.138</td></tr><tr><td>FD-RL* [65]</td><td>4B</td><td>91.21</td><td>0.055</td><td>92.92</td><td>86.22</td><td>90.92</td><td>0.145</td></tr><tr><td>HunyuanOCR [45]</td><td>1B</td><td>92.03</td><td>0.048</td><td>88.60</td><td>92.37</td><td>93.99</td><td>0.138</td></tr><tr><td>dots.mocr* [63]</td><td>3B</td><td>92.57</td><td>0.042</td><td>92.09</td><td>89.78</td><td>92.92</td><td>0.133</td></tr><tr><td>FireRed-OCR [44]</td><td>2B</td><td>93.26</td><td>0.037</td><td>95.44</td><td>88.04</td><td>91.06</td><td>0.131</td></tr><tr><td>Logics-Parsing-v2 [31]</td><td>4B</td><td>93.33</td><td>0.041</td><td>95.65</td><td>88.42</td><td>91.98</td><td>0.137</td></tr><tr><td>Qianfan-OCR [8]</td><td>4B</td><td>93.90</td><td>0.040</td><td>95.08</td><td>90.53</td><td>93.31</td><td>0.130</td></tr><tr><td>Unlimited-OCR [58]</td><td>3B-A0.5B</td><td>93.92</td><td>0.042</td><td>95.79</td><td>90.16</td><td>93.32</td><td>0.129</td></tr><tr><td>HunyuanOCR-1.5 [24]</td><td>1B</td><td>94.74</td><td>0.039</td><td>94.50</td><td>93.67</td><td>94.71</td><td>0.129</td></tr><tr><td rowspan="2"></td><td>WeVisDoc (Ours)</td><td>2B</td><td>95.06</td><td>0.038</td><td>95.94</td><td>93.03</td><td>95.26</td><td>0.130</td></tr><tr><td>WeVisDoc (Ours)</td><td>4B</td><td>95.38</td><td>0.036</td><td>96.81</td><td>92.95</td><td>95.34</td><td>0.125</td></tr></table>

Table 3 reports the PureDocBench comparison. WeVisDoc-4B establishes the highest reported Avg $_{3}$ at 75.54, exceeding the leading broad-domain baseline, Qwen3.5-122B-A10B, by 1.43 points. It also achieves

the highest Overall scores on Clean (79.81) and Digital Degraded (77.74), while its 69.08 on Real Degraded advances the previous end-to-end state of the art by 1.44 points. WeVisDoc-2B delivers top-tier end-to-end performance with 73.86 Avg $_{3}$, including 79.36 on Clean and 76.62 on Digital Degraded. Scaling from 2B to 4B yields gains of 0.45, 1.12, and 3.48 points on Clean, Digital Degraded, and Real Degraded, respectively, indicating that additional capacity is most beneficial under stronger appearance shifts.

Table 3 Three-track leaderboard on PureDocBench. Each track reports Overall (Ovr), TextEdit (TxE), FormulaCDM (FCM), TableTEDS (TDS), and ROEdit; our results are means over three inference runs. Avg $_{3}$ is the mean of the three track-level Overall scores. A superscript \* marks baseline results obtained with our evaluation pipeline, whereas unmarked baseline results are taken from previous work [27]. Bold and underlining highlight the two leading results within each model series. Baseline rows are ordered by Avg $_{3}$ from low to high; our models are reported separately at the end of the end-to-end series.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Params</td><td rowspan="2"> $Avg_3$ </td><td colspan="5">Clean</td><td colspan="5">Digital Degraded</td><td colspan="5">Real Degraded</td></tr><tr><td>Ovr↑</td><td>TxE↓</td><td>FCM↑</td><td>TDS↑</td><td>ROEdit↓</td><td>Ovr↑</td><td>TxE↓</td><td>FCM↑</td><td>TDS↑</td><td>ROEdit↓</td><td>Ovr↑</td><td>TxE↓</td><td>FCM↑</td><td>TDS↑</td><td>ROEdit↓</td></tr><tr><td colspan="18">General VLMs</td></tr><tr><td>MiniCPM-V-4.5 [60]</td><td>8B</td><td>46.26</td><td>51.81</td><td>0.439</td><td>45.97</td><td>53.36</td><td>0.481</td><td>49.38</td><td>0.461</td><td>42.79</td><td>51.50</td><td>0.489</td><td>37.59</td><td>0.583</td><td>32.01</td><td>39.06</td><td>0.552</td></tr><tr><td>Step3-VL [18]</td><td>10B</td><td>50.48</td><td>53.65</td><td>0.496</td><td>53.41</td><td>57.16</td><td>0.509</td><td>52.74</td><td>0.516</td><td>53.62</td><td>56.15</td><td>0.529</td><td>45.06</td><td>0.579</td><td>45.42</td><td>47.66</td><td>0.573</td></tr><tr><td>Qwen3.5-0.8B [42]</td><td>0.8B</td><td>55.99</td><td>60.77</td><td>0.376</td><td>54.39</td><td>65.54</td><td>0.500</td><td>59.28</td><td>0.386</td><td>54.22</td><td>62.22</td><td>0.510</td><td>47.93</td><td>0.498</td><td>44.60</td><td>48.98</td><td>0.557</td></tr><tr><td>Qwen3-VL-2B [1]</td><td>2B</td><td>62.09</td><td>66.37</td><td>0.300</td><td>59.04</td><td>70.03</td><td>0.439</td><td>65.81</td><td>0.314</td><td>60.25</td><td>68.52</td><td>0.448</td><td>54.09</td><td>0.428</td><td>51.05</td><td>53.99</td><td>0.511</td></tr><tr><td>Qwen3.5-2B [42]</td><td>2B</td><td>62.46</td><td>66.24</td><td>0.348</td><td>62.84</td><td>70.70</td><td>0.473</td><td>65.22</td><td>0.350</td><td>58.30</td><td>72.36</td><td>0.477</td><td>55.92</td><td>0.440</td><td>50.99</td><td>60.79</td><td>0.521</td></tr><tr><td>Qwen3.5-35B-A3B [42]</td><td>35B-A3B</td><td>65.68</td><td>68.40</td><td>0.232</td><td>64.94</td><td>63.45</td><td>0.374</td><td>68.04</td><td>0.245</td><td>64.78</td><td>63.86</td><td>0.379</td><td>60.59</td><td>0.310</td><td>59.68</td><td>53.07</td><td>0.419</td></tr><tr><td>Qwen3.5-397B-A17B [42]</td><td>397B-A17B</td><td>66.72</td><td>69.12</td><td>0.233</td><td>65.26</td><td>65.40</td><td>0.366</td><td>68.34</td><td>0.244</td><td>63.91</td><td>65.53</td><td>0.376</td><td>62.70</td><td>0.287</td><td>60.70</td><td>56.12</td><td>0.399</td></tr><tr><td>Qwen3-VL-4B [1]</td><td>4B</td><td>67.50</td><td>72.04</td><td>0.262</td><td>65.10</td><td>77.17</td><td>0.418</td><td>70.84</td><td>0.272</td><td>63.54</td><td>76.13</td><td>0.425</td><td>59.61</td><td>0.378</td><td>55.15</td><td>61.47</td><td>0.480</td></tr><tr><td>Qwen3-VL-8B [1]</td><td>8B</td><td>69.07</td><td>72.44</td><td>0.261</td><td>65.10</td><td>78.35</td><td>0.411</td><td>72.03</td><td>0.266</td><td>64.88</td><td>77.82</td><td>0.409</td><td>62.73</td><td>0.342</td><td>55.55</td><td>66.81</td><td>0.448</td></tr><tr><td>Qwen3.5-27B [42]</td><td>27B</td><td>69.57</td><td>72.07</td><td>0.227</td><td>66.36</td><td>72.51</td><td>0.362</td><td>70.73</td><td>0.236</td><td>64.61</td><td>71.17</td><td>0.367</td><td>65.92</td><td>0.283</td><td>61.23</td><td>64.82</td><td>0.390</td></tr><tr><td>Qwen3.5-4B [42]</td><td>4B</td><td>69.82</td><td>73.45</td><td>0.276</td><td>69.96</td><td>78.02</td><td>0.410</td><td>72.53</td><td>0.281</td><td>68.88</td><td>76.78</td><td>0.412</td><td>63.47</td><td>0.380</td><td>61.27</td><td>67.17</td><td>0.477</td></tr><tr><td>Kimi-K2.6 [35]</td><td>1T-A32B</td><td>70.10</td><td>72.32</td><td>0.303</td><td>66.93</td><td>80.30</td><td>0.466</td><td>69.95</td><td>0.322</td><td>64.69</td><td>77.31</td><td>0.475</td><td>68.02</td><td>0.335</td><td>62.44</td><td>75.14</td><td>0.481</td></tr><tr><td>Gemini-3.1-Pro [15]</td><td>-</td><td>70.43</td><td>70.04</td><td>0.306</td><td>65.63</td><td>75.08</td><td>0.409</td><td>69.28</td><td>0.322</td><td>65.81</td><td>74.24</td><td>0.417</td><td>71.98</td><td>0.300</td><td>68.62</td><td>77.26</td><td>0.386</td></tr><tr><td>Qwen3.5-9B [42]</td><td>9B</td><td>70.89</td><td>73.87</td><td>0.254</td><td>67.60</td><td>79.39</td><td>0.388</td><td>73.34</td><td>0.260</td><td>67.00</td><td>79.01</td><td>0.396</td><td>65.45</td><td>0.332</td><td>60.91</td><td>68.59</td><td>0.437</td></tr><tr><td>Qwen3.5-122B-A10B [42]</td><td>122B-A10B</td><td>74.11</td><td>76.14</td><td>0.226</td><td>67.96</td><td>83.03</td><td>0.375</td><td>76.34</td><td>0.220</td><td>67.82</td><td>83.21</td><td>0.366</td><td>69.85</td><td>0.281</td><td>62.19</td><td>75.44</td><td>0.401</td></tr><tr><td colspan="18">Pipeline-based Systems</td></tr><tr><td>OpenDoc-0.1B [10]</td><td>0.1B</td><td>52.34</td><td>60.28</td><td>0.411</td><td>53.09</td><td>68.86</td><td>0.519</td><td>52.46</td><td>0.501</td><td>48.41</td><td>59.04</td><td>0.577</td><td>44.27</td><td>0.547</td><td>38.46</td><td>49.06</td><td>0.603</td></tr><tr><td>MonkeyOCR-pro-1.2B [26]</td><td>1.2B</td><td>53.54</td><td>61.09</td><td>0.358</td><td>47.43</td><td>71.60</td><td>0.498</td><td>55.72</td><td>0.416</td><td>43.91</td><td>64.83</td><td>0.529</td><td>43.82</td><td>0.556</td><td>36.94</td><td>50.07</td><td>0.609</td></tr><tr><td>MonkeyOCR-pro-3B [26]</td><td>3B</td><td>55.37</td><td>62.23</td><td>0.346</td><td>48.46</td><td>72.83</td><td>0.492</td><td>57.40</td><td>0.397</td><td>45.57</td><td>66.32</td><td>0.526</td><td>46.49</td><td>0.511</td><td>38.18</td><td>52.43</td><td>0.600</td></tr><tr><td>Dolphin-v2 [13]</td><td>3B</td><td>57.02</td><td>65.90</td><td>0.342</td><td>59.80</td><td>72.12</td><td>0.429</td><td>60.24</td><td>0.393</td><td>52.20</td><td>67.86</td><td>0.461</td><td>44.92</td><td>0.553</td><td>39.98</td><td>50.04</td><td>0.558</td></tr><tr><td>GLM-OCR [11]</td><td>0.9B</td><td>63.34</td><td>68.65</td><td>0.314</td><td>57.89</td><td>79.44</td><td>0.470</td><td>63.06</td><td>0.383</td><td>53.23</td><td>74.21</td><td>0.520</td><td>58.31</td><td>0.433</td><td>50.34</td><td>67.83</td><td>0.543</td></tr><tr><td>Dolphin-1.5* [12]</td><td>0.3B</td><td>64.15</td><td>72.51</td><td>0.260</td><td>62.78</td><td>80.75</td><td>0.383</td><td>65.37</td><td>0.347</td><td>57.96</td><td>72.83</td><td>0.441</td><td>54.59</td><td>0.459</td><td>46.93</td><td>62.75</td><td>0.507</td></tr><tr><td>PaddleOCR-VL-1.5 [5]</td><td>0.9B</td><td>66.75</td><td>73.01</td><td>0.266</td><td>63.53</td><td>82.12</td><td>0.428</td><td>66.73</td><td>0.339</td><td>58.03</td><td>76.07</td><td>0.478</td><td>60.50</td><td>0.398</td><td>54.00</td><td>67.33</td><td>0.510</td></tr><tr><td>PaddleOCR-VL-1.6* [61]</td><td>0.9B</td><td>66.98</td><td>72.15</td><td>0.263</td><td>64.80</td><td>77.92</td><td>0.422</td><td>67.17</td><td>0.314</td><td>61.53</td><td>71.35</td><td>0.455</td><td>61.63</td><td>0.383</td><td>56.44</td><td>66.71</td><td>0.500</td></tr><tr><td>MinerU2.5 [37]</td><td>1.2B</td><td>67.66</td><td>74.90</td><td>0.184</td><td>62.08</td><td>81.04</td><td>0.327</td><td>68.92</td><td>0.245</td><td>56.99</td><td>74.24</td><td>0.374</td><td>59.15</td><td>0.370</td><td>49.01</td><td>65.41</td><td>0.446</td></tr><tr><td>Youtu-Parsing [21]</td><td>2.5B</td><td>68.32</td><td>75.02</td><td>0.230</td><td>67.34</td><td>80.74</td><td>0.358</td><td>69.66</td><td>0.270</td><td>61.44</td><td>74.49</td><td>0.388</td><td>60.29</td><td>0.360</td><td>52.20</td><td>64.69</td><td>0.430</td></tr><tr><td>MinerU2.5-Pro [51]</td><td>1.2B</td><td>70.07</td><td>75.87</td><td>0.222</td><td>65.14</td><td>84.68</td><td>0.346</td><td>71.77</td><td>0.272</td><td>61.79</td><td>80.73</td><td>0.378</td><td>62.56</td><td>0.375</td><td>52.70</td><td>72.47</td><td>0.446</td></tr><tr><td colspan="18">End-to-End Specialists</td></tr><tr><td>OCRFlux-3B [4]</td><td>3B</td><td>42.06</td><td>47.14</td><td>0.454</td><td>38.35</td><td>48.46</td><td>0.424</td><td>41.82</td><td>0.486</td><td>31.90</td><td>42.17</td><td>0.437</td><td>37.21</td><td>0.559</td><td>32.65</td><td>34.87</td><td>0.491</td></tr><tr><td>DeepSeek-OCR [54]</td><td>3B</td><td>46.98</td><td>53.50</td><td>0.419</td><td>45.39</td><td>57.06</td><td>0.514</td><td>46.95</td><td>0.478</td><td>39.99</td><td>48.64</td><td>0.548</td><td>40.48</td><td>0.537</td><td>34.04</td><td>41.12</td><td>0.575</td></tr><tr><td>UniRec-0.1B [10]</td><td>0.1B</td><td>48.59</td><td>58.91</td><td>0.422</td><td>51.31</td><td>67.60</td><td>0.526</td><td>52.42</td><td>0.501</td><td>48.37</td><td>59.04</td><td>0.578</td><td>34.44</td><td>0.658</td><td>30.97</td><td>38.16</td><td>0.685</td></tr><tr><td>POINTS-Reader* [30]</td><td>3B</td><td>49.24</td><td>53.78</td><td>0.405</td><td>55.27</td><td>46.53</td><td>0.542</td><td>51.24</td><td>0.431</td><td>52.49</td><td>44.38</td><td>0.544</td><td>42.69</td><td>0.517</td><td>41.60</td><td>38.14</td><td>0.575</td></tr><tr><td>DeepSeek-OCR 2 [55]</td><td>3B</td><td>49.51</td><td>55.53</td><td>0.354</td><td>46.00</td><td>56.01</td><td>0.466</td><td>49.41</td><td>0.412</td><td>40.78</td><td>48.67</td><td>0.493</td><td>43.60</td><td>0.486</td><td>37.30</td><td>42.06</td><td>0.533</td></tr><tr><td>Qianfan-OCR [8]</td><td>4B</td><td>51.04</td><td>57.22</td><td>0.370</td><td>49.79</td><td>58.83</td><td>0.443</td><td>50.85</td><td>0.438</td><td>44.41</td><td>51.96</td><td>0.485</td><td>45.06</td><td>0.494</td><td>39.08</td><td>45.53</td><td>0.509</td></tr><tr><td>olmOCR [40]</td><td>7B</td><td>55.90</td><td>62.56</td><td>0.388</td><td>58.69</td><td>67.77</td><td>0.466</td><td>57.84</td><td>0.436</td><td>55.44</td><td>61.66</td><td>0.499</td><td>47.30</td><td>0.542</td><td>46.26</td><td>49.80</td><td>0.568</td></tr><tr><td>Nanonets-OCR2 [34]</td><td>3B</td><td>58.36</td><td>64.83</td><td>0.254</td><td>44.98</td><td>74.94</td><td>0.377</td><td>61.23</td><td>0.307</td><td>45.40</td><td>68.97</td><td>0.408</td><td>49.03</td><td>0.435</td><td>35.50</td><td>55.09</td><td>0.468</td></tr><tr><td>HunyuanOCR [45]</td><td>1B</td><td>60.56</td><td>65.61</td><td>0.269</td><td>55.74</td><td>68.02</td><td>0.382</td><td>61.49</td><td>0.308</td><td>51.62</td><td>63.68</td><td>0.400</td><td>54.58</td><td>0.421</td><td>48.30</td><td>57.54</td><td>0.459</td></tr><tr><td>Unlimited-OCR* [58]</td><td>3B-A0.5B</td><td>62.76</td><td>71.28</td><td>0.248</td><td>62.68</td><td>75.95</td><td>0.374</td><td>63.62</td><td>0.317</td><td>54.91</td><td>67.71</td><td>0.418</td><td>53.39</td><td>0.440</td><td>46.89</td><td>57.22</td><td>0.470</td></tr><tr><td>olmOCR-2-7B [41]</td><td>7B</td><td>63.78</td><td>69.36</td><td>0.284</td><td>56.89</td><td>79.59</td><td>0.358</td><td>65.87</td><td>0.318</td><td>54.57</td><td>74.81</td><td>0.378</td><td>56.10</td><td>0.417</td><td>48.79</td><td>61.25</td><td>0.439</td></tr><tr><td>dots.ocr [25]</td><td>3B</td><td>64.55</td><td>72.01</td><td>0.248</td><td>61.37</td><td>79.51</td><td>0.379</td><td>65.95</td><td>0.307</td><td>56.67</td><td>71.86</td><td>0.417</td><td>55.68</td><td>0.403</td><td>47.70</td><td>59.63</td><td>0.467</td></tr><tr><td>Nanonets-OCR-s* [33]</td><td>3B</td><td>65.37</td><td>71.26</td><td>0.271</td><td>62.20</td><td>78.65</td><td>0.388</td><td>66.56</td><td>0.307</td><td>58.31</td><td>72.09</td><td>0.409</td><td>58.28</td><td>0.417</td><td>53.63</td><td>62.87</td><td>0.467</td></tr><tr><td>FireRed-OCR [44]</td><td>2B</td><td>65.57</td><td>70.81</td><td>0.287</td><td>63.86</td><td>77.23</td><td>0.396</td><td>68.49</td><td>0.319</td><td>62.64</td><td>74.77</td><td>0.422</td><td>57.42</td><td>0.415</td><td>51.60</td><td>62.16</td><td>0.474</td></tr><tr><td>HunyuanOCR-1.5* [24]</td><td>1B</td><td>68.79</td><td>73.98</td><td>0.243</td><td>68.69</td><td>77.55</td><td>0.391</td><td>70.81</td><td>0.271</td><td>66.68</td><td>72.87</td><td>0.407</td><td>61.59</td><td>0.365</td><td>57.50</td><td>63.81</td><td>0.461</td></tr><tr><td>OCRVerse [66]</td><td>4B</td><td>69.40</td><td>73.18</td><td>0.273</td><td>63.78</td><td>83.09</td><td>0.393</td><td>71.36</td><td>0.302</td><td>63.95</td><td>80.36</td><td>0.415</td><td>63.66</td><td>0.363</td><td>57.03</td><td>70.30</td><td>0.452</td></tr><tr><td>dots.mocr [63]</td><td>3B</td><td>70.39</td><td>76.27</td><td>0.151</td><td>66.23</td><td>77.65</td><td>0.273</td><td>73.16</td><td>0.198</td><td>64.32</td><td>74.95</td><td>0.309</td><td>61.73</td><td>0.312</td><td>54.39</td><td>61.97</td><td>0.393</td></tr><tr><td>Logics-Parsing-v2 [31]</td><td>4B</td><td>72.61</td><td>76.35</td><td>0.213</td><td>67.67</td><td>82.67</td><td>0.342</td><td>73.85</td><td>0.248</td><td>67.33</td><td>79.02</td><td>0.375</td><td>67.64</td><td>0.304</td><td>61.65</td><td>71.64</td><td>0.416</td></tr><tr><td>FD-RL [65]</td><td>4B</td><td>73.92</td><td>78.38</td><td>0.193</td><td>68.21</td><td>86.22</td><td>0.334</td><td>76.33</td><td>0.214</td><td>67.16</td><td>83.22</td><td>0.350</td><td>67.04</td><td>0.298</td><td>58.82</td><td>72.08</td><td>0.391</td></tr><tr><td>WeVisDoc (Ours)</td><td>2B</td><td>73.86</td><td>79.36</td><td>0.214</td><td>71.63</td><td>87.79</td><td>0.347</td><td>76.62</td><td>0.247</td><td>70.74</td><td>83.84</td><td>0.370</td><td>65.60</td><td>0.361</td><td>58.90</td><td>74.05</td><td>0.437</td></tr><tr><td>WeVisDoc (Ours)</td><td>4B</td><td>75.54</td><td>79.81</td><td>0.213</td><td>71.90</td><td>88.81</td><td>0.340</td><td>77.74</td><td>0.241</td><td>71.31</td><td>85.99</td><td>0.361</td><td>69.08</td><td>0.336</td><td>63.14</td><td>77.64</td><td>0.416</td></tr></table>

### 4.3 Effect of Stage II Capability-Aware Refinement

We assess the aggregate effect of the complete capability-refinement stage by comparing the checkpoints obtained after broad-coverage Stage I training with their Stage II continuations at both model scales. Within each scale, the backbone, output representation, and evaluation protocol are held constant. Stage II nevertheless combines continued optimization, residual-aware allocation, curated hard examples, targeted additions, and replay, so this comparison does not isolate the contribution of any individual component. Accordingly, “stage-wise ablation” in Table 4 refers to comparing the model before and after the complete Stage II protocol rather than to a component-wise ablation. Each entry is the mean of the three reported inference runs.

Table 4 Stage-wise ablation at both model scales. Values are Overall scores averaged over three inference runs; Avg $_{3}$ is the mean over the three PureDocBench tracks. Gains are computed as Stage II minus Stage I using the displayed two-decimal scores.

<table><tr><td rowspan="2">Scale</td><td rowspan="2">Training stage</td><td rowspan="2">OmniDocBench↑</td><td colspan="4">PureDocBench</td></tr><tr><td>Clean↑</td><td>Digital Degraded↑</td><td>Real Degraded↑</td><td> $Avg_3$  ↑</td></tr><tr><td>2B</td><td>Stage I: broad coverage</td><td>93.50</td><td>78.90</td><td>74.24</td><td>63.23</td><td>72.12</td></tr><tr><td>2B</td><td>Stage II: capability-aware refinement</td><td>95.06</td><td>79.36</td><td>76.62</td><td>65.60</td><td>73.86</td></tr><tr><td></td><td>Gain</td><td>+1.56</td><td>+0.46</td><td>+2.38</td><td>+2.37</td><td>+1.74</td></tr><tr><td>4B</td><td>Stage I: broad coverage</td><td>94.22</td><td>79.32</td><td>75.19</td><td>65.05</td><td>73.19</td></tr><tr><td>4B</td><td>Stage II: capability-aware refinement</td><td>95.38</td><td>79.81</td><td>77.74</td><td>69.08</td><td>75.54</td></tr><tr><td></td><td>Gain</td><td>+1.16</td><td>+0.49</td><td>+2.55</td><td>+4.03</td><td>+2.35</td></tr></table>

At both scales, Stage II improves OmniDocBench Overall and all three PureDocBench tracks. The 2B model gains 1.56 points on OmniDocBench and 1.74 points in Avg $_{3}$, while the 4B model gains 1.16 and 2.35 points, respectively. Improvements are largest on Digital Degraded (+2.38 and +2.55 for 2B and 4B) and Real Degraded (+2.37 and +4.03). Clean performance changes by only +0.46 at 2B and +0.49 at 4B. This pattern is consistent with the intended emphasis of Stage II on distributional tails and acquisition-induced appearance shifts, but the stage-wise comparison does not isolate residual-aware allocation from the other Stage II interventions.

Stage-wise qualitative comparisons that localize representative structural and recognition errors are provided in Appendix B.1. In particular, Figure 12(b) shows the correction of a name transcription error and the restoration of formula serialization in a photographed Chinese contract. Additional end-to-end predictions across general, formula-rich, table-rich, and scanned or photographed documents are provided in Appendix B.2.

## 5 Conclusion and Future Work

We have presented WeVisDoc, a data-centric framework for specializing end-to-end document parsers through semantic coverage, structure-preserving degradation, and capability-aware refinement. Instantiated at 2B and 4B scales, WeVisDoc achieves Overall scores of 95.06 and 95.38 on OmniDocBench v1.6 and Avg $_{3}$ scores of 73.86 and 75.54 on PureDocBench. The 4B model establishes state-of-the-art performance among the compared end-to-end parsers across all four settings, while the 2B model delivers top-tier performance at half the parameter count. Stage-wise comparisons show consistent gains after the complete capability-refinement stage, although they do not isolate its individual interventions. Together, these results support treating the training mixture as a measurable interface between corpus coverage and model capability rather than as a static collection of datasets.

The current evidence remains bounded by benchmark coverage and by the fidelity of synthetic degradations. Although the 4B model establishes a new end-to-end state of the art on Real Degraded pages, handwriting, historical scans, severely damaged documents, and broader acquisition conditions remain insufficiently measured. Residual rebalancing also depends on the probe set, representation model, clustering choices, and evaluator, and introduces additional computation. Future work will therefore prioritize broader authentic acquisition data, more stable and interpretable capability estimation, and lower-cost mixture updates, alongside evaluation across additional languages and document domains. High-stakes deployment should continue to pair model outputs with provenance controls and appropriate human review.

## References

[1] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, et al. Qwen3-VL technical report. arXiv preprint arXiv:2511.21631, 2025.

[2] Yoshua Bengio, Jérôme Louradour, Ronan Collobert, and Jason Weston. Curriculum learning. In Proceedings of the 26th annual international conference on machine learning, pages 41–48, 2009.

[3] Lukas Blecher, Guillem Cucurull Preixens, Thomas Scialom, and Robert Stojnic. Nougat: Neural optical understanding for academic documents. In International Conference on Learning Representations, 2024.

[4] ChatDOC Team. OCRFlux-3B. https://huggingface.co/ChatDOC/OCRFlux-3B, 2025. Hugging Face model card.

[5] Cheng Cui, Ting Sun, Suyin Liang, Tingquan Gao, Zelun Zhang, Jiaxuan Liu, Xueqing Wang, Changda Zhou, Hongen Liu, Manhui Lin, et al. PaddleOCR-VL-1.5: Towards a multi-task 0.9b VLM for robust in-the-wild document parsing. arXiv preprint arXiv:2601.21957, 2026.

[6] Sagnik Das, Ke Ma, Zhixin Shu, Dimitris Samaras, and Roy Shilkrot. DewarpNet: Single-image document unwarping with stacked 3D and 2D regression networks. In 2019 IEEE/CVF International Conference on Computer Vision (ICCV), pages 131–140. IEEE, 2019.

[7] Shizhe Diao, Yu Yang, Yonggan Fu, Xin Dong, Dan Su, Markus Kliegl, Zijia Chen, Peter Belcak, Yoshi Suhara, Hongxu Yin, et al. Nemotron-CLIMB: Clustering-based iterative data mixture bootstrapping for language model pre-training. In Advances in Neural Information Processing Systems, volume 38, 2025. doi: 10.52202/085713-0865.

[8] Daxiang Dong, Mingming Zheng, Dong Xu, Chunhua Luo, Bairong Zhuang, Yuxuan Li, Ruoyun He, Haoran Wang, Wenyu Zhang, Wenbo Wang, Yicheng Wang, Xue Xiong, Ayong Zheng, Xiaoying Zuo, Ziwei Ou, Jingnan Gu, Quanhao Guo, Jianmin Wu, Dawei Yin, and Dou Shen. Qianfan-ocr: A unified end-to-end model for document intelligence, 2026. URL https://arxiv.org/abs/2603.13398.

[9] Tulsee Doshi. Gemini 3 Flash: Frontier intelligence built for speed. https://blog.google/products-and-platforms/products/gemini/gemini-3-flash/, December 2025. Google Blog post, on behalf of the Gemini team.

[10] Yongkun Du, Zhineng Chen, Yazhen Xie, Weikang Bai, Hao Feng, Wei Shi, Yuchen Su, Can Huang, and Yu-Gang Jiang. Unirec-0.1b: Unified text and formula recognition with 0.1b parameters. arXiv preprint arXiv:2512.21095, 2025.

[11] Shuaiqi Duan, Yadong Xue, Weihan Wang, Zhe Su, Huan Liu, Sheng Yang, Guobing Gan, Guo Wang, Zihan Wang, Shengdong Yan, Dexin Jin, Yuxuan Zhang, Guohong Wen, Yanfeng Wang, Yutao Zhang, Xiaohan Zhang, Wenyi Hong, Yukuo Cen, Da Yin, Bin Chen, Wenmeng Yu, Xiaotao Gu, and Jie Tang. Glm-ocr technical report, 2026. URL https://arxiv.org/abs/2603.10910.

[12] Hao Feng, Shu Wei, Xiang Fei, Wei Shi, Yingdong Han, Lei Liao, Jinghui Lu, Binghong Wu, Qi Liu, Chunhui Lin, et al. Dolphin: Document image parsing via heterogeneous anchor prompting. In Findings of the Association for Computational Linguistics: ACL 2025, pages 21919–21936, 2025.

[13] Hao Feng, Wei Shi, Ke Zhang, Xiang Fei, Lei Liao, Dingkang Yang, Yongkun Du, Xuecheng Wu, Jingqun Tang, Yang Liu, Hong Chen, and Can Huang. Dolphin-v2: Universal document parsing via scalable anchor prompting. arXiv preprint arXiv:2602.05384, 2026. URL https://arxiv.org/abs/2602.05384.

[14] Gemini Team. A new era of intelligence with Gemini 3. https://blog.google/products-and-platforms/products/gemini/gemini-3/, November 2025. Google Blog post.

[15] Gemini Team. Gemini 3.1 Pro: A smarter model for your most complex tasks. https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-1-pro/, February 2026. Google Blog post.

[16] Alexander Groleau, Kok Wei Chee, Stefan Larson, Samay Maini, and Jonathan Boarman. Augraphy: A data augmentation library for document images. In International Conference on Document Analysis and Recognition, pages 384–401. Springer, 2023.

[17] Anwen Hu, Haiyang Xu, Jiabo Ye, Ming Yan, Liang Zhang, Bo Zhang, Ji Zhang, Qin Jin, Fei Huang, and Jingren Zhou. mPLUG-DocOwl 1.5: Unified structure learning for OCR-free document understanding. In Findings of the Association for Computational Linguistics: EMNLP 2024, pages 3096–3120, 2024.

[18] Ailin Huang, Chengyuan Yao, Chunrui Han, Fanqi Wan, Hangyu Guo, Haoran Lv, Hongyu Zhou, Jia Wang, Jian Zhou, Jianjian Sun, Jingcheng Hu, Kangheng Lin, Liang Zhao, Mitt Huang, Song Yuan, Wenwen Qu, Xiangfeng Wang, Yanlin Lai, Yingxiu Zhao, Yinmin Zhang, Yukang Shi, Yuyang Chen, Zejia Weng, Ziyang Meng, Ang Li, Aobo Kong, Bo Dong, Changyi Wan, David Wang, Di Qi, Dingming Li, En Yu, Guopeng Li, Haiquan Yin, Han Zhou, Hanshan Zhang, Haolong Yan, Hebin Zhou, Hongbo Peng, Jiaran Zhang, Jiashu Lv, Jiayi Fu, Jie Cheng, Jie Zhou, Jisheng Yin, Jingjing Xie, Jingwei Wu, Jun Zhang, Junfeng Liu, Kaijun Tan, Kaiwen Yan, Liangyu Chen, Lina Chen, Mingliang Li, Qian Zhao, Quan Sun, Shaoliang Pang, Shengjie Fan, Shijie Shang, Siyuan Zhang, Tianhao You, Wei Ji, Wuxun Xie, Xiaobo Yang, Xiaojie Hou, Xiaoran Jiao, Xiaoxiao Ren, Xiangwen Kong, Xin Huang, Xin Wu, Xing Chen, Xinran Wang, Xuelin Zhang, Yana Wei, Yang Li, Yanming Xu, Yeqing Shen, Yuang Peng, Yue Peng, Yu Zhou, Yusheng Li, Yuxiang Yang, Yuyang Zhang, Zhe Xie, Zhewei Huang, Zhenyi Lu, Zhimin Fan, Zihui Cheng, Daxin Jiang, Qi Han, Xiangyu Zhang, Yibo Zhu, and Zheng Ge. Step3-vl-10b technical report. arXiv preprint arXiv: 2601.09668, 2026.

[19] Zuming Huang, Jun Huang, Kexuan Ren, Baode Wang, Weizhen Li, Jianming Feng, Yu Wang, Yichen Yao, Shijun Lin, Yige Tang, et al. Infinity-Parser2 technical report. arXiv preprint arXiv:2607.07836, 2026.

[20] Geewook Kim, Teakgyu Hong, Moonbin Yim, JeongYeon Nam, Jinyoung Park, Jinyeong Yim, Wonseok Hwang, Sangdoo Yun, Dongyoon Han, and Seunghyun Park. OCR-free document understanding transformer. In European Conference on Computer Vision, pages 498–517. Springer, 2022.

[21] Tencent Youtu Lab. Youtu-parsing: Perception, structuring and recognition via high-parallelism decoding. arXiv preprint arXiv:2601.20430, 2026. URL https://arxiv.org/abs/2601.20430.

[22] Kenton Lee, Mandar Joshi, Iulia Raluca Turc, Hexiang Hu, Fangyu Liu, Julian Martin Eisenschlos, Urvashi Khandelwal, Peter Shaw, Ming-Wei Chang, and Kristina Toutanova. Pix2Struct: Screenshot parsing as pretraining for visual language understanding. In International Conference on Machine Learning, pages 18893–18912. PMLR, 2023.

[23] Gengluo Li, Pengyuan Lyu, Chengquan Zhang, Huawen Shen, Liang Wu, Xingyu Wan, Gangyan Zeng, Han Hu, Can Ma, and Yu Zhou. Towards real-world document parsing via realistic scene synthesis and document-aware training. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 23709–23719, 2026.

[24] Gengluo Li, Xingyu Wan, Shangpin Peng, Weinong Wang, Hao Feng, Yongkun Du, Binghong Wu, Zheng Ruan, Zhiqiong Lu, Liang Wu, et al. HunyuanOCR-1.5: Making lightweight OCR VLMs faster and better. arXiv preprint arXiv:2607.04884, 2026.

[25] Yumeng Li, Guang Yang, Hao Liu, Bowen Wang, and Colin Zhang. dots.ocr: Multilingual document layout parsing in a single vision-language model. arXiv preprint arXiv:2512.02498, 2025.

[26] Zhang Li, Yuliang Liu, Qiang Liu, Zhiyin Ma, Ziyang Zhang, Shuo Zhang, Biao Yang, Zidun Guo, Jiarui Zhang, Xinyu Wang, et al. MonkeyOCR: Document parsing with a structure-recognition-relation triplet paradigm. arXiv preprint arXiv:2506.05218, 2025.

[27] Zhiheng Li, Zongyang Ma, Jiaxian Chen, Jianing Zhang, Zhaolong Su, Yutong Zhang, Zhiyin Yu, Ruiqi Liu, Xiaolei Lv, Bo Li, et al. How far is document parsing from solved? PureDocBench: A source-traceable benchmark across clean, degraded, and real-world settings. arXiv preprint arXiv:2605.07492, 2026.

[28] Zhenghao Lin, Zhibin Gou, Yeyun Gong, Xiao Liu, Yelong Shen, Ruochen Xu, Chen Lin, Yujiu Yang, Jian Jiao, Nan Duan, et al. Rho-1: Not all tokens are what you need for pretraining. In Advances in Neural Information Processing Systems, volume 37, 2024. doi: 10.52202/079017-0914.

[29] Evan Z Liu, Behzad Haghgoo, Annie S Chen, Aditi Raghunathan, Pang Wei Koh, Shiori Sagawa, Percy Liang, and Chelsea Finn. Just train twice: Improving group robustness without training group information. In International conference on machine learning, pages 6781–6792. PMLR, 2021.

[30] Yuan Liu, Zhongyin Zhao, Le Tian, Haicheng Wang, Xubing Ye, Yangxiu You, Zilin Yu, Chuhan Wu, Xiao Zhou, Yang Yu, and Jie Zhou. Points-reader: Distillation-free adaptation of vision-language models for document conversion. arXiv preprint arXiv:2509.01215, 2025.

[31] Logics-MLLM Team. Logics-Parsing-v2. https://huggingface.co/Logics-MLLM/Logics-Parsing-v2, 2026. Hugging Face model card.

[32] Shiyin Lu, Yang Li, Yu Xia, Yuwei Hu, Shanshan Zhao, Yanqing Ma, Zhichao Wei, Yinglun Li, Lunhao Duan, Jianshan Zhao, Yuxuan Han, Haijun Li, Wanying Chen, Junke Tang, Chengkun Hou, Zhixing Du, Tianli Zhou,

Wenjie Zhang, Huping Ding, Jiahe Li, Wen Li, Gui Hu, Yiliang Gu, Siran Yang, Jiamang Wang, Hailong Sun, Yibo Wang, Hui Sun, Jinlong Huang, Yuping He, Shengze Shi, Weihong Zhang, Guodong Zheng, Junpeng Jiang, Sensen Gao, Yi-Feng Wu, Sijia Chen, Yuhui Chen, Qing-Guo Chen, Zhao Xu, Weihua Luo, and Kaifu Zhang. Ovis2.5 technical report. arXiv preprint arXiv: 2508.11737, 2025.

[33] Souvik Mandal, Ashish Talewar, Paras Ahuja, and Prathamesh Juvatkar. Nanonets-ocr-s: A model for transforming documents into structured markdown with intelligent content recognition and semantic tagging, 2025.

[34] Souvik Mandal, Ashish Talewar, Siddhant Thakuria, Paras Ahuja, and Prathamesh Juvatkar. Nanonets-OCR2: A model for transforming documents into structured markdown with intelligent content recognition and semantic tagging. https://huggingface.co/nanonets/Nanonets-OCR2-3B, 2025. Hugging Face model card.

[35] Moonshot AI. Kimi-K2.6. https://huggingface.co/moonshotai/Kimi-K2.6, 2026. Hugging Face model card.

[36] Ahmed Nassar, Matteo Omenetti, Maksym Lysak, Nikolaos Livathinos, Christoph Auer, Lucas Morin, Rafael Teixeira de Lima, Yusik Kim, A Said Gurbuz, Michele Dolfi, et al. SmolDocling: An ultra-compact vision-language model for end-to-end multi-modal document conversion. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 21972–21983, 2025.

[37] Junbo Niu, Zheng Liu, Zhuangcheng Gu, Bin Wang, Linke Ouyang, Zhiyuan Zhao, Tao Chu, Tianyao He, Fan Wu, Qintong Zhang, et al. MinerU2.5: A decoupled vision-language model for efficient high-resolution document parsing. In Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 6: Industry Track), pages 13–42. Association for Computational Linguistics, 2026. doi: 10.18653/v1/2026.acl-industry.3.

[38] OpenAI. Introducing GPT-5.2. https://openai.com/index/introducing-gpt-5-2/, December 2025. OpenAI Blog post.

[39] Linke Ouyang, Yuan Qu, Hongbin Zhou, Jiawei Zhu, Rui Zhang, Qunshu Lin, Bin Wang, Zhiyuan Zhao, Man Jiang, Xiaomeng Zhao, et al. OmniDocBench: Benchmarking diverse PDF document parsing with comprehensive annotations. In 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 24838-24848. IEEE, 2025.

[40] Jake Poznanski, Jon Borchardt, Jason Dunkelberger, Regan Huff, Daniel Lin, Aman Rangapur, Christopher Wilhelm, Kyle Lo, and Luca Soldaini. olmOCR: Unlocking Trillions of Tokens in PDFs with Vision Language Models, 2025. URL https://arxiv.org/abs/2502.18443.

[41] Jake Poznanski, Luca Soldaini, and Kyle Lo. olmocr 2: Unit test rewards for document ocr, 2025. URL https://arxiv.org/abs/2510.19817.

[42] Qwen Team. Qwen3.5: Towards native multimodal agents, February 2026. URL https://qwen.ai/blog?id=qwen3.5.

[43] Ozan Sener and Silvio Savarese. Active learning for convolutional neural networks: A core-set approach. In International Conference on Learning Representations, 2018.

[44] Xiaohongshu Inc. Super Intelligence Team. Firered-ocr technical report. arXiv preprint arXiv:2603.01840, 2026. URL https://arxiv.org/abs/2603.01840.

[45] Hunyuan Vision Team, Pengyuan Lyu, Xingyu Wan, Gengluo Li, Shangpin Peng, Weinong Wang, Liang Wu, Huawen Shen, Yu Zhou, Canhui Tang, Qi Yang, Qiming Peng, Bin Luo, Hower Yang, Xinsong Zhang, Jinnian Zhang, Houwen Peng, Hongming Yang, Senhao Xie, Longsha Zhou, Ge Pei, Binghong Wu, Rui Yan, Kan Wu, Jieneng Yang, Bochao Wang, Kai Liu, Jianchen Zhu, Jie Jiang, Linus, Han Hu, and Chengquan Zhang. HunyuanOCR Technical Report. arXiv preprint arXiv:2511.19575, 2025.

[46] Kimi Team, Tongtong Bai, Yifan Bai, Yiping Bao, S. H. Cai, Yuan Cao, Ziwei Chai, Y. Charles, H. S. Che, Cheng Chen, Guanduo Chen, Huarong Chen, Jia Chen, Jianlong Chen, Jun Chen, Kefan Chen, Liang Chen, Ruijue Chen, Xinhao Chen, Yanru Chen, Yanxu Chen, Yicun Chen, Yimin Chen, Yingjiang Chen, Yuankun Chen, Yujie Chen, Yutian Chen, Zhirong Chen, Ziwei Chen, Dazhi Cheng, Yean Cheng, Minghan Chu, Jialei Cui, Jiaqi Deng, Muxi Diao, Hao Ding, Mengfan Dong, Mengnan Dong, Yuxin Dong, Yuhao Dong, Angang Du, Chenzhuang Du, Dikang Du, Lingxiao Du, Yulun Du, Yu Fan, Shengjun Fang, Qiulin Feng, Yichen Feng, Garimugai Fu, Kelin Fu, Hongcheng Gao, Tong Gao, Yuyao Ge, Shangyi Geng, Chengyang Gong, Xiaochen Gong, Zhuoma Gongque, Qizheng Gu, Xinran Gu, Yicheng Gu, Longyu Guan, Shuhao Guan, Yuanying Guo, Xiaoru Hao, Dailan He, Tianhong He, Weiran He, Wenyang He, Yibo He, Yunjia He, Chao Hong, Hao Hu, Jiaxi Hu, Yangyang Hu, Zhenxing Hu, Ke Huang, Ruiyuan Huang, Weixiao Huang, Zhiqi Huang, Chaobo Jia, Tao

Jiang, Zhejun Jiang, Xinyi Jin, Yu Jing, Guokun Lai, Aidi Li, C. Li, Cheng Li, Fang Li, Guanghe Li, Guanyu Li, Haitao Li, Haoyang Li, Jia Li, Jingwei Li, Junxiong Li, Lincan Li, Mo Li, Weihong Li, Wentao Li, Xinhang Li, Xinhao Li, Yang Li, Yanhao Li, Yiwei Li, Yuxiao Li, Zhaowei Li, Zhaoxi Li, Zheming Li, Weilong Liao, Jiawei Lin, Xiaohan Lin, Yibo Lin, Zhishan Lin, Zichao Lin, Cheng Liu, Chenyu Liu, Hongzhang Liu, Liang Liu, Shaowei Liu, Shudong Liu, Shuran Liu, Tianwei Liu, Tianyu Liu, Weizhou Liu, Xiangyan Liu, Yangyang Liu, Yanming Liu, Yibo Liu, Yuanxin Liu, Zhengying Liu, Zhongnuo Liu, Enzhe Lu, Haoyu Lu, Zhiyuan Lu, G. Luo, Junyu Luo, Tongxu Luo, Yashuo Luo, Long Ma, Shaoguang Mao, Yuan Mei, Xin Men, Fanqing Meng, Zhiyong Meng, Yibo Miao, Minqing Ni, Kun Ouyang, Siyuan Pan, Bo Pang, Yuchao Qian, Ruoyu Qin, Zeyu Qin, Jiezhong Qiu, Bowen Qu, Zeyu Shang, Youbo Shao, Tianxiao Shen, Zhennan Shen, Juanfeng Shi, Lidong Shi, Shengyuan Shi, Feifan Song, Pengwei Song, Tianhui Song, Xiaoxi Song, Hongjin Su, Jianlin Su, Zhaochen Su, Lin Sui, Jinsong Sun, Junyao Sun, Tongyu Sun, Flood Sung, Yunpeng Tai, Chuning Tang, Heyi Tang, Xiaojuan Tang, Zhengyang Tang, Jiawen Tao, Shiyuan Teng, Chaoran Tian, Pengfei Tian, Bowen Wang, Chensi Wang, Chuang Wang, Congcong Wang, Dingkun Wang, Dinglu Wang, Dongliang Wang, Feng Wang, Hailong Wang, Haiming Wang, Hao Wang, Hengzhi Wang, Huaqing Wang, Hui Wang, Jiahao Wang, Jinhong Wang, Jiuzheng Wang, Kaixin Wang, Linian Wang, Qibin Wang, Shengjie Wang, Shuyi Wang, Si Wang, Wei Wang, Xiaochen Wang, Xinyuan Wang, Yao Wang, Yejie Wang, Yipu Wang, Yiqin Wang, Yucheng Wang, Yuzhi Wang, Zhaoji Wang, Zhaowei Wang, Zhengtao Wang, Zhexu Wang, Zifan Wang, Zihan Wang, Zizhe Wang, Chu Wei, Ming Wei, Chuan Wen, Zichen Wen, Chengjie Wu, Haoning Wu, Junyan Wu, Rucong Wu, Wenhao Wu, Yuefeng Wu, Yuhao Wu, Yuxin Wu, Zijian Wu, Chenjun Xiao, Jin Xie, Xiaotong Xie, Yuchong Xie, Bowei Xing, Boyu Xu, Jianfan Xu, Jing Xu, Jinjing Xu, L. H. Xu, Lin Xu, Suting Xu, Weixin Xu, Xinbo Xu, Xinran Xu, Yangchuan Xu, Yichang Xu, Yuemeng Xu, Zelai Xu, Ziyao Xu, Junjie Yan, Yuzi Yan, Guangyao Yang, Hao Yang, Junwei Yang, Kai Yang, Ningyuan Yang, Xiaofei Yang, Xinlong Yang, Xinyu Yang, Ying Yang, Yi Yang, Yi Yang, Zhen Yang, Zhilin Yang, Zonghan Yang, Haotian Yao, Dan Ye, Haoran Ye, Wenjie Ye, Zhuorui Ye, Peng Yebo, Bohong Yin, Chengzhen Yu, Longhui Yu, Tao Yu, Tianxiang Yu, Enming Yuan, Mengjie Yuan, Xiaokun Yuan, Yang Yue,
Weihao Zeng,
Dunyuan Zha,
Haobing Zhan,
Dehao Zhang,
Hao Zhang,
Jin Zhang,
Puqi Zhang,
Qiao Zhang,
Rui Zhang,
Xiaobin Zhang,
Xiaoyun Zhang,
Y. Zhang,
Yadong Zhang,
Yangkun Zhang,
Yichi Zhang,
Yizhi Zhang,
Yongting Zhang,
Yu Zhang,
Yushun Zhang,
Yutao Zhang,
Yutong Zhang,
Zheng Zhang,
Chenguang Zhao,
Feifan Zhao,
Jinxiang Zhao,
Shuai Zhao,
Xiangyu Zhao,
Xuanle Zhao,
Yikai Zhao,
Zijia Zhao,
Huabin Zheng,
Ruihan Zheng,
Shaojie Zheng,
Tengyang Zheng,
Junfeng Zhong,
Longguang Zhong,
Weiming Zhong,
M. Zhou,
Runjie Zhou,
Xinyu Zhou,
Zaida Zhou,
Jinguo Zhu,
Liya Zhu,
Xinhao Zhu,
Yuxuan Zhu,
Zhen Zhu,
Jingze Zhuang,
Weiyu Zhuang,
Ying Zou,
and Xinxing Zu.
Kimi k2.5: Visual agentic intelligence. arXiv preprint arXiv: 2602.02276.
2026.

[47] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, et al. SigLIP 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. arXiv preprint arXiv:2502.14786, 2025.

[48] Floor Verhoeven, Tanguy Magne, and Olga Sorkine-Hornung. UVDoc: Neural grid-based document unwarping. In SIGGRAPH Asia 2023 Conference Papers, pages 1–11, 2023.

[49] Baode Wang, Biao Wu, Weizhen Li, Meng Fang, Zuming Huang, Jun Huang, Yanjie Liang, Haozhe Wang, Ling Chen, Wei Chu, and Yuan Qi. Infinity-Parser: Layout-aware reinforcement learning with high-quality document parsing dataset. In Findings of the Association for Computational Linguistics: ACL 2026, pages 1647–1667. Association for Computational Linguistics, 2026. doi: 10.18653/v1/2026.findings-acl.82. URL https://aclanthology.org/2026.findings-acl.82/.

[50] Bin Wang, Fan Wu, Linke Ouyang, Zhuangcheng Gu, Rui Zhang, Renqiu Xia, Botian Shi, Bo Zhang, and Conghui He. Image over text: Transforming formula recognition evaluation with character detection matching. In 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 19681–19690. IEEE, 2025.

[51] Bin Wang, Tianyao He, Linke Ouyang, Fan Wu, Zhiyuan Zhao, Tao Chu, Yuan Qu, Zhenjiang Jin, Weijun Zeng, Ziyang Miao, et al. MinerU2.5-Pro: Pushing the limits of data-centric document parsing at scale. arXiv preprint arXiv:2604.04771, 2026.

[52] Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui, Xingguang Wei, Zhaoyang Liu, Linglin Jing, Shenglong Ye, Jie Shao, Zhaokai Wang, Zhe Chen, Hongjie Zhang, Ganlin Yang, Haomin Wang, Qi Wei, Jinhui Yin, Wenhao Li, Erfei Cui, Guanzhou Chen, Zichen Ding, Changyao Tian, Zhenyu Wu, Jingjing Xie, Zehao Li, Bowen Yang, Yuchen Duan, Xuehui Wang, Zhi Hou, Haoran Hao, Tianyi Zhang, Songze Li, Xiangyu Zhao, Haodong Duan, Nianchen Deng, Bin Fu, Yinan He, Yi Wang, Conghui He, Botian Shi, Junjun He, Yingtong Xiong, Han Lv, Lijun Wu, Wenqi Shao, Kaipeng Zhang, Huipeng Deng, Biqing Qi, Jiaye Ge, Qipeng Guo,

Wenwei Zhang, Songyang Zhang, Maosong Cao, Junyao Lin, Kexian Tang, Jianfei Gao, Haian Huang, Yuzhe Gu, Chengqi Lyu, Huanze Tang, Rui Wang, Haijun Lv, Wanli Ouyang, Limin Wang, Min Dou, Xizhou Zhu, Tong Lu, Dahua Lin, Jifeng Dai, Weijie Su, Bowen Zhou, Kai Chen, Yu Qiao, Wenhai Wang, and Gen Luo. Internvl3.5: Advancing open-source multimodal models in versatility, reasoning, and efficiency, 2025. URL https://arxiv.org/abs/2508.18265.

[53] Haoran Wei, Lingyu Kong, Jinyue Chen, Liang Zhao, Zheng Ge, Jinrong Yang, Jianjian Sun, Chunrui Han, and Xiangyu Zhang. Vary: Scaling up the vision vocabulary for large vision-language models. In European Conference on Computer Vision, pages 408–424. Springer, 2024.

[54] Haoran Wei, Yaofeng Sun, and Yukun Li. Deepseek-ocr: Contexts optical compression. arXiv preprint arXiv:2510.18234, 2025.

[55] Haoran Wei, Yaofeng Sun, and Yukun Li. Deepseek-ocr 2: Visual causal flow. arXiv preprint arXiv:2601.20552, 2026.

[56] Mengzhou Xia, Sadhika Malladi, Suchin Gururangan, Sanjeev Arora, and Danqi Chen. LESS: Selecting influential data for targeted instruction tuning. In Proceedings of the 41st International Conference on Machine Learning, volume 235 of Proceedings of Machine Learning Research, pages 54104–54132. PMLR, 2024.

[57] Sang Michael Xie, Hieu Pham, Xuanyi Dong, Nan Du, Hanxiao Liu, Yifeng Lu, Percy S Liang, Quoc V Le, Tengyu Ma, and Adams Wei Yu. DoReMi: Optimizing data mixtures speeds up language model pretraining. Advances in Neural Information Processing Systems, 36:69798–69818, 2023.

[58] Youyang Yin, Huanhuan Liu, YY, Qunyi Xie, Chaorun Liu, Shiqi Yang, Shaohua Wang, Zhanlong Liu, Hao Zou, Jinyue Chen, Shu Wei, Jingjing Wu, Mingxin Huang, Zhen Wu, Guibin Wang, Tengyu Du, and Lei Jia. Unlimited ocr works, 2026. URL https://arxiv.org/abs/2606.23050.

[59] Hao Yu, Jiabo Zhan, Kang Liu, Linnan Zhao, Dongxu Yue, Rui Chen, Jinglin Wang, Chong Sun, Chen Li, Jing Lyu, et al. PaDoc: Layout-grounded parallel decoding for document parsing. arXiv preprint arXiv:2608.06146, 2026.

[60] Tianyu Yu, Zefan Wang, Chongyi Wang, Fuwei Huang, Wenshuo Ma, Zhihui He, Tianchi Cai, Weize Chen, Yuxiang Huang, Yuanqian Zhao, et al. MiniCPM-V 4.5: Cooking efficient MLLMs via architecture, data, and training recipe. arXiv preprint arXiv:2509.18154, 2025. URL https://arxiv.org/abs/2509.18154.

[61] Zelun Zhang, Hongen Liu, Suyin Liang, Yubo Zhang, Yiqing Xiang, Jiaxuan Liu, Ting Sun, Manhui Lin, Yue Zhang, Changda Zhou, et al. PaddleOCR-VL-1.6: Expanding the frontier of document parsing with under-optimized region refinement and progressive post-training. arXiv preprint arXiv:2606.03264, 2026.

[62] Linnan Zhao, Kang Liu, Hao Yu, Jiabo Zhan, Chong Sun, and Chen Li. OCR-EDR: Rendering-aware diagnosis and repair for closed-loop OCR improvement. arXiv preprint arXiv:2609.03445, 2026. URL https://arxiv.org/abs/2609.03445.

[63] Handong Zheng, Yumeng Li, Kaile Zhang, Liang Xin, Guangwei Zhao, Hao Liu, Jiayu Chen, Jie Lou, Qi Fu, Rui Yang, et al. Multimodal OCR: Parse anything from documents. arXiv preprint arXiv:2603.13032, 2026.

[64] Xu Zhong, Elaheh Shafiei Bavani, and Antonio Jimeno Yepes. Image-based table recognition: Data, model, and evaluation. In European Conference on Computer Vision, pages 564–580. Springer, 2020.

[65] Yufeng Zhong, Lei Chen, Zhixiong Zeng, Xuanle Zhao, Deyang Jiang, Liming Zheng, Jing Huang, Haibo Qiu, Peng Shi, Siqi Yang, and Lin Ma. Reading or reasoning? format decoupled reinforcement learning for document OCR. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 33164-33173, 2026.

[66] Yufeng Zhong, Lei Chen, Xuanle Zhao, Wenkang Han, Liming Zheng, Jing Huang, Deyang Jiang, Yilin Cao, Lin Ma, and Zhixiong Zeng. Ocrverse: Towards holistic ocr in end-to-end vision-language models. arXiv preprint arXiv:2601.21639, 2026.

## A Document Parsing System Prompt

The following fixed system prompt is used for document-parsing training and inference across all controlled variants.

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

Please strictly follow these guidelines to ensure accuracy and consistency in the conversion. Your task is to accurately convert the content of the PDF image into Markdown format without adding any extra explanations or comments.

## B Qualitative Case Studies

### B.1 Stage-wise Comparisons

For qualitative analysis, pages are ranked within each benchmark split by the Stage II per-page Overall score, averaged over the same three inference runs. We scan each ranking in descending order and retain three pages with a Stage I Overall below 70, subject to the additional requirement that the scored discrepancy be attributable to a localized and unambiguous error mechanism. The displayed prediction for each stage is taken from its median-scoring run. The resulting examples complement the aggregate comparison by separating recurrent structural failures from isolated recognition errors; they are not intended to estimate error prevalence.

Figures 9, 10, 11, and 12 present the twelve stage-wise examples. Across these cases, Stage II corrects several failure modes: omitted tabular regions, column-major reading order, unpaired field-value labels, omitted diagram and peripheral content, page-wide or local overuse of table markup, loss of mathematical serialization, and cross-document hallucination. Residual numeric and character-level transcription errors remain in the Real Degraded examples, showing that stronger structural recovery does not eliminate recognition errors under physical acquisition conditions. These observations are consistent with the larger aggregate gains on the degraded PureDocBench tracks in Table 4.

![](images/681685a9544d2a86f5077ec7ca0c4d39c4ebfc80b1696ec51a7ba1431a6c5825.webp)  
☐ Highlighted source regions localize the comparison. Displayed text preserves the model serialization; red type marks literal error spans, and ellipses mark omitted spans.  
Figure 9 OmniDocBench v1.6. Stage I omits the Sudoku grid in (a), drops a semantic hierarchy in (b), and misses peripheral title and footer text in (c); Stage II restores the corresponding structure and coverage.

![](images/5892650ad3bdffa2c5cffc5bcc46c47b64f543d7b37706b3b79757b771f96647.webp)  
☐ Highlighted source regions localize the comparison. Displayed text preserves the model serialization; red type marks literal error spans, and ellipses mark omitted spans.  
Figure 10 PureDocBench Clean. Stage I collapses page hierarchy in (a), reads a 3-column pickup grid in column-major order in (b), and omits both carotid hemodynamics tables in (c). Stage II restores the document hierarchy, intended reading order, and measurement grids.

(a) Formula serialization  
![](images/43ec35909491b59c21821d7756ecb58d1a1d44dc7830874de1df232e4421e5e6.webp)

执行检修、换模、开盖、进入防护罩内作业前，必须进行 Lockout / Tagout。

用于决定异常响应是否升级为 maintenance escalation 或生产会议通报项。

<tr><td>Diluted EPSNote 2</td><td>\$3.28</td><td>
\$2.54</td><td>\$1.25</td><td>+29.1%</td></tr>

<tr><td colspan="5">NOTE: This consolidated statement of operations reflects combined performance across all operating segments including:

## (b) Table-boundary recovery

执行检修、换模、开盖、进入防护罩内作业前，必须进行Lockout/Tagout。

<tr><td colspan="5">AUDITOR&#x27;S CERTIFICATION: This Consolidated Statement of Operations, including all notes and supplementary schedules, has been audited . . . </td></tr><tr>
<td>Chief Financial Officer</td><td>Controller</td><td>
</td><td>Chief Executive Officer</td><td><td></td></tr>
...

![](images/1ebd7469cebf9c1208eaec58754f7c73fb5b760edb76e333ed40551ea8a35b08.webp)

\$\$Downtime\ Risk = Fault\ Frequency \times Recovery\ Time\$\$

用于决定异常响应是否升级为 maintenance escalation 或生产会议通报项。

## Overall: 51.76 → 98.59 TextEdit: 0.862 → 0.027

<tr><td>Diluted EPSNote 2</td><td>\$3.28</td><td>\$2.54</td><td>\$1.25</td><td>+29.1%</td></tr>

NOTE: This consolidated statement of operations reflects combined performance across all operating segments including:

AUDITOR'S CERTIFICATION: This Consolidated Statement of Operations, including all notes and supplementary schedules, has been audited

Chief Financial Officer

Controller

Chief Executive Officer

## (c) Field-value pairing

![](images/eb5591e66495fd60db1d706c051c6fb9489c9420910bdd607d31098638742e1e.webp)

![](images/20db275a36244572650e6714e8d611f086b04fd348e036711c1f4214a1d6b3dc.webp)  
☐ Highlighted source regions localize the comparison. Displayed text preserves the model serialization; red type marks literal error spans, and ellipses mark omitted spans.

## Overall: 57.25 → 92.47 TextEdit: 0.428 → 0.075

Device Model 设备型号: GW-IoT-4200 Edge Gateway
Current FW 当前固件: v4.1.8 (build 20250911)
Target FW 目标固件: v4.2.1 (build 20260401)
Build Date 构建日期: 2026-04-01 08:30:00 UTC
Architecture 架构: ARMv8-A Cortex-A72
Image Size 镜像大小: 48.7 MB
## [NEW] 新增功能 / New Features
...

Figure 11 PureDocBench Digital Degraded. Stage I loses display-math serialization in (a), extends a table across non-tabular notes in (b), and splits metadata labels from their values in (c). Stage II restores formula serialization and table boundaries and re-pairs the firmware fields.

![](images/3d53af536f796f8caa05c0e28c35979dd345c5c42a442b2ba24fdbda4e4d4817.webp)  
☐ Highlighted source regions localize the comparison. Displayed text preserves the model serialization; red type marks literal error spans, and ellipses mark omitted spans.  
Figure 12 PureDocBench Real Degraded. Stage I diverges into unrelated Chinese disclosure text and repeated mathematics in (a), loses formula serialization in (b), and overtabularizes a clinical form in (c). Stage II restores page-consistent newspaper content, mathematical serialization, and linear section structure, while localized recognition errors remain under physical acquisition conditions.

### B.2 Results across Document Scenarios

Figures 13, 14, 15, and 16 show the model's predictions across diverse document scenarios. Each comparison contains the input, the complete predicted Markdown, and its rendering; a display-only transcription correction is disclosed in the corresponding caption.

Across these scenarios, the model preserves reading order while representing tables with HTML and mathematical expressions with LaTeX.

![](images/table-2fc63401de9a01802ec5cec233b1007d73abbd52973d57247307215e880c74d1.webp)

Figure 13 Qualitative examples on formula-rich documents. Each row shows the input, the predicted Markdown and its rendered output.

Since $\lim_{t\to \infty}(|z_t,N_t,x) = 0$ for every $x\in X$ we can choose inductive a subsequence $(N_k^{\prime})$ of $(N_k)$ such that $\max_{i,j\in I^{-1}}|\{z_t,N_t,x|,z_{i,n,t}\}| \leqslant \frac{1}{2\pi}$ for every $k\in \mathbb{N}$. Then for every subsequence $(N_k^n)$ of $(N_k)$, we have $\max_{i,j\in I^{-1}}|\{z_t,N_t,x|,z_{i,n,t}\}| \leqslant \frac{1}{2\pi}$ for every $k\in \mathbb{N}$. Using this estimate and expanding the square below, we deduce that $\left\|E_{4(k|K)|Z,N_k^n}\right\|^2 \leqslant \frac{3}{4}$ for every $K\in \mathbb{N}$. The result follows. The following consequence of the previous result shows that rather general mean convergence results for multiple ergodic averages hold once an extra averaging is introduced. Only part (ii) will be used later on, part (i) is for expository reasons only to showcase the general principle used. Cororallary 5. Let $T_1,\ldots,T_i$ be measure preserving transformations (not necessarily commuting) on a probability space $(X,X_\mu$ and $A_1,\ldots,a_i)\cap N\to Z$ be sequences. (i) Every sequence $N_K\to \infty$ has a subsequence $N_K^\prime \to \infty$ such that the following holds: for all $f_1,\ldots,f_i\in L^\infty (\mu)$, if we let $A_N(f_1,\ldots,f_i):= A_{m(N)}T_n^{m(0)}f_1\dots T_n^{n(0)}f_i$ (46) for $N\in \mathbb{N}$, then the limit $\lim_{k\to \infty}E_{4(k|K)}A_N(f_1,\ldots,f_i)$ exists in $L^2 (\mu)$ (ii) Let $\mathcal{F}$ be a countable collection of functions in $L^*\langle \mu\rangle$ and for some $m\in [f]$, let $\mu = \int p_{m},d\mu$ be the ergodic decomposition of $\mu$ with respect to $m$. Then every sequence $N_K\to \infty$ has a subsequence $N_K^\prime \to \infty$ such that for some $L_K\to \infty$ the following holds: if $A_N(f_1,\ldots,f_i)$ is as in (46), then for $\mu -a.e.$ $x\in X$, the limit $\lim_{k\to \infty}E_{4(k|K)}A_N(f_1,\ldots,f_i)$ exists in $L^2 (p_{m,r})$ for all $f_j\in \mathcal{F}$, $j\in [f_j, j\neq m,$ and $f_m\in L^*\langle p_{m,r}\rangle$. Remarks. . . It important that $N_k^{\prime}$ and $L_K^\prime$ are chosen independently of the functions in F and the (uncountably many) functions $f_m\in L^*\langle p_{m,r}\rangle$, $x\in X$. • Note that in part (ii), the transformations $T_j^*,j\in [f_j, j\neq m,$ may not preserve the measures $p_{m,r}$. Proof. Without loss of generality we can assume that all functions involved are 1-bounded. We prove (i). We consider a countable collection of 1-bounded functions $\mathcal{G}$ that is dense in $L^2 (\mu)$ in the set of all measurable 1-bounded functions. Using weak compactness and a diagonal argument, we have that every sequence $N_k$ has a subsequence $N_k$ such that the weak limit $\lim_{t\to \infty}A_{N_k}(f_1,\ldots,f_i)$ exists for all $f_1,\ldots,f_i\in G$. Using Lemma 5.4 (for $x_{f_1,\ldots,k}\coloneqq A_N(f_1,\ldots,f_i)$, $f_1,\ldots,f_i\in G$ ), we get that $N_k$ has a subsequence $N_j$ such that the limit $\lim_{k\to \infty}E_{4(k|K)}A_N(f_1,\ldots,f_i)$ exists in $L^2 (\mu)$ for all $f_1,\ldots,f_i\in G$. Using the denseness property of $\mathcal{G}$, the fact that $T_1,\ldots,T_i$ preserve the measure $\mu$, and an approximation argument, we deduce a asserted convergence. We prove (ii). Since the collection $\mathcal{F}$ is countable, using a diagonal argument it suffices to get the conclusion for fixed $f_1,j\in [f_j, j\neq m$. So we fix $f_1,j\in [f_j, j\neq m$, and let $A_N(f_m):= A_N(f_1,\ldots,f_m,\ldots,f_i)$. $N\in \mathbb{N}$, where $A_N(f_1,\ldots,f_i)$ is as in (46). Recall

![](images/7062c242c18223de806e41a1354954b8d9dead12f77c19f707fc96f88e3fb9dc.webp)  
Figure 14 Qualitative examples on general documents. Each row shows the input, the predicted Markdown and its rendered output.

4. 表示重要：大意、困难、方便、可随。
1) It is important (necessary, difficult, convenient, possible) for sb. to do sb.
2) We think it necessary to do sb.
3) In play an important role in our life.
3b) Computers are how being used everywhere, whether in the government in schools or business. Some computers will be found in wrong home, too we have good reason to say that computers are playing an increasing importance role in our life and we have disappeared into the Computer Age.
5. 表示措施
1) We should take some effective measures.
2) We should try our best so overcome the difficulties.
3) We should do our owness in doing sb.
4) We should solve the problem that we are food with.
5b) The housing problem that we are food with is becoming more and more serious. Therefore, we must take some effective measures to solve it.
6. 表示变化
1) Some changes have taken place in the poor five years.
2) A great change will certainly be produced in the world's communications.
3) The computer has brought about my changes in education.
5b) Some changes have taken place in people's duty in the poor five years. The maps reasons for these changes are not for so tasks. Nowadays make and more people are switching from grain to

![](images/61749414b7a225af281664c76dd37da1c09739e0bd0b5f0fa2b043c39ff4c6cc.webp)

![](images/c7df38a15cd2f341eff259f74ae1a69ee09dbb9c054db8027d95fc67afbaa856.webp)  
Figure 15 Qualitative examples on scanned and photographed documents. Each row shows the input, the predicted Markdown and its rendered output.

## 4 表示重要、必要、困难、方便、可能

1) It is important (necessary, difficult, convenient, possible) for sb. to do sth.

例：Computers are now being used everywhere, whether in the government, in schools or business. Soon, computers will be found in every home, too. We have good reason to say that computers are playing an increasingly important role in our life and we have stepped into the Computer Age.

## 5 表示措施

2) We should try our best to overcome the difficulties.

例：The housing problem that we are faced with is becoming more and more serious. Therefore, we must take some effective measures to solve it.

## 6 表示变化

例: Some changes have taken place in people's diet in the past five years. The major reasons for these changes are not far to seek. Nowadays, more and more people are switching from grain to

## ##习作

## ##那一刻，我长大了

翻阅影集、日记……回忆自己成长的历程，有没有某一个时刻、某一件事情让你突然觉得自己长大了？

今年我过生日，妈妈给我切蛋糕的时候，我发现她的眼角出现了浅浅的皱纹……

今天爷爷走了很远的路，给我买了一双心爱的球鞋。接过爷爷送来的球鞋，我感觉手上沉甸甸的……

三年级的时候，第一次在全校开学典礼上发言，我很紧张。看到同学们鼓励的目光，我又有了信心……

这次习作，写一件自己成长过程中印象最深的事情，要把事情的经过写清楚，还要把感到自己长大了的“那一刻”的情形写具体，记录当时的真实感受。题目自拟。

写完后和同学交流，看看有没有把“那一刻”的情形写具体，根据同学的意见进行修改。

## 查看原图

(1) 5y= (3x-5)\* {10}S;
(2) 5y= \ln(5x+7)\* {5}S;
(3) 5y= \sqrt{2x}S;
(4) 5y= \frac{1}{\sqrt{1+3n}}S.
11. 求下列函数的导数:
(1) 5y= (2x-1)\* {2}(2-3x)\* {3}S;
(2) 5y= (3x+2)\sin5xS;
(3) 5y = \mathrm{e} \* {2x}\cos 3xS;
(4) 5y= "x" \* "x".S
## 周1-2 B
1. 求下列函数的导数:
(1) 5y= \csc3\tan2c.S;
(2) 5y= (1+{\cos x}\sin5
(3) 5y= (x+1)(x+2)(x+3)S;
(4) 5y = x \* {(2)+ (1+x)-2)S
. 已知曲线 5y = x -3 \* 2-xS 和其上一点，这点的铺金标为 2，求由求正切曲线 5y = \tan xS 在点 S\left(\frac{\pi}{4}\), \right)S 的切线方程。
求下列函数的导数:
(1) 5y = 2(5x - 4)\* {2}S;
(2) 5y= (7x-4)\* {81}S;
(3) 5y= (3x-5)\* {"frac{3}[4]S};
(4) 5y = \mathrm{e} \* {2x + 1}S.
设原点 M 污 x 维作直线运动，在时刻 S\( \mathrm{e} \)[s]S，原点所在的位求从 1 s 到 3 s 这段时间内原点 M 的平均速度，原点 M 在于这段时间内的平均速度？
从时刻 t=0 开始的 S\( \mathrm{e} \)[s]S 内，通过某导体的电荷量（单 Sq=2t\*2\*2+3tS 表示，求第 5 秒时和第 7 秒时的电流强度 Sq'\_[s]S，设 到 43 A7
设 I 是 S y={frac{1}[s]S 图象的一条切线，证明 I 与坐标轴所图成的三

## 4 表示重要、必要、困难、方便、可能

1) It is important (necessary, difficult, convenient, possible) for sb. to do sth.

例：Computers are now being used everywhere, whether in the government, in schools or business. Soon, computers will be found in every home, too. We have good reason to say that computers are playing an increasingly important role in our life and we have stepped into the Computer Age.

## 5 表示措施

例：The housing problem that we are faced with is becoming more and more serious. Therefore, we must take some effective measures to solve it.

## 6 表示变化

## 习作

## 那一刻，我长大了

翻阅影集、日记……回忆自己成长的历程，有没有某一个时刻、某一件事情让你突然觉得自己长大了？
今年我过生日，妈妈给我切蛋糕的时候，我发现她的眼角出现了浅浅的皱纹……
今天爷爷走了很远的路，给我买了一双心爱的球鞋。接过爷爷送来的球鞋，我感觉手上沉甸甸的……
三年级的时候，第一次在全校开学典礼上发言，我很紧张。看到同学们鼓励的目光，我又有了信心……
这次习作，写一件自己成长过程中印象最深的事情，要把事情的经过写清楚，还要把感到自己长大了的“那一刻”的情形写具体，记录当时的真实感受。题目自拟。
写完后和同学交流，看看有没有把“那一刻”的情形写具体，根据同学的意见进行修改。

## 查看原图

(1) $y = (3x - 5)^{10}$;  
(2) $y = \ln (5x + 7)^{5}$;  
(3) $y = \sqrt{2x - 5}$;  
(4) $y = \frac{\sqrt{1 + 3x}}{y!}$.  
11. 求下列函数的导数：  
(1) $y = (2x - 1)^{3}(2 - 3x)^{3}$;  
(2) $y = (3x + 2)\sin 5x$;  
(3) $y = e^{bx}\cos 3x$;  
(4) $y = 2^x e^x$.  
题1-2 B  
1. 求下列函数的导数：  
(1) $y = \cos 3x\sin 2x$;  
(2) $y = (1 + \cos x)\sin$ (3) $y = (x + 1)(x + 2)(x + 3)$;  
(4) $y = x^{2}(x + 1)(x - 2)$. 已知曲线 $y = x^{3} - 2x$ 和其上一点，这点的横坐标为 2，求曲求正切曲线 $y = \tan x$ 在点（ $\frac{x}{t} - 1$ ）的切线方程。  
求下列函数的导数：  
(1) $y = 2(5x - 4)^{2}$;  
(2) $y = (7x - 4)^{31}$;  
(3) $y = (3x - 5)^{2}$;  
(4) $y = e^{bx - 1}$.  
设质点 M 沿 × 轴作直线运动，在时刻 $t(s)$，质点所在的位求从 1 s 到 3 s 这段时间内质点 M 的平均速度，质点 M 在于这段时间内的平均速度？  
从时刻 t=0 开始的 $t(s)$ 内，通过某导体的电荷量（单 $q = 2t^{2} + 3t$ 表示。求第 5 秒时和第 7 秒时的电流强度 $q'$，说到 43 A?  
设 l 是 $y = \frac{1}{2}$ 图象的一条切线，证明 l 与坐标轴所围成的三

<table><tr><td>NAME</td><td>CITY</td><td>HIGH SCHOOL</td><td>CLASS</td><td>HEIGHT</td><td>JERSEY</td><td>TEAM</td></tr><tr><td>Breon Pass</td><td>Reidsville</td><td>Reidsville High School</td><td>2021</td><td>5&#x27;11</td><td>4</td><td>4</td></tr><tr><td>Shakeel Moore</td><td>Cameron</td><td>Piedmont Classical</td><td>2019</td><td>6&#x27;0</td><td>21</td><td>4</td></tr><tr><td>John Michael Wright</td><td>Fayetteville</td><td>Northwood Temple Academy</td><td>2019</td><td>6&#x27;1</td><td>28</td><td>4</td></tr><tr><td>Jackson Gammons</td><td>High Point</td><td>Calvary Day School</td><td>2019</td><td>6&#x27;2</td><td>45</td><td>4</td></tr><tr><td>Aj Mckee</td><td>Charlotte</td><td>Independence High School</td><td>2019</td><td>6&#x27;3</td><td>52</td><td>4</td></tr><tr><td>Jalen Barr</td><td>Charlotte</td><td>Olympic</td><td>2019</td><td>6&#x27;4</td><td>69</td><td>4</td></tr><tr><td>Dillon Harrison</td><td>Monroe</td><td>Comenius School</td><td>2019</td><td>6&#x27;5</td><td>76</td><td>4</td></tr><tr><td>Williams Onyeodi</td><td>Raeford</td><td>Fayetteville Academy</td><td>2019</td><td>6&#x27;6</td><td>93</td><td>4</td></tr><tr><td>Gavin Rains</td><td>Trinity</td><td>Wheatmore High School</td><td>2019</td><td>6&#x27;7</td><td>100</td><td>4</td></tr><tr><td>Ben Beeker</td><td>Hendersonville</td><td>Hendersonville</td><td>2019</td><td>6&#x27;9</td><td>117</td><td>4</td></tr><tr><td>Jalen Benjamin</td><td>Raleigh</td><td>Leesville Road High School</td><td>2019</td><td>5&#x27;11</td><td>5</td><td>5</td></tr><tr><td>Riley Adams</td><td>Cary</td><td>Cape Fear Christian</td><td>2019</td><td>6&#x27;0</td><td>20</td><td>5</td></tr><tr><td>Justin Wright</td><td>Greenville</td><td>Farmville Central High School</td><td>2020</td><td>6&#x27;1</td><td>29</td><td>5</td></tr><tr><td>Jackson Gabriel</td><td>Denver</td><td>Lincoln Charter</td><td>2019</td><td>6&#x27;2</td><td>44</td><td>5</td></tr><tr><td>Caleb Mills</td><td>Arden</td><td>Asheville Christian</td><td>2019</td><td>6&#x27;3</td><td>53</td><td>5</td></tr><tr><td>Jaden Springer</td><td>Charlotte</td><td>Rocky River High School</td><td>2020</td><td>6&#x27;4</td><td>68</td><td>5</td></tr><tr><td>Donte Johnson</td><td>Snow Hill</td><td>Greene Central</td><td>2019</td><td>6&#x27;5</td><td>77</td><td>5</td></tr><tr><td>Noah Alfred</td><td>Colfax</td><td>Northwest Guilford</td><td>2021</td><td>6&#x27;6</td><td>92</td><td>5</td></tr><tr><td>Imajae Dodd</td><td>Walstonburg</td><td>Greene Central High</td><td>2019</td><td>6&#x27;7</td><td>101</td><td>5</td></tr><tr><td>Beau Maye</td><td>Huntersville</td><td>Hough High School</td><td>2020</td><td>6&#x27;9</td><td>116</td><td>5</td></tr><tr><td>Jalen Cone</td><td>Kernersville</td><td>Walkertown High School</td><td>2020</td><td>5&#x27;11</td><td>6</td><td>6</td></tr><tr><td>Lawrence Frost</td><td>Raleigh</td><td>Athens Drive High School</td><td>2020</td><td>6&#x27;0</td><td>19</td><td>6</td></tr><tr><td>Lee Langstaff</td><td>Asheville</td><td>Carolina Day School</td><td>2020</td><td>6&#x27;1</td><td>30</td><td>6</td></tr><tr><td>Ford Cooper</td><td>Matthews</td><td>Carmel Christian School</td><td>2020</td><td>6&#x27;2</td><td>43</td><td>6</td></tr><tr><td>Christain Hampton</td><td>Greensboro</td><td>Northwest Guilford</td><td>2020</td><td>6&#x27;3</td><td>54</td><td>6</td></tr><tr><td>DeMarcus Johnson</td><td>Mooresville</td><td>Lake Norman High School</td><td>2019</td><td>6&#x27;4</td><td>67</td><td>6</td></tr><tr><td>Jace McKenney</td><td>Southport</td><td>South Brunswick High School</td><td>2019</td><td>6&#x27;5</td><td>78</td><td>6</td></tr><tr><td>Matthew Smith</td><td>Matthews</td><td>Independence High School</td><td>2019</td><td>6&#x27;6</td><td>91</td><td>6</td></tr><tr><td>Jaden Seymour</td><td>Charlotte</td><td>Northside Christian</td><td>2020</td><td>6&#x27;7</td><td>102</td><td>6</td></tr><tr><td>Patrick Williams</td><td>Charlotte</td><td>West Charlotte</td><td>2019</td><td>6&#x27;8</td><td>115</td><td>6</td></tr></table>

<table><tr><td rowspan="2">Methods</td><td colspan="2">D→3A</td><td colspan="2">MA→D</td><td colspan="2">D→MS</td><td colspan="2">M→D</td><td colspan="2">MA→MS</td><td colspan="2">MS→MA</td></tr><tr><td>R1</td><td>mAP</td><td>R1</td><td>mAP</td><td>R1</td><td>mAP</td><td>R1</td><td>mAP</td><td>R1</td><td>mAP</td><td>R1</td><td>mAP</td></tr><tr><td>LOMO</td><td>27.8</td><td>1.4</td><td>10.5</td><td>4.8</td><td>-</td><td>-</td><td>12.3</td><td>4.8</td><td>-</td><td>-</td><td>2.2</td><td>8.0</td></tr><tr><td>Box</td><td>35.8</td><td>14.8</td><td>17.1</td><td>8.3</td><td>-</td><td>-</td><td>17.1</td><td>8.3</td><td>-</td><td>-</td><td>35.8</td><td>14.8</td></tr><tr><td>COLMA</td><td>40.9</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>UMDL</td><td>34.5</td><td>12.4</td><td>18.5</td><td>7.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>PUL</td><td>45.5</td><td>20.5</td><td>30.0</td><td>16.4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>CAMEL</td><td>54.5</td><td>26.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>MMPA</td><td>-</td><td>-</td><td>45.3</td><td>24.7</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>PTGAN</td><td>38.6</td><td>-</td><td>27.4</td><td>-</td><td>11.8</td><td>3.3</td><td>-</td><td>-</td><td>10.2</td><td>2.9</td><td>-</td><td>-</td></tr><tr><td>SPGAN</td><td>51.5</td><td>22.8</td><td>44.1</td><td>22.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>SPGAN+LMP</td><td>57.7</td><td>26.7</td><td>46.4</td><td>26.2</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>SGLAN</td><td>58.3</td><td>20.1</td><td>46.1</td><td>20.1</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>MGM-GAN (Outs)</td><td>59.1</td><td>29.6</td><td>52.0</td><td>29.8</td><td>36.8</td><td>11.9</td><td>61.1</td><td>37.5</td><td>31.9</td><td>10.8</td><td>57.9</td><td>28.8</td></tr><tr><td>MGM-GAM+LMP (Outs)</td><td>63.1</td><td>30.9</td><td>54.4</td><td>31.6</td><td>55.5</td><td>11.5</td><td>61.7</td><td>37.2</td><td>32.2</td><td>9.7</td><td>60.8</td><td>29.7</td></tr></table>

<table> <tr><td>rowspan="2">Methods </td><td>colspan="2">D-LogMA </td><td>cdolspan="2">MA</td></tr><td>cdolspan="2">D-LogMS </td><td>cdol span="2">MS-LogT </td><td>cdol span="2">MA</td></tr><td>cdol span="2">MS-Log MA </td><td>/tr><tr><td>ctb-R1 </td><td>MAP </td><td>ctb-R1/<td>ctb+MAP </td><td>R1/R1 </td><td>ctb-R1</td><td>/tr><td>ctb-R1</td><td>/tr><td>ctb-R1</td><td>/tr><td>ctb-R1</td><td>/tr><td>ctb-R1</td><td>/tr><td>ctb-R1</td><td>/tr><td>ctb-R1</td><td>/tr><td>ctb-R1</td><td>/tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1)</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>ctb-R1</table></tr><tr><td>CTB</table></table></tr></table></body>
</table></body>
</table></html>

<table><tr><td rowspan="2">Methods</td><td colspan="2">D &gt;MA</td><td colspan="2">MA &gt;D</td><td colspan="2">D &gt;MS</td><td colspan="2">MS &gt;D</td><td colspan="2">MA-&gt;MS</td><td colspan="2">MS-&gt;MA</td></tr><tr><td>R1</td><td>mAP</td><td>R1</td><td>mAP</td><td>R1</td><td>mAP</td><td>R1</td><td>mAP</td><td>R1</td><td>mAP</td><td>R1</td><td>mAP</td></tr><tr><td>LOMO</td><td>27.2</td><td>8.0</td><td>12.3</td><td>4.8</td><td>-</td><td>-</td><td>12.3</td><td>4.8</td><td>-</td><td>-</td><td>27.2</td><td>8.0</td></tr><tr><td>Bow</td><td>35.8</td><td>14.8</td><td>17.1</td><td>8.3</td><td>-</td><td>-</td><td>17.1</td><td>8.3</td><td>-</td><td>-</td><td>35.8</td><td>14.8</td></tr><tr><td>EOLMA</td><td>40.9</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>UMDL</td><td>34.5</td><td>12.4</td><td>18.5</td><td>7.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>PUL</td><td>45.5</td><td>20.5</td><td>30.0</td><td>16.4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>CAMEL</td><td>54.5</td><td>26.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>MMFA</td><td>-</td><td>-</td><td>45.3</td><td>24.7</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>PTGAN</td><td>38.6</td><td>-</td><td>27.4</td><td>-</td><td>11.8</td><td>3.3</td><td>-</td><td>-</td><td>10.2</td><td>2.9</td><td>-</td><td>-</td></tr><tr><td>SPGAN</td><td>51.5</td><td>22.8</td><td>41.1</td><td>22.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>SPGAN+LMP</td><td>57.7</td><td>26.7</td><td>46.4</td><td>26.2</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>TJ-AIDL</td><td>58.2</td><td>26.5</td><td>44.3</td><td>23.0</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>M2M-GAN (Ours)</td><td>59.1</td><td>29.6</td><td>52.0</td><td>29.8</td><td>36.8</td><td>11.9</td><td>61.1</td><td>37.5</td><td>31.9</td><td>10.8</td><td>57.9</td><td>28.8</td></tr><tr><td>M2M-GAN+LMP (Ours)</td><td>63.1</td><td>30.9</td><td>54.4</td><td>31.6</td><td>35.5</td><td>10.5</td><td>61.7</td><td>37.2</td><td>32.2</td><td>9.7</td><td>60.8</td><td>29.7</td></tr></table>

![](images/a083c2604e8d3400466f23bc641de0c28cc2df8be4800f16d192ca8cdedea55e.jpg)

<table><tr><td>NAME</td><td>CITY</td><td>HIGH SCHOOL</td><td>CURS</td><td>DEGREE</td><td>PRICE</td><td>TRIM</td></tr><tr><td>Brian Piss</td><td>Reudville</td><td>Beaudillo High School</td><td>2020</td><td>5/11</td><td>4</td><td>4</td></tr><tr><td>Shakein Moore</td><td>Cameroon</td><td>Piedmont Classical</td><td>2019</td><td>6/8</td><td>21</td><td>4</td></tr><tr><td>John Michael Weight</td><td>Fayetteville</td><td>Northwood Temple Academy</td><td>2019</td><td>6/1</td><td>28</td><td>4</td></tr><tr><td>Jackson Gammons</td><td>High Point</td><td>Calgary Day School</td><td>2019</td><td>6/2</td><td>45</td><td>4</td></tr><tr><td>Mahan</td><td>Charlotte</td><td>Independence High School</td><td>2019</td><td>6/2</td><td>45</td><td>4</td></tr><tr><td>Jahan Barr</td><td>Charlotte</td><td>Olympic</td><td>2019</td><td>6/4</td><td>69</td><td>4</td></tr><tr><td>Dillon Honkson</td><td>Morrison</td><td>Comerica School</td><td>2019</td><td>6/5</td><td>76</td><td>4</td></tr><tr><td>Williams Chroyold</td><td>Rusford</td><td>Fayetteville Academy</td><td>2019</td><td>6/6</td><td>93</td><td>4</td></tr><tr><td>Wales Jones</td><td>Trinity</td><td>McNeurham High School</td><td>2019</td><td>6/7</td><td>100</td><td>4</td></tr><tr><td>Ben Becker</td><td>Hendersonville</td><td>Hendersonville</td><td>2019</td><td>6/9</td><td>117</td><td>4</td></tr><tr><td>John Benjamin</td><td>Raleigh</td><td>Leslieille Road High School</td><td>2019</td><td>5/11</td><td>5</td><td>5</td></tr><tr><td>Mary Atkins</td><td>Cindy</td><td>Cape Fear Christian</td><td>2019</td><td>6/8</td><td>30</td><td>5</td></tr><tr><td>John Wright</td><td>Greenville</td><td>Fortshire Centre High School</td><td>2020</td><td>6/10</td><td>44</td><td>5</td></tr><tr><td>Jackson Galriel</td><td>Denver</td><td>Lincoln Charter</td><td>2019</td><td>6/2</td><td>44</td><td>5</td></tr><tr><td>Caleb Mills</td><td>Arden</td><td>Ashville Christian</td><td>2019</td><td>6/3</td><td>53</td><td>5</td></tr><tr><td>John Springer</td><td>Charlotte</td><td>Rocky River High School</td><td>2020</td><td>6/4</td><td>68</td><td>5</td></tr><tr><td>John Johnson</td><td>Seattle</td><td>Greene Central</td><td>2019</td><td>6/5</td><td>68</td><td>5</td></tr><tr><td>Nash Alfred</td><td>Colfax</td><td>Northwest Guilford</td><td>2021</td><td>6/6</td><td>92</td><td>5</td></tr><tr><td>Imagee Dodd</td><td>Walzburg</td><td>Greene Central High</td><td>2019</td><td>6/7</td><td>101</td><td>5</td></tr><tr><td>Bosa Maier</td><td>Huntsville</td><td>Hoett High School</td><td>2020</td><td>6/8</td><td>116</td><td>5</td></tr><tr><td>Luis Caro</td><td>Karnivalu</td><td>Wilmington North High School</td><td>2020</td><td>6/8</td><td>116</td><td>5</td></tr><tr><td>Lawrence Froot</td><td>Raleigh</td><td>Athens Drive High School</td><td>2020</td><td>6/8</td><td>19</td><td>6</td></tr><tr><td>Lee Langquist</td><td>Ashville</td><td>Carolina Day School</td><td>2020</td><td>6/1</td><td>30</td><td>6</td></tr><tr><td>Ford Cooper</td><td>Madness</td><td>Carmel Christian</td><td>2020</td><td>6/2</td><td>43</td><td>6</td></tr><tr><td>Gordon Thompson</td><td>Charlotte</td><td>Northwest Guilford</td><td>2019</td><td>6/3</td><td>66</td><td>6</td></tr><tr><td>DeMarcus Johnson</td><td>Maoreville</td><td>Lake Norman High School</td><td>2019</td><td>6/4</td><td>67</td><td>6</td></tr><tr><td>Jack Miltenney</td><td>Southport</td><td>South Brunswick High School</td><td>2019</td><td>6/5</td><td>78</td><td>6</td></tr><tr><td>Mitchette Smith</td><td>Madness</td><td>Independence High School</td><td>2020</td><td>6/6</td><td>100</td><td>6</td></tr><tr><td>Jay-Zingray</td><td>Charlotte</td><td>Northville School</td><td>2020</td><td>6/7</td><td>102</td><td>6</td></tr><tr><td>Patrick Williams</td><td>Charlotte</td><td>West Charlotte</td><td>2020</td><td>6/8</td><td>115</td><td>6</td></tr></table>

<table><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></table></tr><tr><td></td><td>td<deidMont Classical </td><td></td><td>2019 </td><td>td<deid&6@27.0</td><td>td<deid<21 </td><td>td<deid<4</td><td>td<deid<4</td><td>td<deid<4</td><td>tr><tr><td></td><td>tr><tr><td></td><td>tr><tr><td></td><td>tr><tr><td></td><td> Jackson Gammons </td><td></td><td>high Point </td><td>tr><tr><td></td><td>tr><tr><td></td><td>tr><tr><td></td><td>tr><tr><td></td><td>tr><tr><td></td><td>tr><tr><td></td><td>tr><tr><td></td><td>tr><tr><td></td><td>tr><tr><td></td><td> tr><tr><td></td><td> tr><tr><td></td><td> tr><tr><td></td><td> tr><tr><td></td><td> tr><tr><td></td><td> tr><tr><td></td><td> tr><tr><td></td><td> tr><tr><td></td><td> tr><tr><td></td><td> tr></table></tr>
</table></body>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>
</html>

Figure 16 Qualitative examples on table-rich documents. Each row shows the input, the predicted Markdown and its rendered output. The school-name typo in the roster is manually corrected for display.
