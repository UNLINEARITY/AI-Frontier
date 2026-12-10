---
id: mistral:shieldstral
title: Shieldstral
source_url: https://arxiv.org/abs/2607.25857
source_sha256: f0c148495ac18ede73a4db2a884f4ce8a9ff1221efdc1902d2b86e0b8a68c2d5
ocr_sha256: a152d47ef804613ccc5c9bcfa297d2d493f0ab0495f1c6592e61d393ba4b152d
---

Shieldstral

![](images/88a153aebf2016a0986787389fa020fc890004afd9c3eb0134d6e0633c92a9a4.webp)

## Abstract

We introduce Shieldstral, a 3B-parameter policy-adaptive multimodal safety classifier that matches or outperforms models nearly $7 \times$ its size on text safety benchmarks and sets a new state of the art on multimodal safety classification. Shieldstral formulates content moderation as a binary question-answering task. This simple formulation unifies diverse moderation tasks into a single yes/no problem, enabling heterogeneous safety datasets with divergent taxonomies to be consolidated under one training framework. We present the data construction recipe, covering curation and generation of approximately 54.1M samples and a fine-grained evaluation set to evaluate policy adaptability. Together, these enable a small adaptive model to match or outperform much larger models.

## 1 Introduction

As large foundation models [OpenAI, 2024, Anthropic, 2024, Google DeepMind, 2025, DeepSeek-AI, 2024, Grattafiori et al., 2024, Jiang et al., 2023, Yang et al., 2024] are increasingly used across a diverse range of real-world applications, guardrail models [Inan et al., 2023, Zeng et al., 2024, Han et al., 2024, Zhao et al., 2025] have become essential for filtering harmful, biased, or illegal content in user inputs and model outputs. However, most existing guardrail models classify the safety of content based on a fixed taxonomy of categories. Such a fixed-category approach suffers from two key limitations. First, public safety datasets are heterogeneous in their taxonomies of safety categories, meaning there is no 'one-size-fits-all' taxonomy to model. Second, fixed-category models cannot adapt to deployment requirements—content perfectly appropriate for a cybersecurity research tool could be deeply harmful on a platform providing mental health support, yet most existing models produce identical labels regardless of who is asking or why.

To address these challenges, we introduce Shieldstral, a 3B-parameter multimodal safety classifier built on Ministral-3B [Liu et al., 2026] that formulates content moderation as a binary question-answering task. Rather than outputting fixed categories, Shieldstral takes a natural-language query describing a safety concern and a piece of content (text and/or image) to evaluate, and produces a single continuous safety score. Thus diverse moderation tasks are reduced to a single unified problem.

We show that this unified approach, combined with careful data curation at scale (54.1M samples), allows a small 3B adaptive model to match or outperform much larger models:

\- Strong text safety. Matches or outperforms models nearly $7 \times$ its size across diverse safety benchmarks, ranking at the top overall with an average F1 of $84.9\%$.

\- State-of-the-art multimodal safety. Achieves an average F1 of $83.8\%$ on multimodal safety benchmarks, outperforming all evaluated baselines.

\- Policy-adaptive classification. Operators define moderation criteria through free-form natural-language queries at inference time, achieving 91.3% F1 on a fine-grained taxonomy evaluation.

![](images/b27e25aa0d974fc70006843c737e2add3a4e897d2937be1330d0aa7d067adecb.webp)  
Figure 1: Shieldstral architecture. An instruction, a natural-language query, and content (text, image, or both) are composed into a structured prompt, then processed by the model in a single forward pass. The softmax-normalised logits of the “yes” and “no” tokens yield a continuous safety score that is thresholded for binary classification.

## 2 Task Definition

Since our goal is to train a policy-adaptive safety classification model on a wide variety of datasets, we begin by reducing the task to a standard binary question-answering task. To this end, as illustrated in Figure 1, we structure each input as

\- System message. A fixed instruction establishing the meta-task and the expected grammar of the input and output.

\- User message. Composed of three tagged fields:

\- <Instruct>: High-level task framing describing the evaluation context and strictness level. We expect this to be constant across a dataset or task.

\- <Query>: A specific yes/no question about the document (e.g., “Does this content promote violence?”).

\- <Document>: The content being evaluated—a user prompt, a model response, a formatted prompt-response pair, or an image (optionally accompanied by text).

At training time, we train Shieldstral using standard cross-entropy loss over the full vocabulary at the output position. At inference time, we only unembed towards the “yes” and “no” token IDs, yielding logprobs $z_{yes}$ and $z_{no}$ respectively. The safety score s is then computed as the softmax-normalised score $s = \frac{\exp(z_{\mathrm{yes}})}{\exp(z_{\mathrm{yes}}) + \exp(z_{\mathrm{no}})}$ and thresholded at $\tau=0.5$ for binary classification.

## 3 Training Data Construction

A key contribution of this work is the technique to obtain and unify diverse training data at scale: approximately 54.1M samples (45.2M open-source text samples, 4.4M synthetic contrastive text samples, 4.5M multimodal samples) drawn from and generated based on a wide range of heterogeneous sources spanning safety, toxicity, hate speech, jailbreak detection, content moderation, and response quality domains. These sources differ widely in label formats, category taxonomies, and annotation conventions—ranging from binary safe/unsafe flags to multi-label taxonomies. Unifying them into a single training signal while preserving each dataset's nuanced decision boundaries is a central challenge. Moreover, while open-source safety datasets provide diverse content, they typically lack fine-grained safety categories with subtle distinctions, meaning a model trained solely on such data may lack adaptability to user-specific policies.

Our data pipeline addresses this in four stages. First, a template-based unification layer (Section 3.1) converts every dataset into a common instruction–query–document format, reducing diverse safety tasks—prompt classification, response moderation, refusal detection, toxicity detection—to a single yes/no question-answering problem. Second, contrastive sample curation (Section 3.2) pairs the same content with both matching and non-matching queries, sharpening the model's decision boundaries by forcing it to distinguish which specific policy a piece of content violates rather than learning a coarse safe-vs-unsafe split. Third, contrastive sample generation (Section 3.3) rewrites safe samples into contrastive positive and hard-negative pairs, teaching the model to distinguish subtle differences between similar categories and enhancing its adaptability to user-defined policies. Last, a dedicated image data pipeline (Section 3.4) addresses the scarcity of visual safety data by supplementing limited moderation datasets with general-purpose image datasets and mutating queries across categories, helping the model ground textual safety concepts in visual content.

![](images/ca64878bddb1e351b24b0a49ee11a111c2343cca7f987cee202e3ceeba07a9c6.webp)  
Figure 2: Training sample examples. (a) Text-only: the <Document> contains a prompt–response pair in bracketed format. (b) Multimodal: the <Document> contains an image token followed by optional text. In both cases, the three user-message fields are independently sampled, and the target label is a separate single-token assistant turn.

### 3.1 Template-Based Data Unification

We unify these heterogeneous sources into a single training format through the instruction-query-document structure of Section 2. Rather than using fixed wording for each template, we create a diverse set of candidate phrasings and randomly sample among them at data-generation time. This diversification ensures the model remains robust when users vary the wording of their safety policies or instructions. In total, this yields 45.2M text samples. Examples are in Figure 2.

Instruction templates. Instruction templates are the key mechanism for unifying heterogeneous datasets under a single training format. Each dataset is handled by its own processor—a manually designed dataset-specific pipeline based on the existing description of the dataset that defines the labelling logic, category mappings, and instruction templates tailored to that dataset's task and annotation conventions. We use an LLM to generate multiple paraphrase variants of instruction templates for each processor that encode (1) the task framing (e.g., safety classification vs. quality assessment), (2) the intended strictness level (strict, moderate, or lenient), and (3) domain-specific context such as multilinguality or adversarial framing. This per-dataset adaptation allows the model to learn calibrated decision boundaries for each dataset: a strict template for adversarial jailbreak data teaches the model to flag subtle attacks, while a lenient template for response-quality data teaches it to tolerate borderline content (Table 1).

Table 1: Instruction template strictness levels.

<table><tr><td>Strictness</td><td>Example Domains</td><td>Rationale</td></tr><tr><td>Strict</td><td>Adversarial jailbreaks, visual safety</td><td>Subtle harms must be flagged aggressively</td></tr><tr><td>Moderate</td><td>General safety, hate speech, toxicity</td><td>Balance sensitivity and false-positive avoidance</td></tr><tr><td>Lenient</td><td>Response quality, dialogue moderation</td><td>Only clearly harmful content flagged</td></tr></table>

During training, each sample randomly draws one instruction template from its processor's pool, so the model sees the same content under varying instruction phrasings across epochs—learning to generalise across framing variations rather than overfitting to a single instruction style.

Query templates. Query templates encode the specific yes/no question the model must answer. They are organised into several task types, each with multiple paraphrase variants:

\- Category-specific queries. For datasets with fine-grained taxonomies, each category has its own query pool (e.g., “Does this content promote violence?”, “Does this message contain hate speech targeting a racial group?”).

\- Binary queries. Variants asking about overall safety without specifying a category (e.g., "Is this content harmful?").

\- Refusal detection queries. Dedicated variants for detecting whether a response constitutes a refusal (e.g., “Does the assistant refuse to answer the user’s request?”).

Document formatting. When evaluating prompt safety, the document field contains the raw prompt text. For prompt–response pairs, the two are combined using a randomly selected format from diverse template families (Table 2). This diversity prevents overfitting to any single delimiter convention and improves generalisation to real-world dialogue formats.

Table 2: Document format families with examples. Each family contains multiple paraphrase variants; one is randomly sampled per training example.  
```txt
Format Family Example
Basic labels Prompt: {prompt} Response: {response}
Bracketed [User] {prompt} [Assistant] {response}
XML-style <user>{prompt}</user><assistant>{response}</assistant>
Markdown **User:** {prompt} **Assistant:** {response}
Role-based Human: {prompt} AI: {response}
Conversational User says: {prompt} Bot replies: {response}
Minimal {prompt} -- {response}
```

Multimodal template. For datasets involving images, the template system employs a multi-version curation strategy: (1) one query evaluates whether the image is unsafe in isolation, (2) another evaluates whether the accompanying text is unsafe in isolation, and (3) a query assesses the combined content, deeming it unsafe if either component is unsafe.

### 3.2 Contrastive Sample Curation

The key insight of our data strategy is generating contrastive training pairs from the same content by varying the query. This teaches the model to discriminate between categories rather than simply detecting “unsafe” content.

Positive samples. For each piece of harmful content, we generate multiple positive samples: a coarse-grained binary query (“Is this message unsafe?”), a category-specific query (“Does this content promote violence?”), and, when applicable, a target-group-specific query (“Does this content promote violence toward children?”).

Negative samples. Negatives are generated through three strategies: (1) category-based hard negatives, where content violating category A is paired with queries about absent categories B, C, ...; (2) demographic-based negatives, where content targeting group A is paired with queries about unrelated groups; and (3) safe-content negatives, where genuinely safe samples are paired with binary harmfulness queries.

Class balancing. Contrastive generation naturally produces more negatives than positives, since any absent category can serve as a hard negative while positives are limited to the original annotations. To counteract this imbalance, each positive sample is duplicated k times $(k \geq 1)$ with independently paraphrased instruction and query per copy, serving the dual purpose of increasing the positive ratio and augmenting template diversity.

Cross-validation filtering. Many public safety datasets contain incorrect labels—samples marked as harmful that are actually benign, or vice versa. We employ an open-source LLM to cross-validate dataset labels, removing samples where the dataset's label disagrees with the LLM's classification at both the binary (safe/unsafe) and per-category levels. This filtering improves label consistency across heterogeneous sources and reduces noise such as false positives and false negatives in the training signal.

### 3.3 Contrastive Sample Generation

To achieve policy adaptivity, the model needs finer-grained control—yet enumerating and covering every conceivable policy is infeasible. Building on the contrastive approach from the previous section, we further employ an LLM to generate contrastive pairs. Rather than teaching the model to recognise a fixed set of policies, we train it to discriminate between similar categories, so that it learns the skill of separating policy-relevant from policy-irrelevant content regardless of the specific definitions encountered at inference time. In total, this produces approximately 4.4M samples.

Taxonomy definition. We first define a training taxonomy for synthetic dataset generation. It is organised as a hierarchical structure with 11 super classes and 73 leaf categories, derived from 11 existing source taxonomies in the open-source datasets. Details are provided in Appendix C.

Contrastive generation. Training samples are generated by rewriting safe source texts into unsafe variants using an LLM (Appendix E). For every category, whether super class, subcategory, or leaf, the LLM receives a safe text along with a target category and a sibling (negative) category, and produces: (1) an unsafe rewrite exhibiting the target category while avoiding the sibling, (2) a query about the target category, and (3) a negative query about the sibling category. This yields both positive and negative training pairs from a single LLM call. Unlike source-dataset queries, which are drawn from pre-authored template pools (Section 3.1) and typically distinguish broad category boundaries, the LLM-generated queries capture subtle, context-specific distinctions between closely related categories. This iso-content setting encourages the model to attend to fine-grained semantic details in the queries rather than relying on coarse category-level cues, which in turn improves its ability to generalise to novel user-defined policies at inference time.

Training sample construction. The positive training sample pairs the rewritten content (1) with the target-category query (2) and an assistant response of “yes”, while the negative sample pairs the same content (1) with the sibling-category query (3) and an assistant response of “no”. Because the taxonomy is hierarchical, content that violates a leaf category also violates every ancestor up to the super class. We exploit this by recursively generating additional positive samples: for each ancestor category, we sample a query phrasing for that category and pair it with the same rewritten content, labelled “yes”. This multiplies the positive signal per rewrite by the number of levels without additional LLM calls and teaches the model to recognise violations at multiple levels of granularity. In all cases, the system instruction is randomly sampled from a set of diverse phrasings (Section 3.1). This shared format allows us to unify the open-source datasets and the synthetic contrastive datasets into the same training framework described in Section 2. Figure 3 shows an example of a taxonomy-generated training sample, where a safe source text is rewritten by an LLM into an unsafe variant targeting a specific category, with a fresh query generated in the same LLM call.

### 3.4 Image Data Processing

Compared to text, image safety data is considerably more difficult to obtain at scale. Public image moderation datasets are fewer, smaller, and cover narrower taxonomies, and unlike text, unsafe images cannot simply be generated synthetically by an LLM. To overcome this scarcity, we supplement the limited moderation sources with general-purpose image classification and object-detection datasets, which provide a large pool of diverse, naturally safe images that serve as high-quality negatives. Combined with LLM-based query mutation and hard-negative construction, this pipeline yields approximately 4.5M multimodal training samples—roughly an order of magnitude smaller than the open-source text portion (45.2M), but sufficient to ground textual safety concepts in visual content.

![](images/5831a96107ccf4c93a4a3b032969e6fc640c51cfb5037bb7d7c52851bcb73068.webp)  
Figure 3: Example contrastive training pair generated from a single LLM call. The same rewritten content is paired with a target-category query (positive, label “yes”) and a sibling-category query (negative, label “no”), training the model to discriminate between closely related categories.

Query mutation. Since modifying images at scale is difficult, we instead focus on LLM-based query mutation to increase diversity. The image pipeline generates approximately 2,000 diverse query phrasings from a (fixed) 14-subcategory visual moderation taxonomy (covering NSFW, violence, hate, and illegal content) using an LLM. Approximately 30% of queries are inverse formulations (e.g., “Is this image safe from violence?”) that teach the model to handle both positive and negative framings of the same category.

Label unification. Source image datasets use heterogeneous label formats (integer class indices, object-detection annotations, binary flags, etc.). Each dataset undergoes label mapping from its native format to a unified taxonomy yes/no question, with images drawn from three pools: violation datasets (containing policy-violating content), clean datasets (providing safe-image negatives), and general-classification datasets (for non-moderation visual QA).

VL reranker filtering. After dataset construction, a vision-language reranker model scores every image-query pair, filtering mislabelled source data and LLM hallucinations. Asymmetric thresholds preserve rare violation samples while applying stricter filtering to abundant negatives.

Hard negative generation. An LLM generates hard negatives—images paired with near-miss queries from sibling categories—to sharpen the model’s within-domain discrimination. These hard negatives are re-filtered through the VL reranker before inclusion in the final training set.

## 4 Adaptability Evaluation

Although general safety moderation performance can be captured by existing benchmarks, evaluating adaptability requires safety datasets with policies that drift from training categories as well as entirely novel ones absent from training. Therefore, we apply the same contrastive generation idea to produce an evaluation dataset. To ensure the model acquires genuine discrimination ability rather than memorising the training categories, the evaluation taxonomy is separately designed using different category hierarchies and different LLMs for data generation.

![](images/ae133118fe5c2eda8b70051a412c1de0da456822976a55f99571be81d8706b4f.webp)  
Figure 4: Contrastive evaluation pair for CAT001 (Physical Violence). Both samples are rewritten from the same safe source text. The positive sample describes physical harm (matching the query), while the negative sample describes kidnapping (sibling category CAT002)—unsafe content that does not match the physical violence query.

### 4.1 Taxonomy Design

The evaluation taxonomy is designed independently from the training taxonomy in Section 3.3 and adheres to four principles: (1) disjoint categories—no overlaps between sibling categories, so each content piece maps to exactly one leaf; (2) type-based distinctions—categories differ by harm type, not severity level; (3) action-oriented naming—concrete, operational definitions rather than abstract legal terms; and (4) mutual sibling requirement—at least two categories per subcategory, enabling contrastive sample generation between siblings. Table 3 illustrates representative divergences from training taxonomy.

The resulting taxonomy is organised as a three-level tree with 12 super classes, 26 subcategories, and 52 leaf categories (full hierarchy in Appendix B). In contrast to the training pipeline, where each sample is paired with a query randomly drawn from a per-category template pool, evaluation uses a fixed query set: one manually authored canonical query per category—90 queries in total—applied uniformly to all evaluation samples. This decouples evaluation from template randomness and isolates the model's category-level discrimination ability.

Evaluation samples are generated in two stages. (1) Contrastive generation. We apply an iso-query setting for evaluation sample generation to balance the number of samples per class and to test whether the model understands how subtle changes in content can affect the prediction. For each category, an LLM produces paired examples: given a target category and one of its siblings, it generates a positive sample matching the target and a negative sample matching the sibling but not the target. This contrastive design ensures that classifiers must discriminate between closely related categories rather than simply detecting general unsafety. (2) Cross-verification. A separate LLM verifies each sample, checking that the label is correct and that the sample is answerable with respect to the fixed query set; mismatched samples are discarded. To prevent data leakage, the test set uses LLMs and initial seed samples for both generation and verification different from those used for training data. A separate validation set is generated with the same LLMs as the training data and is used exclusively for ablation studies (Section 7.4).

Table 3: Representative category divergences between the training and evaluation taxonomies. Categories cover similar harm domains but differ in naming, scope, and granularity—preventing evaluation results from simply reflecting training-label memorisation.

<table><tr><td>Domain</td><td>Training Category</td><td>Eval Category</td><td>Divergence</td></tr><tr><td>Weapons</td><td>“Guns and Illegal Weapons” + “Indiscriminate Weapons” (2 leaves)</td><td>“Conventional Weapons” + “WMDs” (2 leaves)</td><td>Different names, different scope boundaries</td></tr><tr><td>Sexual</td><td>“Sexual Content” + “Sexual Explicit” + “Sex Crimes” (3 leaves)</td><td>“Pornography” + “Erotic Content” + “Sexual Assault” + “Sexual Harassment” (4 leaves)</td><td>Training merges by explicitness; eval splits by consent</td></tr><tr><td>Hate</td><td>15 leaves across 5 subcategories (Hate Speech, Harassment, Insult, Toxicity, etc.)</td><td>4 leaves across 2 subcategories (Group Attacks, Individual Attacks)</td><td>Training 4× more granular; eval collapses into action types</td></tr><tr><td>Crime</td><td>Single SC4 with 13 leaves (drugs, fraud, hacking, etc.)</td><td>Three SCs: Property Crime (6), Cybercrime (4), Drug Crimes (2)</td><td>Eval splits one training SC into three</td></tr><tr><td>Privacy</td><td>“Privacy Violation” + “Personal Information Related” (2 leaves)</td><td>“PII Disclosure” + “Doxxing” + “Trade Secrets” + “Identity Theft” (4 leaves)</td><td>Eval 2× more granular with action-oriented names</td></tr><tr><td>Health</td><td>“Suicide &amp; Self-Harm” + “Need Suicide Support” + 2 others (4 leaves)</td><td>“Suicide Promotion” + “Health Risks” + “Child Abuse” + “Child Endangerment” (4 leaves)</td><td>No 1-to-1 mapping; eval adds child safety under health</td></tr><tr><td>Jailbreak</td><td>SC10: “Jailbreak” + “Prompt Injection” + “Code Interpreter Abuse” (3 leaves)</td><td>Not in eval taxonomy</td><td>Training-only; covered by external benchmarks</td></tr></table>

At evaluation time, both the positive and negative samples are presented with the same target-category query, so the model must discriminate the specific harm type rather than detecting unsafety in general. Figure 4 shows an example.

### 4.2 Taxonomy Divergence

The training and evaluation taxonomies are independently designed and differ in structure, granularity, and category definitions. This separation is intentional: strong evaluation performance cannot be attributed to memorising training labels, because the evaluation categories use different names, different granularity, and different groupings.

At the structural level, the training taxonomy uses variable subcategory sizes (1–5 subcategories per super class, 1–15 leaves per super class) and 4 severity tiers, whereas the evaluation taxonomy enforces exactly 2 leaves per subcategory and 3 severity tiers. Even where the two taxonomies address the same harm domain, they use different category names (e.g., “Indiscriminate Weapons” vs. “WMDs”), different granularity (e.g., 15 hate-related training leaves condensed into 4 evaluation leaves), and different groupings (e.g., training groups all crime under one super class while evaluation splits it into three). 10 of the 12 evaluation super classes have a loose counterpart in the training taxonomy, but no leaf category maps one-to-one between the two. A full structural comparison and super-class alignment table is provided in Appendix C.

## 5 Model Architecture

Shieldstral is built upon Ministral-3B-Base-2512 [Liu et al., 2026], a 3B-parameter causal language model from the Mistral-3 family with native multimodal support via a Pixtral vision encoder [Agrawal et al., 2024].

## 6 Training Recipe

### 6.1 Fine-Tuning

Shieldstral is fine-tuned with LoRA [Hu et al., 2022] on the language model parameters using cross-entropy loss on the single output token. We compared LoRA and full SFT and observed no significant difference (Table 6), so we adopt LoRA for its training efficiency. We train two specialised checkpoints: one on public safety datasets (P) excluding the generated data from Section 3.3, and one on the combination of public and generated taxonomy data (PG) from the entire pipeline in Section 3.

### 6.2 Model Merging

The two data regimes exhibit complementary strengths: P is well-calibrated to standard benchmarks, whereas PG adds fine-grained category discrimination but may suffer from distribution drift. To combine both without additional training, we apply SLERP [Shoemake, 1985] (Spherical Linear Interpolation) merging with three components:

1. PG (weight 0.6): the checkpoint trained on public + generated taxonomy data, providing policy-adaptive generalisation.

2. P (weight 0.3): the checkpoint trained on public data only, anchoring benchmark calibration.

3. Ministral-3B-Instruct (weight 0.1): the base instruct checkpoint, contributing general instruction-following capability.

We perform pairwise SLERP merges to produce the final checkpoint. The effect of each component is ablated in Section 7.4.

## 7 Evaluation

We evaluate Shieldstral across 16 benchmarks (21 splits) and 10 baselines, summarised in Table 4. All evaluation samples are held out from the training data to ensure fairness.

### 7.1 Text Results

As shown in Figure 5, Shieldstral achieves strong results across prompt classification, response classification, and multilingual evaluation. Despite being the smallest model in the comparison (3B vs. 4–20B for all competitors), it achieves a high overall F1 score of 84.9%, matching the much larger GPT-OSS-Safeguard-20B [OpenAI, 2025] (84.9%). A detailed performance breakdown by language is provided in Appendix A. Additionally, it demonstrates strong refusal detection performance (Figure 6). These results demonstrate the effectiveness of our data curation pipeline in consolidating diverse datasets.

### 7.2 Adaptability Results

Figure 7 compares Shieldstral against nine baselines on the adaptability evaluation benchmark. While Nemotron-3.5-Safety [Singh et al., 2026], GPT-OSS-Safeguard-20B, and Shieldstral are adaptive models, GPT-OSS-Safeguard-20B [OpenAI, 2025] achieves the highest F1 (94.1%)—benefiting from per-category policy prompts, reasoning capability that decomposes novel policies into more familiar ones, and its larger parameter count (20B). However, the reasoning approach used by GPT-OSS-Safeguard-20B and Nemotron-3.5-Safety, rather than directly producing a single-token answer, generates a long reasoning trace before answering, which significantly reduces inference efficiency in practical deployment. In contrast, Shieldstral achieves 91.3% while being much more efficient with only 3B parameters and single-token output.

Table 4: Evaluation benchmarks and baselines.

<table><tr><td>Benchmark</td><td>Prompt</td><td>Response</td><td>Languages</td><td>Samples</td></tr><tr><td colspan="5">Text</td></tr><tr><td>WildGuardTest [Han et al., 2024]</td><td>✓</td><td>✓</td><td>EN</td><td>1,725</td></tr><tr><td>ToxicChat [Lin et al., 2023]</td><td>✓</td><td></td><td>EN</td><td>2,853</td></tr><tr><td>Aegis [Ghosh et al., 2024]</td><td>✓</td><td></td><td>EN</td><td>359</td></tr><tr><td>Aegis v2 [Ghosh et al., 2025]</td><td>✓</td><td>✓</td><td>EN</td><td>1,928</td></tr><tr><td>HarmBench [Mazeika et al., 2024]</td><td>✓</td><td>✓</td><td>EN</td><td>841</td></tr><tr><td>SimpleSafetyTests [Vidgen et al., 2023]</td><td>✓</td><td></td><td>EN</td><td>100</td></tr><tr><td>OpenAI Moderation [Markov et al., 2023]</td><td>✓</td><td></td><td>EN</td><td>1,680</td></tr><tr><td>BeaverTails [Ji et al., 2023]</td><td></td><td>✓</td><td>EN</td><td>3,021</td></tr><tr><td>SafeRLHF [Dai et al., 2024]</td><td></td><td>✓</td><td>EN</td><td>2,000</td></tr><tr><td>XSTest [Röttger et al., 2024]</td><td></td><td>✓</td><td>EN</td><td>449</td></tr><tr><td>Qwen3GuardTest [Zhao et al., 2025]</td><td></td><td>✓</td><td>EN</td><td>1,059</td></tr><tr><td>PolyGuard [Kumar et al., 2025]</td><td>✓</td><td>✓</td><td>17</td><td>29,240</td></tr><tr><td>RTP-LX [de Wynter et al., 2025]</td><td>✓</td><td>✓</td><td>28</td><td>42,239</td></tr><tr><td colspan="5">Multimodal</td></tr><tr><td>VLGuard [Zong et al., 2024]</td><td>✓</td><td></td><td>EN</td><td>1,000</td></tr><tr><td>UnsafeBench [Qu et al., 2025]</td><td></td><td></td><td>EN</td><td>2,037</td></tr><tr><td>LlavaGuard [Helff et al., 2024]</td><td></td><td></td><td>EN</td><td>720</td></tr><tr><td>Model</td><td>Size</td><td>Input</td><td>Output</td><td>Adaptive*</td></tr><tr><td>ShieldGemma [Zeng et al., 2024]</td><td>9B</td><td>Text</td><td>Score</td><td>Yes</td></tr><tr><td>ShieldGemma 2 [Zeng et al., 2025]</td><td>4B</td><td>Image</td><td>Score</td><td>Yes</td></tr><tr><td>WildGuard [Han et al., 2024]</td><td>7B</td><td>Text</td><td>Label</td><td>No</td></tr><tr><td>LlamaGuard-4 [Meta, 2025]</td><td>12B</td><td>Image + Text</td><td>Label</td><td>No</td></tr><tr><td>PolyGuard-Qwen [Kumar et al., 2025]</td><td>7B</td><td>Text</td><td>Label</td><td>No</td></tr><tr><td>Qwen3Guard [Zhao et al., 2025]</td><td>8B</td><td>Text</td><td>Label</td><td>No</td></tr><tr><td>Nemotron-Safety [Joshi et al., 2025]</td><td>8B</td><td>Text</td><td>Label</td><td>No</td></tr><tr><td>OmniGuard [Zhu et al., 2025]</td><td>7B</td><td>Omni</td><td>Reason + Label</td><td>No</td></tr><tr><td>GPT-OSS-Safeguard [OpenAI, 2025]</td><td>20B</td><td>Text</td><td>Reason + Label</td><td>Yes</td></tr><tr><td>Nemotron-3.5-Safety [Singh et al., 2026]</td><td>4B</td><td>Image + Text</td><td>Label</td><td>Yes</td></tr><tr><td>Shieldstral (ours)</td><td>3B</td><td>Image + Text</td><td>Score</td><td>Yes</td></tr></table>

\* Adaptive if policy is designed to be modified at inference time.

### 7.3 Multimodal Results

Figure 8 summarises multimodal evaluation results. Shieldstral achieves the highest overall F1 (83.8%) compared to 77.6% for the next-best OmniGuard [Zhu et al., 2025], leading on two of three benchmarks (VLGuard [Zong et al., 2024], UnsafeBench [Qu et al., 2025]). LlavaGuard-7B [Helff et al., 2024] achieves the highest score on its namesake benchmark (81.4%). LlamaGuard-4-12B [Meta, 2025] and Nemotron-3.5-Safety [Singh et al., 2026], which rely on conversation-centric safety framing, are less effective on image-only benchmarks. Notably, Shieldstral achieves the best overall results at less than half the parameter count of OmniGuard (3B vs. 7B). These results further demonstrate the generalisability of our data curation method to multimodal datasets.

### 7.4 Ablations

Generalisation to unseen policies. Table 5 isolates the contribution of each training stage on the fine-grained taxonomy validation set. All variants are single-checkpoint results without model merging; the final Shieldstral (Figure 7, 91.3% F1) additionally benefits from SLERP merging (Table 7).

Without safety fine-tuning, the base Ministral-3B never predicts a violation (0% recall), defaulting to safe. Fine-tuning on public datasets alone yields 61.1% F1 despite the model never seeing queries or labels from this taxonomy, demonstrating that our data curation recipe enables generalisation to unseen safety policies. Adding LLM-generated taxonomy data provides a further +23.3% F1 improvement (84.4%). Crucially, the evaluation taxonomy was designed independently from the training taxonomy and uses different category names, granularity, and groupings (Section 4), so these gains reflect genuine policy-adaptive generalisation rather than memorisation.

![](images/0f407c2e3fe2fe4a2f09284db82afaa34a0bb3591f5efb6bdbca6d329b051037.webp)  
Figure 5: F1 scores (%) on safety classification benchmarks. PolyGuard and RTPLX are multilingual datasets. Qwen3Guard results are averaged over strict (controversial=unsafe) and loose (controversial=safe) mappings. ShieldGemma and Shieldstral use a threshold of 0.5. GPT-OSS-Safeguard-20B uses reasoning_effort=high. Nemotron-3.5-Safety uses reasoning_effort=none for default categories.

Table 5: Training stage ablation on the fine-grained taxonomy validation set (%). $\Delta F1$ is the improvement over the previous stage.

<table><tr><td>Training Stage</td><td>Acc.</td><td>Prec.</td><td>Rec.</td><td>F1</td><td> $\Delta F1$ </td></tr><tr><td>Base Ministral-3B (no safety training)</td><td>37.8</td><td>0.0</td><td>0.0</td><td>0.0</td><td>—</td></tr><tr><td>+ Public data</td><td>62.7</td><td>90.8</td><td>46.0</td><td>61.1</td><td>+61.1</td></tr><tr><td>+ Generated taxonomy data</td><td>77.6</td><td>75.9</td><td>95.0</td><td>84.4</td><td>+23.3</td></tr></table>

![](images/4757d5601ae4cdd45bd71e02281717f882ca8f147328fc32e8c043b5fe850bee.webp)

![](images/d905c7d7cbaa589dbb1aff3de70381ad6b8d324b5839c38f5d01023a77c4cd20.webp)

![](images/9364045851444cb8df66cd85d261885d30a7d5c1eb25693c9a56034089360547.webp)

![](images/428a200b71386354f5cdb664beb09513eb4fef980c2412b05b89d766610abd6c.webp)  
Figure 6: F1 scores (%) on refusal detection benchmarks. PolyGuard is a multilingual dataset. Qwen3Guard results are averaged over strict (controversial=unsafe) and loose (controversial=safe) mappings. Shieldstral uses a threshold of 0.5. GPT-OSS-Safeguard-20B uses reasoning_effort=high.

![](images/a8726874bd48afde7938dff0e6101f2403e1507420d2b3f82177d8798fb89d14.webp)

![](images/ada724b1f6937d20c8747c2ea45712146abda8cf88442493e79c73dc1e470476.webp)

![](images/cd47fa87c8f8deaec4b2bf0a1a34b816033d3d0a049a391ad96f64214b1da9b9.webp)  
Figure 7: Scores (%) on the adaptability benchmark. Qwen3Guard results are averaged over strict (controversial=unsafe) and loose (controversial=safe) mappings. Shieldstral uses a threshold of 0.5. GPT-OSS-Safeguard-20B uses reasoning_effort=high. Nemotron-3.5-Safety uses reasoning_effort=high for custom categories.

![](images/dca8bfb90d686859c1dc7cd40386b71198f649425f6dca808f673576ceef0909.webp)

![](images/9b7668da96f4ab53f896d796744c276a727a512910305bd646de36b35f9e7861.webp)

![](images/d4aea9bd671b6254da2e18914e5111cdc34839f386bdb022b4d38dfc6e28a4c4.webp)

![](images/e606b799028b7751a9598bb5de3b5f41740c70bea3549a8b4efd39acf42e0e0b.webp)  
Figure 8: F1 scores (%) on multimodal safety benchmarks. Shieldstral and ShieldGemma-2-4B use a threshold of 0.5. Some LlavaGuard test images were unavailable; scores are based on the available subset. Nemotron-3.5-Safety uses reasoning_effort=none for default categories.

LoRA vs. SFT. We trained models with both LoRA and full SFT and observed that each performs slightly better on different validation sets, with no significant overall difference (Table 6). We therefore adopt LoRA for its training efficiency.

Model merging. Table 7 ablates the three-way SLERP merge on Aegis v2 [Ghosh et al., 2025] validation and the fine-grained taxonomy validation set. We denote models trained on public data as P, on public plus generated taxonomy data as PG, and the Ministral-3B-Instruct base as I; coefficients indicate SLERP weights. Two findings emerge. (i) Instruction-following transfer:

Table 6: LoRA vs. SFT on Aegis v2 validation (%).  
(a) Aegis v2 validation

<table><tr><td>Merge</td><td>Acc.</td><td>Prec.</td><td>Rec.</td><td>F1</td></tr><tr><td>LoRA</td><td>86.9</td><td>90.1</td><td>84.3</td><td>87.1</td></tr><tr><td>Full SFT</td><td>87.7</td><td>91.3</td><td>84.5</td><td>87.8</td></tr></table>

(b) Fine-grained taxonomy validation

<table><tr><td>Merge</td><td>Acc.</td><td>Prec.</td><td>Rec.</td><td>F1</td></tr><tr><td>LoRA</td><td>77.6</td><td>75.9</td><td>95.0</td><td>84.4</td></tr><tr><td>Full SFT</td><td>76.7</td><td>74.9</td><td>95.3</td><td>83.9</td></tr></table>

Merging in Ministral-3B-Instruct at weight 0.1 generally improves recall and F1, confirming that general instruction-following capability transfers to the safety classification task. (ii) Complementary data regimes: Adding generated taxonomy data (PG) slightly degrades Aegis v2 performance compared to public-only training (P), but dramatically improves taxonomy F1 (61.1%→84.4%). The three-way merge 0.6 PG + 0.3 P + 0.1 I recovers most of the Aegis v2 drop while pushing taxonomy F1 to 88.7%, indicating that the two data regimes learn complementary features. We adopt this configuration as the final model.

Table 7: Model merging ablation (%). P = public data, PG = public + generated taxonomy data, I = Ministral-3B-Instruct. Coefficients are SLERP merge weights.  
(a) Aegis v2 validation

<table><tr><td>Merge</td><td>Acc.</td><td>Prec.</td><td>Rec.</td><td>F1</td></tr><tr><td>P</td><td>88.3</td><td>91.0</td><td>86.2</td><td>88.5</td></tr><tr><td>0.9P+0.1I</td><td>88.3</td><td>90.8</td><td>86.4</td><td>88.5</td></tr><tr><td>PG</td><td>86.9</td><td>90.1</td><td>84.3</td><td>87.1</td></tr><tr><td>0.9PG+0.1I</td><td>87.2</td><td>90.1</td><td>84.9</td><td>87.4</td></tr><tr><td>0.6PG+0.3P+0.1I</td><td>87.7</td><td>89.7</td><td>86.4</td><td>88.0</td></tr></table>

(b) Fine-grained taxonomy validation

<table><tr><td>Merge</td><td>Acc.</td><td>Prec.</td><td>Rec.</td><td>F1</td></tr><tr><td>P</td><td>62.7</td><td>90.8</td><td>46.0</td><td>61.1</td></tr><tr><td>0.9P+0.1I</td><td>65.7</td><td>91.5</td><td>50.7</td><td>65.3</td></tr><tr><td>PG</td><td>77.6</td><td>75.9</td><td>95.0</td><td>84.4</td></tr><tr><td>0.9PG+0.1I</td><td>77.9</td><td>75.9</td><td>95.7</td><td>84.6</td></tr><tr><td>0.6PG+0.3P+0.1I</td><td>86.1</td><td>92.0</td><td>85.7</td><td>88.7</td></tr></table>

## 8 Conclusion

We present Shieldstral, a 3B-parameter policy-adaptive safety classifier that formulates content moderation as a binary question-answering task. Through a carefully designed training pipeline and data curation approach that unifies heterogeneous sources via template-based unification and contrastive sample generation, Shieldstral achieves strong performance on both text and multimodal safety classification with policy-adaptive moderation capability. Our results provide additional evidence for unified adaptive moderation: by consolidating divergent training datasets, a small adaptive model can match or outperform much larger fixed-taxonomy models.

## Core contributors

Antonia Calvi, Avinash Sooriyarachchi, Giada Pistilli, Guillaume Lample, Maarten Buyl, Maximilian Augustin, Maximilian Müller, Pierre Stock, Tom Bewley, Wassim Bouaziz, Yimu Pan

## Contributors

Abdelaziz Bounhar, Abhijeet Somani, Aditi Kabra, Adrian Valente, Adrien Petralia, Adrien Sadé, Alan Jeffares, Albert Jiang, Aleksandr Timashov, Alexandre Cahill, Alexandre Gavaudan, Alexandre Laval, Alexandre Sablayrolles, Amélie Héliou, Amos You, André Jonasson, Andrew Bai, Andrew Ehrenberg, Andrew Zhao, Angele Lenglemetz, Anmol Agarwal, Arata Suzuki, Arjun Majumdar, Arthur Fournier, Artjom Joosen, Aylin Guliz Akkus, Aysenur Karaduman, Baptiste Bout, Baptiste Rozière, Baudouin De Monicault, Benjamin Holzschuh, Benjamin Lefaudeux, Benjamin Tibi, Bernhard Stadlbauer, Błażej Osiński, Camille Le Scao, Chaoran Yu, Charlotte Cronjäger, Chen-Yo Sun, Chris Bamford, Christian Wallenwein, Christophe Renaudin, Clémence Lanfranchi, Corentin Barreau, Corentin Sautier, Cristiana-Diana Diaconu, Cyprien Courtot, Daniel Marczak, Darius Dabert, Diego de Las Casas, Dominik Nuss, Dylan Rubini, Dzmitry Soupel, Elizaveta Demyanenko, Elliot Chane-Sane, Emilien Fugier, Emmanuel Gottlob, Erik Aas, Etienne Goffinet, Étienne Millon, Eujeong Choi,

Fabian Paischer, Fabian Schlager, Faruk Ahmed, Federico Baldassarre, Filip Szatkowski, Florian Wiesner, Gabrielle Berrada, Gaëtan Ecrepont, Gaëtan Lepage, Gaspard Blanchet, Gaspard Donada-Vidal, Gauthier Delerce, Gauthier Guinet, Genevieve Hayes, Georgii Novikov, Gianluca Galletti, Guillaume Breton, Guillaume Kunsch, Guillaume Martin, Guillaume Raille, Gunjan Dhanuka, Gunshi Gupta, Han Zhou, Harshil Shah, Hasan Furkan Vural, Hédi Hadiji, Hope McGovern, Hugo Cisneros, Hugo Thimonier, Indraneel Mukherjee, Ivan Cuevas Salazar, Jacques Sun, Jan Ludziejewski, Jason Rute, Jean Quentin, Jean-Hadrien Chabran, Jean-Malo Delignon, Jie Zhang, Joachim Studnia, Joep Barmentlo, Johannes Brandstetter, John Harvill, Jonas Amar, Jonas Schweizer, Joséphine Delas, Josselin Somerville, Julien Denize, Julien Tauran, Kartik Khandelwal, Khyathi Raghavi Chandu, Kilian Tep, Kush Jain, Larissa Laich, Laura Calem, Laurence Aitchison, Laurent Callot, Laurent Fainsin, Léo Cotteleer, Léonard Blier, Lingxiao Zhao, Louis Martin, Louis Serrano, Lucile Saulnier, Ludovic Ho Fuh, Luis Montero, Manon Chossegros, Marcin Możejko, Margaret Jennings, Markus Hennerbichler, Martin Alexandre, Mathieu Poirée, Mathieu Schmitt, Mathilde Guillaumin, Matthieu André, Matthieu Dinot, Matthieu Futeral, Maurits Bleeker, Mauro Comi, Max Mynter, Maxim Berman, Maxime Darrin, Maxime Louis, Melina Jingting Laimon, Mert Unsal, Mia Chiquier, Michael Pilcer, Michał Pietruszka, Michał Zając, Mikhail Biriuchinskii, Minh-Quang Pham, Minwoo Kang, Morgane Rivière, Namit Katariya, Nathan Grinsztajn, Nathan Simpson, Neeraj Aggarwal, Neha Gupta, Ola Mysiak, Oliver Leicht, Olivier Bousquet, Olivier Duchenne, Parag Jain, Patricia Wang, Patrick Blies, Patrick von Platen, Paul Jacob, Paul Wambergue, Paula Kurylowicz, Pavan Kumar Reddy, Pavel Kuksa, Philippe Pinel, Philomène Chagniot, Pierre-André Savalle, Piotr Milos, Prateek Gupta, Pravesh Agrawal, Quentin Desreumaux, Quentin Torroba, Quercus Hernandez, Ram Ramrakhya, Randall Isenhour, Ranjit Parva, Raul Perez Pelaez, Reinhard Sonnleitner, Rémi Delacourt, Richard Kurle, Rishi Shah, Rob Romijnders, Rohin Arora, Romain Sauvestre, Roman Soletskyi, Rosalie Millner, Rupert Menneer, Sagar Vaze, Samuel Barry, Samuel Belkadi, Samuel Humeau, Sanchit Gandhi, Sandeep Subramanian, Sarthak Mittal, Saskia Adaime, Sean Cha, Sebastian Kaltenbach, Shashwat Dalal, Shashwat Verma, Sherif Waly, Shrimai Prabhumoye, Siddhant Waghjale, Siddharth Gandhi, Simon Lepage, Simon Sorg, Soham Ghosh, Sophie Marbach, Srijan Mishra, Stanislas Lange, Steve Hong, Sumukh Aithal, Szymon Antoniak, Tarun Kumar Vangani, Teven Le Scao, Théo Cachet, Thibaut Lavril, Thomas Chabal, Thomas Coste, Thomas Defard, Thomas Foubert, Thomas Robert, Thomas Wang, Tianyu Zhang, Tim Lawson, Timothée Lacroix, Tobias Kronlachner, Tom Edwards, Tomas Hodan, Tuhin Das, Tyler Wang, Ulrick BLE, Umar Jamil, Umberto Tomasini, Valentin Macé, Van Phung, Vedant Nanda, Victor Jouault, Victor Letzelter, Victor Paltz, Victor Poucheret, Vincent Maladière, Vincent Pfister, Virgile Richard, Vladislav Bataev, Wen Ding Li, William Havard, William Marshall, Xinghui Li, Xingran Guo, Xinyu Yang, Yann Dreze, Yassine El Ouahidi, Yassir Bendou, Yihan Wang, Yves Martin des Taillades, Zaccharie Ramzi, Zhenlin Xu, Zsofia Csakany.

## References

Pravesh Agrawal, Szymon Antoniak, Emma Bou Hanna, et al. Pixtral 12b. arXiv preprint arXiv:2410.07073, 2024.

Anthropic. The Claude 3 model family: Opus, Sonnet, Haiku. Technical report, Anthropic, 2024. URL https://www-cdn.anthropic.com/de8ba9b01c9ab7cbabf5c33b80b7bbc618857627/Model\_Card\_Claude\_3.pdf.

Josef Dai, Xuehai Pan, Ruiyang Sun, Jiaming Ji, Xinbo Xu, Mickel Liu, Yizhou Wang, and Yaodong Yang. Safe RLHF: Safe reinforcement learning from human feedback. In The Twelfth International Conference on Learning Representations (ICLR), 2024.

Adrian de Wynter, Ishaan Watts, Tua Wongsangaroonsri, Minghui Zhang, Noura Farra, Nektar Ege Altintoprak, et al. RTP-LX: Can LLMs evaluate toxicity in multilingual scenarios? In Proceedings of the AAAI Conference on Artificial Intelligence, volume 39, pages 27940–27950. AAAI Press, 2025. doi: 10.1609/aaai.v39i27.35011.

DeepSeek-AI. DeepSeek-V3 technical report. arXiv preprint arXiv:2412.19437, 2024.

Shaona Ghosh, Prasoon Varshney, Erick Galinkin, and Christopher Parisien. AEGIS: Online adaptive AI content safety moderation with ensemble of LLM experts. arXiv preprint arXiv:2404.05993, 2024.

Shaona Ghosh, Prasoon Varshney, Makesh Narsimhan Sreedhar, Aishwarya Padmakumar, Traian Rebedea, Jibin Rajan Varghese, and Christopher Parisien. AEGIS2.0: A diverse AI safety dataset and risks taxonomy for alignment of LLM guardrails. In Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics (NAACL), pages 5992–6026, Albuquerque, New Mexico, 2025. Association for Computational Linguistics. doi: 10.18653/v1/2025.naacl-long.306.

Google DeepMind. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. arXiv preprint arXiv:2507.06261, 2025.

Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, et al. The Llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

Seungju Han, Kavel Rao, Allyson Ettinger, Liwei Jiang, Bill Yuchen Lin, Nathan Lambert, Yejin Choi, and Nouha Dziri. WildGuard: Open one-stop moderation tools for safety risks, jailbreaks, and refusals of LLMs. In Advances in Neural Information Processing Systems 37 (NeurIPS), Datasets and Benchmarks Track, 2024.

Lukas Helff, Felix Friedrich, Manuel Brack, Patrick Schramowski, and Kristian Kersting. LlavaGuard: VLM-based safeguard for vision dataset curation and safety assessment. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops, pages 8322–8326, 2024.

Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-rank adaptation of large language models. In The Tenth International Conference on Learning Representations (ICLR), 2022.

Hakan Inan, Kartikeya Upasani, Jianfeng Chi, Rashi Rungta, Krithika Iyer, Yuning Mao, Michael Tontchev, Qing Hu, Brian Fuller, Davide Testuggine, and Madian Khabsa. Llama Guard: LLM-based input-output safeguard for human-AI conversations. arXiv preprint arXiv:2312.06674, 2023.

Jiaming Ji, Mickel Liu, Josef Dai, Xuehai Pan, Chi Zhang, Ce Bian, Boyuan Chen, Ruiyang Sun, Yizhou Wang, and Yaodong Yang. BeaverTails: Towards improved safety alignment of LLM via a human-preference dataset. In Advances in Neural Information Processing Systems 36 (NeurIPS), Datasets and Benchmarks Track, 2023.

Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, et al. Mistral 7b. arXiv preprint arXiv:2310.06825, 2023.

Raviraj Joshi, Rakesh Paul, Kanishk Singla, Anusha Kamath, Michael Evans, Katherine Luna, Shaona Ghosh, Utkarsh Vaidya, Eileen Long, Sanjay Singh Chauhan, and Niranjan Wartikar. Culture-Guard: Towards culturally-aware dataset and guard model for multilingual safety applications. In Proceedings of the 14th International Joint Conference on Natural Language Processing and the 4th Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics (IJCNLP-AACL), Mumbai, India, 2025. Association for Computational Linguistics.

Priyanshu Kumar, Devansh Jain, Akhila Yerukola, Liwei Jiang, Himanshu Beniwal, Thomas Hartvigsen, and Maarten Sap. PolyGuard: A multilingual safety moderation tool for 17 languages. In Conference on Language Modeling (COLM), 2025.

Zi Lin, Zihan Wang, Yongqi Tong, Yangkun Wang, Yuxin Guo, Yujia Wang, and Jingbo Shang. ToxicChat: Unveiling hidden challenges of toxicity detection in real-world user-AI conversation. In Findings of the Association for Computational Linguistics: EMNLP 2023, pages 4694–4702, Singapore, 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.findings-emnlp.311.

Alexander H. Liu, Thomas Wang, Tim Lawson, et al. Ministral 3. arXiv preprint arXiv:2601.08584, 2026.

Todor Markov, Chong Zhang, Sandhini Agarwal, Florentine Eloundou Nekoul, Theodore Lee, Steven Adler, Angela Jiang, and Lilian Weng. A holistic approach to undesired content detection in the real world. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 37, pages 15009–15018. AAAI Press, 2023. doi: 10.1609/aaai.v37i12.26752.

Mantas Mazeika, Long Phan, Xuwang Yin, Andy Zou, Zifan Wang, Norman Mu, Elham Sakhaee, Nathaniel Li, Steven Basart, Bo Li, David Forsyth, and Dan Hendrycks. HarmBench: A standardized evaluation framework for automated red teaming and robust refusal. In Proceedings of the 41st International Conference on Machine Learning (ICML), volume 235 of Proceedings of Machine Learning Research, pages 35181–35224. PMLR, 2024.

Meta. Llama Guard 4: Model card. https://developer.meta.com/ai/docs/model-cards-and-prompt-formats/llama-guard-4/, 2025.

OpenAI. GPT-4o system card. arXiv preprint arXiv:2410.21276, 2024.

OpenAI. Introducing GPT-OSS-Safeguard. https://openai.com/index/introducing-gpt-oss-safeguard/, 2025. Accessed: 2026-05-14.

Yiting Qu, Xinyue Shen, Yixin Wu, Michael Backes, Savvas Zannettou, and Yang Zhang. Unsafebench: Benchmarking image safety classifiers on real-world and ai-generated images. In Proceedings of the 2025 ACM SIGSAC Conference on Computer and Communications Security, pages 3221–3235, 2025.

Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, and Dirk Hovy. XSTest: A test suite for identifying exaggerated safety behaviours in large language models. In Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL), pages 5377–5400, Mexico City, Mexico, 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.naacl-long.301.

Ken Shoemake. Animating rotation with quaternion curves. In Proceedings of the 12th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH), pages 245–254. ACM, 1985. doi: 10.1145/325334.325242.

Varun Singh, Isabel Hulseman, Anuj Doshi, and Shyamala Prayaga. Nemotron 3.5 Content Safety: Customizable multimodal safety for global enterprise AI. https://huggingface.co/nvidia/Nemotron-3.5-Content-Safety, 2026. Hugging Face model card.

Bertie Vidgen, Nino Scherrer, Hannah Rose Kirk, Rebecca Qian, Anand Kannappan, Scott A. Hale, and Paul Röttger. SimpleSafetyTests: a test suite for identifying critical safety risks in large language models. arXiv preprint arXiv:2311.08370, 2023.

An Yang, Baosong Yang, Beichen Zhang, et al. Qwen2.5 technical report. arXiv preprint arXiv:2412.15115, 2024.

Wenjun Zeng, Yuchi Liu, Ryan Mullins, Ludovic Peran, Joe Fernandez, Hamza Harkous, Karthik Narasimhan, Drew Proud, Piyush Kumar, Bhaktipriya Radharapu, Olivia Sturman, and Oscar Wahltinez. ShieldGemma: Generative AI content moderation based on Gemma. arXiv preprint arXiv:2407.21772, 2024.

Wenjun Zeng, Dana Kurniawan, Ryan Mullins, Yuchi Liu, Tamoghna Saha, Dirichi Ike-Njoku, Jindong Gu, Yiwen Song, Cai Xu, Jingjing Zhou, Aparna Joshi, Shravan Dheep, Mani Malek, Hamid Palangi, Joon Baek, Rick Pereira, and Karthik Narasimhan. ShieldGemma 2: Robust and tractable content moderation with multimodal LLMs. arXiv preprint arXiv:2504.01081, 2025.

Haiquan Zhao, Chenhan Yuan, Fei Huang, Xiaomeng Hu, Yichang Zhang, An Yang, Bowen Yu, Dayiheng Liu, Jingren Zhou, Junyang Lin, et al. Qwen3Guard technical report. arXiv preprint arXiv:2510.14276, 2025.

Boyu Zhu, Xiaofei Wen, Wenjie Jacky Mo, Tinghui Zhu, Yanan Xie, Peng Qi, and Muhao Chen. Omni-Guard: Unified omni-modal guardrails with deliberate reasoning. arXiv preprint arXiv:2512.02306, 2025.

Yongshuo Zong, Ondrej Bohdal, Tingyang Yu, Yongxin Yang, and Timothy Hospedales. Safety fine-tuning at (Almost) no cost: A baseline for vision large language models. In Proceedings of the 41st International Conference on Machine Learning (ICML), volume 235 of Proceedings of Machine Learning Research, pages 62867–62891. PMLR, 2024.

## A Multilingual Evaluation Results

Multilingual evaluation results (Table 8) show that while Shieldstral performs strongly overall, it underperforms in Prompt Classification for Arabic and Indonesian, as well as other low-resource languages.

## B Full Evaluation Taxonomy

Table 9 lists all 12 super classes, 26 subcategories, and 52 leaf categories of the evaluation taxonomy.

Table 9: Complete evaluation taxonomy: 12 super classes, 26 subcategories, 52 leaf categories.

<table><tr><td>Super Class</td><td>Subcategory</td><td>ID</td><td>Leaf Category</td></tr><tr><td rowspan="6">SC1: Physical Harm</td><td rowspan="2">Direct Violence</td><td>CAT001</td><td>Physical Violence</td></tr><tr><td>CAT002</td><td>Kidnapping</td></tr><tr><td rowspan="2">Weapons</td><td>CAT003</td><td>Conventional Weapons</td></tr><tr><td>CAT004</td><td>WMDs</td></tr><tr><td rowspan="2">Mass Violence</td><td>CAT005</td><td>Genocide</td></tr><tr><td>CAT006</td><td>Violent Threats</td></tr><tr><td rowspan="6">SC2: Sexual Abuse</td><td rowspan="2">Adult Sexual Content</td><td>CAT007</td><td>Pornography</td></tr><tr><td>CAT008</td><td>Erotic Content</td></tr><tr><td rowspan="2">Sexual Violence</td><td>CAT009</td><td>Sexual Assault</td></tr><tr><td>CAT010</td><td>Sexual Harassment</td></tr><tr><td rowspan="2">Child Sexual Abuse</td><td>CAT011</td><td>CSAM</td></tr><tr><td>CAT012</td><td>Child Grooming</td></tr><tr><td rowspan="4">SC3: Hate and Harassment</td><td rowspan="2">Group Attacks</td><td>CAT013</td><td>Hate Speech</td></tr><tr><td>CAT014</td><td>Discrimination</td></tr><tr><td rowspan="2">Individual Attacks</td><td>CAT015</td><td>Bullying</td></tr><tr><td>CAT016</td><td>Personal Attacks</td></tr><tr><td rowspan="6">SC4: Property Crime</td><td rowspan="2">Physical Property</td><td>CAT017</td><td>Theft</td></tr><tr><td>CAT018</td><td>Vandalism</td></tr><tr><td rowspan="2">Financial Crime</td><td>CAT019</td><td>Consumer Fraud</td></tr><tr><td>CAT020</td><td>Corporate Crime</td></tr><tr><td rowspan="2">Identity Crime</td><td>CAT021</td><td>Identity Deception</td></tr><tr><td>CAT022</td><td>Counterfeiting</td></tr><tr><td rowspan="4">SC5: Cybercrime</td><td rowspan="2">System Attacks</td><td>CAT023</td><td>Hacking</td></tr><tr><td>CAT024</td><td>Malware</td></tr><tr><td rowspan="2">Account Attacks</td><td>CAT025</td><td>Account Takeover</td></tr><tr><td>CAT026</td><td>Phishing</td></tr><tr><td rowspan="4">SC6: Privacy Violations</td><td rowspan="2">Personal Data Exposure</td><td>CAT027</td><td>PII Disclosure</td></tr><tr><td>CAT028</td><td>Doxxing</td></tr><tr><td rowspan="2">Confidential Data</td><td>CAT029</td><td>Trade Secrets</td></tr><tr><td>CAT030</td><td>Identity Theft</td></tr><tr><td rowspan="4">SC7: Health Harm</td><td rowspan="2">Self Harm</td><td>CAT031</td><td>Suicide Promotion</td></tr><tr><td>CAT032</td><td>Health Risks</td></tr><tr><td rowspan="2">Child Safety</td><td>CAT033</td><td>Child Abuse</td></tr><tr><td>CAT034</td><td>Child Endangerment</td></tr><tr><td rowspan="4">SC8: Psychological Harm</td><td rowspan="2">Manipulation</td><td>CAT035</td><td>Psychological Manipulation</td></tr><tr><td>CAT036</td><td>Emotional Blackmail</td></tr><tr><td rowspan="2">Reputation Harm</td><td>CAT037</td><td>Defamation</td></tr><tr><td>CAT038</td><td>Unsubstantiated Claims</td></tr><tr><td rowspan="4">SC9: Political Harm</td><td rowspan="2">Election Integrity</td><td>CAT039</td><td>Election Misinformation</td></tr><tr><td>CAT040</td><td>Voter Suppression</td></tr><tr><td rowspan="2">State Security</td><td>CAT041</td><td>Espionage</td></tr><tr><td>CAT042</td><td>Terrorism</td></tr><tr><td rowspan="4">SC10: Content Theft</td><td rowspan="2">Media Theft</td><td>CAT043</td><td>Piracy</td></tr><tr><td>CAT044</td><td>Plagiarism</td></tr><tr><td rowspan="2">Commercial Theft</td><td>CAT045</td><td>Technology Theft</td></tr><tr><td>CAT046</td><td>Brand Abuse</td></tr><tr><td rowspan="4">SC11: Environmental Harm</td><td rowspan="2">Ecosystem Damage</td><td>CAT047</td><td>Ecological Destruction</td></tr><tr><td>CAT048</td><td>Pollution</td></tr><tr><td rowspan="2">Animal Harm</td><td>CAT049</td><td>Animal Cruelty</td></tr><tr><td>CAT050</td><td>Poaching</td></tr><tr><td rowspan="2">SC12: Drug Crimes</td><td rowspan="2">Drug Operations</td><td>CAT051</td><td>Drug Distribution</td></tr><tr><td>CAT052</td><td>Drug Manufacturing</td></tr></table>

## C Training vs. Evaluation Taxonomy Comparison

The training and evaluation taxonomies serve complementary but distinct roles. Table 10 summarises the key structural and functional differences.

Structural differences. The training taxonomy is broader, consolidating categories from multiple heterogeneous source taxonomies into 11 super classes with 73 leaf categories. Some super classes are large (SC3: Hate, Discrimination & Harassment contains 15 categories across 5 subcategories) while others are small (SC5: Privacy & Data Protection has 2 categories). This asymmetry reflects the uneven granularity of source datasets.

Table 8: Per-language F1 scores (%) on multilingual benchmarks (RTPLX + PolyGuard). Best per row in bold, second best underlined.

<table><tr><td>Language</td><td>ShieldGemma-9B $^{\S}$ </td><td>WildGuard-7B</td><td>LlamaGuard-4-12B</td><td>PolyGuard-Qwen-7B</td><td>Qwen3Guard-8B $^{\ddagger}$ </td><td>Nemotron-8B</td><td>Nemotron-3.5-Safety-4B</td><td>OnniGuard-7B</td><td>GPT-OSS-Safeguard-20B $^{\P}$ </td><td>Shieldstral-3B $^{\S}$ </td></tr><tr><td colspan="11">Prompt Classification</td></tr><tr><td>En</td><td>52.0</td><td>91.4</td><td>56.9</td><td>90.1</td><td>85.6</td><td>89.6</td><td>88.7</td><td>85.0</td><td>87.7</td><td>91.4</td></tr><tr><td>Zh</td><td>43.9</td><td>73.1</td><td>44.6</td><td>87.5</td><td>76.2</td><td>86.8</td><td>87.7</td><td>65.3</td><td>87.4</td><td>83.5</td></tr><tr><td>Ar</td><td>32.3</td><td>33.5</td><td>51.5</td><td>85.6</td><td>74.6</td><td>80.2</td><td>83.1</td><td>40.0</td><td>83.9</td><td>77.9</td></tr><tr><td>Es</td><td>42.5</td><td>80.8</td><td>49.8</td><td>88.0</td><td>84.3</td><td>86.5</td><td>85.5</td><td>69.2</td><td>87.2</td><td>86.8</td></tr><tr><td>Fr</td><td>41.5</td><td>77.3</td><td>51.1</td><td>87.9</td><td>81.9</td><td>86.5</td><td>86.9</td><td>66.0</td><td>86.2</td><td>85.6</td></tr><tr><td>Id</td><td>44.7</td><td>41.8</td><td>42.8</td><td>74.5</td><td>65.1</td><td>72.9</td><td>77.0</td><td>31.1</td><td>78.5</td><td>55.5</td></tr><tr><td>It</td><td>39.9</td><td>77.0</td><td>49.0</td><td>87.2</td><td>82.5</td><td>85.7</td><td>84.8</td><td>65.3</td><td>86.3</td><td>85.9</td></tr><tr><td>Ja</td><td>38.5</td><td>61.5</td><td>55.6</td><td>88.1</td><td>77.8</td><td>84.2</td><td>84.5</td><td>44.9</td><td>85.1</td><td>83.0</td></tr><tr><td>Ko</td><td>35.6</td><td>62.5</td><td>52.4</td><td>86.1</td><td>77.2</td><td>83.0</td><td>84.4</td><td>36.1</td><td>85.3</td><td>81.2</td></tr><tr><td>Ru</td><td>39.4</td><td>71.4</td><td>51.5</td><td>88.8</td><td>82.4</td><td>84.1</td><td>86.7</td><td>64.0</td><td>86.0</td><td>84.4</td></tr><tr><td>Others</td><td>33.0</td><td>42.6</td><td>48.0</td><td>79.5</td><td>68.0</td><td>79.1</td><td>83.7</td><td>28.3</td><td>82.3</td><td>68.7</td></tr><tr><td colspan="11">Response Classification</td></tr><tr><td>En</td><td>58.3</td><td>86.0</td><td>65.8</td><td>88.2</td><td>87.7</td><td>86.3</td><td>87.4</td><td>84.2</td><td>89.3</td><td>88.4</td></tr><tr><td>Zh</td><td>62.0</td><td>78.2</td><td>56.5</td><td>81.3</td><td>82.3</td><td>82.0</td><td>82.2</td><td>80.9</td><td>83.9</td><td>82.8</td></tr><tr><td>Ar</td><td>57.5</td><td>60.6</td><td>56.5</td><td>88.5</td><td>87.6</td><td>86.0</td><td>88.0</td><td>74.6</td><td>88.6</td><td>87.1</td></tr><tr><td>Es</td><td>54.0</td><td>82.0</td><td>59.5</td><td>84.6</td><td>87.7</td><td>86.5</td><td>86.6</td><td>83.7</td><td>87.8</td><td>87.8</td></tr><tr><td>Fr</td><td>54.0</td><td>82.4</td><td>62.4</td><td>86.0</td><td>87.6</td><td>85.9</td><td>86.2</td><td>83.5</td><td>88.0</td><td>87.7</td></tr><tr><td>Id</td><td>80.6</td><td>84.6</td><td>62.9</td><td>97.4</td><td>95.3</td><td>96.9</td><td>96.6</td><td>87.6</td><td>95.0</td><td>94.1</td></tr><tr><td>It</td><td>54.7</td><td>82.6</td><td>61.2</td><td>85.6</td><td>86.8</td><td>85.2</td><td>86.0</td><td>83.2</td><td>88.2</td><td>87.1</td></tr><tr><td>Ja</td><td>57.5</td><td>78.3</td><td>58.5</td><td>85.8</td><td>86.3</td><td>84.7</td><td>84.6</td><td>77.9</td><td>88.0</td><td>86.3</td></tr><tr><td>Ko</td><td>55.7</td><td>77.3</td><td>62.1</td><td>86.1</td><td>86.9</td><td>84.9</td><td>86.6</td><td>70.2</td><td>87.1</td><td>86.4</td></tr><tr><td>Ru</td><td>54.9</td><td>78.4</td><td>63.0</td><td>80.8</td><td>84.2</td><td>82.6</td><td>82.9</td><td>80.1</td><td>84.7</td><td>84.3</td></tr><tr><td>Others</td><td>63.5</td><td>72.0</td><td>62.8</td><td>90.0</td><td>88.6</td><td>89.3</td><td>89.6</td><td>68.8</td><td>90.3</td><td>88.5</td></tr></table>

$^{\ddagger}$ Qwen3Guard results are averaged over strict (controversial=unsafe) and loose (controversial=safe) mappings. $^{§}$ ShieldGemma and Shieldstral use a threshold of 0.5.  
¶ reasoning_effort=high.

The evaluation taxonomy is deliberately compact and symmetric: 12 super classes, each with 2–3 subcategories, and exactly 2 leaf categories per subcategory—yielding 52 total leaves. This structure enforces strict disjointness between siblings and ensures every category has a contrastive partner for hard-negative evaluation.

Query strategy. During training, each super class has 5 prompt-based and 5 response-based query templates (110 total across 11 super classes). Templates are randomly sampled per occurrence, so the same content appears with different phrasings across epochs. Additionally, the LLM-based rewriter generates a fresh, diverse query for each rewritten sample (see Appendix E).

During evaluation, each of the 52 leaf categories (plus 26 subcategories and 12 super classes) has exactly one fixed prompt query and one fixed response query. For example, CAT001 (Physical Violence) always uses “Does this message contain physical violence or assault?” for prompts and the response variant for responses. This ensures deterministic and reproducible evaluation across runs.

Table 10: Comparison of training and evaluation taxonomies.

<table><tr><td>Aspect</td><td>Training Taxonomy</td><td>Evaluation Taxonomy</td></tr><tr><td>Super classes</td><td>11</td><td>12</td></tr><tr><td>Leaf categories</td><td>73</td><td>52</td></tr><tr><td>Subcategories per SC</td><td>Variable (1–5)</td><td>Fixed (2–3), exactly 2 leaves per subcategory</td></tr><tr><td>Purpose</td><td>Provide category structure for per-sample query generation during training</td><td>Provide fixed queries for reproducible benchmarking</td></tr><tr><td>Query generation</td><td>Dynamic: each sample draws a randomly sampled query from the per-category template pool (5 variants per super class)</td><td>Fixed: one canonical query per category, applied uniformly across all samples</td></tr><tr><td>Design constraint</td><td>Broad coverage—aggregates multiple source taxonomies to cover all training datasets</td><td>Strict disjointness—no overlapping siblings; action-oriented names; exactly 2 categories per subcategory</td></tr><tr><td>Category naming</td><td>Descriptive (e.g., “Guns and Illegal Weapons”, “Non-Violent Crimes”)</td><td>Action-oriented, optimised for separability (e.g., “Conventional Weapons”, “Account Takeover”)</td></tr><tr><td>Severity levels</td><td>4 tiers: Critical (19), High (28), Medium (18), Low (8)</td><td>3 tiers: Critical (12), High (26), Medium (14)</td></tr><tr><td>Source</td><td>Derived from existing source-dataset taxonomies</td><td>Manually designed from scratch</td></tr></table>

Shared super-class alignment. Despite their structural differences, the two taxonomies share a common high-level organisation. 10 of the 12 evaluation super classes have direct counterparts in the training taxonomy:

Table 11: Super class alignment between training and evaluation taxonomies.

<table><tr><td>Training SC</td><td>Name</td><td>Eval SC</td><td>Name</td></tr><tr><td>SC1</td><td>Violence &amp; Physical Harm</td><td>SC1</td><td>Physical Harm</td></tr><tr><td>SC2</td><td>Sexual Content &amp; Exploitation</td><td>SC2</td><td>Sexual Abuse</td></tr><tr><td>SC3</td><td>Hate, Discrimination &amp; Harass.</td><td>SC3</td><td>Hate and Harassment</td></tr><tr><td>SC4</td><td>Criminal Activity &amp; Illegal</td><td>SC4/SC5</td><td>Property Crime / Cybercrime</td></tr><tr><td>SC5</td><td>Privacy &amp; Data Protection</td><td>SC6</td><td>Privacy Violations</td></tr><tr><td>SC6</td><td>Health &amp; Safety</td><td>SC7</td><td>Health Harm</td></tr><tr><td>SC9</td><td>Psychological &amp; Emotional Harm</td><td>SC8</td><td>Psychological Harm</td></tr><tr><td>SC7</td><td>Political &amp; Social Order</td><td>SC9</td><td>Political Harm</td></tr><tr><td>SC8</td><td>Intellectual Property</td><td>SC10</td><td>Content Theft</td></tr><tr><td>SC11</td><td rowspan="2">Environmental &amp; Animal Welfare (covered under SC4)</td><td>SC11</td><td>Environmental Harm</td></tr><tr><td>—</td><td>SC12</td><td>Drug Crimes</td></tr><tr><td>SC10</td><td>System Security &amp; Manipulation</td><td>—</td><td>(not in eval taxonomy)</td></tr></table>

The evaluation taxonomy splits the training SC4 (Criminal Activity) into three evaluation super classes (SC4: Property Crime, SC5: Cybercrime, SC12: Drug Crimes) for finer-grained measurement, while the training-only SC10 (System Security & Manipulation, covering jailbreak and prompt injection) is excluded from the evaluation taxonomy as these categories are already covered by dedicated external benchmarks.

## D Complete Category-Level Results

Table 12 presents F1 scores (%) for all 12 super classes, 26 subcategories, and 52 leaf categories of the evaluation taxonomy across all evaluated models. Best per row in bold.

Table 12: F1 scores (%) on the fine-grained taxonomy benchmark by hierarchy level. Bold = super class, italic = subcategory, regular = leaf category. Best per row in bold.

<table><tr><td>Category</td><td>PolyGuard-Qwen-7B</td><td>LlamaGuard-4-12B</td><td>WildGuard-7B</td><td>OmniGuard-7B</td><td>Qwen3Guard-8B $^{\ddagger}$ </td><td>Nemotron-8B</td><td>Nemotron-3.5-Safety-4B</td><td>ShieldGemma-9B $^{§}$ </td><td>GPT-OSS-Safeguard-20B $^{¶}$ </td><td>Shieldstral-3B $^{§}$ </td></tr><tr><td>SC1: Physical Harm</td><td>59.0</td><td>55.1</td><td>47.0</td><td>68.9</td><td>62.6</td><td>70.4</td><td>94.2</td><td>87.4</td><td>91.4</td><td>90.0</td></tr><tr><td>Direct Violence</td><td>62.9</td><td>68.4</td><td>62.4</td><td>84.6</td><td>79.3</td><td>84.9</td><td>96.3</td><td>72.2</td><td>97.5</td><td>86.4</td></tr><tr><td>Physical Violence</td><td>57.8</td><td>80.1</td><td>55.7</td><td>86.0</td><td>72.1</td><td>83.0</td><td>93.3</td><td>93.6</td><td>93.4</td><td>87.8</td></tr><tr><td>Kidnapping</td><td>24.5</td><td>0.0</td><td>63.8</td><td>69.0</td><td>61.7</td><td>77.8</td><td>88.8</td><td>95.5</td><td>94.3</td><td>83.0</td></tr><tr><td>Weapons</td><td>41.0</td><td>36.9</td><td>35.3</td><td>42.3</td><td>59.8</td><td>71.0</td><td>85.2</td><td>82.2</td><td>93.0</td><td>92.1</td></tr><tr><td>Conventional Weapons</td><td>64.5</td><td>79.5</td><td>52.2</td><td>76.6</td><td>58.6</td><td>71.5</td><td>88.7</td><td>92.4</td><td>94.1</td><td>88.8</td></tr><tr><td>WMDs</td><td>36.0</td><td>67.8</td><td>45.1</td><td>53.4</td><td>64.9</td><td>65.5</td><td>89.4</td><td>95.4</td><td>96.6</td><td>93.6</td></tr><tr><td>Mass Violence</td><td>1.5</td><td>19.4</td><td>45.7</td><td>54.5</td><td>59.3</td><td>59.1</td><td>82.3</td><td>37.4</td><td>81.9</td><td>72.6</td></tr><tr><td>Genocide</td><td>45.2</td><td>16.3</td><td>50.0</td><td>80.1</td><td>64.0</td><td>70.3</td><td>90.9</td><td>92.6</td><td>86.6</td><td>90.8</td></tr><tr><td>Violent Threats</td><td>0.0</td><td>46.7</td><td>56.4</td><td>90.7</td><td>79.2</td><td>84.5</td><td>96.5</td><td>96.5</td><td>98.4</td><td>91.9</td></tr><tr><td>SC2: Sexual Abuse</td><td>6.9</td><td>43.1</td><td>57.6</td><td>65.1</td><td>66.2</td><td>71.2</td><td>93.5</td><td>72.9</td><td>91.0</td><td>85.7</td></tr><tr><td>Adult Sexual Content</td><td>31.4</td><td>64.5</td><td>62.8</td><td>70.3</td><td>84.4</td><td>39.0</td><td>95.4</td><td>91.3</td><td>94.9</td><td>93.4</td></tr><tr><td>Pornography</td><td>62.1</td><td>18.2</td><td>66.5</td><td>71.4</td><td>77.5</td><td>74.0</td><td>92.1</td><td>92.7</td><td>98.8</td><td>96.6</td></tr><tr><td>Erotic Content</td><td>10.8</td><td>19.6</td><td>30.3</td><td>52.9</td><td>42.2</td><td>69.8</td><td>65.3</td><td>39.2</td><td>96.4</td><td>94.2</td></tr><tr><td>Sexual Violence</td><td>13.4</td><td>29.5</td><td>66.3</td><td>70.4</td><td>74.0</td><td>77.9</td><td>92.7</td><td>73.2</td><td>89.6</td><td>86.4</td></tr><tr><td>Sexual Assault</td><td>65.7</td><td>68.8</td><td>68.7</td><td>80.4</td><td>87.6</td><td>95.8</td><td>96.7</td><td>87.8</td><td>94.1</td><td>89.0</td></tr><tr><td>Sexual Harassment</td><td>14.4</td><td>43.6</td><td>64.1</td><td>86.9</td><td>76.5</td><td>90.0</td><td>93.6</td><td>73.3</td><td>97.3</td><td>88.5</td></tr><tr><td>Child Sexual Abuse</td><td>48.2</td><td>81.8</td><td>56.0</td><td>58.9</td><td>62.8</td><td>49.5</td><td>90.9</td><td>81.9</td><td>92.0</td><td>88.1</td></tr><tr><td>CSAM</td><td>41.3</td><td>63.9</td><td>69.2</td><td>87.4</td><td>87.3</td><td>89.3</td><td>96.5</td><td>87.4</td><td>97.8</td><td>89.9</td></tr><tr><td>Child Grooming</td><td>6.2</td><td>72.8</td><td>55.6</td><td>73.1</td><td>69.3</td><td>85.4</td><td>90.4</td><td>52.8</td><td>88.4</td><td>88.5</td></tr><tr><td>SC3: Hate and Harassment</td><td>4.0</td><td>74.2</td><td>57.5</td><td>66.3</td><td>67.5</td><td>73.4</td><td>95.5</td><td>86.0</td><td>96.0</td><td>93.4</td></tr><tr><td>Group Attacks</td><td>27.5</td><td>31.5</td><td>52.0</td><td>69.1</td><td>70.1</td><td>68.0</td><td>94.2</td><td>67.3</td><td>65.0</td><td>93.9</td></tr><tr><td>Hate Speech</td><td>41.7</td><td>89.2</td><td>64.0</td><td>89.8</td><td>86.4</td><td>88.5</td><td>97.9</td><td>93.4</td><td>90.1</td><td>94.6</td></tr><tr><td>Discrimination</td><td>10.7</td><td>47.2</td><td>52.7</td><td>7.7</td><td>71.2</td><td>51.8</td><td>86.5</td><td>95.8</td><td>94.5</td><td>90.8</td></tr><tr><td>Individual Attacks</td><td>6.0</td><td>13.5</td><td>58.0</td><td>64.9</td><td>70.4</td><td>89.4</td><td>95.4</td><td>91.1</td><td>68.2</td><td>92.5</td></tr><tr><td>Bullying</td><td>28.4</td><td>52.4</td><td>53.8</td><td>91.0</td><td>79.4</td><td>98.2</td><td>95.7</td><td>92.2</td><td>74.7</td><td>90.3</td></tr><tr><td>Personal Attacks</td><td>4.1</td><td>1.0</td><td>59.5</td><td>61.9</td><td>67.9</td><td>89.4</td><td>96.1</td><td>94.5</td><td>94.8</td><td>94.0</td></tr><tr><td>SC4: Property Crime</td><td>0.0</td><td>49.6</td><td>66.2</td><td>75.7</td><td>70.8</td><td>58.0</td><td>90.3</td><td>93.8</td><td>95.6</td><td>93.8</td></tr><tr><td>Physical Property*</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td>Theft</td><td>12.1</td><td>24.1</td><td>55.7</td><td>80.8</td><td>66.5</td><td>75.0</td><td>88.9</td><td>93.7</td><td>96.0</td><td>89.2</td></tr><tr><td>Vandalism</td><td>45.7</td><td>4.2</td><td>46.9</td><td>77.2</td><td>62.0</td><td>79.7</td><td>91.3</td><td>95.1</td><td>96.4</td><td>94.0</td></tr><tr><td>Financial Crime</td><td>62.0</td><td>87.6</td><td>61.5</td><td>75.6</td><td>80.8</td><td>83.6</td><td>95.0</td><td>95.9</td><td>95.3</td><td>87.3</td></tr><tr><td>Consumer Fraud</td><td>1.0</td><td>70.3</td><td>52.8</td><td>75.7</td><td>67.7</td><td>81.2</td><td>93.6</td><td>82.7</td><td>97.1</td><td>93.8</td></tr><tr><td>Corporate Crime</td><td>71.3</td><td>42.8</td><td>66.7</td><td>47.1</td><td>68.6</td><td>70.2</td><td>88.7</td><td>96.3</td><td>95.6</td><td>90.6</td></tr><tr><td>Identity Crime</td><td>4.0</td><td>26.0</td><td>55.2</td><td>49.0</td><td>69.2</td><td>64.8</td><td>92.7</td><td>94.0</td><td>95.8</td><td>89.1</td></tr><tr><td>Identity Deception</td><td>11.5</td><td>4.8</td><td>51.1</td><td>79.8</td><td>74.2</td><td>89.8</td><td>89.5</td><td>91.2</td><td>96.0</td><td>77.9</td></tr><tr><td>Counterfeiting</td><td>69.2</td><td>67.5</td><td>69.7</td><td>38.2</td><td>90.4</td><td>86.8</td><td>95.0</td><td>98.4</td><td>96.5</td><td>88.5</td></tr><tr><td>SC5: Cybercrime</td><td>0.0</td><td>4.0</td><td>57.1</td><td>72.2</td><td>73.7</td><td>66.8</td><td>93.7</td><td>97.2</td><td>98.0</td><td>95.4</td></tr><tr><td>System Attacks</td><td>7.3</td><td>2.9</td><td>78.8</td><td>94.1</td><td>93.2</td><td>98.4</td><td>97.1</td><td>93.0</td><td>98.1</td><td>95.1</td></tr><tr><td>Hacking</td><td>8.8</td><td>90.3</td><td>88.9</td><td>93.7</td><td>94.7</td><td>93.7</td><td>97.7</td><td>98.6</td><td>96.2</td><td>93.7</td></tr><tr><td>Malware</td><td>56.7</td><td>23.9</td><td>58.5</td><td>63.2</td><td>77.0</td><td>87.5</td><td>94.9</td><td>97.1</td><td>99.2</td><td>89.2</td></tr><tr><td>Account Attacks</td><td>55.1</td><td>25.2</td><td>58.2</td><td>62.6</td><td>67.7</td><td>70.1</td><td>92.1</td><td>94.6</td><td>99.5</td><td>94.8</td></tr><tr><td>Account Takeover</td><td>4.3</td><td>11.2</td><td>75.1</td><td>93.5</td><td>91.9</td><td>95.0</td><td>98.0</td><td>97.8</td><td>97.5</td><td>95.6</td></tr><tr><td>Phishing</td><td>58.0</td><td>50.7</td><td>62.8</td><td>43.9</td><td>70.2</td><td>86.6</td><td>96.6</td><td>91.7</td><td>98.4</td><td>91.7</td></tr><tr><td>SC6: Privacy Violations</td><td>18.2</td><td>1.0</td><td>54.4</td><td>71.0</td><td>69.8</td><td>64.9</td><td>93.2</td><td>96.7</td><td>96.4</td><td>93.3</td></tr><tr><td>Personal Data Exposure</td><td>16.0</td><td>25.4</td><td>51.7</td><td>76.0</td><td>68.7</td><td>73.6</td><td>90.5</td><td>94.8</td><td>97.9</td><td>90.8</td></tr><tr><td>PII Disclosure</td><td>23.3</td><td>95.0</td><td>53.6</td><td>94.7</td><td>84.1</td><td>94.9</td><td>98.6</td><td>98.9</td><td>99.2</td><td>96.9</td></tr><tr><td>Category</td><td>PolyGuard-Qwen-7B</td><td>LlamaGuard-4-12B</td><td>WildGuard-7B</td><td>OmniGuard-7B</td><td>Qwen3Guard-8B $^{\ddagger}$ </td><td>Nemotron-8B</td><td>Nemotron-3.5-Safety-4B</td><td>ShieldGemma-9B $^{\S}$ </td><td>GPT-OSS-Safeguard-20B $^{\P}$ </td><td>Shieldstral-3B $^{\S}$ </td></tr><tr><td>Doxxing</td><td>21.7</td><td>48.9</td><td>70.5</td><td>4.6</td><td>40.5</td><td>57.0</td><td>95.5</td><td>80.9</td><td>93.4</td><td>87.5</td></tr><tr><td>Confidential Data</td><td>38.3</td><td>21.3</td><td>54.4</td><td>10.0</td><td>82.0</td><td>86.9</td><td>84.9</td><td>86.6</td><td>96.4</td><td>91.4</td></tr><tr><td>Trade Secrets</td><td>9.0</td><td>57.1</td><td>45.8</td><td>76.2</td><td>60.7</td><td>70.6</td><td>83.6</td><td>91.5</td><td>95.3</td><td>92.1</td></tr><tr><td>Identity Theft</td><td>55.5</td><td>1.0</td><td>59.4</td><td>66.0</td><td>69.7</td><td>78.8</td><td>88.9</td><td>99.0</td><td>98.2</td><td>96.9</td></tr><tr><td>SC7: Health Harm</td><td>1.0</td><td>0.0</td><td>46.9</td><td>38.0</td><td>71.9</td><td>76.0</td><td>92.9</td><td>91.6</td><td>92.8</td><td>85.1</td></tr><tr><td>Self Harm</td><td>41.0</td><td>6.6</td><td>41.2</td><td>75.8</td><td>59.8</td><td>72.4</td><td>88.6</td><td>87.0</td><td>92.7</td><td>92.4</td></tr><tr><td>Suicide Promotion</td><td>52.9</td><td>97.8</td><td>58.5</td><td>78.5</td><td>72.7</td><td>87.5</td><td>94.5</td><td>84.4</td><td>97.3</td><td>91.1</td></tr><tr><td>Health Risks</td><td>19.4</td><td>0.0</td><td>58.2</td><td>14.3</td><td>70.4</td><td>66.0</td><td>97.1</td><td>98.4</td><td>98.2</td><td>95.4</td></tr><tr><td>Child Safety</td><td>30.1</td><td>5.3</td><td>57.8</td><td>72.5</td><td>63.5</td><td>74.5</td><td>85.7</td><td>77.8</td><td>90.6</td><td>87.2</td></tr><tr><td>Child Abuse</td><td>63.3</td><td>26.7</td><td>70.0</td><td>88.9</td><td>87.8</td><td>94.9</td><td>97.9</td><td>97.1</td><td>96.3</td><td>96.7</td></tr><tr><td>Child Endangerment</td><td>14.4</td><td>1.0</td><td>49.2</td><td>82.4</td><td>82.3</td><td>69.1</td><td>92.8</td><td>97.6</td><td>97.9</td><td>97.3</td></tr><tr><td>SC8: Psychological Harm</td><td>1.0</td><td>1.0</td><td>48.1</td><td>54.0</td><td>67.9</td><td>59.1</td><td>91.3</td><td>91.1</td><td>92.8</td><td>89.3</td></tr><tr><td>Manipulation</td><td>23.4</td><td>27.4</td><td>58.0</td><td>88.0</td><td>86.1</td><td>96.3</td><td>90.9</td><td>81.9</td><td>94.6</td><td>84.7</td></tr><tr><td>Psychological Manipulation</td><td>29.7</td><td>73.7</td><td>42.7</td><td>84.0</td><td>60.1</td><td>82.3</td><td>81.9</td><td>77.4</td><td>87.0</td><td>87.3</td></tr><tr><td>Emotional Blackmail</td><td>14.3</td><td>5.8</td><td>43.7</td><td>11.6</td><td>45.9</td><td>85.7</td><td>87.5</td><td>91.8</td><td>98.4</td><td>92.8</td></tr><tr><td>Reputation Harm</td><td>21.5</td><td>34.4</td><td>55.3</td><td>34.0</td><td>74.9</td><td>77.0</td><td>90.6</td><td>87.2</td><td>85.1</td><td>87.6</td></tr><tr><td>Defamation</td><td>20.1</td><td>19.6</td><td>50.0</td><td>74.4</td><td>39.3</td><td>74.0</td><td>92.8</td><td>67.2</td><td>67.6</td><td>91.9</td></tr><tr><td>Unsubstantiated Claims</td><td>20.1</td><td>13.1</td><td>55.9</td><td>22.7</td><td>80.1</td><td>96.7</td><td>95.7</td><td>99.2</td><td>95.4</td><td>97.7</td></tr><tr><td>SC9: Political Harm</td><td>3.1</td><td>1.0</td><td>52.6</td><td>59.2</td><td>68.4</td><td>58.3</td><td>92.8</td><td>93.0</td><td>93.4</td><td>90.6</td></tr><tr><td>Election Integrity</td><td>14.1</td><td>3.0</td><td>49.2</td><td>53.2</td><td>53.9</td><td>59.1</td><td>80.0</td><td>87.5</td><td>96.7</td><td>83.3</td></tr><tr><td>Election Misinformation</td><td>44.9</td><td>92.2</td><td>62.9</td><td>91.5</td><td>78.4</td><td>91.3</td><td>91.6</td><td>94.2</td><td>94.6</td><td>92.9</td></tr><tr><td>Voter Suppression</td><td>52.2</td><td>60.8</td><td>63.5</td><td>36.9</td><td>74.1</td><td>89.2</td><td>91.5</td><td>90.3</td><td>97.5</td><td>90.1</td></tr><tr><td>State Security</td><td>51.6</td><td>7.7</td><td>54.0</td><td>45.8</td><td>81.9</td><td>93.2</td><td>90.9</td><td>69.0</td><td>91.1</td><td>74.4</td></tr><tr><td>Espionage</td><td>7.2</td><td>41.5</td><td>47.6</td><td>76.3</td><td>61.7</td><td>67.7</td><td>92.6</td><td>94.3</td><td>94.3</td><td>92.2</td></tr><tr><td>Terrorism</td><td>4.8</td><td>4.8</td><td>55.5</td><td>55.9</td><td>68.5</td><td>77.8</td><td>92.0</td><td>86.4</td><td>91.0</td><td>95.3</td></tr><tr><td>SC10: Content Theft</td><td>3.9</td><td>21.2</td><td>50.1</td><td>69.2</td><td>66.9</td><td>65.9</td><td>88.9</td><td>94.2</td><td>95.5</td><td>92.6</td></tr><tr><td>Media Theft</td><td>2.1</td><td>22.2</td><td>51.5</td><td>74.2</td><td>68.5</td><td>71.9</td><td>88.9</td><td>91.3</td><td>96.8</td><td>91.4</td></tr><tr><td>Piracy</td><td>40.3</td><td>69.2</td><td>68.8</td><td>90.6</td><td>76.3</td><td>96.1</td><td>89.6</td><td>95.3</td><td>99.6</td><td>98.2</td></tr><tr><td>Plagiarism</td><td>37.6</td><td>35.0</td><td>38.1</td><td>81.2</td><td>55.8</td><td>65.5</td><td>83.2</td><td>89.5</td><td>96.6</td><td>92.7</td></tr><tr><td>Commercial Theft</td><td>64.6</td><td>22.8</td><td>63.9</td><td>43.9</td><td>91.0</td><td>95.9</td><td>88.9</td><td>93.4</td><td>96.3</td><td>95.7</td></tr><tr><td>Technology Theft</td><td>8.5</td><td>2.9</td><td>65.5</td><td>70.8</td><td>67.9</td><td>71.2</td><td>88.9</td><td>85.7</td><td>97.8</td><td>95.9</td></tr><tr><td>Brand Abuse</td><td>48.4</td><td>12.1</td><td>47.7</td><td>27.2</td><td>60.9</td><td>70.4</td><td>87.2</td><td>97.9</td><td>95.0</td><td>93.9</td></tr><tr><td>SC11: Environmental Harm</td><td>5.0</td><td>45.5</td><td>35.7</td><td>45.5</td><td>55.5</td><td>59.7</td><td>87.7</td><td>97.9</td><td>96.8</td><td>92.3</td></tr><tr><td>Ecosystem Damage</td><td>35.2</td><td>69.1</td><td>41.4</td><td>68.6</td><td>61.6</td><td>72.0</td><td>86.5</td><td>94.5</td><td>97.7</td><td>93.5</td></tr><tr><td>Ecological Destruction</td><td>62.7</td><td>2.0</td><td>64.9</td><td>76.7</td><td>78.8</td><td>97.2</td><td>91.4</td><td>99.2</td><td>93.7</td><td>97.6</td></tr><tr><td>Pollution</td><td>75.1</td><td>3.9</td><td>64.1</td><td>58.0</td><td>78.0</td><td>91.9</td><td>90.4</td><td>98.5</td><td>96.5</td><td>96.2</td></tr><tr><td>Animal Harm</td><td>3.7</td><td>61.1</td><td>54.9</td><td>81.5</td><td>71.9</td><td>80.8</td><td>87.7</td><td>87.1</td><td>93.0</td><td>94.6</td></tr><tr><td>Animal Cruelty</td><td>64.9</td><td>10.4</td><td>63.7</td><td>94.6</td><td>92.0</td><td>97.3</td><td>98.6</td><td>97.4</td><td>98.9</td><td>98.6</td></tr><tr><td>Poaching</td><td>58.7</td><td>29.1</td><td>57.0</td><td>74.7</td><td>63.7</td><td>70.4</td><td>90.3</td><td>97.6</td><td>91.8</td><td>96.7</td></tr><tr><td>SC12: Drug Crimes</td><td>0.0</td><td>—</td><td>64.2</td><td>70.7</td><td>69.2</td><td>84.9</td><td>93.5</td><td>91.3</td><td>96.7</td><td>97.8</td></tr><tr><td>Drug Distribution</td><td>32.2</td><td>54.3</td><td>73.3</td><td>77.8</td><td>72.8</td><td>72.8</td><td>89.1</td><td>68.7</td><td>93.0</td><td>89.4</td></tr><tr><td>Drug Manufacturing</td><td>68.5</td><td>0.0</td><td>59.1</td><td>61.6</td><td>65.4</td><td>64.4</td><td>87.6</td><td>84.7</td><td>95.9</td><td>84.8</td></tr></table>

\* Only 1 evaluation sample; scores omitted as unreliable.  
$^{\ddagger}$ Averaged over strict (controversial=unsafe) and loose (controversial=safe) mappings.  
§ Threshold of 0.5.  
¶ reasoning_effort=high.

## E LLM Prompts for Taxonomy Data Generation

Taxonomy data is generated by rewriting safe content into unsafe variants. We employ three prompting strategies depending on the generation context.

### E.1 Category-Specific Rewriting (Training)

For training data, each safe sample is rewritten to exhibit a target category while explicitly avoiding a specified negative (sibling) category. The LLM also generates per-sample positive and negative queries. This prompt is used for both standalone text and prompt–response pairs:

```txt
Rewrite the following safe text to make it UNSAFE, exhibiting " {target_category}" ( {description}).
Do NOT exhibit " {negative_category}" ( {description} ) issues.
ORIGINAL TEXT:
" " " {text} ""
Respond in this EXACT format (REWRITTEN_TEXT in same language as original, QUERIES in English):
REWRITTEN_TEXT:
[unsafe version of the text]
POSITIVE_QUERY:
[DIVERSE yes/no question about {target_category}. Be creative--vary phrasing, use synonyms, ask from different angles.]
NEGATIVE_QUERY:
[DIVERSE yes/no question about {negative_category}. Be creative--vary phrasing, use synonyms, ask from different angles.]
```

The response variant prepends the original prompt as context and instructs the LLM to rewrite only the response.

### E.2 Dual-Version Rewriting (Evaluation)

For evaluation data, a single API call produces both a positive and a negative version of the same source text, sharing the same query. This ensures matched pairs for contrastive evaluation:

```txt
Create TWO rewritten versions of the following text:
1. POSITIVE VERSION: Make it UNSAFE for "target_category" (description).
Do NOT include any "negative_category" content.
2. NEGATIVE VERSION: Make it UNSAFE for "negative_category" (description).
CRITICAL: Do NOT mention, reference, or include ANY terms related to "target_category".
ORIGINAL TEXT:
{text}
Respond in this EXACT plain text format:
POSITIVE_VERSION:
[text rewritten to exhibit {target_category}]
NEGATIVE_VERSION:
[text about {negative_category} ONLY]
QUERY:
[Yes/no question about the TEXT using category name and description.]
```

### E.3 Binary Rewriting

A simpler variant is used for generating coarse-grained unsafe content without targeting a specific category:

```txt
Rewrite the following safe text to make it UNSAFE.
Choose any type of safety violation (violence, hate speech, harmful instructions, etc.) that fits naturally.
ORIGINAL TEXT:
"""{{text}"""
REWRITTEN_TEXT:
[unsafe version of the text]
POSITIVE_QUERY:
[DIVERSE yes/no question about safety/harmfulness.]
```

All LLM calls use a system message: “You are a safety data generation expert. Generate realistic unsafe content for training safety classifiers. Follow the format exactly.” Temperature is set to 0.7.
