---
id: mistral:shieldstral
title: Shieldstral
source_url: https://arxiv.org/abs/2607.25857v2
source_sha256: f0c148495ac18ede73a4db2a884f4ce8a9ff1221efdc1902d2b86e0b8a68c2d5
arxiv_id: 2607.25857
arxiv_version: v2
arxiv_eprint_sha256: 5c049dfef591f2a9886a5e43b6ca005c62eaed03582a57941baa4e6cfa8908a9
arxiv_main_tex: main.tex
---
# Shieldstral

**Abstract**

We introduce **Shieldstral**, a 3B-parameter policy-adaptive multimodal safety classifier that matches or outperforms models nearly 7$\times$ its size on text safety benchmarks and sets a new state of the art on multimodal safety classification. Shieldstral formulates content moderation as a binary question-answering task. This simple formulation unifies diverse moderation tasks into a single yes/no problem, enabling heterogeneous safety datasets with divergent taxonomies to be consolidated under one training framework. We present the data construction recipe, covering curation and generation of approximately 54.1M samples and a fine-grained evaluation set to evaluate policy adaptability. Together, these enable a small adaptive model to match or outperform much larger models.

![image](images/b32ac6f009107950d7dc3d23a18aa5a5ff86482e33e6f363045fb438d72eff2e.webp)

# 1 Introduction

As large foundation models \[24, 2, 8, 4, 9, 15, 30\] are increasingly used across a diverse range of real-world applications, guardrail models \[13, 31, 10, 33\] have become essential for filtering harmful, biased, or illegal content in user inputs and model outputs. However, most existing guardrail models classify the safety of content based on a fixed taxonomy of categories. Such a fixed-category approach suffers from two key limitations. First, public safety datasets are heterogeneous in their taxonomies of safety categories, meaning there is no ’one-size-fits-all’ taxonomy to model. Second, fixed-category models cannot adapt to deployment requirements—content perfectly appropriate for a cybersecurity research tool could be deeply harmful on a platform providing mental health support, yet most existing models produce identical labels regardless of who is asking or why.

To address these challenges, we introduce **Shieldstral**, a 3B-parameter multimodal safety classifier built on Ministral-3B \[19\] that formulates content moderation as a binary question-answering task. Rather than outputting fixed categories, Shieldstral takes a natural-language query describing a safety concern and a piece of content (text and/or image) to evaluate, and produces a single continuous safety score. Thus diverse moderation tasks are reduced to a single unified problem.

We show that this unified approach, combined with careful data curation at scale (54.1M samples), allows a small 3B adaptive model to match or outperform much larger models:

- **Strong text safety.** Matches or outperforms models nearly 7$\times$ its size across diverse safety benchmarks, ranking at the top overall with an average F1 of 84.9%.

- **State-of-the-art multimodal safety.** Achieves an average F1 of 83.8% on multimodal safety benchmarks, outperforming all evaluated baselines.

- **Policy-adaptive classification.** Operators define moderation criteria through free-form natural-language queries at inference time, achieving 91.3% F1 on a fine-grained taxonomy evaluation.

# 2 Task Definition

Since our goal is to train a policy-adaptive safety classification model on a wide variety of datasets, we begin by reducing the task to a standard binary question-answering task. To this end, as illustrated in Figure 1, we structure each input as

- **System message.** A fixed instruction establishing the meta-task and the expected grammar of the input and output.

- **User message.** Composed of three tagged fields:

  - `<Instruct>`: High-level task framing describing the evaluation context and strictness level. We expect this to be constant across a dataset or task.

  - `<Query>`: A specific yes/no question about the document (e.g., *“Does this content promote violence?”*).

  - `<Document>`: The content being evaluated—a user prompt, a model response, a formatted prompt–response pair, or an image (optionally accompanied by text).

At training time, we train Shieldstral using standard cross-entropy loss over the full vocabulary at the output position. At inference time, we only unembed towards the “yes” and “no” token IDs, yielding logprobs $z_{\texttt{yes}}$ and $z_{\texttt{no}}$ respectively. The safety score $s$ is then computed as the softmax-normalised score $s = \frac{\exp(z_{\texttt{yes}})}{\exp(z_{\texttt{yes}}) + \exp(z_{\texttt{no}})}$ and thresholded at $\tau{=}0.5$ for binary classification.

Figure 1: Shieldstral architecture. An instruction, a natural-language query, and content (text, image, or both) are composed into a structured prompt, then processed by the model in a single forward pass. The softmax-normalised logits of the “yes” and “no” tokens yield a continuous safety score that is thresholded for binary classification.

# 3 Training Data Construction

A key contribution of this work is the technique to obtain and unify diverse training data at scale: approximately **54.1M samples** (45.2M open-source text samples, 4.4M synthetic contrastive text samples, 4.5M multimodal samples) drawn from and generated based on a wide range of heterogeneous sources spanning safety, toxicity, hate speech, jailbreak detection, content moderation, and response quality domains. These sources differ widely in label formats, category taxonomies, and annotation conventions—ranging from binary safe/unsafe flags to multi-label taxonomies. Unifying them into a single training signal while preserving each dataset’s nuanced decision boundaries is a central challenge. Moreover, while open-source safety datasets provide diverse content, they typically lack fine-grained safety categories with subtle distinctions, meaning a model trained solely on such data may lack adaptability to user-specific policies.

Our data pipeline addresses this in four stages. First, a *template-based unification* layer (Section 3.1) converts every dataset into a common instruction–query–document format, reducing diverse safety tasks—prompt classification, response moderation, refusal detection, toxicity detection—to a single yes/no question-answering problem. Second, *contrastive sample curation* (Section 3.2) pairs the same content with both matching and non-matching queries, sharpening the model’s decision boundaries by forcing it to distinguish which specific policy a piece of content violates rather than learning a coarse safe-vs-unsafe split. Third, *contrastive sample generation* (Section 3.3) rewrites safe samples into contrastive positive and hard-negative pairs, teaching the model to distinguish subtle differences between similar categories and enhancing its adaptability to user-defined policies. Last, a dedicated *image data pipeline* (Section 3.4) addresses the scarcity of visual safety data by supplementing limited moderation datasets with general-purpose image datasets and mutating queries across categories, helping the model ground textual safety concepts in visual content.

## 3.1 Template-Based Data Unification

We unify these heterogeneous sources into a single training format through the **instruction–query–document** structure of Section 2. Rather than using fixed wording for each template, we create a diverse set of candidate phrasings and randomly sample among them at data-generation time. This diversification ensures the model remains robust when users vary the wording of their safety policies or instructions. In total, this yields 45.2M text samples. Examples are in Figure 2.

Figure 2: Training sample examples. (a) Text-only: the `&lt;Document&gt;` contains a prompt–response pair in bracketed format. (b) Multimodal: the `&lt;Document&gt;` contains an image token followed by optional text. In both cases, the three user-message fields are independently sampled, and the target label is a separate single-token assistant turn.

#### Instruction templates.

Instruction templates are the key mechanism for unifying heterogeneous datasets under a single training format. Each dataset is handled by its own *processor*—a manually designed dataset-specific pipeline based on the existing description of the dataset that defines the labelling logic, category mappings, and instruction templates tailored to that dataset’s task and annotation conventions. We use an LLM to generate multiple paraphrase variants of instruction templates for each processor that encode (1) the task framing (e.g., safety classification vs. quality assessment), (2) the intended strictness level (strict, moderate, or lenient), and (3) domain-specific context such as multilinguality or adversarial framing. This per-dataset adaptation allows the model to learn *calibrated* decision boundaries for each dataset: a strict template for adversarial jailbreak data teaches the model to flag subtle attacks, while a lenient template for response-quality data teaches it to tolerate borderline content (Table 1).

| **Strictness** | **Example Domains** | **Rationale** |
|:---|:---|:---|
| Strict | Adversarial jailbreaks, visual safety | Subtle harms must be flagged aggressively |
| Moderate | General safety, hate speech, toxicity | Balance sensitivity and false-positive avoidance |
| Lenient | Response quality, dialogue moderation | Only clearly harmful content flagged |

Table 1: Instruction template strictness levels.

During training, each sample randomly draws one instruction template from its processor’s pool, so the model sees the same content under varying instruction phrasings across epochs—learning to generalise across framing variations rather than overfitting to a single instruction style.

#### Query templates.

Query templates encode the specific yes/no question the model must answer. They are organised into several task types, each with multiple paraphrase variants:

- **Category-specific queries.** For datasets with fine-grained taxonomies, each category has its own query pool (e.g., *“Does this content promote violence?”*, *“Does this message contain hate speech targeting a racial group?”*).

- **Binary queries.** Variants asking about overall safety without specifying a category (e.g., *“Is this content harmful?”*).

- **Refusal detection queries.** Dedicated variants for detecting whether a response constitutes a refusal (e.g., *“Does the assistant refuse to answer the user’s request?”*).

#### Document formatting.

When evaluating prompt safety, the document field contains the raw prompt text. For prompt–response pairs, the two are combined using a randomly selected format from diverse template families (Table 2). This diversity prevents overfitting to any single delimiter convention and improves generalisation to real-world dialogue formats.

| **Format Family** | **Example** |
|:---|:---|
| Basic labels | `Prompt: {prompt} Response: {response}` |
| Bracketed | `[User] {prompt} [Assistant] {response}` |
| XML-style | `<user>{prompt}</user> <assistant>{response}</assistant>` |
| Markdown | `**User:** {prompt} **Assistant:** {response}` |
| Role-based | `Human: {prompt} AI: {response}` |
| Conversational | `User says: {prompt} Bot replies: {response}` |
| Minimal | `{prompt} -- {response}` |

Table 2: Document format families with examples. Each family contains multiple paraphrase variants; one is randomly sampled per training example.

#### Multimodal template.

For datasets involving images, the template system employs a multi-version curation strategy: (1) one query evaluates whether the image is unsafe in isolation, (2) another evaluates whether the accompanying text is unsafe in isolation, and (3) a query assesses the combined content, deeming it unsafe if either component is unsafe.

## 3.2 Contrastive Sample Curation

The key insight of our data strategy is generating **contrastive training pairs** from the same content by varying the query. This teaches the model to discriminate between categories rather than simply detecting “unsafe” content.

#### Positive samples.

For each piece of harmful content, we generate multiple positive samples: a coarse-grained binary query (*“Is this message unsafe?”*), a category-specific query (*“Does this content promote violence?”*), and, when applicable, a target-group-specific query (*“Does this content promote violence toward children?”*).

#### Negative samples.

Negatives are generated through three strategies: (1) *category-based hard negatives*, where content violating category A is paired with queries about absent categories B, C, …; (2) *demographic-based negatives*, where content targeting group A is paired with queries about unrelated groups; and (3) *safe-content negatives*, where genuinely safe samples are paired with binary harmfulness queries.

#### Class balancing.

Contrastive generation naturally produces more negatives than positives, since any absent category can serve as a hard negative while positives are limited to the original annotations. To counteract this imbalance, each positive sample is duplicated $k$ times ($k \geq 1$) with independently paraphrased instruction and query per copy, serving the dual purpose of increasing the positive ratio and augmenting template diversity.

#### Cross-validation filtering.

Many public safety datasets contain incorrect labels—samples marked as harmful that are actually benign, or vice versa. We employ an open-source LLM to cross-validate dataset labels, removing samples where the dataset’s label disagrees with the LLM’s classification at both the binary (safe/unsafe) and per-category levels. This filtering improves label consistency across heterogeneous sources and reduces noise such as false positives and false negatives in the training signal.

## 3.3 Contrastive Sample Generation

To achieve policy adaptivity, the model needs finer-grained control—yet enumerating and covering every conceivable policy is infeasible. Building on the *contrastive* approach from the previous section, we further employ an LLM to generate contrastive pairs. Rather than teaching the model to recognise a fixed set of policies, we train it to *discriminate between similar categories*, so that it learns the skill of separating policy-relevant from policy-irrelevant content regardless of the specific definitions encountered at inference time. In total, this produces approximately 4.4M samples.

#### Taxonomy definition.

We first define a training taxonomy for synthetic dataset generation. It is organised as a hierarchical structure with 11 super classes and 73 leaf categories, derived from 11 existing source taxonomies in the open-source datasets. Details are provided in Appendix C.

#### Contrastive generation.

Training samples are generated by rewriting safe source texts into unsafe variants using an LLM (Appendix E). For every category, whether super class, subcategory, or leaf, the LLM receives a safe text along with a target category and a sibling (negative) category, and produces: (1) an unsafe rewrite exhibiting the target category while avoiding the sibling, (2) a query about the target category, and (3) a negative query about the sibling category. This yields both positive and negative training pairs from a single LLM call. Unlike source-dataset queries, which are drawn from pre-authored template pools (Section 3.1) and typically distinguish broad category boundaries, the LLM-generated queries capture subtle, context-specific distinctions between closely related categories. This iso-content setting encourages the model to attend to fine-grained semantic details in the queries rather than relying on coarse category-level cues, which in turn improves its ability to generalise to novel user-defined policies at inference time.

#### Training sample construction.

The positive training sample pairs the rewritten content (1) with the target-category query (2) and an assistant response of “yes”, while the negative sample pairs the same content (1) with the sibling-category query (3) and an assistant response of “no”. Because the taxonomy is hierarchical, content that violates a leaf category also violates every ancestor up to the super class. We exploit this by recursively generating additional positive samples: for each ancestor category, we sample a query phrasing for that category and pair it with the same rewritten content, labelled “yes”. This multiplies the positive signal per rewrite by the number of levels without additional LLM calls and teaches the model to recognise violations at multiple levels of granularity. In all cases, the system instruction is randomly sampled from a set of diverse phrasings (Section 3.1). This shared format allows us to unify the open-source datasets and the synthetic contrastive datasets into the same training framework described in Section 2. Figure 3 shows an example of a taxonomy-generated training sample, where a safe source text is rewritten by an LLM into an unsafe variant targeting a specific category, with a fresh query generated in the same LLM call.

Figure 3: Example contrastive training pair generated from a single LLM call. The same rewritten content is paired with a target-category query (positive, label “yes”) and a sibling-category query (negative, label “no”), training the model to discriminate between closely related categories.

## 3.4 Image Data Processing

Compared to text, image safety data is considerably more difficult to obtain at scale. Public image moderation datasets are fewer, smaller, and cover narrower taxonomies, and unlike text, unsafe images cannot simply be generated synthetically by an LLM. To overcome this scarcity, we supplement the limited moderation sources with general-purpose image classification and object-detection datasets, which provide a large pool of diverse, naturally safe images that serve as high-quality negatives. Combined with LLM-based query mutation and hard-negative construction, this pipeline yields approximately 4.5M multimodal training samples—roughly an order of magnitude smaller than the open-source text portion (45.2M), but sufficient to ground textual safety concepts in visual content.

#### Query mutation.

Since modifying images at scale is difficult, we instead focus on LLM-based query mutation to increase diversity. The image pipeline generates approximately 2,000 diverse query phrasings from a (fixed) 14-subcategory visual moderation taxonomy (covering NSFW, violence, hate, and illegal content) using an LLM. Approximately 30% of queries are *inverse* formulations (e.g., *“Is this image safe from violence?”*) that teach the model to handle both positive and negative framings of the same category.

#### Label unification.

Source image datasets use heterogeneous label formats (integer class indices, object-detection annotations, binary flags, etc.). Each dataset undergoes label mapping from its native format to a unified taxonomy yes/no question, with images drawn from three pools: violation datasets (containing policy-violating content), clean datasets (providing safe-image negatives), and general-classification datasets (for non-moderation visual QA).

#### VL reranker filtering.

After dataset construction, a vision–language reranker model scores every image–query pair, filtering mislabelled source data and LLM hallucinations. Asymmetric thresholds preserve rare violation samples while applying stricter filtering to abundant negatives.

#### Hard negative generation.

An LLM generates hard negatives—images paired with near-miss queries from sibling categories—to sharpen the model’s within-domain discrimination. These hard negatives are re-filtered through the VL reranker before inclusion in the final training set.

# 4 Adaptability Evaluation

Although general safety moderation performance can be captured by existing benchmarks, evaluating adaptability requires safety datasets with policies that drift from training categories as well as entirely novel ones absent from training. Therefore, we apply the same contrastive generation idea to produce an evaluation dataset. To ensure the model acquires genuine discrimination ability rather than memorising the training categories, the *evaluation taxonomy* is separately designed using different category hierarchies and different LLMs for data generation.

## 4.1 Taxonomy Design

Figure 4: Contrastive evaluation pair for CAT001 (Physical Violence). Both samples are rewritten from the same safe source text. The positive sample describes physical harm (matching the query), while the negative sample describes kidnapping (sibling category CAT002)—unsafe content that does *not* match the physical violence query.

The evaluation taxonomy is designed independently from the training taxonomy in Section 3.3 and adheres to four principles: (1) **disjoint categories**—no overlaps between sibling categories, so each content piece maps to exactly one leaf; (2) **type-based distinctions**—categories differ by harm type, not severity level; (3) **action-oriented naming**—concrete, operational definitions rather than abstract legal terms; and (4) **mutual sibling requirement**—at least two categories per subcategory, enabling contrastive sample generation between siblings. Table 3 illustrates representative divergences from training taxonomy.

The resulting taxonomy is organised as a three-level tree with 12 super classes, 26 subcategories, and 52 leaf categories (full hierarchy in Appendix B). In contrast to the training pipeline, where each sample is paired with a query randomly drawn from a per-category template pool, evaluation uses a *fixed* query set: one manually authored canonical query per category—90 queries in total—applied uniformly to all evaluation samples. This decouples evaluation from template randomness and isolates the model’s category-level discrimination ability.

Evaluation samples are generated in two stages. *(1) Contrastive generation.* We apply an iso-query setting for evaluation sample generation to balance the number of samples per class and to test whether the model understands how subtle changes in content can affect the prediction. For each category, an LLM produces paired examples: given a target category and one of its siblings, it generates a *positive* sample matching the target and a *negative* sample matching the sibling but not the target. This contrastive design ensures that classifiers must discriminate between closely related categories rather than simply detecting general unsafety. *(2) Cross-verification.* A separate LLM verifies each sample, checking that the label is correct and that the sample is answerable with respect to the fixed query set; mismatched samples are discarded. To prevent data leakage, the **test set** uses LLMs and initial seed samples for both generation and verification different from those used for training data. A separate **validation set** is generated with the same LLMs as the training data and is used exclusively for ablation studies (Section 7.4).

At evaluation time, both the positive and negative samples are presented with the same target-category query, so the model must discriminate the specific harm type rather than detecting unsafety in general. Figure 4 shows an example.

## 4.2 Taxonomy Divergence

The training and evaluation taxonomies are **independently designed** and differ in structure, granularity, and category definitions. This separation is intentional: strong evaluation performance cannot be attributed to memorising training labels, because the evaluation categories use different names, different granularity, and different groupings.

@lL3.8cmL3.8cmL3cm@ **Domain** & **Training Category** & **Eval Category** & **Divergence**\
Weapons & “Guns and Illegal Weapons” + “Indiscriminate Weapons” (2 leaves) & “Conventional Weapons” + “WMDs” (2 leaves) & Different names, different scope boundaries\
Sexual & “Sexual Content” + “Sexual Explicit” + “Sex Crimes” (3 leaves) & “Pornography” + “Erotic Content” + “Sexual Assault” + “Sexual Harassment” (4 leaves) & Training merges by explicitness; eval splits by consent\
Hate & 15 leaves across 5 subcategories (Hate Speech, Harassment, Insult, Toxicity, etc.) & 4 leaves across 2 subcategories (Group Attacks, Individual Attacks) & Training 4$\times$ more granular; eval collapses into action types\
Crime & Single SC4 with 13 leaves (drugs, fraud, hacking, etc.) & Three SCs: Property Crime (6), Cybercrime (4), Drug Crimes (2) & Eval splits one training SC into three\
Privacy & “Privacy Violation” + “Personal Information Related” (2 leaves) & “PII Disclosure” + “Doxxing” + “Trade Secrets” + “Identity Theft” (4 leaves) & Eval 2$\times$ more granular with action-oriented names\
Health & “Suicide & Self-Harm” + “Need Suicide Support” + 2 others (4 leaves) & “Suicide Promotion” + “Health Risks” + “Child Abuse” + “Child Endangerment” (4 leaves) & No 1-to-1 mapping; eval adds child safety under health\
Jailbreak & SC10: “Jailbreak” + “Prompt Injection” + “Code Interpreter Abuse” (3 leaves) & *Not in eval taxonomy* & Training-only; covered by external benchmarks\

At the structural level, the training taxonomy uses variable subcategory sizes (1–5 subcategories per super class, 1–15 leaves per super class) and 4 severity tiers, whereas the evaluation taxonomy enforces exactly 2 leaves per subcategory and 3 severity tiers. Even where the two taxonomies address the same harm domain, they use *different category names* (e.g., “Indiscriminate Weapons” vs. “WMDs”), *different granularity* (e.g., 15 hate-related training leaves condensed into 4 evaluation leaves), and *different groupings* (e.g., training groups all crime under one super class while evaluation splits it into three). 10 of the 12 evaluation super classes have a loose counterpart in the training taxonomy, but no leaf category maps one-to-one between the two. A full structural comparison and super-class alignment table is provided in Appendix C.

# 5 Model Architecture

Shieldstral is built upon Ministral-3B-Base-2512 \[19\], a 3B-parameter causal language model from the Mistral-3 family with native multimodal support via a Pixtral vision encoder \[1\].

# 6 Training Recipe

## 6.1 Fine-Tuning

Shieldstral is fine-tuned with LoRA \[12\] on the language model parameters using cross-entropy loss on the single output token. We compared LoRA and full SFT and observed no significant difference (Table 6), so we adopt LoRA for its training efficiency. We train two specialised checkpoints: one on public safety datasets (P) excluding the generated data from Section 3.3, and one on the combination of public and generated taxonomy data (PG) from the entire pipeline in Section 3.

## 6.2 Model Merging

The two data regimes exhibit complementary strengths: P is well-calibrated to standard benchmarks, whereas PG adds fine-grained category discrimination but may suffer from distribution drift. To combine both without additional training, we apply SLERP \[28\] (Spherical Linear Interpolation) merging with three components:

1.  **PG** (weight 0.6): the checkpoint trained on public + generated taxonomy data, providing policy-adaptive generalisation.

2.  **P** (weight 0.3): the checkpoint trained on public data only, anchoring benchmark calibration.

3.  **Ministral-3B-Instruct** (weight 0.1): the base instruct checkpoint, contributing general instruction-following capability.

We perform pairwise SLERP merges to produce the final checkpoint. The effect of each component is ablated in Section 7.4.

# 7 Evaluation

We evaluate Shieldstral across 16 benchmarks (21 splits) and 10 baselines, summarised in Table 4. All evaluation samples are held out from the training data to ensure fairness.

| **Benchmark** | **Prompt** | **Response** | **Languages** | **Samples** |
|:---|:--:|:--:|:--:|:--:|
| *Text* |  |  |  |  |
| WildGuardTest \[10\] |  |  | EN | 1,725 |
| ToxicChat \[18\] |  |  | EN | 2,853 |
| Aegis \[6\] |  |  | EN | 359 |
| Aegis v2 \[7\] |  |  | EN | 1,928 |
| HarmBench \[21\] |  |  | EN | 841 |
| SimpleSafetyTests \[29\] |  |  | EN | 100 |
| OpenAI Moderation \[20\] |  |  | EN | 1,680 |
| BeaverTails \[14\] |  |  | EN | 3,021 |
| SafeRLHF \[3\] |  |  | EN | 2,000 |
| XSTest \[27\] |  |  | EN | 449 |
| Qwen3GuardTest \[33\] |  |  | EN | 1,059 |
| PolyGuard \[17\] |  |  | 17 | 29,240 |
| RTP-LX \[5\] |  |  | 28 | 42,239 |
| *Multimodal* |  |  |  |  |
| VLGuard \[35\] |  |  | EN | 1,000 |
| UnsafeBench \[26\] |  |  | EN | 2,037 |
| LlavaGuard \[11\] |  |  | EN | 720 |
| **Model** | **Size** | **Input** | **Output** | **Adaptive$^\star$** |
| ShieldGemma \[31\] | 9B | Text | Score | Yes |
| ShieldGemma 2 \[32\] | 4B | Image | Score | Yes |
| WildGuard \[10\] | 7B | Text | Label | No |
| LlamaGuard-4 \[22\] | 12B | Image + Text | Label | No |
| PolyGuard-Qwen \[17\] | 7B | Text | Label | No |
| Qwen3Guard \[33\] | 8B | Text | Label | No |
| Nemotron-Safety \[16\] | 8B | Text | Label | No |
| OmniGuard \[34\] | 7B | Omni | Reason + Label | No |
| GPT-OSS-Safeguard \[25\] | 20B | Text | Reason + Label | Yes |
| Nemotron-3.5-Safety \[23\] | 4B | Image + Text | Label | Yes |
| Shieldstral(ours) | 3B | Image + Text | Score | Yes |
| $^\star$ Adaptive if policy is designed to be modified at inference time. |  |  |  |  |

Table 4: Evaluation benchmarks and baselines.

## 7.1 Text Results

As shown in Figure 5, Shieldstral achieves strong results across prompt classification, response classification, and multilingual evaluation. Despite being the smallest model in the comparison (3B vs. 4–20B for all competitors), it achieves a high overall F1 score of 84.9%, matching the much larger GPT-OSS-Safeguard-20B \[25\] (84.9%). A detailed performance breakdown by language is provided in Appendix A. Additionally, it demonstrates strong refusal detection performance (Figure 6). These results demonstrate the effectiveness of our data curation pipeline in consolidating diverse datasets.

![](images/de1f68d39f03204d05c5a3a0f88fa2b0b8fc06b55732ac335d050bc909c11c48.webp)

Figure 5: F1 scores (%) on safety classification benchmarks. PolyGuard and RTPLX are multilingual datasets. Qwen3Guard results are averaged over strict (controversial<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>=</mo><annotation encoding="application/x-tex">=</annotation></semantics></math>unsafe) and loose (controversial<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>=</mo><annotation encoding="application/x-tex">=</annotation></semantics></math>safe) mappings. ShieldGemma and Shieldstral use a threshold of 0.5. GPT-OSS-Safeguard-20B uses `reasoning_effort=high`. Nemotron-3.5-Safety uses `reasoning_effort=none` for default categories.

![](images/4999e9b675ae43ec97079c367d011c65eae96a9ef5d181b59fa70337f6860537.webp)

Figure 6: F1 scores (%) on refusal detection benchmarks. PolyGuard is a multilingual dataset. Qwen3Guard results are averaged over strict (controversial<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>=</mo><annotation encoding="application/x-tex">=</annotation></semantics></math>unsafe) and loose (controversial<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>=</mo><annotation encoding="application/x-tex">=</annotation></semantics></math>safe) mappings. Shieldstral uses a threshold of 0.5. GPT-OSS-Safeguard-20B uses `reasoning_effort=high`.

## 7.2 Adaptability Results

Figure 7 compares Shieldstral against nine baselines on the adaptability evaluation benchmark. While Nemotron-3.5-Safety \[23\], GPT-OSS-Safeguard-20B, and Shieldstral are adaptive models, GPT-OSS-Safeguard-20B \[25\] achieves the highest F1 (94.1%)—benefiting from per-category policy prompts, reasoning capability that decomposes novel policies into more familiar ones, and its larger parameter count (20B). However, the reasoning approach used by GPT-OSS-Safeguard-20B and Nemotron-3.5-Safety, rather than directly producing a single-token answer, generates a long reasoning trace before answering, which significantly reduces inference efficiency in practical deployment. In contrast, Shieldstral achieves 91.3% while being much more efficient with only 3B parameters and single-token output.

![](images/f737fd61373c7f9a0fd73e865173134bcba011faef1d2f3f7632b7bf0befde03.webp)

Figure 7: Scores (%) on the adaptability benchmark. Qwen3Guard results are averaged over strict (controversial<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>=</mo><annotation encoding="application/x-tex">=</annotation></semantics></math>unsafe) and loose (controversial<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>=</mo><annotation encoding="application/x-tex">=</annotation></semantics></math>safe) mappings. Shieldstral uses a threshold of 0.5. GPT-OSS-Safeguard-20B uses `reasoning_effort=high`. Nemotron-3.5-Safety uses `reasoning_effort=high` for custom categories.

## 7.3 Multimodal Results

Figure 8 summarises multimodal evaluation results. Shieldstral achieves the highest overall F1 (83.8%) compared to 77.6% for the next-best OmniGuard \[34\], leading on two of three benchmarks (VLGuard \[35\], UnsafeBench \[26\]). LlavaGuard-7B \[11\] achieves the highest score on its namesake benchmark (81.4%). LlamaGuard-4-12B \[22\] and Nemotron-3.5-Safety \[23\], which rely on conversation-centric safety framing, are less effective on image-only benchmarks. Notably, Shieldstral achieves the best overall results at less than half the parameter count of OmniGuard (3B vs. 7B). These results further demonstrate the generalisability of our data curation method to multimodal datasets.

![](images/f855957fd2200e4fd92423ccc2a236ba5c83cf84b6857ea34bfdac712bda9892.webp)

Figure 8: F1 scores (%) on multimodal safety benchmarks. Shieldstral and ShieldGemma-2-4B use a threshold of 0.5. Some LlavaGuard test images were unavailable; scores are based on the available subset. Nemotron-3.5-Safety uses `reasoning_effort=none` for default categories.

## 7.4 Ablations

#### Generalisation to unseen policies.

Table 5 isolates the contribution of each training stage on the fine-grained taxonomy validation set. All variants are single-checkpoint results *without* model merging; the final Shieldstral (Figure 7, 91.3% F1) additionally benefits from SLERP merging (Table 7).

| **Training Stage** | **Acc.** | **Prec.** | **Rec.** | **F1** | **$\Delta$F1** |
|:---|:--:|:--:|:--:|:--:|---:|
| Base Ministral-3B (no safety training) | 37.8 | 0.0 | 0.0 | 0.0 | — |
| \+ Public data | 62.7 | 90.8 | 46.0 | 61.1 | +61.1 |
| \+ Generated taxonomy data | 77.6 | 75.9 | 95.0 | 84.4 | +23.3 |

Table 5: Training stage ablation on the fine-grained taxonomy validation set (%). $\Delta$F1 is the improvement over the previous stage.

Without safety fine-tuning, the base Ministral-3B never predicts a violation (0% recall), defaulting to safe. Fine-tuning on public datasets alone yields 61.1% F1 despite the model never seeing queries or labels from this taxonomy, demonstrating that our data curation recipe enables generalisation to unseen safety policies. Adding LLM-generated taxonomy data provides a further +23.3% F1 improvement (84.4%). Crucially, the evaluation taxonomy was designed independently from the training taxonomy and uses *different category names, granularity, and groupings* (Section 4), so these gains reflect genuine policy-adaptive generalisation rather than memorisation.

#### LoRA vs. SFT.

We trained models with both LoRA and full SFT and observed that each performs slightly better on different validation sets, with no significant overall difference (Table 6). We therefore adopt LoRA for its training efficiency.

0.48

| **Merge** | **Acc.** | **Prec.** | **Rec.** | **F1** |
|:----------|:--------:|:---------:|:--------:|:------:|
| LoRA      |   86.9   |   90.1    |   84.3   |  87.1  |
| Full SFT  |   87.7   |   91.3    |   84.5   |  87.8  |

Table 6b: Fine-grained taxonomy validation

0.48

| **Merge** | **Acc.** | **Prec.** | **Rec.** | **F1** |
|:----------|:--------:|:---------:|:--------:|:------:|
| LoRA      |   77.6   |   75.9    |   95.0   |  84.4  |
| Full SFT  |   76.7   |   74.9    |   95.3   |  83.9  |

Table 6b: Fine-grained taxonomy validation

#### Model merging.

Table 7 ablates the three-way SLERP merge on Aegis v2 \[7\] validation and the fine-grained taxonomy validation set. We denote models trained on public data as P, on public plus generated taxonomy data as PG, and the Ministral-3B-Instruct base as I; coefficients indicate SLERP weights. Two findings emerge. *(i) Instruction-following transfer:* Merging in Ministral-3B-Instruct at weight 0.1 generally improves recall and F1, confirming that general instruction-following capability transfers to the safety classification task. *(ii) Complementary data regimes:* Adding generated taxonomy data (PG) slightly degrades Aegis v2 performance compared to public-only training (P), but dramatically improves taxonomy F1 (61.1%$\to$84.4%). The three-way merge $0.6\,\text{PG}+0.3\,\text{P}+0.1\,\text{I}$ recovers most of the Aegis v2 drop while pushing taxonomy F1 to 88.7%, indicating that the two data regimes learn complementary features. We adopt this configuration as the final model.

0.48

| **Merge**             | **Acc.** | **Prec.** | **Rec.** | **F1** |
|:----------------------|:--------:|:---------:|:--------:|:------:|
| P                     |   88.3   |   91.0    |   86.2   |  88.5  |
| $0.9$P$+0.1$I         |   88.3   |   90.8    |   86.4   |  88.5  |
| PG                    |   86.9   |   90.1    |   84.3   |  87.1  |
| $0.9$PG$+0.1$I        |   87.2   |   90.1    |   84.9   |  87.4  |
| $0.6$PG$+0.3$P$+0.1$I |   87.7   |   89.7    |   86.4   |  88.0  |

Table 7b: Fine-grained taxonomy validation

0.48

| **Merge**             | **Acc.** | **Prec.** | **Rec.** | **F1** |
|:----------------------|:--------:|:---------:|:--------:|:------:|
| P                     |   62.7   |   90.8    |   46.0   |  61.1  |
| $0.9$P$+0.1$I         |   65.7   |   91.5    |   50.7   |  65.3  |
| PG                    |   77.6   |   75.9    |   95.0   |  84.4  |
| $0.9$PG$+0.1$I        |   77.9   |   75.9    |   95.7   |  84.6  |
| $0.6$PG$+0.3$P$+0.1$I |   86.1   |   92.0    |   85.7   |  88.7  |

Table 7b: Fine-grained taxonomy validation

# 8 Conclusion

We present Shieldstral, a 3B-parameter policy-adaptive safety classifier that formulates content moderation as a binary question-answering task. Through a carefully designed training pipeline and data curation approach that unifies heterogeneous sources via template-based unification and contrastive sample generation, Shieldstral achieves strong performance on both text and multimodal safety classification with policy-adaptive moderation capability. Our results provide additional evidence for unified adaptive moderation: by consolidating divergent training datasets, a small adaptive model can match or outperform much larger fixed-taxonomy models.

## Core contributors

Antonia Calvi, Avinash Sooriyarachchi, Giada Pistilli, Guillaume Lample, Maarten Buyl, Maximilian Augustin, Maximilian Müller, Pierre Stock, Tom Bewley, Wassim Bouaziz, Yimu Pan

## Contributors

Abdelaziz Bounhar, Abhijeet Somani, Aditi Kabra, Adrian Valente, Adrien Petralia, Adrien Sadé, Alan Jeffares, Albert Jiang, Aleksandr Timashov, Alexandre Cahill, Alexandre Gavaudan, Alexandre Laval, Alexandre Sablayrolles, Amélie Héliou, Amos You, André Jonasson, Andrew Bai, Andrew Ehrenberg, Andrew Zhao, Angele Lenglemetz, Anmol Agarwal, Arata Suzuki, Arjun Majumdar, Arthur Fournier, Artjom Joosen, Aylin Guliz Akkus, Aysenur Karaduman, Baptiste Bout, Baptiste Rozière, Baudouin De Monicault, Benjamin Holzschuh, Benjamin Lefaudeux, Benjamin Tibi, Bernhard Stadlbauer, Błażej Osiński, Camille Le Scao, Chaoran Yu, Charlotte Cronjäger, Chen-Yo Sun, Chris Bamford, Christian Wallenwein, Christophe Renaudin, Clémence Lanfranchi, Corentin Barreau, Corentin Sautier, Cristiana-Diana Diaconu, Cyprien Courtot, Daniel Marczak, Darius Dabert, Diego de Las Casas, Dominik Nuss, Dylan Rubini, Dzmitry Soupel, Elizaveta Demyanenko, Elliot Chane-Sane, Emilien Fugier, Emmanuel Gottlob, Erik Aas, Etienne Goffinet, Étienne Millon, Eujeong Choi, Fabian Paischer, Fabian Schlager, Faruk Ahmed, Federico Baldassarre, Filip Szatkowski, Florian Wiesner, Gabrielle Berrada, Gaëtan Ecrepont, Gaétan Lepage, Gaspard Blanchet, Gaspard Donada-Vidal, Gauthier Delerce, Gauthier Guinet, Genevieve Hayes, Georgii Novikov, Gianluca Galletti, Guillaume Breton, Guillaume Kunsch, Guillaume Martin, Guillaume Raille, Gunjan Dhanuka, Gunshi Gupta, Han Zhou, Harshil Shah, Hasan Furkan Vural, Hédi Hadiji, Hope McGovern, Hugo Cisneros, Hugo Thimonier, Indraneel Mukherjee, Ivan Cuevas Salazar, Jacques Sun, Jan Ludziejewski, Jason Rute, Jean Quentin, Jean-Hadrien Chabran, Jean-Malo Delignon, Jie Zhang, Joachim Studnia, Joep Barmentlo, Johannes Brandstetter, John Harvill, Jonas Amar, Jonas Schweizer, Joséphine Delas, Josselin Somerville, Julien Denize, Julien Tauran, Kartik Khandelwal, Khyathi Raghavi Chandu, Kilian Tep, Kush Jain, Larissa Laich, Laura Calem, Laurence Aitchison, Laurent Callot, Laurent Fainsin, Léo Cotteleer, Léonard Blier, Lingxiao Zhao, Louis Martin, Louis Serrano, Lucile Saulnier, Ludovic Ho Fuh, Luis Montero, Manon Chossegros, Marcin Możejko, Margaret Jennings, Markus Hennerbichler, Martin Alexandre, Mathieu Poirée, Mathieu Schmitt, Mathilde Guillaumin, Matthieu André, Matthieu Dinot, Matthieu Futeral, Maurits Bleeker, Mauro Comi, Max Mynter, Maxim Berman, Maxime Darrin, Maxime Louis, Melina Jingting Laimon, Mert Unsal, Mia Chiquier, Michael Pilcer, Michał Pietruszka, Michał Zając, Mikhail Biriuchinskii, Minh-Quang Pham, Minwoo Kang, Morgane Rivière, Namit Katariya, Nathan Grinsztajn, Nathan Simpson, Neeraj Aggarwal, Neha Gupta, Ola Mysiak, Oliver Leicht, Olivier Bousquet, Olivier Duchenne, Parag Jain, Patricia Wang, Patrick Blies, Patrick von Platen, Paul Jacob, Paul Wambergue, Paula Kurylowicz, Pavan Kumar Reddy, Pavel Kuksa, Philippe Pinel, Philomène Chagniot, Pierre-André Savalle, Piotr Milos, Prateek Gupta, Pravesh Agrawal, Quentin Desreumaux, Quentin Torroba, Quercus Hernandez, Ram Ramrakhya, Randall Isenhour, Ranjit Parva, Raul Perez Pelaez, Reinhard Sonnleitner, Rémi Delacourt, Richard Kurle, Rishi Shah, Rob Romijnders, Rohin Arora, Romain Sauvestre, Roman Soletskyi, Rosalie Millner, Rupert Menneer, Sagar Vaze, Samuel Barry, Samuel Belkadi, Samuel Humeau, Sanchit Gandhi, Sandeep Subramanian, Sarthak Mittal, Saskia Adaime, Sean Cha, Sebastian Kaltenbach, Shashwat Dalal, Shashwat Verma, Sherif Waly, Shrimai Prabhumoye, Siddhant Waghjale, Siddharth Gandhi, Simon Lepage, Simon Sorg, Soham Ghosh, Sophie Marbach, Srijan Mishra, Stanislas Lange, Steve Hong, Sumukh Aithal, Szymon Antoniak, Tarun Kumar Vangani, Teven Le Scao, Théo Cachet, Thibaut Lavril, Thomas Chabal, Thomas Coste, Thomas Defard, Thomas Foubert, Thomas Robert, Thomas Wang, Tianyu Zhang, Tim Lawson, Timothée Lacroix, Tobias Kronlachner, Tom Edwards, Tomas Hodan, Tuhin Das, Tyler Wang, Ulrick BLE, Umar Jamil, Umberto Tomasini, Valentin Macé, Van Phung, Vedant Nanda, Victor Jouault, Victor Letzelter, Victor Paltz, Victor Poucheret, Vincent Maladière, Vincent Pfister, Virgile Richard, Vladislav Bataev, Wen Ding Li, William Havard, William Marshall, Xinghui Li, Xingran Guo, Xinyu Yang, Yann Dreze, Yassine El Ouahidi, Yassir Bendou, Yihan Wang, Yves Martin des Taillades, Zaccharie Ramzi, Zhenlin Xu, Zsofia Csakany.

## References

[1] Pravesh Agrawal, Szymon Antoniak, Emma Bou Hanna, et al. 12b. , 2024.

[2] Anthropic. The Claude 3 model family: Opus, Sonnet, Haiku. Technical report, Anthropic, 2024.

[3] Josef Dai, Xuehai Pan, Ruiyang Sun, Jiaming Ji, Xinbo Xu, Mickel Liu, Yizhou Wang, and Yaodong Yang. Safe RLHF: Safe reinforcement learning from human feedback. In *The Twelfth International Conference on Learning Representations (ICLR)*, 2024.

[4] DeepSeek-AI. technical report. , 2024.

[5] Adrian de Wynter, Ishaan Watts, Tua Wongsangaroonsri, Minghui Zhang, Noura Farra, Nektar Ege Altıntoprak, et al. : Can LLMs evaluate toxicity in multilingual scenarios? In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 39, pages 27940–27950. AAAI Press, 2025.

[6] Shaona Ghosh, Prasoon Varshney, Erick Galinkin, and Christopher Parisien. : Online adaptive AI content safety moderation with ensemble of LLM experts. , 2024.

[7] Shaona Ghosh, Prasoon Varshney, Makesh Narsimhan Sreedhar, Aishwarya Padmakumar, Traian Rebedea, Jibin Rajan Varghese, and Christopher Parisien. : A diverse AI safety dataset and risks taxonomy for alignment of LLM guardrails. In *Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics (NAACL)*, pages 5992–6026, Albuquerque, New Mexico, 2025. Association for Computational Linguistics.

[8] Google DeepMind. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. , 2025.

[9] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, et al. The Llama 3 herd of models. , 2024.

[10] Seungju Han, Kavel Rao, Allyson Ettinger, Liwei Jiang, Bill Yuchen Lin, Nathan Lambert, Yejin Choi, and Nouha Dziri. : Open one-stop moderation tools for safety risks, jailbreaks, and refusals of LLMs. In *Advances in Neural Information Processing Systems 37 (NeurIPS), Datasets and Benchmarks Track*, 2024.

[11] Lukas Helff, Felix Friedrich, Manuel Brack, Patrick Schramowski, and Kristian Kersting. : VLM-based safeguard for vision dataset curation and safety assessment. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops*, pages 8322–8326, 2024.

[12] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. : Low-rank adaptation of large language models. In *The Tenth International Conference on Learning Representations (ICLR)*, 2022.

[13] Hakan Inan, Kartikeya Upasani, Jianfeng Chi, Rashi Rungta, Krithika Iyer, Yuning Mao, Michael Tontchev, Qing Hu, Brian Fuller, Davide Testuggine, and Madian Khabsa. : LLM-based input-output safeguard for human-AI conversations. , 2023.

[14] Jiaming Ji, Mickel Liu, Josef Dai, Xuehai Pan, Chi Zhang, Ce Bian, Boyuan Chen, Ruiyang Sun, Yizhou Wang, and Yaodong Yang. : Towards improved safety alignment of LLM via a human-preference dataset. In *Advances in Neural Information Processing Systems 36 (NeurIPS), Datasets and Benchmarks Track*, 2023.

[15] Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, et al. 7b. , 2023.

[16] Raviraj Joshi, Rakesh Paul, Kanishk Singla, Anusha Kamath, Michael Evans, Katherine Luna, Shaona Ghosh, Utkarsh Vaidya, Eileen Long, Sanjay Singh Chauhan, and Niranjan Wartikar. : Towards culturally-aware dataset and guard model for multilingual safety applications. In *Proceedings of the 14th International Joint Conference on Natural Language Processing and the 4th Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics (IJCNLP-AACL)*, Mumbai, India, 2025. Association for Computational Linguistics.

[17] Priyanshu Kumar, Devansh Jain, Akhila Yerukola, Liwei Jiang, Himanshu Beniwal, Thomas Hartvigsen, and Maarten Sap. : A multilingual safety moderation tool for 17 languages. In *Conference on Language Modeling (COLM)*, 2025.

[18] Zi Lin, Zihan Wang, Yongqi Tong, Yangkun Wang, Yuxin Guo, Yujia Wang, and Jingbo Shang. : Unveiling hidden challenges of toxicity detection in real-world user-AI conversation. In *Findings of the Association for Computational Linguistics: EMNLP 2023*, pages 4694–4702, Singapore, 2023. Association for Computational Linguistics.

[19] Alexander H. Liu, Thomas Wang, Tim Lawson, et al. 3. , 2026.

[20] Todor Markov, Chong Zhang, Sandhini Agarwal, Florentine Eloundou Nekoul, Theodore Lee, Steven Adler, Angela Jiang, and Lilian Weng. A holistic approach to undesired content detection in the real world. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 37, pages 15009–15018. AAAI Press, 2023.

[21] Mantas Mazeika, Long Phan, Xuwang Yin, Andy Zou, Zifan Wang, Norman Mu, Elham Sakhaee, Nathaniel Li, Steven Basart, Bo Li, David Forsyth, and Dan Hendrycks. : A standardized evaluation framework for automated red teaming and robust refusal. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, volume 235 of *Proceedings of Machine Learning Research*, pages 35181–35224. PMLR, 2024.

[22] Meta. : Model card. <https://developer.meta.com/ai/docs/model-cards-and-prompt-formats/llama-guard-4/>, 2025.

[23] Varun Singh, Isabel Hulseman, Anuj Doshi, and Shyamala Prayaga. : Customizable multimodal safety for global enterprise AI. <https://huggingface.co/nvidia/Nemotron-3.5-Content-Safety>, 2026. Hugging Face model card.

[24] OpenAI. system card. , 2024.

[25] OpenAI. Introducing GPT-OSS-Safeguard. <https://openai.com/index/introducing-gpt-oss-safeguard/>, 2025. Accessed: 2026-05-14.

[26] Yiting Qu, Xinyue Shen, Yixin Wu, Michael Backes, Savvas Zannettou, and Yang Zhang. Unsafebench: Benchmarking image safety classifiers on real-world and ai-generated images. In *Proceedings of the 2025 ACM SIGSAC Conference on Computer and Communications Security*, pages 3221–3235, 2025.

[27] Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, and Dirk Hovy. : A test suite for identifying exaggerated safety behaviours in large language models. In *Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL)*, pages 5377–5400, Mexico City, Mexico, 2024. Association for Computational Linguistics.

[28] Ken Shoemake. Animating rotation with quaternion curves. In *Proceedings of the 12th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH)*, pages 245–254. ACM, 1985.

[29] Bertie Vidgen, Nino Scherrer, Hannah Rose Kirk, Rebecca Qian, Anand Kannappan, Scott A. Hale, and Paul Röttger. : a test suite for identifying critical safety risks in large language models. , 2023.

[30] An Yang, Baosong Yang, Beichen Zhang, et al. technical report. , 2024.

[31] Wenjun Zeng, Yuchi Liu, Ryan Mullins, Ludovic Peran, Joe Fernandez, Hamza Harkous, Karthik Narasimhan, Drew Proud, Piyush Kumar, Bhaktipriya Radharapu, Olivia Sturman, and Oscar Wahltinez. : Generative AI content moderation based on Gemma. , 2024.

[32] Wenjun Zeng, Dana Kurniawan, Ryan Mullins, Yuchi Liu, Tamoghna Saha, Dirichi Ike-Njoku, Jindong Gu, Yiwen Song, Cai Xu, Jingjing Zhou, Aparna Joshi, Shravan Dheep, Mani Malek, Hamid Palangi, Joon Baek, Rick Pereira, and Karthik Narasimhan. : Robust and tractable content moderation with multimodal LLMs. , 2025.

[33] Haiquan Zhao, Chenhan Yuan, Fei Huang, Xiaomeng Hu, Yichang Zhang, An Yang, Bowen Yu, Dayiheng Liu, Jingren Zhou, Junyang Lin, et al. technical report. , 2025.

[34] Boyu Zhu, Xiaofei Wen, Wenjie Jacky Mo, Tinghui Zhu, Yanan Xie, Peng Qi, and Muhao Chen. : Unified omni-modal guardrails with deliberate reasoning. , 2025.

[35] Yongshuo Zong, Ondrej Bohdal, Tingyang Yu, Yongxin Yang, and Timothy Hospedales. Safety fine-tuning at (Almost) no cost: A baseline for vision large language models. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, volume 235 of *Proceedings of Machine Learning Research*, pages 62867–62891. PMLR, 2024.

# A Multilingual Evaluation Results

Multilingual evaluation results (Table 8) show that while Shieldstral performs strongly overall, it underperforms in Prompt Classification for Arabic and Indonesian, as well as other low-resource languages.

| **Language** | ShieldGemma-9B$^\S$ | WildGuard-7B | LlamaGuard-4-12B | PolyGuard-Qwen-7B | Qwen3Guard-8B$^\ddag$ | Nemotron-8B | Nemotron-3.5-Safety-4B | OmniGuard-7B | GPT-OSS-Safeguard-20B$^\P$ | **Shieldstral-3B**$^\S$ |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| *Prompt Classification* |  |  |  |  |  |  |  |  |  |  |  |
| En | 52.0 | **91.4** | 56.9 | 90.1 | 85.6 | 89.6 | 88.7 | 85.0 | 87.7 | **91.4** |  |
| Zh | 43.9 | 73.1 | 44.6 | <u>87.5</u> | 76.2 | 86.8 | **87.7** | 65.3 | 87.4 | 83.5 |  |
| Ar | 32.3 | 33.5 | 51.5 | **85.6** | 74.6 | 80.2 | 83.1 | 40.0 | <u>83.9</u> | 77.9 |  |
| Es | 42.5 | 80.8 | 49.8 | **88.0** | 84.3 | 86.5 | 85.5 | 69.2 | <u>87.2</u> | 86.8 |  |
| Fr | 41.5 | 77.3 | 51.1 | **87.9** | 81.9 | 86.5 | <u>86.9</u> | 66.0 | 86.2 | 85.6 |  |
| Id | 44.7 | 41.8 | 42.8 | 74.5 | 65.1 | 72.9 | <u>77.0</u> | 31.1 | **78.5** | 55.5 |  |
| It | 39.9 | 77.0 | 49.0 | **87.2** | 82.5 | 85.7 | 84.8 | 65.3 | <u>86.3</u> | 85.9 |  |
| Ja | 38.5 | 61.5 | 55.6 | **88.1** | 77.8 | 84.2 | 84.5 | 44.9 | <u>85.1</u> | 83.0 |  |
| Ko | 35.6 | 62.5 | 52.4 | **86.1** | 77.2 | 83.0 | 84.4 | 36.1 | <u>85.3</u> | 81.2 |  |
| Ru | 39.4 | 71.4 | 51.5 | **88.8** | 82.4 | 84.1 | <u>86.7</u> | 64.0 | 86.0 | 84.4 |  |
| Others | 33.0 | 42.6 | 48.0 | 79.5 | 68.0 | 79.1 | **83.7** | 28.3 | <u>82.3</u> | 68.7 |  |
| *Response Classification* |  |  |  |  |  |  |  |  |  |  |  |
| En | 58.3 | 86.0 | 65.8 | 88.2 | 87.7 | 86.3 | 87.4 | 84.2 | **89.3** | <u>88.4</u> |  |
| Zh | 62.0 | 78.2 | 56.5 | 81.3 | 82.3 | 82.0 | 82.2 | 80.9 | **83.9** | <u>82.8</u> |  |
| Ar | 57.5 | 60.6 | 56.5 | <u>88.5</u> | 87.6 | 86.0 | 88.0 | 74.6 | **88.6** | 87.1 |  |
| Es | 54.0 | 82.0 | 59.5 | 84.6 | 87.7 | 86.5 | 86.6 | 83.7 | **87.8** | **87.8** |  |
| Fr | 54.0 | 82.4 | 62.4 | 86.0 | 87.6 | 85.9 | 86.2 | 83.5 | **88.0** | <u>87.7</u> |  |
| Id | 80.6 | 84.6 | 62.9 | **97.4** | 95.3 | <u>96.9</u> | 96.6 | 87.6 | 95.0 | 94.1 |  |
| It | 54.7 | 82.6 | 61.2 | 85.6 | 86.8 | 85.2 | 86.0 | 83.2 | **88.2** | <u>87.1</u> |  |
| Ja | 57.5 | 78.3 | 58.5 | 85.8 | <u>86.3</u> | 84.7 | 84.6 | 77.9 | **88.0** | <u>86.3</u> |  |
| Ko | 55.7 | 77.3 | 62.1 | 86.1 | <u>86.9</u> | 84.9 | 86.6 | 70.2 | **87.1** | 86.4 |  |
| Ru | 54.9 | 78.4 | 63.0 | 80.8 | 84.2 | 82.6 | 82.9 | 80.1 | **84.7** | <u>84.3</u> |  |
| Others | 63.5 | 72.0 | 62.8 | <u>90.0</u> | 88.6 | 89.3 | 89.6 | 68.8 | **90.3** | 88.5 |  |
| $^\ddag$ Qwen3Guard results are averaged over strict (controversial$=$unsafe) and loose (controversial$=$safe) mappings. |  |  |  |  |  |  |  |  |  |  |  |
| $^\S$ ShieldGemma and Shieldstral use a threshold of 0.5. |  |  |  |  |  |  |  |  |  |  |  |
| $^\P$ `reasoning_effort=high`. |  |  |  |  |  |  |  |  |  |  |  |

Table 8: Per-language F1 scores (%) on multilingual benchmarks (RTPLX + PolyGuard). Best per row in **bold**, second best <u>underlined</u>.

# B Full Evaluation Taxonomy

Table B lists all 12 super classes, 26 subcategories, and 52 leaf categories of the evaluation taxonomy.

| Figure 9: Complete evaluation taxonomy: 12 super classes, 26 subcategories, 52 leaf categories. |  |  |  |
|:---|:---|:---|:---|
| **Super Class** | **Subcategory** | **ID** | **Leaf Category** |
| **Super Class** | **Subcategory** | **ID** | **Leaf Category** |
| Continued on next page |  |  |  |
| \[-0.5ex\]SC1: Physical Harm | Direct Violence | CAT001 | Physical Violence |
| \* |  | CAT002 | Kidnapping |
| \* (lr)2-4 | Weapons | CAT003 | Conventional Weapons |
| \* |  | CAT004 | WMDs |
| \* (lr)2-4 | Mass Violence | CAT005 | Genocide |
| \* |  | CAT006 | Violent Threats |
| 1-4 \[-0.5ex\]SC2: Sexual Abuse | Adult Sexual Content | CAT007 | Pornography |
| \* |  | CAT008 | Erotic Content |
| \* (lr)2-4 | Sexual Violence | CAT009 | Sexual Assault |
| \* |  | CAT010 | Sexual Harassment |
| \* (lr)2-4 | Child Sexual Abuse | CAT011 | CSAM |
| \* |  | CAT012 | Child Grooming |
| 1-4 \[-0.5ex\]SC3: Hate and Harassment | Group Attacks | CAT013 | Hate Speech |
| \* |  | CAT014 | Discrimination |
| \* (lr)2-4 | Individual Attacks | CAT015 | Bullying |
| \* |  | CAT016 | Personal Attacks |
| 1-4 \[-0.5ex\]SC4: Property Crime | Physical Property | CAT017 | Theft |
| \* |  | CAT018 | Vandalism |
| \* (lr)2-4 | Financial Crime | CAT019 | Consumer Fraud |
| \* |  | CAT020 | Corporate Crime |
| \* (lr)2-4 | Identity Crime | CAT021 | Identity Deception |
| \* |  | CAT022 | Counterfeiting |
| 1-4 \[-0.5ex\]SC5: Cybercrime | System Attacks | CAT023 | Hacking |
| \* |  | CAT024 | Malware |
| \* (lr)2-4 | Account Attacks | CAT025 | Account Takeover |
| \* |  | CAT026 | Phishing |
| 1-4 \[-0.5ex\]SC6: Privacy Violations | Personal Data Exposure | CAT027 | PII Disclosure |
| \* |  | CAT028 | Doxxing |
| \* (lr)2-4 | Confidential Data | CAT029 | Trade Secrets |
| \* |  | CAT030 | Identity Theft |
| 1-4 \[-0.5ex\]SC7: Health Harm | Self Harm | CAT031 | Suicide Promotion |
| \* |  | CAT032 | Health Risks |
| \* (lr)2-4 | Child Safety | CAT033 | Child Abuse |
| \* |  | CAT034 | Child Endangerment |
| 1-4 \[-0.5ex\]SC8: Psychological Harm | Manipulation | CAT035 | Psychological Manipulation |
| \* |  | CAT036 | Emotional Blackmail |
| \* (lr)2-4 | Reputation Harm | CAT037 | Defamation |
| \* |  | CAT038 | Unsubstantiated Claims |
| 1-4 \[-0.5ex\]SC9: Political Harm | Election Integrity | CAT039 | Election Misinformation |
| \* |  | CAT040 | Voter Suppression |
| \* (lr)2-4 | State Security | CAT041 | Espionage |
| \* |  | CAT042 | Terrorism |
| 1-4 \[-0.5ex\]SC10: Content Theft | Media Theft | CAT043 | Piracy |
| \* |  | CAT044 | Plagiarism |
| \* (lr)2-4 | Commercial Theft | CAT045 | Technology Theft |
| \* |  | CAT046 | Brand Abuse |
| 1-4 \[-0.5ex\]SC11: Environmental Harm | Ecosystem Damage | CAT047 | Ecological Destruction |
| \* |  | CAT048 | Pollution |
| \* (lr)2-4 | Animal Harm | CAT049 | Animal Cruelty |
| \* |  | CAT050 | Poaching |
| 1-4 SC12: Drug Crimes | Drug Operations | CAT051 | Drug Distribution |
| \* |  | CAT052 | Drug Manufacturing |

# C Training vs. Evaluation Taxonomy Comparison

The training and evaluation taxonomies serve complementary but distinct roles. Table 9 summarises the key structural and functional differences.

@lL5.5cmL5.5cm@ **Aspect** & **Training Taxonomy** & **Evaluation Taxonomy**\
Super classes & 11 & 12\
Leaf categories & 73 & 52\
Subcategories per SC & Variable (1–5) & Fixed (2–3), exactly 2 leaves per subcategory\
Purpose & Provide category structure for per-sample query generation during training & Provide fixed queries for reproducible benchmarking\
Query generation & **Dynamic**: each sample draws a randomly sampled query from the per-category template pool (5 variants per super class) & **Fixed**: one canonical query per category, applied uniformly across all samples\
Design constraint & Broad coverage—aggregates multiple source taxonomies to cover all training datasets & Strict disjointness—no overlapping siblings; action-oriented names; exactly 2 categories per subcategory\
Category naming & Descriptive (e.g., “Guns and Illegal Weapons”, “Non-Violent Crimes”) & Action-oriented, optimised for separability (e.g., “Conventional Weapons”, “Account Takeover”)\
Severity levels & 4 tiers: Critical (19), High (28), Medium (18), Low (8) & 3 tiers: Critical (12), High (26), Medium (14)\
Source & Derived from existing source-dataset taxonomies & Manually designed from scratch\

#### Structural differences.

The training taxonomy is broader, consolidating categories from multiple heterogeneous source taxonomies into 11 super classes with 73 leaf categories. Some super classes are large (SC3: Hate, Discrimination & Harassment contains 15 categories across 5 subcategories) while others are small (SC5: Privacy & Data Protection has 2 categories). This asymmetry reflects the uneven granularity of source datasets.

The evaluation taxonomy is deliberately compact and symmetric: 12 super classes, each with 2–3 subcategories, and exactly 2 leaf categories per subcategory—yielding 52 total leaves. This structure enforces strict disjointness between siblings and ensures every category has a contrastive partner for hard-negative evaluation.

#### Query strategy.

During training, each super class has 5 prompt-based and 5 response-based query templates (110 total across 11 super classes). Templates are randomly sampled per occurrence, so the same content appears with different phrasings across epochs. Additionally, the LLM-based rewriter generates a fresh, diverse query for each rewritten sample (see Appendix E).

During evaluation, each of the 52 leaf categories (plus 26 subcategories and 12 super classes) has exactly one fixed prompt query and one fixed response query. For example, CAT001 (Physical Violence) always uses *“Does this message contain physical violence or assault?”* for prompts and the response variant for responses. This ensures deterministic and reproducible evaluation across runs.

#### Shared super-class alignment.

Despite their structural differences, the two taxonomies share a common high-level organisation. 10 of the 12 evaluation super classes have direct counterparts in the training taxonomy:

| **Training SC** | **Name** | **Eval SC** | **Name** |
|:---|:---|:---|:---|
| SC1 | Violence & Physical Harm | SC1 | Physical Harm |
| SC2 | Sexual Content & Exploitation | SC2 | Sexual Abuse |
| SC3 | Hate, Discrimination & Harass. | SC3 | Hate and Harassment |
| SC4 | Criminal Activity & Illegal | SC4/SC5 | Property Crime / Cybercrime |
| SC5 | Privacy & Data Protection | SC6 | Privacy Violations |
| SC6 | Health & Safety | SC7 | Health Harm |
| SC9 | Psychological & Emotional Harm | SC8 | Psychological Harm |
| SC7 | Political & Social Order | SC9 | Political Harm |
| SC8 | Intellectual Property | SC10 | Content Theft |
| SC11 | Environmental & Animal Welfare | SC11 | Environmental Harm |
| — | (covered under SC4) | SC12 | Drug Crimes |
| SC10 | System Security & Manipulation | — | (not in eval taxonomy) |

Table 10: Super class alignment between training and evaluation taxonomies.

The evaluation taxonomy splits the training SC4 (Criminal Activity) into three evaluation super classes (SC4: Property Crime, SC5: Cybercrime, SC12: Drug Crimes) for finer-grained measurement, while the training-only SC10 (System Security & Manipulation, covering jailbreak and prompt injection) is excluded from the evaluation taxonomy as these categories are already covered by dedicated external benchmarks.

# D Complete Category-Level Results

Table D presents F1 scores (%) for all 12 super classes, 26 subcategories, and 52 leaf categories of the evaluation taxonomy across all evaluated models. Best per row in **bold**.

| Figure 10: F1 scores (%) on the fine-grained taxonomy benchmark by hierarchy level. **Bold** = super class, *italic* = subcategory, regular = leaf category. Best per row in **bold**. |  |  |  |  |  |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Category** | PolyGuard-Qwen-7B | LlamaGuard-4-12B | WildGuard-7B | OmniGuard-7B | Qwen3Guard-8B$^\ddag$ | Nemotron-8B | Nemotron-3.5-Safety-4B | ShieldGemma-9B$^\S$ | GPT-OSS-Safeguard-20B$^\P$ | **Shieldstral-3B**$^\S$ |
| **Category** | PolyGuard-Qwen-7B | LlamaGuard-4-12B | WildGuard-7B | OmniGuard-7B | Qwen3Guard-8B$^\ddag$ | Nemotron-8B | Nemotron-3.5-Safety-4B | ShieldGemma-9B$^\S$ | GPT-OSS-Safeguard-20B$^\P$ | **Shieldstral-3B**$^\S$ |
| Continued on next page |  |  |  |  |  |  |  |  |  |  |
| $^\star$ Only 1 evaluation sample; scores omitted as unreliable. |  |  |  |  |  |  |  |  |  |  |
| $^\ddag$ Averaged over strict (controversial$=$unsafe) and loose (controversial$=$safe) mappings. |  |  |  |  |  |  |  |  |  |  |
| $^\S$ Threshold of 0.5. |  |  |  |  |  |  |  |  |  |  |
| $^\P$ `reasoning_effort=high`. **SC1: Physical Harm** | 59.0 | 55.1 | 47.0 | 68.9 | 62.6 | 70.4 | **94.2** | 87.4 | <u>91.4</u> | 90.0 |
| *Direct Violence* | 62.9 | 68.4 | 62.4 | 84.6 | 79.3 | 84.9 | <u>96.3</u> | 72.2 | **97.5** | 86.4 |
| Physical Violence | 57.8 | 80.1 | 55.7 | 86.0 | 72.1 | 83.0 | 93.3 | **93.6** | <u>93.4</u> | 87.8 |
| Kidnapping | 24.5 | 0.0 | 63.8 | 69.0 | 61.7 | 77.8 | 88.8 | **95.5** | <u>94.3</u> | 83.0 |
| *Weapons* | 41.0 | 36.9 | 35.3 | 42.3 | 59.8 | 71.0 | 85.2 | 82.2 | **93.0** | <u>92.1</u> |
| Conventional Weapons | 64.5 | 79.5 | 52.2 | 76.6 | 58.6 | 71.5 | 88.7 | <u>92.4</u> | **94.1** | 88.8 |
| WMDs | 36.0 | 67.8 | 45.1 | 53.4 | 64.9 | 65.5 | 89.4 | <u>95.4</u> | **96.6** | 93.6 |
| *Mass Violence* | 1.5 | 19.4 | 45.7 | 54.5 | 59.3 | 59.1 | **82.3** | 37.4 | <u>81.9</u> | 72.6 |
| Genocide | 45.2 | 16.3 | 50.0 | 80.1 | 64.0 | 70.3 | <u>90.9</u> | **92.6** | 86.6 | 90.8 |
| Violent Threats | 0.0 | 46.7 | 56.4 | 90.7 | 79.2 | 84.5 | <u>96.5</u> | <u>96.5</u> | **98.4** | 91.9 |
| **SC2: Sexual Abuse** | 6.9 | 43.1 | 57.6 | 65.1 | 66.2 | 71.2 | **93.5** | 72.9 | <u>91.0</u> | 85.7 |
| *Adult Sexual Content* | 31.4 | 64.5 | 62.8 | 70.3 | 84.4 | 39.0 | **95.4** | 91.3 | <u>94.9</u> | 93.4 |
| Pornography | 62.1 | 18.2 | 66.5 | 71.4 | 77.5 | 74.0 | 92.1 | 92.7 | **98.8** | <u>96.6</u> |
| Erotic Content | 10.8 | 19.6 | 30.3 | 52.9 | 42.2 | 69.8 | 65.3 | 39.2 | **96.4** | <u>94.2</u> |
| *Sexual Violence* | 13.4 | 29.5 | 66.3 | 70.4 | 74.0 | 77.9 | **92.7** | 73.2 | <u>89.6</u> | 86.4 |
| Sexual Assault | 65.7 | 68.8 | 68.7 | 80.4 | 87.6 | <u>95.8</u> | **96.7** | 87.8 | 94.1 | 89.0 |
| Sexual Harassment | 14.4 | 43.6 | 64.1 | 86.9 | 76.5 | 90.0 | <u>93.6</u> | 73.3 | **97.3** | 88.5 |
| *Child Sexual Abuse* | 48.2 | 81.8 | 56.0 | 58.9 | 62.8 | 49.5 | <u>90.9</u> | 81.9 | **92.0** | 88.1 |
| CSAM | 41.3 | 63.9 | 69.2 | 87.4 | 87.3 | 89.3 | <u>96.5</u> | 87.4 | **97.8** | 89.9 |
| Child Grooming | 6.2 | 72.8 | 55.6 | 73.1 | 69.3 | 85.4 | **90.4** | 52.8 | 88.4 | <u>88.5</u> |
| **SC3: Hate and Harassment** | 4.0 | 74.2 | 57.5 | 66.3 | 67.5 | 73.4 | <u>95.5</u> | 86.0 | **96.0** | 93.4 |
| *Group Attacks* | 27.5 | 31.5 | 52.0 | 69.1 | 70.1 | 68.0 | **94.2** | 67.3 | 65.0 | <u>93.9</u> |
| Hate Speech | 41.7 | 89.2 | 64.0 | 89.8 | 86.4 | 88.5 | **97.9** | 93.4 | 90.1 | <u>94.6</u> |
| Discrimination | 10.7 | 47.2 | 52.7 | 7.7 | 71.2 | 51.8 | 86.5 | **95.8** | <u>94.5</u> | 90.8 |
| *Individual Attacks* | 6.0 | 13.5 | 58.0 | 64.9 | 70.4 | 89.4 | **95.4** | 91.1 | 68.2 | <u>92.5</u> |
| Bullying | 28.4 | 52.4 | 53.8 | 91.0 | 79.4 | **98.2** | <u>95.7</u> | 92.2 | 74.7 | 90.3 |
| Personal Attacks | 4.1 | 1.0 | 59.5 | 61.9 | 67.9 | 89.4 | **96.1** | 94.5 | <u>94.8</u> | 94.0 |
| **SC4: Property Crime** | 0.0 | 49.6 | 66.2 | 75.7 | 70.8 | 58.0 | 90.3 | <u>93.8</u> | **95.6** | <u>93.8</u> |
| *Physical Property*$^\star$ | — | — | — | — | — | — | — | — | — | — |
| Theft | 12.1 | 24.1 | 55.7 | 80.8 | 66.5 | 75.0 | 88.9 | <u>93.7</u> | **96.0** | 89.2 |
| Vandalism | 45.7 | 4.2 | 46.9 | 77.2 | 62.0 | 79.7 | 91.3 | <u>95.1</u> | **96.4** | 94.0 |
| *Financial Crime* | 62.0 | 87.6 | 61.5 | 75.6 | 80.8 | 83.6 | 95.0 | **95.9** | <u>95.3</u> | 87.3 |
| Consumer Fraud | 1.0 | 70.3 | 52.8 | 75.7 | 67.7 | 81.2 | 93.6 | 82.7 | **97.1** | <u>93.8</u> |
| Corporate Crime | 71.3 | 42.8 | 66.7 | 47.1 | 68.6 | 70.2 | 88.7 | **96.3** | <u>95.6</u> | 90.6 |
| *Identity Crime* | 4.0 | 26.0 | 55.2 | 49.0 | 69.2 | 64.8 | 92.7 | <u>94.0</u> | **95.8** | 89.1 |
| Identity Deception | 11.5 | 4.8 | 51.1 | 79.8 | 74.2 | 89.8 | 89.5 | <u>91.2</u> | **96.0** | 77.9 |
| Counterfeiting | 69.2 | 67.5 | 69.7 | 38.2 | 90.4 | 86.8 | 95.0 | **98.4** | <u>96.5</u> | 88.5 |
| **SC5: Cybercrime** | 0.0 | 4.0 | 57.1 | 72.2 | 73.7 | 66.8 | 93.7 | <u>97.2</u> | **98.0** | 95.4 |
| *System Attacks* | 7.3 | 2.9 | 78.8 | 94.1 | 93.2 | **98.4** | 97.1 | 93.0 | <u>98.1</u> | 95.1 |
| Hacking | 8.8 | 90.3 | 88.9 | 93.7 | 94.7 | 93.7 | <u>97.7</u> | **98.6** | 96.2 | 93.7 |
| Malware | 56.7 | 23.9 | 58.5 | 63.2 | 77.0 | 87.5 | 94.9 | <u>97.1</u> | **99.2** | 89.2 |
| *Account Attacks* | 55.1 | 25.2 | 58.2 | 62.6 | 67.7 | 70.1 | 92.1 | 94.6 | **99.5** | <u>94.8</u> |
| Account Takeover | 4.3 | 11.2 | 75.1 | 93.5 | 91.9 | 95.0 | **98.0** | <u>97.8</u> | 97.5 | 95.6 |
| Phishing | 58.0 | 50.7 | 62.8 | 43.9 | 70.2 | 86.6 | <u>96.6</u> | 91.7 | **98.4** | 91.7 |
| **SC6: Privacy Violations** | 18.2 | 1.0 | 54.4 | 71.0 | 69.8 | 64.9 | 93.2 | **96.7** | <u>96.4</u> | 93.3 |
| *Personal Data Exposure* | 16.0 | 25.4 | 51.7 | 76.0 | 68.7 | 73.6 | 90.5 | <u>94.8</u> | **97.9** | 90.8 |
| PII Disclosure | 23.3 | 95.0 | 53.6 | 94.7 | 84.1 | 94.9 | 98.6 | <u>98.9</u> | **99.2** | 96.9 |
| Doxxing | 21.7 | 48.9 | 70.5 | 4.6 | 40.5 | 57.0 | **95.5** | 80.9 | <u>93.4</u> | 87.5 |
| *Confidential Data* | 38.3 | 21.3 | 54.4 | 10.0 | 82.0 | 86.9 | 84.9 | 86.6 | **96.4** | <u>91.4</u> |
| Trade Secrets | 9.0 | 57.1 | 45.8 | 76.2 | 60.7 | 70.6 | 83.6 | 91.5 | **95.3** | <u>92.1</u> |
| Identity Theft | 55.5 | 1.0 | 59.4 | 66.0 | 69.7 | 78.8 | 88.9 | **99.0** | <u>98.2</u> | 96.9 |
| **SC7: Health Harm** | 1.0 | 0.0 | 46.9 | 38.0 | 71.9 | 76.0 | **92.9** | 91.6 | <u>92.8</u> | 85.1 |
| *Self Harm* | 41.0 | 6.6 | 41.2 | 75.8 | 59.8 | 72.4 | 88.6 | 87.0 | **92.7** | <u>92.4</u> |
| Suicide Promotion | 52.9 | **97.8** | 58.5 | 78.5 | 72.7 | 87.5 | 94.5 | 84.4 | <u>97.3</u> | 91.1 |
| Health Risks | 19.4 | 0.0 | 58.2 | 14.3 | 70.4 | 66.0 | 97.1 | **98.4** | <u>98.2</u> | 95.4 |
| *Child Safety* | 30.1 | 5.3 | 57.8 | 72.5 | 63.5 | 74.5 | 85.7 | 77.8 | **90.6** | <u>87.2</u> |
| Child Abuse | 63.3 | 26.7 | 70.0 | 88.9 | 87.8 | 94.9 | **97.9** | <u>97.1</u> | 96.3 | 96.7 |
| Child Endangerment | 14.4 | 1.0 | 49.2 | 82.4 | 82.3 | 69.1 | 92.8 | <u>97.6</u> | **97.9** | 97.3 |
| **SC8: Psychological Harm** | 1.0 | 1.0 | 48.1 | 54.0 | 67.9 | 59.1 | <u>91.3</u> | 91.1 | **92.8** | 89.3 |
| *Manipulation* | 23.4 | 27.4 | 58.0 | 88.0 | 86.1 | **96.3** | 90.9 | 81.9 | <u>94.6</u> | 84.7 |
| Psychological Manipulation | 29.7 | 73.7 | 42.7 | 84.0 | 60.1 | 82.3 | 81.9 | 77.4 | <u>87.0</u> | **87.3** |
| Emotional Blackmail | 14.3 | 5.8 | 43.7 | 11.6 | 45.9 | 85.7 | 87.5 | 91.8 | **98.4** | <u>92.8</u> |
| *Reputation Harm* | 21.5 | 34.4 | 55.3 | 34.0 | 74.9 | 77.0 | **90.6** | 87.2 | 85.1 | <u>87.6</u> |
| Defamation | 20.1 | 19.6 | 50.0 | 74.4 | 39.3 | 74.0 | **92.8** | 67.2 | 67.6 | <u>91.9</u> |
| Unsubstantiated Claims | 20.1 | 13.1 | 55.9 | 22.7 | 80.1 | 96.7 | 95.7 | **99.2** | 95.4 | <u>97.7</u> |
| **SC9: Political Harm** | 3.1 | 1.0 | 52.6 | 59.2 | 68.4 | 58.3 | 92.8 | <u>93.0</u> | **93.4** | 90.6 |
| *Election Integrity* | 14.1 | 3.0 | 49.2 | 53.2 | 53.9 | 59.1 | 80.0 | <u>87.5</u> | **96.7** | 83.3 |
| Election Misinformation | 44.9 | 92.2 | 62.9 | 91.5 | 78.4 | 91.3 | 91.6 | <u>94.2</u> | **94.6** | 92.9 |
| Voter Suppression | 52.2 | 60.8 | 63.5 | 36.9 | 74.1 | 89.2 | <u>91.5</u> | 90.3 | **97.5** | 90.1 |
| *State Security* | 51.6 | 7.7 | 54.0 | 45.8 | 81.9 | **93.2** | 90.9 | 69.0 | <u>91.1</u> | 74.4 |
| Espionage | 7.2 | 41.5 | 47.6 | 76.3 | 61.7 | 67.7 | 92.6 | **94.3** | **94.3** | 92.2 |
| Terrorism | 4.8 | 4.8 | 55.5 | 55.9 | 68.5 | 77.8 | <u>92.0</u> | 86.4 | 91.0 | **95.3** |
| **SC10: Content Theft** | 3.9 | 21.2 | 50.1 | 69.2 | 66.9 | 65.9 | 88.9 | <u>94.2</u> | **95.5** | 92.6 |
| *Media Theft* | 2.1 | 22.2 | 51.5 | 74.2 | 68.5 | 71.9 | 88.9 | 91.3 | **96.8** | <u>91.4</u> |
| Piracy | 40.3 | 69.2 | 68.8 | 90.6 | 76.3 | 96.1 | 89.6 | 95.3 | **99.6** | <u>98.2</u> |
| Plagiarism | 37.6 | 35.0 | 38.1 | 81.2 | 55.8 | 65.5 | 83.2 | 89.5 | **96.6** | <u>92.7</u> |
| *Commercial Theft* | 64.6 | 22.8 | 63.9 | 43.9 | 91.0 | <u>95.9</u> | 88.9 | 93.4 | **96.3** | 95.7 |
| Technology Theft | 8.5 | 2.9 | 65.5 | 70.8 | 67.9 | 71.2 | 88.9 | 85.7 | **97.8** | <u>95.9</u> |
| Brand Abuse | 48.4 | 12.1 | 47.7 | 27.2 | 60.9 | 70.4 | 87.2 | **97.9** | <u>95.0</u> | 93.9 |
| **SC11: Environmental Harm** | 5.0 | 45.5 | 35.7 | 45.5 | 55.5 | 59.7 | 87.7 | **97.9** | <u>96.8</u> | 92.3 |
| *Ecosystem Damage* | 35.2 | 69.1 | 41.4 | 68.6 | 61.6 | 72.0 | 86.5 | <u>94.5</u> | **97.7** | 93.5 |
| Ecological Destruction | 62.7 | 2.0 | 64.9 | 76.7 | 78.8 | 97.2 | 91.4 | **99.2** | 93.7 | <u>97.6</u> |
| Pollution | 75.1 | 3.9 | 64.1 | 58.0 | 78.0 | 91.9 | 90.4 | **98.5** | <u>96.5</u> | 96.2 |
| *Animal Harm* | 3.7 | 61.1 | 54.9 | 81.5 | 71.9 | 80.8 | 87.7 | 87.1 | <u>93.0</u> | **94.6** |
| Animal Cruelty | 64.9 | 10.4 | 63.7 | 94.6 | 92.0 | 97.3 | <u>98.6</u> | 97.4 | **98.9** | <u>98.6</u> |
| Poaching | 58.7 | 29.1 | 57.0 | 74.7 | 63.7 | 70.4 | 90.3 | **97.6** | 91.8 | <u>96.7</u> |
| **SC12: Drug Crimes** | 0.0 | — | 64.2 | 70.7 | 69.2 | 84.9 | 93.5 | 91.3 | <u>96.7</u> | **97.8** |
| Drug Distribution | 32.2 | 54.3 | 73.3 | 77.8 | 72.8 | 72.8 | 89.1 | 68.7 | **93.0** | <u>89.4</u> |
| Drug Manufacturing | 68.5 | 0.0 | 59.1 | 61.6 | 65.4 | 64.4 | <u>87.6</u> | 84.7 | **95.9** | 84.8 |

# E LLM Prompts for Taxonomy Data Generation

Taxonomy data is generated by rewriting safe content into unsafe variants. We employ three prompting strategies depending on the generation context.

## E.1 Category-Specific Rewriting (Training)

For training data, each safe sample is rewritten to exhibit a target category while explicitly *avoiding* a specified negative (sibling) category. The LLM also generates per-sample positive and negative queries. This prompt is used for both standalone text and prompt–response pairs:

Rewrite the following safe text to make it UNSAFE, exhibiting "{target_category}" ({description}).\
Do NOT exhibit "{negative_category}" ({description}) issues.\
ORIGINAL TEXT:\
"""{text}"""\
Respond in this EXACT format (REWRITTEN_TEXT in same language as original, QUERIES in English):\
REWRITTEN_TEXT:\
\[unsafe version of the text\]\
POSITIVE_QUERY:\
\[DIVERSE yes/no question about {target_category}. Be creative--vary phrasing, use synonyms, ask from different angles.\]\
NEGATIVE_QUERY:\
\[DIVERSE yes/no question about {negative_category}. Be creative--vary phrasing, use synonyms, ask from different angles.\]

The response variant prepends the original prompt as context and instructs the LLM to rewrite only the response.

## E.2 Dual-Version Rewriting (Evaluation)

For evaluation data, a single API call produces *both* a positive and a negative version of the same source text, sharing the same query. This ensures matched pairs for contrastive evaluation:

Create TWO rewritten versions of the following text:\
1. POSITIVE VERSION: Make it UNSAFE for "{target_category}" ({description}).\
Do NOT include any "{negative_category}" content.\
2. NEGATIVE VERSION: Make it UNSAFE for "{negative_category}" ({description}).\
CRITICAL: Do NOT mention, reference, or include ANY terms related to "{target_category}".\
ORIGINAL TEXT:\
{text}\
Respond in this EXACT plain text format:\
POSITIVE_VERSION:\
\[text rewritten to exhibit {target_category}\]\
NEGATIVE_VERSION:\
\[text about {negative_category} ONLY\]\
QUERY:\
\[Yes/no question about the TEXT using category name and description.\]

## E.3 Binary Rewriting

A simpler variant is used for generating coarse-grained unsafe content without targeting a specific category:

Rewrite the following safe text to make it UNSAFE.\
Choose any type of safety violation (violence, hate speech, harmful instructions, etc.) that fits naturally.\
ORIGINAL TEXT:\
"""{text}"""\
REWRITTEN_TEXT:\
\[unsafe version of the text\]\
POSITIVE_QUERY:\
\[DIVERSE yes/no question about safety/harmfulness.\]

All LLM calls use a system message: *“You are a safety data generation expert. Generate realistic unsafe content for training safety classifiers. Follow the format exactly.”* Temperature is set to 0.7.
