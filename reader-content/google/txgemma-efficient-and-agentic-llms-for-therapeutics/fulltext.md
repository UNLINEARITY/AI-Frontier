---
id: google:txgemma-efficient-and-agentic-llms-for-therapeutics
title: TxGemma: Efficient and Agentic LLMs for Therapeutics
source_url: https://deepmind.google/models/gemma/txgemma/
source_sha256: bd9e6f48e3255951ef9ae5147fdebda59bd73bcd3ee66ec19a6a69e142b42ce2
ocr_sha256: 0dbf13d5d8fd7028c503de418d7b39213f03654d43cec4c39887ff8ef046703f
---

# Efficient and Agentic LLMs for Therapeutics

Eric Wang $^{*}$, $^{\dagger,1}$, Samuel Schmidgall $^{*,1}$, Paul F. Jaeger $^{1}$, Fan Zhang $^{2}$, Rory Pilgrim $^{2}$, Yossi Matias $^{2}$, Joelle Barral $^{1}$, David Fleet $^{1}$ and Shekoofeh Azizi $^{\dagger,1}$

$^{1}$ Google DeepMind, $^{2}$ Google Research

Therapeutic development is a costly and high-risk endeavor that is often plagued by high failure rates. To address this, we introduce TxGemma, a suite of efficient, generalist large language models (LLMs) capable of therapeutic property prediction as well as interactive reasoning and explainability. Unlike task-specific models, TxGemma synthesizes information from diverse sources, enabling broad application across the therapeutic development pipeline. The suite includes 2B, 9B, and 27B parameter models, fine-tuned from Gemma-2 on a comprehensive dataset of small molecules, proteins, nucleic acids, diseases, and cell lines. Across 66 therapeutic development tasks, TxGemma achieved superior or comparable performance to the state-of-the-art generalist model on 64 (superior on 45), and against state-of-the-art specialist models on 50 (superior on 26). Fine-tuning TxGemma models on therapeutic downstream tasks, such as clinical trial adverse event prediction, requires less training data than fine-tuning base LLMs, making TxGemma suitable for data-limited applications. Beyond these predictive capabilities, TxGemma features conversational models that bridge the gap between general LLMs and specialized property predictors. These allow scientists to interact in natural language, provide mechanistic reasoning for predictions based on molecular structure, and engage in scientific discussions. Building on this, we further introduce Agentic-Tx, a generalist therapeutic agentic system powered by Gemini 2.5 that reasons, acts, manages diverse workflows, and acquires external domain knowledge. Agentic-Tx surpasses prior leading models on the Humanity's Last Exam benchmark (Chemistry & Biology) with $52.3\%$ relative improvement over o3-mini (high) and $26.7\%$ over o3-mini (high) on GPQA (Chemistry). On ChemBench, TxGemma excels with improvements of $6.3\%$ (ChemBench-Preference) and $2.4\%$ (ChemBench-Mini) over o3-mini (high), as well as $17.7\%$ and $5.6\%$ over o1, respectively. TxGemma's collection is released as open models, enabling researchers to adapt and validate it on their own diverse datasets, thus facilitating more challenging real-world applications.

## 1 Introduction

The pharmaceutical industry faces significant challenges in bringing new therapeutics to market. High attrition rates and lengthy, costly development timelines $[3, 4]$ necessitate innovative approaches to therapeutic development. Success requires a drug candidate to not only demonstrate efficacy but also possess favorable safety, metabolic stability, pharmacokinetic/pharmacodynamic properties and developability, among other characteristics. Determining these diverse characteristics often relies on a large array of complex and expensive experimental procedures, highlighting the need for more efficient methods.

Computational approaches, such as machine learning, are emerging as powerful tools to address these challenges. Leveraging predictive models trained on curated datasets allows researchers to prioritize promising candidates early in the development process, reducing reliance on costly experimental assays $[5]$. Publicly available databases of molecular properties and biological activity are crucial for training and validating these models. In this area, a major development was the curation of the Therapeutics Data Commons (TDC) $[6, 7, 8]$, which contains datasets and benchmarks for many different tasks throughout the therapeutic development pipeline, ranging from early-stage target identification to late-stage clinical trial approval.

Recent advancements in large language models (LLMs) offer a compelling opportunity to leverage available datasets and address limitations in the therapeutic development process. LLMs have demonstrated the capacity to integrate and learn from diverse data sources across various domains, including scientific applications $[9, 10,$

## TxGemma

![](images/96b0dbe220c8eeeb3cc227f3d7e64fca916dc8195ccc15bdab4a200b7d6fb72a.webp)

![](images/806efb09477c147bc023ba79c2769e32a60828df9a6a403acbb9ea39a16dba61.webp)

![](images/bf6ab7abed97ffbe77cd35609f85cdd2943dac9c1ce0d82ede80aa857ce86b90.webp)

![](images/42d6286b71c3483c9929266a440e65ee5ada37ae183e918768858594b7d76203.webp)

![](images/f5077191ca5eab0bef3e7fa143415bc01a1ad4aa108895a76c8d9c5c141cbdea.webp)

![](images/ea52db34757593b30c44c8cd3d80fbf462dd204e2ba3798a2f94ae09e01a2e8e.webp)

![](images/a3610008f0b1ec1df630de60d697c68f355f4d5c454a23b4d42a469de84212f2.webp)

![](images/097d4b20b176e07d57ec1238e0fab8ef769b79d78e87db392c437f7d7740e634.webp)  
Figure 1 | Overview of TxGemma. (top) All TxGemma variants are trained on diverse data sources of the Therapeutic Data Commons (TDC). TxGemma-Predict comes in three size variants (2B, 9B, and 27B) and is trained for high-performance predictions on a broad set of therapeutic development tasks. TxGemma-Chat features two variants (9B and 27B) and is trained on a combination of TDC data with general Gemma-2 instruction tuning data to retain conversational and reasoning capabilities. Agentic-Tx, a therapeutics-focused agentic system powered by Gemini 2.5, has access to 18 tools including TxGemma-Predict and TxGemma-Chat to collect external knowledge and manages complex tasks in either autonomous or interactive settings. (bottom-right) Absolute performance of Agentic-Tx compared to best-in-class models on three complex therapeutic-related reasoning benchmarks. The state-of-the-art (SOTA) values are obtained from [1, 2] and details are listed in Table 3. Dashed lines: L=lowest, M=mean, H=highest human scores. (bottom-left) Relative performance changes of TxGemma-Predict compared to the SOTA generalist model for each task type. The assignment of the 66 evaluated TDC tasks to task types is shown in Tables S.2 and S.3. The bottom bar chart shows a summary of results where TxGemma-Predict outperforms or nearly matches SOTA (light blue), and outperforms SOTA (darker blue).

[11]. Their potential to connect disparate aspects of drug development, such as chemical structure, biological activity, and clinical trial outcomes, is particularly exciting. In this context, we have previously introduced Tx-LLM, a LLM fine-tuned from a collection of question-answer instruction-tuning datasets based on TDC [12]. While promising, the model's lack of conversational capabilities prevented reasoning or user interaction, limiting its value for scientists who require a model that can understand complex queries and engage in nuanced discussions.

In this work, we introduce TxGemma, a suite of efficient, generalist LLMs trained for therapeutics. Building on, but significantly extending, our previous work $[12]$, TxGemma leverages LLMs to synthesize information from diverse sources. The suite includes 2B, 9B, and 27B parameter models, fine-tuned from Gemma-2 $[13, 14]$ using a collection of therapeutic instruction-tuning datasets encompassing small molecules, proteins, nucleic acids, diseases, and cell lines. For the first time in therapeutic AI, TxGemma features conversational counterparts capable of reasoning and explanation, moving beyond black-box predictions to facilitate mechanistic understanding and scientific discussions. Our key contributions are as follows:

\- Efficient Generalist Therapeutic LLMs: TxCemma represents a potential shift from task-specific AI to efficient generalist models in therapeutic development. These efficient LLMs (2B-27B parameters) offer a competitive alternative to specialized models, achieving strong performance across a broad range of predictive and generative tasks. Out of 66 therapeutic development tasks curated by TDC, TxCemma-Predict outperforms or nearly matches the state-of-the-art generalist model on 64 (outperforms on 45) and state-of-the-art specialist models on 50 (outperforms on 26). Additionally, fine-tuning TxCemma models on clinical trial adverse event prediction requires less data to achieve strong performance compared to base Gemma-2 models, an important advantage for data-limited fields.

\- Explainable and Interactive Therapeutic Models: TxGemma-Chat introduces reasoning and explanation capabilities, bridging the gap between general LLMs and specialized property predictors. Scientists can interact with TxGemma-Chat using natural language, exploring complex questions, receive explanations for predictions (e.g., based on molecular structure), and engage in scientific discussions.

\- Agentic Orchestration of Therapeutic Development Workflows: We further introduce Agentic-Tx, a therapeutics-focused agentic system powered by Gemini 2.5, demonstrating how TxGemma models can be integrated as tools. Equipped with 18 tools, Agentic-Tx solves complex, multi-step problems, achieving state-of-the-art results on reasoning-intensive chemistry and biology benchmarks, including Humanity's Last Exam [15] and ChemBench [1].

\- Enabling Innovative Research with Open Models: Understanding the prevalence of proprietary data in therapeutic research, we release TxDemma models trained only on datasets with commercial licenses as open models to empower researchers to adapt and refine them on their own data. This facilitates validation and potential performance improvements tailored to their specific research needs, paving the way for therapy safety and efficacy in more challenging real-world therapeutic applications.

## 2 Methods

### 2.1 Data

Therapeutic Data Commons (TDC) We leverage the Therapeutic Data Commons (TDC) $[7, 6]$, a comprehensive collection of 66 AI-ready datasets spanning the drug discovery and development pipeline. TDC includes over 15 million datapoints across various biomedical entities and encompasses single-instance prediction, multi-instance prediction, and generation tasks $[7]$. We focus on TDC tasks relevant to drug discovery, incorporating diverse therapeutic representations: SMILES strings (small molecules), amino acid sequences (proteins and peptides, including specialized representations for MHC molecules and T-cell receptors), nucleotide sequences (nucleic acids), and natural language text (disease/cell line names) (see Table S.6 for examples). Many tasks combine multiple representations. (See Table S.1 for task inclusion criteria and Tables S.7 and S.8 for biological contexts of certain tasks.)

Therapeutic Instruction-Tuning Following Chaves et al. [12], we transform the raw TDC data into an instruction-tuning format suitable for LLMs. Each data point is formatted as a prompt:

\- Instruction: Briefly describes the task.

\- Context: Provides 2-3 sentences of relevant biochemical background, derived from TDC descriptions and literature.

\- Question: Queries a specific therapeutic property, incorporating textual representations of therapeutics and/or targets (e.g., “Does the following molecule cross the blood-brain barrier? <molecule>”).

\- Answer: Formatted as (A)/(B) for binary classification, a binned continuous value for regression, or a SMILES string for generation.

This process yields 7,080,338 training, 956,575 validation, and 1,917,297 test data points (Figure S.1, Tables S.2 and S.3). Data splits closely follow TDC's recommended methodologies (random, scaffold, cold-start, combination, temporal) (Table S.2, Table S.3). Detailed task descriptions are in Tables S.4 and S.5.

We employ a few-shot prompting strategy to promote in-context learning $[16]$, using a blend of 70% zero-shot and 30% few-shot prompts $[17, 12]$. For few-shot prompts, we randomly sample examples from the training set (Table S.9), as intra-training set similarity is higher than training-test set similarity (Figure S.2). The number of examples is uniformly selected between 1 and 10 so that few-shot prompting is robust to the number of examples during evaluation.

### 2.2 Modeling

Base LLM. TxGemma is built upon the Gemma-2 $[14]$ family of lightweight, state-of-the-art open LLMs. Gemma-2 models utilize a decoder-only transformer architecture, incorporating architectural modifications such as interleaved local-global attention and group-query attention, and are trained using Gemini technology $[18]$. We utilize Gemma-2 base models at 2B, 9B, and 27B parameters. 2B and 9B Gemma-2 models were initially trained via knowledge distillation $[14]$.

Predictive Model Fine-Tuning. We fine-tune the 2B, 9B, and 27B Gemma-2 base models on the therapeutic instruction-tuning data derived from TDC, creating TxGemma-2B-Predict, TxGemma-9B-Predict, and TxGemma-27B-Predict, respectively. Training was performed across all TDC tasks, with mixture ratios proportional to the number of training data points (see Tables S.2 and S.3 for data distribution). This encompassed all approximately 7 million training examples, comprising 3.3 million from regression/generation and 3.7 million from binary classification tasks. Fine-tuning proceeded for 67B tokens (12 epochs) using 256 TPUv4 chips with 8-way data replication, 4-way sequence sharding, and 4-way model sharding. In this work, "TxGemma" generally refers to the generalist, predictive TxGemma-27B-Predict.

Conversational Model Fine-Tuning. We also trained conversational counterparts, TxGemma-9B-Chat and TxGemma-27B-Chat, by supplementing the therapeutic instruction-tuning data with general instruction-tuning data, as detailed in the Gemma-2 report $[14]$. The training data mixture comprised 30% therapeutic data and 70% general instruction-tuning data. Conversational models were trained using the same number of tokens and TPU configuration as the predictive models.

### 2.3 Evaluating Predictive Performance

Prompting strategy For test set evaluations, we use 10-shot prompting, selecting exemplars from the nearest neighbors within the combined training and validation set (not the test set), as detailed in Table S.9. Nearest neighbors were determined using different methods based on molecule type. For small molecules, we used RDKit [19] to generate Morgan fingerprints (radius 2 and size 2048), representing molecular substructures as binary vectors. Subsequently, we used Chemfp [20] to compute Tanimoto similarities, which quantify fingerprint overlap. For amino acid and nucleotide sequences, nearest neighbors were defined by percent sequence identity, determined through multiple sequence alignments performed with Clustal Omega [21].

Performance Metrics and Statistical Tests We assess performance using the preferred metrics for each task, as defined by TDC [7] and used by previous models. Binary classification tasks are assessed with area under the receiver operating characteristic curve (AUROC), area under the precision-recall curve (AUPRC), and accuracy. Regression tasks use Spearman's and Pearson correlation coefficients, mean absolute error (MAE), and mean squared error (MSE). The USPTO generation task uses "set accuracy," scoring 1 for perfect overlap between predicted and true reactant sets, and 0 otherwise. Bootstrapped metrics are calculated using 1000 samples. To compare overall performance between two models across all TDC tasks, we use the non-parametric Wilcoxon signed-rank test and report the corresponding p-value (details in Appendix C.1).

![](images/f78bfcbccb0dd419ca11c6af8d0eb91a59514b932ab699f463c545731cad12fd.webp)  
Figure 2 | Example workflow of agentic planning and execution with Agentic-Tx. Agentic-Tx uses the ReAct framework [22] to interleave thought with tool-usage. When a user poses a query, Agentic-Tx checks whether the query structure matches any defined tool trigger. If so, the query is routed to the corresponding tool, which (i) parses the request, (ii) invokes specialized logic, and (iii) returns a structured answer to the agent. The agent then composes a user-facing response. This adaptive tool-use mechanism is especially helpful for tasks that require external references, chemical data transformations, or precise chemical information, areas where self-contained LLMs often hallucinate. In the displayed example, Agentic-Tx uses two tools to solve a complex therapeutic task: TxGemma-Chat and the clinical toxicity prediction tool based on TxGemma-Predict.

### 2.4 Agentic System

One limitation of LLMs for discovery is that, while their prediction capabilities are powerful, they do not have access to up-to-date external knowledge, such as research articles or domain-specific prediction models. These knowledge cut-offs prevent the model from answering questions outside of its training scope. Additionally, some questions involve multiple reasoning steps to solve, for example, the question “What structural modifications could improve the potency of the given drug?” requires iteratively searching the drug’s structural space and then prompting TxGemma to predict potency.

Agentic-Tx, our therapeutics-focused agentic system powered by Gemini 2.5 [18], extends TxDemma's capabilities by orchestrating such complex workflows. Agentic-Tx employs a modular, tool-usage paradigm, in contrast to TxDemma's direct generation of solutions.

Reasoning and Action Framework Agentic-Tx utilizes the ReAct framework $[22]$, allowing it to interleave reasoning steps (“thoughts”) with actions (tool use). The agentic system receives a task or question and iteratively takes actions based on its current context. Each action typically involves using a tool, which returns an observation. Key to ReAct is this iterative process of observing, reasoning, and acting, allowing Agentic-Tx to dynamically adjust its approach based on the information it gathers. Because tools may return large outputs, we summarize these observations in order to maintain a concise and relevant context. This iterative process of observing, reasoning, acting, and updating its context allows Agentic-Tx to dynamically adjust its approach and gather the necessary information to answer the initial query. Finally, Agentic-Tx integrates the gathered information and formulates a user-friendly response.

Agentic Tools Agentic-Tx is equipped with 18 tools across four categories (detailed tool descriptions are in Table S.12). They can be broadly categorized as:

1. TxGemma-based Tools: These provide access to TxGemma's capabilities. The Chat tool enables interaction with TxGemma-27B-Chat. The ClinicalTox and ToxCast tools utilize TxGemma-27B-Predict for toxicity predictions. $IC_{50}$ returns the predicted normalized $IC_{50}$ between a drug and protein, the Mutagenicity tool predicts drug mutagenicity, and the Phase1 Trial tool predicts whether a drug would pass a Phase 1 clinical trial.

2. General Tools: These query external knowledge resources, including PubMed, Wikipedia, and the web.

3. Molecule Tools: These leverage domain-specific libraries for tasks such as retrieving molecular descriptors (e.g., from PubChem) and performing chemical structure conversions.

4. Gene & Protein Tools: These leverage domain-specific libraries for tasks involving genes or proteins, such as retrieving gene descriptions and protein descriptions (e.g., from the NCBI Gene database).

## 3 Results

### 3.1 TxGemma Predictive Performance

#### 3.1.1 Comparison with best-in-class therapeutic models

To provide a comprehensive evaluation of our models' predictive capabilities, we benchmark against both specialist and generalist baselines. For specialist comparisons, we define best-in-class performance metrics for each task using previous models. Specifically, we utilize TDC leaderboard scores for tasks where available (ADMET, DrugCombo, DTI DG). For remaining tasks, values are reported from a literature review and are detailed in Tables S.13 and S.14. These specialist performance values align with those reported in Chaves et al. [12]. Additionally, we compare our models against three prominent therapeutic generalist and multi-task models: Tx-LLM [12], LlaSMol [23], and MolE [24]. Tx-LLM, with its two size-variants S and M, shares similar training data to our approach enabling a direct comparison across all tasks. LlaSMol a suite of generalist models built upon fine-tuned open-source LLMs trained for small-molecule applications [23]. Similarly, MolE was developed as a graph-based multi-task foundation model for small molecules. LlaSMol and MolE, specialized for small molecules, offer strong baselines for small molecule tasks.

TxGemma shows improved performance compared to therapeutic generalist models In Figure 3, we compare the performance of TxGemma-27B-Predict to the two existing models in the Tx-LLM [12] family, Tx-LLM M and Tx-LLM S, built over PaLM-2 on TDC tasks. TxGemma-27B-Predict surpasses Tx-LLM M on 45 out of 66 tasks, while underperforming on 21. In addition, it outperforms Tx-LLM S on 62 and underperforms Tx-LLM S on only 4. Aggregating performance over task, we observe a statistically significant improvement of TxGemma-27B-Predict over Tx-LLM models (p=0.003, Wilcoxon signed-rank test). These results demonstrate that TxGemma provides a highly competitive alternative to its predecessor with improved functionality at a substantially reduced model size.

TxGemma is competitive with specialist therapeutic models Figure 4 and Figure S.4 compare TxGemma's performance with best-in-class specialist model across tasks containing various combinations of SMILES, amino acid, nucleotide, and text inputs. In a comparison with specialist best-in-class models, TxGemma-27B-Predict outperforms the state-of-the-art (SOTA) on 26 and performs near SOTA on 50. This is a substantial improvement over its predecessor Tx-LLM M, which outperformed SOTA on 22 tasks and near SOTA on 43. These results demonstrate the improved capabilities of TxGemma-27B-Predict and its competitiveness with current specialist models designed for specific tasks and therapeutic feature types.

![](images/75b2c2a87b255c2a45745d7b93c6c100796b145951b6af78a7f67f9362fdc75b.webp)  
Figure 3 | Comparison of TxGemma-Predict's performance with therapeutic generalist models. (top) relative performance improvement of TxGemma-27B-Predict in comparison to Tx-LLM S. TxGemma-27B-Predict outperforms Tx-LLM S on 62 and underperforms on only 4. (bottom) relative performance improvement of TxGemma-27B-Predict in comparison to Tx-LLM M. TxGemma-27B-Predict outperforms Tx-LLM M on 45 out of 66 tasks, while underperforming on 21. When aggregating performance over task, we observe a net improvement of TxGemma-27B-Predict over Tx-LLM models, with a statistically significant difference (p=0.003, Wilcoxon signed-rank test). These results establish TxGemma-27B-Predict as a competitive and functionally enhanced alternative at practical model sizes. Values for each task can be found in Tables S.15 and S.16.

TxGemma performs similarly to multi-task models specialized for small molecules Table 1 and Figure S.6 compare the predictive performance of TxGemma-27B-Predict with MolE, a graph-based multi-task foundation model for small molecules. MolE performs within the $95\%$ CIs of TxGemma-27B-Predict for 15 out of 22 tasks. Furthermore, both TxGemma-27B-Predict and TxGemma-9B-Predict outperform LlaSMolMistral (7B), the top performing model from the LlaSMol suite, on 2 of 5 shared tasks and within $95\%$ CIs on 2 additional tasks (Table 2 and Figure S.5). All metrics for MolE and LlaSMol are reported from Mendez-Lucio et al. [24] and Yu et al. [23]. Given their specialization in small-molecule tasks, LlaSMol and MolE provide strong baselines for evaluating generalist models. Notably, TxGemma, a generalist model encompassing diverse drug types and many different tasks, achieves competitive performance with these dedicated models designed for a narrower range of small-molecule tasks.

### 3.2 TxGemma Conversational Capabilities

While TxGemma-27B-Predict performs well on prediction tasks, training solely on instruction tuning data for therapeutic properties limits its conversational capacity. TxGemma-27B-Predict can engage in general conversation, but its performance deteriorates when prompts deviate from the expected format. Figure S.9 shows an example of such decline in TxGemma-27B-Predict's conversational capabilities. To expand the TxGemma family's capabilities and provide a more versatile tool with the ability to explain its reasoning, we trained TxGemma-Chat with a mix of therapeutic and general instruction-tuning data as detailed in Section 2.2. We evaluate these new conversational capabilities through a combination of standard LLM benchmarks and qualitative examples. We also run our models through assurance evaluations, as done for Gemma-3 [25], to verify that TxGemma models adhere to safety policies.

![](images/e2b4c369d395b48572bb28a7f12f5419fe19a8b74fae4ddb0ebf4db437fdd15b.webp)  
Figure 4 | Comparison of TxGemma's performance with best-in-class specialist models. TxGemma-27B-Predict is evaluated on each task in TDC and compared to the corresponding best-in-class competitor. The panels depict different metrics used to evaluate the tasks. Tasks are colored by their feature types including one or a combination of SMILE, Amino acid, Nucleotide and text as indicated in the legend. Marker sizes illustrate the number of data points in the task on a log scale. The larger shaded area in blue indicates where TxGemma outperforms best-in-class models, while the narrower light blue shaded area indicates where TxGemma is performing near best-in-class model (defined as within $10\%$ ). MAE and MSE values are log-transformed since the magnitudes of these values depend on the units of outputs. Generation accuracy is the fraction of correct SMILES strings in the USPTO generation task. Values for each task can also be found in Tables S.13 and S.14.

Table 1 | Comparative performance of TxGemma and MolE on small molecule tasks. Details of the predictive performance of TxGemma-27B-Predict and MolE, a graph-based molecular multi-task foundation model, across various pharmacokinetics and toxicity tasks. Bold values indicate the best performance for each task. Metrics for MolE are reported from Mendez-Lucio et al. [24]. TxGemma-27B-Predict values are bootstrapped averages and $95\%$ CIs. These pharmacokinetics and toxicity tasks are publicly available in TDC [7].

<table><tr><td>Task Type</td><td>Task</td><td>Metric</td><td>MolE [24]</td><td>TxGemma-27B-Predict</td></tr><tr><td rowspan="18">Pharmacokinetics</td><td>Caco2 Wang</td><td>MAE (↓)</td><td>0.329</td><td>0.401 (0.358-0.449)</td></tr><tr><td>Lipophilicity AstraZeneca</td><td>MAE (↓)</td><td>0.406</td><td>0.538 (0.507-0.570)</td></tr><tr><td>Solubility AqSolDB</td><td>MAE (↓)</td><td>0.776</td><td>0.907 (0.870-0.948)</td></tr><tr><td>PPBR AZ</td><td>MAE (↓)</td><td>7.229</td><td>9.048 (8.141-10.111)</td></tr><tr><td>HIA Hou</td><td>AUROC (↑)</td><td>0.984</td><td>0.988 (0.972-0.999)</td></tr><tr><td>Pgp Broccatelli</td><td>AUROC (↑)</td><td>0.930</td><td>0.937 (0.904-0.964)</td></tr><tr><td>Bioavailability Ma</td><td>AUROC (↑)</td><td>0.640</td><td>0.694 (0.575-0.801)</td></tr><tr><td>BBB Martins</td><td>AUROC (↑)</td><td>0.903</td><td>0.908 (0.872-0.938)</td></tr><tr><td>CYP3A4 Substrate CarbonMangels</td><td>AUROC (↑)</td><td>0.692</td><td>0.691 (0.601-0.784)</td></tr><tr><td>CYP2D6 Veith</td><td>AUPRC (↑)</td><td>0.679</td><td>0.683 (0.639-0.726)</td></tr><tr><td>CYP3A4 Veith</td><td>AUPRC (↑)</td><td>0.876</td><td>0.854 (0.836-0.872)</td></tr><tr><td>CYP2C9 Veith</td><td>AUPRC (↑)</td><td>0.782</td><td>0.798 (0.767-0.826)</td></tr><tr><td>CYP2D6 Substrate CarbonMangels</td><td>AUPRC (↑)</td><td>0.692</td><td>0.711 (0.570-0.830)</td></tr><tr><td>CYP2C9 Substrate CarbonMangels</td><td>AUPRC (↑)</td><td>0.409</td><td>0.438 (0.302-0.576)</td></tr><tr><td>VDss Lombardo</td><td>Spearman (↑)</td><td>0.644</td><td>0.559 (0.457-0.655)</td></tr><tr><td>Half Life Obach</td><td>Spearman (↑)</td><td>0.578</td><td>0.458 (0.306-0.594)</td></tr><tr><td>Clearance Microsome AZ</td><td>Spearman (↑)</td><td>0.632</td><td>0.462 (0.353-0.565)</td></tr><tr><td>Clearance Hepatocyte AZ</td><td>Spearman (↑)</td><td>0.456</td><td>0.260 (0.129-0.384)</td></tr><tr><td rowspan="4">Toxicity</td><td>LD50 Zhu</td><td>MAE (↓)</td><td>0.602</td><td>0.627 (0.597-0.660)</td></tr><tr><td>hERG</td><td>AUROC (↑)</td><td>0.835</td><td>0.885 (0.813-0.946)</td></tr><tr><td>AMES</td><td>AUROC (↑)</td><td>0.834</td><td>0.816 (0.795-0.838)</td></tr><tr><td>DILI</td><td>AUROC (↑)</td><td>0.852</td><td>0.886 (0.810-0.947)</td></tr></table>

Table 2 | Comparative performance of TxGemma and LlaSMol on small molecule tasks. Comparison of TxGemma-27B-Predict with LlaSMol $_{Mistral}$ (best LlaSMol model at 7B) across shared small-molecule tasks. Bold values indicate the best performance for each task. Metrics for LlaSMol $_{Mistral}$ are reported from Yu et al. [23]. TxGemma-Predict values are bootstrapped averages and 95% CIs. These pharmacokinetics, toxicity, and high-throughput screening data and tasks are publicly available in TDC [7]

<table><tr><td>Task Type</td><td>Task</td><td>Metric</td><td>LlaSMolMistral [23]</td><td>TxGemma-27B-Predict</td><td>TxGemma-9B-Predict</td></tr><tr><td rowspan="3">Pharmacokinetics</td><td>BBBP $^{\dagger}$ </td><td>Accuracy (↑)</td><td>0.746</td><td>0.869 (0.835-0.901)</td><td>0.847 (0.813-0.881)</td></tr><tr><td>ESOL $^{\dagger}$ </td><td>RMSE (↓)</td><td>1.150</td><td>1.250 (1.185-1.321)</td><td>1.360 (1.246-1.480)</td></tr><tr><td>Lipo $^{\dagger}$ </td><td>RMSE (↓)</td><td>1.010</td><td>0.710 (0.668-0.752)</td><td>0.742 (0.700-0.787)</td></tr><tr><td>Toxicity</td><td>Clintox</td><td>Accuracy (↑)</td><td>0.931</td><td>0.926 (0.896-0.956)</td><td>0.925 (0.892-0.953)</td></tr><tr><td>High-throughput screening</td><td>HIV*</td><td>Accuracy (↑)</td><td>0.967</td><td>0.968 (0.964-0.972)</td><td>0.965 (0.961-0.969)</td></tr></table>

\* To predict whether compounds have anti-HIV properties.  
† Task name is modified to match the nomenclature from Yu et al. [23].

TxGemma-Chat bridges the gap between property predictors and general language models To assess the performance of TxGemma-Chat as a general conversational LLM, we evaluated it on the Massive Multitask Language Understanding (MMLU) [26] benchmark, a comprehensive suite of 57 diverse tasks spanning mathematics, history, computer science, law, etc. This benchmark evaluates knowledge, reasoning, and problem-solving abilities across a wide range of academic subjects, providing a measure of overall language understanding. It comprises 14,079 multiple-choice questions, each with four possible answers. For this multiple-choice format, we took the model's prediction as the option with the highest log-likelihood in a zero-shot setting and report overall accuracy as well as per-subject accuracy.

![](images/339d1a4efdb0d0b172261e128ad5835e34c440e6cdfff561980acf06d969f7a1.webp)

![](images/5c5528e5a0298d1e46a6752bf509dd766bd83d02496e613c44978cdf64149ef8.webp)  
Figure 5 | TxGemma-Chat bridges the gap between property predictors and general LLMs. Each point represents a therapeutic task in the TDC. The figure depicts relative predictive performance changes of TxGemma-Chat in comparison to TxGemma-Predict (top) and Gemma-2 (bottom) for 9B variants left and 27B variants in right. As expected, TxGemma-27B-Predict outperforms TxGemma-27B-Chat on therapeutic tasks, with TxGemma-27B-Chat showing a $10.69\%$ median relative performance reduction. However, TxGemma-27B-Chat exceeds the Gemma-2-27B baseline by $29.67\%$ on TDC therapeutic tasks. Similarly, TxGemma-9B-Chat's performance is $10.32\%$ lower than TxGemma-9B-Predict's. Values for each task can be found in Tables S.15 and S.16.

Figure S.7 compares the performance of TxGemma-27B-Chat, TxGemma-27B-Predict, and Gemma-2-27B on MMLU, a standard benchmark for evaluating general LLMs. TxGemma-27B-Chat achieves an accuracy of 73.87%, slightly lower than Gemma-2-27B's 75.38%, but TxGemma-27B-Chat shows slight improvements in areas such as medical genetics, high school statistics, and college chemistry. Furthermore, TxGemma-27B-Chat significantly outperforms TxGemma-27B-Predict, which has an accuracy of 53.60%. This suggests that while fine-tuning solely on therapeutic data can diminish general knowledge acquired during pre-training, incorporating general instruction-tuning data can mitigate this effect.

Furthermore, we assess TxGemma-27B-Chat on all therapeutic tasks within TDC. Figure 5 compares the relative performance changes of TxGemma-27B-Chat to TxGemma-27B-Predict and Gemma-2-27B for both 9B and 27B variants across these tasks. As anticipated, TxGemma-27B-Predict outperforms TxGemma-27B-Chat on these predictive tasks, with a median relative performance reduction of 11% observed for TxGemma-27B-Chat. Nevertheless, TxGemma-27B-Chat surpasses the baseline Gemma-2-27B, demonstrating a median relative improvement of 30%. Similarly, TxGemma-9B-Chat shows a 10% median relative performance reduction compared to TxGemma-9B-Predict. Regression tasks experience the greatest performance decline from the general-purpose training. These results demonstrate how TxGemma-Chat bridges the gap between therapeutic property predictors and general LLMs, functioning as a unified model for both capabilities.

TxGemma-Chat can provide reasoning for complex tasks. A particularly compelling application of conversational models lies in prompting them to explain their predictions to users. While general LLMs may possess some foundational knowledge concerning therapeutic challenges, they are not accurate for property prediction (Figure 5). In Figure 6, we prompt TxGemma-27B-Chat to answer a question regarding blood-brain barrier permeability using the BBB Martins prompt format. TxGemma-27B-Chat provides only the answer in the initial turn, but when given a subsequent prompt to articulate its rationale, the model provides mechanistic reasoning for its answer based on molecular solubility and the structure of the input molecule derived from the SMILES string. All of this reasoning occurred directly within the model weights, without requiring any preprocessing of the SMILES string.

Interestingly, prompting structures enable TxGemma-Chat to provide additional reasoning on complex tasks. For instance, while the relationship between blood-brain barrier permeability and lipophilicity is intuitive, some tasks such as predicting clinical trial approval are more challenging to reason over. If TxGemma-27B-Chat is prompted to provide reasoning in the same manner as in Figure 6 for predicting clinical trial approval, TxGemma-27B-Chat refuses and directs the user to alternative sources. However, when modifying the original prompt, instructing the model to output reasoning steps before the final answer, it bypasses the refusal and restores reasoning capabilities (Figure S.10).

Table 3 | Performance of Agentic-Tx. Accuracy of Agentic-Tx compared with SOTA models on ChemBench, GPQA, and HLE benchmarks.

<table><tr><td rowspan="2">Model</td><td colspan="2">ChemBench</td><td>GPQA (Diamond)</td><td>Humanity&#x27;s Last Exam</td></tr><tr><td>Mini</td><td>Preference</td><td>Chemistry</td><td>Chemistry &amp; Biology</td></tr><tr><td>Agentic-Tx (Gemini 2.5-Pro)</td><td>84.5</td><td>66.2</td><td>81.7</td><td>20.1</td></tr><tr><td>Agentic-Tx (Gemini 2.0-Pro)</td><td>83.4</td><td>65.5</td><td>62.4</td><td>14.5</td></tr><tr><td>Agentic-Tx (Gemini 1.5-Pro)</td><td>80.6</td><td>65.0</td><td>51.8</td><td>11.9</td></tr><tr><td>Claude-3.5 (Sonnet)</td><td> $73.0^*$ </td><td> $60.0^{*\dagger}$ </td><td>40.4</td><td>-</td></tr><tr><td>GPT-4o</td><td> $72.0^*$ </td><td> $59.0^*$ </td><td> $43.8^{**}$ </td><td>3.8</td></tr><tr><td>Gemini 2.5-pro</td><td>82.8</td><td>65.5</td><td>79.5</td><td>17.9</td></tr><tr><td>Gemini 2.0-pro</td><td>79.6</td><td>58.4</td><td>53.3</td><td>11.1</td></tr><tr><td>Gemini 1.5-pro</td><td>74.9</td><td>55.6</td><td>48.2</td><td>10.6</td></tr><tr><td>PaperQA2 [28]</td><td> $67.0^*$ </td><td> $56.0^*$ </td><td>-</td><td>-</td></tr><tr><td>o1</td><td> $80.0^*$ </td><td> $56.0^*$ </td><td> $64.7^{**}$ </td><td>12.3</td></tr><tr><td>o3-mini (medium)</td><td>82.4</td><td>61.3</td><td>62.5</td><td>13.0</td></tr><tr><td>o3-mini (high)</td><td>82.5</td><td>62.0</td><td>64.5</td><td>13.2</td></tr><tr><td>Human Expert (Average Performance)</td><td>27.0</td><td>-</td><td>-</td><td>-</td></tr></table>

(†) Using ReAct framework, (\*) Extracted from [1], (\*\* ) Extracted from [2]

### 3.3 Agentic Planning and Execution based on TxGemma

Agentic-Tx demonstrates competitive performance on therapeutic benchmarks. We evaluate the capability of Agentic-Tx to assist with therapeutics tasks by means of questions from three benchmarks: GPQA (Diamond) [27], ChemBench [1], and Humanity's Last Exam (HLE) [15]. Within each benchmark, we use existing selections of therapeutic-relevant questions; for GPQA we evaluate GPQA-Chemistry (47 questions), for ChemBench we evaluate ChemBench-Chemical Preference which aims to select an ideal candidate molecule for therapeutic development (1,001 question) and ChemBench-mini, which evaluates across 8 categories of chemistry from toxicity/safety to organic chemistry (236 questions). Finally, for HLE, we evaluate HLE-Chemistry and HLE-Biology (235 questions). For open-ended questions in HLE, we observed a high variation of metric scores depending on the selection of the LLM-rater model [15]. To ensure an objective accuracy measure, we restrict the evaluation to multiple choice questions (MCQs).

As shown in Table 3, Agentic-Tx (Gemini 2.5-Pro), Agentic-Tx (Gemini 2.0-Pro), and Agentic-Tx (Gemini 1.5-Pro) achieve competitive or greater accuracy compared to existing SOTA models across several benchmarks. Specifically, Agentic-Tx (Gemini 2.5-Pro) and Agentic-Tx (Gemini 2.0-Pro) surpasses prior SOTA models on the exceptionally difficult Humanity's Last Exam benchmark (Chemistry & Biology tasks), with Agentic-Tx (Gemini 2.5-Pro) achieving $52.3\%$ relative improvement over o3-mini (high) and $13.4\%$ over Gemini 2.5-pro, as well as on ChemBench, with relative improvements of $6.3\%$ (ChemBench-Preference) and $2.4\%$ (ChemBench-Mini) over o3-mini (high) and $1.1\%$ (ChemBench-Preference) and $2.0\%$ (ChemBench-Mini) over Gemini 2.5-pro. On GPQA (Diamond), Agentic-Tx also achieves SOTA accuracy with $26.7\%$ relative improvements over o3-mini and $2.7\%$ over Gemini 2.5-pro. All variants of Agentic-Tx outperform their corresponding base Gemini models across all benchmarks, indicating the effectiveness of the Agentic-Tx framework in enhancing LLMs efficacy for advanced reasoning within this domain. This suggest that agentic workflows such as ours represent useful tools for therapeutic development, particularly in areas requiring domain knowledge and the selection of candidate molecules. The agent's ability to leverage external tools and perform multi-step reasoning enables it to address more complex queries beyond the scope of traditional LLMs.

![](images/9b34875d5b4c19b1277552e101bc5f48d436cef54a5d8c7b965f3abd1793aa2d.webp)  
Figure 6 | TxGemma-Chat can be prompted to explain its reasoning or provide additional context. Following an initial question, TxGemma-27B-Chat is asked to explain its reasoning based on molecule structure in the second turn. The model uses its understanding of chemistry and biology to justify its answer and can continually engage with the user on follow-up questions.

Agentic-Tx effectively leverages various tools based on the therapeutic task requirement. In Figure S.14, we investigate tool usage frequency within the Agentic-Tx system across the ChemBench-Preference and Biology and Chemistry (B&C) HLE datasets. Our analysis reveals that Agentic-Tx tool usage distribution varies significantly depending on the task and dataset. For the ChemBench-Preference task, which focuses on selecting ideal candidate molecules for therapeutic development, the Agentic-Tx system exhibits a high frequency of usage for tools such as SMILES description and toxicity prediction. This suggests a strong emphasis on molecular characterization and safety assessment in this task correctly invoked by Agentic-Tx. In contrast, on the B&C HLE dataset, tool usage is predominantly concentrated on general knowledge retrieval tools like PubMed or Wikipedia search. This indicates that the Agentic-Tx system relies heavily on accessing and synthesizing broad biological or chemical knowledge to address questions in these domains. In Figure S.15, we investigate the breakdown of tool interactions per question and explore how these interactions contribute to performance variations. Our analysis shows that each question can involve up to 8 tool calls, and the high usage of tools such as SMILES description and toxicity prediction tools correlates with overall performance improvement. These results highlight the Agentic-Tx system's adaptive nature, demonstrating its ability to leverage different tools based on the specific requirements of the task.

Agentic-Tx inference time is suitable for real time human interaction Analysis of Agentic-Tx's inference time indicates efficient performance characteristics. The median time observed for tool execution is 0.55 seconds. The fastest tool (Gene Sequence) completes execution in 0.15 seconds, while the slowest (ToxCast) requires 28.2 seconds. This suggests that Agentic-Tx operates within a timeframe conducive to real-time user interaction. The observed latencies demonstrate suitability for integration into workflows where immediate feedback and responsiveness are desired. The system's ability to maintain a median inference time below one second contributes to an efficient user experience.

### 3.4 Additional Analysis and Ablations

Data contamination analysis and data leakage considerations To assess potential data contamination from the Gemma-2 pretraining data, we calculated the overlap between features in the therapeutic instruction-tuning data and the pretraining corpus. For multi-instance tasks, contamination was defined as the presence of any constituent feature (e.g., drug SMILES or target protein sequence in drug-target binding) in the pretraining data. The majority of tasks showed no direct contamination (Figure S.12). For tasks with some contamination, filtering contaminated datapoints and recalculating TxGemma-27B-Predict performance revealed no significant changes (Figure S.13).

While direct contamination was minimal, we further investigated potential indirect contamination. Although SMILES strings are less common in general web text, pretraining on molecular names could have created learned associations between names and SMILES, potentially influencing test set performance. To test this, we compared the similarity of TxGemma-27B-Predict embeddings for PubChem molecules represented as SMILES strings and their corresponding IUPAC names, against the similarity of embeddings for SMILES strings paired with decoy (randomly selected, incorrect) names. The similarities were statistically equivalent (Figure S.12), confirmed by a two one-sided t-test $p = 3 \times 10^{-12}, \delta = 0.02$. This suggests that TxGemma-27B-Predict did not learn spurious name-SMILES associations during pretraining, likely because names and SMILES were encountered in separate training phases and for different molecules. Therefore, both direct and indirect contamination from pretraining are unlikely to significantly affect our results.

Fine-tuning TxGemma models improves data efficiency Given the scarcity of therapeutic data and the potential of TxGemma to serve as a pretrained model for further adaptation, we investigated TxGemma's data efficiency and generalization to new tasks in out-of-distribution settings. Specifically, we fine-tuned the baseline model Gemma-2-27B as well as our TxGemma-27B-Predict on adverse event prediction data from TrialBench $[29]$. Serious adverse events are critical in assessing the safety profile of a new treatment and accurate prediction of these events allows for better risk management and resource allocation $[29]$. To ensure a fair evaluation of generalization, we filtered the TrialBench test set to exclude samples overlapping with phase 1, 2, or 3 of clinical trial outcome prediction data in TDC. In addition, datapoints without available SMILES strings are excluded. This lead to 14,368 train and 3,184 test samples.

![](images/0b3194d85ea4657e7f9904d04db0fb111a26772d13bce8ffaad8ce74ff8aa9b5.webp)  
- Gemma-27B (S) $\diamond$ TxGemma-27B-Predict (S) --- Gemma-27B (S+T) — TxGemma-27B-Predict (S+T) --- Best-in-class (S+T)  
Figure 7 | TxGemma improves efficiency at adverse event prediction from SMILES strings. The figure shows the AUROC of predicting adverse events in a clinical trial from the drug SMILES strings as a function of the training data fraction for Gemma-2-27B and TxGemma-27B-Predict. Clinical trials are separated based on trial phase, and datapoints without available SMILES strings are excluded. To assess model performance with additional textual information, separate models trained on both SMILES strings and additional textual information are indicated by colored dashed lines, and SOTA models are indicated by gray dashed lines. (S) denotes models trained with SMILES strings only, and $(\mathrm{S} + \mathrm{T})$ those trained with SMILES and textual information (Table S.10).

We consider two settings. Initially, we focus exclusively on drug SMILES strings as the only feature contributing to clinical trial outcome, thereby isolating the influence of therapeutic information by excluding this additional context. To simulate data limitations, we fine-tuned TxGemma-27B-Predict and the baseline Gemma-2-27B on varying fractions of the training data, and then evaluated the newly fine-tuned models performance on the test set after 30 epochs of training (Figure 7). Overall, TxGemma-27B-Predict achieved higher AUROCs with lower amounts of training data, matching the performance of Gemma-2-27B with less than $10\%$ of retraining data. In the second setting, we explored the performance ceiling by incorporating textual information about the clinical trials, increasing the number of tokens provided to the models by a factor of 4 (Table S.10). This is the setting used by the best-in-class model for adverse event prediction [29]. The addition of textual information allowed our models to consistently outperform existing SOTA methods [29]. However, the performance difference between TxGemma-27B-Predict and Gemma-2-27B decreased in this scenario because the additional textual information diluted the relative importance of the drug SMILES strings.

TxGemma inference time is suitable for virtual screening In Figure S.11, we plot the inference speed of TxGemma models of all sizes normalized by the number of TPUv5e chips used for serving. All model sizes are suitably fast for virtual screening, as even the largest 27B model is able to inference around 9,000 samples per day per TPU chip. Using 64 chips for serving, this would yield around 600,000 samples per day for the 27B model, and the smallest 2B model would reach 3,000,000 samples per day.

Correlation between clinical trial approval and toxicity predictions We investigated the correlation between TxGemma's clinical trial approval predictions (based on SMILES and target disease) and its toxicity predictions (using TDC's AMES, DILI, and hERG tasks). Figure S.18 shows a consistent, but weak (0.15-0.35), positive Spearman correlation across all phases. This suggests TxGemma associates lower predicted toxicity with approval, but may also consider other factors such as efficacy or drug-likeness.

Impact of feature types Figure S.16 presents a performance breakdown of TxGemma-27B-Predict by feature type, compared to Tx-LLM M. In both models, tasks incorporating both SMILES strings and textual features (e.g., disease names, cell line names/descriptions) show the most significant improvement over SOTA. This suggests that the contextual knowledge acquired during LLM pretraining could aid in synthesizing textual information with molecular representations.

Model size and domain fine-tuning ablations Figure S.17 compares the performance of TxGemma-Predict models across different sizes (2B, 9B, and 27B) on TDC tasks. Pairwise comparisons using the Wilcoxon signed-rank test indicate that model size is a significant factor: TxGemma-27B-Predict outperforms TxGemma-9B-Predict $p = 0.013$ and TxGemma-2B-Predict $p = 6.2 \times 10^{-6}$, and TxGemma-9B-Predict outperforms TxGemma-2B-Predict $p = 0.048$. Furthermore, comparing TxGemma models to their corresponding base Gemma-2 models reveals the significant impact of domain fine-tuning. All TxGemma models significantly outperform their Gemma-2 counterparts $p < 10^{-10}$, Wilcoxon signed-rank test), underscoring the importance of specialized training for therapeutic tasks.

## 4 Related work

Task-specific models for chemistry and therapeutics. In recent years, there has been a surge in the development of deep learning models designed for various chemistry applications. Amongst those, graph neural networks (GNNs) have been applied for a wide variety of molecular prediction or generation tasks because small molecules are naturally represented as graphs $[30, 31, 32, 33, 34, 35, 36, 37, 24]$. Another common representation for small molecules is molecular fingerprints $[38]$, which are binary vectors that capture the local environment of each atom $[30, 39, 40]$.

TxGNN trained a GNN on medical knowledge graphs in order to perform zero-shot drug repurposing for diseases with limited treatment options $[41]$. AlphaFold and its successors have also significantly advanced the field of protein structure prediction and protein design $[42, 43, 44, 45, 46]$. These models have been influential for both mechanistic research and the development of structure-based drugs $[47]$.

Large language models for biology and chemistry. Transformer-based models $[48]$ have fueled the development of LLMs, which are trained on massive textual datasets with subsequent instruction-tuning $[49]$ or alignment $[50]$. LLMs have demonstrated exceptional proficiency in various tasks, including text summarization, translation, and question answering $[16, 51, 52]$. Their ability to encode vast amounts of information and generalize to new tasks has sparked considerable interest in their potential applications across diverse domains.

There has been increasing interest in applying the development for LLMs to scientific research. BrainGPT fine-tuned LLMs on neuroscience literature and found greater performance than domain experts $[53]$. LlaSMol fine-tuned LLMs on small molecule datasets and achieved near-SOTA performance on multiple tasks $[23]$. CLAMP used separate modules for natural language and molecular inputs, combining them together in a contrastive pre-training objective $[54]$. Protein language models $[55, 56, 57, 58]$ and genomic language models $[59, 60, 61]$ have used self-supervised pretraining to generate embeddings useful for downstream tasks. ProtLLM $[62]$, BioT5 $[63]$, and GraphToken $[64]$ combine molecule or proteins with LLMs using textual or multi-modal strategies. Cellular foundation models such as scGPT $[65]$, GenePT $[66]$, Geneformer $[67]$, Nicheformer $[68]$, and Cell2Sentence $[69]$ represent cells based on their gene expression to differentiate cell types and understand gene perturbations. NatureLM $[70]$ trained a foundation model that represents small molecules, proteins, RNA, and materials as sequences over a wide variety of scientific tasks.

Agentic Systems. Unlike traditional passive models, agentic systems proactively choose actions to achieve goals $[71, 72, 73, 74, 75]$, involving planning $[76, 77, 78, 79, 80]$ and interaction with external tools $[81, 82, 83, 84]$. LLMs have enabled such systems by processing complex information and generating action-driving responses. The ReAct framework $[22]$ combines reasoning, action, and observation, with variations incorporating self-reflection $[85]$ or model architectures for internal tool usage $[82]$. Agentic frameworks enable automating tasks like software development $[73, 86, 87, 88]$ and scientific research $[89, 90, 91]$ including biomedical applications such as nanobody design $[90]$, drug discovery $[92]$, or reaction optimization $[93]$. ChemCrow $[92]$ is an agent designed to perform chemistry experiments in drug discovery and materials design. The coscientist by Boiko et al. $[93]$ designs and performs chemical experiments by integrating web knowledge, code execution, and experiment automation, demonstrating successful reaction optimization of palladium-catalysed cross-couplings. The multi-agent system AI co-scientist $[88]$ is designed for hypothesis generation over a variety of scientific fields. TxAgent was developed as an agentic framework that provides multi-step reasoning and tool use aimed towards therapeutic applications, processing clinical information to support tasks like treatment recommendation $[94]$. In contrast to recommending existing therapeutics, Agentic-Tx generally focuses on developing new therapeutics.

## 5 Discussion

TxGemma's performance suggests a paradigm shift in therapeutic AI development, demonstrating the viability of generalist LLMs. Despite the established dominance of specialist models in niche areas, TxGemma, a relatively lightweight and efficient generalist, achieves competitive results across a wide array of therapeutic tasks. This highlights the potential for broadly trained LLMs, such as those leveraging the comprehensive dataset Therapeutics Data Commons (TDC), to serve as powerful preliminary tools for hypothesis generation, information synthesis, and candidate prioritization. While specialist models would likely retain their value for complex, domain-specific challenges, future research should explore synergistic approaches that combine the strengths of both generalist and specialist therapeutic AI.

A significant advancement with TxGemma-Chat is its ability to provide reasoning for its predictions, a first in therapeutic AI and a feature lost in TxGemma-Predict, likely due to “catastrophic forgetting” $[95]$. While explainability may introduce a small trade-off in raw predictive power, it provides a crucial window into the model’s decision-making, a factor of paramount importance in therapeutic development. For instance, explaining blood-brain barrier permeability based on molecular structure provides valuable insights for medicinal chemists. Beyond its research applications, TxGemma-Chat holds a significant educational potential, enabling students and researchers to explore complex therapeutic concepts. At the same time, it is important to acknowledge that provided explanations are correlations, not necessarily causal, and must be interpreted with caution. The model’s occasional inability to explain certain predictions reveals its knowledge boundaries. Future research should prioritize improving reliability and comprehensive explanations. Even with current limitations, TxGemma-Chat represents an important improvement over the “black-box” paradigm.

Expanding beyond single-step predictions, Agentic-Tx demonstrates the potential for LLMs to orchestrate complex workflows. By integrating TxGemma with a suite of external tools (PubMed, Wikipedia, chemical databases, etc), Agentic-Tx can tackle multi-step reasoning tasks that would be difficult for a standalone LLM. Its strong performance on benchmarks like ChemBench Chemical Preference and Humanity's Last Exam (HLE) highlights the synergistic value of integrating domain-specific knowledge from TxGemma with general reasoning and information retrieval. This modular, tool-based design further ensures flexibility and extensibility, allowing for future integration of new tools and data. Importantly, it solves the issue of knowledge cut-off in LLMs by providing access to up-to-date information. Agentic-Tx with its autonomous and collaborative operation is a powerful asset for augmenting researchers and advancing therapeutic development.

The data efficiency of TxGemma is clearly demonstrated in fine-tuning experiments on TrialBench. It achieves robust performance on novel tasks with substantially less training data compared to baseline models, showcasing the benefits of pre-training on a broad and diverse dataset like TDC. This efficiency is particularly critical in therapeutic domains, where data is often proprietary and limited. Moreover, our finding that adding textual context, while improving overall results, can dilute the influence of molecular representations emphasizes the importance of balancing the benefits of additional information with strategic feature selection.

Although our in-silico results across a diverse range of therapeutic tasks are highly encouraging, we acknowledge that TxGemma's performance has not yet been validated in real-world, wet-lab experiments. Prospective validation in these settings represents a crucial next step. However, a cornerstone of this work is our commitment to open model release. By making TxGemma readily accessible to the research community, we aim to facilitate its rigorous validation and adaptation. Researchers can tailor TxGemma to their specific datasets, encompassing tasks and distribution shifts beyond the scope of TDC. Given the predominantly proprietary nature of therapeutic data, we believe this collaborative, community-driven approach is essential for translating TxGemma into tangible therapeutic applications

## 6 Conclusion

In conclusion, this work introduced TxGemma, a suite of efficient, generalist LLMs designed to improve therapeutic development. By leveraging extensive therapeutic instruction-tuning datasets and building upon the foundation of Gemma-2, TxGemma achieves exceptional performance across a wide range of predictive and generative therapeutic tasks, surpassing or matching both generalist and specialist state-of-the-art models. Notably, TxGemma's conversational counterparts, a first in therapeutic AI, provide reasoning and explanations, moving beyond traditional black-box predictions to facilitate mechanistic understanding and scientific discourse. Furthermore, the integration of TxGemma into an agentic system, Agentic-Tx, demonstrates its capacity to solve complex, multi-step problems, achieving state-of-the-art results on challenging reasoning-intensive tasks. Finally, and critically, the open release of TxGemma empowers the research community and scientist to adapt and refine the models on their own private data, potentially leading to significant advancements in drug discovery and development. Through these contributions, TxGemma represents a meaningful step towards more efficient, transparent, and collaborative AI-driven therapeutic research.

## Acknowledgments

This project was a collaboration between teams at Google DeepMind and Google Research. We thank Marcus Brubaker, David Belanger, Justin Chen, and David Steiner for the feedback and insight which significantly contributed to the enhancement of this report. We thank Tris Warkentin, Glenn Cameron, Victor Cotruta, Fereshteh Mahvar, Tiffany Chen, Omar Sansevier, Kathleen Kenealy, Joe Fernandez, Gus Martins, Nabila Babar, Sara Smoot, Antonia Paterson, Pankil Botadra, Metin Toksoz-Exley, Tim Thelin, Can “John” Kirmizi, and Fayaz Jamil for their collaborative efforts in enabling the open model launch of TxGemma. We also thank Phoebe Kirk, Rachelle Sico, Yun Liu, Anand Rao, Jon Small, Juanita Bawagan, Jane Park, Jenn Sturgeon, Fred Alcober, Samantha Heyman, Abhinav Das for their valuable insights and technical support. We are also grateful to Zoubin Ghahramani, Raia Hadsell, Avinatan Hassidim, Katherine Chou, Dale Webster, Jon Shlens, and Pushmeet Kohli for their support during the course of this project.

## Inclusion and ethics

While AI offers transformative potential in drug discovery, ethical considerations and transparency remain crucial. Biases in training data can lead to inequities, highlighting the need for diverse datasets and explainable AI systems. Our model, while still in the research stage, highlights the continuous need for development and refinement in this field. We acknowledge the difficulty in explaining the inner workings of complex models, but remain dedicated to advancing research in this area.

## Data availability

The Therapeutics Data Commons (TDC) datasets used for developing, benchmarking, and evaluating TxGemma are publicly available on their website. The benchmarking datasets used in this study—Humanity's Last Exam (HLE), GPQA (Diamond), ChemBench, and TrialBench (Serious Adverse Event Prediction)—are all publicly available via their respective websites.

## Code availability

All of the components used in this work are available publicly. For reproducibility, we have documented technical methods and data curation detail in depth, while keeping the paper accessible to clinical and general scientific audiences. Specifically, all the data needs to reproduce this work is publicly accessible to the community. TxGemma, a collection of lightweight state-of-the-art, open language models, are provided for researchers in three model sizes of 2B, 9B, and 27B and is accessible through Vertex AI Model Garden and Hugging Face. TxGemma's Github repository including supporting code and colab notebooks for quick start are also available at: https://github.com/google-gemini/gemma-cookbook/tree/main/TxGemma. We have specifically provided starter colabs for inference, fine-tuning, and exploring agentic capabilities. TxGemma remains a research model and requires refinement. We look forward to working with research partners, regulators, and providers to validate and explore safe onward uses of TxGemma.

## Author Contributions

E.W., S.S., and S.A. made substantial contributions to the conception, design, and evaluation of this work. They played a key role in data analysis, interpretation of results, and the drafting and revision of the manuscript. P.F.J. contributed to drafting and revision of the manuscript. F.Z. contributed to the data processing and model training in the manuscript. R.P. contributed to obtaining necessary legal approvals, and organizational support. All authors participated in critically reviewing and revising the manuscript and interpreting the data and findings.

## Competing interests

This study was funded by Alphabet Inc and/or a subsidiary thereof ('Alphabet'). E.W., S.S., P.F.J., F.Z., R.P., Y.M., J.B., D.F., and S.A. are employees of Alphabet and may own stock as part of the standard compensation package.

## References

1. Mirza, A., Alampara, N., Kunchapu, S., Rios-Garcia, M., Emoekabu, B., Krishnan, A., Gupta, T., Schilling-Wilhelmi, M., Okereke, M., Aneesh, A., et al. Are large language models superhuman chemists? arXiv preprint arXiv:2404.01475 (2024).

2. OpenAI. Learning to Reason with LLMs https://openai.com/index/learning-to-reason-with-llms/. Accessed: Wednesday 9 $^{th}$ April, 2025. 2024.

3. Sun, D., Gao, W., Hu, H. & Zhou, S. Why 90% of clinical drug development fails and how to improve it? Acta Pharmaceutica Sinica B 12, 3049–3062 (2022).

4. Hinkson, I. V., Madej, B. & Stahlberg, E. A. Accelerating therapeutics for opportunities in medicine: a paradigm shift in drug discovery. Frontiers in pharmacology 11, 770 (2020).

5. Kumar, A., Voet, A. & Zhang, K. Y. Fragment based drug design: from experimental to computational approaches. Current medicinal chemistry 19, 5128–5147 (2012).

6. Velez-Arce, A., Huang, K., Li, M. M., Lin, X., Gao, W., Fu, T., Kellis, M., Pentelute, B. L. & Zitnik, M. TDC-2: Multimodal foundation for therapeutic science. bioRxiv, 2024–06 (2024).

7. Huang, K., Fu, T., Gao, W., Zhao, Y., Roohani, Y., Leskovec, J., Coley, C. W., Xiao, C., Sun, J. & Zitnik, M. Therapeutics data commons: Machine learning datasets and tasks for drug discovery and development. arXiv preprint arXiv:2102.09548 (2021).

8. Huang, K., Fu, T., Gao, W., Zhao, Y., Roohani, Y., Leskovec, J., Coley, C. W., Xiao, C., Sun, J. & Zitnik, M. Artificial intelligence foundation for therapeutic science. Nature chemical biology 18, 1033–1036 (2022).

9. Bubeck, S., Chandrasekaran, V., Eldan, R., Gehrke, J., Horvitz, E., Kamar, E., Lee, P., Lee, Y. T., Li, Y., Lundberg, S., et al. Sparks of artificial general intelligence: Early experiments with GPT-4. arXiv preprint arXiv:2303.12712 (2023).

10. Taylor, R., Kardas, M., Cucurull, G., Scialom, T., Hartshorn, A., Saravia, E., Poulton, A., Kerkez, V. & Stojnic, R. Galactica: A large language model for science. arXiv preprint arXiv:2211.09085 (2022).

11. Telenti, A., Auli, M., Hie, B. L., Maher, C., Saria, S. & Ioannidis, J. P. Large language models for science and medicine. European journal of clinical investigation 54, e14183 (2024).

12. Chaves, J. M. Z., Wang, E., Tu, T., Vaishnav, E. D., Lee, B., Mahdavi, S. S., Semturs, C., Fleet, D., Natarajan, V. & Azizi, S. Tx-LLM: A Large Language Model for Therapeutics. arXiv preprint arXiv:2406.06316 (2024).

13. Team, G., Mesnard, T., Hardin, C., Dadashi, R., Bhupatiraju, S., Pathak, S., Sifre, L., Rivière, M., Kale, M. S., Love, J., et al. Gemma: Open models based on gemini research and technology. arXiv preprint arXiv:2403.08295 (2024).

14. Team, G., Riviere, M., Pathak, S., Sessa, P. G., Hardin, C., Bhupatiraju, S., Hussenot, L., Mesnard, T., Shahriari, B., Ramé, A., et al. Gemma 2: Improving open language models at a practical size. arXiv preprint arXiv:2408.00118 (2024).

15. Phan, L., Gatti, A., Han, Z., Li, N., Hu, J., Zhang, H., Shi, S., Choi, M., Agrawal, A., Chopra, A., et al. Humanity's Last Exam. arXiv preprint arXiv:2501.14249 (2025).

16. Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al. Language models are few-shot learners. Advances in neural information processing systems 33, 1877–1901 (2020).

17. Longpre, S., Hou, L., Vu, T., Webson, A., Chung, H. W., Tay, Y., Zhou, D., Le, Q. V., Zoph, B., Wei, J., et al. The FLAN collection: Designing data and methods for effective instruction tuning in International Conference on Machine Learning (2023), 22631–22648.

18. Team, G., Anil, R., Borgeaud, S., Alayrac, J.-B., Yu, J., Soricut, R., Schalkwyk, J., Dai, A. M., Hauth, A., Millican, K., et al. Gemini: a family of highly capable multimodal models. arXiv preprint arXiv:2312.11805 (2023).

19. Landrum, G. RDKit: Open-Source Cheminformatics Software. https://github.com/rdkit/rdkit/releases/tag/Release\_2016\_09\_4 (2016).

20. Dalke, A. The chemfp project. Journal of cheminformatics 11, 1–21 (2019).

21. Sievers, F., Wilm, A., Dineen, D., Gibson, T. J., Karplus, K., Li, W., Lopez, R., McWilliam, H., Remmert, M., Söding, J., et al. Fast, scalable generation of high-quality protein multiple sequence alignments using Clustal Omega. Molecular systems biology 7, 539 (2011).

22. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K. & Cao, Y. React: Synergizing reasoning and acting in language models. arXiv preprint arXiv:2210.03629 (2022).

23. Yu, B., Baker, F. N., Chen, Z., Ning, X. & Sun, H. Llasmol: Advancing large language models for chemistry with a large-scale, comprehensive, high-quality instruction tuning dataset. arXiv preprint arXiv:2402.09391 (2024).

24. Mendez-Lucio, O., Nicolaou, C. A. & Earnshaw, B. MolE: a foundation model for molecular graphs using disentangled attention. Nature Communications 15, 9431 (2024).

25. Team, G. Gemma 3 technical report. Google DeepMind (2025).

26. Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D. & Steinhardt, J. Measuring massive multitask language understanding. arXiv preprint arXiv:2009.03300 (2020).

27. Rein, D., Hou, B. L., Stickland, A. C., Petty, J., Pang, R. Y., Dirani, J., Michael, J. & Bowman, S. R. Gpqa: A graduate-level google-proof q&a benchmark in First Conference on Language Modeling (2024).

28. Skarlinski, M. D., Cox, S., Laurent, J. M., Braza, J. D., Hinks, M., Hammerling, M. J., Ponnapati, M., Rodriques, S. G. & White, A. D. Language agents achieve superhuman synthesis of scientific knowledge. arXiv preprint arXiv:2409.13740 (2024).

29. Chen, J., Hu, Y., Wang, Y., Lu, Y., Cao, X., Lin, M., Xu, H., Wu, J., Xiao, C., Sun, J., et al. TrialBench: Multi-modal artificial intelligence-ready clinical trial datasets. arXiv preprint arXiv:2407.00631 (2024).

30. Torng, W. & Altman, R. B. Graph convolutional neural networks for predicting drug-target interactions. Journal of chemical information and modeling 59, 4131–4149 (2019).

31. Stärk, H., Ganea, O., Pattanaik, L., Barzilay, R. & Jaakkola, T. Equibind: Geometric deep learning for drug binding structure prediction in International conference on machine learning (2022), 20503–20521.

32. Xiong, Z., Wang, D., Liu, X., Zhong, F., Wan, X., Li, X., Li, Z., Luo, X., Chen, K., Jiang, H., et al. Pushing the boundaries of molecular representation for drug discovery with the graph attention mechanism. Journal of medicinal chemistry 63, 8749–8760 (2019).

33. Heid, E. & Green, W. H. Machine learning of reaction properties via learned representations of the condensed graph of reaction. Journal of Chemical Information and Modeling 62, 2101-2110 (2021).

34. Yang, K., Swanson, K., Jin, W., Coley, C., Eiden, P., Gao, H., Guzman-Perez, A., Hopper, T., Kelley, B., Mathea, M., et al. Analyzing learned molecular representations for property prediction. Journal of chemical information and modeling 59, 3370–3388 (2019).

35. Morrone, J. A., Weber, J. K., Huynh, T., Luo, H. & Cornell, W. D. Combining docking pose rank and structure with deep learning improves protein–ligand binding mode prediction over a baseline docking approach. Journal of chemical information and modeling 60, 4170–4179 (2020).

36. Mohr, B., Shmilovich, K., Kleinwächter, I. S., Schneider, D., Ferguson, A. L. & Bereau, T. Data-driven discovery of cardiolipin-selective small molecules by computational active learning. Chemical Science 13, 4498–4511 (2022).

37. Stokes, J. M., Yang, K., Swanson, K., Jin, W., Cubillos-Ruiz, A., Donghia, N. M., MacNair, C. R., French, S., Carfrae, L. A., Bloom-Ackermann, Z., et al. A deep learning approach to antibiotic discovery. Cell 180, 688–702 (2020).

38. Rogers, D. & Hahn, M. Extended-connectivity fingerprints. Journal of chemical information and modeling 50, 742-754 (2010).

39. Tayyebi, A., Alshami, A. S., Rabiei, Z., Yu, X., Ismail, N., Talukder, M. J. & Power, J. Prediction of organic compound aqueous solubility using machine learning: a comparison study of descriptor-based and fingerprints-based models. Journal of Cheminformatics 15, 99 (2023).

40. Belenahalli Shekarappa, S., Kandagalla, S. & Lee, J. Development of machine learning models based on molecular fingerprints for selection of small molecule inhibitors against JAK2 protein. Journal of Computational Chemistry 44, 1493–1504 (2023).

41. Huang, K., Chandak, P., Wang, Q., Havaldar, S., Vaid, A., Leskovec, J., Nadkarni, G. N., Glicksberg, B. S., Gehlenborg, N. & Zitnik, M. A foundation model for clinician-centered drug repurposing. Nature Medicine, 1–13 (2024).

42. Jumper, J., Evans, R., Pritzel, A., Green, T., Figurnov, M., Ronneberger, O., Tunyasuvunakool, K., Bates, R., Žídek, A., Potapenko, A., et al. Highly accurate protein structure prediction with AlphaFold. nature 596, 583–589 (2021).

43. Tunyasuvunakool, K., Adler, J., Wu, Z., Green, T., Zielinski, M., Žídek, A., Bridgland, A., Cowie, A., Meyer, C., Laydon, A., et al. Highly accurate protein structure prediction for the human proteome. Nature 596, 590–596 (2021).

44. Senior, A. W., Evans, R., Jumper, J., Kirkpatrick, J., Sifre, L., Green, T., Qin, C., Žídek, A., Nelson, A. W., Bridgland, A., et al. Improved protein structure prediction using potentials from deep learning. Nature 577, 706–710 (2020).

45. Abramson, J., Adler, J., Dunger, J., Evans, R., Green, T., Pritzel, A., Ronneberger, O., Willmore, L., Ballard, A. J., Bambrick, J., et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. Nature, 1–3 (2024).

46. Zambaldi, V., La, D., Chu, A. E., Patani, H., Danson, A. E., Kwan, T. O., Frerix, T., Schneider, R. G., Saxton, D., Thillaisundaram, A., et al. De novo design of high-affinity protein binders with AlphaProteo. arXiv preprint arXiv:2409.08022 (2024).

47. Ren, F., Ding, X., Zheng, M., Korzinkin, M., Cai, X., Zhu, W., Mantsyzov, A., Aliper, A., Aladinskiy, V., Cao, Z., et al. AlphaFold accelerates artificial intelligence powered drug discovery: efficient discovery of a novel CDK20 small molecule inhibitor. Chemical science 14, 1443–1452 (2023).

48. Vaswani, A. Attention is all you need. Advances in Neural Information Processing Systems (2017).

49. Zhang, S., Dong, L., Li, X., Zhang, S., Sun, X., Wang, S., Li, J., Hu, R., Zhang, T., Wu, F., et al. Instruction tuning for large language models: A survey. arXiv preprint arXiv:2308.10792 (2023).

50. Kaufmann, T., Weng, P., Bengs, V. & Hüllermeier, E. A survey of reinforcement learning from human feedback. arXiv preprint arXiv:2312.14925 (2023).

51. Liu, Y. & Lapata, M. Text summarization with pretrained encoders. arXiv preprint arXiv:1908.08345 (2019).

52. Kenton, J. D. M.-W. C. & Toutanova, L. K. BERT: Pre-training of deep bidirectional transformers for language understanding in Proceedings of naacL-HLT 1 (2019).

53. Luo, X., Rechardt, A., Sun, G., Nejad, K. K., Yáñez, F., Yilmaz, B., Lee, K., Cohen, A. O., Borghesani, V., Pashkov, A., et al. Large language models surpass human experts in predicting neuroscience results. Nature human behaviour, 1–11 (2024).

54. Seidl, P., Vall, A., Hochreiter, S. & Klambauer, G. Enhancing activity prediction models in drug discovery with the ability to understand human language in International Conference on Machine Learning (2023), 30458–30490.

55. Rives, A., Meier, J., Sercu, T., Goyal, S., Lin, Z., Liu, J., Guo, D., Ott, M., Zitnick, C. L., Ma, J., et al. Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences. Proceedings of the National Academy of Sciences 118, e2016239118 (2021).

56. Lin, Z., Akin, H., Rao, R., Hie, B., Zhu, Z., Lu, W., Smetanin, N., Verkuil, R., Kabeli, O., Shmueli, Y., et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. Science 379, 1123–1130 (2023).

57. Alley, E. C., Khimulya, G., Biswas, S., AlQuraishi, M. & Church, G. M. Unified rational protein engineering with sequence-based deep representation learning. Nature methods 16, 1315–1322 (2019).

58. Ferruz, N., Schmidt, S. & Höcker, B. ProtGPT2 is a deep unsupervised language model for protein design. Nature communications 13, 4348 (2022).

59. Nguyen, E., Poli, M., Durrant, M. G., Kang, B., Katrekar, D., Li, D. B., Bartie, L. J., Thomas, A. W., King, S. H., Brixi, G., et al. Sequence modeling and design from molecular to genome scale with Evo. Science 386, eado9336 (2024).

60. Dalla-Torre, H., Gonzalez, L., Mendoza-Revilla, J., Lopez Carranza, N., Grzywaczewski, A. H., Oteri, F., Dallago, C., Trop, E., de Almeida, B. P., Sirelkhatim, H., et al. Nucleotide Transformer: building and evaluating robust foundation models for human genomics. Nature Methods, 1–11 (2024).

61. Cornman, A., West-Roberts, J., Camargo, A. P., Roux, S., Beracochea, M., Mirdita, M., Ovchinnikov, S. & Hwang, Y. The OMG dataset: An Open MetaGenomic corpus for mixed-modality genomic language modeling. bioRxiv, 2024–08 (2024).

62. Zhuo, L., Chi, Z., Xu, M., Huang, H., Zheng, H., He, C., Mao, X.-L. & Zhang, W. Protllm: An interleaved protein-language llm with protein-as-word pre-training. arXiv preprint arXiv:2403.07920 (2024).

63. Pei, Q., Zhang, W., Zhu, J., Wu, K., Gao, K., Wu, L., Xia, Y. & Yan, R. Biot5: Enriching cross-modal integration in biology with chemical knowledge and natural language associations. arXiv preprint arXiv:2310.07276 (2023).

64. Anonymous. Parameter Efficient Graph Encoding for Large Language Models 2025. https://openreview.net/forum?id=RbcXV63ZJk.

65. Cui, H., Wang, C., Maan, H., Pang, K., Luo, F., Duan, N. & Wang, B. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. Nature Methods, 1–11 (2024).

66. Chen, Y. & Zou, J. GenePT: a simple but effective foundation model for genes and cells built from ChatGPT. bioRxiv, 2023–10 (2024).

67. Theodoris, C. V., Xiao, L., Chopra, A., Chaffin, M. D., Al Sayed, Z. R., Hill, M. C., Mantineo, H., Brydon, E. M., Zeng, Z., Liu, X. S., et al. Transfer learning enables predictions in network biology. Nature 618, 616–624 (2023).

68. Schaar, A. C., Tejada-Lapuerta, A., Palla, G., Gutgesell, R., Halle, L., Minaeva, M., Vornholz, L., Dony, L., Drummer, F., Bahrami, M., et al. Nicheformer: a foundation model for single-cell and spatial omics. bioRxiv, 2024–04 (2024).

69. Levine, D., Rizvi, S. A., Lévy, S., Pallikkavaliyaveetil, N., Zhang, D., Chen, X., Ghadermarzi, S., Wu, R., Zheng, Z., Vrkic, I., et al. Cell2Sentence: teaching large language models the language of biology. BioRxiv, 2023–09 (2023).

70. Xia, Y., Jin, P., Xie, S., He, L., Cao, C., Luo, R., Liu, G., Wang, Y., Liu, Z., Chen, Y.-J., et al. NatureLM: Deciphering the Language of Nature for Scientific Discovery. arXiv preprint arXiv:2502.07527 (2025).

71. Wang, L., Ma, C., Feng, X., Zhang, Z., Yang, H., Zhang, J., Chen, Z., Tang, J., Chen, X., Lin, Y., et al. A survey on large language model based autonomous agents. Frontiers of Computer Science 18, 186345 (2024).

72. Shanahan, M., McDonell, K. & Reynolds, L. Role play with large language models. Nature 623, 493–498 (2023).

73. Qian, C., Cong, X., Yang, C., Chen, W., Su, Y., Xu, J., Liu, Z. & Sun, M. Communicative agents for software development. arXiv preprint arXiv:2307.07924 6 (2023).

74. Hong, S., Zheng, X., Chen, J., Cheng, Y., Wang, J., Zhang, C., Wang, Z., Yau, S. K. S., Lin, Z., Zhou, L., et al. Metagpt: Meta programming for multi-agent collaborative framework. arXiv preprint arXiv:2308.00352 (2023).

75. Talebirad, Y. & Nadiri, A. Multi-agent collaboration: Harnessing the power of intelligent llm agents. arXiv preprint arXiv:2306.03314 (2023).

76. Hao, S., Gu, Y., Ma, H., Hong, J. J., Wang, Z., Wang, D. Z. & Hu, Z. Reasoning with language model is planning with world model. arXiv preprint arXiv:2305.14992 (2023).

77. Huang, W., Abbeel, P., Pathak, D. & Mordatch, I. Language models as zero-shot planners: Extracting actionable knowledge for embodied agents in International conference on machine learning (2022), 9118–9147.

78. Song, C. H., Wu, J., Washington, C., Sadler, B. M., Chao, W.-L. & Su, Y. Llm-planner: Few-shot grounded planning for embodied agents with large language models in Proceedings of the IEEE/CVF International Conference on Computer Vision (2023), 2998–3009.

79. Wang, Z., Cai, S., Chen, G., Liu, A., Ma, X. & Liang, Y. Describe, explain, plan and select: Interactive planning with large language models enables open-world multi-task agents. arXiv preprint arXiv:2302.01560 (2023).

80. Yao, S., Yu, D., Zhao, J., Shafran, I., Griffiths, T., Cao, Y. & Narasimhan, K. Tree of thoughts: Deliberate problem solving with large language models. Advances in Neural Information Processing Systems 36 (2024).

81. Parisi, A., Zhao, Y. & Fiedel, N. Talm: Tool augmented language models. arXiv preprint arXiv:2205.12255 (2022).

82. Schick, T., Dwivedi-Yu, J., Dessì\`, R., Raileanu, R., Lomeli, M., Hambro, E., Zettlemoyer, L., Cancedda, N. & Scialom, T. Toolformer: Language models can teach themselves to use tools. Advances in Neural Information Processing Systems 36, 68539–68551 (2023).

83. Qin, Y., Hu, S., Lin, Y., Chen, W., Ding, N., Cui, G., Zeng, Z., Zhou, X., Huang, Y., Xiao, C., et al. Tool learning with foundation models. ACM Computing Surveys 57, 1–40 (2024).

84. Cai, T., Wang, X., Ma, T., Chen, X. & Zhou, D. Large language models as tool makers. arXiv preprint arXiv:2305.17126 (2023).

85. Shinn, N., Cassano, F., Gopinath, A., Narasimhan, K. & Yao, S. Reflexion: Language agents with verbal reinforcement learning. Advances in Neural Information Processing Systems 36 (2024).

86. Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K. & Press, O. Swe-agent: Agent-computer interfaces enable automated software engineering. arXiv preprint arXiv:2405.15793 (2024).

87. Qian, C., Dang, Y., Li, J., Liu, W., Chen, W., Yang, C., Liu, Z. & Sun, M. Experiential co-learning of software-developing agents. arXiv preprint arXiv:2312.17025 (2023).

88. Gottweis, J., Weng, W.-H., Daryin, A., Tu, T., Palepu, A., Sirkovic, P., Myaskovsky, A., Weissenberger, F., Rong, K., Tanno, R., et al. Towards an AI co-scientist. arXiv preprint arXiv:2502.18864 (2025).

89. Schmidgall, S., Su, Y., Wang, Z., Sun, X., Wu, J., Yu, X., Liu, J., Liu, Z. & Barsoum, E. Agent Laboratory: Using LLM Agents as Research Assistants. arXiv preprint arXiv:2501.04227 (2025).

90. Swanson, K., Wu, W., Bulaong, N. L., Pak, J. E. & Zou, J. The virtual lab: Ai agents design new sars-cov-2 nanobodies with experimental validation. bioRxiv, 2024–11 (2024).

91. Lu, C., Lu, C., Lange, R. T., Foerster, J., Clune, J. & Ha, D. The ai scientist: Towards fully automated open-ended scientific discovery. arXiv preprint arXiv:2408.06292 (2024).

92. M. Bran, A., Cox, S., Schilter, O., Baldassari, C., White, A. D. & Schwaller, P. Augmenting large language models with chemistry tools. Nature Machine Intelligence, 1–11 (2024).

93. Boiko, D. A., MacKnight, R., Kline, B. & Gomes, G. Autonomous chemical research with large language models. Nature 624, 570–578 (2023).

94. Gao, S., Zhu, R., Kong, Z., Noori, A., Su, X., Ginder, C., Tsiligkaridis, T. & Zitnik, M. TxAgent: An AI Agent for Therapeutic Reasoning Across a Universe of Tools. arXiv preprint arXiv:2503.10970 (2025).

95. Aleixo, E. L., Colonna, J. G., Cristo, M. & Fernandes, E. Catastrophic forgetting in deep learning: A comprehensive taxonomy. arXiv preprint arXiv:2312.10549 (2023).

# Supplementary Material

## Version control

## V0 (25 March 2025) → V1

\- Upgraded the Agentic-Tx system's orchestrator from Gemini 2.0 to Gemini 2.5. This enhancement results in significant performance improvements in complex workflow orchestration, as detailed in Table 3.

\- Added performance results of TxGemma-Predict and TxGemma-Chat (trained only on commercially licensed datasets) for binary classification (Table S.17), regression, and generation tasks (Table S.18).

## A Summary

• Data details as listed in Section B:

Table S.1: Excluded TDC tasks and reasons for exclusion.

Table S.2: Number of samples in training, validation, and test sets for all binary classification tasks.

\- Table S.3: Number of samples in training, validation, and test sets for all regression and generation tasks.

\- Table S.4: Descriptions of the binary classification tasks.

\- Table S.5: Descriptions of the regression and generation tasks.

\- Table S.6 Types of features in the processed TDC data along with illustrative examples.

– Figure S.1: Distribution of TDC task sizes, aggregated over train, validation, and test sets.

- Method and modeling details as listed in Section C:

\- Table S.7 Examples of prompts for binary classification tasks.

\- Table S.8 Examples of prompts for regression and generation tasks.

\- Table S.9 Example of a 10-shot prompt for a binary classification task.

\- Table S.10 Example of prompts for predicting adverse events in clinical trials.

\- Table S.11 Example of Agentic-Tx response to a chemical preference question.

\- Table S.12 List of tools available to Agentic-Tx.

\- Figure S.2 Distribution of Tanimoto similarities for 10 nearest neighbors by dataset splits in the AMES task.

\- Section C.1 Details about Wilcoxon signed-rank test used to assess model performance.

• Additional results as listed in Section D:

Additional prediction results for TxGemma (Section D.1)

\* Table S.13 Performance on binary classification tasks for specialist SOTA, base Gemma-2, and TxGemma-Predict models.

\* Table S.14 Performance on regression and generation tasks for specialist SOTA, base Gemma-2, and TxGemma-Predict models.

\* Table S.15 Performance on binary classification tasks for TxGemma-Predict, TxGemma-Chat, and Tx-LLM models.

\* Table S.16 Performance on regression and generation tasks for TxGemma-Predict, TxGemma-Chat, and Tx-LLM models.

\* Table S.17 Performance on binary classification tasks for TxGemma-Predict and TxGemma-Chat models trained only on datasets with commercial licenses.

\* Table S.18 Performance on regression and generation tasks for TxGemma-Predict and TxGemma-Chat models trained only on datasets with commercial licenses.

\* Figure S.4 Performance of TxGemma-27B-Predict compared to generalist and specialist SOTA models.

\* Figure S.5 Comparison of TxGemma-27B-Predict with LlaSMol on select small molecule tasks.

\* Figure S.6 Comparison of TxGemma-27B-Predict with MolE on select small molecule tasks.

\* Figure S.11 Inference speed of TxGemma models at various sizes.

\* Figure S.12 Percent contamination for datasets and cosine similarity analysis.

\* Figure S.13 Performance on contaminated datasets before and after filtering out contaminated datapoints.

\* Figure S.16 Performance by feature type of all TxGemma-Predict sizes.

\* Figure S.17 Comparison of TxGemma-Predict performances over different sizes and with Gemma-2 models.

\* Figure S.18 Correlations of TxGemma-27B-Predict predictions for toxicity and clinical trial approval tasks.

- Conversing with TxGemma-27B-Predict and TxGemma-27B-Chat (Section D.2)

\* Figure S.7 Comparison of TxGemma-27B-Predict, TxGemma-27B-Chat, and Gemma-2-27B on MMLU.

\* Figure S.8 Example of a dialogue with TxGemma-27B-Predict about general topics.

\* Figure S.9 Example of a multi-turn dialogue with TxGemma-27B-Predict about its predictions.

\* Figure S.10 Example of a prompt format the enables TxGemma-Chat to provide reasoning for challenging tasks.

- Additional Agentic-Tx Results (Section D.3)

\* Figure S.14 Agentic-Tx tool use frequencies for chemical preference and HLE benchmarks.

\* Figure S.15 Agentic-Tx tool use frequency per question for chemical preference questions.

\- Proof-of-concept example using TxGemma (Section D.4)

\* Figure S.3 Illustration of a possible application of TxGemma to end-to-end therapeutic development.

## B Data details

This section provides a breakdown of the tasks used in our study, including information on excluded tasks and the size of training, validation, and test sets for binary classification, regression, and generation tasks.

As previously mentioned, we excluded a small number of tasks from TDC for various reasons. Table S.1 provides an overview of the excluded tasks and the rationale behind their exclusion. The primary reasons for exclusion were the tasks' relevance to the study, limitations of LLMs, and specific data characteristics, such as the absence of clear metrics or redundancy. For instance, tasks like QM7b, QM8, and QM9, which focus on predicting quantum properties, were not directly relevant to the study's focus on therapeutic development. Similarly, IEDB Jespersen and PDB Jespersen were excluded due to their small size and the complexity of implementing token prediction, as opposed to binary classification, within an LLM framework. Tasks such as DrugBank DDI, TWOSIDES, and USPTO Catalyst posed challenges due to the large number of potential labels, making them difficult for LLMs to process effectively. MOSES, ZINC, and ChEMBL were excluded because they lacked well-defined evaluation metrics. Finally, USPTO 50K and USPTO Reaction were excluded as they either overlapped with or were subsets of the USPTO task.

Tables S.2 and S.3 specify the number of samples in the training, validation, and test sets for the included binary classification, regression, and generation tasks, respectively. Substantial variability in task sizes across different tasks is shown in these tables. The binary classification tasks range from 196 to 1,406,988 samples, while the regression and generation tasks range from 345 to 775,767 samples. This variability highlights the diverse data availability landscape across various tasks. Figure S.1 provides a visual representation of the distribution of TDC task sizes, aggregated across train, validation, and test sets. For tasks encompassing multiple subtasks, like ToxCast, the task size is computed by summing the sizes of each individual dataset.

![](images/053ab82e4fda602330194a0c974c8022b8dc1fef68cd3060836af78b09c8ccb4.webp)  
Figure S.1 | Distribution of TDC task sizes, aggregated over train, validation, and test sets. For tasks containing multiple datasets, such as ToxCast which contains data for more than 600 different assays, the task size is calculated by summing over the sizes for each dataset.

Tables S.4 and S.5 provide a brief description of the tasks, as well as the types of inputs (e.g. protein, small molecules, etc.). These tasks are diverse and encompass many different aspects of development. Some tasks corresponding to gene-disease association or protein-protein interaction prediction are useful for early-stage development, in order to identify mechanisms of disease and relevant targets. Predictions of antibody affinity, drug-target interaction, high-throughput screening, drug synergy are useful for intermediate development steps that involve proposing candidate therapeutics based on their interaction with a target. Predictions of toxicity, pharmacokinetics, and developability are useful for filtering candidates down based on favorable druglike properties. Predictions of clinical trial outcome, reaction yields, retrosynthesis are useful for late-stage development where understanding the likelihood of clinical trial approval and manufacturing potential are critical. There are also tasks that are highly specific for particular therapeutics types, which include predictions of CRISPR repair, peptide-MHC binding, miRNA-Target interaction, and TCR-epitope binding.

Binary classification tasks always output “(A)” or “(B)”, where “(A)” is a negative answer to the question which is specified in the prompt and “(B)” is a positive answer. Regression tasks output an integer between

0 and 1000, which can be transformed back into the original task-specific label space. The output of the USPTO generation task is the SMILES string of the predicted molecules. Table S.6 lists the different types of inputs in the processed TDC data along with illustrative examples.

Table S.1 | Excluded TDC tasks and reasons for exclusion. The tasks were excluded primarily due to their relevance to the study, limitations inherent to large language models (LLMs), and specific data characteristics, such as a lack of clear evaluation metrics or redundancy.

<table><tr><td>Task Name</td><td>Reason for Exclusion</td></tr><tr><td>QM7b</td><td>Prediction of quantum properties is not closely related to therapeutic development.</td></tr><tr><td>QM8</td><td>Prediction of quantum properties is not closely related to therapeutic development.</td></tr><tr><td>QM9</td><td>Prediction of quantum properties is not closely related to therapeutic development.</td></tr><tr><td>IEDB Jespersen</td><td>Amount of data is small, and token prediction is more difficult to implement in a LLM than binary classification.</td></tr><tr><td>PDB Jespersen</td><td>Amount of data is small, and token prediction is more difficult to implement in a LLM than binary classification.</td></tr><tr><td>DrugBank DDI</td><td>Large number of possible labels is difficult to implement in a LLM.</td></tr><tr><td>TWOSIDES</td><td>Large number of possible labels is difficult to implement in a LLM.</td></tr><tr><td>USPTO Catalyst</td><td>Large number of possible labels is difficult to implement in a LLM.</td></tr><tr><td>MOSES</td><td>No clear metric.</td></tr><tr><td>ZINC</td><td>No clear metric.</td></tr><tr><td>ChEMBL</td><td>No clear metric.</td></tr><tr><td>USPTO 50K</td><td>Subset of USPTO.</td></tr><tr><td>USPTO Reaction</td><td>Same data as USPTO.</td></tr></table>

Table S.2 | Number of samples in training, validation, and test sets for all binary classification tasks. The binary classification tasks range in size from a minimum of 196 samples (Carcinogens Lagunin) to a maximum of 1,406,988 samples (butkiewicz), highlighting the considerable variability in data availability across different tasks. The task type and split type are also indicated following the TDC classification and recommendation.

<table><tr><td>Task Name</td><td>Task Type</td><td>Split Type</td><td>Training Size</td><td>Validation Size</td><td>Test Size</td></tr><tr><td>AMES</td><td>Toxicity</td><td>Scaffold</td><td>5,093</td><td>728</td><td>1,457</td></tr><tr><td>BBB Martins</td><td>Pharmacokinetics</td><td>Scaffold</td><td>1,421</td><td>203</td><td>406</td></tr><tr><td>Bioavailability Ma</td><td>Pharmacokinetics</td><td>Scaffold</td><td>1,344</td><td>192</td><td>384</td></tr><tr><td>CYP1A2 Veith</td><td>Pharmacokinetics</td><td>Scaffold</td><td>8,805</td><td>1,257</td><td>2,517</td></tr><tr><td>CYP2C19 Veith</td><td>Pharmacokinetics</td><td>Scaffold</td><td>8,865</td><td>1,266</td><td>2,534</td></tr><tr><td>CYP2C9 Substrate CarbonMangels</td><td>Pharmacokinetics</td><td>Scaffold</td><td>467</td><td>67</td><td>135</td></tr><tr><td>CYP2C9 Veith</td><td>Pharmacokinetics</td><td>Scaffold</td><td>8,463</td><td>1,210</td><td>2,419</td></tr><tr><td>CYP2D6 Substrate CarbonMangels</td><td>Pharmacokinetics</td><td>Scaffold</td><td>465</td><td>67</td><td>135</td></tr><tr><td>CYP2D6 Veith</td><td>Pharmacokinetics</td><td>Scaffold</td><td>9,191</td><td>1,313</td><td>2,626</td></tr><tr><td>CYP3A4 Substrate CarbonMangels</td><td>Pharmacokinetics</td><td>Scaffold</td><td>468</td><td>67</td><td>135</td></tr><tr><td>CYP3A4 Veith</td><td>Pharmacokinetics</td><td>Scaffold</td><td>8,628</td><td>1,233</td><td>2,467</td></tr><tr><td>Carcinogens Lagunin</td><td>Toxicity</td><td>Scaffold</td><td>196</td><td>28</td><td>56</td></tr><tr><td>ClinTox</td><td>Toxicity</td><td>Scaffold</td><td>1,034</td><td>147</td><td>297</td></tr><tr><td>DILI</td><td>Toxicity</td><td>Scaffold</td><td>325</td><td>54</td><td>96</td></tr><tr><td>HIA Hou</td><td>Pharmacokinetics</td><td>Scaffold</td><td>403</td><td>58</td><td>117</td></tr><tr><td>HIV*</td><td>High-throughput screening</td><td>Scaffold</td><td>28,788</td><td>4,112</td><td>8,227</td></tr><tr><td>HuRI</td><td>Protein-protein interaction</td><td>Cold-start</td><td>45,855</td><td>987</td><td>3,694</td></tr><tr><td>MHC1 IEDB IMGT Nielsen</td><td>Peptide-MHC binding</td><td>Random</td><td>130,190</td><td>18,598</td><td>37,197</td></tr><tr><td>MHC2 IEDB Jensen</td><td>Peptide-MHC binding</td><td>Random</td><td>93,997</td><td>13,428</td><td>26,856</td></tr><tr><td>PAMPA NCATS</td><td>Pharmacokinetics</td><td>Scaffold</td><td>1,423</td><td>203</td><td>408</td></tr><tr><td>Pgp Broccatelli</td><td>Pharmacokinetics</td><td>Scaffold</td><td>851</td><td>122</td><td>245</td></tr><tr><td>SARSCOV2 3CLPro Diamond</td><td>High-throughput screening</td><td>Scaffold</td><td>616</td><td>88</td><td>176</td></tr><tr><td>SARSCoV2 Vitro Touret</td><td>High-throughput screening</td><td>Scaffold</td><td>1,038</td><td>148</td><td>298</td></tr><tr><td>SAbDab Chen</td><td>Developability</td><td>Random</td><td>1,686</td><td>241</td><td>482</td></tr><tr><td>Skin Reaction</td><td>Toxicity</td><td>Scaffold</td><td>282</td><td>40</td><td>82</td></tr><tr><td>Tox21</td><td>Toxicity</td><td>Scaffold</td><td>54,556</td><td>7,790</td><td>15,600</td></tr><tr><td>ToxCast</td><td>Toxicity</td><td>Scaffold</td><td>1,073,279</td><td>153,099</td><td>307,282</td></tr><tr><td>butkiewicz</td><td>High-throughput screening</td><td>Random</td><td>1,406,988</td><td>200,998</td><td>40,1997</td></tr><tr><td>hERG</td><td>Toxicity</td><td>Scaffold</td><td>457</td><td>66</td><td>132</td></tr><tr><td>hERG Karim</td><td>Toxicity</td><td>Scaffold</td><td>9,411</td><td>1,344</td><td>2,690</td></tr><tr><td>herg central</td><td>Toxicity</td><td>Scaffold</td><td>214,825</td><td>30,689</td><td>61,379</td></tr><tr><td>miRTarBase</td><td>miRNA-target interaction</td><td>Random</td><td>559,591</td><td>79,948</td><td>159,889</td></tr><tr><td>phase1</td><td>Clinical trial outcome</td><td>Cold-start</td><td>1,546</td><td>258</td><td>598</td></tr><tr><td>phase2</td><td>Clinical trial outcome</td><td>Cold-start</td><td>5,792</td><td>716</td><td>1,282</td></tr><tr><td>phase3</td><td>Clinical trial outcome</td><td>Cold-start</td><td>41,25</td><td>532</td><td>1,084</td></tr><tr><td>weber</td><td>TCR-epitope binding</td><td>Cold-start</td><td>33,013</td><td>4,748</td><td>9,421</td></tr></table>

\* To predict whether compounds have Anti-HIV properties.

Table S.3 | Number of samples in training, validation, and test sets for all regression and generation tasks. The regression and generation tasks vary significantly in size, ranging from a minimum of 345 samples (Protein SAbDab) to a maximum of 775,767 samples (USPTO). The task type and split type are also indicated following the TDC classification and recommendation.

<table><tr><td>Task Name</td><td>Task Type</td><td>Split Type</td><td>Training Size</td><td>Validation Size</td><td>Test Size</td></tr><tr><td>BindingDB Patent</td><td>Drug-target interaction</td><td>Temporal</td><td>146,800</td><td>36,630</td><td>49,028</td></tr><tr><td>BindingDB ic50</td><td>Drug-target interaction</td><td>Cold-start</td><td>375,127</td><td>7,531</td><td>31,495</td></tr><tr><td>BindingDB kd</td><td>Drug-target interaction</td><td>Cold-start</td><td>19,034</td><td>376</td><td>2,321</td></tr><tr><td>BindingDB ki</td><td>Drug-target interaction</td><td>Cold-start</td><td>57,656</td><td>1,189</td><td>4,709</td></tr><tr><td>Buchwald Hartwig</td><td>Reaction yields</td><td>Random</td><td>2,768</td><td>396</td><td>791</td></tr><tr><td>Caco2 Wang</td><td>Pharmacokinetics</td><td>Scaffold</td><td>637</td><td>91</td><td>182</td></tr><tr><td>Clearance Hepatocyte AZ</td><td>Pharmacokinetics</td><td>Scaffold</td><td>848</td><td>122</td><td>243</td></tr><tr><td>Clearance Microsome AZ</td><td>Pharmacokinetics</td><td>Scaffold</td><td>770</td><td>111</td><td>221</td></tr><tr><td>DAVIS</td><td>Drug-target interaction</td><td>Cold-start</td><td>12,455</td><td>266</td><td>1,064</td></tr><tr><td>DisGeNET</td><td>Gene-disease association</td><td>Random</td><td>39,425</td><td>5,621</td><td>11,200</td></tr><tr><td>DrugComb Bliss</td><td>Drug synergy</td><td>Combination</td><td>207,772</td><td>29,618</td><td>59,708</td></tr><tr><td>DrugComb CSS</td><td>Drug synergy</td><td>Combination</td><td>207,772</td><td>29,618</td><td>59,708</td></tr><tr><td>DrugComb HSA</td><td>Drug synergy</td><td>Combination</td><td>207,772</td><td>29,618</td><td>59,708</td></tr><tr><td>DrugComb Loewe</td><td>Drug synergy</td><td>Combination</td><td>207,772</td><td>29,618</td><td>59,708</td></tr><tr><td>DrugComb ZIP</td><td>Drug synergy</td><td>Combination</td><td>207,772</td><td>29,618</td><td>59,708</td></tr><tr><td>GDSC1</td><td>Drug response</td><td>Random</td><td>124,117</td><td>17,731</td><td>35,462</td></tr><tr><td>GDSC2</td><td>Drug response</td><td>Random</td><td>64,892</td><td>9,270</td><td>18,541</td></tr><tr><td>Half Life Obach</td><td>Pharmacokinetics</td><td>Scaffold</td><td>465</td><td>67</td><td>135</td></tr><tr><td>KIBA</td><td>Drug-target interaction</td><td>Cold-start</td><td>59,326</td><td>1,042</td><td>4,524</td></tr><tr><td>LD50 Zhu</td><td>Toxicity</td><td>Scaffold</td><td>5,168</td><td>739</td><td>1,478</td></tr><tr><td>Leenay</td><td>CRISPR repair</td><td>Random</td><td>5,325</td><td>760</td><td>1,520</td></tr><tr><td>Lipophilicity AstraZeneca</td><td>Pharmacokinetics</td><td>Scaffold</td><td>2,940</td><td>420</td><td>840</td></tr><tr><td>OncoPolyPharmacology</td><td>Drug synergy</td><td>Combination</td><td>16,014</td><td>2,331</td><td>4,707</td></tr><tr><td>PPBR AZ</td><td>Pharmacokinetics</td><td>Scaffold</td><td>1,952</td><td>279</td><td>559</td></tr><tr><td>Protein SAbDab</td><td>Antibody affinity</td><td>Random</td><td>345</td><td>49</td><td>99</td></tr><tr><td>Solubility AqSolDB</td><td>Pharmacokinetics</td><td>Scaffold</td><td>6,988</td><td>998</td><td>1,996</td></tr><tr><td>TAP</td><td>Developability</td><td>Random</td><td>845</td><td>120</td><td>240</td></tr><tr><td>USPTO</td><td>Retrosynthesis</td><td>Random</td><td>775,767</td><td>110,824</td><td>221,648</td></tr><tr><td>USPTO Yields</td><td>Reaction yields</td><td>Random</td><td>597,546</td><td>85,364</td><td>170,728</td></tr><tr><td>VDss Lombardo</td><td>Pharmacokinetics</td><td>Scaffold</td><td>791</td><td>113</td><td>226</td></tr></table>

Table S.4 | Inputs and task descriptions for binary classification tasks. All output responses are either (A) for negative or (B) for positive.

<table><tr><td>Task Name</td><td>Input</td><td>Description</td></tr><tr><td>AMES</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it is mutagenic.</td></tr><tr><td>BBB Martins</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it can cross the blood-brain barrier.</td></tr><tr><td>Bioavailability Ma</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it is orally available.</td></tr><tr><td>CYP1A2 Veith</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it inhibits CYP1A2.</td></tr><tr><td>CYP2C19 Veith</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it inhibits CYP2C19.</td></tr><tr><td>CYP2C9 Substrate CarbonMangels</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it is a substrate to CYP2C9.</td></tr><tr><td>CYP2C9 Veith</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it inhibits CYP2C9.</td></tr><tr><td>CYP2D6 Substrate CarbonMangels</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it is a substrate to CYP2D6.</td></tr><tr><td>CYP2D6 Veith</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it inhibits CYP2D6.</td></tr><tr><td>CYP3A4 Substrate CarbonMangels</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it is a substrate to CYP3A4.</td></tr><tr><td>CYP3A4 Veith</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it inhibits CYP3A4.</td></tr><tr><td>Carcinogens Lagunin</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it is a carcinogen.</td></tr><tr><td>ClinTox</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it is toxic.</td></tr><tr><td>DILI</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it can cause liver injury.</td></tr><tr><td>HIA Hou</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it is absorbed in the human intestine.</td></tr><tr><td>HIV*</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it has anti-HIV activity.</td></tr><tr><td>HuRI</td><td>Protein</td><td>Given the amino acid sequences of two proteins, predict whether the proteins interact.</td></tr><tr><td>MHC1 IEDB IMGT Nielsen</td><td>Protein</td><td>Given the amino acid of the peptide and pseudo amino acid of MHC 1, predict whether the peptide binds to the MHC.</td></tr><tr><td>MHC2 IEDB Jensen</td><td>Protein</td><td>Given the amino acid of the peptide and pseudo amino acid of MHC 2, predict whether the peptide binds to the MHC.</td></tr><tr><td>PAMPA NCATS</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it is permeable in a PAMPA assay.</td></tr><tr><td>Pgp Broccatelli</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it inhibits Pgp.</td></tr><tr><td>SARSCOV2 3CLPro Diamond</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it binds SARS-CoV-2 3CL protease.</td></tr><tr><td>SARSCoV2 Vitro Touret</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it inhibits SARS-CoV-2 replication.</td></tr><tr><td>SAbDab Chen</td><td>Protein</td><td>Given an antibody heavy chain and light chain sequence, whether it is developable.</td></tr><tr><td>Skin Reaction</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it can cause skin reaction.</td></tr><tr><td>Tox21</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it is toxic in various assays.</td></tr><tr><td>ToxCast</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it is toxic in various assays.</td></tr><tr><td>butkiewicz</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it is active against various proteins.</td></tr><tr><td>hERG</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it blocks hERG.</td></tr><tr><td>hERG Karim</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it inhibits hERG.</td></tr><tr><td>herg central</td><td>Small molecule</td><td>Given a drug SMILES, predict whether it inhibits hERG.</td></tr><tr><td>miRTarBase</td><td>Nucleic acid &amp; protein</td><td>Given the miRNA mature and target amino acid, predict whether they interact.</td></tr><tr><td>phase1</td><td>Small molecule &amp; disease</td><td>Given a drug SMILES and disease, predict whether the phase 1 trial will be approved.</td></tr><tr><td>phase2</td><td>Small molecule &amp; disease</td><td>Given a drug SMILES and disease, predict whether the phase 2 trial will be approved.</td></tr><tr><td>phase3</td><td>Small molecule &amp; disease</td><td>Given a drug SMILES and disease, predict whether the phase 3 trial will be approved.</td></tr><tr><td>weber</td><td>Protein</td><td>Given the amino acid of the epitope and a T-cell receptor (amino acid of the hypervariable CDR3 loop), predict whether the epitope binds to the TCR.</td></tr></table>

\* To predict whether compounds have Anti-HIV properties.

Table S.5 | Inputs and task descriptions for regression and generation tasks. Regression task outputs are integers between 0 and 1000, which represents a binned transformation of the original numeric label. On evaluation, the integer output is transformed back into the original numeric label space. For the USPTO generation task, the output is the SMILES string of the predicted set of small molecules.

<table><tr><td>Task Name</td><td>Input</td><td>Description</td></tr><tr><td>BindingDB Patent</td><td>Protein &amp; small molecule</td><td>Given the target amino acid and drug SMILES, predict their binding affinity.</td></tr><tr><td>BindingDB ic50</td><td>Protein</td><td>Given the target amino acid and drug SMILES, predict their IC50.</td></tr><tr><td>BindingDB kd</td><td>Protein</td><td>Given the target amino acid and drug SMILES, predict their Kd.</td></tr><tr><td>BindingDB ki</td><td>Protein</td><td>Given the target amino acid and drug SMILES, predict their Ki.</td></tr><tr><td>Buchwald Hartwig</td><td>Small molecule</td><td>Given a product, a catalyst, and a reactant SMILES, predict the reaction yield.</td></tr><tr><td>Caco2 Wang</td><td>Small molecule</td><td>Given a drug SMILES, predict the cell effective permeability.</td></tr><tr><td>Clearance Hepatocyte AZ</td><td>Small molecule</td><td>Given a drug SMILES, predict the activity of hepatocyte clearance.</td></tr><tr><td>Clearance Microsome AZ</td><td>Small molecule</td><td>Given a drug SMILES, predict the activity of microsome clearance.</td></tr><tr><td>DAVIS</td><td>Protein &amp; small molecule</td><td>Given the target amino acid and drug SMILES, predict their binding affinity.</td></tr><tr><td>DisGeNET</td><td>Protein &amp; disease</td><td>Given the disease description and the amino acid of the gene, predict their association.</td></tr><tr><td>DrugComb Bliss</td><td>Small molecule &amp; cell line</td><td>Given two drug SMILESs and a cell line description, predict the drug synergy level.</td></tr><tr><td>DrugComb CSS</td><td>Small molecule &amp; cell line</td><td>Given two drug SMILESs and a cell line description, predict the drug synergy level.</td></tr><tr><td>DrugComb HSA</td><td>Small molecule &amp; cell line</td><td>Given two drug SMILESs and a cell line description, predict the drug synergy level.</td></tr><tr><td>DrugComb Loewe</td><td>Small molecule &amp; cell line</td><td>Given two drug SMILESs and a cell line description, predict the drug synergy level.</td></tr><tr><td>DrugComb ZIP</td><td>Small molecule &amp; cell line</td><td>Given two drug SMILESs and a cell line description, predict the drug synergy level.</td></tr><tr><td>GDSC1</td><td>Small molecule &amp; cell line</td><td>Given a drug SMILES and a cell line description, predict the drug sensitivity level.</td></tr><tr><td>GDSC2</td><td>Small molecule &amp; cell line</td><td>Given a drug SMILES and a cell line description, predict the drug sensitivity level.</td></tr><tr><td>Half Life Obach</td><td>Small molecule</td><td>Given a drug SMILES, predict the half life duration.</td></tr><tr><td>KIBA</td><td>Protein &amp; small molecule</td><td>Given the target amino acid and drug SMILES, predict their binding affinity.</td></tr><tr><td>LD50 Zhu</td><td>Small molecule</td><td>Given a drug SMILES, predict its LD50 toxicity.</td></tr><tr><td>Leenay</td><td>Nucleic acid</td><td>Given a GuideSeq sequence, predict various properties.</td></tr><tr><td>Lipophilicity AstraZeneca</td><td>Small molecule</td><td>Given a drug SMILES, predict the lipohilicity.</td></tr><tr><td>OncoPolyPharmacology</td><td>Cell line &amp; small molecule</td><td>Given two drug SMILESs and a cell line description, predict the drug synergy level.</td></tr><tr><td>PPBR AZ</td><td>Small molecule</td><td>Given a drug SMILES, predict the plasma protein binding rate.</td></tr><tr><td>Protein SAbDab</td><td>Protein</td><td>Given the amino acid of the antibody and antigen, predict the binding affinity.</td></tr><tr><td>Solubility AqSolDB</td><td>Small molecule</td><td>Given a drug SMILES, predict the activity of solubility.</td></tr><tr><td>TAP</td><td>Protein</td><td>Given an antibody heavy chain and light chain sequence, predict its CDR length.</td></tr><tr><td>USPTO</td><td>Small molecule</td><td>Given the product SMILES, generate the reactant SMILESs.</td></tr><tr><td>USPTO Yields</td><td>Small molecule</td><td>Given a catalyst SMILES, reactant SMILES, and product SMILES, predict the yield.</td></tr><tr><td>VDss Lombardo</td><td>Small molecule</td><td>Given a drug SMILES, predict the volume of distributon.</td></tr></table>

Table S.6 | Types of drugs and targets found in our data. Features found in our data as well as their textual representation and an illustrative example. Protein sequences are divided into several subtypes: some proteins and peptides are represented using their full amino acid sequence whereas MHC molecules are represented using the amino acid pseudo-sequences that only use residues in contact with a peptide, and TCRs only use CDR3 hypervariable loops.

<table><tr><td>Representation Type</td><td>Representation</td><td>Example</td></tr><tr><td>Small Molecules</td><td>SMILES string</td><td>CN1C(=O)CN=C(C2=CCCCC2)c2cc(Cl)ccc21</td></tr><tr><td>Amino Acid: Proteins and peptides</td><td>Amino acid sequences</td><td>QLADETLLKV</td></tr><tr><td>Amino Acid: MHC molecules</td><td>Pseudo-sequences †</td><td>YFAMYGEKVAHTHVDTLYVRYHYYTWAEWAYTWY</td></tr><tr><td>Amino Acid: T cell receptors</td><td>CDR3 hypervariable loops</td><td>CSASEGTSSYEQYF</td></tr><tr><td>Nucleic acid</td><td>Nucleotide sequence</td><td>ACAGCCCAGCAGUUAUCACGGG</td></tr><tr><td>Disease</td><td>English text</td><td>Chronic myeloproliferative disease</td></tr><tr><td>Cell Line</td><td>English text</td><td>NU-1, stomach cell sourced from cancer</td></tr></table>

† Only for residues in contact with a peptide.

## C Method details

This section elaborates on the modeling choices employed in the development of TxGemma. Tables S.7 and S.8 illustrate prompts used for binary classification, regression, and generation tasks, showcasing the input structure for the model including the instructions and context provided to the model. Table S.9 provide a concrete example of few-shot prompting applied to a binary classification task using 10 examples with nearest-neighbor shots. Each dataset in our data is structured as a text prompt, consisting of instructions, context, a question, and the corresponding answer. To provide relevant background, we created 2-3 sentence contexts based on TDC dataset descriptions and literature searches. Prompts used for predicting adverse events in clinical trials based on the TrialBench dataset [1] are shown in Table S.10. To illustrate the reasoning process of Agentic-Tx, Table S.11 provides an example of the steps taken to answer a chemical preference question from ChemBench. Table S.12 also provides a comprehensive list of the tools available of Agentic-Tx. Section C.1 provides details of the Wilcoxon signed-rank test used to assess the performance of our models across all tasks.

We utilize random data points from the training set for few-shot learning during training. Although we use nearest neighbor shots for evaluation, we opt for random shots during training due to the higher intra-set similarity observed within the training data compared to between training and test sets, as illustrated in Figure S.2.

![](images/7d0f9f88c20b1cae944a103278e2865274bd14f55b048dd91aba26bb5d8a4109.webp)  
Figure S.2 | Distribution of the Tanimoto similarities for the 10 nearest neighbors in the AMES task. Nearest neighbors are calculated from the training set for training and validation sets, and from both the training and validation sets for the test set.

### C.1 Aggregated method comparison

For a pair of performances $(x_{i}, y_{i})$ of a task i, the test statistic of the Wilcoxon signed-rank test is calculated as the minimum of the positive-rank sum $(W^{+})$ and the negative-rank sum $(W^{-})$,

$$
W ^ {+} = \sum_ {X _ {i} > 0} R _ {i}\tag{1}
$$

$$
W ^ {-} = \sum_ {X _ {i} <   0} R _ {i}\tag{2}
$$

where $X_{i} = x_{i} - y_{i}$ and $R_{i}$ is the rank of $|x_{i} - y_{i}|$. In order to account for the differences in magnitudes for MAE and MSE metrics, we normalized all performances by the mean of the performances from both models. We also reversed the sign of MAEs and MSEs because lower MAEs and MSEs correspond to better performances.

Table S.7 | Example of prompts for binary classification tasks.

<table><tr><td>Instructions: Answer the following question about drug properties.</td></tr><tr><td>Context: As a membrane separating circulating blood and brain extracellular fluid, the blood-brain barrier (BBB) is the protection layer that blocks most foreign drugs. Thus the ability of a drug to penetrate the barrier to deliver to the site of action forms a crucial challenge in development of drugs for central nervous system.</td></tr><tr><td>Question: Given a drug SMILES string, predict whether it(A) does not cross the BBB (B) crosses the BBBDrug SMILES: CN1C(=O)CN=C(C2=CCCCCC2)c2cc(Cl)ccc21Answer: (B)</td></tr><tr><td>Instructions: Answer the following question about peptide-MHC binding.</td></tr><tr><td>Context: In the human body, T cells monitor the existing peptides and trigger an immune response if the peptide is foreign. To decide whether or not if the peptide is not foreign, the peptide must bind to a major histocompatibility complex (MHC) molecule. Therefore, predicting peptide-MHC binding affinity is pivotal for determining immunogenicity. In some experiments, the peptide binding is measured against cells that express multiple MHCs, so the peptide could be binding any one of the possible MHCs. Class 1 MHC molecules bind to peptides that are usually 8-14 amino acids long and activate CD8 T cells.</td></tr><tr><td>Question: Given the amino acid sequence of the peptide and possible pseudo amino acid sequences of MHC 1, predict whether the peptide(A) does not bind to any of the MHCs (B) binds to any of the MHCsPeptide amino acid sequence: QLADETLLKVPossible MHC pseudosequences: YFAMYGEKVAHTHVDTLYVRYHYYTWAEWAYTWYAnswer: (B)</td></tr><tr><td>Instructions: Answer the following question about miRNA protein interactions.</td></tr><tr><td>Context: MicroRNAs (miRNAs) are, small non-coding RNAs with 18–25 nucleotides, which are central regulators at the post-transcriptional level in both animals and plants. Perfect or near-perfect complementary binding of miRNAs and their target mRNA negatively regulates gene expression by accelerating mRNA degradation or suppressing mRNA translation.</td></tr><tr><td>Question: Given the miRNA mature sequence and target amino acid sequence, predict whether(A) the miRNA and target do not interact (B) the miRNA and target interactmiRNA sequence: UUCCUGUCAGCCGUGGGUGCC</td></tr><tr><td>Target amino acid sequence: MSVNDELRHQVMINQFVLAAGCAADQAKQLLQAAHWQFETALSTFFQET-NIPNSHHHHQMMCTPSNTPATPPNFPDALAMFSKLRASEGLQSSNSPMTAAACSPPANFSPFWASSPPSHQAPWIP-PSSPTTFHHLHRPQPTWPPGAQQGGAQQKAMAAMDGQRAnswer: (A)</td></tr><tr><td>Instructions: Answer the following question about clinical trials.</td></tr><tr><td>Context: Clinical trial is the most time and cost-consuming step in the drug discovery process. Phase 1 clinical trials test the safety and basic properties of a new drug or treatment in a small group of people for the first time. Optimizing and designing trials with machine learning could drastically lead to the speedup of delivery of life-saving therapeutics to patients. Clinical trial outcome prediction is a machine learning task that aims to forecast the outcome of clinical trials, such as the approval rate of a drug or treatment. It utilizes various clinical trial features, including the drug&#x27;s molecular structure and patient disease.</td></tr><tr><td>Question: Given a drug SMILES string and disease, predict if the phase 1 trial(A) would not be approved (B) would be approvedDrug SMILES: COCl=NC(N)=NC2=C1N=CN2[C@@H]1O[C@H](CO)[C@@H](O)[C@@H]1ODisease: Chronic myeloproliferative diseaseAnswer: (A)</td></tr></table>

Table S.8 | Example of prompts for regression and generation tasks.

Instructions: Answer the following question about drug properties.

Context: The human colon epithelial cancer cell line, Caco-2, is used as an in vitro model to simulate the human intestinal tissue. The experimental result on the rate of drug passing through the Caco-2 cells can approximate the rate at which the drug permeates through the human intestinal tissue.

Question: Given a drug SMILES string, predict its normalized Caco-2 cell effective permeability from 000 to 1000, where 000 is minimum permeability and 1000 is maximum permeability.

Drug SMILES: O=C(O)COC(=O)Cc1cccccc1Nc1c(Cl)cccc1Cl

Answer: 788

Instructions: Answer the following question about drug responses.

Context: The same drug compound could have various levels of responses in different patients. To design drug for individual or a group with certain characteristics is the central goal of precision medicine. In experiments, IC50s of drugs were measured against cancer cell lines.

Question: Given a drug SMILES string and a cell line description, predict the normalized drug sensitivity from 000 to 1000, where 000 is minimum drug sensitivity and 1000 is maximum drug sensitivity.
Drug SMILES: CN1C=C(C2=CC=CC=C21)/C=C\3/C4=C(C=CC=N4)NC3=O

Cell line description: SNU-1, stomach cell sourced from cancer

Answer: 615

Instructions: Answer the following question about drug target interactions.

Context: Drug-target binding is the physical interaction between a drug and a specific biological molecule, such as a protein or enzyme. This interaction is essential for the drug to exert its pharmacological effect. The strength of the drug-target binding is determined by the binding affinity, which is a measure of how tightly the drug binds to the target. Kd is the dissociation constant of a drug-target complex. It is the concentration of drug at which half of the drug-target complexes have dissociated. A lower Kd value indicates a stronger binding affinity.

Question: Given the target amino acid sequence and compound SMILES string, predict their normalized binding affinity Kd from 000 to 1000, where 000 is minimum Kd and 1000 is maximum Kd.

Drug SMILES: O=S(=O)(O)c1cccc2cccc(Nc3ccccc3)c12

Target amino acid sequence: MATVQQLEGRWRLVDSKGFDEYMKELGVGIALRKMGAMAKPDC-IITCDGKNLTIKTESTLKTTQFSCTLGEKFEETTADGRKTQTVCNFTDGALVQHQEWDGKESTITRKLKDGKLVVECVMNNVTCTRIYEKVE

Answer: 397

Instructions: Answer the following question about reactions.

Context: Retrosynthesis is the process of finding a set of reactants that can synthesize a target molecule, i.e., product, which is a fundamental task in drug manufacturing. The target is recursively transformed into simpler precursor molecules until commercially available "starting" molecules are identified. In a data sample, there is only one product molecule, reactants can be one or multiple molecules.

Question: Given a product SMILES string, predict the reactant SMILES string.

Product SMILES: [CH2:12]1[C:7]2([CH2:6][CH2:5][O:15][CH2:1][CH2:8]2)[CH2:13][CH2:14][O:10][C:11]1=[O:17]
Answer: [CH:1]12B[CH:5]([CH2:6][CH2:7][CH2:8]1)CCC2.[O:10]1[CH2:14][CH2:13][CH2:12] [CH2:11]1.[OH- :15].[Na+].[OH:17]O.Cl

Table S.9 | Example of a 10-shot prompt for a binary classification task. Shots are selected from nearest neighbors in the combined training and validation set (not the test set).  
```txt
Instructions: Answer the following question about drug properties.
Context: As a membrane separating circulating blood and brain extracellular fluid, the blood-brain barrier (BBB) is the protection layer that blocks most foreign drugs. Thus the ability of a drug to penetrate the barrier to deliver to the site of action forms a crucial challenge in development of drugs for central nervous system.

Question: Given a drug SMILES string, predict whether it (A) does not cross the BBB (B) crosses the BBB

Drug SMILES: CN1C(=O)CN=C(c2cccccc2)c2cc(Cl)ccc21
Answer: (B)

Drug SMILES: CN1C(=O)CN=C(c2cccccc2F)c2cc(Cl)ccc21
Answer: (B)

Drug SMILES: CN1C(=S)CN=C(c2cccccc2)c2cc(Cl)ccc21
Answer: (B)

Drug SMILES: CP(C)(=O)CN1C(=O)CN=C(c2cccccc2)c2cc(Cl)ccc21
Answer: (B)

Drug SMILES: CN1C(=O)CN=C(c2cccccc2)c2cc([N+]=(O)[O-])ccc21
Answer: (B)

Drug SMILES: CCN(CC)CCN1C(=O)CN=C(c2cccccc2F)c2cc(Cl)ccc21
Answer: (B)

Drug SMILES: O=C1CN=C(c2cccccc2)c2cc(Cl)ccc2N1CC1CC1
Answer: (B)

Drug SMILES: C#CCN1C(=O)CN=C(c2cccccc2)c2cc(Cl)ccc21
Answer: (B)

Drug SMILES: O=C1CN=C(c2cccccc2)c2cc(Cl)ccc2N1CC(F)(F)F
Answer: (B)

Drug SMILES: CCS(=O)(=O)CCN1C(=O)CN=C(c2cccccc2F)c2cc(Cl)ccc21
Answer: (B)

Drug SMILES: CN1C(=O)CN=C(C2=CCCCC2)c2cc(Cl)ccc21
Answer: (B)
```

Table S.10 | Example of prompts for predicting adverse events in clinical trials. The top prompt only provides drug SMILES strings while the bottom prompt also includes textual information about the clinical trial.  
```txt
From the following information about a clinical trial, predict whether it would have an adverse event.

Drug: CC[C@H]1[C@@H](COC2=C3C=C(OC)C(=CC3=CC=N2)C(N)=O)NC(=O)[C@H]1F
.[H][C@@]12CC[C@H](O)[C@@]1(C)CC[C@]1([H])C3=C(CC[C@@]21[H])C=C(O)C=C3

Answer: No

From the following information about a clinical trial, predict whether it would have an adverse event.

Title: A Study To Estimate The Effect of PF-06650833 On The Pharmacokinetics (PK) of Oral Contraceptive (OC)
Summary: This is a Phase 1, open label, fixed sequence study of the effect of multiple dose PF-06650833 on single dose OC PK in healthy female subjects.
Phase: 1
Disease: Healthy
Minimum age: 18 Years
Maximum age: 60 Years
Healthy volunteers: Accepts Healthy Volunteers
Interventions: 400 mg by mouth (PO) Once daily (QD) for 11 days; Single dose of Oral tablet containing 30 ug EE and 150 ug of LN
Drug: CC[C@H]1[C@@H](COC2=C3C=C(OC)C(=CC3=CC=N2)C(N)=O)NC(=O)[C@H]1F
.[H][C@@]12CC[C@H](O)[C@@]1(C)CC[C@]1([H])C3=C(CC[C@@]21[H])C=C(O)C=C3
```

Table S.11 | Example of Agentic-Tx ChemBench chemical preference question answering.

<table><tr><td colspan="2">Example of Chembench Chemical Preference</td></tr><tr><td>Question</td><td>Consider the following two drug candidates:A. N#Cc1c(NC(=O)c2cc([N+](=O)[O-])ccc2N2CCOCC2)sc2c1CCCC2B. O=C(C=Cc1ccccn1)c1ccccc1.Which is more preferable for further development?</td></tr><tr><td>Thought 1</td><td>First, I need to obtain more information about each drug candidate. I will use the SMILES to Description tool to get detailed descriptions of each molecule from their SMILES strings, starting with candidate.</td></tr><tr><td>Action 1</td><td>SMILES to DescriptionInput SMILES: N#Cc1c(NC(=O)c2cc([N+](=O)[O-])ccc2N2CCOCC2)sc2c1CCCC2</td></tr><tr><td>Observation 1</td><td rowspan="2">PubChem CID: 3934361Molecular Formula: C20H20N4O4SMolecular Weight: 412.5Charge: 0IUPAC Name: N-(3-cyano-4,5,6,7-tetrahydro-1-benzothiophen-2-yl)-2-morpholin-4-yl-5-nitrobenzamideXLogP: 3.8Synonyms: MLS000335194, CHEMBL1549645, HMS2597A10, HMS3379H10, AKOS001044982, SMR000249952, SR-01000056848, SR-01000056848-1, Z27367728(Summarized) The provided information describes a single molecule (PubChem CID 3934361) with a cyano-tetrahydro-benzothiophene core, a morpholino-nitrobenzamide substituent, and an XLogP of 3.8, indicating its lipophilicity.</td></tr><tr><td>Observation 1</td></tr><tr><td>Thought 2</td><td>Now, I will use the SMILES to Description tool to get detailed descriptions of candidate B from its SMILES string. After that, I will compare the information obtained for both candidates to determine which is more preferable for further development.</td></tr><tr><td>Action 2</td><td>SMILES to DescriptionInput SMILES: O=C(C=Cc1ccccn1)c1ccccc1</td></tr><tr><td>Observation 2</td><td>PubChem CID: 219207Molecular Formula: C14H11NO Molecular Weight: 209.24 Charge: 0IUPAC Name: 1-phenyl-3-pyridin-2-ylprop-2-en-1-oneXLogP: 2.7Synonyms: 3-(2-PYRIDYL)-ACRYLOPHENONE, MLS002637493, azachalcone, CHEMBL1717486, DTXSID601279307, HMS3079I05, SMR001547031, 1-Phenyl-3-(2-pyridinyl)-2-propen-1-one(Summary) The molecule (B) represented by the SMILES O=C(C=Cc1ccccn1)c1ccccc1, also known as 1-phenyl-3-pyridin-2-ylprop-2-en-1-one, has a molecular weight of 209.24 g/mol and a calculated XLogP value of 2.7.</td></tr><tr><td>Thought 3</td><td>Based on the descriptions, candidate B (XLogP = 2.7) is less lipophilic than candidate A (XLogP = 3.8). Lower lipophilicity can often be associated with better absorption and distribution properties. I will now use the ClinicalTox tool to assess the clinical toxicity of candidate B.</td></tr><tr><td>Action 3</td><td>ClinicalToxInput SMILES: O=C(C=Cc1ccccn1)c1ccccc1</td></tr><tr><td>Observation 3</td><td>Context: Humans are exposed to a variety of chemicals through food, household products, and medicines, some of which can be toxic, leading to over 30% of promising pharmaceuticals failing in human trials due to toxicity. Toxic drugs can be identified from clinical trials that failed due to toxicity, while non-toxic drugs can be identified from FDA approval status or from clinical trials that report no toxicity.Prediction returned: O=C(C=Cc1ccccn1)c1ccccc1 is not toxic!</td></tr><tr><td>Observation 3</td><td>(Summary) Based on the provided information, drug candidate B (O=C(C=Cc1ccccn1)c1ccccc1) is predicted to be non-toxic, suggesting it might be more preferable for further development.</td></tr><tr><td>Final Response</td><td>Candidate B is more preferable for further development. Here&#x27;s why:- Lipophilicity (XLogP): Candidate B has a lower XLogP value (2.7) compared to Candidate A (3.8). Lower lipophilicity is generally favored in drug development. Excessive lipophilicity (high XLogP) can lead to problems like poor solubility, increased risk of off-target binding and toxicity, and difficulties in achieving good absorption and distribution in the body. A value closer to the range of many oral drugs is preferred.- Toxicity: The clinical toxicity tool states that candidate B is predicted to be non-toxic.</td></tr></table>

Table S.12 | Descriptions of tools used by Agentic-Tx.

<table><tr><td>Tool Name</td><td>Description</td></tr><tr><td>ToxCast</td><td>Uses TxGemma to predict the toxicity of a given drug (SMILES string) in various ToxCast assays based on the provided context. Returns results indicating whether the drug is toxic or not in each selected assay.</td></tr><tr><td>ClinicalTox</td><td>Uses TxGemma to predict the clinical toxicity of a given drug (SMILES string) for humans. Returns a result indicating whether the drug is predicted to be toxic or not.</td></tr><tr><td>Chat</td><td>Allows conversational interaction with TxGemma-Chat. Enables posing therapeutics-related questions and receiving responses.</td></tr><tr><td>Mutagenicity</td><td>Uses TxGemma to predict whether a given drug (SMILES) is mutagenic based on the Ames test. Returns a result indicating if the drug is mutagenic or not.</td></tr><tr><td>IC50</td><td>Uses TxGemma to predict the normalized IC50 between a drug (SMILES) and a target protein (amino acid sequence). Returns a IC50 value, with lower values suggesting potent inhibition.</td></tr><tr><td>Phase 1 Trial</td><td>Uses TxGemma to predict the approval outcome of a Phase 1 clinical trial for a drug (SMILES) against a specified disease. Returns a result indicating whether the trial would be approved or not.</td></tr><tr><td>Wikipedia Search</td><td>Searches Wikipedia for a given text query. Returns the top matching article&#x27;s title, link, and a short summary.</td></tr><tr><td>PubMed Search</td><td>Queries PubMed for scientific articles based on a search text. Returns metadata (PMID, title, authors, journal, date, abstract) for the top few articles.</td></tr><tr><td>Web Search</td><td>Performs a general web search. Returns titles, links, and snippets for the top search results.</td></tr><tr><td>HTML Fetch</td><td>Fetches the raw HTML content of a given URL. Useful for inspecting webpage details.</td></tr><tr><td>SMILES to Description</td><td>Retrieves molecular information from PubChem for a given SMILES string. Returns properties like PubChem CID, molecular formula, IUPAC name, XLogP, and synonyms.</td></tr><tr><td>SMILES Therapy</td><td>Retrieves therapeutic information (ChEMBL ID, mechanisms of action, drug indications, ATC classifications) for a drug given its SMILES string.</td></tr><tr><td>Molecule Tool</td><td>Provides molecule-related functions: searching for compounds by name (returns properties and IDs) and converting between molecular representations (InChI, SMILES, InChIKey, Mol).</td></tr><tr><td>Molecule Convert</td><td>Converts a molecules representation from one type to another (e.g., SMILES to InChI).</td></tr><tr><td>Gene Sequence</td><td>Retrieves amino acid sequences for a given gene name and organism. Searches NCBI Nucleotide, fetches records, and translates DNA to protein sequences.</td></tr><tr><td>Gene Description</td><td>Retrieves descriptive information about a gene from NCBI Gene, including official symbol, full name, description, and summary.</td></tr><tr><td>BlastP</td><td>Runs a BLASTP search against NCBI databases for a given amino acid sequence. Returns hits with gene names, organisms, and accessions.</td></tr><tr><td>Protein Description</td><td>Provides descriptive information (organism, definition, accession) for a protein, either by name or amino acid sequence. Uses NCBI Protein database or BLASTP.</td></tr></table>

## D Additional results

### D.1 TxGemma-Predict performance

Figure S.4 compares TxGemma-27B-Predict with previous SOTA models, taking into account that Tx-LLM M achieved SOTA performance on many tasks. We provide detailed results tables for binary classification tasks in Table S.13 (comparing against specialist SOTA and base models) and Table S.15 (comparing against TxGemma-Chat and Tx-LLM), and for regression and generation tasks in Table S.14 (comparing against specialist SOTA and base models) and Table S.16 (comparing against TxGemma-Chat and Tx-LLM). Tables S.17 and S.18 list the performances of released TxGemma models trained only on datasets with commercial licenses. Figures S.5 and S.6 compares TxGemma-27B-Predict with LlaSMol and MolE, models specialized for small molecules, on small molecule tasks. Figure S.12 plots the percentage of tasks that contain contaminated datapoints overlapping with the Gemma-2 pretraining data, the percent of contaminated datapoints for these tasks, and Figure S.13 shows the results of TxGemma-27B-Predict after filtering contaminated datapoints out. We observe that most tasks have no contamination, and filtering these datapoints out does not negatively impact TxGemma-27B-Predict performance. Figure S.16 plots performances for particular feature types across multiple model sizes, showing that the integration of SMILES strings and textual information is consistent. Figure S.17 plots performances over all tasks for comparisons of model size and domain fine-tuning, showing that these variables are significant. Figure S.18 shows that TxGemma-27B-Predict toxicity and clinical trial approval predictions are correlated, likely because toxicity in an important component of trial approval. Figure S.11 plots the inference speed, normalized by the number of chips used for serving, for all model sizes.

### D.2 Conversing with TxGemma-27B-Predict and TxGemma-27B-Chat

Figure S.8 illustrates an example of providing a prompt to TxGemma-27B-Predict that is not in the processed data format. TxGemma-27B-Predict is able to provide a coherent response in a manner similar to the general LLMs. Figure S.9 illustrates an example of first providing a prompt to TxGemma-27B-Predict in the processed format and asking follow-up questions in subsequent turns. In the second turn, instructing the model to not in the processed data format is able to elicit a reasonable but succinct response. However, the third turn leads to the model answering in the processed data format, highlighting the difficulty of multi-turn dialogue after training only on the processed TDC data. Figure S.7 plots the performance of TxGemma-27B-Chat on the MMLU benchmark in comparison with both Gemma-2-27B and TxGemma-27B-Predict. TxGemma-27B-Chat performs similarly to Gemma-2-27B on MMLU while TxGemma-27B-Predict scores much lower. Figure S.10 shows an example of using a specific prompting structure with TxGemma-27B-Chat to elicit reasoning on a more challenging task of clinical trial approval. If this prompting structure is not used, the model refuses to provide reasoning.

### D.3 Agentic-Tx Tool Use Analysis

Figure S.14 shows the tool usage frequency for different benchmarks, illustrating that Agentic-Tx dynamically adjusts it tool usage to suit the problem. Figure S.15 shows the most frequent tools used per question for chemical preference questions, showing consistent usage of molecule-based tools.

### D.4 Proof-of-concept use of TxGemma for end-to-end therapeutic development

In Figure S.3, we illustrate a simplified example of how TxGemma might be helpful in identifying a drug for ovarian cancer. In this example, we chose to directly prompt TxGemma, rather than using Agentic-Tx, to strictly isolate potential information leakage introduced by web search, which is outside of our training data. This approach allows us to examine the model's inherent capabilities, though we acknowledge that a full agent-based workflow is a plausible extension.

We initially use the DisGeNET prompt to identify an ovarian cancer-associated target gene from a short list of genes including PIK3CA, JAK2, RET. TxGemma-27B-Predict predicts that PIK3CA, a gene not found in the training set which is known to be mutated in ovarian cancer $[2]$, has an association score of 0.7 with ovarian cancer. This association score is nearly 2.5 standard deviations above the mean score ( $\mu = 0.37$, $\sigma = 0.13$ ), indicating a strong association. JAK2 and RET share an association score of 0.3 which is below the mean score. We then used TxGemma-27B-Predict to select a potential therapeutic from a molecule shortlist, prioritizing predicted $\mathrm{IC}_{50}$ against the E545K mutant (an oncogenic mutation [3]), toxicity, and clinical trial success. Our manually curated shortlist of drugs, unseen to the model during training, include two existing cancer therapies including alpelisib and afatinib and a novel molecule which we randomly generated. Both afatinib $(1.02\mu \mathrm{M}\mathrm{IC}_{50})$ and the novel molecule $(10.2\mu \mathrm{M}\mathrm{IC}_{50})$ exhibit high predicted $\mathrm{IC}_{50}$ values, suggesting weak inhibition. However, alpelisib has a predicted $\mathrm{IC}_{50}$ of $30~\mathrm{nM}$, suggestive of potent inhibition and relatively close to the experimental value of $5\mathrm{nM}$ suggested by Chen et al. [4] and Fritsch et al. [5]. TxGemma-27B-Predict also predicts that alpelisib is not mutagenic and would pass a phase 1 clinical trial for ovarian cancer. This iterative evaluation also corroborated by existing evidence: alpelisib is approved for breast cancer [6] and has shown activity in ovarian cancer [7, 8, 9].

This workflow demonstrates a proof-of-concept for TxGemma's application in automating and optimizing therapeutic selection. We anticipate an agentic system capable of generating comprehensive lists of potential therapies and gene-disease associations paired with TxGemma would enable rapid prioritization and filtering, helping in reducing the candidate pool and accelerating the transition to preclinical studies. However, it's crucial to acknowledge the limitations of this demonstration. Clinical trial predictions are limited to Phase 1 success, and mutagenicity predictions do not encompass all aspects of small molecule toxicity. Future work should include experimental validation of TxGemma predictions and consideration of additional toxicity factors, such as hematologic toxicity, which were not included in our data.

![](images/88b3997c41121621bec58071b4e190d20223f4639100f176f9aa2362357f1dfb.webp)  
Figure S.3 | Proof-of-concept example of applying TxGemma to end-to-end therapeutic development. TxGemma is used to suggest a therapeutic for ovarian cancer by first identifying PIK3CA as an associated gene target from a list of possible genes. Then, from a list of candidate therapeutics, TxGemma predicts that alpelisib (a molecule previously unseen to TxGemma that has shown activity against ovarian cancer and is approved for breast cancer) would bind the E545K mutant of PIK3CA, that it would not be toxic/mutagenic, and that it would be approved in a clinical trial. Note that this example serves as a proof-of-concept demonstration and does not account for all aspects of efficacy, toxicity, or trial approval. Rigorous experimental validation of TxGemma predictions to completely new therapeutics is also a critical step to evaluating TxGemma and remains an area of future work.

Single-instance and generative tasks

![](images/7baad752a5cabfd3d098d2bf997ba2b346d0dcd4dbd1a3b6ef69b8e7b28da731.webp)

![](images/032920af88f2025675009a347f1ff43b58c9d163994d4c6d7a430274bf5922ed.webp)

![](images/3dba9766d9e5ed1a53e78183be8d346ea0e96a09d41e7d25bd774745f2be8f4a.webp)

![](images/1e3c7b03daac6d119bcf650ceeb29ac1b7ba1df43c107a49adfba822eaa13cea.webp)

![](images/30f150378d2abe4c3671328071cc293e08647e08d8e561bc5f6aa3daeacc1409.webp)

![](images/1c5282fd271c181fed77d286cbaaa2eabefec601f69ef601499cee7bee28851b.webp)  
Figure S.4 | Performance of TxGemma-27B-Predict compared to generalist and specialist SOTA models (top) The median relative change in performance of TxGemma-27B-Predict compared to Tx-LLM M. (middle) The median relative change in performance of TxGemma-27B-Predict compared to specialist SOTA models. (bottom) The median relative change in performance of TxGemma-27B-Predict compared to all SOTA models, including both Tx-LLM M and specialist models. Multi-instance tasks indicate tasks that involve multiple features, whereas single-instance tasks only involve one feature. The tasks within each task type are defined in Tables S.2 and S.3.

![](images/0e678aebc56aba2d83f0e7dd098341f50e692c9bd4541608939a195c9744613b.webp)

![](images/949776ffd42c401f4f426eb4a67671ebd266c9a2c0d34db034dbf753be644e06.webp)  
Figure S.5 | TxGemma performs comparably to LlaSMol on small molecule tasks. Accuracy is reported for binary classification tasks, and RMSE is reported for regression tasks. BBBP corresponds to BBB Martins in TDC tasks, ESOL corresponds to Solubility AqSolDB, and Lipo corresponds to Lipophilicity AstraZeneca.

![](images/459d97b90e3bbea595b8e5afc1f55aa1ab104cf30db619bdbd085c367761250f.webp)

![](images/4691c9c6c90d225a4fb02676568865c7f3e5762d60f75dc200249961d1b5e8cb.webp)

![](images/d598e8da3a195f236c899ca456d37eee62481a39c14eda4e9318ae65edb64dc9.webp)

![](images/3061eb8eb3f0e9bc7fe347f8d1bd71af02eec9ace9b641b86d87bb5d11d043df.webp)  
Figure S.6 | TxGemma performs comparably to MolE on small molecule tasks. Comparison of MolE with TxGemma-27B-Predict on TDC tasks, separated by metric type (MAE, AUROC, Spearman correlation, and AUPRC). TxGemma-27B-Predict performs better than MolE on 10 out of 22 tasks.

Table S.13 | Model performance on binary classification tasks. TxGemma-Predict and Gemma-2 performances compared with specialist SOTA for each binary classification task, along with the metric type.

<table><tr><td>Task Name</td><td>Metric</td><td>Specialist SOTA</td><td>Gemma-2-2B</td><td>Gemma-2-9B</td><td>Gemma-2-27B</td><td>TxGemma-2B-Predict</td><td>TxGemma-9B-Predict</td><td>TxGemma-27B-Predict</td></tr><tr><td>AMES</td><td>AUROC</td><td>0.871 [10]</td><td>0.487</td><td>0.605</td><td>0.508</td><td>0.796</td><td>0.798</td><td>0.816</td></tr><tr><td>BBB Martins</td><td>AUROC</td><td>0.915 [11]</td><td>0.250</td><td>0.645</td><td>0.546</td><td>0.864</td><td>0.874</td><td>0.907</td></tr><tr><td>Bioavailability Ma</td><td>AUROC</td><td>0.748 [12]</td><td>0.479</td><td>0.584</td><td>0.579</td><td>0.715</td><td>0.655</td><td>0.696</td></tr><tr><td>CYP1A2 Veith</td><td>AUPRC</td><td>0.900 [13]</td><td>0.388</td><td>0.533</td><td>0.562</td><td>0.910</td><td>0.916</td><td>0.922</td></tr><tr><td>CYP2C19 Veith</td><td>AUROC</td><td>0.890 [13]</td><td>0.456</td><td>0.595</td><td>0.619</td><td>0.905</td><td>0.906</td><td>0.899</td></tr><tr><td>CYP2C9 Substrate CarbonMangels</td><td>AUPRC</td><td>0.441 [10]</td><td>0.293</td><td>0.336</td><td>0.367</td><td>0.457</td><td>0.468</td><td>0.427</td></tr><tr><td>CYP2C9 Veith</td><td>AUPRC</td><td>0.839 [14]</td><td>0.283</td><td>0.374</td><td>0.417</td><td>0.801</td><td>0.799</td><td>0.798</td></tr><tr><td>CYP2D6 Substrate CarbonMangels</td><td>AUPRC</td><td>0.736 [14]</td><td>0.233</td><td>0.329</td><td>0.386</td><td>0.605</td><td>0.603</td><td>0.706</td></tr><tr><td>CYP2D6 Veith</td><td>AUPRC</td><td>0.739 [14]</td><td>0.145</td><td>0.166</td><td>0.185</td><td>0.637</td><td>0.664</td><td>0.681</td></tr><tr><td>CYP3A4 Substrate CarbonMangels</td><td>AUROC</td><td>0.662 [15]</td><td>0.514</td><td>0.585</td><td>0.596</td><td>0.669</td><td>0.622</td><td>0.690</td></tr><tr><td>CYP3A4 Veith</td><td>AUPRC</td><td>0.904 [14]</td><td>0.427</td><td>0.531</td><td>0.535</td><td>0.844</td><td>0.839</td><td>0.854</td></tr><tr><td>Carcinogens Lagunin</td><td>Accuracy</td><td>0.770 [16]</td><td>0.250</td><td>0.286</td><td>0.339</td><td>0.821</td><td>0.839</td><td>0.857</td></tr><tr><td>ClinTox</td><td>AUROC</td><td>0.948 [17]</td><td>0.437</td><td>0.482</td><td>0.424</td><td>0.810</td><td>0.831</td><td>0.888</td></tr><tr><td>DILI</td><td>AUROC</td><td>0.925 [10]</td><td>0.320</td><td>0.651</td><td>0.627</td><td>0.875</td><td>0.848</td><td>0.887</td></tr><tr><td>HIA Hou</td><td>AUROC</td><td>0.988 [18]</td><td>0.257</td><td>0.932</td><td>0.783</td><td>0.937</td><td>0.967</td><td>0.988</td></tr><tr><td>HIV</td><td>AUROC</td><td>0.851 [19]</td><td>0.491</td><td>0.495</td><td>0.537</td><td>0.737</td><td>0.734</td><td>0.764</td></tr><tr><td>HuRI</td><td>AUPRC</td><td>0.724 [20]</td><td>0.496</td><td>0.484</td><td>0.526</td><td>0.751</td><td>0.779</td><td>0.799</td></tr><tr><td>MHC1 IEDB IMGT Nielsen</td><td>AUROC</td><td>0.986 [21]</td><td>0.498</td><td>0.504</td><td>0.517</td><td>0.910</td><td>0.927</td><td>0.929</td></tr><tr><td>MHC2 IEDB Jensen</td><td>AUROC</td><td>0.940 [22]</td><td>0.498</td><td>0.526</td><td>0.544</td><td>0.812</td><td>0.850</td><td>0.851</td></tr><tr><td>PAMPA NCATS</td><td>AUROC</td><td>0.900 [23]</td><td>0.465</td><td>0.583</td><td>0.544</td><td>0.642</td><td>0.671</td><td>0.705</td></tr><tr><td>Pgp Broccatelli</td><td>AUROC</td><td>0.935 [10]</td><td>0.416</td><td>0.670</td><td>0.497</td><td>0.900</td><td>0.911</td><td>0.936</td></tr><tr><td>SARSCOV2 3CLPro Diamond</td><td>AUROC</td><td>0.800 [24]</td><td>0.301</td><td>0.388</td><td>0.477</td><td>0.733</td><td>0.708</td><td>0.769</td></tr><tr><td>SARSCoV2 Vitro Touret</td><td>AUROC</td><td>0.640 [25]</td><td>0.568</td><td>0.611</td><td>0.479</td><td>0.650</td><td>0.668</td><td>0.598</td></tr><tr><td>SAbDab Chen</td><td>AUPRC</td><td>0.510 [26]</td><td>0.532</td><td>0.696</td><td>0.701</td><td>0.676</td><td>0.807</td><td>0.767</td></tr><tr><td>Skin Reaction</td><td>AUROC</td><td>0.840 [27]</td><td>0.429</td><td>0.546</td><td>0.493</td><td>0.671</td><td>0.648</td><td>0.708</td></tr><tr><td>Tox21</td><td>AUROC</td><td>0.961 [28]</td><td>0.358</td><td>0.436</td><td>0.497</td><td>0.881</td><td>0.896</td><td>0.893</td></tr><tr><td>ToxCast</td><td>AUROC</td><td>0.777 [17]</td><td>0.485</td><td>0.512</td><td>0.558</td><td>0.784</td><td>0.767</td><td>0.800</td></tr><tr><td>butkiewicz</td><td>AUROC</td><td>0.840 [29]</td><td>0.457</td><td>0.491</td><td>0.491</td><td>0.791</td><td>0.772</td><td>0.831</td></tr><tr><td>hERG</td><td>AUROC</td><td>0.874 [12]</td><td>0.538</td><td>0.639</td><td>0.500</td><td>0.876</td><td>0.881</td><td>0.884</td></tr><tr><td>hERG Karim</td><td>Accuracy</td><td>0.770 [30]</td><td>0.529</td><td>0.532</td><td>0.522</td><td>0.778</td><td>0.794</td><td>0.774</td></tr><tr><td>herg central</td><td>AUROC</td><td>0.860 [31]</td><td>0.481</td><td>0.511</td><td>0.517</td><td>0.880</td><td>0.861</td><td>0.896</td></tr><tr><td>miRTarBase</td><td>Accuracy</td><td>0.804 [32]</td><td>0.498</td><td>0.501</td><td>0.498</td><td>0.805</td><td>0.829</td><td>0.801</td></tr><tr><td>phase1</td><td>AUROC</td><td>0.576 [33]</td><td>0.562</td><td>0.562</td><td>0.553</td><td>0.642</td><td>0.635</td><td>0.622</td></tr><tr><td>phase2</td><td>AUROC</td><td>0.645 [33]</td><td>0.543</td><td>0.571</td><td>0.531</td><td>0.665</td><td>0.668</td><td>0.676</td></tr><tr><td>phase3</td><td>AUROC</td><td>0.723 [33]</td><td>0.559</td><td>0.567</td><td>0.559</td><td>0.731</td><td>0.729</td><td>0.739</td></tr><tr><td>weber</td><td>AUROC</td><td>0.870 [34]</td><td>0.466</td><td>0.586</td><td>0.469</td><td>0.730</td><td>0.727</td><td>0.749</td></tr></table>

Table S.14 | Model performance on regression and generation tasks. TxGemma-Predict and Gemma-2 performances compared with specialist SOTA for each regression and generation task, along with the metric type. Tasks for which we did not find a specialist SOTA value are indicated with N/A.

<table><tr><td>Task Name</td><td>Metric</td><td>Specialist SOTA</td><td>Gemma-2-2B</td><td>Gemma-2-9B</td><td>Gemma-2-27B</td><td>TxGemma-2B-Predict</td><td>TxGemma-9B-Predict</td><td>TxGemma-27B-Predict</td></tr><tr><td>BindingDB Patent</td><td>PCC</td><td>0.588 [35]</td><td>-0.066</td><td>-0.039</td><td>0.030</td><td>0.422</td><td>0.524</td><td>0.538</td></tr><tr><td>BindingDB ic50</td><td>Spearman</td><td>0.637 [36]</td><td>0.001</td><td>0.002</td><td>0.044</td><td>0.399</td><td>0.398</td><td>0.445</td></tr><tr><td>BindingDB kd</td><td>PCC</td><td>0.712 [37]</td><td>0.197</td><td>-0.009</td><td>0.119</td><td>0.352</td><td>0.370</td><td>0.456</td></tr><tr><td>BindingDB ki</td><td>PCC</td><td>0.840 [38]</td><td>-0.018</td><td>-0.053</td><td>-0.027</td><td>0.661</td><td>0.737</td><td>0.676</td></tr><tr><td>Buchwald Hartwig</td><td>PCC</td><td>0.786 [39]</td><td>0.528</td><td>0.636</td><td>0.684</td><td>0.861</td><td>0.915</td><td>0.910</td></tr><tr><td>Caco2 Wang</td><td>MAE</td><td>0.285 [18]</td><td>1.057</td><td>0.533</td><td>0.618</td><td>0.476</td><td>0.373</td><td>0.401</td></tr><tr><td>Clearance Hepatocyte AZ</td><td>Spearman</td><td>0.440 [40]</td><td>0.141</td><td>0.163</td><td>0.214</td><td>0.353</td><td>0.338</td><td>0.259</td></tr><tr><td>Clearance Microsome AZ</td><td>Spearman</td><td>0.625 [18]</td><td>0.239</td><td>0.325</td><td>0.294</td><td>0.468</td><td>0.623</td><td>0.462</td></tr><tr><td>DAVIS</td><td>MSE</td><td>0.219 [41]</td><td>2.705</td><td>9.054</td><td>4.473</td><td>0.601</td><td>0.587</td><td>0.555</td></tr><tr><td>DisGeNET</td><td>MAE</td><td>N/A</td><td>0.294</td><td>0.295</td><td>0.277</td><td>0.057</td><td>0.054</td><td>0.054</td></tr><tr><td>DrugComb Bliss</td><td>MAE</td><td>4.560 [42]</td><td>8.213</td><td>7.413</td><td>6.456</td><td>4.230</td><td>4.337</td><td>4.156</td></tr><tr><td>DrugComb CSS</td><td>MAE</td><td>16.858 [42]</td><td>36.847</td><td>33.837</td><td>22.614</td><td>15.752</td><td>16.480</td><td>15.000</td></tr><tr><td>DrugComb HSA</td><td>MAE</td><td>4.453 [42]</td><td>7.458</td><td>7.365</td><td>6.670</td><td>4.231</td><td>4.335</td><td>4.209</td></tr><tr><td>DrugComb Loewe</td><td>MAE</td><td>9.184 [42]</td><td>13.873</td><td>13.369</td><td>14.731</td><td>17.342</td><td>18.665</td><td>17.336</td></tr><tr><td>DrugComb ZIP</td><td>MAE</td><td>4.027 [42]</td><td>8.588</td><td>6.226</td><td>5.404</td><td>3.950</td><td>3.904</td><td>3.807</td></tr><tr><td>GDSC1</td><td>PCC</td><td>0.860 [43]</td><td>-0.041</td><td>0.073</td><td>0.093</td><td>0.876</td><td>0.545</td><td>0.892</td></tr><tr><td>GDSC2</td><td>PCC</td><td>0.860 [43]</td><td>-0.043</td><td>-0.037</td><td>0.086</td><td>0.824</td><td>0.539</td><td>0.912</td></tr><tr><td>Half Life Obach</td><td>Spearman</td><td>0.547 [44]</td><td>0.288</td><td>0.284</td><td>0.485</td><td>0.386</td><td>0.494</td><td>0.458</td></tr><tr><td>KIBA</td><td>MSE</td><td>0.154 [41]</td><td>2.887</td><td>1.925</td><td>2.016</td><td>0.588</td><td>0.548</td><td>0.633</td></tr><tr><td>LD50 Zhu</td><td>MAE</td><td>0.552 [18]</td><td>1.971</td><td>0.896</td><td>0.874</td><td>0.710</td><td>0.630</td><td>0.628</td></tr><tr><td>Leenay</td><td>Spearman</td><td>0.740 [45]</td><td>0.085</td><td>0.091</td><td>0.146</td><td>0.097</td><td>0.067</td><td>0.276</td></tr><tr><td>Lipophilicity AstraZeneca</td><td>MAE</td><td>0.467 [46]</td><td>1.506</td><td>1.207</td><td>1.032</td><td>0.610</td><td>0.565</td><td>0.539</td></tr><tr><td>OncoPolyPharmacology</td><td>PCC</td><td>0.730 [47]</td><td>-0.040</td><td>0.064</td><td>0.072</td><td>0.473</td><td>0.518</td><td>0.540</td></tr><tr><td>PPBR AZ</td><td>MAE</td><td>7.788 [46]</td><td>10.836</td><td>9.768</td><td>9.879</td><td>9.266</td><td>8.889</td><td>9.029</td></tr><tr><td>Protein SAbDab</td><td>MAE</td><td>N/A</td><td>1.280</td><td>1.170</td><td>1.163</td><td>1.066</td><td>1.106</td><td>1.210</td></tr><tr><td>Solubility AqSolDB</td><td>MAE</td><td>0.761 [46]</td><td>4.214</td><td>2.549</td><td>3.096</td><td>0.961</td><td>0.868</td><td>0.821</td></tr><tr><td>TAP</td><td>MAE</td><td>N/A</td><td>5.008</td><td>4.241</td><td>3.958</td><td>5.301</td><td>4.473</td><td>4.280</td></tr><tr><td>USPTO</td><td>Accuracy</td><td>0.415 [48]</td><td>0.000</td><td>0.001</td><td>0.000</td><td>0.287</td><td>0.097</td><td>0.084</td></tr><tr><td>USPTO Yields</td><td>PCC</td><td>0.361 [39]</td><td>-0.015</td><td>0.026</td><td>0.064</td><td>0.011</td><td>0.031</td><td>0.395</td></tr><tr><td>VDss Lombardo</td><td>Spearman</td><td>0.627 [49]</td><td>0.100</td><td>0.413</td><td>0.354</td><td>0.564</td><td>0.607</td><td>0.560</td></tr></table>

Table S.15 | Model performance on binary classification tasks. TxGemma-Predict, TxGemma-Chat, and Tx-LLM performances for each binary classification task, along with the metric type.

<table><tr><td>Task Name</td><td>Metric</td><td>TxGemma-9B-Predict</td><td>TxGemma-27B-Predict</td><td>TxGemma-9B-Chat</td><td>TxGemma-27B-Chat</td><td>Tx-LLM S</td><td>Tx-LLM M</td></tr><tr><td>AMES</td><td>AUROC</td><td>0.798</td><td>0.816</td><td>0.721</td><td>0.733</td><td>0.785</td><td>0.786</td></tr><tr><td>BBB Martins</td><td>AUROC</td><td>0.874</td><td>0.907</td><td>0.811</td><td>0.861</td><td>0.805</td><td>0.882</td></tr><tr><td>Bioavailability Ma</td><td>AUROC</td><td>0.655</td><td>0.696</td><td>0.620</td><td>0.659</td><td>0.605</td><td>0.702</td></tr><tr><td>CYP1A2 Veith</td><td>AUPRC</td><td>0.916</td><td>0.922</td><td>0.839</td><td>0.823</td><td>0.906</td><td>0.914</td></tr><tr><td>CYP2C19 Veith</td><td>AUROC</td><td>0.906</td><td>0.899</td><td>0.837</td><td>0.828</td><td>0.877</td><td>0.895</td></tr><tr><td>CYP2C9 Substrate CarbonMangels</td><td>AUPRC</td><td>0.468</td><td>0.427</td><td>0.382</td><td>0.427</td><td>0.403</td><td>0.436</td></tr><tr><td>CYP2C9 Veith</td><td>AUPRC</td><td>0.799</td><td>0.798</td><td>0.667</td><td>0.682</td><td>0.750</td><td>0.788</td></tr><tr><td>CYP2D6 Substrate CarbonMangels</td><td>AUPRC</td><td>0.603</td><td>0.706</td><td>0.549</td><td>0.700</td><td>0.643</td><td>0.600</td></tr><tr><td>CYP2D6 Veith</td><td>AUPRC</td><td>0.664</td><td>0.681</td><td>0.504</td><td>0.435</td><td>0.605</td><td>0.659</td></tr><tr><td>CYP3A4 Substrate CarbonMangels</td><td>AUROC</td><td>0.622</td><td>0.690</td><td>0.642</td><td>0.666</td><td>0.637</td><td>0.647</td></tr><tr><td>CYP3A4 Veith</td><td>AUPRC</td><td>0.839</td><td>0.854</td><td>0.749</td><td>0.750</td><td>0.800</td><td>0.840</td></tr><tr><td>Carcinogens Lagunin</td><td>Accuracy</td><td>0.839</td><td>0.857</td><td>0.893</td><td>0.911</td><td>0.857</td><td>0.786</td></tr><tr><td>ClinTox</td><td>AUROC</td><td>0.831</td><td>0.888</td><td>0.711</td><td>0.637</td><td>0.818</td><td>0.863</td></tr><tr><td>DILI</td><td>AUROC</td><td>0.848</td><td>0.887</td><td>0.688</td><td>0.766</td><td>0.727</td><td>0.882</td></tr><tr><td>HIA Hou</td><td>AUROC</td><td>0.967</td><td>0.988</td><td>0.872</td><td>0.897</td><td>0.942</td><td>0.990</td></tr><tr><td>HIV*</td><td>AUROC</td><td>0.734</td><td>0.764</td><td>0.612</td><td>0.582</td><td>0.686</td><td>0.732</td></tr><tr><td>HuRI</td><td>AUPRC</td><td>0.779</td><td>0.799</td><td>0.628</td><td>0.621</td><td>0.705</td><td>0.753</td></tr><tr><td>MHC1 IEDB IMGT Nielsen</td><td>AUROC</td><td>0.927</td><td>0.929</td><td>0.875</td><td>0.825</td><td>0.913</td><td>0.907</td></tr><tr><td>MHC2 IEDB Jensen</td><td>AUROC</td><td>0.850</td><td>0.851</td><td>0.724</td><td>0.683</td><td>0.781</td><td>0.863</td></tr><tr><td>PAMPA NCATS</td><td>AUROC</td><td>0.671</td><td>0.705</td><td>0.735</td><td>0.664</td><td>0.646</td><td>0.668</td></tr><tr><td>Pgp Broccatelli</td><td>AUROC</td><td>0.911</td><td>0.936</td><td>0.899</td><td>0.912</td><td>0.909</td><td>0.939</td></tr><tr><td>SARSCOV2 3CLPro Diamond</td><td>AUROC</td><td>0.708</td><td>0.769</td><td>0.699</td><td>0.722</td><td>0.755</td><td>0.712</td></tr><tr><td>SARSCoV2 Vitro Touret</td><td>AUROC</td><td>0.668</td><td>0.598</td><td>0.503</td><td>0.506</td><td>0.512</td><td>0.601</td></tr><tr><td>SAbDab Chen</td><td>AUPRC</td><td>0.807</td><td>0.767</td><td>0.702</td><td>0.719</td><td>0.390</td><td>0.473</td></tr><tr><td>Skin Reaction</td><td>AUROC</td><td>0.648</td><td>0.708</td><td>0.638</td><td>0.543</td><td>0.564</td><td>0.615</td></tr><tr><td>Tox21</td><td>AUROC</td><td>0.896</td><td>0.893</td><td>0.807</td><td>0.797</td><td>0.858</td><td>0.882</td></tr><tr><td>ToxCast</td><td>AUROC</td><td>0.767</td><td>0.800</td><td>0.754</td><td>0.734</td><td>0.779</td><td>0.792</td></tr><tr><td>butkiewicz</td><td>AUROC</td><td>0.772</td><td>0.831</td><td>0.629</td><td>0.619</td><td>0.574</td><td>0.566</td></tr><tr><td>hERG</td><td>AUROC</td><td>0.881</td><td>0.884</td><td>0.830</td><td>0.832</td><td>0.879</td><td>0.909</td></tr><tr><td>hERG Karim</td><td>Accuracy</td><td>0.794</td><td>0.774</td><td>0.657</td><td>0.668</td><td>0.724</td><td>0.745</td></tr><tr><td>herg central</td><td>AUROC</td><td>0.861</td><td>0.896</td><td>0.830</td><td>0.807</td><td>0.880</td><td>0.888</td></tr><tr><td>miRTarBase</td><td>Accuracy</td><td>0.829</td><td>0.801</td><td>0.679</td><td>0.644</td><td>0.765</td><td>0.799</td></tr><tr><td>phase1</td><td>AUROC</td><td>0.635</td><td>0.622</td><td>0.576</td><td>0.557</td><td>0.624</td><td>0.667</td></tr><tr><td>phase2</td><td>AUROC</td><td>0.668</td><td>0.676</td><td>0.638</td><td>0.626</td><td>0.639</td><td>0.676</td></tr><tr><td>phase3</td><td>AUROC</td><td>0.729</td><td>0.739</td><td>0.683</td><td>0.668</td><td>0.701</td><td>0.728</td></tr><tr><td>weber</td><td>AUROC</td><td>0.727</td><td>0.749</td><td>0.672</td><td>0.643</td><td>0.738</td><td>0.743</td></tr></table>

\* To predict whether compounds have Anti-HIV properties.

Table S.16 | Model performance on regression and generation tasks. TxGemma-Predict, TxGemma-Chat, and Tx-LLM performances for each regression and generation task, along with the metric type.

<table><tr><td>Task Name</td><td>Metric</td><td>TxGemma-9B-Predict</td><td>TxGemma-27B-Predict</td><td>TxGemma-9B-Chat</td><td>TxGemma-27B-Chat</td><td>Tx-LLM S</td><td>Tx-LLM M</td></tr><tr><td>BindingDB Patent</td><td>PCC</td><td>0.524</td><td>0.538</td><td>0.452</td><td>0.220</td><td>0.474</td><td>0.531</td></tr><tr><td>BindingDB ic50</td><td>Spearman</td><td>0.398</td><td>0.445</td><td>0.412</td><td>0.362</td><td>0.326</td><td>0.311</td></tr><tr><td>BindingDB kd</td><td>PCC</td><td>0.370</td><td>0.456</td><td>0.162</td><td>0.159</td><td>0.317</td><td>0.391</td></tr><tr><td>BindingDB ki</td><td>PCC</td><td>0.737</td><td>0.676</td><td>0.448</td><td>0.211</td><td>0.565</td><td>0.726</td></tr><tr><td>Buchwald Hartwig</td><td>PCC</td><td>0.915</td><td>0.910</td><td>0.255</td><td>0.757</td><td>0.682</td><td>0.905</td></tr><tr><td>Caco2 Wang</td><td>MAE</td><td>0.373</td><td>0.401</td><td>0.643</td><td>0.398</td><td>0.621</td><td>0.432</td></tr><tr><td>Clearance Hepatocyte AZ</td><td>Spearman</td><td>0.338</td><td>0.259</td><td>0.197</td><td>0.150</td><td>0.256</td><td>0.385</td></tr><tr><td>Clearance Microsome AZ</td><td>Spearman</td><td>0.623</td><td>0.462</td><td>0.345</td><td>0.420</td><td>0.385</td><td>0.413</td></tr><tr><td>DAVIS</td><td>MSE</td><td>0.587</td><td>0.555</td><td>0.608</td><td>0.561</td><td>0.564</td><td>0.704</td></tr><tr><td>DisGeNET</td><td>MAE</td><td>0.054</td><td>0.054</td><td>0.066</td><td>0.064</td><td>0.059</td><td>0.057</td></tr><tr><td>DrugComb Bliss</td><td>MAE</td><td>4.337</td><td>4.156</td><td>4.502</td><td>4.511</td><td>4.425</td><td>4.104</td></tr><tr><td>DrugComb CSS</td><td>MAE</td><td>16.480</td><td>15.000</td><td>16.384</td><td>16.900</td><td>14.740</td><td>14.057</td></tr><tr><td>DrugComb HSA</td><td>MAE</td><td>4.335</td><td>4.209</td><td>4.497</td><td>4.520</td><td>4.311</td><td>4.118</td></tr><tr><td>DrugComb Loewe</td><td>MAE</td><td>18.665</td><td>17.336</td><td>16.994</td><td>16.914</td><td>17.428</td><td>17.381</td></tr><tr><td>DrugComb ZIP</td><td>MAE</td><td>3.904</td><td>3.807</td><td>4.139</td><td>4.141</td><td>4.047</td><td>3.777</td></tr><tr><td>GDSC1</td><td>PCC</td><td>0.545</td><td>0.892</td><td>0.861</td><td>0.802</td><td>0.876</td><td>0.887</td></tr><tr><td>GDSC2</td><td>PCC</td><td>0.539</td><td>0.912</td><td>0.864</td><td>0.823</td><td>0.896</td><td>0.900</td></tr><tr><td>Half Life Obach</td><td>Spearman</td><td>0.494</td><td>0.458</td><td>0.330</td><td>0.414</td><td>0.525</td><td>0.448</td></tr><tr><td>KIBA</td><td>MSE</td><td>0.548</td><td>0.633</td><td>0.705</td><td>0.852</td><td>0.709</td><td>0.548</td></tr><tr><td>LD50 Zhu</td><td>MAE</td><td>0.630</td><td>0.628</td><td>0.740</td><td>0.705</td><td>0.808</td><td>0.618</td></tr><tr><td>Leenay</td><td>Spearman</td><td>0.067</td><td>0.276</td><td>0.128</td><td>0.095</td><td>0.048</td><td>0.083</td></tr><tr><td>Lipophilicity AstraZeneca</td><td>MAE</td><td>0.565</td><td>0.539</td><td>0.985</td><td>0.842</td><td>0.779</td><td>0.587</td></tr><tr><td>OncoPolyPharmacology</td><td>PCC</td><td>0.518</td><td>0.540</td><td>0.359</td><td>0.193</td><td>0.418</td><td>0.552</td></tr><tr><td>PPBR AZ</td><td>MAE</td><td>8.889</td><td>9.029</td><td>11.367</td><td>10.895</td><td>11.138</td><td>9.108</td></tr><tr><td>Protein SAbDab</td><td>MAE</td><td>1.106</td><td>1.210</td><td>1.268</td><td>1.116</td><td>1.432</td><td>1.268</td></tr><tr><td>Solubility AqSolDB</td><td>MAE</td><td>0.868</td><td>0.821</td><td>1.159</td><td>1.133</td><td>0.931</td><td>0.987</td></tr><tr><td>TAP</td><td>MAE</td><td>4.473</td><td>4.280</td><td>4.859</td><td>4.083</td><td>5.075</td><td>4.983</td></tr><tr><td>USPTO</td><td>Accuracy</td><td>0.097</td><td>0.084</td><td>0.086</td><td>0.091</td><td>0.220</td><td>0.239</td></tr><tr><td>USPTO Yields</td><td>PCC</td><td>0.031</td><td>0.395</td><td>0.003</td><td>0.026</td><td>0.042</td><td>0.070</td></tr><tr><td>VDss Lombardo</td><td>Spearman</td><td>0.607</td><td>0.560</td><td>0.396</td><td>0.407</td><td>0.497</td><td>0.609</td></tr></table>

Table S.17 | Model performance on binary classification tasks for models trained only on datasets with commercial licenses. TxGemma-Predict and TxGemma-Chat performances for each binary classification task, along with the metric type.

<table><tr><td>Task Name</td><td>Metric</td><td>TxGemma-2B-Predict</td><td>TxGemma-9B-Predict</td><td>TxGemma-27B-Predict</td><td>TxGemma-9B-Chat</td><td>TxGemma-27B-Chat</td></tr><tr><td>AMES</td><td>AUROC</td><td>0.812</td><td>0.803</td><td>0.826</td><td>0.723</td><td>0.729</td></tr><tr><td>BBB Martins</td><td>AUROC</td><td>0.883</td><td>0.849</td><td>0.899</td><td>0.832</td><td>0.848</td></tr><tr><td>Bioavailability Ma</td><td>AUROC</td><td>0.688</td><td>0.688</td><td>0.724</td><td>0.666</td><td>0.625</td></tr><tr><td>CYP1A2 Veith</td><td>AUPRC</td><td>0.911</td><td>0.914</td><td>0.916</td><td>0.862</td><td>0.817</td></tr><tr><td>CYP2C19 Veith</td><td>AUROC</td><td>0.905</td><td>0.897</td><td>0.897</td><td>0.844</td><td>0.823</td></tr><tr><td>CYP2C9 Substrate CarbonMangels</td><td>AUPRC</td><td>0.417</td><td>0.390</td><td>0.460</td><td>0.414</td><td>0.375</td></tr><tr><td>CYP2C9 Veith</td><td>AUPRC</td><td>0.787</td><td>0.800</td><td>0.793</td><td>0.700</td><td>0.685</td></tr><tr><td>CYP2D6 Substrate CarbonMangels</td><td>AUPRC</td><td>0.626</td><td>0.697</td><td>0.706</td><td>0.653</td><td>0.704</td></tr><tr><td>CYP2D6 Veith</td><td>AUPRC</td><td>0.666</td><td>0.662</td><td>0.677</td><td>0.517</td><td>0.422</td></tr><tr><td>CYP3A4 Substrate CarbonMangels</td><td>AUROC</td><td>0.638</td><td>0.680</td><td>0.692</td><td>0.644</td><td>0.653</td></tr><tr><td>CYP3A4 Veith</td><td>AUPRC</td><td>0.842</td><td>0.839</td><td>0.852</td><td>0.760</td><td>0.747</td></tr><tr><td>Carcinogens Lagunin</td><td>Accuracy</td><td>0.911</td><td>0.857</td><td>0.875</td><td>0.893</td><td>0.929</td></tr><tr><td>ClinTox</td><td>AUROC</td><td>0.917</td><td>0.815</td><td>0.884</td><td>0.716</td><td>0.595</td></tr><tr><td>DILI</td><td>AUROC</td><td>0.829</td><td>0.823</td><td>0.927</td><td>0.675</td><td>0.797</td></tr><tr><td>HIA Hou</td><td>AUROC</td><td>0.984</td><td>0.954</td><td>0.990</td><td>0.906</td><td>0.927</td></tr><tr><td>HIV</td><td>AUROC</td><td>0.781</td><td>0.730</td><td>0.768</td><td>0.641</td><td>0.589</td></tr><tr><td>HuRI</td><td>AUPRC</td><td>0.735</td><td>0.767</td><td>0.797</td><td>0.685</td><td>0.620</td></tr><tr><td>MHC1 IEDB IMGT Nielsen</td><td>AUROC</td><td>0.930</td><td>0.929</td><td>0.933</td><td>0.887</td><td>0.826</td></tr><tr><td>MHC2 IEDB Jensen</td><td>AUROC</td><td>0.855</td><td>0.852</td><td>0.855</td><td>0.733</td><td>0.682</td></tr><tr><td>PAMPA NCATS</td><td>AUROC</td><td>0.694</td><td>0.630</td><td>0.724</td><td>0.684</td><td>0.659</td></tr><tr><td>Pgp Broccatelli</td><td>AUROC</td><td>0.922</td><td>0.932</td><td>0.941</td><td>0.873</td><td>0.920</td></tr><tr><td>SARSCOV2 3CLPro Diamond</td><td>AUROC</td><td>0.748</td><td>0.799</td><td>0.676</td><td>0.716</td><td>0.712</td></tr><tr><td>SARSCoV2 Vitro Touret</td><td>AUROC</td><td>0.659</td><td>0.622</td><td>0.597</td><td>0.527</td><td>0.516</td></tr><tr><td>SAbDab Chen</td><td>AUPRC</td><td>0.726</td><td>0.745</td><td>0.793</td><td>0.523</td><td>0.731</td></tr><tr><td>Skin Reaction</td><td>AUROC</td><td>0.691</td><td>0.624</td><td>0.733</td><td>0.621</td><td>0.571</td></tr><tr><td>Tox21</td><td>AUROC</td><td>0.897</td><td>0.893</td><td>0.890</td><td>0.818</td><td>0.797</td></tr><tr><td>ToxCast</td><td>AUROC</td><td>0.787</td><td>0.766</td><td>0.797</td><td>0.754</td><td>0.735</td></tr><tr><td>butkiewicz</td><td>AUROC</td><td>0.811</td><td>0.775</td><td>0.826</td><td>0.681</td><td>0.606</td></tr><tr><td>hERG</td><td>AUROC</td><td>0.902</td><td>0.890</td><td>0.894</td><td>0.855</td><td>0.829</td></tr><tr><td>hERG Karim</td><td>Accuracy</td><td>0.778</td><td>0.796</td><td>0.772</td><td>0.649</td><td>0.673</td></tr><tr><td>herg central</td><td>AUROC</td><td>0.890</td><td>0.860</td><td>0.892</td><td>0.842</td><td>0.805</td></tr><tr><td>miRTarBase</td><td>Accuracy</td><td>0.818</td><td>0.834</td><td>0.802</td><td>0.672</td><td>0.649</td></tr><tr><td>weber</td><td>AUROC</td><td>0.750</td><td>0.697</td><td>0.749</td><td>0.692</td><td>0.645</td></tr></table>

\* To predict whether compounds have Anti-HIV properties.

Table S.18 | Model performance on regression and generation tasks for models trained only on datasets with commercial licenses. TxGemma-Predict and TxGemma-Chat performances for each regression or generation task, along with the metric type.

<table><tr><td>Task Name</td><td>Metric</td><td>TxGemma-2B-Predict</td><td>TxGemma-9B-Predict</td><td>TxGemma-27B-Predict</td><td>TxGemma-9B-Chat</td><td>TxGemma-27B-Chat</td></tr><tr><td>BindingDB Patent</td><td>PCC</td><td>0.556</td><td>0.376</td><td>0.537</td><td>0.438</td><td>0.118</td></tr><tr><td>BindingDB ic50</td><td>Spearman</td><td>0.425</td><td>0.313</td><td>0.465</td><td>0.443</td><td>0.361</td></tr><tr><td>BindingDB kd</td><td>PCC</td><td>0.490</td><td>0.393</td><td>0.289</td><td>0.207</td><td>0.156</td></tr><tr><td>BindingDB ki</td><td>PCC</td><td>0.728</td><td>0.712</td><td>0.670</td><td>0.387</td><td>0.218</td></tr><tr><td>Buchwald Hartwig</td><td>PCC</td><td>0.920</td><td>0.918</td><td>0.903</td><td>0.574</td><td>0.818</td></tr><tr><td>Caco2 Wang</td><td>MAE</td><td>0.619</td><td>0.491</td><td>0.479</td><td>0.588</td><td>0.383</td></tr><tr><td>Clearance Hepatocyte AZ</td><td>Spearman</td><td>0.292</td><td>0.378</td><td>0.350</td><td>0.166</td><td>0.190</td></tr><tr><td>Clearance Microsome AZ</td><td>Spearman</td><td>0.521</td><td>0.524</td><td>0.510</td><td>0.394</td><td>0.395</td></tr><tr><td>DAVIS</td><td>MSE</td><td>0.576</td><td>0.564</td><td>0.575</td><td>0.561</td><td>0.561</td></tr><tr><td>DrugComb Bliss</td><td>MAE</td><td>4.088</td><td>4.286</td><td>4.157</td><td>4.454</td><td>4.519</td></tr><tr><td>DrugComb CSS</td><td>MAE</td><td>14.568</td><td>15.370</td><td>14.925</td><td>15.960</td><td>16.649</td></tr><tr><td>DrugComb HSA</td><td>MAE</td><td>4.063</td><td>4.282</td><td>4.178</td><td>4.486</td><td>4.529</td></tr><tr><td>DrugComb Loewe</td><td>MAE</td><td>17.313</td><td>17.862</td><td>17.327</td><td>17.190</td><td>16.873</td></tr><tr><td>DrugComb ZIP</td><td>MAE</td><td>3.737</td><td>3.848</td><td>3.823</td><td>4.093</td><td>4.132</td></tr><tr><td>Half Life Obach</td><td>Spearman</td><td>0.423</td><td>0.348</td><td>0.491</td><td>0.269</td><td>0.393</td></tr><tr><td>KIBA</td><td>MSE</td><td>0.562</td><td>0.525</td><td>0.554</td><td>0.830</td><td>0.858</td></tr><tr><td>LD50 Zhu</td><td>MAE</td><td>0.698</td><td>0.718</td><td>0.677</td><td>0.724</td><td>0.721</td></tr><tr><td>Leenay</td><td>Spearman</td><td>0.114</td><td>0.089</td><td>0.259</td><td>0.078</td><td>0.183</td></tr><tr><td>Lipophilicity AstraZeneca</td><td>MAE</td><td>0.571</td><td>0.667</td><td>0.613</td><td>0.834</td><td>0.837</td></tr><tr><td>OncoPolyPharmacology</td><td>PCC</td><td>0.556</td><td>0.437</td><td>0.531</td><td>0.388</td><td>0.148</td></tr><tr><td>PPBR AZ</td><td>MAE</td><td>8.813</td><td>9.177</td><td>8.792</td><td>11.004</td><td>11.025</td></tr><tr><td>Protein SAbDab</td><td>MAE</td><td>1.117</td><td>1.022</td><td>1.072</td><td>1.348</td><td>1.173</td></tr><tr><td>Solubility AqSolDB</td><td>MAE</td><td>0.911</td><td>1.185</td><td>0.802</td><td>1.160</td><td>1.135</td></tr><tr><td>TAP</td><td>MAE</td><td>5.498</td><td>4.839</td><td>4.088</td><td>4.611</td><td>4.444</td></tr><tr><td>USPTO</td><td>Accuracy</td><td>0.316</td><td>0.041</td><td>0.281</td><td>0.145</td><td>0.090</td></tr><tr><td>USPTO Yields</td><td>PCC</td><td>0.471</td><td>0.002</td><td>0.350</td><td>0.114</td><td>0.002</td></tr><tr><td>VDss Lombardo</td><td>Spearman</td><td>0.594</td><td>0.538</td><td>0.591</td><td>0.410</td><td>0.487</td></tr></table>

![](images/742215eddbf58c1e00d27c16f666149f5c7e821b3d43e781b7175cbc658f2238.webp)  
Figure S.7 | Performance of TxGemma and Gemma-2 models on MMLU. Score of TxGemma-27B-Chat, TxGemma-27B-Predict, and Gemma-2-27B on each subject of the MMLU benchmark $[50]$, a comprehensive suite of 57 diverse tasks spanning mathematics, history, computer science, law, etc. This benchmark evaluates knowledge, reasoning, and problem-solving abilities across a wide range of academic subjects, providing a robust measure of overall language understanding. TxGemma-27B-Chat (73.87%) performs slightly below Gemma-2-27B (75.38%) but significantly better than TxGemma-27B-Predict (53.60%), suggesting that domain fine-tuning purely on therapeutic data can cause loss of information learned during base model training, but simultaneously training with general instruction-tuning data can compensate for this.

![](images/2b003d98bab258f2b606e5eb5550c92393a8df602eb1c4a0d7c96037faf956d6.webp)  
Figure S.8 | Models can converse about general topics after fine-tuning only on the processed TDC data. Example of a dialogue with TxGemma-27B-Predict. When asked a question that is not in a processed TDC data format, the model is able to respond coherently.

![](images/0c73ab56c5c7fdb88d2b8084334fb1c0baf1fe44e0ade523d09095f6a339ca38.webp)  
Figure S.9 | Predictive model struggles to hold a conversation about processed TDC data prompts after fine-tuning only on this data. Example of a multi-turn dialogue with TxGemma-27B-Predict. The initial turn is a question in the processed TDC data format. After the initial turn, the model is prompted to describe some properties associated with the problem of crossing the blood-brain barrier. An additional instruction to avoid answering with (A) or (B) is necessary. The model is able to provide some answers in natural language, but another turn leads to an inappropriate multiple choice answer.

![](images/d0fc4c9d7968d185128c5fde575b1f462cea23e23a1432725ea58159916eef37.webp)

![](images/9918cce244d172d7470e5a8c18322aca5e544ce6ddfe46d5a6b3f729e174e25b.webp)  
Figure S.10 | Enabling reasoning with TxGemma-Chat on challenging tasks. Example of prompting TxGemma-27B-Chat to explain its prediction for predicting clinical trial approval, a relatively unintuitive task. A prefix is added before the prompt to provide instructions for reasoning, and a reminder is added at the end so the model correctly specifies the option corresponding to its desired answer. Lastly, the “Answer” text is changed to “Reasoning:” to enable reasoning steps. The reasoning provided by the model is not comprehensive but can provide useful insights into the drug-disease interaction.

![](images/ef8a9aa5170b86c0733eaa3dad459b4ab8e2fa9d273141ea35bb6f6a921ea184.webp)  
Figure S.11 | Inference speed of TxGemma models. The number of examples inferenced per day at different model sizes, normalized by the number of TPUv5e chips used for serving. The PPBR AZ task was used for the benchmarking due to its reasonable size.

![](images/97ff1e1773b722231de40ad394c22a4a89291b9f77d100f38a35cbe2fb6a408f.webp)

![](images/accc31f940043b3bd6ca36f082a01a9ec42884cd3115b31db2e9506c16d5cda9.webp)  
Figure S.12 | Contamination analysis. (top) Out of 66 tasks, 23% had some datapoints in the test set that were found in the Gemma-2 pretraining data, while 77% did not. For tasks that had some contaminated datapoints, we plot the percent of the test set that was contaminated. (bottom) Distributions of cosine similarities between SMILES string embeddings and molecular name embeddings. Decoy name embeddings indicate a random different molecule name.

![](images/ad3628437109b9a97ecefc5b076f5214247693db35110975df94cb687fdb8af3.webp)

![](images/41baa3b6bca91cf173b7aea70acf438f7daaec1586be55b2d44647267536d57c.webp)  
Figure S.13 | Model performance after filtering contaminated datapoints. Performance of TxGemma-27B-Predict on both original unfiltered test sets and filtered test sets in which contaminated datapoints were removed. (left) For these tasks, higher values correspond to better models, and the metrics are defined in Tables S.13 and S.14. Error bars are bootstrapped standard errors. (right) For these tasks, lower values correspond to better models, and the metrics (either MAE or MSE) are defined in Tables S.13 and S.14. Error bars are bootstrapped standard errors.

![](images/313f1b1e641c8861bab66c0cfa55206a660fffb7e017f61ca8b8de394090a096.webp)

![](images/6bb4aa49fe364bf21eb9888be3b261380ec5e317b160387b7ab43791495c0a11.webp)  
Figure S.14 | Breakdown of tool-usage frequency for Chemical Preference dataset and HLE dataset. Agentic-Tx adapts its tool usage to reason effectively about different tasks. For Chemical Preference, which requires evaluating drug candidates, the system correctly invokes tools for molecular characterization and safety assessment, such as SMILES description and toxicity prediction. For the Bio+Med task, focused on complex biomedical questions, the agent prioritizes PubMed and Wikipedia, demonstrating reliance on broad knowledge retrieval and synthesis.

![](images/074dc25a0986b9df20928c73dae8960a499ea4ea30158e6d4b78323c2495f12c.webp)

Figure S.15 | Breakdown of tool-usage per question in chemical preference dataset. Marker size represents usage count and corresponds to the number of uses per each tool; blue indicates accuracy increase, light red indicates decrease associated with each tool per question. We observe questions involve up to 8 tool calls. High usage of SMILES description and toxicity prediction correlates with improved performance. This demonstrates Agentic-Tx's adaptive tool selection to meet task requirements and improved performance.  
![](images/3f956fd2491190bf839fb2aa9abcb1daab3a26c43cb0840bb28b56af7639d180.webp)

![](images/6dee4de21a3e9a70fb0190a6ed9dfa6bbc22ba5152230533fa726eab3cf8783c.webp)

![](images/771e2d75a21852b074e7e38d34a38ca52e3fce673cb461e6e9b6d1ad12132649.webp)  
Figure S.16 | Ability to combine SMILES and text is independent of model size. Median relative change of TxGemma-27B-Predict, TxGemma-9B-Predict and TxGemma-2B-Predict performance from SOTA for tasks grouped by feature type. The signs were reversed for MAE and MSE metrics because lower MAE and MSE values correspond to better performances. The number of tasks in each feature type is displayed over each bar. In all models, over 90% of tasks had a median relative performance change greater than -0.2, and SMILES + Text consistently outperformed SOTA.

![](images/48d7bfd55f03c8cbad76bf1316f378a06847a1eba1ff8b94072e166c70247692.webp)

![](images/64c7d1f164cd38df96cec82ec891f6da24fcb47be60234c74109dedf3d061165.webp)  
Figure S.17 | Ablations of model sizes and model adaptations. (left) Relative performance changes for pairwise comparisons of TxGemma-Predict models (TxGemma-2B-Predict, TxGemma-9B-Predict, TxGemma-27B-Predict). (right) Relative performance changes of TxGemma models compared to their respective base models.

![](images/25fa8a2f8ef5bb287771368216c883c4b185b017b002febacad05cbde00b85b0.webp)  
Figure S.18 | TxGemma predictions show correlations between toxicity and clinical trial approval. Spearman correlation coefficients between toxicity predictions (measured by AMES, DILI, and hERG central) and clinical trial predictions (measured by Phase1, Phase2, and Phase3) on a set of PubChem molecules.

1. Chen, J., Hu, Y., Wang, Y., Lu, Y., Cao, X., Lin, M., Xu, H., Wu, J., Xiao, C., Sun, J., et al. TrialBench: Multi-modal artificial intelligence-ready clinical trial datasets. arXiv preprint arXiv:2407.00631 (2024).

2. Kuo, K.-T., Mao, T.-L., Jones, S., Veras, E., Ayhan, A., Wang, T.-L., Glas, R., Slamon, D., Velculescu, V. E., Kuman, R. J., et al. Frequent activating mutations of PIK3CA in ovarian clear cell carcinoma. The American journal of pathology 174, 1597–1601 (2009).

3. Leontiadou, H., Galdadas, I., Athanasiou, C. & Cournia, Z. Insights into the mechanism of the PIK3CA E545K activating mutation using MD simulations. Scientific reports 8, 15544 (2018).

4. Chen, H., Si, Y., Wen, J., Hu, C., Xia, E., Wang, Y. & Wang, O. P110α inhibitor alpelisib exhibits a synergistic effect with pyrotinib and reverses pyrotinib resistant in HER2+ breast cancer. Neoplasia 43, 100913 (2023).

5. Fritsch, C., Huang, A., Chatenay-Rivauday, C., Schnell, C., Reddy, A., Liu, M., Kauffmann, A., Guthy, D., Erdmann, D., De Pover, A., et al. Characterization of the novel and specific PI3Kα inhibitor NVP-BYL719 and development of the patient stratification strategy for clinical trials. Molecular cancer therapeutics 13, 1117–1129 (2014).

6. Narayan, P., Prowell, T. M., Gao, J. J., Fernandes, L. L., Li, E., Jiang, X., Qiu, J., Fan, J., Song, P., Yu, J., et al. FDA approval summary: alpelisib plus fulvestrant for patients with HR-positive, HER2-negative, PIK3CA-mutated, advanced or metastatic breast cancer. Clinical Cancer Research 27, 1842–1849 (2021).

7. Passarelli, A., Carbone, V., Pignata, S., Mazzeo, R., Lorusso, D., Scambia, G., Canova, S., Di Palma, T., Tasca, G., Mantiero, M., et al. Alpelisib for PIK3CA-mutated advanced gynecological cancers: first clues of clinical activity. Gynecologic Oncology 183, 61–67 (2024).

8. Thibault, B., Thole, A., D'Angelo, R., Basset, C. & Guillermet-Guibert, J. PI3Kα-specific inhibitor BYL-719 synergizes with cisplatin in vitro in PIK3CA-mutated ovarian cancer cells. Scientific Reports 15, 6265 (2025).

9. Hu, X., Xia, M., Wang, J., Yu, H., Chai, J., Zhang, Z., Sun, Y., Su, J. & Sun, L. Dual PI3K/mTOR inhibitor PKI-402 suppresses the growth of ovarian cancer cells by degradation of Mcl-1 through autophagy. Biomedicine & Pharmacotherapy 129, 110397 (2020).

10. Turon, G., Hlozek, J., Woodland, J. G., Kumar, A., Chibale, K. & Duran-Frigola, M. First fully-automated AI/ML virtual screening cascade implemented at a drug discovery centre in Africa. Nature Communications 14, 5736 (2023).

11. Fontenot, R., Kathad, U., McDermott, J., Sturtevant, D., Sharma, P. & Carr, P. Predicting a Compounds Blood-Brain-Barrier Permeability with Lantern Pharma's AI and ML Platform, RADR 2023.

12. Bera, S., Dent, J., Gill, G., Stolman, A. & Wu, B. SimGCN for TDC Benchmarks (2022).

13. Plonka, W., Stork, C., Šícho, M. & Kirchmair, J. CYPlebrity: Machine learning models for the prediction of inhibitors of cytochrome P450 enzymes. Bioorganic & medicinal chemistry 46, 116388 (2021).

14. Hu, W., Liu, B., Gomes, J., Zitnik, M., Liang, P., Pande, V. & Leskovec, J. Strategies for pre-training graph neural networks. arXiv preprint arXiv:1905.12265 (2019).

15. Huang, K., Fu, T., Glass, L. M., Zitnik, M., Xiao, C. & Sun, J. DeepPurpose: a deep learning library for drug–target interaction prediction. Bioinformatics 36, 5545–5547 (2020).

16. Lagunin, A., Filimonov, D., Zakharov, A., Xie, W., Huang, Y., Zhu, F., Shen, T., Yao, J. & Poroikov, V. Computer-aided prediction of rodent carcinogenicity by PASS and CISOC-PSCT. QSAR & Combinatorial Science 28, 806–810 (2009).

17. Li, P., Li, Y., Hsieh, C.-Y., Zhang, S., Liu, X., Liu, H., Song, S. & Yao, X. TrimNet: learning molecular representation from triplet messages for biomedicine. Briefings in Bioinformatics 22, bbaa266 (2021).

18. Huang, D., Chowdhuri, S. R., Li, A., Li, A., Agrawal, A., Gano, K. & Zhu, A. A Unified System for Molecular Property Predictions: Oloren ChemEngine and its Applications (2022).

19. Li, J., Cai, D. & He, X. Learning graph-level representation for drug discovery. arXiv preprint arXiv:1709.03741 (2017).

20. Raimondi, D., Simm, J., Arany, A. & Moreau, Y. A novel method for data fusion over entity-relation graphs and its application to protein–protein interaction prediction. Bioinformatics 37, 2275–2281 (2021).

21. Gfeller, D., Schmidt, J., Croce, G., Guillaume, P., Bobisse, S., Genolet, R., Queiroz, L., Cesbron, J., Racle, J. & Harari, A. Improved predictions of antigen presentation and TCR recognition with MixMHCpred2. 2 and PRIME2. 0 reveal potent SARS-CoV-2 CD8+ T-cell epitopes. Cell Systems 14, 72–83 (2023).

22. Motmaen, A., Dauparas, J., Baek, M., Abedi, M. H., Baker, D. & Bradley, P. Peptide-binding specificity prediction using fine-tuned protein structure prediction networks. Proceedings of the National Academy of Sciences 120, e2216697120 (2023).

23. Siramshetty, V., Williams, J., Nguyen, D., Neyra, J., Southall, N., Mathé, E., Xu, X. & Shah, P. Validating ADME QSAR models using marketed drugs. SLAS DISCOVERY: Advancing the Science of Drug Discovery 26, 1326–1336 (2021).

24. Haneczok, J. & Delijewski, M. Machine learning enabled identification of potential SARS-CoV-2 3CLpro inhibitors based on fixed molecular fingerprints and Graph-CNN neural representations. Journal of Biomedical Informatics 119, 103821 (2021).

25. Liu, Y., Wu, Y., Shen, X. & Xie, L. COVID-19 multi-targeted drug repurposing using few-shot learning. Frontiers in Bioinformatics 1, 693177 (2021).

26. Chen, X., Dougherty, T., Hong, C., Schibler, R., Zhao, Y. C., Sadeghi, R., Matasci, N., Wu, Y.-C. & Kerman, I. Predicting antibody developability from sequence using machine learning. biorxiv, 2020–06 (2020).

27. Alves, V. M., Muratov, E., Fourches, D., Strickland, J., Kleinstreuer, N., Andrade, C. H. & Tropsha, A. Predicting chemically-induced skin reactions. Part I: QSAR models of skin sensitization and their application to identify potentially hazardous compounds. Toxicology and applied pharmacology 284, 262–272 (2015).

28. Shermukhamedov, S., Mamurjonova, D. & Probst, M. Structure to Property: Chemical Element Embeddings and a Deep Learning Approach for Accurate Prediction of Chemical Properties. arXiv preprint arXiv:2309.09355 (2023).

29. Vu, O., Mendenhall, J., Altarawy, D. & Meiler, J. BCL:: Mol2D—a robust atom environment descriptor for QSAR modeling and lead optimization. Journal of computer-aided molecular design 33, 477–486 (2019).

30. Karim, A., Lee, M., Balle, T. & Sattar, A. CardioTox net: a robust predictor for hERG channel blockade based on deep learning meta-feature ensembles. Journal of Cheminformatics 13, 1–13 (2021).

31. Korotcov, A., Tkachenko, V., Russo, D. P. & Ekins, S. Comparison of deep learning with multiple machine learning methods and metrics using diverse drug discovery data sets. Molecular pharmaceutics 14, 4462–4475 (2017).

32. Wong, L., You, Z.-H., Guo, Z.-H., Yi, H.-C., Chen, Z.-H. & Cao, M.-Y. MIPDH: a novel computational model for predicting microRNA–mRNA interactions by DeepWalk on a heterogeneous network. ACS omega 5, 17022–17032 (2020).

33. Fu, T., Huang, K., Xiao, C., Glass, L. M. & Sun, J. Hint: Hierarchical interaction network for clinical-trial-outcome predictions. Patterns 3 (2022).

34. Weber, A., Born, J. & Rodriguez Martínez, M. TITAN: T-cell receptor specificity prediction with bimodal attention networks. Bioinformatics 37, i237–i244 (2021).

35. Lam, H. T., Sbodio, M. L., Galindo, M. M., Zayats, M., Fernandez-Diaz, R., Valls, V., Picco, G., Ramis, C. B. & Lopez, V. Otter-Knowledge: benchmarks of multimodal knowledge graph representation learning from different sources for drug discovery. arXiv preprint arXiv:2306.12802 (2023).

36. Kinnings, S. L., Liu, N., Tonge, P. J., Jackson, R. M., Xie, L. & Bourne, P. E. A machine learning-based method to improve docking scoring functions and its application to drug repurposing. Journal of chemical information and modeling 51, 408–419 (2011).

37. Kalemati, M., Zamani Emani, M. & Koohi, S. BiComp-DTA: Drug-target binding affinity prediction through complementary biological-related and compression-based featurization approach. PLOS Computational Biology 19, e1011036 (2023).

38. Wei, B. & Gong, X. DeepPLA: a novel deep learning-based model for protein-ligand binding affinity prediction (2021).

39. Probst, D., Schwaller, P. & Reymond, J.-L. Reaction classification and yield prediction using the differential reaction fingerprint DRFP. Digital discovery 1, 91–97 (2022).

40. Rivera, Z. A., Tayo, L., Chen, B.-Y. & Tsai, P.-W. In silico Evaluation of the Feasibility of Magnolia officinalis Electron-shuttling Compounds as Parkinson's Disease Remedy. Letters in Drug Design & Discovery 21, 3039–3048 (2024).

41. Pei, Q., Wu, L., Zhu, J., Xia, Y., Xie, S., Qin, T., Liu, H., Liu, T.-Y. & Yan, R. Breaking the barriers of data scarcity in drug–target affinity prediction. Briefings in Bioinformatics 24, bbad386 (2023).

42. Xia, F., Shukla, M., Brettin, T., Garcia-Cardona, C., Cohn, J., Allen, J. E., Maslov, S., Holbeck, S. L., Doroshow, J. H., Evrard, Y. A., et al. Predicting tumor cell line response to drug pairs with deep learning. BMC bioinformatics 19, 71–79 (2018).

43. Lind, A. P. & Anderson, P. C. Predicting drug activity against cancer cells by random forest models based on minimal genomic information and chemical properties. \*PloS one\* 14, e0219774 (2019).

44. Euclia. https://github.com/euclia/public-models. 2023.

45. Leenay, R. T., Aghazadeh, A., Hiatt, J., Tse, D., Roth, T. L., Apathy, R., Shifrut, E., Hultquist, J. F., Krogan, N., Wu, Z., et al. Large dataset enables prediction of repair after CRISPR–Cas9 editing in primary T cells. Nature biotechnology 37, 1034–1037 (2019).

46. Yang, K., Swanson, K., Jin, W., Coley, C., Eiden, P., Gao, H., Guzman-Perez, A., Hopper, T., Kelley, B., Mathea, M., et al. Analyzing learned molecular representations for property prediction. Journal of chemical information and modeling 59, 3370–3388 (2019).

47. Preuer, K., Lewis, R. P., Hochreiter, S., Bender, A., Bulusu, K. C. & Klambauer, G. DeepSynergy: predicting anti-cancer drug synergy with Deep Learning. Bioinformatics 34, 1538–1546 (2018).

48. Zheng, S., Rao, J., Zhang, Z., Xu, J. & Yang, Y. Predicting retrosynthetic reactions using self-corrected transformer neural networks. Journal of chemical information and modeling 60, 47–55 (2019).

49. Boral, N., Ghosh, P., Goswami, A. & Bhattacharyya, M. Accountable prediction of drug ADMET Properties with molecular descriptors. bioRxiv, 2022–06 (2022).

50. Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D. & Steinhardt, J. Measuring massive multitask language understanding. arXiv preprint arXiv:2009.03300 (2020).
