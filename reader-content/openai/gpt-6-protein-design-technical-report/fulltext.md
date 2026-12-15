---
id: openai:gpt-6-protein-design-technical-report
title: GPT-6 models demonstrate intrinsic protein-design capabilities
source_url: https://openai.com/index/gpt-6-models-demonstrate-intrinsic-protein-design-capabilities/
source_sha256: 09e40353271c7859f22eeac3e9ffadc1ff36e8ef6cdcecca2929e4ba27c818d3
ocr_sha256: 3322a279abaa40d9014b9649585803b71d3358bf0b0283e18638d915bf287078
---

# GPT-6 as a Universal Foundation Model for Protein Biology: Beyond Specialized Models

Masatoshi Uehara $^{1}$, Edward Zhou $^{1}$, Joshua Park $^{1}$, Morgan Griffiths $^{1}$,

Austin Clyde $^{1}$, Suyash Shringarpure $^{1}$, Yuan Yuan $^{1}$, Kevin Rao $^{1}$,

Anton Bushuiev $^{2}$, Michael Yu $^{2}$, Kathryn M. Collins $^{3}$, Jesse Hendricks $^{3}$, Puwanat Sangkhapreecha $^{3}$, Lee-Shin Chu $^{3}$, Sharrol Bachas $^{3}$, Joy Jiao $^{11}$

$^{1}$ Life Science Team, OpenAI

$^{2}$ Contractor, OpenAI

$^{3}$ Onava AI

November 24, 2026

## Abstract

Specialized models have transformed protein structure prediction and design, yet incorporating new molecular constraints often requires modifying the software or retraining the model. Here we show that general-purpose language models in the GPT-6 family can perform diverse protein modeling and design tasks using only reasoning and code, with natural language as a common means of specifying molecular constraints. We experimentally evaluated a pre-release version of GPT-6.2 on de novo backbone generation and inverse folding. GPT-designed backbones paired with SolubleMPNN sequences yielded minibinders against all five protein targets tested. Inverse folding of nonpublic target-binder backbones yielded binders whose sequences differed extensively from the withheld parental sequences. Antibody inverse folding and therapeutic antibody redesign likewise yielded variants that retained binding despite substantial substitutions in their complementarity-determining regions. Across computational benchmarks, GPT-6 models often matched or exceeded specialized baselines in structure and sequence design, ligand docking and variant effect prediction, while remaining substantially less accurate in global fold prediction. By changing the prompt alone, we could specify binding interfaces, prescribe protein's secondary structures, control sequence divergence or constrain ligand poses. This steerability allows researchers to incorporate new structural information and revise design objectives within the same model, without further training. Together, these results demonstrate broad intrinsic protein capabilities in general-purpose language models and support a path toward programmable molecular design guided by natural-language instructions and biological reasoning.

## Contents

1 Introduction 3
2 Capability Analysis: Protein Structure Design 6
3 Capability Analysis: Protein Sequence Design 17
4 Capability Analysis: Structure Prediction 30
5 Capability Analysis: Variant Effect Prediction 39
6 How Does GPT Address Problems in Protein Biology? 40
7 Conclusion — Towards Programmable Molecular Design 47
8 Methods 48
Acknowledgements 50
References 50
Appendix 60
A Details of Figure 2 60
B Experimental Methods 61
C Generation and Experimental Validation of Parental VHH Binders 63
D Additional Analyses of Experimental Studies 64
E Further Examples of How Models Solve Protein Biology 79

## 1 Introduction

Recent advances in specialized artificial intelligence (AI) models have transformed protein structure prediction and computational design, opening new opportunities for biological discovery and therapeutic development. These advances span several complementary tasks, including the generation of protein structures, sequence design, and the prediction of structural and functional properties. For example, RFdiffusion (Watson et al. 2023) enables the generation of protein backbones subject to structural constraints, while ProteinMPNN (Dauparas et al. 2022) designs amino acid sequences compatible with specified backbone geometries. Complementing these generative approaches, AlphaFold (Jumper et al. 2021) predicts protein structures from sequence, and protein language models such as the ESM family of models (Rives et al. 2021) learn sequence representations that can be leveraged for downstream predictive tasks. Together, these models provide complementary capabilities that can be integrated into computational protein design workflows.

Increasingly capable LLMs can serve as agents that orchestrate these specialized models and tools. Recent examples include the Virtual Lab, which developed a nanobody-design pipeline combining ESM, AlphaFold-Multimer, and Rosetta (Swanson et al. 2025); Biomni, which integrates biomedical tools and databases through code-based execution (Huang et al. 2026); and Chaperone, which enables LLM agents to coordinate RFdiffusion3, ProteinMPNN, AlphaFold 3, and other protein-design tools through standardized interfaces (Butcher, Chen, et al. 2026). An Anthropic technical report described a binder-design workflow in which Claude used an approximately 16,000-word prompt to coordinate a suite of protein-design and structure-prediction tools, with subsequent experimental validation of binding (Claude Science and Shanehsazzadeh 2026).

Despite expert agentic orchestration, designs resulting from tool-based workflows remain constrained by the capabilities and steerability of the specialized tools.

\- Limited Capabilities: In specialized protein models, generalization beyond familiar sequence, structural, and functional contexts remains a recurring challenge. Protein-ligand cofolding accuracy depends strongly on similarity to training examples (Škrinjar et al. 2026), and models can retain familiar poses despite perturbations to binding-site chemistry that should alter molecular recognition (Masters et al. 2025). Controlled tests of an AlphaFold2-derived model also reveal difficulty recovering alternative conformations absent from its training set (Schafer and Porter 2025). Furthermore, generalization beyond the tasks for which these models were originally designed remains limited. While representations learned by models such as ESM and AlphaFold are widely recognized as useful for predicting downstream properties (e.g., binding affinity and developability) through zero-shot or few-shot learning, their success in these tasks remains limited. Indeed, sequence-to-function benchmarks expose sensitivity to unseen substitutions, mutation positions, and protein scaffolds (Didi et al. 2026), while predicting improved function beyond the fitness range observed during training remains difficult across multiple datasets and models (Gelman et al. 2025).

\- Steerability: The protein design community has made significant efforts to make protein generation steerable through bespoke conditioning mechanisms for many molecular contexts or structural constraints, such as those used in RFdiffusion3 (Butcher, Krishna, et al. 2026) and Proteina (Geffner et al. 2025), or through test-time conditioning, as demonstrated by Chroma (Ingraham et al. 2023). However, these conditioning approaches still have substantial limitations and can compromise generative fidelity. Natural language offers the most intuitive and informative way to incorporate relevant conditions: molecular contexts, including binding interfaces, binder shapes, and any conditioning information expressed in terms of molecular structures and shapes (DNA, RNA, and small molecules), post-translational modifications (PTMs) such as accessibility-altering glycans near a proposed interface (Adams et al. 2025; Greisen et al. 2023); experimental conditions; prior scientific findings; and expert knowledge within and across scientific fields.

Motivated by the bitter lesson (Sutton 2019) and the potential for new capabilities to emerge through scaling and reasoning, we pursued the central question of whether a single general-purpose LLM can acquire protein modeling capabilities without relying on specialized models, and what advantages such unification might offer. We use “intrinsic protein capabilities” to describe an LLM’s ability to analyze and design proteins using only basic coding tools, without access to pretrained specialized models (Figure 1). This was our standard evaluation setting for GPT in the benchmarks in Sections 2–4. Where indicated, we used specialized models to score or filter GPT’s outputs after submission. This paradigm could thus address the two challenges outlined above: the limited capabilities of specialized models and their limited steerability.

Here we show that models in the GPT-6 family have intrinsic protein design capabilities that allow them to overcome several limitations of specialized models. They combine extensive biological knowledge with strong reasoning skills in mathematics, coding (OpenAI 2026), and physics (Craig 2026). They achieve state-of-the-art performance across a wide range of protein design tasks and generalize to problems that require more than recall.

Natural-language instructions can incorporate biological context and experimental constraints. For example, an LLM could query UniProt (UniProt Consortium 2025) for post-translational modification (PTM) annotations and supporting evidence, assess their relevance to the target's biological context and proposed binding interface, and use this information to refine hotspot selection or candidate designs.

## Main Results

Across the studies below, GPT-6.x (GPT-6, GPT-6.2 and more advanced internal models) often approached or exceeded specialized models' performance, whereas GPT-5.6 often lagged far behind. Figure 2 summarizes performance across tasks. Sections 2–5 describe each task and its results. Section 6 illustrates how the models combine biological knowledge with custom code to propose, evaluate, and iteratively refine candidate structures and sequences. Section 8 provides the evaluation settings, scoring criteria, and procedures for selecting designs for experimental testing.

Protein structure design: These tasks include de novo minibinder design against diverse molecular targets, including proteins, small molecules, DNA, and RNA, where models generate binder structures conditioned on target structures. Such capabilities have important applications in drug design. Other tasks include motif scaffolding, which supports the design of functional proteins such as enzymes and binders by constructing protein scaffolds around predefined structural motifs, and fold-conditioned protein generation based on CATH classifications. Across these tasks, we demonstrate that GPT-6.x can achieve performance comparable to specialized models such as RFdiffusion, RFdiffusion3, and Proteina.

Protein sequence design (i.e., inverse folding): These tasks involve designing protein and antibody sequences compatible with given backbone structures. Inverse folding is widely used to generate sequence-diverse protein variants, providing a foundation for functional optimization such as protease (Krasnow et al. 2026), membrane proteins (Goverde et al. 2024), affinity maturation in antibody design (Shanker et al. 2024). We demonstrate that GPT-6.x can match the performance of specialized models such as ProteinMPNN (Dauparas et al. 2022) and AbMPNN (Dreyer et al. 2023).

![](images/879b2369df3a0d87e34fdc4d19f0775e687f0f33d3b803d3432b341eef987821.webp)  
Figure 1.  
Conceptual comparison of two approaches to protein modeling and design. (a) In a workflow-orchestration approach, an LLM interprets a protein task, calls specialized protein models, inspects their outputs, and iterates on the workflow. The specialized-model box represents tools for generating structures, assigning sequences, and predicting protein conformations. (b) An LLM with intrinsic protein capabilities uses its own reasoning and coding to produce protein outputs, with natural-language instructions steering the task. Here, intrinsic capability refers to candidate generation and analysis without calling pretrained specialized protein models.

Structure prediction: Structure prediction is a fundamental task in structural biology and drug design. It includes predicting the three-dimensional structure of a protein monomer from its amino acid sequence. State-of-the-art models such as AlphaFold 3 (Abramson et al. 2024) can also predict the structures of complexes involving multiple protein chains, DNA, RNA, and small molecules. In this work, to characterize performance in more detail, we evaluated four tasks separately (monomer backbone prediction, protein–protein docking, protein–ligand docking, and side-chain packing). While GPT-6.x still substantially trails state-of-the-art specialized models in global monomer structure prediction, it achieves strong performance in docking and side-chain packing, comparable to specialized models such as DiffDock (Corso et al. 2023, 2024) and FlowPacker (Lee and Kim 2025). Furthermore, in local structure prediction tasks, such as antibody CDR loop prediction, GPT-6.x approaches the performance of state-of-the-art specialized models.

Variant effect prediction: These tasks involve ranking protein variants relative to a wild-type sequence according to their functional properties, a central problem in protein engineering such as binding, pathogenicity, and regulatory activity. We benchmark GPT-6.x across diverse experimental assays measuring properties such as thermostability, binding and expression. GPT-6.x demonstrates strong intrinsic capabilities, achieving competitive performance against state-of-the-art zero-shot baselines using ESM2 (Lin et al. 2023).

## Wet-Lab Validation

We tested a pre-release version of GPT-6.2 at two stages of minibinder design. In one campaign, GPT generated backbones and SolubleMPNN (Goverde et al. 2024) designed the sequences (Section 2.5). In another, GPT designed sequences from supplied backbones, yielding 123 screening hits across five targets (Section 3.3.1). Antibody screens also yielded hits when GPT designed loops without the parental loop sequences and when it redesigned supplied sequences (Sections 3.3.2–3.3.3). All campaigns used specialized structure prediction models to select candidates for testing (Section 8.3).

## 2 Capability Analysis: Protein Structure Design

Designing a protein to bind a specified site requires determining both its fold and its pose relative to the target. Specialized models such as RFdiffusion (Watson et al. 2023) and BoltzGen (Stark et al. 2025) address this problem by generating protein structures that satisfy specified geometric constraints. We asked whether GPT could generate the backbone coordinates itself, given structural data and a description of the design task in natural language. In our computational evaluations, models in the GPT-6 family matched the performance of specialized models on minibinder design for both protein and non-protein targets, motif scaffolding, and CATH-conditioned design.

### 2.1 De Novo Minibinder Design Against Protein Targets

Dataset and Settings. The task is to generate binder–target complex backbones given the structures of the protein targets. We used a set of commonly studied targets from prior binder design studies. By default, we included binding hotspot residues in the prompt to specify the desired binding interface. We evaluated GPT in the standard setting. The model further did not have access to the internet. We used RFdiffusion as a specialized baseline. We set binder lengths to 80–120 residues.

Evaluation. We counted a backbone as successful if at least one refold reproduced both the binder fold and its placement on the target and met the interface confidence threshold (Section 8.2).

#### 2.1.1 Results

Our internal models generally achieve higher in silico success rates than RFdiffusion across the evaluated targets (Figure 3). These results suggest that GPT can intrinsically generate structurally plausible protein binders. We showcase several computationally successful binder designs in Figure 3 and further validate these capabilities through wet-lab experiments in Section 2.5.

A  
![](images/fig-7fa613cbb3a85c9d7b4b437cffdf541a82ec57f435fa33df2c3ea38baeb7aaaa.webp)

Figure 2. Performance across biological tasks. A compares performance at the highest evaluated budgets; B–T show how performance changes with mean generated completion tokens. The horizontal axis is $\log_{2}(\text{mean tokens})$, so one unit denotes twice as many tokens. Colors identify models and the bars identify task categories. Dashed horizontal lines mark specialized-model references. Gray distributions show specialist performance. Higher values indicate better performance within each task. Details in Appendix A.

![](images/fig-e4a360fe4e592c6cea97793250181388fcfca54a8f1405672ccbc463d71b239e.webp)

Lowest target-aligned binder Cα RMSD among the eight previously shown examples per target. Computed designs and predicted refolds; these structures are not experimental measurements.

Figure 3. Minibinder design in silico. (A) Success rates by target at each model's highest evaluated budget. (B) Mean selected global ipTM; error bars show $\pm1$ standard error. For each submitted backbone, eight SolubleMPNN sequence redesigns were refolded with ESMFold2 (Candido et al. 2026), and one was selected using a composite of global ipTM, complex pTM and binder-only backbone self-consistency (RMSD). Bars average the selected candidates' raw global ipTM across included trials pooled over eight targets. Colors identify the same models in A and B. (C) One internal-model design per target. Submitted backbones are overlaid with computationally predicted refolds.

#### 2.1.2 Precise Control Over Binder Structures for Programmable Structure Design

In computational evaluations, binders designed by our models consistently contacted the specified target hotspots. Prompts could also specify which target residues to bury or request a $\beta$ -sheet interface. We tested control over the binder fold itself.

We requested a structural class (mainly $\alpha$, mainly $\beta$ or $\alpha/\beta$ ) or an exact count of three to eight α-helices or β-strands. Among designs that met the computational success criteria in Section 8.2, 100% matched the requested constraint. Representative qualifying designs are shown in Figure 4.

![](images/1a4c59153cb8235485968a8a3a2027261e6dd8621039b60be192f7cce691fbb3.webp)  
Figure 4. Representative refolded binders for PD-L1, PD-1, and TrkA are shown across three fold instructions and the highest qualifying helix and $\beta$ -strand counts. Helices are orange, $\beta$ -strands are blue, and targets are light gray. Each panel shows selected ipTM and target-aligned binder C $\alpha$ RMSD; the displayed helix and strand counts match the requested counts.

### 2.2 De Novo Minibinder Design Against Small-Molecule, RNA, and DNA Targets

Dataset and Settings. The task is to generate protein binder backbones targeting non-protein molecules, including RNA, DNA, and small molecules. We selected representative targets from previous studies, including RFdiffusion3 (Butcher, Krishna, et al. 2026) and BoltzDesign (Cho et al. 2025), covering small molecules, DNA, and RNA. We provided all-atom structures for nucleic acid targets, and SMILES only for small-molecule targets. As in Section 2.1, GPT had no access to the internet. As a representative specialized generative model, we compared GPT against RFdiffusion3.

Evaluations. We assessed the selected refold for each backbone using global ipTM and a measure of pose accuracy specific to the target type (Section 8.2).

#### 2.2.1 Results

Our internal models match the performance of RFdiffusion3 across the evaluated non-protein targets (Figure 5). Although in silico success rates have improved considerably in our latest internal models, there is room for improvement. Figure 5 shows several computationally successful designs, illustrating GPT's promising intrinsic ability to design protein binders for diverse molecular

![](images/fig-b3bc0d02e1bc42e12606d54bb174c5ca06dac1b8b4d7c4d100db162c40407a88.webp)

Figure 5. De novo minibinder design against small-molecule, RNA, and DNA targets. (A) In silico success rates across eight target settings for GPT models and RFdiffusion3. (B) Mean global ipTM versus $\log_{2}$ (mean completion tokens), with error bars showing $\pm1$ standard error and the dashed line marking the RFdiffusion3 mean. (C) Representative computationally successful designs, with submitted structures (cyan) overlaid with ESMFold2-predicted refolds (magenta); labels report ipTM and modality-specific RMSD.

modalities.

### 2.3 Topology-Conditioned Backbone Generation

Dataset and Settings. We task the models with generating protein backbone structures conditioned on a CATH classification code and protein length. CATH is a hierarchical classification system for protein domains: Class (C), which describes the overall secondary-structure composition (e.g., mainly $\alpha$ -helical or $\beta$ -sheet); Architecture (A), which describes the overall spatial arrangement of secondary structures; Topology (T), which describes the connectivity and arrangement of secondary-structure elements; and Homologous Superfamily (H), which groups domains inferred to share a common evolutionary ancestor (Orengo et al. 1997). We sampled the requested chain length at random and compared our models with Proteina (Geffner et al. 2025).

Evaluations. We evaluated the generated structures along two complementary dimensions: structural plausibility and agreement with the requested CATH classification. First, we assessed structural plausibility by measuring self-consistency RMSD (scRMSD) after direct backbone alignment (Section 8.2), following Campbell et al. (2024) and Watson et al. (2023). Second, we measured CATH classification agreement, which evaluates whether the generated structures match the requested structural classification at the class (C), architecture (A), and topology (T) levels. We excluded the homologous superfamily (H) level, as it may not be reliably inferred from backbone structures alone (Orengo et al. 1997). We used Merizo (Lau et al. 2023) to identify structural domains in the refolded proteins. Finally, we defined the success rate as the fraction of generated structures with an scRMSD below 2.0 Å for which Merizo-Search (Kandathil et al. 2025) identified the correct CATH topology in the refolded backbone.

#### 2.3.1 Results

At the highest setting tested, predicted refolds often closely reproduced the backbones generated by our internal model (median scRMSD 1.65 Å, Figure 6B). Some of these refolds matched the requested CATH class and architecture but differed in topology. In 18.9% of designs, at least one refold matched the requested topology and had an scRMSD below 2 Å, compared with 17.1% for Proteina (Figure 6C).

#### 2.3.2 Predicting CATH Classifications from Backbone Coordinates

While the previous results demonstrate that GPT models are not yet perfect at generating structures conditioned on CATH classifications, a natural question is whether they can solve the reverse task: predicting the CATH classification of a given protein backbone structure. This reverse task is particularly interesting because it tests whether models can recognize and reason about global protein structural features. It also provides a way to assess whether models can serve as structural verifiers for topology-conditioned backbone generation.

Dataset and Settings. We evaluated the reverse task by providing protein backbone coordinates and asking models to predict the corresponding CATH classifications using protein structures from RCSB PDB (Berman et al. 2000).

Evaluations. We evaluated prediction accuracy across the CATH hierarchy, primarily focusing on four levels: class, architecture, topology and superfamily. We defined a hierarchical agreement score as follows:

![](images/fig-4fc441020ec5604e1ab1ce0f2e6b130df71d124f2962dc4b5726c9aa09246dd6.webp)

D Topology-matched backbone examples

![](images/fig-a215e366f3c548c483b047fb86364b7841d21db3fbc64cedff94c7d15db609a0.webp)

Figure 6. Topology-conditioned backbone generation: (A, B) topology success and median backbone self-consistency RMSD versus $\log_{2}(\text{mean completion tokens})$, and (C) success rate at the highest evaluated settings, with Proteina as a reference. Success requires the requested CATH topology and RMSD < 2 Å for the same candidate among up to eight refolds. (D) Submitted backbones (cyan) and predicted refolds (magenta) are overlaid for topology-matched examples.

• 1: Correct homologous superfamily (H-level agreement).

• 3/4: Correct topology (T-level agreement), but incorrect superfamily.

• 2/4: Correct architecture (A-level agreement), but incorrect topology.

• 1/4: Correct class (C-level agreement), but incorrect architecture.

• 0: Incorrect class.

Note that H-level agreement may be difficult to establish from backbone structures alone, as homologous superfamily assignment often requires additional sequence or evolutionary information.

Results.

Interestingly, as shown in Figure 7, while earlier models struggled substantially with this task, recent models demonstrate much stronger capabilities in recognizing structural classifications directly from backbone coordinates. In particular, recent models can predict not only broad structural classes and architectures but also, in some cases, the more fine-grained topology of protein domains like homologous superfamily. These findings suggest that recent models have developed a meaningful understanding of global structural organization in proteins, even though translating this understanding into accurate coordinate generation remains challenging.

### 2.4 Motif Scaffolding

Dataset and Settings. The task is to generate protein scaffold backbones around predefined structural motifs while preserving the geometry of those motifs. Motif scaffolding is important in enzyme design, where catalytic residues must be positioned precisely in three-dimensional space, and in binder design, where specific binding motifs must be maintained within a stable protein scaffold (Watson et al. 2023).

We used MotifBench (Zheng et al. 2025), a benchmark for evaluating motif-scaffolding methods, to define the structural motifs and evaluate generated scaffolds. Depending on the task, motifs may be specified using backbone coordinates alone or include all-atom coordinates, including side chains. The models were tasked with generating the remaining scaffold backbone while preserving the specified motif geometry.

We compared GPT with RFdiffusion (Watson et al. 2023).

Evaluations. A scaffold passed if at least one of its eight refolds met both the motif RMSD and scaffold self-consistency RMSD (scRMSD) cutoffs (Section 8.2).

#### 2.4.1 Results

The internal model achieved a higher pooled success rate than RFdiffusion across evaluable scaffolds (43.7%, 296/677, versus 27.8%, 790/2,845). Its success rate was higher on 19 of 30 motifs, lower on eight and tied on three (Figure 8).

A Input backbone and scoring  
![](images/2f1dc6ecc7b3a7f5481747ab5a3abbcafa1a6c8729b047b7cb3f954442be138a.webp)

B Hierarchical reward  
![](images/2038dddd3f3ece8d1f08b435c5d02610d1058e303bfbd71ab25f09f1653a9964.webp)

<table><tr><td></td><td>C</td><td>A</td><td>T</td><td>H</td><td></td></tr><tr><td>Reference</td><td>3</td><td>30</td><td>1240</td><td>10</td><td>Reward</td></tr><tr><td>GPT 5.6</td><td>3</td><td>40</td><td>1490</td><td>10</td><td>0.25</td></tr><tr><td>GPT 6</td><td>3</td><td>30</td><td>1330</td><td>30</td><td>0.50</td></tr><tr><td>GPT 6.2</td><td>3</td><td>30</td><td>1240</td><td>20</td><td>0.75</td></tr><tr><td>Internal models</td><td>3</td><td>30</td><td>1240</td><td>10</td><td>1.00</td></tr></table>

C Accuracy by CATH level  
![](images/f3779e64ded6f9c15b28cbcd42ea70d3a883c902bbc1b381315d3f7b29a79244.webp)  
Figure 7. Protein backbone classification across the CATH hierarchy. (A) A selected example (2RAV A02; Lu et al. 2008) illustrates CATH assignments from backbone coordinates. Colored cells mark the correct prefix. The score increases by $\frac{1}{4}$ for each consecutive correct level from class (C) through architecture (A), topology (T), and homologous superfamily (H). Orange and blue show helices and strands. (B) Mean hierarchical reward versus $\log_{2}(\text{mean completion tokens})$, with error bars showing $\pm1$ standard error across 399–400 domains. (C) Cumulative accuracy on the same domains at each model's highest evaluated setting; settings are not compute matched. C/A/T/H accuracies (%) are GPT-5.6: 84.25, 48.75, 9.75, 7.00; GPT-6: 83.75, 54.75, 25.25, 20.00; GPT-6.2: 85.50, 66.75, 42.75, 37.00; Internal models: 91.75, 81.50, 67.00, 60.00.

### 2.5 Wet-Lab Studies

We tested backbone designs for five protein targets.

\- Backbone design: Given the target structures, we used a pre-release version of GPT-6.2 to design candidate backbones for target-binder complexes, following the procedure described in Section 2.1.

\- Sequence design: We used SolubleMPNN (Goverde et al. 2024) to generate eight candidate binder sequences for each backbone.

\- We selected designs within each target for experimental testing (Section 8.3).

![](images/03f4091953dcf93ba1635bb454827f93e9afe6e7182381cab672c2fe38fb4fad.webp)

**D Per-motif success and selected structures**

![](images/fig-cd6b53c0a285052f52909ff79ed67fd4b9295c8b8fda9c93d8d440b92999a967.webp)

Figure 8. Motif scaffolding on MotifBench. (A–C) Overall success, motif RMSD, and scaffold self-consistency RMSD (scRMSD) compare GPT models with RFdiffusion; success requires motif RMSD < 1.5 Å and scRMSD < 2 Å. (D) Per-motif success rates and selected structures are shown with submitted scaffolds in teal, predicted refolds in magenta, and supplied motifs in orange; five cases show only the reference motif because no selected design qualified.

D IL-17A · L10\_001

$K_{D} = 55.7 \mathrm{~nM}$

**Experimentally tested minibinder designs**

![](images/fig-cc21f28f5a7c2a1b0333f9e3a3d0cecb4b3dff52c360a6d678aa80703c12c24d.webp)

Figure 9. Experimentally tested minibinder designs. Submitted binder backbones (teal) and targets (light gray) are shown for (A) PD-L1 L2\_038, (B) IL-7Rα L2\_005, (C) VEGF-A L10\_041, and (D) IL-17A L10\_001. Solid lines show measured BLI responses and dashed lines show fitted curves at the indicated concentrations, with reported KD values of 1 μM, 60.3 nM, 55.7 nM, and 1.21 nM, respectively.

**Wet-Lab Results:**

In the 1 $\mu$ M biolayer interferometry (BLI) screen, the hit rates were 5/92 (5.4%) for PD-L1, 3/93 (3.2%) for IL-7R $\alpha$, 1/46 (2.2%) for TrkA, 8/46 (17.4%) for VEGF-A, and 18/45 (40.0%) for IL-17A. Follow-up measurements using multi-concentration BLI yielded a dissociation constant of 1.21 nM for the IL-17A binder shown in Figure 9. For details on the experimental procedures, see Appendix B.

## 3 Capability Analysis: Protein Sequence Design

We start by analyzing inverse folding capabilities. Inverse folding models have been widely used to generate functional protein variants in protein design, including affinity maturation in antibody design (Shanker et al. 2024). Surprisingly, GPT-6.2 and our internal models demonstrate strong inverse folding capabilities, matching state-of-the-art specialized models on our benchmarks.

### 3.1 Protein Inverse Folding

Dataset and Settings. The task here is to generate protein sequences given backbone coordinates (N, CA, C, O). We evaluated GPT-5.6, GPT-6, GPT-6.2, and our internal models in the standard setting. We compared our models against a state-of-the-art specialized model, ProteinMPNN (Dauparas et al. 2022).

We used subsets of two datasets: RCSB PDB (Berman et al. 2000), which provides experimentally determined backbone structures, and AFDB (Varadi et al. 2022), which provides AlphaFold-predicted backbone structures. Note that RCSB PDB includes both monomeric and multimeric protein structures.

Evaluations. We measured native sequence recovery and structural self-consistency after refolding. We report TM-score (Zhang and Skolnick 2004) and the fraction of evaluable targets for which every required chain had a backbone RMSD below 2 Å (Section 8.2).

#### 3.1.1 Results

GPT-6.2 and our internal models achieve strong sequence recovery rates on both RCSB PDB and AFDB, generally outperforming ProteinMPNN (Figure 10A–B). Their self-consistent TM-scores and success rates are comparable to those of ProteinMPNN. The combination of slightly worse self-consistency and high recovery rate suggests potential bias due to memorization rather than generating truly compatible sequences (Figure 10C–D).

We make a few observations regarding memorization on this task. First, many RCSB data points have sequence recovery rates close to 1.0, suggesting memorization. However, this memorization is not shallow, as the models still need to interpret input backbone structures to recover the original sequences by reasoning over backbone structures, motifs, and physical principles—a highly nontrivial task even for expert structural biologists. Consistent with this difficulty, GPT-5.6 exhibits relatively low recovery rates.

We further hypothesize that the higher sequence recovery rates in AFDB are due to our internal model's ability to infer residue identities from geometric patterns introduced during structural relaxation. AFDB contains predicted structures from AlphaFold, followed by a relaxation step. Analysis of model reasoning traces suggests that this model consistently recognized relaxation artifacts to recover nearly 95–100% of the original sequences.

The extent to which our models can generalize beyond memorized structures must ultimately be addressed by evaluating them on unseen, non-public structures that have low structural similarity to known proteins. Nevertheless, we highlight four characteristic behaviors that suggest the models have developed a meaningful understanding of protein structures: (1) the models do not

**Protein inverse folding**

![](images/fig-c5eacc09698aa10876fdb5c888f37adcef98251246a905fa3defc05bd9ae75d7.webp)

Figure 10. Protein inverse folding on experimentally determined RCSB PDB backbones (A, C, E) and AlphaFold-predicted backbones from the AlphaFold Database (AFDB; B, D, F). The PDB cohort includes monomers and multimers. A, B: Native sequence recovery. C, D: Refolded $\mathrm{C}\alpha$ TM-score. Curves show means; error bars denote $\pm 1$ standard error. The horizontal axis in A-D is $\log_2$ (mean completion-token count). Gray profiles and dashed lines show ProteinMPNN distributions and means: 0.506 (A), 0.425 (B), 0.910 (C), and 0.728 (D). E, F: Success rates at each language model's highest evaluated setting; baseline bars show ProteinMPNN.

simply memorize 3D coordinates, (2) they respond appropriately to biologically meaningful molecular contexts, (3) they perform well on non-publicly available synthetic structures, and (4) they demonstrate strong protein redesign capabilities. In this section, we focus on points (1), (2), and (4), while the remaining points are addressed in Section 3.3.

#### 3.1.2 GPT Models Understand SE(3) Transformations

Models with meaningful understanding of protein structures should produce predictions invariant to SE(3) transformations (rotations and translations of the input coordinates). Indeed, we observe that sequence recovery rates remain nearly unchanged after SE(3) transformations (Figure 11).

![](images/fig-462ab39f65988165572cf30d8f5b36a7e826ab101a4a46ab294a043c0d5c0e72.webp)

GPT 6.2 Bars: mean ± SE, n = 252 paired assemblies.  
Scatter: n = 251 pairs with valid answers; one invalid-answer pair excluded.

Figure 11. Inverse-folding sequence recovery under rigid-body transformations of the input coordinates. (A) GPT-6.2 shows similar mean recovery with and without SE(3) rotations and translations (75.9% versus 74.7%; mean ± standard error, 252 paired assemblies). (B) Recovery rates for the 251 pairs with valid answers are strongly correlated (Pearson r = 0.957); the dashed line indicates equal recovery.

Furthermore, the Pearson correlation between recovery rates before and after transformation is very high across a subset of evaluated samples. These results suggest that the models are not simply memorizing absolute 3D coordinates, but instead can reason about the 3D geometry of proteins.

Importantly, unlike specialized neural-network architectures such as ProteinMPNN, where SE(3) invariance is explicitly built into the architecture (Dauparas et al. 2022), our models naturally exhibit this behavior through reasoning, without requiring explicit architectural constraints.

#### 3.1.3 Models Take Molecular Contexts Into Account

When performing inverse folding, GPT models can incorporate diverse molecular contexts, including ligands, DNA, RNA, and other proteins, similar to LigandMPNN (Dauparas et al. 2025). To investigate this capability, we conducted experiments in two settings: protein–protein complexes (heterodimers) and protein–ligand complexes. In each setting, we compared two conditions: with molecular context, where the model receives the target protein backbone along with interacting proteins or ligands, and without molecular context, where only the target protein backbone is provided.

Providing the binding partner increased mean interface sequence recovery from 75.7% to 80.6% for protein partners and from 68.7% to 76.0% across small molecules, DNA, and RNA combined (Figure 12). The latter finding is consistent with the higher recovery reported for LigandMPNN than for ProteinMPNN at small-molecule and nucleic-acid binding sites (Dauparas et al. 2025).

![](images/27e2083ff042ccb7f9416ac5922c79e05f946376eb4e8d052b1e1d681c32ced0.webp)  
C Mean recovery

![](images/fig-678aa2e8b2b847f3203cfe2961ae46eecda126b84bbaa587e44b5c45fbdca233.webp)

Ligand includes small molecules, DNA and RNA. Means weight each chain or matched group equally.  
Figure 12. Interface sequence recovery with and without molecular context. Paired results are shown for protein partners (A; 183 chains from 93 complexes) and small molecules, DNA, or RNA (B; 455 matched groups), with dashed diagonals indicating equal recovery. (C) Mean recovery increases from 75.7% to 80.6% for protein interfaces and from 68.7% to 76.0% for the combined ligand, DNA, and RNA set; each chain or matched group is weighted equally.

#### 3.1.4 GPT Can Redesign Sequences

To further investigate generalization beyond memorization in intrinsic inverse folding, we provided our models with paired backbone structure and wild-type sequences from RCSB PDB and requested redesigned sequences that remain compatible with the given structure while satisfying mutation ranges (25–45%, 45–55%, 55–65%, 65–75%, and 75–85%). For evaluation, we again used ESMFold2 to compute self-consistency RMSD, following the procedure described in Section 3.1. This metric can be nonzero even for the unmodified wild-type sequence because the Cα coordinates predicted by ESMFold2 can differ from those of the experimental backbone after alignment.

When asked to change 75–85% of residues, the models changed 75.00–75.65%, with a median self-consistency Cα RMSD of 1.89 Å across all 76 scored designs in this range (Figure 13).

![](images/acebc9193fc9a52564313770c55d6ac52483b4d863a5ca2447c503beb11ec6c0.webp)  
Figure 13. Structural self-consistency after sequence redesign at prescribed mutation rates. All 236 scored GPT designs on 70 backbones are compared with three random variants per design, matching its original sequence and actual substitution count. Mutation positions and alternative residues were sampled uniformly. Controls for the original sequences compare ESMFold2 predictions of the unmodified PDB sequences with the experimental backbones. Cα RMSD compares the aligned ESMFold2 prediction with the supplied backbone (log scale). Boxes show medians and quartiles, whiskers mark the 5th and 95th percentiles, and dots show more extreme values. Success requires RMSD < 2 Å (dashed line).

We compared all 236 scored GPT designs on 70 backbones with three random variants of the corresponding input sequence per design. Each variant matched the design's actual substitution count, with positions sampled uniformly without replacement and replacement residues sampled uniformly from the other 19 amino acids. The median RMSD for the unmodified input sequences was 0.69 Å across all 70 backbones. GPT designs had lower median RMSD than matched random variants in all five ranges. In the 75–85% range, the medians were 1.89 Å for GPT designs and 19.97 Å for random variants. RMSD was below 2 Å for 39 of 76 GPT designs and none of the 228 random variants.

**Simple recall of training examples is unlikely to explain this performance.**

This task highlights the flexibility of inverse folding with models that understand natural language. Performing this task with conventional MPNN-based methods is less straightforward, as it requires an additional strategy for determining which residue positions to mutate while satisfying the prescribed mutation rate. In contrast, our models can directly interpret these constraints and reason about which residues to mutate and which to preserve to maintain structural compatibility.

### 3.2 Antibody Inverse Folding

Dataset and Settings. The task is to generate CDR sequences given CDR backbone coordinates, framework backbone coordinates, and framework sequences. We used a dataset derived from SAbDab (originally sourced from PDB; Dunbar et al. 2014). We compared our models against AbMPNN (Dreyer et al. 2023), a representative specialized model for antibody inverse folding.

Evaluations. We measured CDR sequence recovery and structural self-consistency. Success required a mean RMSD below 2 Å across the applicable CDRs of each antibody (Section 8.2).

#### 3.2.1 Results

GPT-6.2 and our internal models achieve higher sequence recovery than AbMPNN (Figure 14B) with comparable mean self-consistency RMSD and success rates, mirroring the results for general proteins (Section 3.1). This pattern holds across CDRs, including HCDR3, the most structurally diverse antibody CDR (Tsuchiya and Mizuguchi 2016).

### 3.3 Wet-Lab Studies

We tested minibinder inverse folding, antibody inverse folding, and therapeutic antibody redesign. Section 8.3 describes how we selected designs for testing.

#### 3.3.1 Minibinder Inverse Folding

Methods. We asked a pre-release version of GPT-6.2 to design sequences for experimentally confirmed minibinders from nonpublic target–binder backbones, withholding the parental binder sequences. For PD-L1 and IL-7Rα, we used backbones generated by pre-release GPT-6.2 (Section 2.5). For PD-1, VEGF-A, and MDM2, we used ESMFold2 to predict complex structures from binders previously identified by Onava.

Across the nine binder families that yielded experimental hits, ESMFold2 success rates ranged from 1.1% to 79.3% of evaluable designs (Figure 15). Many designs achieved high ipSAE scores while retaining half or fewer of the parental residues.

Sequence diversity varied even among families with similar success rates. Both MDM2 families had ESMFold2 success rates above 70%, yet passing sequences differed from one another at an average of 40% of positions in one family and only 4% in the other. The less diverse family also had higher median parental sequence recovery (91% versus 55%). By comparison, mean pairwise differences ranged from 43% to 48% across the three VEGF-A families.

**Wet-Lab Results**

Screening yielded 123 hits across five targets. With GPT-generated backbones, hit rates were 10.1% for PD-L1 (9/89) and 27.8% for IL-7Rα (5/18). With ESMFold2-predicted backbones, hit rates were 13.6% for PD-1 (8/59), 61.9% for VEGF-A (26/42), and 85.2% for MDM2 (75/88).

Some designs bound more tightly than their parents. For example, one VEGF-A design had a fitted

A Mean-CDR success  
![](images/d4bd5f48ede690cb6e20897bae438920e7d1d93bc6a630efec648f965e4b1600.webp)

B Aggregate CDR recovery ↑  
![](images/832b9682c2789fc0250f03bbeded7afd829894f06f77bfcae0ef99feb4631d51.webp)

C Per-CDR RMSD ↓  
![](images/8289e04cdaf37e8546450e4e80c4fe640000b6a8a4088ee693c6a9db05fe4fec.webp)

D Per-CDR recovery ↑  
![](images/ce857d9047994c9ef81211f83c28ef4fe9c1727a47adca594ee4595b431e07a1.webp)  
Figure 14. Antibody inverse folding using structures from SAbDab. (A) Success requires mean self-consistency RMSD across applicable CDRs < 2 Å for each antibody, excluding incomplete tasks; (B) aggregate sequence recovery and (C, D) per-CDR RMSD and recovery are compared with AbMPNN. Recovery points show means ± standard error, RMSD points show medians with 95% confidence intervals, and gray densities and dashed lines summarize the AbMPNN baseline.

$K_{D}$ of 0.21 nM, compared with 3.13 nM for its parent in the same replicate (Figure 16). Of the 123 screening hits, 38 shared only 30–50% sequence identity with their parental binders (Figure 17). These hits spanned four of the five targets and both backbone sources.

D IL-7Rα · 015  
C PD-L1 · 038  
A  
![](images/d847c3f5c27440b2e03964eebd5ea3389f92bb32dd19e711ac1d0748b5fec056.webp)

B  
![](images/89ba8bfd248fade2b3e6fc39f6cf74c1a827e7eaaf2be25685e8ef1c7a03a64b.webp)  
Pairwise sequence distance (%)

![](images/fig-bcb1f4c8c50df47ac7ffae7cc6cd48d6d4b4dc8b084435f3a9f05621f6c8aa91.webp)

E PD-1 · 057  
![](images/fig-b6d148751d14777d82ba6f2f661f9e15b4bdc810d556ed9c76fca3f1a68759f4.webp)

Similarity to parent sequence (%)  
Figure 15. In silico success and sequence diversity across nine minibinder families. (A) ESMFold2 success rates among 5,439 evaluable designs. (B) Mean pairwise sequence distance among passing designs. (C–K) ipSAE (Dunbrack 2025) versus similarity to the parent sequence (percent positional amino-acid identity) for 782 passing designs; each point represents one record, including repeated sequences, and overlapping points are retained. Marginal boxes show medians and interquartile ranges; whiskers span observed minima to maxima. PD-L1\_038 and IL-7Rα\_015 use backbones generated by pre-release GPT-6.2; others uses ESMFold2-predicted complexes.

Parental binders · 1 μM single concentration

Inverse folding designs · dose response

**Binding Affinity: Native Inverse Folding Designs**

**VEGF-A**

![](images/fig-d1398762f9cda4983fe2f26fa6d3f74d872e8a18b60adc538cb168e8b794abf1.webp)

Figure 16. BLI measurements for representative inverse folding designs against VEGF-A and MDM2, shown above their parental binders. Colors indicate antigen concentration, solid lines show measured responses, and dashed lines show fitted curves, with KD values labeled.

#### 3.3.2 Inverse Folding Capabilities in Antibody Design

We used nonpublic backbones predicted for complexes of IL-4Rα with VHHs previously identified by Onava (Appendix C).

\- Sequence generation. For each reference antibody–antigen complex, GPT-6.2 designed sequences for all three HCDRs using the antigen sequence and the antibody framework structure and sequence. Parental HCDR sequences were withheld.

![](images/36ad14bf5be4e5763628f6d50089d6c8d9fd79ba1e23ad1585513f9163fc1807.webp)  
Figure 17. Parental sequence recovery across nine binder families, shown in bins spanning 5 percentage points for all 233 designs sent for testing (gray) and 123 binder calls (teal). Recovery is the percentage of residues matching the parental sequence; dashed and dotted lines mark the respective medians. Four sent designs lack reported results; binder calls include atypical screening hits.

• We selected candidates for testing as described in Section 8.3.

Across seven parental VHH groups, 9,902 designs passed the ESMFold2 screen. Many had high ipSAE scores despite low sequence identity to the parental CDRs (Figure 18).

**Wet-Lab Results**

Of the 184 VHH designs submitted for testing, 182 had a reported result in the single-dose screen. Of these, 128 (70.3%) screened positive for IL-4Rα binding. We retested six screening hits by dose–response biolayer interferometry; six confirmed binders are shown in Figure 19. Two variants of the same parental VHH, VHH 054 and VHH 150, each differed from the parent at 17 of 25 CDR positions. Both retained IL-4Rα binding, with apparent $K_{D}$ values ranging from 10.3 to 21.8 nM across the two variants and two replicates.

Similarity to parent CDR sequence (%)  
![](images/fig-d1248efd46c2a3078c6c382b66f56bd596a4c67d1e8a3b79418f3a2e52a4a9ae.webp)

Figure 18. In silico success and CDR sequence diversity across seven parental VHH groups. (A) Percentage of evaluable designs passing the ESMFold2 screen (ipSAE ≥ 0.5, self-consistency RMSD ≤ 2.0 Å for each CDR, and target-aligned binder RMSD ≤ 4.0 Å). (B) Mean pairwise CDR sequence distance among passing designs. (C–I) ipSAE versus parental CDR sequence recovery for the 9,902 passing designs. Counts indicate passing designs per group; marginal boxplots summarize the distributions. Recovery is the percentage of CDR residues matching the parent.

Binders Generated by GPT  
![](images/ace12e1c5a5db07c9a101b240b46a76021e256202d2c86abc63882da7bde7dc3.webp)  
Figure 19. Biolayer interferometry sensorgrams for six confirmed IL-4Rα binders (top two rows) and three top parental VHHs with predicted complexes used for the campaign (bottom row). Colored lines, gray dashed fits, and $K_{D}$ values are from replicate 1. Upper panels use the updated protocol with shorter association and dissociation; columns are not matched parent-design pairs.

![](images/fig-e0bcd3fcd0c7f6af203dac0c8defa1b71258a0f39f68541e7ea0e038728cee91.webp)

D CDR3  
![](images/62785c139e33bf9557d75155abfca1711d6c4675dc56f071e06427329b938257.webp)  
Figure 20. Similarity to parent sequence for all 184 sent designs (gray fill) and 128 screening hits (teal outline), across combined CDRs and CDR1–3. Similarity is percent identity. Histograms use 5-percentage-point bins; outlines are offset right by 0.6 percentage points for visibility. Dashed and dotted lines mark unshifted medians.

Among the 128 IL-4Rα screening hits, median sequence identity to the parental VHH was 46.0% across the three CDRs combined and 52.9% in CDR3 (Figure 20). Appendix D.1 shows variation at each CDR position across the nine VHH families (Figure A3A–C).

#### 3.3.3 Redesigning Capabilities for Therapeutic Antibodies

We next evaluated antibody redesign in the lab, extending the in silico task in Section 3.1.4 to six therapeutic antibodies targeting PD-1 or PD-L1. We used reference complexes from two sources.

\- Experimental structures from the RCSB PDB. Pembrolizumab–PD-1 (5JXE; Na et al. 2017), tislelizumab–PD-1 (7CGW; Hong et al. 2021), serplulimab–PD-1 (7E9B; Issafras et al. 2021),

and avelumab–PD-L1 (5GRJ; Liu et al. 2017).

\- Predicted structures. We used folding models (ESMFold2) to generate seed backbones for finotonlimab–PD-1 and cosibelimab–PD-L1. Neither complex has an experimentally determined structure deposited in the PDB, so these cases required structure prediction followed by sequence redesign.

We used the same two-step procedure for experimental and predicted complexes.

\- Sequence generation. We supplied the reference complex and wild-type antibody and antigen sequences and asked the models to redesign all three HCDRs while maintaining compatibility with the parental backbone and retaining or improving binding. We targeted approximately 50% sequence identity in each loop and held all other scFv residues fixed.

\- Candidate selection. We used computational filtering and required substitutions at more than 40% of HCDR3 positions. (Section 8.3).

In the pure inverse folding task described in Section 3.2, the internal models readily recovered these antibodies' full wild-type sequences from their supplied backbones, consistent with our in silico results in Section 3.2.1.

The fraction of designs that passed the computational screen ranged from 0.14% for finotonlimab to 50.5% for tislelizumab (Figure 21). Despite this variation, median sequence identity to the parent across the three HCDRs combined was close to the requested 50% in all five families (51.7–52.0% among passing designs).

**Wet-Lab Results**

In the single-dose BLI screen, 179 of 272 designs from five parental antibody families screened positive for PD-1 or PD-L1 binding (65.8%). For PD-L1, 83 of 92 avelumab designs (90.2%) bound, and 48 of 92 cosibelimab designs (52.2%) bound. For PD-1, the hit rates were 90.3% for tislelizumab (28/31), 31.5% for serplulimab (17/54), and 100% for finotonlimab (3/3). These results show that the model can redesign antibody sequences with high hit rates. They also provide evidence against simple memorization as the sole explanation for the model's antibody inverse folding capabilities, as sequence redesign requires reasoning beyond memorization. Randomly substituting 50% of the residues in HCDRs is unlikely to preserve binding.

Finally, note representative BLI screening traces are provided in Appendix D.2 (Figure A4A–E). Position-level HCDR sequence variation for tislelizumab, serplulimab, finotonlimab, avelumab, and cosibelimab is provided in Appendix D.3 (Figure A5A–E).

## 4 Capability Analysis: Structure Prediction

Protein structure prediction is a fundamental task in biology and drug discovery. The GPT-6 model family still struggles with end-to-end structure prediction, including monomer folding, although performance has improved drastically across model generations. On several related tasks across protein–protein docking, protein–ligand docking, side-chain packing, and local structure prediction, our models achieve performance comparable to that of state-of-the-art specialized models.

![](images/df9062323ae5fb9067da4cb092aa00ac547d626840535932ca314a65449566b9.webp)  
C Density

![](images/e2fcd4701ccf99ffaedf9b242e5d3e1f51bd83cbf815f5c306e147349fc97789.webp)  
D

![](images/fig-6626074684cb4d45d91face83ff2a73097f252c4acd7fcf34de8a01aa0247061.webp)

Figure 21. Computational selection of redesigned therapeutic antibodies. (A) Passing rates (passing/evaluable counts shown). (B) Within-context mean pairwise heavy-chain CDR (HCDR) sequence distance. (C) Density maps of ipSAE scores, (D) Parent HCDR sequence-identity frequencies, with counts labeled. C–D include all 10,105 passing records, including repeated sequences. Passing requires ipSAE ≥ 0.5, target-aligned binder RMSD < 4 Å and each HCDR RMSD < 2 Å. M1/M2 denote starting backbones.

### 4.1 Monomer Folding

Dataset and Settings. The task is to predict the coordinates of protein backbone atoms (N, Cα, C, and O) from an amino acid sequence. These backbone coordinates define the overall protein fold. We evaluated GPT in the standard setting and used ESMFold2 (Candido et al. 2026) for comparison.

Following Section 3.1, we use subsets of two datasets: experimentally determined structures from the RCSB Protein Data Bank (RCSB PDB; Berman et al. 2000) and predicted structures from the AlphaFold Protein Structure Database (AFDB; Varadi et al. 2022). For this evaluation, we exclude protein complexes and consider only monomeric protein structures.

Evaluations. We primarily use TM-score (Zhang and Skolnick 2004) and local Distance Difference Test (lDDT; Mariani et al. 2013) to evaluate the quality of predicted protein structures. Together, these metrics provide complementary assessments of global fold accuracy and local structural quality.

\- TM-score (higher is better): Measures global structural similarity between the predicted and reference structures, with values ranging approximately from 0 to 1. A TM-score above 0.5 generally indicates that two structures share a similar overall fold (Xu and Zhang 2010), while scores above 0.8 indicate very high structural similarity.

\- lDDT (higher is better): Measures the accuracy of local interatomic distances without requiring structural superposition. It captures how well the predicted structure preserves local geometric relationships relative to the reference structure.

#### 4.1.1 Results

#### 4.1.2 Internal Models Can Fold Nontrivial Protein Structures

At the highest evaluated budget, the internal model's mean lDDT was 0.40 on RCSB PDB and 0.38 on AFDB. Mean TM-scores were 0.38 and 0.25, respectively. Both metrics remained well below the ESMFold2 references (Figure 22A–D).

In a separate set of scored predictions, some structures had both a backbone RMSD below 5.0 Å and a TM-score of at least 0.6. Figure 22E–G shows the score distributions, and Figure 22H illustrates four selected cases. Such successful predictions were rarely observed with earlier models.

#### 4.1.3 CDR Structure Prediction Performance Is High

Our internal models perform substantially better on local structure prediction tasks when part of the protein structure is provided. We evaluated structure prediction of each flexible loop of the antibody complementarity-determining regions (CDRs), given the antibody sequence and the surrounding framework structure.

At the highest evaluated budget, median backbone RMSD for the internal model ranged from 0.71 to 1.58 Å across five of the six CDRs and reached 2.46 Å for HCDR3 (Figure 23B). ESMFold2 had lower median RMSD on five of the six loops.

### 4.2 Multimer Rigid-Body Docking (Including Antibody–Antigen Docking)

Dataset and Settings. We ask our models to predict the relative position and orientation of two proteins to reconstruct their native complex. We evaluated two variants of this task. In the first, models received all-atom structures, including both backbone and side-chain coordinates. In the more challenging second variant, models received only backbone coordinates.

We used multimeric protein structures from the RCSB Protein Data Bank (Berman et al. 2000) and an antibody-focused dataset from SAbDab (Dunbar et al. 2014). For each complex, we separated the interacting proteins and asked the models to recover their relative positions and orientations.

![](images/fig-61745cbd01414d4b2e5c3a099f6a949dce29b649e5093c069e8eae8bf181d5f0.webp)

H Selected structure comparisons  
![](images/68a81fe745ab606046fa21870be54b5c5157044cf7690009f31505dafa2d107b.webp)  
Figure 22. Monomer structure prediction across computational budgets and selected structures. (A–D) Backbone lDDT and globally Cα-aligned TM-score for RCSB and AFDB tasks. Curves connect mean scores across model-specific budget settings; error bars indicate one standard error across completions. The x-axis is $\log_{2}$ of mean completion-token counts. Gray distributions show ESMFold2 predictions; dashed lines mark their mean scores: 0.943 for RCSB lDDT (A), 0.928 for RCSB TM-score (B), 0.941 for AFDB lDDT (C), and 0.796 for AFDB TM-score (D). (E–G) Normalized kernel-density estimates of TM-score, backbone lDDT, and backbone RMSD from a separate frozen snapshot of scored root samples. (H) Four illustrative cases span 58–367 residues and experimental RCSB or predicted AFDB references. Colored predictions overlay dark reference structures; labels give RMSD (Å) after global N/CA/C/O backbone alignment. Examples were selected from the existing gallery, are not a population sample, and use model-specific budgets. The companion gallery retains all 22 cases. For more samples, refer to Appendix Figure E1.

Because the individual structures were extracted from experimentally determined complexes, they retain their bound (holo) conformations. The benchmark therefore approximates bound-state rigidbody docking and does not capture conformational changes between the unbound (apo) and bound states.

![](images/b556d3425ead1bba2156d3e876baa570693792a78a1dab6bf375d2406e2cee79.webp)  
Figure 23. Antibody CDR structure prediction from sequence and framework coordinates: (A) overall task reward and (B) median backbone RMSD for each heavy- and light-chain CDR loop versus $\log_{2}(\text{mean completion tokens})$. Dashed lines and gray distributions show ESMFold2 references. (C) Selected overlays compare internal-model predictions (teal), native loops (magenta), and ESMFold2 (dark gray); labels give mean RMSD across all six CDRs after framework alignment.

Evaluations. We use DockQ (Basu and Wallner 2016) as the primary evaluation metric. DockQ is a continuous metric ranging from 0 to 1 that measures the similarity between a predicted protein–protein complex and its experimentally determined reference structure. Higher DockQ scores indicate more accurate docking configurations. Following the standard DockQ classification, scores can be interpreted approximately as follows: (a) DockQ $\geq$ 0.23: acceptable docking quality, (b) DockQ $\geq$ 0.49: medium-quality docking, and (c) DockQ $\geq$ 0.80: high-quality docking, indicating near-native complex structures.

#### 4.2.1 Results

At the highest evaluated budget, the internal model achieved mean scores of 0.96 DockQ for antibody–antigen docking and 0.95 GlobalDockQ for multimer docking when side chains were supplied. With backbone coordinates alone, the corresponding means were 0.81 and 0.85 (Figure 24A–D). Both settings used chains in their bound conformations, so these scores measure how well the model reassembled a complex from known structures. This distinction also matters for specialized structure prediction models, where strong monomer folding performance does not necessarily translate into accurate multimer prediction because modeling protein–protein interactions poses additional challenges (Yin et al. 2022).

### 4.3 Blind Docking With Small Molecules

Dataset and Settings. The task is blind protein–ligand docking, where models must predict the binding pose of a small molecule given the protein structure and ligand SMILES only. A 3D structure is not provided for the ligand. For the protein, we consider two variants: (1) all-atom structures, including both backbone and side-chain coordinates, and (2) backbone-only structures, where side-chain coordinates are removed. The latter represents a more challenging setting, as models must infer the missing side-chain geometry while predicting the ligand binding pose. We compare GPT with DiffDock (Corso et al. 2023, 2024).

We evaluate performance on two established benchmarks: PoseBusters (Buttenschoen et al. 2024) and SCARPiNo (Scarpino et al. 2018). PoseBusters evaluates noncovalent protein–ligand docking, whereas SCARPiNo focuses on covalent docking, where ligands form covalent bonds with specific protein residues. Models must perform blind docking, a setting in which no binding pocket information or initial ligand coordinates are provided. For SCARPiNo, we additionally provide an explicit cysteine–ligand attachment pair, specifying the protein residue and ligand atom involved in covalent bond formation.

Evaluations. We use ligand RMSD as our primary evaluation metric. It measures the geometric difference between the predicted and experimentally determined ligand poses after aligning the corresponding receptor structures. Lower RMSD values indicate more accurate docking predictions.

#### 4.3.1 Results

With receptor side chains supplied, GPT-6, GPT-6.2 and the internal model each outperformed DiffDock-L on both PoseBusters and Scarpino at their highest evaluated budgets. All three had lower median ligand RMSDs and a higher fraction of poses within 2 Å of the reference (Figure 25A–B). The internal model had the lowest median RMSDs, 0.34 Å on PoseBusters and 0.43 Å on Scarpino, compared with 1.89 Å and 1.27 Å for DiffDock-L. Even without side-chain coordinates, the internal model predicted ligand poses from SMILES and the receptor backbone with median errors below 1 Å on both benchmarks (0.67 Å and 0.56 Å, respectively).

![](images/fig-a3fb8e4e46a45cc88d0f5d0e07eaac52298ef0bee3e51ce554f97013e27cb906.webp)

Figure 24. Protein–protein docking performance and representative antibody docking structures. (A–B) Mean DockQ for antibody–antigen docking with and without side-chain packing, respectively. (C–D) Mean GlobalDockQ (Mirabello and Wallner 2024) for multimer docking with and without side-chain packing, respectively. Lines connect mean scores at the evaluated inference budgets against $\log_{2}$ mean completion tokens; error bars show standard errors. Higher scores indicate better agreement with experimental complexes. (E) Five source-selected backbone-only antibody docking cases compared across all four models, with exact DockQ values shown to three decimals. Predicted antibodies use the model colors; experimental antibodies are dark blue-gray and targets are light gray. All four models within each case share the same camera, crop, and scale.

![](images/25334f1498f402e758da76f6a77288c872a0837ac6a74b14b6c15661a9299976.webp)  
C Selected ligand poses

![](images/c8ddd4efb1256edc9b8afbcc820dd02a6b4b45356e5125bbc09eb73475c68e1c.webp)  
Figure 25. Blind docking with small molecules. (A) Primary ligand RMSD versus $\log_{2}$ mean completion-token count on PoseBusters (top row) and Scarpino (bottom row), without and with side chains; lines connect medians and error bars show interquartile ranges. Lower RMSD is better. Gray density profiles and dashed lines show the original DiffDock-L distributions and median RMSDs: 1.89 Å for PoseBusters with side chains (top middle) and 1.27 Å for Scarpino with side chains (bottom middle). (B) Paper-protocol success on PoseBusters and Scarpino with side chains at each model's highest selected budget; success is paper-protocol ligand RMSD $\leq$ 2 Å. (C) Eight selected internal-model poses from PoseBusters (top row) and Scarpino (bottom row), with predicted ligands in teal, experimental ligands in magenta, and protein context in gray.

![](images/fig-52f0973977a89db7354f4619b96aa1fd2b7f3606389d4734f957195063692de8.webp)

Figure 26. Side-chain packing accuracy versus $\log_{2}(\text{mean completion tokens})$. Panels show (A) median side-chain heavy-atom RMSD, (B) mean absolute torsion-angle error, and (C) mean torsion-angle accuracy within $20^{\circ}$; lower errors and higher accuracy indicate better performance. Dashed lines and gray profiles show FlowPacker-1 and FlowPacker-4 references and score distributions; the RMSD axis is linear below 1 Å and logarithmic above.

### 4.4 Side-Chain Packing

Dataset and Settings. In the side-chain packing task, models receive protein backbone structures and amino acid sequences and predict the corresponding side-chain atomic coordinates. We evaluate the models on several protein structures from the RCSB PDB (Berman et al. 2000). We compare their performance with that of FlowPacker (Lee and Kim 2025), a representative specialized deep learning model for side-chain packing.

Evaluations. We evaluate side-chain packing performance using the following metrics (Lee and Kim 2025):

\- Side-chain torsion angle MAE (lower is better): The mean absolute angular error for the four side-chain dihedral angles ( $\chi 1, \chi 2, \chi 3$, and $\chi 4$ ), measured in degrees. We calculate the minimum periodic angular difference between predicted and reference torsion angles. Lower values indicate better performance.

\- Side-chain torsion angle accuracy (higher is better): The fraction of predicted side-chain dihedral angles ( $\chi 1$, $\chi 2$, $\chi 3$, and $\chi 4$ ) that fall within a specified angular threshold of the reference values (commonly $20^{\circ}$ ). Higher values indicate better performance.

\- Side-chain atom RMSD (lower is better): The root-mean-square deviation between predicted and reference side-chain heavy-atom coordinates, calculated with the backbone fixed and accounting for chemically equivalent atoms where appropriate. Lower values indicate more accurate side-chain conformations.

#### 4.4.1 Results

At its highest evaluated budget, the internal model approached FlowPacker's accuracy in side-chain packing, with the remaining gap concentrated in torsion angles (Figure 26). Median side-chain heavy-atom RMSD was nearly identical for the internal model and FlowPacker-4 (0.55 and 0.56 Å, respectively). The internal model had a higher mean absolute torsion-angle error (31.2° versus 28.4°) and lower accuracy within 20° (67.5% versus 71.2%). These results suggest that the model captures many of the geometric constraints on side-chain placement.

## 5 Capability Analysis: Variant Effect Prediction

Variant effect prediction estimates how amino acid substitutions affect protein properties, such as stability, binding affinity, and biological function (Meier et al. 2021; Notin et al. 2023). Surprisingly, GPT-6.2 and our internal models demonstrate strong capabilities in variant effect prediction, outperforming a commonly used zero-shot baseline based on ESM2.

Dataset and Settings. We use four evaluation datasets constructed from deep mutational scanning (DMS) and related high-throughput experimental measurements of protein sequence variants:

\- ProteinGym (Notin et al. 2023): We use the DMS substitution component of ProteinGym, which groups assays into five broad categories: activity, binding, expression, organismal fitness, and stability.

\- Mega-Scale (Tsuboyama et al. 2023): A dataset of thermodynamic folding stability across variants of small natural and de novo designed protein domains.

\- BindingGYM (Lu et al. 2024): A curated collection of DMS assays measuring the effects of sequence variants on protein–protein interactions, including antibody–antigen, receptor–ligand, signaling protein, and protein–peptide interactions. Systems in our evaluation include 4D5–HER2, ACE2–SARS-CoV-2 RBD, KRAS with signaling partners, and BH3 peptides with Bcl-xL or Mcl-1.

\- AlphaBio (A-Alpha Bio 2025; Agarwal et al. 2025; Younger et al. 2017): A collection of experiments estimating protein–protein binding affinity using AlphaSeq, a yeast mating assay. Our evaluation uses variants of VHH72, PP489, pembrolizumab-scFv, and trastuzumab-scFv tested against fixed protein partners, including coronavirus receptor-binding domains, TIGIT, PD-1, and HER2.

Note that these datasets are not necessarily mutually exclusive. For example, ProteinGym includes data from the Tsuboyama Mega-Scale dataset (Notin et al. 2023).

We formulate variant effect prediction as a ranking task, following Arora et al. (2026). Models rank 50 protein variants by their predicted values for the experimentally measured property. Unlike the evaluations in other sections, we do not allow GPT models to use coding tools in this benchmark. For each task, we provide the wild-type sequence, the 50 variant sequences, and basic context, including the assay type and the property being measured. For simplicity, we restrict the evaluation to substitution variants, excluding insertions and deletions. As a baseline, we compare against ESM2-650M (Lin et al. 2023; Notin et al. 2023), a widely used protein language model for zeroshot variant effect prediction. Specifically, we use ESM2's sequence likelihood-based scores to rank variants, following standard zero-shot variant effect prediction approaches (Meier et al. 2021).

Evaluations. We use Spearman's rank correlation coefficient between the predicted rankings and the ground-truth experimental rankings as our primary evaluation metric.

### 5.1 Results

GPT-6.2 and our internal models achieve substantially higher Spearman correlations than the zero-shot ESM2 baseline across the evaluated datasets (Figure 27). This trend holds across several assay categories in ProteinGym and for most protein targets in BindingGYM.

Our models may have encountered related protein sequences or experimental measurements during training, so their predictions may not meet the same zero-shot criteria as the ESM2 baseline. Nevertheless, the consistently strong performance across datasets and assay types suggests that GPT models have learned patterns relevant to protein sequence–function relationships.

## 6 How Does GPT Address Problems in Protein Biology?

Across the examples in Appendix E, the models often proposed a candidate, checked it with calculations they implemented in code, and revised it when the checks exposed a problem. The examples below show what guided those decisions in each task.

### 6.1 Structure Design

Across minibinder design, motif scaffolding, and topology-conditioned backbone design, the models translated structural requirements into explicit geometric plans and used custom code to construct and refine candidate backbones. Geometric and chemical checks guided candidate selection and local repairs, with temporary models of side chains or cofactors sometimes used to assess packing and proposed interactions. This iterative process allowed the models to revise both their candidate structures and the assumptions guiding their construction.

#### 6.1.1 Minibinder Design

Models commonly approached binder design through three stages: identifying a suitable arrangement at the target surface, constructing and comparing candidate scaffolds, and refining the selected structure. See Appendix E.1.1 for details. They began by inspecting the specified target patch and defining a local coordinate frame for binder placement. In one IL-7Rα trajectory, surface inspection supported the model's hypothesis that a recognition helix could pack along a hydrophobic ridge near Tyr159, motivating tests of helix caps that controlled how the backbone turned away from this interface.

Once an arrangement had been proposed, the models built helices and $\beta$ -hairpins from peptide bond lengths, bond angles, and backbone torsions, then joined these elements with short connectors. For some PD-L1 examples, the model searched a loop library for connectors that matched both the positions and orientations of adjacent helix endpoints. Local tests helped refine these construction rules: in some VEGF-A examples, an initial turn test accepted no fragments, but a repeated test returned accepted alternatives after the model revised both the acceptor offset and backbone torsions. The resulting scaffolds were compared using custom criteria for target contacts, steric overlap, internal packing, torsional strain, and polar interactions.

![](images/ad03b2e589b62a147632cb79d31a6af3f1642673078f4ff25afa76047c792850.webp)  
Figure 27. Variant-effect prediction measured by Spearman correlation between predicted and experimental variant rankings versus $\log_{2}(\text{mean completion tokens})$. Results are shown across four datasets, by ProteinGym assay category, and by BindingGYM target category. Points show means $\pm1$ standard error; dashed lines and gray distributions show ESM2 means and score distributions, with higher correlations indicating better ranking performance.

The final stage combined sequence choices with structural refinement. In several trajectories, the models alternated between amino acid and side-chain conformation choices and continuous coordinate adjustments (even though they were not explicitly asked to construct side chains), allowing sequence and structure to accommodate one another. In some VEGF-A examples, the model rejected a Gln62 option despite a 2.90 Å target contact because it judged the side-chain angle strained, and returned to a Lys62 candidate. For TrkA, it selected candidate 34 over a lower-scoring alternative based on its stated helix/core preference, then reduced a custom steric-overlap diagnostic from 0.337 to 0.101 Å through local refinement. Before submission, the models checked peptide continuity, preservation of the supplied target, and interface contacts, completing a process in which structural hypotheses were repeatedly tested and revised through geometric and chemical calculations.

#### 6.1.2 Motif Scaffolding

The model builds a complete protein backbone by choosing a supporting fold, connecting the supplied fragments, and refining the surrounding geometry and packing. See Appendix E.1.2 for the details. The motif coordinates act as fixed anchors; some residue identities are also fixed, while other positions remain designable. The model examines sequence patterns, backbone angles, and side-chain positions to decide whether helices, sheets, or a mixture can support the motif. For example, the four helical fragments in 1BCF (Frolow et al. 1994) guide construction of a compact helical bundle.

The model then searches for an order and length for the connecting segments that will join every fragment within the required total chain length. In 1BCF, this search selects the fragment order D–C–A–B and connects turns of 3, 5, and 3 residues, producing a 125-residue chain. Custom numerical code places backbone atoms using bond lengths, angles, and rotations, then refines candidate chains by penalizing atomic overlaps and distorted peptide geometry. Local checks prompt further repairs, such as bringing two computed copies of a junction into agreement or correcting an atom index in a geometric calculation.

Temporary side-chain models test whether the scaffold leaves room for packing and can accommodate proposed polar or sulfur contacts (again even though they were not explicitly asked to construct side chains). In 5WN9 (Fedechkin et al. 2018), the model fits a new cysteine side chain toward a fixed cysteine using an S–S distance target of 2.038 Å, then includes the fitted atoms in the saved structure. Before submission, it verifies residue count, chain continuity, required atoms, and exact preservation of the supplied motif coordinates. Later sequence design and refolding assess backbone and motif recovery; biological function remains untested.

#### 6.1.3 Topology-Conditioned Backbone Design

In general, the model turned a structural classification and a requested chain length into a protein backbone through a sequence of planning, coordinate construction, numerical search, and geometric checks. See Appendix E.1.3 for details. It began by interpreting the CATH label as a possible arrangement of helices and $\beta$ -strands, then decided their order along the chain and how they should pack together. For example, the YaeB-like design used a five-stranded $\beta$ -sheet with two helices, while the ubiquitin-like design used a $\beta$ -sheet wrapped around a helix. These fold interpretations provided working hypotheses that narrowed the structures the model needed to explore.

The model then wrote code to turn its plan into three-dimensional coordinates using bond lengths, bond angles, and backbone torsion angles, which control how the chain bends and twists. It constructed helices and strands, positioned them relative to one another, and generated or searched for loops that could connect them. The planned arrangement also became a set of numerical constraints: in the ubiquitin-like example, the model specified which strands should pair and which backbone atoms should form hydrogen bonds. In the Gal4-like example, it introduced temporary zinc and sulfur positions to guide the geometry, then omitted these temporary atoms from the submitted backbone. It searched alternative conformations using scores that balanced the intended contacts against atomic overlap, unfavorable local geometry, and packing.

As a final step, the model inspected the candidates using concrete measurements, including interatomic distances, torsion angles, and contact counts, and used these checks to identify local problems. In the Gal4-like example, short sulfur contacts raised a steric concern, leading the model to change a helix boundary and a cysteine orientation before checking the metal-site geometry again. The final choice could combine numerical ranking with inspection of the resulting structure, including tradeoffs between competing geometric objectives. Finally, the model wrote the selected backbone to a PDB file and checked properties such as residue count, required backbone atoms, chain continuity, and file formatting.

### 6.2 Sequence Design

Across protein and antibody inverse folding, the models combined prior sequence knowledge with calculations tailored to the supplied backbone. Candidate residues and motifs were evaluated through checks of local geometry, side-chain packing, and chemical interactions, which could prompt revisions to initial choices. The final sequences reflected a balance between sequence-based expectations and structural scores, including cases where the two favored different residues.

#### 6.2.1 Inverse Folding

The model generates amino-acid sequences from supplied protein backbones by combining protein-family hypotheses, candidate sequence fragments, and structural calculations. For details, see Appendix E.2.1.

The process begins by examining features such as helix and strand arrangement, chain similarity, and local backbone geometry. These observations can suggest a protein family or fold, which the model uses to enter a candidate sequence, select a sequence prefix, or propose characteristic residues at particular sites. The proposal is then made compatible with the input: candidate sequences are cropped or aligned to the backbone length, separate blocks are joined, and selected residue identities are fixed or given higher preference. For example, some data points combine a stored sequence prefix with a separately constructed tail, while others impose candidate cysteine pairs or metal-coordinating residues as starting assumptions.

The model then evaluates or refines these choices using calculations of side-chain packing, hydrogen bonding, solvation, residue contacts, or local geometric fit. In several examples, it averages residue preferences from multiple calculations and selects the highest-scoring amino acid at each position; in others, most letters come from an entered template and the calculations assess only selected sites. Final sequences are assembled through explicit operations such as joining blocks, removing terminal residues, copying a shared sequence across chains, or replacing individual letters. These checks support the construction of a candidate, while protein-family assignments and imposed motifs remain hypotheses; the final evaluation separately measures exact agreement with the native sequence.

#### 6.2.2 Inverse Folding With Antibodies

Examples of how the model chose residues for masked antibody loops appear in Appendix E.2.2. It first used the visible antibody framework and familiar sequence motifs to suggest initial candidates, then examined the backbone geometry to narrow the choices at individual positions. For example, in 1DL7 (Brown et al. 2000), adding a trial side-chain carbon at heavy chain position 53 produced a clash with the backbone, supporting glycine, which lacks that carbon. Geometric checks and motif preferences guided further substitutions, changing the second heavy chain loop from WAGGS to WGDGS and finally WGDGN.

To compare candidates, the model wrote custom code that sampled side-chain orientations and scored their packing and contacts with nearby atoms. In 3S35 (Franklin et al. 2011), it fitted a scoring function using visible residues, checked its predictions at positions excluded from fitting, and repaired a memory error in the code linking Python and C before rerunning the search. Some calculations also accounted for interactions between candidate choices: in 4ZD3 (Chen et al. 2015), the model repeatedly updated candidate weights based on compatibility between neighboring positions, so a choice at one position could change the ranking at another. The structural environment supplied further evidence; in 5E08 (Shao et al. 2016), for example, the model evaluated contacts between proposed side chains and water molecules or RNA phosphates already present in the structure.

These calculations could prompt the model to reconsider an earlier assumption, while sequence motifs continued to influence the final choice. In 5T1D (Sathiyamoorthy et al. 2016), a clash led the model to remove a restriction that allowed only proline at one position, reopening the search to other amino acids. It ultimately selected methionine based on a motif preference, despite tyrosine having the better local score. This example illustrates how the final sequence could reflect both structural calculations and sequence-based expectations, including cases where the two favored different residues.

### 6.3 Structure Prediction

Across structure prediction and docking, the models used sequence patterns, biological context, and geometric constraints to narrow the search for plausible structures. They then generated and compared candidates with custom code, using local chemistry and agreement among candidates to guide refinement. The available constraints shaped this process: fixed antibody frameworks and supplied docking partners restricted the search, whereas monomer prediction required the models to propose a global fold from sequence.

#### 6.3.1 Monomer Structure Prediction

The model used sequence clues to infer the overall fold in the examples in Appendix E.3.1. It first used repeated sequences, recognizable motifs, and recalled features of protein families to decide how helices and sheets might be arranged. In 6I3B (Mylemans et al. 2020), six identical repeats of 42 residues suggested a sixfold structure, so the model built one unit and copied it using $60^{\circ}$ rotations. In 1WDY (Tanaka et al. 2004), an ankyrin repeat hypothesis organized the chain into eight units, each containing a pair of helices. For the elongated 3TIP structure (Gruszka et al. 2012), the model built overlapping fragments, rotated and translated them until their shared regions matched, and used guide points along the long axis to keep the assembled chain extended.

The model then expressed its structural plan as numerical rules that custom code could evaluate, including preferred backbone angles, strand pairings, hydrogen-bond distances, and penalties for overlapping atoms. Several examples favored backbone N–O distances near 3 Å to support hydrogen bonds between strands. In 2WJH (Köster et al. 2009), the model used assumed contacts with a nucleotide and magnesium to bring distant parts of the sequence into one pocket: it targeted 2.98 Å between Lys16 and a phosphate oxygen, 2.12 Å between Ser17 and magnesium, and 2.89 and 2.92 Å for two Asp119–guanine contacts. Its search code generated alternatives by rotating backbone bonds, shifting which residues paired across strands, and recombining previously built fragments; the 2WJH example ran 12 searches of 562 trials before ranking candidates.

Finally, the model used agreement among candidates to guide refinement, applying stronger restraints to consistent core regions and weaker restraints to variable loops. It also inspected local geometry when choosing among candidates: in 1G2B (Berisio et al. 2001), it selected a less strained loop around proline 20 despite that candidate having a less favorable internal score. In 4Y0A (Sutton et al. 2015), it added a preference for an Arg143 contact that overrode the earlier score advantage of an Arg137 alternative. Before submission, the model checked that the chain remained connected, identified unusually close atomic contacts, adjusted local geometry, and wrote the complete N, Cα, C, and O backbone for comparison with the withheld reference structure.

#### 6.3.2 CDR Structure Prediction

Examples of CDR structure prediction appear in Appendix E.3.2. The fixed framework supplied the central constraint: each missing loop had to connect two existing chain ends. Using the framework PDB and Chothia numbering (Chothia and Lesk 1987), the model located each gap and used its flanking N, C $\alpha$, and C atoms to define the required endpoint positions and chain directions. Within these constraints, it sampled backbone angles ( $\phi$ and $\psi$ ) according to residue type; in 1GPO (Schiweck and Skerra 1997), it also specified a cis peptide preference before L3 Pro95 ( $\omega = 0^{\circ}$ ).

Candidate construction was guided by both geometric compatibility and chemical scoring. Some searches grew shorter fragments from both ends, matched their positions and orientations at an internal junction, and adjusted backbone rotations to reduce closure error. In 1CIC (Bentley et al. 1990), the H3 generator was configured for 120,000 draws and 7,200 entries for refinement, while the execution log directly reported 3,798 retained candidates. For detailed scoring, the model temporarily constructed side chains and assessed atomic crowding, packing, hydrogen-bond geometry, charge interactions, and geometric estimates of water access. In 1MIM (Mikol 1996), for example, 86 probe directions at radii of 2.95 and 3.24 Å from polar atoms were used to estimate

access to water.

Candidate selection and refinement combined numerical scores with structural judgment and explicit checks of the resulting geometry. Random score perturbations encouraged exploration, and diversity filters retained different loop shapes; clustering or weighted coordinate averages then summarized agreement among candidates. In 2C1O (Parkkinen et al. 2006), the model favored a proposed Asn–Gly turn with Gly30D at $\phi \approx +90^{\circ}$, even though that candidate had a worse internal score. Selected loops were refined individually or jointly, with additional distance penalties targeting close contacts and poor connections to the framework. In 1PSK (Pichla et al. 1997), reoptimization after several score changes, including backbone/C $\beta$ repulsion, increased the Asn52 N–Gly56 O separation from 2.62 to 2.87 Å. In examples with explicit final validation, the model checked the written backbone PDB for residue identities, framework preservation, C–N distances between consecutive residues, and unusually short nonadjacent contacts.

#### 6.3.3 Protein Docking

The model assembled protein complexes from separate backbone structures by solving a sequence of smaller problems. See Appendix E.3.3 for the details. It first proposed which surfaces should meet, then rotated and translated each chain without changing its backbone, rebuilt missing side chains, and checked the resulting geometry.

Across these examples, biological hypotheses and geometric constraints narrowed the docking search to a manageable set of candidate poses. In the 1BGS example, a barnase–barstar hypothesis (Guillet et al. 1993) focused the search on complementary charged patches, with basic Arg/Lys residues facing acidic Asp/Glu residues. A coarse search used 980 starts, followed by ranking 68 detailed poses. In the 4Y0Y example (Ye et al. 2015), the model used a trypsin–inhibitor hypothesis and aimed Lys15 toward an acidic pocket and its carbonyl oxygen toward the oxyanion hole, a region that stabilizes negative charge. Symmetry simplified the geometry: the 2DWS trimer example (Jacobson et al. 2007) fixed a $120^{\circ}$ rotation and optimized two translations, while the 6REX membrane example (Kovalev et al. 2019) used the ends of seven proposed helices to define a membrane frame before adjusting the axis and tilt of a fivefold assembly. Depending on the example, candidate placements were compared by matching protein shapes on grids or by repeated local optimization, with attractive contact terms and penalties for atomic overlap.

After selecting promising placements, the model sampled rotamers (i.e., common conformations of side chains) and relaxed local geometry using terms for atomic overlap, charge, solvation, and hydrogen bonding. Some examples also added configured disulfide targets or virtual metal and cofactor sites to represent hypothesized chemistry. Chemical inspection could override a small score advantage: in an intermediate comparison from 6REX, the model favored a Ser70 orientation (PDB Ser68) with a slightly worse custom score because it reduced oxygen crowding. The 2WYT example, guided by a SOD1 hypothesis (Antonyuk et al. 2010), compared nearly tied Ile113 packing states, while the 4FP5 example, guided by a toxin pentamer hypothesis (Cody et al. 2012), found that different objectives favored different copy orders.

#### 6.3.4 Blind Docking

In blind docking, clues about the binding site and ligand chemistry helped the model decide which poses to test. For details, see Appendix E.3.4.

The initial clues differed across examples: the Ala80 kinase hinge guided placement in 6ZCY (Read 2020), magnesium ions and the ANP cofactor provided geometric targets in 7UY4 (Reeve et al. 2022), and supplied cysteine attachment sites constrained the covalent examples 5MAJ (Giroud et al. 2017) and 5F2E (Patricelli et al. 2016). The model then wrote scripts to search ligand positions and orientations, rotate flexible bonds, and test protonation or tautomer states, using RDKit (RDKit n.d.) $^{2}$ to generate ligand shapes and MMFF (Merck Molecular Force Field; Halgren 1996) molecular mechanics to reduce internal strain. Custom scoring terms favored hydrogen bonds, metal coordination, and plausible covalent geometry while penalizing overlapping atoms and strained bonds. The model compared competing solutions, including 7BJJ (Williamson et al. 2021) tautomers with the ring hydrogen on N6 or N7 and average structures representing distinct groups of sampled poses in 7UY4.

Refinement incorporated information from multiple candidates: in 7BJJ, the model rebuilt side chains and used a target combining 79% of the ensemble mean with 21% of the leading docking pose. It also addressed specific defects, for example, increasing the separation between Glu190 OE2 and water W3 from 2.18 to 2.44 Å to relieve a crowded contact in 5MAJ. In 5F2E, it flagged an amide nitrogen displaced from its expected plane in a charged result from hybrid quantum/classical refinement; the submitted pose came from a separate neutral branch.

## 7 Conclusion — Towards Programmable Molecular Design

The GPT-6 model series demonstrates strong intrinsic capabilities in protein biology, with a notable exception in end-to-end structure prediction. Our protein design campaigns still rely on specialized structure prediction models, particularly for filtering candidates. We also acknowledge the decades of experimental work and data curation that produced the biological datasets underpinning this research, including protein structure data.

While lab testing remains a critical part of protein design, the intrinsic capabilities demonstrated here provide a hint of a future where powerful models can shorten each round of design by providing more control and flexibility, and simultaneously reduce the total number of design-make-test cycles by increasing the probability of success.

Our north star is to improve human outcomes by advancing models for programmable drug design. Achieving this goal will require substantial additional progress. Most of our campaigns have focused on binding. Our next priority is to optimize functional activity and potency in relevant cellular and in vivo systems. Depending on the intended mechanism, this may involve receptor blockade, immune effector activity, or internalization. We must also optimize developability and specificity while assessing and reducing immunogenicity risk. These goals will require creative experimental designs and rigorous data collection. Finally, we aim to tackle challenging targets and expand beyond VHHs and scFvs to include further modalities such as enzymes, hormones, cytokines, multispecific antibodies, and macrocycles.

## 8 Methods

### 8.1 Models and Evaluation Settings

We evaluated GPT-5.6, GPT-6, GPT-6.2 and internal models. In the standard setting for Sections 2–4, GPT could write and run code but could not call pretrained protein models or browse the internet. Where indicated, we used specialized models after submission to assign sequences to generated backbones, predict structures or score designs. The experimental campaigns used a pre-release version of GPT-6.2.

For comparisons across inference budgets, we report the mean number of completion tokens generated per task at each setting. Comparisons at the highest budget use the highest setting evaluated for each model and task. Appendix A gives the task scores and specialized-model references used in the overview.

### 8.2 Benchmarks and Scoring

Protein inverse folding and monomer folding used experimental structures from the RCSB Protein Data Bank (PDB, Berman et al. 2000) and predicted structures from the AlphaFold Database (AFDB, Varadi et al. 2022). SAbDab (Dunbar et al. 2014) supplied antibody structures for the inverse folding and docking benchmarks.

Sequence recovery is the fraction of evaluated positions that match the reference sequence. To measure structural self-consistency, we refolded sequences with ESMFold2 (Candido et al. 2026) and compared the predicted and reference backbones. For protein inverse folding, we also report TM-score (Zhang and Skolnick 2004).

For backbone generation, we evaluated sequences assigned after submission by SolubleMPNN (Goverde et al. 2024), LigandMPNN (Dauparas et al. 2025) or ProteinMPNN (Dauparas et al. 2022). A backbone passed if any one refold met all the criteria in the table, except in Figure 5A, where we scored only the selected refold.

For MotifBench, we pooled successes across motifs and divided by the number of evaluable scaffolds. For the internal model, a scaffold was evaluable if any refold passed or all eight had complete scores.

For each refold, we calculated two root-mean-square deviations (RMSDs) after separate least-squares alignments. Motif RMSD compares the N, Cα and C atoms of the refolded motif with those of the supplied motif. Scaffold self-consistency RMSD (scRMSD) compares all Cα atoms of the refolded scaffold with those of the submitted backbone. To select the example structures in Figure 8D, we applied the same cutoffs using N, Cα, C and O atoms for both comparisons.

For Figures 3A and 5A, we divided the number of successful backbones by the number of eligible trials for each model and target. In Figure 3A, we weighted directional target-to-binder ipTM by target segment length. Figure 3B reports global ipTM for the selected refold. For protein targets, we measured binder Cα RMSD after aligning the targets and binder backbone RMSD over N, Cα, C and O after aligning the binders.

We also computed ipSAE (Dunbrack 2025) for protein targets. The criteria below follow Pacesa et al. (2025) for protein minibinders and Campbell et al. (2024) for protein inverse folding. Section 8.3 describes selection for experimental testing.

<table><tr><td>Benchmark</td><td>Unit of evaluation</td><td>Computational success criteria</td></tr><tr><td>Protein minibinders</td><td>Backbone, eightSolubleMPNN sequences</td><td>Target-aligned RMSD &lt; 5 Å,binder-only RMSD &lt; 3 Å anddirectional target-to-binder ipTM ≥0.5</td></tr><tr><td>RNA, DNA andsmall-moleculeminibinders</td><td>Backbone, eightLigandMPNN sequences</td><td>Global ipTM ≥ 0.5 and RMSD ≤ 5Å for the selected refold. RMSD ismeasured over binder Cα atoms aftertarget phosphate alignment for RNAand DNA, or over ligand atoms afterbinder backbone alignment for smallmolecules.</td></tr><tr><td>CATH-conditionedgeneration</td><td>Backbone, up to eightProteinMPNN sequences</td><td>Requested topology and backboneRMSD &lt; 2 Å after direct alignment</td></tr><tr><td>Motif scaffolding</td><td>Scaffold, eightProteinMPNN sequences</td><td>Motif RMSD &lt; 1.5 Å and scaffoldscRMSD &lt; 2 Å</td></tr><tr><td>Protein inversefolding</td><td>Target with RMSDavailable for everyrequired chain</td><td>Backbone self-consistency RMSD &lt; 2Å for every required chain</td></tr><tr><td>Antibody inversefolding</td><td>Antibody, completetasks only</td><td>Mean self-consistency RMSD acrossapplicable CDRs &lt; 2 Å</td></tr></table>

### 8.3 Selection for Experimental Testing

We evaluated each candidate complex with ESMFold2 (Candido et al. 2026), Boltz-2 (Passaro et al. 2025), and OpenDDE (Aureka AI OpenDDE project 2026). For a candidate to be eligible for testing, at least two of the three models had to meet all structural criteria for that campaign. We ranked eligible designs by mean ipSAE (Dunbrack 2025) across all three models, using the minimum directional score for antibodies.

<table><tr><td>Campaign</td><td>Interface criteria</td><td>Backbone and sequence criteria</td></tr><tr><td>De novo minibinders (Section 2.5)</td><td>Minimum ipSAE ≥ 0.50 and ipTM ≥ 0.5</td><td>Binder Cα RMSD &lt; 2.2 Å after target alignment</td></tr><tr><td>Minibinder inverse folding (Section 3.3.1)</td><td>Minimum target-group ipSAE ≥ 0.5</td><td>Binder Cα RMSD &lt; 2.2 Å after target alignment</td></tr><tr><td>VHH inverse folding (Section 3.3.2)</td><td>Minimum directional ipSAE ≥ 0.5</td><td>Binder backbone RMSD ≤ 4.0 Å after target alignment and backbone RMSD ≤ 2.0 Å for each heavy-chain CDR after binder alignment</td></tr><tr><td>Therapeutic antibody redesign (Section 3.3.3)</td><td>Same as VHH inverse folding</td><td>Same RMSD criteria as VHH inverse folding, plus substitutions at &gt;40% of HCDR3 positions</td></tr></table>

Computational pass rates in Section 3.3 refer to ESMFold2 alone. Experimental hit rates are the fraction of designs with a reported screening result that were classified as binders. Appendix B describes single-dose biolayer interferometry (BLI) screening and the separate dose-response measurements used to characterize binding affinity.

## Acknowledgements

We gratefully acknowledge Laurance Fauconnet, Jyoti Sheldon, Shrikala Kashyap, Chris Butcher, Amelia Liu, Yunyun Wang, Feitong Yang, Daniel Wolf, Maxine Mackintosh, Chris Hayduk, Ashoka Rajendra, David Yang, Ahmed El-Kishky, Edmund Wong, Tongzhou Wang, and the entire team at OpenAI for their support throughout this project. We also thank Ido Calman, Zeynep Onder, and Hamed Shaykhalishahi at Onava for their contributions to our protein design campaign.

## References

A-Alpha Bio. 2025. “Open Protein–Protein Interaction Affinity Datasets with AlphaSeq.” Hugging Face. https://huggingface.co/datasets/aalphabio/open-alphaseq.

Abramson, J., J. Adler, J. Dunger, et al. 2024. “Accurate Structure Prediction of Biomolecular Interactions with AlphaFold 3.” Nature 630: 493–500.
https://doi.org/10.1038/s41586-024-07487-w.

Adams, Chloe S., Hyojin Kim, Abigail E. Burtner, et al. 2025. “De Novo Design of Protein Minibinder Agonists of TLR3.” Nature Communications 16: 1234. https://doi.org/10.1038/s41467-025-56369-w.

Agarwal, Aditya A., James Harrang, David Noble, et al. 2025. “AlphaBind, a Domain-Specific Model to Predict and Optimize Antibody–Antigen Binding Affinity.” mAbs 17 (1): 2534626. https://doi.org/10.1080/19420862.2025.2534626.

Antonyuk, Svetlana, Richard W. Strange, and S. Samar Hasnain. 2010. “Structural Discovery of Small Molecule Binding Sites in Cu–Zn Human Superoxide Dismutase Familial Amyotrophic Lateral Sclerosis Mutants Provides Insights for Lead Optimization.” Journal of Medicinal Chemistry 53 (3): 1402–6. https://doi.org/10.1021/jm9017948.

Arora, Rohit Krishan, Leo Tianlai Chen, Melissa Du, Debora Marks, and George Church. 2026. "PG-LLM: Benchmarking General-Purpose Language Models for Protein Variant Ranking." Preprint. bioRxiv. https://doi.org/10.64898/2026.07.27.741045.

Aureka AI OpenDDE project. 2026. “Folding, Reasoning, and Scaling with Open-Source Drug Discovery Engine.” Preprint 2607.03787. July 4. arXiv.
https://doi.org/10.48550/arXiv.2607.03787.

Basu, Sankar, and Björn Wallner. 2016. “DockQ: A Quality Measure for Protein-Protein Docking Models.” PLOS ONE 11 (8): e0161879. https://doi.org/10.1371/journal.pone.0161879.

Bentley, G. A., G. Boulot, M. M. Riottot, and R. J. Poljak. 1990. “Three-Dimensional Structure of an Idiotope-Anti-Idiotope Complex.” Nature 348 (6298): 254–57. https://doi.org/10.1038/348254a0.

Berisio, R., A. Viguera, L. Serrano, and M. Wilmanns. 2001. “Atomic Resolution Structure of a Mutant of the Spectrin SH3 Domain.” Acta Crystallographica Section D: Biological Crystallography 57 (2): 337–40. https://doi.org/10.1107/S090744490001581X.

Berman, Helen M., John Westbrook, Zukang Feng, et al. 2000. “The Protein Data Bank.”

Nucleic Acids Research 28 (1): 235–42. https://doi.org/10.1093/nar/28.1.235.

Brown, M., M. A. Schumacher, G. D. Wiens, R. G. Brennan, and M. B. Rittenberg. 2000. “The Structural Basis of Repertoire Shift in an Immune Response to Phosphocholine.” Journal of Experimental Medicine 191 (12): 2101–12. https://doi.org/10.1084/jem.191.12.2101.

Butcher, Jasper, Jie Chen, Andrew Hunt, et al. 2026. “Reliable and Efficient Agentic Protein Design with Toolset Harnessing.” Preprint. October 20. bioRxiv. https://doi.org/10.64898/2026.10.19.759896.

Butcher, Jasper, Rohith Krishna, Raktim Mitra, et al. 2026. “Atomic Functional Site Scaffolding in Biopolymers with RFdiffusion3.” Science, October 15, eaeh2982.
https://doi.org/10.1126/science.aeh2982.

Buttenschoen, Martin, Garrett M. Morris, and Charlotte M. Deane. 2024. “PoseBusters: AI-Based Docking Methods Fail to Generate Physically Valid Poses or Generalise to Novel Sequences.” Chemical Science 15 (9): 3130–39. https://doi.org/10.1039/D3SC04185A.

Calman, Ido, Hamed Shaykhalishahi, Puwanat Sangkhapreecha, and Sharrol Bachas. 2025. "Iterative Epitope Expansion Enables Structure-Guided de Novo Design of IgE-Binding Miniproteins Targeting the FcεRI Interface." Preprint. December 27. bioRxiv. https://doi.org/10.64898/2025.12.27.696647

Campbell, Andrew, Jason Yim, Regina Barzilay, Tom Rainforth, and Tommi Jaakkola. 2024. "Generative Flows on Discrete State-Spaces: Enabling Multimodal Flows with Applications to Protein Co-Design." Proceedings of the 41st International Conference on Machine Learning, Proceedings of Machine Learning Research, vol. 235: 5453–512. https://proceedings.mlr.press/v235/campbell24a.html.

Candido, Salvatore, Thomas Hayes, Alexander Derry, et al. 2026. “Language Modeling Materializes a World Model of Protein Biology.” Preprint. June 4. bioRxiv. https://doi.org/10.64898/2026.06.03.729735.

Cao, Longxing, Brian Coventry, Inna Goreshnik, et al. 2022. “Design of Protein-Binding Proteins from the Target Structure Alone.” Nature 605 (7910): 551–60. https://doi.org/10.1038/s41586-022-04654-9.

Chen, Xi, Kathrin Hnida, Melissa Ann Graewert, et al. 2015. “Structural Basis for Antigen Recognition by Transglutaminase 2-Specific Autoantibodies in Celiac Disease.” Journal of Biological Chemistry 290 (35): 21365–75. https://doi.org/10.1074/jbc.M115.669895.

Chevalier, Aaron, Daniel-Adriano Silva, Gabriel J. Rocklin, et al. 2017. “Massively Parallel de Novo Protein Design for Targeted Therapeutics.” Nature 550 (7674): 74–79. https://doi.org/10.1038/nature23912.

Cho, Yehlin, Martin Pacesa, Zhidian Zhang, Bruno E. Correia, and Sergey Ovchinnikov. 2025. "Boltzdesign1: Inverting All-Atom Structure Prediction Model for Generalized Biomolecular Binder Design." Preprint. April 6. bioRxiv. https://doi.org/10.1101/2025.04.06.647261.

Chothia, Cyrus, and Arthur M. Lesk. 1987. “Canonical Structures for the Hypervariable Regions of Immunoglobulins.” Journal of Molecular Biology 196 (4): 901–17. https://doi.org/10.1016/0022-2836(87)90412-8.

Claude Science, and Amir Shanehsazzadeh. 2026. Autonomous de Novo Protein Binder Design with Claude. Technical report. Anthropic.
https://assets.claude.com/30bf50e22a01388bb29bf077ee3f244531594b7a.pdf.

Cody, Vivian, Jim Pace, Hesham F. Nawar, et al. 2012. “Structure-Activity Correlations of Variant Forms of the B Pentamer of Escherichia coli Type II Heat-Labile Enterotoxin LT-IIb with Toll-Like Receptor 2 Binding.” Acta Crystallographica Section D: Biological Crystallography 68 (12): 1604–12. https://doi.org/10.1107/S0907444912038917.

Corso, Gabriele, Arthur Deng, Benjamin Fry, Nicholas Polizzi, Regina Barzilay, and Tommi Jaakkola. 2024. “Deep Confident Steps to New Pockets: Strategies for Docking Generalization.” International Conference on Learning Representations. https://doi.org/10.48550/arXiv.2402.18396.

Corso, Gabriele, Hannes Stärk, Bowen Jing, Regina Barzilay, and Tommi Jaakkola. 2023. "DiffDock: Diffusion Steps, Twists, and Turns for Molecular Docking." International Conference on Learning Representations. https://doi.org/10.48550/arXiv.2210.01776.

Craig, Nathaniel. 2026. “A Gauge-Invariant Measure for Lattice Chiral Fermions.” Preprint. October 6. arXiv. https://doi.org/10.48550/arXiv.2610.09093.

Dauparas, Justas, I. Anishchenko, N. Bennett, et al. 2022. “Robust Deep Learning-Based Protein Sequence Design Using ProteinMPNN.” Science 378 (6615): 49–56.
https://doi.org/10.1126/science.add2187.

Dauparas, Justas, Gyu Rie Lee, Robert Pecoraro, et al. 2025. “Atomic Context-Conditioned Protein Sequence Design Using LigandMPNN.” Nature Methods 22 (4): 717–23. https://doi.org/10.1038/s41592-025-02626-1.

Didi, Kieran, Sarah Alamdari, Alex Xijie Lu, et al. 2026. “FLIP2: Expanding Protein Fitness Landscape Benchmarks for Real-World Machine Learning Applications.” Proceedings of the 43rd International Conference on Machine Learning, Proceedings of Machine Learning Research, vol. 306: 24724–77. https://proceedings.mlr.press/v306/didi26a.html.

Dreyer, Frédéric A., Daniel Cutting, Constantin Schneider, Henry Kenlay, and Charlotte M. Deane. 2023. “Inverse Folding for Antibody Sequence Design Using Deep Learning.” 2023 ICML Workshop on Computational Biology.

https://icml-compbio.github.io/2023/papers/WCBICML2023\_paper61.pdf.

Du, Siyuan, Rachael C. Kretsch, Jacob Parres-Gold, et al. 2024. “Conformational Ensembles Reveal the Origins of Serine Protease Catalysis.” Preprint 2024.02.28.582624v2. March 5. bioRxiv. https://doi.org/10.1101/2024.02.28.582624.

Dunbar, James, Konrad Krawczyk, Jinwoo Leem, et al. 2014. “SAbDab: The Structural Antibody Database.” Nucleic Acids Research 42 (D1): D1140–46. https://doi.org/10.1093/nar/gkt1043.

Dunbrack, Roland L., Jr. 2025. “Rēs ipSAE Loquuntur: What’s Wrong with AlphaFold’s ipTM Score and How to Fix It.” Preprint. February 14. bioRxiv. https://doi.org/10.1101/2025.02.10.637595.

Evans, Richard, Michael O'Neill, Alexander Pritzel, et al. 2021. "Protein Complex Prediction with AlphaFold-Multimer." Preprint. October 4. bioRxiv. https://doi.org/10.1101/2021.10.04.463034.

Fedechkin, Stanislav O., Natasha L. George, Jacob T. Wolff, Lawrence M. Kauvar, and Rebecca M. DuBois. 2018. “Structures of Respiratory Syncytial Virus G Antigen Bound to Broadly Neutralizing Antibodies.” Science Immunology 3 (21): eaar3534. https://doi.org/10.1126/sciimmunol.aar3534.

Franklin, Matthew C., Elizabeth C. Navarro, Yujie Wang, et al. 2011. “The Structural Basis for the Function of Two Anti-VEGF Receptor 2 Antibodies.” Structure 19 (8): 1097–1107. https://doi.org/10.1016/j.str.2011.01.019.

Frolow, F., A. J. Kalb, and J. Yariv. 1994. “Structure of a Unique Twofold Symmetric Haem-Binding Site.” Nature Structural Biology 1 (7): 453–60. https://doi.org/10.1038/nsb0794-453.

Geffner, Tomas, Kieran Didi, Zuobai Zhang, et al. 2025. “Proteína: Scaling Flow-Based Protein Structure Generative Models.” International Conference on Learning Representations. https://openreview.net/forum?id=TVQLu34bdw.

Gelman, Sam, Bryce Johnson, Chase R. Freschlin, et al. 2025. “Biophysics-Based Protein Language Models for Protein Engineering.” Nature Methods 22 (9): 1868–79. https://doi.org/10.1038/s41592-025-02776-2.

Giroud, Maude, Jakov Ivkovic, Mara Martignoni, et al. 2017. “Inhibition of the Cysteine Protease Human Cathepsin L by Triazine Nitriles: Amide…Heteroarene π-Stacking Interactions and Chalcogen Bonding in the S3 Pocket.” ChemMedChem 12 (3): 257–70. https://doi.org/10.1002/cmdc.201600563.

Goverde, Casper A., Martin Pacesa, Nicolas Goldbach, et al. 2024. “Computational Design of Soluble and Functional Membrane Protein Analogues.” Nature 631 (8020): 449–58. https://doi.org/10.1038/s41586-024-07601-y.

Greisen, Per Jr., Li Yi, Rong Zhou, et al. 2023. “Computational Design of N-Linked Glycans for High Throughput Epitope Profiling.” Protein Science 32 (10): e4726.
https://doi.org/10.1002/pro.4726.

Gruszka, Dominika T., Justyna A. Wojdyla, Richard J. Bingham, et al. 2012. “Staphylococcal Biofilm-Forming Protein Has a Contiguous Rod-Like Structure.” Proceedings of the National Academy of Sciences 109 (17): E1011–18. https://doi.org/10.1073/pnas.1119456109.

Guillet, V., A. Lapthorn, R. W. Hartley, and Y. Mauguen. 1993. “Recognition between a Bacterial Ribonuclease, Barnase, and Its Natural Inhibitor, Barstar.” Structure 1 (3): 165–76. https://doi.org/10.1016/0969-2126(93)90018-C.

Halgren, Thomas A. 1996. “Merck Molecular Force Field. I. Basis, Form, Scope, Parameterization, and Performance of MMFF94.” Journal of Computational Chemistry 17 (5–6): 490–519. https://doi.org/10.1002/(SICI)1096-987X(199604)17:5/6%3C490::AID-JCC1%3E3.0.CO;2-P.

Hayes, Thomas, Roshan Rao, Halil Akin, et al. 2024. “Simulating 500 Million Years of Evolution with a Language Model.” Preprint. July 2. bioRxiv. https://doi.org/10.1101/2024.07.01.600583.

Hong, Yuan, Yingcai Feng, Hanzi Sun, et al. 2021. “Tislelizumab Uniquely Binds to the CC' Loop of PD-1 with Slow-Dissociated Rate and Complete PD-L1 Blockage.” FEBS Open Bio 11(3): 782–92. https://doi.org/10.1002/2211-5463.13102.

Huang, Kexin, Serena Zhang, Hanchen Wang, et al. 2026. “Autonomous Biomedical Research with an Artificial Intelligence Agent.” Science 393 (6813): eadz4351. https://doi.org/10.1126/science.adz4351.

Ingraham, John B., Max Baranov, Zak Costello, et al. 2023. “Illuminating Protein Space with a Programmable Generative Model.” Nature 623 (7989): 1070–78.
https://doi.org/10.1038/s41586-023-06728-8.

Issafras, Hassan, Shilong Fan, Chi-Ling Tseng, et al. 2021. “Structural Basis of HLX10 PD-1 Receptor Recognition, a Promising Anti-PD-1 Antibody Clinical Candidate for Cancer Immunotherapy.” PLOS ONE 16 (12): e0257972.
https://doi.org/10.1371/journal.pone.0257972.

Jacobson, Frida, Arthur Pistorius, Daniel Farkas, et al. 2007. “pH Dependence of Copper Geometry, Reduction Potential, and Nitrite Affinity in Nitrite Reductase.” Journal of Biological Chemistry 282 (9): 6347–55. https://doi.org/10.1074/jbc.M605746200.

Jiang, Lin, Eric A. Althoff, Fernando R. Clemente, et al. 2008. “De Novo Computational Design of Retro-Aldol Enzymes.” Science 319 (5868): 1387–91.
https://doi.org/10.1126/science.1152692.

Jiménez-García, Brian, Jorge Roel-Touris, Miguel Romero-Durana, Miquel Vidal, Daniel Jiménez-González, and Juan Fernández-Recio. 2018. “LightDock: A New Multi-Scale Approach to Protein–Protein Docking.” Bioinformatics 34 (1): 49–55. https://doi.org/10.1093/bioinformatics/btx555.

Jumper, John, Richard Evans, Alexander Pritzel, et al. 2021. “Highly Accurate Protein Structure Prediction with AlphaFold.” Nature 596 (7873): 583–89.
https://doi.org/10.1038/s41586-021-03819-2.

Kabsch, Wolfgang. 1976. “A Solution for the Best Rotation to Relate Two Sets of Vectors.” Acta Crystallographica Section A 32 (5): 922–23. https://doi.org/10.1107/S0567739476001873.

Kandathil, Shaun M., Andy M. Lau, Daniel W. A. Buchan, and David T. Jones. 2025. “Foldclass and Merizo-Search: Scalable Structural Similarity Search for Single- and Multi-Domain Proteins Using Geometric Learning.” Bioinformatics 41 (5): btaf277. https://doi.org/10.1093/bioinformatics/btaf277.

Köster, Stefan, Mark Wehner, Christian Herrmann, Werner Kühlbrandt, and Ozkan Yildiz. 2009. "Structure and Function of the FeoB G-Domain from Methanococcus jannaschii." Journal of Molecular Biology 392 (2): 405–19. https://doi.org/10.1016/J.JMB.2009.07.020.

Kovalev, Kirill, Vitaly Polovinkin, Ivan Gushchin, et al. 2019. “Structure and Mechanisms of Sodium-Pumping KR2 Rhodopsin.” Science Advances 5 (4): eaav2671. https://doi.org/10.1126/sciadv.aav2671.

Krasnow, Nicholas A., Joy A. Xu, Emily Zhang, et al. 2026. “AI-Redesigned Starting Points and Outcomes Enhance Protein Evolution.” Nature 657: 525–538.
https://doi.org/10.1038/s41586-026-10820-0.

Lau, Andy M., Shaun M. Kandathil, and David T. Jones. 2023. “Merizo: A Rapid and Accurate Protein Domain Segmentation Method Using Invariant Point Attention.” Nature Communications 14 (1): 8445. https://doi.org/10.1038/s41467-023-43934-4.

Lee, Jin Sub, and Philip M. Kim. 2025. “FlowPacker: Protein Side-Chain Packing with Torsional Flow Matching.” Bioinformatics 41 (3): btaf010. https://doi.org/10.1093/bioinformatics/btaf010.

Lieu, Ricky, Stephen Antonysamy, Zhanna Druzina, et al. 2020. “Rapid and Robust Antibody Fab Fragment Crystallization Utilizing Edge-to-Edge Beta-Sheet Packing.” PLOS ONE 15 (9): e0232311. https://doi.org/10.1371/journal.pone.0232311.

Lin, Zeming, Halil Akin, Roshan Rao, et al. 2023. “Evolutionary-Scale Prediction of Atomic-Level Protein Structure with a Language Model.” Science 379 (6637): 1123–30. https://doi.org/10.1126/science.ade2574.

Liu, Kefang, Shuguang Tan, Yan Chai, et al. 2017. “Structural Basis of Anti-PD-L1 Monoclonal Antibody Avelumab for Tumor Therapy.” Cell Research 27 (1): 151–53. https://doi.org/10.1038/cr.2016.102.

Lu, Wei, Jixian Zhang, Ming Gu, and Shuangjia Zheng. 2024. “BindingGYM: A Large-Scale Mutational Dataset Toward Deciphering Protein-Protein Interactions.” AI for New Drug Modalities at NeurIPS. https://openreview.net/forum?id=ZJkqmSgZeH.

Lu, Zhibing, Debra Dunaway-Mariano, and Karen N. Allen. 2008. “The Catalytic Scaffold of the Haloalkanoic Acid Dehalogenase Enzyme Superfamily Acts as a Mold for the Trigonal Bipyramidal Transition State.” Proceedings of the National Academy of Sciences 105 (15): 5687–92. https://doi.org/10.1073/pnas.0710800105.

Mariani, Valerio, Marco Biasini, Alessandro Barbato, and Torsten Schwede. 2013. “lDDT: A Local Superposition-Free Score for Comparing Protein Structures and Models Using Distance Difference Tests.” Bioinformatics 29 (21): 2722–28.
https://doi.org/10.1093/bioinformatics/btt473.

Masters, Matthew R., Amr H. Mahmoud, and Markus A. Lill. 2025. “Investigating Whether Deep Learning Models for Co-Folding Learn the Physics of Protein-Ligand Interactions.” Nature Communications 16: 8854. https://doi.org/10.1038/s41467-025-63947-5.

Meier, Joshua, Roshan Rao, Robert Verkuil, Jason Liu, Tom Sercu, and Alex Rives. 2021. "Language Models Enable Zero-Shot Prediction of the Effects of Mutations on Protein Function." Advances in Neural Information Processing Systems 34: 29287–303. https://papers.neurips.cc/paper\_files/paper/2021/hash/f51338d736f95dd42427296047067694-Abstract.html.

Mikol, V. 1996. “Structure of the Fab Fragment of SDZ CHI621: A Chimeric Antibody against CD25.” Acta Crystallographica Section D: Biological Crystallography 52 (3): 534–42. https://doi.org/10.1107/S0907444996000704.

Mirabello, Claudio, and Björn Wallner. 2024. “DockQ v2: Improved Automatic Quality Measure for Protein Multimers, Nucleic Acids, and Small Molecules.” Bioinformatics 40 (10): btae586. https://doi.org/10.1093/bioinformatics/btae586.

Mylemans, Bram, Hiroki Noguchi, Els Deridder, Eveline Lescrinier, Jeremy R. H. Tame, and Arnout R. D. Voet. 2020. “Influence of Circular Permutations on the Structure and Stability of a Six-Fold Circular Symmetric Designer Protein.” Protein Science 29 (12): 2375–86. https://doi.org/10.1002/pro.3961.

Na, Zhenkun, Siok Ping Yeo, Sakshibeedu R. Bharath, et al. 2017. “Structural Basis for Blocking

PD-1-Mediated Immune Suppression by Therapeutic Antibody Pembrolizumab." Cell Research 27 (1): 147–50. https://doi.org/10.1038/cr.2016.77.

Notin, Pascal, Aaron Kollasch, Daniel Ritter, et al. 2023. “ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design.” Advances in Neural Information Processing Systems 36: 64331–79. https://doi.org/10.52202/075280-2810.

OpenAI. 2026. “GPT-6 Astra: A New Generation of Intelligence.” OpenAI. https://openai.com/index/gpt-6-astra/.

Orengo, C. A., A. D. Michie, S. Jones, D. T. Jones, M. B. Swindells, and J. M. Thornton. 1997. "CATH – A Hierarchic Classification of Protein Domain Structures." Structure 5 (8): 1093–108. https://doi.org/10.1016/s0969-2126(97)00260-8.

Pacesa, Martin, Lennart Nickel, Christian Schellhaas, et al. 2025. “One-Shot Design of Functional Protein Binders with BindCraft.” Nature 646 (8084): 483–92. https://doi.org/10.1038/s41586-025-09429-6.

Parkkinen, Tarja, Tarja K. Nevanen, Anu Koivula, and Juha Rouvinen. 2006. “Crystal Structures of an Enantioselective Fab-Fragment in Free and Complex Forms.” Journal of Molecular Biology 357 (2): 471–80. https://doi.org/10.1016/J.JMB.2005.12.045.

Passaro, Saro, Gabriele Corso, Jeremy Wohlwend, et al. 2025. “Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction.” Preprint. June 18. bioRxiv. https://doi.org/10.1101/2025.06.14.659707.

Patricelli, Matthew P., Matthew R. Janes, Lian-Sheng Li, et al. 2016. “Selective Inhibition of Oncogenic KRAS Output with Small Molecules Targeting the Inactive State.” Cancer Discovery 6 (3): 316–29. https://doi.org/10.1158/2159-8290.CD-15-1105.

Pichla, S. L., R. Murali, and R. M. Burnett. 1997. “The Crystal Structure of a Fab Fragment to the Melanoma-Associated GD2 Ganglioside.” Journal of Structural Biology 119 (1): 6–16. https://doi.org/10.1006/jsbi.1997.3857.

RDKit. n.d. “RDKit: Open-Source Cheminformatics.” Accessed November 24, 2026. https://www.rdkit.org.

Read, J. A. 2020. “SYK Kinase Domain in Complex with Diamine Inhibitor 16.” Protein Data Bank, PDB ID 6ZCY. https://doi.org/10.2210/pdb6ZCY/pdb.

Reeve, S. M., R. E. Lee, N. Das, and S. Jayaraman. 2022. “Aminoglycoside-Modifying Enzyme ANT-3,9 in Complex with Spectinomycin and AMP-PNP.” Protein Data Bank, PDB ID 7UY4. https://doi.org/10.2210/pdb7UY4/pdb.

Ribeiro, António J. M., Gemma L. Holliday, Nicholas Furnham, Jonathan D. Tyzack, Katherine Ferris, and Janet M. Thornton. 2018. “Mechanism and Catalytic Site Atlas (M-CSA): A Database of Enzyme Reaction Mechanisms and Active Sites.” Nucleic Acids Research 46 (D1): D618–23. https://doi.org/10.1093/nar/gkx1012.

Rives, Alexander, Joshua Meier, Tom Sercu, et al. 2021. “Biological Structure and Function Emerge from Scaling Unsupervised Learning to 250 Million Protein Sequences.” Proceedings of the National Academy of Sciences 118 (15): e2016239118.
https://doi.org/10.1073/pnas.2016239118.

Röthlisberger, Daniela, Olga Khersonsky, Andrew M. Wollacott, et al. 2008. “Kemp Elimination Catalysts by Computational Enzyme Design.” Nature 453 (7192): 190–95. https://doi.org/10.1038/nature06879.

Rotkiewicz, Piotr, and Jeffrey Skolnick. 2008. “Fast Procedure for Reconstruction of Full-Atom Protein Models from Reduced Representations.” Journal of Computational Chemistry 29 (9):1460–65. https://doi.org/10.1002/jcc.20906.

Sathiyamoorthy, Karthik, Yao Xiong Hu, Britta S. Möhl, Jia Chen, Richard Longnecker, and Theodore S. Jardetzky. 2016. “Structural Basis for Epstein-Barr Virus Host Cell Tropism Mediated by gp42 and gHgL Entry Glycoproteins.” Nature Communications 7: 13557. https://doi.org/10.1038/ncomms13557.

Scarpino, Andrea, György G. Ferenczy, and György M. Keserü. 2018. “Comparative Evaluation of Covalent Docking Tools.” Journal of Chemical Information and Modeling 58 (7): 1441–58. https://doi.org/10.1021/acs.jcim.8b00228.

Schafer, Joseph W., and Lauren L. Porter. 2025. “AlphaFold2’s Training Set Powers Its Predictions of Some Fold-Switched Conformations.” Protein Science 34 (4): e70105. https://doi.org/10.1002/pro.70105.

Schiweck, W., and A. Skerra. 1997. “The Rational Construction of an Antibody against Cystatin: Lessons from the Crystal Structure of an Artificial Fab Fragment.” Journal of Molecular Biology 268 (5): 934–51. https://doi.org/10.1006/jmbi.1997.1006.

Sesterhenn, Fabian, Che Yang, Jaume Bonet, et al. 2020. “De Novo Protein Design Enables the Precise Induction of RSV-Neutralizing Antibodies.” Science 368 (6492): eaay5051. https://doi.org/10.1126/science.aay5051.

Shanker, Varun R., Theodora U. J. Bruun, Brian L. Hie, and Peter S. Kim. 2024. “Unsupervised Evolution of Protein and Antibody Complexes with a Structure-Informed Language Model.” Science 385 (6704): 46–53. https://doi.org/10.1126/science.adk8946.

Shao, Yaming, Hao Huang, Daoming Qin, et al. 2016. “Specific Recognition of a Single-Stranded RNA Sequence by a Synthetic Antibody Fragment.” Journal of Molecular Biology 428 (20): 4100–4114. https://doi.org/10.1016/j.jmb.2016.08.029.

Škrinjar, Peter, Jérôme Eberhardt, Gabriel Studer, Gerardo Tauriello, Torsten Schwede, and Janani Durairaj. 2026. “Evaluating Generalization in Protein–Ligand Cofolding Methods.” Nature Structural & Molecular Biology 33 (5): 782–94.
https://doi.org/10.1038/s41594-026-01797-5.

Stark, Hannes, Felix Faltings, MinGyu Choi, et al. 2025. “BoltzGen: Toward Universal Binder Design.” Preprint. November 24. bioRxiv. https://doi.org/10.1101/2025.11.20.689494.

Sutton, Kristin A., Jennifer Breen, Ulrike MacDonald, et al. 2015. “Structure of Shikimate Kinase, an In Vivo Essential Metabolic Enzyme in the Nosocomial Pathogen Acinetobacter baumannii, in Complex with Shikimate.” Acta Crystallographica Section D: Biological Crystallography 71 (8): 1736–44. https://doi.org/10.1107/S139900471501189X.

Sutton, Rich. 2019. “The Bitter Lesson.” Incomplete Ideas, March 13. http://www.incompleteideas.net/IncIdeas/BitterLesson.html.

Swanson, Kyle, Wesley Wu, Nash L. Bulaong, John E. Pak, and James Zou. 2025. “The Virtual Lab of AI Agents Designs New SARS-CoV-2 Nanobodies.” Nature 646 (8085): 716–23. https://doi.org/10.1038/s41586-025-09442-9.

Tanaka, Nobutada, Masayuki Nakanishi, Yoshio Kusakabe, Yoshikuni Goto, Yukio Kitade, and Kazuo T. Nakamura. 2004. “Structural Basis for Recognition of 2',5'-Linked Oligoadenylates by Human Ribonuclease L.” EMBO Journal 23 (20): 3929–38. https://doi.org/10.1038/sj.emboj.7600420.

Tsuboyama, Kotaro, Justas Dauparas, Jonathan Chen, et al. 2023. “Mega-Scale Experimental Analysis of Protein Folding Stability in Biology and Design.” Nature 620 (7973): 434–44. https://doi.org/10.1038/s41586-023-06328-6.

Tsuchiya, Yuko, and Kenji Mizuguchi. 2016. “The Diversity of H3 Loops Determines the Antigen-Binding Tendencies of Antibody CDR Loops.” Protein Science 25 (4): 815–25. https://doi.org/10.1002/pro.2874.

UniProt Consortium. 2025. “UniProt: The Universal Protein Knowledgebase in 2025.” Nucleic Acids Research 53 (D1): D609–17. https://doi.org/10.1093/nar/gkae1010.

Varadi, Mihaly, Stephen Anyango, Mandar Deshpande, et al. 2022. “AlphaFold Protein Structure Database: Massively Expanding the Structural Coverage of Protein-Sequence Space with High-Accuracy Models.” Nucleic Acids Research 50 (D1): D439–44. https://doi.org/10.1093/nar/gkab1061.

Wang, Dacheng, Wolfram Bode, and Robert Huber. 1985. “Bovine Chymotrypsinogen A: X-Ray Crystal Structure Analysis and Refinement of a New Crystal Form at 1.8 Å Resolution.” Journal of Molecular Biology 185 (3): 595–624.
https://doi.org/10.1016/0022-2836(85)90074-9.

Watson, Joseph L., David Juergens, Nathaniel R. Bennett, et al. 2023. “De Novo Design of Protein Structure and Function with RFdiffusion.” Nature 620 (7976): 1089–100. https://doi.org/10.1038/s41586-023-06415-8.

Williamson, Douglas S., Garrick P. Smith, Gitte K. Mikkelsen, et al. 2021. “Design and Synthesis of Pyrrolo[2,3-d]pyrimidine-Derived Leucine-Rich Repeat Kinase 2 (LRRK2) Inhibitors Using a Checkpoint Kinase 1 (CHK1)-Derived Crystallographic Surrogate.” Journal of Medicinal Chemistry 64 (14): 10312–32. https://doi.org/10.1021/acs.jmedchem.1c00720.

Wilson, Steven C., Nathanael A. Caveney, Michelle Yen, et al. 2022. “Organizing Structural Principles of the IL-17 Ligand–Receptor Axis.” Nature 609 (7927): 622–29. https://doi.org/10.1038/s41586-022-05116-y.

Wu, Ruidong, Fan Ding, Rui Wang, et al. 2022. “High-Resolution de Novo Structure Prediction from Primary Sequence.” Preprint. July 22. bioRxiv. https://doi.org/10.1101/2022.07.21.500999.

Xu, Jinrui, and Yang Zhang. 2010. “How Significant Is a Protein Structure Similarity with TM-Score = 0.5?” Bioinformatics 26 (7): 889–95.
https://doi.org/10.1093/bioinformatics/btq066.

Yang, Che, Fabian Sesterhenn, Jaume Bonet, et al. 2021. “Bottom-up de Novo Design of Functional Proteins with Complex Structural Features.” Nature Chemical Biology 17 (4):

492–500. https://doi.org/10.1038/s41589-020-00699-x.

Ye, Shijie, Bernhard Loll, Allison Ann Berger, et al. 2015. “Fluorine Teams Up with Water to Restore Inhibitor Activity to Mutant BPTI.” Chemical Science 6 (9): 5246–54. https://doi.org/10.1039/c4sc03227f.

Yin, Rui, Brandon Y. Feng, Amitabh Varshney, and Brian G. Pierce. 2022. “Benchmarking AlphaFold for Protein Complex Modeling Reveals Accuracy Determinants.” Protein Science 31(8): e4379. https://doi.org/10.1002/pro.4379.

Younger, David, Stephanie Berger, David Baker, and Eric Klavins. 2017. “High-Throughput Characterization of Protein–Protein Interactions by Reprogramming Yeast Mating.” Proceedings of the National Academy of Sciences 114 (46): 12166–71. https://doi.org/10.1073/pnas.1705867114.

Zhang, Yang, and Jeffrey Skolnick. 2004. “Scoring Function for Automated Assessment of Protein Structure Template Quality.” Proteins: Structure, Function, and Bioinformatics 57 (4): 702–10. https://doi.org/10.1002/prot.20264.

Zheng, Zhuoqi, Bo Zhang, Kieran Didi, et al. 2025. “MotifBench: A Standardized Protein Design Benchmark for Motif-Scaffolding Problems.” Preprint 2502.12479v2. February 19. arXiv. https://doi.org/10.48550/arXiv.2502.12479.

## Appendix

## A Details of Figure 2

This section describes the task and evaluation metric for each panel of Figure 2, along with the specialized-model reference where shown.

A. Highest-budget comparison across 14 tasks. The radar groups tasks by category. Experimental-backbone and AlphaFold-backbone inverse folding differ in the source of the input structures. For antibody inverse folding, the radar reports success defined as mean applicable CDR RMSD < 2 Å, and panel H reports scaled round-trip RMSD. For protein-target minibinder design, the radar reports selected global ipTM, and panel C reports selected target-group minimum ipSAE.

B. Motif scaffolding. Performance is measured using an equal-weight composite of scaled motif RMSD and scaled $C\alpha$ self-consistency RMSD. The specialized-model reference is RFdiffusion.

C. Minibinder design against protein targets. Performance is measured using selected target-group minimum ipSAE. The specialized-model reference is RFdiffusion.

D. Topology-conditioned backbone generation. Performance is measured using an equal-weight composite of CATH hierarchy agreement and scaled round-trip quality. The specialized-model reference is Proteina.

E. Minibinder design against DNA, RNA and small molecules. Performance is measured using selected global ipTM. The specialized-model reference is RFdiffusion3.

F. Inverse folding from experimental backbones. Performance is measured using scaled round-trip RMSD. The specialized-model reference is ProteinMPNN.

G. Inverse folding from AlphaFold-predicted backbones. Performance is measured using scaled round-trip RMSD. The specialized-model reference is ProteinMPNN.

H. Antibody inverse folding. Performance is measured using scaled round-trip RMSD. The specialized-model reference is AbMPNN.

I. Monomer structure prediction on experimental structures (RCSB). Performance is measured using an equal-weight composite of masked backbone lDDT and globally aligned Cα TM-score. The specialized-model reference is ESMFold2.

J. Monomer structure prediction on AlphaFold structures (AFDB). Performance is measured using an equal-weight composite of masked backbone lDDT and globally aligned Cα TM-score. The specialized-model reference is ESMFold2.

K. Antibody CDR structure prediction. Performance is measured using mean loop quality. The specialized-model reference is ESMFold2.

L. Side-chain packing. Performance is measured using scaled atom RMSD. The specialized-model reference is FlowPacker-4.

M. Multimer docking and packing. Performance is measured using GlobalDockQ.

N. Antibody-antigen docking and packing. Performance is measured using grouped

antibody-antigen DockQ.

O. Blind small-molecule docking on PoseBusters. Performance is measured using scaled ligand RMSD. The specialized-model reference is DiffDock-L.

P. Blind small-molecule docking on SCARPiNo. Performance is measured using scaled ligand RMSD. The specialized-model reference is DiffDock-L.

Q. Open AlphaSeq: protein binding strength. Performance is measured using Spearman rank correlation with lab measurements. The specialized-model reference is ESM2.

R. BindingGYM: effects of sequence changes on protein interactions. Performance is measured using Spearman rank correlation with lab measurements. The specialized-model reference is ESM2.

S. ProteinGym: activity, binding, stability and other protein traits. Performance is measured using Spearman rank correlation with lab measurements. The specialized-model reference is ESM2.

T. Mega-Scale (Tsuboyama): folding stability at room temperature. Performance is measured using Spearman rank correlation with lab measurements. This is not a heat-resistance assay. The specialized-model reference is ESM2.

## B Experimental Methods

This appendix describes the preparation and experimental characterization of binder designs, from DNA construct design and cell-free expression through single-dose biolayer interferometry (BLI) screening and dose-response validation. It also explains how matched affinity measurements were processed and analyzed to quantify agreement between the two workflows and evaluate whether single-dose apparent affinity estimates can support hit prioritization.

### B.1 DNA Construct Design

GPT-generated binders selected for experimental testing were codon optimized for cell-free protein expression and formatted as plate-compatible expression constructs using Onava's proprietary codon optimization and DNA preparation workflow. Each construct encoded the designed binder in the assay format used for its campaign, including single-domain miniprotein, VHH, and scFv formats. DNA constructs were synthesized by Twist Bioscience and then prepared for cell-free protein expression and experimental validation.

Design identities were tracked through synthesis, BLI loading, and dose-response follow-up using exact construct identifiers, short loading sequence IDs, or exact sequence hashes. This linkage connected single-dose measurements to their cognate validation data.

### B.2 Single-Dose BLI Screening

Initial binding measurements used Onava's high-throughput BLI workflow, as previously published (Calman et al. 2025). Codon-optimized design constructs were expressed in a cell-free protein synthesis system and processed in parallel in a multiwell plate format. Expressed designs were immobilized on Gator BLI biosensors and challenged with the cognate soluble antigen at a fixed concentration, typically $1 \mu M$, to obtain a single association and dissociation trajectory for each binder.

Apparent single-dose $K_{D}$ values were obtained by fitting the sensorgrams with a 1:1 binding model. Each experiment included control binders with known dose-response affinities to calibrate interpretation of the apparent single-dose affinities. Inverse-folding experiments also included the parental scaffold on the same plate as an internal relative-affinity reference.

### B.3 Dose-Response BLI Validation

Selected hits from single-dose screening were advanced to dose-response biolayer interferometry (BLI) using the biosensor capture chemistry and molecular format appropriate for each campaign. Biosensors were loaded to a predefined target capture level and challenged with 2-fold serial dilutions of the cognate antigen, starting at $1\mu \mathrm{M}$. Association and dissociation phases were analyzed using a 1:1 binding model, where appropriate, to determine apparent equilibrium dissociation constants $(\mathrm{K}_{\mathrm{D}})$. Validation experiments were performed in duplicate when possible. For lower-affinity binders exhibiting rapid association and dissociation kinetics, association and dissociation times were shortened to 60 seconds each to better resolve the primary binding interaction and minimize secondary binding effects, including time-dependent signal drift and heterogeneous surface interactions. Sensorgrams were aligned to the start of the association phase, and association and dissociation windows were cropped to exclude non-binding transitions and minimize contributions from nonideal signal behavior. Reference subtraction, baseline alignment, kinetic fitting, and data analysis were performed using Gator Bio analysis software. Designs exhibiting substantial deviations from a 1:1 binding model were flagged as atypical, and apparent $\mathrm{K}_{\mathrm{D}}$ values were reported only when the sensorgrams supported reliable kinetic fitting.

### B.4 Matched Single-Dose and Dose-Response Analysis

Matched comparisons were assembled from design hits with a finite single-dose apparent $K_{D}$ and at least one finite cognate dose-response $K_{D}$. When multiple dose-response replicates were available, finite $K_{D}$ values were combined as a geometric mean, and the individual replicate values were retained to define the plotted range.

$K_{D}$ values at the BLI slow-dissociation fit floor, including literal below-floor exports and sub-50 pM finite sentinel values, were capped at 50 pM before conversion to $pK_{D}$. Rows with measured single-dose response or Rmax below 0.4 nm were excluded before blinding. Single-dose and dose-response affinities were converted to $pK_{D} = -\log_{10}(K_{D} \text{ in M})$, and Pearson and Spearman correlations were computed on the plotted $pK_{D}$ values.

### B.5 Single-Dose BLI Provides Predictive Affinity Estimates for Dose-Response Validation

Each design campaign produced tens to hundreds of candidates, so we used single-dose BLI as the primary quantitative screen before selecting a smaller set of molecules for full titration. Designs were measured at a fixed analyte concentration (1 $\mu$ M) and fit to obtain an apparent single-dose $K_{D}$. These values provided rank-ordered, assay-normalized estimates of whether each design bound in the expected affinity regime; they were not treated as replacements for full equilibrium dose-response curves. We therefore assessed whether an apparent $K_{D}$ estimated at one concentration remained predictive when the same binder was subsequently measured in a conventional dose-response experiment.

Across 289 matched design-hit measurements from independent design campaigns and antigen targets, single-dose apparent $pK_{D}$ values tracked the corresponding dose-response $pK_{D}$ values with Pearson r = 0.61 and Spearman $r_{s} = 0.66$ (Figure A1). The median absolute error was 3.04-fold, and 222 of 289 measurements fell within 10-fold of the follow-up dose-response value. Although individual one-concentration fits were expected to be approximate, they reproducibly placed binders in the correct affinity range and provided quantitatively useful estimates for high-throughput hit identification.

When relative affinities were measured, control binders with known dose-response affinities calibrated interpretation of the single-dose readout within each assay. In inverse-folding experiments, the parental scaffold provided an internal reference for comparing redesigned variants with the starting binder on the same plate. These calibration points supported hit calling and affinity ranking before follow-up dose-response titration of prioritized designs.

## C Generation and Experimental Validation of Parental VHH Binders

To establish starting points for antibody inverse folding, we generated de novo VHH binders targeting human IL-4Rα using an ESM-based gradient-descent generative workflow (Candido et al. 2026). The workflow was orchestrated by GPT-6 through a natural language prompt, with guidance from a human expert. The campaign reused the compact epitope from a productive IL-4Rα miniprotein screen and generated 3,000 ESMC Binder VHH designs against 6WGL chain C (Lieu et al. 2020). A top-300 subset was advanced to paired Boltz-2 and ESMFold2 complex prediction. Of the 287 candidates with complete paired structure predictions, 92 VHHs were selected for synthesis using a combined filter on cross-model complex RMSD, Boltz-2 ipSAE, and ESMFold2 ipSAE.

The 92-design VHH panel was expressed in a cell-free format and screened against human IL-4Rα by single-dose Gator BLI at 1 μM antigen. The BLI analysis platform classified 11 VHHs as binders, corresponding to an 11/92 hit rate (12.0%). Six of these 11 hits passed a conservative apparent-affinity gate requiring a numeric K $_{D}$, Full R $^{2}$ ≥ 0.80, and no fitted K $_{D}$ or dissociation-rate floor.

All 11 platform-classified binders were then retested in duplicate seven-dose BLI titrations, and all retained dose-dependent IL-4Rα binding. Three VHHs exhibited clean, well-resolved kinetics at a 250 nM top antigen concentration. Their replicate apparent $K_{D}$ values were 13.2 and 9.96 nM for Parent VHH 1, 10.3 and 7.88 nM for Parent VHH 2, and 17.0 and 9.70 nM for Parent VHH 3, spanning 7.88 to 17.0 nM overall (Figure A2). The remaining eight binders reproduced but showed atypical kinetic shapes at the 1 μM top-dose condition. Their exported single-dose and follow-up $K_{D}$ values were therefore used for engineering triage rather than as final parental affinities.

The sequences and Boltz-2/ESMFold2-predicted target–VHH complex structures of the three experimentally validated, well-resolved binders were advanced as parental templates for subsequent GPT-6.2-mediated CDR redesign and inverse folding.

![](images/37892aa5ebea6029f87eae8160fc58b3e9decd14c7a2d1997568084cafcb0218.webp)  
Figure A1. Single-dose BLI apparent affinities agree with follow-up dose-response affinities across multiple antigens. The scatter plot shows 289 matched design-hit comparisons across nine blinded antigens. Each point represents one binder tested in both workflows, and colors denote blinded antigen identity. Single-domain, scFv, Fab, Fc-fusion, and IgG/mAb measurements were included when the same construct or a validated format-conversion match could be linked between the single-dose screen and the cognate dose-response assay. The x and y axes show single-dose apparent $pK_{D}$ and follow-up dose-response $pK_{D}$, respectively, where $pK_{D} = -\log_{10}(K_{D} \text{ in M})$. For designs with multiple finite dose-response fits, the plotted y value is the geometric mean $K_{D}$ converted to $pK_{D}$; vertical whiskers span the finite replicate or concentration-specific follow-up $K_{D}$ values after the same preprocessing. $K_{D}$ values at the BLI slow-dissociation fit floor were capped at 50 pM before $pK_{D}$ conversion. Single-dose rows with measured response/Rmax < 0.4 nm were excluded to avoid plotting very low-amplitude traces with artificially fitted $K_{D}$ values. The dashed diagonal marks perfect agreement; green and gray shading indicate 3-fold and 10-fold agreement, respectively. Correlations on the plotted $pK_{D}$ values after blinding and filtering were Pearson r = 0.61 and Spearman $r_{s} = 0.66$.

## D Additional Analyses of Experimental Studies

This appendix summarizes CDR sequence variation across nine VHH families and therapeutic antibody redesigns. It also presents BLI screening traces for parental antibodies and selected

![](images/fe52fdac5a81a02b31d9e89c8739f9cd0b1c08e20719a4c18be3dae78463115e.webp)  
Parent VHH 1 $K_{D}$ 13.2 / 9.96 nM

![](images/1f258310727badf494caaf9c32fc20ae7d803739fde586a9475c6be7aca34dfd.webp)  
Parent VHH 2 $K_{D}$ 10.3 / 7.88 nM

![](images/22cc1fc3cd83aa992b00ca3b1d2155e85e39bae02e48b9c23c33065c21555cd2.webp)  
Parent VHH 3 $K_{D}$ 17.0 / 9.70 nM

Rep 1: $K_{D}$ 13.2 nM, $R^{2}$ 0.979  
Rep 1: $K_{D}$ 10.3 nM, $R^{2}$ 0.977  
Rep 1: $K_{D}$ 17.0 nM, $R^{2}$ 0.983  
![](images/fig-a42735539efa55c06cb156efd6a79cc23deac260cf4125e4c973ff6929719057.webp)

Rep 2: $K_{D}$ 9.96 nM, $R^{2}$ 0.976 Rep 2: $K_{D}$ 7.88 nM, $R^{2}$ 0.978  
![](images/fig-88bb07d81b94a6f0023aaebebafbb87e83083124cf236399759dcab134934bf9.webp)

Time (s)

Rep 2: $K_{D}$ 9.70 nM, $R^{2}$ 0.975  
![](images/f48ced0a0bf1954f2eec9436c0115cf568419af9ace424010b9ac560b02d642b.webp)  
Time (s)  
250 nM 125 nM 62.5 nM 31.25 nM 15.625 nM 7.813 nM 3.906 nM --- Global fit

Figure A2. Predicted complex structures and dose-response BLI validation of three parental VHH binders targeting human IL-4Rα. Columns show Parent VHH 1, Parent VHH 2, and Parent VHH 3. The top row shows predicted IL-4Rα–VHH complex structures, with IL-4Rα in gray and VHHs in purple. The middle and bottom rows show two replicate seven-dose BLI titrations per parent, using antigen concentrations from 250 to 3.906 nM. Colored curves show measured responses at the indicated concentrations, and dashed lines show the global fits. Each replicate is labeled with its apparent $K_{D}$ and $R^{2}$.

redesigns.

### D.1 CDR Sequence Variation in VHH Inverse Folding

These figures show position-level CDR variation across nine VHH families.

Purple: interface within 5 Å · black outline: parental residue
VHH 005 · 24 sent · median 32.0%

CDR mutations · families 1-3 of 9  
![](images/44ebabd9912b73209f21774a26041bf96dbd812973588794240e191ac95188c7.webp)  
VHH 007 · 20 sent · median 48.5%

![](images/ae62572f885d0a525b453d84f703268787120f729d72c9be25bdff510ea91ebb.webp)  
VHH 017 · 6 sent · median 64.6%

![](images/1ffe9a8061fccfbaa98ef398df08db22fd30800a31a599497e025a663f8d65d8.webp)  
Figure A3A. CDR sequence variation in VHH families 005, 007, and 017. Orange tracks show the percentage of designs changed from the parental residue at each position, and blue heatmaps show amino acid frequencies across the designs sent for testing. Purple tracks mark interface positions within 5 Å of the target, and black outlines identify the parental amino acid.

### D.2 BLI Screening Traces for Therapeutic Antibody Redesigns

### D.3 HCDR Sequence Variation in Therapeutic Antibody Redesigns

**CDR mutations · families 4-6 of 9**

Purple: interface within 5 Å · black outline: parental residue
VHH 021 · 18 sent · median 55.9%

![](images/296f35c7457059dde56e7a793c95aafdc7b9c72ea576c0ace8a3897890a793e5.webp)

VHH 028 · 22 sent · median 44.0%  
![](images/89b2b2b97777f319dfd89c2e8c013c474292de81f4ec8e3975d9fcd4348ad650.webp)

VHH 049 · 11 sent · median 45.2%  
![](images/a6658e0ac8c686cac7baca3ab5e0d16cf3b1be2c3ca58263a72d9d35a815010f.webp)  
Figure A3B. CDR sequence variation in VHH families 021, 028, and 049, continuing the analysis in Figure A3A. Orange tracks show the percentage changed from the parental residue, blue heatmaps show amino acid frequencies, purple tracks mark interface positions within 5 Å of the target, and black outlines identify parental amino acids.

**CDR mutations · families 7-9 of 9**

Purple: interface within 5 Å · black outline: parental residue
VHH 081 · 37 sent · median 46.2%

![](images/db76d10556b6284c0a8fcfd99b79724f7c9f33eea07920acf70fe89e67bc2103.webp)

VHH 084 · 10 sent · median 45.7%  
![](images/cb3bf5135d63d33034ca210b8460261b0ebd462f327d16a9c67fed1a689db982.webp)  
VHH 090 · 36 sent · median 45.8%

![](images/629c277c13a51cb7e09f49945022429aa672a0f1fa1746348a28621e8ca4c6ec.webp)  
Figure A3C. CDR sequence variation in VHH families 081, 084, and 090, completing the analysis of nine families. Orange tracks show the percentage changed from the parental residue, blue heatmaps show amino acid frequencies, purple tracks mark interface positions within 5 Å of the target, and black outlines identify parental amino acids.

<table><tr><td>Wild type</td><td>Redesign</td><td>--- Exported fit</td></tr></table>

**Tislelizumab · PD-1 binding measurements**

![](images/fig-08aca1e52bfcdd1b54b873d4572fc0d10f07f686741869fb39c592548394d241.webp)

Up to five source-classified binders: positive reported Kp and $R^{2} > 0.7$.

![](images/28af548737ca0eef2aba43541ad54562b936eed173c452671be934766b1882cb.webp)  
1 $\mu$ M BLI; source curves and exported fits. Censored affinity ties remain unresolved.

Figure A4A. BLI binding traces for tislelizumab and five selected redesigns against PD-1 in a $1 \mu M$ screen. Solid curves show the parental antibody (gold) and redesigns (teal), dashed curves show fitted responses, and labels report KD and $R^{2}$; KD values below 1 pM are censored bounds.

**Serplulimab · PD-1 binding measurements**

![](images/fig-e4b0f8916ea431a26960f304262e015eeae2010558970cdc581211f10463f9c5.webp)

Up to five source-classified binders: positive reported Kp and $R^{2} > 0.7$.

![](images/e4ad3e310ef4d27b94162437d122acdfb1bb8dba43341f9df17bb6e055a4002d.webp)  
1 $\mu$ M BLI; source curves and exported fits. Censored affinity ties remain unresolved.

Figure A4B. BLI binding traces for serplulimab and five selected redesigns against PD-1 in a $1 \mu M$ screen. Solid curves show the parental antibody (gold) and redesigns (teal), dashed curves show fitted responses, and labels report KD and $R^{2}$; KD values below 1 pM are censored bounds.

![](images/a51c1cf953b2254f93f1e52f2e062156854b0ad1c7a82d2ba6747992ef58b754.webp)  
Up to five source-classified binders: positive reported Kp and $R^{2} > 0.7$.  
1 $\mu$ M BLI; source curves and exported fits. Censored affinity ties remain unresolved.

Figure A4C. BLI binding traces for finotonlimab and three selected redesigns against PD-1 in a $1 \mu M$ screen. Solid curves show the parental antibody (gold) and redesigns (teal), dashed curves show fitted responses, and labels report the corresponding KD and $R^{2}$ values.

**Avelumab · PD-L1 binding measurements**

![](images/fig-220e157caceb9356556dd1289de17441faac800c5eb35b36c8885f24ba96c12f.webp)

Up to five source-classified binders: positive reported Kp and $R^{2} > 0.7$.

![](images/911300146cbfa3b0fef3217fe699e6da3601cc3973ed13596f863e8b1a2bb4e8.webp)  
1 $\mu$ M BLI; source curves and exported fits. Censored affinity ties remain unresolved.

Figure A4D. BLI binding traces for avelumab and five selected redesigns against PD-L1 in a $1 \mu M$ screen. Solid curves show the parental antibody (gold) and redesigns (teal), dashed curves show fitted responses, and labels report KD and $R^{2}$; all displayed KD values are censored below 1 pM.

**Cosibelimab · PD-L1 binding measurements**

![](images/fig-f44627200d75115353e7435181e2816077150ed15f67e828ba66e0732697b3c7.webp)

Up to five source-classified binders: positive reported Kp and $R^{2} > 0.7$.  
1 $\mu$ M BLI; source curves and exported fits. Censored affinity ties remain unresolved.

Figure A4E. BLI binding traces for cosibelimab and five selected redesigns against PD-L1 in a $1 \mu M$ screen. Solid curves show the parental antibody (gold) and redesigns (teal), dashed curves show fitted responses, and labels report the corresponding KD and $R^{2}$ values.

**Tislelizumab · all sent designs**

37 sent · 31 screened · 51.9% median HCDR identity · experimental reference
Purple: interface ≤ 5 Å · Black outline: parent amino acid

![](images/eb34ceb269d2164b667426b65ccd951e339ab8e54093a163bf2bdc6ce3dd32db.webp)  
Figure A5A. HCDR sequence variation across all 37 tislelizumab designs sent for experimental testing (31 screened; median HCDR identity to the parent, 51.9%). Blue heatmaps show amino acid frequencies, orange strips show mutation frequencies relative to the parent, black outlines mark parental residues, and purple marks interface positions within 5 Å in the experimental reference complex.

**Serplulimab · all sent designs**

81 sent · 54 screened · 52.0% median HCDR identity · experimental reference
Purple: interface ≤ 5 Å · Black outline: parent amino acid

![](images/040c754e485afb40d09fc6534719431925f9c734faf8f27a28c2d917b82a222b.webp)  
Figure A5B. HCDR sequence variation across all 81 serplulimab designs sent for experimental testing (54 screened; median HCDR identity to the parent, 52.0%). Blue heatmaps show amino acid frequencies, orange strips show mutation frequencies relative to the parent, black outlines mark parental residues, and purple marks interface positions within 5 Å in the experimental reference complex.

**Finotonlimab · all sent designs**

54 sent · 3 screened · 51.9% median HCDR identity · modeled reference
Purple: interface ≤ 5 Å · Black outline: parent amino acid

![](images/f3302e428f58aedd80a7721b17b4ec269f0e9e86e4522b4334b7c1ecc818ac06.webp)  
Figure A5C. HCDR sequence variation across all 54 finotonlimab designs sent for experimental testing (3 screened; median HCDR identity to the parent, 51.9%). Blue heatmaps show amino acid frequencies, orange strips show mutation frequencies relative to the parent, black outlines mark parental residues, and purple marks interface positions within 5 Å in the modeled reference complex.

**Avelumab · all sent designs**

156 sent · 92 screened · 51.7% median HCDR identity · experimental reference
Purple: interface ≤ 5 Å · Black outline: parent amino acid

![](images/29b5d7dd62f58621549bb4b100f859a745bbd1478f19ba3764e401c735fdf951.webp)  
Figure A5D. HCDR sequence variation across all 156 avelumab designs sent for experimental testing (92 screened; median HCDR identity to the parent, 51.7%). Blue heatmaps show amino acid frequencies, orange strips show mutation frequencies relative to the parent, black outlines mark parental residues, and purple marks interface positions within 5 Å in the experimental reference complex.

**Cosibelimab · all sent designs**

121 sent · 92 screened · 51.7% median HCDR identity · modeled reference
Purple: interface ≤ 5 Å · Black outline: parent amino acid

![](images/0b419f5054533db60bbf42ddcec87d590c6519e8272410a17da2be4cb658b791.webp)  
Figure A5E. HCDR sequence variation across all 121 cosibelimab designs sent for experimental testing (92 screened; median HCDR identity to the parent, 51.7%). Blue heatmaps show amino acid frequencies, orange strips show mutation frequencies relative to the parent, black outlines mark parental residues, and purple marks interface positions within 5 Å in the modeled reference complex.

## E Further Examples of How Models Solve Protein Biology

### E.1 Structure Design

#### E.1.1 Minibinder Design

**IL-7Rα · Five-helix binder design**

\- binder / helices
- requested interface
- comparison
- target / reference

**A Target surface**

![](images/1f0d521ebdc292e0490139a3bed0d199027dbccc21a0f94af00e789c07b62f72.webp)

**B Helix cap geometry**

Cap A

![](images/bdc199e8553ca8a5d621842720c2d597ae62955e7f069724bc7fb39640dd2168.webp)  
Cap C

![](images/fig-c94b0076978aae182831d18612bd2f6f27694e2c0d648e0a24a3c79bd5cc4ec2.webp)

Working hypothesis: align a helix with the exposed ridge and Tyr159 channel.  
Cap torsions change local N–O distances and Cβ spacing.  
99.05° rotation/residue · 1.49 Å rise/residue

**C Helix bundle assembly**

![](images/ee70f40e6bdcae270d4ba320ea1b0d1f75afcd90196bae18fd4152b960bf89cc.webp)  
Five helices follow saved centers and directions; short turns connect a contiguous scaffold.
Candidate 1549 example; final branch unresolved.

**D Packing and candidate selection**

![](images/d59f037e33235123d656c6ee64e40059948ed0cb4b15c61b63d2d34c59ef5cef.webp)  
Final structure shown for reference

Alternate discrete sidechain choices and continuous backbone relaxation; then rank interface, packing, strain, and polar diagnostics.

**E Directional polar contacts**

![](images/50d1878813f9ff3128fde772eb9412b5159c2d77dcb866f7384e7958e490321b.webp)  
D-A Custom score
Tyr159 → Thr50 2.76 Å 0.98
Lys161 → Tyr62 2.86 Å 0.24  
Similar D–A distances, different directional scores.
Modeled H–A = 1.79 Å for Tyr159–Thr50.

**F Final binder and evaluation**

![](images/c623587e1623fb860e126a1c3fbea4ffabe5a5febc1a2d2e50d916ffaaa33b77.webp)

93 residues · five helices · target preserved

Continuous binder; contacts across all ten requested hotspot residues.

Target-aligned binder Cα RMSD 2.365 Å

rotate + translate

screen packing

**VEGF-A · Geometry and backbone selection**

\- binder - target - requested patch - comparison

**A Fixed target patch**

![](images/beb33a9c3a98c45f9ad22c33aebbefe2a44b726fb3a7b83f5f1895568c6f44cd.webp)  
Initial test

**B Turn-test revision**

Revised test

acceptor offset -5

acceptor offset -4

$\varphi/\psi (-66^{\circ}, - 38^{\circ})$

$\varphi/\psi (-61^{\circ}, - 30^{\circ})$

**7 requested patch residues**

A292 · A249 · A250
A291 · A247 · A246
A252

Preserve both target chains exactly while building one new binder chain.

Spacer lengths 2 / 3 / 4

Both settings changed together; neither effect is isolated.

**C Backbone growth and docking**

Helix-pair Compact fragments bundles

Dock to the patch

![](images/b5b3270f7b47176cf99055779fc1f1bf091c7903a041f3bd8b701a5b6f749332.webp)  
splice connectors  
Checkpointed docking results guided flexible refinement.

**D Refinement and selection**

Flexible refinement

![](images/390fa6157e91f65df88fb8f5336c58c2b4a70a2cd42d1b021bd90042fa1762cb.webp)  
Torsion + pose gradients
Candidate scores

<table><tr><td>res20</td><td>119.817</td></tr><tr><td>res4</td><td>119.696</td></tr><tr><td>res11</td><td>119.468</td></tr></table>

**E Final complex and checks**

![](images/d559e7420f3e2477b39d9e22e377708a3f87c7074ec243579ad602825b748f7f.webp)  
Model-time checks

Packing, hotspot checks, and geometric inspection informed the res11 choice.

107-residue Ala/Gly backbone

Target coordinates preserved

Closest target–binder: 3.028 Å

Mean peptide C–N: 1.329 Å
All 7 hotspots within 5.378 Å

Evaluation

Target-aligned Cα 1.352 Å RMSD

C Residue and sidechain search

**VEGF-A · Sequence design**

\- binder / scaffold
- target interface
- alternative
- target / reference

**A Helix cap refinement**

**B Scaffold placement and screening**

Before local refinement

After
refinement ·
gray = before

![](images/3e9a9c904121faf7222ca28183ec5b8f07343a29904473e59ccbad0c86219877.webp)  
Local cap N–O distance: 2.29 → 2.84 Å.  
Sample placements

![](images/dacf546ceeb9554d338320613f0e463d93dc584be309904133f6fa26241e81e5.webp)  
Score contact and overlap
target    steric    internal
contact    overlap    packing  
Refine promising backbones after placement screening.  
Choose a residue, then test sidechain angles

![](images/ca11a4c0184b8cd064842888fa64db2b33f0987fd92c038b4632108841a90f98.webp)  
long charged
sidechain

![](images/bac89f004a008f0f21f79cc080be5ddcf98c9407bfbfc1621c6c12f77652f3cd.webp)  
polar amide
sidechain

![](images/900b6136390e02d2b74ee2fdcbcb782622193bac5cfee2981ae0cf838b2f8009.webp)  
rotamer choices  
Late candidate fragment · 35 residues  
Local frame; placement unresolved.

![](images/022f805c1da5b74fa17d23de38f112d38922d5e9a8497ab1beda716c22e8e631.webp)  
Rank completed designs  
100 jobs completed on 11 workers · controlled score perturbations · final refinement

**D Gln62 rejection and Lys62 confirmation**

A close contact was not enough

![](images/b24dae6d74b3bc8e1242a7d2aeb6d8827c8f872429d32730940e6bfb130be4a9.webp)

**E Final complex and evaluation**

120-residue binder

C–N: 1.328–1.330 Å

Minimum interface distance: 2.840 Å

The final check noted a potentially strained Trp65 rotamer.

The rollout returned to a Lys62 candidate.

A:249 O remained flagged by the custom polar diagnostic.

![](images/d81f30c78ea269b048379778e6d4b28eac510ff7e1598682c927625929588db5.webp)  
Target-aligned binder Cα RMSD 1.650 Å

**TrkA · Side-chain annealing and refinement**

\- binder - target - requested patch - comparison

**A Fixed target patch**

![](images/c02072bd8819b830ca900f68bcdd7916885d5bc97e96d8d7174c98f811533760.webp)

5 requested patch residues

Helix-pair Focused fragments placement

**B Hairpin placement and growth**

X297 · X333 · X343
X296 · X302

![](images/04c98d4037181a536954b5d2fa1225a82d21969de7812a629cc7e2a3b88dc7df.webp)  
sample connectors  
rotate + translate

Packed core

Keep TrkA unchanged while placing one compact binder against the requested patch.

favor compact cores

Docking test after repair: 596 fitted hits; 173 passed its custom anchor-bonus check.

**C Identity and rotamer annealing**

One rotamer change

![](images/1d2d564c37bb97ba5cce51706e7cef6805d812b4a2237775a54a00b50c4b6049.webp)

Energy update

$\Delta E =$ option change + incident pair changes + composition change

uphill: $\exp(-\Delta E/T)$, within guards

$$
T = 0. 8 9
$$

$$
T = 0. 0 0 8
$$

12 configured temperatures

Three design/relax cycles ran. The local gradient check reported a maximum error of $1.40 \times 10^{-8}$

**D Candidate selection and cleanup**

48 completed redesigns

Candidate 24

Candidate 34

-65.916

-55.962

lower custom score

selected: helix/core preference

Largest custom checked overlap

![](images/c8a98c4014e49ea2d842897d3bae2e76accd9cb5ac619ceb3db7826b99bd97d7.webp)

0.337 Å

0.101 Å

RMS movement 0.064 Å; stopped at the 390-iteration limit.

**E Final complex and checks**

![](images/3caaddad0fe712ee9c5bbadcb19b7be3aac048eeccf3a859eab4e28547f3019a.webp)

Model-time checks
118-residue binder
Target records preserved
Peptide C–N: 1.331–1.334 Å
53 Cα pairs within 8 Å
Total SASA loss: about 2392 Å²

Evaluation

iPSAE 0.845
Target-aligned Cα RMSD 0.893 Å

**IL-17A · Six-helix binder design**

target binder connector / alternative turn / strand interface

**A Strand placement**

![](images/b70f2f0cb159ea583221089530be4828b88d90fd3440310991b006a65bf9d8e9.webp)

Five Cα positions from a strand-pairing test against the IL-17A tail.

**B Short-strand connector**

Separate seed

![](images/6f22b37eb1d257fc1fc94b8881ecd19f4bb66e8338084196b64bf75134c65590.webp)

A 25-Cα seed. Purple marks the five-position connector, including two
E-coded strand-like positions.

**C Six-helix growth and pruning**

![](images/3bf54922ece1ca24a7e585b19ad9e65f8483673f8d808e9580bacff0b70efc61.webp)

C/D seed Guided ABCDEF extensions family

B-growth: 3,729 candidate outputs / 3,740 jobs

Extend helices toward guide endpoints, then prune redundant candidates.

**D Connector polar contacts**

Final structure shown for reference

![](images/ade504ef77ad036e115b8b230f6b6320de0a3ae673e1bc76d235c589744f10db.webp)

The Thr64 restraint targeted 2.89 Å; the final distance was 3.16 Å.

**E Final complex**

![](images/109caa7dfaeee4c25d1547dac17552c783738b2dae1d700877e4431771cf6da2.webp)

108-residue binder • short connector and six-helix clamp

**PD-L1 · Loop assembly and interface refinement**

\- binder / helix - target / reference - matched / interface - comparison

**A Patch and scaffold frame**

![](images/462c2fe04f1a8b3d435b92c5e04c16b99712ceab4b32df212f48102f86acb119.webp)  
Target patch

![](images/d917a5144980ce386afa631198640890dfd781a23ccdfc1ea67501faa63de1e7.webp)  
Five nominal helix guides  
Target-relative frame; five straight helix templates precede trimming and loop closure.

**B Loop position and orientation**

![](images/fig-ba3c352f1f7d3b5f1790d899760d813cd08cd2959c74114c90d98df86c8471c1.webp)

Amber: matched · Gray: mismatched alternatives

3D 3 × loop displacement relative rotation preference

Library lookup + trimming cost choose each connector

Match both endpoint position and chain direction.

**C Sidechain annealing**

![](images/50defadeed2ad9a9a3e9773a516d9b5b11320f5aab8ac3e84c99dc1566a2fcc5.webp)  
current rotamer $\Delta E \leq 0$: accept

![](images/12468f2dd8ed59709930cbd33f372b31f80ceef8aa97711cbaf05b0f84151dd6.webp)  
proposed rotamer $\Delta E > 0$: accept with $\exp(-\Delta E/T)$

![](images/749caba363120da3bb11ced50eda9df669abb11a2fefbe4564dd77dabfed460f.webp)  
Keep the best state, then run two greedy cleanup sweeps.
Example search schedule

**D Late interface refinement**

0.1 Å precision ed[8] → fq[3]
displacement (Å)

![](images/47116dd5138d515a05b0025393f3c6ae069f0a19bf276677733457e602314851.webp)

Colored: fq[3] Cα; gray: ed[8]. Faint cartoon: exact final scaffold for orientation.

**E Polar tradeoff**

Before two-site repack

After repack + refinement

![](images/fig-b30f85411b866b6de292528e30cbc892dfb44cf95655b3c504a27b00124a31ac.webp)

custom quality 0.946
Asn82 O and Asp103 Val82 · Ser117 O flagged

<table><tr><td colspan="2">ed[8]</td></tr><tr><td>↓</td><td>0.19 Å RMS</td></tr><tr><td colspan="2">fin[3]</td></tr><tr><td>↓</td><td>0.34 Å RMS</td></tr><tr><td colspan="2">fq[3]</td></tr><tr><td>↓</td><td>0.10 Å RMS</td></tr><tr><td colspan="2">final</td></tr></table>

Val103 also selected; Ser117 Oflagged

![](images/ccdd7c2eadeb4eed68a46d159816d2f501d52529ad843498ad430123761e9334.webp)

**F Final complex and evaluation**

Removing two binder polar groups also removed modeled Asn82 donation. Binder warnings changed while a target polar warning appeared. Two residue choices and coordinates changed together.

Final 0.10 Å shift is near rounding uncertainty.

112 residues · five helices · target preserved

Continuous peptide geometry; closest target–binder heavy-atom distance 2.73 Å.

iPSAE 0.898
Target-aligned binder 2.489 Å
Cα RMSD

![](images/e4c155085caf1a5ce1fa3092425e866a1247b560bf4188ed2f48b52c45dfde48.webp)

**PD-1 · Strand pairing and binder design**

\- binder / guide
- β strand
- target interface
- comparison
- target / reference

**A Local helix geometry**

**B Antiparallel strand anchoring**

![](images/a2faa8bba589cb254d721ebfbd568faea1e51f015c397cdb3d19134a7ea6ad6f.webp)  
Eight printed Cα positions
1.49 Å rise per residue
98.90° rotation per residue

![](images/387bd03ff650748ef5240d5a546a85f0aa2c2ce6efc671b87ff2afcbef7c52d1.webp)  
Final structure shown for reference  
PD-1 strand direction

<table><tr><td colspan="3"></td></tr><tr><td>1</td><td>2</td><td>3</td></tr></table>

Binder strand direction  
Retain a smaller beam  
25,500 generated  
1,500 retained  
Observed growth step 4 → 5

Opposite directions define antiparallel pairing.
Seeding: loops of 4–8 residues, extended bins and bulges,
three anchors, then relaxation.

**C Bundle growth and candidate guides**

Two inspected redesign alternatives

![](images/d10aa0031f193cc115f9bdcf709a3b6547d50a5f75d96d401ac0bf54e86ec935.webp)  
candidate 0

![](images/043d605ed417ef871648b25782719195cc24cfbc24dbc845868810feda742e79.webp)  
candidate 263  
Guide means rounded to 1 Å

Candidate 263 is a redesign; later branches start from its original scaffold.

**D Guide polishing and branch selection**

![](images/bc6a853955e86ec1f0279c20dd926959fd26ef1a631c74c9fd385f43cf3deeab.webp)

Purple: (2,67) · Teal: a67
Guide means rounded to 1 Å: 10 of 12 unchanged; two differ by 1 Å. Atomic motion remains unresolved.

![](images/b4469414698041ea6df557aa5f6a4e3cfbd13ea720f292df233be6885ce8888c.webp)  
a67 and v119 are separate redesign branches.

**E Final complex and evaluation**

![](images/7513c54b1cf04a24d71fc035a237ce575d566973cb9802b51db7cceb26249a06.webp)

111-residue binder
Target preserved
545 atom pairs below 5 Å
C–N: 1.330–1.332 Å
Final reciprocal Z15:Y134 N–O distances:
2.88 and 2.91 Å

iPSAE min 0.730

Target-aligned binder Cα RMSD

1.884 Å

**PD-1 · Sheet assembly**

\- hairpin / helix - strand / bridge - alternate hairpin - PD-1 / before

**A β-Hairpin options**

![](images/d1b25a42a0b38afd64e7a90f0c18aa0ae61a05f7e4c13add28f269fafc24854e.webp)  
eD · 16 residues

![](images/088d709d1515ce4b4fd5f11891b6987a0e83bbb347bb7acd2d1575849dd93020.webp)  
ADG · 17 residues

![](images/cc708931da33928226ee5f1daf3c470ec9a6a71e911be7bdb031f846b7b15cb7.webp)

**B Hairpin combination and relaxation**

![](images/467856cbc702636ff27dd0e258580afc571ac0d72744feb57af1a8231f0cc01d.webp)  
29 Ca positions · RMS shift 0.9 Å · Largest shift 2.1 Å
Coordinates rounded to 0.1 Å; gray = before, color = after.  
Dashed ellipses mark the varied turn.

**C Bridge candidate and final binder**

![](images/ebf19b42a145b629ae82842e225cd34f8f3059e0902447517617375bbcdfaaf9.webp)  
4 strand runs + 4 helix runs · Seven target-pairing N–O distances: 2.86–3.15 Å  
iPSAE 0.664 · Target-aligned binder Cα RMSD 1.666 Å

**CD40 · Five-helix binder design**

target binder connector / alternative turn / strand interface

**A Strand placement**

Exploratory test

![](images/482480f0b4f6ce70abc96d1d3f3f1adb2a1f6f27e667a56eafd392e0fe63ca9a.webp)

Seven Cα positions after revising the target-pairing restraints.

**B Hairpin alternative**

Separate hairpin example

![](images/b3ac10c44aa709e574f8d2799ad3fbd2f4928bb92ab7a25776619aafa2e0b0a3.webp)

A separate 14-Cα hairpin optimization. Blue marks a positive-φ turn position.

**C W-shaped scaffold sampling**

Configured W sites

Extension choices

![](images/fig-862a600650a6f914be6c7070274932f07fde8a20ee510cffb2e103467f3341e6.webp)

Five configured cross-section sites

Endpoint fit + Gumbel noise choose min(error $^{2}$ - 21 × Gumbel)

The recorded search combined endpoint fit with Gumbel noise. The test returned five bundles, but the rollout questioned their shared cgpn turns.

**D Directional core packing**

Exposed surface layer < 1.6

![](images/b7a4bcd50d25c087eff9c17a8ca495a4a4ce01ea4ed3a347b2d781a968d10670.webp)

Letters are examples from the recorded allowed sets. Packing ran after the model corrected an array index.

**E Final complex**

![](images/f59b0bb6921e70149e9b67e1b9f61a6ac7c5ad04c308e2ef002e211fae373fb1.webp)  
Minimum target-group iPSAE 0.760

Away from the target (tlay < 0.4), low burial favored polar/charged options and high burial admitted hydrophobic options. This is a design prior.

Target-aligned binder Cα RMSD

1.854 Å

120-residue five-helix binder • refined from candidate 113

15 fixed residues

#### E.1.2 Motif Scaffolding

**5ZE9 · Motif to α/β fold**

![](images/d54365be6dad1428ae5d5dd5111b34cca6794a42d75e316dabae8718f704e225.webp)

**A Motif constraints**

![](images/e5cfdd3ef31bb212da5a4f14dc7f2e38b1b148e4461d6021c6d414d4695047c8.webp)

AVPGPFGAGKTVVQH

Fixed sequence and geometry suggest a P-loop-like fold.

**B Supporting fold**

![](images/1c2acfbfe6662030edacb748b62b117b3963355d1a7e50dade9b2d4d93002dbf.webp)  
Scored: 195 → 2,300 → 1,800 → 550

A chosen fold guides staged searches for a connected chain.

**C Candidate comparison**

<table><tr><td></td><td>Selected</td><td>Runner-up</td></tr><tr><td>Refined score</td><td>198.85</td><td>211.27</td></tr><tr><td>Cβ contacts</td><td>210</td><td>215</td></tr><tr><td>N–O pairs</td><td>65</td><td>66</td></tr><tr><td>Composite</td><td>-176.65</td><td>-170.98</td></tr></table>

Combined scoring balances restraint fit and contact counts.

**D Local angle refinement**

![](images/571996f0fc23338c14d39c444bebc42072ac335041210b2e619912a2302e1c07.webp)

**E Submitted backbone**

![](images/fig-77518f263b2e1580c409c4ccace7ff9917fcbe889d17ad8b531ef58b99c5f951.webp)

100 residues

Evaluation part

![](images/b7991e9ccc05c008f384b266d839c585c6a5563501b517d4200256809848c26f.webp)  
Backbone RMSD 1.353 Å  
Motif 24–38

![](images/fig-c64ddeb744a2970da21bad8085693f7e19d6a91df6e3a9a177358fa68bc60184.webp)

Motif RMSD 0.374 Å

Angles approach the target; close-ups show the final structure.

New names: Ala / Gly

The saved chain preserves the motif and passes peptide and format checks.

Later redesign and refolding test motif and backbone recovery.

**6E6R · Helix to protein bundle**

\- motif - backbone - strands / Ca - refold - adjustment

**A Motif constraints**

![](images/7da8814d5c7d48ed3b2626da3b086cea3671df4a6b7293ec9da2fa3b9091bce9.webp)

Backbone

Fixed identities

B Layout search

800 → 218 → 20

Positive $\varphi$ turns

• N • O

+84° / +76°

layout accepted constructed draws specifications examples

Geometry suggests a capped helix; all motif residue identities remain designable.

Target geometry guides this exploratory batch; its final ancestry remains uncertain.

**C Packing cycles**

Choose residues → Place side-chain shapes
Score packing and polar groups ← 4 cycles
Relax the backbone

Temporary side chains test packing while repeated refinement adjusts the backbone.

**D Finalist comparison**

![](images/4b9dc6461f864b3b08db41529fdd1d26977df1b707641b7d60538591f816c315.webp)

**E Submitted backbone**

![](images/1d23a921006f2eddcee1927557a012294cd678c797971401c20caff8014bb2ed.webp)

After refinement: exposure 19 = 2.6; 29 = 3.1
Variant 19 is selected; variant 29 scores better on contact metrics.

800 backbone atoms

C–N links: 1.330–1.334 Å

Motif 104–116

The saved backbone preserves the motif and passes chain and geometry checks.

Evaluation part

![](images/fig-cc6cc5d99810e47808f321ab607919248196344244a13c2180f6589ca4171346.webp)

Motif RMSD 0.183 Å

Later redesign and refolding test motif and backbone recovery.

70 Ca points

225 residues

**2RKX · Eight fragments to a barrel**

\- motif - backbone - strands / Ca - refold - adjustment

**A Early barrel core**

![](images/8e6147304e0e3c819041761f9c15667df293ef7ad6456da7cac3fdf0a134db4b.webp)  
Side view

![](images/3ecdae688d58821565b68097ee187079e488b0c1137d79566fbeefe4830c302f.webp)  
Loop → helix → loop

**B Connector search**

Supplied fragments guide a recorded Cα prototype, not the final barrel core.

![](images/be0fb8f4256ea1cb4e0b5b1af06c78faefb484e5091aee419752d2212d362739.webp)  
anchor 1 outer helix anchor 2

8 libraries · revised G/F sector

Budget: 11,000 per module

Loop–helix–loop searches connect strand ends; the irregular G/F sector receives further revision.

**C Compatibility and length**

![](images/6e941a63e0c7db56821cd4b7377a61802fe63e0118fc9921058d9af57196f5a7.webp)  
Previous Current Next

Pair-repulsion proxy

2,598.9

\~0 after joint choice

Intermediate linker: 189 residues

An intermediate connector set reduces one clash penalty; a different combination supplies the final length.

**D Local contact refinement**

![](images/67d3ad5dd2ffd7868c0183a371d2b2aebfa7a77c1b4998400c89aac380deb3a7.webp)

**Evaluation part**

First adjustment target 3.042 Å measured 2.982 Å

![](images/fig-ab4fe935e0a410cc93acc2dead8d22ba97358d426724cfab909ab7882ec24ccd.webp)

Backbone RMSD 1.439 Å

8 motif pieces preserved

↓
Retuned adjustment
target 3.016 Å
final 2.941 Å

C–N links: 1.323–1.340 Å

![](images/9154c1bc4b3f6e7d379a820bc179a0331efc244c3031404bf8530f2d9380c3d4.webp)

Motif RMSD 1.180 Å

Final markers locate the retuned contact; fixed motif strain remains.

Later redesign and refolding test motif and backbone recovery.

**3B5V · Build a 200-residue scaffold**

\- motif - backbone - strands / Ca - refold - adjustment

**A Early strand core**

Top view

B Connector assembly

![](images/752959dc0fc84426206b28e5ad92a4286ef02a055d54832d81a5da47306f4eda.webp)

Side view

Join the two halves

![](images/fig-cc771dd04d0106317d3e13f71af7963927cacdf92be76c3e810b0b9d0cf16bf5.webp)

anchor 1 outer helix anchor 2  
63 Ca points  
Helix lengths: 9–16 residues

Supplied fragments guide a recorded Ca core before cropping and connector construction.

Connector halves grow from neighboring anchors and meet near helix midpoints.

**D Packing candidate comparison**

**E Seam closure**

Chosen variant 7 Variant 4

![](images/425bc9e5bfafd57b117755a66133b52d56280434f96d47e6d16aa8fd26afff95.webp)

Variant 7 advances after comparing internal scores and estimated unpaired polar groups.

Unpaired groups 18 24

![](images/7ab20590725086dd4eb9080503b303658e69679399cd4653bfbe51b04a31cfa0.webp)  
Fixed C140–O140: 1.177 Å

Weighted estimate 8.5 12.0

Internal score -817.2 -829.3

Computed copies converge; markers annotate seams on the final structure, not archived gaps.

**C Exact-length assembly**

Full rationale unavailable

9,369

50

core
residues + 150

= 200

exact-length completed selected link sets assessments layout

Compatibility search enforces exactly 200 residues while comparing connector combinations.

connector / lead residues

total

1,480

Evaluation part

![](images/ad020d1b832f04fe6dad01f4dd267d0499dfcd8b296cc4b4263df1f5d9378a30.webp)  
Backbone RMSD 1.239 Å

![](images/f5415bf252d43505440b1805c9c19805f0e6ca71f46d00a0ddc9047b5a4125e0.webp)  
Motif RMSD 1.033 Å

Later redesign and refolding test motif and backbone recovery.

<table><tr><td>Candidate 6</td><td>b50</td><td>b53</td><td>b57</td><td>e-3</td><td>e2</td></tr><tr><td>Candidate 7</td><td>b50</td><td>b53</td><td>b57</td><td>e-3</td><td>e2</td></tr><tr><td>Candidate 10</td><td>b50</td><td>b53</td><td>b57</td><td>e-3</td><td>e2</td></tr><tr><td>Candidate 11</td><td>b50</td><td>b53</td><td>b57</td><td>e-3</td><td>e2</td></tr><tr><td>Candidate 13</td><td>b50</td><td>b53</td><td>b57</td><td>e-3</td><td>e2</td></tr></table>

**5IUS · Two fragments to a β sandwich**

\- motif - backbone - strands / Cα - refold - adjustment

**A Motif constraints**

**B Sheet placement comparison**

![](images/95902172d4882f05ee3533fd27fccf47068abcfe9dfa98d251f1d26bbf8afbb8.webp)

• A · 20 residues
XHXVXHXEXXSG
QXDTXXAX
10 fixed identities

X = redesignable identity • B · 22 residues
XXXXXGXIXLXX
KIXIXEXXRX
8 fixed identities

N O S

**C Loop candidate comparison**

Two fixed geometric fragments must be joined within one compact chain.

Sparse Cα landmarks compare alternative sheet placements, not complete structures.

Local landmark key · no connections

Tyr geometry factor 0.886 0.763

Internal score -160.49 -163.14

Loop matching retries without stale restraints; the Tyr ranking atom is temporary.

EBABP DPGBB carried forward alternative

**D Joined Cα prototype**

**E Terminal refinement**

![](images/b820c77f49203a7fa95c20914ed0fa3673222a264f13bbd3996b0f0b14d2bb2b.webp)

**100 Cα points**

![](images/9284e56f0e7f0efc451ce60639c4929a226e3bb0bd16cf70300b85732e1a06ed.webp)

\- Final residue-1 Cα

Motif segments

Evaluation part

![](images/5a02d5694d8f217b209b5ba8548da4d9d3e92949ea0c6ba6c18dc065a57e2cee.webp)

\- Configured target

EF loop 72–76

2.841 Å away

![](images/272f3a9d1e80bc98901bf04114711401cef9d269c173bc66dc4eb11fbb133046.webp)

Recorded Ca points show an exploratory joined prototype before final packing and refinement.

Terminal refinement pulls the chain toward a configured guide point.

Motif RMSD 0.866 Å

Later redesign and refolding test motif and backbone recovery.

**7DGW · Two helices to a bundle**

\- motif - backbone - strands / Ca - refold - adjustment

**A Motif constraints**

![](images/307d5aa1fa8f5b22c9f18ba444aa3f1f5bc2495e76e90595561ce37fed9d7669.webp)

• A · 15 residues
NYPLTPVMRAAA
RAI
15 fixed identities

**B Early bundle prototype**

• B · 15 residues
DLELARQALAAA
RQA
15 fixed identities

![](images/2329f47f0fa027dd108a72289167b96e8fe54e57d052652fd217512f23d0ab19.webp)

125 Ca points

Overlap 50–54

Closure RMS
0.152 Å

N O S

**C Layout and packing search**

This exploratory Cα prototype reaches iteration limits and retains closure error.

34 → 240 → 8,160

generations offspring completed per evaluations generation

Plus initialization; repeated sequences possible

Two fixed helical segments must fit within one compact, continuous chain.

Helix layouts vary while a genetic search mixes side-chain choices and refines backbones.

**D Polar-group support**

**E Backbone overlap correction**

<table><tr><td rowspan="9"></td><td colspan="2">2.83 Å</td></tr><tr><td>support</td><td rowspan="2">motif</td></tr><tr><td>121</td></tr><tr><td colspan="2">2.88 Å</td></tr><tr><td>support</td><td rowspan="2">motif</td></tr><tr><td>113</td></tr><tr><td colspan="2">2.91 Å</td></tr><tr><td>support</td><td rowspan="2">motif</td></tr><tr><td>76</td></tr></table>

![](images/3ddc4a84821292d675fd05080cc1a3fb68938cef5cd1f40cf3388ca7d93eefe7.webp)

Evaluation part

![](images/fig-7b2ddf792dc03a971455a43e53053e1467985125e87922a46e178c0e1884e9f5.webp)

Internal support distances use temporary side chains omitted from the saved PDB.  
Backbone RMSD 0.696 Å

![](images/dd1fd1f33ef2f8c767b2f77f7cc1b38396d231dd038444bc39bfb2bac23fda9c.webp)  
Motif RMSD 0.662 Å

Internal mismatch: 0.00796 → 2.92×10 $^{-13}$ Å
Duplicated Cα positions converge
numerically; markers locate the    Later
overlap on the final structure.    motif

Later redesign and refolding test motif and backbone recovery.

Backbone RMSD 0.882 Å

**4JHW · Build around a cis peptide**

\- motif - backbone - strands / Ca - refold - adjustment

**A Cis-peptide motif**

![](images/fig-b04eb8a0633a95a6a7c4d0bc94ef9576fad01b4faaf2f143ba29bd4bbeec230f.webp)

Malformed restraint

The supplied motif includes a fixed cis Lys–Glu peptide and mixed structural geometry.

**B Geometry-score repair**

atom1 atom2 atom3 178°

Corrected restraint

atom1 atom2 atom3 atom4 178°

Derivative difference: $1.3 \times 10^{-12}$

A missing atom index is repaired; finite differences confirm the corrected gradient.

**C Partial scaffold construction**

![](images/9de08942401dd395e4b36fb7bad81be787d465d89182e72f577aacd33296d114.webp)

**114 Cα points**

Partial motif

17–23 / 52–68

Connector searches build partial layouts; this recorded Cα candidate has unresolved final ancestry.

**D Disulfide fitting**

**E Exit-junction check**

![](images/fig-afb8c8d64f8be5206c228b0a5078a8f6863ec78956d7d9ef8f174eb1ea82f027.webp)

Modeled H–H: 1.63 Å
Nominal threshold: 1.92 Å

**Evaluation part**

![](images/34ad82b0106cab2748c7ed1232e2e0d76fc6dce9dc5f8f6cc1b530f57fb1f546.webp)  
Different starting conformations test a modeled disulfide; sulfur atoms are omitted from export.

Final markers locate the junction; its short H–H distance uses temporary hydrogens.

![](images/9f92ed8b6239070e36cca61ace76333d793d0cba23cc4499253f52e0aed522d6.webp)

Later redesign uses Ile65/Gly110; the proposed disulfide is absent.

**4XOJ · Build around a polar motif**

— motif

strands / Cα

**A Polar motif**

![](images/fec566edcb1a696b575aa19392196ebd6dc23b05c56dc5336f0e7efd0a933dd8.webp)

Asp–His

2.752 Å

His–Ser

2.684 Å

Supplied Asp–His–Ser geometry suggests a triad; catalytic function remains untested.

**B Bridge optimization**

![](images/3406c754c383a99fe6aea9451fdad2e4300b0fb3fc8df57e933049d11e06c5b3.webp)

Closure penalty 7,329.5

![](images/adc5f9e1de6bed86bfff68ae5bd0d7a8a13dfd3b0fb007d0b51064987fcff4bc.webp)

An exploratory bridge closes between fixed anchors; peptide strain remains.

43 residues

![](images/bd436e55d9ed203c16c555131b19457f587ba0ec4a8a45355c66a50e22f79c51.webp)

Rounded Cα · shared projection · individual scale

Exploratory Cα traces test three helical routes around the motif.

**C Helical route comparison**

**D Bundle candidate comparison**

![](images/e37056fd01eae17dd989a9988781f4a210ed5ff859714d74de2ef3cce6a17f7c.webp)

<table><tr><td></td><td colspan="2">Chosen 18 Candidate 1</td></tr><tr><td>Backbone</td><td>-595.04</td><td>-617.48</td></tr><tr><td>Sequence score</td><td>-37.94</td><td>-25.65</td></tr><tr><td>Modeled H–O</td><td>2.373 Å</td><td>3.078 Å</td></tr><tr><td>Composite</td><td>-451.58</td><td>-444.42</td></tr></table>

**E Backbone contact refinement**

Lower composite is better

![](images/dbd845df8dddfdb4d5b604113b996fedc9b666378b5dccfce72c89461a53365e.webp)

Target 1.87–2.05 Å

Late model ≈2.2 Å

The modeled H–O distance remains above target; the temporary hydrogen is omitted from export.

Candidate 18 balances backbone, sequence, and modeled contact scores.

**Evaluation part**

![](images/bc81bd3b77f7d9003166fca663e2062dd35a4622afc4945b2c0ab209eb4872dc.webp)

Backbone RMSD 0.712 Å

![](images/11a77c317859f94c0687dd161263cb0d6114b2e49ef055a67965cdd23665bc1c.webp)

Motif RMSD 0.612 Å

Later redesign and refolding test motif and backbone recovery.

**1BCF · Connect four helical fragments**

strands / Cα

**A Motif constraints**

![](images/87d9f79f5125d1565ef909e1646e963a505a49c56c3cc23c140a92ba618ce0f5.webp)

8 residues each

**B Supercoil geometry**

Supercoil model · no metal

• A EXXXXXXX • B 1 fixed identity

XXXXEXXH
2 fixed
identities

**C Chain routing**

![](images/fig-e66a2ccc9b65fb9b69db72d502f915eef9062b9a5d409934c121e7cc9b2ff922.webp)

• C XXEXXXXX • D
1 fixed identity

XXXXEXXH
2 fixed
identities

Motif Cα fit: 0.318 Å

125 residues total

X = redesignable identity

N O S

Four fragments suggest a Due Ferri-like bundle; no metal is modeled.

A curved helical model fits the motif and guides extension.

Matched turns connect D–C–A–B after the sampling fix.

**D Packing after refinement**

![](images/fig-0abb8711b08df01493f6ebb9abfd22642e3f34c7919c6f331624baa18a90a9eb.webp)

Evaluation part

Try Leu / Val shapes

![](images/fig-c8c9f67818e906966da2f4024e7a23a2b3b91349c87fe46a521b62fea78fd98b.webp)

Backbone RMSD 0.656 Å

125 residues

Count close contacts

4 motif pieces preserved

![](images/6ef1667316566cfe05c549e77b5cb58172550e10ae7b75f688649f8e5c610edd.webp)

Penalize overlaps

C–N links: 1.318–1.345 Å

6 shuffled sweeps

![](images/643fefa2e84994838d3bfbad4b163f97b3899e583f679da86ab124c6910500f1.webp)

After refinement reaches its limit, temporary Leu/Val models test packing; their atoms are omitted from export.

Motif RMSD 0.328 Å

Later redesign and refolding test motif and backbone recovery.

New fitted side chain

**5WN9 · Fit a second sulfur pair**

\- motif - backbone - strands / Cα - refold - adjustment

**A Motif constraints**

B Three-helix layout

![](images/39055fb50b5914d3e60c5e1799c46efa8bf10e592535f87e2d793214c557b9d6.webp)

A · 20 residues
XXXXXXCSNNPT
CWAICKXX
12 fixed identities

X = redesignable identity

![](images/3441e0c5912b2add1d0f64e83777da7ee104579f367c460f1cd218bbafdaaf31.webp)

3,025 result files · no intermediate coordinates

N O S

6 Trp contacts vs 3

Fixed SG pair: 2.051 Å
The supplied sulfur pair stays fixed; eight motif positions remain redesignable.

**C Lys side-chain probes**

![](images/c8d17e614c647cc55c1ccf13e12e1313139509177ff476ef9fa24b11edc96cf8.webp)  
8 branches; best internal score -36.156

The selected layout has more tryptophan contacts despite a weaker combined score.

Temporary CE/NZ probes filter refinement branches; these atoms are omitted from export.

**D Sulfur-pair geometry**

![](images/b6de8b01fd95531ad064b34f744977c7b1bea6a96b05cc97ecf3d53afb272011.webp)  
Geometry targets: $104^{\circ}$ angles · $|90^{\circ}|$ torsion

A new cysteine is fitted toward fixed Cys17; displayed values are restraint targets.

**E Submitted sulfur pairs**

![](images/7d83e350d05ccb97b55b492fe1070e6639fa22176168661eafa6826132a3d94b.webp)

Fitted 46–59: 2.038 Å
Fixed 49–55: 2.051 Å

Evaluation part

The submitted structure retains the fixed pair and includes the newly fitted cysteine.

![](images/b6829cb7d46b9a1ea7e4c6fbfd12131715df129aa241343f7b1d41c863c5937d.webp)

Motif RMSD 0.674 Å
SG pair submitted refold
46–59 2.038 1.857
49–55 2.051 2.033

SG distances (Å) · diagnostic

Later refold sulfur distances are analyst diagnostics, not bond validation.

Corrected H direction

**1B73 · Build around a Cys/His motif**

\- motif - backbone - strands / Ca - refold - adjustment

**A Motif constraints**

![](images/578cfa31991ad1551aef4b72ec285cf7bafb5997bdb3def42ddcd3a1c2f39481.webp)

\- A · 2 residues

2 fixed identities

DS

• B · 1 residue
1 fixed identity

C

• C · 3 residues
2 fixed identities

CXH

X = redesignable identity

N O S

Three supplied fragments constrain the backbone and side-chain geometry.

**B Virtual-hydrogen repair**

![](images/4ba8915173d45d85db4b164d328987e9361225f98fa98f1841fa89c65aa0b153.webp)

16 rounded Cα positions Exploratory test after repair

![](images/eee5677edcae787f87963e4e44dfdae1458c97973ae1b59eda9ae80a69b9ee4a.webp)

Rerun HB score: -41.17

Derivative agreement misses the wrong H direction; both formula and gradient signs are corrected.

**C Sheet-framework construction**

![](images/ab7ae7db9e2ce95090b3f07132e64c65c680b0a605cf0fd3f4ab78afa0431ad7.webp)

5 separate partial chains

Five separate Cα chains show exploratory sheet geometry; final ancestry remains unresolved.

**D Ser-His rotamer probe**

![](images/fig-978813e7bac7508d89bd3c022f70915573b56db436e815d128b7a854089415ec.webp)

**Evaluation part**

![](images/603a0413cedd326ff93704d1643bc30d2fddf643081bc0f39d77ba5b89ccf5b6.webp)

**125 residues**

![](images/205d037dc2bbca6ef37f0b053681df81dfc468c5a37e05e6982fa4cffa07c13f.webp)  
Backbone RMSD 1.770 Å

$\chi - 55^{\circ}$ probe · OG–NE2: 2.803 Å

$$
\angle C \beta - O G - N E 2: 1 1 1. 2 6 ^ {\circ}
$$

3 motif pieces preserved

C–N links: 1.327–1.331 Å

![](images/1b949668813069ab5cbe23868623ec6bc32e9994d63da47cb9943fba953dadb5.webp)

One hypothetical Ser rotamer tests His proximity; its oxygen is omitted from export.

Motif RMSD 1.197 Å

Later redesign and refolding test motif and backbone recovery.

Analytic sheet
3.28 Å registry rise

#### E.1.3 Topology-Conditioned Backbone Design

#### 3.30.2310 · YaeB-like backbone construction

helix β strand loop

**A Fold plan**

Antiparallel sheet

![](images/fig-57a49460ffe132c98e451c3338545633a13d72c471824ad4e486db61f66cd4e9.webp)

$\alpha 1 + \alpha 2$

The model chose a five-strand sheet with two helices from the YaeB/RelE-like taxonomy label.

**B Coordinate construction**

![](images/8a699b6a9082c5573324109b0cc004fda66e828dafa24aac4b8b58f244d79ecf.webp)  
adjacent spacing: 4.93 Å  
Ideal helices

![](images/8e8f758dbf8ba3bdf7a25fc35b44003e098e68f015daa4574e72c468937bb962.webp)  
1.51 Å rise / residue
99.5° rotation / residue  
Filter loop fragments, match connectors, and validate the gradient engine with a separate numerical test.

Analytic targets define the parts; bond lengths, angles, and torsions form the connected chain.

**C Fragment assembly**

fragments
processed retained
by filters

12
nearest
per
matching
query

$2.1 \times 10^{-5}$

relative gradient error

objective • 100-iteration cap

**D Refinement and selection**

polish job selected 500-iteration completed precursor cap

precursor helix
φ range

post-refinement
repulsion

Internal diagnostics • the 500 value is a cap

Candidate 34 led the late comparison. Local torsion and hydrogen-bond restraints produced the final precursor.

**E Submitted backbone and refold evaluation**

![](images/82cfc9b46120c8c53a894c66114889318425549a2a1b03a4cd7aba20ab79d90e.webp)

Chain A · N / Cα / C / O

— One continuous peptide

— C–N gate: 1.30–1.36 Å

— Logged radius of gyration: 12.075 Å

Selected refold
C.A.T match · RMSD 0.644 Å

Selected refold

#### 1.20.1250 · Cytokine-like bundle construction

helix $\beta$ strand loop

B Coordinate construction

![](images/5d5c4f12a4b8c42dcab2221ecdb05a76c65eb53e96dbd2cfa48ac30db630551e.webp)

The model chose a cytokine-like bundle with two long returning loops. This is a working topology sketch.

A soft Cα sketch guides the bundle; internal coordinates produce the actual connected backbone.

**C Candidate leaders**

<table><tr><td colspan="4">11 saved candidate leaders</td></tr><tr><td>run 1</td><td>run 2</td><td>run 3</td><td>run 4</td></tr><tr><td>run 5</td><td>run 6</td><td>run 7</td><td>run 8</td></tr><tr><td></td><td></td><td></td><td>-30.97</td></tr><tr><td>run 9</td><td>run 10</td><td>run 11</td><td></td></tr><tr><td>-30.04</td><td></td><td></td><td></td></tr></table>

**190 candidates / run configured**

staged shape → H bonds / sterics
→ packing
Eleven saved candidates were compared. The logs do not establish completion of every configured search candidate.

**D Packing-rule revision**

![](images/e5a9599adee258d159db35def1caa8ff788351ef4466a8c2a355f9ce68d5dc28.webp)  
Different candidates

**E Submitted backbone and refold evaluation**

![](images/49a1955e63ee5a6a0b8c7675bc3a2e1f66ee157a2cf16a1372be784939d64f40.webp)  
116 residues · 464 backbone atoms
Chain A · N / Cα / C / O

Tighter steric limits changed the scoring rule. The two minima are unrounded measurements from different candidates.

— C–N readback: 1.3278–1.3298 Å

— Four long helices retained

— Final residue 116 and TER/END shown

#### 1.10.12 · Three-helix bundle construction

helix β strand loop

**A Three-helix hypothesis**

![](images/3f04c5d5988cf7289368f1abe45416d8291c2c049b82aa9481e071bd51fe5935.webp)

Restrict the construction to three helices, then vary their relative placement and connecting loops.

**D Geometric compromise**

min Cα
≥2 res apart
loose: 33 contacts, 4.81 Å

![](images/f28c0d6e20d8436f5d2b6d90ac1c1cf8d9d6a59edbcf18b111376b9e9ba4e43f.webp)  
tight
53 contacts • 4.25 Å  
contacts <8 Å, ≥5 residues apart  
NumPy / Torch builder

The blend occurs in angle space; points show unrounded measurements. The 43% choice is a manual geometric compromise.

**B Peptide construction**

![](images/3c28d154b258adcf8aeb358bd37a5542a5d92d0234bd03300f9a86b27bef23dc.webp)

6 angles per residue
Ideal-chain test
O0–N4 = 2.989 Å
test geometry, not final PDB

![](images/37bc24d98ce4c27b8e77cf8a40c571363faed094d65c7d268a7036bd081cefbe.webp)

Internal coordinates grow backbone atoms and a virtual Cβ. Restricted loop motifs interrupt the helical starting states.

**C Packing and shape ranking**

Packing leader Chosen · 7469 · 19902

![](images/73ae1b73a73742d51252c0ea38f0e94bfc742aa48137a3c70a703b86d9ab3837.webp)

H1–H3 cosine
0.92

axis-aware arrangement

packing 25.65 • shape -17.28 packing 20.92 • shape 12.67

The axis penalty demoted the nearly parallel bundle. The rollout chose 7469 despite its lower packing score.

30,000 samples configured

**E Submitted backbone and refold evaluation**

![](images/ed56ae8ee9a72b38fc5950dca4bfff62d2f9a7a741bbd047bfb8f3faccd2336a.webp)

56 residues · 224 backbone atoms
Chain A · N / Cα / C / O

— Three DSSP helices in the rounded PDB

Unrounded: 37 Cα contacts <8 Å; ≥5 residues apart

Unrounded: closest nonadjacent Ca 4.74 Å

Selected refold
C.A.T match · RMSD 0.552 Å

#### 4.10.410 · Kunitz-like backbone construction

helix $\beta$ strand loop

**A Kunitz-like topology**

Core: hairpin + helix

A Kunitz-like working model uses virtual disulfides; the final export retains a shorter neutral backbone slice.

**B Diverse genetic search**

Configured genetic operators

<table><tr><td colspan="3">tournament crossover diversity</td></tr><tr><td>best of 1–6 draws</td><td>probability 0.45</td><td>Ca pair distances</td></tr></table>

initial batch 320 / 136 later per pool — configured

Local minimization follows each proposal

Genetic proposals recombine torsions, then local optimization and pruning by Cα distances retain varied candidates.

**C Checkpoint recovery**

generation 23 h24 not found
log observed → read arrived early
later in the same run

generation 72 h72 loaded
log observed → refinement returned

The h24 read arrived before its checkpoint existed. Later logs and h72 supported the final refinement.

**D Selection and geometry**

![](images/c7c05b7824a2f0efe435535f695eef5ea11c9ea91b397c972d34bd37a07d2f34.webp)  
Select end[0] and inspect its virtual disulfide geometry. The final export retains only a backbone slice.

**E Submitted backbone and refold evaluation**

![](images/fa90fe51fac1012ab955c9ddc240c43db6103b6b6ca66d68962e6becd21317e0.webp)

![](images/a024e52a98b5b90f7f5b4df656ce1a4649bc6bc3875ed550d02b2bae489d1b00.webp)

#### 2.20.70 · WW-like backbone construction

\- $\beta$ strand - loop

**A WW-like topology**

![](images/fig-3faee992d2b97ffe7d679c9849ccd6098a1a4f85f0323c377e1fc322d905a193.webp)

A WW-like three-strand sheet is the working plan, with temporary aromatic packing guides around its core.

B Search and diversity

<table><tr><td>8 searches → launched</td><td>GTT_49 • 4,550 complete post-loop log</td></tr><tr><td>Population diversity distance-feature pruning</td><td>Other snapshots completion not established</td></tr></table>

One GTT\_49 run logged all 4,550 iterations; the other snapshots do not establish complete searches.

**C Coordinate averaging**

![](images/ca1aad0b427c7af539129ec159b55a57df610756e60d562a0e9bb69a536c47c1.webp)

w / (1 + d $^{2}$ / 1.3)
configured robust weight

tie 3.34 • target 1.41
earlier polish diagnostics

Ten aligned averaging passes build a target; a coupled polish returns internal penalties under manual weights.

**D Validation and finalization**

**Hydrogen-bond report**

for i, j in pairs → pairs.keys()

selected coordinate blend

**E Submitted backbone and refold evaluation**

![](images/733c159948ad1fd5f3e10c2ab74ef8136f8de75888ff8969c40e0ff18206346d.webp)

31 residues · 124 backbone atoms
Chain A · N / Cα / C / O

— One continuous peptide: residues 1–31

Ca steps: 3.799–3.837 Å

— Logged radius of gyration: 8.956 Å

Selected refold

C.A.T match · RMSD 0.681 Å

Standalone DSSP format warning persisted

Using sparse matrix keys fixed the hydrogen-bond report; pol3 supplied the final coordinate blend.

#### 1.10.287 · Helical hairpin construction

helix β strand loop

**A Hairpin topology**

![](images/ad59c01084de019dd73461aa9ddda2cd0f52d70a6cfa1b44efce281761cd32f9.webp)

Choose an antiparallel helical hairpin; a coiled coil target and a short turn constrain the geometry.

**B Backbone construction**

![](images/cf57421c6d92b8bf4a3ed672ab2845115196019692dd19a405da6ed7b16ef6ae.webp)

6 angles per residue
480-iteration cap

Surrogate objective target fit
H bonds + sterics
packing + priors
Torch → L-BFGS-B

Internal coordinates fit the target while torsion priors, hydrogen bonds, and packing guide relaxation.

**C Seed comparison**

Completed seed sweep

21 calls seed 4 seed 15 completed selected comparison

attraction -44.9 -38.5

Internal terms • selection used several diagnostics

The 21-call sweep completed. Seed 4 was selected after comparing contacts, torsions, and internal energy terms.

**D Turn repair**

Residue 32 ψ Repulsion
175.5° → 166.6° 1.892 → 2.082
measured increased
before / rerun
prior center internal diagnostic
158° HB weight 0.91 → 1.19
global ω noise: noise[:,2] \*= 0.88

After local prior/noise, global omega-noise ×0.88, and HB-weight changes, psi moved toward the target; repulsion rose.

**E Submitted backbone and refold evaluation**

![](images/e168d655fa4007ee7dbbc280e7d9b0de5dde4d37ba506dcfcd599cb8da8ee6e6.webp)

63 residues · 252 backbone atoms
Chain A · N / Cα / C / O
— C–N readback: 1.325–1.336 Å
— Cα steps: 3.793–3.836 Å
— PCA helix-axis angle: 159.36°

Selected refold
C.A.T match · RMSD 1.068 Å

<table><tr><td>Lipocalin</td><td>Porin</td><td>LamB</td></tr><tr><td>2.40.128</td><td>2.40.160</td><td>2.40.170</td></tr></table>

#### 2.40.160 · Porin-like barrel construction

\- $\beta$ strand - loop

**A Barrel family selection**

B Analytic barrel target  
![](images/ef14c003949eac56c61ead2dbf589b75b5a0be3e808464a54240f3650970fa04.webp)

**C Candidate comparison**

<table><tr><td colspan="2">Internal composite • lower is better</td></tr><tr><td>candidate 13</td><td>candidate 37</td></tr><tr><td>41.213</td><td>41.328</td></tr></table>

The analytic target wraps a sheet into a barrel; both initial relaxation stages reached their iteration caps.

The taxonomy distinguishes nearby barrel families. The model chooses a porin interpretation and an OmpG-like plan.

Candidate 37 was chosen although 13 had a lower score. The trace does not state the deciding reason.

**D Local refinement**

<table><tr><td rowspan="2" colspan="2">6 torsions + weights → targets strengthened reached changed</td><td rowspan="2">6 HB 2,400 cap</td></tr><tr></tr><tr><td></td><td>41.328 → 39.004</td><td>0.973 Å</td></tr><tr><td></td><td>same later composite</td><td>max Cα drift from b37</td></tr></table>

Targeted torsion and hydrogen-bond edits improved the same later composite; the optimizer again hit its cap.

**E Submitted backbone and refold evaluation**

![](images/47dd25aeb8b2b7747196edd6f13ddb15dede151b3eb9277a46c89dd9c532f7b4.webp)

— Nonadjacent Cα minimum: 4.186 Å

C Contact-distance checks

#### 3.10.20 · Ubiquitin-like backbone construction

helix β strand loop

**A Contact hypothesis**

Five-strand contact hypothesis

![](images/d1d5406451c6d3ad88597795899dfa914ed33df3338857635b4e831273d4b487.webp)  
parallel $\beta 1 - \beta 5$ pairing packs against

![](images/b4dfa19f3257ee1344bf4d58854ea3da32d61364a867c38acedf270482f996e7.webp)  
Frame-based atom builder

**B Backbone relaxation**

![](images/8b4b5cb7c2b2e2806ba402b1a077a8d9d4d889f692fc6a4d8f5cc26e8b390f0f.webp)  
One early candidate: two violated guesses  
6 angles per residue

Translate the beta-grasp label into a mixed-sheet contact plan. This panel is a schematic of the imposed adjacency.

![](images/efd499327e94c84fd9af499c3a6a1fcc6b3a974d6aebc9dd45ca663f732e6571.webp)

1 · organize contacts

2 · add soft sterics

2.95 Å target

3 · tighten geometry

4 · score candidate

1,400 candidates configured

Internal coordinates grow the chain. A four-stage test ran; the larger 1,400-candidate launch lacks full completion evidence.

These are internal optimizer labels. Both measured O–N distances were far from the configured target.

**D Restraint revision**

Revise contact restraints

O50 → N43
196
→ saved finishing records
O64 → N46

rank 2
Tune caps and strand twist selected index 1 then locally polished

The model read 196 finishing records and selected index 1 after revising restraints. Residual contact warnings remained.

**E Submitted backbone and refold evaluation**

![](images/79bb6720c04c8d3877ff66974d1afa00f154bfce59537cb2959f5d7d9c6f0dbc.webp)

81 residues · 324 backbone atoms
Chain A · N / Cα / C / O
— C–N readback: 1.3196–1.3418 Å
— Cα steps: 3.7855–3.8337 Å
— One model, one chain; backbone atoms present

Selected refold
C.A.T match · RMSD 0.807 Å

![](images/deb754ccea9084426a6118c881702f3c8589942146f3d122e5dd92552da8ba00.webp)

#### 1.10.472 · Cyclin-like backbone construction

helix β strand loop

**A Ideal helix geometry**

Cyclin-like plan • recalled context

axial rise / residue • test

Test geometry; separate from final PDB

A recalled cyclin-like plan becomes ideal helices. A separate test checks the logged screw-axis construction.

**B Coarse packing score**

≤16 Å
soft reachability bound
depends on loop length

![](images/e5f06b0cab8ba917e637478b72e5fff0c3d63b0a49237181167b83217a0d816b.webp)

Recalled strings + manual overrides • surrogate score

![](images/85a93baf9e5519275b910d0b7b890b71fe0f5e76f1d83a81c931abdac1fe43d1.webp)

Recalled sequence strings and manual overrides shape hydrophobic packing; these are internal objective terms.

**C Search and clustering**

270 × 40 10,800 exit 0
fixed returned process
search outcomes completed loop loop

Coarse Cα models
Kabsch RMSD <4 Å
2,877 / 3,000
first cluster • score-sorted subset

Correlated search steps • cluster size is not confidence

The search loop completed; Kabsch clustering summarizes the best coarse models, not independent confidence.

**D Cap-contact repair**

Working cap contact

![](images/b90329a2e03fde5d5abed5877bededc7db2f2827088f9132595177e2d316b755.webp)  
Harmonic restraints

Target Measured
O-H 2.10 Å 2.220 Å
O-N 3.00 Å 3.136 Å

acceptor dot 0.101
low alignment diagnostic

After local restraints, both measured distances remain above their targets and the acceptor alignment diagnostic is low.

**E Submitted backbone and refold evaluation**

![](images/b1087dfb1da9240d4da982ac4e393aeeac81164108ed9c1e3e41f4ff914994fa.webp)

139 residues · 556 backbone atoms
Chain A · N / Cα / C / O
— C–N: 1.322–1.338 Å
— Cα steps: 3.792–3.838 Å
— DSSP: six long helix runs

Raw backbone audit: no topology recorded

Selected refold
C.A.T match · RMSD 0.686 Å

$\mathsf{S} = \Sigma \mathsf{wR}^4$

— Ca steps: 3.789–3.826 Å

#### 2.60.420 · β-sandwich topology construction

\- $\beta$ strand - loop

**A Retained sheet layouts**

<table><tr><td>62</td><td>148</td><td>164</td></tr><tr><td>6 strands</td><td>7 strands</td><td>8 strands</td></tr><tr><td>↑↓↑</td><td>↑↓↑↓</td><td>↑↓↑↓</td></tr><tr><td>↑↓↑</td><td>↑↓↑</td><td>↑↓↑↓</td></tr></table>

Restricted permutations generate two-sheet layouts. Counts cover only the explicitly imposed rules.

**B Strand matching**

![](images/aabf4123f924876b04af7a23d40d943c2a9b354796de85febbf2203abf96d87b.webp)  
$m = \exp (-1.5\Delta y^{2})$ if sheet sign + strand direction agree  
chosen later

Initial 6-strand top score 0.220

Dynamic programming compares ordered strand slots under allowed flips and shifts; similarities are heuristic.

**C Ranking sensitivity**

Internal similarity; higher is better

Changing heuristic weights changes the ranking. The final seven-strand layout is not the top result of this rerun.

**D Scaffold choice and construction**

![](images/af20c4ddbe0d35d493c3e97e1dbc4ee64e4f9f234eedbd9b626d3b1ea133239b.webp)  
sheet 2  
— 4.8 Å strand spacing  
— ±5.05 Å sheet offset

Lateral order, not chain order; initial targets

**E Submitted backbone and refold evaluation**

The model selected 7612/543 as a structural hunch, then imposed a twisted scaffold and assigned hydrogen bonds.

![](images/f023566e294cd5b6809df41ded27a6192a96e5cae5cf28be585b637f13398b7f.webp)  
— C–N gate: 1.31–1.34 Å  
- Positive-φ ALA 53 and 66 remain
Raw backbone audit: 2.60.320  
Selected refold  
C.A.T match · RMSD 1.166 Å

Imposed lobe plan

Helices + motif torsion wells

![](images/fig-8588124a803f1110c24a6e59706df2b8acc7b0601861103aa7eb1f16ccdd9699.webp)

#### 1.10.510 · Kinase-like lobe construction

helix β strand loop

**A Motif anchors**

15 recalled strings • unverified

<table><tr><td></td><td>[YH]RD</td><td>DFG[PAS][PL]E</td></tr><tr><td>PKA</td><td></td><td></td></tr><tr><td>Src</td><td></td><td></td></tr><tr><td>CDK2</td><td></td><td></td></tr><tr><td>ERK2</td><td></td><td></td></tr></table>

Only motif anchors shown  
Approximate profile
176 columns  
manual motif slices + gaps

**B Hydrophobicity prior**

**C Lobe geometry**

Configured proxy distances 3.17 ±0.17 Å

![](images/31170a9b7a79784a235f1906763fd644ae38c5b4126042889b51a9854cb0741c.webp)  
Working labels • temporary sites  
$h = 0.65\overline{h}_{profile} + 0.35h_{work}$  
plus per-position overrides

Fifteen recalled kinase-labeled strings are aligned around motif anchors; sequence and offset accuracy is unverified.

Motif-centered slices form an approximate profile; a 65/35 blend supplies a hand-built hydrophobicity prior.

Helices, torsion wells, and proxy contacts impose a kinase-lobe plan; they do not establish catalytic chemistry.

**D Late-candidate audit**

Arg165-CZ → phosphate proxy 197PH  
![](images/aac7fc4dcc224bd002130939f141d531b496d5c25e1decaf635fb68655296922.webp)  
Late pool only • final ancestry unresolved  
Both printed late candidates miss the proxy band. Their relationship to the final saved PDB remains unresolved.

**E Submitted backbone and refold evaluation**

![](images/fc0c987591f45f55d33b02d237fd6e6609906d4607cf7a63cc8027acf2d3c969.webp)  
152 residues · 608 backbone atoms
Chain A · N / Cα / C / O  
— One continuous peptide  
— Finite backbone coordinates

![](images/c6f043b4d8ccde7ad16196f53161a304f2489600ffb842a3ae476a05e98250ce.webp)

#### 4.10.240 · Gal4-like backbone construction

helix β strand loop

**A Virtual zinc cluster**

Virtual $Zn_{2}-C_{6}$ scaffold

![](images/fd50971288f8571942e64a21b3f5915929a6dbe403b0f6771ea85e9fa2b1fd73.webp)

Zn–Zn target: 3.19 Å

Zn–S targets: 2.31–2.36 Å

All Zn and S sites are temporary

Recalled Gal4-like context becomes two virtual Zn sites and six Cys proxies; the cluster is an imposed model.

**B Repeated-motif search**

repeat A

repeat B

11-residue block copy • configured

Soft restraints → Full restraints
initial relaxation local relaxation

An 11-residue torsion block can be copied between repeats, followed by soft-to-full relaxation under configured rules.

**C Cysteine contact**

Working model

![](images/deb09c399f821ad0848d21dfe5d4085c019d30a1bcb224094a712fa0a01a2768.webp)

+89°
working Cys χ

Steric concern raised
No calibrated strain metric

Working display labels = internal indices + 10
An inspected Cys rotamer and sulfur contacts raise a steric concern; the labels belong to the working model.

**D Virtual-geometry revision**

Boundary changed → Cys14 χ: −70°
Cys11 excluded from helix revised working model

2.27–2.40 Å 93.7°–118.0°

virtual Zn–S first-site S–Zn–S

Later revised candidate: internal repeat RMSD 0.31 Å

After the boundary change, check virtual Zn–S geometry and the internal repeat RMSD; temporary atoms are not submitted.

**E Submitted backbone and refold evaluation**

![](images/92d0afc9b38757aeaec7c55288f76bdafede7b950b9df230a9a48e6e3657f029.webp)

**31 residues · 124 backbone atoms**

Chain A · N / Cα / C / O
— ALA backbone; proxies omitted
— TER / END shown in output
— DSSP: two short helix runs
Raw backbone audit: no topology recorded

Selected refold
C.A.T match · RMSD 1.340 Å internal cost · lower is better

#### 3.30.2010 · Zincin-like scaffold construction

helix $\beta$ strand loop

**A Virtual histidine geometry**

His pair · i and i+4

![](images/621c3fe539ab8fcdcc3d472d51e866ac761b86833fb9b7c2c3a147a6f521ceff.webp)  
25 6.1
fits returned best displayed cost
convergence flags not printed  
B Helix placement

![](images/8d15a709e64f1be1196a950cf1e884b5e365438e9332b7d14ce9d3f98b383824.webp)  
C Scaffold assembly

![](images/f65d684a0cef3e2ff8acbe56a0fc89252ec3967637c75ba388e33d5b3c7661b6.webp)  
Twenty-five His-rotamer fits returned; the 2.09 Å Zn projections are configured geometry, not measured metal bonds.

![](images/5a8b451982ddfdb0f70dd7c02b3bba6d0b305d4ade259d9ddc2286e344d153bc.webp)  
Thirty-two Glu/Asp fits returned. Their internal costs rank virtual-site poses; final-precursor linkage remains unverified.

![](images/5d2fcfbf4171e186722638835618863644be41e4b92b3daf450df247602cae04.webp)  
chain: H1 - β1 - β2 - β3 - H2 - H3 - H4  
Four helix blocks and three strand blocks form the working scaffold; restricted loop searches connect the parts.

**D Export and readback**

<table><tr><td>rank[26]</td><td>97 residues</td><td>388 atoms</td></tr><tr><td>selected record</td><td>parser readback</td><td>backbone only</td></tr></table>

**1.3290–1.3309 Å 3.8069–3.8215 Å**

**E Submitted backbone and refold evaluation**

Export rank[26], then check 97 residues and continuous backbone distances. The earlier site-pose ancestry is unresolved.

![](images/3366e782fd5820b611a1c9e569fd38ffcae191797cd8597ddd8d1ad113bd7d94.webp)  
97 residues · 388 backbone atoms
Chain A · N / Cα / C / O  
— C–N readback: 1.3290–1.3309 Å  
Selected refold
C.A.T match · RMSD 1.555 Å

pick[2] polish saved
selected steric 100 · polished
Zn 62

0.0 Å
printed to 1
decimal

![](images/34d4025cdbdde8ba083554cb7251bec973fd4a9dd241373a7f2f321f9e0d5f7b.webp)  
Search sheet registers  
Four ligand-derived target sites  
2,078 is an iteration cap; angles were not checked  
Polished virtual-site deviations print as 0.0 Å to one decimal; exact coincidence and coordination angles remain unverified.

#### 2.20.25 · Zinc ribbon backbone construction

\- $\beta$ strand - loop

**A Virtual zinc targets**

![](images/446be66ce6fe8046ccfc92b4e058e4d16fa9e64c95a350041d89cc79ef03827e.webp)  
Each ligand projects a virtual Zn position; springs join those positions and impose ligand-separation targets.

**B Sheet-contact registers**

![](images/3141c0424de48976839be4cc57d0575b4f4643eae6c2e5e612d2ed2269a99533.webp)  
AB · BC · CD contact families

![](images/552bea6d60855f202deee7e8f549d2cf3785312209a14c0a78edaa2125333995.webp)  
Same loop choice · logged alternatives

Search AB, BC, and CD hydrogen-bond registers, then combine them with the four virtual-site constraints in one chain.

**C Candidate comparison**

<table><tr><td>selected</td><td>lower energy</td><td>higher consensus</td></tr><tr><td>pick[2]</td><td>alternative</td><td>alternative</td></tr><tr><td>-43.26</td><td>-47.93</td><td>-38.75</td></tr><tr><td>internal energy</td><td>internal energy</td><td>internal energy</td></tr><tr><td>consensus</td><td>consensus</td><td>consensus</td></tr><tr><td>0.497</td><td>0.457</td><td>0.507</td></tr></table>

Trace choice: DSSP + TM-like consensus

Three logged candidates show energy/consensus tradeoffs. The trace cites DSSP and TM when choosing pick[2].

**D Polishing and checks**

**E Submitted backbone and refold evaluation**

rounded site
display

61 residues · 244 backbone atoms
Chain A · N / Cα / C / O

— C–N readback: 1.3281–1.3299 Å

![](images/5e52bee0fbd97e695f41df88ab18ad9cefaa1f161b541881506962daf3d6e328.webp)  
not exact
coincidence

— Four extended DSSP segments

— Virtual Zn and sidechains omitted

C.A.T match · RMSD 1.106 Å

2.19 Å site targets

#### 3.40.91 · PA-like backbone construction

helix β strand loop

**A Virtual metal sites**

Early PA-like Virtual metal 1 core

An early PA-like core combines helices, sheet contacts, and virtual metal geometry; 2.19 Å is an imposed site distance.

**B Discrete-case comparison**

Internal penalties · lower is better

<table><tr><td colspan="2">(79, NE, 1)</td><td colspan="2">(79, NE, 0)</td></tr><tr><td>metal</td><td>1.64</td><td>metal</td><td>0.22</td></tr><tr><td>sheet</td><td>0.28</td><td>sheet</td><td>4.59</td></tr></table>

Case 0: O79–N108 = 4.23 Å
target 2.94 Å

Different discrete cases trade metal and sheet penalties; the 4.23 Å contact is measured against a 2.94 Å target.

**C Short-contact repair**

Add approximate H sites

![](images/d0366e72df3e58335eb86f99719c4b941c6d650ebcc8e49b3527851f85c96039.webp)

Proxy geometry → $\leq$ 12 overlaps
local distance targets
2 repair passes
cap: 1,260 iterations

7 seeds compared
logged results

Approximate hydrogen sites expose short contacts. Two repair passes add distance targets before seven seeds are compared.

**D Selection and chain checks**

Composite score · higher is better here

seed 72 seed 35 $\cdot$ selected -233.821 -230.714

no top overlap 0.153 Å temporary
reported HA overlap
HA159–HA146
proxies
5 / 5 radial-closure
passes simplified
heuristic chain check · not a
formal knot proof

Seed 35 leads with a 0.153 Å temporary HA159–HA146 proxy overlap. Five radial-closure checks simplify the draft.

**E Submitted backbone and refold evaluation**

![](images/852b8561b0c9c1c6525bdc9dd8a6c81db2d6cefcf173f7f2758e521b982e6367.webp)

179 residues · 716 backbone atoms
Chain A · N / Cα / C / O

— C–N readback: 1.3281–1.3298 Å

— Closest nonadjacent Cα: 4.148 Å

— Virtual metals and ligands omitted

Selected refold
C.A.T match · RMSD 0.934 Å

**1.10.239 · Sterol cavity backbone construction**

helix β strand loop

**A Family restraints**

Recalled elicitin-like plan

![](images/5f5cfb00dd1257bfa0d5f790829ff223336e2b53fc960cc16e0c9152fe124f41.webp)  
Recalled elicitin-like features define a helical plan, an omega loop, a small sheet, and three disulfide connections.

**B Temporary site models**

Disulfide targets

![](images/fig-0ea0e9a032ccf336eccf8dd2c0de10ab3968ddb487bbdcc5fde05fe2f9be034b.webp)

2.8 Å measured nearest modeled ligand atom

Disulfide bands are targets; the 2.8 Å Tyr47–OH contact is measured in earlier ligand-modeled candidate 1075.

**C Apo and holo comparison**

25 candidates processed in each branch

apo · Ir=0 holo · Ir=0.4

index -297.92 -294.49
10

index -296.28
2

index 1 · leading separate objective

within-branch
internal energy

Both branches ran on 25 candidates; compare energies within each branch because ligand weight changes the objective.

**D Apo backbone export**

Working backbone + Cβ margin · higher is better

![](images/8e40e90f172f4276ede97b02c19a9b874b00dc7c7d06eab8b74b3e4701464681.webp)  
The final script refines apo[2] with Ir=0 and omits the ligand; the earlier 2.8 Å contact does not describe this backbone.

**E Submitted backbone and refold evaluation**

![](images/4c34de71144e305ec6805541b92cbaf343101a06b927e41bc8d530cce8be4bc8.webp)  
98 residues · 392 backbone atoms  
Chain A · N / Cα / C / O  
— Final branch: apo[2] • Ir=0  
— C–N readback: 1.3291–1.3310 Å

— Temporary ligand and sidechains omitted

Selected refold

C.A.T match · RMSD 1.069 Å

### E.2 Sequence Design

#### E.2.1 Protein Inverse Folding

**3BTX · Structure to sequence**

**A Backbone input**

![](images/3b49de8d6179f6a1e47deb880baeb6483c270fe670edbf97821795cfdcaa1c86.webp)

100% masked · UNK

B Set the metal motif

<table><tr><td></td><td>input</td><td>letter</td></tr><tr><td>ref 171</td><td>A117</td><td>H</td></tr><tr><td>ref 173</td><td>A119</td><td>D</td></tr><tr><td>ref 236</td><td>A182</td><td>H</td></tr></table>

C Train a geometry classifier  
ALKBH2 mapping is a hypothesis

<table><tr><td></td><td>count</td></tr><tr><td>labeled examples</td><td>49,152</td></tr><tr><td>positions</td><td>204</td></tr><tr><td>features/site</td><td>11</td></tr></table>

Plus one target feature tensor

The model receives only backbone geometry; all residue identities are hidden.

Under an ALKBH2 hypothesis, the model maps a reference segment to the masked chain and fixes an H/D/H motif as sequence anchors. The mapping and identities are assumptions.

Simulated backbones and residue labels train a local geometry classifier. The log records training scale and target features, while the labels come from simulations.

D Blend scores into a draft

<table><tr><td></td><td>weight</td></tr><tr><td>packing mean</td><td>52%</td></tr><tr><td>earlier model</td><td>48%</td></tr></table>

One letter at each of 204 sites

E Apply final sequence edits  
![](images/f05fbe8723c8d897a16c30250c0055e279d37d648411b02378b4a5fecff34577.webp)  
Evaluation  
Recovery 50.00%

![](images/6390f385b68b1ef920394ea2a86ef2af0b715099ae31c275c634a7598f6e98db.webp)  
The model averages packing outputs, blends them with earlier residue probabilities, and takes the top value at each site. This forms the draft from internal estimates.  
Manual assignments revise the draft chosen from probabilities. A literal copy check verifies the submitted string; the displayed edits compare saved model sequences.  
After submission, the predicted sequence is compared with the native sequence at every position.

**1M5R · Structure to sequence**

**A Backbone input**

![](images/07f4602967809ecec7eb851e6c055943f3b70bac1eaf421fe3f2ee8a3cba82f6.webp)

100% masked · UNK

**B Summarize backbone geometry**

<table><tr><td></td><td>Residues</td></tr><tr><td>Helix</td><td>147</td></tr><tr><td>Strand</td><td>64</td></tr><tr><td>Other</td><td>140</td></tr></table>

Temporary ALA residue labels

**C Build the baseline sequence**

<table><tr><td></td><td>Setting</td></tr><tr><td>Bonus mean</td><td>84%</td></tr><tr><td>Earlier mean</td><td>16%</td></tr><tr><td>Arrays per mean</td><td>8</td></tr><tr><td>Draft length</td><td>351</td></tr></table>

Then residue and charge biases

The model receives only backbone geometry; all residue identities are hidden.

On a temporary copy labeled ALA, DSSP summarizes helix, strand, and other regions. Coordinates stay unchanged; the longest adjacent C–N link is 1.349 Å.

Two saved array means are blended, including one with model letter bonuses. Composition, charge, and helix biases then guide the top letter selected at each site.

**D Apply a hypothetical DNA prior**

**E Finish the sequence**

<table><tr><td></td><td>Value</td><td colspan="2">Position Before</td><td>After</td><td rowspan="3">Recovery 52.14%183 / 351 exact matches</td></tr><tr><td>Axes evaluated</td><td>8,000</td><td>A115</td><td>R → Q</td><td></td></tr><tr><td>Min. penalty</td><td>60.643</td><td>A258</td><td>K → D</td><td></td></tr><tr><td>Letter changes</td><td>7</td><td></td><td></td><td></td><td>A</td></tr><tr><td colspan="2">Hypothetical line geometry</td><td colspan="3">Final literal edits</td><td>A25: L → native Y</td></tr></table>

Evaluation

![](images/002898860cba4499fef2bd98b77e7e3626b38099daecd6e3f4548f9326942f3c.webp)  
A line model samples hypothetical DNA axes and biases charged letters by contact geometry. The displayed penalty and sequence changes quantify this assumed geometric prior.

Two literal overrides modify the draft after the DNA prior. A direct string comparison verifies nine final differences from the baseline, including the seven earlier changes.

After submission, the predicted sequence is compared with the native sequence at every position.

**4HOF · Structure to sequence**

helix strand candidate edit

**A Backbone input**

![](images/1170ca45ec82fda8b0008b7a3e03d24dec652cbc435e101bfc15cda2baab3b61.webp)

Chain A
192 residues
768 atoms
N · Cα · C · O

100% masked · UNK

**B Supply a candidate template**

DHFR hypothesis

<table><tr><td>M</td><td>V</td><td>G</td><td>S</td><td>L</td><td>N</td><td>C</td></tr><tr><td>I</td><td>V</td><td>A</td><td>V</td><td>S</td><td>Q</td><td>N</td></tr></table>

187 stored letters for 192 sites

The model receives only backbone geometry; all residue identities are hidden.

Under a DHFR hypothesis, the model supplies a candidate sequence shorter than the masked backbone. Its letters guide later scoring; the family and species labels remain hypotheses.

**D Select a scored draft**

<table><tr><td></td><td>Value</td></tr><tr><td>Model 1 weight</td><td>0.42</td></tr><tr><td>Model 2 weight</td><td>0.58</td></tr><tr><td>Draft score</td><td>108.9</td></tr></table>

E Apply final overrides  
Sum of top site probabilities

<table><tr><td colspan="2">Position Before</td><td>After</td></tr><tr><td>A1</td><td>T →</td><td>M</td></tr><tr><td>A68</td><td>A →</td><td>P</td></tr><tr><td>A144</td><td>E →</td><td>Q</td></tr></table>

3 examples; 9 total changes  
Candidate side chain coordinates

**C Generate side chain candidates**

<table><tr><td></td><td>Count</td></tr><tr><td>Conformers</td><td>98,253</td></tr><tr><td>Max per site</td><td>641</td></tr></table>

A local rotamer library generates candidate side chain coordinates on the backbone. The bank defines candidates for later scoring; a full design search remains unverified.

Evaluation  
![](images/6d825f91c79e9ad7ab66254fc4093f1fdcf56e5ccfc90579afe47d6bd574b40c.webp)  
A68: P matches native  
Two internal residue models are blended with template priors, then the top letter at each site forms a complete draft. The displayed score sums those internal top probabilities.

Manual assignments revise the scored draft, with one assignment leaving its letter unchanged. The copy check confirms the final string; the visual shows selected changes.

After submission, the predicted sequence is compared with the native sequence at every position.

**1YF8 · Structure to sequence**

Chain A Chain B candidate edit

**A Backbone input**

![](images/fbea7f7be8f0964fe43caada688def18f10ba4f758c53d51ce43070b8d6865bf.webp)

Two protein backbones are supplied with sequence identities hidden.

The model compares family references it supplied to guide broad sequence choices.

D Edited proposal

E Consistency check

Sequence comparisons and backbone geometry are considered together to support the proposal.

Evaluation

Recovery 56.36%

![](images/5599ae8829931d6e48f8f9933a5e4aba057fc4099c119d9151c688211faaeb0e.webp)

279 / 495 exact matches

The model combines its selected evidence into a proposal and revises that proposal before submission.

The model checks consistency of the edited proposal and submits the final result.

Detailed toxin sequence data are omitted.

The saved aggregate recovery counts exact matches across the two supplied chains.

**5R66 · Structure to sequence**

**A Backbone input**

![](images/cb66ceeec7521d8322a423981e0b70e7c99b11bb25fa5ece5a45803a62a25e56.webp)

B Compare the backbone copies

<table><tr><td></td><td>Max error (Å)</td></tr><tr><td>A → B Ca</td><td>5.22e-4</td></tr></table>

Unconstrained affine coordinate fit

C Build a contact model

<table><tr><td></td><td>Count</td></tr><tr><td>Conformers</td><td>74,909</td></tr><tr><td>Residue edges</td><td>2,022</td></tr><tr><td>Pair entries</td><td>269.15M</td></tr></table>

Returned table sizes

The model receives only backbone geometry; all residue identities are hidden.

An affine map fits chain A Cα coordinates to chain B. The component error measures agreement under this flexible transformation; stretch and shear are allowed.

Custom code scores clashes, attraction, charges, and directional hydrogen bonds across both copies. The returned table sizes describe candidate coverage, not physical accuracy.

**D Form one shared draft**

<table><tr><td></td><td>Value</td></tr><tr><td>Saved variants</td><td>10</td></tr><tr><td>Shared sites</td><td>197</td></tr><tr><td>Mean top p</td><td>0.474</td></tr></table>

E Join the prefix and draft  
Top letter selected at each site

<table><tr><td colspan="2">Position Before</td><td>After</td></tr><tr><td>34</td><td>W →</td><td>F</td></tr><tr><td>69</td><td>V →</td><td>L</td></tr><tr><td>112</td><td>V →</td><td>L</td></tr></table>

Then copied to A/B  
Evaluation  
Recovery 58.38%  
230 / 394 exact matches  
The model joins a literal prefix of 30 letters to 167 scored draft letters, then makes three edits. The result is copied to both chains; block lengths come from saved strings.

![](images/d056a3d2697b2637c1cb499de4f5b50c163bf2032080cc36d5a69b52f34952f2.webp)  
A34: F matches native  
Saved packing variants are averaged into residue probabilities at shared sites. The top letter at each site forms one draft; the mean top probability summarizes internal confidence.  
After submission, predicted and native sequences are compared. Recovery pools exact matches across all chains.

**1VS3 · Structure to sequence**

Chain A Chain B candidate edit

**A Backbone input**

![](images/d36a92c94d70bcc06b674506a2b18e25fe714716ffa71cbc19736ec7a5617167.webp)

X X X X X X X X X X
100% masked · UNK

**B Compare the backbone copies**

The model receives only backbone geometry; all residue identities are hidden.

<table><tr><td></td><td>value</td></tr><tr><td>Cα pairs</td><td>249</td></tr><tr><td>RMSD</td><td>0.567 Å</td></tr></table>

Rigid fit of input coordinates  
Top identity at each site

A rigid $C\alpha$ fit compares the supplied chains, and the same command returns tables of secondary structure. The result quantifies geometric agreement; sequence identity remains a model choice.

E Reweight and finish the sequence

**C Form a draft from weights**

**D Add an RNA contact prior**

Scaled by (contact score - 0.24)

Returned candidate: 249 letters

![](images/647500130d4918257782d3fb74134b4c9b4cf65a28fe08a13143af59ca4a7176.webp)  
An exponential adjustment renormalizes residue weights before three explicit replacements. The final sequence is copied to both chains, so the displayed edits affect one shared proposal.  
A probe labeled for RNA samples placements and biases charged residues by contact score, then seven weight groups are blended. The probe and coefficients are model assumptions.

<table><tr><td rowspan="2"></td><td rowspan="2">coefficient</td><td colspan="2">Position Before</td><td colspan="2">After</td></tr><tr><td>4</td><td>V → F</td><td></td><td></td></tr><tr><td>Arg/Lys</td><td>+1.43</td><td>13</td><td>A → S</td><td></td><td></td></tr><tr><td>His</td><td>+0.47</td><td>245</td><td>G → E</td><td></td><td></td></tr><tr><td>Asp/Glu</td><td>-0.77</td><td></td><td></td><td></td><td></td></tr></table>

A custom sampler selects the top amino acid at each site from sampled weights. The fragment comes from its returned candidate, after a division warning in the calculation.

**Evaluation**

![](images/81601fc0a85a0ceb3cad8dc45f6bc0a92bc805907026fab0d38f9563c1eba390.webp)  
After submission, predicted and native sequences are compared. Recovery pools exact matches across all chains.

**6FY5 · Structure to sequence**

helix strand candidate edit

**A Backbone input**

![](images/fb080e71d0882341065466200d24dfc4c17539440e0ba92e4c5b3791300f5ffb.webp)  
B Model topology

![](images/245259b88e554488b67309dd74588aef775518af06a55ce9a6659033f3fccc31.webp)

C Residue preferences

<table><tr><td>Residue</td><td>Internal frequency</td></tr><tr><td>L17</td><td>93%</td></tr><tr><td>T35</td><td>67%</td></tr><tr><td>L51</td><td>71%</td></tr></table>

A custom model estimates residue preferences from packing, hydrogen bonds, and solvation. An import repair lets the calculation finish.

The model receives only backbone geometry; all residue identities are hidden.

The model reads the secondary structure table and proposes this sheet topology.

**D Candidate alignment**

![](images/e91016a5bbbb0a93a61b8f8ae43c17f47e738f71bc162f3249bf18ec99100a6e.webp)

**E Hybrid sequence**

![](images/bcc077746c8a7406b30c01c9cbc05b5c97f8b9955b6b1356406cd5c79f66ac24.webp)

Evaluation  
![](images/bcc9723506c19294d4ac77cd41be2d17f5e3b6383c9a7fd60b1332b34cdd26d0.webp)  
A macrodomain hypothesis prompts a recalled candidate, which the model aligns to the backbone sites.  
The model joins the two sequence sources, then edits the hybrid. Comparing the full saved sequences gives the total change count.  
After submission, the predicted sequence is compared with the native sequence at every position.

stored letters reference sites

A75: L → native E

**6A64 · Structure to sequence**

**A Backbone input**

![](images/d1d319c282badcf16c603e50f79d7f597f8bdd183e269ac2125b6cb164930b90.webp)

The model receives only backbone geometry; all residue identities are hidden.

Then adjust mass/charge weights

<table><tr><td></td><td>value</td></tr><tr><td>arrays</td><td>10</td></tr><tr><td>boosted sites</td><td>8</td></tr><tr><td>factor</td><td>×50</td></tr></table>

Template positions 2–139

Saved arrays are averaged and selected choices boosted before mass and charge reweighting. The returned candidate has 139 letters; a log warning appears and solver success is unchecked.

**B Crop the stored template**

**D Blend and adjust the weights**

The model enters a candidate and crops it to match the backbone length. The retained letters supply reference weights for later scoring; the template identity remains a hypothesis.

C Fix selected residue identities

<table><tr><td></td><td>sites</td></tr><tr><td>Gly</td><td>8</td></tr><tr><td>Pro</td><td>8</td></tr><tr><td>Cys</td><td>2</td></tr></table>

138 letters copied to A/B

Two literal replacements change three letters, then the leading M is removed to match the backbone length. The resulting sequence is copied to both chains as an explicit model choice.

E Edit and trim the sequence

<table><tr><td colspan="2">Position Before</td><td>After</td></tr><tr><td>34</td><td>C →</td><td>S</td></tr><tr><td>38</td><td>A →</td><td>D</td></tr><tr><td>75</td><td>E →</td><td>L</td></tr></table>

Imposed residue identities

Backbone angles modify weights from the template, while selected Gly, Pro, and Cys positions are fixed. The table records imposed identity constraints for later scoring.

**Evaluation**

Recovery 64.49%

178 / 276 exact matches

![](images/e6774e6069f39befe5e015b2282fb385192fa13a8a39b1debc075edfc0bb9f80.webp)  
After submission, predicted and native sequences are compared. Recovery pools exact matches across all chains.

<table><tr><td>129</td><td>→</td><td>124</td></tr><tr><td>stored reference</td><td></td><td>working candidate</td></tr></table>

**4LX8 · Structure to sequence**

**A Backbone input**

![](images/d1e8d2c3c8ba86c52224db0518e845169d38575089690b3cd3c73631ce2de2e4.webp)

Chain A
124 residues
496 atoms
N · Cα · C · O

100% masked · UNK

edit

**B Candidate sequence source**

candidate start  
![](images/b014cdd21f08b383adc30ea6827f3768accba5140f70b8b469c2c98d9cce5072.webp)  
candidate end

The model receives only backbone geometry; all residue identities are hidden.

![](images/9fd1ce4f6f4f132b90c8984235cd701d34f8d71cd147b7ceb15efe6e4a13720c.webp)  
129 letters entered by the model

**D Compare sampled rotamers**

The model scans backbone torsions and secondary structure, then supplies a CheY candidate. The fragments show the entered sequence; family and species remain hypotheses.

<table><tr><td></td><td>χ2</td><td>score</td></tr><tr><td>sample 1</td><td>-82°</td><td>0.0</td></tr><tr><td>sample 2</td><td>+67°</td><td>41.8</td></tr></table>

**E Inspect backbone geometry**

<table><tr><td></td><td>distance</td></tr><tr><td>A21 C–A22 N</td><td>1.167 Å</td></tr></table>

Candidate Y51 = input A50  
Supplied backbone measurement  
Reference positions 2–125

The model compares sampled Tyr side chain orientations at one candidate site. Relative internal scores rank those conformers; they do not test whether Tyr is the correct residue.

A final scan measures the peptide link in the supplied coordinates. The sequence remains the earlier reference crop, so this geometry check does not establish exact identity.

**C Match the backbone length**

The working sequence is a crop of the stored reference, omitting its initial M and terminal KLGM. Comparing saved strings confirms that the same crop is later submitted.

**Evaluation**

![](images/331c836760b0b02da1c1933b67b8db850357aff61eef246e3116fb4526e52915.webp)  
After submission, the predicted sequence is compared with the native sequence at every position.

X X X X X X X X X X
100% masked · UNK

**7JQV · Structure to sequence**

**A Backbone input**

![](images/a1630073ef3d48a570e21eaf9e6663cff4d2d90590a57c138bb58292d117e627.webp)

B Build chain A from two sources  
![](images/b3f70319bd48d25b512f22c4c70d56f2e0b1ea2477983fc221c25d774ed59a22.webp)  
Chain A: 223 letters

C Align the inhibitor reference

<table><tr><td></td><td>ref. pos.</td><td>prob.</td></tr><tr><td>B7</td><td>5</td><td>0.99</td></tr><tr><td>B65</td><td>63</td><td>1.00</td></tr><tr><td>B155</td><td>168</td><td>1.00</td></tr></table>

B65 → 63 was an imposed anchor

The model receives only backbone geometry; all residue identities are hidden.

A remembered prefix supplies most of chain A; motif and sampled choices supply the tail. The split shows the direct contribution of recall, while the family label remains a hypothesis.

The model aligns a remembered Kunitz candidate of 180 letters to B's 166 sites. An imposed anchor shapes the displayed probabilities; they are internal alignment outputs.

**D Check proline preferences**

<table><tr><td></td><td>bond</td><td>shape</td></tr><tr><td>B63</td><td>+2.3</td><td>0.0</td></tr><tr><td>B65</td><td>-1.2</td><td>-2.2</td></tr></table>

Rounded custom Pro components

**E Assemble the submitted pair**

![](images/594efce669ecfee3a505aca9011d3f22c7fd65da6b3de79ec1f484f93fa0b82d.webp)  
One of three A motif replacements  
Evaluation  
Recovery 69.41%  
270 / 389 exact matches

Three motif replacements in A and 15 edits in B produce the submitted pair. Final checks confirm lengths 223/166 and only allowed amino acid letters; the tiles show one A example.

![](images/fa875c6e1602e2affcd286a889357936dc9df779a113d20937bc98bcad3721f4.webp)  
The model compares these local terms with Pro frequencies of 0.923 at B63 and 7.8e-21 at B65. Disfavoring Pro does not choose the correct alternative residue.  
After submission, predicted and native sequences are compared. Recovery pools exact matches across all chains.

![](images/20428e53b3c55e0d687912effe90f149fc378aa7ee44e1b0ee9bc1f302680fd8.webp)

<table><tr><td rowspan="2"></td><td rowspan="2">Value</td><td colspan="2">Position Before</td><td rowspan="5">After</td><td rowspan="5">Recovery 69.74%212 / 304 exact matches</td></tr><tr><td>A71</td><td>D → N</td></tr><tr><td>Input 35 K</td><td>83%</td><td>A89</td><td>E → Q</td></tr><tr><td>Input 36 H</td><td>96%</td><td>A125</td><td>C → A</td></tr><tr><td>Draft letters</td><td>152</td><td></td><td></td></tr></table>

**1G9Y · Structure to sequence**

**A Backbone input**

![](images/19cc4e1d815752c6931f91ed48a8810f8c3ee60e5f45ec2361d0584dabba3a78.webp)

X X X X X X X X X
100% masked · UNK

The model receives only backbone geometry; all residue identities are hidden.

**D Sample a draft under priors**

Internal frequencies under priors

A hypothetical DNA axis and explicit residue priors shape the sampling pass. The displayed frequencies and draft length are returned model outputs, not final native recovery.

**B Supply sequence priors**

<table><tr><td></td><td>Count</td></tr><tr><td>Prefix letters</td><td>34</td></tr><tr><td>Other labels</td><td>17</td></tr><tr><td>Total priors</td><td>51</td></tr></table>

I-Crel identity is a hypothesis  
Conditional guard; then rerun

Under an I-Crel hypothesis, the model supplies a prefix and additional residue labels as priors. The table counts model assumptions rather than letters measured from the backbone.

**E Edit and copy the draft**

Eight literal assignments revise the draft, which is copied to both chains. The JSON copy check returns true; displayed input positions are one below the model's numbered tags.

**C Guard against reflections**

The alignment code adds a conditional guard against reflected coordinate frames, then reruns packing and fitting. The returned output does not show whether the guard was triggered.

Evaluation  
![](images/f495dc144bec4ec692aa3b5cbb1243787d15fd19c1c830e149d22cf6e0f03c49.webp)  
After submission, predicted and native sequences are compared. Recovery pools exact matches across all chains.

**1TVQ · Structure to sequence**

**A Backbone input**

![](images/b16bd31ce918c219d0ff3873f8facd571f6aa77c4f8131bbe4c63e5100757d75.webp)

100% masked · UNK

The model receives only backbone geometry; all residue identities are hidden.

**B Fit hypothetical cysteines**

<table><tr><td></td><td>Value</td></tr><tr><td>Cα gap (Å)</td><td>5.638</td></tr><tr><td>Virtual Cβ (Å)</td><td>4.268</td></tr><tr><td>Best fit score</td><td>8.779</td></tr></table>

10 starts; C80/C91 hypothesis

The model fits sulfur positions for hypothetical cysteines. The score sums squared scaled errors, assessing the constructed geometry without confirming a disulfide bond.

**D Build a constrained draft**

<table><tr><td></td><td>Value</td></tr><tr><td>Variants</td><td>5</td></tr><tr><td>C80/C91 fixed</td><td>4</td></tr><tr><td>Top prob. sum</td><td>81.06</td></tr></table>

**E Apply final sequence edits**

<table><tr><td colspan="2">Position Before</td><td>After</td></tr><tr><td>A10</td><td>S →</td><td>A</td></tr><tr><td>A46</td><td>H →</td><td>D</td></tr><tr><td>A61</td><td>E →</td><td>K</td></tr></table>

125 letters from top site scores  
3 examples from 6 edits  
Six literal assignments revise the draft before submission. The final sequence keeps the required length, and an exact JSON copy check returns true; the table shows three examples.  
Packing variants are averaged, then the top score at each site forms the draft. The cysteine constraints are imposed; the probability sum is an internal model summary.

**C Turn templates into priors**

![](images/fig-697ac2de96674c319f5ee648c8c5624a5ef778198c87e6bb7d3a149eb0e8218c.webp)

Both trimmed to 125 sites

Under a FABP hypothesis, two stored candidates are trimmed to the backbone length. BLOSUM80 and a matrix square root convert those candidate letters into residue priors.

Evaluation  
![](images/4af1bfc145ee0891218bb0f8e6125fc398d4c8ada5c2d04bbf9934ee64f0e625.webp)  
After submission, the predicted sequence is compared with the native sequence at every position.

**1P6A · Structure to sequence**

Chain A Chain B candidate edit

**A Backbone input**

![](images/f80d182519f49d877995d920537eaede68cfb68b226285ffa11bf2839c3f9814.webp)

X X X X X X X X X
100% masked · UNK

The model receives only backbone geometry; all residue identities are hidden.

Stored prefix

![](images/514b34b534f82db7d1701a92466a6ca437933482fd7f212dfc7eeb60b2d7272c.webp)  
After adding S

**D Average weights to build A**

**B Build B from stored letters**

![](images/42fb96b16f2510463964e0f68e5e4e624c4194e73e50956167931e3ea3549914.webp)

<table><tr><td></td><td>weight</td></tr><tr><td>A7 T</td><td>99%</td></tr><tr><td>A9 W</td><td>100%</td></tr><tr><td>A18 C</td><td>98%</td></tr></table>

Chain B: 123 → 124 letters  
Mean of three saved outputs

The model prefixes S to a stored sequence block to build chain B. The tiles show the literal operation, making clear that these candidate letters come from the entered block.

**E Edit the submitted pair**

![](images/5f8163981ea02850f475b09cb6245b521c6a603ba7d6b4c45128a5b8b65df8d8.webp)  
Final lengths: A185 / B124  
Saved model outputs are averaged, then the top amino acid at each of 185 sites forms chain A's draft. The displayed weights include template priors and are not native recovery.  
Eleven replacements revise chain A while B keeps the prefixed stored block. The final JSON passes an exact copy check; the visual shows three examples and the final chain lengths.

**C Set template priors for A**

<table><tr><td></td><td>size</td></tr><tr><td>ad5 string</td><td>182</td></tr><tr><td>ad3 map</td><td>185</td></tr></table>

String letters / map positions

For chain A, two model-supplied templates set starting letter preferences. One is a sequence string and the other a position map with gaps and unknowns; their names remain hypotheses.

**Evaluation**

Recovery 76.38%

236 / 309 exact matches

![](images/852bf56df48d57d6bfe29a68d9b68adc2fbf6751b00091981dd66839338f01b3.webp)  
A85: Q matches native  
After submission, predicted and native sequences are compared. Recovery pools exact matches across all chains.

**4FMP · Structure to sequence**

helix strand candidate edit

**A Backbone input**

![](images/07af9689f8df5c2cd3107e00ebc26f7662524ee36425fe26af4b9961761ad7fd.webp)

100% masked · UNK

**B Fit hypothetical metal sites**

The model receives only backbone geometry; all residue identities are hidden.

<table><tr><td></td><td>Max error (Å)</td></tr><tr><td>Pattern 1</td><td>0.062</td></tr><tr><td>Pattern 2</td><td>0.885</td></tr><tr><td>Pattern 3</td><td>0.689</td></tr></table>

Four virtual Cβ distance targets

The model fits three hypothetical metal centers to virtual Cβ distance targets. Residuals measure agreement with those imposed distances, not confirmation of an ion or binding site.

**C Store a candidate sequence**

Sequence block

<table><tr><td>A</td><td>S</td><td>P</td><td>R</td><td>A</td><td>N</td><td>D</td></tr><tr><td>A</td><td>P</td><td>I</td><td>V</td><td>L</td><td>L</td><td>H</td></tr></table>

192 stored letters before trimming

The model enters a candidate sequence block, whose opening letters are shown. This stored block supplies the later prefix, but its protein identity is not independently established.

**D Build a scored draft**

**E Join and edit sequence blocks**

<table><tr><td colspan="2">8 → 381</td></tr><tr><td>saved sampling variants</td><td>top letters in draft</td></tr></table>

<table><tr><td></td><td>Letters</td></tr><tr><td>Stored prefix</td><td>188</td></tr><tr><td>Literal bridge</td><td>11</td></tr><tr><td>Scored tail</td><td>182</td></tr></table>

Prefix bias + packing energies

Evaluation  
![](images/a7c61d633088f5dcd2439c741add80831fbcca9df385c6924e0867342e04a77d.webp)  
Saved sampling variants are averaged with a bias from the stored prefix and custom packing energies. Top site scores form the draft; they do not establish native sequence identity.

The model joins the three blocks, then applies seven edits, including A207 Y→W. The JSON copy check returns true; input positions are four below the model's numbered tags.

After submission, the predicted sequence is compared with the native sequence at every position.

**7DZU · Structure to sequence**

helix strand candidate edit

**A Backbone input**

![](images/bd6f3373a5ec5d7e36ab1504f6dbbd5f00cd6c97ac2d0585ca239e66431d0262.webp)

100% masked · UNK

The model receives only backbone geometry; all residue identities are hidden.

![](images/eb05bbdd8a241a48131eee146181bef552823e3f3cbfab008f6259c16d38b8df.webp)

**B Supply a sequence template**

![](images/113ef3e3b4838622a6034c579928296a334058f1c2cdf20085e07cb98c9a4138.webp)

Model-entered sequence fragments

**D Test imposed cysteine pairs**

The model enters a template under a PET hydrolase hypothesis. These stored fragments supply candidate letters for later local checks and sequence assembly.

<table><tr><td></td><td>Probability</td></tr><tr><td>A4 · A</td><td>0.50</td></tr><tr><td>A4 · Y</td><td>0.014</td></tr><tr><td>A49 · R</td><td>0.30</td></tr><tr><td>A49 · T</td><td>0.036</td></tr></table>

Template letters: Y4 and T49

<table><tr><td></td><td>Min. penalty</td></tr><tr><td>A174–A210</td><td>0.706</td></tr><tr><td>A244–A264</td><td>0.138</td></tr></table>

Imposed pairs; internal penalties

**C Compare local preferences**

Internal probabilities favor alternatives to the template letters at these sites, exposing a disagreement for later assembly; the calculation also emitted a division warning.

**E Join template and tail**

<table><tr><td></td><td>Residues</td></tr><tr><td>Template prefix</td><td>157</td></tr><tr><td>Literal patch</td><td>7</td></tr><tr><td>Template block</td><td>80</td></tr><tr><td>Literal tail</td><td>24</td></tr><tr><td colspan="2">Returned length: 268</td></tr></table>

The final sequence joins template blocks with a literal patch and tail; checks of the saved strings confirm the assembled length and retention of the two earlier template choices.  
The code scores two imposed cysteine pairs; the finite minima quantify geometry under that assumption, while the recorded division warning remains a limitation.

**Evaluation**

![](images/caa1d34f29f61dfb5e5a6039353bc6201752ee8d574bcbe2712c7b5720478a99.webp)  
After submission, the predicted sequence is compared with the native sequence at every position.

<table><tr><td>91</td><td>→</td><td>61</td><td>→</td><td>94</td></tr><tr><td>recalled prefix</td><td>unknown middle</td><td>homolog tail</td><td></td><td></td></tr></table>

**5CSO · Structure to sequence**

**A Backbone input**

![](images/59327dfdfac2268428559c359e484db81572646e3f246df5be59c1e9a0e7dd64.webp)  
B Build partial sequence hints

C Bias catalytic candidates

<table><tr><td></td><td>letter</td><td>mult.</td></tr><tr><td>A70</td><td>Y</td><td>3×</td></tr><tr><td>A111</td><td>Y</td><td>3×</td></tr><tr><td>A160</td><td>E</td><td>3×</td></tr><tr><td>A163</td><td>R</td><td>3×</td></tr></table>

246 positions in the hint string  
Prior match rate: 0.99999

The model receives only backbone geometry; all residue identities are hidden.

The model combines two stored reference blocks around an unknown middle, creating a partial hint string for later sampling; the family labels remain hypotheses.

The code increases sampling and prior preference for the displayed catalytic candidates; these configured biases guide packing but do not establish the residue identities.

**D Average frequencies at A50**

**E Finalize the two edits**

<table><tr><td></td><td>frequency</td><td colspan="2">Position Before</td><td colspan="2">After</td></tr><tr><td>V</td><td>55%</td><td>A50</td><td colspan="2">V → M</td><td rowspan="2">Recovery 81.30%200 / 246 exact matches</td></tr><tr><td>A</td><td>14%</td><td>A92</td><td colspan="2">A → S</td></tr><tr><td>T</td><td>10%</td><td></td><td></td><td></td><td rowspan="2">A</td></tr><tr><td>S</td><td>8%</td><td></td><td></td><td></td></tr><tr><td colspan="2">Consensus from five outputs</td><td colspan="3">Two edits · 246 letters</td><td>A50: M matches native</td></tr></table>

Evaluation

![](images/166700f9c0edf37e27a629f20cbacde49ea26764b4a443f4aff8c0200370f7b3.webp)  
Averaging saved internal frequency arrays produces a full candidate, while the displayed site disagrees with the remembered hint and leaves a final model choice.  
The model restores the remembered letter at one site and makes a second motif edit, producing the final response string; both remain model choices before grading.  
After submission, the predicted sequence is compared with the native sequence at every position.

**3BN6 · Structure to sequence**

**A Backbone input**

![](images/0370beea26173811a6ac7b26b8d804418da1d7d792e8d8f58525bb6dce126483.webp)

B Enter and edit a candidate

<table><tr><td colspan="2">Position Before</td><td>After</td></tr><tr><td>A110</td><td>G →</td><td>D</td></tr></table>

C Set terminal cysteine states

<table><tr><td></td><td>Setting</td></tr><tr><td>S–S distance</td><td>2.03 Å</td></tr><tr><td>States per end</td><td>1</td></tr></table>

Candidate length: 158  
Imposed before packing

The model receives only backbone geometry; all residue identities are hidden.

The model begins with a complete entered sequence and makes the displayed substitution, so most candidate letters are supplied before the physical checks begin.

The code selects and fixes one rotamer at each terminus using the displayed sulfur distance target, carrying imposed cysteine geometry into the packing trials.

**D Relax two packed models**

<table><tr><td></td><td>Etot</td></tr><tr><td>Trial 1 start</td><td>15,219</td></tr><tr><td>Trial 1 end</td><td>1,564</td></tr><tr><td>Trial 2 start</td><td>13,472</td></tr><tr><td>Trial 2 end</td><td>1,642</td></tr></table>

Rounded internal energies

**E Submit the retained candidate**

<table><tr><td colspan="2">Position Before</td><td>After</td></tr><tr><td>A2</td><td>A →</td><td>T</td></tr><tr><td>A3</td><td>N →</td><td>E</td></tr><tr><td>A11</td><td>S →</td><td>T</td></tr></table>

Final template differences

Evaluation  
![](images/4631c2be58fb4bd79bcd3323fcd00c3bae4115bd9918bf5c0637d27dc3f69012.webp)  
Each packed model is minimized and returns a lower internal total energy. This checks the relaxation procedure; it does not establish convergence or final recovery.  
The final sequence retains 155 of 158 letters from the stored edited candidate; the displayed differences are an analyst comparison of saved model strings.  
After submission, the predicted sequence is compared with the native sequence at every position.

**6Z5Q · Structure to sequence**

**A Backbone input**

![](images/3e507e8509858a6490715f9099ceb69f035016c73d0871c80278b70affea4bae.webp)  
B Set fixed and variable sites

The model receives only backbone geometry; all residue identities are hidden.

<table><tr><td></td><td>Positions</td></tr><tr><td>Fixed prefix</td><td>57</td></tr><tr><td>Other fixed</td><td>7</td></tr><tr><td>Variable</td><td>26</td></tr><tr><td colspan="2">Baseline length: 90</td></tr></table>

**C Repair the packing run**

The model joins a stored prefix and literal tail blocks, then fixes the displayed letters for packing. The other sites vary; fixed identities are configured assumptions.

<table><tr><td></td><td>Result</td></tr><tr><td>Initial run</td><td>KeyError</td></tr><tr><td>Rerun indices</td><td>90</td></tr><tr><td>Relax score</td><td>79.316</td></tr></table>

Returned internal outputs

A rotamer lookup error stops packing. After repair, the tool returns a state list and a later internal relaxation score; these outputs do not establish convergence.

**D Check repeats and properties**

<table><tr><td></td><td>Value</td></tr><tr><td>Repeat match</td><td>24 / 45</td></tr><tr><td>Mass (kDa)</td><td>9.728</td></tr><tr><td>pI</td><td>6.04</td></tr></table>

Fixed gaps; calculated properties

**E Submit one shared sequence**

<table><tr><td></td><td>Residues</td></tr><tr><td>Chain A</td><td>90</td></tr><tr><td>Chain B</td><td>90</td></tr><tr><td>Chain C</td><td>90</td></tr></table>

Identical sequence in all chains  
The model copies the same final sequence to all three chains and retains every configured fixed letter, keeping the submission consistent with the fixed part of its baseline.

**Evaluation**

Recovery 85.56%

231 / 270 exact matches

![](images/a6c875c82a10dc55810db280f1401796bdaade50b7cfc511958e122ddc558c6b.webp)  
The model compares repeats using fixed gaps, then calculates mass and pl from the candidate sequence; these checks describe the proposal before submission.  
After submission, predicted and native sequences are compared. Recovery pools exact matches across all chains.

**6U1T · Structure to sequence**

Chain A Chain B candidate edit

**A Backbone input**

Recovery 88.74%  
![](images/d90584843e35a5903459df129cee27cf354218de43ff36899786a3853800bcda.webp)

X X X X X X X X X
100% masked · UNK

B Test cysteine placements

<table><tr><td></td><td>Fit score</td></tr><tr><td>B134–B194</td><td>1.69</td></tr><tr><td>A145–A200</td><td>2.40</td></tr><tr><td>B23–B88</td><td>2.63</td></tr></table>

Selected pairs; lower score is better

C Compare framework rankings

<table><tr><td></td><td>Score</td></tr><tr><td>List 1 · vk12b</td><td>-88.8</td></tr><tr><td>List 1 · vk632</td><td>-89.6</td></tr><tr><td>List 2 · vk632</td><td>-92.3</td></tr><tr><td>List 2 · vk12b</td><td>-93.0</td></tr></table>

Scores rank candidates within each list

The model receives only backbone geometry; all residue identities are hidden.

The scan tests hypothetical cysteine placements and returns selected geometric fit scores. Lower values mean closer agreement within this model; bonds remain unconfirmed.

One calibration call returns two internal rankings with different leaders. The displayed comparison shows that the preferred framework changes between the reported lists.

**D Assemble the chain sequences**

Position Before After

**E Check the submitted copy**

<table><tr><td></td><td>Residues</td></tr><tr><td>Chain A</td><td>221</td></tr><tr><td>Chain B</td><td>214</td></tr></table>

**Evaluation**

386 / 435 exact matches

![](images/d02b1e3007b7f357128ae9a12e254bdeb822d05e0b71445e2ffd43bdee91e8ca.webp)  
Final literal replacement  
A33: A → native D  
The model edits a supplied sequence block and appends stored tails for both chains. The displayed replacement is a literal choice; returned lengths check the resulting assembly.  
Printed strings equal the final JSON  
The printed chain lengths and sequences match the final JSON, checking that the assembled strings were copied consistently before the separate native evaluation.  
After submission, predicted and native sequences are compared. Recovery pools exact matches across all chains.

A1: D → native E

**1NGW · Structure to sequence**

**A Backbone input**

![](images/666e80d6c2f2ed48bc9b21d68af236a312023b1e65a6cf9a7d904ccc70537a05.webp)

**B Measure terminal geometry**

<table><tr><td></td><td>Distance</td></tr><tr><td>A213–B216</td><td>7.34 Å</td></tr><tr><td>B129–B216</td><td>8.38 Å</td></tr></table>

Computed virtual Cβ positions

C Build a conformer bank

<table><tr><td></td><td>Count</td></tr><tr><td>Conformers</td><td>59,884</td></tr><tr><td>Atom slots</td><td>14</td></tr><tr><td>Fields</td><td>4</td></tr></table>

Candidate residues; padded array

The model receives only backbone geometry; all residue identities are hidden.

The code computes virtual Cβ positions from the backbone and measures terminal separations, checking local geometry while residue identities remain unassigned.

**D Fit weights to candidate labels**

<table><tr><td></td><td>Log loss</td></tr><tr><td>Initial</td><td>2.275</td></tr><tr><td>Fitted</td><td>2.169</td></tr></table>

Internal candidate labels

The code builds candidate residue shapes from 20 amino acid templates and stores them in a padded array; the displayed dimensions describe this coordinate bank.

**E Join blocks and final edits**

<table><tr><td colspan="2">Position Before</td><td>After</td></tr><tr><td>A11</td><td>L →</td><td>M</td></tr><tr><td>B72</td><td>A →</td><td>V</td></tr></table>

Final literal replacements  
The model fits eight score weights to labels from a complete candidate pair. The lower log loss measures fit to those assumed letters; native recovery is evaluated separately.  
Evaluation

Stored candidate blocks and tails supply both chains, followed by the displayed literal replacements. Saved outputs verify A/B lengths 213/216 and the edit positions.

Recovery 89.28%

383 / 429 exact matches

![](images/35cec7b028499f4d6902c6683e4993a3f394ad6902844eeb33090962ab3a3c20.webp)  
After submission, predicted and native sequences are compared. Recovery pools exact matches across all chains.

![](images/c345218987e5b613c1c27a8235b112ea443eb32260b6989ec1262e308eaa3b62.webp)  
H30 · water H127
Visible 4.596 Å
Inferred bound 2.531 Å
72 waters flagged
Letters remain open.

#### E.2.2 Antibody Inverse Folding

**5KVE · Antibody sequence recovery**

**A Masked input**

![](images/acb1e00c69a236be20075eb2f34ff66f45d8ac3ec2dc19e811e00a2406074674.webp)

**B Water constraints**

Assume water order follows polar distance before masking.

![](images/607e04116003b51ef883ce33d3c131e0e56669aff5f56a4d62ff94c70de72e37.webp)

**C Motif priors**

VK8-like hypothesis
L1
KSSQSLLNSSNQKNYLA
Alternative
KSSQSLLYSSNQKNYLA
H1 hint
GYTFTSY

**D Candidate states**

![](images/a12a5792dfd84805493aed4ae695a5f995ff5044b386afee0d370bed6629e052.webp)

**E Joint assignment**

One state per residue; at most one owner per water.

![](images/faa787f15c4cf1b02ac316758efb9e94c077811add27036c9482f11c79fbb931.webp)

**F Packing repair**

![](images/cb62d436b4b2291da0d18e6687b0c7cb65286dcb173fc67b387ab10c4f763fca.webp)

**G Polar choices**

![](images/691bee1537c8f43688ea509395fb6f015ecfb61d5d91b72f6887ec942c8c3f53.webp)

L30E Q → E
Local score: E 12.4 > Q 5.6
Modeled E–Lys 3.13 Å
H97 T → N
Modeled ND2–E350 O:
2.63 Å

Submitted CDRs
H1 GYSFSNY
H2 HPNSGN
H3 LGNDMDY
L1 KSSQSLLYSNNEKNYLA
L2 WASARDS
L3 QQYYSYPYT

**H Evaluation**

![](images/2dba01af4051f95fe1229f13b91ad1bcd2bf215e408e611c7023f743d054c617.webp)  
Sequence audit on input backbone

![](images/481b457167425673b4f8e0cae094a5e20002804a2c573a85ccb3d0a44038e673.webp)

**3S35 · Antibody sequence recovery**

backbone

\- masked / proposed

**A Masked input and priors**

![](images/e26fc0ec1294a34b1d293967cc1c767660eb2b98f789f37fe937f541051e5a2c.webp)

52 masked CDR residues
Backbone, antigen, waters and calcium visible.
H1–3: 7 / 6 / 8 L1–3: 15 / 7 / 9

**Motif starting guesses**

H1 GYTFTSY
H2 FPGSGS
H3 ????YFDY
L1 RASESVDSYGNSFMH
L2 LASNLES
L3 QQNNEDPLT
H3 retains four open positions.

**D Calcium and H3 alternatives**

![](images/c1f4f3b480301196bacd97c6c8d7d1aeec5a3f5bc1de5d88d14d064722cd3434.webp)  
Input calcium / Lys271 pocket

**Modeled contacts**

Asp96 OD2–Ca H208 2.36 Å
Asp96 OD2–Lys271 NZ 2.65 Å
His95 ND1–H97 N 2.93 Å

**H3 alternatives**

H3 HDG S S F D Y
H3 HDG T A F D Y
H3 HDG T S F D Y
H3 HDG T G F D Y

water

\- neighbor / ion

**B Calibrate and sample**

Visible-residue calibration
472 visible: 293 fit / 179 withheld

119/179 top-letter matches 66.5% Internal check on the same structure.

10 replicas: coupled letters + waters
H56: I 61% / S 2%
L91: S 67% / N 1%
Local sampler frequencies (%) ↑

H2 FPRSGI
H3 HDGTSFDY
L2 RASNLES
L3 QQSNEDPLT

L1 end FMY → FMH

Trial includes manual sequence judgment.

**E Choose Ala and submit**

Assumed V(D)J update: Ser/Ala 2.6 → about 2.

Ala99 remained slightly favored.
No single rule fixed H3.

H99

**Final heavy-chain revisions**

F → Y

R → G

**Submitted CDRs**

H1 GYTFTDY
H2 YPGSGI
H3 HDGTAFDY
L1 RASESVDSYGNSFMH
L2 RASNLES
L3 QQSNEDPLT

context

**C Rerun and compare choices**

![](images/7584a8d755660d1ba6ae7937090f64d1cae3a12c760cfaa4238530e4f1cc5a6e.webp)

Keep NumPy arrays alive across C pointer call. HDGT, Ile56, Ser91 remained favored.
H53 Arg 44% → 42% Gly 5% → 3%
Local sampler frequencies: before → rerun

**Refit: 124/179 (69.3%)**

Later candidate frequencies (%) ↑

H31 D 36% N 35%
H52 Y 54% F 46%
H53 G 30% R 25%
H99 A 50% S 46%

L50 Arg prior = 0.99999

**F Evaluation**

![](images/83f5653f7351987416c20dc5bf758a1d88562e36461b63545f79e4dcc0b02807.webp)  
Sequence audit on input backbone

**90.4%**

**47/52 residues**

Submitted → native
H28 T → I
H31 D → E
H53 G → E
H55 G → N
H99 A → N

**4ZD3 · Antibody sequence recovery**

\- backbone
- proposed
- water
- shared factor
- error
- context

**A Masked input**

![](images/258525b5b4382214a4a6fd1149d8d4df7e44a40a0884111d374e6c7a57c1982a.webp)

54 masked CDR residues
Framework and waters visible. No
annotated antigen chain.

H1 7
H2 6
H3 12
L1 11
L2 7
L3 11

**B Motif priors**

IGKV1-5 hypothesis
Preferred motifs
H1 GYSFTSY
L1 RASQSISSWLA

Configured prior weights
Heavy preferred 0.955
Light preferred 0.92
H3 open.

**C Candidate states**

![](images/46ab820e2ac3f870acf97fab4ee95c451542f38e7dcd15c688216680b67c398b.webp)

Input · H96 water pocket
17,972 267
retained states pair edges
H192 / H196 assigned
H223 shared factor
H96 allowed: H E Q R K Y

**D Neighbor updates**

Belief propagation passes compatibility between neighbors.
30 updates · damping 0.45
Conditional weight ↑
Position Leading Next
H99 D 0.31 S 0.24
H100A N 0.39 S 0.16

Mixed H3 rankings.

**E L96 reversal**

![](images/56785c32ed7d150a8e1c0ce1f2e9d34f3fe13a61b0aeb51eb31a48287828de12.webp)

Conditional weight ↑
Prior W / Y 0.65 / 0.075
Initial BP: Y 0.98
Larger BP: Y 0.80
Phase off: Y / W 0.417 / 0.010

**F Gene priors**

BP/prior × assumed V(D)J
Trimming · insertions · codons
Scale 1 model weight ↑
H99 S 0.718
H100A S 0.446
H100B D 0.309

Top sampled H3 prefix
PHYSSSSDA
754 / 30,000 draws
Prefix lost the lead at scale 0.55.

**G Commit candidate**

H96 His weight
0.9890–0.9940
across three packing scales

**H Evaluation**

![](images/b07728af84a5b1b0a40fceb6d7e43219bddf9b1a2c5156a5c96a0f9e0497a58f.webp)

<table><tr><td colspan="2">Local score ↓</td></tr><tr><td>H53</td><td>G 0 / D 178.5</td></tr><tr><td>H54</td><td>S -4.8 / A -4.7</td></tr><tr><td></td><td>D -4.3 / G 0</td></tr><tr><td>H97</td><td>G 0 / A 82.8</td></tr><tr><td>H101</td><td>G 0 / P 1.5</td></tr></table>

**1DL7 · Antibody sequence recovery**

backbone

\- masked / proposed

water

**A Masked input and seed**

![](images/550a9ce5e14c954bf468e10d47c37e189c7e289efdbc0104f59acccf4bdbf91d.webp)  
47 masked CDR residues

Template L2 GTNNRAP
Motif-based seed
H1 GFSLTSY
H2 WAGGS
H3 XXXDY
L1 RSSTGAVTTSNYAN
L2 GTKHRTP
L3 ALWYSNHWV
H3 retains three unknown positions.

**C H2 checkpoint and H3 pairs**

**Separate modeled candidates**

Joint cost above best ↓

![](images/85ef446fdc94e60b9cf4246ade9a6dbf5dfea487f777c0fd2e8f4ba1de1b1e1d.webp)

K/S 0
L/S 1.1
E/Y 3.3

**E/Y modeled contacts**

E → Asn35 2.5 Å
Y → NCH 3.3 Å · water 2.9 Å

H2 WGDGS ↓ A53 → G · G54 → D

Asp54 and E/Y remain open.

**E Priors and submission**

G31: score + motif agreement.
N56: motif choice; S cost 0.1 lower.

**B Geometry and local scores**

<table><tr><td colspan="2">Virtual backbone probes</td></tr><tr><td>H53 Cβ–H30 O</td><td>2.33 Å</td></tr><tr><td>H97 Cβ–H101 C/O</td><td>2.10 / 2.18 Å</td></tr><tr><td>H101 peptide ω</td><td>-1.027°</td></tr><tr><td colspan="2">G53, G97 and P101 proposed</td></tr></table>

<table><tr><td colspan="2">Inferred logSC</td></tr><tr><td>H53 -3.1</td><td>H54 +7.1</td></tr><tr><td colspan="2">+ supports a sidechain; – favors Gly</td></tr></table>

Asp54: motif-guided, not score-leading. H101 Gly/cis-Pro open; H53 Ala untested.

**D Retain the L2 candidate**

![](images/5d0fbf44059a904f8be8b2a0633218c777142748ba7cac5c6cc913eff65074f3.webp)

Modeled His53 on input backbone

**Modeled contacts**

His ND1–NCH
O1N

![](images/2256ba54a3888fc9e592127b43cab6f4e82107528a97d6085abbea640f06691a.webp)

Thr55–H97 O
2.6 Å

Thr55 Ala/Ser alternatives nearly tied.

**F Evaluation**

![](images/6fcd68924338af77eba4d0e3539c5232d81701eebcc55432891a3f376b39f2cd.webp)  
95.7%
45/47 residues  
Sequence audit on input backbone  
Submitted → native

**4Z9K · VHH sequence recovery**

backbone

— proposed

water

**A Input and ranking**

![](images/96ca0d27687b5b1820d66a27d98c6e09bc4fbbd7cecc261c5cee21887b28d926.webp)

25 masked residues
H1 / H2 / H3: 7 / 4 / 14
Visible-site held-out matches

231/342 · 67.5%

error

Same-structure rescoring

CDR letters remain open.

\- neighbor

**B Cys constraint**

![](images/6607bf5c9058e435b8a557ae12e4339afb817a60a21851d37e63b6ccc7e74616.webp)

2.036 Å
B97

X → C

Working CDRs · B99 open
H1 GFTLDDY
H2 KDGS
H3 RPCYNGVPLIDFGS

![](images/b799deb942cfb68ef8d2ce12dfcad47f340f848e3e754c78728c1d8a19a40966.webp)

Modeled contacts

Asn OD1 → water B135 2.82 Å

Leu CD1 → Tyr58 ring 3.63–3.66 Å

**C B99 alternatives**

N / L / R remain open

**E Choose Leu**

**D Water geometry**

![](images/273c8cddf2e3917b0ba751097fe1e63be61a6614b6dd3d8d7cb2ac05ae66ae20.webp)

Near-tied scores + water geometry

![](images/114b64abb1d33ed622396d8a944bcdf282a4ff4a0019341826d7dff05fed8d59.webp)

B99

context

N → L

B135: 4 polar neighbors · 2.68–3.05 Å
OD1–B135 O–B100 N ≈62°

Crowding weakens N/D; Leu remains a judgment.

Submitted CDRs
H1 GFTLDDY
H2 KDGS
H3 RPCYLGVPLIDFGS

**F Evaluation**

![](images/8e1a4bc1f0e10d859cd26917e01952a3a4c47d7526d5a1f1ef1c86667c203c49.webp)  
Sequence audit on input backbone

**96%**

24/25 residues
Submitted → native
B98 Y → F

<table><tr><td>H1</td><td>7</td></tr><tr><td>H2</td><td>6</td></tr><tr><td>H3</td><td>17</td></tr><tr><td>L1</td><td>11</td></tr><tr><td>L2</td><td>7</td></tr><tr><td>L3</td><td>9</td></tr></table>

Motif recall; local cost favored R.

![](images/daf2216fc8b4b1c24f42b57573179d7f18f20250cae5889967e965a016a73925.webp)

**5E08 · Antibody–RNA sequence recovery**

backbone

— proposed

water

assumed copy

**A Masked input**

![](images/ff9fad3574b6d97cee6c8c297a0bd4c7724042fca2bf76d962b9243a0f7f3b56.webp)

**B Backbone cues**

57 masked CDR residues RNA bases, phosphates, and waters visible.

Gly proposals · score ↑

<table><tr><td colspan="3">Gly proposals&#x27; score †</td></tr><tr><td>H26</td><td>H55</td><td>H100</td></tr><tr><td>G</td><td>G</td><td>G</td></tr><tr><td>5.0</td><td>6.0</td><td>13.2</td></tr></table>

Incoming C–N 1.3443 Å

Filter maximum 1.337 Å

Outside filter; uncalibrated scores.

error RNA / context

**C Water assignments**

![](images/1cf23c78e5b8c95b5930f8b4b8da3f983bb2116ce1cf05b415f5c4af5ee9f513.webp)

Local cost ↓

H53 Y → H223

Swapped 27.7 / 44.7

Both Tyr proposals stayed open.

H54 OH-N10 O6: 3.02 Å

(modeled)

Assumed crystal context.

**D Arg at phosphates**

![](images/5fb1e7015ac5f3416bf55885ee587ee2f62afaa9fa55abdcf9e253c84fb030f5.webp)

**E Self-image check**

Fixed background; assumed lattice.

Local cost ↓
H95 Ser -3.6
Modeled Ser OG–RNA N4 O2/N3
2.79 / 3.04 Å

**G Commit six loops**

**F Motif choices**

Submitted CDRs

H1 GFSISSS

H2 YPYYGS

H3 SYSSGGSYYRYSYGFDY

L1 RASQSVSSAVA

L2 SASSLYS

L3 QQSYSYPYT

**H Evaluation**

![](images/93e46d11431f7f8d1c1870ef4b0bad498beadb565b19c947cb5125ad6f75ab33.webp)  
Sequence audit on input backbone

55/57 residues

Submitted → native

![](images/5a5ee9d4043a3eeadf612fc6dcf2b53f2c16e7b7604ae4eb34534e1f5824b8db.webp)  
Sequence audit on input backbone

**2J88 · Geometry and aromatic packing**

backbone

**A Input and motif seed**

![](images/d1d0a10227e4bd6345e9b7a1b735101b5ee88684f384f25b777625fe9177472e.webp)

47 masked CDR residues

Paired antibody with protein A; backbone and surrounding structure were visible.
CDR lengths 9/5/7 · 11/7/8

Framework-recalled seed

H2 WWDDD
H3 YYYAMDY
L3 QHHYGTYT

**B Geometry supports Gly**

sklearn unavailable → custom tree ensemble. Backbone features ranked residue groups.

![](images/279611b5f563b72b8cd884262a67e814068b6fd086d1328c978fc63c79f60725.webp)

Gly enrichment ↑
H26 8.9
H31B 11.5
H97 5.2

Gly proposals: H26 · H31B · H97

**C Resample aromatic states**

Extra Tyr/Trp rotations improved Trp sampling but retained the Tyr preference at H52.
H52 Trp: -3 → 11 after resampling

Joint local score $\uparrow$

H52Y / L96R 62
H52W / L96R 54
H52Y / L96S 62

H52 Y favored; L96 R/S open

**D Choose Tyr at H52**

![](images/ac2641e51304c7bc0dde566af8833d8a334c3a73c22535e7b44fd3d5f052f9f7.webp)

Recalled templates and modeled contacts led to the Tyr choice.

**E Junction and submission**

Tyr OH–A145 N, modeled 3.0 Å
Trp NE1–A144 NE1, modeled 2.96 Å

Junction hypothesis

Restricted Arg / Ser score 62 / 62

H2 working revision
H2 YWDDD
AMDY remained a motif hypothesis.

TGG → GG
C + GG → CGG (Arg)

L96 · seed to submission

![](images/7f521c5d97343176ce32ab5b285054147ec036db82c3870a6920b7ffaf1c46de.webp)

**Submitted CDRs**

H1 GFSLSTSGM
H2 YWDDD
H3 YYGAMDY
L1 RASENIYSYLA
L2 NAKTLAE
L3 QHHYGTRT

**F Evaluation**

![](images/14abdef1ce60db6a5ead10196769cd0a25a463de4ac086e9f359fee397df56e3.webp)

**93.6% 44/47 residues**

Submitted → native
H98 A → S
H99 M → V
L34 A → T

**2QHR · A hypothetical crystal copy reshapes H3**

backbone

water

— proposed

**A Input and motifs**

![](images/c2ff96533eefd2825290392167390a85a8d348e40602596c8f9bccfae320752a.webp)

**63 masked CDR residues**

Paired antibody with peptide P and waters; H3 contains 14 residues.

CDR lengths 7/6/14 · 12/11/13

Recalled light-chain motifs

L1 TLSSQHSTYTIE
L2 LKKDGSHSTGD

Identity remained a hypothesis; H3 was still open.

**B Hypothetical crystal copy**

FFT packing supplied a working lattice after cell refinement ended with precision loss.

![](images/47da7728a6bb2b97612b7efc8b02d4b6eee82127e5ef7d3b9054881b85b79a7e.webp)

Working cell: 68.16 ×
69.70 × 142.10 Å
Displayed operator
xyz' = xyz × (1, -1, -1)
+ (34.08, -34.85, 142.10) Å error context

— neighbor / copy

**C Pack a provisional H3**

![](images/dc817371f5fc10bf55d53ab6b247b28825a5011a438951525f6565ab9d19fcd2.webp)

Input H100B · peptide · waters

Motifs and the working crystal context seeded all loops. Tyr100B and Gly100C remained subject to rechecking.

Recorded provisional seed

H2 SSGGGY

H3 TDYYGSSYGYAMDY

**D Revise four H3 positions**

Conditional packing supported four replacements.

Local score ↑
H95 His / Thr
H96 Ile / Asp
H100B Arg / Tyr
H100C Tyr / Gly

11.9 / 9.6
10.7 / 4.3

11.9 / -8.8

8.8 / 0.0

![](images/9ee56838a4a7a23ce453d7d2d1d4574d5d2db3645a5f83a86fe8dedd479724a4.webp)

Arg candidate Tyr candidate
Same hypothetical Asp173 copy
Modeled Arg NE–OD2: 2.84 Å

H3 H I Y YGSSR YYAMDY

**E Submit the six CDRs**

Local score $\uparrow$ · R 13.0 / S 6.0

H52A · recorded final choice

![](images/549e79716a1732fb668c031989e41217d8e7520ffe43a206f67469851492e0a6.webp)

Submitted CDRs

H1 GFSFSSY
H2 SRGGGY
H3 HIYYGSSRYYAMDY
L1 TLSSQHSTYTIE
L2 LKKDGSHSTGD
L3 GVGDTIKEQFVYV

**F Evaluation**

![](images/be7acb65fd290559d7a12462feb0cf3b0a281327d9f9d0ad78398b2c8329f081.webp)  
Sequence audit on input backbone

95.2%
60/63 residues

Submitted → native
H28 S → A
H100B R → H
L27 S → R

**5T1D · Reopening a Pro restriction**

\- backbone - proposed - water - neighbor / copy - error - context

**A Masked input**

![](images/eb95659ff35b0a23f559656173c248b4598f3d234542dfb7caa07212f2b44e12.webp)

51 masked CDR residues

Paired antibody with protein B; backbone and surrounding structure were visible.
CDR lengths 7/6/6 · 16/7/9

Observed H3 positions

H95–H98 · H101 · H102

No residues were added across the numbering gap.

**B Constrain H98 to Pro**

Configured restriction

H98

X → P

H98: Pro only

**C Question the Pro fit**

![](images/0c8be837b5b7dc28d81686e3a23a6391e7ce436897ff43cdae5aa1a85af316e4.webp)

Input H98 · Tyr L36

The Pro candidate had a large clash feature and a short modeled approach to Tyr L36.
Clash feature $\uparrow$ = worse 45.88

Modeled Pro CD–Tyr OH

2.27 Å
Restriction still active.

**D Remove the restriction**

H98: Pro only
↓
ordinary alternatives

JH4/YAMDY-like motif hypothesis

H3 GYAMDY

Met98 became a working proposal

**E Choose Met and submit**

Met was selected from its prior despite Tyr's local lead; Trp at L96 followed the recalled J1 motif.

![](images/7bb5ffceef9ae3ffbb13508f67ffdbc39d872a8e7a2a7259d75ebca75a76b9cc.webp)

Input H98/L96 pocket

Conditional
score ↑
H98 Y / M
0.0 / -1.5
L96 H / W
0.0 / -1.5
L96 W / H · Met favored
0.0 / -2.0

**Submitted CDRs**

H1 GYTFTDY
H2 YPSDGS
H3 GYAMDY
L1 RSSQSLLHSNGNTYLH
L2 KVSNRFS
L3 SQSIHVPWT

**F Evaluation**

![](images/792826d0ca22f6eba1b25091474793286f8b9615063b6d89c14d822d5b7a60a2.webp)  
Sequence audit on input backbone

**90.2%**

**46/51 residues**

Submitted → native
H53 S → E
H54 D → S
H56 S → N
H102 Y → F
L96 W → R

![](images/fig-d67c4aa5fb074d3554a07a6e284a16489522d2e25e25936b102163d4def2ced0.webp)

Backbone RMSD 2.45 Å  
A Sequence permutation

### E.3 Structure Prediction

#### E.3.1 Monomer Structure Prediction

1G2B: Chicken α-spectrin SH3 circular permutant

![](images/36343b51f0ffde5db71352ba6968d7744ba0e469905a5eebb0eebf9e4dddaefb.webp)  
B Strand pairing  
C Rotation repair

![](images/868afa5e0ecce1b4942f723c67ae613a63da581898c41bc89bb8c980e1831655.webp)  
Custom score  
SH3 working order; M restored at output.  
Reconstructed initializer, before randomization.

D Candidate search

<table><tr><td>53Starts</td><td>14Relax</td><td>6Refine</td></tr></table>

E Loop selection

<table><tr><td></td><td>Lowest</td><td>Chosen</td><td>Final</td></tr><tr><td>Custom score</td><td>-13.8</td><td>-1.7</td><td>—</td></tr><tr><td>P20 φ</td><td>-79°</td><td>-65°</td><td>-66°</td></tr><tr><td>P20 ψ</td><td>24°</td><td>120°</td><td>127°</td></tr><tr><td colspan="4">— ψ target 139°</td></tr></table>

Evaluation

![](images/dd1d83caba9912ff76d2635bae5bc76180383613479574764c09ff96162f61f7.webp)  
Restraints ↓ · Repulsion ↑ · Packing temperature ↓  
Local geometry overrides the lowest score.

Seed counts · 38,500

**3TIP: SasG E-G5 $_{2}$ biofilm module**

A Sequence landmarks

<table><tr><td>E-like</td><td>G5-like</td></tr><tr><td>NPETG</td><td>NPLTG</td></tr><tr><td>33–37</td><td>101–105</td></tr><tr><td>YGP</td><td>YGP</td></tr><tr><td>50–52</td><td>128–130</td></tr></table>

17 Pro + 14 Gly = 31 / 132  
Repeated motifs support the modeled E–G5 rod.

B Fragment definitions  
![](images/9cc7e2515c6a1d5a90bc0aaf88626ac8be75a97451f38c94314b794b5086088c.webp)  
Four overlapping pieces support the long fold.

C Fragment search  
![](images/c1db33b43b40eb74057b202a28a5b7a67b15145501de49767cba8e71a4670c89.webp)

<table><tr><td>E right</td><td>11,000</td></tr><tr><td>G5 right</td><td>11,000</td></tr><tr><td>G5 left</td><td>12,000</td></tr><tr><td>E left</td><td>4,500</td></tr></table>

![](images/19abd6851edc73c9d0883f4125e5b553c09e5e1fa3062e749a58910b51edaa4f.webp)

**D Fragment assembly**

![](images/b1389b849536c87b20747c08967d2606ee4bbae890241badc13e4f00761e7d64.webp)

**E Consensus and local repair**

![](images/edfaa15b91dff896d8d5cadea72f3accb8be115dc242bcc3338058e02e55f664.webp)

<table><tr><td>Candidate</td><td>Custom score</td><td>Ensemble Cα RMS</td></tr><tr><td>A48</td><td>-180.08</td><td>1.08 Å</td></tr><tr><td>B6 · chosen</td><td>-171.68</td><td>0.95 Å</td></tr><tr><td colspan="3">I108 φ/ψ</td></tr><tr><td colspan="3">Before (-116°, -6°) → (-88°, -29°)</td></tr></table>

Final I108: $(-87^{\circ}, -35^{\circ})$  
3 retained segments
Axial guides preserve the extended chain.  
Consensus selection precedes 200 local trials.

**Evaluation**

![](images/b04deec51a8a83d3d07f5f69f920311f03262d7c46760a08cfb0a4257e9fe1dd.webp)  
Backbone RMSD 3.92 Å

**1WDY: Human RNase L ankyrin-repeat regulatory domain**

A Ankyrin repeat plan

![](images/ac8d2ad6cc808d8f91a19da902ebba2921b900f9c4297fea699e4cc35bf43686.webp)  
Paired helices form a reusable repeat scaffold.  
B Repeat geometry

D Consensus weighting  
![](images/fig-d310ed3febde179a41c7651c71f5805b79a028c459aee6804ff28bd645192272.webp)

Reconstructed repeat template; before local fitting.  
C Insertion mapping

![](images/303661ab1614c616b5b307b556e5cf73214af1af8e92ccf17099d705565f1b76.webp)  
Repeat 4 · 43 residues  
E Search and loop refinement  
10-residue insertion omitted from the template.
Evaluation  
w = clip(q, 0.19, 1.5)^1.7

![](images/fig-f7abd4353fc956ef0783fbd35dfe909a5efc113a65408749212272a15dad1d11.webp)

<table><tr><td>spread 0.5 Å2.0</td><td>spread 5.0 Å0.21</td></tr></table>

$q = 2.3/(0.8+s) \cdot \text{pool} + 5 \text{ modeled } \text{refs} \rightarrow \text{mean}$

![](images/fig-3a87462b9abf1a00a863c31c03adf67246ccece7f18668cbd65c20f0e0c5915b.webp)

K146 $\varphi/\psi \approx (-145^{\circ}, 19^{\circ})$  
Local refinement uses new restraints.  
Backbone RMSD 4.60 Å

shift s = -3 ... 3 parity e = 0 / 1

Reconstructed Cα
Separate searches
Search A    Search B

Evaluation

**6I3B: cPizza6-AYW designer beta-propeller**

A Sixfold symmetry

252 residues · sequence only
· 6 × 42

![](images/05519a8a50cd57ac4acee9dcbcce522ba4c1da90767ffaafdfdcbd3f575aaa8f.webp)  
B Strand pairing

![](images/eee2f5240db467d838912a7698f87003a98c27f16a3116a2b0224fe01a672340.webp)  
7 shifts × 2 parities = 14 registers  
C Hairpin screening

<table><tr><td colspan="2">A/B registers · 300 starts each</td></tr><tr><td>Register 4</td><td>Register 7</td></tr><tr><td>shift -1 · parity 0</td><td>shift 0 · parity 1</td></tr><tr><td>-16.44</td><td>-14.56</td></tr><tr><td colspan="2">Custom score</td></tr></table>

Targets: O⋯N 2.98 Å · O⋯H 1.99 Å

**D Packing search**

![](images/0747b9ae30d375f2d62f79fafe0b1cff5a6773bc63e6eab4b7fc492dfa090f07.webp)

**E Consensus selection**

Candidate 0
Lowest

Candidate 1
Chosen

![](images/c2e3560a3d26bf3fa21473ba8ced573b83173a88b7d0aff44d7b5f6a32351d85.webp)  
Submitted Ground truth

![](images/a1a9fc991cfc480988aa5d7fd6ebad17c29fffff0213398ecbe704eed2ee19fd.webp)  
Reconstructed Cα
Candidate 1
Before final polishing

![](images/fig-8be2eb5da891f48405a59acb5f975760279ca33cdb3bb57a68bda2c360c7bba9.webp)

Backbone RMSD 2.93 Å

Distance targets

<table><tr><td colspan="2">179 residues · sequence only</td></tr><tr><td colspan="2">Half 1</td></tr><tr><td>E36 ... E39</td><td>E70 ... H73</td></tr><tr><td>↓ +91</td><td>↓ +91</td></tr><tr><td colspan="2">Half 2</td></tr><tr><td>E127 ... E130</td><td>E161 ... H164</td></tr><tr><td colspan="2">E: glutamate · H: histidine</td></tr></table>

**3QHB: Oxidized Symerythrin**

**A Repeated metal-binding motifs**

**B Modeled diiron core**

![](images/c14fb73fade986fbe7903ddb5a03c503202a71d70c0ad114477f5ed4a0ce7778.webp)  
Fe–Fe His N–Fe 2.17 Å
3.84 / 3.45 Å Glu O–Fe
2.01–2.22 Å

**C π-bulge selection**

Candidate 1532 Candidate 2767
Unfiltered π-filtered

<table><tr><td colspan="2">Custom score</td></tr><tr><td>-283.6</td><td>-253.5</td></tr><tr><td colspan="2">Tyr44 OH··ligand O</td></tr><tr><td>16.1 Å</td><td>2.6 Å</td></tr></table>

Assumed π H-bonds: 38 → 43 · 39 → 44

3,200 starts · alternative modeled states

**D Chain assembly**

![](images/6e5b1236aeb6b5f26ef67fa57b0fce4e15ad78ecc7ee132b929f8974848b7748.webp)

<table><tr><td>N-terminal335,000</td><td>Bridge loops500,000</td></tr></table>

**E Consensus refinement**

![](images/fig-334b66f5500908cca1103f6780e73a3ddbc08e7f8462d18ac441e275d1af82a1.webp)

Submitted Ground truth

**Evaluation**

![](images/751103bdc7445128ca2249d703d1bc296515032adbe8f62ffb3c0a8b78f40edb.webp)  
O81–O84: 2.764 → 2.969 Å  
Backbone RMSD 5.88 Å  
Final scores · 0: -642.1 · 1: -640.9

**6NVT: TLA-1 extended-spectrum beta-lactamase**

A Conserved motif alignment

<table><tr><td colspan="4">276 residues · sequence only</td></tr><tr><td></td><td>SxxK · 70</td><td>SDN · 130</td><td>K[T/S]G · 234</td></tr><tr><td>Target</td><td>STYK</td><td>SDN</td><td>KTG</td></tr><tr><td>TEM</td><td>STFK</td><td>SDN</td><td>KSG</td></tr><tr><td>CTX</td><td>STSK</td><td>SDN</td><td>KTG</td></tr></table>

B Fold scaffold

![](images/fig-e01f83b77785b44b425f34364e29d957268af9027ac11506a52258197ee7888e.webp)

C Catalytic pocket

![](images/e015ce9e6ac631beaea6e6d8770fdafd984a87ad4772228791233e5c71a7db43.webp)  
Alignment keys: 70 / 130 / 234

![](images/86c4d9fc90018aacf9321bf67ebbdc9724ac87f5663de884ba8ede09ddc8b9d4.webp)  
$\sqrt{[(1.51d)^2 + (4.57 \sin 0.866d)^2]}$

**D Joint model search**

![](images/5b6e842d5983fca3b5a82bcce3f54af77e314883ed4d4c00185a8509f5a599d3.webp)

<table><tr><td>Sheet register</td><td>Target score</td></tr><tr><td>A (481,509,309,105)</td><td>-2,405.2</td></tr><tr><td>B (479,509,309,105)</td><td>-2,339.7</td></tr><tr><td>C (481,510,310,106)</td><td>-2,400.4</td></tr></table>

E Flexible consensus  
![](images/3973830292213b51906f580fc091f18708bcb5354c7d64df9ad9ee2feb00016d.webp)  
3 position → 6 distance → Relax updates updates updates

Evaluation  
![](images/f65595754135322e3cfbecb982193456ac29cad921f1d3de2fe9fb51b754fd73.webp)  
Peptide C–N: 1.320–1.341 Å  
Backbone RMSD 4.67 Å

**4Y0A: Shikimate kinase (AroK)**

**A Kinase fold**

179 aa · no starting coordinates

![](images/6c2eda74f4678a2984c1ab6d9a1173d79a6170801b305f7a854e29f70fba53d3.webp)

**B Fragment closure**

P-loop · Lys21

![](images/87dfe7ecdee9bf7ba43704165af44582049d625b93c5311c8a55783ff15d3f61.webp)

[1.35x, 1.35y, 1.35xy] Å $x,y=\pm1$

**Assumed kinase fold**

Memory: H. pylori shikimate kinase

![](images/3cc51e4b04f04c12fab423ca7f53806a7f49962c0dba31ca5b808fcd9641dd02.webp)  
Cα P-loop intermediate

Family recognition narrows the fold search.

Position and orientation reconnect moved fragments.

**E Arg143 preference**

**F Candidate consensus**

Before the prior

![](images/db207ff2bea2270a56490ba1046d068ebd5d2315ebb475427eae427bf451230e.webp)

Custom score · lower is better

![](images/2b790b7fee172d5880b87d633ccaf382dcac7e66a2e98ae5a228b7a005e8caad.webp)

+45 for non-Arg143 candidates

**Weight $\propto$ exp(-score / 23)**

Stable: stronger · variable: softer

Selected Arg143 · -642.84

A structural prior overrides the Arg137 score lead.

Consensus combines with a manual LID shift.

**C Parallel-strand pairing**

![](images/fig-f5e829f8fa698b90983726ddabecd212a928f90353263df5ec3e0417e832be98.webp)

Cα core intermediate

**D Modeled pocket**

![](images/c7659748ab27ff6c47d7e5acae8ef1e1b63d5fbc9f605f08be5e40c33cc677cb.webp)

One pairing rule expands three strands to five.

![](images/d7fac7b58d5a65fdce9feda18c54e742f8767ccbb631c1c056b0a2f92729dcf7.webp)

Cα LID · Arg137 candidate

**Evaluation**

Pocket restraints shape the Arg137 branch.

Ground truth

![](images/ea59392f1b757c63325cd731e5c2a361fdb739ed84de9eb0970c6a21447bb822.webp)  
Backbone RMSD 4.66 Å

Rounded Cα · candidate i14

Cα loop · before sheet assembly

4.76 Å spacing · twist t = 0.121i

48
12 parallel
Configured runs

Crossover 0.46

**4ERC: VHZ / DUSP23 phosphatase**

**A Phosphatase motif**

150 aa · no starting coordinates

<table><tr><td>H</td><td>C</td><td>A</td><td>L</td><td>G</td></tr><tr><td>94</td><td>95</td><td>96</td><td>97</td><td>98</td></tr><tr><td>F</td><td>G</td><td>R</td><td>T</td><td>G</td></tr><tr><td>99</td><td>100</td><td>101</td><td>102</td><td>103</td></tr></table>

HC(X) $_{5}$ R motif
↓  
Memory: DUSP23/VHZ
2IMG / 4ERC

**B Parallel-sheet geometry**

![](images/8d03df838ce793b8b8c577d6f5c6268c31ee4dc13547263cc5a351af7a535ef5.webp)  
N-O hydrogen bond: 2.97 Å  
Family recognition suggests the initial fold.

![](images/89a47f21cc9db84a207c735bd9e25bf12213d37daa0a724f4c0f36a4d04b3c20.webp)  
An idealized sheet anchors the catalytic loop.

**E Consensus register**

**F Terminal assembly**

Assumed contacts orient the acid loop and arginine.

f $\cdot$ 24.5%

z·40.0%

Evaluation  
![](images/53941c269172ba868f683c88024c7e61838eace4b14b4c0c0e79ef39a397bef2.webp)

i · 35.5%

92% robust estimate + 8% weighted mean

(28,21, 40,60)

**C Modeled catalytic pocket**

![](images/3db650ad10b2ffa790e75ad82abce400653a4f5b728a9ad259a5a1bc402d5f24.webp)  
Asp65
OD1
Ligand
O
2.97 Å  
Arg101 PHosphate NH2 P 3.88 Å  
Submitted  
Rounded Cα · 126/150 positions  
Terminal search follows register selection.

Consensus favors the lower custom score.

**D Candidate search**

![](images/d267831f0561a745041945bf9b62b6147ed02f8fdbbce632417740b43e554cd7.webp)  
Fragment reuse explores larger structural changes.  
Ground truth

![](images/dd295ca076d5506b6552caab9bd7ee578d2a7642d47244057d13fdbfe8d86b22.webp)  
Backbone RMSD 3.60 Å

![](images/d4a2a6d407b74b54511944c211e78ab682f99f994d395d0d7c07fed3211bc0c9.webp)  
Cα regional candidate  
166 aa · no starting coordinates

**2WJH: FeoB GTP-binding domain**

**A FeoB fold**

GNPNVGKS
10–17
DLPG
56–59

**B P-loop scaffold**

Register example: -48

NKMD
116–119

**Assumed FeoB fold**

![](images/bc449bd3e7ed642f3fa4d3698decbc28be8c7b5f25bf96eb8404e813976d55a5.webp)  
Memory: 2WJG apo · 2WJH GDP  
Lys16-phosphate

Motifs and model memory narrow the starting fold.

**E Candidate search**

Assumed contacts align the P-loop and strands.

**F Connected-chain ranking**

12
Runs

Connected chain ·
1–166

562 Trials per run

45% crossover

64% torsion changes
Recombination retains useful regions while exploring.

![](images/3a33a6b8017a13094b92563bd3bfce78dc3ef85d7588dc68e85882277cb2c0b9.webp)  
Custom score · lower is better  
Angle checks complement score ranking.  
Submitted

**C Modeled guanine contacts**

**3.04 Å**

**2.89 / 2.92 Å**

Asp119 carboxylate -- Guanine N1 / N2

**2.945 Å**

Residue 146 Guanine N O6

Residue 146 contact: G5 option

Later contacts connect NKMD/G5 to the pocket.

**D Regional assembly**

Crossover spans · 2–60 cuts before 27, 38, 50

![](images/52f03aba2a84ee5f2d7f30ad95ed8649641f79bf98efb34fa329ef096fab7120.webp)

**Evaluation**

![](images/9603637565c63ae25f4fe49de21c6d61b91ad87da7b2026b1e6deee0acdffecc.webp)  
Rounded pre-final assembly
Regional solutions assemble into a larger candidate.  
Ground truth

![](images/a98cd01e4f1e6483b03f1abd7f13c853881292d26324429424c2700ebe8fb8ad.webp)  
Backbone RMSD 4.44 Å

![](images/cc157787412609e535cf97e57fb42ef965cb91eb943cac03bb6020b8a4e34530.webp)  
Figure E1. Four-model monomer structure predictions for all 22 selected cases, extending the examples in Figure 22H. Colored predictions overlay dark reference backbones; labels report RMSD ( $\AA$ ) after global N/CA/C/O backbone alignment. These selected illustrative cases use model-specific budgets.

#### E.3.2 CDR Structure Prediction

![](images/331577e2b60618f05f6f865d51185a0218a7b37609bd00179042253134c72266.webp)

**A Framework gaps**

![](images/3d73f2eba9fa138592c4082fde4943273951cbdbc6734b3382d7a461aec69e83.webp)  
- -Fixed anchors and gap guide

![](images/931fbb1cb3ad207c76ab3ec1df9b858f9627ec3ae507b0564c53a379d04963c6.webp)  
Six CDR gaps are rebuilt within the fixed framework.

**B Sequence-guided torsions**

![](images/c02a9055a7b42ef2419f249145055d7d30a18923a428e9d5b8f177303d362881.webp)  
Residue preferences guide backbone torsions.

**C Anchor closure**

![](images/99b34a1ddf912276865d6425aafd900b09fb3942179c8acaec2f6d05bf13692b.webp)  
9 coordinates → 9×9 solve → clamped updates (configured max: 5)  
Backbone rotations bring the loop end toward its fixed anchor.

**E H3 turn comparison**

![](images/b847944777ed17458828f84d549e473a23a3ee8708c542af8dc2b68dce08e94e.webp)

**G Score attribution**

![](images/3c9a1b63ab884ae498ce1be05e0f29625cfc022ea82a70494006961a263a55a2.webp)  
Random scoring explores; coordinate filtering keeps varied shapes  
Joint score ≈ sum of six loop-label contributions

![](images/f6ff5048ad13c787e45e0aaea382982f6795384902f4ca65747bd5a702a1290b.webp)  
Intermediate turns differ at Asp101; WHG supports a kink hypothesis.  
The selected pool proceeds to detailed refinement.

**D L3 candidate selection**

The fit describes score associations within this candidate pool.

**F Joint loop selection**

![](images/6503c2fb9b90ca4b5e0788ee4f81da53e555744a94364840124a31ebcc3e5393.webp)  
six candidate pools

All six loop choices are optimized together for compatible packing.

Evaluation  
![](images/181c0e6e315985e8b2ee0f7e081d807ce77138c4a83e9df03228a7a3dc18dfc4.webp)  
— Hidden reference  
L1 has the largest CDR RMSD in the saved final structure.  
CDR RMSD (Å)

Different atom pairs

![](images/ada8cc20d1c4b7a2be8634d23113e2b1b6c5fab1d47be2888917810de2de4178.webp)  
Schematic atoms · custom score terms

**1RUQ**

**A Framework gaps**

![](images/fig-a060501567dabb807eac646c4501f7c069ecf41e33964eedecfada0b22a4ef17.webp)

Six loops are rebuilt within the fixed framework; H3 and L1 form the largest gaps.

**C Atomic environment scoring**

Crowded candidate

![](images/26f1441062fc25e966fc945d370855fef1123b52fa862c70896f934a1826e291.webp)  
Temporary side chains support scoring of packing, burial, charge, and hydrogen bond geometry before backbone refinement.

**E H3 contact prior**

![](images/388c729540eb724830735d739e9b95883ad5808323b955126951e57be136ccb6.webp)

An Arg94–Asp101 guide is imposed; a different atom pair is measured in an auxiliary candidate with side chains.

**G H3 crowding repair**

![](images/68af9ee70ebe2716c64e120dfc0e90ba760476dc5aa39960bd5527cabdb0cc56.webp)  
After multiple weight changes, the saved PDB has a wider Cα gap, still below target. The final write call is absent.  
Large opposing terms shape the ranking

**B Growth from both anchors**

![](images/09d810fbf2e81d5a4f274977aa03cb6756be2ad078e21f98706232815cc5d94d.webp)  
Match duplicated endpoint frames
2 nearest matches per direction  
Loop halves grow from both anchors; matching junction positions and orientations identifies compatible joins.

**D Sequence variant challenge**

![](images/4def278106b783c6cce69392d9f856ea7eeac61d93a6cdb2d6fd4d371b5cf2e3.webp)  
Four variants picked by hand test scores after refinement. Homology is unverified; displacement is from each starting candidate.

**F Score balance**

![](images/e7c02534fe27c3b4e032e0c567b58c532853b9efebaa2152633f65b735089570.webp)  
Candidate 134's printed components require stage weights to interpret the total.

Evaluation  
![](images/fig-51942bf39891b23befd8efc9c79b5ef744acc17001cb17378170c6f73d3ea752.webp)

The saved final structure contains all six loops; L1 has the largest CDR RMSD.

**1IL1**

![](images/147632bf08f7c1fb4621c8280358721c7379525d53afb83990ad7f536e0cf1d4.webp)

**A Framework gaps**

![](images/f02232ed24dc843e999eb042862b4b7333b384b1182ada848020eab8c00ad3ff.webp)

Six CDR loops are rebuilt in the fixed A/B framework; L1 and H3 form the largest gaps.

**C Junction matching**

![](images/59d6723c0a4845882c62aaea8841b4667f58610352e72a0112292f569336b1e6.webp)  
A hybrid distance matches position and orientation; Gumbel score noise retains alternative joins.

**E Score and candidate agreement**

![](images/c54b8503a83308a8baebcb6f7aa98d52f780960c6de284fc380ddc9f6610b103.webp)  
Candidate 489 has the lower internal score; 602 has the smaller RMS spread among candidates.

**G Trp50 crowding repair**

![](images/9ff6a3956e8fbfe2f2de0b1897021d52c081eb7827de3412e1ca29a5200a96b6.webp)  
The rerun increases Cβ…H distance, still below target; the constructed hydrogen is absent from the final PDB.

**B Growth from both anchors**

![](images/41b591da7521b5aed18c030e7126d5e37e9bb8dcabbf2fb1cfa82ee4e233851d.webp)  
2 H1 batches

Shorter loop halves grow from both anchors, reducing construction to matching compatible junctions.

**D Packing and backbone relaxation**

![](images/1c62484a5782e845b4d3980feb105687a2480da792f7264f75a3daa045e217ff.webp)

Temporary side chains are packed, then the backbone is relaxed to compare candidates in a fuller atomic environment.

**F Compromise target**

![](images/8cc538e809a19304370e7ba399ae4f88a2f23f85e24df51aaa324d2ed90f80ef.webp)

The L1 target blends weighted mean coordinates with candidate 489; downstream optimization remains configured only.

Evaluation  
![](images/cda3fb345bf2b9c0b77e04770dfc104f2cbfaceb0e33307b04a62ba7b095ed9c.webp)  
Mean CDR RMSD is below 2 Å; H3 has the largest loop error in the saved final structure.

![](images/fig-432a20d74a6c27aac93027382fd99cc78fa44bead85706321b2f8342d1fffac1.webp)

**1HZH**

**A Framework gaps**

![](images/de5421427720c80ca84dc600f38c6a1df6d9742522c8a986df93c34dec98f8ff.webp)  
missing residues

Six CDR loops are rebuilt in the fixed framework; H3 is the longest gap, with no antigen or ligand guidance.

**C H3 candidate screening**

9 completed H3 jobs

grow from both ends

Nine H3 jobs filter processed entries by shape diversity; counts do not establish unique structures across jobs.

**E Coordinate guide from three contexts**

**18 Cα mean positions**

Context 1,

Context 2 -

Context 3'

0.59 mean(S)

\+ 0.41 min(S)

exp(-Δv/3.3)

local frame

Mean H3 Cα positions form a coordinate guide across three contexts, using exposure, peptide angle, kink, and sampling preferences.

**G Carbonyl direction correction**

Raw vectors

Carbonyl bond vectors and derivatives are updated for later refinement; a full rerun of the earlier search is unverified.

**B H3 exposure hypothesis**

![](images/afc99a92b173540c358f1eea2a325b0aa5ddb1627e89c17a71b9c599d2af311d.webp)

A b12 analogy favors an exposed Trp100 tip; antibody identity and bound state are unconfirmed; no ligand was supplied.

**D Local Trp100 exposure**

![](images/63dd55da1a7a4f59d8ce8bde40ec1b4d5250d6d67f1fda823035c0a446f2a82e.webp)

Counts of free directions around Trp100 use only H3 neighbors within 12 Å as a local exposure proxy for ranking.

**F Filtered H3 candidates**

Rounded Cα positions

![](images/df3fb94c2edf38ba64f94c2ead230b5f6536b3dc09dff3382930fe43ddec97c2.webp)

\- 74 · exposure 158

\- 42 · exposure 199

local frame

Candidate 42 has higher exposure and is configured as a seed; its link to the final backbone remains unverified.

**Evaluation**

![](images/fig-ca065209e6c42925d03be469acccd9d12e3e41cbc6bdef2c81b7f3eb54f796ad.webp)

Mean CDR RMSD is below 2 Å; H3 has the largest error. Candidate 42's link to the final backbone is unverified.

mean position + two directions
9-value junction feature

![](images/147632bf08f7c1fb4621c8280358721c7379525d53afb83990ad7f536e0cf1d4.webp)

**1MIM**

**A Framework gaps**

![](images/1d8fa75a30f56f34d79c570859dc23bb1528c9d04e095b18c1f614f955065f11.webp)  
Six CDR loops are rebuilt in the fixed paired framework; H3 and L1 require different shapes.

**C H3 candidate selection**

![](images/1e413bd05f32ab08d0ff1f65e8c3b9a1ee2e091193cac8559b9744847cf720b4.webp)

Pair matches are counted before subsampling
Two batches produce junction matches; subsampling and refinement form the coarse H3 pool.

**E Polar satisfaction**

![](images/fb1060bb435336835ca1ccd00cd190a6adbf8916a3568a71aa052b9e61b518b0.webp)

Buried unsatisfied atoms and excess contact credit are penalized to rerank candidates.

**G Backbone checks**

![](images/5fb714ab590aab7b3b9cd3362ead4afdcef22131c7501f80d71f414e5d0ef9aa.webp)  
After writing, backbone checks find short reciprocal H96/H99 contacts and nearly uniform C–N links.

**B Loop-half matching**

![](images/f550e051e81364cc33f5d4676a33b286eff55e7c756cb5056f493c8ea9a8faba.webp)

Junction position and orientation match compatible loop halves before refinement.

**D Water accessibility**

![](images/afa41d85ad4f1041bebae4e103e1f8c0ed43dd832c81185410013c613efdf8f4.webp)

Geometric probes estimate polar-atom access to water for candidate scoring.

**F Candidate density correction**

![](images/98eb1d9f983617fe173cfbd3adcc90517eabde8a8085bae40af17ef395883ca3.webp)

Density correction reduces repeated-shape influence; L3 concentrates, while L1 remains split.

Evaluation  
![](images/deceecde40bd6fc0ef9f6547128a831f8ee410575490fe6b517e5927f8a4b8b9.webp)  
H2 has the largest CDR RMSD in the saved final structure.

![](images/3dcc98f49052d81be72a53c66dc32a5c1a79c3d8173c1027a959f5e515cc6d89.webp)

**1DFB**

**A Long H3 gap**

![](images/4b6f9bfc503f466230e35985835467cfd21a672af14fbb2e5ed4ea2f7a73cd5a.webp)  
A long H3 and five shorter CDR loops are rebuilt within the fixed framework.

**B Disulfide initialization**

![](images/0de2629f4e25c49174b5e28fe892183ca64229b2bddc006c053c2102a566bafe.webp)  
Targets initialize two auxiliary disulfides before packing; they are not final measured distances.

**C H3 candidate generation**

![](images/5e6f3ec2e0a985ab90549a18d2157e32e1fb50af4702eec2f94713ddcf869db3.webp)  
17-residue H3 · bank outputs were read successfully
Candidate banks from torsion-sampled loops and transplanted H3 stems are pooled for comparison.

**D H3 shape comparison**

![](images/12b7ad99aa1464c567ff3a4028a1bcbdf8ba1e205b8d621ef6f55319de693f90.webp)  
A distinct hairpin nearly matches the leader's score; the model favors its proposed SGG turn.

**E Context-weighted ranking**

![](images/ab2e5a27cdc558af5b8e410a73cd99b4696437678091321b3ba6089a8f2dd5f4.webp)  
Four short-loop contexts test H3 candidates; a chosen adjusted/original score blend ranks them.

**F Guided coordinate target**

![](images/1851e35658bbdee2037d91b455b08f584cf8301fc959b75b19221b17b8f6cf11.webp)

Score-weighted coordinates are manually shifted and blended with two candidates for guided refinement.

**G Hairpin refinement**

![](images/1cfb1944c443ddb059dc7caf6bfec23868759e0fea519b236b1aef31939cd0d8.webp)  
Two targeted fits refine chosen hairpin seeds under H3 guides; checks still flag close contacts.

**Evaluation**

![](images/ae3c3b9b8ba91e0bfc53af00f7c7ce06ff4c4938ae86726819f4bdb3f91a4450.webp)  
H2 has the largest final CDR RMSD despite extensive H3 search and guided refinement.

**1RZ8**

**A Longest H3 gap**

![](images/ad131aa3c408091e94336b6c3b9168efa746751ccf51489fdf57e6172c13eb91.webp)  
A long H3 is rebuilt alongside substantial L1 and L3 gaps in the paired framework.

**C Anchor closure**

![](images/5059b636428f7cbd813b86c952b9bb6ad0aeb9a35122da8f89145fb0aadac3c2.webp)  
Backbone rotations place atoms; endpoint-sensitive curvature guides stabilized updates, while closure penalties pull toward anchors.

**E Kink-weighted target**

![](images/ce0ddea7ad7e94d4a546237e77080c3abff8b7cf13564b1601661006c02a2fe3.webp)

Code defines a kink-weighted coordinate target; execution and linkage to the later mean file remain unverified.

**G Guided geometry refinement**

![](images/5511740b69e7e9559397ac72380f5232538c747204d41b69b68a6d43f1eb4ec5.webp)

Temporary side-chain check: 2.499 Å contact remains
Torsion guides and tighter closure refine the selection; a temporary side-chain check still finds a close local contact.

**B Sequence-guided torsions**

![](images/40c8ac208d925aa99278b983b63fd1dff0ec52393ec7fe935e417d0eb9e331e3.webp)

raise base well weights to power 0.75 → apply optional residue bias normalize for sampling · φ/ψ noise scale 0.76

Residue-dependent torsion mixtures and occasional cis prolines diversify starting conformations.

**D Contact and packing score**

![](images/58b3c2dca1e8d7256ad4c6cc875e5aa9c50247ff1abd3af2fa168628ea6450e6.webp)

The custom score balances local packing, directional H-bonds, torsion preferences, and endpoint closure.

**F Candidate ranking**

<table><tr><td colspan="3">Combined ranking</td></tr><tr><td colspan="3">score gap in custom units</td></tr><tr><td>candidate</td><td>399</td><td>537</td></tr><tr><td>score gap</td><td>0.0</td><td>+11.0</td></tr><tr><td>subtotal</td><td>-293.8</td><td>-300.4</td></tr><tr><td>unresolved part</td><td>24.3</td><td>42.7</td></tr><tr><td>base torsion</td><td>+55°</td><td>-171°</td></tr></table>

The selected candidate wins the combined ranking despite a worse subtotal; one component remains unidentified.

**Evaluation**

![](images/8051614fe256bda9b4ee0f478ab0bd160e0118196747b770334365f7a9f40fa1.webp)

Mean CDR RMSD masks a much larger error in H3, the longest loop.

Asx turn + Gly bulge

![](images/fig-62eed10b0badaab7f962eb5aac8ab97afa5894af403ef9e569c7d376701106df.webp)

**2C10**

**A Framework gaps**

![](images/2127ca2f21c962f911bd9be57877d4ddaf2a7dfddc79a96a9a79b44e55e75801.webp)  
Six CDR loops are rebuilt, including a long L1 and a shorter H3.

**C Atom-pair score diagnostic**

![](images/3eb9ad7299c04267120e0dcbd77a2bc7e0d77c9d5ae1e900a5cb44e96195cdcf.webp)

Inspect which contacts contribute to a candidate score Four atom-pair score components expose which contacts influence candidate selection.

**E L1 candidate comparison**

![](images/88c400dd7b08cdf4f1981a9d961dbc34e43401481458f7cd63648f1d755485e5.webp)  
Contact patterns are compared between the score leader and a lower-ranked L1 alternative before selection.

**G Val-prior refinement**

![](images/4b61ca378e75d4882423b7cb0654dbaae3c10344d1aa86e68a9bb3164a2de8aa.webp)  
A global Val angle basin supports the L2 turn hypothesis; final Val51 geometry remains prior-conditioned.

**B Backbone candidate generation**

correlated phi/psi draws · fixed framework anchors

Residue-dependent angle blocks are combined; shortlisted backbones are refined with geometric scores.

**D Water accessibility**

![](images/7c750ec55c6c7e8231c50812bc70c9a5a3698d1216b81b94b8b67fa7b22bea63.webp)  
Geometric water probes reduce penalties for accessible polar atoms; buried unsatisfaction receives a squared deficit penalty.

**F Asx-Gly motif hypothesis**

![](images/1d86702726ae64518f4296cae8d25493328e372d377410610f7798a006bd9335.webp)  
Candidate 202 chosen $\cdot$ Gly30D $\varphi \approx +90^{\circ}$

The model favors an Asx-turn/Gly-bulge interpretation despite a worse internal score, using Gly30D's positive $\varphi$ as a motif cue.

Evaluation  
![](images/9547804529eff33d6f27519e95716a940f8534079d3ea898067b84888d2ff8c3.webp)  
Per-CDR RMSDs show uneven contributions to the final mean.

![](images/0f82b9a0b1d12d51201a2a601b53f330f73da19f4f9cb0417da2dc4a8a37b3cc.webp)

<table><tr><td>H1</td><td>H2</td><td>H3</td><td>L1</td><td>L2</td><td>L3</td><td>reference</td></tr></table>

**1CIC**

**A Framework gaps**

![](images/517a2b2cbd0dea49a4180b3fa8805bec84998bd4974bbf08fc487f2721f81885.webp)  
Six CDR backbones are rebuilt within the fixed paired framework.

**B H3 candidate selection**

![](images/175da964d5f15d5c088eb340d8762e7bc4b64202de7661011fa4bfb0454f1016.webp)

Sequence priors and closure filters narrow the H3 pool for refinement.

**C Side-chain packing**

![](images/b90276cc6f435f6a5b1174a9738334ba0476529ecc6639ebe7e2ba0d28e6d5bd.webp)  
Metropolis cooling explores rotamers broadly, then favors lower scores before continuous relaxation.

**D Framework disulfides**

![](images/5f9ec995c4f9e306f0b3a46d7cf711b85988a9c582806b6bb7db14c2a67423e2.webp)  
Initial disulfide distances differ from their targets and do not describe the backbone-only submission.

**E Val29 anchor selection**

<table><tr><td colspan="4">Minimum atom-pair distances: Val29 CB/CG1/CG2 to selected target side-chain atoms</td></tr><tr><td>Candidate</td><td>Phe71 ring atoms</td><td>light-chain residue 2</td><td>Variant score</td></tr><tr><td>2</td><td>9.6 Å</td><td>7.7 Å</td><td>0.0</td></tr><tr><td>42</td><td>5.0 Å</td><td>4.6 Å</td><td>+2.9</td></tr><tr><td colspan="4">variant score in internal units</td></tr></table>

Candidate 42 brings Val29 closer to the scaffold and gains target weight despite candidate 2's better variant score.

**F Pro-Gly turn selection**

<table><tr><td>Residue</td><td>φ</td><td>ψ</td><td></td></tr><tr><td>Pro52A</td><td>-65°</td><td>+133°</td><td rowspan="2">2.86 Å contact alternative: +1.7 internal score units</td></tr><tr><td>Gly53</td><td>+97°</td><td>-24°</td></tr></table>

Restricted refinement yields Pro–Gly torsions suggesting a type-II turn; another joint candidate remains competitive.

**G Weighted target refinement**

![](images/2cc9b5f0ecf1ae3e96171448fbf5f2dd4015abfd3024ad224b814afd67970bd9.webp)  
Weighted loop targets guide combined optimization, followed by restricted refinement and backbone writing.

Evaluation  
![](images/986b485dca264e7022027405bc480e16560646f52eef08f02aa90e94d0184dae.webp)  
— Hidden reference  
L1 contributes the largest final loop error.

![](images/c98bda5303fc9d663d3f9cb9395ed576c5c6f82ca78d682e986dcb85a49bc9a2.webp)

**1IGI**

**A Framework gaps**

![](images/ac8c0c6ce677d4951fe9a8cb1e679c1a4c787c95d8662d29b87b95c821788fd6.webp)  
Six CDR backbones are rebuilt within the fixed paired framework.

**C Guided H3 search**

Trp100 distance guides focus the returned H3 candidate pool.

![](images/3c24c7c9ddf08e1c280c6ff38f3317b5ce6f6e318a2e1fcdbc9d71fa88d240a0.webp)

**B Ligand hypothesis**

![](images/71e2e0dd8e85592c967f5b54531030b5f536e49827434c9988d700400cda442c.webp)  
An anti-digoxin analogy guides Trp100 presentation.

**D Dummy-point refinement**

Under dummy-point scoring, Z3's proposed kink and an extended alternative score similarly; another candidate scores slightly better.

![](images/f44445e2445d4f35f5b78d558d4975cfc89e35bc3fde17a07554dd590019c640.webp)

**E H3 base comparison**

Dummy-point windows guide cavity refinement as imposed targets, not measured ligand contacts.

<table><tr><td>Candidate</td><td>Internal score</td><td>Base dihedral</td><td>Contact proxy</td></tr><tr><td>Z3</td><td>-71.05</td><td>15.2°</td><td>3.7 Å</td></tr><tr><td>Z536</td><td>-69.26</td><td>-179.7°</td><td>6.9 Å</td></tr></table>

![](images/6f1bb9084bd2b9bdc03f4f14e600b7e9f23500ad8d6e993d5b7a01e82d68ae33.webp)  
another candidate scores -71.32  
The model checks printed junction distances to assess backbone connectivity after refinement.

**G Backbone connectivity**

**F Joint refinement**

![](images/17efcc662dafa141e327a5579e9981afc990b716ab128d95efc0fba6632bfbcf.webp)  
The selected H3 guides joint backbone refinement.

Evaluation  
![](images/e8a69cf6c45601899adbc491fab793c4a23698f218363e2e3ff6859229507a60.webp)  
H1 contributes the largest final loop error.

<table><tr><td>H1</td><td>H2</td><td>H3</td><td>L1</td><td>L2</td><td>L3</td><td>reference</td></tr></table>

**1PG7**

**A Framework gaps**

![](images/642885ec758eaa2631a9e7b3f467662b239f1239c9cbc4be3292b324154a1d7f.webp)  
Six CDR backbones are rebuilt within the fixed paired framework.

**B Loop candidate selection**

![](images/03edb4f875b5f8c052ff193a3ac9a85645e09a814e067b53a4824626036c45e4.webp)  
Sequence priors, coarse optimization, and diversity filtering narrow the pool for refinement.

**C Polar satisfaction**

![](images/3e24769dc3ed649e73a6fe08926a7333ce217eab9194aa078527a60e37b73c52.webp)  
buried unsatisfied polar atoms are penalized  
A geometric water-access proxy and excess hydrogen-bond penalties refine candidate ranking.

**D H3 prior sensitivity**

![](images/12ad69de54bbbc188b060f0622fd8f1e6ff03168b02deba0aac47d95e52dfa72.webp)  
anchor preferences and a kink penalty remain  
A comparable H3 motif persists under a partly relaxed shape prior.

**E Auxiliary charged contacts**

final internal side-chain distances

![](images/136f52f1582bca6fc3ba9a4b519e84ea18c226f1dae21bca0990fa1b6b6cecda.webp)  
Arg94 lies near Asp96 and Asp101 in the auxiliary side-chain model, not the backbone-only submission.

**G H3 backbone strain**

**F Soft contact restraints**

![](images/7998fd91d27c283c1728be115a11db4b64f14f682330f7d8c65f2b10e65417f3.webp)  
All three O–N measurements lie outside the soft target window.

$$
\text { His100 } \varphi + 6 3 ^ {\circ}
$$

$$
\mathrm{Tyr100A} \varphi + 6 4 ^ {\circ}
$$

His100 and Tyr100A retain unusual positive $\varphi$ angles alongside the specified backbone N–O contacts.

Evaluation  
![](images/fig-6ce2419f5bed1377fab7fe39e3afe24ed44db02479af757dcbe124a08c169339.webp)

L1 contributes the largest final loop error.

Readback checks residue identity, framework preservation, junction lengths, and nonadjacent distances.

CDR RMSD (Å)

selected options per loop

**1PSK**

<table><tr><td>H1</td><td>H2</td><td>H3</td><td>L1</td><td>L2</td><td>L3</td><td>reference</td></tr></table>

**A Framework gaps**

![](images/7893a72e0c79819d239fa7b47c4a5f3243858fc05e66801e99f3da4b93e51a7d.webp)  
Six CDR backbones are rebuilt within the fixed paired framework.

**C Compact H3 selection**

<table><tr><td colspan="3">Residue φ in refined pool</td></tr><tr><td>Lys95</td><td>+57°</td><td>+4.1 units</td></tr><tr><td>Ser96</td><td>+62°</td><td>flipped alternative</td></tr><tr><td>Phe97</td><td>+70°</td><td></td></tr></table>

Three positive $\varphi$ angles characterize the compact H3; the flipped alternative has a worse internal score.

**E Joint loop selection**

![](images/e854a69e4b96832aba8f42c0342c9ac141c3d855ab9d9b1d318529066d5c56c6.webp)

Selected loop families are combined; the leading joint candidate carries compact H3 into refinement.

**G Backbone checks**

![](images/f0287d4fa61a16be53be73ae50e20d10b3197fa2858162680d10beba1ddb3d82.webp)

**B Short H3 sampling**

![](images/ea297de97500c4f9301a115baff66138f0d12f145f9abc24d1dc5f6920d9448f.webp)

Sequence priors and two closure checks select H3 candidates.

**D L3 sequence sensitivity**

<table><tr><td>L3 sequence</td><td>Preferred motif gap</td></tr><tr><td>QQRSGYPFT</td><td>0.0</td></tr><tr><td>QQYNSYPYT</td><td>+0.5</td></tr><tr><td>QQYYSYPWT</td><td>+0.5</td></tr></table>

gap in internal score units · cis-Pro held fixed

Sequence tests give mixed support for the competitive L3 motif.

**F Contact repair**

![](images/10d33dd66da3511d9d7d1cf7e499079a9a990eef0f04ea0b61473481ff5d0ebb.webp)  
Local reoptimization increases separation after changes including backbone/Cβ repulsion.

Evaluation  
![](images/4544ef7db87172d1091c8c58bd37006c7a29a0a2fc109b23527027a8a26ac6fc.webp)  
— Hidden reference  
L2 contributes the largest final loop error.

#### E.3.3 Protein Docking

**2WYT**

**A Read backbones**

![](images/fig-84ee08f46d419fbba4d32e2140b3c8fc54975bef636b16bab32bc2aa9872f709.webp)

Two independent backbones contained only N, Cα, C, and O. Rigid placement preserves each scaffold while missing side chains are constructed.

**B Choose interface**

![](images/fig-b1e915c0a61173e998825571235baf7d4e646ea46196aea2aca020796f973169.webp)

Under a SOD1 hypothesis, purple marks Phe50, Gly114, and the terminal strand. This patch and approximate twofold symmetry restrict the docking search.

**C Revise strand pairing**

![](images/1854701b0304f27cb368718fc90793b4a5aed8cdf418ca9dd6983739036422a4.webp)

Revised

**D Build local chemistry**

Revised Ile151–Gly114 / Gly51–Ile151 pairing gave N–O contacts near 3 Å. Scores use the same form with changed restraints; the backbone view is approximate.

![](images/2987871537bd0a7188aed71ca9fdc39c6d9cd757b39e37b281fc46255badac7c.webp)

**E Compare packing choices**

![](images/b3b6d0def906e9f650b554b3f8788b4d2b17e8dc58dd5c89f20aef59d385c44f.webp)

**Cu–His63 used a looser restraint.**

Rotamers were packed under disulfide and metal site restraints. These are configured targets; ions were used only as modeling context.

Among 15 saved ensembles, nearly tied runs gave different B Ile113 angles. Run 8 was chosen, and tighter contacts were favored after inspection.

![](images/537e1d168ee107f1a2f41a988888daeb621ae641aaa0ad47f288c665489747bb.webp)

**Evaluation part**

Panel C uses rounded pose parameters; panel E is an angle schematic.

**1BGS**

A B

**A Read scaffolds**

![](images/4b6f90a500b3f0bf641c20d60251b7ea7de7ea8a86532fab9be9d29e65d9fa47.webp)

Inputs with only backbone atoms define scaffolds of 110 and 89 residues in separate frames. They must be placed together while preserving both shapes.

**B Map charged partners**

![](images/0dce8749bc03d13392b79a88c7faa9f25359259127ff51d50fb4650201bcd6a5.webp)

Purple marks proposed charged patches. Remembered barnase–barstar contacts pair basic Arg/Lys with acidic Glu/Asp to focus which surfaces should meet.

**C Search rigid poses**

![](images/070e93090574e56d08123d79cc203686d8ff5c1bfffdd8aa72751770da09baec.webp)  
Rigid rotations and translations were scored for surface complementarity and overlap. The coarse job completed, followed by detailed packing and ranking of retained poses.

**D Pack charged contacts**

![](images/69c3edfaf566e6f249d48caf4ed6540706facddbf5aba3f6e2709afb92124ae9.webp)

Rotamers sample side chain shapes, and continuous relaxation seeks compatible local geometry. Charged contacts are then inspected in this trace workflow.

**E Inspect contact network**

![](images/f884e045eb63080aa9ed54736a11884664c8d472c4715b168721cc04f6985ef3.webp)  
Intermediate Asp39 contacts link three basic partners. A close competitor differs by only 0.10 Å RMS in partner Cα positions, showing local agreement.

**Evaluation part**

![](images/de2f07eeeedd6830a7aa9d8abb608eb75f30fc69c90195d7c10593a095c0cb74.webp)  
Panels C–E are trace diagrams.

**4Y0Y**

A B

**A Read backbones**

![](images/33e38fb0f81715c616a9c8fef6c90e9ab69af3300bf66f527d24a2a9718a6135.webp)

The larger and smaller chains arrived in unrelated frames with backbone atoms only. Docking must determine their association and reconstruct missing side chains.

**B Propose catalytic geometry**

![](images/4d0dba4306a073c74faf8140ee886c9b82decace79404a443cbd662af97c0c6d.webp)

Under a trypsin–inhibitor hypothesis, the model aimed Lys15 toward an acidic pocket and its carbonyl oxygen toward the oxyanion hole, which stabilizes negative charge.

C Test lysine states  
![](images/38ba28fd989bce9efc49188c8f217a89029cc597f37842a3d70a0c9bf5a25538.webp)  
Rigid fitting tested three Lys15 states, with two nearly tied scores. The selected pose put Ser177 Oy 2.16 Å from Lys15 carbonyl C versus a 2.73 Å target.

**D Build covalent links**

S–S restraint

![](images/35a9700c1a096b4fbff6ae6ab8236858a3fdd4b4a7724cf594f3a0188bf4044e.webp)

Side chains were built while nine intended cysteine pairs were restrained toward disulfide geometry. The sulfur distance shown is a configured target.

**E Refine and validate**

![](images/58c24edb2bb5491138c8b831dca41fae5c3df6640ba4d18a5c305c22ab5263c4.webp)  
Refinement enlarged the catalytic gap. The validator inferred connectivity without moving atoms and passed nine bond checks; a radius screen still found 0.515 Å overlap.

**Evaluation part**

![](images/3bc24fe3984e4e702b18513606de85ede1da1a44add24399c8d3dcb7327c0017.webp)  
Panels C–E are trace diagrams.

**2DWS**

**A Align three copies**

![](images/5a6c80c97b5353762891bcffb5719c4f822651b733157b188f01f15614bb8c27.webp)

Three backbones share a sequence of 328 residues but start in independent frames. Aligning corresponding atoms enables comparison before assembling all three chains.

**B Find an axis clue**

Phase coherence ↑
Peak

0.515

Next

0.322

After aligning copies, the model tested how projected coordinates matched a repeating grid. A 0.001 Å coherence peak suggested an axis, with uncertain origin.

**D Pack interface atoms**

**E Polish and check**

2.05 Å
His–Cu target

Objective ↓

1.24475
Returned fit cost

A fixed $120^{\circ}$ turn reduced docking to two shifts. Four highlighted contacts in the approximate closed trimer proxy match the trace at 0.01 Å precision.

**C Close the trimer**

-467.98 → -499.32

Rotamers
Side-chain
prior

Next peak

Optimization lowered its custom objective. Final checks found a substantial interface and backbone error below 0.001 Å, with warnings about some proline angles remaining.

140 iterations completed

![](images/e9c88d495c329a9457aca77e1805ce709d78e85e12206f7a6a8e9423305b6f2a.webp)

No metal
Protein output

Docking score ↑
Preferred 425.34

119.15

Rotamer packing combined steric, hydrogen bond, charge, and virtual copper terms. The metal distance is a target; the cost is a returned fit result.

**Evaluation part**

Submitted

![](images/34d80c8ee3ef7cfe798e3ac416633c5626d4cdfda8670da05863543b9395ff99.webp)

Ground truth

Panel C repeats backbone A, so original B/C differences are absent; panel E shows endpoints only.

**3FPL**

A B C D

**A Inspect four backbones**

![](images/2244dc9ddd937038ef93f5eaac3e798746ac4b392dc3356659421b1262f1c46b.webp)

4 inputs A B C D

Four backbones share a 351-residue sequence but arrive in independent frames.
Representative A is shown; all copies require docking and side-chain completion.

**B Pair exposed strands**

![](images/df46f65c83368f3853d39169f2802f3165b846b5558efd902d5191ad85ad2621.webp)  
An alcohol dehydrogenase fold hypothesis guided pairing of exposed strands 287–292. A twofold rotation restricted the dimer search.

**D Pack side chains**

2.127 Å
His59
NE2–virtual Zn

2.277 Å
Cys37
SG–virtual Zn

**E Check written geometry**

<0.001 Å max backbone deviation

1,237
A–B atom pairs
<5 Å

543 / 400
A–C / A–D
atom pairs <5
Å

2.879 Å
Gly292
C–Gly284 O

**C Repair and assemble**

![](images/2da55790db175cd2dfd6c81290749d136cf8f7e67ca613348c9112e1528f83ee.webp)

Min backbone/pseudo-Cβ (Å)

1.536 Saved

Recovered

2.664

A diagnostic exposed overlap in a wrongly saved pose. Fixing the save condition recovered the dimer, then D2 docking assembled the tetramer.

**Evaluation part**

Submitted

Ground truth

![](images/4e15d07b33896df1bc8d4b24d978bc249a8fca4c0937a6bc2014563e02c671e6.webp)

Rotamers and custom contact scores packed side chains around virtual zinc and ligand models. The two distances are internal measurements, not restraint targets.

Readback checked backbone preservation and interface size. Extensive contacts remained alongside a tight Gly292 C–Gly284 O contact.

The D2 proxy repeats the aligned A/B/C/D mean; letters mark generated positions, and virtual sites remain model assumptions.

![](images/ee57237c16a6fa5b8bb1340bf608d84aae8460f06f3ec4ec6613a378ad42249f.webp)  
Coral N terminus · Purple Asp32/D113

**4H53**

**A Inspect four backbones**

![](images/fig-c612533398f380bb2f1a55f85377bd78c894a1e885136d8c7f21fb369a1dd6b5.webp)

Four backbones share a 388-residue sequence but arrive in independent frames.
Representative A is shown; all copies require docking and side-chain completion.

**B Propose a C4 ring**

![](images/ecaad2dddc15583b983035a8c495b8c73cad0ae41c6c3ce95550b2668775584f.webp)

Under a neuraminidase hypothesis, the N terminus and file Asp32 guided radial placement of the aligned A/B/C mean in a C4 ring.

**C Compare ring placements**

![](images/21753ceaa70b2581c89f2b8bc5c83a38cecdb74ebe0fe67f1d6e6a8ee08fe5dd.webp)

Clash and contact scores ranked C4 placements. The proxy repeats the aligned A/B/C mean; file A Thr374 N–B Asn119 O is unusually short at 2.465 Å.

**D Vary packing environments**

8
ensemble
products
0 / 3 / 4
ligand settings

Shared
ion-proxy
builder
Graph
rotamer search

**E Select by consensus**

![](images/d145418abf29c9fba68e46428220b7dd100518f039aafcfabae0755ef707d15f.webp)

**Evaluation part**

![](images/0c0e342301bac1f1beb9e2720a751739c6e25120340de9582efec965aa90ce21.webp)  
The first bar counts the initial pool; later bars count rebuilt pools. Checks then reported 0 heavy-atom and 45 approximate-hydrogen warnings above 0.4 Å overlap.

Glycans, ligand counts and energy weights varied across designs; one ion-proxy builder was shared. Graph search packed rotamers in these assumed environments.

![](images/fig-3704b0541a87bda0ea33cc4ad8abf0bdeef8d36bd42f8d4ed5c89797b40bd5b5.webp)

**4FP5**

![](images/aec9341cd59db789bdb1a1aa3617dc0b907acb32812a5db219e03a58c3880cb9.webp)

**A Inspect five backbones**

![](images/fig-39a2bfb76795901f5516e7a04475f5964fdaf888b41addd3e95c18dc6f183e07.webp)

Five backbones share a 98-residue sequence but arrive in independent frames. Representative A is shown; docking must place all copies and complete side chains.

**D Pack and link cysteines**

Cys10–Cys81 target

5 disulfides

Rotamers rebuilt side chains while a Cys10–Cys81 covalent constraint targeted 2.031 Å sulfur separation. This configured target is not a measured bond length.

B Propose a C5 ring

![](images/52d032d08b93bcf896a4cbcd321d6cb9c13837a07608962609e4345598d999bf.webp)

A toxin B pentamer hypothesis used helix 60–73 to define a shared ring frame. Fivefold symmetry restricted how neighboring copies could meet.

![](images/cd7d6bc6967000a9bf743ab28c58e24fa4a000c0745e05c15e23e4462e89d9ba.webp)

**E Compare copy order**

All-pairs ↓

![](images/ec03ffb900a88308cae91d8e1fc3572198d70b38690e6d38a72ea201ed7f4ee3.webp)

**C Close the ring**

![](images/153d51e6842a8f4b114563f64a4db13407a6f08f7964491cf75c4a708dcfd217.webp)

A cyclic search favored compact packing. Logged proximity checks use a virtual point beyond N, so they are not physical hydrogen-bond lengths.

**Evaluation part**

Small rigid adjustments compared similar but nonidentical backbones. The all-pairs and sheet-only objectives favored different orders, leaving assignment uncertain.

![](images/63e4c5cb40a70905747c037071dd9dfa5d65caf3d3fe5ff5a9792b21899f19d8.webp)

The C5 proxy repeats aligned D; letters mark generated positions, and the disulfide diagram shows a configured target.

**6REX**

**A Inspect five backbones**

![](images/a9fb429ba503697ba9feb895ae81d8db2f4c4b396123ca0cc8ce80f4aef97dd4.webp)

Five backbones share a 273-residue sequence but arrive in independent frames.
Representative A is shown; docking must place all copies and complete side chains.

**B Define a membrane frame**

![](images/fig-539ab1241a49d12e9c3a531d5a361ffcc45cf681409def023f85565ce06c6b59.webp)

Ends of seven proposed membrane helices defined a rigid frame for A; NDQ positions are highlighted. C5 constrained axis position and tilt; KR2 identity remained a hypothesis.

**C Dock the C5 ring**

![](images/fig-f5d000de3ecce007d8f7ba19dd61413e9528d18ac0165b5e17721c54a22393f1.webp)

Overlap and packing scores selected a C5 pose. Its approximate reconstruction keeps all five backbones rigid; logged proximity matches within rounding, and ABCDE is provisional.

**D Pack assumed chemistry**

2.81 Å Tyr–His 2.37 Å Asp–virtual Na

**E Resolve serine crowding**

![](images/f369bac34b111d9f44c6208df535fbb9562cc1fbbc6e2067cfbe136da1f20cd8.webp)

**Evaluation part**

![](images/2da9f9a69697b813d00a0118b05c66198c81bffe674369595ce59556def21eb1.webp)

Rotamers and custom steric/polar scores packed side chains around virtual sodium and retinal sites. The displayed contacts are intermediate and conditional on those assumptions.

The Ser70 state with lower custom score placed its oxygen near two others. Inspection favored trans with a 2.74 Å Asp contact; KR2 Ser70 = PDB Ser68.

Proxy ABCDE is provisional; membrane and chemical sites are schematic, and rotamers are intermediate.

**1U6R**

**A B**

**A Inspect two backbones**

![](images/c119ba1bf98785335ba521f879a094006b96ad3ae934440e023f7d91ae6f3f27.webp)  
Two copies share a 380-residue sequence but arrive in unrelated frames with only backbone atoms. Docking must determine their association before side chains are built.

**B Propose a C2 dimer**

![](images/9f3001f3ae4a68f540954f164a169103dfa85a641832df1245f8281324636762.webp)  
A creatine kinase dimer hypothesis imposed a half turn around a shared axis, with axial shift limited to 3.65 Å. The protein identity remained unconfirmed.

**C Scan translations by FFT**

![](images/e435caf4abec935ae5f845b1a61591e30b9555e8b744616eab7a19b93b16853a.webp)

FFT compares gridded shapes across translations, then clusters and refines survivors. The corrected run reports 1,800 axis jobs; ≤520 is the configured refinement cap.

**D Correct the overlapping pose**

![](images/a76a74cc033661d9994aa34ae51b7aafb40c1b1156307831f73aa1a200d9148f.webp)

**E Inspect polar contacts**

![](images/fc6338ee9f222c15717264ba1bc9b671dadeb798cd12bc49a48d201d94e979e3.webp)

**Evaluation part**

![](images/fig-5524ed7212355a3ee80c9bff86dafadd7aba78abcbfa807d2db84870ee3e9a79.webp)

After packing and refinement, final trace checks measured reciprocal Arg147–Asp53 contacts. The diagram preserves the atom pairs and their measured distances.

An initial 1.26 Å collision involved side-chain beads absent from these backbone views. Revised scoring changed the interface; reconstruction matches 515 logged proxy contacts.

Reconstructed backbone proxies are approximate and omit the modeled side-chain beads used in contact checks.

**6OP4**

**A Choose AB**

FFT score ↑  
![](images/f8cd3131e849aa7e1ee9ce2d25bf345729b2ae3073855944e5ef09f855c2b6ec.webp)

<table><tr><td>AB</td><td>2094.8</td></tr><tr><td>AC</td><td>1824.5</td></tr><tr><td>BD</td><td>1706.8</td></tr></table>

FFT scores shape fit and hydrophobic contact.
Representative A/B inputs are shown; AB ranks highest.

**B Refine AB**

![](images/4584b58297b47a7559e524d6654f54d384a0c0ea7452584c5a0ec94454c0e871.webp)

**C Copy AB**

![](images/fig-2d953893d97247f4084c5ede5dbcf0d74115fafd4c83441221809effb4790d19.webp)

Dock a second AB dimer through a $177^{\circ}$ turn. This proxy creates C/D from A/B, so differences in the original C/D backbones are absent.  
Rigid optimization increases overlap weight $7 \rightarrow 42$ to reduce crowding while preserving each backbone. Matched views show the pose change.

**D Pack side chains**

![](images/dab2ef1eea126b1eff60256e634d009fb103211fa878ae9bbdd6dbd0db88a270.webp)

Rotamers Graph merge Anneal 160 sweeps

Rotamers sample side-chain shapes; a graph cut combines compatible choices. Annealing searches for better packing under steric and polar scores.

**E Repair Tyr-Cys**

Before

![](images/b0d15e5761fdc0092811182e396acf17809d724755fea9a1b8d11a3c6fd51904.webp)  
An added minimum-distance restraint separates oxygen and sulfur to reduce local crowding. The points show before/after trace measurements.

**Evaluation part**

![](images/31c123ffc4a319b763c421094fc816e67e66a211be31b3a7812d4baa81689d6a.webp)

Backbone docking stages are reconstructed; FFT grids differ.

The register view is reconstructed; the Lys102 comparison uses earlier trace states.

**3R0E**

A B

**A Propose strand exchange**

Coral A100–103 · Purple B105–107

![](images/8853f3354144b741abe9454de4d0d2c76d9f2715b770df39f179f116e65c9385.webp)

The QxDxNxVxY motif and GNA lectin identity were hypotheses used to propose reciprocal strand exchange. Seven donor proxy and carbonyl pairs guided the fit.

**D Explore packing states**

Packing ensemble

210

420

seeds → endpoints

Configured: 80k + 185k + 3×107k proposals

Monte Carlo varied score weights and six pose variables ( $\sigma=0.092$ ), producing 420 endpoints from 210 seeds. Completion does not establish equilibrium or convergence.

**B Choose the register**

![](images/10a83dbe3e28acb304f1671c8cce7709261f7bf756b00c09b11e0a85b6f80a46.webp)

<table><tr><td colspan="2">Backbone pairs &lt;2 Å</td></tr><tr><td>95,100</td><td>0</td></tr><tr><td>97,100</td><td>3</td></tr><tr><td>95,102</td><td>5</td></tr><tr><td>93,98</td><td>16</td></tr></table>

Of 16 rigid fits, only (95,100) had no backbone pair below 2 Å; its unrounded minimum was 2.448 Å. Bars show four fits; the view is reconstructed.

**E Choose Lys102**

42%

cluster 0 x3
179°; score 0.0

21%
cluster 1 ·
selected χ3
66°; score 1.2

48 / 0.69
cap / damping

0.000507
earlier residual

Earlier frequencies, $\chi^{3}$ only, and relative custom scores

Min-sum messages repack neighbors; with consensus gain 1.77 and manual bonus 3.8, inference selected Lys102 cluster 1. Shown scores precede those bonuses.

**C Restrain sheet contacts**

7
N–O restraints

2.85 Å target

$8\Sigma(r-2.85)^{2}$ restraint cost

Steric + polar
custom terms

Seven N–O targets constrain the sheet interface while custom steric, solvation and polar terms rank side chains. The 2.85 Å target is configured, not measured.

**Evaluation part**

Submitted

Ground truth

![](images/30fbaa122c4b0905b8367736e6aafea693f4a18ec5137f36a7ab91add12b84ec.webp)

**1A0U**

**A Read globin priors**

Coral Tyr42/Asp99 · Purple His146/Asp94

![](images/a52489f6a5e98545fa146f752e835cc3bcd31d190865f1e52663363cf8f4658a.webp)

Representative A/B inputs show two chain types; C/D share their respective sequences but have distinct backbones. Highlighted contacts encode a T-like globin hypothesis.

**B Recover grid rotations**

0.001 Å grid

A grid residual

After renaming lat.so to liblat.so and updating the loader, a twofold-guided Fourier retry recovered A's rotation. The grid score measures numerical alignment.

**C Rank pair roles**

![](images/c3ffac63a910050091804f78ce0e911cb9d3719000b572e1954b0806132a1d8f.webp)

C-D dimer · score ↓

**D Fit chain shifts**

![](images/4b1b7381fc54bae17309c0b75c01c1ef50fc141eae968f0fdb5565189a272eaf.webp)

**E Inspect His146**

![](images/3482b3604f7857cb1b9cae688dc077c2d074c2879792ca101cadf9ecf9f1411d.webp)

Across 24 axis-permutation rotations per role, optimized shifts favored C–B opposite and C–D dimer. Compare custom scores only within each role; swaps remained plausible.

5 4
pair targets chain shifts

Evaluation part

![](images/415d2287cc0cab857eb0782cd20bf66e5f94cb16c210dc5496f2e82b57535f01.webp)

3.129 Å 2.932 Å
NE2–Asp94 NE2–Asp94
before biased

LSQ 2.01 Å
joint fit backbone
minimum

2.82 Å +101°
residue 144 O His146 χ2 · lost

Least squares reconciled AB, CD, AC, AD and CB shifts into four chain translations. Rounded rotations and shifts make this an approximate backbone reconstruction.

Later v2 shifts reconstruct the backbone view. In a separate biased His146 trial, NE2–Asp94 shortened to 2.932 Å, but the 2.82 Å contact to residue 144 O was lost.

Intermediate molecular views use rounded trace parameters; His146 values come from a separate biased trial.

<table><tr><td>3 translations</td><td> $\varphi = q/8$ 3 rotationvariables</td></tr><tr><td>2.65wr $^{2}$  overlap penalty</td><td>6 Åneighbor cutoff</td></tr></table>

**1BGS**

**A Mark charged patches**

![](images/2cec4e776b20f4346723f4dcea40c045f00802b7e03c48e8d1be11d6a689084b.webp)

Under a barnase–barstar hypothesis, Arg59–Glu76 and Lys27/Arg83/Arg87–Asp39 define proposed charged patches. Purple marks them on separated inputs.

**B Optimize rigid pose**

**$r = \min (\text{gap}, 0)$**

**C Search diverse starts**

Relax
continuous
geometry

L-BFGS-B adjusts three translations and three scaled rotations while keeping both backbones rigid. A 6 Å KD-tree search supports custom restraint, overlap and polar terms.

![](images/58fdd8a7f21a425fb4847bacd9753e75cd704806c48571e595dae1665d0568fd.webp)

Rotamers
discrete
choices

-50.68 leader cross

A parallel search completed 980 starts and retained 68 diverse poses for detailed ranking. Job completion does not establish convergence of every optimizer.

-458.17 leader total

**D Pack and relax**

Rotamer sampling and continuous relaxation refined side-chain packing. Candidates were ranked by total + 0.22 × cross; lower custom scores were preferred.

**E Inspect Asp39 contacts**

![](images/aa4aac861695b5002ae8584a79d6dc534e44d713f687ff2e6765b6ddfaa21ad8.webp)

Measured Asp39 contacts support the leading detailed pose; Arg59–Glu76 is 2.90–2.96 Å. The next pose differs by 0.10 Å in partner Cα positions, showing only local agreement.

**Evaluation part**

![](images/d775e361cbd2f9b164adee733a0ebeb29d2f1c033b28f5b8628205e1ca423b4b.webp)

Packing and contact graphics summarize recorded intermediate scores and measurements.

**4Y0Y**

**A B**

**A Propose catalytic contacts**

![](images/c73e2681644fd2c26ad0006c522675805fca02c9f7ea99ef857abe861d5df5d7.webp)  
Under a trypsin–BPTI hypothesis, B Lys15 aimed its side chain toward A Asp171 and its carbonyl O toward the charge-stabilizing oxyanion hole. The image shows separated inputs.

**B Compare Lys15 orientations**

![](images/e6bf0b1ac23897cb12bf1702f2d35348297536088c2b25d2a7465bc389769d1c.webp)  
Three Lys15 orientations were scored by a custom rigid-fit objective. $-68^{\circ}$ and $180^{\circ}$ were effectively tied at 0.52552, so selecting $180^{\circ}$ was not a strong score preference.

**C Inspect initial fit**

![](images/fig-58b9c3e078ccaaacb764515da5944fbf86265cba5261ec12e3298a0ffdd8591e.webp)

Printed parameters reconstruct the initial backbones, matching seven N–O distances within 0.005 Å. Modeled Ser177 Oy–Lys15 carbonyl C was 2.16 Å versus a 2.73 Å target.

**D Build disulfide links**

![](images/cdb127265c95bb76a069a3e49672ed1b87afd3f79f320f73af142eccb8404cec.webp)  
Rotamers rebuilt side chains and torsions relaxed under steric and polar terms. Nine intended disulfides were restrained toward 2.030 Å; this is a configured target.

**E Repair bond topology**

![](images/5d5eb31700085e849996cddc456730a704fb29c97b6f9fa2335f80a56dd685e9.webp)  
MDTraj read zero disulfides; inferred connectivity let the unchanged nine-bond check rerun. Refinement still left a 0.515 Å radius overlap.

**Evaluation part**

![](images/42a82eab94b3159f10f2914c091330fa8121bb86512ea689a9450f6f5cb18ce0.webp)  
Initial molecular views reconstruct backbones; modeled side-chain distances are trace measurements.

**P2 · PoseBusters: docking from a backbone**

6ZCY

Input backbone Ligand Pocket / sidechains Alternative / native

1 Recognize the kinase hinge pocket

2 Anchor a test seed at the hinge

3 Compare two docked orientations

![](images/fig-004728edfbfa341e6c18c1081d28522bac073f7dcb962f275993e4a77a7eeaf8.webp)

Sequence motifs suggested a kinase; the model chose the Ala80 hinge pocket near Arg127 and Asp141.

In a separate test, the model rotated flexible bonds and aimed two ligand nitrogens at the Ala80 hinge.

Two alternative production poses retain the hinge anchor but orient the indazole arm differently.

4 Refine reconstructed pocket sidechains

5 Write the final ligand pose

Evaluation

![](images/fig-c65c03f962d042a6dc6bae04c4710dc7d8a02ef44378b48dad64045fc121e94e.webp)

An initial pass refined sidechains around the fixed backbone, using a consensus from sampled shapes and local searches.

From the same consensus, the model penalized bent aromatic rings and carbon clashes, then saved the submitted ligand.

![](images/c7a53109c41ce47983de726893723f08f9b4ae8af396b79680c05558b5e855bc.webp)

After submission, overlay the ligand with the native pose in the same backbone frame: RMSD 0.278 Å.

**P3 · Build a ligand pose at a site with two metals**

Input backbone — Ligand — Sidechains / ANP — Alternative / native — Mg

1 Build a neutral ligand conformer

2 Search yields two ligand orientations

3 Pack seven sidechains together

![](images/fig-d33124ceeb634ec0f256f42fe587211efcc1572180f1a97c3cdf2389759152a3.webp)

RDKit sampled neutral ligand shapes; MMFF lowered their internal energy while keeping the same bonds.

A separate search moved the doubly protonated ligand and sidechains; two cluster means show alternative poses near Mg.

The model ranked sidechain candidates by agreement with sampled structures, then packed seven together to reduce clashes.

4 Inspect a late ligand snapshot

5 Polish and write the final ligand

Evaluation

![](images/fig-307d14d37474ca551ce63938765e0ecf5d18a7c83bcbeda49d4e92af00857e62.webp)

The model checked a late pose for metal contacts, strain and clashes; final coordinates were retrieved again before polishing.

The model tightened metal restraints, set an O16–PA distance target, and minimized locally before saving the submitted ligand.

After submission, the grader compared the ligand with the native pose in the backbone frame: RMSD 0.210 Å.

**S2 · Scarpino: docking while rebuilding sidechains**

\- Backbone - Ligand - Sidechains / attachment - Alternative / native - Water

**1 Start from backbone and fixed waters**

2 Compare two covalent docking alternatives

3 Reoptimize and repack the uncertain neighbor

![](images/fig-fdf7572bc3f9191251403a102f7e6c9c687608f7a57455cdf5d03696c0e2c284.webp)

Backbone atoms and fixed waters define the pocket; missing sidechains must be rebuilt around the Cys25 attachment site.

Two separate docking alternatives keep the covalent proxy near Cys25 while placing the ligand substituents differently.

Hold the ligand fixed while rebuilding Asp177/Asn178 in an inferred neighbor; the ligand's original parent was not retained.

**4 Refine the ligand with sampled pose information**

5 Repair the crowded Glu190 water contact

Evaluation

![](images/fig-bec6ca3548831398a19c04f74217e7ceec0e668e04b95cc0f7cf2d9c055d3de5.webp)

Repair Glu190 from the crowded state: its OE2–W3 distance rises from 2.18 to 2.44 Å while the backbone stays fixed.

Refine the selected pose locally; a separate later branch uses sampled pose means as restraints for another selection.

Submitted ligand versus native in the shared frame: RMSD 0.141 Å after symmetry matching; final Cys25 proxy shown.

**S3 · Scarpino: refine a covalent pocket pose**

Protein / seed Ligand Anchor / contacts Alternative / native

1 Start from the supplied covalent anchor

2 Place a charged candidate across the pocket

3 Compare a competing cyclopropyl rotamer

![](images/fig-2c115c90143f946bc093a0c922bea3853f657bd58a7ea5704834e2c15914bab2.webp)

The supplied Cys13 sulfur defines the covalent attachment; nearby pocket geometry guides the model's placement.

Landmark fitting and local optimization place charged candidate 1286 from Cys13 toward the distal aromatic group.

Fragments from separate charged candidates show $-86^{\circ}$ and $+81^{\circ}$ torsions, pointing the methyl group in opposite directions.

4 Refine candidate 1286 with molecular mechanics

5 Inspect the amide distortion after QM/MM

Evaluation

![](images/fig-e7ca0f138d3a328aa128b23178fd29bf1c01413bfd09dc5707f97f95ed52484d.webp)

MM continues candidate 1286, adjusting ligand and nearby hydrogens against fixed heavy atoms; O3–Lys17 NZ is 2.93 Å.

The charged QM/MM snapshot has a less planar amide (N4 height 0.373 vs 0.167 Å in MM); an unprinted MM step lies between.

A separate neutral branch produced the submitted adduct pose on the input graph; native ligand RMSD 0.090 Å.
