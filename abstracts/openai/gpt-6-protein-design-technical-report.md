# GPT-6 models demonstrate intrinsic protein-design capabilities

[Official source](https://openai.com/index/gpt-6-models-demonstrate-intrinsic-protein-design-capabilities/)

## Abstract

Specialized models have transformed protein structure prediction and design, yet incorporating new molecular constraints often requires modifying the software or retraining the model. Here we show that general-purpose language models in the GPT-6 family can perform diverse protein modeling and design tasks using only reasoning and code, with natural language as a common means of specifying molecular constraints. We experimentally evaluated a pre-release version of GPT-6.2 on de novo backbone generation and inverse folding. GPT-designed backbones paired with Sol- ubleMPNN sequences yielded minibinders against all ﬁve protein targets tested. Inverse folding of nonpublic target–binder backbones yielded binders whose sequences diﬀered extensively from the withheld parental sequences. Antibody inverse folding and therapeutic antibody redesign likewise yielded variants that retained binding despite substantial substitutions in their complementarity- determining regions. Across computational benchmarks, GPT-6 models often matched or exceeded specialized baselines in structure and sequence design, ligand docking and variant eﬀect prediction, while remaining substantially less accurate in global fold prediction. By changing the prompt alone, we could specify binding interfaces, prescribe protein’s secondary structures, control sequence diver- gence or constrain ligand poses. This steerability allows researchers to incorporate new structural information and revise design objectives within the same model, without further training. Together, these results demonstrate broad intrinsic protein capabilities in general-purpose language models and support a path toward programmable molecular design guided by natural-language instructions and biological reasoning.

![Figure 1](../../figures/openai/gpt-6-protein-design-technical-report/figure-01.png)

Figure 1. Conceptual comparison of two approaches to protein modeling and design. (a) In a workﬂow-orchestration approach, an LLM interprets a protein task, calls specialized protein models, inspects their outputs, and iterates on the workﬂow.

p. 5

![Figure 2](../../figures/openai/gpt-6-protein-design-technical-report/figure-02.png)

Figure 2. Performance across biological tasks. A compares performance at the highest evaluated budgets; B–T show how performance changes with mean generated completion tokens. The horizontal axis is log2(mean tokens), so one unit denotes twice as many tokens. Colors identify models and the bars identify task categories. Dashed horizontal lines mark specialized-model references.

p. 7

![Figure 9](../../figures/openai/gpt-6-protein-design-technical-report/figure-03.png)

Figure 9. Experimentally tested minibinder designs. Submitted binder backbones (teal) and targets (light gray) are shown for (A) PD-L1 L2_038, (B) IL-7Rα L2_005, (C) VEGF-A L10_041, and (D) IL-17A L10_001. Solid lines show measured BLI responses and dashed lines show ﬁtted curves at the indicated concentrations, with reported KD values of 1 µM, 60.3 nM, 55.7 nM, and 1.21 nM, respectively.

p. 16

![Figure 19](../../figures/openai/gpt-6-protein-design-technical-report/figure-04.png)

Figure 19. Biolayer interferometry sensorgrams for six conﬁrmed IL-4Rα binders (top two rows) and three top parental VHHs with predicted complexes used for the campaign (bottom row). Colored lines, gray dashed ﬁts, and K D values are from replicate 1. Upper panels use the updated protocol with shorter association and dissociation; columns are not matched parent–design pairs.

p. 28
