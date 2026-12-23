# Building Multilingual Bridges: Data Mixing as the Pillar of Generalization for In-Language Reasoning

[Official source](https://arxiv.org/abs/2609.10445)

## Abstract

Reasoning language models have made substantial advances on a variety of complex tasks, yet their capabilities remain overwhelmingly English-centric: models primarily reason in English regardless of the language they are prompted in. This is inaccessible for non-English-speaking users, risks losing the intent of the original question, and forgoes knowledge more readily expressed in the target language. In this work, we advance L2 reasoning, the ability of a model to reason consistently in the language of the user’s prompt, thus building an in-language bridge between the prompt and the answer. We approach this problem from a data-centric angle, investigating how to optimize data composition and scheduling in SFT for reasoning generalization. Building Tiny Aya L2-Thinker at 3.35B scale, we achieve an L2 reasoning rate above 93% across 60 languages on 6 benchmarks spanning math, commonsense reasoning, instruction following, open-ended generation, and cultural reasoning while keeping performance strong. We show the path to generalizing L2 reasoning to held-out languages goes through broader language coverage, readily available multilingual non-reasoning data, and a suﬀicient English reasoning backbone. These findings indicate that reasoning is a language-agnostic behavior that can be transferred across typologically diverse languages through careful data mixing and without requiring reasoning supervision in every target language. We release our model weights and multilingual reasoning data to support further research on accessible, in-language reasoning.

Models: tiny-aya-l2-thinker, tiny-aya-en-thinker, tiny-aya-base-32K

Dataset: tiny-aya-l2-thinker-multilingual-reasoning

![Figure 2](../../figures/cohere/building-multilingual-bridges/figure-01.png)

Figure 2: Our contribution: Creating target-language bridges between prompts and responses by optimizing multi- lingual reasoning capabilities through data augmentation, data mixing and carefully calibrated fine-tuning.

p. 4

![Figure 5](../../figures/cohere/building-multilingual-bridges/figure-02.png)

Figure 5: Eﬀiciency and coverage of L2 reasoning LLMs across tiers of language resourcedness. Tiers range from the highest-resourced (Tier 1) to the lowest-resourced (Tier 4) languages. Tiny Aya L2-Thinker maintains broad L2 reasoning coverage across all four tiers, whereas M-Thinker-7B and Magistral-Small-24B achieve lower

p. 13

![Figure 6](../../figures/cohere/building-multilingual-bridges/figure-03.png)

Figure 6: Effect of language coverage across MGSM, Marco-Bench-MIF, and GlobalPIQA. Each panel shows, as coverage grows from the 1-Lang specialists to the 2-Lang regional models to the single All-Langs model, English/ seen/unseen task accuracy and seen/unseen L2 reasoning rate. Task accuracy and seen LangID are flat within error

p. 14

![Figure 7](../../figures/cohere/building-multilingual-bridges/figure-04.png)

Figure 7: Effect of the multilingual non-reasoning data fraction (L2 reasoning fixed at 10%; the remainder is En- glish reasoning). Left: task accuracy. Middle: rate of reasoning in the target language (L2 reasoning rate). Right: empty thinking-trace rate. Solid lines are averaged over unseen languages, dashed over seen languages; one line per

p. 15
