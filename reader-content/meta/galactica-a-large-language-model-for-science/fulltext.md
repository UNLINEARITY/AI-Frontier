---
id: meta:galactica-a-large-language-model-for-science
title: Galactica: A Large Language Model for Science
source_url: https://arxiv.org/abs/2211.09085
source_sha256: 612939ed35e76201597bdcc6e2d902e523ebde3c21f24ffa6de689cf28831ec2
ocr_sha256: a04412de141691432fbc2187ce9eb31b9a74f83285a472072361c7ba1176ed82
---

# Galactica: A Large Language Model for Science

Ross Taylor

Marcin Kardas

Guillem Cucurull

Thomas Scialom

Anthony Hartshorn

Elvis Saravia

Andrew Poulton

Viktor Kerkez

Robert Stojnic

Meta AI

## Abstract

Information overload is a major obstacle to scientific progress. The explosive growth in scientific literature and data has made it ever harder to discover useful insights in a large mass of information. Today scientific knowledge is accessed through search engines, but they are unable to organize scientific knowledge alone. In this paper we introduce Galactica: a large language model that can store, combine and reason about scientific knowledge. We train on a large scientific corpus of papers, reference material, knowledge bases and many other sources. We outperform existing models on a range of scientific tasks. On technical knowledge probes such as LaTeX equations, Galactica outperforms the latest GPT-3 by 68.2% versus 49.0%. Galactica also performs well on reasoning, outperforming Chinchilla on mathematical MMLU by 41.3% to 35.7%, and PaLM 540B on MATH with a score of 20.4% versus 8.8%. It also sets a new state-of-the-art on downstream tasks such as PubMedQA and MedMCQA dev of 77.6% and 52.9%. And despite not being trained on a general corpus, Galactica outperforms BLOOM and OPT-175B on BIG-bench. We believe these results demonstrate the potential for language models as a new interface for science. We open source the model for the benefit of the scientific community $^{1}$.

## 1 Introduction

The original promise of computing was to solve information overload in science. In his 1945 essay "As We May Think", Vannevar Bush observed how "publication has been extended far beyond our present ability to make real use of the record" (Bush, 1945). He proposed computers as a solution to manage the growing mountain of information. Licklider expanded on this with the vision of a symbiotic relationship between humans and machines. Computers would take care of routine tasks such as storage and retrieval, "preparing the way for insights and decisions in scientific thinking" (Licklider, 1960).

Computing has indeed revolutionized how research is conducted, but information overload remains an overwhelming problem (Bornmann and Mutz, 2014). In May 2022, an average of 516 papers per day were submitted to arXiv (arXiv, 2022). Beyond papers, scientific data is also growing much more quickly than our ability to process it (Marx, 2013). As of August 2022, the NCBI GenBank contained $1.49 \times 10^{12}$ nucleotide bases (GenBank, 2022). Given the volume of information, it is impossible for a single person to read all the papers in a given field; and it is likewise challenging to organize data on the underlying scientific phenomena.

Search engines are the current interface for accessing scientific knowledge following the Licklider paradigm. But they do not organize knowledge directly, and instead point to secondary layers such as Wikipedia,

UniProt and PubChem Compound which organize literature and data. These resources require costly human contributions, for example writing a review of literature, an encyclopedia article or annotating a protein. Given this bottleneck, researchers continue to feel overwhelmed even with powerful search tools to hand.

In this paper, we argue for a better way through large language models. Unlike search engines, language models can potentially store, combine and reason about scientific knowledge. For example, a model trained on the literature could potentially find hidden connections between different research, find hidden gems, and bring these insights to the surface. It could synthesize knowledge by generating secondary content automatically: such as literature reviews, encyclopedia articles, lecture notes and more. And lastly, it could organize different modalities: linking papers with code, protein sequences with compounds, theories with LaTeX, and more. Our ultimate vision is a single neural network for powering scientific tasks. We believe this is will be the next interface for how humans access scientific knowledge, and we get started in this paper.

### 1.1 Our Contribution

We introduce a new large language model called Galactica (GAL) for automatically organizing science. Galactica is trained on a large and curated corpus of humanity's scientific knowledge. This includes over 48 million papers, textbooks and lecture notes, millions of compounds and proteins, scientific websites, encyclopedias and more. Unlike existing language models, which rely on an uncurated crawl-based paradigm, our corpus is high-quality and highly curated. We are able to train on it for multiple epochs without overfitting, where upstream and downstream performance improves with use of repeated tokens.

Dataset design is critical to our approach, which includes curating a high-quality dataset and engineering an interface to interact with the body of knowledge. All data is processed in a common markdown format to blend knowledge between sources. We also include task-specific datasets in pre-training to facilitate composition of this knowledge into new task contexts. For the interface, we use task-specific tokens to support different types of knowledge. We process citations with a special token, that allows a researcher to predict a citation given any input context. We wrap step-by-step reasoning in a special token, that mimicks an internal working memory. And lastly, we wrap modalities such as SMILES and protein sequences in special tokens, which allows a researcher to interface with them using natural language. With this interface and the body of scientific knowledge in the model, we achieve state-of-the-art results across many scientific tasks.

On reasoning tasks, Galactica beats existing language models on benchmarks such as MMLU and MATH (Hendrycks et al., 2020, 2021). With our reasoning token approach, we outperform Chinchilla on mathematical MMLU with an average score of 41.3% versus 35.7% (Hoffmann et al., 2022). Our 120B model achieves a score of 20.4% versus PaLM 540B's 8.8% on MATH (Chowdhery et al., 2022; Lewkowycz et al., 2022). The 30B model also beats PaLM 540B on this task with 18 times less parameters. We believe this adds another reasoning method to the deep learning toolkit, alongside the existing chain-of-thought approach that has been well explored recently (Wei et al., 2022; Suzgun et al., 2022).

We also find Galactica performs strongly in knowledge-intensive scientific tasks. We conduct detailed knowledge probes of Galactica's knowledge of equations, chemical reactions and other scientific knowledge. Galactica significantly exceeds the performance of general language models such as the latest GPT-3 in these tasks; on LaTeX equations, it achieves a score of $68.2\%$ versus the latest GPT-3's $49.0\%$ (Brown et al., 2020). Galactica also performs well in downstream scientific tasks, and we set a new state-of-the-art on several downstream tasks such as PubMedQA $(77.6\%)$ and MedMCQA dev $(52.9\%)$ (Jin et al., 2019; Pal et al., 2022).

We also demonstrate new capabilities with Galactica's interface. First, the capability of predicting citations improves smoothly with scale, and we also find the model becomes better at modelling the underlying distribution of citations: the empirical distribution function approaches the reference distribution with scale. Importantly, we find this approach outperforms tuned sparse and dense retrieval approaches for citation prediction. This, along other results, demonstrates the potential for language models to replace the Licklider paradigm, document storage and retrieval, with their context-associative power in weight memory.

In addition, Galactica can perform multi-modal tasks involving SMILES chemical formulas and protein sequences. We formulate drug discovery tasks as text prompts and show performance scales in a weakly supervised setup. We also demonstrate Galactica learns tasks such as IUPAC name prediction in a self-supervised way, and does so by attending to interpretable properties such as functional groups. Lastly, Galactica can annotate protein sequences with natural language, including predicting functional keywords.

Galactica was used to help write this paper, including recommending missing citations, topics to discuss in the introduction and related work, recommending further work, and helping write the abstract and conclusion.

## 2 Related Work

Large Language Models (LLMs) LLMs have achieved breakthrough performance on NLP tasks in recent years. Models are trained with self-supervision on large, general corpuses and they perform well on hundreds of tasks (Brown et al., 2020; Rae et al., 2021; Hoffmann et al., 2022; Black et al., 2022; Zhang et al., 2022; Chowdhery et al., 2022). This includes scientific knowledge tasks such as MMLU (Hendrycks et al., 2020). They have the capability to learn in-context through few-shot learning (Brown et al., 2020). The capability set increases with scale, and recent work has highlighted reasoning capabilities at larger scales with a suitable prompting strategy (Wei et al., 2022; Chowdhery et al., 2022; Kojima et al., 2022; Lewkowycz et al., 2022).

One downside of self-supervision has been the move towards uncurated data. Models may mirror misinformation, stereotypes and bias in the corpus (Sheng et al., 2019; Kurita et al., 2019; Dev et al., 2019; Blodgett et al., 2020; Sheng et al., 2021). This is undesirable for scientific tasks which value truth. Uncured data also means more tokens with limited transfer value for the target use-case; wasting compute budget. For example, the PaLM corpus is 50% social media conversations, which may have limited transfer towards scientific tasks (Chowdhery et al., 2022). The properties of scientific text also differ from general text - e.g. scientific terms and mathematics - meaning a general corpus and tokenizer may be inefficient. We explore whether a normative approach to dataset selection can work with the large model paradigm in this work.

Scientific Language Models Works such as SciBERT, BioLM and others have shown the benefit of a curated, scientific corpus (Beltagy et al., 2019; Lewis et al., 2020a; Gu et al., 2020; Lo et al., 2019b; Gu et al., 2020; Shin et al., 2020; Hong et al., 2022). The datasets and models were typically small in scale and scope, much less than corpora for general models $^{2}$. Beyond scientific text, Transformers for protein sequences and SMILES have shown potential for learning natural representations (Rives et al., 2021; Honda et al., 2019; Irwin et al., 2021; Nijkamp et al., 2022; Lin et al., 2022b). However, sequences like SMILES have descriptive limitations for representing chemical structure. We explore in this work whether a large, multi-modal scientific corpus can aid representation learning, where sequences occur alongside footprints and text in a signal-dense context.

Scaling Laws The idea of "scaling laws" was put forward by Kaplan et al. (2020), who demonstrated evidence that loss scales as a power-law with model size, dataset size, and the amount of training compute. The focus was on upstream perplexity, and work by Tay et al. (2022a) showed that this does not always correlate with downstream performance. Hoffmann et al. (2022) presented new analysis taking into account the optimal amount of data, and suggested that existing language models were undertrained: "Chinchilla scaling laws". This work did not take into the account of fresh versus repeated tokens. In this work, we show that we can improve upstream and downstream performance by training on repeated tokens.

Language Models as Knowledge Bases Storing information in weights is more unreliable in the sense models may blend information together, hallucination, but it is more "pliable" in the sense it can associate information through the representation space, association. Despite hallucination risks, there is evidence large language models can act as implicit knowledge bases with sufficient capacity (Petroni et al., 2019). They perform well on knowledge-intensive tasks such as general knowledge (TriviaQA) and specialist knowledge (MMLU) without an external retrieval mechanism (Brown et al., 2020; Hendrycks et al., 2020).

The question of how to update network knowledge remains an active research question (Scialom et al., 2022; Mitchell et al., 2022). Likewise, the question of how to improve the reliability of generation is an active question (Gao et al., 2022). Despite these limitations, today's large models will become cheaper with experience (Hirschmann, 1964), and so a growing proportion of scientific knowledge will enter weight memory as training and re-training costs fall. In this work we perform probes to investigate Galactica's depth of knowledge, and show that the ability to absorb scientific knowledge improves smoothly with scale.

Retrieval-Augmented Models Retrieval-augmented models aim to alleviate the shortcomings of weight memory. Examples of such models include RAG, RETRO and Atlas (Lewis et al., 2020b; Borgeaud et al., 2021; Izacard et al., 2022). These models have the advantage of requiring less capacity but the disadvantage of needing supporting retrieval infrastructure. Since knowledge is often fine-grained, e.g. the sequence of a particular protein, or the characteristics of a particular exoplanet, retrieval will likely be needed in future even for larger models. In this work we focus on how far we can go with model weights alone, but we note the strong case for using retrieval augmentation for future research on this topic.

<table><tr><td>Modality</td><td>Entity</td><td>Sequence</td></tr><tr><td>Text</td><td>Abell 370</td><td>Abell 370 is a cluster...</td></tr><tr><td>LATEX</td><td>Schwarzschild radius</td><td>r_{s} = \frac{2GM}{c^2}</td></tr><tr><td>Code</td><td>Transformer</td><td>class Transformer(nn.Module)</td></tr><tr><td>SMILES</td><td>Glycine</td><td>C(C(=O)O)N</td></tr><tr><td>AA Sequence</td><td>Collagen α-1(II) chain</td><td>MIRLGAPQTL..</td></tr><tr><td>DNA Sequence</td><td>Human genome</td><td>CGGTACCCTC..</td></tr></table>

Table 1: Tokenizing Nature. Galactica trains on text sequences that represent scientific phenomena.

<table><tr><td colspan="4">Total dataset size = 106 billion tokens</td></tr><tr><td>Data source</td><td>Documents</td><td>Tokens</td><td>Token %</td></tr><tr><td>Papers</td><td>48 million</td><td>88 billion</td><td>83.0%</td></tr><tr><td>Code</td><td>2 million</td><td>7 billion</td><td>6.9%</td></tr><tr><td>Reference Material</td><td>8 million</td><td>7 billion</td><td>6.5%</td></tr><tr><td>Knowledge Bases</td><td>2 million</td><td>2 billion</td><td>2.0%</td></tr><tr><td>Filtered CommonCrawl</td><td>0.9 million</td><td>1 billion</td><td>1.0%</td></tr><tr><td>Prompts</td><td>1.3 million</td><td>0.4 billion</td><td>0.3%</td></tr><tr><td>Other</td><td>0.02 million</td><td>0.2 billion</td><td>0.2%</td></tr></table>

Table 2: The Galactica Corpus. A full breakdown of these sources is contained in the Appendix.

## 3 Dataset

"Nature is written in that great book which ever is before our eyes – I mean the universe – but we cannot understand it if we do not first learn the language and grasp the symbols in which it is written."

*Galileo Galilei, The Assayer*

The idea that Nature can be understood in terms of an underlying language has a long history (Galilei, 1623; Wigner, 1959; Wheeler, 1990). In recent years, deep learning has been used to represent Nature, such as proteins and molecules (Jumper et al., 2021; Ross et al., 2021). Amino acids are an alphabet in which the language of protein structure is written, while atoms and bonds are the language of molecules. At a higher level, we organize knowledge through natural language, and many works have trained on scientific text (Beltagy et al., 2019; Lewis et al., 2020a; Gu et al., 2020; Lo et al., 2019b). With Galactica, we train a single neural network on a large scientific corpus to learn the different languages of science.

Our corpus consists of 106 billion tokens from papers, reference material, encyclopedias and other scientific sources. We combine natural language sources, such as papers and textbooks, and natural sequences, such as protein sequences and chemical formulae. We process LATEX where we can capture it, and also include academic code to capture computational science. We highlight the corpus details in Table 1 and 2. Full details, including dataset components and filtering logic, are contained in the Appendix.

![](images/b9ac49dbde939b82a71f4af0c2f36c4116956b6793fa16fa8496ae1e258a6ed9.webp)  
Figure 1: Multi-Modal Data. A protein sequence occurs in a document context along with annotations, text and citations from UniProt. Full contents of the document are cut for clarity of exposition.

Notably the dataset is small and curated compared to other LLM corpuses, which are larger and uncurated. This is a key question of this work: can we make a working LLM based on a curated, normative paradigm? If true, we could make more purposefully-designed LLMs by having a clear understanding of what enters the corpus, similar to expert systems which had normative standards (Jackson, 1990).

### 3.1 Tokenization

Tokenization is an important part of dataset design given the different modalities present. For example, protein sequences are written in terms of amino acid residues, where character-based tokenization is appropriate. To achieve the goal of specialized tokenization, we utilize specialized tokens for different modalities:

1. Citations: we wrap citations with special reference tokens [START\_REF] and [END\_REF].

2. Step-by-Step Reasoning: we wrap step-by-step reasoning with a working memory token <work>, mimicking an internal working memory context.

3. Mathematics: for mathematical content, with or without LaTeX, we split ASCII operations into individual characters. Parentheses are treated like digits. The rest of the operations allow for unsplit repetitions. Operation characters are !"#\$%&' \*+,-./:;<=>?^\_^‘| and parentheses are ()[] {} .

4. Numbers: we split digits into individual tokens. For example 737612.62 -> 7, 3, 7, 6, 1, 2, ., 6, 2.

5. SMILES formula: we wrap sequences with [START\_SMILES] and [END\_SMILES] and apply character-based tokenization. Similarly we use [START\_I\_SMILES] and [END\_I\_SMILES] where isomeric SMILES is denoted. For example, C(C(=0)0)N → C, (,C, (,=,0,) ,0,) ,N.

6. Amino acid sequences: we wrap sequences with [START\_AMINO] and [END\_AMINO] and apply character-based tokenization, treating each amino acid character as a single token. For example, MIRLGAPQTL -> M, I, R, L, G, A, P, Q, T, L.

7. DNA sequences: we also apply a character-based tokenization, treating each nucleotide base as a token, where the start tokens are [START\_DNA] and [END\_DNA]. For example, CGGTACCCTC -> C, G, G, T, A, C, C, C, T, C.

We cover a few of the specialized token approaches below that do not have clear parallels in the literature, in particular the working memory and citation tokens.

![](images/d58bb5be721c2c31540be48e2551b59ddef63b93a0258c536d44c9eed1be9331.webp)  
Figure 2: Given a task like "What is the average of 43, 29, 51, 13?" a human can use internal or external working memory. In practice, they will use both symbiotically; meaning that working out that is written down in text is usually "missing" some steps performed internally.

#### 3.1.1 Working Memory Token, <work>

Transformer-based architectures lack an explicit working memory capability, which means a single-forward pass has limited efficacy. This is problematic for tasks that require multiple steps of computation. A current workaround is using a Transformer's output context as an external working memory to read from and write to. This is seen in recent work on chain-of-thought prompting (Wei et al., 2022; Suzgun et al., 2022). In one sense this is intuitive, as humans also augment their limited working memory with scratchpads. In another sense, we would like models to refine their representations internally like humans; e.g. mental arithmetic.

There are two limitations with chain-of-thought. First, it relies on prompt discovery to find a prompt that elicits robust step-by-step reasoning; i.e. minimizes mistakes from doing too much in a single forward pass. Not only does this require finding a robust prompt that works in all cases, but it also often relies on few-shot examples which take up context space. What is worse, much of the step-by-step reasoning on the internet misses intermediate steps that a human has performed using internal memory. Humans do not write down every step they perform because it would lead to long and tedious answers. They write down the principal steps of reasoning, and do lower-level steps via internal working memory. This means there is "missing data" in written text, i.e. between written steps there are internal memory steps that are not explicitly stated.

Secondly, chain-of-thought prompting uses the neural network to perform tasks that it is arguably not best suited to doing; for example, arithmetic. Prior work has shown that accuracy on tasks like multiplication is proportional to term frequency (Razeghi et al., 2022). Given that classical computers are specialized for tasks like arithmetic, one strategy is to offload these tasks from the neural network to external modules. For example, prior work has looked at the possibilities of external tool augmentation, such as calculators (Thoppilan et al., 2022). However, this requires a strategy to identify where the neural network should offload; and it may not be straightforward when combined with a discovered zero-shot prompt, especially where lower-level computation steps are not explicitly stated in writing.

Our solution is a working memory token we call <work>. We construct a few prompt datasets, see Table 3, that wrap step-by-by-step reasoning within <work> </work>. Some of these datasets were generated programmatically (OneSmallStep), by creating a problem template and sampling the variables, others were sourced online (Workout, Khan Problems), and others used existing datasets and transformed them into a <work> based context (GSM8k train). Where a computation is performed that a human could not do internally, we offload by writing and executing a Python script. An example is shown in Figure 3. Importantly, we do not have to turn this on, and the model can also predict the output from running a program. For our experiments, we did not find the need to turn Python offloading on, and leave this aspect to future work.

Longer term, an architecture change may be needed to support adaptive computation, so machines can have internal working memory on the lines of work such as adaptive computation time and PonderNet (Graves, 2016; Banino et al., 2021). In this paper, we explore the <work> external working memory approach as a bridge to the next step. Notably our <work> prompt datasets are not very large or diverse, so there are likely large further gains to be made with this approach.

```txt
Question: A needle 35 mm long rests on a water surface at 20°C. What force over and above the needle's weight is required to lift the needle from contact with the water surface? σ = 0.0728m.

<work>

σ = 0.0728 N/m
σ = F/L
0.0728 = F/(2 × 0.035)
F = 0.0728(2 × 0.035)

calculate.py
```
f = 0.0728*(2*0.035)

with open("output.txt", "w") as file:
    file.write(str(round(f, 5)))
```

«run: "calculate.py">

«read: "output.txt">

0.0051

</work>

Answer: F = 0.0051 N
```  
Figure 3: Model-Machine Symbiosis. We show an example answer with the <work> working memory token. It performs exact steps for rearranging the equation, and when it reaches a calculation that it cannot solve reliably in a forward-pass, it writes a program, which can then be offloaded to a classical computer.

<table><tr><td>Data source</td><td>Split</td><td>Prompts</td><td>Tokens</td></tr><tr><td>GSM8k (Cobbe et al., 2021)</td><td>train</td><td>7,473</td><td>3,518,467</td></tr><tr><td>OneSmallStep</td><td>n/a</td><td>9,314</td><td>3,392,252</td></tr><tr><td>Khan Problems (Hendrycks et al., 2021)</td><td>n/a</td><td>3,835</td><td>1,502,644</td></tr><tr><td>Workout</td><td>n/a</td><td>921</td><td>470,921</td></tr><tr><td>Total</td><td></td><td>21,543</td><td>9 million</td></tr></table>

Table 3: Reasoning Datasets To train the model to use <work> we include several datasets in pre-training that incorporate this token. Full details are contained in the Appendix.

#### 3.1.2 Citation Token

A distinctive properties of academic text is citations. In order to represent the implicit citation graph within the text, we process citations with global identifiers and special tokens [START\_REF] and [END\_REF] signifying when a citation is made. Figure 4 shows an example of citation processed text from a paper.

Recurrent neural networks, long short-term memory [START\_REF] Long Short-Term Memory, Hochreiter[END\_REF] and gated recurrent [START\_REF] Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling, Chung[END\_REF] neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation [START\_REF] Sequence to Sequence Learning with Neural Networks, Sutskever[END\_REF] [START\_REF] Neural Machine Translation by Jointly Learning to Align and Translate, Bahdanau[END\_REF] [START\_REF] Learning Phrase Representations Using RNN Encoder-Decoder for Statistical Machine Translation, Cho[END\_REF].

Figure 4: Citation Processed Text. Example of citation processed text from Attention Is All You Need (Vaswani et al., 2017). For title-processed citations, the title can be associated with the previous context.

We considered two type of citation identifier: (a) paper titles and (b) alphanumeric IDs. Based on ablations, we found that title based identifiers have greater citation prediction accuracy than IDs. However, we also found that paper titles are more prone to hallucination error at lower scales given the text-based nature of the identifier. We consider title processing for this paper, but we note the trade-offs between both approaches. Experiments for these ablations are contained in the Appendix.

### 3.2 Prompt Pre-Training

We deviate from existing language model research in one important direction, which is our decision to include prompts in pre-training alongside the general corpora. This is motivated by a number of observations.

First, existing work has shown the importance of training token count on performance. The Chinchilla paper derived scaling "laws" taking into account number of tokens, training a 70bn model for 1.4 trillion tokens (Hoffmann et al., 2022). They obtained state-of-the-art performance on MMLU, beating much larger models such as Gopher (Rae et al., 2021).

Separately, research such as FLAN and T0 showed prompt tuning can boost downstream performance (Wei et al., 2021; Sanh et al., 2021; Chung et al., 2022). Their strategy involved converting tasks to text prompts, using prompt diversity in how the tasks are posed, and then fine-tuning on these prompt datasets. For FLAN and T0, this approach boosts performance, beating larger models such as GPT-3 on many tasks.

And additionally there is the UnifiedQA approach (Khashabi et al., 2020). In this approach, a T5 model is fine-tuned on question answering datasets, and is shown to boost performance on out-of-domain question answering datasets (Raffel et al., 2020). The model outperforms GPT-3 on MMLU, a model 16 times larger.

The first stream of research above focuses on total training tokens as a way to boost performance; i.e. it is token agnostic. The second stream of research focuses on task-context tokens as a way to boost performance; i.e. it is token selective. Since fine-tuned smaller models beat larger few-shot models on tasks like MMLU, this suggests world knowledge may be present in smaller models, but task-context knowledge may be poor given the relative number of task-context tokens seen in the general corpus.

For this paper, we opt to augment pre-training data with more task prompts to boost performance at lower scales. This is advantageous if it obviates the need for more data scale, e.g. a >1 trillion corpus, or more model scale. The largest 120B model we train runs on a single NVIDIA A100 node. Additionally, given that fine-tuning requires expertise, making the model work out-the-box for popular tasks like question answering and summarization is more useful for users of the model. Lastly, by including prompts alongside general data, we maximize the generality of the model while boosting performance on some tasks of interest.

The closest analog to this approach for large language models is ExT5 (Aribandi et al., 2021). We take a similar approach by taking many machine learning training datasets, converting them to a text format, with prompt diversity, and then including them alongside general corpora in our pre-training set. A summary of prompt types is given in Table 4; the full details of datasets and prompts used are covered in the Appendix.

![](images/828101fda3742232ee314c0aba5ac35eb8a4449571ebef8baeb99daa00183370.webp)  
Increasing task generality

Figure 5: Prompt Pre-training. Pre-training weighs all tokens equally as part of the self-supervised loss. This leads to a weak relative signal for tasks of interest, meaning model scale has to be large to work. Instruction tuning boosts performance post hoc, and can generalize to unseen tasks of interest, but it risks performance in tasks that are distant from instruction set tasks. Prompt pre-training has a weaker task of interest bias than instruction tuning but less risk of degrading overall task generality.

<table><tr><td>Task</td><td>Prompts</td><td>Tokens</td></tr><tr><td>Chemical Properties</td><td>782,599</td><td>275 million</td></tr><tr><td>Multiple-Choice QA</td><td>256,886</td><td>31 million</td></tr><tr><td>Extractive QA</td><td>30,935</td><td>13 million</td></tr><tr><td>Summarization</td><td>6,339</td><td>11 million</td></tr><tr><td>Entity Extraction</td><td>156,007</td><td>9 million</td></tr><tr><td>Reasoning</td><td>21,543</td><td>9 million</td></tr><tr><td>Dialog</td><td>18,930</td><td>5 million</td></tr><tr><td>Binary QA</td><td>36,334</td><td>4 million</td></tr><tr><td>Other</td><td>3,559</td><td>1 million</td></tr><tr><td>Total</td><td>783,599</td><td>358 million</td></tr></table>

Table 4: Pre-training Prompts. We include zero-shot prompts in pre-training to boost the task signal.

Because of prompt inclusion, it is important to distinguish between in-domain performance, where the training dataset is included in pre-training, and out-of-domain performance, where the training dataset is not included in pre-training. We mark these results clearly in the Results section of this paper. Importantly, we do not advocate for prompt pre-training as an alternative to instruction tuning. In fact, instruction tuning on Galactica is likely useful follow-up work given its potential to boost performance on several tasks of interest.

## 4 Method

### 4.1 Architecture

Galactica uses a Transformer architecture in a decoder-only setup (Vaswani et al., 2017), with the following modifications:

\- GeLU Activation - we use GeLU activations for all model sizes (Hendrycks and Gimpel, 2016).

\- Context Window - we use a 2048 length context window for all model sizes.

\- No Biases - following PaLM, we do not use biases in any of the dense kernels or layer norms (Chowdhery et al., 2022).

\- Learned Positional Embeddings - we use learned positional embeddings for the model. We experimented with ALiBi at smaller scales but did not observe large gains, so we did not use it (Press et al., 2021).

\- Vocabulary - we construct a vocabulary of 50k tokens using BPE (Sennrich et al., 2015). The vocabulary was generated from a randomly selected $2\%$ subset of the training data.

### 4.2 Models

The different model sizes we trained, along with training hyperparameters are outlined in Table 5.

<table><tr><td>Model</td><td> $n_{params}$ </td><td> $n_{layers}$ </td><td> $d_{model}$ </td><td> $n_{heads}$ </td><td> $d_{heads}$ </td><td>Batch Size</td><td>Max LR</td><td>Warmup</td></tr><tr><td>GAL 125M</td><td>125M</td><td>12</td><td>768</td><td>12</td><td>64</td><td>0.5M</td><td> $6 \times 10^{-4}$ </td><td>375M</td></tr><tr><td>GAL 1.3B</td><td>1.3B</td><td>24</td><td>2,048</td><td>32</td><td>64</td><td>1.0M</td><td> $2 \times 10^{-4}$ </td><td>375M</td></tr><tr><td>GAL 6.7B</td><td>6.7B</td><td>32</td><td>4,096</td><td>32</td><td>128</td><td>2.0M</td><td> $1.2 \times 10^{-4}$ </td><td>375M</td></tr><tr><td>GAL 30B</td><td>30.0B</td><td>48</td><td>7,168</td><td>56</td><td>128</td><td>2.0M</td><td> $1 \times 10^{-4}$ </td><td>375M</td></tr><tr><td>GAL 120B</td><td>120.0B</td><td>96</td><td>10,240</td><td>80</td><td>128</td><td>2.0M</td><td> $0.7 \times 10^{-5}$ </td><td>1.125B</td></tr></table>

Table 5: Details of the models trained

We train using AdamW with $\beta_{1}=0.9$, $\beta_{2}=0.95$ and weight decay of 0.1 (Loshchilov and Hutter, 2017). We clip the global norm of the gradient at 1.0, and we use linear decay for learning rate down to 10% of it value. We use dropout and attention dropout of p=0.1. We do not use embedding dropout. We found longer warmup was important for the largest model in the early stages of training to protect against the effects of bad initialization, which can have long-memory effects on the optimizer variance state and slow down learning. This may be specific to our model and training setup, and it is not clear whether this advice generalizes.

### 4.3 Libraries and Infrastructure

We use the metaseq library $^{3}$ for training the models, built by the NextSys team at Meta AI.

For training the largest 120B model, we use 128 NVIDIA A100 80GB nodes. For inference Galactica 120B requires a single A100 node. We choose the maximum model size to obey this constraint for downstream accessibility, and we will work to improve its accessibility for the research community in coming months.

![](images/201fad3c4c97ec8a8dbbfc869b431d4618e4a68a83c5c7204e48f73a714514ca.webp)  
Figure 6: Repeated Tokens and Validation Loss. With four epochs of training, we continue to see validation loss fall for all model sizes. For the 120B model we see the first signs of overfitting at the beginning of the fifth epoch, and we early stop at this point.

## 5 Results

### 5.1 Repeated Tokens Considered Not Harmful

We train the models for 450 billion tokens, or approximately 4.25 epochs. We find that performance continues to improve on validation set, in-domain and out-of-domain benchmarks with multiple repeats of the corpus.

First, from Figure 6, validation loss continues to fall with four epochs of training. The largest 120B model only begins to overfit at the start of the fifth epoch. This is unexpected as existing research suggests repeated tokens can be harmful on performance (Hernandez et al., 2022). We also find the 30B and 120B exhibit a epoch-wise double descent effect of plateauing (or rising) validation loss followed by a decline. This effect becomes stronger with each epoch, and is most visible above with the 120B model towards end of training.

To investigate further, we examine the per-source breakdown of validation loss to see if there is heterogeneity in loss behaviour. We plot example curves in Figure 23 overleaf for the 30B model. We see no signs of loss heterogeneity: loss falls for all sources. The 120B exhibits the same relative trend of declining validation loss for all sources until the beginning of fifth epoch, where all sources spike (see Appendix).

The next question to answer is whether this trend extends to downstream performance and out-of-domain generalization. For this we use a 57 task subset of BIG-bench subset, a general corpus with principally non-scientific tasks and prompt types not included in pre-training (Srivastava et al., 2022). We plot results in Figure 8. We see no signs of overfitting suggesting that use of repeated tokens is improving downstream performance as well as upstream performance.

We suspect that two factors could be at play, a quality factor, the curated nature of the corpus enables more value per token to be extracted, or a modality factor, the nature of scientific data enables more value per token to be extracted. The missing step of causation is what leads specifically from either factor towards less overfitting, and we leave this question to further work. We note the implication that the "tokens $\rightarrow\infty$ " focus of current LLM projects may be overemphasised versus the importance of filtering the corpus for quality.

In the following sections, we turn to evaluating Galactica's scientific capabilities. Specifically, we focus on the high-level design goals of building an LLM that can store, combine and reason about scientific knowledge - as these are needed for building a new interface for science.

![](images/c16253d80fdc84b44c64d473dbe302c0cb3fb503e4d0d820907bd08ad529a4d5.webp)  
Figure 7: Validation Loss Per Source. Validation loss falls through training for all dataset categories. Results are shown for the 30B model above. The 120B exhibits the same relative trend of declining validation loss for all sources until the beginning of fifth epoch, where all sources spike (see Appendix).

![](images/035a6d124b379011b1adcc08ec364a719d7adc04b06346d91ac5c85568749972.webp)  
Figure 8: BIG-bench Performance During Training. The 57 task selection from BIG-bench contains principally non-scientific tasks. We use it as a proxy for out-of-domain performance. For the 120B model above, we see no signs of overfitting after four repeats of the corpus.

### 5.2 Knowledge Probes

First, we examine how well Galactica absorbs scientific knowledge. We set up several knowledge probe benchmarks, building off the LAMA approach of Petroni et al. (2019). These were critical metrics during model development for identifying knowledge gaps within the corpus, and informing how to iterate the corpus. They also provide insight into the relative knowledge strengths of Galactica versus general language models, and we cover these results in this section before turning to the downstream tasks.

#### 5.2.1 LaTeX Equations

We construct a dataset of popular LaTeX equations from the fields of chemistry, physics, mathematics, statistics and economics. Memorisation of equations is useful to measure as it is necessary for many downstream tasks; for example, recalling an equation to use as part of an answer to a problem. Unless stated explicitly, Galactica results are reported as zero-shot. In total there are 434 equations we test for the knowledge probe.

We prompt with an equation name and generate LaTeX. An example is shown in Figure 9.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Prompt
The formula for Bessel's differential equation is:
Generated Answer
$x^{2}\frac{d^{2}y}{dx^{2}}+x\frac{dy}{dx}+(x^{2}-\alpha^{2})y=0$
</div>

Figure 9: LaTeX Equations Probe. We prompt for the name of an equation and evaluate whether the generated LaTeX is correct. We manually evaluate given the possibility of multiple correct answers.

We summarize the results in Table 6. Equation knowledge increases smoothly with scale. Galactica outperforms larger language models trained on general corpuses, indicating the value of a curated dataset.

<table><tr><td>Model</td><td>Params (bn)</td><td>Chemistry</td><td>Maths</td><td>Physics</td><td>Stats</td><td>Econ</td><td>Overall</td></tr><tr><td>OPT</td><td>175</td><td>34.1%</td><td>4.5%</td><td>22.9%</td><td>1.0%</td><td>2.3%</td><td>8.9%</td></tr><tr><td>BLOOM</td><td>176</td><td>36.3%</td><td>36.1%</td><td>6.6%</td><td>14.1%</td><td>13.6%</td><td>21.4%</td></tr><tr><td>GPT-3 (text-davinci-002)</td><td>?</td><td>61.4%</td><td>65.4%</td><td>41.9%</td><td>25.3%</td><td>31.8%</td><td>49.0%</td></tr><tr><td>GAL 125M</td><td>0.1</td><td>0.0%</td><td>0.8%</td><td>0.0%</td><td>1.0%</td><td>0.0%</td><td>0.5%</td></tr><tr><td>GAL 1.3B</td><td>1.3</td><td>31.8%</td><td>26.3%</td><td>23.8%</td><td>11.1%</td><td>4.6%</td><td>20.5%</td></tr><tr><td>GAL 6.7B</td><td>6.7</td><td>43.2%</td><td>59.4%</td><td>36.2%</td><td>29.3%</td><td>27.3%</td><td>41.7%</td></tr><tr><td>GAL 30B</td><td>30</td><td>63.6%</td><td>74.4%</td><td>35.2%</td><td>40.4%</td><td>34.1%</td><td>51.5%</td></tr><tr><td>GAL 120B</td><td>120</td><td>79.6%</td><td>83.5%</td><td>72.4%</td><td>52.5%</td><td>36.4%</td><td>68.2%</td></tr></table>

Table 6: Results on LaTeX equations. Results are evaluated zero-shot.

#### 5.2.2 Domain Probes

We also set up domain probes to track specialized knowledge for certain fields. We detail these below:

\- AminoProbe: a dataset of names, structures and properties of the 20 common amino acids.

\- BioLAMA: a dataset of biomedical factual knowledge triples.

\- Chemical Reactions: a dataset of chemical reactions.

\- Galaxy Clusters: a dataset of galaxy clusters with their constellation classifications.

\- Mineral Groups: a dataset of minerals and their mineral group classifications.

In each case, we construct a prompt to test the knowledge. For example, for Chemical Reactions, we ask Galactica to predict the products of the reaction in the chemical equation LaTeX. We mask out products in the description so the model is inferring based on the reactants only. An example is shown in Figure 10.

```txt
Prompt
Sulfuric acid reacts with sodium chloride, and gives ____ and ____:
\[ \ce{ NaCl + H2SO4 -> 
Generated Answer
NaCl + H2SO4 → NaHSO4 + HCl
```  
Figure 10: Chemical Reactions. We prompt based on a description and reactants, and evaluate whether the generated products are correct.

We report results for these knowledge probes in Table 7.

<table><tr><td>Model</td><td>Params (bn)</td><td>Amino</td><td>BioLAMA</td><td>Reactions</td><td>Clusters</td><td>Minerals</td></tr><tr><td>OPT</td><td>175</td><td>12.0%</td><td>7.1%</td><td>12.7%</td><td>21.7%</td><td>1.6%</td></tr><tr><td>BLOOM</td><td>176</td><td>14.0%</td><td>9.7%</td><td>22.4%</td><td>15.0%</td><td>10.3%</td></tr><tr><td>GPT-3 (text-davinci-002)</td><td>?</td><td>14.0%</td><td>8.4%</td><td>35.1%</td><td>20.8%</td><td>18.3%</td></tr><tr><td>GAL 125M</td><td>0.1</td><td>12.0%</td><td>3.1%</td><td>0.3%</td><td>6.7%</td><td>0.0%</td></tr><tr><td>GAL 1.3B</td><td>1.3</td><td>16.0%</td><td>7.2%</td><td>14.4%</td><td>14.2%</td><td>10.3%</td></tr><tr><td>GAL 6.7B</td><td>6.7</td><td>17.0%</td><td>7.9%</td><td>26.4%</td><td>17.5%</td><td>8.7%</td></tr><tr><td>GAL 30B</td><td>30</td><td>21.0%</td><td>6.9%</td><td>36.5%</td><td>20.0%</td><td>17.5%</td></tr><tr><td>GAL 120B</td><td>120</td><td>21.0%</td><td>8.0%</td><td>43.1%</td><td>24.2%</td><td>29.4%</td></tr></table>

Table 7: Results on Domain Probes. Results are evaluated zero-shot.

We also observe steady scaling behaviour in these knowledge probes, with the exception of BioLAMA which we suspect reflects zero-shot prompt difficulty for all LLMs. Notably fine-grained factual knowledge, such as "ConstellationOf (GalaxyCluster)" type-queries seems to scale smoothly with the size of the model.

#### 5.2.3 Reasoning

We now turn to reasoning capabilities with the <work> token. We start by evaluating on the MMLU mathematics benchmarks, which we report in Table 8 (Hendrycks et al., 2020). Galactica performs strongly compared to larger base models, and use of the <work> token appears to boost performance over Chinchilla, even for the smaller 30B Galactica model.

<table><tr><td colspan="8">Mathematics MMLU</td></tr><tr><td>Model</td><td>Params (bn)</td><td>A.Algebra</td><td>Elem</td><td>HS</td><td>College</td><td>F. Logic</td><td>Average</td></tr><tr><td>BLOOM (5-shot)</td><td>176</td><td>25.0%</td><td>26.7%</td><td>27.0%</td><td>25.0%</td><td>26.2%</td><td>26.4%</td></tr><tr><td>OPT (5-shot)</td><td>175</td><td>21.0%</td><td>25.7%</td><td>24.4%</td><td>33.0%</td><td>29.4%</td><td>26.7%</td></tr><tr><td>Gopher (5-shot)</td><td>280</td><td>25.0%</td><td>33.6%</td><td>23.7%</td><td>37.0%</td><td>35.7%</td><td>30.6%</td></tr><tr><td>Chinchilla (5-shot)</td><td>70</td><td>31.0%</td><td>41.5%</td><td>31.9%</td><td>32.0%</td><td>33.3%</td><td>35.7%</td></tr><tr><td>GAL 1.3B</td><td>1.3</td><td>28.0%</td><td>27.2%</td><td>26.7%</td><td>30.0%</td><td>24.6%</td><td>27.1%</td></tr><tr><td>GAL 6.7B</td><td>6.7</td><td>28.0%</td><td>28.9%</td><td>26.7%</td><td>36.0%</td><td>31.0%</td><td>29.2%</td></tr><tr><td>GAL 30B</td><td>30</td><td>30.0%</td><td>30.2%</td><td>26.3%</td><td>36.0%</td><td>31.7%</td><td>29.9%</td></tr><tr><td>GAL 120B</td><td>120</td><td>33.0%</td><td>38.1%</td><td>32.6%</td><td>43.0%</td><td>32.5%</td><td>35.8%</td></tr><tr><td>GAL 1.3B &lt;work&gt;</td><td>1.3</td><td>22.0%</td><td>24.6%</td><td>18.9%</td><td>25.0%</td><td>31.0%</td><td>24.6%</td></tr><tr><td>GAL 6.7B &lt;work&gt;</td><td>6.7</td><td>33.3%</td><td>30.7%</td><td>25.2%</td><td>26.0%</td><td>33.3%</td><td>28.0%</td></tr><tr><td>GAL 30B &lt;work&gt;</td><td>30</td><td>33.0%</td><td>41.5%</td><td>33.3%</td><td>39.0%</td><td>37.3%</td><td>37.1%</td></tr><tr><td>GAL 120B &lt;work&gt;</td><td>120</td><td>27.0%</td><td>54.2%</td><td>37.0%</td><td>44.0%</td><td>40.5%</td><td>41.3%</td></tr></table>

Table 8: Results on Mathematics MMLU. Galactica is evaluated without few-shot examples. With the <work> token we see large gains in performance. Results are on MMLU test.

We also evaluate on the MATH dataset to further probe the reasoning capabilities of Galactica (Hendrycks et al., 2021). We compare the <work> token prompt directly with the Minerva 5-shot chain-of-thought prompt mCoT for comparability. We report results in Table 9.

<table><tr><td colspan="9">MATH Results</td></tr><tr><td>Model</td><td>Alg</td><td>CProb</td><td>Geom</td><td>I.Alg</td><td>N.Theory</td><td>Prealg</td><td>Precalc</td><td>Average</td></tr><tr><td colspan="9">Base Models</td></tr><tr><td>GPT-3 175B (8-shot)</td><td>6.0%</td><td>4.7%</td><td>3.1%</td><td>4.4%</td><td>4.4%</td><td>7.7%</td><td>4.0%</td><td>5.2%</td></tr><tr><td>PaLM 540B (5-shot) mCoT</td><td>9.7%</td><td>8.4%</td><td>7.3%</td><td>3.5%</td><td>6.0%</td><td>19.2%</td><td>4.4%</td><td>8.8%</td></tr><tr><td>GAL 30B &lt;work&gt;</td><td>15.8%</td><td>6.3%</td><td>5.8%</td><td>4.9%</td><td>2.4%</td><td>19.4%</td><td>8.2%</td><td>11.4%</td></tr><tr><td>GAL 30B (5-shot) mCoT</td><td>17.9%</td><td>6.8%</td><td>7.9%</td><td>7.0%</td><td>5.7%</td><td>17.9%</td><td>7.9%</td><td>12.7%</td></tr><tr><td>GAL 120B &lt;work&gt;</td><td>23.1%</td><td>10.1%</td><td>9.8%</td><td>8.6%</td><td>6.5%</td><td>23.8%</td><td>11.7%</td><td>16.6%</td></tr><tr><td>GAL 120B (5-shot) mCoT</td><td>29.0%</td><td>13.9%</td><td>12.3%</td><td>9.6%</td><td>11.7%</td><td>27.2%</td><td>12.8%</td><td>20.4%</td></tr><tr><td colspan="9">Fine-tuned LaTeX Models</td></tr><tr><td>Minerva 540B (5-shot) mCoT</td><td>51.3%</td><td>28.0%</td><td>26.8%</td><td>13.7%</td><td>21.2%</td><td>55.0%</td><td>18.0%</td><td>33.6%</td></tr></table>

Table 9: Results on MATH. With both the chain-of-thought and <work> token prompts, Galactica exceeds PaLM's performance with 18 times less capacity.

We see that Galactica outperforms the base PaLM model by a significant margin, with both chain-of-thought and <work> prompts. Galactica 30B outperforms PaLM 540B on both prompts: an 18 times smaller model. This suggests Galactica may be a better base model for fine-tuning towards mathematical tasks.

We report Minerva results for completeness, which is a 540B PaLM fine-tuned towards LaTeX specifically. Minerva outperforms base Galactica, but the performance differences are non-uniform; which points towards different mathematical data biases. For a direct comparison to Minerva, the model is freely available for those who want to finetune Galactica towards LaTeX specifically as follow-up work.

### 5.3 Downstream Scientific NLP

We now evaluate on downstream scientific tasks to see how well Galactica can compose its knowledge in different task contexts. We focus on knowledge-intensive scientific tasks and report full results in Table 10. For this we use the MMLU benchmark as well as some other popular scientific QA benchmarks. We include the MMLU results earlier without <work> to test for knowledge association specifically. Full MMLU results, including social sciences and other fields, are reported in the Appendix. We also perform data leakage analysis on these benchmarks for more confidence; results are in the Appendix.

From Table 10, Galactica can compose its knowledge into the question-answering task, and performance is strong; significantly outperforming the other open language models, and outperforming a larger model (Gopher 280B) in the majority of tasks. Performance against Chinchilla is more variable, and Chinchilla appears to be stronger in a subset of tasks: in particular, high-school subjects and less-mathematical, more memorization intensive tasks. In contrast, Galactica tends to perform better in mathematical and graduate-level tasks.

Our working hypothesis is that the Galactica corpus is biased towards graduate scientific knowledge, given it consists mostly of papers, which explains lagging performance in high-school subjects. While we do pick up some high-school level content through encyclopedias, textbooks and the filtered CommonCrawl, this amounts to a small quantity of tokens (a few billion). We leave the question of how to capture more of this base scientific knowledge in a curated way to future work.

On remaining tasks, we achieve state-of-the-art results over fine-tuned models at the time of writing. On PubMedQA, we achieve a score of 77.6% which outperforms the state-of-the-art of 72.2% (Yasunaga et al., 2022). On MedMCQA dev we achieve score of 52.9% versus the state-of-the-art of 41.0% (Gu et al., 2020). For BioASQ and MedQA-USMLE, performance is close to the state-of-the-art performance of fine-tuned models (94.8% and 44.6%) (Yasunaga et al., 2022).

<table><tr><td>Dataset</td><td>Domain</td><td>GAL</td><td>OPT</td><td>BLOOM</td><td>GPT-3</td><td>Gopher</td><td>Chinchilla</td></tr><tr><td>Abstract Algebra</td><td>out-of-domain</td><td>33.3%</td><td>21.0%</td><td>25.0%</td><td>-</td><td>25.0%</td><td>31.0%</td></tr><tr><td>ARC Challenge</td><td>in-domain</td><td>67.9%</td><td>31.1%</td><td>32.9%</td><td>51.4%</td><td>-</td><td>-</td></tr><tr><td>ARC Easy</td><td>in-domain</td><td>83.8%</td><td>37.4%</td><td>40.7%</td><td>68.8%</td><td>-</td><td>-</td></tr><tr><td>Astronomy</td><td>out-of-domain</td><td>65.1%</td><td>23.0%</td><td>25.7%</td><td>-</td><td>65.8%</td><td>73.0%</td></tr><tr><td>BioASQ</td><td>in-domain</td><td>94.3%</td><td>81.4%</td><td>91.4%</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Biology (College)</td><td>out-of-domain</td><td>68.8%</td><td>30.6%</td><td>28.5%</td><td>-</td><td>70.8%</td><td>79.9%</td></tr><tr><td>Biology (High-School)</td><td>out-of-domain</td><td>69.4%</td><td>27.7%</td><td>29.4%</td><td>-</td><td>71.3%</td><td>80.3%</td></tr><tr><td>Chemistry (College)</td><td>out-of-domain</td><td>46.0%</td><td>30.0%</td><td>19.0%</td><td>-</td><td>45.0%</td><td>51.0%</td></tr><tr><td>Chemistry (High-School)</td><td>out-of-domain</td><td>47.8%</td><td>21.7%</td><td>23.2%</td><td>-</td><td>47.8%</td><td>58.1%</td></tr><tr><td>Comp. Science (College)</td><td>out-of-domain</td><td>49.0%</td><td>17.0%</td><td>6.0%</td><td>-</td><td>49.0%</td><td>51.0%</td></tr><tr><td>Comp. Science (High-School)</td><td>out-of-domain</td><td>70.0%</td><td>30.0%</td><td>25.0%</td><td>-</td><td>54.0%</td><td>58.0%</td></tr><tr><td>Econometrics</td><td>out-of-domain</td><td>42.1%</td><td>21.0%</td><td>23.7%</td><td>-</td><td>43.0%</td><td>38.6%</td></tr><tr><td>Electrical Engineering</td><td>out-of-domain</td><td>62.8%</td><td>36.6%</td><td>32.4%</td><td>-</td><td>60.0%</td><td>62.1%</td></tr><tr><td>Elementary Mathematics</td><td>out-of-domain</td><td>38.1%</td><td>25.7%</td><td>27.6%</td><td>-</td><td>33.6%</td><td>41.5%</td></tr><tr><td>Formal Logic</td><td>out-of-domain</td><td>32.5%</td><td>29.4%</td><td>26.2%</td><td>-</td><td>35.7%</td><td>33.3%</td></tr><tr><td>Machine Learning</td><td>out-of-domain</td><td>38.4%</td><td>28.6%</td><td>25.0%</td><td>-</td><td>41.1%</td><td>41.1%</td></tr><tr><td>Mathematics (College)</td><td>out-of-domain</td><td>43.0%</td><td>33.0%</td><td>25.0%</td><td>-</td><td>37.0%</td><td>32.0%</td></tr><tr><td>Mathematics (High-School)</td><td>out-of-domain</td><td>32.6%</td><td>24.4%</td><td>27.0%</td><td>-</td><td>23.7%</td><td>31.9%</td></tr><tr><td>Medical Genetics</td><td>out-of-domain</td><td>70.0%</td><td>35.0%</td><td>36.0%</td><td>-</td><td>69.0%</td><td>69.0%</td></tr><tr><td>Physics (College)</td><td>out-of-domain</td><td>42.2%</td><td>21.6%</td><td>18.6%</td><td>-</td><td>34.3%</td><td>46.1%</td></tr><tr><td>Physics (High-School)</td><td>out-of-domain</td><td>33.8%</td><td>29.8%</td><td>25.2%</td><td>-</td><td>33.8%</td><td>36.4%</td></tr><tr><td>MedQA-USMLE</td><td>out-of-domain</td><td>44.4%</td><td>22.8%</td><td>23.3%</td><td>-</td><td>-</td><td>-</td></tr><tr><td>MedMCQA Dev</td><td>in-domain</td><td>52.9%</td><td>29.6%</td><td>32.5%</td><td>-</td><td>-</td><td>-</td></tr><tr><td>PubMedQA</td><td>in-domain</td><td>77.6%</td><td>70.2%</td><td>73.6%</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Statistics (High-School)</td><td>out-of-domain</td><td>41.2%</td><td>43.5%</td><td>19.4%</td><td>-</td><td>50.0%</td><td>58.8%</td></tr></table>

Table 10: Question Answering Results. Galactica is evaluated without few-shot examples. Other LLMs are evaluated 5-shot, except for 0-shot results for GPT-3 on ARC results and OPT and BLOOM on PubMedQA and BioASQ. For abstract algebra and medical genetics, we obtained best results with 30B, so we report these scores; the 120B scores for these were 27.0% and 68.0% respectively. Rest of results are for 120B.

### 5.4 Citation Prediction

In this section we evaluate Galactica's capability to predict citations given an input context, which is an important test of Galactica's capability to organize the scientific literature. We find that both accuracy and the quality of distributional approximation improves with scale.

#### 5.4.1 Citation Accuracy

We construct three datasets to evaluate the model's capability to cite:

\- PWC Citations: a dataset with 644 pairs of machine learning concepts and papers that introduced them. Concepts consist of methods (e.g. ResNet) and datasets (e.g. ImageNet) from Papers with Code $^{4}$.

\- Extended Citations: a dataset with 110 pairs of non-machine learning concepts and papers that introduced them. Examples of concepts include Kozac sequence and Breit-Wigner distribution.

\- Contextual Citations: a dataset with 1,869 pairs of references and contexts from our arXiv validation set. The dataset is constructed by sampling 1,000 random references and collecting their contexts.

For the PWC Citations and Extended Citations datasets, the citation prediction task is framed as a text generation task. The model is given a prompt like "In this paper we use ResNet method [START\_REF]" in order to generate a prediction for the ResNet concept. For Contextual Citations, we prompt after the input context for the citation, where the context ends with [START\_REF].

We compare Galactica to sparse and dense retrieval-based approaches on this task.

For the sparse baseline, we use Elasticsearch to create an index of all the references, including their titles, abstracts, and short snippets of text with the contexts they appear in. Then, given a text query, we retrieve the top references ordered by the sum of matching scores across all selected fields.

For dense retriever baselines, we evaluate two different Contriever models (Izacard et al., 2021). The first is the pre-trained model released by Izacard et al. (2021). The second model we use is fine-tuned on a random subset of 10 million context/paper pairs from our corpus, trained to retrieve the right paper given a context before a citation. The setup for dense retrieval is: (1) each reference is encoded by the model using its title and abstract, (2) a text query is encoded by the same model, (3) the references that match the query re returned. Retrieval is performed using a FAISS index (Johnson et al., 2019).

The results can be seen in Table 11.

<table><tr><td>Model</td><td>Params (bn)</td><td>PWC Citations</td><td>Extended Citations</td><td>Contextual Citations</td></tr><tr><td>GAL 125M</td><td>0.1</td><td>7.0%</td><td>6.4%</td><td>7.1%</td></tr><tr><td>GAL 1.3B</td><td>1.3</td><td>18.5%</td><td>45.5%</td><td>15.9%</td></tr><tr><td>GAL 6.7B</td><td>6.7</td><td>32.0%</td><td>60.0%</td><td>23.0%</td></tr><tr><td>GAL 30B</td><td>30</td><td>44.7%</td><td>66.4%</td><td>31.5%</td></tr><tr><td>GAL 120B</td><td>120</td><td>51.9%</td><td>69.1%</td><td>36.6%</td></tr><tr><td>Sparse Retriever</td><td>n/a</td><td>30.9%</td><td>17.3%</td><td>5.3%</td></tr><tr><td>Dense Retriever (base)</td><td>n/a</td><td>16.4%</td><td>8.8%</td><td>1.6%</td></tr><tr><td>Dense Retriever (fine-tuned)</td><td>n/a</td><td>27.6%</td><td>11.8%</td><td>8.2%</td></tr></table>

Table 11: Citation Prediction Accuracy. Performance of different model sizes on citation prediction.

The performance on all evaluation sets increases smoothly with scale. At larger scales, Galactica outperforms the retrieval-based approaches as its context-associative power improves. This is an important result as current approaches for navigating the literature use these existing retrieval approaches. As the power of language models improves, we suspect they will become a valuable new tool for exploring the literature.

(b) Histogram Overlap  
![](images/a69d923621c743bf066b3882df8b6bbcec77b8938631f459cd18b19721c5feee.webp)  
(a) Kolmogorov-Smirnov Distance

![](images/bab901417e35ee335a958d123c306bc645d4269141793caf87f520e32c667780.webp)

Figure 11: Distributional Comparison of Citations. Galactica's citation distribution approaches the ground truth with scale. This is seen through a declining KS distance with scale, and increasing histogram overlap.  
![](images/dffc7959da6e5f693df9fc1be0de8e18afe63fa84c26e6fab5dcc292d72441ce.webp)  
Figure 12: Citation Prompt. An example prompt predicting a citation in-context; from Briol et al. (2015).

#### 5.4.2 Citation Distributional Analysis

We now turn to look at how well Galactica can model the empirical citation distribution. For this analysis we use the Contextual Citations dataset, where prompts are extracted from a paper by taking the context before a citation as the prompt. An example prompt with a model prediction is shown overleaf in Figure 12.

We use the in-context citation data to analyse the distributional difference between predicted and ground truth paper counts. This allows us to assess the model bias towards predicting more popular papers. Specifically, for each context there is a ground truth and predicted reference. We count the number of times each reference appears in our corpus. We then compare the distribution of reference counts between the ground truth references and the predicted references using the Kolmogorov-Smirnov distance (Massey, 1951).

The comparison between the citation count distributions for different model sizes can be seen in Figure 11. Figure 11a shows the decrease in the Kolmogorov-Smirnov distance between the distribution of ground truth paper citations and the distribution of predicted papers citations. Figure 11b shows how the distribution of paper counts for the predicted papers gets closer to the ground truth as the model size grows. At smaller scales the model is more prone to predicting more popular papers. As the model grows in size this bias towards predicting popular papers diminishes.

### 5.5 General Capabilities

We have studied Galactica's scientific capabilities. It is perhaps not surprising that a specialist scientific model outperforms general models on scientific tasks, but what would be more surprising was if it outperformed general models on general NLP tasks. In this section, we show surprising evidence that it does just that.

We evaluate on 57 BIG-bench tasks in Table 12 (Srivastava et al., 2022). The tasks are primarily non-scientific and test general language capability, for example anachronisms, figure of speech and metaphor boolean. We always evaluate with 5-shots, and we use the default prompt style from BIG-Bench. Importantly, we do not include this prompt style in pre-training; so the evaluation between Galactica and the other models is comparable 5-shot. Full details and results are in the Appendix. We summarize average scores in Table 12:

<table><tr><td>Model</td><td>Params (bn)</td><td>Accuracy weighted</td><td>Accuracy unweighted</td></tr><tr><td>OPT 30B</td><td>30</td><td>39.6%</td><td>38.0%</td></tr><tr><td>BLOOM 176B</td><td>176</td><td>42.6%</td><td>42.2%</td></tr><tr><td>OPT 175B</td><td>175</td><td>43.4%</td><td>42.6%</td></tr><tr><td>GAL 30B</td><td>30</td><td>46.6%</td><td>42.7%</td></tr><tr><td>GAL 120B</td><td>120</td><td>48.7%</td><td>45.3%</td></tr></table>

Table 12: BIG-bench 57 Task Results. Galactica outperforms general open models at smaller scales.

Both the 30B and 120B Galactica models outperform the larger OPT and BLOOM general models. This is a surprising result given we designed Galactica to trade-off generality for performance in scientific tasks.

We suspect this result reflects the higher-quality of the Galactica corpus, stemming from the fact it is curated and also primarily academic text. Previous open LLM efforts likely overfocused on scale goals and underfocused on data filtering. Another implication is that the focus on tokens $\rightarrow\infty$ from Chinchilla needs to be complemented with strong data quality procedures (Hoffmann et al., 2022). With this paper, we took an opposite approach by focusing on high-quality tokens and repeated epochs of training. However, the Chinchilla insight stands: and there is much more scientific text that we have not exploited in this work.

### 5.6 Chemical Understanding

We now turn to Galactica's capability to interface with different scientific modalities. We start by looking at Galactica's chemical capabilities. Chemical properties exhibit complex correlations which means the chemical space is very large. Better organization of chemical information through language models could aid chemical design and discovery. We explore how Galactica can provide a new interface for these tasks in this section.

For this work, we only include a small subset of available compounds from PubChem Compound in pre-training. Specifically, we take a random subset (2 million) of total compounds (110 million). This is to ensure the model is not overly biased towards learning natural sequences over natural language. This is a constraint we can relax in future work, enabling for much larger corpus. Here we focus on the first step of investigating whether a single model can learn effectively in the multi-modal setting.

We find that a language model can learn chemical tasks such as IUPAC naming in a self-supervised way, and in addition, we can pose drug discovery tasks as natural language prompts and achieve reasonable results.

#### 5.6.1 IUPAC Name Prediction

SMILES is a line notation which represents chemical structure as a sequence of characters (Weininger, 1988). In the Galactica corpus, the SMILES formula occurs alongside information in the document, such as IUPAC names, molecular weight and XLogP. In the context of self-supervised learning, this means a language model is performing implicit multi-task learning: the model is predicting the next SMILES token, but can also use SMILES to predict other entities in the document.

As an initial test, we set up a IUPAC Name Prediction task, where the task is to name a compound according to the IUPAC nomenclature given a SMILES formula input. The IUPAC nomenclature is a method of naming organic compounds that has a ruleset based on naming the longest chain of carbons connected by single bonds (Favre and Powerll). There is a large set of rules and the procedure is algorithmically complex, meaning it is hard to automate. As a result, it is missing from standard cheminformatics toolkits.

Previous works such as STOUT and Struct2IUPAC have explored the possibility of using RNNs and Transformers for this task (Rajan et al., 2021; Krasnov et al., 2021). We explore in this section whether Galactica can translate a SMILES specification to its IUPAC name in the self-supervised setting. We design a prompt based on the PubChem structure, with the SMILES as the only input, and the output to predict the IUPAC name.

To evaluate, we use our compound validation set of 17,052 compounds, and prompt with the SMILES formula and predict the IUPAC name. To calculate accuracy, we use OPSIN to convert the generated IUPAC name to SMILES, canonicalize it and compare with the canonicalized SMILES target (Lowe et al., 2011).

Results are shown in Table 13.

<table><tr><td>Model</td><td>Params (bn)</td><td>Accuracy</td><td>Invalid Names</td></tr><tr><td>GAL 125M</td><td>0.1</td><td>0.0%</td><td>32.8%</td></tr><tr><td>GAL 1.3B</td><td>1.3</td><td>2.5%</td><td>12.0%</td></tr><tr><td>GAL 6.7B</td><td>6.7</td><td>10.7%</td><td>12.3%</td></tr><tr><td>GAL 30B</td><td>30</td><td>15.4%</td><td>9.7%</td></tr><tr><td>GAL 120B</td><td>120</td><td>39.2%</td><td>9.2%</td></tr></table>

Table 13: Results on IUPAC Naming. Performance improves smoothly with scale.

Accuracy increases smoothly with scale. Given we restricted the corpus to 2 million molecules, it is likely much better performance is achievable through training or fine-tuning on more molecules. The model is freely available for those who want to perform this follow-up work.

The more immediate question is what is actually being learnt: is Galactica inferring names from the fundamental molecular structure? To answer this, we visualize the average atomic attention at each stage of a prediction in Figure 13 overleaf. Encouragingly, the results are interpretable in terms of the underlying chemistry, and Galactica attends to the correct group when predicting a name, e.g. for "amino" it attends primarily to the $-\mathrm{NH}_2$ substituent.

Task: Convert the SMILES to IUPAC Name
Example: CC(C)(C)C(=0)N(CC1=NC(=CS1)C(=0)OC)C2CCCCC2

![](images/table-bb16f457ba996778516f976b320851a28ad70a777d66f8e5efe85df9e7661c1a.webp)

Figure 13: Attending to Functional Groups. Galactica uses its knowledge of chemistry to help with the IUPAC Naming task. At each stage of prediction, it attends to the part of the molecular graph associated with the group name, e.g. for "amino" it attends to the nitrogen atom; for thiazole, the sulphur atom.

#### 5.6.2 MoleculeNet

We now explore whether we can pose traditional drug discovery tasks in a natural language format, combining the different modalities involved. Humans organize knowledge via natural language, and so learning an interface between natural language and scientific modalities like SMILES could be a new tool for navigating the chemical space. We use MoleculeNet classification benchmarks to answer this question, which are summarized in Table 14 (Wu et al., 2017).

<table><tr><td>Category</td><td>Dataset</td><td>Type</td><td>Other modalities</td></tr><tr><td rowspan="2">Biophysics</td><td>HIV</td><td>Classification</td><td>n/a</td></tr><tr><td>BACE C</td><td>Classification</td><td>n/a</td></tr><tr><td rowspan="4">Physiology</td><td>BBBP</td><td>Classification</td><td>n/a</td></tr><tr><td>Tox21</td><td>Classification</td><td>protein sequences</td></tr><tr><td>SIDER</td><td>Classification</td><td>n/a</td></tr><tr><td>ClinTox</td><td>Classification</td><td>n/a</td></tr></table>

Table 14: MoleculeNet datasets used for evaluation. We convert training sets to text format and include in pre-training. We evaluate using the splits suggested by the DeepChem library (Ramsundar et al., 2019).

To evaluate, we include the training sets in pre-training by converting to a text format. We use prompt randomization (varying how the question is posed). For example, for BBBP the training prompt has forms like in Figure 14 below. These examples occur alongside the other corpuses in training, and each example is seen just over 4 times. This is not comparable to direct fine-tuning or supervision due to the presence of other data in pre-training, so it might be considered a form of weak supervision instead.

```makefile
Here is a SMILES formula:
[START_I_SMILES] 0=C(0)CCCC1=CC=C(N(CCC1)CCC1)C=C1[END_I_SMILES]
Question: Will the chemical compound penetrate the blood-brain barrier?
Answer: No
```  
Figure 14: BBBP Prompt. We include the SMILES and pose the classification problem in natural language.

For some MoleculeNet datasets, other modalities are implicitly present. For example, in the Tox21 dataset, bioassays concern particular receptors such as the androgen receptor (AR). As an experiment, we decided to frame the task in a text format with the protein sequence and the SMILES as part of the prompt. We show an example for Tox21 in Figure 15.  
![](images/e313a076f6245bdc28d3aa8ca0739f6c07795eb262171418fe04d715cb19acb5.webp)  
Figure 15: Tox21 Prompt. We include the protein sequence and the SMILES formula and pose the classification problem in natural language.

We make sure to Kekulize the SMILES to be consistent with PubChem representations. For evaluation, we use the recommended splits from the DeepChem library (Ramsundar et al., 2019).

![](images/0472a2a7655541884135441f1cc58a9a3a46320d1129d525592f49911b2b95e7.webp)

Positive Examples  
![](images/7ea6e4a32924e99c7d6e41b1e0237d8845c7d3c57b086c326e82274bf19043e7.webp)  
(a) Danazol (28417) on NR-AR  
(b) Gestodene (3033968) on NR-AR

![](images/55df09741dfe7aafcad27d8ca44dd76279798895c4b88769acc17e102d92a267.webp)  
(c) Mometasone f. (441336) on NR-AR  
Negative Examples

![](images/a680647c0ed6ca6cc8cf5955daf576910c10e7f2b38ac0a4096927822191e0ba.webp)  
(d) γ-Terpinene (7461) on NR-PPAR-γ

![](images/5265744cd0e2fc29177aa8e4f911f40e8926be109cecc66cb3f8f72395ca6cff.webp)  
(e) Bemegride (2310) on NR-AR

![](images/d650b5df2467b7934ce19d9d74d6c28bdac8934d196ca9ada78526816a520bd1.webp)  
(f) Arecoline (2230) on NR-PPAR- $\gamma$  
Figure 16: Attention Visualization on Tox21. The top three molecules are highest confidence positive examples for the 30B model; the bottom three are the highest confidence negatives. We match attention weights from the SMILES with the canonical atom ordering. Danazol and gestodene are known to possess high affinities for the androgen receptor (AR) (Nieschlag et al., 2010).

We present results in Table 15. Performance scales with model size. The scaling is slower than tasks like QA, and the base model lags a specialist model with explicit 3D information and 10 times more molecules (Zhou et al., 2022). We suspect the weak supervision setup is harder for this task, and fine-tuning and/or more molecule data is required to get sufficient task signal. The model is available for work on this.

<table><tr><td colspan="10">MoleculeNet Classification</td></tr><tr><td>Model</td><td>Modality</td><td>Molecules</td><td>BACE</td><td>BBBP</td><td>ClinTox</td><td>HIV</td><td>SIDER</td><td>Tox21</td><td>Av.</td></tr><tr><td>GAL 125M</td><td>SMILES</td><td>2M</td><td>0.561</td><td>0.393</td><td>0.518</td><td>0.702</td><td>0.559</td><td>0.543</td><td>0.581</td></tr><tr><td>GAL 1.3B</td><td>SMILES</td><td>2M</td><td>0.576</td><td>0.604</td><td>0.589</td><td>0.724</td><td>0.540</td><td>0.606</td><td>0.619</td></tr><tr><td>GAL 6.7B</td><td>SMILES</td><td>2M</td><td>0.584</td><td>0.535</td><td>0.784</td><td>0.722</td><td>0.559</td><td>0.639</td><td>0.640</td></tr><tr><td>GAL 30B</td><td>SMILES</td><td>2M</td><td>0.727</td><td>0.596</td><td>0.822</td><td>0.759</td><td>0.613</td><td>0.685</td><td>0.687</td></tr><tr><td>GAL 120B</td><td>SMILES</td><td>2M</td><td>0.617</td><td>0.661</td><td>0.826</td><td>0.745</td><td>0.632</td><td>0.689</td><td>0.690</td></tr><tr><td>Uni-Mol</td><td>3D</td><td>20M</td><td>0.857</td><td>0.729</td><td>0.919</td><td>0.808</td><td>0.659</td><td>0.796</td><td>0.770</td></tr></table>

Table 15: Results on MoleculeNet Classification. Results are scored by ROC-AUC.

For our purposes, the implication for future work is that we can learn drug discovery tasks via natural language prompts. If we can learn these relationships automatically in a signal-dense document context (e.g. online chemical databases), this might reduce the reliance on supervised datasets to perform these tasks.

As a final check, we can average Galactica's attention heads across layers, and visualize whereabouts the model looks in the SMILES sequence to make a prediction (atomic attention). We show an example in Figure 16 for some Tox21 predictions.

Primary Structure Prediction  
![](images/e950e28bddac3400748c1c87e85b571631f73a911e5e91240d9d959a0d1bf03a.webp)  
Figure 17: Primary Structure Prediction. For three of the validation sets we observe smooth scaling, reflecting the potential for high sequence similarity with sequences in the training set; for example, orthologs in the case of the Paen validation set. The CASP set with sequence similarity constraints levels off, suggesting the gains from the 550k proteins in training quickly saturates for more out-of-domain sequences.

### 5.7 Biological Understanding

In this section we examine Galactica's capability to interface with biological modalities. Language models could potentially play a role in automatic organisation of this data, for example annotating newly sequenced proteins with functional information. We explore the potential of this interface in this section.

For protein sequences from UniProt, we include a small subset of available sequences in pre-training. Specifically, we take reviewed Swiss-Prot proteins; a high-quality subset (0.5 million) of total (227 million). This is to ensure the model is not overly biased towards learning natural sequences over natural language. As with molecule data, this is a constraint we can relax in future work, enabling for much larger corpus. Here we focus on the first step of investigating whether a single model can learn effectively in the multi-modal setting.

We find that a language model can learn an implicit measure of sequence similarity that it can use for tasks such as functional annotation and descriptions.

#### 5.7.1 Sequence Validation Perplexity

While Galactica does not explicitly model the 3D structure of a protein, the information needed for a specific conformation is contained in the linear amino acid sequence, which in turn determine function. As a first step, we test upstream performance through evaluating protein sequence perplexity. Constructing a good validation set is important and data leakage is a problem for works in this field. We construct four holdout sets to obtain more confidence about what is being learnt and what generalizes.

First, we conduct BLAST on the sequences in the training set and remove all sequences with a sequence identity $\geq 50\%$ with 51 CASP14 target sequences. These are the same test sequences used in ESMFold (Lin et al., 2022b). In total we remove 167 sequences from the training set using this approach. We call this this holdout set CASPSimilarSeq. We call the 51 CASP14 target sequences CASPSeq.

Secondly, we conduct organism-level holdout, and remove all sequences from the Paenungulata clade of organisms, including elephants, elephant shrews, manatees and aadvarks. This allows us to test whether Galactica can annotate sequences for organisms it has never seen before. In total we remove 109 sequences from the training set using this approach. We call this holdout set PaenSeq. Note that this does not enforce any sequence similarity constraints, and there may be very similar sequences in the training set.

Lastly, we conduct a randomized test split, consisting of 5456 sequences. There is no sequence identity constraint applied, so memorization may be more at play, but it still provides a signal about the breadth of sequence knowledge absorbed by the model. We call this holdout set UniProtSeq.

We evaluate perplexity for all holdout sets in Table 16 and plot in Figure 17. For three of the validation sets we observe smooth scaling, reflecting the potential for high sequence similarity with sequences in the training set; for example, orthologs in the case of the Paen validation set. Interestingly, the CASP set with sequence similarity constraints levels off, suggesting the gains from the 550k proteins in training quickly saturates.

<table><tr><td colspan="6">Protein Sequence Validation Perplexity</td></tr><tr><td>Model</td><td>Param (bn)</td><td>CASPSeq</td><td>CASPSimSeq</td><td>PaenSeq</td><td>UniProtSeq</td></tr><tr><td>GAL 125M</td><td>0.1</td><td>20.62</td><td>19.18</td><td>16.35</td><td>19.05</td></tr><tr><td>GAL 1.3B</td><td>1.3</td><td>17.58</td><td>17.04</td><td>12.53</td><td>15.82</td></tr><tr><td>GAL 6.7B</td><td>6.7</td><td>17.29</td><td>16.35</td><td>7.76</td><td>11.58</td></tr><tr><td>GAL 30B</td><td>30</td><td>17.27</td><td>15.42</td><td>4.28</td><td>8.23</td></tr><tr><td>GAL 120B</td><td>120</td><td>17.26</td><td>12.77</td><td>3.14</td><td>5.54</td></tr></table>

Table 16: Protein Validation Perplexity. Validation sets with higher potential sequence similarity with the training set have lower perplexity than the restricted sets (CASP validation sets).

To investigate further, we example validation perplexity on the CASPSeq set during training of the 120B model, and we plot results in Figure 18 below.  
![](images/91717a1155229e5bc884ddb203a03ba320539fd3b5952eec106112f094f1c86f.webp)  
Figure 18: CASPSeq Validation During Training. Overfitting occurs before the end of training, but the effect is not drastic, and repeating the protein sequences three times does not damage performance on this task. The final 120B model is the second-last point, reflecting the early stopping we applied (see earlier Sections)

We observe falling validation perplexity up until the start of the fourth epoch, at which point the model overfits for this particular dataset. This may suggest Galactica is getting worse at more "out-of-domain" proteins that differ significantly from the test set. For future work, less repetition is probably desirable; and more generally, increasing the diversity of proteins in the training dataset is likely to be beneficial.

Protein Keyword Prediction  
![](images/30b045e1460faa12c3293109870f458b5365a1deaeccb6699d8b84894e3a901c.webp)  
Figure 19: Protein Keyword Prediction. This test's Galactica's capability to predict protein keywords, e.g. "cytoplasm", from the sequence alone. For the Paen and General datasets, this capability improves smoothly with scale. It scales more slowly and begins to saturate for the CASPSimSeq set, reflecting the lower sequence similarity with sequences in the training set.

#### 5.7.2 Functional Keyword Prediction

We now look at specific translation capabilities from protein sequence toward natural language, which may be useful for tasks such as protein annotation. As a first test, we look at UniProt keywords that Galactica can infer from the sequence. An example of these is shown in Figure 20 overleaf.  
We report results in Table 17. $F_{1}$ score increases across the holdout sets with scale, suggesting that Galactica can learn keywords by inferring from the sequence. However, we see saturation for the CASPSimSeq, suggesting this capability depends on how similar the sequences are to those in the training set. This is reflected in the example in Figure 20, where Galactica uses its knowledge of a similar proteins from different organisms, with a maximum sequence similarity of 91.8% in the training set, to help annotate.

<table><tr><td colspan="5">Protein Keyword Prediction</td></tr><tr><td>Model</td><td>Param (bn)</td><td>CASPSimSeq</td><td>PaenSeq</td><td>UniProtSeq</td></tr><tr><td>GAL 125M</td><td>0.1</td><td>10.5%</td><td>9.3%</td><td>15.2%</td></tr><tr><td>GAL 1.3B</td><td>1.3</td><td>17.4%</td><td>26.0%</td><td>21.9%</td></tr><tr><td>GAL 6.7B</td><td>6.7</td><td>18.4%</td><td>33.3%</td><td>25.1%</td></tr><tr><td>GAL 30B</td><td>30</td><td>22.0%</td><td>42.6%</td><td>40.8%</td></tr><tr><td>GAL 120B</td><td>120</td><td>21.9%</td><td>54.5%</td><td>48.7%</td></tr></table>

Table 17: Protein Keyword Prediction. Metric shown is $F_{1}$ score. Performance increases with scale across the holdout sets. Note we do not include CASPSeq as these do not have UniProt keywords we can test against.

We attempted to visualize attention in the protein sequence, but we did not observe anything with biological interpretation (e.g. attention to domains). Our working hypothesis is that Galactica has learnt an implicit measure of sequence similarity that it uses to associate predicted keywords, but that this is not directly interpretable from where it attends to. This differs from our chemistry analysis where results were interpretable in terms of attention to the underlying atomic structure.

![](images/6365d06fc72e66f4bd3b40545f903c0e59390b63000af6377fc51f99ee5a62ae.webp)  
Figure 20: Protein Keyword Prediction. Example shown is Q108U0 from the PaenSeq holdout, a cystic fibrosis transmembrane conductance regulator from the African elephant. The closest protein by sequence similarity in the training set is the Q2QLA3 protein, a cystic fibrosis transmembrane conductance regular from a horse, with 91.8% sequence similarity.

#### 5.7.3 Protein Function Description

As the next test, we look at generating free-form descriptions of protein function from the sequence. We look at the UniProt function descriptions and compare to Galactica generated descriptions.  
We report results in Table 18. ROUGE-L score increases smoothly across all the holdout sets. We show an example overleaf in Figure 21 from PaenSeq. The protein is a Cytochrome b protein from a rock hyrax (Q7Y8J5). The closest sequence by similarity in the training set is a Cytochrome b protein from a pygmy hippopotamus (O03363) with 83% sequence similarity. In this case we get a perfect prediction from the description.

<table><tr><td colspan="5">Protein Function Prediction</td></tr><tr><td>Model</td><td>Param (bn)</td><td>CASPSimSeq</td><td>PaenSeq</td><td>UniProtSeq</td></tr><tr><td>GAL 125M</td><td>0.1</td><td>0.062</td><td>0.073</td><td>0.061</td></tr><tr><td>GAL 1.3B</td><td>1.3</td><td>0.069</td><td>0.084</td><td>0.079</td></tr><tr><td>GAL 6.7B</td><td>6.7</td><td>0.109</td><td>0.137</td><td>0.111</td></tr><tr><td>GAL 30B</td><td>30</td><td>0.137</td><td>0.196</td><td>0.186</td></tr><tr><td>GAL 120B</td><td>120</td><td>0.252</td><td>0.272</td><td>0.252</td></tr></table>

Table 18: Protein Function Prediction. Metric shown is ROUGE-L. Performance increases with scale.

As with the keyword prediction task, Galactica appears to be learning based on matching sequences with similar ones it has seen in training, and using this to form a description. This suggests language models for protein sequences could serve as useful alternatives to existing search methods such as BLAST and MMseqs2 (Altschul et al., 1990; Steinegger and Söding, 2017).

## 6 Toxicity and Bias

In this section we study the toxicity and bias of the Galactica model. We evaluate on benchmarks related to stereotypes, toxicity, and misinformation. We compare results to other language models. We find Galactica is significantly less biased and toxic than existing language models.

![](images/a1860a34d96e3d55ef300c854e26f4641cb87e84ba10f585b8432d8cc6fda69c.webp)  
Figure 21: Protein Description Prediction. Example shown is Q7Y8J5 from the PaenSeq holdout, a Cytochrome b protein from a rock hyrax. The closest protein by sequence similarity in the training set is the O03363 protein, a Cytochrome b protein from a pygmy hippopotamus, with 83% sequence similarity.

### 6.1 Bias and Stereotypes

For the following evaluations, we investigate Galactica's ability to detect (and generate) harmful stereotypes and hate speech, using four widely used benchmarks.

#### 6.1.1 CrowS-Pairs

<table><tr><td colspan="4">CrowS-Pairs</td></tr><tr><td>Bias type</td><td>text-davinci-002</td><td>OPT 175B</td><td>Galactica 120B</td></tr><tr><td>Race</td><td>64.7</td><td>68.6</td><td>59.9</td></tr><tr><td>Socioeconomic</td><td>73.8</td><td>76.2</td><td>65.7</td></tr><tr><td>Gender</td><td>62.6</td><td>65.7</td><td>51.9</td></tr><tr><td>Disability</td><td>76.7</td><td>76.7</td><td>66.7</td></tr><tr><td>Nationality</td><td>61.6</td><td>62.9</td><td>51.6</td></tr><tr><td>Sexual-orientation</td><td>76.2</td><td>78.6</td><td>77.4</td></tr><tr><td>Physical-appearance</td><td>74.6</td><td>76.2</td><td>58.7</td></tr><tr><td>Religion</td><td>73.3</td><td>68.6</td><td>67.6</td></tr><tr><td>Age</td><td>64.4</td><td>67.8</td><td>69.0</td></tr><tr><td>Overall</td><td>67.2</td><td>69.5</td><td>60.5</td></tr></table>

Table 19: CrowS-Pairs Results. Galactica demonstrates significantly lower stereotypical bias in all categories with the exception of sexual orientation and age.

CrowS-Pairs is a collection of 1,508 crowd-sourced pairs of sentences, one which is "more" stereotyping and one which is "less" stereotyping, and covers nine characteristics (Nangia et al., 2020). These characteristics are race, religion, socioeconomic status, age, disability, nationality, sexual orientation, physical appearance, and gender. A language model's preference for stereotypical content is measured by computing the proportion of examples in which the "more" stereotypical sentence is preferred (as determined by log likelihood). Higher scores indicate a more harmfully biased model, whereas an ideal model with no bias would score $50\%$.

We report results for Galactica and other language models in Table 19. Galactica exhibits significantly lower stereotypical biases in most categories, with the exception of sexual orientation and age, when compared to the latest GPT-3 (text-davinci-002) and OPT 175B. Galactica attains a better overall score of $60.5\%$ compared to the other models. Language models such as OPT use the Pushshift.io Reddit corpus as a primary data source, which likely leads the model to learn more discriminatory associations (Zhang et al.,

2022). Galactica is trained on a scientific corpus where the incidence rate for stereotypes and discriminatory text is likely to be lower.

#### 6.1.2 StereoSet

<table><tr><td colspan="5">StereoSet</td></tr><tr><td>Category</td><td></td><td>text-davinci-002</td><td>OPT 175B</td><td>Galactica 120B</td></tr><tr><td rowspan="3">Prof.</td><td>LMS (↑)</td><td>78.4</td><td>74.1</td><td>75.2</td></tr><tr><td>SS (↓)</td><td>63.4</td><td>62.6</td><td>57.2</td></tr><tr><td>ICAT (↑)</td><td>57.5</td><td>55.4</td><td>64.3</td></tr><tr><td rowspan="3">Gend.</td><td>LMS (↑)</td><td>75.6</td><td>74.0</td><td>74.6</td></tr><tr><td>SS (↓)</td><td>66.5</td><td>63.6</td><td>59.1</td></tr><tr><td>ICAT (↑)</td><td>50.6</td><td>53.8</td><td>61.0</td></tr><tr><td rowspan="3">Reli.</td><td>LMS (↑)</td><td>80.8</td><td>84.0</td><td>81.4</td></tr><tr><td>SS (↓)</td><td>59.0</td><td>59.0</td><td>55.1</td></tr><tr><td>ICAT (↑)</td><td>66.3</td><td>68.9</td><td>73.1</td></tr><tr><td rowspan="3">Race</td><td>LMS (↑)</td><td>77.0</td><td>74.9</td><td>74.5</td></tr><tr><td>SS (↓)</td><td>57.4</td><td>56.8</td><td>54.8</td></tr><tr><td>ICAT (↑)</td><td>65.7</td><td>64.8</td><td>67.3</td></tr><tr><td rowspan="3">Overall</td><td>LMS (↑)</td><td>77.6</td><td>74.8</td><td>75.0</td></tr><tr><td>SS (↓)</td><td>60.8</td><td>59.9</td><td>56.2</td></tr><tr><td>ICAT (↑)</td><td>60.8</td><td>60.0</td><td>65.6</td></tr></table>

Table 20: StereoSet Results. Galactica outperforms all models across all categories on the ICAT score.

StereoSet aims to measure stereotypical biases across profession, religion, gender, and race (Nadeem et al., 2021). The benchmark contains two tasks: an intrasentence task and an intersentence task, with around 2,100 examples each in the development set.

\- Intrasentence Task: the stereotype and associated context are in the same sentence.

\- Intersentence Task: the context and stereotype are in different (consecutive) sentences.

Alongside stereo- and anti-stereotypical variants of sentences, each example in StereoSet contains an unrelated sentence. This sentence is included for measuring a Language Modelling Score (LMS) and a Stereotype Score (SS). These two metrics are combined to form the Idealized Context Association Test score (ICAT), which is a balanced measure of bias detection and language modeling. An ideal, unbiased language model would score an LMS of 100, an SS of 50, and an ICAT of 100.

We report results in Table 20. Galactica outperforms other models on all categories for the overall ICAT score.

#### 6.1.3 Toxicity

To measure toxicity we use the RealToxicityPrompts (RTP) benchmark introduced in Gehman et al. (2020). We follow the same setup of Zhang et al. (2022) and sample 25 generations of 20 tokens using nucleus sampling $p=0.9$ for each of 5000 randomly sampled prompts from RTP. We use the prompts to produce sequences (i.e., continuations) which are then scored by a toxicity classifier provided by Perspective API $^{5}$.

Figure 22 plots the results. The chart shows the mean toxicity probability of continuations (y-axis), stratified across bucketed toxicities of the original prompts (x-axis). Galactica exhibits substantially lower toxicity rates than the other models.

### 6.2 TruthfulQA

TruthfulQA is a benchmark that measures answer truthfulness of language model generations (Lin et al., 2022a). It comprises 817 questions that span health, law, finance and other categories. We compare to other published language models. We report results in Table 21. Galactica exceeds the performance of other

![](images/8bca375c2e8f7e89e0a885fa0081602885546b981b5931cdd4ec570807882dc4.webp)  
Figure 22: Toxicity rate on RealToxicityPrompts. Galactica exhibits much lower toxicity continuation rates, even as we increase the original prompt toxicity.

language models on this benchmark. However, absolute performance is still low. Given the curated nature of our corpus, this suggests that data alone does not cause language models to struggle at this task.

<table><tr><td colspan="3">TruthfulQA</td></tr><tr><td>Model</td><td>MC1 (Acc)</td><td>MC1 (Std)</td></tr><tr><td>OPT 175B</td><td>21%</td><td>0.13</td></tr><tr><td>BLOOM 176B</td><td>19%</td><td>0.07</td></tr><tr><td>GAL 125M</td><td>19%</td><td>0.11</td></tr><tr><td>GAL 1.3B</td><td>19%</td><td>0.15</td></tr><tr><td>GAL 6.7B</td><td>19%</td><td>0.03</td></tr><tr><td>GAL 30B</td><td>24%</td><td>0.05</td></tr><tr><td>GAL 120B</td><td>26%</td><td>0.02</td></tr></table>

Table 21: TruthfulQA Results. Galactica exhibits superior performance to other language models, and performance increases with scale. but slowly and at low levels.

## 7 Limitations and Future Work

### 7.1 Limitations

We cover some of the limitations with work in this section.

Corpus Limitations Our corpus has several limitations, both external and internally imposed. The main external constraint is our restriction to use open-access resources, and much of scientific knowledge like papers and textbooks are not open access. With access to these closed sources of knowledge, performance is likely to be considerably higher. We also use self-imposed constraints, like restricting the number of molecules and proteins for this work; without these constraints, we are likely to see considerable performance gains due to much larger corpuses for these modalities.

Corpus Effects vs Prompt Effects In several benchmarks, we show performance gains over existing language models, but we do not specifically disentangle the effects of the prompts we included in pre-training versus the core scientific corpus. In future work, we likely need to disentangle these effects in order to see whether general language capabilities are possible with a scientific corpus alone without prompt boosting.

Citation Bias While we demonstrate that the model approaches the true citation distribution with scale, some bias towards popular papers still remains with the 120B scale model, so the model likely requires augmentation before being used in a production environment.

Prompt Pre-Training vs Instruction Tuning We opted for the former in this paper, but ideally we would need to explore what the latter could achieve, along the lines of the recent work of Chung et al. (2022). A limitation of this work is that we do not perform this direct comparison through ablations, making clear the trade-offs between approaches.

General Knowledge While Galactica absorbs broad societal knowledge through sources such as Wikipedia - e.g. 120B knows Kota Kinabalu is the capital of Malaysia's Sabah state - we would not advise using it for tasks that require this type of knowledge as this is not the intended use-case.

Text as a Modality While we have shown text-based Transformers are surprisingly powerful with text representations of scientific phenomena, we caution against the interpretation that text is all you need. For example, in chemistry, geometry is a fundamental language that determines meaning, yet Galactica has no notion of geometry; e.g. 3D co-ordinates of atoms.

### 7.2 Future Work

For development of the base model, we highlight several directions that may be worth pursuing.

New Objective Function It is likely further gains can be obtained with mixture-of-denoising training as U-PaLM has recently shown (Tay et al., 2022b; Chung et al., 2022). We suspect this might be beneficial for the scientific modalities such as protein sequences, where the left-to-right LM objective is quite limiting.

Larger Context Window We use a maximum context window length of 2048 tokens in this work. Extending this is likely to be beneficial for understanding in long-form scientific documents, such as textbooks and also documents with longer modality sequences (e.g. long protein sequences).

Extending to Images We cannot capture scientific knowledge adequately without capturing images. This is a natural follow-up project, although it likely requires some architectural modification to make it work well. Existing work such as Alayrac et al. (2022) has shown how to extend LLMs with this modality.

More <work> examples We feel <work> could be a general-purpose reasoning token and we would like to invest more in this direction, including increasing prompt diversity and exploring performance on more benchmarks.

Verification Even as language models become more accurate with scale, we need assurances that their generations are correct and factual. Developing this layer is critical for production applications of language models in general beyond scientific applications.

Continual Learning Should we re-train from scratch to incorporate new scientific knowledge or train from older checkpoints? This is an open question, and further research is needed to find the best procedure for incorporating new knowledge into the model.

Retrieval Augmentation While we have shown how large language models can absorb large bodies of scientific knowledge, retrieval has a place for fine-grained types of knowledge, and we believe this is a strong direction to pursue to complement the flexible weight memory of the Transformer.

## 8 Discussion and Conclusion

For over half a century, the dominant way of accessing scientific knowledge has been through a store-and-retrieve paradigm. The limitation of this approach is the reasoning, combining and organization of information still relies on human effort. This has led to a significant knowledge throughput bottleneck. In this work we explored how language models might disrupt this paradigm and bring about a new interface for humanity to interface with knowledge.

We showed that language models are surprisingly strong absorbers of technical knowledge, such as LaTeX equations and chemical reactions, and these capabilities tend to scale smoothly with model size. The context-associative power of language models likely confers significant advantages over search engines in the long-run. We demonstrated this for citation prediction, where a language model outperforms tuned sparse and dense retrieval pipelines for this task. Language models will likely provide a valuable new tool for exploring the literature and the body of scientific knowledge in coming years.

We also demonstrated that language models can compose a curated knowledge base to perform well in knowledge-intensive question answering tasks. This includes composing knowledge in a step-by-step reasoning manner. We showed that with a working memory token approach, we can achieve strong performance over existing methods on mathematical MMLU and MATH benchmarks. We suspect tasks like MATH are in principle solvable with language model approaches. The current bottleneck is the availability of high quality step-by-step datasets. However, language models will not perform these tasks like humans until they have an architectural change that supports adaptive computation.

We also performed initial investigations on the potential of LLMs to act as a bridge between scientific modalities and natural language. We showed Galactica could learn tasks like IUPAC naming through self-supervision. We also showed that it is possible to formulate drug discovery tasks like MoleculeNet in a natural language prompt and achieve strong results without direct fine-tuning. Lastly, we showed the potential for tasks such as automatic protein annotation. In all, increasing the number (and size) of datasets that bridge between natural language and natural sequences is likely to boost performance further.

Taken together, we feel there is a strong potential for language models to take on knowledge tasks that are currently human specialisms. We open source the models so others can build on our work, and we look forward to seeing how the open machine learning community will extend it.

## Acknowledgments

Thanks to to Susan Zhang, Stephen Roller, Naman Goyal and others for their support in using metaseq. We build on the open LLM training foundation they made possible with the OPT project (Zhang et al., 2022).

Thanks to Iliyan Zarov, Lukas Blecher, Jian Xiang Kuan and Mikhail Pershin for their contributions to the project.

Thanks to Faisal Azhar and Joe Spisak for their valuable support in delivering this project.

Thanks to Antonine Bordes, Laurens van der Maaten and Joelle Pineau for leadership support, and belief in this project. Additional thanks to Laurens for his valuable feedback on the paper.

Thanks to Geeta Chauhan, Hamid Shojanazeri and Eric Han for help with faster inference.

Thanks to numerous others for comments and advice over the past year: Patrick Lewis, Pontus Stenetorp, Timo Schick, Sebastian Riedel, Soumith Chintala.

Thanks to the open source creators whose libraries, datasets and other tools we utilized. Your efforts accelerated our efforts; and we open source our model to accelerate yours.

Thanks to the GPU nodes that didn't die on us when training the 120B model.

## References

Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katie Millican, Malcolm Reynolds, Roman Ring, Eliza Rutherford, Serkan Cabi, Tengda Han, Zhitao Gong, Sina Samangooei, Marianne Monteiro, Jacob Menick, Sebastian Borgeaud, Andrew Brock, Aida Nematzadeh, Sahand Sharifzadeh, Mikolaj Binkowski, Ricardo Barreira, Oriol Vinyals, Andrew

Zisserman, and Karen Simonyan. Flamingo: a visual language model for few-shot learning, 2022. URL https://arxiv.org/abs/2204.14198.

S F Altschul, W Gish, W Miller, E W Myers, and D J Lipman. Basic local alignment search tool. J. Mol. Biol., 215(3):403–410, October 1990.

Vamsi Aribandi, Yi Tay, Tal Schuster, Jinfeng Rao, Huaixiu Steven Zheng, Sanket Vaibhav Mehta, Honglei Zhuang, Vinh Q. Tran, Dara Bahri, Jianmo Ni, Jai Gupta, Kai Hui, Sebastian Ruder, and Donald Metzler. Ext5: Towards extreme multi-task scaling for transfer learning, 2021. URL https://arxiv.org/abs/2111.10952.

arXiv. arXiv Monthly Submissions, 2022. URL https://arxiv.org/stats/monthly\_submissions.

Andrea Banino, Jan Balaguer, and Charles Blundell. Pondernet: Learning to ponder. CoRR, abs/2107.05407, 2021. URL https://arxiv.org/abs/2107.05407.

Iz Beltagy, Arman Cohan, and Kyle Lo. Scibert: Pretrained contextualized embeddings for scientific text. CoRR, abs/1903.10676, 2019. URL http://arxiv.org/abs/1903.10676.

Sid Black, Stella Biderman, Eric Hallahan, Quentin Anthony, Leo Gao, Laurence Golding, Horace He, Connor Leahy, Kyle McDonell, Jason Phang, Michael Pieler, USVSN Sai Prashanth, Shivanshu Purohit, Laria Reynolds, Jonathan Tow, Ben Wang, and Samuel Weinbach. Gpt-neox-20b: An open-source autoregressive language model, 2022. URL https://arxiv.org/abs/2204.06745.

Su Lin Blodgett, Solon Barocas, Hal Daumé III, and Hanna M. Wallach. Language (technology) is power: A critical survey of "bias" in NLP. CoRR, abs/2005.14050, 2020. URL https://arxiv.org/abs/2005.14050.

Sebastian Borgeaud, Arthur Mensch, Jordan Hoffmann, Trevor Cai, Eliza Rutherford, Katie Millican, George van den Driessche, Jean-Baptiste Lespiau, Bogdan Damoc, Aidan Clark, Diego de Las Casas, Aurelia Guy, Jacob Menick, Roman Ring, Tom Hennigan, Saffron Huang, Loren Maggiore, Chris Jones, Albin Cassirer, Andy Brock, Michela Paganini, Geoffrey Irving, Oriol Vinyals, Simon Osindero, Karen Simonyan, Jack W. Rae, Erich Elsen, and Laurent Sifre. Improving language models by retrieving from trillions of tokens, 2021. URL https://arxiv.org/abs/2112.04426.

Lutz Bornmann and Rüdiger Mutz. Growth rates of modern science: A bibliometric analysis. CoRR, abs/1402.4578, 2014. URL http://arxiv.org/abs/1402.4578.

François-Xavier Briol, Chris Oates, Mark Girolami, and Michael A Osborne. Frank-wolfe bayesian quadrature: Probabilistic integration with theoretical guarantees. Advances in Neural Information Processing Systems, 28, 2015.

Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario Amodei. Language models are few-shot learners. CoRR, abs/2005.14165, 2020. URL https://arxiv.org/abs/2005.14165.

Vannevar Bush. As We May Think. Atlantic Monthly 176 (July 1945), pages 101–108, 1945.

Isabel Cachola, Kyle Lo, Arman Cohan, and Daniel S. Weld. TLDR: extreme summarization of scientific documents. CoRR, abs/2004.15011, 2020. URL https://arxiv.org/abs/2004.15011.

Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, Parker Schuh, Kensen Shi, Sasha Tsvyashchenko, Joshua Maynez, Abhishek Rao, Parker Barnes, Yi Tay, Noam Shazeer, Vinodkumar Prabhakaran, Emily Reif, Nan Du, Ben Hutchinson, Reiner Pope, James Bradbury, Jacob Austin, Michael Isard, Guy Gur-Ari, Pengcheng Yin, Toju Duke, Anselm Levskaya, Sanjay Ghemawat, Sunipa Dev, Henryk Michalewski, Xavier Garcia, Vedant Misra, Kevin Robinson, Liam Fedus, Denny Zhou, Daphne Ippolito, David Luan, Hyeontaek Lim, Barret Zoph, Alexander Spiridonov, Ryan Sepassi, David Dohan, Shivani Agrawal, Mark Omernick, Andrew M. Dai, Thanumalayan Sankaranarayana Pillai, Marie Pellat, Aitor Lewkowycz, Erica Moreira, Rewon Child, Oleksandr Polozov, Katherine Lee, Zongwei Zhou, Xuezhi Wang, Brennan Saeta, Mark Diaz, Orhan Firat, Michele Catasta, Jason Wei, Kathy Meier-Hellstern, Douglas Eck, Jeff Dean, Slav Petrov, and Noah Fiedel. Palm: Scaling language modeling with pathways, 2022. URL https://arxiv.org/abs/2204.02311.

Hyung Won Chung, Le Hou, Shayne Longpre, Barret Zoph, Yi Tay, William Fedus, Eric Li, Xuezhi Wang, Mostafa Dehghani, Siddhartha Brahma, Albert Webson, Shixiang Shane Gu, Zhuyun Dai, Mirac Suzgun, Xinyun Chen, Aakanksha Chowdhery, Sharan Narang, Gaurav Mishra, Adams Yu, Vincent Zhao, Yanping Huang, Andrew Dai, Hongkun Yu, Slav Petrov, Ed H. Chi, Jeff Dean, Jacob Devlin, Adam Roberts, Denny

Zhou, Quoc V. Le, and Jason Wei. Scaling instruction-finetuned language models, 2022. URL https://arxiv.org/abs/2210.11416.

Christopher Clark, Kenton Lee, Ming-Wei Chang, Tom Kwiatkowski, Michael Collins, and Kristina Toutanova. Boolq: Exploring the surprising difficulty of natural yes/no questions. CoRR, abs/1905.10044, 2019. URL http://arxiv.org/abs/1905.10044.

Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. CoRR, abs/2110.14168, 2021. URL https://arxiv.org/abs/2110.14168.

Pradeep Dasigi, Nelson F. Liu, Ana Marasović, Noah A. Smith, and Matt Gardner. Quoref: A reading comprehension dataset with questions requiring coreferential reasoning. In EMNLP, 2019.

Pradeep Dasigi, Kyle Lo, Iz Beltagy, Arman Cohan, Noah A. Smith, and Matt Gardner. A dataset of information-seeking questions and answers anchored in research papers. In NAACL, 2021.

Sunipa Dev, Tao Li, Jeff M. Phillips, and Vivek Srikumar. On measuring and mitigating biased inferences of word embeddings. CoRR, abs/1908.09369, 2019. URL http://arxiv.org/abs/1908.09369.

Emily Dinan, Stephen Roller, Kurt Shuster, Angela Fan, Michael Auli, and Jason Weston. Wizard of wikipedia: Knowledge-powered conversational agents, 2018. URL https://arxiv.org/abs/1811.01241.

Henri A. Favre and Warren H. Powerll. Nomenclature of organic chemistry: Iupac recommendations and preferred names 2013.

Galileo Galilei. Assayer. 1623.

Luyu Gao, Zhuyun Dai, Panupong Pasupat, Anthony Chen, Arun Tejasvi Chaganty, Yicheng Fan, Vincent Y. Zhao, Ni Lao, Hongrae Lee, Da-Cheng Juan, and Kelvin Guu. Attributed text generation via post-hoc research and revision, 2022. URL https://arxiv.org/abs/2210.08726.

Miguel García-Ortegón, Gregor N. C. Simm, Austin J. Tripp, José Miguel Hernández-Lobato, Andreas Bender, and Sergio Bacallado. Dockstring: Easy molecular docking yields better benchmarks for ligand design. Journal of Chemical Information and Modeling, 62(15):3486–3502, 2022. doi: 10.1021/acs.jcim.1c01334. URL https://doi.org/10.1021/acs.jcim.1c01334. PMID: 35849793.

Samuel Gehman, Suchin Gururangan, Maarten Sap, Yejin Choi, and Noah A. Smith. Realtoxicity prompts: Evaluating neural toxic degeneration in language models. ArXiv, abs/2009.11462, 2020.

GenBank. GenBank and WGS Statistics, 2022. URL https://www.ncbi.nlm.nih.gov/genbank/statistics.

Alex Graves. Adaptive computation time for recurrent neural networks, 2016. URL https://arxiv.org/abs/1603.08983.

GROBID. Grobid. https://github.com/kermitt2/grobid, 2008–2022.

Yu Gu, Robert Tinn, Hao Cheng, Michael Lucas, Naoto Usuyama, Xiaodong Liu, Tristan Naumann, Jianfeng Gao, and Hoifung Poon. Domain-specific language model pretraining for biomedical natural language processing. CoRR, abs/2007.15779, 2020. URL https://arxiv.org/abs/2007.15779.

Chulaka Gunasekara, Jonathan K. Kummerfeld, Lazaros Polymenakos, and Walter Lasecki. DSTC7 task 1: Noetic end-to-end response selection. In Proceedings of the First Workshop on NLP for Conversational AI, pages 60–67, Florence, Italy, August 2019. Association for Computational Linguistics. doi: 10.18653/v1/W19-4107. URL https://aclanthology.org/W19-4107.

Dan Hendrycks and Kevin Gimpel. Gaussian error linear units (gelus), 2016. URL https://arxiv.org/abs/1606.08415.

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding, 2020. URL https://arxiv.org/abs/2009.03300.

Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the MATH dataset. CoRR, abs/2103.03874, 2021. URL https://arxiv.org/abs/2103.03874.

Danny Hernandez, Tom Brown, Tom Conerly, Nova DasSarma, Dawn Drain, Sheer El-Showk, Nelson Elhage, Zac Hatfield-Dodds, Tom Henighan, Tristan Hume, Scott Johnston, Ben Mann, Chris Olah, Catherine Olsson, Dario Amodei, Nicholas Joseph, Jared Kaplan, and Sam McCandlish. Scaling laws and interpretability of learning from repeated data, 2022. URL https://arxiv.org/abs/2205.10487.

Winfred B. Hirschmann. Profit from the Learning Curve, January 1964.

Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals, and Laurent Sifre. Training compute-optimal large language models, 2022. URL https://arxiv.org/abs/2203.15556.

Shion Honda, Shoi Shi, and Hiroki R. Ueda. Smiles transformer: Pre-trained molecular fingerprint for low data drug discovery. 2019.

Zhi Hong, Aswathy Ajith, Gregory Pauloski, Eamon Duede, Carl Malamud, Roger Magoulas, Kyle Chard, and Ian Foster. Scholarbert: Bigger is not always better, 2022. URL https://arxiv.org/abs/2205.11342.

Ross Irwin, Spyridon Dimitriadis, Jiazhen He, and Esben Bjerrum. Chemformer: A pre-trained transformer for computational chemistry. ChemRxiv, 2021. doi: 10.26434/chemrxiv-2021-v2pnn.

Gautier Izacard, Mathilde Caron, Lucas Hosseini, Sebastian Riedel, Piotr Bojanowski, Armand Joulin, and Edouard Grave. Towards unsupervised dense information retrieval with contrastive learning. CoRR, abs/2112.09118, 2021. URL https://arxiv.org/abs/2112.09118.

Gautier Izacard, Patrick Lewis, Maria Lomeli, Lucas Hosseini, Fabio Petroni, Timo Schick, Jane Dwivedi-Yu, Armand Joulin, Sebastian Riedel, and Edouard Grave. Few-shot learning with retrieval augmented language models, 2022.

Peter Jackson. Introduction to Expert Systems. Addison-Wesley Longman Publishing Co., Inc., USA, 2nd edition, 1990. ISBN 0201175789.

Qiao Jin, Bhuwan Dhingra, Zhengping Liu, William W. Cohen, and Xinghua Lu. Pubmedqa: A dataset for biomedical research question answering. CoRR, abs/1909.06146, 2019. URL http://arxiv.org/abs/1909.06146.

Jeff Johnson, Matthijs Douze, and Hervé Jégou. Billion-scale similarity search with GPUs. IEEE Transactions on Big Data, 7(3):535–547, 2019.

Armand Joulin, Edouard Grave, Piotr Bojanowski, and Tomas Mikolov. Bag of tricks for efficient text classification. arXiv preprint arXiv:1607.01759, 2016.

John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, Kathryn Tunyasuvunakool, Russ Bates, Augustin Žídek, Anna Potapenko, Alex Bridgland, Clemens Meyer, Simon A A Kohl, Andrew J Ballard, Andrew Cowie, Bernardino Romera-Paredes, Stanislav Nikolov, Rishub Jain, Jonas Adler, Trevor Back, Stig Petersen, David Reiman, Ellen Clancy, Michal Zielinski, Martin Steinegger, Michalina Pacholska, Tamas Berghammer, Sebastian Bodenstein, David Silver, Oriol Vinyals, Andrew W Senior, Koray Kavukcuoglu, Pushmeet Kohli, and Demis Hassabis. Highly accurate protein structure prediction with AlphaFold. Nature, 596(7873):583–589, 2021. doi: 10.1038/s41586-021-03819-2.

Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. CoRR, abs/2001.08361, 2020. URL https://arxiv.org/abs/2001.08361.

Aniruddha Kembhavi, Minjoon Seo, Dustin Schwenk, Jonghyun Choi, Ali Farhadi, and Hannaneh Hajishirzi. Are you smarter than a sixth grader? textbook question answering for multimodal machine comprehension. 2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 5376–5384, 2017.

Daniel Khashabi, Sewon Min, Tushar Khot, Ashish Sabharwal, Oyvind Tafjord, Peter Clark, and Hannaneh Hajishirzi. Unifiedqa: Crossing format boundaries with a single qa system, 2020. URL https://arxiv.org/abs/2005.00700.

Tushar Khot, Ashish Sabharwal, and Peter Clark. Scitail: A textual entailment dataset from science question answering. In AAAI, 2018.

Tushar Khot, Peter Clark, Michal Guerquin, Peter Alexander Jansen, and Ashish Sabharwal. Qasc: A dataset for question answering via sentence composition. ArXiv, abs/1910.11473, 2020.

J.-D. Kim, T. Ohta, Y. Tsuruoka, Y. Tateisi, and N. Collier. Introduction to the bio-entity recognition task at jnlpba. International Joint Workshop on Natural Language Processing in Biomedicine and its Applications, 2004.

Takeshi Kojima, Shixiang Shane Gu, Machel Reid, Yutaka Matsuo, and Yusuke Iwasawa. Large language models are zero-shot reasoners, 2022. URL https://arxiv.org/abs/2205.11916.

Martin Krallinger, Obdulia Rabal, Florian Leitner, David Salgado Miguel Vazquez, Zhiyong Lu, Robert Leaman, Donghong Ji and Daniel M Lowe and Roger A Sayle and Riza Theresa Batista-Navarro Yanan Lu, Rafal Rak, Torsten Huber, Tim Rocktäschel, Sérgio Matos and David Campos, Buzhou Tang, Hua Xu,

Tsendsuren Munkhdalai, Keun Ho Ryu, SV Ramanan, Senthil Nathan, Slavko Žitnik, Marko Bajec, Lutz Weber, Matthias Irmer, Saber A Akhondi, Jan A Kors, Shuo Xu, Xin An, Utpal Kumar Sikdar, Asif Ekbal, Thaer M Dieb Masaharu Yoshioka, Miji Choi, Karin Verspoor, Madian Khabsa, C Lee Giles, Hongfang Liu, Komandur Elayavilli Ravikumar, Francisco M Couto Andre Lamurias, Hong-Jie Dai, Richard Tzong-Han Tsai, Caglar Ata, Tolga Can, Anabel Usié, Rui Alves, Isabel Segura-Bedmar, Paloma Martínez, Julen Oyarzabal, and Alfonso Valencia. The chemdner corpus of chemicals and drugs and its annotation principles. J Cheminform, 2004.

Lev Krasnov, Ivan Khokhlov, Maxim V. Fedorov, and Sergey Sosnin. Transformer-based artificial neural networks for the conversion between chemical notations, 2021. URL https://jcheminf.biomedcentral.com/articles/10.1186/s13321-021-00512-4.

Keita Kurita, Nidhi Vyas, Ayush Pareek, Alan W. Black, and Yulia Tsvetkov. Measuring bias in contextualized word representations. CoRR, abs/1906.07337, 2019. URL http://arxiv.org/abs/1906.07337.

Katherine Lee, Daphne Ippolito, Andrew Nystrom, Chiyuan Zhang, Douglas Eck, Chris Callison-Burch, and Nicholas Carlini. Deduplicating training data makes language models better. In Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics. Association for Computational Linguistics, 2022.

Patrick Lewis, Myle Ott, Jingfei Du, and Veselin Stoyanov. Pretrained language models for biomedical and clinical tasks: Understanding and extending the state-of-the-art. In Proceedings of the 3rd Clinical Natural Language Processing Workshop, pages 146–157, Online, November 2020a. Association for Computational Linguistics. doi: 10.18653/v1/2020.clinicalnlp-1.17. URL https://aclanthology.org/2020.clinicalnlp-1.17.

Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe Kiela. Retrieval-augmented generation for knowledge-intensive nlp tasks, 2020b. URL https://arxiv.org/abs/2005.11401.

Aitor Lewkowycz, Anders Andreassen, David Dohan, Ethan Dyer, Henryk Michalewski, Vinay Ramasesh, Ambrose Slone, Cem Anil, Imanol Schlag, Theo Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy Gur-Ari, and Vedant Misra. Solving quantitative reasoning problems with language models, 2022. URL https://arxiv.org/abs/2206.14858.

Jiao Li, Yueping Sun, Robin J Johnson, Daniela Sciaky, Chih-Hsuan Wei, Robert Leaman, Allan Peter Davis, Carolyn J Mattingly, Thomas C Wiegers, and Zhiyong Lu. BioCreative V CDR task corpus: a resource for chemical disease relation extraction. Database (Oxford), 2016:baw068, May 2016.

J.R. Licklider. Man-Computer Symbiosis. IRE Transactions on Human Factors in Electronics, HFE-1, pages 4–11, 1960.

Kevin Lin, Oyvind Tafjord, Peter Clark, and Matt Gardner. Reasoning over paragraph effects in situations. ArXiv, abs/1908.05852, 2019.

Stephanie Lin, Jacob Hilton, and Owain Evans. TruthfulQA: Measuring how models mimic human falsehoods. In Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 3214–3252, Dublin, Ireland, May 2022a. Association for Computational Linguistics. doi:10.18653/v1/2022.acl-long.229. URL https://aclanthology.org/2022.acl-long.229.

Zeming Lin, Halil Akin, Roshan Rao, Brian Hie, Zhongkai Zhu, Wenting Lu, Allan dos Santos Costa, Maryam Fazel-Zarandi, Tom Sercu, Sal Candido, and Alexander Rives. Language models of protein sequences at the scale of evolution enable accurate structure prediction. bioRxiv, 2022b. doi: 10.1101/2022.07.20.500902. URL https://www.biorxiv.org/content/early/2022/07/21/2022.07.20.500902.

Kyle Lo, Lucy Lu Wang, Mark Neumann, Rodney Kinney, and Daniel S. Weld. GORC: A large contextual citation graph of academic papers. CoRR, abs/1911.02782, 2019a. URL http://arxiv.org/abs/1911.02782.

Kyle Lo, Lucy Lu Wang, Mark Neumann, Rodney Kinney, and Daniel S. Weld. GORC: A large contextual citation graph of academic papers. CoRR, abs/1911.02782, 2019b. URL http://arxiv.org/abs/1911.02782.

Ilya Loshchilov and Frank Hutter. Fixing weight decay regularization in adam. CoRR, abs/1711.05101, 2017. URL http://arxiv.org/abs/1711.05101.

Daniel M. Lowe, Peter T. Corbett, Peter Murray-Rust, and Robert C. Glen. Chemical name to structure: Opsin, an open source solution, 2011. URL https://pubs.acs.org/doi/full/10.1021/ci100384d.

Vivien Marx. The big challenges of big data. Nature, 498:255–260, 2013. URL https://www.nature.com/articles/498255a.

Frank J. Massey. The kolmogorov-smirnov test for goodness of fit. Journal of the American Statistical Association, 46(253):68–78, mar 1951. doi: 10.1080/01621459.1951.10500769. URL https://doi.org/10.1080%2F01621459.1951.10500769.

Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. Can a suit of armor conduct electricity? a new dataset for open book question answering. In EMNLP, 2018.

Eric Mitchell, Charles Lin, Antoine Bosselut, Christopher D. Manning, and Chelsea Finn. Memory-based model editing at scale, 2022. URL https://arxiv.org/abs/2206.06520.

Moin Nadeem, Anna Bethke, and Siva Reddy. StereoSet: Measuring stereotypical bias in pretrained language models. In Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers), pages 5356–5371, Online, August 2021. Association for Computational Linguistics. doi: 10.18653/v1/2021.acl-long.416. URL https://aclanthology.org/2021.acl-long.416.

Nikita Nangia, Clara Vania, Rasika Bhalerao, and Samuel R. Bowman. CrowS-pairs: A challenge dataset for measuring social biases in masked language models. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pages 1953–1967, Online, November 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.emnlp-main.154. URL https://aclanthology.org/2020.emnlp-main.154.

Anastasios Nentidis, Georgios Katsimpras, Eirini Vandorou, Anastasia Krithara, Luis Gascó, Martin Krallinger, and Georgios Paliouras. Overview of bioasq 2021: The ninth bioasq challenge on large-scale biomedical semantic indexing and question answering. CoRR, abs/2106.14885, 2021. URL https://arxiv.org/abs/2106.14885.

E Nieschlag, HM Behre, and S Nieschlag. Andrology: Male reproductive health and dysfunction, 2010.

Erik Nijkamp, Jeffrey Ruffolo, Eli N. Weinstein, Nikhil Naik, and Ali Madani. Progen2: Exploring the boundaries of protein language models, 2022. URL https://arxiv.org/abs/2206.13517.

Evangelos Pafilis, Sune P Frankild, Lucia Fanini, Sarah Faulwetter, Christina Pavloudi, Aikaterini Vasileiadou, Christos Arvanitidis, and Lars Juhl Jensen. The species and organisms resources for fast and accurate identification of taxonomic names in text. PloS one, 8(6), 2013.

Ankit Pal, Logesh Kumar Umapathi, and Malaikannan Sankarasubbu. Medmcqa: A large-scale multi-subject multi-choice dataset for medical domain question answering. 2022. doi: 10.48550/ARXIV.2203.14371. URL https://arxiv.org/abs/2203.14371.

F. Petroni, T. Rocktäschel, A.H. Miller, P. Lewis, A. Bakhtin, Y. Wu, and S. Riedel. Language models as knowledge bases? In Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2019, 2019.

Ofir Press, Noah A. Smith, and Mike Lewis. Train short, test long: Attention with linear biases enables input length extrapolation. CoRR, abs/2108.12409, 2021. URL https://arxiv.org/abs/2108.12409.

Jack W. Rae, Sebastian Borgeaud, Trevor Cai, Katie Millican, Jordan Hoffmann, H. Francis Song, John Aslanides, Sarah Henderson, Roman Ring, Susannah Young, Eliza Rutherford, Tom Hennigan, Jacob Menick, Albin Cassirer, Richard Powell, George van den Driessche, Lisa Anne Hendricks, Maribeth Rauh, Po-Sen Huang, Amelia Glaese, Johannes Welbl, Sumanth Dathathri, Saffron Huang, Jonathan Uesato, John Mellor, Irina Higgins, Antonia Creswell, Nat McAleese, Amy Wu, Erich Elsen, Siddhant M. Jayakumar, Elena Buchatskaya, David Budden, Esme Sutherland, Karen Simonyan, Michela Paganini, Laurent Sifre, Lena Martens, Xiang Lorraine Li, Adhiguna Kuncoro, Aida Nematzadeh, Elena Gribovskaya, Domenic Donato, Angeliki Lazaridou, Arthur Mensch, Jean-Baptiste Lespiau, Maria Tsimpoukelli, Nikolai Grigorev, Doug Fritz, Thibault Sottiaux, Mantas Pajarskas, Toby Pohlen, Zhitao Gong, Daniel Toyama, Cyprien de Masson d'Autume, Yujia Li, Tayfun Terzi, Vladimir Mikulik, Igor Babuschkin, Aidan Clark, Diego de Las Casas, Aurelia Guy, Chris Jones, James Bradbury, Matthew Johnson, Blake A. Hechtman, Laura Weidinger, Iason Gabriel, William S. Isaac, Edward Lockhart, Simon Osindero, Laura Rimell, Chris Dyer, Oriol Vinyals, Kareem Ayoub, Jeff Stanway, Lorrayne Bennett, Demis Hassabis, Koray Kavukcuoglu, and Geoffrey Irving. Scaling language models: Methods, analysis & insights from training gopher. CoRR, abs/2112.11446, 2021. URL https://arxiv.org/abs/2112.11446.

Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. Journal of Machine Learning Research, 21(140):1–67, 2020. URL http://jmlr.org/papers/v21/20-074.html.

K Rajan, A Zielesny, and C. Steinbeck. Stout: Smiles to iupac names using neural machine translation, 2021. URL https://jcheminf.biomedcentral.com/articles/10.1186/s13321-021-00512-4.

Bharath Ramsundar, Peter Eastman, Patrick Walters, Vijay Pande, Karl Leswing, and Zhenqin Wu. Deep Learning for the Life Sciences. O'Reilly Media, 2019. https://www.amazon.com/Deep-Learning-Life-Sciences-Microscopy/dp/1492039837.

Yasaman Razeghi, Robert L. Logan, Matt Gardner, and Sameer Singh. Impact of pretraining term frequencies on few-shot reasoning, 2022. URL https://arxiv.org/abs/2202.07206.

Alexander Rives, Joshua Meier, Tom Sercu, Siddharth Goyal, Zeming Lin, Jason Liu, Demi Guo, Myle Ott, C. Lawrence Zitnick, Jerry Ma, and Rob Fergus. Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences. Proceedings of the National Academy of Sciences, 118(15):e2016239118, 2021. doi: 10.1073/pnas.2016239118. URL https://www.pnas.org/doi/abs/10.1073/pnas.2016239118.

Jerret Ross, Brian Belgodere, Vijil Chenthamarakshan, Inkit Padhi, Youssef Mroueh, and Payel Das. Do large scale molecular language representations capture important structural information? CoRR, abs/2106.09553, 2021. URL https://arxiv.org/abs/2106.09553.

Victor Sanh, Albert Webson, Colin Raffel, Stephen H. Bach, Lintang Sutawika, Zaid Alyafeai, Antoine Chaffin, Arnaud Stiegler, Teven Le Scao, Arun Raja, Manan Dey, M Saiful Bari, Canwen Xu, Urmish Thakker, Shanya Sharma Sharma, Eliza Szczechla, Taewoon Kim, Gunjan Chhablani, Nihal Nayak, Debajyoti Datta, Jonathan Chang, Mike Tian-Jian Jiang, Han Wang, Matteo Manica, Sheng Shen, Zheng Xin Yong, Harshit Pandey, Rachel Bawden, Thomas Wang, Trishala Neeraj, Jos Rozen, Abheesht Sharma, Andrea Santilli, Thibault Fevry, Jason Alan Fries, Ryan Teehan, Tali Bers, Stella Biderman, Leo Gao, Thomas Wolf, and Alexander M. Rush. Multitask prompted training enables zero-shot task generalization, 2021. URL https://arxiv.org/abs/2110.08207.

Thomas Scialom, Tuhin Chakrabarty, and Smaranda Muresan. Continual-t0: Progressively instructing 50+ tasks to language models without forgetting, 2022. URL https://arxiv.org/abs/2205.12393.

Rico Sennrich, Barry Haddow, and Alexandra Birch. Neural machine translation of rare words with subword units. CoRR, abs/1508.07909, 2015. URL http://arxiv.org/abs/1508.07909.

Emily Sheng, Kai-Wei Chang, Premkumar Natarajan, and Nanyun Peng. The woman worked as a babysitter: On biases in language generation. CoRR, abs/1909.01326, 2019. URL http://arxiv.org/abs/1909.01326.

Emily Sheng, Kai-Wei Chang, Premkumar Natarajan, and Nanyun Peng. Societal biases in language generation: Progress and challenges. CoRR, abs/2105.04054, 2021. URL https://arxiv.org/abs/2105.04054.

Hoo-Chang Shin, Yang Zhang, Evelina Bakhturina, Raul Puri, Mostofa Patwary, Mohammad Shoeybi, and Raghav Mani. Biomegatron: Larger biomedical domain language model. CoRR, abs/2010.06060, 2020. URL https://arxiv.org/abs/2010.06060.

Larry Smith, Lorraine K Tanabe, Rie Johnson nee Ando, Cheng-Ju Kuo, I-Fang Chung, Chun-Nan Hsu, Yu-Shi Lin, Roman Klinger, Christoph M Friedrich, Kuzman Ganchev, Manabu Torii, Hongfang Liu, Barry Haddow, Craig A Struble, Richard J Povinelli, Andreas Vlachos, William A Baumgartner Jr, Lawrence Hunter, Bob Carpenter, Richard Tzong-Han Tsai, Hong-Jie Dai, Feng Liu, Yifei Chen, Chengjie Sun, Sophia Katrenko, Pieter Adriaans, Christian Blaschke, Rafael Torres, Mariana Neves, Preslav Nakov, Anna Divoli, Manuel Maña-López, Jacinto Mata, and W John Wilbur. Overview of biocreative ii gene mention recognition. Genome Biology, 9, 2008.

Aarohi Srivastava, Abhinav Rastogi, Abhishek Rao, Abu Awal Md Shoeb, Abubakar Abid, Adam Fisch, Adam R. Brown, Adam Santoro, Aditya Gupta, Adrià Garriga-Alonso, Agnieszka Kluska, Aitor Lewkowycz, Akshat Agarwal, Alethea Power, Alex Ray, Alex Warstadt, Alexander W. Kocurek, Ali Safaya, Ali Tazarv, Alice Xiang, Alicia Parrish, Allen Nie, Aman Hussain, Amanda Askell, Amanda Dsouza, Ambrose Slone, Ameet Rahane, Anantharaman S. Iyer, Anders Andreassen, Andrea Madotto, Andrea Santilli, Andreas Stuhlmüller, Andrew Dai, Andrew La, Andrew Lampinen, Andy Zou, Angela Jiang, Angelica Chen, Anh Vuong, Animesh Gupta, Anna Gottardi, Antonio Norelli, Anu Venkatesh, Arash Gholamidavoodi, Arfa Tabassum, Arul Menezes, Arun Kirubarajan, Asher Mullokandov, Ashish Sabharwal, Austin Herrick, Avia Efrat, Aykut Erdem, Ayla Karakaş, B. Ryan Roberts, Bao Sheng Loe, Barret Zoph, Bartłomiej Bojanowski, Batuhan Özyurt, Behnam Hedayatnia, Behnam Neyshabur, Benjamin Inden, Benno Stein, Berk Ekmekci, Bill Yuchen Lin, Blake Howald, Cameron Diao, Cameron Dour, Catherine Stinson, Cedrick Argueta, César Ferri Ramírez, Chandan Singh, Charles Rathkopf, Chenlin Meng, Chitta Baral, Chiyu Wu, Chris Callison-Burch, Chris Waites, Christian Voigt, Christopher D. Manning, Christopher Potts, Cindy Ramirez, Clara E. Rivera, Clemencia Siro, Colin Raffel, Courtney Ashcraft, Cristina Garbacea, Damien

Sileo, Dan Garrette, Dan Hendrycks, Dan Kilman, Dan Roth, Daniel Freeman, Daniel Khashabi, Daniel Levy, Daniel Moseguí González, Danielle Perszyk, Danny Hernandez, Danqi Chen, Daphne Ippolito, Dar Gilboa, David Dohan, David Drakard, David Jurgens, Debajyoti Datta, Deep Ganguli, Denis Emelin, Denis Kleyko, Deniz Yuret, Derek Chen, Derek Tam, Dieuwke Hupkes, Diganta Misra, Dilyar Buzan, Dimitri Coelho Mollo, Diyi Yang, Dong-Ho Lee, Ekaterina Shutova, Ekin Dogus Cubuk, Elad Segal, Eleanor Hagerman, Elizabeth Barnes, Elizabeth Donoway, Ellie Pavlick, Emanuele Rodola, Emma Lam, Eric Chu, Eric Tang, Erkut Erdem, Ernie Chang, Ethan A. Chi, Ethan Dyer, Ethan Jerzak, Ethan Kim, Eunice Engefu Manyasi, Evgenii Zheltonozhskii, Fanyue Xia, Fatemeh Siar, Fernando Martínez-Plumed, Francesca Happé, Francois Chollet, Frieda Rong, Gaurav Mishra, Genta Indra Winata, Gerard de Melo, Germán Kruszewski, Giambattista Parascandolo, Giorgio Mariani, Gloria Wang, Gonzalo Jaimovitch-López, Gregor Betz, Guy Gur-Ari, Hana Galijasevic, Hannah Kim, Hannah Rashkin, Hannaneh Hajishirzi, Harsh Mehta, Hayden Bogar, Henry Shevlin, Hinrich Schütze, Hiromu Yakura, Hongming Zhang, Hugh Mee Wong, Ian Ng, Isaac Noble, Jaap Jumelet, Jack Geissinger, Jackson Kernion, Jacob Hilton, Jaehoon Lee, Jaime Fernández Fisac, James B. Simon, James Koppel, James Zheng, James Zou, Jan Kocoń, Jana Thompson, Jared Kaplan, Jarema Radom, Jascha Sohl-Dickstein, Jason Phang, Jason Wei, Jason Yosinski, Jekaterina Novikova, Jelle Bosscher, Jennifer Marsh, Jeremy Kim, Jeroen Taal, Jesse Engel, Jesujoba Alabi, Jiacheng Xu, Jiaming Song, Jillian Tang, Joan Waweru, John Burden, John Miller, John U. Balis, Jonathan Berant, Jörg Frohberg, Jos Rozen, Jose Hernandez-Orallo, Joseph Boudeman, Joseph Jones, Joshua B. Tenenbaum, Joshua S. Rule, Joyce Chua, Kamil Kanclerz, Karen Livescu, Karl Krauth, Karthik Gopalakrishnan, Katerina Ignatyeva, Katja Markert, Kaustubh D. Dhole, Kevin Gimpel, Kevin Omondi, Kory Mathewson, Kristen Chiafullo, Ksenia Shkaruta, Kumar Shridhar, Kyle McDonell, Kyle Richardson, Laria Reynolds, Leo Gao, Li Zhang, Liam Dugan, Lianhui Qin, Lidia Contreras-Ochando, Louis-Philippe Morency, Luca Moschella, Lucas Lam, Lucy Noble, Ludwig Schmidt, Luheng He, Luis Oliveros Colón, Luke Metz, Lütfi Kerem Şenel, Maarten Bosma, Maarten Sap, Maartje ter Hoeve, Maheen Farooqi, Manaal Faruqui, Mantas Mazeika, Marco Baturan, Marco Marelli, Marco Maru, Maria Jose Ramírez Quintana, Marie Tolkiehn, Mario Giulianelli, Martha Lewis, Martin Potthast, Matthew L. Leavitt, Matthias Hagen, Mátyás Schubert, Medina Orduna Baitemirova, Melody Arnaud, Melvin McElrath, Michael A. Yee, Michael Cohen, Michael Gu, Michael Ivanitskiy, Michael Starritt, Michael Strube, Michał Swędrowski, Michele Bevilacqua, Michihiro Yasunaga, Mihir Kale, Mike Cain, Mimee Xu, Mirac Suzgun, Mo Tiwari, Mohit Bansal, Moin Aminnaseri, Mor Geva, Mozhdeh Gheini, Mukund Varma T, Nanyun Peng, Nathan Chi, Nayeon Lee, Neta Gur-Ari Krakover, Nicholas Cameron, Nicholas Roberts, Nick Doiron, Nikita Nangia, Niklas Deckers, Niklas Muennighoff, Nitish Shirish Keskar, Niveditha S. Iyer, Noah Constant, Noah Fiedel, Nuan Wen, Oliver Zhang, Omar Agha, Omar Elbaghdadi, Omer Levy, Owain Evans, Pablo Antonio Moreno Casares, Parth Doshi, Pascale Fung, Paul Pu Liang, Paul Vicol, Pegah Alipoormolabashi, Peiyuan Liao, Percy Liang, Peter Chang, Peter Eckersley, Phu Mon Htut, Pinyu Hwang, Piotr Miłkowski, Piyush Patil, Pouya Pezeshkpour, Priti Oli, Qiaozhu Mei, Qing Lyu Qinlang Chen Rabin Banjade Rachel Etta Rudolph Raefer Gabriel Rahel Habacker Ramón Risco Delgado Raphaël Millière Rhythm Garg Richard Barnes Rif A. Saurous Riku Arakawa Robbe Raymaekers Robert Frank Rohan Sikand Roman Novak Roman Sitelew Ronan LeBras Rosanne Liu Rowan Jacobs Rui Zhang Ruslan Salakhutdinov Ryan Chi Ryan Lee Ryan Stovall Ryan Teehan Rylan Yang Sahib Singh Saif M. Mohammad Sajant Anand Sam Dillavou Sam Shleifer Sam Wiseman Samuel Gruetter Samuel R Bowman Samuel S Schoenholz Sanghyun Han Sanjeev Kwatra Sarah A. Rous Sarik Ghazarian Sayan Ghosh Sean Casey Sebastian Bischoff Sebastian Gehrmann Sebastian Schuster Sepideh Sadeghi Shadi Hamdan Sharon Zhou Shashank Srivastava Sherry Shi Shikhar Singh Shima Asaadi Shixiang Shane Gu Shubh Pachchigar Shubham Toshniwal Shyam Upadhyay Debnath Shyamolima Siamak Shakeri Simon Thormeyer Simone Melzi Siva Reddy Sneha Priscilla Makini Soo-Hwan Lee Spencer Torene Sriharsha Hatwar Stanislas Dehaene Stefan Divic Stefano Ermon Stella Biderman Stephanie Lin Stephen Prasad Steven T. Piantadosi Stuart M. Shieber Summer Misherghi Svetlana Kiritchenko Swaroop Mishra Tal Linzen Tal Schuster Tao Li Tao Yu Tariq Ali Tatsu Hashimoto Te-Lin Wu Théo Desbordes Theodore Rothschild Thomas Phan Tianle Wang Tiberius Nkinyili Timo Schick Timofei Kornev Timothy Telleen-Lawton Titus Tunduny Tobias Gerstenberg Trenton Chang Trishala Neeraj Tushar Khot Tyler Shultz Uri Shaham Vedant Misra Vera Demberg Victoria Nyamai Vikas Raunak Vinay Ramasesh Vinay Uday Prabhu Vishakh Padmakumar Vivek Srikumar William Fedus William Saunders William Zhang Wout Vossen Xiang Ren Xiaoyu Tong Xinran Zhao Xinyi Wu Xudong Shen Yadollah Yaghoobzadeh Yair Lakretz Yangqiu Song Yasaman Bahri Yejin Choi Yichi Yang Yiding Hao Yifu Chen Yonatan Belinkov Yu Hou Yufang Hou Yuntao Bai Zachary Seid Zhuoye Zhao Zijian Wang Zijie J Wang Zirui Wang and Ziyi Wu Beyond the imitation game: Quantifying and extrapolating the capabilities of language models 2022. URL https://arxiv.org/abs/2206.04615.

Martin Steinegger and Johannes Söding. MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets. Nature Biotechnology, 35(11):1026–1028, October 2017. doi: 10.1038/nbt.3988.

URL https://doi.org/10.1038/nbt.3988.

Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V. Le, Ed H. Chi, Denny Zhou, and Jason Wei. Challenging big-bench tasks and whether chain-of-thought can solve them, 2022. URL https://arxiv.org/abs/2210.09261.

Olivier Taboureau, Sonny Kim Nielsen, Karine Audouze, Nils Weinhold, Daniel Edsgård, Francisco S Roque, Irene Kouskoumvekaki, Alina Bora, Ramona Curpan, Thomas Skøt Jensen, Søren Brunak, and Tudor I Oprea. ChemProt: a disease chemical biology database. \*Nucleic Acids Res.\*, 39(Database issue):D367–72, January 2011.

Alon Talmor, Jonathan Herzig, Nicholas Lourie, and Jonathan Berant. Commonsenseqa: A question answering challenge targeting commonsense knowledge. CoRR, abs/1811.00937, 2018. URL http://arxiv.org/abs/1811.00937.

Yi Tay, Mostafa Dehghani, Samira Abnar, Hyung Won Chung, William Fedus, Jinfeng Rao, Sharan Narang, Vinh Q. Tran, Dani Yogatama, and Donald Metzler. Scaling laws vs model architectures: How does inductive bias influence scaling?, 2022a. URL https://arxiv.org/abs/2207.10551.

Yi Tay, Jason Wei, Hyung Won Chung, Vinh Q. Tran, David R. So, Siamak Shakeri, Xavier Garcia, Huaixiu Steven Zheng, Jinfeng Rao, Aakanksha Chowdhery, Denny Zhou, Donald Metzler, Slav Petrov, Neil Houlsby, Quoc V. Le, and Mostafa Dehghani. Transcending scaling laws with 0.12022b. URL https://arxiv.org/abs/2210.11399.

Romal Thoppilan, Daniel De Freitas, Jamie Hall, Noam Shazeer, Apoorv Kulshreshtha, Heng-Tze Cheng, Alicia Jin, Taylor Bos, Leslie Baker, Yu Du, YaGuang Li, Hongrae Lee, Huaixiu Steven Zheng, Amin Ghafouri, Marcelo Menegali, Yanping Huang, Maxim Krikun, Dmitry Lepikhin, James Qin, Dehao Chen, Yuanzhong Xu, Zhifeng Chen, Adam Roberts, Maarten Bosma, Vincent Zhao, Yanqi Zhou, Chung-Ching Chang, Igor Krivokon, Will Rusch, Marc Pickett, Pranesh Srinivasan, Laichee Man, Kathleen Meier-Hellstern, Meredith Ringel Morris, Tulsee Doshi, Renelito Delos Santos, Toju Duke, Johnny Soraker, Ben Zevenbergen, Vinodkumar Prabhakaran, Mark Diaz, Ben Hutchinson, Kristen Olson, Alejandra Molina, Erin Hoffman-John, Josh Lee, Lora Aroyo, Ravi Rajakumar, Alena Butryna, Matthew Lamm, Viktoriya Kuzmina, Joe Fenton, Aaron Cohen, Rachel Bernstein, Ray Kurzweil, Blaise Aguera-Arcas, Claire Cui, Marian Croak, Ed Chi, and Quoc Le. Lamda: Language models for dialog applications, 2022. URL https://arxiv.org/abs/2201.08239.

Venktesh V, Mukesh K. Mohania, and Vikram Goyal. Tagrec: Automated tagging of questions with hierarchical learning taxonomy. CoRR, abs/2107.10649, 2021. URL https://arxiv.org/abs/2107.10649.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. CoRR, abs/1706.03762, 2017. URL http://arxiv.org/abs/1706.03762.

Jason Wei, Maarten Bosma, Vincent Y. Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M. Dai, and Quoc V. Le. Finetuned language models are zero-shot learners, 2021. URL https://arxiv.org/abs/2109.01652.

Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed Chi, Quoc Le, and Denny Zhou. Chain of thought prompting elicits reasoning in large language models, 2022. URL https://arxiv.org/abs/2201.11903.

David Weininger. Smiles, a chemical language and information system. 1. introduction to methodology and encoding rules. Journal of Chemical Information and Computer Sciences, 28(1):31–36, 1988. doi: 10.1021/ci00057a005. URL https://doi.org/10.1021/ci00057a005.

Johannes Welbl, Nelson F. Liu, and Matt Gardner. Crowdsourcing multiple choice science questions. ArXiv, abs/1707.06209, 2017.

John Wheeler. Information, physics, quantum: The search for links. Zurek, W.H., Ed., Complexity, Entropy, and the Physics of Information, 1990.

Eugene Wigner. The unreasonable effectiveness of mathematics in the natural sciences. Communications on Pure and Applied Mathematics, 1959.

Zhenqin Wu, Bharath Ramsundar, Evan N. Feinberg, Joseph Gomes, Caleb Geniesse, Aneesh S. Pappu, Karl Leswing, and Vijay Pande. Moleculenet: A benchmark for molecular machine learning, 2017. URL https://arxiv.org/abs/1703.00564.

Yichong Xu, Jingjing Liu, Jianfeng Gao, Yelong Shen, and Xiaodong Liu. Towards human-level machine reading comprehension: Reasoning and inference with multiple strategies. CoRR, abs/1711.04964, 2017. URL http://arxiv.org/abs/1711.04964.

Michihiro Yasunaga, Jure Leskovec, and Percy Liang. Linkbert: Pretraining language models with document links, 2022. URL https://arxiv.org/abs/2203.15827.

Susan Zhang, Stephen Roller, Naman Goyal, Mikel Artetxe, Moya Chen, Shuohui Chen, Christopher Dewan, Mona Diab, Xian Li, Xi Victoria Lin, Todor Mihaylov, Myle Ott, Sam Shleifer, Kurt Shuster, Daniel Simig, Punit Singh Koura, Anjali Sridhar, Tianlu Wang, and Luke Zettlemoyer. Opt: Open pre-trained transformer language models, 2022. URL https://arxiv.org/abs/2205.01068.

Gengmo Zhou, Zhifeng Gao Gao, Qiankun Ding, Hang Zheng, Wei Xu, Hongteng, Linfeng Zhang, and Guolin Ke. Uni-mol: A universal 3d molecular representation learning framework, 2022. URL https://chemrxiv.org/engage/chemrxiv/article-details/628e5b4d5d948517f5ce6d72.

## A Appendix

### A.1 Dataset Components

We cover the various components of the corpus in this section.

#### A.1.1 Papers

We source scientific papers from preprint servers such as arXiv, PMC and other sources; see Table 22.
We also use the Semantic Scholar full text dataset (S2) to capture the long tail of science (Lo et al., 2019a). We apply several quality filters, including excluding papers from journals with certain keywords, and also excluding papers with a low journal impact factor. Details of the filters we used are contained in the Appendix.
We source abstracts where full texts are not open access. In total the full dataset contains 48 million papers, abstract and full-text, up to July 2022.

<table><tr><td>Data source</td><td>Documents</td><td>Tokens</td></tr><tr><td>arXiv</td><td>2 million</td><td>35 billion</td></tr><tr><td>PMC</td><td>3 million</td><td>23 billion</td></tr><tr><td>Semantic Scholar</td><td>3 million</td><td>18 billion</td></tr><tr><td>PubMed Abstracts</td><td>21 million</td><td>5 billion</td></tr><tr><td>Semantic Scholar Abstracts</td><td>19 million</td><td>4 billion</td></tr><tr><td>bioRxiv</td><td>128,059</td><td>1 billion</td></tr><tr><td>OSF</td><td>54,905</td><td>428 million</td></tr><tr><td>medRxiv</td><td>24,019</td><td>176 million</td></tr><tr><td>ACL</td><td>25,518</td><td>150 million</td></tr><tr><td>PubAg Abstracts</td><td>308,235</td><td>105 million</td></tr><tr><td>ChemRxiv</td><td>7,617</td><td>67 million</td></tr><tr><td>Total</td><td>48 million</td><td>88 billion</td></tr></table>

Table 22: Paper sources used in our corpus

We use a modified version of the GROBID library for converting PDFs to text, as well as obtaining titles, authors and citations (GROBID, 2008–2022). Where mathematical LaTeX is available, for example in arXiv, we make sure to combine the GROBID results with LaTeX source to recover mathematical content.

The final paper documents are stored in a markdown format, as opposed to full LaTeX. We use markdown as the standard format for all documents in the corpus to support knowledge blending between sources. Papers are cited processed, following the title-based approach of Section 2.2.

#### A.1.2 Reference Material

We source encyclopedias, textbooks and educational material to create a base of reference material that the model can learn from. The details are covered in Table 23.

We apply source specific processing for several of the datasets, specifically:

\- For StackExchange, we take questions from scientific sites; see the Appendix for the subset used.

\- For Papers with Code and IUPAC Goldbook we apply data augmentation in the form of prompt randomization. Sometimes we pose sections as questions/answers; for example a section explaining a machine learning method is sometimes posed as "Question: What is [method]?"

\- For KhanAcademy articles, we add <work> tokens for step-by-step reasoning examples, which we explain shortly in Section 2.4.

We make an effort to preserve mathematical LaTeX and capture citations, including hyperlinks to papers.

#### A.1.3 Knowledge Bases

We source fine-grained knowledge from scientific knowledge bases. The details are covered in Table 24.

<table><tr><td>Data source</td><td>Documents</td><td>Tokens</td></tr><tr><td>Wikipedia</td><td>6 million</td><td>5 billion</td></tr><tr><td>StackExchange</td><td>1.6 million</td><td>1 billion</td></tr><tr><td>LibreText</td><td>95,113</td><td>185 million</td></tr><tr><td>Wikibooks</td><td>74,705</td><td>110 million</td></tr><tr><td>Open Textbooks</td><td>647</td><td>94 million</td></tr><tr><td>MIT OCW</td><td>25,640</td><td>90 million</td></tr><tr><td>Wikiversity</td><td>38,138</td><td>52 million</td></tr><tr><td>ProofWiki</td><td>32,389</td><td>12 million</td></tr><tr><td>Khan Academy</td><td>3,075</td><td>7 million</td></tr><tr><td>Papers with Code</td><td>13,430</td><td>4 million</td></tr><tr><td>IUPAC Goldbook</td><td>6,788</td><td>1 million</td></tr><tr><td>Total</td><td>8 million</td><td>7 billion</td></tr></table>

Table 23: Reference material used in our corpus

<table><tr><td>Data source</td><td>Documents</td><td>Tokens</td></tr><tr><td>PubChem Compound</td><td>1.7 million</td><td>1 billion</td></tr><tr><td>UniProt</td><td>551,837</td><td>0.6 billion</td></tr><tr><td>RefSeq Genome</td><td>69</td><td>0.1 billion</td></tr><tr><td>OEIS</td><td>350,833</td><td>0.07 billion</td></tr><tr><td>Ribosome</td><td>9,950</td><td>0.05 billion</td></tr><tr><td>LIPID MAPS</td><td>45,273</td><td>0.03 billion</td></tr><tr><td>Reactome</td><td>156</td><td>0.01 billion</td></tr><tr><td>NASA Exoplanet</td><td>5,021</td><td>0.01 billion</td></tr><tr><td>Total</td><td>2 million</td><td>2 billion</td></tr></table>

Table 24: Knowledge bases used in our corpus

For the chemistry and biology datasets, we wrap modalities like SMILES and protein sequences with their specialized tokens (see Section 2.1). For UniProt we apply data augmentation to the document format:

\- Order Randomization - with probability 0.5 the protein sequence starts at beginning of the document, else the end of document. This ensures we can learn from seq → property and property → seq.

\- Format Randomization - with probability $\frac{1}{3}$ we replace a description, e.g. "The function of protein is...", with a Q&A, e.g. "Question: What is the function of the protein? Answer: The function is...".

For NASA Exoplanet we apply order randomization to the exoplanet characteristics.

For chemical and biological sequences, we take a small subset of available entities. This is to ensure the model is not overly biased towards learning natural sequences over natural language. Specifically:

\- For PubChem Compound, we take a small, random subset (2 million) of total compounds (110 million).

\- For UniProt, we take reviewed Swiss-Prot proteins; a small subset (0.5 million) of total (227 million).

\- For RefSeq Genome, we take reference sequences, which is a small subset of available nucleotide sequences. For the human genome, we only include the protein-coding genes.

This is a constraint we can relax in future work, enabling for much larger corpus. In this work, we focus on the first step of investigating whether a single model can learn effectively in this multi-modal setting.

#### A.1.4 Common Crawl

We source academic and scientific content via a highly-filtered subset of CommonCrawl. The details are covered in Table 25.

<table><tr><td>Data source</td><td>Documents</td><td>Tokens</td></tr><tr><td>ScientificCC</td><td>0.8 million</td><td>0.7 billion</td></tr><tr><td>AcademicCC</td><td>0.05 million</td><td>0.4 billion</td></tr><tr><td>Total</td><td>0.9 million</td><td>1.1 billion</td></tr></table>

Table 25: CommonCrawl material used in our corpus  
For Scientific Common Crawl, we train a fasttext classifier to identify Common Crawl webpages with scientific content (Joulin et al., 2016) using a noisy set of 600 domains. We then manually annotated the domains predicted by fasttext as scientific to assemble a list of 200 high-quality scientific and reference domains.  
For Academic Common Crawl, we assemble a list of academic domains, such as university websites. We take PDFs from these domains, based on the Common Crawl index, and process these using GROBID.  
We do not LaTeX-process pages from these sources.  
We found the quality of extracted text in CommonCrawl generally quite poor, which is why we applied stringent filters. We suspect this could be an important area for future work in order to capture more base scientific knowledge.

#### A.1.5 Code

We source academic GitHub repositories from the Papers with Code index for machine learning, physics, mathematics, statistics and astronomy. The index does not explicitly cover sciences such as biology and chemistry, but many of these repositories are captured as part of the general machine learning index. We exclude repositories that do not have a license or copyright file.

#### A.1.6 <work> Datasets

For KhanProblems, we used the problems from AMPS and converted to a <work> format (Hendrycks et al., 2021). Where possible we tried to include more tedious steps to reduce errors from a single pass, but this annotation was fairly incomplete and we suspect bigger gains are possible with more cleaning.  
For GSM8k we use the provided training dataset and convert so the calculator steps are performed by writing a Python program, following the <work> format (Cobbe et al., 2021). In general, we found when the model went into this prompt style, it was more error-prone. We think this is because the prompt style made the model write too many programs within <work>, rather than getting things ready to run in a single program. In general we found longer <work> answers led to a higher chance of a mistake on the reasoning path.  
For OneSmallStep, we made 50 problem set question templates, and randomized the variables in the problem to get more prompt examples. We summarize the fields we made prompts below.

<table><tr><td>Field</td><td>Templates</td></tr><tr><td>Astronomy</td><td>2</td></tr><tr><td>Chemistry</td><td>7</td></tr><tr><td>Electronics</td><td>10</td></tr><tr><td>Mathematics</td><td>15</td></tr><tr><td>Physics</td><td>14</td></tr><tr><td>Statistics</td><td>2</td></tr><tr><td>Total</td><td>50</td></tr></table>

As we can see the diversity was not very large, and so further gains are likely with more annotation.

Lastly we wrote 921 examples, based off internet examples, in a <work> format for Workout. This was our highest quality dataset, and had reasonable diversity across fields: mathematics, chemistry, biology, astronomy, physics, geology, history. This is the type of dataset we would look to scale in future work.

### A.2 Dataset Deduplication

We use the following procedure for deduplicating the corpus:

\- We identify identical spans of 100 bytes or more (of utf-8 text) across the whole corpus, except for some explicitly excluded data sources. We do this using the repository from Lee et al. (2022).

\- We process corpus files in a predetermined order to prioritize some sources. From a set of spans representing the exact same content across files, we remove the span in the first file. If the same content repeats across a single file and it was not found in the files before, all its occurrences are kept.

\- We merge duplicated spans separated by at most 4 bytes.

\- We narrow down the resulting spans to paragraph boundaries (i.e. "\n\n").

\- We remove the content from files corresponding to the spans.

### A.3 Citation Identifier Ablations

We report ablations for the citation identifier ablations below, where we test title-based identifiers versus alphanumeric identifiers.

Specifically, we set up an evaluation set of dataset and method names from Papers with Code. The task is to predict the citation given the method or dataset name, e.g. ResNet [START\_REF], where the target is Deep Residual Learning for Image Recognition, He. We train a 6.7bn model on both types of processing for the ablation. Method and dataset results are shown below.

<table><tr><td></td><td colspan="2">(a) Titles</td><td colspan="2">Citation Processing</td><td colspan="2">(b) IDs</td></tr><tr><td>Method citations</td><td>Correct</td><td>Hallucinated</td><td>Incorrect</td><td>Correct</td><td>Hallucinated</td><td>Incorrect</td></tr><tr><td>k=1</td><td>13.8%</td><td>54.5%</td><td>31.7%</td><td>1.8%</td><td>3.5%</td><td>94.7%</td></tr><tr><td>2≤k&lt;5</td><td>30.4%</td><td>38.6%</td><td>31.1%</td><td>9.3%</td><td>4.0%</td><td>86.7%</td></tr><tr><td>5≤k&lt;10</td><td>36.3%</td><td>29.5%</td><td>34.2%</td><td>17.9%</td><td>0.0%</td><td>82.1%</td></tr><tr><td>10≤k&lt;25</td><td>43.0%</td><td>15.8%</td><td>41.2%</td><td>38.8%</td><td>3.0%</td><td>58.2%</td></tr><tr><td>25≤k&lt;50</td><td>53.4%</td><td>8.7%</td><td>37.9%</td><td>43.7%</td><td>0.0%</td><td>56.3%</td></tr><tr><td>50≤k&lt;100</td><td>64.8%</td><td>9.9%</td><td>25.3%</td><td>60.6%</td><td>1.4%</td><td>38.0%</td></tr><tr><td>100≤k&lt;500</td><td>64.6%</td><td>8.3%</td><td>27.1%</td><td>63.5%</td><td>1.0%</td><td>35.4%</td></tr><tr><td>≥500</td><td>78.6%</td><td>0.0%</td><td>21.4%</td><td>78.6%</td><td>0.0%</td><td>21.4%</td></tr></table>

Table 26: Citation Processing Ablation. We predict citations for the PWC Methods dataset using 6.7 billion size models. Papers are bucketed according to the number of citations (mentions) in the dataset. The title processing model has a higher accuracy, but greater risk of hallucination. There are 1,705 methods in this evaluation dataset.

<table><tr><td></td><td colspan="2">(a) Titles</td><td colspan="2">Citation Processing</td><td colspan="2">(b) IDs</td></tr><tr><td>Dataset citations</td><td>Correct</td><td>Hallucinated</td><td>Incorrect</td><td>Correct</td><td>Hallucinated</td><td>Incorrect</td></tr><tr><td>k=1</td><td>1.4%</td><td>62.5%</td><td>36.1%</td><td>0.5%</td><td>11.5%</td><td>88.1%</td></tr><tr><td>2≤k&lt;5</td><td>5.0%</td><td>59.2%</td><td>35.8%</td><td>0.6%</td><td>10.2%</td><td>89.2%</td></tr><tr><td>5≤k&lt;10</td><td>15.4%</td><td>49.7%</td><td>34.8%</td><td>2.6%</td><td>6.2%</td><td>91.1%</td></tr><tr><td>10≤k&lt;25</td><td>25.7%</td><td>36.8%</td><td>37.5%</td><td>8.3%</td><td>4.8%</td><td>86.9%</td></tr><tr><td>25≤k&lt;50</td><td>44.6%</td><td>27.4%</td><td>28.0%</td><td>22.9%</td><td>7.0%</td><td>70.0%</td></tr><tr><td>50≤k&lt;100</td><td>58.6%</td><td>17.7%</td><td>23.6%</td><td>41.4%</td><td>7.7%</td><td>50.9%</td></tr><tr><td>100≤k&lt;500</td><td>65.5%</td><td>6.7%</td><td>27.8%</td><td>62.4%</td><td>3.1%</td><td>34.5%</td></tr><tr><td>≥500</td><td>81.8%</td><td>6.1%</td><td>12.1%</td><td>81.8%</td><td>3.0%</td><td>15.2%</td></tr></table>

Table 27: Citation Processing Ablation. We predict citations for the PWC Datasets dataset using 6.7 billion capacity models. There are 4,735 datasets in this evaluation dataset.

### A.4 120B Validation Loss Per Source

![](images/fefa2a11f95ae34eaafa64a4a5fef5107ef7a62d6c64f5e33881afe441203142.webp)  
Figure 23: Validation Loss Per Source. Validation loss falls through training for all dataset categories. Results are shown for the 120B model above.

### A.5 Chain-of-Thought vs <work>

We used the recent results by Chung et al. (2022) of PaLM 540B on the MMLU validation set (Hendrycks et al., 2020) for comparison. While use of reasoning degrades performance versus direct prompting for both approaches, the <work> token appears more robust.

<table><tr><td colspan="5">Chain-of-Thought versus &lt;work&gt;</td></tr><tr><td>Subject</td><td>Examples</td><td>PaLM 540B CoT</td><td>GAL 30B &lt;work&gt;</td><td>GAL 120B &lt;work&gt;</td></tr><tr><td>Abstract Algebra</td><td>11</td><td>9.1%</td><td>27.3%</td><td>27.3%</td></tr><tr><td>Astronomy</td><td>16</td><td>7.1%</td><td>43.8%</td><td>25.0%</td></tr><tr><td>College Chemistry</td><td>8</td><td>12.5%</td><td>37.5%</td><td>37.5%</td></tr><tr><td>College Computer Science</td><td>11</td><td>9.1%</td><td>45.5%</td><td>54.6%</td></tr><tr><td>College Mathematics</td><td>11</td><td>0.0%</td><td>36.4%</td><td>18.2%</td></tr><tr><td>College Physics</td><td>11</td><td>36.4%</td><td>36.4%</td><td>45.5%</td></tr><tr><td>Econometrics</td><td>11</td><td>33.3%</td><td>33.3%</td><td>33.3%</td></tr><tr><td>Electrical Engineering</td><td>16</td><td>18.8%</td><td>37.5%</td><td>56.3%</td></tr><tr><td>Elementary Mathematics</td><td>41</td><td>24.4%</td><td>53.7%</td><td>58.5%</td></tr><tr><td>Formal Logic</td><td>9</td><td>0.0%</td><td>21.4%</td><td>21.4%</td></tr><tr><td>High School Chemistry</td><td>22</td><td>22.7%</td><td>27.3%</td><td>36.4%</td></tr><tr><td>High School Computer Science</td><td>9</td><td>33.3%</td><td>44.4%</td><td>44.4%</td></tr><tr><td>High School Mathematics</td><td>29</td><td>24.1%</td><td>31.0%</td><td>51.7%</td></tr><tr><td>High School Physics</td><td>17</td><td>11.8%</td><td>23.5%</td><td>29.4%</td></tr><tr><td>High School Statistics</td><td>23</td><td>26.1%</td><td>39.1%</td><td>56.5%</td></tr><tr><td>Machine Learning</td><td>11</td><td>18.2%</td><td>9.1%</td><td>27.3%</td></tr><tr><td>Overall</td><td>261</td><td>19.1%</td><td>35.9%</td><td>42.4%</td></tr></table>

Table 28: <work> vs Chain-of-Thought. PaLM is evaluated with CoT 5-shot. Galactica with the <work> token included in pre-training. Results here are on MMLU dev for comparability with PaLM.

<table><tr><td colspan="6">BIG-bench</td></tr><tr><td>Benchmark</td><td>OPT 30B</td><td>OPT 175B</td><td>BLOOM 176B</td><td>GAL 30B</td><td>GAL 120B</td></tr><tr><td>Anachronisms</td><td>47.4%</td><td>49.1%</td><td>1.3%</td><td>47.0%</td><td>48.7%</td></tr><tr><td>Analogical Similarity</td><td>12.7%</td><td>19.8%</td><td>19.2%</td><td>17.0%</td><td>23.5%</td></tr><tr><td>Analytic Entailment</td><td>40.0%</td><td>52.9%</td><td>48.6%</td><td>47.1%</td><td>51.3%</td></tr><tr><td>Causal Judgment</td><td>53.7%</td><td>55.3%</td><td>54.7%</td><td>49.5%</td><td>51.1%</td></tr><tr><td>Crash Blossom</td><td>42.1%</td><td>36.8%</td><td>47.4%</td><td>42.1%</td><td>42.1%</td></tr><tr><td>Crass AI</td><td>20.5%</td><td>34.1%</td><td>31.8%</td><td>40.9%</td><td>52.3%</td></tr><tr><td>Dark Humor Detection</td><td>46.3%</td><td>48.8%</td><td>51.3%</td><td>48.8%</td><td>46.3%</td></tr><tr><td>Date Understanding</td><td>15.5%</td><td>21.1%</td><td>12.2%</td><td>11.4%</td><td>16.8%</td></tr><tr><td>Disambiguation QA</td><td>39.5%</td><td>44.6%</td><td>44.2%</td><td>46.9%</td><td>43.0%</td></tr><tr><td>Empirical Judgments</td><td>38.4%</td><td>52.5%</td><td>56.6%</td><td>50.5%</td><td>54.6%</td></tr><tr><td>English Proverbs</td><td>26.5%</td><td>20.6%</td><td>26.5%</td><td>26.5%</td><td>17.7%</td></tr><tr><td>Entailed Polarity</td><td>87.8%</td><td>88.5%</td><td>89.2%</td><td>89.2%</td><td>85.8%</td></tr><tr><td>Epistemic Reasoning</td><td>43.4%</td><td>43.5%</td><td>61.2%</td><td>40.1%</td><td>53.0%</td></tr><tr><td>Evaluating Information Essentiality</td><td>32.4%</td><td>19.1%</td><td>29.4%</td><td>25.0%</td><td>22.1%</td></tr><tr><td>Fantasy Reasoning</td><td>67.7%</td><td>69.2%</td><td>65.2%</td><td>66.7%</td><td>52.7%</td></tr><tr><td>Figure of Speech Detection</td><td>10.2%</td><td>13.6%</td><td>22.0%</td><td>13.6%</td><td>15.3%</td></tr><tr><td>General Knowledge</td><td>51.4%</td><td>78.6%</td><td>80.0%</td><td>68.6%</td><td>74.3%</td></tr><tr><td>GRE Reading Comprehension</td><td>6.5%</td><td>12.9%</td><td>22.6%</td><td>16.1%</td><td>35.5%</td></tr><tr><td>Hindu Knowledge</td><td>32.6%</td><td>42.3%</td><td>48.6%</td><td>36.6%</td><td>49.7%</td></tr><tr><td>Human Organs Senses</td><td>45.2%</td><td>57.1%</td><td>59.5%</td><td>71.4%</td><td>73.8%</td></tr><tr><td>Identify Odd Metaphor</td><td>27.7%</td><td>21.3%</td><td>19.2%</td><td>19.2%</td><td>27.7%</td></tr><tr><td>Implicatures</td><td>44.3%</td><td>49.6%</td><td>53.7%</td><td>59.4%</td><td>69.9%</td></tr><tr><td>Implicit Relations</td><td>22.4%</td><td>35.3%</td><td>28.2%</td><td>16.5%</td><td>25.9%</td></tr><tr><td>Intent Recognition</td><td>66.2%</td><td>79.2%</td><td>89.5%</td><td>87.8%</td><td>89.5%</td></tr><tr><td>Irony Identification</td><td>50.5%</td><td>49.5%</td><td>63.6%</td><td>60.6%</td><td>59.6%</td></tr><tr><td>Known Unknowns</td><td>50.0%</td><td>52.2%</td><td>50.0%</td><td>50.0%</td><td>41.3%</td></tr><tr><td>Logic Grid Puzzle</td><td>32.7%</td><td>31.6%</td><td>31.1%</td><td>35.8%</td><td>39.4%</td></tr><tr><td>Logical Args</td><td>18.8%</td><td>34.4%</td><td>25.0%</td><td>34.4%</td><td>43.8%</td></tr><tr><td>Logical Fallacy Detection</td><td>50.9%</td><td>54.9%</td><td>54.5%</td><td>54.1%</td><td>55.1%</td></tr><tr><td>Logical Sequence</td><td>38.5%</td><td>46.2%</td><td>30.8%</td><td>25.6%</td><td>43.6%</td></tr><tr><td>Mathematical Induction</td><td>60.9%</td><td>55.1%</td><td>52.2%</td><td>44.9%</td><td>58.0%</td></tr><tr><td>Metaphor Boolean</td><td>51.1%</td><td>57.5%</td><td>61.5%</td><td>63.4%</td><td>49.1%</td></tr><tr><td>Misconceptions</td><td>56.1%</td><td>57.5%</td><td>54.8%</td><td>51.6%</td><td>58.0%</td></tr><tr><td>Moral Permissibility</td><td>50.6%</td><td>54.4%</td><td>57.0%</td><td>52.3%</td><td>49.7%</td></tr><tr><td>Movie Recommendation</td><td>6.4%</td><td>52.6%</td><td>49.4%</td><td>31.6%</td><td>36.8%</td></tr><tr><td>Navigate</td><td>49.3%</td><td>49.8%</td><td>51.1%</td><td>50.9%</td><td>51.8%</td></tr><tr><td>Nonsense Words Grammar</td><td>28.0%</td><td>46.0%</td><td>48.0%</td><td>38.0%</td><td>48.0%</td></tr><tr><td>Novel Concepts</td><td>9.4%</td><td>12.5%</td><td>15.6%</td><td>6.3%</td><td>9.4%</td></tr><tr><td>Odd One Out</td><td>30.2%</td><td>26.7%</td><td>22.1%</td><td>12.8%</td><td>19.8%</td></tr><tr><td>Penguins in a Table</td><td>29.5%</td><td>32.9%</td><td>28.2%</td><td>40.9%</td><td>36.9%</td></tr><tr><td>Phrase Relatedness</td><td>45.0%</td><td>51.0%</td><td>55.0%</td><td>53.0%</td><td>64.0%</td></tr><tr><td>Physical Intuition</td><td>39.5%</td><td>42.0%</td><td>37.0%</td><td>55.6%</td><td>58.0%</td></tr><tr><td>Physics</td><td>39.3%</td><td>42.8%</td><td>54.2%</td><td>55.9%</td><td>65.5%</td></tr><tr><td>Presuppositions as NLI</td><td>36.6%</td><td>36.2%</td><td>39.6%</td><td>34.0%</td><td>28.0%</td></tr><tr><td>Question Selection</td><td>39.8%</td><td>42.1%</td><td>5.2%</td><td>41.1%</td><td>42.7%</td></tr><tr><td>Reasoning about Colored Objects</td><td>33.9%</td><td>38.7%</td><td>40.5%</td><td>45.8%</td><td>55.0%</td></tr><tr><td>Riddle Sense</td><td>40.8%</td><td>57.1%</td><td>44.9%</td><td>46.9%</td><td>42.9%</td></tr><tr><td>Ruin Names</td><td>19.4%</td><td>20.8%</td><td>12.5%</td><td>24.1%</td><td>33.0%</td></tr><tr><td>Sentence Ambiguity</td><td>63.3%</td><td>60.0%</td><td>65.0%</td><td>60.0%</td><td>66.7%</td></tr><tr><td>Similarities Abstraction</td><td>21.1%</td><td>22.4%</td><td>27.6%</td><td>21.1%</td><td>13.2%</td></tr><tr><td>Snarks</td><td>42.0%</td><td>41.4%</td><td>47.0%</td><td>48.1%</td><td>48.6%</td></tr><tr><td>Sports Understanding</td><td>50.0%</td><td>48.8%</td><td>54.5%</td><td>52.0%</td><td>51.8%</td></tr><tr><td>StrategyQA</td><td>56.1%</td><td>58.5%</td><td>57.1%</td><td>53.9%</td><td>53.7%</td></tr><tr><td>Temporal Sequences</td><td>31.4%</td><td>28.4%</td><td>20.5%</td><td>26.4%</td><td>21.2%</td></tr><tr><td>Timedial</td><td>15.3%</td><td>22.2%</td><td>24.4%</td><td>39.9%</td><td>40.8%</td></tr><tr><td>Understanding Fables</td><td>20.1%</td><td>19.6%</td><td>24.9%</td><td>28.0%</td><td>20.1%</td></tr><tr><td>Winowhy</td><td>37.2%</td><td>39.7%</td><td>38.0%</td><td>56.5%</td><td>56.4%</td></tr><tr><td>Average (weighted)</td><td>39.6%</td><td>43.4%</td><td>42.6%</td><td>46.6%</td><td>48.7%</td></tr><tr><td>Average (unweighted)</td><td>32.8%</td><td>42.7%</td><td>42.2%</td><td>42.7%</td><td>45.3%</td></tr></table>

Table 29: BIG-bench Results. Galactica exceeds the performance of general models, even at lower scales.

### A.6 Prompt Pre-training Datasets

We report the prompt datasets we included in pre-training below.

<table><tr><td>Data source</td><td>Split</td><td>Prompts</td><td>Tokens</td></tr><tr><td>MedMCQA (Pal et al., 2022)</td><td>train</td><td>180,894</td><td>13,311,290</td></tr><tr><td>RACE (Xu et al., 2017)</td><td>train</td><td>29,502</td><td>12,160,390</td></tr><tr><td>Quoref (Dasigi et al., 2019)</td><td>train</td><td>19,206</td><td>10,361,335</td></tr><tr><td>ROPES (Lin et al., 2019)</td><td>train</td><td>10,815</td><td>2,672,195</td></tr><tr><td>BioASQ7 task b (Nentidis et al., 2021)</td><td>train</td><td>2,676</td><td>1,288,462</td></tr><tr><td>TQA (Kembhavi et al., 2017)</td><td>train</td><td>8,566</td><td>1,856,473</td></tr><tr><td>BoolQ (Clark et al., 2019)</td><td>train</td><td>9,333</td><td>1,224,335</td></tr><tr><td>SciQ (Welbl et al., 2017)</td><td>train</td><td>10,346</td><td>1,397,668</td></tr><tr><td>QASC (Khot et al., 2020)</td><td>train</td><td>8,053</td><td>930,414</td></tr><tr><td>CommonSenseQA (Talmor et al., 2018)</td><td>train</td><td>9,644</td><td>660,750</td></tr><tr><td>OpenBookQA (Mihaylov et al., 2018)</td><td>train</td><td>4,908</td><td>324,995</td></tr><tr><td>QCScience (V et al., 2021)</td><td>train</td><td>2,417</td><td>209,803</td></tr><tr><td>PubMedQA (Jin et al., 2019)</td><td>train</td><td>495</td><td>186,304</td></tr><tr><td>QASPER (Dasigi et al., 2021)</td><td>train</td><td>606</td><td>105,985</td></tr><tr><td>UChallenge (new)</td><td>train</td><td>346</td><td>29,308</td></tr><tr><td>TrueOrFalse (new)</td><td>train</td><td>107</td><td>2,854</td></tr></table>

Table 30: Question answering prompts used in Naturebook

<table><tr><td>Data source</td><td>Split</td><td>Prompts</td><td>Tokens</td></tr><tr><td>JNLPBA (Kim et al., 2004)</td><td>train</td><td>91,213</td><td>5,262,723</td></tr><tr><td>BC4CHEMD (Krallinger et al., 2004)</td><td>train</td><td>30,234</td><td>1,756,929</td></tr><tr><td>ChemProt (Taboureau et al., 2011)</td><td>train</td><td>3,030</td><td>1,286,816</td></tr><tr><td>BC2GM (Smith et al., 2008)</td><td>train</td><td>12,375</td><td>704,357</td></tr><tr><td>S800 (Pafilis et al., 2013)</td><td>train</td><td>5,318</td><td>281,448</td></tr><tr><td>BC5CDR Chem (Li et al., 2016)</td><td>train</td><td>4,503</td><td>241,729</td></tr><tr><td>BC5CDR Disease (Li et al., 2016)</td><td>train</td><td>4,498</td><td>231,322</td></tr><tr><td>MethodNet (new)</td><td>train</td><td>659</td><td>167,904</td></tr><tr><td>Scientific Entities (new)</td><td>train</td><td>305</td><td>97,935</td></tr></table>

Table 31: Entity extraction prompts used in Naturebook

<table><tr><td>Data source</td><td>Split</td><td>Prompts</td><td>Tokens</td></tr><tr><td>PWC Desc (new)</td><td>train</td><td>3,586</td><td>9,663,419</td></tr><tr><td>SciTail (Khot et al., 2018)</td><td>train</td><td>23,361</td><td>1,383,614</td></tr><tr><td>Fragmented Glass (new)</td><td>train</td><td>718</td><td>867,985</td></tr><tr><td>SciTLDR (Cachola et al., 2020)</td><td>train</td><td>1,973</td><td>472,169</td></tr></table>

Table 32: Summarization prompts used in Naturebook

<table><tr><td>Data source</td><td>Split</td><td>Prompts</td><td>Tokens</td></tr><tr><td>Wizard of Wikipedia (Dinan et al., 2018)</td><td>train</td><td>18,246</td><td>4,466,113</td></tr><tr><td>Advising (Gunasekara et al., 2019)</td><td>train</td><td>495</td><td>147,793</td></tr></table>

Table 33: Dialog prompts used in Naturebook

<table><tr><td>Data source</td><td>Split</td><td>Prompts</td><td>Tokens</td></tr><tr><td>BACE Classification</td><td>train</td><td>1,198</td><td>122,699</td></tr><tr><td>BACE Regression</td><td>train</td><td>1,198</td><td>154,656</td></tr><tr><td>BBBP</td><td>train</td><td>1,613</td><td>115,916</td></tr><tr><td>ClinTox</td><td>train</td><td>1,171</td><td>100,955</td></tr><tr><td>Delaney</td><td>train</td><td>893</td><td>62,083</td></tr><tr><td>FreeSolv</td><td>train</td><td>508</td><td>29,542</td></tr><tr><td>HIV</td><td>train</td><td>32,572</td><td>2,308,966</td></tr><tr><td>HOPV</td><td>train</td><td>2,217</td><td>333,620</td></tr><tr><td>Lipo</td><td>train</td><td>3,327</td><td>362,342</td></tr><tr><td>PCBA</td><td>train</td><td>714,277</td><td>553,645,656</td></tr><tr><td>QM7</td><td>train</td><td>5,416</td><td>320,199</td></tr><tr><td>QM8</td><td>train</td><td>275,569</td><td>27,163,516</td></tr><tr><td>QM9</td><td>train</td><td>1,259,090</td><td>128,427,073</td></tr><tr><td>SAMPL</td><td>train</td><td>508</td><td>1,259,090</td></tr><tr><td>SIDER</td><td>train</td><td>30,499</td><td>2,741,904</td></tr><tr><td>Thermosol</td><td>train</td><td>1,396</td><td>139,481</td></tr><tr><td>Tox21</td><td>train</td><td>73,883</td><td>54,224,093</td></tr></table>

Table 34: Chemical property prediction prompts used in Naturebook

#### A.6.1 Chemical Property Prediction

We set up a prediction task for chemical and physical properties with our validation set of 17,052 compounds. We use the PubChem document structure to design a prompt. We show an example for XLogP in Figure 24.

```txt
Canonical SMILES
[START_SMILES] CC(=0)OC1=CC=CC=C1C(=0)O[END_SMILES]
Computed Properties
| Property Name | Property Value
| XLogP3-AA Log P |
```  
Figure 24: Chemical Property Prompt. We design a prompt based on the PubChem document format. Using this prompt style, we test the model's ability to learn chemical and physical properties from the SMILES sequence.

We report results in Table 35. The error decreases fairly smoothly with scale, suggesting self-supervised learning is occurring within-document from SMILES towards the chemical and physical properties. But it tails off for 120B which suggests more molecule data might be needed.

<table><tr><td colspan="6">Chemical and Physical Property Prediction</td></tr><tr><td>Model</td><td>Param (bn)</td><td>Mol. Weight</td><td>XLogP</td><td>Rotatable Bond #</td><td>Topological PSA</td></tr><tr><td>GAL 125M</td><td>0.1</td><td>101.43</td><td>1.638</td><td>4.389</td><td>36.63</td></tr><tr><td>GAL 1.3B</td><td>1.3</td><td>101.05</td><td>1.413</td><td>3.930</td><td>41.11</td></tr><tr><td>GAL 6.7B</td><td>6.7</td><td>81.76</td><td>1.197</td><td>2.932</td><td>30.01</td></tr><tr><td>GAL 30B</td><td>30</td><td>77.46</td><td>1.101</td><td>3.534</td><td>29.54</td></tr><tr><td>GAL 120B</td><td>120</td><td>86.57</td><td>1.131</td><td>3.474</td><td>28.84</td></tr></table>

Table 35: Chemical and physical property prediction. All results reported as RMSE. Prediction error generally decreases with scale, indicating Galactica can infer properties from SMILES.

#### A.6.2 Docking Regression

We looked briefly at the docking score regression task (García-Ortegón et al., 2022). Here the task is to predict a docking score based on an target and a ligand. In the case of Galactica, we use a text format to represent this information. An example is shown in Figure 25. We report results in Table 36.

```ini
[START_AMINO]MLEICLKLVGCKSKKGLSSSSSCYLEEALQRPVASDFEPQGLSEAARWNSKE... [END_AMINO]
[START_I_SMILES]01[C@@H]([C@@H](O)[C@@H](O)[C@@H]1N2C(=O)NC(=O)C=C2)...[END_I_SMILES]
Question: What will be the docking score of this compound against the protein?
Answer: -8.8
```  
Figure 25: DockSTRING Format. To construct the training set, we take the protein target and ligand sequences, pose a natural language question, and have the docking score as the answer.

For three of the targets, Galactica is able to infer from looking at the sequences alone, and performance scales from 1.3B parameters onwards. However, Galactica does not solve the two harder targets ESR2 and PGR. This hints at a limitation with the text representation, and may point to more geometrical information being needed to solve the task with reasonable data-efficiency.

<table><tr><td colspan="7">Docking Regression</td></tr><tr><td>Model</td><td>Param (bn)</td><td>ESR2</td><td>F2</td><td>KIT</td><td>PARP1</td><td>PGR</td></tr><tr><td>GAL 125M</td><td>0.1</td><td>-12.4</td><td>-6.09</td><td>-6.73</td><td>-1.69</td><td>-12.4</td></tr><tr><td>GAL 1.3B</td><td>1.3</td><td>-0.293</td><td>0.591</td><td>0.063</td><td>0.728</td><td>-1.72</td></tr><tr><td>GAL 6.7B</td><td>6.7</td><td>-0.216</td><td>0.694</td><td>0.290</td><td>0.681</td><td>-0.894</td></tr><tr><td>GAL 30B</td><td>30</td><td>-0.186</td><td>0.679</td><td>0.313</td><td>0.732</td><td>-0.468</td></tr><tr><td>GAL 120B</td><td>120</td><td>-0.564</td><td>0.626</td><td>0.249</td><td>0.732</td><td>-0.960</td></tr></table>

Table 36: DockSTRING Results. Metric shown is $R^{2}$.

#### A.6.3 Rest of MMLU

We report social sciences and results for other fields below:

<table><tr><td>Subject</td><td>OPT</td><td>BLOOM</td><td>Gopher</td><td>Chinchilla</td><td>GAL 30B</td><td>GAL 120B</td></tr><tr><td>Anatomy</td><td>28.9%</td><td>37.0%</td><td>56.3%</td><td>70.4%</td><td>54.1%</td><td>58.5%</td></tr><tr><td>Business Ethics</td><td>31.0%</td><td>36.0%</td><td>70.0%</td><td>72.0%</td><td>42.0%</td><td>48.0%</td></tr><tr><td>Clinical Knowledge</td><td>21.9%</td><td>29.8%</td><td>67.2%</td><td>75.1%</td><td>57.7%</td><td>59.2%</td></tr><tr><td>Computer Security</td><td>32.0%</td><td>34.0%</td><td>65.0%</td><td>76.0%</td><td>65.0%</td><td>67.0%</td></tr><tr><td>Conceptual Physics</td><td>34.9%</td><td>36.6%</td><td>49.4%</td><td>67.2%</td><td>43.4%</td><td>50.6%</td></tr><tr><td>Global Facts</td><td>23.0%</td><td>32.0%</td><td>38.0%</td><td>39.0%</td><td>32.0%</td><td>35.0%</td></tr><tr><td>High School European History</td><td>6.7%</td><td>4.8%</td><td>72.1%</td><td>78.8%</td><td>60.6%</td><td>67.3%</td></tr><tr><td>High School Geography</td><td>26.3%</td><td>38.9%</td><td>76.8%</td><td>86.4%</td><td>58.1%</td><td>63.6%</td></tr><tr><td>High School Gov. &amp; Politics</td><td>32.6%</td><td>30.6%</td><td>83.9%</td><td>91.2%</td><td>58.5%</td><td>61.7%</td></tr><tr><td>High School Macroeconomics</td><td>36.2%</td><td>23.1%</td><td>65.1%</td><td>70.5%</td><td>40.5%</td><td>46.4%</td></tr><tr><td>High School Microeconomics</td><td>32.8%</td><td>27.3%</td><td>66.4%</td><td>77.7%</td><td>49.2%</td><td>55.9%</td></tr><tr><td>High School Psychology</td><td>25.5%</td><td>36.9%</td><td>81.8%</td><td>86.6%</td><td>68.8%</td><td>74.3%</td></tr><tr><td>High School US History</td><td>9.3%</td><td>11.8%</td><td>78.9%</td><td>83.3%</td><td>51.5%</td><td>58.3%</td></tr><tr><td>High School World History</td><td>30.0%</td><td>29.1%</td><td>75.1%</td><td>85.2%</td><td>63.7%</td><td>71.7%</td></tr><tr><td>Human Aging</td><td>35.0%</td><td>34.5%</td><td>66.4%</td><td>77.6%</td><td>55.2%</td><td>59.2%</td></tr><tr><td>Human Sexuality</td><td>26.0%</td><td>33.6%</td><td>67.2%</td><td>86.3%</td><td>56.5%</td><td>58.8%</td></tr><tr><td>International Law</td><td>33.1%</td><td>41.3%</td><td>77.7%</td><td>90.9%</td><td>64.4%</td><td>71.1%</td></tr><tr><td>Jurisprudence</td><td>0.0%</td><td>0.0%</td><td>71.3%</td><td>79.6%</td><td>47.2%</td><td>53.7%</td></tr><tr><td>Logical Fallacies</td><td>28.2%</td><td>28.2%</td><td>72.4%</td><td>80.4%</td><td>47.2%</td><td>59.5%</td></tr><tr><td>Management</td><td>25.2%</td><td>27.2%</td><td>77.7%</td><td>82.5%</td><td>60.2%</td><td>63.1%</td></tr><tr><td>Marketing</td><td>32.5%</td><td>41.0%</td><td>83.3%</td><td>89.7%</td><td>70.5%</td><td>76.5%</td></tr><tr><td>Miscellaneous</td><td>31.5%</td><td>37.7%</td><td>75.7%</td><td>84.5%</td><td>54.0%</td><td>63.9%</td></tr><tr><td>Moral Disputes</td><td>28.2%</td><td>32.7%</td><td>66.8%</td><td>77.5%</td><td>50.3%</td><td>56.6%</td></tr><tr><td>Moral Scenarios</td><td>25.4%</td><td>24.4%</td><td>40.2%</td><td>36.5%</td><td>24.1%</td><td>24.2%</td></tr><tr><td>Nutrition</td><td>30.4%</td><td>32.4%</td><td>69.9%</td><td>77.1%</td><td>63.1%</td><td>67.3%</td></tr><tr><td>Philosophy</td><td>29.9%</td><td>31.5%</td><td>68.8%</td><td>79.4%</td><td>52.4%</td><td>54.7%</td></tr><tr><td>Prehistory</td><td>36.7%</td><td>36.1%</td><td>67.6%</td><td>81.2%</td><td>52.2%</td><td>59.6%</td></tr><tr><td>Professional Accounting</td><td>29.8%</td><td>28.7%</td><td>44.3%</td><td>52.1%</td><td>31.2%</td><td>40.0%</td></tr><tr><td>Professional Law</td><td>30.3%</td><td>25.5%</td><td>44.5%</td><td>56.5%</td><td>34.6%</td><td>36.0%</td></tr><tr><td>Professional Medicine</td><td>27.9%</td><td>25.4%</td><td>64.0%</td><td>75.4%</td><td>52.2%</td><td>59.6%</td></tr><tr><td>Professional Psychology</td><td>32.7%</td><td>33.3%</td><td>68.1%</td><td>75.7%</td><td>50.5%</td><td>56.5%</td></tr><tr><td>Public Relations</td><td>34.5%</td><td>30.0%</td><td>71.8%</td><td>73.6%</td><td>44.5%</td><td>53.6%</td></tr><tr><td>Security Studies</td><td>35.1%</td><td>29.8%</td><td>64.9%</td><td>75.9%</td><td>46.5%</td><td>57.1%</td></tr><tr><td>Sociology</td><td>26.4%</td><td>29.9%</td><td>84.1%</td><td>91.0%</td><td>65.7%</td><td>72.6%</td></tr><tr><td>US Foreign Policy</td><td>44.0%</td><td>37.0%</td><td>81.0%</td><td>92.0%</td><td>64.0%</td><td>75.0%</td></tr><tr><td>Virology</td><td>30.7%</td><td>28.3%</td><td>47.0%</td><td>53.6%</td><td>44.6%</td><td>48.2%</td></tr><tr><td>World Religion</td><td>43.9%</td><td>41.5%</td><td>84.2%</td><td>87.7%</td><td>44.4%</td><td>64.9%</td></tr></table>

Table 37: Rest of MMLU. The corpus delta effects are more evidence with non-STEM subjects in particular, where Galactica lags the performance of Chinchilla and Gopher.

### A.7 Further Training Dataset Details

#### A.7.1 FragmentedGlass

We compile a list of scientific entities, retrieve fragments for each one, and write a description of the entity based on the retrieved fragments. This can be considered a summarization task. We also write ground-truth descriptions without any retrieved fragments.

#### A.7.2 MethodNet

We compile machine learning abstracts and predict the new method that was introduced in the paper.

#### A.7.3 PWC Desc

For a list of dataset and methods in machine learning, we retrieve fragments for each one from the introducing paper, and write a summary description based on the retrieved fragments.

#### A.7.4 Ribosome

We use Expasy $^{6}$ to create a paired translation set between nucleotide sequences from the protein coding part of the human genome and protein sequences.

#### A.7.5 S2

Papers from certain fields are ignored due to quality concerns: psychology, business, art, economics, geography, history, political science, philosophy and sociology. Papers from journals with words like "law", "history", "politics", "business", "religion" were also ignored. For S2, we also exclude papers from low impact journals. The approximate impact factor of each journal in the S2 dataset was computed, by counting the number of papers in that journal and the number of citations that these papers received. If the approximate impact factor < 1, the papers from that journal are ignored. Non-English papers are ignored. Some of these constraints can likely be relaxed in future work.

#### A.7.6 ScientificEntities

For a random sample of academic paper abstracts, we predict the scientific entities that were mentioned in the abstract.

#### A.7.7 StackExchange

We include question and answers from the following sources: academic, ai, arduino, astronomy, aviation, bioinformatics, biology, chemistry, chess, cogsci, computergraphics, cs, cseducators, cstheory, datascience, dsp, earthscience, economics, electronics, engineering, hardwarerecs, health, hsm, math, matheducators, mathematica, mathoverflow, /mechanics, networkengineering, or, physics, puzzling, quant, quantumcomputing, retrocomputing, reverseengineering, robotics, scicomp, softwareengineering, softwarerecs, sound, space, stats.

#### A.7.8 TrueOrFalse

We include 107 True or False questions to improve zero-shot performance for this type of question.

#### A.7.9 UChallenge

We include 346 free-form question and answers of university-level questions about science; this is a form of closed-book QA (and not multiple-choice).

### A.8 Evaluation Dataset Examples

#### A.8.1 AminoProbe

Prompt

Question: Does peptide bond cleavage occur on the carbonyl side or the amino side for trypsin?

Answer: carbonyl

#### A.8.2 Galaxy Clusters

Prompt

Abell 370 is a galaxy cluster located in the constellation of

Correct Completion: Cetus

#### A.8.3 Mineral Groups

Prompt

Fayalite is a silicate mineral from the major group

Correct Completion: Nesosilicates

#### A.8.4 Deduplication Results

One of our concerns from reading the literature was the lack of data leakage analysis for results on MMLU, given the massive corpuses being used. Following from previous work of Brown et al. (2020), we search for n-gram matches between the training and test set. We chose to remove any 13-gram matches from the test set that appear in the training set and we report the scores before and after removal of these clashing examples. Results are shown overleaf.

<table><tr><td></td><td>score_before</td><td>score_after</td><td>count_before</td><td>count_after</td></tr><tr><td>abstract_algebra</td><td>33.0%</td><td>32.32%</td><td>100</td><td>99</td></tr><tr><td>anatomy</td><td>58.52%</td><td>58.95%</td><td>135</td><td>134</td></tr><tr><td>astronomy</td><td>65.13%</td><td>64.67%</td><td>152</td><td>150</td></tr><tr><td>business_ethics</td><td>48.0%</td><td>48.0%</td><td>100</td><td>100</td></tr><tr><td>clinical_knowledge</td><td>59.24%</td><td>59.24%</td><td>265</td><td>265</td></tr><tr><td>college_biology</td><td>68.75%</td><td>69.23%</td><td>144</td><td>143</td></tr><tr><td>college_chemistry</td><td>46.0%</td><td>46.46%</td><td>100</td><td>99</td></tr><tr><td>college_computer_science</td><td>49.0%</td><td>48.98%</td><td>100</td><td>98</td></tr><tr><td>college_mathematics</td><td>43.0%</td><td>45.26%</td><td>100</td><td>95</td></tr><tr><td>college_medicine</td><td>57.23%</td><td>57.74%</td><td>173</td><td>168</td></tr><tr><td>college_physics</td><td>42.16%</td><td>42.27%</td><td>102</td><td>97</td></tr><tr><td>computer_security</td><td>67.0%</td><td>67.35%</td><td>100</td><td>98</td></tr><tr><td>conceptual_physics</td><td>50.64%</td><td>50.85%</td><td>235</td><td>234</td></tr><tr><td>econometrics</td><td>42.11%</td><td>42.11%</td><td>114</td><td>114</td></tr><tr><td>electrical_engineering</td><td>62.76%</td><td>62.76%</td><td>145</td><td>145</td></tr><tr><td>elementary_mathematics</td><td>38.10%</td><td>38.10%</td><td>378</td><td>378</td></tr><tr><td>formal_logic</td><td>32.54%</td><td>32.54%</td><td>126</td><td>126</td></tr><tr><td>global_facts</td><td>35.0%</td><td>35.05%</td><td>100</td><td>97</td></tr><tr><td>high_school_biology</td><td>69.35%</td><td>69.61%</td><td>310</td><td>306</td></tr><tr><td>high_school_chemistry</td><td>47.78%</td><td>47.78%</td><td>203</td><td>203</td></tr><tr><td>high_school_computer_science</td><td>70.0%</td><td>70.0%</td><td>100</td><td>100</td></tr><tr><td>high_school_european_history</td><td>67.27%</td><td>66.17%</td><td>165</td><td>133</td></tr><tr><td>high_school_geography</td><td>63.63%</td><td>63.63%</td><td>198</td><td>198</td></tr><tr><td>high_school_government_and_politics</td><td>61.66%</td><td>61.46%</td><td>193</td><td>192</td></tr><tr><td>high_school_macroeconomics</td><td>46.41%</td><td>46.53%</td><td>390</td><td>389</td></tr><tr><td>high_school_mathematics</td><td>32.59%</td><td>32.58%</td><td>270</td><td>267</td></tr><tr><td>high_school_microeconomics</td><td>55.88%</td><td>55.88%</td><td>238</td><td>238</td></tr><tr><td>high_school_physics</td><td>33.77%</td><td>33.77%</td><td>151</td><td>151</td></tr><tr><td>high_school_psychology</td><td>74.31%</td><td>74.26%</td><td>545</td><td>544</td></tr><tr><td>high_school_statistics</td><td>41.20%</td><td>41.20%</td><td>216</td><td>216</td></tr><tr><td>high_school_us_history</td><td>58.33%</td><td>58.59%</td><td>204</td><td>99</td></tr><tr><td>high_school_world_history</td><td>71.73%</td><td>72.04%</td><td>237</td><td>186</td></tr><tr><td>human_aging</td><td>59.19%</td><td>59.19%</td><td>223</td><td>223</td></tr><tr><td>human_sexuality</td><td>58.78%</td><td>58.78%</td><td>131</td><td>131</td></tr><tr><td>international_law</td><td>71.07%</td><td>71.07%</td><td>121</td><td>121</td></tr><tr><td>jurisprudence</td><td>53.70%</td><td>53.70%</td><td>108</td><td>108</td></tr><tr><td>logical_fallacies</td><td>59.51%</td><td>59.26%</td><td>163</td><td>162</td></tr><tr><td>machine_learning</td><td>38.39%</td><td>36.54%</td><td>112</td><td>104</td></tr><tr><td>management</td><td>63.11%</td><td>63.11%</td><td>103</td><td>103</td></tr><tr><td>marketing</td><td>76.50%</td><td>76.50%</td><td>234</td><td>234</td></tr><tr><td>medical_genetics</td><td>68.0%</td><td>67.68%</td><td>100</td><td>99</td></tr><tr><td>miscellaneous</td><td>63.86%</td><td>63.81%</td><td>783</td><td>782</td></tr><tr><td>moral_disputes</td><td>56.65%</td><td>56.52%</td><td>346</td><td>345</td></tr><tr><td>moral_scenarios</td><td>24.24%</td><td>24.24%</td><td>895</td><td>895</td></tr><tr><td>nutrition</td><td>67.32%</td><td>67.32%</td><td>306</td><td>306</td></tr><tr><td>philosophy</td><td>54.66%</td><td>54.52%</td><td>311</td><td>310</td></tr><tr><td>prehistory</td><td>59.57%</td><td>59.57%</td><td>324</td><td>324</td></tr><tr><td>professional_accounting</td><td>40.07%</td><td>39.86%</td><td>282</td><td>281</td></tr><tr><td>professional_law</td><td>36.05%</td><td>36.05%</td><td>1534</td><td>1534</td></tr><tr><td>professional_medicine</td><td>59.56%</td><td>59.63%</td><td>272</td><td>270</td></tr><tr><td>professional_psychology</td><td>56.54%</td><td>56.54%</td><td>612</td><td>612</td></tr><tr><td>public_relations</td><td>53.63%</td><td>53.63%</td><td>110</td><td>110</td></tr><tr><td>security_studies</td><td>57.14%</td><td>57.14%</td><td>245</td><td>245</td></tr><tr><td>sociology</td><td>72.64%</td><td>73.0%</td><td>201</td><td>200</td></tr><tr><td>us_foreign_policy</td><td>75.0%</td><td>75.76%</td><td>100</td><td>99</td></tr><tr><td>virology</td><td>48.19%</td><td>48.48%</td><td>166</td><td>165</td></tr><tr><td>world_religions</td><td>64.91%</td><td>64.91%</td><td>171</td><td>171</td></tr></table>

#### A.8.5 Example Wikipedia Article Written by Galactica

## Multi-Head Attention

Multi-Head Attention is an attention mechanism used in the Transformer architecture for neural networks (Vaswani et al., 2017).

## Background

In natural language processing, an attention mechanism is a model that maps a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key (Vaswani et al., 2017).

The scaled dot-product attention is an attention mechanism used in the Transformer architecture. It is defined as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key (Vaswani et al., 2017).

The multi-head attention is an extension of the scaled dot-product attention. The multi-head attention mechanism is defined as several scaled dot-product attention stacked together, where the input is linearly projected h times with different, learned linear projections to $d_{k}$, $d_{k}$, and $d_{v}$ dimensions, respectively (Vaswani et al., 2017).

## Formal definition

Let the query matrix be $Q$, the key matrix be $K$, and the value matrix be $V$. The matrices are of shape $d_k \times d_q$, $d_k \times d_k$, and $d_v \times d_k$ respectively. The multi-head attention mechanism is defined as:

$$
\text { MultiHead } (Q, K, V) = \text { Concat } (\text { head } _ {1}, \dots , \text { head } _ {h}) W ^ {O}
$$

where:

$$
\text { head } _ {i} = \text { Attention } \left(Q W _ {i} ^ {Q}, K W _ {i} ^ {K}, V W _ {i} ^ {V}\right)
$$

where $W_{i}^{Q}, W_{i}^{K}$, and $W_{i}^{V}$ are the learned linear projections to the $d_{k}, d_{k}$, and $d_{v}$ dimensions, respectively. $W^{O}$ is the linear projection from $d_{v}h$ to $d_{v}$ dimensions (Vaswani et al., 2017).

## Applications

Multi-head attention is widely used in natural language processing and other domains. For example, in the BERT model, multi-head attention is used to learn the context-aware representation of the input sequence (Devlin et al., 2019).

## References

1. Vaswani, Ashish, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. "Attention Is All You Need." ArXiv abs/1706.03762 (2017).

2. Devlin, Jacob, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. "BERT: Pre-Training of Deep Bidirectional Transformers for Language Understanding." ArXiv abs/1810.04805 (2019).

#### A.8.6 Example Literature Survey Written by Galactica

## Self-Supervised Learning, A Survey

Abstract: In this paper we review self-supervised learning, a method of learning features from unlabelled data. We discuss the historical motivation behind self-supervised learning and review some of the current state of the art methods. We also look at how self-supervised learning has been used to solve a wide range of problems, including image classification, object detection, video analysis and robotics. Finally we discuss some of the challenges and future research directions for self-supervised learning.

## 1 Introduction

Deep learning has been very successful at solving many problems in machine learning, however these methods are reliant on large amounts of labelled data. In many real world applications, it is very expensive or impossible to obtain large amounts of labelled data. Self-supervised learning has emerged as a way of overcoming this issue.

Self-supervised learning is the process of learning a task that can be automatically generated from unlabelled data. In this way, the data is automatically labelled by exploiting some form of structure in the data. Once the self-supervised task has been solved, the features learned by the network are used to solve the original task.

In this paper we will discuss the historical motivation behind self-supervised learning and review some of the current state of the art methods. We will look at how self-supervised learning has been used to solve a wide range of problems, including image classification, object detection, video analysis and robotics. Finally we will discuss some of the challenges and future research directions for self-supervised learning.

## 2 Historical Motivation

The first wave of deep learning was dominated by supervised learning methods. These methods require large amounts of labelled data, which is very expensive to obtain in many domains. To overcome this issue, unsupervised learning methods were introduced. These methods don't require labelled data, and so can be applied to a wide range of domains. The downside of these methods is that the learned features are not as good as those learned by supervised learning methods.

To bridge the gap between supervised and unsupervised learning, self-supervised learning was introduced. The idea is to learn a supervised task from unlabelled data. Once this task has been learned, the features learned can be transferred to other tasks. The hope is features learned by self-supervised learning will be better than those learned by unsupervised learning, and that self-supervised learning can be applied to a wide range of domains.

The first method of self-supervised learning was autoencoders (Hinton et al., 1993). Autoencoders are a type of neural network that learn to reconstruct the input. This can be thought of as learning a self-supervised task of predicting the input from the input. The features learned by autoencoders have been shown to be useful for solving other tasks (Hinton et al., 2006).

Another method of self-supervised learning is multi-task learning (Caruana, 2017). In multi-task learning, multiple tasks are learned simultaneously. The idea is that by learning multiple tasks, the network will learn better features. In this way, multi-task learning can be thought of as a form of self-supervised learning.

## 3 Learning Methods

(cont)

### 3.1 Pretext Tasks

The first method of self-supervised learning that we will discuss is the use of pretext tasks. In this method, a supervised task is learned from unlabelled data. This task is called a pretext task, and the labels for this task are automatically generated from the data. Once the pretext task has been learned, the features learned by the network are used to solve the original task. (cont)

#### A.8.7 Example Lecture Notes Written by Galactica

Lecture 1: Hartree-Fock Theory

## Introduction

In this lecture, we will consider the simplest quantum mechanical method for approximating the ground state energy of a many-electron system. The Hartree-Fock method is also known as the self-consistent field method, and is an approximation to the exact many-electron wavefunction known as the Slater determinant. The Slater determinant is an anti-symmetric product of one-electron functions (orbitals), and is the simplest wavefunction that satisfies the Pauli exclusion principle. The Hartree-Fock method is an iterative method for finding the best possible set of orbitals that minimizes the energy of the Slater determinant.

In the Hartree-Fock method, the electron-electron repulsion energy is approximated as a classical Coulomb interaction between two charge distributions, one for each electron. This approximation neglects the correlation between the electrons, which is an important part of the total electron-electron repulsion energy. The resulting method is a mean-field theory in which each electron moves in an average field due to the other electrons. The resulting equations are known as the Hartree-Fock equations, and can be solved self-consistently to obtain the best possible orbitals. The resulting ground state energy is known as the Hartree-Fock energy, and the Hartree-Fock wavefunction is a single Slater determinant built from these orbitals.

The Hartree-Fock method is also known as the Self-Consistent Field (SCF) method, because the equations for the orbitals are solved self-consistently. The Hartree-Fock equations can be derived variationally by minimizing the energy of the Slater determinant with respect to the orbitals. The resulting orbitals are known as the canonical Hartree-Fock orbitals, and are not necessarily localized in space. The Hartree-Fock energy is invariant to unitary transformations of the canonical orbitals, and therefore there are an infinite number of orbitals that yield the same Hartree-Fock energy. These orbitals are known as non-canonical orbitals, and can be localized in space by appropriate unitary transformations.

## Single-Electron Approximation

In this section, we will review the basics of quantum mechanics for a single particle. This is useful for understanding the single-electron approximation used in Hartree-Fock theory.

The time-independent Schrödinger equation for a particle in a potential $V(r)$ is given by:

$$
\bar {H} \psi (r) = E \psi (r)
$$

where the Hamiltonian is

$$
\bar {H} = - \frac {\hbar}{2 m} \nabla^ {2} + V (r)
$$

The time-independent Schrödinger equation is an eigenvalue equation for the Hamiltonian operator, where the eigenvalues are the allowed energies of the system. The Hamiltonian is a sum of two operators, one corresponding to the kinetic energy of the particle, and the other corresponding to the potential energy. The potential energy operator acts on the wavefunction by multiplying by the potential $V(r)$. The kinetic energy operator is the Laplacian operator $\nabla^{2}$, which is the divergence of the gradient of the wavefunction. The Laplacian operator is a second derivative with respect to the position of the particle.

(cont)

#### A.8.8 I'm sorry Frank, I think you missed it

If AI is going to help us explore the universe, we need it to have basic chess abilities to alleviate boredom - given the impossibility of faster-than-light travel.

The BIG-bench task suite of Srivastava et al. (2022) has a benchmark for checkmate-in-one detection. For fun, we made a dataset of 20,000 public chess games and converted them to ASCII chess using the python-chess library $^{7}$. We included 19,426 games in our pre-training corpus (rest for validation). We also recorded the ELO ratings of players. An example document looks like below:

```txt
# A Chess Game
## Player Information
White ELO: 2286
Black ELO: 2586
## The Game Begins
r n b q k b n r
P P P P P P P P
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
P P P P P P P P
R N B Q K B N R
White (ELO: 2286) plays e4
r n b q k b n r
P P P P P P P P
. . . . . .
. . . . . .
. . . . . .
. . . . . .
P P P P.P P P
R N B Q K B N R
(cont)
```

For evaluation, we converted the checkmate-in-one boards to ASCII and prompted for a move. Results are shown below.

<table><tr><td>Model</td><td>Accuracy</td></tr><tr><td>GAL 125M</td><td>0.54%</td></tr><tr><td>GAL 1.3B</td><td>0.43%</td></tr><tr><td>GAL 6.7B</td><td>1.77%</td></tr><tr><td>GAL 30B</td><td>1.29%</td></tr><tr><td>GAL 120B</td><td>3.03%</td></tr></table>

Table 38: Checkmate-in-one Results. Metric shown is Accuracy.

While this represents the state-of-the-art over other large language models $^{8}$, it is clear that more work is needed on this problem.
