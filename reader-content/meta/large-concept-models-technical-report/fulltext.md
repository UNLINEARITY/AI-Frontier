---
id: meta:large-concept-models-technical-report
title: Large Concept Models: Language Modeling in a Sentence Representation Space
source_url: https://arxiv.org/abs/2412.08821v2
source_sha256: 986cd29b5f9f49fe596073a6a5910ebf5125585008ca95ac7ed02b92851665b1
arxiv_id: 2412.08821
arxiv_version: v2
arxiv_eprint_sha256: 54d62b2c964d1fb45d798f84525f2daa33ea74661e01f155030ef081e6ae709e
arxiv_main_tex: lcm.tex
---
# Large Concept Models: Language Modeling in a Sentence Representation Space

LCM team, Loïc Barrault, Paul-Ambroise Duquenne, Maha Elbayad, Artyom Kozhevnikov, Belen Alastruey, Pierre Andrews, Mariano Coria, Guillaume Couairon, Marta R. Costa-jussà, David Dale, Hady Elsahar, Kevin Heffernan, João Maria Janeiro, Tuan Tran, Christophe Ropers, Eduardo Sánchez, Robin San Roman, Alexandre Mourachko, Safiyyah Saleem, Holger Schwenk

December 12, 2024

# 1 Introduction

Large Language models (<span class="smallcaps">LLMs</span>) are dominating current research in natural language processing, and with their recent extension to more modalities, namely images, video and speech, they seem to be considered as the de-facto technique to follow to approach human intelligence. <span class="smallcaps">LLMs</span> achieve indeed impressive performance on a large variety of tasks, such as providing detailed answers for general knowledge questions, helping in performing long document analysis, or drafting different types of messages, and writing or debugging code. Building an <span class="smallcaps">LLM</span> from scratch requires access to enormous computational resources to process ever larger amounts of data and train models, the size of which now exceeds four hundred billion parameters. Knowledge acquisition in <span class="smallcaps">LLMs</span> is heavily data-driven and extending them to more languages or modalities usually requires injecting additional (synthetic) data to cover them.

The landscape of available <span class="smallcaps">LLMs</span> can be structured into open models such as <span class="smallcaps">Llama</span>\[109\], <span class="smallcaps">Mistral</span>\[56\], <span class="smallcaps">Bloom</span>\[17\] or <span class="smallcaps">Falcon</span>\[2\], on the one hand, and closed models such as <span class="smallcaps">Gemini</span>\[40\], <span class="smallcaps">GPT</span>\[86\] or <span class="smallcaps">Claude</span>\[4\], on the other. It is striking that all these models are based on the same underlying architecture: a transformer-based, decoder-only language model, which is pretrained to predict the next token, given a long context of preceding tokens. Despite the undeniable success of <span class="smallcaps">LLMs</span> and continued progress, all current <span class="smallcaps">LLMs</span> miss a crucial characteristic of human intelligence: explicit reasoning and planning at multiple levels of abstraction. The human brain does not operate at the word level only. We usually have a top-down process to solve a complex task or compose a long document: we first plan at a higher level the overall structure, and then step-by-step, add details at lower levels of abstraction. One may argue that <span class="smallcaps">LLMs</span> are implicitly learning a hierarchical representation, but we stipulate that models with an explicit hierarchical architecture are better suited to create coherent long-form output.

Imagine a researcher giving a fifteen-minute talk. In such a situation, researchers do not usually prepare detailed speeches by writing out every single word they will pronounce. Instead, they outline a flow of higher-level ideas they want to communicate. Should they give the same talk multiple times, the actual words being spoken may differ, the talk could even be given in different languages, but the flow of higher-level abstract ideas will remain the same. Similarly, when writing a research paper or essay on a specific topic, humans usually start by preparing an outline that structures the whole document into sections, which they then refine iteratively. Humans also detect and remember dependencies between the different parts of a longer document at an abstract level. If we expand on our previous research writing example, keeping track of dependencies means that we need to provide results for each of the experiment mentioned in the introduction. Finally, when processing and analyzing information, humans rarely consider every single word in a large document. Instead, we use a hierarchical approach: we remember which part of a long document we should search to find a specific piece of information.

To the best of our knowledge, this explicit hierarchical structure of information processing and generation, at an abstract level, independent of any instantiation in a particular language or modality, cannot be found in any of the current <span class="smallcaps">LLMs</span>.

![](images/83fe67d8fcd1d708df8e5c5db41a266e9cdb0a0a6430fe593434097570ea1277.webp)

Figure 1: Left: visualization of reasoning in an embedding space of concepts (task of summarization). Right: fundamental architecture of an <span class="smallcaps">Large Concept Model</span>(<span class="smallcaps">LCM</span>). <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>⋆</mi><annotation encoding="application/x-tex">\star</annotation></semantics></math>: concept encoder and decoder are frozen.

In this work, we present a new approach which moves away from processing at the token level and closer to (hierarchical) reasoning in an abstract embedding space. This abstract embedding space is designed to be independent of the language or modality in which the content is expressed; in other words, we aim to model the underlying reasoning process at a purely semantic level, not its instantiation in a specific language. In order to verify our approach, we limit our study to two levels of abstraction: subword tokens and *concepts*. We define a *concept* as an abstract atomic idea. In practice, a concept would often correspond to a sentence in a text document, or an equivalent speech utterance. We posit that a sentence is an appropriate unit to achieve language independence, in opposition to single words. This is in sharp contrast to current <span class="smallcaps">LLMs</span> techniques which are heavily English centric and token based.

Our fundamental idea could be based on any fixed-size sentence embedding space for which an encoder and decoder are available. In particular, we could aim to train a new embedding space specifically optimized to our reasoning architecture. In this work, we chose an existing and freely available sentence embedding, named <span class="smallcaps">SONAR</span>\[35\]. <span class="smallcaps">SONAR</span> supports text input and output in 200 languages, speech input in <span class="smallcaps">76</span> languages, and speech output in English. We discuss the constraints and impact of this choice in Section 2.1, and share some ideas on alternative embedding spaces in Section 6.

Figure 1-left visualizes reasoning in an embedding space with the example of a summarization task, which is materialized by a function on the embedding space, mapping five concept representations into two. Figure 1-right summarizes the overall architecture and processing flow. The input is first segmented into sentences, and each one is encoded with <span class="smallcaps">SONAR</span> to achieve a sequence of concepts, *i.e.,* sentence embeddings. This sequence of concepts is then processed by a **<span class="smallcaps">Large Concept Model</span>(<span class="smallcaps">LCM</span>)** to generate at the output a new sequence of concepts. Finally, the generated concepts are decoded by <span class="smallcaps">SONAR</span> into a sequence of subwords. The encoder and decoder are fixed and are not trained. It is important to highlight that the unchanged sequence of concepts at the output of the <span class="smallcaps">LCM</span> can be decoded into other languages or modalities without performing again the whole reasoning process. In the same spirit, a particular reasoning operation such as summarization can be performed in a zero-shot setting on input in any language or modality, since it solely operates on concepts. To summarize, the <span class="smallcaps">LCM</span> neither has information on the input language or modality nor generates output in a particular language or modality. We explore multiple architectures to train the <span class="smallcaps">LCM</span>, in particular several variants of diffusion. Finally, we envision an additional level of abstraction beyond concepts which could correspond to a short description of a paragraph or small section. In Section 4.3 we report initial ideas on how conditioning and predicting such higher-level representations can improve consistency of output generated by an <span class="smallcaps">LCM</span>.

To some extent, the <span class="smallcaps">LCM</span> architecture resembles the <span class="smallcaps">Jepa</span> approach \[63\] that also aims to predict the representation of the next observation in an embedding space. However, unlike <span class="smallcaps">Jepa</span> that places more emphasis on learning a representation space in a self-supervised way, the <span class="smallcaps">LCM</span> focuses on accurate prediction in the existing embedding space.

The mains characteristics of our generic <span class="smallcaps">Large Concept Model</span> approach are as follows:

- **Reasoning at an abstract language- and modality-agnostic level beyond tokens:**

  - We model the underlying reasoning process, not its instantiation in a particular language.

  - The <span class="smallcaps">LCM</span> can be trained, i.e. acquire knowledge, on all languages and modalities at once, promising scalability in an unbiased way.

- **Explicit hierarchical structure:**

  - Better readability of long-form output by a human.

  - Facilitates local interactive edits by a user.

- **Handling of long context and long-form output:**

  - The complexity of a vanilla transformer model increases quadratically with the sequence length. This makes handling of large context windows challenging and several techniques have been developed to alleviate this problem, *e.g.,* sparse attention \[21\] or LSH attention \[61\]. Our <span class="smallcaps">LCM</span> operates on sequences which are at least an order of magnitude shorter.[^1]

- **Unparalleled zero-shot generalization:**

  - Independently of the language or modality the <span class="smallcaps">LCM</span> is pre-trained and fine-tuned on, it can be applied to any language and modality supported by the <span class="smallcaps">SONAR</span> encoders, without the need of additional data or fine-tuning. We report results for multiple languages in the text modality.

- **Modularity and extensibility:**

  - Unlike multimodal <span class="smallcaps">LLMs</span> that can suffer from modality competition \[1, 18\], concept encoders and decoders can be independently developed and optimized without any competition or interference.

  - New languages or modalities can be easily added for an existing system.

The goal of this paper is to provide a proof of concept of this high-level vision of an alternative architecture to current best practice in language modeling. In the next section we present the main design principles of our models and discuss several variants to build and train a <span class="smallcaps">Large Concept Model</span>. We discuss several designs to implement diffusion approaches with concept embeddings and carefully study noise scheduling. This section is completed by a compute complexity comparison with token-based <span class="smallcaps">LLMs</span>. Section 3 is dedicated to the analysis of a larger 7B parameter model. We discuss challenges when instruction fine-tuning this model on multiple generative tasks, and provide a comparison with existing <span class="smallcaps">LLMs</span> of comparable size. The paper concludes with a discussion of related work, the current limitations and perspectives of our approach.

To foster research in this area, we make our <span class="smallcaps">LCM</span> training code[^2] as well as SONAR encoders and decoders[^3] for up to 200 languages and multiple modalities freely available.

# 2 Main Design Principles

In this section, we outline the main design principles of the <span class="smallcaps">LCM</span>. We first describe the <span class="smallcaps">SONAR</span> embedding space with its encoders and decoders. Then, we discuss details of data preparation, namely sentence segmentation *i.e.,* how we split long documents into sentences. And finally, we describe in details the different versions of <span class="smallcaps">LCMs</span> introduced in this work.

## 2.1 The <span class="smallcaps">SONAR</span> embedding space

The motivation of this work is to perform reasoning at a higher conceptual level than tokens. This requires an embedding space which is highly semantic. We chose <span class="smallcaps">SONAR</span> since it achieves best performance on several semantic similarity metrics like `xsim` or `xsim++`\[20\], and it was successfully used in large-scale bitext mining for translation \[99\].

![](images/c9f107c8aa4a8f9b39d21142bbad13c49cd0cdf0ab6d3b7958387c42bce187bb.webp)

Figure 2: Encoder/decoder bottleneck architecture to train the <span class="smallcaps">SONAR</span> text embeddings (right part of figure). Teacher-student approach to extend <span class="smallcaps">SONAR</span> to the speech modality (left part).

The <span class="smallcaps">SONAR</span> text embedding space was trained as an encoder/decoder architecture, with a fixed-size bottleneck instead of cross-attention (see Figure 2). The criterion combines a machine translation objective for 200 languages into and out of English, denoising auto-encoding and an explicit MSE loss at the embedding bottleneck layer. Once the text embedding space was trained, a teacher-student approach was applied to extend the <span class="smallcaps">SONAR</span> space to the speech modality. More details on the architecture and training procedure can be found in Duquenne et al. \[35\], and detailed speech recognition and translation results in the appendix of Seamless Communication et al. \[98\].

<table>
<caption>Table 1: Comparison of language and modality coverage for several <span class="smallcaps">LLMs</span> and our <span class="smallcaps">LCM</span> operating on the <span class="smallcaps">SONAR</span> embedding space. <span class="smallcaps">SONAR</span> has an experimental support for American Sign Language (ASL) which is not used in this paper. </caption>
<tbody>
<tr>
<td style="text-align: right;"></td>
<td colspan="2" style="text-align: center;">Text</td>
<td colspan="2" style="text-align: center;">Speech</td>
<td colspan="2" style="text-align: center;">Image</td>
<td colspan="2" style="text-align: center;">Video</td>
</tr>
<tr>
<td style="text-align: right;">Model</td>
<td style="text-align: center;">Input</td>
<td style="text-align: center;">Output</td>
<td style="text-align: center;">Input</td>
<td style="text-align: center;">Output</td>
<td style="text-align: center;">Input</td>
<td style="text-align: center;">Output</td>
<td style="text-align: center;">Input</td>
<td style="text-align: center;">Output</td>
</tr>
<tr>
<td style="text-align: right;"><span class="smallcaps">Gemini</span></td>
<td style="text-align: center;">47</td>
<td style="text-align: center;">47</td>
<td style="text-align: center;">62</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: right;"><span class="smallcaps">GPT</span></td>
<td style="text-align: center;">85</td>
<td style="text-align: center;">85</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">?</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: right;"><span class="smallcaps">Claude</span></td>
<td style="text-align: center;">37</td>
<td style="text-align: center;">37</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: right;"><span class="smallcaps">Bloom</span></td>
<td style="text-align: center;">46</td>
<td style="text-align: center;">46</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: right;"><span class="smallcaps">Llama</span> 3-400B</td>
<td style="text-align: center;">8</td>
<td style="text-align: center;">8</td>
<td style="text-align: center;">34</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: right;"><span class="smallcaps">LCM</span>-<span class="smallcaps">SONAR</span></td>
<td style="text-align: center;">200</td>
<td style="text-align: center;">200</td>
<td style="text-align: center;"><span class="smallcaps">76</span></td>
<td style="text-align: center;">1</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">(ASL)</td>
<td style="text-align: center;"></td>
</tr>
</tbody>
</table>

Our <span class="smallcaps">LCM</span> operates directly on <span class="smallcaps">SONAR</span> concepts embeddings, hence, it can perform reasoning on all supported languages and modalities. Table 1 compares the language coverage of several other <span class="smallcaps">LLMs</span>. The <span class="smallcaps">LCM</span> supports substantially more languages than other models, in particular many low-resource languages. In addition to the text modality, <span class="smallcaps">SONAR</span> supports <span class="smallcaps">76</span> languages for speech input and speech output in English. We have also developed an experimental encoder for American Sign language (ASL). All these encoders and decoders are freely available.[^4] Exact listings of the supported languages can be found in the <span class="smallcaps">SONAR</span> GitHub repository.

## 2.2 Data preparation

To train and evaluate the <span class="smallcaps">LCM</span>, we need to convert raw text datasets into a sequence of <span class="smallcaps">SONAR</span> embeddings, each one corresponding to a sentence. Dealing with large text corpora presents several practical limitations. First, the precise segmentation of a text into sentences can be challenging due to the presence of errors, specific formatting issues or any other sources of noise. This requires us to apply robust automatic text segmentation techniques. Second, some sentences (even well formed) can be very long and complex, which might negatively impact the quality of the encoded <span class="smallcaps">SONAR</span> embeddings. This is particularly prevalent for texts in the scientific domain. In the following, we discuss strategies for sentence segmentation and how they affect the <span class="smallcaps">SONAR</span> encoding.

#### Sentence segmentation analysis

We have identified two potential sentence segmentation techniques; as we are exploring multilingual data, we focus on sentence segmenters with a large language coverage:

1.  SpaCy segmenter(<span class="smallcaps">SpaCy</span>) \[51\] is a well established multilingual NLP toolkit that provides a rule-based approach to sentence segmentation. <span class="smallcaps">SpaCy</span> is thoroughly tested for high-resource languages.

2.  Segment any Text (<span class="smallcaps">SaT</span>) \[77, 38\] offers a suite of models and adapters that predict sentence boundaries at the token level. <span class="smallcaps">SaT</span> is designed to be resilient to perturbations, particularly avoiding the over-reliance on punctuation and capitalization. This is valuable in domains where these conventional markers are often missing. The quality of <span class="smallcaps">SaT</span>’s segmentation is however dependent on the choice of an “appropriate” split probability threshold.

We additionally customize both methods by incorporating a maximum sentence length cap in characters. We refer to these extensions by <span class="smallcaps">SpaCy</span> Capped and <span class="smallcaps">SaT</span> Capped. Long sentences are broken down into smaller, logically coherent fragments using a rule-based approach based on punctuation marks for <span class="smallcaps">SpaCy</span>. For <span class="smallcaps">SaT</span>, we leverage the provided splitting probability estimates to identify the next best potential split.

To measure the efficacy of a given segmenter, we evaluate the quality of the reconstructed sentences with <span class="smallcaps">AutoBLEU</span>. It is defined as a <span class="smallcaps">BLEU</span> score \[87\] comparing the decoded text from a <span class="smallcaps">SONAR</span> vector after encoding a segment, to the the reference segment. A good segmentation will yield segments that can be encoded and then decoded without loss of signal, and thus score a higher <span class="smallcaps">AutoBLEU</span>.

For this analysis, we sample 10k documents from our pretraining datasets, representing approximately 500k sentences. The documents are processed with each segmenter, the sentences are encoded then decoded and the <span class="smallcaps">AutoBLEU</span> score is calculated. We stratified the results based on the lengths of the original sentences.

![](images/6a9a9f58a66fea3bde30addff8428e95057f8975d771605e6cf556725b31d85f.webp)

Figure 3: **Segmenters quality.** Average Auto-BLEU scores for different sentence segmentation methods depending on sentence length, for both out of the box (left) and capped implementations (right).

As illustrated in Figure 3 and with a capping at 200 characters, the <span class="smallcaps">SaT</span> Capped method demonstrates a slight but consistent advantage over <span class="smallcaps">SpaCy</span> Capped. Both out-of-the-box segmenters, however, exhibit significant under-performance across all sentence lengths. This lower performance is especially pronounced for sentences exceeding 250 characters, underscoring the limitations of using the segmenters without capping.

Accordingly, we prepare the <span class="smallcaps">LCM</span> training data with <span class="smallcaps">SaT</span> Capped. We discuss in Section A technical and engineering challenges faced when handling large amounts of <span class="smallcaps">SONAR</span> embeddings.

## 2.3 <span class="smallcaps">Large Concept Model</span> variants

The design of the <span class="smallcaps">LCM</span> is driven by the need to conditionally generate a continuous sentence embedding. This obviously contrasts with how current <span class="smallcaps">LLMs</span> work, *i.e.,* estimating a probability distribution over a vocabulary of discrete tokens. A straightforward way of solving the task is to train a transformer model to generate an embedding with the objective of minimizing the MSE loss (see Section 2.3.1). However, a given context may have many plausible, yet semantically different, continuations. The model should thus be able to learn a conditional probability distribution over the continuous embedding of the next sentence.

There is a large body of work in computer vision aiming to learn such conditional probability distributions over continuous data \[29, 95\]. Models like Dall-E 3 \[16\] or Imagen Video \[50\] use a diffusion process to generate an image or video from a text prompt. Many different real images may satisfy the same input prompt, hence the model has to learn a probability distribution over continuous pixel data. This motivates the exploration of diffusion models for sentence embedding generation. Two variants are presented in Section 2.3.3 and Section 2.3.4. Another prevalent take on continuous data generation consists of quantizing said data to ultimately model with discrete units; we explore <span class="smallcaps">LCM</span> modeling with quantization in Section 2.3.5.

### 2.3.1 <span class="smallcaps">Base-LCM</span>

![](images/75699cf80491b77fe3717fe292eece0b5f824bf8abcc3ccdea6db33a8ef68930.webp)

Figure 4: **The<span class="smallcaps">Base-LCM</span>.** Illustration of the <span class="smallcaps">Base-LCM</span>. At its core is a standard decoder-only Transformer surrounded with a <span class="math inline">$\prenet$</span> and a <span class="math inline">$\postnet$</span>.

Our baseline architecture for next-concept prediction is a standard decoder-only Transformer that transduces a sequence of preceding concepts (read sentence embeddings) into a sequence of future ones. As illustrated in Figure 4, the <span class="smallcaps">Base-LCM</span> is equipped with a “$\postnet$” and a “$\prenet$”. The $\prenet$ normalizes the input <span class="smallcaps">SONAR</span> embeddings and maps them to the model’s hidden dimension ${\textnormal{d}}_\text{model}$. $$\begin{align}
\prenet({\mathbf{x}}) &= \normalize({\mathbf{x}}) {\mathbf{W}}_\text{pre}^t + {\mathbf{b}}_\text{pre}, \\
\postnet({\mathbf{x}}) &= \denormalize\left({\mathbf{x}}{\mathbf{W}}_\text{post}^t + {\mathbf{b}}_\text{post}\right), \\
\end{align}$$ where ${\mathbf{W}}_\text{post}\in\mathbb R^{{\textnormal{d}}_\text{\textsc{SONAR}}\times {\textnormal{d}}_\text{model}}$, ${\mathbf{b}}_\text{post} \in \mathbb R^{{\textnormal{d}}_\text{\textsc{SONAR}}}$, ${\mathbf{W}}_\text{pre}\in\mathbb R^{{\textnormal{d}}_\text{model}\times {\textnormal{d}}_\text{\textsc{SONAR}}}$ and ${\mathbf{b}}_\text{pre} \in \mathbb R^{{\textnormal{d}}_\text{model}}$.

In order to learn the maps “$\normalize$” and its inverse “$\denormalize$” we fit a robust scaler to a set of randomly sampled <span class="smallcaps">SONAR</span> vectors from different corpora and domains of text data. This scaler removes the median statistics and scales the data according to the interquartile range (IQR). $$\begin{align}
\normalize({\mathbf{x}}) = \frac{{\mathbf{x}}- {\bm{\mu}}}{{\bm{\sigma}}}, \quad
\denormalize({\mathbf{x}}) = {\bm{\mu}}+ {\bm{\sigma}}{\mathbf{x}}.
\end{align}$$

The <span class="smallcaps">Base-LCM</span> is trained on the semi-supervised task of next concept prediction, that is, the model predicts the next concept $\hat{\mathbf{x}}_n$ and its parameters ${\bm{\theta}}$ are optimized to regress the ground truth next concept (${\mathbf{x}}_n$). $$\begin{align}
  \hat{\mathbf{x}}_n =  f({\mathbf{x}}_{<n}; {\bm{\theta}}),\quad \mse(\hat{\mathbf{x}}_n, {\mathbf{x}}_n) = \|\hat {\mathbf{x}}_n - {\mathbf{x}}_n\|^2.
\end{align}$$ Given a data distribution ${\textnormal{q}}$ of documents (sequences of concepts), the training loss is evaluated as: $$\begin{align}
\mathcal L_\textsc{Base-LCM}({\bm{\theta}}) = \mathbb E_{{\mathbf{x}}\sim q}\Big[\sum_{n=1}^{|{\mathbf{x}}|} \mse\left(f({\mathbf{x}}_{<n}; {\bm{\theta}}), {\mathbf{x}}_n\right)\Big].
\end{align}$$

In order to enable the generation of variable length documents at inference time, we suffix training documents with the sentence “End of text.”. Similar to any sentence in the document, this special suffix will be encoded with <span class="smallcaps">SONAR</span>. This means that ${\mathbf{x}}_{|{\mathbf{x}}|} = \overrightarrow{\text{eot}} \coloneqq\encode(\text{"End of text."})$. During inference, we implement two main early stopping mechanisms: the first one measures the similarity of the generated embedding $\hat{\mathbf{x}}_n$ to $\overrightarrow{\text{eot}}$ and stops if the cosine similarity exceeds a threshold $s_\text{eot}$. The second mechanism compares the newly generated embedding $\hat{\mathbf{x}}_n$ to the previous generation $\hat{\mathbf{x}}_{n-1}$ and stops if their cosine similarity is higher than a threshold $s_\text{prev}$. We set both $s_\text{eot}$ and $s_\text{prev}$ to 0.9.

### 2.3.2 Diffusion-based <span class="smallcaps">LCM</span>

Diffusion-based <span class="smallcaps">LCMs</span> are generative latent variable models that learn a model distribution ${\textnormal{p}}_{\bm{\theta}}$ approximating a data distribution ${\textnormal{q}}$. Similar to the <span class="smallcaps">Base-LCM</span>, we model the diffusion <span class="smallcaps">LCMs</span> as auto-regressive models that generate concepts in a document, one at a time. The model distribution is thus expressed at each position $n$ of the sequence as ${\textnormal{p}}_{\bm{\theta}}({\mathbf{x}}^{}_{n} | {\mathbf{x}}^{}_{<n})$ *i.e.,* the generation of the next concept is conditioned on the preceding context.

In what follows we use a superscript for the denoising/diffusion step ($t\in[0, 1]$) and a subscript ($n$) for indexing the sequence of concepts. We simplify for a given $n$ the conditional model distribution ${\textnormal{p}}_{\bm{\theta}}({\mathbf{x}}^{0}_{n} | {\mathbf{x}}^{0}_{<n})$ as ${\textnormal{p}}_{\bm{\theta}}({\mathbf{x}}^{0}_{})$, and the conditional data distribution ${\textnormal{q}}({\mathbf{x}}^{0}_{n}|{\mathbf{x}}^{0}_{<n})$ as ${\textnormal{q}}({\mathbf{x}}^{0}_{})$.

Diffusion models involve two processes: a *forward* noising process and a *reverse* denoising process \[49, 102\]:

#### Forward process and noise schedule

The forward process is a Gaussian diffusion process characterized by the marginal distribution ${\textnormal{q}}({\mathbf{x}}^{t}_{}|{\mathbf{x}}^{0}_{})$, given for every timestep $t \in [0,1]$ as: $$\begin{align}
    {\textnormal{q}}({\mathbf{x}}^{t}_{}|{\mathbf{x}}^{0}_{}) \coloneqq\mathcal N(\alpha_t{\mathbf{x}}^{0}_{}, \sigma_t^2{\mathbf{I}}).
\end{align}$$ With the reparameterization trick, we can sample from this marginal distribution via: $$\begin{align}
    {\mathbf{x}}^{t}_{} = \alpha_t{\mathbf{x}}^{0}_{} + \sigma_t{\bm{\epsilon}}\quad\text{where } {\bm{\epsilon}}\sim\mathcal N({\mathbf{0}}, {\mathbf{I}})
\end{align}$$ We use a variance-preserving forward process \[58\] for which we have: $$\begin{align}
    \alpha_t^2 = \sigmoid(\lambda_t), \quad
    \quad \sigma_t^2 = \sigmoid(-\lambda_t) = 1 - \sigmoid(\lambda_t), \quad
    \quad \lambda_t = \log\left({\alpha_t^2}/{\sigma_t^2}\right),
\end{align}$$ where $\lambda_t$ is the log signal-to-noise ratio (log-SNR) for timestep $t$.

The noise schedule is a strictly monotonically decreasing function $f_\lambda$ that maps from the timestep $t\in[0,1]$ to a log-SNR level: $\lambda_t = f_\lambda(t)$.

It is common in previous work to also define the noise schedule based on a discrete variance schedule $(\beta_0, \ldots, \beta_T)$. This stems from the formulation of the forward process as a discrete-time Markov chain that gradually adds Gaussian noise to the data according to said variance schedule: $$\begin{align}
    {\textnormal{q}}({\mathbf{x}}^{1\ldots {\textnormal{T}}}_{} | {\mathbf{x}}^{0}_{}) \coloneqq\prod_{t=1}^{\textnormal{T}}{\textnormal{q}}({\mathbf{x}}^{t}_{} | {\mathbf{x}}^{t-1}_{}),\quad 
    {\textnormal{q}}({\mathbf{x}}^{t}_{} | {\mathbf{x}}^{t-1}_{}) \coloneqq\mathcal N({\mathbf{x}}^{t}_{};\sqrt{1-\beta_t}{\mathbf{x}}^{t-1}_{},\beta_t{\mathbf{I}}),
\end{align}$$ where to simplify the notation, ${\mathbf{x}}^{t}_{}$ is short for ${\mathbf{x}}^{t/T}_{}$ as the timesteps are now discretized.

From the variance schedule $(\beta_t)_t$, the noise schedule can be expressed as: $$\begin{align}
    \alpha_t^2 =\prod_{s=1}^t (1-\beta_s).
\end{align}$$

Following Kingma and Gao \[60\], for any given noise schedule, we visualize the distribution over noise levels $p(\lambda) = -dt/d\lambda$ in order to characterize how much time we are spending at every noise level during training.

In this work, we consider three types of noise schedules:

The schedule formulated in Nichol and Dhariwal \[82\] as: $$\begin{align}
\alpha_t^2 = f(t)/f(0), \text{where } f(t) = \cos^2\left(\frac{t+s}{1+s}.\frac\pi2\right), \text{ where } s=0.008.
\end{align}$$

The schedule introduced in Ho et al. \[49\] where the variances $(\beta_t)_t$ are set to constants increasing quadratically from $\beta_0$ to $\beta_1$. $$\begin{align}
\beta_{t/{\textnormal{T}}} = \left(\sqrt{\beta_0} + \frac{t}{{\textnormal{T}}}.\left(\sqrt{\beta_1} - \sqrt{\beta_0}\right)\right)^2.
\end{align}$$

We introduce in this work, the *sigmoid* schedule as a means to study the impact of the SNR distribution on the training of our models. The schedule is parametrized by two hyper-parameters ($\gamma, \delta)$ and is defined as: $$\begin{align}
    \alpha_t^2 = f(t)/f(0),\text{ where } f(t) = \sigmoid\left(\delta - \gamma \logit(t)\right),
\end{align}$$ where “$\sigmoid$” is the sigmoid function $\sigmoid x\mapsto e^x / (e^x+1)$ and “$\logit$” its inverse function $\logit: x\mapsto \log(x/(1-x))$. The hyper-parameter $\gamma$ controls the scale of the log-SNR distribution $p(\lambda)$ and $\delta$ its center (see Figure 5).

In all our experiments, we follow Lin et al. \[71\] and rescale the variance schedule $(\beta_1, \ldots \beta_T)$ to enforce zero terminal SNR *i.e.,*$\beta_{\textnormal{T}}=1$.

![](images/69303e5e4918fc32b69db7b53675da86596d03b9493b7081fcd3064b4fdebd5c.webp)

Figure 5: **Noise schedules.** Illustrations of the different noise schedules explored in this work. Our default schedule being cosine. Quadratic-1 is characterized by <span class="math inline">$(\beta_0=0.001, \beta_{\textnormal{T}}=0.0012)$</span> and Quadratic-2 by <span class="math inline">$(\beta_0=0.02, \beta_{\textnormal{T}}=0.022)$</span> For each schedule we visualize the curve of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><msub><mi>α</mi><mi>t</mi></msub><msub><mo stretchy="false" form="postfix">)</mo><mi>t</mi></msub></mrow><annotation encoding="application/x-tex">(\alpha_t)_t</annotation></semantics></math> (see Equation 8), the curve of the log-SNR and the associated distribution over noises levels <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi><mo stretchy="false" form="prefix">(</mo><mi>λ</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">p(\lambda)</annotation></semantics></math> [60].

#### Reverse process and objective function

The joint distribution of the diffusion model ${\textnormal{p}}_{\bm{\theta}}({\mathbf{x}}^{0\ldots 1}_{})$ is called the reverse process and is defined as a Markov chain with learned Gaussian transitions starting at ${\textnormal{p}}({\mathbf{x}}^{1}_{})=\mathcal N({\mathbf{0}}, {\mathbf{I}})$. In its discretized form: $$\begin{align}
    {\textnormal{p}}_{\bm{\theta}}({\mathbf{x}}^{0:{\textnormal{T}}}_{}) &\coloneqq{\textnormal{p}}({\mathbf{x}}^{{\textnormal{T}}}_{})\prod_{t=1}^{\textnormal{T}}{\textnormal{p}}_{\bm{\theta}}({\mathbf{x}}^{t-1}_{}|{\mathbf{x}}^{t}_{}), \qquad
    {\textnormal{p}}_{\bm{\theta}}({\mathbf{x}}^{t-1}_{}|{\mathbf{x}}^{t}_{}) \coloneqq\mathcal N({\mathbf{x}}^{t-1}_{}; {\bm{\mu}}_{\bm{\theta}}({\mathbf{x}}^{t}_{}, t), {\mathbf{\Sigma}}_{\bm{\theta}}({\mathbf{x}}^{t}_{}, t)),
\end{align}$$ where ${\bm{\mu}}_{\bm{\theta}}$ and ${\mathbf{\Sigma}}$ are predicted statistics. ${\mathbf{\Sigma}}$ is set to to the constant $\sigma_t^2{\mathbf{I}}$ (matching the transitions of the forward process). ${\bm{\mu}}_{\bm{\theta}}$ can be decomposed into a linear combination of ${\mathbf{x}}^{t-1}_{}$ and a noise approximation model ${\bm{\epsilon}}_{\bm{\theta}}$. This prediction method is dubbed ${\bm{\epsilon}}$-prediction \[49, 82, 83\]. In this work we adopt ${\mathbf{x}}^{0}_{}$-prediction *i.e.,* we predict the noiseless state and optimize the simple reconstruction loss: $$\begin{align}
    \mathcal{L}({\bm{\theta}}) \coloneqq\mathbb E_{t\sim\mathcal U(0,1)} \big[\omega(t) \mathcal{L}(t, {\bm{\theta}})\big],\quad
    \mathcal{L}(t, {\bm{\theta}}) \coloneqq\mathbb E_{{\mathbf{x}}^{0}_{}, {\bm{\epsilon}}} \Bigl[\big\| {\mathbf{x}}^{0}_{} - {\bm{\mu}}_{\bm{\theta}}(\alpha_t{\mathbf{x}}^{0}_{} + \sigma_t{\bm{\epsilon}}, t) \big\|_2^2\Bigr].
\end{align}$$ Different weighting strategies for the reconstruction loss were proposed in the literature \[49, 97, 44\]. In this work, we default to the simple reconstruction loss ($\omega(t)=1,\;\forall t)$ and we experiment with a clamped-SNR weighting strategy: $$\begin{align}
    \omega(t) = \max(\min(\exp(\lambda_t), \lambda_{\max}), \lambda_{\min}), \, \lambda_t = \log(\alpha_t^2/\sigma_t^2),
\end{align}$$ which is a generalization of Salimans and Ho \[97\]’s truncated-SNR weighting and Hang et al. \[44\]’s min-SNR strategy where the SNR is clamped between a min- and max-value $\lambda_{\min}$ and $\lambda_{\max}$.

Additionally, we consider a weighting strategy that factors in the quality of the sample ${\mathbf{x}}^{0}_{}$. We use as sample weight a scalar $\omega({\mathbf{x}}^{0}_{})\in [0,1]$ correlated with the sample’s fragility score *i.e.,* how easy it is to reconstruct a noised sample (see Section 2.5.2). Fragile samples will be assigned a smaller weight and thus contribute less to the objective function. $$\begin{align}
\mathcal{L}_{\fragility}({\bm{\theta}}) &\coloneqq\mathbb E_{t\sim\mathcal U(0,1), {\mathbf{x}}^{0}_{}, {\bm{\epsilon}}} 
\Bigl[\omega({\mathbf{x}}^{0}_{})~\big\| {\mathbf{x}}^{0}_{} - {\bm{\mu}}_{\bm{\theta}}(\alpha_t{\mathbf{x}}^{0}_{} + \sigma_t{\bm{\epsilon}}, t) \big\|_2^2\Bigr],
\\
\omega({\mathbf{x}}^{0}_{}) &= \sigmoid(a ~\fragility({\mathbf{x}}^{0}_{}) + b),
\end{align}$$ where $a < 0$ and $b$ are hyper-parameters to tune.

#### Classifier-free diffusion guidance for the <span class="smallcaps">LCM</span>

Classifier-free diffusion guidance \[48\] consists of jointly training a conditional and an unconditional diffusion model. The resulting conditional and unconditional score estimates are combined at inference time to achieve a trade-off between sample quality and diversity. This combined score is defined as follows: $$\begin{align}
    \nabla_x \log_{\gamma} p(x|y) = (1-\gamma)\nabla_x \log p(x) + \gamma \nabla_x \log p(x|y),
\end{align}$$ where ${\mathbf{y}}$ is the conditioning variable, in our case the sequence of preceding embeddings $({\mathbf{x}}^{}_{1}, \ldots {\mathbf{x}}^{}_{n-1})$ when denoising ${\mathbf{x}}^{}_{n}$.

The hyper-parameter $\gamma$ controls the contribution of the conditional score; For $\gamma= 0$, this is equivalent to an unconditional model, and for $\gamma = 1$, it is a fully conditional model. In practice for vision models, $\gamma$ is set to a value greater than 1, thus amplifying the signal from the conditioning model.

#### Inference

At inference time, the reverse process is applied. ${\mathbf{x}}^{{\textnormal{T}}}_{}$ is obtained by sampling a random noise from ${\textnormal{p}}({\mathbf{x}}^{{\textnormal{T}}}_{})=\mathcal{N}({\mathbf{0}}, {\mathbf{I}})$, and is then iteratively denoised by taking steps in the direction of the score function (*i.e.,* the direction in which the log-likelihood increases fastest). Additional noise is added during the process in order to avoid falling down into modes of the distribution.

Practically, we start from ${\mathbf{x}}^{{\textnormal{T}}}_{} \sim\mathcal{N}({\mathbf{0}}, \sigma_\text{init}^2{\mathbf{I}})$ and find that the quality of the sampled output is sensitive to the initial noise scale $\sigma_\text{init}$.

Although we train the model on a large number of discretized timesteps, *e.g.,*${\textnormal{T}}{=}100$, we only generate with a smaller number of steps, *e.g.,*${\textnormal{S}}{=}40$, at inference via accelerated generation processes \[102\]. We select the sample steps following the trailing method of  Lu et al. \[75\] as it is found to be more efficient for smaller steps ${\textnormal{S}}$ \[71\]. That is we generate along the sampled steps $(\tau_1, \ldots \tau_{\textnormal{S}})= \textrm{round}(\textrm{flip}(\textrm{arange}({\textnormal{T}}, 0, -{\textnormal{T}}/{\textnormal{S}})))$. During inference, we employ the classifier-free guidance rescaling technique of Lin et al. \[71\] proven to alleviate the image over-exposure problem encountered in image synthesis diffusion models as the terminal SNR approaches zero. We denote with $g_\text{scale}$ and $g_\text{rescale}$ the guidance scale and guidance rescale factors used at inference.

Following Ning et al. \[84\], we perform Epsilon-scaling at inference time as it is shown to alleviate the exposure bias problem in diffusion models. In its simplified version, this is a training-free method that consists of scaling down the over-predicted magnitude of error by a scalar $\lambda_\text{eps}$.

We describe in Section 2.3.3 and Section 2.3.4 two variants of diffusion <span class="smallcaps">LCM</span>: <span class="smallcaps">One-Tower</span> and <span class="smallcaps">Two-Tower</span>.

![](images/cf86bfbd0015fc4930175f26fb15e861b8da369e5e2f8424780761a7fb5736b6.webp)

Figure 6: **Inference with diffusion-based <span class="smallcaps">LCMs</span>.** In the left-hand side, an illustration of the <span class="smallcaps">One-Tower</span><span class="smallcaps">LCM</span> and on the right-hand side an illustration of the <span class="smallcaps">Two-Tower</span><span class="smallcaps">LCM</span>.

![](images/266366e90c189b784afa7eadb3757dfb0dc7dccafba3716410cf574861b364af.webp)

Figure 7: **Training of <span class="smallcaps">One-Tower</span> diffusion <span class="smallcaps">LCM</span>.** Interleaving the clean and noisy embeddings and sampling different diffusion timesteps allows for efficient training.

### 2.3.3 <span class="smallcaps">One-Tower</span> Diffusion <span class="smallcaps">LCM</span>

This model, depicted in the left panel of Figure 6, consists of a single transformer backbone whose task is to predict the clean next sentence embedding ${\mathbf{x}}^{0}_{n}$ given a noisy input ${\mathbf{x}}^{t}_{n}$, conditioned on previous clean sentence embeddings ${\mathbf{x}}^{0}_{<n}$. During training, self-attention can be dropped with a certain probability for unconditional training. This enables classifier-free guidance at inference time (see Section 2.3.2 for details).

Each input embedding is concatenated with the corresponding diffusion timestep embedding. The learned position embeddings are added to the input vectors prior to being fed to <span class="smallcaps">LCM</span>. The backbone utilizes a causal multi-head self-attention.

For efficient training, the model is trained to predict each and every sentence in a document at once. As depicted in Figure 7, during the diffusion process, the model attends to the clean sentences in the context using causal multi-head attention layers. The input is specially prepared by interleaving the noisy (blue) and clean (light blue) sentence embeddings, and the attention mask is prepared accordingly to only attend to the clean sentence embeddings (gray arrows).

### 2.3.4 <span class="smallcaps">Two-Tower</span> Diffusion <span class="smallcaps">LCM</span>

This model, depicted in the right panel of Figure 6, separates the encoding of the preceding context from the diffusion of the next embedding. A first model, labeled *contextualizer*, takes as input the context vectors $x_{<n}$ and encodes them causally *i.e.,* we apply a decoder-only Transformer with causal self-attention. The outputs of the contextualizer are then fed to a second model dubbed *denoiser*, which predicts the clean next sentence embedding ${\mathbf{x}}^{0}_{n}$ by iteratively denoising the latent ${\mathbf{x}}^{1}_{n} \sim \mathcal N({\mathbf{0}}, {\mathbf{I}})$. The denoiser consists of a stack of Transformer blocks with cross-attention block to attend over the encoded context. Both the denoiser and the contextualizer share the same Transformer hidden dimension ${\textnormal{d}}_\text{model}$. Each block of each Transformer layer in the denoiser(including the cross-attention layer) is modulated with adaptive layer norm ($\adaln$,  Perez et al. et al. \[90, 89\]). The $\adaln$ modulator of <span class="smallcaps">Two-Tower</span> regresses channel-wise scale (${\bm{\gamma}}$), shift (${\bm{\beta}}$) and residual gates (${\bm{\alpha}}$) from the embedding of the current diffusion timestep $t$.

$$\begin{align}
    [{\bm{\beta}}, {\bm{\gamma}}, {\bm{\alpha}}] & = \silu(\tembed(t)) {\mathbf{W}}^t + {\mathbf{b}}, 
    \\
    {\mathbf{y}}& = {\mathbf{x}}+ {\bm{\alpha}}\,\tfblock((1+{\bm{\gamma}})\,{\mathbf{x}}+ {\bm{\beta}}),
\end{align}$$

Following Peebles and Xie \[89\] and Goyal \[42\] we initialize each residual block in a Transformer layer (“$\tfblock$”) with the identity function via initializing ${\mathbf{W}}$ and $b$ in Equation 21 to zero. The diffusion timestep $t$ is embedded using a 256-dimensional frequency embedding \[29, 89\] followed by a two-layer MLP with $\silu$ as activation function. “$\tembed$” maps to the denoiser’s hidden dimension ${\textnormal{d}}_\text{model}$. The self-attention layers in the denoiser do only attend to the current position *i.e.,* we do not attend to the preceding noised context. The self-attention layers were kept for consistency with a standard Transformer block and for the possible extension of denoising multiple vectors at once.

![](images/c3e8679d0e81ffeb9fc763c8ebb24b67a0db4e8ce7d6fc099056872f1d081add.webp)

Figure 8: **Training <span class="smallcaps">Two-Tower</span> diffusion <span class="smallcaps">LCM</span>.** On the left panel, a <span class="smallcaps">Two-Tower</span> forward pass in training time in order to denoise multiple embeddings in parallel. On the right side panel a visualization of the denoiser’s cross-attention masks with the red highlighted row signaling a sample dropped to train the denoiser unconditionally. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><msub><mi>h</mi><mn>1</mn></msub><mo>,</mo><mi>…</mi><mo>,</mo><msub><mi>h</mi><mn>4</mn></msub><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(h_1, \ldots, h_4)</annotation></semantics></math> denotes the sequence of intermediate representations in the denoiser right before the cross-attention layer.

##### <span class="smallcaps">Two-Tower</span> training.

At training time, <span class="smallcaps">Two-Tower</span>’s parameters are optimized for the next-sentence prediction task on unsupervised sequences of embeddings. The causal embeddings from the contextualizer are shifted by one position in the denoiser and a causal mask is used in its cross-attention layers. A zero vector is prepended to the context vectors to enable the prediction of the first position in the sequence (see Figure 8). To train the model both conditionally and unconditionally in preparation for inference with classifier-free guidance scaling, we drop random rows from the cross-attention mask with a rate of ${\textnormal{p}}_\text{cfg}$ and denoise the corresponding positions with only the zero vector as context.

### 2.3.5 Quantized <span class="smallcaps">LCM</span>

Two major approaches currently stand to deal with continuous data generation in the image or speech generation fields: one is diffusion modeling, the other is learning quantization of the data before modeling on top of these discrete units.

In addition, the text modality remains discrete, and despite dealing with continuous representations in the SONAR space, all possible text sentences (of less than a given number of characters) are a cloud of points rather than a real continuous distribution in the SONAR space. These considerations motivate the exploration of quantization of SONAR representations and then modeling on these discrete units to address the next sentence prediction task. Finally, following such an approach enables the natural use of temperature, top-p or top-k sampling, to control the level of randomness and diversity in the sampling of the next sentence representation.

In this section, we learn residual quantizers for the SONAR space, and then build a Quantized <span class="smallcaps">Large Concept Model</span> based on these discrete units. We tried to come up with an architecture as close as the diffusion <span class="smallcaps">LCM</span> models, to be able to compare approaches.

#### Quantization of SONAR space.

We use Residual Vector Quantization (RVQ; Zeghidour et al. \[121\]) as a coarse-to-fine quantization technique to discretize SONAR representations. Vector quantization maps continuous input embeddings to the nearest entry in a learnt codebook. RVQ iteratively quantize residual errors from previous quantizations using additional codebook for each iteration. We use FAISS implementation \[31\] which performs iterative k-means clustering of residuals. We use the Improved Residual Vector Quantization (IRVQ) method from Liu et al. \[72\], with a beam size of 1 for memory efficiency. We trained the RVQ codebooks on 15 million English sentences extracted from Common Crawl using $n_\text{codebooks} = 64$ number of quantizers with $n_\text{units-per-codebook}=8192$ units per codebook.

One property of RVQ is that the cumulative sum of centroid embeddings of the first codebooks are an intermediate coarse approximation of input SONAR vectors. In that way, we can report the evolution of auto-encoding BLEU scores with the increasing number of codebooks used to quantize SONAR embeddings, before using the SONAR text decoder to decode quantized embeddings. We notice in Figure 9 that auto-encoding BLEU consistently improves as the number of codebooks increases , reaching around 70% of the auto-encoding BLEU score achieved with continuous SONAR embeddings, when using all 64 codebooks.  

![](images/fc57458fb3216cabec0b4f8b14232804d7a328a85462769d6bfa92b743323244.webp)

Figure 9: Auto-encoding BLEU scores on FLORES devtest set, encoding sentences with SONAR encoder, quantizing with a varying number of codebooks, dequantizing and decoding with SONAR decoder.

#### Finetuning the SONAR decoder on quantized representations.

We fine-tuned SONAR decoder on quantized representations to adjust it for the space created by the quantizers on 1.2M English sentences. To make the decoder more robust against residual representations from intermediate codebooks, we randomly select a codebook number $k \in \bigl[\frac{2}{3} \cdot n_\text{codebooks}, n_\text{codebooks}\bigl]$ during fine-tuning, with probability $p = 0.3$, and use the quantized representation with codebooks up to $k$. Figure 9 shows the improvement in auto-encoding performance when the decoder is adapted to quantized representations.

#### <span class="smallcaps">Quant-LCM</span> architecture.

In the same spirit of diffusion <span class="smallcaps">LCM</span>, we aim at coarse-to-fine generation of <span class="smallcaps">SONAR</span> embeddings conditioned on left-context sentences. However, we do not follow a denoising task as in diffusion modeling, but an iterative generation of <span class="smallcaps">SONAR</span> embeddings based on *intermediate quantized representations* instead. In order to generate a <span class="smallcaps">SONAR</span> embedding conditioned on left-context sentences, the <span class="smallcaps">Quant-LCM</span> model starts with the *intermediate representation* as a vector filled with zeros. We iteratively add to this *intermediate representation* the predicted residual centroid embeddings. In that way, the predicted <span class="smallcaps">SONAR</span> embeddings are iteratively refined based on the growing cumulative sum of centroid embeddings of first codebooks, until all codebooks have been seen. We used the <span class="smallcaps">One-Tower</span> architecture for <span class="smallcaps">Quant-LCM</span> experiments even though it could be trained with <span class="smallcaps">Two-Tower</span> architecture too. Compared to the diffusion <span class="smallcaps">LCM</span>, noisy input representations are replaced with *intermediate quantized representations* and diffusion timestep embeddings as input are replaced by codebook index embeddings.

#### Discrete targets.

Following previous work on modeling discrete units from residual quantizers \[113, 96, 65\], a Quant-LCM can be trained to predict the unit from the next codebook, parameterized with a softmax output layer. For parameter efficiency, we do not use $n_\text{codebooks} \cdot n_\text{units-per-codebook}$ unique indices as discrete targets which would imply $n_\text{codebooks} \cdot n_\text{units-per-codebook}$ output dimensions, but only $n_\text{units-per-codebook}$ output dimensions while inputting the information of the codebook index to the model. At training time, similarly to diffusion <span class="smallcaps">LCM</span> training, we randomly sample codebook index $k$ between 1 and $n_\text{codebooks}$, and compute the cumulative sum of centroid embeddings of the first $k {-}1$ codebooks as input. We use the unit from codebook $k$ of the target embedding as target index for cross entropy loss computation. At inference time, we iteratively predict the unit from the next codebook, get the corresponding centroid embedding and add it to the current *intermediate representation* as additional predicted residual embedding. Finally, we also enable classifier-free guidance on logits at inference time \[39\] by randomly dropping left-context conditioning during training as previously described in Section 2.3.3. This modeling approach with discrete targets is dubbed <span class="smallcaps">Quant-LCM-d</span> in the following sections. The improved SONAR decoder for quantized representations is used to bridge the compression gap coming from SONAR quantization in following ablation studies when using <span class="smallcaps">Quant-LCM-d</span>.

#### Continuous targets.

We also explored a modeling approach that predicts continuous target SONAR vectors based on left-context sentences and intermediate quantized representation of the target vector, minimizing the Mean Squared Error between prediction and target embeddings. At inference time, we can either iteratively add the closest centroid embedding based on the predicted residual $\hat{{\mathbf{r}}}$ or sample a centroid ${\mathbf{c}}_i$ from the following distribution: $$\begin{align}
{\textnormal{p}}({\mathbf{c}}_i| \hat{\mathbf{r}}) = \dfrac{
e^{-\beta \cdot \| {\mathbf{c}}_i - \hat{{\mathbf{r}}} \|_2}
}{
\sum_{k}{e^{-\beta \cdot \| {\mathbf{c}}_k - \hat{{\mathbf{r}}} \|_2}}},
\end{align}$$ where $\beta$ is a temperature hyper-parameter. This modeling approach with continuous targets is denoted with <span class="smallcaps">Quant-LCM-c</span> in the following sections.

## 2.4 Ablations

In this section, we delineate the ablations experiments conducted to evaluate the aforementioned <span class="smallcaps">LCM</span> designs. We compare all the variants of <span class="smallcaps">LCMs</span> introduced above, namely, <span class="smallcaps">Base-LCM</span>, <span class="smallcaps">One-Tower</span>, <span class="smallcaps">Two-Tower</span> and <span class="smallcaps">Quant-LCM</span>.

### 2.4.1 Experimental setup

For our ablation study and for the sake of reproducibility, we pre-train our models on the <span class="smallcaps">Fineweb-edu</span> dataset \[74\]. All models are configured to have approximately 1.6B trainable parameters and are pre-trained on Meta’s Research Super Cluster (RSC, Lee and Sengupta \[67\]) for 250k optimization steps spanning 32 A100 GPUs with a total batch size of 229k concepts.

#### Models architectures.

The <span class="smallcaps">Base-LCM</span> has 32 layers and a model dimension ${\textnormal{d}}_\text{model}=2048$ with 16 attention heads. It uses rotary position embeddings (RoPE, Su et al. \[106\]), applies pre-normalization using RMSNorm \[122\], uses the SwiGLU activation function \[101\] and is trained with a dropout rate of ${\textnormal{p}}{=}0.1$.

The <span class="smallcaps">One-Tower</span> diffusion <span class="smallcaps">LCM</span> is made of 32 transformer blocks, each made of a self-attention layer with 32 attention heads and followed by a feed-forward neural network with inner size 8192. It has a dimension ${\textnormal{d}}_\text{model}$ of 2048 and uses learned position embeddings. The noise scheduler is set with ${\textnormal{T}}{=}100$ diffusion timesteps. During training, self-attention is dropped with a probability of 0.15 for unconditional training, enabling classifier-free guidance at inference time.

The <span class="smallcaps">Two-Tower</span> diffusion <span class="smallcaps">LCM</span> has 5 layers in its contextualizer and 13 layers in its denoiser. Similar to the <span class="smallcaps">Base-LCM</span>, it has 16 attention heads, a model dimension ${\textnormal{d}}_\text{model}=2048$, and uses SwiGLU activations and RMSNorm in both contextualizer and denoiser. The contextualizer uses RoPE for embedding positions whereas the denoiser is without positional embeddings. We use by default the cosine noise schedule with ${\textnormal{T}}{=}100$ and train with a dropout rate of ${\textnormal{p}}{=}0.1$. For training the model unconditionally we use a cross-attention mask dropout of rate 0.15 (see Section 2.3.4). The pre-training documents are wrapped at 128 sentences. Unless otherwise mentioned we decode with ${\textnormal{S}}{=}40$ sample steps with a guidance scale $g_\text{scale}=3$, a guidance rescaling factor of $g_\text{rescale}=0.7$, an initial noise scale $\sigma_\text{init}=0.6$ and epsilon-scaling with $\lambda_\text{eps}=1.00045$.

The <span class="smallcaps">Quant-LCM</span> follows exactly the same architecture as the <span class="smallcaps">One-Tower</span> diffusion <span class="smallcaps">LCM</span>, except for <span class="smallcaps">Quant-LCM-d</span> which differs only by its output dimension which is set to $n_\text{units-per-codebook}=8192$ for softmax computation. For single sentence prediction tasks, we use $\text{top}_k=1$ and $g_\text{scale}=2$ for <span class="smallcaps">Quant-LCM-d</span> and $\text{top}_k=1$ with $g_\text{scale}=3$ for <span class="smallcaps">Quant-LCM-c</span>, while for multi-sentence generation tasks we used temperature of 1, $\text{top}_k=3$, $g_\text{scale}=1$, for <span class="smallcaps">Quant-LCM-d</span> and temperature of 0.005, $\text{top}_k=5$, $g_\text{scale}=1.5$ for <span class="smallcaps">Quant-LCM-c</span>, as higher guidance or lower temperature setups led to repeated generated sentences.

@lrrrrrrrr@ & & \#<span class="smallcaps">Llama2</span> Tokens & \#Sentences & \*Total, sentences\
(lr)3-5 (lr)6-8 Dataset & \#Docs & Q1 & Q2 & Q3 & Q1 & Q2 & Q3 &\
<span class="smallcaps">ROC-stories</span>(dev) & 2000 & 48 & 57 & 64 & 5 & 5 & 5 & 10K\
<span class="smallcaps">ROC-stories</span>(test) & 1871 & 50 & 56 & 62 & 5 & 5 & 5 & 9.4K\
<span class="smallcaps">C4</span>(dev) & 1000 & 136 & 288 & 577 & 6 & 12 & 24 & 20.6K\
<span class="smallcaps">C4</span>(test) & 1000 & 133 & 282 & 599 & 6 & 11 & 25 & 21.9K\
<span class="smallcaps">Wikipedia-en</span>(dev) & 1000 & 146 & 332 & 736 & 5 & 10 & 23 & 21.1K\
<span class="smallcaps">Wikipedia-en</span>(test) & 1000 & 147 & 312 & 673 & 5 & 9 & 21 & 19.1K\
<span class="smallcaps">Gutenberg</span>(dev) & 55 & 10297 & 15934 & 22259 & 328 & 530 & 687 & 216.2K\
<span class="smallcaps">Gutenberg</span>(test) & 61 & 10752 & 15204 & 23414 & 325 & 457 & 735 & 562.2K\

#### Pre-training evaluation.

Pre-trained token-level language models are typically evaluated with perplexity: a measure of how well each next token is predicted given a teacher-forced (*i.e.,* ground truth) prefix of the document. In a similar spirit, we evaluate pre-trained LCMs in a teacher-forced mode. But as they cannot produce the probability explicitly, we resort to a custom set of metrics of the quality of next sentence prediction.

Each pre-trained model is initially evaluated on the quality of its predicted next sentence $\hat{\mathbf{x}}_n$ given a ground truth context ${\mathbf{x}}^{}_{<n}$. Practically, for a given document ${\mathbf{x}}_{1:{\textnormal{N}}}$, we run the LCM inference in teacher-forcing mode and evaluate the following metrics:

- **L2 distance** ($\ltwo$). Euclidean distance in the <span class="smallcaps">SONAR</span> space between the predicted embedding $\hat {\mathbf{x}}_n$ and the ground truth continuation ${\mathbf{x}}_n$: $\ell_2 \coloneqq\|\hat {\mathbf{x}}_n - {\mathbf{x}}_n\|^2$.

- **Round-trip L2 distance** ($\ltworound$). Euclidean distance in the <span class="smallcaps">SONAR</span> space between the re-encoded sentence generated from the predicted embedding and the ground truth continuation ${\mathbf{x}}_n$, $$\ltworound \coloneqq\|\encode(\decode(\hat {\mathbf{x}}_n)) - {\mathbf{x}}_n\|^2.$$ Since an LCM can predict an embedding outside of the distribution of real embeddings (obtained by encoding natural sentences), the <span class="smallcaps">SONAR</span> decoder might shift these embeddings to the nearest plausible embeddings subspace. The $\ltworound$ metric is introduced to capture the shift in embeddings after decoding them into text then re-embedding them again in the <span class="smallcaps">SONAR</span> space. The more the generated embeddings are out-of-distribution, the higher the delta between $\ltworound$ and $\ltwo$ would be.

- **Contrastive accuracy** ($\mseacc$). The ratio of embeddings in a batch that are further away (in terms of $\ltwo$) from the predicted embedding $\hat {\mathbf{x}}_n$ than the ground truth ${\mathbf{x}}_n$ (for each $n$, we exclude ${\mathbf{x}}_n$ and its two neighboring ground truth embeddings from the comparison). This metric naturally assigns higher penalty for large $\ltwo$ values in the regions with high density of sentence embeddings.

- **Paraphrasing** ($\paraphrasing$). The maximum cosine similarity ($\cossim$) between the generated embedding $\hat {\mathbf{x}}_n$ and the context embeddings ${\mathbf{x}}_{<n}$, normalized by the score of the ground truth sentence. Thus, $\paraphrasing = \max\limits_{m<n} \cossim(\hat {\mathbf{x}}_n, {\mathbf{x}}_{m}) / \max\limits_{m<n} \cossim({\mathbf{x}}_n, {\mathbf{x}}_{m})$. The goal of this metric is to capture if the model is simply copying or paraphrasing a sentence from the context more ($>1$) or less ($<1$) than the reference sentence.

- **Mutual information** ($\mutinfo$). This metric of text coherence evaluates the mutual information between the next predicted sentence $\hat {\textnormal{s}}_n = \decode(\hat {\mathbf{x}}_n)$ and the previous $k=10$ ground truth sentences by computing the difference between the unconditional perplexity of $\hat s_n$ and its perplexity conditioned on the prompt: $$\mutinfo = \frac{1}{|\hat {\textnormal{s}}_n|}\left( \log {\textnormal{p}}_\text{LM}(\hat s_n) - \log {\textnormal{p}}_\text{LM}(\hat {\textnormal{s}}_n|{\textnormal{s}}_{n-k:n-1}) \right).$$ We estimate the perplexity with a small language model, GPT-2 \[91\]. We prepend a newline symbol to $\hat {\textnormal{s}}_n$, so that a probability could be assigned to its first token, and we compute the average mutual information per-token by normalizing it with $|\hat {\textnormal{s}}_n|$, the length of $\hat {\textnormal{s}}_n$ in tokens. When averaging $\mutinfo$ over a dataset, $|\hat {\textnormal{s}}_n|$ are used as weights.

#### Pre-training evaluation data.

The pre-training evaluation is performed on sampled subsets from four corpora covering different domains: <span class="smallcaps">ROC-stories</span> \[79\], <span class="smallcaps">C4</span> \[92\], <span class="smallcaps">Wikipedia-en</span>(English Wikipedia dump) and <span class="smallcaps">Gutenberg</span>. We sample two distinct subsets (dev and test) from each corpus, we use the dev split for tuning inference hyper-parameters and report the results on the test splits. The statistics of the evaluation corpora are presented in Table 2.

llllll\|lllll \*Model & <span class="smallcaps">ROC-stories</span> & <span class="smallcaps">C4</span>\
(lr)2-6 (lr)7-11 & $\ltwo$ & $\ltworound$ & $\paraphrasing$ & $\mseacc$ & $\mutinfo$ & $\ltwo$ & $\ltworound$ & $\paraphrasing$ & $\mseacc$ & $\mutinfo$\
<span class="smallcaps">Base-LCM</span>& 0.177 & 0.237 & 1.847 & 72.4% & 0.062 & 0.204 & 0.261 & 1.964 & 69.1% & -0.105\
<span class="smallcaps">One-Tower</span>& 0.236 & 0.236 & 1.939 & 80.2% & 0.977 & 0.279 & 0.273 & 2.239 & 77.1% & 1.110\
<span class="smallcaps">Two-Tower</span>& 0.233 & 0.231 & 2.088 & 80.6% & 1.137 & 0.265 & 0.261 & 2.265 & 75.4% & 1.134\
<span class="smallcaps">Quant-LCM-c</span>& 0.236 & 0.237 & 1.683 & 76.0% & 0.610 & 0.279 & 0.283 & 2.013 & 77.2% & 0.715\
<span class="smallcaps">Quant-LCM-d</span>& 0.240 & 0.246 & 1.871 & 81.1% & 0.682 & 0.270 & 0.282 & 1.808 & 75.0% & 0.359\

llllll\|lllll \*Model & <span class="smallcaps">Wikipedia-en</span> & <span class="smallcaps">Gutenberg</span>\
(lr)2-6 (lr)7-11 & $\ltwo$ & $\ltworound$ & $\paraphrasing$ & $\mseacc$ & $\mutinfo$ & $\ltwo$ & $\ltworound$ & $\paraphrasing$ & $\mseacc$ & $\mutinfo$\
<span class="smallcaps">Base-LCM</span>& 0.229 & 0.283 & 1.770 & 69.6% & 0.071 & 0.207 & 0.264 & 1.780 & 67.8% & -0.184\
<span class="smallcaps">One-Tower</span>& 0.324 & 0.311 & 2.087 & 80.9% & 1.202 & 0.284 & 0.281 & 2.051 & 75.1% & 0.725\
<span class="smallcaps">Two-Tower</span>& 0.307 & 0.297 & 2.079 & 78.8% & 1.307 & 0.267 & 0.267 & 2.077 & 73.0% & 0.684\
<span class="smallcaps">Quant-LCM-c</span>& 0.306 & 0.317 & 1.842 & 79.5% & 0.744 & 0.269 & 0.281 & 1.774 & 72.1% & 0.419\
<span class="smallcaps">Quant-LCM-d</span>& 0.295 & 0.311 & 1.592 & 76.0% & 0.323 & 0.276 & 0.290 & 1.599 & 72.0% & 0.153\

The results of the pre-training evaluation are presented in Table 3.

First, diffusion-based <span class="smallcaps">LCM</span> and <span class="smallcaps">Quant-LCM</span> variants have similar $\ltwo$ and $\ltworound$ scores despite an important difference in their learning objectives. The only model that shows substantially lower $\ltwo$ score is the <span class="smallcaps">Base-LCM</span>. This is expected since <span class="smallcaps">Base-LCM</span> effectively optimizes $\ltwo$ score during training. Yet, $\ltworound$ score is not improved compared to other models. This could be explained by the fact that when many plausible next sentence continuations are possible, <span class="smallcaps">Base-LCM</span> generates their average in SONAR space (instead of sampling one of plausible modes) which may not correspond to any relevant point in <span class="smallcaps">SONAR</span> space. This hypothesis is also highlighted by the poor <span class="smallcaps">Base-LCM</span> performance in term of $\mseacc$ and $\mutinfo$ scores.

We do not notice any significant difference in $\mseacc$ scores between diffusion <span class="smallcaps">LCMs</span> and <span class="smallcaps">Quant-LCM</span> variants. $\mutinfo$ scores, on the contrary, are consistently higher for diffusion-based models compared to <span class="smallcaps">Quant-LCM</span>. At the same time, diffusion <span class="smallcaps">LCMs</span> tend to paraphrase more the context in the generated embeddings, which also correlates with an increased $\mutinfo$ score. Still, <span class="smallcaps">Quant-LCM</span> variants significantly outperform <span class="smallcaps">Base-LCM</span> on $\mutinfo$ metric. Now comparing the different variants, <span class="smallcaps">Quant-LCM-c</span> outperforms <span class="smallcaps">Quant-LCM-d</span> modeling variant: one hypothesis is that predicting codebook indices with cross-entropy loss is harder than $\mse$ objective where <span class="smallcaps">Quant-LCM-c</span> can more easily learn combination of left-context vectors for next sentence embedding.

For diffusion <span class="smallcaps">LCMs</span>, we don’t observe any consistent difference between <span class="smallcaps">One-Tower</span> and <span class="smallcaps">Two-Tower</span> when looking across all metrics and datasets. Note that overall, to tackle the next sentence prediction task in the SONAR space, diffusion-based methods give clearly better results compared to all other models.

#### Instruction-tuning evaluation.

Subsequently, the pre-trained models are instruction-tuned on the stories subset of <span class="smallcaps">Cosmopedia</span> \[15\] and are evaluated on a held-out subset of <span class="smallcaps">Cosmopedia</span> itself. We aim with this finetuning to evaluate the ability of the models to follow instructions and generate consistent stories.

For the sake of comparison, we trained a small Llama \[110\] on the same training data (<span class="smallcaps">Fineweb-edu</span>) and finetuned it on <span class="smallcaps">Cosmopedia</span>. This model has 24 transformer layers, each with 16 attention heads and a model dimension of 2048 for a total of 1.4B parameters. This model will be referred to as <span class="smallcaps">smaLlama</span>.

We evaluate the following metrics:

- **ROUGE-L** ($\rougel$). ROUGE-L (F-measure) \[70\] between the generated and reference stories.

- **Coherence** ($\coherence$). This reference-free metric is computed with a bidirectional transformer model fine-tuned by Jwalapuram et al. \[57\] to assign higher scores to positive “natural” documents than to negative examples with permuted sentences. For reporting, we normalize it with a sigmoid (with a temperature 3.0, empirically set to make the scores of “certainly incoherent” documents close to 0 and those of “certainly coherent” documents close to 1).

| Model | $\rougel\uparrow$ | $\coherence\uparrow$ |
|:---|---:|---:|
| <span class="smallcaps">Base-LCM</span> | 23.69 | 0.482 |
| <span class="smallcaps">One-Tower</span> | 33.40 | 0.968 |
| <span class="smallcaps">Two-Tower</span> | 33.64 | 0.938 |
| <span class="smallcaps">Quant-LCM-c</span> | 30.87 | 0.847 |
| <span class="smallcaps">Quant-LCM-d</span> | 28.01 | 0.704 |
| <span class="smallcaps">smaLlama</span> | 34.88 | 0.984 |

Table 4: **Comparing architectures.** Instruction-tuning evaluation results. For each model we score the generated stories on the held-out test prompts and report $\rougel$ (ROUGE-L) scores.

The scores in terms of $\rougel$ and $\coherence$ of the finetuning evaluation are presented in Table 4. Those quantitative results are in line with the pretraining evaluation ones. Both $\rougel$ and $\coherence$ scores correlate with the model ordering based from $\mutinfo$ scores, mainly <span class="smallcaps">Quant-LCM</span> is outperformed by diffusion-based models, and both outperform <span class="smallcaps">Base-LCM</span> by a large margin.

We also note that <span class="smallcaps">smaLlama</span> outperforms the <span class="smallcaps">LCMs</span> on this downstream task on both metrics. It is well known that <span class="smallcaps">LLMs</span> produce very fluent outputs, that explains the higher <span class="smallcaps">Rouge-L</span> score. We also note that the <span class="smallcaps">One-Tower</span> and <span class="smallcaps">Two-Tower</span> produce coherent outputs, on par with the <span class="smallcaps">smaLlama</span> outputs.

### 2.4.2 Importance of the diffusion inference hyper-parameters

In this section we study the effect of different inference hyper-parameters on the quality of the generated text. To this end, we generate outputs for the <span class="smallcaps">C4</span> test split with the <span class="smallcaps">Two-Tower</span><span class="smallcaps">LCM</span> model above, while varying the following hyper-parameters: the guidance scale $g_\text{scale}$, the initial noise scale $\sigma_\text{init}$, and the number of inference sample steps ${\textnormal{S}}$. We score the generations following the same protocol above and report the results in Figure 10. We note that as we increase the guidance scale, the mutual information between the prefix and the generated suffix increases, and so does paraphrasing as we are paying more attention to the conditioning context variables. In the opposite direction of the mutual information, the $\ltwo$ distance from the ground truth continuation increases as the model prefers to stay close to the prefix. Regarding the initial noise scale, we observe that values between 0.5 and 0.7 achieve the best $\mutinfo$ score. In particular, the generated individual sentences are usually longer with a higher $\sigma_\text{init}$. The $\ltwo$ distance on the other hand does not reflect this trend. Lastly, we increase the number of inference steps and measure the mutual information ($\mutinfo$) of the generated texts. With more inference steps, we can improve the prefix-suffix mutual information, but there is diminishing returns to increasing the inference cost with little qualitative improvement.

![](images/89f6c69a854d1c88183fabb5aed855440556c25cc5bd8953fd2dea89fcbed996.webp)

Figure 10: **Importance of inference hyper-parameters.** The first panel shows the quality of the generated output measured with <span class="math inline">$\mutinfo$</span> and <span class="math inline">$\ltwo$</span> as we vary the guidance scale <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>g</mi><mtext mathvariant="normal">scale</mtext></msub><annotation encoding="application/x-tex">g_\text{scale}</annotation></semantics></math> with fixed <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>σ</mi><mtext mathvariant="normal">init</mtext></msub><mo>=</mo><mn>0.6</mn></mrow><annotation encoding="application/x-tex">\sigma_\text{init}=0.6</annotation></semantics></math> and <span class="math inline">${\textnormal{S}}=40$</span>. The second panel varies the initial noise scale <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>σ</mi><mtext mathvariant="normal">init</mtext></msub><annotation encoding="application/x-tex">\sigma_\text{init}</annotation></semantics></math> with fixed guidance <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>g</mi><mtext mathvariant="normal">scale</mtext></msub><mo>=</mo><mn>3</mn></mrow><annotation encoding="application/x-tex">g_\text{scale}=3</annotation></semantics></math> and <span class="math inline">${\textnormal{S}}=40$</span>. The third panel varies the inference steps <span class="math inline">${\textnormal{S}}$</span> while holding the guidance scale <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>g</mi><mtext mathvariant="normal">scale</mtext></msub><mo>=</mo><mn>1.5</mn></mrow><annotation encoding="application/x-tex">g_\text{scale}=1.5</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>σ</mi><mtext mathvariant="normal">init</mtext></msub><mo>=</mo><mn>0.6</mn></mrow><annotation encoding="application/x-tex">\sigma_\text{init}=0.6</annotation></semantics></math> fixed. We consider 3 values for <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>λ</mi><mtext mathvariant="normal">eps</mtext></msub><annotation encoding="application/x-tex">\lambda_\text{eps}</annotation></semantics></math> to see the impact of epsilon-scaling in the regime of large inference steps.

### 2.4.3 Studying the noise schedules

In this section, we compare different <span class="smallcaps">Two-Tower</span> diffusion <span class="smallcaps">LCMs</span> trained with different noise schedules, namely:

Our default cosine noise schedule.

The first quadratic schedule (Quadratic-1) has $\beta_0=0.001$ and $\beta_T=0.0012$, whereas the second quadratic schedule (Quadratic-2) has $\beta_0=0.02$ and $\beta_T=0.022$.

Four different sigmoid schedules with with $(\alpha,\beta) \in \{(1.5, -1), (1.5, -2), (0.8, -1), (3.5, 0)\}$.

All schedules are set with the default ${\textnormal{T}}{=}100$. For the exact description of each noise schedule refer to Section 2.3.2 and Figure 5. We selected the quadratic schedule as a commonly used schedule for reference with two configurations, Quadratic-1 closer to the cosine schedule and Quadratic-2 with more weight given to lower log-SNR. The selected sigmoid schedules with $\delta=1.5$ are configured with $\gamma=-1$ and $\gamma=-2$, $\gamma=-2$ being slightly shifted to the left on the log-SNR distribution *i.e.,* more weight to lower log-SNR regimes. We then change the $\delta$ parameter of the sigmoid schedule to choose ($\delta=0.8, \gamma=-1$) for a peaked distribution of log-SNR around -1 and ($\delta=3.5, \gamma=0)$ for a flat distribution over noise levels.

We follow the experimental setup described in Section 2.4.1 and report the results of the pre-training evaluation in Table 5. Both quadratic schedules achieve a better $\mutinfo$ score while the wide sigmoid schedule $(\delta, \gamma)=(3.5, 0)$ achieves the highest accuracy $\mseacc$ on both <span class="smallcaps">C4</span> and <span class="smallcaps">Wikipedia-en</span>. To further understand the differences between those schedules we re-evaluate on <span class="smallcaps">C4</span> while varying the guidance scale $g_\text{scale}$. The results in Figure 11 confirm that the wide sigmoid schedule ($\delta=3.5, \gamma=0$) has a much higher contrastive accuracy across the board (rightmost panel) while closely matching the cosine schedule in terms of mutual information ($\mutinfo$). This schedule being trained on a wider spectrum of log-SNR learns to contrast more than to regress. Contrast this behavior to the peaked sigmoid schedule ($\delta=0.8, \gamma=-1)$ where the model focuses on regressing to the target (lower $\ltwo$), akin to a <span class="smallcaps">Base-LCM</span>, resulting in a lower contrastive accuracy.

llllll\|lllll \*Model & <span class="smallcaps">C4</span> & <span class="smallcaps">Wikipedia-en</span>\
(lr)2-6 (lr)7-11 & $\ltwo$ & $\ltworound$ & $\paraphrasing$ & $\mseacc$ & $\mutinfo$ & $\ltwo$ & $\ltworound$ & $\paraphrasing$ & $\mseacc$ & $\mutinfo$\
Cosine & 0.265 & 0.261 & 2.265 & 75.4% & 1.134 & 0.307 & 0.297 & 2.079 & 78.8% & 1.307\
Quadratic-1 & 0.268 & 0.264 & 2.341 & 75.7% & **1.252 & 0.309 & 0.300 & 2.202 & 79.1% & **1.409\
Quadratic-2 & 0.270 & 0.265 & 2.320 & 76.2% & **1.252 & 0.312 & 0.303 & 2.185 & 79.7% & 1.399\
Sigmoid(1.5, -1) & 0.257 & 0.259 & 2.226 & 74% & 1.083 & 0.298 & 0.292 & 2.110 & 77% & 1.271\
Sigmoid(1.5, -2) & 0.277 & 0.267 & 2.291 & 77.2% & 1.173 & 0.321 & 0.303 & 2.179 & 80.3% & 1.308\
Sigmoid(0.8, -1) & 0.252 & 0.255 & 2.053 & 70.6% & 0.936 & 0.285 & 0.283 & 1.883 & 71.7% & 1.127\
Sigmoid(3.5, 0) & 0.307 & 0.265 & 2.347 & **80.3% & 1.154 & 0.347 & 0.303 & 2.187 & **83.7% & 1.288\**********

![](images/92dc9a5984ea67d89b7b331739bd90b444149300cc631cb69302b9b21e6a107b.webp)

Figure 11: **Comparing noise schedules.** The prefix-suffix mutual information (<span class="math inline">$\mutinfo$</span>), the <span class="math inline">$\ltwo$</span> distance and contrastive accuracy (<span class="math inline">$\mseacc$</span>) scores of evaluated <span class="smallcaps">C4</span> documents while varying the guidance scale <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><msub><mi>g</mi><mtext mathvariant="normal">scale</mtext></msub><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(g_\text{scale})</annotation></semantics></math> under different schedules.

### 2.4.4 Studying the loss weighting strategies

In this section we compare the baseline <span class="smallcaps">Two-Tower</span> diffusion <span class="smallcaps">LCM</span> trained with the simplified objective (*i.e.,*$\omega(t)=1,\;\forall t)$) to models trained with the clamped-SNR weighting strategy. We consider two sets of $(\lambda_{\min}, \lambda_{\max})$: $(\lambda_{\min}, \lambda_{\max}) = (0, 10)$ and $(\lambda_{\min}, \lambda_{\max})=(0.001, 5)$. All models in this section are trained with the cosine noise schedule.

#### Fragility as a sample weighing strategy

As introduced in Equation 19, we train in this section a <span class="smallcaps">Two-Tower</span><span class="smallcaps">LCM</span> model with loss terms weighted by the sample’s fragility. $$\begin{align}
\omega({\mathbf{x}}^{0}_{}) &= \sigmoid(a ~\fragility({\mathbf{x}}^{0}_{}) + b)
\end{align}$$ Given that estimating the fragility score of each sample as defined in Section 2.5.2 can be very costly, we resort to training a simple MLP (3-layers) on 50M sampled sentences to approximate these fragility scores. This model is referred to as ${\textnormal{F}}$. Henceforth, the sample weight is: $$\begin{align}
\omega({\mathbf{x}}^{0}_{}) &= \sigmoid(a ~{\textnormal{F}}({\mathbf{x}}) + b)
\end{align}$$ The two hyper-parameters ($a, b)$ are chosen so that extremely fragile sentences contribute less to the loss ($\omega({\mathbf{x}}^{0}_{})\approx 0$), and so that sample weights should increase smoothly as sample robustness improves. Figure 12 plots the sample weights distribution evaluated on a pre-training dataset with $a=-4$ and $b=3.5$.

![](images/2424ad4274a9cd57ff887db75c35100486ed19cff63c7dbaf7a4319f112599da.webp)

Figure 12: Resulting distribution of fragility sample weights <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>ω</mi><mo stretchy="false" form="prefix">(</mo><msubsup><mi mathvariant="bold-italic">𝒙</mi><mrow></mrow><mn>0</mn></msubsup><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\omega({\mathbf{x}}^{0}_{})</annotation></semantics></math> with <span class="math inline">$\omega({\mathbf{x}}^{0}_{}) = \sigmoid(-4 ~{\textnormal{F}}({\mathbf{x}}) + 3.5)$</span>.

We follow the experimental setup described in Section 2.4.1 and report the results of the pre-training evaluation in Table 6. We observe that weighting with clamped SNRs does not improve the quality of generated texts as measured with our pre-training evaluation metrics. When it comes to the fragility-aware weighting strategy, we observe an improvement in the contrastive accuracy of the model. In the remainder of this work we default to the simplified training objective ($\omega(t)=1,\,\forall t)$.

llllll\|lllll \*Model & <span class="smallcaps">C4</span> & <span class="smallcaps">Wikipedia-en</span>\
(lr)2-6 (lr)7-11 & $\ltwo$ & $\ltworound$ & $\paraphrasing$ & $\mseacc$ & $\mutinfo$ & $\ltwo$ & $\ltworound$ & $\paraphrasing$ & $\mseacc$ & $\mutinfo$\
Baseline $\omega(t)=1$ & 0.265 & 0.261 & 2.265 & 75.4% & **1.134 & 0.307 & 0.297 & 2.079 & 78.8% & **1.307\
SNR (0,10) & 0.280 & 0.264 & 2.334 & 74.8% & 1.107 & 0.320 & 0.296 & 2.102 & 77.9% & 1.212\
SNR (0.001,5) & 0.266 & 0.261 & 2.269 & 73.4% & 1.094 & 0.304 & 0.291 & 2.007 & 76.6% & 1.295\
Fragility & 0.2815 & 0.273 & 2.306 & **76.5% & 1.103 & 0.321 & 0.308 & 2.118 & **80.7% & 1.193\********

## 2.5 Analysis

### 2.5.1 Inference efficiency of <span class="smallcaps">LCMs</span>

We compare in this section the inference computational cost of the <span class="smallcaps">Two-Tower</span><span class="smallcaps">LCM</span> to that of a vanilla LLM as a function of the total length in tokens of the prompt and output combined. We chose the theoretical number of FLOPs, independent of any specific optimization. These optimizations are generic to the transformer architecture and also apply to our <span class="smallcaps">LCM</span>. We include in this comparison two configurations of <span class="smallcaps">LCMs</span>; the 1.6B used in the previous ablation studies and a 7B model we scale up to in the following sections. For both <span class="smallcaps">LCMs</span>, we estimate the inference cost with inference sample steps ${\textnormal{S}}=40$. Given the quadratic complexity of the attention mechanism in transformers, the complexity sharply increases with the context size (see upper right corner of Figure 13’s left panel). The complexity of the <span class="smallcaps">LCM</span> depends on how the context is sentencized: a context length of 200 tokens split into 10 sentences (20 tokens each) will incur a higher cost than the same 200 tokens split into 5 sentences (40 tokens each). We account for this by computing the cost on a range of sentence lengths but report the total context size on the x-axis (context size = sentence length $\times$ number of sentences). The <span class="smallcaps">LCM</span> shows substantially better scalability with respect to increasing context size. The inference computational cost of the <span class="smallcaps">LCM</span> includes the three steps of (1) encoding into <span class="smallcaps">SONAR</span>, (2) <span class="smallcaps">LCM</span> prediction in the sentence space then (3) decoding with a <span class="smallcaps">SONAR</span> decoder. The inference cost of <span class="smallcaps">LCMs</span> varies significantly depending on the average length in tokens per sentence. For extremely short sentences (less than 10 tokens), an <span class="smallcaps">LLM</span> is more computationally efficient (see lower left corner of Figure 13’s right panel).

![](images/eac1044e9f4dfb5a375c0ae1950ceeea3c662fef274b3c0d4a6e354a2ed4fdd1.webp)

Figure 13: **Theoretical inference Flops of <span class="smallcaps">LCMs</span> and LLLms**. We evaluate the inference flops for different text lengths (in <span class="smallcaps">Llama2</span> tokens) with a variable average sentence length. Only extremely short sentences (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>≤</mo><mn>10</mn></mrow><annotation encoding="application/x-tex">\le 10</annotation></semantics></math> tokens) favor LLMs.

### 2.5.2 Fragility of <span class="smallcaps">SONAR</span> space

When we perform modeling in a latent space, we primarily rely on the induced geometry ($L2$-distance). However, the homogeneous Euclidean geometry of any latent representation will not perfectly match the underlying text semantics. This is evidenced by the fact that a small perturbation in the embedding space may result in a drastic loss of semantic information after decoding. We dub such embeddings *“fragile”*. For this reason, we aim to quantify the fragility of semantic embeddings (namely <span class="smallcaps">SONAR</span> codes) to understand the quality of the <span class="smallcaps">LCM</span> training data and how this fragility can hinder the <span class="smallcaps">LCM</span> training dynamics.

Given a text fragment $w$ and its <span class="smallcaps">SONAR</span> code ${\mathbf{x}}= \encode(w)$, we define the fragility of $w$ as: $$\begin{align}
\fragility(w) & \coloneqq- \displaystyle\mathbb{E}_{\alpha \sim \mathcal{U}([0, 1]),\ {\bm{\epsilon}}\sim \mathcal{N}({\mathbf{0}}, {\mathbf{I}})} \left[ \simil(w, w_{\alpha, {\bm{\epsilon}}}) \right],\\
{\mathbf{x}}_{\alpha, {\bm{\epsilon}}} & = \denormalize\left(\sqrt{1 - \alpha} ~ \normalize({\mathbf{x}}) + \sqrt{\alpha} ~ {\bm{\epsilon}}\right),\\
w_{\alpha, {\bm{\epsilon}}} & = \decode({\mathbf{x}}_{\alpha, {\bm{\epsilon}}}),
\end{align}$$

where $\normalize$ and $\denormalize$ are the normalization and denormalization operators introduced in Equation 4 with the goal of making ${\mathbf{x}}$’s coordinates scale-independent. The “$\encode$“ operation maps text fragments into <span class="smallcaps">SONAR</span> space, and the “$\decode$“ operation produces a text fragment from a given vector in the <span class="smallcaps">SONAR</span> space. For each $\alpha$ in $[0, 1]$, ${\mathbf{x}}_{\alpha, {\bm{\epsilon}}}$ is the perturbed version of ${\mathbf{x}}$ where a noise vector of variance $\alpha$ is linearly combined with ${\mathbf{x}}$. The perturbed vector is then decoded into a text fragment $w_{\alpha, {\bm{\epsilon}}}$. This perturbation is similar to the variance-preserving noising used in diffusion <span class="smallcaps">LCMs</span>(see Section 2.3.2).

The “$\simil$” operator in Equation 26 is set to be a semantic similarity metric comparing the perturbed text $w_{\alpha, {\bm{\epsilon}}}$ to the original $w$. We considered the following options:

- **Auto-Encoding <span class="smallcaps">BLEU</span>.** $\simil(w, w_{\alpha, {\bm{\epsilon}}}) = \textsc{BLEU}(w, w_{\alpha, {\bm{\epsilon}}})$.

- **External cosine similarity.** Provided an external text encoder (read unrelated to <span class="smallcaps">SONAR</span>) that encodes a text fragment $w$ into $\externalencode(w)$ $\simil(w, w_{\alpha, {\bm{\epsilon}}}) = \cossim(\externalencode(w), \externalencode(w_{\alpha, \epsilon}))$, where $\cossim$ is the cosine similarity measure. Compared to Auto-Encoding <span class="smallcaps">BLEU</span>, this method is typically more robust to paraphrasing.

#### Finetuned robust decoder.

To serve as a testbed for our fragility analysis, a new <span class="smallcaps">SONAR</span> decoder for English text is finetuned on a sample of our pre-training data. In order to improve the decoder’s robustness to imperfectly generated embeddings from the <span class="smallcaps">LCM</span>, we follow Equation 27 and add random noise vectors to <span class="smallcaps">SONAR</span> embeddings during training. As reported in Table 7, the finetuned <span class="smallcaps">SONAR</span> decoder exhibits stronger performance across a range of public corpora.

| Model | $\textsc{Flores}$ | <span class="smallcaps">CNN DailyMail</span> | $\textsc{Gutenberg}$ | $\textsc{C4}$ |
|:---|:--:|:--:|:--:|:--:|
| <span class="smallcaps">Base</span> <span class="smallcaps">SONAR</span> decoder | 79.5 | 75.9 | 70.5 | 75.7 |
| <span class="smallcaps">Finetuned</span> <span class="smallcaps">SONAR</span> decoder | 88.0 | 87.6 | 85.6 | 87.5 |

Table 7: **Comparing <span class="smallcaps">SONAR</span> decoders.** Raw reconstruction performance of our base <span class="smallcaps">SONAR</span> decoder vs. the new decoder trained with noised embeddings. Scores are Auto-Encoding BLEU on random subsets of 10k sentences from each dataset, except for <span class="smallcaps">Flores</span> where we use the entire dev split.

#### Fragility study.

We sample 50M random text fragments, and for each sample we generate 9 perturbations corresponding to different noise levels $\alpha \in [0.1, 0.2, \ldots, 0.9]$. For the external cosine similarity metric we use <span class="smallcaps">mGTE</span> as external encoder \[123\].

![](images/0fff0d3afea26c4672033165bc50397506970d59fc763a42e4476f7ad3071735.webp)

Figure 14: **Fragility scores.** Auto-Encoding BLEU and external cosine similarity. In the left-hand panel as a function of the text length (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>α</mi><annotation encoding="application/x-tex">\alpha</annotation></semantics></math>-averaged) and in the right-hand panel as a function of the noise variance <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>α</mi><annotation encoding="application/x-tex">\alpha</annotation></semantics></math>.

![](images/c9a978852bf60a0817b71de10d5df5899e8072fa96f0aeaf213c0f8b6e192ecd.webp)

Figure 15: Auto-Encoding BLEU scores and cosine similarity (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>α</mi><annotation encoding="application/x-tex">\alpha</annotation></semantics></math>-averaged) distributions.

We depict in the right panel of Figure 14 the curves of both score functions with respect to the noise level $\alpha$. We observe that $\textsc{BLEU}$ scores decrease faster than the cosine similarity. Most importantly, fragility scores are sensitive to the choice of the decoder. In particular, both Auto-Encoding BLEU and cosine similarity scores decrease at a markedly slower rate for the <span class="smallcaps">Finetuned</span> decoder than for the <span class="smallcaps">Base</span> one as the amount of noise increases. We note also that the overall score distribution (after averaging over all $\alpha$), shown in Figure 15, exhibits a large spread of fragility scores across <span class="smallcaps">SONAR</span> samples.

One factor that can explain such a discrepancy is the text length. Compared to the Auto-Encoding BLEU metric (which drops only by 1–2% for long sentences), fragility is more sensitive to the length of sentences and drops faster for both similarity metrics. This shows that using a max sentence length over $250$ can be extremely challenging for <span class="smallcaps">SONAR</span> and the <span class="smallcaps">LCM</span> model. On the other hand, even if short sentences are on average more robust, splitting a long sentence in the wrong place may result in shorter but more fragile sub-sentences.

Taking a closer look at the 5% most fragile embeddings, we notice that they are very noisy. Typically, they correspond to hyperlinks, references, unique ids, code-switched or numerical entries. These are likely artifacts that the <span class="smallcaps">SONAR</span> models were not exposed to during training or where the <span class="smallcaps">SONAR</span> tokenizer fails. Fragility can thus be used to filter out hard samples from the training data. We also observe that short but complex technical phrases can be more fragile than common language phrases of similar length.

# 3 Scaling the model to 7B

This section describes our effort to scale our model to 7B parameters and compare the performance against other approaches such as token-based LLMs on more challenging tasks such as summarization and summarization expansion (detailed in Section 3.1).

Based on the results in Section 2.4 where the two diffusion-based <span class="smallcaps">LCMs</span>(<span class="smallcaps">One-Tower</span> and <span class="smallcaps">Two-Tower</span>) outperform the other variants, we decided to scale a diffusion model to 7B parameters. We chose to scale <span class="smallcaps">Two-Tower</span> given its smaller memory footprint, particularly when processing long contexts with a shallower contextualizer tower

The large 7B <span class="smallcaps">Two-Tower</span> diffusion <span class="smallcaps">LCM</span> has 5 layers in its contextualizer and 14 layers in its denoiser. Its dimension has been extended to ${\textnormal{d}}_\text{model}{=}4096$. Each self-attention layer has 32 attention heads. All other parameters are kept the same as for the 1.6B <span class="smallcaps">Two-Tower</span> model. The model is pre-trained on a dataset of 2.3B documents, representing 2.7T tokens and 142.4B concepts/sentences. We pre-trained this model on Meta’s RSC for 124k optimization steps spanning 256 A100 GPUs with a total batch size of 1M concepts. We further extend the context length of this model to cover 2048 concepts instead of the 128 concepts in the ablation experiments. We trained using the AdamW optimizer with $(\beta_1, \beta_2)=(0.9, 0.95)$, $\epsilon=1e$-$5$ and a weight decay of 0.1. We use a cosine learning rate schedule, with warm-up of 10,000 steps up to $\text{LR}=3e$-$4$. To improve training stability we clip gradients at a maximum norm of ${\textnormal{g}}=10$. We subsequently finetune the 7B <span class="smallcaps">Two-Tower</span><span class="smallcaps">LCM</span> on publicly available instruction tuning datasets following Chung et al. \[22\]. Each sample consists of a prompt and an answer and we back-propagate on answer sentences only. Each answer sequence is suffixed with the phrase “End of response.” to teach the model when to stop generating. The finetuning data totals 389M sentences, of which 53M are answers (*i.e.,* targets). For supervised finetuning, we use a cosine learning rate schedule with an initial rate of $\text{LR}=3e$-$5$ and finetune the model for 7 epochs with a batch size of 262K sentences (prompts and answers combined). We will refer to the pre-trained model as <span class="smallcaps">Two-Tower-7B</span> and the finetuned model as <span class="smallcaps">Two-Tower-7B-IT</span>.

## 3.1 Evaluation Tasks and Data

This section describes the tasks on which we are evaluating and benchmarking our proposed model. We detail datasets, baselines and metrics. For each task, the dataset was processed with the same sentence splitter and <span class="smallcaps">SONAR</span> encoder as used in the <span class="smallcaps">LCM</span> training.

### 3.1.1 Metrics

As longform text generation is the main challenge for <span class="smallcaps">LCM</span>, our benchmarking is mainly focused on generative tasks, which are notoriously more difficult to evaluate automatically. Therefore, we evaluate them with multiple automatic metrics, chosen to focus on complementary aspects on generation quality. All metrics used in this section are summarized in Table 8.

For summarization and summary expansion (defined below), we report the traditional reference-based <span class="smallcaps">Rouge-L</span> metric \[70\]. As summarization models have a tendency to copy content from the source or from its own generated prefix, we report two additional word-based metrics. To evaluate how much content is directly copied from the source, we report the proportion of word 3-grams of the source that are present in the output (<span class="smallcaps">OVL-3</span>). To evaluate repetitiveness of the generated texts, we report the portion of duplicated word 4-grams in the output (<span class="smallcaps">REP-4</span>).

To complement word-based metrics with summarization-focused neural evaluation, we use two metrics introduced by Clark et al. \[24\]: average probabilities of the SEAHORSE classifiers for Q4 (whether all the information in the summary is fully attributable to the source), denoted as <span class="smallcaps">SH-4</span> in the following and Q5 (whether the summary captures the main ideas of the source), denoted as <span class="smallcaps">SH-5</span>.

As a metric of the overall fluency of the generated sentences, we report an average probability that the sentence is linguistically acceptable, as predicted by a classifier trained by Krishna et al. \[62\] on the <span class="smallcaps">CoLA</span> dataset \[116\], further referred to as <span class="smallcaps">CoLA</span>. To evaluate the local coherence of the generated text, we report the average cosine similarity between each $n$’th and $n+2$’th sentence \[88\].

<table>
<caption>Table 8: Summary of automatic metrics used in different tasks in Section 3.1. Order mostly follows paper’s narrative.</caption>
<thead>
<tr>
<th style="text-align: left;"><span><strong>Task</strong></span></th>
<th style="text-align: left;"><span><strong>Area</strong></span></th>
<th style="text-align: left;"><span><strong>Metric</strong></span></th>
<th style="text-align: left;"><span><strong>Description</strong></span></th>
<th style="text-align: left;"><span><strong>Reference</strong></span></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span><strong>Summarization</strong></span></td>
<td style="text-align: left;">Target similarity</td>
<td style="text-align: left;"><span class="math inline">$\rougel$</span></td>
<td style="text-align: left;">ROUGE-L</td>
<td style="text-align: left;"> Lin [70]</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Source similarity</td>
<td style="text-align: left;"><span class="smallcaps">OVL-3</span></td>
<td style="text-align: left;">N-grams overlap (N=3)</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Grammaticality</td>
<td style="text-align: left;"><span class="smallcaps">REP-4</span></td>
<td style="text-align: left;">Portion of duplicated N-grams (N=4)</td>
<td style="text-align: left;">Welleck et al. [117]</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Fluency</td>
<td style="text-align: left;"><span class="smallcaps">CoLA</span></td>
<td style="text-align: left;">Sentence fluency classifier score</td>
<td style="text-align: left;"> Krishna et al. [62]</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Attribution</td>
<td style="text-align: left;"><span class="smallcaps">SH-4</span></td>
<td style="text-align: left;">Seahorse-Large-Q4 score</td>
<td style="text-align: left;">Clark et al. [24]</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Semantic coverage</td>
<td style="text-align: left;"><span class="smallcaps">SH-5</span></td>
<td style="text-align: left;">Seahorse-Large-Q5 coverage score</td>
<td style="text-align: left;">Clark et al. [24]</td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;"><strong>Summary Expansion</strong></td>
<td style="text-align: left;">Grammaticality</td>
<td style="text-align: left;"><span class="smallcaps">REP-4</span></td>
<td style="text-align: left;">(see above)</td>
<td style="text-align: left;"> Welleck et al. [117]</td>
</tr>
<tr>
<td style="text-align: left;">Fluency</td>
<td style="text-align: left;"><span class="smallcaps">CoLA</span></td>
<td style="text-align: left;">(see above)</td>
<td style="text-align: left;"> Krishna et al. [62]</td>
</tr>
</tbody>
</table>

### 3.1.2 Summarization

#### Task and datasets.

When considering a relatively long document, a summarization task can be described as the act of generating a much shorter corresponding document that includes the essential information contained in the long document and the same logical structure linking the various pieces of essential information.

Summarization techniques can range from more extractive to more abstractive. Extractive techniques attempt to preserve in the summary the same vocabulary as that found in the long document, thereby shortening the long by removing details and superfluous wording. Abstractive techniques, on the other hand, attempt to produce the summary by rephrasing the essential pieces of information found in the long document. Our work focuses more on abstractive summarization, as such type of summarization cannot be performed without some form of understanding and reasoning.

We use the <span class="smallcaps">CNN DailyMail</span> \[47\] and <span class="smallcaps">XSum</span> \[80\] datasets. We also report results on the challenging <span class="smallcaps">LCFO</span> corpus which takes long documents as input, approx. 5k words \[27\]. The task is to provide abstractive summaries with lengths representing 20%, 10%, and 5% of the input document. Detailed statistics are provided in Table 9.

@lrrrrrrrH@ & & \#<span class="smallcaps">Llama2</span> Tokens & \#Sentences & \*Total, sentences\
(lr)3-5 (lr)6-8 Dataset & \#Docs & Q1 & Q2 & Q3 & Q1 & Q2 & Q3 &\

<span class="smallcaps">CNN DailyMail</span>& 11.5k & 605/61 & 892/78 & 1266/97 & 10/3 & 14/4 & 21/4 & 189k/45k\
<span class="smallcaps">XSum</span>& 11.3k & 273/25 & 445/30 & 735/35 & 25/1 & 30/1 & 35/1 & 193k/11k\
<span class="smallcaps">LCFO.5%</span>& 249 & 6559/341 & 7214/378 & 7916/418 & 209/12 & 295/15 & 527/18 & 99k/4k\
<span class="smallcaps">LCFO.10%</span>& 249 & 6559/654 & 7214/718 & 7916/796 & 209/22 & 295/27 & 527/32 & 99k/7k\
<span class="smallcaps">LCFO.20%</span>& 249 & 6559/1276 & 7214/1403 & 7916/1524 & 209/41 & 295/48 & 527/59 & 99k/13k\

#### Baselines.

For <span class="smallcaps">CNN DailyMail</span> and <span class="smallcaps">XSum</span>, we compare against several baselines of different architectures (encoder-decoder transformer, decoder-only LLMs) that are known to perform well on summarization tasks. For encoder-decoder transformer models, we use T5 \[93\]. For decoder-only LLMs, we choose <span class="smallcaps">Gemma</span>-7B, <span class="smallcaps">Llama</span>-3.1-8B and <span class="smallcaps">Mistral</span>-7B-v0.3. We chose the published instruction-tuned models to compare with the <span class="smallcaps">LCM</span> with the same training regime, and have a similar size (7B). Note that while T5 has much smaller sizes than the <span class="smallcaps">LCM</span>, this is compensated by using models that are fine-tuned explicitly on the target evaluation dataset.

<table>
<thead>
<tr>
<th style="text-align: left;"><span class="smallcaps">Model</span></th>
<th style="text-align: left;">Paradigm</th>
<th style="text-align: right;"><strong><span class="smallcaps">CNN DailyMail</span></strong></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: right;"><span class="math inline">$\rougel$</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">OVL-3</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">REP-4</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">CoLA</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">SH-4</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">SH-5</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span>3-10</span> Ground truth</td>
<td style="text-align: left;">—</td>
<td style="text-align: right;">100.00</td>
<td style="text-align: center;">0.170</td>
<td style="text-align: center;">0.684</td>
<td style="text-align: center;">0.850</td>
<td style="text-align: center;">0.683</td>
<td style="text-align: center;">0.586</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><p><span>0-10</span></p>
<p>T5-3B</p></td>
<td style="text-align: left;">SFT</td>
<td style="text-align: right;"><strong>37.56</strong></td>
<td style="text-align: center;">0.174</td>
<td style="text-align: center;">0.854</td>
<td style="text-align: center;">0.946</td>
<td style="text-align: center;">0.773</td>
<td style="text-align: center;">0.503</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span>0-10</span> <span class="smallcaps">Gemma-7B-IT</span></td>
<td style="text-align: left;">IFT</td>
<td style="text-align: right;">31.14</td>
<td style="text-align: center;">0.245</td>
<td style="text-align: center;">1.032</td>
<td style="text-align: center;">0.963</td>
<td style="text-align: center;">0.740</td>
<td style="text-align: center;">0.560</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Mistral-7B-v0.3-IT</span></td>
<td style="text-align: left;">IFT</td>
<td style="text-align: right;">36.06</td>
<td style="text-align: center;">0.200</td>
<td style="text-align: center;">0.780</td>
<td style="text-align: center;">0.972</td>
<td style="text-align: center;"><strong>0.780</strong></td>
<td style="text-align: center;">0.676</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama-3.1-8B-IT</span></td>
<td style="text-align: left;">IFT</td>
<td style="text-align: right;">34.97</td>
<td style="text-align: center;"><strong>0.248</strong></td>
<td style="text-align: center;">0.928</td>
<td style="text-align: center;"><strong>0.973</strong></td>
<td style="text-align: center;">0.763</td>
<td style="text-align: center;"><strong>0.692</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Two-Tower-7B-IT</span></td>
<td style="text-align: left;">IFT</td>
<td style="text-align: right;"><strong>36.47</strong></td>
<td style="text-align: center;">0.177</td>
<td style="text-align: center;"><strong>0.757</strong></td>
<td style="text-align: center;">0.767</td>
<td style="text-align: center;">0.723</td>
<td style="text-align: center;">0.459</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Model</span></td>
<td style="text-align: left;">Paradigm</td>
<td style="text-align: right;"><strong><span class="smallcaps">XSum</span></strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: right;"><span class="math inline">$\rougel$</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">OVL-3</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">REP-4</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">CoLA</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">SH-4</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">SH-5</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><p><span>3-10</span></p>
<p>Ground truth</p></td>
<td style="text-align: left;">—</td>
<td style="text-align: right;">100.00</td>
<td style="text-align: center;">0.108</td>
<td style="text-align: center;">0.399</td>
<td style="text-align: center;">0.987</td>
<td style="text-align: center;">0.352</td>
<td style="text-align: center;">0.418</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span>0-10</span> T5-3B</td>
<td style="text-align: left;">—</td>
<td style="text-align: right;">17.11</td>
<td style="text-align: center;">0.221</td>
<td style="text-align: center;">0.671</td>
<td style="text-align: center;">0.939</td>
<td style="text-align: center;">0.680</td>
<td style="text-align: center;">0.450</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span>0-10</span> <span class="smallcaps">Gemma-7B-IT</span></td>
<td style="text-align: left;">IFT</td>
<td style="text-align: right;">18.20</td>
<td style="text-align: center;">0.177</td>
<td style="text-align: center;">0.620</td>
<td style="text-align: center;">0.769</td>
<td style="text-align: center;">0.546</td>
<td style="text-align: center;">0.446</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Mistral-7B-v0.3-IT</span></td>
<td style="text-align: left;">IFT</td>
<td style="text-align: right;">21.22</td>
<td style="text-align: center;">0.162</td>
<td style="text-align: center;">0.480</td>
<td style="text-align: center;">0.922</td>
<td style="text-align: center;">0.633</td>
<td style="text-align: center;">0.621</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama-3.1-8B-IT</span></td>
<td style="text-align: left;">IFT</td>
<td style="text-align: right;">20.35</td>
<td style="text-align: center;"><strong>0.186</strong></td>
<td style="text-align: center;">0.501</td>
<td style="text-align: center;"><strong>0.941</strong></td>
<td style="text-align: center;"><strong>0.687</strong></td>
<td style="text-align: center;"><strong>0.658</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><p><span>0-10</span></p>
<p><span class="smallcaps">Two-Tower-7B-IT</span></p></td>
<td style="text-align: left;">IFT</td>
<td style="text-align: right;"><strong>23.71</strong></td>
<td style="text-align: center;">0.106</td>
<td style="text-align: center;"><strong>0.464</strong></td>
<td style="text-align: center;">0.683</td>
<td style="text-align: center;">0.358</td>
<td style="text-align: center;">0.284</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
</tbody>
</table>

#### Summarization results.

Table 10 contains the results of different baselines and our <span class="smallcaps">LCM</span> model for summarization (<span class="smallcaps">CNN DailyMail</span> and <span class="smallcaps">XSum</span>). We can notice that the <span class="smallcaps">LCM</span> produces competitive <span class="smallcaps">Rouge-L</span> scores when compared to a specifically tuned <span class="smallcaps">LLM</span>(T5-3B) and even surpasses the instruct-finetuned <span class="smallcaps">LLMs</span>. Our model tends to generate more abstractive summaries rather than extractive ones, as shown by the lower <span class="smallcaps">OVL-3</span> scores. The <span class="smallcaps">LCM</span> produces fewer repetitions compared to <span class="smallcaps">LLMs</span>, and more importantly, the repetition rate is closer to the ground truth one. The <span class="smallcaps">LCM</span> generates globally less fluent summaries according to <span class="smallcaps">CoLA</span> classifier. However, we can remark that even the human generated ground truth gets a lower score compared to the <span class="smallcaps">LLM</span>. A similar behavior is observed for the source attribution (<span class="smallcaps">SH-4</span>) and semantic coverage (<span class="smallcaps">SH-5</span>). This may be explained by model-based metrics that are more biased towards <span class="smallcaps">LLM</span> generated content.

#### Long-context summarization results.

Table 11 presents the results for long-context summarization (<span class="smallcaps">LCFO.5%</span>, <span class="smallcaps">LCFO.10%</span> and <span class="smallcaps">LCFO.20%</span>). This is a challenging task for most of the models. For example, <span class="smallcaps">Mistral-7B-v0.3-IT</span> seems to be unable to follow the length instruction of the summary–it always generates summaries which length is about 50% of the source. <span class="smallcaps">Mistral-7B-v0.3-IT</span> also has the highest <span class="smallcaps">SH-4</span> score, *i.e.,* source attribution. The summaries generated by <span class="smallcaps">Gemma-7B-IT</span> tend to be longer than requested, while <span class="smallcaps">Llama-3.1-8B-IT</span> generates summaries which length is the closest to the requested size.

The <span class="smallcaps">LCM</span> has only seen a limited amount of long documents in the pretraining and fine-tuning data. Nevertheless, it performs well for this task. It outperforms <span class="smallcaps">Mistral-7B-v0.3-IT</span> and <span class="smallcaps">Gemma-7B-IT</span> in the metric $\textsc{Rouge-L}$ for the 5 and 10% conditions, and is close to <span class="smallcaps">Gemma-7B-IT</span> for the 20% condition. We also observe that the <span class="smallcaps">LCM</span> yields high <span class="smallcaps">SH-5</span> scores for all conditions, *i.e.,* the summaries can be attributed to the source.

<table>
<thead>
<tr>
<th style="text-align: left;"><span class="smallcaps">Method</span></th>
<th style="text-align: left;">WR</th>
<th style="text-align: right;"><span class="smallcaps">LCFO.5%</span></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: right;"><span class="math inline">$\rougel$</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">OVL-3</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">REP-4</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">CoLA</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">SH-4</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">SH-5</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span>3-10</span> <span class="smallcaps">Gemma-7B-IT</span></td>
<td style="text-align: left;">0.107</td>
<td style="text-align: right;">25.21</td>
<td style="text-align: center;">0.151</td>
<td style="text-align: center;">4.711</td>
<td style="text-align: center;">0.688</td>
<td style="text-align: center;">0.357</td>
<td style="text-align: center;">0.174</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Mistral-7B-v0.3-IT</span></td>
<td style="text-align: left;">0.512</td>
<td style="text-align: right;">21.36</td>
<td style="text-align: center;"><strong>0.532</strong></td>
<td style="text-align: center;">5.997</td>
<td style="text-align: center;">0.854</td>
<td style="text-align: center;"><strong>0.656</strong></td>
<td style="text-align: center;">0.296</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama-3.1-8B-IT</span></td>
<td style="text-align: left;">0.076</td>
<td style="text-align: right;"><strong>37.67</strong></td>
<td style="text-align: center;">0.190</td>
<td style="text-align: center;">2.767</td>
<td style="text-align: center;"><strong>0.931</strong></td>
<td style="text-align: center;">0.488</td>
<td style="text-align: center;"><strong>0.314</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Two-Tower-7B-IT</span></td>
<td style="text-align: left;">0.060</td>
<td style="text-align: right;">26.88</td>
<td style="text-align: center;">0.162</td>
<td style="text-align: center;"><strong>2.473</strong></td>
<td style="text-align: center;">0.796</td>
<td style="text-align: center;">0.628</td>
<td style="text-align: center;">0.196</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: right;"><span class="smallcaps">LCFO.10%</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: right;"><span class="math inline">$\rougel$</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">OVL-3</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">REP-4</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">CoLA</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">SH-4</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">SH-5</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span>3-10</span> <span class="smallcaps">Gemma-7B-IT</span></td>
<td style="text-align: left;">0.150</td>
<td style="text-align: right;">29.25</td>
<td style="text-align: center;">0.164</td>
<td style="text-align: center;">6.427</td>
<td style="text-align: center;">0.667</td>
<td style="text-align: center;">0.377</td>
<td style="text-align: center;">0.194</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Mistral-7B-v0.3-IT</span></td>
<td style="text-align: left;">0.549</td>
<td style="text-align: right;">25.00</td>
<td style="text-align: center;"><strong>0.537</strong></td>
<td style="text-align: center;">6.289</td>
<td style="text-align: center;">0.848</td>
<td style="text-align: center;"><strong>0.660</strong></td>
<td style="text-align: center;">0.306</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama-3.1-8B-IT</span></td>
<td style="text-align: left;">0.128</td>
<td style="text-align: right;"><strong>42.85</strong></td>
<td style="text-align: center;">0.243</td>
<td style="text-align: center;">3.804</td>
<td style="text-align: center;"><strong>0.907</strong></td>
<td style="text-align: center;">0.486</td>
<td style="text-align: center;"><strong>0.310</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><p><span>0-10</span></p>
<p><span class="smallcaps">Two-Tower-7B-IT</span></p></td>
<td style="text-align: left;">0.089</td>
<td style="text-align: right;">29.38</td>
<td style="text-align: center;">0.202</td>
<td style="text-align: center;"><strong>3.00</strong></td>
<td style="text-align: center;">0.791</td>
<td style="text-align: center;">0.623</td>
<td style="text-align: center;">0.183</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: right;"><span class="smallcaps">LCFO.20%</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: right;"><span class="math inline">$\rougel$</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">OVL-3</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">REP-4</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">CoLA</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">SH-4</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"><span class="smallcaps">SH-5</span>(<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span>3-10</span> <span class="smallcaps">Gemma-7B-IT</span></td>
<td style="text-align: left;">0.257</td>
<td style="text-align: right;">33.32</td>
<td style="text-align: center;">0.201</td>
<td style="text-align: center;">9.188</td>
<td style="text-align: center;">0.603</td>
<td style="text-align: center;">0.425</td>
<td style="text-align: center;">0.239</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Mistral-7B-v0.3-IT</span></td>
<td style="text-align: left;">0.493</td>
<td style="text-align: right;">28.82</td>
<td style="text-align: center;"><strong>0.527</strong></td>
<td style="text-align: center;">5.806</td>
<td style="text-align: center;">0.858</td>
<td style="text-align: center;"><strong>0.658</strong></td>
<td style="text-align: center;">0.293</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama-3.1-8B-IT</span></td>
<td style="text-align: left;">0.179</td>
<td style="text-align: right;"><strong>46.92</strong></td>
<td style="text-align: center;">0.272</td>
<td style="text-align: center;">4.783</td>
<td style="text-align: center;"><strong>0.888</strong></td>
<td style="text-align: center;">0.485</td>
<td style="text-align: center;"><strong>0.315</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><p><span>0-10</span></p>
<p><span class="smallcaps">Two-Tower-7B-IT</span></p></td>
<td style="text-align: left;">0.140</td>
<td style="text-align: right;">31.74</td>
<td style="text-align: center;">0.253</td>
<td style="text-align: center;"><strong>3.664</strong></td>
<td style="text-align: center;">0.779</td>
<td style="text-align: center;">0.613</td>
<td style="text-align: center;">0.187</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
</tbody>
</table>

Finally, we observe that <span class="smallcaps">Llama-3.1-8B-IT</span> performs substantially better than the other <span class="smallcaps">LLMs</span>, according to $\textsc{Rouge-L}$, while all <span class="smallcaps">LLMs</span> have similar performance on the <span class="smallcaps">CNN DailyMail</span> and <span class="smallcaps">XSum</span> summarization tasks. This could be explained by training data contamination for <span class="smallcaps">Llama-3.1-8B-IT</span>, or by the fact that the other two <span class="smallcaps">LLMs</span> struggle to handle the long input context.

# 4 <span class="smallcaps">Large Concept Model</span> Extensions

In this section, we explore several extension of the <span class="smallcaps">Large Concept Model</span>. First, we evaluate the <span class="smallcaps">LCM</span> on the new task of summary expansion, *i.e.,* given a summary, create a longer text. We then showcase the good zero-shot generalization performance of the <span class="smallcaps">LCM</span>. Finally, we explore an approach to add higher level information beyond sentences.

## 4.1 <span class="smallcaps">Summary Expansion</span>

#### Task and datasets.

When considering a short and concise document that has similar properties to those of a summary (i.e., mainly a stand-alone document that abstracts from details), a summary expansion task can be described as the act of generating a much longer document that preserves the essential elements found in the corresponding short document, as well as the logical structure that connects such elements. As this is a more freely generative task, an additional requirement to be taken into consideration is that of coherence (for example, the detailed information included in one generated sentence should not contradict that included in another sentence). The summary expansion task presented here consists in taking summaries as inputs, from <span class="smallcaps">CNN DailyMail</span> and <span class="smallcaps">XSum</span>, and generating a long document. Note that the goal is not to recreate the factual information of the initial document rather than evaluating the capability of the model to extend the input text in a meaningful and fluent way. We use similar baselines and metrics as in the previous section 3.1.2.

| <span class="smallcaps">CNN DailyMail</span> |  |  |  |  |  |  |
|:---|---:|---:|:--:|:--:|:--:|:--:|
| <span class="smallcaps">Method</span> | WR | $\rougel$($\uparrow$) | <span class="smallcaps">OVL-3</span>($\uparrow$) | <span class="smallcaps">REP-4</span>($\downarrow$) | <span class="smallcaps">CoLA</span>($\uparrow$) |  |
| 2-6 <span class="smallcaps">Gemma-7B-IT</span> | 6.8 | 35.54 | 0.801 | 2.104 | 0.951 |  |
| <span class="smallcaps">Mistral-7B-v0.3-IT</span> | 6.4 | 34.24 | 0.817 | **2.063** | **0.959** |  |
| <span class="smallcaps">Llama-3.1-8B-IT</span> | 8.5 | **37.76** | **0.822** | 2.582 | 0.844 |  |
| 0-6 <span class="smallcaps">Two-Tower-7B-IT</span> | 6.3 | 30.85 | 0.726 | 2.911 | 0.474 |  |
| <span class="smallcaps">XSum</span> |  |  |  |  |  |  |
| <span class="smallcaps">Method</span> | WR | $\rougel$($\uparrow$) | <span class="smallcaps">OVL-3</span>($\uparrow$) | <span class="smallcaps">REP-4</span>($\downarrow$) | <span class="smallcaps">CoLA</span>($\uparrow$) |  |
| 2-6 <span class="smallcaps">Gemma-7B-IT</span> | 19.5 | 17.89 | **0.963** | 10.238 | 0.116 |  |
| <span class="smallcaps">Mistral-7B-v0.3-IT</span> | 1.6 | **29.31** | 0.893 | 2.268 | **0.939** |  |
| <span class="smallcaps">Llama-3.1-8B-IT</span> | 19.8 | 28.84 | 0.915 | 2.543 | 0.898 |  |
| 0-6 <span class="smallcaps">Two-Tower-7B-IT</span> | 7.1 | 23.82 | 0.561 | **1.542** | 0.603 |  |

#### Results.

Table 12 shows the results of the summary expansion for <span class="smallcaps">CNN DailyMail</span> and <span class="smallcaps">XSum</span>. First of all, regarding the word count ratio, we can see different behaviours for the two corpora. For <span class="smallcaps">CNN DailyMail</span>, the models tend to generate texts that are 6 times larger than the input. <span class="smallcaps">Llama-3.1-8B-IT</span> produces even longer outputs (factor 8 instead of 6). But for <span class="smallcaps">XSum</span>, while <span class="smallcaps">Gemma-7B-IT</span> and <span class="smallcaps">Llama-3.1-8B-IT</span> generate very long texts (almost 20 times longer than the prompt), the <span class="smallcaps">LCM</span> generates output of approximately the same length ratio as for <span class="smallcaps">CNN DailyMail</span>. Only <span class="smallcaps">Mistral-7B-v0.3-IT</span> fails to generate long outputs for this corpus.

Then, we clearly see a different trend compared to the summarization task. The <span class="smallcaps">LLMs</span> get higher <span class="smallcaps">Rouge-L</span> scores compared to the <span class="smallcaps">LCM</span>. As mentioned above, the goal of this task is not to recreate the original document. However, the $\rougel$ score tells us how much of the content of the full document can be recreated. Contrary to the <span class="smallcaps">LLMs</span>, our model tends to generate different sentences compared to the original document from which the summary has been created (with an exception for <span class="smallcaps">Gemma-7B-IT</span> on <span class="smallcaps">XSum</span>). This is expected since our model generates embeddings that are then processed by a decoder trained on a translation task that tends to paraphrase the initial content. However, the <span class="smallcaps">CoLA</span> results show that this comes along with lower fluency, especially for <span class="smallcaps">CNN DailyMail</span>.

## 4.2 Zero-shot generalization performance

<span class="smallcaps">SONAR</span> is a semantic space that can represent 200 languages. In this paper, all experiments presented so far have been done on English text. In this section, we explore the capability of our proposed <span class="smallcaps">LCM</span> approach to process other languages in a zero-shot fashion by leveraging <span class="smallcaps">SONAR</span>’s ability to represent multilingual data.

We use the <span class="smallcaps">XLSum</span> \[45\] corpus, a large scale multilingual abstractive news summarization benchmark covering 45 languages. We score model outputs using the multilingual rouge scoring scripts released with the benchmark.[^5] Note that <span class="smallcaps">Rouge-L</span> scores are heavily dependent on language-specific text tokenization and stemming. Unless provided in the aforementioned scripts, we tokenize the model outputs and references with the default tokenization from Lin \[70\]. Languages like Korean, Telugu and Tamil can benefit from a more appropriate stemming and tokenization.

We compare the LCM performance with <span class="smallcaps">Llama-3.1-8B-IT</span> which officially supports eight languages: English, German, French, Italian, Portuguese, Hindi, Spanish, and Thai. According to The Llama3 team \[109\], the model has seen many additional languages during pretraining, but was instruction finetuned on those eight languages only. The <span class="smallcaps">LCM</span>, on the other hand, has never seen any language other than English, and we do not use the English <span class="smallcaps">XLSum</span> training data either.

![](images/d54b14420fb0afdca468bbdba555c19367f09ee988c74a2c45e29789cd2ad6e7.webp)

Figure 16: <span class="math inline">$\textsc{Rouge-L}$</span> scores on <span class="smallcaps">XLSum</span> for <span class="smallcaps">Llama-3.1-8B-IT</span> and <span class="smallcaps">Two-Tower-7B-IT</span>.

We report <span class="smallcaps">Rouge-L</span> scores for 42 languages in Figure 16. Three languages were excluded since they are currently not supported by <span class="smallcaps">SONAR</span>: Pidgin, Serbian in Latin script and Uzbek in Cyrillic script. The <span class="smallcaps">LCM</span> substantially outperforms <span class="smallcaps">Llama-3.1-8B-IT</span> on English (23.5 compared to 20.7 <span class="smallcaps">Rouge-L</span>) and on the average over all six languages officially supported by both models and included in <span class="smallcaps">XLSum</span>(20.2 versus 19.7 <span class="smallcaps">Rouge-L</span>).[^6] We also observe that the <span class="smallcaps">LCM</span> generalizes very well to many other languages, in particular low-resource languages like Southern Pashto, Burmese, Hausa or Welsch which all have $\textsc{Rouge-L}$ scores greater than 20. Other well performing low-resource languages are Somali, Igbo or Kirundi. Finally, the <span class="smallcaps">LCM</span> obtains a $\textsc{Rouge-L}$ score of 30.4 on Vietnamese. Overall, these results highlight the impressive zero-shot generalization performance of the <span class="smallcaps">LCM</span> to languages it has never seen.

## 4.3 Exploring explicit planning

When writing long-form text, it is often practical to first think about how to structure our narrative. Indeed Dijk \[30\] states that all texts have an innate macrostructure *i.e.,* a global discourse structure spanning the entirety of the text. In general scientific discourse, one such macrostructure is that of problem-solving \[46\], where an author must first motivate and describe the problem, before proposing an appropriate solution.

Composing such a macrostructure is no easy task. Yet in the realm of <span class="smallcaps">LLMs</span>, there have been many recent efforts to help guide model generation using similar structures. One such popular approach is that of creating outlines, which provide a high-level overview of the desired narrative \[68\]. An alternative approach to outlines is creating summaries of future targets, which the model can then expand upon \[107\].

Given the nature of the <span class="smallcaps">LCM</span> operating at the concept level, it naturally creates long-form output. Therefore, it is important to ensure that the model is capable of creating coherent generations given the multitudes of possibilities for next concept prediction. In order to address this, we envision an explicit capability for planning. Similar to creating summaries, we propose a complementary *planning model* which creates a high-level overview of what should be generated next, given the prior context. The proposed plan could span multiple concepts, such as a paragraph. The <span class="smallcaps">LCM</span> is conditioned on this plan, before it then generates the subsequent output sequence.

Operationally the model predicts auto-regressively a sequence of concepts followed by a *break* concept, which represents a natural topic cadence such as a paragraph break. Once the *break* concept is predicted, the large planning model (LPM) generates a plan in order to condition the <span class="smallcaps">LCM</span> for prediction of the subsequent sequence. The model then continues generation as usual conditioned on both the prior concepts and the proposed plan. An overview of the approach is shown in Figure 17.

![](images/3aff6f5f25e50419bd3bb77cb6d7c94226e951a5394de4c0f91a3373e9cd880e.webp)

Figure 17: <span class="smallcaps">LCM</span> conditioned on both the prior context and a high-level plan for the next sequence.

Although we envision a separate (but complementary) model for planning, we present here an initial experiment using a simplified single-model approach where the <span class="smallcaps">LCM</span> is trained in a multitask setting to also predict both the *break* concepts and plans. Additionally, instead of the idealized plan spanning multiple concepts (such as a paragraph), we use a single concept in order to capture what should come next (i.e. a *plan* concept). We call this simplified multitask approach a Large Planning Concept Model (<span class="smallcaps">LPCM</span>).

### Methodology

In order to evaluate this single-model approach, we perform an ablation study. As a baseline method, we train a <span class="smallcaps">One-Tower</span><span class="smallcaps">LCM</span>(cf. Section 2.3.3) without any visibility to *break* or *plan* concepts. We then subsequently train a <span class="smallcaps">LPCM</span> with the same number of parameters as the baseline. Both models were trained on the same data[^7] for the same number of steps.

#### Data preprocessing.

In order to represent *break* concepts, we begin by first segmenting the data into paragraphs. Given that most real world datasets are absent of paragraph structure (or it is not easy to recover), we apply the Segment Any Text \[38\] paragraph splitting API[^8]. We additionally force each paragraph to be less than 10 sentences, and merge small (e.g. one sentence) consecutive paragraphs together. In order to represent *plan* concepts, we generate synthetic high-level topic description for each preceding segmented paragraph using an existing open-sourced <span class="smallcaps">LLM</span>, namely Llama-3.1-8B-IT, which offers a good trade-off between the generated topic quality and the generation speed. The system prompt used to generate these topic descriptions is listed in Section C. In total we process approximately $\textrm{320M}$ paragraphs with topic descriptions, spanning $\textrm{1.5B}$ segmented concepts (i.e. approximately $\textrm{30B}$ tokens).

#### Metrics.

We focus on coherence as our main measure of evaluation. Previous ablations (cf. Section 2.4) used the coherence metric introduced by Jwalapuram et al. \[57\]. However, we explore here <span class="smallcaps">LLM</span>-as-a-judge as an alternative. Specifically, we use Llama-3.1-8B-IT in order to evaluate the coherence of the generated model outputs, which is prompted to return an overall coherence score between $\left[0, 5\right]$. The prompt used is listed in Section D. In order to validate this prompt, we evaluate it against a dataset of human judgements introduced by Jwalapuram et al. \[57\], and observed it reported an agreement[^9] with human annotators which improves upon their coherence model. We therefore choose this metric for our evaluation. To be consistent across both model results, we do not include the special *break* or *plan* concepts generated by the <span class="smallcaps">LPCM</span> when calculating coherence scores.

|                                     | Llama-3.1-8B-IT ($\uparrow$) |
|:-----------------------------------:|:----------------------------:|
| <span class="smallcaps">LPCM</span> |     **2.82** $\pm$ 0.62      |
|              Baseline               |       2.74 $\pm$ 0.70        |

Table 13: <span class="smallcaps">LPCM</span> ablation coherence score results.

### Results

We provide the results of our ablation experiment in Table 13. Results are reported over a held-out subset of <span class="smallcaps">Cosmopedia</span>\[15\] following instruction fine-tuning, similar to previous ablations (cf. Section 2.4). We observe that the <span class="smallcaps">LPCM</span> achieves significantly[^10] higher coherence scores (significance was measured using a paired t-test) than the baseline <span class="smallcaps">One-Tower</span><span class="smallcaps">LCM</span>. This finding suggests that the <span class="smallcaps">LPCM</span> is capable of producing significantly more coherent outputs than the <span class="smallcaps">LCM</span> as a result of the additional structure coming from predicted plan concepts, helping the <span class="smallcaps">LPCM</span> produce a more coherent narrative, which is essential for the objective of generating long-form output.

# 5 Related work

## 5.1 Sentence representations

#### Multilingual sentence representations

Learning effective sentence embeddings has been a well studied subject in recent years. Significant progress has been made in this field, largely due to the capabilities of transformer-based language models that by learning contextual representations for individual tokens \[28, 25\], are able to effectively learn the semantics of language. However, such models are not optimal to create sentence representations.

Following approaches built upon these initial works, and aimed at learning general sentence representations, leveraging dual encoder architectures \[43, 94, 81\]. These architectures encode the source and target into a common embedding space, and use a distance-based metric to create an alignment loss that approximate semantically identical sentences. Such architectures have been extended to leverage multilingual data to create general, aligned embedding spaces across languages \[37, 54, 104\]. Initial approaches leveraged the contrastive loss to align translations across languages \[37, 118\], using only translation data to train. Other architectural changes, namely using token-level objectives combined with the sentence level objectives, have proven useful to improve the quality of multilingual sentence representations based on translation data only \[69, 54\]. Recent approaches explore using data from other tasks, besides translation data, to increase the generality of the sentence representations \[115, 78\]. Other approaches change their embeddings per task, either with task-specific prompts \[115, 105, 66\] or with task-specific parameters \[104\].

Another successful line of work to create general purpose, multilingual, sentence representations is to leverage the translation objective. <span class="smallcaps">LASER</span> \[5\], and <span class="smallcaps">SONAR</span>\[35\] leverage an encoder-decoder architecture, with a fixed-size sentence representation between the encoder and the decoder, trained with a translation objective. <span class="smallcaps">SONAR</span> is initialized from the NLLB-200 model \[85\], and covers 200 languages, making it one of the open-source models with the widest language coverage. <span class="smallcaps">SONAR</span> also provides open-source speech encoders aligned to their sentence encoders for 73 languages \[98\], aligned through a teacher-student approach. <span class="smallcaps">SONAR</span> has been used as the basis for several works \[98, 99, 19\], and its speech decoders have been extended to keep the expressiveness of the original speech \[34\].

#### Joint speech/text sentence representations

There has been a large body of research on unsupervised representation learning for monolingual \[10\] and multilingual speech \[8\], with recently w2v-bert \[23\] that combines contrastive learning and masked language modeling to learn self-supervised representations from speech. Other works explored multilingual and multimodal (speech/text) pre-training methods, including mSLAM \[12\]. Finally, Duquenne et al. \[32\], followed by Khurana et al. \[59\], introduced multilingual and multimodal sentence embeddings, extending a pre-existing multilingual text sentence embedding space to the speech modality with a distillation approach. Duquenne et al. et al. \[33, 36\] also showed that it is possible to efficiently decode multilingual speech sentence embeddings with decoders trained on text sentence embeddings into different languages, to perform zero-shot speech translation.

#### <span class="smallcaps">LLM</span> based sentence representations

Several text representation methods have been proposed which are based on existing <span class="smallcaps">LLMs</span>. Wang et al. \[114\] proposed extracting text embeddings from the last token of LLMs fine-tuned with instructions on contrastive data. Lee et al. \[64\] improved text embedding capabilities of fine-tuned LLMs by removing the causal attention mask and applying extra nonlinear layers before pooling the token embeddings. Embeddings as a service are supported by some commercial LLM providers, for example, <span class="smallcaps">Mistral-embed</span>.[^11] Such embeddings proved competitive on retrieval benchmarks; however, to the best of our knowledge, their applicability to reconstructing the texts back from the embedding space has not been demonstrated.

## 5.2 Multilingual <span class="smallcaps">LLMs</span>

Most of the leading <span class="smallcaps">LLMs</span> have been trained on texts in several languages. Table 1 summarizes the coverage of several of them. Nevertheless, the pretraining data of these <span class="smallcaps">LLMs</span> seems to be mainly English texts. For example, The Llama3 team \[109\] mentions that pretraining data contains significantly more English texts, requiring continued pre-training with multilingual data, out of which 34.6% is translated reasoning data.

There are also several efforts to train <span class="smallcaps">LLMs</span> optimized on specific languages, e.g. <span class="smallcaps">LeoLM</span> for German,[^12] <span class="smallcaps">Fuano</span> for Italian \[9\], <span class="smallcaps">ALLaM</span> for Arabic \[14\], and several models for Chinese: <span class="smallcaps">ErniBot</span>,[^13] <span class="smallcaps">Tongyi Qianwen</span>,[^14] or <span class="smallcaps">ChatGLM</span> \[108\]. Some adaptations of LLMs to a massive number of languages also exist. LOLA \[103\] is a recent mixture-of-experts LLM supporting 160 languages, MALA-500 \[55\] adapts LLaMA2 to 546 languages. However, such models typically face a trade-off between language coverage and other capabilities. For example, the Aya model \[112\], following instructions in 101 languages, was superseded by Aya-23 \[6\] that exchanged some breadth for depth, focusing on 23 languages only. The LCM architecture, combining a language-agnostic model for knowledge and reasoning with potentially language-specialized encoders and decoders, is expected to exhibit this trade-off to a lesser extent.

## 5.3 Alternative <span class="smallcaps">LLM</span> architectures

Predicting the next state in the embedding space is a core idea of the Joint Embedding Predictive Architecture (<span class="smallcaps">Jepa</span>) proposed by LeCun \[63\]. This idea has been implemented for images (<span class="smallcaps">I-JEPA</span> by Assran et al. \[7\]) and video (<span class="smallcaps">V-JEPA</span> by Bardes et al. \[13\]) as a self-supervised approach to learning representations. For language, equivalent models have not yet been explored.

#### Sentence embeddings for language modeling.

For text completion, Ippolito et al. \[53\] proposed a sentence-level language model operating by choosing the next sentence from a finite set of candidates. Their model demonstrated success in selecting appropriate continuations for short stories, but it has not been scaled to longer inputs or to fully generative outputs. Golestani et al. \[41\] studied a similar problem in the even more restrictive sentence ordered setting, but with a more thorough study of architectural choices. The INSET architecture \[52\] solves the sentence infilling task by combining a denoising autoencoder that encodes sentences into fixed-size vectors and decodes them back and a bidirectional transformer that predicts the embedding of a missing sentence.

Marfurt and Henderson \[76\] and \[26\] used predicted next sentence embeddings in a fully generative setting, for summarization and generic language modeling, respectively. However, their architectures considered sentence-level connections only as an addition to the token-level connections across sentences, not as their replacement.

In a recent work of An et al. \[3\], the SentenceVAE architecture performs language modeling on the sentence level using a sentence encoder to prepare the inputs and a sentence decoder to produce the outputs. However, its input and output embedding spaces are not tied, so the inference is only possible by decoding each predicted sentence into text and then re-encoding it for adding it to the context.

#### Language modeling with diffusion.

A series of more recent works tried adapting diffusion modeling, originally developed for continuous data, to the discrete text domain. The PLANNER architecture \[124\] consists of a variational autoencoder for paragraphs and a diffusion model trained to predict latent autoencoder representations conditional on the textual context or on the class label. Lovelace et al. \[73\] augmented a decoder-only language model with an encoded semantic proposal of the continuation text, with an easily guidable diffusion model predicting the embedding of the next proposal. A TEncDM model \[100\] performs diffusion in the space of contextual token embeddings which are then decoded non-autoregressively.

Some applications of diffusion to sequence modeling have targeted the planning capabilities of the sequence models. Semformer \[120\] proposed training transformers language models to plan several steps ahead by including special planning tokens, the representations of which are trained to be informative about the future tokens. Ye et al. \[119\] applied discrete diffusion to language models as an alternative to autoregressive generation, more suitable for tasks that require multi-step planning. Ubukata et al. \[111\] give an overview of applications of diffusion for planning tasks, but most of them are not concerned with the language domain.

Overall, while many of the previous works used hidden representations for language modeling or related tasks, all of them either relied on token-level inputs or outputs, or were not intented for generating texts of arbitrary length. The <span class="smallcaps">LCM</span> seems to be the first fully generative language model implemented fully in a highly semantic, reconstructable sentence representation space.

# 6 Limitations

In this section we discuss the possible limitations of the presented Large Concept Modeling approach.

#### Choice of the embedding space.

The choice and design of the embedding space plays a crucial role in the <span class="smallcaps">LCM</span> modeling approach.

- The <span class="smallcaps">SONAR</span> embedding space was chosen for its good multilingual and multimodal representations, as well as the availability of a massively multilingual decoder, which achieves excellent results in both translation and auto-encoding. However, the <span class="smallcaps">SONAR</span> model was trained on very specific training data, namely bitext machine translation data containing rather short sentences. This has several consequences:

  1.  <span class="smallcaps">SONAR</span> is trained to sustain a local geometry (sentences with very similar meanings are geometrically close) with no special guarantees for sentences that are only loosely related. Yet, predicting next sentences distribution requires the space to operate well globally.

  2.  <span class="smallcaps">SONAR</span> auto-encodes surprisingly well texts containing links, references, or merely numbers or code data. Yet, such texts tend to be fragile, highlighting a distribution mismatch between the <span class="smallcaps">SONAR</span> training data and commonly used <span class="smallcaps">LLM</span> pre-training text corpora. Therefore, the accurate prediction of the sentences containing such a content (non-negligible in <span class="smallcaps">LCM</span> pre-training data) will be hard for any <span class="smallcaps">LCM</span><span class="smallcaps">SONAR</span> based model. For instance, the factuality of fragile generated sentences may easily be compromised.

- Using a frozen encoder represents some interesting trade-offs. Any frozen encoder which is learned in a different data context, and with no a-priori strong connection to <span class="smallcaps">LCM</span> modeling, may be suboptimal compared to encoders that are learned in an end-to-end fashion (with the loss coming from the decoder). At the same time, learning an encoder within end-to-end training can be challenging and the resulting space is not guaranteed to result in good semantic representations shared across languages and modalities.

  Training the concept representation and the <span class="smallcaps">LCM</span> end-to-end would also be less data and compute efficient since all modeling data should be multilingual and -modal, bearing the risk of modality competition.

#### Concept granularity

- In this work, the definition of concepts is interpreted at sentence level. However, the manifold of possible next sentences is very wide, attributing a proper probability to each of such sentences is much harder (even with a modeling within the latent space) that to the discrete set of tokens.

- In NLP, we encounter sentences of variable length. Combinatorial complexity of possible next sentences grows exponentially with the maximum character length. The choice of granularity for <span class="smallcaps">LCM</span> is not trivial as long sentences (\>120 characters) could reasonably be considered as several concepts. However, any finer splitting of such sentences does not necessary separate well these concepts. This shows the limitation of a fixed size embedding representation for one sentence. Text splitting (such as sentence splitting) or one-to-many mapping of a sentence into several embeddings is a major future direction of research.

- Each document in a training corpus typically contains a sequence of unique sentences or a little number of repetitions. This data sparsity effect manifests as well at large corpora level: the large majority of sentences are merely unique. In principle, this issue can be addressed with higher-level semantic embedding representations. These higher-level representations come with trade-off between requirement of lossless data encoding (think of named-entities or numbers, critical in many language modeling tasks) and good level of abstraction to enable reasoning capabilities. Compared to a monolingual auto-encoder which would simply compress input sentences, <span class="smallcaps">SONAR</span> offers semantic representations with good auto-encoding quality but still certainly sacrificing generalization capacities.

- This generalization issue can be partially mitigated by splitting or encoding input text as new conceptual units which are more commonly shared across source documents. This is in the spirit of stemming or lemmatization techniques studied in NLP for words. That being said, building such conceptual units that are also language and modality agnostic is a challenging task. Such shared multilingual and multimodal conceptual units are also key for generalization across languages and across modalities. To maximize cross-lingual and cross-modal transfers, <span class="smallcaps">Large Concept Models</span> should be exposed to a richer variety of multilingual and multi-modal data.

#### Continuous versus discrete

- Diffusion modeling has proven to be very efficient in generative modeling of continuous data like images or speech. As previously stated, sentences in the <span class="smallcaps">SONAR</span> space, despite being represented as continuous vectors, remain discrete combinatorial objects. This makes diffusion modeling struggle on the text modality (either at word or sentence embedding level).

- The contrastive nature of cross-entropy loss based on softmax outputs which is used for next token prediction plays a critical role for many downstream task where higher accuracy is required (e.g. MCQ tasks, code or math generation). On the opposite, continuous diffusion modeling does not allow to integrate such a contrastive objective.

- The <span class="smallcaps">Quant-LCM</span> could be a way to address the discrete nature of text while modeling on coarse-to-fine semantic units shared across languages and modalities. The limited performance of the <span class="smallcaps">Quant-LCM</span> approaches presented in this paper may be explained by the fact that <span class="smallcaps">SONAR</span> space was not trained to be efficiently quantizable, yielding a significant number of codebooks and a large amount of units per codebook. Therefore, the current <span class="smallcaps">SONAR</span> quantization suffers from the exponentially increasing number of RVQ units combinations which does not solve the data sparsity/uniqueness issue discussed earlier. This indicates once again the importance of developing a new representation space, either continuous or discrete, for the <span class="smallcaps">Large Concept Model</span>.

# 7 Acknowledgments

We would like to thank Robbie Adkins, Can Balioglu, Joy Chen, Pascale Fung, Jason Holland, Amita Kamath, Justine Kao, Sagar Miglani, Alice Rakotoarison, Abhilasha Sancheti, Arjang Talattof, Ellen Tan, Carleigh Wood, Shireen Yates, Bokai Yu and Luke Zettlemoyer for comments and suggestions on this work, as well helping us to improve this paper.

# 8 Conclusion and Future Work

Current best practice for large scale language modeling is to operate at the token level, i.e. to learn to predict the next tokens given a sequence of preceding tokens. There is a large body of research on improvements of <span class="smallcaps">LLMs</span>, but most works concentrate on incremental changes and do not question the main underlying architecture. In this paper, we have proposed a new architecture, named a <span class="smallcaps">Large Concept Model</span>(<span class="smallcaps">LCM</span>), which substantially differs from current <span class="smallcaps">LLMs</span> in two aspects: 1) all modeling is performed in a high-dimensional embedding space instead of on a discrete token representation; and 2) modeling is not instantiated in a particular language or modality, but at a higher semantic and abstract level. We have named the general form of this representation a *“concept”*.

In this paper, to verify the feasibility of the high-level idea, we have assumed that a concept corresponds to a sentence in the text domain, or an equivalent speech segment, and that the embeddings are obtained by the freely available <span class="smallcaps">SONAR</span> sentence encoder \[35\]. With respect to the specific architecture of the <span class="smallcaps">LCM</span>, we have first shown that directly minimizing the MSE loss in the embedding space does not yield good results. We then explored several architectures based on a diffusion process: the <span class="smallcaps">One-Tower</span> and <span class="smallcaps">Two-Tower</span><span class="smallcaps">LCM</span>, as well as a <span class="smallcaps">Quant-LCM</span> which uses quantization of SONAR representations and then modeling on these discrete units. These ablation experiments were performed with models with 1.6B parameters and focused on the generative task of continuing a sequence of sentences. We have then scaled our models to a size of 7B parameters and instruction-finetuned them on several summarization and summary expansion tasks. We provide a detailed comparison to other public models of the same size, namely <span class="smallcaps">Gemma</span>, <span class="smallcaps">Mistral</span> and <span class="smallcaps">Llama</span>.

By design, a <span class="smallcaps">LCM</span> exhibits strong zero-shot generalization performance. In this paper, we trained models on English texts only, and applied them to text in other languages, without any additional training data, neither aligned nor unlabeled. The <span class="smallcaps">LCM</span> outperforms <span class="smallcaps">Llama-3.1-8B-IT</span> on English and on the average over foreign languages officially supported by the <span class="smallcaps">LLM</span>. The <span class="smallcaps">LCM</span> itself could also be trained on multilingual- and model data to acquire knowledge from these sources. We will explore this in future versions of the <span class="smallcaps">LCM</span>. In short, all languages and modalities are first class citizens and handled equally at all stages of a <span class="smallcaps">LCM</span>.

We have observed that next sentence prediction is substantially more challenging than next token prediction. First, given that we operate in an embedding space and at a higher semantic level, the number of possible sentences is virtually unlimited, while token vocabularies are usually in the range of 100k. Second, even given a long context, there is unavoidably more ambiguity in choosing the next sentence than the next token. And third, the usual softmax output layer over the fixed size token vocabulary provides a normalized probability distribution over all possible token continuations. Theoretically, a diffusion process should be able to learn a probability distribution over an output embedding space, but our current experimental evidence indicates that more research is needed to take full advantage of the properties of <span class="smallcaps">Large Concept Models</span>. As an example, the ability to sample multiple embeddings and associate a score would enable beam search to find the best sequence of sentences. Finally, small modeling errors could yield predictions in the embedding space which do not correspond to valid sentences, i.e. that cannot be decoded into a syntactically and semantically correct sentence. We will work on alternative concept embeddings to <span class="smallcaps">SONAR</span> which would be better suited to the next sentence prediction task, and would improve modeling approaches in that concept embedding space.

We see the models and results discussed in this paper as a step towards increasing scientific diversity and a move away from current best practice in large scale language modeling. We acknowledge that there is still a long path to reach the performance of current flagship <span class="smallcaps">LLMs</span>. This will require of course further improving the core architecture, but also careful data selection and curation, extensive ablations, optimized and diverse instruction fine-tuning, and finally, scaling to models with more than 70B parameters.

We open-source the full training code of all our <span class="smallcaps">LCM</span> variants, together with a set of supporting scripts,[^15] to make it easy for other teams to train <span class="smallcaps">LCM</span> models. By these means, we hope to foster research on alternative <span class="smallcaps">LLMs</span> and contribute to advance the field of machine intelligence.

## References

[1] A. Aghajanyan, L. Yu, A. Conneau, W.-N. Hsu, K. Hambardzumyan, S. Zhang, S. Roller, N. Goyal, O. Levy, and L. Zettlemoyer. Scaling laws for generative mixed-modal language models. In *International Conference on Machine Learning*, pages 265–279. PMLR, 2023.

[2] E. Almazrouei, H. Alobeidli, A. Alshamsi, A. Cappelli, R. Cojocaru, M. Debbah, Étienne Goffinet, D. Hesslow, J. Launay, Q. Malartic, D. Mazzotta, B. Noune, B. Pannier, and G. Penedo. The Falcon series of open language models. *ArXiv*, abs/2311.16867, 2023. URL <https://arxiv.org/pdf/2311.16867>.

[3] H. An, Y. Chen, Z. Sun, and X. Li. : Enable next-sentence prediction for large language models with faster speed, higher accuracy and longer context. *arXiv preprint arXiv:2408.00655*, 2024.

[4] Anthropic. The Claude 3 model family: Opus, sonnet, haiku, 2024. URL <https://www-cdn.anthropic.com/de8ba9b01c9ab7cbabf5c33b80b7bbc618857627/Model_Card_Claude_3.pdf>.

[5] M. Artetxe and H. Schwenk. Massively multilingual sentence embeddings for zero-shot cross-lingual transfer and beyond. *TACL*, pages 597–610, 2019.

[6] V. Aryabumi, J. Dang, D. Talupuru, S. Dash, D. Cairuz, H. Lin, B. Venkitesh, M. Smith, K. Marchisio, S. Ruder, et al. Aya 23: Open weight releases to further multilingual progress. *arXiv preprint arXiv:2405.15032*, 2024.

[7] M. Assran, Q. Duval, I. Misra, P. Bojanowski, P. Vincent, M. Rabbat, Y. LeCun, and N. Ballas. Self-supervised learning from images with a joint-embedding predictive architecture. *ArXiv*, abs/2301.08243, 2024. URL <https://arxiv.org/pdf/2301.08243>.

[8] A. Babu, C. Wang, A. Tjandra, K. Lakhotia, Q. Xu, N. Goyal, K. Singh, P. von Platen, Y. Saraf, J. Pino, A. Baevski, A. Conneau, and M. Auli. . In *Proc. Interspeech 2022*, pages 2278–2282, 2022. .

[9] A. Bacciu, G. Trappolini, A. Santilli, E. Rodolà, and F. Silvestri. : The italian large language model that will leave you senza parole! *ArXiv*, abs/2306.14457, 2024. URL <https://arxiv.org/pdf/2306.14457>.

[10] A. Baevski, Y. Zhou, A. Mohamed, and M. Auli. wav2vec 2.0: A framework for self-supervised learning of speech representations. *NeurIPS*, 33: 12449–12460, 2020.

[11] C. Balioglu. fairseq2, 2023. URL <http://github.com/facebookresearch/fairseq2>.

[12] A. Bapna, C. Cherry, Y. Zhang, Y. Jia, M. Johnson, Y. Cheng, S. Khanuja, J. Riesa, and A. Conneau. mslam: Massively multilingual joint pre-training for speech and text. *arXiv preprint arXiv:2202.01374*, 2022.

[13] A. Bardes, Q. Garrido, J. Ponce, X. Chen, M. Rabbat, Y. LeCun, M. Assran, and N. Ballas. Revisiting feature prediction for learning visual representations from video. *ArXiv*, abs/2404.08471, 2024. URL <https://arxiv.org/pdf/2404.08471>.

[14] M. S. Bari, Y. Alnumay, N. A. Alzahrani, N. M. Alotaibi, H. A. Alyahya, S. AlRashed, F. A. Mirza, S. Z. Alsubaie, H. A. Alahmed, G. Alabduljabbar, R. Alkhathran, Y. Almushayqih, R. Alnajim, S. Alsubaihi, M. A. Mansour, M. Alrubaian, A. Alammari, Z. Alawami, A. Al-Thubaity, A. Abdelali, J. Kuriakose, A. Abujabal, N. Al-Twairesh, A. Alowisheq, and H. Khan. : Large language models for arabic and english. *ArXiv*, abs/2407.15390, 2024. URL <https://arxiv.org/pdf/2407.15390>.

[15] L. Ben Allal, A. Lozhkov, G. Penedo, T. Wolf, and L. von Werra. Cosmopedia, 2024. URL <https://huggingface.co/datasets/HuggingFaceTB/cosmopedia>.

[16] J. Betker, G. Goh, L. Jing, TimBrooks, J. Wang, L. Li, LongOuyang, JuntangZhuang, JoyceLee, YufeiGuo, WesamManassra, PrafullaDhariwal, CaseyChu, YunxinJiao, and A. Ramesh. Improving image generation with better captions, 2023. URL <https://api.semanticscholar.org/CorpusID:264403242>.

[17] BigScience Workshop. a 176b-parameter open-access multilingual language model. *ArXiv*, abs/2211.05100, 2023. URL <https://arxiv.org/pdf/2211.05100>.

[18] Chameleon team. Chameleon: Mixed-modal early-fusion foundation models. *ArXiv*, abs/2405.09818, 2024. URL <https://arxiv.org/pdf/2405.09818>.

[19] M. Chen, P.-A. Duquenne, P. Andrews, J. Kao, A. Mourachko, H. Schwenk, and M. R. Costa-jussà. : A text-free speech-to-speech translation evaluation metric. In *ACL*, pages 9064–9079, 2023. URL <https://aclanthology.org/2023.acl-long.504>.

[20] M. Chen, K. Heffernan, O. Çelebi, A. Mourachko, and H. Schwenk. xSIM++: An improved proxy to bitext mining performance for low-resource languages. In *ACL*, pages 101–109, 2023. URL <https://aclanthology.org/2023.acl-short.10>.

[21] R. Child, S. Gray, A. Radford, and I. Sutskever. Generating long sequences with sparse transformers. *arXiv preprint arXiv:1904.10509*, 2019.

[22] H. W. Chung, L. Hou, S. Longpre, B. Zoph, Y. Tay, W. Fedus, Y. Li, X. Wang, M. Dehghani, S. Brahma, et al. Scaling instruction-finetuned language models. *Journal of Machine Learning Research*, 25 (70): 1–53, 2024.

[23] Y.-A. Chung, Y. Zhang, W. Han, C.-C. Chiu, J. Qin, R. Pang, and Y. Wu. : Combining contrastive learning and masked language modeling for self-supervised speech pre-training. In *2021 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)*, pages 244–250. IEEE, 2021.

[24] E. Clark, S. Rijhwani, S. Gehrmann, J. Maynez, R. Aharoni, V. Nikolaev, T. Sellam, A. Siddhant, D. Das, and A. Parikh. Seahorse: A multilingual, multifaceted dataset for summarization evaluation. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, pages 9397–9413, 2023.

[25] A. Conneau, K. Khandelwal, N. Goyal, V. Chaudhary, G. Wenzek, F. Guzmán, E. Grave, M. Ott, L. Zettlemoyer, and V. Stoyanov. Unsupervised cross-lingual representation learning at scale. In *ACL*, 2020.

[26] N. Cornille, M.-F. Moens, and F. Mai. Learning to plan for language modeling from unlabeled data. *arXiv preprint arXiv:2404.00614*, 2024.

[27] M. R. Costa-jussà, P. Andrews, M. C. Megliogli, J. Chen, J. Chuang, D. Dale, C. Ropers, A. Mourachko, E. Sánchez, H. Schwenk, T. Tran, A. Turkatenko, and C. Wood. : Long context and long form output dataset and benchmarking. *ArXiv*, 2024.

[28] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova. : Pre-training of deep bidirectional transformers for language understanding. *arXiv preprint arXiv:1810.04805*, 2018.

[29] P. Dhariwal and A. Nichol. Diffusion models beat gans on image synthesis. *Advances in neural information processing systems*, 34: 8780–8794, 2021.

[30] V. Dijk. *Text and Context: Explorations in the Semantics and Pragmatics of Discourse.* Longman, 1977.

[31] M. Douze, A. Guzhva, C. Deng, J. Johnson, G. Szilvasy, P.-E. Mazaré, M. Lomeli, L. Hosseini, and H. Jégou. The Faiss library. *ArXiv*, abs/2401.08281, 2024. URL <https://arxiv.org/pdf/2401.08281>.

[32] P.-A. Duquenne, H. Gong, and H. Schwenk. Multimodal and multilingual embeddings for large-scale speech mining. In *NeurIPS*, volume 34, pages 15748–15761, 2021. URL <https://proceedings.neurips.cc/paper/2021/file/8466f9ace6a9acbe71f75762ffc890f1-Paper.pdf>.

[33] P.-A. Duquenne, H. Gong, B. Sagot, and H. Schwenk. T-modules: Translation modules for zero-shot cross-modal machine translation. In *EMNLP*, pages 5794–5806, 2022. URL <https://aclanthology.org/2022.emnlp-main.391.pdf>.

[34] P.-A. Duquenne, K. Heffernan, A. Mourachko, B. Sagot, and H. Schwenk. Sonar expressive: Zero-shot expressive speech-to-speech translation, 2023.

[35] P.-A. Duquenne, H. Schwenk, and B. Sagot. sentence-level multimodal and language-agnostic representations, 2023. URL <https://arxiv.org/abs/2308.11466>.

[36] P.-A. Duquenne, H. Schwenk, and B. Sagot. Modular speech-to-text translation for zero-shot cross-modal transfer. In *Interspeech*, 2023.

[37] F. Feng, Y. Yang, D. Cer, N. Arivazhagan, and W. Wang. Language-agnostic BERT sentence embedding. *arXiv preprint arXiv:2007.01852*, 2020.

[38] M. Frohmann, I. Sterner, I. Vulić, B. Minixhofer, and M. Schedl. : A universal approach for robust, efficient and adaptable sentence segmentation. In *EMNLP*, pages 11908–11941, 2024. URL <https://aclanthology.org/2024.emnlp-main.665>.

[39] O. Gafni, A. Polyak, O. Ashual, S. Sheynin, D. Parikh, and Y. Taigman. Make-a-scene: Scene-based text-to-image generation with human priors. In *European Conference on Computer Vision*, pages 89–106. Springer, 2022.

[40] Gemini Team Google. unlocking multimodal understanding across millions of tokens of conte. *ArXiv*, abs/2403.05530, 2024. URL <https://arxiv.org/pdf/2403.05530>.

[41] M. Golestani, S. Z. Razavi, Z. Borhanifard, F. Tahmasebian, and H. Faili. Using BERT encoding and sentence-level language model for sentence ordering. In *International Conference on Text, Speech, and Dialogue*, pages 318–330. Springer, 2021.

[42] P. Goyal. Accurate, large minibatch sg d: training imagenet in 1 hour. *arXiv preprint arXiv:1706.02677*, 2017.

[43] M. Guo, Q. Shen, Y. Yang, H. Ge, D. Cer, G. H. Abrego, K. Stevens, N. Constant, Y.-H. Sung, B. Strope, et al. Effective parallel corpus mining using bilingual sentence embeddings. *arXiv preprint arXiv:1807.11906*, 2018.

[44] T. Hang, S. Gu, C. Li, J. Bao, D. Chen, H. Hu, X. Geng, and B. Guo. Efficient diffusion training via min-snr weighting strategy. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 7441–7451, 2023.

[45] T. Hasan, A. Bhattacharjee, M. S. Islam, K. Mubasshir, Y.-F. Li, Y.-B. Kang, M. S. Rahman, and R. Shahriyar. -sum: Large-scale multilingual abstractive summarization for 44 languages. In *Findings of the Association for Computational Linguistics: ACL-IJCNLP 2021*, pages 4693–4703, Online, Aug. 2021. Association for Computational Linguistics. URL <https://aclanthology.org/2021.findings-acl.413>.

[46] K. Heffernan and S. Teufel. Problem-solving recognition in scientific text. In *Proceedings of the Thirteenth Language Resources and Evaluation Conference*, pages 6045–6058, Marseille, France, June 2022. European Language Resources Association. URL <https://aclanthology.org/2022.lrec-1.650>.

[47] K. M. Hermann, T. Kocisky, E. Grefenstette, L. Espeholt, W. Kay, M. Suleyman, and P. Blunsom. Teaching machines to read and comprehend. *Advances in neural information processing systems*, 28, 2015.

[48] J. Ho and T. Salimans. Classifier-free diffusion guidance. *arXiv preprint arXiv:2207.12598*, 2022.

[49] J. Ho, A. Jain, and P. Abbeel. Denoising diffusion probabilistic models. *CoRR*, abs/2006.11239, 2020. URL <https://arxiv.org/abs/2006.11239>.

[50] J. Ho, W. Chan, C. Saharia, J. Whang, R. Gao, A. Gritsenko, D. P. Kingma, B. Poole, M. Norouzi, D. J. Fleet, and T. Salimans. Imagen video: High definition video generation with diffusion models. *ArXiv*, abs/2210.02303, 2022. URL <https://arxiv.org/abs/2210.02303>.

[51] M. Honnibal, I. Montani, S. Van Landeghem, and A. Boyd. , 2020.

[52] Y. Huang, Y. Zhang, O. Elachqar, and Y. Cheng. : Sentence infilling with inter-sentential transformer. In *ACL*, pages 2502–2515, 2020. URL <https://aclanthology.org/2020.acl-main.226.pdf>.

[53] D. Ippolito, D. Grangier, D. Eck, and C. Callison-Burch. Toward better storylines with sentence-level language models. *ArXiv*, abs/2005.05255, 2020. URL <https://arxiv.org/pdf/2005.05255>.

[54] J. M. Janeiro, B. Piwowarski, P. Gallinari, and L. Barrault. Mexma: Token-level objectives improve sentence representations, 2024. URL <https://arxiv.org/abs/2409.12737>.

[55] S. Ji, Z. Li, I. Paul, J. Paavola, P. Lin, P. Chen, D. O’Brien, H. Luo, H. Schütze, J. Tiedemann, et al. Emma-500: Enhancing massively multilingual adaptation of large language models. *arXiv preprint arXiv:2409.17892*, 2024.

[56] A. Q. Jiang, A. Sablayrolles, A. Roux, A. Mensch, B. Savary, C. Bamford, D. S. Chaplot, D. de las Casas, E. B. Hanna, F. Bressand, G. Lengyel, G. Bour, G. Lample, L. R. Lavaud, L. Saulnier, M.-A. Lachaux, P. Stock, S. Subramanian, S. Yang, S. Antoniak, T. L. Scao, T. Gervet, T. Lavril, T. Wang, T. Lacroix, and W. E. Sayed. . *ArXiv*, abs/2401.04088, 2024. URL <https://arxiv.org/pdf/2401.04088>.

[57] P. Jwalapuram, S. Joty, and X. Lin. Rethinking self-supervision objectives for generalizable coherence modeling. In *ACL*, pages 6044–6059, 2022. URL <https://aclanthology.org/2022.acl-long.418>.

[58] T. Karras, M. Aittala, T. Aila, and S. Laine. Elucidating the design space of diffusion-based generative models. *Advances in neural information processing systems*, 35: 26565–26577, 2022.

[59] S. Khurana, A. Laurent, and J. Glass. Samu-xlsr: Semantically-aligned multimodal utterance-level cross-lingual speech representation. *arXiv preprint arXiv:2205.08180*, 2022.

[60] D. Kingma and R. Gao. Understanding diffusion objectives as the elbo with simple data augmentation. *Advances in Neural Information Processing Systems*, 36, 2024.

[61] N. Kitaev, Ł. Kaiser, and A. Levskaya. Reformer: The efficient transformer. *arXiv preprint arXiv:2001.04451*, 2020.

[62] K. Krishna, J. Wieting, and M. Iyyer. Reformulating unsupervised style transfer as paraphrase generation. In *Empirical Methods in Natural Language Processing*, 2020.

[63] Y. LeCun. A path towards autonomous machine intelligence, 2022. URL <https://openreview.net/pdf?id=BZ5a1r-kVsf>.

[64] C. Lee, R. Roy, M. Xu, J. Raiman, M. Shoeybi, B. Catanzaro, and W. Ping. : Improved techniques for training LLMs as generalist embedding models. *arXiv preprint arXiv:2405.17428*, 2024.

[65] D. Lee, C. Kim, S. Kim, M. Cho, and W.-S. Han. Autoregressive image generation using residual quantization. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 11523–11532, 2022.

[66] J. Lee, Z. Dai, X. Ren, B. Chen, D. Cer, J. R. Cole, K. Hui, M. Boratko, R. Kapadia, W. Ding, Y. Luan, S. M. K. Duddu, G. H. Abrego, W. Shi, N. Gupta, A. Kusupati, P. Jain, S. R. Jonnalagadda, M.-W. Chang, and I. Naim. Gecko: Versatile text embeddings distilled from large language models, 2024. URL <https://arxiv.org/abs/2403.20327>.

[67] K. Lee and S. Sengupta. Introducing the ai research supercluster — meta’s cutting-edge ai supercomputer for ai research, 2022. URL <https://ai.facebook.com/blog/ai-rsc/>.

[68] Y. Li, Q. Chen, W. Yan, W. Wang, Q. Zhang, and H. Sundaram. Advancing precise outline-conditioned text generation with task duality and explicit outline control, 2024. URL <https://arxiv.org/abs/2305.14459>.

[69] Z. Li, S. Huang, Z. Zhang, Z.-H. Deng, Q. Lou, H. Huang, J. Jiao, F. Wei, W. Deng, and Q. Zhang. Dual-alignment pre-training for cross-lingual sentence embedding. In A. Rogers, J. Boyd-Graber, and N. Okazaki, editors, *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 3466–3478, Toronto, Canada, July 2023. Association for Computational Linguistics. . URL <https://aclanthology.org/2023.acl-long.191>.

[70] C.-Y. Lin. Rouge: A package for automatic evaluation of summaries. In *Text summarization branches out*, pages 74–81, 2004.

[71] S. Lin, B. Liu, J. Li, and X. Yang. Common diffusion noise schedules and sample steps are flawed. In *Proceedings of the IEEE/CVF winter conference on applications of computer vision*, pages 5404–5411, 2024.

[72] S. Liu, H. Lu, and J. Shao. Improved residual vector quantization for high-dimensional approximate nearest neighbor search. *arXiv preprint arXiv:1509.05195*, 2015.

[73] J. Lovelace, V. Kishore, Y. Chen, and K. Q. Weinberger. Diffusion guided language modeling. *ArXiv*, abs/2408.04220, 2024. URL <https://arxiv.org/pdf/2408.04220>.

[74] A. Lozhkov, L. Ben Allal, L. von Werra, and T. Wolf. Fineweb-edu, May 2024. URL <https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu>.

[75] C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li, and J. Zhu. : A fast ode solver for diffusion probabilistic model sampling in around 10 steps. *Advances in Neural Information Processing Systems*, 35: 5775–5787, 2022.

[76] A. Marfurt and J. Henderson. Sentence-level planning for especially abstractive summarization. In *ACL*, pages 1–14, 2021. URL <https://aclanthology.org/2021.newsum-1.1.pdf>.

[77] B. Minixhofer, J. Pfeiffer, and I. Vulić. Where’s the point? self-supervised multilingual punctuation-agnostic sentence segmentation. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 7215–7235, Toronto, Canada, July 2023. Association for Computational Linguistics. URL <https://aclanthology.org/2023.acl-long.398>.

[78] I. Mohr, M. Krimmel, S. Sturua, M. K. Akram, A. Koukounas, M. Günther, G. Mastrapas, V. Ravishankar, J. F. Martínez, F. Wang, Q. Liu, Z. Yu, J. Fu, S. Ognawala, S. Guzman, B. Wang, M. Werk, N. Wang, and H. Xiao. Multi-task contrastive learning for 8192-token bilingual text embeddings, 2024. URL <https://arxiv.org/abs/2402.17016>.

[79] N. Mostafazadeh, N. Chambers, X. He, D. Parikh, D. Batra, L. Vanderwende, P. Kohli, and J. Allen. A corpus and cloze evaluation for deeper understanding of commonsense stories. In *NAACL*, pages 839–849, June 2016. URL <https://aclanthology.org/N16-1098>.

[80] S. Narayan, S. B. Cohen, and M. Lapata. Don’t give me the details, just the summary! topic-aware convolutional neural networks for extreme summarization. *arXiv preprint arXiv:1808.08745*, 2018.

[81] J. Ni, G. H. Abrego, N. Constant, J. Ma, K. B. Hall, D. Cer, and Y. Yang. Sentence-t5: Scalable sentence encoders from pre-trained text-to-text models. *arXiv preprint arXiv:2108.08877*, 2021.

[82] A. Q. Nichol and P. Dhariwal. Improved denoising diffusion probabilistic models. In *International conference on machine learning*, pages 8162–8171. PMLR, 2021.

[83] A. Q. Nichol, P. Dhariwal, A. Ramesh, P. Shyam, P. Mishkin, B. Mcgrew, I. Sutskever, and M. Chen. : Towards photorealistic image generation and editing with text-guided diffusion models. In K. Chaudhuri, S. Jegelka, L. Song, C. Szepesvari, G. Niu, and S. Sabato, editors, *Proceedings of the 39th International Conference on Machine Learning*, volume 162 of *Proceedings of Machine Learning Research*, pages 16784–16804. PMLR, 17–23 Jul 2022. URL <https://proceedings.mlr.press/v162/nichol22a.html>.

[84] M. Ning, M. Li, J. Su, A. A. Salah, and I. O. Ertugrul. Elucidating the exposure bias in diffusion models. *arXiv preprint arXiv:2308.15321*, 2023.

[85] NLLB Team, M. R. Costa-jussà, J. Cross, O. Çelebi, M. Elbayad, K. Heafield, K. Heffernan, E. Kalbassi, J. Lam, D. Licht, J. Maillard, A. Sun, S. Wang, G. Wenzek, A. Youngblood, B. Akula, L. Barrault, G. Mejia-Gonzalez, P. Hansanti, J. Hoffman, S. Jarrett, K. R. Sadagopan, D. Rowe, S. Spruit, C. Tran, P. Andrews, N. F. Ayan, S. Bhosale, S. Edunov, A. Fan, C. Gao, V. Goswami, F. Guzmán, P. Koehn, A. Mourachko, C. Ropers, S. Saleem, H. Schwenk, and J. Wang. No language left behind: Scaling human-centered machine translation, 2022. URL <https://arxiv.org/abs/2207.04672>.

[86] OpenAI. technical report. *ArXiv*, abs/2303.08774, 2024. URL <https://arxiv.org/pdf/2303.08774>.

[87] K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu. leu: a method for automatic evaluation of machine translation. In *Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics*, pages 311–318, Philadelphia, Pennsylvania, USA, July 2002. Association for Computational Linguistics. . URL <https://aclanthology.org/P02-1040>.

[88] A. Parola, J. M. Lin, A. Simonsen, V. Bliksted, Y. Zhou, H. Wang, L. Inoue, K. Koelkebeck, and R. Fusaroli. Speech disturbances in schizophrenia: Assessing cross-linguistic generalizability of nlp automated measures of coherence. *Schizophrenia Research*, 259: 59–70, 2023.

[89] W. Peebles and S. Xie. Scalable diffusion models with transformers. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 4195–4205, 2023.

[90] E. Perez, F. Strub, H. De Vries, V. Dumoulin, and A. Courville. Film: Visual reasoning with a general conditioning layer. In *Proceedings of the AAAI conference on artificial intelligence*, 2018.

[91] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, I. Sutskever, et al. Language models are unsupervised multitask learners. *OpenAI blog*, 1 (8): 9, 2019.

[92] C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena, Y. Zhou, W. Li, and P. J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. *arXiv e-prints*, 2019.

[93] C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena, Y. Zhou, W. Li, and P. J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. *Journal of Machine Learning Research*, 21 (140): 1–67, 2020. URL <http://jmlr.org/papers/v21/20-074.html>.

[94] N. Reimers and I. Gurevych. : Sentence embeddings using siamese Bert-networks. *arXiv preprint arXiv:1908.10084*, 2019.

[95] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer. High-resolution image synthesis with latent diffusion models. *CoRR*, abs/2112.10752, 2021. URL <https://arxiv.org/abs/2112.10752>.

[96] P. K. Rubenstein, C. Asawaroengchai, D. D. Nguyen, A. Bapna, Z. Borsos, F. de Chaumont Quitry, P. Chen, D. E. Badawy, W. Han, E. Kharitonov, H. Muckenhirn, D. Padfield, J. Qin, D. Rozenberg, T. N. Sainath, J. Schalkwyk, M. Sharifi, M. T. Ramanovich, M. Tagliasacchi, A. Tudor, M. Velimirovic, D. Vincent, J. Yu, Y. Wang, V. Zayats, N. Zeghidour, Y. Zhang, Z. Zhang, L. Zilka, and C. H. Frank. Audiopalm: A large language model that can speak and listen. *CoRR*, abs/2306.12925, 2023. URL <https://doi.org/10.48550/arXiv.2306.12925>.

[97] T. Salimans and J. Ho. Progressive distillation for fast sampling of diffusion models. *arXiv preprint arXiv:2202.00512*, 2022.

[98] Seamless Communication, L. Barrault, Y.-A. Chung, M. C. Meglioli, D. Dale, N. Dong, M. Duppenthaler, P.-A. Duquenne, B. Ellis, H. Elsahar, J. Haaheim, J. Hoffman, M.-J. Hwang, H. Inaguma, C. Klaiber, I. Kulikov, P. Li, D. Licht, J. Maillard, R. Mavlyutov, A. Rakotoarison, K. R. Sadagopan, A. Ramakrishnan, T. Tran, G. Wenzek, Y. Yang, E. Ye, I. Evtimov, P. Fernandez, C. Gao, P. Hansanti, E. Kalbassi, A. Kallet, A. Kozhevnikov, G. M. Gonzalez, R. S. Roman, C. Touret, C. Wong, C. Wood, B. Yu, P. Andrews, C. Balioglu, P.-J. Chen, M. R. Costa-jussà, M. Elbayad, H. Gong, F. Guzmán, K. Heffernan, S. Jain, J. Kao, A. Lee, X. Ma, A. Mourachko, B. Peloquin, J. Pino, S. Popuri, C. Ropers, S. Saleem, H. Schwenk, A. Sun, P. Tomasello, C. Wang, J. Wang, S. Wang, and M. Williamson. : Multilingual expressive and streaming speech translation. *ArXiv*, abs/2312.05187, 2023. URL <https://arxiv.org/abs/2312.05187>.

[99] Seamless Communication, L. Barrault, Y.-A. Chung, M. C. Meglioli, D. Dale, N. Dong, P.-A. Duquenne, H. Elsahar, H. Gong, K. Heffernan, J. Hoffman, C. Klaiber, P. Li, D. Licht, J. Maillard, A. Rakotoarison, K. R. Sadagopan, G. Wenzek, E. Ye, B. Akula, P.-J. Chen, N. E. Hachem, B. Ellis, G. M. Gonzalez, J. Haaheim, P. Hansanti, R. Howes, B. Huang, M.-J. Hwang, H. Inaguma, S. Jain, E. Kalbassi, A. Kallet, I. Kulikov, J. Lam, D. Li, X. Ma, R. Mavlyutov, B. Peloquin, M. Ramadan, A. Ramakrishnan, A. Sun, K. Tran, T. Tran, I. Tufanov, V. Vogeti, C. Wood, Y. Yang, B. Yu, P. Andrews, C. Balioglu, M. R. Costa-jussà, O. Celebi, M. Elbayad, C. Gao, F. Guzmán, J. Kao, A. Lee, A. Mourachko, J. Pino, S. Popuri, C. Ropers, S. Saleem, H. Schwenk, P. Tomasello, C. Wang, J. Wang, and S. Wang. - massively multilingual & multimodal machine translation, 2023. URL <https://arxiv.org/abs/2308.11596>.

[100] A. Shabalin, V. Meshchaninov, E. Chimbulatov, V. Lapikov, R. Kim, G. Bartosh, D. Molchanov, S. Markov, and D. Vetrov. Tencdm: Understanding the properties of diffusion model in the space of language model encodings. *ArXiv*, abs/2402.19097, 2024. URL <https://arxiv.org/pdf/2402.19097>.

[101] N. Shazeer. Glu variants improve transformer. *arXiv preprint arXiv:2002.05202*, 2020.

[102] J. Song, C. Meng, and S. Ermon. Denoising diffusion implicit models. *CoRR*, abs/2010.02502, 2020. URL <https://arxiv.org/abs/2010.02502>.

[103] N. Srivastava, D. Kuchelev, T. M. Ngoli, K. Shetty, M. Röder, D. Moussallem, H. Zahera, and A.-C. N. Ngomo. Lola–an open-source massively multilingual large language model. *arXiv preprint arXiv:2409.11272*, 2024.

[104] S. Sturua, I. Mohr, M. K. Akram, M. Günther, B. Wang, M. Krimmel, F. Wang, G. Mastrapas, A. Koukounas, N. Wang, and H. Xiao. jina-embeddings-v3: Multilingual embeddings with task lora, 2024. URL <https://arxiv.org/abs/2409.10173>.

[105] H. Su, W. Shi, J. Kasai, Y. Wang, Y. Hu, M. Ostendorf, W.-t. Yih, N. A. Smith, L. Zettlemoyer, and T. Yu. One embedder, any task: Instruction-finetuned text embeddings. *arXiv preprint arXiv:2212.09741*, 2022.

[106] J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu. Roformer: Enhanced transformer with rotary position embedding. *Neurocomputing*, 568: 127063, 2024.

[107] X. Sun, Z. Sun, Y. Meng, J. Li, and C. Fan. Summarize, outline, and elaborate: Long-text generation via hierarchical supervision from extractive summaries. In *Proceedings of the 29th International Conference on Computational Linguistics*, pages 6392–6402, Gyeongju, Republic of Korea, Oct. 2022. International Committee on Computational Linguistics. URL <https://aclanthology.org/2022.coling-1.556>.

[108] Team GLM, A. Zeng, B. Xu, B. Wang, C. Zhang, D. Yin, D. Zhang, D. Rojas, G. Feng, H. Zhao, H. Lai, H. Yu, H. Wang, J. Sun, J. Zhang, J. Cheng, J. Gui, J. Tang, J. Zhang, J. Sun, J. Li, L. Zhao, L. Wu, L. Zhong, M. Liu, M. Huang, P. Zhang, Q. Zheng, R. Lu, S. Duan, S. Zhang, S. Cao, S. Yang, W. L. Tam, W. Zhao, X. Liu, X. Xia, X. Zhang, X. Gu, X. Lv, X. Liu, X. Liu, X. Yang, X. Song, X. Zhang, Y. An, Y. Xu, Y. Niu, Y. Yang, Y. Li, Y. Bai, Y. Dong, Z. Qi, Z. Wang, Z. Yang, Z. Du, Z. Hou, and Z. Wang. : A family of large language models from glm-130b to glm-4 all tools. *ArXiv*, abs/2406.12793, 2024. URL <https://arxiv.org/pdf/2406.12793>.

[109] The Llama3 team. The Llama 3 herd of models. *ArXiv*, abs/2407.21783, 2024. URL <https://arxiv.org/pdf/2407.21783>.

[110] H. Touvron, L. Martin, K. Stone, P. Albert, A. Almahairi, Y. Babaei, N. Bashlykov, S. Batra, P. Bhargava, S. Bhosale, D. Bikel, L. Blecher, C. C. Ferrer, M. Chen, G. Cucurull, D. Esiobu, J. Fernandes, J. Fu, W. Fu, B. Fuller, C. Gao, V. Goswami, N. Goyal, A. Hartshorn, S. Hosseini, R. Hou, H. Inan, M. Kardas, V. Kerkez, M. Khabsa, I. Kloumann, A. Korenev, P. S. Koura, M.-A. Lachaux, T. Lavril, J. Lee, D. Liskovich, Y. Lu, Y. Mao, X. Martinet, T. Mihaylov, P. Mishra, I. Molybog, Y. Nie, A. Poulton, J. Reizenstein, R. Rungta, K. Saladi, A. Schelten, R. Silva, E. M. Smith, R. Subramanian, X. E. Tan, B. Tang, R. Taylor, A. Williams, J. X. Kuan, P. Xu, Z. Yan, I. Zarov, Y. Zhang, A. Fan, M. Kambadur, S. Narang, A. Rodriguez, R. Stojnic, S. Edunov, and T. Scialom. Llama 2: Open foundation and fine-tuned chat models, 2023.

[111] T. Ubukata, J. Li, and K. Tei. Diffusion model for planning: A systematic literature review. *ArXiv*, abs/2408.10266, 2024. URL <https://arxiv.org/pdf/2408.10266>.

[112] A. Üstün, V. Aryabumi, Z.-X. Yong, W.-Y. Ko, D. D’souza, G. Onilude, N. Bhandari, S. Singh, H.-L. Ooi, A. Kayid, et al. Aya model: An instruction finetuned open-access multilingual language model. *arXiv preprint arXiv:2402.07827*, 2024.

[113] C. Wang, S. Chen, Y. Wu, Z. Zhang, L. Zhou, S. Liu, Z. Chen, Y. Liu, H. Wang, J. Li, L. He, S. Zhao, and F. Wei. Neural codec language models are zero-shot text to speech synthesizers. *CoRR*, abs/2301.02111, 2023. URL <https://doi.org/10.48550/arXiv.2301.02111>.

[114] L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, and F. Wei. Improving text embeddings with large language models. In *ACL*, pages 11897–11916, 2024. URL <https://aclanthology.org/2024.acl-long.642>.

[115] L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, and F. Wei. Multilingual e5 text embeddings: A technical report, 2024. URL <https://arxiv.org/abs/2402.05672>.

[116] A. Warstadt, A. Singh, and S. R. Bowman. Neural network acceptability judgments. *Transactions of the Association for Computational Linguistics*, 7: 625–641, 2019. . URL <https://aclanthology.org/Q19-1040>.

[117] S. Welleck, I. Kulikov, S. Roller, E. Dinan, K. Cho, and J. Weston. Neural text generation with unlikelihood training. *arXiv preprint arXiv:1908.04319*, 2019.

[118] Y. Yang, G. H. Abrego, S. Yuan, M. Guo, Q. Shen, D. Cer, Y.-H. Sung, B. Strope, and R. Kurzweil. Improving multilingual sentence embedding using bi-directional dual encoder with additive margin softmax. *arXiv preprint arXiv:1902.08564*, 2019.

[119] J. Ye, J. Gao, S. Gong, L. Zheng, X. Jiang, Z. Li, and L. Kong. Beyond autoregression: Discrete diffusion for complex reasoning and planning. *ArXiv*, abs/2410.14157, 2024. URL <https://arxiv.org/pdf/2410.14157>.

[120] Y. Yin, J. Ding, K. Song, and Y. Zhang. Semformer: Transformer language models with semantic planning. *ArXiv*, abs/2409.11143, 2024. URL <https://arxiv.org/pdf/2409.11143>.

[121] N. Zeghidour, A. Luebs, A. Omran, J. Skoglund, and M. Tagliasacchi. Soundstream: An end-to-end neural audio codec. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 30: 495–507, 2021.

[122] B. Zhang and R. Sennrich. Root mean square layer normalization. *Advances in Neural Information Processing Systems*, 32, 2019.

[123] X. Zhang, Y. Zhang, D. Long, W. Xie, Z. Dai, J. Tang, H. Lin, B. Yang, P. Xie, F. Huang, M. Zhang, W. Li, and M. Zhang. mgte: Generalized long-context text representation and reranking models for multilingual text retrieval, 2024. URL <https://arxiv.org/abs/2407.19669>.

[124] Y. Zhang, J. Gu, Z. Wu, S. Zhai, J. Susskind, and N. Jaitly. Planner: Generating diversified paragraph via latent language diffusion model. In *NeurIPS*, 2023.

# A Technical consideration for data preparation

Since our modeling approach uses a fixed encoder and a fixed document segmentation method, we decided to use pre-computed <span class="smallcaps">SONAR</span> embeddings instead of producing them on-the-fly for each training run. This allows for faster iteration on the same data mix, trading expensive GPU compute against storage capacity.

As we are storing sequences of <span class="smallcaps">SONAR</span> embedding, which are fixed size tensors of 1024 floats, the storage requirements become more demanding than storing the raw text. For one terra bytes of raw text data we need to store between fifteen and twenty terra bytes of encoded data. Overall, this trade-off in space vs compute reduces the GPU memory occupation and the compute load and lets use iterate faster. Typically, with on single GPU we can produce around 300-400 <span class="smallcaps">SONAR</span> sentence embeddings per second whereas by loading precomputed data (potentially from remote storage) we can load over 20 thousand embeddings per second per GPU (with around 15 CPU per GPU).

We store sequences of <span class="smallcaps">SONAR</span> embeddings with 16 bits precision (FP16) in parquet datasets. Embeddings remain aligned with the segmented texts and the parquet binary format and library ecosystem is well suited for storing and loading efficiently such complex data structures. Parquet also lets us store extra data (such as quality metrics for each sentences) and enables non-trivial last mile data filtering and transformation.

For training the <span class="smallcaps">LCM</span>, we processed around four billion documents, generating 310 billion sentences with an average of 27 tokens per sentences for 88 characters length on average; totaling a bit more than 889 terra-bytes of raw text.

# B Open Sourced Code

In the spirit of reproducibility, we release under an open source license the training, evaluation and data processing code for the <span class="smallcaps">LCM</span>. This is available at <https://github.com/facebookresearch/large_concept_model>.

The training code is based on the <span class="smallcaps">Fairseq2</span> framework \[11\] that allowed us to build and iterate over the different model architectures discussed above. While <span class="smallcaps">Fairseq2</span> shares the same name as the popular fairseq toolchain, its API architecture is different. It is not a monolithic toolchain but a set of modules that can be composed, this allows us to build different architectures side by side and easily share training components.

We also release our evaluation framework so the evaluation tasks reported in 3.1 and comparison between the <span class="smallcaps">LCM</span> and other models can easily be reproduced. The evaluation framework provides a clear abstraction between *predictors*, *tasks* and *data loading*, which again, makes it modular and lets us describe a set of tasks to be evaluated. The evaluation framework can be run locally or distributed over a SLURM cluster to run evaluations at scale.

Finally, we release an updated version of stopes[^16] to simplify large scale data pre-processing on a SLURM cluster. This was used to run the sentence segmentation and <span class="smallcaps">SONAR</span> encoding described in section 2.2. The stopes data processing framework deals with scheduling and monitoring large number of jobs on SLURM or to run everything locally for small scale jobs. It provides an API compatible with `ray.data`[^17] that makes it easy to process large datasets in blocks and apply transform function over it. This makes our code reusable outside of a SLURM cluster as it can also be used with a ray.io cluster.

# C System prompt: Generation of Topic Descriptions

You are a topic description generator. Your job is to read an extract of text and then generate a topic description. The extract may be well formed or not. The topic description you will write will be at most one sentence in length, and use as few words as possible. However, it can not be generic and it can not contain any profanity.

Here is an example of an extract, an ideal topic description, and some examples of bad topic descriptions:

Example extract: “One day, one neighborhood of the city was completely devasted. Glass windows were shattered, shops turned upside down, and many civilian killed. Superman instantly recognized the signature of one of his old enemies, Voltar, who he had barely beaten in the past. This was a message to him: "I challenge you! Come find me!""

An example of a good topic description: An old enemy of Superman’s, Voltar, appeared and challenged him.\
An example of a bad topic description: Superman\
An example of a bad topic description: Voltar\
An example of a bad topic description:

# D User prompt: LLM As a Judge - Coherence

Below is a text extract. Your task is to analyze the extract and assign a coherence score between 0 and 5 inclusive, where:

0: The text is completely incoherent and lacks any logical connection.\
1: The text has some minor connections, but overall it is disjointed and hard to follow.\
2: The text has some coherence, but it is still difficult to understand due to unclear relationships between ideas.\
3: The text is moderately coherent, with some clear connections between ideas, but may lack depth or clarity.\
4: The text is highly coherent, with clear and logical connections between ideas, making it easy to follow.\
5: The text is extremely coherent, with a clear and concise structure, making it effortless to understand.

You will provide a score ONLY. Do NOT also provide an explanation.

The extract: \<extract\>

After examining the extract, the coherence score between 0 and 5 inclusive is:

[^1]: We assume an average sentence length of 10–20 tokens.

[^2]: <https://github.com/facebookresearch/large_concept_model>

[^3]: <https://github.com/facebookresearch/SONAR>

[^4]: <https://github.com/facebookresearch/SONAR>

[^5]: <https://github.com/csebuetnlp/xl-sum/tree/master/multilingual_rouge_scoring>

[^6]: English, French, Hindi, Portuguese, Spanish and Thai.

[^7]: Compared to previous experiments, we use a different data mixture more favorable for long-form generation.

[^8]: <https://github.com/segment-any-text/wtpsplit>

[^9]: Krippendorff’s $\alpha$ = 0.48

[^10]: Significance observed at the 99.9% level.

[^11]: <https://docs.mistral.ai/capabilities/embeddings/>

[^12]: <https://laion.ai/blog/leo-lm/>

[^13]: <http://research.baidu.com/Blog/index-view?id=183>

[^14]: <https://www.alibabacloud.com/en/solutions/generative-ai>

[^15]: <https://github.com/facebookresearch/large_concept_model>

[^16]: <https://github.com/facebookresearch/stopes>

[^17]: <https://docs.ray.io/>
