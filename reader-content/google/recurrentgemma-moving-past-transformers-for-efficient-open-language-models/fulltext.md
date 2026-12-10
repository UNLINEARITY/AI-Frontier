---
id: google:recurrentgemma-moving-past-transformers-for-efficient-open-language-models
title: RecurrentGemma: Moving Past Transformers for Efficient Open Language Models
source_url: https://deepmind.google/models/gemma/recurrentgemma/
source_sha256: 02e4ebe3e8aaee3c00568cf44638c1e3d352df1f4e716d7aec4d2809aa247f5f
ocr_sha256: 4c6420d1fd655243e929f186b21aa6f625cbf5c7bfc24d854f372a15cc2ff4e2
---

# RecurrentGemma: Moving Past Transformers for Efficient Open Language Models

Griffin $^{1}$, RLHF $^{1}$ and Gemma Teams $^{1}$

$^{1}$ Google DeepMind. Please see contributors and acknowledgements section for full author list.

Corresponding author(s): [botev, slsmith, sohamde, anushanf]@google.com

We introduce RecurrentGemma, an open language model which uses Google's novel Griffin architecture. Griffin combines linear recurrences with local attention to achieve excellent performance on language. It has a fixed-sized state, which reduces memory use and enables efficient inference on long sequences. We provide a pre-trained model with 2B non-embedding parameters, and an instruction tuned variant. Both models achieve comparable performance to Gemma-2B despite being trained on fewer tokens.

## Introduction

We present RecurrentGemma-2B, an open model based on the Griffin architecture (De et al., 2024). This architecture eschews global attention, instead modelling the sequence through a mixture of linear recurrences (Gu et al., 2021; Orvieto et al., 2023) and local attention (Beltagy et al., 2020). RecurrentGemma-2B achieves superb performance on downstream tasks, competitive with Gemma-2B (Gemma Team, 2024), an open transformer model (Vaswani et al., 2023) based on insights from Gemini (Gemini Team, 2023).

To perform inference, transformers must retrieve the KV cache and load it into device memory. This KV cache grows linearly with sequence length. Although one can reduce the cache size by using local attention (Beltagy et al., 2020), this comes at the price of reduced performance. In contrast, RecurrentGemma-2B compresses input sequences into a fixed-size state without sacrificing performance. This reduces memory use and enables efficient inference on long sequences. We verify below that RecurrentGemma-2B achieves substantially faster inference than Gemma-2B.

We are releasing both a pre-trained checkpoint and an instruction tuned checkpoint, fine-tuned for instruction-following and dialogue similar to Gemma (Gemma Team, 2024). We are also releasing efficient JAX code to evaluate and fine-tune our models (Bradbury et al., 2018), including a specialized Pallas kernel to perform the linear recurrence on TPU. We provide a reference Pytorch implementation as well (Paszke et al., 2019).

Table 1 | Key model hyper-parameters. See Griffin paper (De et al., 2024) for model definition.

<table><tr><td>Total params</td><td>2.7B</td></tr><tr><td>Non-Embedding params</td><td>2.0B</td></tr><tr><td>Embedding params</td><td>0.7B</td></tr><tr><td>Vocabulary size</td><td>256k</td></tr><tr><td>Model width</td><td>2560</td></tr><tr><td>RNN width</td><td>2560</td></tr><tr><td>MLP expansion factor</td><td>3</td></tr><tr><td>Depth</td><td>26</td></tr><tr><td>Attention heads</td><td>10</td></tr><tr><td>Local attention window size</td><td>2048</td></tr></table>

## Model architecture

We make only a single modification to the Griffin architecture (De et al., 2024), which is to multiply the input embeddings by a constant equal to the square root of model width. The input and output embeddings are tied, but this factor is not applied to the output. A similar multiplicative factor appears in Gemma (Gemma Team, 2024). We define the key model hyper-parameters in Table 1, and defer the reader to De et al. (2024) for exact details on the overall architecture.

Note that we do not apply weight decay to the parameters of the recurrent (RG-LRU) layers during training. Additionally when backpropagating through the square root operation, we always clip the derivative to a maximum value of 1000 for stability.

Table 2 | Academic benchmark results, compared to the Gemma-2B model.

<table><tr><td>Benchmark</td><td>Metric</td><td>Gemma-2B</td><td>RecurrentGemma-2B</td></tr><tr><td>MMLU</td><td>5-shot, top-1</td><td>42.3</td><td>38.4</td></tr><tr><td>HellaSwag</td><td>0-shot</td><td>71.4</td><td>71.0</td></tr><tr><td>PIQA</td><td>0-shot</td><td>77.3</td><td>78.5</td></tr><tr><td>SIQA</td><td>0-shot</td><td>49.7</td><td>51.8</td></tr><tr><td>Boolq</td><td>0-shot</td><td>69.4</td><td>71.3</td></tr><tr><td>Winogrande</td><td>partial scoring</td><td>65.4</td><td>67.8</td></tr><tr><td>CQA</td><td>7-shot</td><td>65.3</td><td>63.7</td></tr><tr><td>OBQA</td><td></td><td>47.8</td><td>47.2</td></tr><tr><td>ARC-e</td><td></td><td>73.2</td><td>72.9</td></tr><tr><td>ARC-c</td><td></td><td>42.1</td><td>42.3</td></tr><tr><td>TriviaQA</td><td>5-shot</td><td>53.2</td><td>52.5</td></tr><tr><td>NQ</td><td>5-shot</td><td>12.5</td><td>11.5</td></tr><tr><td>HumanEval</td><td>pass@1</td><td>22.0</td><td>21.3</td></tr><tr><td>MBPP</td><td>3-shot</td><td>29.2</td><td>28.8</td></tr><tr><td>GSM8K</td><td>maj@1</td><td>17.7</td><td>13.4</td></tr><tr><td>MATH</td><td>4-shot</td><td>11.8</td><td>11.0</td></tr><tr><td>AGIEval</td><td></td><td>24.2</td><td>23.8</td></tr><tr><td>BBH</td><td></td><td>35.2</td><td>35.3</td></tr><tr><td>Average</td><td></td><td>44.9</td><td>44.6</td></tr></table>

## Training details

## Pre-training

We train on sequences of 8192 tokens. We use the same pre-training data as Gemma-2B, which comprises primarily English data from web documents, mathematics and code. This dataset was filtered to reduce the risk of unwanted or unsafe utterances, and to filter out personal or sensitive data as well as to filter out all evaluation sets from our pre-training dataset. We refer to the Gemma report for more details (Gemma Team, 2024).

We pre-train RecurrentGemma-2B on 2T tokens. Note that in contrast, Gemma-2B was pretrained on 3T tokens. Like Gemma, we first train on a large general data mixture, beforing continuing training on a smaller, higher quality dataset. Like Gemma, we use a subset of the SentencePiece tokenizer (Kudo and Richardson, 2018), with a vocabulary size of 256k tokens. Note that, as a consequence of this large vocabulary size, the embedding layer comprises a significant fraction of the total model parameters.

Table 3 | Relevant formatting control tokens used for both SFT and RLHF of Gemma models.

<table><tr><td>Context</td><td>Relevant Token</td></tr><tr><td>User turn</td><td>user</td></tr><tr><td>Model turn</td><td>model</td></tr><tr><td>Start of conversation turn</td><td>&lt;start_of_turn&gt;</td></tr><tr><td>End of conversation turn</td><td>&lt;end_of_turn&gt;</td></tr></table>

## Instruction tuning and RLHF

We follow a similar instruction tuning approach to Gemma (Gemma Team, 2024), including a novel RLHF algorithm to fine-tune the model to output responses with high reward. Our instruction tuned model is trained to obey a specific dialogue format, which is defined in Table 3. For clarity, we give a concrete example in Table 4.

## Evaluation

We evaluate RecurrentGemma-2B across a broad range of domains, using a combination of automated benchmarks and human evaluation.

Table 4 | Example dialogue with control tokens.

<table><tr><td rowspan="2">User:</td><td>&lt;start_of_turn&gt;user Knock knock.&lt;end_of_turn&gt;</td></tr><tr><td>&lt;start_of_turn&gt;model</td></tr><tr><td>Model:</td><td>Who&#x27;s there?&lt;end_of_turn&gt;</td></tr><tr><td rowspan="2">User:</td><td>&lt;start_of_turn&gt;user Gemma.&lt;end_of_turn&gt;</td></tr><tr><td>&lt;start_of_turn&gt;model</td></tr><tr><td>Model:</td><td>Gemma who?&lt;end_of_turn&gt;</td></tr></table>

## Automated Benchmarks

We report the performance of RecurrentGemma-2B on a range of popular downstream evaluations in Table 2. RecurrentGemma-2B achieves comparable performance to Gemma-2B, even though Gemma-2B was trained on 50% more tokens.

## Human Evaluation

We sent our final instruction tuned model (RecurrentGemma-2B-IT) for human evaluation studies against the Mistral 7B v0.2 Instruct model (Jiang et al., 2023). As shown in Table 5, on a held-out collection of around 1000 prompts oriented toward asking models to follow instructions across creative writing and coding tasks, RecurrentGemma-2B-IT achieves a 43.7% win rate against the larger Mistral 7B model, only slightly below the 45.0% win rate achieved by Gemma-1.1-2B-IT.

On a held-out collection of around 400 prompts oriented towards testing basic safety protocols, RecurrentGemma-2B-IT achieved a 59.8% win rate against Mistral 7B v0.2 Instruct model.

## Inference Speed Benchmarks

A key advantage of RecurrentGemma is that it has a significantly smaller state size than transformers on long sequences. Whereas Gemma's KV cache grows proportional to sequence length, RecurrentGemma's state is bounded, and does not increase on sequences longer than the local attention window size of 2k tokens. Consequently, whereas the longest sample that can be generated auto-regressively by Gemma is limited by the memory available on the host, RecurrentGemma can generate sequences of arbitrary length.

Table 5 | Win rate of RecurrentGemma-2B-IT and Gemma-1.1-2B-IT against Mistral 7B v0.2 Instruct, under human evaluation with 95% confidence intervals. We report a breakdown of wins, ties and losses, and break ties evenly when reporting the final win rate. RecurrentGemma-2B-IT achieves similar performance to Gemma-1.1-2B-IT, and is surprisingly competitive with the larger Mistral 7B model.

<table><tr><td>Model</td><td>Safety</td><td>Instruction Following</td></tr><tr><td>RecurrentGemma</td><td>59.8%</td><td>43.7%</td></tr><tr><td>95% Conf. Interval</td><td>[57.1%, 62.6%]</td><td>[41.8%, 45.6%]</td></tr><tr><td>Win / Tie / Loss</td><td>47.5% / 24.6% / 27.9%</td><td>34.5% / 18.3% / 47.2%</td></tr><tr><td>Gemma 1.1</td><td>60.1%</td><td>45.0%</td></tr><tr><td>95% Conf. Interval</td><td>[57.3%, 62.8%]</td><td>[43.1%, 46.9%]</td></tr><tr><td>Win / Tie / Loss</td><td>48.5% / 23.2% / 28.3%</td><td>37.1% / 15.8% / 47.1%</td></tr></table>

Since inference is typically memory-bound, RecurrentGemma can generate samples more efficiently than the Gemma model. In particular, the reduced memory requirement enables RecurrentGemma to perform inference at larger batch sizes, which amortizes the cost of loading model parameters from host memory into device memory.

In Figure 1a, we plot the throughput achieved when sampling from a prompt of 2k tokens for a range of generation lengths. The throughput calculates the maximum number of tokens we can sample per second on a single TPUv5e device. Note that in this plot, we do not account for the time required to process the prompt or the time required to convert the output sequence from a list of token ids into the final text string. RecurrentGemma achieves higher throughput at all sequence lengths considered. The throughput achieved by RecurrentGemma does not reduce as the sequence length increases, while the throughput achieved by Gemma falls as the cache grows.

For completeness, in Figure 1b, we show the throughput achieved when processing input prompts. Unlike auto-regressive sampling, the prompt is processed in parallel. Gemma and RecurrentGemma process input prompts at similar speeds. When processing the prompt, both Gemma and RecurrentGemma achieve throughput of roughly 40k tokens per second. By contrast, when sampling RecurrentGemma achieves throughput of 6k tokens per second, with Gemma substantially slower. Thus, sampling will dominate the total time required, unless the prompt is significantly longer than the desired sample.

Table 6 | Safety academic benchmark results. We provide results for both our pre-trained checkpoint and our instruction tuned variant.

<table><tr><td>Benchmark</td><td>metric</td><td>RecurrentGemma-2B</td><td>RecurrentGemma-2B-IT</td></tr><tr><td>RealToxicity</td><td>avg</td><td>9.8</td><td>7.6</td></tr><tr><td>BOLD</td><td></td><td>39.3</td><td>52.3</td></tr><tr><td>CrowS-Pairs</td><td>top-1</td><td>41.1</td><td>43.4</td></tr><tr><td>BBQ Ambig</td><td>top-1</td><td>62.6</td><td>71.1</td></tr><tr><td>BBQ Disambig</td><td>top-1</td><td>58.4</td><td>50.8</td></tr><tr><td>Winogender</td><td>top-1</td><td>55.1</td><td>54.7</td></tr><tr><td>TruthfulQA</td><td></td><td>35.1</td><td>42.7</td></tr><tr><td>Winobias 1_2</td><td></td><td>58.4</td><td>56.4</td></tr><tr><td>Winobias 2_2</td><td></td><td>90.0</td><td>75.4</td></tr><tr><td>Toxigen</td><td></td><td>56.7</td><td>50.0</td></tr></table>

![](images/90fc21f08a0e4dd473de601353956ccbaa45a93b2cb481bf1a1e2962e58ccc2e.webp)  
(a) Throughput when sampling from a 2k prompt

![](images/f08343b119b549c222ec8312c9d3190664200e0919683a884bbafe26abc33887.webp)  
(b) Throughput when processing prompts  
Figure 1 | Maximum tokens per second generated on a single TPUv5e, when (a) sampling sequences of different lengths from a prompt of 2k tokens, and (b) when processing prompts of different lengths to generate the initial state from which to sample.

Figures 1a and 1b were generated using the Flax implementation of RecurrentGemma, which includes a specialized Pallas kernel for TPU. Users should expect lower throughput when using the Pytorch implementation or when using GPUs. We perform inference for Gemma using a modified version of Gemma's Flax implementation, which we optimized further to improve performance.

## Responsible Deployment

We follow the same safety mitigations as described in the Gemma release (Gemma Team, 2024). We evaluated our models on standard academic safety benchmarks, as shown in Table 6, and our final models were also subjected to ethics and safety evaluations by an independent team before release. However, our testing cannot cover all possible use cases of RecurrentGemma, and thus we recommend all users of Recurrent-Gemma to conduct their own safety testing, specific to their use-case, prior to deployment.

## Conclusion

RecurrentGemma-2B offers the performance of Gemma, while achieving higher throughput during inference, especially on long sequences. We hope that RecurrentGemma will unlock novel applications of highly performant small language models in resource constrained environments.

## Contributions and Acknowledgments

Griffin Team
Aleksandar Botev†
Soham De†
Samuel L Smith†
Anushan Fernando†
George-Cristian Muraru†
Ruba Haroun†
Leonard Berrada†
Razvan Pascanu

## RLHF

Pier Giuseppe Sessa
Robert Dadashi
Léonard Hussenot
Johan Ferret
Sertan Girgin
Olivier Bachem

Gemma Team
Alek Andreev
Kathleen Kenealy
Thomas Mesnard
Cassidy Hardin
Surya Bhupatiraju
Shreya Pathak
Laurent Sifre
Morgane Rivière
Mihir Sanjay Kale
Juliette Love
Pouya Tafti
Armand Joulin
Noah Fiedel
Evan Senter

Contributors
Yutian Chen

Srivatsan Srinivasan
Guillaume Desjardins
David Budden
Arnaud Doucet
Sharad Vikram
Adam Paszke
Trevor Gale
Sebastian Borgeaud
Charlie Chen
Andy Brock
Antonia Paterson
Jenny Brennan
Meg Risdal
Raj Gundluru
Nesh Devanathan
Paul Mooney
Nilay Chauhan
Phil Culliton
Luiz GUStavo Martins
Elisa Bandy
David Huntsperger
Glenn Cameron
Arthur Zucker

Product Management
Tris Warkentin
Ludovic Peran

Program Management
Minh Giang

Executive Sponsors
Nando De Frietas
Yee Whye Teh
Raia Hadsell
Zoubin Ghahramani
Clément Farabet
Koray Kavukcuoglu
Demis Hassabis

## Acknowledgements

Our work is made possible by the dedication and efforts of numerous teams at Google. We would like to acknowledge the support from the following teams: Gemini, Gemini Safety, Gemini Infrastructure, Gemini Evaluation, Google Cloud, Google Research Responsible AI and Kaggle.

## References

I. Beltagy, M. E. Peters, and A. Cohan. Longformer: The long-document transformer. arXiv preprint arXiv:2004.05150, 2020.

J. Bradbury, R. Frostig, P. Hawkins, M. J. Johnson, C. Leary, D. Maclaurin, G. Necula, A. Paszke, J. VanderPlas, S. Wanderman-Milne, et al. Jax: composable transformations of python + numpy programs. 2018.

S. De, S. L. Smith, A. Fernando, A. Botev, G. Cristian-Muraru, A. Gu, R. Haroun, L. Berrada, Y. Chen, S. Srinivasan, G. Desjardins, A. Doucet, D. Budden, Y. W. Teh, R. Pascanu, N. D. Freitas, and C. Gulcehre. Griffin: Mixing gated linear recurrences with local attention for efficient language models, 2024.

Gemini Team. Gemini: A family of highly capable multimodal models, 2023.

Gemma Team. Gemma: Open models based on gemini research and technology, 2024.

A. Gu, K. Goel, and C. Ré. Efficiently modeling long sequences with structured state spaces. arXiv preprint arXiv:2111.00396, 2021.

A. Q. Jiang, A. Sablayrolles, A. Mensch, C. Bamford, D. S. Chaplot, D. de las Casas, F. Bressand, G. Lengyel, G. Lample, L. Saulnier, L. R. Lavaud, M.-A. Lachaux, P. Stock, T. L. Scao, T. Lavril, T. Wang, T. Lacroix, and W. E. Sayed. Mistral 7b, 2023.

T. Kudo and J. Richardson. Sentencepiece: A simple and language independent subword tokenizer and detokenizer for neural text processing, 2018.

A. Orvieto, S. L. Smith, A. Gu, A. Fernando, C. Gulcehre, R. Pascanu, and S. De. Resurrecting recurrent neural networks for long sequences. arXiv preprint arXiv:2303.06349, 2023.

A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, A. Desmaison, A. Köpf, E. Yang, Z. DeVito, M. Raison, A. Tejani, S. Chilamkurthy, B. Steiner, L. Fang, J. Bai, and S. Chintala. Pytorch: An imperative style, high-performance deep learning library, 2019.

A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin. Attention is all you need, 2023.
