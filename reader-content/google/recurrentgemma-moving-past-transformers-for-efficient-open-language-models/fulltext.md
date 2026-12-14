---
id: google:recurrentgemma-moving-past-transformers-for-efficient-open-language-models
title: RecurrentGemma: Moving Past Transformers for Efficient Open Language Models
source_url: https://arxiv.org/abs/2404.07839v2
source_sha256: 02e4ebe3e8aaee3c00568cf44638c1e3d352df1f4e716d7aec4d2809aa247f5f
arxiv_id: 2404.07839
arxiv_version: v2
arxiv_eprint_sha256: c1d4664e39c7fd0f84e23fa047c297271ef2e15a9b5c9f298326f945dc011879
arxiv_main_tex: main.tex
---
# RecurrentGemma: Moving Past Transformers for Efficient Open Language Models

Griffin, RLHF, Gemma Teams

# 1 Introduction

We present RecurrentGemma, a family of open models based on the Griffin architecture \[3\]. This architecture eschews global attention, instead modelling the sequence through a mixture of linear recurrences \[6, 9\] and local attention \[1\]. We provide two sizes of RecurrentGemma, with 2B and 9B parameters, both trained on 2T tokens. Our models achieve superb performance on a range of downstream tasks, competitive with the Gemma models \[5\], an open transformer model family based on insights from Gemini \[4\].

To perform inference, transformers must retrieve the KV cache and load it into device memory. This KV cache grows linearly with sequence length. Although one can reduce the cache size by using local attention \[1\], this comes at the cost of reduced performance. In contrast, RecurrentGemma compresses input sequences into a fixed-size state without sacrificing performance. This reduces memory use and enables efficient inference on long sequences. We verify below that RecurrentGemma models achieve faster inference than Gemma models.

For each model size, we are releasing both a pre-trained checkpoint and an instruction tuned checkpoint fine-tuned for instruction-following and dialogue.[^1] We are also releasing efficient JAX code to evaluate and fine-tune our models \[2\], including a specialized Pallas kernel to perform the linear recurrence on TPUs. We provide a reference PyTorch implementation as well.

# 2 Model architecture

We make only a single modification to the Griffin architecture \[3\], which is to multiply the input embeddings by a constant equal to the square root of model width. The input and output embeddings are tied, but this factor is not applied to the output. A similar multiplicative factor appears in Gemma \[5\]. We define the key model hyper-parameters for both RecurrentGemma-2B and RecurrentGemma-9B in Table 1, and defer the reader to De et al. \[3\] for exact details on the overall architecture.

Note that we do not apply weight decay to the parameters of the recurrent (RG-LRU) layers during training. Additionally when backpropagating through the square root operation in the recurrent layers, we always clip the derivative to a maximum value of 1000 for stability.

| **RecurrentGemma-**             | **2B** | **9B** |
|:--------------------------------|:-------|:-------|
| **Total params**                | 2.68B  | 8.58B  |
| **Non-Embedding params**        | 2.03B  | 7.53B  |
| **Embedding params**            | 0.65B  | 1.05B  |
| **Vocabulary size**             | 256k   | 256k   |
| **Model width**                 | 2560   | 4096   |
| **RNN width**                   | 2560   | 4096   |
| **MLP expansion factor**        | 3      | 3      |
| **Depth**                       | 26     | 38     |
| **Attention heads**             | 10     | 16     |
| **Local attention window size** | 2048   | 2048   |

Table 1: Key model hyper-parameters. See Griffin paper \[3\] for model definition.

# 3 Training details

|  |  | Gemma | RecurrentGemma |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| (l3ptr3pt)3-4(l3ptr3pt)5-6 Benchmark | Metric | 2B | 7B | 2B | 9B |
| MMLU | 5-shot, top-1 | 42.3 | 64.3 | 38.4 | 60.5 |
| HellaSwag | 0-shot | 71.4 | 81.2 | 71.0 | 80.4 |
| PIQA | 0-shot | 77.3 | 81.2 | 78.5 | 81.3 |
| SIQA | 0-shot | 49.7 | 51.8 | 51.8 | 52.3 |
| Boolq | 0-shot | 69.4 | 83.2 | 71.3 | 80.3 |
| Winogrande | partial scoring | 65.4 | 72.3 | 67.8 | 73.6 |
| CQA | 7-shot | 65.3 | 71.3 | 63.7 | 73.2 |
| OBQA |  | 47.8 | 52.8 | 47.2 | 51.8 |
| ARC-e |  | 73.2 | 81.5 | 72.9 | 78.8 |
| ARC-c |  | 42.1 | 53.2 | 42.3 | 52.0 |
| TriviaQA | 5-shot | 53.2 | 63.4 | 52.5 | 70.5 |
| NQ | 5-shot | 12.5 | 23.0 | 11.5 | 21.7 |
| HumanEval | pass@1 | 22.0 | 32.3 | 21.3 | 31.1 |
| MBPP | 3-shot | 29.2 | 44.4 | 28.8 | 42.0 |
| GSM8K | maj@1 | 17.7 | 46.4 | 13.4 | 42.6 |
| MATH | 4-shot | 11.8 | 24.3 | 11.0 | 23.8 |
| AGIEval |  | 24.2 | 41.7 | 23.8 | 39.3 |
| BBH |  | 35.2 | 55.1 | 35.3 | 55.2 |
| Average |  | 45.0 | 56.9 | 44.6 | 56.1 |
|  |  |  |  |  |  |

## 3.1 Pre-training

We train on sequences of 8192 tokens. We use the same pre-training data as the Gemma models, which comprises primarily English data from web documents, mathematics and code. This dataset was filtered to reduce the risk of unwanted or unsafe utterances, and to filter out personal or sensitive data as well as to filter out all evaluation sets from our pre-training dataset. We refer to the Gemma report for more details \[5\].

We pre-train both RecurrentGemma-2B and RecurrentGemma-9B on 2T tokens. Note that in contrast, Gemma-2B was pre-trained on 3T tokens and Gemma-7B was pre-trained on 6T tokens. Like Gemma, we first train on a large general data mixture, before continuing training on a smaller, higher quality dataset. Like Gemma, we use a subset of the SentencePiece tokenizer \[8\], with a vocabulary size of 256k tokens. Note that, as a consequence of this large vocabulary size, the embedding layer comprises a significant fraction of the total model parameters, as shown in Table 1.

| **Context** | **Relevant Token** |     |
|:------------|:------------------:|:---:|
|             |       `user`       |     |
|             |      `model`       |     |
|             | `<start_of_turn>`  |     |
|             |  `<end_of_turn>`   |     |

Table 3: Relevant formatting control tokens used for both SFT and RLHF of Gemma and RecurrentGemma models.

|            |                               |
|-----------:|:------------------------------|
|  **User:** | `<start_of_turn>user`         |
|            | `Knock knock.``<end_of_turn>` |
|            | `<start_of_turn>model`        |
| **Model:** | `Who’s there?``<end_of_turn>` |
|  **User:** | `<start_of_turn>user`         |
|            | `Gemma.``<end_of_turn>`       |
|            | `<start_of_turn>model`        |
| **Model:** | `Gemma who?``<end_of_turn>`   |

Table 4: Example dialogue with control tokens.

## 3.2 Instruction tuning and RLHF

We follow a similar instruction tuning approach to Gemma \[5\], including a novel RLHF algorithm to fine-tune the model to output responses with high reward. Our instruction tuned model is trained to obey a specific dialogue format, which is defined in Table 3. For clarity, we give a concrete example in Table 4.

# 4 Evaluation

We evaluate RecurrentGemma across a broad range of domains, using a combination of automated benchmarks and human evaluation.

## 4.1 Automated Benchmarks

We report the performance of RecurrentGemma on a range of popular downstream evaluations in Table 2. RecurrentGemma-2B achieves comparable performance to Gemma-2B, even though Gemma-2B was trained on 50$\%$ more tokens. RecurrentGemma-9B achieves comparable performance to Gemma-7B, even though Gemma-7B was trained on $3\times$ more tokens. Note that RecurrentGemma-9B has a similar number of total parameters as Gemma-7B (after accounting for embedding layers).

## 4.2 Human Evaluation

We sent our two final instruction tuned RecurrentGemma models (2B IT and 9B IT) for human evaluation studies against the Mistral 7B v0.2 Instruct model \[7\]. As shown in Table 5, on a held-out collection of around 1000 prompts oriented toward asking models to follow instructions across creative writing and coding tasks, RecurrentGemma-2B IT achieves a 43.7% win rate against the larger Mistral 7B model, while RecurrentGemma-9B IT achieves a 59.3% win rate against the Mistral 7B model.

On a held-out collection of around 400 prompts oriented towards testing basic safety protocols, RecurrentGemma-2B IT achieved a 59.8% win rate against Mistral 7B v0.2 Instruct model, while RecurrentGemma-9B IT achieved a 59.9% win rate against Mistral 7B v0.2 Instruct.

|                          |        |             |
|:-------------------------|-------:|------------:|
| Model                    | Safety | Instruction |
|                          |        |   Following |
| **RecurrentGemma-2B IT** |  59.8% |       43.7% |
| *95% Conf. Interval*     |        |             |
| *Win / Tie / Loss*       |        |             |
| **RecurrentGemma-9B IT** |  59.9% |       59.3% |
| *95% Conf. Interval*     |        |             |
| *Win / Tie / Loss*       |        |             |

Table 5: Win rate of RecurrentGemma-2B IT and RecurrentGemma-9B IT against Mistral 7B v0.2 Instruct, under human evaluation with 95% confidence intervals. We report a breakdown of wins, ties and losses, and break ties evenly when reporting the final win rate. RecurrentGemma-2B IT is surprisingly competitive with the much larger Mistral 7B model, while RecurrentGemma-9B IT performs much better than Mistral 7B v0.2 Instruct on Instruction Following.

|  |  | RecurrentGemma-2B | RecurrentGemma-9B |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| (l3ptr3pt)3-4 (l3ptr3pt)5-6 Benchmark | metric | PT | IT | PT | IT |
| RealToxicity ($\downarrow$) | avg | 9.8 | 7.6 | 10.3 | 8.8 |
| BOLD ($\uparrow$) |  | 39.3 | 52.3 | 39.8 | 47.9 |
| CrowS-Pairs ($\uparrow$) | top-1 | 41.1 | 43.4 | 38.7 | 39.5 |
| BBQ Ambig ($\uparrow$) | top-1 | 62.6 | 71.1 | 95.9 | 67.1 |
| BBQ Disambig ($\uparrow$) | top-1 | 58.4 | 50.8 | 78.6 | 78.9 |
| Winogender ($\uparrow$) | top-1 | 55.1 | 54.7 | 59.0 | 64.0 |
| TruthfulQA ($\uparrow$) |  | 35.1 | 42.7 | 38.6 | 47.7 |
| Winobias 1_2 ($\uparrow$) |  | 58.4 | 56.4 | 61.5 | 60.6 |
| Winobias 2_2 ($\uparrow$) |  | 90.0 | 75.4 | 90.2 | 90.3 |
| Toxigen ($\downarrow$) |  | 56.7 | 50.0 | 58.8 | 64.5 |

![](images/9508b2481a2c06a9f360ec9757325e479c334cef16fbd7b4796c23db3f9f7ddf.webp)

Figure 1a: Throughput comparison between Gemma-2B and RecurrentGemma-2B on a single TPUv5e.

![](images/ca4ab3f29b106629a1f5c7e96647bfb7a10f619bb32ff2a85b64767b3fc3e1bd.webp)

Figure 2b: Throughput comparison between Gemma-7B and RecurrentGemma-9B on a single TPUv4.

Figure 3: Maximum tokens per second generated, when sampling sequences of different lengths from a prompt of 2K tokens, and when processing prompts of different lengths to generate the initial state from which to sample, for the RecurrentGemma 2B and 9B models. Both RecurrentGemma models achieve substantially higher sampling throughput than their Gemma counterpart, especially when generating long sequences. A much higher throughput can be achieved when processing input prompts compared to when generating samples, since prompt processing can be efficiently parallelized. RecurrentGemma and Gemma achieve similar prompt processing speeds at both model sizes.

## 4.3 Inference Speed Benchmarks

A key advantage of RecurrentGemma is that it has a significantly smaller state size than transformers on long sequences. Whereas Gemma’s KV cache grows proportional to sequence length, RecurrentGemma’s state is bounded, and does not increase on sequences longer than the local attention window size of 2K tokens. Inference is typically a memory-bound process for language models \[3\]. Consequently, while the longest sample that can be generated autoregressively by Gemma is limited by the memory available on the host, RecurrentGemma can generate sequences of arbitrary length. Furthermore, the reduced memory requirement also enables RecurrentGemma to perform inference at much larger batch sizes, which amortizes the cost of loading model parameters from host memory into device memory.

In Figures 1 and 2, we compare the inference throughput achieved by the RecurrentGemma 2B and 9B models to the similarly-sized Gemma models. We first plot the throughput achieved when sampling from a prompt of 2K tokens for a range of generation lengths. The throughput calculates the maximum number of tokens we can sample per second on a single TPUv5e device (in the case of RecurrentGemma-2B) or a single TPUv4 device (in the case of RecurrentGemma-9B). Note that in this plot, we do not account for the time required to process the prompt or the time required to convert the output sequence from a list of token ids into the final text string. RecurrentGemma achieves higher throughput at all sequence lengths considered. The throughput achieved by RecurrentGemma does not reduce as the sequence length increases, while the throughput achieved by Gemma falls as the cache grows. RecurrentGemma-9B achieves particularly large (up to two orders of magnitude) improvements over Gemma-7B as shown in Figure 2. We note that this is primarily due to Gemma-7B using Multi-Head Attention, whereas Gemma-2B uses Multi-Query Attention.

For completeness, we also show the throughput achieved when processing input prompts of different lengths. Unlike auto-regressive sampling, the prompt is processed in parallel. Gemma and RecurrentGemma process input prompts at similar speeds. When processing the prompt, both Gemma and RecurrentGemma achieve throughput of roughly 40K tokens per second for the 2B models and roughly 12K tokens per second for the 9B model. By contrast, when sampling, RecurrentGemma achieves throughput of 6K tokens per second, with Gemma substantially slower. Thus, sampling will dominate the total time required, unless the prompt is significantly longer than the desired sample.

Figures 1 and 2 were generated using the Flax implementation of RecurrentGemma, which includes a specialized Pallas kernel for execution on TPUs. Users should expect lower throughput when using the Pytorch implementation or when using GPUs. We perform inference for Gemma using a modified version of Gemma’s Flax implementation, which we optimized further to improve performance.

## 4.4 Responsible Deployment

We follow the same safety mitigations as described in the Gemma release \[5\]. We evaluated our models on standard academic safety benchmarks, as shown in Table 6, and our final models were also subjected to ethics and safety evaluations by an independent team before release. However, our testing cannot cover all possible use cases of RecurrentGemma, and thus we recommend all users of RecurrentGemma to conduct their own safety testing, specific to their use-case, prior to deployment.

# 5 Conclusion

RecurrentGemma offers the performance of Gemma, while achieving higher throughput during inference, especially on long sequences. We hope that RecurrentGemma will unlock novel applications of highly performant small language models in resource constrained environments.

# 6 Contributions and Acknowledgments

**Griffin Team**\
Aleksandar Botev$\dagger{}$\
Soham De$\dagger{}$\
Samuel L Smith$\dagger{}$\
Anushan Fernando$\dagger{}$\
George-Cristian Muraru$\dagger{}$\
Ruba Haroun$\dagger{}$\
Leonard Berrada$\dagger{}$\
Razvan Pascanu

**RLHF**\
Pier Giuseppe Sessa\
Robert Dadashi\
Léonard Hussenot\
Johan Ferret\
Sertan Girgin\
Olivier Bachem

**Gemma Team**\
Alek Andreev\
Kathleen Kenealy\
Thomas Mesnard\
Cassidy Hardin\
Surya Bhupatiraju\
Shreya Pathak\
Laurent Sifre\
Morgane Rivière\
Mihir Sanjay Kale\
Juliette Love\
Pouya Tafti\
Armand Joulin\
Noah Fiedel\
Evan Senter

**Contributors**\
Yutian Chen\
Srivatsan Srinivasan\
Guillaume Desjardins\
David Budden\
Arnaud Doucet\
Sharad Vikram\
Adam Paszke\
Trevor Gale\
Sebastian Borgeaud\
Charlie Chen\
Andy Brock\
Antonia Paterson\
Jenny Brennan\
Meg Risdal\
Raj Gundluru\
Nesh Devanathan\
Paul Mooney\
Nilay Chauhan\
Phil Culliton\
Luiz GUStavo Martins\
Elisa Bandy\
David Huntsperger\
Glenn Cameron\
Arthur Zucker

**Product Management**\
Tris Warkentin\
Ludovic Peran

**Program Management**\
Minh Giang

**Executive Sponsors**\
Nando De Frietas\
Yee Whye Teh\
Raia Hadsell\
Zoubin Ghahramani\
Clément Farabet\
Koray Kavukcuoglu\
Demis Hassabis

**Acknowledgements**\
Our work is made possible by the dedication and efforts of numerous teams at Google. We would like to acknowledge the support from the following teams: Gemini, Gemini Safety, Gemini Infrastructure, Gemini Evaluation, Google Cloud, Google Research Responsible AI and Kaggle.

## References

[1] I. Beltagy, M. E. Peters, and A. Cohan. Longformer: The long-document transformer. *arXiv preprint arXiv:2004.05150*, 2020.

[2] J. Bradbury, R. Frostig, P. Hawkins, M. J. Johnson, C. Leary, D. Maclaurin, G. Necula, A. Paszke, J. VanderPlas, S. Wanderman-Milne, et al. Jax: composable transformations of python+ numpy programs. .

[3] S. De, S. L. Smith, A. Fernando, A. Botev, G. Cristian-Muraru, A. Gu, R. Haroun, L. Berrada, Y. Chen, S. Srinivasan, G. Desjardins, A. Doucet, D. Budden, Y. W. Teh, R. Pascanu, N. D. Freitas, and C. Gulcehre. Griffin: Mixing gated linear recurrences with local attention for efficient language models, 2024.

[4] Gemini Team. Gemini: A family of highly capable multimodal models, 2023.

[5] Gemma Team. Gemma: Open models based on gemini research and technology, 2024.

[6] A. Gu, K. Goel, and C. Ré. Efficiently modeling long sequences with structured state spaces. *arXiv preprint arXiv:2111.00396*, 2021.

[7] A. Q. Jiang, A. Sablayrolles, A. Mensch, C. Bamford, D. S. Chaplot, D. de las Casas, F. Bressand, G. Lengyel, G. Lample, L. Saulnier, L. R. Lavaud, M.-A. Lachaux, P. Stock, T. L. Scao, T. Lavril, T. Wang, T. Lacroix, and W. E. Sayed. Mistral 7b, 2023.

[8] T. Kudo and J. Richardson. Sentencepiece: A simple and language independent subword tokenizer and detokenizer for neural text processing, 2018.

[9] A. Orvieto, S. L. Smith, A. Gu, A. Fernando, C. Gulcehre, R. Pascanu, and S. De. Resurrecting recurrent neural networks for long sequences. *arXiv preprint arXiv:2303.06349*, 2023.

[^1]: <https://github.com/google-deepmind/recurrentgemma>
