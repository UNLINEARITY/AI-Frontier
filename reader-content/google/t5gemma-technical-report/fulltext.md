---
id: google:t5gemma-technical-report
title: Encoder-Decoder Gemma: Improving the Quality-Efficiency Trade-Off via Adaptation
source_url: https://arxiv.org/abs/2504.06225v1
source_sha256: 07987673c642c847257a7dc5304f6b0bf3127bb3ca61ea19950d513080f5fa9b
arxiv_id: 2504.06225
arxiv_version: v1
arxiv_eprint_sha256: 4b4a7b521f25c29e0b1f13c4c1d40d9ffdd73708b5b1128530c5f7be5aa7c123
arxiv_main_tex: paper.tex
---
# Encoder-Decoder Gemma: Improving the Quality-Efficiency Trade-Off via Adaptation

**Abstract**

While decoder-only large language models (LLMs) have shown impressive results, encoder-decoder models are still widely adopted in real-world applications for their inference efficiency and richer encoder representation. In this paper, we study a novel problem: adapting pretrained decoder-only LLMs to encoder-decoder, with the goal of leveraging the strengths of both approaches to achieve a more favorable quality-efficiency trade-off. We argue that adaptation not only enables inheriting the capability of decoder-only LLMs but also reduces the demand for computation compared to pretraining from scratch. We rigorously explore different pretraining objectives and parameter initialization/optimization techniques. Through extensive experiments based on Gemma 2 (2B and 9B) and a suite of newly pretrained mT5-sized models (up to 1.6B), we demonstrate the effectiveness of adaptation and the advantage of encoder-decoder LLMs. Under similar inference budget, encoder-decoder LLMs achieve comparable (often better) pretraining performance but substantially better finetuning performance than their decoder-only counterpart. For example, Gemma 2B-2B outperforms Gemma 2B by $\sim$7% after instruction tuning. Encoder-decoder adaptation also allows for flexible combination of different-sized models, where Gemma 9B-2B significantly surpasses Gemma 2B-2B by $>$3%. The adapted encoder representation also yields better results on SuperGLUE. We will release our checkpoints to facilitate future research.

# 1 Introduction

Neural network architectures are often designed to incorporate certain assumptions or inductive biases regarding the input data, leading to either improved model performance or better computational efficiency, if not both. Unlike the popular decoder-only architecture used for large language model (LLM) \[5\], the encoder-decoder architecture adopts separate modeling modules – an encoder for input understanding and a decoder for output generation \[43\]. This separation decouples parameters for different functionalities and thus enjoys higher freedom in handling contextual representation and challenging tasks \[41, 46\]. It also offers high flexibility in changing the encoder and decoder size (e.g., a large encoder paired with a small decoder) to control the quality-efficiency trade-off \[24, 53\], an increasingly important aspect for LLM deployment \[17\]. Despite these benefits, however, the study on encoder-decoder LLMs receive little to no attention nowadays.

In this paper, we revisit this classical architecture by exploring the following question: can we get strong(er) encoder-decoder LLMs by adapting from existing pretrained decoder-only LLMs? We consider the adaptation more significantly than pretraining new models from scratch since pretraining is resource-intensive and powerful decoder-only models at different sizes are already widely available \[16, 42, 30, 50, 21\]. Our hypothesis is that, by reusing parameters from decoder-only models, we can accelerate training and effectively transfer their internal knowledge to encoder-decoder, preserving (even enhancing) their capabilities. Note adaptation also allows for pairing varying-sized decoder-only models to achieve specific quality-efficiency considerations. Yet, the optimal method for such adaptation and the extent to which performance can be improved remain open questions, which we aim to address rigorously.

![](images/8d7415d2d606510c41f63f128f41f6808931dbd6d997535634620d4b167b36fd.webp)

Figure 1: Overview of our approach. We build encoder-decoder models by adapting from pretrained decoder-only models. Model architecture and parameters are inherited from the decoder-only model except the cross-attention, for which we adopt different initialization methods depending on the encoder and decoder size. “ROPE”: rotary embedding; “FFN”: feed-forward layer.

We employ Gemma 2 \[42\] as the testbed. As shown in Figure 1, the encoder-decoder architecture follows the original Transformer \[43\] but equipped with Gemma 2 modifications. The key idea behind the adaptation is to initialize the parameters of the encoder-decoder model from pretrained decoder-only model(s) as a warmup and then pretrain or adapt all parameters with self-supervised learning. Depending on whether the encoder and the decoder share the same configuration, we propose different initialization and optimization strategies for the cross-attention layer. We also compare different pretraining objectives, including prefix language modeling with knowledge distillation \[20\] and UL2 \[41\]. Apart from Gemma 2 2B and 9B, we pretrain a series of small models to better understand the adaptation at different scales.

To thoroughly evaluate model performance, we adopt different benchmarks for pretrained and instruction-tuned models respectively, each covering a range of established academic evaluations. In addition, we use SuperGLUE \[44\] to measure the quality of the learned contextual representations. Our main findings are below:

- Leveraging pretrained decoder-only LLMs is an effective way to build powerful encoder-decoder LLMs, which yields substantially improved downstream performance particularly after instruction tuning under similar inference flops.

- Our adaptation method is highly flexible, allowing for pairing large encoder with small decoder, such as 9B-2B, with significant quality gains over Gemma 2 2B but similar generation latency.

- Adaptation is not only more compute efficient but also more effective than pretraining from scratch.

- Pretraining objective matters. Models trained with prefix language modeling and knowledge distillation are generally better at generative tasks, while UL2 models have better encoder representations.

# 2 Related Work

While the decoder-only architecture has become the *de facto* standard for LLMs, the debate between encoder-decoder and decoder-only modeling is still not conclusive. Many prior studies proposed different approaches to pretrain strong encoder-decoder models, e.g., MASS \[39\], T5 \[34\], mT5 \[48\], byT5 \[49\], BART \[27\], and OpenBA \[28\]. Tay et al. \[41\] compared different pretraining objectives, highlighting the superiority of UL2 and encoder-decoder modeling. Zhang et al. \[53\] systematically examined the scaling behavior of both architectures on machine translation, showing their similarity when adequate objectives are applied. Wang et al. \[46\] thoroughly explored different modeling choices and training objectives with a focus on LLM zero-shot generalization. They discovered that encoder-decoder LLMs after instruction tuning achieve the best performance, echoing with our experiments. They also studied adaptation, but it is between different pretraining objectives rather than from decoder-only LLMs to encoder-decoder LLMs.

Leveraging pretrained models for encoder-decoder modeling has been extensively explored. In the BERT era \[14\], researchers developed different ways of utilizing it to enhance encoder-decoder performance on downstream tasks, such as machine translation \[55, 10, 51\], grammatical error correction \[23\], summarization \[31\], and text generation \[7\]. Our work follows a similar spirit but is based on pretrained decoder-only LLMs and focuses on developing general-purpose encoder-decoder LLMs.

Another related direction is the development of inference friendly LLMs. Techniques for improving inference efficiency are many, ranging from quantization \[13\], key-value cache optimization \[12\], recurrent modeling \[18, 4\], to strong small LLMs with improved pretraining \[1, 32\], to name a few. While these techniques offer significant efficiency gains, their focus is fundamentally distinct and complementary to our proposed encoder-decoder adaptation, i.e., both approaches can be used in conjunction to realize greater overall efficiency.

# 3 Approach: Encoder-Decoder Adaptation

|  |  |  |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|
|  | \#Layers | $d_{model}$ | $d_{ffn}$ | \#heads (q/kv) | $d_{head}$ | \#Params |  |
|  |  |  |  |  |  | Decoder-Only | Encoder-Decoder |
| 2B | 26 | 2304 | 18432 | 8/4 | 256 | 2.0B | 4.0B (2B-2B) |
| 9B | 42 | 3584 | 28672 | 16/8 | 256 | 8.3B | 16.7B (9B-9B) |
| S (Small) | 8 | 512 | 1024 | 8/8 | 64 | 14.7M | 29.4M (S-S) |
| B (Base) | 12 | 768 | 2048 | 12/12 | 64 | 56.7M | 113.3M (B-B) |
| L (Large) | 24 | 1024 | 2816 | 16/16 | 64 | 204.6M | 409.1M (L-L) |
| XL (Xlarge) | 24 | 2048 | 5120 | 32/32 | 64 | 780.3M | 1.6B (XL-XL) |

## 3.1 Architecture

Pretraining LLMs is both compute and time intensive. To reduce the amount of training required, we propose to adapt existing decoder-only LLMs to encoder-decoder and leverage pretrained decoder-only checkpoints for initialization, as shown in Figure 1. Due to this, we keep the encoder-decoder architecture as similar as possible to original decoder-only model, only introducing changes when necessary. This results in the following architecture:

1.  **Encoder** has exactly the same architecture as the decoder-only model, but self-attention is switched from causal to bidirectional. We provide ablations in Section 6 that illustrate the critical effect of bidirectional attention on downstream performance.

2.  In each **Decoder** block, FFN and self-attention parts are identical to the corresponding parts in decoder-only models, and cross-attention has the same number of heads and head dimension as self-attention, but attends to the whole output of the encoder.

We base our study on Gemma 2 \[42\]. But note our approach is highly flexible and isn’t restricted to specific decoder-only architectures. We can easily apply our method to other model families, such as LLaMA \[16\], QWen \[50\], and DeepSeek \[30\]. In theory, we can also adapt decoder-only models from different families, such as pairing LLaMA models with QWen models.

In addition, our approach allows for unbalanced encoder-decoder models, where the decoder is significantly smaller than the encoder. This provides better support for applications where input processing capabilities are more important than generative capacity. For example, for summarization, deep understanding of the input text is often more important than the generation part, as it doesn’t need to generate any new information. As a result, generation time is significantly reduced, while providing competitive quality.

## 3.2 Initialization

When initializing an encoder-decoder model from a decoder-only checkpoint, we try to map every layer to the most similar weight in the decoder-only checkpoint. In particular, the encoder is fully initialized from the decoder-only checkpoint, as it doesn’t introduce any new weights. In the decoder, FFN and self-attention subblocks are initialized from the FFN and self-attention weights from the corresponding layers in the decoder-only checkpoint.

Cross-attention is initialized from self-attention weights in the balanced setup where encoder and decoder have the same configuration. Otherwise, we first initialize cross-attention from scratch and then finetune it for the first $K$ steps as a warmup while freezing other model parameters. After $K$ steps, all model parameters are tuned.

## 3.3 Pretraining Objective

Decoder-only pretraining often adopts causal language modeling on a single sequence. In contrast, encoder-decoder adaptation requires separate input and target sequences to be fed to the encoder and decoder separately. We explore two classical pretraining objectives for encoder-decoder modeling: prefix language modeling (PrefixLM) and UL2 \[41, 46\].

PrefixLM behaves similar to causal language modeling except for its prefix condition. To simplify the preprocessing, we split a sequence equally into two halves, the first half used as input and the second one as target. This also eases the adoption of knowledge distillation from decoder-only models. UL2 is more complicated. It is composed of several denoising tasks at different levels of complexity. We prepare UL2 data following Tay et al. \[41\]. We compare their performance in experiments.

# 4 Setup

#### Data Setting

Our data for pretraining and instruction tuning – including supervised finetuning (SFT) and reinforcement learning from human feedback (RLHF) – follow Gemma 2 \[42\]. For the adaptation, we preprocess the Gemma 2 pretraining data (8 trillion tokens) with PrefixLM and UL2. Note Gemma 2 pretraining data comes with knowledge distillation. We preserve this information for PrefixLM while adopting ground-truth targets for UL2 as mapping the teacher logits to UL2 is non-trivial. The preprocessed data has an input-output sequence length of 4096-4096 and 8192-8192 for PrefixLM and UL2, respectively. We adapt our models on up to 2 trillion tokens.

#### Model Setting

We use Gemma 2 (2B and 9B) as the base decoder-only LLM. We also pretrain several smaller models (Small, Base, Large, and XL) following mT5 configurations \[48\] under the Gemma 2 framework, and then adapt them to encoder-decoder LLMs. Detailed model configurations are given in Table 1.

#### Evaluation

We employ diverse academic evaluation datasets to evaluate different capabilities of LLMs. Concretely, we use the following benchmarks:

- Pretraining (PT) benchmark: Boolq \[8\], SIQA \[37\], PIQA \[3\], ARC-c&ARC-e \[9\], MMLU \[19\], MMLU Pro \[47\], HellaSwag \[52\], Winogrande \[36\], TruthfulQA \[29\], AGIEval \[54\], BBH \[40\], DROP \[15\], GPQA \[35\], GSM8K \[11\], HumanEval \[6\], Lambada \[33\], MATH-500 \[19\], MBPP \[2\], NQ \[26\], TriviaQA \[22\], and WMT23 \[25\]. We perform zero/few-shot prompting for pretrained LLMs, and report the averaged result as *PT score*.

- Instruction-tuning (IT) benchmark: GSM8K, MMLU, MMLU Pro, MBPP, HumanEval, MATH-500, BBH, GPQA (Diamond), WMT23, and MGSM \[38\]. We perform zero/few-shot prompting with task-specific instruction for instruction-tuned models, and report the averaged result as *IT score*.

- SuperGLUE \[45\]: we use this benchmark to examine the learned contextual representation. We stack a task-specific head on the representation of the last token in the encoder (decoder) of the encoder-decoder (decoder-only) LLM, and finetune all parameters on the training set. Learning rate, batch size, and dropout are grid-searched for each task. We reformulate all tasks as classification tasks and report averaged dev-set accuracy over COPA, WIC, WSC, RTE, MultiRC, CB, and Boolq.

For generative tasks, we always apply greedy sampling. We perform pretraining, SFT, and RLHF based on the Gemma 2 recipe except for the learning rate which we tune empirically for encoder-decoder LLMs. In unbalanced encoder-decoder adaptation, e.g. 9B-2B, we set the cross-attention warmup step $K$ to 1000.

# 5 Results

![](images/7a8857fa8831a5879026fcc0449d828b6585f91ccf072389be2a1be3d5ba58e5.webp)

Figure 2: Pretraining performance as a function of the number of pretrained tokens during the adaptation.

#### The encoder-decoder adaptation converges rapidly, particularly for balanced architectures.

While adaptation leverages pretrained parameters for initialization, whether and how this benefits model convergence is still questionable. Figure 2 shows the change of PT performance with respect to the amount of pretrained tokens. Obviously, adaptation is very computationally efficient, converging quickly and achieving similar performance to its decoder-only counterpart after only tens of billions of tokens. Balanced architectures (2B-2B and 9B-9B) converge much faster than the unbalanced ones (9B-2B) since all parameters in the former are initialized from pretrained decoder-only models while the cross-attention in the latter is randomly initialized.

We also notice that additional pretraining improves balanced models a little on average but substantially benefits some tasks, like GSM8K and DROP. Besides, 9B-2B performance increases consistently during the adaptation, quickly surpassing Gemma 2 2B and moving towards Gemma 2 9B. This demonstrates the feasibility of encoder-decoder adaptation from varying-sized decoder-only LLMs, as well as its ability to utilize the knowledge from pretrained models.

#### Pretraining objective matters: UL2 and PrefixLM show different characteristics.

Previous study reported the superiority of UL2 over PrefixLM \[41\], but PrefixLM in our study is enhanced with knowledge distillation, which often improves small models significantly. We compare these two objectives for the adaptation in Table 2.

We find that PrefixLM and UL2 have their own strengths. Specifically, UL2 delivers stronger contextual representations, outweighing PrefixLM on SuperGLUE across most model scales, resonating with previous findings \[41\]. In contrast, PrefixLM produces more powerful generative LLMs thanks to its generation nature and the knowledge distillation. It surpasses UL2 on PT and IT benchmarks in most cases. Particularly, it outperforms UL2 at 9B-2B on both PT and IT by up to 3.6, a significant margin. Since generative LLMs have become the mainstream, we base our following analysis on PrefixLM. We discuss our attempts to combine PrefixLM and UL2 in the next section.

#### Encoder-decoder LLMs outperform decoder-only LLMs especially after instruction tuning.

Table 2 also shows that the adapted encoder-decoder LLMs achieve comparable or slightly better pretraining performance than their decoder-only counterpart but with substantially improved instruction-tuning performance, echoing with the findings of Wang et al. \[46\]. For example, the 9B-9B encoder-decoder LLM surpasses Gemma 2 9B by 1.4 and 4.9 on PT and IT, respectively. The performance gap further increases to 1.8 and 7.1 at 2B-2B scale. We notice that the adaption performs slightly worse at scales below 2B on PT, but the improvements on IT are still promising, e.g. 7.2 at XL-XL.

Regardless of PT or IT models, pretraining objectives, and model scales, encoder-decoder LLMs perform consistently better than decoder-only LLMs on SuperGLUE. This suggests that the contextual representation from encoder-decoder LLMs is often of higher quality, likely due to bidirectional self-attention.

We need to highlight that the above analysis is based on the overall performance, which may not apply when it comes to a specific downstream task. As shown in Table 3, there are some tasks favoring encoder-decoder models while others favoring decoder-only models especially for PT models. For example, after pretraining, Gemma 2 9B surpasses 9B-9B by 4.1 on ARC-C but underperforms it by 4.4 on Winogrande; while encoder-decoder LLM shows more consistent advantage after instruction tuning, 9B-9B still lags behind Gemma 2 9B by 0.9 on WMT23. This illustrates the complexity when evaluating LLM capability as well as the risk of reaching misleading conclusions when adopting biased evaluation tasks. We reduce such risk by selecting as diverse and broad tasks as possible for evaluation.

![](images/dd7e2a75bde1bb285c3ba4d6a8746efb312bc75ee9775b60b0e9ac8057bfc5b3.webp)

Figure 3: Comparisons of decoder-only LLMs with adapted encoder-decoder models under inference flops. We show PT, IT, and SuperGLUE performance. Inference flops is estimated with a sequence length of 4096-4096 and 8192 for encoder-decoder and decoder-only LLMs, respectively. Note the upper left corner marks the quality-efficiency frontier.

![](images/90ca6ff99bdb2bf706b18cbb73721b27de94c0e26ec2152625a854fb159479ca.webp)

Figure 4: GSM8K performance as a function of latency for RLHFed models. Latency is estimated as milliseconds (ms) per query by answering 200 reasoning questions from GSM8K. Batch size of 1 is used.

#### Encoder-decoder LLMs balance quality and inference efficiency more effectively.

We next analyze different models from the perspective of inference efficiency which becomes increasingly crucial for model deployment. Figure 3 shows that balanced encoder-decoder LLMs have similar inference flops to their decoder-only counterparts, e.g. 2B-2B vs. Gemma 2 2B. As such, encoder-decoder models often dominate the quality-inference efficiency frontier across PT, IT, and SuperGLUE benchmarks.

We acknowledge that inference flops may not correlate well with actual running speed due to factors like inter-device communication, key-value caching, and autoregressive bottleneck. We then provide the latency results measured on GSM8K for 2B and 9B models in Figure 4, which further verified the above analysis. 9B-9B and 2B-2B show similar latency to Gemma 2 9B and 2B, respectively, but clearly better performance. In particular, 9B-2B, the one pairing large encoder and small decoder, shows similar latency to Gemma 2 2B but significantly better performance than 2B-2B.

Together, these confirm that encoder-decoder adaptation indeed provides a more flexible way for balancing between quality and inference speed.

# 6 Discussion

#### Is the improvement after the adaptation simply due to the extra pretraining compute?

Not really. We also tried to apply more pretraining compute to Gemma 2 2B by going through another 6 trillion tokens, which leads to a PT score of 48.57, still significantly below the encoder-decoder adaptation, 49.7. This indicates that the additional pretraining compute can’t fully explain the improvements from the adaptation and we argue that the inductive bias of encoder-decoder modeling plays a crucial role.

#### Does cross-attention warmup matter for unbalanced encoder-decoder?

Yes. Our preliminary experiments with 9B-2B and UL2 on 800B tokens show that the pretraining performance over Boolq and GSM8K reduces from 62.5 to 61.8 without the warmup. Besides, increasing warmup steps from 1K to 5K further reduces performance to 60.2. An adequate amount of warmup optimization is required to reach the optimal performance.

#### Can we switch from grouped-query attention to multi-head self attention for the encoder?

Yes but with mixed results. Gemma 2 adopts grouped-query attention (GQA) to improve its decoding efficiency. However, unlike the decoder, the encoder can be fully parallelized during inference, making the use of multi-head attention (MHA) reasonable. We tried to expand GQA in Gemma 2 2B to MHA by replicating head parameters for the encoder self-attention. Under PrefixLM, this improves PT performance to 50.2 by 0.5 at 2B-2B but reduces IT performance to 43.5 by 2.9. We thus still stick to GQA when adapting Gemma 2 2B and 9B for the encoder.

#### Does bidirectional self-attention matter for the encoder?

Yes. A crucial difference between encoder-decoder and decoder-only LLMs is the use of bidirectional self-attention. We also tested keeping the encoder self-attention causal at 2B-2B, which achieves a PT and IT score of 45.6 and 41.7, lagging behind its bidirectional counterpart substantially by 4.1 and 4.7, respectively. Note, the causal 2B-2B model surpasses Gemma 2 2B on IT by 2.7, although it performs worse on PT. This suggests that bidirectional self-attention contributes greatly to the success of our adaptation, but is not the only factor.

|             | Adaptation |  Scratch |          |          |         |          |
|:------------|-----------:|---------:|---------:|---------:|--------:|---------:|
| 2-4 (lr)5-7 |         PT |       IT |       SG |       PT |      IT |       SG |
| S-S         |       22.8 |      9.8 |     68.8 | **24.0** | **9.9** | **70.5** |
| B-B         |       26.9 | **12.9** |     72.3 | **28.1** |    11.8 | **75.5** |
| L-L         |   **31.6** | **17.5** |     78.1 |     30.9 |    17.1 | **78.5** |
| XL-XL       |   **39.5** | **30.7** | **85.7** |     37.7 |    28.8 |     79.5 |
| 2B-2B       |   **49.7** | **46.4** | **88.3** |     47.1 |    43.9 |     84.5 |

Table 4: Results for encoder-decoder models adapted with PrefixLM (*Adaptation*) and pretrained from scratch (*Scratch*). *SG*: SuperGLUE score for SFTed models.

![](images/efcd0c3c966df445c64ae48085d3a36b4399995faeae7b15b7501ac459df9acd.webp)

Figure 5: Quality change for the two-stage optimization. “UL2-then-PrefixLM”: switch the training objective from UL2 to PrefixLM for the final 10% tokens; “PrefixLM-then-UL2”: similar but from PrefixLM to UL2.

![](images/899fe343aad5d0d7c6a66a4cc30dd48c4250504787c34afd3568bc2a80c1e954.webp)

Figure 6: Correlation analysis between PT performance and its corresponding IT/SuperGLUE performance.

#### Would pretraining encoder-decoder LLMs from scratch yield better performance?

Not really. Pretraining from scratch is a common method for developing new LLMs. We also pretrained encoder-decoder LLMs from scratch on 8 trillion tokens with PrefixLM. Table 4 summarizes the results. Despite using more pretraining tokens, encoder-decoder LLMs pretrained from scratch only perform better at small scales, such as S-S and B-B, beyond which adaptation shows clear superiority. As such, adaptation is a more computationally efficient way of developing powerful encoder-decoder LLMs.

#### Is IT/SuperGLUE score predicable from PT score?

Mixed. A general assumption in LLM development is that PT performance can be used as an indicator for downstream applications. We summarize all our ablations and put them in Figure 6. Over all data points and across all model sizes, the correlation is pretty strong: a Spearman’s $\rho$ of 0.97 and 0.89 for IT vs. PT and SuperGLUE vs. PT, respectively. However, when considering data points within each model size separately, the averaged Spearman’s $\rho$ reduces to 0.42 and 0.05, respectively and is not significant anymore.

In practice, we also noticed that PT checkpoints with weaker performance sometimes yield significantly better IT or SuperGLUE performance. When selecting PT checkpoints for a specific model size, it’s better to also examine their IT performance apart from PT results to avoid some biases or overfitting.

#### Can we get the best of both worlds from PrefixLM and UL2?

This is non-trivial. Our first attempt is to merge checkpoints trained from PrefixLM and UL2 with uniform weighting. Unfortunately, the merged model results in either similar or much worse performance. We argue that PrefixLM and UL2 lead to different training dynamics and converge to very different local minima. Directly merging their weights doesn’t work right out of the box.

We next explore a two-stage optimization, where we first adapt with PrefixLM and then shift to UL2 for the last 10% of training, and vice versa. Figure 5 shows very mixed results. Switching from PrefixLM to UL2 generally hurts performance. In contrast, switching from UL2 to PrefixLM improves IT performance, but suffers from reduction in PT and SuperGLUE performance.

Another direction is to jointly optimize the model on PrefixLM and UL2, which we leave for future work.

# 7 Conclusion and Future Work

In this paper, we presented methods for building powerful, general purpose encoder-decoder LLMs by adapting from pretrained decoder-only LLMs. Such adaptation offers high flexibility in leveraging different types/families of pretrained decoder-only models as well as combining different-sized models. Through extensive experiments based on Gemma 2, we demonstrated the feasibility and effectiveness of the adaptation: the adapted encoder-decoder LLMs outperform their decoder-only counterparts substantially after instruction tuning, dominating the quality-inference efficiency frontier. Besides, encoder-decoder LLMs also provide better contextual representations as evaluated on SuperGLUE.

We hope our findings inspire more researchers from academia and industry to revisit the encoder-decoder paradigm for LLM development. To facilitate the research, we will release the code and checkpoints at XXX (coming soon).

Our work still suffers from several limitations. Particularly, we only experimented with Gemma 2 models up to 9B, although the proposed approach could apply to other LLM families. In the future, we are interested in scaling the model size (e.g, to 27B), exploring other LLMs (such as LLaMA), examining more unbalanced setups, and testing the combination of dense and MoE LLMs. As mentioned above, we will also investigate better ways to leverage PrefixLM, knowledge distillation, and UL2. Extending our adapted encoder-decoder LLM to cross/multi-modality modeling (e.g., vision-language and speech-language) would be another intriguing direction.

# Acknowledgements

We’d like to thank Enrique Alfonseca, Tris Warkentin, Xiaodan Song, Sugato Basu, Inderjit Dhillon, Alexander Grushetsky, Pandu Nayak, Ramakrishnan Srikant, and Slav Petrov for their constructive feedback on the manuscript. We are grateful to Srinivasan Venkatachary for supporting this project.

## References

[1] Abdin, M., Aneja, J., Awadalla, H., Awadallah, A., Awan, A. A., Bach, N., Bahree, A., Bakhtiari, A., Bao, J., Behl, H., et al. Phi-3 technical report: A highly capable language model locally on your phone. *arXiv preprint arXiv:2404.14219*, 2024.

[2] Austin, J., Odena, A., Nye, M., Bosma, M., Michalewski, H., Dohan, D., Jiang, E., Cai, C., Terry, M., Le, Q., et al. Program synthesis with large language models. *arXiv preprint arXiv:2108.07732*, 2021.

[3] Bisk, Y., Zellers, R., Gao, J., Choi, Y., et al. Piqa: Reasoning about physical commonsense in natural language. In *Proceedings of the AAAI conference on artificial intelligence*, volume 34, pp. 7432–7439, 2020.

[4] Botev, A., De, S., Smith, S. L., Fernando, A., Muraru, G.-C., Haroun, R., Berrada, L., Pascanu, R., Sessa, P. G., Dadashi, R., et al. Recurrentgemma: Moving past transformers for efficient open language models. *arXiv preprint arXiv:2404.07839*, 2024.

[5] Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al. Language models are few-shot learners. *Advances in neural information processing systems*, 33: 1877–1901, 2020.

[6] Chen, M., Tworek, J., Jun, H., Yuan, Q., Pinto, H. P. D. O., Kaplan, J., Edwards, H., Burda, Y., Joseph, N., Brockman, G., et al. Evaluating large language models trained on code. *arXiv preprint arXiv:2107.03374*, 2021.

[7] Chen, Y.-C., Gan, Z., Cheng, Y., Liu, J., and Liu, J. Distilling knowledge learned in bert for text generation. *arXiv preprint arXiv:1911.03829*, 2019.

[8] Clark, C., Lee, K., Chang, M.-W., Kwiatkowski, T., Collins, M., and Toutanova, K. Boolq: Exploring the surprising difficulty of natural yes/no questions. In *NAACL*, 2019.

[9] Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., and Tafjord, O. Think you have solved question answering? try arc, the ai2 reasoning challenge. *arXiv:1803.05457v1*, 2018.

[10] Clinchant, S., Jung, K. W., and Nikoulina, V. On the use of BERT for neural machine translation. In Birch, A., Finch, A., Hayashi, H., Konstas, I., Luong, T., Neubig, G., Oda, Y., and Sudoh, K. (eds.), *Proceedings of the 3rd Workshop on Neural Generation and Translation*, pp. 108–117, Hong Kong, November 2019. Association for Computational Linguistics. . URL <https://aclanthology.org/D19-5611/>.

[11] Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., and Schulman, J. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

[12] Corallo, G. and Papotti, P. : Prompt-guided key-value cache compression for large language models. *Transactions of the Association for Computational Linguistics*, 12: 1517–1532, 2024. . URL <https://aclanthology.org/2024.tacl-1.83/>.

[13] Dettmers, T. and Zettlemoyer, L. The case for 4-bit precision: k-bit inference scaling laws. In *International Conference on Machine Learning*, pp. 7750–7774. PMLR, 2023.

[14] Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. : Pre-training of deep bidirectional transformers for language understanding. In Burstein, J., Doran, C., and Solorio, T. (eds.), *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, pp. 4171–4186, Minneapolis, Minnesota, June 2019. Association for Computational Linguistics. . URL <https://aclanthology.org/N19-1423>.

[15] Dua, D., Wang, Y., Dasigi, P., Stanovsky, G., Singh, S., and Gardner, M. Drop: A reading comprehension benchmark requiring discrete reasoning over paragraphs. *arXiv preprint arXiv:1903.00161*, 2019.

[16] Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., Mathur, A., Schelten, A., Yang, A., Fan, A., et al. The llama 3 herd of models. *arXiv preprint arXiv:2407.21783*, 2024.

[17] Gemini, T., Reid, M., Savinov, N., Teplyashin, D., Lepikhin, D., Lillicrap, T., Alayrac, J.-b., Soricut, R., Lazaridou, A., Firat, O., Schrittwieser, J., et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. *arXiv preprint arXiv:2403.05530*, 2024.

[18] Gu, A. and Dao, T. Mamba: Linear-time sequence modeling with selective state spaces. *arXiv preprint arXiv:2312.00752*, 2023.

[19] Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., and Steinhardt, J. Measuring massive multitask language understanding. In *International Conference on Learning Representations*, 2021. URL <https://openreview.net/forum?id=d7KBjmI3GmQ>.

[20] Hinton, G., Vinyals, O., and Dean, J. Distilling the knowledge in a neural network, 2015.

[21] Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B., Bamford, C., Chaplot, D. S., Casas, D. d. l., Hanna, E. B., Bressand, F., et al. Mixtral of experts. *arXiv preprint arXiv:2401.04088*, 2024.

[22] Joshi, M., Choi, E., Weld, D., and Zettlemoyer, L. . *arXiv e-prints*, art. arXiv:1705.03551, 2017.

[23] Kaneko, M., Mita, M., Kiyono, S., Suzuki, J., and Inui, K. Encoder-decoder models can benefit from pre-trained masked language models in grammatical error correction. *arXiv preprint arXiv:2005.00987*, 2020.

[24] Kasai, J., Pappas, N., Peng, H., Cross, J., and Smith, N. A. Deep encoder, shallow decoder: Reevaluating non-autoregressive machine translation. *arXiv preprint arXiv:2006.10369*, 2020.

[25] Kocmi, T., Avramidis, E., Bawden, R., Bojar, O., Dvorkovich, A., Federmann, C., Fishel, M., Freitag, M., Gowda, T., Grundkiewicz, R., Haddow, B., Koehn, P., Marie, B., Monz, C., Morishita, M., Murray, K., Nagata, M., Nakazawa, T., Popel, M., Popović, M., and Shmatova, M. Findings of the 2023 conference on machine translation (WMT23): LLMs are here but not quite there yet. In Koehn, P., Haddow, B., Kocmi, T., and Monz, C. (eds.), *Proceedings of the Eighth Conference on Machine Translation*, pp. 1–42, Singapore, December 2023. Association for Computational Linguistics. . URL <https://aclanthology.org/2023.wmt-1.1/>.

[26] Kwiatkowski, T., Palomaki, J., Redfield, O., Collins, M., Parikh, A., Alberti, C., Epstein, D., Polosukhin, I., Devlin, J., Lee, K., Toutanova, K., Jones, L., Kelcey, M., Chang, M.-W., Dai, A. M., Uszkoreit, J., Le, Q., and Petrov, S. Natural questions: A benchmark for question answering research. *Transactions of the Association for Computational Linguistics*, 7: 452–466, 2019. . URL <https://aclanthology.org/Q19-1026/>.

[27] Lewis, M., Liu, Y., Goyal, N., Ghazvininejad, M., Mohamed, A., Levy, O., Stoyanov, V., and Zettlemoyer, L. : Denoising sequence-to-sequence pre-training for natural language generation, translation, and comprehension. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pp. 7871–7880, Online, July 2020. Association for Computational Linguistics. . URL <https://aclanthology.org/2020.acl-main.703>.

[28] Li, J., Tang, Z., Ding, Y., Wang, P., Guo, P., You, W., Qiao, D., Chen, W., Fu, G., Zhu, Q., et al. Openba: An open-sourced 15b bilingual asymmetric seq2seq model pre-trained from scratch. *arXiv preprint arXiv:2309.10706*, 2023.

[29] Lin, S., Hilton, J., and Evans, O. Truthfulqa: Measuring how models mimic human falsehoods. *arXiv preprint arXiv:2109.07958*, 2021.

[30] Liu, A., Feng, B., Xue, B., Wang, B., Wu, B., Lu, C., Zhao, C., Deng, C., Zhang, C., Ruan, C., et al. Deepseek-v3 technical report. *arXiv preprint arXiv:2412.19437*, 2024.

[31] Liu, Y. and Lapata, M. Text summarization with pretrained encoders. *arXiv preprint arXiv:1908.08345*, 2019.

[32] Liu, Z., Zhao, C., Iandola, F., Lai, C., Tian, Y., Fedorov, I., Xiong, Y., Chang, E., Shi, Y., Krishnamoorthi, R., et al. Mobilellm: Optimizing sub-billion parameter language models for on-device use cases. *arXiv preprint arXiv:2402.14905*, 2024.

[33] Paperno, D., Kruszewski, G., Lazaridou, A., Pham, Q. N., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., and Fernández, R. The lambada dataset: Word prediction requiring a broad discourse context. *arXiv preprint arXiv:1606.06031*, 2016.

[34] Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., and Liu, P. J. Exploring the limits of transfer learning with a unified text-to-text transformer. (1), jan 2020. ISSN 1532-4435.

[35] Rein, D., Hou, B. L., Stickland, A. C., Petty, J., Pang, R. Y., Dirani, J., Michael, J., and Bowman, S. R. Gpqa: A graduate-level google-proof q&a benchmark. *arXiv preprint arXiv:2311.12022*, 2023.

[36] Sakaguchi, K., Bras, R. L., Bhagavatula, C., and Choi, Y. Winogrande: An adversarial winograd schema challenge at scale. *Communications of the ACM*, 64 (9): 99–106, 2021.

[37] Sap, M., Rashkin, H., Chen, D., LeBras, R., and Choi, Y. Socialiqa: Commonsense reasoning about social interactions. *arXiv preprint arXiv:1904.09728*, 2019.

[38] Shi, F., Suzgun, M., Freitag, M., Wang, X., Srivats, S., Vosoughi, S., Chung, H. W., Tay, Y., Ruder, S., Zhou, D., et al. Language models are multilingual chain-of-thought reasoners. *arXiv preprint arXiv:2210.03057*, 2022.

[39] Song, K., Tan, X., Qin, T., Lu, J., and Liu, T.-Y. Mass: Masked sequence to sequence pre-training for language generation, 2019.

[40] Suzgun, M., Scales, N., Schärli, N., Gehrmann, S., Tay, Y., Chung, H. W., Chowdhery, A., Le, Q. V., Chi, E. H., Zhou, D., et al. Challenging big-bench tasks and whether chain-of-thought can solve them. *arXiv preprint arXiv:2210.09261*, 2022.

[41] Tay, Y., Dehghani, M., Tran, V. Q., Garcia, X., Wei, J., Wang, X., Chung, H. W., Bahri, D., Schuster, T., Zheng, S., et al. Ul2: Unifying language learning paradigms. In *The Eleventh International Conference on Learning Representations*, 2022.

[42] Team, G., Riviere, M., Pathak, S., Sessa, P. G., Hardin, C., Bhupatiraju, S., Hussenot, L., Mesnard, T., Shahriari, B., Ramé, A., et al. Gemma 2: Improving open language models at a practical size. *arXiv preprint arXiv:2408.00118*, 2024.

[43] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L. u., and Polosukhin, I. Attention is all you need. In Guyon, I., Luxburg, U. V., Bengio, S., Wallach, H., Fergus, R., Vishwanathan, S., and Garnett, R. (eds.), *Advances in Neural Information Processing Systems*, volume 30. Curran Associates, Inc., 2017. URL <https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf>.

[44] Wang, A., Pruksachatkun, Y., Nangia, N., Singh, A., Michael, J., Hill, F., Levy, O., and Bowman, S. Superglue: A stickier benchmark for general-purpose language understanding systems. *Advances in neural information processing systems*, 32, 2019.

[45] Wang, A., Pruksachatkun, Y., Nangia, N., Singh, A., Michael, J., Hill, F., Levy, O., and Bowman, S. R. *SuperGLUE: a stickier benchmark for general-purpose language understanding systems*. Curran Associates Inc., Red Hook, NY, USA, 2019.

[46] Wang, T., Roberts, A., Hesslow, D., Scao, T. L., Chung, H. W., Beltagy, I., Launay, J., and Raffel, C. What language model architecture and pretraining objective works best for zero-shot generalization? In Chaudhuri, K., Jegelka, S., Song, L., Szepesvari, C., Niu, G., and Sabato, S. (eds.), *Proceedings of the 39th International Conference on Machine Learning*, volume 162 of *Proceedings of Machine Learning Research*, pp. 22964–22984. PMLR, 17–23 Jul 2022. URL <https://proceedings.mlr.press/v162/wang22u.html>.

[47] Wang, Y., Ma, X., Zhang, G., Ni, Y., Chandra, A., Guo, S., Ren, W., Arulraj, A., He, X., Jiang, Z., et al. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. *arXiv preprint arXiv:2406.01574*, 2024.

[48] Xue, L., Constant, N., Roberts, A., Kale, M., Al-Rfou, R., Siddhant, A., Barua, A., and Raffel, C. mT5: A massively multilingual pre-trained text-to-text transformer. In Toutanova, K., Rumshisky, A., Zettlemoyer, L., Hakkani-Tur, D., Beltagy, I., Bethard, S., Cotterell, R., Chakraborty, T., and Zhou, Y. (eds.), *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pp. 483–498, Online, June 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.naacl-main.41>.

[49] Xue, L., Barua, A., Constant, N., Al-Rfou, R., Narang, S., Kale, M., Roberts, A., and Raffel, C. yT5: Towards a token-free future with pre-trained byte-to-byte models. *Transactions of the Association for Computational Linguistics*, 10: 291–306, 2022. . URL <https://aclanthology.org/2022.tacl-1.17>.

[50] Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., et al. Qwen2.5 technical report. *arXiv preprint arXiv:2412.15115*, 2024.

[51] Yang, J., Wang, M., Zhou, H., Zhao, C., Zhang, W., Yu, Y., and Li, L. Towards making the most of bert in neural machine translation. In *Proceedings of the AAAI conference on artificial intelligence*, volume 34, pp. 9378–9385, 2020.

[52] Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., and Choi, Y. Hellaswag: Can a machine really finish your sentence? In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 2019.

[53] Zhang, B., Ghorbani, B., Bapna, A., Cheng, Y., Garcia, X., Shen, J., and Firat, O. Examining scaling and transfer of language model architectures for machine translation. In Chaudhuri, K., Jegelka, S., Song, L., Szepesvari, C., Niu, G., and Sabato, S. (eds.), *Proceedings of the 39th International Conference on Machine Learning*, volume 162 of *Proceedings of Machine Learning Research*, pp. 26176–26192. PMLR, 17–23 Jul 2022. URL <https://proceedings.mlr.press/v162/zhang22h.html>.

[54] Zhong, W., Cui, R., Guo, Y., Liang, Y., Lu, S., Wang, Y., Saied, A., Chen, W., and Duan, N. Agieval: A human-centric benchmark for evaluating foundation models. *arXiv preprint arXiv:2304.06364*, 2023.

[55] Zhu, J., Xia, Y., Wu, L., He, D., Qin, T., Zhou, W., Li, H., and Liu, T.-Y. Incorporating bert into neural machine translation. *arXiv preprint arXiv:2002.06823*, 2020.
