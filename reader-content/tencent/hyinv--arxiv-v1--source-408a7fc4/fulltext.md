---
id: tencent:hyinv--arxiv-v1--source-408a7fc4
title: HyInv Technical Report
source_url: https://arxiv.org/abs/2611.11997v1
source_sha256: 408a7fc44324868f3a61c8758fc5dab9e1bdfa7df88e09f2e85fd6e2292c43c3
arxiv_id: 2611.11997
arxiv_version: v1
arxiv_eprint_sha256: 6f4e62b4a9a6f64b31192933be0f7a32a890b3c0530a830b2ab9a7a43eb0a2f2
arxiv_main_tex: HyInv_Technical_Report.tex
---
# HyInv Technical Report

Hyra Team

**Abstract**

Inverse folding designs amino-acid sequences for a given protein backbone, and screening needs many candidates that are both diverse and well folded. We present HyInv, a 1.96-million-parameter backbone-conditioned graph network with an encoder–decoder architecture, trained by Hyra 2.0, the research agent developed by our team: pretrained with random-order autoregressive sequence modeling, followed by structure-reward reinforcement learning. At inference, a grouped draft-and-rewrite sampler that uses separate draft and rewrite temperatures improves refolding TM-score at matched diversity. An optimized implementation with BF16 numerics designs 128 sequences for a 402-residue backbone in 50.6 ms on a single NVIDIA H20 GPU, about 52$\times$ faster than the reference sampler, and an exact FP32 path that returns the reference sequences is 8.7$\times$ faster. Across five benchmark datasets and seven dataset–predictor combinations, HyInv reaches a higher average scTM than all ten external baselines at comparable or higher sequence diversity, with large margins over ProteinMPNN and ProteinZero V2. The same default setting supports de novo backbones, pocket-constrained libraries, enzyme redesign with the catalytic site kept, and loop redesign. We have released our code and model at <https://github.com/Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/hyinv>.

![](images/5704be963a90527b2e9bb5c337d7eeff3d8a38d10ac29bc0b8969810f9c87480.webp)

Figure 1: **HyInv designs sequences that fold like the input backbone, and does so fast.** **a,** scTM against design speed on CATH4.3 test (ESMFold2) for HyInv and ten published baselines; speed is the time to design 128 sequences for a 402-residue backbone on one NVIDIA H20 (logarithmic axis). scTM is measured on sequences from the reference sampler, which the exact FP32 path (open circle) reproduces; the BF16 path (filled) is faster still (Section 4). **b,** The same default setting applied to four single-chain design tasks (ribbons: designs in blue, input backbones in gray; the highest-scTM designs sare shown; pocket: the backbone shown, mean pass rate over twelve backbones, 43%). **c,** Separate draft and rewrite temperatures give a higher scTM than plain sampling at equal diversity (development panel; star: HyInv). **d,** Cumulative inference optimizations reduce the time for 128 designs from 2.6 s to about 51 ms.

# 1 Introduction

Inverse folding designs amino-acid sequences that fold into a given backbone, and it underlies scaffold design, enzyme engineering and the construction of sequence libraries for screening. Screening needs many diverse candidates rather than one best sequence, so a model is useful in proportion to the diversity it offers at a given structural quality. ProteinMPNN made inverse folding routine \[3\], language-model-assisted and parallel decoders extended it \[7, 6, 16, 12\], and ProteinZero showed the value of reinforcement learning (RL) against a structure predictor \[13\]. The structural consistency of designed sequences can be evaluated using scTM, the TM-score \[14\] between their predicted structures and the input backbones. We use ESMFold2 \[5\] as the primary structure predictor. Evaluation at a single sampling temperature can obscure the trade-off between structural consistency and sequence diversity, so we compare models at comparable diversity.

We present HyInv, a 1.96-million-parameter message-passing graph network \[8, 3\] with an encoder–decoder architecture, trained by Hyra 2.0, the research agent developed by our team, in two stages: pretraining by maximizing sequence likelihood under a random residue decoding order on natural and predicted structures, and subsequent RL \[10\] primarily rewarded by predicted structural self-consistency on a pool of 50,000 backbones filtered against the benchmark datasets with a homology mask. At inference time, we introduce a draft-and-rewrite sampler that generates an initial sequence at a higher temperature and then refines it through groupwise resampling at a lower temperature, leading to a higher scTM while preserving diversity. An optimized implementation makes sampling fast enough to screen libraries in seconds.

Figure 1 summarizes the results. Averaged over the benchmark panels and structure predictors, HyInv has a higher scTM than each of the ten external baselines, at comparable or higher sequence diversity; the average margin is $+0.013$ over ProteinMPNN and $+0.008$ over ProteinZero V2 (Figure 1a, Section 5). Separate draft and rewrite temperatures raise scTM at equal diversity (Figure 1c). An optimized implementation designs 128 sequences for a 402-residue backbone in 50.6 ms, 52.1$\times$ faster than the reference sampler (Figure 1d), and the same default setting serves four single-chain design tasks (Figure 1b).

Our contributions are:

- **A compact inverse-folding model with structure-based RL.** We train a 1.96-million-parameter graph network using random-order autoregressive pretraining and structure-reward RL (Section 2).

- **Test-time scaling via draft-and-rewrite decoding.** We develop a two-temperature sampler that separates initial sequence construction from groupwise revision, which gives a higher scTM at equal diversity (Section 3).

- **Inference optimization.** We implement batched inference across sequences that enables 52$\times$ faster sampling with BF16 numerics (Section 4).

- **Comprehensive benchmark evaluation and computational design case studies.** We report a five-panel comparative evaluation in which HyInv achieves the highest scTM at a comparable or higher diversity relative to ten baselines, and study four applications spanning practical tasks (Sections 5–6).

# 2 HyInv

HyInv is a small graph network that maps a backbone to sequences, trained first by supervision on natural structures and then by reinforcement learning against a structure predictor (Figure 2).

## 2.1 Architecture

HyInv follows the message-passing encoder–decoder of ProteinMPNN \[3, 8\] and has 1,957,573 parameters. The input is the N, C$\alpha$, C and O coordinates of $L$ residues. Each residue is connected to its 48 nearest neighbors, and edges carry rotation- and translation-invariant distance features. The encoder has 4 layers of width 128 and runs once per backbone; the decoder has 3 layers of the same width. At inference the model needs neither a protein language model, a structure predictor nor an alignment.

The decoder takes a partially masked sequence as input and predicts amino acid distributions at masked positions, conditioned on the backbone and the observed sequence context. During sampling, the observed context consists of fixed or previously sampled amino acid identities supplied to the decoder at the current step. With a random order this is an ordinary autoregressive model, which is the objective of both training stages, and any partially masked sequence is a legal input, which is what the sampler of Section 3 uses. Fixed residues retain their specified amino acid identities and remain unmasked throughout sampling.

![](images/b6c03e3ab852b90d.webp)

Figure 2: **Framework of HyInv.** **a,** The graph model: backbone features, an encoder that runs once per backbone, and a decoder that predicts amino acid distributions at masked positions using the observed sequence context. **b,** Structure-reward RL: sample candidates for a backbone, fold them with ESMFold2, score them against the input backbone with TM-align, and update the policy with a leave-one-out advantage and a KL penalty to the supervised checkpoint.

## 2.2 Supervised stage

The network is trained from scratch on 627,945 sequences with structures, 76,787 experimental and 551,158 predicted, to maximize the likelihood of the native sequence under a random residue order, for 85,000 updates. The checkpoint is chosen by validation scTM and serves as the starting point and the fixed reference of the RL stage (Appendix C).

## 2.3 Structure-reward RL

The RL stage rewards sequences whose predicted structure matches the input backbone. For a backbone $\bm{x}$ and a candidate sequence $\bm{a}$ the reward is $$\begin{equation}
r(\bm{x},\bm{a})=0.95\,\mathrm{scTM}(\bm{x},\bm{a})+0.05\,s(\bm{x},\bm{a}),
\end{equation}$$ where scTM comes from ESMFold2 \[5\] and $s\in[0,1]$ is a small stability-proxy term computed with fixed ProteinMPNN weights (Appendix C). Native sequence recovery is not rewarded. Boltz2 and Protenix2 are not part of the reward; they serve as independent predictors in the evaluation (Section 5).

Each update samples 32 candidates for each of 256 backbones from the policy and scores them with ESMFold2. The advantage of a candidate is its reward minus the mean reward of the other candidates of the same backbone \[10\], with a KL penalty to the supervised checkpoint (Appendix C). The 50,000 training backbones were filtered against the benchmark panels with a same-source homology mask. The final checkpoint is update 640; on the development panel and with plain sampling, its scTM at equal diversity is higher than that of the supervised checkpoint by $+0.0133$ (Section 5.4).

# 3 Sampling

HyInv draws designs with a draft-and-rewrite sampler in which the draft and the rewrite use different temperatures, which gives a higher scTM at equal diversity.

## 3.1 Draft and rewrite

Because the decoder of Section 2.1 accepts a partially masked sequence, a sampler specifies which positions to sample and at what temperature. The sampler encodes the backbone once and splits the positions at random into $R=8$ fixed groups $G_0,\dots,G_{R-1}$ of equal size (Figure 3a). In the *draft*, non-fixed positions start masked and round $r$ samples group $G_r$ conditioned on the observed sequence context. In the *rewrite*, round $r$ masks the non-fixed positions in $G_r$, keeps all other positions unmasked, and resamples that group. Generation requires one forward pass through the encoder and 16 forward passes through the decoder (Algorithm 1 in Appendix E).

![](images/aa5f7bd6c7f14f0b.webp)

Figure 3: **Draft-and-rewrite sampling with decoupled temperatures.** **a,** The positions are split into fixed groups (colors); a blind draft samples one group per round at the draft temperature $T_{\mathrm{d}}$, and the rewrite masks and resamples one group per round, with all other positions unmasked, at the rewrite temperature $T_{\mathrm{r}}$. **b,** Schematic of the effect: at equal diversity, decoupled temperatures give a higher scTM than plain sampling; measured curves are in Figure 1c and Section 5.4.

## 3.2 Decoupled temperatures

Sampling at a single temperature trades scTM for diversity. HyInv separates the two roles: the draft is sampled at a warm temperature $T_{\mathrm{d}}$, which sets the overall arrangement of the sequence, and the rewrite resamples each group at a cooler temperature $T_{\mathrm{r}}$, which makes every position consistent with its final context. At equal diversity this gives a higher scTM than plain sampling at one temperature (Figure 1c): $+0.0078$ on CATH4.3 test and $+0.0131$ on RecentPDB, measured on an earlier checkpoint of the same run (Appendix E). The HyInv default is the final checkpoint (update 640) with $T_{\mathrm{d}}=0.6$ and $T_{\mathrm{r}}=0.34$, fixed on the development panel and used for every result in this report.

# 4 Efficient inference

HyInv designs 128 sequences for a 402-residue backbone in 50.6 ms on one NVIDIA H20, 52.1$\times$ faster than the reference implementation of the sampler and 57$\times$ faster than ProteinMPNN (Table 1, Figure 4).

Screening needs many candidates for one backbone, and sampling a design costs one encoder pass and 16 decoder passes (Section 3.1), so the speed is set by how cheaply many candidates share these passes. We reimplemented the sampler without changing the number of passes (Figure 1d). Candidates of one request share a backbone, so the encoder state, the structure terms of the decoder and the first draft round are computed once for all of them. The edge and node updates of every round run in a few fused kernels with BF16 operands with FP32 accumulation, so edge activations never reach memory, and each round is captured in a CUDA graph with its random numbers drawn ahead of time. An exact FP32 variant returns the reference sequences. A library of 10,000 sequences for one backbone takes 2.11 s (4,740 sequences per second).

![](images/ed791251dcdcfaed24ab79f8c7e4e47b3ab13c41c3e44682113882f8cc940829.webp)

Figure 4: **Inference time of HyInv and the baselines.** **a,** Time to design 128 sequences for a 402-residue backbone on one NVIDIA H20 (logarithmic axis); baselines run with their released code at their published temperature. **b,** Latency of one request against the number of candidates.

#### Quality.

All sequences evaluated in Section 5 come from the reference sampler, which the exact FP32 path reproduces sequence by sequence. The BF16 path changes the arithmetic slightly: on the development panel its scTM at the default diversity differs from the reference sampler by $-0.0001$, with diversity within 0.001, measured on an earlier RL checkpoint with the same architecture and kernels (Appendix F).

# 5 Results

## 5.1 Evaluation protocol

#### Panels.

Five test panels: CATH4.3 test (1,882 chains), CATH4.2 test (1,120) \[8\], TS500 (500) and TS50 (50) \[6\], and RecentPDB, 121 chains from experimental structures of recent PDB entries (111 entries, 26,766 residues, lengths 42–978), all standard chains with complete backbones, screened for homology to PDB and CATH entries before 2025. ESMFold2 \[5\] folds every design; RecentPDB is also folded by Boltz2 \[1\] and Protenix2 \[9\], which are not used in training.

#### Metrics.

scTM, the TM-score between the predicted structure of a design and the input backbone, is the primary metric; native sequence recovery and sequence diversity (mean pairwise difference between the designs of a target) are reported beside it (Appendix B).

#### Baselines.

Ten released models, each at its published single-temperature setting: ProteinMPNN and two grouped variants \[3\], ProteinZero V2 with ESM1 and ESM2 weights \[13\], PiFold \[6\], CMLM \[2\], LM-Design 650M \[16\], DPLM-2 3B \[12\] and LigandMPNN \[4\].

#### HyInv.

One setting is used throughout: the final checkpoint (update 640) with draft temperature 0.6 and rewrite temperature 0.34. The checkpoint and temperatures were chosen on the development panel (CATH4.3 validation) and every test panel was evaluated once. All evaluated sequences come from the reference sampler, which the exact FP32 path reproduces; the BF16 path was checked on the development panel (Section 4). Baselines are single published settings, so comparisons are at comparable rather than exactly equal diversity, and a repeated evaluation varies slightly (Appendix A).

## 5.2 Comparison with published baselines

Figure 5 compares scTM. HyInv has the highest scTM in all seven panel–predictor columns, and its average is 0.875, against 0.867 for ProteinZero V2 (ESM2) and 0.863 for ProteinMPNN. The margin is smallest over ProteinZero V2 (ESM2) ($+0.008$) and largest over DPLM-2 3B ($+0.062$). Per panel (Figure 6, Table 2), HyInv is above ProteinMPNN on every panel and comparable to or higher than ProteinZero V2; a star marks a clearly positive difference. These gains come at comparable or higher diversity (0.331 on CATH4.3 test against 0.314 for ProteinMPNN and 0.315 for ProteinZero V2; on RecentPDB HyInv is 0.015 below ProteinZero V2) and with native recovery close to the baselines. Parallel decoders (PiFold, CMLM, LM-Design, DPLM-2) sample at much lower diversity and have the lowest scTM.

![](images/385fe08f15826d12cfc7ba72ad06791797faf2987ac4fe2029cadbade7803d0c.webp)

Figure 5: **scTM of HyInv and ten published baselines.** **a,** Four test panels with ESMFold2. **b,** RecentPDB with ESMFold2, Boltz2 and Protenix2, and the average over the seven columns. Methods are sorted by average scTM and the dashed line marks HyInv. At the right of each panel: scTM of HyInv and its difference to ProteinMPNN and ProteinZero V2; a star marks a clearly positive difference (Appendix A). Native: scTM of the native sequences.

![](images/f2853b5ccc2e2d1e232c6d2e9757d27551f6c86f265335890a8056b44f6f05e7.webp)

Figure 6: **HyInv minus baseline.** **a,** Difference in scTM on the five panels (ESMFold2) and in the average over the seven columns; darker is larger, a star marks a clearly positive difference. **b,** The same difference on RecentPDB under three structure predictors.

## 5.3 Independent structure predictors

ESMFold2 is also the reward predictor of RL, so RecentPDB is folded in addition by Boltz2 and Protenix2, which never enter training. HyInv has the highest scTM under both (Figure 6b; one panel, protocol in Appendix A).

## 5.4 Ablation study

We vary one component of HyInv at a time. *Sampler.* Draft-and-rewrite sampling gives a higher scTM than plain sampling at equal diversity on the development panel and on both held-out panels (Figure 7). *Temperature.* A higher rewrite temperature moves HyInv along its curve toward more diversity and slightly lower scTM; the default sits at development diversity 0.30. *Reinforcement learning.* RL raises scTM at fixed diversity from 0.839 to 0.852 with plain sampling ($+0.0133$, Figure 8a). *Decoding rounds.* All 16 passes give the best scTM at fixed diversity; fewer rounds are faster at lower scTM (Figure 8b). *Numerics.* The exact FP32 path and the BF16 path differ in scTM at fixed diversity by $-0.0001$ on the development panel (Figure 8c).

![](images/0b5f5fb125e33ce3d2b7dd79bf4eb9d0597b2a0d6f09c881b53dc856d0342c99.webp)

Figure 7: **Draft-and-rewrite sampling at equal diversity.** **a,** Development panel, final checkpoint: plain sampling (gray) and draft-and-rewrite (blue), four temperatures each; star: HyInv, open circle: plain sampling at equal diversity. **b, c,** CATH4.3 test and RecentPDB against ProteinMPNN at three temperatures (dashed) and ProteinZero V2; the extra blue point is a higher rewrite temperature.

![](images/7f645b8ed2f4a4aa293db03fcc1ea271b110295ed9d7ace2c91db1e987312579.webp)

Figure 8: **Reinforcement learning, decoding rounds and numerics.** **a,** Development scTM at fixed diversity (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>D</mi><mo>=</mo><mn>0.30</mn></mrow><annotation encoding="application/x-tex">D=0.30</annotation></semantics></math>) against the number of RL candidates, plain sampling; gray: supervised checkpoint, large dot: update 640. **b,** Change in scTM at fixed diversity and latency when the number of draft and rewrite rounds is reduced from the default. **c,** Exact FP32 and BF16 path: latency and change in scTM at fixed diversity.

# 6 Applications

The same HyInv default setting serves four single-chain design tasks without task-specific tuning. All structures shown are ESMFold2 predictions of HyInv designs; protocols and selection rules are in Appendix G.

#### De novo backbones.

On 74 de novo backbones, HyInv yields more designs that are both novel (below 30% identity to known natural sequences) and foldable (scTM of at least 0.9) than ProteinMPNN or ProteinZero V2 at matched diversity, with and without a filter on sequence composition (entropy of at least 3.5 bits, hydrophobic fraction 0.25–0.55, longest homopolymer run at most 6), since low-complexity sequences can be folded to a high scTM (Figure 9): 0.68 unfiltered and 0.38 filtered per backbone, against 0.47 and 0.05 for ProteinMPNN and 0.45 and 0.11 for ProteinZero V2.

![](images/098410aed3d8703195e9d7f44f22f5923fad996923e814c247fa46fe53c014ca.webp)

Figure 9: **De novo backbones.** **a,** HyInv designs (blue ribbons) on the input backbones (gray); the best design of each of four backbones. **b,** Novel and foldable designs per backbone at matched diversity, without (light) and with (dark) the composition filter (entropy <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>≥</mo><mn>3.5</mn></mrow><annotation encoding="application/x-tex">\ge3.5</annotation></semantics></math> bits, hydrophobic fraction 0.25–0.55, homopolymer run <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>≤</mo><mn>6</mn></mrow><annotation encoding="application/x-tex">\le6</annotation></semantics></math>).

#### Pocket-constrained libraries.

With the 15 ligand-contacting residues fixed, HyInv redesigns the rest of a 148-residue binder into diverse sequences that keep the pocket: 373 of 384 designs pass on this backbone, which is shown for display (the mean pass rate over twelve pocket backbones is 43%; Figure 10).

![](images/eca2bb2508eb975e7c1a43e432aebdded64993eb0ed08933f579c4d53b466fda.webp)

Figure 10: **Pocket-constrained sequence library.** **a,** A design with the pocket residues fixed to their native identity (red) next to the ligand of the native structure. **b,** Five passing designs picked by maximum dissimilarity: the pocket is identical, the rest differs.

#### Enzymes with the catalytic site kept.

With the catalytic residues fixed, HyInv redesigns TEM-1 $\beta$-lactamase, subtilisin and PETase and keeps the predicted catalytic geometry at the level of the natural sequence (Figure 11).

![](images/7b527f5a23d513a7d3b2bcf419a1094846eed62fde255e82c64621f0d11d0b13.webp)

Figure 11: **Enzymes with fixed catalytic residues.** **a,** Designs (blue) over the experimental structures (gray), catalytic residues in red. **b,** Catalytic site of the design (blue) and of the experiment (orange). **c,** Median heavy-atom RMSD of the catalytic residues for 128 designs of HyInv and of ProteinMPNN and for the natural sequence. In a and b, the design with the highest scTM of 128. The enzymes are known proteins: the figure shows that the catalytic geometry is kept.

#### Loop redesign.

HyInv redesigns loop windows of 16 to 25 residues in a fixed context, with the window within 0.5 Å to 1.8 Å of the experimental structure (Figure 12).

![](images/0d1bee5366785fb15b76ec2d7f99c8c2b8ea7129a42f4baee91c7c2930034c3a.webp)

Figure 12: **Loop redesign.** The four highest-scTM designs of 128 (colored tubes) for a window with the rest of the structure fixed (gray); RMSD is the C<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>α</mi><annotation encoding="application/x-tex">\alpha</annotation></semantics></math> RMSD of the window to the experimental structure.

# 7 Conclusion

HyInv is a 1.96-million-parameter graph network trained with random-order supervision and structure-reward reinforcement learning, deployed with a draft-and-rewrite sampler whose draft and rewrite temperatures are set separately. On five benchmark panels, one of them under three structure predictors, it reaches a higher average scTM than all ten external baselines at comparable or higher sequence diversity, and an optimized implementation designs 128 sequences for a 402-residue backbone in 50.6 ms. The same default setting supports de novo backbones, pocket-constrained libraries, enzyme redesign and loop redesign. HyInv targets single-chain backbones; designing for multi-chain interfaces and membrane environments is a natural next step.

# Author Information

Haowei Lin, Cai Zhou and Xiangxin Zhou. All authors are affiliated with Tencent Hunyuan.

## References

[1] Saro Passaro, Gabriele Corso, Jeremy Wohlwend, Mateo Reveiz, Stephan Thaler, Vignesh Ram Somnath, Noah Getz, Tally Portnoi, Julien Roy, Hannes Stark, David Kwabi-Addo, Dominique Beaini, Tommi Jaakkola, and Regina Barzilay. : Towards accurate and efficient binding affinity prediction. , 2025.

[2] Marjan Ghazvininejad, Omer Levy, Yinhan Liu, and Luke Zettlemoyer. Mask-predict: Parallel decoding of conditional masked language models. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing*, pages 6112–6121, 2019.

[3] Justas Dauparas, Ivan Anishchenko, Nathaniel Bennett, Hua Bai, Robert J. Ragotte, Lukas F. Milles, Basile I. M. Wicky, Alexis Courbet, Rob J. de Haas, Neville Bethel, Philip J. Y. Leung, Timothy F. Huddy, Samuel Pellock, Doug Tischer, Fred Chan, Brian Koepnick, Hannah Nguyen, Alex Kang, Banumathi Sankaran, Asim K. Bera, Neil P. King, and David Baker. Robust deep learning-based protein sequence design using ProteinMPNN. , 378(6615):49–56, 2022.

[4] Justas Dauparas, Gyu Rie Lee, Robert Pecoraro, Linna An, Ivan Anishchenko, Cameron Glasscock, and David Baker. Atomic context-conditioned protein sequence design using LigandMPNN. , 2023.

[5] Salvatore Candido, Thomas Hayes, Alexander Derry, et al. Language modeling materializes a world model of protein biology. Model and software release, 2026.

[6] Zhangyang Gao, Cheng Tan, Pablo Chacón, and Stan Z. Li. : Toward effective and efficient protein inverse folding. In *International Conference on Learning Representations*, 2023.

[7] Chloe Hsu, Robert Verkuil, Jason Liu, Zeming Lin, Brian Hie, Tom Sercu, Adam Lerer, and Alexander Rives. Learning inverse folding from millions of predicted structures. In *Proceedings of the 39th International Conference on Machine Learning*, volume 162 of *Proceedings of Machine Learning Research*, pages 8946–8970, 2022.

[8] John Ingraham, Vikas K. Garg, Regina Barzilay, and Tommi Jaakkola. Generative models for graph-based protein design. In *Advances in Neural Information Processing Systems*, volume 32, 2019.

[9] Yuxuan Zhang, Chengyue Gong, Jinyuan Sun, Jiaqi Guan, Milong Ren, Song Xue, Hanyu Zhang, Wenzhi Ma, Zhenyu Liu, Xinshi Chen, and Wenzhi Xiao. : Broadening the reach of structure prediction and biomolecular design. , 2026.

[10] Arash Ahmadian, Chris Cremer, Matthias Gallé, Marzieh Fadaee, Julia Kreutzer, Olivier Pietquin, Ahmet Üstün, and Sara Hooker. Back to basics: Revisiting REINFORCE-style optimization for learning from human feedback in LLMs. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 12248–12267, 2024.

[11] Martin Steinegger and Johannes Söding. enables sensitive protein sequence searching for the analysis of massive data sets. , 35:1026–1028, 2017.

[12] Xinyou Wang, Zaixiang Zheng, Fei Ye, Dongyu Xue, Shujian Huang, and Quanquan Gu. : A multimodal diffusion protein language model. In *International Conference on Learning Representations (ICLR)*, 2025. arXiv:2410.13782.

[13] Ziwen Wang, Jiajun Fan, Ruihan Guo, Thao Nguyen, Heng Ji, and Ge Liu. : Self-improving protein generation via online reinforcement learning. arXiv:2506.07459 (first posted June 2025; version 5 revised September 2026), 2025.

[14] Yang Zhang and Jeffrey Skolnick. Scoring function for automated assessment of protein structure template quality. , 57(4):702–710, 2004.

[15] Yang Zhang and Jeffrey Skolnick. : A protein structure alignment algorithm based on the TM-score. , 33(7):2302–2309, 2005.

[16] Zaixiang Zheng, Yifan Deng, Dongyu Xue, Yi Zhou, Fei Ye, and Quanquan Gu. Structure-informed language models are protein designers. In *Proceedings of the 40th International Conference on Machine Learning*, volume 202 of *Proceedings of Machine Learning Research*, pages 42317–42338, 2023.

# A Evaluation protocol and statistics

appendix defines the differences and stars of Section 5 and records how the checkpoint and the sampler setting were fixed.

#### Panels.

Table 3 lists the panels. CATH4.3 validation is the development panel: it fixed the sampler setting and the checkpoint and monitored RL training; each test panel was evaluated once for the final comparison. RecentPDB consists of 121 experimental chains from 111 recent PDB entries (26,766 residues, lengths 42–978), all standard chains with complete backbones and no length truncation, screened for homology to PDB and CATH entries before 2025 and fixed before evaluation, not selected by model performance. A residue is a *valid site* if its N, C$\alpha$, C and O atoms are present and its native residue is a standard amino acid; all scores are computed over valid sites. The resampling unit of the paired intervals is the CATH topology cluster on the two CATH panels and the single chain elsewhere.

| Panel | Chains | Clusters | Structure predictors | Use |
|:---|---:|---:|:---|:---|
| CATH4.3 test | 1,882 | 103 | ESMFold2 | comparison; sampler check |
| CATH4.2 test | 1,120 | 109 | ESMFold2 | comparison |
| TS500 | 500 | 500 | ESMFold2 | comparison |
| TS50 | 50 | 50 | ESMFold2 | comparison |
| RecentPDB | 121 | 121 | ESMFold2, Boltz2, Protenix2 | comparison; sampler check |
| CATH4.3 validation | 1,529 | 91 | ESMFold2 | development |

Table 3: **Evaluation panels.**

#### Folding and seeds.

- ESMFold2 \[5\] runs with its fused backend, 3 recycling loops, 50 diffusion steps and one structure per sequence, in FP32 with TF32 off; the input is the designed sequence with sequence-derived templates only, and native coordinates enter only through TM-align. The accelerated folder of Appendix C serves only the RL reward.

- scTM, recovery and diversity come from the scoring run; pLDDT, scRMSD and lDDT (Appendix B) come from a second fold of the same sequences with the confidence head on, whose scTM agrees with the scoring run to 0.0003 on average over 69 cells. The reported scTM is always the scoring value.

- Fold seeds derive from the chain identifier on the development panel; on the public panels with $K=2$ designs per chain they are the seeds recorded with the baseline samples, so comparisons with baseline sequences share the folding randomness. For $K=4$ they are hashes of a base seed, the chain and the batch chunk.

- Boltz2 \[1\] and Protenix2 \[9\] run on RecentPDB only, with the alignment built from the designed sequence by MMseqs2 \[11\] against UniRef50; these scores partly reflect resemblance to a natural family and serve as a robustness check.

#### Scores.

For a chain with valid-site set $\mathcal V$ and designs $a^{1},\dots,a^{K}$, scTM is the mean TM-align score \[15\] of the predicted against the native C$\alpha$ trace at $\mathcal V$, normalized by $|\mathcal V|$ and clipped at one, and the diversity is $$\begin{equation}
D \;=\; \frac{2}{K(K-1)}\sum_{j<k}\frac{1}{|\mathcal V|}\sum_{i\in\mathcal V}\mathbb 1\!\left[a^{j}_i\neq a^{k}_i\right].
\end{equation}$$ Panel values are macro-averages over chains. Diversity is counted at valid sites for every method: baseline sequences carry X at invalid sites, and counting them as identical would lower their diversity (ProteinMPNN on CATH4.3 test: 0.290 at all sites, 0.314 at valid sites).

#### Paired differences and intervals.

A paired difference is the macro-average of the per-chain scTM difference between HyInv and a baseline. Its 95% interval is the percentile interval of 10,000 resamples of the resampling unit with one resample shared by all rows compared and a fixed seed (20260922). A difference carries a star in the figures and tables when its interval excludes zero; a few starred intervals have a lower end within $0.001$ of zero and are borderline (Tables 6 and 7). Intervals are not adjusted for multiple comparisons. Recovery, diversity, pLDDT, scRMSD and lDDT differences use the same resamples. Tables 6 and 7 give all scores and differences with their intervals.

#### Scores at equal diversity.

A sampler family is evaluated at a grid of rewrite temperatures, giving points of diversity and scTM on the same chains. The scTM at fixed diversity $D$ is the value at $D$ of the least-squares quadratic fit $s=\alpha+\beta d+\gamma d^{2}$, $$\begin{equation}
\mathrm{S}@D \;=\; \alpha+\beta D+\gamma D^{2},
\end{equation}$$ with no extrapolation. The gain of a setting is its $\mathrm{S}@D$ minus that of the unmodified sampler of the same checkpoint on the same panel, with an interval from 1,000 draws in which all points of all curves are recomputed from one cluster resample. The grids are $\{0.3,0.4,0.5,0.7\}$ for the unmodified sampler, $\{0.1,0.2,0.3,0.5\}$ for the decoupled sampler at $T_{\mathrm{d}}=0.6$ and $\{0.3,0.4,0.5,0.7\}$ at $T_{\mathrm{d}}=0.3$; on the held-out panels $D$ is the development value times the ratio of the panel to the development diversity of the unmodified sampler. HyInv has diversity above ProteinMPNN with a clear interval on CATH4.3 test and CATH4.2 test and above ProteinZero V2 (ESM2) on CATH4.3 test and CATH4.2 test, and 0.015 below ProteinZero V2 (ESM2) on RecentPDB; at the slope of the development curve (0.07 scTM per unit of diversity) the largest offset, 0.016, is worth at most 0.0011 scTM, so the comparisons are close to, but not exactly at, equal diversity.

#### Checkpoint and sampler setting.

Both were chosen on the development panel (CATH4.3 validation) alone. The checkpoint is the latest RL snapshot whose development S@0.30 is within 0.002 of the best (update 640); the best-scoring snapshot differs from it by $-0.0004$, below the noise of one evaluation. The default sampler setting (draft 0.6, rewrite 0.34, development diversity 0.30) was read off the development curve before the test panels were generated with this checkpoint. The decoupled draft was then confirmed on held-out panels with new draws (Appendix E); because the draft temperature was chosen on the development panel, the held-out confirmation is the evidence for the sampler gain. Each test panel was evaluated once. The development panel also served to choose the RL learning rate and training configuration.

#### Run-to-run variation.

Two independent generate-and-fold runs of the same policy and sampler on the development panel differ by $-0.0008$ and $+0.0016$, so one evaluation carries noise of about $\pm 0.0015$; refolding identical sequences with other fold seeds moves a panel mean by less than 0.0002. Differences between checkpoints below about $0.003$ are not resolvable.

# B Metric definitions

All quantities are measured on predicted structures and designed sequences; none is an experimental measurement. Panel-level values average the designs of a chain first and then the chains (Appendix A).

TM-score \[14\] of the predicted structure of a design to the native backbone, computed on the C$\alpha$ trace at valid sites, normalized by the native length and clipped at one; higher is better. A failed fold is a gap in the average, not imputed. This is the primary quantity and the RL reward.

Fraction of valid sites at which the design carries the native residue. It is descriptive, not an objective: it has weight zero in the reward and selects no checkpoint, and methods with high recovery tend to have low diversity and lower scTM.

Mean pairwise normalized Hamming distance between the $K$ designs of a chain over valid sites ( of Appendix A). It is a property of the design set and is matched rather than ranked.

The folder’s mean per-residue confidence in its own prediction over valid sites, on a scale from 0 to 100. It comes from the same folder as scTM and is not compared across predictors.

Self-consistency RMSD in Å: RMSD between the C$\alpha$ atoms of the predicted structure of a design and the native backbone at valid sites, after optimal (Kabsch) superposition with the residue correspondence fixed by position; lower is better.

C$\alpha$-only lDDT-style score without superposition: over all C$\alpha$ pairs at distance below $15$ Å in the native structure, the fraction whose distance error is below $0.5$, $1$, $2$ and $4$ Å, averaged over the four thresholds, with the pairs pooled over the whole design; between 0 and 1, higher is better.

For the application tasks (Appendix G): the C$\alpha$ RMSD at the fixed pocket or catalytic residues after one global fit on all valid C$\alpha$ atoms (site RMSD), and the C$\alpha$ RMSD of a redesigned loop or window after fitting the unchanged context (region RMSD); the catalytic-site RMSD uses all heavy atoms of the catalytic residues.

Number of designs per backbone with scTM above the foldability threshold and a sequence identity to the nearest UniRef50 and pretraining-library sequence below the novelty threshold (both stated in Appendix G).

Number of different sequences in a plate of designs that pass the structure criteria of the pocket task, counted after clustering at 50% sequence identity.

# C Model, data and training details

#### Configuration.

The network has 1,957,573 parameters: width 128, 4 encoder and 3 decoder layers, 48 nearest neighbors, random initialization. Table 4 lists the two training stages.

|                | Supervised                  | RL                              |
|:---------------|:----------------------------|:--------------------------------|
| Data           | 627,945 structures          | 50,000 backbones                |
| Objective      | random-order likelihood     | reward, leave-one-out advantage |
| Updates        | 85,000                      | 640 (full run 656)              |
| Batch          | window up to 512            | 256 backbones $\times$ 32       |
| Optimizer      | AdamW, $\beta=$ (0.9, 0.98) | AdamW, $\beta=$ (0.9, 0.95)     |
| Learning rate  | Noam schedule               | $2\times 10^{-5}$ constant      |
| Regularization | label smoothing 0.1         | KL 0.005, then 0.001            |
| Sampling       | –                           | temperature 0.3                 |

Table 4: **Training configuration.**

#### Reward and stability proxy.

scTM is computed with ESMFold2 and TM-align as in Appendix A, normalized by the native valid length and clipped at one. The stability proxy $s$ is the bounded likelihood contrast of ProteinMPNN \[3\] with the weights of the ProteinMPNN baseline: with $\ell_X(a)$ the summed negative log-likelihood of sequence $a$ at the $N$ valid sites given the backbone, $\ell_0(a)$ the same with zeroed coordinates (all four terms sharing one tied random decoding order) and $a^{\star}$ the native sequence, $$\begin{equation}
\Delta(a)=0.593\Big[\big(\ell_X(a)-\ell_0(a)\big)-\big(\ell_X(a^{\star})-\ell_0(a^{\star})\big)\Big],\qquad
s(a)=\tfrac12-\tfrac12\tanh\!\frac{\Delta(a)}{0.593\,N\,0.5}\in(0,1).
\end{equation}$$ The native sequence enters only as the reference of the contrast; recovery has weight zero. The term supplies five percent of the reward and is a model-derived proxy, not a stability measurement.

#### RL objective.

The advantage of a candidate $i$ of a backbone uses all $n=32$ candidates of that backbone \[10\], $$\begin{equation}
A_i=\frac{1}{0.1}\Bigl(r_i-\frac{1}{n-1}\sum_{j\neq i}r_j\Bigr),
\end{equation}$$ which removes most of the dependence on how hard a backbone is, without a learned value network. With $\ell_i=\frac{1}{L_i}\sum_{t}\log\pi_\theta^{T_{\mathrm{RL}}}(a_{i,t}\mid c_{i,t})$ the length-normalized log-likelihood of candidate $i$ along its sampling order, $c_{i,t}=(\bm{x},\bm{a}_{i,<t})$ the sampled context and $L_i$ the number of valid positions, the loss of one backbone, with the advantage of Eq. (5), is $$\begin{equation}
\mathcal L(\theta)=\frac1n\sum_{i=1}^{n}\Bigl[-A_i\,\ell_i+\beta\,\frac{1}{L_i}\sum_{t}\mathrm{KL}\bigl(\pi_\theta^{T_{\mathrm{RL}}}(\cdot\mid c_{i,t})\,\big\Vert\,\pi_{\mathrm{ref}}^{T_{\mathrm{RL}}}(\cdot\mid c_{i,t})\bigr)\Bigr],
\end{equation}$$ where $\pi_{\mathrm{ref}}$ is the fixed supervised checkpoint and $\beta$ is the KL coefficient of Table 4.

#### Optimization and parallel execution.

- Gradients are summed per backbone, reduced in double precision and divided by the cohort size, so the assignment of backbones to GPUs does not change the update; log-probabilities are recomputed in one causal pass given the stored order (largest rollout-to-replay difference: $6.3\times 10^{-5}$).

- Each backbone of an update goes to one whole GPU, assigned longest-processing-time-first on a cost that grows like length to the power $1.9$ (planned imbalance 1.00 to 1.02, observed 1.04 to 1.08).

- The run was restarted from its last checkpoint with a different number of GPUs, keeping its update numbering: 32 GPUs for updates 1 to 320, 72 up to 405, 80 up to 528 and 56 from update 529 on (median 275, 127, 113 and 161 seconds per update, each update with 8,192 candidates); the evaluated checkpoint (update 640) was trained in the phase with 56 GPUs.

- The reward uses an accelerated ESMFold2 (confidence and output heads skipped, diffusion pair-bias terms and alignment features cached; each fold faster by 1.2 to 1.45 times), which is not bit-identical to the evaluation model: on six development chains the largest coordinate difference is 0.53 Å against 0.36 Å between two runs of the original, and a seed-matched test on 78 sequences gives a median absolute scTM difference of $9\times 10^{-5}$. All evaluation numbers use the original recipe.

- Every few updates the trainer scores the development panel under a fixed monitoring protocol (confidence sampler at $T=0.1$, $K=2$; Figure 13a), which is not comparable with the equal-diversity read-outs of Figure 13b.

![](images/96551bedd9b6ce5f5eca2d0bd0445b832dc170fa615b5ce0e47a33de736562c8.webp)

Figure 13: **RL training on the development panel.** **a,** Monitoring scTM during training (confidence sampler, fixed protocol). **b,** Gain in scTM at equal diversity over the supervised checkpoint; the large marker is the evaluated checkpoint (update 640), bars are 95% intervals over clusters.

#### Data and pool.

- The supervised corpus has 627,945 unique sequences. Records need a valid-residue ratio of at least 0.95 and canonical residues only, predicted structures a mean pLDDT of at least 85. Records are grouped into components (30%-identity protein-entity clusters joined by exact chain-sequence links across sources), the base weight of a record is the reciprocal of its component’s size within its source type, and source weights give experimental structures about 70% and predicted structures about 30% of the expected loss mass.

- The RL pool has 50,000 backbones (16,839 experimental, 33,161 predicted; mean length 254, range 48 to 512) under the same quality rules, with at most one predicted record per cascaded 50%-identity MMseqs2 cluster and at most two experimental records per cluster; candidates were drawn with weights that favor harder backbones.

- The pool was filtered against the benchmark panels with a same-source homology mask built from MMseqs2 searches \[11\] of the candidate records against the benchmark sequences: a record is excluded if it is positive under the mask, and records are used only if that search queried them. The supervised corpus was filtered by exact-sequence removal and a homology filter.

- We do not claim zero sequence overlap between the training data and the evaluation panels.

# D Baselines and full results

## D.1 Baseline settings

The ten external baselines are published settings: ProteinMPNN, ProteinMPNN with grouped decoding, the same with a checkpoint trained with less coordinate noise (“low-noise, grouped”), ProteinZero V2 with the ESM1 and the ESM2 variant, PiFold, CMLM, LM-Design 650M, DPLM-2 3B and LigandMPNN. Each has data on all five ESMFold2 panels and on RecentPDB also under Boltz2 and Protenix2, scored with the protocol of Appendix A at the single setting at which it was published, not tuned to the panels. Table 5 lists decoding and temperature. ProteinZero V2 is declared for backbones of up to 100 residues and is run here on the full panels. PiFold, CMLM and LM-Design decode all positions in parallel from one categorical distribution, and DPLM-2 3B decodes by argmax with deterministic unmasking, so its two designs of a chain are almost always the same sequence (diversity 0.000 on CATH4.3 test); LigandMPNN is run on backbone coordinates only.

Some ESMFold2 cells were regenerated for this report with the same weights, temperature and sampler; a regenerated cell is used only where the same procedure reproduces the released score on RecentPDB (difference $0.0001$ to $0.0022$, within 0.003), and for DPLM-2 3B 99% of the sequences are identical to the released ones. The RecentPDB cells under all three predictors are released. Folding seeds follow the released per-chain seeds, so cells are paired with HyInv at the chain level. The ProteinMPNN temperatures other than the published one were generated for this report.

## D.2 All baselines on every panel

Table 6 lists the scTM of every method on every panel and predictor, Table 7 the paired difference between HyInv and each baseline with its interval, and Figures 14 and 15 recovery, diversity, pLDDT, scRMSD and lDDT. Of the 70 comparisons (ten baselines in seven panel–predictor columns), all 70 point estimates favor HyInv and 61 have an interval that excludes zero; the other 9 include zero (ProteinMPNN (TS500, TS50); ProteinMPNN grouped (TS50); ProteinZero V2 (ESM1) (CATH4.3 test, TS500, TS50); ProteinZero V2 (ESM2) (CATH4.3 test, TS50); LigandMPNN (TS50)). PiFold, CMLM, LM-Design and DPLM-2 3B are single points at much lower diversity than HyInv, so their differences are not at matched diversity.

![](images/aa5a4b2cae57344ff888d600504cb0ec26b66e8e8294348ada14e0de0328e82e.webp)

Figure 14: **scTM, recovery and diversity of every method on the five ESMFold2 panels.** Rows are sorted by mean scTM, HyInv first; columns are shaded within each panel (darker is better for scTM; recovery and diversity are shown in gray as properties).

![](images/5c3510b965ee041fe617857dde261c95781f46672c2049135fcca756492c66c5.webp)

Figure 15: **pLDDT, scRMSD and lDDT of every method on the five ESMFold2 panels.** Same layout as Figure 14; darker is better (higher pLDDT and lDDT, lower scRMSD).

## D.3 scTM against diversity

Figure 16 places every method in the scTM–diversity plane of each panel. ProteinMPNN is the only baseline with a temperature sweep (three temperatures; two were generated for this report). Reading the quadratic fit through its three points at the HyInv diversity, HyInv is above the ProteinMPNN curve by $+0.0146$ $[+0.0058, +0.0242]$ on CATH4.3 test and $+0.0187$ $[+0.0078, +0.0302]$ on RecentPDB (95% intervals over clusters).

![](images/5c650a87bdc7a7a7bdfeb5a983c12e737462ba18947564e76e9e8a706705a1b1.webp)

Figure 16: **scTM against diversity on every panel.** Gray: published baselines (darker: ProteinMPNN and ProteinZero V2); dashed: ProteinMPNN at three temperatures; star: HyInv.

# E Sampler details

Algorithm 1: **Draft-and-rewrite sampling with fixed groups.** The draft temperature $T_{\mathrm{d}}$ and the rewrite temperature $T_{\mathrm{r}}$ are independent; $T_{\mathrm{d}}\to0$ replaces the draft by the argmax. Top-$p$ and min-$p$ optionally truncate each softmax.

    Input: backbone $\bm{x}$ with $L$ positions, model, seed $s$, groups $R$, temperatures $T_{\mathrm{d}}$, $T_{\mathrm{r}}$
    $c \leftarrow$ Encode($\bm{x}$)                                     # once per backbone
    $\sigma \leftarrow$ RandomPermutation(hash($s$, id($\bm{x}$)), $L$)       # independent of structure and weights
    $G_r \leftarrow \{\sigma_k : \lfloor kR/L \rfloor = r\}$, $r = 0,\dots,R-1$  # equal-size groups
    $a \leftarrow$ (MASK, ..., MASK)
    for $r = 0,\dots,R-1$:                                   # blind draft
        $u \leftarrow$ Decode($c$, $a$)
        for $i \in G_r$: $a_i \sim \mathrm{softmax}(u_i/T_{\mathrm{d}})$
    for $r = 0,\dots,R-1$:                                   # rewrite
        $\tilde a \leftarrow a$ with $\tilde a_i =$ MASK for $i \in G_r$
        $u \leftarrow$ Decode($c$, $\tilde a$)
        for $i \in G_r$: $a_i \sim \mathrm{softmax}(u_i/T_{\mathrm{r}})$
    return $a$

#### Procedure and groups.

Algorithm 1 gives the procedure for one backbone. The encoder runs once; the decoder runs on all $L$ sites in each of the $2R=16$ passes, although only the sites of one group need new logits in a pass. Without fixed residues, the draft starts from the all-masked state, so no sequence information enters before the first token is drawn. A generator seeded by a SHA-256 hash of the seed and the chain identifier draws a uniformly random permutation of the sites, and the $k$-th site of the permutation receives group $\lfloor kR/L\rfloor$: groups are equal in size up to one site, independent of structure, sequence and weights, and unchanged by padding or batching; draft round $r$ and rewrite round $r$ use the same group. The decoder accepts a partially masked state: each masked position is predicted using the backbone and the observed amino acid identities as sequence context. For fixed groups the log-probability of a trajectory is the sum of the per-site conditionals of the draft and the rewrite rounds, $\log P(\tau)=\sum_{r}\sum_{i\in G_r}\big(\log p^{\mathrm d}_r(a^{\mathrm d}_i)+\log p^{\mathrm r}_r(a_i)\big)$, because the schedule does not depend on sampled tokens. RL does not use this sampler: its rollouts are serial and its replay is one causal pass (Appendix C).

#### Random streams, truncation and fixed residues.

Tokens are drawn by multinomial draws from the tempered distribution, with a separate stream for the draft; the seed of draw $k$ hashes the base seed, the chain keys of the batch and $k$, so exact sequences are reproducible for a fixed batch layout and the distribution is unaffected. With $p=\operatorname{softmax}(z/T)$, min-p keeps tokens with $p\ge m\,p_{\max}$ and top-p the smallest set of most probable tokens with mass at least $q$ (the top token is always kept; both masks are computed on the same unrenormalized $p$ and intersected); truncation applies at every sampled stage, and the evaluated values are $q=0.9$ and $m=0.1$. Pinned residues are handled by a wrapper around the network: it keeps their amino acid identities unmasked from the first draft round and redraws those same identities at every stage by replacing their logits with a one-hot distribution; pinned sites remain members of their groups. A second sampler, used only to monitor RL on the development panel, commits the highest-probability proposals over eight steps; its diversity is lower than that of the rewrite sampler at the same nominal temperature (0.184 against 0.335 at $T=0.5$, supervised checkpoint), so temperatures of the two samplers are never compared.

#### Confirmation of the decoupled draft.

Table 8 gives the gain over the unmodified sampler of the same checkpoint at equal diversity. The settings were chosen on the development panel (Appendix A) and confirmed on CATH4.3 test and RecentPDB with new draws and fold seeds, on the checkpoint at update 288. The gain of the decoupled draft at $T_{\mathrm{d}}=0.6$ is positive on all three panels with an interval that excludes zero (RecentPDB is the smallest panel and has the widest interval), and larger than that of top-$p$ or min-$p$ truncation. With the unmodified sampler at the same development diversity, the final checkpoint differs from ProteinMPNN by $+0.0082$ on CATH4.3 test and from ProteinZero V2 (ESM2) by $+0.0016$ on CATH4.3 test and $-0.0034$ on RecentPDB (point estimates), so both the RL-trained checkpoint and the sampler contribute to the differences of Section 5.

# F Efficiency details

#### Timing protocol.

All latencies were measured on one NVIDIA H20 of a node on which nothing else ran (PyTorch 2.7.1, CUDA 12.9, TF32 for matrix products off unless stated). The timed region starts at host arrays and ends at the sampled tokens on the device: it contains the upload, the backbone batch, the encoder and structure terms and all 16 decoder passes of every candidate batch, but not model loading, graph capture or kernel compilation (first call 67.7 ms to 834 ms per shape bucket). Every call draws fresh seeds and nothing is cached across calls. A cell is the median of 11 repeats (headline cells), 7 (sweeps) or 3 (slow systems of the library cells) after 3 warm-up calls; the interquartile range is below 1% of the median in every ladder row, and repeating the headline cells in five fresh processes moves the median by at most 0.5%. All systems design 128 candidates per request with a maximum candidate batch of 32; ProteinMPNN and ProteinZero V2 use their published temperature, to which their cost is nearly insensitive. Timing used a rewrite temperature of 0.23 and the weights of the supervised stage, which have the same architecture and tensor shapes as the final checkpoint; the cost of the sampler does not depend on the values of the weights, supported by near-equal numerical differences of the BF16 path on the two sets (mean divergence $4.2\times 10^{-5}$ against $5.2\times 10^{-5}$). The equivalence tests and the quality read-out used the RL checkpoint at update 288 and were not repeated at update 640; all benchmark sequences of Section 5 come from the reference sampler.

#### The two numerical paths.

The *BF16 path* (HyInv in the main text) computes the edge messages and the node update with BF16 operands and FP32 accumulation, uses the hardware tanh form of GELU and keeps FP32 inputs and outputs; it is a numerical variant of the reference sampler. Against the reference on 200 development backbones the largest absolute logit difference is 0.069, the mean Kullback–Leibler divergence per sampled position $5.2\times 10^{-5}$ (99th percentile $7.5\times 10^{-4}$) and the argmax agrees at 99.73% of the positions; with the same seeds 49.4% of the sequences are identical to the reference and 98.7% of the positions agree, so its effect on quality is measured on the distribution of designs (below). The *exact FP32 path* computes its matrix products with a three-pass TF32 emulation of FP32 and neither BF16 operands nor the tanh form of GELU. Its sequences equal those of the reference for the same seeds (1,600 of 1,600 eager, 400 of 400 with graph capture and 352 of 352 in padded multi-target batches, including fixed positions, missing atoms, short chains and a synthetic two-chain input), and graph replay equals eager execution bit for bit; only this path is called identical.

#### Optimizations.

Figure 17 adds the eleven items one at a time; later items depend on earlier ones, so removing one item at a time from the final configuration is the better estimate of its contribution. Five groups of items carry most of the gain. *Shared work:* all candidates of a request share one backbone, so the encoder, the structure terms and the first draft round (with all non-fixed sequence positions initially masked) are computed once, and the last decoder layer and output head run at the sampled positions only. *Restrict draft updates to context and active positions, and apply one linear map after the neighbor sum:* the node subset includes positions with observed amino acid identities and those sampled in the current round; removing the node subset, the shared round or the late map slows the exact path by 1.16$\times$, 1.01$\times$ and 1.24$\times$ on the 402-residue request. *Fused edge kernel:* gather, GELU, the second edge product and the neighbor sum form one Triton kernel, so edge activations are never written out; its gain comes with BF16 operands. *Pre-drawn noise and CUDA graphs:* each round is captured in one graph per shape bucket, which matters most for short backbones (this item also enables TF32 for the remaining linear layers). *Fewer launches and numerics:* six kernel launches per round, tanh GELU (erf everywhere makes the request 1.68$\times$ slower) and a folded token term (removal costs 1.27$\times$). The last rung of the ladder (50.7 ms) and the headline latency (50.6 ms) are two separately timed runs of the same configuration.

![](images/4a3b35352f36f9f4a711d1f6e4e64f293394039adc94d89728a1a565c90603b0.webp)

Figure 17: **All eleven optimization steps.** Latency of 128 designs for the 402-residue backbone after each cumulative step; light blue: exact FP32 path (identical sequences), blue: BF16 numerics. The draft node subset includes positions with observed amino acid identities and positions sampled in the current round. Two steps are not faster than their predecessors and are kept for completeness.

#### Baseline timings.

The baselines of Figure 4a run with their released implementations (FP32 without graph capture or compilation; DPLM-2 3B in BF16 autocast), each at its published setting. Where the released adapter handles one structure per call, 128 designs are 128 calls, so a batched re-implementation would be faster; because DPLM-2 3B decodes by argmax, every call returns the same sequence, and its time is that of producing 128 designs scaled from eight timed calls. The speed-ups in the main text are against these implementations, not against the best achievable speed of the baseline models.

#### Library scale and memory.

A library of 10,000 sequences for one backbone of 250 residues takes 2.11 s on one GPU (4,740 sequences per second; reference sampler 129.1 s, ProteinMPNN 142.0 s), 0.253 s on eight GPUs (one process per GPU on disjoint parts of the library within one node, 39,527 sequences per second, 7.7 times the single-GPU rate at the same batch size) and a single-GPU rate of 5,430 sequences per second at candidate batch 128. For 128 candidates at 402 residues and a batch of 32 the peak memory allocated by tensors is 811 MiB for HyInv (BF16), 4,323 MiB for the reference sampler and 3,164 MiB for ProteinMPNN.

#### Quality of the BF16 path.

Its quality is judged on the distribution of designs, not on single sequences: the quantity is the S@D of the development read-out (scTM at diversity 0.30 from a quadratic fit through four rewrite temperatures, ESMFold2, 2 designs per chain, draft temperature 0.6) on the RL checkpoint at update 288, and Table 9 gives the difference (BF16 path minus reference sampler), paired by chain, on the whole development panel of 1,529 chains and on the three disjoint subsets it consists of. On the whole panel the difference is $-0.0001$ with interval $[-0.0009, +0.0016]$, whose lower end is above the margin of $-$0.002 fixed for this check. Subsets of about five hundred chains cannot resolve a difference of that size (interval half-widths of two to three thousandths, point estimates on both sides of zero: $-0.0008$, $+0.0005$, $+0.0001$). Per rewrite temperature the scTM difference has mixed signs without a trend, and the diversity of the two samplers agrees to within 0.001. The check covers the development panel, ESMFold2, 2 designs and rewrite temperatures up to 0.5; test panels, the independent predictors and other checkpoints are not covered by it. Shorter schedules cost more quality than they save time: the S@D of six schedules with fewer rounds (6+8, 4+8, 8+6, 8+4, 6+6 and 4+4 draft and rewrite rounds) is lower than that of the 16-pass default by 0.0028 to 0.0074, so the default of 8 draft and 8 rewrite rounds was kept.

# G Application protocols

The applications of Section 6 use the HyInv default setting (the final checkpoint at update 640, draft temperature 0.6, rewrite temperature 0.34) without task-specific tuning. They report predicted-structure agreement, local geometry, sequence statistics, diversity and novelty; none is an experimental measurement. Panel rules, thresholds and endpoints were fixed before designs were generated, and panels were chosen from native sequences and structures only.

#### De novo backbones.

74 de novo backbones in 58 clusters of 30% sequence identity, none with a hit that passes the homology rule below, with 4 designs per backbone; the control is a set of 193 length-matched native chains. A design is *foldable* if its ESMFold2 scTM is at least 0.9 and *novel* if its sequence identity to the nearest UniRef50 sequence and to the nearest sequence of the pretraining library is below 0.3; the yield is the number of novel-and-foldable designs per backbone. Both readings are reported, fixed before designs were generated: the yield of all designs, and the yield of designs that pass a composition filter (sequence entropy at least 3.5 bits, hydrophobic fraction (AVILMFWY) between 0.25 and 0.55, longest homopolymer run at most 6), which excludes low-complexity sequences that a structure predictor can fold to a high scTM. The filter lowers the yield of ProteinMPNN and ProteinZero V2 more than that of HyInv; the unfiltered yield of ProteinMPNN is 0.47 to 0.53 over its three lowest temperatures, which span the diversity of HyInv, and HyInv is above both baselines in both readings. HyInv is compared with ProteinMPNN and ProteinZero V2 over their temperature grids, interpolating each curve at the HyInv diversity without extrapolating by more than 0.05; the resampling unit is the cluster of 30% identity.

#### Pocket-constrained libraries.

12 ligand-pocket backbones: ten chosen by rule (length range, complete backbone atoms, a non-solvent ligand with at least eight residues within 4 Å, no hit that passes the homology rule), in hash order, and two single cases chosen earlier. Residues within 4 Å of the ligand keep their native identity (the pinned-position wrapper of the sampler for HyInv, a mask on the free positions for the baselines, so retention is a check of the code and not a result), and 384 designs are made per backbone and cell. A design passes if its scTM is at least 0.90 and its site C$\alpha$ RMSD at most 1.0 Å; the endpoint is the number of different sequences, after clustering at 50% identity, among the passing designs of a plate of 96 or 384 designs (200 random plates per cell), against ProteinMPNN at the temperature whose diversity at the free positions is closest to that of HyInv. Controls are the native refold, a random substitution with the same number of mutations and HyInv with nothing pinned.

#### Loop and window redesign and named enzymes.

One loop (the longest coil run) or one window of 30% of the chain is redesigned with the rest of the sequence fixed, on 8 backbones chosen by rule and on 4 named enzymes (TEM-1 $\beta$-lactamase, subtilisin, lysozyme, PETase) whose catalytic residues are fixed too; 128 designs per backbone and region, 24,672 in total. A design succeeds if its whole-chain scTM is at least 0.9 and the C$\alpha$ RMSD of the redesigned region after fitting the unchanged context is at most 1.5 Å; the catalytic-site RMSD is the heavy-atom RMSD of the pinned catalytic residues after the same fit. The success rate is read only where the native refold meets the criterion on a majority of backbones. Comparators are ProteinMPNN at the temperature matched to the diversity of the redesigned region, ProteinZero V2 and the native refold. The named enzymes are homologous to the training data and chosen for display: they illustrate the preservation of a fixed geometry, not the design of new enzymes. Figure 11 reports the catalytic-site RMSD of three of them (TEM-1 $\beta$-lactamase, subtilisin and PETase).

#### Homology of the panels.

The native chain of each panel backbone was searched against the pretraining library and the benchmark reference set (MMseqs2); a hit counts if its identity is at least 0.3 and it covers at least 0.8 of the query or of the target. This is a coverage rule: hits that cover less of the chain remain, so a backbone passing the rule is homology-filtered at these thresholds, which is weaker than having no similar fragment in the library (Table 10). Strict backbones have no passing hit, relaxed backbones relax one criterion of the strict rule (fixed before any design), and the named enzymes are a fixed list; the table documents the panel rule only.

#### Predictors, comparators and statistics.

Monomers are folded with ESMFold2 in the recipe of Appendix A with one fold seed shared by all generators for the same backbone and chunk, so that generators are paired; ESMFold2 is also the reward predictor, so a subset of cells is folded with Boltz2 and Protenix2 as well. Comparators are ProteinMPNN and ProteinZero V2 only (the latter is declared for chains of up to 100 residues, which is stated where it is used on longer chains). The temperature of the diversity-matched baseline is chosen from sequences alone, before any fold is read, as the grid value whose mean pairwise Hamming distance over the designed positions is closest to that of the HyInv default; where HyInv has lower diversity than the lowest baseline temperature the match is as close as the grid allows. Differences are paired by backbone, averaged over designs first, with 95% percentile intervals from 10,000 resamples (with four to twelve backbones the intervals are wide). Intervals are not adjusted for multiple comparisons.

# H Release and reproducibility

#### Release.

We will release the HyInv model weights and inference code at <https://github.com/Tencent-Hunyuan/hyra-results/tree/main>.

#### Reproducibility.

Every number, table and figure in this report is generated by scripts from result files. Sampling is random, so a rerun with other seeds changes individual designs within the reported intervals.
