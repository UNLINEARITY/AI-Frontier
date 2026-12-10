---
id: nvidia:large-language-continuous-diffusion-models
title: Large Language Continuous Diffusion Models
source_url: https://arxiv.org/abs/2610.02665v2
source_sha256: 7a0fcb2398d5ea8a9b50a040ed11d4177023b4edc540116774c708cb5e0cd326
arxiv_id: 2610.02665
arxiv_version: v2
arxiv_eprint_sha256: ceb0f70248605d3cd3275d2d23810c5b8e13e84a9a57b78607b99df118a6be6d
arxiv_main_tex: arxiv.tex
---
# Large Language Continuous Diffusion Models

**Zhihan Yang**$^{*,\dagger,1,2}$ **Wei Guo**$^{*,\dagger,1,3}$ **Jean-Marie Lemercier**$^{*,1}$ **Simon Welker**$^{*,1}$ **Mohammad Mahdi Kamani**$^{*,1}$ **Yonggan Fu**$^1$ **Sajad Norouzi**$^1$ **Julius Berner**$^1$ **Tomas Geffner**$^1$ **Karsten Kreis**$^1$ **Yongxin Chen**$^3$ **Molei Tao**$^3$ **John Thickstun**$^2$ **Pavlo Molchanov**$^1$ **Ante Jukić**$^1$ **Arash Vahdat**$^{\star,1}$ **Morteza Mardani**$^{\star,1}$\
$^1$NVIDIA $^2$Cornell University $^3$Georgia Institute of Technology $^{\dagger}$Work done during internship at NVIDIA.\
$^{*}$Core contributors, equal contribution. $^\star$Equal supervision. Correspondence to: [`mmardani@nvidia.com`](mailto:mmardani@nvidia.com)

**Abstract**

Despite the success of discrete diffusion language models (dLMs) for fast parallel decoding, their non-smooth, high-dimensional space hinders trajectory steering for reasoning and inference acceleration. To overcome this, we present *Nemotron-Labs-Sigma*, the first family of large-scale (3B/8B) continuous dLMs built on steerable, low-dimensional ODE/SDE latent trajectories. Trained blockwise via likelihood optimization, *Nemotron-Labs-Sigma* jointly denoises Gaussian-corrupted token embeddings while learning an optimal embedding geometry, and leverages pretrained autoregressive (AR) weights for warm-starting. At inference, we identify classifier-free guidance and score temperature as essential for high-fidelity reasoning and coding. Against state-of-the-art discrete counterparts (masked dLMs and AR baselines), *Nemotron-Labs-Sigma* outperforms them on standard benchmarks after pretraining (e.g., GSM8K, Minerva, HumanEval, MBPP) and on challenging reasoning tasks after supervised fine-tuning (e.g., MATH-500, AIME), with the largest consistent gains on coding. Beyond accuracy, we exploit two structural properties unique to continuous dLMs. First, smooth trajectories degrade gracefully at low NFEs and enable efficient few-step distillation: distribution matching proves strongest among the methods we study, giving roughly $8\times$ acceleration on math and $4\times$ on coding ($8$ and $4$ tokens per forward pass) with negligible accuracy loss and preserved diversity. In addition, the one-step speculative decoding on the (pre-SFT) distilled 8B model yields a further $\sim\! 3.5\times$ throughput gain over the AR counterpart (on GB200), outperforming masked dLM baselines. Second, embedding-space steering controls the quality–diversity trade-off, yielding strong pass@$k$ that keeps improving as $k$ grows. Together, these results establish continuous dLMs as a promising paradigm for efficient language generation. Model family weights are publicly available at [ *Nemotron-Labs-Sigma*](https://huggingface.co/collections/nvidia/nemotron-labs-sigma).

.tocmain

# 1 Introduction

While diffusion language models (dLMs) enable fast parallel decoding compared to autoregressive (AR) baselines \[43, 74, 29, 89, 26\], dominant discrete dLMs operate in high-dimensional, categorical state spaces (e.g., vocabulary size $V\ge100\text{k}$) that suffer under limited step budgets and impede trajectory control for complex reasoning and coding tasks. Continuous diffusion offers a principled way to overcome these structural limitations through smooth latent geometries that natively support structured editing \[56\], flexible ODE trajectory steering \[86, 55, 87\], and efficient few-step distillation \[68, 73\].

Recently, there has been growing interest in continuous diffusion and flow matching for text generation \[30, 25, 18, 38, 46, 31, 50, 80\]; see Sec. A for a review. However, existing methods remain limited in scale ($<2\text{B}$ parameters) or focus on *unconditional* generation, lacking evaluations on complex reasoning tasks. Whether continuous dLMs scale to complex conditional reasoning remains open. This is a non-trivial hurdle because continuous models update block embeddings globally, in contrast to the factorized categorical denoising of discrete dLMs that leads to semi-autoregressive token commitment per block.

To overcome these limitations, we present *Nemotron-Labs-Sigma*(3B/8B): **s**cal**i**ng up **G**aussian diffusion **m**odels for l**a**nguage. For brevity, we refer to the model family simply as *Sigma* throughout the remainder of the paper. We propose a family of continuous dLMs operating over a 16-dimensional embedding space trained blockwise via likelihood optimization. Within each block, the model learns to jointly denoise Gaussian-corrupted token embeddings and to structure an optimal embedding geometry. To scale training, we warm-start the model from existing pretrained AR weights. For inference, we explore diffusion trajectory sampling, identifying embedding-space Classifier-Free Guidance (CFG) and Score Temperature (ST) as crucial ingredients for high-fidelity reasoning and coding.

![](images/90e6351e56df2cce62b1da2113783273fa63ba2ccb0b323b65e7e0e08f95cff8.webp)

Figure 1: **Left: Inference pipeline.** *Sigma* generates text blockwise via iterative diffusion denoising over 16D continuous latents (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒛</mi><mi>t</mi></msub><annotation encoding="application/x-tex">\mathbf{z}_t</annotation></semantics></math>) conditioned on a KV-cached prefix (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝒄</mi><annotation encoding="application/x-tex">\mathbf{c}</annotation></semantics></math>), followed by categorical readout. Predicted vocabulary probabilities <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="bold-italic">𝒙</mi><mi>θ</mi></msub><mo stretchy="false" form="prefix">(</mo><msub><mi mathvariant="bold-italic">𝒛</mi><mi>t</mi></msub><mo>,</mo><mi>t</mi><mo>;</mo><mi mathvariant="bold-italic">𝒄</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\mathbf{x}_\theta(\mathbf{z}_t,t;\mathbf{c})</annotation></semantics></math> map to mean predictions <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="bold-italic">𝒆</mi><mi>θ</mi></msub><mo stretchy="false" form="prefix">(</mo><msub><mi mathvariant="bold-italic">𝒛</mi><mi>t</mi></msub><mo>,</mo><mi>t</mi><mo>;</mo><mi mathvariant="bold-italic">𝒄</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\mathbf{e}_\theta(\mathbf{z}_t,t;\mathbf{c})</annotation></semantics></math> in 16D space via categorical reparameterization. Clean embeddings (dots) lie on the 16D unit sphere, while <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒆</mi><mi>θ</mi></msub><annotation encoding="application/x-tex">\mathbf{e}_\theta</annotation></semantics></math> lies on or within it. **Middle: Smooth trajectory enables low-NFE reasoning.** GSM8K accuracy vs. NFEs using DDIM sampler for *Sigma*(-*unreg*)-8B, and sampler Eq. 17 for *Sigma*-*distill*-8B. **Right: Scaling inference-time compute.** pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> vs. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> on MBPP (solid curves: fixed config across <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>; thin curves: alternative tested configs).

Our key contributions are summarized as follows:

- **First Large-Scale Continuous dLM:** We present *Nemotron-Labs-Sigma*(3B/8B), efficiently trained by warm-starting from pretrained AR weights, and optimizing a regularized continuous diffusion ELBO.

- **Competitive Math & Coding:** Across six base and ten instruct benchmarks, *Sigma* outperforms state-of-the-art discrete dLMs/ARs on reasoning and coding.

- **Inference Steering (CFG & ST):** By elucidating the inference design space, we show that embedding-space CFG and ST effectively govern the quality-diversity trade-off with minimal latency overhead via single-pass block-causal attention packing.

- **Distillation:** We study trajectory- and distribution-matching distillation (DMD) methods and find that phased DMD delivers the strongest acceleration, speeding up inference by $8\times$ for math and $4\times$ for coding, reaching the equivalent of 8 and 4 tokens per forward (TPFs), respectively.

- **Speculative Decoding:** We apply speculative decoding to both distilled and non-distilled *Sigma* variants, and find that combining distillation with one-step speculative decoding is highly effective, yielding a $\sim\!3\times$ throughput improvement over AR on an NVIDIA GB200 GPU.

# 2 Background

#### Notation.

Let ${\mathbf x}$ be a sequence of length $L$ over a vocabulary $\mathcal{V}$ of size $V$. We identify ${\mathbf x}$ with a matrix in $\{0,1\}^{L \times V}$ whose rows ${\mathbf x}^1, ..., {\mathbf x}^L$ are one-hot vectors in $\mathbb{R}^V$. $\Delta^V$ denotes the probability simplex over $\mathcal{V}$. $\langle\cdot,\cdot\rangle$ denotes the inner product. NELBO stands for negative evidence lower bound.

#### Plaid.

Continuous dLMs lift discrete tokens into a low-dimensional Euclidean space and run Gaussian diffusion. There have been multiple proposed design choices, see Sec. A for an overview. We adopt the embedding and diffusion process from Plaid \[30\], a Variational Diffusion Model (VDM, \[44\]) over token embeddings. Let ${\mathbf E}\in \mathbb{R}^{V \times d_e}$ be a learnable embedding matrix whose rows lie on the unit sphere, with $d_e\ll V$. The embedding of ${\mathbf x}$ is given by ${\mathbf e}:= {\mathbf x}{\mathbf E}\in \mathbb{R}^{L \times d_e}$ (i.e., standard embedding lookup). The forward process applies variance-preserving Gaussian noise on ${\mathbf e}$: $$\begin{align}
    q({\mathbf z}_t \mid {\mathbf x}) = \mathcal{N}(\alpha_t {\mathbf e},\ \sigma_t^2 {\mathbf I}), \qquad \alpha_t, \sigma_t > 0, \qquad \alpha_t^2 + \sigma_t^2 = 1, \qquad t\in[0,1],
\end{align}$$ with $\operatorname{SNR}(t) = \alpha_t^2/\sigma_t^2$ decreasing monotonically over $t \in [0,1]$. A denoiser ${\mathbf x}_\theta({\mathbf z}_t, t) \in (\Delta^V)^L \subset \mathbb{R}^{L \times V}$ with output prior returns a categorical distribution over the vocabulary at every position. The reverse process is the exact Gaussian posterior $q({\mathbf z}_s \mid {\mathbf z}_t, {\mathbf x})$ \[44\] with ${\mathbf x}$ replaced by ${\mathbf x}_\theta({\mathbf z}_t, t)$. Its NELBO splits into 3 terms: prior KL $\mathcal{L}_\text{prior}$, reconstruction loss $\mathcal{L}_\text{rec}$, and diffusion loss $\mathcal{L}_\text{diff}$: $$\begin{align}
-\log p_\theta({\mathbf x}) \leq \mathcal{L}_{\text{NELBO}}({\mathbf x}):=&\operatorname{KL}(q({\mathbf z}_1 \mid {\mathbf x}) \,\|\, p({\mathbf z}_1)) + \E_{{\mathbf z}_0 \sim q({\mathbf z}_0 \mid {\mathbf x})}\big[{\textstyle\sum}_{l=1}^L- \log \langle {\mathbf x}_\theta^l({\mathbf z}_0, 0), {\mathbf x}^l \rangle\big] \\
& -\tfrac{1}{2}\ \E_{t\sim\operatorname{Unif}[0,1]}\E_{{\mathbf z}_t\sim q({\mathbf z}_t \mid {\mathbf x})}[\operatorname{SNR}'(t) \| {\mathbf e}_\theta({\mathbf z}_t, t) - {\mathbf e}\|^2],
\end{align}$$ where $p({\mathbf z}_1)=\mathcal{N}({\mathbf 0},{\mathbf I})$ and the *categorical reparameterization* ${\mathbf e}_\theta({\mathbf z}_t, t) := {\mathbf x}_\theta({\mathbf z}_t, t) {\mathbf E}\in \mathbb{R}^{L\times d_e}$ predicts the posterior mean embedding $\E[{\mathbf e}\mid {\mathbf z}_t, t]$ corresponding to ${\mathbf x}_\theta({\mathbf z}_t, t)$.

#### Learned noise schedule.

The schedule admits $\gamma(t) = \gamma_0 + (\gamma_1 - \gamma_0)\tilde{\gamma}(t)$ with learnable endpoints $\gamma_0 < \gamma_1$ and a monotone interior shape $\tilde{\gamma} \in [0,1]$, giving $\alpha_t^2 = \sigma(-\gamma(t))$, $\sigma_t^2 = \sigma(\gamma(t))$ and $\operatorname{SNR}(t) = {\mathrm{e}}^{-\gamma(t)}$.[^1] The diffusion term depends on the endpoints alone and is invariant to $\tilde{\gamma}(t)$, which instead controls its Monte-Carlo (MC) variance \[44\], so they are learned for different reasons. Learning the interior-shape distributes denoising difficulty over $t$ \[80\].

#### Learned embeddings.

The NELBO Eq. 2 depends on ${\mathbf E}$ via Eq. 1, where embeddings become likelihood-trained parameters, which separates Plaid from continuous dLMs built on fixed (e.g., one-hot) encodings. Not learning embeddings significantly worsens Plaid’s performance \[80\].

#### Self-conditioning (SC).

Proposed in \[16\], SC lets the denoiser see its own previous estimate. Let ${\mathbf x}_\theta({\mathbf z}_t, t; {\mathbf e}_{\text{sc}})$ denote a denoiser taking an additional predicted clean embedding ${\mathbf e}_{\text{sc}}\in\mathbb{R}^{L\times d_e}$, and ${\mathbf 0}$ for the empty condition (omitted by default in our notation). During training, $25\%$ of training samples are self-conditioned: a first pass without gradient tracking produces ${\mathbf e}_{\text{sc}} := {\mathbf x}_\theta({\mathbf z}_t, t; {\mathbf 0}){\mathbf E}$, and only the second pass, ${\mathbf x}_\theta({\mathbf z}_t, t; \operatorname{sg}({\mathbf e}_{\text{sc}})){\mathbf E}$, receives gradients. The remaining samples use ${\mathbf 0}$ as SC input, so the denoiser learns both branches. During validation, all samples enable SC. Since ${\mathbf e}_{\text{sc}}$ is itself a function of $({\mathbf z}_t, t)$, the NELBO remains valid. Notice that during training, $25\%$ SC increases the non-embedding FLOPs by only about $8\%$, which is minimal. Furthermore, during inference, one directly feeds the previous-step’s prediction as SC, which incurs no overhead.

#### Scaling.

RePlaid \[80\] realigns Plaid with the architectures of modern discrete dLMs/ARs and finds that, once aligned, continuous diffusion scales competitively with masked diffusion.

# 3 Large Language Continuous Diffusion Models

![](images/eb74c3882f95be6f596b32cdce76bcc8fe6e9aa2d9e0eb8dbfadc81b1cf7df36.webp)

Figure 2a: Training procedure of *Sigma*.

![](images/bcb2b4f5511de9c15c779ea4bb0a8bd88902ff968e3ec555851ea4d8f1086f4c.webp)

Figure 2b: Attention mask for training.

<figcaption>Figure 2: <strong>Training procedure of <em>Sigma</em>(a) and its transformer attention mask (b)</strong> for an example sequence <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝒙</mi><annotation encoding="application/x-tex">{\mathbf x}</annotation></semantics></math> of length <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi><mo>=</mo><mn>6</mn></mrow><annotation encoding="application/x-tex">L=6</annotation></semantics></math> with block size <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>L</mi><mo>′</mo></msup><mo>=</mo><mn>2</mn></mrow><annotation encoding="application/x-tex">L&#39;=2</annotation></semantics></math>. During pretraining, we feed the clean discrete tokens <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝒙</mi><annotation encoding="application/x-tex">\mathbf{x}</annotation></semantics></math> to the AR stream (a, left part) and the noisy continuous embeddings <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝒛</mi><annotation encoding="application/x-tex">\mathbf{z}</annotation></semantics></math> to the diffusion stream (a, right part). For the diffusion stream, each block is randomly chosen to either compute the reconstruction loss (1st block, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">t=0</annotation></semantics></math>) or the diffusion loss (2nd &amp; 3rd blocks, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>∼</mo><mrow><mi mathvariant="normal">Unif</mi><mo>&#8289;</mo></mrow><mo stretchy="false" form="prefix">[</mo><mn>0</mn><mo>,</mo><mn>1</mn><mo stretchy="false" form="postfix">]</mo></mrow><annotation encoding="application/x-tex">t\sim\operatorname{Unif}[0,1]</annotation></semantics></math>); see Eq. 5. Reconstruction loss is the cross entropy between the logits and the ground truth tokens, while for diffusion loss we use categorical reparameterization to obtain the mean embedding prediction and compute the mean squared error against the ground truth diffusion embeddings. </figcaption>
</figure>

## 3.1 Blockwise Probabilistic Model

Inspired by Nemotron-Labs-Diffusion (NLD, \[29\]), a state-of-the-art open-sourced masked dLM, we adopt a blockwise formulation for our continuous diffusion language model: the sequence ${\mathbf x}$ is partitioned into $B$ contiguous blocks $\{{\mathbf x}^{(\textcolor{bcolor}{b})}\}_{\textcolor{bcolor}{b}=1}^B$ of size $L'=L/B$, where the model denoises one block at a time given its clean prefix. As in \[2\], we factorize the likelihood autoregressively *across* blocks and then bound each factor: $$\begin{align}
    -\log p_\theta({\mathbf x})
    &= {\textstyle\sum}_{b=1}^{B} -\log p_\theta({\mathbf x}^{(\textcolor{bcolor}{b})} \mid {\mathbf x}^{(\textcolor{bcolor}{<b})})
    \leq {\textstyle\sum}_{b=1}^{B} \mathcal{L}_{\text{NELBO}}({\mathbf x}^{(\textcolor{bcolor}{b})}; {\mathbf x}^{(\textcolor{bcolor}{<b})})
    =: \mathcal{L}_{\text{BD}}({\mathbf x}),
\end{align}$$ where we obtain $\mathcal{L}_{\text{NELBO}}({\mathbf x}^{(\textcolor{bcolor}{b})}; {\mathbf x}^{(\textcolor{bcolor}{<b})})$ by conditioning the denoiser on ${\mathbf x}^{(\textcolor{bcolor}{<b})}$ as follows: $$\begin{align}
\mathcal{L}_{\text{NELBO}}({\mathbf x}^{(\textcolor{bcolor}{b})}; {\mathbf x}^{(\textcolor{bcolor}{<b})}) &= \operatorname{KL}(q({\mathbf z}_1^{(\textcolor{bcolor}{b})} \mid {\mathbf x}^{(\textcolor{bcolor}{b})}) \,\|\, p({\mathbf z}_1^{(\textcolor{bcolor}{b})})) \\
& + \E_{q({\mathbf z}_0^{(\textcolor{bcolor}{b})} \mid {\mathbf x}^{(\textcolor{bcolor}{b})})}\big[{\textstyle\sum}_{l=1}^{L'}
- \log \langle {\mathbf x}_\theta^{l}({\mathbf z}_0^{(\textcolor{bcolor}{b})}, 0; {\mathbf x}^{(\textcolor{bcolor}{<b})}), {\mathbf x}^{(\textcolor{bcolor}{b,l})} \rangle\big] \\
& -\tfrac{1}{2}\E_{t\sim\operatorname{Unif}[0,1]}\E_{q({\mathbf z}_t^{(\textcolor{bcolor}{b})} \mid {\mathbf x}^{(\textcolor{bcolor}{b})})}[\operatorname{SNR}'(t) \| {\mathbf e}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; {\mathbf x}^{(\textcolor{bcolor}{<b})}) - {\mathbf e}^{(\textcolor{bcolor}{b})} \|^2].
\end{align}$$

#### Training.

The reconstruction loss at $t=0$ and diffusion loss at $t\in(0,1)$ do not share a single forward pass. RePlaid evaluates one of them per ${\mathbf x}^{(\textcolor{bcolor}{b})}$ via Horvitz–Thompson estimator \[37\] with $R \sim \mathrm{Ber}(p_\text{rec})$, i.e., ${\mathbf x}^{(\textcolor{bcolor}{b})}$ is assigned to $\mathcal{L}_{\text{rec}}$ w.p. $p_{\text{rec}}\in (0,1)$: $$\begin{align}
    \mathcal{L}_{\text{NELBO}}({\mathbf x}^{(\textcolor{bcolor}{b})}; {\mathbf x}^{(\textcolor{bcolor}{<b})}) = \E_{R\sim \mathrm{Ber}(p_\text{rec})} \big[
    \mathcal{L}_{\text{prior}}({\mathbf x}^{(\textcolor{bcolor}{b})})
    +\tfrac{R}{p_{\text{rec}}}\mathcal{L}_\text{rec}({\mathbf x}^{(\textcolor{bcolor}{b})}; {\mathbf x}^{(\textcolor{bcolor}{<b})})
    +\tfrac{1-R}{1 - p_{\text{rec}}}\mathcal{L}_\text{diff}({\mathbf x}^{(\textcolor{bcolor}{b})}; {\mathbf x}^{(\textcolor{bcolor}{<b})})
    \big].
\end{align}$$ Notice that this is an unbiased estimator if $\mathcal{L}_\text{diff}$ and $\mathcal{L}_\text{rec}$ are unbiased. We set $p_{\text{rec}} = 0.1$, empirically found to minimize the training objective variance of RePlaid.

To construct the unbiased estimator for $\mathcal{L}_{\text{BD}}({\mathbf x})$ in Eq. 3 for training, we sample $R^{(\textcolor{bcolor}{b})}$ i.i.d. for each block. If $R^{(\textcolor{bcolor}{b})}=0$, we sample $t^{(\textcolor{bcolor}{b})}$ and ${\mathbf z}_{t^{(\textcolor{bcolor}{b})}}^{(\textcolor{bcolor}{b})}$; otherwise, we set $t=0$ and sample ${\mathbf z}_0^{(\textcolor{bcolor}{b})}$. The noise schedule endpoints are learned to optimize $\mathcal{L}_{\text{NELBO}}({\mathbf x}^{(\textcolor{bcolor}{b})}; {\mathbf x}^{(\textcolor{bcolor}{<b})})$ while the schedule interior shape is learned to optimize its MC variance, with both shared across blocks. As mentioned before, we apply SC only to $25\%$ of samples (full sequence with all blocks). See Algorithm 1 for the training algorithm.

## 3.2 Pretraining

NLD utilizes AR initialization and regularization to enhance downstream performance \[29\]. However, adapting these techniques to continuous dLMs like *Sigma* is non-trivial, as the activation dynamics of continuous and discrete models differ fundamentally; it is thus unclear whether discrete AR initialization remains as effective for continuous representation space. To establish a rigorous baseline, we first align *Sigma*’s data, architecture, and optimization with discrete dLMs for a controlled comparison at scale (Sec. 3.2.1). In Sec. 3.2.2, we evaluate the impact of AR initialization when pretraining *Sigma*-*unreg*-3B[^2] with Eq. 3, followed by an investigation of AR regularization for training our flagship 3B/8B models.

![](images/e1267a00535480e16327db480e9ed9033838c8d15aeab83b65244f812ab44546.webp)

Figure 3a: From scratch + no AR reg. Block size: 64

![](images/dc93f4dfce7be344be5f20776716f0550c34230e9e66329709b89c3671894a02.webp)

Figure 3b: From AR init. + no AR reg. Block size: 64

![](images/16210e9ea13c712f688d80dfc146b0966a4221dd7472eac0b3e70afd52f7bb82.webp)

Figure 3c: From AR init. + AR reg. Block size: 32

<figcaption>Figure 3: <strong>Pretraining <em>Sigma</em>-<em>unreg</em>-3B</strong>: (a) from scratch, (b) from AR initialization, and (c) from AR initialization with AR regularization. PPL for AR and diffusion streams is computed via <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="script">ℒ</mi><mtext mathvariant="normal">ar</mtext></msub><mo stretchy="false" form="prefix">(</mo><mi mathvariant="bold-italic">𝒙</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\mathcal{L}_{\text{ar}}({\mathbf x})</annotation></semantics></math> in Eq. 6 and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="script">ℒ</mi><mtext mathvariant="normal">BD</mtext></msub><mo stretchy="false" form="prefix">(</mo><mi mathvariant="bold-italic">𝒙</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\mathcal{L}_{\text{BD}}({\mathbf x})</annotation></semantics></math> in Eq. 3, respectively. Early investigations (a, b) use block size 64; our flagship models (c) use block size 32 to match the inference block size of NLD. Proper AR initialization/regularization leads to the best <em>Sigma</em> model. </figcaption>
</figure>

### 3.2.1 Unified Pretraining of Continuous and Discrete dLMs

#### Data.

As with NLD, we adopt the open-sourced pretraining data from \[5\]. We use the Mistral-NeMo tokenizer ($V = 131{,}072$)  \[59\], batch size $512$, and $L=4096$.

#### Architecture.

*Sigma* adopts the transformer backbone of NLD and its AR baseline, ensuring the three families are parameter- and FLOP-matched. As with NLD, *Sigma* uses a block causal attention mask (Fig. 2). *Sigma* uniquely adds a unit-norm 16-dimensional diffusion embedding table with a linear up-projection, a categorical reparameterization mapping $V$-dimensional probabilities to low-dimensional soft embeddings, a self-conditioning linear projection, Fourier time conditioning, and a learnable noise schedule (see Sec. 2). Together, these account for less than $1\%$ of the total parameters. We provide thorough details in Sec. C.

#### Training.

We train our models for 150k steps, following the optimization procedure detailed in Sec. C. Given a batch size of 512, 150k steps correspond to over 300B tokens. Training consumed $\sim\!9{,}600$ and $\sim\!19{,}200$ NVIDIA GB200 GPU hours for the 3B and 8B models, respectively.

### 3.2.2 AR Initialization and Regularization

#### AR Initialization.

To evaluate the impact of initialization, we compare pretraining *Sigma*(*i*) from scratch and (*ii*) from an AR baseline pretrained on 1T tokens. Due to the dimension mismatch between high-dimensional AR embeddings and *Sigma*’s 16-dimensional space, we randomly initialize the diffusion embedding layer. As shown in Fig. 3 and Fig. 3, *Sigma*-*unreg*-3B ($L'=64$) with self-conditioning achieves competitive perplexity relative to NLD-3B ($L'=64$) under both regimes (*i*) and (*ii*). However, AR initialization significantly accelerates convergence and yields lower final training loss.

#### AR Regularization.

Continuous diffusion training inherently suffers from high gradient variance and slow convergence. To mitigate variance and accelerate optimization, we follow NLD by adding AR regularization, optimizing the joint objective $\mathcal{L}_{\text{ar}} + w_{\text{diff}} \mathcal{L}_{\text{BD}}$ (Fig. 3; see Sec. C for the $w_{\text{diff}}$ weighting schedule), where $$\begin{equation}
    \mathcal{L}_{\text{ar}} = 
    {\textstyle\sum}_{l=2}^{L} 
    - \log \langle {\mathbf x}_{\theta}^l({\mathbf x}^{<l}) , {\mathbf x}^l \rangle
\end{equation}$$ is computed over the AR stream using causal attention (Fig. 2). This architecture employs two distinct readout heads, with the AR regularization computed exclusively from the AR head. While this dual-head formulation improves auxiliary AR decoding capability, our primary objective remains maximizing diffusion decoding performance.

Finally, input sequences utilize AR embeddings for the AR stream and 16-dimensional diffusion embeddings for the diffusion stream (Fig. 2), facilitating AR initialization and efficient KV-caching. As shown in Fig. 3, AR regularization significantly improves training stability; with a properly tuned $w_{\text{diff}}$, it even outperforms pure perplexity optimization for the diffusion stream. This confirms that AR regularization stabilizes training while yielding a higher-quality model. Consequently, we adopt AR initialization, AR regularization, and a block size of $L'=32$ for all subsequent *Sigma* experiments.

# 4 Language Generation via Continuous Diffusion Sampling

Drawing on the success of continuous diffusion samplers using SDE/ODE solvers \[72\], we systematically explore decoding samplers for continuous dLMs, evaluating performance across standard mathematical reasoning and coding benchmarks.

## 4.1 Block Diffusion Sampling

To generate a response ${\mathbf r}$ given a prompt ${\mathbf p}$, we denoise one block at a time. Let ${\mathbf c}:= ({\mathbf p}, {\mathbf r}^{(\textcolor{bcolor}{<b})})$ be the clean context available when generating block $b$, stored in an attention key-value (KV) cache using the AR embeddings. An offset block-causal mask determines who can see whom (Fig. 5). Positions in ${\mathbf c}$ use causal attention, so their KV can be cached and reused across diffusion steps, regardless of whether the prompt length is a multiple of $L'$. Positions in the noisy block ${\mathbf z}_t^{(\textcolor{bcolor}{b})}$ attend bidirectionally within the block and causally to the entire prefix ${\mathbf c}$. After a block is decoded, the AR embeddings of its committed tokens are appended to the causal KV cache for the next block during the next block’s first diffusion step, at no extra NFE.

Sampling block $b$ starts from ${\mathbf z}_1^{(\textcolor{bcolor}{b})} \sim \mathcal{N}({\mathbf 0}, {\mathbf I})$ and steps from $t$ to $s < t$ along a discretization of $[1,0]$. At each step the denoiser yields a predicted clean embedding $\hat{\mathbf e}_\theta := {\mathbf e}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; {\mathbf c}) = {\mathbf x}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; {\mathbf c}) {\mathbf E}$ and the implied noise prediction $\hat{\boldsymbol{\epsilon}}_\theta := \frac{1}{\sigma_t}({\mathbf z}_t^{(\textcolor{bcolor}{b})} - \alpha_t \hat{\mathbf e}_\theta)$. We introduce two canonical samplers for the reverse process. The *DDPM* sampler uses the ancestral kernel of VDM \[44\]. It draws ${\mathbf z}_s^{(\textcolor{bcolor}{b})}$ from the closed-form Gaussian posterior $q({\mathbf z}_s^{(\textcolor{bcolor}{b})} \mid {\mathbf z}_t^{(\textcolor{bcolor}{b})}, {\mathbf x}^{(\textcolor{bcolor}{b})})$ with the clean embedding replaced by $\hat{\mathbf e}_\theta$. The *DDIM* sampler \[71\] leverages the predictions $\hat{\mathbf e}_\theta$ and $\hat{\boldsymbol{\epsilon}}_\theta$ to deterministically update the state as ${\mathbf z}_s^{(\textcolor{bcolor}{b})} = \alpha_s \hat{\mathbf e}_\theta + \sigma_s \hat{\boldsymbol{\epsilon}}_\theta$. For both samplers, after the final step, tokens are read out as $\argmax$ of the conditional logit output ${\mathbf x}_\theta({\mathbf z}_0^{(\textcolor{bcolor}{b})}, 0; {\mathbf c})$ and appended to ${\mathbf c}$, so $\text{NFEs}=\text{steps}+1$. See Algorithm 2 for the complete sampling algorithms and Sec. E.1 for more details.

## 4.2 Trajectory Steering

To sharpen model predictions, we incorporate two reverse-process steering methods to our blockwise continuous diffusion model with no impact to its training efficiency and minimal impact to its inference efficiency.

#### Classifier-free guidance (CFG).

CFG \[34\] is the standard tool for class-conditional or text-to-image diffusion models. In CFG, one queries the model twice to obtain a conditional and an unconditional prediction and then linearly extrapolates them. For our block diffusion model, the clean context ${\mathbf c}$ serves as the natural conditioning information, and CFG extrapolates away from the unconditional prediction for the current block $\textcolor{bcolor}{b}$: $$\begin{align}
    {\mathbf e}^{w}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; {\mathbf c}) := {\mathbf e}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; \varnothing)
    + w\,\big[{\mathbf e}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; {\mathbf c}) - {\mathbf e}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; \varnothing)\big],
\end{align}$$ where $\varnothing$ drops the entire clean context ${\mathbf c}$ (so ${\mathbf z}_t^{(\textcolor{bcolor}{b})}$ attends only within its own block) and $w \geq 1$ is the guidance strength ($w=1$ falls back to the plain conditional prediction). We bring two technical considerations. First, at batch size $1$ transformer inference is memory-bound, so we pack conditional and unconditional predictions into a single forward pass at almost no wall-clock cost \[52\], using the packed mask of Fig. 5. We measure this overhead to be less than $5\%$ per forward pass at block size $32$ and $64$ (Sec. E.9). Second, unlike in image diffusion models and existing dLMs that require train-time context dropout \[64, 38\], **our CFG is a pure inference-time trick**: due to sequence packing in pretraining, the first block typically starts in the middle of a document and naturally sees no context. We discuss existing approaches in Sec. A.

#### Score temperature (ST).

ST \[25\] is a heuristic that sharpens the conditional score itself, rescaling the score $\nabla\log p_t({\mathbf z}_t^{(\textcolor{bcolor}{b})}\mid{\mathbf c})$ (or equivalently, the noise prediction) by $\frac{1}{\tau}$ for $\tau\in(0,1]$. One can show that it corresponds to the following operation on the mean prediction: $$\begin{align}
    {\mathbf e}^{\tau}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; {\mathbf c}) := 
    \tfrac{{\mathbf z}_t^{(\textcolor{bcolor}{b})}}{\alpha_t} + \tfrac{1}{\tau}\big[{\mathbf e}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; {\mathbf c}) - \tfrac{{\mathbf z}_t^{(\textcolor{bcolor}{b})}}{\alpha_t}\big].
\end{align}$$

r0.4 ![](images/ea058a919fd7d4eff68065de70fc042b278c55a0a3325699651d8625ff899a35.webp)

Intuitively, since $\E[{\mathbf z}_t^{(\textcolor{bcolor}{b})}|{\mathbf x}^{(\textcolor{bcolor}{b})}] = \alpha_t {\mathbf e}^{(\textcolor{bcolor}{b})}$, $\frac{1}{\alpha_t}{\mathbf z}_t^{(\textcolor{bcolor}{b})}$ serves as the naive bad prediction to extrapolate from. ST does not incur further model queries, and $\tau = 1$ leaves the sampler unchanged. We also recognize ST as a special case of Temporal Score Rescaling proposed in \[79\].

![](images/2211fbd433691c5bd96a734cc8240318a9fd6de6b7291080fe1847a98003c832.webp)

Figure 5a: Packed attention mask while generating block <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>b</mi><annotation encoding="application/x-tex">b</annotation></semantics></math> (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>L</mi><mo>′</mo></msup><mo>=</mo><mn>2</mn></mrow><annotation encoding="application/x-tex">L&#39;=2</annotation></semantics></math>). Prefix <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝒄</mi><annotation encoding="application/x-tex">{\mathbf c}</annotation></semantics></math> is causal (KV-cached). Conditional <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi mathvariant="bold-italic">𝒛</mi><mi>t</mi><mrow><mo stretchy="false" form="prefix">(</mo><mi>b</mi><mo stretchy="false" form="postfix">)</mo></mrow></msubsup><annotation encoding="application/x-tex">{\mathbf z}_t^{(b)}</annotation></semantics></math> attends to all of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝒄</mi><annotation encoding="application/x-tex">{\mathbf c}</annotation></semantics></math> and bidirectionally within the block; unconditional copy attends only to itself.

![](images/6c6c9678ec226efc96eb8dbd15681b9a40d7ef96f635aa509c1eea0603d08650.webp)

Figure 5b: One reverse step <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>→</mo><mi>s</mi></mrow><annotation encoding="application/x-tex">t\to s</annotation></semantics></math>. CFG and ST mix the two denoisers into <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi mathvariant="bold-italic">𝒆</mi><mi>θ</mi><mrow><mi>w</mi><mo>,</mo><mi>τ</mi></mrow></msubsup><annotation encoding="application/x-tex">{\mathbf e}^{w,\tau}_\theta</annotation></semantics></math>; an update yields <span class="math inline">${\mathbf z}_s^{(\textcolor{bcolor}{b})}$</span>. SC (red) feeds the previous conditional mean (not sharpened by CFG or ST) to the next conditional branch.

<figcaption>Figure 5: <strong>Inference</strong> for blockwise continuous diffusion: packed CFG attention (a) and one reverse step (b).</figcaption>
</figure>

Finally, we remark that due to the commutativity of Eq. CFG and Eq. ST, we can combine them into a single operation ${\mathbf e}^{w, \tau}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; {\mathbf c})$, which is essentially using the score of the composed distribution $(p_t(\cdot \mid {\mathbf c})^w p_t(\cdot \mid \varnothing)^{1-w})^{1/\tau}$. We observed that using either knob is weaker than using both of them, see Fig. 4.

#### Self-conditioning (SC).

At inference, SC is applied only to the conditional prediction: when querying the model at time $s$, the previous step’s conditional prediction ${\mathbf e}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; {\mathbf c})$ (before applying CFG and ST) serves as the SC input for the conditional prediction, while the unconditional prediction receives ${\mathbf 0}$ as the SC input (Fig. 5).

#### Sharpening in logit space.

While in the above, we apply guidance directly in the embedding domain, we can also sharpen in logit space. In Sec. E.6, we show that the logit-space CFG and temperature do provide sharpening, but the embedding-space knobs provide stronger performance, hence we keep Eq. CFG and Eq. ST as the default option.

## 4.3 Embedding Regularization

We observe that during training, embeddings collapse to approximately 5 effective dimensions (i.e., ${>}90\%$ explained variance in the first 5 principal components), a behavior typically not observed in AR language model embeddings but consistent with observations in RePlaid \[80\]. This may arise because constant embeddings are a trivial solution for the denoising loss. We hypothesize that this embedding collapse exacerbates token ambiguity under prediction errors from coarse numerical precision and low-NFE sampling, which motivates regularizing the embeddings toward a uniform distribution on the unit sphere. For our regularized model *Sigma*, we therefore apply a multi-scale extension of *Sketched Uniform Spherical Regularization* (SUSReg, \[60\]) to the embedding matrix ${\mathbf E}$ during pretraining, penalizing deviations from the uniform distribution on the unit sphere. We also add a local repulsion loss to push apart very close embedding vectors, and make other minor training changes, see Sec. C.1 for full details. We ablate a simpler variant as in the original SUSReg \[60\], denoted *Sigma*-*preg*, which also avoids embedding collapse but is less effective at improving low-NFE quality and distillation (Table 10 and Table 11); we report its full benchmark results in Table 6.

r0.6 ![](images/fe7fa5373a6f93883978926e28ffc5bc1c0773ab208eb03d79ab5fa52f9ab19e.webp)

#### Results.

As shown in Table 1 and Table 2, the resulting regularized models *Sigma*-3B/8B achieve the highest average reasoning scores, outperforming NLD \[29\]. Furthermore, they significantly improve few-step sampling (see Table 10) and distillation (see Sec. F.3) compared to *Sigma*-*unreg*-3B/8B, supporting our hypotheses. Despite exhibiting substantially different embedding geometries from the unregularized models (Fig. 10), interestingly we find that regularization incurs almost no validation PPL penalty.

## 4.4 Mathematical Reasoning and Coding Performance

|  | **Math** | **Coding** |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-7 Method | GSM8K | Minerva Math | HumanEval | HumanEval+ | MBPP | MBPP+ | Avg. |
| AR initialization | 83.70 | **66.28** | 51.22 | 48.78 | 60.60 | 77.78 | 64.73 |
| *AR mode* |  |  |  |  |  |  |  |
| Nemotron-Labs-Diffusion-3B | <u>83.78</u> | 65.06 | 53.05 | 47.56 | **<u>60.80</u>** | **<u>78.84</u>** | 64.85 |
| ***Sigma*-*unreg*-3B (Ours)** | 83.40 | <u>65.10</u> | <u>57.32</u> | <u>51.83</u> | 59.00 | 76.19 | <u>65.47</u> |
| ***Sigma*-3B (Ours)** | 81.20 | 63.98 | 51.83 | 48.17 | 56.80 | 75.66 | 62.94 |
| *Diffusion mode* |  |  |  |  |  |  |  |
| LLaDA-8B | 70.96 | 27.30 | 32.32 | 27.44 | 40.80 | 51.85 | 41.78 |
| Dream-7B | 77.18 | 39.60 | 54.88 | 49.39 | 56.80 | <u>74.60</u> | 58.74 |
| Nemotron-Labs-Diffusion-3B | 83.40 | 63.96 | 56.10 | 53.05 | 57.60 | 74.34 | 64.74 |
| ***Sigma*-*unreg*-3B (Ours)** |  |  |  |  |  |  |  |
| DDPM $256$ steps/block ($w{=}2,\tau{=}0.1$) | 84.50<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 64.60<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | **<u>59.45</u>**<sub><span style="color: gray"> ($\pm$ 1.30)</span></sub> | **<u>53.84</u>**<sub><span style="color: gray"> ($\pm$ 1.29)</span></sub> | 52.32<sub><span style="color: gray"> ($\pm$ 0.73)</span></sub> | 71.32<sub><span style="color: gray"> ($\pm$ 0.91)</span></sub> | 64.34 |
| DDIM $32$ steps/block ($w{=}3,\tau{=}0.3$) | 81.91<sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | 62.76<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 56.59<sub><span style="color: gray"> ($\pm$ 1.31)</span></sub> | 50.67<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 47.26<sub><span style="color: gray"> ($\pm$ 0.46)</span></sub> | 63.49<sub><span style="color: gray"> ($\pm$ 0.77)</span></sub> | 60.45 |
| ***Sigma*-3B (Ours)** |  |  |  |  |  |  |  |
| DDPM $256$ steps/block ($w{=}3,\tau{=}0.1$) | **<u>85.57</u>**<sub><span style="color: gray"> ($\pm$ 0.29)</span></sub> | <u>64.98</u><sub><span style="color: gray"> ($\pm$ 0.19)</span></sub> | 57.26<sub><span style="color: gray"> ($\pm$ 0.82)</span></sub> | **<u>53.84</u>**<sub><span style="color: gray"> ($\pm$ 0.55)</span></sub> | <u>58.00</u><sub><span style="color: gray"> ($\pm$ 0.43)</span></sub> | 73.62<sub><span style="color: gray"> ($\pm$ 0.51)</span></sub> | **<u>65.55</u>** |
| DDIM $32$ steps/block ($w{=}3,\tau{=}0.3$) | 84.48<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 64.52<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 55.37<sub><span style="color: gray"> ($\pm$ 1.28)</span></sub> | 51.71<sub><span style="color: gray"> ($\pm$ 1.23)</span></sub> | 53.00<sub><span style="color: gray"> ($\pm$ 0.34)</span></sub> | 71.30<sub><span style="color: gray"> ($\pm$ 0.45)</span></sub> | 63.40 |

Table 1: **Pass@$1$ accuracy of *Sigma*-*unreg*-3B and *Sigma*-3B.** The *Sigma* diffusion rows are reported as mean (over 10 seeds) $\pm$ two standard errors. **Bold**: the best value across all methods; <u>underline</u>: the best value within each mode.

|  | **Math** | **Coding** |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-7 Method | GSM8K | Minerva Math | HumanEval | HumanEval+ | MBPP | MBPP+ | Avg. |
| AR initialization | 85.90 | **69.18** | 59.15 | 53.05 | 68.20 | **83.33** | 69.80 |
| *AR mode* |  |  |  |  |  |  |  |
| Llama-3.1-8B | 54.06 | 18.22 | 35.37 | 28.66 | 48.80 | 61.90 | 41.17 |
| Ministral3-8B | 80.21 | 44.58 | 42.68 | 38.41 | 61.60 | 76.98 | 57.41 |
| Qwen3-8B | 86.73 | 52.94 | <u>64.63</u> | <u>56.71</u> | **<u>69.40</u>** | <u>83.07</u> | 68.91 |
| Nemotron-Labs-Diffusion-8B | <u>88.25</u> | 66.00 | 60.37 | 53.05 | 68.20 | 82.54 | <u>69.73</u> |
| ***Sigma*-*unreg*-8B (Ours)** | 86.88 | <u>66.72</u> | 51.83 | 48.78 | 64.00 | 80.95 | 66.53 |
| ***Sigma*-8B (Ours)** | 84.84 | 65.18 | 56.10 | 52.44 | 63.80 | 82.54 | 67.48 |
| *Diffusion mode* |  |  |  |  |  |  |  |
| LLaDA-8B | 70.96 | 27.30 | 32.32 | 27.44 | 40.80 | 51.85 | 41.78 |
| Dream-7B | 77.18 | 39.60 | 54.88 | 49.39 | 56.80 | 74.60 | 58.74 |
| Nemotron-Labs-Diffusion-8B | 87.26 | 65.16 | <u>62.80</u> | 57.32 | <u>67.00</u> | <u>81.75</u> | 70.22 |
| ***Sigma*-*unreg*-8B (Ours)** |  |  |  |  |  |  |  |
| DDPM 256 steps/block ($w{=}2,\tau{=}0.1$) | **<u>89.07</u>**<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | <u>67.47</u><sub><span style="color: gray"> ($\pm$ 0.20)</span></sub> | 61.40<sub><span style="color: gray"> ($\pm$ 1.73)</span></sub> | 57.44<sub><span style="color: gray"> ($\pm$ 1.62)</span></sub> | 64.78<sub><span style="color: gray"> ($\pm$ 0.54)</span></sub> | 77.83<sub><span style="color: gray"> ($\pm$ 0.72)</span></sub> | 69.67 |
| DDIM 32 steps/block ($w{=}3,\tau{=}0.3$) | 87.78<sub><span style="color: gray"> ($\pm$ 0.33)</span></sub> | 67.13<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | 58.54<sub><span style="color: gray"> ($\pm$ 1.04)</span></sub> | 53.17<sub><span style="color: gray"> ($\pm$ 1.27)</span></sub> | 59.54<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 74.15<sub><span style="color: gray"> ($\pm$ 0.43)</span></sub> | 66.72 |
| ***Sigma*-8B (Ours)** |  |  |  |  |  |  |  |
| DDPM 256 steps/block ($w{=}3,\tau{=}0.1$) | 88.57<sub><span style="color: gray"> ($\pm$ 0.12)</span></sub> | 66.72<sub><span style="color: gray"> ($\pm$ 0.16)</span></sub> | 65.12<sub><span style="color: gray"> ($\pm$ 1.22)</span></sub> | 60.61<sub><span style="color: gray"> ($\pm$ 1.15)</span></sub> | 65.74<sub><span style="color: gray"> ($\pm$ 0.44)</span></sub> | 80.19<sub><span style="color: gray"> ($\pm$ 0.76)</span></sub> | **<u>71.16</u>** |
| DDIM 32 steps/block ($w{=}3,\tau{=}0.3$) | 88.48<sub><span style="color: gray"> ($\pm$ 0.14)</span></sub> | 65.91<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | **<u>65.37</u>**<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | **<u>60.91</u>**<sub><span style="color: gray"> ($\pm$ 0.74)</span></sub> | 62.68<sub><span style="color: gray"> ($\pm$ 0.30)</span></sub> | 77.72<sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | 70.18 |

Table 2: **Pass@$1$ accuracy of *Sigma*-*unreg*-8B and *Sigma*-8B.** The *Sigma* diffusion rows are reported as mean (over 10 seeds) $\pm$ two standard errors. **Bold**: the best value across all methods; <u>underline</u>: the best value within each mode.

We evaluate on two math and four coding benchmarks: GSM8K, Minerva Math, HumanEval, HumanEval+, MBPP, and MBPP+. Results are reported in Table 1. For diffusion generation, *Sigma* models always use SC, and we report performance on DDPM sampling with 256 steps/block with EDM $\rho=7$ time discretization, and DDIM sampling with 32 steps/block with uniform-$\gamma$ time discretization. See Sec. E.3 for details on the harness, scoring pipeline, error bar conventions, and the samplers for baselines, and Sec. E.2 for time discretization schemes.

#### Results.

In AR mode, *Sigma*-*unreg*-3B attains the best six-task average across all methods; in diffusion mode, our DDPM-256 runs are comparable and out-perform NLD-3B on average and sets the best base-model numbers on GSM8K, HumanEval, and HumanEval+; they also outperform LLaDA-8B and Dream-7B by a noticeable margin, despite being $\sim\!2\times$ smaller in parameters. Empirically, we observe *less* left-to-right bias within a block for *Sigma* compared with the confidence-based masked dLM sampling (Fig. 19). To confirm the benefit of AR regularization (Sec. 3.2.2), we also trained *Sigma*-*unreg*-3B with $\mathcal{L}_{\text{BD}}$ alone Eq. 3 without $\mathcal{L}_{\text{ar}}$ Eq. 6; results are uniformly worse across all tasks (Fig. 16). We refer readers to Table 2 for the same evaluation on 8B base models.

#### Pass@$k$ analysis.

While pass@$1$ accuracy in Table 1 captures single-draw quality, test-time search and RL draw multiple rollouts for the same prompt, where diverse rollouts are needed for richer learning signals and increase the chance of discovering a correct solution. Pass@$k$ does not directly measure diversity, but tests whether additional samples expand correct-solution coverage. We report results in Fig. 6 on MBPP at the 3B scale, using the same sampler configuration that performs best on pass@$1$ accuracy with 256 NFEs DDIM sampler. There, *Sigma*-3B increasingly surpasses as more trials are available, showing that the model has a useful output diversity. See Sec. E.8 for the full study.

# 5 Few-Step Generation

![](images/a3023f552a76b78a989e706fe869a9d591f046cbfe5dc68922314f3fb8d51f3d.webp)

Figure 7: **Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of *Sigma*-*unreg*-3B, *Sigma*-3B, and *Sigma*-*distill*-3B** Undistilled models use DDIM with best per-NFE (CFG, ST), shared across the three tasks. Full results on base tasks in Table 10.

![](images/385fbd9e993ea98aaa1e8efed41472e16b2d4ed1f0c1723e5e410d65bd1a5e0c.webp)

Figure 8: **Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of *Sigma*-*unreg*-8B, *Sigma*-8B and *Sigma*-*distill*-8B.** Undistilled models use DDIM with best per-NFE (CFG, ST), shared across the three tasks. Full results on base tasks in Table 11.

## 5.1 ODE Sampler and Time Discretization

In previous results, we mainly run 256 DDPM steps per block to establish the strongest performance. In low-NFE regime, it is generally known that deterministic samplers paired with well-tuned time discretization lead to better performance. To investigate the tradeoffs for *Sigma*, we choose three representative tasks (GSM8K, HumanEval, and MBPP), and vary the diffusion sampling steps from $4$ to $256$. For each sampler-discretization-budget combination, we sweep CFG and ST; we then report, for each combination, the CFG-ST pair that achieves the best average accuracy over the two tasks; see Sec. E.3 for more details.

#### Results.

As shown in Fig. 14, DDIM substantially outperforms DDPM at low NFEs while matching DDPM at high NFEs. The uniform-$\gamma$ discretization (Sec. E.2) performs the best for a wide range of budgets. Using the same optimal hyperparameters from the two tasks, we evaluate the 16/32-step performance across all six tasks in Table 1 and Table 2; Table 10 and Table 11 show performance at other budgets.

## 5.2 Distribution Matching Distillation for Few-Step Generation

Although DDIM has better performance than DDPM at a reduced generation budget, the pretrained models still lose quality at very low NFEs (especially ${\le} 16$ steps, see Fig. 7). We therefore distill *Sigma* into a few-step student *Sigma*-*distill* using Distribution-Matching Distillation (DMD, \[82, 81\]). Notably, the student uses self-conditioning and a purely stochastic sampler that alternates between clean embedding estimation and fresh Gaussian noise injection, which is different from DDIM sampler. Furthermore, our DMD students are trained to match the target distribution without using CFG, which saves inference FLOPs per NFE compared with the guided teacher, and needs no ST rescaling.

#### Results.

As shown in Fig. 7 and Fig. 8 and Table 10 and Table 11, our distillation recipe yields significant acceleration: with only 8 NFEs ($\text{TPF}=4$), *Sigma*-*distill* matches both NLD \[29\] and our best-performing 256-NFE DDPM sampler on GSM8K and HumanEval at both 3B and 8B scales. For MBPP, which is a full code generation task, syntactic bugs are introduced at low NFE, but *Sigma*-*distill*-3B is still within 3% accuracy of the 256-step sampler at 8 NFEs. Interestingly, despite significant acceleration, we observe that *Sigma*-*distill*-3B does not lose any diversity compared with its 256-step DDPM teacher (see Sec. F.3). As a result, the distilled model exhibits strong pass@$k$ performance: both 4- and 8-NFE *Sigma*-*distill*-3B catch up with the 256-NFE DDIM *Sigma*-3B teacher at $k=256$ (see Fig. 6). Together, this suggests the distilled model is well suited for accelerated RL-based alignment and post-training.

# 6 Self-Speculative Decoding

*Sigma* trains a block-diffusion stream and a causal AR stream on one backbone, so it can act as its own drafter. In each round, one denoiser call from pure noise drafts a block of $L'=32$ tokens. The AR stream then scores the block in one causal pass, keeps the longest prefix that matches its own greedy tokens, and appends one token of its own \[10, 29\]. The output is therefore the greedy AR output. A round of two forward passes commits $\mathrm{AL}+1$ tokens, where the acceptance length (AL) counts the accepted draft tokens that reach the returned answer.

At both 3B and 8B scales, we compare NLD to *Sigma*-*distill* (Sec. 5.2) to a post-trained model *Sigma*-*distill*-*spec*, which pairs the same distillation objective as *Sigma*-*distill* with an acceptance objective (full details in Sec. H.4). We serve with SGLang \[11\] in BF16 on one NVIDIA GB200, one request at a time, and evaluate on GSM8K, HumanEval, and MBPP. AL is pooled over the prompts whose outputs neither loop nor reach the length cap. Section H details the protocol and gives further results for the undistilled *Sigma* with trained drafters.

![](images/be333f8e0e460a11d2c3d4c4c512396f55c4cfa71eaf968a7173c132a564e705.webp)

Figure 9: **Self-speculative decoding at 3B (top) and 8B (bottom).** (a) Throughput relative to the same model’s AR decoding. (b) Accepted draft tokens per round (AL).

|  |  | **GSM8K** | **HumanEval** | **MBPP** |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-4 (lr)5-6 (lr)7-8 | Model | Acc. | AL gain | Acc. | AL gain | Acc. | AL gain |
| 3B | <span style="color: specNLD">NLD-3B-Base</span> | 83.8 | – | 52.4 | – | 61.6 | – |
|  | <span style="color: specDistilled">*Sigma*-*distill*-3B</span> | 82.9 | +20.8% | 56.1 | +18.5% | 58.2 | +10.5% |
|  | <span style="color: specAccept">*Sigma*-*distill*-*spec*-3B</span> | 82.2 | +26.7% | 55.5 | +26.3% | 58.8 | +17.4% |
| 8B | <span style="color: specNLD">NLD-8B-Base</span> | 88.8 | – | 61.6 | – | 66.2 | – |
|  | <span style="color: specDistilled">*Sigma*-*distill*-8B</span> | 86.4 | +22.6% | 56.1 | +15.0% | 64.0 | +13.6% |
|  | <span style="color: specAccept">*Sigma*-*distill*-*spec*-8B</span> | 86.4 | +33.0% | 57.3 | +21.0% | 63.8 | +22.7% |

Table 3: **Accuracy and AL gain over NLD.** Accuracy (%) is that of AR decoding, which speculative decoding reproduces (GSM8K: flexible extract; code: pass@$1$). AL gain is relative to NLD of the same size, over the prompts both models keep, with 95% bootstrap intervals.

#### Results.

Figure 9 shows speedup and AL, and Table 3 shows accuracy and the AL gain over NLD. Without any drafter training, *Sigma*-*distill*-3B accepts 11–21% more draft tokens per round than NLD-3B, and *Sigma*-*distill*-8B accepts 14–23% more than NLD-8B. We also show in Sec. H.3 that *Sigma*-*distill*-3B also accepts 15–22% more tokens than the *Sigma*-3B, more than what an adapter trained specifically for improving drafting adds to that model. *Sigma*-*distill*-8B gains also more than the adapter on GSM8K and MBPP and as much on HumanEval (Sec. H.3). Further acceptance training (joint distillation and drafter fine-tuning) yields *Sigma*-*distill*-*spec*, which accepts another 5–9% more tokens per round and decodes up to 3.18$\times$ (3B) and 4.20$\times$ (8B) faster than AR decoding, ahead of NLD on every benchmark and model size. In all these experiments, the accuracy remains that of the AR mode in each model, since verification returns the greedy AR output. Therefore the speedup comes at no cost relative to AR decoding with the same model.

# 7 Supervised Fine-Tuning

We apply supervised fine-tuning (SFT) to the pretrained *Sigma* models with the joint AR and block-diffusion losses, restricting supervision to assistant responses. The complete data processing, optimization recipe, and continuous-diffusion-specific controls are given in Sec. G.

#### Results.

As shown in Table 4 and Table 5, the average performance of *Sigma*-*instruct* models is on par with NLD at both 3B and 8B scale, and surpasses other open-source masked dLMs like Dream and LLaDA at the 8B scale. For both 3B checkpoints, we partially re-sweep CFG and ST after SFT and observe that the same optima selected on the corresponding pre-SFT models remain statistically tied for best after SFT (Table 20); we therefore retain the pre-SFT settings for the full evaluation.

<table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;"><strong>Math</strong></th>
<th style="text-align: center;"><strong>Coding</strong></th>
<th style="text-align: center;"><strong>Science &amp; Knowledge</strong></th>
<th style="text-align: center;"><strong>IF</strong></th>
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
<td style="text-align: left;"><span>2-5</span> (lr)<span>6-8</span> (lr)<span>9-10</span> (lr)<span>11-11</span> Method</td>
<td style="text-align: center;">GSM8K</td>
<td style="text-align: center;">Math500</td>
<td style="text-align: center;">AIME24</td>
<td style="text-align: center;">AIME25</td>
<td style="text-align: center;">HumanEval</td>
<td style="text-align: center;">MBPP</td>
<td style="text-align: center;">LCB-CPP</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">IFEval</td>
<td style="text-align: center;">Avg.</td>
</tr>
<tr>
<td style="text-align: left;">Llama-3.2-3B-Instruct</td>
<td style="text-align: center;">62.09</td>
<td style="text-align: center;">32.60</td>
<td style="text-align: center;">0.00</td>
<td style="text-align: center;">0.00</td>
<td style="text-align: center;">65.85</td>
<td style="text-align: center;">66.93</td>
<td style="text-align: center;">9.25</td>
<td style="text-align: center;">62.45</td>
<td style="text-align: center;">27.78</td>
<td style="text-align: center;">69.69</td>
<td style="text-align: center;">39.66</td>
</tr>
<tr>
<td style="text-align: left;">Phi-4-mini-Instruct</td>
<td style="text-align: center;">76.57</td>
<td style="text-align: center;">70.80</td>
<td style="text-align: center;">10.00</td>
<td style="text-align: center;">6.67</td>
<td style="text-align: center;">77.44</td>
<td style="text-align: center;">75.13</td>
<td style="text-align: center;">9.91</td>
<td style="text-align: center;">53.37</td>
<td style="text-align: center;">40.91</td>
<td style="text-align: center;">71.16</td>
<td style="text-align: center;">49.20</td>
</tr>
<tr>
<td style="text-align: left;">Ministral3-3B-Instruct-2512</td>
<td style="text-align: center;">87.41</td>
<td style="text-align: center;">71.90</td>
<td style="text-align: center;">12.50</td>
<td style="text-align: center;">12.71</td>
<td style="text-align: center;">64.79</td>
<td style="text-align: center;">68.39</td>
<td style="text-align: center;">12.50</td>
<td style="text-align: center;">63.21</td>
<td style="text-align: center;">28.79</td>
<td style="text-align: center;">57.55</td>
<td style="text-align: center;">47.98</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-4B</td>
<td style="text-align: center;">92.19</td>
<td style="text-align: center;">68.40</td>
<td style="text-align: center;">10.63</td>
<td style="text-align: center;">10.63</td>
<td style="text-align: center;">75.91</td>
<td style="text-align: center;">72.49</td>
<td style="text-align: center;">15.58</td>
<td style="text-align: center;">77.05</td>
<td style="text-align: center;">37.18</td>
<td style="text-align: center;">72.20</td>
<td style="text-align: center;">53.23</td>
</tr>
<tr>
<td style="text-align: left;"><em>AR mode</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">Nemotron-Labs-Diffusion-3B-Instruct</td>
<td style="text-align: center;">87.87</td>
<td style="text-align: center;">77.60</td>
<td style="text-align: center;">23.33</td>
<td style="text-align: center;">16.67</td>
<td style="text-align: center;">76.22</td>
<td style="text-align: center;">71.16</td>
<td style="text-align: center;">21.37</td>
<td style="text-align: center;">71.70</td>
<td style="text-align: center;">39.39</td>
<td style="text-align: center;">69.39</td>
<td style="text-align: center;">55.47</td>
</tr>
<tr>
<td style="text-align: left;"><strong><em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em>(Ours)</strong></td>
<td style="text-align: center;">88.17</td>
<td style="text-align: center;">71.60</td>
<td style="text-align: center;">20.00</td>
<td style="text-align: center;">10.00</td>
<td style="text-align: center;">71.34</td>
<td style="text-align: center;">77.51</td>
<td style="text-align: center;">13.00</td>
<td style="text-align: center;">71.36</td>
<td style="text-align: center;">38.38</td>
<td style="text-align: center;">73.62</td>
<td style="text-align: center;">53.50</td>
</tr>
<tr>
<td style="text-align: left;"><strong><em>Sigma</em>-3B-<em>instruct</em>(Ours)</strong></td>
<td style="text-align: center;">85.29</td>
<td style="text-align: center;">71.60</td>
<td style="text-align: center;">3.33</td>
<td style="text-align: center;">3.33</td>
<td style="text-align: center;">73.17</td>
<td style="text-align: center;">78.04</td>
<td style="text-align: center;">14.76</td>
<td style="text-align: center;">69.98</td>
<td style="text-align: center;">34.34</td>
<td style="text-align: center;">70.74</td>
<td style="text-align: center;">50.46</td>
</tr>
<tr>
<td style="text-align: left;"><em>Diffusion mode</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">Nemotron-Labs-Diffusion-3B-Instruct</td>
<td style="text-align: center;">88.40</td>
<td style="text-align: center;"><u>74.80</u></td>
<td style="text-align: center;"><u>16.67</u></td>
<td style="text-align: center;">10.00</td>
<td style="text-align: center;">74.39</td>
<td style="text-align: center;">73.54</td>
<td style="text-align: center;"><u>16.30</u></td>
<td style="text-align: center;">72.06</td>
<td style="text-align: center;">33.84</td>
<td style="text-align: center;">68.93</td>
<td style="text-align: center;">52.89</td>
</tr>
<tr>
<td style="text-align: left;"><strong><em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em>(Ours)</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">DDPM (256 steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>2</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.1</mn></mrow><annotation encoding="application/x-tex">w{=}2,\tau{=}0.1</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">89.32</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.24</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">73.20</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.45</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">15.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.84</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">11.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.90</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;"><u>77.32</u></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.05</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">71.75</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.72</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">12.97</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.62</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;"><u>72.58</u></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.08</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;"><u>37.68</u></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.70</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">70.11</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.64</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">53.16</td>
</tr>
<tr>
<td style="text-align: left;">DDIM (32 steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.3</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.3</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">88.10</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.24</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">71.42</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.88</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">14.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.46</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">8.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.93</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">73.60</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.17</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">68.76</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.69</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">11.56</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.61</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">71.37</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.08</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">34.24</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.42</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">68.18</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.32</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">50.99</td>
</tr>
<tr>
<td style="text-align: left;"><strong><em>Sigma</em>-3B-<em>instruct</em>(Ours)</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">DDPM (256 steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.1</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.1</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;"><u>89.64</u></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.10</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">73.08</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.62</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">13.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.99</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">11.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.03</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">77.01</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.24</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;"><u>74.97</u></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.59</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">13.50</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.42</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">70.64</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.12</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">36.01</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.46</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;"><u>73.26</u></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.59</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><u>53.31</u></td>
</tr>
<tr>
<td style="text-align: left;">DDIM (32 steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.3</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.3</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">88.82</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.15</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">72.10</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.74</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">15.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.70</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;"><u>13.33</u></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.11</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">73.96</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.91</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">73.31</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.82</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">12.16</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.56</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">70.20</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.07</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">34.80</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.99</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em> and <em>Sigma</em>-3B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The four reference models at the top are AR models. Baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">69.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.49</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">52.30</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;"><strong>Math</strong></th>
<th style="text-align: center;"><strong>Coding</strong></th>
<th style="text-align: center;"><strong>Science &amp; Knowledge</strong></th>
<th style="text-align: center;"><strong>IF</strong></th>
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
<td style="text-align: left;"><span>2-5</span> (lr)<span>6-8</span> (lr)<span>9-10</span> (lr)<span>11-11</span> Method</td>
<td style="text-align: center;">GSM8K</td>
<td style="text-align: center;">Math500</td>
<td style="text-align: center;">AIME24</td>
<td style="text-align: center;">AIME25</td>
<td style="text-align: center;">HumanEval</td>
<td style="text-align: center;">MBPP</td>
<td style="text-align: center;">LCB-CPP</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">IFEval</td>
<td style="text-align: center;">Avg.</td>
</tr>
<tr>
<td style="text-align: left;">Qwen2.5-7B-Instruct</td>
<td style="text-align: center;">91.89</td>
<td style="text-align: center;">75.10</td>
<td style="text-align: center;">13.75</td>
<td style="text-align: center;">6.88</td>
<td style="text-align: center;">77.44</td>
<td style="text-align: center;">81.55</td>
<td style="text-align: center;">12.33</td>
<td style="text-align: center;">74.86</td>
<td style="text-align: center;">37.12</td>
<td style="text-align: center;">74.58</td>
<td style="text-align: center;">54.55</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-8B</td>
<td style="text-align: center;">92.42</td>
<td style="text-align: center;">84.80</td>
<td style="text-align: center;">30.21</td>
<td style="text-align: center;">22.08</td>
<td style="text-align: center;">81.71</td>
<td style="text-align: center;">81.88</td>
<td style="text-align: center;">21.09</td>
<td style="text-align: center;">76.66</td>
<td style="text-align: center;">49.24</td>
<td style="text-align: center;">87.38</td>
<td style="text-align: center;">62.75</td>
</tr>
<tr>
<td style="text-align: left;">Ministral3-8B-Instruct-2512</td>
<td style="text-align: center;">92.42</td>
<td style="text-align: center;">83.60</td>
<td style="text-align: center;">27.71</td>
<td style="text-align: center;">24.58</td>
<td style="text-align: center;">71.04</td>
<td style="text-align: center;">78.97</td>
<td style="text-align: center;">20.76</td>
<td style="text-align: center;">73.90</td>
<td style="text-align: center;">42.87</td>
<td style="text-align: center;">64.31</td>
<td style="text-align: center;">58.02</td>
</tr>
<tr>
<td style="text-align: left;"><em>AR mode</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">Nemotron-Labs-Diffusion-8B-Instruct</td>
<td style="text-align: center;">94.01</td>
<td style="text-align: center;">88.00</td>
<td style="text-align: center;">33.33</td>
<td style="text-align: center;">33.33</td>
<td style="text-align: center;">80.49</td>
<td style="text-align: center;">85.19</td>
<td style="text-align: center;">28.85</td>
<td style="text-align: center;">79.85</td>
<td style="text-align: center;">44.44</td>
<td style="text-align: center;">68.65</td>
<td style="text-align: center;">63.61</td>
</tr>
<tr>
<td style="text-align: left;"><strong><em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em>(Ours)</strong></td>
<td style="text-align: center;">91.74</td>
<td style="text-align: center;">80.80</td>
<td style="text-align: center;">16.67</td>
<td style="text-align: center;">20.00</td>
<td style="text-align: center;">78.05</td>
<td style="text-align: center;">84.92</td>
<td style="text-align: center;">21.59</td>
<td style="text-align: center;">78.22</td>
<td style="text-align: center;">46.97</td>
<td style="text-align: center;">79.50</td>
<td style="text-align: center;">59.85</td>
</tr>
<tr>
<td style="text-align: left;"><strong><em>Sigma</em>-8B-<em>instruct</em>(Ours)</strong></td>
<td style="text-align: center;">91.58</td>
<td style="text-align: center;">79.40</td>
<td style="text-align: center;">26.67</td>
<td style="text-align: center;">16.67</td>
<td style="text-align: center;">81.10</td>
<td style="text-align: center;">80.69</td>
<td style="text-align: center;">12.33</td>
<td style="text-align: center;">76.27</td>
<td style="text-align: center;">43.94</td>
<td style="text-align: center;">78.06</td>
<td style="text-align: center;">58.67</td>
</tr>
<tr>
<td style="text-align: left;"><em>Diffusion mode</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">LLaDA-8B Instruct</td>
<td style="text-align: center;">79.91</td>
<td style="text-align: center;">39.20</td>
<td style="text-align: center;">0.00</td>
<td style="text-align: center;">0.00</td>
<td style="text-align: center;">49.40</td>
<td style="text-align: center;">41.00</td>
<td style="text-align: center;">4.19</td>
<td style="text-align: center;">65.50</td>
<td style="text-align: center;">33.30</td>
<td style="text-align: center;">59.90</td>
<td style="text-align: center;">37.24</td>
</tr>
<tr>
<td style="text-align: left;">Dream-7B Instruct</td>
<td style="text-align: center;">81.00</td>
<td style="text-align: center;">43.00</td>
<td style="text-align: center;">0.00</td>
<td style="text-align: center;">3.33</td>
<td style="text-align: center;">55.50</td>
<td style="text-align: center;">58.80</td>
<td style="text-align: center;">1.25</td>
<td style="text-align: center;">67.00</td>
<td style="text-align: center;">33.00</td>
<td style="text-align: center;">62.50</td>
<td style="text-align: center;">40.54</td>
</tr>
<tr>
<td style="text-align: left;">SDAR-8B Chat</td>
<td style="text-align: center;">91.30</td>
<td style="text-align: center;">78.60</td>
<td style="text-align: center;">16.67</td>
<td style="text-align: center;">10.00</td>
<td style="text-align: center;">78.70</td>
<td style="text-align: center;">72.00</td>
<td style="text-align: center;">13.44</td>
<td style="text-align: center;"><u>78.60</u></td>
<td style="text-align: center;">40.20</td>
<td style="text-align: center;">61.40</td>
<td style="text-align: center;">54.09</td>
</tr>
<tr>
<td style="text-align: left;">Nemotron-Labs-Diffusion-8B-Instruct</td>
<td style="text-align: center;">91.58</td>
<td style="text-align: center;"><u>84.60</u></td>
<td style="text-align: center;"><u>30.00</u></td>
<td style="text-align: center;"><u>23.33</u></td>
<td style="text-align: center;"><u>83.54</u></td>
<td style="text-align: center;">82.01</td>
<td style="text-align: center;"><u>21.15</u></td>
<td style="text-align: center;">76.65</td>
<td style="text-align: center;">33.33</td>
<td style="text-align: center;">73.02</td>
<td style="text-align: center;"><u>59.92</u></td>
</tr>
<tr>
<td style="text-align: left;"><strong><em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em>(Ours)</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">DDPM (256 steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>2</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.1</mn></mrow><annotation encoding="application/x-tex">w{=}2,\tau{=}0.1</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;"><u>93.24</u></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.20</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">79.80</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.55</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">23.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 3.19</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">18.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.15</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">77.99</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.06</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">80.40</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.80</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">20.79</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.52</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">77.91</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.11</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">42.37</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.80</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;"><u>79.83</u></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.42</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">59.40</td>
</tr>
<tr>
<td style="text-align: left;">DDIM (32 steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.3</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.3</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">92.90</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.18</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">78.20</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.33</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">19.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.97</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">19.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.50</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">78.35</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.62</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">79.74</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.98</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">18.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.61</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">77.60</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.09</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">41.87</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.74</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">76.69</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.38</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">58.17</td>
</tr>
<tr>
<td style="text-align: left;"><strong><em>Sigma</em>-8B-<em>instruct</em>(Ours)</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">DDPM (256 steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.1</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.1</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">91.96</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.21</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">78.40</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.67</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">23.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.67</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">17.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.75</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">82.50</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.17</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;"><u>82.04</u></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.67</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">20.09</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.63</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">76.57</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.08</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">42.37</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.17</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">77.18</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.38</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">59.14</td>
</tr>
<tr>
<td style="text-align: left;">DDIM (32 steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.3</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.3</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">91.90</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.17</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">76.70</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.67</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">21.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 3.02</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">14.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 3.53</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">80.55</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.58</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">79.47</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.55</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">19.38</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.48</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">76.15</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.08</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;"><u>42.93</u></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.75</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 5: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of <em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em> and <em>Sigma</em>-8B-<em>instruct</em>.</strong> The <em>Sigma</em> diffusion rows are reported as mean (over 10 seeds) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. The three reference models at the top are AR models. NLD-8B-Instruct’s diffusion mode results are reproduced under aligned protocol, while other baseline numbers are from [29]. In <em>diffusion mode</em>, <u>underline</u> marks best value per task. </caption>
<tbody>
<tr>
<td style="text-align: center;">75.96</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.32</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">57.90</td>
</tr>
</tbody>
</table>

# 8 Conclusions

We introduced *Nemotron-Labs-Sigma*, a family of large-scale blockwise continuous dLMs obtained by efficient continual pretraining from an AR checkpoint, together with a reverse-diffusion sampling recipe that combines DDPM/DDIM samplers with CFG, ST, and SC. In diffusion mode, *Sigma*(3B/8B) outperforms same-size masked dLMs and AR baselines trained under an aligned pipeline, both after pretraining and after SFT, with the most consistent gains on coding. A sphere-normalized embedding regularization further improves low-NFE sampling and makes model distillation markedly more effective.

Beyond accuracy, the smoothness of continuous trajectories buys efficiency. Distribution matching is the strongest of the few-step distillation methods we study: using only 8 NFEs ($\text{TPF}=4$), *Sigma*-*distill*-3B almost matches both NLD \[29\] and our best-performing 256-NFE DDPM teacher, and it does so without collapsing the teacher’s output distribution, preserving diversity and yielding pass@$k$ that keeps improving as $k$ grows. Because *Sigma* carries a causal AR stream on the same backbone, the *distilled* student can also serve as its own one-call drafter: self-speculative decoding returns the greedy AR output at a $3.46\times$ average speedup over AR decoding at 8B, against $3.04\times$ for NLD.

Together, these results establish continuous dLMs as a practical path to efficient language generation. Looking ahead, the controllable quality–diversity trade-off and the shared diffusion/AR backbone make them particularly attractive for RL-based post-training, which we leave to future work.

10

Niket Agarwal, Arslan Ali, Maciej Bala, Yogesh Balaji, Erik Barker, Tiffany Cai, Prithvijit Chattopadhyay, Yongxin Chen, Yin Cui, Yifan Ding, et al. Cosmos world foundation model platform for physical AI. , 2025.

Marianne Arriola, Aaron Gokaslan, Justin T Chiu, Zhihan Yang, Zhixuan Qi, Jiaqi Han, Subham Sekhar Sahoo, and Volodymyr Kuleshov. Block diffusion: Interpolating between autoregressive and diffusion language models. In *The Thirteenth International Conference on Learning Representations*, 2025.

Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, et al. Program synthesis with large language models. , 2021.

Pavel Avdeyev, Chenlai Shi, Yuhao Tan, Kseniia Dudnyk, and Jian Zhou. irichlet diffusion score model for biological sequence generation. In Andreas Krause, Emma Brunskill, Kyunghyun Cho, Barbara Engelhardt, Sivan Sabato, and Jonathan Scarlett, editors, *Proceedings of the 40th International Conference on Machine Learning*, volume 202 of *Proceedings of Machine Learning Research*, pages 1276–1301. PMLR, 23–29 Jul 2023.

Aarti Basant, Abhijit Khairnar, Abhijit Paithankar, Abhinav Khattar, Adithya Renduchintala, Aditya Malte, Akhiad Bercovich, Akshay Hazare, Alejandra Rico, Aleksander Ficek, et al. Nvidia nemotron nano 2: An accurate and efficient hybrid mamba-transformer reasoning model. , 2025.

Georgios Batzolis, Mark Girolami, and Luca Ambrogioni. : Language modeling with bitstream diffusion. , 2026.

Gary Becigneul and Octavian-Eugen Ganea. Riemannian adaptive optimization methods. In *International Conference on Learning Representations*, 2019.

Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. Piqa: Reasoning about physical commonsense in natural language. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 34, pages 7432–7439, 2020.

Aaron Blakeman, Aaron Grattafiori, Aarti Basant, Abhibha Gupta, Abhinav Khattar, Adi Renduchintala, Aditya Vavre, Akanksha Shukla, Akhiad Bercovich, Aleksander Ficek, et al. Nemotron 3 Nano: Open, efficient mixture-of-experts hybrid mamba-transformer model for agentic reasoning. , 2025.

Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In *Proceedings of the 40th International Conference on Machine Learning*, volume 202 of *Proceedings of Machine Learning Research*, pages 19274–19286, 2023.

Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. : Efficient execution of structured language model programs. In *Advances in Neural Information Processing Systems*, 2024.

Aakshita Chandiramani, Aaron Blakeman, Abdullahi Olaoye, Abhibha Gupta, Abhilash Somasamudramath, Abhinav Khattar, Adeola Adesoba, Adi Renduchintala, Adil Asif, Aditya Agrawal, et al. Nemotron 3 super: Open, efficient mixture-of-experts hybrid mamba-transformer model for agentic reasoning. , 2026.

Huiwen Chang, Han Zhang, Lu Jiang, Ce Liu, and William T Freeman. : Masked generative image transformer. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2022.

Jannis Chemseddine, Gregor Kornhardt, and Gabriele Steidl. Spherical flows for sampling categorical data. , 2026.

Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating large language models trained on code. , 2021.

Ting Chen, Ruixiang Zhang, and Geoffrey Hinton. Analog bits: Generating discrete data using diffusion models with self-conditioning. In *The Eleventh International Conference on Learning Representations*, 2023.

Boyuan Chen, Diego Mart' Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, and Vincent Sitzmann. Diffusion forcing: Next-token prediction meets full-sequence diffusion. In *The Thirty-eighth Annual Conference on Neural Information Processing Systems*, 2024.

Yuxin Chen, Chumeng Liang, Hangke Sui, Ruihan Guo, Chaoran Cheng, Jiaxuan You, and Ge Liu. : Continuous diffusion rivals discrete in language modeling. , 2026.

Chaoran Cheng, Jiahan Li, Jian Peng, and Ge Liu. Categorical flow matching on statistical manifolds. In *The Thirty-eighth Annual Conference on Neural Information Processing Systems*, 2024.

Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try ARC, the AI2 reasoning challenge. , 2018.

Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. , 2021.

Oscar Davis, Samuel Kessler, Mircea Petrache, Ismail Ilkan Ceylan, Michael M. Bronstein, and Joey Bose. Fisher flow matching for generative modeling over discrete data. In *The Thirty-eighth Annual Conference on Neural Information Processing Systems*, 2024.

Oscar Davis, Anastasiia Filippova, Pierre Ablin, Victor Turrisi, Amitis Shidani, Marco Cuturi, and Louis Béthune. Scaling categorical flow maps. , 2026.

Justin Deschenaux and Caglar Gulcehre. Language modeling with hyperspherical flows. , 2026.

Sander Dieleman, Laurent Sartran, Arman Roshannai, Nikolay Savinov, Yaroslav Ganin, Pierre H Richemond, Arnaud Doucet, Robin Strudel, Chris Dyer, Conor Durkan, et al. Continuous diffusion for categorical data. , 2022.

DiffusionGemma Team, Adrien Ali Täga, James Assiene, Daniele Calandriello, Rahma Chaabouni, João Gante, Tamara von Glehn, Nate Keating, Chris Knutsen, Martin Kukla, et al. technical report. , 2026.

Xiangyu Fan, Zesong Qiu, Zhuguanyu Wu, Fanzhou Wang, Zhiqian Lin, Tianxiang Ren, Dahua Lin, Ruihao Gong, and Lei Yang. Phased DMD: Few-step distribution matching distillation via score matching within subintervals. In *Conference on Computer Vision and Pattern Recognition 2026*, 2026.

Dan Friedman and Adji Bousso Dieng. The vendi score: A diversity evaluation metric for machine learning. , 2023.

Yonggan Fu, Lexington Whalen, Abhinav Garg, Chengyue Wu, Maksim Khadkevich, Nicolai Oswald, Enze Xie, Daniel Egert, Sharath Turuvekere Sreenivas, Shizhe Diao, Chenhan D. Yu, Ye Yu, Weijia Chen, Sajad Norouzi, Jingyu Liu, Shiyi Lan, Ligeng Zhu, Jin Wang, Jindong Jiang, Morteza Mardani, Mehran Maghoumi, Song Han, Ante Jukić, Nima Tajbakhsh, Jan Kautz, and Pavlo Molchanov. : A tri-mode language model unifying autoregressive, diffusion, and self-speculation decoding. In Hung-Yi Lee, Sunipa Dev, Junyi Jessy Li, and Desmond Elliott, editors, *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, pages 54868–54887, Budapest, Hungary, October 2026. Association for Computational Linguistics.

Ishaan Gulrajani and Tatsunori Hashimoto. Likelihood-based diffusion language models. In *Thirty-seventh Conference on Neural Information Processing Systems*, 2023.

Hongcan Guo, Qinyu Zhao, Yian Zhao, Shen Nie, Rui Zhu, Qiushan Guo, Feng Wang, Tao Yang, Hengshuang Zhao, Guoqiang Wei, et al. Continuous latent diffusion language model. , 2026.

Xiaochuang Han, Sachin Kumar, and Yulia Tsvetkov. -LM: Semi-autoregressive simplex-based diffusion language model for text generation and modular control. In Anna Rogers, Jordan Boyd-Graber, and Naoaki Okazaki, editors, *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 11575–11596, Toronto, Canada, July 2023. Association for Computational Linguistics.

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *International Conference on Learning Representations*, 2021.

Jonathan Ho and Tim Salimans. Classifier-free diffusion guidance, 2022.

Jonathan Ho, Tim Salimans, Alexey Gritsenko, William Chan, Mohammad Norouzi, and David Fleet. Video diffusion models. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh, editors, *Advances in Neural Information Processing Systems*, volume 35, pages 8633–8646. Curran Associates, Inc., 2022.

Emiel Hoogeboom, Didrik Nielsen, Priyank Jaini, Patrick Forré, and Max Welling. Argmax flows and multinomial diffusion: Learning categorical distributions. In A. Beygelzimer, Y. Dauphin, P. Liang, and J. Wortman Vaughan, editors, *Advances in Neural Information Processing Systems*, 2021.

Daniel G Horvitz and Donovan J Thompson. A generalization of sampling without replacement from a finite universe. , 47(260):663–685, 1952.

Keya Hu, Linlu Qiu, Yiyang Lu, Hanhong Zhao, Tianhong Li, Yoon Kim, Jacob Andreas, and Kaiming He. : Embedded language flows. , 2026.

Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, and Eli Shechtman. Self forcing: Bridging the train-test gap in autoregressive video diffusion. In *The Thirty-ninth Annual Conference on Neural Information Processing Systems*, 2025.

Jaehyeong Jo and Sung Ju Hwang. Continuous diffusion model for language modeling. In *The Thirty-ninth Annual Conference on Neural Information Processing Systems*, 2025.

Tero Karras, Miika Aittala, Timo Aila, and Samuli Laine. Elucidating the design space of diffusion-based generative models. In Alice H. Oh, Alekh Agarwal, Danielle Belgrave, and Kyunghyun Cho, editors, *Advances in Neural Information Processing Systems*, 2022.

Tero Karras, Miika Aittala, Tuomas Kynkäänniemi, Jaakko Lehtinen, Timo Aila, and Samuli Laine. Guiding a diffusion model with a bad version of itself. In *The Thirty-eighth Annual Conference on Neural Information Processing Systems*, 2024.

Inception Labs, Samar Khanna, Siddhant Kharbanda, Shufan Li, Harshit Varma, Eric Wang, Sawyer Birnbaum, Ziyang Luo, Yanis Miraoui, Akash Palrecha, et al. Mercury: Ultra-fast language models based on diffusion. , 2025.

Diederik Kingma, Tim Salimans, Ben Poole, and Jonathan Ho. Variational diffusion models. , 34:21696–21707, 2021.

Nathan Lambert, Jacob Morrison, Valentina Pyatkin, Shengyi Huang, Hamish Ivison, Faeze Brahman, Lester James V. Miranda, Alisa Liu, Nouha Dziri, Shane Lyu, Yuling Gu, Saumya Malik, Victoria Graf, Jena D. Hwang, Jiangjiang Yang, Ronan Le Bras, Oyvind Tafjord, Chris Wilhelm, Luca Soldaini, Noah A. Smith, Yizhong Wang, Pradeep Dasigi, and Hannaneh Hajishirzi. : Pushing frontiers in open language model post-training. , 2024.

Chanhyuk Lee, Jaehoon Yoo, Manan Agarwal, Sheel Shah, Jerry Huang, Aditi Raghunathan, Seunghoon Hong, Nicholas M Boffi, and Jinwoo Kim. Flow map language models: One-step language modeling via continuous denoising. , 2026.

Aitor Lewkowycz, Anders Johan Andreassen, David Dohan, Ethan Dyer, Henryk Michalewski, Vinay Venkatesh Ramasesh, Ambrose Slone, Cem Anil, Imanol Schlag, Theo Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy Gur-Ari, and Vedant Misra. Solving quantitative reasoning problems with language models. In Alice H. Oh, Alekh Agarwal, Danielle Belgrave, and Kyunghyun Cho, editors, *Advances in Neural Information Processing Systems*, 2022.

Xiang Lisa Li, John Thickstun, Ishaan Gulrajani, Percy Liang, and Tatsunori Hashimoto. Diffusion-LM improves controllable text generation. In Alice H. Oh, Alekh Agarwal, Danielle Belgrave, and Kyunghyun Cho, editors, *Advances in Neural Information Processing Systems*, 2022.

Pengxiang Li, Shilin Yan, Jiayin Cai, Renrui Zhang, Ruichuan An, Ziyu Guo, and Xiaowei Gao. Adaptive classifier-free guidance via dynamic low-confidence masking. In *The Thirty-ninth Annual Conference on Neural Information Processing Systems*, 2025.

Jiajun Liang, Yucheng Liao, Yukang Cao, Jiazhe Wei, Ken Li, Wende Tan, Jiankun Zhang, ZY Cui, Jingkang Yang, Liucheng Guo, et al. : Autoencoding unified representation for continuous-latent diffusion language modeling. , 2026.

Weiyang Liu, Rongmei Lin, Zhen Liu, Li Xiong, Bernhard Schölkopf, and Adrian Weller. Learning with hyperspherical uniformity. In Arindam Banerjee and Kenji Fukumizu, editors, *Proceedings of The 24th International Conference on Artificial Intelligence and Statistics*, volume 130 of *Proceedings of Machine Learning Research*, pages 1180–1188. PMLR, 13–15 Apr 2021.

Jingyu Liu, Xin Dong, Zhifan Ye, Rishabh Mehta, Yonggan Fu, Vartika Singh, Ce Zhang, and Pavlo Molchanov. : Think in diffusion, talk in autoregression. In A. Chowdhery and Z. Jia, editors, *Proceedings of Machine Learning and Systems*, volume 8, pages 748–762. MLSys, 2026.

Alexander H Liu, Kartik Khandelwal, Sandeep Subramanian, Victor Jouault, Abhinav Rastogi, Adrien Sadé, Alan Jeffares, Albert Jiang, Alexandre Cahill, Alexandre Gavaudan, et al. Ministral 3. , 2026.

Justin Lovelace, Varsha Kishore, Chao Wan, Eliot Seo Shekhtman, and Kilian Q Weinberger. Latent diffusion for language generation. In *Thirty-seventh Conference on Neural Information Processing Systems*, 2023.

Cheng Lu, Yuhao Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, and Jun Zhu. -solver: A fast ODE solver for diffusion probabilistic model sampling in around 10 steps. In Alice H. Oh, Alekh Agarwal, Danielle Belgrave, and Kyunghyun Cho, editors, *Advances in Neural Information Processing Systems*, 2022.

Chenlin Meng, Yutong He, Yang Song, Jiaming Song, Jiajun Wu, Jun-Yan Zhu, and Stefano Ermon. dit: Guided image synthesis and editing with stochastic differential equations. In *International Conference on Learning Representations*, 2022.

Viacheslav Meshchaninov, Egor Chimbulatov, Alexander Shabalin, Aleksandr Abramov, and Dmitry Vetrov. Cosmos: Compressed and smooth latent space for text diffusion modeling. In *The Thirty-ninth Annual Conference on Neural Information Processing Systems*, 2025.

Viacheslav Meshchaninov, Alexander Shabalin, Egor Chimbulatov, Nikita Gushchin, Ilya Koziev, Alexander Korotin, and Dmitry Vetrov. How to train your latent diffusion language model jointly with the latent space. , 2026.

Mistral AI. Mistral NeMo. <https://mistral.ai/news/mistral-nemo/>, July 2024. Accessed: 2026-09-14.

Léo Nicollier, Max Dunitz, Marc Pic, Pablo Musé, Enric Meinhardt-Llopis, and Gabriele Facciolo. : Spherical prediction with homogeneous embeddings. , 2026.

Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, and Chongxuan Li. Large language diffusion models. In *The Thirty-ninth Annual Conference on Neural Information Processing Systems*, 2025.

Hunter Nisonoff, Junhao Xiong, Stephan Allenspach, and Jennifer Listgarten. Unlocking guidance for discrete state-space diffusion and flow models. In *The Thirteenth International Conference on Learning Representations*, 2025.

Jingyang Ou, Shen Nie, Kaiwen Xue, Fengqi Zhu, Jiacheng Sun, Zhenguo Li, and Chongxuan Li. Your absorbing discrete diffusion secretly models the conditional distributions of clean data. In *The Thirteenth International Conference on Learning Representations*, 2025.

Peter Potaptchik, Jason Yim, Adhi Saravanan, Peter Holderrieth, Eric Vanden-Eijnden, and Michael S Albergo. Discrete flow maps. , 2026.

Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Mariano Marroquin, Justin T Chiu, Alexander M Rush, and Volodymyr Kuleshov. Simple and effective masked diffusion language models. In *The Thirty-eighth Annual Conference on Neural Information Processing Systems*, 2024.

Subham Sekhar Sahoo, Justin Deschenaux, Aaron Gokaslan, Guanghan Wang, Justin T Chiu, and Volodymyr Kuleshov. The diffusion duality. In *Forty-second International Conference on Machine Learning*, 2025.

Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. Winogrande: An adversarial winograd schema challenge at scale. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 34, pages 8732–8740, 2020.

Tim Salimans and Jonathan Ho. Progressive distillation for fast sampling of diffusion models. In *International Conference on Learning Representations*, 2022.

Yair Schiff, Subham Sekhar Sahoo, Hao Phung, Guanghan Wang, Sam Boshar, Hugo Dalla-torre, Bernardo P de Almeida, Alexander M Rush, Thomas Pierrot, and Volodymyr Kuleshov. Simple guidance mechanisms for discrete diffusion models. In *The Thirteenth International Conference on Learning Representations*, 2025.

Jiaxin Shi, Kehang Han, Zhe Wang, Arnaud Doucet, and Michalis Titsias. Simplified and generalized masked diffusion for discrete data. In *The Thirty-eighth Annual Conference on Neural Information Processing Systems*, 2024.

Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. In *International Conference on Learning Representations*, 2021.

Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole. Score-based generative modeling through stochastic differential equations. In *International Conference on Learning Representations*, 2021.

Yang Song, Prafulla Dhariwal, Mark Chen, and Ilya Sutskever. Consistency models. In Andreas Krause, Emma Brunskill, Kyunghyun Cho, Barbara Engelhardt, Sivan Sabato, and Jonathan Scarlett, editors, *Proceedings of the 40th International Conference on Machine Learning*, volume 202 of *Proceedings of Machine Learning Research*, pages 32211–32252. PMLR, 23–29 Jul 2023.

Yuxuan Song, Zheng Zhang, Cheng Luo, Pengyang Gao, Fan Xia, Hao Luo, Zheng Li, Yuehang Yang, Hongli Yu, Xingwei Qu, et al. Seed diffusion: A large-scale diffusion language model with high-speed inference. , 2025.

Robin Strudel, Corentin Tallec, Florent Altché, Yilun Du, Yaroslav Ganin, Arthur Mensch, Will Grathwohl, Nikolay Savinov, Sander Dieleman, Laurent Sifre, et al. Self-conditioned embedding diffusion for text generation. , 2022.

Jaesung Tae, Hamish Ivison, Sachin Kumar, and Arman Cohan. 2: A large-scale generalist diffusion language model. pages 21171–21188, July 2025.

Paul Le Van Kiem, Dario Shariatian, Umut Simsekli, and Alain Durmus. Distribution matching distillation for continuous diffusion language models. , 2026.

Yunshu Wu, Jiayi Cheng, Longxuan Yu, Partha Thakuria, Rob Brekelmans, Evangelos E Papalexakis, and Greg Ver Steeg. Discrete stochastic localization for non-autoregressive generation. , 2026.

Yanbo Xu, Yu Wu, Sungjae Park, Zhizhuo Zhou, and Shubham Tulsiani. Temporal score rescaling for temperature sampling in diffusion and flow models. In *Forty-third International Conference on Machine Learning*, 2026.

Zhihan Yang, Wei Guo, Shuibai Zhang, Subham Sekhar Sahoo, Yongxin Chen, Arash Vahdat, Morteza Mardani, and John Thickstun. Continuous diffusion scales competitively with discrete diffusion for language. , 2026.

Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Fredo Durand, and William T. Freeman. Improved distribution matching distillation for fast image synthesis. In *The Thirty-eighth Annual Conference on Neural Information Processing Systems*, 2024.

Tianwei Yin, Nanxin Luan, Prafulla Dhariwal, Yang Chen, Yang Song, and Ivan Lukic. One-step diffusion with distribution matching distillation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2024.

Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Fredo Durand, Eli Shechtman, and Xun Huang. . In *2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 22963–22974, Los Alamitos, CA, USA, June 2025. IEEE Computer Society.

Longxuan Yu, Yunshu Wu, Yu Fu, Siheng Xiong, Rob Brekelmans, Hui Liu, Yue Dong, and Greg Ver Steeg. : Scaling continuous denoising to 8B masked diffusion LMs. , 2026.

Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. ellaSwag: Can a machine really finish your sentence? In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, pages 4791–4800, Florence, Italy, July 2019. Association for Computational Linguistics.

Qinsheng Zhang and Yongxin Chen. Fast sampling of diffusion models with exponential integrator. In *The Eleventh International Conference on Learning Representations*, 2023.

Qinsheng Zhang, Molei Tao, and Yongxin Chen. gDDIM: Generalized denoising diffusion implicit models. In *The Eleventh International Conference on Learning Representations*, 2023.

Yiming Zhang, Harshita Diddee, Susan Holm, Hanchen Liu, Xinyue Liu, Vinay Samuel, Barry Wang, and Daphne Ippolito. Noveltybench: Evaluating language models for humanlike diversity. , 2025.

Yuchen Zhu, Jing Shi, Chongjian Ge, Hao Tan, Yiran Xu, Wanrong Zhu, Jason Kuen, Koustava Goswami, Rajiv Jain, Yongxin Chen, et al. : Diffusion for hybrid language model. , 2026.

Shaobin Zhuang, Yuang Ai, Jiaming Han, Xiaohui Li, Huaibo Huang, Xiangyu Yue, Xuefeng Hu, Kun Xu, Yali Wang, and Hao Chen. : Unlocking multi-token language generation with bitwise continuous diffusion. , 2026.

.tocappendix

# A Related Work

\[Back to Sec. 1 or Sec. 2 in the main paper.\]

This appendix provides a literature review on continuous diffusion language models, the family to which *Sigma* belongs.

#### Continuous diffusion language models.

Continuous dLMs lift discrete tokens into a Euclidean space and run a Gaussian (or Riemannian) diffusion there. A central attraction for doing so is that the machinery developed for image diffusion, such as efficient ODE solvers, guidance, and distillation techniques, transfers with little modification. Existing methods differ mainly in *where* the diffusion process lives:

- Diffusing *token embeddings*. Diffusion-LM \[48\] pioneered this approach with Gaussian diffusion over learned word embeddings and a rounding step back to tokens; CDCD \[25\] refined the objective with score interpolation and a categorical cross-entropy loss over softmax logits, and self-conditioned embedding diffusion \[75\] added self-conditioning on the previous denoising estimate. Plaid \[30\] tied these ideas together around a likelihood target by pairing low-dimensional sphere-normalized embeddings with a learned noise schedule and categorical reparameterization; RePlaid \[80\] aligns this recipe with modern DiT architectures and shows it scales competitively with discrete dLMs. Meanwhile, LangFlow \[18\] follows the same learnable-embedding but uses cross-entropy training loss, while \[78\] adopts a stochastic-localization formulation. $\mathbb{S}$-FLM \[24\] and Spherical Flows \[14\] likewise use learnable token embeddings but further constrain the diffusion trajectory itself to the embedding hypersphere. A parallel strand fixes the embedding to be *one-hot* rather than learned: FLM \[46\] and DFM \[64\] run flow matching from a Gaussian source to one-hot vocabulary targets in $\mathbb{R}^V$, and further distill the flow into a few-step flow map for fast generation.

- Diffusing an *autoencoded latent*. Here, a text autoencoder produces a compact continuous latent variable and diffusion is run in that latent space. LD4LG \[54\] runs latent diffusion on a frozen encoder–decoder (BART and T5); COSMOS \[57\], ELF \[38\] Cola-DLM \[31\], and AURORA-LM \[50\] scale this axis with different latent designs and training objectives; LDLM \[58\] learns the encoder and the diffusion prior jointly rather than sequentially.

- Diffusing on the *simplex or other statistical manifolds*. These methods parameterize a categorical distribution over the vocabulary and diffuse its parameters directly, keeping the noise process on-manifold and avoiding a rounding step. SSD-LM \[32\] runs simplex diffusion in a semi-autoregressive block structure, Dirichlet diffusion \[4\] uses a Jacobi diffusion process on the probability simplex, and later variants \[19, 22, 40\] extend the geometry to Fisher–Rao and Riemannian flow matching.

- Reaching discrete data through *dequantization or a Gaussian–discrete duality*. Argmax flows \[36\] lift categorical data into a continuous space via argmax-based variational dequantization, so continuous flows can be trained under a discrete likelihood; analog bits \[16\], BitLM \[90\], and CoBit \[6\] instead map each token to a bitstring and diffuse from there; Duo \[66\] establishes a duality between continuous Gaussian and uniform-state discrete diffusion, letting the two families share training and sampling machinery.

*Sigma* sits in the token-embedding class, inheriting the learnable embedding and variational diffusion process of Plaid and RePlaid.

#### Scaling continuous dLMs to billions of parameters.

Recent work pushes continuous dLMs into the billion-parameter regime, but along axes different from ours: for example, Cola-DLM \[31\] ($\sim$2B, hierarchical latent-prior modeling), AURORA-LM \[50\] (1B, flow matching over an autoencoded latent), and Categorical Flow Maps \[23\] (1.7B, self-distilled for few-step generation). A separate line changes the base representation and scales through an existing LM backbone: BitLM \[90\] places a bitwise diffusion head atop a causal LM up to 8B, TESS 2 \[76\] adapts an autoregressive Mistral-7B into a generalist diffusion model with a simplex cross-entropy loss, and DSL-LLaDA \[84\] scales continuous denoising via discrete stochastic localization \[78\] on top of the LLaDA-8B masked-diffusion backbone \[61\]. In contrast, *Sigma* is, to our knowledge, the first likelihood-trained continuous dLM at 3B/8B, and the first evaluated head-to-head with a matched masked dLM \[29\] on conditional reasoning and code.

#### CFG in dLMs.

Continuous dLMs realize the guidance condition in two ways. When there is no prompt (e.g., unconditional generation), several works repurpose the self-conditioning signal as the condition: ELF \[38\] and AURORA-LM \[50\] extrapolate between predictions made with and without the previous-step estimate. For conditional generation, DFM \[64\], AURORA-LM \[50\], Cola-DLM \[31\], and BitLM \[90\] extrapolate between a prompt-conditioned and an unconditional prediction, as in image diffusion models. A cost for this is that enabling it requires dropping the prompt context during training. FLM \[46\] also leverages autoguidance \[42\] for prediction sharpening. For discrete dLMs, LLaDA \[61\] popularized an “unsupervised” CFG that runs one forward with full prompt and one with the prompt masked, then linearly extrapolates the two logit vectors before renormalizing; this has since been refined by more general discrete guidance mechanisms \[69, 62\]. Our steering (Sec. 4.2) differs on three points: (*i*) the guidance condition is the clean prefix itself, and the unconditional branch simply drops that prefix so the noisy block attends only within itself; (*ii*) the extrapolation acts on the predicted clean embedding (equivalently the score), not on logits; (*iii*) it is a pure inference-time operation that requires no train-time dropout because sequence packing leaves the first block without context.

#### Autoregressive and block video diffusion.

Our block-causal factorization (i.e., autoregressive across blocks, bidirectional Gaussian denoising within a block over a KV-cacheable clean prefix) closely mirrors recent video generation models that couple causal structure across frames with denoising within them \[17, 83, 39\]. The bidirectional video-diffusion lineage \[35\] was the original target of this conversion, and the autoregressive arm of Cosmos \[1\] likewise structures video generation causally across frames. Diffusion Forcing \[17\] trains a causal model with independent per-frame noise levels, unifying next-token prediction with full-sequence diffusion and enabling stable rollouts past the training horizon. CausVid \[83\] and Self Forcing \[39\] convert bidirectional video diffusion into causal, KV-cached autoregressive generators for fast streaming synthesis while curbing error accumulation along the rollout. These works share our central design tension (i.e., coupling causal, autoregressive structure with within-block diffusion) and several of their techniques (per-block noise schedules, rolling KV caches, distribution-matching distillation) transfer naturally to the language setting.

# B Training and Inference Algorithms

\[Back to Sec. 3.2 or Sec. 4 in the main paper.\]

We collect the two procedures described in the main paper:

- Algorithm 1 is one optimization step of the blockwise NELBO Eq. 3 and Eq. 4 under the Horvitz–Thompson estimator Eq. 5 (Sec. 3.1);

- Algorithm 2 is blockwise reverse sampling (Sec. 4.1) with CFG, ST, SC, and an optional commit stride (Sec. 4.2).

sequence ${\mathbf x}\in \{0,1\}^{L \times V}$; block size $L'$, number of blocks $B = L/L'$; denoiser parameters $\theta$ (transformer, heads, and up-projections); embedding matrix ${\mathbf E}\in\mathbb{R}^{V\times d_e}$; noise schedule endpoints $\gamma_0 < \gamma_1$ and monotone interior shape $\tilde\gamma_\psi:[0,1]\to[0,1]$, giving $\gamma(t) = \gamma_0 + (\gamma_1 - \gamma_0)\tilde\gamma_\psi(t)$; reconstruction probability $p_{\text{rec}}\in(0,1)$ (default $0.1$); self-conditioning probability $p_{\text{sc}}\in(0,1)$ (default $0.25$); diffusion loss weight $w_{\text{diff}}>0$ and optional AR-loss weight $w_{\text{ar}}\ge0$; optional embedding regularizer $s_\star\in\{s,s_{\mathrm{MS}}\}$ with weight $\lambda_{\text{susreg}}\ge0$; optional repulsion weight $\lambda_{\mathrm{rep}}\ge0$ with radius $r$ computed from $\operatorname{sg}(\gamma_0)$ (settings in Sec. C.1)

${\mathbf e}\gets {\mathbf x}{\mathbf E}\in \mathbb{R}^{L \times d_e}$ $R^{(\textcolor{bcolor}{b})} \sim \mathrm{Ber}(p_{\text{rec}})$ $t^{(\textcolor{bcolor}{b})} \gets 0$ **if** $R^{(\textcolor{bcolor}{b})} = 1$ **else** $t^{(\textcolor{bcolor}{b})} \sim \operatorname{Unif}[0,1]$ ${\boldsymbol{\epsilon}}^{(\textcolor{bcolor}{b})} \sim \mathcal{N}({\mathbf 0}, {\mathbf I})$, ${\mathbf z}^{(\textcolor{bcolor}{b})} \gets \alpha_{t^{(\textcolor{bcolor}{b})}} {\mathbf e}^{(\textcolor{bcolor}{b})} + \sigma_{t^{(\textcolor{bcolor}{b})}} {\boldsymbol{\epsilon}}^{(\textcolor{bcolor}{b})}$ $S \sim \mathrm{Ber}(p_{\text{sc}})$, ${\mathbf e}_{\text{sc}} \gets {\mathbf 0}$ ${\mathbf e}_{\text{sc}} \gets \operatorname{sg}\big({\mathbf x}_\theta(\{{\mathbf z}^{(\textcolor{bcolor}{b})}\}, \{t^{(\textcolor{bcolor}{b})}\}; {\mathbf x}, {\mathbf 0})\,{\mathbf E}\big)$ ${\mathbf x}_\theta \gets {\mathbf x}_\theta(\{{\mathbf z}^{(\textcolor{bcolor}{b})}\}, \{t^{(\textcolor{bcolor}{b})}\}; {\mathbf x}, {\mathbf e}_{\text{sc}})$, ${\mathbf e}_\theta \gets {\mathbf x}_\theta {\mathbf E}$ $\mathcal{L}_{\text{rec}}^{(\textcolor{bcolor}{b})} \gets -\sum_{l=1}^{L'} \log \langle {\mathbf x}_\theta^{(\textcolor{bcolor}{b},l)}, {\mathbf x}^{(\textcolor{bcolor}{b},l)} \rangle$ $\mathcal{L}_{\text{diff}}^{(\textcolor{bcolor}{b})} \gets -\frac{1}{2}\,\operatorname{SNR}'(t^{(\textcolor{bcolor}{b})})\,\|{\mathbf e}_\theta^{(\textcolor{bcolor}{b})} - {\mathbf e}^{(\textcolor{bcolor}{b})}\|^2$ $\mathcal{L}_{\text{prior}}^{(\textcolor{bcolor}{b})} \gets \tfrac{L'}{2}\big[d_e(\sigma_1^2 - 1 - \log \sigma_1^2) + \alpha_1^2\big]$ $\mathcal{L}^{(\textcolor{bcolor}{b})} \gets
         \frac{1 - R^{(\textcolor{bcolor}{b})}}{1 - p_{\text{rec}}} \mathcal{L}_{\text{diff}}^{(\textcolor{bcolor}{b})}
       + \frac{R^{(\textcolor{bcolor}{b})}}{p_{\text{rec}}} \mathcal{L}_{\text{rec}}^{(\textcolor{bcolor}{b})}
       + \mathcal{L}_{\text{prior}}^{(\textcolor{bcolor}{b})}$ $\mathcal{L}_{\text{BD}} \gets \sum_{b=1}^{B} \mathcal{L}^{(\textcolor{bcolor}{b})}$ $\mathcal{L}_{\text{BD}} \gets \mathcal{L}_{\text{BD}} + \lambda_{\text{susreg}}\, L\, s_\star({\mathbf E})$ $\mathcal{L}_{\text{BD}} \gets \mathcal{L}_{\text{BD}} + \lambda_{\mathrm{rep}}\, L\, s_{\mathrm{rep}}({\mathbf E})$ $\mathcal{L}\gets w_{\text{diff}}\, \mathcal{L}_{\text{BD}} + w_{\text{ar}}\, \mathcal{L}_{\text{ar}}({\mathbf x})$ $\mathcal{L}_{\text{var}} \gets \frac{(1-S)w_{\text{diff}}}{(1-p_{\text{rec}})L'}\sum_{b\,:\,R^{(\textcolor{bcolor}{b})} = 0} (\mathcal{L}_{\text{diff}}^{(\textcolor{bcolor}{b})})^2$ update $\theta$ with $\nabla_\theta \mathcal{L}$ update ${\mathbf E}$ with $\nabla_{{\mathbf E}} \mathcal{L}$ update $(\gamma_0,\gamma_1)$ with $\nabla_{(\gamma_0,\gamma_1)}\mathcal{L}$ update $\psi$ with $\nabla_\psi \mathcal{L}_{\text{var}}$

At training, all $B$ blocks are denoised in a *single* forward pass: the offset block-causal mask of Fig. 2 makes block $b$’s noisy latent attend to the clean prefix ${\mathbf x}^{(\textcolor{bcolor}{<b})}$ and bidirectionally within itself, so a per-block time $t^{(\textcolor{bcolor}{b})}$ and a per-block Horvitz–Thompson coin $R^{(\textcolor{bcolor}{b})}$ cost no extra compute. At inference, the conditional and unconditional branches are likewise packed into one forward as in Fig. 5, so the guidance computation costs slightly more wall-clock time per step (Table 19) at batch size one.

The losses are sequence sums, so per-token embedding penalties carry a factor $L$. For MS-SUSReg, $\lambda_{\text{susreg}}=1$ because $s_{\mathrm{MS}}$ already includes the scale weights. SC-selected sequences stop NELBO gradients to the diffusion embedding and schedule while retaining regularizer gradients. MS-SUSReg balances the $25\%$ SC fraction across each global batch.

We further clarify on the learning of the noise schedule, since its two parts are optimized for two different objectives. The endpoints $\gamma_0, \gamma_1$ enter $\mathcal{L}_{\text{diff}}$ through $\operatorname{SNR}'(t)$ and $(\alpha_t, \sigma_t)$, so they receive an ordinary NELBO gradient and are trained to tighten the bound while the interior shape $\tilde\gamma_\psi$ does not. As noted in Sec. 2, the diffusion term is invariant to it in expectation, so $\nabla_\psi \mathcal{L}$ is zero on average and carries only noise. Following \[44\], $\psi$ is instead trained to minimize the Monte-Carlo variance of the diffusion estimator, which for a mean-invariant estimator reduces to minimizing its second moment $\mathcal{L}_{\text{var}}$ in Algorithm 1. In code, each block’s schedule gradient is scaled by twice its detached mean diffusion loss; reconstruction blocks and SC-selected sequences do not update the shape. Variant-specific optimizer and learning-rate settings are given in Sec. C.1.

prompt ${\mathbf p}$; block size $L'$; commit stride $S \in \{1, \dots, L'\}$ ($S = L'$ recovers plain block decoding, Sec. E.7); total generation length $T_{\text{gen}}$; steps $N$ with discretization $1 = t_0 > t_1 > \cdots > t_N = 0$ (Sec. E.2); guidance weight $w \geq 1$; score temperature $\tau \in (0,1]$; sampler $\in \{\text{DDPM}, \text{DDIM}\}$ ${\mathbf c}\gets {\mathbf p}$; populate the causal KV cache from ${\mathbf p}$; $b \gets 0$ $b \gets b + 1$ ${\mathbf z}_{t_0}^{(\textcolor{bcolor}{b})} \sim \mathcal{N}({\mathbf 0}, {\mathbf I}) \in \mathbb{R}^{L' \times d_e}$, ${\mathbf e}_{\text{sc}} \gets {\mathbf 0}$ $t \gets t_{i-1}$, $s \gets t_i$ $({\mathbf e}_{\mathrm{c}}, {\mathbf e}_{\varnothing}) \gets
           ({\mathbf e}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; {\mathbf c}, {\mathbf e}_{\text{sc}}),\;
                {\mathbf e}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})}, t; \varnothing, {\mathbf 0}))$ ${\mathbf e}_{\text{sc}} \gets {\mathbf e}_{\mathrm{c}}$ $\hat{\mathbf e}_\theta \gets \frac{w}{\tau} {\mathbf e}_{\mathrm{c}} + \frac{1-w}{\tau} {\mathbf e}_{\varnothing}
           + \big(1 - \frac{1}{\tau}\big) \frac{{\mathbf z}_t^{(\textcolor{bcolor}{b})}}{\alpha_t}$ $\hat{\boldsymbol{\epsilon}}_\theta \gets \frac{1}{\sigma_t}({\mathbf z}_t^{(\textcolor{bcolor}{b})} - \alpha_t \hat{\mathbf e}_\theta)$, ${\mathbf z}_s^{(\textcolor{bcolor}{b})} \gets \alpha_s \hat{\mathbf e}_\theta + \sigma_s \hat{\boldsymbol{\epsilon}}_\theta$ $\kappa \gets 1 - {\mathrm{e}}^{\gamma(s) - \gamma(t)}$, ${\boldsymbol{\epsilon}}\sim \mathcal{N}({\mathbf 0}, {\mathbf I})$ ${\mathbf z}_s^{(\textcolor{bcolor}{b})} \gets (1 - \kappa)\frac{\alpha_s}{\alpha_t}{\mathbf z}_t^{(\textcolor{bcolor}{b})}
             + \kappa\,\alpha_s \hat{\mathbf e}_\theta + \sqrt{\kappa(1 - \alpha_s^2)}\,{\boldsymbol{\epsilon}}$ $k_b \gets \min(S,\; T_{\text{gen}} - |{\mathbf r}|)$ ${\mathbf r}^{(\textcolor{bcolor}{b},l)} \gets \argmax_{v} {\mathbf x}_\theta^{l, v}({\mathbf z}_{t_N}^{(\textcolor{bcolor}{b})}, t_N; {\mathbf c}, {\mathbf e}_{\text{sc}})$, $l \in \{1,...,k_b\}$ ${\mathbf c}\gets ({\mathbf c}, {\mathbf r}^{(\textcolor{bcolor}{b})})$; append the KV of ${\mathbf r}^{(\textcolor{bcolor}{b})}$ to the causal cache; discard the tail ${\mathbf r}= ({\mathbf r}^{(1)}, \dots, {\mathbf r}^{(b)})$

The outer loop of Algorithm 2 runs $B := \lceil T_{\text{gen}} / S \rceil$ times, and each window costs $N + 1$ denoiser forward passes ($N$ diffusion steps plus one decoding readout), for a total of $B(N + 1)$ forward passes. The effective NFE per committed token is thus $\approx (N + 1)/S$, see Sec. E.7 for a full compute-vs-quality sweep. Setting $w = 1$ disables CFG, $\tau = 1$ disables ST, and never updating ${\mathbf e}_{\text{sc}}$ (i.e., leaving it as ${\mathbf 0}$) disables SC; each of these recovers a strictly weaker sampler, as shown in Fig. 15.

# C Implementation Details and Additional Results for Pretraining

\[Back to Sec. 3.2 in the main paper.\]

#### Architecture.

Following NLD \[29\], we adopt the transformer architecture of Ministral \[53\]:

- 3B: 26 layers, width 3072, FFN 9216, 32 query and 8 key/value heads (head dimension 128), SwiGLU, RMSNorm, YaRN-scaled rotary embeddings ($\theta = 10^6$), and untied embeddings. This adds up to 3.0B non-embedding and 3.8B total parameters.

- 8B: 34 layers, width 4096, FFN 14336, same 32 query and 8 key/value heads (head dimension 128) and same SwiGLU, RMSNorm, YaRN rotary embeddings and untied embeddings. This adds up to 7.4B non-embedding and 8.5B total parameters.

#### Optimization.

For *Sigma*-*unreg*/*Sigma*-*preg*, $\tilde{\gamma}$ and ${\mathbf E}$ use AdamW with $\beta_1 = 0.9$, $\beta_2 = 0.95$, no weight decay (rows of ${\mathbf E}$ unit-norm), and peak learning rate $\eta_{\text{peak}}=1\times10^{-2}$; $\gamma_0, \gamma_1$ use the same setting but with weight decay $0.1$ \[80\]. For other parameters, we follow NLD and use AdamW with $\beta_1 = 0.9$, $\beta_2 = 0.95$, weight decay $0.1$, and $\eta_{\text{peak}}=1\times10^{-5}$. For all parameters, we use gradient clipping value $1.0$. The learning rate schedule is Warmup-Stable-Decay over 150k steps: $1\%$ linear warmup to $\eta_{\text{peak}}$, constant through step 120k, then exponential decay to $10\%$ of $\eta_{\text{peak}}$.

#### Self-conditioning (SC).

SC injects the model’s own detached clean-embedding prediction into the projected noised input stream with a bias-free, zero-initialized linear layer mapping $\mathbb{R}^{d_e}$ to the hidden width $\mathbb{R}^{d}$: a first pass with ${\mathbf e}_{\text{sc}} = {\mathbf 0}$, then a second pass with $\sqrt{d_e}\,\operatorname{sg}({\mathbf e}_{\text{sc}})$ through that linear layer.

#### Time conditioning.

For diffusion stream, a single $\gamma$ is sampled per block and shared across its tokens. We encode $\gamma$ using fixed sinusoidal features with frequencies $\exp(\mathrm{linspace}(-5,5,32))$, concatenating $[\sin,\cos]$ into 64 dimensions. A bias-free, zero-initialized linear layer projects this encoding to the hidden width, where it is added to the projected noised input.

#### Numerical precision.

Transformer weights and matrix multiplications, including the linear logit heads, use `BF16`; gradient accumulation and communication use `FP32`. The diffusion embedding, noise schedule, gamma endpoints, and input/time/SC projections are stored in `FP32` for MS-SUSReg and `BF16` for *Sigma*-*unreg*/*Sigma*-*preg*. Embedding normalization, corruption, input/time/SC projections, and logit postprocessing compute in `FP32`; projected inputs are cast to `BF16` for the transformer. Schedule arithmetic and NELBO accumulation use `FP64`, following \[30, 80\]. Adam moments and master copies of `BF16` weights are `FP32`. Optimizer state is sharded across data-parallel ranks, except for MS-SUSReg’s replicated schedule and endpoint states.

#### AR regularization.

For training *Sigma*-*unreg*-3B, we searched over $w_{\text{diff}} \in \{0.3, 1.0\}$. Interestingly, when $w_{\text{diff}}=1.0$, adding the AR regularization even improved diffusion PPL (Fig. 3). However, we found that switching to $w_{\text{diff}}=0.3$ at 200B tokens (equivalently, $100\text{k}$ steps) offers the best convergence for both losses (Fig. 3). We thus adopted this schedule ($w_{\text{diff}}=1.0$ for the first $100\text{k}$ steps and $w_{\text{diff}}=0.3$ for the last $50\text{k}$ steps) for all of our *Sigma*-*unreg*-3B/8B and *Sigma*-*preg*-3B/8B models (see Sec. C.1). For *Sigma*-3B/8B, we keep $w_{\text{diff}}=1.0$ all the way through $150\text{k}$ steps for simplicity of the training objective.

## C.1 Learning Regularized Embeddings

\[Back to Sec. 4.3 in the main paper.\]

The central goal for our embedding-regularized model variants is to improve the low-NFE performance and distillability by improving the structure of the embeddings. To this end, we develop the toolbox described in the following: A multiscale variant of Sketched Uniform Spherical Regularization (SUSReg) and a local repulsion loss to combat global and local embedding collapse; a modified Riemannian Adam optimizer step for the embedding table that respects the per-row hyperspherical geometry; a simpler noise schedule parameterization based on Bernstein polynomials that can be trivially initialized to a linear (log-SNR) shape, together with a custom projected optimizer step; and a cosine learning rate schedule for the embeddings to aid their stable learning.

#### Sketched Uniform Spherical Regularization (SUSReg).

To avoid the $V=131072$ embedding vectors in $d_e=16$ dimensional unit sphere being too tightly clustered for accurate decoding (as observed in their low-rank structure in \[80\]), we propose to add an optional regularization term based on SUSReg \[60\] to the embeddings, which regularizes their distribution $p_{\mathbf E}:= \frac{1}{V}\sum_{v=1}^{V}\delta_{{\mathbf e}_v}$ toward $\operatorname{Unif}(\mathbb{S}^{d_e-1})$, the uniform distribution on the unit sphere in $\mathbb{R}^{d_e}$.

For $M$ directions $\mathbf{a}_m\sim\operatorname{Unif}(\mathbb{S}^{d_e-1})$, we compare the empirical characteristic function of each one-dimensional projection, $$\begin{align*}
    \phi_{\mathbf{a}_m}(t) = \frac{1}{V}\sum_v {\mathrm{e}}^{\mathrm{i}t \langle\mathbf{a}_m, {\mathbf e}_v\rangle},
\end{align*}$$ to the target characteristic function of a one-dimensional projection of $\operatorname{Unif}(\mathbb{S}^{d_e-1})$, whose marginal density is known in closed form: $$\begin{align*}
    \phi_{d_e}(t) = \int_{-1}^{1} \cos(t x)\rho_{d_e}(x)\,{\mathrm{d}}x,
    \quad
    \rho_{d_e}(x)
    =\frac{\Gamma(\frac{d_e}{2})}{\sqrt{\pi}\Gamma(\frac{d_e-1}{2})}
    (1-x^2)^{\frac{d_e-3}{2}}{\mathbf 1}_{|x|\le1},
\end{align*}$$ under an Epps–Pulley Gaussian-weighted $L^2$ metric: $$\begin{align}
s({\mathbf E}) := \frac{V}{M}\sum_{m=1}^{M}\int_{-t_{\max}}^{t_{\max}}
\bigl|\phi_{\mathbf{a}_m}(t) - \phi_{d_e}(t)\bigr|^2{\mathrm{e}}^{-t^2/2}\,{\mathrm{d}}t.
\end{align}$$ The multiplier $V$ compensates for the $1/V$ scaling of the expected squared characteristic-function discrepancy under i.i.d. uniform embeddings. We add $\lambda_\text{susreg}s({\mathbf E})$ per token on the diffusion arm, contributing $w_{\mathrm{diff}}\lambda_\text{susreg}s({\mathbf E})$ to the joint objective (Algorithm 1). Plain SUSReg-3B/8B uses $\lambda_\text{susreg}=0.005$, $M=512$ freshly sampled directions, and $P=17$ trapezoidal points over $[-5,5]$. The target characteristic function is cached using 512-point numerical quadrature. The $O(VM(d_e+P))$ cost is negligible relative to the transformer.

![](images/f99ebb918824219276ac03837acd8432bc316c003114a961736b85e2abb309e9.webp)

Figure 10: Density plot of a random <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi mathvariant="double-struck">𝕊</mi><mn>15</mn></msup><mo>→</mo><msup><mi mathvariant="double-struck">𝕊</mi><mn>2</mn></msup></mrow><annotation encoding="application/x-tex">\mathbb{S}^{15} \to \mathbb{S}^2</annotation></semantics></math> Mollweide projection of all learned embeddings living on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi mathvariant="double-struck">𝕊</mi><mn>15</mn></msup><annotation encoding="application/x-tex">\mathbb{S}^{15}</annotation></semantics></math>. The baseline collapses to a small subregion of the 16D space, while SUSReg distributes density more evently, but still contains many concentrated clusters. MS-SUSReg achieves a comparatively much more uniform distribution. Note that while the MS-SUSReg cloud looks uniform in density, it is far from simple random initialization, see the conceptual hierarchical clustering shown in Fig. 11. The PCA effective dimensions of three embedding matrices at 150k steps are <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>3.4008</mn><mo>,</mo><mn>15.9593</mn><mo>,</mo><mn>15.9986</mn></mrow><annotation encoding="application/x-tex">3.4008,15.9593,15.9986</annotation></semantics></math>, respectively.

![](images/565a89362f98a659b2f42658f19580b6a47e050244c842d5796590502beff58e.webp)

Figure 11: Dendrogram on a set of single-token example words, constructed by bottom-up average-linkage clustering of the selected unit-normalized embedding rows in the 3B model variants (Unregularized baseline, SUSReg, MS-SUSReg), using Euclidean distances, with the cluster merge distance shown on the y-axis. Each shown word represents the lowercase token form prefixed by a single space, e.g., `" dog"`. **Top:** The unregularized embedding table exhibits very low clustering distances, consistent with subspace collapse, and also contains some counterintuitive clusterings that mix categories. **Middle:** The SUSReg run greatly improves upon both issues, but most merges still occur at low distances and some unusual groupings (train, plum) remain. **Bottom:** The MS-SUSReg run exhibits the cleanest clustering in this example, corresponding well to natural categories, and also shows larger merge distances already at lower levels of the hierarchy.

#### Multiscale-SUSReg (MS-SUSReg).

The SUSReg regularizer Eq. 7 contains the Gaussian kernel ${\mathrm{e}}^{-t^2/2}$, which corresponds to a specific low-pass weighting of the frequencies in the compared characteristic functions. This means the loss is more sensitive to larger-scale structural mismatches (global uniformity) than to the finer scales (local clustering). We generalize this by introducing a kernel width parameter $\beta > 0$: $$\begin{align}
s_\beta({\mathbf E}) &:=
\frac{V}{M}\sum_{m=1}^{M}\int_{-\beta t_{\max}}^{\beta t_{\max}} \frac{1}{\beta}
\bigl|\phi_{\mathbf{a}_m}(t) - \phi_{d_e}(t)\bigr|^2{\mathrm{e}}^{-t^2/(2\beta^2)}\,{\mathrm{d}}t
\\ &= \frac{V}{M}\sum_{m=1}^{M}\int_{-t_{\max}}^{t_{\max}}
\bigl|\phi_{\mathbf{a}_m}(\beta u) - \phi_{d_e}(\beta u)\bigr|^2{\mathrm{e}}^{-u^2/2}\,{\mathrm{d}}u
\end{align}$$ where the second form is from a simple change of variables with $u=t/\beta$. The original SUSReg loss Eq. 7 corresponds to $\beta=1$. To regularize both the global and the local structure, we can then sum $K$ loss terms like Eq. 8 with different weights $w_k$ and kernel widths $\beta_k$: $$\begin{align}
s_{\mathrm{MS}}({\mathbf E}) :=
\frac{V}{M}\sum_{m=1}^{M} \sum_{k=1}^K w_k \int_{-t_{\max}}^{t_{\max}}
\bigl|\phi_{\mathbf{a}_m}(\beta_k t) - \phi_{d_e}(\beta_k t)\bigr|^2{\mathrm{e}}^{-t^2/2}\,{\mathrm{d}}t
\end{align}$$ which we call the *Multiscale-SUSReg* (MS-SUSReg) loss. Its scale weights $w_k$ are absolute coefficients: the per-token objective contains $w_{\mathrm{diff}}s_{\mathrm{MS}}({\mathbf E})$, without an additional SUSReg multiplier. Each bandwidth uses $P_k=1+\lceil\beta_k(P-1)\rceil$ quadrature points to preserve frequency resolution: 17 and 257 points for $\beta=1$ and $16$. The scales share $M=512$ random directions and embedding projections, use $t_{\max}=5$, and are active from step zero. Cached targets give a total cost of $O(VM(d_e+\sum_k P_k))$.

#### Local repulsion regularization.

MS-SUSReg encourages distributional uniformity through sampled projections, but does not explicitly enforce separation between individual embedding pairs. Nearly coincident embeddings can therefore remain difficult to distinguish under diffusion noise. To address this directly, we add a local separation penalty related to maximum hyperspherical separation \[51\]. Namely, we add a per-token weighted loss term $w_{\mathrm{diff}}\lambda_{\mathrm{rep}}s_{\mathrm{rep}}({\mathbf E})$, where $$\begin{align}
s_{\mathrm{rep}}({\mathbf E}) := \frac{1}{2V}\sum_{u<v}\max\{0,r-\|{\mathbf e}_u-{\mathbf e}_v\|_2\}^2
\end{align}$$ penalizes pairwise chord distances below an exclusion radius $r$. We set $r=\max\{\sqrt{2(1-c)},2\Phi^{-1}(1-p){\mathrm{e}}^{\gamma_0/2}\}$, where $\Phi$ is the standard normal CDF, and $c=0.9995$, $p=0.01$, and $\lambda_{\mathrm{rep}}=20$. Unlike maximum hyperspherical separation, which maximizes the smallest pairwise distance, our penalty acts on all pairs within $r$. The adaptive term depending on $\gamma_0$ defines a target separation corresponding to a per-competitor confusion probability of $p$ under the diffusion forward marginal distribution at the minimum noise level $\gamma_0$. We disable gradients through $r$ here so this loss only affects the embeddings and not $\gamma_0$. We evaluate all unordered pairs in tiles across data-parallel workers without storing the full pairwise matrix. Both embedding regularizers act from step zero, including on SC-selected sequences, and are excluded from reported NELBO/perplexity.

#### Riemannian Adam step.

Since the effective embeddings have unit norm, their geometry depends only on their directions. The naive embedding representation, which normalizes each unconstrained row on the fly when used, creates a per-row dependence of the effective learning rate on arbitrary underlying pre-normalization row norms. We find that these row norms grow over training, resulting in an uncontrolled LR decay on the embedding rows. With the following Riemannian Adam step, we optimize the embedding rows directly on the sphere to make every update respect the on-sphere constraint and avoid this uncontrolled influence on the embedding LR. For each row ${\mathbf e}_v$, we project its total training-loss gradient $\mathbf{g}_v$ onto the tangent space at ${\mathbf e}_v$ as $\mathbf{g}_v^\perp=\mathbf{g}_v-\langle\mathbf{g}_v,{\mathbf e}_v\rangle{\mathbf e}_v$. Similar to \[7\], we adapt the step size separately for each embedding vector. We apply a bias-corrected on-manifold Adam variant using a tangent first moment and one scalar second moment per row, estimated from $\|\mathbf{g}_v^\perp\|_2^2/d_e$. This scalar second moment rescales all tangent directions equally. After the update, we project the row back onto the sphere by normalization and parallel-transport the first moment along the shortest spherical geodesic to the new tangent space, preserving momentum as the embedding direction changes.

#### Projected noise-schedule updates.

Our main regularized model (*Sigma*-3B/8B) uses a degree-32 Bernstein polynomial for the noise schedule shape with increments $\psi_i\ge10^{-3}/32$, $\sum_i\psi_i=1$: $$\begin{align*}
\tilde\gamma_\psi(t) &= \sum_{j=0}^{32} c_j \binom{32}{j}t^j(1-t)^{32-j}, \qquad c_0=0, \quad c_j=\sum_{i=1}^{j}\psi_i.
\end{align*}$$ Initializing $\psi_i=1/32$ gives a linear schedule. Adam updates on the variance objective are projected onto this simplex; endpoint AdamW updates use weight decay $0.1$ and enforce $\gamma_1-\gamma_0\ge10^{-3}$. The embedding and shape have no weight decay. All three groups use Adam coefficients $(\beta_1,\beta_2)=(0.9,0.95)$ and $\epsilon=10^{-8}$.

#### Training details for the regularized models.

*For the plain SUSReg ablation models (*Sigma*-*preg*-3B/8B):*[^3] we add the described SUSReg loss in Eq. 7 and freeze the embeddings and schedule parameters after 100k steps, but otherwise follow the original model’s training recipe including the change to $w_{\mathrm{diff}} = 0.3$ at 100k steps. *For MS-SUSReg (*Sigma*-3B/8B):* we use $(\beta_1,w_1)=(1,10^{-2})$, $(\beta_2,w_2)=(16,10^{-4})$, and repulsion weight $\lambda_{\mathrm{rep}}=20$. The embedding uses Riemannian Adam; the schedule uses the projected updates above. Their learning rates warm up to $3\times10^{-3}$ over 1.5k steps, decay by cosine to $10^{-4}$ at 30k, remain constant through 120k, then follow WSD decay to $10^{-5}$ at 150k. Embeddings and schedules remain trainable throughout, with $w_{\mathrm{diff}}=1$. Global gradient-norm clipping is 3 for 3B and 1 for 8B.

#### Full pretrained results for all three variants.

Table 6 reports the six generative reasoning tasks of Table 1 and Table 2 for all three pretrained variants at both scales. In diffusion mode, plain SUSReg is roughly neutral against *Sigma*-*unreg* at DDPM-256 but gains $1.40$ (3B) and $0.79$ (8B) average points at DDIM-32, consistent with our hypothesis that uniform embeddings mainly buy robustness to coarse discretization; MS-SUSReg improves on both at every operating point and scale.

|  | **Math** | **Coding** |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-7 Method | GSM8K | Minerva Math | HumanEval | HumanEval+ | MBPP | MBPP+ | Avg. |
| **3B models** |  |  |  |  |  |  |  |
| AR initialization | 83.70 | 66.28 | 51.22 | 48.78 | 60.60 | 77.78 | 64.73 |
| 1-8 *AR mode* |  |  |  |  |  |  |  |
| Nemotron-Labs-Diffusion-3B | **83.78** | 65.06 | 53.05 | 47.56 | **60.80** | **78.84** | 64.85 |
| *Sigma*-*unreg*-3B | 83.40 | 65.10 | **57.32** | **51.83** | 59.00 | 76.19 | **65.47** |
| *Sigma*-*preg*-3B | 82.18 | **65.64** | 53.66 | 49.39 | 60.00 | 77.78 | 64.77 |
| *Sigma*-3B | 81.20 | 63.98 | 51.83 | 48.17 | 56.80 | 75.66 | 62.94 |
| 1-8 *Diffusion mode* |  |  |  |  |  |  |  |
| Nemotron-Labs-Diffusion-3B | 83.40 | 63.96 | 56.10 | 53.05 | 57.60 | **74.34** | 64.74 |
| *Sigma*-*unreg*-3B |  |  |  |  |  |  |  |
| DDPM $256$ steps/block ($w{=}2,\tau{=}0.1$) | 84.50<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 64.60<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | **59.45**<sub><span style="color: gray"> ($\pm$ 1.30)</span></sub> | **53.84**<sub><span style="color: gray"> ($\pm$ 1.29)</span></sub> | 52.32<sub><span style="color: gray"> ($\pm$ 0.73)</span></sub> | 71.32<sub><span style="color: gray"> ($\pm$ 0.91)</span></sub> | 64.34 |
| DDIM $32$ steps/block ($w{=}3,\tau{=}0.3$) | 81.91<sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | 62.76<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 56.59<sub><span style="color: gray"> ($\pm$ 1.31)</span></sub> | 50.67<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 47.26<sub><span style="color: gray"> ($\pm$ 0.46)</span></sub> | 63.49<sub><span style="color: gray"> ($\pm$ 0.77)</span></sub> | 60.45 |
| *Sigma*-*preg*-3B |  |  |  |  |  |  |  |
| DDPM $256$ steps/block ($w{=}3,\tau{=}0.2$) | 84.61<sub><span style="color: gray"> ($\pm$ 0.20)</span></sub> | 63.82<sub><span style="color: gray"> ($\pm$ 0.39)</span></sub> | 56.59<sub><span style="color: gray"> ($\pm$ 1.38)</span></sub> | 50.43<sub><span style="color: gray"> ($\pm$ 1.02)</span></sub> | 56.34<sub><span style="color: gray"> ($\pm$ 0.70)</span></sub> | 73.52<sub><span style="color: gray"> ($\pm$ 0.99)</span></sub> | 64.22 |
| DDIM $32$ steps/block ($w{=}4,\tau{=}0.4$) | 83.17<sub><span style="color: gray"> ($\pm$ 0.30)</span></sub> | 63.28<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | 55.24<sub><span style="color: gray"> ($\pm$ 1.36)</span></sub> | 50.91<sub><span style="color: gray"> ($\pm$ 0.99)</span></sub> | 51.64<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 66.88<sub><span style="color: gray"> ($\pm$ 0.29)</span></sub> | 61.85 |
| *Sigma*-3B |  |  |  |  |  |  |  |
| DDPM $256$ steps/block ($w{=}3,\tau{=}0.1$) | **85.57**<sub><span style="color: gray"> ($\pm$ 0.29)</span></sub> | **64.98**<sub><span style="color: gray"> ($\pm$ 0.19)</span></sub> | 57.26<sub><span style="color: gray"> ($\pm$ 0.82)</span></sub> | **53.84**<sub><span style="color: gray"> ($\pm$ 0.55)</span></sub> | **58.00**<sub><span style="color: gray"> ($\pm$ 0.43)</span></sub> | 73.62<sub><span style="color: gray"> ($\pm$ 0.51)</span></sub> | **65.55** |
| DDIM $32$ steps/block ($w{=}3,\tau{=}0.3$) | 84.48<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 64.52<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 55.37<sub><span style="color: gray"> ($\pm$ 1.28)</span></sub> | 51.71<sub><span style="color: gray"> ($\pm$ 1.23)</span></sub> | 53.00<sub><span style="color: gray"> ($\pm$ 0.34)</span></sub> | 71.30<sub><span style="color: gray"> ($\pm$ 0.45)</span></sub> | 63.40 |
| **8B models** |  |  |  |  |  |  |  |
| AR initialization | 85.90 | 69.18 | 59.15 | 53.05 | 68.20 | 83.33 | 69.80 |
| 1-8 *AR mode* |  |  |  |  |  |  |  |
| Nemotron-Labs-Diffusion-8B | **88.25** | 66.00 | **60.37** | **53.05** | **68.20** | **82.54** | **69.73** |
| *Sigma*-*unreg*-8B | 86.88 | 66.72 | 51.83 | 48.78 | 64.00 | 80.95 | 66.53 |
| *Sigma*-*preg*-8B | 86.66 | **66.92** | 53.66 | 50.00 | 63.80 | 79.63 | 66.78 |
| *Sigma*-8B | 84.84 | 65.18 | 56.10 | 52.44 | 63.80 | **82.54** | 67.48 |
| 1-8 *Diffusion mode* |  |  |  |  |  |  |  |
| Nemotron-Labs-Diffusion-8B | 87.26 | 65.16 | 62.80 | 57.32 | **67.00** | **81.75** | 70.22 |
| *Sigma*-*unreg*-8B |  |  |  |  |  |  |  |
| DDPM $256$ steps/block ($w{=}2,\tau{=}0.1$) | **89.07**<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | **67.47**<sub><span style="color: gray"> ($\pm$ 0.20)</span></sub> | 61.40<sub><span style="color: gray"> ($\pm$ 1.73)</span></sub> | 57.44<sub><span style="color: gray"> ($\pm$ 1.62)</span></sub> | 64.78<sub><span style="color: gray"> ($\pm$ 0.54)</span></sub> | 77.83<sub><span style="color: gray"> ($\pm$ 0.72)</span></sub> | 69.67 |
| DDIM $32$ steps/block ($w{=}3,\tau{=}0.3$) | 87.78<sub><span style="color: gray"> ($\pm$ 0.33)</span></sub> | 67.13<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | 58.54<sub><span style="color: gray"> ($\pm$ 1.04)</span></sub> | 53.17<sub><span style="color: gray"> ($\pm$ 1.27)</span></sub> | 59.54<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 74.15<sub><span style="color: gray"> ($\pm$ 0.43)</span></sub> | 66.72 |
| *Sigma*-*preg*-8B |  |  |  |  |  |  |  |
| DDPM $256$ steps/block ($w{=}3,\tau{=}0.2$) | 88.61<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 66.40<sub><span style="color: gray"> ($\pm$ 0.17)</span></sub> | 63.54<sub><span style="color: gray"> ($\pm$ 1.39)</span></sub> | 58.23<sub><span style="color: gray"> ($\pm$ 1.02)</span></sub> | 63.28<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 77.49<sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> | 69.59 |
| DDIM $32$ steps/block ($w{=}4,\tau{=}0.4$) | 87.60<sub><span style="color: gray"> ($\pm$ 0.25)</span></sub> | 66.04<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 61.04<sub><span style="color: gray"> ($\pm$ 1.04)</span></sub> | 55.67<sub><span style="color: gray"> ($\pm$ 0.88)</span></sub> | 60.34<sub><span style="color: gray"> ($\pm$ 0.37)</span></sub> | 74.34<sub><span style="color: gray"> ($\pm$ 0.46)</span></sub> | 67.51 |
| *Sigma*-8B |  |  |  |  |  |  |  |
| DDPM $256$ steps/block ($w{=}3,\tau{=}0.1$) | 88.57<sub><span style="color: gray"> ($\pm$ 0.12)</span></sub> | 66.72<sub><span style="color: gray"> ($\pm$ 0.16)</span></sub> | 65.12<sub><span style="color: gray"> ($\pm$ 1.22)</span></sub> | 60.61<sub><span style="color: gray"> ($\pm$ 1.15)</span></sub> | 65.74<sub><span style="color: gray"> ($\pm$ 0.44)</span></sub> | 80.19<sub><span style="color: gray"> ($\pm$ 0.76)</span></sub> | **71.16** |
| DDIM $32$ steps/block ($w{=}3,\tau{=}0.3$) | 88.48<sub><span style="color: gray"> ($\pm$ 0.14)</span></sub> | 65.91<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | **65.37**<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | **60.91**<sub><span style="color: gray"> ($\pm$ 0.74)</span></sub> | 62.68<sub><span style="color: gray"> ($\pm$ 0.30)</span></sub> | 77.72<sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | 70.18 |

Table 6: **Pass@$1$ accuracy of all three pretrained *Sigma* variants at 3B and 8B.** Same six generative reasoning tasks, harness, and operating points as Table 1 and Table 2. *Sigma* diffusion rows are mean (over $10$ sampling lanes) $\pm$ two standard errors. **Bold** marks the best value per task within each mode and model size.

## C.2 Ablation Study: MDLM Initialization for Pretraining

\[Back to Sec. 3.2 in the main paper.\]

All *Sigma* models featured in our main results are warm-started from an AR checkpoint (“AR initialization” in Table 1) and then trained for $300$B tokens under the joint diffusion + AR objective (Sec. 3.2.2). We ablate that choice against a masked diffusion language model (MDLM) warm start: identical $300$B-token recipe, run instead from the released Nemotron-Labs-Diffusion-3B checkpoint of \[29\], which is our main baseline in Table 1. All other knobs are held fixed.

![](images/e3060b392462108ed334526f1218453b30ffa2c3796baeb84954bf43ec8f6de1.webp)

Figure 12a: Validation Loss (AR)

![](images/8cd63396857369f0febf7cf00ccb1556e95fca6eae9a90386e1ced3ff176d1c1.webp)

Figure 12b: Validation Loss (Diffusion)

<figcaption>Figure 12: <strong>Pretraining <em>Sigma</em>-<em>unreg</em>-3B</strong> with block size 32 and AR regularization from AR initialization (AR init) and from MDLM initialization (MDLM init). PPL for AR stream (a) and diffusion stream (b) are computed using <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="script">ℒ</mi><mtext mathvariant="normal">ar</mtext></msub><mo stretchy="false" form="prefix">(</mo><mi mathvariant="bold-italic">𝒙</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\mathcal{L}_{\text{ar}}({\mathbf x})</annotation></semantics></math> Eq. 6 and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="script">ℒ</mi><mtext mathvariant="normal">BD</mtext></msub><mo stretchy="false" form="prefix">(</mo><mi mathvariant="bold-italic">𝒙</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\mathcal{L}_{\text{BD}}({\mathbf x})</annotation></semantics></math> Eq. 3, respectively. MDLM initialization has an initial advantage that dies off during learning rate decay.</figcaption>
</figure>

#### Evaluation setup.

In Table 7, we evaluate the performance of the two trained *Sigma*-*unreg*-3B models at the two CFG–ST configurations of Table 1, both with SC enabled: DDPM ($256$ steps, EDM $\rho=7$ schedule, $w = 2$, $\tau = 0.1$) and DDIM ($32$ steps, uniform-$\gamma$ schedule, $w = 3$, $\tau = 0.3$). Numbers are mean $\pm$ two standard errors over $10$ sampling lanes, forming a $95\%$ confidence interval of the mean.

| Sampler | Init | GSM8K | Minerva Math | HumanEval | HumanEval+ | MBPP | MBPP+ | Avg. |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  | AR | 84.50<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 64.60<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 59.45<sub><span style="color: gray"> ($\pm$ 1.30)</span></sub> | 53.84<sub><span style="color: gray"> ($\pm$ 1.29)</span></sub> | 52.32<sub><span style="color: gray"> ($\pm$ 0.73)</span></sub> | 71.32<sub><span style="color: gray"> ($\pm$ 0.91)</span></sub> | 64.34 |
| DDPM ($256$ steps, $w{=}2,\tau{=}0.1$) | MDLM | 84.45<sub><span style="color: gray"> ($\pm$ 0.35)</span></sub> | 65.37<sub><span style="color: gray"> ($\pm$ 0.12)</span></sub> | 57.13<sub><span style="color: gray"> ($\pm$ 1.05)</span></sub> | 52.87<sub><span style="color: gray"> ($\pm$ 1.35)</span></sub> | 55.56<sub><span style="color: gray"> ($\pm$ 0.65)</span></sub> | 72.62<sub><span style="color: gray"> ($\pm$ 0.56)</span></sub> | 64.67 |
|  | $\Delta$ | -0.05 | +0.77 | -2.32 | -0.97 | +3.24 | +1.30 | +0.33 |
|  | AR | 81.91<sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | 62.76<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 56.59<sub><span style="color: gray"> ($\pm$ 1.31)</span></sub> | 50.67<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 47.26<sub><span style="color: gray"> ($\pm$ 0.46)</span></sub> | 63.49<sub><span style="color: gray"> ($\pm$ 0.77)</span></sub> | 60.45 |
| DDIM ($32$ steps, $w{=}3,\tau{=}0.3$) | MDLM | 83.71<sub><span style="color: gray"> ($\pm$ 0.17)</span></sub> | 64.23<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 52.99<sub><span style="color: gray"> ($\pm$ 0.59)</span></sub> | 50.18<sub><span style="color: gray"> ($\pm$ 0.68)</span></sub> | 51.24<sub><span style="color: gray"> ($\pm$ 0.51)</span></sub> | 67.46<sub><span style="color: gray"> ($\pm$ 0.58)</span></sub> | 61.64 |
|  | $\Delta$ | +1.80 | +1.47 | -3.60 | -0.49 | +3.98 | +3.97 | +1.19 |

Table 7: **Diffusion initialization ablation for *Sigma*-*unreg*-3B pretraining.** Same six generative reasoning tasks as Table 1. The *AR init* rows are copied verbatim from Table 1. The *MDLM init* rows use the same $300$B-token training recipe but warm-started from the Nemotron-Labs-Diffusion-3B checkpoint of \[29\]. $\Delta =$ MDLM $-$ AR. All metrics are mean $\pm$ two standard errors over $10$ sampling lanes. **Avg.** is the unweighted mean over the six tasks.

#### Results.

MDLM initialization has a small but consistent win on average at both configurations, but the sign of the change is task-dependent rather than uniform. MBPP and MBPP+ strongly favor MDLM initialization, while HumanEval and HumanEval+ show opposite trends.

# D Implementation Details and Additional Results for Likelihood-based Benchmarks

\[Back to Sec. 3.2 in the main paper.\]

| Method | ARC-e | ARC-c | HellaSwag | PIQA | WinoGrande | MMLU | Avg. |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| *Chance* | *25.00* | *25.00* | *25.00* | *50.00* | *50.00* | *25.00* | *33.33* |
| AR initialization | **80.39** | **57.42** | **71.74** | 78.18 | **70.64** | **70.74** | **71.52** |
| *AR mode* |  |  |  |  |  |  |  |
| Nemotron-Labs-Diffusion-3B | 78.70 | <u>55.46</u> | <u>70.39</u> | <u>**78.24**</u> | <u>70.32</u> | <u>69.61</u> | <u>70.46</u> |
| ***Sigma*-*unreg*-3B (Ours)** | <u>79.29</u> | 55.29 | 69.98 | 77.64 | 69.46 | 68.50 | 70.03 |
| *Diffusion mode* |  |  |  |  |  |  |  |
| Nemotron-Labs-Diffusion-3B | 78.07 | 52.99 | 64.90 | <u>73.78</u> | 68.75 | <u>69.70</u> | 68.03 |
| ***Sigma*-*unreg*-3B (Ours)** | <u>78.96</u> | <u>54.61</u> | <u>65.64</u> | 73.61 | <u>69.93</u> | 67.66 | <u>68.40</u> |

Table 8: **Likelihood-based multiple-choice benchmarks (3B).** Accuracy (%) per task. *AR mode* ranks candidates with the AR likelihood from the AR stream; *diffusion mode* ranks them by the variational bound of the diffusion stream: Eq. 12 for *Sigma*, the count-based masked diffusion NELBO Eq. 14 for Nemotron-Labs-Diffusion. <u>Underline</u>: the best within each mode. **Bold**: the best value across all methods.

| Method | ARC-e | ARC-c | HellaSwag | PIQA | WinoGrande | MMLU | Avg. |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| *Chance* | *25.00* | *25.00* | *25.00* | *50.00* | *50.00* | *25.00* | *33.33* |
| AR initialization | **83.80** | **61.52** | **77.05** | 80.03 | **76.48** | **76.84** | **75.95** |
| *AR mode* |  |  |  |  |  |  |  |
| Nemotron-Labs-Diffusion-8B | <u>82.32</u> | 59.73 | <u>76.09</u> | 79.76 | 75.93 | <u>74.88</u> | 74.78 |
| ***Sigma*-*unreg*-8B (Ours)** | 82.28 | <u>60.67</u> | 75.70 | <u>**80.41**</u> | <u>**76.48**</u> | 74.58 | <u>75.02</u> |
| *Diffusion mode* |  |  |  |  |  |  |  |
| Nemotron-Labs-Diffusion-8B | 80.81 | <u>58.62</u> | <u>71.47</u> | <u>77.31</u> | 73.88 | <u>76.01</u> | <u>73.02</u> |
| ***Sigma*-*unreg*-8B (Ours)** | <u>80.85</u> | 58.19 | 69.03 | 76.44 | <u>75.22</u> | 73.96 | 72.28 |

Table 9: **Likelihood-based multiple-choice benchmarks (8B).** Accuracy (%) per task. *AR mode* ranks candidates with the AR likelihood from the AR stream; *diffusion mode* ranks them by the variational bound of the diffusion stream: Eq. 12 for *Sigma*, the count-based masked diffusion NELBO Eq. 14 for Nemotron-Labs-Diffusion. <u>Underline</u>: the best within each mode. **Bold**: the best value across all methods.

#### Benchmarks.

We evaluate on ARC-e/c \[20\], HellaSwag \[85\], PIQA \[8\], WinoGrande \[67\], and MMLU \[33\]. These benchmarks score a candidate response ${\mathbf r}$ against a prompt ${\mathbf p}$ by comparing $\log p_\theta({\mathbf r}\mid {\mathbf p})$ across candidates. Per Open LLM Leaderboard convention, we report the plain likelihood on WinoGrande and MMLU, and the likelihood normalized by character length on the other four tasks which are length-varying.

#### Scoring our continuous method.

*Sigma* does not give likelihood in closed form, but a surrogate based on the NELBO: taking the prompt as the clean prefix and the candidate as the block to be denoised, and then applying Eq. 4 verbatim with ${\mathbf p}$ as ${\mathbf x}^{(\textcolor{bcolor}{<b})}$ and ${\mathbf r}$ as ${\mathbf x}^{(\textcolor{bcolor}{b})}$: $$\begin{align}
    - \log p_\theta({\mathbf r}\mid {\mathbf p}) \leq 
    \mathcal{L}_{\text{NELBO}}({\mathbf r}; {\mathbf p}) &= \operatorname{KL}(q({\mathbf z}_1 \mid {\mathbf r}) \,\|\, p({\mathbf z}_1)) + \E_{q({\mathbf z}_0 \mid {\mathbf r})}\big[{\textstyle\sum}_{l=1}^{|{\mathbf r}|}
    - \log \langle {\mathbf x}_\theta^l({\mathbf z}_0, 0; {\mathbf p}), {\mathbf r}^{l} \rangle\big] \\
    & -\tfrac{1}{2}\ \E_{t\sim\operatorname{Unif}[0,1]}\E_{q({\mathbf z}_t \mid {\mathbf r})}[\operatorname{SNR}'(t) \| {\mathbf e}_\theta({\mathbf z}_t, t; {\mathbf p}) - {\mathbf e}\|^2].
\end{align}$$

In practice, we evaluate Eq. 12 with $128$ stratified samples $t_k = \frac{k+u}{128}$, $k = 0, \dots, 127$, $u \sim \operatorname{Unif}[0,1]$ and $8$ reconstruction samples.

#### Scoring the masked baseline via count-based NELBO.

We first give a brief introduction of masked diffusion models \[65, 70, 63\]. There, the latent ${\mathbf z}_t \in \mathcal{V}^L$ is a partially masked token sequence: each position is independently kept clean with probability $1-t$ or replaced by the mask token ${\mathbf m}$ with probability $t$. The denoiser ${\mathbf x}_\theta({\mathbf z}_t) \in (\Delta^V)^L \subset \mathbb{R}^{L\times V}$ returns a categorical distribution over clean tokens at each position; one can prove that it needs not to take time argument as $t$ carries no information about ${\mathbf x}$ beyond what ${\mathbf z}_t$ already reveals \[63\]. The resulting NELBO is a $\frac{1}{t}$-weighted cross entropy over the masked positions only.

Let ${\mathbf p}$ be the prompt and ${\mathbf r}$ be a candidate response. We generate the masked states by the *mask set*, instead of randomly masking each position with probability $t$: for $M \subseteq \{1, \dots, L_{\mathbf r}\}$, where $L_{\mathbf r}:= |{\mathbf r}|$, we obtain ${\mathbf z}_M$ from masking indices in $M$ of ${\mathbf r}$, and denote $C(M) := \sum_{l \in M} -\log \langle {\mathbf x}_\theta^l({\mathbf z}_M; {\mathbf p}),\, {\mathbf r}^l \rangle$ their cross entropy. Conditioning that bound on ${\mathbf p}$ and integrating $t$ out yields an average over the *number* of masked tokens \[63, 61\]: $$\begin{align}
    - \log p_\theta({\mathbf r}\mid {\mathbf p}) \;\leq\; \mathcal{L}_{\text{MDLM}}({\mathbf r}; {\mathbf p})
    &\;=\; \E_{t \sim \operatorname{Unif}[0,1]} \Big[\frac{1}{t}\,
    \E_{M \sim \mathrm{Ber}(t)^{\otimes L_{\mathbf r}}} C(M) \Big]  \\
    &\;=\; \E_{n \sim \operatorname{Unif}\{1, \ldots, L_{\mathbf r}\}} \Big[ \frac{L_{\mathbf r}}{n}\,
    \E_{M \sim \operatorname{Unif}\binom{[L_{\mathbf r}]}{n}} C(M) \Big],
\end{align}$$ where $\binom{[L_{\mathbf r}]}{n}$ means the set of all $n$-element subsets of $[L_{\mathbf r}]:=\{1,2,...,L_{\mathbf r}\}$. Eq. 14 is a Rao–Blackwellized low-variance estimator of Eq. 13, manifested in the following three major differences: *(i)* The $\frac1t$ weight becomes $\frac{L_{\mathbf r}}{n} \leq L_{\mathbf r}$, so rare small-$t$ draws that leave one or two masked tokens would not cause the variance of the estimator to blow up. *(ii)* Bernoulli masking leaves ${\mathbf r}$ wholly unmasked with probability $(1-t)^{L_{\mathbf r}}$, which may be common for short responses and wastes a forward pass, while the $n \geq 1$ constraint avoids this. *(iii)* As $n$ is finite, we can similarly use stratified sampling as the $t$-grid above, spreading counts evenly over $\{1, \ldots, L_{\mathbf r}\}$ from one uniform offset, so every batch covers all masking rates.

In practice, we use Eq. 14 with $128$ low-discrepancy draws $n_k$ and standard random sampling for $M_k$ for Nemotron-Labs-Diffusion \[29\] in Table 8 and Table 9. On MMLU candidates are single tokens, so $L_{\mathbf r}= n = 1$ and Eq. 14 is exact after one forward pass, while Eq. 13 would still be averaging $\frac1t$. We found Eq. 14 to work better than Eq. 13 in early experiments.

#### Length generalization.

Diffusion training denoises blocks of exactly $L'$ tokens from packed sequences of length $L$, whereas candidates are typically short and occasionally longer than $L'$. For each $({\mathbf p}, {\mathbf r})$ pair, we apply causal attention over ${\mathbf p}$ and bidirectional attention over ${\mathbf r}$, assuming that the bidirectional attention can generalize to response length other than $L'$. The attention map follows the conditional branch in Fig. 5.

# E Implementation Details and Additional Results for Inference

\[Back to Sec. 4 and Sec. 5 in the main paper.\]

|  | **Math** | **Coding** |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-7 Method (Diffusion Mode) | GSM8K | Minerva Math | HumanEval | HumanEval+ | MBPP | MBPP+ | Avg. | $\Delta$ Avg. |
| Nemotron-Labs-Diffusion-3B | 83.40 | 63.96 | 56.10 | 53.05 | **57.60** | **74.34** | 64.74 |  |
| *DDIM 256 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-3B ($w{=}3,\tau{=}0.2$) | 84.18<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 64.00<sub><span style="color: gray"> ($\pm$ 0.14)</span></sub> | **<u>60.24</u>**<sub><span style="color: gray"> ($\pm$ 0.84)</span></sub> | <u>54.02</u><sub><span style="color: gray"> ($\pm$ 0.80)</span></sub> | 51.02<sub><span style="color: gray"> ($\pm$ 0.42)</span></sub> | 69.79<sub><span style="color: gray"> ($\pm$ 0.16)</span></sub> | 63.88 |  |
| *Sigma*-*preg*-3B ($w{=}3,\tau{=}0.2$) | 84.12<sub><span style="color: gray"> ($\pm$ 0.14)</span></sub> | 63.68<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 57.32<sub><span style="color: gray"> ($\pm$ 0.67)</span></sub> | 52.20<sub><span style="color: gray"> ($\pm$ 0.74)</span></sub> | 56.08<sub><span style="color: gray"> ($\pm$ 0.39)</span></sub> | 72.65<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 64.34 | +0.46 |
| *Sigma*-3B ($w{=}3,\tau{=}0.1$) | <u>85.73</u><sub><span style="color: gray"> ($\pm$ 0.10)</span></sub> | <u>**64.74**</u><sub><span style="color: gray"> ($\pm$ 0.16)</span></sub> | 55.43<sub><span style="color: gray"> ($\pm$ 0.53)</span></sub> | 52.87<sub><span style="color: gray"> ($\pm$ 0.62)</span></sub> | <u>57.40</u><sub><span style="color: gray"> ($\pm$ 0.19)</span></sub> | <u>72.04</u><sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | <u>64.70</u> | +0.82 |
| *DDIM 128 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-3B ($w{=}3,\tau{=}0.2$) | 83.78<sub><span style="color: gray"> ($\pm$ 0.11)</span></sub> | 64.01<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | <u>59.15</u><sub><span style="color: gray"> ($\pm$ 0.68)</span></sub> | 53.23<sub><span style="color: gray"> ($\pm$ 0.91)</span></sub> | 50.92<sub><span style="color: gray"> ($\pm$ 0.26)</span></sub> | 68.49<sub><span style="color: gray"> ($\pm$ 0.37)</span></sub> | 63.26 |  |
| *Sigma*-*preg*-3B ($w{=}3,\tau{=}0.1$) | 84.64<sub><span style="color: gray"> ($\pm$ 0.16)</span></sub> | 63.50<sub><span style="color: gray"> ($\pm$ 0.11)</span></sub> | 57.56<sub><span style="color: gray"> ($\pm$ 0.39)</span></sub> | 51.77<sub><span style="color: gray"> ($\pm$ 0.58)</span></sub> | <u>55.84</u><sub><span style="color: gray"> ($\pm$ 0.17)</span></sub> | 72.62<sub><span style="color: gray"> ($\pm$ 0.38)</span></sub> | 64.32 | +1.06 |
| *Sigma*-3B ($w{=}3,\tau{=}0.2$) | <u>**85.84**</u><sub><span style="color: gray"> ($\pm$ 0.14)</span></sub> | <u>64.62</u><sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 57.01<sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> | <u>54.15</u><sub><span style="color: gray"> ($\pm$ 0.69)</span></sub> | <u>56.64</u><sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | <u>72.94</u><sub><span style="color: gray"> ($\pm$ 0.27)</span></sub> | <u>**65.20**</u> | +1.94 |
| *DDIM 64 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-3B ($w{=}3,\tau{=}0.2$) | 83.09<sub><span style="color: gray"> ($\pm$ 0.27)</span></sub> | 63.96<sub><span style="color: gray"> ($\pm$ 0.16)</span></sub> | 56.83<sub><span style="color: gray"> ($\pm$ 0.62)</span></sub> | 51.40<sub><span style="color: gray"> ($\pm$ 0.60)</span></sub> | 49.38<sub><span style="color: gray"> ($\pm$ 0.39)</span></sub> | 66.35<sub><span style="color: gray"> ($\pm$ 0.35)</span></sub> | 61.84 |  |
| *Sigma*-*preg*-3B ($w{=}4,\tau{=}0.2$) | 85.31<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | 63.68<sub><span style="color: gray"> ($\pm$ 0.11)</span></sub> | 56.71<sub><span style="color: gray"> ($\pm$ 0.55)</span></sub> | 51.95<sub><span style="color: gray"> ($\pm$ 0.64)</span></sub> | <u>53.34</u><sub><span style="color: gray"> ($\pm$ 0.33)</span></sub> | 70.61<sub><span style="color: gray"> ($\pm$ 0.43)</span></sub> | 63.60 | +1.76 |
| *Sigma*-3B ($w{=}3,\tau{=}0.2$) | <u>85.43</u><sub><span style="color: gray"> ($\pm$ 0.22)</span></sub> | <u>64.28</u><sub><span style="color: gray"> ($\pm$ 0.09)</span></sub> | <u>57.20</u><sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | <u>53.66</u><sub><span style="color: gray"> ($\pm$ 0.62)</span></sub> | <u>56.42</u><sub><span style="color: gray"> ($\pm$ 0.37)</span></sub> | <u>72.65</u><sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | <u>64.94</u> | +3.10 |
| *DDIM 32 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-3B ($w{=}3,\tau{=}0.3$) | 81.91<sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | 62.76<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | <u>56.59</u><sub><span style="color: gray"> ($\pm$ 1.30)</span></sub> | 50.67<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 47.06<sub><span style="color: gray"> ($\pm$ 0.52)</span></sub> | 63.49<sub><span style="color: gray"> ($\pm$ 0.77)</span></sub> | 60.41 |  |
| *Sigma*-*preg*-3B ($w{=}4,\tau{=}0.4$) | 83.17<sub><span style="color: gray"> ($\pm$ 0.30)</span></sub> | 63.28<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | 55.24<sub><span style="color: gray"> ($\pm$ 1.36)</span></sub> | 50.91<sub><span style="color: gray"> ($\pm$ 0.99)</span></sub> | 51.64<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 66.88<sub><span style="color: gray"> ($\pm$ 0.29)</span></sub> | 61.85 | +1.44 |
| *Sigma*-3B ($w{=}3,\tau{=}0.3$) | <u>84.48</u><sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | <u>64.52</u><sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 55.37<sub><span style="color: gray"> ($\pm$ 1.28)</span></sub> | <u>51.71</u><sub><span style="color: gray"> ($\pm$ 1.23)</span></sub> | <u>53.00</u><sub><span style="color: gray"> ($\pm$ 0.34)</span></sub> | <u>71.30</u><sub><span style="color: gray"> ($\pm$ 0.45)</span></sub> | <u>63.40</u> | +2.99 |
| *DDIM 16 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-3B ($w{=}3,\tau{=}0.5$) | 78.08<sub><span style="color: gray"> ($\pm$ 0.34)</span></sub> | 60.16<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 47.50<sub><span style="color: gray"> ($\pm$ 1.14)</span></sub> | 43.84<sub><span style="color: gray"> ($\pm$ 0.94)</span></sub> | 41.84<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 59.58<sub><span style="color: gray"> ($\pm$ 0.98)</span></sub> | 55.17 |  |
| *Sigma*-*preg*-3B ($w{=}3,\tau{=}0.4$) | 80.85<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 61.73<sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | <u>53.60</u><sub><span style="color: gray"> ($\pm$ 0.80)</span></sub> | 48.84<sub><span style="color: gray"> ($\pm$ 0.90)</span></sub> | 45.22<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 60.79<sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | 58.50 | +3.33 |
| *Sigma*-3B ($w{=}3,\tau{=}0.4$) | <u>82.74</u><sub><span style="color: gray"> ($\pm$ 0.29)</span></sub> | <u>63.34</u><sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | 52.20<sub><span style="color: gray"> ($\pm$ 1.45)</span></sub> | <u>49.57</u><sub><span style="color: gray"> ($\pm$ 1.41)</span></sub> | <u>48.28</u><sub><span style="color: gray"> ($\pm$ 0.30)</span></sub> | <u>66.98</u><sub><span style="color: gray"> ($\pm$ 0.74)</span></sub> | <u>60.52</u> | +5.35 |
| *DDIM 8 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-3B ($w{=}3,\tau{=}0.8$) | 66.65<sub><span style="color: gray"> ($\pm$ 0.40)</span></sub> | 45.13<sub><span style="color: gray"> ($\pm$ 0.23)</span></sub> | 28.54<sub><span style="color: gray"> ($\pm$ 1.53)</span></sub> | 25.67<sub><span style="color: gray"> ($\pm$ 1.35)</span></sub> | 23.58<sub><span style="color: gray"> ($\pm$ 0.65)</span></sub> | 32.80<sub><span style="color: gray"> ($\pm$ 0.83)</span></sub> | 37.06 |  |
| *Sigma*-*preg*-3B ($w{=}3,\tau{=}0.7$) | 70.88<sub><span style="color: gray"> ($\pm$ 0.43)</span></sub> | 52.12<sub><span style="color: gray"> ($\pm$ 0.40)</span></sub> | 34.45<sub><span style="color: gray"> ($\pm$ 1.15)</span></sub> | 31.52<sub><span style="color: gray"> ($\pm$ 1.29)</span></sub> | 27.98<sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | 39.63<sub><span style="color: gray"> ($\pm$ 0.99)</span></sub> | 42.76 | +5.70 |
| *Sigma*-3B ($w{=}3,\tau{=}0.6$) | <u>76.33</u><sub><span style="color: gray"> ($\pm$ 0.45)</span></sub> | <u>57.95</u><sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | <u>43.96</u><sub><span style="color: gray"> ($\pm$ 1.20)</span></sub> | <u>40.55</u><sub><span style="color: gray"> ($\pm$ 1.12)</span></sub> | <u>34.54</u><sub><span style="color: gray"> ($\pm$ 0.64)</span></sub> | <u>51.53</u><sub><span style="color: gray"> ($\pm$ 0.86)</span></sub> | <u>50.81</u> | +13.75 |
| *DDIM 4 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-3B ($w{=}2,\tau{=}0.9$) | 11.64<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 4.94<sub><span style="color: gray"> ($\pm$ 0.11)</span></sub> | 9.88<sub><span style="color: gray"> ($\pm$ 0.69)</span></sub> | 9.15<sub><span style="color: gray"> ($\pm$ 0.79)</span></sub> | 4.24<sub><span style="color: gray"> ($\pm$ 0.53)</span></sub> | 6.59<sub><span style="color: gray"> ($\pm$ 0.52)</span></sub> | 7.74 |  |
| *Sigma*-*preg*-3B ($w{=}2,\tau{=}0.9$) | 26.04<sub><span style="color: gray"> ($\pm$ 0.64)</span></sub> | 9.64<sub><span style="color: gray"> ($\pm$ 0.20)</span></sub> | 11.59<sub><span style="color: gray"> ($\pm$ 1.22)</span></sub> | 10.85<sub><span style="color: gray"> ($\pm$ 1.09)</span></sub> | 4.32<sub><span style="color: gray"> ($\pm$ 0.62)</span></sub> | 8.33<sub><span style="color: gray"> ($\pm$ 0.84)</span></sub> | 11.80 | +4.06 |
| *Sigma*-3B ($w{=}2,\tau{=}0.8$) | <u>38.52</u><sub><span style="color: gray"> ($\pm$ 0.40)</span></sub> | <u>20.67</u><sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | <u>21.89</u><sub><span style="color: gray"> ($\pm$ 1.27)</span></sub> | <u>20.24</u><sub><span style="color: gray"> ($\pm$ 1.25)</span></sub> | <u>11.32</u><sub><span style="color: gray"> ($\pm$ 0.53)</span></sub> | <u>19.39</u><sub><span style="color: gray"> ($\pm$ 0.81)</span></sub> | <u>22.01</u> | +14.27 |
| *Distilled, 16 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*distill*-*unreg*-3B$^{\dagger}$ | – | – | – | – | – | – | – |  |
| *Sigma*-*distill*-*preg*-3B | 83.12<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 60.02<sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | 57.32<sub><span style="color: gray"> ($\pm$ 1.63)</span></sub> | 51.83<sub><span style="color: gray"> ($\pm$ 1.57)</span></sub> | 49.40<sub><span style="color: gray"> ($\pm$ 0.55)</span></sub> | 69.02<sub><span style="color: gray"> ($\pm$ 0.87)</span></sub> | 61.78 |  |
| *Sigma*-*distill*-3B | <u>83.42</u><sub><span style="color: gray"> ($\pm$ 0.27)</span></sub> | <u>61.70</u><sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | <u>58.54</u><sub><span style="color: gray"> ($\pm$ 1.15)</span></sub> | <u>**54.51**</u><sub><span style="color: gray"> ($\pm$ 1.48)</span></sub> | <u>52.08</u><sub><span style="color: gray"> ($\pm$ 0.87)</span></sub> | <u>69.95</u><sub><span style="color: gray"> ($\pm$ 0.69)</span></sub> | <u>63.37</u> |  |
| *Distilled, 8 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*distill*-*unreg*-3B$^{\dagger}$ | – | – | – | – | – | – | – |  |
| *Sigma*-*distill*-*preg*-3B | 80.37<sub><span style="color: gray"> ($\pm$ 0.33)</span></sub> | 58.22<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | 51.89<sub><span style="color: gray"> ($\pm$ 1.49)</span></sub> | 47.20<sub><span style="color: gray"> ($\pm$ 1.49)</span></sub> | 42.38<sub><span style="color: gray"> ($\pm$ 0.84)</span></sub> | 59.79<sub><span style="color: gray"> ($\pm$ 0.76)</span></sub> | 56.64 |  |
| *Sigma*-*distill*-3B | <u>84.62</u><sub><span style="color: gray"> ($\pm$ 0.44)</span></sub> | <u>61.17</u><sub><span style="color: gray"> ($\pm$ 0.22)</span></sub> | <u>56.40</u><sub><span style="color: gray"> ($\pm$ 1.82)</span></sub> | <u>51.71</u><sub><span style="color: gray"> ($\pm$ 2.28)</span></sub> | <u>49.04</u><sub><span style="color: gray"> ($\pm$ 0.45)</span></sub> | <u>67.70</u><sub><span style="color: gray"> ($\pm$ 0.77)</span></sub> | <u>61.77</u> |  |
| *Distilled, 4 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*distill*-*unreg*-3B$^{\dagger}$ | – | – | – | – | – | – | – |  |
| *Sigma*-*distill*-*preg*-3B | 76.94<sub><span style="color: gray"> ($\pm$ 0.35)</span></sub> | 53.97<sub><span style="color: gray"> ($\pm$ 0.27)</span></sub> | 36.77<sub><span style="color: gray"> ($\pm$ 1.54)</span></sub> | 33.17<sub><span style="color: gray"> ($\pm$ 1.70)</span></sub> | 23.70<sub><span style="color: gray"> ($\pm$ 1.10)</span></sub> | 33.76<sub><span style="color: gray"> ($\pm$ 0.69)</span></sub> | 43.05 |  |
| *Sigma*-*distill*-3B | <u>82.23</u><sub><span style="color: gray"> ($\pm$ 0.34)</span></sub> | <u>59.13</u><sub><span style="color: gray"> ($\pm$ 0.19)</span></sub> | <u>52.13</u><sub><span style="color: gray"> ($\pm$ 1.56)</span></sub> | <u>48.72</u><sub><span style="color: gray"> ($\pm$ 1.20)</span></sub> | <u>40.62</u><sub><span style="color: gray"> ($\pm$ 0.91)</span></sub> | <u>58.81</u><sub><span style="color: gray"> ($\pm$ 1.22)</span></sub> | <u>56.94</u> |  |
| *Distilled, 2 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*distill*-*unreg*-3B$^{\dagger}$ | – | – | – | – | – | – | – |  |
| *Sigma*-*distill*-*preg*-3B | – | – | – | – | – | – | – |  |
| *Sigma*-*distill*-3B | <u>74.42</u><sub><span style="color: gray"> ($\pm$ 0.46)</span></sub> | <u>49.71</u><sub><span style="color: gray"> ($\pm$ 0.30)</span></sub> | <u>32.38</u><sub><span style="color: gray"> ($\pm$ 1.34)</span></sub> | <u>30.55</u><sub><span style="color: gray"> ($\pm$ 0.86)</span></sub> | <u>20.78</u><sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | <u>30.87</u><sub><span style="color: gray"> ($\pm$ 0.79)</span></sub> | <u>39.78</u> |  |

Table 10: **All-NFE pass@$1$ accuracy** of *Sigma*-*unreg*-3B, *Sigma*-*preg*-3B, and *Sigma*-3B. 10 seed-runs with average and $\pm$ two standard errors reported. **Bold** marks the best value per task among *Sigma* per-NFE rows and NLD; <u>underline</u> marks the better of *Sigma*-*unreg*-3B, *Sigma*-*preg*-3B and *Sigma*-3B within each step budget. $\dagger$ we did not conduct distillation on *Sigma*-*unreg*-3B with the newest distillation recipe, which was historically developed on *Sigma*-*preg*-3B.

|  | **Math** | **Coding** |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-7 Method (Diffusion Mode) | GSM8K | Minerva Math | HumanEval | HumanEval+ | MBPP | MBPP+ | Avg. | $\Delta$ Avg. |
| Nemotron-Labs-Diffusion-8B | 87.26 | 65.16 | 62.80 | 57.32 | **67.00** | **81.75** | 70.22 |  |
| *DDIM 256 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-8B ($w{=}3,\tau{=}0.2$) | 88.41<sub><span style="color: gray"> ($\pm$ 0.14)</span></sub> | **<u>67.73</u>**<sub><span style="color: gray"> ($\pm$ 0.10)</span></sub> | 58.17<sub><span style="color: gray"> ($\pm$ 0.80)</span></sub> | 52.87<sub><span style="color: gray"> ($\pm$ 0.81)</span></sub> | 63.82<sub><span style="color: gray"> ($\pm$ 0.26)</span></sub> | 76.85<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 67.97 |  |
| *Sigma*-*preg*-8B ($w{=}3,\tau{=}0.2$) | 88.38<sub><span style="color: gray"> ($\pm$ 0.11)</span></sub> | 66.88<sub><span style="color: gray"> ($\pm$ 0.11)</span></sub> | 64.63<sub><span style="color: gray"> ($\pm$ 0.30)</span></sub> | 58.48<sub><span style="color: gray"> ($\pm$ 0.40)</span></sub> | 62.58<sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | 78.31<sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | 69.88 | +1.91 |
| *Sigma*-8B ($w{=}3,\tau{=}0.1$) | <u>89.12</u><sub><span style="color: gray"> ($\pm$ 0.12)</span></sub> | 67.06<sub><span style="color: gray"> ($\pm$ 0.17)</span></sub> | <u>67.01</u><sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> | <u>62.56</u><sub><span style="color: gray"> ($\pm$ 0.39)</span></sub> | <u>65.48</u><sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | <u>80.26</u><sub><span style="color: gray"> ($\pm$ 0.19)</span></sub> | **<u>71.92</u>** | +3.95 |
| *DDIM 128 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-8B ($w{=}3,\tau{=}0.2$) | <u>88.70</u><sub><span style="color: gray"> ($\pm$ 0.14)</span></sub> | <u>67.28</u><sub><span style="color: gray"> ($\pm$ 0.09)</span></sub> | 58.48<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 52.68<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 63.22<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 76.85<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 67.87 |  |
| *Sigma*-*preg*-8B ($w{=}3,\tau{=}0.1$) | 88.28<sub><span style="color: gray"> ($\pm$ 0.12)</span></sub> | 66.36<sub><span style="color: gray"> ($\pm$ 0.11)</span></sub> | <u>64.15</u><sub><span style="color: gray"> ($\pm$ 0.86)</span></sub> | 58.05<sub><span style="color: gray"> ($\pm$ 0.82)</span></sub> | 62.22<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 78.02<sub><span style="color: gray"> ($\pm$ 0.22)</span></sub> | 69.51 | +1.64 |
| *Sigma*-8B ($w{=}3,\tau{=}0.2$) | 88.27<sub><span style="color: gray"> ($\pm$ 0.14)</span></sub> | 66.86<sub><span style="color: gray"> ($\pm$ 0.08)</span></sub> | 63.72<sub><span style="color: gray"> ($\pm$ 0.95)</span></sub> | <u>59.70</u><sub><span style="color: gray"> ($\pm$ 0.98)</span></sub> | <u>64.74</u><sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | <u>79.66</u><sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | <u>70.49</u> | +2.62 |
| *DDIM 64 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-8B ($w{=}3,\tau{=}0.2$) | <u>88.68</u><sub><span style="color: gray"> ($\pm$ 0.19)</span></sub> | <u>67.30</u><sub><span style="color: gray"> ($\pm$ 0.17)</span></sub> | 58.90<sub><span style="color: gray"> ($\pm$ 0.71)</span></sub> | 52.56<sub><span style="color: gray"> ($\pm$ 0.54)</span></sub> | 61.96<sub><span style="color: gray"> ($\pm$ 0.36)</span></sub> | 76.35<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 67.63 |  |
| *Sigma*-*preg*-8B ($w{=}4,\tau{=}0.2$) | 88.66<sub><span style="color: gray"> ($\pm$ 0.14)</span></sub> | 66.40<sub><span style="color: gray"> ($\pm$ 0.16)</span></sub> | 63.54<sub><span style="color: gray"> ($\pm$ 0.93)</span></sub> | 56.65<sub><span style="color: gray"> ($\pm$ 0.63)</span></sub> | 63.02<sub><span style="color: gray"> ($\pm$ 0.25)</span></sub> | 76.46<sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | 69.12 | +1.49 |
| *Sigma*-8B ($w{=}3,\tau{=}0.2$) | 88.12<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | 66.35<sub><span style="color: gray"> ($\pm$ 0.12)</span></sub> | <u>63.60</u><sub><span style="color: gray"> ($\pm$ 0.60)</span></sub> | <u>59.94</u><sub><span style="color: gray"> ($\pm$ 0.52)</span></sub> | <u>64.50</u><sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | <u>80.08</u><sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | <u>70.43</u> | +2.80 |
| *DDIM 32 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-8B ($w{=}3,\tau{=}0.3$) | 87.78<sub><span style="color: gray"> ($\pm$ 0.33)</span></sub> | <u>67.13</u><sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | 58.54<sub><span style="color: gray"> ($\pm$ 1.04)</span></sub> | 53.17<sub><span style="color: gray"> ($\pm$ 1.27)</span></sub> | 59.54<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 74.15<sub><span style="color: gray"> ($\pm$ 0.43)</span></sub> | 66.72 |  |
| *Sigma*-*preg*-8B ($w{=}4,\tau{=}0.4$) | 87.60<sub><span style="color: gray"> ($\pm$ 0.25)</span></sub> | 66.04<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 61.04<sub><span style="color: gray"> ($\pm$ 1.04)</span></sub> | 55.67<sub><span style="color: gray"> ($\pm$ 0.88)</span></sub> | 60.34<sub><span style="color: gray"> ($\pm$ 0.37)</span></sub> | 74.34<sub><span style="color: gray"> ($\pm$ 0.46)</span></sub> | 67.51 | +0.79 |
| *Sigma*-8B ($w{=}3,\tau{=}0.3$) | <u>88.48</u><sub><span style="color: gray"> ($\pm$ 0.14)</span></sub> | 65.91<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | <u>65.37</u><sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | <u>60.91</u><sub><span style="color: gray"> ($\pm$ 0.74)</span></sub> | <u>62.68</u><sub><span style="color: gray"> ($\pm$ 0.30)</span></sub> | <u>77.72</u><sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | <u>70.18</u> | +3.46 |
| *DDIM 16 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-8B ($w{=}3,\tau{=}0.5$) | 85.22<sub><span style="color: gray"> ($\pm$ 0.33)</span></sub> | <u>65.90</u><sub><span style="color: gray"> ($\pm$ 0.20)</span></sub> | 54.27<sub><span style="color: gray"> ($\pm$ 0.96)</span></sub> | 48.96<sub><span style="color: gray"> ($\pm$ 1.12)</span></sub> | 55.06<sub><span style="color: gray"> ($\pm$ 0.79)</span></sub> | 69.47<sub><span style="color: gray"> ($\pm$ 0.69)</span></sub> | 63.15 |  |
| *Sigma*-*preg*-8B ($w{=}3,\tau{=}0.4$) | 86.57<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 65.40<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 55.55<sub><span style="color: gray"> ($\pm$ 1.41)</span></sub> | 50.00<sub><span style="color: gray"> ($\pm$ 1.29)</span></sub> | 56.68<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 69.42<sub><span style="color: gray"> ($\pm$ 0.52)</span></sub> | 63.94 | +0.79 |
| *Sigma*-8B ($w{=}3,\tau{=}0.4$) | <u>87.03</u><sub><span style="color: gray"> ($\pm$ 0.20)</span></sub> | 65.66<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | <u>63.90</u><sub><span style="color: gray"> ($\pm$ 1.36)</span></sub> | <u>59.33</u><sub><span style="color: gray"> ($\pm$ 1.28)</span></sub> | <u>60.16</u><sub><span style="color: gray"> ($\pm$ 0.41)</span></sub> | <u>75.61</u><sub><span style="color: gray"> ($\pm$ 0.53)</span></sub> | <u>68.61</u> | +5.46 |
| *DDIM 8 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-8B ($w{=}3,\tau{=}0.8$) | 76.49<sub><span style="color: gray"> ($\pm$ 0.42)</span></sub> | 56.79<sub><span style="color: gray"> ($\pm$ 0.23)</span></sub> | 31.65<sub><span style="color: gray"> ($\pm$ 1.74)</span></sub> | 29.02<sub><span style="color: gray"> ($\pm$ 1.50)</span></sub> | 35.80<sub><span style="color: gray"> ($\pm$ 0.94)</span></sub> | 46.53<sub><span style="color: gray"> ($\pm$ 0.93)</span></sub> | 46.05 |  |
| *Sigma*-*preg*-8B ($w{=}3,\tau{=}0.7$) | 80.40<sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> | 59.90<sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | 40.98<sub><span style="color: gray"> ($\pm$ 0.94)</span></sub> | 38.05<sub><span style="color: gray"> ($\pm$ 1.26)</span></sub> | 40.24<sub><span style="color: gray"> ($\pm$ 0.78)</span></sub> | 52.51<sub><span style="color: gray"> ($\pm$ 1.08)</span></sub> | 52.01 | +5.96 |
| *Sigma*-8B ($w{=}3,\tau{=}0.6$) | <u>83.95</u><sub><span style="color: gray"> ($\pm$ 0.36)</span></sub> | <u>62.94</u><sub><span style="color: gray"> ($\pm$ 0.22)</span></sub> | <u>53.48</u><sub><span style="color: gray"> ($\pm$ 1.23)</span></sub> | <u>49.63</u><sub><span style="color: gray"> ($\pm$ 1.41)</span></sub> | <u>52.58</u><sub><span style="color: gray"> ($\pm$ 0.88)</span></sub> | <u>66.61</u><sub><span style="color: gray"> ($\pm$ 0.79)</span></sub> | <u>61.53</u> | +15.48 |
| *DDIM 4 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*unreg*-8B ($w{=}2,\tau{=}0.9$) | 18.24<sub><span style="color: gray"> ($\pm$ 0.38)</span></sub> | 10.65<sub><span style="color: gray"> ($\pm$ 0.19)</span></sub> | 11.16<sub><span style="color: gray"> ($\pm$ 0.48)</span></sub> | 11.04<sub><span style="color: gray"> ($\pm$ 0.76)</span></sub> | 7.46<sub><span style="color: gray"> ($\pm$ 0.38)</span></sub> | 11.46<sub><span style="color: gray"> ($\pm$ 0.40)</span></sub> | 11.67 |  |
| *Sigma*-*preg*-8B ($w{=}2,\tau{=}0.9$) | 37.85<sub><span style="color: gray"> ($\pm$ 0.47)</span></sub> | 17.06<sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | 14.94<sub><span style="color: gray"> ($\pm$ 1.15)</span></sub> | 14.39<sub><span style="color: gray"> ($\pm$ 1.04)</span></sub> | 8.88<sub><span style="color: gray"> ($\pm$ 0.62)</span></sub> | 12.99<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 17.69 | +6.02 |
| *Sigma*-8B ($w{=}2,\tau{=}0.8$) | <u>56.29</u><sub><span style="color: gray"> ($\pm$ 0.39)</span></sub> | <u>32.43</u><sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | <u>31.40</u><sub><span style="color: gray"> ($\pm$ 1.13)</span></sub> | <u>28.41</u><sub><span style="color: gray"> ($\pm$ 0.83)</span></sub> | <u>26.84</u><sub><span style="color: gray"> ($\pm$ 0.87)</span></sub> | <u>38.57</u><sub><span style="color: gray"> ($\pm$ 0.69)</span></sub> | <u>35.66</u> | +23.99 |
| *Distilled, 16 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*distill*-*unreg*-8B | 87.21<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | <u>66.46</u><sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 62.74<sub><span style="color: gray"> ($\pm$ 0.80)</span></sub> | 59.39<sub><span style="color: gray"> ($\pm$ 0.73)</span></sub> | 61.26<sub><span style="color: gray"> ($\pm$ 0.53)</span></sub> | 75.29<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 68.73 |  |
| *Sigma*-*distill*-*preg*-8B | 85.78<sub><span style="color: gray"> ($\pm$ 0.48)</span></sub> | 63.80<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 62.93<sub><span style="color: gray"> ($\pm$ 0.77)</span></sub> | 58.72<sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | 61.02<sub><span style="color: gray"> ($\pm$ 0.65)</span></sub> | 77.28<sub><span style="color: gray"> ($\pm$ 0.46)</span></sub> | 68.25 |  |
| *Sigma*-*distill*-8B | **<u>89.15</u>**<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 65.51<sub><span style="color: gray"> ($\pm$ 0.23)</span></sub> | **<u>67.32</u>**<sub><span style="color: gray"> ($\pm$ 1.14)</span></sub> | **<u>63.35</u>**<sub><span style="color: gray"> ($\pm$ 1.18)</span></sub> | <u>61.96</u><sub><span style="color: gray"> ($\pm$ 0.81)</span></sub> | <u>77.70</u><sub><span style="color: gray"> ($\pm$ 0.96)</span></sub> | <u>70.83</u> |  |
| *Distilled, 8 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*distill*-*unreg*-8B | 87.37<sub><span style="color: gray"> ($\pm$ 0.22)</span></sub> | 64.98<sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | <u>63.84</u><sub><span style="color: gray"> ($\pm$ 1.16)</span></sub> | <u>60.49</u><sub><span style="color: gray"> ($\pm$ 1.37)</span></sub> | <u>60.80</u><sub><span style="color: gray"> ($\pm$ 0.67)</span></sub> | 74.81<sub><span style="color: gray"> ($\pm$ 0.41)</span></sub> | <u>68.71</u> |  |
| *Sigma*-*distill*-*preg*-8B | 86.62<sub><span style="color: gray"> ($\pm$ 0.27)</span></sub> | 63.51<sub><span style="color: gray"> ($\pm$ 0.29)</span></sub> | 60.91<sub><span style="color: gray"> ($\pm$ 0.97)</span></sub> | 57.20<sub><span style="color: gray"> ($\pm$ 1.56)</span></sub> | 59.34<sub><span style="color: gray"> ($\pm$ 0.78)</span></sub> | <u>74.95</u><sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | 67.09 |  |
| *Sigma*-*distill*-8B | <u>87.85</u><sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | <u>65.36</u><sub><span style="color: gray"> ($\pm$ 0.25)</span></sub> | 63.60<sub><span style="color: gray"> ($\pm$ 1.74)</span></sub> | 59.63<sub><span style="color: gray"> ($\pm$ 2.09)</span></sub> | 58.18<sub><span style="color: gray"> ($\pm$ 0.91)</span></sub> | 72.75<sub><span style="color: gray"> ($\pm$ 1.36)</span></sub> | 67.89 |  |
| *Distilled, 4 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*distill*-*unreg*-8B | 85.82<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 62.53<sub><span style="color: gray"> ($\pm$ 0.27)</span></sub> | 51.89<sub><span style="color: gray"> ($\pm$ 1.32)</span></sub> | 49.15<sub><span style="color: gray"> ($\pm$ 1.06)</span></sub> | 47.92<sub><span style="color: gray"> ($\pm$ 0.78)</span></sub> | 62.78<sub><span style="color: gray"> ($\pm$ 0.94)</span></sub> | 60.01 |  |
| *Sigma*-*distill*-*preg*-8B | 86.90<sub><span style="color: gray"> ($\pm$ 0.36)</span></sub> | 63.20<sub><span style="color: gray"> ($\pm$ 0.19)</span></sub> | 51.40<sub><span style="color: gray"> ($\pm$ 0.93)</span></sub> | 48.48<sub><span style="color: gray"> ($\pm$ 0.84)</span></sub> | 46.66<sub><span style="color: gray"> ($\pm$ 0.87)</span></sub> | 59.10<sub><span style="color: gray"> ($\pm$ 0.67)</span></sub> | 59.29 |  |
| *Sigma*-*distill*-8B | <u>87.15</u><sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | <u>65.05</u><sub><span style="color: gray"> ($\pm$ 0.29)</span></sub> | <u>60.12</u><sub><span style="color: gray"> ($\pm$ 0.86)</span></sub> | <u>57.01</u><sub><span style="color: gray"> ($\pm$ 0.71)</span></sub> | <u>55.06</u><sub><span style="color: gray"> ($\pm$ 0.97)</span></sub> | <u>72.62</u><sub><span style="color: gray"> ($\pm$ 0.78)</span></sub> | <u>66.17</u> |  |
| *Distilled, 2 steps / block* |  |  |  |  |  |  |  |  |
| *Sigma*-*distill*-*unreg*-8B | – | – | – | – | – | – | – |  |
| *Sigma*-*distill*-*preg*-8B | – | – | – | – | – | – | – |  |
| *Sigma*-*distill*-8B | <u>80.02</u><sub><span style="color: gray"> ($\pm$ 0.39)</span></sub> | <u>56.34</u><sub><span style="color: gray"> ($\pm$ 0.33)</span></sub> | <u>44.15</u><sub><span style="color: gray"> ($\pm$ 1.40)</span></sub> | <u>41.52</u><sub><span style="color: gray"> ($\pm$ 1.57)</span></sub> | <u>33.18</u><sub><span style="color: gray"> ($\pm$ 1.24)</span></sub> | <u>47.35</u><sub><span style="color: gray"> ($\pm$ 1.54)</span></sub> | <u>50.43</u> |  |

Table 11: **All-NFE pass@$1$ accuracy** of *Sigma*-*unreg*-3B, *Sigma*-*preg*-3B, and *Sigma*-3B. 10 seed-runs with average and $\pm$ two standard errors reported. **Bold** marks the best value per task among *Sigma* per-NFE rows and NLD; <u>underline</u> marks the better of *Sigma*-*unreg*-3B, *Sigma*-*preg*-3B and *Sigma*-3B within each step budget. ; <u>underline</u> marks the better of *Sigma*-*unreg*-8B, *Sigma*-*preg*-8B and *Sigma*-8B within each step budget, matching Table 10.

## E.1 Sampler Updates

Let $1=t_0>\cdots>t_N=0$, with $\alpha_i=\alpha_{t_i}$, $\sigma_i=\sigma_{t_i}$, $\rho_i=\sigma_i/\alpha_i$, and $\lambda_i=\log(\alpha_i/\sigma_i)=-\gamma(t_i)/2$. At step $i$, the clean prediction $\hat{\mathbf e}_i={\mathbf e}_\theta({\mathbf z}_i,t_i;{\mathbf c})$ implies $\hat{\boldsymbol{\epsilon}}_i=({\mathbf z}_i-\alpha_i\hat{\mathbf e}_i)/\sigma_i$. Predictions incorporate CFG and ST as in Eq. CFG and Eq. ST.

#### DDPM.

The ancestral VDM update \[44\] uses the Gaussian posterior with $\hat{\mathbf e}_i$ replacing the clean embedding: $$\begin{equation}
{\mathbf z}_{i+1}
=(1-c_i)\frac{\alpha_{i+1}}{\alpha_i}{\mathbf z}_i
+c_i\alpha_{i+1}\hat{\mathbf e}_i
+\sigma_{i+1}\sqrt{c_i}\,{\boldsymbol{\epsilon}},
\quad
c_i=1-{\mathrm{e}}^{\gamma(t_{i+1})-\gamma(t_i)},
\quad
{\boldsymbol{\epsilon}}\sim\mathcal N({\mathbf 0},{\mathbf I}).
\end{equation}$$

#### DDIM.

DDIM \[71\] deterministically combines the current clean and noise predictions: $$\begin{equation}
{\mathbf z}_{i+1}^{\mathrm{DDIM}}
=\alpha_{i+1}\hat{\mathbf e}_i+\sigma_{i+1}\hat{\boldsymbol{\epsilon}}_i.
\end{equation}$$ It is the first-order update obtained by freezing either prediction in the corresponding integrating-factor formulation of the PFODE.

## E.2 Ablation Study: Time Discretization

\[Back to Sec. 5.1 in the main paper.\]

![](images/4363bbafd590cdebe48463dfab2611773bca962b88c1db1e596be9fd32b86644.webp)

Figure 13: Left: the **learned noise schedule** <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>γ</mi><mo stretchy="false" form="prefix">(</mo><mi>t</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\gamma(t)</annotation></semantics></math> for *Sigma*-*unreg*-3B. Right: Different **time discretization schemes** for 16-step generation. Note that an extra decoding step is needed at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">t=0</annotation></semantics></math>.

![](images/8807a0ab2eedeb6e69af375a528d85f59b06f068cb2b7217c604de42d3c69ccc.webp)

Figure 14: **DDIM substantially outperforms DDPM at low NFEs** for *Sigma*-*unreg*-3B, while matching DDPM at high NFEs.

We mainly consider the following discretization schemes. Let $N$ be the total number of steps and assume the $i$-th step ($i=1,...,N$) goes from $t_{i-1}$ to $t_i<t_{i-1}$.

- Learned: arithmetic progression in time: $t_i = 1-\frac{i}{N}$.

- Uniform-$\gamma$: arithmetic progression in $\gamma$, the minus log-SNR: $\gamma(t_i) = \gamma_{\max} + \frac{i}{N}(\gamma_{\min} - \gamma_{\max})$.

- EDM $\rho$ \[41\]: first convert the VP schedule to VE by defining $\tilde\sigma_t := \frac{\sigma_t}{\alpha_t}$ as the essential standard deviation at time $t$. The grid points are chosen so that $\tilde\sigma_{t_i}^{1/\rho}$ is an arithmetic progression, i.e., $\tilde\sigma_{t_i} = \left(\tilde\sigma_{\max}^{1/\rho} + \frac{i}{N} (\tilde\sigma_{\min}^{1/\rho} - \tilde\sigma_{\max}^{1/\rho})\right)^{\rho}$. Note that as $\rho\to\infty$, this converges to the uniform-$\gamma$ scheme.

We visualize the three schemes in Fig. 13. Empirically, we find that for high NFE sampling, both the uniform-$\gamma$ and EDM $\rho=7$ schemes perform similarly, while uniform-$\gamma$ generally performs the best for low NFE sampling. See Fig. 14 for the few-step reasoning accuracy of DDPM and DDIM over GSM8K and HumanEval.

## E.3 Reasoning and Coding Benchmark Setup

\[Back to Sec. 4 and Sec. 5 in the main paper.\]

We describe the harness, scoring pipeline, and sampler that produce Table 1 and Table 2 and Table 10 and Table 11. The scoring pipeline is consistent for all base models and generation modes.

#### Benchmarks and few-shot budgets.

We use six tasks from `lm-evaluation-harness` following \[29\]: GSM8K (8-shot, 1319 questions) \[21\], Minerva Math (4-shot, 5000 questions[^4]) \[47\], HumanEval and HumanEval+ (0-shot, 164 questions) \[15\], and MBPP and MBPP+ (3-shot, 500 and 378 questions, respectively) \[3\]. The per-task generation budget is 256 tokens for GSM8K and 512 tokens for the other five tasks.

#### Scoring.

GSM8K is scored by exact-match on the numerical answer, extracted from the model’s response by a permissive regex that keeps the last number appearing in the completion (stripping separators and trailing punctuation). Minerva Math is scored by symbolic equivalence after canonicalizing boxed and inline expressions. HumanEval and HumanEval+ report post-processed pass@$1$: the completion is stripped out of the Markdown code fence, an AST-based longest-valid-code extraction is applied, and the resulting program is executed against the task test cases in the container. MBPP and MBPP+ report the harness pass@$1$ directly without this post-processing step, matching the convention of prior work.

#### Decoding configuration.

All *Sigma* diffusion-mode runs use block size $L' = 32$, `BF16` model weights at inference time, and operation of SC follows Fig. 5. The DDPM-256 row uses the ancestral sampler of Eq. 15 on the EDM $\rho = 7$ time discretization (Sec. E.2); the DDIM-32 row uses the deterministic sampler of Eq. 16 on the uniform-$\gamma$ time discretization.

#### Seed error bars.

Each *Sigma* diffusion row aggregates $10$ independent sampling lanes as follows. For question $i$, we independently draw $10$ responses under the same model with $10$ different seeds. Let $s_{i,j}$ be the score of the $j$-th response to question $i$. We first average over questions to obtain $10$ per-lane scores $s_j = \operatorname{mean}_i(s_{i,j})$ for $j = 1, \dots, 10$, and then obtain $\bar s = \operatorname{mean}_j(s_j)$ together with the across-lane standard deviation $\hat\sigma = \operatorname{std}_j(s_j)$. The half-widths in Table 1 are $\frac{2}{\sqrt{10}} \hat\sigma$, an approximate $95\%$ confidence interval for the mean.

#### Baseline decoders.

The AR-mode for NLD and *Sigma* row uses greedy argmax at each step; NLD’s diffusion-mode row uses the confidence-threshold greedy sampler of \[29\] (block size $L' = 32$; $\argmax$ readout at every position whose top-1 probability exceeds a threshold; we report the better of thresholds $0.8$ and $0.9$ per task). For LLaDA-8B and Dream-7B we quote each model’s best diffusion-mode number without the confidence-threshold rule: at each denoising step the single position with the highest top-1 confidence is unmasked. Both rules are instances of confidence-based decoding \[13\], and both inherit the absorbing property of masked diffusion: once a position is unmasked, its token is frozen for the rest of the trajectory.

## E.4 Sweeping Classifier-Free Guidance and Score Temperature

\[Back to Sec. 4.2 or Sec. 4.4 in the main paper.\]

In Fig. 15 and Fig. 16, we present the full tables for CFG and ST sweep for our *Sigma*-*unreg*-3B models trained with and without AR regularization, respectively.

![](images/f583fa2cbbee40ef6d9267cb2f2098f3e00dc059332300d37c46fb7dd40a6df6.webp)

Figure 15: Sweeping CFG and ST for *Sigma*-*unreg*-3B trained with AR regularization. Accuracies are averaged over 10 random seeds. <span> Red</span>: per-task best; <span>orange</span>: within 1 point of per-task best; <span>green</span>: best average across 6 tasks. **For this model, per-task best and best average align on 5 out of 6 tasks.** In the exception of Minerva Math (subset; random <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>10</mn><mi>%</mi></mrow><annotation encoding="application/x-tex">10\%</annotation></semantics></math> from each subtask), per-task best is still within 1 point from best average. We report best average (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>2</mn></mrow><annotation encoding="application/x-tex">w=2</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>τ</mi><mo>=</mo><mn>0.1</mn></mrow><annotation encoding="application/x-tex">\tau=0.1</annotation></semantics></math>) in Fig. 4 and Table 1.

![](images/397dad92eedb59a1d338d4896e04d11c3b80ffd73fd89f36b03c94b3cf9a92aa.webp)

Figure 16: Sweeping CFG and ST for *Sigma*-*unreg*-3B trained *without* AR regularization. Accuracies are averaged over 10 random seeds. <span> Red</span>: per-task best; <span>orange</span>: within 1 point of per-task best; <span>green</span>: best average across 6 tasks. Both per-task best and best average are worse than *Sigma*-*unreg*-3B trained AR regularization (Fig. 15).

## E.5 Ablation Study: Auto-Guidance with Self-Conditioning

\[Back to Sec. 4.2 in the main paper.\]

Standard CFG \[34\], also following the idea of auto-guidance \[42\], extrapolates a conditional prediction away from a “bad” prediction to sharpen the model’s prediction. Self-conditioning introduces a second source of conditioning, as is used in existing continuous dLMs (e.g., \[46, 64, 38\]; see Sec. A for detailed discussion). We define the following notations in this subsection: $$\begin{align*}
    {\mathbf e}^{+}_\theta
    := {\mathbf e}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})},t;{\mathbf c},{\mathbf e}_{\text{sc}}),\qquad
    {\mathbf e}^{{\mathbf c},{\mathbf 0}}_\theta
    := {\mathbf e}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})},t;{\mathbf c},{\mathbf 0}),\qquad
    {\mathbf e}^{\varnothing,{\mathbf 0}}_\theta
    := {\mathbf e}_\theta({\mathbf z}_t^{(\textcolor{bcolor}{b})},t;\varnothing,{\mathbf 0}),
\end{align*}$$ where the good prediction ${\mathbf e}^{+}_\theta$ is the conditional prediction that uses both the clean context and SC; for either bad prediction ${\mathbf e}^{-}_\theta \in \{{\mathbf e}^{{\mathbf c},{\mathbf 0}}_\theta, {\mathbf e}^{\varnothing,{\mathbf 0}}_\theta\}$, the guided mean embedding prediction is $$\begin{align*}
    {\mathbf e}^w_\theta
    = {\mathbf e}^{+}_\theta + (w-1)({\mathbf e}^{+}_\theta-{\mathbf e}^{-}_\theta).
\end{align*}$$ The *context-preserving* baseline keeps the prompt and previously generated blocks in both branches and sets ${\mathbf e}^{-}_\theta\gets{\mathbf e}^{{\mathbf c},{\mathbf 0}}_\theta$; it therefore extrapolates only away from the prediction made without SC. Our proposed method in Sec. 4.2 instead uses the fully unconditional branch ${\mathbf e}^{-}_\theta\gets{\mathbf e}^{\varnothing,{\mathbf 0}}_\theta$, removing both clean context and SC.

#### Experimental setup.

We compare the two choices using the same *Sigma*-*unreg*-3B checkpoint with block length $32$, full GSM8K and HumanEval evaluation sets, and 10 samples per problem. The DDIM sweep uses $64$ steps per block, uniform-$\gamma$ schedule, and ST $\tau=0.3$; the DDPM sweep uses $256$ steps per block, EDM $\rho=7$ schedule, and ST $\tau=1$. We remark that the guidance is inactive at $w=1$ and the two choices coincide.

DDIM, 64 steps/block, uniform-$\gamma$ schedule, $\tau=0.3$\

| Guidance $w$ | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Context/no-SC | 68.13<sub><span style="color: gray"> ($\pm$ 0.38)</span></sub> | 72.48<sub><span style="color: gray"> ($\pm$ 0.27)</span></sub> | 73.99<sub><span style="color: gray"> ($\pm$ 0.47)</span></sub> | 74.37<sub><span style="color: gray"> ($\pm$ 0.35)</span></sub> | 75.12<sub><span style="color: gray"> ($\pm$ 0.51)</span></sub> | 76.13<sub><span style="color: gray"> ($\pm$ 0.41)</span></sub> | **76.19**<sub><span style="color: gray"> ($\pm$ 0.44)</span></sub> | 75.60<sub><span style="color: gray"> ($\pm$ 0.56)</span></sub> | 74.09<sub><span style="color: gray"> ($\pm$ 0.52)</span></sub> |
| Ours | 68.13<sub><span style="color: gray"> ($\pm$ 0.38)</span></sub> | 82.52<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 82.84<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 83.04<sub><span style="color: gray"> ($\pm$ 0.20)</span></sub> | **83.19**<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 83.01<sub><span style="color: gray"> ($\pm$ 0.30)</span></sub> | 82.78<sub><span style="color: gray"> ($\pm$ 0.40)</span></sub> | 81.26<sub><span style="color: gray"> ($\pm$ 0.40)</span></sub> | 78.00<sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> |
| $\Delta$ | 0.00 | +10.05 | +8.85 | +8.67 | +8.07 | +6.88 | +6.59 | +5.66 | +3.91 |

DDPM, 256 steps/block, EDM $\rho=7$ schedule, $\tau=1$\

| Guidance $w$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Context/no-SC | 53.09<sub><span style="color: gray"> ($\pm$ 0.85)</span></sub> | 62.43<sub><span style="color: gray"> ($\pm$ 0.97)</span></sub> | 65.44<sub><span style="color: gray"> ($\pm$ 0.77)</span></sub> | 67.53<sub><span style="color: gray"> ($\pm$ 0.58)</span></sub> | **68.45**<sub><span style="color: gray"> ($\pm$ 0.77)</span></sub> | **68.45**<sub><span style="color: gray"> ($\pm$ 0.56)</span></sub> | 67.66<sub><span style="color: gray"> ($\pm$ 0.61)</span></sub> | 67.82<sub><span style="color: gray"> ($\pm$ 1.17)</span></sub> | 67.09<sub><span style="color: gray"> ($\pm$ 0.48)</span></sub> | 66.76<sub><span style="color: gray"> ($\pm$ 0.56)</span></sub> |
| Ours | 53.09<sub><span style="color: gray"> ($\pm$ 0.85)</span></sub> | 77.12<sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | 80.04<sub><span style="color: gray"> ($\pm$ 0.39)</span></sub> | 80.99<sub><span style="color: gray"> ($\pm$ 0.48)</span></sub> | 81.30<sub><span style="color: gray"> ($\pm$ 0.41)</span></sub> | 82.00<sub><span style="color: gray"> ($\pm$ 0.47)</span></sub> | 81.54<sub><span style="color: gray"> ($\pm$ 0.64)</span></sub> | 82.05<sub><span style="color: gray"> ($\pm$ 0.29)</span></sub> | 82.41<sub><span style="color: gray"> ($\pm$ 0.51)</span></sub> | **82.43**<sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> |
| $\Delta$ | 0.00 | +14.69 | +14.60 | +13.46 | +12.85 | +13.55 | +13.88 | +14.23 | +15.32 | +15.67 |

DDIM, 64 steps/block, uniform-$\gamma$ schedule, $\tau=0.3$\

| Guidance $w$ | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Context/no-SC | 42.93<sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | 46.65<sub><span style="color: gray"> ($\pm$ 1.08)</span></sub> | 50.00<sub><span style="color: gray"> ($\pm$ 0.81)</span></sub> | 50.85<sub><span style="color: gray"> ($\pm$ 0.61)</span></sub> | **50.91**<sub><span style="color: gray"> ($\pm$ 0.86)</span></sub> | 50.43<sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | 49.39<sub><span style="color: gray"> ($\pm$ 1.30)</span></sub> | 43.23<sub><span style="color: gray"> ($\pm$ 1.20)</span></sub> | 40.85<sub><span style="color: gray"> ($\pm$ 2.07)</span></sub> |
| Ours | 42.93<sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | 53.96<sub><span style="color: gray"> ($\pm$ 0.95)</span></sub> | 56.04<sub><span style="color: gray"> ($\pm$ 1.16)</span></sub> | **56.22**<sub><span style="color: gray"> ($\pm$ 0.83)</span></sub> | 54.09<sub><span style="color: gray"> ($\pm$ 1.22)</span></sub> | 54.51<sub><span style="color: gray"> ($\pm$ 0.89)</span></sub> | 54.02<sub><span style="color: gray"> ($\pm$ 0.78)</span></sub> | 43.66<sub><span style="color: gray"> ($\pm$ 1.52)</span></sub> | 31.22<sub><span style="color: gray"> ($\pm$ 1.62)</span></sub> |
| $\Delta$ | 0.00 | +7.31 | +6.04 | +5.37 | +3.18 | +4.08 | +4.63 | +0.43 | -9.63 |

DDPM, 256 steps/block, EDM $\rho=7$ schedule, $\tau=1$\

| Guidance $w$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Context/no-SC | 13.23<sub><span style="color: gray"> ($\pm$ 1.50)</span></sub> | 20.85<sub><span style="color: gray"> ($\pm$ 2.29)</span></sub> | 25.73<sub><span style="color: gray"> ($\pm$ 1.51)</span></sub> | 27.93<sub><span style="color: gray"> ($\pm$ 1.66)</span></sub> | 29.57<sub><span style="color: gray"> ($\pm$ 1.03)</span></sub> | 29.76<sub><span style="color: gray"> ($\pm$ 1.75)</span></sub> | 31.40<sub><span style="color: gray"> ($\pm$ 2.07)</span></sub> | 32.38<sub><span style="color: gray"> ($\pm$ 1.88)</span></sub> | **32.50**<sub><span style="color: gray"> ($\pm$ 2.26)</span></sub> | 30.00<sub><span style="color: gray"> ($\pm$ 1.35)</span></sub> |
| Ours | 13.23<sub><span style="color: gray"> ($\pm$ 1.50)</span></sub> | 32.62<sub><span style="color: gray"> ($\pm$ 1.98)</span></sub> | 40.55<sub><span style="color: gray"> ($\pm$ 1.79)</span></sub> | 44.63<sub><span style="color: gray"> ($\pm$ 1.07)</span></sub> | 46.71<sub><span style="color: gray"> ($\pm$ 1.82)</span></sub> | 46.22<sub><span style="color: gray"> ($\pm$ 2.12)</span></sub> | 45.24<sub><span style="color: gray"> ($\pm$ 1.49)</span></sub> | 45.61<sub><span style="color: gray"> ($\pm$ 1.03)</span></sub> | **46.95**<sub><span style="color: gray"> ($\pm$ 1.73)</span></sub> | 45.37<sub><span style="color: gray"> ($\pm$ 1.63)</span></sub> |
| $\Delta$ | 0.00 | +11.77 | +14.82 | +16.70 | +17.14 | +16.46 | +13.84 | +13.23 | +14.45 | +15.37 |

#### Results.

As shown in Table 12 and Table 13, the fully unconditional bad prediction (ours) is consistently stronger in the useful guidance range: it almost wins every matched CFG weight in sweep on both tasks and both samplers, and, tuned over the sweep, reaches a higher ceiling in each task. Thus, we conclude that the advantage shown here is not an artifact of using different guidance search ranges.

## E.6 Ablation Study: Steering in Logit Space instead of Embedding Space

\[Back to Sec. 4.2 in the main paper.\]

Both steering knobs introduced in Sec. 4.2 act on the predicted clean embedding ${\mathbf e}_\theta \in \mathbb{R}^{L'\times d_e}$, equivalently on the score or velocity. Recall that our denoiser leverages *categorical reparameterization*, i.e., ${\mathbf e}_\theta=\operatorname{softmax}({\boldsymbol{\ell}}_\theta){\mathbf E}={\mathbf x}_\theta{\mathbf E}$, where ${\boldsymbol{\ell}}_\theta \in \mathbb{R}^{L' \times V}$ are the predicted logits, and $\operatorname{softmax}$ operates in the vocabulary dimension. Thus, a natural alternative is to apply the same operations to ${\boldsymbol{\ell}}_\theta$ before the $\operatorname{softmax}$. This is the form of guidance used by discrete dLMs, which does not have embedding-space prediction to steer \[61, 49, 69\] (Sec. A).

#### Logit-space CFG (LCFG).

Reusing the notations in Sec. E.5, with the same fully unconditional bad prediction, we do softmax on the extrapolated logits: $$\begin{align*}
    {\mathbf e}^{w,\text{logit}}_\theta
    := \operatorname{softmax}({\boldsymbol{\ell}}^{\varnothing,{\mathbf 0}}_\theta + w\,[{\boldsymbol{\ell}}^{+}_\theta-{\boldsymbol{\ell}}^{\varnothing,{\mathbf 0}}_\theta]){\mathbf E},
    \qquad w\ge 1,
\end{align*}$$ against our default ${\mathbf e}^{w}_\theta={\mathbf e}^{\varnothing,{\mathbf 0}}_\theta+w[{\mathbf e}^{+}_\theta-{\mathbf e}^{\varnothing,{\mathbf 0}}_\theta]$ of Eq. CFG, which extrapolates after the softmax. The two coincide at $w=1$ (i.e., no guidance).

#### Logit temperature (LT).

This is the analogue of ST in logit space, which rescales the conditional logits themselves: $$\begin{align*}
    {\mathbf e}^{T}_\theta := \operatorname{softmax}\Big(\frac{{\boldsymbol{\ell}}^{+}_\theta}{T}\Big){\mathbf E},
    \qquad T\in[0,1],
\end{align*}$$ where $T=1$ recovers the conditional mean embedding prediction (i.e., no guidance), and smaller $T$ sharpens. The $T\to 0$ limit is the maximum a posteriori (MAP) denoiser ${\mathbf e}^{0}_\theta={\mathbf E}[\argmax{\boldsymbol{\ell}}^{+}_\theta]$, which snaps the prediction onto a single vocabulary embedding.

We remark that both operations change the trajectory only; tokens are still read out as the $\argmax$ of the conditional logits at the final step $t=0$, exactly as in Sec. 4.1 and Algorithm 2. Also, LCFG does not cost extra compute compared with the embedding-space counterpart, since we need to get both conditional and unconditional logit predictions.

#### Experimental setup.

We use the setting identical to the default in Sec. E.5. We use the same *Sigma*-*unreg*-3B checkpoint with block length $32$, the full GSM8K and HumanEval evaluation sets, and generate 10 responses per problem. DDIM uses $64$ steps/block on a uniform-$\gamma$ time discretization with $\tau=0.3$, and DDPM uses $256$ steps/block on the EDM $\rho=7$ time discretization and $\tau=1$.

| Setting | Guidance space | $w=1$ | $w=2$ | $w=3$ | $w=4$ | $w=5$ | Tuned best |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| GSM8K, DDIM $64$ steps, $\tau=0.3$ | Logit | 68.13<sub><span style="color: gray"> ($\pm$ 0.38)</span></sub> | **83.49**<sub><span style="color: gray"> ($\pm$ 0.22)</span></sub> | 81.55<sub><span style="color: gray"> ($\pm$ 0.41)</span></sub> | 77.08<sub><span style="color: gray"> ($\pm$ 0.41)</span></sub> | 67.78<sub><span style="color: gray"> ($\pm$ 0.53)</span></sub> | **83.49**<sub><span style="color: gray"> ($\pm$ 0.22)</span></sub> ($w=2$) |
|  | Embedding (ours) | 68.13<sub><span style="color: gray"> ($\pm$ 0.38)</span></sub> | 82.52<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 82.84<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 83.04<sub><span style="color: gray"> ($\pm$ 0.20)</span></sub> | **83.19**<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 83.19<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> ($w=5$) |
| GSM8K, DDPM $256$ steps, $\tau=1$ | Logit | 53.09<sub><span style="color: gray"> ($\pm$ 0.85)</span></sub> | **76.76**<sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> | 75.16<sub><span style="color: gray"> ($\pm$ 0.79)</span></sub> | 69.48<sub><span style="color: gray"> ($\pm$ 0.59)</span></sub> | 60.77<sub><span style="color: gray"> ($\pm$ 0.99)</span></sub> | 76.76<sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> ($w=2$) |
|  | Embedding (ours) | 53.09<sub><span style="color: gray"> ($\pm$ 0.85)</span></sub> | 77.12<sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | 80.04<sub><span style="color: gray"> ($\pm$ 0.39)</span></sub> | 80.99<sub><span style="color: gray"> ($\pm$ 0.48)</span></sub> | **81.30**<sub><span style="color: gray"> ($\pm$ 0.41)</span></sub> | **82.43**<sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> ($w=10$) |
| HumanEval, DDIM $64$ steps, $\tau=0.3$ | Logit | 42.93<sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | **53.78**<sub><span style="color: gray"> ($\pm$ 1.09)</span></sub> | 39.15<sub><span style="color: gray"> ($\pm$ 1.13)</span></sub> | 20.67<sub><span style="color: gray"> ($\pm$ 0.84)</span></sub> | 12.68<sub><span style="color: gray"> ($\pm$ 0.47)</span></sub> | 53.78<sub><span style="color: gray"> ($\pm$ 1.09)</span></sub> ($w=2$) |
|  | Embedding (ours) | 42.93<sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | 53.96<sub><span style="color: gray"> ($\pm$ 0.95)</span></sub> | 56.04<sub><span style="color: gray"> ($\pm$ 1.16)</span></sub> | **56.22**<sub><span style="color: gray"> ($\pm$ 0.83)</span></sub> | 54.09<sub><span style="color: gray"> ($\pm$ 1.22)</span></sub> | **56.22**<sub><span style="color: gray"> ($\pm$ 0.83)</span></sub> ($w=4$) |
| HumanEval, DDPM $256$ steps, $\tau=1$ | Logit | 13.23<sub><span style="color: gray"> ($\pm$ 1.50)</span></sub> | **29.70**<sub><span style="color: gray"> ($\pm$ 2.69)</span></sub> | 22.68<sub><span style="color: gray"> ($\pm$ 1.36)</span></sub> | 14.51<sub><span style="color: gray"> ($\pm$ 2.14)</span></sub> | 9.76<sub><span style="color: gray"> ($\pm$ 0.48)</span></sub> | 29.70<sub><span style="color: gray"> ($\pm$ 2.69)</span></sub> ($w=2$) |
|  | Embedding (ours) | 13.23<sub><span style="color: gray"> ($\pm$ 1.50)</span></sub> | 32.62<sub><span style="color: gray"> ($\pm$ 1.98)</span></sub> | 40.55<sub><span style="color: gray"> ($\pm$ 1.79)</span></sub> | 44.63<sub><span style="color: gray"> ($\pm$ 1.07)</span></sub> | **46.71**<sub><span style="color: gray"> ($\pm$ 1.82)</span></sub> | **46.95**<sub><span style="color: gray"> ($\pm$ 1.73)</span></sub> ($w=9$) |

| $T$ | $1$ | $\frac12$ | $\frac13$ | $\frac14$ | $\frac15$ | $\frac1{10}$ | $0$ (MAP) |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| LT at $T$ | 52.44<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 76.88<sub><span style="color: gray"> ($\pm$ 0.62)</span></sub> | 79.07<sub><span style="color: gray"> ($\pm$ 0.38)</span></sub> | 78.97<sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> | **79.11**<sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | 78.74<sub><span style="color: gray"> ($\pm$ 0.23)</span></sub> | 78.61<sub><span style="color: gray"> ($\pm$ 0.33)</span></sub> |
| LCFG at $w=\frac1T$ | 52.44<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 76.76<sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> | 75.16<sub><span style="color: gray"> ($\pm$ 0.79)</span></sub> | 69.48<sub><span style="color: gray"> ($\pm$ 0.59)</span></sub> | 60.77<sub><span style="color: gray"> ($\pm$ 0.99)</span></sub> | — | — |
| $\Delta$ (LT $-$ LCFG) | 0.00 | +0.12 | +3.91 | +9.49 | +18.34 | — | — |

| $T$ | $1$ | $\frac12$ | $\frac13$ | $\frac15$ | $0$ (MAP) |
|:--:|:--:|:--:|:--:|:--:|:--:|
| No guidance ($w=1$) | 68.18<sub><span style="color: gray"> ($\pm$ 0.33)</span></sub> | **77.60**<sub><span style="color: gray"> ($\pm$ 0.23)</span></sub> | 77.42<sub><span style="color: gray"> ($\pm$ 0.35)</span></sub> | 76.13<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 71.83<sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> |
| Embedding CFG at $w=5$ | **83.19**<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 81.44<sub><span style="color: gray"> ($\pm$ 0.19)</span></sub> | 81.49<sub><span style="color: gray"> ($\pm$ 0.25)</span></sub> | 79.96<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 76.84<sub><span style="color: gray"> ($\pm$ 0.44)</span></sub> |

#### Results.

Logit-space CFG (LCFG) peaks at $w=2$ in all four settings, whereas embedding-space CFG improves up to $w=4\sim10$; at their respective optima, LCFG gains only $0.30$ points on GSM8K/DDIM and loses $2.44\sim17.26$ points elsewhere (Table 14). Logit temperature (LT) provides effective sharpening without a second branch: on DDPM, lowering $T$ from $1$ to $1/5$ raises GSM8K from $52.44$ to $79.11$, while the MAP endpoint $T=0$ retains $78.61$ (Table 15). Relative to matched sharpening ($T=1/w$), the unconditional branch in LCFG contributes negligibly at $w=2$ and hurts at larger weights. LT also complements ST, adding $9.42$ points on DDIM with ST $=0.3$, but reduces accuracy when combined with both CFG and ST (Table 16). We therefore retain embedding-space CFG and ST as the default choice.

## E.7 Ablation Study: Commit-Stride Sampling

\[Back to Sec. 4 in the main paper.\]

Beyond blockwise decoding of $L'$ tokens per denoising window, we further introduce a *commit stride* $S \in \{1, \dots, L'\}$. Each denoising window still runs the same blockwise reverse process over a block of fresh Gaussian noise with length $L'=32$, but only the leading $S \in \{8, 16, 32\}$ tokens are committed back into the causal KV cache; the remaining $L' - S$ tail positions are discarded and re-drawn as fresh noise in the next window (which is shifted forward by $S$ absolute positions). Setting $S\gets L'$ recovers the default block-decoding method. The pseudocode for commit stride can be found in Algorithm 2. This is a pure inference-time technique that further improves the output quality even under matched compute budgets, as we will see below.

#### Setup.

We evaluate on the base models of Table 1 and Table 2: *Sigma*-*unreg*-3B/8B, both with block size $L' = 32$. Decoding invariants match the diffusion-mode rows of Table 1. For each stride, CFG $w$ and ST $\tau$ are chosen based on the number of DDIM steps per window (Table 10): $(w,\tau) = (3,0.2)$ at $\geq 64$ steps, $(3,0.3)$ at $32$ steps, $(3,0.5)$ at $16$ steps, and $(3,0.8)$ at $8$ steps. All cells generate $10$ samples for each prompt and report mean $\pm$ two standard errors (Sec. E.3).

#### Nominal vs. true NFE.

For simplicity, we match compute cost by *nominal* NFE, defined as the number of denoiser forward passes required to commit $L'=32$ tokens under the given (steps, stride) pair: $$\text{Nominal~NFE} \;:=\; \frac{NL'}{S},$$ where $N$ is the number of diffusion steps per denoising window. Since every denoising window operates on the *same* $L'$-wide noisy block appended to the same-length clean prefix, one forward pass costs the same FLOPs regardless of $S$.

| Sampler | Nom. NFE | Steps | Stride | GSM8K | Minerva Math | HumanEval | HumanEval+ | MBPP | MBPP+ | Avg. |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| DDPM ($w{=}2,\tau{=}0.1$) | 256 | 256 | 32 | 84.50<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 64.60<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 59.45<sub><span style="color: gray"> ($\pm$ 1.30)</span></sub> | 53.84<sub><span style="color: gray"> ($\pm$ 1.29)</span></sub> | 52.32<sub><span style="color: gray"> ($\pm$ 0.73)</span></sub> | 71.32<sub><span style="color: gray"> ($\pm$ 0.91)</span></sub> | 64.34 |
| DDIM ($w{=}3,\tau{=}0.2$) | 256 | 128 | 16 | 85.70<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | 64.68<sub><span style="color: gray"> ($\pm$ 0.20)</span></sub> | 60.67<sub><span style="color: gray"> ($\pm$ 0.80)</span></sub> | 54.88<sub><span style="color: gray"> ($\pm$ 0.84)</span></sub> | 55.52<sub><span style="color: gray"> ($\pm$ 0.36)</span></sub> | 72.14<sub><span style="color: gray"> ($\pm$ 0.34)</span></sub> | 65.60 |
| DDIM ($w{=}3,\tau{=}0.2$) | 256 | 64 | 8 | 84.94<sub><span style="color: gray"> ($\pm$ 0.17)</span></sub> | **64.73**<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 61.52<sub><span style="color: gray"> ($\pm$ 0.76)</span></sub> | 56.10<sub><span style="color: gray"> ($\pm$ 0.62)</span></sub> | **58.86**<sub><span style="color: gray"> ($\pm$ 0.35)</span></sub> | **75.87**<sub><span style="color: gray"> ($\pm$ 0.40)</span></sub> | **67.00** |
| DDIM ($w{=}3,\tau{=}0.2$) | 128 | 128 | 32 | 83.78<sub><span style="color: gray"> ($\pm$ 0.11)</span></sub> | 63.89<sub><span style="color: gray"> ($\pm$ 0.13)</span></sub> | 59.15<sub><span style="color: gray"> ($\pm$ 0.68)</span></sub> | 53.17<sub><span style="color: gray"> ($\pm$ 0.87)</span></sub> | 50.48<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 68.12<sub><span style="color: gray"> ($\pm$ 0.51)</span></sub> | 63.10 |
| DDIM ($w{=}3,\tau{=}0.2$) | 128 | 64 | 16 | **85.82**<sub><span style="color: gray"> ($\pm$ 0.09)</span></sub> | 64.24<sub><span style="color: gray"> ($\pm$ 0.14)</span></sub> | 60.73<sub><span style="color: gray"> ($\pm$ 0.83)</span></sub> | 54.63<sub><span style="color: gray"> ($\pm$ 0.85)</span></sub> | 54.06<sub><span style="color: gray"> ($\pm$ 0.30)</span></sub> | 71.56<sub><span style="color: gray"> ($\pm$ 0.44)</span></sub> | 65.17 |
| DDIM ($w{=}3,\tau{=}0.3$) | 128 | 32 | 8 | 84.17<sub><span style="color: gray"> ($\pm$ 0.29)</span></sub> | 64.44<sub><span style="color: gray"> ($\pm$ 0.22)</span></sub> | **62.13**<sub><span style="color: gray"> ($\pm$ 0.63)</span></sub> | **56.34**<sub><span style="color: gray"> ($\pm$ 0.49)</span></sub> | 57.56<sub><span style="color: gray"> ($\pm$ 0.61)</span></sub> | 74.68<sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> | 66.55 |
| DDIM ($w{=}3,\tau{=}0.2$) | 64 | 64 | 32 | 82.93<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | 63.93<sub><span style="color: gray"> ($\pm$ 0.13)</span></sub> | 56.89<sub><span style="color: gray"> ($\pm$ 0.73)</span></sub> | 50.91<sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | 49.26<sub><span style="color: gray"> ($\pm$ 0.27)</span></sub> | 66.35<sub><span style="color: gray"> ($\pm$ 0.35)</span></sub> | 61.71 |
| DDIM ($w{=}3,\tau{=}0.3$) | 64 | 32 | 16 | 85.21<sub><span style="color: gray"> ($\pm$ 0.25)</span></sub> | 63.44<sub><span style="color: gray"> ($\pm$ 0.16)</span></sub> | 59.82<sub><span style="color: gray"> ($\pm$ 0.92)</span></sub> | 54.27<sub><span style="color: gray"> ($\pm$ 1.16)</span></sub> | 51.88<sub><span style="color: gray"> ($\pm$ 0.62)</span></sub> | 69.87<sub><span style="color: gray"> ($\pm$ 0.49)</span></sub> | 64.08 |
| DDIM ($w{=}3,\tau{=}0.5$) | 64 | 16 | 8 | 83.95<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 62.97<sub><span style="color: gray"> ($\pm$ 0.23)</span></sub> | 59.63<sub><span style="color: gray"> ($\pm$ 1.06)</span></sub> | 53.66<sub><span style="color: gray"> ($\pm$ 0.94)</span></sub> | 54.90<sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> | 73.10<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 64.70 |
| DDIM ($w{=}3,\tau{=}0.3$) | 32 | 32 | 32 | 81.91<sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | 62.76<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 56.59<sub><span style="color: gray"> ($\pm$ 1.31)</span></sub> | 50.67<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 47.26<sub><span style="color: gray"> ($\pm$ 0.46)</span></sub> | 63.49<sub><span style="color: gray"> ($\pm$ 0.77)</span></sub> | 60.45 |
| DDIM ($w{=}3,\tau{=}0.5$) | 32 | 16 | 16 | 82.40<sub><span style="color: gray"> ($\pm$ 0.38)</span></sub> | 62.37<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 56.77<sub><span style="color: gray"> ($\pm$ 0.82)</span></sub> | 51.52<sub><span style="color: gray"> ($\pm$ 0.90)</span></sub> | 50.12<sub><span style="color: gray"> ($\pm$ 0.71)</span></sub> | 67.72<sub><span style="color: gray"> ($\pm$ 0.46)</span></sub> | 61.82 |
| DDIM ($w{=}3,\tau{=}0.8$) | 32 | 8 | 8 | 80.60<sub><span style="color: gray"> ($\pm$ 0.47)</span></sub> | 59.48<sub><span style="color: gray"> ($\pm$ 0.22)</span></sub> | 52.56<sub><span style="color: gray"> ($\pm$ 1.94)</span></sub> | 46.95<sub><span style="color: gray"> ($\pm$ 1.86)</span></sub> | 46.50<sub><span style="color: gray"> ($\pm$ 0.80)</span></sub> | 60.50<sub><span style="color: gray"> ($\pm$ 1.02)</span></sub> | 57.76 |

Table 17: **Commit-stride ablation on *Sigma*-*unreg*-3B.** Same six generative reasoning tasks as Table 1. *Nom. NFE* is the nominal number of forward passes per $32$ committed tokens (i.e., $\text{steps}/\text{stride} \times 32$). All DDIM rows use the uniform-$\gamma$ schedule; the DDPM row uses the EDM $\rho = 7$ schedule. Rows within each nominal-NFE bucket are directly compute-comparable. Mean $\pm$ two standard errors across $10$ sampling lanes. **Bold** marks the best value per column across the stride sweep.

| Sampler | Nom. NFE | Steps | Stride | GSM8K | Minerva Math | HumanEval | HumanEval+ | MBPP | MBPP+ | Avg. |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| DDPM ($w{=}2,\tau{=}0.1$) | 256 | 256 | 32 | 89.07<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 67.47<sub><span style="color: gray"> ($\pm$ 0.20)</span></sub> | **61.40**<sub><span style="color: gray"> ($\pm$ 1.73)</span></sub> | **57.44**<sub><span style="color: gray"> ($\pm$ 1.62)</span></sub> | 64.78<sub><span style="color: gray"> ($\pm$ 0.54)</span></sub> | 77.83<sub><span style="color: gray"> ($\pm$ 0.72)</span></sub> | 69.66 |
| DDIM ($w{=}3,\tau{=}0.2$) | 256 | 128 | 16 | 88.64<sub><span style="color: gray"> ($\pm$ 0.11)</span></sub> | 67.59<sub><span style="color: gray"> ($\pm$ 0.10)</span></sub> | 60.91<sub><span style="color: gray"> ($\pm$ 0.64)</span></sub> | 55.67<sub><span style="color: gray"> ($\pm$ 0.60)</span></sub> | 67.44<sub><span style="color: gray"> ($\pm$ 0.35)</span></sub> | **81.75**<sub><span style="color: gray"> ($\pm$ 0.33)</span></sub> | 70.33 |
| DDIM ($w{=}3,\tau{=}0.2$) | 256 | 64 | 8 | **90.17**<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | **68.82**<sub><span style="color: gray"> ($\pm$ 0.20)</span></sub> | 60.49<sub><span style="color: gray"> ($\pm$ 0.98)</span></sub> | 53.96<sub><span style="color: gray"> ($\pm$ 0.93)</span></sub> | **67.72**<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 81.35<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | **70.42** |
| DDIM ($w{=}3,\tau{=}0.2$) | 128 | 128 | 32 | 88.70<sub><span style="color: gray"> ($\pm$ 0.14)</span></sub> | 67.28<sub><span style="color: gray"> ($\pm$ 0.09)</span></sub> | 58.48<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 52.68<sub><span style="color: gray"> ($\pm$ 1.00)</span></sub> | 63.22<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 76.85<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 67.87 |
| DDIM ($w{=}3,\tau{=}0.2$) | 128 | 64 | 16 | 88.76<sub><span style="color: gray"> ($\pm$ 0.17)</span></sub> | 67.63<sub><span style="color: gray"> ($\pm$ 0.17)</span></sub> | 59.33<sub><span style="color: gray"> ($\pm$ 1.06)</span></sub> | 53.54<sub><span style="color: gray"> ($\pm$ 0.94)</span></sub> | 66.62<sub><span style="color: gray"> ($\pm$ 0.42)</span></sub> | 80.90<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 69.46 |
| DDIM ($w{=}3,\tau{=}0.3$) | 128 | 32 | 8 | 89.61<sub><span style="color: gray"> ($\pm$ 0.24)</span></sub> | 68.11<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | 61.22<sub><span style="color: gray"> ($\pm$ 0.55)</span></sub> | 55.18<sub><span style="color: gray"> ($\pm$ 0.69)</span></sub> | 66.22<sub><span style="color: gray"> ($\pm$ 0.49)</span></sub> | 80.19<sub><span style="color: gray"> ($\pm$ 0.34)</span></sub> | 70.09 |
| DDIM ($w{=}3,\tau{=}0.2$) | 64 | 64 | 32 | 88.68<sub><span style="color: gray"> ($\pm$ 0.19)</span></sub> | 67.30<sub><span style="color: gray"> ($\pm$ 0.18)</span></sub> | 58.90<sub><span style="color: gray"> ($\pm$ 0.71)</span></sub> | 52.56<sub><span style="color: gray"> ($\pm$ 0.54)</span></sub> | 61.96<sub><span style="color: gray"> ($\pm$ 0.36)</span></sub> | 76.35<sub><span style="color: gray"> ($\pm$ 0.28)</span></sub> | 67.62 |
| DDIM ($w{=}3,\tau{=}0.3$) | 64 | 32 | 16 | 88.15<sub><span style="color: gray"> ($\pm$ 0.33)</span></sub> | 67.58<sub><span style="color: gray"> ($\pm$ 0.21)</span></sub> | 58.05<sub><span style="color: gray"> ($\pm$ 1.09)</span></sub> | 52.80<sub><span style="color: gray"> ($\pm$ 0.98)</span></sub> | 65.32<sub><span style="color: gray"> ($\pm$ 0.41)</span></sub> | 78.10<sub><span style="color: gray"> ($\pm$ 0.59)</span></sub> | 68.33 |
| DDIM ($w{=}3,\tau{=}0.5$) | 64 | 16 | 8 | 88.45<sub><span style="color: gray"> ($\pm$ 0.31)</span></sub> | 67.21<sub><span style="color: gray"> ($\pm$ 0.26)</span></sub> | 61.40<sub><span style="color: gray"> ($\pm$ 1.73)</span></sub> | 55.67<sub><span style="color: gray"> ($\pm$ 1.31)</span></sub> | 61.92<sub><span style="color: gray"> ($\pm$ 0.77)</span></sub> | 75.21<sub><span style="color: gray"> ($\pm$ 0.73)</span></sub> | 68.31 |
| DDIM ($w{=}3,\tau{=}0.3$) | 32 | 32 | 32 | 87.78<sub><span style="color: gray"> ($\pm$ 0.33)</span></sub> | 67.13<sub><span style="color: gray"> ($\pm$ 0.15)</span></sub> | 58.54<sub><span style="color: gray"> ($\pm$ 1.04)</span></sub> | 53.17<sub><span style="color: gray"> ($\pm$ 1.27)</span></sub> | 59.54<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 74.15<sub><span style="color: gray"> ($\pm$ 0.43)</span></sub> | 66.72 |
| DDIM ($w{=}3,\tau{=}0.5$) | 32 | 16 | 16 | 87.04<sub><span style="color: gray"> ($\pm$ 0.35)</span></sub> | 67.14<sub><span style="color: gray"> ($\pm$ 0.27)</span></sub> | 58.41<sub><span style="color: gray"> ($\pm$ 1.22)</span></sub> | 53.29<sub><span style="color: gray"> ($\pm$ 1.19)</span></sub> | 60.46<sub><span style="color: gray"> ($\pm$ 0.39)</span></sub> | 73.41<sub><span style="color: gray"> ($\pm$ 0.51)</span></sub> | 66.63 |
| DDIM ($w{=}3,\tau{=}0.8$) | 32 | 8 | 8 | 85.91<sub><span style="color: gray"> ($\pm$ 0.29)</span></sub> | 64.57<sub><span style="color: gray"> ($\pm$ 0.22)</span></sub> | 55.98<sub><span style="color: gray"> ($\pm$ 1.46)</span></sub> | 50.61<sub><span style="color: gray"> ($\pm$ 1.75)</span></sub> | 52.74<sub><span style="color: gray"> ($\pm$ 0.85)</span></sub> | 64.44<sub><span style="color: gray"> ($\pm$ 0.87)</span></sub> | 62.38 |

Table 18: **Commit-stride ablation on *Sigma*-*unreg*-8B.** Same six tasks as Table 2; conventions match Table 17. **Bold** marks the best value per column across the stride sweep.

#### Results.

We present the results for commit-stride sampling for *Sigma*-*unreg*-3B/8B in Table 17 and Table 18, respectively. The tables sweep all three strides $S \in \{8, 16, 32\}$ within each nominal-NFE bucket $\{256, 128, 64, 32\}$. At the top NFE (nominal $256$), the DDIM $64$ steps / stride $8$ row is the best on both models: it beats the tuned DDPM-256 baseline of Table 1 and Table 2 by $+2.66$ average points on 3B and $+0.76$ on 8B, with the largest per-task gains on the coding benchmarks such as MBPP. The same ordering holds down to around nominal $64$: committing fewer tokens per window (i.e., smaller stride $S$) improves the average monotonically. At nominal $128$ NFE, DDIM $32$ steps / stride $8$ reaches within a point of the top budget on both sizes, and still above the full-stride DDPM-256 baselines. The benefit of a smaller stride disappears once it forces the per-window step count below roughly $16$: at nominal $32$, stride $8$ leaves only $8$ steps per window, and its coarse time grid collapses quality due to larger discretization error, falling below the stride-$16$ and stride-$32$ rows at the same budget.

## E.8 Pass@$k$ Evaluation 

\[Back to Sec. 4.4 in the main paper.\]

We study inference-time scaling in two distinct evaluation regimes. First, we compare the pretrained 3B models on MBPP; second, we compare the instruct 3B models on AIME 2025.

#### MBPP for base models.

![](images/fdec502b0b18d6c095f24ef97d25ca574258be3a16bf39d5974a081f583af509.webp)

Figure 17: **Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> on MBPP of *Sigma*-3B, *Sigma*-*distill*-3B and NLD-3B.** *Left:* At each <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>, each family uses the best configuration in its tested sampler grid; *Right:* Fixed sampler configuration picked by highest pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy: NLD-3B <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><mi>ϑ</mi><mo>=</mo><mn>0.9</mn><mo>,</mo><mi>T</mi><mo>=</mo><mn>0.3</mn><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(\vartheta=0.9,T=0.3)</annotation></semantics></math>, *Sigma*-3B <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><mi>D</mi><mi>D</mi><mi>P</mi><mi>M</mi><mo>,</mo><mi>w</mi><mo>=</mo><mn>2</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.1</mn><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(DDPM, w=2,\tau=0.1)</annotation></semantics></math>, *Sigma*-*distill*-3B have a fixed sampler (no CFG/ST).

We compare *Sigma*-3B, *Sigma*-*distill*-3B and NLD-3B \[29\] on MBPP, drawing 256 generations per problem for every configuration. Both models use block size 32. *Sigma*-3B uses DDPM with 256 steps/block and the EDM $\rho=7$ schedule, sweeping CFG $w\in\{1,2,3\}$ and ST $\tau\in\{0.1,0.4,0.7,1.0\}$; NLD-3B uses 32 transfer steps per block, sweeping confidence threshold $\vartheta\in\{0.8,0.9\}$ and temperature $T\in\{0.3,0.6,1.0\}$; *Sigma*-*distill*-3B use 4 and 8 NFEs and dedicated sampler without any post-hoc guidance. Candidate draws use different random seeds while preserving identical prompts and few-shot examples across configurations, as in Sec. E.3.

The left panel of Fig. 17 shows the best performance available in each tested sampler grid at every generation budget. As $k$ grows, the *Sigma*-3B setting carrying this curve moves from $\tau=0.1$ to $0.4$, $0.7$, and finally $1.0$, shifting from single-sample quality toward broader coverage. the right panel provides the complementary fixed-configuration result tuned on pass@1 (i.e. that in Table 1). *Sigma*-3B consistently beats NLD=3B by a small, almost constant margin. However, most interesting is the behavior of *Sigma*-*distill*-3B which with only 8-NFEs matches the *Sigma*-3B teacher from $k=32$ onward, and the 4-NFE version closes the gap as $k$ increases, finally matching *Sigma*-3B at $k=256$. This demonstrates that our distilled models exercise *useful* diversity.

r0.4 ![](images/f1dbcb4bc24f74a4287f34b6a4c62114e2a9d4b2fcdfde2cca14a55c43b468b2.webp)

#### AIME 2025 for instruct models.

We repeat the comparison on the *instruct* models, under the same protocol as the benchmark table in Table 4 (harness described in Sec. G.2), on AIME 2025. *Sigma*-3B–*instruct* uses DDIM with 32 steps and the uniform-$\gamma$ schedule, sweeping the five settings $(w,\tau)\in\{(3,0.3),\,(4,0.3),\,(4,0.7),\,(5,0.7),\,(3,1.0)\}$; NLD-3B-Instruct uses confidence-threshold masked decoding with $\vartheta=0.9$ and $T\in\{0.2,0.6,1.0\}$.

The response budgets are 4096 tokens for *Sigma*-3B–*instruct* and 16384 for NLD-3B-Instruct, but the shorter *Sigma* cap is not binding since the reasonable generations (i.e., the samples that are not degenerate, such as repeating the same pattern without emitting EOS token) are all within this length range for both models. The results are in Fig. 18.

## E.9 Wall-Clock Cost of the Packed CFG Forward

\[Back to Sec. 4.2 in the main paper.\]

| Block Size | Stage | No CFG (ms) | Packed CFG (ms) | $\Delta$ | $\Delta\ (\%)$ |
|:--:|:--:|:--:|:--:|:--:|:--:|
| $L'=32$ | Transformer forward | $18.06$ | $18.38$ | $+0.322 \pm 0.181$ | $+1.8$ |
|  | Logit head + cat. reparam. | $1.02$ | $1.50$ | $+0.481 \pm 0.008$ | $+47.2$ |
|  | Total per NFE | $19.08$ | $19.89$ | $+0.804 \pm 0.186$ | $+4.2$ |
| $L'=64$ | Transformer forward | $18.23$ | $18.21$ | $-0.021 \pm 0.159$ | $-0.1$ |
|  | Logit head + cat. reparam. | $1.08$ | $1.60$ | $+0.519 \pm 0.006$ | $+48.3$ |
|  | Total per NFE | $19.31$ | $19.80$ | $+0.498 \pm 0.162$ | $+2.6$ |

Table 19: Wall-clock cost per denoiser evaluation (NFE) of packing the conditional and unconditional CFG branches into one forward pass, at batch size $1$. Times are in milliseconds on H100.

We measure the wall-clock cost of the packed CFG forward with attention mask (Fig. 5) at batch size $1$ compared with the unguided forward. We decode the same set of $16$ GSM8K questions ($8$-shot, prompt length $729\sim814$) with the DDIM sampler at $32$ steps per block, on the first block only. Each question therefore requires $32+1$ forward passes (Algorithm 2). The very first denoiser query of each process involves a one-time CUDA initialization which takes a longer time, so is excluded to avoid biasing the measurement. All runs are performed on one NVIDIA H100 GPU, using *Sigma*-*unreg*-3B with precision `BF16`.

Results in Table 19 show that at $L'=32$ the packed transformer forward costs $+1.8\%$ over the unguided one, and at $L'=64$ it is free to within measurement noise. The per-NFE overhead is dominated by computing the second set of logits, doing softmax, and multiplying by the embedding matrix rather than by attention.

## E.10 Reasoning Trajectory Analysis

\[Back to Sec. 4.4 in the main paper.\]

As noted in Sec. 4.4, we empirically observe less left-to-right bias within a block for *Sigma* compared with the confidence-based masked dLM sampling. We demonstrate this in Fig. 19, where we show a commit order analysis between continuous and discrete dLMs.

![](images/3e6f93f0b1f7fb49df720cee6575dd449957643a240e959d34379bf0c95f52be.webp)

Figure 19: **Token commitment order vs token position for *Sigma*-*unreg*-3B** *Sigma* uses 256-step DDPM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>2</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.1</mn></mrow><annotation encoding="application/x-tex">w=2,\tau=0.1</annotation></semantics></math>) as in Table 1. Generation order averaged across multiple documents and blocks. For *Sigma*-*unreg*-3B, the commitment step <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>t</mi><mi>i</mi></msub><annotation encoding="application/x-tex">t_i</annotation></semantics></math> of position <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>i</mi><annotation encoding="application/x-tex">i</annotation></semantics></math> is defined as the smallest <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>t</mi><annotation encoding="application/x-tex">t</annotation></semantics></math> such that for every step <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>t</mi><mo>′</mo></msup><mo>≥</mo><mi>t</mi></mrow><annotation encoding="application/x-tex">t&#39; \ge t</annotation></semantics></math> up to the final readout, (i) the argmax of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒙</mi><mi>θ</mi></msub><annotation encoding="application/x-tex">\mathbf{x}_\theta</annotation></semantics></math> equals the finally decoded token, and (ii) that argmax is assigned probability at least <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.9</mn><annotation encoding="application/x-tex">0.9</annotation></semantics></math>. The commitment order of position <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>i</mi><annotation encoding="application/x-tex">i</annotation></semantics></math> is the rank of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>t</mi><mi>i</mi></msub><annotation encoding="application/x-tex">t_i</annotation></semantics></math> among <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>t</mi><mn>1</mn></msub><mo>,</mo><mi>…</mi><mo>,</mo><msub><mi>t</mi><mn>32</mn></msub></mrow><annotation encoding="application/x-tex">{t_1,\dots,t_{32}}</annotation></semantics></math> within its block, in ascending order. Positions sharing a commitment step share the lowest rank of the tie.

# F Implementation Details and Additional Results for Few-step Distillation

## F.1 Method and Training Objective

We initialize a student with parameters $\phi$ from the teacher parameters $\theta$, and devise a continuous relaxation of Distribution Matching Distillation (DMD, \[82\]) for language models, inspired by \[77\] and \[27\], to train the student to estimate a clean-context-conditional teacher-generated data distribution $p_\text{teacher}(\cdot \mid {\mathbf c})$. In the following we omit the context conditioning for readability. As detailed in Sec. F.2, this distribution is obtained using the strongest teacher sampler for optimal distributional quality (high NFE and guidance). We choose $p_\text{teacher}$ as the target distribution instead of using the pretraining dataset, as we observed that distillation performance was better for the former, likely due to the inductive bias existing in self-distillation since the student is initialized from the teacher. We ablate this choice along with other design decisions in Sec. F.3.

We train the student on-policy for a specific number of NFEs $M$, i.e., the student should produce its own multi-step mapping from the Gaussian prior to the target data distribution by matching intermediate noisy marginals, following the principle in \[27\]. The training procedure is detailed in Algorithm 3.

At each training iteration, we pick a clean target sample ${\mathbf e}\sim p_\text{teacher}$ and independently initialize the rollout with a near-standard-Gaussian state ${\mathbf e}_1 \sim q_1({\mathbf 0}, \gamma_1)$. The student is rolled out for $M_s \sim \operatorname{Unif}\{0,\dots,M-1\}$ steps from ${\mathbf e}_1$ until a *source state* ${\mathbf e}_s$ with noise level $\gamma_s = \gamma_1 - \frac{M_s}{M} ( \gamma_1 - \gamma_0 )$ using self-conditioning. The multi-step sampler we use for rollout as well as during inference is the consistency-model-style procedure used in \[81, 73\]: $$\begin{equation}
    {\mathbf e}_{t_{n-1}} = \alpha_{t_{n+1}} {\mathbf e}_0^{\phi,t_{n}} + \sigma_{t_{n+1}} {\boldsymbol{\epsilon}}
    \qquad
    {\mathbf e}_0^{\phi,t_{n}} = {\mathbf e}_\phi({\mathbf e}_{t_{n}},\gamma_{t_{n}})
    \qquad
    {\boldsymbol{\epsilon}}\sim \mathcal{N}({\mathbf 0},{\mathbf I})\,,
\end{equation}$$ This means the intermediate states have the exact same noise marginals as the forward variance-preserving process, but the state is centered around the current clean estimate. We detach this prefix rollout and treat its source-state distribution as fixed during the selected student update: the student objective is not differentiated through the earlier rollout steps.

Teacher $\theta$, teacher-generated data $p_{\mathrm{teacher}}$, $M$ NFE count Initialize independent parameter copies $\phi,\eta,\psi \gets \theta$ $\Delta\gamma \gets (\gamma_1-\gamma_0)/M$; $\bar\gamma_j \gets \gamma_1-j\Delta\gamma$ for $j=0,\ldots,M$

**Reference pre-fitting**

$\gamma_u\sim\operatorname{Unif}[\gamma_0,\gamma_1]$; ${\mathbf e}_u\sim q_u({\mathbf e}\mid\gamma_u)$ $\mathcal{L}^\psi_{\mathrm{ref}}\gets
          \mathrm{CE}\big(
          {\mathbf x}, {\mathbf x}_\psi({\mathbf e}_u,\gamma_u)
          \big)$ $\psi \gets \text{AdamW}(\mathcal{L}^\psi_{\mathrm{ref}})$ ${\mathbf x}\sim p_{\mathrm{teacher}}$; ${\mathbf e}\gets{\mathbf x}{\mathbf E}$

**Student rollout**

$M_s\sim\operatorname{Unif}\{0,\ldots,M-1\}$

${\mathbf e}_s\gets\sigma(\gamma_1){\boldsymbol{\epsilon}}$, ${\boldsymbol{\epsilon}}\sim\mathcal{N}({\mathbf 0},{\mathbf I})$; ${\mathbf e}_{\mathrm{SC}}\gets\varnothing$ $\widehat{\mathbf e}_0\gets
          {\mathbf e}_\phi({\mathbf e}_s,\bar\gamma_j;{\mathbf e}_{\mathrm{SC}})$ ${\mathbf e}_s\gets
          \alpha(\bar\gamma_{j+1})\widehat{\mathbf e}_0
          +\sigma(\bar\gamma_{j+1}){\boldsymbol{\epsilon}}$, ${\boldsymbol{\epsilon}}\sim\mathcal{N}({\mathbf 0},{\mathbf I})$ ${\mathbf e}_{\mathrm{SC}}\gets\widehat{\mathbf e}_0$

$\gamma_s\gets\bar\gamma_{M_s}$; $\gamma_r\gets\bar\gamma_{M_s+1}$ ${\mathbf e}_0^{\phi,s}\gets
    {\mathbf e}_\phi(\operatorname{sg}[{\mathbf e}_s],
                     \gamma_s)$

**Auxiliary updates**

$\gamma_t\sim\operatorname{Unif}[\gamma_r,\gamma_s]$; ${\mathbf e}_t^{\phi,s}\sim
          q_t(\operatorname{sg}[{\mathbf e}_0^{\phi,s}]\mid\gamma_t)$ $\mathcal{L}^\eta_{\mathrm{aux}}\gets
          h_t\,\mathrm{CE}\big(
          \operatorname{sg}[{\mathbf x}^{\phi,s}],
          {\mathbf e}_\eta({\mathbf e}_t^{\phi,s},\gamma_t) \big)$ $\eta \gets \text{AdamW}(\mathcal{L}^\eta_\text{aux})$

**Student update**

$\gamma_t\sim\operatorname{Unif}[\gamma_r,\gamma_s]$; ${\mathbf e}_t^{\phi,s}\sim
      q_t(\operatorname{sg}[{\mathbf e}_0^{\phi,s}]\mid\gamma_t)$ $\widehat{\mathbf e}_\eta\gets
      {\mathbf e}_\eta({\mathbf e}_t^{\phi,s},\gamma_t)$; $\widehat{\mathbf e}_\psi\gets
      {\mathbf e}_\psi({\mathbf e}_t^{\phi,s},\gamma_t)$ $\mathcal{L}^\phi_{\mathrm{DMD2\text{-}grad}}\gets
      \frac{1}{R} \displaystyle\sum_{l=1}^{L'}
      \big\langle
      {\mathbf e}_0^{\phi,s,l}, \operatorname{sg}\big[ \widehat{\mathbf e}_\eta - \widehat{\mathbf e}_\psi \big]
      \big\rangle$ $\phi \gets \text{AdamW}(\mathcal{L}^\phi_{\mathrm{DMD2\text{-}grad}})$ $\phi$

From the given source state ${\mathbf e}_s$, the student is called to produce a clean embedding estimate ${\mathbf e}_0^{\phi,s} := {\mathbf e}_\phi({\mathbf e}_s, \gamma_s)$, which is re-noised to a *query noise level* sampled uniformly within the segment starting from the source noise level $\gamma_t \sim \operatorname{Unif}\Big[ \gamma_1 - \frac{M_s+1}{M} ( \gamma_1 - \gamma_0 ) , \gamma_1 - \frac{M_s}{M} ( \gamma_1 - \gamma_0 )  \Big]$. This together yields the re-noised student sample ${\mathbf e}^{\phi, s}_t \sim q_t({\mathbf e}_0^{\phi, s} \mid \gamma_t)$ and we denote the resulting marginal as $q^{\phi, s}_t$. Similarly, the target embedding ${\mathbf e}$ is re-noised to the same query level, yielding a sample ${\mathbf e}_t \sim q_t({\mathbf e}, \gamma_t)$.

These choices of source and query distribution correspond to a specific choice of components described in \[27\]. Like \[27\], we train our students in an on-policy fashion; however, we use fully stochastic transitions as in \[81, 77\] whereas \[27\] used deterministic DDIM transitions. Furthermore, we do not use phase experts but only one set of student weights. As we ablate it later, this specific choice of source and query noise level distributions has a large influence on the overall student quality.

We match the marginals $q^{\phi, s}_t$ and $q_t$ using reverse-KL, which smooths out the training objective compared to directly trying to match clean embedding distributions \[82\]: $$\begin{equation}
    \mathcal{K}_{s,t}(\phi)
    =
    \operatorname{KL}\big( q^{\phi, s}_t \,\|\, q_t \big) \,,
    \qquad
    \mathcal{L}^\phi_\text{DMD}
    =
    \E_{\gamma_s, \gamma_t} \big[ \mathcal{K}_{s,t}(\phi) \big] \,.
\end{equation}$$ Deriving the gradient of $\mathcal{L}^\phi_\text{DMD}$ \[77\] yields the following gradient surrogate loss: $$\begin{equation}
    \mathcal{L}^\phi_\text{DMD-grad} = 
        \E_{\gamma_t, \gamma_s, {\mathbf e}^{\phi,s}_t \sim q_t( {\mathbf e}^{\phi,s}_0 \mid \gamma_t )}
    \Big[
    \; {\mathrm{e}}^{- \gamma_t} \sum_{l=1}^{L'} \big\langle {\mathbf e}_0^{\phi, s, l}, \operatorname{sg}\big[ {\mathbf e}_\eta^l({\mathbf e}^{\phi, s}_t, \gamma_t) - {\mathbf e}_\psi^l({\mathbf e}^{\phi, s}_t, \gamma_t) \big] \big\rangle \Big]\,,
\end{equation}$$ with *reference denoiser* ${\mathbf e}_\psi$ (linked to the so-called “real score estimator” in the literature) and the *auxiliary denoiser* ${\mathbf e}_\eta$ (linked to the “fake score estimator” in the literature). The full derivation is presented in Sec. F.4. The reference denoiser ${\mathbf e}_\psi$ denoises the re-noised student’s samples toward the target distribution $p_\text{teacher}$, while the auxiliary denoiser ${\mathbf e}_\eta$ denoises the re-noised student’s samples toward the student distribution. Steering the student with the detached difference of these two denoisers in Eq. 19 matches the student and target distributions. Following \[77\], we train the categorical auxiliary denoiser with a soft-target cross-entropy against the detached student-produced probabilities: $$\begin{equation}
     \mathcal{L}^\eta_\text{aux} = 
          \E_{\gamma_t, \gamma_s, {\mathbf e}^{\phi,s}_t \sim q_t( {\mathbf e}^{\phi,s}_0 \mid \gamma_t )}
\Big[-\sum_{l=1}^{L'}
\big\langle
\operatorname{sg}[{\mathbf x}^{\phi,s,l}]\,
, \, \log {\mathbf x}^l_{\eta}(\operatorname{sg}[{\mathbf e}^{\phi,s}_t],\gamma_t) 
\big\rangle\Big]\,,
\end{equation}$$ with ${\mathbf e}_\eta = {\mathbf x}_\eta {\mathbf E}$ . Usually the teacher diffusion model serves directly as ${\mathbf e}_\psi$ since it is trained as a denoiser of the pretraining data distribution $p_\mathrm{data}$. However, since our target distribution is $p_\text{teacher}$, i.e., teacher-generated samples rather than the pretraining distribution, we re-fit the reference denoiser (initialized from the teacher) to $p_\text{teacher}$ using cross-entropy: $$\begin{equation}
    \mathcal{L}^\psi_\text{ref} = 
    \E_{\gamma_u \sim \operatorname{Unif}[\gamma_0, \gamma_1], {\mathbf e}\sim p_\text{teacher}, {\mathbf e}_u \sim q_t({\mathbf e}\mid \gamma_u)} 
               \Big[-\sum_{l=1}^{L'}
     \big\langle {\mathbf x}^l ,\, \log{\mathbf x}^l_{\psi}({\mathbf e}_u,\gamma_u) \big\rangle\Big]\,,
\end{equation}$$ with ${\mathbf e}= {\mathbf x}{\mathbf E}$ and ${\mathbf e}_\psi = {\mathbf x}_\psi {\mathbf E}$.

The auxiliary denoiser, the reference denoiser and the main student all use same-state two-call training for self-conditioning \[16\] with probability $p_\text{SC} = 0.25$ while inference carries the previous raw clean prediction, thereby mimicking the original teacher’s training and inference behaviors. The complete training procedure is summarized in Algorithm 3.

## F.2 Implementation Details

#### Target distribution.

The target distribution is a teacher-generated bank containing 65,536 clean prefixes of 256 tokens, taken from the pretraining dataset, and four teacher-generated 32-token continuation blocks per prefix. This bank is generated with the empirically optimal teacher sampler, i.e., 256-step DDPM sampling with self-conditioning enabled and optimal guidance: for *Sigma*-3B this is CFG $w=2$ and ST $\tau=0.1$, whereas for *Sigma*-8B this is CFG $w=3$ and ST $\tau=0.1$.

#### Parameterization and optimization.

All three neural networks are initialized from the same respective teacher checkpoint, with separate trainable parameter copies and optimizers. We copy the embedding matrix, noise schedule and noise endpoints from the teacher and retain them throughout distillation. We detach the source rollout and the SC preliminary prediction, so student gradients pass only through the selected denoising transition, similar to \[27\]. We prefit the reference denoiser ${\mathbf e}_\psi$ for 50 optimizer updates before starting student/auxiliary updates. Each subsequent student update is preceded by four auxiliary updates and four reference updates. We optimize all networks with AdamW with a global batch size of 256, $\beta_1=0.9$, $\beta_2=0.999$, zero weight decay, and unit-norm gradient clipping. The learning rates for each network are selected through gradient balancing and are $3.6\times10^{-7}$ for the student, $1.188\times10^{-5}$ for the auxiliary denoiser, and $10^{-6}$ for the reference denoiser.

In practice, we use the residual-normalization strategy in \[81\] and remove the SNR weight ${\mathrm{e}}^{-\gamma_t}$, thereby replacing Eq. 19 with $$\begin{equation}
    \mathcal{L}^\phi_\text{DMD2-grad} = 
        \E_{\gamma_t, \gamma_s, {\mathbf e}^{\phi,s}_t \sim q_t( {\mathbf e}^{\phi,s}_0 \mid \gamma_t )}
    \Big[
    \; \frac{1}{R} \sum_{l=1}^{L'} \big\langle {\mathbf e}_0^{\phi, s, l}, \operatorname{sg}\big[ {\mathbf e}_\eta^l({\mathbf e}^{\phi, s}_t, \gamma_t) - {\mathbf e}_\psi^l({\mathbf e}^{\phi, s}_t, \gamma_t) \big] \big\rangle \Big]\,,
\end{equation}$$ with the student-to-reference denoiser residual $$\begin{equation}
R = 10^{-6} + \frac{1}{L' d_e}\sum_{l=1}^{L'}
\operatorname{sg}\big[\big\|{\mathbf e}_0^{\phi,s,l}
-{\mathbf e}^l_\psi({\mathbf e}^{\phi,s}_t,\gamma_t)\big\|_1\big] \,.
\end{equation}$$

We further stabilize the auxiliary denoiser training by multiplying its objective in Eq. 20 with $$\begin{equation}
 h_t=\min(1, \, 10 \, \sigma^2(\gamma_t)
    (1-{\mathrm{e}}^{\gamma_r-\gamma_t})) \,,
\end{equation}$$ where $\gamma_r$ is the cleaner endpoint of the selected segment.

## F.3 Additional Results

#### Diversity and pass@$k$.

We demonstrate here that our distribution-matching distillation procedure preserves the diversity of the target teacher distribution, i.e., we do not fall into the pitfall often encountered in DMD methods. We use 512 prompts and sample 8 trajectories per prompt, on 3 benchmarks (GSM8K, MBPP and Novelty-Bench). GSM8K measures math reasoning, MBPP measures coding ability, and Novelty-Bench \[88\] is an open-ended creative writing benchmark which helps us measure actual text diversity and creativity.

We measure pass@$1$ and pass@$8$ accuracies as well as semantic diversity using the Vendi score \[28\]. We compute the Vendi score as the exponentiated Jensen-Shannon entropy of the pairwise similarity matrix between SentenceBERT embeddings of the produced outputs. Results displayed in Fig. 20 and Fig. 21 and Fig. 22 clearly demonstrate that our DMD student recovers the DDPM-256 Vendi score as well as its pass@$8$ accuracy, with as few as 4 diffusion steps. Furthermore, the DDIM-32 *Sigma*-3B (with self-conditioning) teacher has lower diversity and pass@$8$ accuracy than both our *Sigma*-*distill*-3B students and the DDPM-256 *Sigma*-3B, although its pass@$1$ is somewhat comparable to our 4-NFE *Sigma*-*distill*-3B. This suggests that our distilled students balance quality and diversity for only a fraction of the inference cost, which is very promising for, e.g., RL-based post-training.

![](images/9d090a7445b892b9acb1a0f7e701461338e03b4515b7bfeaf8b0f9cdf4548cb7.webp)

Figure 20: Diversity and pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> results on GSM8K 512-prompt subset.

![](images/2e990f1248ec50181918b2f9b8206c3a5e045b9ac0536444ab54be5255cada48.webp)

Figure 21: Diversity and pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> results on MBPP 500-prompt test set.

![](images/e81986f9b2921d9818836bb2d582cf876fbcb2af6e0d86da128c4f762d9e9c38.webp)

Figure 22: Diversity and pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> results on NoveltyBench and NoveltyBench-WildCat 512-prompt test set.

#### Ablation 1: Teacher.

We investigate the influence of the teacher’s geometry on the distillation performance. We observed earlier that improving the regularity of the geometry is key for low-NFE performance. Indeed, the unregularized *Sigma*-*unreg*-3B teacher exhibits local embedding collapse, lowering the global rank participation and creating uncertainty during decoding, which particularly affects coding tasks (see Sec. 4.3 and Table 10). This consequence transfers naturally to the distillation quality, as we notice in Fig. 23 that *Sigma*-3B teaches much stronger students at 4- and 8-NFE in particular.

![](images/622320ea705921198995ef98794911f17d410bd501ec5fef49b45495fd54f06d.webp)

Figure 23: Teacher ablation for DMD distillation at 3B scale. Global batch size 64.

#### Ablation 2: Global Batch Size.

We ablate the effect of global batch size on distillation quality. Increasing the global batch size from 64 to 256 yields large and consistent improvements across NFEs. Increasing batch size above 256 did not further improve results.

![](images/371f6c39d24ec7d4a7b4f9065cec1bdf05f421283793e1c028b823561ce9c6bd.webp)

Figure 24: Global batch size ablation for DMD distillation from *Sigma*-3B teacher.

#### Ablation 3: Query Distributions.

Choosing the query distribution is a key design choice in DMD distillation. After obtaining very good early results with Phased DMD \[27\], we ablated the discrepancies between Phased DMD and plain DMD, and noticed that the source states, the transitions and the source and query distributions were the most discriminative factors. As we kept the consistency-style transitions with fresh Gaussian noise and the student rollout for obtaining our input states, the main remaining difference was the query distribution. We choose three candidate distributions: Uniform, Gumbel fitted to the teacher’s empirical denoising cross-entropy distribution (skewed toward intermediate noise levels), and $\beta(2.5, 1)$ (skewed toward high noise levels); as well as three ranges for the distribution support: the whole range $[\gamma_0, \gamma_1]$, within segment $[\gamma_r, \gamma_t]$, and above segment $[\gamma_t, \gamma_1]$. We conduct this ablation specifically on the 4-NFE distillation setup. In Fig. 25, we observe that using the current segment as the support consistently obtained the best results, and that the exact distribution did not matter so much there. The teacher-CE-fit Gumbel above segment obtained excellent results too, but we noticed that the resulting distillation procedure was very unstable.

![](images/19b6013e30d826acd7494da0cba1cbbc4b6c55219cefec2124e396f35a83f644.webp)

Figure 25: Query distribution ablation for DMD distillation from *Sigma*-3B teacher. Global batch size 64. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>M</mi><mo>=</mo><mn>4</mn></mrow><annotation encoding="application/x-tex">M=4</annotation></semantics></math> NFE distillation.

#### Ablation 4: Self-conditioning and student input.

Using self-conditioning in the student is absolutely key to its generation quality. The self-conditioning probability used during distillation hardly influences the result: for simplicity we retain $p_\text{SC}=0.25$. Using $p_\text{SC}=0$ degraded results slightly, but far worse is deactivating self-conditioning at inference, as shown in Fig. 26.

![](images/cbeedea5d8d050a60a2c81a6945da8ec3380ca0b2ecc5d33d39521207d63d179.webp)

Figure 26: Self-conditioning ablation for DMD distillation from *Sigma*-3B teacher. Global batch size 64.

#### Ablation 5: Training data.

We observe in Fig. 27 that teacher-generated data led to better results than directly using the pretraining dataset. We posit this is due to the inductive bias carried by the student about the target distribution, since it is initialized from the teacher that produced this distribution. We conduct this ablation specifically on the 4-NFE distillation setup.

![](images/99d777a751c728b486b14087b9d4477da344468770bc21e8697e6ace7828e40a.webp)

Figure 27: Data distribution ablation for DMD distillation from *Sigma*-3B teacher. Global batch size 64. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>M</mi><mo>=</mo><mn>4</mn></mrow><annotation encoding="application/x-tex">M=4</annotation></semantics></math> NFE distillation.

#### Ablation 6: Student and auxiliary objectives.

We ablate the choice of student loss weighting (“Norm off SNR on” Eq. 19 vs. “Norm on SNR off” Eq. 22) and the auxiliary denoiser parameterization and objective. “Soft CE” indicates our baseline, i.e., a categorical denoiser (similar to the teacher) trained with cross-entropy on soft probabilities. “MSE” indicates a denoiser augmented with an MLP-parameterized residual connection from Transformer final hidden state to the re-embedded categorical prediction, trained with MSE in the embedding space directly. We conduct this ablation specifically on the 4-NFE distillation setup. The results highlighted in Fig. 28 favor the Soft CE auxiliary objective introduced in \[77\]; the DMD2-type normalization \[81\] does not play a major role, although we informally observed it led to faster and more stable convergence, therefore being favored in our final setup.

![](images/5d4aa42eb85cd72969d612c8488880204b05631b4b5a27b715f27e8afc660b45.webp)

Figure 28: Student objective ablation for DMD distillation from *Sigma*-3B teacher. Global batch size 64. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>M</mi><mo>=</mo><mn>4</mn></mrow><annotation encoding="application/x-tex">M=4</annotation></semantics></math> NFE distillation.

## F.4 Proof: DMD Gradient Surrogate Loss

In this section, we prove the form of the DMD gradient surrogate loss in Eq. 19.

*Proof.* We first fix the source and query noise levels $(\gamma_s,\gamma_t)$. All distributions below are implicitly conditioned on the clean prefix. For this derivation, we hold the source-state sampling distribution fixed, consistently with detaching the on-policy source rollout.

Write $\alpha_t=\alpha(\gamma_t)$ and $\sigma_t=\sigma(\gamma_t)$. The Gaussian corruption admits the reparameterization $$\begin{equation}
    {\mathbf e}_t^{\phi,s}
    =
    \alpha_t {\mathbf e}_0^{\phi,s} + \sigma_t {\boldsymbol{\epsilon}},
    \qquad
    {\mathbf e}_0^{\phi,s} = {\mathbf e}_\phi({\mathbf e}_s,\gamma_s),
    \qquad
    {\boldsymbol{\epsilon}}\sim \mathcal{N}({\mathbf 0},{\mathbf I}).
\end{equation}$$ Our log-noise-to-signal parameterization satisfies $$\begin{equation}
    \gamma_t
    =
    \log \frac{\sigma_t^2}{\alpha_t^2},
    \qquad
    \frac{\alpha_t^2}{\sigma_t^2}
    =
    {\mathrm{e}}^{-\gamma_t}.
\end{equation}$$

For fixed $(\gamma_s,\gamma_t)$, the per-level objective of Eq. 18 reads $$\begin{equation}
    \mathcal{K}_{s,t}(\phi)
    =
    \operatorname{KL}\big(q_t^{\phi,s}\,\|\,q_t\big)
    =
    \E_{{\mathbf e}_s,{\boldsymbol{\epsilon}}}
    \Big[
        \log q_t^{\phi,s}({\mathbf e}_t^{\phi,s})
        -
        \log q_t({\mathbf e}_t^{\phi,s})
    \Big].
\end{equation}$$ There are two contributions when differentiating the student log-density: its explicit dependence on $\phi$ at a fixed input, and its dependence through the sampled input ${\mathbf e}_t^{\phi,s}$. Consequently, $$\begin{align}
    \nabla_\phi \mathcal{K}_{s,t}
    &=
    \E_{{\mathbf e}_s,{\boldsymbol{\epsilon}}}
    \Big[
        \nabla_\phi \log q_t^{\phi,s}({\mathbf e})
        \Big|_{{\mathbf e}={\mathbf e}_t^{\phi,s}}
        +
        \Big(
            \frac{\partial {\mathbf e}_t^{\phi,s}}{\partial\phi}
        \Big)^{\!\top}
        \Big(
            \nabla_{{\mathbf e}}\log q_t^{\phi,s}({\mathbf e}_t^{\phi,s})
            -
            \nabla_{{\mathbf e}}\log q_t({\mathbf e}_t^{\phi,s})
        \Big)
    \Big].
\end{align}$$ The expectation of the explicit density derivative vanishes: $$\begin{align}
    \E_{{\mathbf e}\sim q_t^{\phi,s}}
    \Big[
        \nabla_\phi\log q_t^{\phi,s}({\mathbf e})\Big|_{{\mathbf e}\ \mathrm{fixed}}
    \Big]
    &=
    \int \nabla_\phi q_t^{\phi,s}({\mathbf e})\,d{\mathbf e}
    =
    \nabla_\phi \int q_t^{\phi,s}({\mathbf e})\,d{\mathbf e}
    =
    0.
\end{align}$$ Thus, introducing the student and target scores $$\begin{equation}
    \mathbf{s}_{\mathrm{stu}}^{\phi,s}({\mathbf e},\gamma_t)
    :=
    \nabla_{{\mathbf e}}\log q_t^{\phi,s}({\mathbf e}),
    \qquad
    \mathbf{s}_{\mathrm{ref}}({\mathbf e},\gamma_t)
    :=
    \nabla_{{\mathbf e}}\log q_t({\mathbf e}),
\end{equation}$$ we obtain $$\begin{equation}
    \nabla_\phi \mathcal{K}_{s,t}
    =
    \E_{{\mathbf e}_s,{\boldsymbol{\epsilon}}}
    \Big[
        \Big(
            \frac{\partial {\mathbf e}_t^{\phi,s}}{\partial\phi}
        \Big)^{\!\top}
        \Big(
            \mathbf{s}_{\mathrm{stu}}^{\phi,s}
                ({\mathbf e}_t^{\phi,s},\gamma_t)
            -
            \mathbf{s}_{\mathrm{ref}}
                ({\mathbf e}_t^{\phi,s},\gamma_t)
        \Big)
    \Big].
\end{equation}$$

For Gaussian corruption, the score is related to the posterior mean of the clean embedding by $$\begin{equation}
    \nabla_{{\mathbf e}_t}\log q_t({\mathbf e}_t)
    =
    \frac{
        \alpha_t\,\E[{\mathbf e}_0\mid{\mathbf e}_t]
        -
        {\mathbf e}_t
    }{\sigma_t^2}.
\end{equation}$$ Let the ideal auxiliary and reference denoisers be $$\begin{equation}
    {\mathbf e}_\eta^\star({\mathbf e}_t,\gamma_t)
    :=
    \E_{\mathrm{stu}}[
        {\mathbf e}_0^{\phi,s}\mid{\mathbf e}_t,\gamma_s,\gamma_t
    ],
    \qquad
    {\mathbf e}_\psi^\star({\mathbf e}_t,\gamma_t)
    :=
    \E_{\mathrm{ref}}[
        {\mathbf e}_0\mid{\mathbf e}_t,\gamma_t
    ],
\end{equation}$$ where source conditioning of the ideal auxiliary is suppressed in its arguments. The corresponding score difference is therefore $$\begin{align}
    \mathbf{s}_{\mathrm{stu}}^{\phi,s}({\mathbf e}_t,\gamma_t)
    -
    \mathbf{s}_{\mathrm{ref}}({\mathbf e}_t,\gamma_t)
    &=
    \frac{
        \alpha_t{\mathbf e}_\eta^\star({\mathbf e}_t,\gamma_t)-{\mathbf e}_t
    }{\sigma_t^2}
    -
    \frac{
        \alpha_t{\mathbf e}_\psi^\star({\mathbf e}_t,\gamma_t)-{\mathbf e}_t
    }{\sigma_t^2}
    \\
    &=
    \frac{\alpha_t}{\sigma_t^2}
    \Big[
        {\mathbf e}_\eta^\star({\mathbf e}_t,\gamma_t)
        -
        {\mathbf e}_\psi^\star({\mathbf e}_t,\gamma_t)
    \Big].
\end{align}$$ Meanwhile, because the corruption noise and detached source are held fixed under differentiation, $$\begin{equation}
    \frac{\partial{\mathbf e}_t^{\phi,s}}{\partial\phi}
    =
    \alpha_t
    \frac{\partial{\mathbf e}_0^{\phi,s}}{\partial\phi}.
\end{equation}$$ Combining these identities gives $$\begin{align}
    \nabla_\phi \mathcal{K}_{s,t}
    &=
    \E_{{\mathbf e}_s,{\boldsymbol{\epsilon}}}
    \Big[
        \frac{\alpha_t^2}{\sigma_t^2}
        \Big(
            \frac{\partial{\mathbf e}_0^{\phi,s}}{\partial\phi}
        \Big)^{\!\top}
        \Big(
            {\mathbf e}_\eta^\star({\mathbf e}_t^{\phi,s},\gamma_t)
            -
            {\mathbf e}_\psi^\star({\mathbf e}_t^{\phi,s},\gamma_t)
        \Big)
    \Big]
    \\
    &=
    \E_{{\mathbf e}_s,{\boldsymbol{\epsilon}}}
    \Big[
        {\mathrm{e}}^{-\gamma_t}
        \Big(
            \frac{\partial{\mathbf e}_0^{\phi,s}}{\partial\phi}
        \Big)^{\!\top}
        \Big(
            {\mathbf e}_\eta^\star({\mathbf e}_t^{\phi,s},\gamma_t)
            -
            {\mathbf e}_\psi^\star({\mathbf e}_t^{\phi,s},\gamma_t)
        \Big)
    \Big].
\end{align}$$

Replacing the ideal posterior means with learned denoisers and averaging over source and query levels as in Eq. 18 yields $$\begin{equation}
    \nabla_\phi\mathcal{L}^\phi_\text{DMD}
    =
    \E_{\gamma_s,\gamma_t,{\mathbf e}_s,{\boldsymbol{\epsilon}}}
    \Big[
        {\mathrm{e}}^{-\gamma_t}
        \Big(
            \frac{\partial{\mathbf e}_0^{\phi,s}}{\partial\phi}
        \Big)^{\!\top}
        \Big(
            {\mathbf e}_\eta({\mathbf e}_t^{\phi,s},\gamma_t)
            -
            {\mathbf e}_\psi({\mathbf e}_t^{\phi,s},\gamma_t)
        \Big)
    \Big].
\end{equation}$$ The Jacobian–vector product above contracts over both the $L'$ token positions of the block and the $d_e$ embedding coordinates, so writing it as a sum of per-token inner products shows that this gradient is obtained by differentiating the scalar surrogate $$\begin{equation}
    \mathcal{L}^\phi_\text{DMD-grad}
    =
    \E_{\gamma_s,\gamma_t,{\mathbf e}_s,{\boldsymbol{\epsilon}}}
    \Big[
        {\mathrm{e}}^{-\gamma_t}
        \sum_{l=1}^{L'}
        \Big\langle
            {\mathbf e}_0^{\phi,s,l},
            \operatorname{sg}\big[
                {\mathbf e}_\eta^l({\mathbf e}_t^{\phi,s},\gamma_t)
                -
                {\mathbf e}_\psi^l({\mathbf e}_t^{\phi,s},\gamma_t)
            \big]
        \Big\rangle
    \Big] \,,
\end{equation}$$ which is Eq. 19 and concludes the proof. ◻

# G Implementation Details and Additional Results for Supervised Fine-Tuning

\[Back to Sec. 7 in the main paper.\]

## G.1 Supervised Fine-Tuning Setup

Our SFT pipeline uses NeMo-RL with joint diffusion and AR supervision on assistant responses, following Nemotron-Labs-Diffusion (NLD) \[29\]. Prompts remain clean, and training and evaluation share the non-thinking chat boundary described below. We freeze the diffusion embedding ${\mathbf E}$, noise-schedule network $\tilde\gamma_\psi(t)$, and endpoints $\gamma_0,\gamma_1$. The clean-stream input embedding, transformer, conditioning projections, and both readout heads remain trainable. Therefore, SUSReg is used only during pretraining.

#### Initialization and objective.

We initialize from the 150k-step pretrained *Sigma*-*unreg*-3B/8B, *Sigma*-*preg*-3B/8B, and *Sigma*-3B/8B checkpoints. Before SFT of *Sigma*-*preg*-8B and *Sigma*-8B, we reinitialize the AR embedding rows with $\ell_2$ norm below $10^{-6}$ to the mean direction of the remaining rows, scaled to their median norm. This includes chat-boundary IDs 10 and 11 and prevents the initial gradient-norm transient caused by their near-zero embeddings. The repair is applied once; its benchmark effect is not separately ablated. Let $\mathcal{A}$ denote the supervised answer positions, including the terminal EOS padding described below. The SFT objective is $$\begin{align}
    \mathcal{L}_{\text{sft}}
    = \alpha\,\frac{\sum_{i\in\mathcal{A}}\mathcal{L}_{\text{BD},i}}{|\mathcal{A}|}
    + \frac{\sum_{i\in\mathcal{A}}\mathcal{L}_{\text{ar},i}}{|\mathcal{A}|},
\end{align}$$ where $\mathcal{L}_{\text{BD}}$ is the continuous block NELBO of Eq. 3 and Eq. 4, including its diffusion, reconstruction, and prior terms, and $\mathcal{L}_{\text{ar}}$ is next-token cross-entropy from the clean stream Eq. 6. The ELBO weight is $\alpha=0.3$ for *Sigma*-*unreg*-3B/8B and *Sigma*-*preg*-3B/8B, and $\alpha=1$ for *Sigma*-3B/8B, following pretraining (Sec. C). Numerators and token counts are reduced globally across data-parallel ranks. The AR and diffusion denominators coincide under the answer mask because position zero is unsupervised, so $\alpha$ has the same meaning as the pretraining diffusion-loss weight.

As in pretraining (Sec. 3.2), we estimate the reconstruction and diffusion terms with the Horvitz–Thompson estimator in Eq. 5: independently for each block, we select reconstruction at $t=0$ with probability $p_{\mathrm{rec}}=0.1$ and otherwise draw $t\sim\operatorname{Unif}[0,1]$. Gaussian noise is applied only in embedding space; the token IDs always remain clean. Prompt and ordinary batch-padding positions have zero loss and are pinned to their clean embeddings, whereas the synthetic EOS padding is supervised. Answer blocks see the clean context ${\mathbf c}= ({\mathbf p}, {\mathbf r}^{(\textcolor{bcolor}{<b})})$ of Sec. 4.1.

#### Data and preprocessing.

We use the same non-thinking, single-turn SFT corpus as NLD \[12\]: $848{,}087$ training and $1{,}200$ validation conversations, each with an empty system message, a user prompt, and an assistant response. We use the same Mistral-NeMo \[59\] tokenizer ($V=131{,}072$) and the Nemotron Nano chat template \[9\], explicitly setting `enable_thinking=false`. Thus, the supervised response follows the intended prompt suffix `<think></think>`; training and evaluation use the same answer boundary. During training, we left-pad prompts with at most $31$ unsupervised tokens so answers begin on the $32$-token block grid; no padding is inserted between prompt and answer. Inference uses unpadded, fully causal prompts. Supervised EOS tokens complete the final answer block, with one full EOS block appended when already aligned. Unsupervised right-padding then rounds the batch length to a multiple of $1024$ to limit FlexAttention compilation shapes. Samples exceeding $8192$ tokens after padding are dropped.

#### Optimization.

Both model sizes train for $8000$ steps ($\approx2.4$ epochs) at sequence length and maximum position $8192$, block length $32$, and global/micro batch sizes $256/1$. We use AdamW with $(\beta_1,\beta_2)=(0.9,0.98)$, $\epsilon=10^{-5}$, weight decay $0.1$, and learning rate $2.5\times10^{-6}$ after $50$ steps of linear warmup, held constant thereafter. Training uses `BF16`, gradient clipping at $1.0$, and FSDP2 with TP${}={}$CP${}={}$1, activation checkpointing, and no sequence packing. Self-conditioning is enabled for $25\%$ of microbatches on every optimizer step and all validation sequences. The chat template enables the generation prompt; clean-prompt, answer-only supervision and EOS padding follow the preprocessing above.

Setting the maximum position to $8192$ also extends the pretrained rotary frequencies: the effective YaRN factor is $8192/16384=0.5$, compared with $0.25$ at the pretraining length of $4096$.

## G.2 Evaluation Setup, CFG–ST Sweep, and Full Results

The instruct evaluations in Table 4 and Table 5 use the base-model harness (Sec. E.3), with the differences below.

#### Benchmarks.

We evaluate GSM8K (1319 problems), MATH-500 (500), AIME 2024/2025 (30 each), HumanEval+ (164), MBPP (378), LiveCodeBench-CPP (454), MMLU (14042), GPQA (198), and IFEval (541), using the SFT chat template and diffusion block length $L'=32$.

#### Scoring.

Math tasks use symbolic equivalence on the final `\boxed{}` answer; GSM8K also accepts the last number. HumanEval and MBPP report executed pass@$1$ on EvalPlus’s base tests (`passing_base_tests`), and LiveCodeBench-CPP compiles and tests extracted C++ programs. GPQA and MMLU request reasoning ending in `Answer: \boxed{A/B/C/D}`; grading extracts the last boxed letter, with a regex fallback. IFEval reports instruction-level loose accuracy, matching the reference models in Table 4 and Table 5.

#### Baselines.

Baseline scores come from \[29\], except NLD-8B diffusion, which we reproduce under the aligned protocol without format injection. We use SDAR-8B Chat at TPF $=1.00$ rather than $1.75$: it scores higher on eight tasks, with gaps $\leq0.6$ points on the remaining two (MMLU and HumanEval).

#### Decoding algorithms.

As in the evaluation for base models, we always enable SC; DDPM-256 uses EDM $\rho=7$ schedule, and DDIM-32 uses uniform-$\gamma$ schedule. Their respective $(w,\tau)$ settings follow the recommended values for base models Table 10.

#### Generation budget.

The generation budget is $1024$ tokens for GSM8K and HumanEval at 3B, rising to $1536$ and $2560$, respectively, at 8B; $2560$ for MBPP, LiveCodeBench-CPP, and IFEval; and $4096$ for AIME 2024/2025, MATH-500, and GPQA. MMLU uses $2048$ for 3B DDPM and $2560$ otherwise. AR uses $16384$ except on MMLU ($2560$). Caps follow per-lane graded-answer lengths: no correct answer in the smoke runs required more than $4096$ tokens, and the longer tail consists mainly of degenerate repetition.

#### Seed error bars.

Each diffusion row averages $10$ independent sampling lanes and reports half-width $\frac{2}{\sqrt{10}}\hat\sigma$, where $\hat\sigma$ is the standard deviation of per-lane benchmark scores. AR greedily decodes the clean stream through its AR head.

#### Post-SFT CFG–ST sweep.

On GSM8K and HumanEval, the pre-SFT guidance and temperature optima remain within sampling uncertainty of the best post-SFT settings for both 3B checkpoints and samplers (Table 20). The 8B SUSReg checkpoint uses the corresponding 3B settings without a separate sweep.

| Model and sampler | $w$ | $\tau=0.1$ | $\tau=0.2$ | $\tau=0.3$ | $\tau=0.4$ | $\tau=0.5$ |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| *Sigma*-*unreg*-3B, DDPM-256 | 1 | 81.75<sub><span style="color: gray"> ($\pm$ 0.56)</span></sub> | — | — | — | — |
| *Sigma*-*unreg*-3B, DDPM-256 | 2 | **83.32**$^\dagger$<sub><span style="color: gray"> ($\pm$ 0.52)</span></sub> | — | — | — | — |
| *Sigma*-*unreg*-3B, DDPM-256 | 3 | 80.63<sub><span style="color: gray"> ($\pm$ 0.42)</span></sub> | — | — | — | — |
| *Sigma*-*unreg*-3B, DDIM-32 | 2 | — | 80.93<sub><span style="color: gray"> ($\pm$ 0.44)</span></sub> | 79.83<sub><span style="color: gray"> ($\pm$ 0.76)</span></sub> | 78.84<sub><span style="color: gray"> ($\pm$ 0.60)</span></sub> | 78.65<sub><span style="color: gray"> ($\pm$ 0.85)</span></sub> |
| *Sigma*-*unreg*-3B, DDIM-32 | 3 | — | 60.89<sub><span style="color: gray"> ($\pm$ 0.40)</span></sub> | 80.85$^\dagger$<sub><span style="color: gray"> ($\pm$ 0.60)</span></sub> | 81.17<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | 81.32<sub><span style="color: gray"> ($\pm$ 0.70)</span></sub> |
| *Sigma*-*unreg*-3B, DDIM-32 | 4 | — | 38.88<sub><span style="color: gray"> ($\pm$ 0.59)</span></sub> | 77.70<sub><span style="color: gray"> ($\pm$ 0.99)</span></sub> | **81.68**<sub><span style="color: gray"> ($\pm$ 0.62)</span></sub> | 81.21<sub><span style="color: gray"> ($\pm$ 0.84)</span></sub> |
| *Sigma*-*unreg*-3B, DDIM-32 | 5 | — | 21.21<sub><span style="color: gray"> ($\pm$ 0.26)</span></sub> | 69.86<sub><span style="color: gray"> ($\pm$ 0.81)</span></sub> | 80.94<sub><span style="color: gray"> ($\pm$ 0.72)</span></sub> | 81.05<sub><span style="color: gray"> ($\pm$ 0.78)</span></sub> |
| *Sigma*-*preg*-3B, DDPM-256 | 1 | — | 80.10<sub><span style="color: gray"> ($\pm$ 0.56)</span></sub> | — | — | — |
| *Sigma*-*preg*-3B, DDPM-256 | 2 | — | 80.75<sub><span style="color: gray"> ($\pm$ 0.50)</span></sub> | — | — | — |
| *Sigma*-*preg*-3B, DDPM-256 | 3 | — | **80.80**$^\dagger$<sub><span style="color: gray"> ($\pm$ 0.57)</span></sub> | — | — | — |
| *Sigma*-*preg*-3B, DDPM-256 | 4 | — | 79.75<sub><span style="color: gray"> ($\pm$ 0.69)</span></sub> | — | — | — |
| *Sigma*-*preg*-3B, DDIM-32 | 2 | — | **79.17**<sub><span style="color: gray"> ($\pm$ 0.55)</span></sub> | 78.76<sub><span style="color: gray"> ($\pm$ 0.90)</span></sub> | 78.03<sub><span style="color: gray"> ($\pm$ 0.56)</span></sub> | 77.63<sub><span style="color: gray"> ($\pm$ 0.84)</span></sub> |
| *Sigma*-*preg*-3B, DDIM-32 | 3 | — | 73.81<sub><span style="color: gray"> ($\pm$ 0.66)</span></sub> | 78.29<sub><span style="color: gray"> ($\pm$ 0.56)</span></sub> | 78.70<sub><span style="color: gray"> ($\pm$ 1.08)</span></sub> | 78.59<sub><span style="color: gray"> ($\pm$ 0.42)</span></sub> |
| *Sigma*-*preg*-3B, DDIM-32 | 4 | — | 54.50<sub><span style="color: gray"> ($\pm$ 0.65)</span></sub> | 77.93<sub><span style="color: gray"> ($\pm$ 0.65)</span></sub> | 78.65$^\dagger$<sub><span style="color: gray"> ($\pm$ 0.55)</span></sub> | 78.32<sub><span style="color: gray"> ($\pm$ 0.60)</span></sub> |
| *Sigma*-*preg*-3B, DDIM-32 | 5 | — | 43.24<sub><span style="color: gray"> ($\pm$ 0.32)</span></sub> | 74.94<sub><span style="color: gray"> ($\pm$ 0.81)</span></sub> | 79.09<sub><span style="color: gray"> ($\pm$ 0.89)</span></sub> | 78.97<sub><span style="color: gray"> ($\pm$ 0.51)</span></sub> |

Table 20: **Post-SFT CFG–ST sweep and transfer of pre-SFT optima.** Entries are the unweighted GSM8K–HumanEval average (%), reported as mean $\pm$ two standard errors over $10$ seeds. DDPM-256 uses EDM $\rho=7$; DDIM-32 uses uniform-$\gamma$. $\dagger$ marks the corresponding pre-SFT optimum; **bold** marks the maximum in each model–sampler grid. The pre-SFT settings remain within sampling uncertainty of the post-SFT maxima.

#### Full instruct results for all three variants.

Table 21 reports the ten instruct benchmarks for all three variants at 3B and 8B.

<table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;"><strong>Math</strong></th>
<th style="text-align: center;"><strong>Coding</strong></th>
<th style="text-align: center;"><strong>Science &amp; Knowledge</strong></th>
<th style="text-align: center;"><strong>IF</strong></th>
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
<td style="text-align: left;"><span>2-5</span> (lr)<span>6-8</span> (lr)<span>9-10</span> (lr)<span>11-11</span> Method</td>
<td style="text-align: center;">GSM8K</td>
<td style="text-align: center;">Math500</td>
<td style="text-align: center;">AIME24</td>
<td style="text-align: center;">AIME25</td>
<td style="text-align: center;">HumanEval</td>
<td style="text-align: center;">MBPP</td>
<td style="text-align: center;">LCB-CPP</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">IFEval</td>
<td style="text-align: center;">Avg.</td>
</tr>
<tr>
<td style="text-align: left;"><strong>3B models</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;"><em>AR mode</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">Nemotron-Labs-Diffusion-3B-Instruct</td>
<td style="text-align: center;">87.87</td>
<td style="text-align: center;"><strong>77.60</strong></td>
<td style="text-align: center;"><strong>23.33</strong></td>
<td style="text-align: center;"><strong>16.67</strong></td>
<td style="text-align: center;">76.22</td>
<td style="text-align: center;">71.16</td>
<td style="text-align: center;"><strong>21.37</strong></td>
<td style="text-align: center;">71.70</td>
<td style="text-align: center;">39.39</td>
<td style="text-align: center;">69.39</td>
<td style="text-align: center;"><strong>55.47</strong></td>
</tr>
<tr>
<td style="text-align: left;"><em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em></td>
<td style="text-align: center;"><strong>88.17</strong></td>
<td style="text-align: center;">71.60</td>
<td style="text-align: center;">20.00</td>
<td style="text-align: center;">10.00</td>
<td style="text-align: center;">71.34</td>
<td style="text-align: center;">77.51</td>
<td style="text-align: center;">13.00</td>
<td style="text-align: center;">71.36</td>
<td style="text-align: center;">38.38</td>
<td style="text-align: center;"><strong>73.62</strong></td>
<td style="text-align: center;">53.50</td>
</tr>
<tr>
<td style="text-align: left;"><em>Sigma</em>-<em>preg</em>-3B-<em>instruct</em></td>
<td style="text-align: center;">86.81</td>
<td style="text-align: center;">74.60</td>
<td style="text-align: center;">10.00</td>
<td style="text-align: center;">13.33</td>
<td style="text-align: center;"><strong>79.88</strong></td>
<td style="text-align: center;">77.78</td>
<td style="text-align: center;">15.86</td>
<td style="text-align: center;"><strong>72.87</strong></td>
<td style="text-align: center;"><strong>39.90</strong></td>
<td style="text-align: center;"><strong>73.62</strong></td>
<td style="text-align: center;">54.46</td>
</tr>
<tr>
<td style="text-align: left;"><em>Sigma</em>-3B-<em>instruct</em></td>
<td style="text-align: center;">85.29</td>
<td style="text-align: center;">71.60</td>
<td style="text-align: center;">3.33</td>
<td style="text-align: center;">3.33</td>
<td style="text-align: center;">73.17</td>
<td style="text-align: center;"><strong>78.04</strong></td>
<td style="text-align: center;">14.76</td>
<td style="text-align: center;">69.98</td>
<td style="text-align: center;">34.34</td>
<td style="text-align: center;">70.74</td>
<td style="text-align: center;">50.46</td>
</tr>
<tr>
<td style="text-align: left;"><span>1-12</span> <em>Diffusion mode</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">Nemotron-Labs-Diffusion-3B-Instruct</td>
<td style="text-align: center;">88.40</td>
<td style="text-align: center;"><strong>74.80</strong></td>
<td style="text-align: center;"><strong>16.67</strong></td>
<td style="text-align: center;">10.00</td>
<td style="text-align: center;">74.39</td>
<td style="text-align: center;">73.54</td>
<td style="text-align: center;"><strong>16.30</strong></td>
<td style="text-align: center;">72.06</td>
<td style="text-align: center;">33.84</td>
<td style="text-align: center;">68.93</td>
<td style="text-align: center;">52.89</td>
</tr>
<tr>
<td style="text-align: left;"><em>Sigma</em>-<em>unreg</em>-3B-<em>instruct</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">DDPM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>256</mn><annotation encoding="application/x-tex">256</annotation></semantics></math> steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>2</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.1</mn></mrow><annotation encoding="application/x-tex">w{=}2,\tau{=}0.1</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">89.32</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.24</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">73.20</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.45</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">15.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.84</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">11.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.90</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>77.32</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.05</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">71.75</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.72</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">12.97</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.62</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>72.58</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.08</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>37.68</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.70</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">70.11</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.64</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">53.16</td>
</tr>
<tr>
<td style="text-align: left;">DDIM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32</mn><annotation encoding="application/x-tex">32</annotation></semantics></math> steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.3</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.3</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">88.10</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.24</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">71.42</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.88</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">14.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.46</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">8.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.93</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">73.60</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.17</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">68.76</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.69</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">11.56</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.61</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">71.37</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.08</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">34.24</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.42</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">68.18</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.32</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">50.99</td>
</tr>
<tr>
<td style="text-align: left;"><em>Sigma</em>-<em>preg</em>-3B-<em>instruct</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">DDPM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>256</mn><annotation encoding="application/x-tex">256</annotation></semantics></math> steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.2</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.2</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">89.46</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.16</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">72.96</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.99</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">13.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.48</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">8.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.40</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">72.13</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.09</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">71.80</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.52</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">12.58</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.43</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">72.20</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.07</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">37.17</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.49</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">72.49</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.45</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">52.31</td>
</tr>
<tr>
<td style="text-align: left;">DDIM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32</mn><annotation encoding="application/x-tex">32</annotation></semantics></math> steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>4</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.4</mn></mrow><annotation encoding="application/x-tex">w{=}4,\tau{=}0.4</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">88.95</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.19</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">70.88</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.47</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">13.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.48</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>14.33</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.32</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">68.35</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.10</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">68.54</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.63</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">11.30</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.37</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">71.14</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.09</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">36.31</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.68</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">70.96</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.77</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">51.38</td>
</tr>
<tr>
<td style="text-align: left;"><em>Sigma</em>-3B-<em>instruct</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">DDPM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>256</mn><annotation encoding="application/x-tex">256</annotation></semantics></math> steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.1</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.1</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>89.64</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.10</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">73.08</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.62</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">13.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.99</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">11.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.03</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">77.01</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.24</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>74.97</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.59</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">13.50</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.42</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">70.64</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.12</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">36.01</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.46</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>73.26</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.59</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><strong>53.31</strong></td>
</tr>
<tr>
<td style="text-align: left;">DDIM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32</mn><annotation encoding="application/x-tex">32</annotation></semantics></math> steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.3</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.3</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">88.82</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.15</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">72.10</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.74</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">15.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.70</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">13.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.11</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">73.96</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.91</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">73.31</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.82</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">12.16</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.56</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">70.20</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.07</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">34.80</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.99</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">69.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.49</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">52.30</td>
</tr>
<tr>
<td style="text-align: left;"><strong>8B models</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;"><em>AR mode</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">Nemotron-Labs-Diffusion-8B-Instruct</td>
<td style="text-align: center;"><strong>94.01</strong></td>
<td style="text-align: center;"><strong>88.00</strong></td>
<td style="text-align: center;"><strong>33.33</strong></td>
<td style="text-align: center;"><strong>33.33</strong></td>
<td style="text-align: center;">80.49</td>
<td style="text-align: center;"><strong>85.19</strong></td>
<td style="text-align: center;"><strong>28.85</strong></td>
<td style="text-align: center;"><strong>79.85</strong></td>
<td style="text-align: center;">44.44</td>
<td style="text-align: center;">68.65</td>
<td style="text-align: center;"><strong>63.61</strong></td>
</tr>
<tr>
<td style="text-align: left;"><em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em></td>
<td style="text-align: center;">91.74</td>
<td style="text-align: center;">80.80</td>
<td style="text-align: center;">16.67</td>
<td style="text-align: center;">20.00</td>
<td style="text-align: center;">78.05</td>
<td style="text-align: center;">84.92</td>
<td style="text-align: center;">21.59</td>
<td style="text-align: center;">78.22</td>
<td style="text-align: center;"><strong>46.97</strong></td>
<td style="text-align: center;">79.50</td>
<td style="text-align: center;">59.85</td>
</tr>
<tr>
<td style="text-align: left;"><em>Sigma</em>-<em>preg</em>-8B-<em>instruct</em></td>
<td style="text-align: center;">92.57</td>
<td style="text-align: center;">78.60</td>
<td style="text-align: center;">16.67</td>
<td style="text-align: center;">6.67</td>
<td style="text-align: center;">79.88</td>
<td style="text-align: center;">83.07</td>
<td style="text-align: center;">15.20</td>
<td style="text-align: center;">78.32</td>
<td style="text-align: center;">44.44</td>
<td style="text-align: center;"><strong>80.70</strong></td>
<td style="text-align: center;">57.61</td>
</tr>
<tr>
<td style="text-align: left;"><em>Sigma</em>-8B-<em>instruct</em></td>
<td style="text-align: center;">91.58</td>
<td style="text-align: center;">79.40</td>
<td style="text-align: center;">26.67</td>
<td style="text-align: center;">16.67</td>
<td style="text-align: center;"><strong>81.10</strong></td>
<td style="text-align: center;">80.69</td>
<td style="text-align: center;">12.33</td>
<td style="text-align: center;">76.27</td>
<td style="text-align: center;">43.94</td>
<td style="text-align: center;">78.06</td>
<td style="text-align: center;">58.67</td>
</tr>
<tr>
<td style="text-align: left;"><span>1-12</span> <em>Diffusion mode</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">Nemotron-Labs-Diffusion-8B-Instruct</td>
<td style="text-align: center;">91.58</td>
<td style="text-align: center;"><strong>84.60</strong></td>
<td style="text-align: center;"><strong>30.00</strong></td>
<td style="text-align: center;"><strong>23.33</strong></td>
<td style="text-align: center;"><strong>83.54</strong></td>
<td style="text-align: center;">82.01</td>
<td style="text-align: center;"><strong>21.15</strong></td>
<td style="text-align: center;">76.65</td>
<td style="text-align: center;">33.33</td>
<td style="text-align: center;">73.02</td>
<td style="text-align: center;"><strong>59.92</strong></td>
</tr>
<tr>
<td style="text-align: left;"><em>Sigma</em>-<em>unreg</em>-8B-<em>instruct</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">DDPM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>256</mn><annotation encoding="application/x-tex">256</annotation></semantics></math> steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>2</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.1</mn></mrow><annotation encoding="application/x-tex">w{=}2,\tau{=}0.1</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>93.24</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.20</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">79.80</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.55</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">23.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 3.19</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">18.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.15</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">77.99</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.06</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">80.40</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.80</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">20.79</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.52</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>77.91</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.11</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">42.37</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.80</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">79.83</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.42</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">59.40</td>
</tr>
<tr>
<td style="text-align: left;">DDIM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32</mn><annotation encoding="application/x-tex">32</annotation></semantics></math> steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.3</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.3</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">92.90</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.18</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">78.20</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.33</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">19.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.97</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">19.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.50</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">78.35</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.62</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">79.74</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.98</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">18.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.61</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">77.60</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.09</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">41.87</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.74</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">76.69</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.38</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">58.17</td>
</tr>
<tr>
<td style="text-align: left;"><em>Sigma</em>-<em>preg</em>-8B-<em>instruct</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">DDPM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>256</mn><annotation encoding="application/x-tex">256</annotation></semantics></math> steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.2</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.2</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">92.81</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.30</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">80.78</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.69</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">20.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.74</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">18.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.15</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">80.30</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.93</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">81.72</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.87</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">19.93</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.34</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">77.31</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.08</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>44.80</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.55</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>80.82</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.28</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">59.68</td>
</tr>
<tr>
<td style="text-align: left;">DDIM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32</mn><annotation encoding="application/x-tex">32</annotation></semantics></math> steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>4</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.4</mn></mrow><annotation encoding="application/x-tex">w{=}4,\tau{=}0.4</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">92.37</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.15</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">80.52</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.69</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">22.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 3.27</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">17.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 3.41</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">80.91</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.61</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">80.24</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.59</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">18.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.66</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">76.12</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.07</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">42.58</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.18</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">76.74</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.64</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">58.75</td>
</tr>
<tr>
<td style="text-align: left;"><em>Sigma</em>-8B-<em>instruct</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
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
<td style="text-align: left;">DDPM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>256</mn><annotation encoding="application/x-tex">256</annotation></semantics></math> steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.1</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.1</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">91.96</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.21</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">78.40</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.67</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">23.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 2.67</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">17.00</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.75</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">82.50</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.17</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>82.04</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.67</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">20.09</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.63</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">76.57</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.08</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">42.37</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.17</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">77.18</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.38</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">59.14</td>
</tr>
<tr>
<td style="text-align: left;">DDIM (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32</mn><annotation encoding="application/x-tex">32</annotation></semantics></math> steps, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo>=</mo><mn>3</mn><mo>,</mo><mi>τ</mi><mo>=</mo><mn>0.3</mn></mrow><annotation encoding="application/x-tex">w{=}3,\tau{=}0.3</annotation></semantics></math>)</td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">91.90</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.17</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">76.70</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.67</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">21.67</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 3.02</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">14.33</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 3.53</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">80.55</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.58</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">79.47</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.55</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">19.38</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.48</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">76.15</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.08</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">42.93</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 1.75</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 21: <strong>Pass@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> accuracy of all three <em>Sigma</em>-<em>instruct</em> variants at 3B and 8B.</strong> Same ten tasks, harness, and operating points as Table 4 and Table 5. <em>Sigma</em> diffusion rows are mean (over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> sampling lanes) <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> two standard errors. <strong>Bold</strong> marks the best value per task within each mode and model size.</caption>
<tbody>
<tr>
<td style="text-align: center;">75.96</td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>±</mi><annotation encoding="application/x-tex">\pm</annotation></semantics></math> 0.32</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">57.90</td>
</tr>
</tbody>
</table>

# H Implementation Details and Additional Results for Self-Speculative Decoding

This section gives the protocol (Sec. H.1) and all results: the models of Sec. 6 in full (Sec. H.2), the undistilled *Sigma* with trained drafters (Sec. H.3), and acceptance training (Sec. H.4).

## H.1 Setup

#### Drafting and verification.

Following the two-pass framework of NLD \[29\], each round initializes one block of $L'=32$ draft positions with Gaussian noise in the 16-dimensional latent space and reads out categorical draft tokens from a single denoiser call at $t=1$. The AR head then scores all drafts causally in one forward pass over the shared backbone and cached prefix, keeps the longest prefix that matches its own greedy tokens, and appends one token of its own. Draft-only parameters are disabled during verification, so the committed text is the model’s greedy AR output, up to `BF16` near-ties between the decoding and verification kernels. More denoiser calls per draft raised AL but not tokens per forward pass, so we use one.

#### Trained drafters.

Optionally, we train draft-only parameters on Tulu-3 prompts \[45\] with NLD’s LK-hybrid and verifier cross-entropy objective \[29\], keeping the backbone and the AR head frozen. We train a rank-128 LoRA on the query and value projections together with the diffusion head (*Q/V*, 440M parameters at 3B and 595M at 8B). At 8B, the 6 of 1,000 training steps whose gradient norm is not finite make no update.

#### Benchmarks.

GSM8K (1,319 problems, 8-shot chain of thought), HumanEval (164), and MBPP (500) use the prompts of our base-model evaluation. The end-of-text token is ignored, and an answer ends at the first of the task’s stop strings, within 256, 512, and 512 new tokens.

#### Serving.

We serve with SGLang \[11\] in `BF16`, with greedy decoding, TP1, and one request at a time on one NVIDIA GB200. AL and accuracy use the numerics of the training code (FP32 diffusion-stream parameters and eager kernels). Throughput uses FlashAttention-4 and CUDA graphs.

#### NLD reference.

NLD-3B-Base and NLD-8B-Base ship without a drafter adapter, so they draft with their own diffusion head. Every NLD model runs at its released block size: 32 positions holding the last committed token and 31 drafts, one draft fewer per round than *Sigma*. NLD’s speculative server searched only the end of each committed block for stop strings and missed earlier ones; we let it search the whole block, as SGLang’s own speculative path does, so that it stops in the block that contains the first stop. NLD’s runner times AR and speculative decoding once each, concurrently on two GPUs of one node.

#### Metrics.

AL counts the draft tokens that a round adds to the returned answer, i.e., its committed answer tokens minus the verifier’s own token, pooled over rounds; drafts accepted past the end of the answer are discarded and not counted. Repetition loops are trivially predictable and would inflate AL. On GSM8K, HumanEval, and MBPP, we therefore drop, per model, every prompt whose AR, speculative, or timing output loops (at least half of its 16-grams repeat) or reaches the length cap; accuracy uses all prompts. Throughput is answer tokens per second of client time, and speedup divides the speculative throughput by the same model’s AR throughput on the same GPU and prompts, averaged over two runs on different GPUs. Paired gains use the prompts that both models keep, with 95% percentile bootstrap intervals over prompts.

## H.2 Main Results in Full

Table 22 lists throughput, speedup, and AL for the models of Sec. 6, and Table 23 lists their accuracy and kept prompts. For *Sigma*-*distill*, a draft–verify round costs 3.0–3.5 AR decoding steps rather than the ideal two. Speedups are relative to each model’s own AR decoding, which NLD’s serving implementation runs about 20% faster at 3B and 12% faster at 8B.

|  |  | **GSM8K** | **HumanEval** | **MBPP** |  |  |  |  |  |  |  |  |  |
|:---|:---|---:|---:|:--:|:--:|---:|---:|:--:|:--:|---:|---:|:--:|:--:|
| 3-6 (lr)7-10 (lr)11-14 | Model | AR | Spec | Speedup | AL | AR | Spec | Speedup | AL | AR | Spec | Speedup | AL |
| 3B | <span style="color: specNLD">NLD-3B-Base</span> | 453 | 1,197 | 2.64$\times$ | 7.63 | 471 | 906 | 1.92$\times$ | 5.01 | 454 | 1,078 | 2.37$\times$ | 7.52 |
|  | <span style="color: specDistilled">*Sigma*-*distill*-3B</span> | 375 | 1,168 | 3.12$\times$ | 9.21 | 399 | 880 | 2.21$\times$ | 5.90 | 374 | 1,011 | 2.70$\times$ | 8.36 |
|  | <span style="color: specAccept">*Sigma*-*distill*-*spec*-3B</span> | 379 | 1,204 | 3.18$\times$ | 9.68 | 399 | 889 | 2.23$\times$ | 6.25 | 375 | 1,027 | 2.74$\times$ | 8.85 |
| 8B | <span style="color: specNLD">NLD-8B-Base</span> | 247 | 865 | 3.50$\times$ | 8.78 | 259 | 652 | 2.51$\times$ | 6.08 | 241 | 750 | 3.11$\times$ | 8.40 |
|  | <span style="color: specDistilled">*Sigma*-*distill*-8B</span> | 221 | 864 | 3.92$\times$ | 10.75 | 229 | 543 | 2.37$\times$ | 7.12 | 217 | 707 | 3.26$\times$ | 9.56 |
|  | <span style="color: specAccept">*Sigma*-*distill*-*spec*-8B</span> | 222 | 931 | 4.20$\times$ | 11.68 | 228 | 620 | 2.72$\times$ | 7.33 | 220 | 762 | 3.47$\times$ | 10.33 |

Table 22: **Self-speculative decoding in full.** Tokens/s of AR and speculative (Spec) decoding, speedup, and AL.

|  | Model | GSM8K flexible | GSM8K strict | HumanEval | MBPP | Kept prompts |
|:---|:---|:--:|:--:|:--:|:--:|:--:|
| 3B | <span style="color: specNLD">NLD-3B-Base</span> | 83.8 / 84.0 | 75.4 / 77.0 | 52.4 / 51.8 | 61.6 / 61.8 | 1,306 / 151 / 497 |
|  | <span style="color: specDistilled">*Sigma*-*distill*-3B</span> | 82.9 / 82.9 | 79.5 / 79.0 | 56.1 / 56.1 | 58.2 / 59.2 | 1,296 / 157 / 498 |
|  | <span style="color: specAccept">*Sigma*-*distill*-*spec*-3B</span> | 82.2 / 82.5 | 78.5 / 78.5 | 55.5 / 55.5 | 58.8 / 58.6 | 1,298 / 160 / 499 |
| 8B | <span style="color: specNLD">NLD-8B-Base</span> | 88.8 / 88.1 | 87.3 / 87.0 | 61.6 / 62.2 | 66.2 / 66.8 | 1,307 / 149 / 497 |
|  | <span style="color: specDistilled">*Sigma*-*distill*-8B</span> | 86.4 / 86.8 | 85.2 / 85.7 | 56.1 / 57.9 | 64.0 / 63.8 | 1,311 / 158 / 497 |
|  | <span style="color: specAccept">*Sigma*-*distill*-*spec*-8B</span> | 86.4 / 86.1 | 85.1 / 84.8 | 57.3 / 56.7 | 63.8 / 64.4 | 1,310 / 159 / 497 |

Table 23: **Accuracy (%) of AR / speculative decoding, and kept prompts.** GSM8K: flexible / strict extract; code: pass@$1$. Kept prompts are out of 1,319, 164, and 500.

## H.3 Undistilled Model and Trained Drafters

The undistilled *Sigma*-3B and *Sigma*-8B can draft with their own diffusion head or with a trained Q/V adapter (Table 24).

**Distillation helps more than a trained drafter at 3B.** The adapter raises *Sigma*-3B’s AL by 13.1%, 5.4%, and 7.2% on GSM8K, HumanEval, and MBPP (\[12.2, 14.0\], \[3.1, 7.6\], and \[5.8, 8.9\]). The distilled student, with its own head and no adapter, gains 21.8%, 20.1%, and 15.0% over *Sigma*-3B (\[20.1, 23.5\], \[8.6, 31.7\], and \[11.8, 18.1\]).

**At 8B, the two are closer.** The adapter raises *Sigma*-8B’s AL by 16.1%, 9.4%, and 14.3% (\[15.1, 17.1\], \[6.1, 13.0\], and \[12.4, 16.1\]), and distillation by 22.4%, 7.9%, and 19.9% (\[20.9, 24.0\], \[$-$0.5, 16.8\], and \[16.7, 23.2\]). Compared directly, *Sigma*-*distill*-8B accepts 5.4% and 4.9% more than *Sigma*-8B with the adapter on GSM8K and MBPP (\[4.0, 6.8\] and \[2.0, 7.7\]) and 1.6% fewer on HumanEval (\[$-$9.3, 6.4\]), where it also decodes slower (2.37$\times$ against 2.73$\times$).

**The adapter leaves the output unchanged.** It is disabled during verification, so *Sigma*-3B and *Sigma*-8B solve exactly the same problems with and without it.

|  |  | **GSM8K** | **HumanEval** | **MBPP** |
|:---|:---|:--:|:--:|:--:|
| 3B | *Sigma*-3B: AL / speedup | 7.55 / 2.54$\times$ | 4.92 / 1.77$\times$ | 7.24 / 2.38$\times$ |
|  | <span style="color: specDrafter">+ Q/V adapter</span>: AL gain / speedup | +13.1% / 2.93$\times$ | +5.4% / 1.94$\times$ | +7.2% / 2.46$\times$ |
|  | <span style="color: specDistilled">*Sigma*-*distill*-3B</span>: AL gain / speedup | +21.8% / 3.12$\times$ | +20.1% / 2.21$\times$ | +15.0% / 2.70$\times$ |
|  | AR accuracy (%), *Sigma*-3B / *Sigma*-*distill*-3B | 81.2 / 82.9 | 49.4 / 56.1 | 56.2 / 58.2 |
| 8B | *Sigma*-8B: AL / speedup | 8.80 / 3.38$\times$ | 6.60 / 2.58$\times$ | 7.96 / 2.92$\times$ |
|  | <span style="color: specDrafter">+ Q/V adapter</span>: AL gain / speedup | +16.1% / 3.79$\times$ | +9.4% / 2.73$\times$ | +14.3% / 3.27$\times$ |
|  | <span style="color: specDistilled">*Sigma*-*distill*-8B</span>: AL gain / speedup | +22.4% / 3.92$\times$ | +7.9% / 2.37$\times$ | +19.9% / 3.26$\times$ |
|  | AR accuracy (%), *Sigma*-8B / *Sigma*-*distill*-8B | 84.8 / 86.4 | 56.1 / 56.1 | 64.2 / 64.0 |

Table 24: **Undistilled *Sigma*: own head, trained Q/V adapter, and distillation.** AL gain is over the undistilled model with its own head, on the prompts both keep.

## H.4 Acceptance Training of the Distilled Model

Instead of training a separate drafter, we continue the distillation with an acceptance objective that updates the whole backbone; we call the result *Sigma*-*distill*-*spec*. Let $\phi$ denote the parameters of the student, which starts from *Sigma*-*distill*, and $\bar\phi$ those of a frozen copy of *Sigma*-*distill*. We keep the distillation objective and add two terms. An LK-hybrid loss aligns the student’s one-call draft with the AR head of $\bar\phi$, and a KL term holds the student’s AR distribution to that of $\bar\phi$, so that the verifier, and hence the decoded output, is preserved: $$\begin{align}
    \mathcal{L}_{\text{acc}}
    =
    \lambda_{\text{DMD}}\,\mathcal{L}_{\text{DMD}}
    +
    \lambda_{\text{LK}}\,\mathcal{L}_{\text{LK}}
    +
    \hat\lambda_{\text{ret}}\,\mathcal{L}_{\text{ret}}.
\end{align}$$ Training updates the shared transformer and the diffusion head; as in distillation (Sec. F.2), the embedding matrix ${\mathbf E}$, the noise schedule, and the AR head stay frozen.

#### Distribution matching.

$\mathcal{L}_{\text{DMD}}$ is the student objective of Sec. F (Algorithm 3), with the auxiliary and reference denoisers and the setting of the distillation that produced *Sigma*-*distill*: two phases, no self-conditioning, and segments that start from fresh student rollouts. Acceptance training thus continues that distillation.

#### Acceptance.

Each LK example takes a context ${\mathbf c}$ from the generations of an earlier 3B DMD student on math and code prompts, mostly GSM8K- and HumanEval-style, and drafts the next block with one call from pure noise, as in serving (Sec. H.1). Both sizes use these contexts; the two runs averaged into each *Sigma*-*distill*-*spec* model use two versions of the context set. Test and dev problems are excluded by exact match; a 13-gram scan finds 3, 1, and 54 near-duplicates of GSM8K, HumanEval, and MBPP test problems among the contexts, and excluding those problems leaves the AL gains of acceptance training unchanged. Slot $j\in\{1,\ldots,L'\}$ has draft distribution $\hat p^j:={\mathbf x}^j_\phi({\mathbf z}_1,1;{\mathbf c})$ with ${\mathbf z}_1\sim\mathcal{N}({\mathbf 0},{\mathbf I})$ and draft token $\hat v^j:=\argmax_v \hat p^j(v)$. The verifier reads all slots in one causal pass and gives $p^j:={\mathbf x}^{|{\mathbf c}|+j}_{\bar\phi_{\text{AR}}}(\tilde{\mathbf x}^{<|{\mathbf c}|+j})$, where $\tilde{\mathbf x}$ is ${\mathbf c}$ followed by the draft tokens. If the first $a$ draft tokens equal the verifier’s greedy tokens $v^j_\star:=\argmax_v p^j(v)$ and slot $a+1$ does not, the loss covers the accepted prefix and the first rejected slot, $\mathcal{A}=\{1,\ldots,\min(a+1,L')\}$. Following NLD \[29\], let $U^j$ be the union of the 200 most probable tokens under $p^j$ and under $\hat p^j$; let $p^j_\tau$ and $\hat p^j_\tau$ be $p^j$ and $\hat p^j$ restricted to $U^j$ and renormalized at temperature $\tau_{\text{LK}}=3$, i.e., $p^j_\tau(v)\propto p^j(v)^{1/\tau_{\text{LK}}}$ for $v\in U^j$; and let $\hat p^j_1$ be the same restriction of $\hat p^j$ at temperature 1. Then $$\begin{align}
    \mathcal{L}_{\text{LK}}
    =
    \E\Big[
    \tfrac{1}{|\mathcal{A}|}{\textstyle\sum}_{j\in\mathcal{A}}
    \nu^j\,\operatorname{KL}(p^j_\tau\,\|\,\hat p^j_\tau)
    +
    (1-\nu^j)\,\mathrm{TV}(p^j_\tau,\hat p^j_\tau)
    -
    \log \hat p^j_1(v^j_\star)
    \Big],
    \qquad
    \nu^j=\exp\!\big(-\eta\,\operatorname{sg}(\omega^j)\big),
\end{align}$$ where $\omega^j={\textstyle\sum}_{v\in U^j}\min\big(p^j_\tau(v),\hat p^j_\tau(v)\big)=1-\mathrm{TV}(p^j_\tau,\hat p^j_\tau)$ is the probability that a token sampled from $\hat p^j_\tau$ is accepted, and $\eta=0.5$; the weight thus shifts from the KL term toward total variation as the draft approaches the verifier. The retention term is the forward KL from the AR distribution of $\bar\phi$ to that of the student, averaged over the set $\mathcal{R}$ of the last 128 positions of $\tilde{\mathbf x}$, i.e., the $L'$ draft slots and the 96 context tokens before them: $$\begin{align}
    \mathcal{L}_{\text{ret}}
    =
    \E\Big[
    \tfrac{1}{|\mathcal{R}|}{\textstyle\sum}_{l\in\mathcal{R}}
    \operatorname{KL}\big(
    {\mathbf x}^l_{\bar\phi_{\text{AR}}}(\tilde{\mathbf x}^{<l})
    \,\big\|\,
    {\mathbf x}^l_{\phi_{\text{AR}}}(\tilde{\mathbf x}^{<l})
    \big)
    \Big].
\end{align}$$

#### Weights and optimization.

We set $\lambda_{\text{LK}}=0.25$ and $\lambda_{\text{ret}}=12$, and cap the retention weight at $$\begin{align}
    \hat\lambda_{\text{ret}}
    =
    \min\Big(
    \lambda_{\text{ret}},\;
    3\,\frac{\|\nabla_\phi(\lambda_{\text{DMD}}\mathcal{L}_{\text{DMD}}+\lambda_{\text{LK}}\mathcal{L}_{\text{LK}})\|}{\|\nabla_\phi\mathcal{L}_{\text{ret}}\|}
    \Big),
\end{align}$$ with both gradient norms taken from the previous update. Without the cap, once the AR distribution drifted, the retention gradient grew until it dominated the clipped update, and training diverged. Each update draws 64 DMD examples and 128 drafts. The drafts form chains of four rounds: the first round drafts after a prefix of up to 1,664 tokens that keeps the prompt’s BOS token, and each later round drafts after the tokens that the previous round committed, as in serving. The optimizers are those of Sec. F.2, except that the student learning rate is doubled to $7.2\times10^{-7}$; the drafts never use self-conditioning, as in serving. Each *Sigma*-*distill*-*spec* model is a uniform weight average of two runs with $\lambda_{\text{DMD}}=1$ and $0.5$, each trained for 600 updates from *Sigma*-*distill* while the learning rate decays linearly to zero. At 8B, the teacher-generated DMD data has 16,384 contexts instead of 65,536, and the fit of the query noise levels and the LK contexts are reused from 3B.

#### Results.

Table 25 gives the gains. Acceptance training raises AL by 5.2%, 6.0%, and 6.1% at 3B and by 8.5%, 4.8%, and 8.1% at 8B on GSM8K, HumanEval, and MBPP; the HumanEval intervals include zero at both sizes. It leaves AR accuracy unchanged on all three benchmarks at both sizes (sign tests, $p\geq0.10$ at 3B and $p\geq0.69$ at 8B).

|  |  | **GSM8K** | **HumanEval** | **MBPP** |
|:---|:---|:--:|:--:|:--:|
| 3B | AL, *Sigma*-*distill*-3B $\to$ *Sigma*-*distill*-*spec*-3B | 9.21 $\to$ 9.68 | 5.92 $\to$ 6.28 | 8.36 $\to$ 8.87 |
|  | AL gain | +5.2% | +6.0% | +6.1% |
|  | Speedup | 3.12$\times$ $\to$ 3.18$\times$ | 2.21$\times$ $\to$ 2.23$\times$ | 2.70$\times$ $\to$ 2.74$\times$ |
| 8B | AL, *Sigma*-*distill*-8B $\to$ *Sigma*-*distill*-*spec*-8B | 10.76 $\to$ 11.68 | 7.31 $\to$ 7.66 | 9.56 $\to$ 10.33 |
|  | AL gain | +8.5% | +4.8% | +8.1% |
|  | Speedup | 3.92$\times$ $\to$ 4.20$\times$ | 2.37$\times$ $\to$ 2.72$\times$ | 3.26$\times$ $\to$ 3.47$\times$ |

Table 25: **Acceptance training: gain of *Sigma*-*distill*-*spec* over *Sigma*-*distill*.** AL over the prompts both models keep, with 95% bootstrap intervals; speedup as in Table 22.

[^1]: $\sigma(t)=1/(1+{\mathrm{e}}^{-t})$ is the sigmoid function.

[^2]: “*unreg*” means no regularization loss for the diffusion embedding ${\mathbf E}$. This additional loss will be introduced in Sec. 4.3.

[^3]: “*preg*” stands for plain SUSReg.

[^4]: Number of questions in each sub-domain: algebra 1187, counting/prob 474, geometry 479, intermediate algebra 903, number theory 540, prealgebra 871, precalc 546.
