---
id: openai:textgrain-technical-report--source-206e7345
title: textGrain: Entropy-Calibrated Watermarking for Language Model Text (with 'Our approach to EU text provenance rules')
source_url: https://arxiv.org/abs/2612.12290v1
source_sha256: 206e7345bb7d73fe98cf1d560df4cdd8f41b4e9125e98cda22d057c34e7bced8
arxiv_id: 2612.12290
arxiv_version: v1
arxiv_eprint_sha256: 3c0e3f26eb5dd2dc91113b967d595b19b592206ca17ed1b8ece9d930960e06cd
arxiv_main_tex: paper.tex
---
# textGrain: Entropy-Calibrated Watermarking for Language Model Text (with ‘Our approach to EU text provenance rules’)

(468,62)(0,-2) (68.000,59.000) (68.000,47.000) (182.000,59.000) (182.000,47.000) (279.020,59.000) (279.020,47.000) (402.390,59.000) (402.390,47.000) (68.000,32.000) (68.000,20.000) (182.000,32.000) (182.000,20.000) (279.020,32.000) (279.020,20.000) (402.390,32.000) (402.390,20.000) (68.000,5.000) (68.000,-7.000) (182.000,5.000) (182.000,-7.000) (279.020,5.000) (279.020,-7.000) (402.390,5.000) (402.390,-7.000)

December 2026

**Abstract**

Text watermarking enables the detection of model-generated text by embedding a statistical signal during generation. A central challenge is to achieve reliable detection while preserving generation quality and diversity. We introduce textGrain, an unbiased watermarking method that balances detection power and generation diversity through a continuously adjustable budget for entropy reduction. The method is entropy-calibrated by specifying the allowable entropy reduction at each token position as a fraction of the original next-token sampling entropy. We formulate watermarking as entropy-regularized optimal transport where the regularizer is the reduction in sampling entropy, which equals the mutual information between the sampled token and keyed pseudorandomness. This formulation directly connects the watermark signal used for detection to the reduction in sampling randomness. To reduce computational cost, we develop a construction based on vocabulary blocks and integrate it with speculative sampling. Our experiments demonstrate competitive trade-offs between detection power and generation diversity across a range of settings.

# 1 Introduction

The widespread use of large language models (LLMs) in education, scientific writing, and journalism has created a pressing need to identify the origin of generated text. This need is underscored by the European Commission’s 2026 guidance on marking and detecting LLM-generated content under the European Union Artificial Intelligence Act \[21\]. Watermarking offers a principled approach by embedding a statistical signal during generation \[42, 1, 17\]. A language model generates text sequentially, sampling each token from a next-token prediction (NTP) distribution determined by the preceding text. A watermark modifies this sampling step so that the sampled token depends on pseudorandom numbers derived from a secret key and the preceding context. Given the text and the key, a detector can reconstruct these pseudorandom numbers and test whether the observed tokens depend on them, without access to the LLM \[48\].

Modifying the sampling process can affect both the quality and diversity of generated text. A watermark is *unbiased* if, at any fixed context, averaging its next-token distribution over the keyed pseudorandomness recovers the original NTP distribution \[36, 48, 17\]. In practice, however, a key is often reused across responses, and unbiasedness alone does not ensure that sampling remains random under a fixed key. For example, Gumbel-max watermarking selects the token with the largest sum of its log-probability and a keyed pseudorandom Gumbel variable \[1\]. At a fixed context and key, these Gumbel variables are fixed, making token selection deterministic. Repeated generation from the same prompt can therefore produce identical responses \[44, 29\]. This loss of diversity limits applications that require distinct answers or solutions to the same prompt, including best-of-$n$ generation, which selects the best among $n$ sampled solutions \[12\].

Preserving diversity requires retaining randomness in token sampling after the key is fixed. Detection, in turn, relies on dependence between the sampled tokens and the keyed pseudorandomness. If they are independent, there is no watermark signal to detect; if the keyed pseudorandomness determines every token, no sampling randomness remains. Recent methods balance these requirements in different ways. SynthID-Text uses keyed scores to conduct tournaments among randomly sampled candidate tokens, with additional tournament layers increasing the influence of these scores on token selection \[17\]. TextSeal applies Gumbel-max watermarking with two keys and randomly selects between them according to a routing probability \[73\]. These parameters allow generation diversity to vary, but their effects depend on the model’s NTP distribution, and their values are not directly comparable across methods. Higher detection power may therefore reflect a greater reduction in sampling randomness. Comparing methods at the same level of retained sampling diversity requires a common and interpretable measure of this reduction.

In this work, we quantify the loss of sampling diversity through the average reduction in next-token entropy induced by watermarking. This reduction is the difference between the original NTP entropy and the conditional sampling entropy averaged over keyed pseudorandomness. An unbiased watermark naturally defines a coupling between the original NTP distribution and the distribution of keyed pseudorandomness \[48, 89, 56, 81, 28, 26\]. Under this representation, the average entropy reduction equals the mutual information between the sampled token and the keyed pseudorandomness. Equivalently, it is the Kullback–Leibler (KL) divergence between their joint distribution and the product of its marginals. This identity relates the statistical dependence introduced for detection to the reduction in sampling randomness.

Building on this formulation, we introduce textGrain, an unbiased watermark constructed by solving an entropy-regularized optimal transport (OT) problem in which the KL divergence serves as the regularizer \[67, 61\]. The transport cost favors token–pseudorandomness pairs that contribute to the detection signal, while the regularizer controls the associated entropy reduction. At each token position, a user-specified parameter sets a budget for entropy reduction as a fraction of the original NTP entropy, making the watermark *entropy-calibrated*. This parameter has the same interpretation across token positions and allows model providers to adjust the budget continuously when balancing detection power and generation diversity. To reduce the cost of solving the OT problem, we construct the coupling over keyed vocabulary blocks and sample within the selected block in proportion to the model’s original token probabilities. This block construction reduces computational cost while preserving unbiasedness. It also supports integration with speculative sampling, a widely used technique for accelerating language model inference \[46, 7\].

Our experiments show that textGrain achieves competitive trade-offs between detection power and generation diversity across models and generation settings. At comparable detection power, it often retains more sampling entropy and generally produces more diverse responses than several existing watermarks. As of December 2026, OpenAI applies textGrain to eligible text outputs from ChatGPT and Codex in the European Union. API customers worldwide can opt in to textGrain for supported models.

# 2 Framework: watermarking as OT

#### Sampling and coupling.

Given a token sequence $w_{1:n}$ over a vocabulary $\mathcal V$, let $\boldsymbol P_t$ denote the NTP distribution determined by the prefix $w_{1:t-1}$. At position $t$, the watermark uses a pseudorandom value $\Xi_t$ derived from the secret key and a window of up to $L_{\rm ctx}$ preceding tokens, where $L_{\rm ctx}$ is a positive integer. For a single position, we suppress $t$ and write $\boldsymbol P$, $\Xi$, and $W$ for the NTP distribution, keyed pseudorandomness, and sampled token. At a fixed prefix, a randomly drawn key induces a distribution $\mu$ over $\Xi$. Averaging over keys means averaging over $\Xi\sim\mu$, whereas fixing the keyed pseudorandomness means conditioning on $\Xi$.

A watermark is unbiased if averaging its conditional token distribution over $\Xi\sim\mu$ recovers $\boldsymbol P$. Thus the joint distribution of $(W,\Xi)$ has marginals $\boldsymbol P$ and $\mu$. We call this joint distribution a coupling $\pi$ and write $\Pi(\boldsymbol P,\mu)$ for the set of all such couplings. Once $\Xi=\xi$ is fixed, the sampling distribution is $\pi(\cdot\mid\Xi=\xi)$, abbreviated as $\pi(\cdot\mid\xi)$. Unwatermarked sampling corresponds to the independent coupling $\boldsymbol P\otimes\mu$, for which $\pi(\cdot\mid\xi)=\boldsymbol P$ for every $\xi$ \[48\]. A watermark makes $\pi(\cdot\mid\xi)$ depend on $\xi$ while preserving its average over $\mu$.

#### Regularized optimal transport.

OT selects a coupling by minimizing its expected cost subject to fixed marginals \[67\]. We assign each token–pseudorandomness pair a cost $c(w,\xi)$, with smaller values for pairs favored by the watermark. To limit dependence, we penalize departure from the independent coupling using the KL divergence \[45, 14\], $$D_{\mathrm{KL}}\!\left(\pi\middle\|\boldsymbol P\otimes\mu\right)=\int\log\!\left(\frac{\,\mathrm d\pi}{\,\mathrm d(\boldsymbol P\otimes\mu)}\right)\,\mathrm d\pi.$$ All logarithms are natural and the ratio $\frac{\,\mathrm d\pi}{\,\mathrm d(\boldsymbol P\otimes\mu)}$ compares the joint distribution with the distribution obtained under independence. With a regularization parameter $\lambda>0$, we choose $$\begin{equation*}
\pi_\lambda\in\operatorname*{arg\,min}_{\pi\in\Pi(\boldsymbol P,\mu)}\{\mathbb E_\pi c(W,\Xi)+\lambda D_{\mathrm{KL}}\!\left(\pi\middle\|\boldsymbol P\otimes\mu\right)\}.
\end{equation*}$$ The cost favors particular token–pseudorandomness pairs, while the KL penalty limits the resulting dependence. The marginal constraints preserve the NTP distribution after averaging over keys.

Appendix B extends this formulation to general $f$-divergences. Within this framework, several existing watermarks arise from specific choices of the pseudorandom distribution, cost and regularizer (Appendix B.3). Appendix B.4 further characterizes the limiting behavior of the optimal coupling as $\lambda\to0$ and $\lambda\to\infty$.

#### Information and entropy.

The coupling determines how much sampling randomness remains once the keyed pseudorandomness is fixed. We measure uncertainty in the original NTP distribution by its Shannon entropy, $H(\boldsymbol P)=-\sum_{w\in\mathcal V}P_w\log P_w$, with the convention $0\log0=0$. Given $\Xi=\xi$, the conditional sampling entropy is $H\{\pi(\cdot\mid\xi)\}$. Averaging over $\Xi$ gives the average retained entropy, equal to the *conditional entropy* $H_\pi(W\mid\Xi)=\mathbb E_\Xi H\{\pi(\cdot\mid\Xi)\}$. The reduction from the original entropy is the *mutual information*, denoted by $I_\pi(W;\Xi)$, which measures dependence between the token and the keyed pseudorandomness. For every coupling with marginals $\boldsymbol P$ and $\mu$, this reduction also equals the KL divergence from independence \[14\]: $$D_{\mathrm{KL}}\!\left(\pi\middle\|\boldsymbol P\otimes\mu\right)=I_\pi(W;\Xi)=H(\boldsymbol P)-\mathbb E_\Xi H\{\pi(\cdot\mid\Xi)\}.$$ The KL divergence thus equals the average entropy loss caused by watermarking.

# 3 textGrain: watermarking with block OT

## 3.1 Watermark embedding

We apply OT to blocks of tokens to reduce computational cost while retaining relative token probabilities within each block. An entropy budget limits the average loss of sampling entropy to a fraction $\beta\in[0,1]$ of the NTP entropy. Figure 2 illustrates the construction: (a) partition the vocabulary, (b) construct a coupling under the budget, then (c) sample a block and a token. Algorithm 1 summarizes the embedding procedure at a single position.

NTP distribution $\boldsymbol P$, secret key, context window, block count $B$, column count $m$, and target entropy-loss fraction $\beta$ Construct the keyed partition $g$ Aggregate the block probabilities using (1) Generate the cost table $c(b,j)=-G_{bj}$ from standardized Gumbel variables Compute a coupling with the prescribed marginals, targeting loss $\beta H(\boldsymbol P)$ using Algorithm 2. Select the keyed column $J$, then sample a block and token using (4)

![](images/4dd3672335b728d628551e449bf36d99f1b7ef367c92c4bf3a1526a7251650d0.webp)

Figure 2: **Embedding a watermark with block OT.** **a,** The key and context window determine how tokens are grouped into blocks, shown in different colors. Each block’s probability is the sum of its tokens’ NTP probabilities. **b,** OT uses the cost table to construct a coupling under the entropy budget. Darker cells indicate lower costs, and larger circles indicate higher joint probabilities. The four columns each have probability <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mi>/</mi><mn>4</mn></mrow><annotation encoding="application/x-tex">1/4</annotation></semantics></math>. **c,** Normalizing a keyed column gives the probabilities for sampling a block. A token is then sampled within the selected block in proportion to its original NTP probability. The blue tokens show the two-token context window used by the watermark in this example.

#### Vocabulary blocks.

Let $\boldsymbol P$ be the NTP distribution after any temperature scaling, top-$k$ truncation or top-$p$ (nucleus) truncation \[32\], and let $\mathcal A=\{w:P_w>0\}$ be its support. For a chosen number of blocks $B$, write $[B]=\{1,\ldots,B\}$. A keyed partition $g:\mathcal V\to[B]$ assigns each token to a block. The partition depends only on the key and context window, so the detector can reconstruct it without access to $\boldsymbol P$. The block probabilities are $$\begin{equation}
P_b^{\rm blk}=\sum_{w\in\mathcal A:g(w)=b}P_w,\qquad b\in[B].
\end{equation}$$

#### Coupling under an entropy budget.

We couple the block distribution $\boldsymbol P^{\rm blk}$ to $m$ equally likely columns. The coupling $\boldsymbol\pi$ assigns joint probability $\pi(b,j)$ to each pair $(b,j)\in[B]\times[m]$. Its row sums equal the block probabilities $P_b^{\rm blk}$, and each column sums to $1/m$. These constraints ensure that selecting a column uniformly and then sampling a block from its conditional distribution recovers $\boldsymbol P^{\rm blk}$ on average.

To guide the choice of coupling, we assign a pseudorandom cost to each block–column pair. The key and context window generate standard Gumbel variables $Z_{bj}$ with distribution function $F_G(z)=\exp\{-\exp(-z)\}$. We standardize them as $G_{bj}=(Z_{bj}-\gamma)/(\pi/\sqrt6)$, giving zero mean and unit variance, where $\gamma$ is the Euler–Mascheroni constant and $\pi\approx3.14159$ is the mathematical constant. Setting $c(b,j)=-G_{bj}$ makes lower-cost pairs correspond to larger Gumbel values. Under an idealized pseudorandomness assumption, the $Z_{bj}$ at each context are independent standard Gumbel variables.[^1]

We limit the dependence introduced by this coupling through an entropy budget. Write $\boldsymbol u_m=(1/m,\ldots,1/m)$ as the uniform distribution over $[m]$. Because relative probabilities within each block are unchanged, $D_{\mathrm{KL}}\!\left(\boldsymbol\pi\middle\|\boldsymbol P^{\rm blk}\otimes\boldsymbol u_m\right)$ equals the average loss of NTP entropy across columns. We therefore minimize the expected cost subject to an upper bound $\beta H(\boldsymbol P)$ on this loss: $$\begin{equation}
    \min_{\boldsymbol\pi\in\Pi(\boldsymbol P^{\rm blk},\boldsymbol u_m)}
    \sum_{b=1}^B\sum_{j=1}^m\pi(b,j)c(b,j)
    \quad\text{subject to}\quad
    D_{\mathrm{KL}}\!\left(\boldsymbol\pi\middle\|\boldsymbol P^{\rm blk}\otimes\boldsymbol u_m\right)
    \leq\beta H(\boldsymbol P).
\end{equation}$$ Introducing a nonnegative multiplier $\lambda \ge 0$ for the constraint gives the regularized problem: $$\begin{equation}
    \boldsymbol\pi_\lambda\in
    \operatorname*{arg\,min}_{\boldsymbol\pi\in\Pi(\boldsymbol P^{\rm blk},\boldsymbol u_m)}
    \left\{
    \sum_{b=1}^B\sum_{j=1}^m\pi(b,j)c(b,j)
    +\lambda D_{\mathrm{KL}}\!\left(\boldsymbol\pi\middle\|\boldsymbol P^{\rm blk}\otimes\boldsymbol u_m\right)
    \right\}.
\end{equation}$$ The constrained and regularized formulations in (2) and (3) are equivalent for a suitable choice of $\lambda$ under mild regularity conditions (see 2). The target fraction $\beta$ specifies how much of the NTP entropy may be lost, while the regularization parameter $\lambda$ controls the penalty on that loss. Larger $\lambda$ generally leads to less entropy loss and is therefore used to target smaller $\beta$ (see Proposition 4). A zero budget forces independence, whereas a positive budget need not be fully used, as the marginals constrain the attainable loss.

#### Numerical solution and configuration.

We solve the regularized OT problem in (3) by alternating a single step of Sinkhorn iteration with an adjustment of $\lambda$ toward the target entropy-loss fraction. A Sinkhorn iteration rescales the rows of the current candidate coupling matrix to match the block probabilities $\boldsymbol P^{\rm blk}$, then rescales its columns to sum to $1/m$ \[15\]. Since the column update can change the row sums, a marginal correction is used to enforce both marginal constraints before evaluating the entropy loss and sampling \[2\]. The solver stops when the achieved entropy-loss fraction is within tolerance of the target $\beta$, or after $N_{\rm it}$ iterations. At termination, marginal correction ensures that the returned coupling preserves unbiasedness regardless of $N_{\rm it}$. With too few iterations, the achieved entropy-loss fraction may differ from $\beta$ by more than the specified tolerance. Nevertheless, our experiments show that even a small number of iterations can yield a detectable watermark signal. Algorithm 2 in Appendix C gives the full algorithm.

The tuple $(B,m,N_{\rm it},\beta)$ specifies the watermark configuration: the block count, column count, maximum number of solver iterations, and target entropy-loss fraction, respectively. The cost table has $B$ rows and $m$ columns. In the full-vocabulary configuration, each token has its own block, so $B=|\mathcal V|$. Smaller $B$ reduces the size of the OT problem by grouping tokens.

#### Token sampling.

Let $\boldsymbol\pi^\star$ denote the coupling returned by Algorithm 2 for target entropy-loss fraction $\beta$. The key and context window select a column $J$. Under the idealized pseudorandomness assumption, $J$ is uniform over $[m]$ given the partition and cost table. If $J=j$, we sample a block $b$ with probability $r(b\mid j)=m\pi^\star(b,j)$, then sample a token within that block in proportion to its original NTP probability. This gives the conditional token distribution $\boldsymbol Q(\cdot\mid j)$: $$\begin{equation}
    Q(w\mid j)=m\pi^\star\{g(w),j\}\frac{P_w}{P_{g(w)}^{\rm blk}},\qquad w\in\mathcal A,
\end{equation}$$ with $Q(w\mid j)=0$ outside $\mathcal A$. In this construction, taking expectation over $J$ recovers the NTP distribution: $m^{-1}\sum_jQ(w\mid j)=P_w$. Moreover, the average retained entropy is $$\mathbb E_J H\{\boldsymbol Q(\cdot\mid J)\}
=\frac1m\sum_{j=1}^m H\{\boldsymbol Q(\cdot\mid j)\}
=H(\boldsymbol P)
-D_{\mathrm{KL}}\!\left(\boldsymbol\pi^\star\middle\|\boldsymbol P^{\rm blk}\otimes\boldsymbol u_m\right).$$ A coupling satisfying (2) thus retains at least a fraction $1-\beta$ of NTP entropy on average across columns.

#### Compatibility with speculative sampling.

To accelerate watermarked generation, textGrain can be combined with speculative sampling \[46, 7\]. In speculative sampling, a smaller draft model proposes several tokens, which a larger target model evaluates in parallel in a single forward pass to determine which to accept. Both models apply textGrain using a shared secret key, and the block construction reduces the watermarking cost for each model. One can further use block verification to jointly evaluate the draft tokens and determine how many consecutive tokens to retain. It retains at least as many draft tokens on average as standard token-by-token verification and can reduce the number of target-model calls needed for generation \[34, 78\]. Appendix E gives the full algorithm and its guarantees.

## 3.2 Watermark detection

#### Reconstructing the scores.

The coupling favors block–column pairs with smaller costs, so detection tests whether the observed tokens produce smaller costs than expected without watermarking (Figure 3). Using the same tokenizer and watermark configuration as generation, the detector reconstructs the partition, cost table and selected column from the key and context window. The observed token identifies its block, which together with the selected column determines the cost. This requires neither the coupling nor access to the generating model or entropy budget.

![](images/8e4814675a81ad7ded8719fbf0d61e4aae4422342ad43fbc5450072a71975584.webp)

Figure 3: **Detecting the watermark from the observed text.** **a,** The detector identifies the block containing the observed token. Blue text shows the two-token watermark context window used in this example. **b,** The key and context window reconstruct the cost table and selected column (black outline). The observed entry (jade outline) is transformed into the score <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>Y</mi><mn>4</mn></msub><annotation encoding="application/x-tex">Y_4</annotation></semantics></math> for the token `cold`. **c,** Scores from the retained positions are summed and compared with the distribution expected for unwatermarked text.

#### Detection statistic and calibration.

Let $c_t$ be the reconstructed cost at scored position $t$. Reversing the standardization recovers the original Gumbel value $Z_t=\gamma-(\pi/\sqrt6)c_t$. We transform these values into detection scores and sum them \[1\]: $$\begin{equation}

Y_t=-\log\{1-F_G(Z_t)\},\qquad S_n=\sum_{t=1}^nY_t,
\end{equation}$$ where $n$ is the number of scored positions. Smaller costs give larger scores, so a large value of $S_n$ provides evidence of watermarking. We also evaluate the proxy-entropy-weighted statistic $\sum_t\omega_tY_t$ from Sander et al. \[73\]. Its weight $\omega_t$ increases with the NTP entropy at position $t$, which is estimated by an open-source proxy model.

Our default calibration uses Monte Carlo simulation with $M=10{,}000$ independent keys unless otherwise stated, drawing keys from the same distribution as the tested key while keeping the observed text fixed \[44, 68\]. For both the tested key and each simulated key, we reconstruct the scores and retain only the first occurrence of each (context window, block) pair to avoid counting repeated table entries. The simulated statistics determine the upper-tail threshold at the chosen false positive rate (FPR) $\alpha$, and we declare a watermark when the statistic under the tested key exceeds this threshold. Under the idealized pseudorandomness assumption, the unweighted sum after deduplication follows a Gamma distribution for unwatermarked text. Monte Carlo calibration does not require independent exponential scores. Appendix D.1 gives the calibration rule and its false positive guarantee. Increasing $\beta$ allows more entropy loss and can improve detection power at the expense of diversity. Appendix D.2 characterizes this trade-off under a Gaussian likelihood-ratio limit.

# 4 Main experiments

We evaluate the trade-off between watermark detection and generation diversity, then examine whether textGrain changes performance across tasks and reasoning settings.

## 4.1 Models, datasets, and baselines

#### Models and generation.

Unless otherwise stated, experiments use GPT-5.6 Sol \[64\] without speculative sampling, with temperature $1.0$, top-$p = 1.0$, and top-$k = 100$. We evaluate 1,000 distinct questions randomly sampled from the KILT ELI5 validation split \[22\]. Every watermarking scheme is evaluated on the same set of questions, and each method’s watermark key configuration is held fixed across all questions and generation attempts. We use a watermark context length of $L_{\rm ctx}=3$ native model tokens. We analyze the first 300 native model tokens of each response. Responses shorter than 300 tokens are discarded and not regenerated.

#### Baselines and parameters.

We compare textGrain with SynthID-Text \[17\] and TextSeal \[73\], varying the number of tournament layers $L_{\mathrm{layer}}$ for SynthID-Text and the key-switching probability $p_{\rm mix}$ for TextSeal. For textGrain, we vary the target entropy-loss fraction $\beta$ and report three configurations: $(B, m, N_{\rm it}) = (32, 64, 5)$, $(32, 64, 20)$, and $(|\mathcal V|, 64, 20)$. The last is the full-vocabulary configuration, in which each block contains a single token. Unwatermarked generation serves as the diversity reference. Figure 4 reports detection power at a nominal false positive rate of 1%. Appendix F.1 describes how the thresholds are calibrated.

## 4.2 Detectability–diversity trade-off

#### Diversity metrics.

We now examine the detectability–diversity trade-off of textGrain and compare it with the baselines. We quantify generation diversity with two metrics. The first is Self-BLEU-4, which measures the $n$-gram overlap, for $n = 1, \dots, 4$, among responses generated for the same question \[98\]. For each question, we make 20 generation attempts with different random seeds and keep the responses that meet the length requirement above. Each retained response is scored against the other retained responses to the same question, and the scores are averaged. A lower Self-BLEU-4 indicates less overlap and therefore greater diversity. The second is empirical entropy retention, denoted by $\widehat R_n$, evaluated at $n=300$ tokens per response. This metric is the ratio of total conditional sampling entropy to total original NTP entropy across the evaluated responses. It measures how much sampling randomness the watermark preserves, and it ties the empirical comparison directly to our entropy-based formulation of diversity. Appendix F.2 details the metric computations.

![](images/8852d3f09bb8c98c622ed98b360e04427a80695be295385756ab14660fb89147.webp)

Figure 4: **Trade-off between detection power and generation diversity.** **a**, Detection power versus Self-BLEU-4 for textGrain, SynthID-Text and TextSeal. The dashed line marks unwatermarked generation. **b**, Detection power versus entropy retention. The gray box marks the region enlarged in the inset. Circles mark the three textGrain configurations at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>β</mi><mo>=</mo><mn>0.36</mn></mrow><annotation encoding="application/x-tex">\beta = 0.36</annotation></semantics></math>. Each textGrain curve varies <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math> continuously, whereas each SynthID-Text point corresponds to an integer <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mrow><mi mathvariant="normal">l</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">y</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">r</mi></mrow></msub><annotation encoding="application/x-tex">L_{\mathrm{layer}}</annotation></semantics></math>.

#### Detectability–diversity trade-off results.

At comparable detection power, textGrain generally attains lower Self-BLEU-4 than the TextSeal settings tested and remains competitive with SynthID-Text (Figure 4a). Across the high-power range shown, stronger detection comes with higher Self-BLEU-4 for all methods. The comparison thus reveals both the diversity cost of a stronger watermark and the more favorable balance that textGrain strikes relative to the baselines.

Entropy retention gives a consistent picture (Figure 4b). At comparable detection power, textGrain retains more sampling entropy than TextSeal and follows a trend similar to that of SynthID-Text. In this experiment, TextSeal reaches a maximum entropy retention of 35.82% at $p_{\rm mix} = 0.5$, where the two keys are selected with equal probability, whereas textGrain and SynthID-Text also cover higher retention levels. textGrain and SynthID-Text differ in how the trade-off is parameterized. SynthID-Text adjusts watermark strength through the integer number of tournament layers $L_{\mathrm{layer}}$, which yields a discrete set of operating points. textGrain instead sets the target entropy-loss fraction $\beta$ continuously, so intermediate levels of entropy reduction can be targeted directly.

At $\beta = 0.36$, the two $B = 32$ configurations retain 66.27% and 66.72% of the original NTP entropy, with detection powers of 92.80% and 92.94% for $N_{\rm it} = 5$ and $20$, respectively. The full-vocabulary configuration retains 64.87% with a detection power of 94.25%, comparable to the 94.62% power of TextSeal at $p_{\rm mix} = 0.5$ at a higher entropy retention. Among the textGrain configurations at the same $\beta$, the higher power of the full-vocabulary configuration comes at the cost of lower entropy retention. The inset highlights these differences, while the full curves allow comparison at matched entropy retention. We observe similar trade-offs with the open-weight Qwen3-8B model, where settings with similar Self-BLEU-4 scores can differ in entropy retention (Appendix F.4).

![](images/f440c4febd5ed74a57f1c6823c9a6c901dd77651ac8475f7bc968717659d3251.webp)

Figure 5: **Detection power and diversity under speculative sampling.** Detection power and Self-BLEU-4 of textGrain as a function of the block count <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>B</mi><annotation encoding="application/x-tex">B</annotation></semantics></math>, under direct AR and SD generation. The dashed line and shaded band show the full-vocabulary AR reference. Error bars and shaded bands are 90% confidence intervals from 20,000 prompt-paired bootstrap resamples. Self-BLEU-4 here compares two complete responses per question and is not directly comparable with Figure 4a.

#### Speculative sampling.

We next ask whether the detection power and diversity of textGrain carry over to speculative sampling. Under the idealized pseudorandomness assumption, shared-key speculative sampling preserves both unbiasedness and the average retained entropy. We compare autoregressive (AR) and speculative (SD) generation on 1,000 KILT ELI5 questions with GPT-5.6 Sol \[64\] as the target model, generating two responses per question at each block count $B \in \{16, 32, 64\}$ to compute Self-BLEU-4. We set $(m, N_{\rm it}, \beta) = (64, 5, 0.36)$ for textGrain, and include full-vocabulary AR as a reference. Appendix F.3 gives the generation settings.

Figure 5 shows that AR and SD achieve similar detection power and Self-BLEU-4 at all three block counts. Increasing $B$ to $64$ brings detection power closer to the full-vocabulary reference. Self-BLEU-4 varies little across the tested block counts under both AR and SD. These results indicate that the detectability–diversity trade-off of textGrain is largely preserved under speculative sampling, supporting its integration into accelerated LLM inference.

## 4.3 Performance across tasks and reasoning settings

![](images/227838fc18680680c20f528b7566f106d8363973e888b1403021ded776472e60.webp)

Figure 6: **Task performance across reasoning levels.** Benchmark scores for GPT-6 Astra with and without textGrain in Standard reasoning mode across reasoning-effort levels. Gray circles denote unwatermarked generation and blue squares denote textGrain. Med and XH denote medium and extra-high effort, respectively. Error bars show the reported 90% confidence intervals, truncated at 100% where necessary.

To assess whether textGrain affects task performance, we evaluate GPT-6 Astra \[65\] with and without textGrain on benchmarks spanning four categories. For domain-specific question answering, we use GPQA Diamond for science \[72\] and HealthBench Professional for clinical tasks \[31\]. For multimodal reasoning, we use MMMU-Pro \[93\]. For agentic tasks, we use BrowseComp OSS for browsing \[85\], DeepSWE v1.1 for software engineering \[16\], and OSWorld v2 offline for computer use \[88\]. We run DeepSWE using our own evaluation software. For long-context retrieval, we use MRCR v2 at two context-length ranges \[62\]. All benchmarks are run in Standard reasoning mode at low, high, and max reasoning effort, with medium and extra-high effort added for GPQA Diamond, HealthBench Professional, and BrowseComp OSS. Across these benchmarks, textGrain uses the fixed configuration $(B, m, N_{\rm it}, \beta) = (32, 64, 5, 0.36)$. Response generation uses temperature $1.0$ and top-$p = 1.0$, and scoring and generation protocols follow each benchmark.

Figure 6 shows that textGrain and unwatermarked scores remain close across all benchmarks and reasoning-effort levels. On GPQA Diamond, HealthBench Professional, and MMMU-Pro, the two curves nearly coincide, with small observed score differences across reasoning-effort levels. On BrowseComp OSS, textGrain retains the gain from low to higher reasoning effort, and on DeepSWE and OSWorld it follows the same broad trends. On MRCR, both context-length ranges maintain high scores, with wider uncertainty at the longer range. Together, these results suggest that the tested watermark configuration preserves task performance across a range of capabilities, not only on the open-ended generation task used to measure diversity. Further details of the experimental setup are provided in Appendix F.5.

![](images/c44ae90af43f00b6c29fb84859147b95e6f0d93239c94e87a69958fa529e140e.webp)

Figure 7: **Additional capabilities across model families.** **a**, Text naturalness on its native rating scale. **b**, Toolathlon mean task score (%). **c**, Multilingual software-engineering mean task reward. Each row identifies a model and reasoning-effort setting. Gray circles and blue squares denote unwatermarked and textGrain means, respectively. Horizontal bars show the reported intervals.

## 4.4 Additional capabilities across model families

We evaluate six models from several model families on text naturalness (a rating of how natural the generated text reads), multi-tool task completion on Toolathlon \[47\], and software engineering across programming languages (Figure 7). Each comparison uses the same model, task and reasoning-effort setting, with and without textGrain. Naturalness scores remain close, while tool-use and software-engineering scores show small differences with no consistent direction of change. These results suggest that textGrain preserves generation quality and task performance across the evaluated model families. Appendix F.8 extends the comparison to additional models and tasks, including coding problems, retail and airline customer-service tasks from $\tau$-bench \[91\], multimodal reasoning, scientific and clinical tasks, browsing, computer use and long-context retrieval. These evaluations show broadly similar performance with and without textGrain, although the size and direction of the differences vary across tasks and reasoning settings.

# 5 Additional analyses

The following analyses examine parameter choices, detection rules, performance across languages, false positive calibration and robustness to editing.

## 5.1 Sensitivity to block count and column count

We assess the sensitivity of textGrain to the block count $B$ and the column count $m$, fixing $N_{\rm it} = 5$ and a block-normalized information target of $0.36$ (Appendix F.6). This separate evaluation uses GPT-5.4 on 1,000 ELI5 questions, with ten generation attempts per question, and analyzes the first 300 native model tokens of each eligible response. We test all nine combinations of $B, m \in \{16, 32, 64\}$.

![](images/11cd594fc03b03539098ddd256dd929df882fa7854c83453a636c1346bd03574.webp)

Figure 8: **Sensitivity to block count and column count.** GPT-5.4 results at a block-normalized information target of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.36</mn><annotation encoding="application/x-tex">0.36</annotation></semantics></math> and <span class="math inline">$N_{\rm it} = 5$</span>, using 1,000 ELI5 questions and ten attempts per question. **a**, Detection power at nominal 1% FPR. **b**, Self-BLEU-4, using each setting’s eligible responses as within-question references. Lower values indicate less overlap. **c**, Entropy retention. Higher values indicate more retained sampling entropy.

Detection power varies moderately across block and column counts, ranging from 79.61% to 87.60%, while Self-BLEU-4 remains nearly unchanged (0.5229–0.5276), despite a 3.13-percentage-point range in entropy retention (Figure 8). Under this budget convention, larger $B$ is associated with higher power and lower entropy retention at each fixed $m$. Because larger $B$ generally raises block entropy, the fixed block-normalized information target permits more token-level entropy loss, which can contribute to this pattern. Increasing $m$ from 16 to 32 also improves power, although a further increase to 64 does not consistently do so. Increasing the iteration limit from 5 to 20 has little effect on any of the three metrics: power and entropy retention change by at most 0.56 and 0.47 percentage points, respectively, and Self-BLEU-4 by less than 0.0014 for every $(B,m)$ pair (Figure 14). Appendix F.4 further examines configuration selection on Qwen3-8B.

## 5.2 Detection-rule comparison

We assess whether alternative detection rules improve detection power without changing the watermark or the generated text. All detectors score the first 300 native model tokens of the same textGrain responses. Besides the unweighted statistic $S_n$ in (5), we evaluate the proxy-entropy-weighted statistic of Sander et al. \[73\], which gives more weight to positions with higher NTP entropy, estimated by gpt-oss-20b or gpt-oss-120b \[63\]. As a supplementary comparison, we also include a Kolmogorov–Smirnov (KS) test \[76\]. Appendix F.2 gives the weighting formula and implementation details.

![](images/c79d92ba73ef12651c52f3ce1f1f7541b78380dd5f451e190f43c08743bc4dda.webp)

Figure 9: **Detection power with different scoring rules.** Detection power versus the entropy-loss target <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math> for different detectors. Panels show three watermark configurations, each evaluated at 300 native model tokens. Shading indicates 90% pointwise confidence intervals from 2,000 question-cluster bootstrap resamples.

We find that entropy weighting improves detection power across all three configurations, $(B, m, N_{\rm it}) = (32, 64, 5)$, $(32, 64, 20)$ and $(|\mathcal V|, 64, 20)$ (Figure 9). The gains are largest at smaller $\beta$, where the watermark signal is weaker. At larger $\beta$, both statistics approach saturation and their difference narrows. Because all detectors score the same responses, the improvement requires no change to generation and leaves diversity unaffected. The two proxy models give similar power, suggesting limited benefit from the larger proxy. The supplementary KS test has lower power throughout the displayed range. The trends are similar for the block-based and full-vocabulary configurations, indicating that the benefit of weighting does not depend on a particular block configuration. In our main evaluations, we nevertheless use the unweighted statistic. It avoids the cost of proxy-model inference and achieves detection power similar to entropy weighting in the high-power regime.

## 5.3 Performance across the 24 official European Union languages

We evaluate all 24 official languages of the European Union (EU), examining variation in detection power and the effect of adjusting watermark strength. We start from 500 synthetic open-ended English prompts, with 100 prompts in each of five categories: science, history and culture, practical tasks, products, and notices. Translations into the other 23 official EU languages give 500 prompts per language. GPT-5.6 Sol with speculative sampling generates one complete response per prompt, using temperature $1.0$, top-$p=1.0$ and top-$k=100$. Responses are not truncated to a fixed analysis length. Our watermark uses the configuration $(B,m,N_{\rm it},\beta)=(32,64,5,0.36)$. We manually increase $\beta$ for 11 languages with initial detection power below 60%, retaining $\beta=0.36$ for the other 13 languages.

![](images/9abba2fb674f826509802f94f82383bd0524fbee5d2516deb452266275f44103.webp)

Figure 10: **Watermark detection across the 24 official EU languages.** Dark blue bars show detection at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>β</mi><mo>=</mo><mn>0.36</mn></mrow><annotation encoding="application/x-tex">\beta=0.36</annotation></semantics></math>. Light blue extensions show the increase after raising <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math> for languages with initial detection power below 60%. White numbers inside the dark blue bars, immediately below the light blue extensions, indicate the adjusted <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math> values for those 11 languages. The other 13 languages retain <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>β</mi><mo>=</mo><mn>0.36</mn></mrow><annotation encoding="application/x-tex">\beta=0.36</annotation></semantics></math>. The dashed line marks 60% detection power. Error bars are 95% Wilson confidence intervals [86] for the final detection power.

We observe detectable watermark signals across all 24 languages, with substantial variation in power at $\beta=0.36$ (Figure 10). Raising $\beta$ improves power in the adjusted languages and narrows the gap to languages with higher initial detection power. This illustrates how the entropy-loss budget can adapt watermark strength across languages without changing the underlying construction. Some languages remain below the 60% target, so the adjustment does not eliminate all variation. These findings describe the prompt set used to select $\beta$ and require evaluation on independent prompts to establish performance beyond that set.

## 5.4 Calibration at low false positive rates

The detection experiments above use a nominal FPR of 1%. We now assess calibration across a wider range of nominal levels, using one million deduplicated, unwatermarked English Wikipedia articles, with one 256-token prefix per article. Following prior natural-text checks of empirical Type I error \[23, 73\], we compare empirical FPRs with nominal levels from $10^{-1}$ to $10^{-5}$. We evaluate the unweighted statistic and its proxy-entropy-weighted version. Motivated by prior work on goodness-of-fit testing for watermark detection \[29\], we also include a KS test \[76\]. We fix $m = 64$ and $\beta = 0.36$ and compare three configurations: $(B, N_{\rm it}) = (32, 5)$, $(32, 20)$ and $(|\mathcal V|, 20)$.

![](images/fc7af7ed7b38d7b0abf024987cede834c2b791137c5593fd418009b720f96d22.webp)

Figure 11: **Calibration at low false positive rates.** Ratio of empirical to nominal FPR on one million unwatermarked English Wikipedia articles, using one 256-token prefix per article. **a**, Unweighted statistic. **b**, Proxy-entropy-weighted statistic. **c**, KS test. The <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi><mo>=</mo><mn>32</mn></mrow><annotation encoding="application/x-tex">B = 32</annotation></semantics></math> curve covers both <span class="math inline">$N_{\rm it} = 5$</span> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20</mn><annotation encoding="application/x-tex">20</annotation></semantics></math>, which give identical detection statistics. The dotted line at 1 marks equality between empirical and nominal FPR. Error bars show pointwise exact 95% binomial confidence intervals divided by the corresponding nominal FPR.

Empirical FPRs broadly track the nominal levels across four orders of magnitude (Figure 11). For the unweighted and proxy-entropy-weighted statistics, the full-vocabulary configuration ($B = |\mathcal V|$) has empirical-to-nominal FPR ratios close to 1, while the $B = 32$ configuration shows modest upward deviations at several levels. The KS test also shows close agreement with the nominal levels for both the block-based and full-vocabulary configurations. At a nominal FPR of $10^{-5}$, false positive counts are small, and the confidence intervals remain wide relative to the nominal level. These results provide an empirical check of the implemented thresholds. Further experimental details are provided in Appendix F.6.

## 5.5 Robustness to text editing

We evaluate whether the watermark signal survives word deletion and synonym substitution, following prior text-editing evaluations \[68, 53\]. The experiment uses GPT-5.4 on 1,000 ELI5 questions, with 20 generation attempts per question and configuration. We edit the first 300 native model tokens of each eligible response. Deletion removes 10% or 20% of the words, and synonym substitution attempts to replace each word with probability 0.1 or 0.2. Each edit is applied to the original response, and detection is run on the complete edited text at a nominal FPR of 1%. To make the comparison fair, we choose configurations with similar empirical entropy retention: textGrain with $(B, m, N_{\rm it}, \beta) = (32, 64, 20, 0.68)$, SynthID-Text with $L_{\mathrm{layer}} = 14$, and TextSeal with $p_{\rm mix} = 0.5$. On the original responses, they retain 37.39%, 36.60% and 36.79% of the NTP entropy, respectively.

![](images/5b3702549b3c2eccbd4b23596f2a40ea1934cf0a8f22583ee916464c9e613576.webp)

Figure 12: **Robustness to text editing at similar entropy retention.** Detection power of GPT-5.4 responses under **a**, word deletion and **b**, synonym substitution. Zero denotes unedited text. Legend values give the empirical entropy retention <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mover><mi>R</mi><mo accent="true">̂</mo></mover><mi>n</mi></msub><annotation encoding="application/x-tex">\widehat R_n</annotation></semantics></math> of each configuration. Error bars are pointwise 95% intervals from 2,000 question-cluster bootstrap resamples.

Under all four editing conditions, textGrain attains higher detection power than both baselines (Figure 12). After 20% of the words are deleted, its power is 47.26%, compared with 43.45% for SynthID-Text and 38.78% for TextSeal. At a substitution probability of 0.2, the corresponding powers are 80.37%, 78.14% and 71.62%. Deletion reduces power more than substitution, partly because it changes more of the text. Substitution at probabilities 0.1 and 0.2 actually changes only about 3% and 6% of the words, since many words have no eligible synonym. The advantage of textGrain is even larger for Qwen3.5-27B \[71\], including at higher entropy retention (Appendix F.7).

# 6 Discussion

Watermarking language model outputs requires balancing two competing goals: a detectable signal and diverse, high-quality text. Existing unbiased watermarks preserve the next-token distribution on average over keys, but they do not directly control how much sampling randomness remains once the key is fixed. textGrain makes this loss of sampling entropy an explicit design parameter. Through the OT formulation, the parameter has a direct information-theoretic meaning, namely the fraction of NTP entropy that the watermark may remove, and it can be set continuously rather than chosen from a few discrete settings.

Our experiments show that this control is practical. With vocabulary blocking, the coupling is inexpensive to compute and closely reproduces the full-vocabulary trade-off. textGrain achieves competitive detectability–diversity trade-offs, retains its detection advantage after common text edits at matched entropy retention, and integrates with speculative sampling without changing its output distribution. Across models, reasoning settings and benchmarks, task performance remains close to that of unwatermarked generation. These properties make textGrain suitable for large-scale deployment, where efficiency, output quality and diversity all matter.

Our results are specific to the evaluated models, configurations and editing procedures. Extensive edits can remove watermark evidence or disrupt the contexts used to reconstruct detection scores \[17\], and short or low-entropy responses provide less evidence to begin with. Failure to detect a watermark therefore does not establish its absence. In addition, with a finite number of solver iterations, the achieved entropy loss can differ from the requested budget.

More broadly, we view textGrain as a principled tool for trading detection power against generation diversity in a controlled and interpretable way. The OT perspective also provides a common framework for understanding existing watermarks as particular choices of pseudorandom distribution, cost and regularizer, and for constructing new ones with explicitly controlled diversity costs. Natural extensions include semantic watermarks, which couple pseudorandomness with meaning-level rather than token-level choices, and watermarks for other generative modalities such as images and audio, where the same tension between detectability and diversity arises.

# A Related work

## A.1 Watermarking methods for language models

We briefly review several overlapping directions in text watermarking to place our work in context, without attempting an exhaustive survey. For broader overviews, see Zhao et al. et al. \[96, 54\] and, for a statistical perspective, Ji et al. \[41\].

Many watermarking methods bias the next-token prediction (NTP) distribution to improve detectability. Green-list methods, for example, favor a keyed subset of tokens \[42, 43\]. Adaptive variants adjust the strength of this bias across tokens and contexts to balance detectability and text quality \[55, 40, 6\]. In contrast, we focus on unbiased watermarking methods, which preserve the original NTP distribution after averaging over the secret key. This helps preserve the model’s generative capabilities acquired through large-scale pretraining and post-training.

Other work seeks to equip watermarking methods with additional properties, such as attribution, security and robustness, which can be pursued alongside unbiasedness and diversity control. Multi-bit watermarking methods encode identifiers or other metadata associated with a user, model version, or generation session, to support source attribution \[23, 92, 90, 9\]. Cryptographic approaches also study preservation of the model’s output distribution, often through computational indistinguishability: observers without the secret key should be unable to efficiently distinguish watermarked outputs from ordinary model outputs, even under repeated adaptive queries \[11, 10\]. We take a statistical perspective, studying the trade-off between detection power and fixed-key generation diversity under the constraint that averaging over keyed pseudorandomness exactly preserves the original NTP distribution. Finally, robustness to text modification has been studied through both practical design and theoretical impossibility results. Some token-level methods improve detection robustness by searching for text segments that remain consistent with the watermark signal \[43, 44\]. Semantic watermarking methods embed signals using sentence-level representations to improve robustness to paraphrasing \[33, 39\]. Zhang et al. \[94\] establish limits on robustness by showing that, under specified assumptions, watermarks can be removed without substantially degrading text quality.

## A.2 Unbiasedness and fixed-key diversity

Unbiased watermarks preserve the model’s NTP distribution after averaging over keyed pseudorandomness. Such watermarks are variously called unbiased, distribution-preserving, or distortion-free. We use the term *unbiased*, following the statistical literature \[36, 48\]. From this perspective, an unbiased watermark defines a coupling between the keyed pseudorandomness $\Xi$ and the generated token $W$ whose token marginal equals the original NTP distribution. This coupling perspective encompasses a growing number of token-sampling rules driven by keyed pseudorandomness, including Gumbel-max sampling \[1, 73\], distribution-preserving reweighting \[36, 87, 8\], inverse-transform sampling \[44\], coupling-optimized methods \[89, 81\], and tournament sampling \[17\].

Although these methods are described as unbiased, their guarantees may hold at different levels. Token-level unbiasedness requires that, at a fixed prefix, averaging over $\Xi$ recovers the NTP distribution $\boldsymbol P$. Sequence-level unbiasedness further requires the joint distribution of the entire generated sequence to match that of the original model. This is a stronger guarantee: because keyed pseudorandomness is computed from the key and context window, repeated contexts reuse the same values and create dependence across positions. Such reuse can make detection scores dependent even in unwatermarked text \[23, 5\]. SynthID-Text handles these issues by masking repeated context windows during generation and excluding repeated scores during detection \[17\]. Our formulation is at the token level for simplicity, but it can be extended to the sequence level with appropriate handling of repeated contexts, such as repeated-context masking.

Unbiasedness alone does not determine how much sampling randomness remains under a fixed key. Several methods explicitly address this aspect of generation diversity. GumbelSoft replaces the deterministic choice in the Gumbel-max watermark with softmax sampling, restoring randomness without generally preserving the original NTP distribution \[24\]. Among unbiased methods, SynthID-Text retains more sampling randomness by using fewer tournament layers \[17\], while TextSeal does so by selecting between two keys more evenly \[73\]. Our approach quantifies diversity through the entropy remaining after fixing the keyed pseudorandomness and controls its loss within an unbiased OT formulation.

## A.3 Coupling optimization and OT

The coupling perspective provides one way to formulate watermark design as an optimization problem. Related optimization approaches differ in their objectives and in how much they allow the original token distribution to change. He et al. \[28\] allow a bounded deviation from that distribution and jointly optimize the watermarking scheme and detector to maximize detection power, subject to a bound on the worst-case false positive rate. Unbiasedness here corresponds to allowing no deviation. Gloaguen et al. \[26\] likewise consider both unbiased and biased watermarks within a broader constrained optimization framework. Their proposed PPL-based methods control expected log-likelihood, which does not generally ensure unbiasedness.

Among unbiased methods, different objectives and constraints lead to different forms of coupling. Long et al. \[56\] maximize worst-case detection power over a class of NTP distributions, while Huang et al. \[38\] jointly optimize the coupling and a detection statistic to maintain anytime-valid detection when the text length is chosen adaptively. SimplexWater and HeavyWater use OT objectives based on coding theory and heavy-tailed distributions, respectively \[81\]. They use entropy regularization to facilitate numerical solution, with a fixed regularization parameter of $0.05$ in their experiments. Our method adjusts the regularization parameter to meet an entropy-loss budget, controlling the average retained entropy. OT-based watermarking also extends beyond presence detection. For example, ArcMark uses OT to embed and recover multi-byte messages while preserving average next-token predictions \[25\], which is beyond our scope.

Our watermark construction builds on entropy-regularized OT and Sinkhorn iterations \[15, 67, 61\]. Outside watermarking, Gumbel randomness and entropy regularization have also been combined for other purposes. Gumbel–Sinkhorn networks use this combination to obtain a differentiable relaxation for learning latent permutations \[58\]. Taet al. \[79\] derive entropic OT by smoothing the semi-discrete dual with independent Gumbel perturbations. In their formulation, the perturbations induce the regularization. In ours, keyed Gumbel values specify the cost table, while a separate KL penalty controls the loss of sampling entropy.

## A.4 Statistical inference for language-model watermarks

Given a watermarking method, statistical inference uses its embedded signal to draw conclusions from observed text while controlling errors or quantifying uncertainty. Three main tasks ask whether a watermark is present, how much of its signal remains, and where it occurs. From an information-theoretic perspective, Li et al. \[51\] propose an alternative taxonomy of watermark forensics comprising detection, attribution, payload extraction, and localization.

The first task, global detection, asks whether the text as a whole contains a watermark. It combines evidence across token positions while controlling the false positive rate \[37, 48\]. Robust detection addresses the same question when editing has weakened or removed part of the signal \[50, 95, 44, 29\]. The same detection task can also be performed sequentially, accumulating evidence as tokens arrive and permitting stopping at any time without inflating the false positive rate \[77, 38\]. The second task, proportion estimation, quantifies the fraction of token positions that still carry the watermark signal \[49\]. The third task, localization, identifies the positions or text segments that carry watermark evidence, for example, by scanning candidate segments or locating boundaries between watermarked and unwatermarked regions \[52, 97, 4, 73, 3\]. We focus here on global detection, but existing proportion estimation and localization methods for Gumbel-max watermarks can be adapted to textGrain through its Gumbel-based detection scores.

# B Unbiased watermarking as regularized OT

## B.1 Regularized OT for unbiased watermarking

In this section, we generalize our OT formulation by replacing the KL penalty with a general $f$-divergence. Let $\mathcal X$ denote the space of keyed pseudorandom values $\Xi$, with distribution $\mu$. At a fixed prefix, an unbiased watermark defines a coupling $\pi\in\Pi(\boldsymbol P,\mu)$ with conditional token law $\pi(\cdot\mid\xi)$ satisfying $$\begin{equation*}
 \int \pi(w\mid\xi)\,\mu(\,\mathrm d\xi)=P_w,
 \qquad w\in\mathcal V.
\end{equation*}$$ For probability measures $\pi,\nu$, the KL divergence is $D_{\mathrm{KL}}\!\left(\pi\middle\|\nu\right)=\int\log(\,\mathrm d\pi/\,\mathrm d\nu)\,\,\mathrm d\pi$ when $\pi$ is absolutely continuous with respect to $\nu$ (written $\pi\ll\nu$), and $+\infty$ otherwise.[^2] Define the mutual information between $W$ and $\Xi$ and the conditional entropy of $W$ given $\Xi$ by $$\begin{equation*}
    I_\pi(W;\Xi)=D_{\mathrm{KL}}\!\left(\pi\middle\|\boldsymbol P\otimes\mu\right),
    \qquad
    H_\pi(W\mid\Xi)=\mathbb E_{\Xi\sim\mu}H\{\pi(\cdot\mid\Xi)\}.
\end{equation*}$$ For finite $\mathcal V$, they satisfy $I_\pi(W;\Xi)=H(\boldsymbol P)-H_\pi(W\mid\Xi)$ \[14\].

A function $f:[0,\infty)\to\mathbb R\cup\{+\infty\}$ is a normalized $f$-divergence generator if it is convex, lower semicontinuous,[^3] twice differentiable at $1$, and satisfies $f(1)=f'(1)=0$ and $f''(1)=1$. The corresponding $f$-divergence is $$D_f(\pi\Vert\boldsymbol P\otimes\mu)
=\int f\!\left(\frac{\,\mathrm d\pi}{\,\mathrm d(\boldsymbol P\otimes\mu)}\right)
\,\mathrm d(\boldsymbol P\otimes\mu)$$ when $\pi\ll\boldsymbol P\otimes\mu$; otherwise, we set it to $+\infty$.

For a finite vocabulary, every coupling $\pi\in\Pi(\boldsymbol P,\mu)$ satisfies $\pi\ll\boldsymbol P\otimes\mu$. Indeed, its prescribed marginals imply $\pi(\{w\}\times A)\leq\min\{P_w,\mu(A)\}$ for every token $w$ and measurable set $A$. Thus, $\pi(\{w\}\times A)=0$ whenever $P_w=0$ or $\mu(A)=0$.

Choosing $f(r)=r\log r-r+1$ recovers KL divergence. Choosing $f(r)=\tfrac12(r-1)^2$ gives one-half of the Pearson $\chi^2$ divergence.

The classical Kantorovich problem minimizes expected cost over couplings with prescribed marginals \[83, 74, 67\]. We add an $f$-divergence penalty to limit dependence between the token and keyed pseudorandomness. With regularization parameter $\lambda>0$, the resulting problem is \[18\] $$\begin{equation}
 \pi_\lambda
 \in\operatorname*{arg\,min}_{\pi\in\Pi(\boldsymbol P,\mu)}
 \left\{
  \mathbb E_\pi[c(W,\Xi)]
  +\lambda D_f(\pi\Vert\boldsymbol P\otimes\mu)
 \right\}.
\end{equation}$$ The cost favors particular token–pseudorandomness pairs, while the penalty discourages departure from independence. Removing the penalty gives the unregularized OT problem. Sampling from $\pi_\lambda(\cdot\mid\xi)$ preserves the token distribution $\boldsymbol P$ after averaging over $\Xi\sim\mu$.

## B.2 Divergence, regularization and diversity

The following proposition gives the conditional sampling law in our finite-vocabulary setting, following the convex-duality characterization of regularized OT \[19, 80\].

Suppose $P_w>0$ for every $w\in\mathcal V$ and $\int\max_w|c(w,\xi)|\,\mu(\,\mathrm d\xi)<\infty$, with $c$ measurable. Let $f$ be a normalized generator that is finite and continuous on $[0,\infty)$ and continuously differentiable on $(0,\infty)$. For $\lambda>0$, let $\pi_\lambda$ be a solution of (6). There exist token-specific adjustments $u_w\in\mathbb R$, a normalization function $v:\mathcal X\to\mathbb R$, and nonnegative corrections $\eta_w:\mathcal X\to[0,\infty)$ such that, for every $w$ and $\mu$-almost every $\xi$,[^4] $$\begin{equation}
 f'\!\left(\frac{\pi_\lambda(w\mid\xi)}{P_w}\right)
 =\frac{u_w+v(\xi)+\eta_w(\xi)-c(w,\xi)}{\lambda},
 \qquad \eta_w(\xi)\pi_\lambda(w\mid\xi)=0.
\end{equation}$$ Conversely, any coupling in $\Pi(\boldsymbol P,\mu)$ satisfying (7) solves (6).

*Proof of 1.* See Section G.1. ◻

#### Choice of divergence.

KL is the standard entropic OT regularizer \[15, 67\], while Pearson chi-square is covered by generalized OT formulations \[18\]. As 1 shows, KL reweights the NTP probabilities exponentially. Pearson instead uses an affine adjustment, setting negative values to zero.

Under the assumptions of 1, KL regularization gives $$\begin{equation}
 \pi_\lambda(w\mid\xi)
 =\frac{P_w\exp\{(u_w-c(w,\xi))/\lambda\}}
 {\sum_{a\in\mathcal V}P_a\exp\{(u_a-c(a,\xi))/\lambda\}}.
\end{equation}$$ The vector $\boldsymbol u=(u_w)_{w\in\mathcal V}$ is obtained by maximizing $$\begin{equation}
 H_\lambda(\boldsymbol u)
 =\sum_wP_wu_w
 -\lambda\mathbb E_{\Xi\sim\mu}
 \log\!\left[\sum_wP_w\exp\{(u_w-c(w,\Xi))/\lambda\}\right].
\end{equation}$$

Pearson chi-square regularization gives $$\pi_\lambda(w\mid\xi)
 =P_w\left[1+\frac{u_w+v(\xi)-c(w,\xi)}{\lambda}\right]_+,$$ Here, $[x]_+=\max\{x,0\}$. For each $\xi$ and a given $\boldsymbol u$, $v(\xi)$ is the unique solution of $\sum_wP_w[1+\{u_w+v(\xi)-c(w,\xi)\}/\lambda]_+=1$. The values $u_w$ are chosen to satisfy $\mathbb E_{\Xi\sim\mu}\pi_\lambda(w\mid\Xi)=P_w$ for every $w$.

*Proof of 1.* See Section G.1. ◻

#### Regularization parameter and divergence budget.

Instead of choosing $\lambda$ directly, we can specify a divergence budget $\bar D\geq0$ and minimize cost subject to that budget: $$\begin{equation}
 \min_{\pi\in\Pi(\boldsymbol P,\mu)}\mathbb E_\pi[c(W,\Xi)]
 \quad\text{subject to}\quad
 D_f(\pi\Vert\boldsymbol P\otimes\mu)\leq\bar D.
\end{equation}$$

Problem (10) satisfies Slater’s condition if there exists a coupling $\widetilde\pi\in\Pi(\boldsymbol P,\mu)$ that strictly satisfies the divergence budget: $$\begin{equation*}
 \mathbb E_{\widetilde\pi}[c(W,\Xi)]<\infty,
 \qquad
 D_f(\widetilde\pi\Vert\boldsymbol P\otimes\mu)<\bar D.
\end{equation*}$$

Let $P_{\min}=\min_{w\in\operatorname{supp}(\boldsymbol P)}P_w$. Suppose that $f$ is finite on $[0,P_{\min}^{-1}]$ and that $c$ is measurable with $\int\max_{w\in\operatorname{supp}(\boldsymbol P)}|c(w,\xi)|\,\mu(\,\mathrm d\xi)<\infty$. If (10) satisfies Slater’s condition (Definition 2), then every minimizer of (10) also minimizes (6) for some $\lambda\geq0$. The divergence attained by a regularized minimizer is nonincreasing in $\lambda$.

*Proof of 2.* See Section G.1. ◻

Thus, under the stated conditions, setting $\bar D=\beta H(\boldsymbol P)$ yields a constrained optimum $\pi_\lambda$ that also solves the regularized OT problem (6) for a suitable $\lambda\geq0$. Conversely, a regularized optimum $\pi_\lambda$ solves the constrained problem with $\beta=D_f(\pi_\lambda\Vert\boldsymbol P\otimes\mu)/H(\boldsymbol P)$, provided that $H(\boldsymbol P)>0$.

#### Fixed-key diversity.

We quantify fixed-key diversity by the fraction of the original NTP entropy retained after conditioning on $\Xi$, averaged over its values.

For a coupling $\pi\in\Pi(\boldsymbol P,\mu)$ with $H(\boldsymbol P)>0$, its entropy retention is $$\begin{equation*}
        \operatorname{EntRet}(\pi)
        :=\frac{\mathbb E_\Xi H\{\pi(\cdot\mid\Xi)\}}{H(\boldsymbol P)}.
\end{equation*}$$

Since $\operatorname{EntRet}(\pi)=1-I_\pi(W;\Xi)/H(\boldsymbol P)$, the entropy-loss constraint $I_\pi(W;\Xi)\leq\beta H(\boldsymbol P)$ guarantees retention of at least a fraction $1-\beta$ on average.

## B.3 Existing watermarks in the OT framework

We describe representative watermarks through the OT formulation in (6). Their constructions differ in the law of the keyed pseudorandomness $\Xi$, the cost function $c$, the divergence generator $f$ and the regularization parameter $\lambda$, as summarized in Table 1.

#### Gumbel-max.

The Gumbel-max watermark selects a token by adding keyed Gumbel noise to its log NTP probability and taking the largest value \[1\]. Let the keyed pseudorandomness $\Xi=\boldsymbol Z=(Z_w)_{w\in\mathcal V}$ consist of $|\mathcal V|$ independent standard Gumbel variables, whose distribution function is $F_G(z)=\exp\{-\exp(-z)\}$. The token selection rule is $$\begin{equation}

    W_{\mathrm{next}}=\mathcal S_{\mathrm{Gum}}(\boldsymbol P,\boldsymbol Z)
    =\operatorname*{arg\,max}_{w\in\mathcal V}\{\log P_w+Z_w\}.
\end{equation}$$ Taking expectation over $\boldsymbol Z$ recovers the NTP distribution $\boldsymbol P$ \[57\]. At a fixed prefix, fixing $\boldsymbol Z$ determines the next token $W_{\mathrm{next}}$, leaving zero conditional sampling entropy. Its average is therefore also zero: $H_\pi(W_{\mathrm{next}}\mid\boldsymbol Z)=0$. Detection reconstructs the observed token’s Gumbel value $Z_{W_{\mathrm{next}}}$ and sums $-\log\{1-F_G(Z_{W_{\mathrm{next}}})\}$ across different positions. Large sums provide evidence of watermarking \[1, 23\].

In (6), this construction corresponds to $\mu=\operatorname{Gumbel}(0,1)^{\otimes|\mathcal V|}$, $c_{\rm Gum}(w,\boldsymbol Z)=-Z_w$ and $\lambda=0$. The selection rule (11) is the $\lambda\downarrow0$ limit of the softmax sampling rule in Corollary 1, with $u_w=\log P_w$. These potentials $(u_w)_{w\in\mathcal V}$ maximize $H_0(\cdot)$, the zero-regularization limit of the dual objective (9), and yield the required token marginal $\boldsymbol P$. They are thus available in closed form without numerical optimization.

| Watermark | Law of $\Xi$ | Cost | Regularizer | $\lambda$ | Explicit? | Comments |
|:---|:---|:---|:---|:---|:---|:---|
| Gumbel-max | $\operatorname{Gumbel}(0,1)^{\otimes\vert\mathcal V\vert}$ | $-Z_w$ | None | $0$ | Yes | Zero conditional sampling entropy |
| TextSeal | $\operatorname{Gumbel}(0,1)^{\otimes 2\vert\mathcal V\vert}$ | $-\log q_{\rm TS}(w\mid\Xi)$ | KL | $1$ | Yes | Conditional sampling entropy at most $\log 2$ |
| HeavyWater | $\operatorname{Unif}([m])$ | $-X_{w,j}$ | KL | 0.05 | No | Fixed regularization; no prescribed entropy budget |
| 1-layer SynthID-Text | $\operatorname{Bern}(1/2)^{\otimes\vert\mathcal V\vert}$ | $-G_w$ | Pearson $\chi^2$ | $1$ | Yes | More layers reduce diversity on average |
| textGrain (ours) | $\operatorname{Unif}([m])$ | $-G_{bj}$ | KL | Adaptive | No | Controls the fraction of entropy lost |

Table 1: Representative watermark constructions in the OT formulation (6). “Explicit” indicates a closed-form sampling rule. Otherwise, the coupling has to be computed numerically.

#### TextSeal.

TextSeal randomly selects between two Gumbel-max outputs to retain sampling randomness under fixed keys \[73\]. Let $\Xi=(\boldsymbol Z^{(1)},\boldsymbol Z^{(2)})$ contain two independent vectors of standard Gumbel variables, with joint law $\mu=\operatorname{Gumbel}(0,1)^{\otimes 2|\mathcal V|}$. Denote the two Gumbel-max outputs by $W^{(a)}=\mathcal S_{\mathrm{Gum}}(\boldsymbol P,\boldsymbol Z^{(a)})$, $a\in\{1,2\}$, one for each key. TextSeal selects the second with probability $p_{\rm mix}$, independently of $\Xi$, giving $$\begin{equation*}
    q_{\mathrm{TS}}(w\mid\Xi)
    =(1-p_{\rm mix})\1\{w=W^{(1)}\}+p_{\rm mix}\1\{w=W^{(2)}\},
    \qquad 0\leq p_{\rm mix}\leq\tfrac12.
\end{equation*}$$ Each output has marginal distribution $\boldsymbol P$, so this mixture defines an unbiased coupling $\pi^{\rm TS}\in\Pi(\boldsymbol P,\mu)$. An equivalent KL-regularized OT representation uses the cost $c_{\rm TS}(w,\Xi)=-\log q_{\mathrm{TS}}(w\mid\Xi)$ with $\lambda=1$, where $c_{\rm TS}=+\infty$ wherever $q_{\mathrm{TS}}=0$.[^5] When $p_{\rm mix}=0$, the decoder $q_{\mathrm{TS}}$ reduces to Gumbel-max, although the cost differs from the Gumbel case above. Detection reconstructs the exponential score $-\log\{1-F_G(Z_w^{(a)})\}$ under each key and combines the two scores with weights $1-p_{\rm mix}$ and $p_{\rm mix}$. The two scores can also be weighted by the next-token entropy estimated by a proxy model, which gives more weight to higher-entropy positions \[73\].

The average retained entropy here is bounded by $\log 2$. To see this, random key selection contributes entropy only when the two keys select different tokens, which happens with probability $1-\sum_wP_w^2$. Therefore, $\mathbb E_\Xi H\{q_{\mathrm{TS}}(\cdot\mid\Xi)\} =\left(1-\sum_{w\in\mathcal V}P_w^2\right)h_2(p_{\rm mix})$, where $h_2(p)=-p\log p-(1-p)\log(1-p)\leq\log 2$. In contrast, our entropy budget guarantees average retention of at least $(1-\beta)H(\boldsymbol P)$, which can exceed this ceiling.

#### HeavyWater.

HeavyWater constructs a cost table from heavy-tailed random variables and uses OT to favor high-valued token–column pairs \[81\].[^6] Given a table $\boldsymbol X=(X_{w,j})_{w,j} \in \mathbb R^{|\mathcal V| \times m}$ with one row per token and $m$ columns, it solves $$\pi_{\mathrm{HW}} = \operatorname*{arg\,min}_{\pi\in\Pi(\boldsymbol P,\boldsymbol u_m)}
\left\{
-\sum_{w,j}\pi(w,j)X_{w,j}
+\lambda D_{\mathrm{KL}}\!\left(\pi\middle\|\boldsymbol P\otimes\boldsymbol u_m\right)
\right\}.$$ This construction favors pairs with large $X_{w,j}$, while the marginal constraints preserve the token probabilities $\boldsymbol P$ and assign equal probability to each column. Their experiments construct $\boldsymbol X$ from log-normal entries $A_{w,j}=\exp(Z_{w,j})$, where $Z_{w,j}\overset{\rm iid}{\sim}\mathcal N(0,1)$, and standardize each token row across its $m$ columns \[81\]: $$X_{w,j}=\frac{A_{w,j}-\bar A_w}{s_w},\qquad
\bar A_w=\frac1m\sum_{j=1}^m A_{w,j},\qquad
s_w^2=\frac1m\sum_{j=1}^m(A_{w,j}-\bar A_w)^2.$$ This standardization makes the entries within each row dependent. After computing the coupling, HeavyWater selects a column $J$ uniformly and samples a token $w$ with probability $m\pi_{\mathrm{HW}} (w,J)$. Averaging over $J$ recovers $P_w$. As a summary, in the OT formulation (6), the construction corresponds to $\Xi=J$, $\mu=\operatorname{Unif}([m])$, $c(w,j)=-X_{w,j}$, and KL regularization. Detection reconstructs the selected column and reads the observed token’s entry $X_{w,J}$. An unusually large average across scored positions provides evidence of watermarking.

Entropy regularization serves different purposes in HeavyWater and our textGrain. HeavyWater uses it to facilitate numerical solution with standard Sinkhorn iterations. Its experiments rescale the cost to $[0,1]$ and fix $\lambda=0.05$ \[81\]. In contrast, textGrain adapts $\lambda$ to meet an entropy-loss budget and control fixed-key diversity, using the algorithm described in Appendix C.1.

#### SynthID-Text.

SynthID-Text embeds a watermark through multiple tournament layers. Each layer draws two candidates independently from the current token distribution and retains the one with the higher keyed binary score, breaking ties uniformly \[17\]. For one layer, let the keyed pseudorandomness $\Xi=\boldsymbol G=(G_w)_{w\in\mathcal V}$ consist of independent $\operatorname{Bern}(1/2)$ variables. If the candidates have distribution $\boldsymbol P$, then, conditional on $\boldsymbol G$, the winner has distribution $$\begin{equation}
    \pi^{\rm Syn}(w\mid\boldsymbol G)
    =P_w\{1+G_w-q(\boldsymbol G)\},
    \qquad
    q(\boldsymbol G)=\sum_{w\in\mathcal V}P_wG_w.
\end{equation}$$ Here $q(\boldsymbol G)$ is the probability that a candidate receives score one. The tournament favors score-one tokens, while averaging over $\boldsymbol G$ recovers $\boldsymbol P$. Gloaguen et al. \[26\] relate this sampling rule to Pearson $\chi^2$ regularization. As the following proposition shows, this tournament corresponds to $c(w,\boldsymbol G)=-G_w$, $f_{\chi^2}(r)=(r-1)^2/2$ and $\lambda=1$ in the OT formulation (6).

Let $\mu_{\rm Ber}=\operatorname{Bern}(1/2)^{\otimes|\mathcal V|}$ be the law of $\boldsymbol G$. The coupling with $\boldsymbol G$-marginal $\mu_{\rm Ber}$ and conditional law (12) uniquely solves $$\min_{\pi\in\Pi(\boldsymbol P,\mu_{\rm Ber})}
    \left\{
    \mathbb E_\pi[-G_W]
    +D_{\chi^2}(\pi\Vert\boldsymbol P\otimes\mu_{\rm Ber})
    \right\},$$ where $D_{\chi^2}$ uses the generator $f_{\chi^2}(r)=(r-1)^2/2$.

*Proof of 3.* See Section G.2. ◻

Each subsequent layer uses the preceding layer’s winner distribution as its candidate distribution and an independent binary score vector. Thus multiple layers compose unbiased Pearson-regularized OT updates and still preserve $\boldsymbol P$ on average. This correspondence applies to the two-candidate, fair-binary construction described here. Detection reconstructs the observed token’s binary scores at each layer and combines them across layers and positions. Unusually large values provide evidence of watermarking \[17\].

## B.4 Limiting behaviors of the regularized OT coupling

In this subsection, we analyze the limiting behavior of the coupling and objective value as $\lambda\to\infty$ and $\lambda\to0$. The results below are stated for token-pseudorandom couplings, and apply equally to our block construction, with $w$ and $\boldsymbol P$ replaced by $b$ and $\boldsymbol P^{\rm blk}$, respectively.

#### Large-$\lambda$ regime.

Let $\Xi\in[m]$ with probabilities $\mu_j=\mathbb{P}(\Xi=j)$. The costs then form a finite $|\mathcal V| \times m$ table, with entries $c_{wj}=c(w,j)$. Adding a term that depends only on the row or column does not change the optimizer in (6).[^7] We therefore remove these terms by centering the cost in both directions: $$\begin{equation}
 c^\circ_{wj}
 :=c_{wj}-\sum_{s=1}^m\mu_sc_{ws}
 -\sum_{v\in\mathcal V}P_vc_{vj}
 +\sum_{v\in\mathcal V}\sum_{s=1}^mP_v\mu_sc_{vs}.
\end{equation}$$ For any array, the superscript $\circ$ denotes the same centering operation, using weights $\boldsymbol P$ and $\mu$. By construction, $c^\circ$ has zero $\mu$-weighted row means and zero $\boldsymbol P$-weighted column means, that is, $\sum_{j=1}^m\mu_jc^\circ_{wj}=0$ for every $w$ and $\sum_{w\in\mathcal V}P_wc^\circ_{wj}=0$ for every $j$. The weighted second and third moments of the centered cost are, respectively, $$\begin{equation}
    \sigma_c^2:=\sum_{w,j}P_w\mu_j(c^\circ_{wj})^2,
    \qquad
    M_{3,c}:=\sum_{w,j}P_w\mu_j(c^\circ_{wj})^3.
\end{equation}$$

Assume $P_w>0$ and $\mu_j>0$ for every $w,j$, and that $c$ is finite. Let $f$ satisfy Theorem 1 and be three times continuously differentiable near one. Then, for all sufficiently large $\lambda$, the regularized OT problem in (6) has a unique interior optimizer $\pi_\lambda^f$.

$$\begin{itemize}[leftmargin=*,itemsep=0.4em]
\item \emph{Coupling.} Uniformly in $(w,j)$,
\begin{equation}
 \frac{\pi_\lambda^f(w\mid j)}{P_w}
 =1-\frac{c^\circ_{wj}}{\lambda}
 -\frac{f'''(1)}{2\lambda^2}
   \left\{(c^\circ)^2\right\}_{wj}^\circ
 +o(\lambda^{-2}).
\end{equation}

\item \emph{Cost and divergence.} Moreover,
\begin{align}
 \mathbb E_{\pi_\lambda^f}c-\mathbb E_{\boldsymbol P\otimes\mu}c
 &=-\frac{\sigma_c^2}{\lambda}
   -\frac{f'''(1)M_{3,c}}{2\lambda^2}
   +o(\lambda^{-2}),\\
 D_f(\pi_\lambda^f\Vert\boldsymbol P\otimes\mu)
 &=\frac{\sigma_c^2}{2\lambda^2}
   +\frac{f'''(1)M_{3,c}}{3\lambda^3}
   +o(\lambda^{-3}).
\end{align}
\end{itemize}$$

*Proof of 1.* See Section G.3. ◻

The expansion shows that the leading change in $\pi_\lambda^f(w\mid j)/P_w$ is $-c^\circ_{wj}/\lambda$, the same for every smooth normalized divergence generator $f$. The choice of $f$ makes a difference through $f'''(1)$ in the second-order term, which also depends on the centered cost. For KL, $f'''(1)=-1$, whereas for Pearson chi-square, $f'''(1)=0$. Their couplings therefore agree to first order in $\lambda^{-1}$ but generally differ at second order. This agreement is local to the large-$\lambda$ regime. The same expansion also quantifies the difference between the conditional sampling laws. For two such generators $f$ and $g$, their total-variation distance $\mathrm{TV}$ satisfies $$\begin{equation*}
    \lim_{\lambda\to\infty}\lambda^2\mathbb E_\Xi\mathrm{TV}\bigl(\pi_\lambda^f(\cdot\mid\Xi),
    \pi_\lambda^g(\cdot\mid\Xi)\bigr)
    =
    \frac{|f'''(1)-g'''(1)|}{4}
    \sum_{w,j}P_w\mu_j
    \left|\left\{(c^\circ)^2\right\}_{wj}^\circ\right|.
\end{equation*}$$

To interpret $M_{3,c}$, consider a cost table whose negated entries $-c(w,j)$ are iid with distribution $F$ and finite third absolute moment. Let $\kappa_{3,F}:=\mathbb E[(Y-\mathbb EY)^3]$ for $Y\sim F$. Although $M_{3,c}$ depends on the realized table, its expectation over the table construction is $$\begin{equation*}
        \mathbb E[M_{3,c}]
        =-\kappa_{3,F}
        \left(1-3\sum_wP_w^2+2\sum_wP_w^3\right)
        \left(1-3\sum_j\mu_j^2+2\sum_j\mu_j^3\right).
\end{equation*}$$ When $\mu=\operatorname{Unif}([m])$, the second factor is $(m-1)(m-2)/m^2$. For standardized Gumbel variables, $\kappa_{3,F}=12\sqrt{6}\,\zeta(3)/\pi^3>0$, where $\zeta$ is the Riemann zeta function, so $\mathbb E[M_{3,c}]\leq0$.

#### Small-$\lambda$ regime.

As $\lambda\to0$, the objective approaches the unregularized OT cost. The following theorem shows that every limit point is an unregularized OT solution. If this solution is unique, the coupling converges to it regardless of $f$. In this case, KL converges exponentially, whereas Pearson $\chi^2$ reaches the solution exactly for all sufficiently small $\lambda$.

Suppose that $\Xi\in[m]$ and all entries $c_{wj}$ of the cost table are finite. Let $f$ satisfy Theorem 1. For each $\lambda>0$, let $\pi_\lambda^f$ be a solution of (6), and let $\mathcal A_0$ denote the set of minimizers of its unregularized counterpart ($\lambda=0$). Assume that some $\pi_0\in\mathcal A_0$ has finite expected cost and finite divergence $D_f(\pi_0\Vert\boldsymbol P\otimes\mu)$.

$$\begin{itemize}[leftmargin=*,itemsep=0.4em]
\item \emph{Value.} For every $\lambda>0$,
\begin{equation}
 0\leq \mathbb E_{\pi_\lambda^f}c-\mathbb E_{\pi_0}c
 \leq \lambda D_f(\pi_0\Vert\boldsymbol P\otimes\mu).
\end{equation}

\item \emph{Endpoint.} Any entrywise limit of $\pi_\lambda^f$ along
 a sequence $\lambda\downarrow0$ belongs to $\mathcal A_0$.
If $\mathcal A_0=\{\pi_0\}$, every entry converges to that of $\pi_0$:
\begin{equation}
 \pi_\lambda^f(w,j)\longrightarrow\pi_0(w,j)
 \quad\text{for every }w\in\mathcal V,\ j\in[m],
 \qquad\lambda\downarrow0.
\end{equation}

\item \emph{Rates for KL and Pearson $\chi^2$.} If $\mathcal A_0=\{\pi_0\}$, there exist constants $a,b,\lambda_*>0$, depending on the cost table and marginals, such that
\begin{equation}
 \|\pi_\lambda^{\rm KL}-\pi_0\|_1\leq a e^{-b/\lambda}
 \quad(\lambda>0),
 \qquad
 \pi_\lambda^{\chi^2}=\pi_0
 \quad(0<\lambda<\lambda_*).
\end{equation}
Here $\|\pi-\pi_0\|_1=\sum_{w,j}|\pi(w,j)-\pi_0(w,j)|$.
\end{itemize}$$

*Proof of 2.* See Section G.4. ◻

For a general class of convex regularizers, Di Marino and Gerolin \[19\] establish qualitative convergence to independence as $\lambda\to\infty$ and to unregularized OT as $\lambda\to0$. In our case, for large $\lambda$, we give an explicit second-order asymptotic expansion in the finite-table setting, showing how the departure from independence depends on the cost, marginals and divergence. For small $\lambda$, exponential convergence in finite-dimensional entropic problems was established by Cominetti and San Martín \[13\], with explicit nonasymptotic bounds given by Weed \[84\]. The cost bound in (18) follows directly from the comparison argument in Eckstein and Nutz \[20\]. The convergence in (19) follows from Tikhonov regularization \[59\].

# C Block OT with entropy calibration: solver and guarantees

## C.1 Solving the OT problem under an entropy constraint

We solve the KL-regularized OT problem in (3) by alternating a coupling update with an adjustment of $\lambda$ towards the target entropy-loss fraction. Recall that $\boldsymbol P^{\rm blk}$ is the block distribution, $\boldsymbol u_m$ is the uniform column distribution, and $c(b,j)=-G_{bj}$ is the cost assigned to block $b$ and column $j$. For $\lambda>0$, the equivalent maximization problem is

$$\begin{equation}
 \boldsymbol\pi_\lambda
 \in\operatorname*{arg\,max}_{\boldsymbol\pi\in\Pi(\boldsymbol P^{\rm blk},\boldsymbol u_m)}
 \left\{\langle\boldsymbol\pi,\boldsymbol G\rangle
 -\lambda D_{\mathrm{KL}}\!\left(\boldsymbol\pi\middle\|\boldsymbol P^{\rm blk}\otimes\boldsymbol u_m\right)\right\}.
\end{equation}$$ Algorithm 2 gives the full procedure for one token position.

Block probabilities $\boldsymbol P^{\mathrm{blk}}$, cost table $c$, NTP entropy $H(\boldsymbol P)$ and target fraction $\beta\geq0$

$\lambda=1$, $\boldsymbol v=\boldsymbol u_m$, $a=1/2$, $\lambda_{\min}=10^{-2}$, $\lambda_{\max}=10^2$

Tolerance $\varepsilon_I\geq0$ and maximum iterations $N_{\rm it}\geq1$ Remove zero-mass blocks and the corresponding rows of $c$ **return** $\boldsymbol P^{\mathrm{blk}}\otimes\boldsymbol u_m$, zero entropy loss and status “independent coupling” $\beta\gets\min\!\left\{\beta,\,(1-10^{-8})H(\boldsymbol P^{\mathrm{blk}})/H(\boldsymbol P),\,\log m/H(\boldsymbol P)\right\}$ If $\beta=0$, return the independent coupling with zero entropy loss Set $\delta_{\rm num}=10^{-12}H(\boldsymbol P^{\mathrm{blk}})/H(\boldsymbol P)$ Form $\boldsymbol K_\lambda=\exp \{-c(b,j)/\lambda\}_{bj}$ $\boldsymbol u\gets\boldsymbol P^{\mathrm{blk}}/(\boldsymbol K_\lambda\boldsymbol v)$; $\boldsymbol v\gets\boldsymbol u_m/(\boldsymbol K_\lambda^\top\boldsymbol u)$ $\log\boldsymbol v\gets\log\boldsymbol v-m^{-1}(\1^\top\log\boldsymbol v)\1$ $\boldsymbol u\gets\boldsymbol P^{\mathrm{blk}}/(\boldsymbol K_\lambda\boldsymbol v)$ Rescale each column of $\operatorname{diag}(\boldsymbol u)\boldsymbol K_\lambda$ independently to sum to $1/m$, giving $\boldsymbol\pi_s$ $\widetilde{\boldsymbol\pi}_s\gets\mathcal R(\boldsymbol\pi_s)$ using (22) Compute the entropy-loss fraction $\widehat\beta_s$ using (23) **return** $\widetilde{\boldsymbol\pi}_s$, $\widehat\beta_s$ and whether $|\widehat\beta_s-\beta|\leq\varepsilon_I$ $\lambda_{\rm new}\gets\operatorname{clip}_{[\lambda_{\min},\lambda_{\max}]}\!\left[\lambda\left\{\max(\widehat\beta_s,\delta_{\rm num})/\beta\right\}^{a}\right]$ Rescale $\boldsymbol v\gets\exp\!\left\{(\lambda/\lambda_{\rm new})\log\boldsymbol v\right\}$; then set $\lambda\gets\lambda_{\rm new}$

#### Initialization.

We first remove zero-mass blocks and adjust the target to respect the entropy-loss bound. Line 2 removes these blocks before the iterations. If the target or block entropy is zero, the algorithm returns the independent coupling, avoiding division by zero when $H(\boldsymbol P)=0$. Otherwise, line 2 caps the entropy-loss budget $\beta H(\boldsymbol P)$ at $\min\{(1-10^{-8})H(\boldsymbol P^{\rm blk}),\log m\}$ to avoid unnecessary iterations towards an unattainable loss. This cap follows the upper bound in 4, with a small margin (from the factor $1-10^{-8}$) below the block entropy.

#### Sinkhorn iterations.

For each $\lambda>0$, Sinkhorn iterations adjust the coupling towards the prescribed marginals. Define $K_\lambda(b,j)=\exp\{-c(b,j)/\lambda\}$. The optimal coupling has the form $\boldsymbol\pi_\lambda=\operatorname{diag}(\boldsymbol u)\boldsymbol K_\lambda\operatorname{diag}(\boldsymbol v)$, where $\boldsymbol u$ and $\boldsymbol v$ scale its rows and columns \[15\]. To avoid numerical overflow and underflow, we store the kernel and scaling vectors in logarithmic form and evaluate the required sums using log-sum-exp \[75\]. Line 2 performs one Sinkhorn iteration by updating $\boldsymbol u$ and then $\boldsymbol v$. We then form the current coupling from the updated scaling vectors. Line 2 centers $\log\boldsymbol v$ by subtracting its mean to prevent the overall scale from drifting. The row update in line 2 compensates for this rescaling through $\boldsymbol u$, leaving the coupling unchanged. Line 2 then normalizes each column of $\operatorname{diag}(\boldsymbol u)\boldsymbol K_\lambda$ to sum to $1/m$, giving the current coupling $\boldsymbol\pi_s$.

#### Marginal correction.

After one or a few Sinkhorn iterations, the current matrix $\boldsymbol\pi_s$ may not satisfy both marginal constraints: each row update can alter the column sums, and vice versa. Line 2 fixes the column sums at $1/m$, but the row sums may still differ from $\boldsymbol P^{\rm blk}$. We therefore apply a correction $\mathcal R$ to restore both marginals before sampling from it.

The correction first removes excess mass, then fills the remaining deficits \[2\]. Write $\boldsymbol X=\boldsymbol\pi_s$, $\boldsymbol a=\boldsymbol P^{\rm blk}$ and $\boldsymbol b=\boldsymbol u_m$ for simplicity. We scale down each row whose sum exceeds its target $a_i$, leaving the other rows unchanged: $$X'_{ij}=x_iX_{ij},
\qquad
x_i=\min\left\{\frac{a_i}{\sum_jX_{ij}},1\right\}.$$ We then do the same for columns whose sums exceed $b_j$: $$X''_{ij}=y_jX'_{ij},
\qquad
y_j=\min\left\{\frac{b_j}{\sum_iX'_{ij}},1\right\}.$$ If a denominator is zero, set the corresponding scaling factor $x_i$ or $y_j$ to one. Multiplying row $i$ by $x_i$ makes its sum at most $a_i$. Then multiplying column $j$ by $y_j$ makes its sum at most $b_j$ without increasing any row sum.

To fill the missing mass, define the row and column deficits $\boldsymbol e_a=\boldsymbol a-\boldsymbol X''\1$ and $\boldsymbol e_b=\boldsymbol b-(\boldsymbol X'')^\top\1$. These vectors are nonnegative and have the same total mass $\delta=\1^\top\boldsymbol e_a=\1^\top\boldsymbol e_b$. If $\delta=0$, both marginals are already correct. If $\delta>0$, adding $\boldsymbol e_a\boldsymbol e_b^\top/\delta$ fills both deficits exactly, giving $$\begin{equation}
    \mathcal R(\boldsymbol X)=
    \begin{cases}
        \boldsymbol X''+\boldsymbol e_a\boldsymbol e_b^\top/\delta,
        &\delta>0,\\
        \boldsymbol X'',&\delta=0.
    \end{cases}
\end{equation}$$ Thus $\mathcal R(\boldsymbol X)$ is nonnegative and satisfies $\mathcal R(\boldsymbol{X})\1=\boldsymbol{a}$ and $\mathcal R(\boldsymbol{X})^\top\1=\boldsymbol{b}$. The correction is small whenever the original marginal errors are small, due to the bound $\|\mathcal R(\boldsymbol X)-\boldsymbol X\|_1 \leq 2\bigl( \|\boldsymbol X\1-\boldsymbol a\|_1+ \|\boldsymbol X^\top\1-\boldsymbol b\|_1 \bigr)$ from Altschuler et al. \[2\]. Although this bound controls the correction through the marginal residuals, it does not by itself imply convergence to the OT optimum. We use the corrected coupling $\widetilde{\boldsymbol\pi}_s=\mathcal R(\boldsymbol\pi_s)$ both to evaluate entropy loss and to sample tokens through (4).

#### Stopping criterion and regularization update.

We use the achieved entropy-loss fraction to decide whether to stop or update $\lambda$. Line 2 computes the corrected coupling’s entropy-loss fraction, $$\begin{equation}
 \widehat\beta_s=
 \frac{D_{\mathrm{KL}}\!\left(\widetilde{\boldsymbol\pi}_s\middle\|\boldsymbol P^{\mathrm{blk}}\otimes\boldsymbol u_m\right)}
 {H(\boldsymbol P)}.
\end{equation}$$ If $|\widehat\beta_s-\beta|\leq\varepsilon_I$ or the maximum number of iterations is reached, the algorithm returns the corrected coupling. The achieved entropy-loss fraction and whether the tolerance was met can also be reported.

Otherwise, line 2 updates $\lambda$ on the logarithmic scale. Before clipping to the permitted interval, the update is $\log\lambda_{\rm new}=\log\lambda+a\log\{\max(\widehat\beta_s,\delta_{\rm num})/\beta\}$, where $\delta_{\rm num}>0$ prevents taking the logarithm of zero. Thus $\lambda$ increases when the achieved fraction exceeds the target and decreases when it falls below the target. The step size $a=1/2$ moderates this adjustment. Line 2 then rescales $\log\boldsymbol v$ so that $\lambda_{\rm new}\log\boldsymbol v_{\rm new}=\lambda_{\rm old}\log\boldsymbol v_{\rm old}$, which preserves the column adjustment $\lambda\log\boldsymbol v$ when $\lambda$ changes and provides a warm start for the next Sinkhorn iteration.

The returned coupling retains a fraction $1-\widehat\beta_s$ of NTP entropy on average. Stopping within tolerance allows $\widehat\beta_s$ to exceed $\beta$ by at most $\varepsilon_I$. Stopping at the iteration limit provides no such guarantee. Marginal correction alone does not enforce the entropy budget.

#### Batching and computational cost.

In practice, we can process several available NTP distributions in parallel by stacking their cost tables and scaling vectors. Each problem uses its own $\lambda$, target and stopping criterion. This accelerates the OT computations, while autoregressive generation still requires sequential model evaluations. Note that each Sinkhorn iteration and marginal correction costs $O(Bm)$. Including the aggregation of token probabilities into blocks, the total cost per position is $O(|\mathcal A|+N_{\rm it}Bm)$, where $\mathcal A$ is the active vocabulary and $N_{\rm it}$ is the maximum number of iterations.

## C.2 Convergence and accuracy of entropy calibration

Meeting the target entropy-loss fraction $\beta$ requires choosing a suitable regularization parameter $\lambda$. Here $\beta>0$ denotes the target after the cap in line 2. To understand how the algorithm finds this value, we first describe the entropy-loss fraction of the exact OT solution as a function of $\lambda$. For $H(\boldsymbol P)>0$, we write $\theta=\log\lambda$ and define $$\beta_{\rm eff}(\theta)
=\frac{D_{\mathrm{KL}}\!\left(\boldsymbol\pi_{e^\theta}\middle\|\boldsymbol P^{\rm blk}\otimes\boldsymbol u_m\right)}{H(\boldsymbol P)}.$$ The calibration problem is therefore to find $\theta^\star$ such that $\beta_{\rm eff}(\theta^\star)=\beta$. The achieved entropy-loss fraction $\widehat\beta_s$ in (23) approximates $\beta_{\rm eff}(\theta_s)$. We analyze convergence in terms of the OT approximation error and the numerical lower bound used in the update. With $\theta_s=\log\lambda_s$, line 2 of Algorithm 2 becomes $$\begin{equation}
 \theta_{s+1}=\operatorname{proj}_{\Theta}\left\{\theta_s+a\log\left(\frac{\max\{\widehat\beta_s,\delta_{\rm num}\}}{\beta}\right)\right\}
 \quad\text{with} \quad \Theta=[\log\lambda_{\min},\log\lambda_{\max}].
\end{equation}$$

#### Entropy loss decreases with increased regularization.

Increasing $\lambda$ cannot increase the entropy loss of the exact OT solution. This explains why the algorithm increases $\lambda$ when the achieved fraction exceeds the target (that is, when $\widehat\beta_s>\beta$).

For the OT problem in (21), the divergence $D_{\mathrm{KL}}\!\left(\boldsymbol\pi_\lambda\middle\|\boldsymbol P^{\rm blk}\otimes\boldsymbol u_m\right)$ is nonincreasing in $\lambda>0$. Moreover, if $0<\lambda_1<\lambda_2$ and $\boldsymbol\pi_{\lambda_1}\neq\boldsymbol\pi_{\lambda_2}$, then $D_{\mathrm{KL}}\!\left(\boldsymbol\pi_{\lambda_1}\middle\|\boldsymbol P^{\rm blk}\otimes\boldsymbol u_m\right) > D_{\mathrm{KL}}\!\left(\boldsymbol\pi_{\lambda_2}\middle\|\boldsymbol P^{\rm blk}\otimes\boldsymbol u_m\right)$.

*Proof of Theorem 4.* See Appendix G.5. ◻

#### Convergence rate.

To reach the target $\beta$, each adjustment of $\lambda$ must bring $\beta_{\rm eff}(\theta)$ closer to $\beta$. We quantify this change by $\nu(\theta):=-\,\mathrm d\log\beta_{\rm eff}(\theta)/\,\mathrm d\theta$, where $\theta=\log\lambda$. Thus $\nu(\theta)$ measures the relative decrease in the entropy-loss fraction per relative increase in $\lambda$. For example, $\nu\approx2$ means that a small $1\%$ increase in $\lambda$ reduces the entropy-loss fraction by about $2\%$. The following assumption bounds this sensitivity and relates the step size $a$ to these bounds to ensure convergence.

The exact entropy-loss fraction $\beta_{\rm eff}(\theta)$ is positive and continuously differentiable on a closed interval $\Theta$ containing the initial iterate $\theta_0$ and a solution $\theta^\star$ of $\beta_{\rm eff}(\theta^\star)=\beta$. Its relative sensitivity $\nu(\theta)$ and the step size $a>0$ satisfy $$\begin{equation*}
 0<\underline\nu\leq\nu(\theta)\leq\overline\nu<\infty\quad(\theta\in\Theta),
 \qquad
 q:=\max\{|1-a\underline\nu|,|1-a\overline\nu|\}<1.
\end{equation*}$$

The sensitivity conditions in Theorem 1 hold for sufficiently large $\theta$. Indeed, the divergence expansion in (17) of 1 gives $$\beta_{\rm eff}(\theta)
    =\frac{\sigma_c^2}{2H(\boldsymbol P)}e^{-2\theta}
    \{1+O(e^{-\theta})\},$$ where $\sigma_c^2 > 0$ is the weighted second moment of the centered cost defined in (14). The corresponding derivative expansion gives $\nu(\theta)=2+O(e^{-\theta})$, so $\nu(\theta)$ stays close to $2$ on a sufficiently large-$\theta$ interval. We can therefore choose a proper step size $a$ for which $q<1$.

The expansion in Theorem 7 gives $\beta_{\rm eff}(\log\lambda)\approx C/\lambda^2$, where $C=\sigma_c^2/\{2H(\boldsymbol P)\}$. With an exact OT solution, $\widehat\beta_s=\beta_{\rm eff}(\log\lambda_s)
    \approx C/\lambda_s^2$ for large $\lambda_s$. Ignoring the numerical lower bound and clipping, choosing $a=1/2$ gives $$\lambda_{s+1}
    =\lambda_s\sqrt{\frac{\widehat\beta_s}{\beta}}
    \approx\lambda_s\sqrt{\frac{C/\lambda_s^2}{\beta}}
    =\sqrt{\frac{C}{\beta}}.$$ Thus $\beta_{\rm eff}(\log\lambda_{s+1})
    \approx C/\lambda_{s+1}^2=\beta$. It implies that one update approximately reaches the target $\beta$ when both parameters $\lambda_s, \lambda_{s+1}$ lie in the large-$\lambda$ regime.

Let $e_s=\log\max\{\widehat\beta_s,\delta_{\rm num}\}
-\log\beta_{\rm eff}(\theta_s)$ denote the error in the logarithmic entropy-loss fraction. Under Theorem 1, the iterates in (24) satisfy $$\begin{equation*}
 |\theta_s-\theta^\star|
 \leq q^s|\theta_0-\theta^\star|+a\sum_{j=0}^{s-1}q^{s-1-j}|e_j|.
\end{equation*}$$

Theorem 3 shows how the errors $e_s$ affect the convergence of $\theta_s$ to $\theta^\star$. When $e_s\equiv0$, the iterates $\theta_s$ converge geometrically to $\theta^\star$ with contraction factor $q$. This occurs when each OT problem is solved exactly and its entropy-loss fraction $\widehat\beta_s$ is at least $\delta_{\rm num}$. If $|e_s|\leq\varepsilon$ for all $s$, the bound instead gives $\limsup_{s\to\infty}|\theta_s-\theta^\star|
\leq a\varepsilon/(1-q)$. If the errors decay geometrically as $|e_s|=O(r^s)$, where $0<r<1$, then $|\theta_s-\theta^\star|=O(\max\{q,r\}^s)$ for $r\neq q$ and $O(sq^{s-1})$ for $r=q$.

*Proof of Theorem 3.* See Appendix G.5. ◻

## C.3 Marginal preservation and entropy loss

Fix an NTP distribution $\boldsymbol P$, a partition $g$ with block distribution $\boldsymbol P^{\rm blk}$, and a coupling $\boldsymbol\pi^\star\in\Pi(\boldsymbol P^{\rm blk},\boldsymbol u_m)$. Let $J\sim\operatorname{Unif}([m])$, set $r(b\mid j)=m\pi^\star(b,j)$, and define $\boldsymbol Q(\cdot\mid j)$ by (4). The result applies to both optimal and corrected numerical couplings. Let $W_{\mathrm{next}}\mid J=j\sim\boldsymbol Q(\cdot\mid j)$ and let $B_{\mathrm{next}}=g(W_{\mathrm{next}})$ denote its block. Write $\pi^{\rm tok}(w,j)=Q(w\mid j)/m$ for the induced token–column joint law. Then $$\begin{align*}
 \frac1m\sum_{j=1}^m Q(w\mid j)&=P_w,\\
 I_{\pi^{\rm tok}}(W_{\mathrm{next}};J)=I_{\boldsymbol\pi^\star}(B_{\mathrm{next}};J)&=D_{\mathrm{KL}}\!\left(\boldsymbol\pi^\star\middle\|\boldsymbol P^{\rm blk}\otimes\boldsymbol u_m\right)\\
 &=H(\boldsymbol{P})-\mathbb E_JH\{\boldsymbol{Q}(\cdot\mid J)\}\leq\min\{H(\boldsymbol P^{\rm blk}),\log m\}.
\end{align*}$$

*Proof of Theorem 4.* See Appendix G.5. ◻

Theorem 4 establishes unbiasedness at a single position. To extend this guarantee to the entire response, we use repeated-context masking: watermark only the first occurrence of each context window and sample directly from the original NTP distribution when the window repeats. Under Theorem 2, sequence-level unbiasedness then follows by the context-history argument of Hu et al. \[36\], applied to our single-position guarantee.

# D Watermark detection: calibration and power

## D.1 Computing detection thresholds

For the unweighted score $S_n=\sum_{t=1}^nY_t$ defined in Section 3.2, larger values provide stronger evidence of watermarking. Unless otherwise stated, the experiments use the random-key Monte Carlo calibration described below at nominal false positive rate $\alpha$. We first give the Gamma threshold as a theoretical reference under Theorem 2.

Over the random key, distinct context windows generate independent random draws, while repeated context windows reuse the same values. At each context, the variables $Z_{bj}$ used to construct the cost table are independent standard Gumbel variables. The partition, cost table and selected column use mutually independent randomness, and the column is uniform over $[m]$.

#### Deduplication and Gamma critical values.

We retain only the first occurrence of each (context window, block) pair within a response. The context window determines the cost table and selected column, while the block identifies the row. This rule prevents reuse of the same table entry while allowing different blocks at the same context to contribute.

For unwatermarked text independent of the key, this yields independent scores under Theorem 2. Conditional on the text, partitions and selected columns, deduplication selects distinct entries without inspecting their values. The retained Gumbel values are therefore i.i.d. standard Gumbel, and the transformed scores are i.i.d. $\operatorname{Exp}(1)$.

Conditional on the retained count $n\geq1$, their sum $S_n$ follows $\operatorname{Gamma}(n,1)$, with shape $n$ and scale one. We declare a watermark when $S_n$ exceeds its $(1-\alpha)$ quantile, $F^{-1}_{\operatorname{Gamma}(n,1)}(1-\alpha)$, giving a false positive rate of $\alpha$ under these conditions. Responses with no retained positions receive no detection. The independence argument applies to unwatermarked text. It does not assert independence of scores in watermarked text.

#### Monte Carlo calibration with random keys.

We calibrate the statistic by resampling keys while keeping the observed text fixed, following the randomization approach of Kuditipudi et al. et al. \[44, 68\]. Let $x$ denote the text and $\texttt{Key}_0$ the tested key. Draw $M$ independent keys $\texttt{Key}_1,\ldots,\texttt{Key}_M$ from the same key distribution. For each key, reconstruct the partition, cost table and selected columns, apply the same detection rule, and compute $S_b=S(x,\texttt{Key}_b)$. In particular, (context window, block) deduplication is recomputed for each key, so the retained count may vary. The Monte Carlo upper-tail $p$-value is $$\widehat p=\frac{1+\sum_{b=1}^{M}\mathbf 1\{S_b\geq S_0\}}{M+1}.$$ We reject when $\widehat p\leq\alpha$. Equivalently, let $S_{(1)}\leq\cdots\leq S_{(M)}$ be the ordered simulated statistics and $q=\lfloor\alpha(M+1)\rfloor$. If $q\geq1$, the critical value is $S_{(M-q+1)}$, and rejection requires $S_0>S_{(M-q+1)}$. If $q=0$, the simulation count is too small to reject at level $\alpha$. This order-statistic rule accounts for finite simulation size rather than using an interpolated empirical quantile. If the unwatermarked text is independent of $\texttt{Key}_0$, and $\texttt{Key}_0,\ldots,\texttt{Key}_M$ are i.i.d., then conditional on $x$ the statistics are exchangeable. The rank of $S_0$ among them gives $\mathbb{P}(\widehat p\leq\alpha\mid x)\leq\alpha$, with ties treated conservatively. Thus the probability of no false detection is at least $1-\alpha$ for finite $M$. This guarantee averages over the tested and simulated keys. It does not assert the same error rate for every fixed key.

Unlike Gamma calibration, this argument does not require independent scores across positions or ideal independent PRF outputs. It requires only the stated key sampling and the same fixed statistic for every key. It also applies without deduplication, provided that repeated entries are retained in both the observed and simulated statistics. The simulation must reproduce the full detection procedure rather than replace its scores by independent exponential draws. We choose the detection rule and $M$ before examining the test result.

## D.2 The power–diversity trade-off

#### Hypothesis testing formulation.

Let $H_0$ denote unwatermarked generation and $H_1$ denote watermarked generation. Consider $n$ token–pseudorandom pairs $(W_t,\Xi_t)$, with the prompt held fixed. Let $\mathcal F_{t-1}=\sigma(W_{1:t-1},\Xi_{1:t-1})$ be the $\sigma$-field representing the history before position $t$. A random variable is $\mathcal F_{t-1}$-measurable if its value is determined by this history. Let $\boldsymbol P_t$ be the corresponding $\mathcal F_{t-1}$-measurable NTP distribution and $\mu$ the pseudorandomness law.

For every $t=1,\ldots,n$, the conditional laws satisfy $$\begin{aligned}
H_0:\quad \mathcal L_0(W_t,\Xi_t\mid\mathcal F_{t-1})
&=\boldsymbol P_t\otimes\mu,\\
H_1:\quad \mathcal L_1(W_t,\Xi_t\mid\mathcal F_{t-1})
&=\pi_t,\qquad \pi_t\in\Pi(\boldsymbol P_t,\mu),
\end{aligned}$$ where $\mathcal L_j(\,\cdot\mid\mathcal F_{t-1})$ denotes the conditional probability distribution under $H_j$, and $\pi_t$ is an $\mathcal F_{t-1}$-measurable coupling. Both hypotheses use the same NTP rule at any given history. Write $P_j^{(n)}$ for the resulting joint law of the $n$ pairs under $H_j$.

Under $H_0$, each token is conditionally independent of its associated pseudorandomness. Under $H_1$, watermarking couples them while preserving both conditional marginals. The coupling $\pi_t$ can be obtained from our block construction through (4). This model allows the NTP distribution to depend on earlier tokens, but requires fresh pseudorandomness at each position. Removing repeated scores alone does not guarantee this condition for watermarked text.

A possibly randomized test $\varphi$ taking values in $[0,1]$ has level $\alpha$ if $\mathbb E_{P_0^{(n)}}\varphi\leq\alpha$. Its power is $\mathbb E_{P_1^{(n)}}\varphi$. The optimal level-$\alpha$ power, attainable by a detector that knows both joint laws, is $$\operatorname{Power}_\alpha(P_0^{(n)},P_1^{(n)})
:=\sup_{\varphi:\,\mathbb E_{P_0^{(n)}}\varphi\leq\alpha}\mathbb E_{P_1^{(n)}}\varphi.$$

Define the total expected NTP entropy by $\mathcal H_n=\sum_{t=1}^n\mathbb E_1 H(\boldsymbol P_t)>0$ and the total expected entropy loss by $\mathcal I_n=\sum_{t=1}^n\mathbb E_1[D_{\rm KL}(\pi_t\Vert\boldsymbol P_t\otimes\mu)]<\infty$, where $\mathbb E_1$ averages over histories under $H_1$. The total average retained entropy is therefore $\mathcal H_n-\mathcal I_n$.

Under Theorem 1, $$\begin{equation}
\operatorname{Power}_\alpha(P_0^{(n)},P_1^{(n)})
\leq\min\left\{1,\alpha+\sqrt{\mathcal I_n/2}\right\}.
\end{equation}$$ In particular, zero entropy loss limits power to $\alpha$, while power at least $\alpha+\varepsilon$ requires $\mathcal I_n\geq2\varepsilon^2$.

*Proof of Theorem 5.* See Appendix G.6. ◻

This bound applies to every detector in the model. It need not be tight. The Gaussian setting below gives an explicit expression for the optimal power.

#### An explicit relation in a local Gaussian model.

When many positions each contribute a weak watermark signal, the log-likelihood ratio may have a Gaussian limit. We state the required limit as an additional assumption following the local asymptotic normality framework \[82\].

Consider a sequence of experiments satisfying Theorem 1, allowing $\pi_t$, $\boldsymbol P_t$ and $\mu$ to depend on $n$. Assume $\max_{t\leq n}\mathbb E_1[D_{\rm KL}(\pi_t\Vert\boldsymbol P_t\otimes\mu)]\to0$ and $\mathcal I_n\to \mathcal I_\infty\in(0,\infty)$. For $L_n=\log\{\,\mathrm dP_1^{(n)}/\,\mathrm dP_0^{(n)}\}$, assume $$L_n\Rightarrow N(-\mathcal I_\infty,2\mathcal I_\infty)\quad\text{under }H_0,
\qquad
L_n\Rightarrow N(\mathcal I_\infty,2\mathcal I_\infty)\quad\text{under }H_1.$$

Under Theorem 3, the optimal level-$\alpha$ power satisfies $$\operatorname{Power}_\alpha(P_0^{(n)},P_1^{(n)})
=\Phi\!\left(\sqrt{2\mathcal I_n}-z_{1-\alpha}\right)+o(1).$$ If $D_{\rm KL}(\pi_t\Vert\boldsymbol P_t\otimes\mu)=\beta H(\boldsymbol P_t)$ at every position almost surely under $H_1$, then $\mathcal I_n=\beta\mathcal H_n$, giving $$\operatorname{Power}_\alpha(P_0^{(n)},P_1^{(n)})
=\Phi\!\left(\sqrt{2\beta\mathcal H_n}-z_{1-\alpha}\right)+o(1).$$ Here $\Phi$ is the standard normal distribution function, $z_{1-\alpha}=\Phi^{-1}(1-\alpha)$, and $\beta$ may depend on $n$.

*Proof of Theorem 5.* See Appendix G.6. ◻

## D.3 Weighted detection for textGrain

#### Scores and null calibration.

We apply the same (context window, block) deduplication as in Appendix D.1, and index the retained positions by $t=1,\ldots,n$. Following Section 3, write $G_{t,b,j}=(Z_{t,b,j}-\gamma)/(\pi/\sqrt6)$ for the standardized Gumbel entries, so $c_t(b,j)=-G_{t,b,j}$. At the observed block $B_t=g_t(W_t)$ and selected column $J_t$, the detector uses $Y_t=-\log\{1-F_G(Z_{t,B_t,J_t})\}$.

Under $H_0$ in Theorem 1 and Theorem 2, the retained scores satisfy $Y_t\overset{\rm iid}{\sim}\operatorname{Exp}(1)$. We consider the weighted detection statistic $\sum_t\omega_tY_t$, where the weights are nonnegative, not all zero, and chosen without using the Gumbel scores. One can calibrate this statistic either by a Gamma approximation or by Monte Carlo simulation. For fixed weights, matching its expectation and variance gives a Gamma approximation with shape $k_\omega=(\sum_t\omega_t)^2/\sum_t\omega_t^2$ and scale $\theta_\omega=\sum_t\omega_t^2/\sum_t\omega_t$ \[73\], which is exact for equal weights. Alternatively, random-key Monte Carlo calibration directly estimates the null distribution, as described in Appendix D.1. Our experiments use the latter.

#### Mean shifts and detection power.

Let $\mathcal F_{t-1}$ contain the information available before observing score $Y_t$, and require $\omega_t$ to be determined by this information. Write $\mu_0$ and $\sigma_0^2>0$ for the common null conditional mean and variance, and define $$Z_n(Y;\boldsymbol\omega)=\frac{\sum_t\omega_t(Y_t-\mu_0)}{s_{0,n}},
 \qquad s_{0,n}^2=\sigma_0^2\sum_t\omega_t^2.$$ For the exponential scores above, $\mu_0=\sigma_0^2=1$. Under $H_1$, let $d_t=\mathbb E_1(Y_t\mid\mathcal F_{t-1})-\mu_0$ be the mean shift at position $t$. The standardized mean shift and accumulated conditional variance are $$\Delta_n(\boldsymbol\omega)=\frac{\sum_t\omega_td_t}{s_{0,n}},
 \qquad
 V_{1,n}=\sum_t\omega_t^2\operatorname{Var}_1(Y_t\mid\mathcal F_{t-1}).$$

The weights $\omega_t$ are $\mathcal F_{t-1}$-measurable, and under $H_0$, $\mathbb E_0(Y_t\mid\mathcal F_{t-1})=\mu_0$ and $\operatorname{Var}_0(Y_t\mid\mathcal F_{t-1})=\sigma_0^2\in(0,\infty)$. Under each $H_h$, $h\in\{0,1\}$, there is a deterministic sequence $a_{h,n}>0$ such that $s_{0,n}^2/a_{h,n}^2\to1$ in probability. Define $X_{h,t}=\omega_t\{Y_t-\mathbb E_h(Y_t\mid\mathcal F_{t-1})\}$. For every $\epsilon>0$, assume $$\frac{1}{a_{h,n}^2}\sum_t\mathbb E_h\left[X_{h,t}^2\1\{|X_{h,t}|>\epsilon a_{h,n}\}\mid\mathcal F_{t-1}\right]\to0
 \quad\text{in probability under }H_h.$$

Under Theorem 4, suppose $\Delta_n(\boldsymbol\omega)\to\delta\in\mathbb R$ and $V_{1,n}/s_{0,n}^2\to\tau^2>0$ in probability under $H_1$. Then $$Z_n(Y;\boldsymbol\omega)\Rightarrow N(0,1)\quad\text{under }H_0,
 \qquad
 Z_n(Y;\boldsymbol\omega)\Rightarrow N(\delta,\tau^2)\quad\text{under }H_1.$$ The upper-tail test with threshold $z_{1-\alpha}$ has asymptotic level $\alpha$ and power $\Phi\{(\delta-z_{1-\alpha})/\tau\}$. For fixed nonnegative shifts $(d_t)$, not all zero, $\Delta_n$ is maximized by $\omega_t\propto d_t$.

*Proof of Theorem 6.* See Appendix G.6. ◻

#### Why weight by entropy?

With fresh independent Gumbel vectors at each position, the following result bounds the mean shift from below by a quantity proportional to the NTP entropy. We use standardized Gumbel scores, with $\mathcal F_{t-1}$ containing the preceding generation history and current partition.

At position $t$, let $\Xi_t=\boldsymbol Z_t\sim\mu=\operatorname{Gumbel}(0,1)^{\otimes B}$ be independent of $\mathcal F_{t-1}$, and set $G_{t,b}=(Z_{t,b}-\gamma)/(\pi/\sqrt6)$. Conditional on that history and the partition, suppose $$\pi_t\in\operatorname*{arg\,max}_{\pi\in\Pi(\boldsymbol P_t^{\rm blk},\mu)}
 \left\{\mathbb E_\pi[G_{t,B_t}]: I_\pi(B_t;\Xi_t)\leq\beta H(\boldsymbol P_t)\right\},
 \qquad B_t=g_t(W_t),$$ for $0\leq\beta\leq1$, with the budget attained. For nonnegative weights determined before observing the current score, with $\sum_t\omega_t^2>0$, the standardized mean shift for the Gumbel scores satisfies $$\Delta_n(\boldsymbol\omega)
 :=\frac{\sum_t\omega_t\mathbb E_1(G_{t,B_t}\mid\mathcal F_{t-1})}{\sqrt{\sum_t\omega_t^2}}
 \geq\frac{\sqrt6}{\pi}\,\beta\,
 \frac{\sum_t\omega_tH(\boldsymbol P_t)}{\sqrt{\sum_t\omega_t^2}}.$$ When $\sum_tH(\boldsymbol P_t)^2>0$, weights $\omega_t\propto H(\boldsymbol P_t)$ maximize this lower bound.

*Proof of Theorem 6.* See Appendix G.6. ◻

This bound concerns population Gumbel scores. Extending it to finite tables, the exponential transform $Y_t$, proxy entropy weights or selection by deduplication requires further analysis. Empirically, the 300-token comparison in Section 5.2 shows that proxy-entropy weighting improves detection power over the unweighted sum most clearly at smaller $\beta$ (Figure 9).

Li et al. \[48\] design detection rules that optimize worst-case asymptotic detection efficiency over a specified class of NTP distributions, with the worst case attained at a least-favorable distribution. Li et al. \[50\] establish optimal detection boundaries under human edits and study least-favorable detection efficiency. Practical generation settings need not resemble these worst-case regimes. We therefore use the unweighted statistic for its simple computation and strong empirical performance.

# E Speculative sampling with a shared key

textGrain can be combined with speculative sampling to accelerate LLM inference by applying Algorithm 2 to both the draft and target distributions using a shared secret key. By the distribution-preserving property of speculative sampling, this construction preserves the average retained entropy and unbiasedness of direct watermarked target generation, as shown in Appendix E.2.

## E.1 Generation and detection with speculative sampling

Algorithm 3 describes one round of generation, with $i$ indexing positions within that round. Let $\boldsymbol P_i^{\rm d}$ and $\boldsymbol P_i^{\rm t}$ denote the original draft and target NTP distributions at position $i$ within the round, and let $\boldsymbol Q_i^{\rm d}$ and $\boldsymbol Q_i^{\rm t}$ denote their watermarked distributions obtained from Algorithm 2. The models share a secret key and use the same keyed inputs at a given context, but their different NTP distributions and watermark configurations can produce different token probabilities. Verification uses these watermarked probabilities to preserve the target’s watermarked output distribution.

Previously generated tokens, draft and target models, shared key, and draft length $K$. Compute $\boldsymbol P_i^{\rm d}$ given the previously generated tokens and $x_{1:i-1}$. Apply Algorithm 2 to $\boldsymbol P_i^{\rm d}$ to obtain $\boldsymbol Q_i^{\rm d}$, then sample $x_i\sim\boldsymbol Q_i^{\rm d}$. Compute $\boldsymbol P_1^{\rm t},\ldots,\boldsymbol P_{K+1}^{\rm t}$ in parallel with one target-model evaluation. Apply Algorithm 2 in parallel to $\boldsymbol P_1^{\rm t},\ldots,\boldsymbol P_{K+1}^{\rm t}$, obtaining $\boldsymbol Q_1^{\rm t},\ldots,\boldsymbol Q_{K+1}^{\rm t}$. Compute $Q_i^{\rm t}(x_i)/Q_i^{\rm d}(x_i)$ for all $i=1,\ldots,K$ in parallel. Set $r_0=1$ and compute $r_1,\ldots,r_K$ sequentially using (28). Compute $h_1,\ldots,h_K$ in parallel using (29). Draw independent $U_1,\ldots,U_K\sim\operatorname{Unif}(0,1)$ and evaluate all comparisons $U_i\leq h_i$ in parallel. Set $L_{\rm keep}=\max\bigl(\{0\}\cup\{i:U_i\leq h_i\}\bigr)$. Sample $W_{\rm extra}\sim\boldsymbol R_{L_{\rm keep}}$ using (30). Sample $W_{\rm extra}\sim\boldsymbol Q_{K+1}^{\rm t}$. Append $(x_1,\ldots,x_{L_{\rm keep}},W_{\rm extra})$ to the previously generated tokens.

#### Drafting and target evaluation.

At the start of each round, the draft model proposes $K$ tokens sequentially from its watermarked distributions (lines 3–3). Since the draft model is small, this process is generally very fast. Then, once the draft tokens $x_{1:K}$ are given, the target model computes the NTP distributions at these positions and the following position in a single model evaluation (line 3), then solves their OT problems in a batch to obtain the watermarked target distributions (line 3).

#### Block verification.

Block verification evaluates the draft tokens jointly to determine how many consecutive draft tokens to retain \[78\]. It retains at least as many draft tokens on average as standard token-by-token verification. An equivalent algorithm, accelerated speculative sampling, was independently developed by Hu and Huang \[34\]. Here we adopt the block verification formulation for its simplicity.

For each $i$, let $r_i$ denote the probability of retaining the first $i$ draft tokens $x_{1:i}$. These retention probabilities are computed sequentially from $r_0=1$ (line 3), using the target-to-draft probability ratios computed in parallel in line 3: $$\begin{equation}
    r_i=\min\left\{r_{i-1}\frac{Q_i^{\rm t}(x_i)}{Q_i^{\rm d}(x_i)},1\right\},\qquad i=1,\ldots,K.
\end{equation}$$

To sample the number of draft tokens to retain, denoted by $L_{\rm keep}$, block verification uses a threshold $h_i$ at each position $i$. They are chosen so that selecting the largest passing index yields the retention probabilities $r_i$ above, that is, $\mathbb{P}(L_{\rm keep}\geq i\mid x_{1:i})=r_i$. Line 3 computes them in parallel: $$\begin{equation}
    z_i=\sum_{w\in\mathcal V}[r_iQ_{i+1}^{\rm t}(w)-Q_{i+1}^{\rm d}(w)]_+,\qquad
    h_i=\frac{z_i}{z_i+1-r_i},\quad 1\leq i<K,\qquad h_K=r_K,
\end{equation}$$ where $[a]_+=\max(a,0)$, and $h_i=1$ when both its numerator and denominator are zero. Line 3 draws independent $U_i\sim\operatorname{Unif}(0,1)$ and checks $U_i\leq h_i$ in parallel. Line 3 sets $L_{\rm keep}$ to the largest index that passes, or zero if none passes. All tokens $x_{1:L_{\rm keep}}$ are retained, even if a comparison at some index $i<L_{\rm keep}$ fails. After retaining these tokens, the algorithm samples one additional token as follows.

#### Correction and bonus tokens.

If $L_{\rm keep}<K$, line 3 samples a correction token at position $L_{\rm keep}+1$. Its distribution compensates for the probability mass not supplied by accepted draft tokens. Specifically, the correction token equals $w$ with probability $$\begin{equation}
    R_{L_{\rm keep}}(w)=
    \frac{[r_{L_{\rm keep}}Q_{L_{\rm keep}+1}^{\rm t}(w)-Q_{L_{\rm keep}+1}^{\rm d}(w)]_+}
    {\sum_{v\in\mathcal V}[r_{L_{\rm keep}}Q_{L_{\rm keep}+1}^{\rm t}(v)-Q_{L_{\rm keep}+1}^{\rm d}(v)]_+}.
\end{equation}$$ In this case, a token $w$ can be sampled as a correction only when $r_{L_{\rm keep}}Q_{L_{\rm keep}+1}^{\rm t}(w)>Q_{L_{\rm keep}+1}^{\rm d}(w)$. The larger this difference, the more likely $w$ is to be sampled as the correction token. The denominator makes these probabilities sum to one. This correction, together with the accepted draft tokens, recovers the watermarked target distribution.

If all $K$ draft tokens are retained, no correction is needed. Line 3 instead samples a bonus token from the already computed $\boldsymbol Q_{K+1}^{\rm t}$. Line 3 appends the retained draft tokens and the additional token to the previously generated tokens, and generation continues with the next round.

#### Detection.

We require the draft and target models to use the same block count $B$ and column count $m$. With a shared key and the same keyed construction, the detector reconstructs the partition, cost table and selected column without knowing whether a token was an accepted draft token, a correction token or a bonus token. Detection therefore follows the same procedure as for direct watermarked target generation, described in Section 3.2. Since (31) preserves the output distribution for each pseudorandom realization, the same detector and threshold have the same detection power. Figure 5 reports detection and diversity for speculative and direct autoregressive generation.

## E.2 Preservation of unbiasedness and sampling entropy

Let $\Xi_t^{\rm d}$ and $\Xi_t^{\rm t}$ denote the keyed pseudorandomness used by the draft and target models at position $t$, respectively. We assume that the pairs are independent across positions: $(\Xi_t^{\rm d},\Xi_t^{\rm t})\perp(\Xi_{1:t-1}^{\rm d},\Xi_{1:t-1}^{\rm t})$ for $t\geq2$.

In each round, verification uses fresh independent uniforms $U_{1:K}\sim\operatorname{Unif}(0,1)^{\otimes K}$, with $U_{1:K}\perp(\Xi_{1:\infty}^{\rm d},\Xi_{1:\infty}^{\rm t},x_{1:K})$. Token sampling in lines 3, 3 and 3 also uses fresh randomness independent of the keyed pseudorandomness and the verification uniforms above.

This assumption excludes reusing keyed randomness at repeated contexts.

Under Theorem 5, for every $n\geq1$, repeated application of Algorithm 3 preserves the watermarked target sequence distribution: $$\begin{equation}

    \mathbb{P}_{\rm SD}(W_{1:n}=w_{1:n}\mid\Xi_{1:n}^{\rm d}=\xi_{1:n}^{\rm d},\Xi_{1:n}^{\rm t}=\xi_{1:n}^{\rm t})
    =\prod_{t=1}^n Q_t^{\rm t}(w_t\mid w_{<t},\xi_t^{\rm t}).
\end{equation}$$ Here SD denotes speculative sampling, and $w_{<t}$ denotes the tokens generated before $w_t$.

*Proof of Theorem 7.* See Appendix G.7. ◻

Under Theorem 5, suppose the watermarked target distribution is unbiased at each position: $\mathbb E_{\Xi_t^{\rm t}}Q_t^{\rm t}(w\mid w_{<t},\Xi_t^{\rm t})=P_t^{\rm t}(w\mid w_{<t})$ for every $t$, $w_{<t}$ and $w$. Then repeated application of Algorithm 3 preserves the original target sequence distribution: $$\mathbb{P}_{\rm SD}(W_{1:n}=w_{1:n})
=\prod_{t=1}^nP_t^{\rm t}(w_t\mid w_{<t}).$$

*Proof of Theorem 2.* See Appendix G.7. ◻

The OT problems for computing the watermarked distributions need not be solved exactly, provided the resulting couplings have the prescribed marginals and sampling and verification use the same token probabilities. In fact, the draft model can use fewer solver iterations $N_{\rm it}$ to reduce the cost of computing its watermarked distribution, while the target model retains its chosen configuration.

Under Theorem 5, for any fixed pseudorandom values $(\xi_{1:t}^{\rm d}, \xi_{1:t}^{\rm t})$ and any preceding text $w_{<t}$ that can occur, $$\begin{align*}
H_{\rm SD}(W_t\mid W_{<t}=w_{<t},\Xi_{1:t}^{\rm d}=\xi_{1:t}^{\rm d},\Xi_{1:t}^{\rm t}=\xi_{1:t}^{\rm t})=H\{\boldsymbol Q_t^{\rm t}(\cdot\mid w_{<t},\xi_t^{\rm t})\},
\end{align*}$$ where $H(\boldsymbol q)=-\sum_{w\in\mathcal V}q_w\log q_w$ is the entropy of a token distribution $\boldsymbol q$.

Averaging over the pseudorandomness also preserves the average retained entropy of direct watermarked target generation: $$\mathbb E_{(\Xi_{1:t}^{\rm d},\Xi_{1:t}^{\rm t})\mid W_{<t}=w_{<t}}
H_{\rm SD}(W_t\mid W_{<t}=w_{<t},
\Xi_{1:t}^{\rm d},\Xi_{1:t}^{\rm t})
=
\mathbb E_{\Xi_t^{\rm t}}
H\{\boldsymbol Q_t^{\rm t}(\cdot\mid w_{<t},\Xi_t^{\rm t})\}.$$

*Proof of Theorem 3.* See Appendix G.7. ◻

The results above preserve the watermarked target distribution and its sampling entropy, but do not guarantee the same sampling efficiency as unwatermarked speculative sampling. SynthID-Text discusses this trade-off between detectability and sampling efficiency \[17\]. Hu and Huang \[35\] show that preserving the watermarked target distribution cannot, in general, also preserve the acceptance rate of unwatermarked speculative sampling. He et al. \[30\] use pseudorandom acceptance to preserve the original acceptance rate while achieving maximal watermark strength. This guarantee requires deterministic token selection given the pseudorandomness, so it does not directly extend to our setting with retained sampling randomness.

# F Additional experimental details

## F.1 Sampling and calibration

#### Generation and response selection.

The non-speculative experiment uses GPT-5.6 Sol \[64\] with temperature $1.0$, top-$p = 1.0$ and top-$k = 100$. The dataset comprises 1,000 distinct questions from the ELI5 validation split of `facebook/kilt_tasks` \[22, 66\]. For each configuration, every question is generated 20 times, each with a different seed. Each attempt records up to 400 generated tokens. Analysis uses the first 300 native model tokens of each eligible response, and shorter responses are excluded without replacement. Each watermark computes its pseudorandomness from a fixed key and a context of the three preceding native model tokens.

We evaluate three textGrain configurations, $(B, m, N_{\rm it}) = (32, 64, 5)$, $(32, 64, 20)$ and $(|\mathcal V|, 64, 20)$, where the last is the full-vocabulary configuration with one token per block. SynthID-Text and TextSeal serve as baselines, and unwatermarked generation serves as the diversity reference. To trace the detectability–diversity trade-off curve, each textGrain configuration is run at 39 values of $\beta$: $0.10$, $0.20$, every value from $0.30$ to $0.65$ in steps of $0.01$, and $0.625$. TextSeal uses $p_{\rm mix} \in \{0, 0.05, \dots, 0.50\}$, and SynthID-Text uses $L_{\mathrm{layer}} \in \{2, 4, 6, 10, 15, 20, 25, 30\}$.

#### Detector calibration.

Section 3.2 describes calibration with $M=10{,}000$ random keys and one score per (context, block) pair. In Figures 4, 5, 8–12 and 14, we score only the first eligible occurrence of each three-token context in a text. Let $n$ be the number of positions retained. The nominal FPR is 1% except in Figure 11, where it varies. We set detector-specific thresholds using unwatermarked responses to the evaluation questions in Figure 4a, to a disjoint set of questions in Figure 4b and to a subset of the evaluation questions in Figure 9. For Figures 5 and 10, we calibrate the mean score using 100,000 draws from the conditional null distribution given $n$. For Figures 8a and 14a, we use the 99th percentile of the simulated null distribution of the mean score for each $n$. In Figure 11a–c, the upper-tail thresholds come from the $\mathrm{Gamma}(n,1)$ distribution, a moment-matched Gamma approximation and the finite-sample one-sided KS distribution, respectively. In Figure 12, we use the upper tails of $\mathrm{Gamma}(n,1)$ for textGrain, $\mathrm{Gamma}(2n,1/2)$ (shape, scale) for TextSeal and $\mathrm{Binomial}(nL_{\rm layer},1/2)$ for SynthID-Text. Figure 13e also uses a Gamma reference distribution.

## F.2 Diversity and detector implementation

#### Self-BLEU-4.

Across experiments, Self-BLEU-4 is computed with SacreBLEU \[69\] using 13a tokenization, case-sensitive scoring, exponential smoothing and effective order, and is reported on a $0$–$1$ scale. Each response uses the other eligible responses to the same question as references. Scores are averaged within questions, then equally across questions with at least two eligible responses.

#### Empirical entropy retention.

Empirical entropy retention is measured along the generated prefixes. Let $\boldsymbol P_{i,t}$ and $\boldsymbol Q_{i,t}$ denote the original NTP distribution and the watermarked conditional token distribution at position $t = 1, \dots, n$ of eligible response $i$, with $n = 300$. Both distributions condition on the same generated prefix $w_{1:(t-1)}$. The watermark key configuration is held fixed, so $H(\boldsymbol Q_{i,t})$ is the conditional sampling entropy at that prefix. We define $$\widehat R_n
  = \frac{\sum_i \sum_{t=1}^{n} H(\boldsymbol Q_{i,t})}
         {\sum_i \sum_{t=1}^{n} H(\boldsymbol P_{i,t})},$$ the ratio of total conditional sampling entropy to total original NTP entropy across the evaluated responses. We obtain both distributions by replaying each recorded response through the model. At each position, they are computed before the recorded token is forced.

For textGrain, $\boldsymbol Q_{i,t}$ is the conditional token distribution $\boldsymbol Q(\cdot\mid j)$ of (4), evaluated at the partition, cost table and selected column $J = j$ of position $t$ in response $i$. Its entropy decomposes into the entropy of sampling a block and the entropy of sampling a token within that block. Let $\boldsymbol r(\cdot\mid j)$ denote the conditional block distribution, with $r(b\mid j) = m\pi^\star(b, j)$. Then $$H\{\boldsymbol Q(\cdot\mid j)\}
 = H\{\boldsymbol r(\cdot\mid j)\}
 + \sum_{b:\,P_b^{\rm blk}>0} r(b\mid j)\,
 H\!\left\{\left(\frac{P_w}{P_b^{\rm blk}}\right)_{w:\,g(w)=b}\right\}.$$ The first term is the entropy of the conditional block distribution. The second is the entropy of the renormalized NTP distribution within each block, averaged under $r(b\mid j)$.

This remark relates empirical entropy retention to the average retained entropy in our formulation. Fix a prompt and consider a single generated sequence, before response-length filtering, under the idealized model of Theorem 1. We drop the response index $i$, so that $\boldsymbol Q_t(\cdot\mid J_t)$ plays the role of $\boldsymbol Q_{i,t}$. At position $t$, let $\boldsymbol\pi_t^\star \in
\Pi(\boldsymbol P_t^{\rm blk}, \boldsymbol u_m)$ be the coupling returned by the solver, and let $\boldsymbol Q_t(\cdot\mid j)$ be the induced token distribution in (4). Let $\mathcal G_t = \sigma(W_{1:t-1}, \Xi_{1:t-1}, \boldsymbol P_t, g_t,
\boldsymbol C_t, \boldsymbol\pi_t^\star)$ be the $\sigma$-field generated by the history and the current block construction. We assume that $J_t$ is uniform on $[m]$ given $\mathcal G_t$, and that $\liminf_{n\to\infty} n^{-1}\sum_{t=1}^{n} H(\boldsymbol P_t) > 0$ almost surely. Then $$\widehat R_n
 - \left(1 - \frac{\sum_{t=1}^{n}
   D_{\mathrm{KL}}\!\left(\boldsymbol\pi_t^\star\middle\|\boldsymbol P_t^{\rm blk}\otimes\boldsymbol u_m\right)}
   {\sum_{t=1}^{n} H(\boldsymbol P_t)}\right)
 \xrightarrow{\mathrm{a.s.}} 0,
 \qquad
 \widehat R_n
 = \frac{\sum_{t=1}^{n} H\{\boldsymbol Q_t(\cdot\mid J_t)\}}
        {\sum_{t=1}^{n} H(\boldsymbol P_t)}.$$ In words, along a long sequence, the retention actually realized by the random columns matches the retention implied by the KL divergences of the computed couplings. The proof can be found in Appendix G.5.

#### Alternative detection rules.

The detection-rule comparison in Section 5.2 reuses the non-speculative ELI5 responses for $(B, m, N_{\rm it}) = (32, 64, 5)$, $(32, 64, 20)$ and $(|\mathcal V|, 64, 20)$. Within each configuration, all detectors score the same responses. We keep responses with at least 300 native model tokens and evaluate their prefixes of 25, 50, 100, 200 and 300 tokens. Figure 9 shows the 300-token results. The unweighted statistic is $\sum_t Y_t$, where $Y_t=-\log(1-U_t)$ with $U_t=F_G(Z_t)$, following Aaronson \[1\]. The proxy-entropy-weighted statistic is $\sum_t \omega_t Y_t$, with weights from Sander et al. \[73\]: $$\omega_t = 0.1 + 0.9\,\frac{H_t - H_{\min}}{H_{\max} - H_{\min}},
  \qquad H_t = H(\widehat{\boldsymbol P}_t).$$ Here, $\widehat{\boldsymbol P}_t$ is the proxy next-token distribution given the preceding text, computed by gpt-oss-20b or gpt-oss-120b \[63\]. The quantities $H_{\min}$ and $H_{\max}$ are the minimum and maximum proxy entropies over the scored token positions of each evaluated sequence. For uncertainty quantification, we draw 2,000 bootstrap resamples at the question level. Each resample draws questions with replacement and includes all retained responses to each selected question. We recompute detection power on each resample with the same calibrated critical values, and use the resulting estimates to construct 90% pointwise confidence intervals.

#### KS tests.

The KS tests compare the empirical distribution of retained pivotal values $U_t=F_G(Z_t)$ with the $\mathrm{Uniform}(0,1)$ reference, where $Z_t$ is the keyed Gumbel value associated with the observed block at scored position $t$ and $F_G$ is the standard Gumbel CDF. Repeated (context window, block) pairs are excluded as in Appendix D.1. The tests in Figures 9 and 11 are two-sided and one-sided, respectively.

## F.3 Speculative sampling evaluation

For the AR and SD comparisons in Figure 5, we use temperature $1.0$, top-$p = 1.0$, top-$k = 4096$ and a maximum generation length of 2,048 tokens, with natural stopping allowed. Our watermark uses $m = 64$, $N_{\rm it} = 5$ and $\beta = 0.36$ throughout, with a three-token context and the same key for all configurations. In each SD configuration, the draft and target models share the same watermark configuration and key. Responses are evaluated in full, without fixed-length truncation. Within each configuration, diversity is measured by the Self-BLEU-4 between the two responses to each question, computed in both directions and averaged. To quantify uncertainty, we construct 90% confidence intervals from 20,000 prompt-paired bootstrap resamples, in which the AR and SD responses to the same question are resampled together. The calibrated critical values are held fixed across bootstrap resamples.

## F.4 Additional trade-offs on Qwen3-8B

To complement Figure 4, we evaluate Qwen3-8B \[70\] with autoregressive sampling and speculative sampling using a Qwen3-0.6B draft. Both use ELI5 training questions, up to 400 response tokens, temperature $0.8$, top-$p=0.9$ and a three-token context. Speculative sampling uses four-token proposals with block verification and a shared watermark configuration and key. In Figure 13a–d, textGrain uses $(B,m,N_{\rm it})=(50,128,20)$. Both settings show trade-offs similar to GPT-5.6 Sol. The similar textGrain curves across sampling modes are consistent with trade-off preservation under Theorem 7 and Theorem 3. Under autoregressive sampling, SynthID-Text ($L_{\mathrm{layer}}=6$) and TextSeal ($p_{\rm mix}=0.4$) have similar Self-BLEU-4 ($0.486$ versus $0.487$) but different entropy retention ($60.66\%$ versus $39.16\%$, Figure 13a,b). Figure 13e further compares three textGrain configurations under speculative sampling. We choose $B$, $m$ and $N_{\rm it}$ for each model and target $\beta$ based on measured entropy retention and detection power.

![](images/6604ec64ecb76d66540cbe7539363b48085f46e4dea3b0a7ca8d7f0412e5739e.webp)

Figure 13: **Detectability–diversity trade-offs on Qwen3-8B.** **a,b**, Standard autoregressive sampling. **c,d**, Speculative sampling with Qwen3-0.6B as the draft model. Panels a–d use 100 questions with five responses each. **e**, Three textGrain configurations under speculative sampling, using 500 questions with five responses each.

## F.5 Task and multilingual evaluations

#### Tasks and reasoning.

For the benchmark comparison in Figure 6, Table 2 lists the number of tasks and runs per task. Each run corresponds to one response generation or task execution. Scores follow each benchmark’s native metric, and we report the 90% confidence intervals supplied with the evaluation results where available.

| Benchmark                | Tasks | Runs per task |
|:-------------------------|------:|--------------:|
| GPQA Diamond             |   198 |             4 |
| HealthBench Professional |   525 |             8 |
| BrowseComp OSS           | 1,266 |             1 |
| MMMU-Pro                 | 1,730 |             1 |
| DeepSWE v1.1             |   113 |             8 |
| OSWorld v2 offline       |    82 |             4 |
| MRCR v2: 256K–512K       |   100 |             1 |
| MRCR v2: 512K–1M         |   100 |             1 |

Table 2: Task counts and runs per task for the benchmark evaluations.

#### Languages.

In the multilingual evaluation in Figure 10, GPT-5.6 Sol generates one complete response per prompt with speculative sampling, at temperature $1.0$, top-$p = 1.0$ and top-$k = 100$, without fixed-length truncation. English responses average 239.4 native model tokens. The draft and target models use the same watermark configuration $(B, m, N_{\rm it}, \beta) = (32, 64, 5, 0.36)$. We increase $\beta$ for 11 languages with initial power below 60%. Figure 10 annotates their final values. The other 13 official EU languages retain $\beta=0.36$. For each language, we report the final detection power with a 95% Wilson confidence interval \[86\]. Let $k$ be the number of detected responses among the $n = 500$ evaluated responses, so that the estimated detection power is $\hat p = k/n$. The two-sided Wilson interval is $$\frac{\hat p + \frac{z^2}{2n}
  \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}
     {1 + \frac{z^2}{n}},$$ where $z = 1.96$ is the 97.5th percentile of the standard normal distribution. These intervals quantify finite-sample uncertainty in detection power for the selected $\beta$ and calibrated detection rule. Because $\beta$ is selected on the same responses, these intervals do not account for parameter selection.

## F.6 Parameter ablation and low-FPR validation

#### Parameter grid.

The GPT-5.4 evaluation in Figures 8 and 14 uses 1,000 ELI5 questions and crosses $B,m\in\{16,32,64\}$ with $N_{\rm it}\in\{5,20\}$. The reported block-normalized information target (mutual information divided by block entropy) is $0.36$, equivalent to $\beta=0.36\,H(\boldsymbol P^{\rm blk})/H(\boldsymbol P)$ in Eq. (2). The corresponding token-level budget varies with block entropy, so comparisons across $B$ should be interpreted jointly with the measured entropy retention. Each setting uses ten generation attempts per question, temperature $1.0$, top-$p=1.0$, top-$k=100$ and a three-token watermark context. We evaluate the first 300 native model tokens of responses containing at least 300 tokens. Detection power uses nominal 1% FPR and the calibration in Appendix F.1. Self-BLEU-4 follows Appendix F.2. Entropy retention is measured by replaying the original responses and dividing summed column-averaged conditional token entropy by summed original NTP entropy. Remark 12 relates this column average to the sampled-column estimator in Appendix F.2. Entropy measurements are complete for 169,135 of 169,140 eligible responses. The five missing measurements remain in the detection and diversity analyses. The heatmaps report point estimates.

![](images/8b2249719b5912ff9105e7a18f76fec9f0609c74b2473e08ae8dbe60428f8a79.webp)

Figure 14: **Parameter ablation with twenty solver iterations.** GPT-5.4 results at a block-normalized information target of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.36</mn><annotation encoding="application/x-tex">0.36</annotation></semantics></math> and <span class="math inline">$N_{\rm it} = 20$</span>, using 1,000 ELI5 questions and ten attempts per question. **a**, Detection power at nominal 1% FPR. **b**, Self-BLEU-4. **c**, Entropy retention. Scoring and color scales match Figure 8.

#### Low-FPR evaluation.

The evaluation in Section 5.4 uses the November 2023 snapshot of English Wikipedia. After initial-context and repeated-context positions are excluded, each 256-token prefix contributes between 44 and 253 scored positions. For the proxy-entropy-weighted statistic, entropies are computed with a fixed gpt-oss-20b model \[63\] over its full output vocabulary. Within each article, these entropies are min–max scaled to $[0.1, 1]$ over the scored positions to give the detection weights. Detection uses approximate thresholds that were determined without access to the validation articles. Each article is treated as one binary observation, recording whether the detector rejects the null hypothesis. For a given detector and nominal level, let $k$ be the number of rejections among the $N = 10^6$ articles, so that the empirical FPR is $\widehat\alpha = k/N$. We report the exact (Clopper–Pearson) 95% confidence interval $[L, U]$, where $$L = \mathrm{Beta}^{-1}\!\left(0.025;\, k,\, N - k + 1\right),
 \qquad
 U = \mathrm{Beta}^{-1}\!\left(0.975;\, k + 1,\, N - k\right),$$ with $L = 0$ when $k = 0$. Here $\mathrm{Beta}^{-1}(q; a, b)$ denotes the $q$-quantile of the beta distribution with parameters $a$ and $b$. This interval inverts two one-sided binomial tests, so its coverage is at least 95% for every true FPR. At a nominal FPR of $10^{-5}$, exact calibration would yield only ten false positives on average among the one million articles, so the relative uncertainty remains substantial.

## F.7 Robustness to text editing

Generation, response selection, detection calibration and entropy retention follow Appendices F.1 and F.2, except that generation stops naturally or at 401 tokens. Configurations follow Section 5.5, with $\beta=0.68$ for matched entropy retention. Each edit is applied to the same original 300-token prefix. Deletion removes a fraction 0.1 or 0.2 of the words at random positions, with the count rounded to the nearest integer and half-integers rounded up. The shortened text is not padded. Synonym substitution selects each word independently with probability 0.1 or 0.2 and replaces it with a WordNet candidate \[60\] matched by part of speech and inflection. Words without an eligible candidate remain unchanged, so these probabilities change only about 3% and 6% of all words. Edited text is re-encoded with the same tokenizer and scored in full. Intervals in Figure 12 are pointwise 95% percentile intervals from 2,000 question-cluster bootstrap resamples, with resampling weights shared across configurations and editing conditions. They describe individual power estimates and are not tests of differences between methods.

#### Qwen3.5-27B evaluation.

We also evaluate the open-weight Qwen3.5-27B \[71\] on 1,000 ELI5 validation questions, with four attempts per question and configuration. Generation settings match the GPT-5.4 evaluation. textGrain uses $(B, m, N_{\rm it}) = (32, 64, 20)$, with $\beta$ selected on separate development questions. Against TextSeal, it uses $\beta = 0.69$. Against SynthID-Text, it uses $\beta = 0.292$ with $L_{\mathrm{layer}} = 5$ and $\beta = 0.336$ with $L_{\mathrm{layer}} = 6$, giving two comparisons at higher entropy retention. Unlike the GPT-5.4 evaluation, substitution strength here is relative to words eligible for replacement. For $\beta = 0.69$, 20% deletion removes 19.97% of all words, whereas 20% substitution changes 9.22% of all words, or 19.91% of eligible words. We therefore compare methods only within each model and protocol. All paired intervals use 2,000 paired question-cluster bootstrap resamples without multiplicity adjustment.

Our textGrain has higher detection power than the matched baseline in all three comparisons and under every condition (Table 3), and all fifteen paired 95% intervals for the power difference lie above zero.

| Condition | textGrain | Baseline | Difference |
|:---|---:|---:|---:|
| **TextSeal, retention near 34% ($\beta=0.69$, $p_{\rm mix}=0.5$)** |  |  |  |
| Entropy retention (%) | $34.17$ | $33.47$ | — |
| Original | $99.00$ | $96.72$ |  |
| Deletion 10% | $93.14$ | $84.56$ |  |
| Deletion 20% | $70.95$ | $58.36$ |  |
| Substitution 10% | $97.40$ | $92.99$ |  |
| Substitution 20% | $93.57$ | $84.73$ |  |
| **SynthID-Text, retention near 72% ($\beta=0.292$, $L_{\mathrm{layer}}=5$)** |  |  |  |
| Entropy retention (%) | $71.49$ | $72.13$ | — |
| Original | $94.77$ | $92.02$ |  |
| Deletion 10% | $77.03$ | $70.79$ |  |
| Deletion 20% | $48.24$ | $40.55$ |  |
| Substitution 10% | $87.82$ | $82.93$ |  |
| Substitution 20% | $77.48$ | $69.16$ |  |
| **SynthID-Text, retention near 67% ($\beta=0.336$, $L_{\mathrm{layer}}=6$)** |  |  |  |
| Entropy retention (%) | $67.41$ | $67.58$ | — |
| Original | $95.94$ | $94.77$ |  |
| Deletion 10% | $80.60$ | $76.52$ |  |
| Deletion 20% | $52.94$ | $47.28$ |  |
| Substitution 10% | $89.79$ | $86.78$ |  |
| Substitution 20% | $80.20$ | $75.64$ |  |

Table 3: **Qwen3.5-27B robustness across entropy-retention levels.** Power and entropy retention are percentages. Differences (textGrain minus baseline) and pointwise 95% intervals (gray brackets) are in percentage points, calculated before rounding.

## F.8 Generation quality and task performance across models

This section reports the additional evaluations summarized in Section 4.4, grouped by capability. They supplement the GPT-6 Astra comparison in Figure 6. Each comparison uses the task’s native metric and is made within a single model and reasoning setting. Model labels give the reasoning effort where specified, and “Reasoning off” indicates that reasoning was disabled. All figures in this section use the same conventions. Gray circles and blue squares denote unwatermarked and textGrain scores, respectively. Horizontal bars reproduce the intervals supplied with the evaluation results. Scores are computed from the available scored responses, whose counts can differ between conditions.

#### Naturalness and tool use.

textGrain has little effect on naturalness and no consistent effect on tool use (Figure F.8). Naturalness scores rate how natural the generated text reads on the reported scale and differ by less than 0.021 in every setting. Toolathlon \[47\] differences vary in direction across models and reasoning settings.

![](images/8d54872eaeae5eea8c2cd229750d767f8fc682adeb2406389c91adb21f35e4b5.webp)

Figure 15: **Naturalness and tool use across models.** **a**, Toolathlon mean task score (%). **b**, Text naturalness on the reported rating scale. Both panels use the same model and reasoning-effort rows.

#### Software engineering and coding.

textGrain also leaves software-engineering and coding performance largely unchanged (Figure F.8). On multilingual software engineering, differences have mixed signs and stay below 0.03 on the 0–1 reward scale. For earlier models, we additionally report coding problems and the retail and airline tasks of $\tau$-bench \[91\]. These are different tasks from the repository-level benchmark, so we report each separately rather than combining them into a single score.

![](images/50f0713a70b9096f4f08f137fc9beed72e3f1d982fb06b49c629fdacf3154fa1.webp)

Figure 16: **Software engineering, coding and customer-service tasks.** **a**, Multilingual software-engineering mean task reward, allowing partial credit. **b**, Coding-problem pass@1. **c,d**, Pass@1 on the retail and airline tasks of $\tau$-bench \[91\]. Task sets and score scales differ between panels.

#### Multimodal reasoning.

On both MMMU-Pro variants, textGrain and unwatermarked scores differ by less than 1.6 percentage points, in both directions (Figure F.8).

![](images/225917a83bb979743afc5f910d86d829666c5923e526a0a8107dbf4eca9a66d2.webp)

Figure 17: **Multimodal reasoning.** MMMU-Pro scores for the **a**, Standard and **b**, Vision task variants. Standard and Vision denote task variants, not reasoning-effort levels.

#### Science, clinical tasks and browsing.

These benchmarks also appear in Figure 6 for GPT-6 Astra. Here we extend them to further models and reasoning settings (Figure F.8). Differences on GPQA Diamond stay below one percentage point, and differences on HealthBench Professional stay below 0.01 on its native scale. On BrowseComp, textGrain-minus-unwatermarked differences range from $-2.45$ to $+2.10$ percentage points.

![](images/9698943f368ae5f96e3a915184bfc7b146558adbaac0e625de7b7ecd791777be.webp)

Figure 18: **Science, clinical and browsing evaluations.** **a**, GPQA Diamond pass@1. **b**, HealthBench Professional native rubric score. **c**, BrowseComp pass@1. “Pro” denotes the enhanced model mode.

#### Computer use and long-context retrieval.

On OSWorld and both MRCR context ranges, textGrain and unwatermarked scores remain close, and differences vary across models and settings (Figure F.8). The largest difference is a 12-percentage-point increase for GPT-6 Luna Pro at max effort in the 256K–512K range, where the reported intervals are wide. The differences show no systematic direction.

![](images/b5adcafab1cd5e48f67948b7668d17ff1051dd0757351159816e67558979b4e9.webp)

Figure 19: **Computer use and long-context retrieval.** **a**, OSWorld mean task reward, allowing partial credit. **b,c**, MRCR v2 accuracy for the 256K–512K and 512K–1M context ranges. An MRCR response counts as correct when its match ratio reaches 0.99.

# G Proofs

## G.1 Regularized OT representation

*Proof of 1.* The Lagrangian for (6) is $$\begin{align*}
 \mathcal L(\pi,\boldsymbol u,v,\eta)
 ={}& \mathbb E_\pi[c(W,\Xi)]+\lambda D_f(\pi\Vert\boldsymbol P\otimes\mu) \\
 &+\sum_{w\in\mathcal V}u_w\left\{P_w-\int\pi(w\mid\xi)\,\mu(\,\mathrm d\xi)\right\}
 +\int v(\xi)\left\{1-\sum_{w\in\mathcal V}\pi(w\mid\xi)\right\}\mu(\,\mathrm d\xi) \\
 &-\int\sum_{w\in\mathcal V}\eta_w(\xi)\pi(w\mid\xi)\,\mu(\,\mathrm d\xi),
 \qquad \eta_w(\xi)\geq0.
\end{align*}$$ The argument below establishes the required multipliers under the stated assumptions, using convex duality.

Write $\mathcal J(\boldsymbol q)$ for the objective in (6), expressed through the conditional probability vector $\boldsymbol q(\xi)$. To obtain the token-marginal multiplier, hold the reference $\boldsymbol P\otimes\mu$ fixed and define $V(\boldsymbol a)=\inf_{\int\boldsymbol q\,\,\mathrm d\mu=\boldsymbol a}\mathcal J(\boldsymbol q)$ over measurable probability vectors $\boldsymbol q(\xi)$. The constant choice $\boldsymbol q=\boldsymbol a$ is feasible. Moreover, $0\leq q_w/P_w\leq1/P_w$, on which $f$ is bounded, and the cost has an integrable envelope. Hence $V$ is finite and convex on the probability simplex. Since $\boldsymbol P$ lies in the relative interior of the simplex, $V$ has a supporting vector $\boldsymbol u$ there: $$V(\boldsymbol a)\geq V(\boldsymbol P)+\boldsymbol u^\top(\boldsymbol a-\boldsymbol P).$$ Thus the given optimum also minimizes $\mathcal J(\boldsymbol q)-\boldsymbol u^\top\int\boldsymbol q\,\,\mathrm d\mu$ without the token-marginal constraint.

This minimization separates over $\xi$. Its pointwise objective is continuous and convex on the simplex and has measurable minimizers. The given optimum must minimize it almost everywhere, since replacement on a set of positive measure would otherwise lower the integral. If $f'(0+)=-\infty$, transferring a small mass from a positive coordinate to a zero coordinate decreases the objective, so every coordinate is positive. Otherwise, $f'(0+)$ is finite and the simplex admits a strictly positive feasible point. In either case, the pointwise optimality conditions give $$c(w,\xi)+\lambda f'\!\left(\frac{q_w(\xi)}{P_w}\right)
 -u_w-v(\xi)-\eta_w(\xi)=0,
 \qquad \eta_w(\xi)q_w(\xi)=0,$$ which is (7). Measurability follows by choosing the first positive coordinate to define $v(\xi)$ and then determining each $\eta_w(\xi)$ from this equation.

Conversely, these conditions make $\boldsymbol q(\xi)$ minimize the pointwise convex objective on the simplex. Integrating the resulting inequality and using the common token marginal cancels the terms involving $\boldsymbol u$, proving global optimality. ◻

*Proof of 1.* For KL, $f'(r)=\log r$ and positivity gives $\eta_w(\xi)=0$, so exponentiating (7) and normalizing over $w$ gives (8). Eliminating $v(\xi)$ from the dual gives (9). Its derivative is $\partial H_\lambda/\partial u_w=P_w-\mathbb E_\Xi\pi_\lambda(w\mid\Xi)$, so maximizing this concave function enforces the token marginal. Opposite constant shifts of $u_w$ and $v(\xi)$ leave the conditional law unchanged. Positivity and uniqueness of the conditional law determine every sum $u_w+v(\xi)$, leaving only this shift.

For Pearson, $f'(r)=r-1$. When $q_w(\xi)>0$, complementary slackness gives the affine expression; when $q_w(\xi)=0$, the same conditions make that expression nonpositive. This gives the positive-part formula. The normalization sum is continuous in $v$, tends from zero to infinity, and is strictly increasing wherever positive. Its value therefore equals one at a unique $v$. The same opposite shift leaves the Pearson formula unchanged, but Pearson solutions may have disconnected positive support and additional multiplier nonuniqueness. ◻

*Proof of 2.* Let $v(d)$ be the minimum cost, interpreted as an infimum, under divergence budget $d$. Convexity of the divergence makes $v$ convex and nonincreasing. Slater’s condition and the integrable cost envelope make it finite in a neighborhood of $\bar D$, so it has a supporting slope $-\lambda\leq0$ there. For any feasible coupling $\pi$ with finite divergence $D$, this gives $\mathbb E_\pi c\geq v(D)\geq v(\bar D)-\lambda(D-\bar D)$. A constrained optimizer attains equality in the resulting Lagrangian bound and therefore solves (6). When $\lambda=0$, the objective is interpreted as the unregularized cost. If $0\leq\lambda_1<\lambda_2$ and $\pi_j$ minimizes the regularized objective at $\lambda_j$, the two optimality inequalities imply $$\begin{equation*}
 (\lambda_2-\lambda_1)
 \{D_f(\pi_2\Vert\boldsymbol P\otimes\mu)-D_f(\pi_1\Vert\boldsymbol P\otimes\mu)\}\leq0.
\end{equation*}$$ This proves monotonicity. ◻

## G.2 Tournament form

*Proof of 3.* First integrate out the two internal candidate draws. Conditional on $\boldsymbol G$, let $q=q(\boldsymbol G)$. If $G_w=1$, an occurrence of token $w$ wins against a second draw with probability $1-q/2$. If $G_w=0$, it wins with probability $(1-q)/2$. Either candidate position can contain $w$, so $$\begin{equation*}
 \mathbb P(W_{\mathrm{next}}=w\mid\boldsymbol G)
 =\begin{cases}
   P_w(2-q),&G_w=1,\\
   P_w(1-q),&G_w=0,
  \end{cases}
 =P_w\{1+G_w-q(\boldsymbol G)\}.
\end{equation*}$$ This proves (12).

The pointwise Pearson optimization is established by Gloaguen et al. \[26\]. We verify its fixed-marginal formulation directly. Write $r(w,\boldsymbol G)=\pi(w\mid\boldsymbol G)/P_w$. The proposed density ratio $r^*(w,\boldsymbol G)=1+G_w-q(\boldsymbol G)$ is nonnegative and satisfies both marginal constraints: $$\begin{equation*}
 \sum_wP_wr^*(w,\boldsymbol G)=1,
 \qquad
 \mathbb E_{\boldsymbol G}[r^*(w,\boldsymbol G)]=1,
\end{equation*}$$ where the second equality follows from $\mathbb E[G_w]=\mathbb E[q(\boldsymbol G)]=1/2$. For $f_{\chi^2}(r)=(r-1)^2/2$, the KKT equation (7) holds with $u_w=0$ and $v(\boldsymbol G)=-q(\boldsymbol G)$: $$\begin{equation*}
 f_{\chi^2}'\{r^*(w,\boldsymbol G)\}
 =G_w-q(\boldsymbol G)
 =u_w+v(\boldsymbol G)-c(w,\boldsymbol G).
\end{equation*}$$ Because the problem is convex, these KKT conditions, together with primal and dual feasibility, are sufficient for optimality. Strict convexity of the Pearson objective gives uniqueness on the support of $\boldsymbol P$, proving the claimed OT characterization. ◻

## G.3 Local universality

*Proof of 1.* Write $q_{wj}=P_w\mu_j$ and use the weighted inner product $$\langle A,B\rangle_q=\sum_{w,j}q_{wj}A_{wj}B_{wj}.$$ Every coupling can be represented by its density ratio $r_{wj}=\pi_{wj}/q_{wj}$ and by $h=r-1$. The two marginal constraints are equivalent to $h\in\mathcal H$, where $$\mathcal H=\left\{h:
 \sum_j\mu_jh_{wj}=0\ \text{for every }w,\quad
 \sum_wP_wh_{wj}=0\ \text{for every }j
 \right\}.$$ For any array $A$, let $A^\circ$ denote the result of applying the double-centering operation in (13) to $A$. This is its orthogonal projection onto $\mathcal H$ under $\langle\cdot,\cdot\rangle_q$. Indeed, $A^\circ\in\mathcal H$ and $A-A^\circ$ is the sum of a row-only and a column-only array, both orthogonal to $\mathcal H$.

Put $t=\lambda^{-1}$. After dividing the objective by $\lambda$ and subtracting the constant independent cost term, the problem is equivalent to minimizing $$\begin{equation}
 \Phi_t(h)=\sum_{w,j}q_{wj}f(1+h_{wj})
 +t\langle c,h\rangle_q
\end{equation}$$ over $h\in\mathcal H$ with $h\geq-1$. This feasible set is compact: because the marginals have full support, every feasible density ratio is bounded coordinatewise. At $t=0$, the unique minimizer is $h=0$: convexity and $f'(1)=0$ give $f(r)\geq f(1)=0$, and $f''(1)>0$ excludes any other zero.

If $h_t$ is any minimizer of (34), comparison with $h=0$ gives $$0\leq\sum_{w,j}q_{wj}f(1+h_{t,wj})
 \leq -t\langle c,h_t\rangle_q=O(t).$$ Compactness and uniqueness of the zero therefore imply $h_t\to0$. Hence all minimizers are interior for sufficiently small $t$, and $f''$ is strictly positive on the common neighborhood that contains them. The objective is then strictly convex there, so the optimizer is unique.

Let $\mathsf P_{\mathcal H}$ denote weighted orthogonal projection onto $\mathcal H$. The interior first-order condition is $$\begin{equation}
 \mathcal F(h,t):=
 \mathsf P_{\mathcal H}\{f'(1+h)+tc\}=0.
\end{equation}$$ At $(h,t)=(0,0)$, the derivative of $\mathcal F$ with respect to $h$, as a map from $\mathcal H$ to itself, is the identity because $f''(1)=1$. The implicit-function theorem therefore gives a twice continuously differentiable solution $h(t)\in\mathcal H$ near zero. Differentiating (35) once and twice at zero yields $$h'(0)=-c^\circ,
 \qquad
 h''(0)=-f'''(1)\left\{(c^\circ)^2\right\}^\circ.$$ Taylor expansion of $h(t)$ proves (15).

Let $\varsigma=f'''(1)$ and $d=\{(c^\circ)^2\}^\circ$. The expansion just obtained is $$h=-tc^\circ-\frac{\varsigma t^2}{2}d+o(t^2).$$ Because $h,c^\circ\in\mathcal H$, additive row and column components of the cost vanish in the weighted inner product. The projection identity also gives $\langle c^\circ,d\rangle_q=M_{3,c}$. Consequently, $$\langle c,h\rangle_q
 =-t\sigma_c^2-\frac{\varsigma t^2}{2}M_{3,c}+o(t^2),$$ which is the stated cost expansion. Uniformly over the finite table, Taylor’s theorem gives $$f(1+h)=\frac{h^2}{2}+\frac{\varsigma h^3}{6}+o(|h|^3).$$ Substituting the expansion of $h$ and again using the projection identity gives $$\sum_{w,j}q_{wj}f(1+h_{wj})
 =\frac{t^2}{2}\sigma_c^2
 +\frac{\varsigma t^3}{3}M_{3,c}+o(t^3),$$ which proves the stated divergence expansion.

Finally, for two normalized generators $f$ and $g$, subtraction of their density-ratio expansions gives $$\lambda^2(r^f-r^g)
 \longrightarrow
 -\frac{f'''(1)-g'''(1)}{2}
 \left\{(c^\circ)^2\right\}^\circ$$ coordinatewise. Since $\mathbb E_\Xi\mathrm{TV}(\pi^f(\cdot\mid\Xi),\pi^g(\cdot\mid\Xi))=\frac12\sum_{w,j}q_{wj}|r^f_{wj}-r^g_{wj}|$, finiteness of the table proves the stated total-variation limit. ◻

## G.4 Hard limit

*Proof of 2.* Comparing the regularized optimizer with $\pi_0$ gives both the cost bound and the limiting result. Write $C_0=\mathbb E_{\pi_0}c$ for the unregularized optimal cost. By optimality, $$\begin{equation*}
 \mathbb E_{\pi_\lambda^f}c+\lambda D_f(\pi_\lambda^f\Vert\boldsymbol P\otimes\mu)
 \leq C_0+\lambda D_f(\pi_0\Vert\boldsymbol P\otimes\mu).
\end{equation*}$$ The divergence on the left is nonnegative, so $0\leq\mathbb E_{\pi_\lambda^f}c-C_0
\leq\lambda D_f(\pi_0\Vert\boldsymbol P\otimes\mu)$, proving (18) and $\mathbb E_{\pi_\lambda^f}c\to C_0$. The feasible couplings form a closed, bounded set of finite matrices. Every sequence $\lambda_k\downarrow0$ therefore has a subsequence along which $\pi_{\lambda_k}^f$ converges entrywise to a feasible coupling $\bar\pi$. Since the expected cost is a finite sum, $\mathbb E_{\bar\pi}c=\lim_k\mathbb E_{\pi_{\lambda_k}^f}c=C_0$, so $\bar\pi\in\mathcal A_0$. If $\mathcal A_0=\{\pi_0\}$, all such limits equal $\pi_0$, proving (19).

Both rate claims use the fact that, for a unique optimum, the cost increases at least linearly with distance from $\pi_0$. Discard zero-mass rows and columns. If only one feasible coupling remains, both claims are immediate. Otherwise, the finite polytope of feasible couplings satisfies $$\begin{equation*}
 \mathbb E_\pi c-C_0\geq\delta\|\pi-\pi_0\|_1
 \qquad\text{for every feasible }\pi
\end{equation*}$$ for some $\delta>0$. To see this, take $\delta$ to be the minimum of $(\mathbb E_v c-C_0)/\|v-\pi_0\|_1$ over its vertices $v\ne\pi_0$. This minimum is positive because there are finitely many vertices and $\pi_0$ is the unique minimizer. Expressing any feasible coupling as a convex combination of vertices and applying the triangle inequality gives the bound.

For KL, the possible gain in entropy determines how far the optimizer can move from $\pi_0$. Let $d$ be the number of remaining table entries and put $t=\|\pi_\lambda^{\rm KL}-\pi_0\|_1/2$. With fixed marginals, $D_{\mathrm{KL}}\!\left(\pi\middle\|\boldsymbol P\otimes\mu\right)=H(\boldsymbol P)+H(\mu)-H(\pi)$, where $H(\pi)$ is the entropy of the joint table. The entropy increase is at most $h_2(t)+t\log(d-1)$, where $h_2(t)=-t\log t-(1-t)\log(1-t)$. Indeed, couple two variables with laws $\pi_\lambda^{\rm KL}$ and $\pi_0$ so that they differ with probability $t$. Conditional on a mismatch and one variable, the other has at most $d-1$ possible values. Conditioning on this event bounds their entropy difference as claimed. Combining this bound with optimality, the cost bound above and $h_2(t)\leq t\log(e/t)$ gives, for $t>0$, $$\begin{equation*}
 2\delta t
 \leq\lambda\{H(\pi_\lambda^{\rm KL})-H(\pi_0)\}
 \leq\lambda t\log\!\frac{e(d-1)}{t}.
\end{equation*}$$ Rearranging yields $\|\pi_\lambda^{\rm KL}-\pi_0\|_1
\leq2e(d-1)e^{-2\delta/\lambda}$, which also holds for $t=0$. Thus we may take $a=2e(d-1)$ and $b=2\delta$.

For Pearson, the decrease in the penalty is bounded by a constant times the distance from $\pi_0$, so a sufficiently small $\lambda$ cannot offset the increase in cost. The divergence has gradient $g_{wj}=\pi_0(w,j)/(P_w\mu_j)-1$ at $\pi_0$. Writing $L=\max_{w,j}|g_{wj}|$, convexity gives $$\begin{equation*}
 D_{\chi^2}(\pi\Vert\boldsymbol P\otimes\mu)
 -D_{\chi^2}(\pi_0\Vert\boldsymbol P\otimes\mu)
 \geq -L\|\pi-\pi_0\|_1.
\end{equation*}$$ The regularized objective difference is therefore at least $(\delta-\lambda L)\|\pi-\pi_0\|_1$. For $0<\lambda<\lambda_*:=\delta/(1+L)$, it is strictly positive unless $\pi=\pi_0$, proving exact recovery. ◻

## G.5 Block OT solver and entropy guarantees

*Proof of Theorem 4.* Let $0<\lambda_1<\lambda_2$, and denote $\boldsymbol\pi_i=\boldsymbol\pi_{\lambda_i}$, $S_i=\langle\boldsymbol\pi_i,\boldsymbol G\rangle$ and $D_i=D_{\mathrm{KL}}\!\left(\boldsymbol\pi_i\middle\|\boldsymbol P^{\rm blk}\otimes\boldsymbol u_m\right)$ for simplicity. Since $\boldsymbol\pi_1$ and $\boldsymbol\pi_2$ maximize (21) at $\lambda_1$ and $\lambda_2$, respectively, we have $S_1-\lambda_1D_1\geq S_2-\lambda_1D_2$, and $S_2-\lambda_2D_2\geq S_1-\lambda_2D_1.$ Adding these inequalities yields $(\lambda_2-\lambda_1)(D_1-D_2)\geq0$, so $D_1\geq D_2$. If $D_1=D_2$, the two optimality inequalities imply $S_1=S_2$, so $\boldsymbol\pi_2$ is also optimal at $\lambda_1$. For fixed $\lambda_1>0$, the objective in (21) is strictly concave in $\boldsymbol\pi$, so its optimizer is unique. Thus $D_1=D_2$ implies $\boldsymbol\pi_1=\boldsymbol\pi_2$, so $D_1>D_2$ whenever $\boldsymbol\pi_1\neq\boldsymbol\pi_2$. ◻

*Proof of Theorem 3.* Put $\phi(\theta)=\log \beta_{\rm eff}(\theta)-\log\beta$. Then $\phi(\theta^\star)=0$ and $\phi'(\theta)=-\nu(\theta)$. By the definition of $e_s$, the update is $\theta_{s+1}=\operatorname{proj}_\Theta\{\theta_s+a\phi(\theta_s)+ae_s\}$. Before projection, the mean-value theorem gives $\theta_s+a\phi(\theta_s)-\theta^\star=\{1-a\nu(\xi_s)\}(\theta_s-\theta^\star)$ for some $\xi_s$ between $\theta_s$ and $\theta^\star$. Projection onto an interval containing $\theta^\star$ is nonexpansive, so 1 gives $|\theta_{s+1}-\theta^\star|\leq q|\theta_s-\theta^\star|+a|e_s|$. Iterating this inequality proves the result. ◻

*Proof of Theorem 4.* We first verify that averaging over the selected column recovers the NTP distribution. For $w\in\mathcal A$ and $b=g(w)$, the sampling rule gives $Q(w\mid j)=m\pi^\star(b,j)P_w/P_b^{\rm blk}$. Since the row sums of $\boldsymbol\pi^\star$ are $P_b^{\rm blk}$, $$\frac1m\sum_{j=1}^m Q(w\mid j)
=\frac{P_w}{P_b^{\rm blk}}\sum_{j=1}^m\pi^\star(b,j)
=P_w.$$ Both sides are zero for $w\notin\mathcal A$.

We next show that the token $W_{\mathrm{next}}$ and its block $B_{\mathrm{next}}=g(W_{\mathrm{next}})$ carry the same mutual information about the selected column $J$. Within block $b$, the sampling rule gives $Q(w\mid j)/P_w=m\pi^\star(b,j)/P_b^{\rm blk}$, which does not depend on the individual token. By the definition of mutual information, $$\begin{align*}
I_{\pi^{\rm tok}}(W_{\mathrm{next}};J)
&=\frac1m\sum_{j=1}^m\sum_{w\in\mathcal A}
Q(w\mid j)\log\frac{Q(w\mid j)}{P_w}\\
&=\sum_{b,j}\pi^\star(b,j)
\log\frac{m\pi^\star(b,j)}{P_b^{\rm blk}}\\
&=D_{\mathrm{KL}}\!\left(\boldsymbol\pi^\star\middle\|\boldsymbol P^{\rm blk}\otimes\boldsymbol u_m\right)
=I_{\boldsymbol\pi^\star}(B_{\mathrm{next}};J).
\end{align*}$$ The second equality groups tokens by block and uses $\sum_{w:g(w)=b}Q(w\mid j)=m\pi^\star(b,j)$.

To obtain the entropy identity, expand the logarithm in the definition of mutual information: $$\begin{align*}
    I_{\pi^{\rm tok}}(W_{\mathrm{next}};J)
    &=\frac1m\sum_{j,w}Q(w\mid j)\log Q(w\mid j)
    -\sum_w\left\{\frac1m\sum_jQ(w\mid j)\right\}\log P_w\\
    &=-\frac1m\sum_jH\{\boldsymbol Q(\cdot\mid j)\}
    -\sum_wP_w\log P_w\\
    &=H(\boldsymbol P)-\mathbb E_JH\{\boldsymbol Q(\cdot\mid J)\}.
\end{align*}$$ The second equality uses the marginal identity $m^{-1}\sum_jQ(w\mid j)=P_w$ established above.

Finally, mutual information cannot exceed the entropy of either variable, because conditional entropy is nonnegative, that is, $I_{\boldsymbol\pi^\star}(B_{\mathrm{next}};J)
=H(B_{\mathrm{next}})-H(B_{\mathrm{next}}\mid J)
\leq H(B_{\mathrm{next}}),$ and similarly $I_{\boldsymbol\pi^\star}(B_{\mathrm{next}};J)
=H(J)-H(J\mid B_{\mathrm{next}})\leq H(J)$. Since $B_{\mathrm{next}}\sim\boldsymbol P^{\rm blk}$ and $J\sim\operatorname{Unif}([m])$, these inequalities give $$I_{\boldsymbol\pi^\star}(B_{\mathrm{next}};J)
\leq\min\{H(\boldsymbol P^{\rm blk}),\log m\}.$$ ◻

*Proof of the almost-sure convergence in Theorem 12.* For each $t$, define $$D_t = H\{\boldsymbol Q_t(\cdot\mid J_t)\}
 - \mathbb E[H\{\boldsymbol Q_t(\cdot\mid J_t)\} \mid \mathcal G_t].$$ By the uniformity of $J_t$ and Theorem 4, $$\mathbb E[H\{\boldsymbol Q_t(\cdot\mid J_t)\} \mid \mathcal G_t]
 = \frac1m\sum_{j=1}^{m} H\{\boldsymbol Q_t(\cdot\mid j)\}
 = H(\boldsymbol P_t)
 - D_{\mathrm{KL}}\!\left(\boldsymbol\pi_t^\star\middle\|\boldsymbol P_t^{\rm blk}\otimes\boldsymbol u_m\right).$$ Substituting this into the definition of $\widehat R_n$, the difference in the convergence statement equals $$\frac{n^{-1}\sum_{t=1}^{n} D_t}
      {n^{-1}\sum_{t=1}^{n} H(\boldsymbol P_t)}.$$ It remains to show that the numerator vanishes almost surely. Each $D_t$ is $\mathcal G_{t+1}$-measurable and satisfies $\mathbb E[D_t \mid \mathcal G_t] = 0$. Since every entropy lies in $[0, \log|\mathcal V|]$, we also have $|D_t| \le \log|\mathcal V|$. Thus $(D_t)_{t\ge1}$ is a bounded martingale difference sequence, and the Azuma–Hoeffding inequality gives, for every $\varepsilon > 0$, $$\mathbb P\Bigl(\Bigl|\frac1n\sum_{t=1}^{n} D_t\Bigr| > \varepsilon\Bigr)
 \le 2\exp\Bigl(-\frac{n\varepsilon^2}{2\log^2|\mathcal V|}\Bigr).$$ The right-hand side is summable in $n$. By the Borel–Cantelli lemma, $n^{-1}\sum_{t=1}^{n} D_t \to 0$ almost surely. Finally, the liminf condition keeps the denominator bounded away from zero for all large $n$, almost surely. The ratio therefore converges to zero almost surely. ◻

## G.6 Detection results

*Proof of Theorem 5.* Under Theorem 1, the KL chain rule gives $$D_{\rm KL}(P_1^{(n)}\Vert P_0^{(n)})
=\sum_{t=1}^n\mathbb E_1 D_{\rm KL}(\pi_t\Vert\boldsymbol P_t\otimes\mu)
=\mathcal I_n.$$ For any level-$\alpha$ test $\varphi\in[0,1]$, the total-variation bound and Pinsker’s inequality give $\mathbb E_1\varphi\leq\mathbb E_0\varphi+\mathrm{TV}(P_1^{(n)},P_0^{(n)})\leq\alpha+\sqrt{\mathcal I_n/2}$. Power is also at most one, proving (27). If $\mathcal I_n=0$, the two laws coincide, and the constant randomized test $\varphi=\alpha$ attains optimal power $\alpha$. Rearranging the bound shows that power at least $\alpha+\varepsilon$ requires $\mathcal I_n\geq2\varepsilon^2$. ◻

*Proof of Theorem 5.* By the Neyman–Pearson lemma, an upper-tail likelihood-ratio test is optimal. Its level-$\alpha$ null threshold converges to $-\mathcal I_\infty+\sqrt{2\mathcal I_\infty}\,z_{1-\alpha}$, with randomization at finite-sample atoms if needed. The alternative Gaussian limit therefore gives power $\Phi(\sqrt{2\mathcal I_\infty}-z_{1-\alpha})$. Since $\mathcal I_n\to \mathcal I_\infty$, this equals $\Phi(\sqrt{2\mathcal I_n}-z_{1-\alpha})+o(1)$. When $D_{\rm KL}(\pi_t\Vert\boldsymbol P_t\otimes\mu)=\beta H(\boldsymbol P_t)$ almost surely under $H_1$ at every position, taking expectations and summing gives $\mathcal I_n=\beta\mathcal H_n$, yielding the second expression. ◻

*Proof of Theorem 6.* Under $H_0$, the increments $\omega_t(Y_t-\mu_0)$ have conditional mean zero and accumulated conditional variance $s_{0,n}^2$. Dividing their sum by $a_{0,n}$ gives limiting variance one and the assumed conditional Lindeberg condition. The martingale central limit theorem, followed by $s_{0,n}/a_{0,n}\to1$, yields the null limit \[27\].

Under $H_1$, write $\varepsilon_t=Y_t-\mathbb E_1(Y_t\mid\mathcal F_{t-1})$ and decompose the statistic as $$\begin{equation*}
 Z_n(Y;\boldsymbol\omega)
 =\Delta_n(\boldsymbol\omega)
 +\frac{\sum_t\omega_t\varepsilon_t}{s_{0,n}}.
\end{equation*}$$ The same theorem applied with $a_{1,n}$ gives a centered Gaussian limit with variance $\tau^2$. Slutsky’s theorem and $\Delta_n\to\delta$ then give $N(\delta,\tau^2)$. Its upper-tail probability at $z_{1-\alpha}$ is the stated power. Finally, Cauchy–Schwarz bounds $\sum_t\omega_td_t$ by $\|\boldsymbol\omega\|_2\|\boldsymbol d\|_2$, with equality when $\boldsymbol\omega$ is proportional to $\boldsymbol d$. If every $d_t=0$, all nonzero weight vectors give zero drift. ◻

*Proof of Theorem 6.* At a fixed position and history, let $V_t(I)$ be the largest mean standardized Gumbel value over couplings with KL divergence at most $I$. Mixing feasible couplings shows that $V_t$ is concave, and independence gives $V_t(0)=0$. To identify the other endpoint, let $B_t$ maximize $\log P_{t,b}^{\rm blk}+Z_{t,b}$. The Gumbel-max identity gives $\mathbb E\max_b(\log P_{t,b}^{\rm blk}+Z_{t,b})=\gamma$ and $B_t\sim\boldsymbol P_t^{\rm blk}$, so $\mathbb EZ_{t,B_t}=\gamma+H(\boldsymbol P_t^{\rm blk})$. This deterministic coupling has KL divergence $H(\boldsymbol P_t^{\rm blk})$ and mean standardized value $\sqrt6H(\boldsymbol P_t^{\rm blk})/\pi$. Concavity between the two endpoints therefore gives $V_t(I)\geq\sqrt6I/\pi$ for $0\leq I\leq H(\boldsymbol P_t^{\rm blk})$. The assumed constrained optimizer attains $V_t(I)$. A KL-regularized optimizer also attains this value at its achieved KL budget, since a better feasible score would improve the regularized objective. Substituting $I=\beta H(\boldsymbol P_t)$ and summing the weighted positionwise shifts proves the bound. Cauchy–Schwarz shows that its right-hand side is maximized by $\omega_t\propto H(\boldsymbol P_t)$. ◻

## G.7 Speculative sampling guarantees

*Proof of Theorem 7.* Fix the keyed pseudorandom values at each position. For every preceding text $w_{<t}$, $\boldsymbol Q_t^{\rm d}(\cdot\mid w_{<t},\xi_t^{\rm d})$ and $\boldsymbol Q_t^{\rm t}(\cdot\mid w_{<t},\xi_t^{\rm t})$ are then fixed token distributions. They therefore define a draft model and a target model to which block verification can be applied. Algorithm 3 samples from the former and uses both in (28)–(30). With the independent sampling randomness in Theorem 5, Sun et al. \[78\] gives the target sequence distribution on the right-hand side of (31). ◻

*Proof of Theorem 2.* For a fixed text $w_{1:n}$, taking expectations on both sides of (31) gives $$\begin{align*}
        \mathbb{P}_{\rm SD}(W_{1:n}=w_{1:n})
        &=\mathbb E_{\Xi_{1:n}^{\rm t}}\prod_{t=1}^nQ_t^{\rm t}(w_t\mid w_{<t},\Xi_t^{\rm t})\\
        &=\prod_{t=1}^n\mathbb E_{\Xi_t^{\rm t}}Q_t^{\rm t}(w_t\mid w_{<t},\Xi_t^{\rm t})\\
        &=\prod_{t=1}^nP_t^{\rm t}(w_t\mid w_{<t}).
\end{align*}$$ The second equality uses independence across positions, since $w_{1:n}$ is fixed. The last uses the assumed single-position unbiasedness of the watermarked target distributions. ◻

*Proof of Theorem 3.* By Theorem 7, dividing the probability of $w_{1:t}=(w_{<t},w)$ by that of $w_{<t}$ gives $$\mathbb{P}_{\rm SD}(W_t=w\mid W_{<t}=w_{<t},\Xi_{1:t}^{\rm d}=\xi_{1:t}^{\rm d},\Xi_{1:t}^{\rm t}=\xi_{1:t}^{\rm t})
=Q_t^{\rm t}(w\mid w_{<t},\xi_t^{\rm t}).$$ The two conditional distributions therefore have the same entropy. This holds for every choice of $\xi_{1:t}^{\rm d}$, since the right-hand side does not depend on the draft pseudorandom values. Taking expectations over the pseudorandomness conditional on $W_{<t}=w_{<t}$ also gives the same average retained entropy. Independence across positions ensures that conditioning on $W_{<t}=w_{<t}$ does not change the distribution of $\Xi_t^{\rm t}$. ◻

## References

[1] Scott Aaronson. Watermarking of large language models. <https://simons.berkeley.edu/talks/scott-aaronson-ut-austin-openai-2023-08-17>, August 2023.

[2] Jason Altschuler, Jonathan Weed, and Philippe Rigollet. Near-linear time approximation algorithms for optimal transport via sinkhorn iteration. In *Advances in Neural Information Processing Systems*, volume 30, 2017.

[3] Jose H. Blanchet, T. Tony Cai, Xiang Li, Hao Liu, Qi Long, and Weijie J. Su. Optimal watermark localization in mixed-source large language model texts. *arXiv preprint arXiv:2608.14906*, 2026.

[4] Soham Bonnerjee, Subhrajyoty Roy, and Sayar Karmakar. Fast segmentation of watermarked texts from large language models through an epidemic change-point framework. *arXiv preprint arXiv:2509.21160*, 2025. URL <https://arxiv.org/abs/2509.21160>.

[5] T Tony Cai, Xiang Li, Qi Long, Weijie J Su, and Garrett G Wen. Optimal detection for language watermarks with pseudorandom collision. *arXiv preprint arXiv:2510.22007*, 2025.

[6] Zhongze Cai, Shang Liu, Hanzhao Wang, Huaiyang Zhong, and Xiaocheng Li. Towards better statistical understanding of watermarking LLMs. *Journal of the American Statistical Association*, 121 (553): 247–258, 2026. .

[7] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318*, 2023. .

[8] Ruibo Chen, Yihan Wu, Junfeng Guo, and Heng Huang. Improved unbiased watermark for large language models. In *Annual Meeting of the Association for Computational Linguistics*, pages 20587–20601, Vienna, Austria, July 2025. Association for Computational Linguistics. . URL <https://aclanthology.org/2025.acl-long.1005/>.

[9] Xuyang Chen, Xiang Li, Yangxinyu Xie, and Qi Long. Selective disclosure watermarking for large language models. In *International Conference on Machine Learning*, 2026.

[10] Miranda Christ and Sam Gunn. Pseudorandom error-correcting codes. In *Annual International Cryptology Conference*, pages 325–347. Springer, 2024.

[11] Miranda Christ, Sam Gunn, and Or Zamir. Undetectable watermarks for language models. In *Conference on Learning Theory*, pages 1125–1139. PMLR, 2024.

[12] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. . *arXiv preprint arXiv:2110.14168*, 2021. URL <https://arxiv.org/abs/2110.14168>.

[13] Roberto Cominetti and Jaime San Martín. Asymptotic analysis of the exponential penalty trajectory in linear programming. *Mathematical Programming*, 67: 169–187, 1994. .

[14] Thomas M. Cover and Joy A. Thomas. *Elements of Information Theory*. Wiley, Hoboken, NJ, 2nd edition, 2006.

[15] Marco Cuturi. Sinkhorn distances: Lightspeed computation of optimal transport. In *Advances in Neural Information Processing Systems*, volume 26. Curran Associates, Inc., 2013.

[16] Datacurve. : Measuring frontier coding agents on original, long-horizon engineering tasks. Benchmark, version 1.1, 2026. URL <https://deepswe.datacurve.ai/>.

[17] Sumanth Dathathri, Abigail See, Sumedh Ghaisas, Po-Sen Huang, Rob McAdam, Johannes Welbl, Vandana Bachani, Alex Kaskasoli, Robert Stanforth, Tatiana Matejovicova, et al. Scalable watermarking for identifying large language model outputs. *Nature*, 634 (8035): 818–823, 2024. .

[18] Arnaud Dessein, Nicolas Papadakis, and Jean-Luc Rouas. Regularized optimal transport and the rot mover’s distance. *Journal of Machine Learning Research*, 19 (15): 1–53, 2018.

[19] Simone Di Marino and Augusto Gerolin. Optimal transport losses and Sinkhorn algorithm with general convex regularization. *arXiv preprint arXiv:2007.00976*, 2020.

[20] Stephan Eckstein and Marcel Nutz. Convergence rates for regularized optimal transport via quantization. *Mathematics of Operations Research*, 49 (2): 1223–1240, 2024. .

[21] European Commission. Guidelines on transparency obligations for providers and deployers of AI systems, July 2026. URL <https://digital-strategy.ec.europa.eu/en/library/guidelines-transparency-obligations-providers-and-deployers-ai-systems>. Published 20 July 2026. Guidance on Article 50 of the AI Act.

[22] Angela Fan, Yacine Jernite, Ethan Perez, David Grangier, Jason Weston, and Michael Auli. . *arXiv preprint arXiv:1907.09190*, 2019. URL <https://arxiv.org/abs/1907.09190>.

[23] Pierre Fernandez, Antoine Chaffin, Karim Tit, Vivien Chappelier, and Teddy Furon. Three bricks to consolidate watermarks for large language models. In *IEEE International Workshop on Information Forensics and Security*, pages 91–99. IEEE, 2023.

[24] Jiayi Fu, Xuandong Zhao, Ruihan Yang, Yuansen Zhang, Jiangjie Chen, and Yanghua Xiao. umbelSoft: Diversified language model watermarking via the GumbelMax-trick. In *Annual Meeting of the Association for Computational Linguistics*, pages 5791–5808, Bangkok, Thailand, August 2024. Association for Computational Linguistics. .

[25] Atefeh Gilani, Sajani Vithana, Carol Xuan Long, Oliver Kosut, Lalitha Sankar, and Flavio P. Calmon. : Distortion-free multi-byte LLM watermark via optimal transport. *arXiv preprint arXiv:2602.07235*, 2026. URL <https://arxiv.org/abs/2602.07235>.

[26] Thibaud Gloaguen, Robin Staab, Nikola Jovanović, and Martin Vechev. A unified framework for LLM watermarks. *arXiv preprint arXiv:2602.06754*, 2026. URL <https://arxiv.org/abs/2602.06754>.

[27] Peter Hall and Christopher C. Heyde. *Martingale Limit Theory and Its Application*. Academic Press, New York, 1980.

[28] Haiyun He, Yepeng Liu, Ziqiao Wang, Yongyi Mao, and Yuheng Bu. Theoretically grounded framework for LLM watermarking: A distribution-adaptive approach. In *Advances in Neural Information Processing Systems*, volume 38, pages 114528–114564, 2025.

[29] Weiqing He, Xiang Li, Tianqi Shang, Li Shen, Weijie J. Su, and Qi Long. On the empirical power of goodness-of-fit tests in watermark detection. In *Advances in Neural Information Processing Systems*, volume 38, 2025.

[30] Weiqing He, Xiang Li, Li Shen, Weijie Su, and Qi Long. Improving the trade-off between watermark strength and speculative sampling efficiency for language models. In *International Conference on Learning Representations*, 2026.

[31] Rebecca Soskin Hicks, Mikhail Trofimov, Dominick Lim, Rahul K. Arora, Foivos Tsimpourlas, Preston Bowman, Michael Sharman, Chi Tong, Kavin Karthik, Arnav Dugar, Akshay Jagadeesh, Khaled Saab, Johannes Heidecke, Ashley Alexander, Nate Gross, and Karan Singhal. : Evaluating large language models on real clinician chats. Technical report, OpenAI, 2026. URL <https://cdn.openai.com/dd128428-0184-4e25-b155-3a7686c7d744/HealthBench-Professional.pdf>.

[32] Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes, and Yejin Choi. The curious case of neural text degeneration. In *International Conference on Learning Representations*, 2020.

[33] Abe Hou, Jingyu Zhang, Tianxing He, Yichen Wang, Yung-Sung Chuang, Hongwei Wang, Lingfeng Shen, Benjamin Van Durme, Daniel Khashabi, and Yulia Tsvetkov. : A semantic watermark with paraphrastic robustness for text generation. In *Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, volume 1, pages 4067–4082, 2024.

[34] Zhengmian Hu and Heng Huang. Accelerated speculative sampling based on tree Monte Carlo. In *International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 19216–19251. PMLR, 2024. URL <https://proceedings.mlr.press/v235/hu24f.html>.

[35] Zhengmian Hu and Heng Huang. Inevitable trade-off between watermark strength and speculative sampling efficiency for language models. In *Advances in Neural Information Processing Systems*, 2024.

[36] Zhengmian Hu, Lichang Chen, Xidong Wu, Yihan Wu, Hongyang Zhang, and Heng Huang. Unbiased watermark for large language models. In *International Conference on Learning Representations*, volume 2024, pages 45408–45436, 2024. URL <https://openreview.net/forum?id=uWVC5FVidc>.

[37] Baihe Huang, Banghua Zhu, Hanlin Zhu, Jason Lee, Jiantao Jiao, and Michael Jordan. Towards optimal statistical watermarking. In *Socially Responsible Language Modelling Research*, 2023. URL <https://openreview.net/forum?id=Fc2FaS9mYJ>.

[38] Baihe Huang, Eric Xu, Kannan Ramchandran, Jiantao Jiao, and Michael I Jordan. Towards anytime-valid statistical watermarking. *arXiv preprint arXiv:2602.17608*, 2026.

[39] Jiahao Huo, Shuliang Liu, Bin Wang, Junyan Zhang, Yibo Yan, Aiwei Liu, Xuming Hu, and Mingxun Zhou. : Towards robust and distortion-free semantic-level watermarking with channel constraints. In *International Conference on Learning Representations*, 2026. URL <https://proceedings.iclr.cc/paper_files/paper/2026/hash/2d8911db9ecedf866015091b28946e15-Abstract-Conference.html>.

[40] Mingjia Huo, Sai Ashish Somayajula, Youwei Liang, Ruisi Zhang, Farinaz Koushanfar, and Pengtao Xie. Token-specific watermarking with enhanced detectability and semantic coherence for large language models. In *International Conference on Machine Learning*, 2024.

[41] Wenlong Ji, Weizhe Yuan, Emily Getzen, Kyunghyun Cho, Michael I. Jordan, Song Mei, Jason Weston, Weijie J. Su, Jing Xu, and Linjun Zhang. An overview of large language models for statisticians. *The American Statistician*, 2026. . URL <https://doi.org/10.1080/00031305.2026.2657480>.

[42] John Kirchenbauer, Jonas Geiping, Yuxin Wen, Jonathan Katz, Ian Miers, and Tom Goldstein. A watermark for large language models. In *International Conference on Machine Learning*, volume 202, pages 17061–17084, 2023.

[43] John Kirchenbauer, Jonas Geiping, Yuxin Wen, Manli Shu, Khalid Saifullah, Kezhi Kong, Kasun Fernando, Aniruddha Saha, Micah Goldblum, and Tom Goldstein. On the reliability of watermarks for large language models. In *International Conference on Learning Representations*, 2024.

[44] Rohith Kuditipudi, John Thickstun, Tatsunori Hashimoto, and Percy Liang. Robust distortion-free watermarks for language models. *Transactions on Machine Learning Research*, 2024. ISSN 2835-8856. URL <https://openreview.net/forum?id=FpaCL1MO2C>.

[45] Solomon Kullback and Richard A. Leibler. On information and sufficiency. *The Annals of Mathematical Statistics*, 22 (1): 79–86, 1951. .

[46] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning*, volume 202 of *Proceedings of Machine Learning Research*, pages 19274–19286. PMLR, 2023. URL <https://proceedings.mlr.press/v202/leviathan23a.html>.

[47] Junlong Li, Wenshuo Zhao, Jian Zhao, Weihao Zeng, Haoze Wu, Xiaochen Wang, Rui Ge, Yuxuan Cao, Yuzhen Huang, Wei Liu, Junteng Liu, Zhaochen Su, Yiyang Guo, Fan Zhou, Lueyang Zhang, Juan Michelini, Xingyao Wang, Xiang Yue, Shuyan Zhou, Graham Neubig, and Junxian He. The tool decathlon: Benchmarking language agents for diverse, realistic, and long-horizon task execution. In *International Conference on Learning Representations*, 2026. URL <https://openreview.net/forum?id=z53s5p0qhf>.

[48] Xiang Li, Feng Ruan, Huiyuan Wang, Qi Long, and Weijie J Su. A statistical framework of watermarks for large language models: Pivot, detection efficiency and optimal rules. *The Annals of Statistics*, 53 (1): 322–351, 2025. .

[49] Xiang Li, Garrett G. Wen, Weiqing He, Jiayuan Wu, Qi Long, and Weijie J. Su. Optimal estimation of watermark proportions in hybrid AI-human texts. *arXiv preprint arXiv:2506.22343*, 2025.

[50] Xiang Li, Feng Ruan, Huiyuan Wang, Qi Long, and Weijie J. Su. Robust detection of watermarks for large language models under human edits. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 88 (2): 491–515, 2026. .

[51] Xiaoyu Li, Zheng Gao, Xiaoyan Feng, Jiaojiao Jiang, Yulei Sui, and Jiankun Hu. Watermark forensics for generative models: An information-theoretic perspective. *arXiv preprint arXiv:2607.13003*, 2026. URL <https://arxiv.org/abs/2607.13003>.

[52] Xingchi Li, Guanxun Li, and Xianyang Zhang. Segmenting watermarked texts from language models. In *Advances in Neural Information Processing Systems*, 2024.

[53] Jiacheng Liang, Zian Wang, Lauren Hong, Shouling Ji, and Ting Wang. Watermark under fire: A robustness evaluation of LLM watermarking. In *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*, 2025. URL <https://arxiv.org/abs/2411.13425>.

[54] Aiwei Liu, Leyi Pan, Yijian Lu, Jingjing Li, Xuming Hu, Xi Zhang, Lijie Wen, Irwin King, Hui Xiong, and Philip S. Yu. A survey of text watermarking in the era of large language models. *ACM Computing Surveys*, 57 (2), 2024. .

[55] Yepeng Liu and Yuheng Bu. Adaptive text watermark for large language models. In *International Conference on Machine Learning*, 2024.

[56] Carol Xuan Long, Dor Tsur, Claudio Mayrink Verdun, Hsiang Hsu, Haim Permuter, and Flavio P Calmon. Optimized couplings for watermarking large language models. In *IEEE International Symposium on Information Theory*, pages 1–6. IEEE, 2025. .

[57] Chris J Maddison, Daniel Tarlow, and Tom Minka. A\* sampling. In *Advances in Neural Information Processing Systems*, volume 27, 2014.

[58] Gonzalo Mena, David Belanger, Scott Linderman, and Jasper Snoek. Learning latent permutations with Gumbel–Sinkhorn networks. In *International Conference on Learning Representations*, 2018. URL <https://openreview.net/forum?id=Byt3oJ-0W>.

[59] Driss Mentagui. Robust optimization: Stabilization methods and well-posedness in mathematical programming and saddle point problems. *Serdica Mathematical Journal*, 44 (3–4): 243–302, 2018. URL <https://www.math.bas.bg/serdica/2018/2018-243-302.pdf>.

[60] George A. Miller. : A lexical database for english. *Communications of the ACM*, 38 (11): 39–41, 1995. .

[61] Marcel Nutz. Introduction to entropic optimal transport, 2022. URL <https://www.math.columbia.edu/~mnutz/docs/EOT_lecture_notes.pdf>. Lecture notes, Columbia University. Version of December 5, 2022.

[62] OpenAI. : Long context multiple needle in a haystack benchmark. Dataset, 2025. URL <https://huggingface.co/datasets/openai/mrcr>.

[63] OpenAI. , 2025. URL <https://openai.com/index/gpt-oss-model-card/>.

[64] OpenAI. system card. Technical report, OpenAI, July 2026. URL <https://deploymentsafety.openai.com/gpt-5-6>.

[65] OpenAI. system card. Technical report, OpenAI, September 2026. URL <https://deploymentsafety.openai.com/gpt-6-astra>.

[66] Fabio Petroni, Aleksandra Piktus, Angela Fan, Patrick Lewis, Majid Yazdani, Nicola De Cao, James Thorne, Yacine Jernite, Vladimir Karpukhin, Jean Maillard, Vassilis Plachouras, Tim Rocktäschel, and Sebastian Riedel. : a benchmark for knowledge intensive language tasks. In *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pages 2523–2544, 2021. . URL <https://aclanthology.org/2021.naacl-main.200/>.

[67] Gabriel Peyré and Marco Cuturi. Computational optimal transport: With applications to data science. *Foundations and Trends in Machine Learning*, 11 (5-6): 355–607, 2019. .

[68] Julien Piet, Chawin Sitawarin, Vivian Fang, Norman Mu, and David A. Wagner. Mark my words: Analyzing and evaluating language model watermarks. In *IEEE Conference on Secure and Trustworthy Machine Learning*, pages 68–91. IEEE, 2025.

[69] Matt Post. A call for clarity in reporting BLEU scores. In *Proceedings of the Third Conference on Machine Translation: Research Papers*, pages 186–191, Belgium, Brussels, October 2018. Association for Computational Linguistics. . URL <https://aclanthology.org/W18-6319/>.

[70] Qwen Team. and Qwen3-0.6B model cards. <https://huggingface.co/Qwen/Qwen3-8B>, 2025. Draft model: <https://huggingface.co/Qwen/Qwen3-0.6B>. Accessed 5 November 2026.

[71] Qwen Team. model card. <https://huggingface.co/Qwen/Qwen3.5-27B>, 2026. Accessed 23 September 2026.

[72] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. . *arXiv preprint arXiv:2311.12022*, 2023. URL <https://arxiv.org/abs/2311.12022>.

[73] Tom Sander, Hongyan Chang, Sylvestre-Alvise Rebuffi, Tomáš Souček, Tuan Tran, Valeriu Lacatusu, Alexandre Mourachko, Surya Parimi, Christophe Ropers, Rashel Moritz, Vanessa Stark, Hady Elsahar, and Pierre Fernandez. : A localized LLM watermark for provenance & distillation protection. *arXiv preprint arXiv:2605.12456v2*, 2026. URL <https://arxiv.org/abs/2605.12456v2>.

[74] Filippo Santambrogio. *Optimal Transport for Applied Mathematicians: Calculus of Variations, PDEs, and Modeling*, volume 87 of *Progress in Nonlinear Differential Equations and Their Applications*. Birkhäuser, Cham, 2015. .

[75] Bernhard Schmitzer. Stabilized sparse scaling algorithms for entropy regularized transport problems. *SIAM Journal on Scientific Computing*, 41 (3): A1443–A1481, 2019. .

[76] N. Smirnov. Table for estimating the goodness of fit of empirical distributions. *The Annals of Mathematical Statistics*, 19 (2): 279–281, 1948. .

[77] Weijie Su, Ruodu Wang, and Zinan Zhao. Online LLM watermark detection via e-processes. *arXiv preprint arXiv:2602.14286*, 2026. URL <https://arxiv.org/abs/2602.14286>.

[78] Ziteng Sun, Uri Mendlovic, Yaniv Leviathan, Asaf Aharoni, Jae Hun Ro, Ahmad Beirami, and Ananda Theertha Suresh. Block verification accelerates speculative decoding. In *International Conference on Learning Representations*, 2025.

[79] Bahar Taşkesen, Soroosh Shafieezadeh-Abadeh, and Daniel Kuhn. Semi-discrete optimal transport: hardness, regularization and numerical solution. *Mathematical Programming*, 199: 1033–1106, 2023. .

[80] Dávid Terjék and Diego González-Sánchez. Optimal transport with $f$-divergence regularization and generalized Sinkhorn algorithm. In Gustau Camps-Valls, Francisco J. R. Ruiz, and Isabel Valera, editors, *International Conference on Artificial Intelligence and Statistics*, volume 151 of *Proceedings of Machine Learning Research*, pages 5135–5165. PMLR, March 2022.

[81] Dor Tsur, Carol Long, Claudio Mayrink Verdun, Sajani Vithana, Hsiang Hsu, Richard Chen, Haim Permuter, and Flavio Calmon. : Distortion-free LLM watermarks for low-entropy distributions. In *Advances in Neural Information Processing Systems*, volume 38, pages 118653–118705. Curran Associates, Inc., 2025. .

[82] Aad W Van der Vaart. *Asymptotic Statistics*, volume 3. Cambridge University Press, 1998.

[83] Cédric Villani. *Optimal Transport: Old and New*, volume 338 of *Grundlehren der Mathematischen Wissenschaften*. Springer, Berlin, Heidelberg, 2009. .

[84] Jonathan Weed. An explicit analysis of the entropic penalty in linear programming. In *Proceedings of the 31st Conference on Learning Theory*, volume 75 of *Proceedings of Machine Learning Research*, pages 1841–1855. PMLR, 2018. URL <https://proceedings.mlr.press/v75/weed18a.html>.

[85] Jason Wei, Zhiqiang Sun, Spencer Papay, Scott McKinney, Jeffrey Han, Isa Fulford, Hyung Won Chung, Alex Tachard Passos, William Fedus, and Amelia Glaese. : A simple yet challenging benchmark for browsing agents. Technical report, OpenAI, 2025. URL <https://cdn.openai.com/pdf/5e10f4ab-d6f7-442e-9508-59515c65e35d/browsecomp.pdf>.

[86] Edwin B. Wilson. Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22 (158): 209–212, 1927. .

[87] Yihan Wu, Zhengmian Hu, Junfeng Guo, Hongyang Zhang, and Heng Huang. A resilient and accessible distribution-preserving watermark for large language models. In *International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 53443–53470, 2024.

[88] Tianbao Xie, Danyang Zhang, Jixuan Chen, Xiaochuan Li, Siheng Zhao, Ruisheng Cao, Toh Jing Hua, Zhoujun Cheng, Dongchan Shin, Fangyu Lei, Yitao Liu, Yiheng Xu, Shuyan Zhou, Silvio Savarese, Caiming Xiong, Victor Zhong, and Tao Yu. : Benchmarking multimodal agents for open-ended tasks in real computer environments. In *Advances in Neural Information Processing Systems*, volume 37, 2024. URL <https://arxiv.org/abs/2404.07972>.

[89] Yangxinyu Xie, Xiang Li, Tanwi Mallick, Weijie Su, and Ruixun Zhang. Debiasing watermarks for large language models via maximal coupling. *Journal of the American Statistical Association*, 120 (551): 1424–1436, 2025. .

[90] Jiahao Xu, Rui Hu, Olivera Kotevska, and Zikai Zhang. ark: Reliable multi-bit watermarking for LLM-generated texts. In *Annual Meeting of the Association for Computational Linguistics*, pages 14747–14763, San Diego, California, United States, 2026. Association for Computational Linguistics. . URL <https://aclanthology.org/2026.acl-long.672/>.

[91] Shunyu Yao, Noah Shinn, Pedram Razavi, and Karthik Narasimhan. : A benchmark for tool-agent-user interaction in real-world domains. *arXiv preprint arXiv:2406.12045*, 2024. URL <https://arxiv.org/abs/2406.12045>.

[92] KiYoon Yoo, Wonhyuk Ahn, Jiho Jang, and Nojun Kwak. Robust multi-bit natural language watermarking through invariant features. In *Annual Meeting of the Association for Computational Linguistics*, 2023.

[93] Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, Ge Zhang, Huan Sun, Yu Su, Wenhu Chen, and Graham Neubig. : A more robust multi-discipline multimodal understanding benchmark. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 15134–15186, 2025. . URL <https://aclanthology.org/2025.acl-long.736/>.

[94] Hanlin Zhang, Benjamin L Edelman, Danilo Francati, Daniele Venturi, Giuseppe Ateniese, and Boaz Barak. Watermarks in the sand: Impossibility of strong watermarking for language models. In *International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 58851–58880. PMLR, 2024.

[95] Xuandong Zhao, Prabhanjan Vijendra Ananth, Lei Li, and Yu-Xiang Wang. Provable robust watermarking for AI-generated text. In *International Conference on Learning Representations*, 2024.

[96] Xuandong Zhao, Sam Gunn, Miranda Christ, Jaiden Fairoze, Andres Fabrega, Nicholas Carlini, Sanjam Garg, Sanghyun Hong, Milad Nasr, Florian Tramer, Somesh Jha, Lei Li, Yu-Xiang Wang, and Dawn Song. : Watermarking for AI-generated content. In *IEEE Symposium on Security and Privacy*, 2025. URL <https://arxiv.org/abs/2411.18479>.

[97] Xuandong Zhao, Chenwen Liao, Yu-Xiang Wang, and Lei Li. Efficiently identifying watermarked segments in mixed-source texts. In *Annual Meeting of the Association for Computational Linguistics*, pages 6304–6316, Vienna, Austria, July 2025. Association for Computational Linguistics. .

[98] Yaoming Zhu, Sidi Lu, Lei Zheng, Jiaxian Guo, Weinan Zhang, Jun Wang, and Yong Yu. Texygen: A benchmarking platform for text generation models. In *International ACM SIGIR Conference on Research and Development in Information Retrieval*, pages 1097–1100. ACM, 2018. .

[^1]: This assumption means that, when the key is drawn randomly from its prescribed distribution, distinct contexts generate independent draws, while repeated contexts reuse the same values. The partition, cost table and column selection use distinct input labels in the keyed pseudorandom construction, so their outputs are treated as mutually independent under this idealization. See Theorem 2.

[^2]: All logarithms are natural, and we use the convention $0\log 0=0$.

[^3]: Lower semicontinuity means $f(r)\leq\liminf_{k\to\infty}f(r_k)$ for every sequence $r_k\to r$ in $[0,\infty)$.

[^4]: At zero-probability entries, $f'$ denotes the right derivative. Such entries cannot occur if $f'(0+)=-\infty$.

[^5]: The unique minimizer is exactly $\pi^{\rm TS}$ with the specified mixing probability $p_{\rm mix}$, since the objective in (6) equals $D_{\mathrm{KL}}\!\left(\pi\middle\|\pi^{\rm TS}\right)+H(\boldsymbol P)$ in the TextSeal construction.

[^6]: The paper also evaluates a tilted version that further favors low-cost tokens and generally biases the NTP distribution. Here we consider only the unbiased, untilted version.

[^7]: This is because replacing $c_{wj}$ by $c_{wj}+a_w+b_j$ adds $\sum_{w,j}\pi(w,j)(a_w+b_j)
        =\sum_wP_wa_w+\sum_j\mu_jb_j$ to the objective, which does not depend on the coupling $\pi$.
