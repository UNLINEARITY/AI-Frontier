---
id: mistral:timestral
title: Timestral
source_url: https://arxiv.org/abs/2610.37585v1
source_sha256: 1dc50fa5783a0c18073af041192325a59eb0af3a9e9860ebcaa887c7f0280b29
arxiv_id: 2610.37585
arxiv_version: v1
arxiv_eprint_sha256: 8d8e6e803ebf443104d09ef4e868898765335cd6b870924e9aa3212434d12f3a
arxiv_main_tex: neurips_2026.tex
---
# Timestral

**Abstract**

We introduce **Timestral**, a family of four time series foundation models for probabilistic forecasting, with 5M, 28M, 123M, and 209M parameters. Timestral sets a new state of the art on GIFT-Eval, TIME, and fev-bench, where Timestral-209M and Timestral-123M take the top two places on every metric. We achieve this with three ingredients: Decoupled Horizon Forecasting (DHF), which separates prediction tokens from the causally encoded context, so that longer horizons are trained without masking context and each observed value is both a forecast target and context for later forecasts; a covariate framework that natively supports known-future covariates within a causal architecture; and a two-stage pipeline that pretrains exclusively on a diverse, large-scale synthetic corpus before post-training on a mix of real and synthetic data with extended context. This report describes the model design and its benchmark results. Weights for all four models are available on Hugging Face[^1] and inference code on GitHub[^2].

![image](images/b32ac6f009107950d7dc3d23a18aa5a5ff86482e33e6f363045fb438d72eff2e.webp)

**Webpage:** [<span style="color: blue">`https://mistral.ai/news/timestral`</span>](https://mistral.ai/news/timestral)

# 1 Introduction

![](images/f401f87ea8c9060f8b5f4d3533f7a540e17d38eab2f6d2060f1824569697015a.webp)

Figure 1: Forecast error against parameter count on GIFT-Eval, TIME, and fev-bench (lower is better; fev-bench skill scores are shown as one minus the skill score). The dashed and solid curves show the Pareto fronts without and with Timestral, respectively. All four Timestral models lie on the Pareto front across the six panels.

<span data-acronym-label="tsfm" data-acronym-form="plural+short">tsfms</span> enable forecasting across datasets and domains without retraining. By training on large collections of real and synthetic time series, these models provide a shared alternative to fitting a separate model for each forecasting problem \[3, 8\]. Recent advances have improved forecast accuracy, demonstrated gains from scaling, and extended support to multivariate series and external covariates \[15, 4, 23, 19\]. These developments place increasing importance on how models use the information available at each forecast origin and on the training distributions that support this use.

Bidirectional encoder-only models such as Chronos-2 and Falcon-2.0 \[4, 34\] sample a context length and a horizon length for each training example, so each forward pass covers a single combination of the two. Causal decoder-only models instead forecast from every position of a sequence and thus cover many context lengths in one forward pass. To also cover multiple horizon lengths, recent causal models are trained to forecast several patches ahead directly rather than autoregressively. <span data-acronym-label="cpm" data-acronym-form="singular+short">cpm</span>, used in TiRex, Toto-2.0, and TimesFM-3 \[5, 15, 14\], achieves this by masking spans of the input sequence. The masked observations, however, are then also unavailable as context for later forecasts in the same training sequence, coupling the horizon distribution to full-patch context masking. Known-future covariates pose a second challenge: their future values must be accessible to forecasts, while future target values must remain hidden.

We introduce **Timestral**, a family of four foundation models for probabilistic univariate, multivariate, and covariate-informed time series forecasting, with 5M, 28M, 123M, and 209M parameters. All four models share the same architecture and training recipe, offering a range of trade-offs between forecast accuracy and inference cost. Timestral addresses the coupling of horizons and context masking through <span data-acronym-label="dhf" data-acronym-form="singular+short">dhf</span>, which separates causal context representations from learned prediction tokens, and the covariate challenge through a role-aware covariate framework that integrates known-future information while preserving target causality. The models are pretrained on a synthetic corpus of univariate signals and structured multivariate dependencies, then post-trained on a mixture of real and synthetic data with extended context. Timestral-209M sets a new state of the art in forecasting performance on GIFT-Eval, TIME, and fev-bench. As shown in Fig. 1, all four Timestral models lie on the Pareto front for all benchmark metrics. Timestral-123M already outperforms every other model shown, including models with billions of parameters.

This report presents the released Timestral models, their benchmark results, and the main design choices behind them:

- **<span data-acronym-label="dhf" data-acronym-form="singular+long">dhf</span>.** We introduce <span data-acronym-label="dhf" data-acronym-form="singular+short">dhf</span>, a forecasting formulation that separates missing observations from prediction tokens. <span data-acronym-label="dhf" data-acronym-form="singular+short">dhf</span> preserves observed values as context for later forecast origins within the same training sequence, allowing multiple forecast blocks to be supervised while controlling horizon sampling independently of artificial context masking.

- **Covariate conditioning within <span data-acronym-label="dhf" data-acronym-form="singular+abbrv">dhf</span>.** We integrate past-only and known-future covariates through explicit series roles and asymmetric attention. This enables prediction tokens to use known-future information at multiple forecast origins while preserving causality over target values.

- **A model family spanning accuracy and inference cost.** We release four model sizes, from 5M to 209M parameters. The 209M model ranks first on all reported metrics among the models compared on GIFT-Eval \[2\], TIME \[24\], and fev-bench \[28\].

# 2 Background

We first describe <span data-acronym-label="tsfm" data-acronym-form="plural+short">tsfms</span> within the framework of <span data-acronym-label="pfn" data-acronym-form="plural+short">pfns</span>, which interprets forecasting as amortised posterior inference (Sec. 2.1). We then review how current <span data-acronym-label="tsfm" data-acronym-form="plural+short">tsfms</span> model dependencies across variates and over time, and the drawbacks that motivate the design of Timestral(Sec. 2.2).

## 2.1 Time Series Foundation Models as Prior-Data Fitted Networks

Synthetic data has become a standard ingredient of <span data-acronym-label="tsfm" data-acronym-form="singular+short">tsfm</span> training, and its share has generally grown. TimesFM mixes 20% synthetic series built from ARMA processes, seasonal patterns, trends, and steps \[8\]; Chronos samples 10% of its training series from KernelSynth, a Gaussian-process generator \[3\]; and TiRex draws about a third of its training series from an extended KernelSynth generator \[5\]. More recent models rely on synthetic data more heavily: 57.5% of Toto-2.0’s pretraining mix is generated with TempoPFN’s generators \[15\], and Chronos-2 learns its multivariate and covariate capabilities from synthetic data only, with a variant trained without any real data performing only slightly worse than the full model \[4\].

At the other end, time series <span data-acronym-label="pfn" data-acronym-form="plural+short">pfns</span> such as ForecastPFN, Mamba4Cast, TimePFN, and TempoPFN are trained exclusively on synthetic data \[9, 6, 30, 20\].

Timestral follows this direction: it is pretrained exclusively on synthetic data, and a significant part of our effort went into designing the generating processes. The <span data-acronym-label="pfn" data-acronym-form="singular+short">pfn</span> framework provides a principled view of this choice, in which the generators define a prior over processes and forecasting becomes approximate Bayesian inference under that prior.

Given the observed history $\mathbf{y}_{1:t}$ of the target variates (the context), the task is to produce forecasts $\hat{\mathbf{y}}_{t+1:t+H}$ for the next $H$ time steps. From a Bayesian perspective, a probabilistic forecast should follow the <span data-acronym-label="ppd" data-acronym-form="singular+short">ppd</span>. If the series is generated by an unknown process $f$ drawn from a prior $p(f)$, the <span data-acronym-label="ppd" data-acronym-form="singular+short">ppd</span> integrates over all processes consistent with the context, $$\begin{equation}
p(\mathbf{y}_{t+1:t+H} \mid \mathbf{y}_{1:t})
= \int p(\mathbf{y}_{t+1:t+H} \mid \mathbf{y}_{1:t}, f)\,
p(f \mid \mathbf{y}_{1:t})\, \mathrm{d}f.
\end{equation}$$ It accounts for both the noise of a given process and the uncertainty about which process generated the context. Covariates enter as further conditioning variables and are omitted for brevity.

<span data-acronym-label="pfn" data-acronym-form="plural+short">pfns</span> \[21\] learn to approximate the <span data-acronym-label="ppd" data-acronym-form="singular+short">ppd</span> during training: each training example draws a process $f \sim p(f)$ and a dataset from $f$, and the network predicts held-out values from the observed ones. In tabular <span data-acronym-label="pfn" data-acronym-form="plural+short">pfns</span> \[12, 13\], $f$ can be a random <span data-acronym-label="scm" data-acronym-form="singular+long">scm</span> that generates context rows of features and targets; the network then predicts the targets of further rows from their features. In time series <span data-acronym-label="pfn" data-acronym-form="plural+short">pfns</span>, $f$ generates a context $\mathbf{y}_{1:t}$ (optionally with covariates) and the network predicts its continuation $\mathbf{y}_{t+1:t+H}$ as in Eq. 1. When trained with the negative log-likelihood, the network’s optimal prediction is the <span data-acronym-label="ppd" data-acronym-form="singular+short">ppd</span>. The network thus amortises posterior inference over $f$: instead of fitting a model to each new series, it infers from the context which processes are plausible and approximates the <span data-acronym-label="ppd" data-acronym-form="singular+short">ppd</span> in a single forward pass.

<span data-acronym-label="tsfm" data-acronym-form="plural+short">tsfms</span> differ from this setting in two respects but admit the same interpretation. First, many recent <span data-acronym-label="tsfm" data-acronym-form="plural+short">tsfms</span> are trained with the pinball loss \[5, 4, 15\]. With the pinball loss, the optimal prediction is not the full <span data-acronym-label="ppd" data-acronym-form="singular+short">ppd</span> but its quantiles \[16\]: for each future time step and quantile level $\tau$, the network learns the $\tau$-quantile of the <span data-acronym-label="ppd" data-acronym-form="singular+short">ppd</span> at that time step. Second, their prior is not defined by synthetic generators alone: real series, viewed as draws from unknown processes, are also used, for example in continued training as in recent tabular <span data-acronym-label="pfn" data-acronym-form="plural+short">pfns</span> \[10\], so the full training data and its augmentations form the prior.

In this view, a <span data-acronym-label="tsfm" data-acronym-form="singular+short">tsfm</span> approximates the <span data-acronym-label="ppd" data-acronym-form="singular+short">ppd</span> under the prior defined by its training data. This prior determines which processes are plausible for a given context and thus how uncertain the forecasts are. A prior with too much unpredictable variability widens forecasts even for regular series, whereas one with too little makes the model overconfident. The composition of the training data is therefore a central design choice for <span data-acronym-label="tsfm" data-acronym-form="plural+short">tsfms</span>.

## 2.2 Time Series Foundation Model Architectures

#### Patch-based forecasting.

Following PatchTST \[22\], most modern <span data-acronym-label="tsfm" data-acronym-form="plural+short">tsfms</span> represent a time series as a sequence of non-overlapping patches \[8, 33, 4, 15, 14\]. Each patch $i$ of $P$ consecutive time steps of a target variate is mapped to a token embedding $\mathbf{v}_i$, reducing the token sequence length by a factor of $P$. A sequence-modelling backbone, such as a Transformer, state-space model, or <span data-acronym-label="rnn" data-acronym-form="singular+long">rnn</span>, processes these context tokens and computes patch-based representations $\mathbf{h}_j$ for the forecast horizon. A prediction head maps these representations back to time-step resolution, producing forecasts for future patch $j$. This is commonly a quantile head, which predicts conditional quantiles for each time step to represent forecast uncertainty \[4, 15\].

#### Multivariate forecasting and covariates.

Multivariate forecasting allows predictions for each target variate to depend on both its own history and the histories of other target variates. Covariates $\mathbf{x}_t$ provide additional inputs without themselves being forecast. Past-only covariates (patch embeddings $\mathbf{c}^{\mathrm{past}}_i$) supply historical values, while known-future covariates (patch embeddings $\mathbf{c}^{\mathrm{fut}}_i$) supply both historical values and values known in advance over the forecast horizon. Toto-2.0 and Chronos-2 use cross-variate attention to exchange information between variates at the same patch position. Toto-2.0 replaces temporal attention in its final Transformer block with variate attention, whereas Chronos-2 applies both temporal and variate attention in every Transformer block \[15, 4\]. Chronos-2 supports both covariate types within its group-attention formulation.

#### Bidirectional temporal modelling.

Bidirectional encoder-only models such as Chronos-2\[4\] and Falcon-2.0\[34\] process the observed context together with tokens at future prediction positions, without exposing future values of the target variates. Fig. 2 illustrates this construction with context embeddings $\mathbf{v}_0,\ldots,\mathbf{v}_3$ and prediction tokens $\mathbf{p}_4,\ldots,\mathbf{p}_6$. Bidirectional attention lets all positions exchange information; the prediction head maps the final representations at future positions to forecasts. Training on forecasts starting at different points in a series generally requires encoding each context separately, because bidirectional attention lets later observations influence earlier context representations.

#### Causal temporal modelling.

Causal temporal modelling restricts each context representation to values of target variates and past-only covariates at the current and preceding patch positions. Known-future covariate values may additionally be used beyond this cutoff. Causal decoder-only models such as TimesFM \[8\], Toto \[7\], and Timer \[18\] map the representation at each position to a forecast of the following patch (Fig. 2). Trained on fully observed sequences, a single forward pass thus provides a one-patch-ahead forecast from every position of the sequence, reusing the shared history instead of re-encoding it for each forecast. Patch-wise <span data-acronym-label="ar" data-acronym-form="singular+short">ar</span> inference extends the horizon by feeding decoded predictions back as inputs before predicting the next patch. <span data-acronym-label="ar" data-acronym-form="singular+short">ar</span> forecasting can estimate uncertainty over longer horizons by sampling multiple trajectories \[26\]. However, sampling multiple trajectories adds significant computational cost, and feeding predictions back into the model can compound errors \[1, 32\].

![](images/0dae23a43aaefc55f960eaa0c25f87bd100834b68d7eabfa07dd82157c98fd4b.webp)

Figure 2a: Bidirectional encoder-only model.

![](images/1af729c124d73209ec2a34e0356c12e8424768225de29f9057e15ede931495e4.webp)

Figure 2b: Causal decoder-only model.

<span>
Figure 2: Temporal information flow during training. Input tokens enter the Transformer after embedding; output tokens are final Transformer representations supplied to the prediction head. Only outputs used for forecasting are shown. The index of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒉</mi><mi>j</mi></msub><annotation encoding="application/x-tex">\mathbf{h}_j</annotation></semantics></math> denotes the forecast patch <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>j</mi><annotation encoding="application/x-tex">j</annotation></semantics></math>, and numbers above it give forecast distances in patches. (a) Context tokens <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="bold-italic">𝒗</mi><mn>0</mn></msub><mo>,</mo><mi>…</mi><mo>,</mo><msub><mi mathvariant="bold-italic">𝒗</mi><mn>3</mn></msub></mrow><annotation encoding="application/x-tex">\mathbf{v}_0,\ldots,\mathbf{v}_3</annotation></semantics></math> and prediction tokens <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="bold-italic">𝒑</mi><mn>4</mn></msub><mo>,</mo><mi>…</mi><mo>,</mo><msub><mi mathvariant="bold-italic">𝒑</mi><mn>6</mn></msub></mrow><annotation encoding="application/x-tex">\mathbf{p}_4,\ldots,\mathbf{p}_6</annotation></semantics></math> interact bidirectionally, producing <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="bold-italic">𝒉</mi><mn>4</mn></msub><mo>,</mo><msub><mi mathvariant="bold-italic">𝒉</mi><mn>5</mn></msub><mo>,</mo><msub><mi mathvariant="bold-italic">𝒉</mi><mn>6</mn></msub></mrow><annotation encoding="application/x-tex">\mathbf{h}_4,\mathbf{h}_5,\mathbf{h}_6</annotation></semantics></math> at the future positions. (b) Causal attention computes <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒉</mi><mrow><mi>i</mi><mo>+</mo><mn>1</mn></mrow></msub><annotation encoding="application/x-tex">\mathbf{h}_{i+1}</annotation></semantics></math> at position <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>i</mi><annotation encoding="application/x-tex">i</annotation></semantics></math> for one-patch-ahead forecasting. Normalisation, embedding, the prediction head, and denormalisation are omitted here and shown in Fig. 4.
</span>

#### <span data-acronym-label="cpm" data-acronym-form="singular+long">cpm</span>.

<span data-acronym-label="cpm" data-acronym-form="singular+short">cpm</span> trains models to forecast several future patches without feeding intermediate predictions back as inputs. First introduced in TiRex \[5\] and later adapted to Transformers in Toto-2.0\[15\], <span data-acronym-label="cpm" data-acronym-form="singular+short">cpm</span> masks consecutive input patches during training, teaching the model to forecast several patches ahead from the preceding context. A masked patch has all its values hidden from the model but remains in the input sequence as a token with embedding $\mathbf{m}_i$. A run of $r$ masked patches following a visible patch therefore allows forecasts up to $r+1$ patches ahead (Fig. 3).

![](images/82115125f35f2fb98f226920569039d9bb069f8ca547084c7586ed78f7e6f7ca.webp)

Figure 3a: Training.

![](images/e268b7505db0f2a79898bc4d93c966af8843cc6b1ccaa283aa687900ae93ac4a.webp)

Figure 3b: Forecasting.

<span>
Figure 3: Causal decoder-only model with <span data-acronym-label="cpm" data-acronym-form="singular+short">cpm</span>: training and forecasting, using the token-level convention of Fig. 2. Each output <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒉</mi><mi>j</mi></msub><annotation encoding="application/x-tex">\mathbf{h}_j</annotation></semantics></math> is computed at position <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>j</mi><mo>−</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">j-1</annotation></semantics></math> and passed to the prediction head for patch <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>j</mi><annotation encoding="application/x-tex">j</annotation></semantics></math>. (a) Masking patch <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2</mn><annotation encoding="application/x-tex">2</annotation></semantics></math> makes <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒉</mi><mn>3</mn></msub><annotation encoding="application/x-tex">\mathbf{h}_3</annotation></semantics></math> serve a two-patch-ahead forecast from the context ending at patch <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math>. After visible patch <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3</mn><annotation encoding="application/x-tex">3</annotation></semantics></math>, masked patches <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4</mn><annotation encoding="application/x-tex">4</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5</mn><annotation encoding="application/x-tex">5</annotation></semantics></math> allow forecasts for patches <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>4</mn><mo>,</mo><mn>5</mn><mo>,</mo><mn>6</mn></mrow><annotation encoding="application/x-tex">4,5,6</annotation></semantics></math> at distances <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>,</mo><mn>2</mn><mo>,</mo><mn>3</mn></mrow><annotation encoding="application/x-tex">1,2,3</annotation></semantics></math>. Their observed context contains patches <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0</mn><mo>,</mo><mn>1</mn><mo>,</mo><mn>3</mn></mrow><annotation encoding="application/x-tex">0,1,3</annotation></semantics></math>, but not masked patch <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2</mn><annotation encoding="application/x-tex">2</annotation></semantics></math>. (b) Context tokens <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="bold-italic">𝒗</mi><mn>0</mn></msub><mo>,</mo><mi>…</mi><mo>,</mo><msub><mi mathvariant="bold-italic">𝒗</mi><mn>3</mn></msub></mrow><annotation encoding="application/x-tex">\mathbf{v}_0,\ldots,\mathbf{v}_3</annotation></semantics></math> followed by <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="bold-italic">𝒎</mi><mn>4</mn></msub><mo>,</mo><mi>…</mi><mo>,</mo><msub><mi mathvariant="bold-italic">𝒎</mi><mn>6</mn></msub></mrow><annotation encoding="application/x-tex">\mathbf{m}_4,\ldots,\mathbf{m}_6</annotation></semantics></math> yield the three required outputs <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="bold-italic">𝒉</mi><mn>4</mn></msub><mo>,</mo><msub><mi mathvariant="bold-italic">𝒉</mi><mn>5</mn></msub><mo>,</mo><msub><mi mathvariant="bold-italic">𝒉</mi><mn>6</mn></msub></mrow><annotation encoding="application/x-tex">\mathbf{h}_4,\mathbf{h}_5,\mathbf{h}_6</annotation></semantics></math> from positions <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>3</mn><mo>,</mo><mn>4</mn><mo>,</mo><mn>5</mn></mrow><annotation encoding="application/x-tex">3,4,5</annotation></semantics></math>.
</span>

At inference, the input sequence is constructed from the observed context followed by a block of masked patches covering the forecast horizon (Fig. 3). The model then forecasts the whole block in one forward pass, without feeding intermediate predictions back as inputs. During training, however, patches masked to create longer-horizon forecasts also remain unavailable as observations for forecasts starting later in the sequence. The masking pattern therefore determines both the forecast horizons encountered during training and the observations available as context. In contrast, <span data-acronym-label="dhf" data-acronym-form="singular+short">dhf</span>, introduced in Sec. 3.1, separates horizon sampling from context masking while retaining shared causal context computation.

# 3 Timestral

Timestral is a causal encoder-only model for multivariate forecasting that supports both past-only and known-future covariates (Fig. 4). As in bidirectional encoder-only models such as Chronos-2 and Falcon-2.0, forecasts are produced at dedicated prediction tokens rather than from context representations; unlike them, the context is encoded causally. Two modelling choices define the dependency structure of Timestral, along time and across variates. Along time, <span data-acronym-label="dhf" data-acronym-form="singular+short">dhf</span> (Sec. 3.1) decouples the context from the forecast horizon: prediction tokens attend to the context without affecting it. Across variates (Sec. 3.2), targets exchange information with each other and receive information from covariates, but never pass information to them; only known-future covariates contribute values from later patches, including the forecast horizon. Section 3.3 describes the patch embedding, normalisation, Transformer backbone, and quantile head.

![](images/b8cd9511be748ea76775be07c6a74af6147021ea7581dc4503972bc71cbc6042.webp)

Figure 4: Timestral overview: target variates, past-only covariates, and known-future covariates. Input boxes show target values <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒚</mi><mi>t</mi></msub><annotation encoding="application/x-tex">\mathbf{y}_t</annotation></semantics></math> and covariate values <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒙</mi><mi>t</mi></msub><annotation encoding="application/x-tex">\mathbf{x}_t</annotation></semantics></math> in patches of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>P</mi><annotation encoding="application/x-tex">P</annotation></semantics></math> consecutive time steps. Within the Transformer, context and prediction tokens form two separate streams (Sec. 3.1): <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒗</mi><mi>i</mi></msub><annotation encoding="application/x-tex">\mathbf{v}_i</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi mathvariant="bold-italic">𝒄</mi><mi>i</mi><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi></mrow></msubsup><annotation encoding="application/x-tex">\mathbf{c}^{\mathrm{past}}_i</annotation></semantics></math>, and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi mathvariant="bold-italic">𝒄</mi><mi>i</mi><mrow><mi mathvariant="normal">f</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">t</mi></mrow></msubsup><annotation encoding="application/x-tex">\mathbf{c}^{\mathrm{fut}}_i</annotation></semantics></math> denote the context tokens of patch <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>i</mi><annotation encoding="application/x-tex">i</annotation></semantics></math> of a target variate, a past-only covariate, and a known-future covariate, respectively, and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒑</mi><mi>i</mi></msub><annotation encoding="application/x-tex">\mathbf{p}_i</annotation></semantics></math> denotes the prediction token at the temporal position of patch <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>i</mi><annotation encoding="application/x-tex">i</annotation></semantics></math>. Every variate has a prediction token for each forecast patch, but only known-future covariates also have context tokens in the forecast horizon. Only the outputs at the prediction tokens of target variates are passed to the quantile head. Stacked boxes represent multiple variates.

## 3.1 Temporal Modelling via <span data-acronym-label="dhf" data-acronym-form="singular+long">dhf</span>

![](images/06f5929faba4092a86711b40ce5a310df79016b6e04e8b84a069fa5a30b5e6fb.webp)

Figure 5: Timestral training with <span data-acronym-label="dhf" data-acronym-form="singular+short">dhf</span>. Shared context and independent forecast blocks, with the corresponding attention mask above. Columns index queries and rows index keys. Context tokens attend causally to the context and never to prediction tokens; prediction tokens attend only to the context before their forecast block and to preceding and current prediction tokens in the same block. For readability, the red context-to-horizon arrows are drawn short: each stands for a prediction token’s attention to all context tokens before its block, as given by the red cells in the mask above. Output tokens <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒉</mi><mi>j</mi></msub><annotation encoding="application/x-tex">\mathbf{h}_j</annotation></semantics></math> are passed to the prediction head; numbers above them give forecast distances in patches. The blocks match the forecast distances of Fig. 3, but no context patch is masked to create them. Missing-data augmentation of the context is applied independently of the forecast block lengths.

<span data-acronym-label="dhf" data-acronym-form="singular+short">dhf</span> uses separate tokens for observed context patches and for forecast positions. For simplicity, we describe <span data-acronym-label="dhf" data-acronym-form="singular+short">dhf</span> for a single target variate. Temporal attention operates on each variate separately, and all variates of a series share the same forecast blocks. The context consists of one token $\mathbf{v}_i$ per patch $i$, processed with causal attention, so the representation of patch $i$ depends only on patches $0,\ldots,i$. As shown in Fig. 5, a forecast block covering patches $b,\ldots,b+k-1$ adds prediction tokens $\mathbf{p}_b,\ldots,\mathbf{p}_{b+k-1}$. These are copies of a single learned embedding, distinguished by their temporal position: $\mathbf{p}_j$ takes the same temporal position as the context token $\mathbf{v}_j$. Both kinds of tokens are processed by the same Transformer, with shared parameters. Each $\mathbf{p}_j$ attends to the context tokens before its block and to the prediction tokens $\mathbf{p}_b,\ldots,\mathbf{p}_j$ of its own block, whereas context tokens never attend to prediction tokens. Context and prediction tokens thus form two separate streams. The resulting output $\mathbf{h}_j$ is passed to the prediction head to forecast patch $j$ and therefore depends only on $\mathbf{v}_0,\ldots,\mathbf{v}_{b-1}$ and $\mathbf{p}_b,\ldots,\mathbf{p}_j$. Outputs at context tokens are not passed to the prediction head and receive no direct loss.

To train forecasts at many forecast distances, each training sequence is tiled into consecutive forecast blocks whose lengths are sampled from a block-length distribution. A block of length $k$ contains one forecast at each distance $1,\ldots,k$, so this distribution determines how often each forecast distance is trained. Because context tokens never attend to prediction tokens, the context representations are computed once and shared by all blocks of a training sequence. As in causal decoder-only models (Fig. 2), a single training sequence thus provides training signal from forecasts at many starting points, but in <span data-acronym-label="dhf" data-acronym-form="singular+short">dhf</span>, the forecast from each starting point can extend several patches ahead.

Unlike <span data-acronym-label="cpm" data-acronym-form="singular+short">cpm</span>, <span data-acronym-label="dhf" data-acronym-form="singular+short">dhf</span> does not mask context patches to create longer forecast distances. In <span data-acronym-label="cpm" data-acronym-form="singular+short">cpm</span>, a forecast at distance $d$ requires masking the $d-1$ patches before its target, and these patches are then also missing from the context of all later forecasts, so training longer forecast distances removes context. In <span data-acronym-label="dhf" data-acronym-form="singular+short">dhf</span>, each patch in a forecast block has two tokens during training: its prediction token, at which it is forecast, and its context token, which keeps its observed values available to later blocks. In Fig. 5, for instance, the forecasts of the third block depend on $\mathbf{v}_2$, which <span data-acronym-label="cpm" data-acronym-form="singular+short">cpm</span> masks.

This decoupling has the following advantages. First, how often each forecast distance is trained can be tuned without side effects on the context. Second, missing data can be simulated independently of the forecast distances: optional missing-data augmentation hides variable-length gaps at arbitrary time steps rather than whole patches, which is closer to realistic missing-data distributions, and the hidden values are still scored as targets. Third, missing values, whether in the data or introduced by augmentation, are flagged in their context tokens and thus represented differently from forecast positions, whereas <span data-acronym-label="cpm" data-acronym-form="singular+short">cpm</span> represents a patch masked for forecasting in the same way as a fully missing patch. These advantages come at the cost of roughly doubling the number of tokens during training, since forecast blocks tile the full sequence so that every patch except the first serves as a forecast target.

At inference, a single forecast block follows the context, so forecasts up to the maximum block length of 32 patches (1,024 time steps) are produced in a single forward pass. Longer horizons can be forecast block by block, conditioning each block on the predicted medians of the previous ones, as in Toto-2.0\[15\].

## 3.2 Multivariate and Covariate Modelling

Each variate of a multivariate series is represented by its own sequence of tokens and has one of three roles: target variate, past-only covariate, or known-future covariate (Fig. 4). Every variate has context and prediction tokens, but only the outputs at prediction tokens of target variates are used as forecasts. Roles are not embedded in the tokens and enter the model only through the attention masks and the choice of normalisation (Sec. 3.3). Along time, target variates and past-only covariates are processed causally, as described in Sec. 3.1. The context tokens of known-future covariates instead attend over the entire window, including the forecast horizon, where they hold the known future values. Normalisation follows the same distinction (Sec. 3.3).

Similar to Chronos-2 and Toto-2.0\[4, 15\], variate attention exchanges information between the variates of a series at the same patch position, among context tokens and among prediction tokens. It uses no positional encoding, so the order of the variates does not affect the forecasts. To prevent future information leakage, known-future covariates attend only to each other. Otherwise, a known-future covariate could read the value of a target variate or past-only covariate at patch $i$ and, through its temporal attention, carry it back to earlier patches, from which it would reach the forecast of patch $i$. Past-only covariates do not attend to target variates either; this is a modelling choice that treats covariates as exogenous, so that their representations do not depend on target values. Forecasts can thus use future values of known-future covariates, but never future values of target variates or past-only covariates.

During training, some variates in a random subset of multivariate series are assigned the role of past-only or known-future covariates, while the others remain target variates. These covariates are inputs only and are not scored, so ordinary multivariate series become forecasting tasks with covariates.

## 3.3 Architecture

Each patch of $P = 32$ time steps of a variate is embedded into a single token by a two-layer residual <span data-acronym-label="mlp" data-acronym-form="singular+short">mlp</span>. Its input consists of the $P$ normalised values and $P$ binary indicators of missing time steps, at which the values are set to zero, so that missing values are distinguished from observed zeros. Similar to previous work, values are standardised causally with the mean and standard deviation of all observed values of their variate up to the end of the current patch \[7\], and an inverse hyperbolic sine is applied to the standardised values \[4\]. Known-future covariates, whose values are known over the entire window, are instead normalised with statistics over this window, and binary ones, such as holiday flags, are left unchanged.

The backbone is a pre-norm Transformer with RMSNorm \[36\] and SwiGLU feed-forward layers \[27\]. Each block applies temporal attention and a feed-forward layer, and every fourth block additionally applies variate attention between the two. Both attention types use gated attention with an elementwise sigmoid output gate \[25\]. Temporal attention encodes token positions with rotary position embeddings \[29\] on half of each head’s dimensions. No timestamps, frequency information, or role or position embeddings are added; positions enter only through the rotary embeddings of temporal attention. Neither dropout nor stochastic depth is used.

After a final RMSNorm, a two-layer residual <span data-acronym-label="mlp" data-acronym-form="singular+short">mlp</span> maps each output $\mathbf{h}_j$ to 21 quantiles for each of the $P$ time steps of patch $j$. The head predicts the median directly and the other quantiles by adding or subtracting cumulative sums of positive (softplus) increments, preventing quantile crossing by construction. Each forecast patch is standardised with the statistics of all values up to the end of the preceding patch, and its predicted quantiles are mapped back to the original scale by inverting the asinh and this standardisation. Within a forecast block, these values include the earlier patches of the block, which are unknown at inference and are therefore replaced by their predicted medians. The same statistics are used during training to standardise the targets, so that training and inference match. Table 1 lists the model sizes.

| Model          | $d_{\mathrm{model}}$ | Blocks | Heads | SwiGLU width | Parameters |
|:---------------|---------------------:|-------:|------:|-------------:|-----------:|
| Timestral-5M   |                  192 |      8 |     3 |          512 |       5.2M |
| Timestral-28M  |                  384 |     12 |     6 |         1024 |      27.8M |
| Timestral-123M |                  640 |     20 |    10 |         1712 |     122.6M |
| Timestral-209M |                  768 |     24 |    12 |         2048 |     209.3M |

Table 1: Timestral model sizes. All models use a head dimension of 64, sigmoid-gated attention, and variate attention in every fourth block.

# 4 Results

We describe the data and training setup shared by the four Timestral models, then report their forecasting performance on public benchmarks.

## 4.1 Training Setup

All four Timestral models are pretrained exclusively on synthetic data with a context length of 8,192 time steps and then post-trained on a mixture of real and synthetic data with a context length of 32,768 time steps for substantially fewer steps.

#### Training data.

The synthetic corpus includes both univariate signals and multivariate examples, covering temporal dynamics and cross-series dependencies. We generate univariate series with diverse trends, seasonal patterns, and noise characteristics across temporal resolutions. Additional patterns include regime changes, localised events, level shifts, and count-valued observations. We construct multivariate examples by introducing linear and nonlinear dependencies between base univariate signals, using structured synthetic priors \[4, 35, 17, 23\]. Selected variates serve as past-only or known-future covariates, providing training examples with different input availability patterns.

#### Training objective.

We train with the pinball loss \[16\], without auxiliary objectives. For a target value $y$ and a predicted quantile $\hat{q}_\tau$ at level $\tau$, the loss is $$\begin{equation}
\rho_\tau(e) = \max\!\left(\tau e,\, (\tau - 1)e\right),
\qquad e = y - \hat{q}_\tau.
\end{equation}$$ Minimising this loss trains $\hat{q}_\tau$ to estimate the conditional $\tau$-quantile of $y$ \[16\]. The prediction head outputs 21 quantile levels, $\mathcal{T} = \{0.01, 0.05, 0.10, \dots, 0.95, 0.99\}$. We average the loss equally across quantile levels and scored positions: $$\begin{equation}
\mathcal{L} = \frac{1}{|\mathcal{T}|\sum_i w_i}
\sum_i w_i \sum_{\tau \in \mathcal{T}}
\rho_\tau\!\left(y_i - \hat{q}_{\tau,i}\right),
\end{equation}$$ where $i$ indexes target values within forecast blocks and $w_i$ is one for scored positions and zero otherwise. Only observed target values within a forecast horizon are scored. Context representations and covariates receive no direct loss; they are trained through their influence on the scored predictions. Targets and predictions are compared in the model’s normalised space, reducing differences in loss scale between series.

## 4.2 Forecasting Performance

We evaluate Timestral on GIFT-Eval \[2\], TIME \[24\], and fev-bench \[28\]. On fev-bench, we report skill scores for <span data-acronym-label="mase" data-acronym-form="singular+short">mase</span> and <span data-acronym-label="sql" data-acronym-form="singular+short">sql</span>. On GIFT-Eval, Timestral uses past-only covariates on the few datasets that provide them. On fev-bench, it uses the available past-only and known-future covariates according to each task’s input specification.

![](images/5c236ee7c3a8cb61137df4845c8902b0a3cfa61b5285f62936377c763a759530.webp)

Figure 6: GIFT-Eval results for all four Timestral models and the ten leading competitors by aggregate <span data-acronym-label="mase" data-acronym-form="singular+short">mase</span>. Both panels show the same models, ranked separately by each metric. Lower is better.

![](images/5c236ee7c3a8cb61137df4845c8902b0a3cfa61b5285f62936377c763a759530.webp)

Figure 7: TIME results for all four Timestral models and the ten leading competitors by aggregate <span data-acronym-label="mase" data-acronym-form="singular+short">mase</span>. Both panels show the same models, ranked separately by each metric. Lower is better on both metrics.

![](images/3928fe34c179a90d460b2d282afd5415a97d82df9cca16f4b6d676ec86260b11.webp)

Figure 8: fev-bench results for all four Timestral models and the ten leading competitors by MASE skill score. Both panels show the same models, ranked separately by each metric. Higher is better for both MASE and <span data-acronym-label="sql" data-acronym-form="singular+abbrv">sql</span> skill scores.

#### Timestral sets a new state of the art across GIFT-Eval, TIME, and fev-bench.

Figure 6 and Figure 7 and Figure 8 compare all four Timestral sizes with other leading entries on each benchmark, and Table 3 in Sec. A reports the scores of all compared models. Timestral-209M ranks first on all six metrics among the models compared: it has the lowest <span data-acronym-label="mase" data-acronym-form="singular+short">mase</span> and <span data-acronym-label="crps" data-acronym-form="singular+short">crps</span> on GIFT-Eval and TIME and the highest <span data-acronym-label="mase" data-acronym-form="singular+short">mase</span> and <span data-acronym-label="sql" data-acronym-form="singular+short">sql</span> skill scores on fev-bench, using a single checkpoint. Pairwise win rates in Sec. A.3 complement these aggregate scores by measuring how often Timestral improves over each competitor. Section A.2 additionally reports results on the industrial benchmark IND-Eval \[11\], where Timestral-209M, Timestral-123M, and Timestral-28M take the top three places.

#### Every Timestral size lies on the Pareto front.

Figure 1 plots accuracy against parameter count: all four Timestral models lie on the Pareto front, and the smaller ones outperform much larger models. Timestral-123M ranks second on all six metrics, ahead of every model outside the family, and both Timestral-123M and Timestral-209M have fewer parameters than t0-gamma(256M) \[31\] and TimesFM-3(331M). Timestral-28M outperforms Chronos-2 and Toto-2.0-2.5B, about 4 and 90 times larger, on all six metrics, and on fev-bench Timestral-5M outperforms every Toto-2.0 model, including Toto-2.0-2.5B with about 480 times as many parameters.

## 4.3 Inference Speed

Timestral does not require a GPU at inference. A forecast of up to 1,024 time steps is produced in a single forward pass (Sec. 3.1), so its cost depends mainly on the context length and the number of variates. Table 2 reports the latency and throughput of each model for a representative workload: forecasting one day ahead (96 steps) of a univariate series without covariates, from about three weeks of 15-minute history (2,048 steps).

#### Setup.

We time the `forecast` method of the released inference package with the released checkpoints, end to end, with bfloat16 weights and `torch.compile`; the bfloat16 forecasts differ from float32 ones by less than 0.2%. Each forecast uses symmetric averaging: the model also forecasts the negated series and averages the reflected forecast with the original one, which requires two forward passes. CPU numbers are measured on a 48-core server CPU (AMD EPYC 9454) and GPU numbers on one NVIDIA H100, with PyTorch 2.14; we report the median over repeated runs after warm-up.

|  |  |  | CPU | GPU |  |  |
|:---|---:|---:|---:|---:|---:|---:|
| 4-6 (l)7-7 Model | Parameters | Checkpoint size | 8 threads | 1 thread | series/s | series/s |
| Timestral-5M | 5.2M | 21 MB | 17 ms | 16 ms | 106 | 18,770 |
| Timestral-28M | 27.8M | 111 MB | 31 ms | 56 ms | 24 | 10,730 |
| Timestral-123M | 122.6M | 490 MB | 85 ms | 210 ms | 5.9 | 4,990 |
| Timestral-209M | 209.3M | 837 MB | 113 ms | 345 ms | 3.5 | 3,650 |

Table 2: Inference latency and throughput for forecasting 96 steps of a univariate series without covariates from a context of 2,048 steps, with symmetric averaging. CPU latency is the median of 50 runs at batch size 1. CPU throughput is per core at batch size 16, and GPU throughput is on one NVIDIA H100 at batch size 256. Checkpoint sizes are for float32 weights.

#### A forecast takes 17 to 113 ms on 8 CPU threads.

Latency grows with model size, and additional threads mainly benefit the larger models: from 1 to 8 threads, Timestral-209M becomes 3.1 times faster, whereas Timestral-5M is already as fast on a single core.

#### Smaller models trade some accuracy for speed.

Timestral-28M is 3.6 times faster than Timestral-209M, and Timestral-123M has about 0.2% higher GIFT-Eval <span data-acronym-label="mase" data-acronym-form="singular+short">mase</span> than Timestral-209M at 75% of its latency (Fig. 1 and Table 2).

#### Throughput.

One CPU core forecasts 3.5 (Timestral-209M) to 106 (Timestral-5M) series per second, so forecasting 100,000 series every 15 minutes requires 2 to 32 cores. One NVIDIA H100 forecasts 3,650 to 18,770 series per second, that is, 100,000 series in 5 to 27 seconds.

#### Context length and number of variates.

Figure 9 varies the context length and the number of variates. Up to 2,048 steps, latency changes little: it roughly doubles from 128 to 2,048 steps. Beyond, it grows nearly in proportion to the context, by about 9 to 12 times from 2,048 to 32,768 steps, the longest context used in training; at that length, a forecast takes 119 ms with Timestral-5M and 1.3 s with Timestral-209M. A series with 32 variates takes 7 to 15 times as long as a univariate series. Covariates cost more than target variates: one target with seven known-future covariates takes 1.7 to 2.0 times as long as eight target variates.

![](images/9e783e578985024742d3d01d99d9dfe9fd9772112d60f0c2fe399526e6cbe689.webp)

Figure 9: CPU latency per forecast against context length (left, one variate) and number of target variates (right, context of 2,048 steps), on 8 threads with the settings of Table 2 (median of 20 runs). Hollow markers: one target with seven known-future covariates. Both axes are logarithmic.

# 5 Conclusion

We introduced Timestral, a family of four foundation models with 5M to 209M parameters for probabilistic univariate, multivariate, and covariate-informed forecasting. <span data-acronym-label="dhf" data-acronym-form="singular+short">dhf</span> separates prediction tokens from the causally encoded context, so that observed values serve both as forecast targets and as context for later forecasts, and longer forecast distances are trained without masking context. Role-aware attention masks let prediction tokens use known-future covariates at every forecast origin, while forecasts never use future values of target variates or past-only covariates. The models are pretrained exclusively on synthetic data and then post-trained on a mixture of real and synthetic data with extended context.

Timestral-209M ranks first among the models compared on every reported metric of GIFT-Eval, TIME, and fev-bench using a single checkpoint. It leads by a wider margin on IND-Eval. Timestral-123M ranks second, ahead of every model outside the Timestral family, and all four sizes lie on the Pareto front of accuracy against size. Accuracy still improves from 123M to 209M parameters, which motivates training larger models. Beyond standalone forecasting, Timestral can be embedded in existing monitoring pipelines or combined with language models in agentic workflows. A further direction is to use the context representations as embeddings for tasks such as classification and anomaly detection.

# Core contributors

Adrien Petralia, Alexandre Gavaudan, Artjom Joosen, Etienne Goffinet, Richard Kurle, Yassine El Ouahidi, Yassir Bendou.

# Contributors

Abdelaziz Bounhar, Abhijeet Somani, Aditi Kabra, Adrian Valente, Adrien Sadé, Ahmed Djermani, Alan Jeffares, Albert Jiang, Alberto Bietti, Aleksandr Timashov, Alexandre Cahill, Alexandre Laval, Alexandre Sablayrolles, Alexandros Sanchez Vassopoulos, Amélie Héliou, Amos You, André Jonasson, Andreas Fürst, Andrew Bai, Andrew Ehrenberg, Andrew Zhao, Andy Lo, Angele Lenglemetz, Anmol Agarwal, Antonia Calvi, Arata Suzuki, Arjun Majumdar, Arthur Fournier, Ashwani Kumar, Augustin Lombard, Avinash Sooriyarachchi, Aylin Guliz Akkus, Aysenur Karaduman, Baptiste Bout, Baptiste Rozière, Barna Pásztor, Baudouin De Monicault, Benjamin Holzschuh, Benjamin Tibi, Benno Stein, Bernhard Stadlbauer, Bhargavi Bhaskar, Binbing Hou, Błażej Osiński, Boris van Breugel, Camille Le Scao, Chaoran Yu, Charlotte Cronjäger, Chen-Yo Sun, Chris Bamford, Christian Wallenwein, Christophe Renaudin, Clémence Lanfranchi, Colin Bonatti, Corentin Barreau, Corentin Sautier, Cristiana-Diana Diaconu, Cyprien Courtot, Daniel Lopes, Daniel Marczak, Darius Dabert, Diego de las Casas, Dominik Nuss, Dylan Rubini, Dzmitry Soupel, Elizaveta Demyanenko, Elliot Chane-Sane, Emilien Fugier, Emmanuel Gottlob, Erik Aas, Etienne Duchesne, Fabian Paischer, Fabian Schlager, Faruk Ahmed, Federico Baldassarre, Félix Rosseeuw, Filip Szatkowski, Filippo Vicentini, Florian Wiesner, Gabrielle Berrada, Gaëtan Ecrepont, Gaspard Blanchet, Gaspard Donada-Vidal, Gaurav Mahajan, Gauthier Guinet, Genevieve Hayes, Georgii Novikov, Georgios Christoglou, Giada Pistilli, Gonzague de Carpentier, Graeme Nail, Guillaume Breton, Guillaume Kunsch, Guillaume Lample, Guillaume Martin, Guillaume Raille, Guillaume Richard, Guillem Simeon, Gunjan Dhanuka, Gunshi Gupta, Hamza Senhaji Rhazi, Han Zhou, Hédi Hadiji, Himanshu Jaju, Hope McGovern, Hubert de Parseval, Hugo Cisneros, Hugo Germain, Hugo Thimonier, Hugo Venturini, Hyeonju Lee, Hyunwoo Oh, Iliass Lasri, Ilyas Oulkadda, Jacques Sun, Jan Ludziejewski, Jason Rute, Jean de Becdelièvre, Jean Quentin, Jean-Malo Delignon, Jessica Chudnovsky, Jianchao Li, Jie Zhang, Jin Bin Ou, Joachim Studnia, Joep Barmentlo, Johannes Brandstetter, John Harvill, Jonas Amar, Jonas Schweizer, Jonathan Roberts, Joséphine Delas, Josselin Somerville, Jules Depersin, Julien Denize, Julien Tauran, Julien Verlaguet, Kartik Khandelwal, Khyathi Raghavi Chandu, Kilian Tep, Konstantin Mishchenko, Kris Szczepaniak, Kush Jain, Larissa Laich, Laura Calem, Laurence Aitchison, Laurent Callot, Laurent Fainsin, Léo Cotteleer, Léonard Blier, Loïc Chadoutaud, Loïck Chambon, Lorenzo Proietti, Louis Faucon, Louis Martin, Louis Serrano, Lu Li, Luc Boudier, Lucas Fernandes Martins, Lucas Mebille, Lucile Saulnier, Ludovic Ho Fuh, Luis Montero, Łukasz Borchmann, Maarten Buyl, Malik Hassan Raza, Manon Chossegros, Marcin Możejko, Margaret Jennings, Markus Hennerbichler, Martin Alexandre, Mathieu Poirée, Mathieu Schmitt, Mathilde Guillaumin, Mathis Felardos, Matthieu André, Matthieu Dinot, Matthieu Futeral, Maurits Bleeker, Mauro Comi, Max Mynter, Maxim Berman, Maxime Darrin, Maxime Langelier, Maxime Louis, Maximilian Augustin, Maximilian Müller, Mehdi Bouaziz, Melina Jingting Laimon, Mert Unsal, Mia Chiquier, Michael Pilcer, Michał Pietruszka, Michał Zając, Mickaël Seznec, Mikhail Biriuchinskii, Minh-Quang Pham, Minwoo Kang, Mircea Lica, Morgane Rivière, Namit Katariya, Natasha Ørregaard Klingenbrunn, Nathan Bout, Nathan Grinsztajn, Nathan Simpson, Neeraj Aggarwal, Neil Ashton, Neil Mallinar, Nick Bührer, Nicolas Moreau, Nicolò Lucchesi, Ola Mysiak, Oliver Leicht, Olivier Bousquet, Olivier Koch, Parag Jain, Patricia Wang, Patrick Blies, Patrick von Platen, Patryk Saffer, Paul Jacob, Paul Teiletche, Paul Wambergue, Paula Kurylowicz, Pavan Kumar Reddy, Pavel Kuksa, Philippe Formont, Philippe Pinel, Philomène Chagniot, Pierre Glandon, Pierre Stock, Pierre-André Savalle, Piotr Miłoś, Poojan Shah, Prateek Gupta, Pravesh Agrawal, Pui Ki Chan, Quentin Desreumaux, Quentin Selle, Quentin Torroba, Quentin Wargnier, Quercus Hernandez, Ram Ramrakhya, Randall Isenhour, Ranjit Parva, Raphaël Balouka, Raphaël Rialland, Raul Perez Pelaez, Reinhard Sonnleitner, Remi Delacourt, Rishi Shah, Rob Romijnders, Rohan Shah, Rohin Arora, Romain Sauvestre, Roman Soletskyi, Ronan Riochet, Rosalie Millner, Rupert Menneer, Sagar Vaze, Samuel Barry, Samuel Belkadi, Samuel Humeau, Samuele Papa, Sanchit Gandhi, Sandeep Cranganore, Sandeep Subramanian, Sarthak Mittal, Saskia Adaime, Scott Matthews, Sean Cha, Sebastian Kaltenbach, Seungjae Jung, Shashwat Verma, Sherif Waly, Shrimai Prabhumoye, Siddhant Waghjale, Siddharth Gandhi, Simon Lepage, Simon Sorg, Soham Ghosh, Sophie Marbach, Srijan Mishra, Stanislas Lange, Steve Hong, Sumukh Aithal, Szymon Antoniak, Tarun Kumar Vangani, Teddy Turquet, Teven Le Scao, Théo Cachet, Thibaut Lavril, Thomas Chabal, Thomas Coste, Thomas Defard, Thomas Foubert, Thomas Loux, Thomas Robert, Thomas Wang, Tianyu Zhang, Tim Lawson, Timothée Lacroix, Timothy Wallis, Tobias Kronlachner, Tom Bewley, Tom Edwards, Tomas Hodan, Triantafyllos Afouras, Tuhin Das, Tyler Wang, Udit Saxena, Ulrick Blé, Umar Jamil, Umberto Tomasini, Valentin Macé, Van Phung, Venkata Reddy, Vibha Masti, Victor Jouault, Victor Letzelter, Victor Paltz, Victor Poucheret, Vincent Maladière, Vincent Pfister, Virgile Richard, Vladislav Bataev, Wassim Bouaziz, Wen Ding Li, William Flanagan, William Havard, William Marshall, Witold Jędrzejewski, Xinghui Li, Xingran Guo, Xinyu Yang, Xuanyu Zhang, Yann Dreze, Yann Viegas, Yannic Neuhaus, Yassine Turki, Yessin Moakher, Yi He, Yihan Wang, Yimu Pan, Yuying Zhu, Yves Martin des Taillades, Zaccharie Ramzi, Zhenlin Xu, Zsófia Csákány.

## References

[1] Samy Bengio, Oriol Vinyals, Navdeep Jaitly, and Noam Shazeer. Scheduled sampling for sequence prediction with recurrent neural networks. In C. Cortes, N. Lawrence, D. Lee, M. Sugiyama, and R. Garnett, editors, *Advances in Neural Information Processing Systems*, volume 28. Curran Associates, Inc., 2015.

[2] Taha Aksu, Gerald Woo, Juncheng Liu, Xu Liu, Chenghao Liu, Silvio Savarese, Caiming Xiong, and Doyen Sahoo. : A benchmark for general time series forecasting model evaluation, 2024.

[3] Abdul Fatir Ansari, Lorenzo Stella, Ali Caner Turkmen, Xiyuan Zhang, Pedro Mercado, Huibin Shen, Oleksandr Shchur, Syama Sundar Rangapuram, Sebastian Pineda Arango, Shubham Kapoor, Jasper Zschiegner, Danielle C. Maddix, Hao Wang, Michael W. Mahoney, Kari Torkkola, Andrew Gordon Wilson, Michael Bohlke-Schneider, and Bernie Wang. : Learning the language of time series. , 2024. Expert Certification.

[4] Abdul Fatir Ansari, Oleksandr Shchur, Jaris Küken, Andreas Auer, Boran Han, Pedro Mercado, Syama Sundar Rangapuram, Huibin Shen, Lorenzo Stella, Xiyuan Zhang, Mononito Goswami, Shubham Kapoor, Danielle C. Maddix, Pablo Guerron, Tony Hu, Junming Yin, Nick Erickson, Prateek Mutalik Desai, Hao Wang, Huzefa Rangwala, George Karypis, Yuyang Wang, and Michael Bohlke-Schneider. : From univariate to universal forecasting, 2025.

[5] Andreas Auer, Patrick Podest, Daniel Klotz, Sebastian Böck, Günter Klambauer, and Sepp Hochreiter. : Zero-shot forecasting across long and short horizons with enhanced in-context learning. In D. Belgrave, C. Zhang, H. Lin, R. Pascanu, P. Koniusz, M. Ghassemi, and N. Chen, editors, *Advances in Neural Information Processing Systems*, volume 38, Main Conference, pages 57529–57580. Curran Associates, Inc., 2025.

[6] Sathya Kamesh Bhethanabhotla, Omar Swelam, Julien Siems, David Salinas, and Frank Hutter. : Efficient zero-shot time series forecasting with state space models, 2024.

[7] Ben Cohen, Emaad Khwaja, Youssef Doubli, Salahidine Lemaachi, Chris Lettieri, Charles Masson, Hugo Miccinilli, Elise Ramé, Qiqi Ren, Afshin Rostamizadeh, Jean du Terrail, Anna-Monica Toon, Kan Wang, Stephan Xie, Zongzhe Xu, Viktoriya Zhukova, David Asker, Ameet Talwalkar, and Othmane Abou-Amal. This time is different: An observability perspective on time series foundation models. In D. Belgrave, C. Zhang, H. Lin, R. Pascanu, P. Koniusz, M. Ghassemi, and N. Chen, editors, *Advances in Neural Information Processing Systems*, volume 38, Main Conference, pages 50907–50951. Curran Associates, Inc., 2025.

[8] Abhimanyu Das, Weihao Kong, Rajat Sen, and Yichen Zhou. A decoder-only foundation model for time-series forecasting. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp, editors, *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 10148–10167. PMLR, 21–27 Jul 2024.

[9] Samuel Dooley, Gurnoor Singh Khurana, Chirag Mohapatra, Siddartha V Naidu, and Colin White. : Synthetically-trained zero-shot forecasting. In A. Oh, T. Naumann, A. Globerson, K. Saenko, M. Hardt, and S. Levine, editors, *Advances in Neural Information Processing Systems*, volume 36, pages 2403–2426. Curran Associates, Inc., 2023.

[10] Anurag Garg, Muhammad Ali, Noah Hollmann, Lennart Purucker, Samuel Müller, and Frank Hutter. : Improving tabular foundation models via continued pre-training with real-world data, 2025.

[11] Vebjørn Haugland, Pavel Gulin, David Foss, Peet Cremer, Erlend Aune, Simone Casolo, Andreas Solbrå, and Milad Mobarhan. : Aligning evaluation and simulation for industrial time series foundation models, 2026.

[12] Noah Hollmann, Samuel Müller, Katharina Eggensperger, and Frank Hutter. TabPFN: A transformer that solves small tabular classification problems in a second. In *The Eleventh International Conference on Learning Representations*, 2023.

[13] Noah Hollmann, Samuel Müller, Lennart Purucker, Arjun Krishnakumar, Max Körfer, Shi Bin Hoo, Robin Tibor Schirrmeister, and Frank Hutter. Accurate predictions on small data with a tabular foundation model. , 637(8045):319–326, 2025.

[14] Ayush Jain and Rajat Sen. : A zero-shot foundation model for multivariate forecasting. Google Research Blog, 2026.

[15] Emaad Khwaja, Chris Lettieri, Gerald Woo, Eden Belouadah, Marc Cenac, Guillaume Jarry, Enguerrand Paquin, Xunyi Zhao, Viktoriya Zhukov, Othmane Abou-Amal, Chenghao Liu, Ameet Talwalkar, and David Asker. : Time series forecasting enters the scaling era, 2026.

[16] Roger Koenker and Gilbert Bassett. Regression quantiles. , 46(1), January 1978.

[17] Etienne Le Naour, Tahar Nabil, and Adrien Petralia. : A flexible time-indexed foundation model for time series via in-context learning, 2026.

[18] Yong Liu, Haoran Zhang, Chenyu Li, Xiangdong Huang, Jianmin Wang, and Mingsheng Long. : Generative pre-trained transformers are large time series models. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp, editors, *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 32369–32399. PMLR, 21–27 Jul 2024.

[19] Lucas Meyer, Claudio Sole, Huikan Xiang, Nicolas Li, Lucas Franceschino, Arnau Quera-Bofarull, Maarten P. Scholl, Joachim Fainberg, and Geoffrey Négiar. $t_0$: A time-series foundation model for forecasting with context, 2026.

[20] Vladyslav Moroshan, Julien Siems, Arber Zela, Timur Carstensen, and Frank Hutter. : Synthetic pre-training of linear RNNs for zero-shot time series forecasting, 2026.

[21] Samuel Müller, Noah Hollmann, Sebastian Pineda Arango, Josif Grabocka, and Frank Hutter. Transformers can do Bayesian inference. In *International Conference on Learning Representations*, 2022.

[22] Yuqi Nie, Nam H Nguyen, Phanwadee Sinthong, and Jayant Kalagnanam. A time series is worth 64 words: Long-term forecasting with Transformers. In *The Eleventh International Conference on Learning Representations*, 2023.

[23] Patrick Podest, Marco Pichler, Elias Bürger, Levente Zólyomi, Bernhard Voggenberger, Wilhelm Berghammer, Daniel Klotz, Sebastian Böck, Günter Klambauer, and Sepp Hochreiter. : Generalizing TiRex to multivariate data and streaming, 2026.

[24] Zhongzheng Qiao, Sheng Pan, Anni Wang, Viktoriya Zhukova, Yong Liu, Xudong Jiang, Qingsong Wen, Mingsheng Long, Ming Jin, and Chenghao Liu. It’s TIME: Towards the next generation of time series forecasting benchmarks. In Tong Zhang, Miroslav Dudik, Martin Jaggi, Alekh Agarwal, Sharon Li, Dale Schuurmans, Jerry Zhu, Felix Berkenkamp, Hanze Dong, and Alberto Bietti, editors, *Proceedings of the 43rd International Conference on Machine Learning*, volume 306 of *Proceedings of Machine Learning Research*, pages 101344–101377. PMLR, 06–11 Jul 2026.

[25] Zihan Qiu, Zekun Wang, Bo Zheng, Zeyu Huang, Kaiyue Wen, Songlin Yang, Rui Men, Le Yu, Fei Huang, Suozhi Huang, Dayiheng Liu, Jingren Zhou, and Junyang Lin. Gated attention for large language models: Non-linearity, sparsity, and attention-sink-free. In D. Belgrave, C. Zhang, H. Lin, R. Pascanu, P. Koniusz, M. Ghassemi, and N. Chen, editors, *Advances in Neural Information Processing Systems*, volume 38, Main Conference, pages 100092–100118. Curran Associates, Inc., 2025.

[26] David Salinas, Valentin Flunkert, Jan Gasthaus, and Tim Januschowski. : Probabilistic forecasting with autoregressive recurrent networks. , 36(3):1181–1191, 2020.

[27] Noam Shazeer. variants improve Transformer, 2020.

[28] Oleksandr Shchur, Abdul Fatir Ansari, Caner Turkmen, Lorenzo Stella, Nick Erickson, Pablo Guerron, Michael Bohlke-Schneider, and Yuyang Wang. fev-bench: A realistic benchmark for time series forecasting, 2026.

[29] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. : Enhanced transformer with rotary position embedding. , 568:127063, 2024.

[30] Ege Onur Taga, Muhammed Emrullah Ildiz, and Samet Oymak. : Effective multivariate time series forecasting with synthetic data. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 39, pages 20761–20769. Association for the Advancement of Artificial Intelligence (AAAI), 2025.

[31] The Forecasting Company. Introducing t0-gamma. The Forecasting Company Blog, 2026.

[32] Ruofeng Wen, Kari Torkkola, Balakrishnan Narayanaswamy, and Dhruv Madeka. A multi-horizon quantile recurrent forecaster, 2018.

[33] Gerald Woo, Chenghao Liu, Akshat Kumar, Caiming Xiong, Silvio Savarese, and Doyen Sahoo. Unified training of universal time series forecasting transformers. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp, editors, *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 53140–53164. PMLR, 21–27 Jul 2024.

[34] Hongjie Xia, Yiding Liu, Yifan Hu, Peiyuan Liu, and Zewei Dong. Into the ORBIT for time series: Training regimes for foundation models, 2026.

[35] Shifeng Xie, Vasilii Feofanov, Jianfeng Zhang, Themis Palpanas, and Ievgen Redko. : Classification time series foundation models can be pretrained on synthetic data. In C. Vondrick, B. Hariharan, C. Raffel, L. Pinto, D. Yang, and A. Faust, editors, *International Conference on Learning Representations*, volume 2026, pages 68606–68634, 2026.

[36] Biao Zhang and Rico Sennrich. Root mean square layer normalization. In H. Wallach, H. Larochelle, A. Beygelzimer, F. d' Alché-Buc, E. Fox, and R. Garnett, editors, *Advances in Neural Information Processing Systems*, volume 32. Curran Associates, Inc., 2019.

# A Detailed Results

This appendix expands on the results in Sec. 4. We report aggregate scores for all compared models on GIFT-Eval, TIME, and fev-bench, followed by an evaluation on IND-Eval, which focuses on industrial forecasting tasks. Pairwise win rates complement these aggregate results by showing how often each Timestral model outperforms the selected competitors.

## A.1 GIFT-Eval, TIME, and fev-bench

Table 3 reports aggregate scores for all models included in the benchmark bars or Pareto plot at the date of the release (October 15th 2026). The table includes all four released Timestral sizes. Timestral-209M ranks first on all six metrics, and Timestral-123M ranks second, ahead of every model outside the Timestral family in this comparison.

|  | GIFT-Eval | TIME | fev-bench |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|
| 2-3(lr)4-5(l)6-7 Model | <span data-acronym-label="mase" data-acronym-form="singular+abbrv">mase</span> $\downarrow$ | <span data-acronym-label="crps" data-acronym-form="singular+abbrv">crps</span> $\downarrow$ | <span data-acronym-label="mase" data-acronym-form="singular+abbrv">mase</span> $\downarrow$ | <span data-acronym-label="crps" data-acronym-form="singular+abbrv">crps</span> $\downarrow$ |  |  |
| score (%) $\uparrow$ |  |  |  |  |  |  |
| score (%) $\uparrow$ |  |  |  |  |  |  |
| Timestral-209M | **0.6575** | **0.4460** | **0.6262** | **0.5223** | **39.49** | **50.39** |
| Timestral-123M | <u>0.6589</u> | <u>0.4476</u> | <u>0.6277</u> | <u>0.5253</u> | <u>39.19</u> | <u>50.18</u> |
| Timestral-28M | 0.6780 | 0.4610 | 0.6382 | 0.5344 | 37.27 | 48.42 |
| Timestral-5M | 0.7049 | 0.4789 | 0.6518 | 0.5445 | 34.54 | 46.19 |
| Chronos-2 | 0.6978 | 0.4854 | 0.6620 | 0.5563 | 35.50 | 47.28 |
| Chronos-Bolt | – | – | 0.7328 | 0.6200 | 26.52 | 38.89 |
| DeOSAlpha-TimeGPT | 0.6815 | 0.4663 | – | – | – | – |
| EXAONE-Forecast | 0.6733 | 0.4600 | – | – | – | – |
| Falcon-2.0 | 0.6660 | 0.4863 | – | – | – | – |
| Falcon-X | 0.6873 | 0.4857 | – | – | – | – |
| FlowState-r1 | – | – | – | – | 27.83 | 39.91 |
| FlowState-r1.1 | 0.7015 | 0.4866 | – | – | – | – |
| Granite-PatchTST-FM-r2 | 0.6846 | 0.4672 | – | – | – | – |
| Kairos-50M | 0.7422 | 0.5482 | – | – | – | – |
| Kairos-23M | 0.7480 | 0.5544 | 0.7395 | 0.6440 | – | – |
| Kairos-10M | 0.7527 | 0.5541 | – | – | – | – |
| Lingjiang2.0 | 0.6664 | 0.4565 | – | – | 35.38 | 47.02 |
| Moirai-2.0 | 0.7281 | 0.5164 | 0.7030 | 0.5885 | 27.22 | 39.31 |
| PatchTST-FM-Extended | – | – | 0.6618 | 0.5568 | – | – |
| QiYao-M | 0.6711 | 0.4608 | 0.6383 | 0.5362 | – | – |
| Sundial-base | 0.7502 | 0.5590 | 0.7576 | 0.6634 | 24.75 | 33.42 |
| t0-beta | 0.6865 | 0.4738 | 0.6647 | 0.5551 | 34.86 | 46.65 |
| t0-gamma | 0.6608 | 0.4520 | 0.6370 | 0.5340 | 37.99 | 49.42 |
| Tabby | – | – | 0.6684 | 0.5531 | – | – |
| Timer-S1 | 0.6934 | 0.4853 | 0.7021 | 0.5886 | – | – |
| TimesFM-2.5 | 0.7050 | 0.4903 | 0.6686 | 0.5674 | 30.20 | 42.20 |
| TimesFM-3 | 0.6668 | 0.4557 | 0.6398 | 0.5363 | 37.82 | 48.99 |
| TiRex | 0.7158 | 0.4885 | 0.6831 | 0.5731 | 30.01 | 42.58 |
| TiRex-2 (fev) | – | – | – | – | 33.74 | 45.50 |
| TiRex-2 (PT) | 0.6777 | 0.4669 | – | – | – | – |
| TiRex-2 (ZS) | 0.6973 | 0.4781 | – | – | – | – |
| Toto-1.0 | 0.7501 | 0.5173 | 0.6980 | 0.5839 | 28.23 | 40.76 |
| Toto-2.0-2.5B | 0.6956 | 0.4759 | 0.6419 | 0.5394 | 32.54 | 44.42 |
| Toto-2.0-1B | 0.6992 | 0.4784 | 0.6448 | 0.5446 | 32.39 | 44.43 |
| Toto-2.0-313M | 0.7028 | 0.4814 | 0.6444 | 0.5423 | 32.10 | 44.23 |
| Toto-2.0-22M | 0.7188 | 0.4963 | 0.6703 | 0.5616 | 30.61 | 42.91 |
| Toto-2.0-4M | 0.7565 | 0.5242 | 0.6910 | 0.5825 | 28.04 | 40.71 |

## A.2 IND-Eval

#### Benchmark.

We additionally evaluate Timestral on IND-Eval \[11\], a public benchmark for forecasting in complex physical systems. It comprises 187 tasks covering applications in energy, manufacturing, and transport. Compared with general-purpose forecasting benchmarks, it emphasises finer sampling resolutions and multivariate targets.

#### Evaluation.

All IND-Eval results reported here come from our own evaluation runs, using publicly released checkpoints and inference code from the model authors’ public repositories under the official benchmark protocol. We re-evaluate TimesFM-3, Chronos-2, and TiRex-2, the three models studied by \[11\], and extend the comparison to t0-gamma, t0-beta, all five released Toto-2.0 sizes (4M, 22M, 313M, 1B, and 2.5B), and Granite-PatchTST-FM-r2, alongside all four Timestral sizes. All models are evaluated zero-shot, without fine-tuning, using the official IND-Eval context–target windows and a context capped at 4,096 time steps. We report <span data-acronym-label="nmase" data-acronym-form="singular+short">nmase</span> and <span data-acronym-label="ncrps" data-acronym-form="singular+short">ncrps</span> relative to Seasonal Naive. Each task score divides the model’s error by the corresponding error of Seasonal Naive; values below one indicate lower error. We first take the geometric mean of task scores within each dataset, then the geometric mean of the resulting dataset scores. This gives each dataset equal weight in the aggregate.

#### Aggregate results.

Figure 10 compares aggregate errors for all four Timestral sizes and the eleven competitors evaluated here. Timestral-209M ranks first among the models compared, with aggregate <span data-acronym-label="nmase" data-acronym-form="singular+short">nmase</span> of 0.646 and <span data-acronym-label="ncrps" data-acronym-form="singular+short">ncrps</span> of 0.435. Relative to t0-gamma, the strongest model outside the Timestral family on both metrics (0.697 and 0.469), this is about 7% lower error. Accuracy improves at every increase in Timestral model size. Timestral-123M obtains 0.663 <span data-acronym-label="nmase" data-acronym-form="singular+short">nmase</span> and 0.441 <span data-acronym-label="ncrps" data-acronym-form="singular+short">ncrps</span>, and Timestral-28M obtains 0.692 and 0.464, respectively; both remain ahead of every model outside the family on the two aggregates.

![](images/5c236ee7c3a8cb61137df4845c8902b0a3cfa61b5285f62936377c763a759530.webp)

Figure 10: IND-Eval aggregate <span data-acronym-label="nmase" data-acronym-form="singular+short">nmase</span> (left) and <span data-acronym-label="ncrps" data-acronym-form="singular+short">ncrps</span> (right) for all four Timestral sizes and eleven competitors. All results are from our evaluations using public checkpoints and inference implementations under the official benchmark protocol. Both panels show the same models, ordered by their respective dataset-balanced geometric-mean error. Lower is better.

## A.3 Pairwise Win Rates

Aggregate errors summarise overall forecasting accuracy, while pairwise win rates measure how often one model outperforms another across tasks. Figure 11 and Figure 12 and Figure 13 and Figure 14 compare all four released Timestral sizes with the selected competitors on each benchmark. Each cell reports the row model’s win rate against the column model across the benchmark’s tasks, with lower error counting as a win and exact ties as half a win, following the fev definition \[28\]. Errors are compared before rounding, and all tasks receive equal weight.

We follow the official evaluation protocols for each benchmark; IND-Eval task errors come from our own evaluation runs described in Sec. A.2. For fev-bench, win rates use task errors rather than aggregate skill scores. Timestral-209M wins on a majority of tasks against every selected competitor on both metrics of each benchmark. Timestral-123M shows the same pattern on all four benchmarks.

![](images/556e752685d41735bf81c459c939ddd632370b4e27d9df4958fb775d18ab61e0.webp)

Figure 11: GIFT-Eval pairwise win rates for <span data-acronym-label="mase" data-acronym-form="singular+abbrv">mase</span> (top) and <span data-acronym-label="crps" data-acronym-form="singular+abbrv">crps</span> (bottom) across 97 dataset–frequency–horizon configurations. Rates above 50% favour the row model. <span data-acronym-label="crps" data-acronym-form="singular+abbrv">crps</span> uses the official nine-quantile approximation; TiRex-2 is the pretrained submission. Both panels order comparators by increasing aggregate <span data-acronym-label="mase" data-acronym-form="singular+abbrv">mase</span>.

![](images/556e752685d41735bf81c459c939ddd632370b4e27d9df4958fb775d18ab61e0.webp)

Figure 12: TIME pairwise win rates for <span data-acronym-label="mase" data-acronym-form="singular+abbrv">mase</span> (top) and <span data-acronym-label="crps" data-acronym-form="singular+abbrv">crps</span> (bottom) across 98 dataset–frequency–horizon configurations. Task errors follow the official leaderboard, averaging over series, forecast windows, and variates. Configurations are equally weighted, with ties counted as half a win; rates above 50% favour the row model. Both panels order comparators by increasing aggregate <span data-acronym-label="mase" data-acronym-form="singular+abbrv">mase</span>.

![](images/556e752685d41735bf81c459c939ddd632370b4e27d9df4958fb775d18ab61e0.webp)

Figure 13: fev-bench pairwise win rates for <span data-acronym-label="mase" data-acronym-form="singular+abbrv">mase</span> (top) and <span data-acronym-label="sql" data-acronym-form="singular+abbrv">sql</span> (bottom) across 100 official tasks. <span data-acronym-label="sql" data-acronym-form="singular+abbrv">sql</span> scales quantile loss by the context’s mean absolute seasonal error. Tasks are equally weighted, with ties counted as half a win; rates above 50% favour the row model. Both panels order comparators by decreasing MASE skill score.

![](images/556e752685d41735bf81c459c939ddd632370b4e27d9df4958fb775d18ab61e0.webp)

Figure 14: IND-Eval pairwise win rates for <span data-acronym-label="nmase" data-acronym-form="singular+abbrv">nmase</span> (top) and <span data-acronym-label="ncrps" data-acronym-form="singular+abbrv">ncrps</span> (bottom) across 187 forecasting tasks: all four Timestral sizes versus the eleven competitors in Fig. 10. Errors come from our evaluations under the official protocol. Tasks are equally weighted, with ties counted as half a win; aggregate errors instead weight datasets equally. Rates above 50% favour the row model. Both panels order comparators by increasing aggregate <span data-acronym-label="nmase" data-acronym-form="singular+abbrv">nmase</span>.

[^1]: <https://huggingface.co/collections/mistralai/timestral>

[^2]: <https://github.com/mistralai/timestral>
