# Timestral

[Official source](https://arxiv.org/abs/2610.37585)

## Abstract

We introduce Timestral, a family of four time series foundation models for proba- bilistic forecasting, with 5M, 28M, 123M, and 209M parameters. Timestral sets a new state of the art on GIFT-Eval, TIME, and fev-bench, where Timestral-209M and Timestral-123M take the top two places on every metric. We achieve this with three ingredients: Decoupled Horizon Forecasting (DHF), which separates prediction tokens from the causally encoded context, so that longer horizons are trained without masking context and each observed value is both a forecast tar- get and context for later forecasts; a covariate framework that natively supports known-future covariates within a causal architecture; and a two-stage pipeline that pretrains exclusively on a diverse, large-scale synthetic corpus before post-training on a mix of real and synthetic data with extended context. This report describes the model design and its benchmark results. Weights for all four models are available on Hugging Face1 and inference code on GitHub2.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/77/77ebdeee44823a354acab66891aafd7b3efa096da1584c196c2708f736c59831.png)

Figure 1: Forecast error against parameter count on GIFT-Eval, TIME, and fev-bench (lower is better; fev-bench skill scores are shown as one minus the skill score). The dashed and solid curves show the Pareto fronts without and with Timestral, respectively. All four Timestral models lie on the Pareto

p. 2

![Figure 5](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/f1/f15ae8d0b5c66ae139091b273be1b6b0c3184a04d71e2304c41c053656cc8d82.png)

Figure 5: Timestral training with DHF. Shared context and independent forecast blocks, with the corresponding attention mask above. Columns index queries and rows index keys. Context tokens attend causally to the context and never to prediction tokens; prediction tokens attend only to the

p. 7

![Figure 6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/18/18ab556fb7fdfb64d0a202c548a1a04f14572130a9218d57883fc8343004a10c.png)

Figure 6: GIFT-Eval results for all four Timestral models and the ten leading competitors by aggregate MASE. Both panels show the same models, ranked separately by each metric. Lower is better.

p. 10
