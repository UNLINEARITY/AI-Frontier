# GSLM2: Multi-Stream Speech Representation Learning and Generative Spoken Language Modeling

[Official source](https://arxiv.org/abs/2611.01143)

## ABSTRACT

Generative spoken language models (SLMs) offer a route to learning linguistic structure purely from speech, yet they lag far behind text-based models in both capability and data scaling efficiency. We identify two bottlenecks underlying this gap: the limited linguistic quality of existing speech units and the reliance on a single stream of discrete units to represent speech. Multiple codebooks are widely used to encode acoustic features but rarely to represent speech semantics. We present GSLM2, which learns and models complementary properties of speech at multiple levels of abstraction. Its encoder, SpidR 2.0, uses self-supervised learn- ing with differentiable prediction heads to induce high-quality discrete units at multiple levels. A multi-stream SLM then jointly models these units using a shared temporal backbone, stream-specific predictors, and an autoregressive head that captures cross-stream dependencies. Across training data sizes and model scales, up to 6M hours and 6.5B parameters, GSLM2 consistently improves lin- guistic competence while scaling more efficiently with data. As a result, it sub- stantially narrows the gap between spoken and text-based LMs; across read and conversational speech domains, we shrink the gap by about two orders of magni- tude on sWuggy, sBLIMP, and tSC, while also outperforming competitive speech- text systems on all three tasks. We open-source the training code and model check- points at https://github.com/facebookresearch/gslm2.

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/e5/e50eaf85a94e0d2c5a314fd657e8bd09b4c3e5a74261437b04b90dfd50299eee.png)

Scaling trends for SLMs and Text LM trained on increasing amounts of internet- sourced conversational speech, up to 6M h.

p. 7
