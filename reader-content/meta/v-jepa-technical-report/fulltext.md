---
id: meta:v-jepa-technical-report
title: Revisiting Feature Prediction for Learning Visual Representations from Video
source_url: https://arxiv.org/abs/2404.08471v1
source_sha256: fb84f79be128e7425263e8674fbc3f2ec991575c4b5880556cfb8f5fa9fd91ba
arxiv_id: 2404.08471
arxiv_version: v1
arxiv_eprint_sha256: ea1a010cff3cb1308845bbf6d7b55f5480af3ac1f21153e13174ec88ae767b89
arxiv_main_tex: paper.tex
---
# Revisiting Feature Prediction for Learning Visual Representations from Video

Adrien Bardes, Quentin Garrido, Jean Ponce, Xinlei Chen, Michael Rabbat, Yann LeCun, Mahmoud Assran, Nicolas Ballas

2026-12-11

# 1 Introduction

Humans possess the remarkable ability to map low-level signals originating from the retina into a semantic spatio-temporal understanding of the world; synthesizing notions such as objects and global motion \[55\]. A long-standing goal of the machine learning community is to identify the principles or objectives that may guide such unsupervised learning in humans \[19, 8, 32\]. One related hypothesis is based on the *predictive feature principle* \[51\], which posits that representations of temporally adjacent sensory stimuli should be predictive of each other.

![](images/47fc540996f5317a145576ada37bfe0561cdf6aa72798d3342abd53647d5a6d2.webp)

Figure 1: <span>V-JEPA</span> models pretrained on video learn versatile visual representations. It performs well on motion-based tasks (Something-Something-v2) and appearance-based tasks (Kinetics 400) without adaptation of the model’s parameters, i.e., using the same frozen backbone for both tasks.

In this work, we revisit feature prediction as a stand-alone objective for unsupervised learning of visual representations from video. Numerous advances in the field — such as the standard use of transformer architectures in vision \[16\], the maturing of masked autoencoding frameworks \[73, 7, 31\], query-based feature pooling \[12\], joint-embedding predictive architectures (JEPA) \[39, 4, 6\], and larger datasets — form a unique arsenal of tools, which we integrate in a modern and conceptually simple method, the *video joint-embedding predictive architecture* or V-JEPA, which is based solely on feature prediction, without using pretrained image encoders, text, negative examples, human annotations, or pixel-level reconstruction.

We seek to answer the simple question:

*How effective is feature prediction as a stand-alone objective for unsupervised learning from video with modern tools?*

To that end, we pretrain a family of V-JEPA models on a dataset of 2 million videos collected from publicly available datasets by combining a masked modeling prediction task with a joint-embedding predictive architecture (see Figure 2). We measure performance on several downstream image and video tasks, using both frozen evaluation and end-to-end fine-tuning. Our findings suggest that feature prediction can indeed serve as an effective stand-alone objective for unsupervised learning from video, while using significantly shorter training schedules than pixel prediction methods. Specifically:

- Feature prediction leads to versatile visual representations that perform well across downstream image and video tasks without adaption of the model’s weights; i.e., using a frozen backbone. V-JEPA achieves the best performance among methods we consider (+6% accuracy) on the SomethingSomething-v2 task, which requires fine-grained temporal understanding. V-JEPA is also competitive on tasks like Kinetics400, where appearance-based features are sufficient and hence state-of-the-art image models such as DINOv2 excel (Figure 1 and Table 4).

- Models trained with feature prediction are superior to pixel prediction approaches under a frozen evaluation protocol (attentive probing) and are competitive with pixel prediction under full fine-tuning, while using significantly shorter training schedules (Tables 4 and 4).

- Models trained with feature prediction are more label-efficient than pixel prediction approaches. Decreasing the available number of labeled examples results in an increase in the performance gap between V-JEPA and pixel-reconstruction models (Table 5).

# 2 Related Works

#### **Slow Features.**

One way to encourage temporally adjacent representations to be predictive of each other is to ensure that they vary slowly over time. Early works targeting predictive features encouraged representations of individual video frames to be locally temporally invariant, while preventing representation collapse by using spectral methods, as in SFA \[71\], SSA \[36\], and Simulated Fixations \[81\]. More recently, Goroshin et al. et al. \[23, 67\] train a siamese convolutional network to map the representations of two subsequent frames to the same point, while encouraging distant frames to have diverse representations via a pair-wise margin loss and a triplet loss, respectively. Other works \[45, 58, 17\] implement temporal invariance using noise-contrastive estimation \[28\]. Our exploration in this paper goes beyond temporal invariance and explores feature prediction using masked modeling.

#### **Predictive Features.**

Going beyond local invariance, a family of works trains a predictor network to map the representation of a frame or clip at one time-step to a distinct representation at another time-step. Srivastava et al. et al. \[56, 66, 69\] train such a video feature predictor network on top of a frozen pretrained image or video encoder. Unfreezing the target feature extractor, several methods train the video encoder and the predictor network simultaneously, while preventing collapse by using a supervised action forecasting loss \[21\], or by using the representations of distant clips as negative samples in a contrastive loss \[29, 30, 59\], often focusing on small convolutional encoders \[29, 30\]. The idea of learning a representation by predicting missing information in feature space is also core to the joint-embedding predictive architecture (JEPA) \[39\], which combines a siamese encoder with a predictor network. JEPAs have been successfully instantiated in several modalities, such as with audio data \[6\] and image data \[80, 46, 4\]. In this work, we extend this paradigm to video data by leveraging recent advances in self-supervised learning.

#### **Advances in Self-Supervised Learning.**

The use of vision transformers \[16, 41\] has become standard practice in self-supervised learning with joint-embedding architectures \[13, 10, 46, 80, 3\], and unlocked masked image modeling in pixel space by parameterizing the pixel decoder as a transformer with learnable mask tokens \[16, 73, 31, 7\], demonstrating a step-change in the representation quality of autoencoding methods \[65\]. This line of generative methods was subsequently extended to video data using spatio-temporal masking \[62, 18, 68, 33, 27\]. It was also recently shown that the representations of masked image autoencoders could be significantly improved by using learnable pooling mechanisms based on cross-attention \[12\]. Finally, through careful selection of design choices, the non-contrastive collapse prevention strategy in BYOL \[25\] was recently made to work with image feature prediction methods \[6, 4\], which demonstrated the ability to learn representations that can be leveraged for various downstream tasks without relying on invariance to hand-crafted image transformations.

#### **Feature Prediction versus Pixel Reconstruction.**

Approaches that predict in pixel space must dedicate significant model capacity and compute to capture all the low-level detail in the visual input. By contrast, approaches that predict in latent space have the flexibility to eliminate irrelevant or unpredictable pixel-level details from the target representation \[66\]. Predicting in representation space has been shown to lead to versatile representations that perform well across many downstream tasks through linear probing or low-shot adaptation \[4, 46, 3\], while demonstrating an efficiency gain during pretraining compared to pixel level reconstruction \[4, 6, 5\]. The works of Baevski et al. et al. \[5, 6\] additionally show that predicting in representation space results in competitive end-to-end fine-tuning performance in the image, audio and text domains. In this work, we extend these findings to the video modality.

# 3 Methodology: Video-JEPA

![](images/806cc02ed196b993de36413d1cf37cebb995a965587daeb003b5939479e45c9f.webp)

Figure 2: Joint-Embedding Predictive Architectures are trained to predict the representation of an input <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>y</mi><annotation encoding="application/x-tex">y</annotation></semantics></math> from the representation of another input <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math>. The additional variable <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>z</mi><annotation encoding="application/x-tex">z</annotation></semantics></math> provides the predictor with information about the transformation that computes <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>y</mi><annotation encoding="application/x-tex">y</annotation></semantics></math> from <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math>.

Our goal is to explore the effectiveness of feature prediction as a stand-alone objective for learning visual representations from video. To that end, we use a joint-embedding predictive architecture (JEPA) \[39\]; see Figure 2. The main idea behind a JEPA is to learn by predicting the representation of an input $y$ from the representation of another input $x$. The basic architecture is made up of an encoder, $E_\theta(\cdot)$, which computes the representation of the inputs, and a predictor, $P_\phi(\cdot)$, which predicts the representation of $y$ from the representation of $x$, conditioned on a variable $z$ indicating the transformation (or corruption) between $x$ and $y$. Conditioning on $z$ enables the generation of distinct predictions for various transformations of $x$.

## 3.1 Training Objective

We train our visual encoder $E_\theta(\cdot)$ to satisfy the constraint that representations computed from one part of the video, $y$, should be predictable from representations computed from another part of the video, $x$. The predictor network $P_\phi(\cdot)$, which maps the representation of $x$ to the representation of $y$, is trained simultaneously with the encoder, and is provided specification of the spatio-temporal positions of $y$ through the conditioning variable $z \gets \Delta_y$.

Naively implementing the objective using the regression $$\text{minimize}_{\theta,\phi}\quad \lVert P_\phi(E_\theta(x), \Delta_y) - E_\theta(y) \rVert_1,$$ would admit a trivial solution, where the encoder outputs a constant representation, regardless of its input. In practice, we use the following modified objective to prevent representation collapse, $$\begin{equation}

    \text{minimize}_{\theta,\phi}\quad \rVert P_\phi(E_\theta(x), \Delta_y) - \text{sg}(\overline{E}_\theta(y)) \lVert_1,
\end{equation}$$ where $\text{sg}(\cdot)$ denotes a stop-gradient operation, which does not backpropagate through its argument, and $\overline{E}_\theta(\cdot)$ is an exponential moving average of the network $E_\theta(\cdot)$. The use of an exponential-moving average feature extractor along with a stop-gradient and a predictor has been used as a collapse prevention strategy for image pretraining \[25\], and studied empirically \[73\] and theoretically \[61\]. In fact, the objective in equation (1) is similar to the loss of Assran et al. \[4\] used for image pretraining, but we modify it to use an $\ell_1$ regression, which we found to be more stable.

#### Theoretical motivation.

A theoretical motivation for the effectiveness of this collapse prevention strategy was proposed in Grill et al. \[25\] for the BYOL method. We provide a simple adaptation of their analysis for our $\ell_1$ loss. For ease of exposition, we will disregard the effect of the conditioning variable $z$ and consider one dimensional representations. Denote the representation $\overline{E}_\theta(y)$ by a random variable $Y$. The optimal predictor under equation (1) is thus given by the following functional expression, $$\begin{align*}
    P^\star(E_\theta(x)) &= \text{argmin}_{P} \lVert P(E_\theta(x)) - Y \rVert_1\\
    &= \text{median}(Y|E_\theta(x)).
\end{align*}$$ Substituting this expression for the optimal predictor into the loss function and evaluating the expected gradient of the encoder gives$$\nabla_\theta \mathbb{E} \lVert P^\star(E_\theta(x)) - Y \rVert_1 = \nabla_\theta  \text{MAD}(Y | E_\theta(x)),$$ where $\text{MAD}(\cdot\ | E_\theta(x))$ is the median absolute deviation of a random variable conditioned on $E_\theta(x)$. Thus, in the case where the predictor is optimal, the encoder must learn to capture as much information about the video as possible to minimize the deviation of the target. The hypothesis is that incorporating an exponential moving average to compute the representation of $y$ ensures that the predictor evolves faster than the encoder and remains close to optimal, thereby preventing collapse.

![](images/57eedcb94be5f0df4564453179d7b5c3928786606be7b8ec03ea175f0d04ec21.webp)

Figure 3: <span>*<span>V-JEPA</span>.*</span> Training operates on a video clip of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>T</mi><annotation encoding="application/x-tex">T</annotation></semantics></math> frames with spatial resolution <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>H</mi><mo>×</mo><mi>W</mi></mrow><annotation encoding="application/x-tex">H\times W</annotation></semantics></math>, flattened into a sequence of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>L</mi><annotation encoding="application/x-tex">L</annotation></semantics></math> tokens. (Left to right): We first obtain the input of the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math>-encoder by dropping tokens from the video clip. The <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math>-encoder then processes the masked video sequence, and outputs an embedding vector for each input token. Next, the outputs of the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math>-encoder are concatenated with a set of learnable mask tokens containing positional embeddings of the masked spatio-temporal patches. The predictor network processes the combined token sequence, and outputs an embedding vector for each mask token. The outputs of the predictor are then regressed to the prediction targets using an <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>1</mn></msub><annotation encoding="application/x-tex">L_1</annotation></semantics></math> loss. The prediction targets correspond to the output of the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>y</mi><annotation encoding="application/x-tex">y</annotation></semantics></math>-encoder.

## 3.2 Prediction Task: Predicting $y$ from $x$

The feature prediction task is based on a masked modeling formulation \[31, 62\]; i.e., regions $x$ and $y$ from the video are sampled using masking. To sample $y$ from a video, we sample several (possibly overlapping) spatially continuous blocks with various aspect ratios and repeat the spatial blocks across the entire temporal dimension of the video; $x$ is taken to be the complement. Masking a large continuous block that covers the full temporal dimension limits information leakage due to the spatial and temporal redundancy of videos, and results in a harder prediction task \[62\].

We leverage two types of masks: short-range masks, where we take the union of $8$ randomly sampled target blocks covering 15% of each frame, and long-range masks, where we take the union of $2$ randomly sampled target blocks covering 70% of each frame. In both cases, the aspect ratio for all sampled blocks is randomly chosen in the range $(0.75, 1.5)$. Given that both short-range and long-range masks are produced by sampling many blocks and taking their union, the result is an average masking ratio of $\sim90\%$. We refer to our masking strategy as multi-block, and compare it to other possible masking strategies in Section 4.

## 3.3 Network Parameterization

We use a Vision Transformer (ViT) \[16, 2\] as our video backbone. To process a video with a transformer network, we split the video clip into a 3D grid of $L$ spatio-temporal patches, where a patch consists of a $16\times16$ pixel block spanning $2$ consecutive frames; we refer to these spatio-temporal patches as tokens. This sequence of tokens is then directly processed by the stack of transformer blocks. Inputs $x$ and $y$ correspond to masked regions of a video, we apply the video masks by simply dropping a subset of the tokens. We apply masking at the input of the $x$-encoder, and at the output of the $y$-encoder to construct contextualized targets \[6\]. The encoder is parameterized using standard ViT networks, while the predictor is a narrow transformer implemented using $12$ blocks with an embedding dimension of $384$. Taking inspiration from masked autoencoders \[31\], our predictor takes as input the sequence of embeddings produced by the $x$-encoder as well as a sequence of learnable mask tokens with positional embeddings indicating the spatio-temporal positions of the $y$ tokens. The output of the predictor is an embedding vector for each mask token; see Figure 3 and refer to Appendix 9 for more details.

|  |  | *Frozen Evaluation* | *Fine-Tuning* |  |  |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-5 (l)6-6 |  | **K400** | **SSv2** | **IN1K** | **K400-ft** |
| **Target** | **Arch.** | (16$\times$1$\times$1) | (16$\times$1$\times$1) |  | (16$\times$5$\times$3) |
| Pixels | ViT-L/16 | 68.6 | 66.0 | 73.3 | 85.4 |
| Features | ViT-L/16 | **73.7** | **66.2** | **74.8** | **85.6** |

|  |  |  | *Frozen Evaluation* |  |  |  |
|:---|:---|---:|:--:|:--:|:--:|:--:|
| 4-6 |  |  | **K400** | **SSv2** | **IN1K** | **Avg.** |
| **Arch.** | **Data** | **\#Samples** | (16$\times$1$\times$1) | (16$\times$1$\times$1) |  |  |
| ViT-L/16 | K710 | 700K | **75.8** | 63.2 | 73.7 | 70.9 |
|  | K710+SSv2 | 900K | 72.9 | **67.4** | 72.8 | 71.0 |
|  | K710+HT | 1900K | 74.5 | 64.2 | **74.8** | 71.1 |
|  | VideoMix2M | 2000K | 73.7 | 66.2 | **74.8** | **71.5** |
| ViT-H/16 | K710+SSv2 | 900K | **75.7** | 66.8 | 73.7 | 72.0 |
|  | VideoMix2M | 2000K | 74.0 | **68.5** | **75.9** | **72.8** |

## 3.4 Pretraining Data and Evaluation Setup

#### **Pretraining.**

We combine several public datasets to construct an unsupervised video pretraining dataset, which we refer to as VideoMix2M. Specifically, we combine the videos from HowTo100M (HT) \[43\], Kinetics-400/600/700 (K710) \[35\], and Something-Something-v2 (SSv2) \[24\], and remove any overlap with the validation sets of Kinetics-400/600/700 and Something-Something-v2, resulting in approximately 2 million videos. We train a ViT-L/16, a ViT-H/16, and a ViT-H/16$_{384}$ transformer model on VideoMix2M. We use a batch size of 3072 for the ViT-L/16 and ViT-H/16 models, and a batch size of 2400 for the ViT-H/16$_{384}$ model. Each model takes as input a video clip of 16 frames sampled with a frame-skip of 4, corresponding to roughly 3 second clips on average. The ViT-L/16 and ViT-H/16 process the video at a spatial resolution of 224, while the ViT-H/16$_{384}$ uses an input resolution of 384; cf. Appendix 10.

#### **Evaluations.**

Pretrained models are evaluated on downstream video and image tasks. On video tasks, we use a subset of the VideoGLUE benchmark \[77\] to test for various capabilities; specifically, we investigate action recognition on Kinetics-400 (K400) \[35\], motion classification on Something-Something-v2 (SSv2) \[24\], and action localization on AVA \[26\]. Action classification on Kinetics evaluates the appearance-based understanding of the model, as many action classes in the dataset can be inferred from the presence of specific objects in the video \[54\]. Motion classification on Something-Something-v2 evaluates the temporal understanding of the model, as action classes in the dataset are decoupled from the appearance/presence of specific objects in the video \[24\]. Finally, action localization on AVA evaluates the ability of the model to understand and localize motions in the video. We follow standard practice and report accuracy on K400 and SSv2 by sampling several spatial and temporal views. For static image tasks, we explore object recognition on ImageNet \[52\], scene classification on Places205 \[79\], and fine-grained recognition on iNaturalist 2021 \[63\].

# 4 What Matters for Learning Representations from Video?

In this section we isolate the contributions of several design choices, including: a) the use of a feature prediction versus pixel prediction objective, b) the construction of the pretraining data distribution, c) the feature pooling strategy for leveraging the model’s representations in downstream tasks, and d) the masking strategy, towards identifying: what to predict from what?

## 4.1 Predicting Representations versus Pixels

We first ablate the effect of computing the prediction loss in representation space. We train a pair of ViT-L/16 models using either a V-JEPA feature prediction loss, or a mean-squared error loss with the normalized pixel values, as in masked autoencoders \[31\], and perform a sweep over the learning rate and weight decay schedules for both approaches. All models are pretrained on VideoMix2M for 90K iterations with a batch size of 3072 using multi-block masking. We examine performance on Kinetics-400 (K400), Something-Something-v2 (SSv2), and ImageNet-1K (IN1K), using a frozen backbone with an attentive probe, and report top-1 accuracy using a single center view. We also examine end-to-end fine-tuning performance of the models on Kinetics-400.

Results of this comparison are reported in Table 1 and indicate that predicting in feature space provides a consistent performance improvement over pixel space prediction in both frozen evaluation of the video backbone, as well as end-to-end fine-tuning.

## 4.2 Pretraining Data Distribution

Next we study the impact of the pretraining data distribution in Table 1. Leveraging large scale datasets has been critical for enabling the surge of advancements in other modalities, such as text and images \[34, 14\]. We investigate whether a similar trend holds for video data. To control for the possible confounding variable of compute budget, we pretrain all models in Table 1 for 90K iterations using a batch-size of 3072. We report downstream results on K400, SSv2, and IN1K using a frozen backbone with an attentive probe, and report top-1 accuracy using a single center view.

Table 1 shows that average performance across tasks monotonically increases as we increase the size of the pretraining dataset, but the best task-specific performance is obtained by independently selecting the pretraining data for each specific downstream task. For instance, the L/16 obtains its best SSv2 performance when pretrained on K710+SSv2, its best K400 performance when pretrained only on K710, and its best IN1K performance when pretrained only on K710+HT. The best average performance across all tasks is achieved by pretraining VideoMix2M, which combines all the data sources. Similarly, the H/16 pretrained on K710+SSv2 achieves a greater K400 score than the H/16 pretrained on VideoMix2M, however, the top performing H/16 on average is pretrained on VideoMix2M.

|  |  | *Frozen Evaluation* |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|
| 3-6 |  | **K400** | **SSv2** |  |  |
|  |  | (16$\times$1$\times$1) | (16$\times$1$\times$1) |  |  |
| **Method** | **Arch.** | Avg. | Att. | Avg. | Att. |
| V-JEPA | ViT-L/16 | 56.7 | **73.7** | 50.1 | **66.2** |

Table 2: *Average Pooling vs. Adaptive Pooling.* We pool the feature map output by the frozen V-JEPA encoder using an attentive probe, which is then fed into a linear classifier for downstream supervised tasks (K400 and SSv2). We evaluate two pooling strategies: 1) average pooling (Avg.), and attentive pooling (Att.). Results are reported using a single center view. Using adaptive pooling with a cross-attention layer leads to improvements of $+17.3$ points on K400 and $+16.1$ points on SSv2.

## 4.3 Evaluation: Attentive Probing

Next we explore the feature pooling strategy for applying the model’s representations in downstream tasks. Since the prediction objective in equation (1) is unnormalized, there is no a priori reason for the encoder to yield a linearly separable subspace \[11\]. Thus, rather than using a linear operation (averaging) to pool the features output of the frozen backbone, we explore a learnable non-linear pooling strategy. Specifically, when evaluating the frozen pretrained backbone on downstream tasks, we learn a cross-attention layer with a learnable query token. The output of the cross-attention layer is then added back to the query token (residual connection), and then fed into two-layer MLP with a single GeLU activation, followed by a LayerNorm, and finally a linear classifier.

In Table 2 we see that using adaptive pooling with a learnable cross-attention layer leads to a significant improvement of $+17$ points on K400 and $+16.1$ points on SSv2. Using an attentive-probe is also beneficial for other baseline models as reported in Appendix 12.

## 4.4 Prediction Task: Predicting $y$ from $x$

We conduct an ablation on the masking strategy used in V-JEPA pretraining. We examine the following masking strategies: `random-tube[r]` in which $x$ is obtained by removing a random fraction $r$ of tubes (spatial patches extended across the entire temporal duration) from the video, `causal multi-block[p]` in which $x$ is restricted to the first $p$ frames of the 16-frame video, which are then masked with a random set of spatio-temporal blocks, and `multi-block` in which $x$ obtained by masking a random set of spatio-temporal blocks from the entire video. Spatio-temporal blocks are sampled using the parameters described in Section 3.2; an ablation on the size and quantity of masked spatio-temporal blocks is provided in Appendix 12.4.

|  | *Frozen Evaluation* |  |  |
|:---|:--:|:--:|:--:|
| 2-4 | **K400** | **SSv2** | **IN1K** |
| **Masking** | (16$\times$1$\times$1) | (16$\times$1$\times$1) |  |
| `random-tube[0.9] ` | 51.5 | 46.4 | 55.6 |
| `causal multi-block[6] ` | 61.3 | 49.8 | 66.9 |
| `causal multi-block[12] ` | 71.9 | 63.6 | 72.2 |
| `multi-block ` | **72.9** | **67.4** | **72.8** |

Table 3: *Ablating Prediction Task.* Models are ViT-L/16 networks pretrained on K710 and SSv2 and evaluated with an attentive probe using a single center view. The region $x$ is sampled by masking spatio-temporal regions in the video; $y$ is the mask complement. **1) random-tube\[r\]:** $x$ is obtained by masking a fraction $r$ of tubes (spatial patches extended across the entire temporal duration) from the video, **2) causal multi-block\[p\]:** $x$ is restricted to the first $p$ frames of the 16-frame video, which are then masked with a random set of spatio-temporal blocks, **3) multi-block**: $x$ is obtained by masking a random set of spatio-temporal blocks from the entire video. Best performance obtained by using multiblock masking.

Table 3 indicates that the best results are obtained by sampling $x$ using a *multi-block* strategy, wherein the network is forced to make predictions after removing large continuous blocks in the video. When $x$ is only sampled from the first few frames of the video, as in the *causal multi-block* strategy, we observe a decrease in downstream performances. Finally, the *random-tube* strategy, wherein 90% of the tubes in the video are randomly masked, leads to features of low-semantic quality when combined with our feature prediction objective.

|  |  |  |  | *Frozen Evaluation w/ Att. Pooling* | *Fine-Tuning* |  |  |  |  |  |  |
|:---|:---|---:|---:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 5-10 (l)11-12 |  | **\#Samples** |  | **K400** | **SSv2** | **AVA** | **IN1K** | **Places205** | **iNat21** | **K400-ft** | **SSv2-ft** |
| **Method** | **Arch.** | **Seen** | **Iter.** | (16$\times$8$\times$3) | (16$\times$2$\times$3) |  |  |  |  | (16$\times$5$\times$3) | (16$\times$2$\times$3) |
| ***Methods pretrained using pixel prediction*** |  |  |  |  |  |  |  |  |  |  |  |
| OmniMAE | ViT-L/16 | 2400M | 1170K | 65.6 | 60.6 | 14.4 | **75.1** | 59.8 | 66.1 | 84.0 | 74.2 |
| VideoMAE | ViT-L/16 | 410M | 400K | 77.8 | 65.5 | 21.6 | 71.1 | 59.3 | 64.6 | 85.4 | 74.3 |
| Hiera | Hiera-L | 770M | 1500K | 75.5 | 64.2 | 15.8 | 68.9 | 58.5 | 56.9 | **87.3** | **75.1** |
| V-JEPA | ViT-L/16 | 270M | 90K | **80.8** | **69.5** | **25.6** | 74.8 | **60.3** | **67.8** | 85.6 | **75.1** |

|  |  |  |  | *Video Tasks* | *Image Tasks* |  |  |  |  |
|:---|:---|---:|---:|:--:|:--:|:--:|:--:|:--:|:--:|
| 5-7 (l)8-10 |  |  |  | **K400** | **SSv2** | **AVA** | **IN1K** | **Places205** | **iNat21** |
| **Method** | **Arch.** | **Params.** | **Data** | (16$\times$8$\times$3) | (16$\times$2$\times$3) |  |  |  |  |
| ***Methods pretrained on Images*** |  |  |  |  |  |  |  |  |  |
| I-JEPA | ViT-H/16$_{512}$ | 630M | IN22K | 79.7 | 50.0 | 19.8 | 84.4 | 66.5 | 85.7 |
| OpenCLIP | ViT-G/14 | 1800M | LAION | 81.8 | 34.8 | 23.2 | 85.3 | **70.2** | 83.6 |
| DINOv2 | ViT-g/14 | 1100M | LVD-142M | **83.4** | 50.6 | 24.3 | **86.2** | 68.4 | **88.8** |
| ***Methods pretrained on Videos*** |  |  |  |  |  |  |  |  |  |
| MVD | ViT-L/16 | 200M | IN1K+K400 | 79.4 | 66.5 | 19.7 | 73.3 | 59.4 | 65.7 |
| OmniMAE | ViT-H/16 | 630M | IN1K+SSv2 | 71.4 | 65.4 | 16.0 | 76.3 | 60.6 | 72.4 |
| VideoMAE | ViT-H/16 | 630M | K400 | 79.8 | 66.2 | 20.7 | 72.3 | 59.1 | 65.5 |
| VideoMAEv2 | ViT-g/14 | 1100M | Un.Hybrid | 71.2 | 61.2 | 12.9 | 71.4 | 60.6 | 68.3 |
| Hiera | Hiera-H | 670M | K400 | 77.0 | 64.7 | 17.5 | 71.4 | 59.5 | 61.7 |
| V-JEPA | ViT-L/16 | 200M | VideoMix2M | 80.8 | 69.5 | 25.6 | 74.8 | 60.3 | 67.8 |
|  | ViT-H/16 | 630M |  | **82.0** | 71.4 | **25.8** | 75.9 | 61.7 | 67.9 |
|  | ViT-H/16$_{384}$ | 630M |  | 81.9 | **72.2** | 25.0 | **77.4** | **62.8** | **72.6** |

# 5 Comparison with Prior Work

In Section 5.1, we investigate the impact of feature prediction by comparing V-JEPA with video approaches that rely on pixel prediction, while using a similar architecture for all baselines. Subsequently, in Section 5.2, we remove the architectural constraint and report the best performance across architectures for self-supervised video and image pretraining approaches. Finally, we explore the label-efficiency of V-JEPA relative to other self-supervised video pretraining approaches in Section 5.3. We further detail the evaluation setup in Appendix 11.

## 5.1 Comparison with Pixel Prediction

To investigate the effectiveness of feature prediction pretraining, we first compare V-JEPA to video masked modeling models relying on a pixel prediction loss. We control for the possible confounding factor of model architecture by evaluating all models using either a ViT-L/16 encoder, or a Hiera-L encoder, which has a similar number of parameters. For the pixel prediction baselines we consider VideoMAE \[62, 68\], which trains vision transformer autoencoders exclusively on video, Hiera \[53\], which trains a hierarchical transformer autoencoder on video, and OmniMAE \[22\], which trains a vision transformer autoencoder on static images and video simultaneously.

Table 4 examines both frozen evaluation with an attentive probe on downstream video and image tasks, as well as end-to-end fine-tuning. In frozen evaluation, V-JEPA outperforms the baselines on all downstream tasks, except ImageNet, where we achieve $74.8\%$ compared to $75.1\%$ of an OmniMAE model trained directly on ImageNet; hence, V-JEPA achieves comparable ImageNet performance despite only pretraining on video.

Under the fine-tuning protocol, V-JEPA also achieves the best performance of any model trained with a ViT-L/16, and matches the performance of the Hiera-L on SSv2, which benefits from a hierachical prior \[53\]. The V-JEPA models achieve this result while processing significantly fewer samples during pretraining (Figure 4), demonstrating the efficiency of feature prediction as a learning principle.

![](images/db39be3240748d1ae7270757b68e02b66f3c43ad1556de4d2e6fab425ac41abc.webp)

Figure 4: <span>*SSv2 fine-tuning performance vs. Samples Seen.*</span> We report SSv2 fine-tuning for <span>V-JEPA</span> and pixel-reconstruction baselines using a ViT-L/16 or Hiera-L architecture. <span>V-JEPA</span> outperforms all pixel-reconstruction methods using a ViT-L/16 and matches the Hiera-L performance while seeing significantly less samples during pretraining.

## 5.2 Comparison with State-of-the-Art

Next, in Table 4, we inspect how the V-JEPA models pretrained on video stack up next to the largest state-of-the-art self-supervised image and video models when freezing the backbone encoder and training an attentive probe on top. Our image pretrained baselines include OpenCLIP \[14\], DINOv2 \[46\], and I-JEPA \[4\]. The OpenCLIP model is trained with a contrastive image-text alignment objective, DINOv2 and I-JEPA are trained with self-supervision. These models are known to excel in their frozen-evaluation performance \[46\]; i.e., their ability to produce visual features that can be applied to many downstream tasks simultaneously, without end-to-end fine-tuning, and thus provide highly competitive baselines. Our video pretrained baselines include VideoMAE \[62\], OmniMAE \[22\], Hiera \[53\], VideoMAEv2 \[68\], and MVD \[69\]. The OpenCLIP, DINOv2 and VideoMAEv2 models are parameterized as Giant/Gigantic vision transformer architectures containing over 1B parameters trained on large-scale image or video datasets.

![](images/fe749fbd1f0482c52ef77fe6eed71a82bf481830e61b39efae928bc04988f735.webp)

Figure 5: <span>*SSv2 frozen-evaluation performance vs. Pretraining Time.*</span> Wallclock times for all methods are measured on a single GPU with a batch size of 10 clips, using the official codebases for VideoMAE and VideoMAEv2, and linearly extrapolated assuming a global batch size of 2400 samples. However, note that the SSv2 accuracies of video pixel prediction methods are actually obtained with small batch sizes and significantly longer training schedules. <span>V-JEPA</span> outperforms pixel-reconstruction methods while training significantly faster.

|  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|
|  |  | *Frozen Evaluation* |  |  |  |  |  |
|  |  | **K400** | **SSv2** |  |  |  |  |
|  |  | (16$\times$8$\times$3) | (16$\times$2$\times$3) |  |  |  |  |
| 3-5 (l)6-8 |  | 5% | 10% | 50% | 5% | 10% | 50% |
| **Method** | **Arch.** | ($\sim$29 samples per class) | ($\sim$58 samples per class) | ($\sim$287 samples per class) | ($\sim$48 samples per class) | ($\sim$96 samples per class) | ($\sim$440 samples per class) |
| MVD | ViT-L/16 | 62.6 $\pm$ 0.2 | 68.3 $\pm$ 0.2 | 77.2 $\pm$ 0.3 | 42.9 $\pm$ 0.8 | 49.5 $\pm$ 0.6 | 61.0 $\pm$ 0.2 |
| VideoMAE | ViT-H/16 | 62.3 $\pm$ 0.3 | 68.5 $\pm$ 0.2 | 78.2 $\pm$ 0.1 | 41.4 $\pm$ 0.8 | 48.1 $\pm$ 0.2 | 60.5 $\pm$ 0.4 |
| VideoMAEv2 | ViT-g/14 | 37.0 $\pm$ 0.3 | 48.8 $\pm$ 0.4 | 67.8 $\pm$ 0.1 | 28.0 $\pm$ 1.0 | 37.3 $\pm$ 0.3 | 54.0 $\pm$ 0.3 |
| V-JEPA | ViT-H/16 | 67.0 $\pm$ 0.2 | 72.1 $\pm$ 0.1 | 80.2 $\pm$ 0.2 | 51.9 $\pm$ 0.3 | 57.5 $\pm$ 0.4 | 67.3 $\pm$ 0.2 |
|  | ViT-H/16$_{384}$ | **68.2 $\pm$ 0.2** | **72.8 $\pm$ 0.2** | **80.6 $\pm$ 0.2** | **54.0 $\pm$ 0.2** | **59.3 $\pm$ 0.5** | **67.9 $\pm$ 0.2** |

#### **Comparison with video models.**

Compared to large-scale video baselines, the V-JEPA models outperform all previous models on every downstream video and image task with notable margin (see Table 4). Our H/16 model outperforms the largest publicly available VideoMAE, VideoMAEv2, OmniMAE, MVD, and Hiera models by at least $+5$ points in motion understanding (Something-Something-v2), $+2$ points in action recognition (Kinetics-400), $+5$ points on action detection (AVA), $+1$ point on object recognition (ImageNet-1K), $+2$ points in scene recognition (Places205), and $+0.2$ points on fine-grained recognition (iNaturalist). Moreover, when comparing pretraining wallclock time in Figure 5, we see that V-JEPA achieves this performance with a roughly $2\times$ speedup compared to the large pixel prediction models.

#### **Comparison with image models.**

On tasks that require a fine-grained understanding of motion (Something-Something-v2), the V-JEPA models provide a major improvement (over $+21$ points) compared to large-scale image baselines, such as DINOv2, OpenCLIP, and I-JEPA. Self-supervised pretraining from videos allows to model dynamic concepts that are not easily learned from static image datasets. Similarly, we observe that the V-JEPA models outperform image-based pretraining on action localization.

On Kinetics-400, we find image models to perform well; e.g., while DINOv2 \[46\] previously reported $78.4\%$ on K400 with a linear probe, we improve the frozen evaluation of the g/14 model to $83.4\%$ by using an attentive probe. In this case, our H/16 model achieves $82.0\%$ top-1 accuracy. It is worth noting that the label for many Kinetics videos can be inferred using appearance-based cues, without requiring an understanding of motion \[54\].

The V-JEPA models narrow the gap with image models on image classification tasks. In particular, V-JEPA achieves a score of $77.4\%$ on ImageNet using a one-layer attentive probe, which can be further improved to $\bf{77.9\%}$ using a two-layer attentive probe. More generally, we hypothesize that the datasets used to train V-JEPA and other video models are too constrained and lack the visual diversity of the internet-scale pretraining data used by the images models; as such, there is value in focusing future work on building diverse publicly available video datasets.

## 5.3 Label-efficiency

We examine the label-efficiency of V-JEPA compared to other self-supervised video models by measuring the ability of the pretrained backbones to adapt to downstream tasks with few labels. Specifically, we investigate the performance of the frozen models on Kinetics-400 and Something-Something-v2 as we vary the percentage of labeled examples from each dataset available for training the attentive probe. We train the probes in several low-shot settings: using either 5% of the train set, 10%, or 50%, and take 3 random splits in each setting to obtain more robust metrics, resulting in 9 different evaluation experiments for each model. Table 5 reports the mean performances and standard deviation using the K400 and SSv2 validation sets.

We find V-JEPA to be more label-efficient than other self-supervised video models: decreasing the available number of labeled examples for training the attentive probe results in an increase in the performance gap between V-JEPA and the other models. In particular, the performance of the largest V-JEPA model on K400 drops by 12% to 68.2% top-1 when we reduce the number of labeled examples by a factor of $10\times$ (from roughly 287 examples per class to 29 examples per class). By contrast, VideoMAEv2 drops by 30% to 37.0% top-1, VideoMAE drops by 15.9% to 62.3% top-1, and MVD drops by 14.6% to 62.6% top-1.

Similar observations hold on SSv2. The performance of the largest V-JEPA model on SSv2 drops by 13.9% to 54.0% top-1 when we reduce the number of labeled examples by a factor of $10\times$ (from roughly 440 examples per class to 48 examples per class). By contrast, VideoMAEv2 drops by 26% to 28.0% top-1, VideoMAE drops by 19.1% to 41.4% top-1, and MVD drops by 18.1% to 42.9% top-1.

# 6 Evaluating the Predictor

Next, we seek to qualitatively inspect the V-JEPA models. Recall that the predictor network in V-JEPA predicts the representations of a masked spatio-temporal region $y$ from a visible region $x$, given the positional information of the masked regions (see Section 3). To qualitatively investigate the grounding of the feature-space predictions, we freeze the pretrained encoder and predictor networks and train a conditional diffusion decoder to map the V-JEPA predictions to interpretable pixels. Notably, the decoder is only fed the representations predicted for the missing regions of the video, and does not have access to the unmasked regions of the video (see Figure 6).

![](images/a7edb15b5289e04e10e83b4116c9236d57af3d5570095716d4bc7f88fb334670.webp)

Figure 6a: <span>**Visualization Methodology.**</span> We train a conditional diffusion model to decode the <span>V-JEPA</span> feature-space predictions to interpretable pixels; the pretrained <span>V-JEPA</span> encoder and predictor networks are kept frozen in this process. The decoder is only fed the representations predicted for the missing regions of the video, and does not have access to the unmasked regions of the video.

![](images/7f186cc5e1f2a35e134f928e6e457eecc309918c66aa067067aa8de9b415e7e7.webp)

Figure 6b: <span>**Visualizations.**</span> <span>*First Row:*</span> Masked videos used as input to the <span>V-JEPA</span> models (a pretrained ViT-H/16 encoder and its corresponding predictor network). <span>*Other rows:*</span> Bounding boxes contain various samples from the decoder overlayed on the original video. <span>V-JEPA</span> is not a generative model and the decoder does not have access to the context (first row), so we do not expect samples to exactly match the input. This experiment qualitatively illustrates what information is encoded and predicted by <span>V-JEPA</span>. In particular, characteristics that are common across samples represent information that is encoded in the <span>V-JEPA</span> predictions. <span>V-JEPA</span> generates predictions that are spatially and temporally coherent with unmask region of the video. The predictions also capture consistent motion through time.

Figure 6: <span>*Qualitative Analysis.*</span> Offline visualizations of the <span>V-JEPA</span> feature-space predictions.

Given a masked video, we use the V-JEPA pretrained models to predict the representations of the missing regions, and then use the decoder to project the representations to pixel space. Figure 6 shows decoder outputs for various random seeds. Qualities that are common across samples represent information that is contained in the predictor representation.

Figure 6 shows that the V-JEPA feature predictions are indeed grounded, and exhibit spatio-temporal consistency with the unmasked regions of the video. Specifically, the samples in Figure 6 show that the V-JEPA predictor correctly captures positional uncertainty and produces a variety of visual objects at various locations with consistent motion. Some of the samples also demonstrate an understanding of object-permanence, as the visual objects remain consistent after partial occlusion.

# 7 Conclusion

In this work, we explored the effectiveness of feature prediction as a stand-alone objective for unsupervised learning from video and introduced V-JEPA, a collection of vision models trained solely using a self-supervised feature prediction objective. The V-JEPA models demonstrate the ability to solve various downstream image and video tasks without adaption of the model parameters, and outperform previous video representation learning approaches in frozen evaluation on action recognition, spatio-temporal action detection, and image classification tasks. Additionally, we show that pretraining V-JEPA on videos is particularly effective for solving downstream tasks requiring fine-grained motion understanding, while large-scale image models trained on internet scale datasets fall short on such tasks. Finally, we empirically observed that V-JEPA models are label-efficient learners, and exhibit good performance on downstream tasks, even when only few labeled examples are available.

## References

[1] Hassan Akbari, Liangzhe Yuan, Rui Qian, Wei-Hong Chuang, Shih-Fu Chang, Yin Cui, and Boqing Gong. Vatt: Transformers for multimodal self-supervised learning from raw video, audio and text. *Advances in Neural Information Processing Systems*, 34: 24206–24221, 2021.

[2] Anurag Arnab, Mostafa Dehghani, Georg Heigold, Chen Sun, Mario Lucic, and Cordelia Schmid. Vivit: A video vision transformer. In *Proceedings of the IEEE international conference on computer vision*, 2021.

[3] Mahmoud Assran, Mathilde Caron, Ishan Misra, Piotr Bojanowski, Florian Bordes, Pascal Vincent, Armand Joulin, Michael Rabbat, and Nicolas Ballas. Masked siamese networks for label-efficient learning. *arXiv preprint arXiv:2204.07141*, 2022.

[4] Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Michael Rabbat, Yann LeCun, and Nicolas Ballas. Self-supervised learning from images with a joint-embedding predictive architecture. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 15619–15629, 2023.

[5] Alexei Baevski, Arun Babu, Wei-Ning Hsu, and Michael Auli. Efficient self-supervised learning with contextualized target representations for vision, speech and language. *arXiv preprint arXiv:2212.07525*, 2022.

[6] Alexei Baevski, Wei-Ning Hsu, Qiantong Xu, Arun Babu, Jiatao Gu, and Michael Auli. Data2vec: A general framework for self-supervised learning in speech, vision and language. *arXiv preprint arXiv:2202.03555*, 2022.

[7] Hangbo Bao, Li Dong, and Furu Wei. Beit: Bert pre-training of image transformers. *arXiv preprint arXiv:2106.08254*, 2021.

[8] Pietro Berkes and Laurenz Wiskott. Slow feature analysis yields a rich repertoire of complex cell properties. *Journal of vision*, 5 (6): 9–9, 2005.

[9] Mathilde Caron, Ishan Misra, Julien Mairal, Priya Goyal, Piotr Bojanowski, and Armand Joulin. Unsupervised learning of visual features by contrasting cluster assignments. *arXiv preprint arXiv:2006.09882*, 2020.

[10] Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, Piotr Bojanowski, and Armand Joulin. Emerging properties in self-supervised vision transformers. *arXiv preprint arXiv:2104.14294*, 2021.

[11] Ting Chen, Simon Kornblith, Mohammad Norouzi, and Geoffrey Hinton. A simple framework for contrastive learning of visual representations. *preprint arXiv:2002.05709*, 2020.

[12] Xiaokang Chen, Mingyu Ding, Xiaodi Wang, Ying Xin, Shentong Mo, Yunhao Wang, Shumin Han, Ping Luo, Gang Zeng, and Jingdong Wang. Context autoencoder for self-supervised representation learning. *arXiv preprint arXiv:2202.03026*, 2022.

[13] Xinlei Chen, Saining Xie, and Kaiming He. An empirical study of training self-supervised vision transformers. *arXiv preprint arXiv:2104.02057*, 2021.

[14] Mehdi Cherti, Romain Beaumont, Ross Wightman, Mitchell Wortsman, Gabriel Ilharco, Cade Gordon, Christoph Schuhmann, Ludwig Schmidt, and Jenia Jitsev. Reproducible scaling laws for contrastive language-image learning. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 2818–2829, 2023.

[15] Ekin Dogus Cubuk, Barret Zoph, Vijay Mane, Dandelion andVasudevan, and Quoc V. Le. Autoaugment: Learning augmentation policies from data. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 2019.

[16] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, et al. An image is worth 16x16 words: Transformers for image recognition at scale. *arXiv preprint arXiv:2010.11929*, 2020.

[17] Christoph Feichtenhofer, Haoqi Fan, Bo Xiong, Ross Girshick, and Kaiming He. A large-scale study on unsupervised spatiotemporal representation learning. *Proceedings of the IEEE conference on computer vision and pattern recognition*, 2021.

[18] Christoph Feichtenhofer, Yanghao Li, Kaiming He, et al. Masked autoencoders as spatiotemporal learners. *Advances in neural information processing systems*, 35: 35946–35958, 2022.

[19] David J Field. What is the goal of sensory coding? *Neural computation*, 6 (4): 559–601, 1994.

[20] Spyros Gidaris, Andrei Bursuc, Nikos Komodakis, Patrick Pérez, and Matthieu Cord. Learning representations by predicting bags of visual words. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 6928–6938, 2020.

[21] Rohit Girdhar and Kristen Grauman. Anticipative video transformer. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 13505–13515, 2021.

[22] Rohit Girdhar, Alaaeldin El-Nouby, Mannat Singh, Kalyan Vasudev Alwala, Armand Joulin, and Ishan Misra. Omnimae: Single model masked pretraining on images and videos. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 10406–10417, 2023.

[23] Ross Goroshin, Joan Bruna, Jonathan Tompson, David Eigen, and Yann LeCun. Unsupervised learning of spatiotemporally coherent metrics. In *Proceedings of the IEEE international conference on computer vision*, pages 4086–4093, 2015.

[24] Raghav Goyal, Samira Ebrahimi Kahou, Vincent Michalski, Joanna Materzynska, Susanne Westphal, Heuna Kim, Valentin Haenel, Ingo Fruend, Peter Yianilos, Moritz Mueller-Freitag, et al. The" something something" video database for learning and evaluating visual common sense. In *Proceedings of the IEEE international conference on computer vision*, pages 5842–5850, 2017.

[25] Jean-Bastien Grill, Florian Strub, Florent Altché, Corentin Tallec, Pierre H Richemond, Elena Buchatskaya, Carl Doersch, Bernardo Avila Pires, Zhaohan Daniel Guo, Mohammad Gheshlaghi Azar, et al. Bootstrap your own latent: A new approach to self-supervised learning. *arXiv preprint arXiv:2006.07733*, 2020.

[26] Chunhui Gu, Chen Sun, David A Ross, Carl Vondrick, Caroline Pantofaru, Yeqing Li, Sudheendra Vijayanarasimhan, George Toderici, Susanna Ricco, Rahul Sukthankar, et al. Ava: A video dataset of spatio-temporally localized atomic visual actions. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 6047–6056, 2018.

[27] Agrim Gupta, Jiajun Wu, Jia Deng, and Li Fei-Fei. Siamese masked autoencoders. *arXiv preprint arXiv:2305.14344*, 2023.

[28] Michael U Gutmann and Aapo Hyvärinen. Noise-contrastive estimation of unnormalized statistical models, with applications to natural image statistics. *Journal of machine learning research*, 13 (2), 2012.

[29] Tengda Han, Weidi Xie, and Andrew Zisserman. Video representation learning by dense predictive coding. In *Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops*, pages 0–0, 2019.

[30] Tengda Han, Weidi Xie, and Andrew Zisserman. Memory-augmented dense predictive coding for video representation learning. In *European conference on computer vision*, pages 312–329. Springer, 2020.

[31] Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, and Ross Girshick. Masked autoencoders are scalable vision learners. *arXiv preprint arXiv:2111.06377*, 2021.

[32] Geoffrey E Hinton. Connectionist learning procedures. In *Machine learning*, pages 555–610. Elsevier, 1989.

[33] Tarun Kalluri, Deepak Pathak, Manmohan Chandraker, and Du Tran. Flavr: Flow-agnostic video representations for fast frame interpolation. In *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision*, pages 2071–2082, 2023.

[34] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*, 2020.

[35] Will Kay, Joao Carreira, Karen Simonyan, Brian Zhang, Chloe Hillier, Sudheendra Vijayanarasimhan, Fabio Viola, Tim Green, Trevor Back, Paul Natsev, et al. The kinetics human action video dataset. *arXiv preprint arXiv:1705.06950*, 2017.

[36] Christoph Kayser, Wolfgang Einhäuser, Olaf Dümmer, Peter König, and Konrad Körding. Extracting slow subspaces from natural videos leads to complex cells. In *Artificial Neural Networks—ICANN 2001: International Conference Vienna, Austria, August 21–25, 2001 Proceedings 11*, pages 1075–1080. Springer, 2001.

[37] Gustav Larsson, Michael Maire, and Gregory Shakhnarovich. Learning representations for automatic colorization. .

[38] Gustav Larsson, Michael Maire, and Gregory Shakhnarovich. Colorization as a proxy task for visual understanding. .

[39] Yann LeCun. A path towards autonomous machine intelligence version 0.9. 2, 2022-06-27. .

[40] Hsin-Ying Lee, Jia-Bin Huang, Maneesh Singh, and Ming-Hsuan Yang. Unsupervised representation learning by sorting sequences. In *Proceedings of the IEEE international conference on computer vision*, pages 667–676, 2017.

[41] Kunchang Li, Yali Wang, Peng Gao, Guanglu Song, Yu Liu, Hongsheng Li, and Yu Qiao. Uniformer: Unified transformer for efficient spatiotemporal representation learning. *arXiv preprint arXiv:2201.04676*, 2022.

[42] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. *arXiv preprint arXiv:1711.05101*, 2017.

[43] Antoine Miech, Dimitri Zhukov, Jean-Baptiste Alayrac, Makarand Tapaswi, Ivan Laptev, and Josef Sivic. Howto100m: Learning a text-video embedding by watching hundred million narrated video clips. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 2630–2640, 2019.

[44] Mehdi Noroozi and Paolo Favaro. Unsupervised learning of visual representations by solving jigsaw puzzles. In *European conference on computer vision*, pages 69–84. Springer, 2016.

[45] Aaron van den Oord, Yazhe Li, and Oriol Vinyals. Representation learning with contrastive predictive coding. *arXiv preprint arXiv:1807.03748*, 2018.

[46] Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, et al. Dinov2: Learning robust visual features without supervision. *arXiv preprint arXiv:2304.07193*, 2023.

[47] Nikhil Parthasarathy, SM Eslami, João Carreira, and Olivier J Hénaff. Self-supervised video pretraining yields strong image representations. *arXiv preprint arXiv:2210.06433*, 2022.

[48] Deepak Pathak, Philipp Krahenbuhl, Jeff Donahue, Trevor Darrell, and Alexei A Efros. Context encoders: Feature learning by inpainting. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 2536–2544, 2016.

[49] Silvia L Pintea, Jan C van Gemert, and Arnold WM Smeulders. Déja vu: Motion prediction in static images. In *Computer Vision–ECCV 2014: 13th European Conference, Zurich, Switzerland, September 6-12, 2014, Proceedings, Part III 13*, pages 172–187. Springer, 2014.

[50] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In *International conference on machine learning*, pages 8748–8763. PMLR, 2021.

[51] Rajesh PN Rao and Dana H Ballard. Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. *Nature neuroscience*, 2 (1): 79–87, 1999.

[52] Olga Russakovsky, Jia Deng, Hao Su, Jonathan Krause, Sanjeev Satheesh, Sean Ma, Zhiheng Huang, Andrej Karpathy, Aditya Khosla, Michael Bernstein, Alexander C. Berg, and Li Fei-Fei. Imagenet large scale visual recognition challenge. *International Journal of Computer Vision*, 115 (3): 211–252, 2015.

[53] Chaitanya Ryali, Yuan-Ting Hu, Daniel Bolya, Chen Wei, Haoqi Fan, Po-Yao Huang, Vaibhav Aggarwal, Arkabandhu Chowdhury, Omid Poursaeed, Judy Hoffman, et al. Hiera: A hierarchical vision transformer without the bells-and-whistles. *arXiv preprint arXiv:2306.00989*, 2023.

[54] Laura Sevilla-Lara, Shengxin Zha, Zhicheng Yan, Vedanuj Goswami, Matt Feiszli, and Lorenzo Torresani. Only time can tell: Discovering temporal data for temporal modeling. In *Proceedings of the IEEE/CVF winter conference on applications of computer vision*, pages 535–544, 2021.

[55] Elizabeth S Spelke, Peter Vishton, and Claes Von Hofsten. Object perception, object-directed action, and physical knowledge in infancy. .

[56] Nitish Srivastava, Elman Mansimov, and Ruslan Salakhudinov. Unsupervised learning of video representations using lstms. In *International conference on machine learning*, pages 843–852. PMLR, 2015.

[57] Chen Sun, Austin Myers, Carl Vondrick, Kevin Murphy, and Cordelia Schmid. Videobert: A joint model for video and language representation learning. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 7464–7473, 2019.

[58] Dı́dac Surı́s, Ruoshi Liu, and Carl Vondrick. Learning the predictability of the future. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 12607–12617, 2021.

[59] Reuben Tan, Matthias De Lange, Michael Iuzzolino, Bryan A Plummer, Kate Saenko, Karl Ridgeway, and Lorenzo Torresani. Multiscale video pretraining for long-term activity forecasting. *arXiv preprint arXiv:2307.12854*, 2023.

[60] Antti Tarvainen and Harri Valpola. Mean teachers are better role models: Weight-averaged consistency targets improve semi-supervised deep learning results. *arXiv preprint arXiv:1703.01780*, 2017.

[61] Yuandong Tian, Xinlei Chen, and Surya Ganguli. Understanding self-supervised learning dynamics without contrastive pairs. In *International Conference on Machine Learning*, pages 10268–10278. PMLR, 2021.

[62] Zhan Tong, Yibing Song, Jue Wang, and Limin Wang. Videomae: Masked autoencoders are data-efficient learners for self-supervised video pre-training. *Advances in neural information processing systems*, 35: 10078–10093, 2022.

[63] Grant Van Horn, Oisin Mac Aodha, Yang Song, Yin Cui, Chen Sun, Alex Shepard, Hartwig Adam, Pietro Perona, and Serge Belongie. The inaturalist species classification and detection dataset. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 8769–8778, 2018.

[64] Pascal Vincent, Hugo Larochelle, Yoshua Bengio, and Pierre-Antoine Manzagol. Extracting and composing robust features with denoising autoencoders. In *Proceedings of the 25th International Conference on Machine Learning*, ICML ’08, page 1096–1103, 2008.

[65] Pascal Vincent, Hugo Larochelle, Isabelle Lajoie, Yoshua Bengio, Pierre-Antoine Manzagol, and Léon Bottou. Stacked denoising autoencoders: Learning useful representations in a deep network with a local denoising criterion. *Journal of machine learning research*, 11 (12), 2010.

[66] Carl Vondrick, Hamed Pirsiavash, and Antonio Torralba. Anticipating visual representations from unlabeled video. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 98–106, 2016.

[67] Fei Wang, Ping Li, and Arnd Christian Konig. Learning a bi-stochastic data similarity matrix. In *2010 IEEE International Conference on Data Mining*, pages 551–560. IEEE, 2010.

[68] Limin Wang, Bingkun Huang, Zhiyu Zhao, Zhan Tong, Yinan He, Yi Wang, Yali Wang, and Yu Qiao. Videomae v2: Scaling video masked autoencoders with dual masking. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 14549–14560, 2023.

[69] Rui Wang, Dongdong Chen, Zuxuan Wu, Yinpeng Chen, Xiyang Dai, Mengchen Liu, Lu Yuan, and Yu-Gang Jiang. Masked video distillation: Rethinking masked feature modeling for self-supervised video representation learning. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 6312–6322, 2023.

[70] Yi Wang, Kunchang Li, Yizhuo Li, Yinan He, Bingkun Huang, Zhiyu Zhao, Hongjie Zhang, Jilan Xu, Yi Liu, Zun Wang, et al. Internvideo: General video foundation models via generative and discriminative learning. *arXiv preprint arXiv:2212.03191*, 2022.

[71] Laurenz Wiskott and Terrence J Sejnowski. Slow feature analysis: Unsupervised learning of invariances. *Neural computation*, 14 (4): 715–770, 2002.

[72] Zhirong Wu, Yuanjun Xiong, Stella X Yu, and Dahua Lin. Unsupervised feature learning via non-parametric instance discrimination. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 3733–3742, 2018.

[73] Zhenda Xie, Zheng Zhang, Yue Cao, Yutong Lin, Jianmin Bao, Zhuliang Yao, Qi Dai, and Han Hu. Simmim: A simple framework for masked image modeling. *arXiv preprint arXiv:2111.09886*, 2021.

[74] Dejing Xu, Jun Xiao, Zhou Zhao, Jian Shao, Di Xie, and Yueting Zhuang. Self-supervised spatiotemporal learning via video clip order prediction. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 10334–10343, 2019.

[75] Hu Xu, Gargi Ghosh, Po-Yao Huang, Dmytro Okhonko, Armen Aghajanyan, Florian Metze, Luke Zettlemoyer, and Christoph Feichtenhofer. Videoclip: Contrastive pre-training for zero-shot video-text understanding. *arXiv preprint arXiv:2109.14084*, 2021.

[76] Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. Coca: Contrastive captioners are image-text foundation models. *arXiv preprint arXiv:2205.01917*, 2022.

[77] Liangzhe Yuan, Nitesh Bharadwaj Gundavarapu, Long Zhao, Hao Zhou, Yin Cui, Lu Jiang, Xuan Yang, Menglin Jia, Tobias Weyand, Luke Friedman, et al. Videoglue: Video general understanding evaluation of foundation models. *arXiv preprint arXiv:2307.03166*, 2023.

[78] Rowan Zellers, Jiasen Lu, Ximing Lu, Youngjae Yu, Yanpeng Zhao, Mohammadreza Salehi, Aditya Kusupati, Jack Hessel, Ali Farhadi, and Yejin Choi. Merlot reserve: Neural script knowledge through vision and language and sound. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 16375–16387, 2022.

[79] Bolei Zhou, Agata Lapedriza, Jianxiong Xiao, Antonio Torralba, and Aude Oliva. Learning deep features for scene recognition using places database. In Z. Ghahramani, M. Welling, C. Cortes, N. Lawrence, and K.Q. Weinberger, editors, *Advances in Neural Information Processing Systems*, volume 27. Curran Associates, Inc., 2014. <https://proceedings.neurips.cc/paper/2014/file/3fe94a002317b5f9259f82690aeea4cd-Paper.pdf>.

[80] Jinghao Zhou, Chen Wei, Huiyu Wang, Wei Shen, Cihang Xie, Alan Yuille, and Tao Kong. Ibot: Image bert pre-training with online tokenizer. *arXiv preprint arXiv:2111.07832*, 2021.

[81] Will Zou, Shenghuo Zhu, Kai Yu, and Andrew Ng. Deep learning of invariant features via simulated fixations in video. *Advances in neural information processing systems*, 25, 2012.

# 8 Extended Related Works

We first review approaches for learning visual perception from static images before discussing strategies for learning from video.

## Weakly-Supervised Learning from Static Images

One family of approaches for learning visual perception from static images trains a visual encoder to predict the representations of text captions often found accompanying images from the Web, as in CLIP \[50\] or CoCa \[76\]. The largest open source CLIP model to date, numbering 2B parameters and trained on over 2B web-scraped images \[14\], demonstrates impressive performance on a wide range of downstream image and video tasks. Notably, this is achieved using only the light-weight adaptation of task-specific heads, also referred to as frozen-evaluation, and does not require expensive end-to-end fine-tuning of the pretrained model.

## Self-Supervised Learning from Static Images

Other approaches for learning from static images leverage unsupervised objectives. Initial works on self-supervised approaches are based on sparse coding or hand-crafted pretext tasks, such as colorization \[37, 38\], rotation prediction \[20\], and jigsaws \[44\]. More recent approaches leverage invariance-based objectives by training a visual encoder to be invariant to hand-crafted image transformations \[72, 11\].

Another family of methods learn representations using denoising autoencoders \[64\]; image inpainting is one popular instantiation of this idea \[48\]. More recently, masked autoencoders \[31\] train an encoder-decoder transformer to predict missing pixels of a masked image. Follow-up work addresses the indeterminism of pixel reconstruction by exploring instantiations of masked image modeling in latent space \[6, 4, 5\]. These approaches can be seen as applications of the predictive feature principle in the image modality.

There are also various methods that combine both masked image modeling and invariance criteria to learn visual representations from static images, such as iBOT \[80\] and DINOv2 \[80, 46\], the latter is currently the most competitive instantiation of self-supervised learning with static images, scaled to a model with over 1.1B parameters trained on a curated dataset of 142M images.

## Weakly-Supervised Learning from Videos

One family of approaches for learning visual perception from videos relies on weakly-supervised guidance from closed captioning, often computed from an ASR transcription of audio data accompanying internet videos. For instance, VideoBERT \[57, 75\] trains a video encoder to predict masked spans in the textual closed captions. Similarly, VideoCLIP \[75\] trains a video encoder to predict the representation of video captions computed by a text encoder. Follow-up work such as MERLOT \[78\], VATT \[1\], and InternVideo \[70\] extended VideoCLIP by incorporating additional unsupervised objectives.

## Self-Supervised Learning from Videos

Similar to unsupervised learning from images, a family of unsupervised video representation learning approaches enforces a spatio-temporal representation of a video clip to be invariant to hand-crafted spatio-temporal data augmentations \[47\]. However, one obvious insight is that the temporal ordering of visual information in video can provide implicit supervision. Indeed, this insight is the key insight leveraged by many works on unsupervised video learning. Towards leveraging temporal information as supervision, some approaches train a visual encoder by predicting the temporal ordering of frames \[74, 40\]. Other approaches seek to predict low-level motion vectors computed from optical flow \[49\], or to predict mixing pixels in video frames, using either a frame-interpolation objective \[33\] or a denoising autoencoder \[62, 18, 68\].

# 9 Extended Description of V-JEPA

In this section, we provide an in-depth description of our approach V-JEPA that is illustrated in Figure 3.

#### **Input.**

Unless stated otherwise, during during pretraining, we always randomly sample a clip of 16 frames from each input video with a temporal stride of 4 between sampled frames. An input video clip therefore covers 64 frames in total, or roughly 2 seconds of a given video running at 30 frames per second. We then resize the video’s spatial dimensions to $224 \times 224$, resulting in an overall shape of $16 \times 224 \times 224 \times 3$ for the entire clip. Since ViT networks process a 1D sequence of tokens, we must convert an input video clip into a 1D token sequence. To do so, we apply a 3D convolution comprising $d$ filters of size $2 \times 16 \times 16$ with a temporal stride of $2$ and a spatial stride of $16$, resulting in a tensor of shape $8 \times 14 \times 14 \times d$. Next we add absolute 3D sin-cos positional embeddings to the spatio-temporal feature map and flatten it, resulting in a 1D token sequence of shape $1568 \times d$. This process is demonstrated in Figure 7.

![](images/15ca52dabfa406d0a77b7bc2ba4d7d886d2bc13409b1fb2271702ee67e846ad0.webp)

Figure 7: training operates on a video clip flattened into a sequence of tokens. To convert a video clip of size <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>16</mn><mo>×</mo><mn>224</mn><mo>×</mo><mn>224</mn><mo>×</mo><mn>3</mn></mrow><annotation encoding="application/x-tex">16 \times 224 \times 224 \times 3</annotation></semantics></math> into a 1D token sequence, we apply a 3D convolution comprising <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>d</mi><annotation encoding="application/x-tex">d</annotation></semantics></math> filters of size <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2</mn><mo>×</mo><mn>16</mn><mo>×</mo><mn>16</mn></mrow><annotation encoding="application/x-tex">2 \times 16 \times 16</annotation></semantics></math> with a temporal stride of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2</mn><annotation encoding="application/x-tex">2</annotation></semantics></math> and a spatial stride of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16</mn><annotation encoding="application/x-tex">16</annotation></semantics></math>, resulting in a tensor of shape <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>8</mn><mo>×</mo><mn>14</mn><mo>×</mo><mn>14</mn><mo>×</mo><mi>d</mi></mrow><annotation encoding="application/x-tex">8 \times 14 \times 14 \times d</annotation></semantics></math>. Next we add absolute 3D sin-cos positional embeddings to the spatio-temporal feature map and flatten it, resulting in a 1D token sequence of shape <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1568</mn><mo>×</mo><mi>d</mi></mrow><annotation encoding="application/x-tex">1568 \times d</annotation></semantics></math>.

#### **V-JEPA.**

We sample both a video clip, and a video mask in each iteration. We denote a video clip represented as a 1D token sequence of length $L=1568$ by $x_{L} = (x_1, \ldots, x_L)$. Similarly, given a mask of $M < L$ patches, leaving $N=L-M$ patches unmasked, we denote the indices of masked patches by $(i_1, \ldots, i_M)$ and its complement (the indices of unmasked patches) by $(j_1, \ldots, j_{N})$.

***Computing the $x$-representations.*** To compute the V-JEPA loss, we first produce the $x$-representations by masking the video clip and feeding it into the $x$-encoder; we denote the masked video by $x_N = (x_{j_1}, \ldots, x_{j_N})$. Applying the $x$-encoder $E_\theta(\cdot)$ to the masked clip gives a sequence of patch representations, denoted as $z_N = E_{\theta}(x_N) = (z_{j_1}, \ldots, z_{j_N}).$

***Predicting the target.*** Next, the V-JEPA predictor network $P_\phi(\cdot, \cdot)$ takes as input the tokens produced by the $x$-encoder and predicts the missing regions in the video clip, which are specified by a set of learnable mask tokens. Specifically, the mask tokens are parameterized as the sum of a shared learnable vector and an absolute 3D sin-cos positional embedding, denoted by $m_M = (m_{i_1}, \ldots, m_{i_M})$. The output of the predictor is thus given by, $\hat s_M = P_\phi(z_N, m_M) = (\hat s_{i_1}, \ldots, \hat s_{i_M}),$ corresponding to a $d$-dimensional output for each of the $M$ masked patches.

*Computing the $y$-representations.* Finally to compute the prediction targets, the entire unmasked video clip is processed by the $y$-encoder to obtain a set of target representations, denoted by $s_L = \overline{E}_{\theta}(x_L) = (s_1, \ldots, s_L).$ The V-JEPA loss is now computed as $$\begin{equation}

    \text{Loss} = \frac{1}{M} \sum_{k \in (i_1, \ldots, i_M)} \lVert \hat s_{k} - s_k \rVert_1,
\end{equation}$$ which is simply the average $L_1$ distance between the output of the predictor and the $y$-encoder. We then compute a gradient update with respect to the parameters of the $x$-encoder, $\theta$, and the predictor, $\phi$, and subsequently update the parameters of the $y$-encoder as an exponential moving average of the context encoder weights (Polyak average).

#### **Multi-Mask Prediction.**

To increase the efficiency of V-JEPA, we use a multi-masking strategy \[9, 5\], which enables us to amortize the cost of the target computation. As mentioned in Section 3, for a given video clip, we sample 2 different masks, short-range and long-range. While we need to forward propagate the $x$-encoder and predictor separately for each mask, we only need to compute the $y$-representation once.

# 10 Pretraining details

| Hyper-parameter | ViT-L/16$_{224}$ | ViT-H/16$_{224}$ | ViT-H/16$_{384}$ |
|:---|:--:|:--:|:--:|
| *data* |  |  |  |
| datasets | VideoMix2M | VideoMix2M | VideoMix2M |
| resolution | 224 | 224 | 384 |
| num_frames | 16 | 16 | 16 |
| temporal_stride | 4 | 4 | 4 |
| horizontal_flip | true | true | true |
| random_resize_scale | (0.3, 1.0) | (0.3, 1.0) | (0.3, 1.0) |
| random_resize_aspect_ratio | (0.75, 1.35) | (0.75, 1.35) | (0.75, 1.35) |
| *masking* |  |  |  |
| block_aspect_ratio | (0.75, 1.5) | (0.75, 1.5) | (0.75, 1.5) |
| shortrange_mask_num_blocks | 8 | 8 | 8 |
| shortrange_mask_spatial_scale | 0.15 | 0.15 | 0.15 |
| longrange_mask_num_blocks | 2 | 2 | 2 |
| longrange_mask_spatial_scale | 0.7 | 0.7 | 0.7 |
| *optimization* |  |  |  |
| batch_size | 3072 | 3072 | 2400 |
| total_number_of_iterations | 90000 | 90000 | 90000 |
| warmup_iterations | 12000 | 12000 | 12000 |
| lr | 6.25e-4 | 6.25$\times10^{-4}$ | 6.25$\times10^{-4}$ |
| start_lr | 2$\times10^{-4}$ | 2$\times10^{-4}$ | 2$\times10^{-4}$ |
| final_lr | 1$\times10^{-6}$ | 1$\times10^{-6}$ | 1$\times10^{-6}$ |
| start_momentum | 0.998 | 0.998 | 0.998 |
| final_momentum | 1.0 | 1.0 | 1.0 |
| start_weight_decay | 0.04 | 0.04 | 0.04 |
| final_weight_decay | 0.4 | 0.4 | 0.4 |
| scheduler_scale_factor | 1.25 | 1.25 | 1.25 |
| *architecture* |  |  |  |
| patch_size | 16 | 16 | 16 |
| tubelet_size | 2 | 2 | 2 |
| pred_depth | 12 | 12 | 12 |
| pred_embed_dim | 384 | 384 | 384 |
| *hardware* |  |  |  |
| dtype | bfloat16 | bfloat16 | bfloat16 |
| accelerator | A100 80G | A100 80G | A100 80G |

Table 6: **pretraining hyper-parameters for V-JEPA.**

In section, we report V-JEPA pretraining details. Table 6 summarizes the main hyperparameters used during pretraining.

#### Architectures.

We use Vision Transformer \[16\] (ViT) architectures for the $x$-encoder and $y$-encoder. We train three V-JEPA encoders: a ViT-L/16$_{224}$, a ViT-H/16$_{224}$ and a ViT-H/16$_{384}$. All three encoders take as input a short video clip of 16 frames with a temporal stride of 4 between consecutive frames. The subscripts, $224$ and $384$, indicate the spatial resolution of the video clip. V-JEPA flattens the video clip into a sequence of non-overlapping spatio-temporal patches of size $16 \times 16\times 2$ (see Figure 7). For all three models, the predictor is designed as a narrow ViT architecture, consisting of 12 transformer blocks with an embedding dimension of 384. For simplicity, we keep the number of self-attention heads in the predictor equal to that of the backbone used for the context-encoder/target-encoder. V-JEPA is pretrained *without* using a `[cls]` token.

#### Optimization.

We use AdamW \[42\] to optimize the $x$-encoder and predictor weights. The ViT-L/16$_{224}$ and ViT-H/16$_{224}$ models use a batch size of $3072$ while the ViT-H/16$_{384}$ uses a batch size of $2400$. Models are trained for a total of 90,000 iterations. The learning rate is linearly increased from $2\times 10^{-4}$ to $6.25\times 10^{-4}$ during the first $12,000$ iterations of pretraining, and decayed to $10^{-6}$ following a cosine schedule. Weight-decay is also linearly increased from $0.04$ to $0.4$ throughout pretraining. The $y$-encoder weights are initialized identically to the $x$-encoder, and subsequently updated as an exponential moving average (EMA) \[60\] of the $x$-encoder weights using a momentum value which starts at $0.998$ and is linearly increased to $1.0$ during training \[10, 3\]. We scale all hyper-parameter schedules 25% beyond the actual training schedule. Specifically, the learning rate schedule, weight-decay schedule, and EMA schedule are computed assuming a training length of 112,500 iterations, even though we only train our model for 90,000 iterations. We found the last $25\%$ of the default scheduler period to update hyper-parameters too aggressively, and simply truncating the schedulers improved performance.

#### Masking.

As described in Section 3, we propose a 3D Multi-Block masking strategy. We use two type of masks: short-range masks, where we take the union of $8$ randomly sampled target blocks with a spatial scale of $0.15$, and long-range masks, where we take the union of $2$ randomly sampled target blocks with a spatial scale of $0.7$. In both cases, the aspect ratio for all sampled blocks is randomly chosen in the range $(0.75, 1.5)$.

# 11 Evaluation details

## 11.1 Frozen classification

| Hyper-parameter | K400 | SSv2 | IN1K | Place205 | iNat21 |
|:---|:--:|:--:|:--:|:--:|:--:|
| *data* |  |  |  |  |  |
| num_clips | 8 | 1 | N.A. | N.A. | N.A. |
| num_frames | 16 | 16 | N.A. | N.A. | N.A. |
| temporal_stride | 4 | 4 | N.A. | N.A. | N.A. |
| horizontal_flip | true | true | true | true | true |
| random_resize_scale | (0.08, 1.0) | (0.08, 1.0) | (0.08, 1.0) | (0.08, 1.0) | (0.08, 1.0) |
| random_resize_aspect_ratio | (0.75, 1.33) | (0.75, 1.33) | (0.75, 1.33) | (0.75, 1.33) | (0.75, 1.33) |
| auto_augment | false | false | true | true | true |
| *optimization* |  |  |  |  |  |
| batch_size | 256 | 256 | 1024 | 1024 | 1024 |
| epochs | 20 | 20 | 20 | 20 | 20 |
| lr | 1e-3 | 1e-3 | 1e-3 | 1e-3 | 1e-3 |
| final_lr | 0 | 0 | 0 | 0 | 0 |
| weight_decay | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |

Table 7: Evaluation hyper-parameters.

#### Attentive Probing.

Given an input video, $x_L$, the V-JEPA target encoder $\overline{E}_{{\theta}}(\cdot)$ outputs a sequence of $L$ tokens, $E_{\theta}(x_L) = (s_1, \ldots, s_L)$, where $s_i \in \mathbb{R}^d$. To pool this sequence of tokens into a single feature vector, we apply a lightweight non-linear cross-attention block which replace the self-attention operation of a transformer block with cross attention. Specifically, the cross-attention performs the following computation: $$\sum^L_{i=1}{\frac{\exp(q^\top {\bf W_k} s_i)}{\sum_j \exp(q^\top {\bf W_k} s_j)} {\bf W_v} s_i },$$ where $\bf{W_k}, {\bf W_v} \in R^{d \times d}$ are the key and value matrices, and $q \in R^d$ is a learnable query token. The output of the cross-attention is then added back to the query token (residual connection), and then fed into two-layer MLP with a single GeLU activation, followed by a LayerNorm, and finally a linear classifier. The parameters of the cross-attention block are jointly learned with that of the linear classifier for the downstream task, while the encoder parameters are kept frozen. Note that, in practice, we actually use an attentive probe with 12 heads, each of dimension $12$. In Appendix 12 we show that baselines benefit from the attentive probing protocol.

#### Optimization.

For all the tasks, we use AdamW optimizer with a cosine scheduler (no warmup) that decays the learning rate from $0.001$ to $0$. We use a fixed weight-decay of $0.01$ and apply simple data augmentations (random resized crops and horizontal flips) during training of the attentive probe, except on image tasks, where we apply AutoAugment \[15\]. Table 7 reports the hyperparameters for each downstream evaluation.

#### Extension to multiple clips.

Unless stated otherwise, our attentive probe takes 8 clips of 16 frames as input on Kinetics, and 2 clips of 16 frames on Something-Somethingv2 to increase the temporal coverage of the video. Specifically, we first divide a video in 8 (or 2) equal-length temporal segments, and sample 1 clip at random per segment. The video encoder $\overline{E}_{{\theta }}$ processes each clip separately and produces a clip-level feature map. The feature maps for each clip are then concatenated together and fed to the attentive probe. At test time, we average the prediction of 3 spatial views following standard practice in video classification.

#### Application of video models to images.

To evaluate the video models on image tasks, we simply duplicate input images to generate still video clips of 16 frames. We perform this duplication operation simply for convenience in evaluation of the video models, however we find this step to be unnecessary in general. Given a video tokenizer implemented as a 3D-conv with a temporal stride of $2$, it is sufficient to simply duplicate the image into a 2 frame video clip. This would result in the same number of input tokens as that produced by a static image model with a 2D-conv tokenizer.

#### Application of image models to videos.

To evaluate image models such as DINOv2 and OpenCLIP on video tasks, we simply process each frame independently with the image encoder to produce a frame-level feature map. The feature maps for each frame are then concatenated and fed to the attentive probe, just as we do with the clip-level feature maps when evaluating video models.

## 11.2 Frozen detection

We evaluate our model on the AVA \[26\] spatio-temporal localization of human actions dataset, containing 211k training and 57k validation video segments. We follow the experimental protocol of \[17\], and use precomputed masks from a pretrained Faster-RCNN adapted to videos, which uses a ResNeXt-101-FPN backbone and is pretrained on ImageNet and COCO. We train a linear classifier on top of the *frozen* V-JEPA features to classify the extracted regions of interest and report mean Average Precision (mAP) on the 60 most common classes. Hyper-parameters are provided in Table 8. Our frozen features are obtained by concatenating the last layer of the transformer encoder with three intermediate layers. We use a batch size of 64 and pretrain for 30 epochs with AdamW using a learning rate of 0.0001 with 2 epochs of warmup and a weight decay of 0.05.

| Hyper-parameter |      ViT-L/16      |      ViT-H/16      |
|:----------------|:------------------:|:------------------:|
| out_layers      | \[18, 20, 22, 24\] | \[26, 28, 30, 32\] |
| batch_size      |         64         |         64         |
| epochs          |         30         |         30         |
| opt             |       AdamW        |       AdamW        |
| opt_eps         |     0.00000001     |     0.00000001     |
| momentum        |        0.9         |        0.9         |
| weight_decay    |        0.05        |        0.05        |
| lr              |       0.0001       |       0.0001       |
| warmup_lr       |      0.000001      |      0.000001      |
| min_lr          |      0.000001      |      0.000001      |
| warmup_epochs   |         2          |         2          |
| warmup_steps    |         1          |         1          |

Table 8: Detection hyper-parameters.

## 11.3 Finetuning

Following Tong et al. \[62\], we finetune a linear layer on top of our model, using a layer decay schema and mixup as the data augmentation pipeline. We provide all hyper-parameters for both K400 and SSv2 in Table 9.

| Hyper-parameter     |          K400           |   SSv2   |          |          |
|:--------------------|:-----------------------:|:--------:|:--------:|:--------:|
| *data*              |                         |          |          |          |
| num_segments        |            1            |          |          |          |
| num_frames          |           16            |          |          |          |
| sampling_rate       |            4            |          |          |          |
| resolution          |           224           |          |          |          |
| *model*             |                         |          |          |          |
| model_name          |        ViT-L/16         | ViT-H/16 | ViT-L/16 | ViT-H/16 |
| drop_path           |           0.1           |   0.2    |   0.2    |   0.2    |
| head_drop_rate      |           0\.           |   0\.    |   0.5    |   0.5    |
| *optimization*      |                         |          |          |          |
| batch_size          |           256           |   1024   |   256    |   256    |
| epochs              |           35            |    25    |    15    |    15    |
| opt                 |          adamw          |          |          |          |
| opt_eps             |       0.00000001        |          |          |          |
| momentum            |           0.9           |          |          |          |
| weight_decay        |          0.05           |          |          |          |
| lr                  |          0.002          |  0.0005  |  0.0005  |  0.0005  |
| layer_decay         |          0.75           |   0.75   |   0.75   |   0.75   |
| warmup_lr           |          1e-6           |   1e-8   |   1e-6   |   1e-6   |
| min_lr              |          1e-6           |   1e-5   |  1.5e-4  |  1.5e-3  |
| warmup_epochs       |            5            |          |          |          |
| *augmentations*     |                         |          |          |          |
| color_jitter        |           0.4           |          |          |          |
| horizontal_flip     |          True           |   True   |  False   |  False   |
| num_sample          |            2            |          |          |          |
| aa                  | rand-m7-n4-mstd0.5-inc1 |          |          |          |
| smoothing           |           0.1           |          |          |          |
| train_interpolation |         bicubic         |          |          |          |
| test_num_segment    |            5            |    5     |    2     |    2     |
| test_num_crop       |            3            |    3     |    3     |    3     |
| *erase*             |                         |          |          |          |
| prob                |          0.25           |          |          |          |
| mode                |          pixel          |          |          |          |
| count               |            1            |          |          |          |
| split               |          False          |          |          |          |
| *mixup*             |                         |          |          |          |
| mixup               |           0.8           |          |          |          |
| cutmix              |           1.0           |          |          |          |
| mixup_prob          |           1.0           |          |          |          |
| mixup_switch_prob   |           0.5           |          |          |          |
| mixup_mode          |          batch          |          |          |          |

Table 9: Evaluation hyper-parameters.

# 12 Extra Results

## 12.1 Frozen Evaluation.

|            |           |          |          |      |          |
|:-----------|:----------|:--------:|:--------:|:----:|:--------:|
|            |           | **K400** | **SSv2** |      |          |
| **Method** | **Arch.** |   Lin.   |   Att.   | Lin. |   Att.   |
| VideoMAE   | ViT-L/16  |   52.5   |   77.8   | 41.3 |   61.2   |
| V-JEPA     | ViT-L/16  |   56.7   | **80.8** | 50.1 | **69.5** |

Table 10: We evaluate the effect of linear (Lin.) and attentive (Att.) probing when adapting V-JEPA to the K400 ($16\times 5\times 3$) and SSv2 $(16\times 2\times 2)$ tasks. V-JEPA and VideoMAE benefit from using a non-linear attentive probe.

|  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  |  | **K400** | **SSv2** | **IN1K** | **Place205** | **iNat21** |  |  |  |  |  |
|  | . | Lin. | Att. | Lin. | Att. | Lin. | Att. | Lin. | Att. | Lin. | Att. |
| DINOv2 | ViT-g/14 | 78.4 | 83.4 | 38.3 | 50.0 | 86.5 | 86.2 | 67.5 | 68.4 | 85.7 | 88.8 |
| OpenCLIP | ViT-G/14 | 78.3 | 81.8 | 35.8 | 34.8 | 86.2 | 85.3 | 69.8 | 70.2 | 76.0 | 83.6 |

Table 11: We evaluate the effect of linear (Lin.) and attentive probing (Att.) when adapting DINOv2 and OpenCLIP. Image-baselines benefit from using an attentive probing strategy. Results shown in <span style="background-color: gray!20">gray</span> are reported from the linear probe evaluation in Oquab et al. \[46\].

#### Linear vs. Attentive probe

Table 10 shows that V-JEPA and VideoMAE benefit from using a non-linear attentive probe and multiple clips on the K400 and SSv2 downstream tasks. Additionally, Table 11 shows that attentive probing leads to better performance on average for DINOv2 and OpenCLIP models. Since attentive probing and multiclips eval improves the performance of all models, we use it as our default protocol in frozen evaluation.

|          | .        | 1 Clip | 8 Clips |
|:---------|:---------|:------:|:-------:|
| VideoMAE | ViT-L/16 |  69.4  |  77.8   |
| V-JEPA   | ViT-L/16 |  73.7  |  80.9   |

Table 12: We evaluate the effect of temporal coverage on K400. We train an attentive probe on K400 using either 1 clip ($\approx$ 2 seconds of a video) or 8 clips ($\approx$ 16 seconds of a video). To sample $N$ clips, we first divide a video in $N$ equal-length temporal segments and sample one clip at random per segment. The video encoder processes each clip in parallel and all the encoder output tokens are concatenated at the input of the attentive probe. Increasing the temporal coverage from 1 clip per video to 8 clips significantly improves the performance for both our VideoMAE baseline and V-JEPA.

#### One Clip vs Multiple clips.

We examine the impact of changing the temporal coverage of a model during downstream evaluation on K400 action classification. In Table 12, we evaluate VideoMAE and V-JEPA models using an attentive probe with access to either the feature map of 1 clip randomly sampled from the video, or the concatenated feature map of 8 clips randomly sampled from the video. To sample 8 clips from a video, we first divide the video into 8 equal length temporal segments, and sample 1 clip at random from each segment. A single clip corresponds to $\approx$ 2 seconds of a video on average, while 8 clips correspond to $\approx$ 16 seconds. The video encoders processes each clip separately to produce a clip-level feature map, which are then concatenated at the input to the attentive probe.

Increasing the temporal coverage from 1 clip per video to 8 clips improves the performance of both V-JEPA and VideoMAE on K400 action classification. We therefore use the multiclip attentive probing setup as our default evaluation pipeline.

|  |  |  |  |  |  |
|:---|:---|:---|:---|:--:|:--:|
| **Method** | **Arch.** | **Pretraining Data** | **\#Samples Seen** | **K400** | **SSv2** |
|  |  |  |  | (16$\times$5$\times$3) | (16$\times$2$\times$3) |
| VideoMAEv1 | ViT-L/16 | K400$\lvert$SSv2 | 380M$\lvert$410M | 85.4 | 74.3 |
|  | ViT-H/16 | K400$\lvert$SSv2 | 380M$\lvert$410M | 86.6 | 74.8 |
| VideoMAEv2 | ViT-H/16 | Un.Hybrid | 1600M | 86.9 | 76.8 |
| MVD | ViT-L/16 | K400+IN1K | 2400M | 86.4 | 76.7 |
|  | ViT-H/16 | K400+IN1K | 2400M | **87.2** | **77.3** |
| V-JEPA | ViT-L/16 | VideoMix2M | 270M | 85.6 | 75.1 |
|  | ViT-H/16 | VideoMix2M | 270M | 86.6 | 77.0 |

Table 13: We evaluate a V-JEPA model with the finetuning protocol on the K400 and SSv2 datasets using 16 frames per clip and multi-view fusion (5$\times$3 or $2$×$3$) for inference. The **\#Samples Seen** entry corresponds to the number of video clips processed during pretraining, which is larger than the size of the pretraining dataset for multi-epoch training. We compare V-JEPA with different video self-supervised learning approaches. We report the VideoMAEv2 results without instruction-turning for consistency with the other approaches. V-JEPA obtains competitive performance using the finetuning protocol.

## 12.2 Finetuning

In Table 13, we evaluate V-JEPA using finetuning (separately) on K400 and SSv2. We compare V-JEPA with VideoMAEv2 \[68\], VideoMAE \[62\] and MVD \[69\] using a ViT-L/16 or a ViT-H/16 architecture. V-JEPA obtains competitive performance using a finetuning protocol. With a ViTiH/16 architecture, V-JEPA outperforms by $1.2\%$ VideoMAE and $+0.3\%$ VideoMAEv2 on the SSv2 dataset, while obtaining comparable performance on K400. V-JEPA also obtains performance similar to MVD on the SSv2 dataset. The MVD model achieves the best performance across models on the K400 dataset, and is trained using the image dataset ImageNet1K, in contrast to the other methods in the table, which only use video data. Additionally MVD requires the processing of significantly more samples during pretraining due to the cost of training the teacher encoder networks in a pre-pre-training step.

## 12.3 Sample Efficiency of pretraining

We compare the sample efficiency of pretraining various state-of-the-art image and video models. Specifically, we look at the number of samples (image or video clips) processed by the network during pretraining, which is larger than the size of the pretraining dataset for multi-epoch training. Notably, our results with V-JEPA are obtained while processing an order of magnitude fewer samples than previous methods, and notably two orders of magnitude fewer samples than OpenCLIP. We believe that further investment towards improving the video pretraining data distribution could lead to substantial gains in downstream image and video tasks.

| **Method** | **Arch.**        | **Data**        | **\#Samples Seen** |
|:-----------|:-----------------|:----------------|-------------------:|
| OpenCLIP   | ViT-G/14         | LAION-2B        |             39000M |
| DINOv2     | ViT-g/14         | LVD 142M        |              1900M |
| VideoMAEv2 | ViT-g/14         | UnlabeledHybrid |              1600M |
| V-JEPA     | ViT-H/16$_{384}$ | VideoMix2M      |               210M |

Table 14: We compare the sample efficiency of pretraining various state-of-the-art image and video models. The **\#Samples Seen** entry corresponds to the number of samples (image or video clips) processed by the network during pretraining, which is larger than the size of the pretraining dataset for multi-epoch training. The V-JEPA results in this paper are obtained while processing an order of magnitude fewer samples than previous methods.

## 12.4 Masking Strategy

An important component of the V-JEPA pretraining strategy is the 3D clip masking strategy. In this section, we detail 26 ablation experiments exploring different masks. For all the experiments, we pretrain a ViT-B/16 pretrained on K400. Figure 8 presents a summary of those results.

Figure 8 shows the effect of changing the spatial and temporal masking ratio. Figure 8 ablates the number of sampled blocks used to construct the masks given a fixed effective masking ratio of $90\%$. Finally, in Figure 8 we examine our multi-masking strategy and find that sampling two masks for each clip (long-range and short-range) to be more effective than sampling just a single mask for each clip.

![](images/87e5d49a71332b821a57b43cc250934a53138373a49a4a401f04a41597538c29.webp)

Figure 8a:

![](images/b4f87b00da064bfc4c504410a290272021febac904dbc2c25b9c3c8cc27181bc.webp)

Figure 8b:

![](images/3c846a37123ea919d639aba9198cd881f0bc5b42baffed09fbee643021333971.webp)

Figure 8c:

Figure 8: Evaluating a linear probe on a ViT-B/16 pretrained with <span>V-JEPA</span> on K400 under various 3D Multi-Block masking settings. We examine the impact of <span>**(a)**</span> sampling several masks per video, <span>**(b)**</span> varying the number of blocks in a mask, and <span>**(c)**</span> varying the average spatial and temporal masking ratio. A temporal masking ratio of 100% extends the spatial mask across all the frames in the clip. We find it important to maintain a high spatial and temporal masking ratio during pretraining.

In Figure 8, we explore different average spatial and temporal masking ratio, i.e. the spatial/temporal ratio of the area that is covered by a mask on average for a clip. Recall that each mask is constructed by sampling several (possibly overlapping) blocks and taking their union. We change the average spatial or temporal masking ratio by changing a block spatial or temporal size, as well as the overall number of blocks. We found that low spatial or temporal coverage results in a trivial prediction task, which degrades downstream performance. Based on those results, we sample masks that remove roughly $90\%$ of the frame and extend along the entire temporal dimension of the clip by default.

In Figure 8 , we explore different block size given an effective spatial masking ratio of 90% and temporal ratio of 100%. We keep the masking ratio approximately constant by changing the block size and the number of block at the same time. We find that sampling several blocks to perform better than sampling a single large block. Figure 9 visually illustrates the effect of sampling several smaller blocks to construct a mask.

In Figure 8, we explore the effect of sampling various number of masks per samples. We find that sampling two masks for each clip, with different spatial block sizes for each, to be more effective than sampling just a single mask. We hypothesize that this masking strategy induces complementary tasks. In our experiment, we use this as our default masks sampling.

![](images/7fff4d40155eed47b59745ab9e67ff8fdeb9eef55a30fedf0b49c284d4fc3631.webp)

Figure 9a: Num. Blocks: 8, Spatial Block Size: <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>32</mn><mo>×</mo><mn>32</mn></mrow><annotation encoding="application/x-tex">32 \times 32</annotation></semantics></math>

![](images/4605cbb73a686ae220355f0f114c938a716b835419b27050b3977937a0d43911.webp)

Figure 9b: Num. Blocks: 4, Spatial Block Size: <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>80</mn><mo>×</mo><mn>80</mn></mrow><annotation encoding="application/x-tex">80 \times 80</annotation></semantics></math>

![](images/53a876349aa255ee7f0085337f881623cf11a8cf6ab79610546a2a6b80fe4561.webp)

Figure 9c: Num. Blocks: 2, Spatial Block Size: <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>160</mn><mo>×</mo><mn>160</mn></mrow><annotation encoding="application/x-tex">160 \times 160</annotation></semantics></math>

Figure 9: Illustration of mask with number of blocks and block size. Each mask is constructed by sampling several (possibly overlapping) blocks and taking their union.
