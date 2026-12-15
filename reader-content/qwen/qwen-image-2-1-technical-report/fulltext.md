---
id: qwen:qwen-image-2-1-technical-report
title: Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model
source_url: https://arxiv.org/abs/2612.18943v1
source_sha256: f1e9e77c6a7c36f8e630b2bb009e17d64cbae229f6fc8031122cdb83d3ab1f74
arxiv_id: 2612.18943
arxiv_version: v1
arxiv_eprint_sha256: 74da5d6071abe67fe644d7aba1f5d458ee81ea7d9b2285dd56ac034172e0097e
arxiv_main_tex: colm2024_conference.tex
---
# Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model

Qwen-Image Team

**Abstract**

Existing open image generation models excel in specific verticals such as text rendering, portraits, and aesthetics. Although proprietary models demonstrate preliminary general-purpose generation capability, their pipelines are opaque, often agentic, and computationally heavy. This leaves the open-source community in need of a general, fast, and strong foundation model. To this end, we present **Qwen-Image-2.1**, a foundation model that unifies text-to-image generation, single- and multi-image editing, and transparent image generation in a single framework. To support general image generation, we use latent-aligned RGB and RGBA VAEs, allowing a model trained in the RGB latent space to adopt the RGBA decoder without retraining. Building on this alignment, we propose Decoupled RGB–RGBA Post-Training: raster-centric reinforcement learning and transparency-aware continual training proceed separately, and on-policy distillation unifies their capabilities, preserving RGB quality gains without RGBA-specific rewards. For fast inference, we design a hybrid-granularity causal attention: textual tokens follow a token-level causal mask to preserve semantic coherence, while image tokens use a chunk-level causal mask, which allows the input images and editing instructions to be pre-computed once as a static KV cache and reused across all denoising steps, thereby reducing inference latency. For $1024\times1024$ generation with eight same-resolution reference images, this yields a $6.70\times$ end-to-end speedup over the full-attention baseline. The resulting model delivers strong performance, ranking first among open-source models on both text-to-image and single-image editing in LMArena.

![](images/b1eafbdf39916b76a5cb699ebbc0e6397448a1270ce5ba614ea53fb00378d5ee.webp)![](images/4ecfc8dc9b08dd1223e036a1ed2ef2fffb25fbfdd6bb2e97978898fb25dac932.webp) Figure 1: **LMArena performance of Qwen-Image-2.1.** Elo scores (higher is better, accessed on November 2, 2026) for text-to-image generation (left) and single-image editing (right). Qwen-Image-2.1 leads open-source models overall and across all seven categories.

![](images/47345798f89a93a3e57bbe9de8ec02568bd47abbae7c8275b9f21fa8f3f03278.webp)

Figure 2: **Showcase of Qwen-Image-2.1.** Examples span photorealistic portraits and scenes, stylized illustrations, product imagery, and text-rich graphic layouts. The bottom two rows show transparent image generation, with checkerboard backgrounds indicating transparency.

![](images/856bc24481d56fd24afba4558f4fa0346c381cc1b60ee410927deca7bf514291.webp)

Figure 3: **Showcase of Qwen-Image-2.1.** Examples illustrate single- and multi-image editing, including reference-based composition and localized modifications. The bottom rows demonstrate transparent image editing and image matting; checkerboard backgrounds indicate transparency.

# 1 Introduction

Image generation has witnessed remarkable progress in recent years \[18, 21, 78, 10, 67\]. Modern flow-based models can synthesize photorealistic images, render complex text, and follow intricate editing instructions, enabling a wide range of creative and productive applications.

Open-source image generation models have achieved impressive results in specific verticals: Qwen-Image \[78\] excels at text rendering, Qwen-Image-Edit \[65\] at image editing, Krea 2 \[40\] at portrait photography, Z-Image \[9\] at aesthetics, and LayerDiffuse \[96\] at transparent image generation. However, these models are often specialists: while stunning in specific domains, their general-purpose generation capabilities remain limited, making it difficult for them to accommodate the broad spectrum of real-world image generation needs.

In contrast, closed-source models \[26, 28, 55, 57, 67\] have demonstrated preliminary general-purpose generation capabilities. However, it remains unclear whether these services rely on tool invocation or the orchestration of multiple models, which makes it difficult for the community to analyze the underlying sources of their performance and to conduct further development and research. Moreover, such systems are typically very heavy—for example, GPT Image 2 \[28\] takes 123 seconds to generate a single image, limiting their use in latency-sensitive creative scenarios such as interactive design.

These observations point to a clear gap: *the community urgently needs a general, fast, and strong open image generation foundation model.* To address this gap, we present **Qwen-Image-2.1**, a foundation model built around these three goals: (1) **General**. We aim to build a single model that unifies text-to-image generation, single- and multi-image editing, and transparent image generation (see Fig. 2 and Fig. 3). A key obstacle is that transparent data are scarce and no reward models exist for RGBA images. We address this with a pair of latent-aligned RGB and RGBA VAEs, such that a model trained in the RGB latent space can operate with the RGBA VAE without retraining. This enables Decoupled RGB–RGBA Post-Training: starting from a shared RGB base model, one branch improves raster-centric generation quality through reinforcement learning with existing rewards, while the other learns transparency-aware tasks. On-policy distillation then combines their capabilities into a single unified model. (2) **Fast**. We aim to develop a lightweight and efficient model, reducing both inference latency and cost. From the architecture perspective, we design a hybrid-granularity causal attention that treats text and images differently. Textual tokens follow a conventional token-level causal mask to preserve coherent semantic understanding, while image tokens use a chunk-level causal mask. Combined with KV cache reuse, the input images and instructions serve as a static context that is pre-computed once at the first denoising step and cached thereafter, thereby improving inference efficiency. (3) **Strong**. Qwen-Image-2.1 ranks first among open-source models on both text-to-image generation and single-image editing on LMArena in overall Elo and all seven categories (as shown in Figure 1) and narrows the gap to closed-source systems.

We summarize our contributions as follows:

- We release **Qwen-Image-2.1**, an open image generation model that unifies text-to-image generation, single-/multi-image editing, and transparent image generation, providing the community with a general, fast, and strong foundation for further research and development.

- We introduce a hybrid-granularity causal attention mechanism, with token-level causal masking for text and chunk-level causal masking for images, enabling KV cache reuse of the static context across denoising steps, thereby improving inference efficiency.

- We propose Decoupled RGB–RGBA Post-Training: raster-centric reinforcement learning and transparency-aware continual training optimize separate models initialized from a shared RGB base. On-policy distillation then unifies their capabilities in a single model, preserving the RGB RL gains without requiring RGBA-specific rewards.

- Extensive experiments show that Qwen-Image-2.1 achieves state-of-the-art results among open-source models on different tasks.

# 2 Related Work

## 2.1 Raster-Centric Image Synthesis

Modern image generation models learn to transport Gaussian noise to the image distribution through diffusion and flow-based frameworks \[29, 70, 48, 49\]. Latent Diffusion models \[66, 59\] move the generation process from pixel space to a compressed latent space of an autoencoder \[37\], thereby reducing memory and computation costs. Diffusion Transformer backbones \[74, 58\] further enable scalability to billions of parameters \[11, 44, 18, 78, 10\].

Image editing has also been advanced by higher-quality editing datasets \[94, 91\] and dedicated editing models \[6, 76, 51\]. Among them, Qwen-Image-Edit \[78\] incorporates both high-level semantic features from vision-language models and low-level reconstructive features from autoencoders to improve both visual fidelity and semantic alignment. Similarly, FLUX.1 Kontext \[41\] appends the VAE features of the reference image to the target tokens along the sequence dimension. Since such in-context conditioning needs no task-specific modules, a growing number of models unify both generation and editing with a single unified framework \[82, 77, 80, 41, 78, 19, 90\].

Among these works, open-source models such as FLUX \[21, 20\], Qwen-Image \[78\], HiDream-I1 \[8\], Z-Image \[9\], and Krea 2 \[40\] push quality in specific aspects, while closed-source systems such as GPT Image \[26, 28\], Nano Banana \[55, 57\], and Seedream \[23, 67\] lead in general capability, although their technical details are not publicly available. In contrast, we target general-purpose capabilities in an open and fast model.

## 2.2 Transparency-Aware Image Synthesis

Transparency is an essential property in reusable visual assets: with an alpha channel, an element can be placed on any background, stacked with other layers, and edited on its own. Most RGBA generators are adapted from RGB generators, either by finetuning \[96, 75, 92\] or post-processing \[61\]. Image matting, which estimates the alpha channel from a given image, has also been extensively studied \[42, 86, 36, 79, 85\]. Meanwhile, multilayer image generation \[95, 30, 22, 60, 31, 32, 50\] and decomposition \[12, 89\] have been explored to support more flexible editing and compositionality. For instance, Qwen-Image-Layered \[89\] introduces an end-to-end framework that can decompose an image into a variable number of layers. More recently, Qwen-Image-Layered 1.5 \[90\] unified image generation and editing with native transparency awareness, supporting both raster-centric and transparency-aware tasks. Compared to this work, Qwen-Image-2.1 not only improves inference efficiency, but also explores how to integrate reinforcement learning gains into such unified models.

## 2.3 Efficient Inference with KV Cache

KV caching is a standard technique in autoregressive Transformer decoding \[74\]. In autoregressive video generation, block-causal attention \[88, 33, 52, 84\] has been adopted to enable KV caching of previous frames, thereby enabling fast streaming generation. However, in image generation and editing, the input text and images are usually concatenated with the noisy latent and processed with full attention at all denoising steps \[41, 78\]. Our hybrid-granularity causal attention and timestep-invariant conditioning make the condition static across timesteps so that it is computed once and reused, thereby increasing inference efficiency.

# 3 Architecture

As shown on the left of Fig. 4, Qwen-Image-2.1 consists of three components: (1) a pair of latent-aligned RGB and RGBA VAEs, where the RGB VAE is used for raster pretraining and reinforcement learning, and the RGBA VAE is used for transparency-aware continual training and retained in the final model; (2) a Qwen3-VL-8B \[5\] that encodes the input images together with the user prompt; and (3) a 7B single-stream causal multimodal diffusion transformer (Causal-MMDiT) that denoises the noisy target latent.

![](images/de7685a6148b74b54c8b82fc1a049c2f6690ebd13e3ef930414a74c2071502d5.webp)

Figure 4: **Architecture of Qwen-Image-2.1.** **Left**: The user prompt and the input images are encoded by Qwen3-VL-8B, and the input images are additionally encoded by an RGBA VAE. Text features, input-image latents, and the noisy latent form one interleaved sequence. **Right**: Hybrid-granularity causal attention mask where text tokens use a token-level causal mask, while every image forms a chunk that is bidirectional inside and causal across chunks. During inference, the conditional prefix is cached and reused across denoising steps.

## 3.1 Latent-Aligned RGB and RGBA VAEs

We aim to build a single model that unifies both raster-centric and transparency-aware image generation. However, transparent data are scarce and no reward model accepts RGBA inputs, so most capabilities have to be acquired in the raster pretraining and reinforcement learning. To introduce transparency afterwards without relearning these capabilities, we use a pair of RGB and RGBA VAEs with aligned latent spaces. We first train an RGB VAE with a visual foundation model (VFM) alignment loss \[87\], which regularizes the latent space towards pretrained semantic features. We then extend its input and output layers to four channels and continue training on both opaque and transparent images with the alpha-aware VFM alignment loss \[90\], which composites RGBA images over white and black backgrounds before extracting VFM features. Since they are anchored to the same semantic feature space, we observe that the latent spaces of the two VAEs remain closely aligned. Empirically, a diffusion model trained in the RGB VAE can operate with the RGBA VAE without retraining: for opaque content, the RGBA decoder preserves the visual appearance with an almost all-one alpha channel (Fig. 5). It allows us to conduct raster pretraining and reinforcement learning with the RGB VAE, and to switch to the RGBA VAE only when introducing transparency-aware tasks.

![](images/f3c018e5aebf437a7b3128d77d11afdbe07f83ef7a4e34fe9038f224dc026a6c.webp)

Figure 5: **Replacing the RGB VAE with the RGBA VAE.** Each pair compares outputs generated by the same diffusion model trained on the RGB VAE, while changing the VAE decoder. The replacement of the RGB VAE with the RGBA VAE preserves the visual appearance of opaque content.

## 3.2 Multimodal Condition Encoding

All tasks are handled by the same model and differ in the number of input images $K\!\ge\!0$: text-to-image generation corresponds to $K\!=\!0$, single-image editing to $K\!=\!1$, and multi-image editing to $K\!>\!1$.

The user prompt and the input images are fed into Qwen3-VL-8B, where the input images are composited over a white background to get three-channel inputs. We take the final hidden states as the condition features. Because the language model is causal, the text tokens that follow an image have attended to its visual features, so the user prompt features are already grounded in the input images. We then replace the visual hidden states from Qwen3-VL with the VAE latent tokens to provide reconstructive features. The resulting condition sequence reads $$\begin{equation}
  \mathcal{C} = [\,\mathbf{u};\ \mathbf{z}_{1}\cdots\mathbf{z}_{K};\ \mathbf{c}\,]
\end{equation}$$ where $\mathbf{u}$ denotes the system prefix, $\mathbf{z}_{k}$ the latent tokens of the $k$-th input image, and $\mathbf{c}$ the user prompt.

## 3.3 Causal-MMDiT

The Causal-MMDiT is a single-stream transformer with 7B parameters, where text and image tokens are concatenated into one sequence and processed with shared weights in every block. We train it with flow matching \[48, 49\]: given the clean target latent $\mathbf{x}_0$ and Gaussian noise $\boldsymbol{\epsilon}$, the noisy latent $\mathbf{x}_{t}$ and velocity $\mathbf{v}_{t}$ at timestep $t\!\in\![0,1]$ are defined as: $$\begin{equation}
  \mathbf{x}_{t}=(1-t)\,\mathbf{x}_0+t\,\boldsymbol{\epsilon}, \qquad
  \mathbf{v}_{t}=\boldsymbol{\epsilon}-\mathbf{x}_0.
\end{equation}$$ The model $\mathbf{v}_\theta$ is trained to predict the velocity: $$\begin{equation}
  \mathcal{L} = \mathbb{E}_{t,\mathcal{C},\mathbf{x}_0,\boldsymbol{\epsilon}}\big\|\, \mathbf{v}_\theta(\mathcal{C}, \mathbf{x}_{t}, t) - \mathbf{v}_{t}\big\|^2
\end{equation}$$

#### Hybrid-granularity causal attention.

Text and image have fundamentally different structures: text is sequential and its meaning depends on word order, whereas an image is a 2D signal whose tokens are best modeled jointly. We therefore apply causal attention at two granularities (as shown on the right of Fig. 4). Let $b(i)$ be the index of the image chunk that token $i$ belongs to, with $b(i)=-1$ for text tokens. Query $i$ may attend to key $j$ if and only if $$\begin{equation}
  j \le i \quad\lor\quad b(i)=b(j)\ge 0
\end{equation}$$

For text tokens, they can only see themselves and the preceding tokens, which matches the causal pretraining of the text encoder and keeps semantic understanding coherent. Because the instruction follows the input images, instruction tokens can attend to all input images.

Each input image and the target image forms a chunk whose tokens attend to each other bidirectionally, while attention across chunks remains causal. Multiple input images are separate chunks: a later image attends to earlier ones but not vice versa. The target image chunk is placed last and therefore attends to the whole sequence, whereas no context token attends to the target latent.

![](images/2e46b9e3cac212d2b8f5234f272faa40dda0cdb90ade492abcfe3bb6c41ef157.webp)

Figure 6: **Inference latency comparison.** Qwen-Image-2.0 uses full attention, while Qwen-Image-2.1 utilizes hybrid-granularity causal attention. Both the output and the reference images have a resolution of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1024</mn><mo>×</mo><mn>1024</mn></mrow><annotation encoding="application/x-tex">1024\times1024</annotation></semantics></math>. We report end-to-end latency with 40 sampling steps on an NVIDIA H800 GPU.

#### Timestep-invariant condition prefix and KV cache.

The hybrid-granularity causal attention mask prevents the condition prefix $\mathcal{C}$ from attending to the noisy target. However, timestep-dependent modulation can still change its hidden states across different denoising steps, making it impossible to reuse the prefix KV cache. To make the prefix representations timestep-invariant, we modulate all prefix tokens, including text and input images, with the embedding of a fixed timestep $t\!=\!0$, while target tokens use the embedding of the current timestep $t$. As a result, the keys and values of the prefix tokens in every layer are identical at all denoising steps. During sampling, the first step processes the full sequence and stores the keys and values of the condition prefix $\{\mathbf{K}^{(l)}_{\mathcal{C}},\mathbf{V}^{(l)}_{\mathcal{C}}\}_{l=1}^{L}$. Each subsequent step only processes the target tokens, whose queries attend to the concatenation of the cached prefix and the target itself, thereby improving inference efficiency.

Let $N_c$ and $N_x$ be the numbers of condition and target tokens. Without caching, every denoising step processes $N_c+N_x$ tokens and attention costs $\mathcal{O}\big((N_c+N_x)^2\big)$. With caching, the token-wise layers (QKV projections and FFN) process only $N_x$ tokens and attention costs $\mathcal{O}\big(N_x(N_c+N_x)\big)$ in every step after the first. Fig. 6 compares inference latency as the number of reference images increases. For a $1024\times1024$ output conditioned on eight reference images of the same resolution, cached causal attention reduces end-to-end latency from 250.3 s with full attention and 198.9 s with uncached causal attention to 37.4 s, yielding speedups of $6.70\times$ and $5.33\times$, respectively.

# 4 Training Pipeline

![](images/000864dd8bc88f146cf1b620e668efb45ac392c7219d2d2d65f1ad73a5b1d2fa.webp)

Figure 7: **Qwen-Image-2.1 training pipeline.** A shared RGB pretrained model initializes two branches: raster-centric reinforcement learning and transparency-aware continual training. On-policy distillation combines their capabilities into the final model.

## 4.1 RGB Pretraining

We first build a shared RGB base model by adapting Qwen-Image-2.0 \[97\] from full attention to hybrid-granularity causal attention, using the RGB VAE and the flow-matching objective in Sec. 3.3. The resulting base model provides shared visual generation and instruction-following capabilities for subsequent RGB and RGBA post-training.

## 4.2 Decoupled RGB–RGBA Post-Training

Transparent data are scarce, and no reward models exist for RGBA images. As shown in Fig. 7, we accommodate this dilemma through separate RGB and RGBA post-training initialized from the shared RGB base. The RGB branch optimizes specialized experts through reinforcement learning, while the RGBA branch undergoes transparency-aware continual training. On-policy distillation subsequently consolidates the resulting models.

**Raster-centric reinforcement learning.** During this stage, we utilize DiffusionNFT \[98\] to optimize the shared RGB base model, using the RGB VAE and existing image reward models. This design choice keeps reward-based quality optimization independent of transparency-aware continual training and allows it to proceed without RGBA-specific rewards. Specifically, we train three text-to-image experts, focusing on overall aesthetics and realism (T2I-General), facial attractiveness and fine-grained portrait details (T2I-Portrait), and realistic and accurate text rendering (T2I-Text). We also train a model for image editing (Edit-General) to optimize instruction-following and visual-consistency capabilities.

**Transparency-aware continual training.** During this stage, we initialize the RGBA branch from the RGB base model, replace the RGB VAE with its latent-aligned RGBA counterpart, and continue training on transparency-aware datasets. As discussed in Sec. 3.1, this replacement preserves the visual appearance of opaque outputs, allowing this branch to build on the capabilities learned during RGB pretraining. Since the RGBA latent representation jointly encodes appearance and transparency, the resulting model natively supports different transparency-aware tasks, including zero-shot transparent image editing.

**On-policy distillation.** Finally, we consolidate the raster-centric reinforcement learning improvements and transparency-aware capabilities through on-policy distillation \[83\]. We initialize the student from the RGBA branch and use the RGB experts as distillation teachers, replacing their VAEs with the latent-aligned RGBA VAE. To preserve transparency-aware capabilities, we additionally use the RGBA model as an anchor teacher. During distillation, the student generates samples by solving the reverse ODE. The model is then trained to match the corresponding expert’s velocity prediction at each point along the ODE trajectory. The final model retains the RGBA VAE for both input encoding and output decoding, supporting opaque and transparent content within a unified generation and editing framework. This procedure transfers the quality gains from raster-centric reinforcement learning to the final model without requiring any RGBA-specific reward models.

# 5 Experiments

## 5.1 Training Data

**Raster-centric datasets.** To achieve robust general-purpose generation capability, we directly utilize the dataset from Qwen-Image-2.0 \[97\], covering diverse domains and tasks, including conventional text-to-image generation, single-image editing, and multi-image editing.

**Transparency-aware datasets.** We leverage transparent image generation and referring image matting datasets collected by Qwen-Image-Layered 1.5 \[90\]. Notably, there are no existing training datasets for transparent image editing.

## 5.2 Implementation Details

**RGB pretraining.** We train the RGB base in two stages using the Adam optimizer \[2\]. We first train at resolutions of 512 and 1024 for 45K steps, with a batch size of 4K and a learning rate of $4\times10^{-5}$. We then continue training for another 9.7K steps at mixed resolutions of 512, 1024, and 2048, reducing the batch size to 1.5K and the learning rate to $2\times10^{-5}$. Throughout RGB pretraining, image generation and editing data are mixed at a ratio of 6:4.

**Raster-centric reinforcement learning.** We optimize each expert for 10 steps using the Adam optimizer with a learning rate of $1\times10^{-5}$. At each optimization step, we sample 80 prompts and generate 48 rollouts per prompt, each with 40 denoising steps.

**Transparency-aware continual training.** We train the RGBA branch for 7.8K steps at mixed resolutions of 512, 1024, and 2048, with a batch size of 1,200 and a learning rate of $2\times10^{-5}$. During this stage, raster-centric and transparency-aware datasets are mixed at a ratio of 19:1.

**On-policy distillation.** We optimize the student model for 90 steps with a learning rate of $1\times10^{-5}$. At each optimization step, we sample 160 prompts from the teacher-specific training sets, using a sampling ratio of 11:3:3:2:1 for Edit-General, T2I-General, T2I-Text, T2I-Portrait, and Transparency-Anchor, respectively. The student generates a single rollout per prompt using 40 denoising steps.

## 5.3 Quantitative and Qualitative Results

### 5.3.1 Text-to-Image Generation

<table>
<thead>
<tr><th rowspan="2"><strong>Model</strong></th><th rowspan="2"><em>Quality</em></th><th rowspan="2"><em>Aesthetics</em></th><th rowspan="2"><em>Alignment</em></th><th><em>Real-world</em></th><th><em>Creative</em></th><th rowspan="2"><strong>Overall</strong></th></tr>
<tr><th><em>Fidelity</em></th><th><em>Generation</em></th></tr>
</thead>
<tbody>
<tr><td colspan="7"><strong>Closed-source Models</strong></td></tr>
<tr><td>Kling Image 2.1 [39]</td><td>49.11</td><td>50.15</td><td>49.18</td><td>44.74</td><td>44.67</td><td>48.26</td></tr>
<tr><td>Imagen 4.0 [34]</td><td>50.16</td><td>52.68</td><td>51.64</td><td>44.84</td><td>47.94</td><td>50.29</td></tr>
<tr><td>Imagen 4.0 Ultra [34]</td><td>50.90</td><td>54.25</td><td>54.02</td><td>45.59</td><td>51.14</td><td>51.99</td></tr>
<tr><td>GPT Image 1 [26]</td><td>52.34</td><td>55.09</td><td>56.28</td><td>48.14</td><td>55.78</td><td>54.07</td></tr>
<tr><td>FLUX.2 Pro [20]</td><td>52.30</td><td>56.94</td><td>57.01</td><td>47.29</td><td>56.18</td><td>54.57</td></tr>
<tr><td>FLUX.2 Max [20]</td><td>53.64</td><td>56.85</td><td>57.35</td><td>49.35</td><td>56.50</td><td>55.33</td></tr>
<tr><td>Seedream 4.0 [67]</td><td>54.01</td><td>58.81</td><td>56.64</td><td>51.05</td><td>58.15</td><td>56.21</td></tr>
<tr><td>Seedream 4.5 [7]</td><td>54.41</td><td>58.72</td><td>57.31</td><td>51.69</td><td>60.64</td><td>56.78</td></tr>
<tr><td>Seedream 5.0 Lite [68]</td><td>52.55</td><td>58.40</td><td>58.90</td><td>51.92</td><td>65.29</td><td>57.22</td></tr>
<tr><td>Nano Banana Pro [57]</td><td>55.67</td><td>60.26</td><td>61.25</td><td>54.07</td><td>66.23</td><td>59.45</td></tr>
<tr><td>GPT Image 1.5 [27]</td><td>55.14</td><td>60.88</td><td>61.72</td><td>53.95</td><td>66.35</td><td>59.65</td></tr>
<tr><td>Nano Banana 2 [56]</td><td>54.77</td><td>61.08</td><td>62.40</td><td>54.28</td><td>67.05</td><td>59.82</td></tr>
<tr><td>GPT Image 2 [28]</td><td><strong>58.65</strong></td><td><strong>67.53</strong></td><td><strong>65.85</strong></td><td><strong>57.38</strong></td><td><strong>75.23</strong></td><td><strong>64.69</strong></td></tr>
<tr><td colspan="7"><strong>Open-source Models</strong></td></tr>
<tr><td>GLM Image [93]</td><td>49.26</td><td>50.64</td><td>47.90</td><td>44.69</td><td>45.23</td><td>48.19</td></tr>
<tr><td>Qwen-Image [78]</td><td>48.44</td><td>52.25</td><td>50.72</td><td>43.16</td><td>47.30</td><td>49.23</td></tr>
<tr><td>HunyuanImage 3.0 [10]</td><td>50.35</td><td>53.57</td><td>52.00</td><td>44.31</td><td>49.12</td><td>50.81</td></tr>
<tr><td>Qwen-Image-2512 [62]</td><td>51.76</td><td>54.74</td><td>52.72</td><td>47.00</td><td>50.19</td><td>52.06</td></tr>
<tr><td>Boogu-Image-0.1 [13]</td><td>50.58</td><td>55.20</td><td>55.99</td><td>47.35</td><td>56.74</td><td>53.57</td></tr>
<tr><td>MOSS-Image-SFT [4]</td><td>54.36</td><td>59.44</td><td>59.24</td><td>52.56</td><td>64.88</td><td>58.07</td></tr>
<tr><td>Qwen-Image-2.1</td><td><strong>57.28</strong></td><td><strong>62.48</strong></td><td><strong>60.72</strong></td><td><strong>54.47</strong></td><td><strong>66.36</strong></td><td><strong>60.28</strong></td></tr>
</tbody>
</table>

Table 1: Overall text-to-image generation performance on Qwen-Image-Bench \[46\].

![](images/82fee87fc5a75db0f08f4052cd5dc82efe4f3260055761f8fea80ad99c3bec50.webp)

Figure 8: **Qualitative comparison of text-to-image generation.** Text prompts are shown above each row. Qwen-Image-2.1 demonstrates superior realism, aesthetics, and text fidelity (please zoom in for a detailed view).

Table 1 presents text-to-image performance on Qwen-Image-Bench \[46\], where Qwen-Image-2.1 leads all evaluated open-source models in both the overall score and each of the five dimensions. It achieves an overall score of 60.28, surpassing MOSS-Image-SFT’s 58.07 by 2.21 points. Improvements over MOSS-Image-SFT extend across all five dimensions, including gains of 3.04 points in aesthetics and 1.91 points in real-world fidelity, indicating that the advantage is not driven by a single aspect of generation. With only 7B parameters, Qwen-Image-2.1 also outperforms several evaluated closed-source systems, including GPT Image 1.5 and Nano Banana 2, in overall score, demonstrating competitive performance against leading proprietary models.

Fig. 8 complements these quantitative results with qualitative comparisons covering text-rich layouts and a photographic scene. The text-rich examples highlight the ability of Qwen-Image-2.1 to render complex textual content with high fidelity while maintaining coherent visual organization, whereas the photographic example illustrates its strengths in realism and aesthetics. Together, these examples demonstrate improvements over the compared open-source models across both text-intensive compositions and realistic imagery.

### 5.3.2 Image Editing

**Single-image editing.** Table 2 presents quantitative results for single-image editing on GEdit \[51\]. Qwen-Image-2.1 achieves the highest overall and semantic consistency scores among the evaluated open-source models in both languages, highlighting its strong instruction-following capability. It also outperforms several closed-source systems, including Seedream 4.0 and Nano Banana Pro, in overall scores across both languages. The advantage is particularly clear in semantic consistency: Qwen-Image-2.1 scores 9.123 in English and 9.274 in Chinese, compared with 8.806 and 8.861 for JoyAI-Image-Edit. The corresponding overall scores improve from 8.290 to 8.366 and from 8.208 to 8.524.

| **Model** | **English $\uparrow$** | **Chinese $\uparrow$** |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
|  | **SC** | **PQ** | **O** | **SC** | **PQ** | **O** |
| **Closed-source Models** |  |  |  |  |  |  |
| Gemini 2.0 Flash \[24\] | 6.866 | 7.436 | 6.509 | 5.259 | 7.600 | 5.143 |
| FLUX.1 Kontext Pro \[41\] | 7.020 | 7.600 | 6.560 | – | – | – |
| GPT-4o \[26\] | 7.743 | 8.133 | 7.494 | 7.518 | 8.023 | 7.301 |
| Nano Banana Pro \[57\] | 7.860 | 8.330 | 7.540 | 7.510 | 8.310 | 7.250 |
| Seedream 4.0 \[67\] | 8.240 | 8.080 | 7.680 | 8.190 | 8.140 | 7.710 |
| Qwen-Image-3.0 \[63\] | 8.680 | 8.370 | 8.400 | 8.840 | 8.340 | 8.490 |
| Seedream 5.0 Pro \[69\] | 9.020 | **8.450** | 8.530 | 9.070 | **8.370** | 8.530 |
| GPT Image 2 \[28\] | **9.420** | 8.310 | **8.730** | **9.430** | 8.310 | **8.760** |
| **Open-source Models** |  |  |  |  |  |  |
| InstructPix2Pix \[6\] | 3.296 | 6.189 | 3.219 | – | – | – |
| MagicBrush \[94\] | 4.517 | 6.371 | 4.185 | – | – | – |
| UniWorld-V1 \[47\] | 4.930 | 7.430 | 4.850 | – | – | – |
| OmniGen \[82\] | 5.879 | 5.871 | 5.005 | – | – | – |
| OmniGen2 \[77\] | 7.160 | 6.770 | 6.410 | – | – | – |
| Step1X-Edit \[51\] | 7.131 | 6.998 | 6.444 | 7.299 | 7.142 | 6.658 |
| BAGEL \[16\] | 7.360 | 6.830 | 6.520 | 7.340 | 6.850 | 6.500 |
| Step1X-Edit-v1.1 \[51\] | 7.658 | 7.354 | 6.969 | 7.647 | 7.398 | 6.983 |
| LLaDA-Image \[14\] | 8.040 | 7.180 | 7.330 | 7.710 | 7.590 | 7.290 |
| FLUX.2 \[dev\] \[20\] | 7.840 | 8.060 | 7.410 | 7.690 | 8.040 | 7.280 |
| SenseNova-U1 \[17\] | 8.270 | 7.490 | 7.470 | 8.610 | 7.360 | 7.700 |
| Qwen-Image-Edit-2509 \[64\] | 8.150 | 7.860 | 7.540 | 8.050 | 7.880 | 7.490 |
| Qwen-Image-Edit-2511 \[65\] | 8.000 | 7.860 | 7.560 | 7.820 | 7.790 | 7.520 |
| LongCat-Image-Edit \[72\] | 8.180 | 8.000 | 7.640 | 8.080 | 7.990 | 7.600 |
| FireRed-Image-Edit \[73\] | 8.360 | 8.250 | 7.940 | 8.280 | **8.220** | 7.880 |
| JoyAI-Image-Edit \[71\] | 8.806 | **8.273** | 8.290 | 8.861 | 8.119 | 8.208 |
| Qwen-Image-2.1 | **9.123** | 8.050 | **8.366** | **9.274** | 8.091 | **8.524** |

Table 2: Overall single-image editing performance on GEdit \[51\]. SC: Semantic Consistency; PQ: Perceptual Quality; O: Overall.

**Multi-image editing.** Table 3 presents quantitative results for multi-image editing on MDMR-Bench \[99\]. Qwen-Image-2.1 outperforms all evaluated open-source models across all five dimensions, achieving an overall score of 86.8. It also surpasses several closed-source systems and ranks second overall among all evaluated models. Notably, Qwen-Image-2.1 achieves the highest following and minimality scores across open- and closed-source models, demonstrating its strong instruction adherence while minimizing unintended changes.

| **Model** | **Following** | **Consistency** | **Composition** | **Minimality** | **Quality** | **Overall** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| **Closed-source Models** |  |  |  |  |  |  |
| GPT Image 1.5 \[27\] | 90.3 | 72.1 | 85.9 | 56.8 | 85.6 | 77.5 |
| Seedream 4.0 \[67\] | 85.3 | 73.4 | 80.7 | 69.7 | 82.8 | 77.8 |
| Seedream 5.0 \[68\] | 86.2 | 74.0 | 81.1 | 71.5 | 84.3 | 78.8 |
| Nano Banana 2 \[56\] | 88.0 | 82.0 | 81.2 | 72.1 | 84.1 | 81.2 |
| Nano Banana Pro \[57\] | **91.2** | 84.6 | 83.9 | 80.4 | 87.0 | 85.1 |
| GPT Image 2 \[28\] | 90.1 | **87.4** | **90.8** | **84.5** | **93.2** | **88.8** |
| **Open-source Models** |  |  |  |  |  |  |
| OmniGen2 \[77\] | 30.1 | 22.2 | 34.6 | 21.1 | 42.1 | 28.6 |
| DreamOmni2 \[81\] | 43.9 | 31.0 | 49.8 | 33.1 | 63.0 | 41.9 |
| BAGEL \[16\] | 37.3 | 40.7 | 34.7 | 58.1 | 39.8 | 41.9 |
| Qwen-Image-Edit \[78\] | 47.7 | 46.4 | 51.5 | 49.1 | 61.3 | 49.9 |
| FLUX.2 \[20\] | 46.5 | 50.0 | 51.1 | 51.5 | 63.8 | 51.3 |
| Qwen-Image-2.1 | **92.8** | **86.5** | **83.4** | **86.5** | **84.8** | **86.8** |

Table 3: Overall multi-image editing performance on MDMR-Bench \[99\].

![](images/367b49b21355b8677917bfd4c368d42e64d191533f1640f4a0d5fb0977d7a573.webp)

Figure 9: **Qualitative comparison of image editing.** The input images are shown in the leftmost column, with editing prompts displayed above each row. Qwen-Image-2.1 demonstrates superior visual consistency while reducing unintended changes (see the girl’s facial expression in the second row).

Fig. 9 presents a qualitative comparison of image editing. As demonstrated, Qwen-Image-2.1 achieves superior visual consistency while reducing unintended changes. Specifically, in the first row, Qwen-Image-2.1 is the only model that preserves both the low wall on the left and the upright railing. In the second row, Nano Banana 2 and Seedream 5.0 Pro alter the girl’s facial expression, whereas Qwen-Image-2.1 retains these details more faithfully.

### 5.3.3 Transparent Image Generation

Table 4 reports quantitative results for transparent image generation on GenEval \[25\]. Qwen-Image-2.1 achieves the highest score across all evaluation dimensions, underscoring its robust instruction-following capability. Furthermore, Fig. 10 provides a qualitative comparison, highlighting our model’s advantages in text rendering and prompt adherence. As shown in the first row, LayerDiffuse and AlphaVAE struggle to correctly render the requested text, while OmniAlpha fails to faithfully follow the prompt (see the third tag). In contrast, Qwen-Image-2.1 successfully generates accurate text while complying with the prompt.

<table>
<thead>
<tr><th rowspan="2"><strong>Model</strong></th><th><strong>Single</strong></th><th><strong>Two</strong></th><th rowspan="2"><strong>Counting</strong></th><th rowspan="2"><strong>Colors</strong></th><th rowspan="2"><strong>Position</strong></th><th><strong>Attribute</strong></th><th rowspan="2"><strong>Overall↑</strong></th></tr>
<tr><th><strong>Object</strong></th><th><strong>Objects</strong></th><th><strong>Binding</strong></th></tr>
</thead>
<tbody>
<tr><td>LayerDiffuse [96]</td><td>0.95</td><td>0.71</td><td>0.40</td><td>0.84</td><td>0.16</td><td>0.27</td><td>0.55</td></tr>
<tr><td>AlphaVAE [75]</td><td>0.95</td><td>0.66</td><td>0.70</td><td>0.75</td><td>0.18</td><td>0.38</td><td>0.60</td></tr>
<tr><td>OmniAlpha [92]</td><td>0.88</td><td>0.92</td><td>0.79</td><td>0.81</td><td>0.52</td><td>0.70</td><td>0.77</td></tr>
<tr><td>Qwen-Image-Layered 1.5 [90]</td><td><strong>0.98</strong></td><td>0.87</td><td>0.77</td><td>0.83</td><td>0.74</td><td>0.56</td><td>0.79</td></tr>
<tr><td><strong>Qwen-Image-2.1</strong></td><td><strong>0.98</strong></td><td><strong>0.94</strong></td><td><strong>0.88</strong></td><td><strong>0.91</strong></td><td><strong>0.87</strong></td><td><strong>0.76</strong></td><td><strong>0.89</strong></td></tr>
</tbody>
</table>

Table 4: Quantitative evaluation of transparent image generation on GenEval \[25\].

![](images/9b813eab0ccd3a801e2647d0966cba81aa2696d80684e7c4525ea8f2ef4fa25e.webp)

Figure 10: **Qualitative comparison of transparent image generation.** Text prompts are provided above each row. Qwen-Image-2.1 excels at text rendering and prompt adherence.

### 5.3.4 Transparent Image Editing

Table 5 presents quantitative results for transparent image editing on TransEdit-Bench \[90\]. Qwen-Image-2.1 achieves the highest overall scores in both languages, demonstrating its strong general-purpose generative capabilities. Fig. 11 further provides a qualitative comparison: AlphaVAE+SDEdit fails to follow the editing instructions (second column), while Editing+Matting misidentifies the foreground and introduces noticeable matting artifacts (third column). In contrast, Qwen-Image-2.1 faithfully follows the editing instructions while maintaining transparency consistency.

| **Method** | **TransEdit-Bench-EN$\uparrow$** | **TransEdit-Bench-CN$\uparrow$** |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  | **SC** | **PQ** | **TC** | **O** | **SC** | **PQ** | **TC** | **O** |
| AlphaVAE \[75\]+SDEdit \[54\] | 1.64 | 7.49 | 5.43 | 1.94 | 1.46 | 7.38 | 5.21 | 1.92 |
| Editing \[78\]+Matting \[1\] | 8.94 | 7.68 | 8.93 | 8.30 | 8.92 | 7.69 | 8.85 | 8.25 |
| Qwen-Image-Layered 1.5 \[90\] | **9.23** | 7.72 | 9.45 | 8.65 | **9.08** | 7.72 | 9.39 | 8.54 |
| **Qwen-Image-2.1** | **9.23** | **7.80** | **9.60** | **8.78** | 9.06 | **7.80** | **9.48** | **8.63** |

Table 5: Quantitative evaluation of transparent image editing on TransEdit-Bench \[90\]. SC: Semantic Consistency. PQ: Perceptual Quality. TC: Transparency Consistency. O: Overall.

![](images/616d308a487eed532775b2d7704e3ee0c4ddf3842d73ef30bb830b624e1266c2.webp)

Figure 11: **Qualitative comparison of transparent image editing.** The leftmost column is the input image; text prompts are shown above each row. Qwen-Image-2.1 not only faithfully follows the instructions but also maintains transparency consistency.

### 5.3.5 Referring Image Matting

Table 6 reports quantitative results for referring image matting on RefMatte-RW100 \[43\], where Qwen-Image-2.1 achieves state-of-the-art performance in MSE and MAD. Fig. 12 further presents a qualitative comparison, underscoring our model’s strong semantic controllability.

| **Model** | **SAD$\downarrow$** | **MSE$\downarrow$** | **MAD$\downarrow$** |
|:---|:--:|:--:|:--:|
| MDETR \[35\] | 131.580 | 0.068 | 0.075 |
| CLIPSeg \[53\] | 211.860 | 0.118 | 0.122 |
| SAM \[38\] | 122.760 | 0.068 | 0.069 |
| MAM \[45\] | 120.100 | 0.066 | 0.068 |
| CLIPMat \[43\] | 85.830 | 0.047 | 0.050 |
| OmniAlpha \[92\] | **14.768** | 0.022 | 0.026 |
| Qwen-Image-Layered 1.5 \[90\] | 37.942 | 0.019 | 0.022 |
| **Qwen-Image-2.1** | 36.840 | **0.016** | **0.021** |

Table 6: Quantitative evaluation of referring image matting on RefMatte-RW100 \[43\].

![](images/f6b17869a26e71a718b998b98ada76263716ac4b9444673c794aa784be194891.webp)

Figure 12: **Qualitative comparison of referring image matting.** Input images are shown in the leftmost column, with referring prompts displayed above each row.

## 5.4 Ablation Study

**Latent-aligned RGB and RGBA VAE replacement.** Table 7 reports RGB reconstruction results on ImageNet \[15\] using different RGB/RGBA encoder-decoder combinations. Although the replacement of the encoder or decoder introduces a slight degradation, the model retains competitive reconstruction performance, outperforming several baselines. These results provide empirical evidence of compatibility between the RGB and RGBA latent spaces, supporting our decoupled RGB-RGBA post-training design.

| **Model** | **Enc** | **Dec** | **PSNR$\uparrow$** | **SSIM$\uparrow$** | **LPIPS$\downarrow$** |
|:---|:--:|:--:|:--:|:--:|:--:|
| SD-3.5 \[18\] | – | – | 31.22 | 0.8839 | 0.0459 |
| FLUX.1-dev \[21\] | – | – | 32.84 | 0.9155 | 0.0445 |
| HunyuanImage 3.0 \[10\] | – | – | 31.08 | 0.8655 | 0.0812 |
| Cosmos-CI8x8 \[3\] | – | – | 32.23 | 0.9010 | 0.1086 |
| **Qwen-Image-2.1** | RGB | RGB | 33.30 | 0.9220 | 0.0363 |
|  | RGB | RGBA | 31.68 | 0.9099 | 0.0444 |
|  | RGBA | RGBA | 33.08 | 0.9170 | 0.0302 |
|  | RGBA | RGB | 31.51 | 0.9059 | 0.0447 |

Table 7: RGB reconstruction quality on ImageNet \[15\] under different VAE configurations. Baselines use their original encoder–decoder pairs; “–” indicates replacement is not applicable.

**Hybrid-granularity causal attention and KV cache reuse.** Table 8 evaluates the impact of hybrid-granularity causal attention and KV cache reuse. Compared with full attention, hybrid-granularity causal attention not only maintains competitive performance but also enables KV cache reuse. Furthermore, KV cache reuse preserves the benchmark scores while significantly reducing inference latency, particularly for image editing.

<table>
<thead>
<tr><th rowspan="2"><strong>Method</strong></th><th rowspan="2"><strong>KV cache</strong></th><th colspan="2"><strong>Qwen-Image-Bench EN</strong></th><th colspan="2"><strong>GEdit EN</strong></th></tr>
<tr><th><strong>Overall↑</strong></th><th><strong>Latency (s)↓</strong></th><th><strong>Overall</strong>↑</th><th><strong>Latency (s)↓</strong></th></tr>
</thead>
<tbody>
<tr><td>Full attention</td><td>-</td><td>57.84</td><td>43.92</td><td><strong>8.370</strong></td><td>107.99</td></tr>
<tr><td>Hybrid-granularity causal attention</td><td>×</td><td><strong>60.28</strong></td><td>42.97</td><td>8.366</td><td>94.14</td></tr>
<tr><td>Hybrid-granularity causal attention</td><td>✓</td><td><strong>60.28</strong></td><td><strong>40.28</strong></td><td>8.366</td><td><strong>56.12</strong></td></tr>
</tbody>
</table>

Table 8: Ablation study on attention masks and KV cache reuse.

**Decoupled RGB–RGBA Post-Training.** Table 9 validates the effectiveness of decoupled RGB–RGBA post-training. Compared with OPD using the RGB base as a teacher (OPD w/o RGB RL), the full model achieves higher scores on all four benchmarks, indicating that gains from raster-centric reinforcement learning also benefit transparency-aware tasks. Furthermore, removing the RGBA anchor substantially degrades performance on transparency-aware tasks, highlighting its importance in preserving these capabilities during on-policy distillation.

<table>
<thead>
<tr><th rowspan="2"><strong>Model</strong></th><th colspan="2"><strong>Raster-centric</strong></th><th colspan="2"><strong>Transparency-aware</strong></th></tr>
<tr><th><strong>Qwen-Image-Bench</strong></th><th><strong>GEdit</strong></th><th><strong>GenEval</strong></th><th><strong>TransEdit-Bench</strong></th></tr>
</thead>
<tbody>
<tr><td>RGB base</td><td>57.69</td><td>7.835</td><td>–</td><td>–</td></tr>
<tr><td>RGBA branch</td><td>55.93</td><td>7.870</td><td>0.84</td><td>8.40</td></tr>
<tr><td>OPD w/o RGB RL</td><td>56.46</td><td>7.815</td><td>0.81</td><td>8.43</td></tr>
<tr><td>OPD w/o RGBA anchor</td><td>60.57</td><td>8.359</td><td>0.76</td><td>5.36</td></tr>
<tr><td><strong>Full model</strong></td><td>60.28</td><td>8.366</td><td>0.89</td><td>8.78</td></tr>
</tbody>
</table>

Table 9: Ablation of decoupled RGB–RGBA post-training. We report overall scores on raster-centric and transparency-aware benchmarks.

# 6 Conclusion

We present Qwen-Image-2.1, a general, fast, and strong open image generation foundation model. To unify text-to-image generation, single- and multi-image editing, and transparent image generation, we introduce a pair of latent-aligned RGB and RGBA VAEs. This design enables Decoupled RGB–RGBA Post-Training, where raster-centric reinforcement learning and transparency-aware continual training are conducted separately and subsequently merged into a unified model via on-policy distillation. Furthermore, we propose hybrid-granularity causal attention, which enables prefix KV cache reuse to accelerate inference. Extensive experiments demonstrate that Qwen-Image-2.1 achieves superior performance on different tasks, establishing a practical foundation for future research and development.

# 7 Authors

Shengming Yin, Zhening Liu, Ningyuan Tang, Zekai Zhang, Yanran Zhang, Chenyang Zhu, Kun Yan, Xiao Xu, Jiahao Li,Kaiyuan Gao, Yuxiang Chen, Jie Zhang, Xiaoyue Chen, Zikai Zhou, Lihan Jiang, Donghao Zhou, Shuo Cao, Zihao Liu, Binxuan Zhao, Jiahao Wang, Qihang Ai, Rui Song, Yitong Wang, Zhendong Wang, Yan Shu, Zhouyang Li, Niantong Li, Weixu Qiao, Guangzheng Hu, Hu Wei, Yanan Wang, Bing Zhao, Yunfei Mao, Siyu Wang, Hongqing Chen, Chang Si, Zhixiang Ruan, Xing Wang, Langshi Chen, Man Yuan, Deqing Li, Yujia Wu, Keyue Jiang, Xingrui Wang, Kuan Zhou, Yu Wu, Hao Meng, Xiaofei Sun, Na Ni, Zenan Liu, Tingkun Wen, Xiaoxiao Xu, Lin Qu, Dayiheng Liu, An Yang, Fei Zong, Hongzhu Shi, Hai Xu, Wei Wang, Yichang Zhang, Jiamang Wang, Lionel M. Ni, Heung-Yeung Shum, Bo Zheng, Chenfei Wu[^1]

## References

[1] Peng Zheng, Dehong Gao, Deng-Ping Fan, Li Liu, Jorma Laaksonen, Wanli Ouyang, and Nicu Sebe. Bilateral reference for high-resolution dichotomous image segmentation. *CAAI Artificial Intelligence Research*, 2024.

[2] Diederik P. Kingma and Jimmy Ba. Adam: A method for stochastic optimization. *arXiv preprint arXiv:1412.6980*, 1412(6), 2014.

[3] Niket Agarwal, Arslan Ali, Maciej Bala, Yogesh Balaji, Erik Barker, Tiffany Cai, Prithvijit Chattopadhyay, Yongxin Chen, Yin Cui, Yifan Ding, Daniel Dworakowski, Jiaojiao Fan, Michele Fenzi, Francesco Ferroni, Sanja Fidler, Dieter Fox, Songwei Ge, Yunhao Ge, Jinwei Gu, Siddharth Gururani, Ethan He, Jiahui Huang, Jacob Huffman, Pooya Jannaty, Jingyi Jin, Seung Wook Kim, Gergely Klár, Grace Lam, Shiyi Lan, Laura Leal-Taixe, Anqi Li, Zhaoshuo Li, Chen-Hsuan Lin, Tsung-Yi Lin, Huan Ling, Ming-Yu Liu, Xian Liu, Alice Luo, Qianli Ma, Hanzi Mao, Kaichun Mo, Arsalan Mousavian, Seungjun Nah, Sriharsha Niverty, David Page, Despoina Paschalidou, Zeeshan Patel, Lindsey Pavao, Morteza Ramezanali, Fitsum Reda, Xiaowei Ren, Vasanth Rao Naik Sabavat, Ed Schmerling, Stella Shi, Bartosz Stefaniak, Shitao Tang, Lyne Tchapmi, Przemek Tredak, Wei-Cheng Tseng, Jibin Varghese, Hao Wang, Haoxiang Wang, Heng Wang, Ting-Chun Wang, Fangyin Wei, Xinyue Wei, Jay Zhangjie Wu, Jiashu Xu, Wei Yang, Lin Yen-Chen, Xiaohui Zeng, Yu Zeng, Jing Zhang, Qinsheng Zhang, Yuxuan Zhang, Qingqing Zhao, and Artur Zolkowski. Cosmos world foundation model platform for physical ai. *arXiv preprint arXiv:2501.03575*, 2025.

[4] MOSI. Moss-image technical report. *arXiv preprint arXiv:2610.23374*, 2026.

[5] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, Wenbin Ge, Zhifang Guo, Qidong Huang, Jie Huang, Fei Huang, Binyuan Hui, Shutong Jiang, Zhaohai Li, Mingsheng Li, Mei Li, Kaixin Li, Zicheng Lin, Junyang Lin, Xuejing Liu, Jiawei Liu, Chenglong Liu, Yang Liu, Dayiheng Liu, Shixuan Liu, Dunjie Lu, Ruilin Luo, Chenxu Lv, Rui Men, Lingchen Meng, Xuancheng Ren, Xingzhang Ren, Sibo Song, Yuchong Sun, Jun Tang, Jianhong Tu, Jianqiang Wan, Peng Wang, Pengfei Wang, Qiuyue Wang, Yuxuan Wang, Tianbao Xie, Yiheng Xu, Haiyang Xu, Jin Xu, Zhibo Yang, Mingkun Yang, Jianxin Yang, An Yang, Bowen Yu, Fei Zhang, Hang Zhang, Xi Zhang, Bo Zheng, Humen Zhong, Jingren Zhou, Fan Zhou, Jing Zhou, Yuanzhi Zhu, and Ke Zhu. Qwen3-vl technical report. *arXiv preprint arXiv:2511.21631*, 2025.

[6] Tim Brooks, Aleksander Holynski, and Alexei A Efros. Instructpix2pix: Learning to follow image editing instructions. In *2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 18392–18402. IEEE, 2023.

[7] ByteDance Seed. "seedream 4.5", 2026. Accessed: 2026-05-14.

[8] Qi Cai, Jingwen Chen, Yang Chen, Yehao Li, Fuchen Long, Yingwei Pan, Zhaofan Qiu, Yiheng Zhang, Fengbin Gao, Peihan Xu, et al. Hidream-i1: A high-efficient image generative foundation model with sparse diffusion transformer. *arXiv preprint arXiv:2505.22705*, 2025.

[9] Huanqia Cai, Sihan Cao, Ruoyi Du, Peng Gao, Aiming Hao, Steven Hoi, Zhaohui Hou, Shijie Huang, Dengyang Jiang, Yuming Jiang, et al. Z-image: An efficient image generation foundation model with single-stream diffusion transformer. *arXiv preprint arXiv:2511.22699*, 2025.

[10] Siyu Cao, Hangting Chen, Peng Chen, Yiji Cheng, Yutao Cui, Xinchi Deng, Ying Dong, Kipper Gong, Tianpeng Gu, Xiusen Gu, et al. Hunyuanimage 3.0 technical report. *arXiv e-prints*, 2025.

[11] Junsong Chen, Jincheng Yu, Chongjian Ge, Lewei Yao, Enze Xie, Zhongdao Wang, James Kwok, Ping Luo, Huchuan Lu, and Zhenguo Li. PixArt-$\alpha$: Fast training of diffusion transformer for photorealistic text-to-image synthesis. In *International conference on learning representations*, volume 2024, pages 57611–57640, 2024.

[12] Jingye Chen, Zhaowen Wang, Nanxuan Zhao, Li Zhang, Difan Liu, Jimei Yang, and Qifeng Chen. Rethinking layered graphic design generation with a top-down approach. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 16861–16870, 2025.

[13] Guoxuan Chen, Chufeng Xiao, Haoran Yang, Siyue Xie, Binxiao Huang, Ming Zhang, Cheuk Him Chau, Xinyu Fu, Yingzhao Lian, Tom SY Li, et al. Boogu-image-0.1: Boosting open agentic multimodal generation via understanding under a minimal budget. *arXiv e-prints*, 2026.

[14] Chuyan Chen, Haoxing Chen, Kun Chen, Zhenglin Cheng, Long Cui, Ruishan Fang, Zhangxuan Gu, Zhicheng Huang, Zhenzhong Lan, Yuanting Lei, et al. Llada-image: Building strong image generators with fully open training recipes. *arXiv preprint arXiv:2609.03796*, 2026.

[15] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. Imagenet: A large-scale hierarchical image database. In *2009 IEEE conference on computer vision and pattern recognition*, pages 248–255. IEEE, 2009.

[16] Chaorui Deng, Deyao Zhu, Kunchang Li, Chenhui Gou, Feng Li, Zeyu Wang, Shu Zhong, Weihao Yu, Xiaonan Nie, Ziang Song, Guang Shi, and Haoqi Fan. Emerging properties in unified multimodal pretraining. *arXiv preprint arXiv:2505.14683*, 2025.

[17] Haiwen Diao, Penghao Wu, Hanming Deng, Jiahao Wang, Shihao Bai, Silei Wu, Weichen Fan, Wenjie Ye, Wenwen Tong, Xiangyu Fan, et al. Sensenova-u1: Unifying multimodal understanding and generation with neo-unify architecture. *arXiv preprint arXiv:2605.12500*, 2026.

[18] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, et al. Scaling rectified flow transformers for high-resolution image synthesis. In *Forty-first international conference on machine learning*, 2024.

[19] Kailai Feng, Yuxiang Wei, Bo Chen, Yang Pan, Songwei Liu, Chenqian Yan, Yuan Gao, and Wangmeng Zuo. Dreamlite: A lightweight on-device unified model for image generation and editing. In *European Conference on Computer Vision*, pages 214–232. Springer, 2026.

[20] Black Forest Labs. Flux.2: Frontier visual intelligence, 2025.

[21] Black Forest Labs. Flux. <https://github.com/black-forest-labs/flux>, 2024.

[22] Alessandro Fontanella, Petru-Daniel Tudosiu, Yongxin Yang, Shifeng Zhang, and Sarah Parisot. Generating compositional scenes via text-to-image rgba instance generation. *Advances in Neural Information Processing Systems*, 37:43864–43893, 2024.

[23] Yu Gao, Lixue Gong, Qiushan Guo, Xiaoxia Hou, Zhichao Lai, Fanshi Li, Liang Li, Xiaochen Lian, Chao Liao, Liyang Liu, et al. Seedream 3.0 technical report. *arXiv preprint arXiv:2504.11346*, 2025.

[24] Google DeepMind. Experiment with gemini 2.0 flash native image generation, 2025.

[25] Dhruba Ghosh, Hanna Hajishirzi, and Ludwig Schmidt. Geneval: An object-focused framework for evaluating text-to-image alignment. *Advances in Neural Information Processing Systems*, 36:52132–52152, 2023.

[26] OpenAI. GPT Image 1, 2025.

[27] OpenAI. GPT Image 1.5, 2025.

[28] OpenAI. GPT Image 2, 2026.

[29] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. *Advances in neural information processing systems*, 33:6840–6851, 2020.

[30] Runhui Huang, Kaixin Cai, Jianhua Han, Xiaodan Liang, Renjing Pei, Guansong Lu, Songcen Xu, Wei Zhang, and Hang Xu. Layerdiff: Exploring text-guided multi-layered composable image synthesis via layer-collaborative diffusion model. In *European Conference on Computer Vision*, pages 144–160. Springer, 2024.

[31] Junjia Huang, Pengxiang Yan, Jinhang Cai, Jiyang Liu, Zhao Wang, Yitong Wang, Xinglong Wu, and Guanbin Li. Dreamlayer: Simultaneous multi-layer generation via diffusion model. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 3357–3366, 2025.

[32] Dingbang Huang, Wenbo Li, Yifei Zhao, Xinyu Pan, Yanhong Zeng, and Bo Dai. Psdiffusion: Harmonized multi-layer image generation via layout and appearance alignment. In *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision*, pages 3233–3242, 2026.

[33] Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, and Eli Shechtman. Self forcing: Bridging the train-test gap in autoregressive video diffusion. *Advances in Neural Information Processing Systems*, 38:167283–167308, 2026.

[34] Google. Imagen 4, 2025.

[35] Aishwarya Kamath, Mannat Singh, Yann LeCun, Gabriel Synnaeve, Ishan Misra, and Nicolas Carion. Mdetr-modulated detection for end-to-end multi-modal understanding. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 1780–1790, 2021.

[36] Beomyoung Kim, Chanyong Shin, Joonhyun Jeong, Hyungsik Jung, Se-Yun Lee, Sewhan Chun, Dong-Hyun Hwang, and Joonsang Yu. Zim: Zero-shot image matting for anything. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 23828–23838, 2025.

[37] Diederik P Kingma and Max Welling. Auto-encoding variational bayes. *arXiv preprint arXiv:1312.6114*, 2013.

[38] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C. Berg, Wan-Yen Lo, Piotr Dollár, and Ross Girshick. Segment anything. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 4015–4026, 2023.

[39] Kling AI. "kling image 2.1", 2026. Accessed: 2026-05-14. Online image editing service for style transfer and artistic rendering.

[40] Krea AI. Krea 2. <https://www.krea.ai/krea-2>, 2026.

[41] Black Forest Labs, Stephen Batifol, Andreas Blattmann, Frederic Boesel, Saksham Consul, Cyril Diagne, Tim Dockhorn, Jack English, Zion English, Patrick Esser, et al. Flux. 1 kontext: Flow matching for in-context image generation and editing in latent space. *arXiv preprint arXiv:2506.15742*, 2025.

[42] Jizhizi Li, Jing Zhang, and Dacheng Tao. Deep automatic natural image matting. *arXiv preprint arXiv:2107.07235*, 2021.

[43] Jizhizi Li, Jing Zhang, and Dacheng Tao. Referring image matting. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 22448–22457, 2023.

[44] Zhimin Li, Jianwei Zhang, Qin Lin, Jiangfeng Xiong, Yanxin Long, Xinchi Deng, Yingfang Zhang, Xingchao Liu, Minbin Huang, Zedong Xiao, et al. Hunyuan-dit: A powerful multi-resolution diffusion transformer with fine-grained chinese understanding. *arXiv preprint arXiv:2405.08748*, 2024.

[45] Jiachen Li, Jitesh Jain, and Humphrey Shi. Matting anything. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 1775–1785, 2024.

[46] Niantong Li, Guangzheng Hu, Weixu Qiao, Ying Ba, Qichen Hong, Shijun Shen, Jinlin Wang, Fan Zhou, Jianye Kang, Xin Shang, et al. Qwen-image-bench: From generation to creation in text-to-image evaluation. In *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, pages 22760–22787, 2026.

[47] Bin Lin, Zongjian Li, Xinhua Cheng, Yuwei Niu, Yang Ye, Xianyi He, Shenghai Yuan, Wangbo Yu, Shaodong Wang, Yunyang Ge, et al. Uniworld-v1: High-resolution semantic encoders for unified visual understanding and generation. *arXiv preprint arXiv:2506.03147*, 2025.

[48] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. *arXiv preprint arXiv:2210.02747*, 2022.

[49] Xingchao Liu, Chengyue Gong, and Qiang Liu. Flow straight and fast: Learning to generate and transfer data with rectified flow. In *International Conference on Learning Representations*, 2023.

[50] Cheng Liu, Yiren Song, Haofan Wang, and Mike Zheng Shou. Omnipsd: Layered psd generation with diffusion transformer. *arXiv preprint arXiv:2512.09247*, 2025.

[51] Shiyu Liu, Yucheng Han, Peng Xing, Fukun Yin, Rui Wang, Wei Cheng, Jiaqi Liao, Yingming Wang, Honghao Fu, Chunrui Han, et al. Step1x-edit: A practical framework for general image editing. *arXiv preprint arXiv:2504.17761*, 2025.

[52] Kunhao Liu, Wenbo Hu, Jiale Xu, Ying Shan, and Shijian Lu. Rolling forcing: Autoregressive long video diffusion in real time. In *International Conference on Learning Representations*, volume 2026, pages 91177–91196, 2026.

[53] Timo Lüddecke and Alexander Ecker. Image segmentation using text and image prompts. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 7086–7096, 2022.

[54] Chenlin Meng, Yutong He, Yang Song, Jiaming Song, Jiajun Wu, Jun-Yan Zhu, and Stefano Ermon. SDEdit: Guided image synthesis and editing with stochastic differential equations. In *International Conference on Learning Representations*, 2022.

[55] Google DeepMind. Gemini 2.5 flash image, 2025.

[56] Google DeepMind. Nano banana 2, 2026.

[57] Google DeepMind. Gemini 3 pro image, 2025.

[58] William Peebles and Saining Xie. Scalable diffusion models with transformers. In *2023 IEEE/CVF International Conference on Computer Vision (ICCV)*, pages 4172–4182. IEEE, 2023.

[59] Dustin Podell, Zion English, Kyle Lacey, Andreas Blattmann, Tim Dockhorn, Jonas Müller, Joe Penna, and Robin Rombach. Sdxl: Improving latent diffusion models for high-resolution image synthesis. In *International Conference on Learning Representations*, volume 2024, pages 1862–1874, 2024.

[60] Yifan Pu, Yiming Zhao, Zhicong Tang, Ruihong Yin, Haoxing Ye, Yuhui Yuan, Dong Chen, Jianmin Bao, Sirui Zhang, Yanbin Wang, Lin Liang, Lijuan Wang, Ji Li, Xiu Li, Zhouhui Lian, Gao Huang, and Baining Guo. Art: Anonymous region transformer for variable multi-layer transparent image generation. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 7952–7962, 2025.

[61] Fabio Quattrini, Vittorio Pippi, Silvia Cascianelli, and Rita Cucchiara. Alfie: Democratising rgba image generation with no $\$\$\$$. In *European Conference on Computer Vision*, pages 38–55. Springer, 2024.

[62] Qwen Team. Qwen-image-2512. <https://qwen.ai/blog?id=qwen-image-2512>, 2025.

[63] Qwen Team. Qwen-image-3.0. <https://qwen.ai/blog?id=qwen-image-3.0>, 2026.

[64] Qwen Team. Qwen-image-edit-2509. <https://qwen.ai/blog?id=qwen-image-edit-2509>, 2025.

[65] Qwen Team. Qwen-image-edit-2511. <https://qwen.ai/blog?id=qwen-image-edit-2511>, 2025.

[66] Robin Rombach. High-resolution image synthesis with latent diffusion models. *arXiv preprint arXiv:2112.10752*, 2022.

[67] Team Seedream, Yunpeng Chen, Yu Gao, Lixue Gong, Meng Guo, Qiushan Guo, Zhiyao Guo, Xiaoxia Hou, Weilin Huang, Yixuan Huang, et al. Seedream 4.0: Toward next-generation multimodal image generation. *arXiv preprint arXiv:2509.20427*, 2025.

[68] ByteDance Seed. "seedream 5.0 lite", 2026.

[69] ByteDance Seed. "seedream 5.0 pro", 2026.

[70] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. *arXiv preprint arXiv:2010.02502*, 2020.

[71] Lin Song, Wenbo Li, Guoqing Ma, Wei Tang, Bo Wang, Yuan Zhang, Yijun Yang, Yicheng Xiao, Jianhui Liu, Yanbing Zhang, et al. Joyai-image: Awaking spatial intelligence in unified multimodal understanding and generation. *arXiv preprint arXiv:2605.04128*, 2026.

[72] Meituan LongCat Team, Hanghang Ma, Haoxian Tan, Jiale Huang, Junqiang Wu, Jun-Yan He, Lishuai Gao, Songlin Xiao, Xiaoming Wei, Xiaoqi Ma, et al. Longcat-image technical report. *arXiv preprint arXiv:2512.07584*, 2025.

[73] Super Intelligence Team, Changhao Qiao, Chao Hui, Chen Li, Cunzheng Wang, Dejia Song, Jiale Zhang, Jing Li, Qiang Xiang, Runqi Wang, et al. Firered-image-edit-1.0 technical report. *arXiv preprint arXiv:2602.13344*, 2026.

[74] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. *Advances in neural information processing systems*, 30, 2017.

[75] Zile Wang, Hao Yu, Jiabo Zhan, and Chun Yuan. Alphavae: Unified end-to-end rgba image reconstruction and generation with alpha-aware representation learning. *arXiv preprint arXiv:2507.09308*, 2025.

[76] Peng Wang, Yichun Shi, Xiaochen Lian, Zhonghua Zhai, Xin Xia, Xuefeng Xiao, Weilin Huang, and Jianchao Yang. Seededit 3.0: Fast and high-quality generative image editing. *arXiv preprint arXiv:2506.05083*, 2025.

[77] Chenyuan Wu, Pengfei Zheng, Ruiran Yan, Shitao Xiao, Xin Luo, Yueze Wang, Wanli Li, Xiyan Jiang, Yexin Liu, Junjie Zhou, Ze Liu, Ziyi Xia, Chaofan Li, Haoge Deng, Jiahao Wang, Kun Luo, Bo Zhang, Defu Lian, Xinlong Wang, Zhongyuan Wang, Tiejun Huang, and Zheng Liu. Omnigen2: Exploration to advanced multimodal generation. *arXiv preprint arXiv:2506.18871*, 2025.

[78] Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kun Yan, Sheng-ming Yin, Shuai Bai, Xiao Xu, Yilei Chen, et al. Qwen-image technical report. *arXiv preprint arXiv:2508.02324*, 2025.

[79] Ruihao Xia, Yu Liang, Peng-Tao Jiang, Hao Zhang, Qianru Sun, Yang Tang, Bo Li, and Pan Zhou. Towards natural image matting in the wild via real-scenario prior. *arXiv preprint arXiv:2410.06593*, 2024.

[80] Bin Xia, Yuechen Zhang, Jingyao Li, Chengyao Wang, Yitong Wang, Xinglong Wu, Bei Yu, and Jiaya Jia. Dreamomni: Unified image generation and editing. In *2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 28533–28543. IEEE, 2025.

[81] Bin Xia, Bohao Peng, Yuechen Zhang, Junjia Huang, Jiyang Liu, Jingyao Li, Haoru Tan, Sitong Wu, Chengyao Wang, Yitong Wang, et al. Dreamomni2: Multimodal instruction-based editing and generation. *arXiv preprint arXiv:2510.06679*, 2025.

[82] Shitao Xiao, Yueze Wang, Junjie Zhou, Huaying Yuan, Xingrun Xing, Ruiran Yan, Chaofan Li, Shuting Wang, Tiejun Huang, and Zheng Liu. Omnigen: Unified image generation. In *2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 13294–13304. IEEE, 2025.

[83] Yixian Xu, Kaiyuan Gao, Yuxiang Chen, Yilei Chen, Zecheng Tang, Zihao Liu, Zikai Zhou, Deqing Li, Hao Meng, Kuan Cao, et al. Qwen-image-2.0-rl technical report. *arXiv preprint arXiv:2606.27608*, 2026.

[84] Shuai Yang, Wei Huang, Ruihang Chu, Yicheng Xiao, Yuyang Zhao, Xianbang Wang, Muyang Li, Enze Xie, Yingcong Chen, Yao Lu, et al. Longlive: Real-time interactive long video generation. *arXiv preprint arXiv:2509.22622*, 2025.

[85] Jingfeng Yao, Xinggang Wang, Lang Ye, and Wenyu Liu. Matte anything: Interactive natural image matting with segment anything model. *Image and Vision Computing*, 147:105067, 2024.

[86] Jingfeng Yao, Xinggang Wang, Shusheng Yang, and Baoyuan Wang. Vitmatte: Boosting image matting with pre-trained plain vision transformers. *Information Fusion*, 103:102091, 2024.

[87] Jingfeng Yao, Bin Yang, and Xinggang Wang. Reconstruction vs. generation: Taming optimization dilemma in latent diffusion models. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 15703–15712, 2025.

[88] Tianwei Yin, Qiang Zhang, Richard Zhang, William T Freeman, Fredo Durand, Eli Shechtman, and Xun Huang. From slow bidirectional to fast autoregressive video diffusion models. In *2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 22963–22974. IEEE, 2025.

[89] Shengming Yin, Zekai Zhang, Zecheng Tang, Kaiyuan Gao, Xiao Xu, Kun Yan, Jiahao Li, Yilei Chen, Yuxiang Chen, Heung-Yeung Shum, Lionel M. Ni, Jingren Zhou, Junyang Lin, and Chenfei Wu. Qwen-image-layered: Towards inherent editability via layer decomposition. *arXiv preprint arXiv:2512.15603*, 2025.

[90] Shengming Yin, Zekai Zhang, Yixian Xu, Kaiyuan Gao, Zhendong Wang, Lihan Jiang, Ningyuan Tang, Tianhe Wu, Xiaoyue Chen, Yanran Zhang, et al. Qwen-image-layered 1.5: Unified image generation and editing with native transparency awareness. In *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, pages 54711–54723, 2026.

[91] Qifan Yu, Wei Chow, Zhongqi Yue, Kaihang Pan, Yang Wu, Xiaoyang Wan, Juncheng Li, Siliang Tang, Hanwang Zhang, and Yueting Zhuang. Anyedit: Mastering unified high-quality image editing for any idea. In *2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 26125–26135. IEEE, 2025.

[92] Hao Yu, Jiabo Zhan, Zile Wang, Jinglin Wang, Huaisong Zhang, Hongyu Li, Xinrui Chen, Yongxian Wei, and Chun Yuan. Omnialpha: A sequence-to-sequence framework for unified multi-task rgba generation. *arXiv preprint arXiv:2511.20211*, 2025.

[93] Z.ai. "glm-image", 2026. Accessed: 2026-05-14.

[94] Kai Zhang, Lingbo Mo, Wenhu Chen, Huan Sun, and Yu Su. Magicbrush: A manually annotated dataset for instruction-guided image editing. *Advances in neural information processing systems*, 36:31428–31449, 2023.

[95] Xinyang Zhang, Wentian Zhao, Xin Lu, and Jeff Chien. Text2layer: Layered image generation using latent diffusion model. *arXiv preprint arXiv:2307.09781*, 2023.

[96] Lvmin Zhang and Maneesh Agrawala. Transparent image layer diffusion using latent transparency. *arXiv preprint arXiv:2402.17113*, 2024.

[97] Bing Zhao, Chenfei Wu, Deqing Li, Hao Meng, Jiahao Li, Jie Zhang, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kuan Cao, et al. Qwen-image-2.0 technical report. *arXiv preprint arXiv:2605.10730*, 2026.

[98] Kaiwen Zheng, Huayu Chen, Haotian Ye, Haoxiang Wang, Qinsheng Zhang, Kai Jiang, Hang Su, Stefano Ermon, Jun Zhu, and Ming-Yu Liu. Diffusionnft: Online diffusion reinforcement with forward process. In *International Conference on Learning Representations*, volume 2026, pages 134129–134150, 2026.

[99] Bowen Zheng, Jintao Lin, Changheng Yi, Haoran Yang, Binxiao Huang, Chenyang Lei, Rui Liu, and Xihui Liu. Mdmr-bench: A multi-dimensional benchmark for multi-reference image generation. *arXiv preprint arXiv:2610.32459*, 2026.

[^1]: Corresponding author.
