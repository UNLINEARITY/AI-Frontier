---
id: google:photorealistic-text-to-image-diffusion-models-with-deep-language-understanding
title: Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding
source_url: https://arxiv.org/abs/2205.11487
source_sha256: 0c168c11ddb3757d82a8f45355118df679bbd254364cc3370dfb3034b396c53a
ocr_sha256: 09b34d398d58f215d30fca83edf47836bdccd982988b8ca50446622d08dcd41f
---

# Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding

Chitwan Saharia\*, William Chan\*, Saurabh Saxena†, Lala Li†, Jay Whang†, Emily Denton, Seyed Kamyar Seyed Ghasemipour, Burcu Karagol Ayan, S. Sara Mahdavi, Rapha Gontijo Lopes, Tim Salimans, Jonathan Ho†, David J Fleet†, Mohammad Norouzi\*

{sahariac,williamchan,mnorouzi}@google.com
{srbs,lala,jwhang,jonathanho,davidfleet}@google.com

Google Research, Brain Team
Toronto, Ontario, Canada

## Abstract

We present Imagen, a text-to-image diffusion model with an unprecedented degree of photorealism and a deep level of language understanding. Imagen builds on the power of large transformer language models in understanding text and hinges on the strength of diffusion models in high-fidelity image generation. Our key discovery is that generic large language models (e.g. T5), pretrained on text-only corpora, are surprisingly effective at encoding text for image synthesis: increasing the size of the language model in Imagen boosts both sample fidelity and image-text alignment much more than increasing the size of the image diffusion model. Imagen achieves a new state-of-the-art FID score of 7.27 on the COCO dataset, without ever training on COCO, and human raters find Imagen samples to be on par with the COCO data itself in image-text alignment. To assess text-to-image models in greater depth, we introduce DrawBench, a comprehensive and challenging benchmark for text-to-image models. With DrawBench, we compare Imagen with recent methods including VQ-GAN+CLIP, Latent Diffusion Models, GLIDE and DALL-E 2, and find that human raters prefer Imagen over other models in side-by-side comparisons, both in terms of sample quality and image-text alignment. See imagen.research.google for an overview of the results.

## 1 Introduction

Multimodal learning has come into prominence recently, with text-to-image synthesis $[53, 12, 57]$ and image-text contrastive learning $[49, 31, 74]$ at the forefront. These models have transformed the research community and captured widespread public attention with creative image generation $[22, 54]$ and editing applications $[21, 41, 34]$. To pursue this research direction further, we introduce Imagen, a text-to-image diffusion model that combines the power of transformer language models (LMs) $[15, 52]$ with high-fidelity diffusion models $[28, 29, 16, 41]$ to deliver an unprecedented degree of photorealism and a deep level of language understanding in text-to-image synthesis. In contrast to prior work that uses only image-text data for model training [e.g., 53, 41], the key finding behind Imagen is that text embeddings from large LMs $[52, 15]$, pretrained on text-only corpora, are remarkably effective for text-to-image synthesis. See Fig. 1 for select samples.

Imagen comprises a frozen T5-XXL [52] encoder to map input text into a sequence of embeddings and a 64×64 image diffusion model, followed by two super-resolution diffusion models for generating

![](images/1e1c94852af6274124ae7fd39f1468f71bdf65d5f4449d84e79521fde07cc0d8.webp)  
Sprouts in the shape of text ‘Imagen’ coming out of a fairytale book.

![](images/acd43c2f3891ddd93ffe6bdac36001001bc07f40dc699ac18bcf447a0f88aece.webp)  
A photo of a Shiba Inu dog with a backpack riding a bike. It is wearing sunglasses and a beach hat.

![](images/968eb73624b0ca310ec42fbf27da84cdcbd7cf02c6bffa74b841fead54fc3305.webp)  
A high contrast portrait of a very happy fuzzy panda dressed as a chef in a high end kitchen making dough. There is a painting of flowers on the wall behind him.

![](images/2507b25c40db82aa47d9978b1e1744d57e1f2a22a9d1c449b615c0658beb2c0a.webp)  
Teddy bears swimming at the Olympics 400m Butterfly event.

![](images/091b574835630d972695059140564c450177e57cbee17f74f8d4aa1d4aa72789.webp)  
A cute corgi lives in a house made out of sushi.

![](images/931a5611b11c8961e98f89e879b31784f1c57764a082bd8e4f69e0d8579f71f4.webp)  
A cute sloth holding a small treasure chest. A bright golden glow is coming from the chest.

![](images/a8081e656fe912b50458d65d325c9c2270373108f37df886d25f39f3f17931d6.webp)  
A brain riding a rocketship heading towards the moon.

![](images/d1e70b97eed0772586af44cf0bea8f750e50ed20a4e807adf7bbc8d97e77d25d.webp)  
A dragon fruit wearing karate belt in the snow.

![](images/dcfaf54086dab3c5986489f57ce67e3c1743f7da6d883e4da1b0dc755d923aac.webp)  
A strawberry mug filled with white sesame seeds. The mug is floating in a dark chocolate sea.  
Figure 1: Select $1024 \times 1024$ Imagen samples for various text inputs. We only include photorealistic images in this figure and leave artistic content to the Appendix, since generating photorealistic images is more challenging from a technical point of view. Figs. A.1 to A.3 show more samples.

256×256 and 1024×1024 images (see Fig. A.4). All diffusion models are conditioned on the text embedding sequence and use classifier-free guidance [27]. Imagen relies on new sampling techniques to allow usage of large guidance weights without sample quality degradation observed in prior work, resulting in images with higher fidelity and better image-text alignment than previously possible.

While conceptually simple and easy to train, Imagen yields surprisingly strong results. Imagen outperforms other methods on COCO $[36]$ with zero-shot FID-30K of 7.27, significantly outperforming prior work such as GLIDE $[41]$ (at 12.4) and the concurrent work of DALL-E 2 $[54]$ (at 10.4). Our zero-shot FID score is also better than state-of-the-art models trained on COCO, e.g., Make-A-Scene $[22]$ (at 7.6). Additionally, human raters indicate that generated samples from Imagen are on-par in image-text alignment to the reference images on COCO captions.

We introduce DrawBench, a new structured suite of text prompts for text-to-image evaluation. DrawBench enables deeper insights through a multi-dimensional evaluation of text-to-image models, with text prompts designed to probe different semantic properties of models. These include compositionality, cardinality, spatial relations, the ability to handle complex text prompts or prompts with rare words, and they include creative prompts that push the limits of models' ability to generate highly implausible scenes well beyond the scope of the training data. With DrawBench, extensive human evaluation shows that Imagen outperforms other recent methods $[57, 12, 54]$ by a significant margin. We further demonstrate some of the clear advantages of the use of large pre-trained language models $[52]$ over multi-modal embeddings such as CLIP $[49]$ as a text encoder for Imagen.

Key contributions of the paper include:

1. We discover that large frozen language models trained only on text data are surprisingly very effective text encoders for text-to-image generation, and that scaling the size of frozen text encoder improves sample quality significantly more than scaling the size of image diffusion model.

2. We introduce dynamic thresholding, a new diffusion sampling technique to leverage high guidance weights and generating more photorealistic and detailed images than previously possible.

3. We highlight several important diffusion architecture design choices and propose Efficient U-Net, a new architecture variant which is simpler, converges faster and is more memory efficient.

4. We achieve a new state-of-the-art COCO FID of 7.27. Human raters find Imagen to be on-par with the reference images in terms of image-text alignment.

5. We introduce DrawBench, a new comprehensive and challenging evaluation benchmark for the text-to-image task. On DrawBench human evaluation, we find Imagen to outperform all other work, including the concurrent work of DALL-E 2 [54].

## 2 Imagen

Imagen consists of a text encoder that maps text to a sequence of embeddings and a cascade of conditional diffusion models that map these embeddings to images of increasing resolutions (see Fig. A.4). In the following subsections, we describe each of these components in detail.

### 2.1 Pretrained text encoders

Text-to-image models need powerful semantic text encoders to capture the complexity and compositionality of arbitrary natural language text inputs. Text encoders trained on paired image-text data are standard in current text-to-image models; they can be trained from scratch $[41, 53]$ or pretrained on image-text data $[54]$ (e.g., CLIP $[49]$ ). The image-text training objectives suggest that these text encoders may encode visually semantic and meaningful representations especially relevant for the text-to-image generation task. Large language models can be another model of choice to encode text for text-to-image generation. Recent progress in large language models (e.g., BERT $[15]$, GPT $[47, 48, 7]$, T5 $[52]$ ) have led to leaps in textual understanding and generative capabilities. Language models are trained on text only corpus significantly larger than paired image-text data, thus being exposed to a very rich and wide distribution of text. These models are also generally much larger than text encoders in current image-text models $[49, 31, 80]$ (e.g. PaLM $[11]$ has 540B parameters, while CoCa $[80]$ has a $\approx$ 1B parameter text encoder).

It thus becomes natural to explore both families of text encoders for the text-to-image task. Imagen explores pretrained text encoders: BERT $[15]$, T5 $[51]$ and CLIP $[46]$. For simplicity, we freeze the weights of these text encoders. Freezing has several advantages such as offline computation of embeddings, resulting in negligible computation or memory footprint during training of the text-to-image model. In our work, we find that there is a clear conviction that scaling the text encoder size improves the quality of text-to-image generation. We also find that while T5-XXL and CLIP text encoders perform similarly on simple benchmarks such as MS-COCO, human evaluators prefer T5-XXL encoders over CLIP text encoders in both image-text alignment and image fidelity on DrawBench, a set of challenging and compositional prompts. We refer the reader to Section 4.4 for summary of our findings, and Appendix D.1 for detailed ablations.

### 2.2 Diffusion models and classifier-free guidance

Here we give a brief introduction to diffusion models; a precise description is in Appendix A. Diffusion models $[63, 28, 65]$ are a class of generative models that convert Gaussian noise into samples from a learned data distribution via an iterative denoising process. These models can be conditional, for example on class labels, text, or low-resolution images [e.g. 16, 29, 59, 58, 75, 41, 54]. A diffusion model $\hat{x}_{\theta}$ is trained on a denoising objective of the form

$$
\mathbb {E} _ {\mathbf {x}, \mathbf {c}, \epsilon , t} \big [ w _ {t} \| \hat {\mathbf {x}} _ {\theta} (\alpha_ {t} \mathbf {x} + \sigma_ {t} \epsilon , \mathbf {c}) - \mathbf {x} \| _ {2} ^ {2} \big ]\tag{1}
$$

where $(\mathbf{x},\mathbf{c})$ are data-conditioning pairs, $t\sim\mathcal{U}([0,1])$, $\epsilon\sim\mathcal{N}(\mathbf{0},\mathbf{I})$, and $\alpha_{t},\sigma_{t},w_{t}$ are functions of t that influence sample quality. Intuitively, $\hat{x}_{\theta}$ is trained to denoise $z_{t}:=\alpha_{t}x+\sigma_{t}\epsilon$ into x using a squared error loss, weighted to emphasize certain values of t. Sampling such as the ancestral sampler [28] and DDIM [64] start from pure noise $z_{1}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$ and iteratively generate points $z_{t_{1}},\ldots,z_{t_{T}}$, where $1=t_{1}>\cdots>t_{T}=0$, that gradually decrease in noise content. These points are functions of the x-predictions $\hat{\mathbf{x}}_{0}^{t}:=\hat{\mathbf{x}}_{\theta}(\mathbf{z}_{t},\mathbf{c})$.

Classifier guidance [16] is a technique to improve sample quality while reducing diversity in conditional diffusion models using gradients from a pretrained model $p(\mathbf{c}|\mathbf{z}_t)$ during sampling. Classifier-free guidance [27] is an alternative technique that avoids this pretrained model by instead jointly training a single diffusion model on conditional and unconditional objectives via randomly dropping c during training (e.g. with 10% probability). Sampling is performed using the adjusted x-prediction $(\mathbf{z}_t - \sigma \tilde{\epsilon}_{\theta}) / \alpha_t$, where

$$
\tilde {\epsilon} _ {\theta} (\mathbf {z} _ {t}, \mathbf {c}) = w \epsilon_ {\theta} (\mathbf {z} _ {t}, \mathbf {c}) + (1 - w) \epsilon_ {\theta} (\mathbf {z} _ {t}).\tag{2}
$$

Here, $\epsilon_{\theta}(\mathbf{z}_{t},\mathbf{c})$ and $\epsilon_{\theta}(\mathbf{z}_{t})$ are conditional and unconditional $\epsilon$ -predictions, given by $\epsilon_{\theta} := (\mathbf{z}_{t} - \alpha_{t}\hat{\mathbf{x}}_{\theta})/\sigma_{t}$, and w is the guidance weight. Setting w = 1 disables classifier-free guidance, while increasing w > 1 strengthens the effect of guidance. Imagen depends critically on classifier-free guidance for effective text conditioning.

### 2.3 Large guidance weight samplers

We corroborate the results of recent text-guided diffusion work $[16, 41, 54]$ and find that increasing the classifier-free guidance weight improves image-text alignment, but damages image fidelity producing highly saturated and unnatural images $[27]$. We find that this is due to a train-test mismatch arising from high guidance weights. At each sampling step t, the x-prediction $\hat{x}_{0}^{t}$ must be within the same bounds as training data x, i.e. within $[-1, 1]$, but we find empirically that high guidance weights cause x-predictions to exceed these bounds. This is a train-test mismatch, and since the diffusion model is iteratively applied on its own output throughout sampling, the sampling process produces unnatural images and sometimes even diverges. To counter this problem, we investigate static thresholding and dynamic thresholding. See Appendix Fig. A.31 for reference implementation of the techniques and Appendix Fig. A.9 for visualizations of their effects.

Static thresholding: We refer to elementwise clipping the x-prediction to $[-1, 1]$ as static thresholding. This method was in fact used but not emphasized in previous work [28], and to our knowledge its importance has not been investigated in the context of guided sampling. We discover that static thresholding is essential to sampling with large guidance weights and prevents generation of blank images. Nonetheless, static thresholding still results in over-saturated and less detailed images as the guidance weight further increases.

Dynamic thresholding: We introduce a new dynamic thresholding method: at each sampling step we set s to a certain percentile absolute pixel value in $\hat{x}_{0}^{t}$, and if s > 1, then we threshold $\hat{x}_{0}^{t}$ to the range $[-s, s]$ and then divide by s. Dynamic thresholding pushes saturated pixels (those near -1 and 1) inwards, thereby actively preventing pixels from saturation at each step. We find that dynamic thresholding results in significantly better photorealism as well as better image-text alignment, especially when using very large guidance weights.

### 2.4 Robust cascaded diffusion models

Imagen utilizes a pipeline of a base $64 \times 64$ model, and two text-conditional super-resolution diffusion models to upsample a $64 \times 64$ generated image into a $256 \times 256$ image, and then to $1024 \times 1024$ image. Cascaded diffusion models with noise conditioning augmentation [29] have been extremely effective in progressively generating high-fidelity images. Furthermore, making the super-resolution models aware of the amount of noise added, via noise level conditioning, significantly improves the sample quality and helps improving the robustness of the super-resolution models to handle artifacts generated by lower resolution models [29]. Imagen uses noise conditioning augmentation for both the super-resolution models. We find this to be a critical for generating high fidelity images.

Given a conditioning low-resolution image and augmentation level (a.k.a aug\_level) (e.g., strength of Gaussian noise or blur), we corrupt the low-resolution image with the augmentation (corresponding to aug\_level), and condition the diffusion model on aug\_level. During training, aug\_level is chosen randomly, while during inference, we sweep over its different values to find the best sample quality. In our case, we use Gaussian noise as a form of augmentation, and apply variance preserving Gaussian noise augmentation resembling the forward process used in diffusion models (Appendix A). The augmentation level is specified using aug\_level $\in [0,1]$. See Fig. A.32 for reference pseudocode.

### 2.5 Neural network architecture

Base model: We adapt the U-Net architecture from $[40]$ for our base $64 \times 64$ text-to-image diffusion model. The network is conditioned on text embeddings via a pooled embedding vector, added to the diffusion timestep embedding similar to the class embedding conditioning method used in $[16, 29]$. We further condition on the entire sequence of text embeddings by adding cross attention $[57]$ over the text embeddings at multiple resolutions. We study various methods of text conditioning in Appendix D.3.1. Furthermore, we found Layer Normalization $[2]$ for text embeddings in the attention and pooling layers to help considerably improve performance.

Super-resolution models: For $64 \times 64 \rightarrow 256 \times 256$ super-resolution, we use the U-Net model adapted from [40, 58]. We make several modifications to this U-Net model for improving memory efficiency, inference time and convergence speed (our variant is 2-3x faster in steps/second over the U-Net used in [40, 58]). We call this variant Efficient U-Net (See Appendix B.1 for more details and comparisons). Our $256 \times 256 \rightarrow 1024 \times 1024$ super-resolution model trains on $64 \times 64 \rightarrow 256 \times 256$ crops of the $1024 \times 1024$ image. To facilitate this, we remove the self-attention layers, however we keep the text cross-attention layers which we found to be critical. During inference, the model receives the full $256 \times 256$ low-resolution images as inputs, and returns upsampled $1024 \times 1024$ images as outputs. Note that we use text cross attention for both our super-resolution models.

## 3 Evaluating Text-to-Image Models

The COCO $[36]$ validation set is the standard benchmark for evaluating text-to-image models for both the supervised $[82, 22]$ and the zero-shot setting $[53, 41]$. The key automated performance metrics used are FID $[26]$ to measure image fidelity, and CLIP score $[25, 49]$ to measure image-text alignment. Consistent with previous works, we report zero-shot FID-30K, for which 30K prompts are drawn randomly from the validation set, and the model samples generated on these prompts are compared with reference images from the full validation set. Since guidance weight is an important ingredient to control image quality and text alignment, we report most of our ablation results using trade-off (or pareto) curves between CLIP and FID scores across a range of guidance weights.

Both FID and CLIP scores have limitations, for example FID is not fully aligned with perceptual quality $[42]$, and CLIP is ineffective at counting $[49]$. Due to these limitations, we use human evaluation to assess image quality and caption similarity, with ground truth reference caption-image pairs as a baseline. We use two experimental paradigms:

1. To probe image quality, the rater is asked to select between the model generation and reference image using the question: “Which image is more photorealistic (looks more real)?”. We report the percentage of times raters choose model generations over reference images (the preference rate).

2. To probe alignment, human raters are shown an image and a prompt and asked “Does the caption accurately describe the above image?”. They must respond with “yes”, “somewhat”, or “no”. These responses are scored as 100, 50, and 0, respectively. These ratings are obtained independently for model samples and reference images, and both are reported.

![](images/820baf68ffc7058076d58db9e766aaa2bc590d33c04f4ed0e6d31dc59631ebb6.webp)  
A brown bird and a blue bear.

![](images/70dbb623740106d520578cb1fb764c3b5cd4567ff0fc32a1917ce73651f018ca.webp)  
One cat and two dogs sitting on the grass.

![](images/8c74f4654e0c76ca617e268fc0fc5f18f6c52ddab1d43ea23ee824eef2745315.webp)  
A sign that says 'NeurIPS'.

![](images/14675734f40764d1e0087528fa2de23e3a35730b41ea709e43eeae184686d6eb.webp)  
A small blue book sitting on a large red book.

![](images/a9b75b040221b5754696304a7913fb2b407e6d453cbab4a82b1f423cd02a5492.webp)  
A blue coloured pizza.

![](images/d063161eb123aaa33adc16f0831813a2b2790f6d46579434a8560e32f7588999.webp)  
A wine glass on top of a dog.

![](images/f141310e7eb3e6c4b711d05e2a4fc792082ad4463e9615d3064ff1c81fa10a33.webp)  
A pear cut into seven pieces arranged in a ring.

![](images/121d76b40201f85e94f605314f6cc7b7cc6fd1203a19ecfc3a964b2de112a5e2.webp)  
A photo of a confused grizzly bear in calculus class.

![](images/566b8c8bb3c2d12758d43150ed619fc64a9e24421d5cddc6608af5f2f6869828.webp)  
A small vessel propelled on water by oars, sails, or an engine.

Figure 2: Non-cherry picked Imagen samples for different categories of prompts from DrawBench.

For both cases we use 200 randomly chosen image-caption pairs from the COCO validation set. Subjects were shown batches of 50 images. We also used interleaved “control” trials, and only include rater data from those who correctly answered at least 80% of the control questions. This netted 73 and 51 ratings per image for image quality and image-text alignment evaluations, respectively.

DrawBench: While COCO is a valuable benchmark, it is increasingly clear that it has a limited spectrum of prompts that do not readily provide insight into differences between models (e.g., see Sec. 4.2). Recent work by [10] proposed a new evaluation set called PaintSkills to systematically evaluate visual reasoning skills and social biases beyond COCO. With similar motivation, we introduce DrawBench, a comprehensive and challenging set of prompts that support the evaluation and comparison of text-to-image models. DrawBench contains 11 categories of prompts, testing different capabilities of models such as the ability to faithfully render different colors, numbers of objects, spatial relations, text in the scene, and unusual interactions between objects. Categories also include complex prompts, including long, intricate textual descriptions, rare words, and also misspelled prompts. We also include sets of prompts collected from DALL-E [53], Gary Marcus et al. [38] and Reddit. Across these 11 categories, DrawBench comprises 200 prompts in total, striking a good balance between the desire for a large, comprehensive dataset, and small enough that human evaluation remains feasible. (Appendix C provides a more detailed description of DrawBench. Fig. 2 shows example prompts from DrawBench with Imagen samples.)

We use DrawBench to directly compare different models. To this end, human raters are presented with two sets of images, one from Model A and one from Model B, each of which has 8 samples. Human raters are asked to compare Model A and Model B on sample fidelity and image-text alignment. They respond with one of three choices: Prefer Model A; Indifferent; or Prefer Model B.

## 4 Experiments

Section 4.1 describes training details, Sections 4.2 and 4.3 analyze results on MS-COCO and DrawBench, and Section 4.4 summarizes our ablation studies and key findings. For all experiments below, the images are fair random samples from Imagen with no post-processing or re-ranking.

### 4.1 Training details

Unless specified, we train a 2B parameter model for the $64 \times 64$ text-to-image synthesis, and 600M and 400M parameter models for $64 \times 64 \rightarrow 256 \times 256$ and $256 \times 256 \rightarrow 1024 \times 1024$ for super-resolution respectively. We use a batch size of 2048 and 2.5M training steps for all models. We use 256 TPU-v4 chips for our base $64 \times 64$ model, and 128 TPU-v4 chips for both super-resolution models. We do not find over-fitting to be an issue, and we believe further training might improve overall performance. We use Adafactor for our base $64 \times 64$ model, because initial comparisons with Adam suggested similar performance with much smaller memory footprint for Adafactor. For super-resolution models, we use Adam as we found Adafactor to hurt model quality in our initial ablations. For classifier-free guidance, we joint-train unconditionally via zeroing out the text embeddings with 10% probability for all three models. We train on a combination of internal datasets, with $\approx 460M$ image-text pairs, and the publicly available Laion dataset [61], with $\approx 400M$ image-text pairs. There are limitations in our training data, and we refer the reader to Section 6 for details. See Appendix F for more implementation details.

Table 1: MS-COCO 256 × 256 FID-30K. We use a guidance weight of 1.35 for our 64 × 64 model, and a guidance weight of 8.0 for our super-resolution model.

<table><tr><td>Model</td><td>FID-30K</td><td>Zero-shot FID-30K</td></tr><tr><td>AttnGAN [76]</td><td>35.49</td><td></td></tr><tr><td>DM-GAN [83]</td><td>32.64</td><td></td></tr><tr><td>DF-GAN [69]</td><td>21.42</td><td></td></tr><tr><td>DM-GAN + CL [78]</td><td>20.79</td><td></td></tr><tr><td>XMC-GAN [81]</td><td>9.33</td><td></td></tr><tr><td>LAFITE [82]</td><td>8.12</td><td></td></tr><tr><td>Make-A-Scene [22]</td><td>7.55</td><td></td></tr><tr><td>DALL-E [53]</td><td></td><td>17.89</td></tr><tr><td>LAFITE [82]</td><td></td><td>26.94</td></tr><tr><td>GLIDE [41]</td><td></td><td>12.24</td></tr><tr><td>DALL-E 2 [54]</td><td></td><td>10.39</td></tr><tr><td>Imagen (Our Work)</td><td></td><td>7.27</td></tr></table>

Table 2: COCO 256 × 256 human evaluation comparing model outputs and original images. For the bottom part (no people), we filter out prompts containing one of man, men, woman, women, person, people, child, adult, adults, boy, boys, girl, girls, guy, lady, ladies, someone, toddler, (sport) player, workers, spectators.

<table><tr><td>Model</td><td>Photorealism ↑</td><td>Alignment ↑</td></tr><tr><td>Original</td><td></td><td></td></tr><tr><td>Original</td><td>50.0%</td><td>91.9 ± 0.42</td></tr><tr><td>Imagen</td><td>39.5 ± 0.75%</td><td>91.4 ± 0.44</td></tr><tr><td>No people</td><td></td><td></td></tr><tr><td>Original</td><td>50.0%</td><td>92.2 ± 0.54</td></tr><tr><td>Imagen</td><td>43.9 ± 1.01%</td><td>92.1 ± 0.55</td></tr></table>

### 4.2 Results on COCO

We evaluate Imagen on the COCO validation set using FID score, similar to $[53, 41]$. Table 1 displays the results. Imagen achieves state of the art zero-shot FID on COCO at 7.27, outperforming the concurrent work of DALL-E 2 $[54]$ and even models trained on COCO. Table 2 reports the human evaluation to test image quality and alignment on the COCO validation set. We report results on the original COCO validation set, as well as a filtered version in which all reference data with people have been removed. For photorealism, Imagen achieves 39.2% preference rate indicating high image quality generation. On the set with no people, there is a boost in preference rate of Imagen to 43.6%, indicating Imagen's limited ability to generate photorealistic people. On caption similarity, Imagen's score is on-par with the original reference images, suggesting Imagen's ability to generate images that align well with COCO captions.

### 4.3 Results on DrawBench

Using DrawBench, we compare Imagen with DALL-E 2 (the public version) [54], GLIDE [41], Latent Diffusion [57], and CLIP-guided VQ-GAN [12]. Fig. 3 shows the human evaluation results for pairwise comparison of Imagen with each of the three models. We report the percentage of time raters prefer Model A, Model B, or are indifferent for both image fidelity and image-text alignment. We aggregate the scores across all the categories and raters. We find the human raters to exceedingly prefer Imagen over all others models in both image-text alignment and image fidelity. We refer the reader to Appendix E for a more detailed category wise comparison and qualitative comparison.

### 4.4 Analysis of Imagen

For a detailed analysis of Imagen see Appendix D. Key findings are discussed in Fig. 4 and below.

Scaling text encoder size is extremely effective. We observe that scaling the size of the text encoder leads to consistent improvement in both image-text alignment and image fidelity. Imagen trained with our largest text encoder, T5-XXL (4.6B parameters), yields the best results (Fig. 4a).

![](images/5c2247a4e1779e4438c67ee5fc531253067a1cef9beda360564a96ca55bd205f.webp)

![](images/a3a6c61d4cd610a6ec857ac0798bec0f6069224b13224c2776faa1fc190c318f.webp)

![](images/8a6db1f0c2b483927ec5a47cbc33207682fe8bbd63b653b4c6f15c52e9fa3d7c.webp)

![](images/b0fc6f5a71e288be8bb4366b4a9d0a4f16e34bfe105b4a6f154285032944eca3.webp)

Figure 3: Comparison between Imagen and DALL-E 2 [54], GLIDE [41], VQ-GAN+CLIP [12] and Latent Diffusion [57] on DrawBench: User preference rates (with 95% confidence intervals) for image-text alignment and image fidelity.  
![](images/93c8051c43443d685b4738199db23a7411303f473917ee7ab9776c89d18e0361.webp)  
(a) Impact of encoder size.

![](images/9500331aa671975905b46dc39a7b6f8fec7c1bd3d42b77c9a6591c3b115c873a.webp)  
(b) Impact of U-Net size.

![](images/adf616f750226312db2858c5f26e09f81957553b6225f72a93b046d4354c4e27.webp)  
(c) Impact of thresholding.  
Figure 4: Summary of some of the critical findings of Imagen with pareto curves sweeping over different guidance values. See Appendix D for more details.

Scaling text encoder size is more important than U-Net size. While scaling the size of the diffusion model U-Net improves sample quality, we found scaling the text encoder size to be significantly more impactful than the U-Net size (Fig. 4b).

Dynamic thresholding is critical. We show that dynamic thresholding results in samples with significantly better photorealism and alignment with text, over static or no thresholding, especially under the presence of large classifier-free guidance weights (Fig. 4c).

Human raters prefer T5-XXL over CLIP on DrawBench. The models trained with T5-XXL and CLIP text encoders perform similarly on the COCO validation set in terms of CLIP and FID scores. However, we find that human raters prefer T5-XXL over CLIP on DrawBench across all 11 categories.

Noise conditioning augmentation is critical. We show that training the super-resolution models with noise conditioning augmentation leads to better CLIP and FID scores. We also show that noise conditioning augmentation enables stronger text conditioning for the super-resolution model, resulting in improved CLIP and FID scores at higher guidance weights. Adding noise to the low-res image during inference along with the use of large guidance weights allows the super-resolution models to generate diverse upsampled outputs while removing artifacts from the low-res image.

Text conditioning method is critical. We observe that conditioning over the sequence of text embeddings with cross attention significantly outperforms simple mean or attention based pooling in both sample fidelity as well as image-text alignment.

Efficient U-Net is critical. Our Efficient U-Net implementation uses less memory, converges faster, and has better sample quality with faster inference.

## 5 Related Work

Diffusion models have seen wide success in image generation $[28, 40, 59, 16, 29, 58]$, outperforming GANs in fidelity and diversity, without training instability and mode collapse issues $[6, 16, 29]$. Autoregressive models $[37]$, GANs $[76, 81]$, VQ-VAE Transformer-based methods $[53, 22]$, and diffusion models have seen remarkable progress in text-to-image $[57, 41, 57]$, including the concurrent DALL-E 2 $[54]$, which uses a diffusion prior on CLIP text latents and cascaded diffusion models to generate high resolution $1024 \times 1024$ images; we believe Imagen is much simpler, as Imagen does not need to learn a latent prior, yet achieves better results in both MS-COCO FID and human evaluation on DrawBench. GLIDE [41] also uses cascaded diffusion models for text-to-image, but we use large pretrained frozen language models, which we found to be instrumental to both image fidelity and image-text alignment. XMC-GAN [81] also uses BERT as a text encoder, but we scale to much larger text encoders and demonstrate the effectiveness thereof. The use of cascaded models is also popular throughout the literature [14, 39] and has been used with success in diffusion models to generate high resolution images [16, 29].

## 6 Conclusions, Limitations and Societal Impact

Imagen showcases the effectiveness of frozen large pretrained language models as text encoders for the text-to-image generation using diffusion models. Our observation that scaling the size of these language models have significantly more impact than scaling the U-Net size on overall performance encourages future research directions on exploring even bigger language models as text encoders. Furthermore, through Imagen we re-emphasize the importance of classifier-free guidance, and we introduce dynamic thresholding, which allows usage of much higher guidance weights than seen in previous works. With these novel components, Imagen produces $1024 \times 1024$ samples with unprecedented photorealism and alignment with text.

Our primary aim with Imagen is to advance research on generative methods, using text-to-image synthesis as a test bed. While end-user applications of generative methods remain largely out of scope, we recognize the potential downstream applications of this research are varied and may impact society in complex ways. On the one hand, generative models have a great potential to complement, extend, and augment human creativity $[30]$. Text-to-image generation models, in particular, have the potential to extend image-editing capabilities and lead to the development of new tools for creative practitioners. On the other hand, generative methods can be leveraged for malicious purposes, including harassment and misinformation spread $[20]$, and raise many concerns regarding social and cultural exclusion and bias $[67, 62, 68]$. These considerations inform our decision to not to release code or a public demo. In future work we will explore a framework for responsible externalization that balances the value of external auditing with the risks of unrestricted open-access.

Another ethical challenge relates to the large scale data requirements of text-to-image models, which have led researchers to rely heavily on large, mostly uncurated, web-scraped datasets. While this approach has enabled rapid algorithmic advances in recent years, datasets of this nature have been critiqued and contested along various ethical dimensions. For example, public and academic discourse regarding appropriate use of public data has raised concerns regarding data subject awareness and consent $[24, 18, 60, 43]$. Dataset audits have revealed these datasets tend to reflect social stereotypes, oppressive viewpoints, and derogatory, or otherwise harmful, associations to marginalized identity groups $[44, 4]$. Training text-to-image models on this data risks reproducing these associations and causing significant representational harm that would disproportionately impact individuals and communities already experiencing marginalization, discrimination and exclusion within society. As such, there are a multitude of data challenges that must be addressed before text-to-image models like Imagen can be safely integrated into user-facing applications. While we do not directly address these challenges in this work, an awareness of the limitations of our training data guide our decision not to release Imagen for public use. We strongly caution against the use text-to-image generation methods for any user-facing tools without close care and attention to the contents of the training dataset.

Imagen's training data was drawn from several pre-existing datasets of image and English alt-text pairs. A subset of this data was filtered to remove noise and undesirable content, such as pornographic imagery and toxic language. However, a recent audit of one of our data sources, LAION-400M [61], uncovered a wide range of inappropriate content including pornographic imagery, racist slurs, and harmful social stereotypes [4]. This finding informs our assessment that Imagen is not suitable for public use at this time and also demonstrates the value of rigorous dataset audits and comprehensive dataset documentation (e.g. [23, 45]) in informing consequent decisions about the model's appropriate and safe use. Imagen also relies on text encoders trained on uncurated web-scale data, and thus inherits the social biases and limitations of large language models [5, 3, 50].

While we leave an in-depth empirical analysis of social and cultural biases encoded by Imagen to future work, our small scale internal assessments reveal several limitations that guide our decision not to release Imagen at this time. First, all generative models, including Imagen, Imagen, may run into danger of dropping modes of the data distribution, which may further compound the social consequence of dataset bias. Second, Imagen exhibits serious limitations when generating images depicting people. Our human evaluations found Imagen obtains significantly higher preference rates when evaluated on images that do not portray people, indicating a degradation in image fidelity. Finally, our preliminary assessment also suggests Imagen encodes several social biases and stereotypes, including an overall bias towards generating images of people with lighter skin tones and a tendency for images portraying different professions to align with Western gender stereotypes. Even when we focus generations away from people, our preliminary analysis indicates Imagen encodes a range of social and cultural biases when generating images of activities, events, and objects.

While there has been extensive work auditing image-to-text and image labeling models for forms of social bias (e.g. $[8, 9, 68]$ ), there has been comparatively less work on social bias evaluation methods for text-to-image models, with the recent exception of $[10]$. We believe this is a critical avenue for future research and we intend to explore benchmark evaluations for social and cultural bias in future work—for example, exploring whether it is possible to generalize the normalized pointwise mutual information metric $[1]$ to the measurement of biases in image generation models. There is also a great need to develop a conceptual vocabulary around potential harms of text-to-image models that could guide the development of evaluation metrics and inform responsible model release. We aim to address these challenges in future work.

## 7 Acknowledgements

We give thanks to Ben Poole for reviewing our manuscript, early discussions, and providing many helpful comments and suggestions throughout the project. Special thanks to Kathy Meier-Hellstern, Austin Tarango, and Sarah Laszlo for helping us incorporate important responsible AI practices around this project. We appreciate valuable feedback and support from Elizabeth Adkison, Zoubin Ghahramani, Jeff Dean, Yonghui Wu, and Eli Collins. We are grateful to Tom Small for designing the Imagen watermark. We thank Jason Baldridge, Han Zhang, and Kevin Murphy for initial discussions and feedback. We acknowledge hard work and support from Fred Alcober, Hibaq Ali, Marian Croak, Aaron Donsbach, Tulsee Doshi, Toju Duke, Douglas Eck, Jason Freidenfelds, Brian Gabriel, Molly FitzMorris, David Ha, Philip Parham, Laura Pearce, Evan Rapoport, Lauren Skelly, Johnny Soraker, Negar Rostamzadeh, Vijay Vasudevan, Tris Warkentin, Jeremy Weinstein, and Hugh Williams for giving us advice along the project and assisting us with the publication process. We thank Victor Gomes and Erica Moreira for their consistent and critical help with TPU resource allocation. We also give thanks to Shekoofeh Azizi, Harris Chan, Chris A. Lee, and Nick Ma for volunteering a considerable amount of their time for testing out DrawBench. We thank Aditya Ramesh, Prafulla Dhariwal, and Alex Nichol for allowing us to use DALL-E 2 samples and providing us with GLIDE samples. We are thankful to Matthew Johnson and Roy Frostig for starting the JAX project and to the whole JAX team for building such a fantastic system for high-performance machine learning research. Special thanks to Durk Kingma, Jascha Sohl-Dickstein, Lucas Theis and the Toronto Brain team for helpful discussions and spending time Imagening!

## References

[1] Osman Aka, Ken Burke, Alex Bauerle, Christina Greer, and Margaret Mitchell. Measuring Model Biases in the Absence of Ground Truth. In Proceedings of the 2021 AAAI/ACM Conference on AI, Ethics, and Society, 2021.

[2] Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E Hinton. Layer normalization. arXiv preprint arXiv:1607.06450, 2016.

[3] Emily M. Bender, Timnit Gebru, Angelina McMillan-Major, and Shmargaret Shmitchell. On the dangers of stochastic parrots: Can language models be too big? 🚙. In Proceedings of FAccT 2021, 2021.

[4] Abeba Birhane, Vinay Uday Prabhu, and Emmanuel Kahembwe. Multimodal datasets: misogyny, pornography, and malignant stereotypes. In arXiv:2110.01963, 2021.

[5] Shikha Bordia and Samuel R. Bowman. Identifying and Reducing Gender Bias in Word-Level Language Models. In NAACL, 2017.

[6] Andrew Brock, Jeff Donahue, and Karen Simonyan. Large scale gan training for high fidelity natural image synthesis. arXiv preprint arXiv:1809.11096, 2018.

[7] Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario Amodei. Language Models are Few-Shot Learners. In NeurIPS, 2020.

[8] Joy Buolamwini and Timnit Gebru. Gender shades: Intersectional accuracy disparities in commercial gender classification. In Conference on Fairness, Accountability and Transparency, FAT 2018, 23-24 February 2018, New York, NY, USA, Proceedings of Machine Learning Research. PMLR, 2018.

[9] Kaylee Burns, Lisa Hendricks, Trevor Darrell, and Anna Rohrbach. Women also snowboard: Overcoming bias in captioning models. In European Conference on Computer Vision (ECCV), 2018.

[10] Jaemin Cho, Abhay Zala, and Mohit Bansal. Dall-eval: Probing the reasoning skills and social biases of text-to-image generative transformers. arxiv:2202.04053, 2022.

[11] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, Parker Schuh, Kensen Shi, Sasha Tsvyashchenko, Joshua Maynez, Abhishek Rao, Parker Barnes, Yi Tay, Noam Shazeer, Vinodkumar Prabhakaran, Emily Reif, Nan Du, Ben Hutchinson, Reiner Pope, James Bradbury, Jacob Austin, Michael Isard, Guy Gur-Ari, Pengcheng Yin, Toju Duke, Anselm Levskaya, Sanjay Ghemawat, Sunipa Dev, Henryk Michalewski, Xavier Garcia, Vedant Misra, Kevin Robinson, Liam Fedus, Denny Zhou, Daphne Ippolito, David Luan, Hyeontaek Lim, Barret Zoph, Alexander Spiridonov, Ryan Sepassi, David Dohan, Shivani Agrawal, Mark Omernick, Andrew M. Dai, Thanumalayan Sankaranarayana Pillai, Marie Pellat, Aitor Lewkowycz, Erica Moreira, Rewon Child, Oleksandr Polozov, Katherine Lee, Zongwei Zhou, Xuezhi Wang, Brennan Saeta, Mark Diaz, Orhan Firat, Michele Catasta, Jason Wei, Kathy Meier-Hellstern, Douglas Eck, Jeff Dean, Slav Petrov, and Noah Fiedel. PaLM: Scaling Language Modeling with Pathways. In arXiv:2001.08361, 2022.

[12] Katherine Crowson, Stella Biderman, Daniel Kornis, Dashiell Stander, Eric Hallahan, Louis Castricato, and Edward Raff. Vqgan-clip: Open domain image generation and editing with natural language guidance. arXiv preprint arXiv:2204.08583, 2022.

[13] Valentin De Bortoli, James Thornton, Jeremy Heng, and Arnaud Doucet. Diffusion schrödinger bridge with applications to score-based generative modeling. Advances in Neural Information Processing Systems, 34, 2021.

[14] Emily Denton, Soumith Chintala, Arthur Szlam, and Rob Fergus. Deep Generative Image Models using a Laplacian Pyramid of Adversarial Networks. In NIPS, 2015.

[15] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In NAACL, 2019.

[16] Prafulla Dhariwal and Alex Nichol. Diffusion models beat gans on image synthesis. In NeurIPS, 2022.

[17] Ming Ding, Zhuoyi Yang, Wenyi Hong, Wendi Zheng, Chang Zhou, Da Yin, Junyang Lin, Xu Zou, Zhou Shao, Hongxia Yang, et al. Cogview: Mastering text-to-image generation via transformers. Advances in Neural Information Processing Systems, 34, 2021.

[18] Dulhanty, Chris. Issues in Computer Vision Data Collection: Bias, Consent, and Label Taxonomy. In UWSpace, 2020.

[19] Patrick Esser, Robin Rombach, and Bjorn Ommer. Taming transformers for high-resolution image synthesis. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 12873–12883, 2021.

[20] Mary Anne Franks and Ari Ezra Waldman. Sex, lies and videotape: deep fakes and free speech delusions. Maryland Law Review, 78(4):892–898, 2019.

[21] Tsu-Jui Fu, Xin Eric Wang, and William Yang Wang. Language-Driven Image Style Transfer. arXiv preprint arXiv:2106.00178, 2021.

[22] Oran Gafni, Adam Polyak, Oron Ashual, Shelly Sheynin, Devi Parikh, and Yaniv Taigman. Make-a-scene: Scene-based text-to-image generation with human priors. arXiv preprint arXiv:2203.13131, 2022.

[23] Timnit Gebru, Jamie Morgenstern, Briana Vecchione, Jennifer Wortman Vaughan, Hanna Wallach, Hal Daumé III, and Kate Crawford. Datasheets for Datasets. arXiv:1803.09010 [cs], March 2020.

[24] Adam Harvey and Jules LaPlace. MegaPixels: Origins and endpoints of biometric datasets "In the Wild". https://megapixels.cc, 2019.

[25] Jack Hessel, Ari Holtzman, Maxwell Forbes, Ronan Le Bras, and Yejin Choi. Clipscore: A reference-free evaluation metric for image captioning. arXiv preprint arXiv:2104.08718, 2021.

[26] Martin Heusel, Hubert Ramsauer, Thomas Unterthiner, Bernhard Nessler, and Sepp Hochreiter. Gans trained by a two time-scale update rule converge to a local nash equilibrium. arXiv preprint arXiv:1706.08500, 2017.

[27] Jonathan Ho and Tim Salimans. Classifier-free diffusion guidance. In NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications, 2021.

[28] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising Diffusion Probabilistic Models. NeurIPS, 2020.

[29] Jonathan Ho, Chitwan Saharia, William Chan, David J Fleet, Mohammad Norouzi, and Tim Salimans. Cascaded diffusion models for high fidelity image generation. JMLR, 2022.

[30] Rowan T. Hughes, Liming Zhu, and Tomasz Bednarz. Generative adversarial networks-enabled human-artificial intelligence collaborative applications for creative and design industries: A systematic review of current approaches and trends. Frontiers in artificial intelligence, 4, 2021.

[31] Chao Jia, Yinfei Yang, Ye Xia, Yi-Ting Chen, Zarana Parekh, Hieu Pham, Quoc Le, Yun-Hsuan Sung, Zhen Li, and Tom Duerig. Scaling up visual and vision-language representation learning with noisy text supervision. In International Conference on Machine Learning, pages 4904–4916. PMLR, 2021.

[32] Zahra Kadkhodaie and Eero P Simoncelli. Solving linear inverse problems using the prior implicit in a denoiser. arXiv preprint arXiv:2007.13640, 2020.

[33] Zahra Kadkhodaie and Eero P Simoncelli. Stochastic solutions for linear inverse problems using the prior implicit in a denoiser. Advances in Neural Information Processing Systems, 34, 2021.

[34] Gwanghyun Kim and Jong Chul Ye. Diffusionclip: Text-guided image manipulation using diffusion models. arXiv preprint arXiv:2110.02711, 2021.

[35] Diederik P Kingma, Tim Salimans, Ben Poole, and Jonathan Ho. Variational diffusion models. arXiv preprint arXiv:2107.00630, 2021.

[36] Tsung-Yi Lin, Michael Maire, Serge Belongie, Lubomir Bourdev, Ross Girshick, James Hays, Pietro Perona, Deva Ramanan, Lawrence Zitnick, and Piotr Dollár. Microsoft COCO: Common Objects in Context. In ECCV, 2014.

[37] Elman Mansimov, Emilio Parisotto, Jimmy Lei Ba, and Ruslan Salakhutdinov. Generating Images from Captions with Attention. In ICLR, 2016.

[38] Gary Marcus, Ernest Davis, and Scott Aaronson. A very preliminary analysis of DALL-E 2. In arXiv:2204.13807, 2022.

[39] Jacob Menick and Nal Kalchbrenner. Generating High Fidelity Images with Subscale Pixel Networks and Multidimensional Upscaling. In ICLR, 2019.

[40] Alex Nichol and Prafulla Dhariwal. Improved denoising diffusion probabilistic models. arXiv preprint arXiv:2102.09672, 2021.

[41] Alex Nichol, Prafulla Dhariwal, Aditya Ramesh, Pranav Shyam, Bob McGrew Pamela Mishkin, Ilya Sutskever, and Mark Chen. GLIDE: Towards Photorealistic Image Generation and Editing with Text-Guided Diffusion Models. In arXiv:2112.10741, 2021.

[42] Gaurav Parmar, Richard Zhang, and Jun-Yan Zhu. On Aliased Resizing and Surprising Subtleties in GAN Evaluation. In CVPR, 2022.

[43] Amandalynne Paullada, Inioluwa Deborah Raji, Emily M. Bender, Emily Denton, and Alex Hanna. Data and its (dis)contents: A survey of dataset development and use in machine learning research. Patterns, 2(11):100336, 2021.

[44] Vinay Uday Prabhu and Abeba Birhane. Large image datasets: A pyrrhic win for computer vision? arXiv:2006.16923, 2020.

[45] Mahima Pushkarna, Andrew Zaldivar, and Oddur Kjartansson. Data cards: Purposeful and transparent dataset documentation for responsible ai. In Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency, 2022.

[46] Alec Radford, Rafal Jozefowicz, and Ilya Sutskever. Learning to Generate Reviews and Discovering Sentiment. In arXiv:1704.01444, 2017.

[47] Alec Radford, Karthik Narasimhan, Tim Salimans, and Ilya Sutskever. Improving Language Understanding by Generative Pre-Training. In preprint, 2018.

[48] Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, and Ilya Sutskever. Language Models are Unsupervised Multitask Learners. In preprint, 2019.

[49] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning Transferable Visual Models From Natural Language Supervision. In ICML, 2021.

[50] Jack Rae, Sebastian Borgeaud, Trevor Cai, Katie Millican, Jordan Hoffmann, Francis Song, John Aslanides, Sarah Henderson, Roman Ring, Susannah Young, Eliza Rutherford, Tom Hennigan, Jacob Menick, Albin Cassirer, Richard Powell, George Driessche, Lisa Hendricks, Maribeth Rauh, Po-Sen Huang, and Geoffrey Irving. Scaling language models: Methods, analysis & insights from training gopher. arXiv:2112.11446, 2021.

[51] Colin Raffel, Minh-Thang Luong, Peter J. Liu, Ron J. Weiss, and Douglas Eck. Online and Linear-Time Attention by Enforcing Monotonic Alignments. In ICML, 2017.

[52] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. JMLR, 21(140), 2020.

[53] Aditya Ramesh, Mikhail Pavlov, Gabriel Goh, Scott Gray, Chelsea Voss, Alec Radford, Mark Chen, and Ilya Sutskever. Zero-Shot Text-to-Image Generation. In ICML, 2021.

[54] Aditya Ramesh, Prafulla Dhariwal, Alex Nichol, Casey Chu, and Mark Chen. Hierarchical Text-Conditional Image Generation with CLIP Latents. In arXiv, 2022.

[55] Ali Razavi, Aaron van den Oord, and Oriol Vinyals. Generating diverse high-fidelity images with vq-vae-2. arXiv preprint arXiv:1906.00446, 2019.

[56] Scott Reed, Zeynep Akata, Xinchen Yan, Lajanugen Logeswaran, Bernt Schiele, and Honglak Lee. Generative adversarial text to image synthesis. In International conference on machine learning, pages 1060–1069. PMLR, 2016.

[57] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-Resolution Image Synthesis with Latent Diffusion Models. In CVPR, 2022.

[58] Chitwan Saharia, William Chan, Huiwen Chang, Chris A. Lee, Jonathan Ho, Tim Salimans, David J. Fleet, and Mohammad Norouzi. Palette: Image-to-Image Diffusion Models. In arXiv:2111.05826, 2021.

[59] Chitwan Saharia, Jonathan Ho, William Chan, Tim Salimans, David J Fleet, and Mohammad Norouzi. Image super-resolution via iterative refinement. arXiv preprint arXiv:2104.07636, 2021.

[60] Morgan Klaus Scheuerman, Emily L. Denton, and A. Hanna. Do datasets have politics? disciplinary values in computer vision dataset development. Proceedings of the ACM on Human-Computer Interaction, 5:1 - 37, 2021.

[61] Christoph Schuhmann, Richard Vencu, Romain Beaumont, Robert Kaczmarczyk, Clayton Mullis, Aarush Katta, Theo Coombes, Jenia Jitsev, and Aran Komatsuzaki. Laion-400m: Open dataset of clip-filtered 400 million image-text pairs. arXiv preprint arXiv:2111.02114, 2021.

[62] Lucas Sequeira, Bruno Moreschi, Amanda Jurno, and Vinicius Arruda dos Santos. Which faces can AI generate? Normativity, whiteness and lack of diversity in This Person Does Not Exist. In CVPR Workshop Beyond Fairness: Towards a Just, Equitable, and Accountable Computer Vision, 2021.

[63] Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan, and Surya Ganguli. Deep unsupervised learning using nonequilibrium thermodynamics. In International Conference on Machine Learning, pages 2256–2265. PMLR, 2015.

[64] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. arXiv preprint arXiv:2010.02502, 2020.

[65] Yang Song and Stefano Ermon. Generative Modeling by Estimating Gradients of the Data Distribution. NeurIPS, 2019.

[66] Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole. Score-based generative modeling through stochastic differential equations. In ICLR, 2021.

[67] Ramya Srinivasan and Kanji Uchino. Biases in generative art: A causal look from the lens of art history. In Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency, page 41–51, 2021.

[68] Ryan Steed and Aylin Caliskan. Image representations learned with unsupervised pre-training contain human-like biases. In Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency, FAccT '21, page 701–713. Association for Computing Machinery, 2021.

[69] Ming Tao, Hao Tang, Songsong Wu, Nicu Sebe, Xiao-Yuan Jing, Fei Wu, and Bingkun Bao. Df-gan: Deep fusion generative adversarial networks for text-to-image synthesis. arXiv preprint arXiv:2008.05865, 2020.

[70] Belinda Tzen and Maxim Raginsky. Neural Stochastic Differential Equations: Deep Latent Gaussian Models in the Diffusion Limit. In arXiv:1905.09883, 2019.

[71] Aaron Van Den Oord, Oriol Vinyals, et al. Neural discrete representation learning. Advances in neural information processing systems, 30, 2017.

[72] Pascal Vincent. A connection between score matching and denoising autoencoders. Neural Computation, 23(7):1661–1674, 2011.

[73] Ting-Chun Wang, Ming-Yu Liu, Jun-Yan Zhu, Andrew Tao, Jan Kautz, and Bryan Catanzaro. High-resolution image synthesis and semantic manipulation with conditional gans. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 8798–8807, 2018.

[74] Jason Weston, Samy Bengio, and Nicolas Usunier. Wsabie: Scaling up to large vocabulary image annotation. In Twenty-Second International Joint Conference on Artificial Intelligence, 2011.

[75] Jay Whang, Mauricio Delbracio, Hossein Talebi, Chitwan Saharia, Alexandros G Dimakis, and Peyman Milanfar. Deblurring via stochastic refinement. arXiv preprint arXiv:2112.02475, 2021.

[76] Tao Xu, Pengchuan Zhang, Qiuyuan Huang, Han Zhang, Zhe Gan, Xiaolei Huang, and Xiaodong He. AttnGAN: Fine-Grained Text to Image Generation with Attentional Generative Adversarial Networks. In CVPR, 2018.

[77] Tao Xu, Pengchuan Zhang, Qiuyuan Huang, Han Zhang, Zhe Gan, Xiaolei Huang, and Xiaodong He. Attngan: Fine-grained text to image generation with attentional generative adversarial networks. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 1316–1324, 2018.

[78] Hui Ye, Xiulong Yang, Martin Takac, Rajshekhar Sunderraman, and Shihao Ji. Improving text-to-image synthesis using contrastive learning. arXiv preprint arXiv:2107.02423, 2021.

[79] Jiahui Yu, Xin Li, Jing Yu Koh, Han Zhang, Ruoming Pang, James Qin, Alexander Ku, Yuanzhong Xu, Jason Baldridge, and Yonghui Wu. Vector-quantized image modeling with improved vqgan. arXiv preprint arXiv:2110.04627, 2021.

[80] Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. Coca: Contrastive captioners are image-text foundation models. arXiv preprint arXiv:2205.01917, 2022.

[81] Han Zhang, Jing Yu Koh, Jason Baldridge, Honglak Lee, and Yinfei Yang. Cross-Modal Contrastive Learning for Text-to-Image Generation. In CVPR, 2021.

[82] Yufan Zhou, Ruiyi Zhang, Changyou Chen, Chunyuan Li, Chris Tensmeyer, Tong Yu, Jiuxiang Gu, Jinhui Xu, and Tong Sun. Lafite: Towards language-free training for text-to-image generation. arXiv preprint arXiv:2111.13792, 2021.

[83] Minfeng Zhu, Pingbo Pan, Wei Chen, and Yi Yang. Dm-gan: Dynamic memory generative adversarial networks for text-to-image synthesis. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 5802–5810, 2019.

[84] Yukun Zhu, Ryan Kiros, Rich Zemel, Ruslan Salakhutdinov, Raquel Urtasun, Antonio Torralba, and Sanja Fidler. Aligning books and movies: Towards story-like visual explanations by watching movies and reading books. In ICCV, 2015.

![](images/59700801eb8893ffaa1c7a3dd358a79994756a83fedbf17b376f70b2488bd735.webp)  
A chromeplated cat sculpture placed on a Persian rug.

![](images/c0461eeba736326430456521efa9079848890cc5a453bf92b48840595b10102d.webp)  
Android Mascot made from bamboo.

![](images/77b0df05a1ffd4d6e6c26c5baf0133a7c40a5482d5c2f83a2bb48b2fcc6f797a.webp)  
Intricate origami of a fox and a unicorn in a snowy forest.

![](images/d77348b409821074096891b61ef9421f24f7132e0c6c0d1ab981b9ab8d56840f.webp)

![](images/8be2e51abdb8a15f133b657a391753d77232e1fc36cca85894c1ee34c4b181c1.webp)

![](images/d880c1f0e140bb1cae3f5108e40f3b75b245434ba4bb65618a735407f3de9476.webp)  
A transparent sculpture of a duck made out of glass. A raccoon wearing cowboy hat and black leather jacket is behind the backyard window. Rain droplets on the window. A bucket bag made of blue suede. The bag is decorated with intricate golden paisley patterns. The handle of the bag is made of rubies and pearls.

![](images/9739e80c7b0d46e14bc6cc985455b9a2aa7c966fc5b30e3dac6840f36bfbe8af.webp)

![](images/84bd23df8d1f343a544ba33b55d4859ccf3eb5db6dcfd5e45d2f952744d2dfcc.webp)

![](images/983f31f8a3bbf3d14e3a783ce46972940f192841d3e9ba496f1b9cde46f161c5.webp)  
Three spheres made of glass falling into ocean. Water is splashing. Sun is setting.
Vines in the shape of text 'Imagen' with flowers and butterflies bursting out of an old TV.
A strawberry splashing in the coffee in a mug under the starry sky.  
Figure A.1: Select $1024 \times 1024$ Imagen samples for various text inputs.

![](images/573766c1052ea86fc043620a079163137e93402f071e089e1af5c63a7939743a.webp)

![](images/856361ba4940e04de7bf1055a5bf1371c96f00f8d85e30aeeee1d0cbdd193e17.webp)

![](images/1f0ec62a23acda62e4dcaca0da2a685bc96d71a1dc27d83f37a845ef6420c59b.webp)  
A wall in a royal castle. There are two paintings on A group of teddy bears in suit in a corporate office A chrome-plated duck with a golden beak arguing the wall. The one on the left a detailed oil painting of celebrating the birthday of their friend. There is a with an angry turtle in a forest. the royal raccoon king. The one on the right a detailed pizza cake on the desk. oil painting of the royal raccoon queen.

![](images/6e12a916582e7f3cfb357a161daead684c3cee9da09680ad16bc43e140b938ac.webp)

![](images/f5b6c2e9f5a84b7776048f1b0c3253973a50c3414045587792bd2b0705f097a6.webp)

![](images/27325d764f8a1ad49b0a36c8a7bd1d31d9082415789f319d7fed651839fb9523.webp)

A family of three houses in a meadow. The Dad house A cloud in the shape of two bunnies playing with a Pomeranian is sitting on the Kings throne wearing a large blue house. The Mom house is a large pink ball. The ball is made of clouds too. a crown. Two tiger soldiers are standing next to the house. The Child house is a small wooden shed.  
![](images/9c255d5e2b30316a130e7198e484ea3aeacab09de1703e6913a7853ccac056ec.webp)

![](images/10438563c5e8ce04a67281935d54d09ba00acc5954bddc0e022c8b44498453b6.webp)

![](images/2d3f4a1d0f60979b9c4c7205581ac36535e934c2c1aed7739ec59cdd754cb703.webp)  
An angry duck doing heavy weightlifting at the gym. A dslr picture of colorful graffiti showing a hamster with a moustache. A photo of a person with the head of a cow, wearing a tuxedo and black bowtie. Beach wallpaper in the background.  
Figure A.2: Select 1024 × 1024 Imagen samples for various text inputs.

A photo of a corgi dog wearing a wizard hat playing guitar on the top of a mountain.  
![](images/ca65a91dbf84eaea190d294c058afd421e0a0f1c2cd817eb10a0e4d02925f075.webp)  
A relaxed garlic with a blindfold reading a newspaper while floating in a pool of tomato soup.

![](images/bd72e0f1fabd37b936fc3c24c3d36c7a45d669677f28ba76dd10ebb7d6787756.webp)

![](images/9ad3850e64c03430ad6dc83a7822d2462404ed676dc55cf5cfa17e11e93d286f.webp)  
A single beam of light enter the room from the ceiling. The beam of light is illuminating an easel. On the easel there is a Rembrandt painting of a raccoon.

![](images/fc0bcc1ac1c7c5855d03ace60268ddd8e2c28b85fc56f02103a20c28e5a6fc64.webp)

![](images/3090fd24611b522f0e8195203390323ebfece87484bab338b216a81b1fd29f12.webp)

![](images/9a368a4ca735c54a1dae13e3a78c41519189c2041cb36ffbda2952facb979100.webp)  
A squirrel is inside a giant bright shiny crystal ball in A bald eagle made of chocolate powder, mango, and on the surface of blue ocean. There are few clouds in whipped cream.
A marble statue of a Koala DJ in front of a marble statue of a turntable. The Koala has wearing large marble headphones.
the sky.

![](images/932c37da539c74c589e19be4359d3c857aea927ecf37fab00a5a5fced78c27d7.webp)  
The Toronto skyline with Google brain logo written in fireworks.

![](images/b0a2fb81959083e51d3377b3537b0aac790dfbc88fb92a1409c506cfd56b601b.webp)

![](images/1e8d5d9dc03f3a7315089e8d30fc8822c06f24ddd589fd1dfbf4f9405375609a.webp)  
An art gallery displaying Monet paintings. The art gallery is flooded. Robots are going around the art gallery using paddle boards.  
Figure A.3: Select $1024 \times 1024$ Imagen samples for various text inputs.

![](images/ee50e94c31c59fd4a6b787c1098b970a2ed0e479efc67555e59b079314f77d2c.webp)

![](images/1c4d2a4f7c04b90f36cb9347cd2bf48781b4dd5b5f7f8e55142b8e7ba77f99a0.webp)  
Figure A.4: Visualization of Imagen. Imagen uses a frozen text encoder to encode the input text into text embeddings. A conditional diffusion model maps the text embedding into a $64 \times 64$ image. Imagen further utilizes text-conditional super-resolution diffusion models to upsample the image, first $64 \times 64 \rightarrow 256 \times 256$, and then $256 \times 256 \rightarrow 1024 \times 1024$.

## A Background

Diffusion models are latent variable models with latents $\mathbf{z} = \{\mathbf{z}_t\mid t\in [0,1]\}$ that obey a forward process $q(\mathbf{z}|\mathbf{x})$ starting at data $\mathbf{x}\sim p(\mathbf{x})$. This forward process is a Gaussian process that satisfies the Markovian structure:

$$
q (\mathbf {z} _ {t} | \mathbf {x}) = \mathcal {N} (\mathbf {z} _ {t}; \alpha_ {t} \mathbf {x}, \sigma_ {t} ^ {2} \mathbf {I}), q (\mathbf {z} _ {t} | \mathbf {z} _ {s}) = \mathcal {N} (\mathbf {z} _ {t}; (\alpha_ {t} / \alpha_ {s}) \mathbf {z} _ {s}, \sigma_ {t | s} ^ {2} \mathbf {I})\tag{3}
$$

where $0 \leq s < t \leq 1$, $\sigma_{t|s}^{2} = (1 - e^{\lambda_{t} - \lambda_{s}})\sigma_{t}^{2}$, and $\alpha_{t}, \sigma_{t}$ specify a differentiable noise schedule whose log signal-to-noise-ratio, i.e., $\lambda_{t} = \log[\alpha_{t}^{2}/\sigma_{t}^{2}]$, decreases with t until $q(\mathbf{z}_{1}) \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$. For generation, the diffusion model is learned to reverse this forward process.

Learning to reverse the forward process can be reduced to learning to denoise $\mathbf{z}_{t} \sim q(\mathbf{z}_{t}|\mathbf{x})$ into an estimate $\hat{\mathbf{x}}_{\theta}(\mathbf{z}_{t}, \lambda_{t}, \mathbf{c}) \approx \mathbf{x}$ for all t, where c is an optional conditioning signal (such as text embeddings or a low resolution image) drawn from the dataset jointly with x. This is accomplished training $\hat{x}_{\theta}$ using a weighted squared error loss

$$
\mathbb {E} _ {\boldsymbol {\epsilon}, t} \big [ w (\lambda_ {t}) \| \hat {\mathbf {x}} _ {\theta} (\mathbf {z} _ {t}, \lambda_ {t}, \mathbf {c}) - \mathbf {x} \| _ {2} ^ {2} \big ]\tag{4}
$$

where $t \sim \mathcal{U}([0,1])$, $\epsilon \sim \mathcal{N}(\mathbf{0},\mathbf{I})$, and $z_{t} = \alpha_{t}x + \sigma_{t}\epsilon$. This reduction of generation to denoising is justified as optimizing a weighted variational lower bound on the data log likelihood under the diffusion model, or as a form of denoising score matching [72, 65, 28, 35]. We use the $\epsilon$ -prediction parameterization, defined as $\hat{\mathbf{x}}_{\theta}(\mathbf{z}_{t},\lambda_{t},\mathbf{c}) = (\mathbf{z}_{t} - \sigma_{t}\epsilon_{\theta}(\mathbf{z}_{t},\lambda_{t},\mathbf{c}))/\alpha_{t}$, and we impose a squared error loss on $\epsilon_{\theta}$ in $\epsilon$ space with t sampled according to a cosine schedule [40]. This corresponds to a particular weighting $w(\lambda_{t})$ and leads to a scaled score estimate $\epsilon_{\theta}(\mathbf{z}_{t},\lambda_{t},\mathbf{c}) \approx -\sigma_{t}\nabla_{\mathbf{z}_{t}} \log p(\mathbf{z}_{t}|\mathbf{c})$, where $p(\mathbf{z}_{t}|\mathbf{c})$ is the true density of $z_{t}$ given c under the forward process starting at $x \sim p(x)$ [28, 35, 66]. Related model designs include the work of [70, 32, 33].

To sample from the diffusion model, we start at $\mathbf{z}_1\sim \mathcal{N}(\mathbf{0},\mathbf{I})$ and use the discrete time ancestral sampler [28] and DDIM [64] for certain models. DDIM follows the deterministic update rule

$$
\mathbf {z} _ {s} = \alpha_ {s} \hat {\mathbf {x}} _ {\theta} (\mathbf {z} _ {t}, \lambda_ {t}, \mathbf {c}) + \frac {\sigma_ {s}}{\sigma_ {t}} (\mathbf {z} _ {t} - \alpha_ {t} \hat {\mathbf {x}} _ {\theta} (\mathbf {z} _ {t}, \lambda_ {t}, \mathbf {c}))\tag{5}
$$

where s < t follow a uniformly spaced sequence from 1 to 0. The ancestral sampler arises from a reversed description of the forward process; noting that $q(\mathbf{z}_{s}|\mathbf{z}_{t},\mathbf{x}) = \mathcal{N}(\mathbf{z}_{s}; \tilde{\boldsymbol{\mu}}_{s|t}(\mathbf{z}_{t},\mathbf{x}), \tilde{\sigma}_{s|t}^{2}\mathbf{I})$, where $\tilde{\boldsymbol{\mu}}_{s|t}(\mathbf{z}_{t},\mathbf{x}) = e^{\lambda_{t}-\lambda_{s}}(\alpha_{s}/\alpha_{t})\mathbf{z}_{t} + (1 - e^{\lambda_{t}-\lambda_{s}})\alpha_{s}\mathbf{x}$ and $\tilde{\sigma}_{s|t}^{2} = (1 - e^{\lambda_{t}-\lambda_{s}})\sigma_{s}^{2}$, it follows the stochastic update rule

$$
\mathbf {z} _ {s} = \tilde {\pmb {\mu}} _ {s | t} (\mathbf {z} _ {t}, \hat {\mathbf {x}} _ {\theta} (\mathbf {z} _ {t}, \lambda_ {t}, \mathbf {c})) + \sqrt {(\tilde {\sigma} _ {s | t} ^ {2}) ^ {1 - \gamma} (\sigma_ {t | s} ^ {2}) ^ {\gamma}} \pmb {\epsilon}\tag{6}
$$

where $\epsilon \sim \mathcal{N}(\mathbf{0},\mathbf{I})$, and $\gamma$ controls the stochasticity of the sampler [40].

## B Architecture Details

### B.1 Efficient U-Net

We introduce a new architectural variant, which we term Efficient U-Net, for our super-resolution models. We find our Efficient U-Net to be simpler, converges faster, and is more memory efficient compared to some prior implementations $[40]$, especially for high resolutions. We make several key modifications to the U-Net architecture, such as shifting of model parameters from high resolution blocks to low resolution, scaling the skip connections by $1/\sqrt{2}$ similar to $[66, 59]$ and reversing the order of downsampling/upsampling operations in order to improve the speed of the forward pass. Efficient U-Net makes several key modifications to the typical U-Net model used in $[16, 58]$:

\- We shift the model parameters from the high resolution blocks to the low resolution blocks, via adding more residual blocks for the lower resolutions. Since lower resolution blocks typically have many more channels, this allows us to increase the model capacity through more model parameters, without egregious memory and computation costs.

\- When using large number of residual blocks at lower-resolution (e.g. we use 8 residual blocks at lower-resolutions compared to typical 2-3 residual blocks used in standard U-Net architectures [16, 59]) we find that scaling the skip connections by $\frac{1}{\sqrt{2}}$ similar to [66, 59] significantly improves convergence speed.

\- In a typical U-Net's downsampling block, the downsampling operation happens after the convolutions, and in an upsampling block, the upsampling operation happens prior the convolution. We reverse this order for both downsampling and upsampling blocks in order to significantly improve the speed of the forward pass of the U-Net, and find no performance degradation.

With these key simple modifications, Efficient U-Net is simpler, converges faster, and is more memory efficient compared to some prior U-Net implementations. Fig. A.30 shows the full architecture of Efficient U-Net, while Figures A.28 and A.29 show detailed description of the Downsampling and Upsampling blocks of Efficient U-Net respectively. See Appendix D.3.2 for results.

## C DrawBench

In this section, we describe our new benchmark for fine-grained analysis of text-to-image models, namely, DrawBench. DrawBench consists of 11 categories with approximately 200 text prompts. This is large enough to test the model well, while small enough to easily perform trials with human raters. Table A.1 enumerates these categories along with description and few examples. We release the full set of samples here.

For evaluation on this benchmark, we conduct an independent human evaluation run for each category. For each prompt, the rater is shown two sets of images - one from Model A, and second from Model B. Each set contains 8 random (non-cherry picked) generations from the corresponding model. The rater is asked two questions -

1. Which set of images is of higher quality?

2. Which set of images better represents the text caption: {Text Caption}?

where the questions are designed to measure: 1) image fidelity, and 2) image-text alignment. For each question, the rater is asked to select from three choices:

1. I prefer set A.

2. I am indifferent.

3. I prefer set B.

We aggregate scores from 25 raters for each category (totalling to $25 \times 11 = 275$ raters). We do not perform any post filtering of the data to identify unreliable raters, both for expedience and because the task was straightforward to explain and execute.

## D Imagen Detailed Abalations and Analysis

In this section, we perform ablations and provide a detailed analysis of Imagen.

### D.1 Pre-trained Text Encoders

We explore several families of pre-trained text encoders: BERT $[15]$, T5 $[52]$, and CLIP $[49]$. There are several key differences between these encoders. BERT is trained on a smaller text-only corpus (approximately 20 GB, Wikipedia and BooksCorpus $[84]$ ) with a masking objective, and has relatively small model variants (upto 340M parameters). T5 is trained on a much larger C4 text-only corpus (approximately 800 GB) with a denoising objective, and has larger model variants (up to 11B parameters). The CLIP model $^{5}$ is trained on an image-text corpus with an image-text contrastive objective. For T5 we use the encoder part for the contextual embeddings. For CLIP, we use the penultimate layer of the text encoder to get contextual embeddings. Note that we freeze the weights of these text encoders (i.e., we use off the shelf text encoders, without any fine-tuning on the text-to-image generation task). We explore a variety of model sizes for these text encoders.

We train a $64 \times 64$, 300M parameter diffusion model, conditioned on the text embeddings generated from BERT (base, and large), T5 (small, base, large, XL, and XXL), and CLIP (ViT-L/14). We observe that scaling the size of the language model text encoders generally results in better image-text alignment as captured by the CLIP score as a function of number of training steps (see Fig. A.6). One can see that the best CLIP scores are obtained with the T5-XXL text encoder.

<table><tr><td>Category</td><td>Description</td><td>Examples</td></tr><tr><td>Colors</td><td>Ability to generate objects with specified colors.</td><td>“A blue colored dog.” “A black apple and a green backpack.”</td></tr><tr><td>Counting</td><td>Ability to generate specified number of objects.</td><td>“Three cats and one dog sitting on the grass.” “Five cars on the street.”</td></tr><tr><td>Conflicting</td><td>Ability to generate conflicting interactions b/w objects.</td><td>“A horse riding an astronaut.” “A panda making latte art.”</td></tr><tr><td>DALL-E [53]</td><td>Subset of challenging prompts from [53].</td><td>“A triangular purple flower pot.” “A cross-section view of a brain.”</td></tr><tr><td>Description</td><td>Ability to understand complex and long text prompts describing objects.</td><td>“A small vessel propelled on water by oars, sails, or an engine.” “A mechanical or electrical device for measuring time.”</td></tr><tr><td>Marcus et al. [38]</td><td>Set of challenging prompts from [38].</td><td>“A pear cut into seven pieces arranged in a ring.” “Paying for a quarter-sized pizza with a pizza-sized quarter.”</td></tr><tr><td>Misspellings</td><td>Ability to understand misspelled prompts.</td><td>“Rbefraigerator.” “Tcennis rpacket.”</td></tr><tr><td>Positional</td><td>Ability to generate objects with specified spatial positioning.</td><td>“A car on the left of a bus.” “A stop sign on the right of a refrigerator.”</td></tr><tr><td>Rare Words</td><td>Ability to understand rare words3.</td><td>“Artophagous.” “Octothorpe.”</td></tr><tr><td>Reddit</td><td>Set of challenging prompts from DALLE-2 Reddit4.</td><td>“A yellow and black bus cruising through the rainforest.” “A medieval painting of the wifi not working.”</td></tr><tr><td>Text</td><td>Ability to generate quoted text.</td><td>“A storefront with ’Deep Learning’ written on it.” “A sign that says ’Text to Image’.”</td></tr></table>

Table A.1: Description and examples of the 11 categories in DrawBench.

Since guidance weights are used to control image quality and text alignment, we also report ablation results using curves that show the trade-off between CLIP and FID scores as a function of the guidance weights (see Fig. A.5a). We observe that larger variants of T5 encoder results in both better image-text alignment, and image fidelity. This emphasizes the effectiveness of large frozen text encoders for text-to-image models. Interestingly, we also observe that the T5-XXL encoder is on-par with the CLIP encoder when measured with CLIP and FID-10K on MS-COCO.

T5-XXL vs CLIP on DrawBench: We further compare T5-XXL and CLIP on DrawBench to perform a more comprehensive comparison of the abilities of these two text encoders. In our initial evaluations we observed that the 300M parameter models significantly underperformed on DrawBench. We believe this is primarily because DrawBench prompts are considerably more difficult than MS-COCO prompts.

In order to perform a meaningful comparison, we train $64 \times 64$ 1B parameter diffusion models with T5-XXL and CLIP text encoders for this evaluation. Fig. A.5b shows the results. We find that raters are considerably more likely to prefer the generations from the model trained with the T5-XXL encoder over the CLIP text encoder, especially for image-text alignment. This indicates that language models are better than text encoders trained on image-text contrastive objectives in encoding complex and compositional text prompts. Fig. A.7 shows the category specific comparison between the two models. We observe that human raters prefer T5-XXL samples over CLIP samples in all 11 categories for image-text alignment demonstrating the effectiveness of large language models as text encoders for text to image generation.

### D.2 Classifier-free Guidance and the Alignment-Fidelity Trade-off

We observe that classifier-free guidance $[27]$ is a key contributor to generating samples with strong image-text alignment, this is also consistent with the observations of $[53, 54]$. There is typically a trade-off between image fidelity and image-text alignment, as we iterate over the guidance weight. While previous work has typically used relatively small guidance weights, Imagen uses relatively large guidance weights for all three diffusion models. We found this to yield a good balance of sample quality and alignment. However, naive use of large guidance weights often produces relatively poor results. To enable the effective use of larger guidance we introduce several innovations, as described below.

![](images/97adfdb7079717558d5aa32ba8479572b92e4af8ca8bd044dc1dd28878d3a662.webp)  
(a) Pareto curves comparing various text encoders.

![](images/66f3f2bff44e845f120493781fcc34c09e31236b2181d8d2cb1e6a458757c1ef.webp)  
(b) Comparing T5-XXL and CLIP on DrawBench.

Figure A.5: Comparison between text encoders for text-to-image generation. For Fig. A.5a, we sweep over guidance values of $[1, 1.25, 1.5, 1.75, 2, 3, 4, 5, 6, 7, 8, 9, 10]$  
![](images/66186b205c4fbb6b40b6afda14cbcc9ccced528174ddb2e5cd7b4c1358c798da.webp)  
Figure A.6: Training convergence comparison between text encoders for text-to-image generation.

Thresholding Techniques: First, we compare various thresholding methods used with classifier-free guidance. Fig. A.8 compares the CLIP vs. FID-10K score pareto frontiers for various thresholding methods of the base text-to-image $64 \times 64$ model. We observe that our dynamic thresholding technique results in significantly better CLIP scores, and comparable or better FID scores than the static thresholding technique for a wide range of guidance weights. Fig. A.9 shows qualitative samples for thresholding techniques.

Guidance for Super-Resolution: We further analyze the impact of classifier-free guidance for our $64 \times 64 \rightarrow 256 \times 256$ model. Fig. A.11a shows the pareto frontiers for CLIP vs. FID-10K score for the $64 \times 64 \rightarrow 256 \times 256$ super-resolution model. aug\_level specifies the level of noise augmentation applied to the input low-resolution image during inference (aug\_level = 0 means no noise). We observe that aug\_level = 0 gives the best FID score for all values of guidance weight. Furthermore, for all values of aug\_level, we observe that FID improves considerably with increasing guidance weight up to around 7 – 10. While generation using larger values of aug\_level gives slightly worse FID, it allows more varied range of CLIP scores, suggesting more diverse generations by the super-resolution model. In practice, for our best samples, we generally use aug\_level in [0.1, 0.3]. Using large values of aug\_level and high guidance weights for the super-resolution models, Imagen can create different variations of a given $64 \times 64$ image by altering the prompts to the super-resolution models (See Fig. A.12 for examples).

Impact of Conditioning Augmentation: Fig. A.11b shows the impact of training super-resolution models with noise conditioning augmentation. Training with no noise augmentation generally results in worse CLIP and FID scores, suggesting noise conditioning augmentation is critical to attaining best sample quality similar to prior work $[29]$. Interestingly, the model trained without noise augmentation has much less variations in CLIP and FID scores across different guidance weights compared to the model trained with conditioning augmentation. We hypothesize that this is primarily because strong noise augmented training reduces the low-resolution image conditioning signal considerably, encouraging higher degree of dependence on conditioned text for the model.

![](images/731788f52d0f786f49a5d8cdec85aa305d4ebfa04d06a06ea74ef7a952ceea09.webp)  
(a) Alignment

![](images/57aed003507ae125210bc98a96a0f5e82335e9525b510dbe2eedc564d4f1c6b1.webp)  
(b) Fidelity  
Figure A.7: T5-XXL vs. CLIP text encoder on DrawBench a) image-text alignment, and b) image fidelity.

![](images/4293bdeb3124affb8ef489d5282c5220cb6c5d1458103f3fc3f614ce60587d31.webp)  
Figure A.8: CLIP Score vs FID trade-off across various $\hat{x}_{0}$ thresholding methods for the $64\times64$ model. We sweep over guidance values of [1, 1.25, 1.5, 1.75, 2, 3, 4, 5, 6, 7, 8, 9, 10].

![](images/b31f6b67464856503afdc928b993524d77530bacf0036776a7c7f2884a50c0bc.webp)  
(a) No thresholding.

![](images/671d183c8880beb56fc5889cbd9cd521362a8ea4784d0fdf447bc186ed964eae.webp)  
(b) Static thresholding.

![](images/12fa4942d79e327aad40de431fc908713c27287bcdf44b215ad59f1f18fa218d.webp)  
(c) Dynamic thresholding.  
Figure A.9: Thresholding techniques on $256 \times 256$ samples for “A photo of an astronaut riding a horse.” Guidance weights increase from 1 to 5 as we go from top to bottom. No thresholding results in poor images with high guidance weights. Static thresholding is an improvement but still leads to oversaturated samples. Our dynamic thresholding leads to the highest quality images. See Fig. A.10 for more qualitative comparison.

### D.3 Impact of Model Size

Fig. A.13b plots the CLIP-FID score trade-off curves for various model sizes of the $64 \times 64$ text-to-image U-Net model. We train each of the models with a batch size of 2048, and 400K training steps. As we scale from 300M parameters to 2B parameters for the U-Net model, we obtain better trade-off curves with increasing model capacity. Interestingly, scaling the frozen text encoder model size yields more improvement in model quality over scaling the U-Net model size. Scaling with a frozen text encoder is also easier since the text embeddings can be computed and stored offline during training.

#### D.3.1 Impact of Text Conditioning Schemas

We ablate various schemas for conditioning the frozen text embeddings in the base $64 \times 64$ text-to-image diffusion model. Fig. A.13a compares the CLIP-FID pareto curves for mean pooling, attention pooling, and cross attention. We find using any pooled embedding configuration (mean or attention pooling) performs noticeably worse compared to attending over the sequence of contextual embeddings in the attention layers. We implement the cross attention by concatenating the text

![](images/b7b2b0862b7dde6350ba65fde39b767ceedfb75d0793f14e893f9f043e75c373.webp)  
(a) Samples using static thresholding.

![](images/934b98b7b491b908e22024659fc9f2f3dd28d89eec500590fed9d158b48847b9.webp)  
(b) Samples using dynamic thresholding (p = 99.5)

Figure A.10: Static vs. dynamic thresholding on non-cherry picked $256 \times 256$ samples using a guidance weight of 5 for both the base model and the super-resolution model, using the same random seed. The text prompt used for these samples is “A photo of an astronaut riding a horse.” When using high guidance weights, static thresholding often leads to oversaturated samples, while our dynamic thresholding yields more natural looking images.  
![](images/dbdaef53ccf4fa2abca6c77f84d387bfb85c0b98530d6b966b1db6675b1113bc.webp)  
CLIP Score

![](images/73af3dd5be2602d554f5d6ae056b3f997384f151ca77c311527df5e8eac8605e.webp)  
CLIP Score  
(a) Comparison between different values of aug\_level. (b) Comparison between training with no noise augmentation “A” vs noise augmentation “B”

Figure A.11: CLIP vs FID-10K pareto curves showing the impact of noise augmentation on our $64 \times 64 \rightarrow 256 \times 256$ model. For each study, we sweep over guidance values of [1, 3, 5, 7, 8, 10, 12, 15, 18]

embedding sequence to the key-value pairs of each self-attention layer in the base $64 \times 64$ and $64 \times 64 \rightarrow 256 \times 256$ models. For our $256 \times 256 \rightarrow 1024 \times 1024$ model, since we have no self-attention layers, we simply added explicit cross-attention layers to attend over the text embeddings. We found this to improve both fidelity and image-text alignment with minimal computational costs.

#### D.3.2 Comparison of U-Net vs Efficient U-Net

We compare the performance of U-Net with our new Efficient U-Net on the task of $64 \times 64 \rightarrow 256 \times 256$ super-resolution task. Fig. A.14 compares the training convergence of the two architectures. We observe that Efficient U-Net converges significantly faster than U-Net, and obtains better performance overall. Our Efficient U-Net is also $\times 2 - 3$ faster at sampling.

## E Comparison to GLIDE and DALL-E 2

Fig. A.15 shows category wise comparison between Imagen and DALL-E 2 [54] on DrawBench. We observe that human raters clearly prefer Imagen over DALL-E 2 in 7 out of 11 categories for text alignment. For sample fidelity, they prefer Imagen over DALL-E 2 in all 11 categories. Figures A.17 to A.21 show few qualitative comparisons between Imagen and DALL-E 2 samples used for this human evaluation study. Some of the categories where Imagen has a considerably larger preference over DALL-E 2 include Colors, Positional, Text, DALL-E and Descriptions. The authors in [54] identify some of these limitations of DALL-E 2, specifically they observe that DALLE-E 2 is worse than GLIDE [41] in binding attributes to objects such as colors, and producing coherent text from the input prompt (cf. the discussion of limitations in [54]). To this end, we also perform quantitative and qualitative comparison with GLIDE [41] on DrawBench. See Fig. A.16 for category wise human evaluation comparison between Imagen and GLIDE. See Figures A.22 to A.26 for qualitative comparisons. Imagen outperforms GLIDE on 8 out of 11 categories on image-text alignment, and 10 out of 11 categories on image fidelity. We observe that GLIDE is considerably better than DALL-E 2 in binding attributes to objects corroborating the observation by [54].

Input  
Unmodified  
Oil Painting  
Illustration  
![](images/a4fd85cc368a92c9dfca92c13bf88e1890eb4838e830bf23246d35af2b79d939.webp)  
Figure A.12: Super-resolution variations for some $64 \times 64$ generated images. We first generate the $64 \times 64$ image using “A photo of ...”. Given generated $64 \times 64$ images, we condition both the super-resolution models on different prompts in order to generate different upsampled variations. e.g. for oil painting we condition the super-resolution models on the prompt “An oil painting of ...”. Through a combination of large guidance weights and aug\_level = 0.3 for both super-res models we can generate different styles based on the style query through text.

![](images/87c3369d31d8f933bb6549f58c2adc8a3da278f7a03cc3e86d240e0a6198730f.webp)  
(a) Comparison between different text encoders.

![](images/e51fd798a691ffe9bf19cc6fc26a2f568a75cacf18e1a70bd028b45d5c0490a4.webp)  
(b) Comparison between different model sizes.  
Figure A.13: CLIP vs FID-10K pareto curves for different ablation studies for the base $64 \times 64$ model. For each study, we sweep over guidance values of [1, 1.25, 1.5, 1.75, 2, 3, 4, 5, 6, 7, 8, 9, 10]

![](images/4a6212728c8970bcb1a16fd520cc609aadca9328513a43108032c6a7e8f91353.webp)  
Figure A.14: Comparison of convergence speed of U-Net vs Efficient U-Net on the $64 \times 64 \rightarrow 256 \times 256$ super-resolution task.

![](images/a6200c1504d173a253b898adf044bb33b058c36a7e6d3fe7fe85ac1ae4eee61a.webp)  
(a) Alignment

![](images/7bdb8db4e6eaab5017904e27eef4eb682d0a4896b5c2c1862ee1dead51ba6c48.webp)  
(b) Fidelity  
Figure A.15: Imagen vs DALL-E 2 on DrawBench a) image-text alignment, and b) image fidelity.

![](images/44d198ed05ef47c493fda4264899814438624c12695550b5ea4822e6fe036813.webp)  
(a) Alignment

![](images/6ca536f32a9d42a627e8b731ed6cd50535b31296225d70a646bc6a7f1f2d679b.webp)  
(b) Fidelity  
Figure A.16: Imagen vs GLIDE on DrawBench a) image-text alignment, and b) image fidelity.

Imagen (Ours)  
![](images/101f892dc2364052cb6f5ba4ca9a44de97ca16a4ce22573911f383d5277e308d.webp)  
DALL-E 2 [54]  
Hovering cow abducting aliens.

![](images/6901a417741224cc9e73d70cb453e2fa43b8fdfd26e3f95da017e789b1fe8be2.webp)  
Greek statue of a man tripping over a cat.  
Figure A.17: Example qualitative comparisons between Imagen and DALL-E 2 [54] on DrawBench prompts from Reddit category.

![](images/c84c7606439c2baf8e4ea3fb55a2f5e0abc52500a7d3218ca2b411124c4898bd.webp)  
A yellow book and a red vase.

![](images/91bb870cef5c07de546648173a1ff728f52a0b3f7dd27e6b372248c1568d250c.webp)  
A black apple and a green backpack.  
Figure A.18: Example qualitative comparisons between Imagen and DALL-E 2 [54] on DrawBench prompts from Colors category. We observe that DALL-E 2 generally struggles with correctly assigning the colors to the objects especially for prompts with more than one object.

Imagen (Ours)

DALL-E 2 [54]  
![](images/80eada7dcfa9e665bbd34aed9446b9743cfc1eb0f7bdfd62f592f8ac1f313933.webp)  
A panda making latte art.  
Figure A.19: Example qualitative comparisons between Imagen and DALL-E 2 [54] on DrawBench prompts from Conflicting category. We observe that both DALL-E 2 and Imagen struggle generating well aligned images for this category. However, Imagen often generates some well aligned samples, e.g. “A panda making latte art.”

Imagen (Ours)  
DALL-E 2 [54]  
![](images/88a1598fdd30ab07c76e4b9ab079efb147cc5ec6de1cc1ca7df711f888b07ffe.webp)  
A cube made of brick. A cube with the texture of brick.  
Figure A.20: Example qualitative comparisons between Imagen and DALL-E 2 [54] on DrawBench prompts from DALL-E category.

![](images/de7951f207c1ae3285b03cf425ee82daead3823ae0550e9166bf86a49ede4649.webp)

Imagen (Ours)  
![](images/8737eb9fef04136a0aa9b4fd9a18b589d91fa81d94fc35827e86927c7e2a5878.webp)

DALL-E 2 [54]  
![](images/03c47669763cf5aa6941372b8750aa7c07a41af55f583a45243c9f1b0f455d10.webp)  
New York Skyline with Hello World written with fireworks on the sky.  
A storefront with Text to Image written on it.  
Figure A.21: Example qualitative comparisons between Imagen and DALL-E 2 [54] on DrawBench prompts from Text category. Imagen is significantly better than DALL-E 2 in prompts with quoted text.

Imagen (Ours)  
GLIDE [41]  
![](images/464c31c27a368d215218ab7d6d84a9e19e5bb6cbf3dae04cc35ede1eda9a5010.webp)  
Greek statue of a man tripping over a cat.  
Figure A.22: Example qualitative comparisons between Imagen and GLIDE [41] on DrawBench prompts from Reddit category.

![](images/ab7538b08c84600a357bd5189f871f9886a15e33d9709d34fa673e1d97ae1de0.webp)  
A yellow book and a red vase.

![](images/ddf50fba0648f19b0b20917bca1d96e8deeec6db7dcbeaf7021c73616b958480.webp)  
A black apple and a green backpack.  
Figure A.23: Example qualitative comparisons between Imagen and GLIDE [41] on DrawBench prompts from Colors category. We observe that GLIDE is better than DALL-E 2 in assigning the colors to the objects.

Imagen (Ours)  
GLIDE [41]  
![](images/318d349de7e8a52a6e2d1839f8b7ad3b339bb6dc045f0080312b5fc7a7647952.webp)  
A panda making latte art.

Figure A.24: Example qualitative comparisons between Imagen and GLIDE [41] on DrawBench prompts from Conflicting category.

Imagen (Ours)  
GLIDE [41]  
![](images/17325a601801aa7818768a0caa2cb6f2be1a4263701ae94c4dbf58ac6f47ac83.webp)  
A cube made of brick. A cube with the texture of brick.  
Figure A.25: Example qualitative comparisons between Imagen and GLIDE [41] on DrawBench prompts from DALL-E category.

Imagen (Ours)  
![](images/8737eb9fef04136a0aa9b4fd9a18b589d91fa81d94fc35827e86927c7e2a5878.webp)

GLIDE [41]  
![](images/9e7052d5bf3512a4005d0d644d3bd8b525a9dc4750b9dd613977ab017b00ea50.webp)  
New York Skyline with Hello World written with fireworks on the sky.

![](images/0db98e912a5b1caede5ec1eff099e5148c490862c601fdc268e155a14bc9263a.webp)

![](images/97be9fe565bb3e5e085897c6a855e78e78d7a49d87910205bbd28f6aa7025a49.webp)  
A storefront with Text to Image written on it.  
Figure A.26: Example qualitative comparisons between Imagen and GLIDE [41] on DrawBench prompts from Text category. Imagen is significantly better than GLIDE too in prompts with quoted text.

![](images/9b8e50cbad132fa44d04b234e9f166785131814b969ebea33edf707473eb91a9.webp)  
Figure A.27: Efficient U-Net ResNetBlock. The ResNetBlock is used both by the DBlock and UBlock. Hyperparameter of the ResNetBlock is the number of channels channels: int.

![](images/062824a335efe92ca1b0e9a31895847e0964efbb92e58b36ce89ad6e1bf7025a.webp)  
Figure A.28: Efficient UNet DBlock. Hyperparameters of DBlock are: the stride of the block if there is downsampling stride: Optional [Tuple[int, int]], number of ResNetBlock per DBlock numResNetBlocksPerBlock: int, and number of channels channels: int. The dashed lined blocks are optional, e.g., not every DBlock needs to downsample or needs self-attention.

![](images/22cac55a4fd271da93a91f4f3b1194663a1e56a47984280833811b3ed8b9a942.webp)  
Figure A.29: Efficient U-Net UBlock. Hyperparameters of UBlock are: the stride of the block if there is upsampling stride: Optional [Tuple[int, int]], number of ResNetBlock per DBlock numResNetBlocksPerBlock: int, and number of channels channels: int. The dashed lined blocks are optional, e.g., not every UBlock needs to upsample or needs self-attention.

![](images/7156c96db025765af44e06397fc43b5f1f5587a8e750b319adab12b4d2538cbd.webp)  
Figure A.30: Efficient U-Net architecture for $64^{2} \rightarrow 256^{2}$.

```python
def sample():
    for t in reversed(range(T)):
    # Forward pass to get x0_t from z_t.
    x0_t = nn(z_t, t)

    # Static thresholding.
    x0_t = jnp.clip(x0_t, -1.0, 1.0)

    # Sampler step.
    z_tm1 = sampler_step(x0_t, z_t, t)
    z_t = z_tm1
    return x0_t

def sample(p: float):
    for t in reversed(range(T)):
    # Forward pass to get x0_t from z_t.
    x0_t = nn(z_t, t)

    # Dynamic thresholding (ours).
    s = jnp.percentile(
    jnp.abs(x0_t), p,
    axis=tuple(range(1, x0_t.ndim)))
    s = jnp.max(s, 1.0)
    x0_t = jnp.clip(x0_t, -s, s) / s

    # Sampler step.
    z_tm1 = sampler_step(x0_t, z_t, t)
    z_t = z_tm1
    return x0_t

(a) Implementation for static thresholding.

(b) Implementation for dynamic thresholding.
```

Figure A.31: Pseudo code implementation comparing static thresholding and dynamic thresholding.

```python
def train_step(
    x_lr: jnp.ndarray, x_hr: jnp.ndarray):
    # Add augmentation to the low-resolution image.
    aug_level = jnp.random.uniform(0.0, 1.0)
    x_lr = apply_aug(x_lr, aug_level)

    # Diffusion forward process.
    t = jnp.random.uniform(0.0, 1.0)
    z_t = forward_process(x_hr, t)

    Optimize loss(x_hr, nn(z_t, x_lr, t, aug_level))

def sample(aug_level: float, x_lr: jnp.ndarray):
    # Add augmentation to the low-resolution image.
    x_lr = apply_aug(x_lr, aug_level)

    for t in reversed(range(T)):
    x_hr_t = nn(z_t, x_lr, t, aug_level)

    # Sampler step.
    z_tm1 = sampler_step(x_hr_t, z_t, t)
    z_t = z_tm1

    return x_hr_t

(a) Training using conditioning augmentation.

(b) Sampling using conditioning augmentation.
```  
Figure A.32: Pseudo-code implementation for training and sampling using conditioning augmentation. Text conditioning has not been shown for brevity.

## F Implementation Details

### F.1 $64\times 64$

Architecture: We adapt the architecture used in [16]. We use larger embed\_dim for scaling up the architecture size. For conditioning on text, we use text cross attention at resolutions [32, 16, 8] as well as attention pooled text embedding.

Optimizer: We use the Adafactor optimizer for training the base model. We use the default optax.adafactor parameters. We use a learning rate of 1e-4 with 10000 linear warmup steps.

Diffusion: We use the cosine noise schedule similar to [40]. We train using continuous time steps $t \sim \mathcal{U}(0,1)$.

```python
# 64 X 64 model.
architecture = {
    "attn_resolutions": [32, 16, 8],
    "channel_mult": [1, 2, 3, 4],
    "dropout": 0,
    "embed_dim": 512,
    "num_res_blocks": 3,
    "per_head_channels": 64,
    "res_block_type": "biggan",
    "text_cross_attn_res": [32, 16, 8],
    "feature_pooling_type": "attention",
    "use_scale_shift_norm": True,
}
learning_rate = optax.warmup_cosine_decay_schedule(
    init_value=0.0,
    peak_value=1e-4,
    warmup_steps=10000,
    decay_steps=2500000,
    end_value=2500000)
optimizer = optax.adafactor(lrs=learning_rate, weight_decay=0)
```

```txt
diffusion_params = {
    "continuous_time": True,
    "schedule": {
    "name": "cosine",
    }
}
```

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
F.2 $64 \times 64 \rightarrow 256 \times 256$
</div>

Architecture: Below is the architecture specification for our $64 \times 64 \rightarrow 256 \times 256$ super-resolution model. We use an Efficient U-Net architecture for this model.

Optimizer: We use the standard Adam optimizer with 1e-4 learning rate, and 10000 warmup steps. Diffusion: We use the same cosine noise schedule as the base $64 \times 64$ model. We train using continuous time steps $t \sim \mathcal{U}(0,1)$.

```python
architecture = {
    "dropout": 0.0,
    "feature_pooling_type": "attention",
    "use_scale_shift_norm": True,
    "blocks": [
    {
    "channels": 128,
    "strides": (2, 2),
    "kernel_size": (3, 3),
    "num_res_blocks": 2,
    },
    {
    "channels": 256,
    "strides": (2, 2),
    "kernel_size": (3, 3),
    "num_res_blocks": 4,
    },
    {
    "channels": 512,
    "strides": (2, 2),
    "kernel_size": (3, 3),
    "num_res_blocks": 8,
    },
    {
    "channels": 1024,
    "strides": (2, 2),
    "kernel_size": (3, 3),
    "num_res_blocks": 8,
    "self_attention": True,
    "text_cross_attention": True,
    "num_attention_heads": 8
    }
    ]
}

learning_rate = optax.warmup_cosine_decay_schedule(
    init_value=0.0,
    peak_value=1e-4,
    warmup_steps=10000,
    decay_steps=2500000,
    end_value=2500000)

optimizer = optax.adam(
    lrs=learning_rate, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0)

diffusion_params = {
    "continuous_time": True,
    "schedule": {
    "name": "cosine",
    }
}
```

Architecture: Below is the architecture specification for our $256 \times 256 \rightarrow 1024 \times 1024$ super-resolution model. We use the same configuration as the $64 \times 64 \rightarrow 256 \times 256$ super-resolution model, except we do not use self-attention layers but rather have cross-attention layers (to the text embeddings).

Optimizer: We use the standard Adam optimizer with 1e-4 learning rate, and 10000 linear warmup steps.

Diffusion: We use the 1000 step linear noise schedule with start and end set to 1e-4 and 0.02 respectively. We train using continuous time steps $t \sim \mathcal{U}(0,1)$.

```python
"dropout": 0.0,
"feature_pooling_type": "attention",
"use_scale_shift_norm": true,
"blocks"=[
    {
    "channels": 128,
    "strides": (2, 2),
    "kernel_size": (3, 3),
    "num_res_blocks": 2,
    },
    {
    "channels": 256,
    "strides": (2, 2),
    "kernel_size": (3, 3),
    "num_res_blocks": 4,
    },
    {
    "channels": 512,
    "strides": (2, 2),
    "kernel_size": (3, 3),
    "num_res_blocks": 8,
    },
    {
    "channels": 1024,
    "strides": (2, 2),
    "kernel_size": (3, 3),
    "num_res_blocks": 8,
    "text_cross_attention": True,
    "num_attention_heads": 8
    }
]
```
