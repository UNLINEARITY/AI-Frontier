---
id: zai:inf-dit
title: Inf-DiT: Upsampling Any-Resolution Image with Memory-Efficient Diffusion Transformer
source_url: https://arxiv.org/abs/2405.04312v2
source_sha256: d6b2d5391a63b6c29b4171025cde3587551edea9ab15721430e7bf08d117a023
arxiv_id: 2405.04312
arxiv_version: v2
arxiv_eprint_sha256: 339ba7f43500db99c1dcb5a3c4523db467095ce4ff23b5468110e95eaa78fb06
arxiv_main_tex: main.tex
---
# Inf-DiT: Upsampling Any-Resolution Image with Memory-Efficient Diffusion Transformer

Zhuoyi Yang , Heyang Jiang, Wenyi Hong, Jiayan Teng\
Wendi Zheng, Yuxiao Dong, Ming Ding, Jie Tang

**Abstract**

Diffusion models have shown remarkable performance in image generation in recent years. However, due to a quadratic increase in memory during generating ultra-high-resolution images (e.g. $4096\times4096$), the resolution of generated images is often limited to $1024\times1024$. In this work. we propose a unidirectional block attention mechanism that can adaptively adjust the memory overhead during the inference process and handle global dependencies. Building on this module, we adopt the DiT structure for upsampling and develop an infinite super-resolution model capable of upsampling images of various shapes and resolutions. Comprehensive experiments show that our model achieves SOTA performance in generating ultra-high-resolution images in both machine and human evaluation. Compared to commonly used UNet structures, our model can save more than $5 \times$ memory when generating $4096\times4096$ images. The project URL is <https://github.com/THUDM/Inf-DiT>.

![](images/be170a4ee11047adc001055dc06772776f159484b835cd241234bce43ba05ee9.webp)

Figure 1: Selected ultra-high-resolution upsampling examples of Inf-DiT, based on SDXL, DALL-E 3, and real images.

# 1 Introduction

tr0pt

![](images/b0a22b2a79b16cef3d93e253aa4ce1e42fa5d54dec0e953aee158b51c2eb6ebe.webp)

Recent years have witnessed rapid advancements in diffusion models, which significantly propelling the field of image generation and editing forward. Despite the advancements, a critical limitation persists: the resolution of images produced by existing image diffusion models is generally confined to $1024\times1024$ pixels or lower, posing a significant challenge for generating ultra-high-resolution images, which are indispensable in various real-world applications including intricate design projects, advertising, and the creation of posters and wallpapers, etc.

A commonly used approach for generating high resolution is cascaded generation \[12\], which first produces a low-resolution image, then applies multiple upsampling models to increase the image’s resolution step by step. This approach breaks down the generation of high-resolution images into multiple tasks. Based on the results generated in the previous stage, the models in the later stages only need to perform local generation. Building upon the cascaded structure, both DALL-E2 \[21\] and Imagen \[23\] can effectively generate images with 1024 resolution.

The biggest challenge for upsampling to much higher resolution images is the significant GPU memory demands. For example, if utilizing the widely-adopted U-Net architecture such as SDXL \[18\] for image inference (see Figure 2), we observe a dramatic escalation in memory consumption with increasing resolution. Specifically, generating a 4096$\times$4096 resolution image, which comprises over 16 million pixels requires more than 80GB of memory, exceeding the capacities of standard RTX 4090 or A100 graphics cards. Furthermore, the process of training models for high-resolution image generation exacerbates these demands, as it necessitates additional memory for storing gradients, optimizer states, etc. LDM \[21\] reduces the memory consumption by utilizing Variational Autoencoder(VAE) to compress images and generating images in a smaller latent space. However, it is also emphasized that an excessively high compression ratio can substantially deteriorate the quality of generation, imposing severe limitations on the reduction of memory consumption.

We observe that one common and critical problem among the aforementioned models is the necessity to input the entire image to the model, which requires keeping $O(N^2)$ hidden states in memory, where $N$ is the width(height) of the image. Based on this observation, we propose a Unidirectional Block Attention (UniBA) algorithm that can dramatically reduce the space complexity of generation from $O(N^2)$ to $O(N)$, increasing the highest available resolution for a large margin (Fig. 2). Specifically, in every diffusion step, we split the image into blocks and perform a sequential batch generation order among them, where each batch simultaneously produces a subset of the blocks, and any amount of blocks can be generated in parallel as long as the memory restriction allows. It is worth noting that, though the model only inputs part of image into the model at the same time, UniBA successfully preserves the ability to interact with hidden states of faraway blocks and maintain high-level semantic consistency. This is different from other block-based generation methods such as \[2, 14, 29\] that only interact with blocks in pixel space or compressed latent space.

Based on this algorithm, we optimize diffusion transformer (DiT) and train a model named Inf-DiT, which is capable of upsampling images of varying resolution and shape. Furthermore, we design several techniques including providing global image embedding to enhance the global semantic consistency and offer zero-shot text control ability, and provision of all neighboring low-resolution(LR) blocks through cross-attention mechanisms to further enhance the local consistency. Evaluation results show that Inf-DiT achieved significantly superior results compared to other high-resolution generative models in both machine and human evaluation.

To summarize, our main contributions are as follows:

1.  We propose Unidirectional Block Attention (UniBA) algorithm, which reduces the minimum memory consumption from $O(N^2)$ to $O(N)$ during inference, where $N$ represents the edge length. This mechanism is also capable of adapting to various memory restrictions by adjusting the number of blocks generated in parallel, trading off between memory and time overhead.

2.  Based on these methods, we train an image upsampling diffusion model, Inf-DiT, a 700M model capable of upsampling images of varying resolutions and shapes. Inf-DiT achieves state-of-the-art performance in both machine (HPDv2 and DIV2K datasets) and human evaluation.

3.  We design multiple techniques to further enhance local and global consistency, and offer a zero-shot ability for flexible text control.

# 2 Methodology

## 2.1 Unidirectional Block Attention (UniBA)

![](images/9ae3f3497f52bceecdd0af06c0523e3a4356c4976c8ab5514c53a5905ba2ab73.webp)

Figure 3: **Left**: Unidirectional block attention. In our implementation, each block directly depends on the three blocks in each layer: the blocks in the upper left corner, on the left, and on the top. **Right**: The inference process of Inf-DiT. Inf-DiT generates <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>×</mo><mi>n</mi></mrow><annotation encoding="application/x-tex">n\times n</annotation></semantics></math> block each time, based on the memory size. During this process, only the KV-cache of the blocks that subsequent blocks depend on are stored in memory.

We observe that the critical obstacle for generating ultra-high resolution images is memory limitation. As the resolution of the image increases, the corresponding hidden state’s size within the network expands quadratically. For example, a single hidden state with the shape of $2048 \times 2048 \times 1280$ in only one layer requires 20GB of memory, making it formidable to generate very large images. How to avoid storing the entire image’s hidden state in memory becomes the key issue.

Our main idea is to divide an image $\bm{x} \in \mathbb{R}^{H \times W \times C}$ into blocks $\bm{x}_b \in \mathbb{R}^{h \times w \times B^2 \times C}$ , where $B$ is block size and $h=\frac{H}{B}, w=\frac{W}{B}$. When the image is fed into the network, the channel size and resolution of a block may change, but the layout and the relative positional relationships between blocks will remain unchanged. If there is a way to apply sequential batch generation of blocks where each batch simultaneously produces a subset of the blocks, only a small number of block hidden states have to be kept in memory simultaneously, making it possible to generate ultra-high-resolution images.

Here we define that $\text{block}_\text{A}$ is dependent on $\text{block}_\text{B}$ if the generation of $\text{block}_\text{A}$ involves the hidden state of $\text{block}_\text{B}$ in computation. It can be observed that the dependencies between blocks are bidirectional in most previous structures (UNet, DiT, etc.), in which case all blocks in the image must be generated simultaneously. Take UNet as an example: two adjacent elements in neighboring blocks use each other’s hidden state in the convolution operation, therefore all pairs of neighboring blocks must be generated simultaneously. Given the aim to save the memory of blocks’ hidden states, we hope to devise an algorithm that allows the blocks in the same image to be divided into several batches for generation, with each batch only needing to generate a portion of the blocks at the same time, and the batches are generated in sequence. Generally, an image generation algorithm can perform such a sequential batch generation among blocks if it meets the following conditions:

1.  The generative dependency between blocks are unidirectional, and can form a directed acyclic graph (DAG).

2.  Each block has only a few direct (1st-order) dependencies on other blocks, since the hidden states of the block and its direct dependencies should simultaneously be kept in the memory.

Furthermore, to ensure consistency across the whole image, it also required that the blocks have a large enough receptive field to manage long-range dependencies.

According to the conditions and analysis above, we choose an efficient implementation illustrated in Fig. 3, Unidirectional Block Attention(UniBA). For each layer, every block directly depends on three 1st-order neighboring blocks: the block on the top, on the left, and in the upper left corner. For example, if we adopt Diffusion Transformer (DiT) architecture which is the base architecture of Inf-DiT, the dependency between blocks is attention operation, where the query vectors of each block interact with the key, value vectors of 4 blocks: 3 blocks located to its upper left and itself, illustrated in Fig. 3.

Formally, the UniBA process in the transformer can be formulated as $$\begin{align}
\bm{Q} &= \bm{z}^n_{(i, j)} \bm{W}^Q  , \\ 
\bm{K} &= [\bm{z}^n_{(i, j)}+\bm{P}_1 ; \bm{z}^n_{(i-1, j)} + \bm{P}_2; \bm{z}^n_{(i, j-1)} + \bm{P}_3; \bm{z}^n_{(i-1, j-1)} + \bm{P}_4]\bm{W}^K  , \\
\bm{V} &= [\bm{z}^n_{(i, j)} ; \bm{z}^n_{(i-1, j)}; \bm{z}^n_{(i, j-1)}; \bm{z}^n_{(i-1, j-1)}]\bm{W}^V , \\
\bm{z}^{n+1}_{(i,j)} &= \text{FFN}(\text{Attention}(\bm{Q},\bm{K},\bm{V})) ,
\end{align}$$ where $\bm{z}^n_{(i, j)}$ is the hidden states of the block at row $i$, column $j$ in layer $n$,and $\bm{P}_i$ is the block-level relative position encoding. We also implement an efficient approach to apply UniBA for full image in pytorch style, which is attached in the Sec. A.

Note that, though each block only attends to a few number of neighboring blocks in each layer, as features propagate layer by layer, blocks can indirectly interact with faraway blocks, thereby capturing both long- and short-range relationships. Our design shares a similar spirit with the natural language model Transformer-XL \[4\], which can be viewed as a special form of ours in one dimension case.

### 2.1.1 Inference process with O(N) Memory Consumption

Although our method can generate each block sequentially, it differs from auto-regressive generative models, in which the next block depends on the final output of the previous block. Any number of blocks can also be generated in parallel in our model, as long as the union of their dependent blocks has been generated. Based on this property, we implement a simple but effective inference process. As illustrated in Fig. 3, we generate $n \times n$ blocks at once, from the top-left to bottom-right. After generating a set of blocks, we discard hidden states i.e. KV-cache that are no longer used and append newly generated KV-cache to the memory. It can be easily proved that the number of block KV-cache retained in memory during the process is always $\leq w + n$. Assume the space needed by the model when generating a single block is $M_1$, the space for one block’s KV-cache is $M_2$, and other essential space consumption (such as storing the raw input image) is $C$, then the maximum space usage of the inference process is $n^2M_1 + (w+n)M_2 + C$. When $n$ is much smaller than $w$, the memory consumption is directly proportional to $w$. If $w$ is bigger than $h$, we can easily change the trajectory of generation to column-major.

In practical terms, despite the total FLOPs of image generation remaining constant for various values of n, due to the overhead such as operator initialization time and memory allocation time, the generation time decreases when $n$ increases. Therefore, it’s optimal to choose the largest $n$ allowed by the memory limitation.

## 2.2 Basic Model Architecture

![](images/4e249d7b0a3ac459d6eb054b08e163483f7e105f3bcfa57ee2be60f8f1000c71.webp)

Figure 4: (Left) Overall architecture of Inf-DiT. (Right) The inner structure of Inf-DiT block. We do not depict the Layernorm that originally existed in the DiT for simplicity.

Figure 4 provides an overview of our model, Inf-DiT’s architecture. The model uses a similar backbone as DiT \[17\], which applies Vision Transformer (ViT) \[6\] to diffusion models and proves its efficacy and scalability. In addition to its superior performance, compared to convolution-based architectures such as UNet\[22\], DiT solely utilizes attention as the mechanism of interaction among patches, which can conveniently implement unidirectional block attention. To adapt to unidirectional block attention and enhance the performance of upsampling, we make several modifications and optimizations detailed as follows.

### 2.2.1 Model input

Inf-DiT first partitions input images into multiple non-overlapping *blocks*, which are further divided into *patches* with a side length equal to the *patch size*. Unlike DiT, considering the compression loss such as color shifting and detail loss, the patchifying of Inf-DiT is conducted in **RGB pixel space** instead of latent space. In the case of super-resolution by $f$ times, Inf-DiT first upsamples the low-resolution RGB image condition by a factor of $f$, then concatenates it with the diffusion’s noised input on the feature dimension before feeding it to the model.

### 2.2.2 Position Encoding

Unlike UNet-based diffusion models\[21\] that can perceive positional relationships through convolution operations, all operations including self-attention, FFN in transformers are permutation invariant functions. Therefore, transformer-based models require auxiliary input of explicit positional information to learn the relationships among patches. As recent research in LLMs has shown that relative positional encoding is more effective in capturing word position relevance compared to absolute positional encoding, we refer to the design of Rotary Positional Encoding (RoPE) \[28\], which performs well in the long context generation, and adapt it into two-dimensional form for image generation. Specifically, we divide channels of hidden states in half, one for encoding the x-coordinate and the other for the y-coordinate, and apply RoPE in both halves. We create a sufficiently large rope positional encoding table to ensure it meets the requirements during generation. To ensure all parts of the positional encoding table can be seen by the model during training, we employ the *Random Starting Point*: For each training image, we randomly assign a position $(x,y)$ for the top-left corner of the image, instead of the default $(0,0)$.

In addition, considering the difference in interactions within the same block and between different blocks, we additionally introduce block-level relative position encoding $\bm{P}_{1\sim4}$, which assigns a distinct learnable embedding based on the relative position before attention.

## 2.3 Global and Local Consistency

### 2.3.1 Global Consistency with CLIP Image Embedding

The global semantic information within low-resolution (LR) images, such as artistic style and object material, plays a crucial role during upsampling. However, compared to text-to-image generation models, the upsampling model has an additional task: understanding and analyzing the semantic information of LR images, which significantly increases the model’s burden. This is particularly challenging when training without text data, as high-resolution images rarely have high-quality paired texts, making these aspects difficult for the model.

Inspired by DALL·E2 \[20\], we utilize the image encoder from pre-trained CLIP \[19\] to extract image embedding $I_{LR}$ from low-resolution images, which we refer to as *Semantic Input*. Since CLIP is trained on massive image-text pairs from the Internet, its image encoder can effectively extract global information from low-resolution images. We add the global semantic embedding to the time embedding of the diffusion transformer and input it into each layer, enabling the model to learn directly from high-level semantic information.

Another interesting advantage of global semantic embedding is that, using the aligned image-text latent space in CLIP, *we can use text to guide the direction of generation, even if our model has not been trained on any image-text pairs*. Given a positive prompt $C_{pos}$ and a negative prompt $C_{neg}$, we can update our image embedding: $$\begin{align}
\tilde{\bm{I}}_{LR} = \text{norm}(\bm{I}_{LR} + \alpha(\text{TextEnc}(C_{pos}) - \text{TextEnc}(C_{neg}))) ,
\end{align}$$ where $\alpha$ can control the intensity of the guidance. During inference, we can simply use $\Tilde{\bm{I}}_{LR}$ in place of $\bm{I}_{LR}$ as the global semantic embedding to conduct the control. For example, to get a more clear result set, $C_{pos}=\text{``}clear\text{''}$ and $C_{neg} =\text{``}blur\text{''}$ sometimes help.

### 2.3.2 Local Consistency with Nearby LR Cross Attention

Although concatenating the LR image with noised input already provides a good inductive bias for models to learn the local correspondence between LR and HR images, there can still be continuity issues. The reason is that, there are several possibilities of upsampling for a given LR block, which require analysis in conjunction with several nearby LR blocks to select one solution. Assume that the upsampling is only performed based on the LR blocks to its left and above, it may select an HR generation solution that conflicts with the LR block to the right and below. Then when upsampling the LR block to the right, if the model considers conforming to its corresponding LR block more important than being continuous with the block to the left, a HR block discontinuous with previous blocks would be generated. A naive solution is to input the entire LR image to every block, but it’s too costly when the resolution of LR image is also big.

To handle this problem, we introduce Nearby LR Cross Attention. In the first layer of the transformer, each block conducts cross-attention on the surrounding $3 \times 3$ LR blocks to capture nearby LR information. Our experiments show that this approach significantly reduces the probability of generating discontinuous images. It is worth noting that this operation will not change our inference process since the entire LR image is known before generation.

We further devise techniques including continuity class-free guidance, LR-based noise initialization, QK Normalization, etc., which are elaborated in detail in the Sec. A.

# 3 Experiments

In this section, we first introduce the detailed training process of Inf-DiT, then comprehensively evaluate Inf-DiT by both machine and human evaluation. The results show that Inf-DiT surpasses all baselines, excelling in both ultra-high-resolution image generation and upsampling tasks. Finally, we conduct ablation studies to validate the effectiveness of our design.

width=,center

| **Method** | $2048 \times 2048$ | $4096 \times 4096$ | **Mean** $\downarrow$ |  |  |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-5 | FID $\downarrow$ | FID$_{\text{crop}}$ $\downarrow$ | FID $\downarrow$ | FID$_{\text{crop}}$ $\downarrow$ |  |
| Direct Inference | $92.2$ | $92.3$ | OOM | OOM | $92.3$ |
| MultiDiffusion | $99.7$ | $109.3$ | OOM | OOM | $104.5$ |
| SDXL+BSRGAN | $\underline{66.3}$ | $81.7$ | $\textbf{66.0}$ | $85.0$ | $74.8$ |
| ScaleCrafter | $79.9$ | $95.5$ | $115.1$ | $153.3$ | $111.0$ |
| DemoFusion | $67.5$ | $\underline{72.0}$ | $70.8$ | $\underline{82.6}$ | $\underline{73.2}$ |
| SDXL+Inf-DiT(Ours) | $\textbf{66.0}$ | $\textbf{71.9}$ | $\underline{67.0}$ | $\textbf{76.2}$ | $\textbf{70.3}$ |

width=,center

| **Setting** | **Method** | FID $\downarrow$ | FID$_{\text{crop}}$ $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ |
|:--:|:--:|:--:|:--:|:--:|:--:|
| Variable resolution | BSRGAN | 35.0 | 143.2 | 25.9 | 0.73 |
|  | Real-ESRGAN | 35.5 | 127.6 | 25.2 | 0.72 |
|  | Inf-DiT(Ours) | **20.2** | **76.5** | **26.3** | **0.74** |
| Fix resolution (512x512) | StableSR | 74.8 | 112.6 | 22.0 | 0.60 |
|  | Inf-DiT(Ours) | **38.6** | **83.3** | **24.6** | **0.67** |
| Fix resolution (256x256) | LDM | 152.6 | \- | 23.9 | 0.66 |
|  | Inf-DiT(Ours) | **86.8** | \- | **24.6** | **0.67** |

## 3.1 Training Details

### 3.1.1 Datasets

Our dataset comprises a subset of LAION-5B\[25\] with a resolution higher than $1024\times1024$ and aesthetic score higher than 5, and 100 thousand high-resolution wallpapers from the Internet. Following the previous works\[23, 20, 30\], we use fixed-size image crops of $512 \times 512$ resolution during training. Since upsampling can be conducted with local information only, it can be directly employed at higher resolution during inference, which is not easy for most generation models.

### 3.1.2 Data Processing

Since the images generated by diffusion models often contain residual noise and various detail inaccuracies, it becomes crucial to enhance the robustness of the upsampling model to address these issues. We adopt the approach similar to Real-ESRGAN\[30\] to perform a variety of degradation on low-resolution input images within the training data.

When processing training images with a resolution higher than 512, there are two alternative methods: directly performing a random crop, or resizing the shorter side to 512 before performing a random crop. While the direct cropping method preserves high-frequency features in high-resolution images, the resize-then-crop method avoids frequently cropping out areas with a single color background, which is detrimental to the model’s convergence. Therefore, in practice, we randomly select from these two processing methods to crop training images.

### 3.1.3 Training settings

During training, We set $block \ size=128$ and $patch\  size=4$, which means every training image is divided into $4\times4$ blocks and every block has $32\times 32$ patches. We employ the framework of EDM\[15\] for training, and set the upsampling factor to $4 \times$. Because the upsampling task is more concerned with the high-frequency details of images, we adjusted the mean and std of training noise distribution to $-1.0$ and $1.4$. To address overflow problem during training, we employed BF16 format due to its broader numerical range. Our CLIP model is a ViT-L/16 pre-trained on Datacomp dataset\[13\]. Since the CLIP can only process images with $224 \times 224$ resolution, we first resize LR images to $224 \times 224$ and then input them to CLIP. Other hyperparameters are listed in the Sec. A.

![](images/629596a998ba7dc7dcafcd82ef953bdb8e39bfdbdecbc5623a94ef7ca2060718.webp)

![](images/427d24e9e20110fd2fc550154a4f281d775ac8ef6f9a6a79672ae8d7499a8e8b.webp)

![](images/47bc4b2e3ecfb5ea732bb3afba0111e8b526a67588d72ef0d601ecc83a4d35c9.webp)

![](images/3b33f4673875157b191404d3ae277dfd1916bb8ea52bc173fccda6aedc7acef5.webp)

![](images/841e51051e220340fd098333a50bbe7cb62be683abe6882bcecfd900bbc27e5b.webp)

![](images/1d4370284e37ece506d435ae1d50adb63917ed938241df9c98400e6d975d26db.webp)

![](images/c0d5ddcc5ce0952bb75c8733ad4db0f1dc917c82490d909632c1ee6b84454251.webp)

![](images/268e43e294bf4508fbf9d47262c090164f927fd313c3e8afa215689ff4a08f72.webp)

![](images/8f4ab5029be0d4398893a6aebafff0e3fe19699a31f583cfa94150603ab8ccc9.webp)

![](images/facb9ff0d6367237c8da97c06a88ee3248450d082c04fab2519acce7ecc6808d.webp)

![](images/5d16c8f337315d3461435115b0870b677a2fff5e254010bfbf6de3d1a76a038d.webp)

![](images/30c906d891e15ada7285efc5f95813ceafaf573739de09ad4b94e12338d41308.webp)

![](images/cd67b93390fb9852d908c707e4a8ef6494aa9b5fe1bc2cf9287ed70f6f634f91.webp)

![](images/39982a47617d565b2cb093ed089165eae6a790a2905cc4042d0fc6a479f6f822.webp)

![](images/03793cbdea84be0cb1b28c2d07d0f96e8277a02e0a3fd139d118bfaf87db032e.webp)

![](images/229c61865563102750610ecd5e36a84e58b6da7d72fad465d72cccfe688fc68e.webp)

![](images/7c3edacc14481d1dcecbe9e8434cc1323ee9749124e43a5d991630eb82f4781d.webp)

![](images/42406ac87a4f13935c62b189b05aec8b5b5d93a58735500b6c38de0749ec6e19.webp)

![](images/c796969334651caf4ac4757b342eddcbed341df0153656d978e7e29b7b892872.webp)

![](images/c03a35b69300b045d04697c2a6acf996e595363332d0127d5eb855cbc80e8418.webp)

![](images/b6fb62ff662ac0606fc88c1a3e9a50a760de358132f64b8100613104e5452cb9.webp)

![](images/d2a84f091c8f10d8afb5ad45ac48e499fb0e7748b5f91b1a92755dda56a70ee2.webp)

![](images/f3abfc465e342d177cf03314aee5120510e24793ddf06df51d2ef2cf9fefe989.webp)

![](images/ec239b7b970551324892dc3f565de700b06da546a98d53ad2136d0dbbfbebf2a.webp)

<figcaption>Figure 5: Qualitative comparison of different methods in detail at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2048</mn><mo>×</mo><mn>2048</mn></mrow><annotation encoding="application/x-tex">2048\times2048</annotation></semantics></math> resolution</figcaption>
</figure>

![](images/66a0046131cce4feda0d45c394f9f46bf7f210940eba016a88355bd64efaa60b.webp)

![](images/7d301944aca497ec6458c0a6563a9f1d3aa3425944beefa3c9bfb21aba26c713.webp)

![](images/40f4c5c09d22a0add1cd769836604854b56eab0202422138810517c4dfd7a29a.webp)

![](images/efaad06a227d7e5770df76c8e51c878dfd76340fd79f75d1a77d1e7df96534e0.webp)

![](images/5ace6c373559697238253d960adaa083aefca41f4b1ddbc0d77b89eebaf296e9.webp)

![](images/15b4f5aba800c82475911a200d722a36510fc156debc9edc57f768a4f6b9aa5b.webp)

![](images/21577cbde50315bb896f6d32091ce6b3fbe9c712c86918ab1d1de83ef18127a7.webp)

![](images/a827be2bfb2325991cb8ee2f489d53da3f64050918cc3ee47545a5c1a6e09b31.webp)

![](images/6bbce31bad9a10b7ba7ec0a12a7c6f2810b2f2d9520c3c333a60c3851ca876b8.webp)

![](images/ed8a7ec525c4876e986aee9a524e2a870ed9cff4b09d4bcb287285c20b3139f9.webp)

![](images/6ce7efbc836b9a09b801f933db1c5ab53f567c9b427a10969ac8ab0ae40a4e49.webp)

![](images/d59654ce863d60f66cd8e551c60e5656c478d0fe80c8f6e3a0a3d62b66268c0a.webp)

![](images/769fc8617b58aa84d54a5db4996d5f8e076140896985e72cc19965c54922fcd1.webp)

![](images/fddef4d49580ffd98dd20ed9509b5644a2365e6f9c11d60be93b7d798bac006a.webp)

![](images/cfb06d5d2d1d7c0b4cb360bd76dbe7ff894fdd907449c56ec905fb293a5e79d6.webp)

![](images/da2639ecceca28d7a308cec70b6f72f3b1ba5506e114e0f2cf818aaccfa8bf4c.webp)

![](images/7fc1221c18b82125c22da21de9d5a0466acec87daf583fa910f733e3c052f3dd.webp)

![](images/1053d3a826912de885c363fa4755493273db001861a7bf8261e0f61df49869c5.webp)

![](images/ce286cd7ea846eac5de8d61b3e75ac7dc62a5dc064ae38bc706a3c397d00f407.webp)

![](images/f9816aea556d70ec8103362e8fae9550115068ce0dc925658d7aee4cc43c3e9f.webp)

<figcaption>Figure 6: <span>Qualitative comparison of different methods in detail at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>4096</mn><mo>×</mo><mn>4096</mn></mrow><annotation encoding="application/x-tex">4096\times4096</annotation></semantics></math> resolution</span></figcaption>
</figure>

## 3.2 Machine Evaluation

In this part, we conduct quantitative comparisons of Inf-DiT against state-of-the-art methodologies on ultra-high-resolution image generation tasks. The baselines encompass two main categories of high-resolution generation: 1. Direct high-resolution image generation, including Direct Inference of SDXL\[18\], MultiDiffusion \[2\], ScaleCrafter \[9\], and 2. High-resolution image generation based on super-resolution techniques, including BSRGAN \[33\], DemoFusion \[7\]. We employ the FID (Fréchet Inception Distance) \[10\] to evaluate the quality of ultra-high-resolution generation, which is widely used to evaluate the perceptual quality of images in image generation tasks \[21, 17, 23\]. To further validate the super-resolution ability of our model, we additionally benchmark it against renowned super-resolution models over classic super-resolution tasks.

### 3.2.1 Ultra-High-Resolution Generation

We use the test set of HPDv2\[31\] for evaluation. It contains 3200 prompts and is divided into four categories: “Animation”, “Concept-art”, “Painting”, and “Photo”. This allows for a comprehensive evaluation of the model’s generative capabilities across various domains and styles. We test on two resolutions: $2048^2$ and $4096^2$. For super-resolution-based models, we first use SDXL to generate a $1024^2$ resolution image and upsample it without text. We use $2 \times$ and $4 \times$ versions of BSRGAN for $2048^2$ and $4096^2$ generation, respectively. Although Inf-DiT was trained in a setting with $4 \times$ upsample, we find that it can generalize well at lower upsampling multiples. Therefore, for $2048^2$ generation, we directly resize the LR image from $1024^2$ to $2048^2$ and concatenate it with the noise input. We random samples 3200 images of $2048^2$ and $4096^2$ from LAION-5B as the distribution of real images.

As for the metrics, FID is designed to assess how closely generated images mimic real image distributions, and has become one of the default metrics in evaluating image generation. However, the original implementation of FID needs to downsample the input image to the resolution of $299\times299$ before the feature extraction, which ignores high-resolution details and can be inaccurate in assessing ultra-high-resolution image generation. Therefore, inspired by \[3, 7\], we adopted the idea of $\text{FID}_{\text{crop}}$ and randomly crops $299\times299$ patches from high-resolution images for FID evaluation. Still, we retain the FID metric as it serves as an indicator of overall consistency, which the $\text{FID}_{\text{crop}}$ might overlook.

The results in Table 1 demonstrate that our model achieves state-of-the-art (SOTA) in three out of four metrics and surpasses all competitors in the mean score. This showcases our model’s exceptional ability to generate high-resolution details and harmonious global information. The sole exception is the FID at $4096^2$, where it marginally trail behind BSRGAN by 1.0, but as discussed above, $\text{FID}_{\text{crop}}$ is a more representative metric for high-resolution features and Inf-DiT surpasses BSRGAN on $\text{FID}_{\text{crop}}$ on both $2048^2$ and $4096^2$ resolution. Our model is capable of being applied to all generative models, not just SDXL. Examples of upsampled images from other models are listed in the Sec. C.

### 3.2.2 Super-Resolution

In addition to its ability to generate high-resolution images, Inf-DiT can also be used as a classic super-resolution model. We conduct the evaluation on DIV2k valid dataset\[1\] which contains multiple real-world high-resolution images in different scenarios. Following \[21, 24\], we fix image degradation to bicubic interpolation with $4 \times$ downsampling. Before comparing with fix-resolution models LDM\[21\] and StableSR\[29\], we center-crop specific-sized patches from the high-resolution image as ground truth. Throughout this process, we utilize both perceptual (FID, $\text{FID}_{\text{crop}}$) and fidelity (PSNR, SSIM) metrics to ensure a detailed and comprehensive assessment.

As demonstrated in Table 2, our model achieves state-of-the-art (SOTA) across all metrics. This signifies that, as a super-resolution model, ours not only excels in performing super-resolution at arbitrary scales but also in optimally preserving global and detailed information while restoring results that closely resemble the original images.

## 3.3 Human Evaluation

To further evaluate Inf-DiT and more accurately reflect its generative quality from a human perspective, we conduct a human evaluation. The comparison settings are the same as in Sec. 3.2.1, except that we excluded MultiDiffusion and Direct Inference to their non-competitive results. For each of the four categories, we randomly choose ten comparison sets, each encompassing outputs from four models, culminating in a total of 40 sets that form the human evaluation dataset. To ensure fairness, we randomize the sequence of model outputs in each comparison set. Human evaluators are asked to evaluate models based on three criteria: detail authenticity, global coherence, and consistency with the original low-resolution input. Each evaluator receives 20 sets of images on average. Within each set, evaluators are required to rank the images generated by four models from highest to lowest based on three criteria.

We ultimately collected 3,600 comparisons. As depicted in Fig. 7, our model outperforms the other 3 methods in all the 3 criteria. It is particularly noteworthy that each of the other three models ranks relatively lower on at least one of the three evaluation criteria, while Inf-DiT achieves the highest score on all three criteria: detail authenticity, global coherence, and consistency with low-resolution input. This indicates that our model is the only one capable of excelling in both high-resolution generation and super-resolution tasks simultaneously.

![](images/e584ca6d61e7cf5b129567ae672ecf4c161b30f0c63be5bc0ac3ca8cb7dd3ff0.webp)

Figure 7: Human evaluation results. After participants rank the images from different models, We assign scores from 4 to 1 to models in order and finally calculate the average of all the results. Inf-DiT gets the highest scores in all three categories.

## 3.4 Iterative Upsampling

![](images/6d22e7b185787d42322fa852e38041372d19567c4be123d91da46e1b4984080d.webp)

Figure 8: Generated samples of iterative upsampling. **Top**: Inf-DiT can upsample an image generated by itself several times, and generate details of different frequencies at corresponding resolution. **Bottom**: After failing to generate a pupul at the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mn>128</mn><mn>2</mn></msup><annotation encoding="application/x-tex">128^2</annotation></semantics></math> resolution, it is difficult for subsequent upsampling stages to correct this error.

Since our model can upsample images of arbitrary resolution, it’s a natural idea to test if the model can iteratively upsample images generated by itself. In this study, we experiment on generating a $2048^2$ resolution image from a $32^2$ resolution image , $64 \times$ upscale, through three times of iterative upsampling. Figure 8 illustrates two cases of this process. In the first case, the model successfully produces a high-resolution image after three stages of upsampling. It generates details of different frequencies in different resolution upsampling: the contour of the face, the shape of the eyeball, and individual eyelashes. However, it is hard for the model to correct inaccuracies generated in earlier stages, leading to the accumulation of errors. An example of this issue is demonstrated in the second sample. We leave this problem for our future work.

r0.6

|         Method          |   FID    | $\text{FID}_\text{crop}$ |
|:-----------------------:|:--------:|:------------------------:|
|          Ours           | **66.0** |         **71.9**         |
| w/o Nearby LR Attention |   66.7   |           73.6           |
|   w/o Semantic Input    |   66.2   |           72.8           |
|  Inner Block Attention  |   66.3   |           83.7           |

## 3.5 Ablation Study

We conduct ablation studies of our method on $2048^2$ resolution. We test the model performance on the HPDV2 dataset after separately removing the Global Input and Nearby LR attention. As a result, both the FID and $\text{FID}_{\text{crop}}$ of the model get worse to varying degrees. We also test Inner Block Attention setting, i.e. removing the attention between blocks, and the $\text{FID}_{\text{crop}}$ experiences a significant decline. We list more case studies and analysis in the Sec. B.

# 4 Related Work

## 4.1 Diffusion Image Generation

Diffusion models have emerged as a spotlight in the realm of image generation, boasting an array of groundbreaking advancements in recent years. Initially introduced in 2015\[26\], and further developed through works such as DDPM\[11\] and DDIM\[27\], these models leverage a stochastic diffusion process, conceptualized as a Markov chain, to convert a simple prior distribution, like Gaussian noise, into a complex data distribution. This methodology yield impressive outcomes in terms of the quality and diversity of generated images.

Recent enhancements have markedly elevated the generation capabilities of diffusion models. CDM\[12\] creates a cascade generation pipeline with multistage super-resolution models, which can be applied to large pretrained models\[23, 20\].

The introduction of Latent Diffusion Models (LDMs)\[21, 18\] represents a pivotal extension, incorporating a latent space to boost both efficiency and scalability. Alongside these advancements, there has been significant progress in the optimization of network architectures. The advent of Diffusion Transformers (DiT)\[17\] Replaces U-Net with ViT\[6\] for noise prediction.

## 4.2 Image Super-Resolution

Given a low-resolution (LR) image $I_{LR}$ degraded from high-resolution (HR) observation $I_{HR}$, image super-resolution (SR) aims to reconstruct a HR one $\hat{I}_{HR}$: $I_{LR} = D(I_{HR}; \delta), \quad \hat{I}_{HR} = F(I_{LR}; \theta)$. Here $D$ and $F$ refer to degradation process and the super-resolution model. $\delta$ and $\theta$ represent the parameters.

In recent years, Blind SR has been a major focus: in which the degradation process is unknown and learnable. This perspective has led to the development of effective modeling techniques, such as BSRGAN\[33\] and Real-ESRGAN\[30\].

Recently, diffusion-based SR methods have yielded exciting results. These works focus on finetuning pre-trained text-to-image diffusion models to take advantage of their excellent generative ability. Specifically, DiffBir\[16\] employs ControlNet\[34\] on pre-trained stable-diffusion models, whereas PASD\[32\] enhances it by executing pixel-aware cross-attention. Both approaches have garnered considerable success in fixed resolution super-resolution but cannot be directly used for higher resolution.

## 4.3 Ultra-High-Resolution Image Upsampler

Currently, image generation methods fall short in generating ultra-high-resolution images owing to the constraints of memory and issues with training efficiency. Under these circumstances, MultiDiffusion\[2\] and Mixture of Diffusers\[14\] bind together multiple diffusion generation processes by dividing images into overlapping blocks, processing each separately, and then stitching them together, aiming to maintain continuity between blocks. However, because they only used the local weighted averaging for aggregation, it leads to a low interaction efficiency and makes it difficult to ensure the global consistency of the images.

Given this concern, DemoFusion\[7\] and ScaleCrafter\[9\] adapt dilated policies including dilated sampling and dilated convolution kernels, aiming at acquiring more global information. These methods indeed achieve improvement on a global semantic level without the need for additional training. However, the huge difference between training and generation leads these methods to easily produce illogical images.

# 5 Conclusion

In this work, we observe that the major obstable to generating ultra-high-resolution images is the substantial memory occupied by model hidden states. Based on this, We propose Unidirectional Block Attention mechanism (UniBA) which can lower the space complexity by performing batch generation among blocks. With UniBA, we train Inf-DiT, a $4 \times$ memory-efficient image upsampler which achieves state-of-the-art performance in both generation and super-resolution tasks.

10

Agustsson, E., Timofte, R.: Ntire 2017 challenge on single image super-resolution: Dataset and study. In: Proceedings of the IEEE conference on computer vision and pattern recognition workshops. pp. 126–135 (2017)

Bar-Tal, O., Yariv, L., Lipman, Y., Dekel, T.: Multidiffusion: Fusing diffusion paths for controlled image generation (2023)

Chai, L., Gharbi, M., Shechtman, E., Isola, P., Zhang, R.: Any-resolution training for high-resolution image synthesis. In: European Conference on Computer Vision. pp. 170–188. Springer (2022)

Dai, Z., Yang, Z., Yang, Y., Carbonell, J., Le, Q.V., Salakhutdinov, R.: Transformer-xl: Attentive language models beyond a fixed-length context. arXiv preprint arXiv:1901.02860 (2019)

Dehghani, M., Djolonga, J., Mustafa, B., Padlewski, P., Heek, J., Gilmer, J., Steiner, A.P., Caron, M., Geirhos, R., Alabdulmohsin, I., et al.: Scaling vision transformers to 22 billion parameters. In: International Conference on Machine Learning. pp. 7480–7512. PMLR (2023)

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., et al.: An image is worth 16x16 words: Transformers for image recognition at scale. arXiv preprint arXiv:2010.11929 (2020)

Du, R., Chang, D., Hospedales, T., Song, Y.Z., Ma, Z.: Demofusion: Democratising high-resolution image generation with no \$\$\$. arXiv preprint arXiv:2311.16973 (2023)

Guttenberg, N.: Diffusion with offset noise (2023), <https://www.crosslabs.org/blog/diffusion-with-offset-noise>

He, Y., Yang, S., Chen, H., Cun, X., Xia, M., Zhang, Y., Wang, X., He, R., Chen, Q., Shan, Y.: Scalecrafter: Tuning-free higher-resolution visual generation with diffusion models. In: The Twelfth International Conference on Learning Representations (2023)

Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., Hochreiter, S.: Gans trained by a two time-scale update rule converge to a local nash equilibrium. Advances in neural information processing systems **30** (2017)

Ho, J., Jain, A., Abbeel, P.: Denoising diffusion probabilistic models. Advances in neural information processing systems **33**, 6840–6851 (2020)

Ho, J., Saharia, C., Chan, W., Fleet, D.J., Norouzi, M., Salimans, T.: Cascaded diffusion models for high fidelity image generation. The Journal of Machine Learning Research **23**(1), 2249–2281 (2022)

Ilharco, G., Wortsman, M., Wightman, R., Gordon, C., Carlini, N., Taori, R., Dave, A., Shankar, V., Namkoong, H., Miller, J., Hajishirzi, H., Farhadi, A., Schmidt, L.: Openclip (Jul 2021). , <https://doi.org/10.5281/zenodo.5143773>, if you use this software, please cite it as below.

Jiménez, Á.B.: Mixture of diffusers for scene composition and high resolution image generation. arXiv preprint arXiv:2302.02412 (2023)

Karras, T., Aittala, M., Aila, T., Laine, S.: Elucidating the design space of diffusion-based generative models. Advances in Neural Information Processing Systems **35**, 26565–26577 (2022)

Lin, X., He, J., Chen, Z., Lyu, Z., Fei, B., Dai, B., Ouyang, W., Qiao, Y., Dong, C.: Diffbir: Towards blind image restoration with generative diffusion prior. arXiv preprint arXiv:2308.15070 (2023)

Peebles, W., Xie, S.: Scalable diffusion models with transformers. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 4195–4205 (2023)

Podell, D., English, Z., Lacey, K., Blattmann, A., Dockhorn, T., Müller, J., Penna, J., Rombach, R.: Sdxl: Improving latent diffusion models for high-resolution image synthesis. arXiv preprint arXiv:2307.01952 (2023)

Radford, A., Kim, J.W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., et al.: Learning transferable visual models from natural language supervision. In: International conference on machine learning. pp. 8748–8763. PMLR (2021)

Ramesh, A., Dhariwal, P., Nichol, A., Chu, C., Chen, M.: Hierarchical text-conditional image generation with clip latents. arXiv preprint arXiv:2204.06125 **1**(2),  3 (2022)

Rombach, R., Blattmann, A., Lorenz, D., Esser, P., Ommer, B.: High-resolution image synthesis with latent diffusion models. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 10684–10695 (2022)

Ronneberger, O., Fischer, P., Brox, T.: U-net: Convolutional networks for biomedical image segmentation. In: Medical Image Computing and Computer-Assisted Intervention–MICCAI 2015: 18th International Conference, Munich, Germany, October 5-9, 2015, Proceedings, Part III 18. pp. 234–241. Springer (2015)

Saharia, C., Chan, W., Saxena, S., Li, L., Whang, J., Denton, E.L., Ghasemipour, K., Gontijo Lopes, R., Karagol Ayan, B., Salimans, T., et al.: Photorealistic text-to-image diffusion models with deep language understanding. Advances in Neural Information Processing Systems **35**, 36479–36494 (2022)

Saharia, C., Ho, J., Chan, W., Salimans, T., Fleet, D.J., Norouzi, M.: Image super-resolution via iterative refinement. IEEE Transactions on Pattern Analysis and Machine Intelligence **45**(4), 4713–4726 (2022)

Schuhmann, C., Beaumont, R., Vencu, R., Gordon, C.W., Wightman, R., Cherti, M., Coombes, T., Katta, A., Mullis, C., Wortsman, M., Schramowski, P., Kundurthy, S.R., Crowson, K., Schmidt, L., Kaczmarczyk, R., Jitsev, J.: LAION-5b: An open large-scale dataset for training next generation image-text models. In: Thirty-sixth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (2022), <https://openreview.net/forum?id=M3Y74vmsMcY>

Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N., Ganguli, S.: Deep unsupervised learning using nonequilibrium thermodynamics. In: International conference on machine learning. pp. 2256–2265. PMLR (2015)

Song, J., Meng, C., Ermon, S.: Denoising diffusion implicit models. arXiv preprint arXiv:2010.02502 (2020)

Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., Liu, Y.: Roformer: Enhanced transformer with rotary position embedding. Neurocomputing **568**, 127063 (2024)

Wang, J., Yue, Z., Zhou, S., Chan, K.C., Loy, C.C.: Exploiting diffusion prior for real-world image super-resolution. arXiv preprint arXiv:2305.07015 (2023)

Wang, X., Xie, L., Dong, C., Shan, Y.: Real-esrgan: Training real-world blind super-resolution with pure synthetic data. In: Proceedings of the IEEE/CVF international conference on computer vision. pp. 1905–1914 (2021)

Wu, X., Hao, Y., Sun, K., Chen, Y., Zhu, F., Zhao, R., Li, H.: Human preference score v2: A solid benchmark for evaluating human preferences of text-to-image synthesis. arXiv preprint arXiv:2306.09341 (2023)

Yang, T., Ren, P., Xie, X., Zhang, L.: Pixel-aware stable diffusion for realistic image super-resolution and personalized stylization. arXiv preprint arXiv:2308.14469 (2023)

Zhang, K., Liang, J., Van Gool, L., Timofte, R.: Designing a practical degradation model for deep blind image super-resolution. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 4791–4800 (2021)

Zhang, L., Rao, A., Agrawala, M.: Adding conditional control to text-to-image diffusion models. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 3836–3847 (2023)

# A Implementation Detail

## A.1 Full List of Training Hyperparameters

| Training Hyperparameters of Inf-DiT |      |     |                     |        |     |
|:------------------------------------|:----:|:---:|:--------------------|:------:|:---:|
| Number of Layers                    |  28  |     | Attention heads     |   16   |     |
| Hidden size                         | 1280 |     | Attention head size |   80   |     |
| FFN inner hidden size               | 5120 |     | Dropout             |   0    |     |
| Warmup Steps                        | 10k  |     | Peak Learning Rate  |  1e-4  |     |
| Batch Size                          | 320  |     | Weight Decay        |  1e-4  |     |
| Max Steps                           |  1M  |     | Learning Rate Decay | Linear |     |
| Gradient Clipping                   | 0.1  |     | Adam $\epsilon$     |  1e-8  |     |
| Adam $\beta_1$                      | 0.9  |     | Adam $\beta_2$      | 0.099  |     |

Table 4: Hyperparameters for Inf-DiT Model

## A.2 Efficient Implementation of UniBA

![](images/ce61dd4b10fcd11f9d42ba699ad39daf968693cb50ca3ffc81f8b150366227e4.webp)

Figure 9: Unidirectional Block Attention during whole image input

Figure 10: Pytorch-style code implementation of UniBA.

In Fig. 9 and Fig. 10, we demonstrate the efficient implementation of UniBA, where input contains $n\times n$ blocks. It is particularly noteworthy that for the blocks located in the first row and the first column, the number of blocks they depend on is fewer than three. Due to the property $\text{Attention}(\bm{x}\bm{W}^Q, \bm{y}\bm{W}^K, \bm{y}\bm{W}^V) = \text{Attention}(\bm{x}\bm{W}^Q, [\bm{y}\bm{W}^K, \bm{y}\bm{W}^K,...], [\bm{y}\bm{W}^V, \bm{y}\bm{W}^V,...])$, our approach can correctly handle these situations.

## A.3 Stabilization of Training

Currently, many large diffusion models are trained under FP16 (16-bit precision) to reduce GPU memory and computation time. In practice, however, a sudden increase in loss often occurs after training for several thousand steps. We observe that when the number of patches in a single attention window is too many (e.g. there are 4096 patches with $block\ size=128$ and $patch\ size=4$), the attention score $Q^TK/\sqrt{d}$ can become very large, leading to unstable gradients or even overflow. Drawing on the experience of training large-scale ViT\[5\], we apply QK Normalization, which add an extra LayerNorm to Query and Key vector before multiplication: $$\text{Attention}(Q,K,V) = \text{Softmax}(\frac{LN(Q)LN(K)^T}{\sqrt{d}})V$$

Also, we employed BF16 format during training to further address the issue of overflow due to its broader numerical range.

## A.4 Initial Noise during Inference

Previous experience\[8\] shows that the diffusion modal tends to generate images that are closely aligned with the initial noise, which may lead to color mismatching with the original image during upsampling, e.g. Fig. 11. Fortunately, for the setting of Inf-DiT, there is a natural prior that can control the mean of the initial noise, the LR image. The idea is, to replace the initial noise from $\bm{x}_T \sim \mathcal{N}({0, \sigma_{max}^2\bm{I})}$ to $\bm{x}_T \sim \mathcal{N}({\bm{x}_{LR}, \sigma_{max}^2\bm{I})}$during sampling, where $\bm{x}_{LR}$ is resized low-resolution input. However, this method can sometimes lead to the generated images appearing somewhat blurred just like LR images.

![](images/ef4898d46aab56349ae177957f5714e42c523824779cab7fde8ef83e12569141.webp)

Figure 11: When upsampling an image of pure black, it is observed that the default initial noise may generate blocks of other colors. This issue can be resolved by incorporating LR information into the initial noise.

# B Ablation Study Analysis

In Fig. 12, we demonstrate the results of image generation after the removal of various components. When attention is restricted to individual blocks, there is a noticeable discontinuity between different blocks. The UniBA allows for generating continuous content across blocks, though occasional bad cases may arise. Incorporating cross-attention to LR images can further reduce the probability of discontinuous blocks. Additionally, the removal of semantic input, which corresponds to CLIP image embedding, results in the generation of textures that are mismatched with the global semantics.

![](images/783dcc752dcf4fc4b21bf47d6002feaef2a068a1516324a13fd6849a33e85f38.webp)

Figure 12: Ablation study cases. The first three images separately remove cross-block attention, Semantic Input (CLIP image embedding), and Nearby LR attention.

# C More show cases

## C.1 Results based on different Generation Model

Inf-DiT is capable of performing upsampling on images generated by any generation model, we show more cases here. **Stable Diffusion V2**

![](images/2f73ec5304c1f40f344817bfd41585aff235f497195032d0a1e347b523e63412.webp)

![](images/387e2892c0ba24dfc1e6d9648b9ffd6b417a821ba384c8e229a2267af9764ea5.webp)

![](images/404f89b91d9cecb273ec5eba6113ea897aac62f2be86eaef953c2b681707896c.webp)

![](images/b2361871ffec21528fe97ca285a5f7e55c0b6377196191cbfecc3ce647f76a63.webp)

![](images/492ad66ea53a926fdfd3d0096131e4ba98ded3ae2c382402fca2ba1769842dbf.webp)

<figcaption>Figure 13: Super-resolution applied with Stable Diffusion V2 model: upsampling image to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2048</mn><mo>×</mo><mn>2048</mn></mrow><annotation encoding="application/x-tex">2048\times 2048</annotation></semantics></math>.</figcaption>
</figure>

**DALL-E2**

![](images/aa89daea28c340d422ca0ec45ce5f361355e630738c59bd0b191cec585854765.webp)

![](images/a8596768d2088488c8aad9f82d58a834a1047d328d96674847009a9e9cf01bdb.webp)

![](images/daf0ce9d5551078ca398237e882ac8e6602878905017bccf64d521afb8583ef4.webp)

![](images/72a00473241e9ac83b2fb82abebe0c48657d5d7c07d30bfc3bfa99f292d8e500.webp)

![](images/1f3d0e1057dca700a2c61d7433484debcfc61bc813702e5e2a241a98cfcfc6f3.webp)

<figcaption>Figure 14: Super-resolution applied with DALL-E2 model: upsampling image to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2048</mn><mo>×</mo><mn>2048</mn></mrow><annotation encoding="application/x-tex">2048\times 2048</annotation></semantics></math>. In order to reduce the size of the PDF, this part has been compressed by JPEG. Access the project page to view the original image.</figcaption>
</figure>

**GLIDE**

![](images/30a79b903569ca0cc99eb1855f903f3de81e219133f6f3418b59f926fab5e710.webp)

![](images/0c2d9244064fae80458e74d1151c0a3d9db083bcdf8ba3db8ffce062ef56b837.webp)

![](images/52786ee428b37d1d0e12494af8094f26951e03023d3252762476e1a77792fd10.webp)

![](images/1c282708ba858fa1b3b8eae2f63ea30f2ccb9afae3af23471ce1dbb8bc2b6eb6.webp)

![](images/d07a744e4f07decc0e8daaa6b10987663a4bde44d7dfe25c1eed9f80b4c483b8.webp)

<figcaption>Figure 15: Super-resolution applied with GLIDE model: upsampling image to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1024</mn><mo>×</mo><mn>1024</mn></mrow><annotation encoding="application/x-tex">1024\times 1024</annotation></semantics></math> resolution.</figcaption>
</figure>

## C.2 Super-Resolution Cases

We present several cases to demonstrate the model’s super-resolution capabilities and to compare its performance with other super-resolution models.

![](images/bbd85365193d444cac9c0b4d6741cae9e874abfd56468e708f0d0c5420df334f.webp)

Figure 16: Comparison of super-resolution performance at different resolutions.(**Zoom in** for details). Images are from DIV2K-valid dataset.

# D Human Evalutaion Detail

Here, we provide more details about our user study settings. We adopt WenJuanXing as the evaluation platform. A simple example is shown in Fig. 17. A single evaluator would receive $3\times 20$ questions based on the given image and prompt.

![](images/0c2ad789dc9a963550a9ea020147fe721e381626dfde4f51155eac8024308158.webp)

Figure 17: human evaluation questionnaire.

At the beginning of the survey, we provide clear explanations for the criteria used to evaluate each indicator. And we clarify some easily confusing cases, and also provide examples of bad cases. Evaluators are strongly urged to zoom in on the images before making their assessments.

To better showcase the results of manual evaluations, we conduct a preference analysis on the rankings of our model versus other models across three criteria. The results are visible in Fig. 18, Fig. 19 and Fig. 20. The results show that, on any criterion, evaluators exhibit a strong preference for our model.

![](images/35cd05ce838fa0f0d376ff5fa77d2795ad39891d1c4f34b8216930df1f740f68.webp)

Figure 18: Preference comparison results with ScaleCrafter

![](images/e9bb06ffe00750bb09ccf3907cfb660ae3ebff6484cbcb87ef47bf6bec8e799a.webp)

Figure 19: Preference comparison results with DemoFusion

![](images/0acfb301ea9555114d5e120f47ce94f23b82abe9f8ccd6f411e53679e1d84483.webp)

Figure 20: Preference comparison results with BSRGAN
