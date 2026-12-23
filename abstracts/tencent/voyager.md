# Voyager: Long-Range and World-Consistent Video Diffusion for Explorable 3D Scene Generation

[Official source](https://arxiv.org/abs/2506.04225)

## Introduction

The creation of high-fidelity, explorable 3D scenes that users can navigate seamlessly, powers broad applications ranging from video gaming and film production to robotic simulation. Yet, traditional workflows for constructing such 3D worlds remain bottlenecked by manual effort, requiring painstaking layout design, asset curation, and scene composition. While recent data-driven methods [Liu et al. 2024; Meng et al. 2024; Xiang et al. 2024; Xie et al. 2024; Zhao et al. 2025] have shown promise in generating objects or simple scenes, their ability to scale to complex scenes is limited by the scarcity of high-quality 3D scene data. This gap highlights the need for frameworks that enable scalable generation of user-navigable virtual worlds with 3D consistency.

Recently, a growing number of works [Chen et al. 2025; Gao* et al. 2024; He et al. 2024; Ma et al. 2025; Ren et al. 2025; Wang et al. 2024b; Yu et al. 2024b; Zhou et al. 2025] have explored the use of novel view synthesis (NVS) and video generation as alternative paradigms for world modeling. These methods, while demonstrating impressive capabilities in generating visually appealing and seman- tically rich content, still face several challenges. 1) Long-Range Spatial Inconsistency. Due to the absence of explicit 3D structural grounding, they often struggle to maintain spatial consistency and coherent viewpoint transitions during the generation process, espe- cially when generating videos with long-range camera trajectories. 2) Visual Hallucination. While several works [Chen et al. 2025; Ren et al. 2025] have attempted to leverage 3D conditions to enhance geometric consistency, they typically rely on partial RGB images as guidance, i.e., novel-view images rendered from point clouds reconstructed with input views. However, such representation may introduce significant visual hallucinations in complex scenes, such as the incorrect occlusions in Figure. 2, which may introduce inaccu- rate supervision during training. 3) Post-hoc 3D Reconstruction. While these approaches can synthesize visually satisfying content, post-hoc 3D reconstructions are still required to obtain usable 3D content. This process is time-consuming and inevitably introduces geometric artifacts [Weber et al. 2024], making it inadequate for real-world applications.

To address these challenges, we introduce Voyager, a framework designed to synthesize long-range, world-consistent RGB-D(epth) videos from a single image and user-specified camera trajectories. At the core of Voyager is a novel world-consistent video diffusion that utilizes an expandable world caching mechanism to ensure spatial consistency and avoids visual hallucination. Starting from an

image, we construct an initial world cache by unprojecting it into 3D space with a depth map. This 3D cache is then projected into target camera views to obtain partial RGB-D observations, which guides the diffusion model to maintain coherence with the accumulated world state. Crucially, the generated frames are fed back to update and expand the world cache, creating a closed-loop system that supports arbitrary camera trajectories while maintaining geometric coherence.

Unlike methods [Chen et al. 2025; Ma et al. 2025; Ren et al. 2025; Yu et al. 2024b] relying only on RGB conditioning, Voyager explicitly leverages depth information as a spatial prior, enabling more ac- curate 3D consistency during video generation. By simultaneously generating aligned RGB and depth sequences, our framework sup- ports direct 3D scene reconstruction without requiring additional 3D reconstruction steps like structure-from-motion.

Despite promising performance, diffusion models struggle to gen- erate long videos in a single pass. To enable long-range world exploration, we propose world caching scheme and smooth video sampling for auto-regressive scene extension. Our world cache ac- cumulates and maintains point clouds from all previously gener- ated frames, expanding as video sequences grow. To optimize com- putational efficiency, we design a point culling method to detect and remove redundant points with real-time rendering, minimizing memory overhead. Leveraging cached point clouds as a proxy, we develop a smooth sampling strategy that auto-regressively extends video length while ensuring smooth transitions between clips.

Training such a model requires large-scale videos with accurate camera poses and depth, but existing datasets often lack these an- notations. To address this, we introduce a data engine for scalable video reconstruction that automatically estimates camera poses and metric depth for arbitrary scene videos. With metric depth es- timation, our data engine ensures consistent depth scales across diverse sources, enabling high-quality training data generation. Us- ing this pipeline, we compile a dataset of over 100,000 video clips, combining real-world captures and synthetic Unreal Engine renders. Extensive experiments demonstrate the effectiveness of Voyager in scene video generation and 3D world reconstruction. Benefiting from joint depth modeling, our results in Figure 1 exhibit more coherent geometry, which not only enable direct 3D reconstruction but also support infinite world expansion while preserving the orig- inal spatial layout. Additionally, we explore applications such as 3D generation, video transfer, and depth estimation, further showcasing the potential of Voyager in advancing spatial intelligence.

Our contributions can be summarized as:

• We introduce Voyager, a world-consistent video diffusion model for scene generation. To the best of our knowledge, Voyager is the first video model that jointly generates RGB and depth sequences with given camera trajectories.

• We propose an efficient world caching scheme and auto- regressive video sampling approach, extending Voyager to world reconstruction and infinite world exploration.

• We propose a scalable video data engine for camera and metric depth estimation, with over 100,000 training pairs prepared for the video diffusion model.

![Fig. 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/ed/ed1f01322cd86a6123f60931fee38fdf2050420dd42f76217ba173f6e5d8a7b9.png)

Fig. 1. Voyager is a world-consistent video generation and reconstruction framework. Up: Voyager can generate 3D-consistent scene videos for world exploration following custom camera trajectories. Bottom: Voyager jointly generates aligned depth and RGB video for effective and direct 3D reconstruction.

p. 1

![Fig. 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/5b/5bf5232cb5ba4ed17a70ebd3311e3ff7d1644ea76734872207125fa353bd4461.png)

Fig. 3. Overview of Voyager: Given the input image and camera trajectories, we first render partial RGB images and depth maps for each viewpoint as the condition for video generation. Our world-consistent video diffusion model is trained to generate RGB-D frames simultaneously, thus supporting the direct reconstruction of the 3D world. The projected points are store in our world cache efficiently, which can be rendered as condition for the next round generation.

p. 4

![Fig. 4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/b8/b8a80ccb95171a4f92d8d49273e1ae11aa4ef93988b6910da864d257e283ace9.png)

Fig. 4. Qualitative results on video generation. Compared to the baselines, our model can generate a more reasonable unseen region and meanwhile preserve the content in the input view.

p. 6

![Fig. 5](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/fb/fb4879472b983eec2048b21529d9d836bbf54a0365a6c0ad2c2ecfa47261de73.png)

Fig. 5. Qualitative results on Gaussian Splatting reconstruction. Our results present much more details than the compared baselines.

p. 7
