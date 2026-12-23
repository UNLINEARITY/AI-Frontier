# WorldMirror: Universal 3D World Reconstruction with Any-Prior Prompting

[Official source](https://arxiv.org/abs/2510.10726)

## Abstract

We present WorldMirror, a unified feed-forward model for comprehensive 3D geometric predic- tion tasks. Unlike existing methods constrained to image-only inputs or customized for a specific task, our framework flexibly integrates diverse ge- ometric priors, including camera poses, intrinsics, and depth maps, while simultaneously generating multiple 3D representations: dense point clouds, multi-view depth maps, camera parameters, surface normals, and 3D Gaussians. Remarkably, prior injection yields universal gains across all tasks, suggesting that input flexibility and multi-task prediction are mutually reinforcing. WorldMirror achieves state-of-the-art perfor- mance across diverse benchmarks from camera, point map, depth, and surface normal estimation

to novel view synthesis, while maintaining the efficiency of feed-forward inference. Code and model weights are publicly available at https://github.com/Tencent-Hunyuan /HunyuanWorld-Mirror.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/82/826702b2354fcee858c5bcfe06cb95faa5170e0666ca7358c0b61031ed9c7fb1.png)

Figure 1. WorldMirror is a feed-forward 3D reconstruction model that takes images with optional priors (depth, intrinsics, poses) and produces point clouds, 3DGS, cameras, depth, and normals in seconds.

p. 1

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/73/7357d30711917fc38d866314c849cb75eefeca68b5adf111345dcf34623e48ba.png)

Figure 2. Overview of WorldMirror. Our framework employs Multi-modal Tokenization to encode all inputs (images, optional priors including intrinsics, camera poses, and depth maps) into a unified token sequence. The merged tokens are processed by a transformer backbone and decoded by Unified Spatial Prediction heads to produce comprehensive 3D outputs, including point maps, camera poses, depth maps, surface normals, and 3D Gaussians.

p. 3

![Figure 5](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/1c/1cb6ef87460f7e73e508c73dac9da031dd372cb0984d93478708797dfb861e5a.png)

Figure 5. Comparison with Pow3R and MapAnything under different prior conditions. Results are averaged on 7-Scenes, NRGBD, and DTU datasets. Pow3R (pro) refers to the original Pow3R with Procrustes alignment.

p. 7

![Figure 6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/4c/4cd2bfd10ae91400a22b4d48a7bb7dd1ab7b0d27ee7132d7d5e6c144fb39a28e.png)

Figure 6. Geometric Priors Unlock Enhanced Scene Reconstruction of WorldMirror. (Top) Camera poses help the model to capture relative view positions accurately. (Middle) Calibrated intrinsic enhances the reconstruction by enabling precise projection modeling and geometry alignment. (Bottom) Depth guidance enables the network to better handle unusual geometric configurations.

p. 7
