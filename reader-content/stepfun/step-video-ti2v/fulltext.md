---
id: stepfun:step-video-ti2v
title: Step-Video-TI2V Technical Report: A State-of-the-Art Text-Driven Image-to-Video Generation Model
source_url: https://arxiv.org/abs/2503.11251v1
source_sha256: 840bd9d252ce84d9eb7c665f5ffdd4609932ceb62c0918f0a3e7bc8aac99a4ca
arxiv_id: 2503.11251
arxiv_version: v1
arxiv_eprint_sha256: 76ea47165a03c81aefacf0350f8bb3cf208ac6aab90c74ff3b7e1c0a2abda076
arxiv_main_tex: main.tex
---
# Step-Video-TI2V Technical Report: A State-of-the-Art Text-Driven Image-to-Video Generation Model

Step-Video Team\
StepFun

**Abstract**

We present **Step-Video-TI2V**, a state-of-the-art text-driven image-to-video generation model with 30B parameters, capable of generating videos up to 102 frames based on both text and image inputs. We build **Step-Video-TI2V-Eval** as a new benchmark for the text-driven image-to-video task and compare Step-Video-TI2V with open-source and commercial TI2V engines using this dataset. Experimental results demonstrate the state-of-the-art performance of Step-Video-TI2V in the image-to-video generation task. Both Step-Video-TI2V and Step-Video-TI2V-Eval are available at [https://github.com/stepfun-ai/Step-Video-TI2V](#https://github.com/stepfun-ai/Step-Video-TI2V).

# 1 Introduction

Text-driven image-to-video (TI2V) models are favored by video content creators because they offer greater control compared to text-to-video (T2V) models. Existing commercial video generation engines like Gen-3 \[1\], Kling \[2\] and Hailuo \[3\] offer this capability to users. Recently, open-source TI2V models like HunyuanVideo-I2V \[4\] and Wan2.1 \[5\] have also been released.

In this report, we introduce Step-Video-TI2V, a new state-of-the-art TI2V model. Instead of training it from scratch, we continue the pre-training of the recently released Step-Video-T2V \[6\], adapting it for the image-to-video generation task. To evaluate the performance of different TI2V models, we build Step-Video-TI2V-Eval as a new benchmark dataset for the TI2V task. We compare Step-Video-TI2V with open-source and commercial TI2V engines on the benchmark, demonstrating its state-of-the-art performance in image-to-video generation.

Our contributions are four-fold. First, Step-Video-TI2V is a powerful open-source TI2V model with the largest model size to date. Second, it enables explicit control over the motion dynamics of generated videos, providing users with greater flexibility. Third, it excels in the anime-style TI2V task due to the training data composition. Fourth, we introduce a new benchmark dataset specifically designed for the TI2V task, fostering future research and evaluation in this domain.

# 2 Model

![](images/fdac421201a7a1b68182f0dc634268477b5ed562611b7879a9db17864b63236d.webp)

Figure 1: Overview of Step-Video-TI2V. Based on the pre-trained T2V model, we introduce two key modifications: Image Conditioning and Motion Conditioning. These enhancements enable video generation from a given image while allowing users to adjust the dynamic level of the output video.

## 2.1 TI2V Framework

Rather than pre-training from scratch, we train Step-Video-TI2V based on Step-Video-T2V \[6\], a 30B-parameter open-source text-to-video model. To incorporate the image condition as the first frame of the generated video, we encode it into latent representations using Step-Video-T2V’s Video-VAE and concatenate them along the channel dimension of the video latent (§2.2). Additionally, we introduce a motion score condition, enabling users to control the dynamic level of the video generated from the image condition (§2.3). Figure 1 shows an overview of our framework, highlighting these two modifications to the pre-trained T2V model. The details of Image Conditioning and Motion Conditioning are elaborated in §2.2 and §2.3, respectively.

## 2.2 Image Conditioning

Given an image condition of shape $[1, 3, h, w]$ (representing the number of frames, channels, height, and width), we first add random Gaussian noise to obtain a noise-augmented conditional image  \[7, 8\] and project it into latent space representation $\mathbf{Z}_{c}\in \mathbb{R}^{1\times c\times h'\times w'}$ using the Video-VAE in Step-Video-T2V.

We then concatenate $\mathbf{Z}_{c}$ along the channel dimension of the video latent $\mathbf{Z}_{v} \in \mathbb{R}^{f'\times c\times h'\times w'}$. To ensure compatibility with the video latent frames, we apply zero padding of shape $[f'-1, c, h', w']$ to $\mathbf{Z}_{c}$. The final latent input of DiT is ${\mathbf{Z}_{t}=[\mathbf{Z}_{v};\mathbf{Z}_{c}]\in \mathbb{R}^{f'\times 2c\times h'\times w'}}$. Thus, the channel of the corresponding patch embedding module in DiT is extended to $2c$.

## 2.3 Motion Conditioning

Existing open-source TI2V models generate videos directly from input text and images. However, most video generation models encounter stability issues—some generated videos exhibit high motion dynamics but contain artifacts, while others are more stable but have low motion dynamics. To balance motion dynamics and stability while providing users with control, we introduce motion embedding, enabling explicit control over the motion dynamics of the generated videos.

To incorporate motion scores into training, we use OpenCV \[9\] to compute optical flow between video frames. Frames are sampled at 12-frame intervals, converted to grayscale, and their flow magnitudes are extracted. The highest values are selected, and the mean magnitude of the selected values is used to generate motion embeddings. In the adaptive layer normalization (AdaLN-Single) process, an additional conditional MLP block embeds the motion score, which is then combined with the embedded timestep. During inference, the motion score is set by the user as a hyperparameter, allowing direct control over the level of motion dynamics.

# 3 Benchmark

## 3.1 Dataset

| **Category** | **Fine-grained Types and Statistics** |
|:--:|:---|
| **Real-world** | **I2V Subject** (62), **I2V Background** (14), and **Camera Motion** (11) |
|  | **Dynamic and Artistic Elements**: |
|  | Surreal imagery (21), Musical performance (14), Artistic photography (10), Sports (39), Calligraphy and Painting (7) |
| **Anime-style** | **I2V Subject** (19), **I2V Background** (25), and **Action** (13) |
|  | **Anime Style**: |
|  | 3D anime (3), Flat design (5), Illustrated characters (3), Abstract backgrounds (3), Children’s drawings (5), Storybook illustrations (14), Mechanical (3), Graphic design (3), Modern aesthetics (6), Line art (2), Pixel art (2), Colored sketch (1) |
|  | **Color Aesthetic**: |
|  | High saturation (4), High contrast (3), Ink neon (4), Black background & colored lines (2) |

Table 1: Category and Statistics of Step-Video-TI2V-Eval. The corresponding number of instances is indicated in parentheses for each category.

We build Step-Video-TI2V-Eval, a new benchmark designed for the text-driven image-to-video generation task. The dataset comprises 178 real-world and 120 anime-style prompt-image pairs, ensuring broad coverage of diverse user scenarios. To achieve comprehensive representation, we developed a fine-grained schema for data collection in both categories.

Expanding on prior work \[10\], which categorized **I2V Subject**, **I2V Background**, **Action** and **Camera Motion**, we further structured the dataset based on category-specific attributes. For real-world scenes, we incorporated **Dynamic and Artistic Elements** (e.g., surreal imagery and musical performances). For anime-style scenes, we categorized samples by **Anime Style** (e.g., 3D anime, children’s illustrations) and **Color Aesthetic** (e.g., ink-based designs, high saturation). A detailed dataset distribution is provided in Table 1.

To ensure high-quality prompts, human annotators crafted test descriptions for each image, specifying **object motion** and **camera movements** expected in the generated videos.

## 3.2 Evaluation Metric

We designed three evaluation dimensions to compare the performance of two given TI2V models. Annotators are instructed to label the results as "Win-Tie-Loss" for each dimension.

- **Instruction Adherence**: This dimension assesses whether the models generate actions, camera movements, objects, expressions, and effects as specified in the input instructions. Penalties should be applied if the generated video contains incorrect camera movements, fails to execute the instructed motion or exhibits only minimal movement (e.g., remains static or resembles a slideshow), or omits elements described in the instructions. If neither model is clearly superior, a "Tie" should be assigned.

- **Subject and Background Consistency**: This dimension evaluates whether the generated videos maintain consistency with the input image in terms of subject and background. Penalties should be applied if the subject or background undergoes significant style changes, if scene transitions occur without being specified in the input instructions, or if facial consistency varies significantly. If neither model is clearly superior, a "Tie" should be assigned.

- **Adherence to Physical Laws**: This dimension examines how well the models handle multi-object interactions, motion realism, lighting, and collisions. Penalties should be applied if elements such as human bodies, animals, objects, or backgrounds exhibit distortions or unnatural deformations. If neither model is clearly superior, a "Tie" should be assigned.

# 4 Experiments

## 4.1 Training Data

We constructed a TI2V dataset comprising 5M text-image-video triples and continued training Step-Video-T2V based on it. This dataset was carefully filtered to ensure balanced motion dynamics, strong visual aesthetics, diverse concepts, accurate captions, and seamless scene continuity. Due to the initial design of the model, **over $80\%$ of the training data consists of anime-style videos** and **only anime-style data were used in the first half of the training stage**. These factors significantly enhance our model’s performance in this category but simultaneously reduce its effectiveness on real-world-style videos (see results list in Table 2).

To enable motion control, we extracted motion scores for all videos in the training data and set thresholds to filter out videos with excessively high or low motion. We integrated the motion score into our model, as described in §2.3. Additionally, we fine-tuned our in-house video captioning model for the TI2V task, focusing primarily on **describing the motion dynamics of objects and camera movements**. For example, captions like "*a flock of birds flying over a tree at sunset, camera pans left*" provide detailed motion context to the TI2V task.

## 4.2 Evaluation Result

### 4.2.1 Evaluation on Step-Video-TI2V-Eval

We compare Step-Video-TI2V with two recently released open-source TI2V models, OSTopA and OSTopB, as well as two close-source commercial TI2V models, CSTopC and CSTopD. All these four models originate from China.

| Evaluation Dimension | Domain | vs. OSTopA | vs. OSTopB | vs. CSTopC | vs. CSTopD |
|:--:|:--:|:--:|:--:|:--:|:--:|
| Instruction Adherence | Real | 37-63-79 |  | 41-46-73 |  |
|  | Anime | 40-35-44 |  |  |  |
| Subject and Background Consistency | Real |  | 43-71-64 | 45-65-50 | 36-77-47 |
|  | Anime |  |  | 29-62-43 |  |
| Adherence to Physical Laws | Real |  |  | 58-33-69 |  |
|  | Anime |  |  |  |  |
| Total Score |  |  |  | 303-258-321 |  |

Table 2: Comparison with baseline TI2V models using Step-Video-TI2V-Eval. 4 prompts were rejected by CSTopC. 15 prompts were rejected by CSTopD.

Generally, Step-Video-TI2V achieves state-of-the-art performance on the total score across the three evaluation dimensions in Step-Video-TI2V-Eval, either outperforming or matching leading open-source and closed-source commercial TI2V models.

Specially, Step-Video-TI2V performs worse in the Instruction Adherence dimension compared to OSTopA and CSTopC, primarily due to the limited inclusion of real-world-style training data during the training phase. We will continue refining Step-Video-TI2V with more balanced training data and release an improved checkpoint in the near future. We also observed that Step-Video-TI2V performs exceptionally well on test cases with camera movement requirements, thanks to the strong performance of our video captioning model in accurately describing camera movements in videos.

### 4.2.2 Evaluation on VBench-I2V

VBench \[10\] is a comprehensive benchmark suite that deconstructs “video generation quality” into specific, hierarchical, and disentangled dimensions, each with tailored prompts and evaluation methods. We utilize the VBench-I2V benchmark to assess the performance of Step-Video-TI2V alongside other TI2V models.

Evaluation results are listed in Table 3, which show that Step-Video-TI2V achieves state-of-the-art results on VBench-I2V, comparing to the two latest released TI2V models. Due to the simpler motion complexity of VBench-I2V compared to Step-Video-TI2V, the issue of instruction adherence is less pronounced in this benchmark. We also presented two results of Step-Video-TI2V, with the motion set to 5 and 10, respectively. As expected, this mechanism effectively balances the motion dynamics and stability (or consistency) of the generated videos.

| Scores | Step-Video-TI2V (motion=10) | Step-Video-TI2V (motion=5) | OSTopA | OSTopB |
|:--:|:--:|:--:|:--:|:--:|
| Total Score |  | 87.80 | 87.49 | 86.77 |
| I2V Score | 95.11 |  | 94.63 | 93.25 |
| Video-Text Camera Motion | 48.15 |  | 29.58 | 46.45 |
| Video-Image Subject Consistency | 97.44 |  | 97.73 | 95.88 |
| Video-Image Background Consistency | 98.45 | 98.63 |  | 96.47 |
| Quality Score |  | 80.11 | 80.36 | 80.28 |
| Subject Consistency | 95.62 | 96.02 | 94.52 |  |
| Background Consistency | 96.92 | 97.06 | 96.47 |  |
| Motion Smoothness | 99.08 |  | 98.09 | 99.10 |
| Dynamic Degree | 48.78 | 36.58 |  | 38.13 |
| Aesthetic Quality | 61.74 |  | 61.04 | 61.82 |
| Imaging Quality | 70.17 | 70.43 |  | 70.82 |

Table 3: Comparison with two open-source TI2V models using VBench-I2V.

# 5 Conclusion

In this work, we introduce Step-Video-TI2V, an open-source model that achieves state-of-the-art performance on the TI2V task. Our model offers explicit control over motion dynamics, providing users with enhanced flexibility in video generation. It also excels in the anime-style TI2V task, owing to the specific composition of the training data. To advance the field further, we present a new benchmark dataset tailored for the TI2V task, laying the groundwork for future research and evaluation. We hope our contributions will drive innovation in video generation and empower the broader research and application communities.

## References

[1] RunwayML. Gen-3 alpha. *https://runwayml.com/research/introducing-gen-3-alpha*, 2024.

[2] Kuaishou. Kling. *https://klingai.kuaishou.com*, 2024.

[3] MiniMax. Hailuo. *https://hailuoai.com/video*, 2024.

[4] Weijie Kong, Qi Tian, Zijian Zhang, Rox Min, Zuozhuo Dai, Jin Zhou, Jiangfeng Xiong, Xin Li, Bo Wu, Jianwei Zhang, Kathrina Wu, Qin Lin, Junkun Yuan, Yanxin Long, Aladdin Wang, Andong Wang, Changlin Li, Duojun Huang, Fang Yang, Hao Tan, Hongmei Wang, Jacob Song, Jiawang Bai, Jianbing Wu, Jinbao Xue, Joey Wang, Kai Wang, Mengyang Liu, Pengyu Li, Shuai Li, Weiyan Wang, Wenqing Yu, Xinchi Deng, Yang Li, Yi Chen, Yutao Cui, Yuanbo Peng, Zhentao Yu, Zhiyu He, Zhiyong Xu, Zixiang Zhou, Zunnan Xu, Yangyu Tao, Qinglin Lu, Songtao Liu, Dax Zhou, Hongfa Wang, Yong Yang, Di Wang, Yuhong Liu, Jie Jiang, and Caesar Zhong. Hunyuanvideo: A systematic framework for large video generative models, 2025. URL <https://arxiv.org/abs/2412.03603>.

[5] Wan Team. Wan: Open and advanced large-scale video generative models. .

[6] Guoqing Ma, Haoyang Huang, Kun Yan, Liangyu Chen, Nan Duan, Shengming Yin, Changyi Wan, Ranchen Ming, Xiaoniu Song, Xing Chen, Yu Zhou, Deshan Sun, Deyu Zhou, Jian Zhou, Kaijun Tan, Kang An, Mei Chen, Wei Ji, Qiling Wu, Wen Sun, Xin Han, Yanan Wei, Zheng Ge, Aojie Li, Bin Wang, Bizhu Huang, Bo Wang, Brian Li, Changxing Miao, Chen Xu, Chenfei Wu, Chenguang Yu, Dapeng Shi, Dingyuan Hu, Enle Liu, Gang Yu, Ge Yang, Guanzhe Huang, Gulin Yan, Haiyang Feng, Hao Nie, Haonan Jia, Hanpeng Hu, Hanqi Chen, Haolong Yan, Heng Wang, Hongcheng Guo, Huilin Xiong, Huixin Xiong, Jiahao Gong, Jianchang Wu, Jiaoren Wu, Jie Wu, Jie Yang, Jiashuai Liu, Jiashuo Li, Jingyang Zhang, Junjing Guo, Junzhe Lin, Kaixiang Li, Lei Liu, Lei Xia, Liang Zhao, Liguo Tan, Liwen Huang, Liying Shi, Ming Li, Mingliang Li, Muhua Cheng, Na Wang, Qiaohui Chen, Qinglin He, Qiuyan Liang, Quan Sun, Ran Sun, Rui Wang, Shaoliang Pang, Shiliang Yang, Sitong Liu, Siqi Liu, Shuli Gao, Tiancheng Cao, Tianyu Wang, Weipeng Ming, Wenqing He, Xu Zhao, Xuelin Zhang, Xianfang Zeng, Xiaojia Liu, Xuan Yang, Yaqi Dai, Yanbo Yu, Yang Li, Yineng Deng, Yingming Wang, Yilei Wang, Yuanwei Lu, Yu Chen, Yu Luo, Yuchu Luo, Yuhe Yin, Yuheng Feng, Yuxiang Yang, Zecheng Tang, Zekai Zhang, Zidong Yang, Binxing Jiao, Jiansheng Chen, Jing Li, Shuchang Zhou, Xiangyu Zhang, Xinhao Zhang, Yibo Zhu, Heung-Yeung Shum, and Daxin Jiang. Step-video-t2v technical report: The practice, challenges, and future of video foundation model, 2025. URL <https://arxiv.org/abs/2502.10248>.

[7] Zicheng Zhang, Bonan Li, Xuecheng Nie, Congying Han, Tiande Guo, and Luoqi Liu. Towards consistent video editing with text-to-image diffusion models. *Advances in Neural Information Processing Systems*, 36: 58508–58519, 2023.

[8] Andreas Blattmann, Tim Dockhorn, Sumith Kulal, Daniel Mendelevitch, Maciej Kilian, Dominik Lorenz, Yam Levi, Zion English, Vikram Voleti, Adam Letts, et al. Stable video diffusion: Scaling latent video diffusion models to large datasets. *arXiv preprint arXiv:2311.15127*, 2023.

[9] OpenCV Developers. *OpenCV*. OpenCV, <https://opencv.org/>, 2021. Accessed: August 1, 2023.

[10] Ziqi Huang, Fan Zhang, Xiaojie Xu, Yinan He, Jiashuo Yu, Ziyue Dong, Qianli Ma, Nattapol Chanpaisit, Chenyang Si, Yuming Jiang, Yaohui Wang, Xinyuan Chen, Ying-Cong Chen, Limin Wang, Dahua Lin, Yu Qiao, and Ziwei Liu. Vbench++: Comprehensive and versatile benchmark suite for video generative models, 2024. URL <https://arxiv.org/abs/2411.13503>.

# Contributors and Acknowledgments

We designate core contributors as those who have been involved in the development of Step-Video-T2V throughout its entire process, while contributors are those who worked on the early versions or contributed part-time. Contributors are listed in **alphabetical order by first name**.

- **Core Contributors:**

  - **Model & Training:** Haoyang Huang, Guoqing Ma, Nan Duan.

  - **Infrastructure:** Xing Chen, Changyi Wan, Ranchen Ming.

  - **Data & Evaluation:** Tianyu Wang, Bo Wang, Zhiying Lu, Aojie Li, Xianfang Zeng, Xinhao Zhang, Gang Yu, Yuhe Yin, Qiling Wu, Wen Sun, Kang An, Xin Han, Deshan Sun, Wei Ji.

- **Contributors:** Bizhu Huang, Brian Li, Chenfei Wu, Guanzhe Huang, Huixin Xiong, Jiaxin He, Jianchang Wu, Jianlong Yuan, Jie Wu, Jiashuai Liu, Junjing Guo, Kaijun Tan, Liangyu Chen, Qiaohui Chen, Ran Sun, Shanshan Yuan, Shengming Yin, Sitong Liu, Wei Chen, Yaqi Dai, Yuchu Luo, Zheng Ge, Zhisheng Guan, Xiaoniu Song, Yu Zhou.

- **Project Sponsors:** Binxing Jiao, Daxin Jiang, Heung-Yeung Shum, Jiansheng Chen, Jing Li, Shuchang Zhou, Xiangyu Zhang, Xinhao Zhang, Yi Xiu, Yibo Zhu.

- **Corresponding Authors:** Daxin Jiang (djiang@stepfun.com), Nan Duan (nduan@stepfun.com).
