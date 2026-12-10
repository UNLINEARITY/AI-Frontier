---
id: stepfun:step-video-ti2v
title: Step-Video-TI2V Technical Report: A State-of-the-Art Text-Driven Image-to-Video Generation Model
source_url: https://github.com/stepfun-ai/Step-Video-TI2V
source_sha256: 840bd9d252ce84d9eb7c665f5ffdd4609932ceb62c0918f0a3e7bc8aac99a4ca
ocr_sha256: 7ce451b9f65a3729d1714b93f8b81d18dd521d580036c89ed5dd506f1ba968b0
---

# Step-Video-TI2V Technical Report: A State-of-the-Art Text-Driven Image-to-Video Generation Model

Step-Video Team

StepFun

## Abstract

We present Step-Video-TI2V, a state-of-the-art text-driven image-to-video generation model with 30B parameters, capable of generating videos up to 102 frames based on both text and image inputs. We build Step-Video-TI2V-Eval as a new benchmark for the text-driven image-to-video task and compare Step-Video-TI2V with open-source and commercial TI2V engines using this dataset. Experimental results demonstrate the state-of-the-art performance of Step-Video-TI2V in the image-to-video generation task. Both Step-Video-TI2V and Step-Video-TI2V-Eval are available at https://github.com/stepfun-ai/Step-Video-TI2V.

## 1 Introduction

Text-driven image-to-video (TI2V) models are favored by video content creators because they offer greater control compared to text-to-video (T2V) models. Existing commercial video generation engines like Gen-3 RunwayML [2024], Kling Kuaishou [2024] and Hailuo MiniMax [2024] offer this capability to users. Recently, open-source TI2V models like HunyuanVideo-I2V Kong et al. [2025] and Wan2.1 Team [2025] have also been released.

In this report, we introduce Step-Video-TI2V, a new state-of-the-art TI2V model. Instead of training it from scratch, we continue the pre-training of the recently released Step-Video-T2V Ma et al. [2025], adapting it for the image-to-video generation task. To evaluate the performance of different TI2V models, we build Step-Video-TI2V-Eval as a new benchmark dataset for the TI2V task. We compare Step-Video-TI2V with open-source and commercial TI2V engines on the benchmark, demonstrating its state-of-the-art performance in image-to-video generation.

Our contributions are four-fold. First, Step-Video-TI2V is a powerful open-source TI2V model with the largest model size to date. Second, it enables explicit control over the motion dynamics of generated videos, providing users with greater flexibility. Third, it excels in the anime-style TI2V task due to the training data composition. Fourth, we introduce a new benchmark dataset specifically designed for the TI2V task, fostering future research and evaluation in this domain.

## 2 Model

### 2.1 TI2V Framework

Rather than pre-training from scratch, we train Step-Video-TI2V based on Step-Video-T2V Ma et al. [2025], a 30B-parameter open-source text-to-video model. To incorporate the image condition as the first frame of the generated video, we encode it into latent representations using Step-Video-T2V's Video-VAE and concatenate them along the channel dimension of the video latent ( $§2.2$ ). Additionally, we introduce a motion score condition, enabling users to control the dynamic level of the video generated from the image condition ( $§2.3$ ). Figure 1 shows an overview of our framework, highlighting these two modifications to the pre-trained T2V model. The details of Image Conditioning and Motion Conditioning are elaborated in $§2.2$ and $§2.3$, respectively.

![](images/3615c880042c8fd8ea5e4cb1a2ad792f0eda64405d4bccdbca1ab733925e5473.webp)  
Figure 1: Overview of Step-Video-TI2V. Based on the pre-trained T2V model, we introduce two key modifications: Image Conditioning and Motion Conditioning. These enhancements enable video generation from a given image while allowing users to adjust the dynamic level of the output video.

### 2.2 Image Conditioning

Given an image condition of shape $[1,3,h,w]$ (representing the number of frames, channels, height, and width), we first add random Gaussian noise to obtain a noise-augmented conditional image Zhang et al. [2023], Blattmann et al. [2023] and project it into latent space representation $Z_{c} \in R^{1 \times c \times h' \times w'}$ using the Video-VAE in Step-Video-T2V.

We then concatenate $Z_{c}$ along the channel dimension of the video latent $Z_{v} \in R^{f' \times c \times h' \times w'}$. To ensure compatibility with the video latent frames, we apply zero padding of shape $[f' - 1, c, h', w']$ to $Z_{c}$. The final latent input of DiT is $Z_{t} = [Z_{v}; Z_{c}] \in R^{f' \times 2c \times h' \times w'}$. Thus, the channel of the corresponding patch embedding module in DiT is extended to 2c.

### 2.3 Motion Conditioning

Existing open-source TI2V models generate videos directly from input text and images. However, most video generation models encounter stability issues—some generated videos exhibit high motion dynamics but contain artifacts, while others are more stable but have low motion dynamics. To balance motion dynamics and stability while providing users with control, we introduce motion embedding, enabling explicit control over the motion dynamics of the generated videos.

To incorporate motion scores into training, we use OpenCV OpenCV Developers [2021] to compute optical flow between video frames. Frames are sampled at 12-frame intervals, converted to grayscale, and their flow magnitudes are extracted. The highest values are selected, and the mean magnitude of the selected values is used to generate motion embeddings. In the adaptive layer normalization (AdaLN-Single) process, an additional conditional MLP block embeds the motion score, which is then combined with the embedded timestep. During inference, the motion score is set by the user as a hyperparameter, allowing direct control over the level of motion dynamics.

## 3 Benchmark

### 3.1 Dataset

<table><tr><td>Category</td><td>Fine-grained Types and Statistics</td></tr><tr><td>Real-world</td><td>I2V Subject (62), I2V Background (14), and Camera Motion (11) Dynamic and Artistic Elements: Surreal imagery (21), Musical performance (14), Artistic photography (10), Sports (39), Calligraphy and Painting (7)</td></tr><tr><td>Anime-style</td><td>I2V Subject (19), I2V Background (25), and Action (13) Anime Style: 3D anime (3), Flat design (5), Illustrated characters (3), Abstract backgrounds (3), Children’s drawings (5), Storybook illustrations (14), Mechanical (3), Graphic design (3), Modern aesthetics (6), Line art (2), Pixel art (2), Colored sketch (1) Color Aesthetic: High saturation (4), High contrast (3), Ink neon (4), Black background &amp; colored lines (2)</td></tr></table>

Table 1: Category and Statistics of Step-Video-TI2V-Eval. The corresponding number of instances is indicated in parentheses for each category.

We build Step-Video-TI2V-Eval, a new benchmark designed for the text-driven image-to-video generation task. The dataset comprises 178 real-world and 120 anime-style prompt-image pairs, ensuring broad coverage of diverse user scenarios. To achieve comprehensive representation, we developed a fine-grained schema for data collection in both categories.

Expanding on prior work Huang et al. [2024], which categorized I2V Subject, I2V Background, Action and Camera Motion, we further structured the dataset based on category-specific attributes. For real-world scenes, we incorporated Dynamic and Artistic Elements (e.g., surreal imagery and musical performances). For anime-style scenes, we categorized samples by Anime Style (e.g., 3D anime, children's illustrations) and Color Aesthetic (e.g., ink-based designs, high saturation). A detailed dataset distribution is provided in Table 1.

To ensure high-quality prompts, human annotators crafted test descriptions for each image, specifying object motion and camera movements expected in the generated videos.

### 3.2 Evaluation Metric

We designed three evaluation dimensions to compare the performance of two given TI2V models. Annotators are instructed to label the results as "Win-Tie-Loss" for each dimension.

\- Instruction Adherence: This dimension assesses whether the models generate actions, camera movements, objects, expressions, and effects as specified in the input instructions. Penalties should be applied if the generated video contains incorrect camera movements, fails to execute the instructed motion or exhibits only minimal movement (e.g., remains static or resembles a slideshow), or omits elements described in the instructions. If neither model is clearly superior, a "Tie" should be assigned.

\- Subject and Background Consistency: This dimension evaluates whether the generated videos maintain consistency with the input image in terms of subject and background. Penalties should be applied if the subject or background undergoes significant style changes, if scene transitions occur without being specified in the input instructions, or if facial consistency varies significantly. If neither model is clearly superior, a "Tie" should be assigned.

\- Adherence to Physical Laws: This dimension examines how well the models handle multi-object interactions, motion realism, lighting, and collisions. Penalties should be applied if elements such as human bodies, animals, objects, or backgrounds exhibit distortions or unnatural deformations. If neither model is clearly superior, a "Tie" should be assigned.

## 4 Experiments

### 4.1 Training Data

We constructed a TI2V dataset comprising 5M text-image-video triples and continued training Step-Video-T2V based on it. This dataset was carefully filtered to ensure balanced motion dynamics, strong visual aesthetics, diverse concepts, accurate captions, and seamless scene continuity. Due to the initial design of the model, over $80\%$ of the training data consists of anime-style videos and only anime-style data were used in the first half of the training stage. These factors significantly enhance our model's performance in this category but simultaneously reduce its effectiveness on real-world-style videos (see results list in Table 2).

To enable motion control, we extracted motion scores for all videos in the training data and set thresholds to filter out videos with excessively high or low motion. We integrated the motion score into our model, as described in §2.3. Additionally, we fine-tuned our in-house video captioning model for the TI2V task, focusing primarily on describing the motion dynamics of objects and camera movements. For example, captions like "a flock of birds flying over a tree at sunset, camera pans left" provide detailed motion context to the TI2V task.

### 4.2 Evaluation Result

#### 4.2.1 Evaluation on Step-Video-TI2V-Eval

We compare Step-Video-TI2V with two recently released open-source TI2V models, OSTopA and OSTopB, as well as two close-source commercial TI2V models, CSTopC and CSTopD. All these four models originate from China.

<table><tr><td>Evaluation Dimension</td><td>Domain</td><td>vs. OSTopA</td><td>vs. OSTopB</td><td>vs. CSTopC</td><td>vs. CSTopD</td></tr><tr><td rowspan="2">Instruction Adherence</td><td>Real</td><td>37-63-79</td><td>101-48-29</td><td>41-46-73</td><td>92-51-18</td></tr><tr><td>Anime</td><td>40-35-44</td><td>94-16-10</td><td>52-35-47</td><td>87-18-17</td></tr><tr><td rowspan="2">Subject and Background Consistency</td><td>Real</td><td>46-92-39</td><td>43-71-64</td><td>45-65-50</td><td>36-77-47</td></tr><tr><td>Anime</td><td>42-61-18</td><td>50-35-35</td><td>29-62-43</td><td>37-63-23</td></tr><tr><td rowspan="2">Adherence to Physical Laws</td><td>Real</td><td>52-57-49</td><td>71-40-66</td><td>58-33-69</td><td>67-33-60</td></tr><tr><td>Anime</td><td>75-17-28</td><td>67-30-24</td><td>78-17-39</td><td>68-41-14</td></tr><tr><td>Total Score</td><td></td><td>292-325-277</td><td>426-240-228</td><td>303-258-321</td><td>387-283-179</td></tr></table>

Table 2: Comparison with baseline TI2V models using Step-Video-TI2V-Eval. 4 prompts were rejected by CSTopC. 15 prompts were rejected by CSTopD.

Generally, Step-Video-TI2V achieves state-of-the-art performance on the total score across the three evaluation dimensions in Step-Video-TI2V-Eval, either outperforming or matching leading open-source and closed-source commercial TI2V models.

Specially, Step-Video-TI2V performs worse in the Instruction Adherence dimension compared to OSTopA and CSTopC, primarily due to the limited inclusion of real-world-style training data during the training phase. We will continue refining Step-Video-TI2V with more balanced training data and release an improved checkpoint in the near future. We also observed that Step-Video-TI2V performs exceptionally well on test cases with camera movement requirements, thanks to the strong performance of our video captioning model in accurately describing camera movements in videos.

#### 4.2.2 Evaluation on VBench-I2V

VBench Huang et al. [2024] is a comprehensive benchmark suite that deconstructs “video generation quality” into specific, hierarchical, and disentangled dimensions, each with tailored prompts and evaluation methods. We utilize the VBench-I2V benchmark to assess the performance of Step-Video-TI2V alongside other TI2V models.

Evaluation results are listed in Table 3, which show that Step-Video-TI2V achieves state-of-the-art results on VBench-I2V, comparing to the two latest released TI2V models. Due to the simpler motion complexity of VBench-I2V compared to Step-Video-TI2V, the issue of instruction adherence is less pronounced in this benchmark. We also presented two results of Step-Video-TI2V, with the motion set to 5 and 10, respectively. As expected, this mechanism effectively balances the motion dynamics and stability (or consistency) of the generated videos.

<table><tr><td>Scores</td><td>Step-Video-TI2V (motion=10)</td><td>Step-Video-TI2V (motion=5)</td><td>OSTopA</td><td>OSTopB</td></tr><tr><td>Total Score</td><td>87.98</td><td>87.80</td><td>87.49</td><td>86.77</td></tr><tr><td>I2V Score</td><td>95.11</td><td>95.50</td><td>94.63</td><td>93.25</td></tr><tr><td>Video-Text Camera Motion</td><td>48.15</td><td>49.22</td><td>29.58</td><td>46.45</td></tr><tr><td>Video-Image Subject Consistency</td><td>97.44</td><td>97.85</td><td>97.73</td><td>95.88</td></tr><tr><td>Video-Image Background Consistency</td><td>98.45</td><td>98.63</td><td>98.83</td><td>96.47</td></tr><tr><td>Quality Score</td><td>80.86</td><td>80.11</td><td>80.36</td><td>80.28</td></tr><tr><td>Subject Consistency</td><td>95.62</td><td>96.02</td><td>94.52</td><td>96.28</td></tr><tr><td>Background Consistency</td><td>96.92</td><td>97.06</td><td>96.47</td><td>97.38</td></tr><tr><td>Motion Smoothness</td><td>99.08</td><td>99.24</td><td>98.09</td><td>99.10</td></tr><tr><td>Dynamic Degree</td><td>48.78</td><td>36.58</td><td>53.41</td><td>38.13</td></tr><tr><td>Aesthetic Quality</td><td>61.74</td><td>62.29</td><td>61.04</td><td>61.82</td></tr><tr><td>Imaging Quality</td><td>70.17</td><td>70.43</td><td>71.12</td><td>70.82</td></tr></table>

Table 3: Comparison with two open-source TI2V models using VBench-I2V.

## 5 Conclusion

In this work, we introduce Step-Video-TI2V, an open-source model that achieves state-of-the-art performance on the TI2V task. Our model offers explicit control over motion dynamics, providing users with enhanced flexibility in video generation. It also excels in the anime-style TI2V task, owing to the specific composition of the training data. To advance the field further, we present a new benchmark dataset tailored for the TI2V task, laying the groundwork for future research and evaluation. We hope our contributions will drive innovation in video generation and empower the broader research and application communities.

## References

RunwayML. Gen-3 alpha. https://runwayml.com/research/introducing-gen-3-alpha, 2024.

Kuaishou. Kling. https://klingai.kuaishou.com, 2024.

MiniMax. Hailuo. https://hailuoai.com/video, 2024.

Weijie Kong, Qi Tian, Zijian Zhang, Rox Min, Zuozhuo Dai, Jin Zhou, Jiangfeng Xiong, Xin Li, Bo Wu, Jianwei Zhang, Kathrina Wu, Qin Lin, Junkun Yuan, Yanxin Long, Aladdin Wang, Andong Wang, Changlin Li, Duojun Huang, Fang Yang, Hao Tan, Hongmei Wang, Jacob Song, Jiawang Bai, Jianbing Wu, Jinbao Xue, Joey Wang, Kai Wang, Mengyang Liu, Pengyu Li, Shuai Li, Weiyan Wang, Wenqing Yu, Xinchi Deng, Yang Li, Yi Chen, Yutao Cui, Yuanbo Peng, Zhentao Yu, Zhiyu He, Zhiyong Xu, Zixiang Zhou, Zunnan Xu, Yangyu Tao, Qinglin Lu, Songtao Liu, Dax Zhou, Hongfa Wang, Yong Yang, Di Wang, Yuhong Liu, Jie Jiang, and Caesar Zhong. Hunyuanvideo: A systematic framework for large video generative models, 2025. URL https://arxiv.org/abs/2412.03603.

Wan Team. Wan: Open and advanced large-scale video generative models. 2025.

Guoqing Ma, Haoyang Huang, Kun Yan, Liangyu Chen, Nan Duan, Shengming Yin, Changyi Wan, Ranchen Ming, Xiaoniu Song, Xing Chen, Yu Zhou, Deshan Sun, Deyu Zhou, Jian Zhou, Kaijun Tan, Kang An, Mei Chen, Wei Ji, Qiling Wu, Wen Sun, Xin Han, Yanan Wei, Zheng Ge, Aojie Li, Bin Wang, Bizhu Huang,

Bo Wang, Brian Li, Changxing Miao, Chen Xu, Chenfei Wu, Chenguang Yu, Dapeng Shi, Dingyuan Hu, Enle Liu, Gang Yu, Ge Yang, Guanzhe Huang, Gulin Yan, Haiyang Feng, Hao Nie, Haonan Jia, Hanpeng Hu, Hanqi Chen, Haolong Yan, Heng Wang, Hongcheng Guo, Huilin Xiong, Huixin Xiong, Jiahao Gong, Jianchang Wu, Jiaoren Wu, Jie Wu, Jie Yang, Jiashuai Liu, Jiashuo Li, Jingyang Zhang, Junjing Guo, Junzhe Lin, Kaixiang Li, Lei Liu, Lei Xia, Liang Zhao, Liguo Tan, Liwen Huang, Liying Shi, Ming Li, Mingliang Li, Muhua Cheng, Na Wang, Qiaohui Chen, Qinglin He, Qiuyan Liang, Quan Sun, Ran Sun, Rui Wang, Shaoliang Pang, Shiliang Yang, Sitong Liu, Siqi Liu, Shuli Gao, Tiancheng Cao, Tianyu Wang, Weipeng Ming, Wenqing He, Xu Zhao, Xuelin Zhang, Xianfang Zeng, Xiaojia Liu, Xuan Yang, Yaqi Dai, Yanbo Yu, Yang Li, Yineng Deng, Yingming Wang, Yilei Wang, Yuanwei Lu, Yu Chen, Yu Luo, Yuchu Luo, Yuhe Yin, Yuheng Feng, Yuxiang Yang, Zecheng Tang, Zekai Zhang, Zidong Yang, Binxing Jiao, Jiansheng Chen, Jing Li, Shuchang Zhou, Xiangyu Zhang, Xinhao Zhang, Yibo Zhu, Heung-Yeung Shum, and Daxin Jiang. Step-video-t2v technical report: The practice, challenges, and future of video foundation model, 2025. URL https://arxiv.org/abs/2502.10248.

Zicheng Zhang, Bonan Li, Xuecheng Nie, Congying Han, Tiande Guo, and Luoqi Liu. Towards consistent video editing with text-to-image diffusion models. Advances in Neural Information Processing Systems, 36:58508–58519, 2023.

Andreas Blattmann, Tim Dockhorn, Sumith Kulal, Daniel Mendelevitch, Maciej Kilian, Dominik Lorenz, Yam Levi, Zion English, Vikram Voleti, Adam Letts, et al. Stable video diffusion: Scaling latent video diffusion models to large datasets. arXiv preprint arXiv:2311.15127, 2023.

OpenCV Developers. OpenCV. OpenCV, https://opencv.org/, 2021. Accessed: August 1, 2023.

Ziqi Huang, Fan Zhang, Xiaojie Xu, Yinan He, Jiashuo Yu, Ziyue Dong, Qianli Ma, Nattapol Chanpaisit, Chenyang Si, Yuming Jiang, Yaohui Wang, Xinyuan Chen, Ying-Cong Chen, Limin Wang, Dahua Lin, Yu Qiao, and Ziwei Liu. Vbench++: Comprehensive and versatile benchmark suite for video generative models, 2024. URL https://arxiv.org/abs/2411.13503.

## Contributors and Acknowledgments

We designate core contributors as those who have been involved in the development of Step-Video-T2V throughout its entire process, while contributors are those who worked on the early versions or contributed part-time. Contributors are listed in alphabetical order by first name.

## - Core Contributors:

\- Model & Training: Haoyang Huang, Guoqing Ma, Nan Duan.

\- Infrastructure: Xing Chen, Changyi Wan, Ranchen Ming.

\- Data & Evaluation: Tianyu Wang, Bo Wang, Zhiying Lu, Aojie Li, Xianfang Zeng, Xinhao Zhang, Gang Yu, Yuhe Yin, Qiling Wu, Wen Sun, Kang An, Xin Han, Deshan Sun, Wei Ji.

\- Contributors: Bizhu Huang, Brian Li, Chenfei Wu, Guanzhe Huang, Huixin Xiong, Jiaxin He, Jianchang Wu, Jianlong Yuan, Jie Wu, Jiashuai Liu, Junjing Guo, Kaijun Tan, Liangyu Chen, Qiaohui Chen, Ran Sun, Shanshan Yuan, Shengming Yin, Sitong Liu, Wei Chen, Yaqi Dai, Yuchu Luo, Zheng Ge, Zhisheng Guan, Xiaoniu Song, Yu Zhou.

\- Project Sponsors: Binxing Jiao, Daxin Jiang, Heung-Yeung Shum, Jiansheng Chen, Jing Li, Shuchang Zhou, Xiangyu Zhang, Xinhao Zhang, Yi Xiu, Yibo Zhu.

\- Corresponding Authors: Daxin Jiang (djiang@stepfun.com), Nan Duan (nduan@stepfun.com).
