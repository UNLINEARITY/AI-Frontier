---
id: bytedance:gr-dexter-technical-report
title: GR-Dexter Technical Report
source_url: https://arxiv.org/abs/2512.24210
source_sha256: 5ff86922a33f99488656858bbd49f386d77d933847fd2c60c8d2f0e78de2ac43
ocr_sha256: 728806fbc5262a5631b987fe794917e23f682d2d7a356212fa68eaad37adbdd0
---

# GR-Dexter Technical Report

ByteDance Seed

Full Author List in Contributions and Acknowledgements

## Abstract

Vision-language-action (VLA) models have enabled language-conditioned, long-horizon robot manipulation, but most existing systems are limited to grippers. Scaling VLA policies to bimanual robots with high degree-of-freedom (DoF) dexterous hands remains challenging due to the expanded action space, frequent hand-object occlusions, and the cost of collecting real-robot data. We present GR-Dexter, a holistic hardware-model-data framework for VLA-based generalist manipulation on a bimanual dexterous-hand robot. Our approach combines the design of a compact 21-DoF robotic hand, an intuitive bimanual teleoperation system for real-robot data collection, and a training recipe that leverages teleoperated robot trajectories together with large-scale vision-language and carefully curated cross-embodiment datasets. Across real-world evaluations spanning long-horizon everyday manipulation and generalizable pick-and-place, GR-Dexter achieves strong in-domain performance and improved robustness to unseen objects and unseen instructions. We hope GR-Dexter serves as a practical step toward generalist dexterous-hand robotic manipulation.

Date: January 12, 2026
Correspondence: wenruoshi@bytedance.com
Project Page: https://byte-dexter.github.io/gr-dexter

## 1 Introduction

Generalist manipulation policies powered by vision-language-action (VLA) models have enabled language-conditioned control and long-horizon instruction following in robot manipulation $[8, 13, 29, 60]$. However, most existing policies are deployed on bimanual robots with gripper-based end effectors. Extending these capabilities to robots equipped with dexterous hands remains underexplored. As robots move toward general-purpose operation in cluttered, human-centered environments, dexterous hands hold greater potential for achieving human-level manipulation. Yet this promise comes with substantial challenges: high degree-of-freedom (DoF) hands expand the control space by dozens of DoFs, while introducing perception difficulties—frequent occlusions between fingers and between the hand and target objects. Moreover, as a data-driven paradigm, VLA performance depends critically on the quality and diversity of robot trajectories for dexterous bimanual manipulation.

We present the ByteDexter V2 hand—a 21-DoF linkage-driven anthropomorphic robotic hand, designed as a self-contained, modular end-effector for dexterous manipulation, with space, complexity, and maintainability as key design constraints. Compared with ByteDexter V1 [61] and ILDA hand [30], V2 adds an additional thumb DoF while further reducing overall size. With actuators integrated within the palm, the hand achieves a compact form factor (219 mm height, 108 mm width). It also incorporates high-density piezoresistive tactile sensors at the fingertips.

![](images/9392b618bae7544722f22a220925c20d92f8fc957c8344eaead1ccb4766ee933.webp)  
Figure 1 GR-Dexter performs dexterous long-horizon daily tasks and generalizes to out-of-domain settings by learning from four data sources: vision-language, cross-embodiment, human-trajectory, and robot-trajectory data.

We then introduce a VLA model GR-Dexter and training recipe tailored to a 56-DoF bimanual system equipped with ByteDexter V2 hands. The policy is built on a pre-trained VLM [4], and is co-trained on a mixture of data sources, including teleoperated robot trajectories, vision-language data, cross-embodiment demonstrations, and human trajectories. Because bimanual arm teleoperation is challenging even with simple grippers, efficient demonstration collection becomes more difficult when each end-effector is a 21-DoF dexterous hand. We address this challenge with a teleoperation interface comprised of a Meta Quest headset and Manus gloves, which retarget tracked human wrist poses and hand motions to joint position commands in real time.

Beyond collecting teleoperated robot trajectories, anthropomorphic high-DoF hands also provide a promising data-scaling path: the structural similarity between human and robot hands makes it feasible to directly leverage large-scale egocentric hand-object interaction datasets that cover diverse everyday dexterous behaviors $[5, 22, 23, 25]$. Our teleoperation pipeline then enables efficient collection of a small amount of on-robot data for fine-tuning the pretrained models to adapt to the target platform.

We evaluate GR-Dexter in real-world experiments across two task categories: (1) long-horizon manipulation, and (2) generalizable pick-and-place. Results show strong performance in both in-domain settings and challenging unseen scenarios, including novel objects and previously unseen language instructions (Fig. 2). This performance stems from co-training with large-scale vision-language data, cross-embodiment data, and human trajectories, which preserves robust grasping behaviors on in-domain sub-tasks while improving generalization to out-of-distribution (OOD) cases. Moreover, GR-Dexter successfully completes long-horizon everyday tasks, highlighting its practical bimanual dexterity in the real world.

![](images/2f300cad9588fcd5f09e3787fbb600b04b299afa980dbb17c60b9fd960938c0a.webp)

![](images/630c59bc40565e3441901bf151d935211a455adb32ee88b7df172c8fbc6ad66a.webp)

![](images/2979b0b0bdfea927def889c98de94264aceadf8d074249a38c2757dedcdc1073.webp)  
Bread Serving with Tongs

![](images/56c4f109a02bf5b38b4767a11f4529fbbd625d536823d01c790ee55398e9e7ff.webp)

![](images/3026645e4b9427390cb6b077c731db2f12f6c688f0c12f9708f41e3d81cebc86.webp)

![](images/e98842e9d89fe65728f07a085410f3bcbab6d1d1f28221d8e8df58ddecd81682.webp)

![](images/f95172a9431eed3518b434176c6311467c7e4f1598aa39caf230c5bb73c1af00.webp)

![](images/d531e56f6df5afbe870d57de4c5cca81b9c3f5962e520700fdee4bf968ba08c2.webp)  
Vacuum Handle: Grasp and Sweep

![](images/86e356569f7f50eebe3c461b05a650377400bff274ff62d3d3c2707a5289f8d1.webp)

![](images/ec92f863e67ae59490c638146ce1ccdfa7dd9f50f9313b1a9cc6c266c666a051.webp)

![](images/935aabe9285341220a34cefa55687ef28493de606e2fd236dd4ed231aae1b68e.webp)

![](images/dbd9593a0fab2e92d89daf344cc0044f9c7e4c2d0300012c8e9adcab180fede0.webp)

![](images/aba2610ba8b3f84d6daeed7e9c60a665f4efe4d80ec6fc10d39e47be53039e38.webp)

![](images/3695ebffa1dc898a42501c23a9c5106ed965cc8f8afb9c63ec95aa1d533b530e.webp)

![](images/de9ead38e3e4d342d989c8a79e2239afc89d7aa63a6f0637836f673a971d3d39.webp)  
Makeup Table Decluttering

![](images/91b22489c0ac1c75a7d6502c62f0b4e2aee5405179ebfb568cab888f3d4e85b7.webp)

(a) GR-Dexter performs long-horizon tasks.  
![](images/97892edb56a6708b56feca77c1ddf8a8c06e8f211cd58d1f56a1c6fb35dc4dad.webp)

![](images/32ea281ee5d1837dfc003616b137c1d9bec8d81c2c196835ea7570d9978481a0.webp)

![](images/cc2a116465f7e768e2ffb681ef8b9b9db225bdb5c49c49abdc83435f8b877082.webp)  
Screenshots of grasping from cross-embodiment dataset

![](images/1bc8929f4b49b56161888aa00c85a88c6c45f2c3fed3984f33aa83d64eb62eda.webp)

![](images/d604594bed27bf721e7aea9c37b63fd1d0ffd3c722ddd21857329dd5d053f7db.webp)

![](images/71b6f4109fc8ceb6812aff4b0e53e519de373a2be3d48848520baf89f5b3025d.webp)

![](images/b1be4e7b4f6a5d9066c96d4fa6fb0f1c59a54a36bc16ae850520af786288d123.webp)

![](images/9ef5ac8bd799cb3398248962ea60add496fa00eda6f5beeb73f8520f3ccdeda9.webp)  
GR-Dexter learns to grasp unseen objects from cross-embodiment dataset

(b) GR-Dexter is capable of grasping unseen objects.  
![](images/a961b73e189d82c3aeaf8000a0632981478f3f1d2f6e01a860e4733ec852258c.webp)

![](images/38e511cb1f94863ba9a7aa0beee4b87444354e9f91ab9b79996557f2d82de323.webp)

![](images/47d2d2ff65818ba560b1d8d96def8a5c34251546da54f11cee1b77fefe6ecf85.webp)  
GR-Dexter learns to follow unseen, abstract instructions from vision-language data

![](images/5490bc868462e3330b5b05db64aa8a4a315480de54c82c0730f6875b7089d1d4.webp)  
(c) GR-Dexter follows unseen language instructions.  
Figure 2 Capabilities. GR-Dexter robustly completes long-horizon daily tasks. It also learns to grasp unseen objects, and follow unseen, abstract language instructions.

![](images/3254edaf114fbf9773cecabdb63c44cde592334a8decfbad1a038f9325ffdefc.webp)  
(a) ByteDexter V2 DoF distribution and tactile sensors. (b) ByteDexter V2 scores 10 in the Kapandji test  
Figure 3 The ByteDexter V2 hand. We show the DoF distribution, tactile fingertips, and the thumb's opposition capability.

## 2 ByteDexter Robotic Hand

The ByteDexter hand series employ a linkage-driven transmission mechanism for its advantages in force transparency, durability, and ease of maintenance. As an upgraded successor to the V1 hand $[61]$, the ByteDexter V2 hand introduces an additional thumb DoF, bringing the total to 21 DoFs, while simultaneously reducing the overall hand size (height: 219mm, width: 108mm). Each finger has four DoFs, and the thumb has five, providing a wider range of oppositional motions, illustrated in Fig. 2. We also demonstrate its human-like grasping capability by executing all 33 Feix grasp types $[19]$ (Appendix Fig. 9).

### 2.1 Hand Design

Fingers (index, middle, ring, little) The four fingers share a modular architecture. Each finger comprises a universal joint at the MCP (metacarpophalangeal) and two revolute joints at the PIP (proximal interphalangeal) and DIP (distal interphalangeal). The two DoFs at the MCP are actuated by two motors housed in the palm, enabling abduction-adduction and flexion-extension. Unlike the ILDA hand $[30]$, ByteDexter V2 decouples PIP flexion from MCP flexion, so that the PIP is independently actuated by a dedicated third motor.

Thumb In the human hand, the saddle-shaped carpometacarpal (CMC) joint enables flexion-extension and abduction-adduction, which are critical for dexterous in-hand manipulation. ByteDexter V2 employs a universal joint at the CMC together with an additional revolute joint to approximate these kinematics and preserve key functional characteristics (Fig. 3a). The compact, integrated thumb mechanism minimizes internal volume while substantially increasing the thumb's range of motion. The resulting enlarged reachable workspace enables robust oppositional contact with all four fingers (Fig. 3b).

Underactuation The DIP joints of four fingers and the IP (interphalangeal) joint of the thumb are underactuated. ByteDexter V2 implements a biomimetic four-bar linkage mechanism that couples each DIP to its corresponding PIP, reproducing the intrinsic kinematic coupling observed in the human DIP–PIP joint complex.

Tactile Sensing The five fingertips of ByteDexter V2 are covered with high-density piezoresistive tactile arrays that measure normal contact forces (Fig. 3a). The visualization encodes contact location and force magnitude, and the arrays provide fine spatial resolution over the fingertip, finger pad, and lateral surface.

![](images/3d22bbdbae74645e3f650c991ca32a3721cf8d352160d8a649a71da74bf768fa.webp)  
Figure 4 The bimanual robotic system comprising two Franka Research 3 arms equipped with ByteDexter V2 hands. Data are collected via a teleoperation interface using a Meta Quest VR headset, Manus gloves with mounted VR tracking controllers, and a set of global RGB-D cameras.

### 2.2 Bimanual System and Control

We built a dual-arm platform equipped with two ByteDexter V2 hands for bimanual manipulation (Fig. 4). The resulting 56-DoF robot is designed to support coordinated arm-hand control for reliable dexterous grasping and manipulation. To mitigate occlusions and capture hand-object interactions from multiple views, we deploy four global RGB-D cameras: one primary egocentric view and three complementary third-person views. The platform supports both teleoperated data collection and autonomous policy rollouts.

Bimanual teleoperation We collect real-world robot data using a bimanual teleoperation interface consisting of a Meta Quest VR setup for tracking wrist poses, two Manus Metagloves for capturing hand movements, and foot pedals to enable/disable teleoperation. Two Meta Quest controllers are mounted on the dorsal side of the gloves to improve the reliability of coordinated wrist-hand tracking. This setup allows teleoperators to simultaneously coordinate two Franka arms together with two ByteDexter V2 hands during long-horizon manipulation tasks. Human motions are retargeted in real time to joint position commands via a whole-body controller, providing a kinematically consistent mapping. The system incorporates safety mechanisms to handle intermittent visual tracking loss and mitigate hazardous operation. Hand-motion retargeting is formulated as a constrained optimization problem that combines wrist-to-fingertip and thumb-to-fingertip alignment terms with collision-avoidance constraints and regularization, and is solved using Sequential Quadratic Programming.

Policy rollout During policy rollout, our model generates future action chunks that promote coordinated, temporally consistent arm-hand motions for dexterous manipulation. The parameterized trajectory optimizer smooths the generated actions, which is critical for delicate grasping, and ensures smooth transitions both within and across chunks.

The bimanual system demonstrates efficiency, human-like dexterity, and reliable long-duration operation. After minimal training, teleoperators successfully completed tasks ranging from coarse manipulation (e.g., building blocks) to fine motor tasks (e.g., knitting), as shown in Fig. 5. The breadth of tasks highlights the system's suitability for real-world bimanual manipulation, enabling reliable data collection and policy evaluation.

![](images/8a46527efb6a84a8e30083a9e81cf3cf032faa35eca3de249b7284852d1b0e3d.webp)  
Figure 5 Teleoperation capability in long-horizon dexterous grasping and bimanual manipulation tasks.

## 3 The GR-Dexter Model

GR-Dexter follows GR-3 [13] and adopts a Mixture-of-Transformer architecture for a vision-language-action (VLA) model $\pi_{\theta}$ of 4B parameters. $\pi_{\theta}(\mathbf{a}_{t} \mid l, \mathbf{o}_{t}, \mathbf{s}_{t})$ controls a bi-manual robot with fixed base by generating a k-length action chunk $a_{t} = a_{t:t+k}$ conditioned on the input language instruction l, observation $o_{t}$, and robot state $s_{t}$. Specifically, different from GR-3 which learns binary discrete gripper actions, each action $a_{t}$ is a vector of length 88, consisting of: 1) arm joint actions (7 DoFs per arm), 2) arm end-effector poses (6D per arm), 3) hand joint actions (16 active DoFs per hand), and 4) fingertip positions (3D per finger).

### 3.1 Training Recipe

We train GR-Dexter using a mixture of three distinct data sources: web-scale vision-language data, cross-embodiment real-robot data, and human trajectory data.

Vision-language data We reuse the vision-language dataset from GR-3, which covers a wide spectrum of tasks including image captioning, visual question answering, image grounding, and interleaved grounded image captioning. The robot trajectory data are used to train both the VLM backbone and the action DiT using the flow-matching objective. The vision-language data are used to train only the VLM backbone via the next-token-prediction objective. For simplicity, we dynamically mix vision-language data with robot trajectories across mini-batches. As a result, the co-training objective is the sum of the next-token-prediction loss and the flow-matching loss.

![](images/0ece4422d2d001598bfe87eb01ba87a24c5ef74e607854c3601e43deaa3d94e0.webp)  
Figure 6 Data Pyramid of GR-Dexter.

Cross-embodiment data Collecting large-scale teleoperation
data on our high-DoF Byte-Dexter platform is constrained by hardware availability and the scarcity of skilled teleoperators. To mitigate this, we leverage existing open-source bi-manual humanoid datasets. Specifically, we select three dual-arm dexterous manipulation datasets that encompass diverse embodiments and task settings: Fourier ActionNet Dataset $[21]$, which contains around 140 hours of diverse humanoid bimanual manipulation data using Fourier 6-DoF hands; OpenLoong Baihu Dataset $[57]$, which features over 100k robot trajectory data across multiple robot embodiment; RoboMIND $[62]$, which includes 107k demonstration trajectories across 479 diverse tasks involving 96 object classes.

Human trajectories While cross-embodiment robot data offers accurate robot state information, the scale and diversity of tasks are inevitably limited by hardware costs. Crowdsourcing human demonstrations via easily accessible VR devices offers a promising solution to scale up data quantity and diversity. We adopt the human trajectory data (over 800 hours of egocentric video with paired 3D hand and finger tracking data) and supplement it with additional data collected using Pico VR devices.

To handle the structural differences across datasets, we mask out unavailable or unreliable action dimensions (e.g., specific joints not present in the target embodiment).

### 3.2 Cross-Embodiment Motion Retargeting and Transferring

Transferring dexterous manipulation skills across heterogeneous embodiments and from human demonstrations requires careful calibration of both visual perceptions and action spaces. We address this challenge with a unified preprocessing and retargeting pipeline that aligns visual geometry, kinematics, and trajectory quality across all data sources.

Transferring cross-embodiment trajectories We first standardize camera observations across datasets. All images are resized and cropped to a standardized format where robot arms, dexterous hands, and object sizes at a similar scale. Such a process can be easily achieved manually for each dataset once and applied to all. Trajectories then undergo strict quality control and only high-quality trajectories are maintained. We then perform careful retargeting to ByteDexter V2 hand by aligning the fingertips. This fingertip-centric alignment preserves task-relevant contact geometry while remaining agnostic to joint-level discrepancies. The resulting trajectories are then resampled by task category to produce a balanced cross-embodiment training corpus.

Transferring human trajectories Human demonstrations pose additional challenges beyond cross-robot transfer. The kinematic gap between human and robotic hands is substantial: VR data collection introduces ego-motion due to head-mounted cameras, and single-frame hand pose estimation commonly leads to temporal jitter and inconsistency—especially during rapid motion or partial occlusion. We first perform careful filtering based on hand visibility and velocity. Next, human trajectories are mapped into the same visual and kinematic representation as robot data similar to the cross-embodiment data cleaning process, enabling seamless integration into the GR-Dexter training pipeline.

## 4 Experiments

We conduct extensive real-world experiments to evaluate the performance of GR-Dexter on long-horizon bimanual manipulation and generalizable pick-and-place tasks. We evaluate GR-Dexter in: (1) challenging dexterous tool use tasks, (2) long-horizon task execution, and (3) OOD scenarios with novel relative spatial configurations, unseen objects, and unseen instructions.

As a summary of our results, we show that GR-Dexter achieves strong long-horizon manipulation capabilities with 21-DoF ByteDexter V2 hands, and generalizes better to unseen settings given our curated data pyramid (robot trajectories, vision-language data, cross-embodiment demonstrations, and human trajectories).

### 4.1 Long-Horizon Dexterous Manipulation

We first test the long-horizon manipulation capabilities of GR-Dexter on a makeup decluttering task involving long-sequence manipulation of items with diverse shapes and sizes, as well as articulated objects like drawers. The task requires coordinated bimanual manipulation and fine-grained skills. We collected approximately 20 hours of teleoperated robot trajectories. We train GR-Dexter with a co-training strategy with both vision-language data and teleoperation robot trajectories. We also compare GR-Dexter against a plain VLA baseline trained with only robot data. During policy rollout, the robot is sequentially prompted with natural-language subtask descriptions (six items; one instruction per item) until the task is completed. Each subtask execution starts from the robot's home pose. We report task performance using the average success rate across multiple evaluation trials. Fig. 7 summarizes success rates for plain VLA and GR-Dexter.

Basic Settings In the basic settings, the relative spatial configurations (layouts) of objects are present in the training data. Here, plain VLA has a comparable performance with GR-Dexter, achieving 0.96 and 0.97 success rates correspondingly. This shows that co-training preserves the strong in-domain capability of the teleop-only baseline

Our-of-Distribution Settings Here, the relative spatial configurations of objects are novel at test time. We evaluate on five unseen layouts while keeping the instruction order the same as Basic. In OOD settings, the performance of the plain VLA drops to 0.64, whereas GR-Dexter improves substantially to 0.89. These results indicate that co-training with vision-language data significantly enhances generalization to unseen spatial layouts, while maintaining in-domain performance.

![](images/fc42ec8a415f213d4c2b18b9793cefc16b217892156c2b22f1bad6593c4902c6.webp)

![](images/ab310400b9a67b2b1a2c8f7b3e19e1cddf4db0a11f1d7730a22ea4e18813cd73.webp)  
Figure 7 Experiment Settings and Results of Makeup Decluttering.

Additional Qualitative Results Besides the makeup decluttering task, we further show GR-Dexter is capable of more complex long-horizon manipulation with tool use. Specifically, we consider two tasks:

\- Vacuuming: the robot learns a stable four-finger grasp to hold the tabletop vacuum while using the thumb to press the power button (on/off). Next, it presses again to increase power, then sweeps to clear confetti.

\- Bread serving: the robot learns to stably grasp food tongs to retrieve a croissant from a pastry container while the other hand holds a plate. It then releases the tongs and places the croissant onto the plate with precise, compliant manipulation.

We observe GR-Dexter performs both tasks reliably across time. Please visit the project page for detailed videos.

### 4.2 Generalizable Pick-and-Place

We evaluate the generalization capabilities of GR-Dexter on a pick-and-place task. We collected approximately 20 hours of robot trajectories with 20 objects for training (Fig. 8). We compare three models: plain VLA, GR-Dexter without cross-embodiment data, and GR-Dexter. We evaluate performance using task success rate. During policy rollout, the model is prompted with a natural-language instruction specifying a target object. A trial is considered successful if the robot picks up the target object and places it into the container. For each evaluation batch, we keep the object layout fixed across rollouts for all policies.

Basic Settings We construct 10 evaluation batches using seen objects, with five objects per batch. We observe that in the in-domain Basic setting, plain VLA reaches 0.87, GR-Dexter (w/o cross-embodiment data) reaches 0.85, and GR-Dexter achieves the best performance at 0.93. We find the results interesting because: (1) GR-Dexter w/o cross-embodiment data performs slightly worse than plain VLA, as in the in-distribution setting, VL data gives no additional information but makes optimization more challenging; (2) with cross-embodiment data, GR-Dexter significantly outperforms the two baselines, which suggests after careful data processing and alignment, larger scale cross-embodiment training for the action expert can improve the overall robustness and performance of GR-Dexter.

Unseen Objects and Instructions For unseen objects, we select 23 unseen objects and construct 10 evaluation batches, with five objects per batch. Besides, we construct 5 evaluation batches using seen and unseen objects, and prompt the model with unseen language instructions. In both settings, we observe that (1) the performance of plain VLA drops significantly; (2) VLM co-training largely improves the robustness and generalization of GR-Dexter, but empirically, GR-Dexter w/o cross-embodiment data still suffer from inaccurate grasping; (3) with carefully filtered and aligned cross-embodiment co-training, GR-Dexter demonstrates strong generalization capabilities to both unseen objects and instructions, achieving a final success rate of 0.85 and 0.83 respectively. These gains are consistent with the qualitative examples in Fig. 2b, where GR-Dexter successfully grasps unseen objects by leveraging skills learned from cross-embodiment data, and Fig. 2c, where it correctly interprets and executes previously unseen instructions.

Unseen Objects  
![](images/df1d60e6f679f2efdfa43d53c0602a1e3759c139b3c2b71969de0e14336062d6.webp)

![](images/cd25197a512a5773105be9f0863a21b0fd94b8021a93dc42b6e53a690baf8eb7.webp)

![](images/354166ee7f939f54c8f35e6ca7f62529661b2cb1c009382ffbbd5384a4e59f60.webp)  
Figure 8 Experiment settings and Results of Generalizable Pick-and-Place.

## 5 Related Works

### 5.1 Dexterous Robotic Hands

Recent years have witnessed rapid progress in multi-fingered dexterous robotic hands, particularly in industrial robotics and manufacturing $[17, 36, 52, 54, 63]$. More than ten industrial and startup players have commercialized such hands, including Unitree $[58]$, AgiBot $[1]$, and Fourier $[20]$. Most commercial designs use a relatively small number of active DoFs (typically 6), while a smaller subset targets 12; only a few exceed 12 active DoFs. The SharpaWave hand is among the most highly actuated commercial systems, featuring motor direct-drive actuation with 22 independently actuated DoFs, and is one of the most integrated dexterous robotic hands to date $[51]$. A representative tendon-driven platform is the Shadow Hand $[49]$. More recently, Dexcel Robotics released the Apex Hand $[18]$, which provides 21 DoFs (16 independently actuated) and dense tactile sensing over the fingertips, phalanges, and palm. A third transmission paradigm is linkage-driven actuation, exemplified by the ILDA hand $[30]$ and the ByteDexter V1 hand $[61]$; both provide 20 DoFs, 15 of which are independently actuated. Compared with tendon-driven designs, linkage-driven hands can improve durability and force transparency, simplify maintenance, and enable compact actuator integration within the palm—allowing the hand to function as a self-contained, modular unit without external actuation components.

Building upon the ByteDexter V1 design, this work presents an upgraded version that increases the total

DoFs by one while achieving a more compact form factor. The new design further incorporates high-density piezoresistive tactile sensors covering the fingertips, enhancing its suitability for dexterous manipulation and fine contact-rich tasks.

### 5.2 VLA Models for Dexterous Hand Manipulation

VLA models have emerged as foundation policies for generalist manipulation, demonstrating strong instruction-following and long-horizon capabilities $[6, 9, 11, 13, 26–28, 35, 37, 42, 46, 56]$. Although these models are advancing rapidly, their application to dexterous, multi-fingered hands is limited. Integrating anthropomorphic hands into bimanual manipulation substantially increases control dimensionality—often by several dozen DoFs relative to gripper-based setups—thereby raising the demands on both modeling and data. VLA performance depends critically on the diversity and quality of demonstration trajectories; however, large-scale teleoperated dexterous-hand datasets remain scarce.

Recent work suggests that pretraining on human videos can partially mitigate this bottleneck by transferring dexterous manipulation priors to robot policies $[2, 3, 24, 25, 32, 40, 43, 44, 47, 48, 53, 55, 59]$. GR00T N1 follows this paradigm for humanoid robots. It combines pre-training and post-training on heterogeneous data sources, including real-robot, synthetic, and human video datasets, and has demonstrated effectiveness on Fourier GR-1 humanoids equipped with 6-DoF dexterous hands $[8]$. Hierarchical approaches also decouple planning from control by using a pretrained vision–language model for task planning $[31, 34, 60]$. Low-level execution is implemented either with a diffusion transformer (DiT) that outputs action chunks conditioned on grasp instructions and bounding boxes $[7, 14, 33, 64, 66]$ or with RL-based controllers that track the generated trajectories $[16, 38, 39, 41]$. Going beyond prior works, GR-Dexter extends VLA models to 21-DoF dexterous hand manipulation by co-training on a mixture of teleoperated robot trajectories, vision-language data, cross-embodiment data, and human trajectories, enabling long-horizon dexterous performance.

### 5.3 Bimanual Dexterous Manipulation Dataset

Most existing dexterous manipulation datasets focus on single-hand grasping $[10, 12, 19, 65]$. They often emphasize static grasps on isolated objects and typically lack language supervision and whole-body arm–hand trajectories, making them less suitable for bimanual manipulation that requires coordinated dual-arm control and long-horizon task execution. With the recent rise of VLA models as foundation policies, open-source datasets have grown rapidly, broadly following two paradigms:

Teleoperated Robot Data Operators control humanoid robots through teleoperation interfaces (e.g., VR controllers or data gloves) to perform predefined tasks (e.g., RoboMIND $[62]$, OpenLoong Baihu $[57]$ ). These datasets provide high-fidelity joint states and actions, synchronized visual observations, and often high-quality language annotations. However, task and environmental diversity is frequently limited by hardware cost and operational complexity. Moreover, unlike grippers, dexterous hands vary substantially across platforms; the resulting kinematic discrepancies further complicate cross-embodiment transfer.

Human Trajectory Data Egocentric recordings collected with VR devices and wearable cameras $[5, 15, 22, 45, 50]$ scale well and cover diverse scenes and tasks. However, the large embodiment gap between human and robot hands, together with noisy state estimation, complicates both learning and retargeting for robot control.

In this technical report, we address these challenges by constructing a unified dataset for co-training. We combine curated subsets from public bimanual manipulation datasets with proprietary robot teleoperation trajectories and human demonstrations. Using a standardized pipeline for data cleaning, retargeting, and post-processing, we produce a dataset that balances the precision of robot trajectories with the semantic and environmental diversity of human demonstrations.

## 6 Limitations & Conclusions

Limitations and future work Our current system has several limitations that suggest clear directions for future work: (1) on the human side, we leverage only a few hundred hours of human trajectories, leaving substantial complementary egocentric human data untapped; and (2) the robot's hand and arm are controlled separately, which can hinder tight hand-arm coordination in contact-rich dexterous behaviors. Going forward, it is crucial to further improve the pre-training scale by exploiting diverse and more accessible cross-embodiment trajectories, and building embodiment-agnostic control abstractions.

Conclusions We introduce GR-Dexter, a hardware-model-data approach that extends VLA-based generalist manipulation to high-DoF bimanual dexterous-hand robots. On the hardware side, we present ByteDexter V2, a compact anthropomorphic hand designed for dexterous manipulation. On the data side, we develop an intuitive bimanual teleoperation pipeline that makes collecting high-quality demonstrations feasible at this dimensionality. Building on these components, GR-Dexter co-trains a VLA policy for a 56-DoF bimanual robot using teleoperated robot trajectories together with vision-language data and a carefully curated dataset of cross-embodiment demonstrations and human trajectories. In real-world evaluations on long-horizon everyday manipulation and generalizable pick-and-place, GR-Dexter achieves strong in-domain performance and improved robustness to unseen objects and instructions. These results suggest that combining practical dexterous hardware with scalable data collection and cross-embodiment supervision is a promising path toward generalist dexterous-hand manipulation.

## References

[1] AgiBot. https://www.agibot.com/products/OmniHand\_012.

[2] Sridhar Pandian Arunachalam, Sneha Silwal, Ben Evans, and Lerrel Pinto. Dexterous imitation made easy: A learning-based framework for efficient dexterous manipulation. In IEEE International Conference on Robotics and Automation (ICRA), 2023.

[3] Shikhar Bahl, Abhinav Gupta, and Deepak Pathak. Human-to-robot imitation in the wild. In Robotics: Science and Systems (RSS), 2022. Often referred to as WHIRL.

[4] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. arXiv preprint arXiv:2502.13923, 2025.

[5] Prithviraj Banerjee, Sindi Shkodrani, Pierre Moulon, Shreyas Hampali, Shangchen Han, Fan Zhang, Linguang Zhang, Jade Fountain, Edward Miller, Selen Basol, Richard Newcombe, Robert Wang, Jakob Julian Engel, and Tomas Hodan. HOT3D: Hand and object tracking in 3D from egocentric multi-view videos. CVPR, 2025.

[6] Suneel Belkhale, Tianwei Meng, and Dorsa Sadigh. Hip: Hierarchical policy learning from foundation models for long-horizon robot manipulation. arXiv preprint arXiv:2403.03967, 2024.

[7] Homanga Bharadhwaj, Jay Vakil, Mohit Sharma, Abhinav Gupta, Shubham Tulsiani, and Vikash Kumar. Roboagent: Generalization and efficiency in robot manipulation via semantic augmentations and action chunking. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 4788–4795. IEEE, 2024.

[8] Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, et al. Gr00t n1: An open foundation model for generalist humanoid robots. arXiv preprint arXiv:2503.14734, 2025.

[9] Konstantinos Bousmalis, Giulia Vezzani, Dushyant Rao, and Sergio Gómez and 4 others Colmenarejo. Robocat: A self-improving foundation agent for robotic manipulation. Transactions on Machine Learning Research, 2023. URL https://openreview.net/forum?id=Gz6N9Q36QW.

[10] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Jasmine Hsu, et al. Rt-1: Robotics transformer for real-world control at scale. arXiv preprint arXiv:2212.06817, 2022.

[11] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, et al. Rt-2: Vision-language-action models transfer web knowledge to robotic control. arXiv preprint arXiv:2307.15818, 2023.

[12] Yu-Wei Chao, Wei Yang, Yu Xiang, Pavlo Molchanov, Ankur Handa, Jonathan Tremblay, Yashraj S Narang, Karl Van Wyk, Umar Iqbal, Stan Birchfield, et al. Dexycb: A benchmark for capturing hand grasping of objects. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 9044–9053, 2021.

[13] Chilam Cheang, Sijin Chen, Zhongren Cui, Yingdong Hu, Liqun Huang, Tao Kong, Hang Li, Yifeng Li, Yuxiao Liu, Xiao Ma, et al. Gr-3 technical report. arXiv preprint arXiv:2507.15493, 2025.

[14] Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, and Shuran Song. Diffusion policy: Visuomotor policy learning via action diffusion. The International Journal of Robotics Research, 2024.

[15] Yu Cui, Yujian Zhang, Lina Tao, Yang Li, Xinyu Yi, and Zhibin Li. End-to-end dexterous arm-hand vla policies via shared autonomy: Vr teleoperation augmented by autonomous hand vla policy for efficient data collection. arXiv preprint arXiv:2511.00139, 2025.

[16] Vincent de Bakker, Joey Hejna, Tyler Ga Wei Lum, Onur Celik, Aleksandar Taranovic, Denis Blessing, Gerhard Neumann, Jeannette Bohg, and Dorsa Sadigh. Scaffolding dexterous manipulation with vision-language models. arXiv preprint arXiv:2506.19212, 2025.

[17] Raphael Deimel and Oliver Brock. A novel type of compliant and underactuated robotic hand for dexterous grasping. The International Journal of Robotics Research, 35(1-3):161–185, 2016.

[18] Dexcel Robotics. https://www.dexcelbot.com/.

[19] Thomas Feix, Javier Romero, Heinz-Bodo Schmiedmayer, Aaron M. Dollar, and Danica Kragic. The grasp taxonomy of human grasp types. IEEE Transactions on Human-Machine Systems, 46(1):66–77, 2016. doi:10.1109/THMS.2015.2470657.

[20] Fourier. https://www.fftai.com/products-fdh6.

[21] Yao Mu Fourier ActionNet Team. Actionnet: A dataset for dexterous bimanual manipulation, 2025. URL https://action-net.org/.

[22] K Grauman, A Westbury, E Byrne, Z Chavis, A Furnari, R Girdhar, J Hamburger, H Jiang, M Liu, X Liu, et al. Ego4d: around the world in 3,000 hours of egocentric video. arxiv 2021. arXiv preprint arXiv:2110.07058, 2021.

[23] Kristen Grauman, Andrew Westbury, Lorenzo Torresani, Kris Kitani, Jitendra Malik, Triantafyllos Afouras, Kumar Ashutosh, Vijay Baiyya, Siddhant Bansal, Bikram Boote, et al. Ego-exo4d: Understanding skilled human activity from first-and third-person perspectives. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 19383–19400, 2024.

[24] Haodong He, Wei Wei, Xinyu Li, et al. Dest: Deep evolving spatial-temporal graph for scalable human-to-robot hand motion retargeting. IEEE Robotics and Automation Letters, 2024.

[25] Ryan Hoque, Peide Huang, David J Yoon, Mouli Sivapurapu, and Jian Zhang. Egodex: Learning dexterous manipulation from large-scale egocentric video. arXiv preprint arXiv:2505.11709, 2025.

[26] Wenlong Huang, Chen Wang, Ruohan Zhang, Yunzhu Li, Jiajun Wu, and Li Fei-Fei. Voxposer: Composable 3d value maps for robotic manipulation with language models. In Conference on Robot Learning (CoRL), 2023.

[27] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al. $\pi_{0.5}$: a vision-language-action model with open-world generalization. arXiv preprint arXiv:2504.16054, 2025.

[28] Yunfan Jiang, Agrim Gupta, Zichen Zhang, Guanzhi Wang, Yongqiang Dou, Yanjun Chen, Li Fei-Fei, Anima Anandkumar, Yuke Zhu, and Linxi Fan. Vima: General robot manipulation with multimodal prompts. In Fortieth International Conference on Machine Learning (ICML), 2023.

[29] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, et al. Openvla: An open-source vision-language-action model. arXiv preprint arXiv:2406.09246, 2024.

[30] Uikyum Kim, Dawoon Jung, Heeyoen Jeong, Jongwoo Park, Hyun-Mok Jung, Joono Cheong, Hyouk Ryeol Choi, Hyunmin Do, and Chanhun Park. Integrated linkage-driven dexterous anthropomorphic robotic hand. Nature communications, 12(1):7177, 2021.

[31] Qixiu Li, Yaobo Liang, Zeyu Wang, Lin Luo, Xi Chen, Mozheng Liao, Fangyun Wei, Yu Deng, Sicheng Xu, Yizhong Zhang, et al. Cogact: A foundational vision-language-action model for synergizing cognition and action in robotic manipulation. arXiv preprint arXiv:2411.19650, 2024.

[32] Qixiu Li, Yu Deng, Yaobo Liang, Lin Luo, Lei Zhou, Chengtang Yao, Lingqi Zeng, Zhiyuan Feng, Huizhi Liang, Sicheng Xu, Yizhong Zhang, Xi Chen, Hao Chen, Lily Sun, Dong Chen, Jiaolong Yang, and Baining Guo. Scalable vision-language-action model pretraining for robotic manipulation with real-life human activity videos. arXiv preprint arXiv:2510.21571, 2025.

[33] Qiyang Li, Zhiyuan Zhou, and Sergey Levine. Reinforcement learning with action chunking. arXiv preprint arXiv:2507.07969, 2025.

[34] Xinghang Li, Minghuan Liu, Hanbo Zhang, Cunjun Yu, Jie Xu, Hongtao Wu, Chilam Cheang, Ya Jing, Weinan Zhang, Huaping Liu, et al. Vision-language foundation models as effective robot imitators. arXiv preprint arXiv:2311.01378, 2023.

[35] Yunfei Li, Xiao Ma, Jiafeng Xu, Yu Cui, Zhongren Cui, Zhigang Han, Liqun Huang, Tao Kong, Yuxiao Liu, Hao Niu, et al. Gr-rl: Going dexterous and precise for long-horizon robotic manipulation. arXiv preprint arXiv:2512.01801, 2025.

[36] Hong Liu, K Wu, P Meusel, N Seitz, G Hirzinger, MH Jin, YW Liu, SW Fan, T Lan, and ZP Chen. Multisensory five-finger dexterous hand: The dlr/hit hand ii. IEEE/ASME Transactions on Mechatronics, 13(2):140–151, 2008.

[37] Izzeddin Liu, Yifan Jiang, Jiayuan Gu, Xi Chen, Huazhe Cui, and Hao Zhang. Roboflamingo: Bridge vision-language foundation models with robot manipulation. arXiv preprint arXiv:2311.01378, 2023.

[38] Guanxing Lu, Wenkai Guo, Chubin Zhang, Yuheng Zhou, Haonan Jiang, Zifeng Gao, Yansong Tang, and Ziwei Wang. Vla-rl: Towards masterful and general robotic manipulation with scalable reinforcement learning. arXiv preprint arXiv:2505.18719, 2025.

[39] Haining Luo and Yiannis Demiris. Tsl: Tracking deformable linear objects for bimanual shoe lacing. IEEE Robotics and Automation Letters, 2025.

[40] Hao Luo, Yicheng Feng, Wanpeng Zhang, Sipeng Zheng, Ye Wang, Haoqi Yuan, Jiazheng Liu, Chaoyi Xu, Qin Jin, and Zongqing Lu. Being-h0: Vision-language-action pretraining from large-scale human videos. arXiv preprint arXiv:2507.15597, 2025.

[41] Jianlan Luo, Charles Xu, Jeffrey Wu, and Sergey Levine. Precise and dexterous robotic manipulation via human-in-the-loop reinforcement learning. arXiv preprint arXiv:2410.21845, 2024.

[42] Siyuan Ma, Hong Zhang, and Xingxing Yang. Robomamba: Multimodal state space model for efficient robot reasoning and manipulation. In IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024.

[43] Yecheng Jason Ma, William Liang, Guanzhi Wang, De-An Huang, Osbert Bastani, Dinesh Jayaraman, Yuke Zhu, Linxi Fan, and Anima Anandkumar. Liv: Language-image representations and rewards for robotic control. In International Conference on Machine Learning (ICML), 2023.

[44] Yecheng Jason Ma, Shagun Sodhani, Dinesh andod Osbert Bastani Jayaraman, Vikash Kumar, and Amy Zhang. Vip: Towards universal visual reward and representation via value-implicit pre-training. In International Conference on Learning Representations (ICLR), 2023.

[45] Ajay Mandlekar, Zhu Yuke, Animesh Garg, Jonathan Booher, Max Spero, Albert Tung, Julian Gao, John Emmons, Anchit Gupta, Emre Orbay, et al. Roboturk: A crowdsourcing platform for robotic skill learning through imitation. In Conference on Robot Learning (CoRL), pages 879–893. PMLR, 2018.

[46] Abby O'Neill, Abdul Rehman, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, Ajay Mandlekar, Ajinkya Jain, et al. Open x-embodiment: Robotic learning datasets and rt-x models: Open x-embodiment collaboration 0. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 6892–6903. IEEE, 2024.

[47] Yuzhe Qin, Yueh-Hua andw Shaowei Liu Wu, Hanxiao Jiang, Ruihan Yang, Yang Fu, and Xiaolong Wang. Dexmv: Imitation learning for dexterous manipulation from human videos. In European Conference on Computer Vision (ECCV), 2022. Foundational work on bridging human hand video to dexterous robot policies.

[48] Ilija Radosavovic, Tete Xiao, Stephen James, Pieter Abbeel, Jitendra Malik, and Trevor Darrell. Real-world robot learning with masked visual pre-training. In Conference on Robot Learning, pages 416–426. PMLR, 2023.

[49] Shadow Dexterous Hand. https://shadowrobot.com/dexterous-hand-series/.

[50] Lin Shao, Yuzhe Zhang, Jiaming Zhang, Kexin Zhang, Weiming Wang, and Danfei Xu. Anyteleop: A general vision-based dexterous robot arm-hand teleoperation system. In Robotics: Science and Systems (RSS), 2024.

[51] Sharpa. https://www.sharpa.com/.

[52] Ananye Shaw, Kenneth and Agarwal and Deepak Pathak. Leap hand: Low-cost, efficient, and anthropomorphic hand for robot learning. In Robotics: Science and Systems (RSS), 2023. URL https://arxiv.org/abs/2309.06440.

[53] Kenneth Shaw, Shikhar Bahl, and Deepak Pathak. Videodex: Learning dexterity from internet videos. In Conference on Robot Learning, pages 654–665. PMLR, 2023.

[54] SimLab. Allegro hand v4.0 user manual, 2015. http://www.simlab.co.kr/Allegro-Hand.htm.

[55] Aravind Sivakumar, Kenneth Shaw, and Deepak Pathak. Robotic telekinesis: Learning a robotic hand-arm teleoperation interface from rgb cameras. In Robotics: Science and Systems (RSS), 2022.

[56] Octo Model Team, Dibya Ghosh, Homer Walke, Karl Pertsch, Kevin Black, Oier Mees, Sudeep Dasari, Joey Hejna, Tobias Kreiman, Charles Xu, et al. Octo: An open-source generalist robot policy. arXiv preprint arXiv:2405.12213, 2024.

[57] OpenLoong Baihu Team. Openloongdata-v1.0. https://www.openloong.org.cn/en/datasets/baihu, 2025.

[58] Unitree. https://www.unitree.com/cn/Dex5-1.

[59] Chen Wang, Linxi Fan, Jiankai Sun, Ruohan Zhang, Li Fei-Fei, Danfei Xu, Yuke Zhu, and Anima Anandkumar. Mimicplay: Long-horizon imitation learning by watching human play. arXiv preprint arXiv:2302.12422, 2023.

[60] Junjie Wen, Yichen Zhu, Jinming Li, Zhibin Tang, Chaomin Shen, and Feifei Feng. Dexvla: Vision-language model with plug-in diffusion expert for general robot control. arXiv preprint arXiv:2502.05855, 2025.

[61] Ruoshi Wen, Jiajun Zhang, Guangzeng Chen, Zhongren Cui, Min Du, Yang Gou, Zhigang Han, Junkai Hu, Liqun Huang, Hao Niu, et al. Dexterous teleoperation of 20-dof bytedexter hand via human motion retargeting. arXiv preprint arXiv:2507.03227, 2025.

[62] Kun Wu, Chengkai Hou, Jiaming Liu, Zhengping Che, Xiaozhu Ju, Zhuqin Yang, Meng Li, Yinuo Zhao, Zhiyuan Xu, Guang Yang, et al. Robomind: Benchmark on multi-embodiment intelligence normative data for robot manipulation. In Robotics: Science and Systems (RSS) 2025. Robotics: Science and Systems Foundation, 2025. URL https://www.roboticsproceedings.org/rss21/p152.pdf.

[63] Manuel Wüthrich, Felix Bauer, Isaac Garcia-Camburg, Felix Widmaier, et al. Trifinger: An open-source robot for learning dexterity. In Conference on Robot Learning (CoRL), pages 1871–1882. PMLR, 2020.

[64] Zhou Xian, Nikolaos Gkanatsios, Theophile Gervet, Tsung-Wei Ke, and Katerina Fragkiadaki. Chaineddiffuser: Unifying trajectory diffusion and keypose prediction for robotic manipulation. In 7th Annual Conference on Robot Learning, 2023. URL https://openreview.net/forum?id=W0zgY2mBTA8.

[65] Andy Zeng, Pete Florence, Jonathan Tompson, Stefan Welker, Jonathan Chien, Maria Attarian, Travis Armstrong, Ivan Krasin, Dan Duong, Vikas Sindhwani, et al. Transporter networks: Rearranging the visual world for robotic manipulation. In Conference on Robot Learning, pages 726–747. PMLR, 2021.

[66] Yifan Zhong, Xuchuan Huang, Ruochong Li, Ceyao Zhang, Zhang Chen, Tianrui Guan, Fanlian Zeng, Ka Num Lui, Yuyao Ye, Yitao Liang, et al. Dexgraspvla: A vision-language-action framework towards general dexterous grasping. arXiv preprint arXiv:2502.20900, 2025.

## Contributions and Acknowledgements

Hardware Jiajun Zhang, Zhigang Han, Guangzeng Chen, Zhongren Cui, Min Du, Hao Niu, Yang Gou, Zeyu Ren, Wenlei Liu, Mingyu Lei, Liwei Zheng, Xiao Zhang

Control and System Liqun Huang, Ruoshi Wen, Zhongren Cui, Zhengming Zhu, Zeyu Ren, Zhuohang Li, Haoxiang Zhang

Model and Data Haixin Shi, Wei Xu, Ruoshi Wen, Liqun Huang, Weiheng Zhong, Yutao Ouyang, Zhuohang Li, Yunfei Li, Yifei Zhou, Yuxiao Liu, Xiao Ma

Supervisor Hang Li

We thank Jinming Guo, Zetian Li, and Degong Yang for their help on data curation and system maintenance. We are sincerely grateful to all teleoperators and annotators for their dedicated efforts on data collection and annotation.

This work is presented for research purposes only. The technology described in this paper will not be incorporated into any ByteDance product.

## Appendix

## Grasping Capability

![](images/170d10df16eaec3bcf9014db53733e2b973e25e44a59607261c7f1a63d3b7068.webp)  
Figure 9 ByteDexter V2 demonstrates human-like grasping, with a workspace that supports 33 grasp types.
