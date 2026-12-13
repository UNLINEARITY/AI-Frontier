# Alpamayo 2 Edge for Robotics

[Official source](https://huggingface.co/nvidia/Alpamayo2-Edge-Robotics)

## Model Overview:

This model is intended for non-commercial, academic research purposes only.

NVIDIA Alpamayo 2 Edge for Robotics is a 2.6B-parameter vision-language-action model for embodied navigation across indoor and outdoor environments. It builds on the Cosmos 3 Edge backbone and action-expert architecture of Alpamayo 2 Edge. Given a history of camera frames and a goal, which is an instruction in words or a position ahead, the model predicts eight waypoints in the robot's body frame for a compatible motion controller to execute. The backbone can also answer questions about camera images in text.

Alpamayo 2 Edge for Robotics was developed by NVIDIA. This model is for research and development only.

Developers and researchers working on robot navigation who need a compact pretrained model that predicts waypoints from camera frames and a goal. The model serves as a pretrained checkpoint for embodiment-specific fine-tuning, which adapts waypoint prediction to a robot's camera configuration, dynamics, and navigation tasks. The code repository provides standalone PyTorch inference for the checkpoint, its closed-loop evaluation on R2R-CE and RxR-CE in Habitat, and a sample of fine-tuning the checkpoint for the Unitree G1 humanoid.

Network Architecture: Other: Vision-Language-Action (VLA) model with a vision-language model (VLM) backbone and a diffusion-based action decoder.

This model was developed based on: Cosmos 3 Edge (VLM backbone) with a diffusion-based action decoder.

Backbone: 2.44B parameters (1.95B language model with its output head, 0.41B vision encoder, 0.08B projector)

Other Properties Related to Input: Every prediction names one of the two embodiments of the checkpoint. An embodiment sets what the goal is, how the waypoints are spaced and whether the model is given a pose history:

Indoor navigation demonstrations were generated using scenes from Matterport3D (license agreement), HM3D (academic-use agreement), InteriorGS (terms of use), VLNverse (Kujiale) (scene license), and Habitat-GS.

For off-road navigation training, we used vehicle recordings from TartanDrive (CC BY 4.0, Triest et al.), TartanDrive 2.0 (CC BY 4.0, Sivaprakasam et al.), and GOOSE (CC BY-SA 4.0, Mortimer et al.).

Properties (Quantity, Dataset Descriptions, Sensor(s)): The training corpus includes hundreds of thousands of indoor navigation episodes, hundreds of off-road recordings, and over a million visual question-answer pairs. It combines simulated camera views, real-world camera and vehicle pose recordings, trajectory actions, and text. The text includes English route instructions, object goals, and questions and answers about images.

Properties (Quantity, Dataset Descriptions, Sensor(s)): The evaluation covers over ten thousand indoor navigation episodes. The table below gives the count for each benchmark split. Observations are simulated RGB images paired with route instructions or object goals. R2R-CE and RxR-CE use Matterport3D scenes and HM3D-OVON uses HM3D scenes, rendered in Habitat with a front-facing RGB camera. VLNVerse and INSIGHT-Bench run in Isaac Sim.

Closed-loop navigation on every episode of the splits below: R2R-CE, RxR-CE and HM3D-OVON in Habitat, VLNVerse and INSIGHT-Bench in Isaac Sim. The score is the success rate of each benchmark, by its own criterion: in general, the share of episodes in which the model stops within the benchmark's success distance of the goal. Higher is better.

Benchmark Split Episodes Success rate (%) R2R-CE val_unseen 1,839 73.08 RxR-CE val_unseen, English instructions 3,669 76.48 HM3D-OVON val_seen 3,000 64.77 HM3D-OVON val_unseen 3,000 63.27 VLNVerse val_unseen, fine-grained instructions 825 84.73 VLNVerse val_unseen, coarse-grained instructions 835 64.91 INSIGHT-Bench All episodes 1,097 56.79

A prediction sees at most eight frames: the current one and up to seven earlier ones, spread evenly over the episode.

For offroad, the model needs odometry up to the current frame and a goal point a short way ahead on the path.

The closed-loop evaluation does not cover offroad.

NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. Developers should work with their internal model team to ensure this model meets requirements for the relevant industry and use case and addresses unforeseen product misuse. Please make sure you have proper rights and permissions for all input image and video content; if image or video includes people, personal health information, or intellectual property, the image or video generated will not blur or maintain proportions of image subjects included. Please report model quality, risk, security vulnerabilities or NVIDIA AI Concerns here.
