# GR-2: A Generative Video-Language-Action Model with Web-Scale Knowledge for Robot Manipulation

[Official source](https://arxiv.org/abs/2410.06158)

## Abstract

We present GR-2, a state-of-the-art generalist robot agent for versatile and generalizable robot manipulation. GR-2 is first pre-trained on a vast number of Internet videos to capture the dynamics of the world. This large-scale pre-training, involving 38 million video clips and over 50 billion tokens, equips GR-2 with the ability to generalize across a wide range of robotic tasks and environments during subsequent policy learning. Following this, GR-2 is fine-tuned for both video generation and action prediction using robot trajectories. It exhibits impressive multi-task learning capabilities, achieving an average success rate of 97.7% across more than 100 tasks. Moreover, GR-2 demonstrates exceptional generalization to new, previously unseen scenarios, including novel backgrounds, environments, objects, and tasks. Notably, GR-2 scales effectively with model size, underscoring its potential for continued growth and application. Project page: https://gr2-manipulation.github.io.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d274bba0e5c7a837d69c3436113e38b4fb0857d0/objects/sha256/fb/fbfbd7c63ac3c503dfccd900c933d73c528341477da77ecf8231b3929d438afa.png)

Figure 1: Overview. GR-2 undegoes two stages of training: video generation pre-training and robot data fine-tuning.

p. 2

![Figure 9](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/524959f22c3c2d51996bae667d87bf0ddaac511e/objects/sha256/92/925391a9cf24e0247944886536fb37c7cd6c77ccfdb681f945490acf71eef438.png)

Figure 9: Success Rates of End-to-End Bin Picking.

p. 8
