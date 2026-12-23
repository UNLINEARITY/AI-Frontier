# Universal Brain Model: A unified architecture to scale with human brain activity

[Official source](https://github.com/facebookresearch/universal-brain)

## 1 Introduction

A variety of brain recording devices. The human brain is studied through a myriad of different devices to capture distinct aspects of brain activity, with temporal resolutions ranging from milliseconds (e.g., MEG, EEG) to seconds (e.g., fMRI) and spatial resolutions from sub-millimeters (e.g., iEEG) to centimeters (fNIRS). These devices allow researchers to study perception and language, monitor physiological states and sleep stages, and identify biomarkers to diagnose, predict, and treat brain disorders. However, this diversity has led to fragmented datasets, models, and evaluation protocols, making it difficult to transfer findings and regularities across studies.

Siloed models. Following other scientific fields, where models trained on large datasets now predict the structure of proteins (Jumper et al., 2021) and atoms (Wood et al., 2025), neuroscience has begun to build data-driven models of the brain. However, in spite of recent efforts (Xiao et al., 2025; Han et al., 2025; Guo et al., 2026) (reviewed by Yang et al., 2026b), most models focus on a single domain or device at a time (Kostas et al., 2021; Jiang et al., 2024; El Ouahidi et al., 2025; Jayalath et al., 2025; Huang et al., 2026; Jayalath and Parker Jones, 2026; Wang et al., 2023a; Dong et al., 2024; Wang et al., 2026a; Lane et al., 2026; Jung et al., 2025a; Li et al., 2026; Chae et al., 2026). In addition, each of these models uses a separate architecture and a fraction of the data available publicly. Consequently, data-scarce devices such as MEG and fNIRS lag behind. Moreover, almost all models ignore the metadata associated with brain recordings (e.g., stimuli, behavior, clinical states).

Siloed evaluation. Model evaluation is equally fragmented. Benchmarks typically cover a single device: EEG benchmarks span many paradigms (Banville et al., 2026; Kastrati et al., 2025; Xiong et al., 2026; Wu et al., 2025a; Kontras et al., 2026; Lu et al., 2026; Chen et al., 2026b), but those for MEG, iEEG and fMRI mostly target one dataset or application, such as speech decoding from MEG (Landau et al., 2025), movie decoding or epilepsy from iEEG (Zahorodnii et al., 2025; Chau et al., 2026; Duan et al., 2026) and visual decoding or encoding models with fMRI (Xia et al., 2024; Kneeland et al., 2025; Gifford et al., 2024). As a result, no benchmark evaluates a broad set of cognitive and clinical tasks across those devices, and models cannot be easily compared across devices. In parallel, existing evaluations have not yet settled whether pretraining helps: the gains of foundation models over task-specific models or randomly initialized copies of themselves vary with the protocol and are generally small (Banville et al., 2026; Kontras et al., 2026; Chen et al., 2026b; Jeon et al., 2026; Lane et al., 2026).

Our approach. To address both challenges, we introduce Universal Brain Model, a single architecture trained on more than 100,000 hours of EEG, MEG, iEEG, fMRI and fNIRS recordings from more than 35,000 individuals. To evaluate it, we extend NeuralBench (Banville et al., 2026) from EEG to MEG, iEEG, fMRI and fNIRS, with 74 cognitive, physiological and clinical tasks.

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/e1/e104c91ca72ef908c93b428fa78d0201ae0b4fb8aaa4bfbab157fba79b724a4a.png)

Figure 2 Universal Brain Model and NeuralBench. (a) Universal Brain Model is trained to predict masked brain tokens and the stimulus features extracted by frozen pretrained models (Section A.4). (b) NeuralBench. Left: the encoder is systematically adapted to each task through different probing and finetuning methods (Section A.1.7). Middle:

p. 3

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/53/53d28c5c18f1a954b872f7fdf6ff03c67db592c0c7158bbfdaaa769099c6ea63.png)

Figure 3 Performance across devices. (a) NeuralBench score (full finetuning; 0=dummy, 100= perfect) of the ten best models and of the worst model per device, ± s.e.m. over three finetuning seeds. (b) NeuralBench score against number of parameters (handcrafted features at 0); ringed: the best other foundation model of each device. (c) Rank of Universal

p. 5

![Figure 4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/f5/f5614c5867bf26b585544d1648d372e7b4eb7b06c9261bf656dc80d167e1925e.png)

Figure 4 Scaling and ablations of Universal Brain Model, pretrained jointly on EEG, MEG, iEEG, fMRI and fNIRS with the stimulus targets, from xtiny to large. The model compared in Section 3 is Universal Brain Model large (Section A.4). (a) Validation loss of each device’s masked tokens on held-out recordings (without the stimulus terms) against training

p. 6

![Figure 6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/bf/bff401a922ae90257c039fe512f1d94ebed50b9835e1637f132475abaca449c4.png)

Figure 6 Reconstruction capabilities. Universal Brain Model’s reconstructions from partial MEG and fMRI, without finetuning, on recordings held out of pretraining. (a) Stimulus reconstruction: stimulus features predicted from brain activity alone, projected onto the first principal component of the true features and averaged over the recordings of one

p. 10
