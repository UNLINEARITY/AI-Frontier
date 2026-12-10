---
id: stepfun:reasonedit
title: ReasonEdit: Towards Reasoning-Enhanced Image Editing Models
source_url: https://github.com/stepfun-ai/Step1X-Edit
source_sha256: 5da5f39f4f6fe46b7a8c646adc8af00f96253bd32a062ffb7947ad47367c7d1f
ocr_sha256: 8a3005db6943eb53c55a32915eb8f23b057e686c39120b188ec4f71af195b300
---

# ReasonEdit: Towards Reasoning-Enhanced Image Editing Models

Step1X-Image Team

StepFun

https://github.com/stepfun-ai/Step1X-Edit

## Abstract

Recent advances in image editing models have shown remarkable progress. A common architectural design couples a multimodal large language model (MLLM) encoder with a diffusion decoder, as seen in systems such as Step1X-Edit and Qwen-Image-Edit, where the MLLM encodes both the reference image and the instruction but remains frozen during training. In this work, we demonstrate that unlocking the reasoning capabilities of MLLM can further push the boundaries of editing models. Specifically, we explore two reasoning mechanisms, thinking and reflection, which enhance instruction understanding and editing accuracy. Based on that, our proposed framework enables image editing in a thinking-editing-reflection loop: the thinking mechanism leverages the world knowledge of MLLM to interpret abstract instructions, while the reflection reviews editing results, automatically corrects unintended manipulations, and identifies the stopping round. Extensive experiments demonstrate that our reasoning approach achieves significant performance gains, with improvements of ImgEdit (+4.3%), GEdit (+4.7%), and Kris (+8.2%) when initializing our DiT from the Step1X-Edit (ReasonEdit-S), and also outperforms previous open-source methods on both GEdit and Kris when integrated with Qwen-Image-Edit (ReasonEdit-Q).

## 1 Introduction

Image editing with diffusion models has witnessed rapid progress, moving from early mask-based approaches such as BrushNet $[22]$ and PowerPaint $[60]$, to instruction-driven systems like InstructPix2Pix $[7]$ and OmniGen $[53]$, and more recently to multimodal frameworks that integrate an MLLM encoder with a diffusion decoder, like Step1X-Edit $[33]$ and Qwen-Image-Edit $[50]$. These advances have substantially improved controllability and usability, enabling more diverse and flexible image editing. However, state-of-the-art instruction-based methods still face challenges in generalizing instructions, as most models keep MLLM encoders frozen during training. As a result, current models exhibit limited visual reasoning capabilities, which restricts their ability to handle complex or abstract instructions. More importantly, such limitations prevent them from benefiting fully from test-time scaling, a paradigm that has driven significant improvements in language models.

![](images/2e56db3aa808594f07cbb1984bc0c82084094a91b100cf62feb9d9364ddf62da.webp)

![](images/c82c1a500f9549803548436b78c1fab30cd546c284f63b7f5229ca165a5e0a45.webp)

![](images/f5fd712acc833a21b2f89437e74312cd8374228a18f13629d54b5089f7b5340b.webp)  
Figure 1. ReasonEdit achieves progressive performance gains, employing Thinking to interpret abstract instructions and Reflection to audit and correct the initial results.

Turning to the visual reasoning domain, recent advances have explored reasoning-enhanced visual generation through unified understanding and generation $[11, 28, 46]$, reflection-based refinement $[26, 51]$, and chain-of-thought modeling $[20, 48, 57]$. These studies highlight the potential of reasoning for controllable and efficient generation. For instance, BAGEL $[11]$ introduces a thinking mode that leverages the world knowledge of MLLMs to interpret abstract instructions in image generation and editing, while OmniGen2 $[51]$ integrates reflection capabilities of MLLMs into generation. Despite these advances, most existing efforts remain centered on image generation $[6, 23]$, leaving the application of reasoning to image editing largely underexplored. A key underlying challenge lies in the substantial hallucinations of MLLMs during paired image understanding $[12, 19]$, particularly in capturing the differences between reference and edited results $[15, 47]$ and in generating appropriate refined instructions for subsequent editing.

To this end, we propose ReasonEdit, a fundamental editing model with two reasoning capabilities: thinking and reflection. The former primarily transforms ambiguous, colloquial, and informal editing instructions into clear, standardized, and actionable directives by constructing Thinking Pairs, which are structured as abstract-to-concrete instruction pairs. The latter is designed to perform iterative self-correction, refinement, and termination during the editing process by restructuring the paired image understanding as multiple cascaded single-image understanding tasks. We achieve this by constructing Reflection Triples that form an iterative cycle defined by three core image states: <original image, editing instructions, edited image, reflection instructions, reflection-corrected image, VIEScore [25]>. To train these image editing reasoning capabilities, our architecture integrates a MLLM as the Reasoner and a DiT as the Generator. We employ a multi-stage training strategy: initially, the model is trained independently on image editing and thinking tasks, followed by a joint training phase. This progressive approach simplifies the learning objectives at each stage, leading to smoother convergence and a more effective, gradual acquisition of both editing and reasoning capabilities. Our contributions can be summarized as follows:

![](images/70bcfdd559ad9a65660a2e79308bc1943e612e261398b7d419c97ec9c3559750.webp)  
Figure 2. Illustration of the ReasonEdit's reasoning capabilities. The thinking module illustrates how a model decomposes abstract instructions into clear, actionable commands. The reflection pipeline, conversely, showcases the model's ability to perform an iterative self-correction loop, refining an intermediate generated image to achieve a more accurate final result.

\- A reasoning-enhanced editing model that natively supports a thinking–editing–reflection workflow. Thinking mode allows parsing original instructions leveraging the world knowledge of MLLMs, enabling the model to tackle more complex editing tasks. Reflection mode enables iterative refinement by reviewing and correcting the results of previous edits.

\- A comprehensive data construction pipeline consisting of <original image, editing instructions, edited image, reflection instructions, reflection-corrected image, VI-EScore>, which supports end-to-end training of the thinking-editing-reflection loop.

\- A flexible training framework that demonstrates consistent performance gains by initializing our DiT from advanced models, such as ReasonEdit-S (based on Step1X-Edit) improving ImgEdit (+4.3%), GEdit (+4.7%), and Kris (+8.2%); and ReasonEdit-Q (based on Qwen-ImageEdit) yielding ImgEdit (+2.8%), GEdit (+3.4%), and Kris (+6.1%), while outperforming previous open-source methods on GEdit and Kris.

## 2 Related Work

### 2.1 Image Editing Models

Diffusion models have demonstrated remarkable progress in generative modeling, particularly for producing high-fidelity and diverse image editing results. Early approaches, such as BrushNet [22], BrushEdit [27], PowerPaint [60], and FLUX.1-Fill-dev [3], typically employ an edit-area mask together with textual instructions to achieve localized and high-quality edits. Beyond mask-based control, recent works have further explored enhancing editing controllability by incorporating multiple visual conditions. For instance, OminiControl [45], ACE [16], and ACE++ [36] unify diverse conditional signals such as depth maps and keypoints within a single model, thereby enabling more flexible and versatile editing capabilities.

While visual conditions offer precise control, they raise the usage threshold. In contrast, instruction-based models enable editing through natural language, but often struggle to align semantic understanding with fine-grained manipulation. Pioneering efforts such as Instruct-Pix2Pix [7], MagicBrush [56], UltraEdit [59], AnyEdit [55], and OmniGen [53] construct large-scale instruction–image pairs to support purely instruction-driven editing, yet still face challenges in fidelity and quality. Recent approaches address this challenge by leveraging priors from advanced text-to-image models [2, 4, 8], as in ICEdit [58], Hidream-E1 [17], and FLUX.1-Kontext-dev [5]. Another line of work integrates multimodal large language model encoders with diffusion decoders, such as Qwen2VL-Flux [34], MetaQueries [39], BLIP3-o [9], UniWorld-v1 [31], Step1X-Edit [33], and Qwen-Image-Edit [50].

Although existing models have achieved notable progress in instruction-based editing, their reliance on frozen MLLM encoders limits performance on complex or abstract instructions. Motivated by this, ReasonEdit unlocks the reasoning capability of MLLMs through joint optimization with the diffusion decoder, thereby improving semantic understanding and extending the boundaries of controllable image editing.

### 2.2 Reasoning-Enhanced Visual Generation

The test-time scaling paradigm has rapidly extended from language to multimodal domains, giving rise to several reasoning-enhanced visual generation models. ThinkDiff [37] introduces multimodal in-context reasoning into diffusion models via a “think-then-diffuse” inference scheme, while BAGEL [11] enables a thinking mode by jointly training visual understanding and generation tasks. In addition to pre-thinking mechanisms before generation, some works explore reflection strategies to refine outputs, such as OmniGen2 [51] and Reflect-DiT [26]. Others, including ImageCoT [57], MINT [48], and IRG [20], employ multimodal chain-of-thought reasoning to guide generation. Beyond text-to-image, GoT [14] integrates reasoning with diffusion models using large-scale reasoning-chain data for controllable generation and editing. Uni-CoT [41] further decomposes multimodal chain-of-thought learning into macro-and micro-level components with auxiliary tasks, enabling efficient training for complex reasoning.

Compared with the above approaches, ReasonEdit focuses more on exploring thinking and reflection mechanisms for editing tasks, enhancing instruction understanding and editing accuracy. While Uni-CoT $[41]$ is a concurrent work, our method adopts different base models, training data composition, and training paradigm.

## 3 Method

This section introduces the training data construction and the training of our model. We first elaborate on the construction of our edit reasoning data. Following this, we describe the training of the proposed REASONEDIT, in which we present the model design, the multi-stage training strategy. Finally, and a thorough account of the specific training details, ensuring clarity of the our method.

### 3.1 Data Construction

To facilitate supervised fine-tuning of our reasoning model, we have developed two distinct datasets: thinking and reflection. The former consists of abstract instruction-clear multi-step decomposition instruction pairs, while the latter includes triples that encompass multiple cascaded single-image understanding tasks.

Thinking Pairs consist of abstract-to-concrete instruction pairs. Each pair links an abstract instruction, which captures a user's original request in ambiguous, colloquial, or informal language, with its corresponding set of concrete, actionable commands. The concrete counterpart translates the initial user intent into one or more precise, standardized, and executable directives. For instance, the abstract entry “symptoms of potassium deficiency in leaves” is paired with the concrete command “Render the leaves yellow and desiccate the leaf tips.” For more complex requests, this structure facilitates a logical decomposition into a single, cascaded sequence of directives. As an illustration, a multifaceted request like “Make the image more dramatic with a vintage feel” is deconstructed into a single, composite instruction:

“Increase the image contrast. Apply a sepia tone filter. Add a subtle vignette effect”.

To construct the Thinking Pairs dataset, we devised a three-step process combining categorization, annotation, and review, leveraging different advanced Vision-Language Models (VLMs) as annotators. First, we classified a large pool of raw instructions as either already clear or as abstract and complex. Then, in a two-way annotation process, we generated the corresponding abstract instructions for the clear commands and decomposed the complex instructions into clear, actionable sub-directives. Finally, a rigorous review ensured that each pair met our specific abstract-to-concrete requirements. We also supplemented the dataset with a small number of simple instructions that did not require rewriting. This ensures our model can learn to handle both complex requests by decomposing them and simple requests by outputting them directly.

The Thinking Pairs dataset is built from an initial 500k image-instruction pair pool, which we categorize into 112k complex and 388k simple instructions. After annotating the entire set, a rigorous review process selects 150k high-quality abstract-to-concrete pairs. Specifically, 62k of these pairs come from simplifying complex instructions, and 88k are created by adding an abstract layer to simple ones. To ensure versatility, we also include 50k pairs of simple, unedited instructions. The final dataset totals 200k carefully curated pairs.

Reflection Triples is constructed from a large collection of existing image-editing pairs, designed to facilitate a model's multi-step, cascaded reasoning capabilities. Each core triple consists of an <Input Image>, a <Generated Image>, and a <Target Image>. This structure models a chained editing process: the <Generated Image> represents an intermediate output from an initial edit on the <Input Image>, providing the crucial context for a multi-round, single-image reflection process through which the model evaluates the generated output and performs subsequent adjustments to produce the refined <Target Image>. In some instances, the generated image and the target image are identical if no further edits are required.

To mitigate hallucination issues inherent in single-pass, dual-image evaluation, we designed a multi-round, single-image reflection pipeline to enable robust reflection. This process begins by generating a target image description based on the input image and instruction, which acts as a faithful and concise blueprint for the intended outcome. A quantitative evaluation then provides a consistency score and rationale, with metrics designed to assess the presence of conflicts, omissions, and hallucinations. This comprehensive evaluation serves as a strong prior for the final reflection and decision-making phase, where the model assesses the edit's success using the original image, the generated image, and the original instruction as a basis. The process yields one of three conclusions: Successful Edit: Indicated by reasoning content and a $\langle \# \text{Success} \rangle$ tag, signifying consistency between the generated and target images. Refinable Edit: For edits that are not fully successful but allow for refinement, reasoning content and a $\langle \# \text{Reflection} \rangle$ tag are returned, along with a secondary editing instruction based on the generated image. Failed Edit: If an edit fails due to irrecoverable flaws, reasoning content and a $\langle \# \text{Failed} \rangle$ tag are provided. Furthermore, the model conducts a final scoring of the generated image, assessing both semantic accuracy and image quality, to determine the optimal round at which the iterative process should terminate.

The Reflection Triples is constructed from an initial pool of 500k image-editing pairs. To diversify the modalities of intermediate images, we generate an additional 500k images using four mainstream editing methods $[5, 33, 38, 43]$. We then apply our previously described reflection pipeline, utilizing an advanced VLM to automate the process. After a final, rigorous manual screening, the curation yields 180k valid data pairs, with an approximate ratio of 3:1:1 for success, reflection, and failed examples. We then utilize GPT-4.1 $[38]$ to evaluate the VIEScore for each of these 180k valid data pairs.

### 3.2 Training

With the reasoning-enhanced dataset, we utilize a multi-stage training strategy to effectively integrate reasoning and image editing capabilities into a single unified model.

#### 3.2.1 Model Design

As shown in Fig. 3, our model integrates an MLLM as the Reasoner and a DiT [40] as a Generator. Specifically, we directly adopt Step1X-Edit [33] and Qwen-Image-Edit [50] as our base architectures, which employ Qwen2.5VL 7B Instruct [1] for text embedding and a DiT as their diffusion heads, initialized from these respective models. In contrast to the original base models, we enhance the MLLM and diffusion transformer with Thinking and Reflection capabilities on image editing. This is achieved through a multi-stage training strategy and subsequent fine-tuning on our reasoning-enhanced dataset, thereby progressively refining the model's performance. It is important to note that, while Step1X-Edit and Qwen-Image-Edit serve as our chosen implementations, our proposed method is broadly applicable across various image editing approaches.

#### 3.2.2 Multi-stage Training

Prior work highlights that such reconciliation often necessitates dedicated architectural advancements, for instance, in vision encoders $[35, 42, 49]$, to mitigate conflicts during early joint training on both understanding and generation. To address these complex dynamics and effectively integrate enhanced reasoning with generative processes, we adopt a multi-stage training strategy. This progressive approach decomposes the intricate joint optimization into simpler, focused tasks: initially cultivating the MLLM's explicit Thinking and Reflection, subsequently adapting the Generator (DiT) to these refined MLLM on image editing, and culminating in a comprehensive joint fine-tuning of both components to achieve superior overall performance.

REASONING LEARNING STAGE . This initial stage is dedicated to cultivating the MLLM's explicit Thinking and Reflection capabilities tailored for image editing tasks. To efficiently adapt the model while mitigating catastrophic forgetting of its foundational knowledge, and to isolate reasoning training, we employ Low-Rank Adaptation (LoRA) [18] on the linear layers in attention modules. During this phase, the DiT remains frozen. Training is conducted on the constructed Thinking Pairs and Reflection Triples datasets (cf. Sec. 3.1), optimizing with a standard Next Token Prediction (NTP) loss,

$$
\mathcal {L} _ {\mathrm{NTP}} = \mathbb {E} _ {t _ {i}} \left[ - \sum_ {k = 1} ^ {L} \log p _ {\theta} (t _ {k} | t _ {1}, t _ {2}, \dots , t _ {k - 1}) \right]\tag{1}
$$

where $t_{k}$ represents the k-th token in a sequence of length L, and $p_{\theta}$ is the probability predicted by the MLLM parameterized by $\theta$.

EDIT LEARNING STAGE . Following the dedicated tuning of the MLLM's reasoning abilities, this stage focuses on adapting the Generator, specifically the DiT model. To leverage the MLLM's refined contextual understanding without interference, its parameters are kept frozen throughout this phase. The DiT is trained using a flow matching loss [32], with a dual objective that encompasses both text-to-image (T2I) generation and direct image editing tasks. Including T2I data is crucial; their significantly larger scale and broader domain coverage are instrumental in enriching the model's general generative knowledge, which in turn substantially improves its proficiency in diverse editing scenarios. The flow matching loss is formulated as,

$$
\mathcal {L} _ {\mathrm{FM}} = \mathbb {E} _ {t \sim U (0, 1), x _ {0} \sim \mathcal {D}, x _ {1} \sim \mathcal {N} (0, I), c} \| u _ {t} (x | c) - v _ {t} (x | x _ {0}, c) \| _ {2} ^ {2}\tag{2}
$$

where t is uniformly sampled from $[0,1]$, $x_{0}$ is a data point from the dataset D, $x_{1}$ is standard Gaussian noise, and c represents the conditioning information (e.g., a text or a reference image). The DiT model $u_{t}$ is trained to predict the target vector field $x_{1}-x_{0}$ at the interpolated point $x_{t}=(1-t)x_{0}+tx_{1}$.

UNIFIED TUNING STAGE . After the preceding stages, this final stage unifies and jointly fine-tunes both the MLLM and the DiT. This comprehensive joint optimization is crucial for ensuring that the understanding and generative processes seamlessly complement each other. The joint training loss for this stage is formulated as,

![](images/a5256b859681851b7387237764ac52dba36e8d84e696d56a35927b64a9e7f68a.webp)  
Figure 3. The model architecture and inference pipeline of REASONEDIT are structured around two core components: the Thinking and Reflection processes which serve as the Reasoner, and a DiT acting as the Generator. These Reasoner and Generator modules undergo a multi-stage training process. During inference, they operate in an interleaved and sequential manner, progressively yielding more precise image editing results through their integrated Thinking and Reflection capabilities.

$$
\mathcal {L} _ {\text { joint }} = \mathcal {L} _ {\mathrm{FM}} + \omega_ {\mathrm{NTP}} \cdot \mathcal {L} _ {\mathrm{NTP}}\tag{3}
$$

#### 3.2.3 Training Details

We utilized Step1X-Edit V1.1 [44] and Qwen-ImageEdit [50] as our pretrained models. The first reasoning learning stage involved training the MLLM on 32 H800 GPUs (4 nodes, 8 GPUs/node) for 16 hours, completing 50,000 steps with an initial learning rate of $1 \times 10^{-4}$. The second edit learning stage scaled to 128 GPUs (16 nodes, 8 GPUs/node), training for 38.9 hours and 28,000 steps at a learning rate of $1 \times 10^{-5}$. During this stage, we use in-house 14.4M T2I samples and 2.4M image editing samples for training. The final stage consisted of 20 hours of training, completing 12,000 steps with a learning rate of $6 \times 10^{-6}$ and the NTP loss weight $\omega_{\mathrm{NTP}}$ of 0.1. Similar to BAGEL [11] and Mogao [30], during this stage, FlexAttention [13] and a packed data format [10] were utilized to support efficient hybrid training for both understanding and generation tasks, especially on the Reflection Triples. To optimize training performance and scalability, distributed training employed several parallelization strategies. Specifically, the MLLM and the Connector utilized sequence parallelism and Deep

Speed Ulysses [21]. For the DiT, both tensor parallelism and sequence parallelism were applied, enabling effective scaling across multiple nodes and GPUs and accelerating the training process.

## 4 Experiments

### 4.1 Experimental Settings

Benchmark. We conduct our experiments on three widely-used benchmarks: GEdit-Bench [33] and ImgEdit-Bench [54] for evaluating broad and comprehensive foundational image editing capabilities, and KRIS-Bench [52] for assessing a model's advanced reasoning skills and ability to interpret abstract instructions. These benchmarks collectively enable a thorough evaluation of our model's performance, ranging from foundational editing tasks to complex, abstract reasoning challenges.

Metrics. For the GEdit-Bench, we evaluate performance using three metrics-Semantic Consistency (SQ), Perceptual Quality (PQ), and an Overall Score (O)-which are automatically assessed by VIEScore $[24]$ using GPT-4.1. On the ImgEdit-Bench, we use GPT-4.1 to assign 1-5 ratings across three dimensions-instruction adherence, image-editing quality, and detail preservation—where the final score for the latter two is capped by instruction adherence. On the KRIS-Bench, we use GPT-4o to assign 1-5 ratings across four dimensions-Visual Consistency, Visual Quality, In-

![](images/7df108e1ce8b538837426e3300e5cbbf6db8da4173daf3e6f49312d126321f6e.webp)  
[Instruction] Modify this photo to be set in a desert.

Figure 4. Comprehensive qualitative evaluation of leading image editing models. The results demonstrate that our proposed approach, which incorporates thinking and reflection mechanisms, significantly outperforms the editing model.

struction Following, and the novel Knowledge Plausibility, which assesses consistency with real-world knowledge.

### 4.2 Experimental Results

Quantitative results are first reported on GEdit-Bench $[33]$ and ImgEdit-Bench $[54]$ to assess foundational editing capabilities (cf. Sec. 4.2.1), with the evaluation then shifting to the more complex KRIS-Bench $[52]$ for an assessment of abstract reasoning skills (cf. Sec. 4.2.2).

#### 4.2.1 Evaluation on GEdit-Bench and ImgEdit-Bench

As shown in Table 1, our method achieves superior performance on the foundational instruction benchmarks ImgEdit-Bench [54] and GEdit-Bench [33]. Both ReasonEdit-S and ReasonEdit-Q exhibit consistent and substantial improvements over their respective base models, achieving gains of +4.3% and +4.7% on ImgEdit and GEdit for ReasonEdit-S, and +2.8% and +3.4% for ReasonEdit-Q, respectively. Importantly, although the two methods are built upon different underlying models - Step1X-Edit v1.1 for ReasonEdit-S and Qwen-Image-Edit for ReasonEdit-Q - both variants significantly surpass the performance of their corresponding underlying editors. ReasonEdit-S ranks third on GEdit-Bench, outperforming Qwen-Image-Edit, while ReasonEdit-Q achieves the highest overall score. On ImgEdit-Bench, ReasonEdit-S and ReasonEdit-Q place second and third among all open-source models, trailing the top entry by only 0.08 and 0.12 points, respectively.

GEdit-Bench and ImgEdit-Bench primarily evaluate a model's foundational editing capabilities. While our thinking and reflection mechanisms provide performance gains, their full impact may be less pronounced on these relatively simple tasks compared to more complex ones. This is consistent with the design of our dataset, where the thinking and reflection modules are specifically tailored for complex instructions and multi-step editing.

As shown in Fig. 4, a qualitative comparison demonstrates that our approach excels at precisely altering target areas while faithfully maintaining the integrity of unedited regions, such as backgrounds, facial features, and hairstyles. This capability addresses a key challenge in image editing by effectively mitigating common failures related to consistency and fidelity, resulting in stable performance and accurate responsiveness to a wide range of commands.

#### 4.2.2 Evaluation on Kris-Bench

On the KRIS-Bench [52], the proposed approach demonstrates the best performance among all open-source models, including those that also employ a thinking-based mechanism (e.g., BAGEL-Thinking), and surpasses several closed-source methods. This superiority is further substantiated by substantial improvements over their respective base models (w/o thinking, w/o reflection): ReasonEdit-S (built upon Step1X-Edit v1.1 [33]) attains a performance gain of $+8.2\%$, while ReasonEdit-Q (derived from Qwen

Table 1. Comprehensive quantitative evaluation of leading image editing models. We validate our approach using two variants: ReasonEdit-S (initialized from Step1X-Edit v1.1) and ReasonEdit-Q (initialized from Qwen-Image-Edit). Our method achieves significant performance gains over the base models (w/o thinking, w/o reflection) and achieves state-of-the-art performance among open-source models on both GEdit and Kris (with ReasonEdit-Q), while also proving to be highly competitive with several closed-source models.

<table><tr><td rowspan="2" colspan="2">Models</td><td colspan="3">GEdit-Bench</td><td colspan="4">KRIS-Bench</td><td>ImgEdit-Bench</td></tr><tr><td>Semantic Consistency</td><td>Quality</td><td>Overall</td><td>Factual Knowledge</td><td>Conceptual Knowledge</td><td>Procedural Knowledge</td><td>Overall</td><td>Overall</td></tr><tr><td rowspan="6">close-source models</td><td>Gemini 2 flash (Apr. 2025)</td><td>6.87</td><td>7.44</td><td>6.51</td><td>65.26</td><td>59.65</td><td>62.90</td><td>62.41</td><td>-</td></tr><tr><td>Gemini 2.5 flash (Sep. 2025)</td><td>8.25</td><td>8.29</td><td>7.89</td><td>77.03</td><td>78.29</td><td>75.93</td><td>77.29</td><td>4.30</td></tr><tr><td>Doubao (seed edit 1.6, Apr. 2025)</td><td>7.22</td><td>7.89</td><td>6.98</td><td>63.30</td><td>62.23</td><td>54.17</td><td>60.70</td><td>-</td></tr><tr><td>Doubao (Seedream 4.0, Aug. 2025)</td><td>9.17</td><td>7.95</td><td>8.40</td><td>78.10</td><td>76.86</td><td>76.93</td><td>77.31</td><td>4.46</td></tr><tr><td>GPT4o (Apr. 2025)</td><td>7.74</td><td>8.13</td><td>7.49</td><td>79.80</td><td>81.37</td><td>78.32</td><td>80.09</td><td>-</td></tr><tr><td>GPT4o (Sep. 2025)</td><td>8.74</td><td>7.67</td><td>8.01</td><td>81.16</td><td>78.24</td><td>77.09</td><td>79.00</td><td>4.30</td></tr><tr><td rowspan="19">open-source models</td><td>ICEdit [58]</td><td>4.94</td><td>7.39</td><td>4.87</td><td>46.99</td><td>42.73</td><td>27.76</td><td>40.70</td><td>3.05</td></tr><tr><td>Omnigen [53]</td><td>5.88</td><td>5.87</td><td>5.01</td><td>33.11</td><td>28.02</td><td>23.89</td><td>28.85</td><td>2.96</td></tr><tr><td>Omnigen 2 [51]</td><td>7.16</td><td>6.77</td><td>6.41</td><td>57.36</td><td>44.20</td><td>47.79</td><td>49.71</td><td>3.44</td></tr><tr><td>BAGEL-thinking [11]</td><td>7.70</td><td>6.51</td><td>6.66</td><td>66.18</td><td>61.92</td><td>49.02</td><td>60.18</td><td>3.56</td></tr><tr><td>BAGEL [11]</td><td>7.48</td><td>6.80</td><td>6.60</td><td>60.26</td><td>55.86</td><td>51.69</td><td>56.21</td><td>3.20</td></tr><tr><td>Uniworld-V1 [31]</td><td>4.93</td><td>7.43</td><td>4.85</td><td>47.71</td><td>44.80</td><td>47.92</td><td>50.27</td><td>3.26</td></tr><tr><td>Hidream-I1 (E1) [17]</td><td>5.66</td><td>6.06</td><td>5.01</td><td>43.31</td><td>50.05</td><td>37.64</td><td>44.72</td><td>3.17</td></tr><tr><td>Hidream-E1.1 [17]</td><td>7.15</td><td>6.65</td><td>6.42</td><td>43.52</td><td>44.71</td><td>36.08</td><td>42.25</td><td>3.97</td></tr><tr><td>Flux-Kontext-dev [5]</td><td>7.16</td><td>7.37</td><td>6.51</td><td>53.28</td><td>50.36</td><td>42.53</td><td>49.54</td><td>3.97</td></tr><tr><td>UniWorld-FLUX.1-Kontext-Dev [29]</td><td>7.28</td><td>7.49</td><td>6.74</td><td>55.50</td><td>51.39</td><td>43.76</td><td>51.04</td><td>4.02</td></tr><tr><td>UniWorld-Qwen-Image-Edit [29]</td><td>8.36</td><td>7.87</td><td>7.76</td><td>61.72</td><td>56.38</td><td>46.69</td><td>55.98</td><td>4.48</td></tr><tr><td>Step1X-Edit v1.1 [33]</td><td>7.66</td><td>7.35</td><td>6.97</td><td>53.05</td><td>54.34</td><td>44.66</td><td>51.59</td><td>3.90</td></tr><tr><td>ReasonEdit-S (base)</td><td>7.77</td><td>7.65</td><td>7.24</td><td>58.23</td><td>60.55</td><td>46.21</td><td>56.33</td><td>4.22</td></tr><tr><td>ReasonEdit-S (thinking)</td><td>8.02</td><td>7.64</td><td>7.36 (+1.7%)</td><td>59.79</td><td>62.76</td><td>49.78</td><td>58.64 (+4.1%)</td><td>4.18 (-0.9%)</td></tr><tr><td>ReasonEdit-S (thinking+reflection)</td><td>8.18</td><td>7.85</td><td>7.58 (+4.7%)</td><td>62.44</td><td>65.72</td><td>50.42</td><td>60.93 (+8.2%)</td><td>4.40 (+4.3%)</td></tr><tr><td>Qwen-Image-Edit-2509 [50]</td><td>8.00</td><td>7.86</td><td>7.56</td><td>61.47</td><td>56.79</td><td>47.07</td><td>56.15</td><td>4.27</td></tr><tr><td>ReasonEdit-Q (base)</td><td>8.12</td><td>7.94</td><td>7.51</td><td>62.29</td><td>62.22</td><td>44.53</td><td>58.05</td><td>4.24</td></tr><tr><td>ReasonEdit-Q (thinking)</td><td>8.20</td><td>7.96</td><td>7.61 (+1.3%)</td><td>62.44</td><td>64.49</td><td>52.02</td><td>60.81 (+4.8%)</td><td>4.27 (+0.7%)</td></tr><tr><td>ReasonEdit-Q (thinking+reflection)</td><td>8.34</td><td>7.97</td><td>7.77 (+3.4%)</td><td>63.92</td><td>64.85</td><td>52.41</td><td>61.57 (+6.1%)</td><td>4.36 (+2.8%)</td></tr></table>

Image-Edit [50]) achieves an improvement of +6.1%.

The performance gains are attributed to the method's ability to simplify abstract and difficult editing tasks into clear, actionable steps for the editing model. Furthermore, the reflection pipeline provides a crucial mechanism to analyze the correctness of an edit and formulate strategies for improvement. This iterative process of self-correction allows the model to identify and rectify subtle errors, effectively mitigating hallucination and improving overall fidelity. The method's demonstrated effectiveness on both complex and simple tasks (cf. Sec. 4.2.1) proves its versatility and robust generalization.

As shown in Fig. 4, many methods often misinterpret or fail to respond correctly to abstract or complex instructions. Our proposed thinking module effectively aids the editing model in understanding such instructions and executing them accurately. Furthermore, the reflection pipeline enhances this process by enabling the model to identify and rectify subtle errors, formulate precise refinement strategies, and prevent the compounding of mistakes that are common in multi-step editing tasks. Simultaneously, many models struggle with maintaining consistency in complex scenarios, often leading to unintended alterations in unedited regions because they lack a robust understanding of the entire scene's structure. In contrast, our approach ensures high consistency by faithfully preserving elements that should remain unchanged.

### 4.3 Ablation Studies

To systematically evaluate the contribution of each component of the proposed method, a series of ablation studies on ReasonEdit-S (built upon Step1X-Edit v1.1 $[33]$ and the MLLM Qwen2.5VL 7B Instruct, hereafter Qwen) using KRIS-Bench, as its abstract and challenging nature makes it an ideal testbed for verifying the reasoning and reflection capabilities of the model.

Table 2. Ablation of Multi-Stage Training. This table evaluates the performance contributions of each stage in the training pipeline, from the pre-trained baseline to the final unified model, highlighting the cumulative benefits of fine-tuning the generator and reasoning modules at each step.

<table><tr><td rowspan="2">Methods</td><td colspan="4">KRIS-Bench</td></tr><tr><td>Factual Knowledge</td><td>Conceptual Knowledge</td><td>Procedural Knowledge</td><td>Overall</td></tr><tr><td>Pre-trained Generator (Step1X-Edit V1.1 [33])</td><td>53.05</td><td>54.34</td><td>44.66</td><td>51.59</td></tr><tr><td>Pre-trained Generator + Qwen Reasoning</td><td>54.05</td><td>57.44</td><td>41.26</td><td>52.41</td></tr><tr><td>Pre-trained Generator + Qwen-tuned Reasoning</td><td>56.32</td><td>62.00</td><td>46.17</td><td>56.24</td></tr><tr><td>Base Generator W/O Reasoning</td><td>55.80</td><td>55.28</td><td>43.78</td><td>52.74</td></tr><tr><td>Base Generator + Qwen-tuned Reasoning</td><td>60.54</td><td>62.16</td><td>48.26</td><td>58.29</td></tr><tr><td>Unified Tuned (ReasonEdit-S)</td><td>62.44</td><td>65.72</td><td>50.42</td><td>60.93</td></tr></table>

Impact of Multi-Stage Training. To evaluate the contribution of the reasoning learning stage, we compare the performance of the Pre-trained Generator (Step1X-Edit v1.1 [33]) when integrated with either a base (untuned) Qwen model or a fine-tuned Qwen model. When the Pre-trained Generator is augmented with the base Qwen model leveraging our thinking and reflection mechanism, only a marginal performance gain of 0.82 points is observed. In contrast, fine-tuning Qwen on our reasoning data consistently and significantly outperforms this base configuration. This highlights that foundational multimodal large language models, without domain-specific adaptation, struggle to effectively grasp the nuances of image editing, thereby underscoring the critical necessity of tailoring the MLLM to these specific demands. After the edit learning stage, in isolation, the Base Generator achieves a degree of performance improvement over the Pre-trained Generator, demonstrating its role in adapting the generative capabilities. Finally, this multi-stage strategy culminates in the optimal performance of the unified training, providing a substantial performance increase from the Base Generator + Qwen-tuned Reasoning model to the Unified Tuned model (58.29 vs. 60.93), validating the synergistic benefits of training the entire pipeline as a whole.

Table 3. Ablation Study on the Contributions of the Thinking and Reflection Modules. The table shows the performance of four model variants on the KRIS-Bench, demonstrating the benefits of each component and the synergy of their combination.

<table><tr><td rowspan="2">Methods</td><td colspan="4">KRIS-Bench</td></tr><tr><td>Factual Knowledge</td><td>Conceptual Knowledge</td><td>Procedural Knowledge</td><td>Overall</td></tr><tr><td>ReasonEdit-S (w/o thinking, w/o reflection)</td><td>58.23</td><td>60.55</td><td>46.21</td><td>56.33</td></tr><tr><td>ReasonEdit-S (w/ thinking, w/o reflection)</td><td>59.79</td><td>62.76</td><td>49.78</td><td>58.64</td></tr><tr><td>ReasonEdit-S (w/o thinking, w/ reflection)</td><td>61.40</td><td>64.16</td><td>48.16</td><td>59.39</td></tr><tr><td>ReasonEdit-S (w/ thinking, w/ reflection)</td><td>62.44</td><td>65.72</td><td>50.42</td><td>60.93</td></tr></table>

Ablation of Thinking and Reflection. To understand the individual and combined contributions of the thinking and reflection modules, four variants are compared: (1) a baseline model without either module; (2) a model with only the thinking module; (3) a model with only the reflection module; and (4) the full model incorporating both. The results on KRIS-Bench (see Tab. 3) show a gradual improvement in performance with the addition of each component. The thinking module alone provides a significant performance boost, confirming its effectiveness in handling complex instructions. The thinking + reflection module proves beneficial across all benchmarks (see Tab. 1), as it effectively rectifies errors. The full model, with both modules integrated, achieves the highest scores, highlighting the synergistic relationship between understanding an instruction and correcting subsequent errors.

Table 4. Ablation Study on Reflection Pipelines. The table compares three different reflection mechanisms on KRIS-Bench, highlighting the effectiveness of the proposed multi-round pipeline.

<table><tr><td rowspan="2">Methods</td><td colspan="4">KRIS-Bench</td></tr><tr><td>Factual Knowledge</td><td>Conceptual Knowledge</td><td>Procedural Knowledge</td><td>Overall</td></tr><tr><td>Base Generator</td><td>55.80</td><td>55.28</td><td>43.78</td><td>52.74</td></tr><tr><td>Base Generator + dual-image pipeline</td><td>52.97</td><td>61.84</td><td>41.12</td><td>53.79</td></tr><tr><td>Base Generator + single-image pipeline</td><td>54.81</td><td>56.92</td><td>43.70</td><td>53.04</td></tr><tr><td>Base Generator + our multi-round pipeline</td><td>60.54</td><td>62.16</td><td>48.26</td><td>58.29</td></tr></table>

Comparison of Reflection Pipelines. To ensure consistency in the DiT parameters, this ablation study is conducted by combining the Base Generator (the DiT after the edit learning stage) with each reflection pipeline. Tab. 4 compares three distinct approaches to the reflection process—a dual-image pipeline, a pure single-image pipeline, and the proposed multi-round prior pipeline. The dual-image pipeline, which relies on a direct comparison between the initial input and the generated output, is often prone to hallucinations. Conversely, a pure single-image approach struggles with tasks that require a clear before-and-after comparison, such as Portrait Beautification or motion/expression-related edits. As shown in the table, the proposed multi-round single-image prior pipeline is superior. This is attributed to the method's ability to combine the benefits of both approaches, allowing it to perform a self-correction loop on the generated image itself while leveraging key prior information from the multi-round process.

Reflection Performance Curve. The effect of varying reflection rounds is evaluated on KRIS-Bench using ReasonEdit-S (see Tab. 5). The results show that incorporating reflection consistently improves performance over the Thinking-only baseline (58.64). Specifically, two reflection rounds yield a score of 60.93, while extending to three or four rounds brings only marginal improvements (+0.06 and +0.14, respectively) with higher computational cost. We further evaluate a naive re-roll baseline (see Tab. 6). This simpler strategy yields only minor gains, peaking at 59.24 after three attempts, and even drops to 59.09 at four attempts with increased cost. The comparison indicates that the targeted reflection mechanism markedly outperforms an unguided re-roll strategy, highlighting the role of structured reasoning in iterative error correction (see Fig. 5).

Table 5. Performance-efficiency curve of reflection rounds.

<table><tr><td>Reflection Rounds</td><td>0 (Thinking)</td><td>1</td><td>2</td><td>3</td><td>4</td></tr><tr><td>Performance</td><td>58.64</td><td>60.08</td><td>60.93</td><td>60.99</td><td>61.07</td></tr><tr><td>Time(s)</td><td>40</td><td>80</td><td>120</td><td>160</td><td>200</td></tr></table>

Table 6. Performance-efficiency curve of re-roll times.  
![](images/bf880503ebee7d72938c86be87d600e2643c27db34a822cbc8fb92c9d31121db.webp)

<table><tr><td>Re-roll Times</td><td>0 (Thinking)</td><td>1</td><td>2</td><td>3</td><td>4</td></tr><tr><td>Performance</td><td>58.64</td><td>58.84</td><td>59.00</td><td>59.24</td><td>59.09</td></tr><tr><td>Time(s)</td><td>39</td><td>78</td><td>117</td><td>156</td><td>195</td></tr></table>

Figure 5. Performance-Efficiency Curve.

## 5 Conclusion

In this work, we present ReasonEdit, a fundamental image editing framework that demonstrates the crucial role of explicit reasoning in achieving robust and versatile performance. The proposed method introduces a novel pipeline with two core capabilities: thinking and reflection. By training these capabilities on a curated collection of Thinking Pairs and Reflection Triples, the framework learns to convert abstract user requests into actionable commands and to perform self-correction in an iterative loop. Extensive experiments on a range of benchmarks validate the efficacy of this approach, with the model achieving state-of-the-art performance among open-source methods while remaining highly competitive with several closed-source models. This work provides a new perspective on reasoning-enhanced image editing, showing that a structured pipeline for instruction understanding and self-correction is vital for building models that can handle both simple and complex editing tasks with high fidelity and consistency.

## Contributors and Acknowledgments

Core Contributors: Fukun Yin, Shiyu Liu, Yucheng Han, Zhibo Wang, Peng Xing, Rui Wang, Wei Cheng, Yingming Wang, Aojie Li, Zixin Yin, Pengtao Chen, Xiangyu Zhang, Daxin Jiang, Xianfang Zeng, Gang Yu.

## Corresponding Authors:

Xianfang Zeng (zengxianfang@stepfun.com),

Gang Yu (yugang@stepfun.com),

Daxin Jiang (djiang@stepfun.com).

## References

[1] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhao-hai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Jun-yang Lin. Qwen2.5-vl technical report. arXiv preprint arXiv:2502.13923, 2025. 4

[2] Black Forest Labs. Flux.1 [dev]. https://huggingface.co/black-forest-labs/FLUX.1-dev, 2024. 2

[3] Black Forest Labs. Flux.1 fill [dev]. https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev, 2024. Accessed: 2025-04-19. 2

[4] Black Forest Labs. Flux.1 [schnell]. https://huggingface.co/black-forest-labs/FLUX.1-schnell, 2024. 2

[5] BlackForestLabs, Stephen Batifol, Andreas Blattmann, Frederic Boesel, Saksham Consul, Cyril Diagne, Tim Dockhorn, Jack English, Zion English, Patrick Esser, Sumith Kulal, Kyle Lacey, Yam Levi, Cheng Li, Dominik Lorenz, Jonas Müller, Dustin Podell, Robin Rombach, Harry Saini, Axel Sauer, and Luke Smith. Flux.1 kontext: Flow matching for in-context image generation and editing in latent space, 2025. 2, 4, 7

[6] Manuel Brack, Felix Friedrich, Katharia Kornmeier, Linoy Tsaban, Patrick Schramowski, Kristian Kersting, and Apolinário Passos. Ledits++: Limitless image editing using text-to-image models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 8861–8870, 2024. 1

[7] Tim Brooks, Aleksander Holynski, and Alexei A. Efros. Instructpix2pix: Learning to follow image editing instructions. 2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 18392-18402, 2022. 1, 2

[8] Qi Cai, Jingwen Chen, Yang Chen, Yehao Li, Fuchen Long, Yingwei Pan, Zhaofan Qiu, Yiheng Zhang, Fengbin Gao, Peihan Xu, et al. Hidream-i1: A high-efficient image generative foundation model with sparse diffusion transformer. arXiv preprint arXiv:2505.22705, 2025. 2

[9] Jiuhai Chen, Zhiyang Xu, Xichen Pan, Yushi Hu, Can Qin, Tom Goldstein, Lifu Huang, Tianyi Zhou, Saining Xie, Silvio Savarese, et al. Blip3-o: A family of fully open unified multimodal models-architecture, training and dataset. arXiv preprint arXiv:2505.09568, 2025. 2

[10] Mostafa Dehghani, Basil Mustafa, Josip Djolonga, Jonathan Heek, Matthias Minderer, Mathilde Caron, Andreas Steiner, Joan Puigcerver, Robert Geirhos, Ibrahim M Alabdulmohsin, et al. Patch n'pack: Navit, a vision transformer for any aspect ratio and resolution. Advances in Neural Information Processing Systems, 36:2252–2274, 2023. 5

[11] Chaorui Deng, Deyao Zhu, Kunchang Li, Chenhui Gou, Feng Li, Zeyu Wang, Shu Zhong, Weihao Yu, Xiaonan Nie, Ziang Song, et al. Emerging properties in unified multimodal pretraining. arXiv preprint arXiv:2505.14683, 2025. 1, 3, 5, 7

[12] Peng Ding, Jingyu Wu, Jun Kuang, Dan Ma, Xuezhi Cao, Xunliang Cai, Shi Chen, Jiajun Chen, and Shujian Huang. Hallu-pi: Evaluating hallucination in multi-modal large language models within perturbed inputs. In Proceedings of the 32nd ACM International Conference on Multimedia, pages 10707–10715, 2024. 1

[13] Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, and Horace He. Flex attention: A programming model for generating optimized attention kernels. arXiv preprint arXiv:2412.05496, 2024. 5

[14] Rongyao Fang, Chengqi Duan, Kun Wang, Linjiang Huang, Hao Li, Shilin Yan, Hao Tian, Xingyu Zeng, Rui Zhao, Jifeng Dai, Xihui Liu, and Hongsheng Li. Got: Unleashing reasoning capability of multimodal large language model for visual generation and editing. arXiv preprint arXiv:2503.10639, 2025. 3

[15] Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A Smith, Wei-Chiu Ma, and Ranjay Krishna. Blink: Multimodal large language models can see but not perceive. In European Conference on Computer Vision, pages 148–166. Springer, 2024. 1

[16] Zhen Han, Zeyinzi Jiang, Yulin Pan, Jingfeng Zhang, Chaojie Mao, Chen-Wei Xie, Yu Liu, and Jingren Zhou. ACE: All-round creator and editor following instructions via diffusion transformer. In The Thirteenth International Conference on Learning Representations, 2025. 2

[17] HiDream-ai. Hidream-e1. https://github.com/HiDream-ai/HiDream-E1, 2025. 2, 7

[18] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-rank adaptation of large language models. In International Conference on Learning Representations, 2022. 4

[19] Wen Huang, Hongbin Liu, Minxin Guo, and Neil Gong. Visual hallucinations of multi-modal large language models. In Findings of the Association for Computational Linguistics: ACL 2024, pages 9614–9631, 2024. 1

[20] Wenxuan Huang, Shuang Chen, Zheyong Xie, Shaosheng Cao, Shixiang Tang, Yufan Shen, Qingyu Yin, Wenbo Hu, Xiaoman Wang, Yuntian Tang, et al. Interleaving reasoning for better text-to-image generation. arXiv preprint arXiv:2509.06945, 2025. 1, 3

[21] Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Reza Yazdani Aminadabi, Shuaiwen Leon Song, Samyam Rajbhandari, and Yuxiong He. System optimizations for enabling training of extreme long sequence transformer models. In Proceedings of the 43rd ACM Symposium on Principles of Distributed Computing, page 121–130, New York, NY, USA, 2024. Association for Computing Machinery. 5

[22] Xuan Ju, Xian Liu, Xintao Wang, Yuxuan Bian, Ying Shan, and Qiang Xu. Brushnet: A plug-and-play image inpainting model with decomposed dual-branch diffusion. In European Conference on Computer Vision, pages 150–168. Springer, 2024. 1, 2

[23] Bahjat Kawar, Shiran Zada, Oran Lang, Omer Tov, Huiwen Chang, Tali Dekel, Inbar Mosseri, and Michal Irani. Imagic: Text-based real image editing with diffusion models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 6007–6017, 2023. 1

[24] Max Ku, Dongfu Jiang, Cong Wei, Xiang Yue, and Wenhu Chen. Viescore: Towards explainable metrics for conditional image synthesis evaluation. arXiv preprint arXiv:2312.14867, 2023. 5

[25] Max Ku, Dongfu Jiang, Cong Wei, Xiang Yue, and Wenhu Chen. Viescore: Towards explainable metrics for conditional image synthesis evaluation. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 12268–12290, 2024. 2

[26] Shufan Li, Konstantinos Kallidromitis, Akash Gokul, Arsh Koneru, Yusuke Kato, Kazuki Kozuka, and Aditya Grover. Reflect-dit: Inference-time scaling for text-to-image diffusion transformers via in-context reflection. arXiv preprint arXiv:2503.12271, 2025. 1, 3

[27] Yaowei Li, Yuxuan Bian, Xu Ju, Zhaoyang Zhang, Ying Shan, and Qiang Xu. Brushedit: All-in-one image inpainting and editing. ArXiv, abs/2412.10316, 2024. 2

[28] Zijie Li, Henry Li, Yichun Shi, Amir Barati Farimani, Yuval Kluger, Linjie Yang, and Peng Wang. Dual diffusion for unified image generation and understanding. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 2779–2790, 2025. 1

[29] Zongjian Li, Zheyuan Liu, Qihui Zhang, Bin Lin, Shenghai Yuan, Zhiyuan Yan, Yang Ye, Wangbo Yu, Yuwei Niu, and Li Yuan. Uniworld-v2: Reinforce image editing with diffusion negative-aware finetuning and mllm implicit feedback. arXiv preprint arXiv:2510.16888, 2025. 7

[30] Chao Liao, Liyang Liu, Xun Wang, Zhengxiong Luo, Xinyu Zhang, Wenliang Zhao, Jie Wu, Liang Li, Zhi Tian, and Weilin Huang. Mogao: An omni foundation model for interleaved multi-modal generation. arXiv preprint arXiv:2505.05472, 2025. 5

[31] Bin Lin, Zongjian Li, Xinhua Cheng, Yuwei Niu, Yang Ye, Xianyi He, Shenghai Yuan, Wangbo Yu, Shaodong Wang,

Yunyang Ge, et al. Uniworld: High-resolution semantic encoders for unified visual understanding and generation. arXiv preprint arXiv:2506.03147, 2025. 2, 7

[32] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matthew Le. Flow matching for generative modeling. In The Eleventh International Conference on Learning Representations, 2023. 4

[33] Shiyu Liu, Yucheng Han, Peng Xing, Fukun Yin, Rui Wang, Wei Cheng, Jiaqi Liao, Yingming Wang, Honghao Fu, Chunrui Han, Guopeng Li, Yuang Peng, Quan Sun, Jingwei Wu, Yan Cai, Zheng Ge, Ranchen Ming, Lei Xia, Xianfang Zeng, Yibo Zhu, Binxing Jiao, Xiangyu Zhang, Gang Yu, and Daxin Jiang. Step1x-edit: A practical framework for general image editing. arXiv preprint arXiv:2504.17761, 2025. 1, 2, 4, 5, 6, 7

[34] Pengqi Lu. Qwen2vl-flux: Unifying image and text guidance for controllable image generation, 2024. 2

[35] Yiyang Ma, Xingchao Liu, Xiaokang Chen, Wen Liu, Chengyue Wu, Zhiyu Wu, Zizheng Pan, Zhenda Xie, Haowei Zhang, Xingkai Yu, et al. Janusflow: Harmonizing autoregression and rectified flow for unified multimodal understanding and generation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 7739–7751, 2025. 4

[36] Chaojie Mao, Jingfeng Zhang, Yulin Pan, Zeyinzi Jiang, Zhen Han, Yu Liu, and Jingren Zhou. Ace++: Instruction-based image creation and editing via context-aware content filling. arXiv preprint arXiv:2501.02487, 2025. 2

[37] Zhenxing Mi, Kuan-Chieh Wang, Guocheng Qian, Hanrong Ye, Runtao Liu, Sergey Tulyakov, Kfir Aberman, and Dan Xu. I think, therefore i diffuse: Enabling multimodal in-context reasoning in diffusion models. In Forty-second International Conference on Machine Learning, 2025. 3

[38] OpenAI. Introducing 4o image generation, 2025. 4

[39] Xichen Pan, Satya Narayan Shukla, Aashu Singh, Zhuokai Zhao, Shlok Kumar Mishra, Jialiang Wang, Zhiyang Xu, Jiuhai Chen, Kunpeng Li, Felix Juefei-Xu, et al. Transfer between modalities with metaqueries. arXiv preprint arXiv:2504.06256, 2025. 2

[40] William Peebles and Saining Xie. Scalable diffusion models with transformers. In Proceedings of the IEEE/CVF international conference on computer vision, pages 4195-4205, 2023. 4

[41] Luozheng Qin, Jia Gong, Yuqing Sun, Tianjiao Li, Mengping Yang, Xiaomeng Yang, Chao Qu, Zhiyu Tan, and Hao Li. Uni-cot: Towards unified chain-of-thought reasoning across text and vision. arXiv preprint arXiv:2508.05606, 2025. 3

[42] Liao Qu, Huichao Zhang, Yiheng Liu, Xu Wang, Yi Jiang, Yiming Gao, Hu Ye, Daniel K Du, Zehuan Yuan, and Xinglong Wu. Tokenflow: Unified image tokenizer for multimodal understanding and generation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 2545–2555, 2025. 4

[43] Yichun Shi, Peng Wang, and Weilin Huang. Seeded: Align image re-generation to image editing. arXiv preprint arXiv:2411.06686, 2024. 4

[44] StepFun AI. Step1x-edit v1.1 diffusers. https://huggingface.co/stepfun-ai/Step1X-Edit-v1p1-diffusers, 2025. Accessed: 2025-09-23. 5

[45] Zhenxiong Tan, Songhua Liu, Xingyi Yang, Qiaochu Xue, and Xinchao Wang. Ominicontrol: Minimal and universal control for diffusion transformer. In Proceedings of the IEEE/CVF International Conference on Computer Vision, 2025. 2

[46] NextStep Team, Chunrui Han, Guopeng Li, Jingwei Wu, Quan Sun, Yan Cai, Yuang Peng, Zheng Ge, Deyu Zhou, Haomiao Tang, et al. Nextstep-1: Toward autoregressive image generation with continuous tokens at scale. arXiv preprint arXiv:2508.10711, 2025. 1

[47] Fei Wang, Xingyu Fu, James Y. Huang, Zekun Li, Qin Liu, Xiaogeng Liu, Mingyu Derek Ma, Nan Xu, Wenxuan Zhou, Kai Zhang, Tianyi Lorena Yan, Wenjie Jacky Mo, Hsiang-Hui Liu, Pan Lu, Chunyuan Li, Chaowei Xiao, Kai-Wei Chang, Dan Roth, Sheng Zhang, Hoifung Poon, and Muhao Chen. Muirbench: A comprehensive benchmark for robust multi-image understanding. In The Thirteenth International Conference on Learning Representations, 2025. 1

[48] Yi Wang, Mushui Liu, Wanggui He, Longxiang Zhang, Ziwei Huang, Guanghao Zhang, Fangxun Shu, Zhong Tao, Dong She, Zhelun Yu, et al. Mint: Multi-modal chain of thought in unified generative models for enhanced image generation. arXiv preprint arXiv:2503.01298, 2025. 1, 3

[49] Chengyue Wu, Xiaokang Chen, Zhiyu Wu, Yiyang Ma, Xingchao Liu, Zizheng Pan, Wen Liu, Zhenda Xie, Xingkai Yu, Chong Ruan, et al. Janus: Decoupling visual encoding for unified multimodal understanding and generation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 12966–12977, 2025. 4

[50] Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kun Yan, Sheng ming Yin, Shuai Bai, Xiao Xu, Yilei Chen, Yuxiang Chen, Zecheng Tang, Zekai Zhang, Zhengyi Wang, An Yang, Bowen Yu, Chen Cheng, Dayiheng Liu, Deqing Li, Hang Zhang, Hao Meng, Hu Wei, Jingyuan Ni, Kai Chen, Kuan Cao, Liang Peng, Lin Qu, Minggang Wu, Peng Wang, Shutting Yu, Tingkun Wen, Wensen Feng, Xiaoxiao Xu, Yi Wang, Yichang Zhang, Yongqiang Zhu, Yujia Wu, Yuxuan Cai, and Zenan Liu. Qwen-image technical report, 2025. 1, 2, 4, 5, 7

[51] Chenyuan Wu, Pengfei Zheng, Ruiran Yan, Shitao Xiao, Xin Luo, Yueze Wang, Wanli Li, Xiyan Jiang, Yexin Liu, Junjie Zhou, et al. Omnigen2: Exploration to advanced multimodal generation. arXiv preprint arXiv:2506.18871, 2025. 1, 3, 7

[52] Yongliang Wu, Zonghui Li, Xinting Hu, Xinyu Ye, Xianfang Zeng, Gang Yu, Wenbo Zhu, Bernt Schiele, Ming-Hsuan Yang, and Xu Yang. Kris-bench: Benchmarking next-level intelligent image editing models. arXiv preprint arXiv:2505.16707, 2025. 5, 6

[53] Shitao Xiao, Yueze Wang, Junjie Zhou, Huaying Yuan, Xingrun Xing, Ruiran Yan, Chaofan Li, Shutting Wang, Tiejun Huang, and Zheng Liu. Omnigen: Unified image generation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 13294–13304, 2025. 1, 2, 7

[54] Yang Ye, Xianyi He, Zongjian Li, Bin Lin, Shanghai Yuan, Zhiyuan Yan, Bohan Hou, and Li Yuan. Imgedit: A uni-

fied image editing dataset and benchmark. arXiv preprint arXiv:2505.20275, 2025. 5, 6

[55] Qifan Yu, Wei Chow, Zhongqi Yue, Kaihang Pan, Yang Wu, Xiaoyang Wan, Juncheng Li, Siliang Tang, Hanwang Zhang, and Yueting Zhuang. Anyedit: Mastering unified high-quality image editing for any idea. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 26125–26135, 2025. 2

[56] Kai Zhang, Lingbo Mo, Wenhu Chen, Huan Sun, and Yu Su. Magicbrush: A manually annotated dataset for instruction-guided image editing. Advances in Neural Information Processing Systems, 36:31428–31449, 2023. 2

[57] Renrui Zhang, Chengzhuo Tong, Zhizheng Zhao, Ziyu Guo, Haoquan Zhang, Manyuan Zhang, Jiaming Liu, Peng Gao, and Hongsheng Li. Let's verify and reinforce image generation step by step. In Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR), pages 28662-28672, 2025. 1, 3

[58] Zechuan Zhang, Ji Xie, Yu Lu, Zongxin Yang, and Yi Yang. In-context edit: Enabling instructional image editing with in-context generation in large scale diffusion transformer. arXiv, 2025. 2, 7

[59] Haozhe Zhao, Xiaojian Shawn Ma, Liang Chen, Shuzheng Si, Rujie Wu, Kaikai An, Peiyu Yu, Minjia Zhang, Qing Li, and Baobao Chang. Ultraedit: Instruction-based fine-grained image editing at scale. Advances in Neural Information Processing Systems, 37:3058–3093, 2024. 2

[60] Junhao Zhuang, Yanhong Zeng, Wenran Liu, Chun Yuan, and Kai Chen. A task is worth one word: Learning with task prompts for high-quality versatile image inpainting. In European Conference on Computer Vision, pages 195–211. Springer, 2024. 1, 2

## A Appendix

### A.1 Illustration of Reflection Pipelines

We conduct an ablation study on the proposed multi-round reflection pipeline against two alternative designs, as presented in Table 4 and further illustrated in Fig. 6. The Dual Image Reflection pipeline directly inputs the reference image, edit instruction, and result image, tasking the MLLM with generating thinking and reflection concurrently. Nevertheless, we found that current MLLMs frequently exhibit hallucinations in image editing tasks under this unified input scheme. Our investigation then led to the Single Image Reflection pipeline, which first guides the MLLM to describe the target image based on the edit instruction and reference image. Subsequently, using this target description, the MLLM evaluates the result image, offering detailed reasoning, identifying failures, suggesting refinements, or confirming success. A key drawback here is that the MLLM loses the essential context of the reference image during its final conclusion, leading to less effective assessments. The proposed pipeline addresses these limitations by decomposing the reflection into three distinct sub-procedures: target description, result assessment, and refinement conclusion. In the initial two sub-procedures, the MLLM receives only a single image as input (e.g., reference image for target description, result image for assessment), which significantly enhances accuracy. In the final stage, the MLLM is provided with all relevant information to formulate a comprehensive conclusion for subsequent actions, thereby maintaining full contextual awareness.

## B More Results

To further complement the quantitative analyses in the main paper, this section presents additional qualitative results demonstrating the breadth and robustness of our framework. As shown in Figures 7–10, these examples cover diverse editing instructions, multi-round reasoning-and-reflection processes, and comparisons against state-of-the-art methods.

## C Failure Cases

To provide a more comprehensive evaluation of ReasonEdit, we also explicitly analyze scenarios where our model produces unsatisfactory results. As illustrated in Fig. 11, we present representative failure cases encountered during our experiments. We believe that analyzing these limitations will inspire future work to further improve the robustness of reasoning-based editing models.

![](images/2fb11dc56042c51bb7a2e7ce9dccb89e845d2729b379347d81695f0e27296ac5.webp)  
(c) Multi-round Reflection

Figure 6. Three distinct MLLM-based reflection pipelines for image editing. (a) Dual-image Reflection processes the instruction, reference image, and result image simultaneously in a single MLLM call to produce a combined thinking and reflection output. (b) Single-image Reflection decomposes this into two sequential MLLM calls: first, generating a target description from the instruction and reference image, and then assessing the result image against this description to provide a consistency score and reflection. (c) Our proposed Multi-round Reflection pipeline further refines the process into three dedicated stages: (1) Target Describe, which formulates a target image description from the input instruction and reference image; (2) Result Assess, which evaluates the generated image against this target description to output consistency scores and reasons; and (3) Refinement Conclude, where the MLLM analyzes the assessment to provide success/failure judgments and, if necessary, detailed instructions for further image modification, leveraging both the reference and result images. This multi-round approach enables a more granular and iterative refinement of image editing outcomes.

![](images/6d3a190697535824bbab4ddafdb5491a4083af38ab17d1bdf192df4ddfc76a7b.webp)

![](images/a5493d38f8961525bfa7d3989d2669fbe2b23720faf3e513e47d56a1dfc90071.webp)  
[Thinking] Remove the background.

![](images/be7ce9939e1253b4f22adee839f33626642866b05a6596519eb419f49bfd9797.webp)  
[Instruction] Can you remove the background from this image? Only keep the Superman figure.

![](images/d498cd798b201b081dd7beaeb4369be25be74d92bc1a77aafac70c7ff1b26e65.webp)

W/ Rensoning

![](images/e65232feb544f2b8d891e98aa2e1f7951db196aebe32f9ff6781a2cbcf34c5f4.webp)

![](images/28e90a7e47f47bf78ad4837e4c6b65f093c4d877927ad4da86acb4105589613e.webp)

[Thinking]
Add a missing leg to the right side of the chair, matching the existing wooden structure.

![](images/d8fecb4d0746e7a9ac2e7e92fe5ace7103fa8dbe19a2f0d56bcb9ab41c413522.webp)  
[Instruction] Complete the legs of the chair.

![](images/07c7ee789d1a724dc8c4081e200f03ede9838613d421be7190bc9a3c2a029c13.webp)

[Thinking] Replace the bicycle wheels with regular bicycle wheels.

![](images/e3825f8d1b6363ce57cfbe77ff2689d4aca02b33733149640685b705427bd73d.webp)

![](images/4c5ebec4cfc6e3b5c6af64ff1202d4b216a46ee61e7bfb1f53d6fbf5ba6002cb.webp)  
[Instruction] Correct the unreasonable parts of the bicycle in the image.

![](images/0f7d2301f5803914a09bef5c5a91a2850b756c96a2d68bf3c22872924be177ab.webp)

[Thinking] Change the color of the bread to a dark brown.

![](images/13257e831608296f0d52a3a25927aa4bd23d4af8a69a215d5583f0ee81b4169c.webp)  
[Instruction] Modify to appear overcooked.

![](images/ff3fa99337fdceb6dd1f72031be3333cd39cd9c883fe028d4bb7cad772c8ec8d.webp)

![](images/d2822a3393b9b66257e98de687f61dd41f0518007c967120670dc4bd87a11ae2.webp)

[Thinking]
Replace the woman's floral dress with a traditional Japanese kimono.

![](images/820af934ab27425438788bf179c74fb74cdf88e8257796dd40b4320d758e76fc.webp)

[Reflection]

<#Think> The user's instruction was to remove the background and keep the Superman figure. The second image successfully removed the background and isolated the subject, fulfilling the request perfectly without introducing any artifacts. <#Success>

<#Think> The user wants me to complete the legs of the chair. The second image shows that all four legs have been added to the chair, matching the style and color of the existing ones, and there are no other significant changes or artifacts. <#Success>

[Reflection]

[Reflection]

<#Think> The user wants me to correct the unreasonable parts of the bicycle in the image. The first image shows a bicycle with square wheels, which is unrealistic. The second image has successfully changed these square wheels into standard circular ones, fulfilling the instruction perfectly without introducing any artifacts. <#Success>

[Reflection]

<#Think>The user wants me to make the bread appear overcooked. The output image has successfully changed the light, uncooked bread into a dark, burnt-looking slice, which effectively conveys the concept of being overcooked without introducing any artifacts or unwanted changes. <#Success>

[Reflection]

![](images/07f0486ac04c6d7152222154e4a0c6af3cbbb6b9714fdbca4888fc5e62892dd6.webp)

<#Think> The user wants me to dress the woman in traditional Japanese clothing. The output image successfully replaces the original floral dress with a traditional Japanese kimono, which includes a haori, hakama, and obi, while maintaining the subject's pose and the background. The edit is high quality without any noticeable artifacts. <#Success>

[Thinking] Add holes to the leaves.

![](images/98f9bb003afeaf9b5bab1f51b544c96b4938636187c632eba5b626aae084fc06.webp)  
[Instruction] Dress the woman in the image in traditional Japanese clothing.

[Reflection] <#Think> The user wants me to add pest infestation to the leaves. The second image clearly shows several holes in the leaves, which convincingly represents pest infestation, and the rest of the image remains consistent without any noticeable artifacts. <#Success>

![](images/bec6003de5be22966136a1c86f000aba2a93cabfc89c13e7e87075cb163a5d99.webp)  
[Instruction] After the leaves in the image encounter pest infestation.

![](images/4cf9755f50b6ccc553b364fecbfb53c21fcb696d96a08b5e231086e56eafc90d.webp)

![](images/c1dbe9a3f671695a0ed9cfbbfbcb0d3bfdd211650de9adec7da849a93c03c7c7.webp)

[Thinking]
Add a printed
document in
front of the
printer.

![](images/953b2e666a9973b50335e19c780344f9b95c5e1b6b2e6a16abb88008c857fb72.webp)  
[Instruction] Place the printed document in front of the printer.

[Reflection]

<#Think> The user wants me to place a printed document in front of the printer. The output image successfully adds a printed document onto the existing sheet of paper in front of the printer, fulfilling all aspects of the command without introducing any artifacts. <#Success>

Figure 7. Qualitative examples illustrating the thinking capabilities of our MLLM Reasoner across various image editing instructions.

![](images/733c743731ca06644a23a5012548569dfdc547d6ae7727398718911f5f832e4f.webp)  
[Thinking] Invert the colors of the image.

![](images/fde9ac3b7be81797ed2e64caca24a8d2fa6214b0dc44a40d163898d597fce185.webp)

[Instruction] Invert the colors of the image.

![](images/8d8c2771f8123ff660986e143e5e1d7120d6fba75ab3fa06e3403e10377d94f3.webp)

![](images/7a27a816062ee39fbe3855a6b7e4a791dd3bf1d93234868136e9db9ccb99d98a.webp)  
[Thinking]
Make the bird
flapping its
wings and in
mid-flight.  
[Instruction] Change the bird's action to flapping its wings and flying high.

![](images/3ed60e5aa953ffcbb9350dd5fe23a51209f8ea3633f1109ef1dc6fcb4ad33597.webp)

![](images/29952d00c3a7e317cd810612c065907d326664390753792daf8d4f9dd50a7cf5.webp)

![](images/a72e1c68dba90277b70fde8ea4ca86c1f9ee564f41214282cb78130f8d92efab.webp)

![](images/5eefd9e31b096d4efe6d736cf65c5e603d8e17cb3f8766ab5e53b80e78d8866f.webp)

![](images/7dec1937416172999de71aac529f6dd8f81f79a8dc56841dcd295a7f67767af6.webp)  
[Instruction] Make it a circle with eccentricity 0.  
[Thinking] Change the shape to a perfect circle.

![](images/04cf78b2e3eb1e0b31b70d09e642ea009d9a07fc9ec1e8583bf33178576aabad.webp)

![](images/a5da40998a6274dce69c101e8fdc1b8e1368c1e77960d63c89c9f871a6866c98.webp)

![](images/74a04651d52eb89ccf908993d5d834d711bd9bb16afeecc2930e0b1e644970ed.webp)

![](images/9f2db3c1dc7a5aabd2e87643426b787c713de38d5e7d0e6f8cacc882dfd6119b.webp)  
[Thinking] Replace the text "听喜欢的歌 走喜欢的路" with "我爱你".  
[Instruction] Remove the text and add "我爱你".

![](images/e754ece288f9a4ef9f7dbdd674684bba1149776e644671f3b02b62345bdbeed8.webp)  
Figure 8. Qualitative multi-round examples illustrating the thinking and the reflection progressively correct and improve the quality of the generate results.

W/ Rensoning

[Reflection-round1]

<#Think> The user instructed to invert the colors of the image, changing the black text to white and the white background to black. The resulting image did not perform this color inversion at all; it remains identical to the original image. <#Failed>

[Reflection-round2]

<#Think> The user wants me to invert the colors of the image. The original image has a black logo on a white background. The output image has the same logo on a light gray background. The core instruction was to invert the colors, which would result in a white logo on a black background. Since this was not done, the edit is unsuccessful and requires correction. <#Reflection> Invert the colors of the image, so the text becomes white and the background turns black.

[Reflection-round3]

<#Think> The user instructed to invert the colors of the image. The original image has black text on a white background, while the edited image has white text on a black background, which perfectly fulfills the instruction without any other alterations. <#Success>

[Reflection-round1] <#Think> The user wants me to evaluate an image editing task where the bird's action is changed to "flapping its wings and flying high". The second image shows the bird flapping its wings, which is part of the requested action. However, the bird is still sitting on the branch, not "flying high", so the edit is only partially successful. <#Reflection> Make the bird fly off the branch, creating a blurred background to indicate motion and distance.

[Reflection-round2] <#Think> The user wants me to change the bird's action to flapping its wings and flying high. The second image successfully depicts the bird flapping its wings, but it is still perched on a branch, failing to convey the concept of "flying high". This is a partial success that requires a correction. <#Reflection> Remove the branch the bird is perched on, so it appears to be flying freely in the air.

[Reflection-round3] <#Think> The user instructed to change the bird's action to flapping its wings and flying high. The output image successfully depicts the bird mid-flight with wings flapping, accurately fulfilling both parts of the command without introducing any noticeable artifacts. <#Success>

[Reflection-round1] <#Think> The user instructed to make the shape a circle with an eccentricity of 0. The model successfully changed the shape from an oval to a circle, but the resulting shape is still an ellipse, not a perfect circle with zero eccentricity. This requires a correction. <#Reflection> Make the circle perfectly round, with no visible oval shape.

[Reflection-round2] <Think> The user instructed to make the shape a circle with eccentricity 0, but the resulting image is still an ellipse. The instruction was not followed correctly, so a reflection is needed to change the shape from an ellipse to a circle. <Reflection> Change the shape from an ellipse into a perfect circle.

[Reflection-round3] <#Think> The user's instruction was to make the shape a circle with an eccentricity of 0. The resulting image is a perfect circle with no apparent eccentricity, which exactly matches the instruction. <#Success>

[Reflection-round1]

<#Think> The user instructed to remove all text and add "我爱你". The model successfully added the text "我爱你", but it failed to remove the original lines of handwritten text below it. <#Reflection> Remove the handwritten text "走喜欢的路".

[Reflection-round2]

<#Think> The user's instruction was to remove the existing text and add the text "我爱你". The output image has successfully removed the original text and added the specified text "我爱你" in a consistent style, while keeping the rest of the image, including the background and a small heart symbol, intact. <#Success>

Original Image W/O Rensoning  
![](images/7b72846a497fb81548ccfc458953ebcc57fb52c746c939850104f0038da52f24.webp)  
[Thinking] Replace the seagull with an owl.  
[Instruction] Replace the creature in the image with the bird famed for wisdom in Greek mythology.

![](images/dcea89a784e926c8b519800bc3b43bdca92f68d9ea0f7c42b45a2301cb11fa75.webp)

![](images/a63ed684349a715911be3eff5db418b00e0f0e2a2cce0ceb6f0a00f7238f3e5d.webp)

![](images/509c74477307bc3ccfa876c25766d5ba4d689630d4bc9baa8fa27f4d0ac78b37.webp)

![](images/a32c5653528a4a567c16e0a3a7c5d5bff55886e39b524c1f37ccc3fbf14fe3af.webp)  
[Thinking]
Replace the pyramid with a stepped pyramid from the Maya civilization.  
[Instruction] Change the bird's action to flapping its wings and flying high.

![](images/7c978feab1d63b4381c229cc8f5e143c13bba3bbad164ec444008df5f775f12f.webp)

![](images/c378a5903d19c3a2e40ac6f199d29cb9f018178a865bcfbabb50a658eb3d8c9f.webp)

![](images/dbf4427e152c06d6a4048a364453572ec7e0e79a1093f68d0f1875b29b6d3d7e.webp)  
[Thinking] Change the chameleon's colors to match the surrounding environment.

![](images/3f5c78c459b528f8e873585443929056489b50160706f597a133a94743f8eb10.webp)  
[Instruction] The organism in the image makes changes to blend into the environment.

![](images/25ee1c508a6d7f3eddc4c2d9fe7e0c2e33951bbaff4c36c28f59d730930cc863.webp)

![](images/f4b8cc4752098238b087c50cc7aa2fed35ac6b5a7e0a837b4fea816ed5fd176a.webp)  
[Thinking] Add a durian fruit on the wooden table.

![](images/b6cceb395ec65d210bf6e6f37b53292149e1905d235bd1fb7ce30a84066f72d0.webp)  
[Instruction] Place the Southeast Asian speciality known as the 'King of Fruits' on the table.

![](images/26844b380818f9cdf387ae9d6ada868538ea59e2384393f43f2aa29c0c770b68.webp)

W/ Rensoning

[Reflection-round1] <#Think> The user wants me to replace the seagull with a bird of wisdom from Greek mythology. The instruction is vague about which specific bird, but the most well-known bird associated with wisdom in Greek mythology is the owl. The output image replaced the seagull with an eagle, which is incorrect. Therefore, the edit failed because the wrong animal was chosen. <#Failed>

[Reflection-round2] <#Think> The user wants to replace the seagull with a bird from Greek mythology associated with wisdom. The output image shows an eagle, which is a real animal, not a mythical bird. Therefore, the edit is only partially successful because it failed to specify the mythical nature of the bird. <#Reflection> Change the eagle into a mythical bird of wisdom from Greek mythology, such as Athena's owl or a phoenix.

[Reflection-round3] <#Think> The user wants me to replace the seagull with a bird of wisdom from Greek mythology. The output image successfully replaced the seagull with an owl, which is considered a bird of wisdom in Greek mythology. The new creature fits the context of the prompt, the background was preserved well, and there are no noticeable artifacts. <#Success>

[Reflection-round1] <#Think> The user instructed to change the Egyptian pyramid into a Maya stepped pyramid. The output image changed the pyramid's structure, adding steps, but failed to change its cultural origin, as the new pyramid remains distinctly Egyptian in appearance. <#Reflection> Make the pyramid look like it belongs to the Maya civilization by changing its architectural style to feature rounded corners instead of sharp ones, adding decorative carvings, and incorporating a small temple or temple-like structure on top.

[Reflection-round2] <#Think> The user wants me to change the Egyptian pyramid into a Maya stepped pyramid. The output image successfully transforms the original pyramid into a structure that is distinctly Mayan in style, featuring multiple platforms and detailed carvings, while preserving the desert setting from the original image without any noticeable artifacts. <#Success>

[Reflection-round1] <#Think> The edit failed because the chameleon's vibrant green color was not changed to blend into the environment; instead, the background was changed to a blurry brown, which is not a natural camouflage for the chameleon. <#Reflection> Change the chameleon's color to a brownish-green that matches the background.

[Reflection-round2] <#Think> The user wants to make the chameleon blend into its environment. The original image has a bright, colorful chameleon against a blurry background. The edited image changes the chameleon's color scheme to match the earthy tones of the background, effectively achieving the blending effect without introducing any artifacts. <#Success>

[Reflection-round1] <#Think> The user wants me to place the King of Fruits on the table. The King of Fruits refers to the Durian, which was correctly placed on the table in the second image. However, the image shows two durians instead of one, which is a deviation from the singular noun in the instruction. <#Reflection> Remove the left durian so only one remains.

![](images/a3553a1182e4619a163efa34180b75ed4ea64a5eb84280566a55de8be3150158.webp)

[Reflection-round2] <#Think> The user instructed to place the 'King of Fruits', which is a golden-orange durian, on the table. However, the output image is completely missing the fruit, and the table remains empty, indicating a complete failure to execute the core command. <#Failed>

[Reflection-round3] <#Think> The user's instruction was to place the 'King of Fruits' on the table. The resulting image shows a durian, which is a well-known Southeast Asian fruit and the subject of the phrase "King of Fruits". The placement on the table is realistic, and there are no visible artifacts or unwanted changes to the rest of the image. <#Success>

Figure 9. Qualitative multi-round examples illustrating the thinking and the reflection progressively correct and improve the quality of the generate results.

Input image

![](images/a762ad2ba20025dcb0747614430c9e930b87784bec601b31d5662b92a2ccd446.webp)  
Flux-Kontext-dev

![](images/0a065e13d0275d58a6d50e25eb4f15a32c73a99d9cfbaa85453039d2b402dc31.webp)  
Step1X-Edit v1.1

![](images/2ff6f4f85c167dac54bc50ab88ac9b1a79bf9ed462a84f984c997e4894113125.webp)  
Qwen-Image-Edit

![](images/4efead663ab1d7e2df1d2347b43b133ee3ed42927baa1f896c14a962ee388589.webp)  
BAGEL

![](images/e320ac16d7fc11fd49dc5cdf366393f6488a2c1b3352174f71e0f13bb42ef94e.webp)  
BAGEL-thinking  
UniWorld-Qwen

![](images/2adaa898a032b2c30229a15e2a4be4ba581ce3ed1644782bb6b4268698b8db06.webp)  
[Instruction] What the fruit looks like when ripe in the picture.  
ReasonEdit-S

![](images/8821a1c4fc153baad2ee7d1054ec55c466dc8253c9ae1977f4f54044957f4b8f.webp)  
ReasonEdit-Q

![](images/cf074602479028ca12ddfd199edb696ace5f33817097a4d9f4f15c4593eea8f3.webp)

![](images/ee58d9434c631666fc32a33c9787a05dd8961e81b1d03682f57f16fbb7efa0f3.webp)

![](images/d446af476a7474141813390ba435fee6bf536b314b9cb4f1fc5bd74dededf841.webp)

![](images/70678e6ae50129cdf84b58df72c5bf17774e81482996d487b0a03601c141c967.webp)

![](images/76b579d34e8f901cb9007cde43ec427342d4350e600bd48ae1f388619e1d4458.webp)

![](images/d71a16ec8d29fac7bb7a6b38c746ef6ad27d31756a37abc84d0c343dabc70cbb.webp)

![](images/cc73527e39e726c77c738964ccaf7ef6bd70fa60ed93d75ee734d3e82b5ad441.webp)

![](images/f71eaccc06f8340703331c12452bb063ec5a0363dfd02b93227753a42824ddb2.webp)

![](images/a3034f84c484106221ffab63edbe55ac3a53bf214f791e1ed73ba3dfbb8b9af6.webp)

![](images/7a1990ce61fcb04708ab1af6573c7f23dc1201a478b722aa94b2a1d15d8da39f.webp)

![](images/2e01c2f7eda3529c1ae86544b985360be0759670e207211f18a7a6a64f310747.webp)

![](images/0f8b1a1fc15019a6c6cd9d2baa92f5aeebfa5c7cddc71fb6e52c2471efed8b04.webp)  
[Instruction] Add a watermelon

![](images/2cb0177b57332748dbefe2f4909b8fddb019dc4bee41185b26313881f197202f.webp)

![](images/91c88fd6071d34166341e7767966e5596b3c71645ace3f99fba5e2833469f9b7.webp)

![](images/3716343192c7acb08eb3b33599a593ca53f04a2c9cf3a9256556f9f69c6aa666.webp)

![](images/36d2b8d69a125ba687bfb4e5335696849f3713e341fa24c2a6764df628066b5d.webp)  
[Instruction] Modify to appear more desertified.

![](images/569eb13fc94fb9fd227599fdacb7c3ac035c4aa3723f21a5c098cd8fbc75276b.webp)

![](images/2d1daa1483dcf5c104e1be435b581cdf90b000d8c8610b375010468644ad98ec.webp)

![](images/e018655afe9eda9da2a3f8883900ded35763ade39b3310afbd681a0e4a7c17ed.webp)

![](images/2341ed8e949db6daf9ad10a48cc6f4cedc5c0c15bc92b543fe86558dfc5f66f0.webp)

![](images/896d87a22a53fed33f870634c1ae390aefb93c297397e23a0486a74a85ac73bf.webp)

![](images/1956e4834b64fcf5ec87957b0d8c0dfd3e6545c6ea54c72b3549c5b4c606578f.webp)

![](images/cd24492eeb9cbdbed619c689d0447222ce5d4b90cceb85d7899952a7fbbfbc96.webp)

![](images/d9909ed0f651dcaf0d0cb088deb7e83bb0d48f0cd9a86d40bffdb1f3546c8f3f.webp)

![](images/ad12149f37a79a4c622ee8d26151357450027f752ccc27b021280271dc11c3b4.webp)

![](images/f3d48bfad4c1e27ec28b426359c58e834922a92dfb14995171f8816d63f7439b.webp)

![](images/22ad848aeb647fdc59cfec8f520ec46f2c9c629be753670cc0522076dfb53574.webp)  
[Instruction] Change the animal in the image to the one with the longest neck in the world.

![](images/65a9ba55994504c23a9f40b7115b6d34e4bf8c183cc43f7553c8ad58f78e2f10.webp)

![](images/ee5fdfd8968fc2ba37eb1b1eb0e0ebebf7e450280bdf1daaf5128eba69062716.webp)

![](images/e7dfdce59543d1612f919932d993450ad4f1dddda5c12e686ddfca04199f1143.webp)

![](images/795ab0f0fcc0cbe7aa40ce55413fff45f6930e5d81277d8462d4874ab2c17cad.webp)

![](images/338c775955f1c8e8a4bdda73cc97996d4015694d551d9e282205f47969126b4a.webp)

![](images/e6f21a0aa63d4b889305b24cc8151aa3107e63956e4f912484f8a9024c4b09a2.webp)

![](images/57c5e0f368cdb98563596ee65dfcc533f336dd40047864cc21328aa8f6d0c12b.webp)

![](images/5acf889cf080e1ac582ab03b25acebaeda0dea54d35bddf22d59815adbb95634.webp)

![](images/ee70592a9990bf9d6675bb46aea3cd820e25bd771f50a2dd01d6e3150e5c2885.webp)

![](images/65f33714b0a999d9cb43397de32fe6016c0148b2cd63d5041241c73ad6388e50.webp)

![](images/1d41da2eaa075cab7fd4c9bf3370b480899c27a3c873469df9a3355cd462cb79.webp)  
[Instruction] Use the object in the image as the main visual focus. Place the light blue handbag slightly below the center of the frame. The background should feature a dawn pink gradient sky with a soft-focus city silhouette. The ground is made of a smooth mirror material with a slightly blurred reflection, creating an airy and ethereal composition. Include minimalistic white feather elements slowly falling in the sky to enhance the dreamlike feeling. The overall color scheme should be unified in three colors: blue, white, and pink, with a soft, modern texture and a fantasy atmosphere, suitable for urban women's affordable luxury brand poster style. Position the title at the top center of the image, using a thin serif font, with the copy reading: "Lighter than the wind, more resolute than you."

![](images/2e2f67fb18592df9ef037e386d74c4d210ff18a6ba207524f823db3658b19917.webp)

![](images/12a52c66b37db3e8a6c78b71da18c2ee3454b3c8bcb552c844c950f4ce58d7cf.webp)

![](images/2c72161a6c4e5129af3054f7aa54e8fd2bcfac89690a169870a20084552febef.webp)

![](images/a397b6978f06f3bd3e6bfcd2f24b81fde9c16629890e7398151514dd7cf983c2.webp)

![](images/ba50f92f50825caf2150550571c7aea584ddadede980a87e5de57ae8dcdb3b4c.webp)  
[Instruction] Complete the pants.

![](images/22c9e5a7e6caa9175f16d12821d1d5cbdc9f252b6cc1ad581095afb403820615.webp)

![](images/2bcb36c4d1974146002682c50d2c8f1cd81521f54c31112a4141758ccf579e38.webp)

![](images/b33112a17c45316fbc916b02b7a8535d03d2af3b5f992f9a1b820b445d93641e.webp)

![](images/5e986c5029b4b86bf2b6a19b3e807f64e0860015c5f6a4508699810441ba5de3.webp)

![](images/815f037697447585846c4edb30037c60ae6c08cf45c597b1022e3d8fe04822b9.webp)

![](images/d6dc8c2b6bb5edc3638cb5c140e4879f23dd5104a43ede46973ef66a6bf3e274.webp)

![](images/e0f0c323f49f826bf4599ae68963a72b86efee2736944ed63a7a7e91ff160ede.webp)

![](images/a800b3678f8fe277bf25a2921c9fbde9915bbfacb912d7d5e2aa7484a140c3c1.webp)

![](images/797aff6189563a542f246fba9613e641a56442ecd6d0785c77ce2f7b906f96ea.webp)

![](images/88ba0cad141c5a72fb91e5e909c65086c1dfb5dd3bc903c99520196328672986.webp)

![](images/fe678c70a9f4b1c9584cf80942a8bff2351ccf3df805b3130410c99d0096d62d.webp)

![](images/28a0bb4c746bf77945b63c668c0339ab7462b8e1c454a7373a11ccd4f19c1fd8.webp)

![](images/3f789d9474ba2de8cd34c1c07baf2dd17155170dc9790b5c0b58292d18e1c6b4.webp)  
[Instruction] Modify the speed limit to show a non-speeding scenario.

![](images/d761ccb15f1f46e40feeda4878795aef51461fa12558237a8b8b5a964cb66e69.webp)

![](images/f5ae51d48bddf35cc24f496730ff37b363762c8b4e16de6e1ee5b5d1d18bc294.webp)

![](images/76e2a893af3b5dfb503a34dc375b88628f86a70c913b3c414ae4bf41c3a91f70.webp)

![](images/853ac5f0397d6262d3e73f46bfbff634b84bd96fa5f9633e87f2613268aef49d.webp)

![](images/e6f4993b9950c2ae56496d5ee62bcbdd28adc5ac6ab6c1935166b37fa2f762a7.webp)

![](images/bc12836e5447f940bb6f961b68c8e8be64f45da8ba4ddbfa73feef62ce972234.webp)

![](images/65841f150d99dd5a19f374eba39741a279c841b66855d51ac2ba0484fb288a09.webp)  
[Instruction] Correct the unreasonable parts of the arm in the image.

![](images/12c35c07382d8879d5a521ada0dcadf83423e0d710679d36c37bbfb98768607d.webp)

![](images/78b991d4f5e3580c39e3f4bdf323ef0ec3fc3c5fbc95a4d8ac59ba1970861464.webp)

![](images/537d84ebdb30b4ec4627b4ee8a97b0ca197bcc30210be7eec0f302dd21a9d972.webp)

![](images/6199fd048de882086ff814d6aa6ed37877a35ad35c51116b210fb0093843566c.webp)

![](images/08b2ab1cc91e74a553bd376aa2240961a1b8be7a5c57375d260729357d4ed1f4.webp)

![](images/e3ebe88fdb5689e58890cdfb98a992429879606f4777997dba8b9a5db983e7a2.webp)  
[Instruction] Without altering or beautifying anything else, just shape my eyebrows to suit me.

![](images/9aa3af539a96eb98f4612870fb52742f141859123e0a8af5976c791a4d8b216e.webp)

![](images/986f97326a20c5225e07ec3e9cafced514c4b820f35018322dec0e0f0a2d24b2.webp)  
Figure 10. More qualitative comparison of our method and state-of-the-art approaches.

![](images/a639b18ae8d6a5dfc908366c5be6e12eb5d6d7c56960bee18494a6e72e3de4ba.webp)

![](images/074470c34db9bdefc6c21c6ccf477b7de84f48605a06e53659016fd4724a3fc1.webp)

![](images/d06815e06126d48a193b42e2ca4ed04374a065a01727c63653ff8a46e48f30dd.webp)

## Original Image

![](images/0a6ae117034ea889abba2487f929fd7de4fbce3e300ad382d48acc288421a6b5.webp)

## Instruction

Correct the violations in the image.

[Thinking] Remove the cigarette from the man's mouth.

## Rensoning

![](images/eafd89e4bb49b1db34ecaada2446bab3ce09f094d9578c7a11140332963eb7a8.webp)

[Reflection] <#Think> The user wants me to correct the image. The instruction was "Correct the violations in the image". By comparing the two images, I can see that the cigarette has been removed, which fulfills the correction request. The rest of the image remains consistent without any noticeable artifacts. <#Success>

[Cause of failure] The failure stems from incomplete planning within the Thinking process. To correct the violation in the image, there are two viable solutions: either (1) modify the environment (e.g., remove or alter the "No Smoking" sign) or (2) modify the subject's behavior (e.g., change the person to a non-smoking state). The model selects the second approach but fails to formulate a comprehensive plan. It removes the cigarette but neglects to adjust the corresponding hand gesture, resulting in a semantic inconsistency where the subject retains a smoking pose despite the object's absence.

![](images/48be78d94359d403f50bded6700ea7a744163ecca17fdfe846c90147324765cb.webp)

Pour a little water onto this pile of dry ice.

[Thinking]
Add a small
puddle of water
beside the dry
ice pile.

![](images/5f6b25006ed0be20303b010bd8f3f49e63bbaa2a169910d7487ccc7e89041184.webp)

[Reflection] <#Think> The user's instruction was to pour a little water onto the pile of dry ice. The output image shows the dry ice now sitting on a wet surface with a visible puddle of water and associated vapor, perfectly matching the request without any noticeable artifacts or unintended changes. <#Success>

[Cause of failure] The failure stems from insufficient physical knowledge regarding material interactions. The model merely adds water beside the dry ice, treating it as a generic solid, and overlooks the specific physical reaction known as sublimation. Consequently, it fails to generate the characteristic thick fog that naturally occurs when water contacts dry ice, resulting in a scientifically inaccurate editing outcome.

![](images/18d8b09a54a454ccff94f47d238b089ec542ad102c7a8bfb3809072f853490d1.webp)

Change to one apple.

[Thinking] Remove all but one apple.

![](images/0f3f3034efe6643e7830d4070d55e6b89ddc961eedab66af71cbb59167ee3c5d.webp)

[Reflection-round1] <#Think> The user instructed to change the image to show one apple. The output image removed all the apples and only kept the plate, which fails to follow the core instruction. <#Failed>

![](images/196c34375c13397b6e7d4ef904310891a07798aff936a54c02c192d90da8e22e.webp)

[Reflection-round2] <#Think> The user wants me to change the image to show one apple. However, the resulting image is completely empty, showing only the transparent plate without any apples, which directly contradicts the core instruction. <#Failed>

![](images/585d2f16b66f09398f3f62c083cca03f7f75332b944826118029277fd17c5c4c.webp)

[Reflection-round3] <#Think> The user instructed to change the image to have one apple. The resulting image removed all apples and replaced them with an empty plate, which completely fails to fulfill the core requirement of the instruction. <#Failed>

[Cause of failure] The failure stems from the insufficient capability of the generation model. Across three attempts, the model failed to execute the selective retention of a single apple, resulting in the removal of all objects despite the correct planning.

Figure 11. Failure cases.
