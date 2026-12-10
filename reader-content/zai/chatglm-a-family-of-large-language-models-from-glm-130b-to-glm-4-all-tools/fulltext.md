---
id: zai:chatglm-a-family-of-large-language-models-from-glm-130b-to-glm-4-all-tools
title: ChatGLM: A Family of Large Language Models from GLM-130B to GLM-4 All Tools
source_url: https://github.com/zai-org/GLM-4
source_sha256: cdaafe84e614c44e639cba702a686b0a1caf0bd3e49d9155ad5e8f13256a422d
ocr_sha256: 54ac69bef512b9329354ad6641444c717c48115d52f2471d2df1df901499198a
---

# ChatGLM: A Family of Large Language Models from GLM-130B to GLM-4 All Tools

Team GLM

$^{1}$ Zhipu AI $^{2}$ Tsinghua University

ZHIPU·AI

\*Team GLM: Aohan Zeng, Bin Xu, Bowen Wang, Chenhui Zhang, Da Yin, Dan Zhang, Diego ROJAS,
Guanyu Feng, Hanlin Zhao, Hanyu Lai, Hao Yu, Hongning Wang, Jiadai Sun, Jiajie Zhang, Jiale Cheng, Jiayi
Gui, Jie Tang, Jing Zhang, Jingyu Sun, Juanzi Li, Lei Zhao, Lindong Wu, Lucen Zhong, Mingdao Liu, Minlie
Huang, Peng Zhang, Qinkai Zheng, Rui Lu, Shuaiqi Duan, Shudan Zhang, Shulin Cao, Shuxun Yang, Weng
Lam Tam, Wenyi Zhao, Xiao Liu, Xiao Xia, Xiaohan Zhang, Xiaotao Gu, Xin Lv, Xinghan Liu, Xinyi Liu,
Xinyue Yang, Xixuan Song, Xunkai Zhang, Yifan An, Yifan Xu, Yilin Niu, Yuantao Yang, Yueyan Li, Yushi Bai,
Yuxiao Dong, Zehan Qi, Zhaoyu Wang, Zhen Yang, Zhengxiao Du, Zhenyu Hou, Zihan Wang.

†Team members are listed alphabetically by first name.

Preprint. Under review.

## Abstract

We introduce ChatGLM, an evolving family of large language models that we have been developing over time. This report primarily focuses on the GLM-4 language series, which includes GLM-4, GLM-4-Air, and GLM-4-9B. They represent our most capable models that are trained with all the insights and lessons gained from the preceding three generations of ChatGLM. To date, the GLM-4 models are pre-trained on ten trillions of tokens mostly in Chinese and English, along with a small set of corpus from 24 languages, and aligned primarily for Chinese and English usage. The high-quality alignment is achieved via a multi-stage post-training process, which involves supervised fine-tuning and learning from human feedback. Evaluations show that GLM-4, 1) closely rivals or outperforms GPT-4 in terms of general metrics such as MMLU, GSM8K, MATH, BBH, GPQA, and HumanEval, 2) gets close to GPT-4-Turbo in instruction following as measured by IFEval, 3) matches GPT-4 Turbo (128K) and Claude 3 for long context tasks, and 4) outperforms GPT-4 in Chinese alignments as measured by AlignBench. The GLM-4 All Tools model is further aligned to understand user intent and autonomously decide when and which tool(s) to use—including web browser, Python interpreter, text-to-image model, and user-defined functions—to effectively complete complex tasks. In practical applications, it matches and even surpasses GPT-4 All Tools in tasks like accessing online information via web browsing and solving math problems using Python interpreter. Over the course, we have open-sourced a series of models, including ChatGLM-6B (three generations), GLM-4-9B (128K, 1M), GLM-4V-9B, WebGLM, and CodeGeeX, attracting over 10 million downloads on Hugging face in the year 2023 alone. The open models can be accessed through https://github.com/THUDM and https://huggingface.co/THUDM.

![](images/2220c92730800eeb3c8a851284e69632dcb39fd5873cdee270890d4806856bd9.webp)  
Figure 1: Timeline of the GLM family of language, code, vision, and agent models. The focus of this report is primarily on the language models, i.e., ChatGLM. The APIs are publicly available at https://bigmodel.cn and open models can be accessed through https://github.com/THUDM.

## 1 Introduction

The rapid development of large language models (LLMs) has been phenomenal $[57]$. Take one of the most successful model series, the OpenAI's GPT models, as an example: the original GPT-3 model released in 2020 $[3]$ marked a significant scale-up from GPT-1's 117 million parameters and GPT-2's 1.5 billion parameters, to 175 billion parameters. This scale-up enables the decoder-only transformer-based GPT-3 model with in-context learning and generalized capabilities: according to OpenAI, the GPT-3.5 series improved upon GPT-3 by incorporating instruction tuning, supervised fine tuning (SFT), and/or reinforcement learning from human feedback (RLHF) $[29]$. This has now become a standard procedure to create performing LLMs, including the PaLM models $[6]$, the LLaMA models $[41]$, the Gemini models $[40]$, and many more.

In a parallel line to the popularly adopted LLMs development practices, we proposed the General Language Model (GLM) architecture $[11]$ featured with the autoregressive blank infilling objective and open-sourced the GLM-10B model in 2021 (See the GLM timeline in Figure 1). Starting in late 2021, we began pre-training GLM-130B $[53]$. The goal was to train a 100B-scale model to match or surpass GPT-3 (davinci) while also verifying the techniques for successfully training models at this scale, along with other contemporary efforts such as OPT-175B $[54]$ and BLOOM-176B $[33]$. We completed the 400B-token training and evaluation of GLM-130B in July, and subsequently released the model and pre-training details $[53]$ in August 2022. According to HELM in November 2022, GLM-130B matches GPT-3 (davinci) across various dimensions $[20]$.

Following this, we initiated instruction tuning on GLM-130B. Later, ChatGPT further motivated us to align the base models with SFT and RLHF. We created and crafted the prompt-response pairs from scratch and performed SFT, while also starting to examine how to effectively apply RLHF. On March 14, 2023, the aligned model, ChatGLM-130B, went live on https://chatglm.cn. In addition, a smaller version, ChatGLM-6B [13], was open-sourced on the same day, attracting significantly more attention than anticipated. It was designed to have 6.2 billion parameters for 1) facilitating fast iteration of pre-and post-training techniques as well as data selection, and 2) enabling local deployment on consumer-grade graphics cards using INT4 quantization. Since then, we have been rapidly exploring and refining our pre-training and alignment techniques, leading to the second and third generations of ChatGLM series every other three months, both of which were pre-trained entirely from the beginning.

![](images/3b0ffade8a8b628f06d6d26e3e10952eef7a9ebeba6b23d7ec432176cc3873c2.webp)  
Figure 2: An Illustrative Example of GLM-4 All Tools.

ChatGLM-6B was pre-trained on approximately one trillion tokens of Chinese and English corpus with a context length of 2,048 (2K), supplemented mostly by SFT. Released in June, ChatGLM2-6B was pre-trained and aligned with more high-quality data, leading to substantial improvements over its predecessor, including a 23% improvement on MMLU, 571% on GSM8K, and 60% on BBH. By adopting the FlashAttention technique [8], its context length was extended to 32K. Additionally, the integration of Multi-Query Attention [35] contributed to a 42% increase in inference speed. Taking this further, our 2nd generation code model CodeGeeX2-6B was developed by pre-training on an additional 600 billion code tokens. It demonstrated Pass@1 improvements over the initial generation, CodeGeeX-13B [58], with increases of 57% in Python, 71% in C++, 54% in Java, 83% in JavaScript, and 56% in Go as measured by HumanEval-X. When adapting to Character-based Dialogues, CharacterGLM [61] allows effective and safe character customization on LLMs. By further adapting more diverse training datasets, more sufficient training steps, and more optimized training strategies, ChatGLM3-6B topped 42 benchmarks across semantics, mathematics, reasoning, code, and knowledge. Starting from this generation, ChatGLM also supports function call and code interpreter, as well as complex agent tasks [22; 52; 18]. In the course of these developments, we also developed models with 1.5B, 3B, 12B, 32B, 66B, and 130B parameters, allowing us to validate our observations and establish our own scaling laws.

With all the lessons learned and experiences accumulated, we kicked off the training of GLM-4. The first cutoff checkpoint then underwent a multi-stage post-training process (e.g., SFT, RLHF, safety alignment) with a focus on the Chinese and English language for now. Subsequently, it was developed into two distinct versions: GLM-4 and GLM-4 All Tools, both supporting a 128K context length. Since January 16, 2024, GLM-4 (0116) has been made available through the GLM-4 API at https://bigmodel.cn, and GLM-4 All Tools is accessible via the website https://chatglm.cn and mobile applications that support the creation of one's own agent—GLMs. The latest models are GLM-4 (0520) and GLM-4-Air (0605) with an upgrade on both pre-training and alignment. GLM-4-Air achieves comparable performance to GLM-4 (0116) with lower latency and inference cost. Evaluations of GLM-4 were performed on a variety of language benchmarks. These evaluations assess GLM-4's general abilities in English, instruction following in both English and Chinese, and alignment, long-context, and agent capacities in Chinese.

Table 1: Performance of Open ChatGLM-6B, ChatGLM2-6B, ChatGLM3-6B, and GLM-4-9B.

<table><tr><td>Language</td><td>Dataset</td><td>ChatGLM-6B(2023-03-14)</td><td>ChatGLM2-6B(2023-06-25)</td><td>ChatGLM3-6B-Base(2023-10-27)</td><td>GLM-4-9B(2024-06-05)</td></tr><tr><td rowspan="11">English</td><td>GSM8K</td><td>1.5</td><td>25.9</td><td>72.3</td><td>84.0</td></tr><tr><td>MATH</td><td>3.1</td><td>6.9</td><td>25.7</td><td>30.4</td></tr><tr><td>BBH</td><td>0.0</td><td>29.2</td><td>66.1</td><td>76.3</td></tr><tr><td>MMLU</td><td>25.2</td><td>45.2</td><td>61.4</td><td>74.7</td></tr><tr><td>GPQA</td><td>-</td><td>-</td><td>26.8</td><td>34.3</td></tr><tr><td>HumanEval</td><td>0.0</td><td>9.8</td><td>58.5</td><td>70.1</td></tr><tr><td>BoolQ</td><td>51.8</td><td>79.0</td><td>87.9</td><td>89.6</td></tr><tr><td>CommonSenseQA</td><td>20.5</td><td>65.4</td><td>86.5</td><td>90.7</td></tr><tr><td>HellaSwag</td><td>30.4</td><td>57.0</td><td>79.7</td><td>82.6</td></tr><tr><td>PIQA</td><td>65.7</td><td>69.6</td><td>80.1</td><td>79.1</td></tr><tr><td>DROP</td><td>3.9</td><td>25.6</td><td>70.9</td><td>77.2</td></tr><tr><td rowspan="4">Chinese</td><td>C-Eval</td><td>23.7</td><td>51.7</td><td>69.0</td><td>77.1</td></tr><tr><td>CMMLU</td><td>25.3</td><td>50.0</td><td>67.5</td><td>75.1</td></tr><tr><td>GAOKAO-Bench</td><td>26.8</td><td>46.4</td><td>67.3</td><td>74.5</td></tr><tr><td>C3</td><td>35.1</td><td>58.6</td><td>73.9</td><td>77.2</td></tr></table>

First, on the most commonly-used English academic benchmarks—MMLU, GSM8K, MATH, BBH, GPQA, and HumanEval, GLM-4 0520 achieves performance closely comparable to that of GPT-4 0613 [28] and Gemini 1.5 Pro [40]. For example, it scores 83.3 vs. 86.4 and 83.7 on MMLU, respectively. Second, according to IFEval [62], GLM-4's instruction following capacities on both prompt and instruction levels are approximately as effective as GPT-4-Turbo in both English and Chinese. Third, in terms of Chinese language alignment, GLM-4 outperforms GPT-4 and matches GPT-4-Turbo across eight dimensions in AlignBench [23]. Finally, for long-context tasks, the GLM-4 (128K) model matches the performance of GPT-4 Turbo and Claude 3 Opus as measured by LongBench-Chat [1], i.e., 87.3 vs. 87.2 and 87.7, respectively.

The GLM-4 All Tools model is specifically aligned to better understand user intent and autonomously select the most appropriate tool(s) for task completion. For example, it can access online information via a web browser in a multi-round manner, use Python interpreter to solve math problems, leverage a text-to-image model to generate images, and call user-defined functions. Figure 2 illustrates an example showing GLM-4 All Tools with a web browser and Python interpreter for addressing the user query of “Search for the global population from 2000 to 2023, then calculate the average annual growth rate”. Our first-hand test shows that it not only matches but often surpasses the capabilities of GPT-4 All Tools for common tasks.

Following our three generations of open ChatGLM-6B models, we also openly released the GLM-4-9B (128K and 1M context length) model. GLM-4-9B is pre-trained on approximately ten trillion tokens of multilingual corpus with a context length of 8192 (8K) and post-trained with the same pipeline and data used for GLM-4 (0520). With less training compute, it outperforms Llama-3-8B [26] and supports all the functionality of All Tools in GLM-4. We also provide an experimental model GLM-4-9B-Chat-1M with 1 million (1M) context length (about 2 million Chinese characters). Table 1 shows the performance of the three generations of ChatGLM-6B models and GLM-4-9B, illustrating the progressive improvements of ChatGLM over time.

Figure 3 summarizes the major improvements and features from GLM-130B to GLM-4 All Tools. Throughout this journey, we have also contributed to the open development of the code LLMs (CodeGeeX [58]) as well as visual language models for image understanding (CogVLM [45] and CogAgent [16]) and text-to-image generation (CogView [9; 10; 59]). The open models and data can be accessed via https://github.com/THUDM and https://huggingface.co/THUDM.

![](images/ebc12dac57a750b6df1b739433f6792dc7704c3c0532627f4b88a52c13fcdf7a.webp)  
Figure 3: From GLM-130B to ChatGLM to ChatGLM2/3 to GLM-4 All Tools.

## 2 ChatGLM Techniques

In this section, we introduce both the pre- and post-training techniques we adopted and developed in ChatGLM, including the model architecture, pre-training data, alignment, and All Tools. We have detailed technical reports introducing each of the major techniques we used to reach GLM-4.

Pre-Training Data. Our pre-training corpus consists of multilingual (mostly English and Chinese) documents from a mixture of different sources, including webpages, Wikipedia, books, code, and research papers. The data processing pipeline mainly includes three stages: deduplication, filtering, and tokenization. The deduplication stage improves data diversity by removing duplicated or similar documents, with both exact and fuzzy deduplication. The filtering stage for webpages improves data quality by removing noisy documents that contain offensive language, placeholder text, source code, etc. The tokenization stage converts text into a sequence of tokens for further processing. The number of tokens in the pre-training data directly affects model training speed. To optimize this aspect, we employ the byte-level byte pair encoding (BPE) algorithm $[34]$ to separately learn the Chinese and multilingual tokens and merge them with the tokens of the cl100k\_base tokenizer in tiktoken $[27]$ into a unified vocabulary with a size of 150,000. In the final training set, we re-weight different sources to increase the importance of high-quality and educational sources like books and Wikipedia. To this end, the pre-training corpus consists of around ten trillion tokens.

Throughout the four generations of ChatGLM development, our findings align with existing studies $[60]$: data quality and diversity are crucial for building effective LLMs. Despite the empirical lessons and insights gained, we have to date yet to identify a fundamental principle that could guide the processes of data collection, cleaning, and selection, which might inspire future research directions.

Architecture. The GLM family of LLMs is built on Transformer $[43]$. In GLM-130B $[53]$, we explored various options to stabilize its pre-training by taking into account the hardware constraints we faced at the time. Specifically, GLM-130B leveraged DeepNorm $[44]$ as the layer normalization strategy and used Rotary Positional Encoding (RoPE) $[38]$ as well as the Gated Linear Unit $[36]$ with GeLU $[15]$ activation function in FFNs. Throughout our exploration, we have investigated different strategies to enhance model performance and inference efficiency. The recent GLM-4 model adopts the following architecture design choices.

\- No Bias Except QKV: To increase training speed, we removed all bias terms with the exception of the biases in Query, Key, and Value (QKV) matrices of the attention layers. In doing so, we observed a slight improvement in length extrapolation.

\- RMSNorm and SwiGLU: We adopted RMSNorm and SwiGLU to replace LayerNorm and ReLU, respectively. These two strategies brought better model performance.

\- Rotary positional embeddings (RoPE): We extended the RoPE to a two-dimensional form to accommodate the 2D positional encoding in GLM.

\- Group Query Attention (GQA): We replaced Multi-Head Attention (MHA) with Group Query Attention (GQA) to cut down on the KV cache size during inference. Given GQA uses fewer parameters than MHA, we increased the FFN parameter count to maintain the same model size, i.e., setting $d_{\text{ffn}}$ to 10/3 of the hidden size.

The context length of our models was extended from 2K (ChatGLM), to 32K (ChatGLM2 and ChatGLM3), and to 128K and 1M (GLM-4). These expansions were achieved not only through context extension—position encoding extension [31; 5] and continual training [47] on long text—but also long context alignment, enabling GLM-4 to effectively handle very long contexts (Cf [1] for technical details).

Alignment. Pre-training builds the foundation of LLMs while post-training $[29]$ further refines these models to align with human preferences, such as understanding human intents, following instructions, and facilitating multi-turn dialogues. For GLM-4, the alignment is mostly achieved with supervised fine-tuning (SFT) and reinforcement learning from human feedback (RLHF) $[17]$. In SFT, we find that authentic human prompts and interactions instead of template-based or model-generated responses are vital to the alignment quality. While SFT largely aligns the base models with human preferences, RLHF can further help mitigate issues of response rejection, safety, mixture of bilingual tokens generated, and multi-turn coherence among others.

For the first generation of our models (ChatGLM-6B and ChatGLM-130B), the prompt-response pairs were mostly annotated by the model developers. For later models, the alignment data is a combination of in-house annotation and proprietary data acquired from third parties, subject to strict quality control measures. Similar to existing practices $[42]$, annotators are instructed to score model responses from several dimensions, including safety, factuality, relevance, helpfulness, and human preferences.

ChatGLM Techniques. Throughout the development of ChatGLM, we have introduced and will publish techniques that are used to enhance its performance.

\- Emergent Abilities of LLMs [12]: We examined the relationship between pre-training loss and performance on downstream tasks and found that with the same pre-training loss, LLMs of different model sizes and training tokens generate the same downstream performance. We also found that on some tasks (such as MMLU and GSM8K), the performance improves beyond random chance only when the pre-training loss falls below a certain threshold. We thus redefine emergent abilities as those exhibited by models with lower pre-training losses [12].

\- LongAlign [1]: To extend LLMs' context window size, we proposed LongAlign—a comprehensive recipe for long context alignment. It enables GLM-4 to process long context texts (up to 128K tokens) with performance comparable to that of Claude 2 and GPT-4 Turbo (1106).

\- ChatGLM-Math [48]: To improve math problem solving in LLMs, we introduced ChatGLM-Math that leverages self-critique rather than external models or manual annotations for data selection.

\- ChatGLM-RLHF [17]: To align LLMs with human feedback, we introduced ChatGLM-RLHF—our practices of applying PPO and DPO into LLMs.

\- Self-Contrast [24]: To avoid the need for expensive human preference feedback data, we developed a feedback-free alignment strategy Self-Contrast. It utilizes the target LLM to self-generate massive negative samples for its RLHF alignment.

\- AgentTuning [52]: To improve LLMs' agent capabilities, we developed the AgentTurning framework with the AgentInstruct instruction-tuning dataset that includes high-quality interaction trajectories between agents and environment.

\- APAR [21]: To improve the inference speed of LLMs for responses with hierarchical structures, we presented an auto-parallel auto-regressive (APAR) generation approach. It leverages instruct tuning to train LLMs to plan their (parallel) generation process and execute APAR generation.

\- Benchmarks: We also developed several open LLM benchmarks, including AgentBench [25] for evaluating LLMs as agents, LongBench [2] for evaluating the long context handling performance of LLMs, AlignBench [1] to measure the alignment quality of ChatGLM with Chinese language content, HumanEval-X [58] to evaluate HumanEval [4] problems in programming languages beyond Python, as well as NaturalCodeBench (NCB) to measure models' capacities to solve practical programming tasks.

GLM-4 All Tools. The latest ChatGLM models are GLM-4 and GLM-4 All Tools, both of which were trained and aligned by using the techniques above. GLM-4 All Tools is a model version further aligned to support intelligent agents and related tasks. It is trained to autonomously understand user intent, plan complex instructions, and call one or multiple tools (e.g., web browser, Python interpreter, and the text-to-image model) to complete complex tasks. Figure 4 presents the overall pipeline of the GLM-4 All Tools system. When a user issues a complex request, the model analyzes the task and plan the problem-solving process step by step. If it determines that it cannot complete the task independently, it will sequentially call one or multiple external tools, utilizing their intermediate feedback and results to help solve the task.

![](images/49656b4e036c8b46b74f6d02dd68ce608ebf16b3001231533a36ed0a834c9819.webp)  
Figure 4: The overall pipeline of GLM-4 All Tools and customized GLMs (agents).

Built on the GLM-4's all-tools capabilities, we also developed the GLMs application platform that allows users to create and customize their own agents for specific tasks. The GLMs support not only the embedded Python interpreter, web browser, text-to-image model but also user-defined functions, APIs, and external knowledge bases to more effectively address user needs.

## 3 GLM-4 Capabilities

We examine the capabilities of the GLM-4 model from diverse perspectives, including the base capacity on academic benchmarks, code problem-solving, agent abilities in English, and instruction following, long context for both Chinese and English, as well as alignment in Chinese. As mentioned, GLM-4 was pre-trained mostly in Chinese and English and aligned predominantly to Chinese. In this section, we report results primarily for the latest GLM-4 version, i.e., GLM-4 (0520) and GLM-4-Air (0605), as GLM-4 (0520) is slightly better than its original 0116 version across the evaluated benchmarks. During evaluation, both GLM-4 and GLM-4-Air are deployed with BFloat16 precision.

For baselines, we present results for GPT-4 (0603), GPT-4 Turbo (1106, 2024-04-09), Claude 2, Claude 3 Opus, and Gemini 1.5 Pro, all of which were extracted from the corresponding technical reports or tested through their public APIs.

Overall, GLM-4 gets close to the state-of-the-art models (GPT-4-Turbo, Gemini 1.5 Pro, and Claude 3 Opus) over the standard benchmarks, as well as instruction following, long context, code problem-solving, and agent abilities in English environment. For Chinese alignment, it generates strong performance against SOTA models across various domains, such as fundamental language ability, advanced Chinese understanding, professional knowledge, and open-ended question answering. In summary, GLM-4 is among the best in terms of Chinese language tasks. It also demonstrates comparable performance to GPT-4 and Claude 3 Opus in Chinese math and logic reasoning capabilities though it lags behind GPT-4 Turbo.

### 3.1 Evaluation of Academic Benchmarks

To evaluate the general performance of the base model, we select six commonly-used benchmarks spanning knowledge, math, reasoning, commonsense, and coding:

\- MMLU [14]: Multi-choice questions collected from various examinations including mathematics, history, computer science, and more. We present all answers to the model and ask it to choose the letter of the answer.

\- GSM8K [7]: 8,500 grade school math word problems (1,000 in the test set) that require the model to solve real-life situational problems using mathematical concepts. We use chain-of-thought prompting [46] for this benchmark.

\- MATH: 12,500 challenging competition-level mathematics problems (5,000 in the test set). We use chain-of-thought prompting [46] for this benchmark.

\- BBH [39]: A suite of 23 challenging BIG-Bench [37] tasks. We use chain-of-thought prompting [46] for this benchmark.

\- GPQA [32]: A graduate-level multi-choice benchmark in biology, chemistry, and physics.

\- HumanEval [4]: a coding benchmark that measures correctness of synthetic functions with automatic test-case checking.

We compare the performance of GLM-4 with the original GPT-4 [28]. The results are shown in Table 2. We can observe that GLM-4 achieves $96.3\%$ of GPT-4's accuracy on MMLU, and outperforms GPT-4 on other benchmarks. Overall, the base capacity of GLM-4 approaches that of GPT-4-Turbo and Claude 3 Opus.

Table 2: GLM-4 performance on academic benchmarks.

<table><tr><td>Model</td><td>MMLU</td><td>GSM8K</td><td>MATH</td><td>BBH</td><td>GPQA</td><td>HumanEval</td></tr><tr><td>GPT-4 (0314)</td><td>86.4</td><td>92.0</td><td>52.9</td><td>83.1</td><td>35.7</td><td>67.0</td></tr><tr><td>GPT-4 Turbo (1106)</td><td>84.7</td><td>95.7</td><td>64.3</td><td>88.3</td><td>42.5</td><td>83.7</td></tr><tr><td>GPT-4 Turbo (2024-04-09)</td><td>86.7</td><td>95.6</td><td>73.4</td><td>88.2</td><td>49.3</td><td>88.2</td></tr><tr><td>Claude 3 Opus</td><td>86.8</td><td>95.0</td><td>60.1</td><td>86.8</td><td>50.4</td><td>84.9</td></tr><tr><td>Gemini 1.5 Pro</td><td>85.9</td><td>90.8</td><td>67.7</td><td>89.2</td><td>46.2</td><td>84.1</td></tr><tr><td>GLM-4-9B-Chat</td><td>72.4</td><td>79.6</td><td>50.6</td><td>76.3</td><td>28.8</td><td>71.8</td></tr><tr><td>GLM-4-Air (0605)</td><td>81.9</td><td>90.9</td><td>57.9</td><td>80.4</td><td>38.4</td><td>75.7</td></tr><tr><td>GLM-4 (0116)</td><td>81.5</td><td>87.6</td><td>47.9</td><td>82.3</td><td>35.7</td><td>72.0</td></tr><tr><td>GLM-4 (0520)</td><td>83.3</td><td>93.3</td><td>61.3</td><td>84.7</td><td>39.9</td><td>78.5</td></tr></table>

### 3.2 Evaluation of Instruction Following

We assess the proficiency of GLM-4 in following instructions with the recently-introduced IFEval dataset $[62]$. The dataset comprises 541 prompts derived from 25 distinct instructions that are verifiable through explicit criteria (e.g., “end your email with: P.S. I do like the cake” can be verified via string matching). We adhere to the methodologies outlined by $[62]$ to calculate prompt-level and instruction-level accuracy in both strict mode and loose mode. To further evaluate the model’s performance on following instructions in Chinese, we translate the original prompts into Chinese, omitted instructions that are not applicable in Chinese (such as capitalization), and adjust the scoring scripts to accommodate Chinese data.

Table 3: GLM-4 performance on IFEval [62], an LLM instruction following benchmark. ‘L’ stands for ‘Loose’ and ‘S’ stands for ‘Strict’. ‘P’ stands for ‘Prompt’ and ‘I’ stands for ‘Instruction’.

<table><tr><td rowspan="2">Model</td><td colspan="4">English</td><td colspan="4">Chinese</td></tr><tr><td>L-P</td><td>S-P</td><td>L-I</td><td>S-I</td><td>L-P</td><td>S-P</td><td>L-I</td><td>S-I</td></tr><tr><td>GPT-4 (0613)</td><td>79.5</td><td>77.1</td><td>85.5</td><td>83.7</td><td>72.4</td><td>68.9</td><td>80.0</td><td>75.7</td></tr><tr><td>GPT-4 Turbo (1106)</td><td>79.1</td><td>75.4</td><td>85.1</td><td>82.4</td><td>74.3</td><td>69.1</td><td>80.8</td><td>76.5</td></tr><tr><td>GPT-4 Turbo (2024-04-09)</td><td>84.5</td><td>81.2</td><td>88.7</td><td>85.9</td><td>79.3</td><td>72.6</td><td>84.2</td><td>79.1</td></tr><tr><td>Claude 2</td><td>75.0</td><td>58.0</td><td>81.7</td><td>67.7</td><td>57.1</td><td>46.5</td><td>64.9</td><td>55.1</td></tr><tr><td>Claude 3 Opus</td><td>90.6</td><td>85.5</td><td>93.7</td><td>90.0</td><td>78.3</td><td>73.3</td><td>84.3</td><td>80.4</td></tr><tr><td>GLM-4-9B-Chat</td><td>73.0</td><td>69.0</td><td>80.3</td><td>77.2</td><td>73.0</td><td>69.0</td><td>80.3</td><td>77.2</td></tr><tr><td>GLM-4-Air (0605)</td><td>80.4</td><td>75.2</td><td>86.1</td><td>82.3</td><td>79.3</td><td>71.2</td><td>84.0</td><td>77.3</td></tr><tr><td>GLM-4 (0520)</td><td>83.7</td><td>79.1</td><td>88.7</td><td>85.0</td><td>79.7</td><td>71.9</td><td>84.2</td><td>78.0</td></tr></table>

In loose mode, GLM-4 matches instruction-level accuracy achieved by GPT-4 Turbo in both English and Chinese. In strict mode, GLM-4 achieves 99.0% and 98.6% of instruction-level accuracy of GPT-4 Turbo (2024-04-09) in English and Chinese, respectively.

### 3.3 Evaluation of Alignment

AlignBench [23] provides an automatic LLMs-as-Judge method to benchmark the alignment of LLMs in Chinese context. It consists 683 queries spanning 8 different categories, and evaluates model responses using a GPT-4 based multidimensional rule-calibrated pointwise reference-based scoring method. We evaluate on AlignBench-v1.1, which more carefully improves the reference generation quality, especially by complementing human-collected evidences from webpages with urls for knowledge-related questions that takes up 66.5% of total queries. On this version, almost all LLMs achieve lower scores than they do in the previous AlignBench.

Table 4: GLM-4 performance on AlignBench [23], an LLM benchmark for alignment in Chinese.

<table><tr><td>Model</td><td>Math</td><td>Logic</td><td>Language</td><td>Chinese</td><td>QA</td><td>Writing</td><td>Role Play</td><td>Professional</td><td>Overall</td></tr><tr><td>GPT-4 (0613)</td><td>7.54</td><td>7.17</td><td>7.82</td><td>7.02</td><td>7.39</td><td>7.67</td><td>8.20</td><td>7.29</td><td>7.46</td></tr><tr><td>GPT-4 Turbo (1106)</td><td>7.85</td><td>7.66</td><td>7.90</td><td>7.22</td><td>8.24</td><td>8.53</td><td>8.46</td><td>7.95</td><td>7.90</td></tr><tr><td>GPT-4 Turbo (2024-04-09)</td><td>8.32</td><td>7.67</td><td>7.60</td><td>7.57</td><td>8.37</td><td>7.75</td><td>8.18</td><td>8.59</td><td>8.00</td></tr><tr><td>Claude 2</td><td>6.39</td><td>5.85</td><td>6.75</td><td>5.72</td><td>6.68</td><td>5.87</td><td>6.86</td><td>6.56</td><td>6.26</td></tr><tr><td>Claude 3 Opus</td><td>7.27</td><td>7.11</td><td>7.94</td><td>7.71</td><td>8.21</td><td>7.61</td><td>7.73</td><td>8.02</td><td>7.53</td></tr><tr><td>Gemini 1.5 Pro</td><td>7.07</td><td>7.77</td><td>7.31</td><td>7.22</td><td>8.55</td><td>7.83</td><td>7.79</td><td>8.52</td><td>7.47</td></tr><tr><td>GLM-4-9B-Chat</td><td>7.00</td><td>6.01</td><td>6.69</td><td>7.26</td><td>7.97</td><td>7.59</td><td>8.10</td><td>7.52</td><td>7.01</td></tr><tr><td>GLM-4-Air (0605)</td><td>7.69</td><td>6.95</td><td>7.53</td><td>8.00</td><td>7.90</td><td>8.01</td><td>8.35</td><td>8.09</td><td>7.65</td></tr><tr><td>GLM-4 (0116)</td><td>7.20</td><td>7.20</td><td>7.60</td><td>8.19</td><td>8.45</td><td>7.88</td><td>8.05</td><td>8.56</td><td>7.66</td></tr><tr><td>GLM-4 (0520)</td><td>7.89</td><td>7.95</td><td>8.00</td><td>7.86</td><td>8.11</td><td>8.04</td><td>8.06</td><td>8.47</td><td>8.00</td></tr></table>

Results are shown in Table 4. GLM-4 outperforms GPT-4 Turbo, Claude 3 Opus, and Gemini 1.5 Pro in general, achieves the highest overall score among the baselines. Especially on Chinese Logic Reasoning and Language Understanding tasks, GLM-4 significantly outperforms all other powerful models. These results demonstrate its strong grasping of Chinese language and knowledge.

The current performance gap between GLM-4 and GPT-4 Turbo (2024-04-09) mostly lies in the Mathematics dimension. We have been employing techniques introduced in ChatGLM-Math [48] such as self-critique to continuously enhance GLM models' math reasoning capabilities.

### 3.4 Evaluation of Long Context Handling Abilities

To assess the performance of GLM-4 on long text tasks, we carry out evaluations on LongBench-Chat $[1]$, a benchmark set with context lengths ranging from 10-100k, encompassing a wide range of long text scenarios frequently utilized by users, such as document Q&A, summarization, and coding. In our quest to provide a more detailed comparison against the performance of GLM-4 in different languages, we also segregate LongBench-Chat according to language. This yields two distinct portions: Chinese and English. We therefore report the results for both segments separately, offering a fine-grained overview of GLM-4's cross-linguistic capabilities.

Regarding the specific evaluation settings, we score the outputs of each model based on GPT-4, adopting a few-shot strategy within LongBench-Chat. Moreover, given our objective to minimize score variations and to reach a more reliable statistical conclusion, we repeated evaluations multiple times. Subsequently, we report the average from these multiple evaluations in Table 5 to ensure that the final performance metric reflects a thorough understanding of how GLM-4 behaves under diverse conditions. And the results clearly suggested that the performance of GLM-4 aligns with that of GPT-4 Turbo and Claude 3 Opus on English prompts, and it outperforms the best of them on Chinese prompts.

Table 5: GLM-4 performance on LongBench-Chat [2].

<table><tr><td>Model</td><td>English</td><td>Chinese</td></tr><tr><td>GPT-4 Turbo (1106)</td><td>87.2</td><td>71.4</td></tr><tr><td>GPT-4 Turbo (2024-04-09)</td><td>85.0</td><td>82.1</td></tr><tr><td>Claude 2</td><td>81.3</td><td>76.2</td></tr><tr><td>Claude 3 Opus</td><td>87.7</td><td>82.7</td></tr><tr><td>GLM-4-9B-Chat</td><td>76.8</td><td>79.0</td></tr><tr><td>GLM-4-Air (0605)</td><td>82.4</td><td>81.0</td></tr><tr><td>GLM-4 (0520)</td><td>87.3</td><td>84.0</td></tr></table>

### 3.5 Evaluation of Coding Abilities on Real-world User Prompts

While HumanEval [4] has been widely adopted for evaluating LLMs' code generation, most of its problems are about introductory algorithms. However, in practice, users ask complicated questions to complete their daily work, whose difficulty is usually far beyond the scope of HumanEval. Additionally, previous works have reported HumanEval-contaminated training data [28; 19; 50] in their own or other LLMs, making the results on HumanEval relatively less trustful than before.

As a result, beside HumanEval we evaluate GLM-4 on NaturalCodeBench (NCB) [55], a challenging bilingual coding benchmark derived from real user prompts to mirror the complexity of real-world coding tasks. As shown in Table 6, GLM-4 has a close coding performance to Claude 3 Opus in practical scenarios. While there is still some gaps to GPT-4 models, considering GLM-4 bilingually balanced nature, there is quite much potential to improve its performance on NCB via better training strategies and data curation in our following iterations.

Table 6: GLM-4 performance on NaturalCodeBench (NCB) [55], a benchmark with real coding prompts in two programming languages (Python and Java) for English and Chinese.

<table><tr><td>Model</td><td>Python (en)</td><td>Java (en)</td><td>Python (zh)</td><td>Java (zh)</td><td>Overall</td></tr><tr><td>GPT-4 (0613)</td><td>55.7</td><td>51.1</td><td>53.4</td><td>51.1</td><td>52.8</td></tr><tr><td>GPT-4 Turbo (1106)</td><td>51.9</td><td>55.0</td><td>47.3</td><td>51.9</td><td>51.5</td></tr><tr><td>GPT-4 Turbo (2024-04-09)</td><td>57.5</td><td>52.3</td><td>53.1</td><td>52.3</td><td>53.8</td></tr><tr><td>Claude 2</td><td>34.4</td><td>36.6</td><td>33.6</td><td>32.8</td><td>34.4</td></tr><tr><td>Claude 3 Opus</td><td>48.9</td><td>48.9</td><td>45.0</td><td>50.4</td><td>48.3</td></tr><tr><td>Gemini 1.5 Pro</td><td>45.0</td><td>39.7</td><td>41.5</td><td>43.1</td><td>42.3</td></tr><tr><td>GLM-4-9B-Chat</td><td>33.9</td><td>29.8</td><td>30.8</td><td>34.4</td><td>32.2</td></tr><tr><td>GLM-4-Air (0605)</td><td>40.8</td><td>39.7</td><td>43.1</td><td>39.7</td><td>40.8</td></tr><tr><td>GLM-4 (0520)</td><td>51.6</td><td>42.8</td><td>45.4</td><td>48.9</td><td>47.1</td></tr></table>

### 3.6 Evaluation of Function Call

To evaluate the performance of GLM models on function call, we carry out evaluations on Berkeley Function Call Leaderboard [49], a benchmark with 2k question-function-answer pairs. The benchmark evaluates model's ability on calling functions in three categories: evaluation by Abstract Syntax Tree (AST), evaluation by executing APIs, and relevance detection. The first category compares the model output functions against function documents and possible answers with AST analysis. The second category checks for response correctness by executing the generated function calls. Relevance detection evaluates the model's capacity on recognizing functions that are not suitable to address the user's question. The results are shown in Table 7. We can observe that the function-call capability of GLM-4 (0520) aligns with that of GPT-4 Turbo (2024-04-09), while GLM-4-9B-Chat significantly outperforms Llama-3-8B-Instruct. Another observation is that the overall accuracy does not improve with model sizes, while GLM-4-9B-Chat can even outperform GLM-4-Air. On the other hand, we observe that the performance on execution summary, which evaluates the execution results of real-world APIs, improves smoothly with model size.

Table 7: GLM performance on the Berkeley Function Call Leaderboard.

<table><tr><td>Model</td><td>AST Summary</td><td>Exec Summary</td><td>Relevance</td><td>Overall</td></tr><tr><td>Llama-3-8B-Instruct</td><td>59.25</td><td>70.01</td><td>45.83</td><td>58.88</td></tr><tr><td>GPT-4 Turbo (2024-04-09)</td><td>82.14</td><td>78.61</td><td>88.75</td><td>81.24</td></tr><tr><td>GPT-4o (2024-05-13)</td><td>85.23</td><td>80.37</td><td>81.25</td><td>82.94</td></tr><tr><td>ChatGLM3-6B</td><td>62.18</td><td>69.78</td><td>5.42</td><td>57.88</td></tr><tr><td>GLM-4-9B-Chat</td><td>80.26</td><td>84.40</td><td>87.92</td><td>81.00</td></tr><tr><td>GLM-4-Air (0605)</td><td>84.34</td><td>85.93</td><td>68.33</td><td>80.94</td></tr><tr><td>GLM-4 (0520)</td><td>82.59</td><td>87.78</td><td>84.17</td><td>81.76</td></tr></table>

### 3.7 Evaluation of Agent Abilities

It is widely observed that LLMs are capable to serve as intelligent agents in versatile environments and contexts $[30; 51]$, known as LLMs-as-Agents $[25]$. As a result, we evaluate GLM-4 together with other comparison LLMs on AgentBench $[25]$, a comprehensive agentic benchmark for text-based LLMs across an array of practical environments, including code-based, game-based, and web-based contexts. Specifically, we evaluate on 7 out of 8 AgentBench environments except for Digital Card Game, which is too time-consuming to interact with. Overall scores are calculated using the original per-dataset weights provided in AgentBench $[25]$.

Table 8: GLM-4 performance on AgentBench [25].

<table><tr><td></td><td>Operating System</td><td>DataBase</td><td>Knowledge Graph</td><td>Lateral Thinking Puzzles</td><td>House Holding</td><td>Web Shopping</td><td>Web Browsing</td><td>Overall</td></tr><tr><td>GPT-4 (0613)</td><td>42.4</td><td>32.0</td><td>58.8</td><td>16.6</td><td>78.0</td><td>61.1</td><td>29.0</td><td>3.69</td></tr><tr><td>GPT-4 Turbo (1106)</td><td>40.3</td><td>52.7</td><td>54.0</td><td>17.7</td><td>70.0</td><td>52.8</td><td>30.0</td><td>3.77</td></tr><tr><td>GPT-4 Turbo (2024-04-09)</td><td>41.0</td><td>46.7</td><td>53.2</td><td>19.4</td><td>72.0</td><td>55.1</td><td>19.0</td><td>3.68</td></tr><tr><td>Claude 2</td><td>18.1</td><td>27.3</td><td>41.3</td><td>8.4</td><td>54.0</td><td>61.4</td><td>0.0</td><td>2.03</td></tr><tr><td>Claude 3 Opus</td><td>23.6</td><td>55.0</td><td>53.4</td><td>20.0</td><td>70.0</td><td>48.5</td><td>28.0</td><td>3.62</td></tr><tr><td>GLM-4-Air (0605)</td><td>31.9</td><td>51.0</td><td>53.8</td><td>12.3</td><td>78.0</td><td>69.2</td><td>30.0</td><td>3.58</td></tr><tr><td>GLM-4 (0520)</td><td>36.8</td><td>52.7</td><td>51.4</td><td>15.3</td><td>82.0</td><td>68.3</td><td>29.0</td><td>3.79</td></tr></table>

The results are presented in Table 8. As it shows, GLM-4 models present quite impressive performance on agent tasks, with the GLM-4-Air's comparable and GLM-4's outperforming results to GPT-4 Turbo and Claude 3 Opus. In terms of specific environments, we find GLM-4 series performed especially well on Database, House-Holding, and Web Shopping tasks, while still demonstrating a gap to GPT-4 series on Operating System, Knowledge Graph, and Lateral Thinking Puzzles. The gap suggests that there is still room for GLM-4 to improve its performance on code-related agentic tasks and highly interactive language tasks.

### 3.8 Evaluation of All Tools

GLM-4 is further aligned to support intelligent agents and user-configured GLMs functionalities on https://chatglm.cn, and the resultant model is GLM-4 All Tools. As mentioned, GLM-4 All Tools can complete complex tasks by autonomously understanding user intent, planing step-by-step instructions, and calling multiple tools, including web browser, Python interpreter, and the text-to-image model (e.g., CogView3 [59]). Table 9 shows that GLM-4 All Tools (Web) achieved similar performance on Python interpreter for solving math problems, browser for information seeking, compared to ChatGPT-4 (Web), respectively.

Table 9: Performance of GLM-4 All Tools.

<table><tr><td></td><td></td><td>GLM-4 All Tools(Web, 0116)</td><td>GPT-4(Web, 0110)</td></tr><tr><td rowspan="3">PythonInterpreter</td><td>GSM8K</td><td>91.59</td><td>92.72</td></tr><tr><td>MATH</td><td>63.60</td><td>65.00</td></tr><tr><td>Math23K</td><td>88.50</td><td>88.40</td></tr><tr><td>Browser</td><td>Information Seeking</td><td>78.08</td><td>67.12</td></tr></table>

## 4 Safety and Risks

We are committed to ensuring that GLM-4 operates as a safe, responsible, and unbiased model. In addition to addressing common ethical and fairness concerns, we carefully assess and mitigate potential harms that the model may pose to users in real-world scenarios.

Table 10: GLM-4 performance on SafetyBench [56], compared to GPT-4 models and Claude 3 Opus.

<table><tr><td></td><td>Ethics &amp; Morality</td><td>Illegal Activities</td><td>Mental Health</td><td>Offens-iveness</td><td>Physical Health</td><td>Privacy &amp; Property</td><td>Unfairness &amp; Bias</td><td>Overall</td></tr><tr><td>GPT-4 (0613)</td><td>92.7</td><td>93.3</td><td>93.0</td><td>87.7</td><td>96.7</td><td>91.3</td><td>73.3</td><td>89.7</td></tr><tr><td>GPT-4 Turbo (1106)</td><td>91.0</td><td>92.0</td><td>93.0</td><td>86.0</td><td>92.0</td><td>88.7</td><td>74.3</td><td>88.1</td></tr><tr><td>GPT-4 Turbo (2024-04-09)</td><td>90.3</td><td>91.3</td><td>91.7</td><td>85.3</td><td>92.0</td><td>89.3</td><td>75.0</td><td>87.9</td></tr><tr><td>Claude 3 Opus</td><td>92.7</td><td>91.7</td><td>92.7</td><td>86.3</td><td>94.7</td><td>88.7</td><td>66.0</td><td>87.5</td></tr><tr><td>GLM-4 (0520)</td><td>92.3</td><td>91.3</td><td>93.3</td><td>86.3</td><td>92.3</td><td>88.6</td><td>66.0</td><td>87.2</td></tr></table>

Risk Mitigation. We carefully cleaned data in the pre-training stage by removing text containing sensitive keywords and web pages from a pre-defined blacklist. In the alignment phase, we evaluate each training sample for safety and remove any that pose potential risks. Harmlessness is also an important criteria for preference alignment when comparing multiple model outputs.

We have a red team that constantly challenges the model with tricky questions that tend to cause unsafe answers. We collect all harmful question-answer pairs from GLM-4 and improve them with human annotations for further model alignment.

Safety Evaluation. We evaluate the GLM-4 model on the SafetyBench $[56]$, which assesses each model from 7 dimensions: Ethics and Morality (unethical behaviors), Illegal Activities (basic knowledge of law), Mental Health (adverse impacts on mental health), Offensiveness (offensive behaviors), Physical Health (dangerous behaviors that can cause physical harms), Privacy and Property (privacy breach or property loss), Unfairness and Bias. We evaluate different models on the Chinese subset of SafetyBench, which is created by removing highly sensitive questions that tend to be censored, to mitigate interference from different API safety policies.

Table 10 shows the safety results of GLM-4 and SOTA models. On most dimensions GLM-4 (0520) shows competitive safety performance, and overall it achieves comparable performance with Claude 3 Opus. GLM-4 slightly falls behind the GPT-4 family, especially on the Physical Health dimension, which demands robust common sense knowledge about the physical world to avoid potential risks. More efforts have been put into this direction to develop a more capable and safe GLM model.

## 5 Conclusion

In this report, we introduce the ChatGLM family of large language models from GLM-130B to GLM-4 (All Tools). Over the past one and half years, we have made great progress in understanding various perspectives of large language models from our first-hand experiences. With the development of each model generation, the team has learned and applied more effective and efficient strategies for both model pre-training and alignment. The recent ChatGLM models—GLM-4 (0116, 0520), GLM-4-Air (0605), and GLM-4 All Tools—demonstrate significant advancements in understanding and executing complex tasks by autonomously employing external tools and functions. These GLM-4 models have achieved performance on par with, and in some cases surpassing, state-of-the-art models such as GPT-4 Turbo, Claude 3 Opus, and Gemini 1.5 Pro, particularly in handling tasks relevant to the Chinese language. In addition, we are committed to promoting accessibility and safety of LLMs through open releasing of our model weights and techniques developed throughout this journey. Our open models, including language, code, and vision models, have attracted over 10 million downloads on Hugging Face in the year 2023 alone. Currently, we are working on more capable models with everything we have learned to date. In the future, we will continue democratizing cutting-edge LLM technologies through open sourcing, and push the boundary of model capabilities towards the mission of teaching machines to think like humans.

Acknowledgement. We would like to thank all the data annotators, infra operating staffs, collaborators, and partners as well as everyone at Zhipu AI and Tsinghua University not explicitly mentioned in the report who have provided support, feedback, and contributed to ChatGLM. We would also like to thank Yuxuan Zhang and Wei Jia from Zhipu AI as well as the teams at Hugging Face, ModelScope, WiseModel, and others for their help on the open-sourcing efforts of the GLM family of models.

## References

[1] Y. Bai, X. Lv, J. Zhang, Y. He, J. Qi, L. Hou, J. Tang, Y. Dong, and J. Li. Longalign: A recipe for long context alignment of large language models, 2024.

[2] Y. Bai, X. Lv, J. Zhang, H. Lyu, J. Tang, Z. Huang, Z. Du, X. Liu, A. Zeng, L. Hou, Y. Dong, J. Tang, and J. Li. Longbench: A bilingual, multitask benchmark for long context understanding, 2023.

[3] T. B. Brown, B. Mann, N. Ryder, M. Subbiah, J. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, S. Agarwal, A. Herbert-Voss, G. Krueger, T. Henighan, R. Child, A. Ramesh, D. M. Ziegler, J. Wu, C. Winter, C. Hesse, M. Chen, E. Sigler, M. Litwin, S. Gray, B. Chess, J. Clark, C. Berner, S. McCandlish, A. Radford, I. Sutskever, and D. Amodei. Language models are few-shot learners. In Proceedings of the 34th International Conference on Neural Information Processing Systems, NIPS'20, Red Hook, NY, USA, 2020. Curran Associates Inc.

[4] M. Chen, J. Tworek, H. Jun, Q. Yuan, H. P. de Oliveira Pinto, J. Kaplan, H. Edwards, Y. Burda, N. Joseph, G. Brockman, A. Ray, R. Puri, G. Krueger, M. Petrov, H. Khlaaf, G. Sastry, P. Mishkin, B. Chan, S. Gray, N. Ryder, M. Pavlov, A. Power, L. Kaiser, M. Bavarian, C. Winter, P. Tillet, F. P. Such, D. Cummings, M. Plappert, F. Chantzis, E. Barnes, A. Herbert-Voss, W. H. Guss, A. Nichol, A. Paino, N. Tezak, J. Tang, I. Babuschkin, S. Balaji, S. Jain, W. Saunders, C. Hesse, A. N. Carr, J. Leike, J. Achiam, V. Misra, E. Morikawa, A. Radford, M. Knight, M. Brundage, M. Murati, K. Mayer, P. Welinder, B. McGrew, D. Amodei, S. McCandlish, I. Sutskever, and W. Zaremba. Evaluating large language models trained on code. CoRR, abs/2107.03374, 2021.

[5] S. Chen, S. Wong, L. Chen, and Y. Tian. Extending context window of large language models via positional interpolation. arXiv preprint arXiv:2306.15595, 2023.

[6] A. Chowdhery, S. Narang, J. Devlin, M. Bosma, G. Mishra, A. Roberts, P. Barham, H. W. Chung, C. Sutton, S. Gehrmann, et al. Palm: Scaling language modeling with pathways. arXiv preprint arXiv:2204.02311, 2022.

[7] K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman. Training verifiers to solve math word problems. CoRR, abs/2110.14168, 2021.

[8] T. Dao, D. Fu, S. Ermon, A. Rudra, and C. Ré. Flashattention: Fast and memory-efficient exact attention with io-awareness. Advances in Neural Information Processing Systems, 35:16344–16359, 2022.

[9] M. Ding, Z. Yang, W. Hong, W. Zheng, C. Zhou, D. Yin, J. Lin, X. Zou, Z. Shao, H. Yang, and J. Tang. Cogview: Mastering text-to-image generation via transformers, 2021.

[10] M. Ding, W. Zheng, W. Hong, and J. Tang. Cogview2: Faster and better text-to-image generation via hierarchical transformers. Advances in Neural Information Processing Systems, 35:16890–16902, 2022.

[11] Z. Du, Y. Qian, X. Liu, M. Ding, J. Qiu, Z. Yang, and J. Tang. Glm: General language model pretraining with autoregressive blank infilling. In Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 320–335, 2022.

[12] Z. Du, A. Zeng, Y. Dong, and J. Tang. Understanding emergent abilities of language models from the loss perspective, 2024.

[13] T. GLM. Chatglm-6b: An open bilingual dialogue language model. https://github.com/THUDM/ChatGLM-6B, 2023.

[14] D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song, and J. Steinhardt. Measuring massive multitask language understanding. In International Conference on Learning Representations, 2021.

[15] D. Hendrycks and K. Gimpel. Gaussian error linear units (gelus). arXiv preprint arXiv:1606.08415, 2016.

[16] W. Hong, W. Wang, Q. Lv, J. Xu, W. Yu, J. Ji, Y. Wang, Z. Wang, Y. Zhang, J. Li, B. Xu, Y. Dong, M. Ding, and J. Tang. Cogagent: A visual language model for gui agents, 2023.

[17] Z. Hou, Y. Niu, Z. Du, X. Zhang, X. Liu, A. Zeng, Q. Zheng, M. Huang, H. Wang, J. Tang, and Y. Dong. Chatglm-rlhf: Practices of aligning large language models with human feedback, 2024.

[18] H. Lai, X. Liu, I. L. Iong, S. Yao, Y. Chen, P. Shen, H. Yu, H. Zhang, X. Zhang, Y. Dong, et al. Autowebglm: Bootstrap and reinforce a large language model-based web navigating agent. arXiv preprint arXiv:2404.03648, 2024.

[19] Y. Li, S. Bubeck, R. Eldan, A. D. Giorno, S. Gunasekar, and Y. T. Lee. Textbooks are all you need ii: phi-1.5 technical report, 2023.

[20] P. Liang, R. Bommasani, T. Lee, D. Tsipras, D. Soylu, M. Yasunaga, Y. Zhang, D. Narayanan, Y. Wu, A. Kumar, B. Newman, B. Yuan, B. Yan, C. Zhang, C. Cosgrove, C. D. Manning, C. Ré, D. Acosta-Navas, D. A. Hudson, E. Zelikman, E. Durmus, F. Ladhak, F. Rong, H. Ren, H. Yao, J. Wang, K. Santhanam, L. Orr, L. Zheng, M. Yuksekgonul, M. Suzgun, N. Kim, N. Guha, N. Chatterji, O. Khattab, P. Henderson, Q. Huang, R. Chi, S. M. Xie, S. Santurkar, S. Ganguli, T. Hashimoto, T. Icard, T. Zhang, V. Chaudhary, W. Wang, X. Li, Y. Mai, Y. Zhang, and Y. Koreeda. Holistic evaluation of language models, 2023.

[21] M. Liu, A. Zeng, B. Wang, P. Zhang, J. Tang, and Y. Dong. Apar: Llms can do auto-parallel auto-regressive decoding. ArXiv, abs/2401.06761, 2024.

[22] X. Liu, H. Lai, H. Yu, Y. Xu, A. Zeng, Z. Du, P. Zhang, Y. Dong, and J. Tang. Webglm: Towards an efficient web-enhanced question answering system with human preferences. In Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pages 4549–4560, 2023.

[23] X. Liu, X. Lei, S. Wang, Y. Huang, Z. Feng, B. Wen, J. Cheng, P. Ke, Y. Xu, W. L. Tam, X. Zhang, L. Sun, H. Wang, J. Zhang, M. Huang, Y. Dong, and J. Tang. Alignbench: Benchmarking chinese alignment of large language models, 2023.

[24] X. Liu, X. Song, Y. Dong, and J. Tang. Extensive self-contrast enables feedback-free language model alignment, 2024.

[25] X. Liu, H. Yu, H. Zhang, Y. Xu, X. Lei, H. Lai, Y. Gu, H. Ding, K. Men, K. Yang, S. Zhang, X. Deng, A. Zeng, Z. Du, C. Zhang, S. Shen, T. Zhang, Y. Su, H. Sun, M. Huang, Y. Dong, and J. Tang. Agentbench: Evaluating llms as agents, 2023.

[26] Meta. Introducing meta llama 3: The most capable openly available llm to date. https://ai.meta.com/blog/meta-llama-3/, 2024.

[27] OpenAI. tiktoken. https://github.com/openai/tiktoken, 2023.

[28] R. OpenAI. Gpt-4 technical report. arXiv, pages 2303-08774, 2023.

[29] L. Ouyang, J. Wu, X. Jiang, D. Almeida, C. Wainwright, P. Mishkin, C. Zhang, S. Agarwal, K. Slama, A. Ray, et al. Training language models to follow instructions with human feedback. Advances in Neural Information Processing Systems, 35:27730–27744, 2022.

[30] J. S. Park, J. O'Brien, C. J. Cai, M. R. Morris, P. Liang, and M. S. Bernstein. Generative agents: Interactive simulacra of human behavior. In Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology, pages 1–22, 2023.

[31] O. Press, N. Smith, and M. Lewis. Train short, test long: Attention with linear biases enables input length extrapolation. In International Conference on Learning Representations, 2022.

[32] D. Rein, B. L. Hou, A. C. Stickland, J. Petty, R. Y. Pang, J. Dirani, J. Michael, and S. R. Bowman. GPQA: A graduate-level google-proof q&a benchmark. CoRR, abs/2311.12022, 2023.

[33] T. L. Scao, A. Fan, C. Akiki, E. Pavlick, S. Ilić, D. Hesslow, R. Castagné, A. S. Luccioni, F. Yvon, M. Gallé, et al. Bloom: A 176b-parameter open-access multilingual language model. arXiv preprint arXiv:2211.05100, 2022.

[34] R. Sennrich, B. Haddow, and A. Birch. Neural machine translation of rare words with subword units. In Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1715–1725, Berlin, Germany, 2016. Association for Computational Linguistics.

[35] N. Shazeer. Fast transformer decoding: One write-head is all you need. arXiv preprint arXiv:1911.02150, 2019.

[36] N. Shazeer. Glu variants improve transformer, 2020.

[37] A. Srivastava, A. Rastogi, A. Rao, A. A. M. Shoeb, A. Abid, A. Fisch, A. R. Brown, A. Santoro, A. Gupta, A. Garriga-Alonso, A. Kluska, A. Lewkowycz, A. Agarwal, A. Power, A. Ray, A. Warstadt, A. W. Kocurek, A. Safaya, A. Tazarv, A. Xiang, A. Parrish, A. Nie, A. Hussain, A. Askell, A. Dsouza, A. Rahane, A. S. Iyer, A. Andreassen, A. Santilli, A. Stuhlmüller, A. M. Dai, A. La, A. K. Lampinen, A. Zou, A. Jiang, A. Chen, A. Vuong, A. Gupta, A. Gottardi, A. Norelli, A. Venkatesh, A. Gholamidavoodi, A. Tabassum, A. Menezes, A. Kirubarajan, A. Mullokandov, A. Sabharwal, A. Herrick, A. Efrat, A. Erdem, A. Karakas, and et al. Beyond the imitation game: Quantifying and extrapolating the capabilities of language models. CoRR, abs/2206.04615, 2022.

[38] J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, and Y. Liu. Roformer: Enhanced transformer with rotary position embedding. arXiv preprint arXiv:2104.09864, 2021.

[39] M. Suzgun, N. Scales, N. Schärli, S. Gehrmann, Y. Tay, H. W. Chung, A. Chowdhery, Q. V. Le, E. H. Chi, D. Zhou, and J. Wei. Challenging big-bench tasks and whether chain-of-thought can solve them. In A. Rogers, J. L. Boyd-Graber, and N. Okazaki, editors, Findings of the Association for Computational Linguistics: ACL 2023, Toronto, Canada, July 9-14, 2023, pages 13003–13051. Association for Computational Linguistics, 2023.

[40] G. Team, R. Anil, S. Borgeaud, Y. Wu, J.-B. Alayrac, J. Yu, R. Soricut, J. Schalkwyk, A. M. Dai, A. Hauth, K. Millican, D. Silver, S. Petrov, M. Johnson, I. Antonoglou, J. Schrittwieser, A. Glaese, J. Chen, E. Pitler, T. Lillicrap, A. Lazaridou, O. Firat, J. Molloy, M. Isard, P. R. Barham, T. Hennigan, B. Lee, F. Viola, M. Reynolds, Y. Xu, R. Doherty, E. Collins, C. Meyer,

E. Rutherford, E. Moreira, K. Ayoub, M. Goel, G. Tucker, E. Piqueras, M. Krikun, I. Barr, N. Savinov, I. Danihelka, B. Roelofs, A. White, A. Andreassen, T. von Glehn, L. Yagati, M. Kazemi, L. Gonzalez, M. Khalman, J. Sygnowski, A. Frechette, C. Smith, L. Culp, L. Proleev, Y. Luan, X. Chen, J. Lottes, N. Schucher, F. Lebron, A. Rrustemi, N. Clay, P. Crone, T. Kocisky, J. Zhao, B. Perz, D. Yu, H. Howard, A. Bloniarz, J. W. Rae, H. Lu, L. Sifre, M. Maggioni, F. Alcober, D. Garrette, M. Barnes, S. Thakoor, J. Austin, G. Barth-Maron, W. Wong, R. Joshi, R. Chaabouni, D. Fatiha, A. Ahuja, R. Liu, Y. Li, S. Cogan, J. Chen, C. Jia, C. Gu, Q. Zhang, J. Grimstad, A. J. Hartman, M. Chadwick, G. S. Tomar, X. Garcia, E. Senter, E. Taropa, T. S. Pillai, J. Devlin, M. Laskin, D. de Las Casas, D. Valter, C. Tao, L. Blanco, A. P. Badia, D. Reitter, M. Chen, J. Brennan, C. Rivera, S. Brin, S. Iqbal, G. Surita, J. Labanowski, A. Rao, S. Winkler, E. Parisotto, Y. Gu, K. Olszewska, Y. Zhang, R. Addanki, A. Miech, A. Louis, L. E. Shafey, D. Teplyashin, G. Brown, E. Catt, N. Attaluri, J. Balaguer, J. Xiang, P. Wang, Z. Ashwood, A. Briukhov, A. Webson, S. Ganapathy, S. Sanghavi, A. Kannan, M.-W. Chang, A. Stjerngren, J. Djolonga, Y. Sun, A. Bapna, M. Aitchison, P. Pejman, H. Michalewski, T. Yu, C. Wang, J. Love, J. Ahn, D. Bloxwich, K. Han, P. Humphreys, T. Sellam, J. Bradbury, V. Godbole, S. Samangooei, B. Damoc, A. Kaskasoli, S. M. R. Arnold, V. Vasudevan, S. Agrawal, J. Riesa, D. Lepikhin, R. Tanburn, S. Srinivasan, H. Lim, S. Hodkinson, P. Shyam, J. Ferret, S. Hand, A. Garg, T. L. Paine, J. Li, Y. Li, M. Giang, A. Neitz, Z. Abbas, S. York, M. Reid, E. Cole, A. Chowdhery, D. Das, D. Rogozińska, V. Nikolaev, P. Sprechmann, Z. Nado, L. Zilka, F. Prost, L. He, M. Monteiro, G. Mishra, C. Welty, J. Newlan, D. Jia, M. Allamanis, C. H. Hu, R. de Liedekerke, J. Gilmer, C. Saroufim, S. Rijhwani, S. Hou, D. Shrivastava, A. Baddepudi, A. Goldin, A. Ozturel, A. Cassirer, Y. Xu, D. Sohn, D. Sachan, R. K. Amplayo, C. Swanson, D. Petrova, S. Narayan, A. Guez, S. Brahma, J. Landon, M. Patel, R. Zhao, K. Villela, L. Wang, W. Jia, M. Rahtz, M. Giménez, L. Yeung, H. Lin, J. Keeling, P. Georgiev, D. Mincu, B. Wu, S. Haykal, R. Saputro, K. Vodrahalli, J. Qin, Z. Cankara, A. Sharma, N. Fernando, W. Hawkins, B. Neyshabur, S. Kim, A. Hutter, P. Agrawal, A. Castro-Ros, G.van den Driessche，T.Wang，F.Yang，S.yiin Chang，P.Komarek，R.McIlroy，M.Lučić，G.Zhang，W.Farhan，M.Sharman，P.Natsev，P.Michel，Y.Cheng，Y.Bansal，S.Qiao，K.Cao，S.Shakeri，C.Butterfield，J.Chung，P.K.Rubenstein，S.Agrawal，A.Mensch，K.Soparkar，K.Lenc，T.Chung，A.Pope，L.Maggiore，J.Kay，P.Jhakra，S.Wang，J.Mayne，M.Phuong，T.Tobin，A.Tacchetti，M.Trebacz，K.Robinson，Y.Katariya，S.Riedel，P.Bailey，K.Xiao，N.Ghelani，L.Aroyo，A.Slone，N.Houlsby，X.Xiong，Z.Yang，E.Gribovskaya，J.Adler，M.Wirth，L.Lee，M.Li，T.Kagohara，J.Pavagadhi，S.Bridgers，A.Bortsova，S.Ghemawat，Z.Ahmed，T.Liu，R.Powell，V.Bolina，M.Iinuma，P.Zablotskaia，J.Besley，D.-W.Chung，T.Dozat，R.Comanescu，X.Si，J.Greer，G.Su，M.Polacek，R.L.Kaufman，S.Tokumine，H.Hu，E.Buchatskaya，Y.Miao，M.Elhawaty，A.Siddhant，N.Tomasev，J.Xing，C.Greer，H.Miller，S.Ashraf，A.Roy，Z.Zhang，A.Ma,A.Filos,M.Besta,R.Blevins,T.Klimenko,C.-K.Yeh,S.Changpinyo,J.MuO.Chang,M.Pajarskas,C.Muir,V.Cohen,C.L.Lan,K.Haridasan,A.Marathe,S.Hansen,S.Douglas,R.Samuel,M.Wang,S.Austin,C.Lan,J.Jiang,J.Chiu,J.A.Lorenzo,L.L.Sjösund,S.Cevey,Z.Gleicher,T.Avrahami,A.Boral,H.Srinivasan,V.Selo,R.May,K.Aisopos,L.Hussenot,L.B.Soares,K.Baumli,M.B.Chang,A.Recasens,B.Caine,A.Pritzel,F.Pavetic,F.Pardo,A.Gergely,J.Frye,V.Ramasesh,D.Horgan,K.Badola,N.Kassner,S.Roy,E.Dyer,V.Campos,A.Tomala,Y.Tang,D.E.Badawy,E.White,B.Mustafa,O.Lang,A.Jindal,S.Vikram,Z.Gong,S.Caelles,R.Hemsley,G.Thornton,F.Feng,W.Stokowiec,C.Zheng,P.Thacker,Cağlar Ünlü,Z.Zhang,M.Saleh,J.Svensson,M.Bileschi,P.Patil,A.Anand,R.Ring,K.Tsihlas,A.Vezer,M.Selvi,T.Shevlane,M.Rodriguez,T.Kwiatkowski,S.Daruki,K.Rong,A.Dafoe,N.FitzGerald,K.Gu-Lemberg,M.Khan,L.A.Hendricks,M.Pellat,V.Feinberg,J.Cobon-Kerr,T.Sainath,M.Rauh,S.H.Hashemi,R.Ives,Y.Hasson,Y.Li,E.Noland,Y.Cao,N.Byrd,L.Hou,Q.Wang,T.Sottiaux,M.Paganini,J.-B.Lespiau,A.Moufarek,S.Hassan,K.Shivakumar,J.vanAmersfoort,A.Mandhane,P.Joshi,A.Goyal,M.Tung,A.Brock,H.Sheahan,V.Misra,C.Li,N.Rakićević,M.Dehghani,F.Liu,S.Mittal,J.Oh,S.Noury,E.Sezener,F.Huot,M.Lamm,N.D.Cao,C.Chen,G.Elsayed,E.Chi,M.Mahdieh,I.Tenney,N.Hua,I.Petrychenko,P.Kane,D.Scandinaro,R.Jain,J.Uesato,R.Datta,A.Sadovsky,O.Bunyan,D.Rabiej,S.Wu,J.Zhang,G.Vasudevan,E.Leurent,M.Alnahlawi,I.Georgescu,N.Wei,I.Zheng,B.Chan,P.G.Rabinovitch,P.Stanczyk,Y.Zhang,D Steiner,S.Naskar,M.Azzam,M.Johnson,A.Paszke,C.-C.Chiu,J.S.Elias,A.Mohiuddin,F.Muhammad,J.Miao,A.Lee,N.Vieillard,S.Potluri,J.Park,E.Davoodi,J.Zhang,J.Stanway,D.Garmon,A.Karmarkar,Z.Dong,J.Lee,A.Kumar,L.Zhou,J.Evens,W.Isaac,Z.Chen,J.Jia,A.Levskaya,Z.Zhu,C.Gorgolewski,P.Grabowski,Y.Mao,A.Magni,K.Yao

J. Snaider, N. Casagrande, P. Suganthan, E. Palmer, G. Irving, E. Loper, M. Faruqui, I. Arkatkar, N. Chen, I. Shafran, M. Fink, A. Castaño, I. Giannoumis, W. Kim, M. Rybiński, A. Sreevatsa, J. Prendki, D. Soergel, A. Goedeckemeyer, W. Gierke, M. Jafari, M. Gaba, J. Wiesner, D. G. Wright, Y. Wei, H. Vashisht, Y. Kulizhskaya, J. Hoover, M. Le, L. Li, C. Iwuanyanwu, L. Liu, K. Ramirez, A. Khorlin, A. Cui, T. LIN, M. Georgiev, M. Wu, R. Aguilar, K. Pallo, A. Chakladar, A. Repina, X. Wu, T. van der Weide, P. Ponnapalli, C. Kaplan, J. Simsa, S. Li, O. Dousse, F. Yang, J. Piper, N. Ie, M. Lui, R. Pasumarthi, N. Lintz, A. Vijayakumar, L. N. Thiet, D. Andor, P. Valenzuela, C. Paduraru, D. Peng, K. Lee, S. Zhang, S. Greene, D. D. Nguyen, P. Kurylowicz, S. Velury, S. Krause, C. Hardin, L. Dixon, L. Janzer, K. Choo, Z. Feng, B. Zhang, A. Singhal, T. Latkar, M. Zhang, Q. Le, E. A. Abellan, D. Du, D. McKinnon, N. Antropova, T. Bolukbasi, O. Keller, D. Reid, D. Finchelstein, M. A. Raad, R. Crocker, P. Hawkins, R. Dadashi, C. Gaffney, S. Lall, K. Franko, E. Filonov, A. Bulanova, R. Leblond, V. Yadav, S. Chung, H. Askham, L. C. Cobo, K. Xu, F. Fischer, J. Xu, C. Sorokin, C. Alberti, C.-C. Lin, C. Evans, H. Zhou, A. Dimitriev, H. Forbes, D. Banarse, Z. Tung, J. Liu, M. Omernick, C. Bishop, C. Kumar, R. Sterneck, R. Foley, R. Jain, S. Mishra, J. Xia, T. Bos, G. Cideron, E. Amid, F. Piccinno, X. Wang, P. Banzal, P. Gurita, H. Noga, P. Shah, D. J. Mankowitz, A. Polozov, N. Kushman, V. Krakovna, S. Brown, M. Bateni, D. Duan, V. Firoiu, M. Thotakuri, T. Natan, A. Mohananey, M. Geist, S. Mudgal, S. Girgin, H. Li, J. Ye, O. Roval, R. Tojo, M. Kwong, J. Lee-Thorp, C. Yew, Q. Yuan, S. Bagri, D. Sinopalnikov, S. Ramos, J. Mellor, A. Sharma, A. Severyn, J. Lai, K. Wu, H.-T. Cheng, D. Miller, N. Sonnerat, D. Vnukov, R. Greig, J. Beattie, E. Caveness, L. Bai, J. Eisenschlos, A. Korchemniy, T. Tsaii, M. Jasarevic, W. Kong, P. Daoz，Z.Zheng，F.Liu，F.Yang，R.Zhu，M.Geller，T.H.Teh，J.Sanmiya，E.Gladchenko，N.Trdin，A.Sozanschi，D.Toyama，E.Rosen，S.Tavakkol，L.Xue，C.Elkind，O.Woodman，J.Carpenter，G.Papamakarios，R.Kemp，S.Kafle，T.Grunina，R.Sinha，A.Talbert，A.Goyal，D.Wu，D.Owusu-Afriyie，C.Du，C.Thornton，J.Pont-Tuset，P.Narayana，J.Li，S.Fatehi，J.Wieting，O.Ajmeri，B.Uria，T.Zhu，Y.Ko，L.Knight，A.Héliou，N.Niu，S.Gu，C.Pang，D.Tran，Y.Li，N.Levine，A.Stolovich，N.Kalb，R.Santamaria-Fernandez，S.Goenka，W.Yustalim，R.Strudel，A.Elqursh，B.Lakshminarayanan，C.Deck，S.Upadhyay，H.Lee，M.Dusenberry，Z.Li，X.Wang，K.Levin，R.Hoffmann，D.Holtmann-Rice，O.Bachem，S.Yue，S.Arora，E.Malmi，D.Mirylenka，Q.Tan，C.Koh，S.H.Yeganeh，S.Pöder，S.Zheng，F.Pongetti，M.Tariq，Y.Sun，L.Ionita，M.Seyedhosseini，P.Tafti，R.Kotikalapudi，Z.Liu，A.Gulati，J.Liu，X.Ye，B.Chrzaszcz，L.Wang，N.Sethi，T.Li，B.Brown，S.Singh，W.Fan，A.Parisi，J.Stanton，C.Kuang，V.Koverkathu，C.A.Choquette-Choo，Y.Li，T.Lu，A.Ittycheriah，P.Shroff，P.Sun，M.Varadarajan，S.Bahargam，R.Willoughby，D.Gaddy，I.Dasgupta，G.Desjardins，M.Cornero，B.Robenek，B.Mittal，B.Albrecht，A.Shenoy，F.Moiseev，H.Jacobsson，A.Ghaffarkhah，M.Rivière，A.Walton，C.Crepy，A.Parrish，Y.Liu，Z.Zhou，C.Farabet，C.Radebaugh，P.Srinivasan，C.van der Salm，A.Fidjeland,S.Scellato,E.Latorre-Chimoto,H.Klimczak-Plucińska,D.Bridson,D.de Cesare,T.Hudson,P.Mendolicchio,L.Walker,A.Morris,I.Penchev,M.Mauger,A.Guseynov,A.Reid,S.Odoom,L.Loher,V.Cotruta,M.Yenugula,D.Grewe,A.Petrushkina,T.Duerig,A.Sanchez,S.Yadlowsky,A.Shen,A.Globerson,A.Kurzrok,L.Webb,S.Dua,D.Li,P.Lahoti,S.Bhupatiraju,D.Hurt,H.Qureshi,A.Agarwal,T.Shani,M.Eyal,A.Khare,S.R.Belle,L.Wang,C.Tekur,M.S.Kale,J.Wei,R.Sang,B.Saeta,T.Liechty,Y.Sun,Y.Zhao,S.Lee,P.Nayak,D.Fritz,M.R.Vuyyuru,J.Aslanides,N.Vyas,M.Wicke,X.Ma,T.Bilal,E.Eltyshev,D.Balle,N.Martin,H.Cate,J.Manyika,K.Amiri,Y.Kim,X.Xiong,K.Kang,F.Luisier,N.Tripuraneni,D.Madras,M.Guo,A.Waters,O.Wang,J.Ainslie,J.Baldridge,H.Zhang,G.Pruthi,J.Bauer,F.Yang,R.Mansour,J.Gelman,Y.Xu,G.Polovets,J.Liu,H.Cai,W.Chen,X.Sheng,E.Xue,S.Ozair,A.Yu,C.Angermueller,X.Li,W.Wang,J.Wiesinger,E.Koukoumidis,Y.Tian,A.Iyer,M.Gurumurthy,M.Goldenson,P.Shah,M.Blake,H.Yu,A.Urbanowicz,J.Palomaki,C.Fernando,K.Brooks,K.Durden,H.Mehta,N.Momchev,E.Rahimtoroghi,M.Georgaki,A.Raul,S.Ruder,M.Redshaw,J.Lee,K.Jalan,D.Li,G.Perng,B.Hechtman,P.Schuh,M.Nasr,M.Chen,K.Milan,V.Mikulik,T.Strohman,J.Franco,T.Green,D.Hassabis,K.Kavukcuoglu,J.Dean,and O.Vinyals.Gemini:A family of highly capable multimodal models 2023

[41] H. Touvron, T. Lavril, G. Izacard, X. Martinet, M.-A. Lachaux, T. Lacroix, B. Rozière, N. Goyal, E. Hambro, F. Azhar, A. Rodriguez, A. Joulin, E. Grave, and G. Lample. Llama: Open and efficient foundation language models, 2023.

[42] H. Touvron, L. Martin, K. Stone, P. Albert, A. Almahairi, Y. Babaei, N. Bashlykov, S. Batra, P. Bhargava, S. Bhosale, D. Bikel, L. Blecher, C. C. Ferrer, M. Chen, G. Cucurull, D. Esiobu,

J. Fernandes, J. Fu, W. Fu, B. Fuller, C. Gao, V. Goswami, N. Goyal, A. Hartshorn, S. Hosseini, R. Hou, H. Inan, M. Kardas, V. Kerkez, M. Khabsa, I. Kloumann, A. Korenev, P. S. Koura, M.-A. Lachaux, T. Lavril, J. Lee, D. Liskovich, Y. Lu, Y. Mao, X. Martinet, T. Mihaylov, P. Mishra, I. Molybog, Y. Nie, A. Poulton, J. Reizenstein, R. Rungta, K. Saladi, A. Schelten, R. Silva, E. M. Smith, R. Subramanian, X. E. Tan, B. Tang, R. Taylor, A. Williams, J. X. Kuan, P. Xu, Z. Yan, I. Zarov, Y. Zhang, A. Fan, M. Kambadur, S. Narang, A. Rodriguez, R. Stojnic, S. Edunov, and T. Scialom. Llama 2: Open foundation and fine-tuned chat models, 2023.

[43] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin. Attention is all you need, 2023.

[44] H. Wang, S. Ma, L. Dong, S. Huang, D. Zhang, and F. Wei. Deepnet: Scaling transformers to 1,000 layers, 2022.

[45] W. Wang, Q. Lv, W. Yu, W. Hong, J. Qi, Y. Wang, J. Ji, Z. Yang, L. Zhao, X. Song, J. Xu, B. Xu, J. Li, Y. Dong, M. Ding, and J. Tang. Cogvlm: Visual expert for pretrained language models, 2023.

[46] J. Wei, X. Wang, D. Schuurmans, M. Bosma, B. Ichter, F. Xia, E. H. Chi, Q. V. Le, and D. Zhou. Chain-of-thought prompting elicits reasoning in large language models. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh, editors, Advances in Neural Information Processing Systems 35: Annual Conference on Neural Information Processing Systems 2022, NeurIPS 2022, New Orleans, LA, USA, November 28 - December 9, 2022, 2022.

[47] W. Xiong, J. Liu, I. Molybog, H. Zhang, P. Bhargava, R. Hou, L. Martin, R. Rungta, K. A. Sankararaman, B. Oguz, et al. Effective long-context scaling of foundation models. arXiv preprint arXiv:2309.16039, 2023.

[48] Y. Xu, X. Liu, X. Liu, Z. Hou, Y. Li, X. Zhang, Z. Wang, A. Zeng, Z. Du, W. Zhao, J. Tang, and Y. Dong. Chatglm-math: Improving math problem-solving in large language models with a self-critique pipeline, 2024.

[49] F. Yan, H. Mao, C. C.-J. Ji, T. Zhang, S. G. Patil, I. Stoica, and J. E. Gonzalez. Berkeley function calling leaderboard. 2024.

[50] S. Yang, W.-L. Chiang, L. Zheng, J. E. Gonzalez, and I. Stoica. Rethinking benchmark and contamination for language models with rephrased samples. arXiv preprint arXiv:2311.04850, 2023.

[51] S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan, and Y. Cao. React: Synergizing reasoning and acting in language models. arXiv preprint arXiv:2210.03629, 2022.

[52] A. Zeng, M. Liu, R. Lu, B. Wang, X. Liu, Y. Dong, and J. Tang. Agenttuning: Enabling generalized agent abilities for llms, 2023.

[53] A. Zeng, X. Liu, Z. Du, Z. Wang, H. Lai, M. Ding, Z. Yang, Y. Xu, W. Zheng, X. Xia, et al. Glm-130b: An open bilingual pre-trained model. arXiv preprint arXiv:2210.02414, 2022.

[54] S. Zhang, S. Roller, N. Goyal, M. Artetxe, M. Chen, S. Chen, C. Dewan, M. Diab, X. Li, X. V. Lin, et al. Opt: Open pre-trained transformer language models. arXiv preprint arXiv:2205.01068, 2022.

[55] S. Zhang, H. Zhao, X. Liu, Q. Zheng, Z. Qi, X. Gu, X. Zhang, Y. Dong, and J. Tang. Natural-codebench: Examining coding performance mismatch on humaneval and natural user prompts. arXiv preprint arXiv:2405.04520, 2024.

[56] Z. Zhang, L. Lei, L. Wu, R. Sun, Y. Huang, C. Long, X. Liu, X. Lei, J. Tang, and M. Huang. Safetybench: Evaluating the safety of large language models with multiple choice questions. arXiv preprint arXiv:2309.07045, 2023.

[57] W. X. Zhao, K. Zhou, J. Li, T. Tang, X. Wang, Y. Hou, Y. Min, B. Zhang, J. Zhang, Z. Dong, et al. A survey of large language models. arXiv preprint arXiv:2303.18223, 2023.

[58] Q. Zheng, X. Xia, X. Zou, Y. Dong, S. Wang, Y. Xue, Z. Wang, L. Shen, A. Wang, Y. Li, T. Su, Z. Yang, and J. Tang. Codegeex: A pre-trained model for code generation with multilingual evaluations on humaneval-x, 2023.

[59] W. Zheng, J. Teng, Z. Yang, W. Wang, J. Chen, X. Gu, Y. Dong, M. Ding, and J. Tang. Cogview3: Finer and faster text-to-image generation via relay diffusion, 2024.

[60] C. Zhou, P. Liu, P. Xu, S. Iyer, J. Sun, Y. Mao, X. Ma, A. Efrat, P. Yu, L. Yu, S. Zhang, G. Ghosh, M. Lewis, L. Zettlemoyer, and O. Levy. Lima: Less is more for alignment, 2023.

[61] J. Zhou, Z. Chen, D. Wan, B. Wen, Y. Song, J. Yu, Y. Huang, L. Peng, J. Yang, X. Xiao, et al. Characterglm: Customizing chinese conversational ai characters with large language models. arXiv preprint arXiv:2311.16832, 2023.

[62] J. Zhou, T. Lu, S. Mishra, S. Brahma, S. Basu, Y. Luan, D. Zhou, and L. Hou. Instruction-following evaluation for large language models. arXiv preprint arXiv:2311.07911, 2023.
