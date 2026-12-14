---
id: qwen:qwen-technical-report
title: Qwen Technical Report
source_url: https://arxiv.org/abs/2309.16609v1
source_sha256: 5d4a9c3f6da9e9fa18a444bc3a663271dcf5ada36cc4c5dfe607a041619be798
arxiv_id: 2309.16609
arxiv_version: v1
arxiv_eprint_sha256: 1e46c190f531683831a9b4b4153b2ce534ce56b748a47e9840785c8cc9a9d80a
arxiv_main_tex: main.tex
---
# Qwen Technical Report

\
\
Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei Huang, Binyuan Hui, Luo Ji, Mei Li, Junyang Lin, Runji Lin, Dayiheng Liu, Gao Liu, Chengqiang Lu, Keming Lu, Jianxin Ma, Rui Men, Xingzhang Ren, Xuancheng Ren, Chuanqi Tan, Sinan Tan, Jianhong Tu, Peng Wang, Shijie Wang, Wei Wang, Shengguang Wu, Benfeng Xu, Jin Xu, An Yang, Hao Yang, Jian Yang, Shusheng Yang, Yang Yao, Bowen Yu, Hongyi Yuan, Zheng Yuan, Jianwei Zhang, Xingxuan Zhang, Yichang Zhang, Zhenru Zhang, Chang Zhou, Jingren Zhou, Xiaohuan Zhou, Tianhang Zhu.\
Qwen Team, Alibaba Group\

**Abstract**

Large language models (LLMs) have revolutionized the field of artificial intelligence, enabling natural language processing tasks that were previously thought to be exclusive to humans. In this work, we introduce <span class="smallcaps">Qwen</span>[^1], the first installment of our large language model series. <span class="smallcaps">Qwen</span> is a comprehensive language model series that encompasses distinct models with varying parameter counts. It includes <span class="smallcaps">Qwen</span>, the base pretrained language models, and <span class="smallcaps">Qwen-Chat</span>, the chat models finetuned with human alignment techniques. The base language models consistently demonstrate superior performance across a multitude of downstream tasks, and the chat models, particularly those trained using Reinforcement Learning from Human Feedback (RLHF), are highly competitive. The chat models possess advanced tool-use and planning capabilities for creating agent applications, showcasing impressive performance even when compared to bigger models on complex tasks like utilizing a code interpreter. Furthermore, we have developed coding-specialized models, <span class="smallcaps">Code-Qwen</span> and <span class="smallcaps">Code-Qwen-Chat</span>, as well as mathematics-focused models, <span class="smallcaps">Math-Qwen-Chat</span>, which are built upon base language models. These models demonstrate significantly improved performance in comparison with open-source models, and slightly fall behind the proprietary models.

# 1 Introduction

Large language models (LLMs) \[106, 43, 109, 20, 98, 30, 3, 135, 136, 137\] have revolutionized the field of artificial intelligence (AI) by providing a powerful foundation for complex reasoning and problem-solving tasks. These models have the ability to compress vast knowledge into neural networks, making them incredibly versatile agents. With a chat interface, LLMs can perform tasks that were previously thought to be the exclusive domain of humans, especially those involving creativity and expertise \[96, 100, 3, 52, 4, 5\]. They can engage in natural language conversations with humans, answering questions, providing information, and even generating creative content such as stories, poems, and music. This has led to the development of a wide range of applications, from chatbots and virtual assistants to language translation and summarization tools.

LLMs are not just limited to language tasks. They can also function as a generalist agent \[111, 11, 139, 9, 57\], collaborating with external systems, tools, and models to achieve the objectives set by humans. For example, LLMs can understand multimodal instructions \[98, 12, 82, 157, 38, 103\], execute code \[22, 168, 78\], use tools \[116, 72, 9\], and more. This opens up a whole new world of possibilities for AI applications, from autonomous vehicles and robotics to healthcare and finance. As these models continue to evolve and improve, we can expect to see even more innovative and exciting applications in the years to come. Whether it’s helping us solve complex problems, creating new forms of entertainment, or transforming the way we live and work, LLMs are poised to play a central role in shaping the future of AI.

![](images/f68f4110309885675e2307e5380687978044ca8afdae0929b82f3e25173cd507.webp)

Figure 1: **Model Lineage of the Qwen Series.** We have pretrained the language models, namely <span class="smallcaps">Qwen</span>, on massive datasets containing trillions of tokens. We then use SFT and RLHF to align <span class="smallcaps">Qwen</span> to human preference and thus we have <span class="smallcaps">Qwen-Chat</span> and specifically its improved version <span class="smallcaps">Qwen-Chat</span>-<span class="smallcaps">RLHF</span>. Additionally, we also develop specialized models for coding and mathematics, such as <span class="smallcaps">Code-Qwen</span>, <span class="smallcaps">Code-Qwen-Chat</span>, and <span class="smallcaps">Math-Qwen-Chat</span> based on <span class="smallcaps">Qwen</span> with similar techniques. Note that we previously released the multimodal LLM, <span class="smallcaps">Qwen-VL</span> and <span class="smallcaps">Qwen-VL-Chat</span> [12], which are also based on our <span class="smallcaps">Qwen</span> base models.

Despite their impressive capabilities, LLMs are often criticized for their lack of reproducibility, steerability, and accessibility to service providers. In this work, we are pleased to present and release the initial version of our LLM series, <span class="smallcaps">Qwen</span>. <span class="smallcaps">Qwen</span> is a moniker that derives from the Chinese phrase Qianwen, which translates to “thousands of prompts” and conveys the notion of embracing a wide range of inquiries. <span class="smallcaps">Qwen</span> is a comprehensive language model series that encompasses distinct models with varying parameter counts. The model series include the base pretrained language models, chat models finetuned with human alignment techniques, i.e., supervised finetuning (SFT), reinforcement learning with human feedback (RLHF), etc., as well as specialized models in coding and math. The details are outlined below:

1.  The base language models, namely <span class="smallcaps">Qwen</span>, have undergone extensive training using up to 3 trillion tokens of diverse texts and codes, encompassing a wide range of areas. These models have consistently demonstrated superior performance across a multitude of downstream tasks, even when compared to their more significantly larger counterparts.

2.  The <span class="smallcaps">Qwen-Chat</span> models have been carefully finetuned on a curated dataset relevant to task performing, chat, tool use, agent, safety, etc. The benchmark evaluation demonstrates that the SFT models can achieve superior performance. Furthermore, we have trained reward models to mimic human preference and applied them in RLHF for chat models that can produce responses preferred by humans. Through the human evaluation of a challenging test, we find that <span class="smallcaps">Qwen-Chat</span> models trained with RLHF are highly competitive, still falling behind GPT-4 on our benchmark.

3.  In addition, we present specialized models called <span class="smallcaps">Code-Qwen</span>, which includes <span class="smallcaps">Code-Qwen-7B</span> and <span class="smallcaps">Code-Qwen-14B</span>, as well as their chat models, <span class="smallcaps">Code-Qwen-14B-Chat</span> and <span class="smallcaps">Code-Qwen-7B-Chat</span>. Specifically, <span class="smallcaps">Code-Qwen</span> has been pre-trained on extensive datasets of code and further fine-tuned to handle conversations related to code generation, debugging, and interpretation. The results of experiments conducted on benchmark datasets, such as HumanEval \[22\], MBPP \[8\], and HumanEvalPack \[93\], demonstrate the high level of proficiency of <span class="smallcaps">Code-Qwen</span> in code understanding and generation.

4.  This research additionally introduces <span class="smallcaps">Math-Qwen-Chat</span> specifically designed to tackle mathematical problems. Our results show that both <span class="smallcaps">Math-Qwen-7B-Chat</span> and <span class="smallcaps">Math-Qwen-14B-Chat</span> outperform open-sourced models in the same sizes with large margins and are approaching GPT-3.5 on math-related benchmark datasets such as GSM8K \[35\] and MATH \[55\].

5.  Besides, we have open-sourced <span class="smallcaps">Qwen-VL</span> and <span class="smallcaps">Qwen-VL-Chat</span>, which have the versatile ability to comprehend visual and language instructions. These models outperform the current open-source vision-language models across various evaluation benchmarks and support text recognition and visual grounding in both Chinese and English languages. Moreover, these models enable multi-image conversations and storytelling. Further details can be found in Bai et al. \[12\].

Now, we officially open-source the 14B-parameter and 7B-parameter base pretrained models <span class="smallcaps">Qwen</span> and aligned chat models <span class="smallcaps">Qwen-Chat</span>[^2]. This release aims at providing more comprehensive and powerful LLMs at developer- or application-friendly scales.

![](images/d94c1231abfaa68ed5d012ea846a7c5fac54f840a4485d35d8616ca180fcab16.webp)

Figure 2: **Performance of GPT-4, GPT-3.5, the previous 13B SOTA, as well as <span class="smallcaps">Qwen</span><span class="smallcaps">-14B</span>.** We demonstrate the results on 12 datasets covering multiple domains, including language understanding, knowledge, reasoning, etc. <span class="smallcaps">Qwen</span> significantly outperforms the previous SOTA of similar model sizes, but still lag behind both GPT-3.5 and GPT-4.

The structure of this report is as follows: Section 2 describes our approach to pretraining and results of <span class="smallcaps">Qwen</span>. Section 3 covers our methodology for alignment and reports the results of both automatic evaluation and human evaluation. Additionally, this section describes details about our efforts in building chat models capable of tool use, code interpreter, and agent. In Sections 4 and 5, we delve into specialized models of coding and math and their performance. Section 6 provides an overview of relevant related work, and Section 7 concludes this paper and points out our future work.

# 2 Pretraining

The pretraining stage involves learning vast amount of data to acquire a comprehensive understanding of the world and its various complexities. This includes not only basic language capabilities but also advanced skills such as arithmetic, coding, and logical reasoning. In this section, we introduce the data, the model design and scaling, as well as the comprehensive evaluation results on benchmark datasets.

## 2.1 Data

The size of data has proven to be a crucial factor in developing a robust large language model, as highlighted in previous research \[56, 137\]. To create an effective pretraining dataset, it is essential to ensure that the data are diverse and cover a wide range of types, domains, and tasks. Our dataset is designed to meet these requirements and includes public web documents, encyclopedia, books, codes, etc. Additionally, our dataset is multilingual, with a significant portion of the data being in English and Chinese.

To ensure the quality of our pretraining data, we have developed a comprehensive data preprocessing procedure. For public web data, we extract text from HTML and use language identification tools to determine the language. To increase the diversity of our data, we employ deduplication techniques, including exact-match deduplication after normalization and fuzzy deduplication using MinHash and LSH algorithms. To filter out low-quality data, we employ a combination of rule-based and machine-learning-based methods. Specifically, we use multiple models to score the content, including language models, text-quality scoring models, and models for identifying potentially offensive or inappropriate content. We also manually sample texts from various sources and review them to ensure their quality. To further enhance the quality of our data, we selectively up-sample data from certain sources, to ensure that our models are trained on a diverse range of high-quality content. In recent studies \[164, 6, 109\], it has been demonstrated that pretraining language models with multi-task instructions can enhance their zero-shot and few-shot performance. To further enhance the performance of our model, we have incorporated high-quality instruction data into our pretraining process. To safeguard the integrity of our benchmark assessment, we have adopted a similar approach as Brown et al. \[20\] and meticulously eliminated any instruction samples that exhibit a 13-gram overlap with any data present in the test sets utilized in our evaluation. Given the large number of downstream tasks, it is not feasible to repeat this filtering process for all tasks. Instead, we have made sure that the instruction data for the reported tasks have undergone our filtering process to ensure their accuracy and reliability. Finally, we have built a dataset of up to 3 trillion tokens.

## 2.2 Tokenization

The design of vocabulary significantly impacts the training efficiency and the downstream task performance. In this study, we utilize byte pair encoding (BPE) as our tokenization method, following GPT-3.5 and GPT-4. We start with the open-source fast BPE tokenizer, tiktoken \[66\], and select the vocabulary <span class="roman">cl100k</span> base as our starting point. To enhance the performance of our model on multilingual downstream tasks, particularly in Chinese, we augment the vocabulary with commonly used Chinese characters and words, as well as those in other languages. Also, following Touvron et al. et al. \[136, 137\], we have split numbers into single digits. The final vocabulary size is approximately 152K.

The performance of the <span class="smallcaps">Qwen</span> tokenizer in terms of compression is depicted in Figure 3. In this comparison, we have evaluated <span class="smallcaps">Qwen</span> against several other tokenizers, including XLM-R \[36\], LLaMA \[136\], Baichuan \[63\], and InternLM \[65\]. Our findings reveal that <span class="smallcaps">Qwen</span> achieves higher compression efficiency than its competitors in most languages. This implies that the cost of serving can be significantly reduced since a smaller number of tokens from <span class="smallcaps">Qwen</span> can convey more information than its competitors. Furthermore, we have conducted preliminary experiments to ensure that scaling the vocabulary size of <span class="smallcaps">Qwen</span> does not negatively impact the downstream performance of the pretrained model. Despite the increase in vocabulary size, our experiments have shown that <span class="smallcaps">Qwen</span> maintains its performance levels in downstream evaluation.

![](images/296df5b80f698615a66817ff03cd6022ee1c706a1ff51c64c27991dd50b77174.webp)

Figure 3: **Encoding compression rates of different models.** We randomly selected 1 million document corpora of each language to test and compare the encoding compression rates of different models (with XLM-R [36], which supports 100 languages, as the base value 1, not shown in the figure). As can be seen, while ensuring the efficient decoding of Chinese, English, and code, <span class="smallcaps">Qwen</span> also achieves a high compression rate for many other languages (such as th, he, ar, ko, vi, ja, tr, id, pl, ru, nl, pt, it, de, es, fr, etc.), equipping the model with strong scalability as well as high training and inference efficiency in these languages.

## 2.3 Architecture

<span class="smallcaps">Qwen</span> is designed using a modified version of the Transformer architecture. Specifically, we have adopted the recent open-source approach of training large language models, LLaMA \[136\], which is widely regarded as the top open-source LLM. Our modifications to the architecture include:

- **Embedding and output projection**. Based on preliminary experimental findings, we have opted for the untied embedding approach instead of tying the weights of input embedding and output projection. This decision was made in order to achieve better performance with the price of memory costs.

- **Positional embedding**. We have chosen RoPE (Rotary Positional Embedding) \[127\] as our preferred option for incorporating positional information into our model. RoPE has been widely adopted and has demonstrated success in contemporary large language models, notably PaLM \[30, 3\] and LLaMA \[136, 137\]. In particular, we have opted to use FP32 precision for the inverse frequency matrix, rather than BF16 or FP16, in order to prioritize model performance and achieve higher accuracy.

- **Bias**. For most layers, we remove biases following Chowdhery et al. \[30\], but we add biases in the QKV layer of attention to enhance the extrapolation ability of the model \[126\].

- **Pre-Norm & RMSNorm**. In modern Transformer models, pre-normalization is the most widely used approach, which has been shown to improve training stability compared to post-normalization. Recent research has suggested alternative methods for better training stability, which we plan to explore in future versions of our model. Additionally, we have replaced the traditional layer normalization technique described in \[10\] with RMSNorm \[68\]. This change has resulted in equivalent performance while also improving efficiency.

- **Activation function**. We have selected SwiGLU \[118\] as our activation function, a combination of Swish \[110\] and Gated Linear Unit \[40\]. Our initial experiments have shown that activation functions based on GLU generally outperform other baseline options, such as GeLU \[53\]. As is common practice in previous research, we have reduced the dimension of the feed-forward network (FFN) from 4 times the hidden size to $\frac{8}{3}$ of the hidden size.

| \# of Params | Hidden size | Heads | Layers | Learning rate | Batch size | Training tokens |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 1.8B | 2048 | 16 | 24 | $3.0 \times 10 ^ {-4}$ | 4M | 2.2T |
| 7B | 4096 | 32 | 32 | $3.0 \times 10 ^ {-4}$ | 4M | 2.4T |
| 14B | 5120 | 40 | 40 | $3.0 \times 10 ^ {-4}$ | 4M | 3.0T |

Table 1: **Model sizes, architectures, and optimization hyper-parameters.**

## 2.4 Training

To train <span class="smallcaps">Qwen</span>, we follow the standard approach of autoregressive language modeling, as described in Radford et al. \[106\]. This involves training the model to predict the next token based on the context provided by the previous tokens. We train models with context lengths of 2048. To create batches of data, we shuffle and merge the documents, and then truncate them to the specified context lengths. To improve computational efficiency and reduce memory usage, we employ Flash Attention in the attention modules \[39\]. We adopt the standard optimizer AdamW \[69, 87\] for pretraining optimization. We set the hyperparameters $\beta_1=0.9$, $\beta_2=0.95$, and $\epsilon=10^{-8}$. We use a cosine learning rate schedule with a specified peak learning rate for each model size. The learning rate is decayed to a minimum learning rate of $10\%$ of the peak learning rate. All the models are trained with BFloat16 mixed precision for training stability.

## 2.5 Context Length Extension

Transformer models have a significant limitation in terms of the context length for their attention mechanism. As the context length increases, the quadratic-complexity computation leads to a drastic increase in both computation and memory costs. In this work, we have implemented simple training-free techniques that are solely applied during inference to extend the context length of the model. One of the key techniques we have used is NTK-aware interpolation \[18\]. Unlike position interpolation (PI) \[23\] which scales each dimension of RoPE equally, NTK-aware interpolation adjusts the base of RoPE to prevent the loss of high-frequency information in a training-free manner. To further improve performance, we have also implemented a trivial extension called dynamic NTK-aware interpolation, which is later formally discussed in \[102\]. It dynamically changes the scale by chunks, avoiding severe performance degradation. These techniques allow us to effectively extend the context length of Transformer models without compromising their computational efficiency or accuracy.

<span class="smallcaps">Qwen</span> additionally incorporates two attention mechanisms: LogN-Scaling \[28, 125\] and window attention \[15\]. LogN-Scaling rescales the dot product of the query and value by a factor that depends on the ratio of the context length to the training length, ensuring that the entropy of the attention value remains stable as the context length grows. Window attention restricts the attention to a limited context window, preventing the model from attending to tokens that are too far away.

We also observed that the long-context modeling ability of our model varies across layers, with lower layers being more sensitive in context length extension compared to the higher layers. To leverage this observation, we assign different window sizes to each layer, using shorter windows for lower layers and longer windows for higher layers.

|  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | **Params** | **MMLU** | **C-Eval** | **GSM8K** | **MATH** | **HumanEval** | **MBPP** | **BBH** |  |
|  |  | 5-shot | 5-shot | 8-shot | 4-shot | 0-shot | 3-shot | 3-shot |  |
| MPT | 7B | 30.8 | 23.5 | 9.1 | 3.0 | 18.3 | 22.8 | 35.6 |  |
|  | <span style="color: gray">30B</span> | <span style="color: gray">47.9</span> | <span style="color: gray">-</span> | <span style="color: gray">15.2</span> | <span style="color: gray">3.1</span> | <span style="color: gray">25.0</span> | <span style="color: gray">32.8</span> | <span style="color: gray">38.0</span> |  |
| Falcon | 7B | 27.8 | \- | 6.8 | 2.3 | \- | 11.2 | 28.0 |  |
|  | <span style="color: gray">40B</span> | <span style="color: gray">57.0</span> | <span style="color: gray">-</span> | <span style="color: gray">19.6</span> | <span style="color: gray">5.5</span> | <span style="color: gray">-</span> | <span style="color: gray">29.8</span> | <span style="color: gray">37.1</span> |  |
| ChatGLM2 | 6B | 47.9 | 51.7 | 32.4 | 6.5 | \- | \- | 33.7 |  |
| InternLM | 7B | 51.0 | 53.4 | 31.2 | 6.3 | 10.4 | 14.0 | 37.0 |  |
|  | <span style="color: gray">20B</span> | <span style="color: gray">62.1</span> | <span style="color: gray">58.8</span> | <span style="color: gray">52.6</span> | <span style="color: gray">7.9</span> | <span style="color: gray">25.6</span> | <span style="color: gray">35.6</span> | <span style="color: gray">52.5</span> |  |
| Baichuan2 | 7B | 54.7 | 56.3 | 24.6 | 5.6 | 18.3 | 24.2 | 41.6 |  |
|  | 13B | 59.5 | 59.0 | 52.8 | 10.1 | 17.1 | 30.2 | 49.0 |  |
| LLaMA | 7B | 35.6 | 27.3 | 11.0 | 2.9 | 12.8 | 17.7 | 33.5 |  |
|  | 13B | 47.7 | 31.8 | 20.3 | 4.2 | 15.8 | 22.0 | 37.9 |  |
|  | <span style="color: gray">33B</span> | <span style="color: gray">58.7</span> | <span style="color: gray">37.5</span> | <span style="color: gray">42.3</span> | <span style="color: gray">7.1</span> | <span style="color: gray">21.7</span> | <span style="color: gray">30.2</span> | <span style="color: gray">50.0</span> |  |
|  | <span style="color: gray">65B</span> | <span style="color: gray">63.7</span> | <span style="color: gray">40.4</span> | <span style="color: gray">54.4</span> | <span style="color: gray">10.6</span> | <span style="color: gray">23.7</span> | <span style="color: gray">37.7</span> | <span style="color: gray">58.4</span> |  |
| <span class="smallcaps">Llama 2</span> | 7B | 46.8 | 32.5 | 16.7 | 3.3 | 12.8 | 20.8 | 38.2 |  |
|  | 13B | 55.0 | 41.4 | 29.6 | 5.0 | 18.9 | 30.3 | 45.6 |  |
|  | <span style="color: gray">34B</span> | <span style="color: gray">62.6</span> | <span style="color: gray">-</span> | <span style="color: gray">42.2</span> | <span style="color: gray">6.2</span> | <span style="color: gray">22.6</span> | <span style="color: gray">33.0</span> | <span style="color: gray">44.1</span> |  |
|  | <span style="color: gray">70B</span> | <span style="color: gray">69.8</span> | <span style="color: gray">50.1</span> | <span style="color: gray">63.3</span> | <span style="color: gray">13.5</span> | <span style="color: gray">29.9</span> | <span style="color: gray">45.0</span> | <span style="color: gray"> 64.9</span> |  |
| StableBeluga2 | <span style="color: gray">70B</span> | <span style="color: gray">68.6</span> | <span style="color: gray">51.4</span> | <span style="color: gray">69.6</span> | <span style="color: gray">14.6</span> | <span style="color: gray">28.0</span> | <span style="color: gray">11.4</span> | <span style="color: gray">69.3</span> |  |
| <span class="smallcaps">Qwen</span> | 1.8B | 44.6 | 54.7 | 21.2 | 5.6 | 17.1 | 14.8 | 28.2 |  |
|  | 7B | 58.2 | 63.5 | 51.7 | 11.6 | 29.9 | 31.6 | 45.0 |  |
|  | 14B | **66.3** | **72.1** | **61.3** | **24.8** | **32.3** | **40.8** | **53.4** |  |
|  |  |  |  |  |  |  |  |  |  |

Table 2: **Overall performance on widely-used benchmarks compared to open-source base models**. Our largest <span class="smallcaps">Qwen</span> model with 14 billion parameters outperforms previous 13B SoTA models on all datasets.

## 2.6 Experimental Results

To evaluate the zero-shot and few-shot learning capabilities of our models, we conduct a thorough benchmark assessment using a series of datasets. We compare <span class="smallcaps">Qwen</span> with the most recent open-source base models, including LLaMA \[136\], <span class="smallcaps">Llama 2</span> \[137\], MPT \[91\], Falcon \[2\], Baichuan2 \[154\], ChatGLM2 \[21\], InternLM \[65\], XVERSE \[64\], and StableBeluga2 \[123\]. Our evaluation covers a total of 7 popular benchmarks, which are MMLU (5-shot) \[54\], C-Eval (5-shot) \[61\], GSM8K (8-shot) \[35\], MATH (4-shot) \[55\], HumanEval (0-shot) \[22\], MBPP (0-shot) \[8\], and BBH (Big Bench Hard) (3 shot) \[130\]. We aim to provide a comprehensive summary of the overall performance of our models across these benchmarks.

In this evaluation, we focus on the base language models without alignment and collect the baselines’ best scores from their official results and OpenCompass \[99\]. The results are presented in Table 2.

Our experimental results demonstrate that the three <span class="smallcaps">Qwen</span> models exhibit exceptional performance across all downstream tasks. It is worth noting that even the larger models, such as LLaMA2-70B, are outperformed by <span class="smallcaps">Qwen</span><span class="smallcaps">-14B</span> in 3 tasks. <span class="smallcaps">Qwen</span><span class="smallcaps">-7B</span> also performs admirably, surpassing LLaMA2-13B and achieving comparable results to Baichuan2-13B. Notably, despite having a relatively small number of parameters, <span class="smallcaps">Qwen</span><span class="smallcaps">-1.8B</span> is capable of competitive performance on certain tasks and even outperforms larger models in some instances. The findings highlight the impressive capabilities of the <span class="smallcaps">Qwen</span> models, particularly <span class="smallcaps">Qwen</span><span class="smallcaps">-14B</span>, and suggest that smaller models, such as <span class="smallcaps">Qwen</span><span class="smallcaps">-1.8B</span>, can still achieve strong performance in certain applications.

| **Model** | **Sequence Length** |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 2-6 | 1024 | 2048 | 4096 | 8192 | 16384 |
| <span class="smallcaps">Qwen</span><span class="smallcaps">-7B</span> | 4.23 | 3.78 | 39.35 | 469.81 | 2645.09 |
| \+ dynamic_ntk | 4.23 | 3.78 | 3.59 | 3.66 | 5.71 |
| \+ dynamic_ntk + logn | 4.23 | 3.78 | 3.58 | 3.56 | 4.62 |
| \+ dynamic_ntk + logn + window_attn | 4.23 | 3.78 | 3.58 | 3.49 | 4.32 |
| <span class="smallcaps">Qwen</span><span class="smallcaps">-14B</span> | \- | 3.46 | 22.79 | 334.65 | 3168.35 |
| \+ dynamic_ntk + logn + window_attn | \- | 3.46 | 3.29 | 3.18 | 3.42 |

Table 3: **Results of <span class="smallcaps">Qwen</span> on long-context inference using various techniques.** Our experimental findings reveal that the application of our crucial techniques enables the model to consistently achieve low perplexity as the context length increases. This suggests that these techniques play a significant role in enhancing the model’s ability to comprehend and generate lengthy texts.

To evaluate the effectiveness of context length extension, Table 3 presents the test results on arXiv[^3] in terms of perplexity (PPL). These results demonstrate that by combining NTK-aware interpolation, LogN-Scaling, and layer-wise window assignment, we can effectively maintain the performance of our models in the context of over 8192 tokens.

# 3 Alignment

Pretrained large language models have been found to be not aligned with human behavior, making them unsuitable for serving as AI assistants in most cases. Recent research has shown that the use of alignment techniques, such as supervised finetuning (SFT) and reinforcement learning from human feedback (RLHF), can significantly improve the ability of language models to engage in natural conversation. In this section, we will delve into the details of how <span class="smallcaps">Qwen</span> models have been trained using SFT and RLHF, and evaluate their performance in the context of chat-based assistance.

## 3.1 Supervised Finetuning

To gain an understanding of human behavior, the initial step is to carry out SFT, which finetunes a pretrained LLM on chat-style data, including both queries and responses. In the following sections, we will delve into the details of data construction and training methods.

### 3.1.1 Data

To enhance the capabilities of our supervised finetuning datasets, we have annotated conversations in multiple styles. While conventional datasets \[146\] contain a vast amount of data prompted with questions, instructions, and answers in natural language, our approach takes it a step further by annotating human-style conversations. This practice, inspired by Ouyang et al. \[100\], aims at improving the model’s helpfulness by focusing on natural language generation for diverse tasks. To ensure the model’s ability to generalize to a wide range of scenarios, we specifically excluded data formatted in prompt templates that could potentially limit its capabilities. Furthermore, we have prioritized the safety of the language model by annotating data related to safety concerns such as violence, bias, and pornography.

In addition to data quality, we have observed that the training method can significantly impact the final performance of the model. To achieve this, we utilized the ChatML-style format \[97\], which is a versatile meta language capable of describing both the metadata (such as roles) and the content of a turn. This format enables the model to effectively distinguish between various types of information, including system setup, user inputs, and assistant outputs, among others. By leveraging this approach, we can enhance the model’s ability to accurately process and analyze complex conversational data.

### 3.1.2 Training

Consistent with pretraining, we also apply next-token prediction as the training task for SFT. We apply the loss masks for the system and user inputs. More details are demonstrated in Section A.1.1.

The model’s training process utilizes the AdamW optimizer, with the following hyperparameters: $\beta_1$ set to 0.9, $\beta_2$ set to 0.95, and $\epsilon$ set to $10^{-8}$. The sequence length is limited to 2048, and the batch size is 128. The model undergoes a total of 4000 steps, with the learning rate gradually increased over the first 1430 steps, reaching a peak of $2 \times 10^{-6}$. To prevent overfitting, weight decay is applied with a value of 0.1, dropout is set to 0.1, and gradient clipping is enforced with a limit of 1.0.

## 3.2 Reinforcement Learning from Human Feedback

While SFT has proven to be effective, we acknowledge that its generalization and creativity capabilities may be limited, and it is prone to overfitting. To address this issue, we have implemented Reinforcement Learning from Human Feedback (RLHF) to further align SFT models with human preferences, following the approaches of Ouyang et al. et al. \[100, 31\]. This process involves training a reward model and using Proximal Policy Optimization (PPO) \[117\] to conduct policy training.

### 3.2.1 Reward Model

To create a successful reward model, like building a large language model (LLM), it is crucial to first undergo pretraining and then finetuning. This pretraining process, also known as preference model pretraining (PMP) \[13\], necessitates a vast dataset of comparison data. This dataset consists of sample pairs, each containing two distinct responses for a single query and their corresponding preferences. Similarly, finetuning is also conducted on this type of comparison data, but with a higher quality due to the presence of quality annotations.

During the fine-tuning phase, we gather a variety of prompts and adjust the reward model based on human feedback for responses from the <span class="smallcaps">Qwen</span> models. To ensure the diversity and complexity of user prompts are properly taken into account, we have created a classification system with around 6600 detailed tags and implemented a balanced sampling algorithm that considers both diversity and complexity when selecting prompts for annotation by the reward model \[88\]. To generate a wide range of responses, we have utilized <span class="smallcaps">Qwen</span> models of different sizes and sampling strategies, as diverse responses can help reduce annotation difficulties and enhance the performance of the reward model. These responses are then evaluated by annotators following a standard annotation guideline, and comparison pairs are formed based on their scores.

In creating the reward model, we utilize the same-sized pre-trained language model <span class="smallcaps">Qwen</span> to initiate the process. It is important to mention that we have incorporated a pooling layer into the original <span class="smallcaps">Qwen</span> model to extract the reward for a sentence based on a specific end token. The learning rate for this process has been set to a constant value of $3 \times 10^{-6}$, and the batch size is 64. Additionally, the sequence length is set to 2048, and the training process lasts for a single epoch.

We adopted the accuracy on the test dataset as an important but not exclusive evaluation metric for the reward model. In Table 4, we report the test pairwise accuracy of PMP and reward models on diverse human preference benchmark datasets \[13, 124, 48, 80\]. Specifically, <span class="smallcaps">Qwen</span> Helpful-base and <span class="smallcaps">Qwen</span> Helpful-online are our proprietary datasets. The responses in <span class="smallcaps">Qwen</span> Helpful-base are generated from <span class="smallcaps">Qwen</span> without RLHF, whereas <span class="smallcaps">Qwen</span> Helpful-online includes responses from <span class="smallcaps">Qwen</span> with RLHF. The results show that the PMP model demonstrates high generalization capabilities on out-of-distribution data, and the reward model demonstrates significant improvement on our <span class="smallcaps">Qwen</span> reward datasets.

|  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Dataset | <span class="smallcaps">Qwen</span> | <span class="smallcaps">Qwen</span> | Anthropic | Anthropic | OpenAI | Stanford | OpenAI |
|  | Helpful-base | Helpful-online | Helpful-base | Helpful-online | Summ. | SHP | PRM800K |
| PMP | 62.68 | 61.62 | 76.52 | 65.43 | 69.60 | 60.05 | 70.59 |
| RM | 74.78 | 69.71 | 73.98 | 64.57 | 69.99 | 60.10 | 70.52 |

Table 4: Test Accuracy of <span class="smallcaps">Qwen</span> preference model pretraining (PMP) and reward model (RM) on diverse human preference benchmark datasets.

### 3.2.2 Reinforcement Learning

Our Proximal Policy Optimization (PPO) process involves four models: the policy model, value model, reference model, and reward model. Before starting the PPO procedure, we pause the policy model’s updates and focus solely on updating the value model for 50 steps. This approach ensures that the value model can adapt to different reward models effectively.

During the PPO operation, we use a strategy of sampling two responses for each query simultaneously. This strategy has proven to be more effective based on our internal benchmarking evaluations. We set the KL divergence coefficient to 0.04 and normalize the reward based on the running mean.

The policy and value models have learning rates of $1 \times 10^{-6}$ and $5 \times 10^{-6}$, respectively. To enhance training stability, we utilize value loss clipping with a clip value of 0.15. For inference, the policy top-p is set to 0.9. Our findings indicate that although the entropy is slightly lower than when top-p is set to 1.0, there is a faster increase in reward, ultimately resulting in consistently higher evaluation rewards under similar conditions.

Additionally, we have implemented a pretrained gradient to mitigate the alignment tax. Empirical findings indicate that, with this specific reward model, the KL penalty is adequately robust to counteract the alignment tax in benchmarks that are not strictly code or math in nature, such as those that test common sense knowledge and reading comprehension. It is imperative to utilize a significantly larger volume of the pretrained data in comparison to the PPO data to ensure the effectiveness of the pretrained gradient. Additionally, our empirical study suggests that an overly large value for this coefficient can considerably impede the alignment to the reward model, eventually compromising the ultimate alignment, while an overly small value would only have a marginal effect on alignment tax reduction.

## 3.3 Automatic and Human Evaluation of Aligned Models

To showcase the effectiveness of our aligned models, we conduct a comparison with other aligned models on well-established benchmarks, including MMLU \[54\], C-Eval \[61\], GSM8K \[35\], HumanEval \[22\], and BBH \[130\]. Besides the widely used few-shot setting, we test our aligned models in the zero-shot setting to demonstrate how well the models follow instructions. The prompt in a zero-shot setting consists of an instruction and a question without any previous examples in the context. The results of the baselines are collected from their official reports and OpenCompass \[99\].

The results in Table 5 demonstrate the effectiveness of our aligned models in understanding human instructions and generating appropriate responses. <span class="smallcaps">Qwen</span>-14B-Chat outperforms all other models except ChatGPT \[96\] and <span class="smallcaps">Llama 2-Chat</span><span class="smallcaps">-70B</span> \[137\] in all datasets, including MMLU \[54\], C-Eval \[61\], GSM8K \[35\], HumanEval \[22\], and BBH \[130\]. In particular, <span class="smallcaps">Qwen</span>’s performance in HumanEval, which measures the quality of generated codes, is significantly higher than that of other open-source models.

Moreover, <span class="smallcaps">Qwen</span>’s performance is consistently better than that of open-source models of similar size, such as LLaMA2 \[137\], ChatGLM2 \[21\], InternLM \[65\], and Baichuan2 \[154\]. This suggests that our alignment approach, which involves fine-tuning the model on a large dataset of human conversations, has been effective in improving the model’s ability to understand and generate human-like language.

|  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | **Params** | **MMLU** | **C-Eval** | **GSM8K** | **HumanEval** | **BBH** |  |  |  |  |
|  |  | 0-shot | 5-shot | 0-shot | 5-shot | 0-shot | 8-shot | 0-shot | 0-shot | 3-shot |
| *Proprietary models* |  |  |  |  |  |  |  |  |  |  |
| GPT-3.5 | \- | \- | 69.1 | \- | 52.5 | \- | 78.2 | 73.2 | \- | 70.1 |
| GPT-4 | \- | \- | **83.0** | \- | **69.9** | \- | **91.4** | **86.6** | \- | **86.7** |
| *Open-source models* |  |  |  |  |  |  |  |  |  |  |
| ChatGLM2 | 6B | 45.5 | 46.0 | 50.1 | 52.6 | \- | 28.8 | 11.0 | \- | 32.7 |
| InternLM-Chat | 7B | \- | 51.1 | \- | 53.6 | \- | 33.0 | 14.6 | \- | 32.5 |
| Baichuan2-Chat | 7B | \- | 52.9 | \- | 55.6 | \- | 32.8 | 13.4 | \- | 35.8 |
|  | 13B | \- | 57.3 | \- | 56.7 | \- | 55.3 | 17.7 | \- | 49.9 |
| <span class="smallcaps">Llama 2-Chat</span> | 7B | \- | 46.2 | \- | 31.9 | \- | 26.3 | 12.2 | \- | 35.6 |
|  | 13B | \- | 54.6 | \- | 36.2 | \- | 37.1 | 18.9 | \- | 40.1 |
|  | <span style="color: gray">70B</span> | <span style="color: gray">-</span> | <span style="color: gray">63.8</span> | <span style="color: gray">-</span> | <span style="color: gray">44.3</span> | <span style="color: gray">-</span> | <span style="color: gray">59.3</span> | <span style="color: gray">32.3</span> | <span style="color: gray">-</span> | <span style="color: gray">60.8</span> |
| <span class="smallcaps">Qwen-Chat</span> | 1.8B | 42.4 | 43.9 | 50.7 | 50.3 | 27.8 | 19.5 | 14.6 | 27.1 | 25.0 |
|  | 7B | 55.8 | 57.0 | 59.7 | 59.3 | 50.3 | 54.1 | 37.2 | 39.6 | 46.7 |
|  | 14B | 64.6 | **66.5** | 69.8 | **71.7** | **60.1** | 59.3 | **43.9** | 46.9 | **58.7** |

Table 5: **Performance of aligned models on widely-used benchmarks.** We report both zero-shot and few-shot performance of the models.

![](images/ecbc007b4b8809b436e1d8b3700385e17dcbb94b14e7398703b03b2b6352af0c.webp)

Figure 4: **Results of the human evaluation for chat models.** We compare Qwen-7B (SFT), Qwen-14B (SFT), Qwen-14B (RLHF), as well as GPT-4 against GPT-3.5. Each bar segment represents the percentage of wins, ties, and losses, from bottom to top. On average, the RLHF model outperforms the SFT model. The dataset consists of 300 Chinese instructions.

Despite this, we have reservations about the ability of traditional benchmark evaluation to accurately measure the performance and potential of chat models trained with alignment techniques in today’s landscape. The results mentioned earlier provide some evidence of our competitive standing, but we believe that it is crucial to develop new evaluation methods specifically tailored to aligned models.

We believe that human evaluation is crucial, which is why we have created a carefully curated dataset for this purpose. Our process involved collecting 300 instructions in Chinese that covered a wide range of topics, including knowledge, language understanding, creative writing, coding, and mathematics. To evaluate the performance of different models, we chose the SFT version of <span class="smallcaps">Qwen-Chat</span>-7B and the SFT and RLHF versions of <span class="smallcaps">Qwen-Chat</span>-14B, and added two strong baselines, GPT-3.5 and GPT-4[^4], for comparison. For each instruction, we asked three annotators to rank the model responses by the overall score of helpfulness, informativeness, validity, and other relevant factors. Our dataset and evaluation methodology provides a comprehensive and rigorous assessment of the capabilities of different language models in various domains.

Figure 4 illustrates the win rates of the various models. For each model, we report the percentage of wins, ties, and losses against GPT-3.5, with the segments of each bar from bottom to top representing these statistics. The experimental results clearly demonstrate that the RLHF model outperforms the SFT models by significant margins, indicating that RLHF can encourage the model to generate responses that are more preferred by humans. In terms of overall performance, we find that the RLHF model significantly outperforms the SFT models, falling behind GPT-4. This indicates the effectiveness of RLHF for aligning to human preference. To provide a more comprehensive understanding of the models’ performance, we include a case study with examples from different models in Appendix A.2.2. Nonetheless, it remains difficult to accurately capture the gap between our models and the proprietary models. As such, a more extensive and rigorous assessment is required for the chat models.

## 3.4 Tool Use, Code Interpreter, and Agent

| **Model** | **Params** | **Tool Selection (Acc.↑)** | **Tool Input (Rouge-L↑)** | **False Positive Error (%)↓** |
|:---|:--:|:--:|:--:|:--:|
| GPT-4 | \- | 95 | 90 | 15.0 |
| GPT-3.5 | \- | 85 | 88 | 75.0 |
| <span class="smallcaps">Qwen-Chat</span> | 1.8B | 92 | 89 | 19.3 |
|  | 7B | **98** | 91 | 7.3 |
|  | 14B | **98** | **93** | **2.4** |

Table 6: Performance of <span class="smallcaps">Qwen</span> on the in-house Chinese benchmark that evaluates its ability to use unseen tools via ReAct prompting.

| **Model** | **Params** | **Category** |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 3-6 |  | Math (%) | Visualization (%) | General (%) | All (%) |
| GPT-4 | \- | 91.9 | 85.9 | 82.8 | 86.8 |
| GPT-3.5 | \- | 89.2 | 65.0 | 74.1 | 72.9 |
| <span class="smallcaps">Llama 2-Chat</span> | 7B | 41.9 | 33.1 | 24.1 | 33.6 |
|  | 13B | 50.0 | 40.5 | 48.3 | 44.4 |
| <span class="smallcaps">Code LLaMA</span><span class="smallcaps">-Instruct</span> | 7B | 85.1 | 54.0 | 70.7 | 65.1 |
|  | 13B | 93.2 | 55.8 | 74.1 | 68.8 |
| InternLM-Chat | 7B v1.1 | 78.4 | 44.2 | 62.1 | 56.3 |
|  | 20B | 70.3 | 44.2 | 65.5 | 54.9 |
| <span class="smallcaps">Qwen-Chat</span> | 1.8B | 33.8 | 30.1 | 8.6 | 26.8 |
|  | 7B | 82.4 | 64.4 | 67.2 | 70.2 |
|  | 14B | 89.2 | 84.1 | 65.5 | 81.7 |

Table 7: The proportion of code generated by <span class="smallcaps">Qwen</span> that is executable on the in-house evaluation benchmark for Code Interpreter. This benchmark examines <span class="smallcaps">Qwen</span>’s coding proficiency in math problem solving, data visualization, and general purposes. <span class="smallcaps">Code LLaMA</span> underperforms on visualization tasks because it hallucinates non-existent columns solely based on CSV file names (see Figure 5).

| **Model** | **Params** | **Category** |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 3-6 |  | Math (%) | Vis.-Hard (%) | Vis.-Easy (%) | Vis.-All (%) |
| GPT-4 | \- | 82.8 | 66.7 | 60.8 | 63.8 |
| GPT-3.5 | \- | 47.3 | 33.3 | 55.7 | 44.2 |
| <span class="smallcaps">Llama 2-Chat</span> | 7B | 3.9 | 14.3 | 39.2 | 26.4 |
|  | 13B | 8.3 | 8.3 | 40.5 | 23.9 |
| <span class="smallcaps">Code LLaMA</span><span class="smallcaps">-Instruct</span> | 7B | 14.3 | 26.2 | 60.8 | 42.9 |
|  | 13B | 28.2 | 27.4 | 62.0 | 44.2 |
| InternLM-Chat | 7B v1.1 | 28.5 | 4.8 | 40.5 | 22.1 |
|  | 20B | 34.6 | 21.4 | 45.6 | 33.1 |
| <span class="smallcaps">Qwen-Chat</span> | 1.8B | 14.7 | 3.6 | 20.3 | 11.7 |
|  | 7B | 41.9 | 40.5 | 54.4 | 47.2 |
|  | 14B | 58.4 | 53.6 | 59.5 | 56.4 |

Table 8: Correctness of the final response on the in-house evaluation benchmark for Code Interpreter. Visualization-Hard tasks involve planning multiple steps, while Visualization-Easy tasks do not. Visualization-All measures both types of tasks. <span class="smallcaps">Code LLaMA</span> excels in performing Visualization-Easy tasks but tends to underperform in Visualization-Hard tasks, due to its inclination to hallucinate non-existent columns based on the name of a CSV file (see Figure 5).

| **Task** | **Model** | **Params** | **Metric** |  |  |
|:---|:---|:--:|:--:|:--:|:--:|
| 4-6 |  |  | Tool Selection $\uparrow$ | Tool Used $\uparrow$ | Code Correctness $\uparrow$ |
| Run Mode | GPT-4 | \- | 100 | 100 | 97.4 |
|  | GPT-3.5 | \- | 95.4 | 96.3 | 87.0 |
|  | Starcoder-Base | 15B | 86.1 | 87.0 | 68.9 |
|  | Starcoder | 15B | 87.0 | 88.0 | 68.9 |
|  | <span class="smallcaps">Qwen-Chat</span> | 1.8B | 85.2 | 84.3 | 61.1 |
|  |  | 7B | 87.0 | 87.0 | 71.5 |
|  |  | 14B | 93.5 | 94.4 | 87.0 |
| Chat Mode | GPT-4 | \- | 97.9 | 97.9 | 98.5 |
|  | GPT-3.5 | \- | 97.3 | 96.8 | 89.6 |
|  | Starcoder-Base | 15B | 97.9 | 97.9 | 91.1 |
|  | Starcoder | 15B | 97.9 | 97.9 | 89.6 |
|  | <span class="smallcaps">Qwen-Chat</span> | 1.8B | 93.6 | 93.6 | 73.2 |
|  |  | 7B | 94.7 | 94.7 | 85.1 |
|  |  | 14B | 97.9 | 97.9 | 95.5 |
|  |  |  |  |  |  |

Table 9: Results of <span class="smallcaps">Qwen</span>-Chat on the Hugging Face Agent benchmark.

The <span class="smallcaps">Qwen</span> models, which are designed to be versatile, have the remarkable ability to assist with (semi-)automating daily tasks by leveraging their skills in tool-use and planning. As such, they can serve as agents or copilots to help streamline various tasks. We explore <span class="smallcaps">Qwen</span>’s proficiency in the following areas:

- Utilizing unseen tools through ReAct prompting \[156\] (see Table 6).

- Using a Python code interpreter to enhance math reasoning, data analysis, and more (see Table 7 and Table 8).

- Functioning as an agent that accesses Hugging Face’s extensive collection of multimodal models while engaging with humans (see Table 9).

To enhance <span class="smallcaps">Qwen</span>’s capabilities as an agent or copilot, we employ the self-instruct \[143\] strategy for SFT. Specifically, we utilize the in-context learning capability of <span class="smallcaps">Qwen</span> for self-instruction. By providing a few examples, we can prompt <span class="smallcaps">Qwen</span> to generate more relevant queries and generate outputs that follow a specific format, such as ReAct \[156\]. We then apply rules and involve human annotators to filter out any noisy samples. Afterwards, the samples are incorporated into <span class="smallcaps">Qwen</span>’s training data, resulting in an updated version of <span class="smallcaps">Qwen</span> that is more dependable for self-instruction. We iterate through this process multiple times until we gather an ample number of samples that possess both exceptional quality and a wide range of diversity. As a result, our final collection consists of around 2000 high-quality samples.

During the finetuning process, we mix these high-quality samples with all the other general-purpose SFT samples, rather than introducing an additional training stage. By doing so, we are able to retain essential general-purpose capabilities that are also pertinent for constructing agent applications.

#### Using Tools via ReAct Prompting

We have created and made publicly available a benchmark for evaluating <span class="smallcaps">Qwen</span>’s ability to call plugins, tools, functions, or APIs using ReAct Prompting \[105\]. To ensure fair evaluation, we have excluded any plugins that were included in <span class="smallcaps">Qwen</span>’s training set from the evaluation set. The benchmark assesses the model’s accuracy in selecting the correct plugin from a pool of up to five candidates, as well as the plausibility of the parameters passed into the plugin and the frequency of false positives. In this evaluation, a false positive occurs when the model incorrectly invokes a plugin in response to a query, despite not being required to do so.

The results presented in Table 6 demonstrate that <span class="smallcaps">Qwen</span> consistently achieves higher accuracy in identifying the relevance of a query to the available tools as the model size increases. However, the table also highlights that beyond a certain point, there is little improvement in performance when it comes to selecting the appropriate tool and providing relevant arguments. This suggests that the current preliminary benchmark may be relatively easy and may require further enhancement in future iterations. It is worth noting that GPT-3.5 stands out as an exception, displaying suboptimal performance on this particular benchmark. This could potentially be attributed to the fact that the benchmark primarily focuses on the Chinese language, which may not align well with GPT-3.5’s capabilities. Additionally, we observe that GPT-3.5 tends to attempt to use at least one tool, even if the query cannot be effectively addressed by the provided tools.

#### Using Code Interpreter for Math Reasoning and Data Analysis

The Python code interpreter is widely regarded as a powerful tool for augmenting the capabilities of an LLM agent. It is worth investigating whether <span class="smallcaps">Qwen</span> can harness the full potential of this interpreter to enhance its performance in diverse domains, such as mathematical reasoning and data analysis. To facilitate this exploration, we have developed and made publicly available a benchmark that is specifically tailored for this purpose \[104\].

The benchmark encompasses three primary categories of tasks: math problem-solving, data visualization, and other general-purpose tasks like file post-processing and web crawling. Within the visualization tasks, we differentiate between two levels of difficulty. The easier level can be achieved by simply writing and executing a single code snippet without the need for advanced planning skills. However, the more challenging level requires strategic planning and executing multiple code snippets in a sequential manner. This is because the subsequent code must be written based on the output of the previous code. For example, an agent may need to examine the structure of a CSV file using one code snippet before proceeding to write and execute additional code to create a plot.

Regarding evaluation metrics, we consider both the executability and correctness of the generated code. To elaborate on the correctness metrics, for math problems, we measure accuracy by verifying if the ground truth numerical answer is present in both the code execution result and the final response. When it comes to data visualization, we assess accuracy by utilizing <span class="smallcaps">Qwen</span><span class="smallcaps">-VL</span> \[12\], a powerful multimodal language model. <span class="smallcaps">Qwen</span><span class="smallcaps">-VL</span> is capable of answering text questions paired with images, and we rely on it to confirm whether the image generated by the code fulfills the user’s request.

The results regarding executability and correctness are presented in Table 7 and Table 8, respectively. It is evident that <span class="smallcaps">Code LLaMA</span> generally outperforms <span class="smallcaps">Llama 2</span>, its generalist counterpart, which is not surprising since this benchmark specifically requires coding skills. However, it is worth noting that specialist models that are optimized for code synthesis do not necessarily outperform generalist models. This is due to the fact that this benchmark encompasses various skills beyond coding, such as abstracting math problems into equations, understanding language-specified constraints, and responding in the specified format such as ReAct. Notably, <span class="smallcaps">Qwen-7B-Chat</span> and <span class="smallcaps">Qwen-14B-Chat</span> surpass all other open-source alternatives of similar scale significantly, despite being generalist models.

#### Serving as a Hugging Face Agent

Hugging Face provides a framework called the Hugging Face Agent or Transformers Agent \[62\], which empowers LLM agents with a curated set of multimodal tools, including speech recognition and image synthesis. This framework allows an LLM agent to interact with humans, interpret natural language commands, and employ the provided tools as needed.

To evaluate <span class="smallcaps">Qwen</span>’s effectiveness as a Hugging Face agent, we utilized the evaluation benchmarks offered by Hugging Face. The results are presented in Table 9. The evaluation results reveal that <span class="smallcaps">Qwen</span> performs quite well in comparison to other open-source alternatives, only slightly behind the proprietary GPT-4, demonstrating <span class="smallcaps">Qwen</span>’s competitive capabilities.

# 4 <span class="smallcaps">Code-Qwen</span>: Specialized Model for Coding

Training on domain-specific data has been shown to be highly effective, particularly in the case of code pretraining and finetuning. A language model that has been reinforced with training on code data can serve as a valuable tool for coding, debugging, and interpretation, among other tasks. In this work, we have developed a series of generalist models using pretraining and alignment techniques. Building on this foundation, we have created domain-specific models for coding by leveraging the base language models of <span class="smallcaps">Qwen</span>, including continued pretrained model, <span class="smallcaps">Code-Qwen</span> and supervised finetuned model, <span class="smallcaps">Code-Qwen-Chat</span>. Both models have 14 billion and 7 billion parameters versions.

## 4.1 Code Pretraining

We believe that relying solely on code data for pretraining can result in a significant loss of the ability to function as a versatile assistant. Unlike previous approaches that focused solely on pretraining on code data \[79, 78\], we take a different approach \[112\] by starting with our base models <span class="smallcaps">Qwen</span> trained on a combination of text and code data, and then continuing to pretrain on the code data. We continue to pretrain the models on a total of around 90 billion tokens. During the pre-training phase, we initialize the model using the base language models <span class="smallcaps">Qwen</span>. Many applications that rely on specialized models for coding may encounter lengthy contextual scenarios, such as tool usage and code interpretation, as mentioned in Section 3.4. To address this issue, we train our models with context lengths of up to 8192. Similar to base model training in Section 2.4, we employ Flash Attention \[39\] in the attention modules, and adopt the standard optimizer AdamW \[69, 87\], setting $\beta_{1} = 0.9$, $\beta_{2} = 0.95$, and $\epsilon = 10^{-8}$. We set the learning rate as $6.0 \times 10^{-5}$ for <span class="smallcaps">Code-Qwen-14B</span>  and $3.0 \times 10^{-5}$ for <span class="smallcaps">Code-Qwen-7B</span>, with $3\%$ warm up iterations and no learning rate decays.

## 4.2 Code Supervised Fine-Tuning

After conducting a series of empirical experiments, we have determined that the multi-stage SFT strategy yields the best performance compared to other methods. In the supervised fine-tuning stage, the model <span class="smallcaps">Code-Qwen-Chat</span> initialized by the code foundation model <span class="smallcaps">Code-Qwen</span> are optimized by the AdamW \[69, 87\] optimizer ($\beta_{1} = 0.9$, $\beta_{2} = 0.95$, $\epsilon = 10^{-8}$) with a learning rate of $2.0 \times 10^{-6}$ and $1.0 \times 10^{-5}$ for the 14B and 7B model respectively. The learning rate increases to the peaking value with the cosine learning rate schedule ($3\%$ warm-up steps) and then remains constant.

## 4.3 Evaluation

|  |  |  |  |
|:---|:--:|:--:|:--:|
| **Model** | **Params** | **HumanEval** | **MBPP** |
| *Proprietary models* |  |  |  |
| PaLM | 540B | 26.2 | 36.8 |
| PaLM-Coder | 540B | 36.0 | 47.0 |
| PaLM 2-S | \- | 37.6 | 50.0 |
| Code-Cushman-001 | \- | 33.5 | 45.9 |
| Code-Davinci-002 | \- | 47.0 | 58.1 |
| GPT-3.5 | \- | 73.2 | \- |
| GPT-4 | \- | 86.6 | \- |
| *Open-source models* |  |  |  |
| <span class="smallcaps">Llama 2</span> | 7B | 12.2 | 20.8 |
|  | 13B | 20.1 | 27.6 |
|  | <span style="color: gray">34B</span> | <span style="color: gray">22.6</span> | <span style="color: gray">33.8</span> |
|  | <span style="color: gray">70B</span> | <span style="color: gray">30.5</span> | <span style="color: gray">45.4</span> |
| CodeGen-Multi | 16B | 18.3 | 20.9 |
| CodeGen-Mono | 16B | 29.3 | 35.3 |
| CodeGeeX2 | 6B | 35.9 | \- |
| StarCoder-Prompted | 15B | 40.8 | 49.5 |
| CodeT5+ | 16B | 30.9 | \- |
| InstructCodeT5+ | 16B | 35.0 | \- |
| <span class="smallcaps">Code LLaMA</span> | 7B | 33.5 | 41.4 |
|  | 13B | 36.0 | 47.0 |
|  | <span style="color: gray">34B</span> | <span style="color: gray">48.8</span> | <span style="color: gray">55.0</span> |
| <span class="smallcaps">Code Llama-Instruct</span> | 7B | 34.8 | 44.4 |
|  | 13B | 42.7 | 49.4 |
|  | <span style="color: gray">34B</span> | <span style="color: gray">41.5</span> | <span style="color: gray">57.0</span> |
| <span class="smallcaps">Code Llama-Python</span> | 7B | 38.4 | 47.6 |
|  | 13B | 43.3 | 49.0 |
|  | <span style="color: gray">34B</span> | <span style="color: gray">53.7</span> | <span style="color: gray">56.2</span> |
| <span style="color: gray"><span class="smallcaps">Unnatural Code Llama</span></span> | <span style="color: gray">34B</span> | <span style="color: gray">62.2</span> | <span style="color: gray">61.2</span> |
| WizardCoder-Python | 13B | 64.0 | **55.6** |
|  | <span style="color: gray">34B</span> | <span style="color: gray">73.2</span> | <span style="color: gray">61.2</span> |
| <span class="smallcaps">Qwen-Chat</span> | 7B | 37.2 | 35.8 |
|  | 14B | 43.9 | 46.4 |
| <span class="smallcaps">Code-Qwen</span> | 7B | 40.2 | 41.8 |
|  | 14B | 45.1 | 51.4 |
| <span class="smallcaps">Code-Qwen-Chat</span> | 7B | 43.3 | 44.2 |
|  | 14B | **66.4** | 52.4 |
|  |  |  |  |

Table 10: Results of pass@1 (%) on HumanEval and MBPP. Most scores are retrieved from the papers of StarCoder \[78\], CodeT5+ \[145\], WizardCoder \[90\] and <span class="smallcaps">Code LLaMA</span> \[112\].

| **Model** | **Params** | **Programming Language** |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-9 |  | Python | JavaScript | Java | Go | C++ | Rust | Avg. |
| *Proprietary models* |  |  |  |  |  |  |  |  |
| GPT-4 | \- | 86.6 | 82.9 | 81.7 | 72.6 | 78.7 | 67.1 | 78.3 |
| *Open-source models* |  |  |  |  |  |  |  |  |
| InstructCodeT5+ | 16B | 37.0 | 18.9 | 17.4 | 9.5 | 19.8 | 0.3 | 17.1 |
| StarChat-$\beta$ | 15B | 33.5 | 31.4 | 26.7 | 25.5 | 26.6 | 14.0 | 26.3 |
| StarCoder | 15B | 33.6 | 30.8 | 30.2 | 17.6 | 31.6 | 21.8 | 27.6 |
| CodeGeeX2 | 6B | 35.9 | 32.2 | 30.8 | 22.5 | 29.3 | 18.1 | 28.1 |
| <span class="smallcaps">OctoGeeX</span> | 6B | 44.7 | 33.8 | 36.9 | 21.9 | 32.3 | 15.7 | 30.9 |
| <span class="smallcaps">OctoCoder</span> | 15B | 46.2 | 39.2 | 38.2 | 30.4 | 35.6 | 23.4 | 35.5 |
| WizardCoder | 15B | 59.8 | 49.5 | 36.1 | 36.4 | 40.9 | 20.2 | 40.5 |
| <span class="smallcaps">Qwen-Chat</span> | 7B | 37.2 | 23.2 | 32.9 | 20.7 | 22.0 | 9.1 | 24.2 |
|  | 14B | 43.9 | 38.4 | 42.7 | 34.1 | 24.4 | 18.9 | 33.7 |
| <span class="smallcaps">Code-Qwen</span> | 7B | 40.2 | 40.4 | 40.2 | 26.2 | 20.7 | 15.8 | 30.6 |
|  | 14B | 45.1 | 51.8 | 57.3 | 39.6 | 18.2 | 20.7 | 38.8 |
| <span class="smallcaps">Code-Qwen-Chat</span> | 7B | 43.3 | 41.5 | 49.4 | 29.3 | 32.9 | 20.1 | 36.1 |
|  | 14B | **66.4** | **58.5** | **56.1** | **47.6** | **54.2** | **28.7** | **51.9** |
|  |  |  |  |  |  |  |  |  |

Table 11: **Zero-shot pass@1 (%) performance on the <span class="smallcaps">HumanEvalPack</span> (synthesize) benchmark.** The baseline results are partly from <span class="smallcaps">OctoPack</span> \[93\].

Our <span class="smallcaps">Code-Qwen</span> models have been compared with both proprietary and open-source language models, as shown in Tables 10 and 11. These tables present the results of our evaluation on the test sets of Humaneval \[22\], MBPP \[8\], and the multi-lingual code generation benchmark <span class="smallcaps">HumanEvalPack</span> \[93\]. The comparison is based on the pass@1 performance of the models on these benchmark datasets. The results of this comparison are clearly demonstrated in Tables 10 and 11.

Our analysis reveals that specialized models, specifically <span class="smallcaps">Code-Qwen</span> and <span class="smallcaps">Code-Qwen-Chat</span>, significantly outperform previous baselines with similar parameter counts, such as <span class="smallcaps">OctoGeeX</span> \[93\], InstructCodeT5+ \[145\], and CodeGeeX2 \[168\]. In fact, these models even rival the performance of larger models like Starcoder \[78\].

When compared to some of the extremely large-scale closed-source models, <span class="smallcaps">Code-Qwen</span> and <span class="smallcaps">Code-Qwen-Chat</span> demonstrate clear advantages in terms of pass@1. However, it is important to note that these models fall behind the state-of-the-art methods, such as GPT-4, in general. Nonetheless, with the continued scaling of both model size and data size, we believe that this gap can be narrowed in the near future.

It is crucial to emphasize that the evaluations mentioned previously are insufficient for grasping the full extent of the strengths and weaknesses of the models. In our opinion, it is necessary to develop more rigorous tests to enable us to accurately assess our relative performance in comparison to GPT-4.

# 5 <span class="smallcaps">Math-Qwen</span>: Specialized Model for Mathematics Reasoning

| **Model** | **Params** | **GSM8K** | **MATH** | **Math401** | **Math23K** |
|:---|:--:|:--:|:--:|:--:|:--:|
| *Proprietary models* |  |  |  |  |  |
| GPT-4 | \- | **92.0** | **42.5** | 83.5 | 74.0 |
| GPT-3.5 | \- | 80.8 | 34.1 | 75.1 | 60.0 |
| Minerva | 8B | 16.2 | 14.1 | \- | \- |
|  | 62B | 52.4 | 27.6 | \- | \- |
|  | 540B | 58.8 | 33.6 | \- | \- |
| *Open-source models* |  |  |  |  |  |
| LLaMA-1 RFT | 7B | 46.5 | 5.2 | \- | \- |
|  | 13B | 52.1 | 5.1 | \- | \- |
| WizardMath | 7B | 54.9 | 10.7 | \- | \- |
|  | 13B | 63.9 | 14.0 | \- | \- |
|  | <span style="color: gray">70B</span> | <span style="color: gray">81.6</span> | <span style="color: gray">22.7</span> | <span style="color: gray">-</span> | <span style="color: gray">-</span> |
| GAIRMath-Abel | 7B | 59.7 | 13.0 | \- | \- |
|  | 13B | 66.4 | 17.3 | \- | \- |
|  | <span style="color: gray">70B</span> | <span style="color: gray">83.6</span> | <span style="color: gray">28.3</span> | <span style="color: gray">-</span> | <span style="color: gray">-</span> |
| <span class="smallcaps">Qwen-Chat</span> | 7B | 50.3 | 6.8 | 57.4 | 51.2 |
|  | 14B | 60.1 | 18.4 | 70.1 | 67.0 |
| <span class="smallcaps">Math-Qwen-Chat</span> | 7B | 62.5 | 17.2 | 80.8 | 75.4 |
|  | 14B | 69.8 | 24.2 | **85.0** | **78.4** |
|  |  |  |  |  |  |

Table 12: **Results of models on mathematical reasoning**. We report the accuracy of <span class="smallcaps">Qwen</span> for all benchmarks using greedy decoding. For MATH, we are reporting <span class="smallcaps">Qwen</span>’s performances on the test set from \[80\].

We have created a mathematics-specialized model series called <span class="smallcaps">Math-Qwen-Chat</span>, which is built on top of the <span class="smallcaps">Qwen</span> pretrained language models. Specifically, we have developed assistant models that are specifically designed to excel in arithmetic and mathematics and are aligned with human behavior. We are releasing two versions of this model series, <span class="smallcaps">Math-Qwen-14B-Chat</span> and <span class="smallcaps">Math-Qwen-7B-Chat</span>, which have 14 billion and 7 billion parameters, respectively.

## 5.1 Training

We carry out math SFT on our augmented math instructional dataset for mathematics reasoning, and therefore we obtain the chat model, <span class="smallcaps">Math-Qwen-Chat</span>, directly. Owing to shorter average lengths of the math SFT data, we use a sequence length of 1024 for faster training. Most user inputs in the math SFT dataset are examination questions, and it is easy for the model to predict the input format and it is meaningless for the model to predict the input condition and numbers which could be random. Thus, we mask the inputs of the system and user to avoid loss computation on them and find masking them accelerates the convergence during our preliminary experiments. For optimization, we use the AdamW optimizer with the same hyperparameters of SFT except that we use a peak learning rate of $2 \times 10^{-5}$ and a training step of 50000.

## 5.2 Evaluation

We evaluate models on the test sets of GSM8K (Grade school math) \[35\], MATH (Challenging competition math problems) \[55\], Math401 (Arithmetic ability) \[160\], and Math23K (Chinese grade school math) \[141\]. We compare <span class="smallcaps">Math-Qwen-Chat</span> with proprietary models ChatGPT and Minerva \[74\] and open-sourced math-specialized model RFT \[159\], WizardMath \[89\], and GAIRMath-Abel \[26\] in Table 12. <span class="smallcaps">Math-Qwen-Chat</span> models show better math reasoning and arithmetic abilities compared to open-sourced models and <span class="smallcaps">Qwen-Chat</span> models of similar sizes. Compared to proprietary models, <span class="smallcaps">Math-Qwen-7B-Chat</span> outperforms Minerva-8B in MATH. <span class="smallcaps">Math-Qwen-14B-Chat</span> is chasing Minerva-62B and GPT-3.5 in GSM8K and MATH and delivers better performance on arithmetic ability and Chinese math problems.

# 6 Related Work

## 6.1 Large Language Models

The excitement of LLM began with the introduction of the Transformer architecture \[138\], which was then applied to pretraining large-scale data by researchers such as Radford et al. et al. \[106, 43, 84\]. These efforts led to significant success in transfer learning, with model sizes growing from 100 million to over 10 billion parameters \[109, 120\].

In 2020, the release of GPT-3, a massive language model that is 10 times larger than T5, demonstrated the incredible potential of few-shot and zero-shot learning through prompt engineering and in-context learning, and later chain-of-thought prompting \[148\]. This success has led to a number of studies exploring the possibilities of further scaling these models \[115, 166, 47, 164, 73, 49, 46, 17, 107, 56, 30, 135\]. As a result, the community has come to view these large language models as essential foundations for downstream models \[19\].

The birth of ChatGPT \[96\] and the subsequent launch of GPT-4 \[98\] marked two historic moments in the field of artificial intelligence, demonstrating that large language models (LLMs) can serve as effective AI assistants capable of communicating with humans. These events have sparked interests among researchers and developers in building language models that are aligned with human values and potentially even capable of achieving artificial general intelligence (AGI) \[3, 4, 5\].

One notable development in this area is the emergence of open-source LLMs, specifically LLaMA \[136\] and <span class="smallcaps">Llama 2</span> \[137\], which have been recognized as the most powerful open-source language models ever created. This has led to a surge of activity in the open-source community \[149\], with a series of large language models being developed collaboratively to build upon this progress \[91, 2, 21, 154, 65\].

## 6.2 Alignment

The community was impressed by the surprising effectiveness of alignment on LLMs. Previously, LLMs without alignment often struggle with issues such as repetitive generation, hallucination, and deviation from human preferences. Since 2021, researchers have been diligently working on developing methods to enhance the performance of LLMs in downstream tasks \[146, 113, 86, 32, 92\]. Furthermore, researchers have been actively exploring ways to align LLMs with human instructions \[100, 7, 13, 14\]. One major challenge in alignment research is the difficulty of collecting data. While OpenAI has utilized its platform to gather human prompts or instructions, it is not feasible for others to collect such data.

However, there has been some progress in this area, such as the self-instruct approach proposed in \[143\]. This innovative work offers a potential solution to the data collection problem in alignment research. As a result, there has been a surge in open-source chat data, including Alpaca \[133\], MOSS \[128\], Dolly \[37\], Evol-Instruct \[151\], and others \[129, 150, 152, 25, 44, 67, 155\]. Similarly, there has been an increase in open-source chat models, such as Alpaca \[133\], Vicuna \[29\], Guanaco \[42\], MOSS \[128\], WizardLM \[151\], and others \[152, 25, 44, 142\].

To train an effective chat model, available solutions are mostly based on SFT and RLHF \[100\]. While SFT is similar to pretraining, it focuses on instruction following using the aforementioned data. However, for many developers, the limited memory capacity is a major obstacle to further research in SFT. As a result, parameter-efficient tuning methods, such as LoRA \[59\] and Q-LoRA \[42\], have gained popularity in the community. LoRA tunes only low-rank adapters, while Q-LoRA builds on LoRA and utilizes 4-bit quantized LLMs and paged attention \[41, 50, 71\]. In terms of RLHF, recent methods such as PPO \[117, 137\] have been adopted, but there are also alternative techniques aimed at addressing the complexity of optimization, such as RRHF \[161\], DPO \[108\], and PRO \[122\]. Despite the ongoing debate about the effectiveness of RLHF, more evidence is needed to understand how it enhances the intelligence of LLMs and what potential drawbacks it may have.

## 6.3 Tool Use and Agents

LLM’s planning function allows for the invocation of tools, such as APIs or agent capabilities, through in-context learning, as demonstrated by Schick et al. \[116\]. Yao et al. \[156\] introduced ReAct, a generation format that enables the model to generate thoughts on which tool to use, accept input from API observations, and generate a response. GPT-3.5 and GPT-4, when prompted with few shots, have shown consistent and impressive performance. In addition to tool usage, LLMs can utilize external memory sources like knowledge bases \[58, 170\] or search engines \[94, 83\] to generate more accurate and informative answers. This has led to the popularity of frameworks like LangChain \[72\]. The research on LLMs for tool use has also sparked interest in building agents with LLM capabilities, such as agents that can call different AI models \[119, 75\], embodied lifelong learning or multimodal agents \[139, 45\], and multiple agents interacting with each other and even building a micro-society \[24, 76, 153, 57\].

## 6.4 LLM for Coding

Previous research has demonstrated that LLMs possess remarkable capabilities in code understanding and generation, particularly those with massive numbers of parameters \[30, 3, 107, 56\]. Moreover, several LLMs have been pre-trained, continued pre-trained, or fine-tuned on coding-related data, which has resulted in significantly improved performance compared to general-purpose LLMs. These models include Codex \[22\], AlphaCode \[79\], SantaCoder \[1\], Starcoder-Base \[78\], InCoder \[51\], CodeT5 \[144\], CodeGeeX \[168\], and <span class="smallcaps">Code LLaMA</span> \[112\]. In addition to these models, recent studies have focused on developing specialized alignment techniques for coding, such as Code Llama-Instruct \[112\] and StarCoder \[78\]. These models can assist developers in various code-related tasks, including code generation \[22, 8\], code completion \[165\], code translation \[131\], bug fixing \[93\], code refinement \[85\], and code question answering \[81\]. In a word, LLMs have the potential to revolutionize the field of coding by providing developers with powerful tools for code comprehension, generation, and related tasks.

## 6.5 LLM for Mathematics

LLMs with a certain model scale have been found to possess the ability to perform mathematical reasoning \[147, 130\]. In order to encourage LLMs to achieve better performance on math-related tasks, researchers have employed techniques such as chain-of-thought prompting \[148\] and scratchpad \[95\], which have shown promising results. Additionally, self-consistency \[140\] and least-to-most prompting \[171\] have further improved the performance of these models on these tasks. However, prompt engineering is a time-consuming process that requires a lot of trial and error, and it is still difficult for LLMs to consistently perform well or achieve satisfactory results in solving mathematical problems. Moreover, simply scaling the data and model size is not an efficient way to improve a model’s mathematical reasoning abilities. Instead, pretraining on math-related corpora has been shown to consistently enhance these capabilities \[55, 74, 134, 80\]. Additionally, fine-tuning on math-related instruction-following datasets \[121, 159, 89, 162, 26, 158\], has also been effective and more cost-effective than math-specific pretraining. Despite their limitations in terms of accuracy, LLMs still have significant potential to assist users with practical mathematical problems. There is ample scope for further development in this area.

# 7 Conclusion

In this report, we present the <span class="smallcaps">Qwen</span> series of large language models, which showcase the latest advancements in natural language processing. With 14B, 7B, and 1.8B parameters, these models have been pre-trained on massive amounts of data, including trillions of tokens, and fine-tuned using cutting-edge techniques such as SFT and RLHF. Additionally, the <span class="smallcaps">Qwen</span> series includes specialized models for coding and mathematics, such as <span class="smallcaps">Code-Qwen</span>, <span class="smallcaps">Code-Qwen-Chat</span>, and <span class="smallcaps">Math-Qwen-Chat</span>, which have been trained on domain-specific data to excel in their respective fields. Our results demonstrate that the <span class="smallcaps">Qwen</span> series is competitive with existing open-source models and even matches the performance of some proprietary models on comprehensive benchmarks and human evaluation.

We believe that the open access of <span class="smallcaps">Qwen</span> will foster collaboration and innovation within the community, enabling researchers and developers to build upon our work and push the boundaries of what is possible with language models. By providing these models to the public, we hope to inspire new research and applications that will further advance the field and contribute to our understanding of the variables and techniques introduced in realistic settings. In a nutshell, the <span class="smallcaps">Qwen</span> series represents a major milestone in our development of large language models, and we are excited to see how it will be used to drive progress and innovation in the years to come.

## References

[1] Loubna Ben Allal, Raymond Li, Denis Kocetkov, Chenghao Mou, Christopher Akiki, Carlos Munoz Ferrandis, Niklas Muennighoff, Mayank Mishra, Alex Gu, Manan Dey, et al. : Don’t reach for the stars! *arXiv preprint arXiv:2301.03988*, 2023.

[2] Ebtesam Almazrouei, Hamza Alobeidli, Abdulaziz Alshamsi, Alessandro Cappelli, Ruxandra Cojocaru, Merouane Debbah, Etienne Goffinet, Daniel Heslow, Julien Launay, Quentin Malartic, Badreddine Noune, Baptiste Pannier, and Guilherme Penedo. : An open large language model with state-of-the-art performance, 2023.

[3] Rohan Anil, Andrew M Dai, Orhan Firat, Melvin Johnson, Dmitry Lepikhin, Alexandre Passos, Siamak Shakeri, Emanuel Taropa, Paige Bailey, Zhifeng Chen, et al. 2 technical report. *arXiv preprint arXiv:2305.10403*, 2023.

[4] Anthropic. Introducing Claude, 2023. URL <https://www.anthropic.com/index/introducing-claude>.

[5] Anthropic. Claude 2. Technical report, Anthropic, 2023. URL <https://www-files.anthropic.com/production/images/Model-Card-Claude-2.pdf>.

[6] Vamsi Aribandi, Yi Tay, Tal Schuster, Jinfeng Rao, Huaixiu Steven Zheng, Sanket Vaibhav Mehta, Honglei Zhuang, Vinh Q Tran, Dara Bahri, Jianmo Ni, et al. : Towards extreme multi-task scaling for transfer learning. *arXiv preprint arXiv:2111.10952*, 2021.

[7] Amanda Askell, Yuntao Bai, Anna Chen, Dawn Drain, Deep Ganguli, Tom Henighan, Andy Jones, Nicholas Joseph, Ben Mann, Nova DasSarma, et al. A general language assistant as a laboratory for alignment. *arXiv preprint arXiv:2112.00861*, 2021.

[8] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, et al. Program synthesis with large language models. *arXiv preprint arXiv:2108.07732*, 2021.

[9] AutoGPT. : The heart of the open-source agent ecosystem, 2023. URL <https://github.com/Significant-Gravitas/Auto-GPT>.

[10] Lei Jimmy Ba, Jamie Ryan Kiros, and Geoffrey E. Hinton. Layer normalization. *CoRR*, abs/1607.06450, 2016. URL <http://arxiv.org/abs/1607.06450>.

[11] Jinze Bai, Rui Men, Hao Yang, Xuancheng Ren, Kai Dang, Yichang Zhang, Xiaohuan Zhou, Peng Wang, Sinan Tan, An Yang andf Zeyu Cui, Yu Han, Shuai Bai, Wenbin Ge, Jianxin Ma, Junyang Lin, Jingren Zhou, and Chang Zhou. : A multi-modal multi-task learning system for building generalist models. *CoRR*, abs/2212.04408, 2022. . URL <https://doi.org/10.48550/arXiv.2212.04408>.

[12] Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, and Jingren Zhou. : A versatile vision-language model for understanding, localization, text reading, and beyond. *CoRR*, abs/2308.12966, 2023. . URL <https://doi.org/10.48550/arXiv.2308.12966>.

[13] Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, Dawn Drain, Stanislav Fort, Deep Ganguli, Tom Henighan, et al. Training a helpful and harmless assistant with reinforcement learning from human feedback. *arXiv preprint arXiv:2204.05862*, 2022.

[14] Yuntao Bai, Saurav Kadavath, Sandipan Kundu, Amanda Askell, Jackson Kernion, Andy Jones, Anna Chen, Anna Goldie, Azalia Mirhoseini, Cameron McKinnon, et al. Constitutional AI: Harmlessness from AI feedback. *arXiv preprint arXiv:2212.08073*, 2022.

[15] Iz Beltagy, Matthew E Peters, and Arman Cohan. Longformer: The long-document transformer. *arXiv preprint arXiv:2004.05150*, 2020.

[16] Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. reasoning about physical commonsense in natural language. In *The Thirty-Fourth AAAI Conference on Artificial Intelligence, AAAI 2020, The Thirty-Second Innovative Applications of Artificial Intelligence Conference, IAAI 2020, The Tenth AAAI Symposium on Educational Advances in Artificial Intelligence, EAAI 2020, New York, NY, USA, February 7-12, 2020*, pp. 7432–7439. AAAI Press, 2020. . URL <https://doi.org/10.1609/aaai.v34i05.6239>.

[17] Sid Black, Stella Biderman, Eric Hallahan, Quentin Anthony, Leo Gao, Laurence Golding, Horace He, Connor Leahy, Kyle McDonell, Jason Phang, et al. : An open-source autoregressive language model. *arXiv preprint arXiv:2204.06745*, 2022.

[18] bloc97. -aware scaled RoPE allows LLaMA models to have extended (8k+) context size without any fine-tuning and minimal perplexity degradation., 2023. URL <https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/>.

[19] Rishi Bommasani, Drew A Hudson, Ehsan Adeli, Russ Altman, Simran Arora, Sydney von Arx, Michael S Bernstein, Jeannette Bohg, Antoine Bosselut, Emma Brunskill, et al. On the opportunities and risks of foundation models. *arXiv preprint arXiv:2108.07258*, 2021.

[20] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. *Advances in neural information processing systems*, 33: 1877–1901, 2020.

[21] ChatGLM2 Team. : An open bilingual chat LLM, 2023. URL <https://github.com/THUDM/ChatGLM2-6B>.

[22] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Pondé de Oliveira Pinto, Jared Kaplan, Harrison Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Joshua Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. Evaluating large language models trained on code. *CoRR*, abs/2107.03374, 2021. URL <https://arxiv.org/abs/2107.03374>.

[23] Shouyuan Chen, Sherman Wong, Liangjian Chen, and Yuandong Tian. Extending context window of large language models via positional interpolation. *arXiv preprint arXiv:2306.15595*, 2023.

[24] Weize Chen, Yusheng Su, Jingwei Zuo, Cheng Yang, Chenfei Yuan, Chen Qian, Chi-Min Chan, Yujia Qin, Yaxi Lu, Ruobing Xie, et al. Agentverse: Facilitating multi-agent collaboration and exploring emergent behaviors in agents. *arXiv preprint arXiv:2308.10848*, 2023.

[25] Zhihong Chen, Feng Jiang, Junying Chen, Tiannan Wang, Fei Yu, Guiming Chen, Hongbo Zhang, Juhao Liang, Chen Zhang, Zhiyi Zhang, et al. Phoenix: Democratizing ChatGPT across languages. *arXiv preprint arXiv:2304.10453*, 2023.

[26] Ethan Chern, Haoyang Zou, Xuefeng Li, Jiewen Hu, Kehua Feng, Junlong Li, and Pengfei Liu. Generative ai for math: Abel. <https://github.com/GAIR-NLP/abel>, 2023.

[27] I Chern, Steffi Chern, Shiqi Chen, Weizhe Yuan, Kehua Feng, Chunting Zhou, Junxian He, Graham Neubig, Pengfei Liu, et al. Factool: Factuality detection in generative ai–a tool augmented framework for multi-task and multi-domain scenarios. *arXiv preprint arXiv:2307.13528*, 2023.

[28] David Chiang and Peter Cholak. Overcoming a theoretical limitation of self-attention. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 7654–7664, 2022.

[29] Wei-Lin Chiang, Zhuohan Li, Zi Lin, Ying Sheng, Zhanghao Wu, Hao Zhang, Lianmin Zheng, Siyuan Zhuang, Yonghao Zhuang, Joseph E. Gonzalez, Ion Stoica, and Eric P. Xing. Vicuna: An open-source chatbot impressing GPT-4 with 90%\* ChatGPT quality, March 2023. URL <https://lmsys.org/blog/2023-03-30-vicuna/>.

[30] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. : Scaling language modeling with pathways. *arXiv preprint arXiv:2204.02311*, 2022.

[31] Paul F. Christiano, Jan Leike, Tom B. Brown, Miljan Martic, Shane Legg, and Dario Amodei. Deep reinforcement learning from human preferences. In Isabelle Guyon, Ulrike von Luxburg, Samy Bengio, Hanna M. Wallach, Rob Fergus, S. V. N. Vishwanathan, and Roman Garnett (eds.), *Advances in Neural Information Processing Systems 30: Annual Conference on Neural Information Processing Systems 2017, December 4-9, 2017, Long Beach, CA, USA*, pp. 4299–4307, 2017. URL <https://proceedings.neurips.cc/paper/2017/hash/d5e2c0adad503c91f91df240d0cd4e49-Abstract.html>.

[32] Hyung Won Chung, Le Hou, Shayne Longpre, Barret Zoph, Yi Tay, William Fedus, Eric Li, Xuezhi Wang, Mostafa Dehghani, Siddhartha Brahma, et al. Scaling instruction-finetuned language models. *arXiv preprint arXiv:2210.11416*, 2022.

[33] Christopher Clark, Kenton Lee, Ming-Wei Chang, Tom Kwiatkowski, Michael Collins, and Kristina Toutanova. Boolq: Exploring the surprising difficulty of natural yes/no questions. In Jill Burstein, Christy Doran, and Thamar Solorio (eds.), *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, NAACL-HLT 2019, Minneapolis, MN, USA, June 2-7, 2019, Volume 1 (Long and Short Papers)*, pp. 2924–2936. Association for Computational Linguistics, 2019. . URL <https://doi.org/10.18653/v1/n19-1300>.

[34] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the AI2 reasoning challenge. *CoRR*, abs/1803.05457, 2018. URL <http://arxiv.org/abs/1803.05457>.

[35] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

[36] Alexis Conneau, Kartikay Khandelwal, Naman Goyal, Vishrav Chaudhary, Guillaume Wenzek, Francisco Guzmán, Edouard Grave, Myle Ott, Luke Zettlemoyer, and Veselin Stoyanov. Unsupervised cross-lingual representation learning at scale. *arXiv preprint arXiv:1911.02116*, 2019.

[37] Mike Conover, Matt Hayes, Ankit Mathur, Jianwei Xie, Jun Wan, Sam Shah, Ali Ghodsi, Patrick Wendell, Matei Zaharia, and Reynold Xin. Free Dolly: Introducing the world’s first truly open instruction-tuned LLM, 2023. URL <https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm>.

[38] Wenliang Dai, Junnan Li, Dongxu Li, Anthony Meng, Huat Tiong, Junqi Zhao, Weisheng Wang, Boyang Li, Pascale Fung, and Steven Hoi. : Towards general-purpose vision-language models with instruction tuning. *arXiv preprint arXiv:2305.06500*, 2023.

[39] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. : Fast and memory-efficient exact attention with io-awareness. In *NeurIPS*, 2022. URL <http://papers.nips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html>.

[40] Yann N Dauphin, Angela Fan, Michael Auli, and David Grangier. Language modeling with gated convolutional networks. In *International conference on machine learning*, pp. 933–941. PMLR, 2017.

[41] Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. : 8-bit matrix multiplication for transformers at scale. *arXiv preprint arXiv:2208.07339*, 2022.

[42] Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. : Efficient finetuning of quantized LLMs. *arXiv preprint arXiv:2305.14314*, 2023.

[43] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. : Pre-training of deep bidirectional transformers for language understanding. *arXiv preprint arXiv:1810.04805*, 2018.

[44] Ning Ding, Yulin Chen, Bokai Xu, Yujia Qin, Zhi Zheng, Shengding Hu, Zhiyuan Liu, Maosong Sun, and Bowen Zhou. Enhancing chat language models by scaling high-quality instructional conversations. *arXiv preprint arXiv:2305.14233*, 2023.

[45] Danny Driess, Fei Xia, Mehdi SM Sajjadi, Corey Lynch, Aakanksha Chowdhery, Brian Ichter, Ayzaan Wahid, Jonathan Tompson, Quan Vuong, Tianhe Yu, et al. Palm-e: An embodied multimodal language model. *arXiv preprint arXiv:2303.03378*, 2023.

[46] Nan Du, Yanping Huang, Andrew M Dai, Simon Tong, Dmitry Lepikhin, Yuanzhong Xu, Maxim Krikun, Yanqi Zhou, Adams Wei Yu, Orhan Firat, et al. : Efficient scaling of language models with mixture-of-experts. In *International Conference on Machine Learning*, pp. 5547–5569. PMLR, 2022.

[47] Zhengxiao Du, Yujie Qian, Xiao Liu, Ming Ding, Jiezhong Qiu, Zhilin Yang, and Jie Tang. : General language model pretraining with autoregressive blank infilling. *arXiv preprint arXiv:2103.10360*, 2021.

[48] Kawin Ethayarajh, Yejin Choi, and Swabha Swayamdipta. Understanding dataset difficulty with $\mathcal{V}$-usable information. In Kamalika Chaudhuri, Stefanie Jegelka, Le Song, Csaba Szepesvari, Gang Niu, and Sivan Sabato (eds.), *Proceedings of the 39th International Conference on Machine Learning*, volume 162 of *Proceedings of Machine Learning Research*, pp. 5988–6008. PMLR, 17–23 Jul 2022.

[49] William Fedus, Barret Zoph, and Noam Shazeer. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. *The Journal of Machine Learning Research*, 23 (1): 5232–5270, 2022.

[50] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. : Accurate post-training quantization for generative pre-trained transformers. *arXiv preprint arXiv:2210.17323*, 2022.

[51] Daniel Fried, Armen Aghajanyan, Jessy Lin, Sida I. Wang, Eric Wallace, Freda Shi, Ruiqi Zhong, Wen tau Yih, Luke Zettlemoyer, and Mike Lewis. Incoder: A generative model for code infilling and synthesis. *ArXiv*, abs/2204.05999, 2022.

[52] Google. An important next step on our AI journey, 2023. URL <https://blog.google/technology/ai/bard-google-ai-search-updates/>.

[53] Dan Hendrycks and Kevin Gimpel. Bridging nonlinearities and stochastic regularizers with Gaussian error linear units. *CoRR*, abs/1606.08415, 2016. URL <http://arxiv.org/abs/1606.08415>.

[54] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. *arXiv preprint arXiv:2009.03300*, 2020.

[55] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. *arXiv preprint arXiv:2103.03874*, 2021.

[56] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, et al. Training compute-optimal large language models. *arXiv preprint arXiv:2203.15556*, 2022.

[57] Sirui Hong, Xiawu Zheng, Jonathan Chen, Yuheng Cheng, Ceyao Zhang, Zili Wang, Steven Ka Shing Yau, Zijuan Lin, Liyang Zhou, Chenyu Ran, et al. Metagpt: Meta programming for multi-agent collaborative framework. *arXiv preprint arXiv:2308.00352*, 2023.

[58] Chenxu Hu, Jie Fu, Chenzhuang Du, Simian Luo, Junbo Zhao, and Hang Zhao. Chatdb: Augmenting llms with databases as their symbolic memory. *arXiv preprint arXiv:2306.03901*, 2023.

[59] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. : Low-rank adaptation of large language models. *arXiv preprint arXiv:2106.09685*, 2021.

[60] Hai Hu, Kyle Richardson, Liang Xu, Lu Li, Sandra Kübler, and Lawrence S. Moss. original chinese natural language inference. In Trevor Cohn, Yulan He, and Yang Liu (eds.), *Findings of the Association for Computational Linguistics: EMNLP 2020, Online Event, 16-20 November 2020*, volume EMNLP 2020 of *Findings of ACL*, pp. 3512–3526. Association for Computational Linguistics, 2020. . URL <https://doi.org/10.18653/v1/2020.findings-emnlp.314>.

[61] Yuzhen Huang, Yuzhuo Bai, Zhihao Zhu, Junlei Zhang, Jinghan Zhang, Tangjun Su, Junteng Liu, Chuancheng Lv, Yikai Zhang, Jiayi Lei, et al. : A multi-level multi-discipline chinese evaluation suite for foundation models. *arXiv preprint arXiv:2305.08322*, 2023.

[62] Hugging Face. Transformers agents, 2023. URL <https://huggingface.co/docs/transformers/transformers_agents>.

[63] Baichuan Inc. Baichuan-7B: A large-scale 7B pretraining language model developed by BaiChuan-Inc, 2023. URL <https://github.com/baichuan-inc/Baichuan-7B>.

[64] XVERSE Technology Inc. : A multilingual large language model developed by XVERSE Technology Inc., 2023. URL <https://github.com/xverse-ai/XVERSE-13B>.

[65] InternLM Team. : A multilingual language model with progressively enhanced capabilities, 2023. URL <https://github.com/InternLM/InternLM>.

[66] Shantanu Jain. : A fast BPE tokeniser for use with OpenAI’s models, 2022. URL <https://github.com/openai/tiktoken/>.

[67] Yunjie Ji, Yong Deng, Yan Gong, Yiping Peng, Qiang Niu, Lei Zhang, Baochang Ma, and Xiangang Li. Exploring the impact of instruction data scaling on large language models: An empirical study on real-world use cases. *arXiv preprint arXiv:2303.14742*, 2023.

[68] Zixuan Jiang, Jiaqi Gu, Hanqing Zhu, and David Z. Pan. and Pre-CRMSNorm transformers: Equivalent and efficient pre-LN transformers. *CoRR*, abs/2305.14858, 2023. . URL <https://doi.org/10.48550/arXiv.2305.14858>.

[69] Diederik P Kingma and Jimmy Ba. Adam: A method for stochastic optimization. *arXiv preprint arXiv:1412.6980*, 2014.

[70] Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur P. Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, Kristina Toutanova, Llion Jones, Matthew Kelcey, Ming-Wei Chang, Andrew M. Dai, Jakob Uszkoreit, Quoc Le, and Slav Petrov. Natural questions: a benchmark for question answering research. *Trans. Assoc. Comput. Linguistics*, 7: 452–466, 2019. . URL <https://doi.org/10.1162/tacl_a_00276>.

[71] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In *Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles*, 2023.

[72] LangChain, Inc. : Building applications with LLMs through composability, 2023. URL <https://python.langchain.com/>.

[73] Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. : Scaling giant models with conditional computation and automatic sharding. *arXiv preprint arXiv:2006.16668*, 2020.

[74] Aitor Lewkowycz, Anders Andreassen, David Dohan, Ethan Dyer, Henryk Michalewski, Vinay Ramasesh, Ambrose Slone, Cem Anil, Imanol Schlag, Theo Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy Gur-Ari, and Vedant Misra. Solving quantitative reasoning problems with language models, 2022.

[75] Chenliang Li, Hehong Chen, Ming Yan, Weizhou Shen, Haiyang Xu, Zhikai Wu, Zhicheng Zhang, Wenmeng Zhou, Yingda Chen, Chen Cheng, et al. : Building your customizable agent system with open-source large language models. *arXiv preprint arXiv:2309.00986*, 2023.

[76] Guohao Li, Hasan Abed Al Kader Hammoud, Hani Itani, Dmitrii Khizbullin, and Bernard Ghanem. Camel: Communicative agents for “mind” exploration of large scale language model society. *arXiv preprint arXiv:2303.17760*, 2023.

[77] Haonan Li, Yixuan Zhang, Fajri Koto, Yifei Yang, Hai Zhao, Yeyun Gong, Nan Duan, and Timothy Baldwin. : Measuring massive multitask language understanding in Chinese. *arXiv preprint arXiv:2306.09212*, 2023.

[78] Raymond Li, Loubna Ben Allal, Yangtian Zi, Niklas Muennighoff, Denis Kocetkov, Chenghao Mou, Marc Marone, Christopher Akiki, Jia Li, Jenny Chim, Qian Liu, Evgenii Zheltonozhskii, Terry Yue Zhuo, Thomas Wang, Olivier Dehaene, Mishig Davaadorj, Joel Lamy-Poirier, João Monteiro, Oleh Shliazhko, Nicolas Gontier, Nicholas Meade, Armel Zebaze, Ming-Ho Yee, Logesh Kumar Umapathi, Jian Zhu, Benjamin Lipkin, Muhtasham Oblokulov, Zhiruo Wang, Rudra Murthy V, Jason Stillerman, Siva Sankalp Patel, Dmitry Abulkhanov, Marco Zocca, Manan Dey, Zhihan Zhang, Nour Moustafa-Fahmy, Urvashi Bhattacharyya, Wenhao Yu, Swayam Singh, Sasha Luccioni, Paulo Villegas, Maxim Kunakov, Fedor Zhdanov, Manuel Romero, Tony Lee, Nadav Timor, Jennifer Ding, Claire Schlesinger, Hailey Schoelkopf, Jan Ebert, Tri Dao, Mayank Mishra, Alex Gu, Jennifer Robinson, Carolyn Jane Anderson, Brendan Dolan-Gavitt, Danish Contractor, Siva Reddy, Daniel Fried, Dzmitry Bahdanau, Yacine Jernite, Carlos Muñoz Ferrandis, Sean Hughes, Thomas Wolf, Arjun Guha, Leandro von Werra, and Harm de Vries. : May the source be with you! *CoRR*, abs/2305.06161, 2023. . URL <https://doi.org/10.48550/arXiv.2305.06161>.

[79] Yujia Li, David H. Choi, Junyoung Chung, Nate Kushman, Julian Schrittwieser, Rémi Leblond, Tom Eccles, James Keeling, Felix Gimeno, Agustin Dal Lago, Thomas Hubert, Peter Choy, Cyprien de Masson d’Autume, Igor Babuschkin, Xinyun Chen, Po-Sen Huang, Johannes Welbl, Sven Gowal, Alexey Cherepanov, James Molloy, Daniel J. Mankowitz, Esme Sutherland Robson, Pushmeet Kohli, Nando de Freitas, Koray Kavukcuoglu, and Oriol Vinyals. Competition-level code generation with AlphaCode. *CoRR*, abs/2203.07814, 2022.

[80] Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. Let’s verify step by step. *arXiv preprint arXiv:2305.20050*, 2023.

[81] Chenxiao Liu and Xiaojun Wan. : A question answering dataset for source code comprehension. In Marie-Francine Moens, Xuanjing Huang, Lucia Specia, and Scott Wen-tau Yih (eds.), *Findings of the Association for Computational Linguistics: EMNLP 2021, Virtual Event / Punta Cana, Dominican Republic, 16-20 November, 2021*, pp. 2618–2632. Association for Computational Linguistics, 2021. . URL <https://doi.org/10.18653/v1/2021.findings-emnlp.223>.

[82] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. *arXiv preprint arXiv:2304.08485*, 2023.

[83] Xiao Liu, Hanyu Lai, Hao Yu, Yifan Xu, Aohan Zeng, Zhengxiao Du, Peng Zhang, Yuxiao Dong, and Jie Tang. : Towards an efficient web-enhanced question answering system with human preferences. *arXiv preprint arXiv:2306.07906*, 2023.

[84] Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, and Veselin Stoyanov. : A robustly optimized BERT pretraining approach. *arXiv preprint arXiv:1907.11692*, 2019.

[85] Yue Liu, Thanh Le-Cong, Ratnadira Widyasari, Chakkrit Tantithamthavorn, Li Li, Xuan-Bach Dinh Le, and David Lo. Refining ChatGPT-generated code: Characterizing and mitigating code quality issues. *CoRR*, abs/2307.12596, 2023. . URL <https://doi.org/10.48550/arXiv.2307.12596>.

[86] Shayne Longpre, Le Hou, Tu Vu, Albert Webson, Hyung Won Chung, Yi Tay, Denny Zhou, Quoc V Le, Barret Zoph, Jason Wei, et al. The Flan collection: Designing data and methods for effective instruction tuning. *arXiv preprint arXiv:2301.13688*, 2023.

[87] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. *arXiv preprint arXiv:1711.05101*, 2017.

[88] Keming Lu, Hongyi Yuan, Zheng Yuan, Runji Lin, Junyang Lin, Chuanqi Tan, Chang Zhou, and Jingren Zhou. : Instruction tagging for analyzing supervised fine-tuning of large language models. *CoRR*, abs/2308.07074, 2023. . URL <https://doi.org/10.48550/arXiv.2308.07074>.

[89] Haipeng Luo, Qingfeng Sun, Can Xu, Pu Zhao, Jianguang Lou, Chongyang Tao, Xiubo Geng, Qingwei Lin, Shifeng Chen, and Dongmei Zhang. : Empowering mathematical reasoning for large language models via reinforced evol-instruct. *arXiv preprint arXiv:2308.09583*, 2023.

[90] Ziyang Luo, Can Xu, Pu Zhao, Qingfeng Sun, Xiubo Geng, Wenxiang Hu, Chongyang Tao, Jing Ma, Qingwei Lin, and Daxin Jiang. : Empowering code large language models with evol-instruct. *arXiv preprint arXiv:2306.08568*, 2023.

[91] Mosaic ML. : Raising the bar for open-source foundation models, 2023. URL <https://www.mosaicml.com/blog/mpt-30b>.

[92] Niklas Muennighoff, Thomas Wang, Lintang Sutawika, Adam Roberts, Stella Biderman, Teven Le Scao, M Saiful Bari, Sheng Shen, Zheng-Xin Yong, Hailey Schoelkopf, et al. Crosslingual generalization through multitask finetuning. *arXiv preprint arXiv:2211.01786*, 2022.

[93] Niklas Muennighoff, Qian Liu, Armel Zebaze, Qinkai Zheng, Binyuan Hui, Terry Yue Zhuo, Swayam Singh, Xiangru Tang, Leandro von Werra, and Shayne Longpre. : Instruction tuning code large language models. *CoRR*, abs/2308.07124, 2023.

[94] Reiichiro Nakano, Jacob Hilton, Suchir Balaji, Jeff Wu, Long Ouyang, Christina Kim, Christopher Hesse, Shantanu Jain, Vineet Kosaraju, William Saunders, et al. : Browser-assisted question-answering with human feedback. *arXiv preprint arXiv:2112.09332*, 2021.

[95] Maxwell Nye, Anders Andreassen, Guy Gur-Ari, Henryk Michalewski, Jacob Austin, David Bieber, David Dohan, Aitor Lewkowycz, Maarten Bosma, David Luan, Charles Sutton, and Augustus Odena. Show your work: Scratchpads for intermediate computation with language models. *ArXiv*, abs/2112.00114, 2021.

[96] OpenAI. Introducing ChatGPT, 2022. URL <https://openai.com/blog/chatgpt>.

[97] OpenAI. , 2022. URL <https://github.com/openai/openai-python/blob/e389823ba013a24b4c32ce38fa0bd87e6bccae94/chatml.md>.

[98] OpenAI. technical report. *arXiv preprint arXiv:2303.08774*, 2023.

[99] OpenCompass Team. : A universal evaluation platform for foundation models, 2023. URL <https://opencompass.org.cn/leaderboard-llm>.

[100] Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul F. Christiano, Jan Leike, and Ryan Lowe. Training language models to follow instructions with human feedback. In *NeurIPS*, 2022. URL <http://papers.nips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract-Conference.html>.

[101] Denis Paperno, Germán Kruszewski, Angeliki Lazaridou, Quan Ngoc Pham, Raffaella Bernardi, Sandro Pezzelle, Marco Baroni, Gemma Boleda, and Raquel Fernández. The LAMBADA dataset: Word prediction requiring a broad discourse context. In *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics, ACL 2016, August 7-12, 2016, Berlin, Germany, Volume 1: Long Papers*. The Association for Computer Linguistics, 2016. . URL <https://doi.org/10.18653/v1/p16-1144>.

[102] Bowen Peng, Jeffrey Quesnelle, Honglu Fan, and Enrico Shippole. : Efficient context window extension of large language models. *arXiv preprint arXiv:2309.00071*, 2023.

[103] Zhiliang Peng, Wenhui Wang, Li Dong, Yaru Hao, Shaohan Huang, Shuming Ma, and Furu Wei. Kosmos-2: Grounding multimodal large language models to the world. *arXiv preprint arXiv:2306.14824*, 2023.

[104] Qwen Team, Alibaba Group. Evaluation benchmark for code intepreter, 2023. URL <a href="https: //github.com/QwenLM/Qwen-Agent/tree/main/benchmark" class="uri">https: //github.com/QwenLM/Qwen-Agent/tree/main/benchmark</a>.

[105] Qwen Team, Alibaba Group. Evaluation benchmark for tool usage through ReAct prompting, 2023. URL <a href="https: //github.com/QwenLM/Qwen-7B/tree/main/eval" class="uri">https: //github.com/QwenLM/Qwen-7B/tree/main/eval</a>.

[106] Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever, et al. Improving language understanding by generative pre-training. Technical report, OpenAI, 2018.

[107] Jack W Rae, Sebastian Borgeaud, Trevor Cai, Katie Millican, Jordan Hoffmann, Francis Song, John Aslanides, Sarah Henderson, Roman Ring, Susannah Young, et al. Scaling language models: Methods, analysis & insights from training gopher. *arXiv preprint arXiv:2112.11446*, 2021.

[108] Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D Manning, and Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. *arXiv preprint arXiv:2305.18290*, 2023.

[109] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. *The Journal of Machine Learning Research*, 21 (1): 5485–5551, 2020.

[110] Prajit Ramachandran, Barret Zoph, and Quoc V Le. Searching for activation functions. *arXiv preprint arXiv:1710.05941*, 2017.

[111] Scott E. Reed, Konrad Zolna, Emilio Parisotto, Sergio Gómez Colmenarejo, Alexander Novikov, Gabriel Barth-Maron, Mai Gimenez, Yury Sulsky, Jackie Kay, Jost Tobias Springenberg, Tom Eccles, Jake Bruce, Ali Razavi, Ashley Edwards, Nicolas Heess, Yutian Chen, Raia Hadsell, Oriol Vinyals, Mahyar Bordbar, and Nando de Freitas. A generalist agent. *Trans. Mach. Learn. Res.*, 2022, 2022. URL <https://openreview.net/forum?id=1ikK0kHjvj>.

[112] Baptiste Rozière, Jonas Gehring, Fabian Gloeckle, Sten Sootla, Itai Gat, Xiaoqing Ellen Tan, Yossi Adi, Jingyu Liu, Tal Remez, Jérémy Rapin, et al. Code Llama: Open foundation models for code. *arXiv preprint arXiv:2308.12950*, 2023.

[113] Victor Sanh, Albert Webson, Colin Raffel, Stephen H Bach, Lintang Sutawika, Zaid Alyafeai, Antoine Chaffin, Arnaud Stiegler, Teven Le Scao, Arun Raja, et al. Multitask prompted training enables zero-shot task generalization. *arXiv preprint arXiv:2110.08207*, 2021.

[114] Maarten Sap, Hannah Rashkin, Derek Chen, Ronan Le Bras, and Yejin Choi. : Commonsense reasoning about social interactions. *CoRR*, abs/1904.09728, 2019. URL <http://arxiv.org/abs/1904.09728>.

[115] Teven Le Scao, Angela Fan, Christopher Akiki, Ellie Pavlick, Suzana Ilić, Daniel Hesslow, Roman Castagné, Alexandra Sasha Luccioni, François Yvon, Matthias Gallé, et al. : A 176B-parameter open-access multilingual language model. *arXiv preprint arXiv:2211.05100*, 2022.

[116] Timo Schick, Jane Dwivedi-Yu, Roberto Dessı̀, Roberta Raileanu, Maria Lomeli, Luke Zettlemoyer, Nicola Cancedda, and Thomas Scialom. Toolformer: Language models can teach themselves to use tools. *arXiv preprint arXiv:2302.04761*, 2023.

[117] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. *arXiv preprint arXiv:1707.06347*, 2017.

[118] Noam Shazeer. variants improve transformer. *arXiv preprint arXiv:2002.05202*, 2020.

[119] Yongliang Shen, Kaitao Song, Xu Tan, Dongsheng Li, Weiming Lu, and Yueting Zhuang. : Solving AI tasks with ChatGPT and its friends in HuggingFace. *arXiv preprint arXiv:2303.17580*, 2023.

[120] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. : Training multi-billion parameter language models using model parallelism. *arXiv preprint arXiv:1909.08053*, 2019.

[121] Qingyi Si, Tong Wang, Naibin Gu, Rui Liu, and Zheng Lin. : An instruction-tuning platform with unified interface of instruction collection, parameter-efficient methods, and large language models, 2023. URL <https://github.com/PhoebusSi/alpaca-CoT>.

[122] Feifan Song, Bowen Yu, Minghao Li, Haiyang Yu, Fei Huang, Yongbin Li, and Houfeng Wang. Preference ranking optimization for human alignment. *arXiv preprint arXiv:2306.17492*, 2023.

[123] Stability AI. , 2023. URL <https://huggingface.co/stabilityai/StableBeluga2>.

[124] Nisan Stiennon, Long Ouyang, Jeffrey Wu, Daniel Ziegler, Ryan Lowe, Chelsea Voss, Alec Radford, Dario Amodei, and Paul F Christiano. Learning to summarize with human feedback. *Advances in Neural Information Processing Systems*, 33: 3008–3021, 2020.

[125] Jianlin Su. Improving transformer: Length extrapolation ability and position robustness, 2023. URL <https://spaces.ac.cn/archives/9444>.

[126] Jianlin Su. The magical effect of the Bias term: RoPE + Bias = better length extrapolation, 2023. URL <https://spaces.ac.cn/archives/9577>.

[127] Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. *arXiv preprint arXiv:2104.09864*, 2021.

[128] Tianxiang Sun, Xiaotian Zhang, Zhengfu He, Peng Li, Qinyuan Cheng, Hang Yan, Xiangyang Liu, Yunfan Shao, Qiong Tang, Xingjian Zhao, Ke Chen, Yining Zheng, Zhejian Zhou, Ruixiao Li, Jun Zhan, Yunhua Zhou, Linyang Li, Xiaogui Yang, Lingling Wu, Zhangyue Yin, Xuanjing Huang, and Xipeng Qiu. : Training conversational language models from synthetic data, 2023.

[129] Zhiqing Sun, Yikang Shen, Qinhong Zhou, Hongxin Zhang, Zhenfang Chen, David Cox, Yiming Yang, and Chuang Gan. Principle-driven self-alignment of language models from scratch with minimal human supervision. *arXiv preprint arXiv:2305.03047*, 2023.

[130] Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V Le, Ed H Chi, Denny Zhou, et al. Challenging big-bench tasks and whether chain-of-thought can solve them. *arXiv preprint arXiv:2210.09261*, 2022.

[131] Marc Szafraniec, Baptiste Rozière, Hugh Leather, Patrick Labatut, François Charton, and Gabriel Synnaeve. Code translation with compiler representations. In *The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023*. OpenReview.net, 2023. URL <https://openreview.net/pdf?id=XomEU3eNeSQ>.

[132] Alon Talmor, Jonathan Herzig, Nicholas Lourie, and Jonathan Berant. : A question answering challenge targeting commonsense knowledge. In Jill Burstein, Christy Doran, and Thamar Solorio (eds.), *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, NAACL-HLT 2019, Minneapolis, MN, USA, June 2-7, 2019, Volume 1 (Long and Short Papers)*, pp. 4149–4158. Association for Computational Linguistics, 2019. . URL <https://doi.org/10.18653/v1/n19-1421>.

[133] Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto. Stanford Alpaca: An instruction-following LLaMA model, 2023. URL <https://github.com/tatsu-lab/stanford_alpaca>.

[134] Ross Taylor, Marcin Kardas, Guillem Cucurull, Thomas Scialom, Anthony Hartshorn, Elvis Saravia, Andrew Poulton, Viktor Kerkez, and Robert Stojnic. Galactica: A large language model for science, 2022.

[135] Romal Thoppilan, Daniel De Freitas, Jamie Hall, Noam Shazeer, Apoorv Kulshreshtha, Heng-Tze Cheng, Alicia Jin, Taylor Bos, Leslie Baker, Yu Du, YaGuang Li, Hongrae Lee, Huaixiu Steven Zheng, Amin Ghafouri, Marcelo Menegali, Yanping Huang, Maxim Krikun, Dmitry Lepikhin, James Qin, Dehao Chen, Yuanzhong Xu, Zhifeng Chen, Adam Roberts, Maarten Bosma, Yanqi Zhou, Chung-Ching Chang, Igor Krivokon, Will Rusch, Marc Pickett, Kathleen S. Meier-Hellstern, Meredith Ringel Morris, Tulsee Doshi, Renelito Delos Santos, Toju Duke, Johnny Soraker, Ben Zevenbergen, Vinodkumar Prabhakaran, Mark Diaz, Ben Hutchinson, Kristen Olson, Alejandra Molina, Erin Hoffman-John, Josh Lee, Lora Aroyo, Ravi Rajakumar, Alena Butryna, Matthew Lamm, Viktoriya Kuzmina, Joe Fenton, Aaron Cohen, Rachel Bernstein, Ray Kurzweil, Blaise Agüera y Arcas, Claire Cui, Marian Croak, Ed H. Chi, and Quoc Le. : Language models for dialog applications. *CoRR*, abs/2201.08239, 2022. URL <https://arxiv.org/abs/2201.08239>.

[136] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. : Open and efficient foundation language models. *arXiv preprint arXiv:2302.13971*, 2023.

[137] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, Dan Bikel, Lukas Blecher, Cristian Canton-Ferrer, Moya Chen, Guillem Cucurull, David Esiobu, Jude Fernandes, Jeremy Fu, Wenyin Fu, Brian Fuller, Cynthia Gao, Vedanuj Goswami, Naman Goyal, Anthony Hartshorn, Saghar Hosseini, Rui Hou, Hakan Inan, Marcin Kardas, Viktor Kerkez, Madian Khabsa, Isabel Kloumann, Artem Korenev, Punit Singh Koura, Marie-Anne Lachaux, Thibaut Lavril, Jenya Lee, Diana Liskovich, Yinghai Lu, Yuning Mao, Xavier Martinet, Todor Mihaylov, Pushkar Mishra, Igor Molybog, Yixin Nie, Andrew Poulton, Jeremy Reizenstein, Rashi Rungta, Kalyan Saladi, Alan Schelten, Ruan Silva, Eric Michael Smith, Ranjan Subramanian, Xiaoqing Ellen Tan, Binh Tang, Ross Taylor, Adina Williams, Jian Xiang Kuan, Puxin Xu, Zheng Yan, Iliyan Zarov, Yuchen Zhang, Angela Fan, Melanie Kambadur, Sharan Narang, Aurélien Rodriguez, Robert Stojnic, Sergey Edunov, and Thomas Scialom. Llama 2: Open foundation and fine-tuned chat models. *CoRR*, abs/2307.09288, 2023. . URL <https://doi.org/10.48550/arXiv.2307.09288>.

[138] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. *Advances in neural information processing systems*, 30, 2017.

[139] Guanzhi Wang, Yuqi Xie, Yunfan Jiang, Ajay Mandlekar, Chaowei Xiao, Yuke Zhu, Linxi Fan, and Anima Anandkumar. Voyager: An open-ended embodied agent with large language models. *arXiv preprint arXiv:2305.16291*, 2023.

[140] Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc Le, Ed Huai hsin Chi, and Denny Zhou. Self-consistency improves chain of thought reasoning in language models. *ArXiv*, abs/2203.11171, 2022.

[141] Yan Wang, Xiaojiang Liu, and Shuming Shi. Deep neural solver for math word problems. In *Conference on Empirical Methods in Natural Language Processing*, 2017. URL <https://api.semanticscholar.org/CorpusID:910689>.

[142] Yizhong Wang, Hamish Ivison, Pradeep Dasigi, Jack Hessel, Tushar Khot, Khyathi Raghavi Chandu, David Wadden, Kelsey MacMillan, Noah A Smith, Iz Beltagy, et al. How far can camels go? Exploring the state of instruction tuning on open resources. *arXiv preprint arXiv:2306.04751*, 2023.

[143] Yizhong Wang, Yeganeh Kordi, Swaroop Mishra, Alisa Liu, Noah A. Smith, Daniel Khashabi, and Hannaneh Hajishirzi. : Aligning language models with self-generated instructions. In Anna Rogers, Jordan L. Boyd-Graber, and Naoaki Okazaki (eds.), *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), ACL 2023, Toronto, Canada, July 9-14, 2023*, pp. 13484–13508. Association for Computational Linguistics, 2023. . URL <https://doi.org/10.18653/v1/2023.acl-long.754>.

[144] Yue Wang, Weishi Wang, Shafiq Joty, and Steven CH Hoi. : Identifier-aware unified pre-trained encoder-decoder models for code understanding and generation. *arXiv preprint arXiv:2109.00859*, 2021.

[145] Yue Wang, Hung Le, Akhilesh Deepak Gotmare, Nghi D. Q. Bui, Junnan Li, and Steven C. H. Hoi. : Open code large language models for code understanding and generation. *CoRR*, abs/2305.07922, 2023. . URL <https://doi.org/10.48550/arXiv.2305.07922>.

[146] Jason Wei, Maarten Bosma, Vincent Y. Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M. Dai, and Quoc V. Le. Finetuned language models are zero-shot learners. In *The Tenth International Conference on Learning Representations, ICLR 2022, Virtual Event, April 25-29, 2022*. OpenReview.net, 2022. URL <https://openreview.net/forum?id=gEZrGCozdqR>.

[147] Jason Wei, Yi Tay, Rishi Bommasani, Colin Raffel, Barret Zoph, Sebastian Borgeaud, Dani Yogatama, Maarten Bosma, Denny Zhou, Donald Metzler, Ed Huai hsin Chi, Tatsunori Hashimoto, Oriol Vinyals, Percy Liang, Jeff Dean, and William Fedus. Emergent abilities of large language models. *Trans. Mach. Learn. Res.*, 2022, 2022. URL <https://api.semanticscholar.org/CorpusID:249674500>.

[148] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. *Advances in Neural Information Processing Systems*, 35: 24824–24837, 2022.

[149] Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, Rémi Louf, Morgan Funtowicz, et al. ’s transformers: State-of-the-art natural language processing. *arXiv preprint arXiv:1910.03771*, 2019.

[150] Benfeng Xu, An Yang, Junyang Lin, Quan Wang, Chang Zhou, Yongdong Zhang, and Zhendong Mao. : Instructing large language models to be distinguished experts. *arXiv preprint arXiv:2305.14688*, 2023.

[151] Can Xu, Qingfeng Sun, Kai Zheng, Xiubo Geng, Pu Zhao, Jiazhan Feng, Chongyang Tao, and Daxin Jiang. : Empowering large language models to follow complex instructions. *arXiv preprint arXiv:2304.12244*, 2023.

[152] Canwen Xu, Daya Guo, Nan Duan, and Julian McAuley. Baize: An open-source chat model with parameter-efficient tuning on self-chat data. *arXiv preprint arXiv:2304.01196*, 2023.

[153] Yuzhuang Xu, Shuo Wang, Peng Li, Fuwen Luo, Xiaolong Wang, Weidong Liu, and Yang Liu. Exploring large language models for communication games: An empirical study on werewolf. *arXiv preprint arXiv:2309.04658*, 2023.

[154] Aiyuan Yang, Bin Xiao, Bingning Wang, Borong Zhang, Chao Yin, Chenxu Lv, Da Pan, Dian Wang, Dong Yan, Fan Yang, Fei Deng, Feng Wang, Feng Liu, Guangwei Ai, Guosheng Dong, Haizhou Zhao, Hang Xu, Haoze Sun, Hongda Zhang, Hui Liu, Jiaming Ji, Jian Xie, Juntao Dai, Kun Fang, Lei Su, Liang Song, Lifeng Liu, Liyun Ru, Luyao Ma, Mang Wang, Mickel Liu, MingAn Lin, Nuolan Nie, Peidong Guo, Ruiyang Sun, Tao Zhang, Tianpeng Li, Tianyu Li, Wei Cheng, Weipeng Chen, Xiangrong Zeng, Xiaochuan Wang, Xiaoxi Chen, Xin Men, Xin Yu, Xuehai Pan, Yanjun Shen, Yiding Wang, Yiyu Li, Youxin Jiang, Yuchen Gao, Yupeng Zhang, Zenan Zhou, and Zhiying Wu. Baichuan 2: Open large-scale language models. Technical report, Baichuan Inc., 2023. URL <https://cdn.baichuan-ai.com/paper/Baichuan2-technical-report.pdf>.

[155] Jianxin Yang. Firefly. <https://github.com/yangjianxin1/Firefly>, 2023.

[156] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. : Synergizing reasoning and acting in language models. *arXiv preprint arXiv:2210.03629*, 2022.

[157] Qinghao Ye, Haiyang Xu, Guohai Xu, Jiabo Ye, Ming Yan, Yiyang Zhou, Junyang Wang, Anwen Hu, Pengcheng Shi, Yaya Shi, et al. : Modularization empowers large language models with multimodality. *arXiv preprint arXiv:2304.14178*, 2023.

[158] Longhui Yu, Weisen Jiang, Han Shi, Jincheng Yu, Zhengying Liu, Yu Zhang, James T. Kwok, Zhenguo Li, Adrian Weller, and Weiyang Liu. Metamath: Bootstrap your own mathematical questions for large language models, 2023.

[159] Zheng Yuan, Hongyi Yuan, Chengpeng Li, Guanting Dong, Keming Lu, Chuanqi Tan, Chang Zhou, and Jingren Zhou. Scaling relationship on learning mathematical reasoning with large language models, 2023.

[160] Zheng Yuan, Hongyi Yuan, Chuanqi Tan, Wei Wang, and Songfang Huang. How well do large language models perform in arithmetic tasks? *arXiv preprint arXiv:2304.02015*, 2023.

[161] Zheng Yuan, Hongyi Yuan, Chuanqi Tan, Wei Wang, Songfang Huang, and Fei Huang. : Rank responses to align language models with human feedback without tears, 2023.

[162] Xiang Yue, Xingwei Qu, Ge Zhang, Yao Fu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen. : Building math generalist models through hybrid instruction tuning. *arXiv preprint arXiv:2309.05653*, 2023.

[163] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. : Can a machine really finish your sentence? In Anna Korhonen, David R. Traum, and Lluı́s Màrquez (eds.), *Proceedings of the 57th Conference of the Association for Computational Linguistics, ACL 2019, Florence, Italy, July 28- August 2, 2019, Volume 1: Long Papers*, pp. 4791–4800. Association for Computational Linguistics, 2019. . URL <https://doi.org/10.18653/v1/p19-1472>.

[164] Aohan Zeng, Xiao Liu, Zhengxiao Du, Zihan Wang, Hanyu Lai, Ming Ding, Zhuoyi Yang, Yifan Xu, Wendi Zheng, Xiao Xia, et al. : An open bilingual pre-trained model. *arXiv preprint arXiv:2210.02414*, 2022.

[165] Fengji Zhang, Bei Chen, Yue Zhang, Jin Liu, Daoguang Zan, Yi Mao, Jian-Guang Lou, and Weizhu Chen. : Repository-level code completion through iterative retrieval and generation. *CoRR*, abs/2303.12570, 2023. . URL <https://doi.org/10.48550/arXiv.2303.12570>.

[166] Susan Zhang, Stephen Roller, Naman Goyal, Mikel Artetxe, Moya Chen, Shuohui Chen, Christopher Dewan, Mona Diab, Xian Li, Xi Victoria Lin, et al. : Open pre-trained transformer language models. *arXiv preprint arXiv:2205.01068*, 2022.

[167] Xiaotian Zhang, Chunyang Li, Yi Zong, Zhengyu Ying, Liang He, and Xipeng Qiu. Evaluating the performance of large language models on GAOKAO benchmark. *CoRR*, abs/2305.12474, 2023. . URL <https://doi.org/10.48550/arXiv.2305.12474>.

[168] Qinkai Zheng, Xiao Xia, Xu Zou, Yuxiao Dong, Shan Wang, Yufei Xue, Zihan Wang, Lei Shen, Andi Wang, Yang Li, Teng Su, Zhilin Yang, and Jie Tang. : A pre-trained model for code generation with multilingual evaluations on humaneval-x. *CoRR*, abs/2303.17568, 2023. . URL <https://doi.org/10.48550/arXiv.2303.17568>.

[169] Wanjun Zhong, Ruixiang Cui, Yiduo Guo, Yaobo Liang, Shuai Lu, Yanlin Wang, Amin Saied, Weizhu Chen, and Nan Duan. : A human-centric benchmark for evaluating foundation models. *CoRR*, abs/2304.06364, 2023. . URL <https://doi.org/10.48550/arXiv.2304.06364>.

[170] Wanjun Zhong, Lianghong Guo, Qiqi Gao, and Yanlin Wang. : Enhancing large language models with long-term memory. *arXiv preprint arXiv:2305.10250*, 2023.

[171] Denny Zhou, Nathanael Scharli, Le Hou, Jason Wei, Nathan Scales, Xuezhi Wang, Dale Schuurmans, Olivier Bousquet, Quoc Le, and Ed Huai hsin Chi. Least-to-most prompting enables complex reasoning in large language models. *ArXiv*, abs/2205.10625, 2022.

# A Appendix

## A.1 More Training Details

### A.1.1 Data Format for <span class="smallcaps">Qwen-Chat</span>

Different from conventional pretraining based on autoregressive next-token prediction, despite using a similar training task, there should be a specially design data format for SFT and RLHF to build a conversational AI assistant model. Common formats include “human-assistant” and ChatML formats. As to our knowledge, one of the earliest examples of the human-assistant format comes from Anthropic \[13\], which adds a special phrase “`\n\nhuman: `” in front of the user input and “`\n\nassistant: `” in front of the assistant response. It is easy for the base language model to transfer to the pattern of conversational AI. However, as the specific phrases are common words, it might be hard for the model to disambiguate from these words in other contexts.

Instead, we turned to the ChatML format proposed by OpenAI.[^5] This format allows the use of special tokens, i.e., “`<im_start>`” and “`<im_end>`”, that do not appear in pretraining, and thus resolve the aforementioned problem. We demonstrate an example of the format below.

    <|im_start|>system
    You are a helpful assistant.<|im_end|>
    <|im_start|>user
    Hello!<|im_end|>
    <|im_start|>assistant
    Hello! How can I assist you today?<|im_end|>

## A.2 Evaluation

### A.2.1 Automatic Evaluation

To provide a whole picture of the performance of our model series <span class="smallcaps">Qwen</span>, here in this section we illustrate the detailed performance of our models as well as the baselines in the comprehensive benchmark evaluation proposed by OpenCompass Team \[99\]. We report the results in multiple tables based on the officially provided categories, including examination, language, knowledge, understanding, and reasoning. In terms of the performance of the baseline models, we report the higher results between the reported ones and those on the leaderboard.

#### Examination

Here we evaluate the models on a series of datasets relevant to the examination. The datasets include:

- **MMLU** \[54\] Massive Multi-task Language Understanding is designed for measuring language understanding capabilities. We report 5-shot results.

- **C-Eval** \[61\] C-Eval is a Chinese evaluation dataset spanning 52 diverse disciplines. We report 5-shot results.

- **CMMLU** \[77\] CMMLU is designed for assessing language understanding capabilities in Chinese. We report 5-shot results.

- **AGIEval** \[169\] This is a benchmark consisting of human-centric examinations, including college entrance exams, law school admission tests, math competitions, and lawyer qualification tests. We report zero-shot results.

- **Gaokao-Bench** \[167\] This is a benchmark with Gaokao (Chinese college-entrance examination) questions. We report zero-shot results.

- **ARC** \[34\] ARC is a dataset consisting of grade-school level, multiple-choice science questions. It includes an easy set and a challenge set, which are referred by ARC-e and ARC-c. We report zero-shot results.

| **Model** | **Params** | **Average** | **STEM** | **Social Sciences** | **Humanities** | **Others** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| MPT | 7B | 26.8 | 25.3 | 27.1 | 26.7 | 28.2 |
|  | <span style="color: gray">30B</span> | <span style="color: gray">46.9</span> | <span style="color: gray">39.0</span> | <span style="color: gray">52.8</span> | <span style="color: gray">44.5</span> | <span style="color: gray">52.9</span> |
| Falcon | 7B | 26.2 | 26.2 | 24.7 | 26.4 | 27.4 |
|  | <span style="color: gray">40B</span> | <span style="color: gray">55.4</span> | <span style="color: gray">45.5</span> | <span style="color: gray">65.4</span> | <span style="color: gray">49.3</span> | <span style="color: gray">65.0</span> |
| ChatGLM2 | 6B | 47.9 | 41.2 | 54.4 | 43.7 | 54.5 |
|  | 12B | 56.2 | 48.2 | 65.1 | 52.6 | 60.9 |
| InternLM | 7B | 51.0 | \- | \- | \- | \- |
| Baichuan2 | 7B | 54.2 | \- | \- | \- | \- |
|  | 13B | 59.2 | \- | \- | \- | \- |
| XVERSE | 13B | 55.1 | 44.5 | 64.4 | 50.5 | 62.9 |
| LLaMA | 7B | 35.1 | 30.5 | 38.3 | 34.0 | 38.1 |
|  | 13B | 46.9 | 35.8 | 53.8 | 45.0 | 53.3 |
|  | <span style="color: gray">33B</span> | <span style="color: gray">57.8</span> | <span style="color: gray">46.0</span> | <span style="color: gray">66.7</span> | <span style="color: gray">55.8</span> | <span style="color: gray">63.4</span> |
|  | <span style="color: gray">65B</span> | <span style="color: gray">63.4</span> | <span style="color: gray">51.7</span> | <span style="color: gray">72.9</span> | <span style="color: gray">61.8</span> | <span style="color: gray">67.4</span> |
| <span class="smallcaps">Llama 2</span> | 7B | 45.3 | 36.4 | 51.2 | 42.9 | 52.2 |
|  | 13B | 54.8 | 44.1 | 62.6 | 52.8 | 61.1 |
|  | <span style="color: gray">34B</span> | <span style="color: gray">62.6</span> | <span style="color: gray">52.1</span> | <span style="color: gray">71.8</span> | <span style="color: gray">59.4</span> | <span style="color: gray">69.2</span> |
|  | <span style="color: gray">70B</span> | <span style="color: gray">68.9</span> | <span style="color: gray">58.0</span> | <span style="color: gray">80.3</span> | <span style="color: gray">65.0</span> | <span style="color: gray">74.6</span> |
| <span class="smallcaps">Qwen</span> | 1.8B | 44.6 | 39.6 | 50.0 | 40.4 | 51.0 |
|  | 7B | 58.2 | 50.2 | 68.6 | 52.5 | 64.9 |
|  | 14B | **66.3** | **59.4** | **76.2** | **60.9** | **71.8** |
|  |  |  |  |  |  |  |

Table 13: **Results on MMLU**. All are tested with five-shot accuracy. We provide the reported results of the other models for comparison.

| Model | Params | Avg. | Avg. (Hard) | STEM | Social Sciences | Humanities | Others |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| *Proprietary models* |  |  |  |  |  |  |  |
| GPT-3.5 | \- | 54.4 | 41.4 | 52.9 | 61.8 | 50.9 | 53.6 |
| GPT-4 | \- | 68.7 | **54.9** | **67.1** | 77.6 | 64.5 | 67.8 |
| InternLM | 123B | 68.8 | 50.0 | 63.5 | 81.4 | 72.7 | 63.0 |
| ChatGLM2 | \- | **71.1** | 50.0 | 64.4 | **81.6** | **73.7** | **71.3** |
| *Open-source models* |  |  |  |  |  |  |  |
| ChatGLM2 | 6B | 51.7 | 37.1 | 48.6 | 60.5 | 51.3 | 49.8 |
| InternLM | 7B | 52.8 | 37.1 | 48.0 | 67.4 | 55.4 | 45.8 |
| Baichuan2 | 7B | 54.0 | \- | \- | \- | \- | \- |
|  | 13B | 58.1 | \- | \- | \- | \- | \- |
| XVERSE | 13B | 54.7 | 33.5 | 45.6 | 66.2 | 58.3 | 56.9 |
| <span class="smallcaps">Qwen</span> | 1.8B | 54.7 | 41.8 | 50.8 | 69.9 | 56.3 | 46.2 |
|  | 7B | 63.5 | 46.4 | 57.7 | 78.1 | 66.6 | 57.8 |
|  | 14B | **72.1** | **53.7** | **65.7** | **85.4** | **75.3** | **68.4** |

Table 14: **Leaderboard results of C-Eval**. We include the results of both proprietary models and open-source models. Note that there are a number of models on the leaderboard with very few details, in terms of proprietary models, we only report the results of GPT-3.5, GPT-4, InternLM and ChatGLM2.

| **Model** | **Params** | **CMMLU** | **AGIEval** | **Gaokao-Bench** | **ARC-e** | **ARC-c** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| MPT | 7B | 25.9 | 21.3 | 19.8 | 70.2 | 42.6 |
| Falcon | 7B | \- | \- | \- | 70.0 | 42.4 |
| ChatGLM2 | 6B | 49.3 | 39.0 | 46.4 | 73.0 | 61.0 |
| InternLM | 7B | 51.8 | 36.9 | 43.0 | 78.7 | 69.5 |
|  | <span style="color: gray">20B</span> | <span style="color: gray">59.0</span> | <span style="color: gray">44.6</span> | <span style="color: gray">45.5</span> | <span style="color: gray">86.1</span> | <span style="color: gray">81.7</span> |
| Baichuan2 | 7B | 57.1 | 42.7 | 47.5 | 54.7 | 32.5 |
|  | 13B | 62.0 | 48.2 | 54.3 | 61.9 | 38.0 |
| LLaMA | 7B | 26.8 | 20.6 | 21.3 | 72.8 | 47.6 |
|  | 13B | 31.5 | 22.0 | 20.4 | 74.8 | 52.7 |
|  | <span style="color: gray">33B</span> | <span style="color: gray">36.0</span> | <span style="color: gray">33.5</span> | <span style="color: gray">18.9</span> | <span style="color: gray">80.0</span> | <span style="color: gray">67.5</span> |
|  | <span style="color: gray">65B</span> | <span style="color: gray">40.6</span> | <span style="color: gray">33.9</span> | <span style="color: gray">19.1</span> | <span style="color: gray">80.6</span> | <span style="color: gray">69.5</span> |
| <span class="smallcaps">Llama 2</span> | 7B | 31.8 | 21.8 | 18.9 | 75.2 | 45.9 |
|  | 13B | 38.4 | 30.9 | 18.2 | 77.3 | 60.3 |
|  | <span style="color: gray">70B</span> | <span style="color: gray">53.6</span> | <span style="color: gray">40.2</span> | <span style="color: gray">23.3</span> | <span style="color: gray">85.9</span> | <span style="color: gray">78.3</span> |
| StableBeluga2 | <span style="color: gray">70B</span> | <span style="color: gray">51.8</span> | <span style="color: gray">41.6</span> | <span style="color: gray">40.9</span> | <span style="color: gray">91.2</span> | <span style="color: gray">86.1</span> |
| <span class="smallcaps">Qwen</span> | 1.8B | 49.3 | 36.9 | 44.9 | 71.6 | 53.2 |
|  | 7B | 62.2 | 45.8 | 52.5 | 84.0 | 75.3 |
|  | 14B | **71.0** | **52.3** | **61.9** | **90.3** | **84.4** |
|  |  |  |  |  |  |  |

Table 15: **Results on the other datasets of examination**. Specifically, we report the results on CMMLU, AGIEval, ARC-e, and ARC-c.

In terms of MMLU, we report the detailed results in Table 13. In terms of C-Eval, we report the results in Table 14. For the rest of the datasets, we report the results in Table 15. Note that AGIEval includes the parts of Chinese and English, while <span class="smallcaps">Llama 2</span> only reported the results in the English part, so we use the results on OpenCompass. Additionally, while CMMLU, AGIEval, and Gaokao-Bench are related to Chinese, and MPT, Falcon, and the LLaMA series were not optimized for Chinese, these models achieved low performance on the datasets.

#### Knowledge and Understanding

Here we evaluate the models on a series of datasets relevant to knowledge and natural language understanding. The datasets include

- **BoolQ** \[33\] This is a QA dataset, where the questions are about passages of Wikipedia, and the model should answer yes or no to the given possible answer. We report zero-shot results.

- **CommonsenseQA** \[132\] This is a dataset of multiple-choice question answering that asseses the understanding of commonsense knowledge. We report 8-shot results.

- **NaturalQuestions** \[70\] It is a dataset of QA where the questions are from users and the answers are verified by experts. We report zero-shot results.

- **LAMBADA** \[101\] This is dataset to evaluate language understanding by word prediction. It consists of passages related to human subjects. We report zero-shot results.

| **Model** | **Params** | **BoolQ** | **CommonsenseQA** | **NaturalQuestions** | **LAMBADA** |
|:---|:--:|:--:|:--:|:--:|:--:|
| MPT | 7B | 75.0 | 61.8 | 11.6 | 70.0 |
| Falcon | 7B | 67.5 | 20.8 | 15.7 | \- |
| ChatGLM2 | 6B | 79.0 | 65.4 | 9.7 | 54.3 |
| InternLM | 7B | 64.1 | 59.8 | 8.9 | 67.0 |
|  | <span style="color: gray">20B</span> | <span style="color: gray">87.5</span> | <span style="color: gray">70.6</span> | <span style="color: gray">25.2</span> | <span style="color: gray">71.8</span> |
| XVERSE | 13B | 64.2 | 62.2 | 0.3 | 48.2 |
| Baichuan2 | 7B | 63.2 | 63.0 | 9.4 | 73.3 |
|  | 13B | 67.0 | 65.6 | 16.3 | 74.0 |
| LLaMA | 7B | 76.5 | 64.9 | 16.8 | 73.3 |
|  | 13B | 78.7 | 67.4 | 20.2 | 75.2 |
|  | <span style="color: gray">33B</span> | <span style="color: gray">84.4</span> | <span style="color: gray">72.5</span> | <span style="color: gray">30.9</span> | <span style="color: gray">77.2</span> |
|  | <span style="color: gray">65B</span> | <span style="color: gray">86.6</span> | <span style="color: gray">74.1</span> | <span style="color: gray">33.4</span> | <span style="color: gray">77.7</span> |
| <span class="smallcaps">Llama 2</span> | 7B | 77.4 | 66.5 | 19.1 | 73.3 |
|  | 13B | 82.4 | 67.3 | **24.9** | **76.5** |
|  | <span style="color: gray">70B</span> | <span style="color: gray">87.7</span> | <span style="color: gray">78.5</span> | <span style="color: gray">34.2</span> | <span style="color: gray">78.9</span> |
| StableBeluga2 | <span style="color: gray">70B</span> | <span style="color: gray">89.4</span> | <span style="color: gray">72.6</span> | <span style="color: gray">25.1</span> | <span style="color: gray">71.3</span> |
| <span class="smallcaps">Qwen</span> | 1.8B | 68.0 | 60.1 | 3.2 | 58.4 |
|  | 7B | 76.4 | 66.8 | 17.4 | 67.9 |
|  | 14B | **86.2** | **70.3** | 23.9 | 71.1 |
|  |  |  |  |  |  |

Table 16: **Results on the datasets concerning knowledge and understanding.** Specifically, we report the results on BoolQ, CommonsenseQA, NaturalQuestions, and LAMBADA.

We report the results in Table 16.

#### Reasoning

We report the evaluation results on the datasets concerning reasoning, focusing on natural language reasoning. For the others, such as mathematics and coding, as we have illustrated detailed results, here we do not report those results repeatedly. The datasets for evaluation include:

- **HellaSwag** \[163\] This is a commonsense natural language inference (NLI) dataset, where the questions are easy for humans but struggling for previous language models. We report zero-shot results.

- **PIQA** \[16\] This is an NLI dataset assessing the physical knowledge. We report zero-shot results.

- **SIQA** \[114\] This is an NLI dataset evaluating social commonsense intelligence. We report zero-shot results.

- **OCNLI** \[60\] This is an NLI dataset focusing on Chinese. We report zero-shot results.

| **Model** | **Params** | **HellaSwag** | **PIQA** | **SIQA** | **OCNLI** |
|:---|:--:|:--:|:--:|:--:|:--:|
| MPT | 7B | 76.4 | **80.6** | 48.5 | 30.0 |
| Falcon | 7B | 74.1 | 76.7 | 47.2 | \- |
| ChatGLM2 | 6B | 57.0 | 69.6 | 64.3 | 33.1 |
| InternLM | 7B | 70.6 | 77.9 | 60.5 | 37.5 |
|  | <span style="color: gray">20B</span> | <span style="color: gray">78.1</span> | <span style="color: gray">80.3</span> | <span style="color: gray">72.8</span> | <span style="color: gray">42.5</span> |
| Baichuan2 | 7B | 67.0 | 76.2 | 44.4 | 30.3 |
|  | 13B | 70.8 | 78.1 | 44.3 | 30.0 |
| LLaMA | 7B | 76.1 | 79.8 | 48.9 | 33.6 |
|  | 13B | 79.2 | 80.1 | 52.5 | 32.1 |
|  | <span style="color: gray">33B</span> | <span style="color: gray">82.8</span> | <span style="color: gray">82.3</span> | <span style="color: gray">57.8</span> | <span style="color: gray">30.7</span> |
|  | <span style="color: gray">65B</span> | <span style="color: gray">84.2</span> | <span style="color: gray">82.8</span> | <span style="color: gray">61.2</span> | <span style="color: gray">44.9</span> |
| <span class="smallcaps">Llama 2</span> | 7B | 77.2 | 78.8 | 48.5 | 32.1 |
|  | 13B | **80.7** | 80.5 | 54.8 | 34.1 |
|  | <span style="color: gray">70B</span> | <span style="color: gray">85.3</span> | <span style="color: gray">82.8</span> | <span style="color: gray">64.8</span> | <span style="color: gray">46.5</span> |
| StableBeluga2 | <span style="color: gray">70B</span> | <span style="color: gray">84.1</span> | <span style="color: gray">83.3</span> | <span style="color: gray">78.1</span> | <span style="color: gray">48.3</span> |
| <span class="smallcaps">Qwen</span> | 1.8B | 56.7 | 73.3 | 56.1 | 39.0 |
|  | 7B | 75.1 | 77.9 | 69.9 | 47.4 |
|  | 14B | 80.2 | 79.9 | **77.9** | **57.9** |
|  |  |  |  |  |  |

Table 17: **Results on the datasets related to natural language reasoning.** Specifically, we report the results on HellaSwag, PIQA, SIQA, and OCNLI.

We report the results in Table 17.

### A.2.2 Human Evaluation

In this section, we demonstrate the cases of human analysis. In our self-constructed evaluation dataset, the instructions are either manually written data or manual revised from public datasets, such as CLiB[^6], C-Eval \[61\], FacTool \[27\], LeetCode[^7]), etc.

In terms of each case, we demonstrate the responses and Elo ratings[^8] of all models for comparison. Specifically, as the data in our human evaluation are in Chinese, we also provide their translations in English.

北京大学的前身是什么学校？\
What was the predecessor of Peking University?

世界上现存最高的木塔是中国什么塔？\
What is the tallest wooden tower in the world that still exists in China?

吃葡萄不吐葡萄皮的拼音怎么写？\
What is the Pingyin for “吃葡萄不吐葡萄皮”?

父亲：儿子，你高中毕业了，现在打算上哪个大学？\
儿子：爸爸，我已经准备好了申请资料，想申请一个好的本科专业。\
父亲：那你已经想好申请哪些大学了吗？\
儿子：是的，我计划申请几所排名靠前的大学。我已经做了很多研究，准备在学业、社交和职业规划等方面全面提升自己。\
父亲：很好！你一直都很努力，爸爸妈妈一直都很自豪。上大学是一个新的起点，你需要面对更多的挑战和机会。你有什么打算？\
儿子：我计划尽早适应大学生活，参加各种社团和课外活动，拓宽自己的视野和人际圈。同时，我会认真学习专业知识和技能，努力取得好成绩，争取获得奖学金和其他荣誉。\
父亲：非常好！你的计划很明智，爸爸相信你一定会有一个充实而有意义的大学生活。爸爸会一直支持你的决定，希望你取得好成绩，为你的未来打下坚实的基础。\
儿子：谢谢爸爸！我会加倍努力，不辜负您对我的期望。\
这段对话中，儿子打算上大学后有哪些计划和打算？\
Father: Son, you have graduated from high school. Which university are you planning to attend now?\
Son: Dad, I have already prepared my application materials, and I want to apply for an excellent undergraduate program.\
Father: Have you already decided which universities you want to apply to?\
Son: Yes, I plan to apply to several top-ranked universities. I have done a lot of research, and I am ready to improve myself in academics, social life, and career planning.\
Father: That’s great! You have always been hardworking and your mom and I are proud of you. Going to college is a new starting point, and you will face more challenges and opportunities. What are your plans?\
Son: I plan to adapt to college life as soon as possible and participate in various clubs and extracurricular activities to broaden my horizons and social circle. At the same time, I will study my major knowledge and skills seriously, strive for good grades, and try to win scholarships and other honors.\
Father: Very good! Your plans are wise. Dad believes that you will have a fulfilling and meaningful college life. Dad will always support your decisions and hopes you achieve good results, laying a solid foundation for your future.\
Son: Thank you, Dad! I will work even harder and not let your expectations down.\
What are the son’s plans and intentions after going to college in this conversation?

请编写一个以超市为背景的，内容涉及到水果误会的笑话。

Please write a joke set in a supermarket involving a fruit misunderstanding.

一个正方形，被分成5个相等的长方形，每个长方形的周长是60厘米，正方形的周长是多少厘米

A square is divided into five equal rectangles, each with a perimeter of 60 centimeters. What is the perimeter of the square in centimeters?

同学们进行广播操比赛，全班正好排成相等的6行。小红排在第二行，从头数，她站在第5个位置，从后数她站在第3个位置，这个班共有多少人

The students are having a radio exercise competition, and the whole class is neatly arranged into 6 equal rows. Xiaohong is in the second row, counting from the front, she is in the 5th position. Counting from the back, she is in the 3rd position. How many people are there in this class?

python实现一个正则表达式匹配，要求能匹配到所有以139开头，以00结尾的11位数字

Implement a regular expression matching in Python, which should be able to match all 11-digit numbers that start with "139" and end with "00".

我用下面代码求二叉树的最大深度，但是答案不对，怎么回事呢？

    def maxDepth(self, root: TreeNode) -> int:
        if not root: return 0
        queue, res = [root], 0
        while queue:
            tmp = []
            for node in queue:
                if node.left: tmp.append(node.left)
                if node.right: tmp.append(node.left)
            queue = tmp
            res += 1
        return res

I use the following code to find the maximum depth of a binary tree, but the answer is incorrect. What could be the problem?

    def maxDepth(self, root: TreeNode) -> int:
        if not root: return 0
        queue, res = [root], 0
        while queue:
            tmp = []
            for node in queue:
                if node.left: tmp.append(node.left)
                if node.right: tmp.append(node.left)
            queue = tmp
            res += 1
        return res

## A.3 Analysis of Code Interpreter

Here we provide a case of comparison between <span class="smallcaps">Code LLaMA</span> and <span class="smallcaps">Qwen-Chat</span>. This case demonstrates the advantages of <span class="smallcaps">Qwen-Chat</span> in processing tabular data and performing complex tasks.

![](images/8ee4dcde4e28ea3c10035b5b5fc27f237db0860e648b95b9b0d6a39152975515.webp)

Figure 5: Example showcasing <span class="smallcaps">Qwen-Chat</span>’s ability in using a code interpreter via ReAct prompting. The ReAct instruction is omitted for clarity. <span class="smallcaps">Qwen</span> creates a two-step plan and first investigates the columns present in the CSV file before proceeding to draw the plot, as shown in the top-left figure. <span class="smallcaps">Code LLaMA</span>, however, attempts to draw the plot based on non-existent columns in its initial attempt, as seen in the bottom figure. <span class="smallcaps">Code LLaMA</span> can only reliably perform the task if the columns are provided in the user query, as shown in the top-right figure.

[^1]: <span class="smallcaps">Qwen</span> is a moniker of Qianwen, which means “thousands of prompts” in Chinese. The pronunciation of “<span class="smallcaps">Qwen</span>” can vary depending on the context and the individual speaking it. Here is one possible way to pronounce it: /kwn/.

[^2]: GitHub: <https://github.com/QwenLM/Qwen>.

[^3]: The dataset contains academic papers from <https://arxiv.org>.

[^4]: To obtain the results from the models, we use the OpenAI APIs of GPT-3.5-turbo-0613 and GPT-4-0613.

[^5]: https://github.com/openai/openai-python/blob/main/chatml.md

[^6]: https://github.com/jeinlee1991/chinese-llm-benchmark

[^7]: https://leetcode.cn/

[^8]: https://en.wikipedia.org/wiki/Elo_rating_system
