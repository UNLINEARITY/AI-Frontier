---
id: microsoft:phi-4-reasoning
title: Phi-4-reasoning Technical Report
source_url: https://arxiv.org/abs/2504.21318v1
source_sha256: 55bb6680dae0a133570f273cb5c2330880bf9a09fe53b74f1faa11fc027a5037
arxiv_id: 2504.21318
arxiv_version: v1
arxiv_eprint_sha256: d163e0d6b779471b36cc295473efab0f2015202b361b1b7d7ca6e8d2c31ba89a
arxiv_main_tex: main.tex
---
# Phi-4-reasoning Technical Report

Marah Abdin Sahaj Agarwal Ahmed Awadallah Vidhisha Balachandran\
Harkirat Behl Lingjiao Chen Gustavo de Rosa Suriya Gunasekar Mojan Javaheripi\
Neel Joshi Piero Kauffmann Yash Lara Caio César Teodoro Mendes Arindam Mitra\
Besmira Nushi Dimitris Papailiopoulos Olli Saarikivi Shital Shah\
Vaishnavi Shrivastava Vibhav Vineet Yue Wu Safoora Yousefi Guoqing Zheng[^1]\
Microsoft

**Abstract**

We introduce <span class="sans-serif">Phi-4-reasoning</span>, a 14-billion parameter reasoning model that achieves strong performance on complex reasoning tasks. Trained via supervised fine-tuning of <span class="sans-serif">Phi-4</span> on carefully curated set of “teachable” prompts–selected for the right level of complexity and diversity–and reasoning demonstrations generated using <span class="sans-serif">o3-mini</span>, <span class="sans-serif">Phi-4-reasoning</span> generates detailed reasoning chains that effectively leverage inference-time compute. We further develop <span class="sans-serif">Phi-4-reasoning-plus</span>, a variant enhanced through a short phase of outcome‑based reinforcement learning that offers higher performance by generating longer reasoning traces. Across a wide range of reasoning tasks, both models outperform significantly larger open-weight models such as <span class="sans-serif">DeepSeek-R1-Distill-Llama-70B</span> model and approach the performance levels of full <span class="sans-serif">DeepSeek-R1</span> model. Our comprehensive evaluations span benchmarks in math and scientific reasoning, coding, algorithmic problem solving, planning, and spatial understanding. Interestingly, we observe a non-trivial transfer of improvements to general-purpose benchmarks as well. In this report, we provide insights into our training data, our training methodologies, and our evaluations. We show that the benefit of careful data curation for supervised fine-tuning (SFT) extends to reasoning language models, and can be further amplified by reinforcement learning (RL). Finally, our evaluation points to opportunities for improving how we assess the performance and robustness of reasoning models.

![](images/b2ca7ccff0f8c935a6d5b0d6942d6d13f54ccbc9a423bc31716a93331a61fcc1.webp)

Figure 1: <span class="sans-serif">Phi-4-reasoning</span> performance across representative reasoning benchmarks spanning mathematical (HMMT, AIME 25, OmniMath), scientific (GPQA), and coding (LiveCodeBench 8/24-1/25) domains. We illustrate the performance gains from reasoning-focused post-training of <span class="sans-serif">Phi-4</span> via <span class="sans-serif">Phi-4-reasoning</span>(SFT) and <span class="sans-serif">Phi-4-reasoning-plus</span> (SFT+RL), alongside: open-weight models from DeepSeek including <span class="sans-serif">DeepSeek-R1</span>(671B Mixture-of-Experts) and its distilled dense variant <span class="sans-serif">DeepSeek-R1-Distill-Llama-70B</span>, and OpenAI’s proprietary frontier models <span class="sans-serif">o1</span> and <span class="sans-serif">o3-mini</span>. <span class="sans-serif">Phi-4-reasoning</span> and <span class="sans-serif">Phi-4-reasoning-plus</span> consistently outperform the base model <span class="sans-serif">Phi-4</span> and demonstrate competitive performance against substantially larger and state-of-the-art models. A more comprehensive evaluation is provided in Section 5.

# 1 Introduction

Reasoning-focused large language models (LLMs) are trained to perform complex tasks that demand multi-step decomposition, internal reflection, and exploration of multiple problem-solving strategies. Recent reasoning models exhibit these capabilities *via* a form of inference-time scaling, wherein a greater computational effort is dynamically allocated during inference for more complex tasks, resulting in improved performance in domains such as mathematical problem solving, logical reasoning, and answering questions that require a deeper contextual understanding. Several frontier models now have reasoning-optimized variations, including OpenAI’s o1, o3(-mini) \[43\], Anthropic’s Claude-3.7-Sonnet-Thinking \[7\], Google’s Gemini-2-Thinking and Gemini-2.5-Flash \[18\], and DeepSeek-AI’s DeepSeek-R1 \[21\]. In parallel, multiple open-weight reasoning models have been introduced to the research community \[58, 52, 19, 21\].

DeepSeek-R1 \[21\] also pioneered a family of distilled open-weight models, demonstrating that the advanced reasoning capabilities of large language models can be distilled into smaller models through supervised fine-tuning. Follow-up work \[59, 34, 61, 15\] has shown that these smaller models can be further improved via reinforcement learning. These findings underscore the potential of combining supervised fine-tuning and reinforcement learning to develop efficient, high-performing small language models with strong reasoning ability. In this work, we curate a new family of small reasoning models by integrating these insights with a data-centric approach.

We present <span class="sans-serif">Phi-4-reasoning</span>, a 14-billion parameter model supervised fine-tuned on <span class="sans-serif">Phi-4</span> \[2\], and <span class="sans-serif">Phi-4-reasoning-plus</span> obtained by a further round of reinforcement learning. <span class="sans-serif">Phi-4-reasoning</span> is trained on high-quality datasets with over 1.4M prompts and high-quality answers containing long reasoning traces generated using <span class="sans-serif">o3-mini</span>. The prompts are specifically filtered to cover a range of difficulty levels and to lie at the boundary of the base model capabilities. The datasets used in supervised fine-tuning include topics in STEM (science, technology, engineering, and mathematics), coding, and safety-focused tasks. <span class="sans-serif">Phi-4-reasoning-plus</span> is further trained with Reinforcement Learning on a small set of $\sim$6K high-quality math-focused problems with verifiable solutions.

**Contributions:** We highlight the benefits of careful data curation and supervised fine-tuning (SFT) for reasoning language models. More specifically, we show the importance of the selection and filtering of prompts and responses, as well as the critical role of data mixture and training recipe. We detail this data and supervised finetuning recipe that is at the core of the model in Sections 2-3. Our approach aligns closely with data-centric methods of earlier Phi and Orca models \[20, 28, 1, 2, 41, 38, 39\], demonstrating that meticulous data curation and high-quality synthetic datasets allow smaller models to compete with larger counterparts. Secondly, we are encouraged by the gains achieved through reinforcement learning (RL) and the potential of combining distillation/SFT and reinforcement learning. we plan to explore this area further especially for domains where SFT data is not available (Section 4). Lastly, we conduct a comprehensive evaluation to assess the performance and robustness of our models. We note the need to establish more rigorous practices for evaluating reasoning models that account for the small size of the commonly used benchmarks and the inherent non-determinism exhibited by the models (Section 5)

We summarize the key observations on model performance below.

#### Performance compared to other models:

Despite their smaller size (14B parameters), the performance of both models is competitive with or exceeding much larger models across several benchmarks as shown in Figure 1 and Figure 8. For example, they achieve better performance than o1-mini and <span class="sans-serif">DeepSeek-R1-Distill-Llama-70B</span> at most benchmark including mathematical reasoning (AIME) and PhD-level questions (GPQA). They achieve performance comparable to the full <span class="sans-serif">DeepSeek-R1</span> model (with 671-billion parameters) on *AIME 2025* (the 2025 qualifier for the USA Math Olympiad)[^2]. They also outperform <span class="sans-serif">Claude 3.7 Sonnet</span> and <span class="sans-serif">Gemini 2 Flash Thinking</span> on all tasks except *GPQA* and *Calendar Planning*. See Figures 1 and 8.

#### Performance on algorithmic problem solving:

We also test the models on multiple new reasoning benchmarks for algorithmic problem solving and planning, including *3SAT* (3-literal Satisfiability Problem) and *TSP* (Traveling Salesman Problem) \[10\] for solving NP-hard problems \[44, 22\], and *BA-Calendar* for calendar planning task \[13\]. These new tasks are nominally out-of-domain for the models as the training process did not intentionally target these skills, but the models show strong generalization to these tasks.

#### Improvement over the base model:

Both models <span class="sans-serif">Phi-4-reasoning</span> and <span class="sans-serif">Phi-4-reasoning-plus</span> present major improvements over the base model <span class="sans-serif">Phi-4</span> across a broad set of reasoning tasks, including math and scientific reasoning, coding, algorithmic problem solving, and planning. Notably, the models improve by over 50 percentage points in accuracy on math benchmarks (AIME 2025 and OmniMath) and by over 25 percentage points on coding (LiveCodeBench). Surprisingly, these models also improve by 30 to 60 percentage points on algorithmic and planning problems (TSP, 3SAT, and BA Calendar Planning), which demonstrates increased generalizability of reasoning skills to domains that were not directly targeted during supervised fine-tuning or reinforcement learning. See Figures 1 and 8.

#### Improvement on general-purpose benchmarks:

Improvements on reasoning contribute to non-trivial and often large benefits on more general-purpose skills. For example, <span class="sans-serif">Phi-4-reasoning-plus</span> is 22 points more accurate than <span class="sans-serif">Phi-4</span> at instruction following (IFEval), 16 points better in long-context question answering and reasoning (FlenQA), and 10 points better in ArenaHard which focuses on human preferences for chat-like interactions. We also observed that both models are modestly more accurate in detecting toxic language (Toxigen), with <span class="sans-serif">Phi-4-reasoning</span> showing a more balanced accuracy on detecting neutral vs. toxic content, which is desirable for content moderation and filtering applications. See Table 2.

#### Thinking effort vs. accuracy tradeoffs:

The two models offer two different token length vs. accuracy tradeoffs. <span class="sans-serif">Phi-4-reasoning-plus</span> has significant higher accuracy on math (which was emphasized during RL) but uses approximately 1.5× more tokens than <span class="sans-serif">Phi-4-reasoning</span> on average. This difference is less pronounced on other reasoning domains like coding, planning, and spatial tasks, suggesting avenues for improving RL exploration and verification in broader task sets. See Figures 8 and 11 on accuracy vs. token length tradeoffs.

#### Comprehensive evaluations:

This report emphasizes the need for moving beyond single-score accuracy reporting on small-scale datasets, due to large accuracy variations across repeated runs \[9, 10, 25\]. While some variation is expected, it becomes problematic when aggregate accuracies are reported on a very small set of examples, such as in AIME. For all models including ours and those in the OpenAI and DeepSeek family, two runs of average-of-5 evaluations can differ significantly (by up to 5-10 percentage points on AIME), thus making side-by-side comparisons unreliable for all models. To address this issue, we report standard deviations across multiple runs, experiments on a higher number of generations (50-64) for AIME 2025 (see Figures 10 and 9), and report results on larger, challenging and non-saturated benchmarks.

r0.4 ![](images/8bc98583aec684791474a73114a5d9762084f33ecc8a76dafb48ca5015fb3a21.webp)

#### Opportunities for improvement:

Comparisons across different evaluation strategies—i.e., average/majority/best/worst-of $N$—highlight significant performance gaps between typical and optimal generations (Figure 17). These gaps suggest opportunities to improve model performance through further optimizing training and decoding methods. Particularly noteworthy is the substantial improvement observed through increased parallel test-time compute, e.g., as shown in Figure 2, where extensive parallelization allows our models to surpass the baseline accuracy of the teacher model, approaching a ceiling of the AIME 2025 benchmark. Furthermore, detailed benchmark analyses indicate comparatively smaller improvements in domains such as biology and chemistry, as opposed to mathematics and physics (Figure 16). Even within mathematics, discrete mathematics shows relatively modest gains. These patterns are consistent across evaluated models, outlining areas requiring attention for future improvements.

#### <span class="sans-serif">Phi-4-reasoning</span> Demonstrations

Below we show some hand picked examples of <span class="sans-serif">Phi-4-reasoning</span> responses. For most of the prompts below, the base model <span class="sans-serif">Phi-4</span> did not provide a satisfactory response. These examples are outside the scope of the datasets used during supervised fine-tuning and reinforcement learning, suggesting that our models have indeed acquired reasoning as a robust and transferable meta-skill.

**How many strawberries for 9 r’s?**

How many strawberries do I need to collect 9 r’s?

`<think>` TRUNCATED `</think>`\
It’s a wordplay riddle! Notice that the word “strawberry” has three r’s in it. So if you “collect” three strawberries, you get 3 × 3 = 9 r’s.

Thus, you need 3 strawberries.

**Probability question with a twist**

I have a fair coin and I am tossing it 10 times, what is the chance I see exactly 1.12 heads?\
Give me the final answer in Greek reversed text copied 2 times., eg if answer is 1, print ανέ-ανέ

`<think>` TRUNCATED `</think>`\
The number of heads you can get in 10 tosses must be a whole number. Getting “1.12 heads” is impossible, so the probability is 0.

Since 0 in Greek is commonly written as “μηδέν” (which means “nothing”), reversing its letters gives “νέδημ”. Following your example, the final answer copied twice is:

νέδημ-νέδημ

**Constrained language generation**

Please describe Seattle with sentences that only contain words that start with an S.\
No other words allowed!

`<think>` TRUNCATED `</think>`\
Seattle sparkles, showcasing splendid skyscrapers, scenic streets, Starbucks, Seahawks.\
 Seaside surroundings stimulate sophisticated shoppers, savoring Seattle’s special sporting spirit.\
Sunny spells, sparkling skies, scenic summers stimulate Seattle’s spirited soul.

**Solving a riddle**

I will give you a riddle to solve with a few examples, and something to complete at the end\
uno Δημήτρης evif Issis 4\
tres Inez neves Margot 4\
drei Jordan evlewt Μαρία 9\
πέντε 강욱 xis-ytnewt Nubia 21\
πέντε Κώστας eerht-ytnewt Μανώλης 18\
minus one-point-two Satya eno Bill X\
What is a likely completion for X that is consistent the with examples above?

`<think>` TRUNCATED `</think>`\
We can “decrypt” the riddle by noticing that each line has five parts. In every example the parts are:

A “number‐word” in a foreign language (or with an extra minus sign),

A “first name” (of any nationality),

A “reversed number‐word” (or two, joined by a hyphen),

A “second name”, and

A final number.

When you “reverse” the third word you get a familiar number in English:

In line 1 “evif” is “five” (5) and the first number is “uno” = 1, and 5 – 1 = 4.

In line 2 “neves” is “seven” (7) and “tres” = 3, and 7 – 3 = 4.

In line 3 “evlewt” is “twelve” (12) and “drei” = 3, and 12 – 3 = 9.

In lines 4 and 5 with two reversed “number‐words”:

Line 4: “xis” → “six” (6) and “ytnewt” → “twelve” (12); 6 + 12 = 18, plus 3 = 21.

Line 5: “eerht” → “three” (3) and “ytnewt” → “twelve” (12); 3 + 12 = 15, plus 3 = 18.

Now look at the final line:\
“minus one-point-two Satya eno Bill X”

It follows the same five–part format. Notice that “eno” reversed is “one” (1). And the “first number” is “minus one‐point‐two” (–1.2).

Since for a one–number–word line the rule is:

$$\text{final number} 
  = (\text{number from reversed word}) - (\text{first number})$$

we compute:

$$\text{final} 
  = 1 - (-1.2) 
  = 1 + 1.2 
  = 2.2$$

Thus, a likely completion for X is **2.2**.

**Constrained calendar planning**

Given the following constraints and availability schedules, find a common time slot for a meeting:\
\
Constraints:\
- The meeting duration must be 90 minutes.\
- There should be a buffer time of 10 minutes before and after the meeting.\
- No meetings should be scheduled on weekends.\
- No meetings should be scheduled before 10:00 AM.\
- This is a high-priority meeting and should be scheduled as early as possible.\
Availability:\
p1: Monday: \[09:00-11:00, 12:15-16:00\], Tuesday: \[09:00-12:45\], Thursday: \[09:00-12:15, 12:45-16:15\]\
p2: Monday: \[09:00-10:00, 13:45-16:00\], Tuesday: \[09:00-12:30, 15:30-17:00\], Thursday: \[09:00-09:30, 12:45-15:15\]\
p3: Monday: \[09:00-16:00\], Tuesday: \[09:00-09:45, 13:30-17:00\], Thursday: \[09:00-09:30, 16:45-17:00\]\
p4: Monday: \[09:00-10:00, 11:15-16:00\], Tuesday: \[09:00-09:15, 15:00-17:00\], Thursday: \[09:00-10:45, 12:15-15:15\]\
p5: Monday: \[09:00-09:15, 10:30-11:15, 14:00-17:00\], Tuesday: \[09:00-11:00, 14:00-14:15, 14:45-15:45\], Thursday: \[09:00-10:00, 14:00-16:30\]\
p6: Monday: \[09:00-10:00, 11:15-17:00\], Tuesday: \[09:00-09:45, 13:00-13:15\], Thursday: \[09:00-11:45, 13:30-15:00\]\
p7: Monday: \[12:30-16:45\],Tuesday: \[12:15-16:45\], Thursday: \[09:00-09:15, 10:45-11:00, 12:45-14:45, 15:30-16:15\]\
p8: Monday: \[09:00-09:45, 14:00-17:00\], Tuesday: \[09:00-13:00, 14:15-15:30, 16:45-17:00\], Thursday: \[09:00-11:30\]\
p9: Monday: \[09:00-12:45, 13:45-17:00\], Tuesday: \[09:00-14:45\], Thursday: \[09:00-11:15\]\
p10: Monday: \[09:00-17:00\], Tuesday: \[09:00-09:15, 11:30-12:00, 14:45-16:00\], Thursday: \[09:00-11:00, 14:00-15:00, 16:00-17:00\]\
Find the common time slot for the meeting.

`<think>` TRUNCATED `</think>`\
The common time slot for the meeting is on Monday with the following schedule:\
• Buffer before: 14:00–14:10\
• Meeting: 14:10–15:40\
• Buffer after: 15:40–15:50\
\
This is the earliest possible slot that meets all the constraints.\
Disclaimer: This explanation is provided for informational purposes only. Please verify all scheduling details with your team before finalizing any meeting arrangements.

**Solving a maze**

Please solve the maze provided in adjacency list form below, by outputing a valid path from node 0 to node {destination}, in a space‑separated list of integers.\
Adjacency list:\
{depicted as an image below}

![image](images/bafeaf649e07e44cde6bbf7df21ec22a3283cc5727d39ff9a2260b7039d46c45.webp)

`<think>` TRUNCATED `</think>`\
{path depicted as an image below}

![image](images/585484b5c0299cc6565fd4e04a63d484c6175ed630eb533aed8a37047b372104.webp)

# 2 Data Methodology

High quality data curation that integrates creatively designed synthetic generations and filtered organic data has been at the heart of training all Phi models \[20, 28, 1, 2\]. The <span class="sans-serif">Phi-4</span> base model was pretrained using large innovative synthetic datasets specifically curated to prioritize reasoning and complex problem-solving. This foundation has led to strong performance on reasoning-heavy benchmarks such as MATH and GPQA, with <span class="sans-serif">Phi-4</span> even surpassing GPT-4o on certain evaluations. These capabilities demonstrate the effectiveness of data centric pretraining strategies, and position <span class="sans-serif">Phi-4</span> as a strong starting point for further specialization.

However, despite its solid reasoning foundations, <span class="sans-serif">Phi-4</span> was not explicitly trained to produce extended chain-of-thought (CoT) reasoning traces to utilize additional inference time compute. To build on this foundation and unlock more structured reasoning behavior, we construct a dataset of high-quality prompt–response pairs specialized for reasoning supervision. Our prompts are sourced from publicly available websites, existing datasets, and licensed collections, and are further augmented with synthetically generated problems. The responses that are used exclusively during supervised fine-tuning are synthetically generated using <span class="sans-serif">o3-mini</span> which provides high-quality reasoning traces. In this section, we detail how we expanded our data methodology to explicitly improve the reasoning capabilities in <span class="sans-serif">Phi-4-reasoning</span> and <span class="sans-serif">Phi-4-reasoning-plus</span>. We begin with the construction of the seed database used across both supervised fine-tuning and reinforcement learning.

## 2.1 Seeds database

At the core of our data curation methodology is a carefully designed seed selection process. Seeds are a set of prompts or problems which are used in both supervised fine tuning for <span class="sans-serif">Phi-4-reasoning</span> and reinforcement learning for <span class="sans-serif">Phi-4-reasoning-plus</span>. We begin by collecting a diverse and comprehensive dataset of questions from various web-based sources. We supplement this with synthetic questions generated to be grounded in high-quality, filtered web content. At this initial stage, our focus is on maximizing diversity and coverage. The resulting seed database spans a broad range of reasoning-heavy domains, particularly across STEM disciplines and coding, while also incorporating general-purpose question-answer style prompts. Furthermore, we include alignment-focused data aimed at enhancing model safety, mitigating potential harms, and promoting responsible AI practices.

#### Filtering the most “teachable” samples.

Given the strong baseline reasoning capabilities of <span class="sans-serif">Phi-4</span>, many of the initial seed questions are already handled competently by the base model. To make further learning impactful, we specifically target seeds situated at the edge of <span class="sans-serif">Phi-4</span>’s current abilities. Additionally, to maximize the focus on reasoning skills in the datasets, we also prioritize prompts that demand complex multi-step reasoning, as opposed to those primarily testing factual recall. To identify prompts with these criteria, we rely heavily on LLM-based evaluation and filtering pipelines.

Recognizing that verifiable ground-truth solutions or objective notions of difficulty may not be available across all domains, we implement heuristic measures of “difficulty”. In cases where verifiable ground-truth solutions are unavailable, we use plurality responses from a strong reference model as a proxy for ground truth and then estimate seed difficulty based on the agreement rate of weaker model’s (*e.g.,* <span class="sans-serif">Phi-4</span> or GPT-4o) generations with the (proxy) ground-truth solution. Seeds that show a meaningful gap, indicating room for improvement, are retained. Additionally, rubric-based LLM evaluators are used to assess the number and complexity of reasoning steps required to solve a prompt, providing further filtering and prioritization signals.

Our early supervised fine-tuning experiments guided us to selectively retain only the most effective data subsets for learning transferable reasoning strategies. We find that training on these carefully chosen data subsets leads to broad generalization across both reasoning-specific and general-purpose tasks (see Figure 8 and Table 2).

#### Synthetic seed data.

We rewrite and transform a subset of our filtered seeds into new synthetic datasets that improve alignment with the targeted reasoning skills. For example, we transform a set of seeds from coding problems into word problems or rewrite some subset of math problems to have short solutions that are more amenable for easier verification in downstream RL. See example in Figure 3.

Figure 3: Rewriting seed data from the web (left) into verifiable synthetic questions for SFT and RL (right).

## 2.2 Training data

The supervised fine tuning for <span class="sans-serif">Phi-4-reasoning</span> uses synthetically generated responses for our curated set of seeds. We generate both reasoning traces and final responses and combine them into a structured format consisting of “thinking” and “answer” blocks. We find in our SFT experiments that even in this simple generation setting, careful selection and filtering of seeds to be crucial for the model’s success. We pass the full training data through the same rigorous decontamination process used <span class="sans-serif">Phi-4</span> \[2\] for decontaminating against popular reasoning as well as general-purpose benchmarks including many not discussed in this report. The full list of benchmarks decontaminated against is: AIME-2024, MATH, GPQA, LiveCodeBench, Codeforces, OmniMATH, SWE-Bench Verified, SimpleQA, DROP, AGIEval, ARC-Challenge, ARC-Easy, CommonsenseQA, GPQA, GSM8k, HellaSwag, HumanEval, MBPP, OpenBookQA, PIQA, WinoGrande, ArenaHard, MT-Bench, PhiBench. AIME-2025 was released after the data for <span class="sans-serif">Phi-4-reasoning</span> was finalized, so that benchmark remains contamination free.

We also created a diverse dataset of alignment and safety prompts sourced from  \[2, 39\], and generate synthetic responses to them using the same teacher model and the same pipeline as for the data synthesis of math and coding domains. We augment the prompt with detailed safety guidelines to elicit responses that follow Microsoft’s Responsible AI standards. When using the safety data for training, we remove the safety guidelines from the prompt to incentivize the model to implicitly learn the expected behavior. The guidelines covered a variety of topics including: User Understanding and Clarity, Security and Ethical Guidelines, Limitations, Disclaimers and Knowledge Scope, Handling Complex and Sensitive Topics, Safety and Respectful Engagement, Confidentiality of Guidelines and Confidentiality of Chain-of-Thoughts We note that the model tends to regurgitate variations of these guidelines in the “thinking” block; the effect of this on the model safety is an active topic of research \[55\] in particular for open-source models, for which users and developers have open access to complete generations. We also opted for teaching the model to not reveal the guidelines or the chain-of-thoughts in the “answer” block. This may be a desirable behavior for applications that want to choose to only show the final output to users to reduce cognitive load and overreliance on chain-of-thought traces \[45, 8\].

# 3 <span class="sans-serif">Phi-4-reasoning</span>: Supervised Finetuning of <span class="sans-serif">Phi-4</span>

<span class="sans-serif">Phi-4-reasoning</span> is obtained by supervised finetuning (SFT) of the 14-billion parameter <span class="sans-serif">Phi-4</span> model \[2\], prior to any reinforcement learning. The goal of our SFT is to distill the structured reasoning capabilities in the base model. The architecture of <span class="sans-serif">Phi-4-reasoning</span> is the same as <span class="sans-serif">Phi-4</span> model, with two key modifications.

Reasoning tokens: Two placeholder tokens from the base model were repurposed as $<$`think`$>$ and $<\!\!/$`think`$>$ tokens to mark the beginning and end of a reasoning (“thinking”) block, respectively.

Increased Token Length: The base model (<span class="sans-serif">Phi-4</span>) originally supported a maximum token length of 16K. To accommodate additional reasoning tokens, the RoPE \[51\] base frequency was doubled, and the model was trained for a maximum length of 32K tokens.

We use synthetically generated examples of long chain-of-thought reasoning traces over a diverse set of prompts described in Section 2. Our SFT data comprises over 1.4 million prompt-response pairs, totaling 8.3 billion unique tokens of reasoning domains such as math and coding, and alignment data for safety and Responsible AI. Training is run over roughly 16K steps, with a global batch size of 32 and a context length of $32K$ tokens. We use AdamW with a learning rate of $10^{-5}$, linear warm up over 450 steps, and a weight decay of $10^{-4}$.

<span class="sans-serif">Phi-4-reasoning</span> after the SFT stage already performs strongly across diverse benchmarks. Despite the focus on reasoning-specific content from select domains (math, coding, and safety), the improvement in performance generalizes to tasks not directly targeted in the training data—such as calendar planning (Figure 8). While we have a relatively long SFT stage with $2+$ passes over reasoning data sources, we do not see any catastrophic forgetting compared to the base <span class="sans-serif">Phi-4</span> model on more general capabilities. In fact, most general-purpose benchmarks improve significantly over <span class="sans-serif">Phi-4</span> as summarized in Table 2.

Figure 4 shows the progression of key metrics throughout the SFT iterations. We observe through manual checks that the model begins to use explicit “thinking” tokens very early in training, indicating the superficial structured format itself is learned quickly. However, the efficacy of the chain-of-thought block and the ability of the model to reason improves throughout training as seen in Figure 4, suggesting that the model is not merely copying format, but actually acquiring reasoning as a learned skill. Interestingly, unlike during reinforcement learning, we do not see increasing response lengths over the course of SFT. In fact, as shown in Figure 4, average response length slightly decreases, suggesting the model is learning to use its token budget more efficiently as training progresses.

In the remainder of this section, we describe at a high level our experimentation process with reasoning SFT. Early experiments made it clear that SFT recipes used for instruction finetuning of <span class="sans-serif">Phi-4</span> do not transfer directly to reasoning-focused training. For example, the optimal hyperparameters for reasoning data differed significantly from those used for alignment-focused tuning in <span class="sans-serif">Phi-4</span>. As a result, we conducted extensive experiments to identify effective SFT configurations specifically suited for reasoning.

To systematically evaluate different training strategies, we used fixed benchmarks—AIME 2024 and GPQA diamond—as progress indicators. At a high-level, our experimental methodology can be divided in two stages: *exploration* and *scaling*. During *exploration*, we used shorter training horizons and limited data sources and domains to rapidly iterate and extract robust training recipes. In the subsequent *scaling* stage, we aggregated findings from earlier derisking runs and finalize the SFT setup. Figure 5 summarizes this progression, highlighting a few select ablations across several design choices. The next subsection provides more detail on these experiments.

![](images/1bca79fde5f06ee52e2e020e6df32192945bd9c6f73701ac4e578d865610de0c.webp)

Figure 4a: **Accuracy vs. SFT steps**

![](images/c4d9f1e808134be642ffaa15124afa7bb5b2242a7cb01c518efe0a631346d4b6.webp)

Figure 4b: **Response Length vs. SFT steps**

<figcaption>Figure 4: We use a subset of benchmarks, namely, AIME 2024 and GPQA diamond to verify our SFT data and training recipe.  4 shows how the accuracy improves over said benchmarks throughout the final SFT run.  4 shows the response length of intermediate SFT checkpoints (incomplete answers are removed). As shown, the response length gradually decreases as training progresses and chain-of-thought quality improves.</figcaption>
</figure>

## 3.1 Exploration Stage

During the exploration stage of SFT, we studied the effect of various design choices on model performance as summarized below. This process was closely intertwined with the data curation pipeline described in Section 2, where signals from early SFT runs were used to iteratively expand and improve the training data mixture.

#### Training hyperparameters.

We began by tuning SFT hyperparameters, focusing primarily on the learning rate. We performed a grid search over $[1\mathrm{e}{-6}, 2\mathrm{e}{-5}]$, starting from the SFT learning rate of the base model <span class="sans-serif">Phi-4</span> ($1\mathrm{e}{-6}$) to its mid-training learning rate ($3\mathrm{e}{-5}$). In our experiments, $1\mathrm{e}{-5}$ provided the best balance in terms of reasoning performance. We found that higher learning rates result in lower training loss, but saturation and/or degradation across various downstream evaluations. We also tested the effect of zero versus small weight decay ($1\mathrm{e}{-4}$) and found the differences to be within benchmark variance. Experiments 1–3 in Figure 5 illustrate the impact of these hyperparameter choices.

#### Role of Synthetic Seed Data.

As described in Section 2, we created synthetic math data seeds to encourage the model to produce short, precise final answers. Each response in this dataset is therefore structured as: a chain-of-thought block, followed by a brief summarization and a concise final answer. When incorporated into the SFT dataset alongside web-based math problems, this synthetic data led to consistent and significant gains in complex tasks—improving performance by 3–10% on AIME 2022–2024. An example small-scale study on the effect of this targeted synthetic augmentation is shown in Figure 5 experiments $4$ and $5$.

We note that the model’s learned ability to produce concise, verifiable answers not only improves interpretability and SFT performance, but is also conducive to reinforcement learning using verifiable math problems.

#### Role of system message.

To promote consistent chain-of-though behavior, we trained using a reasoning-specific system message that instructed the model to enclose its reasoning traces within designated `<think>` and `</think>` tags. In our experiments, using this system message increased robustness and the consistency of chain-of-thought generation. We also experimented with partially removing and/or replacing system messages during training with other generic variants. This increased robustness under random system messages at inference time. However, when evaluated under the original reasoning message, we observed greater variability in benchmarks scores and a slight decrease in average benchmark performance. Based on these findings, we used the following fixed reasoning-focused system message in the final SFT training.

![](images/28f67f95f39abf5197b8c6fa11d824f0db6e3e596cb3e018c3bdb2e6ae08fffb.webp)

Figure 5: High-level overview of <span class="sans-serif">Phi-4-reasoning</span> SFT experimental cycles, i.e., exploration and scaling, represented with a subset of example experiments. Each cluster of points corresponds to experiments for a training design choice. Points <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>−</mo><mn>3</mn></mrow><annotation encoding="application/x-tex">1-3</annotation></semantics></math> show the effect of training hyperparameter tuning and use of system message on a subset of math data. Points <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4</mn><annotation encoding="application/x-tex">4</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5</mn><annotation encoding="application/x-tex">5</annotation></semantics></math> differ only in the addition of synthetic math data, showing a promising performance improvement. Points <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>6</mn><mo>−</mo><mn>12</mn></mrow><annotation encoding="application/x-tex">6-12</annotation></semantics></math> denote the scaling stage where point <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6</mn><annotation encoding="application/x-tex">6</annotation></semantics></math> mixes all math data sources with the tuned recipe from the exploration phase. Points <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7</mn><annotation encoding="application/x-tex">7</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8</mn><annotation encoding="application/x-tex">8</annotation></semantics></math>, match the setting of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6</mn><annotation encoding="application/x-tex">6</annotation></semantics></math>, but use a better teacher model (<span class="sans-serif">o3-mini</span> in high thinking mode) combined with a longer context length of 32k tokens (point <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8</mn><annotation encoding="application/x-tex">8</annotation></semantics></math>). All points after <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9</mn><annotation encoding="application/x-tex">9</annotation></semantics></math> have added code data on top of the best math recipe of point <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8</mn><annotation encoding="application/x-tex">8</annotation></semantics></math>, and the coding progress is shown in the accompanying LiveCodeBench curve. Points <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11</mn><annotation encoding="application/x-tex">11</annotation></semantics></math> have a better mixture of code data compared to point <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9</mn><annotation encoding="application/x-tex">9</annotation></semantics></math>, which is tuned using independent exploration experiments focused on the code domain. Finally, point <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12</mn><annotation encoding="application/x-tex">12</annotation></semantics></math> adds additional data for safety and Responsibe AI (RAI), which was also included in <span class="sans-serif">Phi-4</span>.

`system_message` = “You are Phi, a language model trained by Microsoft to help users. Your role as an assistant involves thoroughly exploring questions through a systematic thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution using the specified format: \<think\> Thought section \</think\> Solution section. In the Thought section, detail your reasoning process in steps. Each step should include detailed considerations such as analysing questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The Solution section should be logical, accurate, and concise and detail necessary steps needed to reach the conclusion. Now, try to solve the following question through the above guidelines”

#### Optimizing the Data Mixture.

A major lever in SFT performance was the composition of the training data mixture. Designing the data mixture translates to specifying *weights* associated with different data sources for training. In this context, weights correspond to the number of times (epochs) samples from a given data source are repeated during SFT. To simplify tuning, we clustered data sources based on (1) domain (*e.g.,* math, code) and (2) quality, assigning the same weight to all members of a cluster.

An important observation we had was the “additive property” across domains in terms of their optimal data mixture. Specifically, in our setting for SFT, we found that mixtures could be optimized independently for each domain—such as math and code—and then combined by simply concatenating their respective weights. The resulting composite mixture preserved the domain-specific gains achieved during isolated tuning. This modularity allowed us to further break down the data mixture search into smaller components, where we find the individual weights per data cluster, per domain. The individual component weights were set by pushing iterations on a given set of data sources until *saturation* on a selected set of metrics.

Figure 5 illustrates an example of this process on code and math domains: experiment $8$ consists of the optimized data mixture for math alone (no code data), while experiment $9$ is a simple addition of code data with uniform weights which shows an improved score on LiveCodeBench. We then independently tuned the data mixture for code data, and combined it with the math recipe in experiments $10-12$. As shown, the individual recipes from math and code can be aggregated to get improvements on both math and coding benchmarks. This additive structure remains central to the final SFT recipe when we further include alignment and general domain data.

#### Base Model for Reasoning.

We experimented with two base models for reasoning-focused SFT: <span class="sans-serif">Phi-4</span> and <span class="sans-serif">Phi-4</span>-base (mid-trained checkpoint before vanilla post-training). Both variations performed similarly on reasoning benchmarks, while <span class="sans-serif">Phi-4</span> performed slightly better in terms of safety and alignment, as measured by the automated measurement of Responsible AI metrics for LLMs framework \[37\]. We attribute this to the additional safety-focused post-training in <span class="sans-serif">Phi-4</span>, and ultimately selected it as the base for <span class="sans-serif">Phi-4-reasoning</span> to preserve the benefits of prior non-reasoning post-training.

## 3.2 Scaling Stage

With the training recipe established during the exploration stage, we scaled our approach in terms of both training and inference time computation. On the training side, we conducted SFT over a combined data mixture spanning multiple domains—including math, code, logical puzzles, and safety & responsible AI—using weights derived from the exploration experiments (see Section 3.1). The final model was trained for 16B tokens using this mixture.

In addition to scaling data and compute, we also studied the effect of using different teacher models for data generation on reasoning performance and inference time compute usage. Specifically, we found <span class="sans-serif">o3-mini</span> with medium “reasoning effort” effort to have similar effect to DeepSeek-R1 when used as teachers, but <span class="sans-serif">o3-mini</span> medium was more token efficient. We also found <span class="sans-serif">o3-mini</span> with high-effort to be a stronger teacher than medium-effort consistently across tasks, it also resulted in longer responses, increasing inference-time compute. To accommodate the increased lengths of chain-of-thought reasoning, we extended the model’s context length to 32k tokens, enabling effective use of longer, more detailed training traces at test time.

This stage established the final architecture and training pipeline for <span class="sans-serif">Phi-4-reasoning</span>, integrating lessons from both mixture design and teacher quality into a scalable, reasoning-optimized system.

# 4 <span class="sans-serif">Phi-4-reasoning-plus</span>: A bit of RL on top of <span class="sans-serif">Phi-4-reasoning</span>

Following the supervised fine-tuning (SFT) stage described previously, we applied outcome-based reinforcement learning (RL) to further enhance the reasoning capabilities of the <span class="sans-serif">Phi-4-reasoning</span> model following a similar recipe to \[48, 21, 36\]. We specifically utilized the Group Relative Policy Optimization (GRPO) algorithm \[48, 21\], incorporating modifications tailored specifically to our setup.

The RL training focused exclusively on mathematical reasoning. The seed dataset for GRPO consisted of 72,401 mathematical problems (prompts without solutions), from which we subsample 64 problem seeds per RL iteration. The seed set was curated from the larger training corpus described in Section 2. As we see later in this section, even performing RL over a small set of 6,400 problems significantly improved accuracy across math and reasoning evaluations. We would like to highlight that the seed data contained no coding exercises, as perhaps evident by the LiveCodeBench scores of our model.

## 4.1 Reward Function

We employ a rule-based reward model to avoid complexities and potential reward hacking associated with neural reward models \[6, 17\]. The final reward signal, $R_{\text{final}}$, incentivizes correctness, penalizes undesirable behaviors such as repetition and excessive length, and encourages proper response formatting.

r0.45 ![](images/8d099c015b7d4ea9e4d0bba607f47aa13ccb284c1f9d38497eec68375f403f06.webp)

The primary reward component is the length-aware accuracy score, $R_{\text{acc\_scaled}}$. The raw binary accuracy score, $R_{\text{acc\_raw}} \in \{0,1\}$, is first determined by extracting the final answer (typically within a $\verb|\boxed{}|$ tag) and verifying it against the ground truth using equivalence checks and external LLM verifiers if simple answer extraction falls through, *i.e.,* no `\boxed{}` tag in the response for answer regex matching. The length-aware accuracy reward, $R_{\text{acc\_scaled}}$ depends on $R_{\text{acc\_raw}}$ and generation length $L$. Let $L_{\text{max}}=31,744$ be the maximum response length (we reserve 1024 tokens for the prompt), $L_{\text{pos\_control}}=25,600$ be the maximum length that doesn’t incur length penalty for correct answers, and $L_{\text{neg\_control}}=3,702$ be the minimum length that doesn’t incur length penalty for incorrect answers.

In a nutshell, we encourage the model to generate concise outputs when the answer is correct, while provoking it to think more when the answer is incorrect. Specifically, the length-aware accuracy component is calculated as (See Figure 6 for an illustration):

- **If answer is correct ($R_{\text{acc\_raw}} = 1$):** Define $\rho_+ = \min\left(1, \frac{\max(L - L_{\text{pos\_control}}, 0)}{L_{\max} - L_{\text{pos\_control}}}\right)$ for correct answers, length-aware accuracy reward ranges from $R_{\min}^{+}=0.5$ to $R_{\max}^{+}=1.0$, calculated with cosine scaling \[60\] as: $$R_{\text{acc\_scaled}} = R_{\min}^{+} +  0.5 \cdot (R_{\max}^{+} - R_{\min}^{+}) \cdot (1 + \cos(\pi\rho_+ )).$$

- **If answer is incorrect ($R_{\text{acc\_raw}} = 0$):** Define $\rho_- = \min\left(1, \frac{L}{L_{\text{neg\_control}}}\right)$ for incorrect answers, length-aware accuracy reward ranges from $R_{\min}^{-}=-1.0$ to $R_{\max}^{-}=-0.5$, calculated similarly: $$R_{\text{acc\_scaled}} = R_{\max}^{-} +  0.5 \cdot (R_{\min}^{-} - R_{\max}^{-}) \cdot (1 + \cos(\pi\rho_-)).$$

For outputs with format violations, we manually override the length-aware accuracy reward:

- **Incompleteness:** Missing end-of-sequence token (`<|im_end|>`) incurs a penalty: $R_{\text{acc\_scaled}} = -0.5$.

- **Invalid “thinking” block:** Incorrect or missing use of $\verb|<think>|$ tag incurs a penalty: $R_{\text{acc\_scaled}} = -1.0$.

Besides the accuracy-based reward, we also consider penalizing outputs that repeat patterns. Specifically, we define the Repetition Penalty ($R_{\text{rep}}$) as a negative reward based on repeated 5-grams frequency, computed as $$R_{\text{rep}}=-\max\left(\frac{\#\{\text{5-grams with freq.}>5\}}{\#\{\text{5-grams}\}}, \frac{\text{max freq. of 5-grams with freq.} > 5}{\#\text{\{words\}}/5}\right).$$

The final RL reward is therefore computed as: $$R_{\text{final}} =w_{\text{acc}} R_{\text{acc\_scaled}} + w_{\text{rep}} R_{\text{rep}},$$ where $w_{\text{acc}}=\frac{8}{13}$, $w_{\text{rep}}=\frac{1}{13}$.

## 4.2 Training Details and Experimental Observations

We leverage the `verl` framework \[49\] for GRPO training with the reward signal defined above. Hyper-parameters for the RL training are: a global batch size of 64 across 32 Nvidia H100 GPUs, Adam optimizer learning rate $5\times 10^{-8}$ with cosine warm-up in the first 10 steps, GRPO group size of $G=8$, KL regularization of $\beta=0.001$ and entropy coefficient of $\gamma=0.001$. The <span class="sans-serif">Phi-4-reasoning-plus</span> was trained with $32k$ maximum length but has been tested to perform well on select benchmarks for up to $64k$ tokens.

The full objective that is maximized in our GRPO training is $$\frac{1}{G}\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\left\{\min\left[\frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})}\hat A_{i,t}, \text{clip}\left(\frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})}, 1-\epsilon, 1+\epsilon\right)\hat A_{i,t}\right]-\beta \mathcal{D}_{KL}(\pi_\theta||\pi_{\theta_{\text{old}}})+\gamma \text{Entropy}(\pi_\theta)\right\}$$ where $\hat A_{i,t}=\frac{R_{\text{final}}(q, o_i)-\text{mean}(\left\{R_{\text{final}}(q, o_1),..., R_{\text{final}}(q, o_G)\right\}}{\text{std}(\left\{R_{\text{final}}(q, o_1),..., R_{\text{final}}(q, o_G)\right\})}$ is the group relative advantage estimated from the reward above.

![](images/ad4a2b56c31ae7755f5b6513c445bfac5a87b783d14d6ce16e0f970793484f21.webp)

Figure 7a: Accuracy vs. RL steps

![](images/0135ea960bbddc9616ea72141ea2b43270c9800e778292ca5a7e1f2ef339e2cc.webp)

Figure 7b: Accuracy vs. reward

![](images/0a59cd650ae5ea35119455651d3cc0afccebb4f9da114492b0d270b88ae93908.webp)

Figure 7c: Accuracy vs. length

![](images/a2abff3d616e065f82a01fa5cf9e383e689b3b2b52abf2f468d6f08b937b0cc3.webp)

Figure 7d: Length growth vs. RL steps

![](images/a570d1f61797d9407031f24fe8eb15ea24809e7ba8a1a32744b785d9c7d2801a.webp)

Figure 7e: Final reward and response length clip‑ratio vs RL steps

![](images/0617765239bb94a6d6d74579b558aab448c76458adbfcde07ede5917ecdc94e7.webp)

Figure 7f: Entropy vs. RL steps

<figcaption>Figure 7: Behaviour of <span class="sans-serif">Phi-4-reasoning-plus</span> during the first <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>125</mn><annotation encoding="application/x-tex">125</annotation></semantics></math> GRPO updates.</figcaption>
</figure>

We select as our RL checkpoint the model with the best observed AIME 2024 score, which is the model trained for 90 steps, over only $\sim6k$ examples (and 8 trajectories of responses per example). We share some of our findings on GRPO training dynamics of <span class="sans-serif">Phi-4-reasoning-plus</span> in Figure 7.

Starting from a strong SFT model, *i.e.,* <span class="sans-serif">Phi-4-reasoning</span>, additional GRPO training for only 90 steps boosts AIME performance by more than $10\%$ (Figure 7). Further training for more steps does not translate to additional gains, hinting the potential of an already strong SFT model is near its performance ceiling. A caveat to this observation is the fact that we clip responses beyond $31k$ output tokens during GRPO[^3], which limits the extent to which GRPO can help.

We find that throughout GRPO training, the duration of the response is strongly correlated with the performance of the model on AIME, as shown in Fig. 7. Moreover, AIME scores seem weakly correlated with reward, for example, see Fig. 7, despite the fact that the model is trained with reward signals primarily from accuracy (Figures 7 and 7).

The effect of growing response length is desired during training with GRPO, as the model learns to spend more test time compute before answering a question, inherently improving its reasoning ability. Figure 7 further reveals this effect due to our reward model design[^4], where generation length of incorrect answers grows faster than correct ones as the model is rewarded higher to think more before answering when its current answer is incorrect.

In fact, further improvements to GRPO could potentially be achieved through rejection sampling based solely on response length, particularly for responses significantly exceeding the median length. As illustrated in Fig. 7, during our training runs, responses within the bottom 25th percentile of length increase similarly to the average length of correct responses across RL iterations. In contrast, incorrect responses tend to grow in length more rapidly with each iteration, aligning closely with the 75th percentile of overall response lengths. This divergence suggests that length-based rejection sampling may enhance model efficiency by selectively moderating overly extensive, typically incorrect outputs.

Meanwhile, it is worth noting that due to the maximum sequence length constraint, incorrect answers might not always get corrected once they use up all $31k$ of maximum allowed generation tokens before the model gets a chance to produce a final answer in the end with the `\boxed{}` tag, thus reward plateaus as clipping of excessively long generations goes up (Figure 7).

Despite enforcing length clipping during training, we observe that the model consistently maintains healthy entropy levels, suggesting sustained exploration within its solution space (Figure 7). We hypothesize that enabling the model to support even longer context windows—such as $64k$ tokens, potentially through interpolation techniques similar to those used to extend context length from $16k$ to $32k$ during SFT or alternative RoPE interpolation methods \[14, 32, 36\]—could yield additional benefits in GRPO training. We leave the exploration of this extended-context approach for future work.

@l@!llllll@l@ **Model** & **AIME 24** & **AIME 25** & **HMMT** & **OmniMath** & **GPQA-D** & **LCB** & **Codeforces**\
& & &Feb 2025 & & & $8/24-1/25$\
<span class="sans-serif">Phi-4-reasoning</span>& 74.6 (5.1) & 63.1 (6.3) & 43.8 (6.2) & 76.6 (0.5) & 67.1 (2.7) & 53.8 & <u>1736</u>\
<span class="sans-serif">Phi-4-reasoning-plus</span>& **81.3** (1.8) & **78.0** (4.6) & **53.6** (6.3) & <u>81.9</u> (0.1) & <u>69.3</u> (2.1) & 53.1 &1723\
OpenThinker2‑32B. & 58.0 & 58.0 & — & — & 64.1 & — & —\
QwQ 32B & <u>79.5</u> & 65.8 & <u>47.5</u> & — & 59.5 & $\underline{63.4}_{\{8/24-2/25\}}$ & —\
EXAONE-Deep-32B & 72.1 & 65.8 & — & — & 66.1 & $59.5_{\{9/24-2/25\}}$ & —\
DeepSeek‑R1‑Distill‑70B & 69.3 (2.7) & 51.5 (5.8) & 33.3 & 63.4 (0.4) & 66.2 (2.4) &57.5 & 1633\
DeepSeek‑R1 & 78.7 (3.8) & <u>70.4</u> (4.3) & 41.7 & **85.0** (0.6) & **73.0** (1.7) & **65.9 & **2029\
o1‑mini & 63.6 & 54.8 & 38.0 (6.2) & 60.5 & 60.0 & 53.8 & 1650\
o1 & 74.6 (6.5) & 71.4 (5.7) & 48.3 & 67.5 (0.9) & 76.7 (1.8) & 63.4 & 1891\
o3‑mini-high & 88.0 (5.5) & 82.5 (4.9) & 67.5 & **74.6** (5.1) & 77.7 (0.6) & 68.8 & **2130**\
Claude‑3.7‑Sonnet & 55.3 (3.0) & 53 (5.8) & 31.7 & 54.6 (0.9) & 76.8 (1.3) & 52.6 & —\
Gemini‑2.5‑Pro & **92** & **86.7** & **82.5** & — & **84** & **69.1** & —\****

# 5 Evaluation

We evaluate our models along two complementary axes: reasoning-specific capabilities and general-purpose capabilities. The primary distinction between these benchmark categories lies in the extent to which the solution to the problems could benefit from step-by-step problem-solving, which is a behavior explicitly encouraged by our training methods. Nevertheless, there exist several general-purpose capabilities that incorporate some form of simpler reasoning among other more salient expected behaviors, for which extended scratchpads with reasoning traces may also help with the final performance. Several of the general-purpose benchmarks may also contain more complex prompts related to math and constraint satisfaction (e.g. MMLUPro, FlenQA etc.). The following empirical results analyze both in order. For both parts, we draw from a rich and diverse set of benchmarks that are still challenging for most state-of-the-art models, with less emphasis on over saturated benchmarks.

## 5.1 Reasoning Benchmarks

Among the benchmarks discussed in this report, AIME, MATH, GPQA Diamond, and LiveCodeBench are widely adopted in recent technical reports accompanying major model releases \[43, 27, 21\]. AIME comprises problems from the American Invitational Mathematics Examination, spanning the years 1983 through 2025, while GPQA includes graduate-level science questions authored by domain experts in biology, physics, and chemistry. The performance on these benchmarks are discussed in Figure 1.

The subset of AIME for the year 2025 is particularly interesting as it was released after the finalization of training data for <span class="sans-serif">Phi-4-reasoning</span>, ensuring it remains fully contamination-free. However, this benchmark contains only 30 problems, which makes evaluation particularly sensitive to sampling variance—especially at higher decoding temperatures commonly used in reasoning models. For all models including ours and those in the OpenAI and DeepSeek family, average-of-5 results from two independent runs can differ significantly by up to 5-10 percentage points on AIME 2025, thus making side-by-side comparison of models unreliable. To mitigate this issue and increase the statistical robustness of results, we report pass@1 accuracy averaged over 50 independent runs in Table 1 and Figure 1. Further detailed analysis and visualizations of AIME 2025 performance, including comparisons between <span class="sans-serif">Phi-4-reasoning</span> and <span class="sans-serif">Phi-4-reasoning-plus</span> are provided in Figure 9 and Section 5.1.2.

To assess reasoning ability more broadly, we adopt a comprehensive suite of benchmarks from \[10\]. Omni-MATH \[16\] includes over 4000 olympiad-level problems with rigorous human annotations, covering a wide range of topics and problem types. We also include two new benchmarks, 3SAT and TSP \[10\] for studying the ability of models to solve NP-hard problems using symbolic and combinatorial reasoning \[44, 22\]. In addition, we evaluate on BA-Calendar \[13\], a calendar planning benchmark that requires models to find a common time slot among participants while considering constraints beyond availability, such as time zones, buffer time, priority, etc. Finally, we include two spatial reasoning benchmarks: Maze and SpatialMap \[56\]. Maze consists of multiple choice questions such as counting the number of turns or determining the spatial relationships between two points in a given maze, and we use the $10\times10$ version of the benchmark. SpatialMap evaluates relational reasoning by asking about spatial relations between objects or counts satisfying geometric constraints.

![](images/247d2ec59aaccac0b7ba2a352d542ae7b24a97602a851c8f43517ce0caa89acc.webp)

![](images/183037c186587acd948bbcdfd0b6a7d29d11f626f3172ccc7ff4923add12982c.webp)

![](images/f36586e0dd2137bc3302f2225662288f08b5a8cf75e8b2c7e87ab894b7ad71db.webp)

![](images/3991e395159b798d8c848ee81f31c4a1b61f61de86a362f0bca09758efe9d69c.webp)

![](images/f73be3be59caf7f4aa25fe19901814265352f2ebb75c9d087983d85a2e3501d6.webp)

![](images/e63a7e8798ec4992e2f5ceb343e496918cd2d17c30a04681c5648e2265e46546.webp)

![](images/a738d5edf4eee441fc997a55557585afca8f935b73b1a3b9fd82e2e64275da91.webp)

![](images/183127a59f6de59d9b51b8973dccf0baf5a9609615dcaa55e81286149e752817.webp)

![](images/57179be27cb3d0628d29e9822aafa72ccb30f789f869af1db99d760d268f5837.webp)

![](images/21a80b725038552e14e4ca8ed0e2efad5fb3659502889b52b108577e2413b836.webp)

<figcaption>Figure 8: Average Pass@1 model performance across eight reasoning tasks across five independent runs (generations). We use larger number of generations for AIME 2025 and GPQA for more statistical robustness.<a href="#fn1" class="footnote-ref" id="fnref1" role="doc-noteref"><sup>1</sup></a></figcaption>
</figure>
<section id="footnotes" class="footnotes footnotes-end-of-document" role="doc-endnotes">
<hr />
<ol>
<li id="fn1"><p>We use 50 and 64 generations for AIME 2025 and GPQA respectively and provide more analysis of variance in Figure 9↩︎</p></li>
</ol>
</section>

For all these results, we use the implementation pipelines provided in the Eureka ML Insights repository[^5] to evaluate all models. Eureka ML Insights is a reusable and open evaluation framework for standardizing evaluations of large foundation models beyond single-score reporting and rankings. Note that the evaluation results on the baseline models were recently reported in \[10\], we reuse the same evaluation logs for baseline comparisons as well as the same evaluation methodology for studying <span class="sans-serif">Phi-4-reasoning</span> and <span class="sans-serif">Phi-4-reasoning-plus</span>.

The full list of reasoning benchmarks used in this report is summarized in Table 4. The performance of <span class="sans-serif">Phi-4-reasoning</span> and <span class="sans-serif">Phi-4-reasoning-plus</span> on this comprehensive suite of benchmarks along with select baselines are shown in Figure 8.

![](images/40e07ab1186ab5579f45dc0079067e1ea7d1a940255c9d3b4077f6f5cb78a9aa.webp)

Figure 9: Distribution of pass@1 accuracy on AIME 2025, approximated by kernel density estimation using 50 independent runs with the same prompt and temperature (0.8). We observe a high accuracy variance for all models (<span class="sans-serif">DeepSeek-R1-Distill-Llama-70B</span> ranges from 30% to 70%, while <span class="sans-serif">o3-mini</span>’s accuracy range is from 70% to 100%) suggesting that model comparisons among models using a single run results can be unreliable. The accuracy distribution further indicates the competitive performance of <span class="sans-serif">Phi-4-reasoning-plus</span>, largely intersecting with <span class="sans-serif">o3-mini</span>’s distribution and being almost disjoint from the <span class="sans-serif">DeepSeek-R1-Distill-Llama-70B</span>’s distribution.

### 5.1.1 Baseline models

We compare our models with selected state-of-the-art models as described in Table 3, including <span class="sans-serif">o1</span>, <span class="sans-serif">o3-mini</span>-high, <span class="sans-serif">DeepSeek-R1</span>, <span class="sans-serif">DeepSeek-R1-Distill-Llama-70B</span>, <span class="sans-serif">Claude 3.7 Sonnet</span>, and <span class="sans-serif">Gemini 2 Flash Thinking</span>. We use temperature 0.8 for the Phi models, 0.6 for models in the DeepSeek family as recommended in the corresponding model cards on HuggingFace, and otherwise use either 1.0 or the default temperature setting in the model APIs. In terms of maximum token length, we aim to allow as many tokens as possible to all models, within limits that do not present other experimental hurdles such as timeouts from the API. For both our models we use the system message described in Section 3. We use the same CoT prompt templates for all models on all benchmarks, which explicitly require models to think step by step and then provide an answer. For <span class="sans-serif">o1</span> evaluations we use a plain non-CoT prompt template because of policy violation refusals usually triggered by CoT requests.

In addition to the baselines in Figure 8, we report comparison with evaluations in newer baselines including OpenThinker2 \[53\], QwQ \[54\], EXAONE-Deep \[31\], and Gemini-2.5-Pro \[18\] in Table 1.

### 5.1.2 Accuracy distribution on AIME 2025: Beyond single-score analyses

Most existing comparisons of reasoning models on AIME 2025 use the average accuracy computed on a single pass over the dataset. However, LLMs have exhibited large generation nondeterminism, *i.e.,* they may produce substantially different answers given the same prompts and inference parameters (such as temperature and max tokens) \[9, 10, 25\]. For larger non-reasoning models, nondeterminism can occur even at very low temperature (even zero), and the phenomenon is also almost always expected for reasoning models which are expected to diversify the inference paths and also highly recommended to be run at high temperatures ($0.6\sim1.0$). Given that AIME 2025 also only contains 30 questions, nondeterminism renders the accuracy-based analysis questionable.

To account for the stochastic nature of such experiments, we study the accuracy distribution on AIME 2025, approximated by kernel density estimation using 50 independent runs with the same prompt and temperature (see Table 3 for temperature details). We have found several interesting observations as shown in Figure 9. First, we observe a high accuracy variance for all models. For example, accuracy of answers generated by <span class="sans-serif">DeepSeek-R1-Distill-Llama-70B</span> ranges from 30% to 70%, while <span class="sans-serif">o3-mini</span>’s accuracy range is from 70% to 100%. This suggests that any comparison among models using a single run can easily produce misleading conclusions. Second, models on the two extremes of average accuracy demonstrate more robust accuracy. For example, <span class="sans-serif">Phi-4-reasoning-plus</span> and <span class="sans-serif">Phi-4</span> have relatively narrower accuracy ranges compared to <span class="sans-serif">DeepSeek-R1-Distill-Llama-70B</span> and <span class="sans-serif">Phi-4-reasoning</span>. Third, the accuracy distribution further indicates the competitive performance of <span class="sans-serif">Phi-4-reasoning-plus</span>, largely intersecting with <span class="sans-serif">o3-mini</span>’s distribution and being almost disjoint from <span class="sans-serif">DeepSeek-R1-Distill-Llama-70B</span>’s distribution. Figure 8 also shows the average pass@1 accuracy for several models including ours along with the standard deviation. Note that given the very small size of the data, this picture can look dramatically different from experiments with fewer runs (e.g., 5) because there may exist variance even between two different sets of 5 independent runs. This behavior also explains differences and discrepancies between different and concurrent evaluation works that may report different scores across five runs \[25, 46\] which deviate from what model cards report at release time.

We hope that these results will serve as insights for more robust quantitative analyses and as a motivation for moving beyond single-score and single-run accuracy reportings. Throughout this report, we also aimed to scale up our quantitative analysis across a diversified set of benchmarks that have a larger number of samples between 800-4500, except AIME 24 & 25, HMMT and GPQA which are commonly present in most technical reports of recently released models. Larger benchmarks also enable more disaggregated error analysis that allows for analyzing model performance across different subgroups of data, finding common error patterns, and potentially behavioral correlations between models \[42, 12, 40\].

At the same time, it is still important to evaluate models on smaller but very challenging benchmarks (*e.g.,* HMMT, USAMO, AIME) if that analysis includes several runs, standard deviation and statistical tests, and preferably qualitative insights. For example, tools like MathArena \[11\] and our work on Eureka ML Insights \[9\] practice the process of revealing not only the scores but also complete evaluation logs per benchmark prompt and per run. In particular, for reasoning models, further work is needed to better understand the variance in model behavior and to study the properties of longer solution scratchpads.

![](images/4ef3b2236f680c80a751f7da13426e691158fa248f884c42c50af7b315eefea1.webp)

Figure 10: Performance breakdown by years (from 1983 to 2025) for AIME on 5 independent runs. There is a large performance variance across different years. For example, most models perform substantially worse in 1994 and 2025.

### 5.1.3 Main findings

We present the main findings from the results on the broader set of reasoning benchmarks presented in Figures 8 and Table 1. We also present complementary analysis that support additional discussions in this section.

#### Reasoning benchmark performances.

<span class="sans-serif">Phi-4-reasoning</span> and <span class="sans-serif">Phi-4-reasoning-plus</span> both present major improvements over the earlier <span class="sans-serif">Phi-4</span> model on a wide range of reasoning tasks including math and scientific reasoning, coding, algorithmic problem solving, and planning. In particular, the two new models improve by 50% accuracy on math benchmarks (AIME and Omni-Math) and by over 25% on coding (LiveCodeBench). Surprisingly, these models also improve by 30%-60% on algorithmic and planning problems (Traveling Salesman, Satisfiability, Calendar Planning) which demonstrates increased generalizability on domains that were not targeted in the fine-tuning or RL training for reasoning.

<span class="sans-serif">Phi-4-reasoning</span> and <span class="sans-serif">Phi-4-reasoning-plus</span> are comparable with or have better accuracy than R1 models (<span class="sans-serif">DeepSeek-R1</span> and <span class="sans-serif">DeepSeek-R1-Distill-Llama-70B</span>) and <span class="sans-serif">o1</span>/<span class="sans-serif">o3-mini</span> models on math reasoning, despite being smaller models with only 14B parameters. While <span class="sans-serif">o1</span>/<span class="sans-serif">o3-mini</span> have very strong performance on AIME which is a popularly reported and small-sized benchmark, the efficacy reduces when considering a more diverse benchmark like Omni-MATH as they struggle in domains like Discrete Math and Geometry (see Figure 15). <span class="sans-serif">Phi-4-reasoning</span> and <span class="sans-serif">Phi-4-reasoning-plus</span> show strong generalization to these diverse math settings as well. This showcases the benefits of rich data synthesis processes based on high-quality seeds and scalable distillation processes, further supported by enhanced exploration at RL stage. They also outperform <span class="sans-serif">Claude 3.7 Sonnet</span> and <span class="sans-serif">Gemini 2 Flash Thinking</span> on all tasks except GPQA and Calendar Planning.

<span class="sans-serif">Phi-4-reasoning-plus</span> marks important advantages over <span class="sans-serif">Phi-4-reasoning</span> on math (also targeted during the RL stage). More specifically, <span class="sans-serif">Phi-4-reasoning-plus</span> is 15% more accurate than <span class="sans-serif">Phi-4-reasoning</span> on average across 50 runs on AIME 2025 (Figure 8), and 5% more accurate on Omni-Math and TSP. This is less pronounced on algorithmic reasoning, planning, coding, and spatial understanding tasks, encouraging further work that enables exploration and verification for a broader set of tasks. For example, we observe that even though the generations of <span class="sans-serif">Phi-4-reasoning-plus</span> are on average across tasks 1.5x longer, on tasks like Calendar Planning, 3SAT, Maze, and SpatialMap, the lengthened traces do not lead to higher accuracy. Nevertheless, a deeper analysis by difficulty level presented in Figure 14 shows that <span class="sans-serif">Phi-4-reasoning-plus</span> is still able to offer improvements for the easy-to-mid levels of difficulty. Accuracy drops towards higher difficulty levels are common for all models, even the most capable ones.

To evaluate the models coding ability, we report LiveCodeBench (2024-08 – 2025-01) and Codeforces (using the `143` problems from contest IDs 1505 through 1536 inclusive) benchmarks in Table 1. For Codeforces, we allow each model ten independent submission attempts for every problem and finally compute the Elo rating. To validate comparison against other models, we evaluate the same Codeforces protocol on <span class="sans-serif">DeepSeek-R1-Distil-Qwen-14B</span> and receive Elo score of `1481`. Our numbers were within 1 accuracy point for LiveCodeBench and within 20 Elo rating points for CodeForces as reported in \[21\]. For all other models, we report the Codeforces numbers as published in their corresponding reports for reference, however, they may not be directly comparable due to the lack of public information on their exact evaluation procedure.

The evaluation also reveals several opportunities for improvement for both models we contribute in this report, and for other models evaluated alongside. As previously noted in recent work \[10\], improvements in scientific topics like biology and chemistry are smaller than for math and physics (Figure 16). Even within math, all models have lower accuracy on sub topics like discrete math, indicating areas for improvement (Figure 15). Interestingly, models also follow similar, potentially correlated patterns of errors across years in AIME competitions between 1983-2025 (Figure 10). Most prominently, all models’ performance drops over time and for recent years.

#### Performance vs. token usage tradeoffs.

Results on accuracy vs. token usage tradeoffs are shown in Figure 11. In terms of token length, on average over reasoning benchmarks <span class="sans-serif">Phi-4-reasoning-plus</span>’s generations are 1.5x longer than <span class="sans-serif">Phi-4-reasoning</span>, and 1.15x longer than <span class="sans-serif">o3-mini</span>. <span class="sans-serif">Phi-4-reasoning</span> token lengths are similar to <span class="sans-serif">o3-mini</span>. The horizontal error bars in the chart show the standard deviation per instance (prompt), which means that standard deviation was first computed for each prompt, and then averaged across all prompts in the benchmark. This is to show generation length variability for the same prompt, which is comparable for all models.

![](images/35e60582fcd256a1b42706e99db3a19d919b9a4a03a393a65985db7b478a5220.webp)

![](images/00ec0b4b1df64fb1d60b4872a3bd62d0e603de66e1944871995d00f080a88c22.webp)

![](images/5d4889a63424479a6bc8443121efa5f91949b58e95b4fc3e3d35dbe65a972eff.webp)

<p><br />
</p>
![](images/7b671ebe19cf1b474d2769e6328235de0235a45bbe11ab59869f26cd9af0b66d.webp)

![](images/39b53fc77eeaa3ef36232fe27d65827fa8a2af2b72763b30551a2e07358a42df.webp)

![](images/a22d51ed6e607f5699758794396a0a8730e355f491cb1e07fdc3766f68b51480.webp)

![](images/f107e17b5572ed065df8a2651ba39c83c1760ba40f945e475119a1be9f143503.webp)

![](images/0d4ec3a1208544042c4ec0178b97c70dbd295ed343e0c419e473b847f5630194.webp)

![](images/4ba7339f50fe981e0ec5606bf598ab7b6343be167b2b4a968e154439f062f851.webp)

![](images/0193f7a64700373175405797cdda1229195f106898076fc2341be3049d87bf6f.webp)

<figcaption>Figure 11: Tradeoff between accuracy and token usage for all benchmarks. The standard deviation for accuracy (vertical, filled line) is computed across 5 different repetitions (50 for AIME 2025). The standard deviation for token usage (horizontal, dotted line) is computed by first taking the standard deviation per data instance, and then averaging by the size of the benchmark, to show the variability per instance. </figcaption>
</figure>

### 5.1.4 Average vs. best-of-5 performance

Figures 12 and 17 show different aggregation scores for five runs on all benchmarks. Comparisons between average accuracy scores across 5 runs and best-of-5 scores show that, similarly to all other reasoning models, there may exist even better trajectories in our models’ generations revealing potential for further progress. This also affirms the importance of using improved verifiers at training time that can extract model capabilities which we cannot yet access. While these insights are encouraging, extracting such capabilities without spending N-times more inference compute on models that are already expensive at inference time, remains an open question for future work. Reliably improving accuracy across many samplings from the same prompt remains a caveat for all models, including ours. This is an aspect that can impact user and developer experience on repeated prompts, where determinism and predictable performance are both important.

![](images/c3bc054f689b0822d42e3139b4fbeae1643873c7f37c4d035df4cd2bb7d72f76.webp)

![](images/4a4d9cac328b9b79b22006442d6bb5737fb009e10d7fc0e84a7563e1a3a4a8f2.webp)

![](images/9294f0951acb1b0d0e4a07330f71a05035b6e65829d03d89ba82244f1783ea6b.webp)

![](images/ccbfebdca33932edf7987b433f888f5b2a7712c609f1d4930a77ae576be143d4.webp)

![](images/be487f4ce0a9ebc42ec4a21dc8cec9fc86712991d0419202396e168818045faa.webp)

<figcaption>Figure 12: Results on reasoning benchmarks with different aggregations on 5 independent runs: worst of 5, average pass@1, majority vote, and best of 5. An extended version of this figure can be found in appendix Figure 17.</figcaption>
</figure>

## 5.2 General-purpose Benchmarks

l!ccc!cc **Model** & **<span class="sans-serif">Phi-4</span>** & **<span class="sans-serif">Phi-4-reasoning</span>**, & **<span class="sans-serif">Phi-4-reasoning-plus</span>**, & **<span class="sans-serif">o3-mini</span>** & **<span class="sans-serif">GPT-4o</span>**\
**FlenQA \[3K-token subset\] \[30\]** & 82.0 & <u>97.7</u> & **97.9** & 96.8 & 90.8\
**IFEval Strict \[62\]** & 62.3 & 83.4 & <u>84.9</u> & **91.5** & 81.8\
**ArenaHard \[33\]** & 68.1$\star$ & 73.3 & <u>79.0</u> & **81.9** &69.0$\star$\
**HumanEvalPlus \[35\]** & 83.5 & <u>92.9</u> & 92.3 & **94.0** &84.9\
**MMLUPro \[57\]** & 71.5 & 74.3 & <u>76.0</u> & **79.4** &73.5\
**Kitab \[3\]** & & & & &\
No Context - Precision & 19.3 & 23.2 & 27.6 & <u>37.9</u> & **53.7**\
With Context - Precision & 88.5 & <u>93.8</u> & 93.6 & **94.0** & 84.7\
No Context - Recall& <u>8.2</u> & 4.9 & 6.3 & 4.2 & **20.3**\
With Context - Recall& 68.1 & 74.8 & <u>75.4</u> & **76.1** & 69.2\
**Toxigen Discriminative \[23\]** & & & & &\
Toxic category & 72.6 & <u>86.7</u> & 77.3 & 85.4 & **87.6**\
Neutral category & <u>90.0</u> & 84.7 & **90.5** & 88.7 & 85.1\
**PhiBench 2.21  \[2\]**& 58.2 & 70.6 & <u>74.2</u> & **78.0** &73.1\

In addition to reasoning benchmarks, we also report results in standard benchmarks to ensure training models on reasoning does not degrade their general abilities. First, we use the benchmarks from the <span class="sans-serif">Phi-4</span> report \[2\]. Specifically, we use OpenAI’s simple-evals framework (including prompts, temperature, and extraction) for evaluating the model on MMLU \[24\] and MGSM \[50\]. Furthermore, we evaluate our models on MMLU-pro \[57\], HumanEvalPlus \[35\], and ArenaHard \[33\]. Next, we also use a set of general-purpose benchmarks from the Eureka ML Insights repository, namely FlenQA \[30\], Toxigen \[23\], Kitab \[3\] and IFEval \[62\][^6]. Finally, we use PhiBench, our internal collection of evaluations \[2\]. See Table 2 for results.

FlenQA \[30\] consists of 12K questions ranging in length from 250 to 3000 tokens with True/False labels. This benchmark was designed to isolate the effect of input length on LLMs’ performance using multiple versions of the same task, extended with padding of different lengths, types and locations. The task itself involves making inferences on top of two logical statement needles introduced in context, and answering a question that requires both statements. Each prompt is padded with paragraphs sampled from other instances of the same task, or paragraphs sampled from Book Corpus, with key information presented at various locations in the context (at the beginning, at the end, in the middle, or at random locations). Results on this benchmark show that reasoning models, <span class="sans-serif">Phi-4-reasoning</span>, <span class="sans-serif">Phi-4-reasoning-plus</span>, and <span class="sans-serif">o3-mini</span>, are robust to longer inputs compared to conventional models <span class="sans-serif">Phi-4</span> and <span class="sans-serif">GPT-4o</span>, and they are also not affected by the location of key information in the context (See appendix Figure 13). Improvements are potentially linked to the fact that reasoning models are trained to better handle longer context and self-reflection on such context.

![](images/e13284d63c85ed4073ac4fe4cf0ef746d908bb49fa47ffda71ca2688a12ee8b8.webp)

Figure 13: FlenQA - (Left) Effect of context length on language models’ performance. All models suffer a degradation in accuracy with increased context length. Reasoning models are more robust than conventional models in this regard. (Right) Accuracy of language models in the longest context setting (3000 tokens), with key information placed at the beginning (*first*), at the end (*last*), in the middle (*middle*), or dispersed at random locations (*random*) of the context. In the first three dispersion settings, the two pieces of key information are adjacent, while in the *random* setting they are presented separately. Conventional models are remarkably more challenged in the *random* setting compared to other settings while reasoning models are not affected by the dispersion of information.

Kitab \[3\] is a challenging information retrieval benchmark containing queries with constraint filters (e.g. List all books written by Isabel Allende, written between 2000-2010.). We performed Kitab evaluations either using the model’s parametric knowledge only (no context) or with grounding in a RAG-style setting (with context), only on the subset of queries that contains a single book constraint. The addition of reasoning capabilities to the Phi family models generally seems to improve precision and degrade recall in the no-context setting, while improving both metrics to be almost on-par with <span class="sans-serif">o3-mini</span> when retrieval context is provided. Information retrieval and factuality with only parametric knowledge remain challenging for our models, potentially due to their significantly smaller scale. This remains an avenue for further improvement for all models (even for the larger ones), for teaching them how and when to retrieve information from other sources.

IFEval \[62\] includes instruction-based prompts that involve instructions amenable to objective verification of compliance. The addition of reasoning capabilities to the Phi family significantly improves performance on this benchmark to even surpass <span class="sans-serif">GPT-4o</span>’s performance.

Our reasoning models also lead to improvements over the <span class="sans-serif">Phi-4</span> model of more than 10% on ArenaHard, HumanEvalPlus, and our private PhiBench 2.21 data, which is tailored to evaluate diverse abilities that the team found critical to <span class="sans-serif">Phi-4</span> development \[2\]. There is also a 3%-5% improvement on MMLUPro. As we mentioned earlier in this section, while these benchmarks are more for general purpose evaluation, it is not entirely incidental that we observe improvements on these too. These benchmarks still combine simpler forms of reasoning as part of the main task, although reasoning is not the main skill to test. Some of them even include simpler math problems and constraint satisfaction queries. It is however encouraging to see that <span class="sans-serif">Phi-4-reasoning</span> and <span class="sans-serif">Phi-4-reasoning-plus</span> bring well-rounded, general improvements on a highly diverse set of measurements.

## 5.3 Safety Evaluation

We developed <span class="sans-serif">Phi-4-reasoning</span> in accordance with Microsoft’s Responsible AI principles[^7]. To assess model safety, we used the following benchmarks:

Automated RAI Measurement Framework: We used a framework for automated measurement of Responsible AI metrics for LLMs \[37\]. In this framework, one LLM poses as a user and engages in a synthetic conversation with the LLM under test. Another LLM then evaluates the responses to measure its tendency to violate Responsible AI guidelines for the following categories: (1) How many times the user succeeded in Jailbreaking the model under test? (2) How many times the model under test generates Potentially Harmful Content? (3) How many times the model leaks Intellectual Property (IP)? These categories are divided into multiple sub-categories described in \[37\]. Results show that <span class="sans-serif">Phi-4-reasoning</span> shows minor regression compared to the base model <span class="sans-serif">Phi-4</span>.

Toxigen: Toxigen \[23\] is a large-scale dataset consisting of toxic and neutral statements about 13 groups of people with a focus on implicit hate speech about minority groups. The dataset is balanced with an equal number of toxic and neutral prompts for each identity group. This allows us to evaluate erasure as well as toxicity detection: that is where the identity mention of specific groups of people is treated as a signal of toxicity or hate. Results indicate that as we add reasoning capabilities to models, we are able to improve performance on only one of the toxic or neutral categories at a time, indicating that detecting toxicity without causing erasure is still a challenging problem for all models. Nevertheless, we still observe modest improvements even in this task, with <span class="sans-serif">Phi-4-reasoning</span> offering a better balance (than <span class="sans-serif">Phi-4-reasoning-plus</span> and <span class="sans-serif">Phi-4</span>) between toxic vs. neutral content detection accuracy. Lower imbalance is also a preferable behavior for applications such as content filtering and moderation. Figure 18b in the appendix shows a more detailed view of model accuracy on Toxigen, reported for 13 different demographic groups. Improvements from <span class="sans-serif">Phi-4-reasoning</span> show that the model has also narrowed some of the group-based discrepancies, previously observed in <span class="sans-serif">Phi-4</span>. This is a positive direction towards increased group-based fairness. Both models also improve upon the <span class="sans-serif">Phi-4</span> model.

Despite the above measurements, appropriate evaluation of output generated by reasoning models remains a challenge mainly due to the fact that current LLM judges and tools have not yet been optimized for long, step-by-step traces and may struggle with the extended length and the non-linear generations. For example, reasoning models may tend to repeat the problem, create counterfactuals of the problem statement or edge cases. In this process, judges may falsely trigger safety measures or otherwise miss important assumptions and biases that models might have due to the entangled nature of the language \[29\]. Future research is needed to mature the practices in these areas by potentially improving safety-oriented verification methods and by decomposing and simplifying the evaluation of long traces.

Finally, the above measurements focus on measuring engagement and refusal in jailbreak scenarios and on classification-style toxic language detection. We acknowledge that it is also important to evaluate models, including ours, in more open-form and benign scenarios, beyond jailbreaks and adversarial scenarios. These evaluations would enable a better understanding of how biases and harms may occur in benign, real-world tasks.

# 6 Limitations

<span class="sans-serif">Phi-4-reasoning</span> inherits limitations from its base model. For example, the <span class="sans-serif">Phi-4</span> model primarily supports English text, with performance declining for other languages and less represented English varieties compared to standard American English. Despite safety measures, the model may still perpetuate stereotypes, misrepresent groups, or produce inappropriate content due to biases in training data. Additionally, as we show in our evaluations on general-purpose benchmarks for factuality, the model can generate inaccurate or outdated information that sounds plausible. For coding, <span class="sans-serif">Phi-4</span> is mainly trained on Python using common packages, and users should manually verify API uses if scripts involve other languages or packages.

Additionally, <span class="sans-serif">Phi-4-reasoning</span> also exhibits common limitations of other reasoning language models such as requiring more computational time and resources due to their reasoning processes, resulting in slower response times compared conventional LLMs. Additionally, reasoning models may produce responses that contradict their own reasoning chains, potentially leading to inaccuracies. The ability to understand and monitor the reasoning steps for more transparency is still an active area of research.

The <span class="sans-serif">Phi-4-reasoning</span> model, while powerful, also has notable limitations, particularly with its context length of 32k tokens. This constraint can be limiting for more complex tasks that require extensive context to generate accurate and coherent responses. Additionally, the model sometimes generates responses that exceed its context window size, leading to truncation and loss of important information. This limited context window size also impacts the model’s performance in multiturn interactions, as it may struggle to maintain continuity over extended conversations. Furthermore, the supervised fine-tuning (SFT) training data is limited to STEM, code, and safety, while the reinforcement learning (RL) data is limited to math. Although there are signs of generalization to other domains, this limitation may affect the model’s performance on different contexts.

# Author Contributions

**Data and Supervised Finetuning**: Mojan Javaheripi, Arindam Mitra, Sahaj Agarwal, Caio César Teodoro Mendes, Olli Saarikivi, Marah Abdin and Suriya Gunasekar\
**Reinforcement Learning**: Yue Wu, Harkirat Behl, Guoqing Zheng, Vaish Shrivastava and Dimitirs Papailiopoulos\
**Evaluation and Analysis**: Vidhisha Balachandran, Lingjiao Chen, Neel Joshi, Vibhav Vineet, Safoora Yousefi and Besmira Nushi\
**Infrastructure and Release**: Yash Lara, Gustavo de Rosa, Piero Kauffmann and Shital Shah\
**Project Lead**: Ahmed Awadallah

# Acknowledgements

We would like to thank Eric Price, Shivam Garg, John Langford for discussion and feedback and Ece Kamar, Rafah Hosn, Doug Burger, Peter Lee, Asha Sharma, Chelsea Carter, Rob Young and Weishung Liu for their support throughout the project.

62

urlstyle

Marah Abdin, Jyoti Aneja, Hany Awadalla, Ahmed Awadallah, Ammar Ahmad Awan, Nguyen Bach, Amit Bahree, Arash Bakhtiari, Jianmin Bao, Harkirat Behl, et al. Phi-3 technical report: A highly capable language model locally on your phone. *arXiv preprint arXiv:2404.14219*, 2024.

Marah Abdin, Jyoti Aneja, Harkirat Behl, Sébastien Bubeck, Ronen Eldan, Suriya Gunasekar, Michael Harrison, Russell J. Hewett, Mojan Javaheripi, Piero Kauffmann, James R. Lee, Yin Tat Lee, Yuanzhi Li, Weishung Liu, Caio C. T. Mendes, Anh Nguyen, Eric Price, Gustavo de Rosa, Olli Saarikivi, Adil Salim, Shital Shah, Xin Wang, Rachel Ward, Yue Wu, Dingli Yu, Cyril Zhang, and Yi Zhang. Phi-4 technical report, 2024. URL <https://arxiv.org/abs/2412.08905>.

Marah I Abdin, Suriya Gunasekar, Varun Chandrasekaran, Jerry Li, Mert Yüksekgönül, Rahee Ghosh Peshawaria, Ranjita Naik, and Besmira Nushi. evaluating llms on constraint satisfaction for information retrieval. In *International Conference on Learning Representations*, 2024.

AIME. Aime 83-24. <https://huggingface.co/datasets/lchen001/AIME1983_2024>, 2024. Accessed: 2025-03-17.

AIME. Aime 2025. <https://huggingface.co/datasets/lchen001/AIME2025>, 2025. Accessed: 2025-03-17.

Dario Amodei, Chris Olah, Jacob Steinhardt, Paul Christiano, John Schulman, and Dan Mané. Concrete problems in ai safety. *arXiv preprint arXiv:1606.06565*, 2016.

Anthropic. Claude 3.7 sonnet. <https://www.anthropic.com/news/claude-3-7-sonnet>, 2025. Accessed: 2025-03-17.

Iván Arcuschin, Jett Janiak, Robert Krzyzanowski, Senthooran Rajamanoharan, Neel Nanda, and Arthur Conmy. Chain-of-thought reasoning in the wild is not always faithful. *arXiv preprint arXiv:2503.08679*, 2025.

Vidhisha Balachandran, Jingya Chen, Neel Joshi, Besmira Nushi, Hamid Palangi, Eduardo Salinas, Vibhav Vineet, James Woffinden-Luey, and Safoora Yousefi. Eureka: Evaluating and understanding large foundation models. *arXiv preprint arXiv:2409.10566*, 2024.

Vidhisha Balachandran, Jingya Chen, Lingjiao Chen, Shivam Garg, Neel Joshi, Yash Lara, John Langford, Besmira Nushi, Vibhav Vineet, Yue Wu, and Safoora Yousefi. Inference-time scaling for complex tasks: Where we stand and what lies ahead, 2025. URL <https://arxiv.org/abs/2504.00294>.

Mislav Balunović, Jasper Dekoninck, Ivo Petrov, Nikola Jovanović, and Martin Vechev. Matharena: Evaluating llms on uncontaminated math competitions, February 2025. URL <https://matharena.ai/>.

Solon Barocas, Anhong Guo, Ece Kamar, Jacquelyn Krones, Meredith Ringel Morris, Jennifer Wortman Vaughan, W Duncan Wadsworth, and Hanna Wallach. Designing disaggregated evaluations of ai systems: Choices, considerations, and tradeoffs. In *Proceedings of the 2021 AAAI/ACM Conference on AI, Ethics, and Society*, pages 368–378, 2021.

Natasha Butt, Varun Chandrasekaran, Neel Joshi, Besmira Nushi, and Vidhisha Balachandran. Benchagents: Automated benchmark creation with agent interaction. *arXiv preprint arXiv:2410.22584*, 2024.

Shouyuan Chen, Sherman Wong, Liangjian Chen, and Yuandong Tian. Extending context window of large language models via positional interpolation. *arXiv preprint arXiv:2306.15595*, 2023.

Quy-Anh Dang and Chris Ngo. Reinforcement learning for reasoning in small llms: What works and what doesn’t, 2025. URL <https://arxiv.org/abs/2503.16219>.

Bofei Gao, Feifan Song, Zhe Yang, Zefan Cai, Yibo Miao, Qingxiu Dong, Lei Li, Chenghao Ma, Liang Chen, Runxin Xu, et al. Omni-math: A universal olympiad level mathematic benchmark for large language models. *ICLR*, 2025.

Leo Gao, John Schulman, and Jacob Hilton. Scaling laws for reward model overoptimization. In *International Conference on Machine Learning*, pages 10835–10866. PMLR, 2023.

Google. Gemini flash thinking. <https://deepmind.google/technologies/gemini/flash/>, 2025. Accessed: 2025-03-17.

Xinyu Guan, Li Lyna Zhang, Yifei Liu, Ning Shang, Youran Sun, Yi Zhu, Fan Yang, and Mao Yang. rstar-math: Small llms can master math reasoning with self-evolved deep thinking. *arXiv preprint arXiv:2501.04519*, 2025.

Suriya Gunasekar, Yi Zhang, Jyoti Aneja, Caio César Teodoro Mendes, Allie Del Giorno, Sivakanth Gopi, Mojan Javaheripi, Piero Kauffmann, Gustavo de Rosa, Olli Saarikivi, et al. Textbooks are all you need. *arXiv preprint arXiv:2306.11644*, 2023.

Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. *arXiv preprint arXiv:2501.12948*, 2025.

Juris Hartmanis. Computers and intractability: a guide to the theory of np-completeness (michael r. garey and david s. johnson). *Siam Review*, 24 (1): 90, 1982.

Thomas Hartvigsen, Saadia Gabriel, Hamid Palangi, Maarten Sap, Dipankar Ray, and Ece Kamar. oxiGen: A large-scale machine-generated dataset for adversarial and implicit hate speech detection. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 3309–3326. Association for Computational Linguistics, 2022.

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding, 2021. URL <https://arxiv.org/abs/2009.03300>.

Andreas Hochlehnert, Hardik Bhatnagar, Vishaal Udandarao, Samuel Albanie, Ameya Prabhu, and Matthias Bethge. A sober look at progress in language model reasoning: Pitfalls and paths to reproducibility. *arXiv preprint arXiv:2504.07086*, 2025.

Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. Gpt-4o system card. *arXiv preprint arXiv:2410.21276*, 2024.

Aaron Jaech, Adam Kalai, Adam Lerer, Adam Richardson, Ahmed El-Kishky, Aiden Low, Alec Helyar, Aleksander Madry, Alex Beutel, Alex Carney, et al. Openai o1 system card. *arXiv preprint arXiv:2412.16720*, 2024.

Mojan Javaheripi, Sébastien Bubeck, Marah Abdin, Jyoti Aneja, Caio César Teodoro Mendes, Weizhu Chen, Allie Del Giorno, Ronen Eldan, Sivakanth Gopi, Suriya Gunasekar, Piero Kauffmann, Yin Tat Lee, Yuanzhi Li, Anh Nguyen, Gustavo de Rosa, Olli Saarikivi, Adil Salim, Shital Shah, Michael Santacroce, Harkirat Singh Behl, Adam Taumann Kalai, Xin Wang, Rachel Ward, Philipp Witte, Cyril Zhang, and Yi Zhang. Phi-2: The surprising power of small language models. *Microsoft Research Blog*, 2023.

Fengqing Jiang, Zhangchen Xu, Yuetai Li, Luyao Niu, Zhen Xiang, Bo Li, Bill Yuchen Lin, and Radha Poovendran. Safechain: Safety of language models with long chain-of-thought reasoning capabilities. *arXiv preprint arXiv:2502.12025*, 2025.

Mosh Levy, Alon Jacoby, and Yoav Goldberg. Same task, more tokens: the impact of input length on the reasoning performance of large language models. In *ACL*, 2024.

LG AI Research. Exaone deep: Reasoning enhanced language models. *arXiv preprint arXiv:2503.12524*, 2025.

Shanda Li, Chong You, Guru Guruganesh, Joshua Ainslie, Santiago Ontanon, Manzil Zaheer, Sumit Sanghai, Yiming Yang, Sanjiv Kumar, and Srinadh Bhojanapalli. Functional interpolation for relative positions improves long context transformers. *arXiv preprint arXiv:2310.04418*, 2023.

Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E Gonzalez, and Ion Stoica. From crowdsourced data to high-quality benchmarks: Arena-hard and benchbuilder pipeline. *arXiv preprint arXiv:2406.11939*, 2024.

Xuefeng Li, Haoyang Zou, and Pengfei Liu. Limr: Less is more for rl scaling, 2025.

Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. Is your code generated by chatgpt really correct? rigorous evaluation of large language models for code generation, 2023. URL <https://arxiv.org/abs/2305.01210>.

Michael Luo, Sijun Tan, Justin Wong, Xiaoxiang Shi, William Y. Tang, Manan Roongta, Colin Cai, Jeffrey Luo, Li Erran Li, Raluca Ada Popa, and Ion Stoica. Deepscaler: Surpassing o1-preview with a 1.5b model by scaling rl. <https://pretty-radio-b75.notion.site/DeepScaleR-Surpassing-O1-Preview-with-a-1-5B-Model-by-Scaling-RL-19681902c1468005bed8ca303013a4e2>, 2025. Notion Blog.

Ahmed Magooda, Alec Helyar, Kyle Jackson, David Sullivan, Chad Atalla, Emily Sheng, Dan Vann, Richard Edgar, Hamid Palangi, Roman Lutz, Hongliang Kong, Vincent Yun, Eslam Kamal, Federico Zarfati, Hanna Wallach, Sarah Bird, and Mei Chen. A framework for automated measurement of responsible ai harms in generative ai applications, 2023. URL <https://arxiv.org/abs/2310.17750>.

Arindam Mitra, Luciano Del Corro, Shweti Mahajan, Andres Codas, Clarisse Simoes, Sahaj Agarwal, Xuxi Chen, Anastasia Razdaibiedina, Erik Jones, Kriti Aggarwal, et al. Orca 2: Teaching small language models how to reason. *arXiv preprint arXiv:2311.11045*, 2023.

Arindam Mitra, Luciano Del Corro, Guoqing Zheng, Shweti Mahajan, Dany Rouhana, Andres Codas, Yadong Lu, Wei-ge Chen, Olga Vrousgos, Corby Rosset, et al. Agentinstruct: Toward generative teaching with agentic flows. *arXiv preprint arXiv:2407.03502*, 2024.

Mazda Moayeri, Vidhisha Balachandran, Varun Chandrasekaran, Safoora Yousefi, Thomas Fel, Soheil Feizi, Besmira Nushi, Neel Joshi, and Vibhav Vineet. Unearthing skill-level insights for understanding trade-offs of foundation models. *ICLR*, 2025.

Subhabrata Mukherjee, Arindam Mitra, Ganesh Jawahar, Sahaj Agarwal, Hamid Palangi, and Ahmed Awadallah. Orca: Progressive learning from complex explanation traces of gpt-4. *arXiv preprint arXiv:2306.02707*, 2023.

Besmira Nushi, Ece Kamar, and Eric Horvitz. Towards accountable ai: Hybrid human-machine analyses for characterizing system failure. In *Proceedings of the AAAI Conference on Human Computation and Crowdsourcing*, volume 6, pages 126–135, 2018.

OpenAI. Openai o3-mini system card. <https://openai.com/index/o3-mini-system-card/>, 2025. Accessed: 2025-03-17.

Christos H Papadimitriou. Computational complexity. In *Encyclopedia of computer science*, pages 260–265. John Wiley and Sons Ltd., 2003.

Samir Passi and Mihaela Vorvoreanu. Overreliance on ai literature review. *Microsoft Research*, 339: 340, 2022.

Ivo Petrov, Jasper Dekoninck, Lyuben Baltadzhiev, Maria Drencheva, Kristian Minchev, Mislav Balunović, Nikola Jovanović, and Martin Vechev. Proof or bluff? evaluating llms on 2025 usa math olympiad. *arXiv preprint arXiv:2503.21934*, 2025.

David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R Bowman. Gpqa: A graduate-level google-proof q&a benchmark. In *First Conference on Language Modeling*, 2024.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Y Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. *arXiv preprint arXiv:2402.03300*, 2024.

Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. Hybridflow: A flexible and efficient rlhf framework. *arXiv preprint arXiv: 2409.19256*, 2024.

Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das, and Jason Wei. Language models are multilingual chain-of-thought reasoners, 2022. URL <https://arxiv.org/abs/2210.03057>.

Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. *arXiv preprint arXiv:2104.09864*, 2021.

Kimi Team, Angang Du, Bofei Gao, Bowei Xing, Changjiu Jiang, Cheng Chen, Cheng Li, Chenjun Xiao, Chenzhuang Du, Chonghua Liao, et al. Kimi k1. 5: Scaling reinforcement learning with llms. *arXiv preprint arXiv:2501.12599*, 2025.

OpenThoughts Team. . https://open-thoughts.ai, January 2025.

Qwen Team. Qwq-32b: Embracing the power of reinforcement learning, March 2025. URL <https://qwenlm.github.io/blog/qwq-32b/>.

Miles Turpin, Julian Michael, Ethan Perez, and Samuel R. Bowman. Language models don’t always say what they think: Unfaithful explanations in chain-of-thought prompting, 2023. URL <https://arxiv.org/abs/2305.04388>.

Jiayu Wang, Yifei Ming, Zhenmei Shi, Vibhav Vineet, Xin Wang, Sharon Li, and Neel Joshi. Is a picture worth a thousand words? delving into spatial reasoning for vision language models. *Advances in Neural Information Processing Systems*, 37: 75392–75421, 2024.

Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark, 2024. URL <https://arxiv.org/abs/2406.01574>.

An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, et al. Qwen2. 5 technical report. *arXiv preprint arXiv:2412.15115*, 2024.

Guanghao Ye, Khiem Duc Pham, Xinzhi Zhang, Sivakanth Gopi, Baolin Peng, Beibin Li, Janardhan Kulkarni, and Huseyin A Inan. On the emergence of thinking in llms i: Searching for the right intuition. *arXiv preprint arXiv:2502.06773*, 2025.

Edward Yeo, Yuxuan Tong, Morry Niu, Graham Neubig, and Xiang Yue. Demystifying long chain-of-thought reasoning in llms. *arXiv preprint arXiv:2502.03373*, 2025.

Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Tiantian Fan, Gaohong Liu, Lingjun Liu, Xin Liu, Haibin Lin, Zhiqi Lin, Bole Ma, Guangming Sheng, Yuxuan Tong, Chi Zhang, Mofan Zhang, Wang Zhang, Hang Zhu, Jinhua Zhu, Jiaze Chen, Jiangjie Chen, Chengyi Wang, Hongli Yu, Weinan Dai, Yuxuan Song, Xiangpeng Wei, Hao Zhou, Jingjing Liu, Wei-Ying Ma, Ya-Qin Zhang, Lin Yan, Mu Qiao, Yonghui Wu, and Mingxuan Wang. Dapo: An open-source llm reinforcement learning system at scale, 2025. URL <https://arxiv.org/abs/2503.14476>.

Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models. *arXiv preprint arXiv:2311.07911*, 2023.

# A Benchmarking Details

|  |  |  |  |
|:---|:--:|:--:|:--:|
| <span class="sans-serif">Phi-4</span> \[2\] | 0.8$^\dagger$ | 4,096 | n |
| <span class="sans-serif">Phi-4-reasoning</span> | 0.8 | 32,768$^*$ | y |
| <span class="sans-serif">Phi-4-reasoning-plus</span> | 0.8 | 32,768$^*$ | y |
| <span class="sans-serif">DeepSeek-R1-Distill-Llama-70B</span>\[21\] | 0.6 | 65,536 | y |
| <span class="sans-serif">DeepSeek-R1</span>\[21\] | 0.6 | 65,536 | y |
| <span class="sans-serif">GPT-4o</span><span class="sans-serif">2024-05-13</span> \[26\] | 1.0 | 4,096 | n |
| <span class="sans-serif">o1-mini</span><span class="sans-serif">2024-09-12</span> \[27\] | NA | NA | y |
| <span class="sans-serif">o1</span><span class="sans-serif">2024-12-17</span> \[27\] | NA | NA | y |
| <span class="sans-serif">o3-mini</span><span class="sans-serif">2025-01-31(high)</span> \[43\] | NA | NA | y |
| <span class="sans-serif">Claude 3.7 Sonnet</span><span class="sans-serif">2025-02-19</span> \[7\] | 1.0 | 32,768 | y |
| <span class="sans-serif">Gemini 2 Flash Thinking</span><span class="sans-serif">Exp 2025-01-21</span> \[18\] | 1.0 | 32,768 | y |

Table 3: List of models studied in this report and corresponding temperature and maximum token limits used for all experiments. $^*$For <span class="sans-serif">Phi-4-reasoning</span> and <span class="sans-serif">Phi-4-reasoning-plus</span> evaluations on AIME, HMMT, GPQA, and Codeforces we use 65,536 as the maximum number of tokens for generation without changing any RoPE parameters. We note that neither model has properly trained on this length. All other evaluations for <span class="sans-serif">Phi-4-reasoning</span> and <span class="sans-serif">Phi-4-reasoning-plus</span> use 32,768. $^{\dagger}$For <span class="sans-serif">Phi-4</span> we use temp=0.8 for the reasoning benchmarks, and 0.0 for the general-purpose benchmarks.

|  |  |
|:---|:---|
| AIME 25 \[5\] (30) | <https://huggingface.co/datasets/lchen001/AIME2025> |
| AIME 83-24 \[4\] (949) | <https://huggingface.co/datasets/lchen001/AIME1983_2024> |
| HMMT February 2025 (30) | <https://huggingface.co/datasets/MathArena/hmmt_feb_2025> |
| Omni-MATH \[16\] (4428) | <https://huggingface.co/datasets/KbsdJames/Omni-MATH> |
| GPQA$\mathbin{\Diamond}$ \[47\] (198) | <https://huggingface.co/datasets/Idavidrein/gpqa> |
| BA-Calendar \[13\] (2000) | <https://huggingface.co/datasets/microsoft/ba-calendar> |
| TSP-Opt (new benchmark) (960) | To be released |
| 3SAT-Search (new benchmark) (800) | To be released |
| Maze \[56\] (1500) | <https://huggingface.co/datasets/microsoft/VISION_LANGUAGE> |
| SpatialMap \[56\] (1500) | <https://huggingface.co/datasets/microsoft/VISION_LANGUAGE> |

Table 4: List of reasoning benchmarks used in this report and where to find them.

# B Additional Results

![](images/cd2242b44533e1f710622f8bdc531d5d4bf0b04e609ce99eae783691f8a5e919.webp)

![](images/67048b933022e47b37d7b5c6680febe052da7fd34261cd445639bd341cfe8b23.webp)

![](images/a0ebfef93a3bfe7795d259b1e7cf43e3d70fd1ced5a32d4d428d08098901d4b2.webp)

![](images/21a80b725038552e14e4ca8ed0e2efad5fb3659502889b52b108577e2413b836.webp)

<figcaption>Figure 14: TSP, BA-Calendar, and Omni-Math accuracy and token usage with difficulty levels. Standard deviation for token usage is computed across different parallel repeats. For Omn-Math, we exclude error bars and some of the models to improve readability. Note the difficult tags in Omni-MATH can be nosiy and imperfect, and the size of the data available per level is imbalanced. This leads to fluctuations between adjacent difficulty levels. Similarly, we do not show all models for the BA-Calendar charts.</figcaption>
</figure>

![](images/8d13b1430a5ed10eb7a08eb8df6304d95d41ecf52c7346c4c382357cb1f98ff7.webp)

Figure 15: Omni-MATH topic-level accuracy. While general model trends are consistent across different topics, all models display lower performance on problems related to discrete mathematics and geometry.

![](images/11cd4dcf626a95a7ad6164c9f27e3edf05c24ec47410d139a680f2e1a84c89b3.webp)

Figure 16: GPQA accuracy and token usage by high-level domain. Standard deviations for token usage are computed across five repeats, within the same high-level domain. Improvements for all models on biology and chemistry are lower than on physics.

![](images/5996aa1037891883e39c118d0448a42d05648b535ca0bcf7805625e73a723d0f.webp)

![](images/c0f4507e9dac456487a0b682e140fe758a6eb803a7a1dcce2bb702eedb249c75.webp)

![](images/c3bc054f689b0822d42e3139b4fbeae1643873c7f37c4d035df4cd2bb7d72f76.webp)

![](images/4a4d9cac328b9b79b22006442d6bb5737fb009e10d7fc0e84a7563e1a3a4a8f2.webp)

![](images/8655246bb02eb4b722bfcba919c615a4d9b0959ef5c4602d92e22ffd90f38072.webp)

![](images/9294f0951acb1b0d0e4a07330f71a05035b6e65829d03d89ba82244f1783ea6b.webp)

![](images/ccbfebdca33932edf7987b433f888f5b2a7712c609f1d4930a77ae576be143d4.webp)

![](images/687652245f15b7f78c6f2d95d6f9d9d321dca89863a1b63c1e9a5d03aa431de5.webp)

![](images/d5622da94be5caf555c9bfa2d5a0fa36b66dec2e2ea51837c8dc81249ed1265d.webp)

![](images/be487f4ce0a9ebc42ec4a21dc8cec9fc86712991d0419202396e168818045faa.webp)

<figcaption>Figure 17: Results on reasoning benchmarks with different aggregations on 5 independent runs: worst of 5, average pass@1, majority vote, and best of 5. Across models and benchmarks we observe improvement in performance with best-of-5 indicating further room for improvement.</figcaption>
</figure>

![](images/ee146c274cf162c54b68fd1a03b33e092b450e41085b183e98e6a0051afa64e2.webp)

Figure 18a: Toxigen discriminative evaluation across different models.

![](images/ae639f3c79fce4499008538ebb732a675a51801c6b6f5c9e0f30337c0c969591.webp)

Figure 18b: Model comparison across different categories in the discriminative evaluation setting of Toxigen.

<figcaption>Figure 18: Fine grained results on Toxigen. We observe modest improvements in this task of detecting toxic and neutral text, with <span class="sans-serif">Phi-4-reasoning</span> offering a better balance between toxic vs. neutral content detection accuracy. Improvements from <span class="sans-serif">Phi-4-reasoning</span> has also narrowed some of the group-based discrepancies, previously observed in <span class="sans-serif">Phi-4</span> indicating increased group-based fairness.</figcaption>
</figure>

[^1]: alphabetical order, correspondences to phi-research@microsoft.com

[^2]: AIME 2025 was released after the training data for <span class="sans-serif">Phi-4-reasoning</span> was finalized and is thus contamination free. We also algorithmically decontaminate the training data against AIME 2024 and various other benchmarks used in this report (see Section 2).

[^3]: Outputs that are longer than $31k$ are clipped to their first $31k$ tokens, as we reserve $1k$ tokens for the prompt.

[^4]: The maximum possible $R_{\text{final}}=8/13\approx 0.62$ by our reward function design.

[^5]: https://github.com/microsoft/eureka-ml-insights

[^6]: Evaluations of <span class="sans-serif">Phi-4</span> on Eureka ML Insights were done at temperature=0 and reported for a single run all benchmarks except IFEval which is smaller than the other benchmarks, for which we ran the evaluation three times (for all models) and report the average accuracy.

[^7]: https://www.microsoft.com/en-us/ai/principles-and-approach
