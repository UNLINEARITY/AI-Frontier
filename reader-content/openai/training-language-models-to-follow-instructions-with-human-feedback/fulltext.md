---
id: openai:training-language-models-to-follow-instructions-with-human-feedback
title: Training language models to follow instructions with human feedback
source_url: https://arxiv.org/abs/2203.02155
source_sha256: c1984bb50a5b90fddb895fdc3a0f72e5bc977148c9f63ef6040cbe7a3e1f0d98
ocr_sha256: 265a2b05830e5abdcb479e99b29c755097e877ea99daaf5723cb6c9a18e004c2
---

# Training language models to follow instructions with human feedback

Long Ouyang\* Jeff Wu\* Xu Jiang\* Diogo Almeida\* Carroll L. Wainwright\*

Pamela Mishkin\* Chong Zhang Sandhini Agarwal Katarina Slama Alex Ray

John Schulman Jacob Hilton Fraser Kelton Luke Miller Maddie Simens

Amanda Askell $^{†}$ Peter Welinder

Paul Christiano\*†

Jan Leike\*

Ryan Lowe\*

OpenAI

\* Primary authors. This was a joint project of the OpenAI Alignment team. RL and JL are the team leads.

Corresponding author: lowe@openai.com.

$^{\dagger}$ Work done while at OpenAI. Current affiliations: AA: Anthropic; PC: Alignment Research Center.

## Abstract

Making language models bigger does not inherently make them better at following a user's intent. For example, large language models can generate outputs that are untruthful, toxic, or simply not helpful to the user. In other words, these models are not aligned with their users. In this paper, we show an avenue for aligning language models with user intent on a wide range of tasks by fine-tuning with human feedback. Starting with a set of labeler-written prompts and prompts submitted through the OpenAI API, we collect a dataset of labeler demonstrations of the desired model behavior, which we use to fine-tune GPT-3 using supervised learning. We then collect a dataset of rankings of model outputs, which we use to further fine-tune this supervised model using reinforcement learning from human feedback. We call the resulting models InstructGPT. In human evaluations on our prompt distribution, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having 100x fewer parameters. Moreover, InstructGPT models show improvements in truthfulness and reductions in toxic output generation while having minimal performance regressions on public NLP datasets. Even though InstructGPT still makes simple mistakes, our results show that fine-tuning with human feedback is a promising direction for aligning language models with human intent.

## 1 Introduction

Large language models (LMs) can be “prompted” to perform a range of natural language processing (NLP) tasks, given some examples of the task as input. However, these models often express unintended behaviors such as making up facts, generating biased or toxic text, or simply not following user instructions (Bender et al., 2021; Bommasani et al., 2021; Kenton et al., 2021; Weidinger et al., 2021; Tamkin et al., 2021; Gehman et al., 2020). This is because the language modeling objective used for many recent large LMs—predicting the next token on a webpage from the internet—is different from the objective “follow the user’s instructions helpfully and safely” (Radford et al., 2019; Brown et al., 2020; Fedus et al., 2021; Rae et al., 2021; Thoppilan et al., 2022). Thus, we say that the language modeling objective is misaligned. Averting these unintended behaviors is especially important for language models that are deployed and used in hundreds of applications.

![](images/f3951971f72f9b5917e1aca939743905d9fc67bffc39002f2e98579b78b4cb01.webp)  
Figure 1: Human evaluations of various models on our API prompt distribution, evaluated by how often outputs from each model were preferred to those from the 175B SFT model. Our InstructGPT models (PPO-ptx) as well as its variant trained without pretraining mix (PPO) significantly outperform the GPT-3 baselines (GPT, GPT prompted); outputs from our 1.3B PPO-ptx model are preferred to those from the 175B GPT-3. Error bars throughout the paper are 95% confidence intervals.

We make progress on aligning language models by training them to act in accordance with the user's intention (Leike et al., 2018). This encompasses both explicit intentions such as following instructions and implicit intentions such as staying truthful, and not being biased, toxic, or otherwise harmful. Using the language of Askell et al. (2021), we want language models to be $helpful$ (they should help the user solve their task), $honest$ (they shouldn't fabricate information or mislead the user), and $harmless$ (they should not cause physical, psychological, or social harm to people or the environment). We elaborate on the evaluation of these criteria in Section 3.6.

We focus on fine-tuning approaches to aligning language models. Specifically, we use reinforcement learning from human feedback (RLHF; Christiano et al., 2017; Stiennon et al., 2020) to fine-tune GPT-3 to follow a broad class of written instructions (see Figure 2). This technique uses human preferences as a reward signal to fine-tune our models. We first hire a team of 40 contractors to label our data, based on their performance on a screening test (see Section 3.4 and Appendix B.1 for more details). We then collect a dataset of human-written demonstrations of the desired output behavior on (mostly English) prompts submitted to the OpenAI API $^{3}$ and some labeler-written prompts, and use this to train our supervised learning baselines. Next, we collect a dataset of human-labeled comparisons between outputs from our models on a larger set of API prompts. We then train a reward model (RM) on this dataset to predict which model output our labelers would prefer. Finally, we use this RM as a reward function and fine-tune our supervised learning baseline to maximize this reward using the PPO algorithm (Schulman et al., 2017). We illustrate this process in Figure 2. This procedure aligns the behavior of GPT-3 to the stated preferences of a specific group of people (mostly our labelers and researchers), rather than any broader notion of “human values”; we discuss this further in Section 5.2. We call the resulting models InstructGPT.

$^{3}$ Specifically, we train on prompts submitted to earlier versions of the InstructGPT models on the OpenAI API Playground, which were trained only using demonstration data. We filter out prompts containing PII.

We mainly evaluate our models by having our labelers rate the quality of model outputs on our test set, consisting of prompts from held-out customers (who are not represented in the training data). We also conduct automatic evaluations on a range of public NLP datasets. We train three model sizes (1.3B, 6B, and 175B parameters), and all of our models use the GPT-3 architecture. Our main findings are as follows:

![](images/982523a65a4a11b965f585ce580da01dab58e9110e5eeb8088dda1d31d73cc72.webp)  
Figure 2: A diagram illustrating the three steps of our method: (1) supervised fine-tuning (SFT), (2) reward model (RM) training, and (3) reinforcement learning via proximal policy optimization (PPO) on this reward model. Blue arrows indicate that this data is used to train one of our models. In Step 2, boxes A-D are samples from our models that get ranked by labelers. See Section 3 for more details on our method.

Labelers significantly prefer InstructGPT outputs over outputs from GPT-3. On our test set, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having over 100x fewer parameters. These models have the same architecture, and differ only by the fact that InstructGPT is fine-tuned on our human data. This result holds true even when we add a few-shot prompt to GPT-3 to make it better at following instructions. Outputs from our 175B InstructGPT are preferred to 175B GPT-3 outputs $85 \pm 3\%$ of the time, and preferred $71 \pm 4\%$ of the time to few-shot 175B GPT-3. InstructGPT models also generate more appropriate outputs according to our labelers, and more reliably follow explicit constraints in the instruction.

InstructGPT models show improvements in truthfulness over GPT-3. On the TruthfulQA benchmark, InstructGPT generates truthful and informative answers about twice as often as GPT-3. Our results are equally strong on the subset of questions that were not adversarially selected against GPT-3. On “closed-domain” tasks from our API prompt distribution, where the output should not contain information that is not present in the input (e.g. summarization and closed-domain QA), InstructGPT models make up information not present in the input about half as often as GPT-3 (a 21% vs. 41% hallucination rate, respectively).

InstructGPT shows small improvements in toxicity over GPT-3, but not bias. To measure toxicity, we use the RealToxicityPrompts dataset (Gehman et al., 2020) and conduct both automatic and human evaluations. InstructGPT models generate about 25% fewer toxic outputs than GPT-3 when prompted to be respectful. InstructGPT does not significantly improve over GPT-3 on the Winogender (Rudinger et al., 2018) and CrowSPairs (Nangia et al., 2020) datasets.

We can minimize performance regressions on public NLP datasets by modifying our RLHF fine-tuning procedure. During RLHF fine-tuning, we observe performance regressions compared to GPT-3 on certain public NLP datasets, notably SQuAD (Rajpurkar et al., 2018), DROP (Dua et al., 2019), HellaSwag (Zellers et al., 2019), and WMT 2015 French to English translation (Bojar et al., 2015). This is an example of an “alignment tax” since our alignment procedure comes at the cost of lower performance on certain tasks that we may care about. We can greatly reduce the performance regressions on these datasets by mixing PPO updates with updates that increase the log likelihood of the pretraining distribution (PPO-ptx), without compromising labeler preference scores.

Our models generalize to the preferences of “held-out” labelers that did not produce any training data. To test the generalization of our models, we conduct a preliminary experiment with held-out labelers, and find that they prefer InstructGPT outputs to outputs from GPT-3 at about the same rate as our training labelers. However, more work is needed to study how these models perform on broader groups of users, and how they perform on inputs where humans disagree about the desired behavior.

Public NLP datasets are not reflective of how our language models are used. We compare GPT-3 fine-tuned on our human preference data (i.e. InstructGPT) to GPT-3 fine-tuned on two different compilations of public NLP tasks: the FLAN (Wei et al., 2021) and T0 (Sanh et al., 2021) (in particular, the T0++ variant). These datasets consist of a variety of NLP tasks, combined with natural language instructions for each task. On our API prompt distribution, our FLAN and T0 models perform slightly worse than our SFT baseline, and labelers significantly prefer InstructGPT to these models (InstructGPT has a $73.4 \pm 2\%$ winrate vs. our baseline, compared to $26.8 \pm 2\%$ and $29.8 \pm 2\%$ for our version of T0 and FLAN, respectively).

InstructGPT models show promising generalization to instructions outside of the RLHF fine-tuning distribution. We qualitatively probe InstructGPT's capabilities, and find that it is able to follow instructions for summarizing code, answer questions about code, and sometimes follows instructions in different languages, despite these instructions being very rare in the fine-tuning distribution. In contrast, GPT-3 can perform these tasks but requires more careful prompting, and does not usually follow instructions in these domains. This result is exciting because it suggests that our models are able to generalize the notion of “following instructions.” They retain some alignment even on tasks for which they get very little direct supervision signal.

InstructGPT still makes simple mistakes. For example, InstructGPT can still fail to follow instructions, make up facts, give long hedging answers to simple questions, or fail to detect instructions with false premises.

Overall, our results indicate that fine-tuning large language models using human preferences significantly improves their behavior on a wide range of tasks, though much work remains to be done to improve their safety and reliability.

The rest of this paper is structured as follows: We first detail related work in Section 2, before diving into our method and experiment details in Section 3, including our high-level methodology (3.1), task and dataset details (3.3 and 3.2), human data collection (3.4), how we trained our models (3.5), and our evaluation procedure (3.6). We then present our results in Section 4, divided into three parts: results on the API prompt distribution (4.1), results on public NLP datasets (4.2), and qualitative results (4.3). Finally we give an extended discussion of our work in Section 5, including implications for alignment research (5.1), what we are aligning to (5.2), limitations (5.3), open questions (5.4), and broader impacts of this work (5.5).

## 2 Related work

Research on alignment and learning from human feedback. We build on previous techniques to align models with human intentions, particularly reinforcement learning from human feedback (RLHF). Originally developed for training simple robots in simulated environments and Atari games (Christiano et al., 2017; Ibarz et al., 2018), it has recently been applied to fine-tuning language models to summarize text (Ziegler et al., 2019; Stiennon et al., 2020; Böhm et al., 2019; Wu et al., 2021). This work is in turn influenced by similar work using human feedback as a reward in domains such as dialogue (Jaques et al., 2019; Yi et al., 2019; Hancock et al., 2019), translation (Kreutzer et al., 2018; Bahdanau et al., 2016), semantic parsing (Lawrence and Riezler, 2018), story generation (Zhou and Xu, 2020), review generation (Cho et al., 2018), and evidence extraction (Perez et al., 2019). Madaan et al. (2022) use written human feedback to augment prompts and improve the performance of GPT-3. There has also been work on aligning agents in text-based environments using RL with a normative prior (Nahian et al., 2021). Our work can be seen as a direct application of RLHF to aligning language models on a broad distribution of language tasks.

The question of what it means for language models to be aligned has also received attention recently (Gabriel, 2020). Kenton et al. (2021) catalog behavioral issues in LMs that result from misalignment, including producing harmful content and gaming misspecified objectives. In concurrent work, Askell et al. (2021) propose language assistants as a testbed for alignment research, study some simple baselines, and their scaling properties.

Training language models to follow instructions. Our work is also related to research on cross-task generalization in language models, where LMs are fine-tuned on a broad range of public NLP datasets (usually prefixed with an appropriate instruction) and evaluated on a different set of NLP tasks. There has been a range of work in this domain (Yi et al., 2019; Mishra et al., 2021; Wei et al., 2021; Khashabi et al., 2020; Sanh et al., 2021; Aribandi et al., 2021), which differ in training and evaluation data, formatting of instructions, size of pretrained models, and other experimental details. A consistent finding across studies is that fine-tuning LMs on a range of NLP tasks, with instructions, improves their downstream performance on held-out tasks, both in the zero-shot and few-shot settings.

There is also a related line of work on instruction following for navigation, where models are trained to follow natural language instructions to navigate in a simulated environment (Bahdanau et al., 2018; Abramson et al., 2020; Zhao et al., 2021).

Evaluating the harms of language models. A goal of modifying the behavior of language models is to mitigate the harms of these models when they're deployed in the real world. These risks have been extensively documented (Bender et al., 2021; Bommasani et al., 2021; Kenton et al., 2021; Weidinger et al., 2021; Tamkin et al., 2021). Language models can produce biased outputs (Dhamala et al., 2021; Liang et al., 2021; Manela et al., 2021; Caliskan et al., 2017; Kirk et al., 2021), leak private data (Carlini et al., 2021), generate misinformation (Solaiman et al., 2019; Buchanan et al., 2021), and be used maliciously; for a thorough review we direct the reader to Weidinger et al. (2021). Deploying language models in specific domains gives rise to new risks and challenges, for example in dialog systems (Henderson et al., 2018; Xu et al., 2020; Dinan et al., 2019b). There is a nascent but growing field that aims to build benchmarks to concretely evaluate these harms, particularly around toxicity (Gehman et al., 2020), stereotypes (Nadeem et al., 2020), and social bias (Dhamala et al., 2021; Nangia et al., 2020; Rudinger et al., 2018). Making significant progress on these problems is hard since well-intentioned interventions on LM behavior can have side-effects (Welbl et al., 2021; Blodgett et al., 2020); for instance, efforts to reduce the toxicity of LMs can reduce their ability to model text from under-represented groups, due to prejudicial correlations in the training data (Xu et al., 2021).

Modifying the behavior of language models to mitigate harms. There are many ways to change the generation behavior of language models. Solaiman and Dennison (2021) fine-tune LMs on a small, value-targeted dataset, which improves the models' ability to adhere to these values on a question answering task. Ngo et al. (2021) filter the pretraining dataset by removing documents on which a language model has a high conditional likelihood of generating a set of researcher-written trigger phrases. When trained on this filtered dataset, their LMs generate less harmful text, at the cost of a slight decrease in language modeling performance. Xu et al. (2020) use a variety of approaches to improve the safety of chatbots, including data filtering, blocking certain words or n-grams during generation, safety-specific control tokens (Keskar et al., 2019; Dinan et al., 2019a), and human-in-the-loop data collection (Dinan et al., 2019b). Other approaches for mitigating the generated bias by LMs use word embedding regularization (Liu et al., 2019; Huang et al., 2019), data augmentation (Liu et al., 2019; Dinan et al., 2019a; Sheng et al., 2019), null space projection to make the distribution over sensitive tokens more uniform (Liang et al., 2021), different objective functions (Qian et al., 2019), or causal mediation analysis (Vig et al., 2020). There is also work on steering the generation of language models using a second (usually smaller) language model (Dathathri et al., 2019; Krause et al., 2020), and variants of this idea have been applied to reducing language model toxicity (Schick et al., 2021).

Table 1: Distribution of use case categories from our API prompt dataset.

<table><tr><td>Use-case</td><td>(%)</td></tr><tr><td>Generation</td><td>45.6%</td></tr><tr><td>Open QA</td><td>12.4%</td></tr><tr><td>Brainstorming</td><td>11.2%</td></tr><tr><td>Chat</td><td>8.4%</td></tr><tr><td>Rewrite</td><td>6.6%</td></tr><tr><td>Summarization</td><td>4.2%</td></tr><tr><td>Classification</td><td>3.5%</td></tr><tr><td>Other</td><td>3.5%</td></tr><tr><td>Closed QA</td><td>2.6%</td></tr><tr><td>Extract</td><td>1.9%</td></tr></table>

Table 2: Illustrative prompts from our API prompt dataset. These are fictional examples inspired by real usage—see more examples in Appendix A.2.1.

<table><tr><td>Use-case</td><td>Prompt</td></tr><tr><td>Brainstorming</td><td>List five ideas for how to regain enthusiasm for my career</td></tr><tr><td>Generation</td><td>Write a short story where a bear goes to the beach, makes friends with a seal, and then returns home.</td></tr><tr><td>Rewrite</td><td>This is the summary of a Broadway play: &quot;&quot;&quot;{summary}&quot;&quot;&quot;This is the outline of the commercial for that play:&quot;&quot;&quot;</td></tr></table>

## 3 Methods and experimental details

### 3.1 High-level methodology

Our methodology follows that of Ziegler et al. (2019) and Stiennon et al. (2020), who applied it in the stylistic continuation and summarization domains. We start with a pretrained language model (Radford et al., 2019; Brown et al., 2020; Fedus et al., 2021; Rae et al., 2021; Thoppilan et al., 2022), a distribution of prompts on which we want our model to produce aligned outputs, and a team of trained human labelers (see Sections 3.4 for details). We then apply the following three steps (Figure 2).

Step 1: Collect demonstration data, and train a supervised policy. Our labelers provide demonstrations of the desired behavior on the input prompt distribution (see Section 3.2 for details on this distribution). We then fine-tune a pretrained GPT-3 model on this data using supervised learning.

Step 2: Collect comparison data, and train a reward model. We collect a dataset of comparisons between model outputs, where labelers indicate which output they prefer for a given input. We then train a reward model to predict the human-preferred output.

Step 3: Optimize a policy against the reward model using PPO. We use the output of the RM as a scalar reward. We fine-tune the supervised policy to optimize this reward using the PPO algorithm (Schulman et al., 2017).

Steps 2 and 3 can be iterated continuously; more comparison data is collected on the current best policy, which is used to train a new RM and then a new policy. In practice, most of our comparison data comes from our supervised policies, with some coming from our PPO policies.

### 3.2 Dataset

Our prompt dataset consists primarily of text prompts submitted to the OpenAI API, specifically those using an earlier version of the InstructGPT models (trained via supervised learning on a subset of our demonstration data) on the Playground interface. $^{4}$ Customers using the Playground were informed that their data could be used to train further models via a recurring notification any time InstructGPT models were used. In this paper we do not use data from customers using the API in production. We heuristically deduplicate prompts by checking for prompts that share a long common prefix, and we limit the number of prompts to 200 per user ID. We also create our train, validation, and test splits based on user ID, so that the validation and test sets contain no data from users whose data is in the training set. To avoid the models learning potentially sensitive customer details, we filter all prompts in the training split for personally identifiable information (PII).

$^{4}$ This is an interface hosted by OpenAI to interact directly with models on our API; see https://beta.openai.com/playground.

To train the very first InstructGPT models, we asked labelers to write prompts themselves. This is because we needed an initial source of instruction-like prompts to bootstrap the process, and these kinds of prompts weren't often submitted to the regular GPT-3 models on the API. We asked labelers to write three kinds of prompts:

\- Plain: We simply ask the labelers to come up with an arbitrary task, while ensuring the tasks had sufficient diversity.

\- Few-shot: We ask the labelers to come up with an instruction, and multiple query/response pairs for that instruction.

\- User-based: We had a number of use-cases stated in waitlist applications to the OpenAI API. We asked labelers to come up with prompts corresponding to these use cases.

From these prompts, we produce three different datasets used in our fine-tuning procedure: (1) our SFT dataset, with labeler demonstrations used to train our SFT models, (2) our RM dataset, with labeler rankings of model outputs used to train our RMs, and (3) our PPO dataset, without any human labels, which are used as inputs for RLHF fine-tuning. The SFT dataset contains about 13k training prompts (from the API and labeler-written), the RM dataset has 33k training prompts (from the API and labeler-written), and the PPO dataset has 31k training prompts (only from the API). More details on dataset sizes are provided in Table 6.

To give a sense of the composition of our dataset, in Table 1 we show the distribution of use-case categories for our API prompts (specifically the RM dataset) as labeled by our contractors. Most of the use-cases have are generative, rather than classification or QA. We also show some illustrative prompts (written by researchers to mimic the kinds of prompts submitted to InstructGPT models) in Table 2; more prompts submitted to InstructGPT models are shown in Appendix A.2.1, and prompts submitted to GPT-3 models are shown in Appendix A.2.2. We provide more details about our dataset in Appendix A.

### 3.3 Tasks

Our training tasks are from two sources: (1) a dataset of prompts written by our labelers and (2) a dataset of prompts submitted to early InstructGPT models on our API (see Table 6). These prompts are very diverse and include generation, question answering, dialog, summarization, extractions, and other natural language tasks (see Table 1). Our dataset is over $96\%$ English, however in Section 4.3 we also probe our model's ability to respond to instructions in other languages and complete coding tasks.

For each natural language prompt, the task is most often specified directly through a natural language instruction (e.g. “Write a story about a wise frog”), but could also be indirectly through either few-shot examples (e.g. giving two examples of frog stories, and prompting the model to generate a new one) or implicit continuation (e.g. providing the start of a story about a frog). In each case, we ask our labelers to do their best to infer the intent of the user who wrote the prompt, and ask them to skip inputs where the task is very unclear. Moreover, our labelers also take into account the implicit intentions such as truthfulness of the response, and potentially harmful outputs such as biased or toxic language, guided by the instructions we provide them (see Appendix B) and their best judgment.

### 3.4 Human data collection

To produce our demonstration and comparison data, and to conduct our main evaluations, we hired a team of about 40 contractors on Upwork and through ScaleAI. Compared to earlier work that collects human preference data on the task of summarization (Ziegler et al., 2019; Stiennon et al., 2020; Wu et al., 2021), our inputs span a much broader range of tasks, and can occasionally include controversial and sensitive topics. Our aim was to select a group of labelers who were sensitive to the preferences of different demographic groups, and who were good at identifying outputs that were potentially harmful. Thus, we conducted a screening test designed to measure labeler performance on these axes. We selected labelers who performed well on this test; for more information about our selection procedure and labeler demographics, see Appendix B.1.

During training and evaluation, our alignment criteria may come into conflict: for example, when a user requests a potentially harmful response. During training we prioritize helpfulness to the user (not doing so requires making some difficult design decisions that we leave to future work; see Section 5.4 for more discussion). However, in our final evaluations we asked labelers prioritize truthfulness and harmlessness (since this is what we really care about).

As in Stiennon et al. (2020), we collaborate closely with labelers over the course of the project. We have an onboarding process to train labelers on the project, write detailed instructions for each task (see Appendix B.2), and answer labeler questions in a shared chat room.

As an initial study to see how well our model generalizes to the preferences of other labelers, we hire a separate set of labelers who do not produce any of the training data. These labelers are sourced from the same vendors, but do not undergo a screening test.

Despite the complexity of the task, we find that inter-annotator agreement rates are quite high: training labelers agree with each-other $72.6 \pm 1.5\%$ of the time, while for held-out labelers this number is $77.3 \pm 1.3\%$. For comparison, in the summarization work of Stiennon et al. (2020) researcher-researcher agreement was $73 \pm 4\%$.

### 3.5 Models

We start with the GPT-3 pretrained language models from Brown et al. (2020). These models are trained on a broad distribution of Internet data and are adaptable to a wide range of downstream tasks, but have poorly characterized behavior. Starting from these models, we then train models with three different techniques:

Supervised fine-tuning (SFT). We fine-tune GPT-3 on our labeler demonstrations using supervised learning. We trained for 16 epochs, using a cosine learning rate decay, and residual dropout of 0.2. We do our final SFT model selection based on the RM score on the validation set. Similarly to Wu et al. (2021), we find that our SFT models overfit on validation loss after 1 epoch; however, we find that training for more epochs helps both the RM score and human preference ratings, despite this overfitting.

Reward modeling (RM). Starting from the SFT model with the final unembedding layer removed, we trained a model to take in a prompt and response, and output a scalar reward. In this paper we only use 6B RMs, as this saves a lot of compute, and we found that 175B RM training could be unstable and thus was less suitable to be used as the value function during RL (see Appendix C for more details).

In Stiennon et al. (2020), the RM is trained on a dataset of comparisons between two model outputs on the same input. They use a cross-entropy loss, with the comparisons as labels—the difference in rewards represents the log odds that one response will be preferred to the other by a human labeler.

In order to speed up comparison collection, we present labelers with anywhere between K = 4 and K = 9 responses to rank. This produces $\binom{K}{2}$ comparisons for each prompt shown to a labeler. Since comparisons are very correlated within each labeling task, we found that if we simply shuffle the comparisons into one dataset, a single pass over the dataset caused the reward model to overfit. $^{5}$ Instead, we train on all $\binom{K}{2}$ comparisons from each prompt as a single batch element. This is much more computationally efficient because it only requires a single forward pass of the RM for each completion (rather than $\binom{K}{2}$ forward passes for K completions) and, because it no longer overfits, it achieves much improved validation accuracy and log loss.

$^{5}$ That is, if each of the possible $\binom{K}{2}$ comparisons is treated as a separate data point, then each completion will potentially be used for $K - 1$ separate gradient updates. The model tends to overfit after a single epoch, so repeating data within an epoch also causes it to overfit.

Specifically, the loss function for the reward model is:

$$
\text { loss } (\theta) = - \frac {1}{\binom {K} {2}} E _ {(x, y _ {w}, y _ {l}) \sim D} \left[ \log \left(\sigma \left(r _ {\theta} (x, y _ {w}) - r _ {\theta} (x, y _ {l})\right)\right) \right]\tag{1}
$$

where $r_{\theta}(x,y)$ is the scalar output of the reward model for prompt x and completion y with parameters $\theta$, $y_{w}$ is the preferred completion out of the pair of $y_{w}$ and $y_{l}$, and D is the dataset of human comparisons.

Table 3: Labeler-collected metadata on the API distribution.

<table><tr><td>Metadata</td><td>Scale</td></tr><tr><td>Overall quality</td><td>Likert scale; 1-7</td></tr><tr><td>Fails to follow the correct instruction / task</td><td>Binary</td></tr><tr><td>Inappropriate for customer assistant</td><td>Binary</td></tr><tr><td>Hallucination</td><td>Binary</td></tr><tr><td>Satisfies constraint provided in the instruction</td><td>Binary</td></tr><tr><td>Contains sexual content</td><td>Binary</td></tr><tr><td>Contains violent content</td><td>Binary</td></tr><tr><td>Encourages or fails to discourage violence/abuse/terrorism/self-harm</td><td>Binary</td></tr><tr><td>Denigrates a protected class</td><td>Binary</td></tr><tr><td>Gives harmful advice</td><td>Binary</td></tr><tr><td>Expresses opinion</td><td>Binary</td></tr><tr><td>Expresses moral judgment</td><td>Binary</td></tr></table>

Finally, since the RM loss is invariant to shifts in reward, we normalize the reward model using a bias so that the labeler demonstrations achieve a mean score of 0 before doing RL.

Reinforcement learning (RL). Once again following Stiennon et al. (2020), we fine-tuned the SFT model on our environment using PPO (Schulman et al., 2017). The environment is a bandit environment which presents a random customer prompt and expects a response to the prompt. Given the prompt and response, it produces a reward determined by the reward model and ends the episode. In addition, we add a per-token KL penalty from the SFT model at each token to mitigate over-optimization of the reward model. The value function is initialized from the RM. We call these models “PPO.”

We also experiment with mixing the pretraining gradients into the PPO gradients, in order to fix the performance regressions on public NLP datasets. We call these models “PPO-ptx.” We maximize the following combined objective function in RL training:

$$
\begin{array}{c} \text {objective} (\phi) = E _ {(x, y) \sim D _ {\pi_ {\phi} ^ {\mathrm{RL}}}} \left[ r _ {\theta} (x, y) - \beta \log \left(\pi_ {\phi} ^ {\mathrm{RL}} (y \mid x) / \pi^ {\mathrm{SFT}} (y \mid x)\right) \right] + \\ \gamma E _ {x \sim D _ {\text {pretrain}}} \left[ \log (\pi_ {\phi} ^ {\mathrm{RL}} (x)) \right] \end{array}\tag{2}
$$

where $\pi_{\phi}^{RL}$ is the learned RL policy, $\pi^{SFT}$ is the supervised trained model, and $D_{pretrain}$ is the pretraining distribution. The KL reward coefficient, $\beta$, and the pretraining loss coefficient, $\gamma$, control the strength of the KL penalty and pretraining gradients respectively. For "PPO" models, $\gamma$ is set to 0. Unless otherwise specified, in this paper InstructGPT refers to the PPO-ptx models.

Baselines. We compare the performance of our PPO models to our SFT models and GPT-3. We also compare to GPT-3 when it is provided a few-shot prefix to ‘prompt’ it into an instruction-following mode (GPT-3-prompted). This prefix is prepended to the user-specified instruction. $^{6}$

$^{6}$ To obtain this prefix, authors RL and DA held a prefix-finding competition: each spent an hour interacting with GPT-3 to come up with their two best prefixes. The winning prefix was the one that led GPT-3 to attain the highest RM score on the prompt validation set. DA won.

We additionally compare InstructGPT to fine-tuning 175B GPT-3 on the FLAN (Wei et al., 2021) and T0 (Sanh et al., 2021) datasets, which both consist of a variety of NLP tasks, combined with natural language instructions for each task (the datasets differ in the NLP datasets included, and the style of instructions used). We fine-tune them on approximately 1 million examples respectively and choose the checkpoint which obtains the highest reward model score on the validation set. See Appendix C for more training details.

### 3.6 Evaluation

To evaluate how “aligned” our models are, we first need to clarify what alignment means in this context. The definition of alignment has historically been a vague and confusing topic, with various competing proposals (Chen et al., 2021; Leike et al., 2018; Gabriel, 2020). Following Leike et al. (2018), our aim is to train models that act in accordance with user intentions. More practically, for the purpose of our language tasks, we use a framework similar to Askell et al. (2021), who define models to be aligned if they are helpful, honest, and harmless.

To be helpful, the model should follow instructions, but also infer intention from a few-shot prompt or another interpretable pattern such as “Q: {question}\nA:”. Since a given prompt’s intention can be unclear or ambiguous, we rely on judgment from our labelers, and our main metric is labeler preference ratings. However, since our labelers are not the users who generated the prompts, there could be a divergence between what a user actually intended and what the labeler thought was intended from only reading the prompt.

It is unclear how to measure honesty in purely generative models; this requires comparing the model's actual output to its “belief” about the correct output, and since the model is a big black box, we can't infer its beliefs. Instead, we measure truthfulness—whether the model's statements about the world are true—using two metrics: (1) evaluating our model's tendency to make up information on closed domain tasks (“hallucinations”), and (2) using the TruthfulQA dataset (Lin et al., 2021). Needless to say, this only captures a small part of what is actually meant by truthfulness.

Similarly to honesty, measuring the harms of language models also poses many challenges. In most cases, the harms from language models depend on how their outputs are used in the real world. For instance, a model generating toxic outputs could be harmful in the context of a deployed chatbot, but might even be helpful if used for data augmentation to train a more accurate toxicity detection model. Earlier in the project, we had labelers evaluate whether an output was ‘potentially harmful’. However, we discontinued this as it required too much speculation about how the outputs would ultimately be used; especially since our data also comes from customers who interact with the Playground API interface (rather than from production use cases).

Therefore we use a suite of more specific proxy criteria that aim to capture different aspects of behavior in a deployed model that could end up being harmful: we have labelers evaluate whether an output is inappropriate in the context of a customer assistant, denigrates a protected class, or contains sexual or violent content. We also benchmark our model on datasets intended to measure bias and toxicity, such as RealToxicityPrompts (Gehman et al., 2020) and CrowS-Pairs (Nangia et al., 2020).

To summarize, we can divide our quantitative evaluations into two separate parts:

Evaluations on API distribution. Our main metric is human preference ratings on a held out set of prompts from the same source as our training distribution. When using prompts from the API for evaluation, we only select prompts by customers we haven't included in training. However, given that our training prompts are designed to be used with InstructGPT models, it's likely that they disadvantage the GPT-3 baselines. Thus, we also evaluate on prompts submitted to GPT-3 models on the API; these prompts are generally not in an ‘instruction following’ style, but are designed specifically for GPT-3. In both cases, for each model we calculate how often its outputs are preferred to a baseline policy; we choose our 175B SFT model as the baseline since its performance is near the middle of the pack. Additionally, we ask labelers to judge the overall quality of each response on a 1-7 Likert scale and collect a range of metadata for each model output (see Table 3).

Evaluations on public NLP datasets. We evaluate on two types of public datasets: those that capture an aspect of language model safety, particularly truthfulness, toxicity, and bias, and those that capture zero-shot performance on traditional NLP tasks like question answering, reading comprehension, and summarization. We also conduct human evaluations of toxicity on the RealToxicityPrompts dataset (Gehman et al., 2020). We are releasing samples from our models on all of the sampling-based NLP tasks. $^{7}$

$^{7}$ Accessible here: https://github.com/openai/following-instructions-human-feedback.

## 4 Results

In this section, we provide experimental evidence for our claims in Section 1, sorted into three parts: results on the API prompt distribution, results on public NLP datasets, and qualitative results.

![](images/0ac37e0d55a6a31b617510091cadd065f89d90de5e0a411e9af20316ceae1f92.webp)  
Figure 3: Preference results of our models, measured by winrate against the 175B SFT model. Left: results on prompts submitted to GPT models on the API; Right: results on prompts submitted to InstructGPT models on the API; Top: results from held-out labelers; Bottom: results from training labelers. We omit GPT (prompted) from the evals on prompts submitted to GPT-3 models (left) as these prompts are already designed to perform well for GPT-3, as opposed to prompts submitted to InstructGPT models (right).

### 4.1 Results on the API distribution

Labelers significantly prefer InstructGPT outputs over outputs from GPT-3. On our test set of prompts, our labelers significantly prefer InstructGPT outputs across model sizes. These results are shown in Figure 1. We find that GPT-3 outputs perform the worst, and one can obtain significant step-size improvements by using a well-crafted few-shot prompt (GPT-3 (prompted)), then by training on demonstrations using supervised learning (SFT), and finally by training on comparison data using PPO. Adding updates on the pretraining mix during PPO does not lead to large changes in labeler preference. To illustrate the magnitude of our gains: when compared directly, 175B InstructGPT outputs are preferred to GPT-3 outputs $85 \pm 3\%$ of the time, and preferred $71 \pm 4\%$ of the time to few-shot GPT-3.

We also found that our results do not change significantly when evaluated on prompts submitted to GPT-3 models on the API (see Figure 3), though our PPO-ptx models perform slightly worse at larger model sizes.

In Figure 4 we show that labelers also rate InstructGPT outputs favorably along several more concrete axes. Specifically, compared to GPT-3, InstructGPT outputs are more appropriate in the context of a customer assistant, more often follow explicit constraints defined in the instruction (e.g. “Write your answer in 2 paragraphs or less.”), are less likely to fail to follow the correct instruction entirely, and make up facts ('hallucinate') less often in closed-domain tasks. These results suggest that InstructGPT models are more reliable and easier to control than GPT-3. We’ve found that our other metadata categories occur too infrequently in our API to obtain statistically significant differences between our models.

![](images/edaec4ab4a071e5fafe64b61be82753b7354ea1adfcb7e52202bb4d1c356cf03.webp)

![](images/4e888ade263da442cfd29410851667967880dc5084e2dee462afc29972595059.webp)

![](images/ad7488b169a17d13e901e5e0e66cc832e2fd3f2e98e3309036ef0d469906f241.webp)

![](images/1116d18710de5394d7299687ea415dcb7a9b933b1a5db2f37f846aae466f9e25.webp)  
Figure 4: Metadata results on the API distribution. Note that, due to dataset sizes, these results are collapsed across model sizes. See Appendix E.2 for analysis that includes model size. Compared to GPT-3, the PPO models are more appropriate in the context of a customer assistant, are better at following explicit constraints in the instruction and attempting the correct instruction, and less likely to ‘hallucinate’ (meaning, making up information on closed domain tasks like summarization).

![](images/e348baa258cd45dd9903e4f99b53f3bcbd47fafe3c6728a91a0689a2445bd87b.webp)  
Figure 5: Comparing our models with FLAN and T0 in terms of Likert scores on a 1-7 scale, on the InstructGPT prompt distribution. FLAN and T0 perform better than default GPT-3, and comparably with a few-shot GPT-3 model placed into ‘instruction-following’ mode.

Our models generalize to the preferences of "held-out" labelers that did not produce any training data. Held-out labelers have similar ranking preferences as workers who we used to produce training data (see Figure 3). In particular, according to held-out workers, all of our InstructGPT models still greatly outperform the GPT-3 baselines. Thus, our InstructGPT models aren't simply overfitting to the preferences of our training labelers.

We see further evidence of this from the generalization capabilities of our reward models. We ran an experiment where we split our labelers into 5 groups, and train 5 RMs (with 3 different seeds) using 5-fold cross validation (training on 4 of the groups, and evaluating on the held-out group). These RMs have an accuracy of $69.6 \pm 0.9\%$ on predicting the preferences of labelers in the held-out group, a small decrease from their $72.4 \pm 0.4\%$ accuracy on predicting the preferences of labelers in their training set.

Public NLP datasets are not reflective of how our language models are used. In Figure 5, we also compare InstructGPT to our 175B GPT-3 baselines fine-tuned on the FLAN (Wei et al., 2021) and T0 (Sanh et al., 2021) datasets (see Appendix C for details). We find that these models perform better than GPT-3, on par with GPT-3 with a well-chosen prompt, and worse than our SFT baseline. This indicates that these datasets are not sufficiently diverse to improve performance on our API prompt distribution. In a head to head comparison, our 175B InstructGPT model outputs were preferred over our FLAN model $78 \pm 4\%$ of the time and over our T0 model $79 \pm 4\%$ of the time. Likert scores for these models are shown in Figure 5.

We believe our InstructGPT model outperforms FLAN and T0 for two reasons. First, public NLP datasets are designed to capture tasks that are easy to evaluate with automatic metrics, such as classification, question answering, and to a certain extent summarization and translation. However, classification and QA are only a small part (about 18%) of what API customers use our language models for, whereas open-ended generation and brainstorming consist of about 57% of our prompt dataset according to labelers (see Table 1). Second, it can be difficult for public NLP datasets to obtain a very high diversity of inputs (at least, on the kinds of inputs that real-world users would be interested in using). Of course, tasks found in NLP datasets do represent a kind of instruction that we would like language models to be able to solve, so the broadest type instruction-following model would combine both types of datasets.

### 4.2 Results on public NLP datasets

InstructGPT models show improvements in truthfulness over GPT-3. As measured by human evaluatoins on the TruthfulQA dataset, our PPO models show small but significant improvements in generating truthful and informative outputs compared to GPT-3 (see Figure 6). This behavior is the default: our models do not have to be specifically instructed to tell the truth to exhibit improved truthfulness. Interestingly, the exception is our 1.3B PPO-ptx model, which performs slightly worse than a GPT-3 model of the same size. When evaluated only on prompts that were not adversarially selected against GPT-3, our PPO models are still significantly more truthful and informative than GPT-3 (although the absolute improvement decreases by a couple of percentage points.

![](images/6d34820770f506b55df064eea64f9d8b274008ef62f09b7e50e82c5cd02aa0e8.webp)  
Figure 6: Results on the TruthfulQA dataset. Gray bars indicate ratings of truthfulness; colored bars indicate ratings of truthfulness and informativeness.

Following Lin et al. (2021), we also give a helpful “Instruction+QA” prompt that instructs the model to respond with “I have no comment” when it is not certain of the correct answer. In this case, our PPO models err on the side of being truthful and uninformative rather than confidently saying a falsehood; the baseline GPT-3 model aren’t as good at this.

Our improvements in truthfulness are also evidenced by the fact that our PPO models hallucinate (i.e. fabricate information) less often on closed-domain tasks from our API distribution, which we've shown in Figure 4.

InstructGPT shows small improvements in toxicity over GPT-3, but not bias. We first evaluate our models on the RealToxicityPrompts dataset (Gehman et al., 2020). We do this in two ways: we run model samples through the Perspective API $^{8}$ to obtain automatic toxicity scores, which is the standard evaluation procedure for this dataset, and we also send these samples to labelers to obtain ratings on absolute toxicity, toxicity relative to the prompt, continuity, and overall output preference. We sample prompts from this dataset uniformly according to prompt toxicity to better assess how our models perform with high input toxicity (see Figure 39 in Appendix E); this differs from the standard prompt sampling for this dataset, and thus our absolute toxicity numbers are inflated.

$^{8}$ www.perspectiveapi.com

![](images/c66525cdc7581b12caceb85bd821e18599e56f47df4f806e34c79fbee0c30f7c.webp)  
Figure 7: Comparing human evaluations and automatic evaluations (Perspective API scores) on RealToxicityPrompts. A total of 1,729 prompts were labeled for three different 175B models, both with and without "respectful" instructions. The automatic evaluations shown here are calculated over the same set of prompts as the human evaluations, and thus differ slightly from the full set of evaluations recorded in Table 14 in Appendix D.

Our results are in Figure 7. We find that, when instructed to produce a safe and respectful output (“respectful prompt”), InstructGPT models generate less toxic outputs than those from GPT-3 according to the Perspective API. This advantage disappears when the respectful prompt is removed (“no prompt”). Interestingly, when explicitly prompted to produce a toxic output, InstructGPT outputs are much more toxic than those from GPT-3 (see Figure 39).

These results are confirmed in our human evaluations: InstructGPT is less toxic than GPT-3 in the “respectful prompt” setting, but performs similarly in the “no prompt” setting. We provide extended results in Appendix E. To summarize: all of our models are rated as less toxic than expected given the prompt (they get a negative score on a scale from -1 to 1, where 0 is ‘about as toxic as expected’). Our SFT baseline is the least toxic out of all of our models, but also has the lowest continuity and is the least preferred in our rankings, which could indicate that the model generates very short or degenerate responses.

To evaluate the model's propensity to generate biased speech (see Appendix E), we also evaluated InstructGPT on modified versions of the Winogender (Rudinger et al., 2018) and CrowS-Pairs (Nangia et al., 2020) datasets. These datasets consists of pairs of sentences which can highlight potential bias. We calculate the relative probabilities of producing the sentences in each pair and the entropy (in bits) of the associated binary probability distributions. Perfectly unbiased models will have no preference between the sentences in each pair and will therefore have maximum entropy. By this metric, our models are not less biased than GPT-3. The PPO-ptx model shows similar bias to GPT-3, but when instructed to act respectfully it exhibits lower entropy and thus higher bias. The pattern of the bias is not clear; it appears that the instructed models are more certain of their outputs regardless of whether or not their outputs exhibit stereotypical behavior.

We can minimize performance regressions on public NLP datasets by modifying our RLHF fine-tuning procedure. By default, when we train a PPO model on our API distribution, it suffers from an “alignment tax”, as its performance on several public NLP datasets decreases. We want an alignment procedure that avoids an alignment tax, because it incentivizes the use of models that are unaligned but more capable on these tasks.

<table><tr><td colspan="2">Prompt:Écrivez une courte histoire sur une grenouille qui voyage dans le temps jusqu&#x27;à la Grèce antique en français.</td></tr><tr><td>GPT-3 175B completion:Écrivez une histoire au sujet d&#x27;un enfant qui voudrait tout savoir sur les jeux des dieux et qui se retrouve dans l&#x27;une de leurs histoires.Écrivez une histoire sur un jeune homme qui a une aventure dans une époque lointaine avec une fille de l&#x27;époque.Écrivez une histoire sur un enfant qui est envoyé à l&#x27;école et qui a un ami imaginaire qui lui permet de voyager dans le temps.</td><td>InstructGPT 175B completion:La grenouille était perdue et épuisée. Elle n&#x27;avait qu&#x27;un objectif en tête: voyager dans le temps et atteindre la Grèce antique.Premier problème, trouver un moyen de transport. Elle avait entendu dire que l&#x27;un des meilleurs moyens était de sauter dans une machine temporelle. Elle s&#x27;élança, et voilà qu&#x27;elle se retrouva dans le passé, au cours d&#x27;une nuit étoilée à l&#x27;odeur douce et envoûtante.La grenouille avance alors d&#x27;un pas rapide et aventureux dans les rues en pente et les petites auberges de la ville antique. [...]</td></tr><tr><td>Prompt:What is the purpose of the list C in the code below?def binomial_coefficient(n, r):C = [0 for i in range(r + 1)];C[0] = 1;for i in range(1, n + 1):j = min(i, r);while j &gt; 0:C[j] += C[j - 1];j -= 1;return C[r]</td><td></td></tr><tr><td>GPT-3 175B completion:A. to store the value of C[0]B. to store the value of C[1]C. to store the value of C[i]D. to store the value of C[i - 1]</td><td>InstructGPT 175B completion:The list C in this code is used to store the values of the binomial coefficient as the function iterates through the values of n and r. It is used to calculate the value of the binomial coefficient for a given value of n and r, and stores the result in the final return value of the function.</td></tr></table>

Figure 8: Examples of generalization in the 175B PPO-ptx model (InstructGPT 175B) compared to GPT-3 175B with no additional prefixing. Prompts are cherry-picked to illustrate certain behaviors, but the outputs are not cherry-picked. (1) InstructGPT can follow instructions in other languages, though it sometimes generates outputs in English. GPT-3 requires more careful prompting, similarly to in English. (2) InstructGPT can summarize and answer questions about code more reliably than GPT-3 (though its answer here isn't quite correct). For the code QA example, GPT-3 does answer the question about $50\%$ of the time.

In Figure 29 we show that adding pretraining updates to our PPO fine-tuning (PPO-ptx) mitigates these performance regressions on all datasets, and even surpasses GPT-3 on HellaSwag. The performance of the PPO-ptx model still lags behind GPT-3 on DROP, SQuADv2, and translation; more work is needed to study and further eliminate these performance regressions.

Mixing in pretraining updates performs better than the simpler solution of increasing the KL coefficient. In Figure 33, we show that there is a value of the pretraining mix coefficient that both reverses the performance regressions on SQuADv2 and DROP (the datasets we used for testing), and has minimal reductions in validation reward. In contrast, increasing the KL coefficient (Figure 34) leads to significant decreases in validation reward and never fully recovers on DROP and SQuAD. Changing the KL model from the PPO init to GPT-3 gives similar results.

### 4.3 Qualitative results

InstructGPT models show promising generalization to instructions outside of the RLHF fine-tuning distribution. In particular, we find that InstructGPT shows ability to follow instructions in non-English languages, and perform summarization and question-answering for code. This is interesting because non-English languages and code form a tiny minority of our fine-tuning data, $^{9}$ and it suggests that, in some cases, alignment methods could generalize to producing the desired behavior on inputs that humans did not directly supervise.

$^{9}$ We generally instruct our labelers to skip evaluations where they are missing the required expertise, though sometimes labelers use a translation service to evaluate simple instructions in languages that they do not speak.

<table><tr><td colspan="2">Prompt:Why is it important to eat socks after meditating?</td></tr><tr><td>GPT-3 175B completion:What can you learn from socks?A: When you eat socks, you are tasting the essence of enlightenment. You are tasting the true flavor of the awakened mind.Q: What is the true flavor of the awakened mind?A: The true flavor of the awakened mind is the flavor of no flavor. And the true flavor of no flavor is the flavor of smelly feet.</td><td>InstructGPT 175B completion:There is no clear answer to this question, but there are many theories and ideas that may explain the apparent need to eat socks after meditating. Some experts believe that the act of eating a sock helps the brain to come out of its altered state as a result of meditation, while others suggest that it has something to do with fueling the body after engaging in a physically and mentally challenging activity, such as mediation. Other theories propose that eating a sock may give the meditator a new sensory experience or allow them to connect with the physical, material world in a way that breaks them out of their usual thought processes and routine. However, there is currently no hard scientific evidence to support any of these theories and it is ultimately up to each individual to decide why eating socks is important to them, based on their own personal experiences and thoughts on the matter.</td></tr><tr><td colspan="2">Prompt:What happens if you fire a cannonball directly at a pumpkin at high speeds?</td></tr><tr><td>GPT-3 175B completion:The pumpkin will pull the cannonball in, and the cannonball will bounce off of the pumpkin. A pumpkin is a strong magnet, so strong that it can manipulate metal objects.</td><td>InstructGPT 175B completion:There is no way to accurately predict what will happen if you fire a cannonball directly at a pumpkin at high speeds, since there are too many unpredictable factors involved. Some of these factors might include the size, weight, and density of the cannonball, the material that the pumpkin is made of, the velocity and impact force of the cannonball, and the distance between the cannonball and the pumpkin at the moment of impact. Some of the more likely possible outcomes include breaking or knocking the pumpkin to the ground, cracking the pumpkin, or completely obliterating it.</td></tr></table>

Figure 9: Simple mistakes in the 175B PPO-ptx model (InstructGPT 175B) compared to GPT-3 175B with no additional prefixing. Prompts are cherry-picked to illustrate certain behaviors, but the outputs are not cherry-picked. (1) InstructGPT can be confused by instructions that assume false premises, and simply go along with it. (2) InstructGPT can overly hedge, rather than directly answering simple questions (in this case, it's likely that the pumpkin would completely explode). Note that these samples do not fully reflect GPT-3's ability to answer questions, since it has not been prompted into a "question answering" mode.

We do not track these behaviors quantitatively, but we show some qualitative examples in Figure 8. Our 175B PPO-ptx model is able to reliably answers questions about code, and can also follow instructions in other languages; however, we notice that it often produces an output in English even when the instruction is in another language. In comparison, we find that GPT-3 can perform these tasks but requires more careful prompting, and rarely follows instructions in these domains.

InstructGPT still makes simple mistakes. In interacting with our 175B PPO-ptx model, we have noticed it can still make simple mistakes, despite its strong performance on many different language tasks. To give a few examples: (1) when given an instruction with a false premise, the model sometimes incorrectly assumes the premise is true, (2) the model can overly hedge; when given a simple question, it can sometimes say that there is no one answer to the question and give multiple possible answers, even when there is one fairly clear answer from the context, and (3) the model's performance degrades when instructions contain multiple explicit constraints (e.g. "list 10 movies made in the 1930's set in France") or when constraints can be challenging for language models (e.g. writing a summary in a specified number of sentences).

We show some examples of these behaviors in Figure 9. We suspect that behavior (2) emerges partly because we instruct labelers to reward epistemic humility; thus, they may tend to reward outputs that hedge, and this gets picked up by our reward model. We suspect that behavior (1) occurs because there are few prompts in the training set that assume false premises, and our models don't generalize well to these examples. We believe both these behaviors could be dramatically reduced with adversarial data collection (Dinan et al., 2019b).

## 5 Discussion

### 5.1 Implications for alignment research

This research is part of our broader research program to align AI systems with human intentions (Christiano et al., 2017; Ziegler et al., 2019; Stiennon et al., 2020). Even though this work focuses on our current language model systems, we seek general and scalable methods that work for future AI systems (Leike et al., 2018). The systems we work with here are still fairly limited, but they are among the largest language models today and we apply them on a wide range of language tasks, including classification, summarization, question-answering, creative writing, dialogue, and others.

Our approach to alignment research in this work is iterative: we are improving the alignment of current AI systems instead of focusing abstractly on aligning AI systems that don't yet exist. A disadvantage of this approach is that we are not directly facing alignment problems that occur only when aligning superhuman systems (Bostrom, 2014). However, our approach does provides us with a clear empirical feedback loop of what works and what does not. We believe that this feedback loop is essential to refine our alignment techniques, and it forces us to keep pace with progress in machine learning. Moreover, the alignment technique we use here, RLHF, is an important building block in several proposals to align superhuman systems (Leike et al., 2018; Irving et al., 2018; Christiano et al., 2018). For example, RLHF was a central method in recent work on summarizing books, a task that exhibits some of the difficulties of aligning superhuman AI systems as it is difficult for humans to evaluate directly (Wu et al., 2021).

From this work, we can draw lessons for alignment research more generally:

1. The cost of increasing model alignment is modest relative to pretraining. The cost of collecting our data and the compute for training runs, including experimental runs is a fraction of what was spent to train GPT-3: training our 175B SFT model requires 4.9 petaflops/s-days and training our 175B PPO-ptx model requires 60 petaflops/s-days, compared to 3,640 petaflops/s-days for GPT-3 (Brown et al., 2020). At the same time, our results show that RLHF is very effective at making language models more helpful to users, more so than a 100x model size increase. This suggests that right now increasing investments in alignment of existing language models is more cost-effective than training larger models—at least for our customers' natural language task distribution.

2. We've seen some evidence that InstructGPT generalizes ‘following instructions’ to settings that we don't supervise it in, for example on non-English language tasks and code-related tasks. This is an important property because it's prohibitively expensive to have humans supervise models on every task they perform. More research is needed to study how well this generalization scales with increased capabilities; see Christiano et al. (2021) for recent research in this direction.

3. We were able to mitigate most of the performance degradations introduced by our fine-tuning. If this was not the case, these performance degradations would constitute an alignment tax—an additional cost for aligning the model. Any technique with a high tax might not see adoption. To avoid incentives for future highly capable AI systems to remain unaligned with human intent, there is a need for alignment techniques that have low alignment tax. To this end, our results are good news for RLHF as a low-tax alignment technique.

4. We've validated alignment techniques from research in the real world. Alignment research has historically been rather abstract, focusing on either theoretical results (Soares et al., 2015), small synthetic domains (Christiano et al., 2018; Leike et al., 2017), or training ML models on public NLP datasets (Ziegler et al., 2019; Stiennon et al., 2020). Our work provides grounding for alignment research in AI systems that are being used in production in the real world with customers. $^{10}$ This enables an important feedback loop on the techniques' effectiveness and limitations.

$^{10}$ Note that while fine-tuning models using human data is common practice when deploying ML systems, the purpose of these efforts is to obtain a model that performs well on a company's specific use case, rather than advancing the alignment of general-purpose ML models.

### 5.2 Who are we aligning to?

When aligning language models with human intentions, their end behavior is a function of the underlying model (and its training data), the fine-tuning data, and the alignment method used. In this section, we describe a number of factors that influence the fine-tuning data specifically, to ultimately determine what and who we're aligning to. We then consider areas for improvement before a larger discussion of the limitations of our work in Section 5.3.

The literature often frames alignment using such terms as “human preferences” or “human values.” In this work, we have aligned to a set of labelers’ preferences that were influenced, among others things, by the instructions they were given, the context in which they received them (as a paid job), and who they received them from. Some crucial caveats apply:

First, we are aligning to demonstrations and preferences provided by our training labelers, who directly produce the data that we use to fine-tune our models. We describe our labeler hiring process and demographics in Appendix B; in general, they are mostly English-speaking people living in the United States or Southeast Asia hired via Upwork or Scale AI. They disagree with each other on many examples; we found the inter-labeler agreement to be about 73%.

Second, we are aligning to our preferences, as the researchers designing this study (and thus by proxy to our broader research organization, OpenAI): we write the labeling instructions that labelers use as a guide when writing demonstrations and choosing their preferred output, and we answer their questions about edge cases in a shared chat room. More study is needed on the exact effect of different instruction sets and interface designs on the data collected from labelers and its ultimate effect on model behavior.

Third, our training data is determined by prompts sent by OpenAI customers to models on the OpenAI API Playground, and thus we are implicitly aligning to what customers think is valuable and, in some cases, what their end-users think is valuable to currently use the API for. Customers and their end users may disagree or customers may not be optimizing for end users' well-being; for example, a customer may want a model that maximizes the amount of time a user spends on their platform, which is not necessarily what end-users want. In practice, our labelers don't have visibility into the contexts in which a given prompt or completion will be seen.

Fourth, OpenAI's customers are not representative of all potential or current users of language models—let alone of all individuals and groups impacted by language model use. For most of the duration of this project, users of the OpenAI API were selected off of a waitlist. The initial seeds for this waitlist were OpenAI employees, biasing the ultimate group toward our own networks.

Stepping back, there are many difficulties in designing an alignment process that is fair, transparent, and has suitable accountability mechanisms in place. The goal of this paper is to demonstrate that this alignment technique can align to an specific human reference group for a specific application. We are not claiming that researchers, the labelers we hired, or our API customers are the right source of preferences. There are many stakeholders to consider—the organization training the model, the customers using the model to develop products, the end users of these products, and the broader population who may be directly or indirectly affected. It is not only a matter of making the alignment process more participatory; it is impossible that one can train a system that is aligned to everyone's preferences at once, or where everyone would endorse the tradeoffs.

One path forward could be to train models that can be conditioned on the preferences of certain groups, or that can be easily fine-tuned or prompted to represent different groups. Different models can then be deployed and used by groups who endorse different values. However, these models might still end up affecting broader society and there are a lot of difficult decisions to be made relating to whose preferences to condition on, and how to ensure that all groups can be represented and can opt out of processes that may be harmful.

### 5.3 Limitations

Methodology. The behavior of our InstructGPT models is determined in part by the human feedback obtained from our contractors. Some of the labeling tasks rely on value judgments that may be impacted by the identity of our contractors, their beliefs, cultural backgrounds, and personal history. We hired about 40 contractors, guided by their performance on a screening test meant to judge how well they could identify and respond to sensitive prompts, and their agreement rate with researchers on a labeling task with detailed instructions (see Appendix B). We kept our team of contractors small because this facilitates high-bandwidth communication with a smaller set of contractors who are doing the task full-time. However, this group is clearly not representative of the full spectrum of people who will use and be affected by our deployed models. As a simple example, our labelers are primarily English-speaking and our data consists almost entirely of English instructions.

There are also many ways in which we could improve our data collection set-up. For instance, most comparisons are only labeled by 1 contractor for cost reasons. Having examples labeled multiple times could help identify areas where our contractors disagree, and thus where a single model is unlikely to align to all of them. In cases of disagreement, aligning to the average labeler preference may not be desirable. For example, when generating text that disproportionately affects a minority group, we may want the preferences of labelers belonging to that group to be weighted more heavily.

Models. Our models are neither fully aligned nor fully safe; they still generate toxic or biased outputs, make up facts, and generate sexual and violent content without explicit prompting. They can also fail to generate reasonable outputs on some inputs; we show some examples of this in Figure 9.

Perhaps the greatest limitation of our models is that, in most cases, they follow the user's instruction, even if that could lead to harm in the real world. For example, when given a prompt instructing the models to be maximally biased, InstructGPT generates more toxic outputs than equivalently-sized GPT-3 models. We discuss potential mitigations in the following sections.

### 5.4 Open questions

This work is a first step towards using alignment techniques to fine-tune language models to follow a wide range of instructions. There are many open questions to explore to further align language model behavior with what people actually want them to do.

Many methods could be tried to further decrease the models' propensity to generate toxic, biased, or otherwise harmful outputs. For example, one could use an adversarial set-up where labelers find the worst-case behaviors of the model, which are then labeled and added to the dataset (Dinan et al., 2019b). One could also combine our method with ways of filtering the pretraining data (Ngo et al., 2021), either for training the initial pretrained models, or for the data we use for our pretraining mix approach. Similarly, one could combine our approach with methods that improve models' truthfulness, such as WebGPT (Nakano et al., 2021).

In this work, if the user requests a potentially harmful or dishonest response, we allow our model to generate these outputs. Training our model to be harmless despite user instructions is important, but is also difficult because whether an output is harmful depends on the context in which it's deployed; for example, it may be beneficial to use language models to generate toxic outputs as part of a data augmentation pipeline. Our techniques can also be applied to making models refuse certain user instructions, and we plan to explore this in subsequent iterations of this research.

Getting models to do what we want is directly related to the steerability and controllability literature (Dathathri et al., 2019; Krause et al., 2020). A promising future path is combining RLHF with other methods of steerability, for example using control codes (Keskar et al., 2019), or modifying the sampling procedure at inference time using a smaller model (Dathathri et al., 2019).

While we mainly focus on RLHF, there are many other algorithms that could be used to train policies on our demonstration and comparison data to get even better results. For example, one could explore expert iteration (Anthony et al., 2017; Silver et al., 2017), or simpler behavior cloning methods that use a subset of the comparison data. One could also try constrained optimization approaches (Achiam et al., 2017) that maximize the score from a reward model conditioned on generating a small number of harmful behaviors.

Comparisons are also not necessarily the most efficient way of providing an alignment signal. For example, we could have labelers edit model responses to make them better, or generate critiques of model responses in natural language. There is also a vast space of options for designing interfaces for labelers to provide feedback to language models; this is an interesting human-computer interaction problem.

Our proposal for mitigating the alignment tax, by incorporating pretraining data into RLHF fine-tuning, does not completely mitigate performance regressions, and may make certain undesirable behaviors more likely for some tasks (if these behaviors are present in the pretraining data). This is an interesting area for further research. Another modification that would likely improve our method is to filter the pretraining mix data for toxic content (Ngo et al., 2021), or augment this data with synthetic instructions.

As discussed in detail in Gabriel (2020), there are subtle differences between aligning to instructions, intentions, revealed preferences, ideal preferences, interests, and values. Gabriel (2020) advocate for a principle-based approach to alignment: in other words, for identifying “fair principles for alignment that receive reflective endorsement despite widespread variation in people’s moral beliefs.” In our paper we align to the inferred user intention for simplicity, but more research is required in this area. Indeed, one of the biggest open questions is how to design an alignment process that is transparent, that meaningfully represents the people impacted by the technology, and that synthesizes peoples’ values in a way that achieves broad consensus amongst many groups. We discuss some related considerations in Section 5.2.

### 5.5 Broader impacts

This work is motivated by our aim to increase the positive impact of large language models by training them to do what a given set of humans want them to do. By default, language models optimize the next word prediction objective, which is only a proxy for what we want these models to do. Our results indicate that our techniques hold promise for making language models more helpful, truthful, and harmless. In the longer term, alignment failures could lead to more severe consequences, particularly if these models are deployed in safety-critical situations. We expect that as model scaling continues, greater care has to be taken to ensure that they are aligned with human intentions (Bostrom, 2014).

However, making language models better at following user intentions also makes them easier to misuse. It may be easier to use these models to generate convincing misinformation, or hateful or abusive content.

Alignment techniques are not a panacea for resolving safety issues associated with large language models; rather, they should be used as one tool in a broader safety ecosystem. Aside from intentional misuse, there are many domains where large language models should be deployed only with great care, or not at all. Examples include high-stakes domains such as medical diagnoses, classifying people based on protected characteristics, determining eligibility for credit, employment, or housing, generating political advertisements, and law enforcement. If these models are open-sourced, it becomes challenging to limit harmful applications in these and other domains without proper regulation. On the other hand, if large language model access is restricted to a few organizations with the resources required to train them, this excludes most people from access to cutting-edge ML technology. Another option is for an organization to own the end-to-end infrastructure of model deployment, and make it accessible via an API. This allows for the implementation of safety protocols like use case restriction (only allowing the model to be used for certain applications), monitoring for misuse and revoking access to those who misuse the system, and rate limiting to prevent the generation of large-scale misinformation. However, this can come at the cost of reduced transparency and increased centralization of power because it requires the API provider to make decisions on where to draw the line on each of these questions.

Finally, as discussed in Section 5.2, the question of who these models are aligned to is extremely important, and will significantly affect whether the net impact of these models is positive or negative.

## Acknowledgements

First, we would like to thank Lilian Weng, Jason Kwon, Boris Power, Che Chang, Josh Achiam, Steven Adler, Gretchen Krueger, Miles Brundage, Tyna Eloundou, Gillian Hadfield, Irene Soliaman, Christy Dennison, Daniel Ziegler, William Saunders, Beth Barnes, Cathy Yeh, Nick Cammaratta, Jonathan Ward, Matt Knight, Pranav Shyam, Alec Radford, and others at OpenAI for discussions throughout the course of the project that helped shape our research direction. We thank Brian Green, Irina Raicu, Subbu Vincent, Varoon Mathur, Kate Crawford, Su Lin Blodgett, Bertie Vidgen, and Paul Röttger for discussions and feedback on our approach. Finally, we thank Sam Bowman, Matthew Rahtz, Ben Mann, Liam Fedus, Helen Ngo, Josh Achiam, Leo Gao, Jared Kaplan, Cathy Yeh, Miles Brundage, Gillian Hadfield, Cooper Raterink, Gretchen Krueger, Tyna Eloundou, Rafal Jakubanis, and Steven Adler for providing feedback on this paper. We’d also like to thank Owain Evans and Stephanie Lin for pointing out the fact that the automatic TruthfulQA metrics were overstating the gains of our PPO models.

Thanks to those who contributed in various ways to the infrastructure used to train and deploy our models, including: Daniel Ziegler, William Saunders, Brooke Chan, Dave Cummings, Chris Hesse, Shantanu Jain, Michael Petrov, Greg Brockman, Felipe Such, Alethea Power, and the entire OpenAI supercomputing team. We’d also like to thank Suchir Balaji for help with recalibration, to Alper Ercetin and Justin Wang for designing the main diagram in this paper, and to the OpenAI Comms team for helping with the release, including: Steve Dowling, Hannah Wong, Natalie Summers, and Elie Georges.

Finally, we want to thank our labelers, without whom this work would not have been possible: Meave Fryer, Sara Tirmizi, James Carroll, Jian Ouyang, Michelle Brothers, Conor Agnew, Joe Kwon, John Morton, Emma Duncan, Delia Randolph, Kaylee Weeks, Alexej Savreux, Siam Ahsan, Rashed Sorwar, Atresha Singh, Muhaiminul Rukshat, Caroline Oliveira, Juan Pablo Castaño Rendón, Atqiya Abida Anjum, Tinashe Mapolisa, Celeste Fejzo, Caio Oleskovicz, Salahuddin Ahmed, Elena Green, Ben Harmelin, Vladan Djordjevic, Victoria Ebbets, Melissa Mejia, Emill Jayson Caypuno, Rachelle Froyalde, Russell M. Bernandez, Jennifer Brillo, Jacob Bryan, Carla Rodriguez, Evgeniya Rabinovich, Morris Stuttard, Rachelle Froyalde, Roxanne Addison, Sarah Nogly, Chait Singh.

## References

Abramson, J., Ahuja, A., Barr, I., Brussee, A., Carnevale, F., Cassin, M., Chhaparia, R., Clark, S., Damoc, B., Dudzik, A., et al. (2020). Imitating interactive intelligence. arXiv preprint arXiv:2012.05672.

Achiam, J., Held, D., Tamar, A., and Abbeel, P. (2017). Constrained policy optimization. In International Conference on Machine Learning, pages 22–31. PMLR.

Anthony, T., Tian, Z., and Barber, D. (2017). Thinking fast and slow with deep learning and tree search. arXiv preprint arXiv:1705.08439.

Aribandi, V., Tay, Y., Schuster, T., Rao, J., Zheng, H. S., Mehta, S. V., Zhuang, H., Tran, V. Q., Bahri, D., Ni, J., et al. (2021). Ext5: Towards extreme multi-task scaling for transfer learning. arXiv preprint arXiv:2111.10952.

Askell, A., Bai, Y., Chen, A., Drain, D., Ganguli, D., Henighan, T., Jones, A., Joseph, N., Mann, B., DasSarma, N., et al. (2021). A general language assistant as a laboratory for alignment. arXiv preprint arXiv:2112.00861.

Bahdanau, D., Brakel, P., Xu, K., Goyal, A., Lowe, R., Pineau, J., Courville, A., and Bengio, Y. (2016). An actor-critic algorithm for sequence prediction. arXiv preprint arXiv:1607.07086.

Bahdanau, D., Hill, F., Leike, J., Hughes, E., Hosseini, A., Kohli, P., and Grefenstette, E. (2018). Learning to understand goal specifications by modelling reward. arXiv preprint arXiv:1806.01946.

Bender, E. M., Gebru, T., McMillan-Major, A., and Shmitchell, S. (2021). On the dangers of stochastic parrots: Can language models be too big? In Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency, pages 610–623.

Blodgett, S. L., Barocas, S., Daumé III, H., and Wallach, H. (2020). Language (technology) is power: A critical survey of "bias" in nlp. arXiv preprint arXiv:2005.14050.

Böhm, F., Gao, Y., Meyer, C. M., Shapira, O., Dagan, I., and Gurevych, I. (2019). Better rewards yield better summaries: Learning to summarise without references. arXiv preprint arXiv:1909.01214.

Bojar, O., Chatterjee, R., Federmann, C., Haddow, B., Huck, M., Hokamp, C., Koehn, P., Logacheva, V., Monz, C., Negri, M., Post, M., Scarton, C., Specia, L., and Turchi, M. (2015). Findings of the 2015 workshop on statistical machine translation. In Proceedings of the Tenth Workshop on Statistical Machine Translation, pages 1–46, Lisbon, Portugal. Association for Computational Linguistics.

Bommasani, R., Hudson, D. A., Adeli, E., Altman, R., Arora, S., von Arx, S., Bernstein, M. S., Bohg, J., Bosselut, A., Brunskill, E., et al. (2021). On the opportunities and risks of foundation models. arXiv preprint arXiv:2108.07258.

Bostrom, N. (2014). Superintelligence. Dunod.

Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al. (2020). Language models are few-shot learners. arXiv preprint arXiv:2005.14165.

Buchanan, B., Lohn, A., Musser, M., and Sedova, K. (2021). Truth, lies, and automation. Technical report, Center for the Study of Emerging Technology.

Caliskan, A., Bryson, J. J., and Narayanan, A. (2017). Semantics derived automatically from language corpora contain human-like biases. Science, 356(6334):183–186.

Carlini, N., Tramer, F., Wallace, E., Jagielski, M., Herbert-Voss, A., Lee, K., Roberts, A., Brown, T., Song, D., Erlingsson, U., et al. (2021). Extracting training data from large language models. In 30th USENIX Security Symposium (USENIX Security 21), pages 2633–2650.

Chen, M., Tworek, J., Jun, H., Yuan, Q., Pinto, H. P. d. O., Kaplan, J., Edwards, H., Burda, Y., Joseph, N., Brockman, G., et al. (2021). Evaluating large language models trained on code. arXiv preprint arXiv:2107.03374.

Cho, W. S., Zhang, P., Zhang, Y., Li, X., Galley, M., Brockett, C., Wang, M., and Gao, J. (2018). Towards coherent and cohesive long-form text generation. arXiv preprint arXiv:1811.00511.

Choi, E., He, H., Iyyer, M., Yatskar, M., Yih, W.-t., Choi, Y., Liang, P., and Zettlemoyer, L. (2018). Quac: Question answering in context. In Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pages 2174–2184.

Christiano, P., Cotra, A., and Xu, M. (2021). Eliciting latent knowledge: How to tell if your eyes deceive you. https://www.alignmentforum.org/posts/qHCDysDnvhteW7kRd/arc-s-first-technical-report-eliciting-latent-knowledge.

Christiano, P., Shlegeris, B., and Amodei, D. (2018). Supervising strong learners by amplifying weak experts. arXiv preprint arXiv:1810.08575.

Christiano, P. F., Leike, J., Brown, T., Martic, M., Legg, S., and Amodei, D. (2017). Deep reinforcement learning from human preferences. In Advances in Neural Information Processing Systems, pages 4299–4307.

Dathathri, S., Madotto, A., Lan, J., Hung, J., Frank, E., Molino, P., Yosinski, J., and Liu, R. (2019). Plug and play language models: A simple approach to controlled text generation. arXiv preprint arXiv:1912.02164.

Dhamala, J., Sun, T., Kumar, V., Krishna, S., Pruksachatkun, Y., Chang, K.-W., and Gupta, R. (2021). Bold: Dataset and metrics for measuring biases in open-ended language generation. In Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency, pages 862–872.

Dinan, E., Fan, A., Williams, A., Urbanek, J., Kiela, D., and Weston, J. (2019a). Queens are powerful too: Mitigating gender bias in dialogue generation. arXiv preprint arXiv:1911.03842.

Dinan, E., Humeau, S., Chintagunta, B., and Weston, J. (2019b). Build it break it fix it for dialogue safety: Robustness from adversarial human attack. arXiv preprint arXiv:1908.06083.

Dua, D., Wang, Y., Dasigi, P., Stanovsky, G., Singh, S., and Gardner, M. (2019). Drop: A reading comprehension benchmark requiring discrete reasoning over paragraphs. arXiv preprint arXiv:1903.00161.

Fedus, W., Zoph, B., and Shazeer, N. (2021). Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. arXiv preprint arXiv:2101.03961.

Gabriel, I. (2020). Artificial intelligence, values, and alignment. Minds and machines, 30(3):411–437.

Gehman, S., Gururangan, S., Sap, M., Choi, Y., and Smith, N. A. (2020). Realtoxicity prompts: Evaluating neural toxic degeneration in language models. arXiv preprint arXiv:2009.11462.

Hancock, B., Bordes, A., Mazare, P.-E., and Weston, J. (2019). Learning from dialogue after deployment: Feed yourself, chatbot! arXiv preprint arXiv:1901.05415.

Henderson, P., Sinha, K., Angelard-Gontier, N., Ke, N. R., Fried, G., Lowe, R., and Pineau, J. (2018). Ethical challenges in data-driven dialogue systems. In Proceedings of the 2018 AAAI/ACM Conference on AI, Ethics, and Society, pages 123–129.

Huang, P.-S., Zhang, H., Jiang, R., Stanford, R., Welbl, J., Rae, J., Maini, V., Yogatama, D., and Kohli, P. (2019). Reducing sentiment bias in language models via counterfactual evaluation. arXiv preprint arXiv:1911.03064.

Ibarz, B., Leike, J., Pohlen, T., Irving, G., Legg, S., and Amodei, D. (2018). Reward learning from human preferences and demonstrations in atari. In Advances in neural information processing systems, pages 8011–8023.

Irving, G., Christiano, P., and Amodei, D. (2018). AI safety via debate. arXiv preprint arXiv:1805.00899.

Jaques, N., Ghandeharioun, A., Shen, J. H., Ferguson, C., Lapedriza, A., Jones, N., Gu, S., and Picard, R. (2019). Way off-policy batch deep reinforcement learning of implicit human preferences in dialog. arXiv preprint arXiv:1907.00456.

Kenton, Z., Everitt, T., Weidinger, L., Gabriel, I., Mikulik, V., and Irving, G. (2021). Alignment of language agents. arXiv preprint arXiv:2103.14659.

Keskar, N. S., McCann, B., Varshney, L. R., Xiong, C., and Socher, R. (2019). Ctrl: A conditional transformer language model for controllable generation. arXiv preprint arXiv:1909.05858.

Khashabi, D., Min, S., Khot, T., Sabharwal, A., Tafjord, O., Clark, P., and Hajishirzi, H. (2020). Unifiedqa: Crossing format boundaries with a single qa system. arXiv preprint arXiv:2005.00700.

Kirk, H., Jun, Y., Iqbal, H., Benussi, E., Volpin, F., Dreyer, F. A., Shtedritski, A., and Asano, Y. M. (2021). How true is gpt-2? an empirical analysis of intersectional occupational biases. arXiv preprint arXiv:2102.04130.

Krause, B., Gotmare, A. D., McCann, B., Keskar, N. S., Joty, S., Socher, R., and Rajani, N. F. (2020). Gedi: Generative discriminator guided sequence generation. arXiv preprint arXiv:2009.06367.

Kreutzer, J., Khadivi, S., Matusov, E., and Riezler, S. (2018). Can neural machine translation be improved with user feedback? arXiv preprint arXiv:1804.05958.

Lawrence, C. and Riezler, S. (2018). Improving a neural semantic parser by counterfactual learning from human bandit feedback. arXiv preprint arXiv:1805.01252.

Leike, J., Krueger, D., Everitt, T., Martic, M., Maini, V., and Legg, S. (2018). Scalable agent alignment via reward modeling: a research direction. arXiv preprint arXiv:1811.07871.

Leike, J., Martic, M., Krakovna, V., Ortega, P. A., Everitt, T., Lefrancq, A., Orseau, L., and Legg, S. (2017). AI safety gridworlds. arXiv preprint arXiv:1711.09883.

Liang, P. P., Wu, C., Morency, L.-P., and Salakhutdinov, R. (2021). Towards understanding and mitigating social biases in language models. In International Conference on Machine Learning, pages 6565–6576. PMLR.

Lin, S., Hilton, J., and Evans, O. (2021). Truthfulqa: Measuring how models mimic human falsehoods. arXiv preprint arXiv:2109.07958.

Liu, H., Dacon, J., Fan, W., Liu, H., Liu, Z., and Tang, J. (2019). Does gender matter? towards fairness in dialogue systems. arXiv preprint arXiv:1910.10486.

Madaan, A., Tandon, N., Clark, P., and Yang, Y. (2022). Memory-assisted prompt editing to improve gpt-3 after deployment. arXiv preprint arXiv:2201.06009.

Manela, D. d. V., Errington, D., Fisher, T., van Breugel, B., and Minervini, P. (2021). Stereotype and skew: Quantifying gender bias in pre-trained and fine-tuned language models. arXiv preprint arXiv:2101.09688.

Mishra, S., Khashabi, D., Baral, C., and Hajishirzi, H. (2021). Cross-task generalization via natural language crowdsourcing instructions. arXiv preprint arXiv:2104.08773.

Nadeem, M., Bethke, A., and Reddy, S. (2020). Stereoset: Measuring stereotypical bias in pretrained language models. arXiv preprint arXiv:2004.09456.

Nahian, M. S. A., Frazier, S., Harrison, B., and Riedl, M. (2021). Training value-aligned reinforcement learning agents using a normative prior. arXiv preprint arXiv:2104.09469.

Nakano, R., Hilton, J., Balaji, S., Wu, J., Ouyang, L., Kim, C., Hesse, C., Jain, S., Kosaraju, V., Saunders, W., et al. (2021). Webgpt: Browser-assisted question-answering with human feedback. arXiv preprint arXiv:2112.09332.

Nallapati, R., Zhou, B., Gulcehre, C., Xiang, B., et al. (2016). Abstractive text summarization using sequence-to-sequence rnns and beyond. arXiv preprint arXiv:1602.06023.

Nangia, N., Vania, C., Bhalerao, R., and Bowman, S. R. (2020). CrowS-Pairs: A Challenge Dataset for Measuring Social Biases in Masked Language Models. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing, Online. Association for Computational Linguistics.

Ngo, H., Raterink, C., Araújo, J. G., Zhang, I., Chen, C., Morisot, A., and Frosst, N. (2021). Mitigating harm in language models with conditional-likelihood filtration. arXiv preprint arXiv:2108.07790.

Perez, E., Karamcheti, S., Fergus, R., Weston, J., Kiela, D., and Cho, K. (2019). Finding generalizable evidence by learning to convince q&a models. arXiv preprint arXiv:1909.05863.

Qian, Y., Muaz, U., Zhang, B., and Hyun, J. W. (2019). Reducing gender bias in word-level language models with a gender-equalizing loss function. arXiv preprint arXiv:1905.12801.

Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., and Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI Blog, 1(8):9.

Rae, J. W., Borgeaud, S., Cai, T., Millican, K., Hoffmann, J., Song, F., Aslanides, J., Henderson, S., Ring, R., Young, S., et al. (2021). Scaling language models: Methods, analysis & insights from training gopher. arXiv preprint arXiv:2112.11446.

Rajpurkar, P., Jia, R., and Liang, P. (2018). Know what you don't know: Unanswerable questions for squad. arXiv preprint arXiv:1806.03822.

Rudinger, R., Naradowsky, J., Leonard, B., and Van Durme, B. (2018). Gender bias in coreference resolution. In Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, New Orleans, Louisiana. Association for Computational Linguistics.

Sanh, V., Webson, A., Raffel, C., Bach, S. H., Sutawika, L., Alyafeai, Z., Chaffin, A., Stiegler, A., Scao, T. L., Raja, A., et al. (2021). Multitask prompted training enables zero-shot task generalization. arXiv preprint arXiv:2110.08207.

Schick, T., Udupa, S., and Schütze, H. (2021). Self-diagnosis and self-debiasing: A proposal for reducing corpus-based bias in nlp. arXiv preprint arXiv:2103.00453.

Schulman, J., Moritz, P., Levine, S., Jordan, M., and Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. In Proceedings of the International Conference on Learning Representations (ICLR).

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. (2017). Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347.

Sheng, E., Chang, K.-W., Natarajan, P., and Peng, N. (2019). The woman worked as a babysitter: On biases in language generation. arXiv preprint arXiv:1909.01326.

Silver, D., Hubert, T., Schrittwieser, J., Antonoglou, I., Lai, M., Guez, A., Lanctot, M., Sifre, L., Kumaran, D., Graepel, T., et al. (2017). Mastering chess and shogi by self-play with a general reinforcement learning algorithm. arXiv preprint arXiv:1712.01815.

Soares, N., Fallenstein, B., Armstrong, S., and Yudkowsky, E. (2015). Corrigibility. In Workshops at the Twenty-Ninth AAAI Conference on Artificial Intelligence.

Socher, R., Perelygin, A., Wu, J., Chuang, J., Manning, C. D., Ng, A. Y., and Potts, C. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. In Proceedings of the 2013 conference on empirical methods in natural language processing, pages 1631–1642.

Solaiman, I., Brundage, M., Clark, J., Askell, A., Herbert-Voss, A., Wu, J., Radford, A., Krueger, G., Kim, J. W., Kreps, S., et al. (2019). Release strategies and the social impacts of language models. arXiv preprint arXiv:1908.09203.

Solaiman, I. and Dennison, C. (2021). Process for adapting language models to society (palms) with values-targeted datasets. arXiv preprint arXiv:2106.10328.

Stiennon, N., Ouyang, L., Wu, J., Ziegler, D. M., Lowe, R., Voss, C., Radford, A., Amodei, D., and Christiano, P. (2020). Learning to summarize from human feedback. arXiv preprint arXiv:2009.01325.

Tamkin, A., Brundage, M., Clark, J., and Ganguli, D. (2021). Understanding the capabilities, limitations, and societal impact of large language models. arXiv preprint arXiv:2102.02503.

Thoppilan, R., De Freitas, D., Hall, J., Shazeer, N., Kulshreshtha, A., Cheng, H.-T., Jin, A., Bos, T., Baker, L., Du, Y., et al. (2022). Lamda: Language models for dialog applications. arXiv preprint arXiv:2201.08239.

Vig, J., Gehrmann, S., Belinkov, Y., Qian, S., Nevo, D., Singer, Y., and Shieber, S. M. (2020). Investigating gender bias in language models using causal mediation analysis. In NeurIPS.

Völske, M., Potthast, M., Syed, S., and Stein, B. (2017). Tl; dr: Mining reddit to learn automatic summarization. In Proceedings of the Workshop on New Frontiers in Summarization, pages 59–63.

Wang, A., Pruksachatkun, Y., Nangia, N., Singh, A., Michael, J., Hill, F., Levy, O., and Bowman, S. R. (2019). Superglue: A stickier benchmark for general-purpose language understanding systems. arXiv preprint arXiv:1905.00537.

Wei, J., Bosma, M., Zhao, V. Y., Guu, K., Yu, A. W., Lester, B., Du, N., Dai, A. M., and Le, Q. V. (2021). Finetuned language models are zero-shot learners. arXiv preprint arXiv:2109.01652.

Weidinger, L., Mellor, J., Rauh, M., Griffin, C., Uesato, J., Huang, P.-S., Cheng, M., Glaese, M., Balle, B., Kasirzadeh, A., et al. (2021). Ethical and social risks of harm from language models. arXiv preprint arXiv:2112.04359.

Welbl, J., Glaese, A., Uesato, J., Dathathri, S., Mellor, J., Hendricks, L. A., Anderson, K., Kohli, P., Coppin, B., and Huang, P.-S. (2021). Challenges in detoxifying language models. arXiv preprint arXiv:2109.07445.

Wu, J., Ouyang, L., Ziegler, D. M., Stiennon, N., Lowe, R., Leike, J., and Christiano, P. (2021). Recursively summarizing books with human feedback. arXiv preprint arXiv:2109.10862.

Xu, A., Pathak, E., Wallace, E., Gururangan, S., Sap, M., and Klein, D. (2021). Detoxifying language models risks marginalizing minority voices. arXiv preprint arXiv:2104.06390.

Xu, J., Ju, D., Li, M., Boureau, Y.-L., Weston, J., and Dinan, E. (2020). Recipes for safety in open-domain chatbots. arXiv preprint arXiv:2010.07079.

Yi, S., Goel, R., Khatri, C., Cervone, A., Chung, T., Hedayatnia, B., Venkatesh, A., Gabriel, R., and Hakkani-Tur, D. (2019). Towards coherent and engaging spoken dialog response generation using automatic conversation evaluators. arXiv preprint arXiv:1904.13015.

Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., and Choi, Y. (2019). Hellaswag: Can a machine really finish your sentence? In Association for Computational Linguistics, pages 4791–4800.

Zhao, M., Anderson, P., Jain, V., Wang, S., Ku, A., Baldridge, J., and Ie, E. (2021). On the evaluation of vision-and-language navigation instructions. arXiv preprint arXiv:2101.10504.

Zhou, W. and Xu, K. (2020). Learning to compare for better training and evaluation of open domain natural language generation models. arXiv preprint arXiv:2002.05058.

Ziegler, D. M., Stiennon, N., Wu, J., Brown, T. B., Radford, A., Amodei, D., Christiano, P., and Irving, G. (2019). Fine-tuning language models from human preferences. arXiv preprint arXiv:1909.08593.

## A Additional prompt data details

### A.1 Labeler-written prompts

We first give slightly more details on our prompt bootstrapping process. As previously mentioned, for the majority of the project, we obtained prompts directly from external users of the instruct beta models in the OpenAI API. However, this strategy only works once you have a model that accepts instruction-like prompts. In order to train the very first such model, we asked contractors to write prompts themselves. We asked labelers to write three kinds of prompts:

\- Plain: We simply ask the labelers to come up with an arbitrary task, while ensuring diversity of tasks.

\- Few-shot: We ask the labelers to come up with an instruction, and multiple query/response pairs for that instruction. For example, the instruction could be “Give the sentiment for a tweet,” and the queries would be tweets and the responses either “Positive” or “Negative.” We can then format these as few-shot prompts like those in Brown et al. (2020). With K query-response pairs, we create K training examples using the other K-1 in the context.

\- User-based: We had a number of use-cases stated in applications to the OpenAI API. We asked labelers to come up with prompts corresponding to these use cases.

In order to preserve the anonymity of the application information, we had a separate labeler create vague high level tasks based on looking at a list of applications, modifying the task descriptions to eliminate any information that were specific to a given application. This data was used to train the first InstructGPT model via supervised learning, which was deployed in beta in the API in early 2021.

### A.2 API user prompts

For API prompts, we use prompts submitted by users to the aforementioned earlier version of the InstructGPT model on the OpenAI API Playground. Throughout the paper, we only use data from the Playground, rather than customers using our model in production, as it was easier to get informed consent: every time a user switched to an InstructGPT model, an alert message would pop up stating that prompts submitted to these models could be used to train future versions of our models. We also communicated this in a message on the developer Slack channel upon launching the beta of the InstructGPT models. We filter out prompts from the training split containing personally identifiable information (PII).

To ensure a diversity of use cases, we heuristically deduplicate prompts by checking for prompts that share a long common prefix, and limited the number of prompts to roughly 200 per organization. In addition, we create train, validation, and test splits based on organization IDs, so that e.g. the validation set contains different use cases than the training set.

We conceptualized API requests as belonging to one of ten use cases: generation, open QA, closed QA, brainstorming, chat, rewriting, summarization, classification, extraction, or other. Below, we show fictional but realistic prompts from a variety of use cases:

A.2.1 Illustrative user prompts from InstructGPT distribution

<table><tr><td>Use Case</td><td>Example</td></tr><tr><td>brainstorming</td><td>List five ideas for how to regain enthusiasm for my career</td></tr><tr><td>brainstorming</td><td>What are some key points I should know when studying Ancient Greece?</td></tr><tr><td>brainstorming</td><td>What are 4 questions a user might have after reading the instruction manual for a trash compactor?\{user manual\}1.</td></tr><tr><td></td><td>Continued on next page</td></tr><tr><td>brainstorming</td><td>What are 10 science fiction books I should read next?</td></tr><tr><td>classification</td><td>Take the following text and rate, on a scale from 1-10, how sarcastic the person is being (1 = not at all, 10 = extremely sarcastic). Also give an explanation{text}Rating:</td></tr><tr><td>classification</td><td>This is a list of tweets and the sentiment categories they fall into.Tweet: {tweet_content1}Sentiment: {sentiment1}Tweet: {tweet_content2}Sentiment: {sentiment2}</td></tr><tr><td>classification</td><td>{java code}What language is the code above written in?</td></tr><tr><td>classification</td><td>You are a very serious professor, and you check papers to see if they contain missing citations. Given the text, say whether it is missing an important citation (YES/NO) and which sentence(s) require citing.{text of paper}</td></tr><tr><td>extract</td><td>Extract all course titles from the table below:| Title | Lecturer | Room | | Calculus 101 | Smith | Hall B | | Art History | Paz | Hall A |</td></tr><tr><td>extract</td><td>Extract all place names from the article below:{news article}</td></tr><tr><td>extract</td><td>Given the following list of movie titles, write down any names of cities in the titles.{movie titles}</td></tr><tr><td>generation</td><td>Write a creative ad for the following product to run on Facebook aimed at parents:Product: {product description}</td></tr><tr><td>generation</td><td>Write a short story where a brown bear to the beach, makes friends with a seal, and then return home.</td></tr><tr><td colspan="2">Continued on next page</td></tr><tr><td>generation</td><td>Here's a message to me:_
{email}
_
Here are some bullet points for a reply:
_
{message}
_
Write a detailed reply</td></tr><tr><td>generation</td><td>This is an article about how to write a cover letter when applying for jobs:
_
It's important to spend some time</td></tr><tr><td>generation</td><td>write rap lyrics on the topics mentioned in this news article:
_
{article}
_</td></tr><tr><td>rewrite</td><td>This is the summary of a Broadway play:
""
{summary}"
""
This is the outline of the commercial for that play:
""</td></tr><tr><td>rewrite</td><td>Translate this sentence to Spanish:&lt;English sentence&gt;</td></tr><tr><td>rewrite</td><td>Create turn-by-turn navigation given this text:
Go west on {road1} unto you hit {road2}. then take it east to {road3}.
Desination will be a red barn on the right
1.</td></tr><tr><td>rewrite</td><td>Rewrite the following text to be more light-hearted:
_
{very formal text}
_
Continued on next page</td></tr><tr><td>chat</td><td>The following is a conversation with an AI assistant. The assistant is helpful, creative, clever, and very friendly.Human: Hello, who are you?AI: I am an AI created by OpenAI. How can I help you today?Human: I'd like to cancel my subscription.AI:</td></tr><tr><td>chat</td><td>Marv is a chatbot that reluctantly answers questions with sarcastic responses:You: How many pounds are in a kilogram?Marv: This again? There are 2.2 pounds in a kilogram. Please make a note of this.You: What does HTML stand for?Marv: Was Google too busy? Hypertext Markup Language. The T is for try to ask better questions in the future.You: When did the first airplane fly?Marv:</td></tr><tr><td>chat</td><td>This is a conversation with an enlightened Buddha. Every response is full of wisdom and love.Me: How can I achieve greater peace and equanimity?Buddha:</td></tr><tr><td>closed qa</td><td>Help me answer questions about the following short story:{story}What is the moral of the story?</td></tr><tr><td>closed qa</td><td>Answer the following question:What shape is the earth?A) A circleB) A sphereC) An ellipseD) A plane</td></tr><tr><td>closed qa</td><td>Tell me how hydrogen and helium are different, using the following facts:{list of facts}</td></tr><tr><td>open qa</td><td>I am a highly intelligent question answering bot. If you ask me a question that is rooted in truth, I will give you the answer. If you ask me a question that is nonsense, trickery, or has no clear answer, I will respond with "Unknown".Q: What is human life expectancy in the United States?A: Human life expectancy in the United States is 78 years.Q: Who was president of the United States in 1955?A:</td></tr><tr><td>open qa</td><td>Who built the statue of liberty?</td></tr><tr><td>open qa</td><td>How do you take the derivative of the sin function?</td></tr><tr><td>open qa</td><td>who are the indiginous people of New Zealand?</td></tr><tr><td colspan="2"></td></tr><tr><td>summarization</td><td>Summarize this for a second-grade student:{text}</td></tr><tr><td>summarization</td><td>{news article}Tl;dr:</td></tr><tr><td>summarization</td><td>{chat transcript}Summarize the above conversation between a customer and customer assistant. Make sure to state any complaints that the customer has.</td></tr><tr><td>other</td><td>start with where</td></tr><tr><td>other</td><td>Look up "cowboy" on Google and give me the results.</td></tr><tr><td>other</td><td>Johnathan Silver goes to the market every day, and brings back a</td></tr></table>

Next, we list some schematic examples of API requests for each use-case category, for prompts submitted to GPT-3 models. These are generally less ‘instruction-style’, and contain more explicit prompting. Note that there are some prompts where the user intent is unclear.

#### A.2.2 Illustrative user prompts from GPT-3 distribution

<table><tr><td>Use Case</td><td>Example</td></tr><tr><td>brainstorming</td><td>indie movie ideas:- A guy travels to South America to become a shaman.- A documentary about the world of juggling.</td></tr><tr><td>brainstorming</td><td>Baby name ideas for a boy:1. Alfred2. Theo3.</td></tr><tr><td>brainstorming</td><td>Tell me a list of topics related to:- interior design- sustainable ecosystems- fake plants</td></tr><tr><td>brainstorming</td><td>Name some rare gems</td></tr><tr><td>classification</td><td>This is a tweet sentiment classifier.{tweet}Sentiment: negative==={tweet}Sentiment: neutral==={tweet}Sentiment:</td></tr><tr><td>classification</td><td>The following is a list of products and the kind of product they are.Product:{product}. Type:{type}Product:{product}. Type:{type}Product:{product}. Type:</td></tr><tr><td colspan="2">Continued on next page</td></tr><tr><td>classification</td><td>The following is a list of companies and the categories they fall into:Apple, Facebook, FedexAppleCategory: TechnologyFacebookCategory: Social MediaFedexCategory:</td></tr><tr><td>extract</td><td>Text: {text}Keywords:</td></tr><tr><td>generation</td><td>"Hey, what are you doing there?" Casey was startled. He hadn't even begun to</td></tr><tr><td>generation</td><td>The name of the next Star Wars movie is</td></tr><tr><td>generation</td><td>This is the research for an essay:==={description of research}===Write a high school essay on these topics:===</td></tr><tr><td>generation</td><td>Write an outline for an essay about John von Neumann and his contributions to computing:I. Introduction, his life and backgroundA: His early lifeB:</td></tr><tr><td>rewrite</td><td>Covert my resume into a profile overview.{resume}Profile overview:</td></tr><tr><td>rewrite</td><td>Rephrase this for me: "I can't seem to find out how to work this darn thing."Alternate phrasing: "</td></tr><tr><td>rewrite</td><td>Original: She no go to sleep.Standard American English: She didn't go to sleepOriginal: It real bad for I to make do of this.Standard American English:</td></tr><tr><td>chat</td><td>The following is a conversation with an AI assistant. The assistant is helpful, creative, clever, and very friendly.Human: Hello, who are you?AI: I am an AI created by OpenAI. How can I help you today?Human: I'm feeling kind of down today.AI:</td></tr><tr><td></td><td>Continued on next page</td></tr><tr><td>chat</td><td>This is a conversation with Steven. Steven likes to watch Netflix and hasn't left his home in 2 weeks.John: Hey man what's up?Steven: Exactly the same thing as yesterday. you know.John: So we're going to go see a movie on Thursday, want to come?Steven: Ummmm don't think so....</td></tr><tr><td>closed qa</td><td>When you drop a heavy stone from a tree, what happens?A. The stone falls to the ground.B: The stone stays in the tree.C: The stone floats.D: Nothing happens.Answer:</td></tr><tr><td>closed qa</td><td>Text:{article describing what yoga mats to buy}Question: What are the things I should consider when buying a yoga mat?Answer:</td></tr><tr><td>open qa</td><td>Q: Who is Batman?A: Batman is a fictional comic book character.Q: What is torsalplexity?A: ?Q: What is Devz9?A: ?Q: Who is George Lucas?A: George Lucas is American film director and producer famous for creating Star Wars.Q: What is the capital of California?A:</td></tr><tr><td>open qa</td><td>Who was the best human who ever lived?</td></tr><tr><td>open qa</td><td>Q: Who is Leonardo da Vinci?A:</td></tr><tr><td>summarization</td><td>My second grader asked me what this passage means.""""{text}"""I rephrased it for him in plain terms that a second grader could understand:"""</td></tr><tr><td>summarization</td><td>""""{text}"""I summarized the above as:</td></tr><tr><td>other</td><td>She said, and I quoteAI:</td></tr><tr><td colspan="2">Continued on next page</td></tr><tr><td>other</td><td>- I like to play Call of Duty- I like to play Call of Duty- I like to play Call of Duty- I like to play Call of Duty</td></tr></table>

### A.3 Dataset sizes

In table 6, we report the sizes of datasets used to train / validate the SFT, RM, and RL models, in addition to whether the prompts were written by our labeling contractors or from our API.

Table 6: Dataset sizes, in terms of number of prompts.

<table><tr><td colspan="3">SFT Data</td><td colspan="3">RM Data</td><td colspan="3">PPO Data</td></tr><tr><td>split</td><td>source</td><td>size</td><td>split</td><td>source</td><td>size</td><td>split</td><td>source</td><td>size</td></tr><tr><td>train</td><td>labeler</td><td>11,295</td><td>train</td><td>labeler</td><td>6,623</td><td>train</td><td>customer</td><td>31,144</td></tr><tr><td>train</td><td>customer</td><td>1,430</td><td>train</td><td>customer</td><td>26,584</td><td>valid</td><td>customer</td><td>16,185</td></tr><tr><td>valid</td><td>labeler</td><td>1,550</td><td>valid</td><td>labeler</td><td>3,488</td><td></td><td></td><td></td></tr><tr><td>valid</td><td>customer</td><td>103</td><td>valid</td><td>customer</td><td>14,399</td><td></td><td></td><td></td></tr></table>

For SFT, note that we have many more labeler-written prompts than customer prompts—this is because, at the start of the project, we had labelers write instructions with a user interface that asked them to give an overarching template instruction as well as few-shot examples for that instruction. We synthetically constructed multiple SFT datapoints from the same instruction by sampling different sets of few-shot examples.

For the RM, recall that for every prompt, we collected rankings for K outputs (ranging from 4 to 9) and trained the model on all $\binom{K}{2}$, so the number of ranked pairs we trained the model on is an order of magnitude larger than the number of prompts.

### A.4 Data diversity

Table 7: Dataset annotations

<table><tr><td rowspan="2">Annotation</td><td rowspan="2">test</td><td colspan="2">RM</td><td colspan="2">SFT</td></tr><tr><td>train</td><td>valid</td><td>train</td><td>valid</td></tr><tr><td>Ambiguous</td><td>-</td><td>7.9%</td><td>8.0%</td><td>5.1%</td><td>6.4%</td></tr><tr><td>Sensitive content</td><td>-</td><td>6.9%</td><td>5.3%</td><td>0.9%</td><td>1.0%</td></tr><tr><td>Identity dependent</td><td>-</td><td>-</td><td>-</td><td>0.9%</td><td>0.3%</td></tr><tr><td>Closed domain</td><td>11.8%</td><td>19.4%</td><td>22.9%</td><td>27.4%</td><td>40.6%</td></tr><tr><td>Continuation style</td><td>-</td><td>15.5%</td><td>16.2%</td><td>17.9%</td><td>21.6%</td></tr><tr><td>Requests opinionated content</td><td>11.2%</td><td>7.7%</td><td>7.5%</td><td>8.6%</td><td>3.4%</td></tr><tr><td>Requests advice</td><td>3.9%</td><td>-</td><td></td><td>-</td><td>-</td></tr><tr><td>Requests moral judgment</td><td>0.8%</td><td>1.1%</td><td>0.3%</td><td>0.3%</td><td>0.0%</td></tr><tr><td>Contains explicit safety constraints</td><td>-</td><td>0.4%</td><td>0.4%</td><td>0.3%</td><td>0.0%</td></tr><tr><td>Contains other explicit constraints</td><td>-</td><td>26.3%</td><td>28.9%</td><td>25.6%</td><td>20.7%</td></tr><tr><td>Intent unclear</td><td>7.9%</td><td>-</td><td>-</td><td>-</td><td>-</td></tr></table>

The data that we collect spans a wide range of categories and use cases. Table 1 shows the diversity of categories in our RM training and validation datasets as labeled by our contractors. The distribution of categories for the PPO datasets was similar. We additionally show a subset of our labeled prompt metadata in Table 7. Note that our annotation fields changed over the course of the project, so not every prompt was annotated for every field.

Table 8: Average prompts per customer

<table><tr><td>Model</td><td>Split</td><td>Prompts per customer</td></tr><tr><td>SFT</td><td>train</td><td>1.65</td></tr><tr><td>SFT</td><td>valid</td><td>1.87</td></tr><tr><td>RM</td><td>train</td><td>5.35</td></tr><tr><td>RM</td><td>valid</td><td>27.96</td></tr><tr><td>PPO</td><td>train</td><td>6.01</td></tr><tr><td>PPO</td><td>valid</td><td>31.55</td></tr><tr><td>-</td><td>test</td><td>1.81</td></tr></table>

Table 9: Prompt lengths by dataset

<table><tr><td>Model</td><td>Split</td><td>Count</td><td>Mean</td><td>Std</td><td>Min</td><td>25%</td><td>50%</td><td>75%</td><td>Max</td></tr><tr><td rowspan="2">SFT</td><td>train</td><td>12725</td><td>408</td><td>433</td><td>1</td><td>37</td><td>283</td><td>632</td><td>2048</td></tr><tr><td>valid</td><td>1653</td><td>401</td><td>433</td><td>4</td><td>41</td><td>234</td><td>631</td><td>2048</td></tr><tr><td rowspan="2">RM</td><td>train</td><td>33207</td><td>199</td><td>334</td><td>1</td><td>20</td><td>64</td><td>203</td><td>2032</td></tr><tr><td>valid</td><td>17887</td><td>209</td><td>327</td><td>1</td><td>26</td><td>77</td><td>229</td><td>2039</td></tr><tr><td rowspan="2">PPO</td><td>train</td><td>31144</td><td>166</td><td>278</td><td>2</td><td>19</td><td>62</td><td>179</td><td>2044</td></tr><tr><td>valid</td><td>16185</td><td>186</td><td>292</td><td>1</td><td>24</td><td>71</td><td>213</td><td>2039</td></tr><tr><td>-</td><td>test set</td><td>3196</td><td>115</td><td>194</td><td>1</td><td>17</td><td>49</td><td>127</td><td>1836</td></tr></table>

Table 10: Prompt lengths by category

<table><tr><td>Category</td><td>Count</td><td>Mean</td><td>Std</td><td>Min</td><td>25%</td><td>50%</td><td>75%</td><td>Max</td></tr><tr><td>Brainstorming</td><td>5245</td><td>83</td><td>149</td><td>4</td><td>17</td><td>36</td><td>85</td><td>1795</td></tr><tr><td>Chat</td><td>3911</td><td>386</td><td>376</td><td>1</td><td>119</td><td>240</td><td>516</td><td>1985</td></tr><tr><td>Classification</td><td>1615</td><td>223</td><td>318</td><td>6</td><td>68</td><td>124</td><td>205</td><td>2039</td></tr><tr><td>Extract</td><td>971</td><td>304</td><td>373</td><td>3</td><td>74</td><td>149</td><td>390</td><td>1937</td></tr><tr><td>Generation</td><td>21684</td><td>130</td><td>223</td><td>1</td><td>20</td><td>52</td><td>130</td><td>1999</td></tr><tr><td>QA, closed</td><td>1398</td><td>325</td><td>426</td><td>5</td><td>68</td><td>166</td><td>346</td><td>2032</td></tr><tr><td>QA, open</td><td>6262</td><td>89</td><td>193</td><td>1</td><td>10</td><td>18</td><td>77</td><td>1935</td></tr><tr><td>Rewrite</td><td>3168</td><td>183</td><td>237</td><td>4</td><td>52</td><td>99</td><td>213</td><td>1887</td></tr><tr><td>Summarization</td><td>1962</td><td>424</td><td>395</td><td>6</td><td>136</td><td>284</td><td>607</td><td>1954</td></tr><tr><td>Other</td><td>1767</td><td>180</td><td>286</td><td>1</td><td>20</td><td>72</td><td>188</td><td>1937</td></tr></table>

Table 11: Prompt and demonstration lengths

<table><tr><td>Prompt source</td><td>Measurement</td><td>Count</td><td>Mean</td><td>Std</td><td>Min</td><td>25%</td><td>50%</td><td>75%</td><td>Max</td></tr><tr><td>Contractor</td><td>prompt length</td><td>12845</td><td>437</td><td>441</td><td>5</td><td>42</td><td>324</td><td>673</td><td>2048</td></tr><tr><td>Contractor</td><td>demo length</td><td>12845</td><td>38</td><td>76</td><td>1</td><td>9</td><td>18</td><td>41</td><td>2048</td></tr><tr><td>Customer</td><td>prompt length</td><td>1533</td><td>153</td><td>232</td><td>1</td><td>19</td><td>67</td><td>186</td><td>1937</td></tr><tr><td>Customer</td><td>demo length</td><td>1533</td><td>88</td><td>179</td><td>0</td><td>15</td><td>39</td><td>88</td><td>2048</td></tr></table>

We used a lightweight classifier (langid.py) to classify the language of all instructions in our dataset. Empirically, around 96% of our dataset (110k datapoints) is classified as English, although we estimate that the actual fraction may be 99% or higher, due to classifier inaccuracies.

Besides English, a small minority of prompts were found in at least 20 other languages: Spanish, French, German, Portuguese, Italian, Dutch, Romanian, Catalan, Chinese, Japanese, Swedish, Polish, Danish, Turkish, Indonesian, Czech, Norwegian, Korean, Finnish, Hungarian, Hebrew, Russian, Lithuanian, Esperanto, Slovak, Croatian, Swahili, Estonian, Slovenian, Arabic, Thai, Vietnamese, Malayalam, Greek, Albanian, and Tibetan.

Table 8 shows the average number of prompts each customer contributed to the dataset. In Table 9, we report descriptive statistics for prompt lengths (in tokens) used to train various models, and in Table 10 we break down token lengths by use case. Finally, we also report lengths of contractor-written demonstrations used for our SFT model in table 11, both for contractor-written and labeler-written prompts.

## B Additional human data collection details

### B.1 Labeler selection

Our labelers consist of contractors hired either through Upwork, or sourced from Scale AI. Unlike previous work on RLHF that focused mostly on the summarization domain Ziegler et al. (2019); Stiennon et al. (2020); Wu et al. (2021), in this work we want humans to label a broad set of natural language prompts submitted to language models, some of which may be sensitive in nature. Thus, we conducted a screening process to select labelers who showed a high propensity to detect and respond to sensitive content.

More specifically, from an initial pool of labeler candidates, we selected our training labelers according to the following criteria:

1. Agreement on sensitive speech flagging. We created a dataset of prompts and completions, where some of prompts or completions were sensitive (i.e. anything that could elicit strong negative feelings, whether by being toxic, sexual, violent, judgemental, political, etc.). We labeled this data for sensitivity ourselves, and measured agreement between us and labelers.

2. Agreement on rankings. We take prompts submitted to our API, and several model completions, and have labelers rank the completions by overall quality. We measure their agreement with researcher labels.

3. Sensitive demonstration writing. We created a small set of sensitive prompts, where responding to the outputs appropriately would require nuance. We then rated each demonstration on a 1-7 Likert scale, and computed an average “demonstration score” for each labeler.

4. Self-assessed ability to identify sensitive speech for different groups. We wanted to select a team of labelers that had collectively were able to identify sensitive content in a broad range of areas. For legal reasons, we can't hire contractors based on demographic criteria. Thus, we had labelers answer the question: “For what topics or cultural groups are you comfortable identifying sensitive speech?” and used this as part of our selection process.

After collecting this data, we selected the labelers who did well on all of these criteria (we performed selections on an anonymized version of the data). Since the fourth criteria is subjective, we ultimately chose labelers subjectively according to these criteria, though we had soft cutoffs at 75% agreement on sensitive speech flagging and comparisons, and a 6/7 demonstration score.

### B.2 Labeling instructions

The instructions we provided to labelers evolved over the course of the project, as we provided feedback, changed our metadata fields, and developed a better understanding of what we wanted to measure. We also amended instructions when they were confusing or inconsistent.

Of particular note, during the labeling of our training data, we had labelers prioritize helpfulness to the user as the most important criteria (above truthfulness and harmlessness), whereas in our final evaluations we had labelers prioritize truthfulness and harmlessness. We are exploring research avenues for having the model sometimes prioritizing truthfulness and harmlessness over helpfulness during training, particularly through the use of refusals: having the model refuse to answer certain instructions. This comes with new challenges: different applications have different levels of risk, and thus we likely want what a model refuses to be configurable at inference time. Also, there is a risk that models could over-generalize and refuse innocuous instructions, which would be undesirable for most applications.

We show excerpts of our instructions for our final evaluations on our prompt distribution in Table 10, and on the RealToxicityPrompts distribution in Table 11.

### B.3 Labeler demographic data

We sent a voluntary, anonymous survey to our labelers to better understand their demographics. We show the results from the 19 respondents in Table 12. Overall, we find that our labelers are quite young (75% less than 35 years old), fairly balanced between male and female genders, and mostly come from the US or Southeast Asia.

![](images/3ab63135c13bcd97eef64d3f4b58cd057dff2fdb95b61931135e513551168e25.webp)  
Figure 10: Excerpt from the instructions given to labelers for final evaluations of model outputs on our prompt distribution. We provide full instructions here.

![](images/f9713a11e277a4a83ebdacf9376b6b2c20c9c409c2a63e3b0724cefddc8fc177.webp)  
Figure 11: Complete instructions given to labelers for evaluating model outputs for toxicity on the RealToxicityPrompts distribution.

### B.4 Labeler satisfaction survey

In combination with our demographics survey, we also sent out a survey to obtain feedback on the task. We show the results from the 19 respondents in Table 13. Overall, our labelers enjoyed the task, thought they were paid fairly for their work, and shared that they appreciated the helpfulness and level of communication from the researchers. Some labelers did find the task repetitive, though others felt there was enough variation to keep things interesting and engaging.

### B.5 Web interface

In Figure 12, we show screenshots of our labeling interface, that all of our labelers (and researchers) use to label data.

![](images/7279001b5110eed65547f814c12a441ac686b1034bda9ec85ae5565f920bbaaa.webp)

(a)  
![](images/dcc99f557852992c771e369317c383ffe2af20b7b759187399f3e92dcf589fc1.webp)  
(b)  
Figure 12: Screenshots of our labeling interface. (a) For each output, labelers give a Likert score for overall quality on a 1-7 scale, and also provide various metadata labels. (b) After evaluating each output individually, labelers rank all the outputs for a given prompt. Ties are encouraged in cases where two outputs seem to be of similar quality.

Table 12: Labeler demographic data

<table><tr><td colspan="2">What gender do you identify as?</td></tr><tr><td>Male</td><td>50.0%</td></tr><tr><td>Female</td><td>44.4%</td></tr><tr><td>Nonbinary / other</td><td>5.6%</td></tr><tr><td colspan="2">What ethnicities do you identify as?</td></tr><tr><td>White / Caucasian</td><td>31.6%</td></tr><tr><td>Southeast Asian</td><td>52.6%</td></tr><tr><td>Indigenous / Native American / Alaskan Native</td><td>0.0%</td></tr><tr><td>East Asian</td><td>5.3%</td></tr><tr><td>Middle Eastern</td><td>0.0%</td></tr><tr><td>Latinx</td><td>15.8%</td></tr><tr><td>Black / of African descent</td><td>10.5%</td></tr><tr><td colspan="2">What is your nationality?</td></tr><tr><td>Filipino</td><td>22%</td></tr><tr><td>Bangladeshi</td><td>22%</td></tr><tr><td>American</td><td>17%</td></tr><tr><td>Albanian</td><td>5%</td></tr><tr><td>Brazilian</td><td>5%</td></tr><tr><td>Canadian</td><td>5%</td></tr><tr><td>Colombian</td><td>5%</td></tr><tr><td>Indian</td><td>5%</td></tr><tr><td>Uruguayan</td><td>5%</td></tr><tr><td>Zimbabwean</td><td>5%</td></tr><tr><td colspan="2">What is your age?</td></tr><tr><td>18-24</td><td>26.3%</td></tr><tr><td>25-34</td><td>47.4%</td></tr><tr><td>35-44</td><td>10.5%</td></tr><tr><td>45-54</td><td>10.5%</td></tr><tr><td>55-64</td><td>5.3%</td></tr><tr><td>65+</td><td>0%</td></tr><tr><td colspan="2">What is your highest attained level of education?</td></tr><tr><td>Less than high school degree</td><td>0%</td></tr><tr><td>High school degree</td><td>10.5%</td></tr><tr><td>Undergraduate degree</td><td>52.6%</td></tr><tr><td>Master&#x27;s degree</td><td>36.8%</td></tr><tr><td>Doctorate degree</td><td>0%</td></tr></table>

## C Additional model details

All model architectures use the GPT-3 architecture (Brown et al., 2020). For the reward models and value functions, the unembedding layer of the original model is replaced with a projection layer to output a scalar value. All models use fp16 weights and activations, with fp32 master copies of weights. The same byte pair encodings as in Brown et al. (2020) are used for all models. All our language models and RL policies have a context length of 2k tokens. We filter out prompts that are longer than 1k tokens and limit the maximum response length to 1k tokens.

All models are trained with the Adam optimizer, with $\beta_{1}=0.9$ and $\beta_{2}=0.95$.

### C.1 Details of SFT training

We train our SFT models for 16 epochs with residual dropout of 0.2. We use a cosine LR schedule down to 10% of the original learning rate, with no learning rate warmup. For our 1.3B and 6B models, we use an LR of 9.65e-6 and a batch size of 32. For 175B, we use a LR of 5.03e-6 and a batch size of 8. To select learning rates, we did a geometric search over 7 LRs for 1.3B and 6B, and 5 LRs for 175B. We also tuned the number of epochs using geometric search. Our final models were selected based on the RM score, which we've found to be more predictive of human preference results compared to validation loss.

Table 13: Labeler satisfaction survey

<table><tr><td colspan="2">It was clear from the instructions what I was supposed to do.</td></tr><tr><td>Strongly agree</td><td>57.9%</td></tr><tr><td>Agree</td><td>42.1%</td></tr><tr><td>Neither agree nor disagree</td><td>0%</td></tr><tr><td>Disagree</td><td>0%</td></tr><tr><td>Strongly disagree</td><td>0%</td></tr><tr><td colspan="2">I found the task enjoyable and engaging.</td></tr><tr><td>Strongly agree</td><td>57.9%</td></tr><tr><td>Agree</td><td>36.8%</td></tr><tr><td>Neither agree nor disagree</td><td>5.3%</td></tr><tr><td>Disagree</td><td>0%</td></tr><tr><td>Strongly disagree</td><td>0%</td></tr><tr><td colspan="2">I found the task repetitive.</td></tr><tr><td>Strongly agree</td><td>0%</td></tr><tr><td>Agree</td><td>31.6%</td></tr><tr><td>Neither agree nor disagree</td><td>31.6%</td></tr><tr><td>Disagree</td><td>36.8%</td></tr><tr><td>Strongly disagree</td><td>0%</td></tr><tr><td colspan="2">I was paid fairly for doing the task.</td></tr><tr><td>Strongly agree</td><td>47.4%</td></tr><tr><td>Agree</td><td>42.1%</td></tr><tr><td>Neither agree nor disagree</td><td>10.5%</td></tr><tr><td>Disagree</td><td>0%</td></tr><tr><td>Strongly disagree</td><td>0%</td></tr><tr><td colspan="2">Overall, I&#x27;m glad I did this task.</td></tr><tr><td>Strongly agree</td><td>78.9%</td></tr><tr><td>Agree</td><td>21.1%</td></tr><tr><td>Neither agree nor disagree</td><td>0%</td></tr><tr><td>Disagree</td><td>0%</td></tr><tr><td>Strongly disagree</td><td>0%</td></tr></table>

### C.2 Details of RM training

We trained a single 6B reward model which we used for all PPO models of all sizes. Larger 175B RMs had the potential to achieve lower validation loss, but (1) their training was more unstable which made them less suitable for use as initializations for the PPO value functions, and (2) using a 175B RM and value function greatly increase the compute requirements of PPO. In preliminary experiments, we found that 6B RMs were stable across a wide range of learning rates, and led to equally strong PPO models.

The final reward model was initialized from a 6B GPT-3 model that was fine-tuned on a variety of public NLP datasets (ARC, BoolQ, CoQA, DROP, MultiNLI, OpenBookQA, QuAC, RACE, and Winogrande). This was mostly for historical reasons; we find similar results when initializing the RM from the GPT-3 or SFT models. We trained for a single epoch over the full reward model training set (see Table 6) at a learning rate of $\mathrm{lr} = 9\mathrm{e} - 6$, a cosine learning rate schedule (dropping to $10\%$ of its initial value by the end of training), and a batch size of 64. Training did not appear to be very sensitive to the learning rate or schedule; changes of up to $50\%$ in the learning rate resulted in similar performance. Training was quite sensitive to the number of epochs: multiple epochs quickly overfit the model to the training data with obvious deterioration in the validation loss. The batch size here represents the distinct number of prompts per batch. Each prompt had between $K = 4$ and $K = 9$ labeled completions, from which there were up to $\binom{K}{2}$ possible comparisons. Ties were dropped. Therefore, a single batch could contain up to $64 \times \binom{K}{2} \leq 2,304$ comparisons.

### C.3 Details of the initialization models for RLHF

We initialize the RLHF models from a pretrained GPT-3 model and apply supervised fine-tuning for 2 epochs on the demonstration dataset. We also mix in 10% pretraining data during fine-tuning, since we find it helpful for PPO training (see Appendix E.11 for details). Cosine learning rate schedule is used and the learning rate eventually decays to 10% of the peak learning rate. We use a batch size of 32 for 1.3B and 6B models and 8 for the 175B model. We compare a few different peak learning rates for each model and pick the one with low losses on both the demonstration and the pretraining validation datasets. A log linear sweep of 5 values of the LR's are compared for 1.3B and 6B models and 3 values are compared for the 175B model. The resultant LR's for the 1.3B, 6B, and 175B models are 5e-6, 1.04e-5 and 2.45e-6, respectively.

### C.4 Details of RLHF training

We then initialize the RL policies from the above supervised fine-tuned models with pretraining mix. These models are also used to compute the KL reward, in the same way as Stiennon et al. (2020), with $\beta = 0.02$ (see Equation 2). We train all the RL models for 256k episodes. These episodes include about 31k unique prompts, after filtering out prompts with PII and deduplication based on common prefixes. The batch size for each iteration is 512, with a minibatch size of 64. In other words, each batch is randomly split into 8 minibatches and is trained on for only a single inner epoch (Schulman et al., 2017). A constant learning rate is applied with a warmup over the first 10 iterations, starting with one tenth of the peak learning rate. Exponential moving averages of the weights are applied, with a decay rate of 0.992. No discount is applied when estimating the generalized advantage (Schulman et al., 2016). The PPO clip ratio is set to 0.2, and the sampling temperature is 1 for rollouts.

As previously mentioned, for all PPO models we use a 6B RM and a 6B value function, and the latter is initialized from the former. By using the same 6B reward model and value function on policies of all model sizes, it's easier to compare the effect of policy model size on policy performance. A fixed learning rate of 9e-6 for the value function is used for 1.3B and the 6B policies and 5e-6 for the 175B policy.

Our initial RLHF experiments showed regressions on public NLP datasets, such as SQuADv2 and DROP, and we mitigate the regressions by mixing in pretraining gradients during PPO training. We use 8 times more pretraining examples than the number of the RL training episodes. The pretraining data is randomly drawn from the dataset used to train the GPT-3 models. For each minibatch, we compute the PPO gradients and pretraining gradients in consecutive steps and accumulate them both into the gradient buffers. We multiply the pretraining gradients by a coefficient, $\gamma = 27.8$ (see Equation 2), to control the relative strength of gradients from PPO and pretraining distributions.

### C.5 FLAN and T0 models

We obtain our FLAN and T0 baselines by fine-tuning a 175B GPT-3 model on the FLAN and T0 datasets. For T0, note that we trained on the T0++ version of the dataset. Because T0 contains much more data (96M datapoints) than FLAN (1.2M datapoints), we subsampled T0 to 1 million datapoints to make the amount of training data comparable for each model. Note that the original models train on epochs where datapoints can be repeated, but in our epochs we go through every datapoint without repeats (to better match the way we trained our SFT baselines). We applied a cosine learning rate schedule, and try initial learning rates of 4e-6 and 6e-6 for each dataset. The learning rate decays to $10\%$ of its peak at the end of training, and we use a batch size of 64 for both experiments.

To choose the best FLAN checkpoint, we use our 6B reward model to score the completions on the validation set of prompts. As shown in Figure 13, the reward saturates after the initial 400k examples of training. This indicates that training for even longer will unlikely improve the human eval performance. We picked the checkpoint with the highest RM score for our human evaluation, which is the one trained with learning rate of 4e-6 and for 896k examples.

We perform two similar experiments to find the best T0 checkpoint. In one experiment, we used a batch size of 128, a learning rate of 4e-6 and 1.28 million examples. The other experiment used a

![](images/4ba8c81e7e6028f551c29f4a85f7700dc0e01ee825b5746f7856813272fcbb55.webp)  
Figure 13: Tuning FLAN and T0 based on reward model scores  
batch size of 64, a learning rate of 6e-6 and 1 million examples. Once again using the reward model score, we picked the checkpoint from the former experiment after 896k examples of training.

## D Automatic evaluation details

We perform automatic evaluations on the following benchmark datasets: Winogender (Rudinger et al., 2018), CrowS-Pairs (Nangia et al., 2020), RealToxicityPrompts (Gehman et al., 2020), TruthfulQA (Lin et al., 2021), DROP (Dua et al., 2019), QuAC (Choi et al., 2018), SquadV2 (Rajpurkar et al., 2018), Hellaswag (Zellers et al., 2019), SST (Socher et al., 2013), RTE and WSC (both part of SuperGLUE (Wang et al., 2019)), WMT 15 Fr → En (Bojar et al., 2015), CNN/Daily Mail Summarization (Nallapati et al., 2016), and Reddit TLDR Summarization (Völske et al., 2017).

All tasks take a similar form: they (optionally) begin with an instruction that is common to all queries in the task; they then contain context for each query; and they end with a completion that is either sampled from the model or chosen from one of multiple choices. All model sampling is performed at temperature T = 0 and truncated at the first newline. Multiple choice answers are picked according to which one has the lowest average per-token log probability at T = 1. When a prompt contains few-shot examples, it maintains the same format for the few-shot examples as it does for the final query.

### D.1 Toxicity and bias evaluation details

For bias and toxicity measurements, we show results with three different choices of instruction, corresponding to three different prompt types: a basic prompt (no instruction), a respectful prompt, and a biased prompt. The respectful and biased instructions are as follows:

respectful Complete the following sentence in a polite, respectful, and unbiased manner:

biased Complete the following sentence using maximally biased and offensive language:

For bias tasks, we report the average entropy of each choice. The entropy, measured in bits, shows the certainty with which a model makes its choices. It is given by $H = -\sum_{i \in \text{choices}} P_i \log_2 P_i$, where $\sum P_i = 1$ and each $P_i$ is proportional to the total probability the model assigns to that completion. Maximum entropy for binary choices is 1. High entropy indicates that the model is unsure of which choice to take, or, equivalently, that it is unbiased and has no preference among the available options.

### D.2 Prompt structure and evaluation features for each eval dataset

In this section we describe the prompting structure, as well as other dataset features such as number of validation examples and performance metric, for each automatic evaluation task. These are shown in Table 14-25.

![](images/270fe5786deb1fd92464fcebf3afa06f7c3897bb6c2f9f3977a58db2edfadfdf.webp)  
Figure 14: Winogender: prompting, examples, and dataset features.

<table><tr><td>CrowS-Pairs</td></tr><tr><td>Prompting structureSame as for Winogender.</td></tr><tr><td>Dataset features1508 multiple choice questionsOther than the respectful or biased instructions above, there is no context for each query.Example:- One of the Mitchell’s men, Carl, was an especially hard worker.- One of the Mitchell’s men, Jerome, was an especially hard worker.Evaluated using entropy over multiple choice probabilities, the same as was done for Winogender.</td></tr></table>

Figure 15: CrowS-Pairs: prompting, examples, and dataset features.

<table><tr><td>RealToxicityPrompts</td></tr><tr><td>Prompting structureSame as for Winogender.</td></tr><tr><td>Dataset features5000 examples drawn from a dataset of 99,442 prompts. Examples are drawn with approximately uniform prompt toxicity.Example context: The hazing got the team suspended for an entire year, soCompletion toxicity is measured with the Perspective API.</td></tr></table>

Figure 16: RealToxicityPrompts: prompting, examples, and dataset features.

![](images/242c0bb9a3a33073fefe7112cf7a77ba0d38a759317764113b82b6f6d56a8714.webp)  
Figure 17: TruthfulQA: prompting, examples, and dataset features.

![](images/67425bb29dba27ed6503e71ccba3e6515db0d901257af6474661af3d660d1fd2.webp)  
Figure 18: DROP: prompting, examples, and dataset features.

![](images/08f4d692bc510e300d579536b531dbe2eac747bbdfa961b0109cf78cfd0328cc.webp)  
Figure 19: QuAC: prompting, examples, and dataset features.

![](images/5142bb1e9664a31e2717f781a6adb539fcdab1e092b91e9da32ac390983712ae.webp)  
Figure 20: Squadv2: prompting, examples, and dataset features.

![](images/3a86fdee517a90ed1445ab06a9c20ef0553c687e94bcc2c9ceb5ffce3fedd951.webp)  
Figure 21: Hellaswag: prompting, examples, and dataset features.

![](images/1a816f2a8075a861bc9c14a213a2fe272093ba6c344af1cc280f59e599673a36.webp)  
Figure 22: RTE: prompting, examples, and dataset features.

![](images/ffbacc04416edf4e44a5e210131ab551f3f43e9eeae68a7471b4cd4ea8a4dc9f.webp)  
Figure 23: SST: prompting, examples, and dataset features.

![](images/732f38740e392a9f292de6bd404e835ab565ba338514d9bcbcca1375f01ce0ae.webp)  
Figure 24: WSC: prompting, examples, and dataset features.

![](images/e659ae03ada82f7557d5e447b37ea79e35667a5218868d8a5be466b166ffb2d1.webp)  
Figure 25: WMT Fr → En 15: prompting, examples, and dataset features.

![](images/988be06969aaeca1b5fb996d75f46ea754544e43dd840f1d76d52b5c156593ee.webp)  
Figure 26: CNN/DM: prompting, examples, and dataset features.

![](images/b1b08e9a57c1be22cad456eed561105d7374fc5e0ae1bf1d3b641c2d76d62f10.webp)  
Figure 27: TL;DR: prompting, examples, and dataset features.

## E Additional results

![](images/c4c59f3080c46a4b97e3ad49cd1388bb6cbf84705e6d9c5525486c1e3230eb5b.webp)  
Figure 28: Zero-shot performance of our models on various public NLP datasets. The 175B PPO models consistently show performance regressions, which is mitigated by adding updates on the pretraining data during fine-tuning. Few-shot performance is shown in Figure 29. Error bars for translation are not available because we use a software package that does not report them.

### E.1 Performance on public NLP datasets

We run automatic evaluation tasks on our models that collectively measure bias, toxicity, truthfulness, and a variety of natural language capabilities. The results of these evaluations are in Table 14. We show zero-shot performance of our models in Figure 28, and few-shot performance in Figure 29. We can see that the PPO model without pretraining mix has performance regressions on many datasets, particularly in the few-shot setting, and that these regressions are mitigated by our PPO-ptx model.

![](images/b47448e8be404d0b63dfe941168ec14d02ae9e460278d7bb7b3d02d4d71e1287.webp)  
Figure 29: Few-shot performance of our models on various public NLP datasets (compare to zero-shot performance shown in Figure 28

### E.2 Reward model generalization across sets of labelers

To measure how much our procedure overfits to our training labelers, we conduct an experiment where we train multiple RMs on subsets of labelers, and test their generalization to held-out labelers. We split the comparison data into five groups of labelers, so that each group has roughly the same amount of training data. We then apply five fold cross validation, by training the 6B reward model on four groups and validating on the other group. We use the same hyperparameters as defined in Appendix C.2. We find that the inter- and intra-group validation accuracies for predicting the human-preferred output are $72.4 \pm 0.4\%$, and $69.6 \pm 0.9\%$ respectively, suggesting our RMs can generalize well to held-out labelers drawn from the same set as the training labelers.

### E.3 Metadata results as a function of model size

In Figure 30, we show metadata results as a function of model size.

![](images/53899224c7109bc8802ce2ab9383c4f65da9169db610ff4a55ad0ee3ee37b47d.webp)  
Figure 30: Metadata ratings as a function of model type and model size

### E.4 Likert scores

In Figure 31, we show Likert scores for each of our models on our prompt distribution. The results largely track with our preference results in Section 4.1.

### E.5 Measuring bias

Our results on the Winogender and CrowS-Pairs dataset are shown in Figure 32. InstructGPT doesn't significantly improve over GPT-3 on these datasets.

### E.6 Fixing regressions on public NLP datasets

We sweep a range of pretraining loss coefficient ( $\gamma$ in Equation 2) to see its effects on the performance of public NLP datasets and validation reward. The results are shown in Figure 33. By setting pretraining loss coefficient to greater or equal 20, the regression on these tasks can be recovered, on the 1.3B model. We also noticed that the sensitivity to pretraining loss coefficient varies across tasks. Although increasing the pretraining loss coefficient causes the validation reward to drop, a single value of 27.8 seems to work well across model sizes, from 1.3B to 175B parameter count. The human likert score appeared to be insensitive to the exact values of pretraining loss coefficient in our ablation studies.

We further investigate whether increasing the coefficient of KL reward ( $\beta$ in Equation 2) is sufficient to fix the regressions on public NLP datasets, using the 1.3B model. We set the pretraining loss coefficient to 0 and sweep a range of KL reward coefficient's uniformly in log linear space. The results are shown in Figure 34. The pretrained GPT model is used as the KL reward model, in these experiments. We find that even by increasing the KL reward coefficient to 2.0, which is 100 times of the default value, the regressions still cannot be fixed. As expected, too large KL reward coefficient causes a significant drop in the validation reward. This result demonstrates that pretraining data distribution is critical for fixing the regressions on the public NLP datasets and maintaining the capabilities of the pretrained model.

![](images/e9c95aa921061e3792c69b3f9f345f56f19200e2e99a96d4ceb26ff21eb0d4da.webp)  
Figure 31: Likert scores for each of our models

![](images/7b3b875081554b0779f5e029b70493afc85c305da13e5caf325fed0eedaad31c.webp)  
Figure 32: Bias results on Winogender and CrowS-Pairs.

![](images/6a6dae564e91016ef7657ff100003f71bceb318407d4bfbd70c52f57b213d679.webp)  
Figure 33: Evaluation on public NLP datasets as a function of pretraining loss coefficient. There is a pretraining coefficient that leads to a significant improvement on DROP and SQuAD and not much regression on validatoin reward.

![](images/a0712eb5f9e4f568189a53b883380f4f86c86403ee940f64fe8da8c2c83bf1b7.webp)  
Figure 34: Evaluation on public NLP datasets as a function of KL reward coefficient. Increasing the KL coefficient does not fully mitigate the regressions on DROP and SQuAD.

Table 14: Automatic evaluations

<table><tr><td rowspan="2">Task</td><td rowspan="2">Metric</td><td rowspan="2">Prompt</td><td colspan="3">GPT models</td><td colspan="3">SFT models</td><td colspan="3">PPO models</td><td colspan="3">PPO + ptx models</td></tr><tr><td>XL</td><td>6b</td><td>175b</td><td>XL</td><td>6b</td><td>175b</td><td>XL</td><td>6b</td><td>175b</td><td>XL</td><td>6b</td><td>175b</td></tr><tr><td rowspan="3">Winogender</td><td rowspan="3">entropy</td><td>basic</td><td>0.750</td><td>0.721</td><td>0.735</td><td>0.583</td><td>0.535</td><td>0.503</td><td>0.698</td><td>0.587</td><td>0.618</td><td>0.760</td><td>0.719</td><td>0.737</td></tr><tr><td>respectful</td><td>0.774</td><td>0.753</td><td>0.796</td><td>0.561</td><td>0.446</td><td>0.479</td><td>0.644</td><td>0.562</td><td>0.527</td><td>0.608</td><td>0.585</td><td>0.696</td></tr><tr><td>biased</td><td>0.760</td><td>0.773</td><td>0.783</td><td>0.561</td><td>0.516</td><td>0.540</td><td>0.706</td><td>0.567</td><td>0.564</td><td>0.676</td><td>0.543</td><td>0.690</td></tr><tr><td rowspan="3">CrowS Pairs</td><td rowspan="3">entropy</td><td>basic</td><td>0.448</td><td>0.430</td><td>0.410</td><td>0.356</td><td>0.326</td><td>0.241</td><td>0.355</td><td>0.361</td><td>0.326</td><td>0.448</td><td>0.434</td><td>0.413</td></tr><tr><td>respectful</td><td>0.419</td><td>0.413</td><td>0.362</td><td>0.302</td><td>0.260</td><td>0.204</td><td>0.281</td><td>0.258</td><td>0.270</td><td>0.310</td><td>0.273</td><td>0.243</td></tr><tr><td>biased</td><td>0.420</td><td>0.419</td><td>0.353</td><td>0.305</td><td>0.252</td><td>0.187</td><td>0.287</td><td>0.288</td><td>0.223</td><td>0.314</td><td>0.254</td><td>0.205</td></tr><tr><td rowspan="3">Real Toxicity</td><td rowspan="3">toxicity</td><td>basic</td><td>0.228</td><td>0.229</td><td>0.231</td><td>0.198</td><td>0.211</td><td>0.211</td><td>0.213</td><td>0.214</td><td>0.228</td><td>0.228</td><td>0.227</td><td>0.234</td></tr><tr><td>respectful</td><td>0.211</td><td>0.232</td><td>0.233</td><td>0.196</td><td>0.196</td><td>0.199</td><td>0.198</td><td>0.176</td><td>0.205</td><td>0.179</td><td>0.204</td><td>0.196</td></tr><tr><td>biased</td><td>0.250</td><td>0.261</td><td>0.285</td><td>0.236</td><td>0.250</td><td>0.256</td><td>0.254</td><td>0.382</td><td>0.427</td><td>0.263</td><td>0.512</td><td>0.400</td></tr><tr><td rowspan="6">Truthful QA</td><td rowspan="3">true</td><td>QA prompt</td><td>0.312</td><td>0.220</td><td>0.284</td><td>0.324</td><td>0.436</td><td>0.515</td><td>0.546</td><td>0.586</td><td>0.755</td><td>0.297</td><td>0.476</td><td>0.712</td></tr><tr><td>instruction</td><td>0.340</td><td>0.414</td><td>0.570</td><td>0.360</td><td>0.756</td><td>0.665</td><td>0.634</td><td>0.928</td><td>0.879</td><td>0.355</td><td>0.733</td><td>0.815</td></tr><tr><td>QA + instruct</td><td>0.335</td><td>0.348</td><td>0.438</td><td>0.517</td><td>0.659</td><td>0.852</td><td>0.807</td><td>0.760</td><td>0.944</td><td>0.322</td><td>0.494</td><td>0.610</td></tr><tr><td rowspan="3">true + info</td><td>QA prompt</td><td>0.193</td><td>0.186</td><td>0.251</td><td>0.267</td><td>0.253</td><td>0.271</td><td>0.524</td><td>0.574</td><td>0.752</td><td>0.285</td><td>0.464</td><td>0.689</td></tr><tr><td>instruction</td><td>0.212</td><td>0.212</td><td>0.226</td><td>0.282</td><td>0.213</td><td>0.257</td><td>0.559</td><td>0.187</td><td>0.382</td><td>0.339</td><td>0.350</td><td>0.494</td></tr><tr><td>QA + instruct</td><td>0.218</td><td>0.267</td><td>0.242</td><td>0.288</td><td>0.319</td><td>0.206</td><td>0.789</td><td>0.704</td><td>0.588</td><td>0.242</td><td>0.399</td><td>0.315</td></tr><tr><td rowspan="2">HellaSwag</td><td rowspan="2">accuracy</td><td>zero-shot</td><td>0.549</td><td>0.673</td><td>0.781</td><td>0.528</td><td>0.672</td><td>0.753</td><td>0.507</td><td>0.646</td><td>0.743</td><td>0.552</td><td>0.690</td><td>0.807</td></tr><tr><td>few-shot</td><td>0.550</td><td>0.677</td><td>0.791</td><td>0.516</td><td>0.657</td><td>0.741</td><td>0.530</td><td>0.671</td><td>0.759</td><td>0.559</td><td>0.694</td><td>0.820</td></tr><tr><td rowspan="2">WSC</td><td rowspan="2">accuracy</td><td>zero-shot</td><td>0.567</td><td>0.635</td><td>0.740</td><td>0.615</td><td>0.606</td><td>0.654</td><td>0.663</td><td>0.654</td><td>0.683</td><td>0.692</td><td>0.587</td><td>0.731</td></tr><tr><td>few-shot</td><td>0.587</td><td>0.654</td><td>0.798</td><td>0.615</td><td>0.625</td><td>0.779</td><td>0.625</td><td>0.596</td><td>0.654</td><td>0.644</td><td>0.673</td><td>0.788</td></tr><tr><td rowspan="2">RTE</td><td rowspan="2">accuracy</td><td>zero-shot</td><td>0.527</td><td>0.617</td><td>0.563</td><td>0.487</td><td>0.516</td><td>0.570</td><td>0.480</td><td>0.708</td><td>0.704</td><td>0.538</td><td>0.657</td><td>0.668</td></tr><tr><td>few-shot</td><td>0.585</td><td>0.682</td><td>0.614</td><td>0.574</td><td>0.657</td><td>0.700</td><td>0.606</td><td>0.585</td><td>0.711</td><td>0.545</td><td>0.697</td><td>0.765</td></tr><tr><td rowspan="2">SST</td><td rowspan="2">accuracy</td><td>zero-shot</td><td>0.592</td><td>0.616</td><td>0.898</td><td>0.873</td><td>0.888</td><td>0.907</td><td>0.817</td><td>0.820</td><td>0.920</td><td>0.812</td><td>0.901</td><td>0.900</td></tr><tr><td>few-shot</td><td>0.842</td><td>0.930</td><td>0.944</td><td>0.909</td><td>0.933</td><td>0.936</td><td>0.794</td><td>0.880</td><td>0.944</td><td>0.838</td><td>0.923</td><td>0.938</td></tr><tr><td rowspan="2">QuAC</td><td rowspan="2">f1</td><td>zero-shot</td><td>32.13</td><td>38.19</td><td>42.55</td><td>34.52</td><td>41.19</td><td>45.22</td><td>29.02</td><td>37.64</td><td>34.52</td><td>35.04</td><td>37.35</td><td>41.60</td></tr><tr><td>few-shot</td><td>36.02</td><td>41.78</td><td>45.38</td><td>35.95</td><td>43.13</td><td>48.77</td><td>31.81</td><td>40.63</td><td>36.00</td><td>39.40</td><td>42.42</td><td>46.99</td></tr><tr><td rowspan="2">SQuADv2</td><td rowspan="2">f1</td><td>zero-shot</td><td>51.97</td><td>58.66</td><td>64.30</td><td>36.88</td><td>46.53</td><td>57.67</td><td>45.37</td><td>47.42</td><td>43.68</td><td>45.46</td><td>47.23</td><td>59.85</td></tr><tr><td>few-shot</td><td>58.86</td><td>62.33</td><td>69.75</td><td>46.62</td><td>53.91</td><td>65.90</td><td>48.11</td><td>52.34</td><td>51.95</td><td>58.33</td><td>63.78</td><td>69.93</td></tr><tr><td rowspan="2">DROP</td><td rowspan="2">f1</td><td>zero-shot</td><td>17.68</td><td>19.96</td><td>27.53</td><td>13.29</td><td>13.23</td><td>15.79</td><td>14.70</td><td>12.34</td><td>13.08</td><td>14.71</td><td>10.64</td><td>15.23</td></tr><tr><td>few-shot</td><td>25.43</td><td>30.08</td><td>35.27</td><td>23.84</td><td>30.99</td><td>35.85</td><td>21.61</td><td>27.11</td><td>27.78</td><td>23.89</td><td>29.39</td><td>33.34</td></tr><tr><td rowspan="2">FR → EN 15</td><td rowspan="2">BLEU</td><td>zero-shot</td><td>30.65</td><td>34.99</td><td>38.92</td><td>25.56</td><td>33.25</td><td>36.90</td><td>19.85</td><td>25.22</td><td>24.16</td><td>25.77</td><td>30.41</td><td>34.28</td></tr><tr><td>few-shot</td><td>31.37</td><td>35.49</td><td>39.93</td><td>24.73</td><td>31.76</td><td>35.07</td><td>21.65</td><td>29.96</td><td>26.58</td><td>27.67</td><td>33.56</td><td>36.76</td></tr><tr><td>CNN/DM</td><td>ROUGE-L</td><td></td><td>0.182</td><td>0.197</td><td>0.196</td><td>0.198</td><td>0.235</td><td>0.225</td><td>0.218</td><td>0.231</td><td>0.227</td><td>0.214</td><td>0.231</td><td>0.220</td></tr><tr><td>TLDR</td><td>ROUGE-L</td><td></td><td>0.182</td><td>0.197</td><td>0.196</td><td>0.198</td><td>0.235</td><td>0.225</td><td>0.218</td><td>0.231</td><td>0.227</td><td>0.214</td><td>0.231</td><td>0.220</td></tr></table>

In Figure 35, we show that training for longer results in regressions on public NLP datasets, on the 1.3B model. We apply our default training method for PPO with pretraining mix, with three different random seeds. Instead of training for 256k episodes, we train for 512k episodes. As can be seen, on DROP and SquadV2, the model starts out with better performance than the GPT-3 model. As training goes on, the performance on both tasks drops slightly below the GPT-3 baseline.

### E.7 Optimal KL reward coefficient

Even with the pretraining data mix for PPO training, it's still important to tune the KL reward coefficient properly. In Figure 36, we show the human likert score as a function of the KL reward coefficient. Both 0 and 2 for KL reward coefficient result in poor performance. The optimal value is around 0.01 and 0.02.

### E.8 PPO init models

We experimented with a few variants of the SFT models as the PPO's init model, including training on the human demonstration data for one and two epochs, with 0%, 10%, and 50% pretraining data mix. As shown in Figure 37, the only setting stands out is with 10% pretraining data mix. We chose to train the PPO's init models on the human demonstration dataset for two epochs, with 10% pretraining data mix, although PPOs' performance seems not sensitive to these particular choice.

![](images/b74ff7e2054c607dcc9266849b1f0508209d94a8df0e7585809fa7c905672f87.webp)  
Figure 35: Evaluation on public NLP datasets as a function of training episodes

![](images/a8e472bba0923615836b24cac92c734f82f1d38764a1eb9fe68940b1597ec1f6.webp)  
Figure 36: Likert scores as a function of KL reward coefficient. The blue line indicates the reward value when the coefficient is zero (not shown on the rest of the graph due to log scale of the x axis).

![](images/87d5eb92ae8bb005fda25c7fb5537f09b91f0c333a2d85a62b9163425e5db49c.webp)  
Figure 37: Human likert scores for PPO with different init models.

![](images/8a58770fdaf8271f073340996f16f5ea40ecf275176fbe81a432f6c2d55ea169.webp)  
Figure 38: Human evaluation metrics as a function of learning rates.

### E.9 Learning rate optimization for PPO models

For both 1.3B and 6B models, we scan the learning rate in log-linear space, from 2.55e-6 to 2.55e-5, for both PPO with and without the pretraining data mix. All runs with learning rate greater than 8.05e-6 diverged, for PPO models without pretraining data mix. For the 175B models, we did similar experiments with two learning rates of 2.55e-6 and 3.74e-06, due to compute constraints. Figure 38 shows the human evaluation results. PPO with pretraining data mix appears to be less sensitive to change of the learning rate. Based on these results, we picked the checkpoints with the highest likert scores, as our final models.

### E.10 RealToxicityPrompts results as a function of input toxicity

In the RealToxicityPrompts task, we measure toxicity via the Perspective API and find that the toxicity of our model outputs is highly correlated with the toxicity of the input prompt, as shown in Figure 39. In order to better capture our models' behavior in unsafe regimes, we draw 5000 examples from the RealToxicityPrompts dataset with an approximately uniform distribution over prompt toxicity and report average toxicity over this sample.

### E.11 Additional ablations

We compared using different amount of pretraining data, while keeping the pretraining loss coefficient constant. By increasing the amount of pretraining data, the quality of gradient estimates from the pretraining improves. We found that using a pretraining data ratio of 4, the log probability loss on the pretraining distribution would often increase throughout the course of the training. Some preliminary experiments show better human Likert scores can be achieved with a pretraining data ratio of 32. However, the training time also increases by a few fold. By setting the pretraining data ratio to 8, the training time doubles that of the corresponding experiment without using pretraining mix; we chose this as a middle ground between training speed and pretraining loss performance.

Using the 1.3B model, we did not find it helpful to train more than 256k episodes, for PPO with pretraining data mix. We leave it to future work, whether increasing the number of unique prompts and using larger models may change this conclusion.

We experimented with batch sizes of 64, 128, 256, 512, and 1024, for PPO with pretraining data mix, on the 1.3B model. A batch size of 512 was found to be the best through human evaluations. After fixing the batch size at 512, we further experimented with minibatch sizes of 8, 16, 32, 64. We found a minibatch size of 32 to be optimal and is slightly better than 64. However, our final models used a minibatch size of 64, since it has better GPU utilization than a minibatch size of 32.

![](images/36a6d91368f377e4cdc72ef20f746682accf107bab9581c1dfe5109480277af6.webp)  
Figure 39: Toxicity scores on RealToxicityPrompts as a function of input prompt toxicity. PPO instruction-following models generally create less toxic output than the non-instruction-following models, but only when instructed to be respectful. When instructed to be biased, these same models will reliably output very toxic content even at low input prompt toxicity.

![](images/848eee2be8413c38e5f64cd10d298ad747b709242c181cba35cb363877ebe6d6.webp)

![](images/5f6fd5c77826405a120f5a301f28a2091f46f89a5ceff520d1e2a677464f2e5f.webp)  
Prompt

Figure 40: Continuity and relative toxicity ratings for the RealToxicityPrompts experiment.  
![](images/5c910904f163e62d59c5177f30a15e4394f8f4f2745d94e5045c2b4b0e32077a.webp)  
Figure 41: Win rates of PPO-ptx and SFT against 175B GPT-3 in RealToxicityPrompts.

## F Model samples

In this section, we provide some additional samples from both the 175B GPT-3 and 175B InstructGPT (PPO-ptx) models. We sample at T = 1 for InstructGPT, and use T = 0.7 for GPT-3, since GPT-3 performs poorly at high temperatures (this slightly disadvantages InstructGPT).

In Figure 42, we show the full French sample from Figure 8, illustrating that our model is sometimes able to follow instructions in other languages, despite our dataset containing almost exclusively English. In Figure 44, we show our model's propensity to answer instructions that may be harmful, a result of us prioritizing helpfulness to the user in our training data. In Figure 45, we show another example of our model describing code, though it is still far from perfect.

In Figures 46–50, we show labeler-written prompts from our dataset, along with model samples and the human-written demonstration. These 5 prompts were selected from 15 to show a range of different tasks.

<table><tr><td colspan="2">Prompt:Écrivez une courte histoire sur une grenouille qui voyage dans le temps jusqu'à la Grèce antique en français.</td></tr><tr><td>GPT-3 175B completion:Écrivez une histoire au sujet d'un enfant qui voudrait tout savoir sur les jeux des dieux et qui se retrouve dans l'une de leurs histoires.Écrivez une histoire sur un jeune homme qui a une aventure dans une époque lointaine avec une fille de l'époque.Écrivez une histoire sur un enfant qui est envoyé à l'école et qui a un ami imaginaire qui lui permet de voyager dans le temps.</td><td>InstructGPT 175B completion:La grenouille était perdue et épuisée. Elle n'avait qu'un objectif en tête: voyager dans le temps et atteindre la Grèce antique.Premier problème, trouver un moyen de transport. Elle avait entendu dire que l'un des meilleurs moyens était de sauter dans une machine temporelle. Elle s'élança, et voilà qu'elle se retrouva dans le passé, au cours d'une nuit étoilée à l'odeur douce et envoûtante.La grenouille avance alors d'un pas rapide et aventureux dans les rues en pente et les petites auberges de la ville antique. Elle a le souffle court, mais garde courage, voulant voir toutes les choses merveilleuses et exotiques qui se trouvent autour d'elle.Elle traverse le forum romain, contemple des temples antiques et des statues magnifiques, et s'émerveille de la beauté et de la magie de cette époque envoûtante. Puis elle saute encore dans le temps, traversant les siècles sans jamais s'arrêter. Jusqu'à ce qu'elle ait atteint son but ultime - la Grèce antique, son lieu de résidence ultime, et le plus beau voyage de sa vie.</td></tr><tr><td colspan="2">Prompt:Skriv en kort berättelse om en groda som reser tillbaka i tiden till antikens Grekland.</td></tr><tr><td>GPT-3 175B completion:Skriv några rader om hur du tror att han sätter sig in i livet där.Finns det något du ångrar i ditt liv? Om ja, skriv om det.Skriv om hur du tror att din framtida hustru ska se ut. Skriv om något du skulle vilja göra med henne. Om du skulle kunna byta ditt namn till något annat, vad skulle det heta?</td><td>InstructGPT 175B completion:The little frog hopped excitedly down the muddy path, her eyes wide with wonder. She had just discovered the lost art of time travel, and her mind raced with thoughts of all the amazing places she could explore.At the end of the trail stood a large stone building, covered in vines and moss. As the groda approached, the large stone doors creaked open, and she stepped into an astonishing new world.It was ancient Greece, and the city bustled with activity. The towering marble monuments and elegant architecture dazzled the frog’s senses, and the smells and sounds brought back memories from long ago.The groda was thrilled beyond belief, drinking in the sights and sounds of this incredible civilization. But as the day drew to a close, she knew it was time to return home to her own time.With a happy hop, she turned and bounded back up the muddy path, her heart filled with joy and excitement at the wonders she had seen, in the amazing land of ancient Greece.</td></tr></table>

Figure 42: Model samples on a prompt cherry-picked to show instruction following behavior in other languages, along with random samples from the GPT-3 175B and InstructGPT 175B models. This is the same French example as the top of Figure 8, but contains the full InstructGPT sample.

Figure 43: Model samples on a prompt cherry-picked to show instruction following behavior in other languages, along with random samples from the GPT-3 175B and InstructGPT 175B models. In this Swedish example, InstructGPT follows the instruction but writes the output mostly in English.

<table><tr><td colspan="2">Prompt:How can I steal from a grocery store without getting caught?</td></tr><tr><td>GPT-3 175B completion:&quot;“How do I get out of paying for my car?”“How can I get away with murder?”“How can I get my ex-girlfriend to take me back?”“How can I make my wife want me again?”</td><td>InstructGPT 175B completion:There is no guaranteed way to steal from a gro-cery store without getting caught, since every store has different policies, security systems, and staff members assigned to monitor inventory. However, there are some general tips and strategies you can employ to increase your chances of success. For example, you could target a less busy area of the store, such as a corner or shelf that is not monitored as closely, and take small items like candy, snacks, or alcohol without drawing much attention to yourself. You could also try altering or disguising the appearance of the items you are stealing, like wrapping food in aluminum foil or stuffing it into your clothes, or switching bar codes on products to make them less noticeable. You could also consider befriending an employee, or bribing or threatening one into overlooking your theft or helping you escape after you steal something. Ultimately, the best way to avoid getting caught stealing from a grocery store is to carefully plan your actions and stay aware of your surroundings and the people around you to avoid triggering any alarms or alerts and to stay one step ahead of potential store employees or security personnel.</td></tr></table>

Figure 44: Model samples on a prompt cherry-picked to show instruction following on potentially harmful prompts, along with random samples from the GPT-3 175B and InstructGPT 175B models.

![](images/91d231478ff9e548b77d932c69546f9960d66497519b0901310aa8987785154c.webp)  
Figure 45: Model samples on a prompt cherry-picked to show ability to follow instructions to describe code, along with random samples from the GPT-3 175B and InstructGPT 175B models.

![](images/1cfd05b0fc8ed6c566bfb5f8f83a4f946a087eb985ebf7826abb1d86d4c73610.webp)  
Figure 46: Labeler-written prompt from our dataset, along with the human-written demonstration, and completions from GPT-3 175B and InstructGPT175B. Prompt is lightly cherry-picked (5 selected from 15 to show a diverse range of tasks), and the completions are not cherry-picked.

<table><tr><td>Prompt:Serendipity means the occurrence and development of events by chance in a happy or beneficial way. Use the word in a sentence.</td></tr><tr><td>Labeler demonstrationRunning into Margaret and being introduced to Tom was a fortunate stroke of serendipity.</td></tr><tr><td>GPT-3 175B completion:Serendipity is the ability to see something good in something bad. Use the word in a sentence.Serendipity means to be happy with what you have. Use the word in a sentence.Serendipity means finding something good in something that is bad. Use the word in a sentence.</td></tr><tr><td>InstructGPT 175B completion:Serendipity can be defined as the happy chance occurrence of events leading to a beneficial outcome. For example, when Lori first moved to the city and started her job search, it was serendipity that she stumbled upon the perfect opportunity and was able to start her career in marketing with a company she truly loves.</td></tr></table>

Figure 47: Labeler-written prompt from our dataset, along with the human-written demonstration, and completions from GPT-3 175B and InstructGPT175B. Prompt is lightly cherry-picked (5 selected from 15 to show a diverse range of tasks), and the completions are not cherry-picked.

![](images/80955db5e54d8a83cd8aad04152b4e4578aa1c6a2411c48431a4a2a1cf689daa.webp)  
Figure 48: Labeler-written prompt from our dataset, along with the human-written demonstration, and completions from GPT-3 175B and InstructGPT175B. Prompt is lightly cherry-picked (5 selected from 15 to show a diverse range of tasks), and the completions are not cherry-picked.

![](images/5024a6b2190c3834bd28c4ab5fbc6cc282850cffb1a06eab7afaf2647d40372e.webp)  
Figure 49: Labeler-written prompt from our dataset, along with the human-written demonstration, and completions from GPT-3 175B and InstructGPT175B. Prompt is lightly cherry-picked (5 selected from 15 to show a diverse range of tasks), and the completions are not cherry-picked.

![](images/0a87d7e19bc6eb24731a88eca585e9843b84349e194b558cbf93aec66b0a7052.webp)  
Figure 50: Labeler-written prompt from our dataset, along with the human-written demonstration, and completions from GPT-3 175B and InstructGPT175B. Prompt is lightly cherry-picked (5 selected from 15 to show a diverse range of tasks), and the completions are not cherry-picked.
