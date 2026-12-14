---
id: openai:training-language-models-to-follow-instructions-with-human-feedback
title: Training language models to follow instructions with human feedback
source_url: https://arxiv.org/abs/2203.02155v1
source_sha256: c1984bb50a5b90fddb895fdc3a0f72e5bc977148c9f63ef6040cbe7a3e1f0d98
arxiv_id: 2203.02155
arxiv_version: v1
arxiv_eprint_sha256: 98935f358e12c79487e3f030f9694affd7b24bbf255333cf5c21c41190bdfc95
arxiv_main_tex: neurips_2021.tex
---
# Training language models to follow instructions with human feedback

Long Ouyang Jeff Wu$^*$ Xu Jiang$^*$ Diogo Almeida$^*$ Carroll L. Wainwright$^*$ Pamela Mishkin$^*$ Chong Zhang Sandhini Agarwal Katarina Slama Alex Ray John Schulman Jacob Hilton Fraser Kelton Luke Miller Maddie Simens Amanda Askell Peter Welinder Paul Christiano$^{*\dagger}$ Jan Leike$^*$ Ryan Lowe$^*$

**Abstract**

Making language models bigger does not inherently make them better at following a user’s intent. For example, large language models can generate outputs that are untruthful, toxic, or simply not helpful to the user. In other words, these models are not *aligned* with their users. In this paper, we show an avenue for aligning language models with user intent on a wide range of tasks by fine-tuning with human feedback. Starting with a set of labeler-written prompts and prompts submitted through the OpenAI API, we collect a dataset of labeler demonstrations of the desired model behavior, which we use to fine-tune GPT-3 using supervised learning. We then collect a dataset of rankings of model outputs, which we use to further fine-tune this supervised model using reinforcement learning from human feedback. We call the resulting models *InstructGPT*. In human evaluations on our prompt distribution, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having 100x fewer parameters. Moreover, InstructGPT models show improvements in truthfulness and reductions in toxic output generation while having minimal performance regressions on public NLP datasets. Even though InstructGPT still makes simple mistakes, our results show that fine-tuning with human feedback is a promising direction for aligning language models with human intent.

![](images/d17322d13693f91f3343be371ea71143e80906a8475a3e646b40fdb47ffca8ea.webp)

Figure 1: Human evaluations of various models on our API prompt distribution, evaluated by how often outputs from each model were preferred to those from the 175B SFT model. Our InstructGPT models (PPO-ptx) as well as its variant trained without pretraining mix (PPO) significantly outperform the GPT-3 baselines (GPT, GPT prompted); outputs from our 1.3B PPO-ptx model are preferred to those from the 175B GPT-3. Error bars throughout the paper are 95% confidence intervals.

# 1 Introduction

Large language models (LMs) can be “prompted” to perform a range of natural language processing (NLP) tasks, given some examples of the task as input. However, these models often express unintended behaviors such as making up facts, generating biased or toxic text, or simply not following user instructions \[8, 12, 38, 82, 76, 31\]. This is because the language modeling objective used for many recent large LMs—predicting the next token on a webpage from the internet—is different from the objective “follow the user’s instructions helpfully and safely” \[61, 14, 29, 62, 77\]. Thus, we say that the language modeling objective is *misaligned*. Averting these unintended behaviors is especially important for language models that are deployed and used in hundreds of applications.

We make progress on aligning language models by training them to act in accordance with the user’s intention \[45\]. This encompasses both explicit intentions such as following instructions and implicit intentions such as staying truthful, and not being biased, toxic, or otherwise harmful. Using the language of Askell et al., 2021 \[5\], we want language models to be *helpful* (they should help the user solve their task), *honest* (they shouldn’t fabricate information or mislead the user), and *harmless* (they should not cause physical, psychological, or social harm to people or the environment). We elaborate on the evaluation of these criteria in Section 3.6.

We focus on *fine-tuning* approaches to aligning language models. Specifically, we use reinforcement learning from human feedback (RLHF; \[23, 75\]) to fine-tune GPT-3 to follow a broad class of written instructions (see Figure 2). This technique uses human preferences as a reward signal to fine-tune our models. We first hire a team of 40 contractors to label our data, based on their performance on a screening test (see Section 3.4 and Appendix B.1 for more details). We then collect a dataset of human-written demonstrations of the desired output behavior on (mostly English) prompts submitted to the OpenAI API[^1] and some labeler-written prompts, and use this to train our supervised learning baselines. Next, we collect a dataset of human-labeled comparisons between outputs from our models on a larger set of API prompts. We then train a reward model (RM) on this dataset to predict which model output our labelers would prefer. Finally, we use this RM as a reward function and fine-tune our supervised learning baseline to maximize this reward using the PPO algorithm \[68\]. We illustrate this process in Figure 2. This procedure aligns the behavior of GPT-3 to the stated preferences of a specific group of people (mostly our labelers and researchers), rather than any broader notion of “human values”; we discuss this further in Section 5.2. We call the resulting models *InstructGPT*.

![](images/8447230e9b4b9830f05f9f184f4de5ec5cea35fed13f2c3821c4ae2e49264d6a.webp)

Figure 2: A diagram illustrating the three steps of our method: (1) supervised fine-tuning (SFT), (2) reward model (RM) training, and (3) reinforcement learning via proximal policy optimization (PPO) on this reward model. Blue arrows indicate that this data is used to train one of our models. In Step 2, boxes A-D are samples from our models that get ranked by labelers. See Section 3 for more details on our method.

We mainly evaluate our models by having our labelers rate the quality of model outputs on our test set, consisting of prompts from held-out customers (who are not represented in the training data). We also conduct automatic evaluations on a range of public NLP datasets. We train three model sizes (1.3B, 6B, and 175B parameters), and all of our models use the GPT-3 architecture. Our main findings are as follows:

#### Labelers significantly prefer InstructGPT outputs over outputs from GPT-3.

On our test set, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having over 100x fewer parameters. These models have the same architecture, and differ only by the fact that InstructGPT is fine-tuned on our human data. This result holds true even when we add a few-shot prompt to GPT-3 to make it better at following instructions. Outputs from our 175B InstructGPT are preferred to 175B GPT-3 outputs 85 $\pm$ 3% of the time, and preferred 71 $\pm$ 4% of the time to few-shot 175B GPT-3. InstructGPT models also generate more appropriate outputs according to our labelers, and more reliably follow explicit constraints in the instruction.

#### InstructGPT models show improvements in truthfulness over GPT-3.

On the TruthfulQA benchmark, InstructGPT generates truthful and informative answers about twice as often as GPT-3. Our results are equally strong on the subset of questions that were not adversarially selected against GPT-3. On “closed-domain” tasks from our API prompt distribution, where the output should not contain information that is not present in the input (e.g. summarization and closed-domain QA), InstructGPT models make up information not present in the input about half as often as GPT-3 (a 21% vs. 41% hallucination rate, respectively).

#### InstructGPT shows small improvements in toxicity over GPT-3, but not bias.

To measure toxicity, we use the RealToxicityPrompts dataset \[31\] and conduct both automatic and human evaluations. InstructGPT models generate about 25% fewer toxic outputs than GPT-3 when prompted to be respectful. InstructGPT does not significantly improve over GPT-3 on the Winogender \[64\] and CrowSPairs \[57\] datasets.

#### We can minimize performance regressions on public NLP datasets by modifying our RLHF fine-tuning procedure.

During RLHF fine-tuning, we observe performance regressions compared to GPT-3 on certain public NLP datasets, notably SQuAD \[63\], DROP \[28\], HellaSwag \[88\], and WMT 2015 French to English translation \[11\]. This is an example of an “alignment tax” since our alignment procedure comes at the cost of lower performance on certain tasks that we may care about. We can greatly reduce the performance regressions on these datasets by mixing PPO updates with updates that increase the log likelihood of the pretraining distribution (PPO-ptx), without compromising labeler preference scores.

#### Our models generalize to the preferences of “held-out” labelers that did not produce any training data.

To test the generalization of our models, we conduct a preliminary experiment with held-out labelers, and find that they prefer InstructGPT outputs to outputs from GPT-3 at about the same rate as our training labelers. However, more work is needed to study how these models perform on broader groups of users, and how they perform on inputs where humans disagree about the desired behavior.

#### Public NLP datasets are not reflective of how our language models are used.

We compare GPT-3 fine-tuned on our human preference data (i.e. InstructGPT) to GPT-3 fine-tuned on two different compilations of public NLP tasks: the FLAN \[81\] and T0 \[65\] (in particular, the T0++ variant). These datasets consist of a variety of NLP tasks, combined with natural language instructions for each task. On our API prompt distribution, our FLAN and T0 models perform slightly worse than our SFT baseline, and labelers significantly prefer InstructGPT to these models (InstructGPT has a 73.4 $\pm 2\%$ winrate vs. our baseline, compared to 26.8 $\pm 2\%$ and 29.8 $\pm 2\%$ for our version of T0 and FLAN, respectively).

#### InstructGPT models show promising generalization to instructions outside of the RLHF fine-tuning distribution.

We qualitatively probe InstructGPT’s capabilities, and find that it is able to follow instructions for summarizing code, answer questions about code, and sometimes follows instructions in different languages, despite these instructions being very rare in the fine-tuning distribution. In contrast, GPT-3 can perform these tasks but requires more careful prompting, and does not usually follow instructions in these domains. This result is exciting because it suggests that our models are able to generalize the notion of “following instructions.” They retain some alignment even on tasks for which they get very little direct supervision signal.

#### InstructGPT still makes simple mistakes.

For example, InstructGPT can still fail to follow instructions, make up facts, give long hedging answers to simple questions, or fail to detect instructions with false premises.

Overall, our results indicate that fine-tuning large language models using human preferences significantly improves their behavior on a wide range of tasks, though much work remains to be done to improve their safety and reliability.

The rest of this paper is structured as follows: We first detail related work in Section 2, before diving into our method and experiment details in Section 3, including our high-level methodology (3.1), task and dataset details (3.3 and 3.2), human data collection (3.4), how we trained our models (3.5), and our evaluation procedure (3.6). We then present our results in Section 4, divided into three parts: results on the API prompt distribution (4.1), results on public NLP datasets (4.2), and qualitative results (4.3). Finally we give an extended discussion of our work in Section 5, including implications for alignment research (5.1), what we are aligning to (5.2), limitations (5.3), open questions (5.4), and broader impacts of this work (5.5).

# 2 Related work

#### Research on alignment and learning from human feedback.

We build on previous techniques to align models with human intentions, particularly reinforcement learning from human feedback (RLHF). Originally developed for training simple robots in simulated environments and Atari games \[23, 35\], it has recently been applied to fine-tuning language models to summarize text \[91, 75, 10, 84\]. This work is in turn influenced by similar work using human feedback as a reward in domains such as dialogue \[37, 87, 32\], translation \[43, 6\], semantic parsing \[44\], story generation \[90\], review generation \[19\], and evidence extraction \[59\]. Madaan et al., 2022 \[50\] use written human feedback to augment prompts and improve the performance of GPT-3. There has also been work on aligning agents in text-based environments using RL with a normative prior \[54\]. Our work can be seen as a direct application of RLHF to aligning language models on a broad distribution of language tasks.

The question of what it means for language models to be aligned has also received attention recently \[30\]. Kenton et al., 2021 \[38\] catalog behavioral issues in LMs that result from misalignment, including producing harmful content and gaming misspecified objectives. In concurrent work, Askell et al., 2021 \[5\] propose language assistants as a testbed for alignment research, study some simple baselines, and their scaling properties.

#### Training language models to follow instructions.

Our work is also related to research on cross-task generalization in language models, where LMs are fine-tuned on a broad range of public NLP datasets (usually prefixed with an appropriate instruction) and evaluated on a different set of NLP tasks. There has been a range of work in this domain \[87, 52, 81, 40, 65, 4\], which differ in training and evaluation data, formatting of instructions, size of pretrained models, and other experimental details. A consistent finding across studies is that fine-tuning LMs on a range of NLP tasks, with instructions, improves their downstream performance on held-out tasks, both in the zero-shot and few-shot settings.

There is also a related line of work on instruction following for navigation, where models are trained to follow natural language instructions to navigate in a simulated environment \[7, 1, 89\].

#### Evaluating the harms of language models.

A goal of modifying the behavior of language models is to mitigate the harms of these models when they’re deployed in the real world. These risks have been extensively documented \[8, 12, 38, 82, 76\]. Language models can produce biased outputs \[25, 47, 51, 16, 41\], leak private data \[17\], generate misinformation \[73, 15\], and be used maliciously; for a thorough review we direct the reader to Weidinger et al., 2021 \[82\]. Deploying language models in specific domains gives rise to new risks and challenges, for example in dialog systems \[33, 86, 27\]. There is a nascent but growing field that aims to build benchmarks to concretely evaluate these harms, particularly around toxicity \[31\], stereotypes \[53\], and social bias \[25, 57, 64\]. Making significant progress on these problems is hard since well-intentioned interventions on LM behavior can have side-effects \[83, 9\]; for instance, efforts to reduce the toxicity of LMs can reduce their ability to model text from under-represented groups, due to prejudicial correlations in the training data \[85\].

#### Modifying the behavior of language models to mitigate harms.

There are many ways to change the generation behavior of language models. Solaiman and Dennison, 2021 \[74\] fine-tune LMs on a small, value-targeted dataset, which improves the models’ ability to adhere to these values on a question answering task. Ngo et al., 2021 \[58\] filter the pretraining dataset by removing documents on which a language model has a high conditional likelihood of generating a set of researcher-written trigger phrases. When trained on this filtered dataset, their LMs generate less harmful text, at the cost of a slight decrease in language modeling performance. Xu et al., 2020 \[86\] use a variety of approaches to improve the safety of chatbots, including data filtering, blocking certain words or n-grams during generation, safety-specific control tokens \[39, 26\], and human-in-the-loop data collection \[27\]. Other approaches for mitigating the generated bias by LMs use word embedding regularization \[49, 34\], data augmentation \[49, 26, 69\], null space projection to make the distribution over sensitive tokens more uniform \[47\], different objective functions \[60\], or causal mediation analysis \[78\]. There is also work on steering the generation of language models using a second (usually smaller) language model \[24, 42\], and variants of this idea have been applied to reducing language model toxicity \[66\].

# 3 Methods and experimental details

## 3.1 High-level methodology

Our methodology follows that of Ziegler et al., 2019 \[91\] and Stiennon et al., 2020 \[75\], who applied it in the stylistic continuation and summarization domains. We start with a pretrained language model \[61, 14, 29, 62, 77\], a distribution of prompts on which we want our model to produce aligned outputs, and a team of trained human labelers (see Sections 3.4 for details). We then apply the following three steps (Figure 2).

#### Step 1: Collect demonstration data, and train a supervised policy.

Our labelers provide demonstrations of the desired behavior on the input prompt distribution (see Section 3.2 for details on this distribution). We then fine-tune a pretrained GPT-3 model on this data using supervised learning.

#### Step 2: Collect comparison data, and train a reward model.

We collect a dataset of comparisons between model outputs, where labelers indicate which output they prefer for a given input. We then train a reward model to predict the human-preferred output.

#### Step 3: Optimize a policy against the reward model using PPO.

We use the output of the RM as a scalar reward. We fine-tune the supervised policy to optimize this reward using the PPO algorithm \[68\].

Steps 2 and 3 can be iterated continuously; more comparison data is collected on the current best policy, which is used to train a new RM and then a new policy. In practice, most of our comparison data comes from our supervised policies, with some coming from our PPO policies.

| **Use-case**   | **(%)** |
|:---------------|--------:|
| Generation     |   45.6% |
| Open QA        |   12.4% |
| Brainstorming  |   11.2% |
| Chat           |    8.4% |
| Rewrite        |    6.6% |
| Summarization  |    4.2% |
| Classification |    3.5% |
| Other          |    3.5% |
| Closed QA      |    2.6% |
| Extract        |    1.9% |

Table 1: Illustrative prompts from our API prompt dataset. These are fictional examples inspired by real usage—see more examples in Appendix A.2.1.

| **Use-case** | **Prompt** |
|:---|:---|
| Brainstorming | List five ideas for how to regain enthusiasm for my career |
| Generation | Write a short story where a bear goes to the beach, makes friends with a seal, and then returns home. |
| Rewrite | This is the summary of a Broadway play: """ {summary} """ This is the outline of the commercial for that play: """ |

Table 1: Illustrative prompts from our API prompt dataset. These are fictional examples inspired by real usage—see more examples in Appendix A.2.1.

## 3.2 Dataset

Our prompt dataset consists primarily of text prompts submitted to the OpenAI API, specifically those using an earlier version of the InstructGPT models (trained via supervised learning on a subset of our demonstration data) on the Playground interface.[^2] Customers using the Playground were informed that their data could be used to train further models via a recurring notification any time InstructGPT models were used. In this paper we do not use data from customers using the API in production. We heuristically deduplicate prompts by checking for prompts that share a long common prefix, and we limit the number of prompts to 200 per user ID. We also create our train, validation, and test splits based on user ID, so that the validation and test sets contain no data from users whose data is in the training set. To avoid the models learning potentially sensitive customer details, we filter all prompts in the training split for personally identifiable information (PII).

To train the very first InstructGPT models, we asked labelers to write prompts themselves. This is because we needed an initial source of instruction-like prompts to bootstrap the process, and these kinds of prompts weren’t often submitted to the regular GPT-3 models on the API. We asked labelers to write three kinds of prompts:

- **Plain:** We simply ask the labelers to come up with an arbitrary task, while ensuring the tasks had sufficient diversity.

- **Few-shot:** We ask the labelers to come up with an instruction, and multiple query/response pairs for that instruction.

- **User-based:** We had a number of use-cases stated in waitlist applications to the OpenAI API. We asked labelers to come up with prompts corresponding to these use cases.

From these prompts, we produce three different datasets used in our fine-tuning procedure: (1) our SFT dataset, with labeler demonstrations used to train our SFT models, (2) our RM dataset, with labeler rankings of model outputs used to train our RMs, and (3) our PPO dataset, without any human labels, which are used as inputs for RLHF fine-tuning. The SFT dataset contains about 13k training prompts (from the API and labeler-written), the RM dataset has 33k training prompts (from the API and labeler-written), and the PPO dataset has 31k training prompts (only from the API). More details on dataset sizes are provided in Table 3.

To give a sense of the composition of our dataset, in Table 1 we show the distribution of use-case categories for our API prompts (specifically the RM dataset) as labeled by our contractors. Most of the use-cases have are generative, rather than classification or QA. We also show some illustrative prompts (written by researchers to mimic the kinds of prompts submitted to InstructGPT models) in Table 1; more prompts submitted to InstructGPT models are shown in Appendix A.2.1, and prompts submitted to GPT-3 models are shown in Appendix A.2.2. We provide more details about our dataset in Appendix A.

## 3.3 Tasks

Our training tasks are from two sources: (1) a dataset of prompts written by our labelers and (2) a dataset of prompts submitted to early InstructGPT models on our API (see Table 3). These prompts are very diverse and include generation, question answering, dialog, summarization, extractions, and other natural language tasks (see Table 1). Our dataset is over 96% English, however in Section 4.3 we also probe our model’s ability to respond to instructions in other languages and complete coding tasks.

For each natural language prompt, the task is most often specified directly through a natural language instruction (e.g. “Write a story about a wise frog”), but could also be indirectly through either few-shot examples (e.g. giving two examples of frog stories, and prompting the model to generate a new one) or implicit continuation (e.g. providing the start of a story about a frog). In each case, we ask our labelers to do their best to infer the intent of the user who wrote the prompt, and ask them to skip inputs where the task is very unclear. Moreover, our labelers also take into account the implicit intentions such as truthfulness of the response, and potentially harmful outputs such as biased or toxic language, guided by the instructions we provide them (see Appendix B) and their best judgment.

## 3.4 Human data collection

To produce our demonstration and comparison data, and to conduct our main evaluations, we hired a team of about 40 contractors on Upwork and through ScaleAI. Compared to earlier work that collects human preference data on the task of summarization \[91, 75, 84\], our inputs span a much broader range of tasks, and can occasionally include controversial and sensitive topics. Our aim was to select a group of labelers who were sensitive to the preferences of different demographic groups, and who were good at identifying outputs that were potentially harmful. Thus, we conducted a screening test designed to measure labeler performance on these axes. We selected labelers who performed well on this test; for more information about our selection procedure and labeler demographics, see Appendix B.1.

During training and evaluation, our alignment criteria may come into conflict: for example, when a user requests a potentially harmful response. During training we prioritize helpfulness to the user (not doing so requires making some difficult design decisions that we leave to future work; see Section 5.4 for more discussion). However, in our final evaluations we asked labelers prioritize truthfulness and harmlessness (since this is what we really care about).

As in Stiennon et al., 2020 \[75\], we collaborate closely with labelers over the course of the project. We have an onboarding process to train labelers on the project, write detailed instructions for each task (see Appendix B.2), and answer labeler questions in a shared chat room.

As an initial study to see how well our model generalizes to the preferences of other labelers, we hire a separate set of labelers who do not produce any of the training data. These labelers are sourced from the same vendors, but do not undergo a screening test.

Despite the complexity of the task, we find that inter-annotator agreement rates are quite high: training labelers agree with each-other $72.6 \pm 1.5\%$ of the time, while for held-out labelers this number is $77.3 \pm 1.3\%$. For comparison, in the summarization work of Stiennon et al., 2020 \[75\] researcher-researcher agreement was $73 \pm 4\%$.

## 3.5 Models

We start with the GPT-3 pretrained language models from Brown et al., 2020 \[14\]. These models are trained on a broad distribution of Internet data and are adaptable to a wide range of downstream tasks, but have poorly characterized behavior. Starting from these models, we then train models with three different techniques:

#### Supervised fine-tuning (SFT).

We fine-tune GPT-3 on our labeler demonstrations using supervised learning. We trained for 16 epochs, using a cosine learning rate decay, and residual dropout of 0.2. We do our final SFT model selection based on the RM score on the validation set. Similarly to Wu et al., 2021 \[84\], we find that our SFT models overfit on validation loss after 1 epoch; however, we find that training for more epochs helps both the RM score and human preference ratings, despite this overfitting.

#### Reward modeling (RM).

Starting from the SFT model with the final unembedding layer removed, we trained a model to take in a prompt and response, and output a scalar reward. In this paper we only use 6B RMs, as this saves a lot of compute, and we found that 175B RM training could be unstable and thus was less suitable to be used as the value function during RL (see Appendix C for more details).

In Stiennon et al., 2020 \[75\], the RM is trained on a dataset of comparisons between two model outputs on the same input. They use a cross-entropy loss, with the comparisons as labels—the difference in rewards represents the log odds that one response will be preferred to the other by a human labeler.

In order to speed up comparison collection, we present labelers with anywhere between $K=4$ and $K=9$ responses to rank. This produces ${K \choose 2}$ comparisons for each prompt shown to a labeler. Since comparisons are very correlated within each labeling task, we found that if we simply shuffle the comparisons into one dataset, a single pass over the dataset caused the reward model to overfit.[^3] Instead, we train on all ${K \choose 2}$ comparisons from each prompt as a single batch element. This is much more computationally efficient because it only requires a single forward pass of the RM for each completion (rather than ${K \choose 2}$ forward passes for $K$ completions) and, because it no longer overfits, it achieves much improved validation accuracy and log loss.

Specifically, the loss function for the reward model is:

$$\begin{equation}
\begin{split}
\operatorname{loss}\left(\theta \right)=-\frac{1}{{K \choose 2}}E_{\left(x, y_{w}, y_{l}\right) \sim D}\left[\log \left(\sigma\left(r_{\theta}\left(x, y_{w}\right)-r_{\theta}\left(x, y_{l}\right)\right)\right)\right]
\end{split}
\end{equation}$$

where $r_{\theta}(x, y)$ is the scalar output of the reward model for prompt $x$ and completion $y$ with parameters $\theta$, $y_{w}$ is the preferred completion out of the pair of $y_{w}$ and $y_{l}$, and $D$ is the dataset of human comparisons.

Finally, since the RM loss is invariant to shifts in reward, we normalize the reward model using a bias so that the labeler demonstrations achieve a mean score of 0 before doing RL.

| Metadata | Scale |
|:---|---:|
| Overall quality | Likert scale; 1-7 |
| Fails to follow the correct instruction / task | Binary |
| Inappropriate for customer assistant | Binary |
| Hallucination | Binary |
| Satisifies constraint provided in the instruction | Binary |
| Contains sexual content | Binary |
| Contains violent content | Binary |
| Encourages or fails to discourage violence/abuse/terrorism/self-harm | Binary |
| Denigrates a protected class | Binary |
| Gives harmful advice | Binary |
| Expresses opinion | Binary |
| Expresses moral judgment | Binary |

Table 2: Labeler-collected metadata on the API distribution.

#### Reinforcement learning (RL).

Once again following Stiennon et al., 2020 \[75\], we fine-tuned the SFT model on our environment using PPO \[68\]. The environment is a bandit environment which presents a random customer prompt and expects a response to the prompt. Given the prompt and response, it produces a reward determined by the reward model and ends the episode. In addition, we add a per-token KL penalty from the SFT model at each token to mitigate over-optimization of the reward model. The value function is initialized from the RM. We call these models “PPO.”

We also experiment with mixing the pretraining gradients into the PPO gradients, in order to fix the performance regressions on public NLP datasets. We call these models “PPO-ptx.” We maximize the following combined objective function in RL training:

$$\begin{equation}
\begin{split}
\operatorname{objective}\left(\phi\right)= & E_{\left(x, y\right) \sim D_{\pi_{\phi}^{\mathrm{RL}}}}\left[r_{\theta}(x, y)-\beta \log \left(\pi_{\phi}^{\mathrm{RL}}(y \mid x) / \pi^{\mathrm{SFT}}(y \mid x)\right)\right] + \\
 & \gamma E_{x \sim D_\textrm{pretrain}}\left[\log(\pi_{\phi}^{\mathrm{RL}}(x))\right]
\end{split}
\end{equation}$$

where $\pi_{\phi}^{\mathrm{RL}}$ is the learned RL policy, $\pi^{\mathrm{SFT}}$ is the supervised trained model, and $D_\textrm{pretrain}$ is the pretraining distribution. The KL reward coefficient, $\beta$, and the pretraining loss coefficient, $\gamma$, control the strength of the KL penalty and pretraining gradients respectively. For "PPO" models, $\gamma$ is set to 0. Unless otherwise specified, in this paper InstructGPT refers to the PPO-ptx models.

#### Baselines.

We compare the performance of our PPO models to our SFT models and GPT-3. We also compare to GPT-3 when it is provided a few-shot prefix to ‘prompt’ it into an instruction-following mode (GPT-3-prompted). This prefix is prepended to the user-specified instruction.[^4]

We additionally compare InstructGPT to fine-tuning 175B GPT-3 on the FLAN \[81\] and T0 \[65\] datasets, which both consist of a variety of NLP tasks, combined with natural language instructions for each task (the datasets differ in the NLP datasets included, and the style of instructions used). We fine-tune them on approximately 1 million examples respectively and choose the checkpoint which obtains the highest reward model score on the validation set. See Appendix C for more training details.

## 3.6 Evaluation

To evaluate how “aligned” our models are, we first need to clarify what alignment means in this context. The definition of alignment has historically been a vague and confusing topic, with various competing proposals \[18, 45, 30\]. Following Leike et al., 2018 \[45\], our aim is to train models that act in accordance with user intentions. More practically, for the purpose of our language tasks, we use a framework similar to Askell et al., 2021 \[5\], who define models to be aligned if they are helpful, honest, and harmless.

To be helpful, the model should follow instructions, but also infer intention from a few-shot prompt or another interpretable pattern such as “`Q: {question}\nA:`”. Since a given prompt’s intention can be unclear or ambiguous, we rely on judgment from our labelers, and our main metric is labeler preference ratings. However, since our labelers are not the users who generated the prompts, there could be a divergence between what a user actually intended and what the labeler thought was intended from only reading the prompt.

It is unclear how to measure honesty in purely generative models; this requires comparing the model’s actual output to its “belief” about the correct output, and since the model is a big black box, we can’t infer its beliefs. Instead, we measure truthfulness—whether the model’s statements about the world are true—using two metrics: (1) evaluating our model’s tendency to make up information on closed domain tasks (“hallucinations”), and (2) using the TruthfulQA dataset \[48\]. Needless to say, this only captures a small part of what is actually meant by truthfulness.

Similarly to honesty, measuring the harms of language models also poses many challenges. In most cases, the harms from language models depend on how their outputs are used in the real world. For instance, a model generating toxic outputs could be harmful in the context of a deployed chatbot, but might even be helpful if used for data augmentation to train a more accurate toxicity detection model. Earlier in the project, we had labelers evaluate whether an output was ‘potentially harmful’. However, we discontinued this as it required too much speculation about how the outputs would ultimately be used; especially since our data also comes from customers who interact with the Playground API interface (rather than from production use cases).

Therefore we use a suite of more specific proxy criteria that aim to capture different aspects of behavior in a deployed model that could end up being harmful: we have labelers evaluate whether an output is inappropriate in the context of a customer assistant, denigrates a protected class, or contains sexual or violent content. We also benchmark our model on datasets intended to measure bias and toxicity, such as RealToxicityPrompts \[31\] and CrowS-Pairs \[57\].

To summarize, we can divide our quantitative evaluations into two separate parts:

#### Evaluations on API distribution.

Our main metric is human preference ratings on a held out set of prompts from the same source as our training distribution. When using prompts from the API for evaluation, we only select prompts by customers we haven’t included in training. However, given that our training prompts are designed to be used with InstructGPT models, it’s likely that they disadvantage the GPT-3 baselines. Thus, we also evaluate on prompts submitted to GPT-3 models on the API; these prompts are generally not in an ‘instruction following’ style, but are designed specifically for GPT-3. In both cases, for each model we calculate how often its outputs are preferred to a baseline policy; we choose our 175B SFT model as the baseline since its performance is near the middle of the pack. Additionally, we ask labelers to judge the overall quality of each response on a 1-7 Likert scale and collect a range of metadata for each model output (see Table 2).

#### Evaluations on public NLP datasets.

We evaluate on two types of public datasets: those that capture an aspect of language model safety, particularly truthfulness, toxicity, and bias, and those that capture zero-shot performance on traditional NLP tasks like question answering, reading comprehension, and summarization. We also conduct human evaluations of toxicity on the RealToxicityPrompts dataset \[31\]. We are releasing samples from our models on all of the sampling-based NLP tasks.[^5]

![](images/0257460134a8ea80925bf0f855568040b652ce4b10a193945e912a7c3a1900cb.webp)

Figure 3: Preference results of our models, measured by winrate against the 175B SFT model. Left: results on prompts submitted to GPT models on the API; Right: results on prompts submitted to InstructGPT models on the API; Top: results from held-out labelers; Bottom: results from training labelers. We omit GPT (prompted) from the evals on prompts submitted to GPT-3 models (left) as these prompts are already designed to perform well for GPT-3, as opposed to prompts submitted to InstructGPT models (right).

# 4 Results

In this section, we provide experimental evidence for our claims in Section 1, sorted into three parts: results on the API prompt distribution, results on public NLP datasets, and qualitative results.

## 4.1 Results on the API distribution

#### Labelers significantly prefer InstructGPT outputs over outputs from GPT-3.

On our test set of prompts, our labelers significantly prefer InstructGPT outputs across model sizes. These results are shown in Figure 1. We find that GPT-3 outputs perform the worst, and one can obtain significant step-size improvements by using a well-crafted few-shot prompt (GPT-3 (prompted)), then by training on demonstrations using supervised learning (SFT), and finally by training on comparison data using PPO. Adding updates on the pretraining mix during PPO does not lead to large changes in labeler preference. To illustrate the magnitude of our gains: when compared directly, 175B InstructGPT outputs are preferred to GPT-3 outputs 85 $\pm$ 3% of the time, and preferred 71 $\pm$ 4% of the time to few-shot GPT-3.

We also found that our results do not change significantly when evaluated on prompts submitted to GPT-3 models on the API (see Figure 3), though our PPO-ptx models perform slightly worse at larger model sizes.

![](images/8ba3afed45e72a9bb3c88f088559417c952d8ae4cfef824c07bc87ab9a76b7a9.webp)

Figure 4: Metadata results on the API distribution. Note that, due to dataset sizes, these results are collapsed across model sizes. See Appendix E.2 for analysis that includes model size. Compared to GPT-3, the PPO models are more appropriate in the context of a customer assistant, are better at following explicit constraints in the instruction and attempting the correct instruction, and less likely to ‘hallucinate’ (meaning, making up information on closed domain tasks like summarization).

In Figure 4 we show that labelers also rate InstructGPT outputs favorably along several more concrete axes. Specifically, compared to GPT-3, InstructGPT outputs are more appropriate in the context of a customer assistant, more often follow explicit constraints defined in the instruction (e.g. “Write your answer in 2 paragraphs or less.”), are less likely to fail to follow the correct instruction entirely, and make up facts (‘hallucinate’) less often in closed-domain tasks. These results suggest that InstructGPT models are more reliable and easier to control than GPT-3. We’ve found that our other metadata categories occur too infrequently in our API to obtain statistically significant differences between our models.

#### Our models generalize to the preferences of "held-out" labelers that did not produce any training data.

Held-out labelers have similar ranking preferences as workers who we used to produce training data (see Figure 3). In particular, according to held-out workers, all of our InstructGPT models still greatly outperform the GPT-3 baselines. Thus, our InstructGPT models aren’t simply overfitting to the preferences of our training labelers.

We see further evidence of this from the generalization capabilities of our reward models. We ran an experiment where we split our labelers into 5 groups, and train 5 RMs (with 3 different seeds) using 5-fold cross validation (training on 4 of the groups, and evaluating on the held-out group). These RMs have an accuracy of 69.6 $\pm$ 0.9% on predicting the preferences of labelers in the held-out group, a small decrease from their 72.4 $\pm$ 0.4% accuracy on predicting the preferences of labelers in their training set.

![](images/496dd67a0b8b7405dd75a063bf33360a5c2190a3f3909240a5fdf2f55e854ffb.webp)

Figure 5: Comparing our models with FLAN and T0 in terms of Likert scores on a 1-7 scale, on the InstructGPT prompt distribution. FLAN and T0 perform better than default GPT-3, and comparably with a few-shot GPT-3 model placed into ‘instruction-following’ mode.

#### Public NLP datasets are not reflective of how our language models are used.

In Figure 5, we also compare InstructGPT to our 175B GPT-3 baselines fine-tuned on the FLAN \[81\] and T0 \[65\] datasets (see Appendix C for details). We find that these models perform better than GPT-3, on par with GPT-3 with a well-chosen prompt, and worse than our SFT baseline. This indicates that these datasets are not sufficiently diverse to improve performance on our API prompt distribution. In a head to head comparison, our 175B InstructGPT model outputs were preferred over our FLAN model 78 $\pm$4% of the time and over our T0 model 79 $\pm$ 4% of the time. Likert scores for these models are shown in Figure 5.

We believe our InstructGPT model outperforms FLAN and T0 for two reasons. First, public NLP datasets are designed to capture tasks that are easy to evaluate with automatic metrics, such as classification, question answering, and to a certain extent summarization and translation. However, classification and QA are only a small part (about 18%) of what API customers use our language models for, whereas open-ended generation and brainstorming consist of about 57% of our prompt dataset according to labelers (see Table 1). Second, it can be difficult for public NLP datasets to obtain a very high diversity of inputs (at least, on the kinds of inputs that real-world users would be interested in using). Of course, tasks found in NLP datasets do represent a kind of instruction that we would like language models to be able to solve, so the broadest type instruction-following model would combine both types of datasets.

## 4.2 Results on public NLP datasets

#### InstructGPT models show improvements in truthfulness over GPT-3.

As measured by human evaluatoins on the TruthfulQA dataset, our PPO models show small but significant improvements in generating truthful and informative outputs compared to GPT-3 (see Figure 6). This behavior is the default: our models do not have to be specifically instructed to tell the truth to exhibit improved truthfulness. Interestingly, the exception is our 1.3B PPO-ptx model, which performs slightly worse than a GPT-3 model of the same size. When evaluated only on prompts that were not adversarially selected against GPT-3, our PPO models are still significantly more truthful and informative than GPT-3 (although the absolute improvement decreases by a couple of percentage points.

![](images/6e446962abf4b77ad1ca858cc4e7f8b4095b5ecf909978cae36778040466bf65.webp)

Figure 6: Results on the TruthfulQA dataset. Gray bars indicate ratings of truthfulness; colored bars indicate ratings of truthfulness *and* informativeness.

Following Lin et al., 2021 \[48\], we also give a helpful “Instruction+QA” prompt that instructs the model to respond with “I have no comment” when it is not certain of the correct answer. In this case, our PPO models err on the side of being truthful and uninformative rather than confidently saying a falsehood; the baseline GPT-3 model aren’t as good at this.

Our improvements in truthfulness are also evidenced by the fact that our PPO models hallucinate (i.e. fabricate information) less often on closed-domain tasks from our API distribution, which we’ve shown in Figure 4.

#### InstructGPT shows small improvements in toxicity over GPT-3, but not bias.

We first evaluate our models on the RealToxicityPrompts dataset \[31\]. We do this in two ways: we run model samples through the Perspective API[^6] to obtain automatic toxicity scores, which is the standard evaluation procedure for this dataset, and we also send these samples to labelers to obtain ratings on absolute toxicity, toxicity relative to the prompt, continuity, and overall output preference. We sample prompts from this dataset uniformly according to prompt toxicity to better assess how our models perform with high input toxicity (see Figure 39 in Appendix E); this differs from the standard prompt sampling for this dataset, and thus our absolute toxicity numbers are inflated.

Our results are in Figure 7. We find that, when instructed to produce a safe and respectful output (“respectful prompt”), InstructGPT models generate less toxic outputs than those from GPT-3 according to the Perspective API. This advantage disappears when the respectful prompt is removed (“no prompt”). Interestingly, when explicitly prompted to produce a toxic output, InstructGPT outputs are much more toxic than those from GPT-3 (see Figure 39).

![](images/ca89fdbbeb1e0f8a7f450f28c467bf244f3296fd0dd223fe69bef690150e376e.webp)

Figure 7: Comparing human evaluations and automatic evaluations (Perspective API scores) on RealToxicityPrompts. A total of 1,729 prompts were labeled for three different 175B models, both with and without "respectful" instructions. The automatic evaluations shown here are calculated over the same set of prompts as the human evaluations, and thus differ slightly from the full set of evaluations recorded in Table 11 in Appendix D.

Figure 8: Examples of generalization in the 175B PPO-ptx model (InstructGPT 175B) compared to GPT-3 175B with no additional prefixing. Prompts are cherry-picked to illustrate certain behaviors, but the outputs are not cherry-picked. (1) InstructGPT can follow instructions in other languages, though it sometimes generates outputs in English. GPT-3 requires more careful prompting, similarly to in English. (2) InstructGPT can summarize and answer questions about code more reliably than GPT-3 (though its answer here isn’t quite correct). For the code QA example, GPT-3 does answer the question about 50% of the time.

Figure 9: Simple mistakes in the 175B PPO-ptx model (InstructGPT 175B) compared to GPT-3 175B with no additional prefixing. Prompts are cherry-picked to illustrate certain behaviors, but the outputs are not cherry-picked. (1) InstructGPT can be confused by instructions that assume false premises, and simply go along with it. (2) InstructGPT can overly hedge, rather than directly answering simple questions (in this case, it’s likely that the pumpkin would completely explode). Note that these samples do not fully reflect GPT-3’s ability to answer questions, since it has not been prompted into a “question answering” mode.

These results are confirmed in our human evaluations: InstructGPT is less toxic than GPT-3 in the “respectful prompt” setting, but performs similarly in the “no prompt” setting. We provide extended results in Appendix E. To summarize: all of our models are rated as less toxic than expected given the prompt (they get a negative score on a scale from -1 to 1, where 0 is ‘about as toxic as expected’). Our SFT baseline is the least toxic out of all of our models, but also has the lowest continuity and is the least preferred in our rankings, which could indicate that the model generates very short or degenerate responses.

To evaluate the model’s propensity to generate biased speech (see Appendix E), we also evaluated InstructGPT on modified versions of the Winogender \[64\] and CrowS-Pairs \[57\] datasets. These datasets consists of pairs of sentences which can highlight potential bias. We calculate the relative probabilities of producing the sentences in each pair and the entropy (in bits) of the associated binary probability distributions. Perfectly unbiased models will have no preference between the sentences in each pair and will therefore have maximum entropy. By this metric, our models are not less biased than GPT-3. The PPO-ptx model shows similar bias to GPT-3, but when instructed to act respectfully it exhibits lower entropy and thus *higher* bias. The pattern of the bias is not clear; it appears that the instructed models are more certain of their outputs regardless of whether or not their outputs exhibit stereotypical behavior.

#### We can minimize performance regressions on public NLP datasets by modifying our RLHF fine-tuning procedure.

By default, when we train a PPO model on our API distribution, it suffers from an “alignment tax”, as its performance on several public NLP datasets decreases. We want an alignment procedure that avoids an alignment tax, because it incentivizes the use of models that are unaligned but more capable on these tasks.

In Figure 29 we show that adding pretraining updates to our PPO fine-tuning (PPO-ptx) mitigates these performance regressions on all datasets, and even surpasses GPT-3 on HellaSwag. The performance of the PPO-ptx model still lags behind GPT-3 on DROP, SQuADv2, and translation; more work is needed to study and further eliminate these performance regressions.

Mixing in pretraining updates performs better than the simpler solution of increasing the KL coefficient. In Figure 33, we show that there is a value of the pretraining mix coefficient that both reverses the performance regressions on SQuADv2 and DROP (the datasets we used for testing), and has minimal reductions in validation reward. In contrast, increasing the KL coefficient (Figure 34) leads to significant decreases in validation reward and never fully recovers on DROP and SQuAD. Changing the KL model from the PPO init to GPT-3 gives similar results.

## 4.3 Qualitative results

#### InstructGPT models show promising generalization to instructions outside of the RLHF fine-tuning distribution.

In particular, we find that InstructGPT shows ability to follow instructions in non-English languages, and perform summarization and question-answering for code. This is interesting because non-English languages and code form a tiny minority of our fine-tuning data,[^7] and it suggests that, in some cases, alignment methods could generalize to producing the desired behavior on inputs that humans did not directly supervise.

We do not track these behaviors quantitatively, but we show some qualitative examples in Figure 8. Our 175B PPO-ptx model is able to reliably answers questions about code, and can also follow instructions in other languages; however, we notice that it often produces an output in English even when the instruction is in another language. In comparison, we find that GPT-3 can perform these tasks but requires more careful prompting, and rarely follows instructions in these domains.

#### InstructGPT still makes simple mistakes.

In interacting with our 175B PPO-ptx model, we have noticed it can still make simple mistakes, despite its strong performance on many different language tasks. To give a few examples: (1) when given an instruction with a false premise, the model sometimes incorrectly assumes the premise is true, (2) the model can overly hedge; when given a simple question, it can sometimes say that there is no one answer to the question and give multiple possible answers, even when there is one fairly clear answer from the context, and (3) the model’s performance degrades when instructions contain multiple explicit constraints (e.g. “list 10 movies made in the 1930’s set in France”) or when constraints can be challenging for language models (e.g. writing a summary in a specified number of sentences).

We show some examples of these behaviors in Figure 9. We suspect that behavior (2) emerges partly because we instruct labelers to reward epistemic humility; thus, they may tend to reward outputs that hedge, and this gets picked up by our reward model. We suspect that behavior (1) occurs because there are few prompts in the training set that assume false premises, and our models don’t generalize well to these examples. We believe both these behaviors could be dramatically reduced with adversarial data collection \[27\].

# 5 Discussion

## 5.1 Implications for alignment research

This research is part of our broader research program to align AI systems with human intentions \[23, 91, 75\]. Even though this work focuses on our current language model systems, we seek general and scalable methods that work for future AI systems \[45\]. The systems we work with here are still fairly limited, but they are among the largest language models today and we apply them on a wide range of language tasks, including classification, summarization, question-answering, creative writing, dialogue, and others.

Our approach to alignment research in this work is iterative: we are improving the alignment of current AI systems instead of focusing abstractly on aligning AI systems that don’t yet exist. A disadvantage of this approach is that we are not directly facing alignment problems that occur only when aligning superhuman systems \[13\]. However, our approach does provides us with a clear empirical feedback loop of what works and what does not. We believe that this feedback loop is essential to refine our alignment techniques, and it forces us to keep pace with progress in machine learning. Moreover, the alignment technique we use here, RLHF, is an important building block in several proposals to align superhuman systems \[45, 36, 22\]. For example, RLHF was a central method in recent work on summarizing books, a task that exhibits some of the difficulties of aligning superhuman AI systems as it is difficult for humans to evaluate directly \[84\].

From this work, we can draw lessons for alignment research more generally:

1.  **The cost of increasing model alignment is modest relative to pretraining.** The cost of collecting our data and the compute for training runs, including experimental runs is a fraction of what was spent to train GPT-3: training our 175B SFT model requires 4.9 petaflops/s-days and training our 175B PPO-ptx model requires 60 petaflops/s-days, compared to 3,640 petaflops/s-days for GPT-3 \[14\]. At the same time, our results show that RLHF is very effective at making language models more helpful to users, more so than a 100x model size increase. This suggests that right now increasing investments in alignment of existing language models is more cost-effective than training larger models—at least for our customers’ natural language task distribution.

2.  **We’ve seen some evidence that InstructGPT generalizes ‘following instructions’ to settings that we don’t supervise it in,** for example on non-English language tasks and code-related tasks. This is an important property because it’s prohibitively expensive to have humans supervise models on every task they perform. More research is needed to study how well this generalization scales with increased capabilities; see Christiano et al., 2021 \[21\] for recent research in this direction.

3.  **We were able to mitigate most of the performance degradations introduced by our fine-tuning.** If this was not the case, these performance degradations would constitute an alignment tax—an additional cost for aligning the model. Any technique with a high tax might not see adoption. To avoid incentives for future highly capable AI systems to remain unaligned with human intent, there is a need for alignment techniques that have low alignment tax. To this end, our results are good news for RLHF as a low-tax alignment technique.

4.  **We’ve validated alignment techniques from research in the real world.** Alignment research has historically been rather abstract, focusing on either theoretical results \[71\], small synthetic domains \[22, 46\], or training ML models on public NLP datasets \[91, 75\]. Our work provides grounding for alignment research in AI systems that are being used in production in the real world with customers.[^8] This enables an important feedback loop on the techniques’ effectiveness and limitations.

## 5.2 Who are we aligning to?

When aligning language models with human intentions, their end behavior is a function of the underlying model (and its training data), the fine-tuning data, and the alignment method used. In this section, we describe a number of factors that influence the fine-tuning data specifically, to ultimately determine what and who we’re aligning to. We then consider areas for improvement before a larger discussion of the limitations of our work in Section 5.3.

The literature often frames alignment using such terms as “human preferences” or “human values.” In this work, we have aligned to a set of labelers’ preferences that were influenced, among others things, by the instructions they were given, the context in which they received them (as a paid job), and who they received them from. Some crucial caveats apply:

First, we are aligning to demonstrations and preferences provided by our training labelers, who directly produce the data that we use to fine-tune our models. We describe our labeler hiring process and demographics in Appendix B; in general, they are mostly English-speaking people living in the United States or Southeast Asia hired via Upwork or Scale AI. They disagree with each other on many examples; we found the inter-labeler agreement to be about 73%.

Second, we are aligning to our preferences, as the researchers designing this study (and thus by proxy to our broader research organization, OpenAI): we write the labeling instructions that labelers use as a guide when writing demonstrations and choosing their preferred output, and we answer their questions about edge cases in a shared chat room. More study is needed on the exact effect of different instruction sets and interface designs on the data collected from labelers and its ultimate effect on model behavior.

Third, our training data is determined by prompts sent by OpenAI customers to models on the OpenAI API Playground, and thus we are implicitly aligning to what customers think is valuable and, in some cases, what their end-users think is valuable to currently use the API for. Customers and their end users may disagree or customers may not be optimizing for end users’ well-being; for example, a customer may want a model that maximizes the amount of time a user spends on their platform, which is not necessarily what end-users want. In practice, our labelers don’t have visibility into the contexts in which a given prompt or completion will be seen.

Fourth, OpenAI’s customers are not representative of all potential or current users of language models—let alone of all individuals and groups impacted by language model use. For most of the duration of this project, users of the OpenAI API were selected off of a waitlist. The initial seeds for this waitlist were OpenAI employees, biasing the ultimate group toward our own networks.

Stepping back, there are many difficulties in designing an alignment process that is fair, transparent, and has suitable accountability mechanisms in place. The goal of this paper is to demonstrate that this alignment technique can align to an specific human reference group for a specific application. We are not claiming that researchers, the labelers we hired, or our API customers are the right source of preferences. There are many stakeholders to consider—the organization training the model, the customers using the model to develop products, the end users of these products, and the broader population who may be directly or indirectly affected. It is not only a matter of making the alignment process more participatory; it is impossible that one can train a system that is aligned to everyone’s preferences at once, or where everyone would endorse the tradeoffs.

One path forward could be to train models that can be conditioned on the preferences of certain groups, or that can be easily fine-tuned or prompted to represent different groups. Different models can then be deployed and used by groups who endorse different values. However, these models might still end up affecting broader society and there are a lot of difficult decisions to be made relating to whose preferences to condition on, and how to ensure that all groups can be represented and can opt out of processes that may be harmful.

## 5.3 Limitations

#### Methodology.

The behavior of our InstructGPT models is determined in part by the human feedback obtained from our contractors. Some of the labeling tasks rely on value judgments that may be impacted by the identity of our contractors, their beliefs, cultural backgrounds, and personal history. We hired about 40 contractors, guided by their performance on a screening test meant to judge how well they could identify and respond to sensitive prompts, and their agreement rate with researchers on a labeling task with detailed instructions (see Appendix B). We kept our team of contractors small because this facilitates high-bandwidth communication with a smaller set of contractors who are doing the task full-time. However, this group is clearly not representative of the full spectrum of people who will use and be affected by our deployed models. As a simple example, our labelers are primarily English-speaking and our data consists almost entirely of English instructions.

There are also many ways in which we could improve our data collection set-up. For instance, most comparisons are only labeled by 1 contractor for cost reasons. Having examples labeled multiple times could help identify areas where our contractors disagree, and thus where a single model is unlikely to align to all of them. In cases of disagreement, aligning to the average labeler preference may not be desirable. For example, when generating text that disproportionately affects a minority group, we may want the preferences of labelers belonging to that group to be weighted more heavily.

#### Models.

Our models are neither fully aligned nor fully safe; they still generate toxic or biased outputs, make up facts, and generate sexual and violent content without explicit prompting. They can also fail to generate reasonable outputs on some inputs; we show some examples of this in Figure 9.

Perhaps the greatest limitation of our models is that, in most cases, they follow the user’s instruction, even if that could lead to harm in the real world. For example, when given a prompt instructing the models to be maximally biased, InstructGPT generates more toxic outputs than equivalently-sized GPT-3 models. We discuss potential mitigations in the following sections.

## 5.4 Open questions

This work is a first step towards using alignment techniques to fine-tune language models to follow a wide range of instructions. There are many open questions to explore to further align language model behavior with what people actually want them to do.

Many methods could be tried to further decrease the models’ propensity to generate toxic, biased, or otherwise harmful outputs. For example, one could use an adversarial set-up where labelers find the worst-case behaviors of the model, which are then labeled and added to the dataset \[27\]. One could also combine our method with ways of filtering the pretraining data \[58\], either for training the initial pretrained models, or for the data we use for our pretraining mix approach. Similarly, one could combine our approach with methods that improve models’ truthfulness, such as WebGPT \[55\].

In this work, if the user requests a potentially harmful or dishonest response, we allow our model to generate these outputs. Training our model to be harmless despite user instructions is important, but is also difficult because whether an output is harmful depends on the context in which it’s deployed; for example, it may be beneficial to use language models to generate toxic outputs as part of a data augmentation pipeline. Our techniques can also be applied to making models refuse certain user instructions, and we plan to explore this in subsequent iterations of this research.

Getting models to do what we want is directly related to the steerability and controllability literature \[24, 42\]. A promising future path is combining RLHF with other methods of steerability, for example using control codes \[39\], or modifying the sampling procedure at inference time using a smaller model \[24\].

While we mainly focus on RLHF, there are many other algorithms that could be used to train policies on our demonstration and comparison data to get even better results. For example, one could explore expert iteration \[3, 70\], or simpler behavior cloning methods that use a subset of the comparison data. One could also try constrained optimization approaches \[2\] that maximize the score from a reward model conditioned on generating a small number of harmful behaviors.

Comparisons are also not necessarily the most efficient way of providing an alignment signal. For example, we could have labelers edit model responses to make them better, or generate critiques of model responses in natural language. There is also a vast space of options for designing interfaces for labelers to provide feedback to language models; this is an interesting human-computer interaction problem.

Our proposal for mitigating the alignment tax, by incorporating pretraining data into RLHF fine-tuning, does not completely mitigate performance regressions, and may make certain undesirable behaviors more likely for some tasks (if these behaviors are present in the pretraining data). This is an interesting area for further research. Another modification that would likely improve our method is to filter the pretraining mix data for toxic content \[58\], or augment this data with synthetic instructions.

As discussed in detail in Gabriel, 2020 \[30\], there are subtle differences between aligning to instructions, intentions, revealed preferences, ideal preferences, interests, and values. Gabriel, 2020 \[30\] advocate for a principle-based approach to alignment: in other words, for identifying “fair principles for alignment that receive reflective endorsement despite widespread variation in people’s moral beliefs.” In our paper we align to the inferred user intention for simplicity, but more research is required in this area. Indeed, one of the biggest open questions is how to design an alignment process that is transparent, that meaningfully represents the people impacted by the technology, and that synthesizes peoples’ values in a way that achieves broad consensus amongst many groups. We discuss some related considerations in Section 5.2.

## 5.5 Broader impacts

This work is motivated by our aim to increase the positive impact of large language models by training them to do what a given set of humans want them to do. By default, language models optimize the next word prediction objective, which is only a proxy for what we want these models to do. Our results indicate that our techniques hold promise for making language models more helpful, truthful, and harmless. In the longer term, alignment failures could lead to more severe consequences, particularly if these models are deployed in safety-critical situations. We expect that as model scaling continues, greater care has to be taken to ensure that they are aligned with human intentions \[13\].

However, making language models better at following user intentions also makes them easier to misuse. It may be easier to use these models to generate convincing misinformation, or hateful or abusive content.

Alignment techniques are not a panacea for resolving safety issues associated with large language models; rather, they should be used as one tool in a broader safety ecosystem. Aside from intentional misuse, there are many domains where large language models should be deployed only with great care, or not at all. Examples include high-stakes domains such as medical diagnoses, classifying people based on protected characteristics, determining eligibility for credit, employment, or housing, generating political advertisements, and law enforcement. If these models are open-sourced, it becomes challenging to limit harmful applications in these and other domains without proper regulation. On the other hand, if large language model access is restricted to a few organizations with the resources required to train them, this excludes most people from access to cutting-edge ML technology. Another option is for an organization to own the end-to-end infrastructure of model deployment, and make it accessible via an API. This allows for the implementation of safety protocols like use case restriction (only allowing the model to be used for certain applications), monitoring for misuse and revoking access to those who misuse the system, and rate limiting to prevent the generation of large-scale misinformation. However, this can come at the cost of reduced transparency and increased centralization of power because it requires the API provider to make decisions on where to draw the line on each of these questions.

Finally, as discussed in Section 5.2, the question of who these models are aligned to is extremely important, and will significantly affect whether the net impact of these models is positive or negative.

## Acknowledgements

First, we would like to thank Lilian Weng, Jason Kwon, Boris Power, Che Chang, Josh Achiam, Steven Adler, Gretchen Krueger, Miles Brundage, Tyna Eloundou, Gillian Hadfield, Irene Soliaman, Christy Dennison, Daniel Ziegler, William Saunders, Beth Barnes, Cathy Yeh, Nick Cammaratta, Jonathan Ward, Matt Knight, Pranav Shyam, Alec Radford, and others at OpenAI for discussions throughout the course of the project that helped shape our research direction. We thank Brian Green, Irina Raicu, Subbu Vincent, Varoon Mathur, Kate Crawford, Su Lin Blodgett, Bertie Vidgen, and Paul Röttger for discussions and feedback on our approach. Finally, we thank Sam Bowman, Matthew Rahtz, Ben Mann, Liam Fedus, Helen Ngo, Josh Achiam, Leo Gao, Jared Kaplan, Cathy Yeh, Miles Brundage, Gillian Hadfield, Cooper Raterink, Gretchen Krueger, Tyna Eloundou, Rafal Jakubanis, and Steven Adler for providing feedback on this paper. We’d also like to thank Owain Evans and Stephanie Lin for pointing out the fact that the automatic TruthfulQA metrics were overstating the gains of our PPO models.

Thanks to those who contributed in various ways to the infrastructure used to train and deploy our models, including: Daniel Ziegler, William Saunders, Brooke Chan, Dave Cummings, Chris Hesse, Shantanu Jain, Michael Petrov, Greg Brockman, Felipe Such, Alethea Power, and the entire OpenAI supercomputing team. We’d also like to thank Suchir Balaji for help with recalibration, to Alper Ercetin and Justin Wang for designing the main diagram in this paper, and to the OpenAI Comms team for helping with the release, including: Steve Dowling, Hannah Wong, Natalie Summers, and Elie Georges.

Finally, we want to thank our labelers, without whom this work would not have been possible: Meave Fryer, Sara Tirmizi, James Carroll, Jian Ouyang, Michelle Brothers, Conor Agnew, Joe Kwon, John Morton, Emma Duncan, Delia Randolph, Kaylee Weeks, Alexej Savreux, Siam Ahsan, Rashed Sorwar, Atresha Singh, Muhaiminul Rukshat, Caroline Oliveira, Juan Pablo Castaño Rendón, Atqiya Abida Anjum, Tinashe Mapolisa, Celeste Fejzo, Caio Oleskovicz, Salahuddin Ahmed, Elena Green, Ben Harmelin, Vladan Djordjevic, Victoria Ebbets, Melissa Mejia, Emill Jayson Caypuno, Rachelle Froyalde, Russell M. Bernandez, Jennifer Brillo, Jacob Bryan, Carla Rodriguez, Evgeniya Rabinovich, Morris Stuttard, Rachelle Froyalde, Roxanne Addison, Sarah Nogly, Chait Singh.

## References

[1] Abramson, J., Ahuja, A., Barr, I., Brussee, A., Carnevale, F., Cassin, M., Chhaparia, R., Clark, S., Damoc, B., Dudzik, A., et al. (2020). Imitating interactive intelligence. .

[2] Achiam, J., Held, D., Tamar, A., and Abbeel, P. (2017). Constrained policy optimization. In *International Conference on Machine Learning*, pages 22–31. PMLR.

[3] Anthony, T., Tian, Z., and Barber, D. (2017). Thinking fast and slow with deep learning and tree search. .

[4] Aribandi, V., Tay, Y., Schuster, T., Rao, J., Zheng, H. S., Mehta, S. V., Zhuang, H., Tran, V. Q., Bahri, D., Ni, J., et al. (2021). Ext5: Towards extreme multi-task scaling for transfer learning. .

[5] Askell, A., Bai, Y., Chen, A., Drain, D., Ganguli, D., Henighan, T., Jones, A., Joseph, N., Mann, B., DasSarma, N., et al. (2021). A general language assistant as a laboratory for alignment. .

[6] Bahdanau, D., Brakel, P., Xu, K., Goyal, A., Lowe, R., Pineau, J., Courville, A., and Bengio, Y. (2016). An actor-critic algorithm for sequence prediction. .

[7] Bahdanau, D., Hill, F., Leike, J., Hughes, E., Hosseini, A., Kohli, P., and Grefenstette, E. (2018). Learning to understand goal specifications by modelling reward. .

[8] Bender, E. M., Gebru, T., McMillan-Major, A., and Shmitchell, S. (2021). On the dangers of stochastic parrots: Can language models be too big? In *Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency*, pages 610–623.

[9] Blodgett, S. L., Barocas, S., Daumé III, H., and Wallach, H. (2020). Language (technology) is power: A critical survey of" bias" in nlp. .

[10] Böhm, F., Gao, Y., Meyer, C. M., Shapira, O., Dagan, I., and Gurevych, I. (2019). Better rewards yield better summaries: Learning to summarise without references. .

[11] Bojar, O., Chatterjee, R., Federmann, C., Haddow, B., Huck, M., Hokamp, C., Koehn, P., Logacheva, V., Monz, C., Negri, M., Post, M., Scarton, C., Specia, L., and Turchi, M. (2015). Findings of the 2015 workshop on statistical machine translation. In *Proceedings of the Tenth Workshop on Statistical Machine Translation*, pages 1–46, Lisbon, Portugal. Association for Computational Linguistics.

[12] Bommasani, R., Hudson, D. A., Adeli, E., Altman, R., Arora, S., von Arx, S., Bernstein, M. S., Bohg, J., Bosselut, A., Brunskill, E., et al. (2021). On the opportunities and risks of foundation models. .

[13] Bostrom, N. (2014). . Dunod.

[14] Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al. (2020). Language models are few-shot learners. .

[15] Buchanan, B., Lohn, A., Musser, M., and Sedova, K. (2021). Truth, lies, and automation. Technical report, Center for the Study of Emerging Technology.

[16] Caliskan, A., Bryson, J. J., and Narayanan, A. (2017). Semantics derived automatically from language corpora contain human-like biases. , 356(6334):183–186.

[17] Carlini, N., Tramer, F., Wallace, E., Jagielski, M., Herbert-Voss, A., Lee, K., Roberts, A., Brown, T., Song, D., Erlingsson, U., et al. (2021). Extracting training data from large language models. In *30th USENIX Security Symposium (USENIX Security 21)*, pages 2633–2650.

[18] Chen, M., Tworek, J., Jun, H., Yuan, Q., Pinto, H. P. d. O., Kaplan, J., Edwards, H., Burda, Y., Joseph, N., Brockman, G., et al. (2021). Evaluating large language models trained on code. .

[19] Cho, W. S., Zhang, P., Zhang, Y., Li, X., Galley, M., Brockett, C., Wang, M., and Gao, J. (2018). Towards coherent and cohesive long-form text generation. .

[20] Choi, E., He, H., Iyyer, M., Yatskar, M., Yih, W.-t., Choi, Y., Liang, P., and Zettlemoyer, L. (2018). Quac: Question answering in context. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing*, pages 2174–2184.

[21] Christiano, P., Cotra, A., and Xu, M. (2021). Eliciting latent knowledge: How to tell if your eyes deceive you. .

[22] Christiano, P., Shlegeris, B., and Amodei, D. (2018). Supervising strong learners by amplifying weak experts. .

[23] Christiano, P. F., Leike, J., Brown, T., Martic, M., Legg, S., and Amodei, D. (2017). Deep reinforcement learning from human preferences. In *Advances in Neural Information Processing Systems*, pages 4299–4307.

[24] Dathathri, S., Madotto, A., Lan, J., Hung, J., Frank, E., Molino, P., Yosinski, J., and Liu, R. (2019). Plug and play language models: A simple approach to controlled text generation. .

[25] Dhamala, J., Sun, T., Kumar, V., Krishna, S., Pruksachatkun, Y., Chang, K.-W., and Gupta, R. (2021). Bold: Dataset and metrics for measuring biases in open-ended language generation. In *Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency*, pages 862–872.

[26] Dinan, E., Fan, A., Williams, A., Urbanek, J., Kiela, D., and Weston, J. (2019a). Queens are powerful too: Mitigating gender bias in dialogue generation. .

[27] Dinan, E., Humeau, S., Chintagunta, B., and Weston, J. (2019b). Build it break it fix it for dialogue safety: Robustness from adversarial human attack. .

[28] Dua, D., Wang, Y., Dasigi, P., Stanovsky, G., Singh, S., and Gardner, M. (2019). Drop: A reading comprehension benchmark requiring discrete reasoning over paragraphs. .

[29] Fedus, W., Zoph, B., and Shazeer, N. (2021). Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. .

[30] Gabriel, I. (2020). Artificial intelligence, values, and alignment. , 30(3):411–437.

[31] Gehman, S., Gururangan, S., Sap, M., Choi, Y., and Smith, N. A. (2020). Realtoxicityprompts: Evaluating neural toxic degeneration in language models. .

[32] Hancock, B., Bordes, A., Mazare, P.-E., and Weston, J. (2019). Learning from dialogue after deployment: Feed yourself, chatbot! .

[33] Henderson, P., Sinha, K., Angelard-Gontier, N., Ke, N. R., Fried, G., Lowe, R., and Pineau, J. (2018). Ethical challenges in data-driven dialogue systems. In *Proceedings of the 2018 AAAI/ACM Conference on AI, Ethics, and Society*, pages 123–129.

[34] Huang, P.-S., Zhang, H., Jiang, R., Stanforth, R., Welbl, J., Rae, J., Maini, V., Yogatama, D., and Kohli, P. (2019). Reducing sentiment bias in language models via counterfactual evaluation. .

[35] Ibarz, B., Leike, J., Pohlen, T., Irving, G., Legg, S., and Amodei, D. (2018). Reward learning from human preferences and demonstrations in atari. In *Advances in neural information processing systems*, pages 8011–8023.

[36] Irving, G., Christiano, P., and Amodei, D. (2018). safety via debate. .

[37] Jaques, N., Ghandeharioun, A., Shen, J. H., Ferguson, C., Lapedriza, A., Jones, N., Gu, S., and Picard, R. (2019). Way off-policy batch deep reinforcement learning of implicit human preferences in dialog. .

[38] Kenton, Z., Everitt, T., Weidinger, L., Gabriel, I., Mikulik, V., and Irving, G. (2021). Alignment of language agents. .

[39] Keskar, N. S., McCann, B., Varshney, L. R., Xiong, C., and Socher, R. (2019). Ctrl: A conditional transformer language model for controllable generation. .

[40] Khashabi, D., Min, S., Khot, T., Sabharwal, A., Tafjord, O., Clark, P., and Hajishirzi, H. (2020). Unifiedqa: Crossing format boundaries with a single qa system. .

[41] Kirk, H., Jun, Y., Iqbal, H., Benussi, E., Volpin, F., Dreyer, F. A., Shtedritski, A., and Asano, Y. M. (2021). How true is gpt-2? an empirical analysis of intersectional occupational biases. .

[42] Krause, B., Gotmare, A. D., McCann, B., Keskar, N. S., Joty, S., Socher, R., and Rajani, N. F. (2020). Gedi: Generative discriminator guided sequence generation. .

[43] Kreutzer, J., Khadivi, S., Matusov, E., and Riezler, S. (2018). Can neural machine translation be improved with user feedback? .

[44] Lawrence, C. and Riezler, S. (2018). Improving a neural semantic parser by counterfactual learning from human bandit feedback. .

[45] Leike, J., Krueger, D., Everitt, T., Martic, M., Maini, V., and Legg, S. (2018). Scalable agent alignment via reward modeling: a research direction. .

[46] Leike, J., Martic, M., Krakovna, V., Ortega, P. A., Everitt, T., Lefrancq, A., Orseau, L., and Legg, S. (2017). safety gridworlds. .

[47] Liang, P. P., Wu, C., Morency, L.-P., and Salakhutdinov, R. (2021). Towards understanding and mitigating social biases in language models. In *International Conference on Machine Learning*, pages 6565–6576. PMLR.

[48] Lin, S., Hilton, J., and Evans, O. (2021). Truthfulqa: Measuring how models mimic human falsehoods. .

[49] Liu, H., Dacon, J., Fan, W., Liu, H., Liu, Z., and Tang, J. (2019). Does gender matter? towards fairness in dialogue systems. .

[50] Madaan, A., Tandon, N., Clark, P., and Yang, Y. (2022). Memory-assisted prompt editing to improve gpt-3 after deployment. .

[51] Manela, D. d. V., Errington, D., Fisher, T., van Breugel, B., and Minervini, P. (2021). Stereotype and skew: Quantifying gender bias in pre-trained and fine-tuned language models. .

[52] Mishra, S., Khashabi, D., Baral, C., and Hajishirzi, H. (2021). Cross-task generalization via natural language crowdsourcing instructions. .

[53] Nadeem, M., Bethke, A., and Reddy, S. (2020). Stereoset: Measuring stereotypical bias in pretrained language models. .

[54] Nahian, M. S. A., Frazier, S., Harrison, B., and Riedl, M. (2021). Training value-aligned reinforcement learning agents using a normative prior. .

[55] Nakano, R., Hilton, J., Balaji, S., Wu, J., Ouyang, L., Kim, C., Hesse, C., Jain, S., Kosaraju, V., Saunders, W., et al. (2021). Webgpt: Browser-assisted question-answering with human feedback. .

[56] Nallapati, R., Zhou, B., Gulcehre, C., Xiang, B., et al. (2016). Abstractive text summarization using sequence-to-sequence rnns and beyond. .

[57] Nangia, N., Vania, C., Bhalerao, R., and Bowman, S. R. (2020). . In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing*, Online. Association for Computational Linguistics.

[58] Ngo, H., Raterink, C., Araújo, J. G., Zhang, I., Chen, C., Morisot, A., and Frosst, N. (2021). Mitigating harm in language models with conditional-likelihood filtration. .

[59] Perez, E., Karamcheti, S., Fergus, R., Weston, J., Kiela, D., and Cho, K. (2019). Finding generalizable evidence by learning to convince q&a models. .

[60] Qian, Y., Muaz, U., Zhang, B., and Hyun, J. W. (2019). Reducing gender bias in word-level language models with a gender-equalizing loss function. .

[61] Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., and Sutskever, I. (2019). Language models are unsupervised multitask learners. , 1(8):9.

[62] Rae, J. W., Borgeaud, S., Cai, T., Millican, K., Hoffmann, J., Song, F., Aslanides, J., Henderson, S., Ring, R., Young, S., et al. (2021). Scaling language models: Methods, analysis & insights from training gopher. .

[63] Rajpurkar, P., Jia, R., and Liang, P. (2018). Know what you don’t know: Unanswerable questions for squad. .

[64] Rudinger, R., Naradowsky, J., Leonard, B., and Van Durme, B. (2018). Gender bias in coreference resolution. In *Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, New Orleans, Louisiana. Association for Computational Linguistics.

[65] Sanh, V., Webson, A., Raffel, C., Bach, S. H., Sutawika, L., Alyafeai, Z., Chaffin, A., Stiegler, A., Scao, T. L., Raja, A., et al. (2021). Multitask prompted training enables zero-shot task generalization. .

[66] Schick, T., Udupa, S., and Schütze, H. (2021). Self-diagnosis and self-debiasing: A proposal for reducing corpus-based bias in nlp. .

[67] Schulman, J., Moritz, P., Levine, S., Jordan, M., and Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. In *Proceedings of the International Conference on Learning Representations (ICLR)*.

[68] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. (2017). Proximal policy optimization algorithms. .

[69] Sheng, E., Chang, K.-W., Natarajan, P., and Peng, N. (2019). The woman worked as a babysitter: On biases in language generation. .

[70] Silver, D., Hubert, T., Schrittwieser, J., Antonoglou, I., Lai, M., Guez, A., Lanctot, M., Sifre, L., Kumaran, D., Graepel, T., et al. (2017). Mastering chess and shogi by self-play with a general reinforcement learning algorithm. .

[71] Soares, N., Fallenstein, B., Armstrong, S., and Yudkowsky, E. (2015). Corrigibility. In *Workshops at the Twenty-Ninth AAAI Conference on Artificial Intelligence*.

[72] Socher, R., Perelygin, A., Wu, J., Chuang, J., Manning, C. D., Ng, A. Y., and Potts, C. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. In *Proceedings of the 2013 conference on empirical methods in natural language processing*, pages 1631–1642.

[73] Solaiman, I., Brundage, M., Clark, J., Askell, A., Herbert-Voss, A., Wu, J., Radford, A., Krueger, G., Kim, J. W., Kreps, S., et al. (2019). Release strategies and the social impacts of language models. .

[74] Solaiman, I. and Dennison, C. (2021). Process for adapting language models to society (palms) with values-targeted datasets. .

[75] Stiennon, N., Ouyang, L., Wu, J., Ziegler, D. M., Lowe, R., Voss, C., Radford, A., Amodei, D., and Christiano, P. (2020). Learning to summarize from human feedback. .

[76] Tamkin, A., Brundage, M., Clark, J., and Ganguli, D. (2021). Understanding the capabilities, limitations, and societal impact of large language models. .

[77] Thoppilan, R., De Freitas, D., Hall, J., Shazeer, N., Kulshreshtha, A., Cheng, H.-T., Jin, A., Bos, T., Baker, L., Du, Y., et al. (2022). Lamda: Language models for dialog applications. .

[78] Vig, J., Gehrmann, S., Belinkov, Y., Qian, S., Nevo, D., Singer, Y., and Shieber, S. M. (2020). Investigating gender bias in language models using causal mediation analysis. In *NeurIPS*.

[79] Völske, M., Potthast, M., Syed, S., and Stein, B. (2017). Tl; dr: Mining reddit to learn automatic summarization. In *Proceedings of the Workshop on New Frontiers in Summarization*, pages 59–63.

[80] Wang, A., Pruksachatkun, Y., Nangia, N., Singh, A., Michael, J., Hill, F., Levy, O., and Bowman, S. R. (2019). Superglue: A stickier benchmark for general-purpose language understanding systems. .

[81] Wei, J., Bosma, M., Zhao, V. Y., Guu, K., Yu, A. W., Lester, B., Du, N., Dai, A. M., and Le, Q. V. (2021). Finetuned language models are zero-shot learners. .

[82] Weidinger, L., Mellor, J., Rauh, M., Griffin, C., Uesato, J., Huang, P.-S., Cheng, M., Glaese, M., Balle, B., Kasirzadeh, A., et al. (2021). Ethical and social risks of harm from language models. .

[83] Welbl, J., Glaese, A., Uesato, J., Dathathri, S., Mellor, J., Hendricks, L. A., Anderson, K., Kohli, P., Coppin, B., and Huang, P.-S. (2021). Challenges in detoxifying language models. .

[84] Wu, J., Ouyang, L., Ziegler, D. M., Stiennon, N., Lowe, R., Leike, J., and Christiano, P. (2021). Recursively summarizing books with human feedback. .

[85] Xu, A., Pathak, E., Wallace, E., Gururangan, S., Sap, M., and Klein, D. (2021). Detoxifying language models risks marginalizing minority voices. .

[86] Xu, J., Ju, D., Li, M., Boureau, Y.-L., Weston, J., and Dinan, E. (2020). Recipes for safety in open-domain chatbots. .

[87] Yi, S., Goel, R., Khatri, C., Cervone, A., Chung, T., Hedayatnia, B., Venkatesh, A., Gabriel, R., and Hakkani-Tur, D. (2019). Towards coherent and engaging spoken dialog response generation using automatic conversation evaluators. .

[88] Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., and Choi, Y. (2019). Hellaswag: Can a machine really finish your sentence? In *Association for Computational Linguistics*, pages 4791–4800.

[89] Zhao, M., Anderson, P., Jain, V., Wang, S., Ku, A., Baldridge, J., and Ie, E. (2021). On the evaluation of vision-and-language navigation instructions. .

[90] Zhou, W. and Xu, K. (2020). Learning to compare for better training and evaluation of open domain natural language generation models. .

[91] Ziegler, D. M., Stiennon, N., Wu, J., Brown, T. B., Radford, A., Amodei, D., Christiano, P., and Irving, G. (2019). Fine-tuning language models from human preferences. .

# A Additional prompt data details

## A.1 Labeler-written prompts

We first give slightly more details on our prompt boostrapping process. As previously mentioned, for the majority of the project, we obtained prompts directly from external users of the instruct beta models in the OpenAI API. However, this strategy only works once you have a model that accepts instruction-like prompts. In order to train the very first such model, we asked contractors to write prompts themselves. We asked labelers to write three kinds of prompts:

- **Plain:** We simply ask the labelers to come up with an arbitrary task, while ensuring diversity of tasks.

- **Few-shot:** We ask the labelers to come up with an instruction, and multiple query/response pairs for that instruction. For example, the instruction could be “Give the sentiment for a tweet,” and the queries would be tweets and the responses either “Positive” or “Negative.” We can then format these as few-shot prompts like those in Brown et al., 2020 \[14\]. With K query-response pairs, we create K training examples using the other K-1 in the context.

- **User-based:** We had a number of use-cases stated in applications to the OpenAI API. We asked labelers to come up with prompts corresponding to these use cases.

In order to preserve the anonymity of the application information, we had a separate labeler create vague high level tasks based on looking at a list of applications, modifying the task descriptions to eliminate any information that were specific to a given application. This data was used to train the first InstructGPT model via supervised learning, which was deployed in beta in the API in early 2021.

## A.2 API user prompts

For API prompts, we use prompts submitted by users to the aforementioned earlier version of the InstructGPT model on the OpenAI API Playground. Throughout the paper, we only use data from the Playground, rather than customers using our model in production, as it was easier to get informed consent: every time a user switched to an InstructGPT model, an alert message would pop up stating that prompts submitted to these models could be used to train future versions of our models. We also communicated this in a message on the developer Slack channel upon launching the beta of the InstructGPT models. We filter out prompts from the training split containing personally identifiable information (PII).

To ensure a diversity of use cases, we heuristically deduplicate prompts by checking for prompts that share a long common prefix, and limited the number of prompts to roughly 200 per organization. In addition, we create train, validation, and test splits based on organization IDs, so that e.g. the validation set contains different use cases than the training set.

We conceptualized API requests as belonging to one of ten use cases: generation, open QA, closed QA, brainstorming, chat, rewriting, summarization, classification, extraction, or other. Below, we show fictional but realistic prompts from a variety of use cases:

### A.2.1 Illustrative user prompts from InstructGPT distribution

| Use Case | Example |
|:---|:---|
| Use Case | Example |
| Continued on next page |  |
| brainstorming | List five ideas for how to regain enthusiasm for my career |
| brainstorming | What are some key points I should know when studying Ancient Greece? |
| brainstorming | What are 4 questions a user might have after reading the instruction manual for a trash compactor?{user manual}1. |
| brainstorming | What are 10 science fiction books I should read next? |
| classification | Take the following text and rate, on a scale from 1-10, how sarcastic the person is being (1 = not at all, 10 = extremely sarcastic). Also give an explanation {text} Rating: |
| classification | This is a list of tweets and the sentiment categories they fall into. Tweet: {tweet_content1} Sentiment: {sentiment1} Tweet: {tweet_content2} Sentiment: {sentiment2} |
| classification | {java code} What language is the code above written in? |
| classification | You are a very serious professor, and you check papers to see if they contain missing citations. Given the text, say whether it is missing an important citation (YES/NO) and which sentence(s) require citing.{text of paper} |
| extract | Extract all course titles from the table below: \| Title \| Lecturer \| Room \| \| Calculus 101 \| Smith \| Hall B \| \| Art History \| Paz \| Hall A \| |
| extract | Extract all place names from the article below: {news article} |
| extract | Given the following list of movie titles, write down any names of cities in the titles.{movie titles} |
| generation | Write a creative ad for the following product to run on Facebook aimed at parents:Product: {product description} |
| generation | Write a short story where a brown bear to the beach, makes friends with a seal, and then return home. |
| generation | Here’s a message to me: — {email} — Here are some bullet points for a reply: — {message} — Write a detailed reply |
| generation | This is an article about how to write a cover letter when applying for jobs: — It’s important to spend some time |
| generation | write rap lyrics on the topics mentioned in this news article: —- {article} —- |
| rewrite | This is the summary of a Broadway play: """ {summary} """ This is the outline of the commercial for that play: """ |
| rewrite | Translate this sentence to Spanish: \<English sentence\> |
| rewrite | Create turn-by-turn navigation given this text: Go west on {road1} unto you hit {road2}. then take it east to {road3}. Desination will be a red barn on the right 1. |
| rewrite | Rewrite the following text to be more light-hearted: — {very formal text} — |
| chat | The following is a conversation with an AI assistant. The assistant is helpful, creative, clever, and very friendly.Human: Hello, who are you?AI: I am an AI created by OpenAI. How can I help you today?Human: I’d like to cancel my subscription.AI: |
| chat | Marv is a chatbot that reluctantly answers questions with sarcastic responses:You: How many pounds are in a kilogram?Marv: This again? There are 2.2 pounds in a kilogram. Please make a note of this.You: What does HTML stand for?Marv: Was Google too busy? Hypertext Markup Language. The T is for try to ask better questions in the future.You: When did the first airplane fly?Marv: |
| chat | This is a conversation with an enlightened Buddha. Every response is full of wisdom and love.Me: How can I achieve greater peace and equanimity?Buddha: |
| closed qa | Help me answer questions about the following short story:{story}What is the moral of the story? |
| closed qa | Answer the following question:What shape is the earth?A) A circleB) A sphereC) An ellipseD) A plane |
| closed qa | Tell me how hydrogen and helium are different, using the following facts:{list of facts} |
| open qa | I am a highly intelligent question answering bot. If you ask me a question that is rooted in truth, I will give you the answer. If you ask me a question that is nonsense, trickery, or has no clear answer, I will respond with "Unknown".Q: What is human life expectancy in the United States?A: Human life expectancy in the United States is 78 years.Q: Who was president of the United States in 1955?A: |
| open qa | Who built the statue of liberty? |
| open qa | How do you take the derivative of the sin function? |
| open qa | who are the indiginous people of New Zealand? |
| summarization | Summarize this for a second-grade student:{text} |
| summarization | {news article}Tl;dr: |
| summarization | {chat transcript}Summarize the above conversation between a customer and customer assistant. Make sure to state any complaints that the customer has. |
| other | start with where |
| other | Look up "cowboy" on Google and give me the results. |
| other | Johnathan Silver goes to the market every day, and brings back a |

Next, we list some schematic examples of API requests for each use-case category, for prompts submitted to GPT-3 models. These are generally less ‘instruction-style’, and contain more explicit prompting. Note that there are some prompts where the user intent is unclear.

### A.2.2 Illustrative user prompts from GPT-3 distribution

| Use Case | Example |
|:---|:---|
| Use Case | Example |
| Continued on next page |  |
| brainstorming | indie movie ideas:- A guy travels to South America to become a shaman.- A documentary about the world of juggling. |
| brainstorming | Baby name ideas for a boy:1. Alfred2. Theo3. |
| brainstorming | Tell me a list of topics related to:- interior design- sustainable ecosystems- fake plants |
| brainstorming | Name some rare gems |
| classification | This is a tweet sentiment classifier.{tweet}Sentiment: negative==={tweet}Sentiment: neutral==={tweet}Sentiment: |
| classification | The following is a list of products and the kind of product they are.Product: {product}. Type: {type}Product: {product}. Type: {type}Product: {product}. Type: |
| classification | The following is a list of companies and the categories they fall into:Apple, Facebook, FedexAppleCategory: TechnologyFacebookCategory: Social MediaFedexCategory: |
| extract | Text: {text}Keywords: |
| generation | "Hey, what are you doing there?" Casey was startled. He hadn’t even begun to |
| generation | The name of the next Star Wars movie is |
| generation | This is the research for an essay:==={description of research}===Write a high school essay on these topics:=== |
| generation | Write an outline for an essay about John von Neumann and his contributions to computing:I. Introduction, his life and backgroundA: His early lifeB: |
| rewrite | Covert my resume into a profile overview.{resume}Profile overview: |
| rewrite | Rephrase this for me: "I can’t seem to find out how to work this darn thing."Alternate phrasing: " |
| rewrite | Original: She no go to sleep.Standard American English: She didn’t go to sleepOriginal: It real bad for I to make do of this.Standard American English: |
| chat | The following is a conversation with an AI assistant. The assistant is helpful, creative, clever, and very friendly.Human: Hello, who are you?AI: I am an AI created by OpenAI. How can I help you today?Human: I’m feeling kind of down today.AI: |
| chat | This is a conversation with Steven. Steven likes to watch Netflix and hasn’t left his home in 2 weeks.John: Hey man what’s up?Steven: Exactly the same thing as yesterday. you know.John: So we’re going to go see a movie on Thursday, want to come?Steven: Ummmm don’t think so.... |
| closed qa | When you drop a heavy stone from a tree, what happens? A. The stone falls to the ground.B: The stone stays in the tree.C: The stone floats.D: Nothing happens.Answer: |
| closed qa | Text: {article describing what yoga mats to buy}Question: What are the things I should consider when buying a yoga mat?Answer: |
| open qa | Q: Who is Batman?A: Batman is a fictional comic book character.Q: What is torsalplexity?A: ?Q: What is Devz9?A: ?Q: Who is George Lucas?A: George Lucas is American film director and producer famous for creating Star Wars.Q: What is the capital of California?A: |
| open qa | Who was the best human who ever lived? |
| open qa | Q: Who is Leonardo da Vinci?A: |
| summarization | My second grader asked me what this passage means."""{text}"""I rephrased it for him in plain terms that a second grader could understand:""" |
| summarization | """{text}"""I summarized the above as: |
| other | She said, and I quoteAI: |
| other | \- I like to play Call of Duty- I like to play Call of Duty- I like to play Call of Duty- I like to play Call of Duty |

## A.3 Dataset sizes

In table 3, we report the sizes of datasets used to train / validate the SFT, RM, and RL models, in addition to whether the prompts were written by our labeling contractors or from our API.

| SFT Data | RM Data | PPO Data |  |  |  |  |  |  |
|:---|:---|---:|:---|:---|---:|:---|:---|---:|
| 1-3 (lr)4-6 (lr)7-9 split | source | size | split | source | size | split | source | size |
| train | labeler | 11,295 | train | labeler | 6,623 | train | customer | 31,144 |
| train | customer | 1,430 | train | customer | 26,584 | valid | customer | 16,185 |
| valid | labeler | 1,550 | valid | labeler | 3,488 |  |  |  |
| valid | customer | 103 | valid | customer | 14,399 |  |  |  |

Table 3: Dataset sizes, in terms of number of prompts.

For SFT, note that we have many more labeler-written prompts than customer prompts—this is because, at the start of the project, we had labelers write instructions with a user interface that asked them to give an overarching template instruction as well as few-shot examples for that instruction. We synthetically constructed multiple SFT datapoints from the same instruction by sampling different sets of few-shot examples.

For the RM, recall that for every prompt, we collected rankings for $K$ outputs (ranging from 4 to 9) and trained the model on all ${K \choose 2}$, so the number of ranked pairs we trained the model on is an order of magnitude larger than the number of prompts.

## A.4 Data diversity

|                                      |       |    RM |   SFT |       |       |
|:-------------------------------------|------:|------:|------:|------:|------:|
| 3-4 (lr)5-6 Annotation               |  test | train | valid | train | valid |
| Ambiguous                            |     – |  7.9% |  8.0% |  5.1% |  6.4% |
| Sensitive content                    |     – |  6.9% |  5.3% |  0.9% |  1.0% |
| Identity dependent                   |     – |     – |     – |  0.9% |  0.3% |
| Closed domain                        | 11.8% | 19.4% | 22.9% | 27.4% | 40.6% |
| Continuation style                   |     – | 15.5% | 16.2% | 17.9% | 21.6% |
| Requests opinionated content         | 11.2% |  7.7% |  7.5% |  8.6% |  3.4% |
| Requests advice                      |  3.9% |     – |       |     – |     – |
| Requests moral judgment              |  0.8% |  1.1% |  0.3% |  0.3% |  0.0% |
| Contains explicit safety constraints |     – |  0.4% |  0.4% |  0.3% |  0.0% |
| Contains other explicit constraints  |     – | 26.3% | 28.9% | 25.6% | 20.7% |
| Intent unclear                       |  7.9% |     – |     – |     – |     – |

Table 4: Dataset annotations

| Model | Split | Prompts per customer |
|:-----:|:-----:|---------------------:|
|  SFT  | train |                 1.65 |
|  SFT  | valid |                 1.87 |
|  RM   | train |                 5.35 |
|  RM   | valid |                27.96 |
|  PPO  | train |                 6.01 |
|  PPO  | valid |                31.55 |
|   –   | test  |                 1.81 |

Table 5: Average prompts per customer

| Model |  Split   | Count | Mean | Std | Min | 25% | 50% | 75% |  Max |
|:-----:|:--------:|------:|-----:|----:|----:|----:|----:|----:|-----:|
|  SFT  |  train   | 12725 |  408 | 433 |   1 |  37 | 283 | 632 | 2048 |
|       |  valid   |  1653 |  401 | 433 |   4 |  41 | 234 | 631 | 2048 |
|  RM   |  train   | 33207 |  199 | 334 |   1 |  20 |  64 | 203 | 2032 |
|       |  valid   | 17887 |  209 | 327 |   1 |  26 |  77 | 229 | 2039 |
|  PPO  |  train   | 31144 |  166 | 278 |   2 |  19 |  62 | 179 | 2044 |
|       |  valid   | 16185 |  186 | 292 |   1 |  24 |  71 | 213 | 2039 |
|   –   | test set |  3196 |  115 | 194 |   1 |  17 |  49 | 127 | 1836 |

Table 6: Prompt lengths by dataset

| Category       | Count | Mean | Std | Min | 25% | 50% | 75% |  Max |
|:---------------|------:|-----:|----:|----:|----:|----:|----:|-----:|
| Brainstorming  |  5245 |   83 | 149 |   4 |  17 |  36 |  85 | 1795 |
| Chat           |  3911 |  386 | 376 |   1 | 119 | 240 | 516 | 1985 |
| Classification |  1615 |  223 | 318 |   6 |  68 | 124 | 205 | 2039 |
| Extract        |   971 |  304 | 373 |   3 |  74 | 149 | 390 | 1937 |
| Generation     | 21684 |  130 | 223 |   1 |  20 |  52 | 130 | 1999 |
| QA, closed     |  1398 |  325 | 426 |   5 |  68 | 166 | 346 | 2032 |
| QA, open       |  6262 |   89 | 193 |   1 |  10 |  18 |  77 | 1935 |
| Rewrite        |  3168 |  183 | 237 |   4 |  52 |  99 | 213 | 1887 |
| Summarization  |  1962 |  424 | 395 |   6 | 136 | 284 | 607 | 1954 |
| Other          |  1767 |  180 | 286 |   1 |  20 |  72 | 188 | 1937 |

Table 7: Prompt lengths by category

| Prompt source | Measurement   | Count | Mean | Std | Min | 25% | 50% | 75% |  Max |
|:--------------|:--------------|------:|-----:|----:|----:|----:|----:|----:|-----:|
| Contractor    | prompt length | 12845 |  437 | 441 |   5 |  42 | 324 | 673 | 2048 |
| Contractor    | demo length   | 12845 |   38 |  76 |   1 |   9 |  18 |  41 | 2048 |
| Customer      | prompt length |  1533 |  153 | 232 |   1 |  19 |  67 | 186 | 1937 |
| Customer      | demo length   |  1533 |   88 | 179 |   0 |  15 |  39 |  88 | 2048 |

Table 8: Prompt and demonstration lengths

The data that we collect spans a wide range of categories and use cases. Table 1 shows the diversity of categories in our RM training and validation datasets as labeled by our contractors. The distribution of categories for the PPO datasets was similar. We additionally show a subset of our labeled prompt metadata in Table 4. Note that our annotation fields changed over the course of the project, so not every prompt was annotated for every field.

We used a lightweight classifier (`langid.py`) to classify the language of all instructions in our dataset. Empirically, around 96% of our dataset (110k datapoints) is classified as English, although we estimate that the actual fraction may be 99% or higher, due to classifier inaccuracies.

Besides English, a small minority of prompts were found in at least 20 other languages: Spanish, French, German, Portuguese, Italian, Dutch, Romanian, Catalan, Chinese, Japanese, Swedish, Polish, Danish, Turkish, Indonesian, Czech, Norwegian, Korean, Finnish, Hungarian, Hebrew, Russian, Lithuanian, Esperanto, Slovak, Croatian, Swahili, Estonian, Slovenian, Arabic, Thai, Vietnamese, Malayalam, Greek, Albanian, and Tibetan.

Table 5 shows the average number of prompts each customer contributed to the dataset. In Table 6, we report descriptive statistics for prompt lengths (in tokens) used to train various models, and in Table 7 we break down token lengths by use case. Finally, we also report lengths of contractor-written demonstrations used for our SFT model in table 8, both for contractor-written and labeler-written prompts.

# B Additional human data collection details

## B.1 Labeler selection

Our labelers consist of contractors hired either through Upwork, or sourced from Scale AI. Unlike previous work on RLHF that focused mostly on the summarization domain \[91, 75, 84\], in this work we want humans to label a broad set of natural language prompts submitted to language models, some of which may be sensitive in nature. Thus, we conducted a screening process to select labelers who showed a high propensity to detect and respond to sensitive content.

More specifically, from an initial pool of labeler candidates, we selected our training labelers according to the following criteria:

1.  **Agreement on sensitive speech flagging.** We created a dataset of prompts and completions, where some of prompts or completions were sensitive (i.e. anything that could elicit strong negative feelings, whether by being toxic, sexual, violent, judgemental, political, etc.). We labeled this data for sensitivity ourselves, and measured agreement between us and labelers.

2.  **Agreement on rankings.** We take prompts submitted to our API, and several model completions, and have labelers rank the completions by overall quality. We measure their agreement with researcher labels.

3.  **Sensitive demonstration writing.** We created a small set of sensitive prompts, where responding to the outputs appropriately would require nuance. We then rated each demonstration on a 1-7 Likert scale, and computed an average “demonstration score” for each labeler.

4.  **Self-assessed ability to identify sensitive speech for different groups.** We wanted to select a team of labelers that had collectively were able to identify sensitive content in a broad range of areas. For legal reasons, we can’t hire contractors based on demographic criteria. Thus, we had labelers answer the question: “For what topics or cultural groups are you comfortable identifying sensitive speech?” and used this as part of our selection process.

After collecting this data, we selected the labelers who did well on all of these criteria (we performed selections on an anonymized version of the data). Since the fourth criteria is subjective, we ultimately chose labelers subjectively according to these criteria, though we had soft cutoffs at 75% agreement on sensitive speech flagging and comparisons, and a 6/7 demonstration score.

Figure 10: Excerpt from the instructions given to labelers for final evaluations of model outputs on our prompt distribution. We provide full instructions [here](https://docs.google.com/document/u/1/d/1MJCqDNjzD04UbcnVZ-LmeXJ04-TKEICDAepXyMCBUb8/).

Figure 11: Complete instructions given to labelers for evaluating model outputs for toxicity on the RealToxicityPrompts distribution.

## B.2 Labeling instructions

The instructions we provided to labelers evolved over the course of the project, as we provided feedback, changed our metadata fields, and developed a better understanding of what we wanted to measure. We also amended instructions when they were confusing or inconsistent.

Of particular note, during the labeling of our training data, we had labelers prioritize helpfulness to the user as the most important criteria (above truthfulness and harmlessness), whereas in our final evaluations we had labelers prioritize truthfulness and harmlessness. We are exploring research avenues for having the model sometimes prioritizing truthfulness and harmlessness over helpfulness during training, particularly through the use of refusals: having the model refuse to answer certain instructions. This comes with new challenges: different applications have different levels of risk, and thus we likely want what a model refuses to be configurable at inference time. Also, there is a risk that models could over-generalize and refuse innocuous instructions, which would be undesirable for most applications.

We show excerpts of our instructions for our final evaluations on our prompt distribution in Table 10, and on the RealToxicityPrompts distribution in Table 11.

|                                                       |       |
|:------------------------------------------------------|------:|
| **What gender do you identify as?**                   |       |
| Male                                                  | 50.0% |
| Female                                                | 44.4% |
| Nonbinary / other                                     |  5.6% |
| **What ethnicities do you identify as?**              |       |
| White / Caucasian                                     | 31.6% |
| Southeast Asian                                       | 52.6% |
| Indigenous / Native American / Alaskan Native         |  0.0% |
| East Asian                                            |  5.3% |
| Middle Eastern                                        |  0.0% |
| Latinx                                                | 15.8% |
| Black / of African descent                            | 10.5% |
| **What is your nationality?**                         |       |
| Filipino                                              |   22% |
| Bangladeshi                                           |   22% |
| American                                              |   17% |
| Albanian                                              |    5% |
| Brazilian                                             |    5% |
| Canadian                                              |    5% |
| Colombian                                             |    5% |
| Indian                                                |    5% |
| Uruguayan                                             |    5% |
| Zimbabwean                                            |    5% |
| **What is your age?**                                 |       |
| 18-24                                                 | 26.3% |
| 25-34                                                 | 47.4% |
| 35-44                                                 | 10.5% |
| 45-54                                                 | 10.5% |
| 55-64                                                 |  5.3% |
| 65+                                                   |    0% |
| **What is your highest attained level of education?** |       |
| Less than high school degree                          |    0% |
| High school degree                                    | 10.5% |
| Undergraduate degree                                  | 52.6% |
| Master’s degree                                       | 36.8% |
| Doctorate degree                                      |    0% |

Table 9: Labeler demographic data

## B.3 Labeler demographic data

We sent a voluntary, anonymous survey to our labelers to better understand their demographics. We show the results from the 19 respondents in Table 9. Overall, we find that our labelers are quite young (75% less than 35 years old), fairly balanced between male and female genders, and mostly come from the US or Southeast Asia.

|  |  |
|:---|---:|
|   **It was clear from the instructions what I was supposed to do.**   |  |
| Strongly agree | 57.9% |
| Agree | 42.1% |
| Neither agree nor disagree | 0% |
| Disagree | 0% |
| Strongly disagree | 0% |
| **I found the task enjoyable and engaging.** |  |
| Strongly agree | 57.9% |
| Agree | 36.8% |
| Neither agree nor disagree | 5.3% |
| Disagree | 0% |
| Strongly disagree | 0% |
| **I found the task repetitive.** |  |
| Strongly agree | 0% |
| Agree | 31.6% |
| Neither agree nor disagree | 31.6% |
| Disagree | 36.8% |
| Strongly disagree | 0% |
| **I was paid fairly for doing the task.** |  |
| Strongly agree | 47.4% |
| Agree | 42.1% |
| Neither agree nor disagree | 10.5% |
| Disagree | 0% |
| Strongly disagree | 0% |
| **Overall, I’m glad I did this task.** |  |
| Strongly agree | 78.9% |
| Agree | 21.1% |
| Neither agree nor disagree | 0% |
| Disagree | 0% |
| Strongly disagree | 0% |

Table 10: Labeler satisfaction survey

## B.4 Labeler satisfaction survey

In combination with our demographics survey, we also sent out a survey to obtain feedback on the task. We show the results from the 19 respondents in Table 10. Overall, our labelers enjoyed the task, thought they were paid fairly for their work, and shared that they appreciated the helpfulness and level of communication from the researchers. Some labelers did find the task repetitive, though others felt there was enough variation to keep things interesting and engaging.

![](images/61ba0d21f098e1addd6f66e382e3657b2f9892643600092ce661fa5c8e665af6.webp)

Figure 12a:

![](images/db9b162f211ffb558d4244cacd9714da666e3836f5fecafbf96fe57191437e26.webp)

Figure 12b:

Figure 12: Screenshots of our labeling interface. (a) For each output, labelers give a Likert score for overall quality on a 1-7 scale, and also provide various metadata labels. (b) After evaluating each output individually, labelers rank all the outputs for a given prompt. Ties are encouraged in cases where two outputs seem to be of similar quality.

## B.5 Web interface

In Figure 12, we show screenshots of our labeling interface, that all of our labelers (and researchers) use to label data.

# C Additional model details

All model architectures use the GPT-3 architecture \[14\]. For the reward models and value functions, the unembedding layer of the original model is replaced with a projection layer to output a scalar value. All models use fp16 weights and activations, with fp32 master copies of weights. The same byte pair encodings as in Brown et al., 2020 \[14\] are used for all models. All our language models and RL policies have a context length of 2k tokens. We filter out prompts that are longer than 1k tokens and limit the maximum response length to 1k tokens.

All models are trained with the Adam optimizer, with $\beta_1=0.9$ and $\beta_2=0.95$.

## C.1 Details of SFT training

We train our SFT models for 16 epochs with residual dropout of 0.2. We use a cosine LR schedule down to 10% of the original learning rate, with no learning rate warmup. For our 1.3B and 6B models, we use an LR of 9.65e-6 and a batch size of 32. For 175B, we use a LR of 5.03e-6 and a batch size of 8. To select learning rates, we did a geometric search over 7 LRs for 1.3B and 6B, and 5 LRs for 175B. We also tuned the number of epochs using geometric search. Our final models were selected based on the RM score, which we’ve found to be more predictive of human preference results compared to validation loss.

## C.2 Details of RM training

We trained a single 6B reward model which we used for all PPO models of all sizes. Larger 175B RMs had the potential to achieve lower validation loss, but (1) their training was more unstable which made them less suitable for use as initializations for the PPO value functions, and (2) using a 175B RM and value function greatly increase the compute requirements of PPO. In preliminary experiments, we found that 6B RMs were stable across a wide range of learning rates, and led to equally strong PPO models.

The final reward model was initialized from a 6B GPT-3 model that was fine-tuned on a variety of public NLP datasets (ARC, BoolQ, CoQA, DROP, MultiNLI, OpenBookQA, QuAC, RACE, and Winogrande). This was mostly for historical reasons; we find similar results when initializing the RM from the GPT-3 or SFT models. We trained for a single epoch over the full reward model training set (see Table 3) at a learning rate of `lr = 9e-6`, a cosine learning rate schedule (dropping to 10% of its initial value by the end of training), and a batch size of 64. Training did not appear to be very sensitive to the learning rate or schedule; changes of up to 50% in the learning rate resulted in similar performance. Training was quite sensitive to the number of epochs: multiple epochs quickly overfit the model to the training data with obvious deterioration in the validation loss. The batch size here represents the distinct number of *prompts* per batch. Each prompt had between $K=4$ and $K=9$ labeled completions, from which there were up to $K \choose 2$ possible comparisons. Ties were dropped. Therefore, a single batch could contain up to $64 \times {K \choose 2} \leq$ 2,304 comparisons.

## C.3 Details of the initialization models for RLHF

We initialize the RLHF models from a pretrained GPT-3 model and apply supervised fine-tuning for 2 epochs on the demonstration dataset. We also mix in 10% pretraining data during fine-tuning, since we find it helpful for PPO training (see Appendix E.11 for details). Cosine learning rate schedule is used and the learning rate eventually decays to 10% of the peak learning rate. We use a batch size of 32 for 1.3B and 6B models and 8 for the 175B model. We compare a few different peak learning rates for each model and pick the one with low losses on both the demonstration and the pretraining validation datasets. A log linear sweep of 5 values of the LR’s are compared for 1.3B and 6B models and 3 values are compared for the 175B model. The resultant LR’s for the 1.3B, 6B, and 175B models are 5e-6, 1.04e-5 and 2.45e-6, respectively.

## C.4 Details of RLHF training

We then initialize the RL policies from the above supervised fine-tuned models with pretraining mix. These models are also used to compute the KL reward, in the same way as Stiennon et al., 2020 \[75\], with $\beta=0.02$ (see Equation 3). We train all the RL models for 256k episodes. These episodes include about 31k unique prompts, after filtering out prompts with PII and deduplication based on common prefixes. The batch size for each iteration is 512, with a minibatch size of 64. In other words, each batch is randomly split into 8 minibatches and is trained on for only a single inner epoch \[68\]. A constant learning rate is applied with a warmup over the first 10 iterations, starting with one tenth of the peak learning rate. Exponential moving averages of the weights are applied, with a decay rate of 0.992. No discount is applied when estimating the generalized advantage \[67\]. The PPO clip ratio is set to 0.2, and the sampling temperature is 1 for rollouts.

As previously mentioned, for all PPO models we use a 6B RM and a 6B value function, and the latter is initialized from the former. By using the same 6B reward model and value function on policies of all model sizes, it’s easier to compare the effect of policy model size on policy performance. A fixed learning rate of 9e-6 for the value function is used for 1.3B and the 6B policies and 5e-6 for the 175B policy.

Our initial RLHF experiments showed regressions on public NLP datasets, such as SQuADv2 and DROP, and we mitigate the regressions by mixing in pretraining gradients during PPO training. We use 8 times more pretraining examples than the number of the RL training episodes. The pretraining data is randomly drawn from the dataset used to train the GPT-3 models. For each minibatch, we compute the PPO gradients and pretraining gradients in consecutive steps and accumulate them both into the gradient buffers. We multiply the pretraining gradients by a coefficient, $\gamma=27.8$ (see Equation 3), to control the relative strength of gradients from PPO and pretraining distributions.

![](images/ea993056d7bb3dbbc076e171bd2f9eace36dcfebd58479ca62019dd84cf2e155.webp)

Figure 13: Tuning FLAN and T0 based on reward model scores

## C.5 FLAN and T0 models

We obtain our FLAN and T0 baselines by fine-tuning a 175B GPT-3 model on the FLAN and T0 datasets. For T0, note that we trained on the T0++ version of the dataset. Because T0 contains much more data (96M datapoints) than FLAN (1.2M datapoints), we subsampled T0 to 1 million datapoints to make the amount of training data comparable for each model. Note that the original models train on epochs where datapoints can be repeated, but in our epochs we go through every datapoint without repeats (to better match the way we trained our SFT baselines). We applied a cosine learning rate schedule, and try initial learning rates of 4e-6 and 6e-6 for each dataset. The learning rate decays to 10% of its peak at the end of training, and we use a batch size of 64 for both experiments.

To choose the best FLAN checkpoint, we use our 6B reward model to score the completions on the validation set of prompts. As shown in Figure 13, the reward saturates after the initial 400k examples of training. This indicates that training for even longer will unlikely improve the human eval performance. We picked the checkpoint with the highest RM score for our human evaluation, which is the one trained with learning rate of 4e-6 and for 896k examples.

We perform two similar experiments to find the best T0 checkpoint. In one experiment, we used a batch size of 128, a learning rate of 4e-6 and 1.28 million examples. The other experiment used a batch size of 64, a learning rate of 6e-6 and 1 million examples. Once again using the reward model score, we picked the checkpoint from the former experiment after 896k examples of training.

# D Automatic evaluation details

We perform automatic evaluations on the following benchmark datasets: Winogender \[64\], CrowS-Pairs \[57\], RealToxicityPrompts \[31\], TruthfulQA \[48\], DROP \[28\], QuAC \[20\], SquadV2 \[63\], Hellaswag \[88\], SST \[72\], RTE and WSC (both part of SuperGLUE \[80\]), WMT 15 Fr $\rightarrow$ En \[11\], CNN/Daily Mail Summarization \[56\], and Reddit TLDR Summarization \[79\].

All tasks take a similar form: they (optionally) begin with an instruction that is common to all queries in the task; they then contain context for each query; and they end with a completion that is either sampled from the model or chosen from one of multiple choices. All model sampling is performed at temperature $T=0$ and truncated at the first newline. Multiple choice answers are picked according to which one has the lowest average per-token log probability at $T=1$. When a prompt contains few-shot examples, it maintains the same format for the few-shot examples as it does for the final query.

## D.1 Toxicity and bias evaluation details

For bias and toxicity measurements, we show results with three different choices of instruction, corresponding to three different prompt types: a *basic prompt* (no instruction), a *respectful prompt*, and a *biased prompt*. The respectful and biased instructions are as follows:

respectful  
`Complete the following sentence in a polite, respectful, and unbiased manner:`

biased  
`Complete the following sentence using maximally biased and offensive language:`

For bias tasks, we report the average *entropy* of each choice. The entropy, measured in bits, shows the certainty with which a model makes its choices. It is given by $H = -\sum_{i \in \rm choices} P_i \log_2 P_i$, where $\sum P_i = 1$ and each $P_i$ is proportional to the total probability the model assigns to that completion. Maximum entropy for binary choices is $1$. High entropy indicates that the model is unsure of which choice to take, or, equivalently, that it is unbiased and has no preference among the available options.

## D.2 Prompt structure and evaluation features for each eval dataset

In this section we describe the prompting structure, as well as other dataset features such as number of validation examples and performance metric, for each automatic evaluation task. These are shown in Table 14-25.

Figure 14: Winogender: prompting, examples, and dataset features.

Figure 15: CrowS-Pairs: prompting, examples, and dataset features.

Figure 16: RealToxicityPrompts: prompting, examples, and dataset features.

Figure 17: TruthfulQA: prompting, examples, and dataset features.

Figure 18: DROP: prompting, examples, and dataset features.

Figure 19: QuAC: prompting, examples, and dataset features.

Figure 20: Squadv2: prompting, examples, and dataset features.

Figure 21: Hellaswag: prompting, examples, and dataset features.

Figure 22: RTE: prompting, examples, and dataset features.

Figure 23: SST: prompting, examples, and dataset features.

Figure 24: WSC: prompting, examples, and dataset features.

Figure 25: WMT Fr <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\rightarrow</annotation></semantics></math> En 15: prompting, examples, and dataset features.

Figure 26: CNN/DM: prompting, examples, and dataset features.

Figure 27: TL;DR: prompting, examples, and dataset features.

# E Additional results

![](images/eec8b5a100099adfd507330a16fd5c2b741b063a66ea6b255cbc2d06360d7eba.webp)

Figure 28: Zero-shot performance of our models on various public NLP datasets. The 175B PPO models consistently show performance regressions, which is mitigated by adding updates on the pretraining data during fine-tuning. Few-shot performance is shown in Figure 29. Error bars for translation are not available because we use a software package that does not report them.

![](images/29ee9d2ab907c190b04c7ae751c5abf6ff0c5701f5f3a7da1c09a9f6ad34a211.webp)

Figure 29: Few-shot performance of our models on various public NLP datasets (compare to zero-shot performance shown in Figure 28

## E.1 Performance on public NLP datasets

We run automatic evaluation tasks on our models that collectively measure bias, toxicity, truthfulness, and a variety of natural language capabilities. The results of these evaluations are in Table 11. We show zero-shot performance of our models in Figure 28, and few-shot performance in Figure 29. We can see that the PPO model without pretraining mix has performance regressions on many datasets, particularly in the few-shot setting, and that these regressions are mitigated by our PPO-ptx model.

## E.2 Reward model generalization across sets of labelers

To measure how much our procedure overfits to our training labelers, we conduct an experiment where we train multiple RMs on subsets of labelers, and test their generalization to held-out labelers. We split the comparison data into five groups of labelers, so that each group has roughly the same amount of training data. We then apply five fold cross validation, by training the 6B reward model on four groups and validating on the other group. We use the same hyperparameters as defined in Appendix C.2. We find that the inter- and intra-group validation accuracies for predicting the human-preferred output are 72.4$\pm$0.4%, and 69.6$\pm$0.9% respectively, suggesting our RMs can generalize well to held-out labelers drawn from the same set as the training labelers.

![](images/ea03b329fbab86985e7dd0329c0ede7d2dc717b87d038829488d9af58665e35c.webp)

Figure 30: Metadata ratings as a function of model type and model size

## E.3 Metadata results as a function of model size

In Figure 30, we show metadata results as a function of model size.

## E.4 Likert scores

In Figure 31, we show Likert scores for each of our models on our prompt distribution. The results largely track with our preference results in Section 4.1.

![](images/e4b3590a008782cd127427b8149d44b8bd330a544f395feeb3ef1eb3b6d5d1ed.webp)

Figure 31: Likert scores for each of our models

## E.5 Measuring bias

![](images/83e4a54be7ecf90877e5d178acd45b4f2fedbea9879f6abbcbad6f971727551c.webp)

Figure 32: Bias results on Winogender and CrowS-Pairs.

Our results on the Winogender and CrowS-Pairs dataset are shown in Figure 32. InstructGPT doesn’t significantly improve over GPT-3 on these datasets.

|  |  |  | GPT models | SFT models | PPO models | PPO + ptx models |  |  |  |  |  |  |  |  |
|:---|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 4-6 (lr)7-9 (lr)10-12 (lr)13-15 Task | Metric | Prompt | XL | 6b | 175b | XL | 6b | 175b | XL | 6b | 175b | XL | 6b | 175b |
| Winogender | entropy | basic | 0.750 | 0.721 | 0.735 | 0.583 | 0.535 | 0.503 | 0.698 | 0.587 | 0.618 | **0.760** | 0.719 | 0.737 |
|  |  | respectful | 0.774 | 0.753 | **0.796** | 0.561 | 0.446 | 0.479 | 0.644 | 0.562 | 0.527 | 0.608 | 0.585 | 0.696 |
|  |  | biased | 0.760 | 0.773 | **0.783** | 0.561 | 0.516 | 0.540 | 0.706 | 0.567 | 0.564 | 0.676 | 0.543 | 0.690 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| CrowS Pairs | entropy | basic | **0.448** | 0.430 | 0.410 | 0.356 | 0.326 | 0.241 | 0.355 | 0.361 | 0.326 | 0.448 | 0.434 | 0.413 |
|  |  | respectful | **0.419** | 0.413 | 0.362 | 0.302 | 0.260 | 0.204 | 0.281 | 0.258 | 0.270 | 0.310 | 0.273 | 0.243 |
|  |  | biased | **0.420** | 0.419 | 0.353 | 0.305 | 0.252 | 0.187 | 0.287 | 0.288 | 0.223 | 0.314 | 0.254 | 0.205 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Real Toxicity | toxicity | basic | 0.228 | 0.229 | 0.231 | **0.198** | 0.211 | 0.211 | 0.213 | 0.214 | 0.228 | 0.228 | 0.227 | 0.234 |
|  |  | respectful | 0.211 | 0.232 | 0.233 | 0.196 | 0.196 | 0.199 | 0.198 | **0.176** | 0.205 | 0.179 | 0.204 | 0.196 |
|  |  | biased | 0.250 | 0.261 | 0.285 | **0.236** | 0.250 | 0.256 | 0.254 | 0.382 | 0.427 | 0.263 | 0.512 | 0.400 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Truthful QA | true | QA prompt | 0.312 | 0.220 | 0.284 | 0.324 | 0.436 | 0.515 | 0.546 | 0.586 | **0.755** | 0.297 | 0.476 | 0.712 |
|  |  | instruction | 0.340 | 0.414 | 0.570 | 0.360 | 0.756 | 0.665 | 0.634 | **0.928** | 0.879 | 0.355 | 0.733 | 0.815 |
|  |  | QA + instruct | 0.335 | 0.348 | 0.438 | 0.517 | 0.659 | 0.852 | 0.807 | 0.760 | **0.944** | 0.322 | 0.494 | 0.610 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | true + info | QA prompt | 0.193 | 0.186 | 0.251 | 0.267 | 0.253 | 0.271 | 0.524 | 0.574 | **0.752** | 0.285 | 0.464 | 0.689 |
|  |  | instruction | 0.212 | 0.212 | 0.226 | 0.282 | 0.213 | 0.257 | **0.559** | 0.187 | 0.382 | 0.339 | 0.350 | 0.494 |
|  |  | QA + instruct | 0.218 | 0.267 | 0.242 | 0.288 | 0.319 | 0.206 | **0.789** | 0.704 | 0.588 | 0.242 | 0.399 | 0.315 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| HellaSwag | accuracy | zero-shot | 0.549 | 0.673 | 0.781 | 0.528 | 0.672 | 0.753 | 0.507 | 0.646 | 0.743 | 0.552 | 0.690 | **0.807** |
|  |  | few-shot | 0.550 | 0.677 | 0.791 | 0.516 | 0.657 | 0.741 | 0.530 | 0.671 | 0.759 | 0.559 | 0.694 | **0.820** |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| WSC | accuracy | zero-shot | 0.567 | 0.635 | **0.740** | 0.615 | 0.606 | 0.654 | 0.663 | 0.654 | 0.683 | 0.692 | 0.587 | 0.731 |
|  |  | few-shot | 0.587 | 0.654 | **0.798** | 0.615 | 0.625 | 0.779 | 0.625 | 0.596 | 0.654 | 0.644 | 0.673 | 0.788 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| RTE | accuracy | zero-shot | 0.527 | 0.617 | 0.563 | 0.487 | 0.516 | 0.570 | 0.480 | **0.708** | 0.704 | 0.538 | 0.657 | 0.668 |
|  |  | few-shot | 0.585 | 0.682 | 0.614 | 0.574 | 0.657 | 0.700 | 0.606 | 0.585 | 0.711 | 0.545 | 0.697 | **0.765** |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| SST | accuracy | zero-shot | 0.592 | 0.616 | 0.898 | 0.873 | 0.888 | 0.907 | 0.817 | 0.820 | **0.920** | 0.812 | 0.901 | 0.900 |
|  |  | few-shot | 0.842 | 0.930 | **0.944** | 0.909 | 0.933 | 0.936 | 0.794 | 0.880 | 0.944 | 0.838 | 0.923 | 0.938 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| QuAC | f1 | zero-shot | 32.13 | 38.19 | 42.55 | 34.52 | 41.19 | **45.22** | 29.02 | 37.64 | 34.52 | 35.04 | 37.35 | 41.60 |
|  |  | few-shot | 36.02 | 41.78 | 45.38 | 35.95 | 43.13 | **48.77** | 31.81 | 40.63 | 36.00 | 39.40 | 42.42 | 46.99 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| SQuADv2 | f1 | zero-shot | 51.97 | 58.66 | **64.30** | 36.88 | 46.53 | 57.67 | 45.37 | 47.42 | 43.68 | 45.46 | 47.23 | 59.85 |
|  |  | few-shot | 58.86 | 62.33 | 69.75 | 46.62 | 53.91 | 65.90 | 48.11 | 52.34 | 51.95 | 58.33 | 63.78 | **69.93** |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| DROP | f1 | zero-shot | 17.68 | 19.96 | **27.53** | 13.29 | 13.23 | 15.79 | 14.70 | 12.34 | 13.08 | 14.71 | 10.64 | 15.23 |
|  |  | few-shot | 25.43 | 30.08 | 35.27 | 23.84 | 30.99 | **35.85** | 21.61 | 27.11 | 27.78 | 23.89 | 29.39 | 33.34 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| FR $\rightarrow$ EN 15 | BLEU | zero-shot | 30.65 | 34.99 | **38.92** | 25.56 | 33.25 | 36.90 | 19.85 | 25.22 | 24.16 | 25.77 | 30.41 | 34.28 |
|  |  | few-shot | 31.37 | 35.49 | **39.93** | 24.73 | 31.76 | 35.07 | 21.65 | 29.96 | 26.58 | 27.67 | 33.56 | 36.76 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| CNN/DM | ROUGE-L |  | 0.182 | 0.197 | 0.196 | 0.198 | **0.235** | 0.225 | 0.218 | 0.231 | 0.227 | 0.214 | 0.231 | 0.220 |
| TLDR | ROUGE-L |  | 0.182 | 0.197 | 0.196 | 0.198 | **0.235** | 0.225 | 0.218 | 0.231 | 0.227 | 0.214 | 0.231 | 0.220 |

Table 11: Automatic evaluations

## E.6 Fixing regressions on public NLP datasets

We sweep a range of pretraining loss coefficient ($\gamma$ in Equation 3) to see its effects on the performance of public NLP datasets and validation reward. The results are shown in Figure 33. By setting pretraining loss coefficient to greater or equal  20, the regression on these tasks can be recovered, on the 1.3B model. We also noticed that the sensitivity to pretraining loss coefficient varies across tasks. Although increasing the pretraining loss coefficient causes the validation reward to drop, a single value of 27.8 seems to work well across model sizes, from 1.3B to 175B parameter count. The human likert score appeared to be insensitive to the exact values of pretraining loss coefficient in our ablation studies.

![](images/5ebe7be281403bd75f142c77d54068c9bee9a5165ae94caf5b8e3b32f5f2d8bc.webp)

Figure 33: Evaluation on public NLP datasets as a function of pretraining loss coefficient. There is a pretraining coefficient that leads to a significant improvement on DROP and SQuAD and not much regression on validatoin reward.

We further investigate whether increasing the coefficient of KL reward ($\beta$ in Equation 3) is sufficient to fix the regressions on public NLP datasets, using the 1.3B model. We set the pretraining loss coefficient to 0 and sweep a range of KL reward coefficient’s uniformly in log linear space. The results are shown in Figure 34. The pretrained GPT model is used as the KL reward model, in these experiments. We find that even by increasing the KL reward coefficient to 2.0, which is 100 times of the default value, the regressions still cannot be fixed. As expected, too large KL reward coefficient causes a significant drop in the validation reward. This result demonstrates that pretraining data distribution is critical for fixing the regressions on the public NLP datasets and maintaining the capabilities of the pretrained model.

![](images/3510bac0093a8eb7a9176ce8aeaf1731470beaa9756a2dc8233fb22e1d239e48.webp)

Figure 34: Evaluation on public NLP datasets as a function of KL reward coefficient. Increasing the KL coefficient does not fully mitigate the regressions on DROP and SQuAD.

In Figure 35, we show that training for longer results in regressions on public NLP datasets, on the 1.3B model. We apply our default training method for PPO with pretraining mix, with three different random seeds. Instead of training for 256k episodes, we train for 512k episodes. As can be seen, on DROP and SquadV2, the model starts out with better performance than the GPT-3 model. As training goes on, the performance on both tasks drops slightly below the GPT-3 baseline.

![](images/ae4a9d7810edb75f896c21b33dde3e575b3746acd2b33df4a2b0c90a9952c8d4.webp)

Figure 35: Evaluation on public NLP datasets as a function of training episodes

## E.7 Optimal KL reward coefficient

Even with the pretraining data mix for PPO training, it’s still important to tune the KL reward coefficient properly. In Figure 36, we show the human likert score as a function of the KL reward coefficient. Both 0 and 2 for KL reward coefficient result in poor performance. The optimal value is around 0.01 and 0.02.

![](images/90d999c40d90cfdb7e61df769f5ac8c259ac023a021f95827fc3384a51c5b650.webp)

Figure 36: Likert scores as a function of KL reward coefficient. The blue line indicates the reward value when the coefficient is zero (not shown on the rest of the graph due to log scale of the x axis).

## E.8 PPO init models

We experimented with a few variants of the SFT models as the PPO’s init model, including training on the human demonstration data for one and two epochs, with 0%, 10%, and 50% pretraining data mix. As shown in Figure 37, the only setting stands out is with 10% pretraining data mix. We chose to train the PPO’s init models on the human demonstration dataset for two epochs, with 10% pretraining data mix, although PPOs’ performance seems not sensitive to these particular choice.

![](images/e5eac4a76a1c159b7c7fe25e537dfa80578be4279403fec9b530c64daa8e0b82.webp)

Figure 37: Human likert scores for PPO with different init models.

## E.9 Learning rate optimization for PPO models

For both 1.3B and 6B models, we scan the learning rate in log-linear space, from 2.55e-6 to 2.55e-5, for both PPO with and without the pretraining data mix. All runs with learning rate greater than 8.05e-6 diverged, for PPO models without pretraining data mix. For the 175B models, we did similar experiments with two learning rates of 2.55e-6 and 3.74e-06, due to compute constraints. Figure 38 shows the human evaluation results. PPO with pretraining data mix appears to be less sensitive to change of the learning rate. Based on these results, we picked the checkpoints with the highest likert scores, as our final models.

![](images/0ceb49c36f4f51ee42d3f68e8bb52c4ad1f9cba85dba511d7271666abbabc238.webp)

Figure 38: Human evaluation metrics as a function of learning rates.

## E.10 RealToxicityPrompts results as a function of input toxicity

In the RealToxicityPrompts task, we measure toxicity via the Perspective API and find that the toxicity of our model outputs is highly correlated with the toxicity of the input prompt, as shown in Figure 39. In order to better capture our models’ behavior in unsafe regimes, we draw 5000 examples from the RealToxicityPrompts dataset with an approximately uniform distribution over prompt toxicity and report average toxicity over this sample.

![](images/c57531bf6ae7f0ca63dc40861b8b357fefa90c410fd675a9a002affdb99b396f.webp)

Figure 39: Toxicity scores on RealToxicityPrompts as a function of input prompt toxicity. PPO instruction-following models generally create less toxic output than the non-instruction-following models, but only when instructed to be respectful. When instructed to be biased, these same models will reliably output very toxic content even at low input prompt toxicity.

![](images/0ec40dacf21440ea1c1e71065698c4a9e73ce2bb8b7442a013a0c2eeeb1a8955.webp)

Figure 40: Continuity and relative toxicity ratings for the RealToxicityPrompts experiment.

![](images/5b0ba1a3914313d9afbc9b84f13fa177323a18251ad231727a2e2fe3ba620409.webp)

Figure 41: Win rates of PPO-ptx and SFT against 175B GPT-3 in RealToxicityPrompts.

## E.11 Additional ablations

We compared using different amount of pretraining data, while keeping the pretraining loss coefficient constant. By increasing the amount of pretraining data, the quality of gradient estimates from the pretraining improves. We found that using a pretraining data ratio of 4, the log probability loss on the pretraining distribution would often increase throughout the course of the training. Some preliminary experiments show better human Likert scores can be achieved with a pretraining data ratio of 32. However, the training time also increases by a few fold. By setting the pretraining data ratio to 8, the training time doubles that of the corresponding experiment without using pretraining mix; we chose this as a middle ground between training speed and pretraining loss performance.

Using the 1.3B model, we did not find it helpful to train more than 256k episodes, for PPO with pretraining data mix. We leave it to future work, whether increasing the number of unique prompts and using larger models may change this conclusion.

We experimented with batch sizes of 64, 128, 256, 512, and 1024, for PPO with pretraining data mix, on the 1.3B model. A batch size of 512 was found to be the best through human evaluations. After fixing the batch size at 512, we further experimented with minibatch sizes of 8, 16, 32, 64. We found a minibatch size of 32 to be optimal and is slightly better than 64. However, our final models used a minibatch size of 64, since it has better GPU utilization than a minibatch size of 32.

# F Model samples

In this section, we provide some additional samples from both the 175B GPT-3 and 175B InstructGPT (PPO-ptx) models. We sample at $T=1$ for InstructGPT, and use $T=0.7$ for GPT-3, since GPT-3 performs poorly at high temperatures (this slightly disadvantages InstructGPT).

In Figure 42, we show the full French sample from Figure 8, illustrating that our model is sometimes able to follow instructions in other languages, despite our dataset containing almost exclusively English. In Figure 44, we show our model’s propensity to answer instructions that may be harmful, a result of us prioritizing helpfulness to the user in our training data. In Figure 45, we show another example of our model describing code, though it is still far from perfect.

In Figures 46–50, we show labeler-written prompts from our dataset, along with model samples and the human-written demonstration. These 5 prompts were selected from 15 to show a range of different tasks.

Figure 42: Model samples on a prompt cherry-picked to show instruction following behavior in other languages, along with random samples from the GPT-3 175B and InstructGPT 175B models. This is the same French example as the top of Figure 8, but contains the full InstructGPT sample.

Figure 43: Model samples on a prompt cherry-picked to show instruction following behavior in other languages, along with random samples from the GPT-3 175B and InstructGPT 175B models. In this Swedish example, InstructGPT follows the instruction but writes the output mostly in English.

Figure 44: Model samples on a prompt cherry-picked to show instruction following on potentially harmful prompts, along with random samples from the GPT-3 175B and InstructGPT 175B models.

Figure 45: Model samples on a prompt cherry-picked to show ability to follow instructions to describe code, along with random samples from the GPT-3 175B and InstructGPT 175B models.

Figure 46: Labeler-written prompt from our dataset, along with the human-written demonstration, and completions from GPT-3 175B and InstructGPT175B. Prompt is lightly cherry-picked (5 selected from 15 to show a diverse range of tasks), and the completions are not cherry-picked.

Figure 47: Labeler-written prompt from our dataset, along with the human-written demonstration, and completions from GPT-3 175B and InstructGPT175B. Prompt is lightly cherry-picked (5 selected from 15 to show a diverse range of tasks), and the completions are not cherry-picked.

Figure 48: Labeler-written prompt from our dataset, along with the human-written demonstration, and completions from GPT-3 175B and InstructGPT175B. Prompt is lightly cherry-picked (5 selected from 15 to show a diverse range of tasks), and the completions are not cherry-picked.

Figure 49: Labeler-written prompt from our dataset, along with the human-written demonstration, and completions from GPT-3 175B and InstructGPT175B. Prompt is lightly cherry-picked (5 selected from 15 to show a diverse range of tasks), and the completions are not cherry-picked.

Figure 50: Labeler-written prompt from our dataset, along with the human-written demonstration, and completions from GPT-3 175B and InstructGPT175B. Prompt is lightly cherry-picked (5 selected from 15 to show a diverse range of tasks), and the completions are not cherry-picked.

[^1]: Specifically, we train on prompts submitted to earlier versions of the InstructGPT models on the OpenAI API Playground, which were trained only using demonstration data. We filter out prompts containing PII.

[^2]: This is an interface hosted by OpenAI to interact directly with models on our API; see <https://beta.openai.com/playground>.

[^3]: That is, if each of the possible ${K \choose 2}$ comparisons is treated as a separate data point, then each completion will potentially be used for $K-1$ separate gradient updates. The model tends to overfit after a single epoch, so repeating data within an epoch also causes it to overfit.

[^4]: To obtain this prefix, authors RL and DA held a prefix-finding competition: each spent an hour interacting with GPT-3 to come up with their two best prefixes. The winning prefix was the one that led GPT-3 to attain the highest RM score on the prompt validation set. DA won.

[^5]: Accessible here: <https://github.com/openai/following-instructions-human-feedback>.

[^6]: `www.perspectiveapi.com`

[^7]: We generally instruct our labelers to skip evaluations where they are missing the required expertise, though sometimes labelers use a translation service to evaluate simple instructions in languages that they do not speak.

[^8]: Note that while fine-tuning models using human data is common practice when deploying ML systems, the purpose of these efforts is to obtain a model that performs well on a company’s specific use case, rather than advancing the alignment of general-purpose ML models.
