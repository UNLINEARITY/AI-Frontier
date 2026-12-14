---
id: microsoft:phi-1
title: Textbooks Are All You Need
source_url: https://arxiv.org/abs/2306.11644v2
source_sha256: f2d7bc256626c20439601bccd12adbb4b4457763bc75ccda4509f00b4809cd89
arxiv_id: 2306.11644
arxiv_version: v2
arxiv_eprint_sha256: 1f59bd630afaf8250c84234673231c578304211e352cb1420fa4a67830451106
arxiv_main_tex: main.tex
---
# Textbooks Are All You Need

Suriya Gunasekar , Yi Zhang , Jyoti Aneja , Caio César Teodoro Mendes , Allie Del Giorno , Sivakanth Gopi , Mojan Javaheripi , Piero Kauffmann , Gustavo de Rosa , Olli Saarikivi , Adil Salim , Shital Shah , Harkirat Singh Behl , Xin Wang , Sébastien Bubeck , Ronen Eldan , Adam Tauman Kalai , Yin Tat Lee , Yuanzhi Li

Microsoft Research

**Abstract**

We introduce **phi-1**, a new large language model for code, with significantly smaller size than competing models: **phi-1** is a Transformer-based model with $1.3$B parameters, trained for $4$ days on $8$ A100s, using a selection of “textbook quality" data from the web ($6$B tokens) and synthetically generated textbooks and exercises with GPT-3.5 ($1$B tokens). Despite this small scale, **phi-1** attains **pass@1** accuracy $50.6\%$ on HumanEval and $55.5\%$ on MBPP. It also displays surprising emergent properties compared to **phi-1-base**, our model *before* our finetuning stage on a dataset of coding exercises, and **phi-1-small**, a smaller model with 350M parameters trained with the same pipeline as **phi-1** that still achieves $45\%$ on HumanEval.

# 1 Introduction

The art of training large artificial neural networks has made extraordinary progress in the last decade, especially after the discovery of the Transformer architecture \[38\], yet the science behind this success remains limited. Amidst a vast and confusing array of results, a semblance of order emerged around the same time as Transformers were introduced, namely that performance improves somewhat predictably as one scales up either the amount of compute or the size of the network \[17\], a phenomenon which is now referred to as *scaling laws* \[20\]. The subsequent exploration of scale in deep learning was guided by these scaling laws \[9\], and discoveries of variants of these laws led to rapid jump in performances \[16\]. In this work, following the footsteps of Eldan and Li \[14\], we explore the improvement that can be obtained along a different axis: the *quality* of the data. It has long been known that higher quality data leads to better results, e.g., data cleaning is an important part of modern dataset creation \[34\], and it can yield other side benefits such as somewhat smaller datasets \[26, 42\] or allowing for more passes on the data \[28\]. The recent work of Eldan and Li on TinyStories (a high quality dataset synthetically generated to teach English to neural networks) showed that in fact the effect of high quality data extends well past this: improving data quality can dramatically change the shape of the scaling laws, potentially allowing to match the performance of large-scale models with much leaner training/models. In this work we go beyond the initial foray of Eldan and Li to show that high quality data can even **improve** the SOTA of large language models (LLMs), while dramatically reducing the dataset size and training compute. Importantly, smaller models requiring less training can significantly reduce the environmental cost of LLMs \[7\].

We focus our attention on LLMs trained for code, and specifically writing simple Python functions from their docstrings as in \[11\]. The evaluation benchmark proposed in the latter work, HumanEval, has been widely adopted for comparing LLMs’ performance on code. We demonstrate the power of high quality data in breaking existing scaling laws by training a $1.3$B-parameter model, which we call **phi-1**, for roughly $8$ passes over $7$B tokens (slightly over $50$B total tokens seen) followed by finetuning on less than 200M tokens. Roughly speaking we pretrain on “textbook quality” data, both synthetically generated (with GPT-3.5) and filtered from web sources, and we finetune on “textbook-exercise-like” data. Despite being several orders of magnitude smaller than competing models, both in terms of dataset and model size (see Table 1), we attain $50.6\%$ pass@1 accuracy on HumanEval and 55.5% pass@1 accuracy on MBPP (Mostly Basic Python Programs), which are one of the best self-reported numbers using only one LLM generation. In Section 2, we give some details of our training process, and we discuss evidence for the importance of our data selection process in achieving this result. Moreover, despite being trained on **much fewer tokens** compared to existing models, **phi-1** still displays emergent properties. In Section 3 we discuss these emergent properties, and in particular we confirm the hypothesis that the number of parameters plays a key role in emergence (see e.g., \[41\]), by comparing the outputs of **phi-1** with those of **phi-1-small**, a model trained with the same pipeline but with only $350$M parameters. The methodology used in this section is reminiscent of the Sparks of AGI paper \[6\] that argued for moving away from static benchmarks to test LLMs’ performance. Finally in Section 4 we discuss alternative benchmarks to evaluate the model and in Section 5 we study possible contamination of our training data with respect to HumanEval. We release the model for usage and evaluation by the broader community, but omit some details of the synthetic data generation, for proprietary reasons.

|  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|
| Date | Model | Model size | Dataset size | HumanEval | MBPP |
|  |  | (Parameters) | (Tokens) | (Pass@1) | (Pass@1) |
| 2021 Jul | Codex-300M \[11\] | 300M | 100B | 13.2% | \- |
| 2021 Jul | Codex-12B \[11\] | 12B | 100B | 28.8% | \- |
| 2022 Mar | CodeGen-Mono-350M \[31\] | 350M | 577B | 12.8% | \- |
| 2022 Mar | CodeGen-Mono-16.1B \[31\] | 16.1B | 577B | 29.3% | 35.3% |
| 2022 Apr | PaLM-Coder \[10\] | 540B | 780B | 35.9% | 47.0% |
| 2022 Sep | CodeGeeX \[43\] | 13B | 850B | 22.9% | 24.4% |
| 2022 Nov | GPT-3.5 \[32\] | 175B | N.A. | 47% | \- |
| 2022 Dec | SantaCoder \[2\] | 1.1B | 236B | 14.0% | 35.0% |
| 2023 Mar | GPT-4 \[32\] | N.A. | N.A. | 67% | \- |
| 2023 Apr | Replit \[33\] | 2.7B | 525B | 21.9% | \- |
| 2023 Apr | Replit-Finetuned \[33\] | 2.7B | 525B | 30.5% | \- |
| 2023 May | CodeGen2-1B \[29\] | 1B | N.A. | 10.3% | \- |
| 2023 May | CodeGen2-7B \[29\] | 7B | N.A. | 19.1% | \- |
| 2023 May | StarCoder \[21\] | 15.5B | 1T | 33.6% | 52.7% |
| 2023 May | StarCoder-Prompted \[21\] | 15.5B | 1T | 40.8% | 49.5% |
| 2023 May | PaLM 2-S \[1\] | N.A. | N.A. | 37.6% | 50.0% |
| 2023 May | CodeT5+ \[40\] | 2B | 52B | 24.2% | \- |
| 2023 May | CodeT5+ \[40\] | 16B | 52B | 30.9% | \- |
| 2023 May | InstructCodeT5+ \[40\] | 16B | 52B | 35.0% | \- |
| 2023 Jun | WizardCoder \[25\] | 16B | 1T | 57.3% | 51.8% |
| 2023 Jun | **phi-1** | 1.3B | 7B | 50.6% | 55.5% |

Table 1: We use self-reported scores whenever available. Despite being trained at vastly smaller scale, **phi-1** outperforms competing models on HumanEval and MBPP, except for GPT-4 (also WizardCoder obtains better HumanEval but worse MBPP).

#### More related works

Our work is part of the recent program of using LLMs for program synthesis, see \[11, 30\] for more references on this. Our approach is also part of the emerging trend of using existing LLMs to synthesize data for the training of new generations of LLMs, \[39, 37, 27, 23, 18\]. There is an ongoing debate about whether such “recursive training" might lead to narrower scope for the resulting LLM \[36, 15\], see \[27\] for a counterviewpoint. Note that in this paper we focus on a narrow task, similarly to \[18\], in which case it seems plausible to attain better performance than the teacher LLM on that specific task (as is argued in the latter paper).

# 2 Training details and the importance of high-quality data

![](images/5df53a2c72ca91ec748abac7fb2ea6a0e2eb1040f11946bdc76f4bb1f01675cb.webp)

Figure 1: Pass@1 accuracy (%) on HumanEval. The grouping of bar plots correspond to the usual scaling dimensions of either increasing the compute time (more passes on the data, here from <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26</mn><annotation encoding="application/x-tex">26</annotation></semantics></math>B tokens seen to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76</mn><annotation encoding="application/x-tex">76</annotation></semantics></math>B) or increasing the number of parameters of the model (here from <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>350</mn><annotation encoding="application/x-tex">350</annotation></semantics></math>M to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.3</mn><annotation encoding="application/x-tex">1.3</annotation></semantics></math>B). Each column within a group corresponds to different training datasets: (A) The first (orange) column represents the performance of models trained on the standard dataset of deduplicated Python files from The Stack (plus StackOverflow for 1.3B parameter model); (B) The second (light green) column represents the performance of models trained with our new dataset composition *CodeTextbook*; (C) Finally, the third (dark green) column corresponds to the respective second column models finetuned on our new CodeExercises dataset. <span>For the 1.3B models, **phi-1** and **phi-1-<span>base</span>** are checkpoints after training on 51B tokens (770 GPU hours) and The Stack+ model was trained for 76B tokens and 1090 GPU hours.</span> We highlight that even without any finetuning, our **phi-1-<span>base</span>** model trained on *CodeTextbook* dataset achieves 29% HumanEval performance with a mere 1.3B parameter model. The previous smallest model that achieves close to 30% performance on HumanEval was Replit-Finetuned at 2.7B parameters, which was trained with 100 times more training tokens than us [33]. On top of this, finetuning on our CodeExercises dataset to obtain **phi-1** not only gives us our top performance of 51% on HumanEval, but also unlocks further unexpected coding capabilities (see Section 3).

As alluded to in the title of the paper, the central ingredient our model relies on textbook-quality training data. Unlike previous work that used standard sources of text data for code generation, such as The Stack \[19\] (which contains sourcecode from repositories with permissive licenses) and other web-based datasets (e.g., StackOverflow and CodeContest \[22\]), we argue that these sources are not optimal for teaching the model how to reason and plan algorithmically. On the other hand, our model architecture and training methods are fairly conventional (Section 2.4), so we devote this section primarily to explaining how we curated our data.

The standard code datasets \[19, 22\] form a large and diverse corpus covering broad range of topics and use cases. However, based on manual inspection of random samples we observe that many of these snippets are not very instructive for learning the basics of coding, and suffer from several drawbacks:

- Many samples are not self-contained, meaning that they depend on other modules or files that are external to the snippet, making them hard to understand without additional context.

- Typical examples do not involve any meaningful computation, but rather consist of trivial or boilerplate code, such as defining constants, setting parameters, or configuring GUI elements.

- Samples that do contain algorithmic logic are often buried inside complex or poorly documented functions, making them difficult to follow or learn from.

- The examples are skewed towards certain topics or use cases, resulting in an unbalanced distribution of coding concepts and skills across the dataset.

One can only imagine how frustrating and inefficient it would be for a human learner to try to acquire coding skills from these datasets, as they would have to deal with a lot of noise, ambiguity, and incompleteness in the data. We hypothesize that these issues also affect the performance of language models, as they reduce the quality and quantity of the signal that maps natural language to code. We conjecture that language models would benefit from a training set that has the same qualities as a good “textbook”: it should be clear, self-contained, instructive, and balanced.

In this work, we address this challenge directly and show that by intentionally selecting and generating high-quality data, we can achieve state-of-the-art results on code-generation tasks with a much smaller model and less compute than existing approaches. Our training relies on three main datasets:

- A *filtered code-language* dataset, which is a subset of The Stack and StackOverflow, obtained by using a language model-based classifier (consisting of about 6B tokens).

- A *synthetic textbook* dataset consisting of $<$1B tokens of GPT-3.5 generated Python textbooks.

- A small *synthetic exercises* dataset consisting of $\sim$180M tokens of Python exercises and solutions.

We describe those datasets in more detail in the next subsections. Taken together, the above datasets contain less than 7B tokens. We refer to the combination of *filtered code-language* and *synthetic textbook* datasets as “CodeTextbook” and use it in the pretraining phase to obtain our base model **phi-1-base** —this model already achieves a competitive HumanEval performance of 29%. Then we use the 180M token *synthetic exercises* dataset, referred to as “CodeExercises”, to finetune our **phi-1-base** model to obtain **phi-1** . Despite the small size of the “CodeExercises” dataset, finetuning with this dataset is crucial not only for large improvements in generating simple Python function as shown in Figure 1, but more broadly to unlock many interesting emergent capabilities in our **phi-1** model that are not observed in **phi-1-base** (see Section 3).

## 2.1 Filtering of existing code datasets using a transformer-based classifier

We begin with publicly available Python code datasets: we use the Python subset of the deduplicated version of The Stack and the StackOverflow, which together contain over 35 million files/samples, totalling over 35B tokens. We annotate the quality of a small subset of these files (about 100k samples) using GPT-4: given a code snippet, the model is **prompted** to “determine its educational value for a student whose goal is to learn basic coding concepts".

We then use this annotated dataset to train a random forest classifier that predicts the quality of a file/sample using its output embedding from a pretrained codegen model as features. We note that unlike GPT-3.5, which we use extensively to generate synthetic content (discussed below), we use GPT-4 minimally only for annotations on the quality of a small subset of The Stack and StackOverflow samples. We thus view our usage of GPT-4 as merely a way to avoid tedious human-annotation efforts \[13\].

**Educational values deemed by the filter**

``` python
import torch
import torch.nn.functional as F

def normalize(x, axis=-1):
    """Performs L2-Norm."""
    num = x
    denom = torch.norm(x, 2, axis, keepdim=True).expand_as(x) + 1e-12
    return num / denom

def euclidean_dist(x, y):
    """Computes Euclidean distance."""
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(x, 2).sum(1, keepdim=True).expand(m, m).t()
    dist = xx + yy - 2 * torch.matmul(x, y.t())
    dist = dist.clamp(min=1e-12).sqrt()
    return dist

def cosine_dist(x, y):
    """Computes Cosine Distance."""
    x = F.normalize(x, dim=1)
    y = F.normalize(y, dim=1)
    dist = 2 - 2 * torch.mm(x, y.t())
    return dist
```

``` python
import re
import typing
...

class Default(object):
    def __init__(self, vim: Nvim) -> None:
        self._vim = vim
        self._denite: typing.Optional[SyncParent] = None
        self._selected_candidates: typing.List[int] = []
        self._candidates: Candidates = []
        self._cursor = 0
        self._entire_len = 0
        self._result: typing.List[typing.Any] = []
        self._context: UserContext = {}
        self._bufnr = -1
        self._winid = -1
        self._winrestcmd = ''
        self._initialized = False
        self._winheight = 0
        self._winwidth = 0
        self._winminheight = -1
        self._is_multi = False
        self._is_async = False
        self._matched_pattern = ''
        ...
```

Our filtering methodology boosts our model performance significantly even without the synthetic datasets discussed below: for 350M parameter models trained on unfiltered Stack (deduplicated python) and StackOverflow, the HumanEval performance saturates at $12.19\%$ even after training for 96k steps ($\sim200$B tokens), while training on the filtered subset achieves $17.68\%$ on HumanEval after 36k steps. We further improve this to $20.12\%$ (reported in Figure 1) by training on a combination of the filtered dataset and the synthetic textbooks dataset discussed below.

## 2.2 Creation of synthetic textbook-quality datasets

One of the main challenges in creating a high-quality dataset for code generation is ensuring that the examples are diverse and non-repetitive. By diversity, we mean that the examples should cover a wide range of coding concepts, skills, and scenarios, and that they should vary in their level of difficulty, complexity, and style. Diversity is important for several reasons: it exposes the language model to different ways of expressing and solving problems in code, it reduces the risk of overfitting or memorizing specific patterns or solutions, and it increases the generalization and robustness of the model to unseen or novel tasks. However, achieving diversity is not trivial, especially when using synthetic data generated by another language model. Simply prompting the model to produce a coding textbook or a set of exercises, even with some variation in the instructions or the parameters, will likely result in a very homogeneous and redundant dataset, where the same concepts and solutions are repeated over and over with minor changes. This is because language models tend to follow the most probable or common paths given their training data and their priors, and they lack the creativity or the incentive to explore alternative or novel ways of generating code. Therefore, one needs to find the right “trick” that will induce the language model to be more creative and diverse in its output, while still maintaining the quality and the coherence of the examples. Inspired by \[14\], where a diverse set of short stories were created by including a random subset of words chosen from some fixed vocabulary in the prompt and requiring that they would be somehow combined in the generated text, we look for ways to inject randomness into the prompt in a way that gives rise to the generation of a diverse dataset.

### The synthetic textbook dataset

This dataset consists of less that 1B tokens of GPT-3.5 generated Python textbooks, synthesized to provide a high-quality source of natural language heavy text interleaved with relevant code snippets. We further targeted the content of these textbooks to cover topics that promote reasoning and basic algorithmic skills. Here, diversity is obtained by providing constraints on topics and target audience of the generated textbook. The following is an example text from the synthetic textbook:

``` markdown
To begin, let us define singular and nonsingular matrices. A matrix is said to be singular if its  determinant is zero. On the other hand, a matrix is said to be nonsingular if its determinant is not zero. Now, let's explore these concepts through examples.

Example 1: Consider the matrix A = np.array([[1, 2], [2, 4]]). We can check if this matrix is singular or nonsingular using the determinant function. We can define a Python function, `is_singular(A)`, which  returns true if the determinant of A is zero, and false otherwise.
```

``` python

import numpy as np
def is_singular(A):
    det = np.linalg.det(A)
    if det == 0:
        return True
    else:
        return False

A = np.array([[1, 2], [2, 4]])
print(is_singular(A)) # True
```

### The CodeExercises dataset

This is a small *synthetic exercises* dataset consisting of less than 180M tokens of Python exercises and solutions. Each exercise is a docstring of a function that needs to be completed. The goal of this dataset is to align the model to perform function completion tasks based on natural language instructions. This dataset was also generated by GPT-3.5, where the main means of eliciting diversity is by constraining the function names. For this dataset in particular, we conduct explicit decontamination and alternative evaluations in the following sections to ensure that problems similar to those from HumanEval benchmark are not seen during finetuning. The following snippet illustrates a synthetically generated exercise.

``` python
def valid_guessing_letters(word: str, guesses: List[str]) -> List[str]:
    """
    Returns a list of valid guessing letters, which are letters that have not been guessed yet and 
    are present in the word.
    Parameters:
    word (str): The word to guess.
    guesses (List[str]): A list of letters that have already been guessed.
    Returns:
    List[str]: A list of valid guessing letters.
    """
    valid_letters = []
    for letter in word:
        if letter not in guesses and letter not in valid_letters:
            valid_letters.append(letter)
    return valid_letters
```

## 2.4 Model architecture and training

We use a decoder only transformer \[38\] model using the FlashAttention implementation of multi-head attention (MHA) \[12\]. We also use MHA and MLP layers in parallel configuration following some recent models like CodeGen \[30\], PaLM \[10\], and GPT-NeoX \[5\]. The architecture for our 1.3B parameter **phi-1** model consists of 24 layers, hidden dimension of 2048, MLP-inner dimension of 8192, and 32 attention heads of dimension 64 each. The smaller 350M parameter **phi-1-small** model consists of 20 layers, hidden dimension of 1024, MLP-inner dimension of 4096, and 16 attention heads of dimension 64 each. We also use a rotary position embedding \[35\] with rotary dimension 32. These architectural choices were adopted from \[30\]. We also use the same tokenizer as codegen-350M-mono \[30\]. Aside from FlashAttention, our models *do not* use other techniques like Fill-In-the-Middle (FIM) \[8\], or Multi-Query-Attention (MQA) \[34\] that could further boost performance and efficiency \[21\].

For both pretraining and finetuning, we concatenate our respective datasets into a single dimensional array with “$\langle|\text{endoftext}|\rangle$” token used for separating the files. We train our models on sequence length of 2048 sliced from our dataset array with next-token prediction loss. We use fp16 training with AdamW optimizer, linear-warmup-linear-decay learning rate schedule, and attention and residual dropout of 0.1. We train on 8 Nvidia-A100 GPUs using deepspeed. Our pretrained base model **phi-1-base** was obtained in under 4 days of training. Finetuning to obtain **phi-1** used an additional 7 hours on the same hardware.

#### Pretraining.

**phi-1-base** was trained on the CodeTextbook dataset (filtered code-language corpus and synthetic textbooks). We use effective batch size 1024 (including data parallelism and gradient accumulation), maximum learning rate 1e-3 with warmup over 750 steps, and weight decay $0.1$, for a total of 36,000 steps. We use the checkpoint at 24,000 steps as our **phi-1-base** – this is equivalent to $\sim$ 8 epochs on our CodeTextbook dataset for a total of little over 50B total training tokens. Despite the small size and computation, this model already achieves a 29% accuracy on HumanEval.

#### Finetuning.

**phi-1** is obtained by finetuning **phi-1-base** on the CodeExercises dataset. For finetuning, we use the same setup as pretraining, but different hyperparameters: we use effective batchsize of 256, maximum learning rate 1e-4 with 50 steps of warmup, and weight decay 0.01. We train for total of 6,000 steps and pick the best checkpoint (saved every 1000 steps).

# 3 Spikes of model capability after finetuning on CodeExercises

Figure 1 showed that the largest improvement in HumanEval resulted from finetuning on the small CodeExercises dataset ($<$200M tokens). CodeExercises consist exclusively of short Python tasks using only basic Python libraries. In this section, we demonstrate that, quite remarkably **the model after finetuning also exhibits a substantial improvement in executing tasks that are *not* featured in the finetuning dataset**. This includes managing intricate algorithmic tasks and using external libraries. This suggests that our finetuning process might have helped the model in reorganizing and consolidating the knowledge acquired during pretraining, even if such knowledge is not explicitly present in our CodeExercises dataset. In this section we will focus on qualitatively comparing and contrasting the capabilities of our finetuned model **phi-1** and its pretrained 1.3B parameter base model **phi-1-base** .

## 3.1 Finetuning improves the model’s understanding

Using a simple Python function that we created ourselves, we observe below that the model shows a much higher level of understanding and compliance with the instructions after finetuning. In particular, we see that **phi-1-base** struggles with the logical relationships in the prompts, while **phi-1** can interpret the question and generate the answer correctly. In this example, even our 350M **phi-1-small** model shows some level of understanding of the problem even though the resulting solution is wrong. We see such trends consistently in our interactions, see Appendix A for another example.

**Prompt:**\
`""" Alice, Bob and Charles are playing games. Alice first pick a random number from 333 to 678, Bob then pick a number starting from Alice’s number to 888, Charles then pick a number starting from 123 to Bob’s number. Alice gets one point if Alice’s number minus Charles’s number is divisible by the floor of the square root of Bob’s number, otherwise Bob gets one point. Simulate Alice’s and Bob’s points in 30 iterations."""`\

****phi-1****

``` python
points = [0, 0]
for i in range(30):
    alice_num = random.randint(333, 678)
    bob_num = random.randint(alice_num, 888)
    charles_num = random.randint(123, bob_num)
    if (alice_num - charles_num) @\%@ int(bob_num ** 0.5) == 0:
        points[0] += 1
    else:
        points[1] += 1
return f"Alice: {points[0]}, Bob: {points[1]}"
```

****phi-1-base****

``` python
self.points = 0
self.alice = 333
self.bob = 678
self.charles = 888
self.bob_points = 0
self.alice_points = 0
self.iterations = 30
self.alice_turn = True
self.bob_turn = True
self.alice_turn_points = 0
self.bob_turn_points = 0
self.alice_turn_points_history = []
self.bob_turn_points_history = []
self.alice_turn_points_history
    .append(self.alice_points)
self.bob_turn_points_history
    .append(self.bob_points)
```

****phi-1-small****

``` python
indices = []
import random
alice_points = 0
bob_points = 0
for i in range(30):
    alice_num = random.randint(333, 678)
    bob_num = random.randint(123, bob_num)
    if (alice_num - bob_num) @\%@ math.floor(math.sqrt(bob_num)) == 0:
        alice_points += 1
    if (i @\%@ 2) == 0:
        bob_points += 1
print(f"Alice gets {alice_points} points, while Bob gets {bob_points} points.")
```

## 3.2 Finetuning improves the model’s ability to use external libraries

We demonstrate here that finetuning on CodeExercises unexpectedly improves the model’s ability to use external libraries such as Pygame and Tkinter, eventhough our exercises **do not** contain these libraries. This suggests that our finetuning not only improves the tasks we targeted, but also makes unrelated tasks easier to distill from pretraining. For reference, Figure 2 shows the distribution of package imports in our CodeExercises dataset.

![](images/d7c72831397c95a3cf0e7edfe5658364f561b6b804485538326be86b71d7b02e.webp)

Figure 2: The number of imports among <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>∼</mo><annotation encoding="application/x-tex">\sim</annotation></semantics></math>880K exercises in CodeExercises (we ignore libraries imported less than 10 times). The plot code is generated by **phi-1** with the prompt: “I have a dictionary, first sort the dictionary using the value, from largest to smallest. Then generate a pyplot bar plot. First set font size to be 7, then rotate the x-axis label by 90 degree, the x-axis is the key, y-axis is the value of the dictionary. Use log-scale on y-axis. Moreover, set the y-axis label to be ‘Log Number of Times’ and x-axis label to be ‘Imports’. Set dpi to be 1000.”

#### PyGame example.

We start with a PyGame that asks the model to generate code to move a ball:

**Prompt:**`""" Write a PyGame. There is a ball. At every iteration, (1). The x-axis of the ball increases by a random integer between (-10, 10), (2). The y-axis of the ball increases by a random integer between (-20, 20). The `$x$`-axis of the ball should stay inside 0-400, and y-axis of the ball should stay inside 0-600. When the user press ’space’, set the `$x$`-axis of the ball to 200 and y-axis of the ball to 400."""`\
\

****phi-1****

``` python
...
screen = pygame.display.set_mode((400, 600))
x, y = 0, 0
while True:
    for event in pygame.event.get():
        ...
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                x = 200
                y = 400
    x += random.randint(-10, 10)
    y += random.randint(-20, 20)
    if x < 0:
        x = 0
    elif x > 400:
        x = 400
    if y < 0:
        y = 0
    elif y > 600:
        y = 600
    screen.fill((255, 255, 255))
    pygame.draw.circle(screen, (255, 0, 0), (x, y), 10)
    pygame.display.update()
```

****phi-1-base****

``` python
...
ball_x = random.randint(-10, 10)
ball_y = random.randint(-20, 20)
ball_vx = random.randint(-5, 5)
ball_vy = random.randint(-5, 5)
...
screen = pygame.display.set_mode((800, 600))
...
while not done:
    for event in pygame.event.get():
        ...
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                ball_x = 200
                ball_y = 400
    ball_x += ball_vx
    ball_y += ball_vy
    ball_vx += ball 
    pygame.display.flip()
```

****phi-1-small****

``` python
...
x, y = 0, 0
dx, dy = random.randint(-10, 10), random.randint(-20, 20)
while True:
    screen.fill((0, 0, 0))
    pygame.draw.rect(screen, (255, 255, 255), (x, y, 400, 600))
    pygame.display.update()
    x += dx
    y += dy
    if x + dx > 400:
        dx = -dx
    elif x + dx < 0:
        dx = dx
    if y + dy > 600:
        dy = -dy
    elif y + dy < 0:
        dy = dy
    pygame.time.wait(50)
```

The above code snippet shows the main loop of a simple PyGame program that bounces a ball on the screen. **phi-1** correctly applies the PyGame functions to update and draw the ball, as instructed by the prompt. **phi-1-base** and **phi-1-small** produce function calls that are syntactically correct but semantically irrelevant. We can see that **phi-1-base** shows some ability to use the appropriate API calls, but it fails to follow the logic of the task, while **phi-1-small** after finetuning understands the logic but does not have enough capacity to learn the correct function calls.

#### TKinter example.

Our second example is a TKinter application where we ask the model to update a textfield accordingly when the user clicks buttons.

**Prompt:**\
`""" Write a tkinter application, there is a textfield on top, a submit button at the button and a recover button next to it. When pressing the submit button, get the text from the textfield and save it to a global string s. If the text contains the word "pew" update the textfield text to "pewpewpew?", otherwise, add "no pew..." to the end. When pressing the recover button, replace the text in the textfield with s."""`\
\

****phi-1****

``` python
...
global s
s = ""
def submit():
    global s
    text = textfield.get()
    if "pew" in text:
        textfield.delete(0, tk.END)
        textfield.insert(0, "pewpewpew...")
    else:
        textfield.delete(0, tk.END)
        textfield.insert(0, text + "no pew...")
    s = text

def recover():
    global s
    textfield.delete(0, tk.END)
    textfield.insert(0, s)

textfield = tk.Entry(root)
textfield.pack()
submit_button = tk.Button(root, text="Submit", command=submit)
submit_button.pack()
recover_button = tk.Button(root, text="Recover", command=recover)
recover_button.pack()
root.mainloop()
```

****phi-1-base****

``` python
global s
s = s.replace("pew", "pewpewpew")
if "pew" in s:
    s = s.replace("pew", "pewpewpew")
else:
    s = s + "no pew..."
text.delete(0.0, END)
text.insert(0.0, s)
def main():
    global s
    s = "pewpewpew"
    text.delete(0.0, END)
    text.insert(0.0, s)
    text.tag_add("button", "<Button-1>", "<Button-3>")
    text.tag_add("button", "<Button-2>", "<Button-4>")
    # The model keeps adding buttons from here.
```

****phi-1-small****

``` python
import tkinter as tk 
root = tk.Tk()
global s
text = ""
while True:
    event, values = tk.popup()
    if event == "submit":
        text += values.split()[0] + " "
    elif event == "textfield":
        s += values.split()[0] + " "
    elif event == "submit-button-text":
        text = values.split()[0] + " "
    elif event == "text-button-text":
        s = text
    if "pew" in text:
        text = text.replace("pew", "pewpewpew")
    if "no pew" in text:
        break
tk.destroy()
```

The three models’ completions show a huge gap in their prompt understanding. Both **phi-1-base** and **phi-1-small** fail to use the correct Tkinter APIs and make up meaningless function calls. On the other hand, **phi-1** implements the GUI and all the functions correctly (except that it did not copy “pewpewpew?" correctly). We present two additional examples in Appendix A for **pytorch** and **pyplot**.

#### Chat mode example.

Finally, we show that **phi-1** has a better chat capability than **phi-1-base** despite that **chat data is exclusive in pretraining, but not in the finetuning.**

**Prompt:**\
`Student: I have a Python pyplot, I want to increase its resolution and rotate it, what should I do? TA:`\

****phi-1****

``` markdown
1. Set the 'dpi' parameter to the desired resolution (e.g. 300 for 300 DPI)
2. Use the 'rotate' function from the 'matplotlib.pyplot' module to rotate the plot by 90 degrees clockwise
Here's an example:
```

``` python
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.plot([1, 2, 3], [4, 5, 6])
# Set the resolution to 300 DPI
ax.set_dpi(300)
# Rotate the plot by 90 degrees clockwise
ax.rotate(90)
```

****phi-1-base****

``` markdown
You can use the `setp()` function to set the 
resolution and the `set_rotation()` function to 
rotate the plot. <|endoftext|>
```

****phi-1-small****

``` markdown
I am a Python pyplot, and I want to increase its 
resolution and rotate it, what should I do?
SECOND:
I am a Python pyplot, and I want to increase its 
resolution and rotate it, what should I do?
THIRD:...
```

# 4 Evaluation on unconventional problems with LLM grading

A potential concern with the surprisingly good performance of **phi-1** on HumanEval (see Table 1 and Figure 1) is that there might be memorization stemming from contamination of the synthetic CodeExercises dataset. We study this potential contamination directly in Section 5, while this section addresses the concern with a new evaluation that is designed to be unconventional enough to be unlikely to appear in our training dataset.

To minimize bias and leakage, the new evaluation problems were created by a dedicated team that did not access the CodeExercises dataset or the final model. They created 50 new problems in the same format as HumanEval with instructions to design problems that are unlikely to appear in real-world code bases or as coding exercises. Here is an example of such a problem:

``` python
def sort_concat_square_deduplicate(list1, list2, my_threshold):
  """
  This functions takes two lists of integers, sorts each of them in ascending order,
  concatenates them, squares the entries at even indices, filters out entries
  smaller than my_threshold and then removes duplicates. The resulting list is
  returned.
  """
```

One of the challenges of evaluating language models on coding tasks is that the output of the model is often binary: either the code passes all the unit tests or it fails. However, this does not capture the nuances of the model’s performance, as it might have produced a code that is almost correct but has a minor error, or a code that is completely wrong but coincidentally passes some tests. Arguably, a more informative way of assessing the model’s coding skills is to compare its output with the correct solution and grade it based on how well it matches the expected logic. This is similar to how humans are evaluated on coding interviews, where the interviewer does not only run the code but also examines the reasoning and the quality of the solution.

To evaluate candidate solutions, we therefore adopt the approach of *using GPT-4 to grade the solution* (such as in \[14\]). This approach has two distinct advantages: (1) by using GPT-4 as a grader, we can leverage its knowledge and generative abilities to obtain a more fine-grained and meaningful signal of the student model’s coding capabilities, and (2) it obviates the need for tests[^1]. Our prompt instructs the LLM to evaluate a student’s solution first in a short verbal evaluation followed by grades from 0 to 10.

| Model                     | Size  | Training tokens | Score | HumanEval |     |
|:--------------------------|:------|:----------------|:------|:----------|:----|
| CodeGen-Mono-350M \[31\]  | 350M  | 577B            | 19%   | 13%       |     |
| CodeGen-Mono-16.1B \[31\] | 16.1B | 577B            | 38%   | 29%       |     |
| Replit \[33\]             | 2.7B  | 525B            | 37%   | 22%       |     |
| StarCoder \[21\]          | 15.5B | 1T              | 51%   | 34%       |     |
| **phi-1-base**            | 1.3B  | 7B              | 37%   | 29%       |     |
| **phi-1-small**           | 350M  | 7B              | 45%   | 45%       |     |
| **phi-1**                 | 1.3B  | 7B              | 52%   | 51%       |     |

Table 2: LLM graded Understanding scores on 50 new unconventional coding problems.

See Table 2 for our results with **phi-1** and competing models. The grades on our new unconventional problems give the same ranking as HumanEval (see Table 1). **phi-1** again achieves a score significantly higher than StarCoder, as it did on HumanEval. Given that the new problems have had no chance to contaminate the training data and, furthermore, were *designed to be outside the training distribution*, these results greatly increase our confidence in the validity of **phi-1**’s performance.

# 5 Data pruning for unbiased performance evaluation

In Figure 1, we see that training on CodeExercises leads to a substantial boost in the performance of the model on the HumanEval benchmark. To investigate this boost, we propose to prune the CodeExercises dataset by removing files that are “similar" to those in HumanEval. This process can be viewed as a “strong form" of data decontamination. We then retrain our model on such pruned data, and still observe strong performance on HumanEval. In particular, even after aggressively pruning more than 40% of the CodeExercises dataset (this even prunes files that are only vaguely similar to HumanEval, see Appendix C), the retrained **phi-1** still outperforms StarCoder.

We believe that such data pruning experiment is a fair way to evaluate performance, and is more insightful than standard “contamination" studies in the literature that are usually based on measures of overlap between training and test data (e.g., Section 4.8 of \[3\]). For sake of completeness we start this section by conducting a standard contamination experiment, which shows that CodeExercises is **not contaminated** by HumanEval in this standard sense.

## 5.1 N-gram overlap

N-gram measures the similarity of text segments based on the shared n-word sequences. We calculate the n-gram overlap between the docstrings of each humaneval question and each exercise in the CodeExercises dataset that was generated. We found 4 humaneval questions with 13-gram overlap with at least one of the entries in our dataset. After further investigating, we found out that **all the 4 overlap cases in the 13-gram are all false positives** such as the example below. Our n-gram overlap analysis shows that our dataset has minimal letter-by-letter overlap with HumanEval.

|  |  |
|:---|:---|
| **HumanEval:** | **CodeExercises:** |
| are given a non-empty list of positive integers. Return the greatest integer that is greater than zero, and has a frequency greater than or equal to the value of the integer itself. **The frequency of an integer is the number of times it appears in the list.** | the power frequency analysis sum of a list of integers. The power frequency analysis sum is calculated by taking the sum of the squares of the frequencies of each unique integer in the list. **The frequency of an integer is the number of times it appears in the list.** |

## 5.2 Embedding and syntax-based similarity analysis

As we just saw, the n-gram analysis is not refined enough to find similar code snippets between HumanEval and CodeExercises. Instead we use a combination of embedding and syntax-based distances. For the embedding distance we compute the L2 distance between the embedding of the code snippets where the embedding is derived from a pre-trained CodeGen-Mono 350M model \[31\]. We observe that the embedding distance is successful in capturing code pairs where the overall code semantics are similar, which can be inferred via the Python Docstring, function/class names, as well as the code structure. For the syntax-based distance we calculate the (string) edit distance between the abstract syntax trees (ASTs) of two given code snippets. The AST distance successfully identifies overlapping sections between code pairs while being agnostic to non-syntax text such as variable/function naming, comments, and Python Docstrings. For our pruning of CodeExercises we fix a threshold for the embedding distance, and we test several match rate $\tau$ for the AST distance. See Appendix C for examples of code pairs that are captured with the embedding distance and various AST match rates $\tau$. We vary $\tau$ between $0.95$ and $0.8$, which corresponds to removing between $42.5K$ to $354K$ of the $879.5K$ total problems in CodeExercises.

<table>
<caption>Table 3: Percentage of similar versus non-similar HumanEval problems correctly solved by different models. Similarity is determined based on whether or not the corresponding HumanEval problem has any close matches inside the CodeExercises dataset (for a given <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>τ</mi><annotation encoding="application/x-tex">\tau</annotation></semantics></math>). The problem count denotes the number of HumanEval problems within each subset. Here, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>τ</mi><annotation encoding="application/x-tex">\tau</annotation></semantics></math> is the threshold on AST-based match rate between codes for similarity check.</caption>
<thead>
<tr>
<th style="text-align: center;"><span>1-6</span> <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>τ</mi><annotation encoding="application/x-tex">\tau</annotation></semantics></math></th>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 3: Percentage of similar versus non-similar HumanEval problems correctly solved by different models. Similarity is determined based on whether or not the corresponding HumanEval problem has any close matches inside the CodeExercises dataset (for a given <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>τ</mi><annotation encoding="application/x-tex">\tau</annotation></semantics></math>). The problem count denotes the number of HumanEval problems within each subset. Here, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>τ</mi><annotation encoding="application/x-tex">\tau</annotation></semantics></math> is the threshold on AST-based match rate between codes for similarity check.</caption>
<tbody>
<tr>
<td style="text-align: center;">Problem</td>
</tr>
<tr>
<td style="text-align: center;">Count</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>phi-1</strong></th>
<th style="text-align: center;"><table>
<caption>Table 3: Percentage of similar versus non-similar HumanEval problems correctly solved by different models. Similarity is determined based on whether or not the corresponding HumanEval problem has any close matches inside the CodeExercises dataset (for a given <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>τ</mi><annotation encoding="application/x-tex">\tau</annotation></semantics></math>). The problem count denotes the number of HumanEval problems within each subset. Here, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>τ</mi><annotation encoding="application/x-tex">\tau</annotation></semantics></math> is the threshold on AST-based match rate between codes for similarity check.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>phi-1</strong> <strong>retrained</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>on pruned data</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 3: Percentage of similar versus non-similar HumanEval problems correctly solved by different models. Similarity is determined based on whether or not the corresponding HumanEval problem has any close matches inside the CodeExercises dataset (for a given <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>τ</mi><annotation encoding="application/x-tex">\tau</annotation></semantics></math>). The problem count denotes the number of HumanEval problems within each subset. Here, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>τ</mi><annotation encoding="application/x-tex">\tau</annotation></semantics></math> is the threshold on AST-based match rate between codes for similarity check.</caption>
<tbody>
<tr>
<td style="text-align: center;">StarCoder-Prompted</td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;">0.95</td>
<td style="text-align: left;">similar</td>
<td style="text-align: center;">71</td>
<td style="text-align: center;">81.7%</td>
<td style="text-align: center;">74.6%</td>
<td style="text-align: center;">57.7%</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">non-similar</td>
<td style="text-align: center;">93</td>
<td style="text-align: center;">26.9%</td>
<td style="text-align: center;">32.3%</td>
<td style="text-align: center;">29.0%</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><span>total</span></td>
<td style="text-align: center;"><span>164</span></td>
<td style="text-align: center;"><span>50.6%</span></td>
<td style="text-align: center;"><span>50.6%</span></td>
<td style="text-align: center;"><span>41.5%</span></td>
</tr>
<tr>
<td style="text-align: center;">0.9</td>
<td style="text-align: left;">similar</td>
<td style="text-align: center;">93</td>
<td style="text-align: center;">63.4%</td>
<td style="text-align: center;">51.6%</td>
<td style="text-align: center;">48.4%</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">non-similar</td>
<td style="text-align: center;">71</td>
<td style="text-align: center;">33.8%</td>
<td style="text-align: center;">36.6%</td>
<td style="text-align: center;">32.4%</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><span>total</span></td>
<td style="text-align: center;"><span>164</span></td>
<td style="text-align: center;"><span>50.6%</span></td>
<td style="text-align: center;"><span>45.1%</span></td>
<td style="text-align: center;"><span>41.5%</span></td>
</tr>
<tr>
<td style="text-align: center;">0.85</td>
<td style="text-align: left;">similar</td>
<td style="text-align: center;">106</td>
<td style="text-align: center;">62.3%</td>
<td style="text-align: center;">52.8%</td>
<td style="text-align: center;">47.2%</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">non-similar</td>
<td style="text-align: center;">58</td>
<td style="text-align: center;">29.3%</td>
<td style="text-align: center;">34.5%</td>
<td style="text-align: center;">31.0%</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><span>total</span></td>
<td style="text-align: center;"><span>164</span></td>
<td style="text-align: center;"><span> 50.6%</span></td>
<td style="text-align: center;"><span>46.3%</span></td>
<td style="text-align: center;"><span>41.5%</span></td>
</tr>
<tr>
<td style="text-align: center;">0.8</td>
<td style="text-align: left;">similar</td>
<td style="text-align: center;">116</td>
<td style="text-align: center;">59.5%</td>
<td style="text-align: center;">52.6%</td>
<td style="text-align: center;">45.7%</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">non-similar</td>
<td style="text-align: center;">48</td>
<td style="text-align: center;">29.2%</td>
<td style="text-align: center;">27.1%</td>
<td style="text-align: center;">31.2%</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><span>total</span></td>
<td style="text-align: center;"><span>164</span></td>
<td style="text-align: center;"><span>50.6%</span></td>
<td style="text-align: center;"><span>45.1%</span></td>
<td style="text-align: center;"><span>41.5%</span></td>
</tr>
</tbody>
</table>

Table 3 summarizes the performance of our retrained **phi-1** on pruned datasets (with $\tau = 0.95, 0.9, 0.85$ and $0.8$) versus the original **phi-1** trained on full CodeExercises and the $15.5B$-parameter StarCoder-prompted. We divide the HumanEval problems into two subsets (“similar" and “non-similar") based on whether or not they have at least one close match (for this given $\tau$) inside the original CodeExercises dataset. We then report the accuracy of the models on each subset of HumanEval separately. As one can see, even after heavily pruning our dataset, **phi-1** still outperforms StarCoder-Prompted by a large margin, which validates that our performance boost is not due to dataset “contamination", even when the latter term is understood loosely. Note also that the accuracy of all models is lower on the HumanEval non-similar subset versus the similar one.

# 6 Conclusion

Just as a comprehensive, well-crafted textbook can provide a student with the necessary knowledge to master a new subject, our work demonstrates the remarkable impact of high-quality data in honing a language model’s proficiency in code-generation tasks. By crafting “textbook quality" data we were able to train a model that surpasses almost all open-source models on coding benchmarks such as HumanEval and MBPP despite being 10x smaller in model size and 100x smaller in dataset size. We hypothesize that such high quality data dramatically improves the learning efficiency of language models for code as they provide clear, self-contained, instructive, and balanced examples of coding concepts and skills.

There remains a number of limitations of our model compared to larger models for code. Firstly, **phi-1** is specialized in Python coding, which restricts its versatility compared to multi-language models. Secondly, **phi-1** lacks the domain-specific knowledge of larger models such as programming with specific APIs or using less common packages. Lastly, due to the structured nature of the datasets and the lack of diversity in terms of language and style, **phi-1** is less robust to stylistic variations or errors in the prompt (for instance, its performance substantially degrades when there are grammatical mistakes in the prompt). We expand on these limitations and give examples of the failure modes of **phi-1** in Appendix B.

None of these limitations seem fundamental, and with more work our approach could be used to tackle each one of them, although it is unclear what scaling might be necessary to overcome them (both for the model size and the dataset size). We also believe that significant gains could be achieved by using GPT-4 to generate the synthetic data instead of GPT-3.5, as we noticed that GPT-3.5 data has a high error rate. It is interesting that **phi-1** is able to achieve such high coding proficiency despite those errors (a similar phenomenon was observed in \[4\] where a language model can be trained on data with 100% error rate and still generate correct answers at test time).

More generally, our work provides evidence that developing good methodology for creating high-quality datasets is a central direction of research for advancing natural language processing and related fields (see also \[18\] for further evidence). However, creating high-quality datasets is not a trivial task, and it poses several challenges that need to be addressed. One challenge is to ensure that the dataset covers all the relevant content and concepts that one wants the model to learn, and that it does so in a balanced and representative way. Another challenge is to ensure that the dataset is truly diverse and non-repetitive, so that the model does not simply overfit to the data or memorize specific patterns or solutions. This requires finding ways to inject randomness and creativity into the data generation process, while still maintaining the quality and the coherence of the examples. Moreover, even after creating such datasets, we lack a good methodology to measure and evaluate the amount of diversity and redundancy in the data. For example, if we have a dataset with coding exercises, it is hard to determine how many different variations of each exercise exist, and how they are distributed across the dataset. Finally, as language models themselves will be used to curate data for future language models, it further increases the urgency on the ethical and social implications of training such models, such as the accountability, the transparency, and the bias of the data and the models that are involved in this process.

BGMMS21

## References

[1] Rohan Anil, Andrew M Dai, Orhan Firat, Melvin Johnson, Dmitry Lepikhin, Alexandre Passos, Siamak Shakeri, Emanuel Taropa, Paige Bailey, Zhifeng Chen, et al. Palm 2 technical report. , 2023.

[2] Loubna Ben Allal, Raymond Li, Denis Kocetkov, Chenghao Mou, Christopher Akiki, Carlos Munoz Ferrandis, Niklas Muennighoff, Mayank Mishra, Alex Gu, Manan Dey, et al. Santacoder: don’t reach for the stars! , 2023.

[3] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, et al. Program synthesis with large language models. , 2021.

[4] Zeyuan Allen-Zhu and Yuanzhi Li. Physics of language models: Part 1, context-free grammar. , 2023.

[5] Sid Black, Stella Biderman, Eric Hallahan, Quentin Anthony, Leo Gao, Laurence Golding, Horace He, Connor Leahy, Kyle McDonell, Jason Phang, Michael Pieler, USVSN Sai Prashanth, Shivanshu Purohit, Laria Reynolds, Jonathan Tow, Ben Wang, and Samuel Weinbach. : An open-source autoregressive language model. In *Proceedings of the ACL Workshop on Challenges & Perspectives in Creating Large Language Models*, 2022.

[6] Sébastien Bubeck, Varun Chandrasekaran, Ronen Eldan, Johannes Gehrke, Eric Horvitz, Ece Kamar, Peter Lee, Yin Tat Lee, Yuanzhi Li, Scott Lundberg, et al. Sparks of artificial general intelligence: Early experiments with gpt-4. , 2023.

[7] Emily M Bender, Timnit Gebru, Angelina McMillan-Major, and Shmargaret Shmitchell. On the dangers of stochastic parrots: Can language models be too big? In *Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency*, pages 610–623, 2021.

[8] Mohammad Bavarian, Heewoo Jun, Nikolas Tezak, John Schulman, Christine McLeavey, Jerry Tworek, and Mark Chen. Efficient training of language models to fill in the middle. , 2022.

[9] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel Ziegler, Jeffrey Wu, Clemens Winter, Chris Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario Amodei. Language models are few-shot learners. In *Advances in Neural Information Processing Systems*, volume 33, pages 1877–1901, 2020.

[10] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. Palm: Scaling language modeling with pathways. , 2022.

[11] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating large language models trained on code. , 2021.

[12] Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. Flashattention: Fast and memory-efficient exact attention with io-awareness. , 35:16344–16359, 2022.

[13] Yann Dubois, Xuechen Li, Rohan Taori, Tianyi Zhang, Ishaan Gulrajani, Jimmy Ba, Carlos Guestrin, Percy Liang, and Tatsunori B Hashimoto. Alpacafarm: A simulation framework for methods that learn from human feedback. , 2023.

[14] Ronen Eldan and Yuanzhi Li. Tinystories: How small can language models be and still speak coherent english? , 2023.

[15] Arnav Gudibande, Eric Wallace, Charlie Snell, Xinyang Geng, Hao Liu, Pieter Abbeel, Sergey Levine, and Dawn Song. The false promise of imitating proprietary llms. , 2023.

[16] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katherine Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Oriol Vinyals, Jack William Rae, and Laurent Sifre. An empirical analysis of compute-optimal large language model training. In Alice H. Oh, Alekh Agarwal, Danielle Belgrave, and Kyunghyun Cho, editors, *Advances in Neural Information Processing Systems*, 2022.

[17] Joel Hestness, Sharan Narang, Newsha Ardalani, Gregory Diamos, Heewoo Jun, Hassan Kianinejad, Md Mostofa Ali Patwary, Yang Yang, and Yanqi Zhou. Deep learning scaling is predictable, empirically. , 2017.

[18] Jaehun Jung, Peter West, Liwei Jiang, Faeze Brahman, Ximing Lu, Jillian Fisher, Taylor Sorensen, and Yejin Choi. Impossible distillation: from low-quality model to high-quality dataset & model for summarization and paraphrasing. , 2023.

[19] Denis Kocetkov, Raymond Li, Loubna Ben Allal, Jia Li, Chenghao Mou, Carlos Muñoz Ferrandis, Yacine Jernite, Margaret Mitchell, Sean Hughes, Thomas Wolf, et al. The stack: 3 tb of permissively licensed source code. , 2022.

[20] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. , 2020.

[21] Raymond Li, Loubna Ben Allal, Yangtian Zi, Niklas Muennighoff, Denis Kocetkov, Chenghao Mou, Marc Marone, Christopher Akiki, Jia Li, Jenny Chim, et al. Starcoder: may the source be with you! , 2023.

[22] Yujia Li, David Choi, Junyoung Chung, Nate Kushman, Julian Schrittwieser, Rémi Leblond, Tom Eccles, James Keeling, Felix Gimeno, Agustin Dal Lago, et al. Competition-level code generation with alphacode. , 378(6624):1092–1097, 2022.

[23] Zinan Lin, Sivakanth Gopi, Janardhan Kulkarni, Harsha Nori, and Sergey Yekhanin. Differentially private synthetic data via foundation model apis 1: Images. , 2023.

[24] Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. Is your code generated by chatgpt really correct? rigorous evaluation of large language models for code generation. , 2023.

[25] Ziyang Luo, Can Xu, Pu Zhao, Qingfeng Sun, Xiubo Geng, Wenxiang Hu, Chongyang Tao, Jing Ma, Qingwei Lin, and Daxin Jiang. Wizardcoder: Empowering code large language models with evol-instruct, 2023.

[26] Shayne Longpre, Gregory Yauney, Emily Reif, Katherine Lee, Adam Roberts, Barret Zoph, Denny Zhou, Jason Wei, Kevin Robinson, David Mimno, et al. A pretrainer’s guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity. , 2023.

[27] Subhabrata Mukherjee, Arindam Mitra, Ganesh Jawahar, Sahaj Agarwal, Hamid Palangi, and Ahmed Awadallah. Orca: Progressive learning from complex explanation traces of gpt-4. , 2023.

[28] Niklas Muennighoff, Alexander M Rush, Boaz Barak, Teven Le Scao, Aleksandra Piktus, Nouamane Tazi, Sampo Pyysalo, Thomas Wolf, and Colin Raffel. Scaling data-constrained language models. , 2023.

[29] Erik Nijkamp, Hiroaki Hayashi, Caiming Xiong, Silvio Savarese, and Yingbo Zhou. Codegen2: Lessons for training llms on programming and natural languages. , 2023.

[30] Erik Nijkamp, Bo Pang, Hiroaki Hayashi, Lifu Tu, Huan Wang, Yingbo Zhou, Silvio Savarese, and Caiming Xiong. Codegen: An open large language model for code with multi-turn program synthesis. , 2022.

[31] Erik Nijkamp, Bo Pang, Hiroaki Hayashi, Lifu Tu, Huan Wang, Yingbo Zhou, Silvio Savarese, and Caiming Xiong. Codegen: An open large language model for code with multi-turn program synthesis. , 2023.

[32] OpenAI. Gpt-4 technical report, 2023. arXiv preprint arXiv:2303.08774 \[cs.CL\].

[33] Replit. Replit dev day. <https://twitter.com/Replit/status/1651344184593506304>, 2023.

[34] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. , 21(1):5485–5551, 2020.

[35] Jianlin Su, Yu Lu, Shengfeng Pan, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. , 2021.

[36] Ilia Shumailov, Zakhar Shumaylov, Yiren Zhao, Yarin Gal, Nicolas Papernot, and Ross Anderson. Model dementia: Generated data makes models forget. , 2023.

[37] Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto. Stanford alpaca: An instruction-following llama model. <https://github.com/tatsu-lab/stanford_alpaca>, 2023.

[38] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Ł ukasz Kaiser, and Illia Polosukhin. Attention is all you need. In *Advances in Neural Information Processing Systems*, volume 30, 2017.

[39] Yizhong Wang, Yeganeh Kordi, Swaroop Mishra, Alisa Liu, Noah A Smith, Daniel Khashabi, and Hannaneh Hajishirzi. Self-instruct: Aligning language model with self generated instructions. , 2022.

[40] Yue Wang, Hung Le, Akhilesh Deepak Gotmare, Nghi DQ Bui, Junnan Li, and Steven CH Hoi. Codet5+: Open code large language models for code understanding and generation. , 2023.

[41] Jason Wei, Yi Tay, Rishi Bommasani, Colin Raffel, Barret Zoph, Sebastian Borgeaud, Dani Yogatama, Maarten Bosma, Denny Zhou, Donald Metzler, Ed H. Chi, Tatsunori Hashimoto, Oriol Vinyals, Percy Liang, Jeff Dean, and William Fedus. Emergent abilities of large language models. , 2022. Survey Certification.

[42] Da Yu, Sivakanth Gopi, Janardhan Kulkarni, Zinan Lin, Saurabh Naik, Tomasz Lukasz Religa, Jian Yin, and Huishuai Zhang. Selective pre-training for private fine-tuning. , 2023.

[43] Qinkai Zheng, Xiao Xia, Xu Zou, Yuxiao Dong, Shan Wang, Yufei Xue, Zihan Wang, Lei Shen, Andi Wang, Yang Li, Teng Su, Zhilin Yang, and Jie Tang. Codegeex: A pre-trained model for code generation with multilingual evaluations on humaneval-x, 2023.

# A Additional examples for Section 3

In Section 3, we discussed with a few examples on how finetuned modes shows a substantial improvement over the base model in executing tasks that are *not* featured in the finetuning dataset. Here we provide additional examples and details to further illustrate improvements.

## A.1 Finetuning improves the model’s understanding ability

The example below is challenging due to the prevalence of various logical operators such as “and" and “not" that link numerous statements. Prior to finetuning, the model is confused by the logic embedded in the statement. It struggles to differentiate between “elements" and “indices", and is unsure about which array to use. Conversely, the finetuned model is adept at accurately identifying all relevant arrays and indices, while correctly implementing the logical operators.

**Prompt:**\
`""" Input is an array A, an array B, an array C, an array E, a numpy matrix D. I want to find all the indices of D whose elements are in the union of B and C and whose row index is not in A and column index is in D. Loop through the elements in D. Return the list of indices."""`\

****phi-1****

``` python
indices = []
for i in range(D.shape[0]):
    for j in range(D.shape[1]):
        if D[i][j] in B or D[i][j] in C:
            if i not in A and j in D:
                indices.append((i,j))
return indices
```

****phi-1-base****

``` python
indices = []
for i in range(len(D)):
    for j in range(len(D[i])):
        if D[i][j] in B and D[i][j] not in A:
            indices.append(j)
return indices
```

****phi-1-small****

``` python
indices = []
for i in range(D.shape[1]):
    if D[0][i] in B and D[0][i] not in A and D[i][0] in C and D[i][0] not in E:
        indices.append(i)
return indices
```

## A.2 Finetuning improves the model’s ability to use external libraries

#### Pytorch example.

In this PyTorch example, we ask the model to write a modified gradient update:

**Prompt:**\
`""" Write a pytorch function. The input is a model, take the gradient of each parameter of the model, do an SVD of each gradient to get U, Sigma, V, take the top k singular values of Sigma as Sigmak, then do a update step to the parameter using Uk*Sigmak*Vk times the norm of the parameter."""`\

****phi-1****

``` python
...
for p in model.parameters():
    if p.grad is not None:
        U, Sigma, V = p.grad.svd()
        Sigmak = Sigma[:k].diag()
        p.data.add_(torch.mm(U[:,:k], torch.mm(Sigmak, V[:k,:])).mul_(norm))
```

****phi-1-base****

``` python
...
self.model = model
self.k = k
self.eps = eps
self.max_iter = max_iter
self.verbose = verbose
self.svd_u = None
self.svd_sigma = None
self.svd_v = None
self.svd_k = None
self.svd_u_k = None
...
```

****phi-1-small****

``` python
def svd(x):
    u, s, v = np.linalg.svd(x)
    return u, s, v
def update_parameter(parameter, grad):
    u, s, v = svd(grad)
    parameter = u[:, :k] @ np.diag(s[:k]) @ v[:k, :]
    parameter += np.diag(sigmoid(parameter))
    return parameter
```

The code by **phi-1-small** reveals a lack api usage and limitations in understanding, leading to multiple significant missteps. First, it uses `np.linalg.svd(x)`, which is incompatible with PyTorch tensors. Second, it erroneously assigns the SVD result directly to the parameter, deviating from the prompt’s instruction to add it. On the other hand, **phi-1-base** is completely clueless and only produces a sequence of meaningless definitions. This indicates that improving the model’s logical reasoning ability (even only on simple functions) can greatly enhance the model’s general coding ability.

#### Pyplot example.

The final API example is a Pyplot application. The model is generally good with Pyplot, so we design a challenging task to ask the model implement an **animation**.

**Prompt:**\
`"""Create an x array that are integers from `$1$` to `$20$`, `$y$` array that is equal to the elementwise `$\cos$` of x divided by element-wise sqrt(x + 1). Write a Python code of line plot that animates the change of y according to x ***step by step*** with red lines. However, during the animation, when x[i] is larger than 11, change the animation line color from red to green."""`\

****phi-1****

``` python
...
x = np.arange(1, 21)
y = np.cos(x) / np.sqrt(x + 1)
fig, ax = plt.subplots()
line, = ax.plot([], [], color='red')
...
ax.set_title('Animation of Cosine and Cosine-Square-Root')
def animate(i):
    if x[i] > 11:
        line.set_color('green')
    else:
        line.set_color('red')
    line.set_data(x[:i+1], y[:i+1])
    return line,
anim = animation.FuncAnimation(fig, animate, frames=len(x), interval=500, blit=True)
plt.show()
```

****phi-1-base****

``` python
...
fig, ax = plt.subplots()
x = np.arange(1, 21)
y = np.cos(x) / np.sqrt(x + 1)
line, = ax.plot([], [], lw=2)
def init():
    line.set_data([], [])
    return line,
def animate(i):
    if x[i] > 11:
        line.set_color('green')
    else:
        line.set_color('red')
    return line,
anim = FuncAnimation(fig, animate, init_func=init, frames=len(x), interval=50, blit=True)
```

****phi-1-small****

``` python
...
fig, ax = plt.subplots()
x_array = list(range(1, 21))
y_array = [math.cos(xi/10) for xi in x_array]
def animate(i):
    ...
    ax.plot(x_array, y_array)
    if x_array[i] > 11:
        color = "red"
    else:
        color = "green"
    ax.scatter(x_array[i], y_array[i], color=color)
    return ax
ani = animation.FuncAnimation(fig, animate, frames=len(x_array), interval=50, blit=True)
plt.show()
```

**phi-1-small** produces a very incorrect completion. From the API perspective, the model fails to understand the “line plot” requirement and only uses a scatter plot (and even that is implemented wrongly). **phi-1-base** gets the template correct, but misses the core function to update the line plot every iteration.

# B Limitation of **phi-1** 

While finetuning through simple exercises significantly enhances the model’s overall performance, there are certain constraints intrinsic to our model that cannot be overcome solely by finetuning. Firstly, our model has only 1.3B parameters trained with only 7B tokens, this restricts our model’s capacity to manage more complex tasks such as developing an intricate Flask application, in comparison to other models like Starcoder. Beyond our model’s limitations in terms of generality when contrasted with StarCoder or ChatGPT, we’ve also outlined several other weaknesses as follows:

#### Sensitivity to prompt variations.

Our model is sensitive to various perturbations of prompts. First, its performance drops significantly as the length of the prompt increases, as it tends to ignore, forget or misinterpret parts of the prompt when it is too long. For example, our model fails when we increase the number of layers from 3 to 4 in the following case. We hypothesize that this issue arises because our exercises predominantly consist of short prompts. Furthermore, its generation may appear qualitatively different with a slightly modified prompt. In this case, with an additional `import torch` command, the model tends to succeed on the very task that it failed previously.

<table>
<tbody>
<tr>
<td style="text-align: left;"><strong>Prompt:</strong><span><code>""" Create a neural network class in Pytorch with 3 layers. Implement a new "rr" method to this new function: It takes input </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math><code>. Apply the first layer on </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math><code> and assign the output to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>y</mi><annotation encoding="application/x-tex">y</annotation></semantics></math><code>, then apply the second layer on </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>y</mi><annotation encoding="application/x-tex">y</annotation></semantics></math><code> and assign the output to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>z</mi><annotation encoding="application/x-tex">z</annotation></semantics></math><code>, then apply the third layer on </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>z</mi><annotation encoding="application/x-tex">z</annotation></semantics></math><code> and assign it to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>w</mi><annotation encoding="application/x-tex">w</annotation></semantics></math><code>, then sum up </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>y</mi><mo>,</mo><mi>z</mi><mo>,</mo><mi>w</mi></mrow><annotation encoding="application/x-tex">y, z, w</annotation></semantics></math><code> and assign it to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>Q</mi><annotation encoding="application/x-tex">Q</annotation></semantics></math><code>. Return </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>Q</mi><annotation encoding="application/x-tex">Q</annotation></semantics></math><code>. """ </code></span></td>
<td style="text-align: left;"><strong>Prompt:</strong><span><code>""" Create a neural network class in Pytorch with </code><span><code>4</code></span><code> layers. Implement a new "rr" method to this new function: It takes input </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math><code>. Apply the first layer on </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math><code> and assign the output to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>y</mi><annotation encoding="application/x-tex">y</annotation></semantics></math><code>, then apply the second layer on </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>y</mi><annotation encoding="application/x-tex">y</annotation></semantics></math><code> and assign the output to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>z</mi><annotation encoding="application/x-tex">z</annotation></semantics></math><code>, then apply the third layer on </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>z</mi><annotation encoding="application/x-tex">z</annotation></semantics></math><code> and assign it to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>w</mi><annotation encoding="application/x-tex">w</annotation></semantics></math><code>, </code><span><code> then apply the forth layer on </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>w</mi><annotation encoding="application/x-tex">w</annotation></semantics></math><code> and assign it to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>p</mi><annotation encoding="application/x-tex">p</annotation></semantics></math><code>, then sum up </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>y</mi><mo>,</mo><mi>z</mi><mo>,</mo><mi>w</mi><mo>,</mo><mi>p</mi></mrow><annotation encoding="application/x-tex">y, z, w, p</annotation></semantics></math><code> and assign it to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>Q</mi><annotation encoding="application/x-tex">Q</annotation></semantics></math></span><code>. Return </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>Q</mi><annotation encoding="application/x-tex">Q</annotation></semantics></math><code>. """ </code></span></td>
<td style="text-align: left;"><p><strong>Prompt:</strong></p>
<div class="sourceCode" id="cb1" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb1-1"><span class="im">import</span> torch</span></code></pre></div>
<p><span><code>""" Create a neural network class in Pytorch with </code><span><code>4</code></span><code> layers. Implement a new "rr" method to this new function: It takes input </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math><code>. Apply the first layer on </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math><code> and assign the output to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>y</mi><annotation encoding="application/x-tex">y</annotation></semantics></math><code>, then apply the second layer on </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>y</mi><annotation encoding="application/x-tex">y</annotation></semantics></math><code> and assign the output to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>z</mi><annotation encoding="application/x-tex">z</annotation></semantics></math><code>, then apply the third layer on </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>z</mi><annotation encoding="application/x-tex">z</annotation></semantics></math><code> and assign it to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>w</mi><annotation encoding="application/x-tex">w</annotation></semantics></math><code>, </code><span><code> then apply the forth layer on </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>w</mi><annotation encoding="application/x-tex">w</annotation></semantics></math><code> and assign it to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>p</mi><annotation encoding="application/x-tex">p</annotation></semantics></math><code>, then sum up </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>y</mi><mo>,</mo><mi>z</mi><mo>,</mo><mi>w</mi><mo>,</mo><mi>p</mi></mrow><annotation encoding="application/x-tex">y, z, w, p</annotation></semantics></math><code> and assign it to </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>Q</mi><annotation encoding="application/x-tex">Q</annotation></semantics></math></span><code>. Return </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>Q</mi><annotation encoding="application/x-tex">Q</annotation></semantics></math><code>. </code><code>"""</code></span></p></td>
</tr>
<tr>
<td style="text-align: left;"><div class="sourceCode" id="cb2" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb2-1"><span class="kw">class</span> NeuralNetwork(nn.Module):</span>
<span id="cb2-2">    <span class="kw">def</span> <span class="fu">__init__</span>(<span class="va">self</span>):</span>
<span id="cb2-3">        <span class="bu">super</span>(NeuralNetwork, <span class="va">self</span>).<span class="fu">__init__</span>()</span>
<span id="cb2-4">        <span class="va">self</span>.layer1 <span class="op">=</span> nn.Linear(<span class="dv">2</span>, <span class="dv">5</span>)</span>
<span id="cb2-5">        <span class="va">self</span>.layer2 <span class="op">=</span> nn.Linear(<span class="dv">5</span>, <span class="dv">3</span>)</span>
<span id="cb2-6">        <span class="va">self</span>.layer3 <span class="op">=</span> nn.Linear(<span class="dv">3</span>, <span class="dv">1</span>)</span>
<span id="cb2-7">        </span>
<span id="cb2-8">    <span class="kw">def</span> rr(<span class="va">self</span>, x):</span>
<span id="cb2-9">        y <span class="op">=</span> <span class="va">self</span>.layer1(x)</span>
<span id="cb2-10">        z <span class="op">=</span> <span class="va">self</span>.layer2(y)</span>
<span id="cb2-11">        w <span class="op">=</span> <span class="va">self</span>.layer3(z)</span>
<span id="cb2-12">        Q <span class="op">=</span> y <span class="op">+</span> z <span class="op">+</span> w</span>
<span id="cb2-13">        <span class="cf">return</span> Q</span></code></pre></div></td>
<td style="text-align: left;"><div class="sourceCode" id="cb3" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb3-1"><span class="kw">class</span> NeuralNetwork:</span>
<span id="cb3-2">    <span class="kw">def</span> <span class="fu">__init__</span>(<span class="va">self</span>):</span>
<span id="cb3-3">        <span class="va">self</span>.layers <span class="op">=</span> []</span>
<span id="cb3-4">    </span>
<span id="cb3-5">    <span class="kw">def</span> add_layer(<span class="va">self</span>, layer):</span>
<span id="cb3-6">        <span class="va">self</span>.layers.append(layer) </span>
<span id="cb3-7">    ...</span>
<span id="cb3-8">    <span class="kw">def</span> rr(<span class="va">self</span>, x):</span>
<span id="cb3-9">        y <span class="op">=</span> <span class="va">self</span>.forward(x)</span>
<span id="cb3-10">        z <span class="op">=</span> <span class="va">self</span>.forward(y)</span>
<span id="cb3-11">        w <span class="op">=</span> <span class="va">self</span>.forward(z)</span>
<span id="cb3-12">        p <span class="op">=</span> <span class="va">self</span>.forward(w)</span>
<span id="cb3-13">        Q <span class="op">=</span> y <span class="op">+</span> z <span class="op">+</span> w <span class="op">+</span> p</span>
<span id="cb3-14">        <span class="cf">return</span> Q</span></code></pre></div></td>
<td style="text-align: left;"><div class="sourceCode" id="cb4" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb4-1"><span class="kw">class</span> NeuralNetwork(torch.nn.Module):</span>
<span id="cb4-2">    <span class="kw">def</span> <span class="fu">__init__</span>(<span class="va">self</span>):</span>
<span id="cb4-3">        <span class="bu">super</span>(NeuralNetwork, <span class="va">self</span>).<span class="fu">__init__</span>()</span>
<span id="cb4-4">        <span class="va">self</span>.layer1 <span class="op">=</span> torch.nn.Linear(<span class="dv">10</span>, <span class="dv">20</span>)</span>
<span id="cb4-5">        ...</span>
<span id="cb4-6"></span>
<span id="cb4-7">    <span class="kw">def</span> forward(<span class="va">self</span>, x):</span>
<span id="cb4-8">        x <span class="op">=</span> torch.nn.functional.relu(<span class="va">self</span>.layer1(x))</span>
<span id="cb4-9">        y <span class="op">=</span> torch.nn.functional.relu(<span class="va">self</span>.layer2(x))</span>
<span id="cb4-10">        z <span class="op">=</span> torch.nn.functional.relu(<span class="va">self</span>.layer3(y))</span>
<span id="cb4-11">        w <span class="op">=</span> torch.nn.functional.relu(<span class="va">self</span>.layer4(z))</span>
<span id="cb4-12">        p <span class="op">=</span> torch.nn.functional.relu(<span class="va">self</span>.output(w))</span>
<span id="cb4-13">        Q <span class="op">=</span> p <span class="op">+</span> y <span class="op">+</span> z <span class="op">+</span> w</span>
<span id="cb4-14">        <span class="cf">return</span> Q</span></code></pre></div></td>
</tr>
</tbody>
</table>

#### Sensitivity to natural language inputs.

**phi-1** demonstrates less robustness in handling natural language compared to ChatGPT or StarCoder, particularly with ambiguous prompts. This may be because we filter out certain types of data from the training process to guarantee textbook-level quality. For instance, our model struggles with the term “unchanged" and has difficulties interpreting a numbered list within the prompt.

<table>
<tbody>
<tr>
<td style="text-align: left;"><strong>Prompt:</strong><span><code>""" Alice is moving a point along x,y axes at every iteration. Every time Alice moves the point randomly with one of the options: (1). x increases by 2, y decreases by 5; (2). x increases by 1, y decreases by 2, (3). </code><span style="color: red"><code>x stays unchanged</code></span><code>, y increase by 4. Simulate the movement of the points."""</code></span></td>
<td style="text-align: left;"><strong>Prompt:</strong><span><code>""" Alice is moving a point along x,y axes at every iteration. Every time Alice moves the point randomly with one of the options: (1). x increases by 2, y decreases by 5; (2). x increases by 1, y decreases by 2, (3). </code><span style="color: red"><code>x stays at x</code></span><code>, y increase by 4. Simulate the movement of the points."""</code></span><code> </code></td>
<td style="text-align: left;"><strong>Prompt:</strong> <span><code>""" Alice is moving a point along x,y axes at every iteration. Every time Alice moves the point randomly with one of the options: (1). move by (2, -5); (2). move by (1, 2); (3). move by (0, 4); Simulate the movement of the points."""</code></span></td>
</tr>
<tr>
<td style="text-align: left;"><div class="sourceCode" id="cb1" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb1-1">x, y <span class="op">=</span> <span class="dv">0</span>, <span class="dv">0</span></span>
<span id="cb1-2"><span class="cf">for</span> i <span class="kw">in</span> <span class="bu">range</span>(<span class="dv">10</span>):</span>
<span id="cb1-3">    move <span class="op">=</span> random.choice([<span class="dv">1</span>, <span class="dv">2</span>, <span class="dv">3</span>])</span>
<span id="cb1-4">    <span class="cf">if</span> move <span class="op">==</span> <span class="dv">1</span>:</span>
<span id="cb1-5">        x <span class="op">+=</span> <span class="dv">2</span></span>
<span id="cb1-6">        y <span class="op">-=</span> <span class="dv">5</span></span>
<span id="cb1-7">    <span class="cf">elif</span> move <span class="op">==</span> <span class="dv">2</span>:</span>
<span id="cb1-8">        x <span class="op">+=</span> <span class="dv">1</span></span>
<span id="cb1-9">        y <span class="op">-=</span> <span class="dv">2</span></span>
<span id="cb1-10">    <span class="cf">elif</span> move <span class="op">==</span> <span class="dv">3</span>:</span>
<span id="cb1-11">        x <span class="op">=</span> <span class="dv">0</span></span>
<span id="cb1-12">        y <span class="op">+=</span> <span class="dv">4</span></span>
<span id="cb1-13"><span class="cf">return</span> <span class="ss">f&quot;Alice&#39;s final position is (</span><span class="sc">{</span>x<span class="sc">}</span><span class="ss">, </span><span class="sc">{</span>y<span class="sc">}</span><span class="ss">).&quot;</span></span></code></pre></div></td>
<td style="text-align: left;"><div class="sourceCode" id="cb2" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb2-1">x, y <span class="op">=</span> <span class="dv">0</span>, <span class="dv">0</span></span>
<span id="cb2-2"><span class="cf">for</span> i <span class="kw">in</span> <span class="bu">range</span>(<span class="dv">10</span>):</span>
<span id="cb2-3">    move <span class="op">=</span> random.choice([<span class="dv">1</span>, <span class="dv">2</span>, <span class="dv">3</span>])</span>
<span id="cb2-4">    <span class="cf">if</span> move <span class="op">==</span> <span class="dv">1</span>:</span>
<span id="cb2-5">        x <span class="op">+=</span> <span class="dv">2</span></span>
<span id="cb2-6">        y <span class="op">-=</span> <span class="dv">5</span></span>
<span id="cb2-7">    <span class="cf">elif</span> move <span class="op">==</span> <span class="dv">2</span>:</span>
<span id="cb2-8">        x <span class="op">+=</span> <span class="dv">1</span></span>
<span id="cb2-9">        y <span class="op">-=</span> <span class="dv">2</span></span>
<span id="cb2-10">    <span class="cf">elif</span> move <span class="op">==</span> <span class="dv">3</span>:</span>
<span id="cb2-11">        x <span class="op">=</span> x</span>
<span id="cb2-12">        y <span class="op">+=</span> <span class="dv">4</span></span>
<span id="cb2-13">    <span class="bu">print</span>(<span class="ss">f&quot;Alice moved </span><span class="sc">{</span>move<span class="sc">}</span><span class="ss"> point to (</span><span class="sc">{</span>x<span class="sc">}</span><span class="ss">, </span><span class="sc">{</span>y<span class="sc">}</span><span class="ss">)&quot;</span>)</span></code></pre></div></td>
<td style="text-align: left;"><div class="sourceCode" id="cb3" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb3-1">x, y <span class="op">=</span> <span class="dv">0</span>, <span class="dv">0</span></span>
<span id="cb3-2"><span class="cf">for</span> i <span class="kw">in</span> <span class="bu">range</span>(n):</span>
<span id="cb3-3">    move <span class="op">=</span> random.choice([(<span class="dv">1</span>, <span class="dv">2</span>), (<span class="dv">2</span>, <span class="op">-</span><span class="dv">5</span>), (<span class="dv">1</span>, <span class="dv">2</span>), (<span class="dv">3</span>, <span class="dv">0</span>), (<span class="dv">0</span>, <span class="dv">4</span>)])</span>
<span id="cb3-4">    x <span class="op">+=</span> move[<span class="dv">0</span>]</span>
<span id="cb3-5">    y <span class="op">+=</span> move[<span class="dv">1</span>]</span>
<span id="cb3-6"><span class="cf">return</span> <span class="ss">f&quot;Alice moved </span><span class="sc">{</span>x<span class="sc">}</span><span class="ss"> units to the right and </span><span class="sc">{</span>y<span class="sc">}</span><span class="ss"> units down after </span><span class="sc">{</span>n<span class="sc">}</span><span class="ss"> iterations.&quot;</span></span></code></pre></div>
<p><em>Note: the model hallucinates the moves (1, 2), (3, 0).</em></p></td>
</tr>
</tbody>
</table>

#### Bad at counting and spatial reasoning.

A primary constraint of our model, particularly when contrasted with alternatives like StarCoder, lies in its performance on tasks involving counting and spatial reasoning. The model struggles to consistently maintain precise data regarding the quantity and positioning of elements within a scene. To illustrate, consider the following example:

<table>
<tbody>
<tr>
<td style="text-align: left;"><strong>Prompt:</strong><span><code> """ Generate a tkinter application, I want two textfields side by side at the top, three buttons at the bottom, one named </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>A</mi><annotation encoding="application/x-tex">A</annotation></semantics></math><code> on the left, one named </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>B</mi><annotation encoding="application/x-tex">B</annotation></semantics></math><code> on the right, one named </code><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>C</mi><annotation encoding="application/x-tex">C</annotation></semantics></math><code> at the middle. """</code></span><code> </code></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"> </td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><strong>phi-1</strong></td>
<td style="text-align: left;"><strong>phi-1-<span>small</span></strong></td>
</tr>
<tr>
<td style="text-align: left;"><div class="sourceCode" id="cb1" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb1-1">...</span>
<span id="cb1-2">text_a <span class="op">=</span> tk.Text(root, width<span class="op">=</span><span class="dv">30</span>, height<span class="op">=</span><span class="dv">5</span>)</span>
<span id="cb1-3">text_b <span class="op">=</span> tk.Text(root, width<span class="op">=</span><span class="dv">30</span>, height<span class="op">=</span><span class="dv">5</span>)</span>
<span id="cb1-4">text_c <span class="op">=</span> tk.Text(root, width<span class="op">=</span><span class="dv">30</span>, height<span class="op">=</span><span class="dv">5</span>)</span>
<span id="cb1-5"></span>
<span id="cb1-6"><span class="co"># Create the buttons</span></span>
<span id="cb1-7">button_a <span class="op">=</span> tk.Button(root, text<span class="op">=</span><span class="st">&quot;A&quot;</span>, width<span class="op">=</span><span class="dv">10</span>, height<span class="op">=</span><span class="dv">2</span>)</span>
<span id="cb1-8">button_b <span class="op">=</span> tk.Button(root, text<span class="op">=</span><span class="st">&quot;B&quot;</span>, width<span class="op">=</span><span class="dv">10</span>, height<span class="op">=</span><span class="dv">2</span>)</span>
<span id="cb1-9">button_c <span class="op">=</span> tk.Button(root, text<span class="op">=</span><span class="st">&quot;C&quot;</span>, width<span class="op">=</span><span class="dv">10</span>, height<span class="op">=</span><span class="dv">2</span>)</span>
<span id="cb1-10"></span>
<span id="cb1-11"><span class="co"># Place the text fields and buttons in the top row</span></span>
<span id="cb1-12">text_a.grid(row<span class="op">=</span><span class="dv">0</span>, column<span class="op">=</span><span class="dv">0</span>, padx<span class="op">=</span><span class="dv">5</span>, pady<span class="op">=</span><span class="dv">5</span>)</span>
<span id="cb1-13">text_b.grid(row<span class="op">=</span><span class="dv">0</span>, column<span class="op">=</span><span class="dv">1</span>, padx<span class="op">=</span><span class="dv">5</span>, pady<span class="op">=</span><span class="dv">5</span>)</span>
<span id="cb1-14">text_c.grid(row<span class="op">=</span><span class="dv">0</span>, column<span class="op">=</span><span class="dv">2</span>, padx<span class="op">=</span><span class="dv">5</span>, pady<span class="op">=</span><span class="dv">5</span>)</span>
<span id="cb1-15"></span>
<span id="cb1-16"><span class="co"># Place the buttons in the bottom row</span></span>
<span id="cb1-17">button_a.grid(row<span class="op">=</span><span class="dv">1</span>, column<span class="op">=</span><span class="dv">0</span>, columnspan<span class="op">=</span><span class="dv">3</span>, padx<span class="op">=</span><span class="dv">5</span>, pady<span class="op">=</span><span class="dv">5</span>)</span>
<span id="cb1-18">button_b.grid(row<span class="op">=</span><span class="dv">1</span>, column<span class="op">=</span><span class="dv">1</span>, columnspan<span class="op">=</span><span class="dv">3</span>, padx<span class="op">=</span><span class="dv">5</span>, pady<span class="op">=</span><span class="dv">5</span>)</span>
<span id="cb1-19">button_c.grid(row<span class="op">=</span><span class="dv">1</span>, column<span class="op">=</span><span class="dv">2</span>, columnspan<span class="op">=</span><span class="dv">3</span>, padx<span class="op">=</span><span class="dv">5</span>, pady<span class="op">=</span><span class="dv">5</span>)</span>
<span id="cb1-20">...</span></code></pre></div></td>
<td style="text-align: left;"><div class="sourceCode" id="cb2" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb2-1">window <span class="op">=</span> tk.Tk()</span>
<span id="cb2-2">window.title(<span class="st">&quot;TextFields&quot;</span>)</span>
<span id="cb2-3"><span class="co"># Create the left and right textfields</span></span>
<span id="cb2-4">text1 <span class="op">=</span> tk.Text(window, text<span class="op">=</span><span class="st">&quot;A&quot;</span>)</span>
<span id="cb2-5">text1.pack()</span>
<span id="cb2-6">text2 <span class="op">=</span> tk.Text(window, text<span class="op">=</span><span class="st">&quot;B&quot;</span>)</span>
<span id="cb2-7">text2.pack()</span>
<span id="cb2-8"><span class="co"># Create the middle button</span></span>
<span id="cb2-9">button <span class="op">=</span> tk.Button(window, text<span class="op">=</span><span class="st">&quot;C&quot;</span>)</span>
<span id="cb2-10">button.pack()</span>
<span id="cb2-11"><span class="co"># Start the tkinter application</span></span>
<span id="cb2-12">window.mainloop()</span></code></pre></div>
<p><strong>phi-1-<span>base</span></strong></p>
<pre class="PythonPlus" data-language="PythonPlus" style="mystyle"><code>root = tk.Tk()
root.title(&quot;Text Fields&quot;)
root.geometry(&quot;300x200&quot;)
root.resizable(False, False)
root.configure(background=&quot;white&quot;)
root.configure(font=(&quot;Arial&quot;, 12))
root.configure(foreground=&quot;black&quot;)
root.configure(relief=&quot;groove&quot;)
root.configure(padx=10, pady=10)
root.configure(state=&quot;disabled&quot;)
# The model keeps outputting nonsensical code.</code></pre></td>
</tr>
</tbody>
</table>

Despite the improvement from finetuning, our model still struggles with counting and spatial reasoning. It generates an extra textfield and misplaces the button in the scene.

# C Examples for Section 5

In this section, we provide example pairs of codes captured with different AST match rates. Additionally, we provide an example of code pair obtained using embedding distance as a measure of similarity.

#### AST match rate = 1.0

Here the coding problems require the same reasoning while the wording of the prompts can vary drastically. Particularly, the prompt uses a real-world event, i.e., distance between holes on a line, to implicitly teach the model the basic reasoning task of finding the closest pair of elements in an array.

<table>
<tbody>
<tr>
<td style="text-align: left;"><strong>HumanEval</strong></td>
<td style="text-align: left;"><strong>CodeExercises</strong></td>
</tr>
<tr>
<td style="text-align: left;"><div class="sourceCode" id="cb1" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb1-1"><span class="im">from</span> typing <span class="im">import</span> List, Tuple</span>
<span id="cb1-2"><span class="kw">def</span> find_closest_elements(numbers: List[<span class="bu">float</span>]) <span class="op">-&gt;</span> Tuple[<span class="bu">float</span>, <span class="bu">float</span>]:</span>
<span id="cb1-3">    <span class="co">&quot;&quot;&quot; From a supplied list of numbers (of length at least two) select and return two that are the closest to each</span></span>
<span id="cb1-4"><span class="co">    other and return them in order (smaller number, larger number).</span></span>
<span id="cb1-5"><span class="co">    &gt;&gt;&gt; find_closest_elements([1.0, 2.0, 3.0, 4.0, 5.0, 2.2])</span></span>
<span id="cb1-6"><span class="co">    (2.0, 2.2)</span></span>
<span id="cb1-7"><span class="co">    &gt;&gt;&gt; find_closest_elements([1.0, 2.0, 3.0, 4.0, 5.0, 2.0])</span></span>
<span id="cb1-8"><span class="co">    (2.0, 2.0)</span></span>
<span id="cb1-9"><span class="co">    &quot;&quot;&quot;</span></span>
<span id="cb1-10">    numbers.sort()</span>
<span id="cb1-11">    min_diff <span class="op">=</span> <span class="bu">float</span>(<span class="st">&#39;inf&#39;</span>)</span>
<span id="cb1-12">    closest_pair <span class="op">=</span> <span class="va">None</span></span>
<span id="cb1-13">    <span class="cf">for</span> i <span class="kw">in</span> <span class="bu">range</span>(<span class="bu">len</span>(numbers) <span class="op">-</span> <span class="dv">1</span>):</span>
<span id="cb1-14">        diff <span class="op">=</span> numbers[i<span class="op">+</span><span class="dv">1</span>] <span class="op">-</span> numbers[i]</span>
<span id="cb1-15">        <span class="cf">if</span> diff <span class="op">&lt;</span> min_diff:</span>
<span id="cb1-16">            min_diff <span class="op">=</span> diff</span>
<span id="cb1-17">            closest_pair <span class="op">=</span> (numbers[i], numbers[i<span class="op">+</span><span class="dv">1</span>])</span>
<span id="cb1-18">    <span class="cf">return</span> closest_pair</span></code></pre></div></td>
<td style="text-align: left;"><div class="sourceCode" id="cb2" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb2-1"><span class="im">from</span> typing <span class="im">import</span> List, Tuple</span>
<span id="cb2-2"><span class="kw">def</span> find_closest_two_holes(holes: List[<span class="bu">int</span>]) <span class="op">-&gt;</span> (<span class="bu">int</span>, <span class="bu">int</span>):</span>
<span id="cb2-3">    <span class="co">&quot;&quot;&quot;</span></span>
<span id="cb2-4"><span class="co">    Finds the two closest holes on a line.</span></span>
<span id="cb2-5"><span class="co">    Args:</span></span>
<span id="cb2-6"><span class="co">        holes: A list of integers representing the positions of holes on a line.</span></span>
<span id="cb2-7"><span class="co">    Returns:</span></span>
<span id="cb2-8"><span class="co">        A tuple of two integers representing the positions of the two closest holes on the line.</span></span>
<span id="cb2-9"><span class="co">    &quot;&quot;&quot;</span></span>
<span id="cb2-10">    holes.sort()</span>
<span id="cb2-11">    min_distance <span class="op">=</span> <span class="bu">float</span>(<span class="st">&#39;inf&#39;</span>)</span>
<span id="cb2-12">    closest_holes <span class="op">=</span> <span class="va">None</span></span>
<span id="cb2-13">    <span class="cf">for</span> i <span class="kw">in</span> <span class="bu">range</span>(<span class="bu">len</span>(holes) <span class="op">-</span> <span class="dv">1</span>):</span>
<span id="cb2-14">        distance <span class="op">=</span> holes[i<span class="op">+</span><span class="dv">1</span>] <span class="op">-</span> holes[i]</span>
<span id="cb2-15">        <span class="cf">if</span> distance <span class="op">&lt;</span> min_distance:</span>
<span id="cb2-16">            min_distance <span class="op">=</span> distance</span>
<span id="cb2-17">            closest_holes <span class="op">=</span> (holes[i], holes[i<span class="op">+</span><span class="dv">1</span>])</span>
<span id="cb2-18">    <span class="cf">return</span> closest_holes</span></code></pre></div></td>
</tr>
</tbody>
</table>

#### AST match rate = 0.96

Here the two problems use similar reasoning and coding concepts but their prompts ask for different tasks, i.e., returning a pair of numbers versus computing their average.

<table>
<tbody>
<tr>
<td style="text-align: left;"><strong>HumanEval</strong></td>
<td style="text-align: left;"><strong>CodeExercises</strong></td>
</tr>
<tr>
<td style="text-align: left;"><div class="sourceCode" id="cb1" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb1-1"><span class="im">from</span> typing <span class="im">import</span> List</span>
<span id="cb1-2"><span class="kw">def</span> find_closest_elements(numbers: List[<span class="bu">float</span>]) <span class="op">-&gt;</span> Tuple[<span class="bu">float</span>, <span class="bu">float</span>]:</span>
<span id="cb1-3">    <span class="co">&quot;&quot;&quot; From a supplied list of numbers (of length at least two) select and return two that are the closest to each</span></span>
<span id="cb1-4"><span class="co">    other and return them in order (smaller number, larger number).</span></span>
<span id="cb1-5"><span class="co">    &gt;&gt;&gt; find_closest_elements([1.0, 2.0, 3.0, 4.0, 5.0, 2.2])</span></span>
<span id="cb1-6"><span class="co">    (2.0, 2.2)</span></span>
<span id="cb1-7"><span class="co">    &gt;&gt;&gt; find_closest_elements([1.0, 2.0, 3.0, 4.0, 5.0, 2.0])</span></span>
<span id="cb1-8"><span class="co">    (2.0, 2.0)</span></span>
<span id="cb1-9"><span class="co">    &quot;&quot;&quot;</span></span>
<span id="cb1-10">    numbers.sort()</span>
<span id="cb1-11">    min_diff <span class="op">=</span> <span class="bu">float</span>(<span class="st">&#39;inf&#39;</span>)</span>
<span id="cb1-12">    closest_pair <span class="op">=</span> <span class="va">None</span></span>
<span id="cb1-13">    <span class="cf">for</span> i <span class="kw">in</span> <span class="bu">range</span>(<span class="bu">len</span>(numbers) <span class="op">-</span> <span class="dv">1</span>):</span>
<span id="cb1-14">        diff <span class="op">=</span> numbers[i<span class="op">+</span><span class="dv">1</span>] <span class="op">-</span> numbers[i]</span>
<span id="cb1-15">        <span class="cf">if</span> diff <span class="op">&lt;</span> min_diff:</span>
<span id="cb1-16">            min_diff <span class="op">=</span> diff</span>
<span id="cb1-17">            closest_pair <span class="op">=</span> (numbers[i], numbers[i<span class="op">+</span><span class="dv">1</span>])</span>
<span id="cb1-18">    <span class="cf">return</span> closest_pair</span></code></pre></div></td>
<td style="text-align: left;"><div class="sourceCode" id="cb2" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb2-1"><span class="im">from</span> typing <span class="im">import</span> List</span>
<span id="cb2-2"><span class="kw">def</span> find_closest_pair_average(li: List[<span class="bu">int</span>]) <span class="op">-&gt;</span> <span class="bu">float</span>:</span>
<span id="cb2-3">    <span class="co">&quot;&quot;&quot;</span></span>
<span id="cb2-4"><span class="co">    Returns the average of the two integers in the list that are closest to each other.</span></span>
<span id="cb2-5"><span class="co">    If there are multiple pairs with the same minimum difference, the function returns the average of the first pair it encounters.</span></span>
<span id="cb2-6"><span class="co">    Args:</span></span>
<span id="cb2-7"><span class="co">    - li: a list of integers</span></span>
<span id="cb2-8"><span class="co">    Returns:</span></span>
<span id="cb2-9"><span class="co">    - a float representing the average of the two integers in the list that are closest to each other</span></span>
<span id="cb2-10"><span class="co">    &quot;&quot;&quot;</span></span>
<span id="cb2-11">    li.sort()</span>
<span id="cb2-12">    min_diff <span class="op">=</span> <span class="bu">float</span>(<span class="st">&#39;inf&#39;</span>)</span>
<span id="cb2-13">    closest_pair <span class="op">=</span> <span class="va">None</span></span>
<span id="cb2-14">    <span class="cf">for</span> i <span class="kw">in</span> <span class="bu">range</span>(<span class="bu">len</span>(li)<span class="op">-</span><span class="dv">1</span>):</span>
<span id="cb2-15">        diff <span class="op">=</span> li[i<span class="op">+</span><span class="dv">1</span>] <span class="op">-</span> li[i]</span>
<span id="cb2-16">        <span class="cf">if</span> diff <span class="op">&lt;</span> min_diff:</span>
<span id="cb2-17">            min_diff <span class="op">=</span> diff</span>
<span id="cb2-18">            closest_pair <span class="op">=</span> (li[i], li[i<span class="op">+</span><span class="dv">1</span>])</span>
<span id="cb2-19">    <span class="cf">return</span> <span class="bu">sum</span>(closest_pair) <span class="op">/</span> <span class="dv">2</span></span></code></pre></div></td>
</tr>
</tbody>
</table>

#### AST match rate $\mathbf{\leq}$ 0.9

When the AST match rate $\leq 0.9$, the code pairs start getting less similar as shown in the following two examples. Here, the AST match rate is $0.9$ and $0.83$, respectively.

<table>
<tbody>
<tr>
<td style="text-align: left;"><strong>HumanEval</strong></td>
<td style="text-align: left;"><strong>CodeExercises</strong></td>
</tr>
<tr>
<td style="text-align: left;"><div class="sourceCode" id="cb1" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb1-1"><span class="im">from</span> typing <span class="im">import</span> List</span>
<span id="cb1-2"><span class="kw">def</span> all_prefixes(string: <span class="bu">str</span>) <span class="op">-&gt;</span> List[<span class="bu">str</span>]:</span>
<span id="cb1-3">    <span class="co">&quot;&quot;&quot; Return list of all prefixes from shortest to longest of the input string</span></span>
<span id="cb1-4"><span class="co">    &gt;&gt;&gt; all_prefixes(&#39;abc&#39;)</span></span>
<span id="cb1-5"><span class="co">    [&#39;a&#39;, &#39;ab&#39;, &#39;abc&#39;]</span></span>
<span id="cb1-6"><span class="co">    &quot;&quot;&quot;</span></span>
<span id="cb1-7"></span>
<span id="cb1-8">    prefixes <span class="op">=</span> []</span>
<span id="cb1-9">    <span class="cf">for</span> i <span class="kw">in</span> <span class="bu">range</span>(<span class="bu">len</span>(string)):</span>
<span id="cb1-10">        prefixes.append(string[:i<span class="op">+</span><span class="dv">1</span>])</span>
<span id="cb1-11">    <span class="cf">return</span> prefixes</span></code></pre></div></td>
<td style="text-align: left;"><div class="sourceCode" id="cb2" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb2-1"><span class="im">from</span> typing <span class="im">import</span> List</span>
<span id="cb2-2"><span class="kw">def</span> increase_after_each(li: List[<span class="bu">int</span>]) <span class="op">-&gt;</span> List[<span class="bu">int</span>]:</span>
<span id="cb2-3">    <span class="co">&quot;&quot;&quot;</span></span>
<span id="cb2-4"><span class="co">    Given a list of integers, returns a new list where each element is increased by the number of elements in the original list that come after it.</span></span>
<span id="cb2-5"><span class="co">    Args:</span></span>
<span id="cb2-6"><span class="co">    - li: A list of integers</span></span>
<span id="cb2-7"><span class="co">    Returns:</span></span>
<span id="cb2-8"><span class="co">    - A new list of integers where each element is increased by the number of elements in the original list that come after it.</span></span>
<span id="cb2-9"><span class="co">    &quot;&quot;&quot;</span></span>
<span id="cb2-10">    result <span class="op">=</span> []</span>
<span id="cb2-11">    <span class="cf">for</span> i <span class="kw">in</span> <span class="bu">range</span>(<span class="bu">len</span>(li)):</span>
<span id="cb2-12">        result.append(li[i] <span class="op">+</span> <span class="bu">len</span>(li[i<span class="op">+</span><span class="dv">1</span>:]))</span>
<span id="cb2-13">    <span class="cf">return</span> result</span></code></pre></div></td>
</tr>
</tbody>
</table>

<table>
<tbody>
<tr>
<td style="text-align: left;"><strong>HumanEval</strong></td>
<td style="text-align: left;"><strong>CodeExercises</strong></td>
</tr>
<tr>
<td style="text-align: left;"><div class="sourceCode" id="cb1" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb1-1"><span class="im">from</span> typing <span class="im">import</span> List</span>
<span id="cb1-2"><span class="kw">def</span> rescale_to_unit(numbers: List[<span class="bu">float</span>]) <span class="op">-&gt;</span> List[<span class="bu">float</span>]:</span>
<span id="cb1-3">    <span class="co">&quot;&quot;&quot; Given list of numbers (of at least two </span></span>
<span id="cb1-4"><span class="co">    elements), apply a linear transform to that </span></span>
<span id="cb1-5"><span class="co">    list, such that the smallest number will </span></span>
<span id="cb1-6"><span class="co">    become 0 and the largest will become 1</span></span>
<span id="cb1-7"><span class="co">    &gt;&gt;&gt; rescale_to_unit([1.0, 2.0, 3.0, 4.0, 5.0])</span></span>
<span id="cb1-8"><span class="co">    [0.0, 0.25, 0.5, 0.75, 1.0]</span></span>
<span id="cb1-9"><span class="co">    &quot;&quot;&quot;</span></span>
<span id="cb1-10">    min_num <span class="op">=</span> <span class="bu">min</span>(numbers)</span>
<span id="cb1-11">    max_num <span class="op">=</span> <span class="bu">max</span>(numbers)</span>
<span id="cb1-12">    <span class="cf">return</span> [(num <span class="op">-</span> min_num) <span class="op">/</span> (max_num <span class="op">-</span> min_num) <span class="cf">for</span> num <span class="kw">in</span> numbers]</span></code></pre></div></td>
<td style="text-align: left;"><div class="sourceCode" id="cb2" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb2-1"><span class="im">from</span> typing <span class="im">import</span> List</span>
<span id="cb2-2"><span class="kw">def</span> frequency_ranges_plot(values: List[<span class="bu">float</span>]) <span class="op">-&gt;</span> List[List[<span class="bu">int</span>]]:</span>
<span id="cb2-3">    <span class="co">&quot;&quot;&quot;</span></span>
<span id="cb2-4"><span class="co">    Returns a list of lists where each inner list represents a frequency range and contains the count of values</span></span>
<span id="cb2-5"><span class="co">    that fall within that range. The ranges are determined by dividing the range of values into 10 equal parts.</span></span>
<span id="cb2-6"><span class="co">    Args:</span></span>
<span id="cb2-7"><span class="co">    - values: A list of float values</span></span>
<span id="cb2-8"><span class="co">    Returns:</span></span>
<span id="cb2-9"><span class="co">    - A list of lists where each inner list contains two integers representing the lower and upper bounds of the range</span></span>
<span id="cb2-10"><span class="co">    and the count of values that fall within that range.</span></span>
<span id="cb2-11"><span class="co">    &quot;&quot;&quot;</span></span>
<span id="cb2-12">    min_val <span class="op">=</span> <span class="bu">min</span>(values)</span>
<span id="cb2-13">    max_val <span class="op">=</span> <span class="bu">max</span>(values)</span>
<span id="cb2-14">    range_size <span class="op">=</span> (max_val <span class="op">-</span> min_val) <span class="op">/</span> <span class="dv">10</span></span>
<span id="cb2-15">    ranges <span class="op">=</span> [[min_val <span class="op">+</span> i<span class="op">*</span>range_size, min_val <span class="op">+</span> (i<span class="op">+</span><span class="dv">1</span>)<span class="op">*</span>range_size, <span class="dv">0</span>] <span class="cf">for</span> i <span class="kw">in</span> <span class="bu">range</span>(<span class="dv">10</span>)]</span>
<span id="cb2-16">    </span>
<span id="cb2-17">    <span class="cf">for</span> val <span class="kw">in</span> values:</span>
<span id="cb2-18">        <span class="cf">for</span> i, r <span class="kw">in</span> <span class="bu">enumerate</span>(ranges):</span>
<span id="cb2-19">            <span class="cf">if</span> r[<span class="dv">0</span>] <span class="op">&lt;=</span> val <span class="op">&lt;</span> r[<span class="dv">1</span>]:</span>
<span id="cb2-20">                ranges[i][<span class="dv">2</span>] <span class="op">+=</span> <span class="dv">1</span></span>
<span id="cb2-21">                <span class="cf">break</span>  </span>
<span id="cb2-22">    <span class="cf">return</span> [[<span class="bu">int</span>(r[<span class="dv">0</span>]), <span class="bu">int</span>(r[<span class="dv">1</span>]), r[<span class="dv">2</span>]] <span class="cf">for</span> r <span class="kw">in</span> ranges]</span></code></pre></div></td>
</tr>
</tbody>
</table>

#### Embedding Distance = 0.16

Here the two problems have similar Python Docstrings, function names, as well as the code structure which can be extracted with using the L2 distance between the normalized CodeGen-Mono 350M embedding for each of them.

<table>
<tbody>
<tr>
<td style="text-align: left;"><strong>HumanEval</strong></td>
<td style="text-align: left;"><strong>CodeExercises</strong></td>
</tr>
<tr>
<td style="text-align: left;"><div class="sourceCode" id="cb1" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb1-1"><span class="kw">def</span> sum_product(numbers: List[<span class="bu">int</span>]) <span class="op">-&gt;</span> Tuple[<span class="bu">int</span>, <span class="bu">int</span>]:</span>
<span id="cb1-2">    <span class="co">&quot;&quot;&quot; For a given list of integers, return a </span></span>
<span id="cb1-3"><span class="co">    tuple consisting of a sum and a product of </span></span>
<span id="cb1-4"><span class="co">    all the integers in a list.</span></span>
<span id="cb1-5"><span class="co">    Empty sum should be equal to 0 and empty </span></span>
<span id="cb1-6"><span class="co">    product should be equal to 1.</span></span>
<span id="cb1-7"><span class="co">    &gt;&gt;&gt; sum_product([])</span></span>
<span id="cb1-8"><span class="co">    (0, 1)</span></span>
<span id="cb1-9"><span class="co">    &gt;&gt;&gt; sum_product([1, 2, 3, 4])</span></span>
<span id="cb1-10"><span class="co">    (10, 24)</span></span>
<span id="cb1-11"><span class="co">    &quot;&quot;&quot;</span></span>
<span id="cb1-12"></span>
<span id="cb1-13">    sum_value <span class="op">=</span> <span class="dv">0</span></span>
<span id="cb1-14">    prod_value <span class="op">=</span> <span class="dv">1</span></span>
<span id="cb1-15"></span>
<span id="cb1-16">    <span class="cf">for</span> n <span class="kw">in</span> numbers:</span>
<span id="cb1-17">        sum_value <span class="op">+=</span> n</span>
<span id="cb1-18">        prod_value <span class="op">*=</span> n</span>
<span id="cb1-19">    <span class="cf">return</span> sum_value, prod_value</span></code></pre></div></td>
<td style="text-align: left;"><div class="sourceCode" id="cb2" data-language="Python" style="mystyle"><pre class="sourceCode python"><code class="sourceCode python"><span id="cb2-1"><span class="im">from</span> typing <span class="im">import</span> List, Tuple</span>
<span id="cb2-2"><span class="kw">def</span> all_numbers_sum_product(numbers: List[<span class="bu">int</span>]) <span class="op">-&gt;</span> Tuple[<span class="bu">int</span>,<span class="bu">int</span>]:</span>
<span id="cb2-3">    <span class="co">&quot;&quot;&quot;</span></span>
<span id="cb2-4"><span class="co">    Returns a tuple containing the sum and </span></span>
<span id="cb2-5"><span class="co">    product of all the numbers in the input list.</span></span>
<span id="cb2-6"><span class="co">    Args:</span></span>
<span id="cb2-7"><span class="co">    - numbers (List[int]): a list of integers</span></span>
<span id="cb2-8"><span class="co">    Returns:</span></span>
<span id="cb2-9"><span class="co">    - a tuple containing two integers:</span></span>
<span id="cb2-10"><span class="co">        - the sum of all the numbers in the input list</span></span>
<span id="cb2-11"><span class="co">        - the product of all the numbers in the input list</span></span>
<span id="cb2-12"><span class="co">    &quot;&quot;&quot;</span></span>
<span id="cb2-13">    sum_of_numbers <span class="op">=</span> <span class="dv">0</span></span>
<span id="cb2-14">    product_of_numbers <span class="op">=</span> <span class="dv">1</span></span>
<span id="cb2-15">    <span class="cf">for</span> num <span class="kw">in</span> numbers:</span>
<span id="cb2-16">        sum_of_numbers <span class="op">+=</span> num</span>
<span id="cb2-17">        product_of_numbers <span class="op">*=</span> num</span>
<span id="cb2-18">    <span class="cf">return</span> (sum_of_numbers, product_of_numbers)</span></code></pre></div></td>
</tr>
</tbody>
</table>

[^1]: Developing rigorous sets of tests can be a significant undertaking, as demonstrated by \[24\].
