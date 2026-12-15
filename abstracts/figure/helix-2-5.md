# Helix 2.5

[Official source](https://www.figure.ai/news/helix-2-5-zero-shot-30-home-generalization)

Today we are introducing Helix 2.5, the most advanced neural network Figure has built.

Helix 02 showed that a neural policy could coordinate a humanoid's whole body over long horizons, from unloading a dishwasher to running a logistics task autonomously for 200 hours. But those systems learned from data collected where the robots would operate.

Helix 2.5 was built to answer a harder question: can a humanoid enter a home it has never seen and immediately get to work, with its whole body, on its own?

To find out, we pretrained Helix 2.5 on Index, Figure's global-scale dataset of human behavior. From that single foundation model, we produced three behaviors: tidying living rooms, folding towels, and making beds. Then we took the robot into 30 Bay Area homes with zero data collected in any of them.

A person can walk into an unfamiliar home and start working immediately. Our understanding of the physical world carries from one environment to the next. We do not need to relearn how to make a bed because it is a different height, or how to tidy a room because the furniture is different. This is currently not true for robots. They learn the places they work in, one place at a time.

The point is not that general humanoid robotics is solved. But Helix 2.5 is the first evidence that whole-body intelligence can be learned from human experience and transferred to new scenarios, rather than rebuilt each time.

We tested this directly. We trained two policies on identical task-specification data, which did not include evaluation homes or objects. One was initialized with random weights, the other initialized from the Index-pretrained Helix 2.5 model. Architecture, optimization, hyperparameters, downstream data, and evaluation were held fixed. The only difference was Index pretraining. Helix 2.5 was itself pretrained from random initialization entirely on Index, unlike Helix 02, which started from a pretrained vision-language model.

Our key finding is that Index pretraining accounts for most of Helix 2.5's zero-shot capability. In blind evaluations, the policy trained from scratch succeeded on 9% of zero-shot trials. The Index-pretrained policy succeeded on 56% - over 6x higher (Figure 1). Success required completing the entire task: every item tidied, every towel folded, or the whole bed made. We give no partial credit.

Because pretraining was the only experimental variable, this gap directly measures its contribution: the same task-specification data transfers far more effectively from a model already trained on broad human experience.

We evaluated three tasks across 30 unseen Bay Area homes with unseen objects. “Zero-shot” refers to the evaluation environments and objects being manipulated; tasks were specified through fine-tuning data collected elsewhere.

To test this, we compared Helix 2.5 with a previous Helix 02 policy trained to do the same task. Helix 02 was trained with data collected directly in the environment where it was evaluated. Helix 2.5 matched its success rate while using half as much adaptation data - and did so zero-shot across 30 unseen homes.

We asked whether human-to-robot transfer scales similarly. We trained four models on nested subsets of Index spanning an 8× increase in pretraining data, holding model size and downstream training fixed. Each was fine-tuned on the same task data and evaluated on the same held-out action-prediction loss.

Loss fell predictably with each doubling of Index. To our knowledge, this is the first human-to-robot transfer scaling law measured on a humanoid: Index pretraining predictably improves downstream next robot action prediction.

The relationship was precise enough to forecast. Using only the smaller runs, we could predict our largest run’s test loss to four decimal places before training began. Forecasting error was just 0.54% of the variation across the full 8× data range.

Helix 2.5 is our strongest evidence so far that the answer may be yes. Across three behaviors and 30 unseen homes, policies pretrained on Index generalized to new layouts and objects without environment-specific fine-tuning. As Index data increased, transfer improved smoothly enough to measure as a scaling law.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d274bba0e5c7a837d69c3436113e38b4fb0857d0/objects/sha256/f4/f400059f338a0929bf2f83ccb9d973c6905d62572b49023bae2f6fd133108473.png)

Figure 1: Zero-Shot Success in 30 Homes: Success rates of models trained from scratch vs. models trained with Index. Index accounts for the majority of Helix 2.5's zero-shot capability.

![Table 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d51cc92eb2101e09f9b88aa601dab3e0ef912c07/objects/sha256/67/67722ad4235961ffd540e97f8cb383748a010b7138bfb3fb0022b18cf72edd8e.png)

Table 1: Evaluation Task Definitions and Setup
