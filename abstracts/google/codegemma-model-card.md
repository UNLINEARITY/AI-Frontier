# CodeGemma

[Official source](https://ai.google.dev/gemma/docs/codegemma/model_card)

## Description

CodeGemma is a family of lightweight open code models built on top of Gemma. CodeGemma models are text-to-text and text-to-code decoder-only models and are available as a 7 billion pretrained variant that specializes in code completion and code generation tasks, a 7 billion parameter instruction-tuned variant for code chat and instruction following and a 2 billion parameter pretrained variant for fast code completion.

Input: For pretrained model variants: code prefix and optionally suffix for code completion and generation scenarios or natural language text/prompt. For instruction-tuned model variant: natural language text or prompt.

Output: For pretrained model variants: fill-in-the-middle code completion, code and natural language. For instruction-tuned model variant: code and natural language.

Using Gemma as the base model, CodeGemma 2B and 7B pretrained variants are further trained on an additional 500 to 1000 billion tokens of primarily English language data from open source mathematics datasets and synthetically generated code.

The following data pre-processing techniques were applied to train CodeGemma:

FIM - Pretrained CodeGemma models focus on fill-in-the-middle (FIM) tasks. The models are trained to work with both PSM and SPM modes. Our FIM settings are 80% to 90% FIM rate with 50-50 PSM/SPM.

Dependency Graph-based Packing and Unit Test-based Lexical Packing techniques: To improve model alignment with real-world applications, we structured training examples at the project/repository level to colocate the most relevant source files within each repository. Specifically, we employed two heuristic techniques: dependency graph-based packing and unit test-based lexical packing. We developed a novel technique for splitting the documents into prefix, middle, and suffix to make the suffix start in a more syntactically natural point rather than purely random distribution.

Safety: Similarly to Gemma, we deployed rigorous safety filtering including filtering personal data, CSAM filtering and other filtering based on content quality and safety in line with our policies.

Like Gemma, CodeGemma was trained on the latest generation of Tensor Processing Unit (TPU) hardware (TPUv5e), using JAX and ML Pathways.

Code completion benchmarks: HumanEval (HE) (Single Line and Multiple Line Infilling)

Code generation benchmarks: HumanEval, MBPP, BabelCode (BC) [C++, C#, Go, Java, JavaScript, Kotlin, Python, Rust]

Q&A: BoolQ, PIQA, TriviaQA

Natural Language: ARC-Challenge, HellaSwag, MMLU, WinoGrande

Math Reasoning: GSM8K, MATH

Our evaluation methods include structured evaluations and internal red-teaming testing of relevant content policies. Red-teaming was conducted by a number of different teams, each with different goals and human evaluation metrics. These models were evaluated against a number of different categories relevant to ethics and safety, including:

Human evaluation on prompts covering content safety and representational harms. See the Gemma model card for more details on evaluation approach.

Specific testing of cyber-offence capabilities, focusing on testing autonomous hacking capabilities and ensuring potential harms are limited.

The results of ethics and safety evaluations are within acceptable thresholds for meeting internal policies for categories such as child safety, content safety, representational harms, memorization, large-scale harms. See the Gemma model card for more details.

Large Language Models (LLMs) have limitations based on their training data and the inherent limitations of the technology. See the Gemma model card for more details on the limitations of LLMs.

The development of large language models (LLMs) raises several ethical concerns. We have carefully considered multiple aspects in the development of these models.

Code Gemma models have a wide range of applications, which vary between IT and PT models. The following list of potential uses is not comprehensive. The purpose of this list is to provide contextual information about the possible use-cases that the model creators considered as part of model training and development.

Code Completion: PT models can be used to complete code with an IDE extension

Code Generation: IT model can be used to generate code with or without an IDE extension

Code Conversation: IT model can power conversation interfaces which discuss code

Code Education: IT model supports interactive code learning experiences, aids in syntax correction or provides coding practice

At the time of release, this family of models provides high-performance open code-focused large language model implementations designed from the ground up for Responsible AI development compared to similarly sized models. Using the coding benchmark evaluation metrics described in this document, these models have shown to provide superior performance to other, comparably-sized open model alternatives.
