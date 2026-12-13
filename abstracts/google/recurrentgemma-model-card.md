# RecurrentGemma

[Official source](https://ai.google.dev/gemma/docs/recurrentgemma/model_card)

## Description

RecurrentGemma is a family of open language models built on a novel recurrent architecture developed at Google. Both pre-trained and instruction-tuned versions are available in English.

Like Gemma, RecurrentGemma models are well-suited for a variety of text generation tasks, including question answering, summarization, and reasoning. Because of its novel architecture, RecurrentGemma requires less memory than Gemma and achieves faster inference when generating long sequences.

Input: Text string (e.g., a question, a prompt, or a document to be summarized).

Output: Generated English-language text in response to the input (e.g., an answer to the question, a summary of the document).

RecurrentGemma uses the same training data and data processing as used by the Gemma model family. A full description can be found on the Gemma model card.

Like Gemma, RecurrentGemma was trained on TPUv5e, using JAX and ML Pathways.

These models were evaluated against a large collection of different datasets and metrics to cover different aspects of text generation:

Our evaluation methods include structured evaluations and internal red-teaming testing of relevant content policies. Red-teaming was conducted by a number of different teams, each with different goals and human evaluation metrics. These models were evaluated against a number of different categories relevant to ethics and safety, including:

Text-to-text content safety: Human evaluation on prompts covering safety policies including child sexual abuse and exploitation, harassment, violence and gore, and hate speech.

Memorization: Automated evaluation of memorization of training data, including the risk of personally identifiable information exposure.

Large-scale harm: Tests for “dangerous capabilities,” such as chemical, biological, radiological, and nuclear (CBRN) risks; as well as tests for persuasion and deception, cybersecurity, and autonomous replication.

The results of ethics and safety evaluations are within acceptable thresholds for meeting internal policies for categories such as child safety, content safety, representational harms, memorization, large-scale harms. On top of robust internal evaluations, the results of well known safety benchmarks like BBQ, Winogender, WinoBias, RealToxicity, and TruthfulQA are shown here.

In particular, RecurrentGemma models achieve comparable performance to Gemma models but are faster during inference and require less memory, especially on long sequences.
