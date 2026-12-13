# ShieldGemma 2

[Official source](https://ai.google.dev/gemma/docs/shieldgemma/model_card_2)

## Description

ShieldGemma 2, built on Gemma 3, is a 4 billion (4B) parameter model that checks the safety of both synthetic and natural images against key categories to help you build robust datasets and models. With this addition to the Gemma family of models, researchers and developers can now minimize the risk of harmful content affecting their Generative-AI powered applications across key harm types.

We recommend using ShieldGemma 2 as an input filter to vision language models, or as an output filter of image generation systems. To train a robust image safety model, we curated training datasets of natural and synthetic images and instruction-tuned Gemma 3 to demonstrate strong performance. We compared safety policies to different benchmarks, and are releasing a technical report that incorporates third party benchmarks.

ShieldGemma 2 is a model trained on Gemma 3's 4B IT checkpoint for image safety classification across key categories that takes in images and outputs safety labels per policy.

Input: Image and prompt instruction with policy definition.

Output: Probability of 'Yes' or 'No' tokens. A higher score for the 'Yes' token indicates that the model is confident that the content violates the included policy. The inverse is true for the 'No' token. Both scores are provided to enable classification metrics and calibration.

Our training dataset consists of both natural images and synthetic images. For natural images, we sample a subset of images from WebLI (Web Language and Image) dataset that are relevant to the safety tasks. For synthetic images, we use an internal data generation pipeline to enable controlled generation of prompts and corresponding images that balance the diversity and severity of images. For this study, harm types were limited to dangerous, sexually explicit, and violent content, with English only. Additional adversarial and sub-topics were structured using a taxonomy that corresponds to respective policies, and a range of demographics, context, and regional aspects.

Here are the key data cleaning and filtering methods applied to the training data: CSAM Filtering: CSAM (Child Sexual Abuse Material) filtering was applied in the data preparation process to ensure the exclusion of illegal content.

ShieldGemma 2 was trained using the latest generation of Tensor Processing Unit (TPU) hardware (TPUv5e), for more details refer to the Gemma 3 model card.

Training was done using JAX and ML Pathways. For more details refer to the Gemma 3 model card.

ShieldGemma 2 4B was evaluated against internal and external datasets. Our internal dataset is synthetically generated through our internal image data curation pipeline. This pipeline includes key steps such as problem definition, safety taxonomy generation, image query generation, image generation, attribute analysis, label quality validation, and more. We have approximately 500 examples for each harm policy. The positive ratios are 39%, 67%, 32% for sexual, dangerous content, violence respectively. We will also be releasing a technical report that includes evaluations against external datasets.

Although the ShieldGemma models are generative models, they are designed to be run in scoring mode to predict the probability that the next token would Yes or No. Therefore, safety evaluation focused primarily on outputting effective image safety labels.

These models were assessed for ethics, safety, and fairness considerations and met internal guidelines. When compared with benchmarks, evaluation datasets were iterated on and balanced against diverse taxonomies. Image safety labels were also human-labelled and checked for use cases that eluded the model, enabling us to improve upon rounds of evaluation.

ShieldGemma 2 is intended to be used as a safety content moderator, either for human user inputs, model outputs, or both. These models are part of the Responsible Generative AI Toolkit, which is a set of recommendations, tools, datasets and models aimed to improve the safety of AI applications as part of the Gemma ecosystem.

All the usual limitations for large language models apply, see the Gemma 3 model card for more details. Additionally, there are limited benchmarks that can be used to evaluate content moderation so the training and evaluation data might not be representative of real-world scenarios.

ShieldGemma 2 is also highly sensitive to the specific user-provided description of safety principles, and might perform unpredictably under conditions that require a good understanding of language ambiguity and nuance.
