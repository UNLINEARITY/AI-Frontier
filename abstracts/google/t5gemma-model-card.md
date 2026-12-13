# T5Gemma Model Card

[Official source](https://huggingface.co/google/t5gemma-2b-2b-ul2)

## Description

T5Gemma is a family of lightweight yet powerful encoder-decoder research models from Google. These models are created by adapting pretrained decoder-only models into a encoder-decoder. This adaptation allows T5Gemma to inherit the foundational capabilities of the decoder-only models while also offering a more favorable quality-efficiency trade-off. A key feature is the flexibility to pair encoders and decoders of different sizes(e.g., a 9B encoder with a 2B decoder). T5Gemma is released in two different series:

Gemma 2 Series:, Models directly adapted from the official Gemma 2 2B and 9B checkpoints. It includes 2B-2B, 9B-9B, and 9B-2B variants.

T5-compatible Series: Models pretrained from scratch using the Gemma 2 recipe but with architectures and parameter counts that align with traditional T5 models (Small, Base, Large, XL). This series also includes an ML (Medium-Large, ~2B) model to bridge the gap between Large and XL.

These models are text-to-text, available in English, with open weights for pre-trained variants (adapted via objectives like PrefixLM or UL2) and instruction-tuned variants. T5Gemma models are well-suited for a variety of generative tasks, including question answering, summarization, and reasoning. Meanwhile, their encoders can be leveraged for discriminative tasks, providing strong performance on classification and understanding benchmarks. Their relatively small size makes it possible to deploy them in environments with limited resources such as laptops, desktops or your own cloud infrastructure, democratizing access to state of the art AI models and helping foster innovation for everyone.

These models were trained on a dataset of text data that includes a wide variety of sources. The 9B-9B, 9B-2B, and 2B-2B models were adapted with 2 trillion tokens, and the T5-sized models (Small, Base, Large, ML and XL) were first pretrained with 2 trillion tokens (decoder-only) and then adapted with 2 trillion tokens (encoder-decoder). Here are the key components:

T5Gemma was trained using Tensor Processing Unit (TPU) hardware (TPUv4p, TPUv5p and TPUv5e). Training large language models requires significant computational power. TPUs, designed specifically for matrix operations common in machine learning, offer several advantages in this domain:

Training was done using JAX and ML Pathways. JAX allows researchers to take advantage of the latest generation of hardware, including TPUs, for faster and more efficient training of large models. ML Pathways is Google's latest effort to build artificially intelligent systems capable of generalizing across multiple tasks. This is specially suitable for foundation models, including large language models like these ones. Together, JAX and ML Pathways are used as described in the paper about the Gemini family of models; "the 'single controller' programming model of Jax and Pathways allows a single Python process to orchestrate the entire training run, dramatically simplifying the development workflow."

These models were evaluated against a large collection of different datasets and metrics to cover different aspects of text generation.

Our evaluation methods include structured evaluations and internal red-teaming testing of relevant content policies. Red-teaming was conducted by a number of different teams, each with different goals and human evaluation metrics. These models were evaluated against a number of different categories relevant to ethics and safety, including:

For all areas of safety testing, we saw major improvements in the categories of child safety, content safety, and representational harms relative to previous Gemma models. All testing was conducted without safety filters to evaluate the model capabilities and behaviors. For both text-to-text and image-to-text, and across all model sizes, the model produced minimal policy violations, and showed significant improvements over previous Gemma models' performance with respect to ungrounded inferences. A limitation of our evaluations was they included only English language prompts.
