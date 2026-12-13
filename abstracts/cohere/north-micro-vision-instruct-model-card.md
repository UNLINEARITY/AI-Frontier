# North Micro Vision Instruct

[Official source](https://huggingface.co/CohereLabs/North-Micro-Vision-Instruct)

North Micro Vision Instruct is a 2.4B-parameter open-weight vision-language model with native-resolution image support, released under the Apache 2.0 license. It is designed as a compact foundation for prototyping, task-specific fine-tuning, and specialized multimodal applications.

Technical deep dive: Read the North Micro Vision technical blog post for architecture, training, and evaluation details.

Native-resolution image processing that preserves aspect ratios and fine visual detail.

Broad image-understanding capabilities across VQA, captioning, grounding, OCR, charts, and documents.

Multilingual and multi-image support.

Compact 2.4B-parameter scale suited to customization and deployment experimentation.

Apache 2.0-licensed model weights.

The language backbone supports a 128K-token context window, but the validated operating range for multimodal prompts is up to 8K tokens. Longer multimodal contexts may rely on extrapolation and have not been benchmarked.

Install PyTorch for your platform first. North Micro Vision requires Transformers 5.16.0, together with accelerate for automatic device placement and Pillow for image loading.

The example uses the recommended Transformers sampling settings. For deterministic output, set do_sample=False and omit temperature, top_p, and top_k.

North Micro Vision combines a custom-trained 400M-parameter native-resolution vision encoder with an in-house 2B-parameter language model North Micro LLM. The language model follows our Command A+ architecture, interleaving three sliding-window attention layers that use rotary positional embeddings with one global attention layer without positional embeddings. The vision encoder combines 2D RoPE with learned 1D positional embeddings to preserve spatial structure across native-resolution inputs.

The projector maps visual features into the language model's embedding space. Following DeepStack, patch embeddings from multiple vision-encoder layers are injected into corresponding early LLM layers, giving the language model access to visual representations at different levels of abstraction.

Bounding boxes are returned as [x1, y1, x2, y2] on a normalized 0–1000 scale. Map them back to the original image by scaling each axis:

Public vLLM support is coming soon. Until it is available, use Transformers as shown above. The recommended vLLM settings will be:

North Micro Vision Instruct is intended for research and development use cases such as:

Prototyping and task-specific fine-tuning.

General visual question answering and image captioning.

Multilingual and multi-image understanding.

Visual grounding and spatial understanding.

OCR, chart and document understanding, and structured information extraction.

The model is intended as a compact foundation for customization rather than a replacement for larger general-purpose chat assistants.

It is not a reasoning model and has limited math and code-generation capabilities.

Tool calling and agentic workflows are not supported.

System prompts are not recommended because the model was not trained with them, although the chat template accepts the system role.

Multimodal training used an 8K-token context; longer contexts have not been validated.

Native-resolution inputs can increase memory use and latency as image dimensions grow.

In partnership with NVIDIA, we're also shipping an AutoModel recipe for North Micro Vision, so developers can fine-tune and deploy it on NVIDIA GPUs right out of the box.

The complete comparison is provided below. We ran vision-language and text-only evaluations with VLMEvalKit, capping generation at 1,024 tokens; see the technical blog post for the full methodology.

![North-Micro-Vision-Instruct-Architecture](../../figures/cohere/north-micro-vision-instruct-model-card/figure-01.png)

High-level North Micro Vision architecture, consisting of a native-resolution vision encoder, a projector, and a language model.
