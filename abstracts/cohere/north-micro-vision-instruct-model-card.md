# North Micro Vision Instruct

[Official source](https://huggingface.co/blog/CohereLabs/meet-north-micro-vision-instruct)

## Meet North Micro Vision: A 2.4B Native-Resolution Vision-Language Model

Today we are releasing North-Micro-Vision-Instruct, a 2.4B-parameter open-weight vision-language model (VLM) with native-resolution image support, under the Apache 2.0 license.

North Micro Vision is our smallest VLM to date. It is designed as a compact foundation for specialized multimodal applications, combining broad image-understanding capabilities with native-resolution support. Its 2.4B-parameter scale makes it practical to fine-tune for different visual domains and workflows. With the right inference stack and quantization, models at this scale can also support experimentation beyond server-only deployments, including on laptops and edge or mobile-class hardware.

The release reflects Cohere's broader work on sovereign AI by pairing model development with clear licensing, open weights, and transparent evaluation.

Capability at a compact scale: North Micro Vision balances broad visual capabilities with a size suited to local, edge-aware, and specialized deployments.

Dense, native-resolution visual inputs: The model preserves the aspect ratio and fine detail of documents, tables, charts, screenshots, and forms instead of first reducing every input to a small square image.

Multilingual visual understanding: Training covers multiple languages and visual domains—including documents, charts, and natural images—supporting multilingual evaluation and domain adaptation.

These goals shaped a three-part architecture: a native-resolution vision encoder, a projector, and a compact language model.

North Micro Vision combines a custom-trained 400M-parameter native-resolution vision encoder with an in-house 2B-parameter language model North Micro LLM. The language model follows our Command A+ architecture [1], interleaving three sliding-window attention layers that use rotary positional embeddings with one global attention layer without positional embeddings [2]. The vision encoder combines 2D RoPE with learned 1D positional embeddings to preserve spatial structure across native-resolution inputs.

The projector maps visual features into the language model's embedding space. Following DeepStack [3], patch embeddings from multiple vision-encoder layers are injected into corresponding early LLM layers, giving the language model access to visual representations at different levels of abstraction.

We trained North Micro Vision in four stages, with Stage 2 split into two resolution phases. Stage 1 adapted the vision encoder and projector; Stages 2.1 and 2.2 increased resolution while jointly training the encoder, projector, and language model; Stage 3 instruction-tuned the full model; and Stage 4 used a simplified variant of Mixed Preference Optimization (MPO) to improve safety, formatting, and response quality.

Stage 3 (50M examples): The mixture emphasized OCR, charts and tables, visual grounding and counting, and general VQA, while retaining text-only data to help preserve language performance. We jointly trained the vision encoder, projector, and language model using next-token prediction.

Longer native-resolution training in Stage 3 improved performance across many evaluated capabilities, with the largest gains in document understanding and visual grounding. Document tasks benefit from preserving small text and layout details, while grounding benefits from retaining precise spatial information.

Vision encoder evaluation. To check that our document-heavy training preserved general visual representations, we evaluated the frozen vision encoder on ImageNet-1K [4]. We trained an attentive-pooling classifier over native-resolution final-layer features without resizing images to fixed dimensions. This provides a complementary evaluation on natural images.

Model evaluation. We evaluated North Micro Vision across standard vision-language benchmarks covering general VQA, multilingual and multi-image understanding, chart and document understanding, OCR, STEM, grounding and counting, robustness and hallucination, and text capabilities. The suite measures both the tasks most likely to benefit from native-resolution inputs and the broader capabilities expected from a general-purpose VLM.

North Micro Vision combines a compact 2.4B-parameter architecture with native-resolution image processing and a training curriculum focused on documents, charts, OCR, and grounding. Its benchmark profile is strongest on document understanding and visual grounding, while its open weights and Apache 2.0 license provide a practical foundation for further adaptation. Explore the model and weights on Hugging Face.
