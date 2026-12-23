# Muse Glimmer 1.5: Pushing the Frontier of Local Agentic Models

[Official source](https://research.meta.ai/blog/muse-glimmer-1-5)

## Muse Glimmer 1.5: Pushing the Frontier of Local Agentic Models

Today, we’re introducing Muse Glimmer 1.5, a 30-billion-parameter dense multimodal language model that achieves best-in-class agentic and coding performance on a Mac or PC with a single consumer GPU. It’s the same efficient architecture as Muse Glimmer 1.0, but delivers performance previously only possible with hundreds of billions of parameters. Muse Glimmer 1.5 marks a major leap in agentic and coding capability, reasons more efficiently with fewer tool calls, and runs faster on local hardware, making it the best locally deployable model of its size. Because Muse Glimmer 1.5 runs locally, you can access its capabilities whenever you need them, with or without an internet connection.

Muse Glimmer 1.5 is available now on dev.meta.ai and Hugging Face in full precision, plus two quantized variants and DFlash-2 drafters. We’re also releasing muse-inference on GitHub, an open source package optimized for running Muse Glimmer 1.5 locally. Muse Glimmer 1.5 is supported across a variety of runtimes, including llama.cpp and ExecuTorch, and can be served at-scale with vLLM and SGLang, and fine-tuned with TorchTitan.

Muse Glimmer 1.5 reliably handles complex coding tasks, multi-step agentic workflows, and knowledge work, delivering strong performance across a broad range of benchmarks. It’s natively multimodal, accepting image and video inputs for richer understanding and interaction, and carries over controllable reasoning effort from low to xhigh, plus scaffold and harness compatibility from Muse Glimmer 1.0.

Muse Glimmer 1.5 is built to run on the device you already have. We’re releasing two quantized checkpoints (INT4 and NVFP4) that reduce the model's memory footprint while closely preserving its original quality. With 4-bit KV-cache quantization, 32 GB of RAM is enough for a million tokens of context, so you can keep large codebases, long histories, and multi-step agent runs in memory. Muse Glimmer 1.5 delivers best-in-class speed across several devices leveraging quantized activations and DFlash-2 speculative-decoding drafters that ship with all the checkpoints.
