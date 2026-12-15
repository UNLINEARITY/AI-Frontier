# Leanstral 1.5

[Official source](https://huggingface.co/mistralai/Leanstral-1.5-119B-A6B)

Leanstral 1.5 is an open-source code agent model designed for Lean 4, a proof assistant capable of expressing complex mathematical objects such as perfectoid spaces and software specifications like properties of Rust fragments.

Built as part of the Mistral Small 4 family, it combines multimodal capabilities and an efficient architecture, making it both performant and cost-effective compared to existing closed-source alternatives.

This is an updated model of our previously released Leanstral model.

Leanstral incorporates the following architectural choices:

MoE: 128 experts, 4 active per token

Model Size: 119B parameters with 6.5B activated per token

Context Length: 256k tokens

Multimodal Input: Accepts text and image input, producing text output

Temperature: 1.0

Reasoning Effort: 'none' → Do not use reasoning 'high' → Use reasoning (recommended for complex prompts).

Context Length: ≤ 200k tokens recommended

We recommend trying Leanstral with the lean-lsp-mcp, a standard tool for AI agents to interact with Lean. The lean-lsp-mcp README has instructions for setting up the MCP with Mistral Vibe.

Ask Leanstral to do any coding task for you, such as prove a given theorem or fix some code in your project.

Leanstral is capable of doing very long range tasks which requires hours of work. Don’t hesitate to let it work away at a problem.

![leanstral_benchmark_comparison](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d274bba0e5c7a837d69c3436113e38b4fb0857d0/objects/sha256/e4/e46f2dbb169dc0125cc4648985512bb0136fac9066c7a3f6451f4c4df8f1654e.png)
