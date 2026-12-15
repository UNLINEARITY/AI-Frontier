# Amazon Ergo-1.0 - Amazon Bedrock

[Official source](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html)

## Amazon — Ergo-1.0

Amazon Ergo-1.0 is an open-weight model built for agentic coding and professional work. It is designed for complex, long-running tasks. It is a mixture-of-experts transformer with 1.1 trillion total parameters and 55 billion active for each token. On Amazon Bedrock, it runs at over 400 output tokens per second and costs $1.00 per million input tokens and $3.00 per million output tokens. The weights are open, so you can also download them from Hugging Face, run Amazon Ergo-1.0 on your own hardware, and customize it with your own data.

It is designed for complex, long-running tasks. It is a mixture-of-experts transformer with 1.1 trillion total parameters and 55 billion active for each token. On Amazon Bedrock, it runs at over 400 output tokens per second and costs $1.00 per million input tokens and $3.00 per million output tokens.

For more information about the model's development and performance, see Ergo-1.0 announcement.

Reasoning: Amazon Ergo-1.0 always reasons at a fixed effort level. Reasoning effort values from low to max are accepted but don't change how much the model reasons. A reasoning effort of none returns a 400 error.

Zero data retention: On Amazon Bedrock, Amazon Ergo-1.0 runs with Zero Data Retention (ZDR) and Zero Operator Access (ZOA), so your data is never accessed or used to train models.

Open weights: The model weights for Amazon Ergo-1.0 are available on Hugging Face for self-hosting.

Amazon Ergo-1.0 is built for developers and AI engineers working on software engineering tasks and AI agents. Its primary use cases are software engineering and agentic workflows, where an agent reasons through a problem, plans its actions, calls tools, and checks its own results. It's compatible with harnesses such as Claude Code (requires a LiteLLM proxy), Codex, Kiro, and OpenCode. For setup steps, see Use Amazon Ergo-1.0 with coding tools.

Amazon Ergo-1.0 supports Standard (on-demand), Flex, and Batch service tiers at the same rate. They are available through the same US Geo and Global cross-Region inference profiles and source Regions as Standard tier.
