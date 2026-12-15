# Nova 2.5 Sonic - Amazon Bedrock

[Official source](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-2-5-sonic.html)

## Model Details

Nova 2.5 Sonic is Amazon's latest speech-to-speech foundation model for building natural, real-time voice conversation applications. It delivers improved reasoning, instruction following, and tool calling accuracy over Nova 2 Sonic, along with lower latency and more concise responses. These improvements make it well suited for agentic voice applications.

Speech-to-speech — Real-time bidirectional speech understanding and generation in a single model.

Enhanced reasoning — Stronger multi-step reasoning during live conversations.

Tool use (function calling) — Higher-accuracy tool calling for agentic workflows: look up an order, check eligibility, and take action in one session.

Asynchronous tool calling — Keeps the conversation going while tools run in the background.

Cross-modal input — Mix text and voice in the same session.

Polyglot voices — Voices that speak naturally across multiple languages.

Natural turn-taking — Graceful handling of user interruptions with configurable turn detection.

Streaming text transcripts — Real-time text transcription of the voice conversation.

Amazon Bedrock offers multiple service tiers to match your workload requirements. Standard provides pay-per-token access with no commitment (set "service_tier": "default" or omit the field). Priority delivers the fastest response times for a price premium (set "service_tier": "priority"). Flex provides lower-cost access for flexible, non-time-sensitive workloads (set "service_tier": "flex"). Reserved provides dedicated throughput with a term commitment for predictable workloads; it is set at the account level rather than per request (contact your AWS account team to enable).

The default quota for Nova 2.5 Sonic is 20 concurrent InvokeModelWithBidirectionalStream sessions per AWS account in each supported Region. Contact your AWS account team to request a higher limit.
