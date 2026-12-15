# Microsoft Decision 1.1

[Official source](https://commandline.microsoft.com/microsoft-decision-model-ga/)

## Microsoft-Decision-1.1 is now generally available for fast, low-cost decision making

Microsoft-Decision-1.1 is now generally available in Microsoft Foundry and through OpenRouter and Vercel.

The model is powering experiences across Microsoft and has been used by more than 4,000 customers since launching in public preview last month.

decision models are designed to make calibrated decisions in the face of uncertainty across a wide range of real-world software use cases.

They choose among permitted actions, within constraints set by the developer, and provide calibrated confidence scores so applications can defer when uncertainty is high.

Today we’re announcing the general availability of Microsoft-Decision-1.1, with greater intelligence, better calibration, and more than twice the speed of our first model, all at a low cost.

It’s designed to make structured decisions in software at scale, for tasks like routing, classification, prioritization, verification, and workflow control.

And we’ve added multimodal support, so the model can now accept images, such as photos and screenshots, as part of a request.

Making intelligence foundational to software requires a model that’s smart at making decisions, fast enough to keep applications responsive, and affordable enough to embed everywhere. Achieving all three together is the main challenge of building a decision model and requires joint innovation across modeling and infrastructure.

Unlike traditional LLM inference engines optimized for generating text token by token, Microsoft-Decision-1.1 uses a custom inference engine optimized for the computational demands of decision models.

Our custom inference engine optimizes for low cost, not just low latency, by efficiently routing requests across our fleet of GPUs.

We also based on a mid-sized mixture-of-experts model, Gemma 4 26B A4B, which has enough active parameters to deliver the intelligence needed for decisions, while remaining efficient enough to run across a flexible range of hardware (A100, H100/200, GB200/300).

To get there, we combined supervised fine-tuning and reinforcement learning with hundreds of synthetic and licensed datasets spanning tens of thousands types of tasks from a wide range of industries to teach the model to make nuanced judgments rather than memorize answers, discriminate between closely related choices, recognize uncertainty, and know when to answer vs. abstain.

We also trained the model to know what it doesn’t know: to give consistent answers across similar scenarios, accurately report its level of confidence in its answers, split confidence when more than one answer is valid, and abstain when information is incomplete. This allows developers to set their own thresholds for when to act, flag, or escalate.

On the Artificial Analysis Decision Index v2.1, which scores model quality, calibration, and latency, Microsoft-Decision-1.1 scores 68, up six points from our first model and ahead of Jev 1.14, Google’s Gemini Decision 1, and OpenAI’s GPT-6 Luna (Decisions).

Microsoft-Decision-1.1 is more than twice as fast as our first model, at the same cost.
