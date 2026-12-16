# Step 5 Preview

[Official source](https://platform.stepfun.ai/docs/en/guides/models/step-5-preview)

Step 5 Preview is StepFun’s flagship model for agentic work. It delivers frontier-level performance across software engineering and professional knowledge work, with particular strength in finance. It natively supports text, image, and video input and provides a 1M-token context window, making it suitable for tasks that require large amounts of information, tool calls, and continuous progress toward a deliverable.

At a glance Specification Step 5 Preview Model ID step-5-preview Context window 1M tokens Input types Text, images, and video Output type Text Maximum input 1M tokens Maximum output 64k tokens

Long-context understanding and reasoning Analyze long documents, multiple source materials, and conversation history within a 1M-token context.Typical tasks: cross-document question answering and research material organization.

Programming and software engineering Work across multiple programming languages and engineering tasks, with tools to advance development, modification, and verification.Typical tasks: troubleshooting, code changes, and test creation.

Multi-step Agent tasks Use tools provided by an application to retrieve information, process documents, and continue through multi-step work.Typical tasks: deep research and analytical reporting.

Multimodal understanding Combine images, video, and text to extract and analyze multimodal information.Typical tasks: chart analysis, screenshot question answering, and video summarization.

Software development: Combine code, dependency information, and error logs to locate problems, modify code, and recommend tests. Long-document processing: Organize multiple sources in a long context, extract and summarize information, and cross-check details. Research and analysis: Work with search, code execution, or document tools to break down tasks and produce structured results. Multimodal understanding: Analyze screenshots, charts, and video, and output conclusions in a specified format. Tools, search, and code execution capabilities are provided by the application that integrates the model; the model does not itself access your local environment or external services.

Image and video input Item Supported range Image input method URL or Base64 Image formats JPG/JPEG, PNG, WebP, and static GIF Images per request Up to 60 images Image detail level low, high Video input method URL, Base64, or a stepfile:// reference from the Files API Video formats MP4, QuickTime, and Matroska Video URL limit Individual MP4 files under 128 MB; less than 5 minutes is recommended

Step 5 Preview is billed based on actual input and output token usage. For current prices, cache billing rules, and account rate limits, see Pricing and Rate Limits.
