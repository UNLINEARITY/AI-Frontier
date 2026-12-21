# GPT-Live-1.2 System Card

[Official source](https://deploymentsafety.openai.com/gpt-live-1-2)

## Introduction

GPT-Live-1.2 and GPT-Live-1.2 Quip are our latest voice models for real-time conversations. Like their predecessors, GPT-Live-1.1 and GPT-Live-1.1 Quip, both can listen and speak at the same time.

GPT-Live-1.2 is the first model in the GPT-Live family with native support for full-duplex video. When users turn on live video or share their phone screen in ChatGPT, the model continues to process what it sees and hears while it speaks. This allows it to adjust its response as the scene changes. GPT-Live-1.2 Quip supports audio only.

Both models improve on their predecessors in intelligence, multilingual capabilities, and instruction following. GPT-Live-1.2 is our most capable voice model yet and sounds more natural in conversation.

For Plus, Pro, Business, and Enterprise users, GPT-Live-1.2 is the default voice model in ChatGPT and Codex. It also powers voice calls with a Dot. Live video and screen sharing are available to these users in the ChatGPT app for iOS and Android. GPT-Live-1.2 Quip is the default voice model for Free and Go users in ChatGPT.

Developers can access GPT-Live-1.2, including its full-duplex video capabil- ities, through the OpenAI API. GPT-Live-1.2 Quip is not available through the API.

As in previous releases, each voice model serves as the frontend of a two- part system. The frontend model handles listening and speaking. It can delegate requests that require additional reasoning or tool use to a separate backend model. The frontend model cannot call tools directly. The only actions it can take are to delegate a request or end the call.

For this release, we built on existing audio safeguards and expanded our voice safety evaluations. We also introduced additional safety training, evaluations, and system-level safeguards for live video.

Under our Preparedness Framework, we assess GPT-Live-1.2 as High for biological and chemical capabilities. This is the first time a GPT-Live model has met the High threshold in any category. This assessment applies to the GPT-Live-1.2 frontend model operating independently of the backend model.

We assess GPT-Live-1.2 Quip as below High for biological and chemical ca- pabilities. We assess both frontend models as below High for cybersecurity and AI self-improvement. Section 5 describes these assessments and the additional safeguards we have implemented.
