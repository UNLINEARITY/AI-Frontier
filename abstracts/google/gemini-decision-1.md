# Gemini Decisions API: Fast, calibrated multimodal decisions (Gemini Decision 1)

[Official source](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/)

## Gemini Decisions API: Fast, calibrated multimodal decisions

Today, we’re introducing the Gemini Decisions API, a new endpoint for fast, closed-set decisions powered by our new Gemini Decision 1 model (gemini-decision-1), available through the Gemini API in Google AI Studio.

The Decisions API gives you purpose-built primitives for bounded choices like tool selection, policy checks, model routing, and context grading. You can pass one multimodal input across text, images, audio, video, and PDFs (up to 256K tokens) along with up to 1,000 independent questions. Rather than generating answer text token by token, Gemini Decision 1 scores your candidate options in a single forward pass, returning probabilities and confidence scores in 150-250 ms end-to-end latency at $0.10 per 1M input tokens with zero output tokens billed.

On benchmarks spanning agent routing, reasoning, ranking, and multimodal understanding, Gemini Decision 1 leads across the suite, with the lowest calibration error.

Gemini Decision 1 scores options without token-by-token decoding, keeping median latency 50-100 ms of model compute (150-250 ms end-to-end), across multimodal inputs and contexts up to 16K tokens, remaining nearly flat from 1 to 100 questions per request. With zero output tokens billed, Gemini Decision 1 with the Decisions API is nearly 5x cheaper across the shared benchmark suite than Gemini 3.5 Flash-Lite with the Interactions API.

![Comparison of Gemini Decision and other APIs against various benchmarks](../../figures/google/gemini-decision-1/figure-01.png)

On benchmarks spanning agent routing, reasoning, ranking, and multimodal understanding, Gemini Decision 1 leads across the suite, with the lowest calibration error.

![Comparison of the Decisions API and other APIs to benchmark](../../figures/google/gemini-decision-1/figure-02.png)

![Gemini detected a spill with a next_action wipe_with_cloth](../../figures/google/gemini-decision-1/figure-03.png)
