# Grok Imagine Image 2.0

[Official source](https://docs.x.ai/developers/model-capabilities/images/generation)

## Image generation

Generate images from text prompts with Grok image models. The API supports batch generation of multiple images, and control over aspect ratio, resolution, and quality.

You can specify different resolutions of the output image with the resolution parameter. Currently supported image resolutions are: 1k (default when omitted) 2k

Control generation quality with the optional quality parameter. Allowed values are low, medium, and auto. When omitted, the default is auto, which lets the service choose the quality for each request. Auto currently uses low for image generation and medium for image editing. Images are billed at the quality they are served at (see Pricing). Pass low or medium to pin a specific quality. The parameter is only supported for grok-imagine-image-2.0.

Control the output format with the response_format parameter. When omitted, the default is url, which returns temporary hosted URLs. For embedding images directly without downloading, request base64:

Image generation normally completes within the request. For long-running batches, or to avoid holding a connection open, set deferred: true on /v1/images/generations or /v1/images/edits. The request returns a request_id immediately; poll GET /v1/images/{request_id} for the result. Deferred requests support response_format: "url" only (the default). Results are stored alongside deferred chat completions and retained for 24 hours. The poll response carries a status: pending (HTTP 202): still generating done (HTTP 200): data and usage are populated, in the same shape as a synchronous response failed (HTTP 200): error holds a code and message

When you need to generate multiple images with different prompts, such as generating unrelated images in parallel, use AsyncClient with asyncio.gather to fire requests concurrently. This is significantly faster than issuing them one at a time. If you want multiple variations from the same prompt, use sample_batch() with the n parameter` instead. That generates all images in a single request and is the most efficient approach for same-prompt generation.
