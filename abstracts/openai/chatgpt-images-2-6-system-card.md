# ChatGPT Images 2.6 System Card

[Official source](https://deploymentsafety.openai.com/chatgpt-images-2-6)

## Introduction

ChatGPT Images 2.6 introduces new ways to create and refine visual content. The updated Sunburst and Flare models improve editing consistency, detail preservation, and responses to sketches and image annotations. Flare is optimized for faster generation, while configurable reasoning effort gives users in Chat via the model picker or developers in the API more control over generation and editing speed. This release also adds GIF generation and photo markup in both ChatGPT and the API, plus SVG output support in the API.

The core safety stack we are using with ChatGPT Images 2.6 is based on the same safety foundations of ChatGPT Images 2.5, with additional safe- guards for GIF creation. This system card describes our safety evaluations, mitigations, and limitations, including risks introduced by the new GIF feature.

![Table 1](../../figures/openai/chatgpt-images-2-6-system-card/figure-01.png)

Table 1: Safety Evaluations Overall Model Output: Final Unsafe Outcome

p. 5
