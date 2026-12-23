# ChatGPT Images 2.6 System Card

[Official source](https://deploymentsafety.openai.com/chatgpt-images-2-6)

## Introduction

ChatGPT Images 2.6 introduces new ways to create and refine visual content. The updated Sunburst and Flare models improve editing consistency, detail preservation, and responses to sketches and image annotations. Flare is optimized for faster generation, while configurable reasoning effort gives users in Chat via the model picker or developers in the API more control over generation and editing speed. This release also adds GIF generation and photo markup in both ChatGPT and the API, plus SVG output support in the API.

The core safety stack we are using with ChatGPT Images 2.6 is based on the same safety foundations of ChatGPT Images 2.5, with additional safe- guards for GIF creation. This system card describes our safety evaluations, mitigations, and limitations, including risks introduced by the new GIF feature.

![Table 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/db/db67c55a11bddf021964be767f5f5f2b8aea42cc201b60fbf9abdb3f22a2aeac.png)

Table 1: Safety Evaluations Overall Model Output: Final Unsafe Outcome

p. 5
