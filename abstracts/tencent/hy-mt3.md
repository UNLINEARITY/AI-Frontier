# Hy-MT3: More Accurate, Robust and Practical Multilingual Translation Models in the Wild

[Official source](https://arxiv.org/abs/2611.27673)

## Abstract

Hy-MT3 is the third generation of the Hunyuan multilingual translation model family, including Hy-MT3-1.8B, Hy-MT3-7B and Hy-MT3-30B-A3B (MoE). Compared with Hy-MT2, Hy-MT3 translates more accurately, more completely and more faithfully to user constraints: on real-world scenario data, the share of samples with mistranslations is reduced by 43%, omissions or additions by 74%, and instruction-following errors by 40%, while language coverage is expanded from 38 to 102 languages. With only 3B activated parameters, Hy-MT3-30B-A3B achieves the best overall performance among all evaluated models in non-thinking mode, including flagship models such as Qwen3.8- Max, Kimi-K3.1-Pro and DeepSeek-V4.1-Flash, and approaches the strongest closed- source thinking models such as GPT-6.1-Sol and Gemini-4-Argon, while surpassing models that consume more than 30× its inference compute. Beyond general translation, Hy-MT3 is optimized for two industrial scenarios. For game localization, built with high- quality game-domain data and a professional evaluation system from the Honor of Kings team, Hy-MT3-30B-A3B matches or outperforms strong closed-source models such as Gemini 3.1 Pro on all core metrics, and can be plugged into game development pipelines through the open-source toolchain TiMiHOKGameTranslator. For image translation, Hy-MT3 improves context understanding and error correction to better tolerate OCR errors, achieving the best result among models of comparable size. Finally, we open- source TransRubric, a rubric-based automatic evaluation suite for translation, which outperforms other evaluation schemes on the WMT26 metrics shared task test set and is more stable with respect to human evaluation.

https://huggingface.co/collections/tencent/hy-mt3 https://github.com/Tencent-Hunyuan/Hy-MT3

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/73/73cada3cebb4ece4ec2a36f430a8cc226cb77a16f19632ba8fab091725b04ac7.png)

Figure 1: Overall performance of Hy-MT3 and representative baselines. General Translation is the average over FLORES-200, FLORES-200 low-resource, WMT26 and Mandarin⇔Minority translation (Table 2); WildMTBench-202611 is built from the latest real-world scenario data; IFMTBench measures translation

p. 1

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/c9/c96b765489973540f43d53346a228413b848cde3e3092d02cb2f8f757e4f6a50.png)

Figure 3: General translation quality versus inference compute. The x-axis is the estimated inference compute per test sample, approximately 2× activated parameters × generated tokens (including thinking tokens), in log scale. The y-axis is the average TransRubric score in Table 2. Arrows connect the non-

p. 6

![Figure 5](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/a7/a7182d174aef7cb30db68e07dc6d2308e8558d33af4bbda172c8a990db0be5f6.png)

Figure 5: Share of samples containing each error type on WildMTBench-202611, Hy-MT2-30B-A3B versus Hy-MT3-30B-A3B (Table 5b). Labels above each pair give the relative reduction.

p. 9
