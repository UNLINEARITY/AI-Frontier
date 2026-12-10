# AI Frontier

[中文](README_CN.md)

![AI Frontier](assets/branding/ai-frontier-banner.png)

**Track frontier AI, from original reports to technical insight.**

[Website](https://unlinearity.github.io/AI-Frontier/) · [Frontier models](LATEST_MODELS.md) · [Full catalog](catalog.csv)

An open research archive for understanding how frontier AI models are built, evaluated, and deployed. Coverage spans language and multimodal models, robotics and VLA, embodied reasoning, and world models. We bring official technical reports, model cards, and system cards into one place, and are building toward readable sources, grounded technical analysis, and ongoing release tracking.

**440 reports · 27 publishers · 2022 onward**

**Available today:** official report indexes, a searchable bilingual website with source reading pages and figure previews, and [frontier report summaries with core figures](abstracts/README.md). Reading pages also include contents and foldable OCR full text with figures, tables, and formulas, powered by [TextFold](https://github.com/chenxiachan/textfold). Structured analysis and automated tracking are the next stages.

**Star AI Frontier to keep the sources close and follow the archive as it grows.**

## Choose the right document

Looking for implementation details, model boundaries, or deployment safety? Start with the corresponding document type.

| Type | Main subject | Focus | Typical contents | Reports |
| --- | --- | --- | --- | ---: |
| [Technical Report](reports/technical-reports.md) | Model / training method | Implementation and experiments | Architecture, data, training, post-training, inference, benchmarks | 318 |
| [Model Card](reports/model-cards.md) | Individual model | Model description and usage boundaries | Capabilities, limitations, intended and unsuitable uses, evaluations, safety information | 61 |
| [System Card](reports/system-cards.md) | Complete product / system | Risk, safety, and deployment behavior | Red teaming, dangerous capability evaluations, jailbreaks, safety mitigations, deployment restrictions | 61 |

These are typical distinctions, not rigid boundaries. Documents can overlap or cover a model family; classification follows the publisher's designation and the document's primary purpose.

## Browse by publisher

Pick a lab to find its reports and official source links. Each publisher has separate Technical Report, Model Card, and System Card folders. Each directory is ordered by recorded first publication date, newest first.

Click a count to open that publisher's collection for the document type. Counts include indexed reports.

| Publisher | Technical Reports | Model Cards | System Cards | Total reports |
| --- | ---: | ---: | ---: | ---: |
| [OpenAI](pdfs/openai/README.md) | [6](pdfs/openai/technical-reports/README.md) | [1](pdfs/openai/model-cards/README.md) | [36](pdfs/openai/system-cards/README.md) | 43 |
| [Anthropic](pdfs/anthropic/README.md) | [0](pdfs/anthropic/technical-reports/README.md) | [4](pdfs/anthropic/model-cards/README.md) | [18](pdfs/anthropic/system-cards/README.md) | 22 |
| [Google / DeepMind](pdfs/google/README.md) | [48](pdfs/google/technical-reports/README.md) | [34](pdfs/google/model-cards/README.md) | [1](pdfs/google/system-cards/README.md) | 83 |
| [Meta](pdfs/meta/README.md) | [29](pdfs/meta/technical-reports/README.md) | [0](pdfs/meta/model-cards/README.md) | [2](pdfs/meta/system-cards/README.md) | 31 |
| [xAI](pdfs/xai/README.md) | [0](pdfs/xai/technical-reports/README.md) | [7](pdfs/xai/model-cards/README.md) | [1](pdfs/xai/system-cards/README.md) | 8 |
| [Mistral AI](pdfs/mistral/README.md) | [11](pdfs/mistral/technical-reports/README.md) | [0](pdfs/mistral/model-cards/README.md) | [0](pdfs/mistral/system-cards/README.md) | 11 |
| [NVIDIA](pdfs/nvidia/README.md) | [27](pdfs/nvidia/technical-reports/README.md) | [0](pdfs/nvidia/model-cards/README.md) | [0](pdfs/nvidia/system-cards/README.md) | 27 |
| [DeepSeek](pdfs/deepseek/README.md) | [23](pdfs/deepseek/technical-reports/README.md) | [2](pdfs/deepseek/model-cards/README.md) | [0](pdfs/deepseek/system-cards/README.md) | 25 |
| [Alibaba / Qwen / Wan](pdfs/qwen/README.md) | [41](pdfs/qwen/technical-reports/README.md) | [0](pdfs/qwen/model-cards/README.md) | [0](pdfs/qwen/system-cards/README.md) | 41 |
| [Moonshot AI / Kimi](pdfs/moonshot/README.md) | [10](pdfs/moonshot/technical-reports/README.md) | [0](pdfs/moonshot/model-cards/README.md) | [0](pdfs/moonshot/system-cards/README.md) | 10 |
| [Z.ai / Zhipu AI](pdfs/zai/README.md) | [18](pdfs/zai/technical-reports/README.md) | [0](pdfs/zai/model-cards/README.md) | [0](pdfs/zai/system-cards/README.md) | 18 |
| [MiniMax](pdfs/minimax/README.md) | [6](pdfs/minimax/technical-reports/README.md) | [0](pdfs/minimax/model-cards/README.md) | [0](pdfs/minimax/system-cards/README.md) | 6 |
| [StepFun](pdfs/stepfun/README.md) | [18](pdfs/stepfun/technical-reports/README.md) | [0](pdfs/stepfun/model-cards/README.md) | [0](pdfs/stepfun/system-cards/README.md) | 18 |
| [Tencent / Hunyuan](pdfs/tencent/README.md) | [21](pdfs/tencent/technical-reports/README.md) | [0](pdfs/tencent/model-cards/README.md) | [0](pdfs/tencent/system-cards/README.md) | 21 |
| [ByteDance / Seed](pdfs/bytedance/README.md) | [14](pdfs/bytedance/technical-reports/README.md) | [4](pdfs/bytedance/model-cards/README.md) | [0](pdfs/bytedance/system-cards/README.md) | 18 |
| [Cohere](pdfs/cohere/README.md) | [8](pdfs/cohere/technical-reports/README.md) | [0](pdfs/cohere/model-cards/README.md) | [0](pdfs/cohere/system-cards/README.md) | 8 |
| [Microsoft / Phi / MAI](pdfs/microsoft/README.md) | [12](pdfs/microsoft/technical-reports/README.md) | [8](pdfs/microsoft/model-cards/README.md) | [0](pdfs/microsoft/system-cards/README.md) | 20 |
| [Amazon / Nova](pdfs/amazon/README.md) | [4](pdfs/amazon/technical-reports/README.md) | [0](pdfs/amazon/model-cards/README.md) | [3](pdfs/amazon/system-cards/README.md) | 7 |
| [Physical Intelligence](pdfs/physical_intelligence/README.md) | [12](pdfs/physical_intelligence/technical-reports/README.md) | [1](pdfs/physical_intelligence/model-cards/README.md) | [0](pdfs/physical_intelligence/system-cards/README.md) | 13 |
| [Figure AI](pdfs/figure/README.md) | [0](pdfs/figure/technical-reports/README.md) | [0](pdfs/figure/model-cards/README.md) | [0](pdfs/figure/system-cards/README.md) | 0 |
| [Skild AI](pdfs/skild/README.md) | [0](pdfs/skild/technical-reports/README.md) | [0](pdfs/skild/model-cards/README.md) | [0](pdfs/skild/system-cards/README.md) | 0 |
| [AgiBot](pdfs/agibot/README.md) | [5](pdfs/agibot/technical-reports/README.md) | [0](pdfs/agibot/model-cards/README.md) | [0](pdfs/agibot/system-cards/README.md) | 5 |
| [Galaxea AI](pdfs/galaxea/README.md) | [2](pdfs/galaxea/technical-reports/README.md) | [0](pdfs/galaxea/model-cards/README.md) | [0](pdfs/galaxea/system-cards/README.md) | 2 |
| [Generalist AI](pdfs/generalist/README.md) | [0](pdfs/generalist/technical-reports/README.md) | [0](pdfs/generalist/model-cards/README.md) | [0](pdfs/generalist/system-cards/README.md) | 0 |
| [Toyota Research Institute](pdfs/toyota_research_institute/README.md) | [1](pdfs/toyota_research_institute/technical-reports/README.md) | [0](pdfs/toyota_research_institute/model-cards/README.md) | [0](pdfs/toyota_research_institute/system-cards/README.md) | 1 |
| [1X Technologies](pdfs/1x/README.md) | [1](pdfs/1x/technical-reports/README.md) | [0](pdfs/1x/model-cards/README.md) | [0](pdfs/1x/system-cards/README.md) | 1 |
| [UBTech / Thinker](pdfs/ubtech/README.md) | [1](pdfs/ubtech/technical-reports/README.md) | [0](pdfs/ubtech/model-cards/README.md) | [0](pdfs/ubtech/system-cards/README.md) | 1 |

## Why follow AI Frontier?

- **Go straight to the source.** Official publisher reports and links, together in one index.
- **Compare across labs.** Find training methods, evaluation results, and safety disclosures across technical reports and model cards.
- **Trace what changed.** Publication dates and revisions are recorded separately; the latest verified revision is retained locally for duplicate reports.

The [full catalog](catalog.csv) includes dates, versions, sources, and file verification details. Known omissions and uncertain dates are listed in [coverage and gaps](GAPS.md) (currently maintained in Chinese). Publisher and document-type directories have separate English and Chinese READMEs; report titles and original PDFs retain their source language.

## Help build the reference shelf

Found a missing report, a newer revision, or a broken link? Open an issue or pull request with the report title, publisher, and official source. A single good source link helps make the collection more useful for everyone.

### Improve the full text

Every report's full text is a directly editable Markdown file at `reader-content/<publisher>/<report>/fulltext.md`. To fix a typo, restore a dropped footnote, or correct a misread number: edit the Markdown, add the image to the same directory's `images/` folder if needed, and open a pull request. GitHub renders the file with its images and math. CI builds the site from your edit and checks that every referenced image exists and matches its recorded checksum — no OCR or PDF tooling required on your side.

If this archive saves you a search, give it a **Star** or share it with someone reading AI papers.

## From sources to insight

The original reports are the foundation. The longer-term goal is a research workflow that helps readers follow releases, inspect technical evidence, and understand what changed.

| Stage | What it helps you do | Status |
| --- | --- | --- |
| Original sources | Find official reports, source links, dates, and archived revisions | Available |
| Readable sources | Read summaries and foldable OCR full text, navigate sections, and inspect figures, tables, and formulas | Available |
| Technical analysis | Examine architecture, data, training, post-training, inference, and evaluation details with source references | Planned |
| Continuous tracking | Follow new model releases and report revisions through automated monitoring and update histories | Planned |

The bilingual website makes the archive searchable. Sources and frontier selections are curated manually.

## Scope and attribution

This growing collection covers official model and model-family reports from 2022 onward, including technical reports, model cards, and system cards. Sources are publisher websites, official repositories, and author-submitted arXiv papers. Coverage is not yet exhaustive. For arXiv entries, the recorded first publication date is the first submission date; unknown dates are left unspecified.

Original reports are available from their publishers. Copyrights and terms of use remain with the original rights holders; this repository does not relicense the reports.
