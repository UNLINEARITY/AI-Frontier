# <picture><source media="(prefers-color-scheme: dark)" srcset="assets/branding/favicon-dark.svg"><img src="assets/branding/favicon-light.svg" width="42" alt=""></picture> AI Frontier

[中文](README_CN.md) · [Website](https://unlinearity.github.io/AI-Frontier/) · [Frontier models](LATEST_MODELS.md) · [Full catalog](catalog.csv)

**Track frontier AI, from original reports to technical insight.**

AI Frontier brings together official technical reports, model cards, and system cards from publishers, model repositories, and arXiv. Follow language and multimodal models, robotics and VLA, embodied reasoning, and world models.

**575 reports · 27 publishers · Since 2022**

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/home-en-dark.png"><img src="assets/screenshots/home-en-light.png" width="100%" alt="AI Frontier homepage with search and the model release timeline"></picture>

## Using the archive

### Model timeline

Search for a model, publisher, or report title. Select a bar in the homepage chart to focus the timeline on that quarter. Click empty space in the chart to restore the previous range. To follow a model family, select its publisher and narrow the date range on the timeline. Drag across the points to see model names and release dates.

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/timeline-en-dark.png"><img src="assets/screenshots/timeline-en-light.png" width="100%" alt="Model timeline"></picture>

### Explore techniques

Drag the word cloud and select a term to highlight related techniques. Click the term’s title to center it again. The solid line shows the share of documents that mention the term. The dashed line compares full texts or another term. Expand Reports to read the sources.

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/explore-en-dark.png"><img src="assets/screenshots/explore-en-light.png" width="100%" alt="Explore techniques"></picture>

### Five reading levels

In reports with full text, use the table of contents to find a section, then slide the control at the bottom. Peek gives a keyword overview. Skim shows paragraph openings. Gist highlights the opening words of each first sentence, and Lead shows those sentences without emphasis. Switch back to Full to check qualifications, equations, and figures before citing a passage.

**Full**

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/level0-en-dark.png"><img src="assets/screenshots/level0-en-light.png" width="100%" alt="Full"></picture>

| Lead | Gist |
| --- | --- |
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/level1-en-dark.png"><img src="assets/screenshots/level1-en-light.png" width="100%" alt="Lead"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/level2-en-dark.png"><img src="assets/screenshots/level2-en-light.png" width="100%" alt="Gist"></picture> |

| Skim | Peek |
| --- | --- |
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/level3-en-dark.png"><img src="assets/screenshots/level3-en-light.png" width="100%" alt="Skim"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/level4-en-dark.png"><img src="assets/screenshots/level4-en-light.png" width="100%" alt="Peek"></picture> |

[Browse summaries and figures](abstracts/README.md) · [Image assets](https://github.com/UNLINEARITY/AI-Frontier-Assets)

## Choose the right document

Looking for implementation details, model boundaries, or deployment safety? Start with the corresponding document type.

| Type | Main subject | Focus | Typical contents | Reports |
| --- | --- | --- | --- | ---: |
| [Technical Report](reports/technical-reports.md) | Model / training method | Implementation and experiments | Architecture, data, training, post-training, inference, benchmarks | 410 |
| [Model Card](reports/model-cards.md) | Individual model | Model description and usage boundaries | Capabilities, limitations, intended and unsuitable uses, evaluations, safety information | 79 |
| [System Card](reports/system-cards.md) | Complete product / system | Risk, safety, and deployment behavior | Red teaming, dangerous capability evaluations, jailbreaks, safety mitigations, deployment restrictions | 86 |

These are typical distinctions, not rigid boundaries. Documents can overlap or cover a model family; classification follows the publisher's designation and the document's primary purpose.

## Browse by publisher

Select a publisher to see its reports by type, with links to official sources. Reports appear in reverse order of first publication. Counts include archived reports only.

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/publishers-en-dark.png"><img src="assets/screenshots/publishers-en-light.png" width="100%" alt="Publisher matrix showing report and model counts"></picture>

| Publisher | Technical Reports | Model Cards | System Cards | Total reports |
| --- | ---: | ---: | ---: | ---: |
| [OpenAI](pdfs/openai/README.md) | 9 | 2 | 49 | 60 |
| [Anthropic](pdfs/anthropic/README.md) | 1 | 4 | 20 | 25 |
| [Google / DeepMind](pdfs/google/README.md) | 53 | 46 | 5 | 104 |
| [Meta](pdfs/meta/README.md) | 36 | 1 | 6 | 43 |
| [xAI](pdfs/xai/README.md) | 0 | 7 | 1 | 8 |
| [Mistral AI](pdfs/mistral/README.md) | 15 | 0 | 0 | 15 |
| [NVIDIA](pdfs/nvidia/README.md) | 35 | 0 | 0 | 35 |
| [DeepSeek](pdfs/deepseek/README.md) | 27 | 2 | 0 | 29 |
| [Alibaba / Qwen / Wan](pdfs/qwen/README.md) | 45 | 0 | 0 | 45 |
| [Moonshot AI / Kimi](pdfs/moonshot/README.md) | 11 | 0 | 0 | 11 |
| [Z.ai / Zhipu AI](pdfs/zai/README.md) | 19 | 0 | 0 | 19 |
| [MiniMax](pdfs/minimax/README.md) | 9 | 0 | 0 | 9 |
| [StepFun](pdfs/stepfun/README.md) | 23 | 0 | 0 | 23 |
| [Tencent / Hunyuan](pdfs/tencent/README.md) | 27 | 0 | 0 | 27 |
| [ByteDance / Seed](pdfs/bytedance/README.md) | 16 | 4 | 0 | 20 |
| [Cohere](pdfs/cohere/README.md) | 10 | 0 | 0 | 10 |
| [Microsoft / Phi / MAI](pdfs/microsoft/README.md) | 15 | 12 | 0 | 27 |
| [Amazon / Nova](pdfs/amazon/README.md) | 4 | 0 | 5 | 9 |
| [Physical Intelligence](pdfs/physical_intelligence/README.md) | 13 | 1 | 0 | 14 |
| [Figure AI](pdfs/figure/README.md) | 0 | 0 | 0 | 0 |
| [Skild AI](pdfs/skild/README.md) | 3 | 0 | 0 | 3 |
| [AgiBot](pdfs/agibot/README.md) | 14 | 0 | 0 | 14 |
| [Galaxea AI](pdfs/galaxea/README.md) | 3 | 0 | 0 | 3 |
| [Generalist AI](pdfs/generalist/README.md) | 0 | 0 | 0 | 0 |
| [Toyota Research Institute](pdfs/toyota_research_institute/README.md) | 15 | 0 | 0 | 15 |
| [1X Technologies](pdfs/1x/README.md) | 2 | 0 | 0 | 2 |
| [UBTech / Thinker](pdfs/ubtech/README.md) | 5 | 0 | 0 | 5 |

## Coverage and contributions

We review sources and frontier model selections manually. See [known coverage gaps](GAPS.md) (in Chinese) for outstanding items. To suggest a missing report, a correction, or a newer revision, open an issue or pull request with the title, publisher, official URL, and the date or version you checked.

If AI Frontier helps you find and read reports, consider giving the project a **Star** on GitHub.

Original project code and build scripts are licensed under the [MIT License](LICENSE). Original reports, source passages, figures, publisher marks, and bundled components remain subject to [NOTICE.md](NOTICE.md) and their respective authors' and publishers' rights and terms; this repository does not relicense them.

## Rights and takedown

If you are a rights holder and have concerns about any indexed passage, formatted text, figure, or mark, please contact [unlinearity@gmail.com](mailto:unlinearity@gmail.com) or open a [Rights or Takedown Request](https://github.com/UNLINEARITY/AI-Frontier/issues/new?title=Rights+or+Takedown+Request). Verified requests are reviewed and removed promptly.

## Acknowledgements

We thank the authors and publishers who share their reports, and the maintainers of the projects below.

- **Document conversion** · [MinerU](https://github.com/opendatalab/MinerU), [Pandoc](https://pandoc.org/), [pypdf](https://github.com/py-pdf/pypdf), [pdfminer.six](https://github.com/pdfminer/pdfminer.six), [PyMuPDF](https://github.com/pymupdf/PyMuPDF), [Pillow](https://python-pillow.org/)
- **Reader** · This site uses [TextFold](https://github.com/chenxiachan/textfold) by Xia Chen. We adapted it for static pages, bilingual controls, and equation layout at all five reading levels.
- **HTML and Markdown** · [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/), [lxml](https://lxml.de/), [Marked](https://github.com/markedjs/marked), [markdown-it-py](https://github.com/executablebooks/markdown-it-py), [mdit-py-plugins](https://github.com/executablebooks/mdit-py-plugins)
- **Mathematical notation** · [KaTeX](https://katex.org/), [latex2mathml](https://github.com/roniemartinez/latex2mathml)
- **Testing and publishing** · [pytest](https://pytest.org/), [Playwright](https://playwright.dev/), [GitHub Actions](https://github.com/features/actions), [GitHub Pages](https://pages.github.com/)
- [Linux DO](https://linux.do/) · Join the community to learn AI!
