# <picture><source media="(prefers-color-scheme: dark)" srcset="assets/branding/favicon-dark.svg"><img src="assets/branding/favicon-light.svg" width="42" alt=""></picture> AI Frontier

[English](README.md) · [在线浏览](https://unlinearity.github.io/AI-Frontier/cn/) · [前沿模型](LATEST_MODELS_CN.md) · [完整索引](catalog.csv)

**持续追踪前沿 AI，从原始报告走向技术洞察。**

AI Frontier 汇集厂商官网、模型仓库和 arXiv 上的官方技术报告、模型卡与系统卡，覆盖语言与多模态模型、机器人与 VLA、具身推理和世界模型。

**575 份报告 · 27 家厂商 · 2022 年起**

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/home-cn-dark.png"><img src="assets/screenshots/home-cn-light.png" width="100%" alt="AI Frontier 首页搜索与模型发布时间线"></picture>

## 如何使用资料库

### 模型时间线

在首页输入模型名、厂商名或报告标题即可搜索。点击首页柱状图中的柱子，时间线会聚焦到对应季度。点击图表空白处可恢复之前的时间范围。想跟踪一个模型家族，可以先选厂商，再缩小时间范围，沿时间线拖动查看模型名称和发布日期。

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/timeline-cn-dark.png"><img src="assets/screenshots/timeline-cn-light.png" width="100%" alt="模型时间线"></picture>

### 技术探索

拖动词云，点选术语即可高亮相关技术。点击详情标题，可将选中的词移回中央。实线表示提到该术语的文档占比，虚线默认只统计全文，也可以选择另一术语作对比。展开「相关报告」可阅读原文。

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/explore-cn-dark.png"><img src="assets/screenshots/explore-cn-light.png" width="100%" alt="技术探索"></picture>

### 五档阅读

打开提供全文的报告，用目录定位章节，再滑动底部的档位条。「关键词」便于浏览章节结构，「速读」展示段落开头，「重点」突出首句中的起始词语，「首句」则完整显示各段第一句。引用前请切回「全文」，核对上下文、限定条件和相关图表。

**全文**

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/level0-cn-dark.png"><img src="assets/screenshots/level0-cn-light.png" width="100%" alt="全文"></picture>

| 首句 | 重点 |
| --- | --- |
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/level1-cn-dark.png"><img src="assets/screenshots/level1-cn-light.png" width="100%" alt="首句"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/level2-cn-dark.png"><img src="assets/screenshots/level2-cn-light.png" width="100%" alt="重点"></picture> |

| 速读 | 关键词 |
| --- | --- |
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/level3-cn-dark.png"><img src="assets/screenshots/level3-cn-light.png" width="100%" alt="速读"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/level4-cn-dark.png"><img src="assets/screenshots/level4-cn-light.png" width="100%" alt="关键词"></picture> |

[浏览概要原文与核心图片](abstracts/README_CN.md) · [图片资源仓库](https://github.com/UNLINEARITY/AI-Frontier-Assets)

## 按类型找报告

想看技术实现、模型使用边界，还是产品部署安全？从对应类型开始。

| 类型 | 主要对象 | 重点 | 常见内容 | 报告数量 |
| --- | --- | --- | --- | ---: |
| [Technical Report](reports/technical-reports_CN.md) | 模型/训练方法 | 技术实现与实验 | 架构、数据、训练、后训练、推理、基准评测 | 410 |
| [Model Card](reports/model-cards_CN.md) | 单个模型 | 模型说明与使用边界 | 能力、限制、适用场景、不适用场景、评测、安全信息 | 79 |
| [System Card](reports/system-cards_CN.md) | 完整产品/系统 | 风险、安全、部署表现 | 红队测试、危险能力评估、越狱、风险缓解措施、部署限制 | 86 |

这是常见区分，文档内容可能交叉，也可能覆盖整个模型家族；分类以官方命名与文档主要用途为准。

## 按厂商浏览

点击厂商名称，按类型查看报告和官方来源。目录按首次发表日期从新到旧排列，表中数量仅统计已归档报告。

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/screenshots/publishers-cn-dark.png"><img src="assets/screenshots/publishers-cn-light.png" width="100%" alt="厂商矩阵与各厂商的报告和模型数量"></picture>

| 厂商 | 技术报告 | 模型卡 | 系统卡 | 报告总数 |
| --- | ---: | ---: | ---: | ---: |
| [OpenAI](pdfs/openai/README_CN.md) | 9 | 2 | 49 | 60 |
| [Anthropic](pdfs/anthropic/README_CN.md) | 1 | 4 | 20 | 25 |
| [Google / DeepMind](pdfs/google/README_CN.md) | 53 | 46 | 5 | 104 |
| [Meta](pdfs/meta/README_CN.md) | 36 | 1 | 6 | 43 |
| [xAI](pdfs/xai/README_CN.md) | 0 | 7 | 1 | 8 |
| [Mistral AI](pdfs/mistral/README_CN.md) | 15 | 0 | 0 | 15 |
| [NVIDIA](pdfs/nvidia/README_CN.md) | 35 | 0 | 0 | 35 |
| [DeepSeek](pdfs/deepseek/README_CN.md) | 27 | 2 | 0 | 29 |
| [Alibaba / Qwen / Wan](pdfs/qwen/README_CN.md) | 45 | 0 | 0 | 45 |
| [Moonshot AI / Kimi](pdfs/moonshot/README_CN.md) | 11 | 0 | 0 | 11 |
| [智谱 / Z.ai](pdfs/zai/README_CN.md) | 19 | 0 | 0 | 19 |
| [MiniMax](pdfs/minimax/README_CN.md) | 9 | 0 | 0 | 9 |
| [StepFun](pdfs/stepfun/README_CN.md) | 23 | 0 | 0 | 23 |
| [Tencent / Hunyuan](pdfs/tencent/README_CN.md) | 27 | 0 | 0 | 27 |
| [ByteDance / Seed](pdfs/bytedance/README_CN.md) | 16 | 4 | 0 | 20 |
| [Cohere](pdfs/cohere/README_CN.md) | 10 | 0 | 0 | 10 |
| [Microsoft / Phi / MAI](pdfs/microsoft/README_CN.md) | 15 | 12 | 0 | 27 |
| [Amazon / Nova](pdfs/amazon/README_CN.md) | 4 | 0 | 5 | 9 |
| [Physical Intelligence](pdfs/physical_intelligence/README_CN.md) | 13 | 1 | 0 | 14 |
| [Figure AI](pdfs/figure/README_CN.md) | 0 | 0 | 0 | 0 |
| [Skild AI](pdfs/skild/README_CN.md) | 3 | 0 | 0 | 3 |
| [AgiBot](pdfs/agibot/README_CN.md) | 14 | 0 | 0 | 14 |
| [Galaxea AI](pdfs/galaxea/README_CN.md) | 3 | 0 | 0 | 3 |
| [Generalist AI](pdfs/generalist/README_CN.md) | 0 | 0 | 0 | 0 |
| [Toyota Research Institute](pdfs/toyota_research_institute/README_CN.md) | 15 | 0 | 0 | 15 |
| [1X Technologies](pdfs/1x/README_CN.md) | 2 | 0 | 0 | 2 |
| [UBTech / Thinker](pdfs/ubtech/README_CN.md) | 5 | 0 | 0 | 5 |

## 收录范围与补充方式

报告来源和前沿模型清单由人工核对，尚未覆盖的内容见[待补清单](GAPS.md)。如发现遗漏、错误或更新版本，欢迎提交 Issue 或 Pull Request，附上报告标题、发布机构、官方链接和核对过的日期或版本。

如果 AI Frontier 帮你更方便地查找和阅读报告，欢迎在 GitHub 上给项目一个 **Star**。

本项目原创代码与构建脚本采用 [MIT 许可证](LICENSE)。原始报告、原文摘要、原图、厂商标识及内置第三方组件的权利与使用条款见 [NOTICE.md](NOTICE.md) 并归各自权利人所有，本仓库不另行授权。

## 版权声明与下架通道

如原权利人对本站收录的原文段落、文本提取与转换内容、图片或标识有任何异议，请通过邮箱 [unlinearity@gmail.com](mailto:unlinearity@gmail.com) 或提交 [版权或下架请求 Issue](https://github.com/UNLINEARITY/AI-Frontier/issues/new?title=Rights+or+Takedown+Request) 联系我们，核实后会尽快处理并移除。

## 致谢

感谢公开报告的作者和发布机构，也感谢以下项目的开发者与维护者。

- **文档转换** · [MinerU](https://github.com/opendatalab/MinerU)、[Pandoc](https://pandoc.org/)、[pypdf](https://github.com/py-pdf/pypdf)、[pdfminer.six](https://github.com/pdfminer/pdfminer.six)、[PyMuPDF](https://github.com/pymupdf/PyMuPDF)、[Pillow](https://python-pillow.org/)
- **阅读器** · 本站使用了 Xia Chen 开发的 [TextFold](https://github.com/chenxiachan/textfold)，并针对静态页面、中英文界面和五档阅读下的公式排版进行了适配。
- **网页与 Markdown 解析** · [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/)、[lxml](https://lxml.de/)、[Marked](https://github.com/markedjs/marked)、[markdown-it-py](https://github.com/executablebooks/markdown-it-py)、[mdit-py-plugins](https://github.com/executablebooks/mdit-py-plugins)
- **公式排版** · [KaTeX](https://katex.org/)、[latex2mathml](https://github.com/roniemartinez/latex2mathml)
- **测试与发布** · [pytest](https://pytest.org/)、[Playwright](https://playwright.dev/)、[GitHub Actions](https://github.com/features/actions)、[GitHub Pages](https://pages.github.com/)
- [Linux DO](https://linux.do/)：学 AI，上 L 站！
