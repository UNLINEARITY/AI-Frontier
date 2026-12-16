"""Download the curated official PDF list and maintain its verifiable index."""

import argparse
import csv
import hashlib
import io
import json
import re
import time
import urllib.request

from model_groups import CATEGORY_GROUPS, model_groups
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 100 * 1024 * 1024
VENDORS = {
    "openai": "OpenAI", "anthropic": "Anthropic", "google": "Google / DeepMind",
    "meta": "Meta", "xai": "xAI", "mistral": "Mistral AI", "nvidia": "NVIDIA",
    "deepseek": "DeepSeek", "qwen": "Alibaba / Qwen / Wan", "moonshot": "Moonshot AI / Kimi",
    "zai": "智谱 / Z.ai", "minimax": "MiniMax",
    "stepfun": "StepFun", "tencent": "Tencent / Hunyuan",
    "bytedance": "ByteDance / Seed", "cohere": "Cohere",
    "microsoft": "Microsoft / Phi / MAI", "amazon": "Amazon / Nova",
    "physical_intelligence": "Physical Intelligence", "figure": "Figure AI",
    "skild": "Skild AI", "agibot": "AgiBot", "galaxea": "Galaxea AI", "generalist": "Generalist AI",
    "toyota_research_institute": "Toyota Research Institute", "1x": "1X Technologies",
    "ubtech": "UBTech / Thinker",
}
DOCUMENT_TYPES = {
    "technical_report": ("Technical Report", "technical-reports.md"),
    "model_card": ("Model Card", "model-cards.md"),
    "system_card": ("System Card", "system-cards.md"),
}
MODEL_CATEGORIES = {
    "general": ("General & reasoning", "通用与推理"),
    "coding": ("Coding", "编程"),
    "vision": ("Vision", "视觉理解"),
    "image": ("Image generation", "图像生成"),
    "video": ("Video generation", "视频生成"),
    "realtime": ("Real-time audio", "实时语音"),
    "audio": ("Audio understanding", "语音理解"),
    "transcription": ("Speech recognition", "语音识别"),
    "speech": ("Speech generation", "语音生成"),
    "music": ("Music generation", "音乐生成"),
    "translation": ("Translation", "翻译"),
    "ocr": ("Document understanding", "文档理解"),
    "embedding": ("Embeddings", "向量嵌入"),
    "reranking": ("Reranking", "重排序"),
    "robotics": ("Robotics & VLA", "机器人与 VLA"),
    "navigation": ("Robot navigation", "机器人导航"),
    "manipulation": ("Robot manipulation", "机器人操作"),
    "virtual_agent": ("Virtual embodied agents", "虚拟具身智能体"),
    "embodied_reasoning": ("Embodied reasoning & planning", "具身推理与规划"),
    "world": ("World models & simulation", "世界模型与仿真"),
    "3d": ("3D generation", "3D 生成"),
    "science": ("Scientific research", "科学研究"),
    "medical": ("Medical", "医疗"),
    "security": ("Security", "安全"),
}
FIELDS = ["vendor", "title", "document_type", "published_date", "source_updated_date",
          "version", "source_url", "pdf_url", "resolved_url", "local_path", "retrieved_at",
          "sha256", "size_bytes", "pages", "status", "notes"]


def inspect_pdf(data):
    if not data.startswith(b"%PDF-"):
        raise ValueError("Response is not a PDF")
    if len(data) > LIMIT:
        raise ValueError("PDF exceeds GitHub's 100 MiB ordinary Git limit")
    reader = PdfReader(io.BytesIO(data), strict=False)
    pages = len(reader.pages)
    if not pages:
        raise ValueError("PDF has no pages")
    return hashlib.sha256(data).hexdigest(), pages


def read_catalog():
    path = ROOT / "catalog.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fetch_one(source, previous, refresh):
    row = {key: str(source.get(key, "")) for key in FIELDS}
    row["status"] = "pending"
    old = previous.get((row["vendor"], row["pdf_url"]))
    if old and old["status"] == "archived" and not refresh:
        path = ROOT / old["local_path"]
        if path.is_file():
            digest, pages = inspect_pdf(path.read_bytes())
            if digest != old["sha256"]:
                raise ValueError(f"Local hash mismatch: {path}")
            return {**old, **{k: row[k] for k in ["title", "document_type", "published_date",
                    "source_updated_date", "source_url", "notes"]}, "pages": str(pages)}
    if not row["pdf_url"]:
        row["status"] = "missing_pdf"
        return row
    try:
        urls = [row["pdf_url"], *source.get("alternate_pdf_urls", [])]
        arxiv = re.fullmatch(r"https://arxiv.org/pdf/(\d{4}\.\d{4,5})(v\d+)", row["pdf_url"])
        if arxiv:
            urls += [f"https://arxiv.org/pdf/{arxiv[1]}", f"https://arxiv.org/pdf/{arxiv[1]}{arxiv[2]}.pdf",
                     f"https://arxiv.org/pdf/{arxiv[1]}.pdf", f"https://export.arxiv.org/pdf/{arxiv[1]}{arxiv[2]}"]
        last_error = None
        for attempt in range(max(3, len(urls))):
            try:
                url = urls[min(attempt, len(urls) - 1)]
                request = urllib.request.Request(url, headers={
                    "User-Agent": "Mozilla/5.0 (AI-Frontier-PDF-Archive/1.0)"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    if int(response.headers.get("Content-Length", "0")) > LIMIT:
                        raise ValueError(f"PDF exceeds 100 MiB ({response.headers['Content-Length']} bytes); official link retained")
                    data = response.read(LIMIT + 1)
                    row["resolved_url"] = response.geturl()
                digest, pages = inspect_pdf(data)
                if arxiv and url != row["pdf_url"]:
                    # An unversioned endpoint must prove that it served the requested revision.
                    text = "".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages[:2])
                    if not re.search(re.escape(arxiv[1]) + re.escape(arxiv[2]) + r"\b", text):
                        raise ValueError("Alternate arXiv PDF does not prove the requested version")
                break
            except Exception as error:
                last_error = error
                if "exceeds" in str(error) and "MiB" in str(error):
                    raise
                if attempt == max(3, len(urls)) - 1:
                    raise last_error
                time.sleep(2 ** (attempt + 1))
        now = datetime.now(timezone.utc)
        version = row["version"] or f"snapshot-{now:%Y-%m-%d}"
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", source["slug"]):
            raise ValueError("Invalid report slug")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", version):
            raise ValueError("Invalid version")
        # Retrieval dates belong in the catalog, not in the public filename.
        name = source["slug"] if re.fullmatch(r"snapshot-\d{4}-\d{2}-\d{2}", version) else f"{source['slug']}--{version}"
        type_directory = Path(DOCUMENT_TYPES[row["document_type"]][1]).stem
        path = ROOT / "pdfs" / row["vendor"] / type_directory / f"{name}.pdf"
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            path = path.with_stem(f"{path.stem}--{digest[:8]}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temporary = path.with_suffix(".part")
            temporary.write_bytes(data)
            temporary.replace(path)
        row.update(version=version, local_path=path.relative_to(ROOT).as_posix(),
                   retrieved_at=now.isoformat(timespec="seconds"), sha256=digest,
                   size_bytes=str(len(data)), pages=str(pages), status="archived")
        print(f"OK {row['vendor']}: {row['title']} ({len(data) / 1048576:.2f} MiB)", flush=True)
    except Exception as error:
        # A failed refresh must not discard the previously archived artifact.
        if old and old["status"] == "archived":
            return {**old, "notes": f"Refresh failed: {error}; {source.get('notes', '')}"}
        row["status"] = "oversized" if "exceeds" in str(error) and "MiB" in str(error) else "failed"
        row["notes"] = f"{row['notes']} Download failed: {type(error).__name__}: {error}".strip()
        print(f"FAIL {row['vendor']}: {row['title']}: {error}", flush=True)
    return row


def write_catalog(rows):
    rows.sort(key=lambda x: (x["vendor"], x["published_date"], x["title"], x["version"]))
    with (ROOT / "catalog.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def render_model_coverage(rows):
    path = ROOT / "model-coverage.json"
    if not path.exists():
        return
    coverage = json.loads(path.read_text(encoding="utf-8"))
    summary_file = ROOT / 'abstracts/index.json'
    readers = json.loads(summary_file.read_text())['reports'] if summary_file.exists() else []
    summaries = {r['source_pdf']: r for r in readers if r.get('source_pdf')}
    web_readers = {(r['vendor'], name): r for r in readers if r.get('source_kind') == 'html' for name in r['models']}
    sources = {(s["vendor"], s["slug"]): s for s in
               json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))}
    latest = {}
    for model in coverage["models"]:
        if model.get("lifecycle", "active") != "active":
            continue
        for category in model.get("frontier_categories", []):
            if model["vendor"] not in VENDORS or category not in MODEL_CATEGORIES:
                raise ValueError(f"Invalid frontier model category: {model['vendor']}, {category}")
        for category in model.get("latest_categories", []):
            key = (model["vendor"], category)
            if model["vendor"] not in VENDORS or category not in MODEL_CATEGORIES or key in latest:
                raise ValueError(f"Invalid or duplicate latest model category: {key}")
            latest[key] = model
    for chinese in (False, True):
        publisher_labels = {vendor: label if chinese or vendor != "zai" else "Z.ai / Zhipu AI"
                            for vendor, label in VENDORS.items()}
        home = "README_CN.md" if chinese else "README.md"
        target = "LATEST_MODELS_CN.md" if chinese else "LATEST_MODELS.md"
        sibling = "LATEST_MODELS.md" if chinese else "LATEST_MODELS_CN.md"
        lines = ["# 前沿模型" if chinese else "# Frontier models", "",
                 f"[English]({sibling}) · [首页]({home})" if chinese else
                 f"[中文]({sibling}) · [Home]({home})", "",
                 f"更新于 **{coverage.get('updated_at', coverage['checked_at'])}**。" if chinese else
                 f"Updated **{coverage.get('updated_at', coverage['checked_at'])}**.", "",
                 "按厂商浏览当前旗舰与重要新模型，直达原始报告与官方介绍。" if chinese else
                 "Current flagships and important new models, with original reports and official introductions.", "",
                 " · ".join(f"[{label}](#{vendor})" for vendor, label in publisher_labels.items()), ""]
        for vendor, label in publisher_labels.items():
            models = {}
            for category in MODEL_CATEGORIES:
                candidates = [model for model in coverage["models"] if model["vendor"] == vendor
                              and model.get("lifecycle", "active") == "active"
                              and category in model.get("frontier_categories", [])]
                if (vendor, category) in latest:
                    candidates.append(latest[(vendor, category)])
                for model in candidates:
                    entry = models.setdefault(id(model), {"model": model, "categories": []})
                    for group in model_groups([category]):
                        if group not in entry["categories"]:
                            entry["categories"].append(group)
            if not models:
                continue
            lines += [f'<a id="{vendor}"></a>', "", f"## {label}", "",
                      f"[全部报告](pdfs/{vendor}/{home})" if chinese else
                      f"[All reports](pdfs/{vendor}/{home})", "",
                      "| 类别 | 模型 | 阅读 |" if chinese else
                      "| Category | Model | Read |", "| --- | --- | --- |"]
            for entry in models.values():
                model = entry["model"]
                links = []
                report_types = [sources[(vendor, slug)]["document_type"]
                                for slug in model.get("report_slugs", [])]
                for slug in model.get("report_slugs", []):
                    source = sources[(vendor, slug)]
                    archived = [r for r in rows if r["vendor"] == vendor and
                                r["title"] == source["title"] and r["status"] == "archived"]
                    if archived:
                        row = max(archived, key=lambda r: (r["source_updated_date"], r["retrieved_at"]))
                        kind = source["document_type"]
                        title = source["title"] if report_types.count(kind) > 1 else DOCUMENT_TYPES[kind][0]
                        summary = summaries.get(row['local_path'])
                        if summary and summary['source_sha256'] == row['sha256']:
                            links.append(f"[{title}]({summary['markdown_path']})")
                        else:
                            links.append(f"[{title}]({row['source_url']})")
                    elif source.get("pdf_url"):
                        kind = source["document_type"]
                        title = source["title"] if report_types.count(kind) > 1 else DOCUMENT_TYPES[kind][0]
                        links.append(f"[{title}]({source.get('source_url') or source['pdf_url']})")
                official = "官方介绍" if chinese else "Official"
                web = web_readers.get((vendor, model['model']))
                if web:
                    links.append(f"[{'阅读' if chinese else 'Read'}]({web['markdown_path']})")
                links.append(f"[{official}]({model.get('frontier_source_url', model['source_url'])})")
                name = model["model"].replace("|", "\\|")
                group_order = list(CATEGORY_GROUPS)
                lines.append(f"| {' / '.join(CATEGORY_GROUPS[g][int(chinese)] for g in sorted(entry['categories'], key=group_order.index))} | {name} | {' · '.join(links)} |")
            lines.append("")
        lines += ["历史模型与报告见[厂商归档](README_CN.md#按厂商浏览)。" if chinese else
                  "Explore earlier models and reports in the [publisher archives](README.md#browse-by-publisher).", ""]
        (ROOT / target).write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def picture(base, alt, width, ext):
    return (f'<picture><source media="(prefers-color-scheme: dark)" srcset="{base}-dark.{ext}">'
            f'<img src="{base}-light.{ext}" width="{width}" alt="{alt}"></picture>')


def readme_intro(brand, report_count, publisher_count, chinese):
    home = brand["homepage_url"] + ("cn/" if chinese else "")
    locale = "cn" if chinese else "en"
    suffix = "_CN" if chinese else ""

    def text(en, cn):
        return cn if chinese else en

    icon = picture("assets/branding/favicon", "", 42, "svg")
    lines = [
        f"# {icon} {brand['name']}", "",
        text("[中文](README_CN.md)", "[English](README.md)") +
        f" · [{text('Website', '在线浏览')}]({home}) · [{text('Frontier models', '前沿模型')}](LATEST_MODELS{suffix}.md)"
        f" · [{text('Full catalog', '完整索引')}](catalog.csv)", "",
        f"**{brand['tagline_cn' if chinese else 'tagline']}**", "",
        text("AI Frontier brings together official technical reports, model cards, and system cards from publishers, "
             "model repositories, and arXiv. Follow language and multimodal models, robotics and VLA, embodied reasoning, and world models.",
             "AI Frontier 汇集厂商官网、模型仓库和 arXiv 上的官方技术报告、模型卡与系统卡，"
             "覆盖语言与多模态模型、机器人与 VLA、具身推理和世界模型。"), "",
        text(f"**{report_count} reports · {publisher_count} publishers · Since 2022**",
             f"**{report_count} 份报告 · {publisher_count} 家厂商 · 2022 年起**"), "",
        picture(f"assets/screenshots/home-{locale}", text("AI Frontier homepage with search and the model release timeline",
                                                          "AI Frontier 首页搜索与模型发布时间线"), "100%", "png"), "",
    ]
    lines += [text("## Using the archive", "## 如何使用资料库"), ""]
    for key, title, caption in [
        ("timeline", text("Model timeline", "模型时间线"),
         text("Search for a model, publisher, or report title. Select a bar in the homepage chart to focus the timeline on that quarter. Click empty space in the chart to restore the previous range. To follow a model family, select its publisher and narrow "
              "the date range on the timeline. Drag across the points to see model names and release dates.",
              "在首页输入模型名、厂商名或报告标题即可搜索。点击首页柱状图中的柱子，时间线会聚焦到对应季度。点击图表空白处可恢复之前的时间范围。想跟踪一个模型家族，可以先选厂商，再缩小时间范围，"
              "沿时间线拖动查看模型名称和发布日期。")),
        ("explore", text("Explore techniques", "技术探索"),
         text("Drag the word cloud and select a term to highlight related techniques. Click the term’s title to center it again. "
              "The solid line shows the share of documents that mention the term. The dashed line compares full texts or another term. "
              "Expand Reports to read the sources.",
              "拖动词云，点选术语即可高亮相关技术。点击详情标题，可将选中的词移回中央。"
              "实线表示提到该术语的文档占比，虚线默认只统计全文，也可以选择另一术语作对比。"
              "展开「相关报告」可阅读原文。")),
    ]:
        preview = picture(f"assets/screenshots/{key}-{locale}", title, "100%", "png")
        lines += [f"### {title}", "", caption, "", preview, ""]
    levels = text(["Full", "Lead", "Gist", "Skim", "Peek"], ["全文", "首句", "重点", "速读", "关键词"])
    shots = [picture(f"assets/screenshots/level{i}-{locale}", label, "100%", "png")
             for i, label in enumerate(levels)]
    lines += [text("### Five reading levels", "### 五档阅读"), "",
              text("In reports with full text, use the table of contents to find a section, then slide the control at the bottom. "
                   "Peek gives a keyword overview. Skim shows paragraph openings. Gist highlights the opening words of each first sentence, "
                   "and Lead shows those sentences without emphasis. Switch back to Full to check qualifications, equations, and figures before citing a passage.",
                   "打开提供全文的报告，用目录定位章节，再滑动底部的档位条。「关键词」便于浏览章节结构，「速读」展示段落开头，"
                   "「重点」突出首句中的起始词语，「首句」则完整显示各段第一句。引用前请切回「全文」，核对上下文、限定条件和相关图表。"), "",
              f"**{levels[0]}**", "", shots[0], ""]
    for i in (1, 3):
        lines += [f"| {levels[i]} | {levels[i+1]} |", "| --- | --- |",
                  f"| {shots[i]} | {shots[i+1]} |", ""]
    lines += [text("[Browse summaries and figures](abstracts/README.md) · [Image assets](https://github.com/UNLINEARITY/AI-Frontier-Assets)",
                   "[浏览概要原文与核心图片](abstracts/README_CN.md) · [图片资源仓库](https://github.com/UNLINEARITY/AI-Frontier-Assets)"), ""]
    return lines


def readme_notes(chinese):
    sections = [
        ("## Coverage and contributions", "## 收录范围与补充方式"),
        ("We review sources and frontier model selections manually. See [known coverage gaps](GAPS.md) (in Chinese) for outstanding items. "
         "To suggest a missing report, a correction, or a newer revision, open an issue or pull request with the title, publisher, "
         "official URL, and the date or version you checked.",
         "报告来源和前沿模型清单由人工核对，尚未覆盖的内容见[待补清单](GAPS.md)。如发现遗漏、错误或更新版本，"
         "欢迎提交 Issue 或 Pull Request，附上报告标题、发布机构、官方链接和核对过的日期或版本。"),
        ("If AI Frontier helps you find and read reports, consider giving the project a **Star** on GitHub.",
         "如果 AI Frontier 帮你更方便地查找和阅读报告，欢迎在 GitHub 上给项目一个 **Star**。"),
        ("Original project code and build scripts are licensed under the [MIT License](LICENSE). "
         "Original reports, source passages, figures, publisher marks, and bundled components remain subject to "
         "[NOTICE.md](NOTICE.md) and their respective authors' and publishers' rights and terms; this repository does not relicense them.",
         "本项目原创代码与构建脚本采用 [MIT 许可证](LICENSE)。"
         "原始报告、原文摘要、原图、厂商标识及内置第三方组件的权利与使用条款见 [NOTICE.md](NOTICE.md) 并归各自权利人所有，本仓库不另行授权。"),
        ("## Rights and takedown", "## 版权声明与下架通道"),
        ("If you are a rights holder and have concerns about any indexed passage, formatted text, figure, or mark, "
         "please contact [unlinearity@gmail.com](mailto:unlinearity@gmail.com) or open a "
         "[Rights or Takedown Request](https://github.com/UNLINEARITY/AI-Frontier/issues/new?title=Rights+or+Takedown+Request). "
         "Verified requests are reviewed and removed promptly.",
         "如原权利人对本站收录的原文段落、文本提取与转换内容、图片或标识有任何异议，请通过邮箱 [unlinearity@gmail.com](mailto:unlinearity@gmail.com) "
         "或提交 [版权或下架请求 Issue](https://github.com/UNLINEARITY/AI-Frontier/issues/new?title=Rights+or+Takedown+Request) 联系我们，核实后会尽快处理并移除。"),
    ]
    return [part for pair in sections for part in ("", pair[int(chinese)])]


def acknowledgements(chinese):
    def text(en, cn):
        return cn if chinese else en

    groups = [
        (text("Document conversion", "文档转换"),
         "[MinerU](https://github.com/opendatalab/MinerU), [Pandoc](https://pandoc.org/), "
         "[pypdf](https://github.com/py-pdf/pypdf), [pdfminer.six](https://github.com/pdfminer/pdfminer.six), "
         "[PyMuPDF](https://github.com/pymupdf/PyMuPDF), [Pillow](https://python-pillow.org/)"),
        (text("Reader", "阅读器"),
         text("This site uses [TextFold](https://github.com/chenxiachan/textfold) by Xia Chen. "
              "We adapted it for static pages, bilingual controls, and equation layout at all five reading levels.",
              "本站使用了 Xia Chen 开发的 [TextFold](https://github.com/chenxiachan/textfold)，"
              "并针对静态页面、中英文界面和五档阅读下的公式排版进行了适配。")),
        (text("HTML and Markdown", "网页与 Markdown 解析"),
         "[Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/), [lxml](https://lxml.de/), "
         "[Marked](https://github.com/markedjs/marked), [markdown-it-py](https://github.com/executablebooks/markdown-it-py), "
         "[mdit-py-plugins](https://github.com/executablebooks/mdit-py-plugins)"),
        (text("Mathematical notation", "公式排版"),
         "[KaTeX](https://katex.org/), [latex2mathml](https://github.com/roniemartinez/latex2mathml)"),
        (text("Testing and publishing", "测试与发布"),
         "[pytest](https://pytest.org/), [Playwright](https://playwright.dev/), "
         "[GitHub Actions](https://github.com/features/actions), [GitHub Pages](https://pages.github.com/)"),
    ]
    lines = ["", text("## Acknowledgements", "## 致谢"), "",
             text("We thank the authors and publishers who share their reports, and the maintainers of the projects below.",
                  "感谢公开报告的作者和发布机构，也感谢以下项目的开发者与维护者。"), ""]
    for label, credit in groups:
        lines.append(f"- **{label}** · " + (credit.replace(", ", "、") if chinese else credit))
    lines.append(text("- [Linux DO](https://linux.do/) · Join the community to learn AI!",
                      "- [Linux DO](https://linux.do/)：学 AI，上 L 站！"))
    return lines


def render(rows):
    render_model_coverage(rows)
    archived = [row for row in rows if row["status"] == "archived"]
    publisher_count = len(VENDORS)
    brand = json.loads((ROOT / ".github" / "brand.json").read_text(encoding="utf-8"))
    lines = readme_intro(brand, len(archived), publisher_count, False)
    cn_lines = readme_intro(brand, len(archived), publisher_count, True)
    type_counts = {kind: sum(row["document_type"] == kind for row in archived) for kind in DOCUMENT_TYPES}
    lines += ["## Choose the right document", "",
              "Looking for implementation details, model boundaries, or deployment safety? Start with the corresponding document type.", "",
              "| Type | Main subject | Focus | Typical contents | Reports |",
              "| --- | --- | --- | --- | ---: |",
              f"| [Technical Report](reports/technical-reports.md) | Model / training method | Implementation and experiments | Architecture, data, training, post-training, inference, benchmarks | {type_counts['technical_report']} |",
              f"| [Model Card](reports/model-cards.md) | Individual model | Model description and usage boundaries | Capabilities, limitations, intended and unsuitable uses, evaluations, safety information | {type_counts['model_card']} |",
              f"| [System Card](reports/system-cards.md) | Complete product / system | Risk, safety, and deployment behavior | Red teaming, dangerous capability evaluations, jailbreaks, safety mitigations, deployment restrictions | {type_counts['system_card']} |", "",
              "These are typical distinctions, not rigid boundaries. Documents can overlap or cover a model family; "
              "classification follows the publisher's designation and the document's primary purpose.", ""]
    cn_lines += ["## 按类型找报告", "",
                 "想看技术实现、模型使用边界，还是产品部署安全？从对应类型开始。", "",
                 "| 类型 | 主要对象 | 重点 | 常见内容 | 报告数量 |",
                 "| --- | --- | --- | --- | ---: |",
                 f"| [Technical Report](reports/technical-reports_CN.md) | 模型/训练方法 | 技术实现与实验 | 架构、数据、训练、后训练、推理、基准评测 | {type_counts['technical_report']} |",
                 f"| [Model Card](reports/model-cards_CN.md) | 单个模型 | 模型说明与使用边界 | 能力、限制、适用场景、不适用场景、评测、安全信息 | {type_counts['model_card']} |",
                 f"| [System Card](reports/system-cards_CN.md) | 完整产品/系统 | 风险、安全、部署表现 | 红队测试、危险能力评估、越狱、风险缓解措施、部署限制 | {type_counts['system_card']} |", "",
                 "这是常见区分，文档内容可能交叉，也可能覆盖整个模型家族；分类以官方命名与文档主要用途为准。", ""]
    lines += ["## Browse by publisher", "",
              "Select a publisher to see its reports by type, with links to official sources. "
              "Reports appear in reverse order of first publication. Counts include archived reports only.", "",
              picture("assets/screenshots/publishers-en", "Publisher matrix showing report and model counts", "100%", "png"), "",
              "| Publisher | Technical Reports | Model Cards | System Cards | Total reports |", "| --- | ---: | ---: | ---: | ---: |"]
    cn_lines += ["## 按厂商浏览", "",
                 "点击厂商名称，按类型查看报告和官方来源。目录按首次发表日期从新到旧排列，表中数量仅统计已归档报告。", "",
                 picture("assets/screenshots/publishers-cn", "厂商矩阵与各厂商的报告和模型数量", "100%", "png"), "",
                 "| 厂商 | 技术报告 | 模型卡 | 系统卡 | 报告总数 |", "| --- | ---: | ---: | ---: | ---: |"]
    type_labels_cn = {"technical_report": "技术报告", "model_card": "模型卡", "system_card": "系统卡"}
    for vendor, label in VENDORS.items():
        vendor_rows = [row for row in rows if row["vendor"] == vendor]
        good = [row for row in vendor_rows if row["status"] == "archived"]
        english_label = "Z.ai / Zhipu AI" if vendor == "zai" else label
        directory = ROOT / "pdfs" / vendor
        directory.mkdir(parents=True, exist_ok=True)
        for chinese, root_lines in [(False, lines), (True, cn_lines)]:
            readme = "README_CN.md" if chinese else "README.md"
            publisher = label if chinese else english_label
            counts = [str(sum(row["document_type"] == kind for row in good)) for kind in DOCUMENT_TYPES]
            root_lines.append(f"| [{publisher}](pdfs/{vendor}/{readme}) | {' | '.join(counts)} | {len(good)} |")
            detail = [f"# {publisher}", ""]
            if chinese:
                detail += ["[首页](../../README_CN.md) · [前沿模型](../../LATEST_MODELS_CN.md) · [英文版](README.md)", "",
                           "按已记录的首次发布日期从新到旧排列，日期未确认的条目置于最后。日期仅精确到月份时保留 YYYY-MM，不推测具体日。"
                           "类型说明见 [文档类型指南](../../README_CN.md#按类型找报告)。", "",
                           "## 按类型浏览", "", "| 类型 | 已收录报告 |", "| --- | ---: |"]
            else:
                detail += ["[Home](../../README.md) · [Frontier models](../../LATEST_MODELS.md) · [Chinese](README_CN.md)", "",
                           "Reports are ordered by recorded first publication date, newest first; unknown dates appear last. "
                           "Month-only dates retain YYYY-MM precision. See the [document-type guide](../../README.md#choose-the-right-document).", "",
                           "## Browse by type", "", "| Type | Reports |", "| --- | ---: |"]
            indexes = [(directory, detail, vendor_rows)]
            for kind, (type_label, filename) in DOCUMENT_TYPES.items():
                type_directory = directory / Path(filename).stem
                type_directory.mkdir(parents=True, exist_ok=True)
                entries = [row for row in vendor_rows if row["document_type"] == kind]
                count = sum(row["status"] == "archived" for row in entries)
                displayed_type = type_labels_cn[kind] if chinese else type_label
                detail.append(f"| [{displayed_type}]({type_directory.name}/{readme}) | {count} |")
                type_detail = [f"# {publisher} — {displayed_type}", ""]
                if chinese:
                    type_detail += ["[首页](../../../README_CN.md) · [厂商目录](../README_CN.md) · [英文版](README.md)", "",
                                    f"已收录 **{count} 份报告**。按已记录的首次发布日期从新到旧排列，日期未确认的条目置于最后。", ""]
                else:
                    type_detail += ["[Home](../../../README.md) · [Publisher](../README.md) · [Chinese](README_CN.md)", "",
                                    f"**{count} reports**. Ordered by recorded first publication date, newest first; unknown dates appear last.", ""]
                if not entries:
                    type_detail += ["此类文档暂未收录，欢迎补充官方来源。" if chinese else
                                    "No documents of this type have been added yet. Contributions with official source links are welcome.", ""]
                indexes.append((type_directory, type_detail, entries))
            detail += ["", "## 全部报告" if chinese else "## All reports", ""]
            for index_directory, index_lines, entries in indexes:
                prefix = "../../" if index_directory == directory else "../../../"
                index_lines += ["| 首次发布日期 | 报告 | 类型 | 官方来源 |" if chinese else
                                "| First published | Report | Type | Official source |", "| --- | --- | --- | --- |"]
                for row in sorted(entries, key=lambda x: (x["published_date"], x["title"]), reverse=True):
                    title = row["title"].replace("|", "\\|")
                    if row["status"] == "archived":
                        link = f"[{title}]({row['source_url']})"
                    else:
                        link = title + ("（待补齐）" if chinese else " (Pending)")
                    type_label, type_file = DOCUMENT_TYPES[row["document_type"]]
                    if chinese:
                        type_label = type_labels_cn[row["document_type"]]
                        type_file = f"{Path(type_file).stem}_CN.md"
                    date = row["published_date"] or ("未确认" if chinese else "Unknown")
                    source_label = "来源" if chinese else "Source"
                    index_lines.append(f"| {date} | {link} | [{type_label}]({prefix}reports/{type_file}) | [{source_label}]({row['source_url']}) |")
                index_lines += ["", f"归档版本、文件校验值、抓取时间与版本更新时间见 [catalog.csv]({prefix}catalog.csv)。" if chinese else
                                f"Archive versions, checksums, retrieval times, and revision dates: [catalog.csv]({prefix}catalog.csv).", ""]
                (index_directory / readme).write_text("\n".join(index_lines), encoding="utf-8")
    report_directory = ROOT / "reports"
    report_directory.mkdir(parents=True, exist_ok=True)
    statuses_cn = {"archived": "已归档", "missing_pdf": "暂无独立 PDF", "oversized": "超过文件限制", "failed": "下载失败"}
    for kind, (type_label, filename) in DOCUMENT_TYPES.items():
        entries = [row for row in rows if row["document_type"] == kind]
        chinese_filename = f"{Path(filename).stem}_CN.md"
        for chinese in [False, True]:
            target = chinese_filename if chinese else filename
            displayed_type = type_labels_cn[kind] if chinese else type_label
            detail = [f"# {displayed_type}", ""]
            if chinese:
                detail += [f"[首页](../README_CN.md) · [文档类型](../README_CN.md#按类型找报告) · [英文版]({filename})", "",
                           f"已收录 **{type_counts[kind]} 份报告**。按已记录的首次发布日期从新到旧排列，日期未确认的条目置于最后。", "",
                           "| 首次发布日期 | 厂商 | 报告 | 状态 | 官方来源 |", "| --- | --- | --- | --- | --- |"]
            else:
                detail += [f"[All reports](../README.md) · [Document types](../README.md#choose-the-right-document) · [Chinese]({chinese_filename})", "",
                           f"**{type_counts[kind]} reports**. Listed by recorded first publication date, newest first; unknown dates appear last.", "",
                           "| First published | Publisher | Report | Status | Official source |", "| --- | --- | --- | --- | --- |"]
            for row in sorted(entries, key=lambda x: (x["published_date"], x["title"]), reverse=True):
                title = row["title"].replace("|", "\\|")
                link = f"[{title}]({row['source_url']})" if row["status"] == "archived" else title
                label = VENDORS[row["vendor"]]
                if not chinese and row["vendor"] == "zai":
                    label = "Z.ai / Zhipu AI"
                readme = "README_CN.md" if chinese else "README.md"
                publisher_link = f"[{label}](../pdfs/{row['vendor']}/{readme})"
                date = row["published_date"] or ("未确认" if chinese else "Unknown")
                status = statuses_cn.get(row["status"], row["status"]) if chinese else row["status"]
                source_label = "来源" if chinese else "Source"
                detail.append(f"| {date} | {publisher_link} | {link} | {status} | [{source_label}]({row['source_url']}) |")
            detail += ["", "版本、抓取日期与文件校验信息见 [catalog.csv](../catalog.csv)。" if chinese else
                       "Versions, retrieval dates, and verification details: [catalog.csv](../catalog.csv).", ""]
            (report_directory / target).write_text("\n".join(detail), encoding="utf-8")
    lines += readme_notes(False)
    cn_lines += readme_notes(True)
    lines += acknowledgements(False)
    cn_lines += acknowledgements(True)
    (ROOT / "README.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    (ROOT / "README_CN.md").write_text("\n".join(cn_lines).rstrip() + "\n", encoding="utf-8")
    gaps = ["# 待补齐清单", "", "本清单区分已发现的缺口和首轮尚未覆盖的范围；不把未核对的资料标为已收齐。", "",
            "## 已登记条目", "", "| 厂商 | 报告 | 状态 | 原因 / 来源 |", "| --- | --- | --- | --- |"]
    for row in rows:
        if row["status"] != "archived" or not row["published_date"] or "Refresh failed:" in row["notes"]:
            note = row["notes"].replace("|", "\\|").replace("\n", " ")
            if not row["published_date"]:
                note = f"首次发布日期未确认。{note}"
            vendor_name = VENDORS[row["vendor"]].replace("|", "\\|").replace("\n", " ")
            title = row["title"].replace("|", "\\|").replace("\n", " ")
            gaps.append(f"| {vendor_name} | {title} | {row['status']} | {note or '首次发布日期未确认'}；[来源]({row['source_url']}) |")
    coverage = ROOT / "coverage-notes.md"
    if coverage.exists():
        gaps += ["", "## 首轮覆盖说明", "", coverage.read_text(encoding="utf-8").strip()]
    gaps.append("")
    (ROOT / "GAPS.md").write_text("\n".join(gaps), encoding="utf-8")


def verify(rows):
    errors = []
    if not any(row["status"] == "archived" for row in rows):
        errors.append("No archived PDFs in catalog")
    hashes = {}
    paths = set()
    for row in rows:
        if row["status"] != "archived":
            continue
        try:
            path = ROOT / row["local_path"]
            data = path.read_bytes()
            digest, pages = inspect_pdf(data)
            if digest != row["sha256"] or len(data) != int(row["size_bytes"]) or pages != int(row["pages"]):
                raise ValueError("Catalog checksum/size/page count mismatch")
            if digest in hashes and hashes[digest] != row["local_path"]:
                raise ValueError(f"Duplicate PDF bytes: {hashes[digest]}")
            hashes[digest] = row["local_path"]
            paths.add(row["local_path"])
        except Exception as error:
            errors.append(f"{row['local_path']}: {error}")
    for path in (ROOT / "pdfs").rglob("*.pdf"):
        if path.relative_to(ROOT).as_posix() not in paths:
            errors.append(f"Unindexed PDF: {path.relative_to(ROOT)}")
    for error in errors:
        print(error)
    print(f"Verified {len(paths)} PDFs; {len(errors)} integrity errors; {sum(r['status'] != 'archived' for r in rows)} recorded gaps.")
    return bool(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch", "verify", "render"])
    parser.add_argument("--vendor", choices=VENDORS)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    rows = read_catalog()
    if args.command == "verify":
        raise SystemExit(verify(rows))
    if args.command == "fetch":
        sources = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
        keys = [(s["vendor"], s["slug"]) for s in sources]
        if (len(keys) != len(set(keys)) or any(s["vendor"] not in VENDORS for s in sources)
                or any(s["document_type"] not in DOCUMENT_TYPES for s in sources)):
            raise ValueError("Duplicate source slugs, unsupported vendor, or unsupported document type")
        selected = [s for s in sources if not args.vendor or s["vendor"] == args.vendor]
        previous = {(r["vendor"], r["pdf_url"]): r for r in rows}
        results = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            for result in executor.map(lambda s: fetch_one(s, previous, args.refresh), selected):
                results.append(result)
        # Keep older versions even when the input list now points to a new version.
        current_paths = {r["local_path"] for r in results if r["local_path"]}
        selected_keys = {(s["vendor"], s["pdf_url"]) for s in selected}
        selected_names = {(s["vendor"], s["title"]) for s in selected}
        rows = [r for r in rows if r["local_path"] not in current_paths and
                (r["status"] == "archived" or ((r["vendor"], r["pdf_url"]) not in selected_keys and
                 (r["vendor"], r["title"]) not in selected_names))] + results
        write_catalog(rows)
    render(rows)


if __name__ == "__main__":
    main()
