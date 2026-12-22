"""Build a small bilingual Pages site from the archive's curated data."""
import argparse
import csv
import html
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import quote


from build_readers import MARKS, build_readers, publisher_label, reader_path
from archive_reports import DOCUMENT_TYPES, MODEL_CATEGORIES, VENDORS
from milestone_events import milestone_events
from model_groups import CATEGORY_GROUPS, TAG_TO_GROUP, model_groups
from model_timeline import timeline_models
from textfold_sources import load_textfold_index
from textfold_static import copy_static_assets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from asset_lock import DEFAULT_FIGURES_LOCK_PATH, DEFAULT_LOCK_PATH, load_compat_paths, load_figures_lock, load_lock  # noqa: E402
REPOSITORY = 'https://github.com/UNLINEARITY/AI-Frontier'
RIGHTS_EMAIL = 'unlinearity@gmail.com'
TAKEDOWN_URL = f'{REPOSITORY}/issues/new?title=Rights+or+Takedown+Request'
SITE_URL = 'https://unlinearity.github.io/AI-Frontier'
ICON_FILES = ('favicon.svg', 'favicon-light.svg', 'favicon-dark.svg', 'favicon.ico', 'apple-touch-icon.png')
TYPE_LABELS_CN = {'technical_report': '技术报告', 'model_card': '模型卡', 'system_card': '系统卡'}
SITE_ASSETS = (
    'explore.css', 'explore.mjs', 'curved-cloud.mjs', 'terms.mjs',
    'style.css', 'app.js', 'models.js', 'reports.js', 'motion.js', 'milestones.css', 'milestones.js',
    'navigation.js', 'navigation-init.js', 'theme-init.js', 'shared.js',
    'search.js', 'reader.js', 'timeline-layout.js', 'timeline.js',
)
PAGE_TARGETS = frozenset({'home', 'models', 'reports', 'milestones'})

NOT_FOUND_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Page not found — AI Frontier</title><meta name="robots" content="noindex"><meta name="theme-color" content="#09121e">
<link rel="icon" href="__SITE__/favicon.svg" type="image/svg+xml"><link rel="icon" href="__SITE__/favicon.ico" sizes="32x32"><link rel="apple-touch-icon" href="__SITE__/apple-touch-icon.png">
<style>
:root{color-scheme:light dark;--bg:#f6f8fb;--ink:#172c3d;--muted:#526779;--accent:#106f64;--line:#d5dfe8}
@media(prefers-color-scheme:dark){:root{--bg:#09121e;--ink:#edf4fa;--muted:#94a9ba;--accent:#65dfcc;--line:#263747}}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:grid;place-items:center;padding:32px;background:var(--bg);color:var(--ink);font:16px/1.7 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{width:100%;max-width:640px}
p.eyebrow{margin:0 0 10px;font-size:12px;letter-spacing:.14em;color:var(--accent);font-weight:600}
h1{margin:0 0 16px;font-size:clamp(26px,5vw,38px);line-height:1.25;letter-spacing:-.6px}
p{margin:0 0 14px;color:var(--muted)}
p.zh{color:var(--ink)}
nav{display:flex;flex-wrap:wrap;gap:10px;margin-top:26px}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
a.primary{background:var(--accent);color:var(--bg);padding:11px 18px;border-radius:9px;font-weight:600}
a.plain{border:1px solid var(--line);padding:11px 18px;border-radius:9px;color:var(--ink)}
hr{border:0;border-top:1px solid var(--line);margin:30px 0}
</style>
</head>
<body>
<main>
<p class="eyebrow">404</p>
<h1>This page is not part of the archive.</h1>
<p>AI Frontier indexes official publisher documents; it does not host report files. Start from the archive home, or search the collection for the report you need.</p>
<p class="zh" lang="zh-CN">这个页面不在档案中。档案只索引发布方的官方文档，不存放报告文件。请从首页进入，或在首页搜索你需要的报告。</p>
<nav><a class="primary" href="__SITE__/">Back to the archive</a><a class="plain" href="__SITE__/cn/">返回中文首页</a></nav>
<hr>
<p>Every entry in the <a href="__SITE__/">collection</a> links to its official source.</p>
</main>
</body>
</html>
"""


def escape(value):
    return html.escape(str(value), quote=True)


def link(url, label):
    attributes = ' target="_blank" rel="noopener"' if str(url).startswith('http') else ''
    return f'<a href="{escape(url)}"{attributes}>{escape(label)}</a>'


def card_link_attributes(target):
    return ' target="_blank" rel="noopener"' if str(target).startswith('http') else ''


def card_link_mark(target):
    return '<span class="external-mark" aria-hidden="true">↗</span>' if str(target).startswith('http') else ''


def card_link_hint(target, chinese):
    if not str(target).startswith('http'):
        return ''
    return '<span class="sr-only">' + ('（在新标签页打开）' if chinese else '(opens in a new tab)') + '</span>'


def lab_count(report_total, model_total, chinese):
    segments = []
    if report_total:
        segments.append(f'{report_total} ' + ('份报告' if chinese else ('report' if report_total == 1 else 'reports')))
    if model_total:
        segments.append(f'{model_total} ' + ('个模型' if chinese else ('model' if model_total == 1 else 'models')))
    if not segments:
        segments.append('无记录' if chinese else 'No records')
    return '<span class="lab-count">' + ''.join(f'<span>{segment}</span>' for segment in segments) + '</span>'


def publisher_mark(vendor, prefix='', loading='lazy'):
    filename = f'{MARKS[vendor]}.svg'
    if not (ROOT / 'assets/vendors' / filename).is_file():
        return ''
    return f'<img class="publisher-mark" src="{prefix}assets/vendors/{filename}" alt="" loading="{loading}">'


def report_target(row, summaries):
    summary = summaries.get(row['local_path'])
    if summary and summary['source_sha256'] == row['sha256']:
        return reader_path(summary)
    return row['source_url']


def model_documents(model, reports, sources, summaries):
    documents = []
    for slug in model.get('report_slugs', []):
        source = sources[(model['vendor'], slug)]
        archived = [r for r in reports if r['vendor'] == model['vendor'] and r['title'] == source['title']]
        if archived:
            row = max(archived, key=lambda r: (r['source_updated_date'], r['retrieved_at']))
            summary = summaries.get(row['local_path'])
            available = summary and summary['source_sha256'] == row['sha256']
            documents.append((not bool(available), list(DOCUMENT_TYPES).index(row['document_type']),
                              report_target(row, summaries), source['title']))
        elif source.get('pdf_url'):
            documents.append((True, list(DOCUMENT_TYPES).index(source['document_type']), source['source_url'], source['title']))
    return sorted(documents, key=lambda d: d[:2])


def model_target(model, documents, web_readers):
    if documents and documents[0][0] is False:
        return documents[0][2]
    for name in [model['model']] + model.get('reading_aliases', []):
        if (model['vendor'], name) in web_readers:
            return reader_path(web_readers[(model['vendor'], name)])
    if documents:
        return documents[0][2]
    return model.get('frontier_source_url', model['source_url'])


def reader_sequence(timeline_data, readers):
    """Order reader pages along the release timeline and return each page's neighbours.

    Only pages a timeline model opens take part; documents without a model record keep
    their reading page but stay outside the left/right sequence. The sequence wraps.
    """
    ids = {reader_path(record): record['id'] for record in readers.values()}
    sequence, seen = [], set()
    for entry in timeline_data:
        path = entry['href']
        if path not in ids or path in seen:
            continue
        seen.add(path)
        sequence.append(dict(path=path, id=ids[path], model=entry['model'], date=entry['release_date'],
                             publisher_en=entry['publisher_en'], publisher_cn=entry['publisher_cn']))
    if len(sequence) < 2:
        return {}
    return {entry['id']: dict(prev=sequence[index - 1], next=sequence[(index + 1) % len(sequence)])
            for index, entry in enumerate(sequence)}


def current_model_keys(models, history):
    aliases = {(entry['vendor'], entry['coverage_model'].casefold()): entry['models']
               for entry in history.get('coverage_aliases', [])}
    return {(model['vendor'], name.casefold()) for model in models
            for name in aliases.get((model['vendor'], model['model'].casefold()), [model['model']])}


RESEARCH_KINDS = {
    'method': ('Method', '方法'),
    'benchmark': ('Benchmark', '评测基准'),
    'platform': ('Platform', '平台'),
    'product': ('Product', '产品'),
    'research': ('Research', '研究'),
    'foundational': ('Foundational', '奠基方法'),
}


def related_research_section(entries, reports, sources, summaries, web_readers, labels, chinese, prefix):
    if not entries:
        return ''
    title = f'相关研究与方法 ({len(entries)})' if chinese else f'Related research &amp; methods ({len(entries)})'
    lead = (
        '收录与模型密切相关的基准、方法、平台与奠基性研究，不计入模型总数。'
        if chinese else
        'Preserved here alongside models without inflating model counts; also holds foundational methods and benchmarks.'
    )
    items = []
    for entry in entries:
        vendor = entry['vendor']
        kind_key = entry.get('kind', 'research')
        kind_label = RESEARCH_KINDS.get(kind_key, ('Research', '研究'))[int(chinese)]
        docs = model_documents(
            {'vendor': vendor, 'report_slugs': entry.get('report_slugs', [])},
            reports, sources, summaries,
        )
        if docs and docs[0][0] is False:
            target = docs[0][2]
        elif (vendor, entry['title']) in web_readers:
            target = reader_path(web_readers[(vendor, entry['title'])])
        elif docs:
            target = docs[0][2]
        else:
            target = entry['source_url']
        date = entry.get('release_date') or ''
        date_html = f'<time datetime="{escape(date)}">{escape(date)}</time>' if date else ''
        note = entry.get('note_cn' if chinese else 'note_en') or ''
        items.append(
            f'<li class="research-row">'
            f'<div class="research-meta"><div class="publisher">{publisher_mark(vendor, prefix)}<span>{escape(labels[vendor])}</span></div>'
            f'<span class="research-kind">{escape(kind_label)}</span>'
            f'{date_html}</div>'
            f'<div class="research-body"><a class="card-link" href="{escape(target)}"{card_link_attributes(target)}>{escape(entry["title"])}'
            f'{card_link_mark(target)}{card_link_hint(target, chinese)}</a>'
            + (f'<p class="research-note">{escape(note)}</p>' if note else '')
            + '</div></li>'
        )
    return (
        f'<details class="related-research">'
        f'<summary><span>{title}</span></summary>'
        f'<p class="related-research-lead">{escape(lead)}</p>'
        f'<ul class="research-rows">{"".join(items)}</ul>'
        f'</details>'
    )


def model_card(model, target, labels, current_keys, chinese, prefix, fulltext_tfds=None):
    categories = [key for key in CATEGORY_GROUPS if key in model.get('categories', [])]
    category_text = ' / '.join(CATEGORY_GROUPS[key][int(chinese)] for key in categories)
    search = ' '.join([model['model'], labels[model['vendor']]] + model.get('search_aliases', []))
    current = (model['vendor'], model['model'].casefold()) in current_keys
    date = model['release_date']
    date_markup = f'<time datetime="{date}">{date}</time>' if date else ('日期待确认' if chinese else 'Date unconfirmed')
    tfd_rel = (fulltext_tfds or {}).get(target, '')
    tfd_attr = f' data-tfd="{escape(prefix + tfd_rel)}"' if tfd_rel else ''
    return (f'<article class="card model-row" data-vendor="{model["vendor"]}" data-category="{escape(" ".join(categories))}" '
            f'data-frontier="{int(current)}" data-date="{date}" data-title="{escape(model["model"])}" data-search="{escape(search)}"{tfd_attr}>'
            f'<div class="card-heading"><div class="publisher">{publisher_mark(model["vendor"], prefix)}'
            f'<span>{escape(labels[model["vendor"]])}</span></div></div>'
            f'<h2><a class="card-link" href="{escape(target)}"{card_link_attributes(target)}>{escape(model["model"])}'
            f'{card_link_mark(target)}{card_link_hint(target, chinese)}</a></h2>'
            f'<p class="date">{date_markup}</p><p class="model-category">{escape(category_text)}</p></article>')


def write_robots(output):
    (output / 'robots.txt').write_text(f'User-agent: *\nAllow: /\n\nSitemap: {SITE_URL}/sitemap.xml\n', encoding='utf-8')


def write_sitemap(output, readers):
    locations = {f'{SITE_URL}/', f'{SITE_URL}/cn/', f'{SITE_URL}/models.html', f'{SITE_URL}/cn/models.html',
                 f'{SITE_URL}/reports.html', f'{SITE_URL}/cn/reports.html',
                 f'{SITE_URL}/milestones.html', f'{SITE_URL}/cn/milestones.html'}
    for summary in readers.values():
        path = quote(reader_path(summary), safe='/')
        locations.update({f'{SITE_URL}/{path}', f'{SITE_URL}/cn/{path}'})
    entries = ''.join(f'  <url><loc>{escape(location)}</loc></url>\n' for location in sorted(locations))
    (output / 'sitemap.xml').write_text('<?xml version="1.0" encoding="UTF-8"?>\n'
                                        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                        + entries + '</urlset>\n', encoding='utf-8')


def write_not_found(output):
    (output / '404.html').write_text(NOT_FOUND_PAGE.replace('__SITE__', SITE_URL), encoding='utf-8')


def cadence_plate(timeline, chinese):
    """Render a selectable bar for each quarter in the dated model archive."""
    quarters = {}
    for model in timeline:
        if not model['release_date']:
            continue
        year, month = int(model['release_date'][:4]), int(model['release_date'][5:7])
        key = year * 4 + (month - 1) // 3
        quarters[key] = quarters.get(key, 0) + 1
    if not quarters:
        return ''
    keys = list(range(min(quarters), max(quarters) + 1))
    top = max(quarters.values())
    busiest = max(keys, key=lambda key: quarters.get(key, 0))
    title = '模型发布节奏' if chinese else 'Release cadence'
    bars = []
    for index, key in enumerate(keys):
        year, quarter = key // 4, key % 4 + 1
        count = quarters.get(key, 0)
        unit = 'model' if count == 1 else 'models'
        label = (f'{year} Q{quarter} · {count} 个模型' if chinese else f'Q{quarter} {year} · {count} {unit}')
        if key == busiest:
            initial = ('峰值 · ' if chinese else 'Peak · ') + label
        tick = f'<span>{year}</span>' if quarter == 1 or index == 0 else ''
        bars.append(
            f'<div style="--height:{max(1.8, 100 * count / top) if count else 0:.3f}%;--delay:{round(index * 420 / len(keys))}ms">'
            f'<input type="radio" name="quarter" data-quarter="{key}" aria-label="{label}">{tick}</div>')
    return (f'<figure class="stat-plate"><figcaption><b>{title}</b><output>{initial}</output></figcaption>'
            f'<div class="ui-plot" role="radiogroup" aria-label="{title}">' + ''.join(bars) + '</div></figure>')


def showcase_input(report, chinese):
    """A real catalog record, laid out like the cover metadata of the report itself."""
    rows = [
        ('报告' if chinese else 'Report', escape(report['title'])),
        ('发布方' if chinese else 'Publisher', escape(VENDORS[report['vendor']])),
        ('类型' if chinese else 'Type', escape(TYPE_LABELS_CN[report['document_type']] if chinese else DOCUMENT_TYPES[report['document_type']][0])),
        ('日期' if chinese else 'Date', escape(report['published_date'] or '—')),
        ('页数' if chinese else 'Pages', f'{report["pages"]} ' + ('页' if chinese else 'pages')),
        ('版本' if chinese else 'Version', escape(report['version'] or '—')),
    ]
    body = ''.join(f'<div class="ui-row"><span class="ui-muted">{label}</span><b>{value}</b></div>' for label, value in rows)
    return body + f'<div class="ui-row" style="margin-top:10px"><span class="ui-muted">{"官方来源" if chinese else "Official source"}</span><b>{escape(report["source_url"])}</b></div>'


def showcase_output(reader, figure, chinese):
    """A real reading page fragment: opening passage, figure caption, printed page number."""
    passage = ' '.join((reader.get('text') or '').split())
    if len(passage) > 200:
        passage = passage[:200].rsplit(' ', 1)[0] + '…'
    items = [f'<div class="showcase-fig"><small>{"原文概要" if chinese else "Source passage"}</small><b>{escape(passage) or "—"}</b></div>']
    if figure:
        items.append(f'<div class="showcase-fig"><small>{"原图注" if chinese else "Original caption"}</small><b>{escape(figure.get("caption") or "")}</b>'
                     f'<small>p. {figure.get("page")}</small></div>')
    items.append(f'<div class="showcase-fig"><small>{"阅读页" if chinese else "Reading page"}</small>'
                 f'<b>{escape(reader_path(reader))}</b></div>')
    return ''.join(items)


def publisher_tiles(timeline, reports, labels, chinese, prefix):
    """A complete publisher index; every tile is a direct selection, including ALL."""
    tiles = (f'<a class="publisher-tile publisher-tile--all" href="models.html" data-publisher="" data-motion="publisher">'
             f'<span class="tile-name">ALL</span>{lab_count(len(reports), len(timeline), chinese)}</a>')
    tones = ('paper', 'ink', 'accent', 'soft')
    for index, (vendor, label) in enumerate(labels.items()):
        report_count = sum(record['vendor'] == vendor for record in reports)
        model_count = sum(model['vendor'] == vendor for model in timeline)
        tiles += (f'<a class="publisher-tile publisher-tile--{tones[index % len(tones)]}" href="models.html?publisher={vendor}" data-publisher="{vendor}" '
                  f'data-label="{escape(label.split(" / ")[0])}" data-motion="publisher">'
                  f'<span class="tile-brand">{publisher_mark(vendor, prefix, "eager")}'
                  f'<span class="tile-name">{escape(label.split(" / ")[0])}</span></span>'
                  f'{lab_count(report_count, model_count, chinese)}</a>')
    return tiles


MILESTONE_KINDS = {
    'paradigm': ('范式', 'Paradigm'),
    'frontier': ('前沿', 'Frontier'),
    'ecosystem': ('生态', 'Ecosystem'),
}
MILESTONE_KIND_ORDER = ('paradigm', 'frontier', 'ecosystem')
MILESTONE_YEAR_MARK = ('<svg class="milestone-year-mark" viewBox="0 0 16 16" aria-hidden="true" focusable="false">'
                       '<path d="M8 1 C 8.7 5.1 9.4 5.8 14 6.2 C 9.4 6.9 8.7 7.5 8 15 '
                       'C 7.3 7.5 6.6 6.9 2 6.2 C 6.6 5.8 7.3 5.1 8 1 Z"/></svg>')


def milestone_controls(events, chinese):
    """Kind filter and year jump for the milestone index."""
    labels = [('all', '全部' if chinese else 'All')] + [
        (kind, MILESTONE_KINDS[kind][0 if chinese else 1]) for kind in MILESTONE_KIND_ORDER
    ]
    buttons = ''.join(
        f'<button type="button" data-milestone-kind="{kind}" '
        f'aria-pressed="{"true" if kind == "all" else "false"}">{escape(label)}</button>'
        for kind, label in labels)
    years = []
    for event in events:
        year = event['release_date'][:4]
        if not years or years[-1] != year:
            years.append(year)
    jump = ''.join(f'<a href="#milestones-{year}">{year}</a>' for year in years)
    return (
        '<div class="milestone-controls">'
        f'<div class="segmented" role="group" aria-label="{"按类型筛选" if chinese else "Filter by kind"}">{buttons}</div>'
        f'<nav class="milestone-jump" aria-label="{"按年份跳转" if chinese else "Jump to year"}">{jump}</nav>'
        '</div>')


def milestone_blocks(events, model_hrefs, chinese, prefix):
    """Newest first, one section per year; each event keeps its verified release link."""
    if not events:
        return ('<p class="milestone-empty">' + ('暂无里程碑记录。' if chinese else 'No milestones recorded.') + '</p>')
    blocks, index = [], 0
    while index < len(events):
        year = events[index]['release_date'][:4]
        rows = []
        while index < len(events) and events[index]['release_date'][:4] == year:
            event = events[index]
            index += 1
            href = model_hrefs.get((event['vendor'], event['model'].casefold()), '')
            mark = publisher_mark(event['vendor'], prefix, 'lazy')
            model_link = (f'<a class="text-link milestone-model" href="{escape(href)}"{card_link_attributes(href)}>'
                          f'{mark}{escape(event["model"])}{card_link_mark(href)}{card_link_hint(href, chinese)}</a>'
                          if href else '')
            source = (f'<a class="text-link" href="{escape(event["source_url"])}" target="_blank" rel="noopener">'
                      f'{"官方来源" if chinese else "Official source"} <span aria-hidden="true">↗</span></a>')
            rows.append(
                f'<li class="milestone" data-kind="{event["kind"]}">'
                f'<div class="milestone-when"><time datetime="{event["release_date"]}">{event["release_date"]}</time>'
                f'<span class="milestone-kind">{escape(MILESTONE_KINDS[event["kind"]][0 if chinese else 1])}</span></div>'
                f'<div class="milestone-body"><h3>{escape(event["title_cn" if chinese else "title_en"])}</h3>'
                f'<p class="milestone-summary">{escape(event["summary_cn" if chinese else "summary_en"])}</p>'
                f'<p class="milestone-links">{model_link}{source}</p></div></li>')
        blocks.append(
            f'<section class="milestone-year-group" id="milestones-{year}">'
            f'<h2 class="milestone-year">{MILESTONE_YEAR_MARK}{year}</h2>'
            f'<ol class="milestone-list">{"".join(rows)}</ol></section>')
    return ''.join(blocks)


def proof_table(reports, models, readers, chinese):
    """Where every document came from: counts, newest document and collection link per publisher."""
    by_vendor = {}
    for row in reports:
        by_vendor.setdefault(row['vendor'], []).append(row)
    model_counts = {}
    for model in models:
        model_counts[model['vendor']] = model_counts.get(model['vendor'], 0) + 1
    rows = []
    for vendor, group in sorted(by_vendor.items(), key=lambda item: -len(item[1]))[:12]:
        newest = max(group, key=lambda row: row['published_date'])
        collection = f'{REPOSITORY}/blob/main/pdfs/{vendor}/README.md'
        rows.append('<tr>'
                    f'<td>{escape(VENDORS[vendor])}</td>'
                    f'<td data-label="{"报告" if chinese else "Reports"}">{len(group)}</td>'
                    f'<td data-label="{"前沿模型" if chinese else "Frontier models"}">{model_counts.get(vendor, 0)}</td>'
                    f'<td data-label="{"最新一份" if chinese else "Newest"}">{escape(newest["published_date"] or "—")}</td>'
                    f'<td data-label="{"档案目录" if chinese else "Collection"}">{link(collection, "目录" if chinese else "index")}</td>'
                    '</tr>')
    return ''.join(rows)


def timeline_date_range(timeline):
    years = [model['release_date'][:4] for model in timeline if model.get('release_date')]
    return f'{min(years)} — {max(years)}' if years else ''


def build_reader_meta(timeline, coverage, history, readers):
    reader_meta = {}

    def attach(report_id, record):
        tag_groups = {TAG_TO_GROUP.get(t, t) for t in record.get('groups', [])
                      + record.get('categories', []) + record.get('latest_categories', []) + record.get('frontier_categories', [])}
        released = record.get('release_date', '') or ''
        slot = reader_meta.setdefault(report_id, {'date': '', 'releases': [], 'groups': []})
        if released and (not slot['date'] or released < slot['date']):
            slot['date'] = released
        model_name = record.get('model', '')
        if released and model_name:
            entry = {'model': model_name, 'date': released}
            if entry not in slot['releases']:
                slot['releases'].append(entry)
        for group in CATEGORY_GROUPS:
            if group in tag_groups and group not in slot['groups']:
                slot['groups'].append(group)

    for model in timeline:
        for slug in model.get('report_slugs', []):
            attach(f"{model['vendor']}:{slug}", model)

    records = history.get('models', []) + coverage['models']
    for record in records:
        for slug in record.get('report_slugs', []):
            report_id = f"{record['vendor']}:{slug}"
            if report_id not in reader_meta:
                attach(report_id, record)

    # Official web pages name their models rather than a report slug.
    by_model = {(record['vendor'], record['model']): record for record in records}
    for model in timeline:
        by_model[(model['vendor'], model['model'])] = model
    for reader in readers.values():
        if reader.get('source_kind') == 'html' and reader['id'] not in reader_meta:
            for name in reader.get('models') or []:
                if (reader['vendor'], name) in by_model:
                    attach(reader['id'], by_model[(reader['vendor'], name)])

    for slot in reader_meta.values():
        slot['releases'].sort(key=lambda item: (item['date'], item['model'].casefold()))
    return reader_meta


def copy_site_assets(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name in SITE_ASSETS:
        shutil.copyfile(ROOT / 'site' / name, output / name)
    copy_static_assets(ROOT, output)


def resolve_only_targets(raw_targets, readers):
    tokens = []
    for item in raw_targets:
        for part in str(item).split(','):
            token = part.strip()
            if token:
                tokens.append(token)
    if not tokens:
        raise ValueError('At least one target is required for --only')
    by_slug = {}
    for rid in readers:
        _, slug = rid.split(':', 1)
        by_slug.setdefault(slug, []).append(rid)
    page_targets, report_ids = set(), []
    seen_reports = set()
    for token in tokens:
        if token == 'pages':
            page_targets.update(PAGE_TARGETS)
        elif token in PAGE_TARGETS:
            page_targets.add(token)
        elif token in readers:
            if token not in seen_reports:
                report_ids.append(token)
                seen_reports.add(token)
        elif '/' in token and token.replace('/', ':', 1) in readers:
            rid = token.replace('/', ':', 1)
            if rid not in seen_reports:
                report_ids.append(rid)
                seen_reports.add(rid)
        elif token in by_slug:
            matches = by_slug[token]
            if len(matches) != 1:
                raise ValueError(f'Ambiguous slug {token!r}; use one of: {", ".join(sorted(matches))}')
            rid = matches[0]
            if rid not in seen_reports:
                report_ids.append(rid)
                seen_reports.add(rid)
        else:
            raise ValueError(f'Unknown --only target {token!r}; expected vendor:slug, unique slug, or one of: home, models, reports, milestones, pages')
    return page_targets, report_ids


def build(output, *, assets_only=False, only=None, assets_mode='local', assets_lock=None,
          prune_unreferenced=False, compat_paths=None, figures_lock=None):
    output = Path(output)
    if assets_only and only:
        raise ValueError('--assets-only cannot be combined with --only')
    if assets_only:
        copy_site_assets(output)
        print(f'Synced static site and TextFold assets in {output}')
        return
    if assets_mode == 'locked':
        # Fail fast on a missing or invalid lock before building anything.
        lock_data = load_lock(assets_lock or (ROOT / DEFAULT_LOCK_PATH))
        fig_lock_path = Path(figures_lock) if figures_lock else (ROOT / DEFAULT_FIGURES_LOCK_PATH)
        figures_lock_data = load_figures_lock(fig_lock_path) if fig_lock_path.is_file() else None
    else:
        lock_data = None
        figures_lock_data = None
    compat_set = load_compat_paths(Path(compat_paths) if compat_paths else None)
    output.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((ROOT / 'catalog.csv').open(encoding='utf-8', newline='')))
    reports = sorted((r for r in rows if r['status'] == 'archived'),
                     key=lambda r: (r['published_date'], r['title']), reverse=True)
    coverage = json.loads((ROOT / 'model-coverage.json').read_text())
    sources = {(s['vendor'], s['slug']): s for s in json.loads((ROOT / 'sources.json').read_text())}
    summary_file = ROOT / 'abstracts/index.json'
    readers = {r['id']: r for r in json.loads(summary_file.read_text())['reports']} if summary_file.exists() else {}
    if only is not None:
        page_targets, report_ids = resolve_only_targets(only, readers)
        partial = True
    else:
        page_targets, report_ids = set(PAGE_TARGETS), None
        partial = False
    summaries = {r['source_pdf']: r for r in readers.values() if r.get('source_pdf')}
    web_readers = {(r['vendor'], name): r for r in readers.values() if r.get('source_kind') == 'html' for name in r['models']}
    history = json.loads((ROOT / 'model-history.json').read_text())
    research_file = ROOT / 'related-research.json'
    related_entries = json.loads(research_file.read_text()).get('entries', []) if research_file.exists() else []
    timeline = timeline_models(coverage, history, list(sources.values()), VENDORS)
    # Public browser data contains reader links and release dates, never extraction diagnostics.
    timeline_data = []
    for model in timeline:
        documents = model_documents(model, reports, sources, summaries)
        timeline_data.append(dict(vendor=model['vendor'], model=model['model'],
                                  release_date=model['release_date'],
                                  aliases=model['search_aliases'],
                                  publisher_en=publisher_label(model['vendor'], False),
                                  publisher_cn=publisher_label(model['vendor'], True),
                                  logo=f'assets/vendors/{MARKS[model["vendor"]]}.svg'
                                  if (ROOT / f'assets/vendors/{MARKS[model["vendor"]]}.svg').is_file() else '',
                                  href=model_target(model, documents, web_readers)))
    reader_nav = reader_sequence(timeline_data, readers)
    milestone_file = ROOT / 'milestones.json'
    milestone_data = json.loads(milestone_file.read_text()) if milestone_file.is_file() else {'milestones': []}
    milestones = milestone_events(history, coverage, VENDORS, milestone_data,
                                  [(entry['vendor'], entry['model'].casefold()) for entry in timeline_data])
    milestone_hrefs = {(entry['vendor'], entry['model'].casefold()): entry['href'] for entry in timeline_data}
    figure_file = ROOT / 'figures/index.json'
    figure_reports = {r['id']: r for r in json.loads(figure_file.read_text())['reports']} if figure_file.exists() else {}
    reader_meta = build_reader_meta(timeline, coverage, history, readers)
    report_search_terms = {}
    for model in timeline:
        terms = [model['model'], *model.get('search_aliases', [])]
        for slug in model.get('report_slugs', []):
            report_search_terms.setdefault((model['vendor'], slug), []).extend(terms)
    for (vendor, slug), source in sources.items():
        if source.get('reading_models'):
            report_search_terms.setdefault((vendor, slug), []).extend(source['reading_models'])
    slug_by_title = {(s['vendor'], s['title']): s['slug'] for s in sources.values()}
    report_licenses = {}
    arxiv_file = ROOT / 'arxiv-sources.json'
    if arxiv_file.exists():
        for entry in json.loads(arxiv_file.read_text()).get('sources', []):
            lic = (entry.get('license') or '').strip()
            if not lic:
                continue
            if entry.get('id'):
                report_licenses[entry['id']] = lic
            if entry.get('catalog_pdf'):
                report_licenses[entry['catalog_pdf']] = lic
    if not partial:
        reader_count, preview_count = build_readers(
            ROOT, output, readers, figure_reports, reports, reader_meta, reader_nav, report_licenses,
            assets_lock=lock_data, prune_unreferenced=prune_unreferenced, compat_paths=compat_set,
            figures_lock=figures_lock_data,
        )
    elif report_ids:
        reader_count, preview_count = build_readers(
            ROOT, output, readers, figure_reports, reports, reader_meta, reader_nav, report_licenses,
            only_ids=report_ids, assets_lock=lock_data, prune_unreferenced=prune_unreferenced,
            compat_paths=compat_set, figures_lock=figures_lock_data,
        )
    else:
        reader_count, preview_count = 0, 0
    brand = json.loads((ROOT / '.github/brand.json').read_text())
    models = [m for m in coverage['models'] if m.get('lifecycle', 'active') == 'active'
              and (m.get('latest_categories') or m.get('frontier_categories'))]
    current_keys = current_model_keys(models, history)
    for model, entry in zip(timeline, timeline_data):
        entry['categories'] = model['categories']
        entry['frontier'] = (model['vendor'], model['model'].casefold()) in current_keys
    if page_targets:
        fulltext_tfd_by_reader_path = {}
        for rec in load_textfold_index(
            ROOT, reports,
            assets_lock=lock_data,
            allow_missing_unreferenced=bool(lock_data is not None and prune_unreferenced),
        ).values():
            summary = summaries.get(rec.get('source_pdf', ''))
            if summary:
                vendor_id, slug_id = rec['id'].split(':', 1)
                fulltext_tfd_by_reader_path[reader_path(summary)] = f'fold/{vendor_id}/{slug_id}.tfd'
        # Real fragments for the showcase: the newest archived document, and a reader that has a figure.
        showcase_report = reports[0]
        showcase_reader, showcase_figure = None, None
        for report in reports:
            summary = summaries.get(report['local_path'])
            if not summary:
                continue
            figures_for = figure_reports.get(summary['id'], {}).get('figures') or []
            if figures_for:
                showcase_reader, showcase_figure = summary, figures_for[0]
                break
        if showcase_reader is None:
            raise ValueError('No reading page with a figure is available for the showcase section')
        timeline_template = (ROOT / 'site/timeline.html').read_text()
        template = (ROOT / 'site/template.html').read_text().replace('{{model_timeline}}', timeline_template)
        directory_template = (ROOT / 'site/models.html').read_text()
        reports_template = (ROOT / 'site/reports.html').read_text()
        milestone_template = (ROOT / 'site/milestones.html').read_text()
        for chinese in (False, True):
            labels = {v: publisher_label(v, chinese) for v in VENDORS}
            prefix = '../' if chinese else ''
            def mark(vendor):
                return publisher_mark(vendor, prefix)
            cards = []
            for r in reports:
                date = r['published_date'] or ('日期待确认' if chinese else 'Date unconfirmed')
                kind = DOCUMENT_TYPES[r['document_type']][0]
                badge = '' if kind.casefold() in r['title'].casefold() else f'<span class="document-badge" data-kind="{r["document_type"]}">{kind}</span>'
                revision = f" · {r['version']}" if r['version'].startswith('arxiv-') else ''
                target = report_target(r, summaries)
                summary = summaries.get(r['local_path'])
                slug = summary['id'].split(':', 1)[1] if summary else slug_by_title.get((r['vendor'], r['title']), '')
                linked_models = list(dict.fromkeys(report_search_terms.get((r['vendor'], slug), [])))
                card_search = ' '.join(filter(None, [
                    r['title'], r['vendor'], VENDORS[r['vendor']], labels[r['vendor']],
                    r['version'], date, *linked_models
                ]))
                tfd_rel = fulltext_tfd_by_reader_path.get(target, '')
                tfd_attr = f' data-tfd="{escape(prefix + tfd_rel)}"' if tfd_rel else ''
                cards.append(f'<article class="card" data-view="reports" data-vendor="{r["vendor"]}" data-type="{r["document_type"]}" data-category="" data-date="{r["published_date"]}" data-title="{escape(r["title"])}" data-search="{escape(card_search)}"{tfd_attr}><div class="card-heading"><div class="publisher">{mark(r["vendor"])}<span>{escape(labels[r["vendor"]])}</span></div></div>{badge}<h3><a class="card-link" href="{escape(target)}"{card_link_attributes(target)}>{escape(r["title"])}{card_link_mark(target)}{card_link_hint(target, chinese)}</a></h3><p class="date">{escape(date + revision)} · {r["pages"]} {"页" if chinese else "pages"}</p></article>')
            model_cards = '\n'.join(model_card(model, entry['href'], labels, current_keys, chinese, prefix, fulltext_tfd_by_reader_path)
                                    for model, entry in zip(timeline, timeline_data))
            publisher_options = ''.join(f'<option value="{v}">{escape(label)}</option>' for v, label in labels.items())
            type_options = ''.join(f'<option value="{k}">{v[0]}</option>' for k, v in DOCUMENT_TYPES.items())
            category_options = ''.join(f'<option value="{gid}">{escape(CATEGORY_GROUPS[gid][int(chinese)])}</option>' for gid in CATEGORY_GROUPS)
            values = {
                'lang': 'zh-CN' if chinese else 'en', 'prefix': '../' if chinese else '',
                'name': escape(brand['name']), 'tagline': escape(brand.get('hero_line_cn' if chinese else 'hero_line', brand['tagline_cn' if chinese else 'tagline'])),
                'intro': '原始报告，前沿模型。从语言与多模态 AI，到机器人与世界模型。' if chinese else 'Original reports. Frontier models. From language and multimodal AI to robotics and world models.',
                'switch': '../index.html' if chinese else 'cn/index.html', 'switch_label': '切换至 English' if chinese else 'Switch to 中文',
                'switch_compact': '中 → EN' if chinese else 'EN → 中',
                'repository': REPOSITORY, 'star': '给项目点个 Star' if chinese else 'Star on GitHub',
                'date_range': timeline_date_range(timeline),
                'report_count': str(len(reports)), 'publisher_count': str(len(VENDORS)), 'model_count': str(len(models)),
                'reports': '原始报告' if chinese else 'Original reports', 'publishers': '厂商' if chinese else 'Publishers',
                'report_unit': '份报告' if chinese else 'reports', 'lab_unit': '家厂商' if chinese else 'publishers',
                'models': '前沿模型' if chinese else 'Frontier models', 'updated': ('更新于：' if chinese else 'Updated: ') + coverage.get('updated_at', coverage['checked_at']),
                'quick_placeholder': '搜索模型与报告' if chinese else 'Search archive',
                'search': '搜索报告、模型或厂商' if chinese else 'Search reports, models, or publishers',
                'all_publishers': '全部厂商' if chinese else 'All publishers', 'all_types': '全部文档类型' if chinese else 'All document types',
                'all_categories': '全部模型类别' if chinese else 'All model categories',
                'publisher_options': publisher_options, 'type_options': type_options, 'category_options': category_options,
                'timeline_data': json.dumps(timeline_data, ensure_ascii=False).replace('<', '\\u003c'),
                'home_filter': ('<select id="timeline-lab" aria-label="' + ('按厂商筛选时间线' if chinese else 'Filter timeline by publisher')
                                + '"><option value="">' + ('全部厂商' if chinese else 'All publishers') + '</option>'
                                + publisher_options + '</select>'),
                'models_label': '个模型' if chinese else 'models',
                'open_directory': '进入模型库' if chinese else 'Open models',
                'preview_timeline': '在时间线查看' if chinese else 'Show on timeline',
                'archive_info': '收录统计与来源' if chinese else 'Archive statistics and sources',
                'zai_label': '智谱' if chinese else 'Z.ai',
                'moonshot_label': '月之暗面' if chinese else 'Moonshot AI',
                'timeline_title': '模型时间线' if chinese else 'Model timeline',
                'timeline_search': '搜索时间线中的模型或厂商' if chinese else 'Find a model or publisher on the timeline',
                'timeline_pan': '拖动浏览时间线' if chinese else 'Drag to explore the timeline',
                'timeline_help': '时间线操作帮助' if chinese else 'Timeline controls',
                'return_help': '返回首页帮助' if chinese else 'How to return home',
                'timeline_gesture': '按真实时间间隔排布 · 拖动平移 · 双击或双指缩放 · 悬停查看同一厂商' if chinese else 'Spaced by real time · Drag to pan · Double-click or pinch to zoom · Hover to trace a publisher',
                'timeline_expand': '切换大图模式' if chinese else 'Toggle large chart',
                'timeline_zoom_in': '放大时间线' if chinese else 'Zoom in',
                'timeline_zoom_out': '缩小时间线' if chinese else 'Zoom out',
                'timeline_fit': '全览' if chinese else 'Fit all',
                'timeline_overview_label': '全局模型时间线' if chinese else 'All model releases',
                'timeline_window_label': '可见时间范围' if chinese else 'Visible time window',
                'timeline_start_label': '起始日期' if chinese else 'Start date',
                'timeline_end_label': '结束日期' if chinese else 'End date',
                'timeline_overview_help': '拖动选区平移，拖动两端缩放；方向键调整，双击全览。' if chinese else 'Drag the window to pan or its ends to zoom. Use arrow keys to adjust; double-click to fit all.',
                'timeline_latest': '最新' if chinese else 'Latest',
                'timeline_span_label': '时间范围' if chinese else 'Time span',
                'timeline_span_all': '全部' if chinese else 'All',
                'timeline_span_2y': '2 年' if chinese else '2Y',
                'timeline_span_1y': '1 年' if chinese else '1Y',
                'timeline_span_6m': '6 个月' if chinese else '6M',
                'timeline_span_3m': '3 个月' if chinese else '3M',
                'timeline_undated': '日期待确认' if chinese else 'Date unconfirmed',
                'timeline_empty': '当前范围内没有已确认日期的模型' if chinese else 'No dated models in this view',
                'timeline_count_label': '个模型' if chinese else 'models',
                'timeline_count': str(len(timeline)),
                'undated_scope_option': ('<option value="undated">' + ('日期待确认' if chinese else 'Date unconfirmed') + '</option>') if any(not model['release_date'] for model in timeline) else '',
                'model_list_label': '模型列表' if chinese else 'Model list',
                'timeline_list_href': 'models.html', 'timeline_list_attrs': ' data-model-entry', 'timeline_list_arrow': '→',
                'all_models_link': f'浏览全部 {len(timeline)} 个模型' if chinese else f'Browse all {len(timeline)} models',
                'cards': '\n'.join(cards), 'empty': '未找到匹配结果，请调整搜索或筛选条件。' if chinese else 'No matches. Try a different search or filter.',
                'footer': '从原始报告走向技术洞察。' if chinese else 'From original reports to technical insight.',
                'footer_rights': (
                    f'第三方报告、图片与厂商标识归原权利人所有。版权或下架联系：'
                    f'<a href="mailto:{RIGHTS_EMAIL}">{RIGHTS_EMAIL}</a> · '
                    f'<a href="{TAKEDOWN_URL}" target="_blank" rel="noopener">GitHub Issue</a>。'
                    if chinese else
                    f"Third-party reports, figures and marks remain their publishers' property. Rights or takedown: "
                    f'<a href="mailto:{RIGHTS_EMAIL}">{RIGHTS_EMAIL}</a> · '
                    f'<a href="{TAKEDOWN_URL}" target="_blank" rel="noopener">GitHub Issue</a>.'
                ),
                'results': '条结果' if chinese else 'results',
                'explore': '探索报告' if chinese else 'Explore the archive',
                'browse_labs': '按厂商浏览' if chinese else 'Browse by publisher',
                'publisher_hint': '柱高按各厂商独立缩放。滑过柱形图或用左右键对比同一季度。' if chinese else
                                  'Bars scale per publisher. Hover or use the arrow keys to compare quarterly releases.',
                'clear': '清除筛选' if chinese else 'Clear filters',
                'sort_label': '排序' if chinese else 'Sort',
                'newest': '日期：由新到旧' if chinese else 'Date: newest first',
                'oldest': '日期：由旧到新' if chinese else 'Date: oldest first',
                'alphabetical': '标题：A–Z' if chinese else 'Title: A–Z',
                'palette_label': '厂商彩色模式' if chinese else 'Publisher colours',
                'theme_label': '外观' if chinese else 'Appearance',
                'light_theme': '浅色' if chinese else 'Light',
                'dark_theme': '深色' if chinese else 'Dark',
                'system_theme': '跟随系统' if chinese else 'System',
                'top': '回到顶部' if chinese else 'Back to top',
                'skip': '跳到内容' if chinese else 'Skip to content',
                'evidence': '原始文档 · 清晰分类 · 来源可追溯' if chinese else 'Original documents · Clear categories · Traceable sources',
                'page_title': ('AI Frontier — 官方前沿 AI 报告、核心原图与模型发布时间线' if chinese else
                               'AI Frontier — official frontier AI reports, core figures and a model timeline'),
                'description': (f'来自 {len(VENDORS)} 家厂商的 {len(reports)} 份官方技术报告、模型卡与系统卡，附原文概要、核心原图，以及 {len(timeline)} 个模型的发布时间线。'
                                if chinese else
                                f'{len(reports)} official technical reports, model cards and system cards from {len(VENDORS)} publishers, '
                                f'with source summaries, core figures and a release timeline of {len(timeline)} models.'),
                'nav_reports': '报告' if chinese else 'Reports',
                'nav_timeline': '时间线' if chinese else 'Timeline',
                'nav_labs': '厂商' if chinese else 'Publishers',
                'nav_models': '模型' if chinese else 'Models',
                'nav_milestones': '里程碑' if chinese else 'Milestones',
                'nav_label': '主导航' if chinese else 'Main navigation',
                'nav_explore_href': 'index.html#explore', 'nav_explore': '技术探索' if chinese else 'Explore',
                'nav_publishers_href': '#publishers', 'nav_timeline_href': '#timeline', 'nav_reports_href': 'reports.html',
                'nav_home': '首页' if chinese else 'Home', 'skip_href': '#publishers',
                'report_return_hint': '在顶部继续向上滑，返回刚才的首页位置。' if chinese else 'Scroll up past the top to return to where you left the home page.',
                'publisher_tiles': publisher_tiles(timeline, reports, labels, chinese, prefix),
                'stat_plate': cadence_plate(timeline, chinese),
                'reader_count': str(len(readers)),
                'reader_label': '篇含原文概要与核心原图的报告' if chinese else 'reports with an original-language summary and core figures',
                'figure_count': str(sum(len(record.get('figures') or []) for record in figure_reports.values())),
                'figure_label': '张核心原图，附印刷版图注与页码' if chinese else 'core figures with their printed captions and page numbers',
                'showcase_label': '收进来什么，读的人拿到什么' if chinese else 'What arrives and what a reader gets',
                'showcase_in_title': '收进来的' if chinese else 'What arrives',
                'showcase_in_lead': '官方文档按发布时的原样登记：标题、发布方、类型、日期、修订版本，以及发布方自己的链接。' if chinese else
                                    "Official documents are filed exactly as published: title, publisher, type, date, revision, and the publisher's own link.",
                'showcase_input': showcase_input(showcase_report, chinese),
                'showcase_out_title': '读的人拿到什么' if chinese else 'What a reader gets',
                'showcase_out_lead': '原文段落、带印刷版图注与页码的核心原图，以及并排的官方来源。' if chinese else
                                     'The original passage, the core figures with their printed captions and page numbers, and the official source beside them.',
                'showcase_output': showcase_output(showcase_reader, showcase_figure, chinese),
                'proof_title': '每份文档来自哪里' if chinese else 'Where every document comes from',
                'proof_lead': '官方来源、日期、修订与校验值逐份记录。' if chinese else 'Official sources, dates, revisions and checksums are recorded per document.',
                'proof_publisher': '厂商' if chinese else 'Publisher',
                'proof_reports': '报告' if chinese else 'Reports',
                'proof_models': '前沿模型' if chinese else 'Frontier models',
                'proof_latest': '最新一份' if chinese else 'Newest',
                'proof_source': '档案目录' if chinese else 'Collection',
                'proof_rows': proof_table(reports, models, readers, chinese),
                'proof_note': ('原始 PDF 保留在发布方；本站保留官方链接、记录的日期与修订，以及已校验文件的校验值。' if chinese else
                               'Original PDFs stay with their publishers; this archive keeps the official link, the recorded date and revision, '
                               'and a checksum of the file it verified.'),
                'cta_title': '少了一份报告，或发现了更新的修订？' if chinese else 'A missing report, or a newer revision?',
                'cta_lead': '把发布方的官方链接发来，核实后收录。' if chinese else "Send the publisher's official link and it will be verified and added.",
                'cta_action': '补充报告或提交更正' if chinese else 'Suggest a report or correction',
            }
            page_dir = output / 'cn' if chinese else output
            page_dir.mkdir(exist_ok=True)
            footer = template[template.index('<footer>'):]
            if 'home' in page_targets:
                page = template.replace('{{nav_explore_href}}', '#explore').replace(
                    '</head>', '<link rel="stylesheet" href="{{prefix}}explore.css">'
                    '<script type="module" src="{{prefix}}explore.mjs"></script></head>')
                for key, value in values.items():
                    page = page.replace('{{' + key + '}}', value)
                (page_dir / 'index.html').write_text(page, encoding='utf-8')
                # Keep bookmarked term queries working after moving Explore to the homepage.
                legacy = ('<!doctype html><html lang="' + values['lang'] + '"><meta charset="utf-8">'
                          '<title>' + values['nav_explore'] + '</title>'
                          '<script>location.replace("index.html"+location.search+"#explore")</script>'
                          '<a href="index.html#explore">' + values['nav_explore'] + '</a></html>')
                (page_dir / 'explore.html').write_text(legacy, encoding='utf-8')
            if 'models' in page_targets:
                directory_values = dict(values, home_filter='', page_title='模型 — AI Frontier' if chinese else 'Models — AI Frontier',
                                        description=f'浏览 {len(timeline)} 个历史与当前模型，阅读概要原文与核心图片。' if chinese else
                                                    f'Browse {len(timeline)} historical and current models, with original summaries and core figures.',
                                        switch='../models.html' if chinese else 'cn/models.html',
                                        directory_title='模型' if chinese else 'Models',
                                        directory_intro='历史与当前模型，直接阅读原文或访问官方来源。' if chinese else
                                                        'Historical and current models. Read the original report or visit the official source.',
                                        directory_search='搜索模型或厂商' if chinese else 'Search models or publishers',
                                        directory_scope='模型范围' if chinese else 'Model scope',
                                        all_models='全部模型' if chinese else 'All models', model_cards=model_cards,
                                        related_research=related_research_section(
                                            related_entries, reports, sources, summaries, web_readers, labels, chinese, prefix
                                        ),
                                        nav_publishers_href='index.html#publishers', nav_timeline_href='#timeline', timeline_list_href='#model-list', timeline_list_attrs='', timeline_list_arrow='↓',
                                        nav_reports_href='reports.html', skip_href='#collection')
                header = template.split('<main>', 1)[0].replace('data-page="home"', 'data-page="models"')
                group_data = json.dumps({'tagToGroup': TAG_TO_GROUP}, ensure_ascii=False).replace('<', '\\u003c')
                header = header.replace('src="{{prefix}}app.js"', 'src="{{prefix}}models.js"').replace(
                    '<script src="{{prefix}}models.js" defer>',
                    f'<script type="application/json" id="group-data">{group_data}</script><script src="{{{{prefix}}}}models.js" defer>')
                directory_page = directory_template.replace('{{page_header}}', header).replace('{{page_footer}}', footer).replace('{{model_timeline}}', timeline_template)
                for key, value in directory_values.items():
                    directory_page = directory_page.replace('{{' + key + '}}', value)
                (page_dir / 'models.html').write_text(directory_page, encoding='utf-8')
            if 'reports' in page_targets:
                report_values = dict(values, page_title='原始报告 — AI Frontier' if chinese else 'Original reports — AI Frontier',
                                     description=f'浏览来自 {len(VENDORS)} 家厂商的 {len(reports)} 份官方报告。' if chinese else
                                                 f'Browse {len(reports)} official reports from {len(VENDORS)} publishers.',
                                     switch='../reports.html' if chinese else 'cn/reports.html',
                                     nav_publishers_href='index.html#publishers', nav_timeline_href='models.html#timeline',
                                     nav_reports_href='reports.html', skip_href='#collection')
                report_header = template.split('<main>', 1)[0].replace('data-page="home"', 'data-page="reports"')
                report_header = report_header.replace('src="{{prefix}}app.js"', 'src="{{prefix}}reports.js"').replace(
                    '<script src="{{prefix}}timeline-layout.js" defer></script><script src="{{prefix}}timeline.js" defer></script>', '')
                report_page = reports_template.replace('{{page_header}}', report_header).replace('{{page_footer}}', footer)
                for key, value in report_values.items():
                    report_page = report_page.replace('{{' + key + '}}', value)
                (page_dir / 'reports.html').write_text(report_page, encoding='utf-8')
            if 'milestones' in page_targets:
                milestone_values = dict(
                    values,
                    page_title='里程碑 — AI Frontier' if chinese else 'Milestones — AI Frontier',
                    description=(f'按时间由新到旧排列的 {len(milestones)} 个公认转折点，每条附官方来源。' if chinese else
                                 f'{len(milestones)} recognised turning points, newest first, each with its official source.'),
                    switch='../milestones.html' if chinese else 'cn/milestones.html',
                    milestone_title='里程碑' if chinese else 'Milestones',
                    milestone_updated=('更新于：' if chinese else 'Updated: ') + str(milestone_data.get('reviewed_at', '')),
                    milestone_controls=milestone_controls(milestones, chinese),
                    milestone_blocks=milestone_blocks(milestones, milestone_hrefs, chinese, prefix),
                    nav_publishers_href='index.html#publishers', nav_timeline_href='models.html#timeline',
                    nav_reports_href='reports.html', skip_href='#milestones')
                milestone_header = template.split('<main>', 1)[0].replace('data-page="home"', 'data-page="milestones"')
                milestone_header = milestone_header.replace('<script src="{{prefix}}app.js" defer></script>', '')
                milestone_header = milestone_header.replace(
                    '<script src="{{prefix}}timeline-layout.js" defer></script><script src="{{prefix}}timeline.js" defer></script>', '')
                milestone_header = milestone_header.replace(
                    '</head>',
                    '<link rel="stylesheet" href="{{prefix}}milestones.css">'
                    '<script src="{{prefix}}milestones.js" defer></script></head>')
                milestone_page = milestone_template.replace('{{page_header}}', milestone_header).replace('{{page_footer}}', footer)
                for key, value in milestone_values.items():
                    milestone_page = milestone_page.replace('{{' + key + '}}', value)
                (page_dir / 'milestones.html').write_text(milestone_page, encoding='utf-8')
    copy_site_assets(output)
    if not partial:
        (output / 'terms').mkdir(exist_ok=True)
        for name in ('wordcloud.json', 'documents.json', 'term-details.json'):
            shutil.copyfile(ROOT / 'terms' / name, output / 'terms' / name)
        (output / 'assets').mkdir(exist_ok=True)
        shutil.copytree(ROOT / 'assets/vendors', output / 'assets/vendors', dirs_exist_ok=True)
        for icon in ICON_FILES:
            source = ROOT / 'assets/branding' / icon
            if not source.is_file():
                raise FileNotFoundError(f'Missing branding icon: {source}')
            shutil.copyfile(source, output / icon)
        write_robots(output)
        write_sitemap(output, readers)
        write_not_found(output)
        (output / '.nojekyll').touch()
        print(f'Built {reader_count} reading pages and {preview_count} figure previews; {len(reports)} reports and {len(models)} frontier entries in {output}')
    else:
        if page_targets:
            (output / 'terms').mkdir(exist_ok=True)
            for name in ('wordcloud.json', 'documents.json', 'term-details.json'):
                shutil.copyfile(ROOT / 'terms' / name, output / 'terms' / name)
            (output / 'assets').mkdir(exist_ok=True)
            if not (output / 'assets/vendors').exists():
                shutil.copytree(ROOT / 'assets/vendors', output / 'assets/vendors', dirs_exist_ok=True)
            for icon in ICON_FILES:
                target_icon = output / icon
                if not target_icon.is_file():
                    source = ROOT / 'assets/branding' / icon
                    if not source.is_file():
                        raise FileNotFoundError(f'Missing branding icon: {source}')
                    shutil.copyfile(source, target_icon)
        print(f'Partial build in {output}: {reader_count} reading pages, {preview_count} figure previews, pages={sorted(page_targets)}, assets synced')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '.cache/pages')
    parser.add_argument('--assets-only', action='store_true', help='Only sync static CSS/JS/TextFold assets into output')
    parser.add_argument('--only', action='append', default=[], help='Rebuild only specific target(s): vendor:slug, unique slug, home, models, reports, milestones, or pages')
    parser.add_argument('--assets-mode', choices=('local', 'locked'), default='local',
                        help="Serve reader images from local copies or from the asset lock's recorded URLs")
    parser.add_argument('--assets-lock', type=Path, default=ROOT / DEFAULT_LOCK_PATH,
                        help='Asset lock file used with --assets-mode locked')
    parser.add_argument('--prune-unreferenced', action='store_true',
                        help='Skip copying reader images no reader references')
    parser.add_argument('--compat-paths', type=Path, default=None,
                        help='JSON list or {"compat_paths": [...]} of image site paths that must always stay local')
    parser.add_argument('--figures-lock', type=Path, default=ROOT / DEFAULT_FIGURES_LOCK_PATH,
                        help='Figures lock file used with --assets-mode locked')
    args = parser.parse_args()
    if args.assets_only and args.only:
        parser.error('--assets-only cannot be combined with --only')
    build(args.output, assets_only=args.assets_only, only=args.only or None,
          assets_mode=args.assets_mode, assets_lock=args.assets_lock,
          prune_unreferenced=args.prune_unreferenced, compat_paths=args.compat_paths,
          figures_lock=args.figures_lock)
