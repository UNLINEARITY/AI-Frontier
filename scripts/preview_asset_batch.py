"""Build the pinned six-figure pilot under an existing local Pages preview."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

from fulltext_build import build_document
from textfold_static import copy_static_assets, write_static_reader

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / '.cache/pages'
OUTPUT = SITE / 'asset-batch'
REV = '55ecfdde5bb7cd2779d5e815ed6310865d7c34d0'
BASE = f'https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/{REV}/'
REPORTS = {
    'meta:llama-open-and-efficient-foundation-language-models': 'LLaMA',
    'microsoft:phi-1': 'Phi-1',
    'microsoft:phi-1-5': 'Phi-1.5',
}


def fetch(path):
    return subprocess.check_output(['curl', '-fsS', '--max-time', '20', '--retry', '2', BASE + path])


def main():
    manifest = json.loads(fetch('manifest.json'))['assets']
    records = {r['id']: r for r in json.loads((ROOT / 'reader-content/index.json').read_text())['reports']}
    links = []
    copy_static_assets(ROOT, OUTPUT)
    for rid, name in REPORTS.items():
        record = records[rid]
        urls = {}
        for asset in record['images']:
            sha = asset['sha256']
            path = f'objects/sha256/{sha[:2]}/{sha}.webp'
            entry, = [v for k, v in manifest.items() if k.startswith(rid + '/figure-') and v['path'] == path]
            data = fetch(path)
            if not (entry['license'] == 'CC-BY-4.0' and entry['authors'] and entry['source_page']
                    and entry['source_sha256'] == asset['source_sha256']
                    and entry['bytes'] == len(data) and entry['media_type'] == 'image/webp'
                    and hashlib.sha256(data).hexdigest() == sha == entry['sha256']):
                raise ValueError(path)
            urls[sha] = BASE + path
        if len(urls) != 2:
            raise ValueError(rid)
        doc = build_document(record, ROOT / record['document_path'], image_urls=urls)
        page = write_static_reader(ROOT, OUTPUT, record, doc, license_code='by/4.0')
        route = 'abstracts/' + rid.replace(':', '/') + '.html'
        for prefix in ('', 'cn/'):
            dest = OUTPUT / (prefix + route)
            dest.parent.mkdir(parents=True, exist_ok=True)
            html = (SITE / (prefix + route)).read_text()
            html = re.sub(r'((?:href|src|data-assets)=")(?:\.\./)+', r'\1/', html)
            html, count = re.subn(r'data-document="[^"]+"', f'data-document="/asset-batch/{page[:-5]}.tfd"', html)
            if count != 1:
                raise ValueError(route)
            dest.write_text(html)
        links.append(f'<h2>{name}</h2><a href="cn/{route}">中文</a> · <a href="{route}">English</a> · '
                     f'<a href="{page}">独立阅读</a> · <a href="/cn/{route}">本地图对照</a>')
        print(page, len(urls))
    (OUTPUT / 'index.html').write_text(
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>AI Frontier · 图片试点</title><style>body{font:16px/1.7 system-ui;margin:6vw;'
        'color-scheme:light dark}a{color:#15998e}h2{margin-bottom:0}</style><h1>AI Frontier · 图片试点</h1>'
        + ''.join(links) + f'<p><a href="https://github.com/UNLINEARITY/AI-Frontier-Assets/tree/{REV}">图源与署名</a></p>')


if __name__ == '__main__':
    main()
