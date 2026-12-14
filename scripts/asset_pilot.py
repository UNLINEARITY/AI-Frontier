"""Build an isolated two-provider reader demo. No uploads or production changes.

uv run --with-requirements requirements-pages.txt python scripts/asset_pilot.py
Use --offline to replay the pinned snapshot from the local object cache.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request

from PIL import Image

from fulltext_build import build_document
from textfold_static import copy_static_assets, write_static_reader

ROOT = Path(__file__).resolve().parents[1]
REVISION = 'd2ca8fdb17be37d5f3f8fa0db42664f7e07cc1f8'
BASE = f'https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/{REVISION}/'
DIGEST = '0d1c502078a0dbd52a5fe5d141f55bc112ec011becd8c4fb490e8f16f8ac28bd'
OBJECT = f'objects/sha256/{DIGEST[:2]}/{DIGEST}.webp'
CACHE = ROOT / '.cache' / 'asset-pilot' / REVISION


def fetch(path, mime, limit):
    with urllib.request.urlopen(BASE + path, timeout=20) as response:
        if response.geturl() != BASE + path or response.headers.get_content_type() != mime:
            raise ValueError(f'Unexpected asset response: {path}')
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f'Oversized asset: {path}')
        return data


def verify(manifest, data):
    if manifest.get('schema_version') != 1:
        raise ValueError('Unexpected manifest version')
    entry = manifest['assets']['pilot/brand-mark']
    if entry['path'] != OBJECT or entry['sha256'] != DIGEST or entry['media_type'] != 'image/webp':
        raise ValueError('Unexpected pilot object')
    if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError('Asset size or checksum mismatch')
    with Image.open(io.BytesIO(data)) as image:
        if image.format != 'WEBP' or image.size != (entry['width'], entry['height']):
            raise ValueError('Asset dimensions or type mismatch')
        image.load()
    return entry


def snapshot(offline):
    manifest_file = CACHE / 'manifest.json'
    image_file = CACHE / OBJECT
    if offline:
        raw, data = manifest_file.read_bytes(), image_file.read_bytes()
    else:
        raw = fetch('manifest.json', 'text/plain', 65536)
        data = fetch(OBJECT, 'image/webp', 65536)
    entry = verify(json.loads(raw), data)
    if not offline:
        image_file.parent.mkdir(parents=True, exist_ok=True)
        manifest_file.write_bytes(raw)
        image_file.write_bytes(data)
    return entry, data


def build_demo(output, offline=False):
    entry, data = snapshot(offline)
    name = Path(OBJECT).name
    source = CACHE / 'fixture'
    (source / 'images').mkdir(parents=True, exist_ok=True)
    (source / 'images' / name).write_bytes(data)
    copy_static_assets(ROOT, output)
    links = []
    for mode in (['local'] if offline else ['remote', 'local']):
        site_path = f'assets/textfold-images/pilot/{mode}/{name}'
        title = 'AI Frontier · ' + ('GitHub 资源仓库' if mode == 'remote' else '本地资源')
        text = f'---\nid: pilot:{mode}\n---\n# {title}\n\n## 品牌图标\n\n'
        text += f'![AI Frontier](images/{name})\n\n图 1. AI Frontier · 180 × 180 · WebP\n'
        path = source / f'{mode}.md'
        path.write_text(text)
        record = {'id': 'pilot:' + mode, 'title': title, 'source_url': entry['source'],
                  'source_sha256': hashlib.sha256(text.encode()).hexdigest(),
                  'doc_meta': {'title': title, 'lang': 'zh'},
                  'images': [{**entry, 'site_path': site_path}]}
        urls = {DIGEST: BASE + OBJECT} if mode == 'remote' else {}
        doc = build_document(record, path, image_urls=urls)
        if not urls:
            target = output / site_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        page = write_static_reader(ROOT, output, record, doc)
        payload = Path(page).with_suffix('.tfd').as_posix()
        links.append(f'<a href="{mode}.html">{title}</a>')
        (output / f'{mode}.html').write_text(f"""<!doctype html><html lang="zh" data-theme="light">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>body{{max-width:750px;margin:6vh auto;padding:1em;font:16px system-ui;color:#112235}}
a{{color:#08766f}} h1{{font-size:1.6em}}</style>
<a href="./">← 资源预览</a> · <a href="{page}">独立阅读器 ↗</a>
<div class="reader-head"><h1>{title}</h1></div>
<div data-textfold-inline data-ui="zh" data-document="{payload}" data-assets="assets/textfold/">
<span class="textfold-loading">加载中…</span></div><script src="assets/textfold/inline.js"></script></html>""")
    (output / 'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>AI Frontier · 资源预览</title>'
        '<style>body{margin:12vh auto;padding:1em;max-width:640px;font:16px/1.7 system-ui;color:#112235}'
        'a{display:block;color:#08766f;padding:1em 0;border-top:1px solid #ccdada}</style>'
        '<h1>AI Frontier · 资源预览</h1><p>同一张品牌图标，两种加载方式。点击图片可放大查看。</p>'
        + ''.join(links) + '</html>')
    print(f'Verified {len(data)} bytes, SHA-256 {DIGEST}. Preview: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    build_demo(ROOT / '.cache/pages/asset-pilot', args.offline)
