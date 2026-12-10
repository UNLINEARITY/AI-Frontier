"""Export a reviewed, directly editable fulltext.md for one archived report.

The Markdown file is the single editable source for a reader: YAML front matter
(id, title, source_url, source_sha256, ocr_sha256), then the cleaned OCR text
with every image referenced as a committed ``images/<name>.webp`` file and
repaired tables already replaced by their whole-table image paragraph. The
export needs the local OCR workspace and PDFs (maintainer only); the site build
reads only the Markdown and the committed images.

Usage:
    uv run --with-requirements requirements-textfold.txt python scripts/export_fulltext.py \
        --vendor google --slug gemini-robotics-technical-report [--overwrite]

Existing fulltext.md files are never overwritten unless --overwrite is given:
a contributor's edits always win over a re-export.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textfold_sources import (apply_text_cleanup, checksum, normalize_ocr_markdown,  # noqa: E402
                              load_textfold_index)

ROOT = Path(__file__).resolve().parents[1]
FRONT_MATTER = ('---\nid: {id}\ntitle: {title}\nsource_url: {url}\n'
                'source_sha256: {source_sha256}\nocr_sha256: {ocr_sha256}\n---\n\n')


def code_fences(text):
    """Character spans of fenced code blocks, where no repair may touch."""
    spans, fence, pos, start = [], None, 0, 0
    for line in text.splitlines(keepends=True):
        marker = re.match(r'^[ \t]{0,3}(`{3,}|~{3,})', line)
        if fence is None:
            if marker:
                fence, start = marker[1][0], pos
        elif marker and marker[1][0] == fence and len(marker[1]) >= 3:
            spans.append((start, pos + len(line)))
            fence = None
        pos += len(line)
    if fence is not None:
        spans.append((start, len(text)))
    return spans


def outside_fences(spans, start, end):
    return not any(s < end and start < e for s, e in spans)


def _reference_key(raw):
    """The workspace-relative reference a markdown image points at."""
    return re.split(r'[?#]', raw, 1)[0]


def image_map(record):
    """Workspace-relative image reference -> committed images/<name>.webp basename."""
    mapping = {}
    if not record:
        return mapping
    workspace = Path(record['ocr_markdown']).parent
    for asset in record.get('images', []):
        if asset.get('recovery'):
            continue
        source = Path(asset['source_path'])
        if workspace in source.parents:
            mapping.setdefault(source.relative_to(workspace).as_posix(), Path(asset['path']).name)
    return mapping


def table_replacements(record):
    """Ordered (missing reference names, final webp basename) pairs for repaired tables."""
    pairs = []
    if not record:
        return pairs
    by_source = image_map(record)
    for fallback in record.get('table_image_fallbacks', []):
        img_path = fallback.get('img_path', '')
        name = (Path(img_path).name if img_path.startswith('assets/')
                else by_source.get(_reference_key(img_path)))
        if not name:
            raise ValueError(f'Unresolvable table fallback image: {img_path}')
        missing = tuple(_reference_key(value) for value in fallback.get('missing_nested_images', []))
        pairs.append((missing, name))
    return pairs


def rewrite_images(text, mapping):
    """Point OCR image references at the committed webp files."""

    def swap(match):
        target = mapping.get(_reference_key(match.group(2)))
        return match.group(1) + (f'images/{target}' if target else match.group(2)) + match.group(3)

    text = re.sub(r'(!\[[^\]\n]*\]\()([^)\n]+?)(\))', swap, text)
    text = re.sub(r'(src=")([^"\n]+)(")', swap, text)
    return text


def repair_tables(text, replacements):
    """Replace <table>…</table> blocks whose nested images went missing with their whole-table image."""
    for missing, name in replacements:
        spans = code_fences(text)
        replaced = False
        for match in re.finditer(r'<table\b.*?</table>', text, re.S | re.I):
            if not outside_fences(spans, match.start(), match.end()):
                continue
            if all(value in match.group(0) for value in missing):
                text = text[:match.start()] + f'![](images/{name})' + text[match.end():]
                replaced = True
                break
        if not replaced:
            raise ValueError(f'Table fallback not found in markdown (missing {missing})')
    return text


def export_document(root, row, record=None, overwrite=False):
    """Write reader-content/<vendor>/<slug>/fulltext.md for one catalog row."""
    root = Path(root)
    slug = record['id'].split(':', 1)[1] if record else Path(row['local_path']).stem
    vendor = row['vendor']
    report_id = f'{vendor}:{slug}'
    folder = root / 'reader-content' / vendor / slug
    workspace = root / 'ocr' / Path(row['local_path']).relative_to('pdfs').with_suffix('')
    source = workspace / (Path(row['local_path']).stem + '.md')
    if record is None or record.get('ocr_sha256') is None:
        raise ValueError(f'No OCR-derived reader for {report_id}: its full text comes from another source')
    if not source.is_file() or checksum(source) != record['ocr_sha256']:
        raise ValueError(f'OCR source missing or stale: {report_id}')
    text = source.read_text(encoding='utf-8-sig')
    ocr_sha256 = checksum(source)
    cleanup = folder / 'cleanup.json'
    if cleanup.is_file():
        text, _ = apply_text_cleanup(text, cleanup, report_id, row, ocr_sha256)
    text = normalize_ocr_markdown(text)
    text = rewrite_images(text, image_map(record))
    text = repair_tables(text, table_replacements(record))
    title = (record or {}).get('title') or row['title']
    front = ('---\nid: %s\ntitle: %s\nsource_url: %s\nsource_sha256: %s\nocr_sha256: %s\n---\n\n'
             % (report_id, title.replace('\n', ' '), row['source_url'], row['sha256'], ocr_sha256))
    target = folder / 'fulltext.md'
    if target.is_file() and not overwrite:
        raise ValueError(f'Refusing to overwrite existing fulltext: {target}')
    folder.mkdir(parents=True, exist_ok=True)
    target.write_text(front + text, encoding='utf-8')
    return target


def prepare(root, vendors=(), slugs=(), overwrite=False):
    with (root / 'catalog.csv').open(encoding='utf-8', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['status'] == 'archived']
    by_pdf = {r.get('source_pdf'): r for r in json.loads((root / 'abstracts/index.json').read_text())['reports']
              if r.get('source_pdf')}
    old = load_textfold_index(root, rows)
    written, skipped = 0, 0
    for row in rows:
        summary = by_pdf.get(row['local_path'])
        slug = summary['id'].split(':', 1)[1] if summary else Path(row['local_path']).stem + '--source-' + row['sha256'][:8]
        if vendors and row['vendor'] not in vendors or slugs and slug not in slugs:
            continue
        report_id = f'{row["vendor"]}:{slug}'
        if (old.get(report_id) or {}).get('origin') == 'arxiv':
            continue   # built from the LaTeX submission by arxiv_fulltext.py, never from OCR
        target = root / 'reader-content' / row['vendor'] / slug / 'fulltext.md'
        if target.is_file() and not overwrite:
            skipped += 1
            continue
        export_document(root, row, old.get(report_id), overwrite)
        written += 1
        if written % 25 == 0:
            print(f'Exported {written}', flush=True)
    print(f'fulltext.md: exported {written}, existing skipped {skipped}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vendor', action='append', default=[])
    parser.add_argument('--slug', action='append', default=[])
    parser.add_argument('--overwrite', action='store_true',
                        help='replace an existing fulltext.md (a contributor edit always wins by default)')
    args = parser.parse_args()
    prepare(ROOT, args.vendor, args.slug, args.overwrite)
