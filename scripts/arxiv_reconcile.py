"""Reconcile the LaTeX-built readers with the OCR-derived readers after a conversion run.

Usage: python scripts/arxiv_reconcile.py [--apply]

A LaTeX reader replaces its OCR counterpart only when it carries a comparable amount of text
(at least --min-ratio of the OCR Markdown's length and at least --min-chars). Everything else is
restored to the committed OCR package (fulltext.md, images and index record) so no reader gets
worse; newly collected reports have no OCR counterpart and simply lose their failed package.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / 'reader-content/index.json'
REPORT = ROOT / '.cache/arxiv-fulltext-report.json'


def head_index():
    text = subprocess.run(['git', 'show', 'HEAD:reader-content/index.json'], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return {r['id']: r for r in json.loads(text)['reports']}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--min-ratio', type=float, default=0.3)
    parser.add_argument('--min-chars', type=int, default=3000)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    report = {item['id']: item for item in json.loads(REPORT.read_text())}
    previous = head_index()
    index = json.loads(INDEX.read_text(encoding='utf-8'))
    keep, restore, drop = [], [], []
    for record in index['reports']:
        item = report.get(record['id'])
        if record.get('origin') != 'arxiv' or not item:
            keep.append(record)
            continue
        old = previous.get(record['id'])
        ocr_chars = 0
        if old:
            path = subprocess.run(['git', 'show', f"HEAD:{old['document_path']}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
            ocr_chars = len(path)
        ok = item['status'] == 'converted' and item['chars'] >= args.min_chars and (not old or item['chars'] >= args.min_ratio * ocr_chars)
        if ok:
            keep.append(record)
        elif old:
            restore.append(old)
        else:
            drop.append(record['id'])
    print(f'keep {len([r for r in keep if r.get("origin") == "arxiv"])} LaTeX readers, restore {len(restore)} OCR readers, drop {len(drop)} failed new packages')
    if not args.apply:
        for record in restore[:40]:
            item = report[record['id']]
            print(f"  restore {record['id']}: {item['status']} chars={item.get('chars', 0)}")
        for rid in drop[:40]:
            print(f"  drop {rid}: {report[rid]['status']}")
        return
    ids = {r['id'] for r in restore}
    index['reports'] = sorted(keep + restore, key=lambda r: r['id'])
    INDEX.write_text(json.dumps(index, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    for record in restore:
        folder = Path(record['document_path']).parent.as_posix()
        subprocess.run(['git', 'checkout', 'HEAD', '--', folder], cwd=ROOT, check=True)
    for rid in drop:
        record = next(r for r in index['reports'] if r['id'] == rid)
        subprocess.run(['git', 'rm', '-rq', '--cached', Path(record['document_path']).parent.as_posix()], cwd=ROOT, check=False)
    (ROOT / '.cache/arxiv-restored.json').write_text(json.dumps(sorted(ids), indent=1))
    print('restored ids recorded in .cache/arxiv-restored.json')


if __name__ == '__main__':
    main()
