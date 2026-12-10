"""Report quality signals for the LaTeX-built readers so a reviewer can target the weak ones.

Usage: python scripts/arxiv_quality.py [--vendor V] [--slug S] [--threshold N]

Prints one line per arXiv-origin reader: text length, headings, images, pipe tables, and counts of
likely defects — unresolved references shown as "??", raw LaTeX commands left in the prose, raw HTML
tags, and placeholder markers for omitted content. Readers whose defect score exceeds --threshold
are listed first.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / 'reader-content/index.json'
RAW_LATEX = re.compile(r'(?<!\\)\\(?!TODO)[A-Za-z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?')
DEFECT_COMMANDS = {'begin', 'end', 'cite', 'citep', 'citet', 'ref', 'eqref', 'label', 'textbf', 'textit', 'emph', 'section', 'subsection', 'caption', 'item', 'frac', 'mathbf', 'text', 'left', 'right'}


def signals(body):
    prose = re.sub(r'\$\$.*?\$\$', '', body, flags=re.S)
    prose = re.sub(r'(?<!\\)\$[^$\n]+\$', '', prose)
    prose = re.sub(r'```.*?```', '', prose, flags=re.S)
    prose = re.sub(r'`[^`\n]+`', '', prose)
    commands = [m.group(1) for m in RAW_LATEX.finditer(prose)]
    defects = [c for c in commands if c in DEFECT_COMMANDS]
    return {
        'chars': len(body),
        'headings': len(re.findall(r'^#{1,6} ', body, flags=re.M)),
        'images': len(re.findall(r'^!\[[^\]]*\]\(images/', body, flags=re.M)),
        'tables': len(re.findall(r'^\|.*\|\s*$', body, flags=re.M)),
        'question_marks': len(re.findall(r'\?\?', body)),
        'raw_latex': len(defects),
        # HTML tables (pandoc's fallback for complex tables) and MathML annotations render fine; only
        # scaffolding that could leak into the page counts.
        'html_tags': len(re.findall(r'</?(?:div|figure|figcaption|img|p)\b', body)),
        'omitted': len(re.findall(r'\[omitted', body)),
        'unavailable': len(re.findall(r'Figure unavailable', body)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--vendor', action='append', default=[])
    parser.add_argument('--slug', action='append', default=[])
    parser.add_argument('--threshold', type=int, default=5)
    args = parser.parse_args()
    index = json.loads(INDEX.read_text(encoding='utf-8'))
    rows = []
    for record in index['reports']:
        if record.get('origin') != 'arxiv':
            continue
        vendor, slug = record['id'].split(':', 1)
        if args.vendor and vendor not in args.vendor or args.slug and slug not in args.slug:
            continue
        text = (ROOT / record['document_path']).read_text(encoding='utf-8')
        body = text.split('\n---\n', 1)[1] if text.startswith('---\n') else text
        s = signals(body)
        s['score'] = s['question_marks'] + s['raw_latex'] * 2 + s['html_tags'] + s['omitted'] * 3 + s['unavailable'] * 3
        s['id'] = record['id']
        rows.append(s)
    rows.sort(key=lambda r: -r['score'])
    weak = [r for r in rows if r['score'] > args.threshold]
    print(f'{len(rows)} LaTeX readers; {len(weak)} above threshold {args.threshold}')
    for r in rows:
        flag = '!' if r['score'] > args.threshold else ' '
        print(f"{flag} {r['score']:4} chars={r['chars']:7} h={r['headings']:3} img={r['images']:3} tab={r['tables']:3} ??={r['question_marks']:3} tex={r['raw_latex']:4} html={r['html_tags']:4} omit={r['omitted']:2} miss={r['unavailable']:2} {r['id']}")


if __name__ == '__main__':
    main()
