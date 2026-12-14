"""Measure a built Pages directory by asset bucket and enforce size thresholds."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

MIB = 1024 * 1024
BUCKETS = (
    'assets/textfold-images',
    'assets/figures',
    'assets/textfold',
    'assets/vendors',
    'fold',
    'abstracts',
    'cn',
    'terms',
)


def classify_bucket(relative_posix: str) -> str:
    for prefix in BUCKETS:
        if relative_posix == prefix or relative_posix.startswith(prefix + '/'):
            return prefix
    return 'other'


def measure_site(site_dir: Path) -> dict:
    site_dir = Path(site_dir)
    if not site_dir.is_dir():
        raise FileNotFoundError(f'Site directory not found: {site_dir}')
    buckets = {name: {'bytes': 0, 'files': 0} for name in (*BUCKETS, 'other')}
    textfold_vendors: dict[str, dict[str, int]] = {}
    total_bytes = 0
    total_files = 0
    for path in site_dir.rglob('*'):
        if not path.is_file():
            continue
        size = path.stat().st_size
        rel = path.relative_to(site_dir).as_posix()
        bucket = classify_bucket(rel)
        buckets[bucket]['bytes'] += size
        buckets[bucket]['files'] += 1
        total_bytes += size
        total_files += 1
        if bucket == 'assets/textfold-images':
            parts = rel.split('/')
            if len(parts) >= 4:
                vendor = parts[2]
                slot = textfold_vendors.setdefault(vendor, {'bytes': 0, 'files': 0})
                slot['bytes'] += size
                slot['files'] += 1
    top_vendors = [
        {'vendor': vendor, **stats}
        for vendor, stats in sorted(textfold_vendors.items(), key=lambda item: (-item[1]['bytes'], item[0]))[:5]
    ]
    return {
        'site_dir': str(site_dir),
        'total_bytes': total_bytes,
        'total_mib': total_bytes / MIB,
        'total_files': total_files,
        'buckets': buckets,
        'top_textfold_vendors': top_vendors,
    }


def format_markdown_report(stats: dict, warn_mib: float, fail_mib: float) -> str:
    total_mib = stats['total_mib']
    status = 'FAIL' if total_mib >= fail_mib else ('WARN' if total_mib >= warn_mib else 'PASS')
    lines = [
        f'### Site build size ({status}: {total_mib:.1f} MiB / {fail_mib:.0f} MiB limit, {stats["total_files"]} files)',
        '',
        '| Bucket | Files | Size (MiB) | Share |',
        '| --- | ---: | ---: | ---: |',
    ]
    total_bytes = stats['total_bytes']
    ordered = sorted(stats['buckets'].items(), key=lambda item: (-item[1]['bytes'], item[0]))
    for name, info in ordered:
        if info['files'] == 0:
            continue
        share = (100.0 * info['bytes'] / total_bytes) if total_bytes else 0.0
        lines.append(f'| `{name}` | {info["files"]} | {info["bytes"] / MIB:.1f} | {share:.1f}% |')
    if stats['top_textfold_vendors']:
        lines += [
            '',
            'Top `assets/textfold-images` publishers: ' + ', '.join(
                f'`{item["vendor"]}` ({item["bytes"] / MIB:.1f} MiB / {item["files"]} files)'
                for item in stats['top_textfold_vendors']
            ),
        ]
    lines.append('')
    return '\n'.join(lines)


def check_site_size(
    site_dir: Path,
    warn_mib: float = 850.0,
    fail_mib: float = 950.0,
    summary_file: Path | None = None,
    json_out: Path | None = None,
) -> tuple[int, dict, str]:
    stats = measure_site(site_dir)
    report = format_markdown_report(stats, warn_mib, fail_mib)
    if summary_file is not None:
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        with summary_file.open('a', encoding='utf-8') as handle:
            handle.write(report + '\n')
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')
    total_mib = stats['total_mib']
    if total_mib >= fail_mib:
        return 1, stats, report
    return 0, stats, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site_dir', type=Path)
    parser.add_argument('--warn-mib', type=float, default=850.0)
    parser.add_argument('--fail-mib', type=float, default=950.0)
    parser.add_argument('--summary-file', type=Path, default=None)
    parser.add_argument('--json-out', type=Path, default=None)
    args = parser.parse_args(argv)
    if args.warn_mib > args.fail_mib:
        parser.error('--warn-mib must not exceed --fail-mib')
    summary_file = args.summary_file
    if summary_file is None and os.environ.get('GITHUB_STEP_SUMMARY'):
        summary_file = Path(os.environ['GITHUB_STEP_SUMMARY'])
    code, stats, report = check_site_size(
        args.site_dir, warn_mib=args.warn_mib, fail_mib=args.fail_mib,
        summary_file=summary_file, json_out=args.json_out,
    )
    print(report)
    total_mib = stats['total_mib']
    if total_mib >= args.fail_mib:
        print(f'::error::Built site size {total_mib:.1f} MiB reached fail threshold {args.fail_mib:.0f} MiB')
    elif total_mib >= args.warn_mib:
        print(f'::warning::Built site size {total_mib:.1f} MiB reached warning threshold {args.warn_mib:.0f} MiB')
    else:
        print(f'PASS: built site size {total_mib:.1f} MiB ({stats["total_files"]} files; warn={args.warn_mib:.0f} MiB, fail={args.fail_mib:.0f} MiB)')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
