"""Fetch the arXiv e-print source of every archived report whose PDF comes from arXiv.

The e-print endpoint returns the author's submission: usually a gzipped tar
archive with the LaTeX sources and the original figures, sometimes a single
gzipped ``.tex`` file, and for PDF-only submissions the PDF itself. Sources are
kept locally under ``arxiv-sources/`` exactly like the PDFs (ignored by Git);
``arxiv-sources.json`` is the committed manifest that binds every source to its
catalog row and PDF checksum.

Downloads are serial and rate limited (arXiv asks for a three-second pause
between requests); run the script once and resume at any time — a source whose
recorded bytes and checksum already match is not downloaded again.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'arxiv-sources.json'
SOURCES = ROOT / 'arxiv-sources'
DELAY = 3.0
USER_AGENT = 'AI-Frontier-archive/1.0 (research report source archiving; https://github.com/nonlinear/AI-Frontier)'
ARXIV_ID = re.compile(r'arxiv\.org/(?:pdf|abs|src|e-print)/([0-9]{4}\.[0-9]{4,5})(v[0-9]+)?', re.I)
LICENSE = re.compile(r'(?:arxiv\.org|creativecommons\.org)/licenses/([A-Za-z0-9_-]+(?:/[0-9.]+)?)/', re.I)
IMAGE_EXTENSIONS = {'.pdf', '.png', '.jpg', '.jpeg', '.eps', '.ps', '.svg', '.gif', '.tif', '.tiff', '.bmp'}
SCHEMA_VERSION = 1


def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S+00:00')


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def arxiv_reference(row):
    """(id, version) pinned to the catalog row; the version matches the archived PDF."""
    match = ARXIV_ID.search(row.get('pdf_url') or '') or ARXIV_ID.search(row.get('source_url') or '')
    if not match:
        return None
    return match.group(1), (match.group(2) or '')


def classify(data):
    """(kind, suffix) from the served bytes."""
    if data.startswith(b'%PDF'):
        return 'pdf', '.pdf'
    if data.startswith(b'\x1f\x8b'):
        return 'gzip', '.gz'
    if data.startswith(b'BZh'):
        return 'bzip2', '.bz2'
    if data.startswith(b'\x1f\x9d'):
        return 'compress', '.Z'
    if data.startswith(b'\xfd7zXZ\x00'):
        return 'xz', '.xz'
    if data.startswith(b'PK\x03\x04'):
        return 'zip', '.zip'
    return 'unknown', '.bin'


def request(url, attempts=4):
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, 'Accept': '*/*'})
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                return response.read(), response.headers.get('Content-Type', '')
        except urllib.error.HTTPError as error:
            if error.code in (403, 429, 500, 502, 503, 504) and attempt < attempts:
                wait = 60 * attempt
                print(f'  HTTP {error.code} on attempt {attempt}; waiting {wait}s', flush=True)
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt < attempts:
                wait = 30 * attempt
                print(f'  network error on attempt {attempt}: {error}; waiting {wait}s', flush=True)
                time.sleep(wait)
                continue
            raise


def decompress(data, kind):
    if kind == 'gzip':
        import gzip
        return gzip.decompress(data)
    if kind == 'bzip2':
        import bz2
        return bz2.decompress(data)
    if kind == 'xz':
        import lzma
        return lzma.decompress(data)
    if kind == 'zip':
        import zipfile
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return archive
    if kind == 'compress':
        import subprocess
        return subprocess.run(['gzip', '-dc'], input=data, capture_output=True, check=True).stdout
    raise ValueError(f'unsupported encoding: {kind}')


def safe_members(members):
    """Keep regular files, directories and in-tree links; drop everything else."""
    kept, dropped = [], []
    for member in members:
        parts = Path(member.name).parts
        unsafe = member.name.startswith('/') or '..' in parts or member.isdev()
        if unsafe:
            dropped.append(name)
        else:
            kept.append(member)
    return kept, dropped


def extract(archive_bytes, kind, target):
    """Extract the submission into ``target``; returns (files, dropped, warnings)."""
    target.mkdir(parents=True, exist_ok=True)
    warnings, dropped = [], []
    if kind == 'zip':
        with decompress(archive_bytes, kind) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                parts = Path(info.filename).parts
                if info.filename.startswith('/') or '..' in parts:
                    dropped.append(info.filename)
                    continue
                out = target / info.filename
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(archive.read(info))
        return sorted(p.relative_to(target).as_posix() for p in target.rglob('*') if p.is_file()), dropped, warnings
    payload = archive_bytes if kind == 'unknown' else decompress(archive_bytes, kind)
    if not tarfile.is_tarfile(io.BytesIO(payload)):
        # A single file: the main document itself.
        text = payload
        name = 'main.tex' if b'\\documentclass' in text[:4096] or b'\\begin{document}' in text else 'main.txt'
        (target / name).write_bytes(text)
        return [name], dropped, warnings
    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:*') as archive:
        members, dropped = safe_members(archive.getmembers())
        if dropped:
            warnings.append(f'dropped unsafe members: {dropped[:5]}')
        for member in members:
            if member.isdir():
                continue
            if member.issym() or member.islnk():
                # Resolve in-tree links to their target bytes; drop links pointing outside.
                link_target = Path(member.linkname)
                if member.issym() and not link_target.is_absolute():
                    resolved = (target / Path(member.name).parent / link_target)
                elif member.issym():
                    resolved = target / link_target.relative_to('/')
                else:
                    resolved = target / link_target
                try:
                    resolved = resolved.resolve()
                    resolved.relative_to(target.resolve())
                except ValueError:
                    dropped.append(member.name)
                    continue
                if resolved.is_file():
                    out = target / member.name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(resolved.read_bytes())
                continue
            stream = archive.extractfile(member)
            if stream is None:
                continue
            out = target / member.name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(stream.read())
    return sorted(p.relative_to(target).as_posix() for p in target.rglob('*') if p.is_file()), dropped, warnings


def tex_candidates(source_dir, files):
    candidates = []
    for name in files:
        if not name.endswith('.tex'):
            continue
        try:
            text = (source_dir / name).read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        if re.search(r'\\documentclass', text):
            candidates.append(name)
    return candidates


def figure_inventory(source_dir, files):
    figures = []
    for name in files:
        if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        path = source_dir / name
        figures.append({'path': name, 'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
    return figures


def fetch_license(arxiv_id, version):
    try:
        html, _ = request(f'https://arxiv.org/abs/{arxiv_id}{version}')
    except Exception as error:  # noqa: BLE001 - provenance is best effort
        return None, f'abs page unavailable: {error}'
    match = LICENSE.search(html.decode('utf-8', errors='replace'))
    return (match.group(1) if match else None), None


def load_manifest():
    if MANIFEST.is_file():
        return json.loads(MANIFEST.read_text(encoding='utf-8'))
    return {
        'schema_version': SCHEMA_VERSION,
        'policy': {
            'storage': 'arxiv-sources/ keeps the e-print bytes and the extracted submission locally; the directory is ignored by Git like pdfs/.',
            'binding': 'Every record binds the source to its catalog row and the archived PDF checksum; the version is the one the archived PDF was taken from.',
            'rate_limit': f'{DELAY:g}s between requests, serial; arXiv request rate guidance.',
            'statuses': {'latex': 'LaTeX sources extracted', 'tex_only': 'single document file, no archive',
                         'pdf_only': 'the submission is a PDF; the report keeps its OCR-derived reader',
                         'error': 'download or extraction failed; see error'},
        },
        'sources': [],
    }


def save_manifest(manifest):
    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')


def process(row, slug, manifest, delay, force, skip_license):
    arxiv_id, version = arxiv_reference(row)
    reference = f'{arxiv_id}{version}'
    report_id = f"{row['vendor']}:{slug}"
    folder = SOURCES / row['vendor'] / slug
    source_dir = folder / 'source'
    eprint_url = f'https://arxiv.org/e-print/{reference}'
    record = next((item for item in manifest['sources'] if item['id'] == report_id), None)
    if record is None:
        record = {'id': report_id, 'vendor': row['vendor'], 'slug': slug, 'title': row['title'],
                  'catalog_pdf': row['local_path'], 'catalog_sha256': row['sha256'],
                  'source_url': row['source_url'], 'arxiv_id': arxiv_id, 'version': version or None,
                  'abs_url': f'https://arxiv.org/abs/{reference}', 'eprint_url': eprint_url}
        manifest['sources'].append(record)
    elif record.get('catalog_pdf') != row['local_path'] or record.get('catalog_sha256') != row['sha256']:
        # The catalog now pins another revision: rebind the record to the current row and fetch that e-print.
        record.update(catalog_pdf=row['local_path'], catalog_sha256=row['sha256'], source_url=row['source_url'],
                      version=version or None, abs_url=f'https://arxiv.org/abs/{reference}', eprint_url=eprint_url,
                      title=row['title'])
        force = True
    record.setdefault('error', None)
    existing = ROOT / record['path'] if record.get('path') else None
    fresh = (not force and existing and existing.is_file()
             and record.get('eprint_sha256') == sha256_file(existing)
             and record.get('status') in ('latex', 'tex_only', 'pdf_only')
             and (record.get('status') == 'pdf_only' or source_dir.is_dir()))
    if fresh:
        print(f'[{report_id}] {reference} cached ({record["status"]})', flush=True)
    else:
        print(f'[{report_id}] {reference} downloading', flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        try:
            data, content_type = request(eprint_url)
        except Exception as error:  # noqa: BLE001
            record.update(status='error', error=f'download failed: {error}')
            print(f'  ERROR {error}', flush=True)
            return record
        time.sleep(delay)
        kind, _ = classify(data)
        if kind == 'gzip':
            # Name the file by what it holds: a tar archive or a single document.
            try:
                is_tar = tarfile.is_tarfile(io.BytesIO(decompress(data, 'gzip')))
            except Exception:  # noqa: BLE001
                is_tar = True
            name = 'e-print.tar.gz' if is_tar else 'e-print.tex.gz'
        else:
            name = 'e-print.pdf' if kind == 'pdf' else f'e-print{classify(data)[1]}'
        path = folder / name
        path.write_bytes(data)
        record.update(path=path.relative_to(ROOT).as_posix(), eprint_sha256=sha256_bytes(data),
                      eprint_bytes=len(data), http_content_type=content_type, encoding=kind,
                      retrieved_at=now(), error=None, status=None,
                      source_dir=(source_dir if kind != 'pdf' else folder).relative_to(ROOT).as_posix())
        if record.get('path') and existing and existing != path and existing.is_file():
            existing.unlink()
        if kind == 'pdf':
            record.update(status='pdf_only', main_tex=None, tex_files=[], figures=[], warnings=[])
            print(f'  pdf-only submission', flush=True)
        else:
            if source_dir.is_dir():
                for stale in source_dir.rglob('*'):
                    if stale.is_file() or stale.is_symlink():
                        stale.unlink()
            try:
                files, dropped, warnings = extract(data, kind, source_dir)
            except Exception as error:  # noqa: BLE001
                record.update(status='error', error=f'extraction failed: {error}')
                print(f'  ERROR extraction: {error}', flush=True)
                return record
            tex = tex_candidates(source_dir, files)
            record.update(status='latex' if len(files) > 1 else 'tex_only', files=len(files),
                          documentclass_tex_files=tex, main_tex=None,
                          figures=figure_inventory(source_dir, files),
                          warnings=warnings + [f'dropped: {d}' for d in dropped])
            print(f'  {record["status"]}: {len(files)} files, {len(tex)} documentclass tex, {len(record["figures"])} figures', flush=True)
    if not skip_license and record.get('license') is None and record.get('license_error') is None:
        license_name, error = fetch_license(arxiv_id, version)
        time.sleep(delay)
        record['license'] = license_name
        if error:
            record['license_error'] = error
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--vendor', action='append', default=[], help='only this vendor (repeatable)')
    parser.add_argument('--slug', action='append', default=[], help='only this report slug (repeatable)')
    parser.add_argument('--limit', type=int, default=0, help='stop after this many downloads (cached records do not count)')
    parser.add_argument('--delay', type=float, default=DELAY, help='seconds between requests')
    parser.add_argument('--force', action='store_true', help='download again even when the recorded bytes match')
    parser.add_argument('--skip-license', action='store_true', help='do not fetch abs pages for license information')
    args = parser.parse_args()
    with open(ROOT / 'catalog.csv', newline='', encoding='utf-8') as stream:
        rows = [r for r in csv.DictReader(stream) if r['status'] == 'archived']
    readers = {r['source_pdf']: r['id'].split(':', 1)[1] for r in json.loads((ROOT / 'reader-content/index.json').read_text(encoding='utf-8'))['reports']}
    abstracts_path = ROOT / 'abstracts/index.json'
    current = {}
    if abstracts_path.is_file():
        for r in json.loads(abstracts_path.read_text(encoding='utf-8'))['reports']:
            readers.setdefault(r.get('source_pdf'), r['id'].split(':', 1)[1])
            if r.get('source_pdf'):
                current[r['id'].split(':', 1)[1]] = r['source_pdf']
    manifest = load_manifest()
    downloads = 0
    for row in rows:
        if not arxiv_reference(row):
            continue
        slug = readers.get(row['local_path']) or (Path(row['local_path']).stem + '--source-' + row['sha256'][:8])
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', slug):
            print(f"skip {row['local_path']}: unsafe slug {slug}", flush=True)
            continue
        if args.vendor and row['vendor'] not in args.vendor:
            continue
        if args.slug and slug not in args.slug:
            continue
        if current.get(slug) and row['local_path'] != current[slug]:
            continue   # a superseded revision kept in the catalog as history
        cached = next((item for item in manifest['sources'] if item['id'] == f"{row['vendor']}:{slug}"), None)
        if args.limit and downloads >= args.limit:
            break
        if not (cached and cached.get('status') in ('latex', 'tex_only', 'pdf_only') and not args.force):
            downloads += 1
        process(row, slug, manifest, args.delay, args.force, args.skip_license)
        save_manifest(manifest)
    counts = {}
    for item in manifest['sources']:
        if item.get('path') and not item.get('source_dir'):
            folder = (ROOT / item['path']).parent
            item['source_dir'] = ((folder / 'source') if item.get('status') in ('latex', 'tex_only') else folder).relative_to(ROOT).as_posix()
        counts[item.get('status') or 'pending'] = counts.get(item.get('status') or 'pending', 0) + 1
    save_manifest(manifest)
    print(f'manifest: {counts}', flush=True)


if __name__ == '__main__':
    main()
