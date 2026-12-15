"""Offline regressions for locked reader assets and site builds.

Everything here runs without network access: the real repository lock is
checked against the committed reader-content packages, and the synthetic
fixtures build complete, validable site trees in temporary directories.
"""
import csv
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / '.agents/skills/af-validate/scripts'))
import assets as assets_cli  # noqa: E402
import check_project  # noqa: E402
from asset_lock import (canonical_object_key, format_provider_url,  # noqa: E402
                        load_figures_lock, load_lock, resolve_figure_urls, resolve_report_urls)
from build_readers import build_readers  # noqa: E402
from fulltext_build import build_document  # noqa: E402

PILOT_IDS = (
    'meta:llama-open-and-efficient-foundation-language-models',
    'microsoft:phi-1',
    'microsoft:phi-1-5',
)
PROVIDERS = {'assets-01': {'kind': 'github_raw', 'repo': 'UNLINEARITY/AI-Frontier-Assets'}}
REVISION = '0123456789abcdef0123456789abcdef01234567'
RAW_BASE = 'https://raw.githubusercontent.com'


def sha_hex(seed):
    return hashlib.sha256(seed).hexdigest()


def webp_bytes(width, height, color='teal'):
    data = io.BytesIO()
    Image.new('RGB', (width, height), color).save(data, 'WEBP', lossless=True)
    return data.getvalue()


def png_bytes(width, height, color='navy'):
    data = io.BytesIO()
    Image.new('RGB', (width, height), color).save(data, 'PNG')
    return data.getvalue()


def locked_entry(image, data, *, license_code, use_id, provider='assets-01', revision=REVISION):
    """One reviewed use: the delivered WebP digest plus the indexed provenance."""
    return {
        'provider': provider,
        'revision': revision,
        'sha256': hashlib.sha256(data).hexdigest(),
        'source_sha256': image['source_sha256'],
        'bytes': len(data),
        'width': image['width'],
        'height': image['height'],
        'license': license_code,
        'use_id': use_id,
    }


def lock_document(entries, providers=PROVIDERS):
    return {'schema_version': 1, 'providers': providers, 'entries': entries}


def write_lock_file(root, entries, providers=PROVIDERS, name='reader-content/assets-lock.json'):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock_document(entries, providers)), encoding='utf-8')
    return path


def make_fixture(root, specs):
    """A minimal offline repository: reader packages plus the metadata validate() reads.

    Every report gets an archived catalog row, a registered source, an (empty)
    summary and figure record, and a committed reader package whose images are
    real WebP files, so build_readers and check_project.validate both run.
    """
    reports, abstracts, sources, figures, selections, catalog = [], [], [], [], [], []
    summaries = {}
    for spec in specs:
        report_id, vendor, slug = spec['id'], *spec['id'].split(':', 1)
        folder = root / 'reader-content' / vendor / slug
        (folder / 'images').mkdir(parents=True, exist_ok=True)
        pdf_digest = sha_hex(f'pdf:{report_id}'.encode())
        images = []
        for name, data in spec['images']:
            (folder / 'images' / name).write_bytes(data)
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
            images.append({
                'path': f'reader-content/{vendor}/{slug}/images/{name}',
                'sha256': hashlib.sha256(data).hexdigest(),
                'source_sha256': sha_hex(f'source:{report_id}:{name}'.encode()),
                'site_path': f'assets/textfold-images/{vendor}/{slug}/{name}',
                'width': width,
                'height': height,
            })
        record = {
            'id': report_id, 'vendor': vendor, 'title': spec['title'], 'version': 'arxiv-v1',
            'source_pdf': spec['source_pdf'], 'source_sha256': pdf_digest,
            'source_url': spec['source_url'],
            'document_path': f'reader-content/{vendor}/{slug}/fulltext.md',
            'images': images,
            'doc_meta': {
                'id': report_id, 'title': spec['title'], 'authors': [], 'date': '2024-01-01',
                'version': 'arxiv-v1', 'abs_url': spec['source_url'], 'html_url': spec['source_url'],
                'source': {'kind': 'markdown', 'name': 'fulltext.md'}, 'source_sha256': pdf_digest,
                'label': spec['title'], 'license': '', 'langs': ['en'], 'stale': [], 'versions': {},
                'local': True, 'ai_generated': False, 'folding': 'first-sentence',
            },
        }
        reports.append(record)
        (folder / 'fulltext.md').write_text(f'---\nid: {report_id}\n---\n{spec["body"]}', encoding='utf-8')
        markdown_path = f'abstracts/{vendor}/{slug}.md'
        (root / markdown_path).parent.mkdir(parents=True, exist_ok=True)
        (root / markdown_path).write_text(f'# {spec["title"]}\n\nFixture note for {report_id}.\n', encoding='utf-8')
        sources.append({'vendor': vendor, 'slug': slug, 'document_type': 'technical-reports',
                        'source_url': spec['source_url']})
        catalog.append({'status': 'archived', 'local_path': spec['source_pdf'], 'sha256': pdf_digest,
                        'pages': '1', 'version': 'arxiv-v1', 'published_date': '2024-01-01'})
        summaries[report_id] = {'id': report_id, 'title': spec['title'], 'source_pdf': spec['source_pdf'],
                                'source_sha256': pdf_digest, 'source_url': spec['source_url'],
                                'markdown_path': markdown_path}
        abstracts.append({'id': report_id, 'source_pdf': spec['source_pdf'], 'source_sha256': pdf_digest,
                          'pages': [1], 'text': '', 'text_sha256': None, 'status': 'no_summary_identified',
                          'markdown_path': markdown_path})
        figures.append({'id': report_id, 'source_sha256': pdf_digest, 'figures': []})
        selections.append({'id': report_id, 'source_sha256': pdf_digest, 'figures': []})
    (root / 'scripts').mkdir(exist_ok=True)
    (root / 'scripts/archive_reports.py').write_text(
        'VENDORS = {"alpha": "Alpha Research", "beta": "Beta Labs", "gamma": "Gamma Org"}\n'
        'DOCUMENT_TYPES = {"technical-reports": "Technical reports"}\n'
        'MODEL_CATEGORIES = {}\n', encoding='utf-8')
    (root / 'sources.json').write_text(json.dumps(sources), encoding='utf-8')
    (root / 'model-coverage.json').write_text(json.dumps({'models': []}), encoding='utf-8')
    with (root / 'catalog.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(catalog[0]))
        writer.writeheader()
        writer.writerows(catalog)
    (root / 'abstracts').mkdir(exist_ok=True)
    (root / 'abstracts/index.json').write_text(json.dumps({'reports': abstracts}), encoding='utf-8')
    (root / 'figures').mkdir(exist_ok=True)
    (root / 'figures/index.json').write_text(json.dumps({'reports': figures}), encoding='utf-8')
    (root / 'figures/selections.json').write_text(json.dumps(selections), encoding='utf-8')
    (root / 'reader-content/index.json').write_text(
        json.dumps({'schema_version': 1, 'reports': reports}), encoding='utf-8')
    for target in ('site/reader.html', 'site/vendor/textfold/template.html'):
        destination = root / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / target).read_bytes())
    return {'root': root, 'records': {record['id']: record for record in reports},
            'summaries': summaries, 'catalog': catalog}


def build_site(fixture, output, *, assets_lock=None, prune_unreferenced=False, compat_paths=None):
    """Run the reader build for the fixture and add the pages validate() requires."""
    build_readers(fixture['root'], output, fixture['summaries'], {}, fixture['catalog'],
                  assets_lock=assets_lock, prune_unreferenced=prune_unreferenced, compat_paths=compat_paths)
    for name in ('index.html', 'reports.html', 'models.html', 'cn/index.html',
                 'cn/reports.html', 'cn/models.html'):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('<!doctype html><meta charset="utf-8"><title>fixture</title>', encoding='utf-8')
    for name in ('favicon.ico', 'favicon.svg', 'apple-touch-icon.png', 'theme-init.js',
                 'navigation-init.js', 'style.css', 'shared.js', 'reader.js'):
        (output / name).touch()
    return output


def validate_site(root, site, *, assets_mode='local', assets_lock=None,
                  prune_unreferenced=False, compat_paths=None):
    errors, _ = check_project.validate(root, site=site, assets_mode=assets_mode, assets_lock=assets_lock,
                                       prune_unreferenced=prune_unreferenced, compat_paths=compat_paths)
    return errors


def tfd_text(site, report_id):
    vendor, slug = report_id.split(':', 1)
    return gzip.decompress((site / 'fold' / vendor / f'{slug}.tfd').read_bytes()).decode('utf-8')


def rewrite_tfd(test, path, replacements):
    """Re-emit one gzip .tfd with only the given URL strings replaced."""
    document = json.loads(gzip.decompress(path.read_bytes()))
    raw = json.dumps(document, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    for old, new in replacements:
        test.assertIn(old, raw)
        raw = raw.replace(old, new)
    path.write_bytes(gzip.compress(raw.encode('utf-8'), mtime=0))


class AssetLockTests(unittest.TestCase):
    def test_url_override_cannot_bypass_local_checksum(self):
        expected_sha = sha_hex(b'expected')
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            doc = folder / 'fulltext.md'
            doc.write_text('---\nid: pilot:test\n---\n![Image](images/test.webp)\n')
            (folder / 'images').mkdir()
            (folder / 'images/test.webp').write_bytes(b'changed')
            site_path = 'assets/textfold-images/pilot/test/test.webp'
            record = {'id': 'pilot:test', 'images': [
                {'path': 'images/test.webp', 'site_path': site_path,
                 'sha256': expected_sha}]}
            remote_url = format_provider_url(PROVIDERS['assets-01'], REVISION, expected_sha)
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                build_document(record, doc, image_urls={site_path: remote_url})

    def test_repo_assets_lock_resolves_all_pinned_uses(self):
        lock = load_lock(ROOT / 'reader-content/assets-lock.json')
        self.assertEqual(set(lock['providers']), {'assets-01'})
        self.assertEqual(lock['providers']['assets-01'],
                         {'kind': 'github_raw', 'repo': 'UNLINEARITY/AI-Frontier-Assets'})
        self.assertLessEqual(set(PILOT_IDS), set(lock['entries']))
        index = json.loads((ROOT / 'reader-content/index.json').read_text())
        records = {record['id']: record for record in index['reports']}
        total = 0
        for report_id, entries in lock['entries'].items():
            self.assertIn(report_id, records)
            registered = {asset['site_path']: asset for asset in records[report_id]['images']}
            self.assertLessEqual(set(entries), set(registered))
            for site_path, entry in entries.items():
                self.assertNotEqual(entry['revision'], '0' * 40)
                if report_id in PILOT_IDS:
                    self.assertEqual(entry['revision'], '55ecfdde5bb7cd2779d5e815ed6310865d7c34d0')
                asset = registered[site_path]
                self.assertEqual(entry['sha256'], asset['sha256'])
                self.assertEqual(entry['source_sha256'], asset['source_sha256'])
                total += 1
        self.assertGreaterEqual(total, 6)
        sample_ids = [*PILOT_IDS, 'meta:v-jepa-2-1-technical-report', sorted(lock['entries'])[0], sorted(lock['entries'])[-1]]
        for report_id in dict.fromkeys(rid for rid in sample_ids if rid in records):
            record = records[report_id]
            registered = {asset['site_path']: asset for asset in record['images']}
            urls = resolve_report_urls(ROOT, record, lock)
            for site_path, url in urls.items():
                entry = lock['entries'][report_id][site_path]
                asset = registered[site_path]
                if (ROOT / asset['path']).is_file():
                    self.assertEqual(entry['sha256'],
                                     hashlib.sha256((ROOT / asset['path']).read_bytes()).hexdigest())
                self.assertEqual(url, format_provider_url(
                    lock['providers'][entry['provider']], entry['revision'], entry['sha256']))
                self.assertTrue(url.startswith(RAW_BASE + '/UNLINEARITY/AI-Frontier-Assets/'),
                                f'unexpected provider host: {url}')
                self.assertEqual(url.split(f'/{entry["revision"]}/', 1)[1],
                                 canonical_object_key(entry['sha256']))

    def test_same_sha_across_different_licenses_and_two_paths_in_one_report(self):
        shared = webp_bytes(180, 120, 'teal')
        img_b1 = webp_bytes(200, 100, 'maroon')
        img_b2 = webp_bytes(90, 60, 'navy')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = make_fixture(root, [
                {'id': 'alpha:report-a', 'title': 'Locked report',
                 'source_pdf': 'pdfs/alpha/report-a--arxiv-v1.pdf',
                 'source_url': 'https://arxiv.org/abs/2301.00001',
                 'images': [('figure.webp', shared)],
                 'body': '# Locked report\n\nIntro paragraph.\n\n![Figure 1](images/figure.webp)\n'},
                {'id': 'beta:report-b', 'title': 'Unlocked report',
                 'source_pdf': 'pdfs/beta/report-b--arxiv-v1.pdf',
                 'source_url': 'https://arxiv.org/abs/2301.00002',
                 'images': [('figure.webp', shared)],
                 'body': '# Unlocked report\n\nIntro paragraph.\n\n![Figure 1](images/figure.webp)\n'},
            ])
            record_a, record_b = fixture['records']['alpha:report-a'], fixture['records']['beta:report-b']
            site_a = record_a['images'][0]['site_path']
            site_b = record_b['images'][0]['site_path']
            self.assertNotEqual(site_a, site_b)
            entry_a = locked_entry(record_a['images'][0], shared,
                                   license_code='CC-BY-4.0', use_id='alpha:report-a/figure-1')
            entries = {'alpha:report-a': {site_a: entry_a}}
            url_a = format_provider_url(PROVIDERS['assets-01'], REVISION, entry_a['sha256'])
            # Identical bytes under a different license resolve nothing for the
            # unlocked report: locks are per-use maps, never a global digest map.
            self.assertEqual(resolve_report_urls(root, record_a, lock_document(entries)), {site_a: url_a})
            self.assertEqual(resolve_report_urls(root, record_b, lock_document(entries)), {})
            doc_a = build_document(record_a, root / record_a['document_path'],
                                   image_urls={site_a: url_a})
            self.assertEqual(doc_a['images'], [url_a])
            doc_b = build_document(record_b, root / record_b['document_path'])
            self.assertEqual(doc_b['images'], [site_b])
            with self.assertRaisesRegex(ValueError, 'Unknown image site_path'):
                build_document(record_b, root / record_b['document_path'], image_urls={site_a: url_a})
            lock_path = write_lock_file(root, entries)
            site = build_site(fixture, root / 'site-locked', assets_lock=lock_document(entries))
            self.assertIn(url_a, tfd_text(site, 'alpha:report-a'))
            self.assertNotIn(site_a, tfd_text(site, 'alpha:report-a'))
            tfd_b = tfd_text(site, 'beta:report-b')
            self.assertNotIn(RAW_BASE, tfd_b)
            self.assertIn(f'../../{site_b}', tfd_b)
            self.assertFalse((site / site_a).exists(), 'locked use must lose its local copy')
            self.assertEqual((site / site_b).read_bytes(), shared, 'unlocked report keeps its local copy')
            self.assertEqual(validate_site(root, site, assets_mode='locked', assets_lock=lock_path), [])
            site_local = build_site(fixture, root / 'site-local')
            for report_id, site_path in (('alpha:report-a', site_a), ('beta:report-b', site_b)):
                self.assertIn(f'../../{site_path}', tfd_text(site_local, report_id))
            self.assertEqual(validate_site(root, site_local), [])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = make_fixture(root, [
                {'id': 'gamma:report-c', 'title': 'Two paths',
                 'source_pdf': 'pdfs/gamma/report-c--arxiv-v1.pdf',
                 'source_url': 'https://arxiv.org/abs/2301.00003',
                 'images': [('img1.webp', img_b1), ('img2.webp', img_b2)],
                 'body': ('# Two paths\n\nIntro paragraph.\n\n'
                          '![Figure 1](images/img1.webp)\n\n![Figure 2](images/img2.webp)\n')},
            ])
            record_c = fixture['records']['gamma:report-c']
            site_c1, site_c2 = (record_c['images'][0]['site_path'], record_c['images'][1]['site_path'])
            entry_c1 = locked_entry(record_c['images'][0], img_b1,
                                    license_code='CC-BY-4.0', use_id='gamma:report-c/figure-1')
            entries = {'gamma:report-c': {site_c1: entry_c1}}
            url_c1 = format_provider_url(PROVIDERS['assets-01'], REVISION, entry_c1['sha256'])
            self.assertEqual(resolve_report_urls(root, record_c, lock_document(entries)), {site_c1: url_c1})
            doc_c = build_document(record_c, root / record_c['document_path'],
                                   image_urls={site_c1: url_c1})
            self.assertEqual(sorted(doc_c['images']), sorted([url_c1, site_c2]))
            lock_path = write_lock_file(root, entries)
            site = build_site(fixture, root / 'site-locked', assets_lock=lock_document(entries))
            tfd_c = tfd_text(site, 'gamma:report-c')
            self.assertIn(url_c1, tfd_c)
            self.assertIn(f'../../{site_c2}', tfd_c)
            self.assertFalse((site / site_c1).exists())
            self.assertEqual((site / site_c2).read_bytes(), img_b2)
            self.assertEqual(validate_site(root, site, assets_mode='locked', assets_lock=lock_path), [])

    def test_lock_rejects_bad_entries_duplicate_keys_mutable_refs_and_unknown_paths(self):
        data = webp_bytes(64, 48, 'olive')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = make_fixture(root, [
                {'id': 'alpha:report-a', 'title': 'Locked report',
                 'source_pdf': 'pdfs/alpha/report-a--arxiv-v1.pdf',
                 'source_url': 'https://arxiv.org/abs/2301.00001',
                 'images': [('img.webp', data)],
                 'body': '# Locked report\n\nIntro.\n\n![Figure 1](images/img.webp)\n'},
            ])
            record = fixture['records']['alpha:report-a']
            image = record['images'][0]
            entry = locked_entry(image, data, license_code='CC-BY-4.0', use_id='alpha:report-a/figure-1')
            lock_path = root / 'lock.json'

            def write(document):
                lock_path.write_text(json.dumps(document), encoding='utf-8')
                return lock_path

            # The valid baseline resolves and passes its own format gate.
            write(lock_document({'alpha:report-a': {image['site_path']: entry}}))
            self.assertEqual(resolve_report_urls(root, record, json.loads(lock_path.read_text())),
                             {image['site_path']: format_provider_url(
                                 PROVIDERS['assets-01'], REVISION, entry['sha256'])})
            # Duplicate JSON keys are refused outright, not last-one-wins.
            entry_text = json.dumps(entry)
            site_key = json.dumps(image['site_path'])
            lock_path.write_text(
                '{"schema_version": 1, "providers": %s, "entries": {"alpha:report-a": {%s: %s, %s: %s}}}'
                % (json.dumps(PROVIDERS), site_key, entry_text, site_key, entry_text), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                load_lock(lock_path)
            # A mutable ref is not a revision.
            with self.assertRaisesRegex(ValueError, 'mutable ref'):
                format_provider_url(PROVIDERS['assets-01'], 'main', entry['sha256'])
            with self.assertRaisesRegex(ValueError, 'revision must be a full lowercase 40-hex'):
                load_lock(write(lock_document(
                    {'alpha:report-a': {image['site_path']: dict(entry, revision='main')}})))
            # Only allowlisted repositories may be addressed.
            with self.assertRaisesRegex(ValueError, 'allowlisted'):
                load_lock(write(lock_document({'alpha:report-a': {image['site_path']: entry}},
                                              {'assets-01': {'kind': 'github_raw', 'repo': 'other/repo'}})))
            # Malformed digests never reach the resolver.
            with self.assertRaisesRegex(ValueError, 'sha256 must be 64 lowercase hex'):
                load_lock(write(lock_document(
                    {'alpha:report-a': {image['site_path']: dict(entry, sha256='ZZ' + entry['sha256'][2:])}})))
            # Resolving against the real package catches semantic mismatches.
            def resolve_with(bad_entry):
                return resolve_report_urls(root, record, lock_document(
                    {'alpha:report-a': {image['site_path']: bad_entry}}))
            with self.assertRaisesRegex(ValueError, 'sha256 mismatch'):
                resolve_with(dict(entry, sha256=sha_hex(b'wrong')))
            with self.assertRaisesRegex(ValueError, 'source_sha256 mismatch'):
                resolve_with(dict(entry, source_sha256=sha_hex(b'wrong source')))
            with self.assertRaisesRegex(ValueError, 'byte length mismatch'):
                resolve_with(dict(entry, bytes=1))
            with self.assertRaisesRegex(ValueError, 'width mismatch'):
                resolve_with(dict(entry, width=1))
            # The lock never follows paths outside the report.
            traversal = 'assets/textfold-images/alpha/report-a/../img.webp'
            with self.assertRaisesRegex(ValueError, 'path traversal'):
                load_lock(write(lock_document({'alpha:report-a': {traversal: entry}})))
            # And build_document only accepts overrides for this report's own
            # registered site paths.
            with self.assertRaisesRegex(ValueError, 'Unknown image site_path'):
                build_document(record, root / record['document_path'],
                               image_urls={'assets/textfold-images/unknown/x.webp': 'https://example.org/x.webp'})

    def test_negative_tfd_tampering_caught_by_validator(self):
        data_a = webp_bytes(140, 90, 'crimson')
        data_b = webp_bytes(150, 80, 'steelblue')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = make_fixture(root, [
                {'id': 'alpha:report-a', 'title': 'Report A',
                 'source_pdf': 'pdfs/alpha/report-a--arxiv-v1.pdf',
                 'source_url': 'https://arxiv.org/abs/2301.00001',
                 'images': [('img.webp', data_a)],
                 'body': '# Report A\n\nIntro.\n\n![Figure 1](images/img.webp)\n'},
                {'id': 'beta:report-b', 'title': 'Report B',
                 'source_pdf': 'pdfs/beta/report-b--arxiv-v1.pdf',
                 'source_url': 'https://arxiv.org/abs/2301.00002',
                 'images': [('img.webp', data_b)],
                 'body': '# Report B\n\nIntro.\n\n![Figure 1](images/img.webp)\n'},
            ])
            records = fixture['records']
            site_a = records['alpha:report-a']['images'][0]['site_path']
            site_b = records['beta:report-b']['images'][0]['site_path']
            entry_a = locked_entry(records['alpha:report-a']['images'][0], data_a,
                                   license_code='CC-BY-4.0', use_id='alpha:report-a/figure-1')
            entry_b = locked_entry(records['beta:report-b']['images'][0], data_b,
                                   license_code='CC-BY-4.0', use_id='beta:report-b/figure-1')
            entries = {'alpha:report-a': {site_a: entry_a}, 'beta:report-b': {site_b: entry_b}}
            url_a = format_provider_url(PROVIDERS['assets-01'], REVISION, entry_a['sha256'])
            url_b = format_provider_url(PROVIDERS['assets-01'], REVISION, entry_b['sha256'])
            lock_path = write_lock_file(root, entries)
            site = build_site(fixture, root / 'site-locked', assets_lock=lock_document(entries))
            self.assertEqual(validate_site(root, site, assets_mode='locked', assets_lock=lock_path), [])
            site_local = build_site(fixture, root / 'site-local')
            self.assertEqual(validate_site(root, site_local), [])
            # An unapproved external URL inside the payload is rejected.
            tfd_a = site / 'fold/alpha/report-a.tfd'
            rewrite_tfd(self, tfd_a, [(url_a, 'https://cdn.example.net/objects/swapped.webp')])
            self.assertIn('https://cdn.example.net/objects/swapped.webp',
                          check_project.inspect_tfd_images(tfd_a.read_bytes()))
            errors = validate_site(root, site, assets_mode='locked', assets_lock=lock_path)
            self.assertTrue(errors)
            self.assertIn('payload image mismatch', errors[0])
            # Restoring the approved URL clears the error again.
            rewrite_tfd(self, tfd_a, [('https://cdn.example.net/objects/swapped.webp', url_a)])
            self.assertEqual(validate_site(root, site, assets_mode='locked', assets_lock=lock_path), [])
            # So is a URL that is valid for another report.
            rewrite_tfd(self, site / 'fold/beta/report-b.tfd', [(url_b, url_a)])
            errors = validate_site(root, site, assets_mode='locked', assets_lock=lock_path)
            self.assertTrue(errors)
            self.assertTrue(any('beta:report-b' in error for error in errors), errors)
            # The local build trips on the same kinds of tampering.
            rewrite_tfd(self, site_local / 'fold/alpha/report-a.tfd',
                        [(f'../../{site_a}', 'https://mirror.example.org/a.webp')])
            errors = validate_site(root, site_local)
            self.assertTrue(errors)
            self.assertIn('alpha:report-a', errors[0])

    def test_synthetic_second_provider_and_rollback_and_prune_compat(self):
        data_a = webp_bytes(160, 90, 'seagreen')
        data_b1 = webp_bytes(170, 80, 'indigo')
        data_b2 = webp_bytes(120, 120, 'saddlebrown')
        data_b3 = webp_bytes(80, 60, 'gold')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = make_fixture(root, [
                {'id': 'alpha:report-a', 'title': 'Batch one',
                 'source_pdf': 'pdfs/alpha/report-a--arxiv-v1.pdf',
                 'source_url': 'https://arxiv.org/abs/2301.00001',
                 'images': [('fig.webp', data_a)],
                 'body': '# Batch one\n\nIntro.\n\n![Figure 1](images/fig.webp)\n'},
                {'id': 'beta:report-b', 'title': 'Batch two',
                 'source_pdf': 'pdfs/beta/report-b--arxiv-v1.pdf',
                 'source_url': 'https://arxiv.org/abs/2301.00002',
                 'images': [('img1.webp', data_b1), ('img2.webp', data_b2), ('img3.webp', data_b3)],
                 'body': ('# Batch two\n\nIntro.\n\n![Figure 1](images/img1.webp)\n\n'
                          '![Figure 2](images/img2.webp)\n')},
            ])
            records = fixture['records']
            site_a = records['alpha:report-a']['images'][0]['site_path']
            site_b1 = records['beta:report-b']['images'][0]['site_path']
            site_b2 = records['beta:report-b']['images'][1]['site_path']
            site_b3 = records['beta:report-b']['images'][2]['site_path']
            entry_a = locked_entry(records['alpha:report-a']['images'][0], data_a,
                                   license_code='CC-BY-4.0', use_id='alpha:report-a/figure-1')

            def beta_entries(provider):
                return {site_b1: locked_entry(records['beta:report-b']['images'][0], data_b1,
                                              license_code='CC-BY-4.0',
                                              use_id='beta:report-b/figure-1', provider=provider),
                        site_b2: locked_entry(records['beta:report-b']['images'][1], data_b2,
                                              license_code='CC-BY-4.0',
                                              use_id='beta:report-b/figure-2', provider=provider)}

            providers_01 = {'assets-01': {'kind': 'github_raw', 'repo': 'UNLINEARITY/AI-Frontier-Assets'}}
            providers_02 = dict(providers_01,
                                assets_02={'kind': 'github_raw', 'repo': 'UNLINEARITY/AI-Frontier-Assets-02'})
            lock_path_1 = write_lock_file(root, {'alpha:report-a': {site_a: entry_a}})
            lock_path_2 = write_lock_file(
                root,
                {'alpha:report-a': {site_a: entry_a}, 'beta:report-b': beta_entries('assets_02')},
                providers_02, name='lock-batch-2.json')
            lock_1, lock_2 = json.loads(lock_path_1.read_text()), json.loads(lock_path_2.read_text())
            url_b1 = format_provider_url(providers_02['assets_02'], REVISION, lock_2['entries']['beta:report-b'][site_b1]['sha256'])

            # Batch 1: only report A is locked.
            site_1 = build_site(fixture, root / 'site-1', assets_lock=lock_1)
            self.assertEqual(validate_site(root, site_1, assets_mode='locked', assets_lock=lock_path_1), [])
            tfd_a_before = (site_1 / 'fold/alpha/report-a.tfd').read_bytes()
            tfd_b_batch1 = tfd_text(site_1, 'beta:report-b')
            self.assertNotIn(RAW_BASE, tfd_b_batch1, 'report B is not locked in batch 1')
            self.assertIn(f'../../{site_b1}', tfd_b_batch1)
            # Adding the second provider/batch locks report B via assets-02 and
            # must leave report A's emitted payload byte-identical.
            site_2 = build_site(fixture, root / 'site-2', assets_lock=lock_2)
            self.assertEqual((site_2 / 'fold/alpha/report-a.tfd').read_bytes(), tfd_a_before)
            tfd_b = tfd_text(site_2, 'beta:report-b')
            self.assertIn('UNLINEARITY/AI-Frontier-Assets-02', tfd_b)
            self.assertIn(url_b1, tfd_b)
            self.assertFalse((site_2 / site_b1).exists())
            self.assertTrue((site_2 / site_b3).is_file(), 'unlocked unreferenced image still ships')
            self.assertEqual(validate_site(root, site_2, assets_mode='locked', assets_lock=lock_path_2), [])
            # Rollback: no lock at all restores local URLs and local copies.
            site_3 = build_site(fixture, root / 'site-3')
            for report_id in ('alpha:report-a', 'beta:report-b'):
                self.assertNotIn(RAW_BASE, tfd_text(site_3, report_id))
            for site_path, data in ((site_a, data_a), (site_b1, data_b1), (site_b2, data_b2), (site_b3, data_b3)):
                self.assertEqual((site_3 / site_path).read_bytes(), data)
            self.assertEqual(validate_site(root, site_3), [])
            # Pruning skips the unreferenced registered image ...
            site_4 = build_site(fixture, root / 'site-4', prune_unreferenced=True)
            self.assertFalse((site_4 / site_b3).exists())
            self.assertEqual(validate_site(root, site_4, prune_unreferenced=True), [])
            compat_path = root / 'compat.json'
            compat_path.write_text(json.dumps([site_b3]), encoding='utf-8')
            errors = validate_site(root, site_4, prune_unreferenced=True, compat_paths=compat_path)
            self.assertTrue(errors)
            self.assertIn(site_b3, errors[0])
            # ... unless it is an explicit compatibility path, which must then
            # be published byte-identically.
            site_5 = build_site(fixture, root / 'site-5', prune_unreferenced=True,
                                compat_paths=[site_b3])
            self.assertEqual((site_5 / site_b3).read_bytes(), data_b3)
            self.assertEqual(validate_site(root, site_5, prune_unreferenced=True, compat_paths=compat_path), [])

    def test_duplicate_identical_image_rows_resolve_while_conflicting_rows_fail(self):
        data = webp_bytes(110, 70, 'teal')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = make_fixture(root, [
                {'id': 'alpha:dup-report', 'title': 'Duplicate row report',
                 'source_pdf': 'pdfs/alpha/dup-report--arxiv-v1.pdf',
                 'source_url': 'https://arxiv.org/abs/2403.00001',
                 'images': [('same.webp', data)],
                 'body': '# Dup\n\n![Fig](images/same.webp)\n'},
            ])
            rec = fixture['records']['alpha:dup-report']
            first = dict(rec['images'][0])
            rec['images'].append(dict(first, source_path='alt/same.jpg'))
            entry = locked_entry(first, data, license_code='CC-BY-4.0', use_id='alpha:dup-report/figure-1')
            lock = lock_document({'alpha:dup-report': {first['site_path']: entry}})
            resolved = resolve_report_urls(root, rec, lock)
            self.assertEqual(
                resolved[first['site_path']],
                format_provider_url(PROVIDERS['assets-01'], REVISION, entry['sha256']),
            )
            # Conflicting metadata under the same site_path must still fail as ambiguous.
            rec['images'][1]['source_sha256'] = sha_hex(b'conflict')
            with self.assertRaisesRegex(ValueError, 'ambiguous'):
                resolve_report_urls(root, rec, lock)

    def test_clean_clone_validation_locked_build_and_assets_cli_recovery(self):
        webp_ref = webp_bytes(180, 100, 'teal')
        webp_orphan = webp_bytes(90, 60, 'gold')
        png_summary = png_bytes(400, 200, 'crimson')
        prev_summary = webp_bytes(400, 200, 'crimson')
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            root = tmp / 'repo'
            asset_repo = tmp / 'assets-repo'
            fixture = make_fixture(root, [
                {'id': 'alpha:full', 'title': 'Full Report',
                 'source_pdf': 'pdfs/alpha/full--arxiv-v1.pdf',
                 'source_url': 'https://arxiv.org/abs/2501.00001',
                 'images': [('used.webp', webp_ref), ('orphan.webp', webp_orphan)],
                 'body': '# Full Report\n\nIntro.\n\n![Fig](images/used.webp)\n'},
            ])
            # Add a summary-only report (no TextFold entry) with a curated figure PNG.
            fig_rel = 'figures/beta/sum/figure-01.png'
            fig_file = root / fig_rel
            fig_file.parent.mkdir(parents=True, exist_ok=True)
            fig_file.write_bytes(png_summary)
            fig_sha = hashlib.sha256(png_summary).hexdigest()
            sum_pdf_sha = sha_hex(b'pdf:beta:sum')

            # Commit blobs into local git asset repo and capture exact revision.
            (asset_repo / canonical_object_key(sha_hex(webp_ref), 'webp')).parent.mkdir(parents=True, exist_ok=True)
            (asset_repo / canonical_object_key(sha_hex(webp_ref), 'webp')).write_bytes(webp_ref)
            (asset_repo / canonical_object_key(fig_sha, 'png')).parent.mkdir(parents=True, exist_ok=True)
            (asset_repo / canonical_object_key(fig_sha, 'png')).write_bytes(png_summary)
            (asset_repo / canonical_object_key(hashlib.sha256(prev_summary).hexdigest(), 'webp')).parent.mkdir(parents=True, exist_ok=True)
            (asset_repo / canonical_object_key(hashlib.sha256(prev_summary).hexdigest(), 'webp')).write_bytes(prev_summary)
            subprocess.run(['git', 'init', str(asset_repo)], check=True, capture_output=True)
            subprocess.run(['git', '-C', str(asset_repo), 'config', 'user.email', 'test@example.org'], check=True)
            subprocess.run(['git', '-C', str(asset_repo), 'config', 'user.name', 'Test'], check=True)
            subprocess.run(['git', '-C', str(asset_repo), 'add', 'objects'], check=True)
            subprocess.run(['git', '-C', str(asset_repo), 'commit', '-m', 'add objects'], check=True, capture_output=True)
            rev = subprocess.check_output(['git', '-C', str(asset_repo), 'rev-parse', 'HEAD'], text=True).strip()

            pinned_fig_url = format_provider_url(PROVIDERS['assets-01'], rev, fig_sha, ext='png')
            pinned_prev_url = format_provider_url(PROVIDERS['assets-01'], rev, hashlib.sha256(prev_summary).hexdigest(), ext='webp')

            # Update catalog, sources, abstracts, figures to include beta:sum embedding pinned URL.
            with (root / 'catalog.csv').open('a', newline='', encoding='utf-8') as stream:
                csv.DictWriter(stream, fieldnames=list(fixture['catalog'][0])).writerow({
                    'status': 'archived', 'local_path': 'pdfs/beta/sum.pdf', 'sha256': sum_pdf_sha,
                    'pages': '1', 'version': 'v1', 'published_date': '2025-02-01',
                })
            sources = json.loads((root / 'sources.json').read_text())
            sources.append({'vendor': 'beta', 'slug': 'sum', 'document_type': 'technical-reports', 'source_url': 'https://example.org/sum'})
            (root / 'sources.json').write_text(json.dumps(sources), encoding='utf-8')
            ab_idx = json.loads((root / 'abstracts/index.json').read_text())
            ab_idx['reports'].append({
                'id': 'beta:sum', 'source_pdf': 'pdfs/beta/sum.pdf', 'source_sha256': sum_pdf_sha,
                'pages': [1], 'text': 'Summary passage.', 'text_sha256': sha_hex(b'Summary passage.'),
                'status': 'cross_checked', 'markdown_path': 'abstracts/beta/sum.md',
            })
            (root / 'abstracts/index.json').write_text(json.dumps(ab_idx), encoding='utf-8')
            (root / 'abstracts/beta').mkdir(parents=True, exist_ok=True)
            (root / 'abstracts/beta/sum.md').write_text(
                f'# Summary\n\nSummary passage.\n\n![Figure 1]({pinned_fig_url})\n\nOverview caption\n', encoding='utf-8'
            )
            fig_idx = json.loads((root / 'figures/index.json').read_text())
            fig_entry = {
                'page': 1, 'figure_number': 1, 'role': 'architecture', 'caption': 'Overview caption',
                'bbox': [0, 0, 100, 100], 'png_path': fig_rel, 'png_sha256': fig_sha, 'png_size': [400, 200],
            }
            fig_idx['reports'].append({'id': 'beta:sum', 'source_sha256': sum_pdf_sha, 'figures': [fig_entry]})
            (root / 'figures/index.json').write_text(json.dumps(fig_idx), encoding='utf-8')
            sels = json.loads((root / 'figures/selections.json').read_text())
            sels.append({'id': 'beta:sum', 'source_sha256': sum_pdf_sha, 'figures': [{
                'page': 1, 'figure_number': 1, 'role': 'architecture', 'caption': 'Overview caption',
                'bbox': [0, 0, 100, 100], 'visual_review': True,
            }]})
            (root / 'figures/selections.json').write_text(json.dumps(sels), encoding='utf-8')

            rec_full = fixture['records']['alpha:full']
            rc_lock_doc = lock_document({
                'alpha:full': {rec_full['images'][0]['site_path']: locked_entry(
                    rec_full['images'][0], webp_ref, license_code='CC-BY-4.0', use_id='alpha:full/1', revision=rev
                )},
            })
            rc_lock_path = write_lock_file(root, rc_lock_doc['entries'])
            fig_lock_doc = {
                'schema_version': 1,
                'providers': PROVIDERS,
                'entries': {'beta:sum': {fig_rel: {
                    'provider': 'assets-01', 'revision': rev, 'sha256': fig_sha,
                    'bytes': len(png_summary), 'width': 400, 'height': 200,
                    'media_type': 'image/png', 'license': 'unrecorded', 'use_id': 'beta:sum:fig/figure-01.png',
                    'preview': {
                        'provider': 'assets-01', 'revision': rev,
                        'sha256': hashlib.sha256(prev_summary).hexdigest(),
                        'bytes': len(prev_summary), 'width': 400, 'height': 200, 'media_type': 'image/webp',
                    },
                }}},
            }
            fig_lock_path = root / 'figures/assets-lock.json'
            fig_lock_path.write_text(json.dumps(fig_lock_doc), encoding='utf-8')

            # Remove all local WebPs (including orphan) and figure PNGs to simulate a clean clone.
            (root / rec_full['images'][0]['path']).unlink()
            (root / rec_full['images'][1]['path']).unlink()
            fig_file.unlink()

            st = assets_cli.status(root, readers_lock_path=rc_lock_path, figures_lock_path=fig_lock_path)
            self.assertEqual(st['readers']['locked_missing'], 1)
            self.assertEqual(st['figures']['locked_missing'], 1)
            ver = assets_cli.verify(root, repo_path=asset_repo, readers_lock_path=rc_lock_path, figures_lock_path=fig_lock_path)
            self.assertEqual(ver['readers_resolved'], 1)
            self.assertEqual(ver['figures_resolved'], 1)
            self.assertEqual(ver['repo_objects_verified'], 3)

            self.assertEqual(validate_site(root, None), [])

            site = root / '_site'
            summaries = {
                **fixture['summaries'],
                'pdfs/beta/sum.pdf': {
                    'id': 'beta:sum', 'vendor': 'beta', 'title': 'Summary',
                    'source_pdf': 'pdfs/beta/sum.pdf', 'source_sha256': sum_pdf_sha,
                    'source_url': 'https://example.org/sum', 'markdown_path': 'abstracts/beta/sum.md',
                },
            }
            catalog = [*fixture['catalog'], {'status': 'archived', 'local_path': 'pdfs/beta/sum.pdf',
                                             'sha256': sum_pdf_sha, 'pages': '1', 'version': 'v1', 'published_date': '2025-02-01'}]
            build_readers(
                root, site, summaries, {'beta:sum': {'id': 'beta:sum', 'source_sha256': sum_pdf_sha, 'figures': [fig_entry]}},
                catalog, assets_lock=rc_lock_doc, prune_unreferenced=True, figures_lock=fig_lock_doc,
            )
            for name in ('index.html', 'reports.html', 'models.html', 'cn/index.html', 'cn/reports.html', 'cn/models.html'):
                p = site / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('<!doctype html><meta charset="utf-8"><title>fixture</title>', encoding='utf-8')
            for name in ('favicon.ico', 'favicon.svg', 'apple-touch-icon.png', 'theme-init.js', 'navigation-init.js', 'style.css', 'shared.js', 'reader.js'):
                (site / name).touch()
            self.assertEqual(validate_site(root, site, assets_mode='locked', assets_lock=rc_lock_path, prune_unreferenced=True), [])
            sum_html = (site / 'abstracts/beta/sum.html').read_text(encoding='utf-8')
            self.assertIn(pinned_prev_url, sum_html)
            self.assertIn(pinned_fig_url, sum_html)
            self.assertFalse(list((site / 'assets').rglob('*.webp')) if (site / 'assets/figures').exists() else False)

            # Restore from local git asset repo and verify byte-for-byte identity.
            restored = assets_cli.restore(root, from_repo=asset_repo, readers_lock_path=rc_lock_path, figures_lock_path=fig_lock_path)
            self.assertEqual(restored['restored_readers'], 1)
            self.assertEqual(restored['restored_figures'], 1)
            self.assertEqual((root / rec_full['images'][0]['path']).read_bytes(), webp_ref)
            self.assertEqual(fig_file.read_bytes(), png_summary)

            # Tampered local PNG still fails even with valid figures lock.
            fig_file.write_bytes(b'tampered')
            self.assertTrue(validate_site(root, site, assets_mode='locked', assets_lock=rc_lock_path, prune_unreferenced=True))


if __name__ == '__main__':
    unittest.main()
