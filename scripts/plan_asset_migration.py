#!/usr/bin/env python3
"""Deterministic offline planner for AI Frontier reader-image migration (Gate 2).

Joins reader-content/index.json, catalog.csv, arxiv-sources.json, and optional
license inventory records; excludes unreferenced orphan images without deleting
local files; validates every local WebP file and SHA-256 digest; emits Manifest
v2 (preserving v1 pilot entries via a compatibility adapter), candidate
assets-lock JSON, diagnostic reports, and an optional publishable staging tree.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / '.agents/skills/af-validate/scripts'))

from asset_lock import (  # noqa: E402
    ALLOWED_REPOS,
    DEFAULT_FIGURES_LOCK_PATH,
    DEFAULT_LOCK_PATH,
    canonical_object_key,
    load_compat_paths,
    load_figures_lock,
    load_lock,
)
from textfold_sources import load_document, load_textfold_index  # noqa: E402

DEFAULT_INVENTORY_PATH = Path('docs/license-inventory-2026-12-14.json')
DEFAULT_MANIFEST_PATH = Path('temp/AI-Frontier-Assets/manifest.json')
DEFAULT_OUTPUT_DIR = Path('temp/asset-plan')
RIGHTS_EMAIL = 'unlinearity@gmail.com'
TAKEDOWN_URL = 'https://github.com/UNLINEARITY/AI-Frontier/issues/new?title=Rights+or+Takedown+Request'

SHARD_ORDER = (
    ('assets-01', 'UNLINEARITY/AI-Frontier-Assets'),
    ('assets-02', 'UNLINEARITY/AI-Frontier-Assets-02'),
)

LICENSE_CATALOG = {
    'by/4.0': ('CC-BY-4.0', 'https://creativecommons.org/licenses/by/4.0/'),
    'cc-by-4.0': ('CC-BY-4.0', 'https://creativecommons.org/licenses/by/4.0/'),
    'by-sa/4.0': ('CC-BY-SA-4.0', 'https://creativecommons.org/licenses/by-sa/4.0/'),
    'cc-by-sa-4.0': ('CC-BY-SA-4.0', 'https://creativecommons.org/licenses/by-sa/4.0/'),
    'by-nc-sa/4.0': ('CC-BY-NC-SA-4.0', 'https://creativecommons.org/licenses/by-nc-sa/4.0/'),
    'cc-by-nc-sa-4.0': ('CC-BY-NC-SA-4.0', 'https://creativecommons.org/licenses/by-nc-sa/4.0/'),
    'by-nc-nd/4.0': ('CC-BY-NC-ND-4.0', 'https://creativecommons.org/licenses/by-nc-nd/4.0/'),
    'cc-by-nc-nd-4.0': ('CC-BY-NC-ND-4.0', 'https://creativecommons.org/licenses/by-nc-nd/4.0/'),
    'nonexclusive-distrib/1.0': (
        'arXiv-nonexclusive-distrib-1.0',
        'https://arxiv.org/licenses/nonexclusive-distrib/1.0/',
    ),
    'arxiv-nonexclusive-distrib-1.0': (
        'arXiv-nonexclusive-distrib-1.0',
        'https://arxiv.org/licenses/nonexclusive-distrib/1.0/',
    ),
    'publicdomain/zero/1.0': ('CC0-1.0', 'https://creativecommons.org/publicdomain/zero/1.0/'),
    'cc0-1.0': ('CC0-1.0', 'https://creativecommons.org/publicdomain/zero/1.0/'),
    'unrecorded': ('unrecorded', ''),
}

_TRIAGE_PATTERNS = {
    'adapted': re.compile(r'\badapted\s+from\b', re.IGNORECASE),
    'reprinted': re.compile(r'\b(reprinted|reproduced)\s+(from|with\s+permission)\b', re.IGNORECASE),
    'taken_from': re.compile(r'\btaken\s+from\b', re.IGNORECASE),
    'courtesy_of': re.compile(r'\bcourtesy\s+of\b', re.IGNORECASE),
    'copyright_mark': re.compile(r'(©|\bcopyright\b|\ball\s+rights\s+reserved\b)', re.IGNORECASE),
}

_TEXTFOLD_REF_RE = re.compile(r'assets/textfold-images/[^\s"\'\)\]>]+')
_LOCAL_DIR_LEAK_RE = re.compile(r'(?:^|[^a-z0-9_-])(reader-content|ocr|pdfs)/', re.IGNORECASE)
_ABS_LOCAL_LEAK_RE = re.compile(r'(/Users/|file://|[A-Za-z]:\\\\)')
_FORBIDDEN_STAGE_SUFFIXES = frozenset({'.pdf', '.html', '.htm', '.tar', '.gz', '.zip', '.py'})


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def load_manifest(path: Path | None) -> dict:
    """Load an existing v1 or v2 asset manifest through a compatibility adapter.

    Returns a normalized v2-shaped structure containing fixtures, papers,
    objects, uses, and a legacy v1 lookup index by (report_id, source_sha256)
    and (report_id, sha256).
    """
    empty = {
        'schema_version': 2,
        'fixtures': {},
        'papers': {},
        'objects': {},
        'uses': {},
        'v1_by_report_source': {},
        'v1_by_report_sha': {},
        'by_report_site': {},
    }
    if path is None or not Path(path).is_file():
        return empty
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    version = raw.get('schema_version')
    if version == 2:
        fixtures = dict(raw.get('fixtures', {}))
        papers = dict(raw.get('papers', {}))
        objects = dict(raw.get('objects', {}))
        uses = dict(raw.get('uses', {}))
        by_src, by_sha, by_site = {}, {}, {}
        for use_id, use in uses.items():
            rec = dict(use, use_id=use_id)
            paper = papers.get(use.get('paper', ''), {})
            if 'authors' in paper:
                rec['authors'] = list(paper['authors'])
            if 'title' in paper:
                rec['title'] = paper['title']
            if use.get('site_path'):
                by_site[(use['report_id'], use['site_path'])] = rec
            else:
                if use.get('source_sha256'):
                    by_src[(use['report_id'], use['source_sha256'])] = rec
                by_sha[(use['report_id'], use['sha256'])] = rec
        return {
            'schema_version': 2,
            'fixtures': fixtures,
            'papers': papers,
            'objects': objects,
            'uses': uses,
            'v1_by_report_source': by_src,
            'v1_by_report_sha': by_sha,
            'by_report_site': by_site,
        }
    if version != 1:
        raise ValueError(f'Unsupported manifest schema_version: {version!r}')

    fixtures = {}
    objects = {}
    uses = {}
    papers = {}
    by_src = {}
    by_sha = {}
    for key, entry in sorted((raw.get('assets') or {}).items()):
        sha = entry['sha256']
        objects.setdefault(sha, {
            'path': entry['path'],
            'sha256': sha,
            'bytes': int(entry['bytes']),
            'media_type': entry.get('media_type', 'image/webp'),
            'width': int(entry['width']),
            'height': int(entry['height']),
            'provider': 'assets-01',
        })
        if '/' not in key or ':' not in key.split('/', 1)[0]:
            fixtures[key] = dict(entry)
            continue
        report_id = key.split('/', 1)[0]
        rec = dict(entry, use_id=key, report_id=report_id, copyright_review_status='approved')
        uses[key] = {
            'paper': report_id,
            'report_id': report_id,
            'site_path': '',
            'sha256': sha,
            'source_sha256': entry.get('source_sha256', ''),
            'figure': str(entry.get('figure', '')),
            'source_page': str(entry.get('source_page', '')),
            'changes': str(entry.get('changes', '')),
            'effective_license': str(entry.get('license', 'unrecorded')),
            'license_url': str(entry.get('license_url', '')),
            'copyright_review_status': 'approved',
            'provider': 'assets-01',
        }
        if entry.get('source_sha256'):
            by_src[(report_id, entry['source_sha256'])] = rec
        by_sha[(report_id, sha)] = rec
    return {
        'schema_version': 2,
        'fixtures': fixtures,
        'papers': papers,
        'objects': objects,
        'uses': uses,
        'v1_by_report_source': by_src,
        'v1_by_report_sha': by_sha,
        'by_report_site': {},
    }


def normalize_license(raw_code: str | None, fallback_url: str = '') -> tuple[str, str]:
    """Map raw repository license tokens onto factual SPDX/arXiv identifiers."""
    code = (raw_code or '').strip()
    if ':' in code:
        prefix, rest = code.split(':', 1)
        if prefix in {'arxiv', 'publisher'}:
            code = rest.strip()
    key = code.lower()
    if not key:
        return 'unrecorded', ''
    if key in LICENSE_CATALOG:
        return LICENSE_CATALOG[key]
    return code, fallback_url


def collect_external_consumers(root: Path) -> set[str]:
    """Scan non-reader directories for any static references to textfold-images."""
    referenced: set[str] = set()
    for base_name in ('abstracts', 'figures', 'site'):
        base = root / base_name
        if not base.is_dir():
            continue
        for path in base.rglob('*'):
            if not path.is_file() or path.suffix.lower() not in {'.html', '.js', '.css', '.md', '.json'}:
                continue
            text = path.read_text(encoding='utf-8', errors='ignore')
            referenced.update(_TEXTFOLD_REF_RE.findall(text))
    return referenced


def _scan_caption_triage(document: dict) -> list[dict]:
    """Non-blocking informational scan of figure/table blocks for attribution markers."""
    flags = []
    units = document.get('units') or {}
    blocks = document.get('blocks') or []
    items = (
        [(block_id, blocks[block_id]) for block_id in sorted(blocks)]
        if isinstance(blocks, dict)
        else [(block.get('id') or f'block-{idx}', block) for idx, block in enumerate(blocks) if isinstance(block, dict)]
    )
    for block_id, block in items:
        if not isinstance(block, dict):
            continue
        parts = [str(block.get(field) or '') for field in ('caption', 'html', 'text', 'title')]
        cap_id = block.get('cap')
        if cap_id and isinstance(units, dict) and isinstance(units.get(cap_id), dict):
            cap_unit = units[cap_id]
            tokens = cap_unit.get('toks') or cap_unit.get('tokens') or []
            if isinstance(tokens, list):
                parts.append(' '.join(str(t) for t in tokens))
            parts.append(str(cap_unit.get('text') or cap_unit.get('raw') or ''))
        text = ' '.join(p for p in parts if p)
        if not text:
            continue
        matched = [name for name, pattern in sorted(_TRIAGE_PATTERNS.items()) if pattern.search(text)]
        if matched:
            flags.append({'block': block_id, 'flags': matched})
    return flags


def validate_manifest_v2(manifest: dict) -> None:
    """Validate Manifest v2 schema, referential integrity, and public-only metadata."""
    if manifest.get('schema_version') != 2:
        raise ValueError(f"Expected manifest schema_version 2, got {manifest.get('schema_version')!r}")
    for section in ('fixtures', 'papers', 'objects', 'uses'):
        if not isinstance(manifest.get(section), dict):
            raise ValueError(f'Manifest section {section!r} must be an object')

    papers = manifest['papers']
    objects = manifest['objects']
    uses = manifest['uses']

    for sha, obj in objects.items():
        if re.fullmatch(r'[0-9a-f]{64}', sha) is None or obj.get('sha256') != sha:
            raise ValueError(f'Invalid object digest key: {sha!r}')
        media_type = obj.get('media_type')
        if media_type == 'image/webp':
            ext = 'webp'
        elif media_type == 'image/png':
            ext = 'png'
        else:
            raise ValueError(f'Unexpected object media_type for {sha}: {media_type!r}')
        expected_path = canonical_object_key(sha, ext=ext)
        if obj.get('path') != expected_path:
            raise ValueError(f'Non-canonical object path for {sha}: {obj.get("path")!r}')
        if int(obj.get('bytes', 0)) <= 0 or int(obj.get('width', 0)) <= 0 or int(obj.get('height', 0)) <= 0:
            raise ValueError(f'Non-positive object size/dimensions for {sha}')
        if obj.get('provider') not in {name for name, _ in SHARD_ORDER}:
            raise ValueError(f'Unknown shard provider on object {sha}: {obj.get("provider")!r}')

    seen_report_paths: set[tuple[str, str]] = set()
    for use_id, use in uses.items():
        paper_id = use.get('paper')
        sha = use.get('sha256')
        if paper_id not in papers:
            raise ValueError(f'Dangling paper reference in use {use_id}: {paper_id!r}')
        if sha not in objects:
            raise ValueError(f'Dangling object reference in use {use_id}: {sha!r}')
        if use.get('provider') != objects[sha].get('provider'):
            raise ValueError(f'Provider mismatch between use {use_id} and object {sha}')
        key = (use.get('report_id', ''), use.get('site_path', ''))
        if not key[0] or not key[1]:
            raise ValueError(f'Missing report_id or site_path in use {use_id}')
        if key in seen_report_paths:
            raise ValueError(f'Duplicate (report_id, site_path) in manifest uses: {key}')
        seen_report_paths.add(key)

    def _check_strings(value) -> None:
        if isinstance(value, str):
            if _ABS_LOCAL_LEAK_RE.search(value):
                raise ValueError(f'Forbidden local path leak in public manifest: {value!r}')
            if not value.startswith(('https://', 'http://', 'assets/textfold-images/')):
                match = _LOCAL_DIR_LEAK_RE.search(value)
                if match:
                    raise ValueError(f'Forbidden local path leak {match.group(1)!r} inside public manifest')
        elif isinstance(value, list):
            for item in value:
                _check_strings(item)
        elif isinstance(value, dict):
            for k, v in value.items():
                _check_strings(k)
                _check_strings(v)

    _check_strings(manifest)


def _verify_local_png(file_path: Path, expected_sha: str, expected_size: list[int] | None = None) -> tuple[bytes, int, int]:
    data = file_path.read_bytes()
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f'SHA-256 mismatch: {actual_sha} != {expected_sha}')
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.format != 'PNG':
            raise ValueError(f'Expected PNG, got {image.format}')
        width, height = image.size
    if expected_size and [width, height] != list(expected_size):
        raise ValueError(f'Dimension mismatch: {(width, height)} != {tuple(expected_size)}')
    return data, width, height


def _generate_figure_preview_webp(png_path: Path) -> tuple[bytes, str, int, int]:
    buf = io.BytesIO()
    with Image.open(png_path) as image:
        image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        size = image.size
        image.save(buf, 'WEBP', quality=92, method=6)
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest(), size[0], size[1]


def _verify_local_webp(file_path: Path, expected_sha: str, expected_w: int, expected_h: int) -> bytes:
    data = file_path.read_bytes()
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f'SHA-256 mismatch: {actual_sha} != {expected_sha}')
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.format != 'WEBP':
            raise ValueError(f'Expected WEBP, got {image.format}')
        if image.size != (expected_w, expected_h):
            raise ValueError(f'Dimension mismatch: {image.size} != {(expected_w, expected_h)}')
    return data


def _load_arxiv_index(root: Path) -> dict[str, dict]:
    path = root / 'arxiv-sources.json'
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding='utf-8'))
    by_key = {}
    for entry in raw.get('sources', []):
        if entry.get('id'):
            by_key[entry['id']] = entry
        if entry.get('catalog_sha256'):
            by_key[('sha256', entry['catalog_sha256'])] = entry
        if entry.get('catalog_pdf'):
            by_key[('pdf', entry['catalog_pdf'])] = entry
    return by_key


def _load_inventory_index(path: Path | None) -> dict[str, dict]:
    if path is None or not Path(path).is_file():
        return {}
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    return {
        doc['id']: doc
        for doc in (raw.get('reader_content') or {}).get('documents', [])
        if doc.get('id')
    }


def _make_paper_id(report_id: str, version: str) -> str:
    return f'{report_id}@{version}' if version else report_id


def _make_use_id(paper_id: str, site_path: str) -> str:
    return f'{paper_id}:{Path(site_path).name}'


def _render_assets_readme(manifest: dict, scope: str, provider_id: str) -> str:
    repo = dict(SHARD_ORDER)[provider_id]
    uses = [u for u in manifest['uses'].values() if u['provider'] == provider_id]
    objs = [o for o in manifest['objects'].values() if o['provider'] == provider_id]
    webp_cnt = sum(1 for o in objs if o.get('media_type') == 'image/webp')
    png_cnt = sum(1 for o in objs if o.get('media_type') == 'image/png')
    lic_counts = Counter(u['effective_license'] for u in uses)
    paper_ids = {u['paper'] for u in uses}
    total_bytes = sum(o['bytes'] for o in objs)
    lines = [
        f'# {repo.split("/", 1)[1]}',
        '',
        'Content-addressed figure store and provenance manifest for AI Frontier readers and abstracts.',
        '',
        '## Scope & Rights Notice',
        '',
        '- Original papers, figures, trademarks, and copyrights remain with their respective authors and rights holders.',
        '- This repository stores immutable content-addressed WebP and PNG renders extracted from official research reports alongside per-use source links and recorded license metadata (`manifest.json`, schema v2).',
        f'- Migration scope: `{scope}` · shard `{provider_id}` ({len(objs)} objects: {webp_cnt} WebP, {png_cnt} PNG; {len(uses)} figure uses across {len(paper_ids)} papers; {total_bytes / (1024 * 1024):.2f} MiB).',
        '- No repository PDFs, raw OCR Markdown, HTML captures, or local notes are stored here.',
        '',
        '### Recorded License Summary (Uses in This Shard)',
        '',
    ]
    for lic, count in sorted(lic_counts.items()):
        lines.append(f'- `{lic}`: {count}')
    lines.extend([
        '',
        '## Takedown & Attribution Requests',
        '',
        f'If you are a rights holder and want an asset corrected or removed, email [{RIGHTS_EMAIL}](mailto:{RIGHTS_EMAIL}) or open a [GitHub Issue]({TAKEDOWN_URL}).',
        '',
    ])
    return '\n'.join(lines)


def _assert_stage_clean(stage_dir: Path) -> None:
    if not stage_dir.exists():
        return
    for item in stage_dir.rglob('*'):
        if not item.is_file():
            continue
        rel = item.relative_to(stage_dir).as_posix()
        if rel.startswith('.git/'):
            continue
        if item.suffix.lower() in _FORBIDDEN_STAGE_SUFFIXES:
            raise ValueError(f'Forbidden file extension staged: {rel}')
        if rel in {'manifest.json', 'README.md'}:
            continue
        if rel.startswith('objects/sha256/') and item.suffix.lower() in {'.webp', '.png'}:
            continue
        raise ValueError(f'Unexpected staged file outside allowlist: {rel}')


def plan_migration(
    root: Path,
    *,
    scope: str = 'all-active',
    existing_manifest_path: Path | None = None,
    existing_lock_path: Path | None = None,
    inventory_path: Path | None = None,
    output_dir: Path | None = None,
    stage_dir: Path | None = None,
    max_shard_mib: float = 800.0,
    pending_revision: str = '0' * 40,
    compat_paths_file: Path | None = None,
    include_figures: bool = False,
    existing_figures_lock_path: Path | None = None,
) -> dict:
    root = root.resolve()
    if re.fullmatch(r'[0-9a-f]{40}', pending_revision) is None:
        raise ValueError(f'pending_revision must be 40 lowercase hex chars: {pending_revision!r}')
    max_shard_bytes = int(max_shard_mib * 1024 * 1024)
    if max_shard_bytes <= 0:
        raise ValueError('--max-shard-mib must be positive')

    compat_set = load_compat_paths(compat_paths_file)
    prior_manifest = load_manifest(existing_manifest_path)
    prior_lock = None
    if existing_lock_path is not None and Path(existing_lock_path).is_file():
        prior_lock = load_lock(existing_lock_path)
    prior_figures_lock = None
    if existing_figures_lock_path is not None and Path(existing_figures_lock_path).is_file():
        prior_figures_lock = load_figures_lock(existing_figures_lock_path)

    with (root / 'catalog.csv').open(encoding='utf-8', newline='') as handle:
        catalog = list(csv.DictReader(handle))
    records = load_textfold_index(
        root, catalog,
        assets_lock=prior_lock,
        allow_missing_unreferenced=bool(prior_lock is not None),
    )
    arxiv_index = _load_arxiv_index(root)
    inv_index = _load_inventory_index(inventory_path)
    external_consumers = collect_external_consumers(root)

    locked_object_provider: dict[str, str] = {}
    locked_entry_lookup: dict[tuple[str, str], dict] = {}
    if prior_lock is not None:
        for report_id, r_entries in prior_lock.get('entries', {}).items():
            for site_path, entry in r_entries.items():
                locked_entry_lookup[(report_id, site_path)] = entry
                locked_object_provider.setdefault(entry['sha256'], entry['provider'])
    locked_figure_lookup: dict[tuple[str, str], dict] = {}
    if prior_figures_lock is not None:
        for report_id, r_entries in prior_figures_lock.get('entries', {}).items():
            for png_path, entry in r_entries.items():
                locked_figure_lookup[(report_id, png_path)] = entry
                locked_object_provider.setdefault(entry['sha256'], entry['provider'])
                if entry.get('preview'):
                    locked_object_provider.setdefault(entry['preview']['sha256'], entry['preview']['provider'])
    for fix in prior_manifest['fixtures'].values():
        locked_object_provider.setdefault(fix['sha256'], 'assets-01')

    papers: dict[str, dict] = {}
    raw_objects: dict[str, dict] = {}
    local_sources: dict[str, Path | bytes] = {}
    candidate_uses: list[dict] = []
    unreferenced: list[dict] = []
    unresolved: list[dict] = []
    excluded_scope: list[dict] = []
    triage_notes: list[dict] = []

    # Preserve fixtures (like pilot/brand-mark) into raw_objects so their bytes
    # count accurately toward shard capacity and stay copyable into stage.
    fixtures = dict(prior_manifest['fixtures'])
    for fix_id, fix in sorted(fixtures.items()):
        sha = fix['sha256']
        raw_objects[sha] = {
            'path': canonical_object_key(sha),
            'sha256': sha,
            'bytes': int(fix['bytes']),
            'media_type': fix.get('media_type', 'image/webp'),
            'width': int(fix['width']),
            'height': int(fix['height']),
            'pinned_provider': 'assets-01',
        }
        if existing_manifest_path is not None:
            fix_src = Path(existing_manifest_path).parent / fix['path']
            if fix_src.is_file():
                local_sources[sha] = fix_src

    for report_id in sorted(records):
        record = records[report_id]
        document = load_document(root, record)
        active_paths = set(document.get('local_images') or document.get('images') or ())
        triage = _scan_caption_triage(document)
        if triage:
            triage_notes.append({'report_id': report_id, 'flags': triage})

        arxiv_item = (
            arxiv_index.get(report_id)
            or arxiv_index.get(('sha256', record.get('source_sha256', '')))
            or arxiv_index.get(('pdf', record.get('source_pdf', '')))
        )
        inv_item = inv_index.get(report_id) or {}
        raw_lic = (arxiv_item or {}).get('license') or inv_item.get('recorded_license') or ''
        lic_code, lic_url = normalize_license(raw_lic, (arxiv_item or {}).get('license_url', ''))

        version = str(record.get('version') or '')
        paper_id = _make_paper_id(report_id, version)
        authors = list((record.get('doc_meta') or {}).get('authors') or [])
        source_url = str(
            (arxiv_item or {}).get('abs_url')
            or record.get('source_url')
            or ''
        )

        # Track registered rows per site_path within this report so duplicate
        # rows from identical LaTeX source hashes agree cleanly instead of colliding.
        seen_report_site_paths: dict[str, tuple[str, str, int, int]] = {}
        paper_used = False
        for asset in record.get('images', []):
            site_path = asset['site_path']
            row_identity = (
                asset['sha256'],
                asset.get('source_sha256', ''),
                int(asset['width']),
                int(asset['height']),
            )
            if site_path in seen_report_site_paths:
                if seen_report_site_paths[site_path] != row_identity:
                    raise ValueError(f'Conflicting duplicate asset rows for {report_id}: {site_path}')
                continue
            seen_report_site_paths[site_path] = row_identity

            prior_v1 = (
                prior_manifest['by_report_site'].get((report_id, site_path))
                or prior_manifest['v1_by_report_source'].get((report_id, asset.get('source_sha256', '')))
                or prior_manifest['v1_by_report_sha'].get((report_id, asset['sha256']))
            )
            if prior_v1 and not authors and prior_v1.get('authors'):
                authors = list(prior_v1['authors'])

            is_active = (
                site_path in active_paths
                or site_path in external_consumers
                or site_path in compat_set
                or (report_id, site_path) in locked_entry_lookup
            )
            local_rel = asset['path']
            file_path = root / local_rel
            try:
                resolved = file_path.resolve()
                resolved.relative_to((root / 'reader-content').resolve())
                if not resolved.is_file():
                    raise FileNotFoundError(local_rel)
                if not is_active:
                    unreferenced.append({
                        'report_id': report_id,
                        'site_path': site_path,
                        'bytes': resolved.stat().st_size,
                        'sha256': asset['sha256'],
                        'license': lic_code,
                    })
                    continue
                if scope == 'cc-by-4.0' and lic_code != 'CC-BY-4.0':
                    excluded_scope.append({
                        'report_id': report_id,
                        'site_path': site_path,
                        'license': lic_code,
                    })
                    continue
                data = _verify_local_webp(resolved, asset['sha256'], int(asset['width']), int(asset['height']))
            except (OSError, ValueError) as exc:
                unresolved.append({
                    'report_id': report_id,
                    'site_path': site_path,
                    'error': str(exc),
                })
                continue

            paper_used = True
            sha = asset['sha256']
            local_sources.setdefault(sha, resolved)
            existing_obj = raw_objects.get(sha)
            pinned_provider = (
                locked_object_provider.get(sha)
                or (existing_obj['pinned_provider'] if existing_obj else None)
            )
            if existing_obj is not None:
                if (existing_obj['bytes'], existing_obj['width'], existing_obj['height']) != (
                    len(data), int(asset['width']), int(asset['height'])
                ):
                    raise ValueError(f'Conflicting object metadata for sha256 {sha}')
                if pinned_provider and existing_obj['pinned_provider'] is None:
                    existing_obj['pinned_provider'] = pinned_provider
            else:
                raw_objects[sha] = {
                    'path': canonical_object_key(sha),
                    'sha256': sha,
                    'bytes': len(data),
                    'media_type': 'image/webp',
                    'width': int(asset['width']),
                    'height': int(asset['height']),
                    'pinned_provider': pinned_provider,
                }

            if prior_v1:
                use_id = prior_v1['use_id']
                fig_label = str(prior_v1.get('figure', ''))
                source_page = str(prior_v1.get('source_page', ''))
                changes = str(prior_v1.get('changes', 'Converted to WebP for web display.'))
                use_lic = str(prior_v1.get('effective_license') or prior_v1.get('license') or lic_code)
                use_lic_url = str(prior_v1.get('license_url') or lic_url)
                review_status = str(prior_v1.get('copyright_review_status') or 'approved')
            else:
                use_id = _make_use_id(paper_id, site_path)
                fig_label = ''
                source_page = source_url
                changes = 'Extracted from source document and encoded as WebP for web display.'
                use_lic = lic_code
                use_lic_url = lic_url
                review_status = 'pending_future_audit'

            candidate_uses.append({
                'use_id': use_id,
                'paper': paper_id,
                'report_id': report_id,
                'site_path': site_path,
                'sha256': sha,
                'source_sha256': asset.get('source_sha256', ''),
                'figure': fig_label,
                'source_page': source_page,
                'changes': changes,
                'effective_license': use_lic,
                'license_url': use_lic_url,
                'copyright_review_status': review_status,
            })

        if paper_used:
            papers[paper_id] = {
                'report_id': report_id,
                'vendor': str(record.get('vendor') or report_id.split(':', 1)[0]),
                'title': str(record.get('title') or ''),
                'version': version,
                'authors': authors,
                'source_url': source_url,
                'source_sha256': str(record.get('source_sha256') or ''),
                'default_license': lic_code,
                'license_url': lic_url,
            }

    figure_preview_by_key: dict[tuple[str, str], dict] = {}
    figure_entries_meta: list[dict] = []
    if include_figures and (root / 'figures/index.json').is_file():
        fig_index = json.loads((root / 'figures/index.json').read_text(encoding='utf-8'))
        abstract_lookup: dict[str, dict] = {}
        if (root / 'abstracts/index.json').is_file():
            for ab in json.loads((root / 'abstracts/index.json').read_text(encoding='utf-8')).get('reports', []):
                abstract_lookup[ab['id']] = ab
        fulltext_pdfs = {rec.get('source_pdf') for rec in records.values() if rec.get('source_pdf')}
        catalog_by_pdf = {row['local_path']: row for row in catalog}

        for fig_rep in sorted(fig_index.get('reports', []), key=lambda item: item['id']):
            report_id = fig_rep['id']
            figs = fig_rep.get('figures') or []
            if not figs:
                continue
            ab_rec = abstract_lookup.get(report_id) or {}
            cat_row = catalog_by_pdf.get(ab_rec.get('source_pdf') or fig_rep.get('source_pdf', ''), {})
            has_fulltext = (ab_rec.get('source_pdf') or fig_rep.get('source_pdf', '')) in fulltext_pdfs
            arxiv_item = (
                arxiv_index.get(report_id)
                or arxiv_index.get(('sha256', fig_rep.get('source_sha256', '')))
                or arxiv_index.get(('pdf', fig_rep.get('source_pdf', '')))
            )
            inv_item = inv_index.get(report_id) or {}
            raw_lic = (arxiv_item or {}).get('license') or inv_item.get('recorded_license') or ''
            lic_code, lic_url = normalize_license(raw_lic, (arxiv_item or {}).get('license_url', ''))
            version = str((records.get(report_id) or {}).get('version') or cat_row.get('version') or fig_rep.get('source_version') or '')
            paper_id = _make_paper_id(report_id, version)
            source_url = str((arxiv_item or {}).get('abs_url') or fig_rep.get('source_url') or ab_rec.get('source_url') or '')

            paper_used_fig = False
            for fig in figs:
                png_path = fig['png_path']
                resolved_png = (root / png_path).resolve()
                try:
                    resolved_png.relative_to((root / 'figures').resolve())
                    if not resolved_png.is_file():
                        raise FileNotFoundError(png_path)
                    if scope == 'cc-by-4.0' and lic_code != 'CC-BY-4.0':
                        excluded_scope.append({
                            'report_id': report_id,
                            'site_path': png_path,
                            'license': lic_code,
                        })
                        continue
                    data, pw, ph = _verify_local_png(resolved_png, fig['png_sha256'], fig.get('png_size'))
                except (OSError, ValueError) as exc:
                    unresolved.append({
                        'report_id': report_id,
                        'site_path': png_path,
                        'error': str(exc),
                    })
                    continue

                paper_used_fig = True
                sha = fig['png_sha256']
                local_sources.setdefault(sha, resolved_png)
                pinned_provider = locked_object_provider.get(sha)
                existing_obj = raw_objects.get(sha)
                if existing_obj is not None:
                    if (existing_obj['bytes'], existing_obj['width'], existing_obj['height'], existing_obj['media_type']) != (
                        len(data), pw, ph, 'image/png'
                    ):
                        raise ValueError(f'Conflicting object metadata for sha256 {sha}')
                    if pinned_provider and existing_obj['pinned_provider'] is None:
                        existing_obj['pinned_provider'] = pinned_provider
                else:
                    raw_objects[sha] = {
                        'path': canonical_object_key(sha, ext='png'),
                        'sha256': sha,
                        'bytes': len(data),
                        'media_type': 'image/png',
                        'width': pw,
                        'height': ph,
                        'pinned_provider': pinned_provider,
                    }

                use_id = f'{paper_id}:fig/{Path(png_path).name}'
                fig_num = fig.get('figure_number')
                fig_label = str(fig_num) if fig_num is not None else ''
                if fig.get('page') is not None:
                    src_page = f"{source_url}#page={fig['page']}" if source_url else str(fig['page'])
                else:
                    src_page = str(fig.get('asset_url') or source_url)
                candidate_uses.append({
                    'use_id': use_id,
                    'paper': paper_id,
                    'report_id': report_id,
                    'site_path': png_path,
                    'sha256': sha,
                    'source_sha256': str(fig_rep.get('source_sha256') or ''),
                    'figure': fig_label,
                    'source_page': src_page,
                    'changes': 'Curated figure crop exported from official source.',
                    'effective_license': lic_code,
                    'license_url': lic_url,
                    'copyright_review_status': 'pending_future_audit',
                })

                preview_info = None
                if not has_fulltext:
                    prev_bytes, prev_sha, prev_w, prev_h = _generate_figure_preview_webp(resolved_png)
                    local_sources.setdefault(prev_sha, prev_bytes)
                    prev_pinned = locked_object_provider.get(prev_sha)
                    prev_existing = raw_objects.get(prev_sha)
                    if prev_existing is not None:
                        if (prev_existing['bytes'], prev_existing['width'], prev_existing['height'], prev_existing['media_type']) != (
                            len(prev_bytes), prev_w, prev_h, 'image/webp'
                        ):
                            raise ValueError(f'Conflicting preview object metadata for sha256 {prev_sha}')
                    else:
                        raw_objects[prev_sha] = {
                            'path': canonical_object_key(prev_sha, ext='webp'),
                            'sha256': prev_sha,
                            'bytes': len(prev_bytes),
                            'media_type': 'image/webp',
                            'width': prev_w,
                            'height': prev_h,
                            'pinned_provider': prev_pinned,
                        }
                    preview_info = {
                        'sha256': prev_sha,
                        'bytes': len(prev_bytes),
                        'width': prev_w,
                        'height': prev_h,
                        'media_type': 'image/webp',
                    }
                    figure_preview_by_key[(report_id, png_path)] = preview_info
                figure_entries_meta.append({
                    'report_id': report_id,
                    'png_path': png_path,
                    'sha256': sha,
                    'bytes': len(data),
                    'width': pw,
                    'height': ph,
                    'license': lic_code,
                    'use_id': use_id,
                })

            if paper_used_fig and paper_id not in papers:
                papers[paper_id] = {
                    'report_id': report_id,
                    'vendor': str(fig_rep.get('vendor') or report_id.split(':', 1)[0]),
                    'title': str(fig_rep.get('title') or ab_rec.get('title') or ''),
                    'version': version,
                    'authors': [],
                    'source_url': source_url,
                    'source_sha256': str(fig_rep.get('source_sha256') or ''),
                    'default_license': lic_code,
                    'license_url': lic_url,
                }

    # Deterministic multi-repo sharding: pinned objects stay in place; unpinned
    # objects fill assets-01 up to max_shard_bytes before spilling to assets-02.
    shard_bytes = {provider_id: 0 for provider_id, _ in SHARD_ORDER}
    assigned_provider: dict[str, str] = {}
    for sha in sorted(raw_objects):
        pinned = raw_objects[sha]['pinned_provider']
        if pinned:
            if pinned not in shard_bytes:
                raise ValueError(f'Unknown pinned provider {pinned!r} for {sha}')
            assigned_provider[sha] = pinned
            shard_bytes[pinned] += raw_objects[sha]['bytes']

    shard_idx = 0
    for sha in sorted(raw_objects):
        if sha in assigned_provider:
            continue
        size = raw_objects[sha]['bytes']
        while shard_idx < len(SHARD_ORDER) - 1:
            provider_id = SHARD_ORDER[shard_idx][0]
            if shard_bytes[provider_id] > 0 and shard_bytes[provider_id] + size > max_shard_bytes:
                shard_idx += 1
            else:
                break
        provider_id = SHARD_ORDER[shard_idx][0]
        assigned_provider[sha] = provider_id
        shard_bytes[provider_id] += size

    objects: dict[str, dict] = {}
    for sha in sorted(raw_objects):
        obj = raw_objects[sha]
        objects[sha] = {
            'path': obj['path'],
            'sha256': sha,
            'bytes': obj['bytes'],
            'media_type': obj['media_type'],
            'width': obj['width'],
            'height': obj['height'],
            'provider': assigned_provider[sha],
        }

    uses: dict[str, dict] = {}
    for item in sorted(candidate_uses, key=lambda row: row['use_id']):
        use_id = item['use_id']
        if use_id in uses:
            raise ValueError(f'Duplicate computed use_id: {use_id}')
        uses[use_id] = {
            'paper': item['paper'],
            'report_id': item['report_id'],
            'site_path': item['site_path'],
            'sha256': item['sha256'],
            'source_sha256': item['source_sha256'],
            'figure': item['figure'],
            'source_page': item['source_page'],
            'changes': item['changes'],
            'effective_license': item['effective_license'],
            'license_url': item['license_url'],
            'copyright_review_status': item['copyright_review_status'],
            'provider': assigned_provider[item['sha256']],
        }

    manifest_v2 = {
        'schema_version': 2,
        'fixtures': {key: fixtures[key] for key in sorted(fixtures)},
        'papers': {key: papers[key] for key in sorted(papers)},
        'objects': objects,
        'uses': uses,
    }
    validate_manifest_v2(manifest_v2)

    # Build candidate schema v1 assets-lock retaining real pinned revisions where unchanged.
    used_providers = sorted({u['provider'] for u in uses.values()} or {'assets-01'})
    providers_map = {
        provider_id: {'kind': 'github_raw', 'repo': repo}
        for provider_id, repo in SHARD_ORDER
        if provider_id in used_providers and repo in ALLOWED_REPOS
    }
    entries_map: dict[str, dict[str, dict]] = {}
    figures_entries_map: dict[str, dict[str, dict]] = {}
    figure_meta_by_key = {(m['report_id'], m['png_path']): m for m in figure_entries_meta}
    for use_id in sorted(uses):
        use = uses[use_id]
        report_id = use['report_id']
        site_path = use['site_path']
        obj = objects[use['sha256']]
        if (report_id, site_path) in figure_meta_by_key:
            prev_fig = locked_figure_lookup.get((report_id, site_path))
            if (
                prev_fig is not None
                and prev_fig['sha256'] == use['sha256']
                and prev_fig['provider'] == use['provider']
            ):
                revision = prev_fig['revision']
            else:
                revision = pending_revision
            fig_entry = {
                'provider': use['provider'],
                'revision': revision,
                'sha256': use['sha256'],
                'bytes': obj['bytes'],
                'width': obj['width'],
                'height': obj['height'],
                'media_type': 'image/png',
                'license': use['effective_license'],
                'use_id': use_id,
            }
            preview_meta = figure_preview_by_key.get((report_id, site_path))
            if preview_meta is not None:
                prev_obj = objects[preview_meta['sha256']]
                prev_rev = (
                    prev_fig['preview']['revision']
                    if (prev_fig and prev_fig.get('preview')
                        and prev_fig['preview']['sha256'] == prev_obj['sha256']
                        and prev_fig['preview']['provider'] == prev_obj['provider'])
                    else pending_revision
                )
                fig_entry['preview'] = {
                    'provider': prev_obj['provider'],
                    'revision': prev_rev,
                    'sha256': prev_obj['sha256'],
                    'bytes': prev_obj['bytes'],
                    'width': prev_obj['width'],
                    'height': prev_obj['height'],
                    'media_type': 'image/webp',
                }
            figures_entries_map.setdefault(report_id, {})[site_path] = fig_entry
            continue
        prev_entry = locked_entry_lookup.get((report_id, site_path))
        if (
            prev_entry is not None
            and prev_entry['sha256'] == use['sha256']
            and prev_entry['source_sha256'] == use['source_sha256']
            and prev_entry['provider'] == use['provider']
        ):
            revision = prev_entry['revision']
        else:
            revision = pending_revision
        entries_map.setdefault(report_id, {})[site_path] = {
            'provider': use['provider'],
            'revision': revision,
            'sha256': use['sha256'],
            'source_sha256': use['source_sha256'],
            'bytes': obj['bytes'],
            'width': obj['width'],
            'height': obj['height'],
            'license': use['effective_license'],
            'use_id': use_id,
        }
    for report_id in list(entries_map):
        entries_map[report_id] = {
            path_key: entries_map[report_id][path_key]
            for path_key in sorted(entries_map[report_id])
        }
    for report_id in list(figures_entries_map):
        figures_entries_map[report_id] = {
            path_key: figures_entries_map[report_id][path_key]
            for path_key in sorted(figures_entries_map[report_id])
        }
    candidate_lock = {
        'schema_version': 1,
        'providers': providers_map,
        'entries': {rid: entries_map[rid] for rid in sorted(entries_map)},
    }
    candidate_figures_lock = {
        'schema_version': 1,
        'providers': providers_map,
        'entries': {rid: figures_entries_map[rid] for rid in sorted(figures_entries_map)},
    } if include_figures else None

    # Compare against prior manifest for idempotency and reuse accounting.
    prior_uses = prior_manifest['uses']
    prior_objects = prior_manifest['objects']
    changed_uses = 0
    unchanged_uses = 0
    newly_referenced_existing_objects = 0
    for use_id, use in uses.items():
        prev_use = prior_uses.get(use_id)
        if prev_use == use:
            unchanged_uses += 1
        else:
            changed_uses += 1
            if use['sha256'] in prior_objects:
                newly_referenced_existing_objects += 1

    added_objects = 0
    reused_existing_objects = 0
    staged_paths: dict[str, str] = {}
    if stage_dir is not None:
        stage_dir = Path(stage_dir)
        active_shards = sorted({obj['provider'] for obj in objects.values()})
        for shard_id in active_shards:
            target_root = stage_dir if shard_id == 'assets-01' else stage_dir.parent / f'{stage_dir.name}-{shard_id.split("-")[-1]}'
            target_root.mkdir(parents=True, exist_ok=True)
            staged_paths[shard_id] = str(target_root)
            for sha, obj in objects.items():
                if obj['provider'] != shard_id:
                    continue
                src = local_sources.get(sha)
                if src is None:
                    raise ValueError(f'Missing source WebP bytes for staged object {sha}')
                dest = target_root / obj['path']
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
                    reused_existing_objects += 1
                elif isinstance(src, bytes):
                    dest.write_bytes(src)
                    added_objects += 1
                else:
                    shutil.copyfile(src, dest)
                    added_objects += 1
            shard_manifest = {
                'schema_version': 2,
                'fixtures': manifest_v2['fixtures'] if shard_id == 'assets-01' else {},
                'papers': {
                    pid: p for pid, p in manifest_v2['papers'].items()
                    if any(u['paper'] == pid and u['provider'] == shard_id for u in uses.values())
                },
                'objects': {s: o for s, o in objects.items() if o['provider'] == shard_id},
                'uses': {uid: u for uid, u in uses.items() if u['provider'] == shard_id},
            }
            validate_manifest_v2(shard_manifest)
            _write_json(target_root / 'manifest.json', shard_manifest)
            (target_root / 'README.md').write_text(
                _render_assets_readme(manifest_v2, scope, shard_id), encoding='utf-8'
            )
            _assert_stage_clean(target_root)

    manifest_bytes = len((json.dumps(manifest_v2, indent=2, ensure_ascii=False) + '\n').encode('utf-8'))
    lic_breakdown = dict(sorted(Counter(u['effective_license'] for u in uses.values()).items()))
    summary = {
        'scope': scope,
        'reports_total': len(records),
        'papers_selected': len(papers),
        'uses_selected': len(uses),
        'objects_unique_total': len(objects),
        'reader_objects_unique': len([s for s in objects if s not in {f['sha256'] for f in fixtures.values()}]),
        'objects_total_bytes': sum(o['bytes'] for o in objects.values()),
        'objects_total_mib': round(sum(o['bytes'] for o in objects.values()) / (1024 * 1024), 2),
        'manifest_v2_bytes': manifest_bytes,
        'unreferenced_count': len(unreferenced),
        'unreferenced_bytes': sum(item['bytes'] for item in unreferenced),
        'unreferenced_mib': round(sum(item['bytes'] for item in unreferenced) / (1024 * 1024), 2),
        'unresolved_count': len(unresolved),
        'excluded_by_scope_count': len(excluded_scope),
        'triage_flagged_reports': len(triage_notes),
        'shards': {
            provider_id: {
                'repo': repo,
                'objects': sum(1 for o in objects.values() if o['provider'] == provider_id),
                'uses': sum(1 for u in uses.values() if u['provider'] == provider_id),
                'bytes': shard_bytes[provider_id],
                'mib': round(shard_bytes[provider_id] / (1024 * 1024), 2),
                'stage_dir': staged_paths.get(provider_id, ''),
            }
            for provider_id, repo in SHARD_ORDER
            if shard_bytes[provider_id] > 0
        },
        'license_breakdown': lic_breakdown,
        'idempotency': {
            'added_objects': added_objects,
            'reused_existing_objects': reused_existing_objects,
            'newly_referenced_existing_objects': newly_referenced_existing_objects,
            'changed_uses': changed_uses,
            'unchanged_uses': unchanged_uses,
        },
    }

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(output_dir / 'manifest.v2.json', manifest_v2)
        _write_json(output_dir / 'assets-lock.candidate.json', candidate_lock)
        load_lock(output_dir / 'assets-lock.candidate.json')
        if candidate_figures_lock is not None:
            _write_json(output_dir / 'figures-assets-lock.candidate.json', candidate_figures_lock)
            load_figures_lock(output_dir / 'figures-assets-lock.candidate.json')
        _write_json(output_dir / 'unreferenced.json', unreferenced)
        _write_json(output_dir / 'unresolved.json', unresolved)
        _write_json(output_dir / 'triage-notes.json', triage_notes)
        _write_json(output_dir / 'summary.json', summary)

    return {
        'manifest': manifest_v2,
        'lock': candidate_lock,
        'figures_lock': candidate_figures_lock,
        'unreferenced': unreferenced,
        'unresolved': unresolved,
        'summary': summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--scope', choices=('all-active', 'cc-by-4.0'), default='all-active')
    parser.add_argument('--existing-manifest', type=Path, default=ROOT / DEFAULT_MANIFEST_PATH)
    parser.add_argument('--existing-lock', type=Path, default=ROOT / DEFAULT_LOCK_PATH)
    parser.add_argument('--license-inventory', type=Path, default=ROOT / DEFAULT_INVENTORY_PATH)
    parser.add_argument('--output-dir', type=Path, default=ROOT / DEFAULT_OUTPUT_DIR)
    parser.add_argument('--stage', type=Path, default=None)
    parser.add_argument('--max-shard-mib', type=float, default=800.0)
    parser.add_argument('--pending-revision', default='0' * 40)
    parser.add_argument('--compat-paths', type=Path, default=None)
    parser.add_argument('--include-figures', action='store_true')
    parser.add_argument('--existing-figures-lock', type=Path, default=ROOT / DEFAULT_FIGURES_LOCK_PATH)
    args = parser.parse_args(argv)

    result = plan_migration(
        args.root,
        scope=args.scope,
        existing_manifest_path=args.existing_manifest,
        existing_lock_path=args.existing_lock,
        inventory_path=args.license_inventory,
        output_dir=args.output_dir,
        stage_dir=args.stage,
        max_shard_mib=args.max_shard_mib,
        pending_revision=args.pending_revision,
        compat_paths_file=args.compat_paths,
        include_figures=args.include_figures,
        existing_figures_lock_path=args.existing_figures_lock,
    )
    print(json.dumps(result['summary'], indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
