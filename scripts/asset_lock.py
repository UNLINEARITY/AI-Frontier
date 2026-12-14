"""Offline lock for published reader images. No network access."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
from html.parser import HTMLParser
from pathlib import Path

DEFAULT_LOCK_PATH = Path('reader-content/assets-lock.json')
ALLOWED_REPOS = frozenset({
    'UNLINEARITY/AI-Frontier-Assets',
    'UNLINEARITY/AI-Frontier-Assets-02',
})
_PROVIDER_FIELDS = frozenset({'kind', 'repo'})
_ENTRY_FIELDS = (
    'provider', 'revision', 'sha256', 'source_sha256', 'bytes',
    'width', 'height', 'license', 'use_id',
)
_REPORT_ID = re.compile(r'^([a-z0-9][a-z0-9_-]*):([a-z0-9][a-z0-9_-]*)$')
_TFD_SECTIONS = ('blocks', 'atoms', 'chunks', 'bib')
_HTML_FIELDS = frozenset({
    'html', 'bib', 'caption', 'alt', 'text', 'title', 'label', 'content', 'body',
})


def canonical_object_key(sha256: str) -> str:
    """Content-addressed WebP path. The digest is the only variable segment."""
    if not isinstance(sha256, str) or re.fullmatch(r'[0-9a-f]{64}', sha256) is None:
        raise ValueError(f'sha256 must be 64 lowercase hex characters: {sha256!r}')
    return f'objects/sha256/{sha256[:2]}/{sha256}.webp'


def format_provider_url(provider_cfg: dict, revision: str, sha256: str) -> str:
    """Allowlisted raw GitHub URL for one immutable object. No templates or refs."""
    if not isinstance(provider_cfg, dict):
        raise ValueError('provider must be an object')
    unexpected = sorted(set(provider_cfg) - _PROVIDER_FIELDS)
    if unexpected or set(provider_cfg) != _PROVIDER_FIELDS:
        raise ValueError(
            'unexpected provider fields '
            f'(allowed: kind, repo; refused URL template, query, fragment, branch): {unexpected or sorted(provider_cfg)}'
        )
    if provider_cfg['kind'] != 'github_raw':
        raise ValueError(f"provider kind must be 'github_raw': {provider_cfg['kind']!r}")
    repo = provider_cfg['repo']
    if not isinstance(repo, str) or repo not in ALLOWED_REPOS:
        raise ValueError(f'repository is not allowlisted: {repo!r}')
    if not isinstance(revision, str) or re.fullmatch(r'[0-9a-f]{40}', revision) is None:
        raise ValueError(
            f'revision must be a full lowercase 40-hex commit, not a mutable ref: {revision!r}'
        )
    key = canonical_object_key(sha256)
    url = f'https://raw.githubusercontent.com/{repo}/{revision}/{key}'
    if '?' in url or '#' in url or not url.startswith(f'https://raw.githubusercontent.com/{repo}/{revision}/'):
        raise ValueError(f'unsafe provider URL: {url}')
    return url


def _reject_duplicate_keys(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=_reject_duplicate_keys)


def _positive_int(value, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f'{label} must be a positive integer')
    return value


def _nonempty_str(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be a non-empty string')
    return value


def _split_report_id(report_id: str) -> tuple[str, str]:
    if not isinstance(report_id, str):
        raise ValueError(f'invalid report id: {report_id!r}')
    match = _REPORT_ID.fullmatch(report_id)
    if not match:
        raise ValueError(f'invalid report id: {report_id!r}')
    return match.group(1), match.group(2)


def _check_site_path(site_path: str, vendor: str, slug: str) -> str:
    prefix = f'assets/textfold-images/{vendor}/{slug}/'
    if (
        not isinstance(site_path, str)
        or not site_path.startswith(prefix)
        or site_path.startswith('/')
        or '\\' in site_path
        or '\x00' in site_path
        or '?' in site_path
        or '#' in site_path
    ):
        raise ValueError(f'site_path is outside the report: {site_path!r}')
    if '..' in site_path.split('/') or '..' in site_path:
        raise ValueError(f'path traversal in site_path: {site_path}')
    if not site_path[len(prefix):] or site_path.endswith('/'):
        raise ValueError(f'site_path is outside the report: {site_path!r}')
    return site_path


def _check_relative_asset_path(site_path: str) -> str:
    """Compat paths are report-agnostic but still confined to the image tree."""
    if (
        not isinstance(site_path, str)
        or not site_path.startswith('assets/textfold-images/')
        or site_path.startswith('/')
        or '\\' in site_path
        or '\x00' in site_path
        or '?' in site_path
        or '#' in site_path
        or site_path.endswith('/')
    ):
        raise ValueError(f'compat path must be a relative assets/textfold-images path: {site_path!r}')
    if '..' in site_path.split('/') or '..' in site_path:
        raise ValueError(f'path traversal in site_path: {site_path}')
    return site_path


def _validate_entry(entry: dict, providers: dict, site_path: str) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f'lock entry must be an object: {site_path}')
    missing = [field for field in _ENTRY_FIELDS if field not in entry]
    if missing:
        raise ValueError(f'lock entry missing {missing}: {site_path}')
    provider = entry['provider']
    if not isinstance(provider, str) or provider not in providers:
        raise ValueError(f'unknown provider: {provider!r}')
    sha256 = entry['sha256']
    source_sha256 = entry['source_sha256']
    if not isinstance(sha256, str) or re.fullmatch(r'[0-9a-f]{64}', sha256) is None:
        raise ValueError(f'sha256 must be 64 lowercase hex characters: {sha256!r}')
    if not isinstance(source_sha256, str) or re.fullmatch(r'[0-9a-f]{64}', source_sha256) is None:
        raise ValueError(f'source_sha256 must be 64 lowercase hex characters: {source_sha256!r}')
    _positive_int(entry['bytes'], 'bytes')
    _positive_int(entry['width'], 'width')
    _positive_int(entry['height'], 'height')
    _nonempty_str(entry['license'], 'license')
    use_id = _nonempty_str(entry['use_id'], 'use_id')
    if '..' in use_id:
        raise ValueError(f'path traversal in use_id: {use_id}')
    format_provider_url(providers[provider], entry['revision'], sha256)


def load_lock(path: Path = DEFAULT_LOCK_PATH) -> dict:
    """Load and validate a lock. Duplicate keys and mutable refs are rejected."""
    lock = _load_json(path)
    if not isinstance(lock, dict):
        raise ValueError('lock must be a JSON object')
    if type(lock.get('schema_version')) is not int or lock['schema_version'] != 1:
        raise ValueError(f"unsupported schema_version: {lock.get('schema_version')!r}")
    providers = lock.get('providers')
    if not isinstance(providers, dict) or not providers:
        raise ValueError('providers must be a non-empty object')
    for provider_id, provider_cfg in providers.items():
        if not isinstance(provider_id, str) or not provider_id or '/' in provider_id or '..' in provider_id:
            raise ValueError(f'invalid provider id: {provider_id!r}')
        format_provider_url(provider_cfg, '0' * 40, '0' * 64)
    entries = lock.get('entries')
    if not isinstance(entries, dict):
        raise ValueError('entries must be an object')
    seen_paths = {}
    seen_uses = {}
    seen_objects = {}
    for report_id, report_entries in entries.items():
        vendor, slug = _split_report_id(report_id)
        if not isinstance(report_entries, dict):
            raise ValueError(f'entries for {report_id} must be an object')
        for site_path, entry in report_entries.items():
            _check_site_path(site_path, vendor, slug)
            _validate_entry(entry, providers, site_path)
            if site_path in seen_paths:
                raise ValueError(f'duplicate site_path: {site_path}')
            seen_paths[site_path] = report_id
            use_id = entry['use_id']
            if use_id in seen_uses:
                raise ValueError(f'duplicate use_id: {use_id}')
            seen_uses[use_id] = site_path
            identity = (entry['bytes'], entry['width'], entry['height'])
            previous = seen_objects.get(entry['sha256'])
            if previous is not None and previous != identity:
                raise ValueError(f"conflicting object metadata for sha256 {entry['sha256']}")
            seen_objects[entry['sha256']] = identity
    return lock


def _inside_reader(root: Path, asset_path: str) -> Path:
    if not isinstance(asset_path, str) or not asset_path or '\\' in asset_path or '\x00' in asset_path:
        raise ValueError(f'asset path is outside reader-content: {asset_path!r}')
    root = Path(root).resolve()
    reader = (root / 'reader-content').resolve()
    candidate = (root / asset_path).resolve()
    try:
        candidate.relative_to(reader)
    except ValueError as exc:
        raise ValueError(f'asset path is outside reader-content: {asset_path}') from exc
    if candidate == reader or not candidate.is_file():
        raise ValueError(f'missing asset file: {asset_path}')
    return candidate


def _verify_webp(data: bytes, width: int, height: int, site_path: str) -> None:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.format != 'WEBP' or image.size != (width, height):
            raise ValueError(
                f'WebP dimensions or type mismatch for {site_path}: '
                f'{image.format} {image.size} != WEBP {(width, height)}'
            )


def resolve_report_urls(root: Path, record: dict, lock: dict) -> dict[str, str]:
    """Return this report's verified site_path → URL map. Absent reports resolve to {}."""
    if not isinstance(record, dict) or not isinstance(record.get('id'), str):
        raise ValueError('record id is required')
    report_id = record['id']
    vendor, slug = _split_report_id(report_id)
    entries = lock.get('entries', {})
    if not isinstance(entries, dict) or report_id not in entries:
        return {}
    report_entries = entries[report_id]
    if not isinstance(report_entries, dict):
        raise ValueError(f'entries for {report_id} must be an object')
    providers = lock.get('providers')
    if not isinstance(providers, dict):
        raise ValueError('providers must be an object')
    images = record.get('images') or []
    if not isinstance(images, list):
        raise ValueError(f'images must be a list: {report_id}')
    result = {}
    for site_path, entry in report_entries.items():
        _check_site_path(site_path, vendor, slug)
        _validate_entry(entry, providers, site_path)
        matches = [asset for asset in images if isinstance(asset, dict) and asset.get('site_path') == site_path]
        if not matches:
            raise ValueError(f'ambiguous or missing asset for {site_path}')
        identities = {
            (asset.get('path'), asset.get('sha256'), asset.get('source_sha256'), asset.get('width'), asset.get('height'))
            for asset in matches
        }
        if len(identities) != 1:
            raise ValueError(f'ambiguous or missing asset for {site_path}')
        asset = matches[0]
        if asset.get('sha256') != entry['sha256']:
            raise ValueError(f"sha256 mismatch for {site_path}")
        if asset.get('source_sha256') != entry['source_sha256']:
            raise ValueError(f"source_sha256 mismatch for {site_path}")
        if asset.get('width') != entry['width']:
            raise ValueError(f"width mismatch for {site_path}")
        if asset.get('height') != entry['height']:
            raise ValueError(f"height mismatch for {site_path}")
        file_path = _inside_reader(root, asset.get('path'))
        data = file_path.read_bytes()
        if len(data) != entry['bytes']:
            raise ValueError(f'byte length mismatch for {site_path}: {len(data)} != {entry["bytes"]}')
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry['sha256']:
            raise ValueError(f'sha256 mismatch for {site_path}: file {digest} != lock {entry["sha256"]}')
        _verify_webp(data, entry['width'], entry['height'], site_path)
        result[site_path] = format_provider_url(providers[entry['provider']], entry['revision'], entry['sha256'])
    return result


class _ImgSrcParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.srcs: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() != 'img':
            return
        for name, value in attrs:
            if name.lower() == 'src' and value is not None:
                self.srcs.append(value)
                return


def _img_srcs(markup: str) -> list[str]:
    parser = _ImgSrcParser()
    parser.feed(markup)
    parser.close()
    return parser.srcs


def _collect_img_srcs(value, found: list[str], field: str | None = None) -> None:
    if isinstance(value, str):
        if field in _HTML_FIELDS or field is None:
            found.extend(_img_srcs(value))
        return
    if isinstance(value, list):
        for item in value:
            _collect_img_srcs(item, found, field)
        return
    if isinstance(value, dict):
        for key in sorted(value):
            child_field = key if isinstance(key, str) and key in _HTML_FIELDS else field
            _collect_img_srcs(value[key], found, child_field)


def inspect_tfd_images(tfd_bytes: bytes) -> list[str]:
    """Image src values from a gzip TFD, in section then document order. No network."""
    if not isinstance(tfd_bytes, (bytes, bytearray)):
        raise TypeError('tfd_bytes must be bytes')
    document = json.loads(gzip.decompress(tfd_bytes))
    if not isinstance(document, dict):
        raise ValueError('TFD document must be an object')
    found: list[str] = []
    for name in _TFD_SECTIONS:
        if name not in document:
            continue
        if name == 'bib' and isinstance(document[name], str):
            found.extend(_img_srcs(document[name]))
            continue
        _collect_img_srcs(document[name], found, name if name in _HTML_FIELDS else None)
    return found


def load_compat_paths(path: Path | None) -> set[str]:
    """Compatibility site paths that must stay local. None means no exceptions."""
    if path is None:
        return set()
    data = _load_json(path)
    if isinstance(data, list):
        paths = data
    elif isinstance(data, dict) and isinstance(data.get('compat_paths'), list):
        paths = data['compat_paths']
    else:
        raise ValueError('compat paths must be a JSON list or an object with compat_paths')
    return {_check_relative_asset_path(item) for item in paths}
