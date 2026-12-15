#!/usr/bin/env python3
"""Inspect, verify, and restore externalized reader WebPs and curated figure PNGs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from asset_lock import (  # noqa: E402
    DEFAULT_FIGURES_LOCK_PATH,
    DEFAULT_LOCK_PATH,
    canonical_object_key,
    format_provider_url,
    load_figures_lock,
    load_lock,
    resolve_figure_urls,
    resolve_report_urls,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_optional_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def _collect_locks(root: Path, readers_lock_path: Path | None, figures_lock_path: Path | None):
    r_path = readers_lock_path or (root / DEFAULT_LOCK_PATH)
    f_path = figures_lock_path or (root / DEFAULT_FIGURES_LOCK_PATH)
    r_lock = load_lock(r_path) if r_path.is_file() else None
    f_lock = load_figures_lock(f_path) if f_path.is_file() else None
    return r_lock, f_lock


def status(root: Path, *, readers_lock_path: Path | None = None, figures_lock_path: Path | None = None) -> dict:
    """Measure locally present vs missing locked reader WebPs and curated figure PNGs."""
    root = Path(root).resolve()
    r_lock, f_lock = _collect_locks(root, readers_lock_path, figures_lock_path)
    rc_index = _load_optional_json(root / 'reader-content/index.json')
    fig_index = _load_optional_json(root / 'figures/index.json')

    r_entries = (r_lock or {}).get('entries', {})
    r_present = r_missing = r_unlocked = 0
    r_present_bytes = r_missing_bytes = r_unlocked_bytes = 0
    seen_rc = set()
    for rec in rc_index.get('reports', []):
        rid = rec['id']
        locked_map = r_entries.get(rid, {})
        for asset in rec.get('images', []):
            path_rel = asset['path']
            if path_rel in seen_rc:
                continue
            seen_rc.add(path_rel)
            site_path = asset.get('site_path', '')
            local_file = root / path_rel
            locked_entry = locked_map.get(site_path)
            if locked_entry is not None:
                if local_file.is_file():
                    r_present += 1
                    r_present_bytes += local_file.stat().st_size
                else:
                    r_missing += 1
                    r_missing_bytes += int(locked_entry['bytes'])
            else:
                if local_file.is_file():
                    r_unlocked += 1
                    r_unlocked_bytes += local_file.stat().st_size

    f_entries = (f_lock or {}).get('entries', {})
    f_present = f_missing = f_unlocked = 0
    f_present_bytes = f_missing_bytes = 0
    for rep in fig_index.get('reports', []):
        rid = rep['id']
        locked_map = f_entries.get(rid, {})
        for fig in rep.get('figures', []):
            png_rel = fig['png_path']
            local_file = root / png_rel
            locked_entry = locked_map.get(png_rel)
            if locked_entry is not None:
                if local_file.is_file():
                    f_present += 1
                    f_present_bytes += local_file.stat().st_size
                else:
                    f_missing += 1
                    f_missing_bytes += int(locked_entry['bytes'])
            elif local_file.is_file():
                f_unlocked += 1

    return {
        'readers': {
            'locked_present': r_present,
            'locked_present_mib': round(r_present_bytes / (1024 * 1024), 2),
            'locked_missing': r_missing,
            'locked_missing_mib': round(r_missing_bytes / (1024 * 1024), 2),
            'unlocked_present': r_unlocked,
            'unlocked_present_mib': round(r_unlocked_bytes / (1024 * 1024), 2),
        },
        'figures': {
            'locked_present': f_present,
            'locked_present_mib': round(f_present_bytes / (1024 * 1024), 2),
            'locked_missing': f_missing,
            'locked_missing_mib': round(f_missing_bytes / (1024 * 1024), 2),
            'unlocked_present': f_unlocked,
        },
    }


def _verify_git_objects(repo_path: Path, specs: list[tuple[str, str, str, int]]) -> int:
    """Verify every (revision, canonical_object_key, expected_sha256, expected_bytes) via git cat-file."""
    if not specs:
        return 0
    repo_path = Path(repo_path).resolve()
    query = ''.join(f'{rev}:{key}\n' for rev, key, _, _ in specs).encode('utf-8')
    with subprocess.Popen(
        ['git', '-C', str(repo_path), 'cat-file', '--batch'],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None

        def _feed() -> None:
            try:
                assert proc.stdin is not None
                proc.stdin.write(query)
                proc.stdin.close()
            except BrokenPipeError:
                pass

        writer = threading.Thread(target=_feed, daemon=True)
        writer.start()

        verified = 0
        for rev, key, expected_sha, expected_bytes in specs:
            header = proc.stdout.readline().decode('utf-8', errors='replace').rstrip('\r\n')
            if not header or header.endswith(' missing'):
                proc.kill()
                writer.join(timeout=5)
                raise ValueError(f'Missing object in asset repo {repo_path}: {rev}:{key} ({header})')
            parts = header.rsplit(' ', 2)
            if len(parts) != 3 or parts[1] != 'blob':
                proc.kill()
                writer.join(timeout=5)
                raise ValueError(f'Unexpected git cat-file object header for {rev}:{key}: {header}')
            size = int(parts[2])
            blob = proc.stdout.read(size)
            trailing = proc.stdout.read(1)
            if trailing != b'\n' or len(blob) != size:
                proc.kill()
                writer.join(timeout=5)
                raise ValueError(f'Truncated git cat-file stream for {rev}:{key}')
            if size != expected_bytes:
                proc.kill()
                writer.join(timeout=5)
                raise ValueError(f'Byte length mismatch in {repo_path} for {rev}:{key}: {size} != {expected_bytes}')
            actual_sha = _sha256_bytes(blob)
            if actual_sha != expected_sha:
                proc.kill()
                writer.join(timeout=5)
                raise ValueError(f'SHA-256 mismatch in {repo_path} for {rev}:{key}: {actual_sha} != {expected_sha}')
            verified += 1
        writer.join(timeout=5)
        stderr_data = proc.stderr.read().decode('utf-8', errors='replace') if proc.stderr else ''
        rc = proc.wait()
        if rc != 0:
            raise ValueError(f'git cat-file failed ({rc}): {stderr_data.strip()}')
    return verified


def _read_git_blobs(repo_path: Path, specs: list[tuple[str, str]]) -> dict[tuple[str, str], bytes]:
    """Fetch exact blob bytes for unique (revision, canonical_object_key) pairs from a local Git repo."""
    unique = sorted(set(specs))
    if not unique:
        return {}
    repo_path = Path(repo_path).resolve()
    query = ''.join(f'{rev}:{key}\n' for rev, key in unique).encode('utf-8')
    with subprocess.Popen(
        ['git', '-C', str(repo_path), 'cat-file', '--batch'],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None

        def _feed() -> None:
            try:
                assert proc.stdin is not None
                proc.stdin.write(query)
                proc.stdin.close()
            except BrokenPipeError:
                pass

        writer = threading.Thread(target=_feed, daemon=True)
        writer.start()

        blobs: dict[tuple[str, str], bytes] = {}
        for rev, key in unique:
            header = proc.stdout.readline().decode('utf-8', errors='replace').rstrip('\r\n')
            if not header or header.endswith(' missing'):
                proc.kill()
                writer.join(timeout=5)
                raise ValueError(f'Missing object in asset repo {repo_path}: {rev}:{key}')
            parts = header.rsplit(' ', 2)
            if len(parts) != 3 or parts[1] != 'blob':
                proc.kill()
                writer.join(timeout=5)
                raise ValueError(f'Unexpected git object header for {rev}:{key}: {header}')
            size = int(parts[2])
            blob = proc.stdout.read(size)
            if proc.stdout.read(1) != b'\n' or len(blob) != size:
                proc.kill()
                writer.join(timeout=5)
                raise ValueError(f'Truncated git cat-file stream for {rev}:{key}')
            blobs[(rev, key)] = blob
        writer.join(timeout=5)
        stderr_data = proc.stderr.read().decode('utf-8', errors='replace') if proc.stderr else ''
        rc = proc.wait()
        if rc != 0:
            raise ValueError(f'git cat-file failed ({rc}): {stderr_data.strip()}')
    return blobs


def verify(
    root: Path,
    *,
    repo_path: Path | None = None,
    readers_lock_path: Path | None = None,
    figures_lock_path: Path | None = None,
    require_local: bool = False,
) -> dict:
    """Validate lockfiles, resolve all reports cleanly, and optionally verify blobs in a local asset repo."""
    root = Path(root).resolve()
    r_lock, f_lock = _collect_locks(root, readers_lock_path, figures_lock_path)
    rc_index = _load_optional_json(root / 'reader-content/index.json')
    fig_index = _load_optional_json(root / 'figures/index.json')

    resolved_readers = resolved_figures = 0
    if r_lock is not None:
        for rec in rc_index.get('reports', []):
            resolved_readers += len(resolve_report_urls(root, rec, r_lock, require_local=require_local))
    if f_lock is not None:
        for rep in fig_index.get('reports', []):
            resolved_figures += len(resolve_figure_urls(root, rep, f_lock, require_local=require_local))

    repo_objects_verified = 0
    if repo_path is not None:
        specs: dict[tuple[str, str], tuple[str, int]] = {}
        if r_lock is not None:
            for r_entries in r_lock.get('entries', {}).values():
                for entry in r_entries.values():
                    key = canonical_object_key(entry['sha256'], ext='webp')
                    specs[(entry['revision'], key)] = (entry['sha256'], int(entry['bytes']))
        if f_lock is not None:
            for f_entries in f_lock.get('entries', {}).values():
                for entry in f_entries.values():
                    key = canonical_object_key(entry['sha256'], ext='png')
                    specs[(entry['revision'], key)] = (entry['sha256'], int(entry['bytes']))
                    preview = entry.get('preview')
                    if preview:
                        pkey = canonical_object_key(preview['sha256'], ext='webp')
                        specs[(preview['revision'], pkey)] = (preview['sha256'], int(preview['bytes']))
        spec_list = [(rev, key, sha, sz) for (rev, key), (sha, sz) in sorted(specs.items())]
        repo_objects_verified = _verify_git_objects(repo_path, spec_list)

    return {
        'readers_resolved': resolved_readers,
        'figures_resolved': resolved_figures,
        'repo_objects_verified': repo_objects_verified,
    }


def _atomic_write_verified(dest: Path, data: bytes, expected_sha: str, expected_bytes: int) -> None:
    if len(data) != expected_bytes:
        raise ValueError(f'Byte length mismatch for {dest}: {len(data)} != {expected_bytes}')
    actual_sha = _sha256_bytes(data)
    if actual_sha != expected_sha:
        raise ValueError(f'SHA-256 mismatch for {dest}: {actual_sha} != {expected_sha}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'.{dest.name}.tmp-{os.getpid()}')
    try:
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def restore(
    root: Path,
    *,
    from_repo: Path | None = None,
    remote: bool = False,
    only_readers: bool = False,
    only_figures: bool = False,
    readers_lock_path: Path | None = None,
    figures_lock_path: Path | None = None,
) -> dict:
    """Restore missing locked reader WebPs and/or figure PNGs from a local asset repo or remote URLs."""
    if bool(from_repo) == bool(remote):
        raise ValueError('Specify exactly one source: --from-repo <path> OR --remote')
    if only_readers and only_figures:
        raise ValueError('--only-readers and --only-figures cannot be combined')

    root = Path(root).resolve()
    do_readers = not only_figures
    do_figures = not only_readers
    r_lock, f_lock = _collect_locks(root, readers_lock_path, figures_lock_path)
    rc_index = _load_optional_json(root / 'reader-content/index.json')

    tasks: list[tuple[Path, str, str, str, str, int, dict]] = []
    if do_readers and r_lock is not None:
        providers = r_lock['providers']
        r_entries = r_lock['entries']
        for rec in rc_index.get('reports', []):
            rid = rec['id']
            locked_map = r_entries.get(rid, {})
            for asset in rec.get('images', []):
                entry = locked_map.get(asset.get('site_path', ''))
                if entry is None:
                    continue
                target = (root / asset['path']).resolve()
                target.relative_to((root / 'reader-content').resolve())
                if target.is_file():
                    if _sha256_bytes(target.read_bytes()) != entry['sha256']:
                        raise ValueError(f'Existing reader asset has wrong SHA-256: {asset["path"]}')
                    continue
                tasks.append((
                    target,
                    entry['revision'],
                    canonical_object_key(entry['sha256'], ext='webp'),
                    'webp',
                    entry['sha256'],
                    int(entry['bytes']),
                    providers[entry['provider']],
                ))

    if do_figures and f_lock is not None:
        providers = f_lock['providers']
        for f_entries in f_lock['entries'].values():
            for png_rel, entry in f_entries.items():
                target = (root / png_rel).resolve()
                target.relative_to((root / 'figures').resolve())
                if target.is_file():
                    if _sha256_bytes(target.read_bytes()) != entry['sha256']:
                        raise ValueError(f'Existing figure asset has wrong SHA-256: {png_rel}')
                    continue
                tasks.append((
                    target,
                    entry['revision'],
                    canonical_object_key(entry['sha256'], ext='png'),
                    'png',
                    entry['sha256'],
                    int(entry['bytes']),
                    providers[entry['provider']],
                ))

    restored_readers = restored_figures = restored_bytes = 0
    if from_repo is not None and tasks:
        blobs = _read_git_blobs(from_repo, [(rev, key) for _, rev, key, *_ in tasks])
        for target, rev, key, ext, exp_sha, exp_bytes, _ in tasks:
            data = blobs[(rev, key)]
            _atomic_write_verified(target, data, exp_sha, exp_bytes)
            if ext == 'webp':
                restored_readers += 1
            else:
                restored_figures += 1
            restored_bytes += len(data)
    elif remote and tasks:
        cache: dict[tuple[str, str], bytes] = {}
        for target, rev, key, ext, exp_sha, exp_bytes, provider_cfg in tasks:
            cache_key = (rev, key)
            if cache_key not in cache:
                url = format_provider_url(provider_cfg, rev, exp_sha, ext=ext)
                with urllib.request.urlopen(url, timeout=60) as resp:
                    cache[cache_key] = resp.read()
            data = cache[cache_key]
            _atomic_write_verified(target, data, exp_sha, exp_bytes)
            if ext == 'webp':
                restored_readers += 1
            else:
                restored_figures += 1
            restored_bytes += len(data)

    return {
        'restored_readers': restored_readers,
        'restored_figures': restored_figures,
        'restored_mib': round(restored_bytes / (1024 * 1024), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--assets-lock', type=Path, default=None)
    parser.add_argument('--figures-lock', type=Path, default=None)
    sub = parser.add_subparsers(dest='command', required=True)

    sub.add_parser('status', help='Report local present vs missing locked assets')

    p_verify = sub.add_parser('verify', help='Verify lockfiles, local files, and optional asset repo objects')
    p_verify.add_argument('--repo', type=Path, default=None, help='Local AI-Frontier-Assets clone to verify blobs')
    p_verify.add_argument('--require-local', action='store_true', help='Fail if any locked file is missing on disk')

    p_restore = sub.add_parser('restore', help='Restore missing locked assets cleanly with SHA-256 checks')
    p_restore.add_argument('--from-repo', type=Path, default=None, help='Restore from local AI-Frontier-Assets clone')
    p_restore.add_argument('--remote', action='store_true', help='Restore from pinned raw GitHub URLs')
    p_restore.add_argument('--only-readers', action='store_true')
    p_restore.add_argument('--only-figures', action='store_true')

    args = parser.parse_args(argv)
    if args.command == 'status':
        res = status(args.root, readers_lock_path=args.assets_lock, figures_lock_path=args.figures_lock)
    elif args.command == 'verify':
        res = verify(
            args.root, repo_path=args.repo, readers_lock_path=args.assets_lock,
            figures_lock_path=args.figures_lock, require_local=args.require_local,
        )
    else:
        res = restore(
            args.root, from_repo=args.from_repo, remote=args.remote,
            only_readers=args.only_readers, only_figures=args.only_figures,
            readers_lock_path=args.assets_lock, figures_lock_path=args.figures_lock,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
