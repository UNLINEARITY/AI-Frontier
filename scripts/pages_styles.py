"""Reuse a verified Pages tree only when all non-style build inputs match."""
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

# Only files copied verbatim by copy_site_assets and copy_static_assets.
STYLES = {
    'site/style.css': 'style.css',
    'site/explore.css': 'explore.css',
    **{f'site/vendor/textfold/{name}': f'assets/textfold/{name}'
       for name in ('inline.css', 'reader.css', 'site-overrides.css', 'katex/katex.min.css')},
}


def cache_key():
    # Include paths, modes and object IDs, including deletions and renames.
    # A diff against the last push would miss intervening failed builds.
    skip = ['README.md', 'README_CN.md', 'assets/screenshots']
    skip.extend(src for src in STYLES if Path(src).is_file())
    entries = subprocess.check_output(
        ['git', 'ls-files', '--stage', '-z', '--', '.', *(':(exclude)' + s for s in skip)])
    return hashlib.sha256(entries + repr(skip).encode()).hexdigest()


def refresh(output):
    for src, dest in STYLES.items():
        target = output / dest
        if not target.is_file():
            raise ValueError(f'Missing cached stylesheet: {target}')
        shutil.copyfile(src, target)


if __name__ == '__main__':
    if sys.argv[1:] == ['key']:
        print('key=' + cache_key())
    elif sys.argv[1:] == ['refresh']:
        refresh(Path('_site'))
    else:
        raise SystemExit('Expected key or refresh')
