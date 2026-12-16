import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pages_styles import STYLES, cache_key, refresh
from textfold_sources import load_document


def test_style_updates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(['git', 'init', '-q'], check=True)
    output = tmp_path / '_site'
    for src, dest in STYLES.items():
        Path(src).parent.mkdir(parents=True, exist_ok=True)
        Path(src).write_text('old')
        (output / dest).parent.mkdir(parents=True, exist_ok=True)
        (output / dest).write_text('old')

    def key():
        subprocess.run(['git', 'add', 'site', 'README.md'], check=True)
        return cache_key()

    Path('README.md').write_text('old')
    initial = key()
    for src in [*STYLES, 'README.md']:
        Path(src).write_text('new')
    assert key() == initial
    refresh(output)
    assert all((output / dest).read_text() == 'new' for dest in STYLES.values())
    Path('site/app.js').write_text('new')
    assert key() != initial
    Path('site/app.js').unlink()
    Path('site/style.css').unlink()
    assert key() != initial


def test_cached_report(tmp_path, monkeypatch):
    monkeypatch.setenv('AF_DOCUMENT_CACHE', str(tmp_path / 'cache'))
    path = tmp_path / 'reader-content/sample/fulltext.md'
    path.parent.mkdir(parents=True)
    image = path.parent / 'images/a.png'
    image.parent.mkdir()
    image.write_bytes(b'original')
    path.write_text('---\nid: a:b\n---\n## Sampling\n\nHello.\n\n![Example](images/a.png)')
    src = 'assets/textfold-images/a/b/a.png'
    record = dict(id='a:b', document_path=str(path), doc_meta={}, source_sha256='0'*64,
                  images=[dict(path=str(image), site_path=src,
                               sha256=hashlib.sha256(image.read_bytes()).hexdigest())])
    first = load_document(tmp_path, record)
    assert first['local_images'] == [src]
    first = json.loads(json.dumps(first))
    assert load_document(tmp_path, record) == first
    assert load_document(tmp_path, record, image_urls={src: 'https://example.org/a.png'}) != first
    path.write_text(path.read_text().replace('Hello', 'Goodbye'))
    assert load_document(tmp_path, record) != first
    image.write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        load_document(tmp_path, record)
