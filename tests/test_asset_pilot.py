"""Offline regressions for the opt-in GitHub asset pilot."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import asset_pilot as pilot
from fulltext_build import build_document


class AssetPilotTests(unittest.TestCase):
    def test_verified_snapshot_and_offline_reader(self):
        from io import BytesIO
        data = BytesIO()
        pilot.Image.new('RGB', (180, 180), 'teal').save(data, 'WEBP', lossless=True)
        image = data.getvalue()
        digest = hashlib.sha256(image).hexdigest()
        path = f'objects/sha256/{digest[:2]}/{digest}.webp'
        entry = dict(path=path, sha256=digest, media_type='image/webp', bytes=len(image),
                     width=180, height=180, source='https://example.org/mark')
        manifest = {'schema_version': 1, 'assets': {'pilot/brand-mark': entry}}
        with tempfile.TemporaryDirectory() as directory, patch.object(pilot, 'DIGEST', digest), \
                patch.object(pilot, 'OBJECT', path), patch.object(pilot, 'CACHE', Path(directory) / 'cache'), \
                patch.object(pilot, 'fetch', side_effect=[json.dumps(manifest).encode(), image]) as fetch:
            out = Path(directory) / 'site'
            pilot.build_demo(out)
            remote = gzip.decompress((out / 'fold/pilot/remote.tfd').read_bytes()).decode()
            self.assertIn(pilot.BASE + path, remote)
            self.assertFalse((out / 'assets/textfold-images/pilot/remote').exists())
            offline = Path(directory) / 'offline'
            pilot.build_demo(offline, offline=True)
            local = gzip.decompress((offline / 'fold/pilot/local.tfd').read_bytes()).decode()
            self.assertIn('../../assets/textfold-images/pilot/local/', local)
            self.assertNotIn(pilot.BASE, local)
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual((offline / 'assets/textfold-images/pilot/local' / Path(path).name).read_bytes(), image)
            with self.assertRaisesRegex(ValueError, 'checksum'):
                pilot.verify(manifest, image[:-1] + bytes([image[-1] ^ 1]))
            entry['path'] = '../bad.webp'
            with self.assertRaisesRegex(ValueError, 'Unexpected pilot object'):
                pilot.verify(manifest, image)

    def test_url_override_cannot_bypass_local_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            doc = folder / 'fulltext.md'
            doc.write_text('---\nid: pilot:test\n---\n![Image](images/test.webp)\n')
            (folder / 'images').mkdir()
            (folder / 'images/test.webp').write_bytes(b'changed')
            record = {'id': 'pilot:test', 'images': [
                {'path': 'images/test.webp', 'site_path': 'assets/textfold-images/pilot/test/test.webp',
                 'sha256': pilot.DIGEST}]}
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                build_document(record, doc, image_urls={pilot.DIGEST: pilot.BASE + pilot.OBJECT})
