"""The e-print manifest stays bound to the catalog row that the current summary selects."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fetch_arxiv_sources', ROOT / 'scripts/fetch_arxiv_sources.py')
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)

EPRINT = b'\x1f\x8b' + b'\x00' * 64


class ManifestBindingTests(unittest.TestCase):
    def test_record_follows_the_pinned_revision_of_the_current_row(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'arxiv-sources/ubtech/report').mkdir(parents=True)
            old = dict(vendor='ubtech', slug='report', title='Report', local_path='pdfs/ubtech/report--arxiv-v2.pdf',
                       sha256='2' * 64, source_url='https://arxiv.org/abs/2612.18668', pdf_url='https://arxiv.org/pdf/2612.18668v2')
            new = {**old, 'local_path': 'pdfs/ubtech/report--arxiv-v4.pdf', 'sha256': '4' * 64,
                   'pdf_url': 'https://arxiv.org/pdf/2612.18668v4'}
            manifest = {'schema_version': 1, 'policy': {}, 'sources': [
                dict(id='ubtech:report', vendor='ubtech', slug='report', title='Report', catalog_pdf=old['local_path'],
                     catalog_sha256=old['sha256'], source_url=old['source_url'], arxiv_id='2612.18668', version='v2',
                     abs_url='https://arxiv.org/abs/2612.18668v2', eprint_url='https://arxiv.org/e-print/2612.18668v2',
                     path='arxiv-sources/ubtech/report/e-print.tar.gz', eprint_sha256='0' * 64, status='latex', error=None)]}
            (root / 'arxiv-sources/ubtech/report/e-print.tar.gz').write_bytes(EPRINT)
            with patch.object(fetch, 'ROOT', root), patch.object(fetch, 'SOURCES', root / 'arxiv-sources'), \
                    patch.object(fetch, 'request', return_value=(EPRINT, 'application/gzip')) as request, \
                    patch.object(fetch, 'extract', return_value=(['main.tex', 'figs/a.png'], [], [])), \
                    patch.object(fetch, 'figure_inventory', return_value=[]), patch.object(fetch, 'tex_candidates', return_value=['main.tex']), \
                    patch.object(fetch, 'time'), patch.object(fetch, 'fetch_license', return_value=('cc-by', None)):
                fetch.process(new, 'report', manifest, 0, False, True)
            record = manifest['sources'][0]
            self.assertEqual(record['catalog_pdf'], 'pdfs/ubtech/report--arxiv-v4.pdf')
            self.assertEqual(record['catalog_sha256'], '4' * 64)
            self.assertEqual(record['version'], 'v4')
            self.assertEqual(record['eprint_url'], 'https://arxiv.org/e-print/2612.18668v4')
            self.assertEqual(request.call_args.args[0], 'https://arxiv.org/e-print/2612.18668v4')


if __name__ == '__main__':
    unittest.main()
