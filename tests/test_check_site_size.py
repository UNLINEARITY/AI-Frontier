"""Tests for the built Pages size monitor."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from check_site_size import MIB, main, measure_site  # noqa: E402


class CheckSiteSizeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.site = Path(self.tmp.name) / '_site'
        files = {
            'index.html': b'a' * 1024,
            'cn/index.html': b'b' * 2048,
            'assets/textfold-images/google/doc/fig.webp': b'c' * MIB,
            'assets/textfold-images/openai/doc/fig.webp': b'd' * (2 * MIB),
            'assets/figures/lab/doc/fig.webp': b'e' * (MIB // 2),
            'fold/google/doc.tfd': b'f' * 4096,
            'abstracts/google/doc.html': b'g' * 2048,
            'terms/wordcloud.json': b'h' * 1024,
        }
        for rel, data in files.items():
            target = self.site / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    def test_measure_site_groups_buckets_and_top_vendors(self):
        stats = measure_site(self.site)
        self.assertEqual(stats['total_files'], 8)
        self.assertEqual(stats['buckets']['assets/textfold-images']['bytes'], 3 * MIB)
        self.assertEqual(stats['buckets']['assets/figures']['bytes'], MIB // 2)
        self.assertEqual(stats['buckets']['cn']['bytes'], 2048)
        self.assertEqual(stats['buckets']['other']['bytes'], 1024)
        self.assertEqual([v['vendor'] for v in stats['top_textfold_vendors']], ['openai', 'google'])

    def test_thresholds_pass_warn_fail_and_write_summary(self):
        summary = Path(self.tmp.name) / 'summary.md'
        json_out = Path(self.tmp.name) / 'size.json'

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([str(self.site), '--warn-mib', '5', '--fail-mib', '10',
                         '--summary-file', str(summary), '--json-out', str(json_out)])
        self.assertEqual(code, 0)
        self.assertIn('PASS:', buf.getvalue())
        self.assertIn('Site build size (PASS:', summary.read_text())
        self.assertEqual(json.loads(json_out.read_text())['total_files'], 8)

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([str(self.site), '--warn-mib', '3', '--fail-mib', '10'])
        self.assertEqual(code, 0)
        self.assertIn('::warning::', buf.getvalue())

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([str(self.site), '--warn-mib', '2', '--fail-mib', '3'])
        self.assertEqual(code, 1)
        self.assertIn('::error::', buf.getvalue())


if __name__ == '__main__':
    unittest.main()
