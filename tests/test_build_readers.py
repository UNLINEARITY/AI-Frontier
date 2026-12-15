"""Protect the shared Markdown body, bilingual links, and original figures."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_readers import build_readers, reader_path

ROOT = Path(__file__).resolve().parents[1]


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'site').mkdir()
        (self.root / 'site/reader.html').write_text((ROOT / 'site/reader.html').read_text())
        self.output = self.root / 'output'
        self.summary = dict(id='lab:model', vendor='lab', title='Model <test>', models=['Model'],
                            document_type='technical_report', source_pdf='pdfs/model.pdf', source_sha256='source',
                            source_url='https://example.org/model', markdown_path='abstracts/lab/model.md',
                            text='This JSON field is not the rendered body.', pages=[2], source_heading='Abstract')
        self.catalog = [dict(local_path='pdfs/model.pdf', sha256='source', published_date='2026-01-01')]
        self.markdown = self.root / self.summary['markdown_path']
        self.markdown.parent.mkdir(parents=True)
        self.markdown.write_text('# Model <test>\n\n[PDF](../../pdfs/model.pdf#page=2)\n\n## Abstract\n\nSource <script>alert(1)</script> & original.\n\n**Markdown emphasis**.\n')

    def build(self, figures=None):
        return build_readers(self.root, self.output, {'pdfs/model.pdf': self.summary}, figures or {}, self.catalog)

    def test_markdown_math_preserves_tex_and_leaves_code_literal(self):
        self.markdown.write_text(r"""# Model

## Methods

**Loss** $x_i^2$ and \(a_b\). Literal `$z$`.

$$
\frac{a_i}{b_j}
$$

| Name | Value |
| --- | --- |
| Ratio | $r_i$ |
""")
        self.build()
        for prefix in ('', 'cn/'):
            page = (self.output / (prefix + 'abstracts/lab/model.html')).read_text()
            self.assertIn('<strong>Loss</strong>', page)
            self.assertIn('<code>$z$</code>', page)
            for tex in ('x_i^2', 'a_b', 'r_i'):
                self.assertIn(f'<span class="reader-math">{tex}</span>', page)
            self.assertIn('<div class="reader-math">', page)
            self.assertIn(r'\frac{a_i}{b_j}', page)
            self.assertIn('<table>', page)
            self.assertIn('katex.min.js', page)
        self.assertTrue((self.output / 'assets/textfold/katex/katex.min.css').is_file())

    def test_shared_markdown_and_language_links(self):
        self.assertEqual(self.build(), (2, 0))
        en = (self.output / 'abstracts/lab/model.html').read_text()
        cn = (self.output / 'cn/abstracts/lab/model.html').read_text()
        self.assertIn('&lt;script&gt;alert(1)&lt;/script&gt;', en)
        self.assertNotIn('<script>alert(1)', en)
        self.assertIn('<strong>Markdown emphasis</strong>', en)
        self.assertNotIn(self.summary['text'], en)
        self.assertIn('href="../../cn/abstracts/lab/model.html"', en)
        self.assertIn('href="../../../abstracts/lab/model.html"', cn)
        # "Home" returns to the unfiltered home page, never a filtered list.
        self.assertIn('href="../../../cn/index.html" data-reader-home', cn)
        self.assertNotIn('reports.html?publisher=', cn)
        self.assertNotIn('{{', en + cn)
        self.assertNotIn('No core figure selected', en)
        self.assertNotIn('Source summary', en)
        self.assertNotIn('reader-sections', en)
        old = (self.output / 'read/lab/model/index.html').read_text()
        self.assertIn('../../../abstracts/lab/model.html', old)
        self.assertEqual(reader_path(self.summary), 'abstracts/lab/model.html')

    def test_cards_use_official_sources_without_a_summary(self):
        from build_pages import report_target
        row = dict(local_path='pdfs/model.pdf', sha256='source', source_url='https://example.org/report')
        self.assertEqual(report_target(row, {}), row['source_url'])
        self.assertEqual(report_target(row, {'pdfs/model.pdf': self.summary}), 'abstracts/lab/model.html')
        self.summary['source_sha256'] = 'stale'
        self.assertEqual(report_target(row, {'pdfs/model.pdf': self.summary}), row['source_url'])

    def test_publisher_without_a_logo_does_not_emit_a_broken_image(self):
        from build_pages import publisher_mark
        from unittest.mock import patch
        import build_pages
        with patch.object(build_pages, 'ROOT', self.root):
            self.assertEqual(publisher_mark('agibot'), '')
            asset = self.root / 'assets/vendors/agibot.svg'
            asset.parent.mkdir(parents=True)
            asset.write_text('<svg/>')
            self.assertIn('src="../assets/vendors/agibot.svg"', publisher_mark('agibot', '../'))

    def test_model_alias_opens_available_web_reader_before_external_report(self):
        from build_pages import model_target
        model = dict(vendor='lab', model='Variant', source_url='https://example.org/model',
                     reading_aliases=['Model family'])
        documents = [(True, 0, 'https://example.org/report', 'Report')]
        readers = {('lab', 'Model family'): self.summary}
        self.assertEqual(model_target(model, documents, readers), reader_path(self.summary))
        documents[0] = (False, 0, 'abstracts/lab/other.html', 'Report')
        self.assertEqual(model_target(model, documents, readers), 'abstracts/lab/other.html')

    def test_reader_navigation_links_both_languages(self):
        from build_readers import reader_navigation
        entry = lambda path, model, date='': dict(path=path, model=model, date=date,
                                                  publisher_en='Lab', publisher_cn='实验室')
        nav = {'prev': entry('abstracts/lab/older.html', 'Older <model>', '2025-01-02'),
               'next': entry('abstracts/lab/newer.html', 'Newer', '')}
        en = reader_navigation(nav, '../../', False)
        cn = reader_navigation(nav, '../../../', True)
        self.assertIn('class="reader-pager"', en)
        self.assertIn('href="../../abstracts/lab/older.html" rel="prev"', en)
        self.assertIn('href="../../abstracts/lab/newer.html" rel="next"', en)
        self.assertIn('aria-keyshortcuts="ArrowLeft"', en)
        self.assertIn('aria-keyshortcuts="ArrowRight"', en)
        self.assertIn('Older &lt;model&gt;', en)
        self.assertIn('Previous', en)
        self.assertIn('Next', en)
        self.assertNotIn('<span class="reader-pager-meta"></span>', en)
        self.assertIn('href="../../../cn/abstracts/lab/older.html"', cn)
        self.assertIn('href="../../../cn/abstracts/lab/newer.html"', cn)
        self.assertIn('上一份', cn)
        self.assertIn('实验室', cn)
        self.assertEqual(reader_navigation(None, '../../', False), '')

    def test_reader_pages_carry_the_timeline_neighbours(self):
        entry = lambda path, model: dict(path=path, model=model, date='2026-02-03',
                                         publisher_en='Lab', publisher_cn='实验室')
        nav = {'lab:model': {'prev': entry('abstracts/lab/older.html', 'Older'),
                             'next': entry('abstracts/lab/newer.html', 'Newer')}}
        build_readers(self.root, self.output, {'pdfs/model.pdf': self.summary}, {}, self.catalog, None, nav)
        en = (self.output / 'abstracts/lab/model.html').read_text()
        cn = (self.output / 'cn/abstracts/lab/model.html').read_text()
        self.assertIn('href="../../abstracts/lab/newer.html"', en)
        self.assertIn('href="../../../cn/abstracts/lab/newer.html"', cn)
        self.assertNotIn('{{', en + cn)
        without = build_readers(self.root, self.output, {'pdfs/model.pdf': self.summary}, {}, self.catalog, None, {})
        self.assertEqual(without, (2, 0))
        self.assertNotIn('reader-pager', (self.output / 'abstracts/lab/model.html').read_text())

    def test_stale_source_and_figure_selection_rejected(self):
        self.summary['source_sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'Stale summary'):
            self.build()
        self.summary['source_sha256'] = 'source'
        with self.assertRaisesRegex(ValueError, 'Stale figure'):
            self.build({'lab:model': dict(source_sha256='changed', figures=[])})

    def test_shared_inline_preview_and_original_download(self):
        source = self.root / 'figures/lab/model/figure-01.png'
        source.parent.mkdir(parents=True)
        Image.new('RGB', (2000, 1000), 'white').save(source)
        figure = dict(png_path='figures/lab/model/figure-01.png', pdf_path='figures/lab/model/figure-01.pdf',
                      png_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), figure_number='7',
                      role='architecture', caption='Original caption <&>', page=3, png_dpi=600)
        self.markdown.write_text(self.markdown.read_text() + '\n![Figure 7](../../figures/lab/model/figure-01.png)\n\nOriginal caption <&>\n\n[p. 3](../../pdfs/model.pdf#page=3) · [PDF](../../figures/lab/model/figure-01.pdf)\n')
        figures = {'lab:model': dict(source_sha256='source', figures=[figure])}
        self.assertEqual(self.build(figures), (2, 1))
        with Image.open(self.output / 'assets/figures/lab/model/figure-01.webp') as preview:
            self.assertEqual(preview.size, (1800, 900))
        en = (self.output / 'abstracts/lab/model.html').read_text()
        self.assertIn('Figure 7', en)
        self.assertIn('Original caption &lt;&amp;&gt;', en)
        self.assertIn('/raw/refs/heads/main/figures/lab/model/figure-01.png', en)
        self.assertNotIn('/blob/main/figures/lab/model/figure-01.pdf', en)
        self.assertNotIn('/blob/main/pdfs/model.pdf', en)
        self.assertIn('class="inline-image"', en)
        self.assertNotIn('figure-card', en)
        for language, prefix in (('', '../../'), ('cn/', '../../../')):
            with self.subTest(language=language):
                page_path = self.output / language / 'abstracts/lab/model.html'
                page = page_path.read_text()
                preview_url = prefix + 'assets/figures/lab/model/figure-01.webp'
                self.assertIn(f'src="{preview_url}"', page)
                self.assertIn(f'data-preview="{preview_url}"', page)
                self.assertNotIn('{{', page)
                self.assertTrue((page_path.parent / preview_url).is_file())
        self.assertFalse(list(self.output.rglob('*.pdf')))
        figure['png_sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            self.build(figures)

    def test_unsafe_link_and_unregistered_image_are_rejected(self):
        self.markdown.write_text('# Test\n\n[Unsafe](javascript:alert%281%29)\n')
        self.build()
        self.assertNotIn('href="javascript:', (self.output / 'abstracts/lab/model.html').read_text())
        self.markdown.write_text('# Test\n\n![Unknown](../../outside.png)\n')
        import subprocess
        with self.assertRaises(subprocess.CalledProcessError):
            self.build()

    def test_multi_date_shared_report_header_and_vendor_slug_lookup(self):
        from build_readers import reader_header
        row = dict(document_type='technical_report', published_date='2026-06-01', pages=12, version='arxiv-v1')
        # 2 models on different dates: both rendered inline with distinct dates and Report date preserved.
        meta_two = {
            'date': '2026-05-31',
            'releases': [
                {'model': 'Cosmos 3 Edge', 'date': '2026-07-20'},
                {'model': 'Cosmos 3', 'date': '2026-05-31'},
            ],
            'groups': ['world'],
        }
        en_two = reader_header(self.summary, row, meta_two, '../../index.html', '../../', False)
        cn_two = reader_header(self.summary, row, meta_two, '../../../cn/index.html', '../../../', True)
        self.assertIn('Cosmos 3 <time datetime="2026-05-31">(2026-05-31)</time>', en_two)
        self.assertIn('Cosmos 3 Edge <time datetime="2026-07-20">(2026-07-20)</time>', en_two)
        self.assertNotIn('reader-releases-more', en_two)
        self.assertIn('<dt>Models released</dt>', en_two)
        self.assertIn('<dt>Report date</dt><dd><time datetime="2026-06-01">2026-06-01</time></dd>', en_two)
        self.assertIn('<dt>模型发布</dt>', cn_two)

        # >3 models: 3 visible (including earliest and latest dates) + remaining folded in <details>.
        meta_many = {
            'date': '2024-12-03',
            'releases': [
                {'model': 'Nova Canvas', 'date': '2024-12-03'},
                {'model': 'Nova Lite', 'date': '2024-12-03'},
                {'model': 'Nova Micro', 'date': '2024-12-03'},
                {'model': 'Nova Pro', 'date': '2024-12-03'},
                {'model': 'Nova Premier', 'date': '2025-04-30'},
            ],
            'groups': ['language'],
        }
        en_many = reader_header(self.summary, row, meta_many, '../../index.html', '../../', False)
        self.assertIn('Nova Canvas <time datetime="2024-12-03">(2024-12-03)</time>', en_many)
        self.assertIn('Nova Premier <time datetime="2025-04-30">(2025-04-30)</time>', en_many)
        self.assertIn('<details class="reader-releases-more"><summary>+2 more</summary>', en_many)
        self.assertIn('<li>Nova Micro <time datetime="2024-12-03">(2024-12-03)</time></li>', en_many)

        # Single-date report preserves original compact single <time> output.
        meta_one = {'date': '2026-06-01', 'releases': [{'model': 'Solo', 'date': '2026-06-01'}], 'groups': ['language']}
        en_one = reader_header(self.summary, row, meta_one, '../../index.html', '../../', False)
        self.assertIn('<dt>Model released</dt><dd><time datetime="2026-06-01">2026-06-01</time></dd>', en_one)
        self.assertNotIn('Report date', en_one)

        # build_readers keys reader_meta by vendor:slug (no cross-vendor collision) with bare slug fallback.
        build_readers(self.root, self.output, {'pdfs/model.pdf': self.summary}, {}, self.catalog,
                      {'lab:model': meta_two, 'other:model': meta_one})
        page = (self.output / 'abstracts/lab/model.html').read_text()
        self.assertIn('Cosmos 3 Edge', page)
        build_readers(self.root, self.output, {'pdfs/model.pdf': self.summary}, {}, self.catalog,
                      {'model': meta_one})
        fallback_page = (self.output / 'abstracts/lab/model.html').read_text()
        self.assertIn('<dt>Model released</dt><dd><time datetime="2026-06-01">2026-06-01</time></dd>', fallback_page)

    def test_reader_license_fact_and_takedown_notice(self):
        from build_readers import reader_header, reader_notice
        row = dict(document_type='technical_report', published_date='2026-06-01', pages=10, version='arxiv-v1')
        en_head = reader_header(self.summary, row, {}, '../../index.html', '../../', False, 'by/4.0')
        cn_head = reader_header(self.summary, row, {}, '../../../cn/index.html', '../../../', True, 'nonexclusive-distrib/1.0')
        self.assertIn('<dt>License</dt><dd><a href="https://creativecommons.org/licenses/by/4.0/"', en_head)
        self.assertIn('CC BY 4.0</a>', en_head)
        self.assertIn('<dt>许可证</dt><dd><a href="https://arxiv.org/licenses/nonexclusive-distrib/1.0/"', cn_head)
        self.assertIn('arXiv 非独占分发许可</a>', cn_head)
        self.assertNotIn('License', reader_header(self.summary, row, {}, '../../index.html', '../../', False, ''))

        en_notice = reader_notice('https://example.org/model', 'by/4.0', False, fulltext=True)
        cn_notice = reader_notice('https://example.org/model', 'nonexclusive-distrib/1.0', True, fulltext=True)
        self.assertIn('Text extracted, formatted, and adapted for web reading from the official source.', en_notice)
        self.assertIn('https://creativecommons.org/licenses/by/4.0/', en_notice)
        self.assertIn('本页基于官方原文进行文本提取、格式转换与阅读适配。原始内容及其许可归各自权利人所有。', cn_notice)
        self.assertIn('该许可授予 arXiv 分发权', cn_notice)
        self.assertNotIn('仅做网页排版转换', cn_notice)
        for text in (en_notice, cn_notice):
            self.assertIn('class="reader-notice"', text)
            self.assertIn('mailto:unlinearity@gmail.com', text)
            self.assertIn('Rights+or+Takedown+Request', text)
            self.assertIn('https://example.org/model', text)

        build_readers(self.root, self.output, {'pdfs/model.pdf': self.summary}, {}, self.catalog,
                      report_licenses={'lab:model': 'by/4.0'})
        page = (self.output / 'abstracts/lab/model.html').read_text()
        self.assertIn('CC BY 4.0', page)
        self.assertIn('mailto:unlinearity@gmail.com', page)
        self.assertNotIn('{{reader_notice}}', page)

    def test_fulltext_reader_emits_preconnect_and_preloads_while_summary_omits_them(self):
        self.build()
        summary_html = (self.output / 'abstracts/lab/model.html').read_text()
        self.assertNotIn('rel="preconnect"', summary_html)
        self.assertNotIn('rel="preload"', summary_html)

        import json
        folder = self.root / 'reader-content/lab/model'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'fulltext.md').write_text('---\nid: lab:model\n---\n# Model\n\n## Intro\n\nBody text.\n')
        record = {
            'id': 'lab:model', 'vendor': 'lab', 'title': 'Model <test>', 'version': 'arxiv-v1',
            'source_pdf': 'pdfs/model.pdf', 'source_sha256': 'source',
            'source_url': 'https://example.org/model',
            'document_path': 'reader-content/lab/model/fulltext.md',
            'images': [],
            'doc_meta': {
                'id': 'lab:model', 'title': 'Model <test>', 'authors': [], 'date': '2026-01-01',
                'version': 'arxiv-v1', 'abs_url': 'https://example.org/model',
                'html_url': 'https://example.org/model',
                'source': {'kind': 'markdown', 'name': 'fulltext.md'}, 'source_sha256': 'source',
                'label': 'Model <test>', 'license': '', 'langs': ['en'], 'stale': [], 'versions': {},
                'local': True, 'ai_generated': False, 'folding': 'first-sentence',
            },
        }
        (self.root / 'reader-content/index.json').write_text(json.dumps({'schema_version': 1, 'reports': [record]}))
        (self.root / 'site/vendor/textfold').mkdir(parents=True, exist_ok=True)
        (self.root / 'site/vendor/textfold/template.html').write_text(
            (ROOT / 'site/vendor/textfold/template.html').read_text())

        ft_out = self.root / 'ft_output'
        build_readers(self.root, ft_out, {'pdfs/model.pdf': self.summary}, {}, self.catalog)
        en_ft = (ft_out / 'abstracts/lab/model.html').read_text()
        self.assertIn('<link rel="preconnect" href="https://raw.githubusercontent.com">', en_ft)
        self.assertNotIn('raw.githubusercontent.com" crossorigin', en_ft)
        self.assertIn('<link rel="dns-prefetch" href="https://raw.githubusercontent.com">', en_ft)
        self.assertIn('<link rel="preload" href="../../fold/lab/model.tfd" as="fetch" crossorigin>', en_ft)
        for name in ('inline.html', 'reader.css', 'site-overrides.css', 'inline.css'):
            self.assertIn(f'<link rel="preload" href="../../assets/textfold/{name}" as="fetch" crossorigin>', en_ft)
        for name in ('inline.js', 'citations.js', 'i18n.js', 'reader.js'):
            self.assertIn(f'<link rel="preload" href="../../assets/textfold/{name}" as="script">', en_ft)

        standalone = (ft_out / 'fold/lab/model.html').read_text()
        self.assertIn('<link rel="preconnect" href="https://raw.githubusercontent.com">', standalone)
        self.assertNotIn('raw.githubusercontent.com" crossorigin', standalone)
        self.assertIn('<link rel="preload" href="model.tfd" as="fetch" crossorigin>', standalone)
        self.assertIn('<link rel="preload" href="../../assets/textfold/reader.js" as="script">', standalone)


if __name__ == '__main__':
    unittest.main()
