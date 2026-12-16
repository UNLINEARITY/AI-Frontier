"""Source-bound, static TextFold package regressions.

These tests use tiny local OCR/PDF fixtures; they never call a model, network API, or browser.
"""
import hashlib
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from textfold_sources import checksum, load_document, load_textfold_index, prepare_document  # noqa: E402
from fulltext_build import build_document, read_fulltext  # noqa: E402
from textfold_static import write_static_reader  # noqa: E402
from build_readers import build_readers  # noqa: E402


class TextFoldSourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pdf_rel = 'pdfs/lab/technical-reports/model.pdf'
        self.pdf = self.root / self.pdf_rel
        self.pdf.parent.mkdir(parents=True)
        self.pdf.write_bytes(b'test PDF bytes')
        self.row = {
            'vendor': 'lab', 'title': 'Model report', 'document_type': 'technical_report',
            'local_path': self.pdf_rel,
            'sha256': hashlib.sha256(self.pdf.read_bytes()).hexdigest(),
            'source_url': 'https://example.org/model', 'published_date': '2026-01-02',
            'version': 'v1',
        }
        self.summary = {
            'id': 'lab:model', 'title': self.row['title'], 'source_pdf': self.pdf_rel,
            'source_sha256': self.row['sha256'], 'source_url': self.row['source_url'],
        }
        self.workspace = self.root / 'ocr/lab/technical-reports/model'
        (self.workspace / 'images').mkdir(parents=True)
        self.ocr = self.workspace / 'model.md'
        self.ocr.write_text(
            '# Model report\n\n'
            '## Abstract\n\n'
            'We present a model for grounded reasoning. The model uses a compact visual encoder.\n\n'
            '## 1 Introduction\n\n'
            'The method improves the measured score. It also keeps inference cost low.\n\n'
            '| Setting | Score |\n| --- | ---: |\n| Base | 42 |\n\n'
            'The scaling law is $E=mc^2$.\n\n'
            '![Figure](images/chart.jpg)\n\n'
            '<script>alert(1)</script><p onclick="x()">Safe text.</p>\n',
            encoding='utf-8',
        )
        self.image = self.workspace / 'images/chart.jpg'
        Image.new('RGB', (24, 12), 'navy').save(self.image, 'JPEG')

    def prepare(self):
        return prepare_document(self.root, self.row, self.summary)

    def write_index(self, record):
        index = self.root / 'reader-content/index.json'
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text(json.dumps({'schema_version': 1, 'reports': [record]}), encoding='utf-8')
        return index

    def install_static_reader(self):
        (self.root / 'site').mkdir(exist_ok=True)
        shutil.copy2(ROOT / 'site/reader.html', self.root / 'site/reader.html')
        shutil.copytree(ROOT / 'site/vendor/textfold', self.root / 'site/vendor/textfold')

    def write_table_ocr(self, image_path='images/missing.jpg'):
        self.ocr.write_text(
            '# Model report\n\n## 1 Results\n\n'
            '<table><tbody><tr><td>Measured result '
            f'<img src="{image_path}" alt="table child"></td></tr></tbody></table>\n',
            encoding='utf-8',
        )
        self.workspace.joinpath('content_list_v2.json').write_text(json.dumps([
            {'type': 'table', 'table_body': f'<table><img src="{image_path}"></table>',
             'img_path': 'images/whole-table-missing.jpg', 'bbox': [100, 100, 900, 900], 'page_idx': 0},
        ]), encoding='utf-8')

    def replace_pdf_with_one_page_fixture(self):
        import pymupdf

        document = pymupdf.open()
        page = document.new_page(width=300, height=300)
        page.draw_rect(pymupdf.Rect(35, 35, 265, 265), color=(0, 0, 0), width=1)
        page.insert_text((55, 70), 'Table cell value 42', fontsize=16)
        document.save(self.pdf)
        document.close()
        self.row['sha256'] = hashlib.sha256(self.pdf.read_bytes()).hexdigest()
        self.summary['source_sha256'] = self.row['sha256']

    def test_preparation_writes_editable_fulltext_and_local_ladder(self):
        record = self.prepare()
        self.assertEqual(record['source_pdf'], self.pdf_rel)
        self.assertEqual(record['source_sha256'], self.row['sha256'])
        self.assertEqual(record['ocr_markdown'], 'ocr/lab/technical-reports/model/model.md')
        self.assertEqual(record['ocr_sha256'], hashlib.sha256(self.ocr.read_bytes()).hexdigest())
        path = self.root / record['document_path']
        self.assertEqual(path.name, 'fulltext.md')
        self.assertNotIn('document_sha256', record)
        fields, body = read_fulltext(path)
        self.assertEqual(fields['id'], 'lab:model')
        self.assertEqual(fields['source_sha256'], self.row['sha256'])
        self.assertIn('$E=mc^2$', body)
        self.assertTrue(re.search(r'images/[0-9a-f]{64}\.webp', body), 'image ref must be a committed webp')
        document = build_document(record, path)
        self.assertEqual(document['meta']['id'], record['id'])
        self.assertEqual(document['meta']['source_sha256'], self.row['sha256'])
        self.assertEqual(document['provenance']['method'], 'local-first-sentence')
        self.assertFalse(document['provenance']['ai_generated'])
        self.assertTrue(document['units'])
        self.assertTrue(all(unit['lad']['model'] == 'local' for unit in document['units'].values()))
        self.assertNotIn('<script', json.dumps(document))

    def test_obsidian_embed_math_table_and_safe_html_survive_preparation(self):
        self.ocr.write_text(
            '# Model report\n\n## 1 Introduction\n\n'
            'The result is $E=mc^2$.\n\n'
            '| Method | Score |\n| --- | ---: |\n| Local | 42 |\n\n'
            '![[images/chart.jpg|Chart]]\n\n'
            '<script>alert(1)</script><p onclick="x()">Visible text.</p>\n',
            encoding='utf-8',
        )
        record = self.prepare()
        self.assertEqual(len(record['images']), 1)
        image = record['images'][0]
        self.assertEqual(image['source_path'], 'ocr/lab/technical-reports/model/images/chart.jpg')
        self.assertTrue(image['site_path'].startswith('assets/textfold-images/lab/model/'))
        self.assertTrue((self.root / image['path']).is_file())

        document = build_document(record, self.root / record['document_path'])
        serialized = json.dumps(document).lower()
        self.assertIn('<table', serialized)
        self.assertIn('local', serialized)
        self.assertIn('42', serialized)
        self.assertIn('e=mc^2', serialized)
        self.assertIn(image['site_path'], serialized)
        self.assertNotIn('<script', serialized)
        self.assertNotIn('onclick=', serialized)

    def test_preparation_rejects_stale_pdf_and_summary_bindings(self):
        self.row['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'source checksum'):
            self.prepare()

        self.row['sha256'] = hashlib.sha256(self.pdf.read_bytes()).hexdigest()
        self.summary['source_sha256'] = '1' * 64
        with self.assertRaisesRegex(ValueError, 'Summary source'):
            self.prepare()

    def test_obsidian_embeds_cannot_escape_the_report_images_directory(self):
        self.ocr.write_text('# Model\n\n## 1 Test\n\n![[../outside.jpg]]\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'OCR image'):
            self.prepare()

    def test_index_checks_package_files_without_reading_ocr_or_pdf(self):
        record = self.prepare()
        self.write_index(record)
        self.pdf.unlink()
        self.ocr.unlink()

        # The loader validates only committed package files and the catalog's recorded PDF digest.
        with patch('textfold_sources.checksum', wraps=__import__('textfold_sources').checksum) as checksum:
            loaded = load_textfold_index(self.root, [self.row])
        self.assertEqual(loaded, {record['id']: record})
        checked = [call.args[0] for call in checksum.call_args_list]
        self.assertNotIn(self.pdf, checked)
        self.assertNotIn(self.ocr, checked)

    def test_index_rejects_stale_catalog_and_missing_fulltext(self):
        record = self.prepare()
        self.write_index(record)
        stale_row = dict(self.row, sha256='f' * 64)
        with self.assertRaisesRegex(ValueError, 'Stale TextFold source checksum'):
            load_textfold_index(self.root, [stale_row])

        (self.root / record['document_path']).unlink()
        with self.assertRaisesRegex(ValueError, 'Missing fulltext'):
            load_textfold_index(self.root, [self.row])

    def test_missing_nested_table_image_recovers_exact_pdf_region_and_requires_review(self):
        self.write_table_ocr()
        self.replace_pdf_with_one_page_fixture()
        record = self.prepare()
        self.assertEqual(len(record['table_image_fallbacks']), 1)
        crop = record['table_image_fallbacks'][0]
        self.assertEqual(crop['method'], 'recorded-whole-table-image')
        recovered = [a for a in record['images'] if a.get('recovery')]
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]['physical_page'], 1)
        self.assertIsNotNone(recovered[0]['bbox_pdf_points'])
        self.assertFalse(recovered[0]['visual_review'])
        self.assertIn('![](images/table-', (self.root / record['document_path']).read_text())

        self.write_index(record)
        self.install_static_reader()
        with self.assertRaisesRegex(ValueError, 'Unreviewed TextFold recovered'):
            __import__('build_readers').build_readers(self.root, self.root / 'pages', {}, {}, [self.row])
        for asset in record['images']:
            if asset.get('recovery'):
                asset['visual_review'] = True
        self.write_index(record)

        __import__('build_readers').build_readers(self.root, self.root / 'pages', {}, {}, [self.row])
        self.assertTrue((self.root / 'pages' / recovered[0]['site_path']).is_file())

    def test_existing_recorded_whole_table_screenshot_needs_no_pdf_fallback(self):
        self.write_table_ocr()
        # The whole-table screenshot exists in the OCR workspace this time.
        Image.new('RGB', (40, 30), 'teal').save(self.workspace / 'images/whole-table-missing.jpg', 'JPEG')
        record = self.prepare()
        self.assertEqual(len(record['table_image_fallbacks']), 1)
        self.assertEqual(record['table_image_fallbacks'][0]['img_path'], 'images/whole-table-missing.jpg')
        # No PDF was needed: the fixture pdf is 15 bytes of text, so recovery would fail.
        self.assertNotIn('recovery', record['images'][-1])
        self.assertIn('![](images/', (self.root / record['document_path']).read_text())

    def test_reader_opens_full_text_with_metadata_without_repeating_summary(self):
        record = self.prepare()
        self.write_index(record)
        self.install_static_reader()
        from build_readers import build_readers
        pages = self.root / 'pages'
        build_readers(self.root, pages, {}, {}, [self.row])
        reader = pages / 'fold/lab/model.html'
        self.assertTrue(reader.is_file())
        payload = (pages / 'fold/lab/model.tfd').read_bytes()
        import gzip as gzip_mod
        doc = json.loads(gzip_mod.decompress(payload))
        self.assertEqual(doc['meta']['id'], 'lab:model')
        self.assertTrue(doc['units'])
        self.assertTrue(all(unit['lad']['model'] == 'local' for unit in doc['units'].values()))
        from bs4 import BeautifulSoup
        body = BeautifulSoup(''.join(b.get('html', '') for b in doc['blocks']), 'html.parser')
        self.assertEqual((body.img['width'], body.img['height']), ('24', '12'))
        self.assertEqual(body.img['src'], '../../' + record['images'][0]['site_path'])
        self.assertTrue((pages / record['images'][0]['site_path']).is_file())

    def test_build_rejects_images_outside_the_package_directory(self):
        record = self.prepare()
        fields, body = read_fulltext(self.root / record['document_path'])
        path = self.root / record['document_path']
        poisoned = path.read_text().replace(
            next(re.finditer(r'images/[0-9a-f]{64}\.webp', body))[0],
            '../elsewhere.webp')
        path.write_text(poisoned)
        with self.assertRaisesRegex(ValueError, 'outside images/'):
            build_document(record, path)

    def test_build_rejects_an_image_missing_from_the_package(self):
        record = self.prepare()
        path = self.root / record['document_path']
        body = path.read_text()
        target = next(re.finditer(r'images/([0-9a-f]{64})\.webp', body))
        (self.root / record['images'][0]['path']).unlink()
        with self.assertRaisesRegex(ValueError, 'missing from package'):
            build_document(record, path)

    def test_build_rejects_a_checksum_mismatch_on_a_registered_image(self):
        record = self.prepare()
        path = self.root / record['document_path']
        asset = record['images'][0]
        (self.root / asset['path']).write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            build_document(record, path)

    def test_build_does_not_need_pymupdf_or_pillow(self):
        record = self.prepare()
        path = self.root / record['document_path']
        with patch.dict(sys.modules, {'pymupdf': None, 'PIL': None, 'PIL.Image': None}):
            document = build_document(record, path)  # must not import them
        self.assertTrue(document['units'])

    def test_force_reexport_regenerates_unchanged_packages(self):
        import prepare_textfold

        row = dict(self.row, status='archived')
        with (self.root / 'catalog.csv').open('w', newline='') as stream:
            writer = __import__('csv').DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        (self.root / 'abstracts').mkdir()
        (self.root / 'abstracts/index.json').write_text(json.dumps({'reports': [self.summary]}))
        record = self.prepare()
        self.write_index(record)

        # Unchanged sources are normally reused, not re-exported.
        with patch.object(prepare_textfold, 'prepare_document', wraps=prepare_textfold.prepare_document) as export:
            prepare_textfold.prepare(self.root)
        self.assertEqual(export.call_count, 0)

        # A generator change needs the same package rebuilt.
        with patch.object(prepare_textfold, 'prepare_document', wraps=prepare_textfold.prepare_document) as export:
            prepare_textfold.prepare(self.root, force=True)
        self.assertEqual(export.call_count, 1)
        rebuilt = load_textfold_index(self.root, [row])['lab:model']
        self.assertEqual(rebuilt['document_path'], record['document_path'])

    def test_build_readers_skips_unused_figure_previews_on_fulltext_pages_but_keeps_checksum_check(self):
        from build_readers import build_readers

        self.install_static_reader()
        (self.root / 'abstracts/lab').mkdir(parents=True)
        md_path = self.root / 'abstracts/lab/model.md'
        md_path.write_text('# Model report\n\n## Abstract\n\nOpening passage.\n')
        fig_png = self.root / 'figures/lab/model/figure-01.png'
        fig_png.parent.mkdir(parents=True)
        Image.new('RGB', (400, 200), 'white').save(fig_png)
        fig_sha = hashlib.sha256(fig_png.read_bytes()).hexdigest()

        record = self.prepare()
        self.write_index(record)
        row = dict(self.row, status='archived')
        summary = dict(self.summary, vendor='lab', document_type='technical_report',
                       markdown_path='abstracts/lab/model.md', models=['Model'], pages=[1])
        figures = {
            'lab:model': dict(
                source_sha256=self.row['sha256'],
                figures=[dict(png_path='figures/lab/model/figure-01.png', pdf_path='figures/lab/model/figure-01.pdf',
                              png_sha256='bad_sha', figure_number='1', role='architecture',
                              caption='Cap', page=1, png_dpi=600)],
            )
        }
        pages = self.root / 'pages'
        with self.assertRaisesRegex(ValueError, 'Figure checksum mismatch'):
            build_readers(self.root, pages, {self.pdf_rel: summary}, figures, [row])

        figures['lab:model']['figures'][0]['png_sha256'] = fig_sha
        stale = pages / 'assets/figures/stale/old.webp'
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_bytes(b'stale')
        reader_count, preview_count = build_readers(self.root, pages, {self.pdf_rel: summary}, figures, [row])
        self.assertEqual((reader_count, preview_count), (2, 0))
        self.assertFalse((pages / 'assets/figures').exists())
        self.assertTrue((pages / 'fold/lab/model.html').is_file())
        self.assertTrue((pages / 'fold/lab/model.tfd').is_file())
        self.assertTrue((pages / 'assets/textfold/citations.js').is_file())

    def test_markdown_keeps_distinct_section_levels_through_h6(self):
        from vendor.textfold import markdown as tf_md, parse as tf_parse, semantic as tf_sem

        md = '# Paper\n\n' + '\n\n'.join('#' * n + f' Heading {n}' for n in (2, 3, 4, 5, 6, 5))
        raw, _ = tf_md.to_html(md)
        _, body = tf_md.take_title(raw, {}, 'paper.md')
        doc = tf_parse.parse(tf_sem.normalize(body), {'id': 'lab:levels', 'title': 'Paper'})
        self.assertEqual([c['level'] for c in doc['chunks']], [2, 3, 4, 5, 6, 5])

    def test_semantic_references_preserve_numbering_bib_classes_and_links(self):
        from vendor.textfold import markdown as tf_md, parse as tf_parse, semantic as tf_sem

        for heading in ('## 6 References', '## References'):
            md = (
                f'# Paper\n\nBody [1] and [2].\n\n{heading}\n\n'
                '[1] Alice Smith. Vision Model. arXiv:2501.01234. https://example.org/one.\n\n'
                '[2] Bob Jones. Speech Model. doi:10.1000/xyz123.\n'
            )
            raw_html, _ = tf_md.to_html(md)
            doc = tf_parse.parse(tf_sem.normalize(raw_html), {'id': 'lab:ref', 'title': 'Ref'})
            self.assertEqual(doc['meta'].get('bib_number'), '6' if '6' in heading else None)
            self.assertIn('id="bib1"', doc['bib'])
            self.assertIn('data-num="1"', doc['bib'])
            self.assertIn('<span class="ltx_tag_bibitem">[1]</span>', doc['bib'])
            self.assertIn('<span class="bib-body">', doc['bib'])
            self.assertIn('class="bib-link bib-arxiv" href="https://arxiv.org/abs/2501.01234"', doc['bib'])
            self.assertIn('class="bib-link" href="https://example.org/one"', doc['bib'])
            self.assertIn('class="bib-link bib-doi" href="https://doi.org/10.1000/xyz123"', doc['bib'])

        # Ordered list ("1. ...") and dot-numbered paragraphs both produce data-num & [N] tags
        ol_html, _ = tf_md.to_html('# Paper\n\n## Bibliography\n\n1. First Author. Title.\n2. Second Author. Title.\n')
        ol_doc = tf_parse.parse(tf_sem.normalize(ol_html), {'id': 'lab:ol', 'title': 'OL'})
        self.assertIn('data-num="1"', ol_doc['bib'])
        self.assertIn('<span class="ltx_tag_bibitem">[2]</span>', ol_doc['bib'])

    def test_repair_references_span_detection_and_bibliography_rendering(self):
        import arxiv_fulltext as af
        import repair_references as rr

        long_author = 'Consortium Author, ' * 110  # >2000 chars consortium citation
        paras = [
            '# Acknowledgements',
            'We thank everyone for feedback.',
            '100',
            'urlstyle',
            'Alpha One, Beta Two. Initial foundation work. In *ICLR*, 2024.',
            f'{long_author}Gamma Three. Large consortium benchmark. *arXiv preprint arXiv:2402.00001*, 2024.',
            'Delta Four, Epsilon Five. Follow-up evaluation. In *NeurIPS*, 2025.',
            'Zeta Six, Eta Seven. Final reference entry. *arXiv preprint arXiv:2503.00002*, 2025.',
            '# Appendix',
            'Extra tables here.',
        ]
        bbl = (
            '\\begin{thebibliography}{4}\n'
            '\\bibitem{a} Alpha One, Beta Two. Initial foundation work. ICLR 2024.\n'
            '\\bibitem{b} Consortium Author. Large consortium benchmark. arXiv:2402.00001.\n'
            '\\bibitem{c} Delta Four, Epsilon Five. Follow-up evaluation. NeurIPS 2025.\n'
            '\\bibitem{d} Zeta Six, Eta Seven. Final reference entry. arXiv:2503.00002.\n'
            '\\end{thebibliography}'
        )
        span = rr.find_swallowed_bib_span(paras, 4, bbl, use_anchors=True)
        self.assertEqual(span, (2, 8))

        rendered = af.render_bibliography_block(
            '\\begin{thebibliography}{1}\n'
            '\\bibitem{k} Author. 2024. \\href {https://arxiv.org/abs/2401.00001} {Paper Title}.\n'
            '\\end{thebibliography}',
            ROOT,
        )
        self.assertTrue(rendered.startswith('## References\n\n[1] '))
        self.assertIn('2401.00001', rendered)

        from unittest.mock import patch
        with patch.object(af, 'run_pandoc', side_effect=FileNotFoundError('pandoc')):
            fallback_rendered = af.render_bibliography_block(
                '\\begin{thebibliography}{1}\n'
                '\\bibitem{k} Author. 2024. \\href {https://arxiv.org/abs/2401.00001} {Paper Title}.\n'
                '\\end{thebibliography}',
                ROOT,
            )
        self.assertTrue(fallback_rendered.startswith('## References\n\n[1] '))
        self.assertIn('2401.00001', fallback_rendered)

        biblatex = (
            '\\entry{demo2025}{article}{}{}\n'
            '  \\name{author}{1}{}{%\n'
            '    {{family={Doe}, given={Jane}}}%\n'
            '  }\n'
            '  \\field{title}{BibLaTeX Support}\n'
            '  \\field{journaltitle}{arXiv:2501.00009}\n'
            '  \\field{year}{2025}\n'
            '\\endentry'
        )
        synth = af.parse_biblatex_bbl(biblatex)
        self.assertIsNotNone(synth)
        self.assertEqual(len(af.parse_bbl(synth)), 1)

    def test_blockquote_hr_and_fold_notice_preserved(self):
        self.ocr.write_text(
            '# Model report\n\n'
            '## 1 Introduction\n\n'
            '> Quoted architectural note.\n\n---\n\n'
            'Main body paragraph.\n',
            encoding='utf-8',
        )
        record = self.prepare()
        doc = build_document(record, self.root / record['document_path'])
        self.assertTrue(any(b.get('k') == 'raw' and 'ltx_quote' in b.get('html', '') for b in doc['blocks']))
        self.assertTrue(any(b.get('k') == 'raw' and 'ltx_hr' in b.get('html', '') for b in doc['blocks']))

        self.install_static_reader()
        output = self.root / 'site-out'
        rel = write_static_reader(self.root, output, record, doc, license_code='nonexclusive-distrib/1.0')
        fold_html = (output / rel).read_text(encoding='utf-8')
        self.assertIn('class="fold-rights-notice"', fold_html)
        self.assertIn('arXiv non-exclusive distribution license', fold_html)
        self.assertIn('mailto:unlinearity@gmail.com', fold_html)
        self.assertIn('Rights+or+Takedown+Request', fold_html)

    def test_scoped_index_and_reader_build_preserve_unselected_outputs(self):
        record = self.prepare()
        self.write_index(record)
        rows = [self.row]
        self.assertEqual(load_textfold_index(self.root, rows, only_ids={'other:id'}), {})
        loaded = load_textfold_index(self.root, rows, only_ids={record['id']})
        self.assertEqual(list(loaded), [record['id']])

        self.install_static_reader()
        output = self.root / 'site-out'
        kept_fig = output / 'assets/figures/kept.txt'
        kept_fig.parent.mkdir(parents=True, exist_ok=True)
        kept_fig.write_text('keep', encoding='utf-8')
        summaries = {record['id']: {**self.summary, 'markdown_path': 'abstracts/lab/model.md'}}
        count, previews = build_readers(self.root, output, summaries, {}, rows, only_ids=[record['id']])
        self.assertEqual((count, previews), (2, 0))
        self.assertEqual(kept_fig.read_text(encoding='utf-8'), 'keep')
        self.assertTrue((output / 'abstracts/lab/model.html').is_file())
        self.assertTrue((output / 'cn/abstracts/lab/model.html').is_file())
        self.assertTrue((output / 'fold/lab/model.html').is_file())
        with self.assertRaisesRegex(ValueError, 'Unknown report id'):
            build_readers(self.root, output, summaries, {}, rows, only_ids=['missing:id'])


if __name__ == '__main__':
    unittest.main()
