"""Protect the Pages shell: bilingual cards, publisher counts, icons and generated site files."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from archive_reports import VENDORS
from build_pages import (ICON_FILES, RESEARCH_KINDS, SITE_URL, build, build_reader_meta, cadence_plate, card_link_attributes, card_link_hint, card_link_mark, lab_count, publisher_tiles,
                         reader_sequence, related_research_section, resolve_only_targets, timeline_date_range, write_not_found, write_robots, write_sitemap)
from model_timeline import timeline_models

ROOT = Path(__file__).resolve().parents[1]


class ShellTests(unittest.TestCase):
    def test_external_card_links_are_marked_and_open_separately(self):
        external, internal = 'https://example.org/report', 'abstracts/lab/model.html'
        self.assertEqual(card_link_attributes(external), ' target="_blank" rel="noopener"')
        self.assertEqual(card_link_attributes(internal), '')
        self.assertIn('external-mark', card_link_mark(external))
        self.assertEqual(card_link_mark(internal), '')
        self.assertIn('opens in a new tab', card_link_hint(external, False))
        self.assertIn('新标签页', card_link_hint(external, True))
        self.assertEqual(card_link_hint(internal, False), '')

    def test_publisher_counts_drop_empty_reports_and_pluralize(self):
        self.assertEqual(lab_count(43, 10, False), '<span class="lab-count"><span>43 reports</span><span>10 models</span></span>')
        self.assertEqual(lab_count(1, 1, False), '<span class="lab-count"><span>1 report</span><span>1 model</span></span>')
        self.assertEqual(lab_count(0, 1, False), '<span class="lab-count"><span>1 model</span></span>')
        self.assertNotIn('0 ', lab_count(0, 3, False))
        self.assertNotIn('0 ', lab_count(0, 3, True))
        self.assertEqual(lab_count(43, 10, True), '<span class="lab-count"><span>43 份报告</span><span>10 个模型</span></span>')
        self.assertIn('1 个模型', lab_count(0, 1, True))
        self.assertIn('No records', lab_count(0, 0, False))
        self.assertIn('无记录', lab_count(0, 0, True))

    def test_overview_opens_the_combined_timeline_and_model_directory(self):
        from html.parser import HTMLParser
        class Sections(HTMLParser):
            def __init__(self):
                super().__init__()
                self.ids, self.links = [], []
            def handle_starttag(self, tag, attrs):
                attributes = dict(attrs)
                if tag == 'section' and attributes.get('id'):
                    self.ids.append(attributes['id'])
                if tag == 'a':
                    self.links.append(attributes.get('href'))
        parser = Sections()
        home = (ROOT / 'site/template.html').read_text()
        parser.feed(home)
        self.assertIn('publishers', parser.ids)
        self.assertLess(home.index('{{model_timeline}}'), home.index('id="publishers"'))
        self.assertLess(home.index('app.js'), home.index('timeline.js'))
        self.assertIn('window.frontierModels ||', (ROOT / 'site/timeline.js').read_text())
        directory = (ROOT / 'site/models.html').read_text()
        self.assertLess(directory.index('{{model_timeline}}'), directory.index('id="model-list"'))
        self.assertIn('id="timeline"', (ROOT / 'site/timeline.html').read_text())
        self.assertNotIn('collection', parser.ids)
        self.assertIn('reports.html', parser.links)
        self.assertIn('id="collection"', (ROOT / 'site/reports.html').read_text())
        self.assertIn('models.html', parser.links)
        self.assertNotIn('timeline-pending', parser.ids)

    def test_reader_sequence_dedupes_wraps_and_skips_external_documents(self):
        readers = {key: dict(id=key, markdown_path=f'abstracts/lab/{key}.md') for key in ('a', 'b', 'c')}
        def entry(model, date, href):
            return dict(model=model, release_date=date, href=href, publisher_en='Lab', publisher_cn='实验室')
        timeline = [entry('Old', '2024-01-01', 'abstracts/lab/a.html'),
                    entry('Alias', '2024-01-01', 'abstracts/lab/a.html'),
                    entry('New', '2026-01-01', 'abstracts/lab/b.html'),
                    entry('External', '2026-05-01', 'https://example.org/report')]
        nav = reader_sequence(timeline, readers)
        self.assertEqual(sorted(nav), ['a', 'b'])
        self.assertEqual(nav['a']['prev']['path'], 'abstracts/lab/b.html')
        self.assertEqual(nav['a']['next']['path'], 'abstracts/lab/b.html')
        self.assertEqual(nav['b']['next']['model'], 'Old')
        self.assertEqual(reader_sequence(timeline[:1], readers), {})

    def test_publisher_index_is_complete_including_model_only_labs_and_all(self):
        labels = {'openai': 'Lab', 'generalist': 'Robot & Co', 'figure': 'New Lab'}
        models = [{'vendor': 'openai'}, {'vendor': 'openai'}, {'vendor': 'generalist'}]
        reports = [{'vendor': 'openai'}]
        for chinese in (False, True):
            tiles = publisher_tiles(models, reports, labels, chinese, '../')
            self.assertEqual(tiles.count('<a '), len(labels) + 1)
            for vendor in ('', *labels):
                self.assertIn(f'data-publisher="{vendor}"', tiles)
            self.assertIn('Robot &amp; Co', tiles)
            self.assertIn('href="models.html?publisher=generalist"', tiles)
            self.assertIn('3 个模型' if chinese else '3 models', tiles)
            self.assertNotIn('0 reports', tiles)

    def test_stylesheet_keeps_the_house_style(self):
        css = (ROOT / 'site/style.css').read_text()
        for banned in ('linear-gradient(', 'radial-gradient(', 'box-shadow:', 'border-radius: 14px'):
            self.assertNotIn(banned, css)
        self.assertNotIn('border-top: 1px', css)
        self.assertNotIn('border-bottom: 1px', css)

    def test_cadence_includes_empty_quarters_and_previews_peak(self):
        self.assertEqual(cadence_plate([], False), '')
        models = [{'release_date': date} for date in ('2025-11-01', '', '2026-04-10', '2026-06-01')]
        for chinese, peak in [(False, 'Q2 2026 · 2 models'), (True, '2026 Q2 · 2 个模型')]:
            chart = cadence_plate(models, chinese)
            self.assertEqual(chart.count('type="radio"'), 3)
            self.assertIn('--height:0.000%', chart)
            self.assertIn(f'{peak}</output>', chart)
            self.assertNotIn(' checked', chart)
            self.assertIn(f'data-quarter="{2026 * 4 + 1}" aria-label="{peak}"', chart)

    def test_theme_icons_are_packaged(self):
        from xml.etree import ElementTree
        icons = []
        for theme in ('light', 'dark'):
            name = f'favicon-{theme}.svg'
            self.assertIn(name, ICON_FILES)
            icons.append(ElementTree.parse(ROOT / 'assets/branding' / name).getroot())
        self.assertEqual([p.get('d') for p in icons[0].findall('.//{*}path')],
                         [p.get('d') for p in icons[1].findall('.//{*}path')])
        self.assertNotEqual(icons[0][0].get('fill'), icons[1][0].get('fill'))

    def test_home_pairs_search_with_cadence_before_timeline(self):
        for name in ('site/template.html', 'site/reader.html'):
            page = (ROOT / name).read_text()
            self.assertIn('favicon.svg', page)
            self.assertIn('apple-touch-icon.png', page)
        template = (ROOT / 'site/template.html').read_text()
        self.assertEqual(template.count('{{stat_plate}}'), 1)
        self.assertLess(template.index('{{stat_plate}}'), template.index('{{model_timeline}}'))
        self.assertNotIn('assets/banner', template)
        self.assertIn('id="quick-query"', template)
        self.assertIn('data-mode="preview"', template)
        self.assertIn('{{home_filter}}', (ROOT / 'site/timeline.html').read_text())
        self.assertNotIn('timeline.json', (ROOT / 'scripts/build_pages.py').read_text())

    def test_generated_site_files_point_at_the_public_site(self):
        self.assertEqual(SITE_URL, 'https://unlinearity.github.io/AI-Frontier')
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            readers = {'pdfs/model.pdf': dict(markdown_path='abstracts/lab/model.md')}
            write_robots(output)
            write_sitemap(output, readers)
            write_not_found(output)
            robots = (output / 'robots.txt').read_text()
            self.assertIn(f'Sitemap: {SITE_URL}/sitemap.xml', robots)
            sitemap = (output / 'sitemap.xml').read_text()
            self.assertEqual(sitemap.count('<loc>'), 10)
            for location in (f'{SITE_URL}/', f'{SITE_URL}/cn/', f'{SITE_URL}/abstracts/lab/model.html',
                             f'{SITE_URL}/cn/abstracts/lab/model.html', f'{SITE_URL}/models.html', f'{SITE_URL}/cn/models.html', f'{SITE_URL}/reports.html', f'{SITE_URL}/cn/reports.html',
                             f'{SITE_URL}/milestones.html', f'{SITE_URL}/cn/milestones.html'):
                self.assertIn(f'<loc>{location}</loc>', sitemap)
            page = (output / '404.html').read_text()
            self.assertNotIn('__SITE__', page)
            self.assertIn(f'href="{SITE_URL}/"', page)
            self.assertIn(f'href="{SITE_URL}/cn/"', page)
            self.assertIn('noindex', page)

    def test_timeline_date_range_and_reader_meta_by_vendor_slug(self):
        timeline = [
            dict(vendor='google', model='LaMDA', release_date='2021-05-18', categories=['language'], report_slugs=[]),
            dict(vendor='nvidia', model='Cosmos 3', release_date='2026-05-31', categories=['world'], report_slugs=['shared']),
            dict(vendor='nvidia', model='Cosmos 3 Edge', release_date='2026-07-20', categories=['world'], report_slugs=['shared']),
            dict(vendor='openai', model='Other Model', release_date='2025-01-02', categories=['language'], report_slugs=['shared']),
        ]
        self.assertEqual(timeline_date_range(timeline), '2021 — 2026')
        meta = build_reader_meta(timeline, {'models': []}, {'models': []}, {})
        self.assertEqual(meta['nvidia:shared']['date'], '2026-05-31')
        self.assertEqual(
            meta['nvidia:shared']['releases'],
            [{'model': 'Cosmos 3', 'date': '2026-05-31'}, {'model': 'Cosmos 3 Edge', 'date': '2026-07-20'}],
        )
        self.assertEqual(
            meta['openai:shared']['releases'],
            [{'model': 'Other Model', 'date': '2025-01-02'}],
        )

    def test_timeline_tooltip_keeps_publisher_without_model_count(self):
        timeline_html = (ROOT / 'site/timeline.html').read_text()
        timeline_js = (ROOT / 'site/timeline.js').read_text()
        self.assertIn('id="timeline-tooltip-publisher"', timeline_html)
        self.assertNotIn('data-kin-label', timeline_html)
        self.assertNotIn('kinLabel', timeline_js)
        self.assertNotIn('vendorTotals', timeline_js)
        self.assertIn('{{footer_rights}}', (ROOT / 'site/template.html').read_text())

    def test_related_research_is_excluded_from_model_counts_and_renders_collapsible(self):
        research = json.loads((ROOT / 'related-research.json').read_text())['entries']
        coverage = json.loads((ROOT / 'model-coverage.json').read_text())
        history = json.loads((ROOT / 'model-history.json').read_text())
        sources = json.loads((ROOT / 'sources.json').read_text())
        timeline = timeline_models(coverage, history, sources, VENDORS)
        timeline_keys = {(item['vendor'], item['model'].casefold()) for item in timeline}

        self.assertTrue(research)
        for entry in research:
            self.assertIn(entry['kind'], RESEARCH_KINDS)
            self.assertTrue(entry['title'])
            self.assertTrue(entry['release_date'] or entry['source_url'])
            self.assertNotIn((entry['vendor'], entry['title'].casefold()), timeline_keys)

        self.assertEqual(related_research_section([], [], {}, {}, {}, {}, False, ''), '')
        labels = {entry['vendor']: entry['vendor'].upper() for entry in research}
        source_map = {(item['vendor'], item['slug']): item for item in sources}
        en_html = related_research_section(research[:2], [], source_map, {}, {}, labels, False, '')
        cn_html = related_research_section(research[:2], [], source_map, {}, {}, labels, True, '../')
        for html, heading in ((en_html, f'Related research &amp; methods ({2})'), (cn_html, f'相关研究与方法 ({2})')):
            self.assertIn('<details class="related-research">', html)
            self.assertIn(heading, html)
            self.assertIn('<li class="research-row">', html)
            self.assertIn('<span class="research-kind">', html)
            self.assertIn(research[0]['title'], html)
        self.assertIn('{{related_research}}', (ROOT / 'site/models.html').read_text())

    def test_repository_license_and_directory_notices_exist(self):
        self.assertIn('MIT License', (ROOT / 'LICENSE').read_text())
        for rel in ('NOTICE.md', 'reader-content/NOTICE.md', 'figures/NOTICE.md', 'abstracts/NOTICE.md'):
            text = (ROOT / rel).read_text()
            self.assertIn('unlinearity@gmail.com', text)
            self.assertIn('Rights+or+Takedown+Request', text)
            self.assertNotIn('.pdf)', text)

    def test_reader_keeps_sticky_header_and_hides_textfold_credit(self):
        css = (ROOT / 'site/style.css').read_text()
        self.assertNotIn('body:has(.reader) > header { position: relative;', css)
        self.assertIn('--reader-header-height', css)
        self.assertIn('top: var(--reader-header-height, 72px);', css)
        for rel in ('site/vendor/textfold/inline.css', 'site/vendor/textfold/site-overrides.css'):
            textfold_css = (ROOT / rel).read_text()
            self.assertIn('.madewith', textfold_css)
            self.assertIn('.local-fold-note', textfold_css)
            self.assertIn('display: none !important;', textfold_css)
        reader_js = (ROOT / 'site/vendor/textfold/reader.js').read_text()
        self.assertNotIn('local-fold-note', reader_js)
        self.assertNotIn('madewith', reader_js)

    def test_resolve_only_targets_and_assets_only_sync(self):
        readers = {
            'deepseek:deepseek-v4': {},
            'openai:shared': {},
            'meta:shared': {},
        }
        pages, reports = resolve_only_targets(['deepseek:deepseek-v4,home', 'openai/shared'], readers)
        self.assertEqual(pages, {'home'})
        self.assertEqual(reports, ['deepseek:deepseek-v4', 'openai:shared'])
        pages, reports = resolve_only_targets(['deepseek-v4', 'pages'], readers)
        self.assertEqual(pages, {'home', 'models', 'reports', 'milestones'})
        self.assertEqual(reports, ['deepseek:deepseek-v4'])
        with self.assertRaisesRegex(ValueError, 'Ambiguous slug'):
            resolve_only_targets(['shared'], readers)
        with self.assertRaisesRegex(ValueError, 'Unknown --only target'):
            resolve_only_targets(['nonexistent'], readers)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            build(output, assets_only=True)
            self.assertTrue((output / 'style.css').is_file())
            self.assertTrue((output / 'reader.js').is_file())
            self.assertTrue((output / 'assets/textfold/inline.css').is_file())
            self.assertTrue((output / 'assets/textfold/inline.js').is_file())
            self.assertTrue((output / 'assets/textfold/figure-touch.mjs').is_file())
            self.assertFalse((output / 'index.html').exists())
            with self.assertRaisesRegex(ValueError, '--assets-only'):
                build(output, assets_only=True, only=['home'])

    def test_image_loading_outline_and_card_tfd_prefetch_metadata(self):
        from build_pages import model_card
        for rel in ('site/vendor/textfold/inline.css', 'site/vendor/textfold/site-overrides.css'):
            css = (ROOT / rel).read_text()
            self.assertIn('.fig-img-wrap[data-img-state="loading"]', css)
            self.assertIn('.fig-slow', css)
            self.assertIn('outline: 1px solid var(--line);', css)
        model = {'model': 'Demo', 'vendor': 'openai', 'release_date': '2026-01-01', 'categories': ['language']}
        labels = {'openai': 'OpenAI'}
        with_tfd = model_card(model, 'abstracts/openai/demo.html', labels, set(), False, '',
                              {'abstracts/openai/demo.html': 'fold/openai/demo.tfd'})
        without_tfd = model_card(model, 'abstracts/openai/demo.html', labels, set(), True, '../', {})
        self.assertIn('data-tfd="fold/openai/demo.tfd"', with_tfd)
        self.assertNotIn('data-tfd=', without_tfd)

    def test_non_fulltext_remote_figure_reader_adds_preconnect(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            build(output, only=['agibot:go-3-preview'], assets_mode='locked', prune_unreferenced=True)
            for rel in ('abstracts/agibot/go-3-preview.html', 'cn/abstracts/agibot/go-3-preview.html'):
                html = (output / rel).read_text()
                self.assertIn('raw.githubusercontent.com', html)
                self.assertIn('<link rel="preconnect" href="https://raw.githubusercontent.com">', html)

    def test_semantic_table_cell_inline_math_and_currency_guard(self):
        from vendor.textfold.semantic import normalize
        html = (
            '<table><tr><td>Benchmark</td><td>Gemini</td><td>Pricing</td></tr>'
            '<tr><td>$0-shot\\ \\mathrm{CoT}^2$</td><td>$1079.0 \\pm 7.0$ and GPT-4 $^{3}$</td>'
            '<td>$1 per million input tokens and $3 per million output tokens</td></tr></table>'
        )
        out = normalize(html)
        self.assertIn('<math', out)
        self.assertIn('1079.0', out)
        self.assertIn('$1 per million input tokens and $3 per million output tokens', out)
        self.assertNotIn('$1079.0 \\pm 7.0$', out)


if __name__ == '__main__':
    unittest.main()
