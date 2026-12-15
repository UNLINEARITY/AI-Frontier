"""Offline unit tests for scripts/plan_asset_migration.py (Gate 2)."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

import test_asset_lock as helper  # noqa: E402
from asset_lock import load_lock, resolve_report_urls  # noqa: E402
from plan_asset_migration import (  # noqa: E402
    load_manifest,
    plan_migration,
    validate_manifest_v2,
)


def _setup_v1_manifest(root: Path, record_a: dict, bytes_a: bytes, revision: str) -> tuple[Path, Path]:
    """Create a v1 manifest + assets lock matching one already-published pilot use."""
    mark_bytes = helper.webp_bytes(64, 64, 'teal')
    mark_sha = hashlib.sha256(mark_bytes).hexdigest()
    mark_rel = f'objects/sha256/{mark_sha[:2]}/{mark_sha}.webp'

    assets_repo = root / 'assets-repo'
    (assets_repo / mark_rel).parent.mkdir(parents=True, exist_ok=True)
    (assets_repo / mark_rel).write_bytes(mark_bytes)

    img_a = record_a['images'][0]
    sha_a = img_a['sha256']
    rel_a = f'objects/sha256/{sha_a[:2]}/{sha_a}.webp'
    (assets_repo / rel_a).parent.mkdir(parents=True, exist_ok=True)
    (assets_repo / rel_a).write_bytes(bytes_a)

    manifest_v1 = {
        'schema_version': 1,
        'assets': {
            'pilot/brand-mark': {
                'path': mark_rel,
                'sha256': mark_sha,
                'bytes': len(mark_bytes),
                'media_type': 'image/webp',
                'width': 64,
                'height': 64,
                'source': 'https://example.org/mark.png',
            },
            f'{record_a["id"]}/figure-1': {
                'path': rel_a,
                'sha256': sha_a,
                'bytes': len(bytes_a),
                'media_type': 'image/webp',
                'width': img_a['width'],
                'height': img_a['height'],
                'source': record_a['source_url'],
                'source_page': f'{record_a["source_url"]}#page=2',
                'figure': '1',
                'authors': ['Alice Researcher', 'Bob Engineer'],
                'title': record_a['title'],
                'license': 'CC-BY-4.0',
                'license_url': 'https://creativecommons.org/licenses/by/4.0/',
                'source_sha256': img_a['source_sha256'],
                'changes': 'Rendered from PDF and encoded as WebP.',
            },
        },
    }
    manifest_path = assets_repo / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest_v1, indent=2), encoding='utf-8')

    entry_a = helper.locked_entry(
        img_a, bytes_a,
        license_code='CC-BY-4.0',
        use_id=f'{record_a["id"]}/figure-1',
        revision=revision,
    )
    lock_path = helper.write_lock_file(root, {record_a['id']: {img_a['site_path']: entry_a}})
    return manifest_path, lock_path


class AssetPlannerTests(unittest.TestCase):
    def test_v1_compat_cross_license_orphan_exclusion_and_idempotency(self):
        shared_bytes = helper.webp_bytes(160, 100, 'navy')
        unique_bytes = helper.webp_bytes(180, 90, 'forestgreen')
        orphan_bytes = helper.webp_bytes(70, 70, 'crimson')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = helper.make_fixture(root, [
                {
                    'id': 'alpha:paper-a',
                    'title': 'Paper A (Pilot)',
                    'source_pdf': 'pdfs/alpha/paper-a--arxiv-v1.pdf',
                    'source_url': 'https://arxiv.org/abs/2401.00001v1',
                    'images': [('fig1.webp', shared_bytes)],
                    'body': '# Paper A\n\nBody.\n\n![Figure 1](images/fig1.webp)\n',
                },
                {
                    'id': 'beta:paper-b',
                    'title': 'Paper B (Shared Bytes, Non-Exclusive)',
                    'source_pdf': 'pdfs/beta/paper-b--arxiv-v1.pdf',
                    'source_url': 'https://arxiv.org/abs/2401.00002v1',
                    'images': [('fig_shared.webp', shared_bytes), ('orphan.webp', orphan_bytes)],
                    'body': '# Paper B\n\nBody.\n\n![Figure 1](images/fig_shared.webp)\n',
                },
                {
                    'id': 'gamma:paper-c',
                    'title': 'Paper C (Unrecorded Publisher License)',
                    'source_pdf': 'pdfs/gamma/paper-c.pdf',
                    'source_url': 'https://example.org/paper-c',
                    'images': [('diagram.webp', unique_bytes)],
                    'body': '# Paper C\n\nBody.\n\n![Diagram](images/diagram.webp)\n',
                },
            ])
            records = fixture['records']
            arxiv_payload = {
                'schema_version': 1,
                'sources': [
                    {
                        'id': 'alpha:paper-a',
                        'catalog_pdf': records['alpha:paper-a']['source_pdf'],
                        'catalog_sha256': records['alpha:paper-a']['source_sha256'],
                        'abs_url': 'https://arxiv.org/abs/2401.00001v1',
                        'license': 'by/4.0',
                    },
                    {
                        'id': 'beta:paper-b',
                        'catalog_pdf': records['beta:paper-b']['source_pdf'],
                        'catalog_sha256': records['beta:paper-b']['source_sha256'],
                        'abs_url': 'https://arxiv.org/abs/2401.00002v1',
                        'license': 'nonexclusive-distrib/1.0',
                    },
                ],
            }
            (root / 'arxiv-sources.json').write_text(json.dumps(arxiv_payload), encoding='utf-8')
            inv_payload = {
                'reader_content': {
                    'documents': [
                        {'id': 'alpha:paper-a', 'recorded_license': 'arxiv:by/4.0'},
                        {'id': 'beta:paper-b', 'recorded_license': 'arxiv:nonexclusive-distrib/1.0'},
                        {'id': 'gamma:paper-c', 'recorded_license': 'publisher:unrecorded'},
                    ]
                }
            }
            inv_path = root / 'docs/license-inventory.json'
            inv_path.parent.mkdir(parents=True, exist_ok=True)
            inv_path.write_text(json.dumps(inv_payload), encoding='utf-8')

            manifest_v1_path, lock_v1_path = _setup_v1_manifest(
                root, records['alpha:paper-a'], shared_bytes, helper.REVISION
            )
            adapted = load_manifest(manifest_v1_path)
            self.assertIn('pilot/brand-mark', adapted['fixtures'])
            self.assertIn('alpha:paper-a/figure-1', adapted['uses'])

            stage_dir = root / 'staging'
            out_dir = root / 'plan-out'
            res1 = plan_migration(
                root,
                scope='all-active',
                existing_manifest_path=manifest_v1_path,
                existing_lock_path=lock_v1_path,
                inventory_path=inv_path,
                output_dir=out_dir,
                stage_dir=stage_dir,
            )
            summary1 = res1['summary']
            manifest = res1['manifest']
            self.assertEqual(summary1['uses_selected'], 3)
            self.assertEqual(summary1['unreferenced_count'], 1)
            self.assertEqual(summary1['unresolved_count'], 0)
            self.assertIn('pilot/brand-mark', manifest['fixtures'])

            # Local orphan must NEVER be deleted from reader-content, and must be excluded from staging/lock.
            orphan_local = root / records['beta:paper-b']['images'][1]['path']
            self.assertTrue(orphan_local.is_file())
            self.assertEqual(res1['unreferenced'][0]['site_path'], records['beta:paper-b']['images'][1]['site_path'])

            # Shared SHA-256 across different licenses: 1 shared physical object, 2 separate uses & licenses.
            shared_sha = hashlib.sha256(shared_bytes).hexdigest()
            self.assertIn(shared_sha, manifest['objects'])
            use_a = manifest['uses']['alpha:paper-a/figure-1']
            use_b_key = 'beta:paper-b@arxiv-v1:fig_shared.webp'
            use_b = manifest['uses'][use_b_key]
            self.assertEqual(use_a['sha256'], shared_sha)
            self.assertEqual(use_b['sha256'], shared_sha)
            self.assertEqual(use_a['effective_license'], 'CC-BY-4.0')
            self.assertEqual(use_a['copyright_review_status'], 'approved')
            self.assertEqual(use_b['effective_license'], 'arXiv-nonexclusive-distrib-1.0')
            self.assertEqual(use_b['copyright_review_status'], 'pending_future_audit')
            self.assertEqual(manifest['papers'][use_a['paper']]['authors'], ['Alice Researcher', 'Bob Engineer'])

            # Unrecorded license stays factual, never fabricated.
            use_c = manifest['uses']['gamma:paper-c@arxiv-v1:diagram.webp']
            self.assertEqual(use_c['effective_license'], 'unrecorded')
            self.assertEqual(use_c['license_url'], '')

            # Candidate lock preserves real revision on pilot and resolves all 3 active reports.
            cand_lock_path = out_dir / 'assets-lock.candidate.json'
            loaded_lock = load_lock(cand_lock_path)
            self.assertEqual(
                loaded_lock['entries']['alpha:paper-a'][records['alpha:paper-a']['images'][0]['site_path']]['revision'],
                helper.REVISION,
            )
            self.assertEqual(
                loaded_lock['entries']['beta:paper-b'][records['beta:paper-b']['images'][0]['site_path']]['revision'],
                '0' * 40,
            )
            for rid, rec in records.items():
                self.assertEqual(len(resolve_report_urls(root, rec, loaded_lock)), 1, rid)

            # Locked build + check_project validate passes with prune_unreferenced=True.
            site = helper.build_site(fixture, root / 'site-locked', assets_lock=loaded_lock, prune_unreferenced=True)
            self.assertFalse((site / records['beta:paper-b']['images'][1]['site_path']).exists())
            self.assertEqual(
                helper.validate_site(
                    root, site, assets_mode='locked', assets_lock=cand_lock_path, prune_unreferenced=True
                ),
                [],
            )

            # Second identical run against staging & updated manifest/lock must be strictly idempotent.
            manifest_bytes_1 = (stage_dir / 'manifest.json').read_bytes()
            lock_bytes_1 = cand_lock_path.read_bytes()
            res2 = plan_migration(
                root,
                scope='all-active',
                existing_manifest_path=stage_dir / 'manifest.json',
                existing_lock_path=cand_lock_path,
                inventory_path=inv_path,
                output_dir=out_dir,
                stage_dir=stage_dir,
            )
            self.assertEqual(res2['summary']['idempotency']['added_objects'], 0)
            self.assertEqual(res2['summary']['idempotency']['changed_uses'], 0)
            self.assertEqual((stage_dir / 'manifest.json').read_bytes(), manifest_bytes_1)
            self.assertEqual(cand_lock_path.read_bytes(), lock_bytes_1)

    def test_sharding_spillover_and_v2_validation_errors(self):
        img1 = helper.webp_bytes(320, 240, 'darkorchid')
        img2 = helper.webp_bytes(330, 250, 'goldenrod')
        img3 = helper.webp_bytes(340, 260, 'cadetblue')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = helper.make_fixture(root, [
                {
                    'id': 'alpha:paper-a',
                    'title': 'Paper A',
                    'source_pdf': 'pdfs/alpha/paper-a--arxiv-v1.pdf',
                    'source_url': 'https://arxiv.org/abs/2402.00001v1',
                    'images': [('a.webp', img1)],
                    'body': '# A\n\n![A](images/a.webp)\n',
                },
                {
                    'id': 'beta:paper-b',
                    'title': 'Paper B',
                    'source_pdf': 'pdfs/beta/paper-b--arxiv-v1.pdf',
                    'source_url': 'https://arxiv.org/abs/2402.00002v1',
                    'images': [('b.webp', img2), ('c.webp', img3)],
                    'body': '# B\n\n![B](images/b.webp)\n\n![C](images/c.webp)\n',
                },
            ])
            manifest_v1_path, lock_v1_path = _setup_v1_manifest(
                root, fixture['records']['alpha:paper-a'], img1, helper.REVISION
            )
            # Tiny shard limit forces img2/img3 onto assets-02 while keeping img1 pinned on assets-01.
            tight_mib = (len(img1) + 120) / (1024 * 1024)
            stage_dir = root / 'staging'
            out_dir = root / 'plan-out'
            res = plan_migration(
                root,
                scope='all-active',
                existing_manifest_path=manifest_v1_path,
                existing_lock_path=lock_v1_path,
                output_dir=out_dir,
                stage_dir=stage_dir,
                max_shard_mib=tight_mib,
            )
            shards = res['summary']['shards']
            self.assertIn('assets-01', shards)
            self.assertIn('assets-02', shards)
            self.assertTrue((stage_dir / 'manifest.json').is_file())
            self.assertTrue((root / 'staging-02/manifest.json').is_file())
            loaded_lock = load_lock(out_dir / 'assets-lock.candidate.json')
            self.assertEqual(set(loaded_lock['providers']), {'assets-01', 'assets-02'})
            self.assertEqual(
                loaded_lock['entries']['alpha:paper-a'][fixture['records']['alpha:paper-a']['images'][0]['site_path']]['provider'],
                'assets-01',
            )

            # Manifest validator rejects dangling joins and local path leaks.
            bad_manifest = json.loads(json.dumps(res['manifest']))
            first_use = next(iter(bad_manifest['uses'].values()))
            first_use['paper'] = 'missing:paper'
            with self.assertRaisesRegex(ValueError, 'Dangling paper'):
                validate_manifest_v2(bad_manifest)

            leaked_manifest = json.loads(json.dumps(res['manifest']))
            first_paper = next(iter(leaked_manifest['papers'].values()))
            first_paper['title'] = 'reader-content/secret/fulltext.md'
            with self.assertRaisesRegex(ValueError, 'local path leak'):
                validate_manifest_v2(leaked_manifest)

            # Slugs ending in 'ocr' and official https://.../pdfs/ URLs are legitimate public metadata.
            safe_manifest = json.loads(json.dumps(res['manifest']))
            safe_paper_key = next(iter(safe_manifest['papers']))
            safe_manifest['papers'][safe_paper_key]['source_url'] = 'https://docs.example.org/pdfs/report.pdf'
            first_use_key = next(iter(safe_manifest['uses']))
            safe_manifest['uses'][first_use_key]['site_path'] = (
                'assets/textfold-images/tencent/hunyuan-ocr/demo.webp'
            )
            validate_manifest_v2(safe_manifest)

    def test_include_figures_and_v2_shared_source_sha_no_aliasing(self):
        from asset_lock import load_figures_lock

        img_t1 = helper.webp_bytes(200, 100, 'teal')
        img_t2 = helper.webp_bytes(220, 120, 'maroon')
        fig_png = helper.png_bytes(320, 160, 'navy')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = helper.make_fixture(root, [
                {
                    'id': 'alpha:paper-a',
                    'title': 'Paper A',
                    'source_pdf': 'pdfs/alpha/paper-a--arxiv-v1.pdf',
                    'source_url': 'https://arxiv.org/abs/2402.00001v1',
                    'images': [('table-1.webp', img_t1), ('table-2.webp', img_t2)],
                    'body': '# A\n\n![T1](images/table-1.webp)\n\n![T2](images/table-2.webp)\n',
                },
            ])
            # Force both table images to share the PDF's source_sha256, as recovered OCR tables do.
            rec = fixture['records']['alpha:paper-a']
            shared_src_sha = rec['source_sha256']
            for img in rec['images']:
                img['source_sha256'] = shared_src_sha
            (root / 'reader-content/index.json').write_text(
                json.dumps({'schema_version': 1, 'reports': [rec]}), encoding='utf-8'
            )
            # Add a curated figure PNG on a second summary-only report.
            fig_rel = 'figures/beta/sum/figure-01.png'
            (root / fig_rel).parent.mkdir(parents=True, exist_ok=True)
            (root / fig_rel).write_bytes(fig_png)
            sum_pdf_sha = helper.sha_hex(b'pdf:beta:sum')
            fig_sha = hashlib.sha256(fig_png).hexdigest()
            ab = json.loads((root / 'abstracts/index.json').read_text())
            ab['reports'].append({
                'id': 'beta:sum', 'vendor': 'beta', 'title': 'Beta Sum',
                'source_pdf': 'pdfs/beta/sum.pdf', 'source_sha256': sum_pdf_sha,
                'source_url': 'https://example.org/sum', 'markdown_path': 'abstracts/beta/sum.md',
            })
            (root / 'abstracts/index.json').write_text(json.dumps(ab), encoding='utf-8')
            fi = json.loads((root / 'figures/index.json').read_text())
            fi['reports'].append({
                'id': 'beta:sum', 'vendor': 'beta', 'title': 'Beta Sum',
                'source_pdf': 'pdfs/beta/sum.pdf', 'source_sha256': sum_pdf_sha,
                'source_url': 'https://example.org/sum',
                'figures': [{
                    'png_path': fig_rel, 'png_sha256': fig_sha,
                    'png_size': [320, 160], 'figure_number': 1, 'page': 1,
                }],
            })
            (root / 'figures/index.json').write_text(json.dumps(fi), encoding='utf-8')

            out_dir = root / 'plan-out'
            stage_dir = root / 'staging'
            res1 = plan_migration(
                root, scope='all-active', include_figures=True,
                output_dir=out_dir, stage_dir=stage_dir,
            )
            self.assertEqual(res1['summary']['unresolved_count'], 0)
            fig_lock = load_figures_lock(out_dir / 'figures-assets-lock.candidate.json')
            self.assertIn('preview', fig_lock['entries']['beta:sum'][fig_rel])

            # Second run against the emitted v2 manifest must not alias table-1/table-2 use_ids.
            res2 = plan_migration(
                root, scope='all-active', include_figures=True,
                existing_manifest_path=stage_dir / 'manifest.json',
                output_dir=root / 'plan-out-2', stage_dir=stage_dir,
            )
            self.assertEqual(res2['summary']['idempotency']['added_objects'], 0)
            self.assertEqual(res2['summary']['idempotency']['changed_uses'], 0)


if __name__ == '__main__':
    unittest.main()
