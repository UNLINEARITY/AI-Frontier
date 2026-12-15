"""Build a reader document from its editable fulltext.md.

This is the site-build half of the two-phase pipeline: it needs only the
committed Markdown, the committed ``images/`` directory and the package index —
never the OCR workspace, the PDFs, Pillow or PyMuPDF. The Markdown is parsed
exactly as exported (``scripts/export_fulltext.py`` normalizes and repairs at
export time), so a contributor's edits reach the reader unchanged.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textfold_sources import UPSTREAM, checksum, local_ladder  # noqa: E402
from vendor.textfold import markdown, semantic  # noqa: E402
from vendor.textfold.parse import parse  # noqa: E402

IMAGE_REFERENCE = re.compile(r'^images/([A-Za-z0-9][A-Za-z0-9._-]*)$')


def read_fulltext(path):
    """(front matter fields, Markdown body) for one fulltext.md."""
    text = Path(path).read_text(encoding='utf-8')
    if not text.startswith('---\n'):
        raise ValueError(f'fulltext.md is missing its front matter: {path}')
    end = text.index('\n---\n', 4)
    fields = {}
    for line in text[4:end].splitlines():
        match = re.match(r'^([A-Za-z_][\w-]*)\s*:\s*(.*)$', line)
        if match:
            fields[match[1].lower()] = match[2].strip()
    return fields, text[end + 5:]


def image_resolver(folder, record, *, allow_missing_site_paths=None):
    """images/<name>.webp -> the site path the reader publishes, with package checks.

    Images registered in the package index keep their checksum gate whenever
    present on disk; absent registered images are permitted only when explicitly
    backed by an external locked URL. Nothing outside images/ is accepted.
    """
    vendor, slug = record['id'].split(':', 1)
    registered = {Path(asset['path']).name: asset['sha256'] for asset in record.get('images', [])}
    allowed_missing = set(allow_missing_site_paths or ())

    def resolve(src):
        reference = IMAGE_REFERENCE.match(src)
        if not reference:
            raise ValueError(f'Image reference outside images/: {src}')
        name = reference[1]
        site_path = f'assets/textfold-images/{vendor}/{slug}/{name}'
        target = folder / 'images' / name
        if target.is_file():
            if name in registered and checksum(target) != registered[name]:
                raise ValueError(f'Image checksum mismatch: {src}')
        elif not (name in registered and site_path in allowed_missing):
            raise ValueError(f'Image missing from package: {src}')
        return site_path

    return resolve


def build_document(record, path, *, image_urls=None, allow_missing_site_paths=None):
    """The complete reader document for one fulltext.md, as write_static_reader expects."""
    folder = Path(path).parent
    fields, body = read_fulltext(path)
    if fields.get('id') and fields['id'] != record['id']:
        raise ValueError(f"front matter id does not match the package: {fields['id']}")
    source_html, _ = markdown.to_html(body)
    # The title comes from the package index, not the Markdown: exactly the
    # export pipeline's behaviour, where take_title's title return is discarded
    # and only the document's single H1 is lifted out of the body.
    _, source_html = markdown.take_title(source_html, {}, path.name)
    # Use the exported dimensions. A late image must not move the passage
    # being read, even if the user opened a section before the image arrived.
    dimensions = {a['site_path']: (a['width'], a['height']) for a in record.get('images', [])
                  if a.get('site_path') and a.get('width') and a.get('height')}
    # Optional, pre-verified URLs are keyed by site path and apply only to indexed
    # images in this document. When local bytes exist on disk they are always
    # verified first so a tampered file cannot be hidden behind a remote URL.
    overrides = {}
    if image_urls:
        registered = {a['site_path']: a for a in record.get('images', []) if a.get('site_path')}
        for site_path, url in image_urls.items():
            if site_path not in registered:
                raise ValueError(f'Unknown image site_path for {record["id"]}: {site_path}')
            overrides[site_path] = url
            if site_path in dimensions:
                dimensions[url] = dimensions[site_path]

    resolve_local = image_resolver(
        folder, record,
        allow_missing_site_paths=set(overrides) | set(allow_missing_site_paths or ()),
    )

    referenced_local_images = []

    def resolve_image(src):
        local = resolve_local(src)
        if local not in referenced_local_images:
            referenced_local_images.append(local)
        return overrides.get(local, local)

    normalized = semantic.normalize(source_html, resolve_img=resolve_image, image_sizes=dimensions)
    meta = dict(record['doc_meta'])
    meta['id'] = record['id']
    meta['source'] = {'kind': 'markdown', 'name': path.name}
    doc = parse(normalized, meta)
    for unit in doc['units'].values():
        unit['lad'] = local_ladder(unit)
    provenance = {'upstream': UPSTREAM, 'ai_generated': False, 'model': None,
                  'method': 'local-first-sentence', 'source_sha256': record['source_sha256']}
    if fields.get('arxiv_id'):
        # The text comes from the authors' LaTeX submission, converted with pandoc; the PDF checksum still binds the
        # catalog entry and the e-print checksum binds the source that was converted.
        provenance.update({
            'method': 'pandoc-latex', 'arxiv_id': fields['arxiv_id'], 'arxiv_version': fields.get('arxiv_version', ''),
            'arxiv_main_tex': fields.get('arxiv_main_tex', ''), 'arxiv_eprint_sha256': fields.get('arxiv_eprint_sha256', '')})
    else:
        provenance['ocr_sha256'] = fields.get('ocr_sha256', '') or record.get('ocr_sha256', '')
    doc['provenance'] = provenance
    # Referenced local site paths, in first-seen order, so the site build knows
    # which package images still need local copies. textfold_static only
    # serializes _READER_KEYS, so this never bloats the published .tfd.
    doc['local_images'] = referenced_local_images
    return doc
