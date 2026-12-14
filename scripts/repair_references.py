"""Restore or normalize '## References' sections across reader-content/*/fulltext.md.

Dry-run by default; pass --apply to write repairs. Preserves front matter,
embedded images, appendices, and trailing footnotes, and never alters body prose.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from arxiv_fulltext import (  # noqa: E402
    choose_main,
    expand_inputs,
    parse_bbl,
    parse_biblatex_bbl,
    read,
    render_bibliography_block,
    strip_comments,
    strip_wrappers,
    synthesized_bbl_from_bib,
)

INDEX = ROOT / 'reader-content/index.json'
MANIFEST = ROOT / 'arxiv-sources.json'

REF_HEADING_RX = re.compile(
    r'(?m)^#{1,4}\s+(?:\d+(?:\.\d+)*\.?\s+|[A-Z]\.\s+)?'
    r'(References|Bibliography|Works Cited|Literature Cited|参考文献|參考文獻)\s*$'
)
NONSTANDARD_REF_RX = re.compile(
    r'(?m)^(?:\*{1,2}|#{1,6}\s+)(?:\d+(?:\.\d+)*\.?\s+)?(References|Bibliography|参考文献)\*{0,2}\s*$',
    re.I,
)
IMAGE_EMBED_RX = re.compile(r'!\[[^\]]*\]\(images/[^)]+\)')
NUMERIC_CITE_RX = re.compile(r'(?:\\?\[)\d{1,3}(?:\s*[,;–-]\s*\d{1,3})*(?:\\?\])')

BIB_VENUE_RX = re.compile(
    r'(?:\b(?:19[5-9]\d|20[0-2]\d)\b|\bn\.d\.|\barXiv[:\s]|\bProceedings\b|\bConference on\b|\bIn\s+\*|\*arXiv\b|'
    r'\*Advances in\b|\*International\b|\bIEEE\b|\bICLR\b|\bICML\b|\bNeurIPS\b|\bCVPR\b|\bICCV\b|\bECCV\b|'
    r'\bACL\b|\bEMNLP\b|\bICRA\b|\bCoRL\b|\bpreprint\b|\bdoi:\s*10\.|\bWorkshop on\b|\bAccessed\b|\bSoftware\b|https?://)',
    re.I,
)
BIB_START_RX = re.compile(
    r'^(?:\[\d+\]\s+|\d+\.\s+)?'
    r'(?:[A-Za-z\u00c0-\u024f][A-Za-z0-9\u00c0-\u024f\-\'\u00a0\.]{0,32}'
    r'(?:[\s\u00a0]+[A-Za-z0-9\u00c0-\u024f\-\'\u00a0\.]{1,32}){0,6}'
    r'(?:,|:|\s+and\s+|\.\s))'
)
PANDOC_BIB_ARTIFACT_RX = re.compile(
    r'^(?:urlstyle|\d{1,4}|'
    r'(?:plus|minus)\s+\d+(?:\.\d+)?(?:mu|pt|em|ex)'
    r'(?:\s+(?:plus|minus)\s+\d+(?:\.\d+)?(?:mu|pt|em|ex))*|'
    r'\\newblock)$'
)
FOOTNOTE_DEF_RX = re.compile(r'^\[\^[^\]]+\]:')

_STOP_TOKENS = {
    'arxiv', 'preprint', 'proceedings', 'conference', 'international', 'journal',
    'workshop', 'https', 'http', 'github', 'team', 'pages', 'volume', 'number',
    'press', 'available', 'accessed', 'annual', 'symposium', 'transactions',
    'learning', 'models', 'model', 'language', 'neural', 'systems', 'system',
    'advances', 'information', 'processing', 'computer', 'vision', 'pattern',
    'recognition', 'computational', 'linguistics', 'association', 'technical',
    'report', 'card', 'index', 'blog', 'software', 'version', 'using', 'based',
    'towards', 'multimodal', 'reasoning', 'large', 'training', 'generation',
    'scaling', 'alignment', 'benchmark', 'evaluation', 'code', 'open', 'dataset',
    'research', 'survey', 'study',
}


def split_frontmatter(text: str) -> tuple[str, str]:
    if text.startswith('---\n') and '\n---\n' in text[4:]:
        idx = text.index('\n---\n', 4) + 5
        return text[:idx], text[idx:]
    return '', text


def has_numeric_citations(body: str) -> bool:
    for m in NUMERIC_CITE_RX.finditer(body):
        nums = [int(x) for x in re.findall(r'\d+', m.group(0))]
        if any(n >= 1 for n in nums) and not (len(nums) == 2 and nums[0] == 0 and nums[1] in (1, 100)):
            return True
    return False


def extract_source_bbl(source: dict) -> tuple[str | None, list[tuple[str, int, str]], bool]:
    sd = source.get('source_dir')
    if not sd:
        return None, [], False
    base = ROOT / sd
    if not base.is_dir():
        return None, [], False

    main_tex = choose_main(base, source.get('documentclass_tex_files') or [], source.get('slug', ''), source.get('arxiv_id', ''))
    bbl_candidates = []
    if main_tex:
        stem_bbl = base / f'{Path(main_tex).stem}.bbl'
        if stem_bbl.is_file():
            bbl_candidates.append(stem_bbl)
    bbl_candidates.extend(p for p in sorted(base.rglob('*.bbl')) if p not in bbl_candidates)
    for bbl_path in bbl_candidates:
        content = strip_wrappers(strip_comments(read(bbl_path)))
        items = parse_bbl(content)
        if items:
            m = re.search(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}', content, re.S)
            return (m.group(0) if m else f'\\begin{{thebibliography}}{{{len(items)}}}\n{content}\n\\end{{thebibliography}}'), items, True
        if '\\entry{' in content:
            synth_bl = parse_biblatex_bbl(content)
            if synth_bl:
                return synth_bl, parse_bbl(synth_bl), True

    tex_files = ([base / main_tex] if main_tex and (base / main_tex).is_file() else []) + sorted(base.rglob('*.tex'))
    seen_tex = set()
    for tf in tex_files:
        if tf in seen_tex:
            continue
        seen_tex.add(tf)
        raw = strip_comments(read(tf))
        if main_tex and tf == base / main_tex:
            raw = expand_inputs(raw, base)
        m = re.search(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}', raw, re.S)
        if m:
            items = parse_bbl(m.group(0))
            if items:
                return m.group(0), items, True

    # Pure-Python .bib fallback
    if main_tex and (base / main_tex).is_file():
        tex_all = expand_inputs(strip_comments(read(base / main_tex)), base)
    else:
        tex_all = '\n'.join(strip_comments(read(tf)) for tf in sorted(base.rglob('*.tex')))
    bib_names = []
    for bm in re.finditer(r'\\bibliography\s*\{([^}]*)\}', tex_all):
        bib_names.extend(n.strip() for n in bm.group(1).split(',') if n.strip())
    for am in re.finditer(r'\\addbibresource(?:\[[^\]]*\])?\{([^}]*)\}', tex_all):
        bib_names.append(Path(am.group(1).strip()).stem)
    cited_ordered, seen_k = [], set()
    for cm in re.finditer(r'\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}', tex_all):
        for k in cm.group(1).split(','):
            ks = k.strip()
            if ks and ks not in seen_k:
                seen_k.add(ks)
                cited_ordered.append(ks)
    synth = synthesized_bbl_from_bib(base, bib_names, cited_ordered)
    if synth:
        return synth, parse_bbl(synth), False
    return None, [], False


_PROSE_LEAD_RX = re.compile(
    r'^(?:\*\*|Figure\s+\d|Fig\.\s+\d|Table\s+\d|Section\s+\d|Appendix\s+[A-Z0-9]|'
    r'In\s+(?:this|the|our)\b|We\s+|The\s+(?:authors?|table|figure|model|results?)\b|'
    r'Note\s+that\b|As\s+shown\b|Acknowledgments?\b)',
    re.I,
)


def is_bib_para(p: str) -> bool:
    s = ' '.join(p.split())
    if len(s) < 15 or len(s) > 6500:
        return False
    if s.startswith(('#', '|', '>', '-', '*', '$$', '![', '[^', '<table', '<div', '\\(')):
        return False
    if _PROSE_LEAD_RX.match(s):
        return False
    if len(s) < 28 and not re.search(r'\b(?:19[5-9]\d|20[0-2]\d)\b\.?$', s):
        return False
    return bool(BIB_START_RX.match(s) and BIB_VENUE_RX.search(s))


def _extract_raw_bbl_items(bbl_block: str | None) -> list[str]:
    if not bbl_block:
        return []
    inner = re.sub(r'^\\begin\{thebibliography\}(?:\{[^{}]*\})?\s*', '', bbl_block.strip())
    inner = re.sub(r'\\end\{thebibliography\}\s*$', '', inner)
    chunks = re.split(r'\\bibitem\s*(?:\[[^\]]*\])?\s*\{[^}]*\}\s*', inner)
    return [c.strip() for c in chunks[1:] if c.strip()]


def _distinctive_tokens(text: str, is_tex: bool = False) -> set[str]:
    if is_tex:
        text = re.sub(r'\\(?:newblock|urlstyle\{[^}]*\}|natexlab\{[^}]*\})', ' ', text)
        text = re.sub(r'\\(?:emph|textbf|textit|textrm|textsc|text|url|href)\s*', ' ', text)
        text = re.sub(r'\\[A-Za-z@]+\*?', ' ', text)
    words = re.findall(r'[A-Za-z\u00c0-\u024f0-9]{4,}', text.lower())
    return {w for w in words if w not in _STOP_TOKENS and not re.fullmatch(r'(?:19|20)\d{2}', w)}


def _is_unsafe_span_para(p: str) -> bool:
    ps = p.strip()
    return (
        ps.startswith(('#', '|', '![', '[^', '<table', '<figure'))
        or bool(IMAGE_EMBED_RX.search(ps))
        or bool(FOOTNOTE_DEF_RX.match(ps))
    )


def _matches_item_tokens(p: str, item_toks: set[str], para_toks: set[str] | None = None) -> bool:
    if not item_toks or len(p) > 6500 or _is_unsafe_span_para(p):
        return False
    pt = para_toks if para_toks is not None else _distinctive_tokens(p, is_tex=False)
    overlap = len(item_toks & pt)
    return overlap >= 2 or (len(item_toks) == 1 and overlap == 1)


def _pull_back_artifacts(paras: list[str], start: int, floor: int) -> int:
    while start > floor and PANDOC_BIB_ARTIFACT_RX.match(paras[start - 1].strip()):
        start -= 1
    return start


def find_swallowed_bib_span(
    paras: list[str],
    expected_count: int,
    bbl_block: str | None = None,
    use_anchors: bool = True,
) -> tuple[int, int] | None:
    """Locate the contiguous swallowed bibliography paragraph run [start, end)."""
    raw_items = _extract_raw_bbl_items(bbl_block)
    item_tok_sets = [_distinctive_tokens(it, is_tex=True) for it in raw_items]
    flags = [is_bib_para(p) for p in paras]
    para_tok_cache: dict[int, set[str]] = {}

    def ptok(idx: int) -> set[str]:
        toks = para_tok_cache.get(idx)
        if toks is None:
            toks = _distinctive_tokens(paras[idx], is_tex=False)
            para_tok_cache[idx] = toks
        return toks

    def expand_adjacent(start: int, end: int, s_lo: int, e_lim: int) -> tuple[int, int]:
        while start > s_lo and not _is_unsafe_span_para(paras[start - 1]):
            if flags[start - 1]:
                start -= 1
            elif PANDOC_BIB_ARTIFACT_RX.match(paras[start - 1].strip()):
                # Pull in all leading Pandoc thebibliography header artifacts and then STOP:
                # prose above '10' / '100' / 'urlstyle' is acknowledgments/tables, never bib.
                start = _pull_back_artifacts(paras, start, s_lo)
                break
            elif (
                start - 2 >= s_lo
                and len(paras[start - 1]) < 450
                and not _PROSE_LEAD_RX.match(paras[start - 1].strip())
                and flags[start - 2]
                and not _is_unsafe_span_para(paras[start - 2])
                and (not item_tok_sets or any(_matches_item_tokens(paras[start - 1], t, ptok(start - 1)) for t in item_tok_sets))
            ):
                start -= 2
            else:
                break
        while end < e_lim and not _is_unsafe_span_para(paras[end]):
            if flags[end] or PANDOC_BIB_ARTIFACT_RX.match(paras[end].strip()):
                end += 1
            elif (
                end + 1 < e_lim
                and len(paras[end]) < 450
                and not _PROSE_LEAD_RX.match(paras[end].strip())
                and flags[end + 1]
                and not _is_unsafe_span_para(paras[end + 1])
            ):
                end += 2
            else:
                break
        start = _pull_back_artifacts(paras, start, s_lo)
        return start, end

    # Partition document into heading-delimited sections, trimming trailing footnotes
    sections: list[tuple[int, int]] = []
    sec_start = 0
    for idx, p in enumerate(paras):
        if p.lstrip().startswith('#'):
            if idx > sec_start:
                sections.append((sec_start, idx))
            sec_start = idx + 1
    if sec_start < len(paras):
        sections.append((sec_start, len(paras)))

    # 1. Primary path: .bbl-anchored boundary detection inside candidate sections (compiled .bbl only)
    if use_anchors and len(item_tok_sets) >= 3:
        best_anchored: tuple[int, int] | None = None
        best_score: tuple[int, int] | None = None
        for s_lo, s_hi in sections:
            e_lim = s_hi
            while e_lim > s_lo and FOOTNOTE_DEF_RX.match(paras[e_lim - 1].strip()):
                e_lim -= 1
            if e_lim - s_lo < 3:
                continue
            bib_hits = sum(1 for k in range(s_lo, e_lim) if flags[k])
            if bib_hits < 3:
                continue

            # Find start anchor matching items[0], else items[1] stepped back, else items[2]
            start_cand = None
            for offset in (0, 1, 2):
                tok = item_tok_sets[offset]
                if not tok:
                    continue
                for k in range(s_lo + offset, e_lim - 2):
                    if _is_unsafe_span_para(paras[k]) or _PROSE_LEAD_RX.match(paras[k].strip()):
                        continue
                    if not (flags[k] or offset > 0) and not re.search(r'(?:19[5-9]\d|20[0-2]\d|https?://|arXiv:)', paras[k]):
                        continue
                    if not _matches_item_tokens(paras[k], tok, ptok(k)):
                        continue
                    confirm = sum(1 for m in range(k + 1, min(e_lim, k + 6)) if flags[m])
                    if confirm >= 2:
                        cand = k
                        for _ in range(offset):
                            if cand - 1 >= s_lo and flags[cand - 1] and not _is_unsafe_span_para(paras[cand - 1]):
                                cand -= 1
                            else:
                                break
                        start_cand = cand
                        break
                if start_cand is not None:
                    break
            if start_cand is None:
                continue

            # Find end anchor scanning backwards from e_lim - 1
            end_cand = None
            n_items = len(item_tok_sets)
            for back_off in (0, 1, 2):
                tok = item_tok_sets[n_items - 1 - back_off]
                if not tok:
                    continue
                for k in range(e_lim - 1, start_cand + 1, -1):
                    ps = paras[k].strip()
                    if _is_unsafe_span_para(paras[k]) or _PROSE_LEAD_RX.match(ps) or ps.startswith(('-', '*', '>')):
                        continue
                    if not flags[k] and not re.search(r'(?:19[5-9]\d|20[0-2]\d|https?://|arXiv:)', ps):
                        continue
                    if not _matches_item_tokens(paras[k], tok, ptok(k)):
                        continue
                    if sum(1 for m in range(max(start_cand, k - 5), k) if flags[m]) < 2:
                        continue
                    cand = k + 1
                    for _ in range(back_off):
                        if cand < e_lim and flags[cand] and not _is_unsafe_span_para(paras[cand]):
                            cand += 1
                        else:
                            break
                    end_cand = cand
                    break
                if end_cand is not None:
                    break
            if end_cand is None or end_cand - start_cand < 3:
                continue

            start_cand, end_cand = expand_adjacent(start_cand, end_cand, s_lo, e_lim)

            span_slice = paras[start_cand:end_cand]
            if any(_is_unsafe_span_para(p) for p in span_slice):
                continue
            non_art = [idx for idx in range(start_cand, end_cand) if not PANDOC_BIB_ARTIFACT_RX.match(paras[idx].strip())]
            if not non_art:
                continue
            matched_cnt = sum(
                1 for idx in non_art
                if flags[idx] or any(_matches_item_tokens(paras[idx], itok, ptok(idx)) for itok in item_tok_sets)
            )
            if matched_cnt / len(non_art) < 0.60:
                continue

            score = (abs(len(non_art) - expected_count), -len(non_art))
            if best_score is None or score < best_score:
                best_score = score
                best_anchored = (start_cand, end_cand)

        if best_anchored is not None:
            return best_anchored

    # 2. Fallback: contiguous is_bib_para run allowing gaps up to 4 non-unsafe paragraphs, then boundary expand
    runs: list[tuple[int, int, int]] = []
    for s_lo, s_hi in sections:
        e_lim = s_hi
        while e_lim > s_lo and FOOTNOTE_DEF_RX.match(paras[e_lim - 1].strip()):
            e_lim -= 1
        i = s_lo
        while i < e_lim:
            if flags[i]:
                j = i
                cnt = 0
                while j < e_lim:
                    ps = paras[j].strip()
                    if _is_unsafe_span_para(paras[j]):
                        break
                    if flags[j]:
                        cnt += 1
                        j += 1
                    else:
                        ahead = next(
                            (k for k in range(j + 1, min(e_lim, j + 5))
                             if not _is_unsafe_span_para(paras[k]) and flags[k]),
                            None,
                        )
                        if ahead is not None and len(ps) < 6500 and all(not _is_unsafe_span_para(paras[m]) for m in range(j, ahead)):
                            j = ahead
                        else:
                            break
                if cnt >= 4:
                    start, end = expand_adjacent(i, j, s_lo, e_lim)
                    runs.append((cnt, start, end))
                i = max(j, i + 1)
            else:
                i += 1
    if not runs:
        return None
    if expected_count > 0:
        runs.sort(key=lambda r: (abs((r[2] - r[1]) - expected_count), -r[0]))
    else:
        runs.sort(key=lambda r: -r[0])
    _, start, end = runs[0]
    return start, end


def format_existing_bib_paras(paras: list[str], number_items: bool) -> str:
    cleaned = [p.strip() for p in paras if p.strip() and not PANDOC_BIB_ARTIFACT_RX.match(p.strip())]
    out = []
    for idx, p in enumerate(cleaned, 1):
        if number_items and not re.match(r'^(?:\[\d+\]|\d+\.)\s+', p):
            out.append(f'[{idx}] {p}')
        else:
            out.append(p)
    return '## References\n\n' + '\n\n'.join(out)


def insert_before_trailing_footnotes(body: str, ref_section: str) -> str:
    paras = re.split(r'\n[ \t]*\n', body.strip())
    cut = len(paras)
    while cut > 0 and FOOTNOTE_DEF_RX.match(paras[cut - 1].strip()):
        cut -= 1
    head = '\n\n'.join(paras[:cut]).strip()
    tail = '\n\n'.join(paras[cut:]).strip()
    parts = [p for p in (head, ref_section.strip(), tail) if p]
    return '\n\n'.join(parts) + '\n'


def repair_document(record: dict, source: dict | None, apply: bool) -> str:
    path = ROOT / record['document_path']
    original = path.read_text(encoding='utf-8', errors='replace')
    front, body = split_frontmatter(original)
    orig_images = len(IMAGE_EMBED_RX.findall(body))

    # Case 1: already has a standard References heading
    if REF_HEADING_RX.search(body):
        return 'already_headed'

    # Case 2: normalize non-standard References headings (e.g., **References**)
    if NONSTANDARD_REF_RX.search(body):
        new_body = NONSTANDARD_REF_RX.sub(lambda m: '## 参考文献' if '参考' in m.group(1) else '## References', body, count=1)
        if apply and new_body != body:
            assert len(IMAGE_EMBED_RX.findall(new_body)) == orig_images
            path.write_text(front + new_body, encoding='utf-8')
        return 'normalized_heading'

    if record.get('origin') != 'arxiv' or not source:
        return 'skipped_no_source'

    bbl_block, items, is_compiled_bbl = extract_source_bbl(source)
    if not bbl_block or not items:
        return 'no_bib_in_source'

    numeric = has_numeric_citations(body)
    paras = [p for p in re.split(r'\n[ \t]*\n', body.strip()) if p.strip()]
    span = find_swallowed_bib_span(paras, len(items), bbl_block, use_anchors=is_compiled_bbl)

    if span is not None:
        start, end = span
        span_paras = [p for p in paras[start:end] if p.strip() and not PANDOC_BIB_ARTIFACT_RX.match(p.strip())]
        # If swallowed paragraphs come from an unsorted .bib fallback or match .bbl count closely,
        # preserve the document's existing bibliography order & text and inject heading + [N].
        if (not is_compiled_bbl and len(span_paras) >= 4) or (abs(len(span_paras) - len(items)) <= 2 and len(span_paras) >= 3):
            ref_section = format_existing_bib_paras(paras[start:end], numeric)
            mode = 'headed_swallowed_1to1'
        else:
            rendered = render_bibliography_block(bbl_block, ROOT / source['source_dir'])
            if not rendered:
                return 'pandoc_bib_failed'
            if not numeric:
                rendered = re.sub(r'(?m)^\[\d+\]\s+', '', rendered)
            ref_section = rendered
            mode = 'replaced_swallowed_from_bbl'
        new_paras = paras[:start] + [ref_section] + paras[end:]
        new_body = '\n\n'.join(new_paras).strip() + '\n'
    else:
        rendered = render_bibliography_block(bbl_block, ROOT / source['source_dir'])
        if not rendered:
            return 'pandoc_bib_failed'
        if not numeric:
            rendered = re.sub(r'(?m)^\[\d+\]\s+', '', rendered)
        new_body = insert_before_trailing_footnotes(body, rendered)
        mode = 'appended_missing_from_source'

    if len(IMAGE_EMBED_RX.findall(new_body)) != orig_images:
        raise ValueError(f'Image count changed in {record["id"]}: {orig_images} -> {len(IMAGE_EMBED_RX.findall(new_body))}')

    if apply and new_body != body:
        path.write_text(front + new_body, encoding='utf-8')
    return mode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()

    rc_docs = json.loads(INDEX.read_text(encoding='utf-8'))['reports']
    ax_by_id = {s['id']: s for s in json.loads(MANIFEST.read_text(encoding='utf-8'))['sources']}
    counts: dict[str, int] = {}
    processed = 0
    for rec in rc_docs:
        if args.limit and processed >= args.limit:
            break
        processed += 1
        status = repair_document(rec, ax_by_id.get(rec['id']), args.apply)
        counts[status] = counts.get(status, 0) + 1
    print(('APPLIED:' if args.apply else 'DRY-RUN:'), json.dumps(counts, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
