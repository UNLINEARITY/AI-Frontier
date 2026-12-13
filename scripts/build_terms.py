"""Build the AI Frontier technical terminology index, dynamic word-cloud contract and reports.

Zero-dependency (Python stdlib only) and byte-for-byte deterministic:

- ``terms/glossary.json`` is the single hand-maintained authoritative dictionary (bilingual
  display labels kept separate from matching aliases ``aliases_ci`` / ``aliases_cs`` /
  ``aliases_zh``, declarative ``exclude_phrases``, orthogonal layers and 2022-2026 lineages).
- ``scripts/build_terms.py`` compiles aliases into an O(N) Unicode-aware longest-match token
  trie (plus longest-match CJK phrase scanner) and rebuilds all derived outputs in ~2 seconds.
- Published outputs under ``terms/`` (all share one deterministic ``data_version`` fingerprint):
    - ``terms/wordcloud.json``    : compact interactive entry (~270 KB raw; meta + terms + full
                                    per-doc sparse term vectors + presets; no index/glossary needed)
    - ``terms/documents.json``    : lazy-loaded document directory (title, verified Pages routes,
                                    official URLs, date precision, source carrier, text scope)
    - ``terms/term-details.json`` : lazy-loaded term detail drawer (definitions, aliases, stratified
                                    all/fulltext/non_fulltext stats, co-occurrences, lineages)
    - ``terms/index.json``        : full audit & offline knowledge-mining bundle
    - ``terms/REPORT.md`` / ``terms/REPORT_CN.md`` : bilingual analysis & stratified audit reports

Usage:
    python scripts/build_terms.py                 # regenerate all derived files under terms/
    python scripts/build_terms.py --check         # read-only validation & freshness check
    python scripts/build_terms.py --discover-new  # print uncataloged candidates (never writes)
"""
import argparse
import ast
import collections
import csv
import datetime
from fractions import Fraction
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_groups import CATEGORY_GROUPS, model_groups  # noqa: E402

TERMS_DIR = ROOT / 'terms'
GLOSSARY_PATH = TERMS_DIR / 'glossary.json'
REPORT_DATES_PATH = TERMS_DIR / 'report-dates.json'
WORDCLOUD_PATH = TERMS_DIR / 'wordcloud.json'
DOCUMENTS_PATH = TERMS_DIR / 'documents.json'
TERM_DETAILS_PATH = TERMS_DIR / 'term-details.json'
INDEX_PATH = TERMS_DIR / 'index.json'
REPORT_EN_PATH = TERMS_DIR / 'REPORT.md'
REPORT_CN_PATH = TERMS_DIR / 'REPORT_CN.md'

SCHEMA_VERSION = 2

# Centralized, configurable analysis definitions (also embedded verbatim in meta).
ERAS = (
    {'id': 'early', 'label_en': '2022–2023', 'label_zh': '2022–2023', 'start_year': 2022, 'end_year': 2023},
    {'id': 'mid',   'label_en': '2024',      'label_zh': '2024',      'start_year': 2024, 'end_year': 2024},
    {'id': 'late',  'label_en': '2025+',     'label_zh': '2025+',     'start_year': 2025, 'end_year': None},
)

DEFAULT_THRESHOLDS = {
    'name': 'default',
    'min_period_n': 10,
    'min_support_df': 5,
    'min_change_pp': 3.0,
    'min_net_change_pp': 3.0,
    'emerging_prior_max_rate': 0.02,
    'high_frequency_rate': 0.10,
    'fulltext_skew_pp': 10.0,
    'rationale_en': (
        'Requires >=10 dated documents per era so percentages are not dominated by 1-2 papers, '
        '>=5 total dated mentioning documents across the three eras, <2% in both early and mid eras '
        'for the dedicated emerging class, and >=3.0 percentage points (exact rational comparison, '
        'inclusive) for a step or net shift to count as an effective change.'
    ),
    'rationale_zh': (
        '要求每个分期至少 10 篇有日期文档以避免极小分母噪声，三期合计至少 5 篇命中文档支持，'
        '早期与中期提及率均 <2% 且近期有效跃升归为独立的“近期兴起”，'
        '且步进或首尾变化达到 ≥3.0 个百分点（精确有理数比较、含等号）才计为有效变化。'
    ),
}

STRICT_THRESHOLDS = {
    'name': 'strict',
    'min_period_n': 15,
    'min_support_df': 10,
    'min_change_pp': 5.0,
    'min_net_change_pp': 5.0,
    'emerging_prior_max_rate': 0.02,
    'high_frequency_rate': 0.10,
    'fulltext_skew_pp': 10.0,
}

TREND_CLASS_LABELS = {
    'missing_period':      ('Missing period',      '缺少分期',   '—'),
    'insufficient_sample': ('Insufficient sample', '样本不足',   '—'),
    'emerging':            ('Emerging',            '近期兴起',   '▁▁█'),
    'period_rising':       ('Rising',              '连续上升',   '▁▄█'),
    'rise_then_fall':      ('Rose, then fell',     '先升后降',   '▁█▄'),
    'fall_then_rise':      ('Fell, then rose',     '下降后复苏', '█▂▆'),
    'period_declining':    ('Declining',           '连续下降',   '█▄▁'),
    'stable':              ('Roughly stable',      '基本稳定',   '▅▅▅'),
    'other_change':        ('Other shift',         '其他变化',   '〰'),
}

FLAG_LABELS = {
    'zero_early_baseline': ('Zero early baseline',       '早期零基期'),
    'high_frequency':      ('High frequency (>=10% df)', '高频术语（≥10%）'),
    'fulltext_skewed':     ('Higher in fulltext (+10pp)', '全文偏高（+10pp）'),
}

TEXT_SCOPES = (
    ('fulltext',            'Full text',              '全文'),
    ('abstract_or_excerpt', 'PDF abstract / excerpt', 'PDF 摘要/节选'),
    ('web_overview',        'Official web overview',  '官方网页原文'),
)
TEXT_SCOPE_IDX = {k: i for i, (k, _, _) in enumerate(TEXT_SCOPES)}

CORPUS_SCOPES = (
    ('all',          'All reports',          '全语料'),
    ('fulltext',     'Full text only',       '仅全文'),
    ('non_fulltext', 'Abstract & web only',  '仅非全文'),
)

SCHEMA_MIGRATION_V1_TO_V2 = [
    {'field': 'schema_version', 'v1': '1', 'v2': '2', 'change': 'Bumped due to compact tuple restructuring, 0-1 rates, and strict date/route semantics.'},
    {'field': 'data_version', 'v1': '(absent)', 'v2': '12-char SHA-256 fingerprint', 'change': 'Shared across wordcloud.json, documents.json, term-details.json and index.json to prevent stale index mixing.'},
    {'field': 'terms[]', 'v1': '[id, short_en, short_zh, layer_idx, era_stage, df, delta_pct]', 'v2': '[id, short_en, short_zh, label_en, label_zh, layer_idx, is_benchmark, global_trend_class, global_flags, global_df, global_tf, global_rate, global_delta_pp]', 'change': 'Adds full bilingual labels, explicit benchmark flag, mutually-exclusive 3-period trend class, orthogonal flags, tf, and unrounded 0-1 rate.'},
    {'field': 'docs[]', 'v1': '{id, v, y, h, g, t} (top-40 truncated, empty strings for missing dates)', 'v2': '[doc_id, vendor_idx, group_idxs, year_or_null, half_year_or_null, text_scope_idx, pairs] (untruncated)', 'change': 'Tuple format; null for missing year/half_year; adds text_scope_idx; keeps ALL matched terms per doc so live aggregation matches index.json exactly.'},
    {'field': 'presets', 'v1': '[[term_idx, score, df], ...]', 'v2': '{N, items: [[term_idx, df, tf, rate, score], ...]}', 'change': 'Exposes denominator N alongside exact unrounded (df, tf, rate) using the same statistical engine.'},
    {'field': 'documents.json & term-details.json', 'v1': '(absent)', 'v2': 'Lazy-loaded companion files keyed/aligned with wordcloud.json', 'change': 'Provides verified Pages reader routes, official_url fallbacks, definitions, aliases and stratified stats without loading index.json.'},
]

# Tokenization & noise stripping regexes
TOK_RX = re.compile(r'[A-Za-z0-9\u00c0-\u024f\u0370-\u03ff]+')
CJK_CHAR_RX = re.compile(r'[\u4e00-\u9fff]')
ATX_HEADING_RX = re.compile(r'^(#{1,6})\s+(.+?)\s*$')
BACK_MATTER_TITLE_RX = re.compile(
    r'^(?:(?:\d+|[A-Z])(?:\.\d+)*\.?\s+)?'
    r'(?:References|Bibliography|Works Cited|Acknowledgements?|Acknowledgments?|Contributors?|Author Contributions|Contributions and Acknowledgments?)\b',
    re.I,
)
APPENDIX_TITLE_RX = re.compile(
    r'^(?:Appendix\b|Appendices\b|Supplementary\b|[A-Z](?:\.\d+)*\s+\S)',
    re.I,
)
FENCED_CODE_RX = re.compile(r'(?m)^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?\n[ \t]*\1[ \t]*$', re.S)
MATHML_RX = re.compile(r'<math\b[^>]*>.*?</math>', re.S | re.I)
DISPLAY_MATH_RX = re.compile(r'\$\$.*?\$\$', re.S)
URL_RX = re.compile(r'https?://\S+')
MD_IMAGE_RX = re.compile(r'!\[([^\]]*)\]\([^)]+\)')
MD_LINK_RX = re.compile(r'\[([^\]]+)\]\((?:https?://|\.\.?/|#|abstracts/|figures/)[^)]+\)')
HTML_TAG_RX = re.compile(r'<[^>]+>')
NAV_LINE_RX = re.compile(r'^(?:\[(?:Official source|Source|Full text|Original figures|中文|English|Home|首页|阅读报告|Read report)\]\([^)]+\)(?:\s*·\s*)?)+$', re.I)

# Citation-entry paragraph detector for heading-less pandoc .bbl bibliography blocks.
BIB_VENUE_RX = re.compile(
    r'(?:\b(?:199\d|20[0-2]\d)\b|\barXiv[:\s]|\bProceedings\b|\bConference on\b|\bIn\s+\*|\*arXiv\b|'
    r'\*Advances in\b|\*International\b|\bIEEE\b|\bICLR\b|\bICML\b|\bNeurIPS\b|\bCVPR\b|\bICCV\b|\bECCV\b|'
    r'\bACL\b|\bEMNLP\b|\bICRA\b|\bCoRL\b|\bpreprint\b|\bdoi:\s*10\.|\bWorkshop on\b)',
    re.I,
)
BIB_AUTHOR_START_RX = re.compile(
    r'^(?:\[\d+\]\s+|\d+\.\s+)?'
    r'(?:[A-Z\u00c0-\u024f][A-Za-z\u00c0-\u024f\-\'\u00a0\.]{1,24}(?:\s+[A-Z\u00c0-\u024f][A-Za-z\u00c0-\u024f\-\'\u00a0\.]{0,24}){1,4}'
    r'(?:,|(?:\s+and\s+)|\.\s))'
)


def _load_vendors():
    """Read VENDORS dict from scripts/archive_reports.py without importing third-party deps."""
    tree = ast.parse((Path(__file__).resolve().parent / 'archive_reports.py').read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'VENDORS' for t in node.targets):
            return ast.literal_eval(node.value)
    return {}


VENDORS = _load_vendors()


def tokenize_cs(text):
    return TOK_RX.findall(text)


def _norm_ci(text):
    return tuple(t.lower() for t in tokenize_cs(text))


# ── date parsing & era mapping ────────────────────────────────────────────

def parse_strict_date(value):
    """Parse ISO YYYY-MM-DD / YYYY-MM / YYYY strictly; reject invalid calendar dates.

    Returns ``(normalized_iso_or_None, precision, year_or_None, half_year_or_None)``.
    Year-only precision yields ``half_year = None`` (never forced into H1).
    """
    raw = (value or '').strip()
    if not raw:
        return None, 'unknown', None, None
    m = re.fullmatch(r'(\d{4})-(\d{2})-(\d{2})', raw)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            datetime.date(y, mo, d)
        except ValueError:
            return None, 'invalid', None, None
        half = f'{y:04d}-H{1 if mo <= 6 else 2}'
        return f'{y:04d}-{mo:02d}-{d:02d}', 'day', f'{y:04d}', half
    m = re.fullmatch(r'(\d{4})-(\d{2})', raw)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if not (1 <= mo <= 12):
            return None, 'invalid', None, None
        half = f'{y:04d}-H{1 if mo <= 6 else 2}'
        return f'{y:04d}-{mo:02d}', 'month', f'{y:04d}', half
    m = re.fullmatch(r'(\d{4})', raw)
    if m:
        y = int(m.group(1))
        if 1990 <= y <= 2100:
            return f'{y:04d}', 'year', f'{y:04d}', None
        return None, 'invalid', None, None
    return None, 'invalid', None, None


def year_to_era_id(year_str, eras=ERAS):
    """Map a 4-digit year string into the configured era id, or None if outside all ranges."""
    if not year_str:
        return None
    y = int(year_str)
    for era in eras:
        lo = era['start_year']
        hi = era['end_year']
        if (lo is None or y >= lo) and (hi is None or y <= hi):
            return era['id']
    return None


# ── glossary validation ───────────────────────────────────────────────────

def validate_glossary(glossary):
    """Validate terms/glossary.json strictly; raise ValueError with actionable diagnostics."""
    errors = []
    if glossary.get('schema_version') != 1:
        errors.append(f"Unsupported glossary schema_version: {glossary.get('schema_version')!r}")
    layers = glossary.get('layers') or {}
    if not isinstance(layers, dict) or not layers:
        errors.append('Missing layers dictionary')
    terms = glossary.get('terms') or []
    if not isinstance(terms, list) or not terms:
        errors.append('Missing terms list')
    if errors:
        raise ValueError('Glossary validation failed:\n  - ' + '\n  - '.join(errors))

    valid_groups = set(CATEGORY_GROUPS.keys())
    all_ids = {t.get('id') for t in terms if t.get('id')}
    seen_ids = set()
    seen_ci, seen_cs, seen_zh = {}, {}, {}
    required = ('id', 'label_en', 'label_zh', 'short_en', 'short_zh', 'layer', 'domains',
                'aliases_ci', 'aliases_cs', 'definition_en', 'definition_zh')

    for term in terms:
        tid = term.get('id')
        if not tid or not re.fullmatch(r'[a-z0-9][a-z0-9-]*', tid):
            errors.append(f'Invalid term id: {tid!r}')
            continue
        if tid in seen_ids:
            errors.append(f'Duplicate term id: {tid}')
        seen_ids.add(tid)
        for field in required:
            if field not in term:
                errors.append(f'{tid}: missing required field {field}')
        if term.get('layer') not in layers:
            errors.append(f"{tid}: unknown layer {term.get('layer')!r}")
        domains = term.get('domains') or []
        if not domains or any(d not in valid_groups for d in domains):
            errors.append(f'{tid}: invalid domains {domains!r}')

        aliases_ci = term.get('aliases_ci') or []
        aliases_cs = term.get('aliases_cs') or []
        aliases_zh = term.get('aliases_zh') or []
        if not (aliases_ci or aliases_cs or aliases_zh):
            errors.append(f'{tid}: must declare at least one matching alias')

        for alias in aliases_ci:
            norm = _norm_ci(alias)
            if not norm:
                errors.append(f'{tid}: empty tokenized ci alias {alias!r}')
            elif len(norm) == 1 and len(norm[0]) <= 3 and norm[0].isalpha():
                errors.append(f'{tid}: <=3-letter alphabetic alias {alias!r} must be case-sensitive (aliases_cs)')
            elif norm in seen_ci:
                errors.append(f'Duplicate ci alias {alias!r}: {seen_ci[norm]} vs {tid}')
            else:
                seen_ci[norm] = tid

        for alias in aliases_cs:
            norm = tuple(tokenize_cs(alias))
            if not norm:
                errors.append(f'{tid}: empty tokenized cs alias {alias!r}')
            elif norm in seen_cs:
                errors.append(f'Duplicate cs alias {alias!r}: {seen_cs[norm]} vs {tid}')
            else:
                seen_cs[norm] = tid

        for alias in aliases_zh:
            zh_s = alias.strip()
            if len(CJK_CHAR_RX.findall(zh_s)) < 2:
                errors.append(f'{tid}: aliases_zh entry must contain >=2 CJK chars: {alias!r}')
            elif zh_s in seen_zh:
                errors.append(f'Duplicate zh alias {zh_s!r}: {seen_zh[zh_s]} vs {tid}')
            else:
                seen_zh[zh_s] = tid

        for phrase in term.get('exclude_phrases') or []:
            if not _norm_ci(phrase):
                errors.append(f'{tid}: empty exclude_phrase {phrase!r}')

        for field in ('evolved_from', 'related'):
            for ref in term.get(field) or []:
                if ref not in all_ids:
                    errors.append(f'{tid}: dangling {field} reference {ref!r}')
                if ref == tid:
                    errors.append(f'{tid}: self-referential {field}')

    for lin in glossary.get('lineages') or []:
        lid = lin.get('id', '<missing>')
        stages = lin.get('stages') or []
        if not stages:
            errors.append(f'Lineage {lid}: empty stages')
        for st in stages:
            tids = st.get('term_ids') or []
            if not tids:
                errors.append(f"Lineage {lid} stage {st.get('era')!r}: empty term_ids")
            for ref in tids:
                if ref not in all_ids:
                    errors.append(f'Lineage {lid}: unknown term_id {ref!r}')

    if errors:
        raise ValueError('Glossary validation failed:\n  - ' + '\n  - '.join(errors[:40]))
    return seen_ids


# ── noise stripping & back-matter removal ─────────────────────────────────

def _is_bib_paragraph(para):
    """Heuristic for a single bibliography entry paragraph (used ONLY in >=4 contiguous runs)."""
    s = ' '.join(para.split())
    if len(s) < 35 or len(s) > 1200:
        return False
    if s.startswith(('#', '|', '>', '-', '$$')):
        return False
    return bool(BIB_AUTHOR_START_RX.match(s) and BIB_VENUE_RX.search(s))


def strip_back_matter(text):
    """Remove References/Bibliography/Acknowledgements/Contributors while preserving Appendices.

    Handles both:
      1. Headed back-matter sections (stops stripping as soon as an Appendix or other
         non-back-matter heading at the same or higher level begins).
      2. Heading-less pandoc ``.bbl`` bibliography runs (>=4 consecutive citation-entry
         paragraphs, stopping immediately at the next heading such as ``# A Appendix``).
    """
    # Pass 1: headed back-matter sections (never delete an Appendix that follows!)
    lines = text.splitlines(keepends=True)
    kept_lines = []
    skip_until_level = None
    total_chars = max(1, len(text))
    pos = 0
    for line in lines:
        m = ATX_HEADING_RX.match(line.rstrip('\r\n'))
        if m:
            lvl = len(m.group(1))
            title = m.group(2).strip()
            is_back = bool(BACK_MATTER_TITLE_RX.match(title))
            is_app = bool(APPENDIX_TITLE_RX.match(title))
            if skip_until_level is not None:
                if is_app or (lvl <= skip_until_level and not is_back):
                    skip_until_level = None
                    kept_lines.append(line)
                # else stay skipping (nested subheading inside back-matter or consecutive ack/ref)
            else:
                if is_back and pos >= total_chars * 0.15:
                    skip_until_level = lvl
                else:
                    kept_lines.append(line)
        else:
            if skip_until_level is None:
                kept_lines.append(line)
        pos += len(line)

    # Pass 2: heading-less bibliography paragraph runs (>=4 contiguous bib paragraphs)
    joined = ''.join(kept_lines)
    blocks = re.split(r'(\n[ \t]*\n)', joined)
    # blocks alternates [para, sep, para, sep, ...]
    paras = blocks[0::2]
    seps = blocks[1::2]
    is_bib = [_is_bib_paragraph(p) for p in paras]
    drop_para = [False] * len(paras)
    i = 0
    while i < len(paras):
        if is_bib[i]:
            j = i
            bib_count = 0
            # Allow a single short non-bib orphan inside a long run if flanked by bib entries
            while j < len(paras):
                p_strip = paras[j].lstrip()
                if p_strip.startswith('#'):
                    break
                if is_bib[j]:
                    bib_count += 1
                    j += 1
                elif j + 1 < len(paras) and is_bib[j + 1] and len(p_strip) < 260 and not p_strip.startswith(('#', '|')):
                    j += 1
                else:
                    break
            if bib_count >= 4:
                for k in range(i, j):
                    drop_para[k] = True
            i = j
        else:
            i += 1

    out_parts = []
    for idx, para in enumerate(paras):
        if not drop_para[idx]:
            out_parts.append(para)
            if idx < len(seps):
                out_parts.append(seps[idx])
    return ''.join(out_parts)


def strip_document_noise(text, is_summary_md=False):
    """Strip front matter, code blocks, MathML, display math, URLs, HTML and back matter.

    Prose, headings, figure captions, tables (cell text) and appendices are preserved.
    When ``is_summary_md`` is True, also removes the generated title H1 and boilerplate nav
    links (``[Official source](...)``) so placeholder stubs are cleanly detected as empty.
    """
    if text.startswith('---\n') and '\n---\n' in text[4:]:
        text = text.split('\n---\n', 1)[1]
    if is_summary_md:
        cleaned_lines = []
        skipped_h1 = False
        for line in text.splitlines():
            s = line.strip()
            if not skipped_h1 and s.startswith('# '):
                skipped_h1 = True
                continue
            if NAV_LINE_RX.match(s):
                continue
            cleaned_lines.append(line)
        text = '\n'.join(cleaned_lines)
    text = FENCED_CODE_RX.sub('\n', text)
    text = strip_back_matter(text)
    text = MATHML_RX.sub(' ', text)
    text = DISPLAY_MATH_RX.sub(' ', text)
    text = MD_IMAGE_RX.sub(r' \1 ', text)
    text = MD_LINK_RX.sub(r' \1 ', text)
    text = URL_RX.sub(' ', text)
    text = HTML_TAG_RX.sub(' ', text)
    return text


# ── token trie + Chinese phrase matcher ───────────────────────────────────

class TokenTrieMatcher:
    """O(N) Unicode-aware longest-match non-overlapping matcher (Latin/Greek + explicit CJK).

    Nesting & overlap rule:
      - Within Latin/Unicode tokens, greedy longest non-overlapping match wins across BOTH
        case-sensitive and case-insensitive tries (so ``MMLU-Pro`` matches only ``mmlu-pro``,
        never also ``mmlu``; ``ARC-AGI`` matches only ``arc-agi``; ``RLHF`` matches only
        ``reinforcement-learning-from-human-feedback``).
      - ``exclude_phrases`` (token sequences) suppress false-positive spans whose surrounding
        context contains the declared exclusion phrase (e.g. ``real-world model`` suppresses
        ``world-model``).
      - ``aliases_zh`` are matched via greedy longest non-overlapping substring scan, completely
        separate from display labels (``label_zh`` / ``short_zh``).
    """

    def __init__(self, terms):
        self.ci_trie = {}
        self.cs_trie = {}
        self.exclude_by_term = {}
        self.zh_phrases = []  # sorted longest-first: [(phrase, tid), ...]
        self.zh_rx = None
        zh_map = {}

        for term in terms:
            tid = term['id']
            for alias in term.get('aliases_ci') or []:
                toks = _norm_ci(alias)
                if toks:
                    self._insert(self.ci_trie, toks, tid)
            for alias in term.get('aliases_cs') or []:
                toks = tuple(tokenize_cs(alias))
                if toks:
                    self._insert(self.cs_trie, toks, tid)
            ex = [_norm_ci(p) for p in (term.get('exclude_phrases') or []) if _norm_ci(p)]
            if ex:
                self.exclude_by_term[tid] = ex
            for zh in term.get('aliases_zh') or []:
                zh_s = zh.strip()
                if zh_s:
                    zh_map[zh_s] = tid

        if zh_map:
            ordered = sorted(zh_map.keys(), key=lambda s: (-len(s), s))
            self.zh_map = zh_map
            # Match flexible whitespace between CJK and embedded ASCII (e.g. "前缀 KV 缓存" or "前缀KV缓存")
            parts = []
            self._zh_norm_map = {}
            for s in ordered:
                norm = re.sub(r'\s+', '', s)
                self._zh_norm_map[norm] = zh_map[s]
                parts.append(r'\s*'.join(re.escape(ch) for ch in norm))
            self.zh_rx = re.compile('|'.join(parts))

    @staticmethod
    def _insert(trie, toks, tid):
        node = trie
        for tok in toks:
            node = node.setdefault(tok, {})
        node[None] = tid

    @staticmethod
    def _longest(root, toks, i, n):
        node = root.get(toks[i])
        best_len = 0
        best_tid = None
        if node is None:
            return 0, None
        j = i
        while node is not None:
            tid = node.get(None)
            if tid is not None:
                span = j - i + 1
                if span > best_len:
                    best_len = span
                    best_tid = tid
            j += 1
            if j >= n:
                break
            node = node.get(toks[j])
        return best_len, best_tid

    def _is_excluded(self, tid, start, span, toks_ci):
        patterns = self.exclude_by_term.get(tid)
        if not patterns:
            return False
        n = len(toks_ci)
        end = start + span
        for pat in patterns:
            plen = len(pat)
            lo = max(0, start - plen + 1)
            hi = min(n - plen, end - 1)
            for s in range(lo, hi + 1):
                if tuple(toks_ci[s:s + plen]) == pat:
                    return True
        return False

    def count_terms(self, text):
        """Return ``Counter(term_id -> mention_count)`` for cleaned document text."""
        toks_cs = tokenize_cs(text)
        toks_ci = [t.lower() for t in toks_cs]
        n = len(toks_cs)
        counts = collections.Counter()
        i = 0
        while i < n:
            cs_len, cs_tid = self._longest(self.cs_trie, toks_cs, i, n)
            ci_len, ci_tid = self._longest(self.ci_trie, toks_ci, i, n)
            if ci_len > cs_len:
                best_len, best_tid = ci_len, ci_tid
            else:
                best_len, best_tid = cs_len, cs_tid
            if best_tid is None:
                i += 1
                continue
            if not self._is_excluded(best_tid, i, best_len, toks_ci):
                counts[best_tid] += 1
            i += best_len

        # Explicit curated Chinese aliases (only if document contains CJK characters)
        if self.zh_rx is not None and CJK_CHAR_RX.search(text):
            for m in self.zh_rx.finditer(text):
                norm = re.sub(r'\s+', '', m.group(0))
                tid = self._zh_norm_map.get(norm)
                if tid:
                    counts[tid] += 1
        return counts


# ── corpus assembly & deduplication audit ─────────────────────────────────

def _verified_reader_path(summary):
    """Exact mirror of scripts/build_readers.py: reader_path(summary)."""
    return Path(summary['markdown_path']).with_suffix('.html').as_posix()


def load_corpus_documents(root=ROOT):
    """Assemble deduplicated statistical documents with full provenance & audit records.

    Rules:
      1. One statistical document per distinct report/publication (no naive title merging).
      2. When a report has an available fulltext (``reader-content``), analyse ONLY fulltext
         (never stack abstract on top).
      3. Multi-revision arXiv duplicates (same ``vendor:base_slug`` or same ``arxiv_id`` across
         ``abstracts`` and ``reader-content``) collapse into 1 canonical document preserving all
         original IDs in ``source_ids`` and keeping the verified Pages route from ``abstracts``.
      4. Exact identical-body text duplicates under the same vendor (e.g. mirrored HF/GitHub
         READMEs with identical SHA-256) collapse into 1 statistical document preserving both
         ``source_ids``.
      5. Empty/placeholder stubs (``status == 'no_summary_identified'`` without fulltext, or
         <20 cleaned body chars) are excluded and listed explicitly in ``audit.excluded``.
      6. Report ``published_date`` comes STRICTLY from ``catalog.csv`` / ``sources.json``
         (NEVER model release dates, file versions, or retrieval/scrape dates).
      7. Categories come STRICTLY from ``model-coverage.json`` / ``model-history.json``
         (including ``coverage_aliases``); unmapped documents stay ``groups: []``.
    """
    abs_idx = json.loads((root / 'abstracts/index.json').read_text(encoding='utf-8'))['reports']
    rc_idx = json.loads((root / 'reader-content/index.json').read_text(encoding='utf-8'))['reports']
    mc = json.loads((root / 'model-coverage.json').read_text(encoding='utf-8'))['models']
    mh_data = json.loads((root / 'model-history.json').read_text(encoding='utf-8'))
    mh = mh_data['models']
    cov_aliases = mh_data.get('coverage_aliases', [])
    sources = json.loads((root / 'sources.json').read_text(encoding='utf-8'))
    with (root / 'catalog.csv').open(newline='', encoding='utf-8') as f:
        catalog = list(csv.DictReader(f))

    cat_by_pdf = {r['local_path']: r for r in catalog if r.get('local_path')}
    cat_by_url = collections.defaultdict(list)
    for r in catalog:
        if r.get('source_url'):
            cat_by_url[(r['vendor'], r['source_url'])].append(r)
    src_by_key = {(s['vendor'], s['slug']): s for s in sources}
    src_by_url = collections.defaultdict(list)
    for s in sources:
        if s.get('source_url'):
            src_by_url[(s['vendor'], s['source_url'])].append(s)

    # Optional curated verified official date supplement (terms/report-dates.json)
    supplement_dates = {}
    rd_path = root / 'terms/report-dates.json'
    if rd_path.is_file():
        rd_doc = json.loads(rd_path.read_text(encoding='utf-8'))
        if rd_doc.get('schema_version') != 1 or not isinstance(rd_doc.get('dates'), dict):
            raise ValueError('Invalid terms/report-dates.json schema')
        for rid_k, entry in rd_doc['dates'].items():
            pub = entry.get('published_date')
            if not pub:
                continue
            iso_s, prec_s, _, _ = parse_strict_date(pub)
            if prec_s not in ('day', 'month', 'year'):
                raise ValueError(f'Invalid date in terms/report-dates.json for {rid_k}: {pub!r}')
            basis = entry.get('date_basis')
            if basis not in ('report_published', 'official_release_page'):
                raise ValueError(f'Invalid date_basis in terms/report-dates.json for {rid_k}: {basis!r}')
            ev_url = entry.get('evidence_url') or ''
            if ev_url and not (ev_url.startswith('https://') or ev_url.startswith('local:')):
                raise ValueError(f'Invalid evidence_url in terms/report-dates.json for {rid_k}: {ev_url!r}')
            if not (entry.get('evidence_quote') or '').strip():
                raise ValueError(f'Missing evidence_quote in terms/report-dates.json for {rid_k}')
            supplement_dates[rid_k] = (iso_s, basis)

    # Evidence-backed category group mapping (ZERO title-keyword guessing!)
    slug_to_groups = collections.defaultdict(set)
    model_to_groups = collections.defaultdict(set)
    for m in list(mc) + mh:
        v = m['vendor']
        tags = set()
        for f in ('categories', 'latest_categories', 'frontier_categories', 'tasks'):
            tags.update(m.get(f) or [])
        gs = set(m.get('groups') or []) or set(model_groups(tags))
        if not gs:
            continue
        model_to_groups[(v, m['model'])].update(gs)
        for s in m.get('report_slugs') or []:
            if isinstance(s, str):
                k = tuple(s.split(':', 1)) if ':' in s else (v, s)
                slug_to_groups[k].update(gs)
    for al in cov_aliases:
        v = al['vendor']
        names = [al['coverage_model']] + list(al.get('models') or [])
        union = set()
        for nm in names:
            union.update(model_to_groups.get((v, nm), set()))
        if union:
            for nm in names:
                model_to_groups[(v, nm)].update(union)

    def resolve_strict_report_date(vendor, slug, source_pdf, source_url):
        """Return (published_iso, precision, year, half_year, date_source, updated_date)."""
        base = slug.split('--', 1)[0]
        pub_raw, date_src, upd_raw = '', 'none', ''
        if source_pdf and source_pdf in cat_by_pdf:
            row = cat_by_pdf[source_pdf]
            if row.get('published_date'):
                pub_raw, date_src = row['published_date'], 'catalog.published_date'
            upd_raw = row.get('source_updated_date') or ''
        if not pub_raw:
            for k, lbl in (((vendor, slug), 'sources.published_date'), ((vendor, base), 'sources.published_date(base_slug)')):
                row = src_by_key.get(k)
                if row and row.get('published_date'):
                    pub_raw, date_src = row['published_date'], lbl
                    upd_raw = upd_raw or row.get('source_updated_date') or ''
                    break
        if not pub_raw and source_url:
            c_dates = {r['published_date'] for r in cat_by_url.get((vendor, source_url), []) if r.get('published_date')}
            s_dates = {s['published_date'] for s in src_by_url.get((vendor, source_url), []) if s.get('published_date')}
            all_d = c_dates | s_dates
            if len(all_d) == 1:
                pub_raw, date_src = next(iter(all_d)), 'registry.unique_url_published_date'
        if not pub_raw:
            full_id = f'{vendor}:{slug}'
            if full_id in supplement_dates:
                pub_raw, basis = supplement_dates[full_id]
                date_src = f'report_dates.{basis}'
            elif f'{vendor}:{base}' in supplement_dates:
                pub_raw, basis = supplement_dates[f'{vendor}:{base}']
                date_src = f'report_dates.{basis}'
        iso, prec, yr, half = parse_strict_date(pub_raw)
        if prec in ('unknown', 'invalid'):
            date_src = 'none' if prec == 'unknown' else f'invalid:{pub_raw}'
        upd_iso, upd_prec, _, _ = parse_strict_date(upd_raw)
        return iso, prec, yr, half, date_src, (upd_iso if upd_prec in ('day', 'month', 'year') else None)

    def extract_arxiv_id(url_or_rec):
        if isinstance(url_or_rec, dict) and (url_or_rec.get('arxiv') or {}).get('arxiv_id'):
            return url_or_rec['arxiv']['arxiv_id']
        m = re.search(r'arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})', str(url_or_rec or ''), re.I)
        return m.group(1) if m else None

    # Index reader-content by source_pdf, id, and (vendor, arxiv_id)
    rc_by_pdf = {r['source_pdf']: r for r in rc_idx if r.get('source_pdf')}
    rc_by_id = {r['id']: r for r in rc_idx}
    rc_by_arxiv = collections.defaultdict(list)
    for r in rc_idx:
        aid = extract_arxiv_id(r) or extract_arxiv_id(r.get('source_url'))
        if aid:
            rc_by_arxiv[(r['vendor'], aid)].append(r)

    used_rc_ids = set()
    version_merges = []
    excluded_docs = []
    prelim_docs = []

    # Step 1: Process all 639 entries in abstracts/index.json (each has a verified Pages reader route!)
    for ab in abs_idx:
        rid = ab['id']
        vendor, slug = rid.split(':', 1)
        base_slug = slug.split('--', 1)[0]
        is_html = ab.get('source_kind') == 'html'
        source_pdf = ab.get('source_pdf') or ''
        source_url = ab.get('source_url') or ''
        reader_en = _verified_reader_path(ab)

        # Match best available fulltext for this report (exact PDF first, then same report ID / arXiv ID)
        ft = rc_by_pdf.get(source_pdf) if source_pdf else None
        matched_rc_ids = []
        revision_note = None
        if ft:
            matched_rc_ids.append(ft['id'])
            used_rc_ids.add(ft['id'])
            # Check if another revision of the SAME arXiv paper also exists in reader-content (e.g. agibot:ge-act-2-0 v1 + v3)
            aid = extract_arxiv_id(ft) or extract_arxiv_id(source_url)
            if aid:
                sibs = [x for x in rc_by_arxiv.get((vendor, aid), []) if x['id'] != ft['id']]
                for sib in sibs:
                    used_rc_ids.add(sib['id'])
                    matched_rc_ids.append(sib['id'])
                    # Prefer higher arXiv version fulltext if present (e.g. v3 over v1)
                    if (sib.get('version') or '') > (ft.get('version') or ''):
                        revision_note = f"fulltext from {sib['id']} ({sib.get('version')}); reader route bound to {rid} ({ft.get('version')})"
                        ft = sib
                    else:
                        revision_note = f"merged alternate revision {sib['id']}"
                if sibs:
                    version_merges.append({
                        'canonical_id': rid, 'merged_ids': sorted(set([rid] + matched_rc_ids)),
                        'reason': 'same_arxiv_paper_multiple_revisions', 'arxiv_id': aid,
                        'note': revision_note,
                    })
        elif not is_html:
            # Check same report ID (e.g. stepfun:step-audio-3-realtime v3 abstract / v2 fulltext; ubtech:thinker-wm v3 / v1)
            alt_ft = rc_by_id.get(rid)
            if not alt_ft:
                aid = extract_arxiv_id(source_url)
                if aid and rc_by_arxiv.get((vendor, aid)):
                    alt_ft = sorted(rc_by_arxiv[(vendor, aid)], key=lambda x: x.get('version') or '')[-1]
            if alt_ft and alt_ft['id'] not in used_rc_ids:
                ft = alt_ft
                used_rc_ids.add(ft['id'])
                matched_rc_ids.append(ft['id'])
                revision_note = f"fulltext from {ft.get('version') or ft['id']}; summary/catalog on {ab.get('source_version') or 'latest'}"
                version_merges.append({
                    'canonical_id': rid, 'merged_ids': sorted(set([rid, ft['id']])),
                    'reason': 'fulltext_older_revision_than_summary', 'arxiv_id': extract_arxiv_id(ft),
                    'note': revision_note,
                })

        # Determine text file, source_carrier, text_scope
        source_carrier = 'html' if is_html else ('pdf' if source_pdf else 'unknown')
        if ft:
            text_path = ft['document_path']
            text_scope = 'fulltext'
            is_summary_md = False
        else:
            text_path = ab['markdown_path']
            text_scope = 'web_overview' if is_html else 'abstract_or_excerpt'
            is_summary_md = True

        # Exclusion gate: empty / placeholder stubs
        if not ft and ab.get('status') == 'no_summary_identified':
            excluded_docs.append({'id': rid, 'reason': 'no_summary_identified_placeholder', 'source_carrier': source_carrier})
            continue
        fp = root / text_path
        if not fp.is_file():
            excluded_docs.append({'id': rid, 'reason': 'missing_text_file', 'source_carrier': source_carrier})
            continue
        raw_text = fp.read_text(encoding='utf-8', errors='replace')
        cleaned = strip_document_noise(raw_text, is_summary_md=is_summary_md)
        if len(cleaned.strip()) < 20:
            excluded_docs.append({'id': rid, 'reason': 'empty_after_noise_stripping', 'source_carrier': source_carrier})
            continue

        # Evidence-backed groups
        gs = set(slug_to_groups.get((vendor, slug), set())) | set(slug_to_groups.get((vendor, base_slug), set()))
        for mn in ab.get('models') or []:
            gs.update(model_to_groups.get((vendor, mn), set()))

        pub_iso, date_prec, yr, half, date_src, upd_iso = resolve_strict_report_date(vendor, slug, source_pdf, source_url)
        if is_html and not ft and ab.get('text_sha256'):
            body_sha = 'web:' + ab['text_sha256']
        else:
            body_sha = hashlib.sha256(re.sub(r'\s+', ' ', cleaned.strip()).encode('utf-8')).hexdigest()

        prelim_docs.append({
            'id': rid,
            'source_ids': sorted(set([rid] + matched_rc_ids)),
            'vendor': vendor,
            'title': ab['title'],
            'models': list(ab.get('models') or []),
            'source_carrier': source_carrier,
            'text_scope': text_scope,
            'text_path': text_path,
            'is_summary_md': is_summary_md,
            'cleaned_text': cleaned,
            'body_sha256': body_sha,
            'groups': sorted(gs),
            'published_date': pub_iso,
            'date_precision': date_prec,
            'date_source': date_src,
            'updated_date': upd_iso,
            'year': yr,
            'half_year': half,
            'reader_en': reader_en,
            'reader_zh': f'cn/{reader_en}',
            'official_url': source_url if source_url.startswith('https://') else None,
            'revision_note': revision_note,
        })

    # Step 2: Process remaining unique reader-content archive reports without an abstracts/index entry
    rc_only_added = 0
    for r in rc_idx:
        if r['id'] in used_rc_ids:
            continue
        rid = r['id']
        vendor, slug = rid.split(':', 1)
        base_slug = slug.split('--', 1)[0]
        source_pdf = r.get('source_pdf') or ''
        source_url = r.get('source_url') or ''
        text_path = r['document_path']
        fp = root / text_path
        if not fp.is_file():
            excluded_docs.append({'id': rid, 'reason': 'missing_fulltext_file', 'source_carrier': 'pdf'})
            continue
        raw_text = fp.read_text(encoding='utf-8', errors='replace')
        cleaned = strip_document_noise(raw_text, is_summary_md=False)
        if len(cleaned.strip()) < 20:
            excluded_docs.append({'id': rid, 'reason': 'empty_fulltext', 'source_carrier': 'pdf'})
            continue
        gs = set(slug_to_groups.get((vendor, slug), set())) | set(slug_to_groups.get((vendor, base_slug), set()))
        pub_iso, date_prec, yr, half, date_src, upd_iso = resolve_strict_report_date(vendor, slug, source_pdf, source_url)
        body_sha = hashlib.sha256(re.sub(r'\s+', ' ', cleaned.strip()).encode('utf-8')).hexdigest()
        rc_only_added += 1
        prelim_docs.append({
            'id': rid,
            'source_ids': [rid],
            'vendor': vendor,
            'title': r['title'],
            'models': [],
            'source_carrier': 'pdf',
            'text_scope': 'fulltext',
            'text_path': text_path,
            'is_summary_md': False,
            'cleaned_text': cleaned,
            'body_sha256': body_sha,
            'groups': sorted(gs),
            'published_date': pub_iso,
            'date_precision': date_prec,
            'date_source': date_src,
            'updated_date': upd_iso,
            'year': yr,
            'half_year': half,
            'reader_en': None,
            'reader_zh': None,
            'official_url': source_url if source_url.startswith('https://') else None,
            'revision_note': None,
        })

    # Step 3: Deduplicate exact identical normalized body text within the same vendor
    # (e.g., minimax-m2-1-model-card + report, minimax-h3-model-card + technical-report)
    by_vendor_body = collections.defaultdict(list)
    for d in prelim_docs:
        by_vendor_body[(d['vendor'], d['body_sha256'])].append(d)

    final_docs = []
    exact_body_merges = []
    for (vendor, bsha), group in sorted(by_vendor_body.items(), key=lambda kv: kv[1][0]['id']):
        if len(group) == 1:
            final_docs.append(group[0])
            continue
        # Deterministic canonical pick: prefer fulltext > has reader_en > has published_date > shortest/lexicographic id
        group.sort(key=lambda d: (
            0 if d['text_scope'] == 'fulltext' else 1,
            0 if d['reader_en'] else 1,
            0 if d['published_date'] else 1,
            d['id'],
        ))
        primary = dict(group[0])
        merged_ids = sorted({sid for d in group for sid in d['source_ids']})
        primary['source_ids'] = merged_ids
        primary['groups'] = sorted({g for d in group for g in d['groups']})
        primary['models'] = sorted({m for d in group for m in d['models']})
        final_docs.append(primary)
        exact_body_merges.append({
            'canonical_id': primary['id'],
            'merged_ids': merged_ids,
            'reason': 'identical_normalized_body_text',
            'body_sha256_prefix': bsha[:12],
        })

    final_docs.sort(key=lambda d: d['id'])

    # Step 4: Audit multi-carrier model overlaps (same model has BOTH a PDF report and a separate web card)
    pdf_models = collections.defaultdict(list)
    web_models = collections.defaultdict(list)
    for d in final_docs:
        for m in d['models']:
            if d['source_carrier'] == 'html':
                web_models[(d['vendor'], m)].append(d['id'])
            elif d['source_carrier'] == 'pdf':
                pdf_models[(d['vendor'], m)].append(d['id'])
    multi_carrier = [
        {'vendor': v, 'model': m, 'pdf_docs': sorted(pdf_models[(v, m)]), 'web_docs': sorted(web_models[(v, m)])}
        for (v, m) in sorted(set(pdf_models.keys()) & set(web_models.keys()))
    ]

    date_source_counts = collections.Counter(d['date_source'] for d in final_docs)
    date_prec_counts = collections.Counter(d['date_precision'] for d in final_docs)
    carrier_scope_counts = collections.Counter(f"{d['source_carrier']}:{d['text_scope']}" for d in final_docs)

    audit = {
        'raw_abstracts_entries': len(abs_idx),
        'raw_reader_content_entries': len(rc_idx),
        'reader_content_only_added': rc_only_added,
        'version_merges_count': len(version_merges),
        'version_merges': version_merges,
        'exact_body_merges_count': len(exact_body_merges),
        'exact_body_merges': exact_body_merges,
        'excluded_count': len(excluded_docs),
        'excluded': excluded_docs,
        'final_statistical_documents': len(final_docs),
        'carrier_x_text_scope': dict(sorted(carrier_scope_counts.items())),
        'date_sources': dict(sorted(date_source_counts.items())),
        'date_precisions': dict(sorted(date_prec_counts.items())),
        'uncategorized_documents': sum(1 for d in final_docs if not d['groups']),
        'documents_with_pages_reader': sum(1 for d in final_docs if d['reader_en']),
        'documents_without_pages_reader': sum(1 for d in final_docs if not d['reader_en']),
        'multi_carrier_model_overlaps_count': len(multi_carrier),
        'multi_carrier_model_overlaps_note': (
            'Distinct official publications (different carrier, URL, and text) covering the same '
            'model are retained separately rather than naively merged; use corpus_scope="fulltext" '
            'to isolate PDF full texts.'
        ),
        'multi_carrier_model_overlaps_sample': multi_carrier[:10],
    }
    return final_docs, audit


# ── unified statistical metrics & three-period classifier ─────────────────

def safe_rate(df, n):
    """Unrounded mention proportion in [0, 1], or None when N == 0."""
    if n == 0:
        return None
    return df / n


def classify_period_trend(early_df, early_n, mid_df, mid_n, late_df, late_n, thresholds=DEFAULT_THRESHOLDS):
    """Mutually exclusive three-period trend classification using EXACT rational arithmetic.

    Using ``fractions.Fraction`` eliminates IEEE-754 boundary errors (such as
    ``(0.29 - 0.26) * 100 == 2.9999999999999973 < 3.0``).

    Decision priority (strictly ordered; zero term-ID special-casing):
      1. ``missing_period``      : any period has N == 0.
      2. ``insufficient_sample`` : min(N_e, N_m, N_l) < min_period_n OR (df_e+df_m+df_l) < min_support_df.
      3. ``emerging``            : r_e < emerging_prior_max_rate AND r_m < emerging_prior_max_rate
                                   AND d2 >= min_change_pp AND net >= min_net_change_pp.
      4. ``rise_then_fall``      : d1 >= min_change_pp AND d2 <= -min_change_pp.
      5. ``fall_then_rise``      : d1 <= -min_change_pp AND d2 >= min_change_pp.
      6. ``period_rising``       : d1 >= 0 AND d2 >= 0 AND (d1 >= min_change_pp OR d2 >= min_change_pp)
                                   AND net >= min_net_change_pp.
      7. ``period_declining``    : d1 <= 0 AND d2 <= 0 AND (d1 <= -min_change_pp OR d2 <= -min_change_pp)
                                   AND net <= -min_net_change_pp.
      8. ``stable``              : |d1| < min_change_pp AND |d2| < min_change_pp AND |net| < min_net_change_pp.
      9. ``other_change``        : all remaining non-monotonic small-jitter shifts.

    Returns ``(trend_class, metrics_dict)`` where metrics hold unrounded float rates and deltas in pp.
    """
    r_e_f = safe_rate(early_df, early_n)
    r_m_f = safe_rate(mid_df, mid_n)
    r_l_f = safe_rate(late_df, late_n)
    d1_f = None if (r_e_f is None or r_m_f is None) else (r_m_f - r_e_f) * 100.0
    d2_f = None if (r_m_f is None or r_l_f is None) else (r_l_f - r_m_f) * 100.0
    net_f = None if (r_e_f is None or r_l_f is None) else (r_l_f - r_e_f) * 100.0
    dated_df = early_df + mid_df + late_df

    metrics = {
        'early_rate': r_e_f, 'mid_rate': r_m_f, 'late_rate': r_l_f,
        'd1_pp': d1_f, 'd2_pp': d2_f, 'delta_pp': net_f, 'dated_df': dated_df,
    }

    if early_n == 0 or mid_n == 0 or late_n == 0:
        return 'missing_period', metrics
    if min(early_n, mid_n, late_n) < thresholds['min_period_n'] or dated_df < thresholds['min_support_df']:
        return 'insufficient_sample', metrics

    # Exact rational comparisons (zero floating-point drift)
    r_e = Fraction(early_df, early_n)
    r_m = Fraction(mid_df, mid_n)
    r_l = Fraction(late_df, late_n)
    d1 = (r_m - r_e) * 100
    d2 = (r_l - r_m) * 100
    net = (r_l - r_e) * 100

    thr = Fraction(str(thresholds['min_change_pp']))
    net_thr = Fraction(str(thresholds['min_net_change_pp']))
    prior_max = Fraction(str(thresholds.get('emerging_prior_max_rate', 0.02)))

    up1 = d1 >= thr
    dn1 = d1 <= -thr
    up2 = d2 >= thr
    dn2 = d2 <= -thr

    if r_e < prior_max and r_m < prior_max and up2 and net >= net_thr:
        return 'emerging', metrics
    if up1 and dn2:
        return 'rise_then_fall', metrics
    if dn1 and up2:
        return 'fall_then_rise', metrics
    if d1 >= 0 and d2 >= 0 and (up1 or up2) and net >= net_thr:
        return 'period_rising', metrics
    if d1 <= 0 and d2 <= 0 and (dn1 or dn2) and net <= -net_thr:
        return 'period_declining', metrics
    if abs(d1) < thr and abs(d2) < thr and abs(net) < net_thr:
        return 'stable', metrics
    return 'other_change', metrics


def compute_orthogonal_flags(trend_class, overall_rate, early_df, early_rate, late_df, late_rate,
                             ft_rate, ft_n, non_ft_rate, non_ft_n, thresholds=DEFAULT_THRESHOLDS):
    """Independent attribute flags that never override the primary trend direction."""
    flags = []
    if early_df == 0 and late_df > 0:
        flags.append('zero_early_baseline')
    if overall_rate is not None and overall_rate >= thresholds['high_frequency_rate']:
        flags.append('high_frequency')
    if (ft_n >= thresholds['min_period_n'] and non_ft_n >= thresholds['min_period_n']
            and ft_rate is not None and non_ft_rate is not None
            and (ft_rate - non_ft_rate) * 100.0 >= thresholds['fulltext_skew_pp']):
        flags.append('fulltext_skewed')
    return flags


def _compute_scope_term_stats(term_id, scope_docs, counts_by_doc, eras=ERAS, thresholds=DEFAULT_THRESHOLDS):
    """Compute exact unrounded (N, df, tf, rate, eras, delta_pp, trend_class) for one doc subset."""
    n_total = len(scope_docs)
    df_total = 0
    tf_total = 0
    era_n = {e['id']: 0 for e in eras}
    era_df = {e['id']: 0 for e in eras}
    era_tf = {e['id']: 0 for e in eras}
    unassigned_year_n = 0

    for d in scope_docs:
        c = counts_by_doc[d['id']].get(term_id, 0)
        if c > 0:
            df_total += 1
            tf_total += c
        if d['year']:
            eid = year_to_era_id(d['year'], eras)
            if eid is not None:
                era_n[eid] += 1
                if c > 0:
                    era_df[eid] += 1
                    era_tf[eid] += c
            else:
                unassigned_year_n += 1

    trend_class, m = classify_period_trend(
        era_df['early'], era_n['early'],
        era_df['mid'], era_n['mid'],
        era_df['late'], era_n['late'],
        thresholds=thresholds,
    )
    return {
        'N': n_total,
        'df': df_total,
        'tf': tf_total,
        'rate': safe_rate(df_total, n_total),
        'eras': {
            e['id']: {
                'N': era_n[e['id']],
                'df': era_df[e['id']],
                'tf': era_tf[e['id']],
                'rate': safe_rate(era_df[e['id']], era_n[e['id']]),
            }
            for e in eras
        },
        'd1_pp': m['d1_pp'],
        'd2_pp': m['d2_pp'],
        'delta_pp': m['delta_pp'],
        'trend_class': trend_class,
        'unassigned_year_n': unassigned_year_n,
    }


# ── full analytics & payload builder ──────────────────────────────────────

def build_all(root=ROOT):
    glossary = json.loads((root / 'terms/glossary.json').read_text(encoding='utf-8'))
    validate_glossary(glossary)
    docs, corpus_audit = load_corpus_documents(root)
    matcher = TokenTrieMatcher(glossary['terms'])

    # Scan every document once
    counts_by_doc = {}
    for d in docs:
        counts_by_doc[d['id']] = matcher.count_terms(d['cleaned_text'])

    zero_hit_docs = [d['id'] for d in docs if not counts_by_doc[d['id']]]
    corpus_audit['zero_hit_valid_documents_count'] = len(zero_hit_docs)
    corpus_audit['zero_hit_valid_documents_sample'] = zero_hit_docs[:15]

    group_keys = list(CATEGORY_GROUPS.keys())
    group_idx = {g: i for i, g in enumerate(group_keys)}
    layer_keys = list(glossary['layers'].keys())
    layer_idx = {k: i for i, k in enumerate(layer_keys)}
    vendor_keys = sorted({d['vendor'] for d in docs})
    vendor_idx = {v: i for i, v in enumerate(vendor_keys)}
    years = sorted({d['year'] for d in docs if d['year']})
    half_years = sorted({d['half_year'] for d in docs if d['half_year']})

    # Stratified document lists
    scope_docs_map = {
        'all': docs,
        'fulltext': [d for d in docs if d['text_scope'] == 'fulltext'],
        'non_fulltext': [d for d in docs if d['text_scope'] != 'fulltext'],
    }

    # Check future/out-of-range years
    unassigned_years = sorted({d['year'] for d in docs if d['year'] and year_to_era_id(d['year']) is None})
    corpus_audit['unassigned_era_years'] = unassigned_years

    # Pre-bucket docs by group / year / half_year / vendor
    docs_by_group = {g: [d for d in docs if g in d['groups']] for g in group_keys}
    docs_by_year = {y: [d for d in docs if d['year'] == y] for y in years}
    docs_by_half = {h: [d for d in docs if d['half_year'] == h] for h in half_years}
    docs_by_vendor = {v: [d for d in docs if d['vendor'] == v] for v in vendor_keys}

    # Co-occurrence matrix (top 35 most-mentioned terms per doc keeps PMI crisp)
    cooc = collections.defaultdict(collections.Counter)
    for d in docs:
        top = [tid for tid, _ in counts_by_doc[d['id']].most_common(35)]
        for i in range(len(top)):
            ta = top[i]
            for j in range(i + 1, len(top)):
                tb = top[j]
                cooc[ta][tb] += 1
                cooc[tb][ta] += 1

    # Compute per-term complete analytics
    n_all = len(docs)
    term_df_all = collections.Counter()
    for d in docs:
        for tid in counts_by_doc[d['id']]:
            term_df_all[tid] += 1

    term_records = []
    strict_trend_counts = collections.Counter()
    default_trend_counts = collections.Counter()
    threshold_diffs = []
    fulltext_divergences = []

    for t in glossary['terms']:
        tid = t['id']
        st_all = _compute_scope_term_stats(tid, scope_docs_map['all'], counts_by_doc, ERAS, DEFAULT_THRESHOLDS)
        st_ft = _compute_scope_term_stats(tid, scope_docs_map['fulltext'], counts_by_doc, ERAS, DEFAULT_THRESHOLDS)
        st_nf = _compute_scope_term_stats(tid, scope_docs_map['non_fulltext'], counts_by_doc, ERAS, DEFAULT_THRESHOLDS)
        st_strict = _compute_scope_term_stats(tid, scope_docs_map['all'], counts_by_doc, ERAS, STRICT_THRESHOLDS)

        flags_all = compute_orthogonal_flags(
            st_all['trend_class'], st_all['rate'],
            st_all['eras']['early']['df'], st_all['eras']['early']['rate'],
            st_all['eras']['late']['df'], st_all['eras']['late']['rate'],
            st_ft['rate'], st_ft['N'], st_nf['rate'], st_nf['N'],
            DEFAULT_THRESHOLDS,
        )
        flags_ft = compute_orthogonal_flags(
            st_ft['trend_class'], st_ft['rate'],
            st_ft['eras']['early']['df'], st_ft['eras']['early']['rate'],
            st_ft['eras']['late']['df'], st_ft['eras']['late']['rate'],
            st_ft['rate'], st_ft['N'], st_nf['rate'], st_nf['N'],
            DEFAULT_THRESHOLDS,
        )
        flags_nf = compute_orthogonal_flags(
            st_nf['trend_class'], st_nf['rate'],
            st_nf['eras']['early']['df'], st_nf['eras']['early']['rate'],
            st_nf['eras']['late']['df'], st_nf['eras']['late']['rate'],
            st_ft['rate'], st_ft['N'], st_nf['rate'], st_nf['N'],
            DEFAULT_THRESHOLDS,
        )
        st_all['flags'] = flags_all
        st_ft['flags'] = flags_ft
        st_nf['flags'] = flags_nf

        is_bench = bool(glossary['layers'][t['layer']]['is_benchmark'])
        if not is_bench:
            default_trend_counts[st_all['trend_class']] += 1
            strict_trend_counts[st_strict['trend_class']] += 1
            if st_all['trend_class'] != st_strict['trend_class']:
                threshold_diffs.append({
                    'id': tid, 'short_en': t['short_en'], 'short_zh': t['short_zh'],
                    'default': st_all['trend_class'], 'strict': st_strict['trend_class'],
                    'df': st_all['df'], 'delta_pp': st_all['delta_pp'],
                })
            if st_all['trend_class'] != st_ft['trend_class'] and st_all['df'] >= 10:
                fulltext_divergences.append({
                    'id': tid, 'short_en': t['short_en'], 'short_zh': t['short_zh'],
                    'all_class': st_all['trend_class'], 'fulltext_class': st_ft['trend_class'],
                    'all_eras': st_all['eras'], 'fulltext_eras': st_ft['eras'],
                    'all_delta_pp': st_all['delta_pp'], 'fulltext_delta_pp': st_ft['delta_pp'],
                })

        # Per-year & per-half-year raw (N, df, tf, rate)
        by_year = {}
        for y in years:
            ydocs = docs_by_year[y]
            ydf = sum(1 for d in ydocs if counts_by_doc[d['id']].get(tid, 0) > 0)
            ytf = sum(counts_by_doc[d['id']].get(tid, 0) for d in ydocs)
            by_year[y] = {'N': len(ydocs), 'df': ydf, 'tf': ytf, 'rate': safe_rate(ydf, len(ydocs))}

        by_half = {}
        for h in half_years:
            hdocs = docs_by_half[h]
            hdf = sum(1 for d in hdocs if counts_by_doc[d['id']].get(tid, 0) > 0)
            htf = sum(counts_by_doc[d['id']].get(tid, 0) for d in hdocs)
            by_half[h] = {'N': len(hdocs), 'df': hdf, 'tf': htf, 'rate': safe_rate(hdf, len(hdocs))}

        by_group = {}
        for g in group_keys:
            gdocs = docs_by_group[g]
            gdf = sum(1 for d in gdocs if counts_by_doc[d['id']].get(tid, 0) > 0)
            gtf = sum(counts_by_doc[d['id']].get(tid, 0) for d in gdocs)
            grate = safe_rate(gdf, len(gdocs))
            lift = None if (grate is None or not st_all['rate']) else (grate / st_all['rate'])
            if gdf > 0:
                by_group[g] = {'N': len(gdocs), 'df': gdf, 'tf': gtf, 'rate': grate, 'lift': lift}

        by_vendor = {}
        for v in vendor_keys:
            vdocs = docs_by_vendor[v]
            vdf = sum(1 for d in vdocs if counts_by_doc[d['id']].get(tid, 0) > 0)
            vtf = sum(counts_by_doc[d['id']].get(tid, 0) for d in vdocs)
            if vdf > 0:
                by_vendor[v] = {'N': len(vdocs), 'df': vdf, 'tf': vtf, 'rate': safe_rate(vdf, len(vdocs))}

        # Co-occurrences (PMI-weighted)
        co_scored = []
        if st_all['df'] >= 3:
            for oid, cab in cooc[tid].items():
                if cab < 3:
                    continue
                pmi = math.log2((cab * n_all) / max(1, st_all['df'] * term_df_all[oid]))
                if pmi > 0.25:
                    co_scored.append((pmi * math.log2(cab + 1), cab, pmi, oid))
        co_scored.sort(key=lambda x: (-x[0], -x[1], x[3]))
        top_cooc = [{'id': oid, 'docs': cab, 'pmi': round(pmi, 3)} for _, cab, pmi, oid in co_scored[:8]]

        # Hit documents sorted by tf desc, id asc
        hit_docs = sorted(
            ((counts_by_doc[d['id']][tid], d['id']) for d in docs if counts_by_doc[d['id']].get(tid, 0) > 0),
            key=lambda x: (-x[0], x[1]),
        )

        term_records.append({
            'id': tid,
            'label_en': t['label_en'], 'label_zh': t['label_zh'],
            'short_en': t['short_en'], 'short_zh': t['short_zh'],
            'layer': t['layer'], 'is_benchmark': is_bench,
            'domains': t['domains'],
            'aliases': {'ci': t['aliases_ci'], 'cs': t['aliases_cs'], 'zh': t.get('aliases_zh') or []},
            'exclude_phrases': t.get('exclude_phrases') or [],
            'definition_en': t['definition_en'], 'definition_zh': t['definition_zh'],
            'evolved_from': t.get('evolved_from') or [],
            'related': t.get('related') or [],
            'N': st_all['N'], 'df': st_all['df'], 'tf': st_all['tf'], 'rate': st_all['rate'],
            'trend_class': st_all['trend_class'],
            'trend_class_strict': st_strict['trend_class'],
            'flags': st_all['flags'],
            'delta_pp': st_all['delta_pp'],
            'd1_pp': st_all['d1_pp'], 'd2_pp': st_all['d2_pp'],
            'stratified': {'all': st_all, 'fulltext': st_ft, 'non_fulltext': st_nf},
            'by_year': by_year,
            'by_half_year': by_half,
            'by_group': by_group,
            'by_vendor': by_vendor,
            'top_cooccurrences': top_cooc,
            'top_docs': [{'id': did, 'tf': tf} for tf, did in hit_docs[:8]],
        })

    # Canonical deterministic term ordering: by overall df desc, tf desc, id asc
    term_records.sort(key=lambda r: (-r['df'], -r['tf'], r['id']))
    term_idx = {r['id']: i for i, r in enumerate(term_records)}

    # Compute lineage annual curves for both all and fulltext scopes (union of docs per stage)
    lineage_records = []
    for lin in glossary['lineages']:
        stages_out = []
        for st in lin['stages']:
            tids = set(st['term_ids'])
            by_yr_all = {}
            by_yr_ft = {}
            for y in years:
                yd_all = docs_by_year[y]
                hit_all = sum(1 for d in yd_all if any(counts_by_doc[d['id']].get(tid, 0) > 0 for tid in tids))
                by_yr_all[y] = {'N': len(yd_all), 'df': hit_all, 'rate': safe_rate(hit_all, len(yd_all))}
                yd_ft = [d for d in yd_all if d['text_scope'] == 'fulltext']
                hit_ft = sum(1 for d in yd_ft if any(counts_by_doc[d['id']].get(tid, 0) > 0 for tid in tids))
                by_yr_ft[y] = {'N': len(yd_ft), 'df': hit_ft, 'rate': safe_rate(hit_ft, len(yd_ft))}
            stages_out.append({**st, 'by_year': by_yr_all, 'by_year_fulltext': by_yr_ft})
        lineage_records.append({
            'id': lin['id'], 'name_en': lin['name_en'], 'name_zh': lin['name_zh'],
            'domain': lin.get('domain', 'all'), 'stages': stages_out,
        })

    # Composition by period (so readers see fulltext vs non_fulltext mix in every year & era!)
    year_composition = {}
    for y in years:
        yd = docs_by_year[y]
        year_composition[y] = {
            'N': len(yd),
            'fulltext': sum(1 for d in yd if d['text_scope'] == 'fulltext'),
            'abstract_or_excerpt': sum(1 for d in yd if d['text_scope'] == 'abstract_or_excerpt'),
            'web_overview': sum(1 for d in yd if d['text_scope'] == 'web_overview'),
        }
    era_composition = {}
    for e in ERAS:
        eid = e['id']
        ed = [d for d in docs if d['year'] and year_to_era_id(d['year']) == eid]
        era_composition[eid] = {
            'N': len(ed),
            'fulltext': sum(1 for d in ed if d['text_scope'] == 'fulltext'),
            'abstract_or_excerpt': sum(1 for d in ed if d['text_scope'] == 'abstract_or_excerpt'),
            'web_overview': sum(1 for d in ed if d['text_scope'] == 'web_overview'),
        }

    dated_iso = sorted(d['published_date'] for d in docs if d['published_date'])
    min_date = dated_iso[0] if dated_iso else None
    max_date = dated_iso[-1] if dated_iso else None
    latest_half = half_years[-1] if half_years else None
    latest_half_n = len(docs_by_half[latest_half]) if latest_half else 0

    meta = {
        'schema_version': SCHEMA_VERSION,
        'schema_migration': SCHEMA_MIGRATION_V1_TO_V2,
        'metric': {
            'primary_name_en': 'document mention rate',
            'primary_name_zh': '文档提及率',
            'formula': 'rate = df / N (unrounded float in [0, 1]; null when N == 0; 0.0 when N > 0 and df == 0)',
            'delta_pp_formula': 'delta_pp = 100 * (late_rate - early_rate)',
            'caveat_en': (
                'Document mention rate measures textual coverage inside the analysed corpus; '
                'it does not imply real-world adoption, actual usage, first invention, market share, or performance.'
            ),
            'caveat_zh': (
                '文档提及率仅反映所分析语料中的文本覆盖面，不代表技术采用率、实际使用、首次发明、市场份额或性能优劣。'
            ),
        },
        'filter_semantics': {
            'within_dimension': 'union',
            'across_dimensions': 'intersection',
            'empty_selection': 'unfiltered',
            'denominator_dimensions': ['groups', 'years', 'half_years', 'vendors', 'corpus_scope'],
            'term_visibility_dimensions': ['layers', 'include_benchmarks'],
            'note_en': 'Layer and benchmark filters only hide terms; they never remove documents from denominator N.',
            'note_zh': '技术层和评测开关仅裁剪可见词条，绝不让未命中词条的文档退出分母 N。',
        },
        'null_conventions': {
            'year_or_half_year': 'null means unknown at that precision (year-only dates have year != null and half_year == null).',
            'rate_or_delta_pp': 'null when a required denominator N == 0.',
            'reader_en_or_zh': 'null when no generated Pages HTML reader exists for the report; fall back to official_url or mark non-jumpable.',
            'official_url': 'null when no verified external https:// official URL is registered (never a repository PDF path).',
        },
        'groups': [[g, CATEGORY_GROUPS[g][0], CATEGORY_GROUPS[g][1], len(docs_by_group[g])] for g in group_keys],
        'uncategorized_docs': corpus_audit['uncategorized_documents'],
        'layers': [[k, glossary['layers'][k]['en'], glossary['layers'][k]['zh'], bool(glossary['layers'][k]['is_benchmark'])] for k in layer_keys],
        'vendors': [[v, VENDORS.get(v, v), len(docs_by_vendor[v])] for v in vendor_keys],
        'text_scopes': [[k, en, zh, sum(1 for d in docs if d['text_scope'] == k)] for k, en, zh in TEXT_SCOPES],
        'corpus_scopes': [[k, en, zh, len(scope_docs_map[k])] for k, en, zh in CORPUS_SCOPES],
        'years': [[y, len(docs_by_year[y])] for y in years],
        'half_years': [[h, len(docs_by_half[h])] for h in half_years],
        'year_composition': year_composition,
        'era_composition': era_composition,
        'date_coverage': {
            'total_docs': n_all,
            'dated_year_docs': sum(1 for d in docs if d['year'] is not None),
            'missing_year_docs': sum(1 for d in docs if d['year'] is None),
            'dated_half_year_docs': sum(1 for d in docs if d['half_year'] is not None),
            'missing_half_year_docs': sum(1 for d in docs if d['half_year'] is None),
            'precisions': corpus_audit['date_precisions'],
            'min_published_date': min_date,
            'max_published_date': max_date,
            'latest_half_year': latest_half,
            'latest_half_year_docs': latest_half_n,
            'latest_half_year_note_en': f'Latest half-year ({latest_half}) covers published dates up to {max_date}; never backfilled with future dates.',
            'latest_half_year_note_zh': f'最后一期半年（{latest_half}）覆盖至 {max_date}，未使用未来日期补齐。',
        },
        'eras': list(ERAS),
        'trend_classes': {k: list(v) for k, v in TREND_CLASS_LABELS.items()},
        'flags': {k: list(v) for k, v in FLAG_LABELS.items()},
        'trend_thresholds': DEFAULT_THRESHOLDS,
        'language_support': {
            'primary': 'en',
            'curated_chinese_aliases_terms': sum(1 for t in glossary['terms'] if t.get('aliases_zh')),
            'note_en': 'English prose/tables/captions are matched via word-bounded Unicode token trie; Chinese prose is matched only via explicit curated aliases_zh (display translations are never used as aliases). Other languages are not aliased.',
            'note_zh': '英文正文/表格/图注通过词边界 Unicode Token Trie 匹配；中文正文仅通过词典中显式维护的 aliases_zh 匹配（不把显示译名当别名）。其他语种暂未建立别名表。',
        },
    }

    # Build compact wordcloud.json arrays (UNTRUNCATED sparse vectors so live client aggregation == index.json!)
    wc_terms = [
        [
            r['id'], r['short_en'], r['short_zh'], r['label_en'], r['label_zh'],
            layer_idx[r['layer']], r['is_benchmark'], r['trend_class'], r['flags'],
            r['df'], r['tf'], r['rate'], r['delta_pp'],
        ]
        for r in term_records
    ]

    wc_docs = []
    doc_directory = []
    for d in docs:
        pairs = sorted(
            ((term_idx[tid], tf) for tid, tf in counts_by_doc[d['id']].items()),
            key=lambda x: (-x[1], x[0]),
        )
        wc_docs.append([
            d['id'],
            vendor_idx[d['vendor']],
            [group_idx[g] for g in d['groups']],
            d['year'],
            d['half_year'],
            TEXT_SCOPE_IDX[d['text_scope']],
            [[t_i, tf] for t_i, tf in pairs],
        ])
        doc_directory.append([
            d['id'],
            d['title'],
            vendor_idx[d['vendor']],
            d['published_date'],
            d['date_precision'],
            d['source_carrier'],
            d['text_scope'],
            d['reader_en'],
            d['official_url'],
            d['source_ids'],
        ])

    # Pre-computed presets (same unrounded metrics & trend_class rules; no rise_then_fall in period_rising!)
    non_bench = [r for r in term_records if not r['is_benchmark']]

    def make_preset(n_denom, rows, score_fn, limit=50):
        scored = []
        for r in rows:
            sc = score_fn(r)
            if sc is not None and sc > 0:
                scored.append((sc, r))
        scored.sort(key=lambda x: (-x[0], -x[1]['df'], -x[1]['tf'], x[1]['id']))
        return {
            'N': n_denom,
            'items': [[term_idx[r['id']], r['df'], r['tf'], r['rate'], round(sc, 6)] for sc, r in scored[:limit]],
        }

    def make_slice_preset(n_denom, rows, bucket_fn, score_fn, limit=45):
        scored = []
        for r in rows:
            b = bucket_fn(r)
            if not b or b['df'] < 2:
                continue
            sc = score_fn(b, r)
            if sc is not None and sc > 0:
                scored.append((sc, b, r))
        scored.sort(key=lambda x: (-x[0], -x[1]['df'], -x[1]['tf'], x[2]['id']))
        return {
            'N': n_denom,
            'items': [[term_idx[r['id']], b['df'], b['tf'], b['rate'], round(sc, 6)] for sc, b, r in scored[:limit]],
        }

    presets = {
        'overall_techniques': make_preset(n_all, non_bench, lambda r: r['rate'] or 0.0, 60),
        'overall_benchmarks': make_preset(n_all, [r for r in term_records if r['is_benchmark']], lambda r: r['rate'] or 0.0, 45),
        'emerging_techniques': make_preset(
            n_all,
            [r for r in non_bench if r['trend_class'] == 'emerging'],
            lambda r: r['delta_pp'] or 0.0, 45,
        ),
        'period_rising_techniques': make_preset(
            n_all,
            [r for r in non_bench if r['trend_class'] == 'period_rising'],
            lambda r: r['delta_pp'] or 0.0, 45,
        ),
        'rise_then_fall_techniques': make_preset(
            n_all,
            [r for r in non_bench if r['trend_class'] == 'rise_then_fall'],
            lambda r: (r['d1_pp'] or 0.0), 45,
        ),
        'period_declining_techniques': make_preset(
            n_all,
            [r for r in non_bench if r['trend_class'] == 'period_declining'],
            lambda r: -(r['delta_pp'] or 0.0), 45,
        ),
        'by_group': {
            g: make_slice_preset(
                len(docs_by_group[g]), non_bench,
                lambda r, gg=g: r['by_group'].get(gg),
                lambda b, r: (b['rate'] or 0.0) * math.sqrt(max(0.5, b['lift'] or 1.0)), 45,
            )
            for g in group_keys
        },
        'by_year': {
            y: make_slice_preset(
                len(docs_by_year[y]), non_bench,
                lambda r, yy=y: r['by_year'].get(yy),
                lambda b, r: (b['rate'] or 0.0) * math.log2(b['df'] + 1), 45,
            )
            for y in years
        },
    }

    # Lazy-loaded term-details.json (compact map keyed by term id, plus lineages)
    details_terms = {}
    for r in term_records:
        details_terms[r['id']] = {
            'definition_en': r['definition_en'],
            'definition_zh': r['definition_zh'],
            'aliases': r['aliases'],
            'domains': r['domains'],
            'evolved_from': r['evolved_from'],
            'related': r['related'],
            'stratified': r['stratified'],
            'top_cooccurrences': [[term_idx[c['id']], c['docs'], c['pmi']] for c in r['top_cooccurrences']],
        }

    zero_hit_terms = [r['id'] for r in term_records if r['df'] == 0]
    corpus_audit['zero_hit_glossary_terms_count'] = len(zero_hit_terms)
    corpus_audit['zero_hit_glossary_terms'] = zero_hit_terms

    # Compute COMPLETE content-bound data_version fingerprint covering ALL published frontend files
    # (meta, thresholds, terms, docs, presets, documents directory, definitions, aliases, stratified
    # stats, co-occurrences, and lineages) so ANY detail/config edit invalidates browser caches!
    fp_hasher = hashlib.sha256()
    fp_hasher.update(json.dumps(
        {
            'schema_version': SCHEMA_VERSION,
            'wordcloud': {'meta': meta, 'terms': wc_terms, 'docs': wc_docs, 'presets': presets},
            'documents': doc_directory,
            'term_details': {'terms': details_terms, 'lineages': lineage_records},
        },
        separators=(',', ':'), ensure_ascii=False, sort_keys=True,
    ).encode('utf-8'))
    data_version = fp_hasher.hexdigest()[:12]

    threshold_sensitivity = {
        'default_thresholds': {k: DEFAULT_THRESHOLDS[k] for k in ('min_period_n', 'min_support_df', 'min_change_pp', 'min_net_change_pp')},
        'strict_thresholds': {k: STRICT_THRESHOLDS[k] for k in ('min_period_n', 'min_support_df', 'min_change_pp', 'min_net_change_pp')},
        'technique_class_counts_default': dict(sorted(default_trend_counts.items())),
        'technique_class_counts_strict': dict(sorted(strict_trend_counts.items())),
        'reclassified_techniques_count': len(threshold_diffs),
        'reclassified_sample': sorted(threshold_diffs, key=lambda x: -x['df'])[:15],
    }

    fulltext_divergences.sort(key=lambda x: -(x['all_eras']['late']['df'] + x['all_eras']['mid']['df']))

    wordcloud_payload = {
        'schema_version': SCHEMA_VERSION,
        'data_version': data_version,
        'meta': meta,
        'terms': wc_terms,
        'docs': wc_docs,
        'presets': presets,
    }

    documents_payload = {
        'schema_version': SCHEMA_VERSION,
        'data_version': data_version,
        'columns': ['id', 'title', 'vendor_idx', 'published_date', 'date_precision',
                    'source_carrier', 'text_scope', 'reader_en', 'official_url', 'source_ids'],
        'docs': doc_directory,
    }

    term_details_payload = {
        'schema_version': SCHEMA_VERSION,
        'data_version': data_version,
        'terms': details_terms,
        'lineages': lineage_records,
    }

    index_payload = {
        'schema_version': SCHEMA_VERSION,
        'data_version': data_version,
        'glossary_path': 'terms/glossary.json',
        'meta': meta,
        'audit': {
            **corpus_audit,
            'threshold_sensitivity': threshold_sensitivity,
            'fulltext_vs_all_divergences_count': len(fulltext_divergences),
            'fulltext_vs_all_divergences': fulltext_divergences[:25],
        },
        'layers': glossary['layers'],
        'lineages': lineage_records,
        'terms': term_records,
    }

    return wordcloud_payload, documents_payload, term_details_payload, index_payload


# ── bilingual reports ─────────────────────────────────────────────────────

def _fmt_pct(rate):
    return 'N/A' if rate is None else f'{rate * 100.0:.1f}%'


def _fmt_pp(val):
    return 'N/A' if val is None else f'{val:+.1f}pp'


def render_reports(index_payload):
    """Render synchronized bilingual Markdown reports sharing the exact same numbers & ordering."""
    meta = index_payload['meta']
    audit = index_payload['audit']
    terms = index_payload['terms']
    non_bench = [t for t in terms if not t['is_benchmark']]
    benchmarks = [t for t in terms if t['is_benchmark']]
    dc = meta['date_coverage']
    th = meta['trend_thresholds']
    sens = audit['threshold_sensitivity']
    divs = audit['fulltext_vs_all_divergences']
    term_lkp = {t['id']: t for t in terms}

    def build(zh):
        t_lbl = lambda k: TREND_CLASS_LABELS[k][1 if zh else 0]
        l_lbl = lambda k: index_payload['layers'][k]['zh' if zh else 'en']
        lines = []
        if zh:
            lines += [
                '# AI Frontier 术语分析与时代演进报告',
                '',
                f"[English](REPORT.md) · 接口文档：[README.md](README.md) · 数据版本：`{index_payload['data_version']}` (schema v{SCHEMA_VERSION})",
                '',
                f"> 统计单位：去重后的有效统计文档共 **{dc['total_docs']} 篇**（全文 {meta['text_scopes'][0][3]} 篇 / PDF 摘要节选 {meta['text_scopes'][1][3]} 篇 / 官方网页原文 {meta['text_scopes'][2][3]} 篇；保留有效但零命中文档 {audit['zero_hit_valid_documents_count']} 篇，排除空/占位文档 {audit['excluded_count']} 篇）。"
                f"收录规范术语 **{len(terms)} 个**（命中 {sum(1 for t in terms if t['df'] > 0)} 个，总提及 {sum(t['tf'] for t in terms):,} 次）。",
                '> 口径声明：本报告全部比例均指**文档提及率**（`rate = df / N`），仅衡量语料文本覆盖面，不代表实际采用率、使用量、首次发明、市场份额或模型性能。',
                '',
                '## 一、语料审计、日期规则与样本构成',
                '',
                f"- **来源去重**：`abstracts/index.json`（{audit['raw_abstracts_entries']} 条）+ `reader-content/index.json`（{audit['raw_reader_content_entries']} 条）合并去重；同论文多版本合并 {audit['version_merges_count']} 组、同厂商完全相同正文去重 {audit['exact_body_merges_count']} 组、补充无摘要页的归档全文 {audit['reader_content_only_added']} 篇、排除 `no_summary_identified` 空占位 {audit['excluded_count']} 篇，得到 **{dc['total_docs']} 篇**去重统计文档。",
                f"- **严格报告发表日期**：仅采信 `catalog.csv` / `sources.json` 中的报告发表日（禁止使用模型发布日、版本号或抓取日）。有年份 {dc['dated_year_docs']} 篇、缺年份 {dc['missing_year_docs']} 篇；有半年精度 {dc['dated_half_year_docs']} 篇、缺半年精度 {dc['missing_half_year_docs']} 篇；日期覆盖 `{dc['min_published_date']}` 至 `{dc['max_published_date']}`（{dc['latest_half_year_note_zh']}）。日期未知文档计入总体分母 `N`，不进入时间分桶。",
                f"- **类别证据**：仅依据 `model-coverage.json` 与 `model-history.json` 映射至 9 大官方分类；无分类证据的 **{meta['uncategorized_docs']} 篇**文档保留在总体中，不做标题猜测。",
                f"- **语言支持**：{meta['language_support']['note_zh']}",
                '',
                '### 分期样本构成（全文 vs 非全文）',
                '',
                '| 分期 | 年份范围 | 全语料 N | 全文 N | PDF 摘要/节选 N | 官方网页 N | 全文占比 |',
                '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
            ]
        else:
            lines += [
                '# AI Frontier Technical Terminology & Era Evolution Report',
                '',
                f"[中文](REPORT_CN.md) · Frontend Contract: [README.md](README.md) · Data Version: `{index_payload['data_version']}` (schema v{SCHEMA_VERSION})",
                '',
                f"> Statistical unit: **{dc['total_docs']} deduplicated valid documents** ({meta['text_scopes'][0][3]} full text / {meta['text_scopes'][1][3]} PDF abstract or excerpt / {meta['text_scopes'][2][3]} official web overview; {audit['zero_hit_valid_documents_count']} valid zero-hit documents kept in denominator; {audit['excluded_count']} empty/placeholder stubs excluded). "
                f"Curated glossary: **{len(terms)} canonical terms** ({sum(1 for t in terms if t['df'] > 0)} matched, {sum(t['tf'] for t in terms):,} total mentions).",
                '> Metric caveat: Every rate in this report is a **document mention rate** (`rate = df / N`) measuring textual coverage inside the analysed corpus — never real-world adoption, usage, invention date, market share, or model performance.',
                '',
                '## 1. Corpus Audit, Strict Date Policy & Sample Composition',
                '',
                f"- **Deduplication**: Merged `abstracts/index.json` ({audit['raw_abstracts_entries']}) and `reader-content/index.json` ({audit['raw_reader_content_entries']}): collapsed {audit['version_merges_count']} multi-revision arXiv groups and {audit['exact_body_merges_count']} identical-body web pairs, added {audit['reader_content_only_added']} archive full-text reports without Pages summary cards, and excluded {audit['excluded_count']} empty/placeholder stubs → **{dc['total_docs']}** statistical documents.",
                f"- **Strict report publication dates**: Taken only from `catalog.csv` / `sources.json` (never model release dates, file versions, or retrieval dates). Year known: {dc['dated_year_docs']}, unknown: {dc['missing_year_docs']}; half-year known: {dc['dated_half_year_docs']}, unknown: {dc['missing_half_year_docs']}; span `{dc['min_published_date']}` to `{dc['max_published_date']}` ({dc['latest_half_year_note_en']}). Undated documents remain in overall `N` and are excluded from time buckets.",
                f"- **Category mapping**: Evidence-backed only from `model-coverage.json` and `model-history.json`; **{meta['uncategorized_docs']}** uncategorized documents stay in overall `N` without heuristic guessing.",
                f"- **Language support**: {meta['language_support']['note_en']}",
                '',
                '### Period Sample Composition (Fulltext vs Non-Fulltext)',
                '',
                '| Era | Years | All N | Fulltext N | PDF Excerpt N | Web Overview N | Fulltext Share |',
                '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
            ]

        for e in ERAS:
            ec = meta['era_composition'][e['id']]
            ft_sh = _fmt_pct(safe_rate(ec['fulltext'], ec['N']))
            yr_rng = f"{e['start_year']}–{e['end_year']}" if e['end_year'] else f"{e['start_year']}+"
            lines.append(f"| `{e['id']}` ({e['label_zh' if zh else 'label_en']}) | {yr_rng} | {ec['N']} | {ec['fulltext']} | {ec['abstract_or_excerpt']} | {ec['web_overview']} | {ft_sh} |")

        # Section 2: Three-period trend taxonomy & strictly separated lists
        lines += [
            '',
            '## 二、三期趋势分类与分层对照（分期结果，非逐年断言）' if zh else '## 2. Three-Period Trend Classification & Stratified Comparison',
            '',
            (f"阈值配置（`default`）：每期 `N >= {th['min_period_n']}`、三期合计 `df >= {th['min_support_df']}`、早期与中期均 `< {th['emerging_prior_max_rate']*100:.0f}%` 且近期跃升归为独立的 `emerging`（近期兴起 `▁▁█`），有效步进/净变化 `>= {th['min_change_pp']:.1f}pp`（精确有理数比较、含等号）。"
             f"判断优先级：缺期 → 样本不足 → 近期兴起 → 先升后降 → 下降后复苏 → 连续上升 → 连续下降 → 基本稳定 → 其他变化。零基期不计无限倍增，仅作独立标记。"
             if zh else
             f"Thresholds (`default`): `N >= {th['min_period_n']}` per era, total dated `df >= {th['min_support_df']}`, early and mid both `< {th['emerging_prior_max_rate']*100:.0f}%` with a late jump classified as `emerging` (`▁▁█`), effective step/net shift `>= {th['min_change_pp']:.1f}pp` (exact rational comparison, inclusive). "
             f"Priority: `missing_period` → `insufficient_sample` → `emerging` → `rise_then_fall` → `fall_then_rise` → `period_rising` → `period_declining` → `stable` → `other_change`. Zero early baselines are flagged independently without infinite multipliers."),
            '',
            '### 2.1 近期兴起技术（`emerging` `▁▁█`，早/中期均 <2% 且 2025+ 有效跃升）' if zh else '### 2.1 Emerging Techniques (`emerging` `▁▁█`, <2% in early & mid, breakout in 2025+)',
            '',
            ('| 术语 | 技术层 | 2022–23 | 2024 | 2025+ | 首尾净变化 | 仅全文标签 | 全语料 df |'
             if zh else
             '| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |'),
            '| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |',
        ]
        emerg = sorted([t for t in non_bench if t['trend_class'] == 'emerging'], key=lambda t: (-(t['delta_pp'] or 0.0), -t['df'], t['id']))
        for t in emerg[:20]:
            ea = t['stratified']['all']['eras']
            lines.append(
                f"| {t['label_zh' if zh else 'label_en']} | {l_lbl(t['layer'])} | "
                f"{_fmt_pct(ea['early']['rate'])} | {_fmt_pct(ea['mid']['rate'])} | {_fmt_pct(ea['late']['rate'])} | "
                f"{_fmt_pp(t['delta_pp'])} | {t_lbl(t['stratified']['fulltext']['trend_class'])} | {t['df']} |"
            )

        lines += [
            '',
            '### 2.2 连续上升技术（`period_rising` `▁▄█`，按首尾净变化降序）' if zh else '### 2.2 Rising Techniques (`period_rising` `▁▄█`, sorted by net change)',
            '',
            ('| 术语 | 技术层 | 2022–23 | 2024 | 2025+ | 首尾净变化 | 仅全文标签 | 全语料 df |'
             if zh else
             '| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |'),
            '| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |',
        ]
        rising = sorted([t for t in non_bench if t['trend_class'] == 'period_rising'], key=lambda t: (-(t['delta_pp'] or 0.0), -t['df'], t['id']))
        for t in rising[:20]:
            ea = t['stratified']['all']['eras']
            lines.append(
                f"| {t['label_zh' if zh else 'label_en']} | {l_lbl(t['layer'])} | "
                f"{_fmt_pct(ea['early']['rate'])} | {_fmt_pct(ea['mid']['rate'])} | {_fmt_pct(ea['late']['rate'])} | "
                f"{_fmt_pp(t['delta_pp'])} | {t_lbl(t['stratified']['fulltext']['trend_class'])} | {t['df']} |"
            )

        lines += [
            '',
            '### 2.3 先升后降技术（`rise_then_fall` `▁█▄`，绝不混入连续上升榜）' if zh else '### 2.3 Rose-Then-Fell Techniques (`rise_then_fall` `▁█▄`, separated from rising)',
            '',
            ('| 术语 | 技术层 | 2022–23 | 2024 | 2025+ | 早→中 | 中→近 | 仅全文标签 | 全语料 df |'
             if zh else
             '| Term | Layer | 2022–23 | 2024 | 2025+ | Early→Mid | Mid→Late | Fulltext Class | All df |'),
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |',
        ]
        rtf = sorted([t for t in non_bench if t['trend_class'] == 'rise_then_fall'], key=lambda t: (-(t['d1_pp'] or 0.0), -t['df'], t['id']))
        for t in rtf[:20]:
            ea = t['stratified']['all']['eras']
            lines.append(
                f"| {t['label_zh' if zh else 'label_en']} | {l_lbl(t['layer'])} | "
                f"{_fmt_pct(ea['early']['rate'])} | {_fmt_pct(ea['mid']['rate'])} | {_fmt_pct(ea['late']['rate'])} | "
                f"{_fmt_pp(t['d1_pp'])} | {_fmt_pp(t['d2_pp'])} | {t_lbl(t['stratified']['fulltext']['trend_class'])} | {t['df']} |"
            )

        lines += [
            '',
            '### 2.4 连续下降技术（`period_declining` `█▄▁`，按首尾净变化排序）' if zh else '### 2.4 Declining Techniques (`period_declining` `█▄▁`, sorted by net change)',
            '',
            ('| 术语 | 技术层 | 2022–23 | 2024 | 2025+ | 首尾净变化 | 仅全文标签 | 全语料 df |'
             if zh else
             '| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |'),
            '| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |',
        ]
        decl = sorted([t for t in non_bench if t['trend_class'] == 'period_declining'], key=lambda t: ((t['delta_pp'] or 0.0), -t['df'], t['id']))
        for t in decl[:15]:
            ea = t['stratified']['all']['eras']
            lines.append(
                f"| {t['label_zh' if zh else 'label_en']} | {l_lbl(t['layer'])} | "
                f"{_fmt_pct(ea['early']['rate'])} | {_fmt_pct(ea['mid']['rate'])} | {_fmt_pct(ea['late']['rate'])} | "
                f"{_fmt_pp(t['delta_pp'])} | {t_lbl(t['stratified']['fulltext']['trend_class'])} | {t['df']} |"
            )

        # Fulltext vs All stratified divergence analysis
        lines += [
            '',
            '### 2.5 全语料 vs 仅全文口径的趋势分歧（偏差提示）' if zh else '### 2.5 All-Corpus vs Fulltext-Only Trend Divergences (Composition Bias Check)',
            '',
            (f"全文比短摘要/网页更容易命中细粒度技术词。在 `df >= 10` 的非基准技术中，共 **{audit['fulltext_vs_all_divergences_count']} 个**术语在“仅全文”口径下分期类别发生变化（下表列举代表项）："
             if zh else
             f"Full-text documents surface fine-grained terms at higher mention rates than short abstracts or web overviews. Among non-benchmark techniques with `df >= 10`, **{audit['fulltext_vs_all_divergences_count']}** shift trend class under `fulltext`-only (representative examples below):"),
            '',
            ('| 术语 | 全语料类别 | 仅全文类别 | 全语料首尾净变化 | 仅全文首尾净变化 |'
             if zh else
             '| Term | All-Corpus Class | Fulltext-Only Class | All Net Delta | Fulltext Net Delta |'),
            '| --- | --- | --- | ---: | ---: |',
        ]
        for dv in divs[:12]:
            lines.append(
                f"| {dv['short_zh' if zh else 'short_en']} | {t_lbl(dv['all_class'])} | {t_lbl(dv['fulltext_class'])} | "
                f"{_fmt_pp(dv['all_delta_pp'])} | {_fmt_pp(dv['fulltext_delta_pp'])} |"
            )

        # Threshold sensitivity comparison
        lines += [
            '',
            '### 2.6 阈值敏感性对照（`default` vs `strict`）' if zh else '### 2.6 Threshold Sensitivity Comparison (`default` vs `strict`)',
            '',
            (f"对比两组合理阈值：`default`（`min_period_n=10, min_support_df=5, min_change_pp=3.0`）与 `strict`（`min_period_n=15, min_support_df=10, min_change_pp=5.0`），共 **{sens['reclassified_techniques_count']} 个**技术术语发生类别迁移："
             if zh else
             f"Comparing `default` (`min_period_n=10, min_support_df=5, min_change_pp=3.0`) against `strict` (`min_period_n=15, min_support_df=10, min_change_pp=5.0`), **{sens['reclassified_techniques_count']}** non-benchmark techniques change class:"),
            '',
            ('| 趋势类别 | `default` 术语数 | `strict` 术语数 |' if zh else '| Trend Class | `default` Count | `strict` Count |'),
            '| --- | ---: | ---: |',
        ]
        for ck in TREND_CLASS_LABELS:
            c1 = sens['technique_class_counts_default'].get(ck, 0)
            c2 = sens['technique_class_counts_strict'].get(ck, 0)
            if c1 or c2:
                lines.append(f"| `{ck}` ({t_lbl(ck)}) | {c1} | {c2} |")

        # Section 3: Benchmarks generational shift
        lines += [
            '',
            '## 三、评测基准三期变化（按首尾净变化）' if zh else '## 3. Benchmark Generational Shift (Sorted by Early→Late Net Delta)',
            '',
            ('| 基准 | 2022–23 | 2024 | 2025+ | 首尾净变化 | 分期类别 | 全语料 df |'
             if zh else
             '| Benchmark | 2022–23 | 2024 | 2025+ | Net Delta | Trend Class | All df |'),
            '| --- | ---: | ---: | ---: | ---: | --- | ---: |',
        ]
        b_elig = [t for t in benchmarks if t['df'] >= 8 and t['delta_pp'] is not None]
        b_up = sorted(b_elig, key=lambda t: (-t['delta_pp'], -t['df'], t['id']))[:10]
        b_dn = sorted(b_elig, key=lambda t: (t['delta_pp'], -t['df'], t['id']))[:10]
        seen_b = set()
        for t in b_up + b_dn:
            if t['id'] in seen_b:
                continue
            seen_b.add(t['id'])
            ea = t['stratified']['all']['eras']
            lines.append(
                f"| {t['short_zh' if zh else 'short_en']} | "
                f"{_fmt_pct(ea['early']['rate'])} | {_fmt_pct(ea['mid']['rate'])} | {_fmt_pct(ea['late']['rate'])} | "
                f"{_fmt_pp(t['delta_pp'])} | {t_lbl(t['trend_class'])} | {t['df']} |"
            )

        # Section 4: Technology lineages
        lines += [
            '',
            '## 四、14 条核心技术演进谱系（实测年度文档提及率）' if zh else '## 4. Technology Evolution Lineages (Measured Annual Document Mention Rate)',
            '',
        ]
        yrs_hdr = [y for y, _ in meta['years']]
        for lin in index_payload['lineages']:
            lines.append(f"### {lin['name_zh' if zh else 'name_en']}")
            lines.append('')
            lines.append(('| 阶段 | 代表术语 | ' if zh else '| Stage | Representative Terms | ') + ' | '.join(yrs_hdr) + ' |')
            lines.append('| --- | --- | ' + ' | '.join(['---:'] * len(yrs_hdr)) + ' |')
            for st in lin['stages']:
                lbl = f"{st.get('era', '')} {st.get('label_zh' if zh else 'label_en', '')}".strip()
                tnames = ', '.join(term_lkp[tid]['short_zh' if zh else 'short_en'] for tid in st['term_ids'] if tid in term_lkp)
                rates = [_fmt_pct(st['by_year'].get(y, {}).get('rate')) for y in yrs_hdr]
                lines.append(f"| {lbl} | {tnames} | " + ' | '.join(rates) + ' |')
            lines.append('')

        # Section 5: 9 Official categories
        lines += [
            '## 五、九大官方分类高频与特征技术（仅基于注册表证据）' if zh else '## 5. High-Frequency & Signature Techniques by Official Category',
            '',
        ]
        for g, gen, gzh, g_n in meta['groups']:
            lines.append(f"### {gzh if zh else gen} (`{g}`, N={g_n})")
            lines.append('')
            rows = [t for t in non_bench if g in t['by_group'] and t['by_group'][g]['df'] >= 2]
            rows.sort(key=lambda t: (-(t['by_group'][g]['rate'] * math.sqrt(max(0.5, t['by_group'][g]['lift'] or 1.0))), -t['by_group'][g]['df'], t['id']))
            items = [
                f"**{t['short_zh' if zh else 'short_en']}** ({t['by_group'][g]['df']}/{g_n} = {_fmt_pct(t['by_group'][g]['rate'])}, ×{t['by_group'][g]['lift']:.1f})"
                for t in rows[:14]
            ]
            lines.append(' · '.join(items) if items else ('（无）' if zh else '(none)'))
            lines.append('')

        return '\n'.join(lines).rstrip() + '\n'

    return build(False), build(True)


# ── candidate discovery (read-only) ───────────────────────────────────────

def discover_new_candidates(glossary, docs, top_k=40):
    """Surface high-DF uncataloged acronyms/CamelCase terms without writing to glossary."""
    covered = set()
    for t in glossary['terms']:
        for a in (t.get('aliases_ci') or []) + (t.get('aliases_cs') or []):
            covered.add(a.lower())
            toks = tokenize_cs(a)
            if len(toks) == 1:
                covered.add(toks[0].lower())
    acr_rx = re.compile(r'\b([A-Z][A-Z0-9\-]{2,7}|[A-Z][a-z]+[A-Z][A-Za-z0-9\-]{1,14})\b')
    noise = {
        'AI','LLM','LLMs','VLM','VLMs','GPU','GPUs','CPU','CPUs','TPU','TPUs','API','URL','PDF','RGB','FPS','IEEE','CVPR',
        'ICCV','ECCV','ICLR','ICML','NeurIPS','AAAI','ACL','EMNLP','ICRA','IROS','CoRL','RSS','CVF','PMLR','ACM','OpenAI',
        'Google','DeepMind','Meta','NVIDIA','Microsoft','Amazon','AWS','Anthropic','Mistral','Cohere','ByteDance','Qwen',
        'DeepSeek','Tencent','Moonshot','Kimi','MiniMax','Zhipu','StepFun','AgiBot','Galaxea','Skild','Figure','Toyota',
        'GitHub','Hugging','GPT','Claude','Gemini','Llama','Gemma','Grok','Nova','Hunyuan','Seed','GLM','Nemotron','Cosmos',
        'Phi','SOTA','HTML','JSON','YAML','CUDA','PyTorch','JAX','Python','Linux','Docker','HTTP','HTTPS','UTF','MIT','Apache',
        'VRAM','ChatGPT','GPT-3','GPT-4','GPT-5','DeepSeek-V3','DeepSeek-R1','DeepSeek-AI','USA','NLP','STEM','JavaScript',
    }
    acr_df = collections.Counter()
    acr_late = collections.Counter()
    for d in docs:
        hits = {m.group(1).strip('-') for m in acr_rx.finditer(d['cleaned_text'])}
        for h in hits:
            if h in noise or h.lower() in covered or h.isdigit():
                continue
            acr_df[h] += 1
            if d['year'] and year_to_era_id(d['year']) == 'late':
                acr_late[h] += 1
    print(f'Top {top_k} uncataloged acronyms/CamelCase candidates (overall df | 2025+ df; read-only, glossary unchanged):')
    for tok, df in acr_df.most_common(top_k):
        print(f'  {tok:22s} df={df:3d} (2025+: {acr_late[tok]:3d})')


# ── validation & CLI ──────────────────────────────────────────────────────

def _validate_outputs(wc, docs_dir, details, index):
    """Cross-check invariants across all generated JSON artifacts."""
    errors = []
    dv = wc['data_version']
    for name, obj in (('documents.json', docs_dir), ('term-details.json', details), ('index.json', index)):
        if obj.get('data_version') != dv:
            errors.append(f'{name}: data_version mismatch ({obj.get("data_version")} != {dv})')
        if obj.get('schema_version') != SCHEMA_VERSION:
            errors.append(f'{name}: schema_version != {SCHEMA_VERSION}')

    n_docs = len(wc['docs'])
    n_terms = len(wc['terms'])
    if len(docs_dir['docs']) != n_docs:
        errors.append(f'documents.json length {len(docs_dir["docs"])} != wordcloud docs {n_docs}')
    if len(details['terms']) != n_terms or len(index['terms']) != n_terms:
        errors.append('term count mismatch across wordcloud/term-details/index')

    # Verify doc alignment, valid indices, zero PDF links, and exact count invariants
    agg_df = [0] * n_terms
    agg_tf = [0] * n_terms
    for i, (wd, dd) in enumerate(zip(wc['docs'], docs_dir['docs'])):
        if wd[0] != dd[0]:
            errors.append(f'doc index {i} id mismatch: {wd[0]} != {dd[0]}')
            break
        if dd[7] and dd[7].endswith('.pdf'):
            errors.append(f'doc {dd[0]} leaks PDF route in reader_en')
        if dd[8] and not dd[8].startswith('https://'):
            errors.append(f'doc {dd[0]} has non-https official_url: {dd[8]}')
        seen_t = set()
        for tidx, tf in wd[6]:
            if not (0 <= tidx < n_terms) or tf < 1 or tidx in seen_t:
                errors.append(f'doc {wd[0]} invalid sparse pair ({tidx}, {tf})')
                break
            seen_t.add(tidx)
            agg_df[tidx] += 1
            agg_tf[tidx] += tf

    for tidx, (wt, it) in enumerate(zip(wc['terms'], index['terms'])):
        if wt[0] != it['id']:
            errors.append(f'term index {tidx} id mismatch: {wt[0]} != {it["id"]}')
            break
        if agg_df[tidx] != wt[9] or agg_tf[tidx] != wt[10]:
            errors.append(f'term {wt[0]} sparse sum ({agg_df[tidx]},{agg_tf[tidx]}) != summary ({wt[9]},{wt[10]})')
        if not (0 <= wt[9] <= n_docs and wt[10] >= wt[9]):
            errors.append(f'term {wt[0]} violates 0<=df<=N and tf>=df')
        expected_rate = safe_rate(wt[9], n_docs)
        if wt[11] != expected_rate:
            errors.append(f'term {wt[0]} rate mismatch')

    if errors:
        raise ValueError('Generated output invariant failure:\n  - ' + '\n  - '.join(errors[:25]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='Read-only validation and freshness check (non-zero on error/drift).')
    parser.add_argument('--discover-new', action='store_true', help='Surface high-df uncataloged candidates without modifying glossary.')
    args = parser.parse_args()

    t0 = time.time()
    if args.discover_new:
        glossary = json.loads(GLOSSARY_PATH.read_text(encoding='utf-8'))
        validate_glossary(glossary)
        docs, _ = load_corpus_documents(ROOT)
        discover_new_candidates(glossary, docs)
        return

    wc, docs_dir, details, index = build_all(ROOT)
    _validate_outputs(wc, docs_dir, details, index)
    report_en, report_cn = render_reports(index)

    outputs = {
        WORDCLOUD_PATH: json.dumps(wc, separators=(',', ':'), ensure_ascii=False) + '\n',
        DOCUMENTS_PATH: json.dumps(docs_dir, separators=(',', ':'), ensure_ascii=False) + '\n',
        TERM_DETAILS_PATH: json.dumps(details, separators=(',', ':'), ensure_ascii=False) + '\n',
        INDEX_PATH: json.dumps(index, indent=1, ensure_ascii=False) + '\n',
        REPORT_EN_PATH: report_en,
        REPORT_CN_PATH: report_cn,
    }

    if args.check:
        problems = []
        for path, expected in outputs.items():
            if not path.is_file():
                problems.append(f'missing file: {path.relative_to(ROOT).as_posix()}')
            elif path.read_text(encoding='utf-8') != expected:
                problems.append(f'stale file: {path.relative_to(ROOT).as_posix()}')
        if problems:
            raise SystemExit('FAIL (run python scripts/build_terms.py):\n  - ' + '\n  - '.join(problems))
        print(
            f"PASS: schema=v{SCHEMA_VERSION}, data_version={wc['data_version']}, "
            f"docs={len(wc['docs'])}, terms={len(wc['terms'])} "
            f"(matched={sum(1 for t in index['terms'] if t['df'] > 0)}, zero_hit={len(index['audit']['zero_hit_glossary_terms'])}), "
            f"mentions={sum(t['tf'] for t in index['terms']):,} ({time.time() - t0:.2f}s)"
        )
        return

    TERMS_DIR.mkdir(parents=True, exist_ok=True)
    for path, content in outputs.items():
        path.write_text(content, encoding='utf-8')

    elapsed = time.time() - t0
    print(
        f"Built schema=v{SCHEMA_VERSION} data_version={wc['data_version']} in {elapsed:.2f}s: "
        f"docs={len(wc['docs'])} (ft={meta_scope(wc, 'fulltext')}, ex={meta_scope(wc, 'abstract_or_excerpt')}, web={meta_scope(wc, 'web_overview')}), "
        f"terms={len(wc['terms'])} (matched={sum(1 for t in index['terms'] if t['df'] > 0)}), "
        f"mentions={sum(t['tf'] for t in index['terms']):,}"
    )


def meta_scope(wc, key):
    for row in wc['meta']['text_scopes']:
        if row[0] == key:
            return row[3]
    return 0


if __name__ == '__main__':
    main()
