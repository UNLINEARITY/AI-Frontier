"""Build a reader's editable fulltext.md from the arXiv LaTeX source instead of OCR.

For every report whose e-print record in ``arxiv-sources.json`` has LaTeX
sources, this script:

1. picks the main document, expands ``\\input``/``\\include`` and splices the
   ``.bbl`` bibliography the authors compiled (so citation numbers match the
   PDF),
2. resolves ``\\ref``-style cross references and ``\\cite``-style citations
   from the document's own counters into plain numbers, numbers section
   titles and captions the way the PDF prints them,
3. converts the document with pandoc (GitHub-flavoured Markdown with
   ``$...$`` math) and renders every referenced figure — vector PDF pages
   included — to a committed WebP in the package's ``images/`` directory,
4. writes ``reader-content/<vendor>/<slug>/fulltext.md`` with arXiv provenance
   in its front matter, updates the package index and removes the OCR-derived
   images that are no longer referenced.

The local OCR workspace under ``ocr/`` is deleted for converted reports with
``--prune-ocr``. An existing fulltext.md is never overwritten unless
``--overwrite`` is given, so a contributor's edits always win.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from textfold_sources import checksum  # noqa: E402

MANIFEST = ROOT / 'arxiv-sources.json'
INDEX = ROOT / 'reader-content/index.json'
REPORT = ROOT / '.cache/arxiv-fulltext-report.json'
MAX_SIDE = 2000
WEBP_QUALITY = 82
PDF_DPI = 220
PANDOC = shutil.which('pandoc') or 'pandoc'
EPSTOPDF = shutil.which('epstopdf') or shutil.which('repstopdf')
RSVG = shutil.which('rsvg-convert')

TEMPLATE = """$if(title)$# $title$

$endif$$if(author)$
$for(author)$$author$$sep$, $endfor$

$endif$$if(date)$
$date$

$endif$$if(abstract)$
**Abstract**

$abstract$

$endif$$body$
"""

SECTION_LEVELS = {'part': 1, 'chapter': 2, 'section': 3, 'subsection': 4, 'subsubsection': 5, 'paragraph': 6, 'subparagraph': 7}
FLOAT_KIND = {'figure': 'figure', 'figure*': 'figure', 'table': 'table', 'table*': 'table', 'longtable': 'table',
              'longtable*': 'table', 'wrapfigure': 'figure', 'wraptable': 'table', 'algorithm': 'algorithm',
              'algorithm*': 'algorithm', 'listing': 'listing', 'lstlisting': 'listing', 'scheme': 'scheme',
              'subtable': 'table'}
FLOAT_COUNTER = {'figure': 'figure', 'table': 'table', 'algorithm': 'algorithm', 'listing': 'listing', 'scheme': 'scheme'}
CAPTION_PREFIX = {'figure': 'Figure', 'table': 'Table', 'algorithm': 'Algorithm', 'listing': 'Listing', 'scheme': 'Scheme'}
REF_PREFIX = {'figure': 'Fig.', 'table': 'Table', 'algorithm': 'Algorithm', 'listing': 'Listing', 'scheme': 'Scheme',
              'section': 'Sec.', 'subsection': 'Sec.', 'subsubsection': 'Sec.', 'chapter': 'Chap.', 'part': 'Part',
              'paragraph': '', 'subparagraph': '', 'equation': 'Eq.'}
KIND_WORD = {'figure': 'Figure', 'table': 'Table', 'algorithm': 'Algorithm', 'listing': 'Listing', 'scheme': 'Scheme',
             'section': 'Section', 'subsection': 'Section', 'subsubsection': 'Section', 'chapter': 'Chapter',
             'part': 'Part', 'paragraph': 'Paragraph', 'subparagraph': 'Paragraph', 'equation': 'Equation',
             'subfigure': 'Figure', 'theorem': 'Theorem'}
EQUATION_ENVS = {'equation', 'equation*', 'align', 'align*', 'gather', 'gather*', 'eqnarray', 'eqnarray*', 'alignat',
                 'alignat*', 'flalign', 'flalign*', 'multiline', 'multline', 'multline*', 'displaymath', 'math', 'split'}
STARRED_EQ = {'equation*', 'align*', 'gather*', 'eqnarray*', 'alignat*', 'flalign*', 'multline*', 'displaymath', 'math', 'split'}
MULTI_LINE_EQ = {'align', 'align*', 'gather', 'gather*', 'eqnarray', 'eqnarray*', 'alignat', 'alignat*', 'flalign',
                 'flalign*', 'multiline', 'multline', 'multline*', 'split'}
THEOREM_DEFAULTS = ['theorem', 'lemma', 'proposition', 'corollary', 'definition', 'assumption', 'remark', 'example',
                    'claim', 'fact', 'observation', 'conjecture', 'notation', 'problem', 'question', 'exercise',
                    'property', 'hypothesis', 'criterion', 'principle', 'result', 'summary', 'note', 'case']
IMAGE_SUFFIXES = {'.pdf', '.png', '.jpg', '.jpeg', '.eps', '.ps', '.svg', '.gif', '.tif', '.tiff', '.bmp', '.wbmp', '.pdf_tex'}


def _alarm(signum, frame):
    raise TimeoutError('per-report time limit')


# ── text helpers ──────────────────────────────────────────────────────────

def read(path):
    return Path(path).read_text(encoding='utf-8', errors='replace')


def strip_comments(text):
    r"""Drop LaTeX comments together with the line end they swallow. An escaped \% stays, and so does a
    percent escape glued to a URL path (``\url{...%20...}``): a "%" that follows a non-space character
    and is followed by two hex digits is not a comment."""
    pieces = []
    lines = text.split('\n')
    for index, original in enumerate(lines):
        line, j = original, 0
        while j < len(line):
            c = line[j]
            if c == '\\' and j + 1 < len(line):
                j += 2
                continue
            if c == '%':
                escaped_url_percent = (j > 0 and not line[j - 1].isspace()
                                       and re.fullmatch(r'[0-9A-Fa-f]{2}', line[j + 1:j + 3] or ''))
                if not escaped_url_percent:
                    line = line[:j] + '\x00'   # the comment swallows the line end as well
                    break
            j += 1
        pieces.append(line if index == len(lines) - 1 else line + '\n')
    return ''.join(pieces).replace('\x00\n', '').replace('\x00', '')


def matching_brace(text, start):
    """Index just past the closing brace of the group whose ``{`` is at ``start``."""
    depth, i = 0, start
    while i < len(text):
        c = text[i]
        if c == '\\' and i + 1 < len(text):
            i += 2
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(text)


def group_after(text, pos):
    """(start, end) of the first brace group at/after pos, or None."""
    i = pos
    while i < len(text) and text[i] in ' \t\n':
        i += 1
    if i < len(text) and text[i] == '{':
        return i, matching_brace(text, i)
    return None


WRAPPER_ENVS = ('CJK*', 'CJK', 'refsection', 'sloppypar')


def remove_group(text, start):
    """Delete the brace group that begins at ``start`` ('{'), returning the text without it."""
    return text[:start] + text[matching_brace(text,start):]


def remove_definitions(text):
    """Drop preamble definitions pandoc cannot digest: column types, and \\newcommand whose name is not a
    control word (a few submissions define \\newcommand{, y}). The bodies stay out of the reader either way."""
    out, pos = [], 0
    pattern = re.compile(r'\\newcolumntype\s*\{[^}]*\}(?:\[[^\]]*\])*\s*\{|\\(?:re)?newcommand\*?\s*\{\\?(?:[^A-Za-z\\\s}][^}]*)?\}\s*(?:\\?\[[^\]]*\\?\]\s*)*\s*\{|\\providecommand\*?\s*\{\\?[^}]*[^A-Za-z\\}][^}]*\}\s*(?:\\?\[[^\]]*\\?\]\s*)*\s*\{'
                         r'|\\providecommand\*?\s*\{\\@[^}]*\}\s*(?:\[[^\]]*\]\s*)*\s*\{')
    while True:
        m = pattern.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos:m.start()])
        brace = m.end() - 1
        pos = matching_brace(text, brace)
    return ''.join(out)


def strip_wrappers(text):
    """Drop environments that only wrap the body (Chinese typesetting, per-section bibliographies); pandoc
    would otherwise discard everything inside them."""
    for env in WRAPPER_ENVS:
        text = re.sub(r'\\begin\s*\{' + re.escape(env) + r'\}(?:\{[^{}]*\}){0,3}', '', text)
        text = re.sub(r'\\end\s*\{' + re.escape(env) + r'\}', '', text)
    return text


def strip_false_conditionals(text):
    """Drop \\if0...\\fi and \\iffalse...\\fi disabled blocks in the document body, keeping any matching \\else arm."""
    begin = text.find('\\begin{document}')
    head, body = (text[:begin], text[begin:]) if begin >= 0 else ('', text)
    tok_rx = re.compile(r'\\(if(?:0(?![0-9A-Za-z])|[A-Za-z@]+)|else(?![A-Za-z@])|fi(?![A-Za-z@]))')
    out = []
    pos = 0
    depth = 0
    keep_else = False
    for m in tok_rx.finditer(body):
        cmd = m.group(1)
        if depth == 0:
            if cmd == 'if0' or cmd == 'iffalse':
                out.append(body[pos:m.start()])
                depth = 1
                keep_else = False
                pos = m.end()
        else:
            if cmd.startswith('if'):
                if keep_else and depth == 1:
                    out.append(body[pos:m.end()])
                depth += 1
                pos = m.end()
            elif cmd == 'else':
                if depth == 1:
                    if keep_else:
                        out.append(body[pos:m.start()])
                    keep_else = True
                elif keep_else:
                    out.append(body[pos:m.end()])
                pos = m.end()
            elif cmd == 'fi':
                if depth == 1:
                    if keep_else:
                        out.append(body[pos:m.start()])
                    depth = 0
                    keep_else = False
                else:
                    if keep_else:
                        out.append(body[pos:m.end()])
                    depth -= 1
                pos = m.end()
    if depth == 0 or keep_else:
        out.append(body[pos:])
    return head + ''.join(out)


def expand_inputs(text, base, depth=0):
    if depth > 30:
        return text

    def load(name, folder):
        if '\\' in name or '$' in name:
            return ''
        if not name.endswith('.tex') and (folder / (name + '.tex')).is_file():
            name += '.tex'
        target = folder / name
        if not target.is_file():
            return ''
        return expand_inputs(strip_comments(read(target)), folder, depth + 1)

    def replace(match):
        body = load(match.group(1).strip(), base)
        if not body:
            return ''
        return ('\n\\clearpage\n' if match.group(0).startswith('\\include') else '\n') + body + '\n'

    def subimport(match):
        # \\subimport{dir}{file} and \\import{dir}{file} from the import package: relative to the current file.
        folder = (base / match.group(1).strip()).resolve()
        body = load(match.group(2).strip(), folder)
        return '\n' + body + '\n' if body else ''

    text = re.sub(r'\\(?:input|include)\s*\{([^}]+)\}', replace, text)
    text = re.sub(r'\\(?:sub)?import\s*\{([^}]+)\}\s*\{([^}]+)\}', subimport, text)
    return text


def expand_reference_macros(text):
    r"""Papers define \def\Secref#1{Section~\ref{#1}}, \newcommand{\figref}[1]{Fig.~\ref{#1}} and the like.
    Expanding every one-argument macro whose body wraps a \ref-style command lets the resolver see the
    label instead of a bare "#1"."""
    definitions = re.compile(r'\\(?:def\s*\\([A-Za-z@]+)\s*#1|newcommand\*?\s*\{\\([A-Za-z@]+)\}\s*\[1\])\s*\{')
    bodies = {}
    for m in definitions.finditer(text):
        end = matching_brace(text, m.end() - 1)
        body = text[m.end():end - 1]
        if '#1' in body and (re.search(r'\\(?:ref|eqref|autoref|cref|Cref|pageref|nameref)\b', body)
                             or re.search(r'\\includegraphics', body)
                             or not re.search(r'\\', body)):   # a plain path prefix or label wrapper
            bodies[m.group(1) or m.group(2)] = body
    for name, body in bodies.items():
        pattern = re.compile(r'\\' + re.escape(name) + r'\s*\{([^{}]*)\}')
        previous = None
        while previous != text:
            previous = text
            text = pattern.sub(lambda m: body.replace('#1', m.group(1)), text)
    return text


ABBREVIATIONS = {'eg': 'e.g.', 'ie': 'i.e.', 'vs': 'vs.', 'cf': 'cf.', 'etal': 'et al.', 'etc': 'etc.', 'Eg': 'E.g.', 'IE': 'I.e.', 'egnp': 'e.g.,', 'ienp': 'i.e.,'}


def expand_abbreviations(text):
    r"""Class files (iccv.sty, neurips…) define \eg, \ie, \vs, \cf; when the definition is not in the
    submission, pandoc would drop the word and leave a hole such as "(, ACE)". Expand the ones that are
    left undefined."""
    for name, expansion in ABBREVIATIONS.items():
        if re.search(r'\\(?:(?:re)?newcommand|providecommand|def)\*?\s*\{?\\' + name + r'\}', text):
            continue
        text = re.sub(r'\\' + name + r'(?![A-Za-z])\s*(?:~|\\,|\\;|\\ )?\s*', lambda m: expansion + ' ', text)
    return text


def unwrap_optional(text, commands=('twocolumn', 'onecolumn')):
    """Replace \\twocolumn[...] and \\onecolumn[...] with the bracket's content: the wide title block holds the teaser figure."""
    for command in commands:
        pattern = re.compile(r'(?<![A-Za-z\\])\\' + command + r'\s*\[')
        while True:
            m = pattern.search(text)
            if not m:
                break
            depth, i = 1, m.end()
            while i < len(text) and depth:
                if text[i] == '\\' and i + 1 < len(text):
                    i += 2
                    continue
                if text[i] == '[':
                    depth += 1
                elif text[i] == ']':
                    depth -= 1
                i += 1
            text = text[:m.start()] + text[m.end():i - 1] + text[i:]
    return text


def strip_commands(text):
    """Plain text of a title: commands dropped, braces removed, math kept as its body."""
    text = re.sub(r'\\(?:label|cite|citep|citet|ref|eqref|cref|Cref|autoref|pageref|index|vspace|hspace|thanks|footnote|textsuperscript|textsubscript)\s*\{[^{}]*\}', '', text)
    text = re.sub(r'\\(?:emph|textbf|textit|texttt|textrm|textsf|textsc|textnormal|mathrm|mathbf|mathit|mathtt|mathcal|text|uppercase|MakeUppercase|lowercase|mbox|text)\s*\{([^{}]*)\}', r'\1', text)
    text = re.sub(r'\\[a-zA-Z]+\s*(?:\[[^\]]*\])?', '', text)
    return re.sub(r'[{}~]', '', text).strip()


# ── bibliography ───────────────────────────────────────────────────────────

def parse_bbl(bbl):
    """Ordered bibitem list: [(key, number, author_text)] from a .bbl or inline thebibliography."""
    items = []
    for m in re.finditer(r'\\bibitem\s*(?:\[([^\]]*)\])?\s*\{([^}]*)\}', bbl):
        author = ''
        if m.group(1):
            # natbib wraps the label in braces: "{Author et~al.(2020)Full list}". The short form ends at the year.
            author = re.split(r'\s*\(\d{4}[a-z]?', m.group(1))[0]
            author = re.sub(r'\\[a-zA-Z]+\s*', '', author.replace('~', ' ').replace('{', '').replace('}', ''))
            author = re.sub(r'\s+', ' ', author.strip(' ,'))
        items.append((m.group(2).strip(), len(items) + 1, author))
    return items


def parse_bib_entries(bib_text):
    """Pure-Python BibTeX parser returning {key_lower: (key, fields_dict)}."""
    entries = {}
    i, n = 0, len(bib_text)
    while i < n:
        at = bib_text.find('@', i)
        if at == -1:
            break
        m = re.match(r'@([A-Za-z]+)\s*([({])', bib_text[at:])
        if not m:
            i = at + 1
            continue
        kind = m.group(1).lower()
        opener = m.group(2)
        closer = ')' if opener == '(' else '}'
        start = at + m.end()
        depth, j = 1, start
        while j < n and depth > 0:
            ch = bib_text[j]
            if ch == '\\' and j + 1 < n:
                j += 2
                continue
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
            j += 1
        body = bib_text[start:j - 1]
        i = j
        if kind in ('comment', 'preamble', 'string'):
            continue
        comma = body.find(',')
        if comma == -1:
            continue
        key = body[:comma].strip()
        rest = body[comma + 1:]
        fields = {}
        pos, rlen = 0, len(rest)
        while pos < rlen:
            fm = re.match(r'[\s,]*([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*', rest[pos:])
            if not fm:
                break
            fname = fm.group(1).lower()
            pos += fm.end()
            parts = []
            while pos < rlen:
                while pos < rlen and rest[pos].isspace():
                    pos += 1
                if pos >= rlen:
                    break
                ch = rest[pos]
                if ch == '{':
                    d, k = 1, pos + 1
                    while k < rlen and d > 0:
                        if rest[k] == '\\' and k + 1 < rlen:
                            k += 2
                            continue
                        if rest[k] == '{':
                            d += 1
                        elif rest[k] == '}':
                            d -= 1
                        k += 1
                    parts.append(rest[pos + 1:k - 1])
                    pos = k
                elif ch == '"':
                    k = pos + 1
                    while k < rlen:
                        if rest[k] == '\\' and k + 1 < rlen:
                            k += 2
                            continue
                        if rest[k] == '"':
                            k += 1
                            break
                        k += 1
                    parts.append(rest[pos + 1:k - 1])
                    pos = k
                else:
                    vm = re.match(r'[^,\s#}]+', rest[pos:])
                    if not vm:
                        break
                    parts.append(vm.group(0))
                    pos += vm.end()
                while pos < rlen and rest[pos].isspace():
                    pos += 1
                if pos < rlen and rest[pos] == '#':
                    pos += 1
                    continue
                break
            fields[fname] = ' '.join(' '.join(parts).split())
            while pos < rlen and rest[pos] in ' \t\r\n,':
                pos += 1
        if key:
            entries[key.lower()] = (key, fields)
    return entries


def _clean_bib_field(val):
    val = re.sub(r'\\bibnamedelima|\\bibnamedelimi|\\bibnamedelimb|\\bibnamedelims', ' ', val)
    val = re.sub(r'\\(?:emph|textbf|textit|textrm|text|mbox)\s*\{([^{}]*)\}', r'\1', val)
    val = val.replace('{', '').replace('}', '').replace('~', ' ')
    return re.sub(r'\s+', ' ', val).strip()


def parse_biblatex_bbl(text):
    """Parse biblatex .bbl (\\entry{key}{type}...\\endentry) into a standard thebibliography string."""
    if '\\entry{' not in text:
        return None
    out_lines = []
    for em in re.finditer(r'\\entry\{([^}]+)\}\{([^}]*)\}(.*?)\\endentry', text, re.S):
        key = em.group(1).strip()
        body = em.group(3)
        fields = {}
        # Extract balanced \field{name}{value} (and \list{publisher}{1}{{...}})
        pos = 0
        while True:
            fm = re.search(r'\\field\{([a-zA-Z]+)\}\{', body[pos:])
            if not fm:
                break
            fname = fm.group(1).lower()
            bstart = pos + fm.end() - 1
            bend = matching_brace(body, bstart)
            fields[fname] = body[bstart + 1:bend - 1]
            pos = bend
        # Extract authors (or editors) from \name{author}{n}{...}{...}
        authors = []
        nm = re.search(r'\\name\{(?:author|editor)\}\{\d+\}\{[^{}]*\}\s*\{', body)
        more_author = bool(re.search(r'\\true\{more(?:author|labelname)\}', body))
        if nm:
            nstart = nm.end() - 1
            nend = matching_brace(body, nstart)
            nblock = body[nstart + 1:nend - 1]
            for person in re.finditer(r'family=\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}.*?given=\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', nblock, re.S):
                fam = _clean_bib_field(person.group(1))
                giv = _clean_bib_field(person.group(2))
                full = f'{giv} {fam}'.strip() if giv else fam
                if full:
                    authors.append(full)
                if len(authors) >= 8:
                    more_author = True
                    break
        author_str = ', '.join(authors) + (' et al.' if more_author and authors else '')
        short_author = authors[0].split()[-1] if authors else ''
        year = _clean_bib_field(fields.get('year') or '')
        title = _clean_bib_field(fields.get('title') or '')
        venue = _clean_bib_field(fields.get('booktitle') or fields.get('journaltitle') or fields.get('venue') or fields.get('howpublished') or '')
        eprint = _clean_bib_field(fields.get('eprint') or '')
        doi = _clean_bib_field(fields.get('doi') or '')
        url = _clean_bib_field(fields.get('url') or '')
        parts = []
        if author_str:
            parts.append(author_str.rstrip('.') + '.')
        if title:
            parts.append(title.rstrip('.') + '.')
        if venue:
            parts.append(f'\\emph{{{venue.rstrip(".")}}}' + (f', {year}.' if year else '.'))
        elif year:
            parts.append(f'{year}.')
        if eprint and re.match(r'\d{4}\.\d{4,5}', eprint) and eprint not in venue:
            parts.append(f'arXiv:{eprint}.')
        if doi:
            parts.append(f'doi:{doi}.')
        if url and (not eprint or eprint not in url):
            parts.append(f'\\url{{{url}}}')
        if not parts:
            continue
        label = f'{short_author}({year})' if short_author and year else ''
        bracket = f'[{label}]' if label else ''
        out_lines.append(f'\\bibitem{bracket}{{{key}}}\n' + ' '.join(parts))
    if not out_lines:
        return None
    return '\\begin{thebibliography}{' + str(len(out_lines)) + '}\n\n' + '\n\n'.join(out_lines) + '\n\n\\end{thebibliography}'


def _format_bib_authors(raw):
    if not raw:
        return ''
    people = [p.strip() for p in re.split(r'\s+and\s+', raw) if p.strip()]
    formatted = []
    for p in people[:8]:
        if ',' in p:
            last, first = [x.strip() for x in p.split(',', 1)]
            formatted.append(f'{first} {last}'.strip())
        else:
            formatted.append(p)
    if len(people) > 8:
        formatted.append('et al.')
    return ', '.join(formatted)


def synthesized_bbl_from_bib(base, names, cited_keys_ordered):
    """Pure-Python BibTeX fallback when the bibtex binary is absent."""
    merged = {}
    bib_files = [base / f'{n}.bib' for n in names if (base / f'{n}.bib').is_file()]
    if not bib_files:
        bib_files = sorted(base.rglob('*.bib'))
    for bf in bib_files:
        merged.update(parse_bib_entries(read(bf)))
    if not merged:
        return None
    lines = ['\\begin{thebibliography}{' + str(len(cited_keys_ordered) or len(merged)) + '}']
    selected = cited_keys_ordered or list(merged.keys())
    seen = set()
    for raw_key in selected:
        item = merged.get(raw_key.lower())
        if not item:
            continue
        key, f = item
        if key.lower() in seen:
            continue
        seen.add(key.lower())
        author = _clean_bib_field(_format_bib_authors(f.get('author') or f.get('editor') or ''))
        short_author = author.split(',')[0].split()[-1] if author else ''
        year = _clean_bib_field(f.get('year') or '')
        title = _clean_bib_field(f.get('title') or '')
        venue = _clean_bib_field(f.get('booktitle') or f.get('journal') or f.get('publisher') or f.get('howpublished') or '')
        eprint = _clean_bib_field(f.get('eprint') or '')
        doi = _clean_bib_field(f.get('doi') or '')
        url = _clean_bib_field(f.get('url') or '')
        parts = []
        if author:
            parts.append(author.rstrip('.') + '.')
        if title:
            parts.append(title.rstrip('.') + '.')
        if venue:
            parts.append(f'\\emph{{{venue.rstrip(".")}}}' + (f', {year}.' if year else '.'))
        elif year:
            parts.append(f'{year}.')
        if eprint and re.match(r'\d{4}\.\d{4,5}', eprint):
            parts.append(f'arXiv:{eprint}.')
        if doi:
            parts.append(f'doi:{doi}.')
        if url and (not eprint or eprint not in url):
            parts.append(f'\\url{{{url}}}')
        label = f'{short_author}({year})' if short_author and year else ''
        bracket = f'[{label}]' if label else ''
        lines.append(f'\\bibitem{bracket}{{{key}}}\n' + ' '.join(parts))
    if len(lines) == 1:
        return None
    lines.append('\\end{thebibliography}')
    return '\n\n'.join(lines)


def splice_bibliography(text, base, main_name):
    """Replace \\bibliography{..} with the compiled .bbl and return (text, bibitems)."""
    inline = re.search(r'\\begin\{thebibliography\}(.*?)\\end\{thebibliography\}', text, re.S)
    if inline:
        return text, parse_bbl(inline.group(0))
    text = re.sub(r'\\bibliographystyle\s*\{[^}]*\}', '', text)
    bib_resources = [m.group(1).strip() for m in re.finditer(r'\\addbibresource(?:\[[^\]]*\])?\{([^}]*)\}', text)]
    text = re.sub(r'\\addbibresource(?:\[[^\]]*\])?\{[^}]*\}', '', text)
    bib = re.search(r'\\bibliography\s*\{([^}]*)\}', text)
    print_bib = re.search(r'\\printbibliography(?:\[[^\]]*\])?', text)
    target_match = bib or print_bib
    if not target_match:
        return text, []
    bbl_path = base / f'{main_name}.bbl'
    if not bbl_path.is_file():
        candidates = sorted(base.glob('*.bbl'))
        bbl_path = candidates[0] if len(candidates) == 1 else bbl_path
    content = None
    if bbl_path.is_file():
        content = strip_comments(read(bbl_path))
    else:
        # No compiled bibliography: run BibTeX on the authors' .bib files, or synthesize in Python.
        names = [n.strip() for n in bib.group(1).split(',') if n.strip()] if bib else [Path(r).stem for r in bib_resources]
        cited_ordered = []
        seen_k = set()
        for m in re.finditer(r'\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}', text):
            for k in m.group(1).split(','):
                ks = k.strip()
                if ks and ks not in seen_k:
                    seen_k.add(ks)
                    cited_ordered.append(ks)
        style = re.search(r'\\bibliographystyle\s*\{([^}]*)\}', text)
        content = run_bibtex(base, names, style.group(1).strip() if style else 'unsrt', sorted(seen_k))
        if not content:
            content = synthesized_bbl_from_bib(base, names, cited_ordered)
    if content:
        content = strip_wrappers(content)
        content = remove_definitions(content)
        content = re.sub(r'\\providecommand\s*\{\\[A-Za-z@]+\}\s*(?:\[[^\]]*\]\s*)*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', '', content)
        if bib and print_bib:
            text = re.sub(r'\\printbibliography(?:\[[^\]]*\])?', '', text)
            bib = re.search(r'\\bibliography\s*\{([^}]*)\}', text)
            target_match = bib
        text = text[:target_match.start()] + '\n\n' + content + '\n\n' + text[target_match.end():]
        return text, parse_bbl(content)
    text = re.sub(r'\\printbibliography(?:\[[^\]]*\])?', '', text)
    if bib:
        bib = re.search(r'\\bibliography\s*\{([^}]*)\}', text)
        if bib:
            text = text[:bib.start()] + text[bib.end():]
    return text, []


def run_bibtex(base, names, style, keys):
    """A .bbl for the cited keys from the submission's .bib files, or None when BibTeX is unavailable or fails."""
    bibtex = shutil.which('bibtex')
    if not bibtex or not keys or not any((base / f'{n}.bib').is_file() for n in names):
        return None
    data = ','.join(str((base / f'{n}.bib').resolve()) for n in names if (base / f'{n}.bib').is_file())
    bst = (base / f'{style}.bst').resolve()
    style = str(bst.with_suffix('')) if bst.is_file() else style
    with tempfile.TemporaryDirectory() as tmp:
        # BibTeX only writes beside its .aux file, so the aux lives in the temporary directory and the
        # .bib files are named by absolute path.
        aux = Path(tmp) / 'refs.aux'
        aux.write_text('\\relax\n\\bibstyle{' + style + '}\n\\bibdata{' + data + '}\n' + ''.join(f'\\citation{{{k}}}\n' for k in keys), encoding='utf-8')
        try:
            subprocess.run([bibtex, 'refs'], cwd=tmp, capture_output=True, text=True, timeout=120, check=False)
        except (subprocess.SubprocessError, OSError):
            return None
        bbl = aux.with_suffix('.bbl')
        return read(bbl) if bbl.is_file() and '\\bibitem' in read(bbl) else None


# ── cross-reference resolution ─────────────────────────────────────────────

class Resolver:
    """Numbers every \\label in the document the way LaTeX would, then rewrites refs, cites, titles and captions."""

    def __init__(self, text):
        self.text = text
        self.labels, self.types, self.titles = {}, {}, {}
        self.counters = {k: 0 for k in list(SECTION_LEVELS) + list(FLOAT_COUNTER) + ['equation', 'subfigure', 'footnote']}
        self.appendix = False
        self.chapter_used = False
        self.float_prefix = {'figure': '', 'table': '', 'algorithm': '', 'listing': ''}
        self.theorem_envs = {name: name for name in THEOREM_DEFAULTS}
        self.bib = []
        self.unresolved = []

    # formatting -----------------------------------------------------------
    def number(self, kind, value):
        if kind in SECTION_LEVELS:
            level = SECTION_LEVELS[kind]
            top = 'chapter' if self.chapter_used else 'section'
            parts = []
            for name, lv in SECTION_LEVELS.items():
                if lv > level:
                    break
                if lv < level and name not in ('chapter', 'section', 'subsection', 'subsubsection'):
                    continue
                if name == 'part':
                    continue
                v = self.counters[name]
                if name == top and self.appendix:
                    parts.append(chr(ord('A') + v - 1))
                else:
                    parts.append(str(v))
            while len(parts) > 1 and parts[0] == '0':
                parts.pop(0)
            return '.'.join(parts)
        return str(value)

    def register(self, label, number, kind, title=None):
        label = label.strip()
        if not label:
            return
        self.labels.setdefault(label, str(number))
        self.types.setdefault(label, kind)
        if title is not None:
            self.titles.setdefault(label, title)

    # the pass ---------------------------------------------------------------
    def run(self, bib):
        self.bib = {key: (num, author) for key, num, author in bib}
        token = re.compile(
            r'(?P<appendix>\\appendix\b)'
            r'|(?P<floatprefix>\\renewcommand\s*\{?\\the(?P<fpkind>figure|table)\}?\s*\{)'
            r'|(?P<setcounter>\\setcounter\s*\{(?P<scname>\w+)\}\s*\{(?P<scvalue>-?\d+)\})'
            r'|(?P<addcounter>\\addtocounter\s*\{(?P<acname>\w+)\}\s*\{(?P<acvalue>-?\d+)\})'
            r'|(?P<section>\\(?P<seccmd>part|chapter|section|subsection|subsubsection|paragraph|subparagraph)(?P<star>\*)?\s*(?:\[[^\]]*\])?\s*\{)'
            r'|(?P<begin>\\begin\s*\{(?P<env>[A-Za-z]+\*?)\})'
            r'|(?P<end>\\end\s*\{(?P<envname>[A-Za-z]+\*?)\})'
            r'|(?P<captionof>\\captionof\*?\s*\{(?P<captype>\w+)\}\s*(?:\[[^\]]*\])?\s*(?P<cbrace>\{))'
            r'|(?P<caption>\\(?:sub)?caption\*?\s*(?:\[[^\]]*\])?\s*(?P<brace>\{))'
            r'|(?P<subfloat>\\subfloat\s*(?:\[[^\]]*\])?\s*(?P<sbrace>\{))'
            r'|(?P<label>\\label\s*\{(?P<labelname>[^}]*)\})'
            r'|(?P<tag>\\tag\s*\{(?P<tagtext>[^}]*)\})'
            r'|(?P<newtheorem>\\newtheorem\*?\s*\{(?P<thenv>\w+)\}\s*(?:\[(?P<thshared>\w+)\])?\s*\{[^}]*\}\s*(?:\[(?P<thwithin>\w+)\])?)'
            r'|(?P<rowbreak>\\\\)'
            r'|(?P<nocount>\\(?:nonumber|notag)\b)',
            re.X)
        pos = 0
        floats = []        # [[kind, number-or-None, deferred labels]]
        subenvs = []       # open subfigure/subtable/minipage environments inside a float
        equations = []     # [frame]
        theorems = []      # [(counter, number)]
        pending = None     # (kind, cmd_or_value) for the next plain \label
        out = []
        while True:
            m = token.search(self.text, pos)
            if not m:
                out.append(self.text[pos:])
                break
            out.append(self.text[pos:m.start()])
            kind = m.lastgroup
            if kind == 'appendix':
                self.appendix = True
                for name in ('chapter', 'section', 'subsection', 'subsubsection'):
                    self.counters[name] = 0
                out.append('')
            elif kind == 'floatprefix':
                # appendix/supplement styles: \renewcommand{\thefigure}{A\arabic{figure}} or {S\arabic{figure}}
                end = matching_brace(self.text, m.end() - 1)
                value = self.text[m.end():end - 1]
                letters = re.sub(r'\\[a-zA-Z]+|[{}]', '', value).strip()
                self.float_prefix[m.group('fpkind')] = letters if re.fullmatch(r'[A-Z]{0,2}', letters) else ''
                pos = end
                continue
            elif kind in ('setcounter', 'addcounter'):
                name = m.group('scname') or m.group('acname')
                value = int(m.group('scvalue') or m.group('acvalue'))
                if name in self.counters:
                    self.counters[name] = value if kind == 'setcounter' else self.counters[name] + value
                out.append('')
            elif kind == 'section':
                cmd = m.group('seccmd')
                brace = m.end() - 1
                end = matching_brace(self.text, brace)
                title = self.text[brace + 1:end - 1]
                if m.group('star'):
                    out.append(self.text[m.start():end])
                else:
                    if cmd in ('paragraph', 'subparagraph'):
                        # unnumbered in almost every class (secnumdepth 3): the label falls back to the
                        # subsubsection, and the heading stays unnumbered
                        out.append(self.text[m.start():end])
                        pos = end
                        continue
                    if cmd == 'chapter':
                        self.chapter_used = True
                    self.counters[cmd] += 1
                    for lower, lv in SECTION_LEVELS.items():
                        if lv > SECTION_LEVELS[cmd]:
                            self.counters[lower] = 0
                    number = self.number(cmd, None)
                    for lm in re.finditer(r'\\label\s*\{([^}]*)\}', title):
                        self.register(lm.group(1), number, cmd, strip_commands(title))
                    if not floats and not equations:
                        pending = ('section', cmd)
                    clean = re.sub(r'\s*\n\s*', ' ', re.sub(r'\\label\s*\{[^}]*\}', '', title))
                    out.append(f'\\{cmd}{{{number} {clean}}}' if number else self.text[m.start():end])
                pos = end
                continue
            elif kind == 'begin':
                env = m.group('env')
                if env in ('subfigure', 'subtable') and floats:
                    subenvs.append(env)
                elif env in FLOAT_KIND:
                    # LaTeX numbers a float at \caption time; a float without a caption leaves the counter
                    # alone, so the number is assigned lazily when the caption (or the closing tag) arrives.
                    counter = FLOAT_KIND[env]
                    self.counters['subfigure'] = 0
                    floats.append([counter, None, []])
                    pending = None
                elif env in EQUATION_ENVS:
                    frame = {'rows': [{'labels': [], 'unnumbered': env in STARRED_EQ, 'tag': None}], 'multi': env in MULTI_LINE_EQ}
                    equations.append(frame)
                elif env in self.theorem_envs:
                    counter = self.theorem_envs[env]
                    self.counters[counter] = self.counters.get(counter, 0) + 1
                    theorems.append((counter, self.counters[counter]))
                    pending = ('theorem', self.counters[counter])
                out.append(m.group(0))
            elif kind == 'end':
                envname = m.group('envname')
                if envname in ('subfigure', 'subtable') and subenvs:
                    subenvs.pop()
                elif envname in FLOAT_KIND and floats:
                    frame = floats.pop()
                    if frame[1] is None and frame[2]:
                        # labels in a float that never got a caption refer to the previous numbered float
                        for name in frame[2]:
                            self.register(name, self.counters[frame[0]], frame[0])
                    pending = None
                elif envname in EQUATION_ENVS and equations:
                    self.close_equation(equations.pop())
                elif envname in self.theorem_envs and theorems:
                    theorems.pop()
                    pending = None
                out.append(m.group(0))
            elif kind in ('caption', 'captionof', 'subfloat'):
                brace = m.start('brace') if kind == 'caption' else (m.start('cbrace') if kind == 'captionof' else m.start('sbrace'))
                end = matching_brace(self.text, brace)
                body = self.text[brace:end]
                if kind == 'captionof' or (kind == 'caption' and not floats):
                    counter = m.group('captype').lower() if kind == 'captionof' else 'figure'
                    if counter in CAPTION_PREFIX:
                        self.counters[counter] += 1
                        number = self.float_prefix.get(counter, '') + str(self.counters[counter])
                        for lm in re.finditer(r'\\label\s*\{([^}]*)\}', body):
                            self.register(lm.group(1), number, counter)
                        star = re.match(r'\\(?:sub)?caption\*', self.text[m.start():end])
                        inner = re.sub(r'\s*\n\s*', ' ', re.sub(r'\\label\s*\{[^}]*\}', '', body[1:-1]))
                        if star:
                            out.append(inner)
                        else:
                            # pandoc drops \captionof; a bold lead-in keeps the caption text and its number
                            out.append(('' if re.match(r'\s*(Figure|Table|Algorithm|Scheme|Listing|Fig\.|Tab\.)\s*\d', inner)
                                        else f'{CAPTION_PREFIX[counter]} {number}: ') + inner)
                        pos = end
                        continue
                elif kind == 'subfloat':
                    self.counters['subfigure'] += 1
                    letter = chr(ord('a') + self.counters['subfigure'] - 1)
                    if floats and floats[-1][1] is not None:
                        for lm in re.finditer(r'\\label\s*\{([^}]*)\}', body):
                            self.register(lm.group(1), f'{floats[-1][1]}{letter}', 'subfigure')
                    # subfloat[..]{body}: the optional argument is the caption text
                    opt = re.match(r'\\subfloat\s*\[([^\]]*)\]', self.text[m.start():end])
                    if opt and floats:
                        out.append(f'\\subfloat[{CAPTION_PREFIX[floats[-1][0]]} {floats[-1][1]}{letter}: ' + opt.group(1) + ']{' + body[1:])
                    else:
                        out.append(self.text[m.start():end])
                    pos = end
                    continue
                else:
                    if floats:
                        frame = floats[-1]
                        # every \caption steps the counter: a float laid out as captioned minipages carries
                        # one number per caption
                        self.counters[frame[0]] += 1
                        frame[1] = self.float_prefix.get(frame[0], '') + str(self.counters[frame[0]])
                        for name in frame[2]:
                            self.register(name, frame[1], frame[0])
                        frame[2] = []
                        pending = (frame[0], frame[1])
                        if subenvs:
                            self.counters['subfigure'] += 1
                            letter = chr(ord('a') + self.counters['subfigure'] - 1)
                            for lm in re.finditer(r'\\label\s*\{([^}]*)\}', body):
                                self.register(lm.group(1), f'{frame[1]}{letter}', 'subfigure')
                        for lm in re.finditer(r'\\label\s*\{([^}]*)\}', body):
                            self.register(lm.group(1), frame[1], frame[0])
                        star = re.match(r'\\(?:sub)?caption\*', self.text[m.start():end])
                        if not star:
                            letter = f'{chr(ord("a") + self.counters["subfigure"] - 1)}' if subenvs else ''
                            prefix = f'{CAPTION_PREFIX[floats[-1][0]]} {floats[-1][1]}{letter}: '
                            inner = re.sub(r'\s*\n\s*', ' ', re.sub(r'\\label\s*\{[^}]*\}', '', body[1:-1]))
                            if re.match(r'\s*(Figure|Table|Algorithm|Scheme|Listing|Fig\.|Tab\.)\s*\d', inner):
                                out.append(self.text[m.start():end])
                            else:
                                out.append(self.text[m.start():brace] + '{' + prefix + inner + '}')
                            pos = end
                            continue
                out.append(self.text[m.start():end])
                pos = end
                continue
            elif kind == 'label':
                name = m.group('labelname')
                if equations:
                    equations[-1]['rows'][-1]['labels'].append(name)
                elif floats:
                    frame = floats[-1]
                    if frame[1] is None:
                        frame[2].append(name)
                    else:
                        self.register(name, frame[1], frame[0])
                elif theorems:
                    self.register(name, theorems[-1][1], 'theorem')
                elif pending:
                    if pending[0] == 'section':
                        self.register(name, self.number(pending[1], None), pending[1])
                    else:
                        self.register(name, pending[1], pending[0])
                else:
                    self.unresolved.append(name)
                out.append('')
            elif kind == 'tag':
                if equations:
                    equations[-1]['rows'][-1]['tag'] = m.group('tagtext')
                out.append('')
            elif kind == 'newtheorem':
                env, shared, within = m.group('thenv'), m.group('thshared'), m.group('thwithin')
                self.theorem_envs[env] = shared or env
                self.counters.setdefault(shared or env, 0)
                if within and within in self.counters:
                    pass
                out.append('')
            elif kind == 'rowbreak':
                if equations and equations[-1]['multi']:
                    equations[-1]['rows'].append({'labels': [], 'unnumbered': False, 'tag': None})
                out.append(m.group(0))
            elif kind == 'nocount':
                if equations:
                    equations[-1]['rows'][-1]['unnumbered'] = True
                out.append(m.group(0))
            else:
                out.append(m.group(0))
            pos = m.end()
        self.text = ''.join(out)
        self.rewrite_references()
        return self

    def close_equation(self, frame):
        for row in frame['rows']:
            if row['tag'] is not None:
                number = row['tag']
            elif row['unnumbered']:
                self.unresolved.extend(row['labels'])
                continue
            else:
                self.counters['equation'] += 1
                number = self.counters['equation']
            for label in row['labels']:
                self.register(label, number, 'equation')

    # rewriting --------------------------------------------------------------
    def describe(self, label, short=True):
        kind = self.types.get(label, 'section')
        number = self.labels.get(label)
        if number is None:
            return None
        prefix = REF_PREFIX.get(kind, '') if short else KIND_WORD.get(kind, '')
        return f'{prefix} {number}'.strip() if prefix else number

    def rewrite_references(self):
        labels, types, titles = self.labels, self.types, self.titles

        def ref(match):
            cmd = match.group(1)
            names = [n.strip() for n in match.group(2).split(',')]
            parts = []
            for name in names:
                if name not in labels:
                    self.unresolved.append(name)
                    parts.append('??')
                    continue
                if cmd in ('eqref', 'eqcite'):
                    parts.append(f'({labels[name]})')
                elif cmd in ('cref', 'Cref', 'crefcite', 'namecref', 'nameCref', 'lcnamecref', 'Namecref'):
                    parts.append(self.describe(name, short=cmd[0].islower() and cmd not in ('namecref', 'nameCref', 'lcnamecref', 'Namecref')))
                elif cmd == 'nameref':
                    parts.append(titles.get(name) or labels[name])
                elif cmd in ('autoref', 'vref', 'Autoref', 'Ref', 'ref'):
                    if cmd == 'ref':
                        parts.append(labels[name])
                    else:
                        kind = types.get(name, 'section')
                        parts.append(f'{KIND_WORD.get(kind, "Section")} {labels[name]}')
            return ' and '.join(p for p in parts if p) if len(parts) > 1 else (parts[0] if parts else '')

        self.text = re.sub(r'\\(eqref|eqcite|cref|Cref|crefcite|namecref|nameCref|lcnamecref|Namecref|nameref|autoref|vref|Autoref|Ref|ref)\s*\{([^}]*)\}', ref, self.text)
        self.text = re.sub(r'\\(?:pageref|pageref|vpageref)\s*\{[^}]*\}', '', self.text)
        self.text = re.sub(r'\\hyperref\[([^\]]*)\]\{', lambda m: '{' if m.group(1) not in labels else '{', self.text)

        def cite(match):
            cmd = match.group(1)
            keys = [k.strip() for k in match.group(2).split(',') if k.strip()]
            numbers, authors = [], []
            for key in keys:
                if key in self.bib:
                    numbers.append(self.bib[key][0])
                    if self.bib[key][1]:
                        authors.append(self.bib[key][1])
                else:
                    self.unresolved.append(f'cite:{key}')
            textual = cmd.lower() in ('citet', 'textcite', 'citet*', 'textcite*') or cmd in ('Citet', 'Textcite')
            author_part = ''
            if textual:
                first = authors[0] if authors else ''
                if len(authors) > 1:
                    author_part = f'{first} et al.'
                else:
                    author_part = f'{first}' if first else ''
            if not numbers:
                return author_part
            if cmd.lower() in ('citeauthor',):
                return ' and '.join(authors) if authors else ''
            if cmd.lower() in ('citeyear', 'citeyearpar'):
                return ''
            bracket = ', '.join(str(n) for n in numbers)
            return f'{author_part} [{bracket}]' if author_part else f'[{bracket}]'

        self.text = re.sub(r'\\([Cc]ite|citep|citet|citealp|citealt|citeauthor|citeyear|citeyearpar|citefield|citepos|parencite|textcite|autocite|Citep|Citet|Citealp|Citealt|Citeauthor|Citeyear|Parencite|Textcite|Autocite|citet\*|textcite\*|citep\*)\*?\s*(?:\[[^\]]*\])*\s*\{([^}]*)\}', cite, self.text)
        self.text = re.sub(r'\\(?:nocite|printbibliography)\s*(?:\[[^\]]*\])?\{[^}]*\}', '', self.text)
        self.text = re.sub(r'\\printbibliography(?:\[[^\]]*\])?', '', self.text)


# ── document selection ────────────────────────────────────────────────────

def choose_main(source_dir, candidates, slug, arxiv_id):
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    bodies = {name: read(source_dir / name) for name in candidates}
    referenced = set()
    for name, body in bodies.items():
        for m in re.finditer(r'\\(?:input|include|subfile)\s*\{([^}]+)\}', body):
            target = m.group(1).strip()
            if not target.endswith('.tex'):
                target += '.tex'
            for cand in candidates:
                if cand == target or cand.endswith('/' + target) or Path(cand).stem == Path(target).stem:
                    referenced.add(cand)
    roots = [c for c in candidates if c not in referenced] or candidates
    preferred = ['main.tex', 'paper.tex', 'ms.tex', 'manuscript.tex', 'root.tex', 'article.tex', f'{arxiv_id}.tex', 'arxiv.tex', f'{slug}.tex']
    lower = {c.lower(): c for c in roots}
    for name in preferred:
        if name in lower:
            return lower[name]
        for c in roots:
            if Path(c).name.lower() == name:
                return c
    if len(roots) == 1:
        return roots[0]
    return max(roots, key=lambda c: len(re.findall(r'\\section\*?\{', bodies[c])))


# ── figure rendering ──────────────────────────────────────────────────────

def graphics_paths(text, source_dir):
    paths = [source_dir]
    for m in re.finditer(r'\\graphicspath\s*\{((?:\s*\{[^}]*\}\s*)+)\}', text):
        for p in re.finditer(r'\{([^}]*)\}', m.group(1)):
            paths.append(source_dir / p.group(1).strip())
    return paths


def locate_figure(name, search_paths, source_dir):
    name = name.strip().strip('"')
    base = re.sub(r'\.(pdf|png|jpe?g|eps|ps|svg|gif|tiff?)$', '', name, flags=re.I)
    suffixes = ['.pdf', '.png', '.jpg', '.jpeg', '.eps', '.ps', '.svg', '.gif', '.tif', '.tiff', '.pdf_tex']
    for folder in search_paths:
        for candidate in [name] + [base + s for s in suffixes]:
            target = folder / candidate
            if target.is_file():
                return target
    matches = [p for p in source_dir.rglob(Path(base).name + '.*') if p.suffix.lower() in IMAGE_SUFFIXES]
    if not matches:
        bare = [p for p in source_dir.rglob(Path(name).name) if p.is_file()]
        matches = bare
    if len(matches) == 1:
        return matches[0]
    if matches:
        exact = [p for p in matches if p.suffix.lower() == '.pdf'] or matches
        return exact[0]
    return None


def render_pdf(path, work):
    import pymupdf
    with pymupdf.open(path) as doc:
        page = doc[0]
        width, height = page.rect.width, page.rect.height
        zoom = min(PDF_DPI / 72, 3000 / max(width, height, 1))
        if zoom * max(width, height) * zoom * min(width, height, 1) > 40_000_000:
            zoom = (40_000_000 / (width * height)) ** 0.5
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        out = work / (path.stem + '.png')
        pix.save(out)
        return out


def convert_svg(path, work):
    if RSVG:
        out = work / (path.stem + '.png')
        subprocess.run([RSVG, '-w', '2000', '-o', str(out), str(path)], check=True, capture_output=True)
        return out
    return None


def convert_eps(path, work):
    if not EPSTOPDF:
        return None
    out = work / (path.stem + '.pdf')
    subprocess.run([EPSTOPDF, '--outfile=' + str(out), str(path)], check=True, capture_output=True)
    return render_pdf(out, work) if out.is_file() else None


def to_webp(source, target, work):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    suffix = source.suffix.lower()
    rendered = None
    if suffix == '.pdf':
        rendered = render_pdf(source, work)
    elif suffix in ('.eps', '.ps'):
        rendered = convert_eps(source, work)
    elif suffix == '.svg':
        rendered = convert_svg(source, work)
    if rendered is not None:
        source = rendered
    with Image.open(source) as image:
        if image.mode in ('RGBA', 'LA', 'P') and 'transparency' in image.info:
            image = image.convert('RGBA')
            canvas = Image.new('RGB', image.size, (255, 255, 255))
            canvas.paste(image, mask=image.split()[-1])
            image = canvas
        elif image.mode not in ('RGB', 'L'):
            image = image.convert('RGB')
        if max(image.size) > MAX_SIDE:
            scale = MAX_SIDE / max(image.size)
            image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)
        image.save(target, 'WEBP', quality=WEBP_QUALITY, method=6)
        return image.size


# ── pandoc and Markdown post-processing ───────────────────────────────────

HEAVY_ENVS = 'tcolorbox*|tikzpicture|pgfpicture|lstlisting|minted|verbatim*|Verbatim*|algorithm2e|algpseudocode|split|aligned|cases|matrix|pmatrix|bmatrix|align'
TABLE_COMMANDS = (('multicolumn', 3), ('multirow', 3), ('makecell', 1), ('resizebox', 3), ('rotatebox', 2), ('scalebox', 2), ('adjustbox', 2))


def remove_commands(text, prefixes):
    """Delete commands whose name starts with one of ``prefixes`` together with their brace groups
    (balanced), optional arguments and a following dimension. Definitions in the preamble and leftovers
    such as \\thanks{…} disappear without leaving a stray brace."""
    pattern = re.compile(r'\\(?:global\\)?(?:' + '|'.join(re.escape(p) for p in prefixes) + r')(?![A-Za-z])' +
                         r'\s*(?:\[[^\]]*\]\s*)*(?:\{[^{}]*\}\s*)*(?:-?[0-9.]+\s*(?:mm|cm|pt|em|ex|in)\s*)?')
    previous = None
    while previous != text:
        previous = text
        out, pos = [], 0
        for m in pattern.finditer(text):
            if m.start() < pos:
                continue
            start = m.start()
            # \newcommand{\email}[1]{…}: removing the command name alone would leave a name-less definition
            # behind, so the whole definition goes.
            definition = re.search(r'\\(?:re|provide)?newcommand\*?\s*\{$', text[pos:start])
            if definition:
                start = pos + definition.start()
            out.append(text[pos:start])
            end = m.end()
            if definition and end < len(text) and text[end] == '}':
                end += 1   # the closing brace of the \\newcommand{\\name} name group
            # drop the balanced brace groups that follow, one after the other
            while end < len(text) and text[end] == '{':
                end = matching_brace(text, end)
            if definition:
                while end < len(text) and text[end] == '[':
                    close = text.find(']', end)
                    end = close + 1 if close > 0 else end
                while end < len(text) and text[end] == '{':
                    end = matching_brace(text, end)
            pos = end
        out.append(text[pos:])
        text = ''.join(out)
    return text


NOISE_COMMANDS = ('normalem', 'noindent', 'small', 'footnotesize', 'scriptsize', 'tiny', 'normalsize', 'large', 'Large', 'LARGE',
                  'huge', 'Huge', 'bfseries', 'mdseries', 'ttfamily', 'rmfamily', 'sffamily', 'scshape', 'upshape', 'itshape',
                  'slshape', 'raggedright', 'raggedleft', 'centering', 'par', 'newline', 'linebreak', 'nolinebreak', 'pagebreak',
                  'nopagebreak', 'clearpage', 'cleardoublepage', 'newpage', 'columnbreak', 'vfill', 'hfill', 'hrulefill', 'dotfill',
                  'leavevmode', 'protect', 'relax', 'ignorespaces', 'thispagestyle', 'pagestyle', 'markboth', 'vspace', 'hspace',
                  'vskip', 'hskip', 'kern', 'vglue', 'hglue', 'nonumber', 'notag', 'centerline', 'scalebox', 'resizebox',
                  'rotatebox', 'captionof', 'listoffigures', 'listoftables', 'tableofcontents', 'newgeometry', 'restoregeometry',
                  'linenumbers', 'nolinenumbers', 'sloppy', 'fussy', 'mbox', 'hbox', 'vbox', 'smash', 'phantom', 'hphantom', 'vphantom',
                  'href', 'url') 


def strip_noise(text):
    """Remove layout-only commands that pandoc cannot place (font switches, spacing, page style). Content
    commands are never touched; ``\\href``/``\\url`` are not in this list."""
    noise = [c for c in NOISE_COMMANDS if c not in ('href', 'url', 'mbox', 'hbox', 'vbox', 'scalebox', 'resizebox', 'rotatebox', 'captionof', 'centerline', 'phantom', 'hphantom', 'vphantom', 'smash')]
    pattern = re.compile(r'\\(?:global\\)?(' + '|'.join(sorted(noise, key=len, reverse=True)) + r')(?![A-Za-z])'
                         r'\s*\*?\s*(?:\[[^\]]*\]\s*)?(?:\{[^{}]*\}\s*)?(?:-?[0-9.]+\s*(?:mm|cm|pt|em|ex|in|\\[a-zA-Z]+)\s*)?')
    previous = None
    while previous != text:
        previous = text
        text = pattern.sub('', text)
    return text


def strip_definitions_in_body(text):
    r"""Macro redefinitions that appear after \begin{document} are author plumbing: \def, \let,
    \newtheorem, \providecommand and \newcommand/\renewcommand (including the name-less forms some
    templates emit) are removed with their balanced bodies so pandoc neither chokes on them nor expands
    them into the prose. Preamble definitions stay for pandoc to use."""
    begin = text.find('\\begin{document}')
    if begin < 0:
        return text
    head, body = text[:begin], text[begin:]
    token = re.compile(r'\\(?:global\s*\\)?(?:def|let|providecommand|newtheorem|renewcommand\*?|newcommand\*?|tcbset|pgfplotsset|tikzset|setlength|definecolor|captionsetup|Needspace|numberwithin)'
                       r'(?![A-Za-z])[ \t]*(?:\{\\?[^{}]*\}[ \t]*)?(?:\\[A-Za-z@]+\*?|[^\s{])?[ \t]*'
                       r'(?:(?:#\d|-|\\@?[A-Za-z]+)[ \t]*)*(?:=[ \t]*\\?[A-Za-z@]+[ \t]*)?(?:\[[^\]]*\][ \t]*)*(?=\{)')
    previous = None
    while previous != body:
        previous = body
        out, pos = [], 0
        for m in token.finditer(body):
            if m.start() < pos or m.end() >= len(body) or body[m.end()] != '{':
                continue
            out.append(body[pos:m.start()])
            pos = matching_brace(body, m.end())
        out.append(body[pos:])
        body = ''.join(out)
    # \let\a=\b and \let\a\b without a brace group
    body = re.sub(r'\\let\s*\\[A-Za-z@]+\*?\s*=?\s*\\?[A-Za-z@]+', '', body)
    return head + body


def simplify_column_specs(text):
    """Make tabular preambles digestible: drop @/!/>/< decorations and expand *{n}{…} repeats."""
    def expand(spec):
        spec = re.sub(r'[<>@!]\{[^{}]*\}', '', spec)

        def repeat(m):
            return m.group(2) * int(m.group(1))
        while re.search(r'\*\{(\d+)\}\{([^{}]*)\}', spec):
            spec = re.sub(r'\*\{(\d+)\}\{([^{}]*)\}', repeat, spec)
        return spec
    return re.sub(r'(\\begin\{(?:tabular\*?|tabularx|longtable)\}\s*(?:\{[^{}]*\})?\s*)\{([^{}]*)\}',
                  lambda m: m.group(1) + '{' + expand(m.group(2)) + '}', text)


def split_minipage_figures(text):
    r"""A float laid out as side-by-side minipages, each with its own \caption (\begin{figure}
    \begin{minipage}…\caption…\end{minipage}\hfill\begin{minipage}…\caption…\end{minipage}\end{figure}),
    loses all but one caption in pandoc. Each captioned minipage becomes its own float instead."""
    def rewrite(m):
        body = m.group(0)
        if body.count('\\caption') < 2 or '\\begin{minipage}' not in body or '\\begin{subfigure}' in body:
            return body
        body = re.sub(r'\\begin\{minipage\}\s*(?:\[[^\]]*\])?\s*(?:\{[^{}]*\})?', '\x00', body)
        body = re.sub(r'\\end\{minipage\}', '\x01', body)
        # \x00 opens a new float, \x01 closes it; the outer float's own markers stay in place
        body = body.replace('\x00', '\\end{' + m.group(1) + '}\n\\begin{' + m.group(1) + '}')
        body = body.replace('\x01', '\\end{' + m.group(1) + '}\n\\begin{' + m.group(1) + '}')
        return body
    return re.sub(r'\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}', rewrite, text, flags=re.S)


def drop_nested_tabulars(text):
    """A tabular nested inside another tabular cell (\\multicolumn{1}{c}{\\textbf{\\begin{tabular}…}}}) is a
    layout trick; keep its cell text and drop the inner markers so pandoc reads the outer table."""
    spans = []
    for m in re.finditer(r'\\begin\{(tabular\*?|tabularx)\}', text):
        end = text.find('\\end{' + m.group(1) + '}', m.end())
        spans.append((m.start(), end, m.group(0)))
    keep = []
    for i, (start, end, token) in enumerate(spans):
        nested = any(j != i and s0 < start and e0 > end for j, (s0, e0, _) in enumerate(spans))
        if nested:
            keep.append((start, start + len(token)))
            keep.append((end, end + len('\\end{' + token.split('{')[1]) + 1))
    keep.sort()
    out, pos = [], 0
    for a, b in keep:
        out.append(text[pos:a]); pos = b
    out.append(text[pos:])
    return ''.join(out)


def unwrap_float_wrappers(text):
    """\\textbf{\\begin{table}…\\end{table}} and friends: pandoc cannot read a float inside a font command."""
    pattern = re.compile(r'\\(?:textbf|textit|emph|textsc|textsf|textrm|underline|text)\s*\{(?=\\s*\\begin\{(?:table|figure|tabular|center))')
    pos = 0
    while True:
        m = pattern.search(text, pos)
        if not m:
            return text
        start = m.end() - 1
        end = matching_brace(text, start)
        inner = text[start + 1:end - 1]
        text = text[:m.start()] + inner + text[end:]
        pos = m.start() + len(inner)


def apply_patch(text, patch_path):
    """Apply a reviewed per-submission patch (``arxiv-patch.json`` in the package): a list of
    {find, replace, flags} regular expressions applied to the prepared LaTeX before pandoc. The patch
    is committed with the reader, so the conversion stays reproducible."""
    if not patch_path.is_file():
        return text
    patch = json.loads(patch_path.read_text(encoding='utf-8'))
    for step in patch.get('patterns', []):
        flags = re.S if 's' in step.get('flags', '') else 0
        text = re.sub(step['find'], step['replace'], text, flags=flags)
    return text


def unwrap_table_layout(text):
    """Keep only the content argument of table layout commands (\\multicolumn, \\multirow, \\makecell,
    \\resizebox, \\rotatebox, \\scalebox, \\adjustbox): the layout is pandoc's to decide. Arguments
    are matched with balanced braces, so a tabular nested in \\resizebox{\\textwidth}{!}{…} survives."""
    token = re.compile(r'\\(' + '|'.join(name for name, _ in TABLE_COMMANDS) + r')\s*(?:\[[^\]]*\]\s*)?(?=\{)')
    nargs = dict(TABLE_COMMANDS)
    previous = None
    while previous != text:
        previous = text
        out, pos = [], 0
        for m in token.finditer(text):
            if m.start() < pos:
                continue
            end, groups = m.end(), []
            for _ in range(nargs[m.group(1)]):
                if end >= len(text) or text[end] != '{':
                    break
                groups.append(text[end + 1:matching_brace(text, end) - 1])
                end = matching_brace(text, end)
            if len(groups) != nargs[m.group(1)]:
                continue
            content = groups[-1]
            if m.group(1) == 'makecell':
                content = re.sub(r'\\\\\s*', ', ', content)
            out.append(text[pos:m.start()])
            out.append(content)
            pos = end
        out.append(text[pos:])
        text = ''.join(out)
    return text


def strip_font_redefinitions(text):
    """Templates that redefine \\texttt/\\textbf/… with catcode tricks (\\lccode, \\catcode) break every
    later call; pandoc's built-in font commands read better anyway."""
    token = re.compile(r'\\(?:re)?newcommand\*?\s*\{\\(texttt|textbf|textit|emph|textsc|textsf|textrm|textmd|textup|textsl|underline)\}'
                       r'\s*(?:\[[^\]]*\]\s*)*(?=\{)')
    out, pos = [], 0
    for m in token.finditer(text):
        if m.start() < pos:
            continue
        end = matching_brace(text, m.end())
        out.append(text[pos:m.start()])
        pos = end
    out.append(text[pos:])
    return ''.join(out)


def simplify_heavy(text):
    """A second chance for submissions on which pandoc stalls: drop boxes, drawings and listings. Section
    text, captions and \\includegraphics references survive."""
    return re.sub(r'\\begin\{(' + HEAVY_ENVS + r')\}.*?\\end\{\1\}', '[omitted]', text, flags=re.S)


def _fallback_render_bbl_items(items_tex):
    """Pure-Python fallback when pandoc fails on a .bbl block's LaTeX syntax."""
    rendered = []
    for idx, item in enumerate(items_tex, 1):
        s = re.sub(r'\\(?:newblock|urlstyle\{[^}]*\})\b', ' ', item)
        s = re.sub(r'\\(href|url)\s+\{', r'\\\1{', s)
        s = re.sub(r'(\\href\{[^{}]*\})\s+\{', r'\1{', s)
        s = re.sub(r'\\href\{([^}]*)\}\{([^}]*)\}', r'[\2](\1)', s)
        s = re.sub(r'\\url\{([^}]*)\}', r'<\1>', s)
        for _ in range(3):
            s = re.sub(r'\\(?:emph|textit|textsl)\{([^{}]*)\}', r'*\1*', s)
            s = re.sub(r'\\(?:textbf|mathbf)\{([^{}]*)\}', r'**\1**', s)
            s = re.sub(r'\\(?:textrm|textsf|textsc|texttt|text|mbox|mathrm|natexlab)\{([^{}]*)\}', r'\1', s)
        s = s.replace('~', ' ').replace('\\&', '&').replace('\\%', '%').replace('\\_', '_')
        s = re.sub(r'\\[A-Za-z@]+\*?\s*', ' ', s)
        s = s.replace('{', '').replace('}', '')
        s = re.sub(r'\s+', ' ', s).strip()
        if s:
            rendered.append(f'[{idx}] {s}')
    return '## References\n\n' + '\n\n'.join(rendered) if rendered else ''


def render_bibliography_block(bbl_block, source_dir):
    """Convert a thebibliography block into a clean '## References' Markdown list with [1] prefixes."""
    inner = re.sub(r'^\\begin\{thebibliography\}(?:\{[^{}]*\})?\s*', '', bbl_block.strip())
    inner = re.sub(r'\\end\{thebibliography\}\s*$', '', inner)
    chunks = re.split(r'\\bibitem\s*(?:\[[^\]]*\])?\s*\{[^}]*\}\s*', inner)
    items_tex = [c.strip() for c in chunks[1:] if c.strip()]
    if not items_tex:
        return ''
    marked = []
    for idx, item in enumerate(items_tex, 1):
        cleaned = re.sub(r'\\(?:newblock|urlstyle\{[^}]*\})\b', ' ', item)
        cleaned = re.sub(r'\\(href|url)\s+\{', r'\\\1{', cleaned)
        cleaned = re.sub(r'(\\href\{[^{}]*\})\s+\{', r'\1{', cleaned)
        marked.append(f'\\par\\noindent AIFRONTIERBIBITEM{idx}~~{cleaned}')
    joined = '\n\n'.join(marked)
    try:
        md, _ = run_pandoc(joined, source_dir, '', timeout=30)
    except FileNotFoundError:
        md = ''
    if not md.strip():
        return _fallback_render_bbl_items(items_tex)
    md = re.sub(r'^#\s*$', '', md, flags=re.M)
    md = re.sub(r'(?m)^AIFRONTIERBIBITEM(\d+)\s*', r'[\1] ', md)
    md = re.sub(r'<!--\s*-->\s?', '', md)
    md = re.sub(r'\n{3,}', '\n\n', md).strip()
    return f'## References\n\n{md}'


def run_pandoc(resolved, source_dir, title, timeout=45):
    with tempfile.TemporaryDirectory() as tmp:
        tpl = Path(tmp) / 'template.md'
        tpl.write_text(TEMPLATE, encoding='utf-8')
        meta = Path(tmp) / 'meta.json'
        meta.write_text(json.dumps({'title': title}), encoding='utf-8')
        proc = subprocess.run(
            [PANDOC, '-f', 'latex', '-t', 'gfm-tex_math_gfm+tex_math_dollars', '--wrap=none', '--standalone',
             '--template', str(tpl), '--metadata-file', str(meta), '--markdown-headings=atx'],
            # Run away from the submission directory: with the figure files present, pandoc stops to
            # inspect every referenced PDF and stalls on large ones. Paths stay as written and are
            # resolved by this script afterwards.
            input=resolved, capture_output=True, text=True, cwd=tmp, check=False, timeout=timeout)
    return proc.stdout, proc.stderr


IMAGE_MD = re.compile(r'!\[([^\]]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)')
IMAGE_HTML = re.compile(r'<img\s+([^>]*)/?>', re.I)


def collect_images(markdown):
    found = []
    for m in IMAGE_MD.finditer(markdown):
        found.append((m.group(2), 'md'))
    for m in re.finditer(r'<(?:img|embed)\s+([^>]*)/?>', markdown, re.I):
        src = re.search(r'\bsrc="([^"]*)"', m.group(1))
        if src:
            found.append((src.group(1), 'html'))
    return found


def inline_html_to_markdown(html):
    html = re.sub(r'<strong>(.*?)</strong>', r'**\1**', html, flags=re.S)
    html = re.sub(r'<b>(.*?)</b>', r'**\1**', html, flags=re.S)
    html = re.sub(r'<em>(.*?)</em>', r'*\1*', html, flags=re.S)
    html = re.sub(r'<i>(.*?)</i>', r'*\1*', html, flags=re.S)
    html = re.sub(r'<code>(.*?)</code>', r'`\1`', html, flags=re.S)
    html = re.sub(r'<a href="([^"]*)"[^>]*>(.*?)</a>', r'[\2](\1)', html, flags=re.S)
    html = re.sub(r'<br\s*/?>', ' ', html)
    return html


def postprocess(markdown, images, replacements, missing):
    """Rewrite image references to images/<name>.webp and drop pandoc's HTML scaffolding."""
    def md_image(m):
        src = m.group(2)
        if src in replacements:
            return f'![{m.group(1)}](images/{replacements[src]}.webp)'
        if src in missing:
            return f'*[Figure unavailable in the source: {src}]*'
        return m.group(0)

    markdown = IMAGE_MD.sub(md_image, markdown)

    def html_image(m):
        attrs = m.group(1)
        src = re.search(r'\bsrc="([^"]*)"', attrs)
        alt = re.search(r'\balt="([^"]*)"', attrs)
        if not src:
            return ''
        if src.group(1) in replacements:
            return f'![{alt.group(1) if alt else ""}](images/{replacements[src.group(1)]}.webp)'
        if src.group(1) in missing:
            return f'*[Figure unavailable in the source: {src.group(1)}]*'
        return m.group(0)

    def figure_block(m):
        block = m.group(0)
        src = re.search(r'<(?:img|embed)\s+[^>]*\bsrc="([^"]*)"', block)
        cap = re.search(r'<figcaption>(.*?)</figcaption>', block, re.S)
        caption = inline_html_to_markdown(cap.group(1)).strip() if cap else ''
        caption = re.sub(r'\s*\n\s*', ' ', caption)
        if src and src.group(1) in replacements:
            image = f'![](images/{replacements[src.group(1)]}.webp)'
        elif src and src.group(1) in missing:
            image = f'*[Figure unavailable in the source: {src.group(1)}]*'
        elif src:
            image = html_image(src)
        else:
            image = ''
        return (image + '\n\n' if image else '') + (caption + '\n\n' if caption else '')

    markdown = re.sub(r'<figure\b[^>]*>.*?</figure>', figure_block, markdown, flags=re.S)
    markdown = re.sub(r'<(?:img|embed)\s+([^>]*)/?>', html_image, markdown, flags=re.I)
    markdown = re.sub(r'<!--\s*-->\s?', '', markdown)
    # an image and the caption that pandoc kept on one line become two paragraphs, so the reader pairs them
    markdown = re.sub(r'^(!\[\]\(images/[^)\s]+\))[ \t]+(?=\S)(.+)$', r'\1\n\n\2', markdown, flags=re.M)
    markdown = re.sub(r'^<div[^>]*>\s*$', '', markdown, flags=re.M)
    markdown = re.sub(r'^</div>\s*$', '', markdown, flags=re.M)
    markdown = re.sub(r'<span[^>]*\s(?:id|data-label)="[^"]*"[^>]*>\s*</span>', '', markdown)
    markdown = re.sub(r'<a href="#[^"]*"[^>]*>([^<]*)</a>', r'\1', markdown)
    markdown = re.sub(r'\n{3,}', '\n\n', markdown)
    return markdown.strip() + '\n'


# ── package writing ───────────────────────────────────────────────────────

def package_images(record, image_dir, source_dir, replacements, sizes):
    keep = set()
    assets = []
    for src, name in replacements.items():
        path = image_dir / f'{name}.webp'
        if not path.is_file():
            continue
        keep.add(path.name)
        source_path = (source_dir / src).resolve()
        assets.append({
            'path': path.relative_to(ROOT).as_posix(), 'sha256': checksum(path),
            'source_path': source_path.relative_to(ROOT).as_posix() if str(source_path).startswith(str(ROOT)) else str(source_path),
            'source_sha256': name, 'site_path': f"assets/textfold-images/{record['vendor']}/{record['slug']}/{name}.webp",
            'width': sizes.get(name, [0, 0])[0], 'height': sizes.get(name, [0, 0])[1]})
    for stale in image_dir.glob('*.webp'):
        if stale.name not in keep:
            stale.unlink()
    return assets


def convert_one(record, source, args, report):
    from fulltext_build import build_document
    vendor, slug = record['vendor'], record['slug']
    source_dir = ROOT / source['source_dir']
    package = ROOT / 'reader-content' / vendor / slug
    fulltext = package / 'fulltext.md'
    image_dir = package / 'images'
    if fulltext.is_file() and not args.overwrite:
        report.append({'id': record['id'], 'status': 'kept', 'note': 'fulltext.md exists'})
        return None
    candidates = source.get('documentclass_tex_files') or []
    main = choose_main(source_dir, candidates, slug, source['arxiv_id'])
    if not main:
        report.append({'id': record['id'], 'status': 'no-tex', 'main': None})
        return None
    try:
        text = strip_comments(read(source_dir / main))
        text = expand_inputs(text, source_dir)
        text = strip_false_conditionals(text)
        text = strip_wrappers(text)
        text = unwrap_optional(text)
        text = remove_definitions(text)
        text = strip_font_redefinitions(text)
        text = expand_reference_macros(text)
        text = expand_abbreviations(text)
        text, bib = splice_bibliography(text, source_dir, Path(main).stem)
        search_paths = graphics_paths(text, source_dir)
        resolver = Resolver(text).run(bib)
        resolved = resolver.text
        # The catalog supplies the reader's title; the authors' \title may hold logos and line breaks.
        resolved = re.sub(r'\\title\s*\{', lambda m: '\\' + 'title{' + '}' if False else m.group(0), resolved)
        title_group = re.search(r'\\title\s*\{', resolved)
        if title_group:
            brace = title_group.end() - 1
            resolved = resolved[:title_group.start()] + resolved[matching_brace(resolved, brace):]
        resolved = remove_commands(resolved, ('thanks', 'email', 'orcid', 'inst', 'affil', 'sep', 'DeclareMathOperator', 'DeclarePairedDelimiter',
                                               'tcbset', 'pgfplotsset', 'tikzset', 'setlength', 'newtcolorbox', 'definecolor', 'setcounter',
                                               'addtocounter', 'numberwithin', 'captionsetup', 'hypersetup', 'pdfinfo', 'pagenumbering',
                                               'setmainfont', 'setmathfont', 'lstset', 'algorithmicrequire', 'floatname', 'extrafloats'))
        resolved = strip_definitions_in_body(resolved)
        resolved = re.sub(r'\\and(?![A-Za-z])', ', ', resolved)
        resolved = re.sub(r'\\maketitle\b|\\oldmaketitle\b|\\makeatletter\b|\\makeatother\b', '', resolved)
        resolved = strip_noise(resolved)
        resolved = simplify_column_specs(resolved)
        resolved = unwrap_float_wrappers(resolved)
        resolved = split_minipage_figures(resolved)
        resolved = unwrap_table_layout(resolved)
        resolved = drop_nested_tabulars(resolved)
        resolved = apply_patch(resolved, package / 'arxiv-patch.json')
        bib_md = ''
        thebib_m = re.search(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}', resolved, re.S)
        if thebib_m:
            bib_md = render_bibliography_block(thebib_m.group(0), source_dir)
            if bib_md:
                resolved = resolved[:thebib_m.start()] + '\n\nAIFRONTIER_REFERENCES_PLACEHOLDER\n\n' + resolved[thebib_m.end():]
        simplified = False
        try:
            markdown, stderr = run_pandoc(resolved, source_dir, record['title'])
        except subprocess.TimeoutExpired:
            simplified = True
            markdown, stderr = run_pandoc(simplify_heavy(resolved), source_dir, record['title'], timeout=60)
    except subprocess.TimeoutExpired:
        report.append({'id': record['id'], 'status': 'pandoc-timeout'})
        return None
    except Exception as error:  # noqa: BLE001
        report.append({'id': record['id'], 'status': 'error', 'error': str(error)})
        return None
    if not markdown.strip():
        status = 'empty' if not simplified else 'empty-after-simplify'
        report.append({'id': record['id'], 'status': status, 'stderr': stderr[-800:]})
        return None
    # Figures -----------------------------------------------------------------
    image_dir.mkdir(parents=True, exist_ok=True)
    replacements, missing, sizes = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for src, _ in collect_images(markdown):
            if src in replacements or src in missing or src.startswith('http'):
                continue
            found = locate_figure(src, search_paths, source_dir)
            if not found:
                missing[src] = 'not found'
                continue
            try:
                name = hashlib.sha256(found.read_bytes()).hexdigest()
                target = image_dir / f'{name}.webp'
                if not target.is_file():
                    sizes[name] = to_webp(found, target, work)
                else:
                    from PIL import Image
                    with Image.open(target) as im:
                        sizes[name] = im.size
                replacements[src] = name
            except Exception as error:  # noqa: BLE001
                missing[src] = str(error)
    body = postprocess(markdown, image_dir, replacements, missing)
    if bib_md:
        body = body.replace('AIFRONTIER\\_REFERENCES\\_PLACEHOLDER', bib_md).replace('AIFRONTIER_REFERENCES_PLACEHOLDER', bib_md)
        body = re.sub(r'\n{3,}', '\n\n', body)
    front = ['---', f"id: {record['id']}", f"title: {record['title']}",
             f"source_url: {source['abs_url']}", f"source_sha256: {record['source_sha256']}",
             f"arxiv_id: {source['arxiv_id']}", f"arxiv_version: {source.get('version') or ''}",
             f"arxiv_eprint_sha256: {source['eprint_sha256']}", f"arxiv_main_tex: {main}", '---', '']
    package.mkdir(parents=True, exist_ok=True)
    fulltext.write_text('\n'.join(front) + body, encoding='utf-8')
    # Index -------------------------------------------------------------------
    if args.no_index:
        report.append({'id': record['id'], 'status': 'converted', 'main': main, 'simplified': simplified, 'images': len(replacements),
                       'missing_images': sorted(missing), 'unresolved_refs': sorted(set(resolver.unresolved)), 'chars': len(body),
                       'stderr': stderr[-400:] if stderr.strip() else '', 'pruned_ocr': None})
        return None
    index = json.loads(INDEX.read_text(encoding='utf-8'))
    entry = next((r for r in index['reports'] if r['id'] == record['id']), None)
    if entry is None:
        # A report collected after the OCR era: its first reader is built here from the LaTeX source.
        entry = {'id': record['id'], 'vendor': vendor, 'title': record['title'], 'version': record.get('version', ''),
                 'source_pdf': record['source_pdf'], 'source_sha256': record['source_sha256'],
                 'source_url': record['source_url'], 'images': [], 'sections': 0, 'units': 0,
                 'doc_meta': {'id': record['id'], 'title': record['title'], 'authors': [], 'date': record.get('published_date', ''),
                              'version': record.get('version', ''), 'abs_url': record['source_url'], 'html_url': record['source_url'],
                              'source': {'kind': 'markdown', 'name': 'fulltext.md'}, 'source_sha256': record['source_sha256'],
                              'label': record['title'], 'license': '', 'langs': ['en'], 'stale': [], 'versions': {},
                              'local': True, 'ai_generated': False, 'folding': 'first-sentence'}}
        index['reports'].append(entry)
        index['reports'].sort(key=lambda r: r['id'])
    for key in ('ocr_markdown', 'ocr_sha256', 'text_cleanup', 'table_image_fallbacks'):
        entry.pop(key, None)
    # A re-conversion follows the catalog's current revision, so the index binding must follow it too.
    entry.update(origin='arxiv', version=record.get('version', ''), source_pdf=record['source_pdf'],
                 source_sha256=record['source_sha256'], source_url=record['source_url'], title=record['title'])
    entry['arxiv'] = {k: source.get(k) for k in ('arxiv_id', 'version', 'abs_url', 'eprint_url', 'eprint_sha256', 'license')}
    entry['arxiv']['main_tex'] = main
    entry['images'] = package_images({'vendor': vendor, 'slug': slug}, image_dir, source_dir, replacements, sizes)
    entry['document_path'] = fulltext.relative_to(ROOT).as_posix()
    meta = dict(entry.get('doc_meta') or {})
    meta.update(id=record['id'], title=record['title'], version=record.get('version', ''), abs_url=source['abs_url'],
                html_url=source['abs_url'], source_sha256=record['source_sha256'], label=record['title'])
    entry['doc_meta'] = meta
    try:
        doc = build_document(entry, fulltext)
    except Exception as error:  # noqa: BLE001
        report.append({'id': record['id'], 'status': 'build-error', 'error': str(error)})
        return None
    entry['doc_meta'] = doc['meta']
    entry['sections'] = len(doc['chunks'])
    entry['units'] = len(doc['units'])
    entry.pop('ocr_sha256', None)
    INDEX.write_text(json.dumps(index, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    # OCR workspace -------------------------------------------------------------
    pruned = None
    if args.prune_ocr and record.get('ocr_markdown'):
        ocr_dir = (ROOT / record['ocr_markdown']).parent
        if ocr_dir.is_dir() and 'ocr' in ocr_dir.relative_to(ROOT).parts[:1]:
            shutil.rmtree(ocr_dir)
            pruned = ocr_dir.relative_to(ROOT).as_posix()
    unresolved = sorted(set(resolver.unresolved))
    report.append({'id': record['id'], 'status': 'converted', 'main': main, 'simplified': simplified, 'images': len(replacements),
                   'missing_images': sorted(missing), 'unresolved_refs': unresolved, 'chars': len(body),
                   'stderr': stderr[-400:] if stderr.strip() else '', 'pruned_ocr': pruned})
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--vendor', action='append', default=[], help='only this vendor (repeatable)')
    parser.add_argument('--slug', action='append', default=[], help='only this report slug (repeatable)')
    parser.add_argument('--overwrite', action='store_true', help='replace an existing fulltext.md')
    parser.add_argument('--prune-ocr', action='store_true', help='delete the OCR workspace of converted reports')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--timeout', type=int, default=300, help='seconds allowed per report')
    parser.add_argument('--no-index', action='store_true',
                        help='write only the package files (fulltext.md, images, arxiv-patch.json), never the shared index or report')
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    with open(ROOT / 'catalog.csv', newline='', encoding='utf-8') as stream:
        rows = {r['local_path']: r for r in csv.DictReader(stream) if r['status'] == 'archived'}
    readers = {r['source_pdf']: r for r in json.loads(INDEX.read_text(encoding='utf-8'))['reports']}
    summaries = {r.get('source_pdf'): r for r in json.loads((ROOT / 'abstracts/index.json').read_text(encoding='utf-8'))['reports']
                 if r.get('source_pdf')}
    report, done = [], 0
    for source in manifest['sources']:
        if source.get('status') not in ('latex', 'tex_only'):
            continue
        row = rows.get(source['catalog_pdf'])
        if not row:
            continue
        reader = readers.get(source['catalog_pdf'])
        slug = (reader or {}).get('id', '').split(':', 1)[-1] or (summaries.get(source['catalog_pdf']) or {}).get('id', '').split(':', 1)[-1] \
            or Path(row['local_path']).stem + '--source-' + row['sha256'][:8]
        if args.vendor and row['vendor'] not in args.vendor:
            continue
        if args.slug and slug not in args.slug:
            continue
        record = dict(reader or {})
        record.update(id=f"{row['vendor']}:{slug}", vendor=row['vendor'], slug=slug, title=row['title'],
                      version=row.get('version', ''), source_pdf=row['local_path'], source_sha256=row['sha256'],
                      source_url=row['source_url'], published_date=row.get('published_date', ''))
        if 'source_dir' not in source:
            source['source_dir'] = str(Path(source['path']).parent / 'source')
        started = time.time()
        if hasattr(signal, 'SIGALRM'):
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(args.timeout)
        try:
            convert_one(record, source, args, report)
        except TimeoutError:
            report.append({'id': record['id'], 'status': 'timeout', 'seconds': args.timeout})
        except Exception as error:  # noqa: BLE001 - one broken submission must not stop the batch
            report.append({'id': record['id'], 'status': 'error', 'error': f'{type(error).__name__}: {error}'})
        finally:
            if hasattr(signal, 'SIGALRM'):
                signal.alarm(0)
        done += 1
        if not args.no_index:
            REPORT.parent.mkdir(parents=True, exist_ok=True)
            REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False))
        detail = ''
        if report[-1]['status'] != 'converted':
            detail = ' ' + re.sub(r'\s+', ' ', report[-1].get('stderr', '') or report[-1].get('error', ''))[-300:].strip()
        print(f"[{done}] {record['id']} -> {report[-1]['status']} ({time.time() - started:.1f}s){detail}", flush=True)
        if args.limit and done >= args.limit:
            break
    counts = {}
    for item in report:
        counts[item['status']] = counts.get(item['status'], 0) + 1
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
