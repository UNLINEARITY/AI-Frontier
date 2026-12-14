"""LaTeX-source reader regressions: cross-reference numbering, citations, comments and document selection.

These tests use small inline LaTeX fixtures; they never call the network, pandoc or a model.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from arxiv_fulltext import (Resolver, choose_main, expand_inputs, expand_reference_macros, parse_bbl,  # noqa: E402
                            remove_definitions,  # noqa: E402
                            splice_bibliography, strip_comments, strip_false_conditionals, strip_wrappers, unwrap_optional)

BBL = r"""\begin{thebibliography}{2}
\bibitem[{Author et~al.(2021)Author, Second Author and Third}]{alpha}
A. Author, B. Author.
\newblock Title alpha, 2021.
\bibitem[Beta(2020)]{beta}
B. Beta.
\newblock Title beta, 2020.
\end{thebibliography}
"""


class LatexPreparationTests(unittest.TestCase):
    def test_comments_swallow_their_line_end(self):
        text = 'first % note\nsecond\n%\nthird\\%\nfourth % x'
        self.assertEqual(strip_comments(text), 'first second\nthird\\%\nfourth ')

    def test_twocolumn_title_block_is_unwrapped_but_renewcommand_is_not(self):
        text = r'\twocolumn[{\renewcommand\twocolumn[1][]{#1} \maketitle \begin{center}X\end{center}}]' + '\n' + r'\twocolumn'
        unwrapped = unwrap_optional(text)
        self.assertIn(r'\renewcommand\twocolumn[1][]{#1}', unwrapped)
        self.assertIn(r'\begin{center}X\end{center}', unwrapped)
        self.assertNotIn(r'\twocolumn[{', unwrapped)
        self.assertTrue(unwrapped.endswith(r'\twocolumn'))

    def test_inputs_are_expanded_and_missing_inputs_dropped(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / 'main.tex').write_text('A\\input{part}B\\input{gone}C', encoding='utf-8')
            (base / 'part.tex').write_text('[part]', encoding='utf-8')
            self.assertEqual(expand_inputs('A\\input{part}B\\input{gone}C', base), 'A\n[part]\nBC')

    def test_wrapper_environments_are_dropped_but_their_content_kept(self):
        text = r'\begin{document}\begin{CJK*}{UTF8}{gbsn}\section{引言} Body. \end{CJK*}\begin{refsection}More\end{refsection}'
        self.assertEqual(strip_wrappers(text), r'\begin{document}\section{引言} Body. More')

    def test_subimport_sections_are_expanded_relative_to_their_directory(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / 'sections').mkdir()
            (base / 'main.tex').write_text(r'\documentclass{article}\subimport{sections}{intro}\input{sections/other}', encoding='utf-8')
            (base / 'sections' / 'intro.tex').write_text(r'\subimport{sub}{deep}', encoding='utf-8')
            (base / 'sections' / 'sub').mkdir()
            (base / 'sections' / 'sub' / 'deep.tex').write_text('[deep]', encoding='utf-8')
            (base / 'sections' / 'other.tex').write_text('[other]', encoding='utf-8')
            self.assertEqual(expand_inputs(r'\subimport{sections}{intro}\input{sections/other}', base), '\n\n[deep]\n\n\n[other]\n')

    def test_undigestible_definitions_are_removed(self):
        text = r'A\newcolumntype{L}[1]{>{\raggedright\arraybackslash}m{#1}}B\newcommand{, y}[1]{\todo{x}}C\newcommand{\ok}{fine}D'
        self.assertEqual(remove_definitions(text), r'ABC\newcommand{\ok}{fine}D')

    def test_reference_macros_are_expanded_before_resolution(self):
        text = r'\def\Secref#1{Section~\ref{#1}} \newcommand{\figref}[1]{Fig.~\ref{#1}} See \Secref{sec:a} and \figref{fig:b}.'
        self.assertEqual(expand_reference_macros(text), text[:text.index(' See ')] + r' See Section~\ref{sec:a} and Fig.~\ref{fig:b}.')

    def test_bibliography_is_spliced_from_the_compiled_bbl(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / 'main.bbl').write_text(BBL, encoding='utf-8')
            text, bib = splice_bibliography(r'\bibliographystyle{plainnat}\bibliography{ref}\end{document}', base, 'main')
            self.assertNotIn(r'\bibliography{ref}', text)
            self.assertIn(r'\bibitem[{Author et~al.(2021)Author, Second Author and Third}]{alpha}', text)
            self.assertEqual(bib, [('alpha', 1, 'Author et al.'), ('beta', 2, 'Beta')])

    def test_bibitem_order(self):
        self.assertEqual([k for k, _, _ in parse_bbl(BBL)], ['alpha', 'beta'])


class ResolverTests(unittest.TestCase):
    def test_sections_figures_tables_equations_and_citations(self):
        text = r"""
\begin{document}
\section{Intro\label{sec:intro}} See \Cref{fig:a}, \ref{tab:t}, \cite{beta} and \citet{alpha}.
\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figs/a.pdf}
\caption{First figure.\label{fig:a}}
\end{figure}
\subsection{Details\label{sec:detail}}
\begin{equation}
e = mc^2 \label{eq:mass}
\end{equation}
\begin{align}
a &= b \label{eq:one} \\
c &= d \nonumber \\
e &= f \label{eq:three}
\end{align}
Equations \eqref{eq:mass}, \eqref{eq:one}, \eqref{eq:three}. Section \ref{sec:detail}.
\begin{table}
\caption{Results\label{tab:t}}
\begin{tabular}{ll} a & b \end{tabular}
\end{table}
\appendix
\section{Proofs\label{app:proof}}
\end{document}
"""
        resolver = Resolver(text).run(parse_bbl(BBL))
        out = resolver.text
        self.assertEqual(resolver.labels, {'sec:intro': '1', 'fig:a': '1', 'sec:detail': '1.1', 'eq:mass': '1',
                                          'eq:one': '2', 'eq:three': '3', 'tab:t': '1', 'app:proof': 'A'})
        self.assertIn(r'\section{1 Intro}', out)
        self.assertIn(r'\subsection{1.1 Details}', out)
        self.assertIn(r'\caption{Figure 1: First figure.}', out)
        self.assertIn(r'\caption{Table 1: Results}', out)
        self.assertIn(r'\section{A Proofs}', out)
        self.assertIn('See Figure 1, 1, [2] and Author et al. [1].', out)
        self.assertIn('Equations (1), (2), (3). Section 1.1.', out)
        self.assertEqual(resolver.unresolved, [])

    def test_unresolved_labels_are_reported_and_shown_as_question_marks(self):
        resolver = Resolver(r'See \ref{fig:missing} and \cite{nope}.').run([])
        self.assertEqual(resolver.unresolved, ['fig:missing', 'cite:nope'])
        self.assertEqual(resolver.text, 'See ?? and .')

    def test_multi_line_equations_number_each_row(self):
        text = r"""\begin{align} a &= b \\ c &= d \nonumber \end{align} \label{x} \begin{equation} z \label{eq:z}\end{equation}"""
        resolver = Resolver(text).run([])
        # Only the first align row is numbered; the loose label after the block is unresolved.
        self.assertEqual(resolver.labels['eq:z'], '2')
        self.assertIn('x', resolver.unresolved)

    def test_strip_false_conditionals_drops_disabled_blocks_and_preserves_else_and_preamble(self):
        text = (
            r"\ifx\pdfoutput\undefined\fi" + "\n"
            r"\begin{document}" + "\n"
            r"Keep before. \if0 Draft hidden \iftrue nested \else also hidden \fi end. \fi "
            r"\iffalse Hidden arm \else Shown else arm \fi Keep after." + "\n"
            r"\end{document}"
        )
        cleaned = strip_false_conditionals(text)
        self.assertIn(r"\ifx\pdfoutput\undefined\fi", cleaned)
        self.assertIn("Keep before.", cleaned)
        self.assertIn("Shown else arm", cleaned)
        self.assertIn("Keep after.", cleaned)
        self.assertNotIn("Draft hidden", cleaned)
        self.assertNotIn("also hidden", cleaned)
        self.assertNotIn("Hidden arm", cleaned)

    def test_longtable_uses_table_counter_and_registers_label(self):
        text = (
            r"\begin{document}"
            r"\begin{figure}\caption{First Fig}\label{fig:first}\end{figure}"
            r"\begin{longtable}{ll}\caption{Safety results}\label{tab:safe}\\"
            r"A & B \\ \end{longtable}"
            r"See Figure~\ref{fig:first} and Table~\ref{tab:safe}."
            r"\end{document}"
        )
        resolver = Resolver(text).run([])
        self.assertEqual(resolver.labels['fig:first'], '1')
        self.assertEqual(resolver.labels['tab:safe'], '1')
        self.assertIn('Table~1.', resolver.text)
        self.assertNotIn('??', resolver.text)
        self.assertEqual(resolver.unresolved, [])


class MainDocumentTests(unittest.TestCase):
    def test_root_document_that_includes_the_others_is_chosen(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / 'main.tex').write_text(r'\documentclass{article}\input{ch1}', encoding='utf-8')
            (base / 'ch1.tex').write_text(r'\documentclass{article}\section{One}', encoding='utf-8')
            self.assertEqual(choose_main(base, ['main.tex', 'ch1.tex'], 'x', '1234.5678'), 'main.tex')

    def test_preferred_name_wins_over_section_count(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / 'paper.tex').write_text(r'\documentclass{article}\section{A}', encoding='utf-8')
            (base / 'supp.tex').write_text(r'\documentclass{article}\section{A}\section{B}\section{C}', encoding='utf-8')
            self.assertEqual(choose_main(base, ['supp.tex', 'paper.tex'], 'x', '1234.5678'), 'paper.tex')


if __name__ == '__main__':
    unittest.main()
