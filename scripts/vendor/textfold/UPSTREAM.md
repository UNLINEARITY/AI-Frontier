# TextFold parsing subset

Source: https://github.com/chenxiachan/textfold

Pinned commit: `2cd77e0987b590f9f67154bcdda76c59e6870b73` (TextFold 0.10.7).

These modules parse Markdown, sanitize HTML, retain figures, tables and math, and tokenize source paragraphs. AI Frontier modifies `semantic.py` to attach the package's image dimensions after figure detection, so browsers reserve space before the images load. The other modules are unchanged. Only the local, extractive ladder is used by `scripts/textfold_sources.py`. No upstream model, provider or server code is included. LICENSE and NOTICE apply. Frontend assets have their own notice in `site/vendor/textfold/`.
