// Mount TextFold in the existing page flow, with no iframe or inner scroll area.
(() => {
  const host = document.querySelector('[data-textfold-inline]');
  if (!host) return;
  const assets = new URL(host.dataset.assets, location.href);
  const dataUrl = new URL(host.dataset.document, location.href);
  const root = host.attachShadow({mode: 'open'});
  // Keep the page's loading message visible while fetching the document.
  const placeholder = document.createElement('slot');
  root.append(placeholder);
  let ready = false;
  const hosted = selector => selector
    .replace(/(^|[\s,>+~(])(?:html|:root)((?:\[[^\]]*\]|\.[\w-]+|:not\([^)]*\))*)(?=[\s,>+~)]|$)/g,
      (_, before, qualifier) => `${before}:host${qualifier ? `(${qualifier})` : ''}`)
    .replace(/(^|[\s,>+~])body(?=[\s,.#:[>+~]|$)/g, '$1.reader-shell');
  function sheetFor(text) {
    const parsed = new CSSStyleSheet(); parsed.replaceSync(text);
    const walk = rules => [...rules].map(rule => {
      if (rule.selectorText !== undefined) return `${hosted(rule.selectorText)} {${rule.style.cssText}}`;
      if (rule.cssRules && !rule.name) {
        const header = rule.cssText.slice(0, rule.cssText.indexOf('{'));
        return `${header}{${walk(rule.cssRules)}}`;
      }
      return rule.cssText;
    }).join('\n');
    const sheet = new CSSStyleSheet(); sheet.replaceSync(walk(parsed.cssRules)); return sheet;
  }
  async function get(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Reader asset ${response.status}`);
    return response;
  }
  function script(name) {
    return new Promise((resolve, reject) => {
      const element = document.createElement('script');
      element.src = new URL(name, assets).href;
      element.onload = resolve; element.onerror = reject;
      document.head.append(element);
    });
  }
  // Render once before the reader builds its token views. Keeping HTML on
  // each atom also preserves the formula when the user switches detail levels.
  function typeset(data) {
    const template = document.createElement('template');
    for (const part of [...Object.values(data.atoms), ...data.blocks, ...data.chunks]) {
      // The Markdown converter can leave a display environment in a
      // code atom when a matrix row starts with a square bracket.
      if (part.html?.startsWith('<code>$') && window.katex) {
        template.innerHTML = part.html;
        const match = template.content.firstElementChild.textContent.trim()
          .match(/^\$(\\begin\{(align\*?|equation\*?)\}[\s\S]+\\end\{\2\})\$$/);
        if (match) {
          const tex = match[1].replace(/(\\\\\s*)(?=\[(?!-?[\d.]+\s*(?:pt|em|ex|mm|cm)\]))/g, '$1{}');
          try {
            part.html = '<span class="fold-display">' + window.katex.renderToString(tex,
              {displayMode: true, trust: false, strict: 'ignore', maxSize: 20}) + '</span>';
          } catch { /* Keep the source if the environment is unsupported. */ }
        }
        continue;
      }
      if (!part.html?.includes('<math')) continue;
      template.innerHTML = part.html;
      for (const math of template.content.querySelectorAll('math')) {
        const tex = math.getAttribute('alttext')?.trim();
        const displayMode = part.k === 'eq' || math.getAttribute('display') === 'block';
        const wrapper = document.createElement('span');
        math.replaceWith(wrapper);
        if (tex && window.katex) {
          try {
            window.katex.render(tex, wrapper, {displayMode, trust: false, strict: 'ignore', maxSize: 20});
            continue;
          } catch { /* Retain MathML for document-specific macros. */ }
        }
        // Native MathML can ignore max-width and overflow on the math node.
        wrapper.className = 'native-math';
        wrapper.replaceChildren(math);
      }
      part.html = template.innerHTML;
    }
  }
  // Bind only explicit, unique bibliography numbers. The array order and
  // generated IDs alone are not evidence of the author's numbering.
  function bindCitations(data) {
    if (!data.bib) return;
    const template = document.createElement('template');
    template.innerHTML = data.bib;
    const numbers = new Map();
    for (const entry of template.content.querySelectorAll('.ltx_bibitem[id]')) {
      const number = entry.textContent.match(/^\s*\[(\d+)\]/)?.[1];
      if (number) numbers.set(number, numbers.has(number) ? null : entry);
    }
    for (const unit of Object.values(data.units)) {
      const tokens = unit.toks;
      for (let i = 0; i < tokens.length; i++) {
        if (tokens[i].t !== '[') continue;
        let j = i + 1;
        while (/^\d+$/.test(tokens[j]?.t) && tokens[j + 1]?.t === ',') j += 2;
        if (!/^\d+$/.test(tokens[j]?.t) || tokens[j + 1]?.t !== ']') continue;
        for (let k = i + 1; k <= j; k += 2) {
          const token = tokens[k], entry = numbers.get(token.t);
          if (!entry) continue;
          const key = 'citation-' + token.t;
          const button = document.createElement('button');
          button.type = 'button';
          button.dataset.citation = entry.id;
          button.textContent = token.t;
          button.title = entry.textContent.slice(0, 220);
          data.atoms[key] = {kind: 'ref', text: token.t, html: button.outerHTML};
          token.a = key;
        }
      }
    }
  }
  function theme() { host.dataset.theme = document.documentElement.dataset.theme; }
  theme();
  new MutationObserver(theme).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
  const scrollToSection = id => {
    const section = root.getElementById(id);
    if (!section) return;
    section.scrollIntoView({block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
  };
  for (const link of document.querySelectorAll('[data-fold-section]')) {
    link.addEventListener('click', event => {
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
      event.preventDefault();
      const id = link.dataset.foldSection;
      if (ready) scrollToSection(id);
      else addEventListener('ai-frontier-reader-ready', () => scrollToSection(id), {once: true});
      history.replaceState(null, '', `#${encodeURIComponent(id)}`);
    });
  }
  addEventListener('ai-frontier-reader-ready', () => {
    // Assign only automatic tags, once in document order. CSS counters
    // would renumber equations whenever sections are folded or reserved.
    root.querySelectorAll('#doc .eqn-num').forEach((node, index) => {
      node.textContent = '(' + (index + 1) + ')';
    });
    ready = true; host.removeAttribute('aria-busy');
    // Some papers repeat the title as the first section. Keep the section
    // target and author details, but avoid a second title in the full view.
    const opening = root.querySelector('.chunk > .hd');
    const key = text => text.toLowerCase().replace(/\s+/g, ' ').trim();
    if (opening && key(opening.textContent) === key(document.querySelector('.reader-head h1').textContent)) {
      opening.classList.add('repeated-title');
    }
    host.querySelector('.textfold-loading')?.remove();
    if (location.hash) scrollToSection(decodeURIComponent(location.hash.slice(1)));
  }, {once: true});
  // Native figure enlargement locks this same document, then restores it.
  new MutationObserver(() => {
    const open = host.classList.contains('lb-open');
    document.documentElement.classList.toggle('textfold-lightbox-open', open);
  }).observe(host, {attributes: true, attributeFilter: ['class']});
  (async () => {
    try {
      const [shell, base, overrides, inline, data] = await Promise.all([
        get(new URL('inline.html', assets)).then(r => r.text()),
        get(new URL('reader.css', assets)).then(r => r.text()),
        get(new URL('site-overrides.css', assets)).then(r => r.text()),
        get(new URL('inline.css', assets)).then(r => r.text()),
        get(dataUrl).then(r => r.arrayBuffer()),
      ]);
      const stream = new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'));
      let json = await new Response(stream).text();
      json = json.replaceAll('../../assets/textfold-images/', new URL('../textfold-images/', assets).href);
      const documentData = JSON.parse(json);
      documentData.katex = new URL('katex/', assets).href;
      typeset(documentData);
      bindCitations(documentData);
      root.innerHTML = shell;
      // Document styles do not cross the shadow boundary.
      const fonts = document.createElement('link');
      fonts.rel = 'stylesheet';
      fonts.href = new URL('katex/katex.min.css', assets).href;
      root.append(fonts);
      root.adoptedStyleSheets = [sheetFor(base), sheetFor(overrides), sheetFor(inline)];
      root.getElementById('paper-data').textContent = JSON.stringify(documentData);
      await script('i18n.js');
      await script('reader.js');
      if (!ready) throw new Error('Reader did not initialize');
      // Update the site's existing progress indicator after the full text arrives.
      dispatchEvent(new Event('scroll'));
    } catch (error) {
      root.replaceChildren(placeholder); host.removeAttribute('aria-busy');
      dispatchEvent(new Event('ai-frontier-reader-error'));
      const loading = host.querySelector('.textfold-loading');
      if (loading) { loading.textContent = host.dataset.ui === 'zh' ? '全文加载失败，请打开官方来源。' : 'Full text could not load. Open the official source.'; loading.setAttribute('role', 'alert'); }
    }
  })();
})();
