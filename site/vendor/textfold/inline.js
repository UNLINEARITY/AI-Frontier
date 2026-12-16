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
  function preloadScript(name) {
    const href = new URL(name, assets).href;
    if ([...document.head.querySelectorAll('link[rel="preload"]')].some(el => el.href === href)) return;
    const link = document.createElement('link');
    link.rel = 'preload'; link.as = 'script'; link.href = href;
    document.head.append(link);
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
  // Bind only explicit, unique bibliography numbers using the strict bracket parser
  // so mathematical intervals like [0, 1] are never treated as citations.
  function bindCitations(data) {
    const parser = globalThis.textfoldCitations;
    if (!data.bib || !parser) return;
    const template = document.createElement('template');
    template.innerHTML = data.bib;
    const numbers = new Map();
    for (const entry of template.content.querySelectorAll('.ltx_bibitem[id]')) {
      const number = entry.dataset.num || entry.textContent.match(/^\s*\[(\d+)\]/)?.[1];
      if (number) numbers.set(number, numbers.has(number) ? null : entry);
    }
    const validNumbers = new Set();
    for (const [num, entry] of numbers) {
      if (entry) validNumbers.add(num);
    }
    if (!validNumbers.size) return;

    const zh = host.dataset.ui === 'zh';
    for (const unit of Object.values(data.units)) {
      const tokens = unit.toks;
      for (let i = 0; i < tokens.length; i++) {
        if (tokens[i].t !== '[') continue;
        const parsed = parser.parseCitationBracket(tokens, i, validNumbers);
        if (!parsed) continue;
        for (const item of parsed.items) {
          const entryIds = [];
          const nums = [];
          for (const n of item.nums) {
            const entry = numbers.get(n);
            if (entry) {
              entryIds.push(entry.id);
              nums.push(n);
            }
          }
          if (!entryIds.length) continue;
          const key = `citation-${nums.join('-')}:${item.text}`;
          if (!data.atoms[key]) {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'cite-ref';
            button.dataset.citation = entryIds.join(',');
            button.dataset.citeNums = nums.join(',');
            button.setAttribute('aria-haspopup', 'dialog');
            button.setAttribute('aria-label', zh ? `参考文献 [${item.text}]` : `Citation [${item.text}]`);
            button.textContent = item.text;
            data.atoms[key] = {kind: 'ref', text: item.text, html: button.outerHTML};
          }
          tokens[item.tokenIdx].a = key;
        }
        i = parsed.endIdx;
      }
    }
  }
  function theme() { host.dataset.theme = document.documentElement.dataset.theme; }
  theme();
  new MutationObserver(theme).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
  const scrollToSection = id => {
    const section = root.getElementById(id);
    if (!section) return;
    if (section.matches('details.bib')) section.open = true;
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
    for (const node of root.querySelectorAll('.madewith, .local-fold-note')) node.remove();
    setupCitationsAndBibliography();
    if (location.hash) scrollToSection(decodeURIComponent(location.hash.slice(1)));
    setupReadingPlace();
  }, {once: true});
  // Resume is explicit: opening a shared section or using browser Back always
  // keeps its own destination. Store only local document and paragraph IDs.
  function setupReadingPlace() {
    const toc = document.querySelector('.reader-toc');
    const list = toc?.querySelector('ol');
    if (!list) return;
    const entries = [...list.querySelectorAll('[data-fold-section]')].map(link =>
      ({link, section: root.getElementById(link.dataset.foldSection)})).filter(e => e.section);
    if (!entries.length) return;
    const key = 'af-reading-places-v1', path = dataUrl.pathname;
    function places() {
      try {
        const value = JSON.parse(localStorage.getItem(key));
        return Array.isArray(value) ? value.filter(item => item?.path && item.section) : [];
      } catch { return []; }
    }
    function current() {
      const line = Math.max(120, innerHeight * .32);
      let lo = 0, hi = entries.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (entries[mid].section.getBoundingClientRect().top <= line) lo = mid + 1;
        else hi = mid;
      }
      return entries[lo - 1];
    }
    const previous = places().find(item => item.path === path);
    let saved = entries.find(entry => entry.section.id === previous?.section);
    if (saved) {
      const target = saved;
      const row = document.createElement('li'), link = document.createElement('a');
      link.href = target.link.href;
      link.className = 'resume-reading';
      link.textContent = (host.dataset.ui === 'zh' ? '继续阅读 · ' : 'Resume · ') + target.link.textContent.trim();
      link.onclick = event => {
        event.preventDefault();
        toc.open = false;
        const unit = previous.uid && root.getElementById(previous.uid);
        if (unit && target.section.contains(unit) && unit.getClientRects().length) {
          unit.scrollIntoView({block:'center', behavior:'instant'});
        } else scrollToSection(target.section.id);
        saved = null;
        row.remove();
      };
      row.append(link); list.prepend(row);
    }
    toc.addEventListener('toggle', () => {
      if (!toc.open) return;
      const active = current();
      for (const entry of entries) {
        if (entry === active) entry.link.setAttribute('aria-current', 'location');
        else entry.link.removeAttribute('aria-current');
      }
      const top = active?.link.getBoundingClientRect().top;
      list.scrollTop = !active || active === saved ? 0 :
        list.scrollTop + top - list.getBoundingClientRect().top - list.clientHeight / 3;
    });
    let timer, dirty = false;
    function remember() {
      clearTimeout(timer);
      if (!dirty || toc.open || host.classList.contains('lb-open')) return;
      dirty = false;
      const rect = host.getBoundingClientRect();
      if (rect.top > -120 || rect.bottom < innerHeight * .32) return;
      const entry = current();
      if (!entry) return;
      // The first sample may land in a heading or a paragraph margin.
      let uid;
      for (const fraction of [.32, .4, .5]) {
        const hit = root.elementFromPoint(rect.left + rect.width / 2, Math.max(120, innerHeight * fraction));
        const unit = hit?.closest('.u');
        if (unit && entry.section.contains(unit)) { uid = unit.dataset.u; break; }
      }
      const item = {path, section: entry.section.id, uid};
      try { localStorage.setItem(key, JSON.stringify([item, ...places().filter(o => o.path !== path)].slice(0, 30))); }
      catch { /* Private browsing and storage limits must not block reading. */ }
    }
    addEventListener('scroll', () => {
      dirty = true; clearTimeout(timer); timer = setTimeout(remember, 450);
    }, {passive:true});
    addEventListener('pagehide', remember);
    document.addEventListener('visibilitychange', () => { if (document.hidden) remember(); });
  }
  function setupCitationsAndBibliography() {
    const zh = host.dataset.ui === 'zh';
    const bibDetails = root.querySelector('.bib');
    const entries = [...root.querySelectorAll('.bib .ltx_bibitem[id]')];
    if (!bibDetails || !entries.length) return;

    const bibById = new Map(entries.map(e => [e.id, e]));
    bibDetails.id = 'reader-references';
    bibDetails.open = false;

    const sum = bibDetails.querySelector('summary');
    if (sum) {
      const ttl = document.createElement('h2');
      ttl.className = 'bib-title';
      ttl.textContent = zh ? '参考文献' : 'References';
      const total = document.createElement('span');
      total.className = 'bib-total';
      total.textContent = ` (${entries.length})`;
      if (host.dataset.bibNumber) {
        const number = document.createElement('span');
        number.className = 'num';
        number.textContent = host.dataset.bibNumber;
        ttl.prepend(number);
      }
      ttl.append(total);
      sum.replaceChildren(ttl);
    }

    const bibList = bibDetails.querySelector('.ltx_biblist');
    let bibSearch = null;
    let bibCountEl = null;
    const applyBibFilter = query => {
      const q = (query || '').trim().toLowerCase();
      let shown = 0;
      for (const row of entries) {
        const hit = !q || row.textContent.toLowerCase().includes(q);
        row.hidden = !hit;
        if (hit) shown++;
      }
      if (bibCountEl) {
        bibCountEl.textContent = q
          ? (zh ? `${shown} / ${entries.length} 条` : `${shown} of ${entries.length}`)
          : (zh ? `共 ${entries.length} 条` : `${entries.length} entries`);
      }
    };
    if (bibList) {
      const toolbar = document.createElement('div');
      toolbar.className = 'bib-toolbar';
      bibSearch = document.createElement('input');
      bibSearch.type = 'search';
      bibSearch.className = 'bib-search';
      bibSearch.placeholder = zh ? '筛选作者、标题、年份或 arXiv…' : 'Filter author, title, year or arXiv…';
      bibSearch.setAttribute('aria-label', bibSearch.placeholder);
      bibCountEl = document.createElement('span');
      bibCountEl.className = 'bib-count';
      toolbar.append(bibSearch, bibCountEl);
      bibList.before(toolbar);
      applyBibFilter('');
      bibSearch.addEventListener('input', () => applyBibFilter(bibSearch.value));
    }

    const citeBackrefs = new Map();
    const lastCiteTrigger = new Map();
    for (const btn of root.querySelectorAll('#doc button[data-citation]')) {
      if (btn.closest('.bib')) continue;
      for (const id of (btn.dataset.citation || '').split(',').filter(Boolean)) {
        let list = citeBackrefs.get(id);
        if (!list) {
          list = [];
          citeBackrefs.set(id, list);
        }
        list.push(btn);
      }
    }

    const behavior = () => matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth';
    const pulseClass = (el, cls, ms) => {
      if (!el) return;
      el.classList.remove(cls);
      void el.offsetWidth;
      el.classList.add(cls);
      setTimeout(() => el.classList.remove(cls), ms);
    };

    for (const entry of entries) {
      if (!citeBackrefs.has(entry.id)) continue;
      const back = document.createElement('button');
      back.type = 'button';
      back.className = 'bib-back';
      back.textContent = '↑';
      back.setAttribute('aria-label', zh ? '返回正文引用处' : 'Back to citation');
      back.title = zh ? '返回正文引用处' : 'Back to citation';
      back.addEventListener('click', () => {
        let target = lastCiteTrigger.get(entry.id);
        if (!target || !target.isConnected) {
          target = [...root.querySelectorAll('#doc button[data-citation]')].find(
            b => !b.closest('.bib') && (b.dataset.citation || '').split(',').includes(entry.id)
          ) || citeBackrefs.get(entry.id)?.[0];
        }
        if (!target) return;
        const hitEl = target.getClientRects().length ? target : (target.closest('.u') || target);
        hitEl.scrollIntoView({block: 'center', behavior: behavior()});
        pulseClass(hitEl, 'cite-return-hit', 1600);
      });
      entry.append(back);
    }

    // Floating academic citation popover
    const shell = root.querySelector('.reader-shell');
    if (!shell) return;
    const popover = document.createElement('div');
    popover.className = 'cite-popover';
    popover.setAttribute('role', 'dialog');
    popover.setAttribute('aria-modal', 'false');
    popover.hidden = true;
    shell.append(popover);

    let activeTrigger = null;
    let pinned = false;
    let openTimer = 0;
    let closeTimer = 0;

    const clearTimers = () => {
      clearTimeout(openTimer);
      clearTimeout(closeTimer);
    };
    const closePopover = (restoreFocus = false) => {
      clearTimers();
      if (popover.hidden) return;
      const prev = activeTrigger;
      popover.hidden = true;
      popover.replaceChildren();
      activeTrigger = null;
      pinned = false;
      if (restoreFocus && prev?.isConnected) prev.focus({preventScroll: true});
    };
    const positionPopover = trigger => {
      if (!trigger?.isConnected) return;
      const tr = trigger.getBoundingClientRect();
      const pw = popover.offsetWidth || 360;
      const ph = popover.offsetHeight || 120;
      const margin = 12;
      const left = Math.max(margin, Math.min(tr.left + tr.width / 2 - pw / 2, innerWidth - pw - margin));
      const aboveTop = tr.top - ph - 8;
      const belowTop = tr.bottom + 8;
      const top = aboveTop >= margin
        ? aboveTop
        : Math.max(margin, Math.min(belowTop, innerHeight - ph - margin));
      popover.style.left = `${Math.round(left)}px`;
      popover.style.top = `${Math.round(top)}px`;
    };
    const cloneEntryBody = entry => {
      const srcBody = entry.querySelector('.bib-body');
      const bodySpan = document.createElement('span');
      bodySpan.className = 'cite-popover-text';
      if (srcBody) {
        for (const ch of srcBody.childNodes) bodySpan.append(ch.cloneNode(true));
        return bodySpan;
      }
      for (const ch of entry.childNodes) {
        if (ch.nodeType === 1 && (ch.classList.contains('ltx_tag_bibitem') || ch.classList.contains('bib-back'))) continue;
        bodySpan.append(ch.cloneNode(true));
      }
      return bodySpan;
    };
    const entryPlainText = entry => {
      const clone = entry.cloneNode(true);
      clone.querySelector('.bib-back')?.remove();
      return clone.textContent.replace(/\s+/g, ' ').trim();
    };
    const showPopover = (trigger, pin) => {
      const ids = (trigger.dataset.citation || '').split(',').filter(id => bibById.has(id));
      if (!ids.length) return;
      activeTrigger = trigger;
      pinned = Boolean(pin);

      const header = document.createElement('div');
      header.className = 'cite-popover-head';
      const label = document.createElement('span');
      label.className = 'cite-popover-label';
      label.textContent = zh
        ? `参考文献 [${trigger.dataset.citeNums || trigger.textContent}]`
        : `Reference [${trigger.dataset.citeNums || trigger.textContent}]`;
      const closeBtn = document.createElement('button');
      closeBtn.type = 'button';
      closeBtn.className = 'cite-popover-close';
      closeBtn.textContent = '×';
      closeBtn.setAttribute('aria-label', zh ? '关闭引用浮窗' : 'Close citation');
      closeBtn.addEventListener('click', () => closePopover(true));
      header.append(label, closeBtn);

      const list = document.createElement('div');
      list.className = 'cite-popover-list';
      for (const id of ids) {
        const entry = bibById.get(id);
        const row = document.createElement('div');
        row.className = 'cite-popover-entry';
        const tag = entry.querySelector('.ltx_tag_bibitem');
        if (tag) {
          const numEl = document.createElement('span');
          numEl.className = 'cite-popover-num';
          numEl.textContent = tag.textContent.trim();
          row.append(numEl);
        }
        row.append(cloneEntryBody(entry));
        list.append(row);
      }

      const actions = document.createElement('div');
      actions.className = 'cite-popover-actions';
      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'cite-popover-btn';
      copyBtn.textContent = zh ? '复制' : 'Copy';
      copyBtn.addEventListener('click', async () => {
        const text = ids.map(id => entryPlainText(bibById.get(id))).join('\n');
        try {
          await navigator.clipboard.writeText(text);
          copyBtn.textContent = zh ? '已复制' : 'Copied';
          setTimeout(() => { if (copyBtn.isConnected) copyBtn.textContent = zh ? '复制' : 'Copy'; }, 1500);
        } catch {
          copyBtn.textContent = zh ? '复制失败' : 'Copy failed';
        }
      });

      const jumpBtn = document.createElement('button');
      jumpBtn.type = 'button';
      jumpBtn.className = 'cite-popover-btn cite-popover-jump';
      jumpBtn.textContent = zh ? '文末定位 ↓' : 'Jump to References ↓';
      jumpBtn.addEventListener('click', () => {
        const firstId = ids[0];
        const targetEntry = bibById.get(firstId);
        if (trigger) {
          for (const id of ids) lastCiteTrigger.set(id, trigger);
        }
        closePopover(false);
        bibDetails.open = true;
        if (targetEntry?.hidden && bibSearch) {
          bibSearch.value = '';
          applyBibFilter('');
        }
        requestAnimationFrame(() => {
          targetEntry?.scrollIntoView({block: 'center', behavior: behavior()});
          pulseClass(targetEntry, 'is-target', 2200);
        });
      });

      actions.append(copyBtn, jumpBtn);
      popover.replaceChildren(header, list, actions);
      popover.hidden = false;
      positionPopover(trigger);
    };

    root.addEventListener('mouseover', event => {
      const btn = event.target?.closest?.('button[data-citation]');
      if (!btn || btn.closest('.bib')) return;
      clearTimeout(closeTimer);
      if (pinned && activeTrigger !== btn) return;
      if (!popover.hidden && activeTrigger === btn) return;
      clearTimeout(openTimer);
      openTimer = setTimeout(() => showPopover(btn, false), 160);
    });
    root.addEventListener('mouseout', event => {
      const btn = event.target?.closest?.('button[data-citation]');
      if (!btn || btn.closest('.bib')) return;
      clearTimeout(openTimer);
      if (pinned) return;
      const to = event.relatedTarget;
      if (to && (btn.contains(to) || popover.contains(to))) return;
      closeTimer = setTimeout(() => closePopover(false), 180);
    });
    popover.addEventListener('mouseenter', () => clearTimeout(closeTimer));
    popover.addEventListener('mouseleave', () => {
      if (!pinned) closeTimer = setTimeout(() => closePopover(false), 180);
    });
    root.addEventListener('click', event => {
      const btn = event.target?.closest?.('button[data-citation]');
      if (!btn || btn.closest('.bib')) return;
      event.preventDefault();
      event.stopPropagation();
      if (!popover.hidden && activeTrigger === btn && pinned) {
        closePopover(false);
        return;
      }
      showPopover(btn, true);
    });
    globalThis.addEventListener('pointerdown', event => {
      if (popover.hidden) return;
      const path = event.composedPath();
      if (path.includes(popover) || path.some(n => n?.matches?.('button[data-citation]'))) return;
      closePopover(false);
    });
    globalThis.addEventListener('keydown', event => {
      if (event.key === 'Escape' && !popover.hidden) closePopover(true);
    });
    globalThis.addEventListener('resize', () => {
      if (!popover.hidden && activeTrigger) positionPopover(activeTrigger);
    });
  }
  // Native figure enlargement locks this same document, then restores it.
  new MutationObserver(() => {
    const open = host.classList.contains('lb-open');
    document.documentElement.classList.toggle('textfold-lightbox-open', open);
  }).observe(host, {attributes: true, attributeFilter: ['class']});
  (async () => {
    try {
      preloadScript('i18n.js');
      preloadScript('reader.js');
      const [shell, base, overrides, inline, data] = await Promise.all([
        get(new URL('inline.html', assets)).then(r => r.text()),
        get(new URL('reader.css', assets)).then(r => r.text()),
        get(new URL('site-overrides.css', assets)).then(r => r.text()),
        get(new URL('inline.css', assets)).then(r => r.text()),
        get(dataUrl).then(r => r.arrayBuffer()),
        script('citations.js'),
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
