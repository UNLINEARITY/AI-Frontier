const viewer = document.querySelector('.image-viewer');
const viewerImage = document.querySelector('#viewer-image');
let opener, resetPicture;
const pictureTouch = navigator.maxTouchPoints > 0 &&
  import(new URL('assets/textfold/figure-touch.mjs', document.currentScript.src)).catch(() => null);
for (const button of document.querySelectorAll('[data-preview]')) button.addEventListener('click', event => {
  event.preventDefault();
  opener = button;
  viewerImage.src = button.dataset.preview;
  viewerImage.alt = button.querySelector('img').alt;
  document.querySelector('#viewer-title').textContent = button.dataset.title;
  viewerImage.classList.remove('actual-size');
  viewer.showModal();
  if (pictureTouch) pictureTouch.then(module => {
    if (module && viewer.open && !resetPicture) resetPicture = module.attachFigureTouch(viewerImage.parentElement, viewerImage);
  });
  document.body.style.overflow = 'hidden';
});
viewerImage.addEventListener('click', () => {
  resetPicture?.reset?.();
  viewerImage.classList.toggle('actual-size');
});
document.querySelector('.viewer-close').addEventListener('click', () => viewer.close());
viewer.addEventListener('click', event => {if (event.target === viewer) viewer.close();});
viewer.addEventListener('close', () => {
  resetPicture?.(); resetPicture = null;
  document.body.style.overflow = '';
  opener?.focus({preventScroll: true});
});
// Preserve the selected figure when switching languages.
const language = document.querySelector('.language-link');
language.addEventListener('click', () => {language.hash = location.hash;});

// Timeline paging: the build writes both neighbours, these handlers pick the direction.
const journeyKey = 'ai-frontier-journey';
const pager = document.querySelector('.reader-pager');
const previousLink = document.querySelector('.reader-pager-link--prev');
const nextLink = document.querySelector('.reader-pager-link--next');
let navigating = false;

function remember(direction, href) {
  try {
    sessionStorage.setItem(journeyKey, JSON.stringify({kind: `reader-${direction}`, to: new URL(href).pathname, at: Date.now()}));
  } catch { /* Storage is optional. */ }
}

function follow(direction) {
  const link = direction === 'prev' ? previousLink : nextLink;
  if (!link || navigating) return;
  navigating = true;
  remember(direction, link.href);
  location.href = link.href;
}

for (const link of document.querySelectorAll('.reader-tool--step, .reader-pager-link')) {
  link.addEventListener('click', event => {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    remember(link.rel === 'prev' ? 'prev' : 'next', link.href);
  });
}

function readerIsBusy() {
  return document.querySelector('dialog[open]') !== null || document.documentElement.classList.contains('textfold-lightbox-open');
}

function pagingShouldYield(target) {
  return target instanceof Element && Boolean(target.closest(
    '[data-textfold-inline], iframe, table, pre, .katex-display, .reader-toc, input, textarea, select, button, a, [contenteditable="true"], [data-paging-ignore]'
  ));
}

addEventListener('keydown', event => {
  if (!pager || event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
  if (readerIsBusy()) return;
  const target = event.target;
  if (pagingShouldYield(target)) return;
  event.preventDefault();
  follow(event.key === 'ArrowLeft' ? 'prev' : 'next');
});

// Touch: a horizontal drag turns the page. Vertical scrolling keeps its own gesture.
let touchStart;
addEventListener('touchstart', event => {
  touchStart = undefined;
  if (!pager || readerIsBusy() || event.touches.length !== 1 || pagingShouldYield(event.target)) return;
  const point = event.touches[0];
  touchStart = {x: point.clientX, y: point.clientY};
}, {passive: true});
addEventListener('touchend', event => {
  if (!touchStart || readerIsBusy() || event.touches.length) { touchStart = undefined; return; }
  const point = event.changedTouches[0];
  const dx = (point?.clientX ?? touchStart.x) - touchStart.x;
  const dy = (point?.clientY ?? touchStart.y) - touchStart.y;
  touchStart = undefined;
  if (Math.abs(dx) < 64 || Math.abs(dx) < Math.abs(dy) * 1.6) return;
  follow(dx < 0 ? 'next' : 'prev');
}, {passive: true});
addEventListener('touchcancel', () => {touchStart = undefined;}, {passive: true});

// Trackpad: two-finger horizontal scroll turns the page once per gesture.
let horizontal = 0;
let wheelTimer;
addEventListener('wheel', event => {
  if (!pager || event.ctrlKey || readerIsBusy() || pagingShouldYield(event.target)) return;
  if (Math.abs(event.deltaX) <= Math.abs(event.deltaY) * 1.2) {horizontal = 0; return;}
  horizontal += event.deltaX;
  clearTimeout(wheelTimer);
  wheelTimer = setTimeout(() => {horizontal = 0;}, 240);
  if (Math.abs(horizontal) > 80) {
    const direction = horizontal > 0 ? 'next' : 'prev';
    horizontal = 0;
    follow(direction);
  }
}, {passive: true});

// "Home" is always the unfiltered home page. Coming straight from it, step back so
// the reader lands where they left; from anywhere else, open the home page itself.
for (const homeLink of document.querySelectorAll('[data-reader-home]')) homeLink.addEventListener('click', event => {
  if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  try {
    const from = new URL(document.referrer), home = new URL(homeLink.href);
    const page = url => url.pathname.replace(/index\.html$/, '');
    if (from.origin === home.origin && page(from) === page(home) && !from.search && history.length > 1) {
      event.preventDefault();
      history.back();
    }
  } catch { /* No usable referrer: follow the link. */ }
});

// One bottom bar: TextFold's detail control is drawn in a fixed layer above this bar,
// so the bar leaves a slot of its width in the middle. Use the first layout that fits:
// one row, then two rows inside the same bar (control on top).
const toolbar = document.querySelector('.reader-toolbar');
if (toolbar) {
  const bar = toolbar.querySelector('.reader-toolbar-bar');
  const ghost = toolbar.querySelector('.reader-fold-ghost');
  if (ghost) {
    try {
      const saved = localStorage.getItem('af-reading-level');
      if (/^[0-4]$/.test(saved)) {
        [...ghost.children].forEach((button, i) => button.classList.toggle('on', i === 4 - Number(saved)));
      }
    } catch { /* Storage is optional. */ }
  }
  let frame = 0;
  function fitToolbar() {
    frame = 0;
    // The slot already has the control's width: a still copy holds it from the first frame.
    const style = getComputedStyle(toolbar);
    const room = toolbar.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    toolbar.dataset.mode = 'row';
    if (bar.getBoundingClientRect().width > room) toolbar.dataset.mode = 'stacked';
    // Stacked: the control rises by one row (36px) plus the row gap (2px) to sit in the top row.
    document.documentElement.style.setProperty('--reader-toolbar-lift', toolbar.dataset.mode === 'stacked' ? '38px' : '0px');
  }
  const schedule = () => {if (!frame) frame = requestAnimationFrame(fitToolbar);};
  addEventListener('resize', schedule);
  addEventListener('ai-frontier-reader-ready', () => {
    toolbar.dataset.foldReady = '';
    schedule();
  });
  addEventListener('ai-frontier-reader-error', () => {
    ghost?.remove();
    schedule();
  });
  fitToolbar();
}

// The top-level Markdown reader uses the same bundled fonts as full reports.
for (const node of document.querySelectorAll('.markdown-body .reader-math')) {
  try {
    window.katex.render(node.textContent, node, {
      displayMode: node.tagName === 'DIV', trust: false, strict: 'ignore', maxSize: 20
    });
  } catch { /* Preserve the escaped source for unsupported notation. */ }
}

// Short web reports have no TextFold chapters. Index their actual headings.
function setupMarkdownReadingPlace(toc, list, articleNode, entries) {
  if (!entries.length) return;
  const zh = document.documentElement.lang.startsWith('zh');
  const key = 'af-reading-places-v1';
  const path = location.pathname.replace(/\/cn(\/abstracts\/)/, '$1');
  const places = () => {
    try {
      const value = JSON.parse(localStorage.getItem(key));
      return Array.isArray(value) ? value.filter(item => item?.path && item.section) : [];
    } catch { return []; }
  };
  const current = () => {
    const line = Math.max(120, innerHeight * .32);
    let lo = 0, hi = entries.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (entries[mid].heading.getBoundingClientRect().top <= line) lo = mid + 1;
      else hi = mid;
    }
    return entries[lo - 1];
  };
  const previous = places().find(item => item.path === path);
  let saved = entries.find(entry => entry.heading.id === previous?.section);
  if (saved) {
    const target = saved;
    const row = document.createElement('li'), link = document.createElement('a');
    link.href = target.link.href;
    link.className = 'resume-reading';
    link.textContent = (zh ? '继续阅读 · ' : 'Resume · ') + target.link.textContent.trim();
    link.onclick = event => {
      event.preventDefault();
      toc.open = false;
      target.heading.scrollIntoView({block: 'start', behavior: 'instant'});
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
  let timer = 0, dirty = false;
  function remember() {
    clearTimeout(timer);
    if (!dirty || toc.open || readerIsBusy()) return;
    dirty = false;
    const rect = articleNode.getBoundingClientRect();
    if (rect.top > -120 || rect.bottom < innerHeight * .32) return;
    const entry = current();
    if (!entry) return;
    const item = {path, section: entry.heading.id};
    try { localStorage.setItem(key, JSON.stringify([item, ...places().filter(o => o.path !== path)].slice(0, 30))); }
    catch { /* Private browsing and storage limits must not block reading. */ }
  }
  addEventListener('scroll', () => {
    dirty = true; clearTimeout(timer); timer = setTimeout(remember, 450);
  }, {passive: true});
  addEventListener('pagehide', remember);
  document.addEventListener('visibilitychange', () => { if (document.hidden) remember(); });
}

const article = document.querySelector('.markdown-body');
const headings = article?.querySelectorAll('h2, h3, h4, h5, h6');
if (headings?.length > 1) {
  const toc = document.createElement('details');
  toc.className = 'reader-toc';
  toc.id = 'contents';
  const summary = document.createElement('summary');
  summary.textContent = document.documentElement.lang.startsWith('zh') ? '目录 ' : 'Contents ';
  const count = document.createElement('span');
  count.textContent = '(' + headings.length + ')';
  summary.append(count);
  const list = document.createElement('ol');
  const entries = [];
  headings.forEach((heading, i) => {
    heading.id ||= 'section-' + (i + 1);
    const row = document.createElement('li'), link = document.createElement('a');
    row.className = 'toc-depth-' + (Number(heading.tagName.slice(1)) - 1);
    link.href = '#' + heading.id;
    link.textContent = heading.textContent;
    row.append(link);
    list.append(row);
    entries.push({link, heading});
  });
  toc.append(summary, list);
  article.before(toc);
  if (!document.querySelector('[data-textfold-inline]')) setupMarkdownReadingPlace(toc, list, article, entries);
  if (location.hash) {
    try { document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView(); }
    catch { /* Ignore malformed hashes. */ }
  }
}

// Keep navigation in reach without moving the article when the outline opens.
const zhReader = document.documentElement.lang.startsWith('zh');
const readerText = (en, zh) => zhReader ? zh : en;
const readerOriginKey = 'ai-frontier-reader-origin';
const isReaderPath = pathname => /\/abstracts\/[^/]+\/[^/]+\.html$/.test(pathname) || /\/read\/[^/]+\/[^/]+\/?$/.test(pathname);
const homeAnchor = document.querySelector('header .brand') || document.querySelector('[data-reader-home]');
const langBase = new URL('.', homeAnchor ? homeAnchor.href : location.href);
const pathMatch = /\/abstracts\/([^/]+)\/[^/]+\.html$/.exec(location.pathname);
const vendorSlug = pathMatch ? decodeURIComponent(pathMatch[1]) : '';
const publisherModelsUrl = vendorSlug
  ? new URL(`models.html?publisher=${encodeURIComponent(vendorSlug)}`, langBase).href
  : new URL('models.html', langBase).href;

const publisherCell = document.querySelector('.reader-facts > div:first-child dd');
const publisherName = publisherCell?.textContent?.trim() || '';
if (publisherCell && vendorSlug && !publisherCell.querySelector('a')) {
  const publisherLink = document.createElement('a');
  publisherLink.className = 'reader-publisher-link';
  publisherLink.href = publisherModelsUrl;
  while (publisherCell.firstChild) publisherLink.append(publisherCell.firstChild);
  publisherCell.append(publisherLink);
}

function inferOriginPage(pathname) {
  if (/\/models\.html$/.test(pathname)) return 'models';
  if (/\/reports\.html$/.test(pathname)) return 'reports';
  if (/\/(?:index\.html)?$/.test(pathname)) return 'home';
  return '';
}

function readOriginState() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(readerOriginKey) || 'null');
    if (!saved || Date.now() - saved.at >= 86400000) return null;
    const url = new URL(saved.url);
    if (url.origin !== location.origin || isReaderPath(url.pathname)) return null;
    return {url: url.href, pathname: url.pathname, search: url.search, y: Number.isFinite(saved.y) ? saved.y : 0, page: saved.page || inferOriginPage(url.pathname)};
  } catch { return null; }
}

function resolveReturnTarget() {
  const savedOrigin = readOriginState();
  try {
    if (document.referrer) {
      const ref = new URL(document.referrer);
      if (ref.origin === location.origin && !isReaderPath(ref.pathname)) {
        if (savedOrigin && savedOrigin.pathname === ref.pathname && savedOrigin.search === ref.search) {
          return {url: savedOrigin.url, y: savedOrigin.y, canBack: history.length > 1, kind: 'back', page: savedOrigin.page};
        }
        const page = inferOriginPage(ref.pathname);
        try {
          sessionStorage.setItem(readerOriginKey, JSON.stringify({url: ref.href, y: 0, page, at: Date.now()}));
        } catch { /* Storage is optional. */ }
        return {url: ref.href, y: 0, canBack: history.length > 1, kind: 'back', page};
      }
    }
  } catch { /* Invalid referrer. */ }
  if (savedOrigin) {
    return {url: savedOrigin.url, y: savedOrigin.y, canBack: false, kind: 'back', page: savedOrigin.page};
  }
  return {url: publisherModelsUrl, y: 0, canBack: false, kind: 'publisher', page: 'models'};
}

let returning = false;
function returnFromReader(target = resolveReturnTarget()) {
  if (returning) return;
  returning = true;
  const targetUrl = new URL(target.url, location.href);
  document.documentElement.dataset.journey = 'home-return';
  try {
    sessionStorage.setItem(journeyKey, JSON.stringify({kind: 'home-return', to: targetUrl.pathname, y: target.y || 0, at: Date.now()}));
  } catch { /* Storage is optional. */ }
  if (target.canBack) history.back();
  else location.assign(targetUrl.href);
}

const outline = document.querySelector('.reader-toc');
const actions = document.createElement('div');
actions.className = 'reading-actions';
actions.dataset.pagingIgnore = '';
document.querySelector('.reader-head').after(actions);

const initialTarget = resolveReturnTarget();
const returnLink = document.createElement('a');
returnLink.className = 'reader-return';
returnLink.href = initialTarget.url;
returnLink.textContent = initialTarget.kind === 'back'
  ? readerText('↑ Back', '↑ 返回')
  : (publisherName ? `↑ ${publisherName}` : readerText('↑ Models', '↑ 厂商模型'));
const returnTooltip = initialTarget.kind === 'back'
  ? readerText('Return to previous page', '返回上一页')
  : readerText(`Open ${publisherName || 'publisher'} models (or scroll up at top)`, `前往 ${publisherName || '该厂商'} 模型页（在页面顶部继续向上滑亦可进入）`);
returnLink.title = returnTooltip;
returnLink.setAttribute('aria-label', returnTooltip);
returnLink.addEventListener('click', event => {
  if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  returnFromReader();
});
actions.append(returnLink);

if (outline) {
  actions.append(outline);
  outline.addEventListener('click', event => {
    if (event.target.closest('a')) outline.open = false;
  });
  document.addEventListener('pointerdown', event => {
    if (!outline.contains(event.target)) outline.open = false;
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && outline.open) {
      outline.open = false;
      outline.querySelector('summary').focus();
    }
  });
}

// The gesture follows the current document, even after paging across labs.
const publisherTarget = vendorSlug ? {
  url: publisherModelsUrl, y: 0, canBack: false,
} : initialTarget;
window.frontierPullReturn?.({
  destination: publisherName || readerText('Publisher', '厂商'),
  isBlocked: () => readerIsBusy() || Boolean(outline?.open),
  onTrigger: () => {
    const origin = new URL(initialTarget.url);
    const sameLab = origin.pathname === new URL(publisherModelsUrl).pathname &&
      origin.searchParams.get('publisher') === vendorSlug;
    returnFromReader(sameLab ? initialTarget : publisherTarget);
  },
});
addEventListener('pageshow', () => { returning = false; });
function readingButton(parent, label, handler) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = label;
  button.addEventListener('click', handler);
  parent.append(button);
  return button;
}
const panel = document.createElement('dialog');
panel.className = 'reading-panel';
panel.setAttribute('aria-labelledby', 'reading-panel-title');
document.body.append(panel);
function openReadingPanel(title) {
  const heading = document.createElement('h2');
  heading.id = 'reading-panel-title';
  heading.textContent = title;
  panel.replaceChildren(heading);
  readingButton(panel, readerText('Close', '关闭'), () => panel.close());
  panel.showModal();
}
panel.addEventListener('click', e => {
  if (e.target === panel) {
    const r = panel.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) panel.close();
  }
});
const sourceLink = document.querySelector('.reader-tool--source');
if (sourceLink) {
  const label = readerText('Cite report', '引用报告');
  readingButton(actions, label, () => {
    openReadingPanel(label);
    const field = document.createElement('textarea');
    field.readOnly = true;
    field.rows = 5;
    field.setAttribute('aria-label', label);
    field.value = [document.querySelector('.reader-head h1').textContent,
      document.querySelector('.reader-facts dd')?.textContent, sourceLink.href].filter(Boolean).join('\n');
    panel.append(field);
    const copy = readingButton(panel, readerText('Copy citation', '复制引用'), async () => {
      try {
        await navigator.clipboard.writeText(field.value);
        copy.textContent = readerText('Copied', '已复制');
      } catch { field.select(); copy.textContent = readerText('Select and copy', '已选中，请手动复制'); }
    });
  });
}
addEventListener('ai-frontier-reader-ready', () => {
  const root = document.querySelector('#fulltext').shadowRoot;
  const entries = [...root.querySelectorAll('.bib .ltx_bibitem')];
  if (!entries.length) return;
  const title = readerText('References', '参考文献');
  function showReferences() {
    openReadingPanel(title);
    const input = document.createElement('input');
    input.type = 'search';
    input.placeholder = readerText('Author, title or year', '搜索作者、标题或年份');
    input.setAttribute('aria-label', input.placeholder);
    const list = document.createElement('ul');
    const rows = entries.map(entry => {
      const row = document.createElement('li');
      const tag = entry.querySelector('.ltx_tag_bibitem');
      const body = entry.querySelector('.bib-body');
      if (tag) row.append(tag.cloneNode(true), ' ');
      if (body) {
        row.append(body.cloneNode(true));
      } else {
        const clone = entry.cloneNode(true);
        clone.querySelector('.bib-back')?.remove();
        row.textContent = clone.textContent.trim();
      }
      list.append(row);
      return row;
    });
    panel.append(input, list);
    input.oninput = () => {
      const term = input.value.trim().toLowerCase();
      rows.forEach(row => { row.hidden = !row.textContent.toLowerCase().includes(term); });
    };
    input.focus();
  }
  readingButton(actions, `${title} (${entries.length})`, () => showReferences());
}, {once:true});
