/* Direct pages share a lab transition and a deliberate pull back at their top. */
(() => {
  const folder = new URL('.', location.href).pathname;
  const page = document.body.dataset.page;
  const journeyKey = 'ai-frontier-journey';
  const readerOriginKey = 'ai-frontier-reader-origin';
  const isReaderPath = pathname => /\/abstracts\/[^/]+\/[^/]+\.html$/.test(pathname) || /\/read\/[^/]+\/[^/]+\/?$/.test(pathname);
  const originKey = kind => `ai-frontier-${kind}-home:${folder}`;
  const write = (key, value) => {try {sessionStorage.setItem(key, JSON.stringify(value));} catch { /* Optional. */ }};
  const read = key => {try {return JSON.parse(sessionStorage.getItem(key));} catch {return null;}};
  const journey = (kind, url, extra = {}) => {
    document.documentElement.dataset.journey = kind;
    write(journeyKey, {kind, to: new URL(url, location.href).pathname, at: Date.now(), ...extra});
  };
  function rememberModels(link) {
    const home = new URL(location.href); home.search = ''; home.hash = 'publishers';
    const section = document.querySelector('#publishers');
    const y = Math.max(0, section.getBoundingClientRect().top + scrollY - document.querySelector('header').offsetHeight - 20);
    const publisher = link.dataset.publisher || '';
    write(originKey('models'), {url: home.href, y, publisher, at: Date.now()});
    journey('models-enter', link.href, {publisher});
  }
  window.frontierNavigation = {rememberModels};
  if (page === 'home' || page === 'models' || page === 'reports') {
    document.addEventListener('click', event => {
      const link = event.target.closest('a[href]');
      if (!link || event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      const rawHref = link.getAttribute('href');
      if (!rawHref) return;
      let destination;
      try { destination = new URL(rawHref, location.href); } catch { return; }
      if (destination.origin === location.origin && isReaderPath(destination.pathname)) {
        write(readerOriginKey, {url: location.href, y: scrollY, page, at: Date.now()});
        journey('reports-enter', destination.href);
      }
    });
  }
  if (page === 'home') {
    document.addEventListener('click', event => {
      const link = event.target.closest('[data-report-entry], [data-model-entry]');
      if (!link || event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      if (link.hasAttribute('data-model-entry')) {rememberModels(link); return;}
      write(originKey('reports'), {url: location.href, y: scrollY, at: Date.now()});
      journey('reports-enter', link.href);
    });
    return;
  }
  if (page !== 'reports' && page !== 'models') return;
  const saved = read(originKey(page));
  let home = new URL(page === 'models' ? 'index.html#publishers' : 'index.html', location.href), position = 0;
  if (saved && Date.now() - saved.at < 86400000) {
    try {
      const url = new URL(saved.url);
      if (url.origin === location.origin && new URL('.', url).pathname === folder && /\/(?:index\.html)?$/.test(url.pathname)) {home = url; position = Number.isFinite(saved.y) ? saved.y : 0;}
    } catch { /* Ordinary homepage link. */ }
  }
  const links = [...document.querySelectorAll(page === 'models' ? '[data-publisher-return]' : '[data-report-return]')];
  for (const link of links) link.href = home.href;
  let returning = false;
  function returnHome(fromPull = false) {
    if (returning) return;
    returning = true;
    const publisher = document.querySelector('#vendor').value;
    const toMatrix = page === 'models' || (fromPull && publisher);
    if (fromPull && toMatrix) home.hash = 'publishers';
    journey(toMatrix ? 'publishers-return' : 'home-return', home, {y: position, home: home.href, publisher});
    const previous = new URL(document.referrer || home.origin);
    if (document.referrer && previous.origin === home.origin && previous.pathname === home.pathname && previous.search === home.search && history.length > 1) history.back();
    else location.assign(home);
  }
  for (const link of links) link.addEventListener('click', event => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault(); returnHome();
  });
  const zhPage = document.documentElement.lang.startsWith('zh');
  window.frontierPullReturn?.({
    destination: () => {
      const vendor = document.querySelector('#vendor');
      if (vendor.value) return (zhPage ? '厂商矩阵 · ' : 'Publishers · ') + vendor.selectedOptions[0].textContent;
      return page === 'models' ? (zhPage ? '厂商矩阵' : 'Publishers') : (zhPage ? '首页' : 'Home');
    },
    onTrigger: () => returnHome(true),
  });
  addEventListener('pageshow', () => { returning = false; });
})();
