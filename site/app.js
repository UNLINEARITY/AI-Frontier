/* The lab index is a set of direct entrances; the complete explorer lives on Models. */
(() => {
  const params = new URLSearchParams(location.search);
  if (params.get('view') === 'models' || params.has('model') || params.has('from')) {
    const destination = new URL('models.html', location.href);
    destination.search = params.toString(); destination.searchParams.delete('view');
    if (params.get('view') === 'models') destination.searchParams.set('scope', 'frontier');
    location.replace(destination);
  } else if (params.has('q') || params.has('type') || params.has('sort') || location.hash === '#collection') {
    const destination = new URL('reports.html', location.href);
    destination.search = params.toString(); location.replace(destination);
  }
  const tiles = [...document.querySelectorAll('.publisher-grid .publisher-tile')];
  const grid = document.querySelector('.publisher-grid');
  const chinese = document.documentElement.lang.startsWith('zh');
  const releases = JSON.parse(document.querySelector('#timeline-data').textContent);
  const lab = document.querySelector('#timeline-lab');
  const directory = document.querySelector('#timeline-models-link');
  const mode = document.querySelector('.lab-mode');
  let preview = false;
  mode.hidden = false;
  document.querySelector('.chart-note').hidden = false;
  mode.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    preview = button.dataset.mode === 'preview';
    for (const option of mode.querySelectorAll('button')) option.setAttribute('aria-pressed', String(option === button));
    grid.toggleAttribute('data-preview', preview);
  });

  // Shared quarterly axis, local vertical scales. The brush highlights matching quarters.
  const quarter = date => date.getUTCFullYear() * 4 + Math.floor(date.getUTCMonth() / 3);
  const dated = releases.filter(row => row.release_date).map(row => ({
    vendor: row.vendor, period: quarter(new Date(row.release_date))
  }));
  const periods = dated.map(row => row.period);
  const first = Math.min(...periods), last = Math.max(...periods);
  const columns = [];
  for (const tile of tiles) {
    const counts = new Map();
    for (const {vendor, period} of dated) {
      if (!tile.dataset.publisher || vendor === tile.dataset.publisher) counts.set(period, (counts.get(period) || 0) + 1);
    }
    if (!counts.size) continue;
    const strip = document.createElement('span');
    const value = document.createElement('span');
    value.className = 'quarter-value';
    strip.className = 'release-strip';
    strip.setAttribute('aria-hidden', 'true');
    const max = Math.max(...counts.values());
    for (let period = first; period <= last; period++) {
      const bar = document.createElement('i');
      const count = counts.get(period) || 0;
      bar.style.height = (count ? Math.max(3, 22 * count / max) : 1) + 'px';
      if (!count) bar.className = 'quiet';
      (columns[period - first] ||= []).push({bar, count, value});
      strip.append(bar);
    }
    const metrics = document.createElement('span');
    metrics.className = 'tile-metrics';
    const total = tile.querySelector('.lab-count');
    total.before(strip, metrics);
    metrics.append(total, value);
  }
  // Compare one quarter across the grid without changing the timeline filter.
  let inspected = -1;
  function inspectQuarter(index) {
    if (index === inspected) return;
    for (const {bar} of columns[inspected] || []) bar.classList.remove('inspect');
    inspected = index;
    grid.toggleAttribute('data-inspecting', index >= 0);
    if (index < 0) return;
    const period = first + index;
    const label = Math.floor(period / 4) + ' Q' + (period % 4 + 1);
    for (const {bar, value, count} of columns[index]) {
      bar.classList.add('inspect');
      const unit = chinese ? ' 个模型' : count === 1 ? ' model' : ' models';
      value.textContent = label + ' · ' + count + unit;
    }
  }
  grid.addEventListener('pointermove', event => {
    if (event.pointerType === 'touch') return;
    const strip = event.target.closest('.release-strip');
    if (!strip) return inspectQuarter(-1);
    const {left, width} = strip.getBoundingClientRect();
    if (!width) return;
    const index = Math.floor((event.clientX - left) / width * columns.length);
    inspectQuarter(Math.max(0, Math.min(columns.length - 1, index)));
  });
  grid.addEventListener('pointerleave', () => inspectQuarter(-1));
  grid.addEventListener('focusout', () => inspectQuarter(-1));
  grid.addEventListener('keydown', event => {
    if (event.key === 'Escape') return inspectQuarter(-1);
    if (!columns.length || event.altKey || event.metaKey || event.ctrlKey ||
        !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    const step = event.key === 'ArrowLeft' ? -1 : 1;
    const index = inspected < 0 ? (step < 0 ? columns.length - 1 : 0) : inspected + step;
    inspectQuarter(Math.max(0, Math.min(columns.length - 1, index)));
  });

  let range = '';
  function updateDirectory() {
    const publisher = lab.value ? 'publisher=' + encodeURIComponent(lab.value) : '';
    const params = [publisher, range].filter(Boolean).join('&');
    directory.href = 'models.html' + (params ? '?' + params : '') + '#model-list';
    directory.dataset.publisher = lab.value;
  }
  let previousRange = '';
  function highlightWindow(start, end, full) {
    range = full ? '' : new URLSearchParams({from: new Date(start).toISOString(), to: new Date(end).toISOString()}).toString();
    updateDirectory();
    const low = quarter(new Date(start)), high = quarter(new Date(end));
    if (previousRange === low + ':' + high) return;
    previousRange = low + ':' + high;
    columns.forEach((column, index) => {
      const outside = index + first < low || index + first > high;
      for (const {bar} of column) bar.classList.toggle('outside', outside);
    });
  }

  // Reuse the timeline's scope and zoom pipeline, without changing the home URL.
  window.frontierModels = {
    matches: model => !lab.value || model.vendor === lab.value,
    publisher: () => lab.value, searchText: () => '', persistWindow() {}, setWindow: highlightWindow
  };
  function selectLab() {
    updateDirectory();
    for (const tile of tiles) tile.toggleAttribute('data-selected', tile.dataset.publisher === lab.value);
    document.dispatchEvent(new CustomEvent('frontier:filters', {detail: {fit: true, publisherChanged: true}}));
  }
  lab.addEventListener('change', selectLab);
  selectLab();
  addEventListener('pageshow', () => {
    if (directory.dataset.publisher !== lab.value) selectLab();
  });

  // Exact matches first, then prefixes, aliases and publisher names.
  const form = document.querySelector('.quick-find');
  const query = form.querySelector('input');
  const results = document.querySelector('#quick-results');
  const normal = s => s.normalize('NFKC').toLowerCase().replaceAll('π', 'pi').replace(/[^\p{L}\p{N}]/gu, '');
  const index = releases.map(model => ({
    model, name: normal(model.model),
    terms: [model.model, ...model.aliases, model.publisher_en, model.publisher_cn].map(normal)
  }));
  function suggest() {
    results.replaceChildren();
    const value = query.value.trim(), term = normal(value);
    results.hidden = !term;
    if (!term) return;
    const rank = row => row.name === term ? 0 : row.name.startsWith(term) ? 1 : 2;
    const matches = index.filter(row => row.terms.some(t => t.includes(term))).sort((a,b) =>
      rank(a) - rank(b) || (b.model.release_date || '').localeCompare(a.model.release_date || ''));
    for (const {model} of matches.slice(0, 4)) {
      const link = document.createElement('a'), label = document.createElement('small');
      link.href = model.href;
      link.textContent = model.model;
      label.textContent = chinese ? model.publisher_cn : model.publisher_en;
      link.append(label);
      results.append(link);
    }
    const more = document.createElement('a');
    more.textContent = (chinese ? '搜索全部报告' : 'Search all reports') + ' →';
    more.href = 'reports.html?' + new URLSearchParams({q:value});
    more.dataset.reportEntry = '';
    results.append(more);
  }
  query.addEventListener('input', suggest);
  query.addEventListener('focus', suggest);
  query.addEventListener('click', suggest);
  form.addEventListener('focusout', event => {
    if (!form.contains(event.relatedTarget)) results.hidden = true;
  });
  form.addEventListener('keydown', event => {
    if (event.isComposing) return;
    if (event.key === 'Escape') {
      event.preventDefault(); query.focus(); results.hidden = true;
    }
    if (!['ArrowDown','ArrowUp'].includes(event.key)) return;
    if (results.hidden) suggest();
    if (results.hidden) return;
    event.preventDefault();
    const options = [query, ...results.children];
    const next = options.indexOf(document.activeElement) + (event.key === 'ArrowDown' ? 1 : -1);
    options[(next + options.length) % options.length].focus();
  });
  document.addEventListener('keydown', event => {
    if (event.key !== '/' || event.metaKey || event.ctrlKey || event.altKey || event.isComposing ||
        event.target.closest('input, textarea, select, [contenteditable]')) return;
    event.preventDefault(); query.focus();
  });

  // The lines follow the pointer at different rates and settle on exit.
  const wave = document.querySelector('.hero-curves');
  const strands = [...wave.children];
  strands.forEach((path, i) => path.style.setProperty('--weight', Math.sin(Math.PI * i / (strands.length - 1))));
  let frame = 0;
  function settle() {
    cancelAnimationFrame(frame);
    wave.style.removeProperty('--bend');
    wave.style.removeProperty('--tilt');
  }
  wave.addEventListener('pointermove', event => {
    if (event.pointerType === 'touch' || reducedMotion.matches) return;
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      const box = wave.getBoundingClientRect();
      wave.style.setProperty('--bend', ((event.clientY - box.top) / box.height - .5) * 64 + 'px');
      wave.style.setProperty('--tilt', ((event.clientX - box.left) / box.width - .5) * 10 + 'deg');
    });
  });
  wave.addEventListener('pointerleave', settle);
  wave.addEventListener('pointercancel', settle);
  reducedMotion.addEventListener('change', settle);

  addEventListener('pageshow', () => {
    for (const tile of tiles) {
      if (window.frontierEntry?.kind !== 'publishers-return') tile.removeAttribute('data-journey-focus');
    }
  });
  document.addEventListener('click', event => {
    const tile = event.target.closest('.publisher-grid .publisher-tile');
    if (!tile || event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (preview) {
      event.preventDefault();
      lab.value = tile.dataset.publisher;
      selectLab();
      lab.focus({preventScroll:true});
      document.querySelector('#timeline').scrollIntoView({behavior: reducedMotion.matches ? 'instant' : 'smooth'});
      return;
    }
    // Keep ordinary link navigation. Only the publisher mark moves between pages.
    for (const other of tiles) other.toggleAttribute('data-journey-focus', other === tile);
    window.frontierNavigation?.rememberModels(tile);
  });
})();
