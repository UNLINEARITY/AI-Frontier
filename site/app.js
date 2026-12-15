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
  const {normalize, tokenize, matches: matchTokens} = globalThis.frontierSearch;
  const index = releases.map(model => ({
    model, name: normalize(model.model),
    haystack: normalize([model.model, ...model.aliases, model.vendor, model.publisher_en, model.publisher_cn].join(' '))
  }));
  function suggest() {
    results.replaceChildren();
    const value = query.value.trim(), tokens = tokenize(value), compact = normalize(value);
    results.hidden = !tokens.length;
    if (!tokens.length) return;
    const rank = row => row.name === compact ? 0 : row.name.startsWith(compact) ? 1 : 2;
    const matches = index.filter(row => matchTokens(row.haystack, tokens)).sort((a,b) =>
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

  function mountWave() {
    // Keep the original cubic paths as the resting shape and reduced-motion fallback.
    const wave = document.querySelector('.hero-curves');
    const strands = [...wave.children].map(path => {
      const original = path.getAttribute('d');
      return {path, original, points: original.match(/-?[\d.]+/g).map(Number)};
    });
    const cursor = {x: .5, y: .5, active: false};
    let frame = 0, idleTimer = 0, last = 0, phase = 0, visible = false, focused = document.hasFocus();
    let x = .5, y = .5, influence = 0, scroll = 0;
    const precise = value => value.toFixed(2);
    const canRun = () => visible && !document.hidden && focused && !reducedMotion.matches;
    function stopTimers() {
      cancelAnimationFrame(frame); frame = 0;
      clearTimeout(idleTimer); idleTimer = 0;
    }
    function animate(now) {
      frame = 0;
      const dt = Math.min(80, Math.max(1, now - last));
      last = now;
      const goal = Math.min(1, scrollY / (innerHeight * .72));
      const active = cursor.active || influence > .01 || Math.abs(goal - scroll) > .001;
      phase += dt * .00076;
      const follow = 1 - Math.exp(-dt / 105);
      x += (cursor.x - x) * follow;
      y += (cursor.y - y) * follow;
      scroll += (goal - scroll) * follow;
      influence += (Number(cursor.active) - influence) * (1 - Math.exp(-dt / (cursor.active ? 130 : 290)));
      const drift = phase + scroll * 3.2;
      const shift = 13 * Math.sin(drift - .7) + 65 * scroll + 38 * (x - .5) * influence;
      const crest = 24 * Math.sin(drift) + 72 * scroll;
      const trough = 20 * Math.sin(drift - 1.8) - 60 * scroll;
      const pull = (u, v) => influence * Math.exp(-8 * (u - x) ** 2) * 78 * Math.tanh((y - v) * 3);
      for (const {path, points} of strands) {
        const [ax, ay, bx, by, cx, cy, dx, dy, ex, ey, fx, fy] = points;
        const level = (dy - 100) / 600;
        const sway = 14 * Math.sin(drift - level * 2);
        const left = trough + pull(.18, level + .28);
        const middle = crest + sway + pull(.52, level);
        const right = trough + pull(.85, level + .04);
        // Moving both handles with the join preserves the smooth tangent of S.
        path.setAttribute('d', `M${ax} ${ay} C${bx} ${precise(by + left)} ${precise(cx + shift)} ${precise(cy + middle + sway)} ${precise(dx + shift)} ${precise(dy + middle)} S${ex} ${precise(ey + right)} ${fx} ${fy}`);
      }
      if (!canRun()) return;
      if (active) frame = requestAnimationFrame(animate);
      else idleTimer = setTimeout(() => {
        idleTimer = 0;
        if (canRun() && !frame) frame = requestAnimationFrame(animate);
      }, 48);
    }
    function wake() {
      if (!canRun()) return;
      clearTimeout(idleTimer); idleTimer = 0;
      if (!frame) frame = requestAnimationFrame(animate);
    }
    function syncWave() {
      stopTimers();
      if (canRun()) {
        last = performance.now();
        frame = requestAnimationFrame(animate);
      } else {
        cursor.active = false;
        influence = 0;
        if (reducedMotion.matches) for (const {path, original} of strands) path.setAttribute('d', original);
      }
    }
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      syncWave();
    }).observe(wave);
    wave.addEventListener('pointermove', event => {
      if (event.pointerType === 'touch' || reducedMotion.matches) return;
      const box = wave.getBoundingClientRect();
      cursor.x = (event.clientX - box.left) / box.width;
      cursor.y = (event.clientY - box.top) / box.height;
      cursor.active = true;
      wake();
    });
    const release = () => {cursor.active = false;};
    wave.addEventListener('pointerleave', release);
    wave.addEventListener('pointercancel', release);
    addEventListener('scroll', () => { if (visible) wake(); }, {passive: true});
    window.addEventListener('focus', () => {focused = true; syncWave();});
    window.addEventListener('blur', () => {focused = false; release(); syncWave();});
    addEventListener('pagehide', stopTimers);
    document.addEventListener('visibilitychange', syncWave);
    reducedMotion.addEventListener('change', syncWave);
  }
  if (document.querySelector(".hero-curves")?.getClientRects().length) mountWave();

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
