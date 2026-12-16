const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const systemTheme = matchMedia('(prefers-color-scheme: dark)');
let themePreference = document.documentElement.dataset.themePreference || 'system';
let themeTransition;
function updateThemeControls() {
  for (const button of document.querySelectorAll('[data-theme-choice]')) button.setAttribute('aria-pressed', String(button.dataset.themeChoice === themePreference));
  document.querySelector('meta[name="theme-color"]').content = document.documentElement.dataset.theme === 'dark' ? '#141616' : '#ffffff';
}
function applyTheme(preference, animate = true) {
  themePreference = preference;
  try {localStorage.setItem('ai-frontier-theme', preference);} catch { /* Optional persistence. */ }
  const theme = preference === 'system' ? (systemTheme.matches ? 'dark' : 'light') : preference;
  const update = () => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.dataset.themePreference = preference;
    updateThemeControls();
  };
  if (animate && !reducedMotion.matches && document.startViewTransition && document.documentElement.dataset.theme !== theme) {
    themeTransition?.skipTransition();
    themeTransition = document.startViewTransition(update);
    themeTransition.ready.catch(() => {});
    themeTransition.finished.catch(() => {});
  }
  else update();
}
for (const button of document.querySelectorAll('[data-theme-choice]')) button.addEventListener('click', () => {
  applyTheme(button.dataset.themeChoice);
});
const paletteButton = document.querySelector('button[data-palette]');
function setPalette(mono) {
  const root = document.documentElement;
  if (mono) root.dataset.palette = 'mono';
  else delete root.dataset.palette;
  if (!paletteButton) return;
  paletteButton.setAttribute('aria-pressed', String(!mono));
  paletteButton.title = root.lang.startsWith('zh')
    ? (mono ? '切换到厂商彩色' : '切换到极简单色')
    : (mono ? 'Use publisher colours' : 'Use a single accent');
}
setPalette(document.documentElement.dataset.palette === 'mono');
paletteButton?.addEventListener('click', () => {
  const mono = document.documentElement.dataset.palette !== 'mono';
  setPalette(mono);
  try {localStorage.setItem('ai-frontier-palette', mono ? 'mono' : 'colour');} catch { /* Session only. */ }
});
addEventListener('storage', event => {
  if (event.key === 'ai-frontier-palette' || event.key === null) setPalette(event.newValue === 'mono');
  if (event.key === 'ai-frontier-theme') applyTheme(['system', 'light', 'dark'].includes(event.newValue) ? event.newValue : 'system', false);
});
systemTheme.addEventListener('change', () => {if (themePreference === 'system') applyTheme('system', false);});
updateThemeControls();
let scheduled = false;
const progressBar = document.querySelector('.reading-progress');
const backTopButton = document.querySelector('#back-top');
const siteHeader = document.querySelector('header');
function scrollFeedback() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    const height = document.documentElement.scrollHeight - innerHeight;
    if (progressBar) progressBar.style.transform = `scaleX(${height > 0 ? scrollY / height : 0})`;
    if (backTopButton) backTopButton.toggleAttribute('data-visible', scrollY >= 700);
    if (siteHeader) siteHeader.classList.toggle('scrolled', scrollY > 20);
    scheduled = false;
  });
}
addEventListener('scroll', scrollFeedback, {passive: true});
if (backTopButton) {
  backTopButton.hidden = false;
  backTopButton.addEventListener('click', () => scrollTo({top: 0, behavior: reducedMotion.matches ? 'instant' : 'smooth'}));
}

scrollFeedback();

// One gesture for directories and readers. Navigation stays with the owning page.
window.frontierPullReturn = function setupPullReturn({destination, onTrigger, isBlocked}) {
  const zh = document.documentElement.lang.startsWith('zh');
  const header = document.querySelector('header');
  const root = document.createElement('div');
  root.className = 'pull-return';
  root.dataset.state = 'idle';
  root.setAttribute('aria-hidden', 'true');
  root.innerHTML = `<div class="pull-return-guide">
    <svg class="pull-return-meter" viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
      <circle cx="16" cy="16" r="14" stroke="var(--line)"/>
      <circle class="pull-return-arc" cx="16" cy="16" r="14" pathLength="1" transform="rotate(-90 16 16)"/>
      <path d="M16 10v12m-5-5 5 5 5-5" stroke-linejoin="round"/>
    </svg>
    <span class="pull-return-label"></span><b></b>
  </div>`;
  header.after(root);
  const target = root.querySelector('b');
  const label = root.querySelector('.pull-return-label');
  document.documentElement.classList.add('has-pull-return');

  const deadZone = 4, touchDistance = 120, wheelDistance = 260 - deadZone;
  const settle = 140, quiet = 175, wheelReleaseDelay = 650;
  const retreat = .72;
  let topSince, lastWheel, locked, timer, touch, distance = 0, reverse = 0;
  const atTop = () => window.scrollY <= 1;
  const blocked = () => !atTop() || document.hidden || isBlocked?.() ||
    document.querySelector('dialog[open]') || document.documentElement.classList.contains('textfold-lightbox-open');
  function localControl(event) {
    if (event.target.closest?.('input,textarea,select,[contenteditable],dialog,.reader-toolbar,.reader-toc')) return true;
    // The plot already owns horizontal drag and pinch. Let vertical pulls
    // through, except for direct manipulation of the overview handles.
    if (event.target.closest?.('.timeline-overview') && event.type === 'touchstart') return true;
    for (const node of event.composedPath()) {
      if (node === document.body) break;
      if (node instanceof Element && node.scrollHeight > node.clientHeight + 1 &&
          /auto|scroll/.test(getComputedStyle(node).overflowY)) return true;
    }
    return false;
  }

  // Smooth the surface once per frame. Restarting a transition on every
  // trackpad sample made the visible position lag behind the user's fingers.
  let frame = 0, lastFrame = 0, position = 0, goal = 0;
  function paint(now) {
    const elapsed = Math.min(64, Math.max(1, now - lastFrame));
    lastFrame = now;
    const time = goal === 0 ? 58 : 25;
    position += (goal - position) * (1 - Math.exp(-elapsed / time));
    if (reducedMotion.matches || Math.abs(goal - position) < .001) position = goal;
    // Start at zero displacement and progressively increase resistance.
    const height = 312 * position / (1 + 3 * position);
    root.style.height = height.toFixed(2) + 'px';
    root.style.setProperty('--pull-progress', position.toFixed(3));
    root.style.setProperty('--reveal', Math.min(1, height / 36).toFixed(3));
    frame = position === goal ? 0 : requestAnimationFrame(paint);
  }
  function follow(value) {
    goal = value;
    if (!frame) {
      lastFrame = performance.now();
      frame = requestAnimationFrame(paint);
    }
  }
  function draw(amount, wheel) {
    const state = root.dataset.state;
    if (state === 'idle') {
      target.textContent = typeof destination === 'function' ? destination() : destination;
    }
    // A small reversal at the detent is usually finger tremor.
    if (state === 'ready' && amount >= retreat) return;
    if (amount >= 1) {
      root.dataset.state = 'ready';
      label.textContent = zh ? '松开前往' : 'Release to open';
    } else if (state !== 'pulling') {
      root.dataset.state = 'pulling';
      label.textContent = wheel ? (zh ? '继续上滑' : 'Scroll up') : (zh ? '继续下拉' : 'Pull down');
    }
    follow(Math.min(1, amount));
  }
  function reset() {
    clearTimeout(timer);
    distance = reverse = 0;
    touch = null;
    removeEventListener('touchmove', moveTouch);
    if (root.dataset.state === 'idle') return;
    root.dataset.state = 'idle';
    follow(0);
  }
  function release() {
    if (blocked() || root.dataset.state !== 'ready') return reset();
    clearTimeout(timer);
    root.dataset.state = 'triggered';
    label.textContent = zh ? '正在前往' : 'Opening';
    timer = setTimeout(() => {
      if (blocked()) reset();
      else onTrigger();
    }, reducedMotion.matches ? 0 : 110);
  }
  function rearm() {
    reset();
    topSince = atTop() ? performance.now() : null;
    lastWheel = -Infinity;
    locked = false;
  }
  rearm();
  addEventListener('pageshow', rearm);
  addEventListener('pagehide', reset);
  addEventListener('blur', reset);
  // Collapse after the click lands so the target doesn't move under the pointer.
  addEventListener('click', () => { if (distance) reset(); }, true);
  document.addEventListener('visibilitychange', rearm);
  addEventListener('keydown', event => { if (event.key === 'Escape') reset(); });
  addEventListener('scroll', () => {
    if (!atTop()) {
      topSince = null;
      locked = true;
      reset();
    } else if (topSince === null) topSince = performance.now();
  }, {passive: true});

  // A scroll that arrived at the top must finish before a new pull can start.
  // Limit both a single wheel tick and how much a burst can contribute.
  addEventListener('wheel', event => {
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? innerHeight : 1;
    if (root.dataset.state === 'triggered' || touch) return;
    const now = performance.now(), gap = now - lastWheel;
    lastWheel = now;
    if (!atTop() || topSince === null || now - topSince < settle) {
      locked = true;
      return reset();
    }
    if (locked && gap < quiet) return;
    locked = false;
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.defaultPrevented ||
        blocked() || (!distance && localControl(event))) return reset();
    const dx = Math.abs(event.deltaX * unit), dy = event.deltaY * unit;
    if (dx > Math.abs(dy) * (distance ? 2 : .9)) {
      if (dx > 12) reset();
      else if (distance) waitForRelease();
      return;
    }
    if (!dy || (dy > 0 && !distance)) return;
    if (event.cancelable) event.preventDefault();
    if (dy > 0) {
      // Accumulate fractional deltas: ignore a tiny bounce but allow a
      // deliberate, arbitrarily slow retreat all the way back to zero.
      reverse += dy;
      if (reverse <= 4) return waitForRelease();
      distance -= Math.min(dy, reverse - 4) * 1.35;
      if (distance <= deadZone) return reset();
    } else {
      reverse = 0;
      const step = Math.min(-dy, 52, Math.max(2, gap * 1.35));
      distance = Math.min(deadZone + wheelDistance, distance + step);
    }
    if (distance > deadZone) draw((distance - deadZone) / wheelDistance, true);
    waitForRelease();
  }, {passive: false});

  function waitForRelease() {
    clearTimeout(timer);
    // WheelEvent has no finger-up signal. Keep the detent while samples
    // arrive, even at full travel. Never navigate on threshold crossing.
    if (distance <= deadZone) timer = setTimeout(reset, quiet);
    else if (root.dataset.state === 'ready') timer = setTimeout(release, wheelReleaseDelay);
  }

  addEventListener('touchstart', event => {
    if (root.dataset.state === 'triggered') return;
    reset();
    if (event.touches.length !== 1 || blocked() || topSince === null ||
        performance.now() - topSince < settle || localControl(event)) return;
    const point = event.touches[0];
    touch = {x: point.clientX, y: point.clientY};
    // Only intercept a downward gesture that began at the top. Otherwise
    // reversing an armed pull also scrolls the document away from its origin.
    addEventListener('touchmove', moveTouch, {passive: false});
  }, {passive: true});
  function track(point) {
    const dy = point.clientY - touch.y, dx = Math.abs(point.clientX - touch.x);
    if (blocked() || dy < -deadZone || (dx > deadZone && dx * 1.4 > dy)) return reset();
    if (dy <= deadZone) {
      if (root.dataset.state !== 'idle') reset();
      return;
    }
    draw((dy - deadZone) / (touchDistance - deadZone), false);
  }
  function moveTouch(event) {
    if (!touch) return;
    if (event.touches.length !== 1) return reset();
    const point = event.touches[0];
    const dy = point.clientY - touch.y;
    if (event.cancelable && (root.dataset.state !== 'idle' ||
        (dy > 0 && dy > Math.abs(point.clientX - touch.x) * 1.4))) event.preventDefault();
    track(point);
  }
  addEventListener('touchend', event => {
    if (!touch) return;
    if (event.touches.length || !event.changedTouches.length || root.dataset.state === 'idle') return reset();
    removeEventListener('touchmove', moveTouch);
    track(event.changedTouches[0]);
    touch = null;
    release();
  }, {passive: true});
  addEventListener('touchcancel', reset);
  return {reset};
};

// Low-priority hover/focus prefetch for local reading pages and their gzip TFD payloads.
(() => {
  const conn = navigator.connection;
  if (conn && (conn.saveData || /2g/.test(conn.effectiveType || ''))) return;
  const prefetched = new Set();
  let inFlight = 0;
  let timer = 0;
  let activeAnchor = null;

  function prefetchUrl(url) {
    if (!url || prefetched.has(url)) return Promise.resolve();
    prefetched.add(url);
    return fetch(url, {priority: 'low'}).catch(() => {});
  }

  function schedule(anchor) {
    if (!anchor || (anchor === activeAnchor && timer)) return;
    let url;
    try { url = new URL(anchor.href, location.href); } catch { return; }
    if (url.origin !== location.origin || !url.pathname.includes('/abstracts/') ||
        !url.pathname.endsWith('.html') || url.pathname === location.pathname) return;
    if (prefetched.size >= 12 || inFlight >= 1) return;
    clearTimeout(timer);
    activeAnchor = anchor;
    timer = setTimeout(() => {
      if (activeAnchor !== anchor || inFlight >= 1 || prefetched.size >= 12) return;
      const tfdHolder = anchor.dataset.tfd ? anchor : anchor.closest('[data-tfd]');
      let tfdUrl = '';
      if (tfdHolder?.dataset.tfd) {
        try { tfdUrl = new URL(tfdHolder.dataset.tfd, location.href).href; } catch { tfdUrl = ''; }
      }
      inFlight += 1;
      Promise.all([
        prefetchUrl(url.href),
        tfdUrl ? prefetchUrl(tfdUrl) : Promise.resolve(),
      ]).finally(() => { inFlight = Math.max(0, inFlight - 1); });
    }, 120);
  }

  function cancel(anchor) {
    if (activeAnchor === anchor) { clearTimeout(timer); activeAnchor = null; }
  }

  document.addEventListener('pointerenter', event => {
    if (event.pointerType && event.pointerType !== 'mouse') return;
    const target = event.target instanceof Element ? event.target.closest('a[href]') : null;
    if (target) schedule(target);
  }, {capture: true, passive: true});
  document.addEventListener('pointerleave', event => {
    const target = event.target instanceof Element ? event.target.closest('a[href]') : null;
    if (!target || (event.relatedTarget instanceof Node && target.contains(event.relatedTarget))) return;
    cancel(target);
  }, {capture: true, passive: true});
  document.addEventListener('focusin', event => {
    const target = event.target instanceof Element ? event.target.closest('a[href]') : null;
    if (target) schedule(target);
  }, {capture: true});
  document.addEventListener('focusout', event => {
    const target = event.target instanceof Element ? event.target.closest('a[href]') : null;
    if (target) cancel(target);
  }, {capture: true});
})();
