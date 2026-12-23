// Opt in with AF_TEST_BROWSER=chromium (or webkit/firefox) and Playwright
// on the Node module path. Use the same built site and port as the preview.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {deflateSync} from 'node:zlib';

const engine = process.env.AF_TEST_BROWSER;
const origin = process.env.AF_TEST_ORIGIN || 'http://127.0.0.1:8765';
const article = '/abstracts/deepseek/deepseek-r1-incentivizing-reasoning-capability-in-llms-via-reinforcement-learning.html';

function makePng(width, height) {
  const crcTable = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    crcTable[i] = c;
  }
  const chunk = (type, data) => {
    const buf = Buffer.alloc(12 + data.length);
    buf.writeUInt32BE(data.length, 0);
    buf.write(type, 4, 4, 'ascii');
    data.copy(buf, 8);
    let crc = 0xffffffff;
    for (let i = 4; i < 8 + data.length; i++) crc = crcTable[(crc ^ buf[i]) & 0xff] ^ (crc >>> 8);
    buf.writeUInt32BE((crc ^ 0xffffffff) >>> 0, 8 + data.length);
    return buf;
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; ihdr[9] = 0; // 8-bit grayscale
  const raw = Buffer.alloc((1 + width) * height, 240);
  for (let y = 0; y < height; y++) raw[y * (1 + width)] = 0;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', ihdr),
    chunk('IDAT', deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}
const pngCache = new Map();
function cachedPng(width, height) {
  const w = Math.max(1, Math.round(width || 1600)), h = Math.max(1, Math.round(height || 900));
  const key = `${w}x${h}`;
  if (!pngCache.has(key)) pngCache.set(key, makePng(w, h));
  return pngCache.get(key);
}
const mockRemotePng = cachedPng(1600, 900);
const isLockedAsset = url =>
  url.hostname === 'raw.githubusercontent.com' && url.pathname.startsWith('/UNLINEARITY/AI-Frontier-Assets/');
const isReaderImageUrl = url =>
  (url.origin === origin && url.pathname.startsWith('/assets/textfold-images/')) || isLockedAsset(url);

async function localPage(t, options) {
  const playwright = createRequire(import.meta.url)('playwright');
  const browser = await playwright[engine].launch({headless: true});
  t.after(() => browser.close());
  const page = await browser.newPage(options);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  t.after(() => assert.deepEqual(errors, []));
  await page.route('**/*', route => {
    const parsed = new URL(route.request().url());
    if (parsed.origin === origin) return route.continue();
    if (isLockedAsset(parsed)) return route.fulfill({status: 200, contentType: 'image/png', body: mockRemotePng});
    return route.abort();
  });
  return page;
}

test('dragging inspects the full timeline and keeps names visible while panning', {skip: !engine}, async t => {
  const page = await localPage(t, {viewport: {width: 1280, height: 880}});
  await page.goto(origin + '/cn/');
  const plot = page.locator('#timeline-plot');
  await plot.evaluate(node => node.scrollIntoView({block: 'center', behavior: 'instant'}));
  const bounds = await plot.boundingBox();
  const state = () => plot.evaluate(node => ({
    names: [...node.querySelectorAll('[data-label-visible="true"]')].filter(e => e.style.display !== 'none').map(e => e.dataset.model),
    from: node.dataset.from, to: node.dataset.to,
    zoom: document.querySelector('#timeline-zoom').textContent
  }));
  const full = await state();
  assert.ok(full.names.length > 0);
  const start = bounds.x + bounds.width * .24, y = bounds.y + bounds.height / 2;
  await page.mouse.move(start, y);
  await page.mouse.down();
  const inspected = new Set();
  for (const fraction of [.3, .45, .6, .75]) {
    await page.mouse.move(bounds.x + bounds.width * fraction, y, {steps: 3});
    assert.deepEqual(await state(), full);
    assert.ok(await page.locator('#timeline[data-inspecting] #timeline-tooltip').isVisible());
    inspected.add(await page.locator('#timeline-tooltip-model').textContent());
  }
  assert.ok(inspected.size > 1);
  await page.mouse.up();
  assert.equal(await page.locator('#timeline[data-inspecting]').count(), 0);

  await page.locator('#timeline [data-span="365"]').click();
  await page.locator('#timeline[aria-busy="false"]:not([data-moving])').waitFor();
  const year = await state();
  assert.notEqual(year.zoom, full.zoom);
  for (const surface of [plot, page.locator('#timeline-overview-window')]) {
    const r = await surface.boundingBox(), x = r.x + r.width / 2;
    const top = surface === plot ? r.y + 46 : r.y + r.height / 2;
    await page.mouse.move(x, top);
    await page.mouse.down();
    const before = await state();
    for (const dx of [12, 27, 54]) {
      await page.mouse.move(x + (surface === plot ? dx : -dx), top, {steps: 3});
      const during = await state();
      assert.equal(during.zoom, before.zoom);
      assert.notEqual(during.from, before.from);
      assert.ok(during.names.length > 0);
    }
    await page.mouse.up();
  }
});

test('late images do not push a reader out of the current passage', {skip: !engine}, async t => {
  const page = await localPage(t, {viewport: {width: 390, height: 844}});
  let release;
  let imageDims = new Map();
  const pending = new Promise(resolve => { release = resolve; });
  await page.route(isReaderImageUrl, async route => {
    await pending;
    const parsed = new URL(route.request().url());
    if (isLockedAsset(parsed)) {
      const [w, h] = imageDims.get(parsed.href) || [1600, 900];
      return route.fulfill({status: 200, contentType: 'image/png', body: cachedPng(w, h)});
    }
    await route.continue();
  });
  await page.goto(origin + article, {waitUntil: 'domcontentloaded'});
  const passage = page.locator('#doc .u').last();
  await passage.waitFor({state: 'attached'});
  await page.evaluate(async () => {await document.fonts.ready;});
  await passage.evaluate(node => node.scrollIntoView({block: 'center', behavior: 'instant'}));
  const top = await passage.evaluate(node => node.getBoundingClientRect().top);
  const images = page.locator('#doc img');
  assert.ok(await images.count() > 0);
  assert.ok(await images.evaluateAll(nodes => nodes.every(img => !img.naturalWidth && img.width && img.height)));
  imageDims = new Map(await images.evaluateAll(nodes => nodes.map(img => [
    img.src,
    [Number(img.getAttribute('width')) || img.width, Number(img.getAttribute('height')) || img.height]
  ])));
  release();
  await images.evaluateAll(nodes => Promise.all(nodes.map(img => { img.loading = 'eager'; return img.decode(); })));
  assert.ok(Math.abs(await passage.evaluate(node => node.getBoundingClientRect().top) - top) < 1);
});

async function open(t, options, language = '') {
  const page = await localPage(t, options);
  await page.goto(origin + language + article);
  await page.locator('#zoombar button').first().waitFor();
  await page.evaluate(async () => {
    const root = document.querySelector('#fulltext').shadowRoot;
    // Explicitly request offscreen lazy images in small batches for geometry checks.
    const images = [...root.querySelectorAll('#doc img')];
    for (let i = 0; i < images.length; i += 3) {
      await Promise.all(images.slice(i, i + 3).map(image => { image.loading = 'eager'; return image.decode(); }));
    }
    await document.fonts.ready;
  });
  return page;
}

async function atLevel(page, level) {
  await page.waitForFunction(expected => {
    const root = document.querySelector('#fulltext').shadowRoot;
    const selected = root.querySelector('#zoombar [aria-pressed="true"]');
    return selected?.dataset.l === String(expected) && !root.querySelector('.fold-reserved') &&
      !root.querySelector('.zthumb').getAnimations().length;
  }, level);
  const selected = await page.locator('#zoombar button.on').boundingBox();
  const thumb = await page.locator('.zthumb').boundingBox();
  assert.ok(Math.abs(thumb.x - selected.x) <= 1 && Math.abs(thumb.width - selected.width) <= 1);
  assert.equal(await page.evaluate(() => localStorage.getItem('af-reading-level')), String(level));
}

test('scrolling and folding keep paragraph lines, math nodes and the reading position stable', {skip: !engine}, async t => {
  const page = await open(t, {viewport: {width: 1280, height: 880}}, '/cn');
  const start = await page.evaluate(async () => {
    const root = document.querySelector('#fulltext').shadowRoot;
    // This passage gained an extra line when TextFold turned words into
    // inline-blocks after 220 ms without scrolling. Unit ids shift when the
    // source is re-exported, so anchor on the paragraph that precedes the
    // first display equation instead of hard-coded ids.
    const mathUnit = root.querySelector('.u[data-u] .katex')?.closest('.u[data-u]');
    const paragraph = mathUnit?.previousElementSibling?.querySelector('.tx');
    const next = mathUnit;
    window.originalRun = paragraph.firstChild;
    window.originalMath = root.querySelector('.katex');
    next.scrollIntoView({block: 'center', behavior: 'instant'});
    await new Promise(requestAnimationFrame);
    const measure = () => [scrollY, paragraph.getBoundingClientRect().height, next.getBoundingClientRect().top];
    const before = measure();
    await new Promise(resolve => setTimeout(resolve, 400));
    return {before, after: measure()};
  });
  assert.deepEqual(start.after, start.before);
  const buttons = page.locator('#zoombar button');
  for (const level of [3, 2, 1, 0, 4]) {
    await buttons.nth(4 - level).click();
    await atLevel(page, level);
  }
  assert.ok(Math.abs(await page.evaluate(() => scrollY) - start.before[0]) <= 1);
  assert.ok(await page.evaluate(() => window.originalRun.isConnected && window.originalMath.isConnected));
  // A fast drag ends on the segment under the pointer, even if an animation
  // to an earlier segment has not finished yet.
  const first = await buttons.first().boundingBox(), last = await buttons.last().boundingBox();
  await page.mouse.move(first.x + first.width / 2, first.y + first.height / 2);
  await page.mouse.down();
  await page.mouse.move(last.x + last.width / 2, last.y + last.height / 2, {steps: 4});
  await page.mouse.up();
  await atLevel(page, 0);
  await buttons.last().focus();
  await page.keyboard.press('Home');
  await atLevel(page, 4);
  assert.ok(Math.abs(await page.evaluate(() => scrollY) - start.before[0]) <= 1);
  // Several keys can arrive before the browser paints the next frame.
  await page.evaluate(() => {
    for (const key of ['-', '-', '-', '+']) document.body.dispatchEvent(new KeyboardEvent('keydown', {key, bubbles: true}));
  });
  await atLevel(page, 2);
});

test('the loading message has space and a failed document leaves no inert control', {skip: !engine}, async t => {
  const page = await localPage(t, {viewport: {width: 390, height: 844}});
  let fail;
  const pending = new Promise(resolve => { fail = resolve; });
  await page.route(origin + '/fold/**/*.tfd', async route => {
    await pending;
    await route.fulfill({status: 503, body: ''});
  });
  await page.goto(origin + article, {waitUntil: 'domcontentloaded'});
  await page.locator('#fulltext slot').waitFor({state: 'attached'});
  const host = page.locator('#fulltext');
  assert.ok(await host.locator('.textfold-loading').isVisible());
  // Viewport units can round to a fraction below an integer in WebKit.
  assert.ok(await host.evaluate(node => node.offsetHeight >= innerHeight));
  fail();
  await host.getByRole('alert').waitFor();
  await page.locator('.reader-fold-ghost').waitFor({state: 'detached'});
  assert.ok(await page.locator('.reader-toolbar').isVisible());
});

test('neighbouring paragraphs stay apart throughout a full-to-skim transition', {skip: !engine}, async t => {
  const page = await open(t, {viewport: {width: 390, height: 844}, reducedMotion: 'no-preference'});
  const result = await page.evaluate(async () => {
    const root = document.querySelector('#fulltext').shadowRoot;
    // Anchor on a paragraph flanked by paragraphs; unit ids and figure captions
    // move whenever the source export changes.
    const isParagraph = row => row?.matches('.u[data-u]') && row.querySelector('.tx');
    const target = [...root.querySelectorAll('.u[data-u]')].find(unit => isParagraph(unit) && isParagraph(unit.previousElementSibling) && isParagraph(unit.nextElementSibling));
    const rows = [target.previousElementSibling, target, target.nextElementSibling];
    target.scrollIntoView({block: 'center', behavior: 'instant'});
    await new Promise(requestAnimationFrame);
    root.querySelector('#zoombar button[data-l="1"]').click();
    for (let i = 0; i < 8 && target.dataset.l !== '1'; i++) await new Promise(requestAnimationFrame);
    const animations = root.querySelector('#doc').getAnimations({subtree: true});
    // Sample the animations directly so the assertion is independent of frame rate.
    for (const a of animations) a.pause();
    let minGap = Infinity;
    for (const fraction of [0, .05, .15, .25, .5, .75, 1]) {
      for (const a of animations) a.currentTime = fraction * a.effect.getComputedTiming().duration;
      const boxes = rows.map(row => row.getBoundingClientRect());
      minGap = Math.min(minGap, boxes[1].top - boxes[0].bottom, boxes[2].top - boxes[1].bottom);
    }
    return {minGap, count: animations.length};
  });
  assert.ok(result.count > 0);
  assert.ok(result.minGap >= -.5, `paragraphs overlap by ${-result.minGap}px`);
});

test('narrow dark reader keeps all levels reachable and respects reduced motion', {skip: !engine}, async t => {
  const page = await open(t, {viewport: {width: 320, height: 800}, colorScheme: 'dark', reducedMotion: 'reduce', hasTouch: true});
  for (const level of [0, 1, 2, 3, 4]) {
    await page.locator('#zoombar button').nth(4 - level).tap();
    await atLevel(page, level);
    const state = await page.evaluate(() => {
      const root = document.querySelector('#fulltext').shadowRoot;
      const bar = root.querySelector('#zoombar').getBoundingClientRect();
      const slot = document.querySelector('.reader-fold-ghost').getBoundingClientRect();
      const animations = root.querySelector('#doc').getAnimations({subtree: true});
      return {
        overflow: document.documentElement.scrollWidth - innerWidth,
        aligned: Math.abs(slot.left - bar.left) <= 1 && Math.abs(slot.top - bar.top) <= 1,
        moving: animations.some(a => a.effect.getTiming().duration > 1)
      };
    });
    assert.deepEqual(state, {overflow: 0, aligned: true, moving: false});
  }
});

test('display equations stay centered and keep separate numbers across folds', {skip: !engine}, async t => {
  const page = await localPage(t, {viewport: {width: 1280, height: 880}});
  await page.goto(origin + '/cn/abstracts/deepseek/deepseek-v4.html');
  await page.locator('#zoombar button').first().waitFor();
  await page.evaluate(async () => { await document.fonts.ready; });
  const doc = page.locator('#doc');
  const tags = doc.locator('.eqn-num');
  const sequence = await tags.allTextContents();
  // Equation numbers are automatic tags on rendered display blocks (KaTeX numbers
  // aligned rows individually), so the count follows the source export: every
  // number must sit on a display block and the sequence must be gapless.
  const numberedDisplays = await page.evaluate(() =>
    document.querySelector('#fulltext').shadowRoot.querySelectorAll('#doc .katex-display .eqn-num, #doc .fold-display .eqn-num').length);
  assert.ok(sequence.length >= 20);
  assert.equal(sequence.length, numberedDisplays);
  assert.deepEqual(sequence, sequence.map((_, i) => '(' + (i + 1) + ')'));
  for (const width of [1280, 390, 320]) {
    await page.setViewportSize({width, height: 880});
    const result = await doc.evaluate(article => {
      const equations = [...article.querySelectorAll('.katex-display')];
      const gaps = equations.flatMap(eq => {
        const tag = eq.querySelector('.tag');
        if (!tag) return [];
        const end = Math.max(...[...eq.querySelectorAll('.katex-html > .base')].map(e => e.getBoundingClientRect().right));
        return tag.getBoundingClientRect().left - end;
      });
      // Every numbered display is centred at this width; multi-row environments keep their own height.
      const numbered = [...article.querySelectorAll('.eq')].filter(eq => eq.querySelector('.eqn-num') && eq.querySelector('.base'));
      const offsets = numbered.map(eq => {
        const base = eq.querySelector('.base').getBoundingClientRect();
        const box = eq.getBoundingClientRect();
        return Math.abs(base.left + base.right - box.left - box.right);
      });
      return {count: equations.length, gap: Math.min(...gaps), centred: Math.max(...offsets),
        overflow: document.documentElement.scrollWidth - innerWidth};
    });
    assert.ok(result.count >= 20);
    assert.ok(result.gap >= 8, `number sits ${result.gap}px from its equation`);
    if (width === 1280) assert.ok(result.centred < 2, `numbered displays off-centre by ${result.centred}px`);
    assert.equal(result.overflow, 0);
  }
  for (const level of [2, 4]) {
    await page.locator('#zoombar button').nth(4 - level).click();
    await atLevel(page, level);
    assert.equal(await doc.locator('.eq').first().isVisible(), level === 4);
    assert.deepEqual(await tags.allTextContents(), sequence);
  }
});

// The remote-image failure path: interception only, no live GitHub request.
test('a broken remote image keeps its reserved box, offers one retry and restores zoom', {skip: !engine}, async t => {
  const page = await localPage(t, {viewport: {width: 1280, height: 880}});
  const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAPAAAACMCAIAAADN17N/AAABkklEQVR4nO3SQQ3AIADAQJgSBCAeiTNBQtLcKeij86w9oOJ7HQA3GZoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQzNKfnCrAhQxP08VAAAAAElFTkSuQmCC', 'base64');
  const requests = new Map();
  // The first fetch of a reader image fails with 404; only an explicit retry
  // gets a second request, which is fulfilled with a valid PNG.
  await page.route(isReaderImageUrl, async route => {
    const parsed = new URL(route.request().url());
    parsed.searchParams.delete('retry');
    const url = parsed.href;
    const count = (requests.get(url) || 0) + 1;
    requests.set(url, count);
    if (count === 1) await route.fulfill({status: 404, contentType: 'text/plain', body: 'gone'});
    else await route.fulfill({status: 200, contentType: 'image/png', body: png});
  });
  await page.goto(origin + article, {waitUntil: 'domcontentloaded'});
  await page.locator('#zoombar button').first().waitFor();
  const host = page.locator('#fulltext');
  const wrap = host.locator('.fig-img-wrap').first();
  await wrap.scrollIntoViewIfNeeded();
  const fallback = wrap.locator('.fig-fallback');
  await fallback.waitFor({state: 'visible'});
  assert.ok(await wrap.locator('.fig-retry').isVisible());
  const image = wrap.locator('img');
  const url = await image.evaluate(node => node.currentSrc || node.src);
  const state = () => wrap.evaluate(node => {
    const box = node.getBoundingClientRect();
    return {y: scrollY, top: box.top, height: box.height};
  });
  const lightboxState = () => page.evaluate(() => {
    const element = document.querySelector('#fulltext');
    const box = element.shadowRoot && element.shadowRoot.querySelector('.lightbox');
    return element.classList.contains('lb-open') || document.documentElement.classList.contains('lb-open')
      || (!!box && !box.hidden);
  });
  const broken = await state();
  assert.ok(broken.height >= 40, `reserved box collapsed to ${broken.height}px`);
  // A failed image must not open the lightbox.
  // The retry overlay covers the image center. Exercise the image's own
  // delegated click guard without accidentally activating Retry instead.
  await image.dispatchEvent('click');
  await page.waitForTimeout(200);
  assert.ok(!await lightboxState());
  // No automatic retry loop, and no movement while the failure stands.
  await page.waitForTimeout(500);
  const standing = await state();
  assert.equal(requests.get(url), 1);
  assert.ok(Math.abs(standing.y - broken.y) <= 1 && Math.abs(standing.top - broken.top) <= 1);
  assert.ok(standing.height >= 40);
  // The retry button re-requests the same URL exactly once; it is fulfilled.
  await wrap.locator('.fig-retry').click();
  await fallback.waitFor({state: 'detached'});
  const restored = wrap.locator('img');
  await restored.evaluate(node => node.decode());
  assert.equal(requests.get(url), 2);
  const healed = await state();
  assert.ok(Math.abs(healed.y - broken.y) <= 1 && Math.abs(healed.top - broken.top) <= 1);
  assert.ok(healed.height >= 40);
  // Zoom is restored: the recovered image opens the lightbox again.
  await restored.click();
  await page.waitForFunction(() => {
    const element = document.querySelector('#fulltext');
    const box = element.shadowRoot && element.shadowRoot.querySelector('.lightbox');
    return element.classList.contains('lb-open') || document.documentElement.classList.contains('lb-open')
      || (!!box && !box.hidden);
  });
  await page.keyboard.press('Escape');
  await page.waitForFunction(() => {
    const element = document.querySelector('#fulltext');
    const box = element.shadowRoot && element.shadowRoot.querySelector('.lightbox');
    return !element.classList.contains('lb-open') && !document.documentElement.classList.contains('lb-open')
      && (!box || !!box.hidden);
  });
});

test('phone timeline keeps vertical scrolling, horizontal scrubbing and pinch handoff distinct',
  {skip: engine !== 'chromium'}, async t => {
    const page = await localPage(t, {viewport: {width: 390, height: 844}, hasTouch: true, isMobile: true});
    await page.goto(origin + '/cn/');
    const plot = page.locator('#timeline-plot'), overview = page.locator('#timeline-overview');
    const input = await page.context().newCDPSession(page);
    const touch = async (type, ...points) => {
      await input.send('Input.dispatchTouchEvent', {
        type: 'touch' + type, touchPoints: points.map(([x, y], id) => ({id, x, y}))
      });
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    };
    const center = async surface => {
      await surface.evaluate(node => node.scrollIntoView({block: 'center', behavior: 'instant'}));
      const box = await surface.boundingBox();
      return Math.round(box.y + box.height / 2);
    };
    const range = () => plot.evaluate(node => [node.dataset.from, node.dataset.to]);
    const full = await range();
    for (const surface of [plot, overview]) {
      const y = await center(surface), before = await page.evaluate(() => scrollY);
      await touch('Start', [145, y]);
      await touch('Move', [148, y - 42]);
      await touch('Move', [151, y - 90]);
      await touch('End');
      assert.ok(await page.evaluate(() => scrollY) > before);
      assert.deepEqual(await range(), full);
    }
    const y = await center(plot);
    await touch('Start', [94, y]);
    await touch('Move', [165, y + 3]);
    assert.ok(await page.locator('#timeline[data-inspecting] #timeline-tooltip').isVisible());
    await touch('End');
    assert.deepEqual(await range(), full);
    await plot.evaluate(node => {
      node.addEventListener('pointerdown', e => { if (!e.isPrimary) node.dataset.second = e.pointerId; });
    });
    await touch('Start', [140, y], [245, y]);
    await touch('Move', [92, y], [290, y]);
    const zoomed = await range();
    assert.notDeepEqual(zoomed, full);
    // CDP touchEnd releases every contact. Dispatch just the second finger's
    // pointerup first, then drive the remaining real contact through CDP.
    await plot.evaluate(node => node.dispatchEvent(new PointerEvent('pointerup', {
      pointerId: Number(node.dataset.second), pointerType: 'touch', bubbles: true
    })));
    const zoom = await page.locator('#timeline-zoom').textContent();
    await touch('Move', [144, y + 1]);
    await touch('End');
    assert.notDeepEqual(await range(), zoomed);
    assert.equal(await page.locator('#timeline-zoom').textContent(), zoom);
    assert.equal(await page.locator('.is-dragging').count(), 0);
    assert.equal(page.url(), origin + '/cn/');
    const oy = (await center(overview)) - 12;
    const before = await range();
    await touch('Start', [170, oy]);
    await touch('Move', [220, oy]);
    await touch('End');
    assert.notDeepEqual(await range(), before);

    // At narrow scales the two handles must leave room to move the window.
    await page.locator('#timeline [data-span="91"]').tap();
    await page.locator('#timeline[aria-busy="false"]:not([data-moving])').waitFor();
    const narrowY = (await center(overview)) - 12;
    const hit = await page.locator('#timeline-overview-window-hit').boundingBox();
    const middle = hit.x + hit.width / 2;
    const narrow = await range();
    const narrowZoom = await page.locator('#timeline-zoom').textContent();
    await touch('Start', [middle, narrowY]);
    await touch('Move', [middle - 35, narrowY + 2]);
    await touch('End');
    assert.notDeepEqual(await range(), narrow);
    assert.equal(await page.locator('#timeline-zoom').textContent(), narrowZoom);
  });

test('narrow model timeline reverses at the edge and commits the visible range on release',
  {skip: engine !== 'chromium'}, async t => {
    const page = await localPage(t, {
      viewport: {width: 320, height: 650}, hasTouch: true, isMobile: true, reducedMotion: 'reduce'
    });
    await page.goto(origin + '/models.html');
    await page.locator('#timeline [data-span="365"]').tap();
    const plot = page.locator('#timeline-plot');
    await plot.evaluate(node => node.scrollIntoView({block: 'center', behavior: 'instant'}));
    const box = await plot.boundingBox();
    const input = await page.context().newCDPSession(page);
    const drag = async (type, x) => {
      await input.send('Input.dispatchTouchEvent', {type, touchPoints: x ? [{x, y: box.y + 70}] : []});
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    };
    const last = await plot.getAttribute('data-to');
    await drag('touchStart', 190);
    await drag('touchMove', 95);
    assert.equal(await plot.getAttribute('data-to'), last);
    await drag('touchMove', 135);
    await drag('touchEnd');
    const to = await plot.getAttribute('data-to');
    assert.notEqual(to, last);
    const params = new URL(page.url()).searchParams;
    assert.equal(params.get('to').slice(0, 10), to);
    assert.equal(params.get('from').slice(0, 10), await plot.getAttribute('data-from'));
    assert.equal(await page.locator('.model-row:not([hidden])').count(),
      parseInt(await page.locator('#timeline-visible-count').textContent(), 10));
  });

test('touch figure zoom stays inside the reader and the contents menu resumes a paragraph',
  {skip: !engine}, async t => {
    const page = await open(t, {viewport:{width:390,height:844}, hasTouch:true, isMobile:true}, '/cn');
    const picture = page.locator('#doc .fig-img-wrap img').first();
    await picture.evaluate(el => el.scrollIntoView({block:'center',behavior:'instant'}));
    await picture.tap();
    const enlarged = page.locator('.lightbox .touch-stage img');
    await enlarged.waitFor();
    const rect = await enlarged.boundingBox();
    const tap = () => page.touchscreen.tap(rect.x + rect.width / 2, rect.y + rect.height / 2);
    await tap(); await tap();
    assert.ok((await enlarged.boundingBox()).width > rect.width * 2);
    await tap(); await tap();
    assert.ok(Math.abs((await enlarged.boundingBox()).width - rect.width) < 1);
    await page.locator('.lb-x').tap();
    await page.locator('.lightbox').waitFor({state:'hidden'});
    const paragraph = page.locator('#doc .u').nth(155);
    await paragraph.evaluate(el => el.scrollIntoView({block:'center',behavior:'instant'}));
    await page.waitForFunction(() => JSON.parse(localStorage.getItem('af-reading-places-v1') || '[]')[0]?.uid);
    const saved = await page.evaluate(() => JSON.parse(localStorage.getItem('af-reading-places-v1'))[0]);
    await page.goto(origin + '/cn/' + article.slice(1) + '?reopen=1');
    await page.locator('.resume-reading').waitFor({state:'attached'});
    await page.locator('.reader-toc summary').tap();
    await page.locator('.resume-reading').tap();
    const resumed = await page.locator('#doc [data-u="'+saved.uid+'"]').boundingBox();
    assert.ok(resumed.y < 844 && resumed.y + resumed.height > 0);
    // Reopening the contents list while still in the resumed section should keep it centered in view.
    await page.evaluate(() => scrollBy(0, 200));
    await page.locator('.reader-toc summary').tap();
    await page.locator('.reader-toc [aria-current=location]').waitFor();
    const tocVisible = await page.evaluate(() => {
      const list = document.querySelector('.reader-toc ol');
      const current = list.querySelector('[aria-current="location"]');
      const lr = list.getBoundingClientRect(), cr = current.getBoundingClientRect();
      return list.scrollTop > 0 && cr.top >= lr.top && cr.bottom <= lr.bottom;
    });
    assert.ok(tocVisible);
  });

test('mobile long press inspects without panning and chart scrubbing leaves filters intact',
  {skip: engine !== 'chromium'}, async t => {
    const page = await localPage(t, {viewport:{width:390,height:844}, hasTouch:true, isMobile:true});
    const input = await page.context().newCDPSession(page);
    const send = (type, x, y) => input.send('Input.dispatchTouchEvent', {
      type:'touch' + type, touchPoints:x ? [{x,y}] : []
    });
    async function center(locator) {
      await locator.evaluate(el => el.scrollIntoView({block:'center',behavior:'instant'}));
      const box = await locator.boundingBox();
      return box.y + box.height / 2;
    }
    await page.goto(origin + '/cn/');
    await page.locator('#timeline [data-span="365"]').tap();
    await page.locator('#timeline[aria-busy="false"]:not([data-moving])').waitFor();
    const plot = page.locator('#timeline-plot');
    const y = await center(plot), start = await plot.getAttribute('data-from');
    await send('Start', 160, y);
    await page.locator('#timeline[data-inspecting]').waitFor({timeout:2000});
    await send('Move', 250, y);
    await send('End');
    assert.equal(await plot.getAttribute('data-from'),start);
    await center(page.locator('#explore'));
    const cloud = page.locator('.xp-cloud');
    const cy = await center(cloud);
    const before = await page.evaluate(() => scrollY);
    await send('Start', 180, cy);
    await send('Move', 183, cy-65);
    await send('Move', 184, cy-120);
    await send('End');
    await page.waitForFunction(top => scrollY > top, before);
    const chart = page.locator('#chart');
    const top = await center(chart);
    const readout = page.locator('#point'), text = await readout.textContent();
    await send('Start', 64, top);
    await send('Move', 190, top);
    await page.locator('#chart [data-scrub]').waitFor();
    assert.notEqual(await readout.textContent(), text);
    await send('End');
    assert.equal(await page.inputValue('#year'), '');
    assert.equal(await readout.textContent(), text);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth),390);
  });

// Keep the complete gesture sequence on one CDP session. Check the real
// hit target before tapping so a zoomed image cannot obscure the control.
async function closeAfterPan(input, button) {
  const {x, y} = await button.evaluate(el => {
    const rect = el.getBoundingClientRect();
    const x = rect.left + rect.width / 2, y = rect.top + rect.height / 2;
    if (!el.contains(el.getRootNode().elementFromPoint(x, y))) throw Error('Close is obscured');
    return {x, y};
  });
  await input.send('Input.dispatchTouchEvent', {type: 'touchStart', touchPoints: [{x, y, id: 0}]});
  await input.send('Input.dispatchTouchEvent', {type: 'touchEnd', touchPoints: []});
}

test('mobile figures pinch around the midpoint and pan without hiding Close',
  {skip: engine !== 'chromium'}, async t => {
    const page = await localPage(t, {viewport:{width:390,height:844}, hasTouch:true, isMobile:true});
    const input = await page.context().newCDPSession(page);
    for (const path of [article, article.replace('/abstracts/', '/fold/')]) {
      await page.goto(origin + path);
      const fig = page.locator('#doc .fig-img-wrap img').first();
      await fig.evaluate(e => e.scrollIntoView({behavior:'instant',block:'center'}));
      await fig.evaluate(e => e.decode());
      await fig.tap();
      const image = page.locator('.lightbox .touch-stage img');
      await image.waitFor();
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const box = await image.boundingBox();
      const y = box.y + box.height / 2;
      const send = (type, ...xs) => input.send('Input.dispatchTouchEvent', {
        type:'touch' + type, touchPoints:xs.map((x,id) => ({x,y,id}))
      });
      await send('Start',145,245);
      await send('Move',95,295);
      await send('End');
      const enlarged = await image.boundingBox();
      assert.ok(Math.abs(enlarged.width / box.width - 2) < .05);
      assert.ok(Math.abs(enlarged.x + enlarged.width / 2 - 195) < 2);
      await send('Start',190);
      await send('Move',240);
      // Release at rest, not as a synthetic high-velocity fling.
      await new Promise(resolve => setTimeout(resolve, 150));
      await send('End');
      assert.ok(Math.abs((await image.boundingBox()).x - enlarged.x - 50) < 2);
      await closeAfterPan(input, page.locator('.lb-x'));
      await image.waitFor({state: 'hidden'});
    }
  });

test('touch dialog cleans up listeners across reopens, hybrid mouse toggles full size and scrub yields to clicks',
  {skip: engine !== 'chromium'}, async t => {
    // 1. Curated figure dialog: reopening removes old listeners and keeps double-tap/pan clean.
    const touchPage = await localPage(t, {viewport: {width: 390, height: 844}, hasTouch: true, isMobile: true});
    await touchPage.goto(origin + '/abstracts/agibot/go-3-preview.html');
    const previewButton = touchPage.locator('[data-preview]').first();
    const viewerImg = touchPage.locator('#viewer-image');
    const inputTouch = await touchPage.context().newCDPSession(touchPage);
    const swipe = async (fromX, toX, y) => {
      await inputTouch.send('Input.dispatchTouchEvent', {type: 'touchStart', touchPoints: [{x: fromX, y, id: 0}]});
      await inputTouch.send('Input.dispatchTouchEvent', {type: 'touchMove', touchPoints: [{x: toX, y, id: 0}]});
      await new Promise(resolve => setTimeout(resolve, 150));
      await inputTouch.send('Input.dispatchTouchEvent', {type: 'touchEnd', touchPoints: []});
    };
    for (let i = 0; i < 3; i++) {
      await previewButton.tap();
      await viewerImg.waitFor({state: 'visible'});
      await viewerImg.evaluate(el => el.decode());
      await touchPage.locator('.viewer-scroll.touch-stage').waitFor({state: 'attached'});
      const rect = await viewerImg.boundingBox();
      await touchPage.touchscreen.tap(rect.x + rect.width / 2, rect.y + rect.height / 2);
      await touchPage.touchscreen.tap(rect.x + rect.width / 2, rect.y + rect.height / 2);
      const zoomed = await viewerImg.boundingBox();
      assert.ok(zoomed.width > rect.width * 2);
      // Single-finger drag should pan smoothly; stale stacked listeners would snap scale or fight transform.
      await swipe(195, 235, Math.round(rect.y + rect.height / 2));
      assert.ok(Math.abs((await viewerImg.boundingBox()).x - zoomed.x - 40) < 2);
      await closeAfterPan(inputTouch, touchPage.locator('.viewer-close'));
      await touchPage.locator('.image-viewer').waitFor({state: 'hidden'});
      await touchPage.locator('.viewer-scroll.touch-stage').waitFor({state: 'detached'});
      assert.equal(await viewerImg.evaluate(el => el.style.transform), '');
    }

    // 2. Hybrid touch+mouse laptop: clicking a figure in the TextFold lightbox enlarges to .lb-full.
    const hybrid = await localPage(t, {viewport: {width: 1280, height: 880}, hasTouch: true, isMobile: false});
    await hybrid.goto(origin + article);
    const fig = hybrid.locator('#doc .fig-img-wrap img').first();
    await fig.evaluate(el => { el.scrollIntoView({block: 'center', behavior: 'instant'}); el.loading = 'eager'; return el.decode(); });
    await fig.click();
    const pic = hybrid.locator('.lightbox .lb-pic');
    await pic.waitFor();
    await hybrid.locator('.lightbox .touch-stage').waitFor({state: 'attached'});
    const fittedWidth = await pic.evaluate(el => el.clientWidth);
    await pic.click();
    await hybrid.locator('.lightbox.lb-full').waitFor({state: 'attached'});
    const fullState = await pic.evaluate(el => ({
      width: el.clientWidth,
      overflow: getComputedStyle(el.parentElement).overflow
    }));
    assert.ok(fullState.width > fittedWidth);
    assert.equal(fullState.overflow, 'auto');
    await pic.click();
    assert.equal(await hybrid.locator('.lightbox.lb-full').count(), 0);

    // 3. Explore chart: touch scrub must not swallow a following non-touch MouseEvent click.
    await hybrid.goto(origin + '/cn/');
    await hybrid.locator('#explore').evaluate(el => el.scrollIntoView({block: 'center', behavior: 'instant'}));
    const chart = hybrid.locator('#chart');
    await chart.waitFor();
    await chart.evaluate(el => el.scrollIntoView({block: 'center', behavior: 'instant'}));
    const box = await chart.boundingBox();
    const input = await hybrid.context().newCDPSession(hybrid);
    const send = (type, x) => input.send('Input.dispatchTouchEvent', {
      type: 'touch' + type, touchPoints: x ? [{x, y: box.y + box.height / 2, id: 0}] : []
    });
    await send('Start', box.x + 60);
    await send('Move', box.x + 190);
    await send('End');
    await hybrid.waitForTimeout(420);
    await chart.locator('button[data-p]').first().evaluate(el =>
      el.dispatchEvent(new MouseEvent('click', {bubbles: true, detail: 1})));
    assert.notEqual(await hybrid.inputValue('#year'), '');
  });

test('desktop 1440 has no hero overflow, closed TOC hides its list, and filter/prefetch stay clean',
  {skip: engine !== 'chromium'}, async t => {
    const desktop = await localPage(t, {viewport: {width: 1440, height: 880}});
    for (const path of ['/', '/cn/']) {
      await desktop.goto(origin + path);
      assert.equal(await desktop.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
    }
    // Moving across child nodes inside a report card link should not cancel hover prefetch.
    await desktop.goto(origin + '/reports.html');
    await desktop.fill('#search', 'DeepSeek');
    const card = desktop.locator('#cards .card:not([hidden])').first();
    await card.waitFor();
    const fetched = [];
    desktop.on('request', req => {
      if (req.url().includes('/abstracts/') && req.url().endsWith('.html')) fetched.push(req.url());
    });
    const box = await card.boundingBox();
    await desktop.mouse.move(box.x + 24, box.y + 20);
    await desktop.waitForTimeout(60);
    await desktop.mouse.move(box.x + box.width * .6, box.y + box.height * .7, {steps: 3});
    await desktop.waitForTimeout(150);
    assert.ok(fetched.length >= 1);

    await desktop.goto(origin + article);
    await desktop.locator('.reader-toc').waitFor();
    assert.equal(await desktop.locator('.reader-toc ol').evaluate(el => getComputedStyle(el).display), 'none');
    await desktop.locator('.reader-toc summary').click();
    assert.notEqual(await desktop.locator('.reader-toc ol').evaluate(el => getComputedStyle(el).display), 'none');
  });

test('publisher colours toggle independently of theme across languages and readers', {skip: !engine}, async t => {
  const page = await localPage(t, {viewport: {width: 320, height: 800}, colorScheme: 'dark', reducedMotion: 'reduce'});
  const palette = page.locator('button[data-palette]');
  const accent = () => page.evaluate(() => getComputedStyle(document.documentElement).getPropertyValue('--accent').trim());
  await page.goto(origin + '/cn/models.html?publisher=google');
  assert.equal(await palette.getAttribute('aria-pressed'), 'true');
  const brand = await page.locator('.brand').boundingBox();
  assert.ok(brand.x + brand.width <= (await page.locator('.actions').boundingBox()).x);
  await palette.click();
  assert.equal(await accent(), '#65dfcc');
  assert.equal(await page.locator('.edition-art i:visible').count(), 0);
  await page.click('[data-theme-choice="light"]');
  assert.equal(await accent(), '#0f766e');
  for (const path of ['/reports.html?publisher=deepseek', article, '/cn/index.html']) {
    await page.goto(origin + path);
    assert.equal(await palette.getAttribute('aria-pressed'), 'false');
    assert.equal(await accent(), '#0f766e');
  }
  await palette.click();
  await page.goto(origin + '/models.html?publisher=google');
  assert.equal(await palette.getAttribute('aria-pressed'), 'true');
  assert.ok(await page.locator('.edition-art i:visible').count() > 0);
  assert.notEqual(await accent(), '#0f766e');
});

test('home cadence supports preview, keyboard selection and reduced motion', {skip: !engine}, async t => {
  const page = await localPage(t, {viewport: {width: 375, height: 800}, reducedMotion: 'reduce'});
  for (const path of ['/', '/cn/']) {
    await page.goto(origin + path);
    const chart = page.locator('.hero .ui-plot');
    const bars = chart.locator('input');
    const heading = await page.locator('.hero-statement h1').boundingBox();
    const search = await page.locator('.quick-find').boundingBox();
    const plot = await chart.boundingBox();
    assert.ok(plot.width > search.width && plot.y <= heading.y + 8);
    assert.ok(search.y + search.height < plot.y + plot.height);
    assert.ok(heading.height < 80);
    const value = page.locator('.stat-plate output');
    const peak = await value.innerText();
    const range = page.locator('#timeline-range');
    const original = await range.innerText();
    assert.equal(await chart.locator(':checked').count(), 0);
    assert.equal(await chart.evaluate(el => el.getAnimations({subtree:true}).length), 0);
    await bars.first().hover();
    assert.equal(await value.innerText(), await bars.first().getAttribute('aria-label'));
    await page.locator('#quick-query').hover();
    assert.equal(await value.innerText(), peak);
    assert.equal(await range.innerText(), original);
    await bars.first().click();
    const firstRange = await range.innerText();
    assert.notEqual(firstRange, original);
    await page.keyboard.press('ArrowRight');
    assert.notEqual(await range.innerText(), firstRange);
    assert.equal(await value.innerText(), await bars.nth(1).getAttribute('aria-label'));
    // Blank space in the same column must not activate the underlying radio.
    await chart.click({position: {x: 6, y: plot.height - 30}});
    assert.equal(await chart.locator(':checked').count(), 0);
    assert.equal(await range.innerText(), original);
    assert.equal(await value.innerText(), peak);
    await bars.last().click();
    await page.locator('#timeline-in').click();
    assert.equal(await chart.locator(':checked').count(), 0);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
  }
});

test('full reader preserves heading levels and opens numbered references from contents', {skip: !engine}, async t => {
  const page = await localPage(t, {viewport: {width: 1280, height: 840}, reducedMotion: 'reduce'});
  await page.goto(origin + '/cn/abstracts/openai/gpt-6-3-astra-system-card.html');
  await page.locator('#doc .chunk.l6 > h6.hd').first().waitFor({state: 'attached'});
  const sizes = await page.locator('#fulltext').evaluate(host => {
    const root = host.shadowRoot;
    const size = selector => parseFloat(getComputedStyle(root.querySelector(selector)).fontSize);
    return [2, 3, 4, 5, 6].map(level => size('.chunk.l' + level + ' > h' + level + '.hd'))
      .concat(size('.u[data-l="4"]'));
  });
  assert.ok(sizes.every((size, i) => !i || size < sizes[i - 1]));
  await page.locator('.reader-toc summary').click();
  const link = page.locator('[data-fold-section="reader-references"]');
  assert.equal(await link.innerText(), '5 参考文献');
  await link.click();
  await page.locator('.bib[open] summary h2.bib-title').waitFor();
  assert.equal(await page.locator('.bib-title .num').innerText(), '5');
});

test('publisher logos stay separate from product artwork', {skip: !engine}, async t => {
  const page = await localPage(t, {viewport: {width: 1280, height: 880}});
  const brands = [['google', 'google', 'gemini'], ['xai', 'xai', 'grok'], ['qwen', 'alibaba', 'qwen']];
  await page.goto(origin + '/cn/');
  for (const [vendor, logo] of brands) {
    const tile = page.locator(`#publishers [data-publisher="${vendor}"] .tile-brand`).first();
    assert.ok((await tile.locator('img').getAttribute('src')).endsWith('/' + logo + '.svg'));
    assert.ok((await tile.evaluate(el => getComputedStyle(el, '::after').maskImage)).includes('/' + logo + '.svg'));
  }
  for (const [vendor, logo, art] of brands) {
    await page.goto(origin + '/models.html?publisher=' + vendor);
    assert.ok((await page.locator('#publisher-focus img').getAttribute('src')).endsWith('/' + logo + '.svg'));
    const mark = await page.locator('.edition-art i').first().evaluate(el => getComputedStyle(el).getPropertyValue('--mark'));
    assert.ok(mark.includes('/' + art + '.svg'));
  }
});
