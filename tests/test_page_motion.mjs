// Opt in with AF_TEST_BROWSER=chromium (or webkit/firefox) and Playwright
// on the Node module path. Use the same built site and port as the preview.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';

const engine = process.env.AF_TEST_BROWSER;
const origin = 'http://127.0.0.1:8765';
const article = '/abstracts/deepseek/deepseek-r1-incentivizing-reasoning-capability-in-llms-via-reinforcement-learning.html';

async function localPage(t, options) {
  const playwright = createRequire(import.meta.url)('playwright');
  const browser = await playwright[engine].launch({headless: true});
  t.after(() => browser.close());
  const page = await browser.newPage(options);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  t.after(() => assert.deepEqual(errors, []));
  await page.route('**/*', route => new URL(route.request().url()).origin === origin ? route.continue() : route.abort());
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
  const pending = new Promise(resolve => { release = resolve; });
  await page.route(origin + '/assets/textfold-images/**', async route => {
    await pending;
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
  release();
  await images.evaluateAll(nodes => Promise.all(nodes.map(img => img.decode())));
  assert.ok(Math.abs(await passage.evaluate(node => node.getBoundingClientRect().top) - top) < 1);
});

async function open(t, options, language = '') {
  const page = await localPage(t, options);
  await page.goto(origin + language + article);
  await page.locator('#zoombar button').first().waitFor();
  await page.evaluate(async () => {
    const root = document.querySelector('#fulltext').shadowRoot;
    await Promise.all([...root.querySelectorAll('#doc img')].map(image => image.decode()));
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
    // inline-blocks after 220 ms without scrolling.
    const paragraph = root.querySelector('.u[data-u="u91"] .tx');
    const next = root.querySelector('.u[data-u="u92"]');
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
    const target = root.querySelector('.u[data-u="u92"]');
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
  assert.equal(sequence.length, 29);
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
      const first = article.querySelector('.eq');
      const base = first.querySelector('.base').getBoundingClientRect();
      const box = first.getBoundingClientRect();
      return {count: equations.length, gap: Math.min(...gaps), height: box.height,
        centered: Math.abs(base.left + base.right - box.left - box.right) < 2,
        overflow: document.documentElement.scrollWidth - innerWidth};
    });
    assert.equal(result.count, 20);
    assert.ok(result.gap >= 8 && result.height < 48);
    if (width === 1280) assert.ok(result.centered);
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
  await page.route(origin + '/assets/textfold-images/**', async route => {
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
  await image.click();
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
