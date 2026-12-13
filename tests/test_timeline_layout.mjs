import test from 'node:test';
import assert from 'node:assert/strict';
import '../site/timeline-layout.js';
const {wrapName, scatter, labelPositions, calendarTicks} = globalThis.frontierTimelineLayout;
const day = 86400000, date = value => Date.parse(`${value}T00:00:00Z`);
const measure = value => [...value].reduce((sum, letter) => sum + (/[^\x00-\xff]/.test(letter) ? 14 : 7), 0);
function model(name, time) {
  const lines = wrapName(name, measure);
  return {name, time, lines, textWidth: Math.max(...lines.map(measure))};
}
test('full long names survive wrapping, including CJK and unbroken identifiers', () => {
  for (const name of ['Nemotron Labs 3 Competitive Coding 550B-A55B', '完整模型名称应当直接显示且没有省略号', 'ExtremelyLongUnbrokenModelIdentifierThatMustNotBeTruncated']) {
    const lines = wrapName(name, measure, 112);
    assert.equal(lines.join('').replaceAll(' ', ''), name.replaceAll(' ', ''));
    assert.ok(lines.every(line => measure(line) <= 112));
  }
});
test('same-day variants keep identical x and elapsed UTC days keep their exact ratio', () => {
  const start = date('2024-02-28'), end = date('2024-03-03');
  const items = [model('A', start), model('A variant', start), model('Leap-day model', start + day), model('March model', start + 3 * day)];
  const [a, variant, leap, march] = scatter(items, [start, end], 1200, 400).items;
  assert.equal(a.x, variant.x); assert.notEqual(a.y, variant.y);
  assert.ok(Math.abs((march.x - a.x) / (leap.x - a.x) - 3) < 1e-9);
});
test('dense scatter stays compact without changing the number or dates of visible models', () => {
  const start = date('2026-01-01'), end = start + 180 * day;
  const items = Array.from({length: 240}, (_, index) => model(`Model ${index}`, start + Math.floor(index / 5) * day));
  const result = scatter(items, [start, end], 350, 350);
  assert.equal(result.items.length, 240);
  for (let i = 0; i < result.items.length; i++) {
    const a = result.items[i];
    assert.ok(a.x >= 28 && a.x <= 322 && a.y >= 58 && a.y <= 308);
    for (const b of result.items.slice(i + 1)) assert.ok(Math.hypot(a.x-b.x,a.y-b.y) >= a.radius+b.radius-0.01);
  }
});
test('progressive labels never overlap each other or model dots', () => {
  const start = date('2026-01-01'), end = start + 180 * day;
  const items = Array.from({length: 80}, (_, i) => model(`Complete model ${i} variant`, start + i * day));
  const packed = scatter(items, [start, end], 1000, 400), names = labelPositions(packed.items, 1000, 400);
  assert.ok(names.size > 0 && names.size < items.length);
  const boxes = [...names.values()];
  for(let i=0;i<boxes.length;i++) {
    const a=boxes[i]; assert.ok(a.left>=0 && a.right<=1000 && a.top>=58 && a.bottom<=358);
    for(const b of boxes.slice(i+1)) assert.ok(a.right<=b.left||a.left>=b.right||a.bottom<=b.top||a.top>=b.bottom);
    for(const point of packed.items) assert.ok(point.x+point.radius<=a.left||point.x-point.radius>=a.right||point.y+point.radius<=a.top||point.y-point.radius>=a.bottom);
  }
});
test('zoom exposes a higher fraction of complete names without expanding plot height', () => {
  const start = date('2026-01-01'), items=Array.from({length:100},(_,i)=>model(`Model ${i}`,start+i*day));
  const wide=scatter(items,[start,start+100*day],600,400), close=scatter(items,[start,start+5*day],600,400);
  const wideFraction=labelPositions(wide.items,600,400).size/wide.items.length;
  const closeFraction=labelPositions(close.items,600,400).size/close.items.length;
  assert.ok(closeFraction>wideFraction); assert.equal(closeFraction,1);
});
test('calendar months preserve leap-year spacing and weeks start on Monday', () => {
  const months=calendarTicks([date('2024-01-01'),date('2024-05-01')],500);
  assert.equal(months.unit,'month');assert.equal(months.dates[2]-months.dates[1],29*day);
  const weeks=calendarTicks([date('2026-01-01'),date('2026-02-01')],600);
  assert.equal(weeks.unit,'week');assert.ok(weeks.dates.every(time=>new Date(time).getUTCDay()===1));
});

test('crowded release names use outer lanes with leaders clear of other labels', () => {
  const rows = Array.from({length: 40}, (_, i) => model('Model ' + i, i * day));
  for (const width of [360, 1280]) {
    const {items} = scatter(rows, [0, 39 * day], width, 320);
    const boxes = labelPositions(items, width, 320);
    assert.ok([...boxes.values()].some(box => box.leader && box.top < 100));
    for (const item of items) {
      const box = boxes.get(item.name);
      if (!box?.leader) continue;
      const line = box.leader;
      assert.equal(line.left, item.x);
      assert.ok(box.left <= item.x && item.x <= box.right);
      for (const other of boxes.values()) {
        if (other === box) continue;
        assert.ok(line.left < other.left || line.left > other.right || line.bottom < other.top || line.top > other.bottom);
      }
    }
  }
});

test('a crowded week does not shrink distant releases or mask nearby hit targets', () => {
  const rows = [model('Earlier', 0), ...Array.from({length: 48}, (_, i) => model('Launch ' + i, (900 + i % 6) * day))];
  const {items} = scatter(rows, [0, 1000 * day], 900, 320);
  assert.ok(items[0].radius > 4.5 && items[0].radius > items[1].radius);
  for (const [i, a] of items.entries()) {
    assert.ok(a.hitRadius >= a.radius);
    for (const b of items.slice(i + 1)) {
      assert.ok(Math.hypot(a.x - b.x, a.y - b.y) >= a.hitRadius + b.hitRadius - .001);
    }
  }
});

test('short views fan same-day variants evenly around the axis without moving their dates', () => {
  const rows = Array.from({length: 5}, (_, i) => model('Variant ' + i, 4 * day));
  const close = scatter(rows, [0, 8 * day], 900, 320);
  const wide = scatter(rows, [0, 1800 * day], 900, 320);
  assert.equal(close.items[2].y, close.axis);
  assert.equal(close.items[0].offset, -close.items.at(-1).offset);
  assert.ok(close.items.at(-1).offset - close.items[0].offset > 120);
  assert.ok(Math.max(...wide.items.map(p => Math.abs(p.offset))) < close.items.at(-1).offset);
  for (const point of close.items) assert.equal(point.x, 450);
});

test('a fixed-scale pan keeps existing labels in their lanes as a new model enters', () => {
  const rows = [0, 1, 4, 7, 10].map(n => model('Model ' + n, n * day));
  const width = 920, height = 340;
  const initial = scatter(rows, [day, 11 * day], width, height);
  const names = labelPositions(initial.items, width, height);
  const shifted = scatter(rows, [0, 10 * day], width, height);
  const after = labelPositions(shifted.items, width, height, names);
  assert.ok(!names.has('Model 0') && after.has('Model 0'));
  for (const item of shifted.items.slice(2, 4)) {
    const old = names.get(item.name), next = after.get(item.name);
    assert.equal(next.top, old.top);
    assert.ok(Math.abs(next.left - old.left - (width - 56) / 10) < .01);
    if (next.leader) assert.equal(next.leader.left, item.x);
  }
  const back = labelPositions(initial.items, width, height, after);
  for (const [name, box] of names) assert.ok(Math.abs(back.get(name).left - box.left) < .01);
});

test('panning through a busy interval keeps names visible and clear of neighbouring dots', () => {
  const rows = Array.from({length: 160}, (_, i) => model('Model ' + i, Math.floor(i / 3) * day));
  for (const width of [350, 1240]) {
    let names;
    for (let i = 0; i < 22; i++) {
      const {items} = scatter(rows, [i * day, (i + 30) * day], width, 350);
      names = labelPositions(items, width, 350, names);
      assert.ok(names.size > 0);
      const boxes = [...names.values()];
      for (const [index, a] of boxes.entries()) {
        assert.ok(a.left >= 10 && a.right <= width - 10);
        for (const b of boxes.slice(index + 1)) {
          assert.ok(a.right <= b.left || a.left >= b.right || a.bottom <= b.top || a.top >= b.bottom);
        }
        for (const p of items) {
          assert.ok(p.x + p.radius <= a.left || p.x - p.radius >= a.right ||
            p.y + p.radius <= a.top || p.y - p.radius >= a.bottom);
        }
      }
    }
  }
});

test('panning keeps release heights and sizes fixed as neighbours cross either edge', () => {
  const rows = Array.from({length: 180}, (_, i) => model('Release ' + i, Math.floor(i / 3) * day));
  for (const width of [350, 1240]) {
    const seen = new Map();
    for (let step = 0; step <= 48; step++) {
      const start = step * day / 4;
      const {items} = scatter(rows, [start, start + 30 * day], width, 350);
      for (const p of items) {
        assert.ok(p.time >= start && p.time <= start + 30 * day);
        const shape = [p.y, p.radius, p.hitRadius];
        if (seen.has(p.name)) assert.deepEqual(shape, seen.get(p.name));
        seen.set(p.name, shape);
        assert.ok(Math.abs(p.x - 28 - (p.time - start) * (width - 56) / (30 * day)) < 1e-8);
      }
    }
  }
});
