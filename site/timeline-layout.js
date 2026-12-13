/* UTC positions stay proportional; point offsets and labels only manage density. */
(() => {
  const day = 86400000;
  function wrapName(name, measure, maximum = 196) {
    const lines = [];
    let remaining = name.trim();
    while (remaining) {
      if (measure(remaining) <= maximum) {lines.push(remaining); break;}
      const letters = [...remaining];
      let low = 1, high = letters.length;
      while (low < high) {
        const middle = Math.ceil((low + high) / 2);
        if (measure(letters.slice(0, middle).join('')) <= maximum) low = middle;
        else high = middle - 1;
      }
      const prefix = letters.slice(0, low).join('');
      const breaks = [...prefix.matchAll(/\s+|[-/]/g)];
      const last = breaks.at(-1);
      const cut = last && last.index > 0 ? last.index + last[0].length : prefix.length;
      lines.push(remaining.slice(0, cut).trim()); remaining = remaining.slice(cut).trimStart();
    }
    return lines;
  }
  // Pack the whole filtered series once per scale. Cropping before packing
  // would change neighbours and move entire columns as the window pans.
  let packed;
  function scatter(items, range, width, height, padding = 28) {
    const scale = (width - 2 * padding) / (range[1] - range[0]);
    if (packed?.source !== items || packed.scale !== scale || packed.height !== height) {
      packed = {source: items, scale, height, ...pack(items, scale, height)};
    }
    const visible = [];
    for (const point of packed.items) {
      if (point.time < range[0] || point.time > range[1]) continue;
      visible.push({...point, x: padding + (point.time - range[0]) * scale});
    }
    return {items: visible, axis: packed.axis};
  }
  function pack(items, scale, height) {
    const axis = (height + 20) / 2, limit = Math.min(axis - 72, height - 52 - axis);
    const sorted = [...items].sort((a, b) => a.time - b.time);
    const points = sorted.map(item => ({...item, x: (item.time - sorted[0].time) * scale}));
    // Estimate the space per release in a small strip. A busy week should not
    // shrink markers years away. All variants on a date share the same radius.
    let left = 0, right = 0;
    for (const point of points) {
      while (points[left].x < point.x - 12) left++;
      while (right < points.length && points[right].x <= point.x + 12) right++;
      point.radius = Math.min(5.4, Math.sqrt(24 * 2 * limit * .65 / (right - left)) / 2 - .35);
    }
    const spread = Math.min(1, scale * day / 24);
    // If a column runs out of room, repack its neighbours too. Shrinking only
    // the last dot cannot free the space already occupied by earlier dates.
    columns: for (let start = 0; start < points.length;) {
      let end = start + 1;
      while (end < points.length && points[end].time === points[start].time) end++;
      const count = end - start;
      const first = points[start];
      const maxRadius = limit / Math.max(1, count - 1) - .45;
      const pitch = Math.min(13 + 23 * spread, 1.45 * limit / Math.max(1, count - 1));
      // Fan out same-day releases symmetrically; stagger nearby singletons.
      const near = Math.min(first.x - (points[start - 1]?.x ?? -Infinity), (points[end]?.x ?? Infinity) - first.x);
      const stagger = spread * Math.min(1, Math.max(0, (140 - near) / 80)) * 24;
      for (let i = start; i < end; i++) {
        const point = points[i];
        point.radius = Math.max(1, Math.min(point.radius, maxRadius));
        const target = count === 1 ? (Math.floor(first.time / day) % 2 ? stagger : -stagger) : (i - start - (count - 1) / 2) * pitch * spread;
        // Project the preferred position onto the nearest free vertical interval.
        for (;;) {
          const blocked = [];
          for (let j = i - 1; j >= 0 && point.x - points[j].x < 12; j--) {
            const other = points[j], dx = point.x - other.x;
            const gap = point.radius + other.radius + .8;
            if (dx >= gap) continue;
            const dy = Math.sqrt(gap * gap - dx * dx);
            blocked.push([other.offset - dy, other.offset + dy]);
          }
          blocked.sort((a, b) => a[0] - b[0]);
          let low = -limit, best = Infinity;
          for (const [from, to] of blocked) {
            if (from >= low && low <= limit) {
              const candidate = Math.max(low, Math.min(target, from, limit));
              if (Math.abs(candidate - target) < Math.abs(best - target)) best = candidate;
            }
            low = Math.max(low, to);
          }
          if (low <= limit && Math.abs(Math.max(low, target) - target) < Math.abs(best - target)) best = Math.max(low, target);
          if (Number.isFinite(best)) {point.offset = best; break;}
          if (point.radius <= 1) {
            let retry = false, restart = start;
            while (restart && point.x - points[restart - 1].x < 12) restart--;
            for (let j = restart; j < points.length && points[j].x - point.x < 12; j++) {
              if (points[j].radius <= 1) continue;
              points[j].radius = Math.max(1, points[j].radius * .82);
              retry = true;
            }
            if (retry) {start = restart; continue columns;}
            // Even minimum-size markers cannot fit an arbitrarily tall stack.
            point.offset = count > 1 ? limit * (2 * (i - start) / (count - 1) - 1) : 0;
            break;
          }
          point.radius = Math.max(1, point.radius - .4);
        }
        point.y = axis + point.offset;
      }
      start = end;
    }
    // Keep generous targets in open space without covering a neighbour's dot.
    for (let i = 0; i < points.length; i++) {
      const point = points[i];
      point.hitRadius = 9;
      for (let j = i - 1; j >= 0 && point.x - points[j].x < 18; j--) {
        const other = points[j];
        const free = Math.max(0, Math.hypot(point.x - other.x, point.y - other.y) - point.radius - other.radius);
        point.hitRadius = Math.min(point.hitRadius, point.radius + free / 2);
        other.hitRadius = Math.min(other.hitRadius, other.radius + free / 2);
      }
    }
    return {items: points, axis};
  }
  function labelPositions(items, width, height, previous) {
    const boxes = [], labels = new Map();
    const overlaps = (a, b) => a.left < b.right + 5 && a.right + 5 > b.left &&
      a.top < b.bottom + 4 && a.bottom + 4 > b.top;
    function place(item, left, top, end, offsetX = left - item.x) {
      const box = {left, top, right: left + item.textWidth, bottom: top + item.lines.length * 18};
      if (left < 10 || box.right > width - 10 || top < 58 || box.bottom > height - 42) return false;
      if (boxes.some(b => overlaps(box, b) || (b.leader && overlaps(box, b.leader)))) return false;
      if (items.some(other => other.x + other.radius + 3 > left && other.x - other.radius - 3 < box.right &&
          other.y + other.radius + 3 > top && other.y - other.radius - 3 < box.bottom)) return false;
      if (end !== undefined) {
        const leader = {left: item.x, right: item.x, top: Math.min(item.y, end), bottom: Math.max(item.y, end)};
        if (boxes.some(b => overlaps(leader, b) || (b.leader && overlaps(leader, b.leader)))) return false;
        box.leader = leader;
        box.end = end;
      }
      // Retain the original offset when a label briefly meets the frame.
      box.offsetX = offsetX; box.y = item.y;
      boxes.push(box); labels.set(item.link || item.name, box);
      return true;
    }
    // During a pan, translate existing names with their dots before finding
    // space for new arrivals. Recheck collisions as neighbours enter at the edges.
    if (previous) for (const item of items) {
      const old = previous.get(item.link || item.name);
      if (!old) continue;
      const dy = item.y - old.y;
      const left = Math.max(10, Math.min(width - item.textWidth - 10, item.x + old.offsetX));
      place(item, left, old.top + dy, old.leader ? old.end + dy : undefined, old.offsetX);
    }
    // Distribute names across time instead of preferring a publisher or a flagship tier.
    const order = [];
    function visit(start, end) {
      if (start > end) return;
      const middle = Math.floor((start + end) / 2);
      order.push(items[middle]); visit(start, middle - 1); visit(middle + 1, end);
    }
    if (items.length) {order.push(items.at(-1)); if (items.length > 1) order.push(items[0]); visit(1, items.length - 2);}
    for (const item of order) {
      if (labels.has(item.link || item.name)) continue;
      const w = item.textWidth, h = item.lines.length * 18;
      const left = Math.max(12, Math.min(width - w - 12, item.x - w / 2));
      const candidates = [];
      // Fill the outside lanes first so later labels can fit below their leaders.
      // Sparse views stay close to the axis.
      const sign = item.offset < 0 || (!item.offset && labels.size % 2 === 0) ? -1 : 1;
      const gaps = [];
      for (let gap = item.radius + 9; gap < height / 2; gap += 24) gaps.push(gap);
      if (items.length > 8) gaps.reverse();
      // Use open horizontal space next to a spread-out column before drawing leaders.
      const sides = [{left: item.x + 12, top: item.y - h / 2},
                     {left: item.x - w - 12, top: item.y - h / 2}];
      const preferSides = items.length <= 60 && Math.abs(item.offset) > 12;
      if (preferSides) candidates.push(...sides);
      for (const gap of gaps) {
        for (const direction of [sign, -sign]) {
          const top = item.y + direction * gap - (direction < 0 ? h : 0);
          if (top < 58 || top + h > height - 42) continue;
          const end = direction < 0 ? top + h + 3 : top - 3;
          candidates.push({left, top, end});
          // Off-centre anchors leave the next release a vertical route to a higher lane.
          if (w > 32) {
            candidates.push({left: item.x - 8, top, end}, {left: item.x - w + 8, top, end});
          }
        }
      }
      if (!preferSides) candidates.push(...sides);
      // A final edge-aligned lane can fit even when no regular step reaches it.
      for (const top of [58, height - 42 - h]) {
        const end = top < item.y ? top + h + 3 : top - 3;
        if (Math.abs(item.y - end) > item.radius + 4) candidates.push({left, top, end});
      }
      for (const {left, top, end} of candidates) if (place(item, left, top, end)) break;
    }
    return labels;
  }
  function calendarTicks(range, width) {
    const span = range[1] - range[0], desired = span / Math.max(2, Math.floor(width / 85));
    const choices = [['day', 1, day], ['day', 2, day * 2], ['week', 1, day * 7], ['week', 2, day * 14],
      ['month', 1, day * 30.44], ['month', 2, day * 60.88], ['month', 3, day * 91.32],
      ['month', 6, day * 182.64], ['year', 1, day * 365.25], ['year', 2, day * 730.5], ['year', 5, day * 1826.25]];
    const [unit, step] = choices.reduce((best, choice) => Math.abs(Math.log(choice[2] / desired)) < Math.abs(Math.log(best[2] / desired)) ? choice : best);
    const dates = [], start = new Date(range[0]);
    if (unit === 'month' || unit === 'year') {
      const months = unit === 'year' ? step * 12 : step;
      let month = Math.ceil((start.getUTCFullYear() * 12 + start.getUTCMonth()) / months) * months;
      for (let time; (time = Date.UTC(Math.floor(month / 12), month % 12, 1)) <= range[1]; month += months) if (time >= range[0]) dates.push(time);
    } else {
      const interval = day * step * (unit === 'week' ? 7 : 1);
      // Monday-aligned weeks; month lengths and leap years remain actual calendar time.
      const origin = unit === 'week' ? Date.UTC(1970, 0, 5) : 0;
      for (let time = origin + Math.ceil((range[0] - origin) / interval) * interval; time <= range[1]; time += interval) dates.push(time);
    }
    return {unit, step, dates};
  }
  globalThis.frontierTimelineLayout = {wrapName, scatter, labelPositions, calendarTicks};
})();
