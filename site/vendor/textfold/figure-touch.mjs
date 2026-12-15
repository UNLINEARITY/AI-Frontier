// Share touch handling between the curated figure dialog and both full-text
// readers. Keep the native image layout so captions and close controls stay put.
export function attachFigureTouch(stage, image) {
  const controller = new AbortController();
  const {signal} = controller;
  const points = new Map();
  let scale = 1, x = 0, y = 0, base, tap, lastTap, suppressUntil = 0;
  const clamp = (n, max) => Math.max(-max, Math.min(max, n));
  const isNativeFull = () => image.classList.contains('actual-size') || Boolean(stage.closest('.lightbox.lb-full'));
  function pose() {
    const [a, b = a] = points.values();
    return {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2,
      distance: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y))};
  }
  function start() {
    const rect = image.getBoundingClientRect();
    base = {...pose(), scale, tx: x, ty: y, cx: rect.left + rect.width / 2 - x, cy: rect.top + rect.height / 2 - y,
      width: rect.width / scale, height: rect.height / scale};
  }
  function apply(at, zoom) {
    scale = Math.max(1, Math.min(5, zoom));
    const ratio = scale / base.scale;
    x = clamp(at.x - base.cx - (base.x - base.cx - base.tx) * ratio, base.width * (scale - 1) / 2);
    y = clamp(at.y - base.cy - (base.y - base.cy - base.ty) * ratio, base.height * (scale - 1) / 2);
    image.style.transform = scale === 1 ? '' : 'translate3d(' + x + 'px,' + y + 'px,0) scale(' + scale + ')';
  }
  function reset() {
    points.clear();
    lastTap = tap = null;
    scale = 1; x = y = 0;
    image.style.transform = '';
  }
  stage.classList.add('touch-stage');
  stage.addEventListener('pointerdown', e => {
    if (e.pointerType !== 'touch' || points.size >= 2 || isNativeFull() || !image.complete || !image.naturalWidth) return;
    if (!points.size && e.target === stage && scale === 1) return;
    points.set(e.pointerId, {x:e.clientX, y:e.clientY});
    try { stage.setPointerCapture(e.pointerId); } catch {}
    start();
    tap = points.size === 1 ? {x:e.clientX, y:e.clientY, time:e.timeStamp} : null;
    if (!tap) lastTap = null;
  }, {signal});
  stage.addEventListener('pointermove', e => {
    if (!points.has(e.pointerId)) return;
    points.set(e.pointerId, {x:e.clientX, y:e.clientY});
    if (tap && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) < 6) return;
    lastTap = tap = null;
    const at = pose();
    apply(at, base.scale * at.distance / base.distance);
  }, {signal});
  function end(e) {
    if (!points.has(e.pointerId)) return;
    suppressUntil = performance.now() + 450;
    if (tap && e.type === 'pointerup' && e.timeStamp - tap.time < 300) {
      if (lastTap && tap.time - lastTap.time < 330 && Math.hypot(lastTap.x - tap.x, lastTap.y - tap.y) < 32) {
        apply(tap, scale > 1 ? 1 : 2.5);
        lastTap = null;
      } else lastTap = tap;
    }
    tap = null;
    points.delete(e.pointerId);
    if (stage.hasPointerCapture?.(e.pointerId)) {
      try { stage.releasePointerCapture(e.pointerId); } catch {}
    }
    if (points.size) start();
  }
  for (const type of ['pointerup','pointercancel','lostpointercapture']) stage.addEventListener(type, end, {signal});
  stage.addEventListener('click', e => {
    if (e.detail && e.pointerType !== 'mouse' && performance.now() < suppressUntil) {
      e.preventDefault(); e.stopPropagation();
    }
  }, {capture: true, signal});
  const resize = new ResizeObserver(() => {if (scale > 1) reset();});
  resize.observe(stage);
  const cleanup = () => {
    controller.abort();
    resize.disconnect();
    reset();
    stage.classList.remove('touch-stage');
  };
  cleanup.reset = reset;
  return cleanup;
}
