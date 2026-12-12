// Apply the preference before the stylesheet paints, including on language changes.
(() => {
  let preference = 'system';
  try {
    const saved = localStorage.getItem('ai-frontier-theme');
    if (['system', 'light', 'dark'].includes(saved)) preference = saved;
  } catch { /* Storage can be unavailable in private or restricted contexts. */ }
  const dark = preference === 'dark' || (preference === 'system' && matchMedia('(prefers-color-scheme: dark)').matches);
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  document.documentElement.dataset.themePreference = preference;
  const icon = document.querySelector('link[rel="icon"][type="image/svg+xml"]');
  if (icon) {
    const syncIcon = () => {
      const theme = document.documentElement.dataset.theme;
      icon.href = new URL('favicon-' + theme + '.svg', icon.href).href;
    };
    syncIcon();
    new MutationObserver(syncIcon).observe(document.documentElement, {attributeFilter: ['data-theme']});
  }
  const themeColor = document.querySelector('meta[name="theme-color"]');
  if (themeColor) themeColor.content = dark ? '#09121e' : '#f6f8fb';
  // Reveal animations are opt-in: without this class the page is fully visible.
  document.documentElement.classList.add('has-js');
})();
