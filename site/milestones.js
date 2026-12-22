/* Milestone index: kind filter. The page is complete without this file; the
   script only hides entries that do not match a kind. */
(() => {
  const root = document.querySelector('.milestone-index');
  if (!root) return;

  const buttons = Array.from(root.querySelectorAll('[data-milestone-kind]'));
  const groups = Array.from(root.querySelectorAll('.milestone-year-group'));
  const items = Array.from(root.querySelectorAll('.milestone'));
  const links = Array.from(root.querySelectorAll('.milestone-jump a'));

  function apply(kind) {
    items.forEach((item) => {
      item.hidden = !(kind === 'all' || item.dataset.kind === kind);
    });
    groups.forEach((group) => {
      group.hidden = !group.querySelector('.milestone:not([hidden])');
    });
    links.forEach((link) => {
      const target = document.querySelector(link.getAttribute('href'));
      link.hidden = Boolean(target && target.hidden);
    });
    buttons.forEach((button) => {
      button.setAttribute('aria-pressed', String(button.dataset.milestoneKind === kind));
    });
  }

  buttons.forEach((button) => {
    button.addEventListener('click', () => apply(button.dataset.milestoneKind));
  });
})();
