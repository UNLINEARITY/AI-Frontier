const cards = [...document.querySelectorAll('.card')];
const {normalize, tokenize, matches: matchTokens} = globalThis.frontierSearch;
for (const card of cards) card.searchTerms = normalize(card.dataset.search);
const search = document.querySelector('#search');
const vendor = document.querySelector('#vendor');
const type = document.querySelector('#type');
const sort = document.querySelector('#sort');
const grid = document.querySelector('#cards');
let firstRender = true, lastSort = '';
const params = new URLSearchParams(location.search);
if (params.get('view') === 'models') {
  const destination = new URL('models.html', location.href);
  destination.search = params.toString();
  destination.searchParams.delete('view'); destination.searchParams.delete('type');
  destination.searchParams.set('scope', 'frontier'); destination.hash = 'collection';
  location.replace(destination.href);
}
function selectValue(element, value) {
  if ([...element.options].some(option => option.value === value)) element.value = value;
}
search.value = params.get('q') || '';
for (const [element, key] of [[vendor, 'publisher'], [type, 'type'], [sort, 'sort']]) selectValue(element, params.get(key));
const reportHeading = document.querySelector('.collection-header h1');
const headingLabel = reportHeading.firstChild.textContent;
const headingCount = reportHeading.querySelector('.heading-count');
const modelCount = document.querySelector('.collection-header [data-model-entry] .heading-count');
function filter() {
  window.applyPublisherTheme(vendor.value);
  const name = vendor.value === 'microsoft' ? 'Microsoft' : vendor.value ? vendor.selectedOptions[0].textContent : '';
  reportHeading.firstChild.textContent = name ? name + ' · ' + headingLabel : headingLabel;
  modelCount.hidden = Boolean(vendor.value);
  const previousPositions = new Map();
  if (!firstRender && !reducedMotion.matches) for (const card of cards) if (!card.hidden) {
    const rect = card.getBoundingClientRect();
    if (rect.bottom > 0 && rect.top < innerHeight) previousPositions.set(card, rect);
  }
  const terms = tokenize(search.value);
  grid.toggleAttribute('data-single-publisher', Boolean(vendor.value));
  let count = 0;
  for (const card of cards) {
    const visible = (!vendor.value || card.dataset.vendor === vendor.value) &&
      matchTokens(card.searchTerms, terms) &&
      (!type.value || card.dataset.type === type.value);
    card.hidden = !visible;
    if (visible) {
      count++;
      window.frontierMotion?.observe(card, 'row');
    }
  }
  if (lastSort !== sort.value) {
    cards.sort((a, b) => {
      if (sort.value === 'title') return a.dataset.title.localeCompare(b.dataset.title);
      if (!a.dataset.date || !b.dataset.date) return Number(!a.dataset.date) - Number(!b.dataset.date);
      return sort.value === 'oldest' ? a.dataset.date.localeCompare(b.dataset.date) : b.dataset.date.localeCompare(a.dataset.date);
    });
    const fragment = document.createDocumentFragment();
    for (const card of cards) fragment.append(card);
    grid.append(fragment);
    lastSort = sort.value;
  }
  for (const [card, previous] of previousPositions) if (!card.hidden) {
    const next = card.getBoundingClientRect();
    const x = previous.left - next.left, y = previous.top - next.top;
    if ((x || y) && next.top < innerHeight && next.bottom > 0) {
      card.getAnimations().forEach(animation => animation.cancel());
      card.animate([{translate: `${x}px ${y}px`}, {translate: '0 0'}], {duration: 280, easing: 'cubic-bezier(.2,.8,.2,1)'});
    }
  }
  headingCount.textContent = vendor.value ? cards.filter(card => card.dataset.vendor === vendor.value).length : cards.length;
  const result = document.querySelector('#result-count');
  result.hidden = count === cards.length;
  result.textContent = `${count} ${result.dataset.label}`;
  document.querySelector('#empty').hidden = count !== 0;
  document.querySelector('#clear').hidden = !search.value && !vendor.value && !type.value;
  const state = new URLSearchParams();
  for (const [key, value] of [['q', search.value], ['publisher', vendor.value], ['type', type.value]]) if (value) state.set(key, value);
  if (sort.value !== 'newest') state.set('sort', sort.value);
  const suffix = state.size ? `?${state}` : '';
  history.replaceState(null, '', `${location.pathname}${suffix}${location.hash}`);
  const language = document.querySelector('.language-link');
  const target = new URL(language.href);
  target.search = state.toString();
  target.hash = location.hash;
  language.href = target.href;
  if (!firstRender && !reducedMotion.matches) result.animate([{opacity: 0.3, transform: 'translateY(4px)'}, {opacity: 1, transform: 'translateY(0)'}], {duration: 220});
  firstRender = false;
  for (const entry of document.querySelectorAll('[data-model-entry]')) {
    const destination = new URL(entry.href);
    if (vendor.value) destination.searchParams.set('publisher', vendor.value); else destination.searchParams.delete('publisher');
    entry.href = destination.href;
  }
  scrollFeedback();
}
for (const element of [search, vendor, type, sort]) element.addEventListener('input', filter);
function clear() {
  search.value = vendor.value = type.value = '';
  filter();
  search.focus({preventScroll: true});
}
for (const id of ['#clear', '#empty-clear']) document.querySelector(id).addEventListener('click', clear);
document.addEventListener('keydown', event => {
  if (event.key === '/' && !event.metaKey && !event.ctrlKey && !event.altKey && !event.isComposing &&
      !/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName) && !document.activeElement.isContentEditable) {
    event.preventDefault();
    search.focus();
  }
  if (event.key === 'Escape' && document.activeElement === search) {search.value = ''; filter(); search.blur();}
});
filter();
scrollFeedback();
