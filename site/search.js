/* Shared search normalization across home, models, reports, and explore. */
(() => {
  const GREEK = {
    π: 'pi', α: 'alpha', β: 'beta', γ: 'gamma', δ: 'delta',
    λ: 'lambda', μ: 'mu', σ: 'sigma', φ: 'phi', θ: 'theta', ω: 'omega',
  };
  const GREEK_RE = /[παβγδλμφθω]/g;
  const normalize = text => String(text ?? '')
    .normalize('NFKC')
    .toLocaleLowerCase()
    .replace(GREEK_RE, ch => GREEK[ch] || ch)
    .replace(/[^\p{L}\p{N}]/gu, '');
  const tokenize = query => String(query ?? '').trim().split(/\s+/).map(normalize).filter(Boolean);
  const matches = (haystackNormalized, tokens) => tokens.every(token => haystackNormalized.includes(token));
  globalThis.frontierSearch = {normalize, tokenize, matches};
})();
