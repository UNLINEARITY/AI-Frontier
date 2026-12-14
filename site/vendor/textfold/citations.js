// Strict numeric citation bracket parser for TextFold inline tokens.
// Loaded both by inline.js in the browser and by Node unit tests.
(() => {
  'use strict';

  const SINGLE_NUM = /^[1-9]\d{0,3}$/;
  const JOINED_RANGE = /^([1-9]\d{0,3})[-–—]([1-9]\d{0,3})$/;
  const DASH = /^[-–—]$/;
  const MAX_RANGE_SPAN = 25;
  const MAX_BRACKET_TOKENS = 42;

  function hasValidNumber(validNumbers, numStr) {
    if (!validNumbers) return false;
    if (typeof validNumbers.has === 'function') return validNumbers.has(numStr);
    return Object.prototype.hasOwnProperty.call(validNumbers, numStr);
  }

  function expandRange(start, end) {
    if (!Number.isInteger(start) || !Number.isInteger(end)) return null;
    if (start < 1 || start >= end || end - start > MAX_RANGE_SPAN) return null;
    const nums = [];
    for (let n = start; n <= end; n++) nums.push(String(n));
    return nums;
  }

  /**
   * Parse `[ ... ]` starting at `startIdx` in `tokens` only when every item inside
   * resolves to valid, in-range bibliography numbers (`validNumbers`).
   * Rejects math intervals such as `[0, 1]`, `[0, 100]`, `[5-2]`, or out-of-range numbers.
   */
  function parseCitationBracket(tokens, startIdx, validNumbers) {
    if (!Array.isArray(tokens) || tokens[startIdx]?.t !== '[') return null;

    const limit = Math.min(tokens.length, startIdx + MAX_BRACKET_TOKENS);
    let endIdx = -1;
    for (let k = startIdx + 1; k < limit; k++) {
      if (tokens[k]?.t === ']') {
        endIdx = k;
        break;
      }
    }
    if (endIdx <= startIdx + 1) return null;

    const items = [];
    let pos = startIdx + 1;
    while (pos < endIdx) {
      const tk = tokens[pos];
      if (!tk || typeof tk.t !== 'string') return null;
      const t = tk.t;

      // Three-token range: `1` + `–` + `3`
      if (
        pos + 2 < endIdx &&
        SINGLE_NUM.test(t) &&
        typeof tokens[pos + 1]?.t === 'string' &&
        DASH.test(tokens[pos + 1].t) &&
        typeof tokens[pos + 2]?.t === 'string' &&
        SINGLE_NUM.test(tokens[pos + 2].t)
      ) {
        const aText = t;
        const bText = tokens[pos + 2].t;
        const nums = expandRange(Number(aText), Number(bText));
        if (!nums || !nums.every((n) => hasValidNumber(validNumbers, n))) return null;
        items.push({ tokenIdx: pos, text: aText, nums });
        items.push({ tokenIdx: pos + 2, text: bText, nums });
        pos += 3;
      } else if (JOINED_RANGE.test(t)) {
        const m = JOINED_RANGE.exec(t);
        const nums = expandRange(Number(m[1]), Number(m[2]));
        if (!nums || !nums.every((n) => hasValidNumber(validNumbers, n))) return null;
        items.push({ tokenIdx: pos, text: t, nums });
        pos += 1;
      } else if (SINGLE_NUM.test(t)) {
        if (!hasValidNumber(validNumbers, t)) return null;
        items.push({ tokenIdx: pos, text: t, nums: [t] });
        pos += 1;
      } else {
        return null;
      }

      if (pos < endIdx) {
        const sep = tokens[pos]?.t;
        if (sep !== ',' && sep !== ';') return null;
        pos += 1;
        if (pos >= endIdx) return null; // trailing comma/semicolon is not a citation list
      }
    }

    return items.length ? { endIdx, items } : null;
  }

  const api = { parseCitationBracket };
  globalThis.textfoldCitations = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})();
