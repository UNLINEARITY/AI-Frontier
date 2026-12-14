import test from 'node:test';
import assert from 'node:assert/strict';
import '../site/search.js';

const {normalize, tokenize, matches} = globalThis.frontierSearch;

test('pi0.5, π0.5, π₀.₅, pi-0.5, and pi 0.5 normalize and match consistently', () => {
  const title = 'π0.5: a Vision-Language-Action Model with Open-World Generalization';
  const haystack = normalize(title);
  assert.equal(normalize('π0.5'), 'pi05');
  assert.equal(normalize('π₀.₅'), 'pi05');
  assert.equal(normalize('pi0.5'), 'pi05');
  assert.equal(normalize('pi-0.5'), 'pi05');
  for (const query of ['pi0.5', 'π0.5', 'π₀.₅', 'pi-0.5', 'pi 0.5', 'PI 0.5']) {
    const tokens = tokenize(query);
    assert.ok(tokens.length > 0);
    assert.equal(matches(haystack, tokens), true, `expected query ${query} to match`);
  }
});

test('Greek letters, punctuation, multi-token queries, and CJK characters normalize cleanly', () => {
  assert.equal(normalize('AlphaFold α/β/φ-1'), 'alphafoldalphabetaphi1');
  assert.equal(normalize('GPT-4o'), normalize('gpt 4o'));
  assert.equal(normalize('GPT-4o'), normalize('gpt4o'));
  const haystack = normalize('Qwen2.5-VL Technical Report 阿里 通义千问');
  assert.equal(matches(haystack, tokenize('qwen2.5 vl 通义千问')), true);
  assert.equal(matches(haystack, tokenize('qwen2.5 nonmatch')), false);
});
