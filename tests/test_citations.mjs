import test from 'node:test';
import assert from 'node:assert/strict';
import '../site/vendor/textfold/citations.js';

const { parseCitationBracket } = globalThis.textfoldCitations;

function tok(items) {
  return items.map(t => ({ t }));
}

const VALID = new Set(Array.from({ length: 120 }, (_, i) => String(i + 1)));

test('parses single, comma-separated, and semicolon-separated numeric citations', () => {
  const single = parseCitationBracket(tok(['See', '[', '1', ']', '.']), 1, VALID);
  assert.deepEqual(single, {
    endIdx: 3,
    items: [{ tokenIdx: 2, text: '1', nums: ['1'] }],
  });

  const comma = parseCitationBracket(tok(['[', '1', ',', '2', ',', '15', ']']), 0, VALID);
  assert.deepEqual(comma, {
    endIdx: 6,
    items: [
      { tokenIdx: 1, text: '1', nums: ['1'] },
      { tokenIdx: 3, text: '2', nums: ['2'] },
      { tokenIdx: 5, text: '15', nums: ['15'] },
    ],
  });

  const semi = parseCitationBracket(tok(['[', '3', ';', '7', ']']), 0, VALID);
  assert.deepEqual(semi, {
    endIdx: 4,
    items: [
      { tokenIdx: 1, text: '3', nums: ['3'] },
      { tokenIdx: 3, text: '7', nums: ['7'] },
    ],
  });
});

test('parses single-token and three-token numeric citation ranges and mixed lists', () => {
  const hyphen = parseCitationBracket(tok(['[', '1-3', ']']), 0, VALID);
  assert.deepEqual(hyphen, {
    endIdx: 2,
    items: [{ tokenIdx: 1, text: '1-3', nums: ['1', '2', '3'] }],
  });

  const endash = parseCitationBracket(tok(['[', '1', '–', '3', ']']), 0, VALID);
  assert.deepEqual(endash, {
    endIdx: 4,
    items: [
      { tokenIdx: 1, text: '1', nums: ['1', '2', '3'] },
      { tokenIdx: 3, text: '3', nums: ['1', '2', '3'] },
    ],
  });

  const emdash = parseCitationBracket(tok(['[', '10', '—', '12', ']']), 0, VALID);
  assert.deepEqual(emdash, {
    endIdx: 4,
    items: [
      { tokenIdx: 1, text: '10', nums: ['10', '11', '12'] },
      { tokenIdx: 3, text: '12', nums: ['10', '11', '12'] },
    ],
  });

  const mixed = parseCitationBracket(tok(['[', '1', ',', '3–5', ',', '8', ']']), 0, VALID);
  assert.deepEqual(mixed, {
    endIdx: 6,
    items: [
      { tokenIdx: 1, text: '1', nums: ['1'] },
      { tokenIdx: 3, text: '3–5', nums: ['3', '4', '5'] },
      { tokenIdx: 5, text: '8', nums: ['8'] },
    ],
  });
});

test('strictly rejects mathematical intervals and out-of-range brackets', () => {
  assert.equal(parseCitationBracket(tok(['[', '0', ',', '1', ']']), 0, VALID), null);
  assert.equal(parseCitationBracket(tok(['[', '0', ',', '100', ']']), 0, VALID), null);
  assert.equal(parseCitationBracket(tok(['[', '0-1', ']']), 0, VALID), null);
  assert.equal(parseCitationBracket(tok(['[', '0', '–', '1', ']']), 0, VALID), null);
  assert.equal(parseCitationBracket(tok(['[', '1', ',', '9999', ']']), 0, VALID), null);
  assert.equal(parseCitationBracket(tok(['[', '5-2', ']']), 0, VALID), null);
  assert.equal(parseCitationBracket(tok(['[', '1-40', ']']), 0, VALID), null);
  assert.equal(parseCitationBracket(tok(['[', 'a', ',', '1', ']']), 0, VALID), null);
  assert.equal(parseCitationBracket(tok(['[', '1', ',', ']']), 0, VALID), null);
});
