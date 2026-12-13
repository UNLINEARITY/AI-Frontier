/**
 * Reference zero-dependency frontend decoder/aggregator and contract tests for
 * AI Frontier's terminology & dynamic word-cloud static JSON interface (schema v2).
 *
 * Run:
 *   node --test tests/test_terms_contract.mjs
 *
 * Exported helpers can be copied or imported directly by the frontend:
 *   assertVersionSync, filterDocIndices, aggregateTerms, buildWordCloud,
 *   classifyPeriodTrend, buildTermTimeSeries, resolveDocUrls, getTermHitReports
 */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

import { assertVersionSync, filterDocIndices, aggregateTerms, buildWordCloud, classifyPeriodTrend, buildTermTimeSeries, resolveDocUrls, getTermHitReports } from '../site/terms.mjs';
export { assertVersionSync, filterDocIndices, aggregateTerms, buildWordCloud, classifyPeriodTrend, buildTermTimeSeries, resolveDocUrls, getTermHitReports };

// ── Contract Tests (Live Corpus + Python Cross-Validation + Synthetics) ───

const wc = JSON.parse(fs.readFileSync(path.join(ROOT, 'terms/wordcloud.json'), 'utf-8'));
const docsDir = JSON.parse(fs.readFileSync(path.join(ROOT, 'terms/documents.json'), 'utf-8'));
const details = JSON.parse(fs.readFileSync(path.join(ROOT, 'terms/term-details.json'), 'utf-8'));

test('version sync, schema v2 integrity and zero repository PDF links', () => {
  const dv = assertVersionSync(wc, docsDir, details);
  assert.equal(typeof dv, 'string');
  assert.equal(dv.length, 12);
  assert.equal(wc.meta.schema_version, 2);
  assert.ok(Array.isArray(wc.meta.schema_migration) && wc.meta.schema_migration.length >= 4);
  for (const row of docsDir.docs) {
    if (row[7] !== null) {
      assert.ok(row[7].startsWith('abstracts/') && row[7].endsWith('.html'), `bad reader_en: ${row[7]}`);
    }
    if (row[8] !== null) {
      assert.ok(row[8].startsWith('https://'), `bad official_url: ${row[8]}`);
      assert.ok(!row[8].startsWith('pdfs/'), `repo pdf path leaked: ${row[8]}`);
    }
  }
});

test('Node decoder matches independent Python reference across 3 real queries', () => {
  const pyCode = `
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path('scripts').resolve()))
import build_terms as bt

glossary = json.loads(bt.GLOSSARY_PATH.read_text(encoding='utf-8'))
docs, _ = bt.load_corpus_documents(pathlib.Path('.'))
matcher = bt.TokenTrieMatcher(glossary['terms'])
counts = {d['id']: matcher.count_terms(d['cleaned_text']) for d in docs}
is_bench = {t['id']: bool(glossary['layers'][t['layer']]['is_benchmark']) for t in glossary['terms']}
tids = [t['id'] for t in glossary['terms']]

def query(groups=None, years=None, vendors=None, scope='all', bench=False):
    sub = []
    for d in docs:
        if groups and not (set(groups) & set(d['groups'])): continue
        if years and d['year'] not in years: continue
        if vendors and d['vendor'] not in vendors: continue
        if scope == 'fulltext' and d['text_scope'] != 'fulltext': continue
        if scope == 'non_fulltext' and d['text_scope'] == 'fulltext': continue
        sub.append(d)
    N = len(sub)
    df, tf = {}, {}
    for d in sub:
        for tid, c in counts[d['id']].items():
            if not bench and is_bench[tid]: continue
            df[tid] = df.get(tid, 0) + 1
            tf[tid] = tf.get(tid, 0) + c
    ranked = sorted(df.keys(), key=lambda t: (-df[t], -tf[t], t))
    return {'N': N, 'top15': [[t, df[t], tf[t], df[t]/N if N else None] for t in ranked[:15]], 'sub_ids': [d['id'] for d in sub]}

q1 = query(bench=False)
q1b = query(bench=True)
q2 = query(groups=['robotics', 'world'], years=['2025', '2026'], scope='fulltext', bench=False)
q3 = query(vendors=['deepseek', 'moonshot', 'qwen'], bench=False)

# GRPO drill-down & yearly series under Q3 vendor filter
q3_docs = [d for d in docs if d['vendor'] in ('deepseek', 'moonshot', 'qwen')]
grpo_hits = sorted([[d['id'], counts[d['id']]['group-relative-policy-optimization'], d['reader_en'], d['official_url']]
                    for d in q3_docs if counts[d['id']].get('group-relative-policy-optimization', 0) > 0],
                   key=lambda x: (-x[1], x[0]))
years = sorted({d['year'] for d in docs if d['year']})
grpo_yr = []
for y in years:
    yd = [d for d in q3_docs if d['year'] == y]
    ydf = sum(1 for d in yd if counts[d['id']].get('group-relative-policy-optimization', 0) > 0)
    ytf = sum(counts[d['id']].get('group-relative-policy-optimization', 0) for d in yd)
    grpo_yr.append([y, len(yd), ydf, ytf, ydf/len(yd) if yd else None])

print(json.dumps({'q1': q1, 'q1b': q1b, 'q2': q2, 'q3': q3, 'grpo_hits': grpo_hits, 'grpo_yr': grpo_yr}))
`;
  const py = JSON.parse(execFileSync('python3', ['-c', pyCode], { cwd: ROOT, encoding: 'utf-8' }));

  // Query 1: Global default (techniques only vs with benchmarks) — N MUST stay identical!
  const nq1 = aggregateTerms(wc, { includeBenchmarks: false });
  const nq1b = aggregateTerms(wc, { includeBenchmarks: true });
  const nq1Layer = aggregateTerms(wc, { layers: ['architecture'], includeBenchmarks: false });
  assert.equal(nq1.N, py.q1.N);
  assert.equal(nq1b.N, py.q1.N, 'benchmark toggle must not alter denominator N');
  assert.equal(nq1Layer.N, py.q1.N, 'layer filter must not alter denominator N');
  assert.deepEqual(
    nq1.items.slice(0, 15).map((x) => [x.id, x.df, x.tf]),
    py.q1.top15.map(([id, df, tf]) => [id, df, tf]),
  );
  for (let i = 0; i < 15; i++) {
    assert.ok(Math.abs(nq1.items[i].rate - py.q1.top15[i][3]) < 1e-12);
  }
  assert.deepEqual(
    nq1b.items.slice(0, 15).map((x) => [x.id, x.df, x.tf]),
    py.q1b.top15.map(([id, df, tf]) => [id, df, tf]),
  );

  // Query 2: Cross-dimension (robotics | world) ∩ (2025 | 2026) ∩ fulltext
  const nq2 = aggregateTerms(wc, { groups: ['robotics', 'world'], years: ['2025', '2026'], corpusScope: 'fulltext', includeBenchmarks: false });
  assert.equal(nq2.N, py.q2.N);
  assert.deepEqual(
    nq2.items.slice(0, 15).map((x) => [x.id, x.df, x.tf]),
    py.q2.top15.map(([id, df, tf]) => [id, df, tf]),
  );

  // Query 3: Vendor subset + single term drill-down + time series + route resolution
  const q3Filter = { vendors: ['deepseek', 'moonshot', 'qwen'], includeBenchmarks: false };
  const nq3 = aggregateTerms(wc, q3Filter);
  assert.equal(nq3.N, py.q3.N);
  const grpoDrill = getTermHitReports(wc, docsDir, 'group-relative-policy-optimization', q3Filter, { lang: 'zh', siteRoot: '/AI-Frontier' });
  assert.equal(grpoDrill.N, py.q3.N);
  assert.equal(grpoDrill.df, py.grpo_hits.length);
  assert.deepEqual(
    grpoDrill.reports.map((r) => [r.id, r.tf]),
    py.grpo_hits.map(([id, tf]) => [id, tf]),
  );
  // Check Pages subpath + /cn/ route resolution
  assert.ok(grpoDrill.reports[0].url.startsWith('/AI-Frontier/cn/abstracts/'));
  assert.equal(grpoDrill.reports[0].kind, 'reader');

  const grpoTs = buildTermTimeSeries(wc, 'group-relative-policy-optimization', q3Filter, { granularity: 'year' });
  assert.deepEqual(
    grpoTs.series.map((s) => [s.bucket, s.N, s.df, s.tf]),
    py.grpo_yr.map(([y, n, df, tf]) => [y, n, df, tf]),
  );
  // Subset trend is computed dynamically (not copied from global)
  assert.equal(grpoTs.subsetTrend.trendClass, 'insufficient_sample');
});

test('presets match dynamic aggregation counts and no-reader reports fall back to official_url', () => {
  const dynTech = aggregateTerms(wc, { includeBenchmarks: false });
  assert.equal(wc.presets.overall_techniques.N, dynTech.N);
  const dynMap = new Map(dynTech.items.map((it) => [it.termIdx, it]));
  for (const [ti, df, tf, rate] of wc.presets.overall_techniques.items) {
    const it = dynMap.get(ti);
    assert.ok(it, `preset term ${ti} missing from dynamic aggregation`);
    assert.equal(df, it.df);
    assert.equal(tf, it.tf);
    assert.ok(Math.abs(rate - it.rate) < 1e-12);
  }

  // Verify a real archive fulltext without a generated Pages reader falls back cleanly
  const lifevalRow = docsDir.docs.find((r) => r[0].startsWith('openai:lifeval-technical-report'));
  assert.ok(lifevalRow, 'expected openai:lifeval in documents.json');
  assert.equal(lifevalRow[7], null);
  const nav = resolveDocUrls(lifevalRow, { lang: 'en', siteRoot: '/AI-Frontier' });
  assert.equal(nav.kind, 'official');
  assert.equal(nav.jumpable, true);
  assert.ok(nav.url.startsWith('https://'));
});

test('synthetic edge cases: empty slice, missing dates, multi-group dedup, benchmark toggle, zero-hit-only corpus, SFT/LLM-judge trend', () => {
  const synthWc = {
    schema_version: 2,
    data_version: 'synth0000001',
    meta: {
      groups: [['robotics', 'Robotics', '机器人', 2], ['world', 'World', '世界', 1]],
      layers: [['architecture', 'Arch', '架构', false], ['benchmark', 'Bench', '基准', true]],
      vendors: [['lab_a', 'Lab A', 3], ['lab_b', 'Lab B', 1]],
      years: [['2024', 1], ['2025', 2]],
      half_years: [['2024-H2', 1], ['2025-H1', 1]],
      eras: wc.meta.eras,
      trend_thresholds: wc.meta.trend_thresholds,
    },
    terms: [
      ['flow-matching', 'Flow Matching', '流匹配', 'Flow Matching', '流匹配', 0, false, 'stable', [], 2, 5, 0.5, 0],
      ['mmlu', 'MMLU', 'MMLU', 'MMLU', 'MMLU', 1, true, 'stable', [], 1, 2, 0.25, 0],
    ],
    // Doc 0: multi-group [0, 1], year 2025, half 2025-H1, matches both terms
    // Doc 1: year-only 2025 (half_year = null!), group [0], matches flow-matching
    // Doc 2: missing date (year = null, half_year = null), group [], ZERO term hits!
    // Doc 3: vendor lab_b, year 2024, half 2024-H2, ZERO term hits!
    docs: [
      ['lab_a:d0', 0, [0, 1], '2025', '2025-H1', 0, [[0, 3], [1, 2]]],
      ['lab_a:d1', 0, [0],    '2025', null,      0, [[0, 2]]],
      ['lab_a:d2', 0, [],     null,   null,      2, []],
      ['lab_b:d3', 1, [],     '2024', '2024-H2', 1, []],
    ],
    presets: {},
  };

  // 1. Empty slice -> N = 0, rate = null
  const empty = aggregateTerms(synthWc, { vendors: ['nonexistent'], includeZeroDf: true });
  assert.equal(empty.N, 0);
  assert.equal(empty.items[0].rate, null);

  // 2. Multi-category dedup: doc 0 is in both robotics & world, must count ONCE!
  const multiG = aggregateTerms(synthWc, { groups: ['robotics', 'world'], includeBenchmarks: false });
  assert.equal(multiG.N, 2);
  assert.equal(multiG.items[0].df, 2);
  assert.equal(multiG.items[0].tf, 5);
  assert.equal(multiG.items[0].rate, 1.0);

  // 3. Benchmark toggle never changes denominator N
  const noBench = aggregateTerms(synthWc, { includeBenchmarks: false });
  const withBench = aggregateTerms(synthWc, { includeBenchmarks: true });
  assert.equal(noBench.N, 4);
  assert.equal(withBench.N, 4);
  assert.equal(noBench.items.length, 1);
  assert.equal(withBench.items.length, 2);

  // 4. Corpus slice with ONLY zero-hit valid docs -> N = 1, df = 0, rate = 0 (NOT null!)
  const zeroOnly = aggregateTerms(synthWc, { vendors: ['lab_b'], includeZeroDf: true });
  assert.equal(zeroOnly.N, 1);
  assert.equal(zeroOnly.items[0].df, 0);
  assert.equal(zeroOnly.items[0].tf, 0);
  assert.equal(zeroOnly.items[0].rate, 0);

  // 5. Year-only doc enters yearly bucket (2025 -> N=2) but NOT half-year bucket (2025-H1 -> N=1, missingDateN=2)
  const tsYear = buildTermTimeSeries(synthWc, 'flow-matching', {}, { granularity: 'year' });
  const tsHalf = buildTermTimeSeries(synthWc, 'flow-matching', {}, { granularity: 'half_year' });
  assert.equal(tsYear.series.find((s) => s.bucket === '2025').N, 2);
  assert.equal(tsYear.missingDateN, 1);
  assert.equal(tsHalf.series.find((s) => s.bucket === '2025-H1').N, 1);
  assert.equal(tsHalf.missingDateN, 2);

  // 6. Three-period regressions & IEEE-754 floating-point boundary traps in JS
  const thr = wc.meta.trend_thresholds;
  assert.equal(classifyPeriodTrend(241, 1000, 577, 1000, 384, 1000, thr).trendClass, 'rise_then_fall');
  assert.equal(classifyPeriodTrend(0, 1000, 254, 1000, 141, 1000, thr).trendClass, 'rise_then_fall');
  // Floating-point traps: 26% -> 29% -> 26% (float gives 2.9999999999999973!), 29% -> 26% -> 29%, 14% -> 17% -> 20%
  assert.equal(classifyPeriodTrend(26, 100, 29, 100, 26, 100, thr).trendClass, 'rise_then_fall');
  assert.equal(classifyPeriodTrend(29, 100, 26, 100, 29, 100, thr).trendClass, 'fall_then_rise');
  assert.equal(classifyPeriodTrend(14, 100, 17, 100, 20, 100, thr).trendClass, 'period_rising');
  // Dedicated emerging (0% -> 0% -> 16.8%) vs period_rising (0% -> 11% -> 14.4%)
  assert.equal(classifyPeriodTrend(0, 57, 0, 63, 63, 374, thr).trendClass, 'emerging');
  assert.equal(classifyPeriodTrend(0, 57, 7, 63, 54, 374, thr).trendClass, 'period_rising');
});
