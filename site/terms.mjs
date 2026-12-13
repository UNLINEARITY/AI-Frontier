// ── Reference Frontend Decoder & Aggregator (zero external deps) ──────────

export function assertVersionSync(wc, docsDir = null, details = null) {
  if (!wc || wc.schema_version !== 2) {
    throw new Error(`Expected wordcloud.json schema_version 2, got ${wc?.schema_version}`);
  }
  const dv = wc.data_version;
  if (typeof dv !== 'string' || !dv) {
    throw new Error('Missing data_version in wordcloud.json');
  }
  if (docsDir) {
    if (docsDir.schema_version !== 2 || docsDir.data_version !== dv) {
      throw new Error(`documents.json version mismatch: ${docsDir.data_version} !== ${dv}`);
    }
    if (docsDir.docs.length !== wc.docs.length) {
      throw new Error(`documents.json doc count ${docsDir.docs.length} !== wordcloud ${wc.docs.length}`);
    }
  }
  if (details) {
    if (details.schema_version !== 2 || details.data_version !== dv) {
      throw new Error(`term-details.json version mismatch: ${details.data_version} !== ${dv}`);
    }
  }
  return dv;
}

function buildLookupMaps(wc) {
  const groupIdx = new Map(wc.meta.groups.map((row, i) => [row[0], i]));
  const vendorIdx = new Map(wc.meta.vendors.map((row, i) => [row[0], i]));
  const layerIdx = new Map(wc.meta.layers.map((row, i) => [row[0], i]));
  const termIdx = new Map(wc.terms.map((row, i) => [row[0], i]));
  return { groupIdx, vendorIdx, layerIdx, termIdx };
}

/**
 * Filter document indices (determines denominator N).
 * - Within a dimension: union (OR).
 * - Across dimensions: intersection (AND).
 * - Empty/omitted dimension: unfiltered.
 * - layers and includeBenchmarks NEVER alter denominator N.
 */
export function filterDocIndices(wc, filter = {}) {
  const { groupIdx, vendorIdx } = buildLookupMaps(wc);
  const gSet = filter.groups?.length
    ? new Set(filter.groups.map((id) => groupIdx.get(id)).filter((i) => i !== undefined))
    : null;
  const vSet = filter.vendors?.length
    ? new Set(filter.vendors.map((id) => vendorIdx.get(id)).filter((i) => i !== undefined))
    : null;
  const ySet = filter.years?.length ? new Set(filter.years.map(String)) : null;
  const hSet = filter.halfYears?.length ? new Set(filter.halfYears.map(String)) : null;
  const scope = filter.corpusScope || 'all';

  // If caller explicitly selected group/vendor IDs that do not exist at all, empty set -> N = 0.
  if (filter.groups?.length && gSet.size === 0) return [];
  if (filter.vendors?.length && vSet.size === 0) return [];

  const matched = [];
  for (let i = 0; i < wc.docs.length; i++) {
    const [, vIdx, gIdxs, yr, hy, scopeIdx] = wc.docs[i];
    if (vSet && !vSet.has(vIdx)) continue;
    if (gSet && !gIdxs.some((g) => gSet.has(g))) continue;
    if (ySet && (yr === null || !ySet.has(yr))) continue;
    if (hSet && (hy === null || !hSet.has(hy))) continue;
    if (scope === 'fulltext' && scopeIdx !== 0) continue;
    if (scope === 'non_fulltext' && scopeIdx === 0) continue;
    matched.push(i);
  }
  return matched;
}

function isTermVisible(wc, termRow, filter, layerIdx) {
  const includeBenchmarks = filter.includeBenchmarks ?? false;
  if (!includeBenchmarks && termRow[6]) return false;
  if (filter.layers?.length) {
    const allowed = new Set(filter.layers.map((id) => layerIdx.get(id)).filter((i) => i !== undefined));
    if (!allowed.has(termRow[5])) return false;
  }
  return true;
}

/**
 * Aggregate visible terms over the filtered document slice.
 * Returns { N, items } with exact unrounded rate = df / N (null when N === 0).
 * Sorted by df desc, tf desc, id asc.
 */
export function aggregateTerms(wc, filter = {}) {
  const { layerIdx } = buildLookupMaps(wc);
  const docIdxs = filterDocIndices(wc, filter);
  const N = docIdxs.length;
  const df = new Int32Array(wc.terms.length);
  const tf = new Int32Array(wc.terms.length);

  for (const di of docIdxs) {
    const pairs = wc.docs[di][6];
    for (let k = 0; k < pairs.length; k++) {
      const [ti, count] = pairs[k];
      df[ti] += 1;
      tf[ti] += count;
    }
  }

  const items = [];
  for (let ti = 0; ti < wc.terms.length; ti++) {
    const row = wc.terms[ti];
    if (!isTermVisible(wc, row, filter, layerIdx)) continue;
    if (!filter.includeZeroDf && df[ti] === 0) continue;
    items.push({
      termIdx: ti,
      id: row[0],
      shortEn: row[1],
      shortZh: row[2],
      labelEn: row[3],
      labelZh: row[4],
      layer: wc.meta.layers[row[5]][0],
      isBenchmark: row[6],
      globalTrendClass: row[7],
      globalFlags: row[8],
      df: df[ti],
      tf: tf[ti],
      rate: N === 0 ? null : df[ti] / N,
    });
  }

  items.sort((a, b) => (b.df - a.df) || (b.tf - a.tf) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return { N, items };
}

/**
 * Compute dynamic word-cloud entries from aggregateTerms().
 */
export function buildWordCloud(wc, filter = {}, { limit = 60, lang = 'en' } = {}) {
  const { N, items } = aggregateTerms(wc, filter);
  const slice = items.slice(0, limit);
  const maxRate = slice.length && slice[0].rate ? slice[0].rate : 1;
  return {
    N,
    items: slice.map((it) => ({
      ...it,
      text: lang === 'zh' ? it.shortZh : it.shortEn,
      weight: it.rate === null ? 0 : it.rate / maxRate,
    })),
  };
}

/**
 * Exact BigInt rational comparison helper (zero IEEE-754 floating-point error).
 * Evaluates (bDf / bN) - (aDf / aN) against +/- thrPp / 100 using exact integer cross-multiplication.
 */
function exactStepCompare(aDf, aN, bDf, bN, thrPp) {
  const A_DF = BigInt(aDf), A_N = BigInt(aN), B_DF = BigInt(bDf), B_N = BigInt(bN);
  const diff = B_DF * A_N - A_DF * B_N;
  const lhs = diff * 1_000_000n;
  const rhs = BigInt(Math.round(thrPp * 10_000)) * A_N * B_N;
  return {
    ge0: diff >= 0n,
    le0: diff <= 0n,
    up: lhs >= rhs,
    dn: lhs <= -rhs,
    flat: lhs > -rhs && lhs < rhs,
  };
}

function exactRateLessThan(df, n, rateLimit) {
  return BigInt(df) * 10_000n < BigInt(Math.round(rateLimit * 10_000)) * BigInt(n);
}

/**
 * Mutually exclusive three-period trend classifier using EXACT BigInt rational arithmetic
 * (eliminates floating-point boundary bugs such as 26% -> 29% -> 26% yielding 2.9999999999999973).
 * Always use this for dynamic subset trends; never copy globalTrendClass onto subsets.
 */
export function classifyPeriodTrend(eDf, eN, mDf, mN, lDf, lN, thresholds) {
  const rE = eN === 0 ? null : eDf / eN;
  const rM = mN === 0 ? null : mDf / mN;
  const rL = lN === 0 ? null : lDf / lN;
  const d1 = rE === null || rM === null ? null : (rM - rE) * 100.0;
  const d2 = rM === null || rL === null ? null : (rL - rM) * 100.0;
  const deltaPp = rE === null || rL === null ? null : (rL - rE) * 100.0;
  const datedDf = eDf + mDf + lDf;

  if (eN === 0 || mN === 0 || lN === 0) {
    return { trendClass: 'missing_period', earlyRate: rE, midRate: rM, lateRate: rL, d1Pp: d1, d2Pp: d2, deltaPp };
  }
  if (Math.min(eN, mN, lN) < thresholds.min_period_n || datedDf < thresholds.min_support_df) {
    return { trendClass: 'insufficient_sample', earlyRate: rE, midRate: rM, lateRate: rL, d1Pp: d1, d2Pp: d2, deltaPp };
  }

  const thr = thresholds.min_change_pp;
  const netThr = thresholds.min_net_change_pp;
  const priorMax = thresholds.emerging_prior_max_rate ?? 0.02;

  const s1 = exactStepCompare(eDf, eN, mDf, mN, thr);
  const s2 = exactStepCompare(mDf, mN, lDf, lN, thr);
  const sNet = exactStepCompare(eDf, eN, lDf, lN, netThr);

  let trendClass = 'other_change';
  if (exactRateLessThan(eDf, eN, priorMax) && exactRateLessThan(mDf, mN, priorMax) && s2.up && sNet.up) {
    trendClass = 'emerging';
  } else if (s1.up && s2.dn) {
    trendClass = 'rise_then_fall';
  } else if (s1.dn && s2.up) {
    trendClass = 'fall_then_rise';
  } else if (s1.ge0 && s2.ge0 && (s1.up || s2.up) && sNet.up) {
    trendClass = 'period_rising';
  } else if (s1.le0 && s2.le0 && (s1.dn || s2.dn) && sNet.dn) {
    trendClass = 'period_declining';
  } else if (s1.flat && s2.flat && sNet.flat) {
    trendClass = 'stable';
  }

  return { trendClass, earlyRate: rE, midRate: rM, lateRate: rL, d1Pp: d1, d2Pp: d2, deltaPp };
}

function yearToEraId(yearStr, eras) {
  if (!yearStr) return null;
  const y = Number(yearStr);
  for (const era of eras) {
    if ((era.start_year === null || y >= era.start_year) && (era.end_year === null || y <= era.end_year)) {
      return era.id;
    }
  }
  return null;
}

/**
 * Compute per-year or per-half-year time series AND dynamic subset three-period trend
 * for one term under the same non-time filters (groups, vendors, corpusScope).
 * Active time filters (years / halfYears) are reflected via `inActiveRange` and optionally
 * restrict returned buckets when `applyTimeRange: true`.
 */
export function buildTermTimeSeries(wc, termId, filter = {}, { granularity = 'year', applyTimeRange = false } = {}) {
  const { termIdx } = buildLookupMaps(wc);
  const ti = termIdx.get(termId);
  if (ti === undefined) throw new Error(`Unknown termId: ${termId}`);

  const nonTimeFilter = { groups: filter.groups, vendors: filter.vendors, corpusScope: filter.corpusScope };
  const docIdxs = filterDocIndices(wc, nonTimeFilter);
  const bucketKeyPos = granularity === 'half_year' ? 4 : 3;
  const allBuckets = (granularity === 'half_year' ? wc.meta.half_years : wc.meta.years).map((r) => r[0]);
  const activeTimeSet = granularity === 'half_year'
    ? (filter.halfYears?.length ? new Set(filter.halfYears) : null)
    : (filter.years?.length ? new Set(filter.years) : null);

  const buckets = new Map(allBuckets.map((b) => [b, { bucket: b, N: 0, df: 0, tf: 0, rate: null, inActiveRange: !activeTimeSet || activeTimeSet.has(b) }]));
  const eras = { early: { N: 0, df: 0, tf: 0 }, mid: { N: 0, df: 0, tf: 0 }, late: { N: 0, df: 0, tf: 0 } };
  let missingDateN = 0;

  for (const di of docIdxs) {
    const doc = wc.docs[di];
    const yr = doc[3];
    const bVal = doc[bucketKeyPos];
    let hitTf = 0;
    for (const [t, c] of doc[6]) {
      if (t === ti) { hitTf = c; break; }
    }
    if (yr) {
      const eid = yearToEraId(yr, wc.meta.eras);
      if (eid && eras[eid]) {
        eras[eid].N += 1;
        if (hitTf > 0) { eras[eid].df += 1; eras[eid].tf += hitTf; }
      }
    }
    if (bVal === null) {
      missingDateN += 1;
      continue;
    }
    if (!buckets.has(bVal)) {
      buckets.set(bVal, { bucket: bVal, N: 0, df: 0, tf: 0, rate: null, inActiveRange: !activeTimeSet || activeTimeSet.has(bVal) });
    }
    const slot = buckets.get(bVal);
    slot.N += 1;
    if (hitTf > 0) { slot.df += 1; slot.tf += hitTf; }
  }

  let series = Array.from(buckets.values()).map((s) => ({ ...s, rate: s.N === 0 ? null : s.df / s.N }));
  if (applyTimeRange && activeTimeSet) {
    series = series.filter((s) => s.inActiveRange);
  }

  const subsetTrend = classifyPeriodTrend(
    eras.early.df, eras.early.N,
    eras.mid.df, eras.mid.N,
    eras.late.df, eras.late.N,
    wc.meta.trend_thresholds,
  );
  return { termId, granularity, missingDateN, eras, subsetTrend, series };
}

/**
 * Resolve EN/ZH Pages reader URLs cleanly under any GitHub Pages subpath (e.g. '/AI-Frontier/' or './').
 */
export function resolveDocUrls(docRow, { lang = 'en', siteRoot = '' } = {}) {
  const prefix = siteRoot ? (siteRoot.endsWith('/') ? siteRoot : `${siteRoot}/`) : '';
  const readerEn = docRow[7];
  const officialUrl = docRow[8];
  if (readerEn) {
    const rel = lang === 'zh' ? `cn/${readerEn}` : readerEn;
    return { url: `${prefix}${rel}`, kind: 'reader', readerEn: `${prefix}${readerEn}`, readerZh: `${prefix}cn/${readerEn}`, officialUrl, jumpable: true };
  }
  if (officialUrl) {
    return { url: officialUrl, kind: 'official', readerEn: null, readerZh: null, officialUrl, jumpable: true };
  }
  return { url: null, kind: 'none', readerEn: null, readerZh: null, officialUrl: null, jumpable: false };
}

/**
 * Drill down from a clicked term to matching reports under the active filter.
 * Preserves the exact active filter denominator N; sorted by tf desc, id asc.
 */
export function getTermHitReports(wc, docsDir, termId, filter = {}, { lang = 'en', siteRoot = '' } = {}) {
  assertVersionSync(wc, docsDir);
  const { termIdx } = buildLookupMaps(wc);
  const ti = termIdx.get(termId);
  if (ti === undefined) throw new Error(`Unknown termId: ${termId}`);

  const docIdxs = filterDocIndices(wc, filter);
  const N = docIdxs.length;
  const reports = [];
  let totalTf = 0;

  for (const di of docIdxs) {
    let hitTf = 0;
    for (const [t, c] of wc.docs[di][6]) {
      if (t === ti) { hitTf = c; break; }
    }
    if (hitTf === 0) continue;
    totalTf += hitTf;
    const dd = docsDir.docs[di];
    const nav = resolveDocUrls(dd, { lang, siteRoot });
    reports.push({
      id: dd[0],
      title: dd[1],
      vendor: wc.meta.vendors[dd[2]][0],
      publishedDate: dd[3],
      datePrecision: dd[4],
      sourceCarrier: dd[5],
      textScope: dd[6],
      tf: hitTf,
      sourceIds: dd[9],
      ...nav,
    });
  }

  reports.sort((a, b) => (b.tf - a.tf) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const df = reports.length;
  return { termId, N, df, tf: totalTf, rate: N === 0 ? null : df / N, reports };
}
