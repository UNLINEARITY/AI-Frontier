"""Comprehensive tests for AI Frontier's terminology mining, statistics and frontend contract."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import build_terms as bt  # noqa: E402


# ── 1. Strict date parsing & era mapping ──────────────────────────────────

def test_parse_strict_date_precision_leap_days_and_invalid():
    # Day precision (including valid leap day & cross-year boundaries)
    assert bt.parse_strict_date('2024-02-29') == ('2024-02-29', 'day', '2024', '2024-H1')
    assert bt.parse_strict_date('2024-06-30') == ('2024-06-30', 'day', '2024', '2024-H1')
    assert bt.parse_strict_date('2024-07-01') == ('2024-07-01', 'day', '2024', '2024-H2')
    assert bt.parse_strict_date('2024-12-31') == ('2024-12-31', 'day', '2024', '2024-H2')
    assert bt.parse_strict_date('2025-01-01') == ('2025-01-01', 'day', '2025', '2025-H1')

    # Month precision
    assert bt.parse_strict_date('2025-06') == ('2025-06', 'month', '2025', '2025-H1')
    assert bt.parse_strict_date('2025-07') == ('2025-07', 'month', '2025', '2025-H2')

    # Year-only precision MUST leave half_year = None (never stuffed into H1!)
    assert bt.parse_strict_date('2024') == ('2024', 'year', '2024', None)

    # Unknown & invalid dates (non-leap Feb 29, month 13, day 32, non-ISO prose)
    assert bt.parse_strict_date('') == (None, 'unknown', None, None)
    assert bt.parse_strict_date(None) == (None, 'unknown', None, None)
    assert bt.parse_strict_date('2025-02-29') == (None, 'invalid', None, None)
    assert bt.parse_strict_date('2025-13-01') == (None, 'invalid', None, None)
    assert bt.parse_strict_date('2025-00-10') == (None, 'invalid', None, None)
    assert bt.parse_strict_date('18 Feb 2025') == (None, 'invalid', None, None)
    assert bt.parse_strict_date('snapshot-2026-09-30') == (None, 'invalid', None, None)


def test_future_years_do_not_silently_drop():
    assert bt.year_to_era_id('2022') == 'early'
    assert bt.year_to_era_id('2023') == 'early'
    assert bt.year_to_era_id('2024') == 'mid'
    assert bt.year_to_era_id('2025') == 'late'
    assert bt.year_to_era_id('2026') == 'late'
    assert bt.year_to_era_id('2027') == 'late'
    assert bt.year_to_era_id('2030') == 'late'
    assert bt.year_to_era_id(None) is None


# ── 2. Three-period trend classification & mandatory regressions ──────────

def test_three_period_sft_and_llm_judge_regressions():
    """Old report had SFT (24.1% -> 57.7% -> 38.4%) and LLM-as-a-Judge (0% -> 25.4% -> 14.1%)
    misclassified as rising. Both MUST classify as rise_then_fall purely from rates (no ID special-casing)."""
    cls_sft, m_sft = bt.classify_period_trend(241, 1000, 577, 1000, 384, 1000)
    assert cls_sft == 'rise_then_fall'
    assert pytest.approx(m_sft['d1_pp'], abs=1e-6) == 33.6
    assert pytest.approx(m_sft['d2_pp'], abs=1e-6) == -19.3

    cls_judge, m_judge = bt.classify_period_trend(0, 1000, 254, 1000, 141, 1000)
    assert cls_judge == 'rise_then_fall'
    assert pytest.approx(m_judge['d1_pp'], abs=1e-6) == 25.4
    assert pytest.approx(m_judge['d2_pp'], abs=1e-6) == -11.3
    # Zero early baseline is flagged independently without overriding rise_then_fall
    flags = bt.compute_orthogonal_flags(cls_judge, 0.14, 0, 0.0, 141, 0.141, 0.14, 100, 0.14, 100)
    assert 'zero_early_baseline' in flags


def test_three_period_floating_point_boundaries_and_emerging_split():
    """Exact rational arithmetic must handle IEEE-754 traps like 26% -> 29% -> 26%
    where (0.29 - 0.26) * 100 == 2.9999999999999973 < 3.0 in float64."""
    assert bt.classify_period_trend(26, 100, 29, 100, 26, 100)[0] == 'rise_then_fall'
    assert bt.classify_period_trend(29, 100, 26, 100, 29, 100)[0] == 'fall_then_rise'
    assert bt.classify_period_trend(14, 100, 17, 100, 20, 100)[0] == 'period_rising'
    assert bt.classify_period_trend(20, 100, 17, 100, 14, 100)[0] == 'period_declining'
    assert bt.classify_period_trend(1, 10, 13, 100, 16, 100)[0] == 'period_rising'

    # Emerging (early & mid both <2%, breakout in late) vs period_rising (rises across mid & late)
    assert bt.classify_period_trend(0, 57, 0, 63, 63, 374)[0] == 'emerging'
    assert bt.classify_period_trend(1, 100, 1, 100, 10, 100)[0] == 'emerging'
    assert bt.classify_period_trend(0, 57, 7, 63, 54, 374)[0] == 'period_rising'
    assert bt.classify_period_trend(2, 100, 2, 100, 10, 100)[0] == 'period_rising'  # 2.0% is NOT < 2%


def test_three_period_all_boundaries_and_priority():
    # Missing period takes top priority
    cls, m = bt.classify_period_trend(0, 0, 5, 20, 10, 20)
    assert cls == 'missing_period' and m['early_rate'] is None and m['delta_pp'] is None

    # Low N (< 10 in any period) -> insufficient_sample
    cls, _ = bt.classify_period_trend(2, 9, 5, 20, 10, 20)
    assert cls == 'insufficient_sample'

    # Low dated support (df_e + df_m + df_l < 5) -> insufficient_sample
    cls, _ = bt.classify_period_trend(0, 20, 1, 20, 3, 20)
    assert cls == 'insufficient_sample'

    # Zero early & mid baseline rising cleanly in late -> emerging (no infinite multiplier!)
    cls, m = bt.classify_period_trend(0, 50, 0, 50, 10, 100)
    assert cls == 'emerging'
    assert pytest.approx(m['delta_pp'], abs=1e-6) == 10.0

    # Fall then rise
    cls, _ = bt.classify_period_trend(20, 100, 10, 100, 25, 100)
    assert cls == 'fall_then_rise'

    # Period declining
    cls, _ = bt.classify_period_trend(30, 100, 20, 100, 5, 100)
    assert cls == 'period_declining'

    # Exact equality boundary: +3.0pp IS effective (>= 3.0), +2.9pp IS stable (< 3.0)
    cls_eq, _ = bt.classify_period_trend(100, 1000, 130, 1000, 130, 1000)
    assert cls_eq == 'period_rising'
    cls_lt, _ = bt.classify_period_trend(100, 1000, 129, 1000, 129, 1000)
    assert cls_lt == 'stable'

    # Small dip (-1.0pp) then jump (+6.0pp) -> other_change (not period_rising, not fall_then_rise)
    cls_oth, _ = bt.classify_period_trend(100, 1000, 90, 1000, 150, 1000)
    assert cls_oth == 'other_change'


# ── 3. Matcher precision, nesting, exclusions & Chinese/mixed text ────────

@pytest.fixture(scope='module')
def glossary_and_matcher():
    glossary = json.loads(bt.GLOSSARY_PATH.read_text(encoding='utf-8'))
    return glossary, bt.TokenTrieMatcher(glossary['terms'])


def test_matcher_precision_exclusions_and_acronyms(glossary_and_matcher):
    _, matcher = glossary_and_matcher

    # Key required terms: MoE, SFT, RL, RLHF, RAG, GRPO, CoT, LLM-as-a-Judge
    text = (
        'We pretrain a sparse MoE with MoEs, then run SFT, RL, RLHF, and GRPO with CoT '
        'and RAG retrieval, evaluated by an LLM-based judge.'
    )
    c = matcher.count_terms(text)
    assert c['mixture-of-experts'] == 2
    assert c['supervised-fine-tuning'] == 1
    assert c['reinforcement-learning'] == 1
    assert c['reinforcement-learning-from-human-feedback'] == 1
    assert c['group-relative-policy-optimization'] == 1
    assert c['chain-of-thought'] == 1
    assert c['retrieval-augmented-generation'] == 1
    assert c['llm-as-a-judge'] == 1

    # Case-sensitive guards: lowercase or substring collisions must NEVER hit
    fp = matcher.count_terms('We edit the formula more often with moe, sft, dit, rag, cot, and rl.')
    for tid in ('diffusion-transformer', 'mixture-of-experts', 'supervised-fine-tuning',
                'multi-head-latent-attention', 'retrieval-augmented-generation', 'chain-of-thought',
                'reinforcement-learning'):
        assert fp[tid] == 0

    # Declarative exclusions & specific precision fixes from spot-check
    assert matcher.count_terms('Approximate real-world model usage in production.')['world-model'] == 0
    assert matcher.count_terms('A learned world model predicts future frames.')['world-model'] == 1
    assert matcher.count_terms('Evaluated with the Alignment Research Center (ARC).')['arc'] == 0
    assert matcher.count_terms('Scored 92% on ARC-Challenge and ARC-Easy.')['arc'] == 2
    assert matcher.count_terms('Filtering logos, watermarks, and removing watermarks.')['text-watermarking'] == 0
    assert matcher.count_terms('Using SynthID and entropy-calibrated watermarking.')['text-watermarking'] == 2
    assert matcher.count_terms('Alice Smith^\\dagger and Bob dagger.')['interactive-imitation-learning'] == 0
    assert matcher.count_terms('Trained with DAgger and HG-DAgger.')['interactive-imitation-learning'] == 2
    assert matcher.count_terms('Evaluated on τ-bench and τ²-bench, not a park bench.')['tau-bench'] == 2
    assert matcher.count_terms('A wooden park bench in a benchmark table.')['tau-bench'] == 0


def test_matcher_longest_non_overlapping_nesting(glossary_and_matcher):
    _, matcher = glossary_and_matcher
    # Same span must NEVER double-count parent & child terms
    c = matcher.count_terms(
        'Scores on MMLU-Pro, ARC-AGI, SWE-bench Verified, and Reinforcement Learning from Human Feedback.'
    )
    assert c['mmlu-pro'] == 1 and c['mmlu'] == 0
    assert c['arc-agi'] == 1 and c['arc'] == 0
    assert c['swe-bench-verified'] == 1 and c['swe-bench'] == 0
    assert c['reinforcement-learning-from-human-feedback'] == 1 and c['reinforcement-learning'] == 0


def test_chinese_and_mixed_text_matching_without_display_label_leak(glossary_and_matcher):
    _, matcher = glossary_and_matcher
    mixed = (
        '该模型基于强化学习与GRPO训练，采用混合专家MoE架构与前缀 KV 缓存，'
        '支持MCP工具调用、文生视频、图生视频、文生3D以及语音合成与语音克隆。'
    )
    c = matcher.count_terms(mixed)
    assert c['reinforcement-learning'] == 1
    assert c['group-relative-policy-optimization'] == 1
    assert c['mixture-of-experts'] == 2  # 混合专家 + MoE
    assert c['prefix-caching'] == 1
    assert c['model-context-protocol'] == 1
    assert c['tool-use'] == 1
    assert c['text-to-video'] == 1
    assert c['image-to-video'] == 1
    assert c['text-to-3d'] == 1
    assert c['text-to-speech'] == 1
    assert c['zero-shot-voice-cloning'] == 1

    # Chinese display label NOT in aliases_zh must NOT match automatically!
    # e.g. '群体相对策略优化' is display label_zh for GRPO, NOT in aliases_zh
    assert matcher.count_terms('采用群体相对策略优化进行训练')['group-relative-policy-optimization'] == 0


# ── 4. Noise stripping & back-matter boundaries (preserving Appendices!) ──

def test_strip_noise_removes_headed_and_headingless_bib_but_preserves_appendix():
    sample = (
        '---\nid: test:paper\ntitle: Test\n---\n\n'
        '# 1 Introduction\nWe use Flow Matching and GRPO.\n'
        '```python\n# Code block must be ignored: SentencePiece and BERT\n```\n'
        '<math><annotation encoding="application/x-tex">\\mathrm{RoPE}\\dagger</annotation></math>\n'
        + ('Regular technical prose paragraph describing experiments.\n\n' * 8)
        + '## References\n\n'
        'Ashish Vaswani, Noam Shazeer, and Niki Parmar. Attention is all you need. Advances in NeurIPS, 2017.\n\n'
        'Jacob Devlin, Ming-Wei Chang, and Kenton Lee. BERT: Pre-training with SentencePiece. In NAACL, 2019.\n\n'
        '# Appendix A Implementation Details\n\n'
        'In the appendix we use FlashAttention and NVFP4 quantization.\n'
    )
    cleaned = bt.strip_document_noise(sample)
    assert 'Flow Matching' in cleaned
    assert 'FlashAttention' in cleaned
    assert 'NVFP4' in cleaned
    assert 'SentencePiece' not in cleaned
    assert 'id: test:paper' not in cleaned
    assert 'dagger' not in cleaned

    # Heading-less pandoc .bbl run (>=4 citation paragraphs) BEFORE Appendix A!
    bbl_sample = (
        '# 5 Conclusion\nWe summarize our VLA method.\n\n'
        'Jia Deng, Wei Dong, Richard Socher, and Li Fei-Fei. ImageNet: A large-scale hierarchical image database. In IEEE CVPR, 2009.\n\n'
        'Alexey Dosovitskiy, Lucas Beyer, and Alexander Kolesnikov. An image is worth 16x16 words. In ICLR, 2021.\n\n'
        'Fabian Gloeckle, Badr Idrissi, and Gabriel Synnaeve. Better faster LLMs via Multi-Token Prediction. In ICML, 2024.\n\n'
        'Dan Hendrycks, Collin Burns, and Dawn Song. Measuring massive multitask language understanding. arXiv preprint arXiv:2009.03300, 2020.\n\n'
        '# A Extra Ablations\n\n'
        'Our appendix evaluates Speculative Decoding in detail.\n'
    )
    cleaned_bbl = bt.strip_document_noise(bbl_sample)
    assert 'VLA' in cleaned_bbl
    assert 'Speculative Decoding' in cleaned_bbl
    assert 'Multi-Token Prediction' not in cleaned_bbl

    # Empty/placeholder summary stub strips cleanly to <20 chars
    stub = '# Muse Ember Evaluation Report\n\n[Official source](https://research.meta.ai/static/muse-ember)\n'
    assert len(bt.strip_document_noise(stub, is_summary_md=True).strip()) == 0


# ── 5. Glossary validator negative tests & live corpus invariants ─────────

def test_glossary_validator_rejects_bad_entries(glossary_and_matcher):
    glossary, _ = glossary_and_matcher
    bt.validate_glossary(glossary)

    # Duplicate ID
    bad_dup = copy.deepcopy(glossary)
    bad_dup['terms'].append(copy.deepcopy(bad_dup['terms'][0]))
    with pytest.raises(ValueError, match='Duplicate term id'):
        bt.validate_glossary(bad_dup)

    # Short CI alias leak
    bad_short = copy.deepcopy(glossary)
    bad_short['terms'][0]['aliases_ci'].append('xyz')
    with pytest.raises(ValueError, match='case-sensitive'):
        bt.validate_glossary(bad_short)

    # Dangling lineage term_id
    bad_lin = copy.deepcopy(glossary)
    bad_lin['lineages'][0]['stages'][0]['term_ids'].append('nonexistent-term-id')
    with pytest.raises(ValueError, match='unknown term_id'):
        bt.validate_glossary(bad_lin)


def test_live_outputs_invariants_dedup_routes_and_bilingual_reports():
    wc = json.loads(bt.WORDCLOUD_PATH.read_text(encoding='utf-8'))
    docs_dir = json.loads(bt.DOCUMENTS_PATH.read_text(encoding='utf-8'))
    details = json.loads(bt.TERM_DETAILS_PATH.read_text(encoding='utf-8'))
    index = json.loads(bt.INDEX_PATH.read_text(encoding='utf-8'))

    bt._validate_outputs(wc, docs_dir, details, index)

    # Deduplication & placeholder exclusion verified
    ids = {r[0] for r in docs_dir['docs']}
    assert 'agibot:ge-act-2-0' in ids
    assert 'agibot:ge-act-2-0--arxiv-v3--source-d99f8c88' not in ids
    assert 'minimax:minimax-m2-1-model-card' in ids
    assert 'minimax:minimax-m2-1-report' not in ids
    assert 'minimax:minimax-h3-model-card' in ids
    assert 'minimax:minimax-h3-technical-report' not in ids
    assert all(ex['id'] not in ids for ex in index['audit']['excluded'])
    rc_pdfs = {
        r['source_pdf']
        for r in json.loads((ROOT / 'reader-content/index.json').read_text(encoding='utf-8'))['reports']
        if r.get('source_pdf')
    }
    placeholder_ids = [
        a['id']
        for a in json.loads((ROOT / 'abstracts/index.json').read_text(encoding='utf-8'))['reports']
        if a.get('status') == 'no_summary_identified' and a.get('source_pdf') not in rc_pdfs
    ]
    assert all(pid not in ids for pid in placeholder_ids)

    # Valid zero-hit docs stay in denominator N
    assert index['audit']['zero_hit_valid_documents_count'] > 0
    assert any(len(d[6]) == 0 for d in wc['docs'])

    # Presets strictly separate emerging, period_rising, and rise_then_fall
    t_rows = wc['terms']
    for ti, *_ in wc['presets']['emerging_techniques']['items']:
        assert t_rows[ti][7] == 'emerging'
    for ti, *_ in wc['presets']['period_rising_techniques']['items']:
        assert t_rows[ti][7] == 'period_rising'
    for ti, *_ in wc['presets']['rise_then_fall_techniques']['items']:
        assert t_rows[ti][7] == 'rise_then_fall'

    # Verify data_version fingerprint covers term-details (definitions/aliases/lineages/thresholds)
    import hashlib
    def compute_dv(w_obj, d_obj, td_obj):
        return hashlib.sha256(json.dumps(
            {
                'schema_version': w_obj['schema_version'],
                'wordcloud': {'meta': w_obj['meta'], 'terms': w_obj['terms'], 'docs': w_obj['docs'], 'presets': w_obj['presets']},
                'documents': d_obj['docs'],
                'term_details': {'terms': td_obj['terms'], 'lineages': td_obj['lineages']},
            },
            separators=(',', ':'), ensure_ascii=False, sort_keys=True,
        ).encode('utf-8')).hexdigest()[:12]

    assert compute_dv(wc, docs_dir, details) == wc['data_version']
    mut_details = copy.deepcopy(details)
    first_tid = next(iter(mut_details['terms']))
    mut_details['terms'][first_tid]['definition_en'] += ' (updated)'
    assert compute_dv(wc, docs_dir, mut_details) != wc['data_version']
    mut_wc = copy.deepcopy(wc)
    mut_wc['meta']['trend_thresholds']['min_change_pp'] = 3.5
    assert compute_dv(mut_wc, docs_dir, details) != wc['data_version']

    # Verified routes match abstracts/index.json exactly; no PDF links
    abs_routes = {
        a['id']: Path(a['markdown_path']).with_suffix('.html').as_posix()
        for a in json.loads((ROOT / 'abstracts/index.json').read_text(encoding='utf-8'))['reports']
    }
    for dd in docs_dir['docs']:
        if dd[7] is not None:
            assert dd[7] == abs_routes[dd[0]]

    # Bilingual reports share data_version and cross-link
    en = bt.REPORT_EN_PATH.read_text(encoding='utf-8')
    cn = bt.REPORT_CN_PATH.read_text(encoding='utf-8')
    assert '[中文](REPORT_CN.md)' in en
    assert '[English](REPORT.md)' in cn
    assert wc['data_version'] in en and wc['data_version'] in cn


def test_cli_check_passes_and_is_readonly():
    before = {p: p.read_bytes() for p in (bt.WORDCLOUD_PATH, bt.DOCUMENTS_PATH, bt.TERM_DETAILS_PATH, bt.INDEX_PATH)}
    proc = subprocess.run([sys.executable, str(ROOT / 'scripts/build_terms.py'), '--check'], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert 'PASS:' in proc.stdout
    for p, blob in before.items():
        assert p.read_bytes() == blob
