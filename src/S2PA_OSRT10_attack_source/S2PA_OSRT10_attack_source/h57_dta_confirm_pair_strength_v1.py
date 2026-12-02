"""Surrogate-only per-pair strengths for the DTA confirmation on dev100 IDs 40-59 (admission h57_dta_confirm_semstack_admission_v1,
decision made from surrogate statistics only).

T_s is the 10th percentile, linear interpolation between order statistics, over the 20 pairs 40-59 of the surrogate-ensemble
fidelity_mean at strength .30 (the known-safe strength). For each pair, the largest strength in {.30, .45, .60, .75} with
surrogate fidelity_mean >= T_s, surrogate caption_gain_mean >= 0 and n_fallback == 0 is chosen; otherwise .30.

Surrogate statistics are mean cosines over CLIP B/16, CLIP B/32 and LAION ViT-g (h57_semantic_stack_surrogate_stats_v1).
No SigLIP2-base cell, no SO400M or CLIP-L value and no held-out statistic enters this file. The stage-0 JSON supplies
bundle names and shas only. The choice and the pass test are imported unchanged from h57_semantic_stack_pair_strength_v1.

Run: python3 -B h57_dta_confirm_pair_strength_v1.py <stage0.json> <surrogate_stats.json> <out.json>
"""
import hashlib
import importlib.util
import json
import math
import pathlib
import sys

SCHEMA = 'h57_dta_confirm_pair_strengths_v1'
STAGE0_SCHEMA = 'h57_dta_v3_stage0_v1'
SURROGATE_SCHEMA = 'h57_semantic_stack_surrogate_stats_v1'
ADMISSION = 'h57_dta_confirm_semstack_admission_v1'
KEYS = ('0.30', '0.45', '0.60', '0.75')
PAIRS = tuple(range(40, 60))
REFERENCE_KEY = '0.30'
QUANTILE = 0.10
DEFAULT = 0.30
SEMSTACK_MODULE = pathlib.Path(__file__).resolve().with_name('h57_semantic_stack_pair_strength_v1.py')
SEMSTACK_MODULE_SHA256 = 'd2fe3eb3b6ef0f9f3420edcdf925c74981bcbcf1ced8fb00e58e6b04f9345bd4'


def load_semstack():
    raw = SEMSTACK_MODULE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SEMSTACK_MODULE_SHA256:
        raise SystemExit('refused: h57_semantic_stack_pair_strength_v1.py does not match its pinned sha256')
    spec = importlib.util.spec_from_file_location('h57_semantic_stack_pair_strength_for_confirm', SEMSTACK_MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def surrogate_threshold(values, quantile=QUANTILE):
    """10th percentile by linear interpolation between order statistics (position = quantile * (n - 1))."""
    ordered = sorted(float(v) for v in values)
    if len(ordered) != len(PAIRS) or not all(math.isfinite(v) for v in ordered):
        raise ValueError('the threshold needs one finite surrogate value per pair 40-59')
    position = quantile * (len(ordered) - 1)
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def build(stage0, stage0_sha, surrogate, surrogate_sha, pss=None, stage0_name='h57_dta_v3_stage0_v1.json'):
    if pss is None:
        pss = load_semstack()
    assert stage0['schema'] == STAGE0_SCHEMA, 'not a DTA-v3 stage-0 file'
    assert surrogate['schema'] == SURROGATE_SCHEMA, 'not a semantic-stack surrogate stats file'
    assert surrogate['source_stage0_sha256'] == stage0_sha, 'surrogate stats were built from another stage-0 file'
    assert set(KEYS) <= set(surrogate['per_pair']) and set(KEYS) <= set(stage0['bundles'])
    for k in KEYS:
        assert sorted(int(p) for p in surrogate['per_pair'][k]) == sorted(
            list(range(20, 60))), f'surrogate stats pairs differ at {k}'
    base = {pid: surrogate['per_pair'][REFERENCE_KEY][str(pid)]['fidelity_mean'] for pid in PAIRS}
    threshold = surrogate_threshold(base.values())
    per_pair, histogram = {}, {k: 0 for k in KEYS}
    for pid in PAIRS:
        p = str(pid)
        per_strength = {}
        for k in KEYS:
            record = surrogate['per_pair'][k][p]
            per_strength[k] = {'surrogate_fidelity_mean': record['fidelity_mean'],
                               'surrogate_caption_gain_mean': record['caption_gain_mean'],
                               'n_fallback': record['n_fallback']}
        chosen = pss.choose_strength(per_strength, threshold)
        for k, stats in per_strength.items():
            stats['passes'] = pss.passes(stats, threshold)
        per_pair[p] = {'strength': chosen, 'strength_key': pss.key(chosen), 'per_strength': per_strength}
        histogram[pss.key(chosen)] += 1
    return {
        'schema': SCHEMA, 'admission': ADMISSION, 'hypothesis': 'dta_confirm_clean_per_pair_strength',
        'surrogate_only': True, 'pairs': list(PAIRS),
        'source_stage0': stage0_name, 'source_stage0_sha256': stage0_sha,
        'source_surrogate_stats_sha256': surrogate_sha,
        'rule': 'largest s in {.30,.45,.60,.75} with surrogate fidelity_mean >= T_s, surrogate caption_gain_mean >= 0 and '
                'n_fallback == 0; otherwise .30',
        'thresholds': {'surrogate_fidelity_threshold_T_s': threshold, 'quantile': QUANTILE,
                       'method': '10th percentile, linear interpolation over the 20 pairs 40-59 of surrogate fidelity_mean '
                                 'at .30',
                       'base_fidelity_mean_at_030': {str(k): v for k, v in base.items()},
                       'caption_gain_mean_min': 0.0, 'default': DEFAULT},
        'per_pair': per_pair, 'histogram': histogram, 'bundles': stage0['bundles'],
        'note': 'Surrogate-only selection. No SigLIP2-base, SO400M or CLIP-L statistic is read.',
    }


def main(argv):
    stage0_path, surrogate_path, out_path = (pathlib.Path(x) for x in argv[1:4])
    stage0_raw, surrogate_raw = stage0_path.read_bytes(), surrogate_path.read_bytes()
    result = build(json.loads(stage0_raw), sha256_bytes(stage0_raw), json.loads(surrogate_raw),
                   sha256_bytes(surrogate_raw), load_semstack(), stage0_path.name)
    out_path.write_text(json.dumps(result, indent=1) + '\n')
    print('threshold', result['thresholds']['surrogate_fidelity_threshold_T_s'], 'histogram', result['histogram'])


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('usage: h57_dta_confirm_pair_strength_v1.py <stage0.json> <surrogate_stats.json> <out.json>')
    main(sys.argv)
