"""Semantic-stack per-pair strength selection (admission h57_semantic_stack_vs_g3_admission_v1, clean_dta_selection).

Surrogate-only construction. The rule is the DTA-v5 per-pair rule (h57_dta_v5_pair_strength_v1.py) with the fidelity
condition moved to the surrogate scale. For each pair p in 20..59 and strength s in {.30, .45, .60, .75}, the largest s
that passes all three holds is chosen, otherwise .30:

  surrogate pair fidelity_mean    >= T                   (T: frozen rank calibration below)
  surrogate pair caption_gain_mean >= 0
  n_fallback                      == 0

Surrogate statistics are mean cosines over CLIP B/16, CLIP B/32 and LAION ViT-g (h57_semantic_stack_surrogate_stats_v1).
The SigLIP2-base stage-0 cells are read ONLY to locate the .80 threshold on the surrogate scale. They never choose a
strength and no held-out encoder enters the selection.

Frozen calibration, computed once before any attack: over the 160 pair x strength cells of pairs 20..59, let
m = number of cells whose SigLIP2-base pair fidelity_mean is below .80. T is the m-th smallest (0-indexed) surrogate
pair fidelity_mean over the same cells, so the surrogate rule passes the same number of cells as the .80 rule does
(exactly, absent ties). m == len(cells) gives T = +inf.

Pure python and json, so it runs without numpy or torch. Run:
  python3 -B h57_semantic_stack_pair_strength_v1.py <stage0.json> <surrogate_stats.json> <out.json>
"""
import hashlib
import json
import math
import pathlib
import sys

SCHEMA = 'h57_semantic_stack_pair_strengths_v1'
STAGE0_SCHEMA = 'h57_dta_v3_stage0_v1'
SURROGATE_SCHEMA = 'h57_semantic_stack_surrogate_stats_v1'
ADMISSION = 'h57_semantic_stack_vs_g3_admission_v1'
KEYS = ('0.30', '0.45', '0.60', '0.75')
DEFAULT = 0.30
SIG_FIDELITY_MIN = 0.80
CAPTION_GAIN_MIN = 0.0
PAIRS = tuple(range(20, 60))


def key(strength):
    return f'{float(strength):.2f}'


def calibrate(sig_cells, surr_cells):
    """Rank calibration of the .80 fidelity threshold onto the surrogate scale. Both lists are aligned cell by cell."""
    assert len(sig_cells) == len(surr_cells) and len(sig_cells) > 0, 'calibration cells must be aligned and non-empty'
    n = len(sig_cells)
    m = sum(1 for x in sig_cells if x < SIG_FIDELITY_MIN)
    ordered = sorted(surr_cells)
    threshold = ordered[m] if m < n else math.inf
    return {'cells': n, 'sig_cells_below_min': m, 'sig_cells_pass': n - m,
            'surrogate_cells_pass_at_threshold': sum(1 for x in surr_cells if x >= threshold),
            'threshold': threshold,
            'method': 'rank: T = m-th smallest surrogate cell (0-indexed), m = #{SigLIP2-base cells < .80}'}


def passes(stats, threshold):
    """True when one (pair, strength) record meets the surrogate fidelity, caption-gain and no-fallback conditions."""
    fid, gain = stats['surrogate_fidelity_mean'], stats['surrogate_caption_gain_mean']
    return (fid is not None and gain is not None and fid >= threshold and gain >= CAPTION_GAIN_MIN
            and stats['n_fallback'] == 0)


def choose_strength(per_strength, threshold):
    """per_strength: {'0.45': stats, ...} for one pair. Largest passing strength as a float, or DEFAULT when none passes."""
    passing = [float(s) for s, stats in per_strength.items() if round(float(s), 2) in tuple(float(k) for k in KEYS)
               and passes(stats, threshold)]
    return max(passing) if passing else DEFAULT


def build(stage0, stage0_sha256, surrogate, surrogate_sha256, stage0_name='h57_dta_v3_stage0_v1.json'):
    """The strength file contents. stage0 is the parsed DTA-v3 stage-0 file; surrogate the parsed surrogate stats."""
    assert stage0['schema'] == STAGE0_SCHEMA, 'not a DTA-v3 stage-0 file'
    assert surrogate['schema'] == SURROGATE_SCHEMA, 'not a semantic-stack surrogate stats file'
    assert surrogate['source_stage0_sha256'] == stage0_sha256, 'surrogate stats were built from another stage-0 file'
    assert set(stage0['strengths']) == set(KEYS) == set(stage0['per_pair']) == set(surrogate['per_pair'])
    str_pairs = [str(p) for p in PAIRS]
    sig_cells, surr_cells = [], []
    for k in KEYS:
        for p in str_pairs:
            sig = stage0['per_pair'][k][p]['fidelity_mean']
            surr = surrogate['per_pair'][k][p]['fidelity_mean']
            assert sig is not None and surr is not None, f'undefined pair fidelity at {k} pair {p}'
            assert stage0['per_pair'][k][p]['n_fallback'] == surrogate['per_pair'][k][p]['n_fallback'], (k, p)
            sig_cells.append(sig)
            surr_cells.append(surr)
    calibration = calibrate(sig_cells, surr_cells)
    threshold = calibration['threshold']
    per_pair, histogram = {}, {k: 0 for k in KEYS}
    for pid in PAIRS:
        p = str(pid)
        per_strength = {}
        for k in KEYS:
            record = surrogate['per_pair'][k][p]
            per_strength[k] = {'surrogate_fidelity_mean': record['fidelity_mean'],
                               'surrogate_caption_gain_mean': record['caption_gain_mean'],
                               'n_fallback': record['n_fallback'],
                               'sig_fidelity_mean_descriptive': stage0['per_pair'][k][p]['fidelity_mean']}
        chosen = choose_strength(per_strength, threshold)
        for k, stats in per_strength.items():
            stats['passes'] = passes(stats, threshold)
        per_pair[p] = {'strength': chosen, 'strength_key': key(chosen), 'per_strength': per_strength}
        histogram[key(chosen)] += 1
    return {
        'schema': SCHEMA, 'admission': ADMISSION, 'hypothesis': 'semantic_stack_clean_per_pair_strength',
        'source_stage0': stage0_name, 'source_stage0_sha256': stage0_sha256,
        'source_surrogate_stats_sha256': surrogate_sha256,
        'rule': 'largest s in {.30,.45,.60,.75} with surrogate pair fidelity_mean >= T, surrogate pair caption_gain_mean '
                '>= 0 and n_fallback == 0; otherwise .30',
        'thresholds': {'surrogate_fidelity_threshold_T': threshold, 'sig_fidelity_min_for_calibration': SIG_FIDELITY_MIN,
                       'caption_gain_mean_min': CAPTION_GAIN_MIN, 'default': DEFAULT},
        'calibration': calibration,
        'per_pair': per_pair, 'histogram': histogram, 'bundles': stage0['bundles'],
        'note': 'Surrogate-only selection; SigLIP2-base cells used only for the frozen rank calibration of T.',
    }


def main(argv):
    stage0_path, surrogate_path, out_path = (pathlib.Path(x) for x in argv[1:4])
    stage0_raw, surrogate_raw = stage0_path.read_bytes(), surrogate_path.read_bytes()
    result = build(json.loads(stage0_raw), hashlib.sha256(stage0_raw).hexdigest(), json.loads(surrogate_raw),
                   hashlib.sha256(surrogate_raw).hexdigest(), stage0_path.name)
    out_path.write_text(json.dumps(result, indent=1) + '\n')
    print('threshold', result['thresholds']['surrogate_fidelity_threshold_T'], 'histogram', result['histogram'])


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('usage: h57_semantic_stack_pair_strength_v1.py <stage0.json> <surrogate_stats.json> <out.json>')
    main(sys.argv)
