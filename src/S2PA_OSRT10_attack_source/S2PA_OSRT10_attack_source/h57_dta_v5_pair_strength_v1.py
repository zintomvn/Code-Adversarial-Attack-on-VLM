"""DTA-v5 per-pair strength selection (admission h57_dta_v5_confirm_admission_v1; the DTA-v4 rule, pairs 20-59).

Reads the DTA-v3 stage-0 statistics (h57_dta_v3_stage0_v1.json, from the DTA-v5 stage-0 stats run on dev100 IDs 20-59:
the variant prestudy only; no images, models or victims) and writes the strength file. For each pair p in 20..59 the
chosen strength is the LARGEST s in
{.30, .45, .60, .75} for which all three hold:

  pair-mean fidelity  >= .80   strengths[s].pair_fidelity_mean[p]      (= per_pair[s][p].fidelity_mean)
  pair caption gain   >= 0     strengths[s].pair_caption_gain_mean[p]  (= per_pair[s][p].caption_gain_mean)
  no safety fallback           p not in strengths[s].fallback_pairs    (= per_pair[s][p].n_fallback == 0)

If none qualifies the strength is .30. Pure python and json, so it runs without numpy or torch. Before use, the two
stored copies of each field are asserted equal. Run: python3 h57_dta_v5_pair_strength_v1.py <stage0.json> <out.json>
"""
import hashlib
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
STAGE0_NAME = 'h57_dta_v3_stage0_v1.json'
SCHEMA = 'h57_dta_v5_pair_strengths_v1'
STAGE0_SCHEMA = 'h57_dta_v3_stage0_v1'
KEYS = ('0.30', '0.45', '0.60', '0.75')
STRENGTHS = tuple(float(k) for k in KEYS)
DEFAULT = 0.30
FIDELITY_MIN = 0.80
CAPTION_GAIN_MIN = 0.0
PAIRS = tuple(range(20, 60))


def key(strength):
    return f'{float(strength):.2f}'


def passes(stats):
    """True when one (pair, strength) record meets the fidelity, caption-gain and no-fallback conditions."""
    fid, gain = stats['fidelity_mean'], stats['caption_gain_mean']
    return (fid is not None and gain is not None and fid >= FIDELITY_MIN and gain >= CAPTION_GAIN_MIN
            and stats['n_fallback'] == 0)


def choose_strength(pair_stats):
    """pair_stats: {strength ('0.45' or 0.45): {'fidelity_mean', 'caption_gain_mean', 'n_fallback'}} for one pair.

    Returns the largest passing strength as a float (not the largest contiguous run), or DEFAULT (.30) when none passes.
    """
    passing = [float(s) for s, stats in pair_stats.items() if round(float(s), 2) in STRENGTHS and passes(stats)]
    return max(passing) if passing else DEFAULT


def build(stage0, stage0_sha256, source_name=STAGE0_NAME):
    """The strength file contents for a parsed stage-0 file. Every value is a JSON-native type."""
    assert stage0['schema'] == STAGE0_SCHEMA, 'not a DTA-v3 stage-0 file'
    assert set(stage0['strengths']) == set(KEYS) == set(stage0['per_pair']), 'strength keys differ from the admission'
    per_pair, histogram = {}, {k: 0 for k in KEYS}
    for pid in PAIRS:
        p = str(pid)
        per_strength = {}
        for k in KEYS:
            summary, record = stage0['strengths'][k], stage0['per_pair'][k][p]
            fid, gain = summary['pair_fidelity_mean'][p], summary['pair_caption_gain_mean'][p]
            assert abs(fid - record['fidelity_mean']) < 1e-12 and abs(gain - record['caption_gain_mean']) < 1e-12, (k, p)
            fallback_pairs = {int(x) for x in summary['fallback_pairs']}
            assert (pid in fallback_pairs) == (record['n_fallback'] > 0), f'fallback copies disagree at {k} pair {p}'
            per_strength[k] = {'fidelity_mean': fid, 'caption_gain_mean': gain, 'n_fallback': record['n_fallback']}
        chosen = choose_strength(per_strength)
        for k, stats in per_strength.items():
            stats['passes'] = passes(stats)
        per_pair[p] = {'strength': chosen, 'strength_key': key(chosen), 'per_strength': per_strength}
        histogram[key(chosen)] += 1
    return {
        'schema': SCHEMA, 'admission': 'h57_dta_v5_confirm_admission_v1', 'hypothesis': 'H4A_per_pair_strength',
        'source': source_name, 'source_sha256': stage0_sha256,
        'rule': 'largest s in {.30,.45,.60,.75} with pair fidelity_mean >= .80, caption_gain_mean >= 0 and '
                'n_fallback == 0; otherwise .30',
        'thresholds': {'fidelity_mean_min': FIDELITY_MIN, 'caption_gain_mean_min': CAPTION_GAIN_MIN,
                       'default': DEFAULT},
        'fields': {
            'fidelity_mean': 'strengths[s].pair_fidelity_mean[p] (equal to per_pair[s][p].fidelity_mean)',
            'caption_gain_mean': 'strengths[s].pair_caption_gain_mean[p] (equal to per_pair[s][p].caption_gain_mean)',
            'n_fallback': 'per_pair[s][p].n_fallback; p is in strengths[s].fallback_pairs iff n_fallback > 0',
        },
        'per_pair': per_pair, 'histogram': histogram, 'bundles': stage0['bundles'],
        'note': 'Computed from DTA-v5 stage-0 variant statistics only (dev100 IDs 20-59), before any DTA-v5 attack launch.',
    }


def main(argv):
    stage0_path, out_path = pathlib.Path(argv[1]), pathlib.Path(argv[2])
    raw = stage0_path.read_bytes()
    result = build(json.loads(raw), hashlib.sha256(raw).hexdigest(), stage0_path.name)
    out_path.write_text(json.dumps(result, indent=1) + '\n')
    print('histogram', result['histogram'])


if __name__ == '__main__':
    import sys
    if len(sys.argv) != 3:
        raise SystemExit('usage: h57_dta_v5_pair_strength_v1.py <stage0.json> <out.json>')
    main(sys.argv)
