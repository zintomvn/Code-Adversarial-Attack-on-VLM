"""CPU-only audit of saved captions and scores; no model/API calls."""
from pathlib import Path
import hashlib
import json
import random
import statistics

ROOT = Path('C:/Users/Mario/Documents/ResearchReports')
NEW = ROOT / 'osrt_exp15_18_20261203/raw_evaluation_complete/evaluation'
OLD = ROOT / 'osrt_ablation_20261201/raw_evaluation_audit/E1'
OUT = Path(__file__).resolve().parent
MODELS = ('qwen3_vl', 'internvl', 'gpt5')
ARMS = ('E15_OSRT_five_large_crops', 'E16_OSRT_feasible_pixels', 'E18_OSRT_mild_photos')


def main():
    provenance = {}

    def read(path):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text(encoding='utf8'))

    data = {}
    for arm in ('E1_OSRT_no_OT',) + ARMS:
        base = OLD if arm == 'E1_OSRT_no_OT' else NEW / arm
        data[arm] = {}
        for model in MODELS:
            rows = read(base / model / 'rows.json')
            caps = read(base / model / 'captions.json')
            model_data = {}
            for row in rows:
                record = {**row, 'target_caption': caps[row['reference']]['caption'],
                          'candidate_caption': caps[row['candidate']]['caption'],
                          'reference_identity': caps[row['reference']]['identity']}
                model_data.setdefault(row['config_id'], {})[row['pair_id']] = record
            assert len(model_data[arm]) == len(model_data['LocalOT_historical']) == 20
            data[arm][model] = model_data

    for arm in ARMS:
        for model in MODELS:
            assert data[arm][model]['LocalOT_historical'] == data['E1_OSRT_no_OT'][model]['LocalOT_historical']

    comparisons = []
    examples = []
    for arm in ARMS:
        for comparator in ('LocalOT_historical', 'E1_OSRT_no_OT'):
            deltas_by_pair = {p: [] for p in range(20)}
            groups = {}
            for model in MODELS:
                own = data[arm][model][arm]
                other = (data[arm][model][comparator] if comparator == 'LocalOT_historical'
                         else data[comparator][model][comparator])
                rows = []
                for p in range(20):
                    a, b = own[p], other[p]
                    assert a['reference'] == b['reference']
                    assert a['target_caption'] == b['target_caption']
                    assert a['reference_identity'] == b['reference_identity']
                    d = a['score'] - b['score']
                    deltas_by_pair[p].append(d)
                    rows.append({'pair_id': p, 'score': a['score'], 'comparator_score': b['score'],
                                 'difference': d, 'target_caption': a['target_caption'],
                                 'candidate_caption': a['candidate_caption'],
                                 'comparator_caption': b['candidate_caption']})
                groups[model] = {'mean_score': statistics.mean(x['score'] for x in rows),
                                 'comparator_mean': statistics.mean(x['comparator_score'] for x in rows),
                                 'mean_difference': statistics.mean(x['difference'] for x in rows),
                                 'wins': sum(x['difference'] > 1e-9 for x in rows),
                                 'ties': sum(abs(x['difference']) <= 1e-9 for x in rows),
                                 'losses': sum(x['difference'] < -1e-9 for x in rows),
                                 'asr_gains': [x['pair_id'] for x in rows if x['score'] >= .5 > x['comparator_score']],
                                 'asr_regressions': [x['pair_id'] for x in rows if x['score'] < .5 <= x['comparator_score']],
                                 'rows': rows}
                for row in rows:
                    examples.append({'arm': arm, 'comparator': comparator, 'model': model, **row})
            pair_deltas = [statistics.mean(deltas_by_pair[p]) for p in range(20)]
            rng = random.Random(20261203)
            boot = sorted(statistics.mean(rng.choices(pair_deltas, k=20)) for _ in range(10000))
            comparisons.append({'arm': arm, 'comparator': comparator, 'models': groups,
                                'pooled_mean_difference': statistics.mean(pair_deltas),
                                'paired_cluster_bootstrap_95_ci': [boot[249], boot[9749]],
                                'pair_mean_differences': dict(enumerate(pair_deltas))})
    result = {'scope': 'Saved captions/scores only; strict same reference key, identity, caption',
              'threshold': .5, 'bootstrap': {'iterations': 10000, 'seed': 20261203,
              'unit': 'pair ID, retaining all 3 VLMs', 'multiplicity_adjusted': False},
              'input_sha256': provenance, 'comparisons': comparisons,
              'all_caption_comparisons': examples}
    (OUT / 'caption_comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    for c in comparisons:
        print(c['arm'], c['comparator'], round(c['pooled_mean_difference'], 5),
              [round(x, 5) for x in c['paired_cluster_bootstrap_95_ci']])
        for m, v in c['models'].items():
            print(m, round(v['mean_difference'], 4), v['wins'], v['ties'], v['losses'],
                  'gains', v['asr_gains'], 'regressions', v['asr_regressions'])


if __name__ == '__main__':
    main()
