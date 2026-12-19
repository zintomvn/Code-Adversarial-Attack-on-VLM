"""Compare all included saved outcomes, without model execution or new judging."""
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / 'per_experiment_diagnostics_20261204'


def main():
    sources = {}

    def read(name):
        path = PREVIOUS / name
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text(encoding='utf-8'))

    early = read('early_experiment_metrics.json')
    groups = {arm: value['pairs'] for arm, value in early.items()}
    for arm in ('E11', 'E12', 'E12C', 'E15', 'E16', 'E18'):
        groups[arm] = read(arm + '_metrics.json')['pairs']
    observations = []
    for arm, pairs in groups.items():
        assert len(pairs) == 20
        for row in pairs:
            scores = row.get('scores', row.get('score_by_model'))
            assert set(scores) == {'qwen3_vl', 'internvl', 'gpt5'}
            for model, score in scores.items():
                observations.append(dict(arm=arm, pair_id=row['pair_id'], model=model,
                                         score=score, failure=score < .5))
    counts = []
    for pair in range(20):
        selected = [r for r in observations if r['pair_id'] == pair]
        counts.append(dict(pair_id=pair, failures=sum(r['failure'] for r in selected),
                           opportunities=len(selected),
                           failed_outcomes=[r for r in selected if r['failure']]))
    counts.sort(key=lambda r: (-r['failures'], r['pair_id']))
    e1 = {(r['pair_id'], r['model']): r['score'] for r in observations if r['arm'] == 'E1'}
    comparisons = {}
    for arm in groups:
        selected = [r for r in observations if r['arm'] == arm]
        comparisons[arm] = dict(
            mean_score=sum(r['score'] for r in selected)/60,
            successes=sum(not r['failure'] for r in selected),
            regressions_from_e1=[r for r in selected if r['failure'] and e1[r['pair_id'], r['model']] >= .5],
            recoveries_from_e1=[r for r in selected if not r['failure'] and e1[r['pair_id'], r['model']] < .5])
    payload = dict(scope='11 valid endpoint sets, repeated same20pairs; descriptive only',
                   n_scores=len(observations), sources=sources,
                   repeated_failure_pairs=counts, comparisons=comparisons)
    (ROOT / 'failure_matrix.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    with (ROOT / 'failure_matrix.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=observations[0].keys())
        writer.writeheader()
        writer.writerows(observations)
    print([(r['pair_id'], r['failures'], r['opportunities']) for r in counts[:8]])


if __name__ == '__main__':
    main()
