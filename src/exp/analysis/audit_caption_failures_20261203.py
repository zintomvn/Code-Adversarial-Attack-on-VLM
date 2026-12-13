"""Read saved captions/scores only; no model execution."""
import json
from pathlib import Path

ROOT = Path('C:/Users/Mario/Documents/ResearchReports/osrt_exp12_14_20261203/raw_results')
OUT = Path('reports/gradient_embedding_research_20261203')
ARMS = ('E12_OSRT_target_calibrated_text', 'E12C_OSRT_image_attraction_control',
        'E13_OSRT_half_step_600', 'E14_OSRT_unit_step_600')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    fixed = {}
    for model in ('qwen3_vl', 'internvl', 'gpt5'):
        for row in read(ROOT / 'fixed_e1_evaluation_cache' / model / 'rows.json'):
            fixed[(row['config_id'], model, row['pair_id'])] = row['score']
    result = {}
    for arm in ARMS:
        failures = []
        changes = []
        rows = [r for r in read(ROOT / 'evaluation' / arm / 'rows.json')
                if r['config_id'] == arm]
        for row in rows:
            model, pair = row['model'], row['pair_id']
            prior = next(v for (a, m, p), v in fixed.items()
                         if m == model and p == pair and a != 'LocalOT_historical')
            changes.append(row['score'] - prior)
            if row['score'] < .5:
                captions = read(ROOT / 'evaluation' / arm / model / 'captions.json')
                failures.append(dict(pair_id=pair, model=model, score=row['score'],
                    exp1_score=prior,
                    reference=captions[row['reference']]['caption'],
                    candidate=captions[row['candidate']]['caption']))
        result[arm] = dict(n=len(rows), failures=failures,
            compared_to_exp1=dict(wins=sum(v > 1e-9 for v in changes),
                ties=sum(abs(v) <= 1e-9 for v in changes),
                losses=sum(v < -1e-9 for v in changes),
                mean_difference=sum(changes) / len(changes)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'caption_failure_audit.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for arm, value in result.items():
        print(arm, value['compared_to_exp1'])


if __name__ == '__main__':
    main()
