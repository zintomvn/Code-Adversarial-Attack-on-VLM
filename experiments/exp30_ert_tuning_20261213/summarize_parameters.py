"""Surrogate-only endpoint readout; reports paired D and separate E/R, no selection claim."""
import argparse
import json
import statistics
import hashlib
from pathlib import Path

from pilot_parameters import ARM, CONFIGS, PAIRS


def summarize(root, steps):
    rows = []
    for config in CONFIGS:
        for receipt in sorted((root/config/f'steps{steps}'/ARM).glob('*/receipt.json')):
            item = json.loads(receipt.read_bytes())
            if item.get('status') != 'complete' or item.get('steps') != steps:
                continue
            lines = [json.loads(line) for line in (receipt.parent/'trajectory.jsonl').read_text().splitlines()]
            if len(lines) != steps or lines[-1]['step'] != steps:
                raise ValueError(f'Incomplete trajectory {receipt}')
            final = lines[-1]
            if hashlib.sha256((receipt.parent/'adv.png').read_bytes()).hexdigest() != item['adv_sha256']:
                raise ValueError(f'PNG digest mismatch {receipt}')
            if final['linf'] > 16 or final['fixed_panel'].get('panel_D') is None:
                raise ValueError(f'Invalid endpoint {receipt}')
            er = final['er_panel']
            rows.append(dict(config=config, pair_id=item['pair_id'], panel_D=final['fixed_panel']['panel_D'],
                             entity_cos=statistics.mean(er['entity_cos']) if er['entity_cos'] else None,
                             edge_cos=statistics.mean(er['edge_cos']) if er['edge_cos'] else None,
                             adv_sha256=item['adv_sha256']))
    plain = {r['pair_id']: r for r in rows if r['config'] == 'baseline'}
    for row in rows:
        row['paired_delta_D_vs_baseline'] = (row['panel_D']-plain[row['pair_id']]['panel_D']
                                          if row['pair_id'] in plain else None)
    complete = steps == 50 and {(r['config'], r['pair_id']) for r in rows} == {
        (config, pair) for config in CONFIGS for pair in PAIRS}
    ranking = []
    if complete:
        for config in CONFIGS:
            group = [r for r in rows if r['config'] == config]
            ranking.append(dict(config=config, mean_panel_D=statistics.mean(r['panel_D'] for r in group),
                                mean_entity_cos=statistics.mean(r['entity_cos'] for r in group),
                                mean_edge_cos=statistics.mean(r['edge_cos'] for r in group)))
        ranking.sort(key=lambda r: (r['mean_panel_D'], r['config']))
        for rank, row in enumerate(ranking, 1):
            row['rank'] = rank
            for control in ('baseline',):
                reference = next(r for r in ranking if r['config'] == control)
                row[f'delta_D_vs_{control}'] = row['mean_panel_D']-reference['mean_panel_D']
    value = dict(schema='exp30-parameters-screen-v1', steps=steps, rows=rows, complete_dev_grid=complete,
                 ranking=ranking, provisional=not complete,
                 note='50-step dev screen only; no held-out, victim, AvgSim or ASR claims')
    (root/f'screen_steps{steps}.json').write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--steps', type=int, choices=(3, 50), required=True)
    args = parser.parse_args()
    summarize(args.run_root, args.steps)
