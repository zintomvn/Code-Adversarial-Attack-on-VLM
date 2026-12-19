"""Build reference_long_pairs01.json: the stored final D of pairs 0 and 1 (arm E27C_10V_ERT) with the source file and sha256 of each
value, and the pre-registered tier bands (local, CPU, read-only on the stored outputs; no model, no network).

Sources looked at (same arm, same code, 300 steps): Exp31 baseline receipts (reference_e27c.json carries the same values),
Exp28 ERT receipts, Exp27 E27C_10V_ERT receipts.  Exp27 receipts exist only for pairs 20-59, so pairs 0 and 1 have two stored
runs each (Exp28 and Exp31); nothing is invented for a missing run.  Each value is re-read from its receipt here and checked
against reference_e27c.json (final_D_runs) and, for Exp31, against step 300 of the stored trajectory.

Run from the repository root:  python reports/orert_refactor_20261217/molab_control/build_long_reference.py
"""
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
REFERENCE = REPO / 'reports/orert_refactor_20261217/molab/reference_e27c.json'
E31 = REPO / 'outputs/exp31_ert200_tune100_20261214/results/baseline_0000_0199/pairs'
E28 = REPO / 'outputs/exp28_head2head_20261212/ert_mpc_reduced_export/receipts/ERT'
E27 = REPO / 'outputs/exp27_ert_transfer_20261212/final_summary/receipts/E27C_10V_ERT'
OUT = HERE / 'reference_long_pairs01.json'
PAIRS = (0, 1)
PASS_REL, BORDERLINE_REL = 0.0185, 0.058       # must equal compare_control.TIER_PASS_REL / TIER_BORDERLINE_REL


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path):
    return str(Path(path).resolve().relative_to(REPO)).replace('\\', '/')


def main():
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    document = {'schema': 'orert-reference-long-pairs01-v1', 'arm': 'E27C_10V_ERT', 'steps': 300,
                'objective': 'Stored final surrogate distance D (step 300) of pairs 0 and 1, to judge whether a fresh MoLab run of the '
                             'old and of the new code lands inside the spread of the stored reruns. D is not a VLM score.',
                'preregistered_thresholds': {'PASS_relative_margin': PASS_REL, 'BORDERLINE_relative_margin': BORDERLINE_REL,
                                             'origin': 'median and p90 of the relative Exp28-vs-Exp31 rerun spread over pairs 0-99 '
                                                       '(reference_e27c.json rerun_spread_exp28_vs_exp31_pairs_0_99)'},
                'pairs': {}}
    spread = reference['rerun_spread_exp28_vs_exp31_pairs_0_99']
    assert abs(spread['median_relative'] - PASS_REL) < 5e-5 and abs(spread['p90_relative'] - BORDERLINE_REL) < 5e-4, spread
    for pair in PAIRS:
        runs = []
        for run, folder, name in (('exp31_baseline', E31 / f'{pair:04d}', 'receipt.json'), ('exp28_ert', E28, f'{pair:04d}.json'),
                                  ('exp27_e27c', E27, f'{pair:04d}.json')):
            path = folder / name
            if not path.exists():
                runs_missing = document['pairs'].setdefault(str(pair), {}).setdefault('not_found', [])
                runs_missing.append({'run': run, 'looked_at': rel(path) if path.parent.exists() else rel(folder) + '/' + name})
                continue
            info = json.loads(path.read_text(encoding='utf-8'))
            if info.get('status') != 'complete' or info.get('steps') != 300 or info.get('arm') != 'E27C_10V_ERT':
                raise SystemExit(f'{path}: not a complete 300-step E27C_10V_ERT receipt')
            runs.append({'run': run, 'D': info['final_distance'], 'source': {'path': rel(path), 'sha256': sha(path)},
                         'linf_pixel': info['linf_pixel'], 'quantized_linf': info['quantized_linf']})
        stored = {r['run']: r['D'] for r in reference['pairs'][str(pair)]['final_D_runs']}
        for run in runs:
            if stored.get(run['run']) != run['D']:
                raise SystemExit(f'pair {pair} {run["run"]}: receipt D differs from reference_e27c.json')
        if reference['pairs'][str(pair)]['steps']['300']['D'] != next(r['D'] for r in runs if r['run'] == 'exp31_baseline'):
            raise SystemExit(f'pair {pair}: Exp31 trajectory step 300 differs from its receipt')
        values = [r['D'] for r in runs]
        entry = document['pairs'].setdefault(str(pair), {})
        entry.update(runs=runs, lo=min(values), hi=max(values),
                     pass_band=[min(values) * (1 - PASS_REL), max(values) * (1 + PASS_REL)],
                     borderline_band=[min(values) * (1 - BORDERLINE_REL), max(values) * (1 + BORDERLINE_REL)],
                     relative_spread=(max(values) - min(values)) / (sum(values) / len(values)),
                     trajectory_source={'path': reference['pairs'][str(pair)]['steps_source']['path'],
                                        'sha256': reference['pairs'][str(pair)]['steps_source']['sha256'],
                                        'step_300_D': reference['pairs'][str(pair)]['steps']['300']['D']})
    OUT.write_text(json.dumps(document, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(OUT, sha(OUT))
    for pair, entry in document['pairs'].items():
        print(pair, [(r['run'], r['D'], r['source']['path']) for r in entry['runs']], entry['pass_band'], entry['borderline_band'],
              entry.get('not_found'))


if __name__ == '__main__':
    main()
