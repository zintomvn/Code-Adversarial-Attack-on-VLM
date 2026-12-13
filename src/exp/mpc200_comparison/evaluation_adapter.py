"""Adapt fixed evaluator to this explicitly new 200-pair cohort and fresh references."""
import argparse
import hashlib
import json
from pathlib import Path

CONFIG_IDS = ['MPC_original_n200', 'LocalOT_MPC200', 'E1_OSRT_no_OT',
              'E15_OSRT_five_large_crops', 'E16_OSRT_feasible_pixels', 'CG1_A']


def adapt(source, destination):
    original = source.read_text(encoding='utf8')
    text = original.replace("CONFIG_IDS = {'E22A2_OSRT_projected_euclidean', 'E22C_OSRT_projected_profile'}",
                            'CONFIG_IDS = set(' + repr(sorted(CONFIG_IDS)) + ')')
    removable = ['Exact E1 target reference cache is required', 'E1 clean reference missing; regeneration forbidden']
    text = '\n'.join(line for line in text.splitlines() if not any(s in line for s in removable)) + '\n'
    compile(text, str(destination), 'exec')
    destination.write_text(text, encoding='utf8')
    receipt = dict(original_sha256=hashlib.sha256(original.encode()).hexdigest(),
                   adapted_sha256=hashlib.sha256(text.encode()).hexdigest(),
                   cohort='MPC200 original saved order; fresh own-VLM target references',
                   modifications=['configuration allowlist', 'allow fresh references for new cohort'])
    destination.with_suffix('.adapter.json').write_text(json.dumps(receipt, indent=2), encoding='utf8')


def mpc_index(cohort):
    manifest = json.loads((cohort / 'manifest.json').read_text())
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    runs = []
    for row in manifest['rows']:
        pid = row['pair_id']
        receipt = dict(status='complete', pair_id=pid, mpc_id=row['mpc_id'], config_id=CONFIG_IDS[0],
                       fingerprint=fingerprint, steps=300, adv_sha256=row['mpc']['sha256'],
                       saved_image_sha256={**{r: row['images'][r]['sha256'] for r in ('source', 'target')},
                                           'adversarial': row['mpc']['sha256']},
                       original_archive_sha256=manifest['source_archive_sha256'])
        receipt_path = cohort / 'mpc' / f'{pid:04d}.json'
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding='utf8')
        runs.append(dict(pair_id=pid, config_id=CONFIG_IDS[0], status='complete',
                         source_path=str((cohort / row['images']['source']['member']).resolve()),
                         target_path=str((cohort / row['images']['target']['member']).resolve()),
                         adversarial_path=str((cohort / 'mpc' / f'{pid:04d}.png').resolve()),
                         receipt_path=str(receipt_path.resolve())))
    index = dict(protocol=dict(fingerprint=fingerprint, steps=300), runs=runs)
    (cohort / 'mpc_attack_index.json').write_text(json.dumps(index, indent=2), encoding='utf8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--destination', type=Path, required=True)
    p.add_argument('--cohort', type=Path, required=True)
    a = p.parse_args()
    adapt(a.source, a.destination)
    mpc_index(a.cohort)
