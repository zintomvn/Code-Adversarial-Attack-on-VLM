"""CPU-only audit of existing Exp12-14 artifacts; no model imports or execution."""
import hashlib
import importlib.util
import json
import math
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = Path('C:/Users/Mario/Documents/ResearchReports/osrt_exp12_14_20261203/raw_results')
OUT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


source_paths = [
    'src/exp/exp1_osrt_no_ot/attack.py',
    'src/exp/exp1_osrt_no_ot/models.py',
    'src/exp/exp1_osrt_no_ot/vendor/historical_ladder.py',
    'src/exp/exp12_calibrated_alignment/attack.py',
    'src/exp/exp12_calibrated_alignment/models.py',
    'src/exp/exp12_calibrated_alignment/core.py',
    'src/exp/exp12_calibrated_alignment/calibrated_loss.py',
    'src/exp/exp12_calibrated_alignment/pixel_diagnostics.py',
    'src/exp/exp12_calibrated_alignment/vendor/historical_ladder.py',
    'src/exp/exp12_calibrated_alignment/vendor/eval_protocol_v32.py',
    'src/exp/exp12_calibrated_alignment/evaluation.py',
]
result = {
    'scope': 'Existing source and locally exported artifacts only; no model/notebook execution',
    'raw_archive_sha256': 'cd3e1b86a3806c2ec9a30c2aec8cc1ce701bbdbd09334213930fd7d43c7e38d2',
    'sources': {p: sha(REPO / p) for p in source_paths},
    'log_files': {},
    'trajectories': {},
    'events': {},
    'runtime_transformers_version_recorded': False,
}
spec = importlib.util.spec_from_file_location('audit_historical_sampler', REPO / source_paths[8])
sampler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampler)
result['actual_augmentation_base_seed'] = sampler.SEED
result['recorded_protocol_seeds'] = {p.parent.name: json.loads(p.read_text())['seed'] for p in (RAW / 'production').glob('*/protocol.json')}
patterns = {
    'legacy_processor_kwargs': r'Kwargs passed to `processor\.__call__` have to be in `processor_kwargs`',
    'bnb_slow_kernel': r'inner dimension .*not aligned.*falling back to slower implementation',
    'untied_checkpoint_weights': r'tied weights mapping.*NOT tie them',
    'traceback': r'Traceback \(most recent call last\)',
    'fatal_exception': r'(?:RuntimeError|ValueError|FloatingPointError|OutOfMemoryError):',
    'cuda_oom': r'CUDA out of memory',
    'ignored_argument_warning': r'not a valid argument.*will be ignored',
}
for path in sorted(RAW.rglob('*.log')):
    content = path.read_text(encoding='utf-8', errors='replace')
    counts = {name: len(re.findall(pattern, content, re.I)) for name, pattern in patterns.items()}
    matches = []
    for number, line in enumerate(content.splitlines(), 1):
        kinds = [name for name, pattern in patterns.items() if re.search(pattern, line, re.I)]
        if kinds:
            matches.append({'line': number, 'kinds': kinds, 'text': line[:600]})
    result['log_files'][path.relative_to(RAW).as_posix()] = {
        'sha256': sha(path), 'counts': counts, 'matches': matches,
    }


def nonfinite(value):
    if isinstance(value, float):
        return int(not math.isfinite(value))
    if isinstance(value, dict):
        return sum(nonfinite(v) for v in value.values())
    if isinstance(value, list):
        return sum(nonfinite(v) for v in value)
    return 0


for path in sorted((RAW / 'production').glob('*/*/*/trajectory.jsonl')):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    arm = rows[0]['arm']
    group = result['trajectories'].setdefault(arm, {
        'pairs': 0, 'rows': 0, 'nonfinite_numeric_values': 0,
        'different_adv_boxes_within_a_step': 0, 'different_target_boxes_within_a_step': 0,
        'source_box_mismatch_e1_seed': 0, 'late_image_out_of_range_fractions': [],
        'target_box_mismatch_e1_seed': 0,
    })
    group['pairs'] += 1
    group['rows'] += len(rows)
    group['nonfinite_numeric_values'] += nonfinite(rows)
    for row in rows:
        step = row['step'] - 1
        expected_adv = [step, *sampler.crop_rectangle(row['pair_id'], step, 'adv')]
        expected_target = [step, *sampler.crop_rectangle(row['pair_id'], step, 'target')]
        group['source_box_mismatch_e1_seed'] += int(any(view['source_box'] != expected_adv for view in row['views']))
        group['target_box_mismatch_e1_seed'] += int(any(view['target_box'] != expected_target for view in row['views']))
        group['different_adv_boxes_within_a_step'] += int(len({tuple(v['source_box']) for v in row['views']}) != 1)
        group['different_target_boxes_within_a_step'] += int(len({tuple(v['target_box']) for v in row['views']}) != 1)
    group['late_image_out_of_range_fractions'].append(rows[-1]['coordinate_diagnostics']['image_out_of_range_fraction_before'])
for group in result['trajectories'].values():
    values = group.pop('late_image_out_of_range_fractions')
    group['final_preupdate_latent_image_out_of_range_mean'] = sum(values) / len(values)
    group['final_preupdate_latent_image_out_of_range_max'] = max(values)

for path in sorted((RAW / 'evaluation').rglob('*.jsonl')):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    counts = Counter(str(row.get('event', '')) for row in rows)
    failures = [row for row in rows if row.get('status') == 'error' or re.search(r'error|fail|exception|retry', str(row.get('event', '')), re.I)]
    result['events'][path.relative_to(RAW).as_posix()] = {
        'sha256': sha(path), 'counts': dict(counts), 'failure_or_retry_events': failures,
    }
result['warning_totals'] = {name: sum(x['counts'][name] for x in result['log_files'].values()) for name in patterns}
result['total_trajectory_rows'] = sum(x['rows'] for x in result['trajectories'].values())
result['total_nonfinite_numeric_values'] = sum(x['nonfinite_numeric_values'] for x in result['trajectories'].values())
result['total_failure_or_retry_events'] = sum(len(x['failure_or_retry_events']) for x in result['events'].values())
result['checkpoint_persistence_status'] = json.loads((RAW / 'persistence_status.json').read_text())
(OUT / 'source_error_audit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps({k: result[k] for k in ('warning_totals', 'total_trajectory_rows', 'total_nonfinite_numeric_values', 'total_failure_or_retry_events', 'trajectories')}, indent=2))
