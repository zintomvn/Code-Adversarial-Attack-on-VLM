"""Infer fixed target image/text cosines from E11 scalar logs; no models."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--production', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pairs = []
    for path in sorted(args.production.rglob('trajectory.jsonl')):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        if len(rows) != 300:
            raise ValueError('Expected full 300-step trace')
        x = np.array([[(.6*i+.4*t)/3 for i, t in zip(
            row['post_full_image_target_cosines'], row['post_full_image_text_cosines'])]
            for row in rows])
        y = np.array([1-row['fixed_distance_after'] for row in rows])
        q, _, rank, _ = np.linalg.lstsq(x[:200], y[:200], rcond=None)
        q2 = np.linalg.lstsq(x[100:], y[100:], rcond=None)[0]
        if rank != 3 or not np.all((q >= 1) & (q <= 5)):
            raise ValueError('Unidentified or physically invalid fusion coefficients')
        rho = (q**-2-.52)/.48
        rho2 = (q2**-2-.52)/.48
        pairs.append(dict(pair=rows[0]['pair_id'], trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            condition_number=float(np.linalg.cond(x[:200])), rank=int(rank),
            validation_max_residual=float(abs(x[200:]@q-y[200:]).max()),
            fold_q_difference=float(abs(q-q2).max()), fold_rho_difference=float(abs(rho-rho2).max()),
            q=q.tolist(), target_image_text_cosines=rho.tolist()))
    if len(pairs) != 20:
        raise ValueError('Expected 20 E11 pairs')
    result = dict(method='Algebraic fusion inverse; first200 fit, last100 validation, alternate last200 fit. Approximate inferred cosines, not raw feature measurements.',
        equation='1-D = sum_m[(.6 image_cos_m+.4 text_cos_m)/3 * q_m]; rho_m=(q_m^-2-.52)/.48',
        limitations='Float32 log noise and collinearity affect coefficient precision. No covariance, anisotropy or causal transfer claim.',
        pairs=pairs, rho_mean=float(np.mean([p['target_image_text_cosines'] for p in pairs])),
        rho_min=float(np.min([p['target_image_text_cosines'] for p in pairs])),
        rho_max=float(np.max([p['target_image_text_cosines'] for p in pairs])),
        max_validation_residual=max(p['validation_max_residual'] for p in pairs),
        max_condition_number=max(p['condition_number'] for p in pairs),
        max_fold_q_difference=max(p['fold_q_difference'] for p in pairs),
        max_fold_rho_difference=max(p['fold_rho_difference'] for p in pairs),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('pairs',)}))


if __name__ == '__main__':
    main()
