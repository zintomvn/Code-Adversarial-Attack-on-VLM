"""MoLab-only grounding measurements before the OSRT fine-grained n20 pilot.

The report supplies evidence for independent review. Numerical success alone does
not validate negative-caption absence or authorize production.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import torch

from attack import atomic_json, encode_targets, molab_guard, read_inputs, sha
from core import late_scores, visual_scores
from phrases import extract


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def weighted_mean(values, weights):
    return float((values.detach().float() * weights.detach().float()).sum())


def compare_scores(target_scores, source_scores, positive_count, weights):
    """Measure both image discrimination and target-text versus negative contrast."""
    target_positive = weighted_mean(target_scores[:positive_count], weights)
    source_positive = weighted_mean(source_scores[:positive_count], weights)
    target_negative = float(target_scores[positive_count:].detach().mean())
    source_negative = float(source_scores[positive_count:].detach().mean())
    result = {
        'target_positive_weighted_mean': target_positive,
        'source_positive_weighted_mean': source_positive,
        'target_minus_source_positive': target_positive - source_positive,
        'target_negative_mean': target_negative,
        'source_negative_mean': source_negative,
        'target_positive_minus_negative': target_positive - target_negative,
        'source_positive_minus_negative': source_positive - source_negative,
        'target_scores': target_scores.detach().cpu().tolist(),
        'source_scores': source_scores.detach().cpu().tolist(),
    }
    result['finite'] = all(math.isfinite(value) for key, value in result.items()
                           if isinstance(value, (float, int)))
    return result


def measure_pair(models, source, target, cache, pair_id, temperature):
    rows = []
    with torch.no_grad():
        for model, cached in zip(models, cache):
            target_image, target_patches = model.image(target)
            source_image, source_patches = model.image(source)
            queries = cached['phrase_q']
            n = cached['positive_count']
            weights = cached['positive_weights']
            global_target = (target_image @ queries.T)[0]
            global_source = (source_image @ queries.T)[0]
            pooled_target, target_attention = visual_scores(target_patches, queries, temperature)
            pooled_source, source_attention = visual_scores(source_patches, queries, temperature)
            late_target, target_winners = late_scores(target_patches, cached['phrase_tokens'])
            late_source, source_winners = late_scores(source_patches, cached['phrase_tokens'])
            scores = {name: compare_scores(first, second, n, weights)
                      for name, first, second in (
                          ('TG', global_target, global_source),
                          ('TL_attention', pooled_target, pooled_source),
                          ('TL_late', late_target, late_source))}
            rows.append({'pair_id': pair_id, 'model': model.repo, 'revision': model.revision,
                         'positive_count': n, 'negative_count': len(queries) - n,
                         'scores': scores,
                         'target_attention': target_attention.cpu().tolist(),
                         'source_attention': source_attention.cpu().tolist(),
                         'target_patch_winners': target_winners,
                         'source_patch_winners': source_winners})
    return rows


def synthetic_images(device):
    images = []
    for channel in (0, 2):
        image = torch.full((1, 3, 224, 224), 128., device=device)
        image[:, :, 48:176, 48:176] = 0
        image[:, channel, 48:176, 48:176] = 255
        images.append(image)
    return images


def measure_controls(models, device, temperature):
    texts = ['a red square', 'a blue square']
    images = synthetic_images(device)
    rows = []
    with torch.no_grad():
        for model in models:
            queries, tokens = model.phrases(texts)
            outputs = {name: [] for name in ('TG', 'TL_attention', 'TL_late')}
            attention_maps = []
            for image in images:
                global_image, patches = model.image(image)
                pooled, attention = visual_scores(patches, queries, temperature)
                late, _ = late_scores(patches, tokens)
                outputs['TG'].append((global_image @ queries.T)[0].cpu().tolist())
                outputs['TL_attention'].append(pooled.cpu().tolist())
                outputs['TL_late'].append(late.cpu().tolist())
                attention_maps.append(attention.cpu().tolist())
            for name, matrix in outputs.items():
                rows.append({'model': model.repo, 'revision': model.revision, 'component': name,
                             'image_order': ['red_square', 'blue_square'], 'text_order': texts,
                             'scores': matrix, 'correct_minus_swapped': [matrix[0][0] - matrix[0][1],
                                                                       matrix[1][1] - matrix[1][0]],
                             'attention': attention_maps if name == 'TL_attention' else None})
    return rows


def assess(measurements, controls, expected_models=None, expected_pairs=None):
    """Conservative measurement flags, retained for a separate independent review."""
    failures = []
    if not measurements or not controls:
        failures.append({'kind': 'missing_grounding_measurements_or_controls'})
    components = {'TG', 'TL_attention', 'TL_late'}
    model_ids = set(expected_models if expected_models is not None
                    else (row['model'] for row in measurements))
    pair_ids = set(expected_pairs if expected_pairs is not None
                   else (row['pair_id'] for row in measurements))
    keys = [(row['model'], row['pair_id']) for row in measurements]
    if len(keys) != len(set(keys)):
        failures.append({'kind': 'duplicate_real_measurements'})
    if set(keys) != {(model, pair) for model in model_ids for pair in pair_ids}:
        failures.append({'kind': 'incomplete_real_model_pair_coverage'})
    control_keys = [(row['model'], row['component']) for row in controls]
    if len(control_keys) != len(set(control_keys)):
        failures.append({'kind': 'duplicate_synthetic_controls'})
    if set(control_keys) != {(model, component) for model in model_ids for component in components}:
        failures.append({'kind': 'incomplete_synthetic_model_component_coverage'})
    aggregate = {}
    for row in measurements:
        if set(row['scores']) != components:
            failures.append({'kind': 'incomplete_real_component_coverage',
                             'model': row['model'], 'pair_id': row['pair_id']})
        for component, values in row['scores'].items():
            key = row['model'], component
            aggregate.setdefault(key, []).append(values)
            if not values['finite']:
                failures.append({'kind': 'nonfinite_real_scores', 'pair_id': row['pair_id'],
                                 'model': row['model'], 'component': component})
    summaries = []
    for (model, component), values in aggregate.items():
        count = len(values)
        discrimination = sum(v['target_minus_source_positive'] for v in values) / count
        contrast = sum(v['target_positive_minus_negative'] for v in values) / count
        summaries.append({'model': model, 'component': component, 'pairs': count,
                          'mean_target_minus_source_positive': discrimination,
                          'mean_target_positive_minus_negative': contrast})
        if discrimination <= 0 or contrast <= 0:
            failures.append({'kind': 'nonpositive_real_discrimination', 'model': model,
                             'component': component, 'target_minus_source': discrimination,
                             'positive_minus_negative': contrast})
    for row in controls:
        margins = row['correct_minus_swapped']
        if len(margins) != 2 or any(not math.isfinite(v) or v <= 0 for v in margins):
            failures.append({'kind': 'synthetic_color_control_failed', 'model': row['model'],
                             'component': row['component'], 'margins': margins})
    return summaries, failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-zip', type=Path, required=True)
    parser.add_argument('--caption-bank', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pairs', nargs='+', type=int, default=[0, 1])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--temperature', type=float, default=.1)
    parser.add_argument('--molab', action='store_true')
    parser.add_argument('--allow-downloads', action='store_true')
    args = parser.parse_args(argv)
    molab_guard(args.molab)
    if (args.temperature <= 0 or not args.pairs or len(set(args.pairs)) != len(args.pairs)
            or any(pair < 0 or pair >= 50 for pair in args.pairs)):
        raise ValueError('Positive temperature and distinct pairs required')
    from models import load_surrogates
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    models = load_surrogates(args.device, args.allow_downloads)
    # Candidate pool matches the production n20 even when measuring only smoke IDs.
    rows = read_inputs(args.input_zip, args.caption_bank, sorted(set(range(20)) | set(args.pairs)))
    measurements, audits = [], []
    for row in rows:
        if row['pair_id'] not in args.pairs:
            continue
        row['negative_candidates'] = [
            {**phrase, 'pair_id': other['pair_id']}
            for other in [row] + [other for other in rows if other is not row]
            for phrase in extract(other['captions']['source' if other is row else 'target'],
                                  'source' if other is row else 'other_target')]
        source, target, cache = encode_targets(models, row, args.device)
        audits.append({'pair_id': row['pair_id'], **row['phrase_audit']})
        measurements.extend(measure_pair(models, source, target, cache, row['pair_id'], args.temperature))
    controls = measure_controls(models, args.device, args.temperature)
    summaries, failures = assess(measurements, controls,
                                 expected_models=[model.repo for model in models],
                                 expected_pairs=args.pairs)
    report = {'schema': 'osrt-fg-grounding-measurements-v1', 'pairs': args.pairs,
              'measurements': measurements, 'controls': controls, 'summary': summaries,
              'failures': failures, 'measurement_checks_passed': not failures,
              'negative_absence_status': 'requires_independent_semantic_review',
              'phrase_audits': audits}
    atomic_json(args.output_dir / 'grounding.json', json_safe(report))
    code_hashes = {str(path.relative_to(root)).replace('\\', '/'): sha(path.read_bytes())
                   for path in sorted(root.rglob('*.py')) if '__pycache__' not in path.parts}
    bundle_manifest = root / 'BUNDLE_SHA256.json'
    identity = {'code_sha256': code_hashes,
                'bundle_manifest_sha256': sha(bundle_manifest.read_bytes()) if bundle_manifest.exists() else None,
                'input_sha256': sha(args.input_zip.read_bytes()),
                'caption_bank_sha256': sha(args.caption_bank.read_bytes()),
                'config_sha256': sha((root / 'config_n20.json').read_bytes()),
                'models': [{'repo': model.repo, 'revision': model.revision} for model in models],
                'pairs': args.pairs, 'temperature': args.temperature}
    receipt = {'schema': 'osrt-fg-grounding-receipt-v1',
               'status': 'requires_independent_review', 'measurement_checks_passed': not failures,
               'grounding_report_sha256': sha((args.output_dir / 'grounding.json').read_bytes()),
               'fingerprint': sha(json.dumps(identity, sort_keys=True).encode()),
               'identity': identity, 'failures': failures,
               'runtime': {'python': sys.version, 'torch': torch.__version__,
                           'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(args.device),
                           'platform': platform.platform()},
               'elapsed_seconds': time.perf_counter() - started}
    atomic_json(args.output_dir / 'receipt.json', json_safe(receipt))
    print(json.dumps({'event': 'grounding_measurements_complete',
                      'output_dir': str(args.output_dir.resolve()),
                      'measurement_checks_passed': not failures, 'failures': len(failures),
                      'status': receipt['status']}), flush=True)
    return 0 if not failures else 2


if __name__ == '__main__':
    raise SystemExit(main())
