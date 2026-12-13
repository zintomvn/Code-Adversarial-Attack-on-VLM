"""Resume caption/judge evaluation of OSRT fine-grained n20, on MoLab only.

CaptionGenerator and GPTScorer are loaded from the repository's frozen v3.2
evaluation protocol. No model or API client is instantiated by importing this file.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import math
import mimetypes
import os
from pathlib import Path
import platform
import sys
import random
import statistics
import threading
import time
from types import SimpleNamespace
from zipfile import ZipFile


PROMPT = 'Describe this image in one concise sentence, no longer than 20 words.'
MODEL_SETTINGS = {
    'qwen3_vl': {'provider': 'huggingface', 'model_id': 'Qwen/Qwen3-VL-8B-Instruct',
                 'revision': '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b', 'quantization': 'nf4'},
    'internvl': {'provider': 'huggingface', 'model_id': 'OpenGVLab/InternVL3-8B-hf',
                'revision': '259a3b64a14623c0ec91a045cb43f7c5af5fa6af', 'quantization': 'nf4'},
    'gpt5': {'provider': 'openai', 'model_id': 'gpt-5-2025-08-07',
             'revision': 'gpt-5-2025-08-07', 'quantization': 'none'},
}
CONFIG_IDS = {'E15_OSRT_five_large_crops','E16_OSRT_feasible_pixels','E18_OSRT_mild_photos'}
JUDGE_MODEL = 'gpt-4o-mini'
BASELINE_ID = 'LocalOT_historical'


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False).encode('utf-8')).hexdigest()


def sha_file(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.tmp')
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                       encoding='utf-8')
    partial.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def event(path, name, **details):
    row = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'event': name, **details}
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def validate_score(score):
    if isinstance(score, bool) or not isinstance(score, (float, int)):
        raise ValueError('Judge score is not a number')
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Judge score must be finite in [0,1]')
    return float(score)


def validate_images(run, receipt, hashes):
    from PIL import Image
    if receipt.get('adv_sha256') != hashes['adversarial']:
        raise ValueError('Saved adversarial PNG does not match its attack receipt')
    saved_hashes = receipt.get('saved_image_sha256', {})
    pixels = {}
    for role in ('source', 'target', 'adversarial'):
        if role in saved_hashes and saved_hashes[role] != hashes[role]:
            raise ValueError(f'Saved {role} PNG does not match its receipt')
        with Image.open(run[f'{role}_path']) as image:
            if (image.format, image.mode, image.size) != ('PNG', 'RGB', (224, 224)):
                raise ValueError(f'{role} must be an RGB 224x224 PNG')
            pixels[role] = image.tobytes()
        rgb_hash = receipt.get('input_rgb_sha256', {}).get(role)
        if rgb_hash is not None and hashlib.sha256(pixels[role]).hexdigest() != rgb_hash:
            raise ValueError(f'{role} clean RGB bytes do not match attack input')
    saved_linf = max(abs(first - second) for first, second in zip(pixels['source'], pixels['adversarial']))
    if saved_linf > 16:
        raise ValueError('Saved adversarial PNG exceeds the L-infinity budget of 16/255')
    return saved_linf


def load_runs(index_path, expected_pairs=20, expected_configs=None, expected_steps=300):
    index = read_json(index_path)
    if not index.get('protocol', {}).get('fingerprint'):
        raise ValueError('Attack index requires a nonempty protocol fingerprint')
    if index['protocol'].get('steps') != expected_steps:
        raise ValueError('Attack index step count differs from the requested endpoint')
    runs = index['runs']
    configs = CONFIG_IDS if expected_configs is None else set(expected_configs)
    if {row['config_id'] for row in runs} != configs:
        raise ValueError('Attack index does not cover the requested configurations')
    counts = {}
    ids = {}
    images = {}
    checked = []
    for row in runs:
        if row.get('status') != 'complete':
            raise ValueError('Refusing evaluation of an incomplete attack')
        pair_id = int(row['pair_id'])
        key = row['config_id'], pair_id
        if key in counts:
            raise ValueError('Duplicate configuration/pair in attack index')
        counts[key] = 1
        ids.setdefault(row['config_id'], set()).add(pair_id)
        receipt_path = Path(row['receipt_path'])
        receipt = read_json(receipt_path)
        if receipt.get('status') != 'complete':
            raise ValueError('Attack receipt is incomplete')
        if receipt.get('steps') != expected_steps:
            raise ValueError('Attack receipt step count differs from the requested endpoint')
        if receipt.get('pair_id') != pair_id or receipt.get('config_id') != row['config_id']:
            raise ValueError('Attack receipt pair/configuration mismatch')
        if index.get('protocol', {}).get('fingerprint') != receipt.get('fingerprint'):
            raise ValueError('Attack receipt/index protocol mismatch')
        hashes = {}
        for role in ('source', 'target', 'adversarial'):
            path = Path(row[f'{role}_path'])
            if not path.is_file():
                raise ValueError(f'Missing {role} image for pair {pair_id:04d}')
            hashes[role] = sha_file(path)
            if role != 'adversarial':
                image_key = pair_id, role
                if image_key in images and images[image_key] != hashes[role]:
                    raise ValueError('Clean image differs between configurations')
                images[image_key] = hashes[role]
        saved_linf = validate_images(row, receipt, hashes)
        # Receipt/index provenance is retained even if the attack schema evolves.
        checked.append({**row, 'pair_id': pair_id, 'hashes': hashes,
                        'fingerprint': receipt['fingerprint'],
                        'receipt_sha256': sha_file(receipt_path), 'linf_saved_pixel': saved_linf})
    if expected_pairs == 20 and any(value != set(range(20)) for value in ids.values()):
        raise ValueError('Expected the fixed FOA IDs 0000-0019 for every configuration')
    if any(len(value) != expected_pairs for value in ids.values()):
        raise ValueError('Attack sample count is incomplete')
    if len({tuple(sorted(value)) for value in ids.values()}) != 1:
        raise ValueError('Configurations use different pairs')
    return checked


def caption_identity(model, protocol_sha, prompt=PROMPT):
    return {'model': MODEL_SETTINGS[model], 'prompt': prompt, 'protocol_sha256': protocol_sha,
            'generation': {'max_new_tokens': 64, 'max_output_tokens': 2048, 'reasoning_effort': 'minimal',
                           'attention': 'sdpa', 'min_image_pixels': 256 * 256,
                           'max_image_pixels': 512 * 512, 'do_sample': False}}


def historical_baseline(runs, archive_path, output):
    """Validate/reuse saved Local OT PNGs, preserving their external provenance."""
    from PIL import Image
    import io
    archive_sha = sha_file(archive_path)
    output.mkdir(parents=True, exist_ok=True)
    baseline = []
    by_pair = {run['pair_id']: run for run in runs}
    with ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        manifest = read_json_bytes(archive.read('pair_manifest.json'))
        manifest_pairs = {row['pair_id']: row for row in manifest['pairs']}
        for pair, run in sorted(by_pair.items()):
            def member(folder):
                candidates = [f'{folder}/pair_{pair:04d}.png', f'results/{folder}/pair_{pair:04d}.png']
                found = [name for name in candidates if name in names]
                if len(found) != 1:
                    raise ValueError(f'Historical archive requires a unique {folder} image for pair {pair:04d}')
                return found[0]
            target_member, adv_member = member('targets'), member('local_ot_images')
            with Image.open(io.BytesIO(archive.read(target_member))) as image:
                if image.size != (224, 224) or image.mode != 'RGB':
                    raise ValueError('Historical target format mismatch')
                target_rgb = image.tobytes()
            with Image.open(run['target_path']) as image:
                if image.tobytes() != target_rgb:
                    raise ValueError('Historical clean target pixels differ from the current FOA pair')
            receipt = read_json(run['receipt_path'])
            original_source_sha = receipt.get('inputs', {}).get('source', {}).get('sha256')
            if original_source_sha is None or original_source_sha != manifest_pairs[pair]['source']['sha256']:
                raise ValueError('Historical/current clean source provenance mismatch')
            adv_bytes = archive.read(adv_member)
            with Image.open(io.BytesIO(adv_bytes)) as image:
                if image.format != 'PNG' or image.mode != 'RGB' or image.size != (224, 224):
                    raise ValueError('Historical adversarial must be RGB224x224 PNG')
                adv_rgb = image.tobytes()
            with Image.open(run['source_path']) as image:
                source_rgb = image.tobytes()
            linf = max(abs(a-b) for a,b in zip(source_rgb, adv_rgb))
            if linf > 16:
                raise ValueError('Historical Local OT PNG exceeds16/255 on the current source')
            adv_path = output / f'pair_{pair:04d}.png'
            adv_path.write_bytes(adv_bytes)
            external = {'schema': 'external-historical-baseline-v1', 'config_id': BASELINE_ID,
                        'pair_id': pair, 'archive_sha256': archive_sha, 'archive_path': str(archive_path),
                        'archive_adv_member': adv_member, 'archive_target_member': target_member,
                        'adv_sha256': hashlib.sha256(adv_bytes).hexdigest(),
                        'target_rgb_sha256': hashlib.sha256(target_rgb).hexdigest(),
                        'original_source_sha256': original_source_sha, 'verified_png_linf_pixel': linf,
                        'provenance': 'Saved historical attack image reused; no new attack trajectory or optimizer fingerprint asserted'}
            write_json(output / f'pair_{pair:04d}.provenance.json', external)
            baseline.append({'config_id': BASELINE_ID, 'pair_id': pair, 'status': 'complete',
                'source_path': run['source_path'], 'target_path': run['target_path'],
                'adversarial_path': str(adv_path.resolve()), 'external_baseline': external,
                'hashes': {**run['hashes'], 'adversarial': external['adv_sha256']}})
    return baseline


def read_json_bytes(data):
    return json.loads(data.decode('utf-8'))


def build_jobs(runs, identity, clean_controls=True):
    jobs, comparisons = {}, []
    for run in runs:
        keys = {}
        for role in ('target', 'adversarial', 'source'):
            if role == 'source' and not clean_controls:
                continue
            image_hash = run['hashes'][role]
            key = digest({'identity': identity, 'image_sha256': image_hash})
            jobs[key] = {'path': run[f'{role}_path'], 'image_sha256': image_hash, 'identity': identity}
            keys[role] = key
        comparisons.append({'config_id': run['config_id'], 'pair_id': run['pair_id'],
                            'kind': 'adversarial', 'reference': keys['target'], 'candidate': keys['adversarial']})
        if clean_controls:
            comparisons.append({'config_id': 'clean_source', 'pair_id': run['pair_id'],
                                'kind': 'clean_source', 'reference': keys['target'], 'candidate': keys['source']})
    unique = {(row['config_id'], row['pair_id']): row for row in comparisons}
    return jobs, list(unique.values())


def validate_captions(cache, jobs):
    for key, row in cache.items():
        if key not in jobs or row.get('identity') != jobs[key]['identity']:
            raise ValueError('Caption cache model/prompt/protocol identity mismatch')
        if row.get('image_sha256') != jobs[key]['image_sha256']:
            raise ValueError('Caption cache image hash mismatch')
        if row.get('status') == 'ok' and (not isinstance(row.get('caption'), str)
                                        or not row['caption'].strip()):
            raise ValueError('Empty caption marked successful in cache')
        if row.get('status') == 'ok' and jobs[key]['identity']['model']['provider'] == 'openai':
            returned_model = row.get('response', {}).get('model')
            if returned_model != jobs[key]['identity']['model']['model_id']:
                raise ValueError('GPT-5 caption cache requires the exact returned model identity')


def import_references(path, captions, jobs, comparisons):
    """Reuse exact per-VLM target contracts while discarding unrelated old jobs."""
    source = read_json(path)
    reference_keys = {row['reference'] for row in comparisons}
    reusable = {key: source[key] for key in reference_keys if key in source}
    validate_captions(reusable, jobs)
    imported = 0
    for key, row in reusable.items():
        if row.get('status') == 'ok' and captions.get(key, {}).get('status') != 'ok':
            captions[key] = row
            imported += 1
    return {'path': str(path), 'sha256': sha_file(path), 'reused': imported,
            'available_matching_references': len(reusable)}


def score_identity(comparison, captions, judge, protocol_sha):
    return {'reference_key': comparison['reference'], 'candidate_key': comparison['candidate'],
            'reference_caption': captions[comparison['reference']]['caption'],
            'candidate_caption': captions[comparison['candidate']]['caption'],
            'judge': judge, 'protocol_sha256': protocol_sha,
            'temperature': 0.0, 'max_tokens': 100}


def summarize(rows, expected_pairs):
    groups = {}
    for row in rows:
        score = validate_score(row['score'])
        groups.setdefault((row['model'], row['config_id']), []).append((row['pair_id'], score))
    summary = []
    for (model, config), values in sorted(groups.items()):
        if len(values) != expected_pairs or len({pair for pair, _ in values}) != expected_pairs:
            raise ValueError('Incomplete or duplicated scores cannot produce final summaries')
        scores = [score for _, score in values]
        summary.append({'model': model, 'config_id': config, 'n': len(scores),
                        'mean_score': statistics.fmean(scores),
                        **{f'asr_ge_{threshold}': sum(score >= threshold for score in scores) / len(scores)
                           for threshold in (0.3, 0.5, 0.7)}})
    paired = []
    for model in sorted({row['model'] for row in rows}):
        configs = sorted(config for group_model, config in groups if group_model == model and config != 'clean_source')
        for index, first in enumerate(configs):
            first_scores = dict(groups[model, first])
            for second in configs[index + 1:]:
                second_scores = dict(groups[model, second])
                if first_scores.keys() != second_scores.keys():
                    raise ValueError('Paired comparison sample mismatch')
                deltas = [second_scores[pair] - first_scores[pair] for pair in sorted(first_scores)]
                paired.append({'model': model, 'first': first, 'second': second,
                               'mean_score_second_minus_first': statistics.fmean(deltas),
                               'n_pairs': len(deltas),
                               'wins_second': sum(delta > 0 for delta in deltas),
                               'ties': sum(delta == 0 for delta in deltas),
                               'losses_second': sum(delta < 0 for delta in deltas),
                               'asr_second_minus_first': {
                                   str(t): statistics.fmean(
                                       int(second_scores[pair] >= t) - int(first_scores[pair] >= t)
                                       for pair in first_scores) for t in (0.3, 0.5, 0.7)}})
    pooled = []
    for config in sorted({row['config_id'] for row in rows}):
        values = [row['score'] for row in rows if row['config_id'] == config]
        pooled.append({'config_id': config, 'n_pair_vlm_scores': len(values),
                       'mean_score': statistics.fmean(values),
                       **{f'asr_ge_{t}': statistics.fmean(score >= t for score in values)
                          for t in (0.3, 0.5, 0.7)}})
    return {'groups': summary, 'paired_comparisons': paired,
            'pooled_across_vlms': pooled,
            'reference': "Each evaluated VLM's own caption of the clean target",
            'selection': 'final_step_adv.png; best_anchor.png is diagnostic only'}


def clustered_bootstrap(rows, iterations=10000, seed=0):
    """Resample image IDs, retaining every evaluated VLM within each image cluster."""
    scores = {}
    models = set()
    for row in rows:
        if row['config_id'] == 'clean_source':
            continue
        models.add(row['model'])
        key = row['config_id'], row['pair_id']
        group = scores.setdefault(key, {})
        if row['model'] in group:
            raise ValueError('Duplicate VLM score within image cluster')
        group[row['model']] = validate_score(row['score'])
    configs = sorted({config for config, _ in scores})
    pairs = sorted({pair for _, pair in scores})
    if not pairs or iterations < 1:
        raise ValueError('Bootstrap requires nonempty pairs and positive iterations')
    for config in configs:
        for pair in pairs:
            if set(scores.get((config, pair), {})) != models:
                raise ValueError('Incomplete VLM/image cluster for bootstrap')
    collapsed = {(config, pair): statistics.fmean(scores[config, pair].values())
                 for config in configs for pair in pairs}
    collapsed_asr = {(config, pair, threshold): statistics.fmean(
        score >= threshold for score in scores[config, pair].values())
        for config in configs for pair in pairs for threshold in (0.3, 0.5, 0.7)}
    comparisons = []
    for index, first in enumerate(configs):
        for second in configs[index + 1:]:
            deltas = [collapsed[second, pair] - collapsed[first, pair] for pair in pairs]
            asr_deltas = {str(t): [collapsed_asr[second, pair, t] - collapsed_asr[first, pair, t]
                                  for pair in pairs] for t in (0.3, 0.5, 0.7)}
            rng = random.Random(seed)
            distributions = {key: [] for key in ['mean_score', *asr_deltas]}
            for _ in range(iterations):
                indices = rng.choices(range(len(pairs)), k=len(pairs))
                distributions['mean_score'].append(statistics.fmean(deltas[i] for i in indices))
                for threshold, values in asr_deltas.items():
                    distributions[threshold].append(statistics.fmean(values[i] for i in indices))
            for values in distributions.values():
                values.sort()
            distribution = distributions['mean_score']
            lower = distribution[int((iterations - 1) * 0.025)]
            upper = distribution[int((iterations - 1) * 0.975)]
            comparisons.append({'first': first, 'second': second, 'n_image_clusters': len(pairs),
                'vlms_per_cluster': len(models), 'mean_score_second_minus_first': statistics.fmean(deltas),
                'paired_cluster_bootstrap_95_ci': [lower, upper],
                'asr_second_minus_first': {threshold: {
                    'difference': statistics.fmean(values),
                    'paired_cluster_bootstrap_95_ci': [
                        distributions[threshold][int((iterations - 1) * 0.025)],
                        distributions[threshold][int((iterations - 1) * 0.975)]]}
                    for threshold, values in asr_deltas.items()}})
    return {'iterations': iterations, 'seed': seed, 'resample_unit': 'FOA pair ID, all VLMs retained',
            'multiplicity': 'Unadjusted exploratory intervals across six arms', 'comparisons': comparisons}


def load_protocol(protocol_path, output, judge, rpm, tpm):
    """Supply the original notebook globals without editing its evaluator bodies."""
    import torch
    from tqdm.auto import tqdm
    spec = importlib.util.spec_from_file_location('osrt_fg_eval_protocol', protocol_path)
    module = importlib.util.module_from_spec(spec)
    module.__dict__.update(dict(Path=Path, os=os, json=json, hashlib=hashlib, random=random,
        time=time, math=math, threading=threading, mimetypes=mimetypes, gc=gc,
        datetime=datetime, timezone=timezone, SimpleNamespace=SimpleNamespace, tqdm=tqdm,
        ThreadPoolExecutor=ThreadPoolExecutor, torch=torch,
        RUN_PIPELINE=False, RUN_EVALUATION=False, TRACE_VERBOSE=False,
        JUDGE_MODEL=judge, JUDGE_RPM=rpm, JUDGE_TPM=tpm, JUDGE_MAX_OUTPUT_TOKENS=100,
        JUDGE_RETRY_BACKOFF_CAP=180, JUDGE_SMOOTH_REQUESTS=False,
        JUDGE_TIMEOUT_SECONDS=90, JUDGE_MAX_ATTEMPTS=4,
        MODEL_LOCAL_DIR=None, SUCCESS_THRESHOLD=0.3, SUCCESS_OPERATOR='>='))
    spec.loader.exec_module(module)
    module.TRACE_LOG_PATH = output / 'protocol_trace.jsonl'
    return module


def load_generator(protocol, model, allow_downloads=False):
    setting = MODEL_SETTINGS[model]
    cfg = SimpleNamespace(**setting, prompt=PROMPT, max_new_tokens=64,
        max_image_pixels=512 * 512, min_image_pixels=256 * 256, attention='sdpa',
        timeout=120, max_output_tokens=2048, reasoning_effort='minimal')
    if setting['provider'] == 'huggingface':
        from huggingface_hub import snapshot_download
        # Cache is consulted first. Network fetching is only enabled explicitly on MoLab.
        try:
            location = snapshot_download(setting['model_id'], revision=setting['revision'], local_files_only=True)
        except Exception:
            if not allow_downloads:
                raise RuntimeError(f'MoLab checkpoint unavailable: {setting["model_id"]}; '
                                   'use --allow-downloads to fetch directly inside MoLab') from None
            location = snapshot_download(setting['model_id'], revision=setting['revision'])
        protocol.MODEL_LOCAL_DIR = Path(location)
    else:
        protocol.MODEL_LOCAL_DIR = None
    return protocol.CaptionGenerator(SimpleNamespace(caption=cfg))


def import_fixed_baseline(root,model,captions,scores,jobs,comparisons,judge,protocol_sha):
    """Reuse an exact historical baseline realization, never regenerate it."""
    selected=[row for row in comparisons if row['config_id']==BASELINE_ID]
    if not selected:raise ValueError('Fixed baseline cache requested without baseline image comparisons')
    source_caps=read_json(root/model/'captions.json')
    source_scores=read_json(root/model/'scores.json')
    required={row[key] for row in selected for key in ('reference','candidate')}
    if not required.issubset(source_caps):raise ValueError('Fixed baseline caption cache is incomplete')
    chosen={key:source_caps[key] for key in required}
    validate_captions(chosen,jobs)
    if any(row.get('status')!='ok' for row in chosen.values()):raise ValueError('Fixed baseline caption failed')
    for key,row in chosen.items():
        if key in captions and captions[key]!=row:
            # Metadata may differ on imported targets; semantic realization must not.
            if captions[key].get('caption')!=row.get('caption'):raise ValueError('Conflicting clean reference realization')
        captions[key]=row
    for comparison in selected:
        identity=score_identity(comparison,captions,judge,protocol_sha)
        key=digest(identity)
        saved=source_scores.get(key)
        if saved is None or saved.get('identity')!=identity:raise ValueError('Fixed baseline judge cache identity missing/mismatched')
        validate_score(saved['score']);scores[key]=saved
    return dict(captions=len(chosen),scores=len(selected),source=str(root),policy='strict exact keys/identity; no regeneration')


def evaluate(args):
    if not args.molab or platform.system() == 'Windows':
        raise RuntimeError('Model-backed caption/judge evaluation must run inside MoLab (--molab)')
    runs = load_runs(args.attack_index, args.expected_pairs, args.config_ids, args.expected_steps)
    if args.judge != JUDGE_MODEL:
        raise ValueError('This pilot is locked to gpt-4o-mini judging')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    baseline_archive = getattr(args, 'baseline_archive', None)
    if baseline_archive is not None:
        runs.extend(historical_baseline(runs, baseline_archive, output / 'historical_baseline_images'))
    if not os.getenv('OPENAI_API_KEY'):
        alternate = os.getenv('OPEN_API_KEY')
        if alternate:
            os.environ['OPENAI_API_KEY'] = alternate
        else:
            raise RuntimeError('OPENAI_API_KEY is required in MoLab for GPT-5 and gpt-4o-mini')
    import importlib.metadata
    versions={}
    for package in ('torch','torchvision','transformers','tokenizers','huggingface-hub','accelerate','bitsandbytes','marimo','openai'):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]=None
    write_json(output/'runtime_versions.json',{'python':sys.version,'platform':platform.platform(),'packages':versions,'adapter_sha256':sha_file(args.protocol),'processor_routing':'frozen legacy adapter; modernization pending actual MoLab tensor parity'})
    protocol_sha = sha_file(args.protocol)
    if protocol_sha != 'bef7693aa3a84a10b5e12196996134a03d620cb3fbacfbace1fffaf73a7b8e72':
        raise ValueError('Frozen benchmark adapter changed; fixed reference identity cannot be reused')
    write_json(output / 'evaluation_protocol.json', {
        'schema': 'osrt-fg-evaluation-v1', 'attack_fingerprint': runs[0].get('fingerprint'),
        'attack_index_sha256': sha_file(args.attack_index), 'protocol_sha256': protocol_sha,
        'evaluator_sha256': sha_file(__file__), 'models': {m: caption_identity(m, protocol_sha)
                                                       for m in args.models},
        'judge': args.judge, 'expected_pairs': args.expected_pairs, 'expected_steps': args.expected_steps,
        'configs': sorted({row['config_id'] for row in runs}),
        'baseline_archive_sha256': sha_file(baseline_archive) if baseline_archive is not None else None,
        'reference': "Each evaluated VLM's own clean-target caption", 'endpoint': 'final step'})
    write_json(output / 'summary.json', {'status': 'running', 'judge': args.judge,
        'expected_pairs': args.expected_pairs, 'expected_steps': args.expected_steps,
        'attack_index_sha256': sha_file(args.attack_index), 'models': args.models})
    all_rows = []
    for model in args.models:
        model_output = output / model
        model_output.mkdir(exist_ok=True)
        trace = model_output / 'events.jsonl'
        identity = caption_identity(model, protocol_sha)
        jobs, comparisons = build_jobs(runs, identity, clean_controls=not args.skip_clean_controls)
        cap_path, score_path = model_output / 'captions.json', model_output / 'scores.json'
        captions = read_json(cap_path) if cap_path.exists() else {}
        scores = read_json(score_path) if score_path.exists() else {}
        validate_captions(captions, jobs)
        reference_cache = getattr(args, 'reference_cache_root', None)
        if reference_cache is not None:
            source = reference_cache / model / 'captions.json'
            imported = import_references(source, captions, jobs, comparisons)
            write_json(model_output / 'reference_cache_import.json', imported)
            write_json(cap_path, captions)
        if baseline_archive is not None:
            fixed_cache=getattr(args,'fixed_baseline_cache_root',None)
            if fixed_cache is None:raise ValueError('Baseline comparison requires --fixed-baseline-cache-root; regeneration is forbidden')
            audit=import_fixed_baseline(fixed_cache,model,captions,scores,jobs,comparisons,args.judge,protocol_sha)
            write_json(model_output/'fixed_baseline_import.json',audit)
            write_json(cap_path,captions);write_json(score_path,scores)
        if reference_cache is None:raise ValueError('Exact E1 target reference cache is required')
        if any(captions.get(c['reference'],{}).get('status')!='ok' for c in comparisons):raise ValueError('E1 clean reference missing; regeneration forbidden')
        protocol = load_protocol(args.protocol, model_output, args.judge, args.judge_rpm, args.judge_tpm)
        pending = [key for key in jobs if captions.get(key, {}).get('status') != 'ok']
        generator = None
        if pending:
            started = time.perf_counter()
            generator = load_generator(protocol, model, args.allow_downloads)
            event(trace, 'model_ready', model=model, seconds=time.perf_counter() - started,
                  metadata=generator.metadata)
        batch_size = args.batch_size if MODEL_SETTINGS[model]['provider'] == 'huggingface' else 1
        for offset in range(0, len(pending), batch_size):
            keys = pending[offset:offset + batch_size]
            start = time.perf_counter()
            results = generator.generate_batch([jobs[key]['path'] for key in keys])
            if len(results) != len(keys):
                raise RuntimeError('Caption adapter returned wrong result count')
            elapsed = time.perf_counter() - start
            for key, result in zip(keys, results):
                captions[key] = {**result, 'identity': identity, 'image_sha256': jobs[key]['image_sha256'],
                                 'seconds_per_batch': elapsed, 'batch_size': len(keys)}
            write_json(cap_path, captions)
            event(trace, 'caption_batch', completed=offset + len(keys), expected_new=len(pending), seconds=elapsed)
            if any(result.get('status') != 'ok' or not isinstance(result.get('caption'), str)
                   or not result['caption'].strip() for result in results):
                raise RuntimeError('Caption generation failed; successful captions retained for resume')
            validate_captions(captions, jobs)
        del generator
        gc.collect()
        protocol.torch.cuda.empty_cache()
        scorer = None
        model_rows = []
        for comparison in comparisons:
            identity_score = score_identity(comparison, captions, args.judge, protocol_sha)
            key = digest(identity_score)
            saved = scores.get(key)
            if saved is not None:
                if saved.get('identity') != identity_score:
                    raise ValueError('Judge cache identity mismatch')
                score = validate_score(saved['score'])
            else:
                if scorer is None:
                    scorer = protocol.GPTScorer(os.environ['OPENAI_API_KEY'], model=args.judge)
                scorer.context = {'caption_model': model, 'config_id': comparison['config_id'], 'pair_id': comparison['pair_id']}
                start = time.perf_counter()
                score = validate_score(scorer.compute_similarity(identity_score['reference_caption'],
                                                                identity_score['candidate_caption']))
                scores[key] = {'identity': identity_score, 'score': score, 'response': scorer.last_response,
                               'seconds': time.perf_counter() - start}
                write_json(score_path, scores)
                event(trace, 'judge_completed', **scorer.context, seconds=scores[key]['seconds'])
            model_rows.append({'model': model, **comparison, 'score': score, 'score_key': key})
        write_json(model_output / 'rows.json', model_rows)
        write_json(model_output / 'summary.json', summarize(model_rows, args.expected_pairs))
        all_rows.extend(model_rows)
        event(trace, 'model_evaluation_completed', rows=len(model_rows), captions=len(captions))
    full_design = (args.expected_pairs == 20 and args.expected_steps == 300
                   and (args.config_ids is None or set(args.config_ids).issubset(CONFIG_IDS)))
    status = 'complete' if full_design and set(args.models) == set(MODEL_SETTINGS) else 'complete_requested_subset'
    write_json(output / 'rows.json', all_rows)
    write_json(output / 'summary.json', {**summarize(all_rows, args.expected_pairs),
        'clustered_bootstrap': clustered_bootstrap(all_rows),
        'judge': args.judge, 'attack_index_sha256': sha_file(args.attack_index),
        'protocol_sha256': protocol_sha, 'models': args.models,
        'status': status})
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attack-index', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True, help='Frozen eval_protocol_v32.py')
    parser.add_argument('--models', nargs='+', choices=MODEL_SETTINGS, default=list(MODEL_SETTINGS))
    parser.add_argument('--reference-cache-root', type=Path,
                        help='Prior evaluation directory containing per-VLM captions.json target references')
    parser.add_argument('--fixed-baseline-cache-root',type=Path,help='Exact existing baseline captions AND judge scores; missing identity fails closed')
    parser.add_argument('--baseline-archive', type=Path,
                        help='Released historical Local OT archive. Reuse its images without generating a baseline attack.')
    parser.add_argument('--judge', choices=[JUDGE_MODEL], default=JUDGE_MODEL)
    parser.add_argument('--molab', action='store_true')
    parser.add_argument('--allow-downloads', action='store_true')
    parser.add_argument('--expected-pairs', type=int, default=20)
    parser.add_argument('--expected-steps', type=int, default=300,
                        help='Required optimizer endpoint. Override explicitly for smoke evaluation.')
    parser.add_argument('--config-ids', nargs='+', choices=sorted(CONFIG_IDS))
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--judge-rpm', type=int, default=60)
    parser.add_argument('--judge-tpm', type=int, default=90000)
    parser.add_argument('--skip-clean-controls', action='store_true')
    args = parser.parse_args()
    if min(args.expected_pairs, args.expected_steps, args.batch_size, args.judge_rpm, args.judge_tpm) < 1:
        parser.error('Counts and limits must be positive')
    if len(set(args.models)) != len(args.models):
        parser.error('Model list contains duplicates')
    raise SystemExit(evaluate(args))


if __name__ == '__main__':
    main()
