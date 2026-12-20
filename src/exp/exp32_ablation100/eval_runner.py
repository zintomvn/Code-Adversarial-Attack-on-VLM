"""Exp32 four-method caption/judge orchestration; models and keys require MoLab.

The original Exp28 generators, pins and judge rubric are imported unchanged.
gpt-4o replaces the old mini judge by the user's explicit instruction.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path('/marimo/exp32_ablation100_20261219')
METHOD_DIRS = {'A_10V': 'E27A_10V', 'B_10V_OT': 'E27B_10V_OT', 'ERT': 'E27C_10V_ERT', 'MPC': 'MPC'}
METHODS = tuple(METHOD_DIRS)
MODELS = ('gpt54', 'internvl', 'gemma4_e4b', 'qwen3_vl')
JUDGE_MODEL = 'gpt-4o'
PAIRS = tuple(range(100))
CAPTIONS_PER_MODEL = 500
JUDGMENTS = 1600
PROMPT = 'Describe this image in one concise sentence, no longer than 20 words.'


class EvaluationBlocked(RuntimeError):
    pass


def sha(data):
    return hashlib.sha256(data).hexdigest()


def emit(event, **values):
    print(json.dumps(dict(event=event, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values)), flush=True)


def require_molab():
    if not sys.platform.startswith('linux') or not Path('/marimo').is_dir():
        raise RuntimeError('All model execution, model weights and API calls require MoLab')


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def artifact_items(root=ROOT):
    """Require every image before spending on captioning; no absent-image skipping."""
    from PIL import Image
    import numpy as np
    manifest_path = root / 'EVALUATION_ARTIFACTS.json'
    if not manifest_path.exists():
        raise EvaluationBlocked('Missing EVALUATION_ARTIFACTS.json: need 100 A_10V,100 B_10V_OT,100 accepted Exp31 ERT,100 MPC PNGs')
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get('schema') != 'exp32-evaluation-artifacts-v1':
        raise EvaluationBlocked('Unexpected evaluation artifact schema')
    entries = manifest.get('images', [])
    table = {(r['method'], int(r['pair_id'])): r for r in entries}
    wanted = {(m, p) for m in METHODS for p in PAIRS}
    missing = sorted(wanted - set(table))
    if len(entries) != len(table) or set(table) != wanted:
        raise EvaluationBlocked('Artifact cohort incomplete/duplicate/out-of-scope: ' + json.dumps({'counts': {m: sum(k[0] == m for k in table) for m in METHODS}, 'missing': missing[:12]}))
    expected_path = root / 'metadata/ERT_ACCEPTED_IMAGE_HASHES.json'
    if not expected_path.exists():
        raise EvaluationBlocked('Missing accepted Exp31 baseline ERT image hash authority')
    authority_manifest_path = root / 'EVALUATION_FROZEN_MANIFEST.json'
    if not authority_manifest_path.is_file():
        raise EvaluationBlocked('Missing separate evaluation frozen identity manifest')
    authority_manifest = json.loads(authority_manifest_path.read_bytes())
    for name in ('metadata/ERT_ACCEPTED_IMAGE_HASHES.json', 'inputs/inputs.json'):
        if sha((root / name).read_bytes()) != authority_manifest['files'].get(name):
            raise EvaluationBlocked('Frozen image identity authority hash mismatch: ' + name)
    authority = json.loads(expected_path.read_bytes())
    provenance = authority.get('provenance', '')
    if not isinstance(provenance, str) or 'exp31' not in provenance.lower() or 'baseline' not in provenance.lower():
        raise EvaluationBlocked('Accepted ERT authority must identify the user-approved Exp31 baseline')
    expected_ert = {int(r['pair_id']): r['sha256'] for r in authority['expected_images']}
    if set(expected_ert) != set(PAIRS) or len(authority['expected_images']) != 100:
        raise EvaluationBlocked('Accepted Exp31 ERT authority must contain exactly100 unique pair hashes')
    clean_doc = json.loads((root / 'inputs/inputs.json').read_bytes())
    sources = {}
    items = []
    for pair in PAIRS:
        row = clean_doc['pairs'][str(pair)]
        for role in ('source', 'target'):
            path = root / 'inputs' / row[role]['png']
            data = path.read_bytes()
            if sha(data) != row[role]['png_sha256']:
                raise EvaluationBlocked(f'Clean {role} PNG hash mismatch for pair {pair}')
            pixels = np.asarray(Image.open(io.BytesIO(data)).convert('RGB'), dtype=np.int16)
            if pixels.shape != (224, 224, 3):
                raise EvaluationBlocked(f'Clean image dimensions invalid for pair {pair}')
            if sha(pixels.astype(np.uint8).tobytes()) != row[role]['rgb_sha256']:
                raise EvaluationBlocked(f'Clean {role} RGB identity mismatch for pair {pair}')
            if role == 'source':
                sources[pair] = pixels
            else:
                items.append(dict(pair_id=pair, method='clean_target', path=path, image_sha256=sha(data)))
    for method in METHODS:
        for pair in PAIRS:
            row = table[(method, pair)]
            relative = Path(row['path'])
            path = (root / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(root.resolve()):
                raise EvaluationBlocked('Artifact path escapes experiment root')
            if not path.is_file():
                raise EvaluationBlocked(f'Missing {method} pair {pair:04d}: {relative}')
            data = path.read_bytes()
            digest = sha(data)
            if digest != row['sha256']:
                raise EvaluationBlocked(f'Artifact SHA mismatch: {method}/{pair:04d}')
            if method == 'ERT' and digest != expected_ert.get(pair):
                raise EvaluationBlocked(f'ERT/{pair:04d} differs from the user-approved Exp31 baseline hash')
            if method in ('A_10V', 'B_10V_OT'):
                receipt_path = root / 'run_ab100' / METHOD_DIRS[method] / f'{pair:04d}' / 'receipt.json'
                if not receipt_path.is_file():
                    raise EvaluationBlocked(f'Fresh all100 A/B receipt missing: {method}/{pair:04d}')
                receipt = json.loads(receipt_path.read_bytes())
                if (receipt.get('status') != 'complete' or receipt.get('steps') != 300
                        or receipt.get('pair_id') != pair or receipt.get('arm') != METHOD_DIRS[method]
                        or receipt.get('adv_sha256') != digest):
                    raise EvaluationBlocked(f'Artifact does not match fresh all100 A/B receipt: {method}/{pair:04d}')
            pixels = np.asarray(Image.open(io.BytesIO(data)).convert('RGB'), dtype=np.int16)
            if pixels.shape != (224, 224, 3) or int(np.abs(pixels - sources[pair]).max()) > 16:
                raise EvaluationBlocked(f'Image budget/dimensions failed: {method}/{pair:04d}')
            items.append(dict(pair_id=pair, method=method, path=path, image_sha256=digest))
    return items


def valid_cached_rows(rows, model, items, generation_protocol):
    """Cache identity includes actual image, VLM and its complete frozen decoding protocol."""
    expected = {(r['pair_id'], r['method']): r['image_sha256'] for r in items}
    accepted = {}
    for row in rows:
        key = (row.get('pair_id'), row.get('method'))
        if (row.get('model') == model and row.get('status') == 'ok' and row.get('caption')
                and row.get('image_sha256') == expected.get(key)
                and key in expected and row.get('generation_protocol') == generation_protocol):
            accepted[key] = row
    return accepted


def load_frozen(root):
    code = root / 'code'
    manifest = json.loads((root / 'BUNDLE_MANIFEST.json').read_bytes())
    for relative in ('code/captions.py', 'code/gemma_captioner.py', 'code/judge.py', 'code/protocol.py',
                     'code/vendor/eval_protocol_v32.py'):
        if sha((root / relative).read_bytes()) != manifest['files'][relative]:
            raise EvaluationBlocked('Frozen evaluation source hash mismatch: ' + relative)
    sys.path.insert(0, str(code))
    import captions
    import judge
    captions.METHODS = METHODS
    captions.METHOD_DIRS = METHOD_DIRS
    captions.CAPTIONS_PER_MODEL = CAPTIONS_PER_MODEL
    judge.METHODS = METHODS
    judge.JUDGE_MODEL = JUDGE_MODEL
    return captions, judge


def load_molab_env(root):
    """Never read or transport secrets outside the MoLab process."""
    require_molab()
    from dotenv import load_dotenv
    for path in (Path('/marimo/.env'), root / '.env'):
        if path.is_file():
            load_dotenv(path, override=False)


def sync_file(store, root, path):
    relative = path.relative_to(root).as_posix()
    store.write_verified('evaluation/' + relative, path.read_bytes())


def caption_one(model, root, captions, items, store=None, reuse_paths=(), smoke=False):
    output_dir = root / 'evaluation/captions'
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f'{model}.jsonl'
    protocol = captions._generation_protocol(model, None)
    rows = read_jsonl(output)
    for path in reuse_paths:
        rows.extend(read_jsonl(path))
    accepted = valid_cached_rows(rows, model, items, protocol)
    output.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in accepted.values()), encoding='utf-8')
    emit('caption_cache', model=model, reused=len(accepted), expected=CAPTIONS_PER_MODEL)
    if smoke and accepted:
        if store:
            sync_file(store, root, output)
        emit('caption_smoke_pass', model=model, cached=True)
        return
    if len(accepted) == CAPTIONS_PER_MODEL:
        if store:
            sync_file(store, root, output)
        return
    missing_packages = captions.missing_packages(model)
    if missing_packages:
        raise EvaluationBlocked('Missing MoLab caption packages for ' + model + ': ' + ','.join(missing_packages))
    generator = captions.default_factory(model, allow_downloads=True)
    tokenizer = generator.processor.tokenizer if hasattr(generator, 'processor') else None
    first_request = True
    try:
        for item in items:
            key = (item['pair_id'], item['method'])
            if key in accepted:
                continue
            result = generator.generate_batch([str(item['path'])])[0]
            if model == 'gpt54' and first_request:
                preflight = dict(model='gpt-5.4', pair_id=item['pair_id'], method=item['method'],
                                 status=result.get('status'), actual_model=(result.get('response') or {}).get('model'),
                                 reused_clean_references=any(k[1] == 'clean_target' for k in accepted))
                (output_dir / 'gpt54_preflight.json').write_text(json.dumps(preflight, sort_keys=True))
                if result.get('status') != 'ok':
                    raise EvaluationBlocked('GPT-5.4 first uncached request failed; no further bulk requests')
            first_request = False
            if result.get('status') != 'ok' or not result.get('caption'):
                emit('caption_failed', model=model, pair=item['pair_id'], method=item['method'],
                     error_type=(result.get('error') or {}).get('error_type'))
                if smoke:
                    raise EvaluationBlocked('Caption smoke failed for ' + model + '; bulk captioning has not started')
                continue
            text = result['caption']
            row = dict(model=model, pair_id=item['pair_id'], method=item['method'],
                       image_sha256=item['image_sha256'], status='ok', caption=text,
                       generation_protocol=protocol, response=result.get('response'),
                       token_count=None, eos=None, token_metadata='unavailable',
                       retokenized_caption_count=len(tokenizer(text, add_special_tokens=False)['input_ids']) if tokenizer else None)
            with output.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            accepted[key] = row
            emit('caption', model=model, pair=item['pair_id'], method=item['method'], done=len(accepted), total=500)
            if store:
                sync_file(store, root, output)
            if smoke:
                emit('caption_smoke_pass', model=model, cached=False, done=len(accepted))
                break
    finally:
        del generator
        captions._free_gpu()
    if smoke and accepted:
        return
    if len(accepted) != CAPTIONS_PER_MODEL:
        raise EvaluationBlocked(f'Caption branch {model} incomplete: {len(accepted)}/500')


def sanitized_caption_files(root, captions, items):
    for model in MODELS:
        path = root / 'evaluation/captions' / f'{model}.jsonl'
        rows = valid_cached_rows(read_jsonl(path), model, items, captions._generation_protocol(model, None))
        if len(rows) != 500:
            raise EvaluationBlocked(f'Judge blocked: {model} has only {len(rows)}/500 matching captions')
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows.values()), encoding='utf-8')


def judge_all(root, captions, judge, items, store=None):
    sanitized_caption_files(root, captions, items)
    if not os.environ.get('OPENAI_API_KEY'):
        raise EvaluationBlocked('MoLab OPENAI_API_KEY is missing')
    os.environ['E28_JUDGE_APPROVED'] = '1'
    protocol = captions.load_protocol(trace_path=None)
    scorer = protocol.GPTScorer(os.environ['OPENAI_API_KEY'], model=JUDGE_MODEL)
    original_append = judge.append_jsonl

    def durable_append(path, row):
        if 'message' in row:
            row = dict(row, message='[provider exception text omitted]')
        original_append(path, row)
        if store:
            sync_file(store, root, Path(path))
        if 'score' in row:
            ident = row['identity']
            emit('judge', judge=JUDGE_MODEL, model=ident['model'], method=ident['method'], pair=ident['pair_id'])

    judge.append_jsonl = durable_append
    summary = judge.run_judge(root / 'evaluation/captions', root / 'evaluation/judge', scorer, captions.PROTOCOL_SHA256)
    if not summary['complete']:
        raise EvaluationBlocked('Judge incomplete: ' + str(summary['missing']) + '/1600 missing')


def statistics(score_rows, draws=10000, seed=0):
    """Paired pair-cluster bootstrap, preserving all four VLM scores for each sampled pair."""
    import numpy as np
    table = {}
    for row in score_rows:
        ident = row.get('identity', {})
        if ident.get('judge') != JUDGE_MODEL:
            continue
        key = (ident.get('model'), ident.get('method'), ident.get('pair_id'))
        score = row.get('score')
        if key[0] in MODELS and key[1] in METHODS and key[2] in PAIRS and isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score) and 0 <= score <= 1:
            table[key] = float(score)
    if len(table) != JUDGMENTS:
        raise EvaluationBlocked(f'Statistics require {JUDGMENTS} current gpt-4o scores; got {len(table)}')
    report = dict(judge=JUDGE_MODEL, scores=len(table), bootstrap=dict(unit='pair_cluster', draws=draws, seed=seed), subsets={})
    groups = {'all100': PAIRS, 'new60': tuple(range(20)) + tuple(range(60, 100)), 'old40': tuple(range(20, 60))}
    rng = np.random.default_rng(seed)
    for group, ids in groups.items():
        arr = np.asarray([[[table[(model, method, pair)] for model in MODELS] for method in METHODS] for pair in ids])
        metrics = {method: {'AvgSim': float(arr[:, j, :].mean()), 'ASR_ge_0_5': float((arr[:, j, :] >= .5).mean()),
                            'per_vlm': {model: {'AvgSim': float(arr[:, j, k].mean()), 'ASR_ge_0_5': float((arr[:, j, k] >= .5).mean())} for k, model in enumerate(MODELS)}} for j, method in enumerate(METHODS)}
        contrasts = {}
        sample = rng.integers(0, len(ids), size=(draws, len(ids)))
        ert = METHODS.index('ERT')
        for other in ('B_10V_OT', 'A_10V', 'MPC'):
            delta = (arr[:, ert, :] - arr[:, METHODS.index(other), :]).mean(axis=1)
            boot = delta[sample].mean(axis=1)
            contrasts['ERT_minus_' + other] = dict(delta_AvgSim=float(delta.mean()), ci95=list(map(float, np.quantile(boot, [.025, .975]))), wins=int((delta > 0).sum()), ties=int((delta == 0).sum()), pairs=len(ids))
        report['subsets'][group] = dict(n=len(ids), methods=metrics, contrasts=contrasts)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--model', choices=MODELS)
    group.add_argument('--judge', action='store_true')
    group.add_argument('--analyze', action='store_true')
    group.add_argument('--audit', action='store_true')
    parser.add_argument('--reuse-caption', type=Path, action='append', default=[])
    parser.add_argument('--smoke', action='store_true', help='Caption one uncached image and retain it for production')
    args = parser.parse_args(argv)
    require_molab()
    root = args.root.resolve()
    os.environ['HF_HOME'] = '/marimo/exp32_model_cache'
    try:
        items = artifact_items(root)
        emit('artifact_audit', adversarial=400, clean_targets=100, status='PASS')
        if args.audit:
            return 0
        load_molab_env(root)
        sys.path.insert(0, str(root))
        from run_attack import Store
        store = Store()
        captions, judge = load_frozen(root)
        if args.model:
            caption_one(args.model, root, captions, items, store, args.reuse_caption, smoke=args.smoke)
        elif args.judge:
            judge_all(root, captions, judge, items, store)
        else:
            sanitized_caption_files(root, captions, items)
            rows = [r for p in (root / 'evaluation/judge').glob('*.jsonl') for r in read_jsonl(p)]
            current_identities = set()
            for model in MODELS:
                current = judge.read_captions(root / 'evaluation/captions' / f'{model}.jsonl')
                for pair in PAIRS:
                    for method in METHODS:
                        ident = judge.identity(model, pair, method, current[(pair, 'clean_target')],
                                               current[(pair, method)], captions.PROTOCOL_SHA256)
                        current_identities.add(judge.digest(ident))
            rows = [r for r in rows if r.get('key') in current_identities
                    and judge.digest(r.get('identity', {})) == r.get('key')]
            report = statistics(rows)
            report['ERT_provenance'] = json.loads((root / 'metadata/ERT_ACCEPTED_IMAGE_HASHES.json').read_bytes())['provenance']
            path = root / 'evaluation/statistics.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2))
            sync_file(store, root, path)
        emit('evaluation_stage_complete', model=args.model, judge=args.judge, analyze=args.analyze)
        return 0
    except EvaluationBlocked as error:
        emit('EVALUATION_BLOCKED', reason=str(error))
        return 4


if __name__ == '__main__':
    raise SystemExit(main())
