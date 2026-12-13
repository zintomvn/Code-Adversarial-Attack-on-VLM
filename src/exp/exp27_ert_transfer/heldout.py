"""Exp27 held-out readout (Stage 1b). Measurement only: never used in optimisation, selection or the surrogates.

Three image encoders, image features only (no text), each with its own image processor on the uint8 PNG:
  clip_l336     openai/clip-vit-large-patch14-336 @ ce19dc912ca5cd21c8a653c79e251e808ccabcd1 (full revision pinned)
  siglip2_b16   google/siglip2-base-patch16-224; the revision resolved inside MoLab must start with 75de2d55
  siglip_so400m google/siglip-so400m-patch14-384 @ 9fdffc58afc957d1a03a25b10dba0329ab15c2a3
Per run (every adv.png of the three arms, pairs 20..59) and per encoder: cos(adv, clean target),
cos(adv, clean source) and margin = cos_target - cos_source. The cohort mean margin M is computed in analyze.py.

Weights missing from the run's HF cache are fetched only when --allow-downloads is given (the MoLab supervisor passes
it; local tests never do). A revision that does not start with its prefix stops that encoder only, and the other
encoders continue. The exit code is always 0; every error is recorded in heldout.json.

Run: python heldout.py --run-root <run> --inputs-dir <inputs> [--cache <hf hub cache>] [--allow-downloads]
Writes <run>/heldout.json.
"""
import argparse
import hashlib
import json
import re
import sys
import traceback
from pathlib import Path

SCHEMA = 'exp27-heldout-v1'
HELDOUT_MODELS = (
    dict(name='clip_l336', repo='openai/clip-vit-large-patch14-336',
         revision='ce19dc912ca5cd21c8a653c79e251e808ccabcd1', prefix='ce19dc91'),
    dict(name='siglip2_b16', repo='google/siglip2-base-patch16-224', revision=None, prefix='75de2d55'),
    dict(name='siglip_so400m', repo='google/siglip-so400m-patch14-384',
         revision='9fdffc58afc957d1a03a25b10dba0329ab15c2a3', prefix='9fdffc58'),
)
ARMS = ('E27A_10V', 'E27B_10V_OT', 'E27C_10V_ERT')
PAIRS = tuple(range(20, 60))
IGNORE_WEIGHTS = ('*.msgpack', '*.h5', '*.ot', '*.onnx', '*.gguf')


def require_molab():
    if not sys.platform.startswith('linux') or not Path('/marimo').is_dir():
        raise RuntimeError('E27_NOT_MOLAB: pretrained execution and downloads require MoLab')


class NotCached(RuntimeError):
    """The encoder is absent from the cache and downloads are not allowed."""


class RevisionMismatch(ValueError):
    """The resolved revision does not start with the prefix the protocol pins."""


def check_revision(resolved, prefix):
    if not isinstance(resolved, str) or not re.fullmatch(r'[0-9a-f]{40}', resolved) or not resolved.startswith(prefix):
        raise RevisionMismatch(f'resolved revision {resolved!r} does not start with {prefix}')
    return resolved


def cached_snapshot(repo, prefix, cache):
    """Path of a cached snapshot whose folder name starts with prefix, or None. Never contacts the network."""
    folder = Path(cache) / ('models--' + repo.replace('/', '--')) / 'snapshots'
    if not folder.is_dir():
        return None
    for candidate in sorted(folder.iterdir()):
        if candidate.is_dir() and candidate.name.startswith(prefix):
            return candidate
    return None


def resolve_snapshot(entry, cache, allow_downloads, resolve=None, fetch=None):
    """(snapshot path, full revision). Cache first; then, only when allowed, resolve the revision inside MoLab,
    check its prefix, and download that revision into the cache. resolve/fetch are injected by tests."""
    local = cached_snapshot(entry['repo'], entry.get('revision') or entry['prefix'], cache)
    if local is not None:
        return local, check_revision(local.name, entry['prefix'])
    if not allow_downloads:
        raise NotCached(f"{entry['repo']} is not in the cache")
    if resolve is None:
        require_molab()
        from huggingface_hub import HfApi
        resolve = lambda repo: HfApi().model_info(repo).sha  # noqa: E731  (the main branch commit, inside MoLab)
    if fetch is None:
        require_molab()
        from huggingface_hub import snapshot_download
        fetch = lambda repo, revision: Path(snapshot_download(  # noqa: E731
            repo, revision=revision, cache_dir=str(cache), ignore_patterns=list(IGNORE_WEIGHTS)))
    revision = entry['revision'] or resolve(entry['repo'])
    check_revision(revision, entry['prefix'])
    return Path(fetch(entry['repo'], revision)), revision


def load_encoder(snapshot):
    """Processor, model and the processor config (the image processor part) for one local snapshot."""
    require_molab()
    import torch
    import transformers
    processor = transformers.AutoProcessor.from_pretrained(str(snapshot), local_files_only=True)
    model = transformers.AutoModel.from_pretrained(str(snapshot), local_files_only=True).eval()
    model.to('cuda' if torch.cuda.is_available() else 'cpu')
    image_processor = getattr(processor, 'image_processor', processor)
    return processor, model, image_processor.to_dict()


def image_feature(processor, model, path):
    import torch
    from PIL import Image
    with Image.open(path) as image:
        inputs = processor(images=[image.convert('RGB')], return_tensors='pt')
    with torch.no_grad():
        inputs = {k: v.to(next(model.parameters()).device) for k, v in inputs.items()}
        feature = model.get_image_features(**inputs)
    if hasattr(feature, 'pooler_output'):
        feature = feature.pooler_output
    return torch.nn.functional.normalize(feature.float(), dim=-1)[0]


def config_sha256(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode('utf-8')).hexdigest()


def image_list(run_root):
    """(arm, pair, path) for every existing adv.png of the production runs."""
    items = []
    for arm in ARMS:
        for pid in PAIRS:
            path = Path(run_root) / arm / f'{pid:04d}' / 'adv.png'
            if path.exists():
                items.append((arm, pid, path))
    return items


def measure_rows(name, featurize, items, inputs_dir):
    """Pure measurement: featurize(path) -> unit feature. Returns the rows for one encoder."""
    inputs_dir = Path(inputs_dir)
    target, source = {}, {}
    for pid in sorted({item[1] for item in items}):
        target[pid] = featurize(inputs_dir / 'images' / 'target' / f'{pid:04d}.png')
        source[pid] = featurize(inputs_dir / 'images' / 'source' / f'{pid:04d}.png')
    rows = []
    for arm, pid, path in items:
        feature = featurize(path)
        cos_target = float(feature @ target[pid])
        cos_source = float(feature @ source[pid])
        rows.append(dict(model=name, arm=arm, pair_id=pid, cos_target=cos_target, cos_source=cos_source,
                         margin=cos_target - cos_source))
        if len(rows) == 1 or len(rows) % 20 == 0 or len(rows) == len(items):
            print(json.dumps(dict(event='heldout_measure', model=name, completed=len(rows), total=len(items))), flush=True)
    return rows


def run(run_root, inputs_dir, cache, *, allow_downloads=False, resolve=None, fetch=None, featurizer=None):
    """featurizer(snapshot) -> (featurize(path), processor config). Default: the real encoder on the local snapshot."""
    summary = dict(schema=SCHEMA, status='not_cached', models={}, rows=[], arms=list(ARMS), pairs=list(PAIRS))
    items = image_list(run_root)
    for entry in HELDOUT_MODELS:
        try:
            print(json.dumps(dict(event='heldout_encoder', model=entry['name'], phase='resolve')), flush=True)
            snapshot, revision = resolve_snapshot(entry, cache, allow_downloads, resolve=resolve, fetch=fetch)
            if featurizer is None:
                print(json.dumps(dict(event='heldout_encoder', model=entry['name'], phase='load', revision=revision)), flush=True)
                processor, model, config = load_encoder(snapshot)
                featurize = lambda path, p=processor, m=model: image_feature(p, m, path)  # noqa: E731
            else:
                featurize, config = featurizer(snapshot)
            summary['rows'] += measure_rows(entry['name'], featurize, items, inputs_dir)
            summary['models'][entry['name']] = dict(status='ok', repo=entry['repo'], revision=revision,
                                                    snapshot=str(snapshot), processor_config=config,
                                                    processor_config_sha256=config_sha256(config),
                                                    images=len(items))
            if featurizer is None:
                del featurize, processor, model
                import gc
                import torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        except NotCached:
            summary['models'][entry['name']] = dict(status='not_cached', repo=entry['repo'])
        except RevisionMismatch as exc:
            summary['models'][entry['name']] = dict(status='revision_mismatch', repo=entry['repo'],
                                                    error=str(exc)[:200])
        except Exception as exc:  # recorded, not fatal: the other encoders continue
            summary['models'][entry['name']] = dict(status='error', repo=entry['repo'],
                                                    error=f'{type(exc).__name__}: {str(exc)[:200]}')
        print(json.dumps(dict(event='heldout_encoder_done', model=entry['name'], status=summary['models'][entry['name']]['status'])), flush=True)
    statuses = [m['status'] for m in summary['models'].values()]
    if statuses and all(s == 'ok' for s in statuses):
        summary['status'] = 'ok'
    elif any(s == 'ok' for s in statuses):
        summary['status'] = 'partial'
    elif statuses and all(s == 'not_cached' for s in statuses):
        summary['status'] = 'not_cached'
    else:
        summary['status'] = 'error'
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--inputs-dir', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=None)
    parser.add_argument('--allow-downloads', action='store_true')
    args = parser.parse_args(argv)
    require_molab()
    cache = args.cache
    if cache is None:
        import os
        cache = os.environ.get('HF_HUB_CACHE') or str(Path.home() / '.cache' / 'huggingface' / 'hub')
    try:
        summary = run(args.run_root, args.inputs_dir, cache, allow_downloads=args.allow_downloads)
    except Exception:
        summary = dict(schema=SCHEMA, status='error', models={}, rows=[], error=traceback.format_exc()[-1500:])
    args.run_root.mkdir(parents=True, exist_ok=True)
    (args.run_root / 'heldout.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n',
                                                encoding='utf-8')
    print(f"heldout status={summary['status']} " + ' '.join(
        f"{name}={model['status']}" for name, model in summary.get('models', {}).items()), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
