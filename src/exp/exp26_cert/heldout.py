"""Exp26 optional held-out readout. Never used in optimisation; a failure here never fails the run.

Local cache only (local_files_only=True). It never downloads, and it writes no weights.
Pinned models: openai/clip-vit-large-patch14-336 @ ce19dc912ca5cd21c8a653c79e251e808ccabcd1, and
google/siglip2-base-patch16-224 (the cached snapshot folder must start with 75de2d55).
Per image (every run's adv.png and Exp16's): cos(adv, target image), cos(adv, source image) and the
margin cos_target - cos_source. An absent model gives {"status": "not_cached"}.

Run: python heldout.py --run-root <run> --inputs-dir <inputs> [--cache <hf hub cache>]
Writes <run>/heldout.json. Exit code is always 0; errors are recorded in the JSON.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

HELDOUT_MODELS = (
    dict(name='clip_l336', repo='openai/clip-vit-large-patch14-336',
         revision='ce19dc912ca5cd21c8a653c79e251e808ccabcd1', prefix=None),
    dict(name='siglip2_b16', repo='google/siglip2-base-patch16-224', revision=None, prefix='75de2d55'),
)
PAIRS = tuple(range(20))
ARMS = ('E26A_10V', 'E26B_10V_OT', 'E26C_10V_ERT', 'E26D_10V_CERT')


def cached_snapshot(entry, cache):
    """Path of a cached snapshot, or None. Never contacts the network."""
    folder = Path(cache) / ('models--' + entry['repo'].replace('/', '--')) / 'snapshots'
    if entry.get('revision'):
        from huggingface_hub import snapshot_download
        try:
            return Path(snapshot_download(entry['repo'], revision=entry['revision'], local_files_only=True,
                                          cache_dir=str(cache)))
        except Exception:
            return None
    if not folder.is_dir():
        return None
    for candidate in sorted(folder.iterdir()):
        if candidate.is_dir() and candidate.name.startswith(entry['prefix']):
            return candidate
    return None


def load_encoder(snapshot):
    import transformers
    processor = transformers.AutoProcessor.from_pretrained(str(snapshot), local_files_only=True)
    model = transformers.AutoModel.from_pretrained(str(snapshot), local_files_only=True).eval()
    return processor, model


def image_feature(processor, model, path):
    import torch
    from PIL import Image
    with Image.open(path) as image:
        inputs = processor(images=[image.convert('RGB')], return_tensors='pt')
    with torch.no_grad():
        feature = model.get_image_features(**inputs)
    if hasattr(feature, 'pooler_output'):
        feature = feature.pooler_output
    return torch.nn.functional.normalize(feature.float(), dim=-1)[0]


def image_list(run_root, inputs_dir):
    """(label, pair, path) for every adv.png of every arm plus Exp16's reference image."""
    items = []
    for pid in PAIRS:
        for arm in ARMS:
            path = run_root / arm / f'{pid:04d}' / 'adv.png'
            if path.exists():
                items.append((arm, pid, path))
        reference = inputs_dir / 'reference' / f'{pid:04d}' / 'adv.png'
        if reference.exists():
            items.append(('Exp16', pid, reference))
    return items


def run(run_root, inputs_dir, cache):
    import torch  # noqa: F401  (the readout needs torch; absence is recorded below)
    summary = dict(status='not_cached', models={}, rows=[])
    items = image_list(Path(run_root), Path(inputs_dir))
    for entry in HELDOUT_MODELS:
        snapshot = cached_snapshot(entry, cache)
        if snapshot is None:
            summary['models'][entry['name']] = dict(status='not_cached', repo=entry['repo'])
            continue
        try:
            processor, model = load_encoder(snapshot)
            target_features = {}
            source_features = {}
            for pid in PAIRS:
                target_features[pid] = image_feature(processor, model, Path(inputs_dir) / 'images' / 'target'
                                                     / f'{pid:04d}.png')
                source_features[pid] = image_feature(processor, model, Path(inputs_dir) / 'images' / 'source'
                                                     / f'{pid:04d}.png')
            for arm, pid, path in items:
                feature = image_feature(processor, model, path)
                cos_t = float(feature @ target_features[pid])
                cos_s = float(feature @ source_features[pid])
                summary['rows'].append(dict(model=entry['name'], arm=arm, pair_id=pid, cos_target=cos_t,
                                            cos_source=cos_s, margin=cos_t - cos_s))
            summary['models'][entry['name']] = dict(status='ok', repo=entry['repo'], revision=entry.get('revision'))
        except Exception as exc:  # recorded, not fatal
            summary['models'][entry['name']] = dict(status='error', repo=entry['repo'],
                                                    error=f'{type(exc).__name__}: {str(exc)[:200]}')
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
    args = parser.parse_args(argv)
    cache = args.cache
    if cache is None:
        import os
        cache = os.environ.get('HF_HUB_CACHE') or str(Path.home() / '.cache' / 'huggingface' / 'hub')
    try:
        summary = run(args.run_root, args.inputs_dir, cache)
    except Exception:
        summary = dict(status='error', models={}, rows=[], error=traceback.format_exc()[-1500:])
    args.run_root.mkdir(parents=True, exist_ok=True)
    (args.run_root / 'heldout.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n',
                                                encoding='utf-8')
    print(f"heldout status={summary['status']}", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
