"""Generate a shared LLaVA caption bank and run both LadderLoss arms on prepared pairs."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import h57_osrt_text_ablation as experiment


LLAVA = 'llava-hf/llava-1.5-7b-hf'
LLAVA_REVISION = 'b234b804b114d9e37bb655e11cbbb5f5e971b7a9'
PROMPT = 'Describe this image in one concise sentence, no longer than 20 words.'


def caption_bank(inputs, manifest, out):
    destination = out / 'llava_caption_bank.json'
    identity = dict(model=LLAVA, revision=LLAVA_REVISION, prompt=PROMPT, decoding='greedy',
                    seed=0, precision='nf4', manifest_sha256=experiment.file_hash(inputs / 'manifest.json'))
    bank = json.loads(destination.read_text(encoding='utf-8')) if destination.exists() else {
        'identity': identity, 'rows': {},
    }
    if bank['identity'] != identity:
        raise ValueError('Caption bank identity changed. Use a new output directory.')
    keys = [(row['pair_id'], role, inputs / row[role]['file'])
            for row in manifest for role in ('source', 'target')]
    pending = [(pid, role, path) for pid, role, path in keys if f'{pid:04d}/{role}' not in bank['rows']]
    if pending:
        import torch
        sys.path.insert(0, str(experiment.EVAL))
        from eval_worker import load_protocol

        torch.manual_seed(0)
        settings = dict(judge_model='gpt-4o', judge_rpm=12, judge_tpm=8000,
                        success_threshold=0.3, success_operator='>=')
        protocol = load_protocol(experiment.EVAL, {'evaluation': settings}, LLAVA)
        protocol.TRACE_LOG_PATH = out / 'llava_trace.jsonl'
        config = SimpleNamespace(provider='huggingface', model_id=LLAVA, revision=LLAVA_REVISION,
                                 quantization='nf4', attention='sdpa', prompt=PROMPT, max_new_tokens=64)
        generator = protocol.CaptionGenerator(SimpleNamespace(caption=config))
        for pid, role, path in pending:
            generated, = generator.generate_batch([path])
            if generated.get('status') != 'ok':
                raise RuntimeError(f'Caption failed for {pid:04d}/{role}: {generated.get("error")}')
            bank['rows'][f'{pid:04d}/{role}'] = generated['caption']
            experiment.write_json(destination, bank)
            print(f'Captioned {pid:04d}/{role}', flush=True)
    return destination, bank['rows']


def main():
    import numpy as np
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--stage', choices=('bank', 'attack', 'captions', 'evaluate'), required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    args.gemma_revision = experiment.MODELS['Gemma-3-4B'][1]
    manifest_path = args.inputs / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))['pairs']
    if tuple(row['pair_id'] for row in manifest) != experiment.PAIRS:
        raise ValueError('Expected exactly 20 pairs ordered by pair ID.')
    pairs = {}
    for row in manifest:
        images = {}
        for role in ('source', 'target'):
            path = args.inputs / row[role]['file']
            if experiment.file_hash(path) != row[role]['sha256']:
                raise ValueError(f'Prepared image hash mismatch for {path}')
            with Image.open(path) as image:
                images[role] = np.array(image.convert('RGB'))
            if images[role].shape != (224, 224, 3):
                raise ValueError(f'Expected 224x224 RGB input at {path}')
        pairs[row['pair_id']] = {'images': images}
    experiment.write_json(args.out / 'pair_manifest.json', {'pairs': manifest})
    if args.stage in ('captions', 'evaluate'):
        experiment.evaluate(args, None, pairs)
        return
    args.captions, captions = caption_bank(args.inputs, manifest, args.out)
    if args.stage == 'bank':
        return
    offline = {key: os.environ.get(key) for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
    import h57_osr_worker_v4 as osr
    for key, value in offline.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    args.inputs = manifest_path
    source_captions = {}
    for pid, pair in pairs.items():
        pair['target_caption'] = captions[f'{pid:04d}/target']
        source_captions[pid] = {'caption': captions[f'{pid:04d}/source']}
    experiment.attack_and_score(args, None, pairs, source_captions, osr)


if __name__ == '__main__':
    main()
