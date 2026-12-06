"""Generate independent LLaVA singleton captions inside MoLab, cache-first."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cohort', type=Path, required=True)
    p.add_argument('--evaluator', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    a = p.parse_args()
    if sys.platform != 'linux' or not Path('/marimo').is_dir():
        raise RuntimeError('Model-backed runs are restricted to MoLab')
    spec = importlib.util.spec_from_file_location('mpc200_evaluation', a.evaluator)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = json.loads((a.cohort / 'manifest.json').read_text())
    destination = a.cohort / 'llava_bank.json'
    identity = dict(model='llava-hf/llava-1.5-7b-hf', revision='b234b804b114d9e37bb655e11cbbb5f5e971b7a9',
                    prompt=module.PROMPT, generation='greedy_nf4_max64',
                    input_zip_sha256=manifest['input_zip_sha256'])
    bank = json.loads(destination.read_text()) if destination.exists() else dict(identity=identity, rows=[])
    if bank['identity'] != identity:
        raise ValueError('LLaVA bank identity mismatch')
    module.MODEL_SETTINGS['llava_bank'] = dict(provider='huggingface', model_id=identity['model'],
                                              revision=identity['revision'], quantization='nf4')
    protocol = module.load_protocol(a.protocol, a.cohort, 'gpt-4o-mini', 60, 90000)
    generator = module.load_generator(protocol, 'llava_bank', allow_downloads=True)
    existing = {(r['pair_id'], r['role']): r for r in bank['rows']}
    for pair in manifest['rows']:
        for role, image in pair['images'].items():
            pid = pair['pair_id']
            if (pid, role) in existing:
                row = existing[pid, role]
                if row['crop_rgb_sha256'] != image['rgb_sha256'] or row['status'] != 'complete':
                    raise ValueError('Existing caption does not match this cohort')
                continue
            generated, = generator.generate_batch([a.cohort / image['member']])
            if generated.get('status') != 'ok' or not generated.get('caption', '').strip():
                raise RuntimeError('LLaVA caption failed: ' + str((pid, role)))
            text = generated['caption']
            row = dict(pair_id=pid, mpc_id=pair['mpc_id'], role=role, caption=text, status='complete',
                       caption_sha256=hashlib.sha256(text.encode()).hexdigest(), crop_rgb_sha256=image['rgb_sha256'])
            bank['rows'].append(row)
            module.write_json(destination, bank)
            print(json.dumps(dict(event='llava_bank_caption', pair=pid, role=role,
                                  completed=len(bank['rows']), total=400)), flush=True)


if __name__ == '__main__':
    main()
