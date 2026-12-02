"""Package verified, immutable FOA images and existing caption records for MoLab."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import s2pa_osrt10_frozen_audit as frozen


N20 = frozen.ROOT / frozen.V5 / 'S2PA_OSRT10_frozen_audit_n20'
BANK = N20 / 'foa_n20_clean_llava_bank.json'
BANK_SHA256 = '5ceb95fc0e5c317a9089b6b15dd1c307fe7a5bcfcdd39d8793e7f3f0981d5879'


def caption_cache(comparison, vlm):
    cache = frozen.read_json(comparison, f'evaluation/{vlm}/captions.json')
    if vlm == frozen.GEMMA:
        return cache['captions']
    return {row['image_sha256']: row['caption'] for row in cache.values() if row['status'] == 'ok'}


def package(output):
    base = frozen.ROOT / frozen.V5
    comparison_path = base / frozen.COMPARISON / f'{frozen.COMPARISON}_results.zip'
    sweep_path = base / frozen.SWEEP / f'{frozen.SWEEP}_results.zip'
    clean_path = base / 'dev100_clean_inputs.zip'
    release_path = frozen.ROOT / 'datasets/S2PA_OSRT10_adversarial_images_200.zip'
    frozen.require(frozen.file_sha(BANK) == BANK_SHA256, 'Unexpected n20 LLaVA bank')
    with (
        ZipFile(comparison_path) as comparison, ZipFile(sweep_path) as sweep,
        ZipFile(clean_path) as clean, ZipFile(release_path) as released,
    ):
        raw_manifest = comparison.read('pair_manifest.json')
        frozen.require(sweep.read('pair_manifest.json') == raw_manifest, 'Inconsistent cycle manifest')
        pairs = json.loads(raw_manifest)['pairs']
        frozen.require([p['pair_id'] for p in pairs] == list(range(50)), 'Unexpected FOA pair IDs')
        provenance = frozen.read_json(comparison, 'provenance.json')
        frozen.require(provenance['a_result_zip_sha256'] == frozen.file_sha(sweep_path), 'Sweep hash')
        receipts = frozen.verify_images(
            clean, comparison, sweep, released, pairs, provenance,
            frozen.sha(sweep.read('llava_caption_bank.json')),
        )
        records, judge = frozen.score_records(comparison, receipts)
        by_score = {
            (r['index'], r['victim']): r for r in records if r['method'] == frozen.LOCAL_OT
        }
        captions = {vlm: caption_cache(comparison, vlm) for vlm in frozen.VICTIMS}
        verified_pairs = []
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix('.tmp')
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as bundled:
            for pair, receipt in zip(pairs, receipts, strict=True):
                pair_id = pair['pair_id']
                role_records = {}
                for role in ('source', 'target'):
                    path = f"images/{pair[role]['file']}"
                    raw = clean.read(path)
                    bundled.writestr(path, raw)
                    role_records[role] = dict(path=path, sha256=frozen.sha(raw),
                                              original_sha256=pair[role]['original_sha256'])
                local_name = f'pair_{pair_id:04d}.png'
                local_raw = comparison.read(f'local_ot_images/{local_name}')
                local_path = f'images/evaluated/{pair_id:04d}.png'
                bundled.writestr(local_path, local_raw)
                eval_hash = receipt['arm_sha256'][frozen.LOCAL_OT]
                role_records['evaluated'] = dict(path=local_path, sha256=eval_hash)
                vlms = {}
                for vlm in frozen.VICTIMS:
                    score = by_score[pair_id, vlm]
                    reference = captions[vlm][receipt['target_sha256']]
                    evaluated = captions[vlm][eval_hash]
                    frozen.require(frozen.sha(reference.encode()) == score['reference_caption_sha256'],
                                   f'{pair_id} {vlm} reference caption')
                    frozen.require(frozen.sha(evaluated.encode()) == score['evaluated_caption_sha256'],
                                   f'{pair_id} {vlm} evaluated caption')
                    vlms[vlm] = dict(reference_caption=reference, evaluated_caption=evaluated,
                                     score=score['score'], reference_caption_sha256=score['reference_caption_sha256'],
                                     evaluated_caption_sha256=score['evaluated_caption_sha256'])
                verified_pairs.append(dict(pair_id=pair_id, images=role_records, captions=vlms))
            manifest = {
                'schema': 'foa-n50-fixed-alignment-audit-v1',
                'pair_manifest_sha256': frozen.sha(raw_manifest),
                'comparison_sha256': frozen.file_sha(comparison_path),
                'bank_sha256': BANK_SHA256,
                'historical_judge': judge,
                'historical_loss': 'missing',
                'pairs': verified_pairs,
            }
            bundled.writestr('audit_manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
            bundled.writestr('n20_llava_bank.json', BANK.read_bytes())
        temporary.replace(output)
    print(f'Verified 50 FOA pairs and {len(by_score)} archived caption/score joins.')
    print(f'Wrote {output} ({output.stat().st_size} bytes), SHA-256 {frozen.file_sha(output)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    package(parser.parse_args().output)
