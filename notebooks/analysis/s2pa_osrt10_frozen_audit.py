"""Audit frozen S2PA OSRT10 results for FOA pairs 0000–0019 without inference."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from io import BytesIO, StringIO
from pathlib import Path
from random import Random
from statistics import mean
from zipfile import ZipFile

from PIL import Image, ImageChops


ROOT = Path(__file__).resolve().parents[2]
V5 = Path('outputs/v5')
SWEEP = 'S2PA_OSRT10_layer_sweep_n50_heldout_v2'
COMPARISON = 'S2PA_OSRT10_released_local_ot_vs_a_n50'
A = 'mid1_last_text0.4_beta1'
LOCAL_OT = 'local_ot'
GEMMA = 'Gemma-3-4B-Ollama'
VICTIMS = ('InternVL3-8B', 'Qwen3-VL-8B', GEMMA)
JUDGE = 'gpt-4o-mini-2024-07-18'
THRESHOLDS = (0.3, 0.5, 0.7)
PAIR_IDS = range(20)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(archive, name):
    return json.loads(archive.read(name))


def read_jsonl(archive, name):
    return [json.loads(line) for line in archive.read(name).splitlines()]


def rgb_png(data, label):
    with Image.open(BytesIO(data)) as image:
        require((image.format, image.mode, image.size) == ('PNG', 'RGB', (224, 224)), label)
        return image.copy()


def clean_crop(data):
    with Image.open(BytesIO(data)) as original:
        image = original.convert('RGB')
    width, height = image.size
    shorter = min(width, height)
    width, height = int(width * 224 / shorter), int(height * 224 / shorter)
    image = image.resize((width, height), Image.Resampling.BICUBIC)
    left, top = round((width - 224) / 2), round((height - 224) / 2)
    return image.crop((left, top, left + 224, top + 224))


def verify_images(clean, comparison, sweep, released, pairs, provenance, bank_sha):
    prepared = {}
    receipts = []
    for pair in pairs:
        index = pair['pair_id']
        name = f'pair_{index:04d}.png'
        for role in ('source', 'target'):
            row = pair[role]
            original = (ROOT / 'datasets/resources/images' / row['original']).read_bytes()
            data = clean.read(f"images/{row['file']}")
            require(sha(original) == row['original_sha256'], f'{index} {role} FOA original hash')
            require(sha(data) == row['sha256'], f'{index} {role} prepared PNG hash')
            prepared[role] = rgb_png(data, f'{index} {role} prepared PNG')
            require(prepared[role].tobytes() == clean_crop(original).tobytes(), f'{index} {role} pixels')

        target = comparison.read(f'targets/{name}')
        require(sweep.read(f'targets/{name}') == target, f'{index} archived target provenance')
        require(rgb_png(target, name).tobytes() == prepared['target'].tobytes(), f'{index} archived target pixels')
        baseline = comparison.read(f'{A}_images/{name}')
        require(sweep.read(f'{A}_images/{name}') == baseline, f'{index} baseline provenance')
        receipt = read_json(sweep, f'{A}_images/pair_{index:04d}.json')
        require(receipt['sha256'] == sha(baseline), f'{index} baseline receipt image hash')
        require(receipt['identity']['inputs'] == sha(sweep.read('pair_manifest.json')), f'{index} receipt inputs')
        require(receipt['identity']['captions'] == bank_sha, f'{index} receipt captions')
        require(receipt['arm'] == {'middle': 1, 'text_weight': 0.4, 'beta': 1.0}, f'{index} baseline arm')
        local_ot = comparison.read(f'{LOCAL_OT}_images/{name}')
        require(released.read(f'S2PA_OSRT10_images/{name}') == local_ot, f'{index} Local OT release bytes')
        require(provenance['release_image_sha256'][name] == sha(local_ot), f'{index} Local OT provenance')
        linf = {}
        for method, data in ((A, baseline), (LOCAL_OT, local_ot)):
            difference = ImageChops.difference(prepared['source'], rgb_png(data, f'{index} {method}'))
            linf[method] = max(high for _, high in difference.getextrema())
            require(linf[method] <= 16, f'{index} {method} RGB budget')
        receipts.append({
            'index': index,
            'original_sha256': {role: pair[role]['original_sha256'] for role in prepared},
            'prepared_sha256': {role: pair[role]['sha256'] for role in prepared},
            'target_sha256': sha(target),
            'arm_sha256': {A: sha(baseline), LOCAL_OT: sha(local_ot)},
            'linf_rgb_8bit': linf,
            'baseline_receipt_steps': receipt['steps'],
        })
    return receipts


def score_records(comparison, images):
    scores = []
    protocols = set()
    judge_responses = [row for row in read_jsonl(comparison, 'logs/gemma_ollama_trace.jsonl')
                       if row['stage'] == 'judge' and row['event'] == 'response_received']
    require(judge_responses and {row['model'] for row in judge_responses} == {JUDGE}, 'Gemma judge trace')
    for victim in VICTIMS:
        prefix = f'evaluation/{victim}'
        cache = read_json(comparison, f'{prefix}/captions.json')
        if victim == GEMMA:
            captions = cache['captions']
            records = read_json(comparison, f'{prefix}/pair_scores.json')
            score_cache = read_json(comparison, f'{prefix}/scores.json')
        else:
            captions = {row['image_sha256']: row['caption'] for row in cache.values() if row['status'] == 'ok'}
            require(len(captions) == len(cache), f'{victim} duplicate or incomplete caption cache')
            records = read_jsonl(comparison, f'{prefix}/scores.jsonl')
        rows = {(row['index'], row['method']): row for row in records}
        require(len(rows) == len(records), f'{victim} duplicate score row')
        for image in images:
            index = image['index']
            target_hash = image['target_sha256']
            target_caption = captions[target_hash]
            for method, adv_hash in image['arm_sha256'].items():
                row = rows[index, method]
                adv_caption = captions[adv_hash]
                if victim == GEMMA:
                    require((row['target'], row['adversarial']) == (target_hash, adv_hash), f'{victim} {index} image join')
                    score_id = sha(json.dumps([target_caption, adv_caption]).encode())
                    require(row['score_id'] == score_id and row['score'] == score_cache[score_id], f'{victim} {index} cache')
                else:
                    require(row['status'] == 'ok' and row['model'] == victim, f'{victim} {index} score status')
                    require((row['target'], row['adversarial']) == (target_caption, adv_caption), f'{victim} {index} caption join')
                    judge = row['judge']
                    require(judge['model'] == 'gpt-4o-mini' and judge['operator'] == '>=', f'{victim} judge protocol')
                    require(judge['threshold'] == 0.3 and judge['temperature'] == 0, f'{victim} judge settings')
                    require(row['response']['model'] == JUDGE, f'{victim} judge snapshot')
                    protocols.add(judge['protocol_sha256'])
                require(0 <= row['score'] <= 1, f'{victim} {index} invalid score')
                scores.append({'victim': victim, 'index': index, 'method': method, 'score': row['score'],
                               'reference_caption_sha256': sha(target_caption.encode()),
                               'evaluated_caption_sha256': sha(adv_caption.encode())})
    require(len(protocols) == 1, 'Mixed InternVL/Qwen judge protocols')
    return scores, {
        'api_model': 'gpt-4o-mini',
        'cached_snapshot': JUDGE,
        'internvl_qwen_protocol_sha256': protocols.pop(),
        'gemma_trace_response_count_archive_wide': len(judge_responses),
        'gemma_per_pair_provenance': 'Caption and score-cache hashes; archive-wide response trace',
    }


def caption_coverage(eda, images):
    manifest = list(csv.DictReader(StringIO(eda.read('manifest.csv').decode())))
    captions = read_jsonl(eda, 'captions.jsonl')
    counts = Counter(row['image_id'] for row in captions if row['text'].strip())
    eda_hashes = {row['sha256'] for row in manifest if counts[row['image_id']] == 10}
    one_caption_path = ROOT / V5 / 'eda_h57_llava_dev100_caption_bank.json'
    bank = json.loads(one_caption_path.read_text(encoding='utf-8'))
    one_caption_hashes = Counter(row['raw_sha256'] for row in bank['rows'] if not row['invalid_reasons'])
    original = [value for image in images for value in image['original_sha256'].values()]
    prepared = [value for image in images for value in image['prepared_sha256'].values()]
    return {
        'clean_images': len(original),
        'eda_ten_caption_images': len(eda_hashes),
        'eda_ten_caption_original_hash_matches': sum(value in eda_hashes for value in original),
        'eda_ten_caption_prepared_hash_matches': sum(value in eda_hashes for value in prepared),
        'dev100_one_caption_original_hash_matches': sum(one_caption_hashes[value] == 1 for value in original),
        'dev100_caption_bank_sha256': file_sha(one_caption_path),
    }


def summarize(scores):
    summary = {}
    for victim in (*VICTIMS, 'pooled'):
        rows = [row for row in scores if victim == 'pooled' or row['victim'] == victim]
        by_arm = {method: {(row['index'], row['victim']): row['score'] for row in rows if row['method'] == method}
                  for method in (A, LOCAL_OT)}
        baseline, local = by_arm[A], by_arm[LOCAL_OT]
        require(baseline.keys() == local.keys(), f'{victim} paired score coverage')
        delta = {key: local[key] - value for key, value in baseline.items()}
        per_pair = [mean(change for (index, _), change in delta.items() if index == pair) for pair in PAIR_IDS]
        rng = Random(20261127)
        resampled = sorted(mean(rng.choices(per_pair, k=len(per_pair))) for _ in range(10_000))
        summary[victim] = {
            'paired_scores': len(delta),
            'arm_summaries': {method: {'mean_score': mean(values.values()), 'at_or_above': {
                str(threshold): sum(value >= threshold for value in values.values()) for threshold in THRESHOLDS}}
                for method, values in by_arm.items()},
            'local_ot_minus_a_mean_score': mean(delta.values()),
            'local_ot_minus_a_bootstrap_95_percent_interval': [resampled[250], resampled[9749]],
        }
    return summary


def audit():
    paths = {
        'comparison': V5 / COMPARISON / f'{COMPARISON}_results.zip',
        'sweep': V5 / SWEEP / f'{SWEEP}_results.zip',
        'clean': V5 / 'dev100_clean_inputs.zip',
        'released': Path('datasets/S2PA_OSRT10_adversarial_images_200.zip'),
        'eda': Path('outputs/analysis/embedding-text/gt_eda_captions.zip'),
    }
    archives = {name: {'path': path.as_posix(), 'sha256': file_sha(ROOT / path)} for name, path in paths.items()}
    with ExitStack() as stack:
        comparison, sweep, clean, released, eda = [stack.enter_context(ZipFile(ROOT / path)) for path in paths.values()]
        provenance = read_json(comparison, 'provenance.json')
        require(provenance['a_result_zip_sha256'] == archives['sweep']['sha256'], 'Baseline archive provenance')
        manifest = comparison.read('pair_manifest.json')
        require(sweep.read('pair_manifest.json') == manifest, 'Baseline and comparison pair manifests')
        pairs = json.loads(manifest)['pairs'][:len(PAIR_IDS)]
        require([pair['pair_id'] for pair in pairs] == list(PAIR_IDS), 'Ordered FOA pair IDs')
        config = read_json(comparison, 'config.json')['evaluation']
        require(config['judge_model'] == 'gpt-4o-mini' and config['success_threshold'] == 0.3, 'Archived judge config')
        images = verify_images(clean, comparison, sweep, released, pairs, provenance,
                               sha(sweep.read('llava_caption_bank.json')))
        scores, judge = score_records(comparison, images)
        return {
            'scope': 'Read-only audit of frozen images and archived judge scores for FOA pairs 0000–0019.',
            'input_archives': archives,
            'image_receipts': images,
            'judge': judge,
            'paired_score_summary': summarize(scores),
            'bootstrap': {'resampling_unit': 'FOA pair with all included victim scores', 'resamples': 10_000, 'seed': 20261127},
            'score_records': scores,
            'caption_bank_coverage': caption_coverage(eda, images),
            'archive_limitations': [provenance['interpretation'],
                                    'Archives retain evaluation traces and baseline image receipts. Detailed per-step optimizer telemetry is absent.'],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"Verified {len(result['image_receipts'])} FOA pairs and {len(result['score_records'])} cached scores.")


if __name__ == '__main__':
    main()
