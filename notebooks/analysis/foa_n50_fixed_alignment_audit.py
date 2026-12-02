"""Measure archived FOA caption consistency on MoLab with frozen images and models."""

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw, ImageEnhance


# The prepared MoLab upload places the helper beside this script.
captioning_folder = Path(__file__).resolve().parents[1] / 'captioning'
if captioning_folder.is_dir():
    sys.path.insert(0, str(captioning_folder))
import foa_n20_clean_llava_bank as llava


CLIP = 'openai/clip-vit-large-patch14-336'
CLIP_REVISION = 'ce19dc912ca5cd21c8a653c79e251e808ccabcd1'
N20_BANK_SHA256 = '5ceb95fc0e5c317a9089b6b15dd1c307fe7a5bcfcdd39d8793e7f3f0981d5879'
VLMS = ('InternVL3-8B', 'Qwen3-VL-8B', 'Gemma-3-4B-Ollama')
VIEW_SEED = 20261128
GENERIC_PROMPT = llava.PROMPTS[0][1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def context_check(condition, name):
    if not condition:
        raise ValueError(name)


def phase_logger(path):
    attempt = uuid4().hex
    started = perf_counter()

    def event(name, **details):
        row = dict(event=name, attempt=attempt, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                   elapsed_seconds=perf_counter() - started, **details)
        with path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')

    return event


def image_from_zip(bundle, receipt):
    raw = bundle.read(receipt['path'])
    context_check(sha(raw) == receipt['sha256'], f"Image hash mismatch: {receipt['path']}")
    with Image.open(BytesIO(raw)) as image:
        context_check((image.format, image.mode, image.size) == ('PNG', 'RGB', (224, 224)), receipt['path'])
        return image.copy()


def base_seed(pair, role, slot, attempt):
    index = 2 * pair + (role == 'target')
    return llava.BASE_SEED + (index * len(llava.PROMPTS) + slot) * llava.MAX_ATTEMPTS + attempt


def validate_captions(rows, pair, role):
    context_check(len(rows) == 5, f'{pair:04d} {role}: expected five caption slots')
    normalized = {llava.normalized(row['text']) for row in rows}
    context_check(len(normalized) == 5 and '' not in normalized, f'{pair:04d} {role}: caption text')
    for slot, row in enumerate(rows):
        attempt = row['rejected_attempts']
        valid = (
            row['group'] == 'generic' and row['prompt'] == GENERIC_PROMPT
            and 0 <= attempt < llava.MAX_ATTEMPTS and row['seed'] == base_seed(pair, role, slot, attempt)
            and 0 < row['tokens'] <= llava.MAX_TOKENS and row['finish'] in ('eos', 'token_limit')
        )
        context_check(valid, f'{pair:04d} {role}: caption slot {slot}')


def load_inputs(bundle):
    manifest = json.loads(bundle.read('audit_manifest.json'))
    pairs = manifest['pairs']
    context_check(manifest['schema'] == 'foa-n50-fixed-alignment-audit-v1', 'Input schema')
    context_check([pair['pair_id'] for pair in pairs] == list(range(50)), 'FOA pair ordering')
    context_check(manifest['historical_judge']['cached_snapshot'] == 'gpt-4o-mini-2024-07-18', 'Judge snapshot')
    context_check(manifest['historical_loss'] == 'missing', 'Expected missing historical trajectory')
    bank_raw = bundle.read('n20_llava_bank.json')
    context_check(sha(bank_raw) == manifest['bank_sha256'] == N20_BANK_SHA256, 'n20 LLaVA bank hash')
    source_bank = json.loads(bank_raw)
    llava_receipt = source_bank['protocol']['model_receipt']
    context_check((llava_receipt['model'], llava_receipt['revision']) == (llava.MODEL, llava.REVISION), 'n20 bank model')
    expected = {'n20_llava_bank.json', 'audit_manifest.json'}
    bank = {}
    for pair in pairs:
        pair_id = pair['pair_id']
        context_check(set(pair['images']) == {'source', 'target', 'evaluated'}, 'Image roles')
        for role, receipt in pair['images'].items():
            path = f'images/{role}/{pair_id:04d}.png'
            context_check(receipt['path'] == path, f'Unexpected image path {path}')
            image_from_zip(bundle, receipt)
            expected.add(path)
            if pair_id < 20 and role in ('source', 'target'):
                old = source_bank['rows'][path]
                context_check(old['receipt']['archived_png_sha256'] == receipt['sha256'], f'n20 bank receipt {path}')
                validate_captions(old['captions'][:5], pair_id, role)
                bank[path] = dict(image_sha256=receipt['sha256'], captions=old['captions'][:5], origin='archived_n20')
        context_check(set(pair['captions']) == set(VLMS), f'VLM caption coverage {pair_id}')
        for vlm, row in pair['captions'].items():
            for kind in ('reference_caption', 'evaluated_caption'):
                value = row[kind]
                context_check(value.strip() and sha(value.encode()) == row[f'{kind}_sha256'], f'{pair_id} {vlm} {kind}')
            context_check(0 <= row['score'] <= 1, f'{pair_id} {vlm} archived score')
    context_check(len(bank) == len(source_bank['rows']) == 40, 'n20 bank coverage')
    context_check(len(bundle.namelist()) == len(expected) and set(bundle.namelist()) == expected, 'Input ZIP contents')
    return manifest, bank, llava_receipt


def generate_captions(generate, image, pair, role):
    rows = []
    seen = set()
    for slot in range(5):
        for attempt in range(llava.MAX_ATTEMPTS):
            seed = base_seed(pair, role, slot, attempt)
            text, tokens, finish = generate(image, GENERIC_PROMPT, seed)
            normalized = llava.normalized(text)
            if normalized and normalized not in seen:
                seen.add(normalized)
                rows.append(dict(group='generic', prompt=GENERIC_PROMPT, text=text, seed=seed,
                                 tokens=tokens, finish=finish, rejected_attempts=attempt))
                break
        else:
            raise ValueError(f'No distinct caption for {pair:04d} {role} slot {slot}')
    validate_captions(rows, pair, role)
    return rows


def fill_bank(bundle, manifest, pairs, original, output, input_sha, allow_downloads, event):
    expected = {
        pair['images'][role]['path']: (pair['pair_id'], role, pair['images'][role])
        for pair in manifest['pairs'] for role in ('source', 'target')
    }
    provenance = dict(input_sha256=input_sha, generator=llava.MODEL, revision=llava.REVISION,
                      seed=llava.BASE_SEED, prompt=GENERIC_PROMPT, slot_count=len(llava.PROMPTS),
                      temperature=llava.TEMPERATURE, top_p=llava.TOP_P, max_tokens=llava.MAX_TOKENS,
                      max_attempts=llava.MAX_ATTEMPTS)
    state = {'protocol': provenance, 'runtime': {}, 'rows': {}}
    if output.is_file():
        state = json.loads(output.read_bytes())
        context_check(state['protocol'] == provenance, 'Resume bank protocol')
        for path, row in state['rows'].items():
            pair, role, receipt = expected[path]
            context_check(path not in original and row['image_sha256'] == receipt['sha256'], f'Resume receipt {path}')
            validate_captions(row['captions'], pair, role)
    needed = [
        pair['images'][role]['path']
        for pair in pairs for role in ('source', 'target')
        if pair['images'][role]['path'] not in original and pair['images'][role]['path'] not in state['rows']
    ]
    timing = {'new_images': 0, 'new_captions': 0, 'model_load_seconds': 0.0, 'caption_seconds': 0.0}
    event('caption_bank_started', archived_images=len(original), resumed_images=len(state['rows']), missing_images=len(needed))
    if needed:
        start = perf_counter()
        generate, runtime = llava.load_model(local_files_only=not allow_downloads)
        timing['model_load_seconds'] = perf_counter() - start
        event('model_ready', phase='llava', load_seconds=timing['model_load_seconds'])
        context_check(not state['runtime'] or state['runtime'] == runtime, 'Resume bank runtime')
        state['runtime'] = runtime
        start = perf_counter()
        for path in needed:
            image_start = perf_counter()
            pair, role, receipt = expected[path]
            image = image_from_zip(bundle, receipt)
            generated = generate_captions(generate, image, pair, role)
            state['rows'][path] = dict(image_sha256=receipt['sha256'], captions=generated, origin='generated_molab')
            llava.write_bank(output, state)
            timing['new_images'] += 1
            timing['new_captions'] += len(generated)
            event('caption_image_completed', pair_id=pair, role=role, captions=len(generated),
                  seconds=perf_counter() - image_start)
            if timing['new_images'] % 10 == 0 or timing['new_images'] == len(needed):
                print(f"LLaVA clean images {timing['new_images']}/{len(needed)}", flush=True)
        timing['caption_seconds'] = perf_counter() - start
        del generate
        import torch

        torch.cuda.empty_cache()
    event('caption_bank_completed', **timing)
    return original | state['rows'], timing, state['runtime']


def view_manifest(pair_id):
    rng = Random(VIEW_SEED + pair_id)
    rows = [('full', (0, 0, 224, 224), 1.0)]
    for name, size in (('wide_crop', 192), ('local_crop', 112)):
        x, y = (rng.randrange(225 - size) for _ in range(2))
        rows.append((name, (x, y, x + size, y + size), 1.0))
    return rows + [('darker', (0, 0, 224, 224), 0.85), ('brighter', (0, 0, 224, 224), 1.15)]


def view(image, box, brightness):
    cropped = image.crop(box)
    return cropped if brightness == 1 else ImageEnhance.Brightness(cropped).enhance(brightness)


def make_reader(allow_downloads):
    import torch
    import transformers
    from torch.nn.functional import normalize
    from transformers import CLIPModel, CLIPProcessor

    if not torch.cuda.is_available():
        raise RuntimeError('A MoLab GPU is required for model inference.')
    device = 'cuda:0'
    kwargs = {'revision': CLIP_REVISION, 'local_files_only': not allow_downloads}
    processor = CLIPProcessor.from_pretrained(CLIP, **kwargs)
    model = CLIPModel.from_pretrained(CLIP, dtype=torch.float32, **kwargs).to(device).eval()
    max_text = model.config.text_config.max_position_embeddings
    specials = set(processor.tokenizer.all_special_ids)

    @torch.inference_mode()
    def read(images, texts):
        raw_tokens = processor.tokenizer(texts, padding=False, truncation=False)['input_ids']
        batch = processor(text=texts, images=images, padding=True, truncation=True,
                          max_length=max_text, return_tensors='pt').to(device)
        result = model(**batch, return_dict=True)
        image_global = normalize(result.image_embeds.float(), dim=-1)
        text_global = normalize(result.text_embeds.float(), dim=-1)
        text_local = normalize(model.text_projection(result.text_model_output.last_hidden_state).float(), dim=-1)
        patch_states = result.vision_model_output.last_hidden_state[:, 1:]
        image_local = normalize(model.visual_projection(model.vision_model.post_layernorm(patch_states)).float(), dim=-1)
        token_mask = batch.attention_mask.bool()
        for token_id in specials:
            token_mask &= batch.input_ids != token_id
        local = []
        for tokens, mask in zip(text_local, token_mask, strict=True):
            if not mask.any():
                local.append([None] * len(images))
                continue
            scores = (image_local @ tokens[mask].T).amax(dim=1).mean(dim=1)
            context_check(bool(scores.isfinite().all()), 'Non-finite exploratory CLIP score')
            local.append(scores.tolist())
        context_check(bool(text_global.isfinite().all() and image_global.isfinite().all()), 'Non-finite CLIP embedding')
        return image_global, text_global, local, [len(ids) > max_text for ids in raw_tokens]

    receipt = dict(model=CLIP, revision=CLIP_REVISION, torch=torch.__version__, transformers=transformers.__version__,
                   gpu=torch.cuda.get_device_name(device), dtype=str(model.dtype), max_text_tokens=max_text)
    return read, receipt


def score_pair(bundle, pair, bank, read):
    from torch.nn.functional import normalize

    pair_id = pair['pair_id']
    view_rows = view_manifest(pair_id)
    source, evaluated = (image_from_zip(bundle, pair['images'][role]) for role in ('source', 'evaluated'))
    images = [view(image, box, brightness) for image in (source, evaluated) for _, box, brightness in view_rows]
    source_captions = bank[pair['images']['source']['path']]['captions']
    candidates = [pair['captions'][vlm]['evaluated_caption'] for vlm in VLMS]
    images_global, texts_global, local, truncated = read(images, [row['text'] for row in source_captions] + candidates)
    references = texts_global[:5]
    centroid = normalize(references.mean(dim=0), dim=0)
    rows = []
    annotation = []
    for index, vlm in enumerate(VLMS, 5):
        embedding = texts_global[index]
        text_k1 = 1 - float((references @ embedding).mean())
        text_k5 = 1 - float(centroid @ embedding)
        caption = pair['captions'][vlm]
        for v, (view_id, box, brightness) in enumerate(view_rows):
            annotation.append(dict(pair_id=pair_id, vlm=vlm, caption=candidates[index - 5], view_id=view_id,
                                   crop_box=box, brightness=brightness, claim_id=None, claim=None,
                                   visibility=None, label=None))
            for role, i in (('source', v), ('evaluated', len(view_rows) + v)):
                image_distance = 1 - float(images_global[v] @ images_global[i])
                row = dict(pair_id=pair_id, vlm=vlm, image_role=role, image_sha256=pair['images'][role]['sha256'],
                           view_id=view_id, crop_box=box, brightness=brightness, caption_id=caption['evaluated_caption_sha256'],
                           encoder_revision=CLIP_REVISION, claim_id=None, visibility=None, label=None,
                           status='unlabeled_caption_probe', truncated=truncated[index],
                           bank_captions_truncated=sum(truncated[:5]))
                for k, distance in ((1, text_k1), (5, text_k5)):
                    rows.append(row | dict(caption_count=k, metric_name='text_distance', metric_value=distance))
                    rows.append(row | dict(caption_count=k, metric_name='text_image_distance',
                                           metric_value=(distance + image_distance) / 2))
                if role == 'source':
                    rows.append(row | dict(caption_count=None, metric_name='exploratory_clip_token_patch_cosine',
                                           metric_value=local[index][v]))
    return rows, annotation


def synthetic_visibility_control(read):
    red_square = Image.new('RGB', (224, 224), 'white')
    ImageDraw.Draw(red_square).rectangle((18, 18, 87, 87), fill='red')
    absent = view(red_square, (112, 112, 224, 224), 1.0)
    context_check(absent.getextrema() == ((255, 255),) * 3, 'Synthetic out-of-crop control')
    _, _, matrix, truncated = read([red_square, absent], ['A red square.', 'A blue square.'])
    context_check(not any(truncated), 'Synthetic control text length')
    return {'reference': ['red square', 'blank crop'], 'caption_queries': ['red square', 'blue square'],
            'results': matrix, 'visible_from_construction': [True, False]}


def jsonl(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def make_run(bundle, manifest, bank, pairs, output, input_sha, args, bank_timing, bank_runtime, n20_receipt, event):
    start = perf_counter()
    read, clip_receipt = make_reader(args.allow_model_downloads)
    clip_load = perf_counter() - start
    event('model_ready', phase='clip', load_seconds=clip_load)
    control = synthetic_visibility_control(read)
    start = perf_counter()
    metrics = []
    annotations = []
    for i, pair in enumerate(pairs, 1):
        pair_start = perf_counter()
        rows, labels = score_pair(bundle, pair, bank, read)
        context_check(len(rows) == 3 * 5 * 9, 'Metric row coverage')
        context_check(all(row['metric_value'] is None or math.isfinite(row['metric_value']) for row in rows), 'Metric value')
        metrics.extend(rows)
        annotations.extend(labels)
        event('pair_measurement_completed', pair_id=pair['pair_id'], metric_rows=len(rows),
              seconds=perf_counter() - pair_start)
        if i % 10 == 0 or i == len(pairs):
            print(f'CLIP audit pairs {i}/{len(pairs)}', flush=True)
    score_seconds = perf_counter() - start
    output.mkdir(parents=True, exist_ok=True)
    jsonl(output / 'audit_metrics.jsonl', metrics)
    jsonl(output / 'annotation_template.jsonl', annotations)
    jsonl(output / 'views.jsonl', (
        dict(pair_id=pair['pair_id'], view_id=name, crop_box=box, brightness=brightness, seed=VIEW_SEED + pair['pair_id'])
        for pair in pairs for name, box, brightness in view_manifest(pair['pair_id'])
    ))
    jsonl(output / 'archived_scores.jsonl', (
        dict(pair_id=pair['pair_id'], vlm=vlm, judge=manifest['historical_judge']['cached_snapshot'], **pair['captions'][vlm])
        for pair in pairs for vlm in VLMS
    ))
    with (output / 'log_coverage.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['pair_id', 'run', 'steps_expected', 'steps_observed', 'components_available', 'status'])
        for pair in pairs:
            writer.writerow([pair['pair_id'], 'archived_local_ot', '', 0, '', 'missing'])
    llava.write_bank(output / 'caption_bank.json', {
        'model': llava.MODEL, 'revision': llava.REVISION, 'archived_runtime': n20_receipt,
        'generated_runtime': bank_runtime,
        'rows': {pair['images'][role]['path']: bank[pair['images'][role]['path']]
                 for pair in pairs for role in ('source', 'target')},
    })
    group_keys = sorted({(row['metric_name'], row['caption_count']) for row in metrics}, key=str)
    full_evaluated = [row for row in metrics if row['view_id'] == 'full' and row['image_role'] == 'evaluated']
    summary = {
        'status': 'complete_unlabeled_measurements', 'input_sha256': input_sha,
        'pairs': [pair['pair_id'] for pair in pairs], 'metrics': len(metrics), 'archived_judge_rows': len(pairs) * len(VLMS),
        'annotated_claims': 0, 'auprc': None, 'historical_optimizer_loss_rows': 0,
        'local_measurement': 'Exploratory intermediate CLIP token/patch projection, caption-level',
        'clip': clip_receipt, 'llava_timing': bank_timing, 'clip_load_seconds': clip_load,
        'clip_metric_seconds': score_seconds, 'clip_pairs_per_minute': len(pairs) / score_seconds * 60,
        'synthetic_visibility_control': control,
        'full_frame_evaluated_means': [
            dict(metric_name=name, caption_count=count, mean=mean(group))
            for name, count in group_keys
            if (group := [r['metric_value'] for r in full_evaluated
                          if (r['metric_name'], r['caption_count']) == (name, count)])
        ],
    }
    llava.write_bank(output / 'summary.json', summary)
    event('run_completed', pairs=len(pairs), metric_rows=len(metrics), clip_metric_seconds=score_seconds)
    temporary = output.with_suffix('.tmp')
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as archive:
        for name in ('archived_scores.jsonl', 'audit_events.jsonl', 'audit_metrics.jsonl', 'annotation_template.jsonl',
                     'caption_bank.json', 'log_coverage.csv', 'summary.json', 'views.jsonl'):
            archive.write(output / name, arcname=name)
    archive_path = output.with_suffix('.zip')
    temporary.replace(archive_path)
    print(f'AUDIT_COMPLETE {archive_path} sha256={sha(archive_path.read_bytes())} metric_rows={len(metrics)}', flush=True)


def execute(args, start, stop, output=None, event=None):
    input_sha = sha(args.input_zip.read_bytes())
    context_check(input_sha == args.sha256, 'Audit ZIP digest does not match the upload receipt')
    with ZipFile(args.input_zip) as bundle:
        manifest, original, n20_receipt = load_inputs(bundle)
        pairs = manifest['pairs'][start:stop]
        print(f'INPUT_VERIFIED 50 pairs, 150 archived score rows, {len(original)} cached clean images', flush=True)
        if args.stage == 'verify':
            return
        event('inputs_verified', input_sha256=input_sha, total_pairs=len(manifest['pairs']), archived_bank_images=len(original))
        bank, timing, runtime = fill_bank(bundle, manifest, pairs, original, args.output_dir / 'generated_bank.json',
                                          input_sha, args.allow_model_downloads, event)
        make_run(bundle, manifest, bank, pairs, output, input_sha, args, timing, runtime, n20_receipt, event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-zip', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pairs', default='0:50', metavar='START:STOP')
    parser.add_argument('--stage', choices=('verify', 'all'), default='verify')
    parser.add_argument('--allow-model-downloads', action='store_true')
    args = parser.parse_args()
    start, stop = map(int, args.pairs.split(':'))
    context_check(0 <= start < stop <= 50, 'Pair range must be inside 0:50')
    if args.stage == 'verify':
        execute(args, start, stop)
        return
    context_check(Path('/marimo').is_dir(), 'Model execution must run in MoLab')
    output = args.output_dir / f'pairs_{start:04d}-{stop - 1:04d}'
    output.mkdir(parents=True, exist_ok=True)
    event = phase_logger(output / 'audit_events.jsonl')
    event('run_started', start_pair=start, stop_pair_exclusive=stop)
    try:
        execute(args, start, stop, output, event)
    except BaseException as error:
        event('run_failed', error_type=type(error).__name__)
        raise


if __name__ == '__main__':
    main()
