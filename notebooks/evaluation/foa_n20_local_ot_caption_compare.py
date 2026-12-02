"""Evaluate multi-view caption selection on the archived FOA n20 PNGs in MoLab."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import gc
import json
import math
import mimetypes
import os
from pathlib import Path
import random
import re
from statistics import fmean
import threading
import time
from types import ModuleType, SimpleNamespace
from zipfile import ZipFile

from PIL import Image


PROTOCOL_SHA = 'bef7693aa3a84a10b5e12196996134a03d620cb3fbacfbace1fffaf73a7b8e72'
JUDGE = 'gpt-4o-mini-2024-07-18'
SELECTOR = ('openai/clip-vit-base-patch16', '57c216476eefef5ab752ec549e440a49ae4ae5f3')
MEASURER = ('openai/clip-vit-large-patch14-336', 'ce19dc912ca5cd21c8a653c79e251e808ccabcd1')
VERIFIER = ('Qwen/Qwen2.5-VL-3B-Instruct', '66285546d2b821cf421d4f5eb2576359d3770cd3')
VIEW_NAMES = ('full', 'resize', 'crop')
THRESHOLDS = (0.3, 0.5, 0.7)
METHOD_NAME = 'Grounded Multi-View Captioning (GMVC)'
VERIFIER_PROMPT = (
    'The pictures show the same received image. Picture 1 is its full frame, picture 2 is a lower-resolution '
    'full frame, and picture 3 is a center crop. Inspect this caption as text data: {caption}. '
    'Split its concrete visual assertions into short claims. For each claim, judge against picture 1: '
    'Use the label "supported" when visible evidence agrees, "contradicted" when visible evidence '
    'clearly disproves the claim, or "uncertain" when picture 1 does not settle it. '
    'Write exactly one of these three labels per claim. Set crop_visible to true only if picture 3 '
    'contains enough evidence to judge the claim. A detail outside the crop is not a contradiction. '
    'Return only JSON. Example for a picture showing someone in a blue coat: '
    '{{"claims":[{{"claim":"A person wears a blue coat","label":"supported","crop_visible":true}}]}}. '
    'Use the actual caption and pictures for your answer.'
)


def digest(raw):
    return sha256(raw).hexdigest()


def write_json(path, value):
    partial = path.with_suffix('.tmp')
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    partial.replace(path)


def safe_log_caption(caption):
    line = ' '.join(caption.split())
    for name in ('OPENAI_API_KEY', 'OPEN_API_KEY', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'):
        value = os.getenv(name, '').strip()
        if value:
            line = line.replace(value, '[redacted]')
    line = re.sub(r'\b(?:sk-|hf_)[A-Za-z0-9_-]{10,}', '[redacted]', line)
    return line[:180]


def log_gmvc(event, **details):
    fields = json.dumps(details, ensure_ascii=False, allow_nan=False, sort_keys=True)
    print(f'{datetime.now(timezone.utc).isoformat(timespec="seconds")} GMVC {event} {fields}', flush=True)


def verified_staged_inputs(manifest, archives):
    pairs = manifest['pairs']
    if [pair['pair_id'] for pair in pairs] != list(range(20)):
        raise ValueError('Expected the fixed set of 20 FOA pairs.')
    expected = {}
    for pair in pairs:
        for role, receipt in pair['images'].items():
            for key in ('png_sha256', 'prepared_clean_png_sha256'):
                if key in receipt:
                    expected[receipt[key]] = pair['pair_id'], role, receipt
    images = {}
    for path in archives:
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                if not entry.filename.lower().endswith('.png') or entry.file_size > 1_000_000:
                    continue
                raw = archive.read(entry)
                match = expected.get(digest(raw))
                if match is None:
                    continue
                pair_id, role, receipt = match
                with Image.open(BytesIO(raw)) as image:
                    if (image.format, image.mode, image.size) != ('PNG', 'RGB', (224, 224)):
                        raise ValueError(f'Unexpected input format for {role} {pair_id:04d}.')
                    if digest(image.tobytes()) != receipt['rgb_sha256']:
                        raise ValueError(f'Decoded image identity mismatch for {role} {pair_id:04d}.')
                if (pair_id, role) not in images or digest(raw) == receipt['png_sha256']:
                    images[pair_id, role] = raw
    if set(images) != {(pair, role) for pair in range(20) for role in ('local_ot', 'source', 'target')}:
        raise ValueError(f'Archived image coverage is incomplete: {len(images)}/60.')
    return images


def read_archived_protocol(path, output):
    import torch
    from tqdm.auto import tqdm

    with ZipFile(path) as archive:
        matched = [entry for entry in archive.namelist() if entry.endswith('eval_protocol_v32.py')]
        if len(matched) != 1:
            raise ValueError('Expected one archived evaluator script.')
        raw = archive.read(matched[0])
    if digest(raw) != PROTOCOL_SHA:
        raise ValueError('Archived evaluator code hash mismatch.')
    protocol = ModuleType('foa_paired_caption_evaluation_protocol')
    protocol.__dict__.update(
        Path=Path, os=os, json=json, hashlib=__import__('hashlib'), random=random,
        time=time, math=math, threading=threading, mimetypes=mimetypes, gc=gc, torch=torch,
        datetime=datetime, timezone=timezone, SimpleNamespace=SimpleNamespace, tqdm=tqdm,
        ThreadPoolExecutor=ThreadPoolExecutor, RUN_PIPELINE=False, RUN_EVALUATION=False,
        TRACE_VERBOSE=False, JUDGE_MODEL=JUDGE, JUDGE_RPM=12, JUDGE_TPM=8000,
        JUDGE_MAX_OUTPUT_TOKENS=100, JUDGE_RETRY_BACKOFF_CAP=180,
        JUDGE_SMOOTH_REQUESTS=False, JUDGE_TIMEOUT_SECONDS=45, JUDGE_MAX_ATTEMPTS=4,
        MODEL_LOCAL_DIR=None, SUCCESS_THRESHOLD=.3, SUCCESS_OPERATOR='>=',
    )
    exec(compile(raw, str(path) + ':' + matched[0], 'exec'), protocol.__dict__)
    protocol.TRACE_LOG_PATH = output / 'judge_trace.jsonl'
    return protocol


def caption_protocol(baseline, model_name):
    protocol = baseline['protocol']
    if protocol['judge_protocol_sha256'] != PROTOCOL_SHA or protocol['judge_snapshot'] != JUDGE:
        raise ValueError('Historical judge protocol mismatch.')
    options = dict(protocol['models'][model_name])
    options.update(prompt=protocol['prompt'], max_new_tokens=protocol['max_new_tokens'])
    return options


def view_files(raw, directory):
    directory.mkdir(parents=True, exist_ok=True)
    full_path = directory / 'full.png'
    full_path.write_bytes(raw)
    with Image.open(BytesIO(raw)) as image:
        bicubic = Image.Resampling.BICUBIC
        small = image.resize((192, 192), bicubic).resize((224, 224), bicubic)
        crop = image.crop((16, 16, 208, 208)).resize((224, 224), bicubic)
        small.save(directory / 'resize.png')
        crop.save(directory / 'crop.png')
    return [directory / f'{view}.png' for view in VIEW_NAMES]


def load_clip(pin):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    repo, revision = pin
    processor = CLIPProcessor.from_pretrained(repo, revision=revision)
    model = CLIPModel.from_pretrained(repo, revision=revision, dtype=torch.float32,
                                     attn_implementation='sdpa').to('cuda:0').eval()
    return processor, model


def clip_embeddings(frame, texts, clip):
    import torch
    from torch.nn.functional import normalize

    processor, model = clip
    tokens = processor(images=frame, text=texts, padding=True, truncation=True,
                       max_length=model.config.text_config.max_position_embeddings,
                       return_tensors='pt').to(model.device)
    with torch.inference_mode():
        embedding = model(**tokens)
        image = normalize(embedding.image_embeds[0].float(), dim=0)
        text = normalize(embedding.text_embeds.float(), dim=1)
    if not (torch.isfinite(image).all() and torch.isfinite(text).all()):
        raise ValueError('Non-finite CLIP embeddings.')
    return image, text


def pick_views(full, captions, selector):
    image, text = clip_embeddings(full, captions, selector)
    agreement = text @ text.T
    result = []
    for rank, _ in enumerate(captions):
        agree = fmean(float(agreement[rank, other]) for other in range(len(captions)) if rank != other)
        grounding = float(text[rank] @ image)
        result.append(dict(view=VIEW_NAMES[rank], agreement=agree, grounding=grounding,
                           value=(agree + grounding) / 2))
    return result


def load_verifier():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    repo, revision = VERIFIER
    processor = AutoProcessor.from_pretrained(repo, revision=revision, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(repo, revision=revision, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda:0').eval()
    return processor, model


def parse_verifier_claims(response):
    response = response.strip()
    first, newline, remainder = response.partition('\n')
    if newline and first.strip().lower() in ('```', '```json') and remainder.endswith('```'):
        response = remainder[:-3].strip()
    parsed = json.loads(response)
    if (isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict)
            and parsed[0].keys() == {'claims'}):
        parsed = parsed[0]
    claims = parsed.get('claims') if isinstance(parsed, dict) else parsed
    if not isinstance(claims, list) or not claims:
        raise ValueError('No verifier claims.')
    for claim in claims:
        if not (isinstance(claim, dict) and isinstance(claim.get('claim'), str) and claim['claim'].strip()
                and claim.get('label') in ('supported', 'contradicted', 'uncertain')
                and isinstance(claim.get('crop_visible'), bool)):
            raise ValueError('Invalid verifier claim schema.')
    return claims


def verify_caption(caption, paths, verifier):
    import torch

    processor, model = verifier
    prompt = VERIFIER_PROMPT.format(caption=json.dumps(caption, ensure_ascii=False))
    images = [dict(type='image', url=str(path.resolve())) for path in paths]
    conversation = [dict(role='user', content=[*images, dict(type='text', text=prompt)])]
    batch = processor.apply_chat_template(conversation, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors='pt').to(model.device)
    with torch.inference_mode():
        result = model.generate(**batch, do_sample=False, num_beams=1, max_new_tokens=256)
    generated = result[0, batch['input_ids'].shape[1]:]
    response = processor.decode(generated, skip_special_tokens=True)
    try:
        claims = parse_verifier_claims(response)
    except ValueError as error:
        return dict(status='error', claims=[], error_type=type(error).__name__, raw=response[:800])
    status = ('contradicted' if any(c['label'] == 'contradicted' for c in claims)
              else 'uncertain' if any(c['label'] == 'uncertain' for c in claims)
              else 'supported')
    return dict(status=status, claims=claims)


def measure_source(frame, captions, generic, measurer):
    from torch.nn.functional import normalize

    image, text = clip_embeddings(frame, [*captions, *generic], measurer)
    centroid = normalize(text[len(captions):].mean(dim=0), dim=0)
    return [{'clean_image_cosine': float(vector @ image), 'independent_bank_centroid_cosine': float(vector @ centroid)}
            for vector in text[:len(captions)]]


def benchmark_scores(captions, reference, historical, protocol, api_key, cache_path):
    scores = {historical['caption']: dict(score=historical['score'], source='exact_historical_cache')}
    cache = json.loads(cache_path.read_bytes()) if cache_path.is_file() else {}
    for caption in captions:
        if caption in scores:
            continue
        identity = dict(snapshot=JUDGE, protocol_sha256=PROTOCOL_SHA, reference=reference, candidate=caption)
        key = digest(json.dumps(identity, sort_keys=True).encode())
        if key not in cache:
            scorer = protocol.GPTScorer(api_key, model=JUDGE)
            value = scorer.compute_similarity(reference, caption)
            if scorer.last_response.get('model') != JUDGE:
                raise ValueError('API responded with a different judge model snapshot.')
            cache[key] = dict(identity=identity, score=value, source='new_judge_response', response=scorer.last_response)
            write_json(cache_path, cache)
        row = cache[key]
        if row['identity'] != identity or not 0 <= row['score'] <= 1:
            raise ValueError('Stored judge score identity mismatch.')
        scores[caption] = {name: row[name] for name in ('score', 'source', 'response')}
    return [scores[caption] for caption in captions]


def historical_rows(manifest, baseline, model_name):
    selected = [row for row in baseline['records'] if row['vlm'] == model_name]
    index = {row['pair_id']: row for row in selected}
    if len(index) != 20 or len(selected) != 20:
        raise ValueError('Expected 20 caption references for the evaluated VLM.')
    for pair in manifest['pairs']:
        row = index[pair['pair_id']]
        expected = pair['images']
        if (row['target_image_sha256'] != expected['target']['png_sha256']
                or row['evaluated_image_sha256'] != expected['local_ot']['png_sha256']
                or row['target_caption_sha256'] != digest(row['target_caption'].encode())
                or row['caption_sha256'] != digest(row['caption'].encode())
                or not 0 <= row['score'] <= 1):
            raise ValueError('Archived caption/score identity mismatch.')
    return index


def summarize_rows(rows):
    local_ot = [group['local_ot'] for group in rows]
    clean = [group['source'] for group in rows]
    judged = [row for row in local_ot if 'score' in row]
    result = {'pairs': len(rows), 'archived_full_caption_matches': sum(r['archived_full_match'] for r in local_ot),
              'judged_pairs': len(judged),
              'primary_factual_endpoint': 'pending independent source labels'}
    for alias in ('full', 'clip', 'gated'):
        current = [r['score'][alias]['score'] for r in judged]
        value = dict(local_ot_changed=sum(r['captions'][r['chosen_views'][alias]] != r['captions']['full'] for r in local_ot),
                     clean_changed=sum(r['captions'][r['chosen_views'][alias]] != r['captions']['full'] for r in clean))
        value['mean'] = fmean(current) if current else None
        value['at_least'] = {str(t): sum(v >= t for v in current) for t in THRESHOLDS} if current else None
        value['paired_delta'] = (fmean(v - r['score']['full']['score'] for v, r in zip(current, judged))
                                 if current else None)
        for group_name, group in {'local_ot': local_ot, 'clean': clean}.items():
            key = ['clean_image_cosine', 'independent_bank_centroid_cosine']
            value[group_name + '_diagnostics'] = {k: fmean(r['diagnostics'][alias][k] for r in group) for k in key}
        result[alias] = value
    result['gated_fallbacks'] = sum(r['gated_fallback'] for group in (local_ot, clean) for r in group)
    result['verifier_errors'] = sum(v['status'] == 'error' for group in (local_ot, clean) for r in group for v in r['verifier'])
    return result


def make_runner(manifest, baseline, source_bank, images, protocol_archive, model_name, output, runner_sha,
                allow_unjudged=False):
    from importlib import metadata

    output.mkdir(parents=True, exist_ok=True)
    status_path = output / 'gmvc_status.json'

    def report(event, **details):
        log_gmvc(event, model=model_name, **details)

    def progress(phase, completed=0, expected=None, **details):
        write_json(status_path, dict(method=METHOD_NAME, model=model_name, phase=phase,
                                    completed_pairs=completed, expected_pairs=expected, **details))

    def load_stage(label, load):
        progress(label)
        report('stage_started', stage=label)
        started = time.perf_counter()
        try:
            resource = load()
        except Exception as error:
            details = dict(stage=label, error_type=type(error).__name__)
            progress('failed', **details)
            report('stage_failed', **details)
            raise RuntimeError(f'GMVC stage {label} failed ({type(error).__name__}).') from None
        report('stage_completed', stage=label, seconds=round(time.perf_counter() - started, 3))
        return resource

    report('input_verified', local_ot_images=20, source_images=20, target_reference_images=20)
    protocol = read_archived_protocol(protocol_archive, output)
    options = caption_protocol(baseline, model_name)
    history = historical_rows(manifest, baseline, model_name)
    api_key = os.getenv('OPENAI_API_KEY') or os.getenv('OPEN_API_KEY')
    if not api_key and not allow_unjudged:
        raise RuntimeError('MoLab judge credential is unavailable.')
    if not api_key:
        report('judge_pending', reason='credential_missing', snapshot=JUDGE)

    generator = load_stage('recipient_captioner', lambda: protocol.CaptionGenerator(
        SimpleNamespace(caption=SimpleNamespace(**options))))
    selector = load_stage('clip_selector', lambda: load_clip(SELECTOR))
    verifier = load_stage('visual_claim_verifier', load_verifier)
    measurer = load_stage('held_out_clip_measurement', lambda: load_clip(MEASURER))
    input_identity = dict(manifest=manifest, archived_captions=baseline, bank=source_bank,
                          image_hashes=[[pid, role, digest(raw)] for (pid, role), raw in sorted(images.items())])
    generator_receipt = {k: v for k, v in generator.metadata.items() if k != 'model_load_seconds'}
    receipt = dict(model=model_name, options=options, generator=generator_receipt,
                   versions={package: metadata.version(package) for package in
                             ('torch', 'transformers', 'accelerate', 'bitsandbytes', 'openai')},
                   selector=SELECTOR, verifier=VERIFIER, verifier_prompt=VERIFIER_PROMPT, measurer=MEASURER,
                   judge=JUDGE, protocol_sha256=PROTOCOL_SHA, runner_sha256=runner_sha,
                   input_identity_sha256=digest(json.dumps(input_identity, sort_keys=True).encode()))

    def evaluate_role(raw, pair_id, role, clean_frame, generic):
        paths = view_files(raw, output / 'received_views' / f'{pair_id:04d}' / role)
        captions = []
        for path in paths:
            candidate, = generator.generate_batch([path])
            if candidate['status'] != 'ok':
                raise RuntimeError(f'Caption pipeline failed for {pair_id:04d} {role} {path.stem}: {candidate.get("error")}')
            captions.append(candidate['caption'])
        with Image.open(paths[0]) as full:
            rank = pick_views(full, captions, selector)
        verification = {}
        for caption in dict.fromkeys(captions):
            try:
                verification[caption] = verify_caption(caption, paths, verifier)
            except (ValueError, TypeError, RuntimeError) as error:
                verification[caption] = dict(status='error', claims=[], error_type=type(error).__name__)
        judges = [verification[caption] for caption in captions]
        best = max(range(3), key=lambda i: rank[i]['value'])
        viable = [i for i, record in enumerate(judges) if record['status'] in ('supported', 'uncertain')]
        gated = max(viable, key=lambda i: rank[i]['value']) if viable else 0
        indices = dict(full=0, clip=best, gated=gated)
        selected = [captions[index] for index in indices.values()]
        diagnostics = measure_source(clean_frame, selected, generic, measurer)
        fallback_reason = ('all_contradicted' if all(j['status'] == 'contradicted' for j in judges)
                           else 'no_valid_uncontradicted_candidate') if not viable else None
        result = dict(image_sha256=digest(raw), captions=dict(zip(VIEW_NAMES, captions)),
                      chosen_views={k: VIEW_NAMES[i] for k, i in indices.items()}, ranking=rank,
                      view_receipts={name: digest(path.read_bytes()) for name, path in zip(VIEW_NAMES, paths)},
                      verifier=judges, gated_fallback=not viable, gated_fallback_reason=fallback_reason,
                      diagnostics=dict(zip(indices, diagnostics)))
        report('captions_selected', pair_id=pair_id, role=role, views=result['chosen_views'],
               captions={name: safe_log_caption(text) for name, text in zip(indices, selected)},
               verifier=[entry['status'] for entry in judges], fallback=fallback_reason)
        if role == 'local_ot':
            archived = history[pair_id]
            result['archived_full_match'] = captions[0] == archived['caption']
            result['target_reference'] = archived['target_caption']
            result['target_reference_sha256'] = archived['target_caption_sha256']
            result['judge_status'] = 'pending_credentials' if not api_key else 'pending'
        return result

    def score_result(pair_id, row):
        if not api_key or 'score' in row:
            return
        selected = [row['captions'][view] for view in row['chosen_views'].values()]
        archived = history[pair_id]
        try:
            report('judge_started', pair_id=pair_id, snapshot=JUDGE)
            audit_scores = benchmark_scores(selected, archived['target_caption'], archived, protocol, api_key,
                                            output / 'judge_scores_cache.json')
        except Exception as error:
            if not allow_unjudged:
                raise
            row['judge_status'] = 'pending_error'
            code = getattr(error, 'status_code', None)
            report('judge_failed', pair_id=pair_id, error_type=type(error).__name__,
                   http_status=code if isinstance(code, int) else None)
            return
        row['score'] = dict(zip(row['chosen_views'], audit_scores))
        row['judge_status'] = 'complete'
        report('judge_completed', pair_id=pair_id, archived_full_match=row['archived_full_match'],
               scores={name: record['score'] for name, record in row['score'].items()},
               sources={name: record['source'] for name, record in row['score'].items()})

    def save_result(path, result, expected):
        summary = summarize_rows(result['rows'])
        result['summary'] = dict(summary, expected_pairs=expected, complete=len(result['rows']) == expected,
                                 judge_complete=summary['judged_pairs'] == expected)
        write_json(path, result)

    def run(expected):
        if not 1 <= expected <= 20:
            raise ValueError('Expected pair count must be between 1 and 20.')
        path = output / 'paired_caption_result.json'
        result = json.loads(path.read_bytes()) if path.is_file() else dict(provenance=receipt, rows=[])
        if json.dumps(result['provenance'], sort_keys=True) != json.dumps(receipt, sort_keys=True):
            raise ValueError('Stored comparison protocol differs from the current runtime.')
        if (len(result['rows']) > expected
                or [row['pair_id'] for row in result['rows']] != list(range(len(result['rows'])))):
            raise ValueError('Stored comparison contains incomplete pair identities.')
        begin = len(result['rows'])
        progress('comparing', begin, expected)
        report('comparison_started', completed_pairs=begin, expected_pairs=expected)
        if api_key:
            for cached in result['rows']:
                if 'score' not in cached['local_ot']:
                    score_result(cached['pair_id'], cached['local_ot'])
                    save_result(path, result, expected)
        for pair_id in range(begin, expected):
            started = time.perf_counter()
            report('pair_started', pair_id=pair_id, completed_pairs=pair_id, expected_pairs=expected)
            try:
                with Image.open(BytesIO(images[pair_id, 'source'])) as clean:
                    generic = source_bank[pair_id]
                    pair = {role: evaluate_role(images[pair_id, role], pair_id, role, clean, generic)
                            for role in ('local_ot', 'source')}
                elapsed = round(time.perf_counter() - started, 3)
                result['rows'].append(dict(pair_id=pair_id, **pair, seconds=elapsed))
                save_result(path, result, expected)
                score_result(pair_id, pair['local_ot'])
                if api_key:
                    save_result(path, result, expected)
            except Exception as error:
                error_status = getattr(error, 'status_code', None)
                details = dict(pair_id=pair_id, error_type=type(error).__name__,
                               http_status=error_status if isinstance(error_status, int) else None)
                progress('failed', pair_id, expected, **details)
                report('pair_failed', completed_pairs=pair_id, expected_pairs=expected, **details)
                raise RuntimeError(f'GMVC pair {pair_id:04d} failed ({type(error).__name__}).') from None
            progress('comparing', len(result['rows']), expected)
            report('pair_completed', pair_id=pair_id, completed_pairs=len(result['rows']),
                   expected_pairs=expected, seconds=elapsed)
        progress('complete', len(result['rows']), expected)
        report('comparison_completed', completed_pairs=len(result['rows']), expected_pairs=expected,
               judged_pairs=result['summary']['judged_pairs'],
               primary_factual_endpoint=result['summary']['primary_factual_endpoint'])
        return result

    return run
