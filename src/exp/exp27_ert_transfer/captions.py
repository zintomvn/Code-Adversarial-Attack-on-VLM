"""Exp27 caption stage (Stage 2a): the two local VLMs of the Exp15-18 protocol, one VLM per process. No API call.

Protocol: vendor/eval_protocol_v32.py, a byte-identical copy of
src/exp/exp15_18_support_optimization/vendor/eval_protocol_v32.py (the module evaluation.py loads). Its CaptionGenerator
and rubric are used unchanged; the injected globals and the generation settings are those of evaluation.py:
PROMPT, Qwen/Qwen3-VL-8B-Instruct @ 0c351dd0, OpenGVLab/InternVL3-8B-hf @ 259a3b64, nf4, sdpa, greedy, max_new_tokens 64,
batch size 1 (one image per generate call).

Images per VLM: the clean target of each pair (arm 'clean_target', the scoring reference) and the adv.png of each
production run (arms E27A_10V, E27B_10V_OT, E27C_10V_ERT), pairs 20..59: 40 + 120 = 160 per VLM.
Output: <output-dir>/<model>.jsonl, one JSON line per image: model, pair_id, arm, image_sha256, status, caption,
token_count and eos captured from the original model.generate output without changing its arguments;
retokenized_caption_count is a separately named proxy. Unavailable raw metadata is null, never inferred from status.
Resumable: successful (pair, arm, sha256) captions are kept; failed images are retried.

Run: python captions.py --model qwen3_vl --run-root <run> --inputs-dir <inputs> --output-dir <run>/captions
"""
import argparse
import gc
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

_HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = _HERE / 'vendor' / 'eval_protocol_v32.py'
PROTOCOL_SHA256 = 'bef7693aa3a84a10b5e12196996134a03d620cb3fbacfbace1fffaf73a7b8e72'
PROMPT = 'Describe this image in one concise sentence, no longer than 20 words.'
MODEL_SETTINGS = {
    'qwen3_vl': {'provider': 'huggingface', 'model_id': 'Qwen/Qwen3-VL-8B-Instruct',
                 'revision': '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b', 'quantization': 'nf4'},
    'internvl': {'provider': 'huggingface', 'model_id': 'OpenGVLab/InternVL3-8B-hf',
                 'revision': '259a3b64a14623c0ec91a045cb43f7c5af5fa6af', 'quantization': 'nf4'},
}
MAX_NEW_TOKENS = 64
MIN_IMAGE_PIXELS = 256 * 256
MAX_IMAGE_PIXELS = 512 * 512
ATTENTION = 'sdpa'
TIMEOUT_SECONDS = 120
MAX_OUTPUT_TOKENS = 2048
REASONING_EFFORT = 'minimal'
JUDGE_RPM = 60            # the protocol builds its judge rate limiter at import time; these are unused here
JUDGE_TPM = 90000
REQUIRED_PACKAGES = ('torch', 'transformers', 'huggingface_hub', 'PIL', 'numpy', 'openai', 'bitsandbytes',
                     'accelerate', 'sentencepiece')
ARMS = ('E27A_10V', 'E27B_10V_OT', 'E27C_10V_ERT')
PAIRS = tuple(range(20, 60))
IMAGES_PER_MODEL = 40 + 40 * len(ARMS)   # 40 clean targets + 120 adversarial images


def require_molab():
    if not sys.platform.startswith('linux') or not Path('/marimo').is_dir():
        raise RuntimeError('E27_NOT_MOLAB: pretrained execution and downloads require MoLab')


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def missing_packages(names=REQUIRED_PACKAGES):
    """Names that cannot be found by importlib (nothing is imported and nothing is installed)."""
    return [name for name in names if importlib.util.find_spec(name) is None]


def load_protocol(path=PROTOCOL_PATH, trace_path=None, expected_sha=PROTOCOL_SHA256):
    """Load the frozen protocol with the globals evaluation.py injects. Refuses a changed file."""
    data = Path(path).read_bytes()
    if sha_bytes(data) != expected_sha:
        raise ValueError('eval_protocol_v32.py sha256 differs from the Exp15-18 source; refusing to load it')
    import csv  # noqa: F401  (the protocol imports it too)
    import hashlib as _hashlib
    import mimetypes
    import random
    import threading
    import time
    import math
    import gc as _gc
    import os
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime, timezone
    import torch
    spec = importlib.util.spec_from_file_location('exp27_eval_protocol_v32', path)
    module = importlib.util.module_from_spec(spec)
    module.__dict__.update(dict(
        Path=Path, os=os, json=json, hashlib=_hashlib, random=random, time=time, math=math, threading=threading,
        mimetypes=mimetypes, gc=_gc, datetime=datetime, timezone=timezone, SimpleNamespace=SimpleNamespace,
        ThreadPoolExecutor=ThreadPoolExecutor, torch=torch, RUN_PIPELINE=False, RUN_EVALUATION=False,
        TRACE_VERBOSE=False, JUDGE_MODEL='gpt-4o-mini', JUDGE_RPM=JUDGE_RPM, JUDGE_TPM=JUDGE_TPM,
        JUDGE_MAX_OUTPUT_TOKENS=100, JUDGE_RETRY_BACKOFF_CAP=180, JUDGE_SMOOTH_REQUESTS=False,
        JUDGE_TIMEOUT_SECONDS=90, JUDGE_MAX_ATTEMPTS=4, MODEL_LOCAL_DIR=None, SUCCESS_THRESHOLD=0.3,
        SUCCESS_OPERATOR='>='))
    spec.loader.exec_module(module)
    module.TRACE_LOG_PATH = None if trace_path is None else Path(trace_path)
    return module


def load_generator(protocol, model, allow_downloads=False):
    """evaluation.py's load_generator for the local models: cache first, then (only if allowed, inside MoLab) fetch."""
    require_molab()
    setting = MODEL_SETTINGS[model]
    cfg = SimpleNamespace(**setting, prompt=PROMPT, max_new_tokens=MAX_NEW_TOKENS,
                          max_image_pixels=MAX_IMAGE_PIXELS, min_image_pixels=MIN_IMAGE_PIXELS,
                          attention=ATTENTION, timeout=TIMEOUT_SECONDS, max_output_tokens=MAX_OUTPUT_TOKENS,
                          reasoning_effort=REASONING_EFFORT)
    from huggingface_hub import snapshot_download
    try:
        location = snapshot_download(setting['model_id'], revision=setting['revision'], local_files_only=True)
    except Exception:
        if not allow_downloads:
            raise RuntimeError(f'MoLab checkpoint unavailable: {setting["model_id"]}') from None
        location = snapshot_download(setting['model_id'], revision=setting['revision'])
    protocol.MODEL_LOCAL_DIR = Path(location)
    return protocol.CaptionGenerator(SimpleNamespace(caption=cfg))


def caption_items(run_root, inputs_dir):
    """Clean targets first (pairs 20..59), then every existing adv.png of the three arms. Each item is a dict."""
    run_root, inputs_dir = Path(run_root), Path(inputs_dir)
    items = []
    for pid in PAIRS:
        path = inputs_dir / 'images' / 'target' / f'{pid:04d}.png'
        items.append(dict(pair_id=pid, arm='clean_target', path=path))
    for arm in ARMS:
        for pid in PAIRS:
            path = run_root / arm / f'{pid:04d}' / 'adv.png'
            if path.exists():
                items.append(dict(pair_id=pid, arm=arm, path=path))
    for item in items:
        item['image_sha256'] = sha_bytes(item['path'].read_bytes()) if item['path'].exists() else None
    return items


def read_done(path):
    """(pair_id, arm, image_sha256) of every well-formed line; a partial last line is ignored (not counted)."""
    done = set()
    if not Path(path).exists():
        return done
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get('status') == 'ok' and row.get('caption'):
            done.add((row['pair_id'], row['arm'], row['image_sha256']))
    return done


def _free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def caption_model(model, run_root, inputs_dir, output_dir, *, allow_downloads=False, protocol=None,
                  generator_factory=None, log=print):
    """Caption every item for one VLM. protocol and generator_factory are injected by tests."""
    output = Path(output_dir) / f'{model}.jsonl'
    output.parent.mkdir(parents=True, exist_ok=True)
    items = [item for item in caption_items(run_root, inputs_dir) if item['image_sha256'] is not None]
    done = read_done(output)
    if protocol is None:
        protocol = load_protocol(trace_path=Path(output_dir) / f'{model}_protocol_trace.jsonl')
    factory = generator_factory or (lambda proto, name, allow: load_generator(proto, name, allow))
    generator = factory(protocol, model, allow_downloads)
    tokenizer = generator.processor.tokenizer if hasattr(generator, 'processor') else None
    generation = {}
    actual_model = getattr(generator, 'model', None)
    original_generate = getattr(actual_model, 'generate', None)
    if original_generate is not None:
        def capture_generate(*args, **kwargs):
            output = original_generate(*args, **kwargs)
            input_ids = kwargs.get('input_ids')
            if input_ids is not None:
                generated = output[0, input_ids.shape[1]:].tolist()
                eos_ids = actual_model.generation_config.eos_token_id
                eos_ids = eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids]
                generation.update(token_count=len(generated), eos=any(t in eos_ids for t in generated))
            return output
        actual_model.generate = capture_generate
    written = 0
    failed = 0
    generation_protocol = dict(**MODEL_SETTINGS[model], prompt=PROMPT, do_sample=False, num_beams=1,
                               max_new_tokens=MAX_NEW_TOKENS, batch_size=1, attention=ATTENTION,
                               min_image_pixels=MIN_IMAGE_PIXELS, max_image_pixels=MAX_IMAGE_PIXELS,
                               source='src/exp/exp15_18_support_optimization/vendor/eval_protocol_v32.py',
                               source_sha256=PROTOCOL_SHA256)
    try:
        for index, item in enumerate(items, 1):
            key = (item['pair_id'], item['arm'], item['image_sha256'])
            if key in done:
                continue
            generation.clear()
            result = generator.generate_batch([str(item['path'])])[0]
            ok = result.get('status') == 'ok'
            caption = result.get('caption') if ok else None
            retokenized_count = None
            if ok and tokenizer is not None:
                retokenized_count = len(tokenizer(caption, add_special_tokens=False)['input_ids'])
            row = dict(model=model, pair_id=item['pair_id'], arm=item['arm'], image_sha256=item['image_sha256'],
                       status=result.get('status'), caption=caption, token_count=generation.get('token_count'),
                       eos=generation.get('eos'), retokenized_caption_count=retokenized_count,
                       token_metadata='raw_generate_output' if generation else 'unavailable',
                       generation_protocol=generation_protocol,
                       error=None if ok else result.get('error'))
            with output.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
            if ok:
                done.add(key)
            else:
                failed += 1
            written += 1
            log(json.dumps(dict(event='caption', model=model, done=len(done), total=len(items),
                                pair=item['pair_id'], arm=item['arm'], status=row['status'])))
    finally:
        if original_generate is not None:
            actual_model.generate = original_generate
        del generator
        _free_gpu()
    return dict(model=model, written=written, failed=failed, lines=len(read_done(output)), expected=len(items),
                path=str(output))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=sorted(MODEL_SETTINGS), required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--inputs-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--allow-downloads', action='store_true')
    args = parser.parse_args(argv)
    require_molab()
    missing = missing_packages()
    if missing:
        print('E27_MISSING_PACKAGES ' + ' '.join(missing) + ' (stage 2a skipped; nothing installed)', flush=True)
        return 3
    summary = caption_model(args.model, args.run_root, args.inputs_dir, args.output_dir,
                            allow_downloads=args.allow_downloads)
    print(json.dumps(dict(event='caption_done', **summary)), flush=True)
    return 0 if summary['lines'] == summary['expected'] and not summary['failed'] else 1


if __name__ == '__main__':
    sys.exit(main())
