"""Exp28 caption stage (2a): four VLMs, one per process. No judge call. Captions are produced for the clean target of every
pair (the scoring reference of THAT VLM) and for the adv.png of every method (ERT, MPC, PRAF), pairs 0..99:
100 + 300 = 400 captions per VLM, 1600 in total.

VLMs:
  qwen3_vl    Qwen/Qwen3-VL-8B-Instruct @ 0c351dd0, nf4, local path of vendor/eval_protocol_v32.py (main MoLab venv)
  internvl    OpenGVLab/InternVL3-8B-hf @ 259a3b64, nf4, same path
  gemma4_e4b  google/gemma-4-E4B-it @ 4ecc2ba6, bf16, gemma_captioner.py (separate Gemma venv)
  gpt54       gpt-5.4 through the OpenAI Responses API, the CaptionGenerator path of vendor/eval_protocol_v32.py that the
              Exp27 GPT-5 preflight used (detail high, store false, no reasoning parameter, 2048 output tokens, no temperature,
              the same retry policy with a local loop (no tenacity); 404 is not retried). ONE preflight call on the clean
              target of pair 0 comes before any bulk call. If it fails, the GPT-5.4 branch stops (gpt54_preflight.json records the HTTP status and error code),
              and no other model is substituted. Captions are cached per (pair, method, image sha256): a rerun never pays
              twice for a caption that succeeded.

Protocol: vendor/eval_protocol_v32.py is a byte-identical copy of src/exp/exp15_18_support_optimization/vendor/
eval_protocol_v32.py (sha bef7693a...). Its CaptionGenerator is used unchanged for the two Qwen/InternVL and GPT-5.4 paths.

Output: <output-dir>/<model>.jsonl, one JSON line per image: model, pair_id, method, image_sha256, status, caption,
token_count and eos from the original generate output (local models), retokenized_caption_count as a separately named
proxy. Resumable: successful (pair, method, sha256) captions are kept; failed images are retried.

Exit codes: 0 complete (400 captions), 1 incomplete, 3 missing packages (nothing installed), 5 GPT-5.4 preflight failed,
6 Gemma pin refused. Run: python captions.py --model qwen3_vl --run-root <run> --inputs-dir <inputs> --output-dir <run>/captions
"""
import argparse
import base64
import gc
import hashlib
import importlib.util
import json
import mimetypes
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from protocol import CAPTIONS_PER_MODEL, METHODS, METHOD_DIRS, PAIRS
import gemma_captioner

_HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = _HERE / 'vendor' / 'eval_protocol_v32.py'
PROTOCOL_SHA256 = 'bef7693aa3a84a10b5e12196996134a03d620cb3fbacfbace1fffaf73a7b8e72'
PROMPT = 'Describe this image in one concise sentence, no longer than 20 words.'
MODEL_SETTINGS = {
    'qwen3_vl': {'provider': 'huggingface', 'model_id': 'Qwen/Qwen3-VL-8B-Instruct',
                 'revision': '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b', 'quantization': 'nf4'},
    'internvl': {'provider': 'huggingface', 'model_id': 'OpenGVLab/InternVL3-8B-hf',
                 'revision': '259a3b64a14623c0ec91a045cb43f7c5af5fa6af', 'quantization': 'nf4'},
    'gemma4_e4b': {'provider': 'gemma', 'model_id': gemma_captioner.MODEL_ID, 'revision': gemma_captioner.REVISION,
                   'quantization': 'none', 'dtype': 'bfloat16'},
    'gpt54': {'provider': 'openai', 'model_id': 'gpt-5.4', 'revision': 'gpt-5.4', 'quantization': 'none'},
}
MAX_NEW_TOKENS = 64
MIN_IMAGE_PIXELS = 256 * 256
MAX_IMAGE_PIXELS = 512 * 512
ATTENTION = 'sdpa'
TIMEOUT_SECONDS = 120
MAX_OUTPUT_TOKENS = 2048
REASONING_EFFORT = None   # GPT-5.4: the reasoning parameter is not sent at all (newer GPT-5.x models may reject 'minimal')
OPENAI_ENDPOINT = 'https://api.openai.com/v1'
JUDGE_RPM = 60            # the protocol builds its judge rate limiter at import time; these are unused here
JUDGE_TPM = 90000
HF_PACKAGES = ('torch', 'transformers', 'huggingface_hub', 'PIL', 'numpy', 'openai', 'bitsandbytes', 'accelerate',
               'sentencepiece')
API_PACKAGES = ('torch', 'openai')   # the GPT path needs no other package: its retry loop is local (openai_call_with_retry)
PACKAGES = {'qwen3_vl': HF_PACKAGES, 'internvl': HF_PACKAGES, 'gemma4_e4b': gemma_captioner.REQUIRED,
            'gpt54': API_PACKAGES}
PREFLIGHT_NAME = 'gpt54_preflight.json'
CLEAN = 'clean_target'
SAFE_TOKEN = re.compile(r'[A-Za-z0-9_.-]+')


def require_molab():
    if not sys.platform.startswith('linux') or not Path('/marimo').is_dir():
        raise RuntimeError('E28_NOT_MOLAB: pretrained execution and downloads require MoLab')


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def missing_packages(model='qwen3_vl'):
    """Names that importlib cannot find for this VLM (nothing is imported and nothing is installed)."""
    return [name for name in PACKAGES[model] if importlib.util.find_spec(name) is None]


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
    from datetime import datetime as _datetime, timezone as _timezone
    import torch
    spec = importlib.util.spec_from_file_location('exp28_eval_protocol_v32', path)
    module = importlib.util.module_from_spec(spec)
    module.__dict__.update(dict(
        Path=Path, os=os, json=json, hashlib=_hashlib, random=random, time=time, math=math, threading=threading,
        mimetypes=mimetypes, gc=_gc, datetime=_datetime, timezone=_timezone, SimpleNamespace=SimpleNamespace,
        ThreadPoolExecutor=ThreadPoolExecutor, torch=torch, RUN_PIPELINE=False, RUN_EVALUATION=False,
        TRACE_VERBOSE=False, JUDGE_MODEL='gpt-4o-mini', JUDGE_RPM=JUDGE_RPM, JUDGE_TPM=JUDGE_TPM,
        JUDGE_MAX_OUTPUT_TOKENS=100, JUDGE_RETRY_BACKOFF_CAP=180, JUDGE_SMOOTH_REQUESTS=False,
        JUDGE_TIMEOUT_SECONDS=90, JUDGE_MAX_ATTEMPTS=4, MODEL_LOCAL_DIR=None, SUCCESS_THRESHOLD=0.3,
        SUCCESS_OPERATOR='>='))
    spec.loader.exec_module(module)
    module.TRACE_LOG_PATH = None if trace_path is None else Path(trace_path)
    return module


def load_local_generator(protocol, model, allow_downloads=False):
    """evaluation.py's load_generator for the Qwen and InternVL models: cache first, then (only if allowed) fetch."""
    require_molab()
    setting = MODEL_SETTINGS[model]
    cfg = SimpleNamespace(**{k: v for k, v in setting.items() if k in ('provider', 'model_id', 'revision', 'quantization')},
                          prompt=PROMPT, max_new_tokens=MAX_NEW_TOKENS, max_image_pixels=MAX_IMAGE_PIXELS,
                          min_image_pixels=MIN_IMAGE_PIXELS, attention=ATTENTION, timeout=TIMEOUT_SECONDS,
                          max_output_tokens=MAX_OUTPUT_TOKENS, reasoning_effort=REASONING_EFFORT)
    from huggingface_hub import snapshot_download
    try:
        location = snapshot_download(setting['model_id'], revision=setting['revision'], local_files_only=True)
    except Exception:
        if not allow_downloads:
            raise RuntimeError(f'MoLab checkpoint unavailable: {setting["model_id"]}') from None
        location = snapshot_download(setting['model_id'], revision=setting['revision'])
    protocol.MODEL_LOCAL_DIR = Path(location)
    return protocol.CaptionGenerator(SimpleNamespace(caption=cfg))


def _safe(value):
    """An error field we may record: None, or a plain token. Free text (which may carry request details) is dropped."""
    return value if value is None or (isinstance(value, str) and SAFE_TOKEN.fullmatch(value)) else None


OPENAI_ATTEMPTS = 5                      # the vendor policy (stop_after_attempt(5)), kept
OPENAI_RETRY_STATUS = (408, 409, 429)    # plus every status >= 500; 404 and the other client errors are never retried
OPENAI_WAIT_SECONDS = (1.0, 30.0)        # random exponential wait, minimum 1 s, maximum 30 s (the vendor's tenacity wait)


def openai_retryable(error):
    """The vendor's retry rule without tenacity: connection and timeout errors, 408/409/429 and every status >= 500."""
    from openai import APIConnectionError, APIStatusError, APITimeoutError
    if isinstance(error, (APIConnectionError, APITimeoutError)):
        return True
    return isinstance(error, APIStatusError) and (error.status_code in OPENAI_RETRY_STATUS or error.status_code >= 500)


def openai_call_with_retry(call, *, sleep=time.sleep, uniform=random.uniform):
    """Calls until success, a non-retryable error, or OPENAI_ATTEMPTS failures; the last error is raised."""
    low, high = OPENAI_WAIT_SECONDS
    for attempt in range(1, OPENAI_ATTEMPTS + 1):
        try:
            return call()
        except Exception as error:
            if attempt == OPENAI_ATTEMPTS or not openai_retryable(error):
                raise
            sleep(uniform(low, min(high, low * 2 ** attempt)))
    raise RuntimeError('unreachable: the loop returns or raises')


def make_openai_infer(generator, *, sleep=time.sleep, uniform=random.uniform):
    """Replaces the vendor's _infer_api_one on the OpenAI path. The vendor version imports tenacity and always sends the
    reasoning parameter; this one sends the same request without reasoning (store=False, the prompt, the PNG as base64
    with detail high, 2048 output tokens) and retries locally. The vendor's _api_safe still turns a raised error into the
    same error record."""
    def infer(path):
        data = Path(path).read_bytes()
        mime = mimetypes.guess_type(str(path))[0] or 'image/png'
        encoded = base64.b64encode(data).decode('ascii')

        def call():
            response = generator.client.responses.create(
                model=generator.model_name, store=False, max_output_tokens=MAX_OUTPUT_TOKENS,
                input=[{'role': 'user', 'content': [{'type': 'input_text', 'text': PROMPT},
                                                   {'type': 'input_image', 'image_url': f'data:{mime};base64,{encoded}',
                                                    'detail': 'high'}]}])
            if response.status != 'completed':
                raise ValueError(f'Incomplete caption response: {response.status}')
            return response

        response = openai_call_with_retry(call, sleep=sleep, uniform=uniform)
        text = response.output_text
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Empty caption')
        usage = response.usage.model_dump(mode='json') if response.usage else None
        return {'status': 'ok', 'caption': text.strip(),
                'response': {'response_id': response.id, 'model': response.model, 'usage': usage}}
    return infer


def load_openai_generator(protocol, model_id=MODEL_SETTINGS['gpt54']['model_id']):
    """The protocol's CaptionGenerator on the official endpoint. The key is read from OPENAI_API_KEY by the protocol and is
    never printed. Errors raised by responses.create are kept (HTTP status, code, type, param, request id; no free text)."""
    require_molab()
    cfg = SimpleNamespace(caption=SimpleNamespace(provider='openai', model_id=model_id, revision=model_id,
                                                  quantization='none', prompt=PROMPT, max_new_tokens=MAX_NEW_TOKENS,
                                                  max_image_pixels=MAX_IMAGE_PIXELS, min_image_pixels=MIN_IMAGE_PIXELS,
                                                  attention=ATTENTION, timeout=TIMEOUT_SECONDS,
                                                  max_output_tokens=MAX_OUTPUT_TOKENS, reasoning_effort=REASONING_EFFORT))
    generator = protocol.CaptionGenerator(cfg)
    generator.last_error = {}
    original = generator.client.responses.create

    def recording_create(**kwargs):
        try:
            return original(**kwargs)
        except Exception as error:
            body = getattr(error, 'body', None)
            nested = body.get('error', {}) if isinstance(body, dict) else {}
            generator.last_error = dict(error_type=type(error).__name__, http_status=getattr(error, 'status_code', None),
                                        code=_safe(getattr(error, 'code', None) or nested.get('code')),
                                        type=_safe(getattr(error, 'type', None) or nested.get('type')),
                                        param=_safe(getattr(error, 'param', None) or nested.get('param')),
                                        request_id=_safe(getattr(error, 'request_id', None)))
            raise

    generator.client.responses.create = recording_create
    generator._infer_api_one = make_openai_infer(generator)    # replaces the vendor method (tenacity import, reasoning)
    generator.official_endpoint = str(generator.client.base_url).rstrip('/') == OPENAI_ENDPOINT
    return generator


def default_factory(model, allow_downloads):
    """The generator of one VLM. Pins are checked inside each loader; a mismatch raises before any caption is made."""
    if model == 'gemma4_e4b':
        return gemma_captioner.load_generator(allow_downloads=allow_downloads)
    protocol = load_protocol(trace_path=None)
    if model == 'gpt54':
        return load_openai_generator(protocol)
    return load_local_generator(protocol, model, allow_downloads)


def caption_items(run_root, inputs_dir):
    """Clean targets first (pairs 0..99), then every existing adv.png of the three methods. Each item is a dict."""
    run_root, inputs_dir = Path(run_root), Path(inputs_dir)
    items = [dict(pair_id=pid, method=CLEAN, path=inputs_dir / 'images' / 'target' / f'{pid:04d}.png') for pid in PAIRS]
    for method in METHODS:
        for pid in PAIRS:
            path = run_root / METHOD_DIRS[method] / f'{pid:04d}' / 'adv.png'
            if path.exists():
                items.append(dict(pair_id=pid, method=method, path=path))
    for item in items:
        item['image_sha256'] = sha_bytes(item['path'].read_bytes()) if item['path'].exists() else None
    return items


def read_done(path):
    """(pair_id, method, image_sha256) of every successful line; a partial last line is ignored."""
    done = set()
    if not Path(path).exists():
        return done
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get('status') == 'ok' and row.get('caption'):
            done.add((row['pair_id'], row['method'], row['image_sha256']))
    return done


def _free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _generation_protocol(model, generator):
    """What was asked of the model, recorded with every caption row (no key, no secret)."""
    if model == 'gpt54':
        return dict(provider='openai', model_id='gpt-5.4', prompt=PROMPT, image_detail='high', store=False,
                    reasoning='not sent (no reasoning parameter)', max_output_tokens=MAX_OUTPUT_TOKENS, temperature=None,
                    retry_policy='connection/timeout, 408/409/429, >=500; 5 attempts; 404 not retried (openai_retryable)',
                    source='vendor/eval_protocol_v32.py (request built by captions.make_openai_infer)',
                    source_sha256=PROTOCOL_SHA256)
    if model == 'gemma4_e4b':
        return dict(model_id=gemma_captioner.MODEL_ID, revision=gemma_captioner.REVISION, dtype='bfloat16',
                    prompt=PROMPT, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS, batch_size=1,
                    source='gemma_captioner.py', source_sha256=sha_bytes((_HERE / 'gemma_captioner.py').read_bytes()))
    return dict(**MODEL_SETTINGS[model], prompt=PROMPT, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS,
                batch_size=1, attention=ATTENTION, min_image_pixels=MIN_IMAGE_PIXELS, max_image_pixels=MAX_IMAGE_PIXELS,
                source='vendor/eval_protocol_v32.py', source_sha256=PROTOCOL_SHA256)


def _utc():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def caption_model(model, run_root, inputs_dir, output_dir, *, allow_downloads=False, generator_factory=None, log=print):
    """Caption every item for one VLM. generator_factory(model, allow_downloads) is injected by tests."""
    output = Path(output_dir) / f'{model}.jsonl'
    output.parent.mkdir(parents=True, exist_ok=True)
    items = [item for item in caption_items(run_root, inputs_dir) if item['image_sha256'] is not None]
    done = read_done(output)
    factory = generator_factory or default_factory
    generator = factory(model, allow_downloads)
    tokenizer = generator.processor.tokenizer if hasattr(generator, 'processor') else None
    generation = {}
    actual_model = getattr(generator, 'model', None)
    original_generate = getattr(actual_model, 'generate', None)
    if original_generate is not None:
        def capture_generate(*args, **kwargs):
            result = original_generate(*args, **kwargs)
            input_ids = kwargs.get('input_ids')
            if input_ids is not None:
                generated = result[0, input_ids.shape[1]:].tolist()
                eos_ids = actual_model.generation_config.eos_token_id
                eos_ids = eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids]
                generation.update(token_count=len(generated), eos=any(t in eos_ids for t in generated))
            return result
        actual_model.generate = capture_generate
    generation_protocol = _generation_protocol(model, generator)
    written = failed = 0
    state = 'complete'
    summary_extra = {}
    try:
        for index, item in enumerate(items):
            key = (item['pair_id'], item['method'], item['image_sha256'])
            if key in done:
                continue
            generation.clear()
            result = generator.generate_batch([str(item['path'])])[0]
            ok = result.get('status') == 'ok'
            if model == 'gpt54' and index == 0:       # the one preflight call; nothing else is sent if it fails
                last = getattr(generator, 'last_error', {}) or {}
                record = dict(model=model, state='ok' if ok else 'failed', pair_id=item['pair_id'], method=item['method'],
                              checked_utc=_utc(), official_openai_endpoint=bool(getattr(generator, 'official_endpoint', False)),
                              bulk_calls_started=0, error_type=None if ok else result.get('error', {}).get('error_type'))
                if not ok:
                    record.update(http_status=last.get('http_status'), code=last.get('code'), type=last.get('type'),
                                  param=last.get('param'), request_id=last.get('request_id'),
                                  error_type=last.get('error_type') or record['error_type'])
                (Path(output_dir) / PREFLIGHT_NAME).write_text(json.dumps(record, indent=2, sort_keys=True) + '\n',
                                                               encoding='utf-8')
                if not ok:
                    state = 'preflight_failed'
                    summary_extra = dict(preflight=record)
                    break
            caption = result.get('caption') if ok else None
            retokenized_count = None
            if ok and tokenizer is not None:
                retokenized_count = len(tokenizer(caption, add_special_tokens=False)['input_ids'])
            row = dict(model=model, pair_id=item['pair_id'], method=item['method'], image_sha256=item['image_sha256'],
                       status=result.get('status'), caption=caption, token_count=generation.get('token_count'),
                       eos=generation.get('eos'), retokenized_caption_count=retokenized_count,
                       token_metadata='raw_generate_output' if generation else 'unavailable',
                       generation_protocol=generation_protocol, error=None if ok else result.get('error'))
            with output.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
            if ok:
                done.add(key)
            else:
                failed += 1
            written += 1
            log(json.dumps(dict(event='caption', model=model, done=len(done), total=len(items),
                                pair=item['pair_id'], method=item['method'], status=row['status'])))
    finally:
        if original_generate is not None:
            actual_model.generate = original_generate
        del generator
        _free_gpu()
    lines = len(read_done(output))
    if state == 'complete' and lines != CAPTIONS_PER_MODEL:
        state = 'incomplete'
    if model == 'gpt54' and state == 'complete' and not (Path(output_dir) / PREFLIGHT_NAME).exists():
        state = 'no_preflight_record'
    return dict(model=model, state=state, written=written, failed=failed, lines=lines, expected=CAPTIONS_PER_MODEL,
                items=len(items), path=str(output), **summary_extra)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', choices=sorted(MODEL_SETTINGS), required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--inputs-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--allow-downloads', action='store_true')
    args = parser.parse_args(argv)
    require_molab()
    missing = missing_packages(args.model)
    if missing:
        print('E28_MISSING_PACKAGES ' + ' '.join(missing) + f' ({args.model} skipped; nothing installed)', flush=True)
        return 3
    try:
        summary = caption_model(args.model, args.run_root, args.inputs_dir, args.output_dir,
                                allow_downloads=args.allow_downloads)
    except gemma_captioner.GemmaRefused as error:
        print('E28_GEMMA_REFUSED ' + str(error), flush=True)
        return 6
    print(json.dumps(dict(event='caption_done', **summary)), flush=True)
    if summary['state'] == 'preflight_failed':
        print('E28_GPT54_PREFLIGHT_FAILED ' + json.dumps(summary.get('preflight', {}), sort_keys=True), flush=True)
        return 5
    return 0 if summary['state'] == 'complete' and not summary['failed'] else 1


if __name__ == '__main__':
    sys.exit(main())
