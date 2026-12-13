"""Exp28 judge (Stage 2b). Never called by the supervisor unless E28_JUDGE_APPROVED is exactly "1" in the environment.

Judge: gpt-4o-mini through the frozen rubric of vendor/eval_protocol_v32.py (GPTScorer.compute_similarity, temperature 0,
max_tokens 100), the same code path as evaluation.py and Exp27. For each VLM (qwen3_vl, internvl, gemma4_e4b, gpt54), each
pair (0..99) and each method (ERT, MPC, PRAF):
  score = compute_similarity(reference = the same VLM's caption of the clean target,
                             candidate = the same VLM's caption of the method's adv.png)
Scores are validated finite in [0, 1] and cached per identity, so a rerun never re-judges a scored row and fills only the
missing ones. 4 x 3 x 100 = 1200 judgements. One judgement gets up to ATTEMPTS tries; a judgement that still fails is written
to judge_errors.jsonl and the stage goes on with the next one. A broken caption file costs only its own VLM. A VLM whose
caption file is missing (for example a skipped GPT-5.4 branch) is skipped and reported, never replaced. judge_run.json holds
the per-VLM counts; the exit code is 0 only when all 1200 rows are scored and no VLM was skipped (5 otherwise).
OPENAI_API_KEY is read from the environment only; it is never printed, logged or written.

Run (after the user approves): E28_JUDGE_APPROVED=1 python judge.py --captions-dir <run>/captions --output-dir <run>/judge
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from protocol import CAPTION_MODELS, METHODS, PAIRS  # noqa: E402

JUDGE_MODEL = 'gpt-4o-mini'
APPROVAL_VARIABLE = 'E28_JUDGE_APPROVED'
MODELS = CAPTION_MODELS
CLEAN = 'clean_target'
ATTEMPTS = 3                 # tries per judgement: the first try plus two retries
INCOMPLETE_EXIT = 5
ERRORS_NAME = 'judge_errors.jsonl'
SUMMARY_NAME = 'judge_run.json'


class JudgeNotApproved(RuntimeError):
    pass


def approved(environ=None):
    environ = os.environ if environ is None else environ
    return environ.get(APPROVAL_VARIABLE) == '1'


def validate_score(score):
    if isinstance(score, bool) or not isinstance(score, (float, int)):
        raise ValueError('judge score is not a number')
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('judge score must be finite in [0,1]')
    return float(score)


def identity(model, pair_id, method, reference_caption, candidate_caption, protocol_sha256):
    return {'model': model, 'pair_id': pair_id, 'method': method, 'reference_caption': reference_caption,
            'candidate_caption': candidate_caption, 'judge': JUDGE_MODEL, 'protocol_sha256': protocol_sha256,
            'temperature': 0.0, 'max_tokens': 100}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()


def read_captions(path):
    """{(pair_id, method): caption} for the successful captions of one VLM; the clean target uses method 'clean_target'."""
    table = {}
    if not Path(path).exists():
        return table
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row.get('status') == 'ok' and row.get('caption'):
            table[(row['pair_id'], row['method'])] = row['caption']
    return table


def read_scored(path):
    """{key: row} for the scored rows already on disk."""
    cache = {}
    path = Path(path)
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                cache[row['key']] = row
    return cache


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def score_with_retry(scorer, reference, candidate, *, attempts=ATTEMPTS, sleep=None):
    """One judgement with up to `attempts` tries. Returns (score, None), or (None, error dict). Never raises."""
    last = None
    for attempt in range(1, attempts + 1):
        try:
            return validate_score(scorer.compute_similarity(reference, candidate)), None
        except Exception as exc:  # one bad judgement must not stop the stage
            last = exc
            if attempt < attempts:
                (sleep or time.sleep)(2 ** attempt)
    return None, dict(error=type(last).__name__, message=str(last)[:300], attempts=attempts)


def score_model(model, captions, output_path, scorer, protocol_sha256, *, errors_path=None, attempts=ATTEMPTS,
                sleep=None):
    """Scores every method's candidate against the same VLM's clean-target caption. Rows already scored are skipped. A
    judgement that still fails after its retries goes to errors_path and the loop continues. Returns {'new', 'failed'}."""
    output_path = Path(output_path)
    cache = read_scored(output_path)
    new = failed = 0
    for (pair_id, method), candidate in sorted(captions.items(), key=lambda kv: kv[0]):
        if method == CLEAN or method not in METHODS:
            continue
        reference = captions.get((pair_id, CLEAN))
        if reference is None:
            continue
        identity_row = identity(model, pair_id, method, reference, candidate, protocol_sha256)
        key = digest(identity_row)
        if key in cache:
            continue
        score, error = score_with_retry(scorer, reference, candidate, attempts=attempts, sleep=sleep)
        if error is not None:
            failed += 1
            if errors_path is not None:
                append_jsonl(errors_path, dict(key=key, model=model, pair_id=pair_id, method=method, **error))
            continue
        row = dict(key=key, identity=identity_row, score=score)
        append_jsonl(output_path, row)
        cache[key] = row
        new += 1
    return dict(new=new, failed=failed)


def missing_count(model, captions, scored, protocol_sha256, pairs=PAIRS):
    """Judgements still missing for one VLM: every (pair, method) without a scored row for its current captions."""
    missing = 0
    for pair_id in pairs:
        reference = captions.get((pair_id, CLEAN))
        for method in METHODS:
            candidate = captions.get((pair_id, method))
            if reference is None or candidate is None:
                missing += 1
                continue
            if digest(identity(model, pair_id, method, reference, candidate, protocol_sha256)) not in scored:
                missing += 1
    return missing


def run_judge(captions_dir, output_dir, scorer, protocol_sha256, *, attempts=ATTEMPTS, sleep=None, pairs=PAIRS):
    """Judges every VLM that has a caption file. Returns the summary, which is also written to output_dir/judge_run.json."""
    output_dir = Path(output_dir)
    errors_path = output_dir / ERRORS_NAME
    models, skipped = {}, []
    for model in MODELS:
        captions_path = Path(captions_dir) / f'{model}.jsonl'
        if not captions_path.exists():
            skipped.append(model)
            models[model] = dict(skipped=True, new=0, failed=0, missing=len(pairs) * len(METHODS))
            print(f'E28_JUDGE model={model} skipped: no caption file (reported, never replaced)', flush=True)
            continue
        captions = {}
        try:
            captions = read_captions(captions_path)
            result = score_model(model, captions, output_dir / f'{model}.jsonl', scorer, protocol_sha256,
                                 errors_path=errors_path, attempts=attempts, sleep=sleep)
        except Exception as exc:  # a broken caption file costs this VLM's rows only; the other VLMs still run
            append_jsonl(errors_path, dict(model=model, method=None, error=type(exc).__name__,
                                           message=str(exc)[:300], attempts=0))
            result = dict(new=0, failed=0)
        missing = missing_count(model, captions, read_scored(output_dir / f'{model}.jsonl'), protocol_sha256, pairs)
        models[model] = dict(skipped=False, new=result['new'], failed=result['failed'], missing=missing)
        print(f'E28_JUDGE model={model} new={result["new"]} failed={result["failed"]} missing={missing}', flush=True)
    total_missing = sum(entry['missing'] for entry in models.values())
    summary = dict(judge=JUDGE_MODEL, expected=len(MODELS) * len(pairs) * len(METHODS), missing=total_missing,
                   skipped=skipped, models=models, complete=total_missing == 0 and not skipped)
    output_dir.mkdir(parents=True, exist_ok=True)
    temp = output_dir / (SUMMARY_NAME + '.tmp')
    temp.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(output_dir / SUMMARY_NAME)
    return summary


def main(argv=None, environ=None, scorer_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captions-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--protocol-trace', type=Path, default=None)
    args = parser.parse_args(argv)
    environ = os.environ if environ is None else environ
    if not approved(environ):
        print(f'E28_JUDGE_NOT_APPROVED set {APPROVAL_VARIABLE}=1 after the user approves the judge run', flush=True)
        return 3
    api_key = environ.get('OPENAI_API_KEY')
    if not api_key:
        print('E28_JUDGE_NO_KEY OPENAI_API_KEY is not set in this environment', flush=True)
        return 4
    from captions import PROTOCOL_PATH, PROTOCOL_SHA256, load_protocol
    protocol = load_protocol(PROTOCOL_PATH, trace_path=args.protocol_trace)
    if scorer_factory is None:
        scorer_factory = lambda key: protocol.GPTScorer(key, model=JUDGE_MODEL)  # noqa: E731
    scorer = scorer_factory(api_key)
    summary = run_judge(args.captions_dir, args.output_dir, scorer, PROTOCOL_SHA256)
    print('E28_JUDGE_SUMMARY ' + json.dumps(dict(complete=summary['complete'], missing=summary['missing'],
                                                 skipped=summary['skipped'])), flush=True)
    return 0 if summary['complete'] else INCOMPLETE_EXIT


if __name__ == '__main__':
    sys.exit(main())
