"""Exp27 judge (Stage 2b). Shipped in the bundle, NOT called by the supervisor and never run in Stage 1.

Refuses to run unless the environment variable E27_JUDGE_APPROVED is exactly "1" (the user's approval). Judge: gpt-4o-mini
through the frozen rubric of vendor/eval_protocol_v32.py (GPTScorer.compute_similarity, temperature 0, max_tokens 100),
the same code path as evaluation.py. For each VLM, each pair and each adversarial arm:
  score = compute_similarity(reference = the same VLM's caption of the clean target,
                             candidate = the same VLM's caption of the adversarial image)
The score is validated to be finite and in [0, 1]. Results are cached per identity so a rerun never re-judges.
OPENAI_API_KEY is read from the environment only; it is never printed, logged or written.

Run (after approval): E27_JUDGE_APPROVED=1 python judge.py --captions-dir <run>/captions --output-dir <run>/judge
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

JUDGE_MODEL = 'gpt-4o-mini'
APPROVAL_VARIABLE = 'E27_JUDGE_APPROVED'
ARMS = ('E27A_10V', 'E27B_10V_OT', 'E27C_10V_ERT')
MODELS = ('qwen3_vl', 'internvl')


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


def identity(model, pair_id, arm, reference_caption, candidate_caption, protocol_sha256):
    return {'model': model, 'pair_id': pair_id, 'arm': arm, 'reference_caption': reference_caption,
            'candidate_caption': candidate_caption, 'judge': JUDGE_MODEL, 'protocol_sha256': protocol_sha256,
            'temperature': 0.0, 'max_tokens': 100}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')
                          ).hexdigest()


def read_captions(path):
    """{(pair_id, arm): caption} for the successful captions of one VLM; clean targets use arm 'clean_target'."""
    table = {}
    if not Path(path).exists():
        return table
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row.get('status') == 'ok' and row.get('caption'):
            table[(row['pair_id'], row['arm'])] = row['caption']
    return table


def score_model(model, captions, output_path, scorer, protocol_sha256):
    """Score every adversarial arm against the same VLM's clean-target caption. scorer.compute_similarity is the
    frozen GPTScorer call. Returns the number of new judgements made."""
    cache = {}
    output_path = Path(output_path)
    if output_path.exists():
        for line in output_path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            cache[row['key']] = row
    new = 0
    for (pair_id, arm), candidate in sorted(captions.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if arm == 'clean_target' or arm not in ARMS:
            continue
        reference = captions.get((pair_id, 'clean_target'))
        if reference is None:
            continue
        identity_row = identity(model, pair_id, arm, reference, candidate, protocol_sha256)
        key = digest(identity_row)
        if key in cache:
            continue
        score = validate_score(scorer.compute_similarity(reference, candidate))
        row = dict(key=key, identity=identity_row, score=score)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        cache[key] = row
        new += 1
    return new


def main(argv=None, environ=None, scorer_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captions-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--protocol-trace', type=Path, default=None)
    args = parser.parse_args(argv)
    environ = os.environ if environ is None else environ
    if not approved(environ):
        print(f'E27_JUDGE_NOT_APPROVED set {APPROVAL_VARIABLE}=1 after the user approves the judge run', flush=True)
        return 3
    api_key = environ.get('OPENAI_API_KEY')
    if not api_key:
        print('E27_JUDGE_NO_KEY OPENAI_API_KEY is not set in this environment', flush=True)
        return 4
    from captions import PROTOCOL_SHA256, PROTOCOL_PATH, load_protocol
    protocol = load_protocol(PROTOCOL_PATH, trace_path=args.protocol_trace)
    if scorer_factory is None:
        scorer_factory = lambda key: protocol.GPTScorer(key, model=JUDGE_MODEL)  # noqa: E731
    scorer = scorer_factory(api_key)
    total = 0
    for model in MODELS:
        captions = read_captions(args.captions_dir / f'{model}.jsonl')
        total += score_model(model, captions, args.output_dir / f'{model}.jsonl', scorer, PROTOCOL_SHA256)
        print(f'E27_JUDGE model={model} new={total}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
