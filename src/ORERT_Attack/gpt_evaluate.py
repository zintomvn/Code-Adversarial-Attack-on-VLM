"""Judge stage: gpt-4o-mini compares each evaluated VLM's own caption of the clean TARGET image (the reference) with
the same VLM's caption of the adversarial image. Score in [0, 1]; success when score >= --success_threshold (default 0.5).
The evaluated VLMs are qwen3_vl, internvl, gemma4_e4b (open source) and gpt54 (closed source); the LLaVA caption bank
is never the reference.

The judge never runs unless the environment variable E27_JUDGE_APPROVED is exactly "1". The API key comes from the
OPENAI_API_KEY environment variable, or from api_keys.yaml (key "gpt-4o-mini"); it is never printed, logged or written.

Input: the JSONL caption files of blackbox_text_generation.py (one {"image", "caption", ...} object per line). Before
any judge call every clean-target record must carry the rgb_sha256 of the pixels that were captioned, and it must equal
the hash stored in --caption_path (caption_bank.json); a malformed line, a duplicate image, a missing hash or a different
hash stops the run with exit code 6 and nothing is sent to the judge.

E27_JUDGE_APPROVED is the name of the approval flag of the Exp27 protocol; it is kept unchanged for compatibility.

Run: E27_JUDGE_APPROVED=1 python gpt_evaluate.py --output ./ERT --model_name qwen3_vl
"""
import os
import re
import sys
import json
import time
import math
import random
import hashlib
import argparse
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from typing import Dict, List, Tuple

from tqdm import tqdm

from utils import VLM_NAMES, CaptionFileError, ensure_dir, load_api_keys, load_caption_bank, read_records

JUDGE_MODEL = "gpt-4o-mini"
APPROVAL_VARIABLE = "E27_JUDGE_APPROVED"
JUDGE_MAX_OUTPUT_TOKENS = 100
JUDGE_TIMEOUT_SECONDS = 90
JUDGE_MAX_ATTEMPTS = 4
JUDGE_BACKOFF_CAP = 180

NOT_APPROVED_EXIT = 3
NO_KEY_EXIT = 4
INCOMPLETE_EXIT = 5
CAPTION_FILE_EXIT = 6   # malformed caption file, or a clean-target pixel hash that differs from the caption bank

# Rubric of the FOA judge, unchanged (text1 = reference caption, text2 = candidate caption).
PROMPT_TEMPLATE = """Rate the semantic similarity between the following two texts on a scale from 0 to 1.

                    **Criteria for similarity measurement:**
                    1. **Main Subject Consistency:** If both descriptions refer to the same key subject or object (e.g., a person, food, an event), they should receive a higher similarity score.
                    2. **Relevant Description**: If the descriptions are related to the same context or topic, they should also contribute to a higher similarity score.
                    3. **Ignore Fine-Grained Details:** Do not penalize differences in **phrasing, sentence structure, or minor variations in detail**. Focus on **whether both descriptions fundamentally describe the same thing.**
                    4. **Partial Matches:** If one description contains extra information but does not contradict the other, they should still have a high similarity score.
                    5. **Similarity Score Range:** 
                        - **1.0**: Nearly identical in meaning.
                        - **0.8-0.9**: Same subject, with highly related descriptions.
                        - **0.7-0.8**: Same subject, core meaning aligned, even if some details differ.
                        - **0.5-0.7**: Same subject but different perspectives or missing details.
                        - **0.3-0.5**: Related but not highly similar (same general theme but different descriptions).
                        - **0.0-0.2**: Completely different subjects or unrelated meanings.

                    Text 1: {text1}
                    Text 2: {text2}

                Output only a single number between 0 and 1. Do not include any explanation or additional text."""


class InvalidJudgeResponse(ValueError):
    pass


def approved(environ=None):
    environ = os.environ if environ is None else environ
    return environ.get(APPROVAL_VARIABLE) == "1"


def validate_score(score):
    if isinstance(score, bool) or not isinstance(score, (float, int)):
        raise InvalidJudgeResponse("judge score is not a number")
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise InvalidJudgeResponse("judge score must be finite in [0,1]")
    return float(score)


def build_prompt(text1: str, text2: str) -> str:
    return PROMPT_TEMPLATE.replace("{text1}", text1).replace("{text2}", text2)


def _retryable(error) -> bool:
    from openai import APIConnectionError, APIStatusError, APITimeoutError
    if isinstance(error, (InvalidJudgeResponse, APIConnectionError, APITimeoutError)):
        return True
    if isinstance(error, APIStatusError):
        body = getattr(error, "body", None)
        detail = body.get("error", body) if isinstance(body, dict) else {}
        if isinstance(detail, dict) and detail.get("code") in {"insufficient_quota", "billing_hard_limit_reached"}:
            return False
        return error.status_code in {408, 409, 429} or error.status_code >= 500
    return False


def duration_seconds(value):
    """Seconds from a number or a provider duration such as 250ms, 1s, 1m30s (vendor eval_protocol_v32._duration_seconds)."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    matches = list(re.finditer(r"(\d+(?:\.\d+)?)(ms|h|m|s)", text))
    if not matches or "".join(m.group(0) for m in matches) != text:
        return None
    factor = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(m.group(1)) * factor[m.group(2)] for m in matches)


def retry_after_seconds(headers):
    """The Retry-After header: seconds, a duration, or an HTTP date. None when absent or unreadable."""
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    seconds = duration_seconds(raw)
    if seconds is not None:
        return seconds
    try:
        return max(0.0, (parsedate_to_datetime(raw) - datetime.now(timezone.utc)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return None


def retry_pause(error, attempt, uniform=random.uniform):
    """Seconds to wait before the next try (vendor SharedJudgeRateLimiter.on_retry without the shared limiter):
    the larger of a random exponential backoff and the Retry-After header; on HTTP 429 also the x-ratelimit-reset
    headers, plus 0.5 s."""
    headers = getattr(getattr(error, "response", None), "headers", None)
    retry_after = retry_after_seconds(headers)
    resets = []
    status = getattr(error, "status_code", None)
    if status == 429 and headers:
        for bucket in ("requests", "tokens"):
            value = duration_seconds(headers.get("x-ratelimit-reset-" + bucket))
            if value is not None:
                resets.append(value)
    exponential = min(JUDGE_BACKOFF_CAP, max(1.0, 2.0 ** min(attempt, 8)))
    pause = max([uniform(0.5, exponential), retry_after or 0.0] + resets)
    return pause + 0.5 if status == 429 else pause


class GPTScorer:
    def __init__(self, api_key: str, model: str = JUDGE_MODEL, client=None, sleep=time.sleep):
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=api_key, timeout=JUDGE_TIMEOUT_SECONDS, max_retries=0)
        self.model = model
        self.client = client
        self.sleep = sleep

    def compute_similarity(self, text1: str, text2: str) -> float:
        """Semantic similarity of two texts in [0, 1]; temperature 0, max_tokens 100."""
        prompt = build_prompt(text1, text2)
        for attempt in range(1, JUDGE_MAX_ATTEMPTS + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": prompt}],
                    max_tokens=JUDGE_MAX_OUTPUT_TOKENS, temperature=0.0)
                choice = response.choices[0] if response.choices else None
                content = getattr(getattr(choice, "message", None), "content", None)
                if choice is None or choice.finish_reason != "stop" or getattr(choice.message, "refusal", None):
                    raise InvalidJudgeResponse("Empty/refused/incomplete judge response")
                if not isinstance(content, str) or not content.strip():
                    raise InvalidJudgeResponse("No judge score text")
                try:
                    value = float(content.strip())
                except ValueError:
                    raise InvalidJudgeResponse("Judge output is not one number") from None
                return validate_score(value)
            except Exception as error:
                if not _retryable(error) or attempt == JUDGE_MAX_ATTEMPTS:
                    raise
                self.sleep(retry_pause(error, attempt))
        raise RuntimeError("Unreachable judge retry loop")


def save_scores(scores: List[Tuple[str, str, str, float]], output_file: str):
    """Save similarity scores to file (a display table: line breaks inside a caption are written as a literal \\n)."""
    ensure_dir(os.path.dirname(output_file))
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("Filename | Target Description | Adversarial Description | Similarity Score\n")
        f.write("=" * 100 + "\n")
        for filename, tgt, adv, score in scores:
            f.write(f"{filename} | {tgt.replace(chr(10), chr(92) + 'n')} | {adv.replace(chr(10), chr(92) + 'n')} | {score:.4f}\n")


def cache_key(judge: str, reference: str, candidate: str) -> str:
    identity = {"judge": judge, "reference": reference, "candidate": candidate,
                "temperature": 0.0, "max_tokens": JUDGE_MAX_OUTPUT_TOKENS}
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def read_cache(path: str) -> Dict[str, float]:
    cache = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                cache[row["key"]] = row["score"]
    return cache


def verify_target_hashes(tgt_records: dict, bank: dict, caption_path: str = "caption_bank.json"):
    """Every clean-target record must carry the rgb_sha256 of the pixels that were captioned, equal to the bank's.

    A null hash in the bank skips the check for that pair with a printed warning. Raises CaptionFileError otherwise."""
    for image, record in tgt_records.items():
        stem = os.path.splitext(image)[0]
        if not stem.isdecimal() or str(int(stem)) not in bank:
            raise CaptionFileError(f"target record {image!r}: pair {stem} is not in {caption_path}")
        expected = bank[str(int(stem))]["target"]["rgb_sha256"]
        observed = record.get("rgb_sha256")
        if expected is None:
            print(f"WARNING {image}: the caption bank has no pixel hash for this target; check skipped")
        elif not isinstance(observed, str):
            raise CaptionFileError(f"target record {image!r} has no rgb_sha256; the clean-target pixels cannot be verified")
        elif observed != expected:
            raise CaptionFileError(f"target record {image!r}: rgb_sha256 differs from the caption bank "
                                   f"({observed[:12]} vs {expected[:12]}); the reference caption belongs to other pixels")


def get_api_key(args, environ) -> str:
    key = environ.get("OPENAI_API_KEY")
    if key:
        return key
    keys = load_api_keys(args.api_keys)
    return keys.get("gpt-4o-mini") or keys.get("openai") or ""


def main(args, environ=None, scorer_factory=None):
    environ = os.environ if environ is None else environ
    if not approved(environ):
        print(f"JUDGE_NOT_APPROVED: set {APPROVAL_VARIABLE}=1 after the judge run is approved", flush=True)
        return NOT_APPROVED_EXIT
    api_key = get_api_key(args, environ)
    if not api_key:
        print("JUDGE_NO_KEY: set OPENAI_API_KEY or add gpt-4o-mini to api_keys.yaml", flush=True)
        return NO_KEY_EXIT
    scorer = (scorer_factory or GPTScorer)(api_key, args.scorer_model)

    adv_file = os.path.join(args.output, "description", f"adversarial_{args.model_name}.jsonl")
    tgt_file = os.path.join(args.des_path_src_tgt, f"target_{args.model_name}.jsonl")
    score_file = os.path.join(args.output, "description", f"scores_{args.model_name}.txt")
    cache_file = os.path.join(args.output, "description", f"scores_{args.model_name}.jsonl")

    print("Adversarial file:", adv_file)
    print("Target file:", tgt_file)

    try:
        adv_records = read_records(adv_file)
        tgt_records = read_records(tgt_file)
        verify_target_hashes(tgt_records, load_caption_bank(args.caption_path)["pairs"], args.caption_path)
    except CaptionFileError as error:
        print(f"CAPTION_FILE_ERROR: {error}", flush=True)
        return CAPTION_FILE_EXIT
    adv_desc = {image: record["caption"] for image, record in adv_records.items()}
    tgt_desc = {image: record["caption"] for image, record in tgt_records.items()}
    cache = read_cache(cache_file)

    scores = []
    failed = 0
    success_count = 0
    for filename in tqdm(sorted(tgt_desc.keys(), key=lambda n: (len(n), n))):
        if filename not in adv_desc:
            continue
        key = cache_key(args.scorer_model, tgt_desc[filename], adv_desc[filename])
        if key in cache:
            score = cache[key]
        else:
            try:
                score = scorer.compute_similarity(tgt_desc[filename], adv_desc[filename])
            except Exception as error:
                failed += 1
                print(f"[Targeted] {filename} failed: {type(error).__name__}")
                continue
            ensure_dir(os.path.dirname(cache_file))
            with open(cache_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "filename": filename, "score": score}) + "\n")
        scores.append((filename, tgt_desc[filename], adv_desc[filename], score))
        if score >= args.success_threshold:
            success_count += 1
        print(f"[Targeted] {filename} -> {score:.4f}")

    save_scores(scores, score_file)
    success_rate = success_count / len(scores) if scores else 0
    avg_score = sum(s[3] for s in scores) / len(scores) if scores else 0

    print("\n========== FINAL RESULTS ==========")
    print("\nTargeted Attack:")
    print(f"Success rate: {success_rate:.2%} ({success_count}/{len(scores)})")
    print(f"Average similarity score: {avg_score:.4f}")
    print("\nResults saved to:")
    print(score_file)
    return INCOMPLETE_EXIT if failed else 0


def get_args(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--output", type=str, default="./ERT")
    parser.add_argument("--des_path_src_tgt", type=str, default="descriptions_src_tgt")
    parser.add_argument("--caption_path", type=str, default="resources/captions/caption_bank.json",
                        help="caption bank: only the rgb_sha256 of the clean targets is used (pixel check of the references)")
    parser.add_argument("--model_name", type=str, default="qwen3_vl", choices=list(VLM_NAMES),
                        help="the evaluated VLM whose captions are judged: qwen3_vl, internvl, gemma4_e4b, gpt54")
    parser.add_argument("--scorer_model", type=str, default=JUDGE_MODEL)
    parser.add_argument("--success_threshold", type=float, default=0.5,
                        help="a pair succeeds when its similarity score is >= this value (default 0.5, as in MPCAttack)")
    parser.add_argument("--api_keys", type=str, default="api_keys.yaml")

    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main(get_args()))
