"""Shared protocol for the exp29 independent LLaVA caption bank (pairs 100-999).

Pure-Python and dependency-light (stdlib + Pillow). Imported locally by the builder and
the tests, and by the MoLab runner from the same directory. No evaluated-VLM captions
are read or produced here.

Research objective (bank role only): provide independent LLaVA-1.5-7B captions of the
clean source and target images so that the exp29 attack construction never uses an
evaluated VLM caption. Clean-reference captions for scoring are produced separately by
each evaluated VLM and are out of scope for this module.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

from PIL import Image

SCHEMA_INPUT_MANIFEST = 'exp29_caption_bank_input_manifest_v1'
SCHEMA_BANK = 'exp29_llava_pairs100_999_caption_bank_v1'
SCHEMA_PARITY_REFERENCE = 'exp29_llava_dev100_parity_reference_v1'
SCHEMA_PARITY_REPORT = 'exp29_llava_parity_report_v1'

MODEL_ID = 'llava-hf/llava-1.5-7b-hf'
MODEL_REVISION = 'b234b804b114d9e37bb655e11cbbb5f5e971b7a9'
PROMPT = 'Describe this image in one concise sentence, no longer than 20 words.'
PROMPT_TEMPLATE = 'USER: <image>\n{prompt} ASSISTANT:'
DO_SAMPLE = False
NUM_BEAMS = 1
MAX_NEW_TOKENS = 128
SEED = 1234
EOS_TOKEN_ID = 2
IMAGE_SIZE = 224
ROLES = ('source', 'target')

PAIR_START = 100
PAIR_END = 999  # inclusive
PARITY_PAIRS = (0, 1, 50, 99)  # re-captioned from the dev100 bank before the long run
DEV100_MAX_PAIR = 99

REPO_SOURCE_DIR = 'datasets/resources/images/bigscale/nips17'
REPO_TARGET_DIR = 'datasets/resources/images/target_images/1'
REPO_DEV100_BANK = 'outputs/v5/eda_h57_llava_dev100_caption_bank.json'
REPO_CAPTION_MANIFEST = 'datasets/mpc_attack_full_bundle_v1/refs/h57_1000pair_llava_caption_manifest_v1.json'

ROW_KEYS = (
    'pair_id', 'id', 'role', 'raw_sha256', 'original_rgb_sha256', 'crop_rgb_sha256', 'original_size',
    'model_input_ids', 'status', 'generated_token_ids', 'full_output_token_ids', 'eos_observed',
    'limit_hit', 'caption', 'caption_sha256', 'invalid_reasons',
)


def pair_ids(start: int = PAIR_START, end: int = PAIR_END) -> list[int]:
    return list(range(start, end + 1))


def pair_id_str(pid: int) -> str:
    return f'{pid:04d}'


def source_path(root: Path, pid: int) -> Path:
    return Path(root) / REPO_SOURCE_DIR / f'{pid}.png'


def target_path(root: Path, pid: int) -> Path:
    return Path(root) / REPO_TARGET_DIR / f'{pid}.jpg'


def member_name(role: str, pid: int, group: str = 'images') -> str:
    if role not in ROLES:
        raise ValueError(f'unknown role {role!r}')
    return f'{group}/{role}/{pid:04d}.png'


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def rgb_sha256(image: Image.Image) -> str:
    return sha256_bytes(image.convert('RGB').tobytes())


def prepare_image(image: Image.Image) -> Image.Image:
    """RGB convert, bicubic resize of the shorter edge to 224, center crop 224.

    Matches torchvision Resize(224, BICUBIC, antialias) + CenterCrop(224) on PIL images:
    long edge = int(224 * long / short), crop offset = round((size - 224) / 2).
    Verified against the dev100 bank crop hashes (pairs 0-99) before use.
    """
    rgb = image.convert('RGB')
    width, height = rgb.size
    if min(width, height) != IMAGE_SIZE:
        if width <= height:
            new_size = (IMAGE_SIZE, int(IMAGE_SIZE * height / width))
        else:
            new_size = (int(IMAGE_SIZE * width / height), IMAGE_SIZE)
        rgb = rgb.resize(new_size, Image.Resampling.BICUBIC)
    width, height = rgb.size
    left = int(round((width - IMAGE_SIZE) / 2.0))
    top = int(round((height - IMAGE_SIZE) / 2.0))
    return rgb.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


def caption_text(generated_ids: list[int], decoded: str) -> str:
    """Decoded caption exactly as produced; only surrounding whitespace is stripped."""
    return decoded.strip()


def classify_generation(generated_ids: list[int], caption: str, *,
                        max_new_tokens: int = MAX_NEW_TOKENS, eos_token_id: int = EOS_TOKEN_ID) -> dict:
    """Outcome rules: limit hit, missing EOS and blank caption are invalid. No semantic retries."""
    eos_observed = eos_token_id if eos_token_id in generated_ids else None
    limit_hit = eos_observed is None and len(generated_ids) >= max_new_tokens
    reasons = []
    if limit_hit:
        reasons.append('limit_hit')
    elif eos_observed is None:
        reasons.append('missing_eos')
    if not caption.strip():
        reasons.append('blank_caption')
    return dict(status='complete' if not reasons else 'invalid', eos_observed=eos_observed,
                limit_hit=limit_hit, invalid_reasons=reasons)


def build_row(*, pair_id: int, role: str, expected: dict, model_input_ids: list[int],
              generated_ids: list[int], caption: str, eos_token_id: int = EOS_TOKEN_ID,
              max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
    outcome = classify_generation(generated_ids, caption, max_new_tokens=max_new_tokens,
                                  eos_token_id=eos_token_id)
    return dict(
        pair_id=pair_id, id=pair_id_str(pair_id), role=role,
        raw_sha256=expected['raw_sha256'], original_rgb_sha256=expected['original_rgb_sha256'],
        crop_rgb_sha256=expected['crop_rgb_sha256'], original_size=list(expected['original_size']),
        model_input_ids=list(model_input_ids), status=outcome['status'],
        generated_token_ids=list(generated_ids), full_output_token_ids=list(model_input_ids) + list(generated_ids),
        eos_observed=outcome['eos_observed'], limit_hit=outcome['limit_hit'], caption=caption,
        caption_sha256=sha256_bytes(caption.encode('utf-8')), invalid_reasons=outcome['invalid_reasons'],
    )


def validate_row(row: dict, expected: dict, *, max_new_tokens: int = MAX_NEW_TOKENS,
                 eos_token_id: int = EOS_TOKEN_ID) -> list[str]:
    """Return a list of problems; an empty list means the row is consistent with its input."""
    problems = []
    missing = [key for key in ROW_KEYS if key not in row]
    if missing:
        return [f'missing keys {missing}']
    if row['pair_id'] != expected['pair_id'] or row['role'] != expected['role']:
        problems.append('pair/role mismatch')
    if row['id'] != pair_id_str(expected['pair_id']):
        problems.append('id mismatch')
    for key in ('raw_sha256', 'original_rgb_sha256', 'crop_rgb_sha256'):
        if row[key] != expected[key]:
            problems.append(f'{key} mismatch')
    generated = row['generated_token_ids']
    if len(generated) > max_new_tokens:
        problems.append('generated longer than max_new_tokens')
    if row['full_output_token_ids'] != list(row['model_input_ids']) + list(generated):
        problems.append('full_output_token_ids not input+generated')
    if row['caption_sha256'] != sha256_bytes(row['caption'].encode('utf-8')):
        problems.append('caption_sha256 mismatch')
    outcome = classify_generation(generated, row['caption'], max_new_tokens=max_new_tokens,
                                  eos_token_id=eos_token_id)
    for key in ('status', 'eos_observed', 'limit_hit', 'invalid_reasons'):
        if row[key] != outcome[key]:
            problems.append(f'{key} inconsistent with generated tokens')
    return problems


def read_rows_jsonl(path: Path) -> list[dict]:
    """Read complete JSONL rows; a trailing partial line from an interrupted write is dropped."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    lines = path.read_text(encoding='utf-8').split('\n')
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index == len(lines) - 1 or all(not rest.strip() for rest in lines[index + 1:]):
                break
            raise ValueError(f'corrupt JSONL line {index + 1} in {path}')
    return rows


def repair_jsonl_tail(path: Path) -> str:
    """Make the JSONL end on a newline before any append (call before opening for append).

    A crash can leave an unterminated last line. If that fragment is a complete JSON object
    (only the newline is missing) it is kept and terminated; otherwise it is truncated back
    to the last newline so the next appended row starts on a fresh line. Returns the action:
    'none', 'terminated' or 'truncated'.
    """
    path = Path(path)
    if not path.exists():
        return 'none'
    data = path.read_bytes()
    if not data or data.endswith(b'\n'):
        return 'none'
    cut = data.rfind(b'\n') + 1
    fragment = data[cut:]
    try:
        complete = isinstance(json.loads(fragment.decode('utf-8')), dict)
    except (UnicodeDecodeError, json.JSONDecodeError):
        complete = False
    with open(path, 'r+b') as stream:
        if complete:
            stream.seek(0, os.SEEK_END)
            stream.write(b'\n')
            action = 'terminated'
        else:
            stream.truncate(cut)
            action = 'truncated'
        stream.flush()
        os.fsync(stream.fileno())
    return action


def append_row_jsonl(handle, row: dict) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    handle.flush()
    os.fsync(handle.fileno())


def write_json_atomic(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with open(temporary, 'w', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=1)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def summarize_bank(rows: list[dict], expected_keys: list[tuple[int, str]], identity: dict) -> dict:
    by_key = {(row['pair_id'], row['role']): row for row in rows}
    invalid = [key for key, row in by_key.items() if row['status'] != 'complete']
    missing = [key for key in expected_keys if key not in by_key]
    ordered = [by_key[key] for key in expected_keys if key in by_key]
    status = 'complete' if not missing and not invalid else 'incomplete'
    return dict(
        schema=SCHEMA_BANK, status=status, scope='exp29 independent LLaVA construction captions, pairs 100-999; '
        'evaluator references excluded', identity=identity,
        generation_attempts=len(rows), valid_rows=len(rows) - len(invalid), invalid_rows=len(invalid),
        limit_hits=sum(1 for row in rows if row['limit_hit']), missing_rows=len(missing),
        invalid_keys=[list(key) for key in invalid], victim_calls=0, judge_calls=0, attack_calls=0,
        rows=ordered,
    )
