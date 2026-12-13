"""Receipts for every (method, pair): one adv.png, its sha256, and the quantized L-inf check against the clean source.

A pair is complete only when receipt.json says complete, adv.png exists with the recorded sha256, and the PNG pair
re-checks: 224x224 RGB on both sides and max |adv - source| <= EPSILON on the 8-bit values (the PNG is the quantized
image, so this is the check the method's output must pass). A receipt that fails the check can never be written as
complete (write_receipt raises), and is never trusted for resume (is_complete returns False).
"""
import hashlib
import json
import os
from pathlib import Path

from protocol import EPSILON

INPUT_RES = 224


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    return sha_bytes(Path(path).read_bytes())


def load_rgb(path):
    """uint8 array [224, 224, 3] of an RGB PNG. Raises on any other shape or mode."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        if image.mode != 'RGB' or image.size != (INPUT_RES, INPUT_RES):
            raise ValueError(f'{path}: expected RGB {INPUT_RES}x{INPUT_RES}, got {image.mode} {image.size}')
        return np.asarray(image, dtype=np.uint8).copy()


def quantized_linf(source_path, adv_path):
    """max |adv - source| over the 8-bit pixels of the two PNG files."""
    import numpy as np
    source = load_rgb(source_path).astype(np.int16)
    adv = load_rgb(adv_path).astype(np.int16)
    return int(np.abs(adv - source).max())


def check_pair(source_path, adv_path, epsilon=EPSILON):
    """Dict with linf, ok (linf <= epsilon), error (None, or why the pair cannot be read) and the sha256 of both files.
    Never writes anything and never raises for a missing, truncated or unreadable file: that pair is simply not ok."""
    try:
        source_sha, adv_sha = sha_file(source_path), sha_file(adv_path)
    except OSError as exc:
        return dict(linf=None, epsilon=epsilon, ok=False, error=f'unreadable file: {type(exc).__name__}',
                    source_sha256=None, adv_sha256=None)
    try:
        linf = quantized_linf(source_path, adv_path)
    except (OSError, ValueError, SyntaxError) as exc:
        return dict(linf=None, epsilon=epsilon, ok=False, error=f'{type(exc).__name__}: {str(exc)[:200]}',
                    source_sha256=source_sha, adv_sha256=adv_sha)
    return dict(linf=linf, epsilon=epsilon, ok=linf <= epsilon, error=None, source_sha256=source_sha,
                adv_sha256=adv_sha)


def failure_reason(check, epsilon=EPSILON):
    """Human-readable reason for a receipt that check_pair did not pass."""
    if check.get('error'):
        return f"PNG not readable or truncated ({check['error']})"
    return f"quantized linf {check['linf']} exceeds {epsilon}"


def write_receipt(directory, record):
    """Atomic write of receipt.json. status 'complete' requires record['linf'] <= epsilon; otherwise the write fails."""
    directory = Path(directory)
    if record.get('status') == 'complete':
        linf = record.get('linf')
        if linf is None or float(linf) > float(record.get('epsilon', EPSILON)):
            raise ValueError(f'receipt rejected: quantized linf {linf} exceeds epsilon {record.get("epsilon")}')
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / f'receipt.json.{os.getpid()}.tmp'
    temp.write_text(json.dumps(record, indent=2, allow_nan=False, sort_keys=True) + '\n', encoding='utf-8')
    temp.replace(directory / 'receipt.json')
    return directory / 'receipt.json'


def read_receipt(directory):
    path = Path(directory) / 'receipt.json'
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError:
        return None


def is_complete(directory, source_path, epsilon=EPSILON):
    """True only for a complete receipt whose adv.png still matches its sha and passes the linf check now."""
    receipt = read_receipt(directory)
    if not receipt or receipt.get('status') != 'complete':
        return False
    adv = Path(directory) / 'adv.png'
    if not adv.exists() or sha_file(adv) != receipt.get('adv_sha256'):
        return False
    try:
        linf = quantized_linf(source_path, adv)
    except (ValueError, OSError, SyntaxError):
        return False
    return linf <= epsilon and receipt.get('linf') == linf


def reject(directory, record, reason):
    """Records a rejected pair (never complete). Used when a method's output fails the check; the linf value stays
    visible in the receipt so the failure can be read."""
    return write_receipt(directory, dict(record, status='rejected', reason=reason))
