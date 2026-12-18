"""Shared utilities for the ORERT attack: seeds and crop rectangles, small tensor helpers, image saving, resource
loaders, caption-file helpers, checkpoint integrity.

step_seed and crop_rectangle are the two functions of the Exp16 ladder (vendor/historical_ladder.py) that the Exp27
arm E27C_10V_ERT used; their arithmetic is unchanged. Seed, image side and crop-scale range are explicit arguments:
get_args() of generate_adversarial_examples_ERT.py is the single source of their defaults (seed 2023, side 224,
crop scale 0.5 0.9, as in Exp27).
"""
import hashlib
import json
import math
import os
import random
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

CROP_RATIO = (3.0 / 4.0, 4.0 / 3.0)   # RandomResizedCrop aspect range of torchvision (not a flag)
VLM_NAMES = ('qwen3_vl', 'internvl', 'gemma4_e4b', 'gpt54')   # evaluated VLMs, Exp28 names


def require_molab():
    """Model weights are only loaded in MoLab (linux with CUDA). ERT_ALLOW_NON_MOLAB=1 bypasses the check."""
    if os.environ.get('ERT_ALLOW_NON_MOLAB') == '1':
        return
    if not sys.platform.startswith('linux') or not torch.cuda.is_available():
        raise RuntimeError('Pretrained models are loaded only on linux with CUDA (MoLab). '
                           'Set ERT_ALLOW_NON_MOLAB=1 to run elsewhere.')


def ensure_dir(path):
    """Create the directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


# ----------------------------------------------------------------------------------------- seeds and crops

def step_seed(pair_id, step, purpose, seed):
    """Seed for one pair/step/purpose. Deliberately independent of everything else."""
    digest = hashlib.sha256(f'{seed}:{pair_id:04d}:{step}:{purpose}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') % (2 ** 63 - 1)


def crop_rectangle(pair_id, step, role, height, width, scale, seed, ratio=CROP_RATIO):
    """torchvision RandomResizedCrop.get_params, drawn from a seeded private stream.

    Same sampling rule (area fraction, log-uniform aspect, 10 tries, centre fallback); the stream depends only on
    (seed, pair, step, role). Returns (top, left, h, w).
    """
    rng = random.Random(step_seed(pair_id, step, 'crop:' + role, seed))
    area = height * width
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        target_area = area * rng.uniform(scale[0], scale[1])
        aspect = math.exp(rng.uniform(*log_ratio))
        w = int(round(math.sqrt(target_area * aspect)))
        h = int(round(math.sqrt(target_area / aspect)))
        if 0 < w <= width and 0 < h <= height:
            return rng.randint(0, height - h), rng.randint(0, width - w), h, w
    in_ratio = width / height
    if in_ratio < min(ratio):
        w, h = width, int(round(width / min(ratio)))
    elif in_ratio > max(ratio):
        h, w = height, int(round(height * max(ratio)))
    else:
        w, h = width, height
    return (height - h) // 2, (width - w) // 2, h, w


# ----------------------------------------------------------------------------------------- tensor helpers

def unit(value, dim=-1):
    return F.normalize(value.float(), dim=dim, eps=1e-8)


def orthogonal_source(source, target, epsilon=1e-4):
    """Unit component of source orthogonal to target; zero when its norm is not above epsilon."""
    source, target = unit(source), unit(target)
    residual = source - (source * target).sum(-1, keepdim=True) * target
    norm = residual.norm(dim=-1, keepdim=True)
    return torch.where(norm > epsilon, residual / norm.clamp_min(epsilon), torch.zeros_like(residual))


def photo(image, scale, gains):
    """Per-channel gain and global brightness scale on a 0..255 image."""
    return (image * image.new_tensor(gains).reshape(1, 3, 1, 1) * scale).clamp(0, 255)


def crop(image, rect, size):
    """Resized crop of a [V, 3, H, W] image; rect = (top, left, h, w)."""
    from torchvision.transforms import functional as TF, InterpolationMode
    top, left, h, w = rect
    return TF.resized_crop(image, top, left, h, w, [size, size], InterpolationMode.BILINEAR, antialias=True)


def quantized_linf(source, delta):
    """Linf of the 8-bit image that save_image writes, relative to the source."""
    quant = (source + delta).add(.5).clamp(0, 255).floor()
    return float((quant - source).abs().max())


def save_image(value, path):
    """Write a [1, 3, H, W] tensor in 0..255 as an 8-bit PNG (round half up)."""
    from PIL import Image
    pixels = value.detach().add(.5).clamp(0, 255).byte()[0].permute(1, 2, 0).cpu().numpy()
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    Image.fromarray(pixels).save(path)
    return path


def rgb_sha256(image):
    """SHA-256 of the uint8 RGB bytes (H, W, 3) of a [3, H, W] / [1, 3, H, W] tensor holding 0..255 values, or of a
    PIL image (converted to RGB)."""
    if hasattr(image, 'getbands'):
        pixels = np.ascontiguousarray(np.asarray(image.convert('RGB'), dtype=np.uint8))
    else:
        if image.dim() == 4:
            image = image[0]
        pixels = image.detach().cpu().round().to(torch.uint8).permute(1, 2, 0).contiguous().numpy()
    return hashlib.sha256(pixels.tobytes()).hexdigest()


# ----------------------------------------------------------------------------------------- resources

GRAPH_SCHEMA = 'orert-graph-bank-v1'
CAPTION_SCHEMA = 'orert-caption-bank-v1'


def load_graphs(path):
    """graph_bank.json: {'schema', 'pairs': {'<id>': {'target_caption', 'entities', 'edges': [[i, j, relation], ...]}}}."""
    with open(path, 'r', encoding='utf-8') as stream:
        bank = json.load(stream)
    if bank.get('schema') != GRAPH_SCHEMA:
        raise ValueError(f'{path}: expected schema {GRAPH_SCHEMA}, found {bank.get("schema")!r}')
    return bank


def load_caption_bank(path):
    """caption_bank.json: {'schema', 'identity', 'pairs': {'<id>': {'source': {...}, 'target': {...}}}} with
    caption, caption_sha256 and rgb_sha256 (or null). The caption hashes are checked here."""
    with open(path, 'r', encoding='utf-8') as stream:
        bank = json.load(stream)
    if bank.get('schema') != CAPTION_SCHEMA:
        raise ValueError(f'{path}: expected schema {CAPTION_SCHEMA}, found {bank.get("schema")!r}')
    for pair_id, entry in bank['pairs'].items():
        for role in ('source', 'target'):
            item = entry[role]
            if hashlib.sha256(item['caption'].encode()).hexdigest() != item['caption_sha256']:
                raise ValueError(f'Caption hash mismatch in the bank: pair {pair_id}, {role}')
    return bank


def check_graph(graph, bank_entry, pair_id):
    """The graph must be written from the bank's target caption, and its edges must index its entities."""
    if graph['target_caption'] != bank_entry['target']['caption']:
        raise ValueError(f'Graph caption differs from the caption bank for pair {pair_id}')
    count = len(graph['entities'])
    for edge in graph['edges']:
        if not (0 <= edge[0] < count and 0 <= edge[1] < count and edge[0] != edge[1]):
            raise ValueError(f'Edge index out of range for pair {pair_id}: {edge}')


def load_api_keys(path='api_keys.yaml'):
    """Read api_keys.yaml (never printed or logged). Returns {} when the file is absent."""
    if not os.path.exists(path):
        return {}
    import yaml
    with open(path, 'r', encoding='utf-8') as stream:
        try:
            keys, broken = yaml.safe_load(stream), False
        except yaml.YAMLError:
            keys, broken = None, True
    if broken:
        # raised outside the except block, so no chained exception: the parser error quotes the offending line,
        # which may hold a key fragment
        raise ValueError('api_keys.yaml is not valid YAML') from None
    if keys is None:
        return {}
    if not isinstance(keys, dict):
        raise ValueError('api_keys.yaml must be a mapping')
    return keys


# ----------------------------------------------------------------------------------------- caption files

class CaptionFileError(ValueError):
    """A caption file (JSONL) has a malformed line, a duplicate image or a missing field. The message names file:line."""


def format_description(image, caption, **metadata):
    """One JSONL line (no trailing newline): {"image": <file name>, "caption": <string>, ...metadata}.

    A caption keeps its newlines exactly (as in Exp27): JSON escaping turns them into \\n, so one record is always one
    physical line. metadata (model id, revision, rgb_sha256, ...) is written after the two required fields."""
    return json.dumps({'image': image, 'caption': caption, **metadata}, ensure_ascii=False)


def read_records(file_path):
    """{image: record} from a JSONL caption file; a missing file gives an empty dict. Blank lines are ignored.

    Every other line must be a JSON object with a non-empty string "image" and a string "caption"; an invalid JSON
    line, another type, a missing or mistyped field or a repeated image raises CaptionFileError naming file and line."""
    records = {}
    if not os.path.exists(file_path):
        return records
    with open(file_path, 'r', encoding='utf-8') as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            where = f'{file_path}:{number}'
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise CaptionFileError(f'{where}: not valid JSON ({error.msg}); expected one JSON object per line '
                                       f'with "image" and "caption"') from None
            if not isinstance(record, dict):
                raise CaptionFileError(f'{where}: expected a JSON object, found {type(record).__name__}')
            for field in ('image', 'caption'):
                if not isinstance(record.get(field), str):
                    raise CaptionFileError(f'{where}: field "{field}" is missing or not a string')
            if not record['image']:
                raise CaptionFileError(f'{where}: field "image" is empty')
            if record['image'] in records:
                raise CaptionFileError(f'{where}: duplicate image {record["image"]!r}')
            records[record['image']] = record
    return records


def read_descriptions(file_path):
    """{image: caption} of a JSONL caption file (see read_records for the rules and errors)."""
    return {image: record['caption'] for image, record in read_records(file_path).items()}


def append_description(file_path, image, caption, **metadata):
    ensure_dir(os.path.dirname(os.path.abspath(file_path)))
    with open(file_path, 'a', encoding='utf-8') as stream:
        stream.write(format_description(image, caption, **metadata) + '\n')
        stream.flush()


# ----------------------------------------------------------------------------------------- checkpoint integrity

HASH_BLOCK = 1024 * 1024   # streaming block size of the content hash


class SnapshotMismatch(RuntimeError):
    """A file of a pinned snapshot is missing or differs from the sha256 recorded in the pins."""


def file_sha256(path, block=HASH_BLOCK):
    """sha256 of a file of any size, read in streaming blocks."""
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        while True:
            chunk = stream.read(block)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_snapshot(snapshot, files, realpath=os.path.realpath):
    """Compare the recorded sha256 of every pinned file with the HF snapshot on disk.

    Per file: (a) if the resolved blob file name equals the expected sha256 (symlinked LFS/Xet blob), it is accepted
    without reading the content; (b) otherwise (copied file, other blob naming) the content is hashed in streaming
    1 MiB blocks, whatever its size, and compared with the pin.
    """
    for name, expected in files.items():
        path = os.path.join(snapshot, name)
        if not os.path.exists(path):
            raise SnapshotMismatch(f'{name}: missing in the snapshot {snapshot}')
        if os.path.basename(realpath(path)) == expected:
            continue
        observed = file_sha256(path)
        if observed != expected:
            raise SnapshotMismatch(f'{name}: expected sha256 {expected}, actual {observed}')
    return True
