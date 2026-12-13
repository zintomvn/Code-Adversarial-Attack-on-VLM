"""Compatibility copies of the PRAF baseline, generated from the upstream files with declarative rules.

Upstream files stay byte-identical in the bundle (copied verbatim). The compat copies are what baseline_launch.py puts first
on sys.path. Each rule replaces an exact literal with an expected occurrence count, so a changed upstream file fails loudly.
Every compat copy gets a unified diff against its upstream file (PATCHES/*.diff in the bundle) and both sha256 values.

Three kinds of change, none of which touches the attack maths:
  1. Revision pins: from_pretrained("<repo>") becomes from_pretrained("<repo>", revision="<commit>") for the repos listed in
     protocol.SURROGATE_PINS. Loading the same weights, pinned.
  2. config_schema: dataclass instance defaults become default_factory (Python 3.11+ refuses unhashable dataclass defaults).
     The values are identical.
  3. PRAF utils: wandb is imported only when present (wandb is never used on the attack path).
MPCAttack is not run in Exp28 and has no compat copy. CRLF upstream files are normalised to LF inside compat copies
(recorded in each diff record).
"""
import difflib
import hashlib
import re
from pathlib import Path

from protocol import SURROGATE_PINS, SURROGATE_ALIASES

REPO = Path(__file__).resolve().parents[3]
UPSTREAM_PRAF = REPO / 'src/PRAF-Attack'

PRAF_PIN_FILES = {
    'surrogates/FeatureExtractors/ClipB16.py': 'openai/clip-vit-base-patch16',
    'surrogates/FeatureExtractors/ClipB32.py': 'openai/clip-vit-base-patch32',
    'surrogates/FeatureExtractors/ClipLaion.py': 'laion/CLIP-ViT-g-14-laion2B-s12B-b42K',
    'surrogates/FeatureExtractors/InternVL3_1B.py': 'OpenGVLab/InternVL3-1B-hf',
    'surrogates/FeatureExtractors/DINOv2_Base.py': 'facebook/dinov2-base',
}
PRAF_CONFIG_RULES = [
    ('from dataclasses import dataclass\n', 'from dataclasses import dataclass, field\n', 1),
    ('    data: DataConfig = DataConfig()\n', '    data: DataConfig = field(default_factory=DataConfig)\n', 1),
    ('    optim: OptimConfig = OptimConfig()\n', '    optim: OptimConfig = field(default_factory=OptimConfig)\n', 1),
    ('    model: ModelConfig = ModelConfig()\n', '    model: ModelConfig = field(default_factory=ModelConfig)\n', 1),
    ('    wandb: WandbConfig = WandbConfig()\n', '    wandb: WandbConfig = field(default_factory=WandbConfig)\n', 1),
    ('    blackbox: BlackboxConfig = BlackboxConfig()\n',
     '    blackbox: BlackboxConfig = field(default_factory=BlackboxConfig)\n', 1),
    ('    data: DataConfig = DataConfig(batch_size=1)\n',
     '    data: DataConfig = field(default_factory=lambda: DataConfig(batch_size=1))\n', 1),
    ('    model: ModelConfig = ModelConfig(\n        use_source_crop=True, use_target_crop=True, backbone=["B16", "B32", "Laion"]\n    )\n',
     '    model: ModelConfig = field(default_factory=lambda: ModelConfig(\n'
     '        use_source_crop=True, use_target_crop=True, backbone=["B16", "B32", "Laion"]\n    ))\n', 1),
]
PRAF_UTILS_RULES = [
    ('import wandb\n',
     'try:  # compat: wandb is imported only where present; the attack path never calls setup_wandb\n'
     '    import wandb\n'
     'except ImportError:\n'
     '    wandb = None\n', 1),
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalise(data):
    """Upstream bytes to LF text (CRLF is the only change)."""
    return data.decode('utf-8').replace('\r\n', '\n')


def apply_literal_rules(text, rules, name):
    for old, new, expected in rules:
        found = text.count(old)
        if found != expected:
            raise ValueError(f'{name}: expected {expected} occurrence(s) of {old[:60]!r}, found {found}')
        text = text.replace(old, new)
    return text


def apply_pin(text, repo, revision, name):
    """from_pretrained("<repo>"...) or from_pretrained('<repo>'...) gains revision=<commit>. Returns (text, count)."""
    pattern = re.compile(r'from_pretrained\((["\'])' + re.escape(repo) + r'\1')
    count = len(pattern.findall(text))
    if count == 0:
        raise ValueError(f'{name}: no from_pretrained call for {repo}')
    text = pattern.sub(lambda m: f'from_pretrained({m.group(1)}{repo}{m.group(1)}, revision="{revision}"', text)
    return text, count


def pin_for(repo):
    if repo in SURROGATE_PINS:
        return SURROGATE_PINS[repo]
    canonical = SURROGATE_ALIASES.get(repo)
    if canonical and canonical in SURROGATE_PINS:
        return SURROGATE_PINS[canonical]
    raise KeyError(f'no pinned revision for {repo}')


def unified(name, upstream_text, compat_text):
    return ''.join(difflib.unified_diff(upstream_text.splitlines(keepends=True), compat_text.splitlines(keepends=True),
                                        fromfile=f'upstream/{name}', tofile=f'compat/{name}'))


def record(name, upstream_bytes, compat_bytes, upstream_text, compat_text, changes, upstream_rel):
    return dict(file=name, upstream=upstream_rel, upstream_sha256=sha(upstream_bytes), compat_sha256=sha(compat_bytes),
                diff=unified(name, upstream_text, compat_text), changes=changes)


def _pinned_surrogates(root, pins, records, upstream_root):
    """Copies the whole surrogates package from upstream, then pins the listed files (PRAF only in Exp28)."""
    for path in sorted((upstream_root / 'surrogates').rglob('*.py')):
        if '__pycache__' in path.parts:
            continue
        relative = path.relative_to(upstream_root).as_posix()
        upstream_bytes = path.read_bytes()
        upstream_text = normalise(upstream_bytes)
        text, changes = upstream_text, []
        if relative in pins:
            repo = pins[relative]
            text, count = apply_pin(text, repo, pin_for(repo), relative)
            changes.append(f'pinned {repo} at {pin_for(repo)} ({count} call(s))')
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        compat_bytes = text.encode('utf-8') if changes else upstream_bytes  # unchanged files stay verbatim
        target.write_bytes(compat_bytes)
        if changes:
            records.append(record(relative, upstream_bytes, compat_bytes, upstream_text, text, changes,
                                  f'{upstream_root.name}/{relative}'))
    return records


def build_praf_compat(root):
    root = Path(root)
    records = []
    root.mkdir(parents=True, exist_ok=True)
    config_bytes = (UPSTREAM_PRAF / 'config_schema.py').read_bytes()
    config_text = normalise(config_bytes)
    patched = apply_literal_rules(config_text, PRAF_CONFIG_RULES, 'PRAF config_schema')
    (root / 'config_schema.py').write_bytes(patched.encode('utf-8'))
    records.append(record('config_schema.py', config_bytes, patched.encode('utf-8'), config_text, patched,
                          ['dataclass instance defaults -> default_factory (same values)'],
                          'PRAF-Attack/config_schema.py'))
    utils_bytes = (UPSTREAM_PRAF / 'utils.py').read_bytes()
    utils_text = normalise(utils_bytes)
    patched_utils = apply_literal_rules(utils_text, PRAF_UTILS_RULES, 'PRAF utils')
    (root / 'utils.py').write_bytes(patched_utils.encode('utf-8'))
    records.append(record('utils.py', utils_bytes, patched_utils.encode('utf-8'), utils_text, patched_utils,
                          ['import wandb made optional (never used on the attack path)'], 'PRAF-Attack/utils.py'))
    _pinned_surrogates(root, PRAF_PIN_FILES, records, UPSTREAM_PRAF)
    return records


def check_wandb_unused_on_attack_path(praf_script_text, utils_text):
    """True when the PRAF attack script never calls setup_wandb and utils never touches wandb at import time."""
    called = re.search(r'\bsetup_wandb\s*\(', praf_script_text) is not None
    top_level = any(line.startswith('wandb.') for line in utils_text.splitlines())
    return (not called) and (not top_level)
