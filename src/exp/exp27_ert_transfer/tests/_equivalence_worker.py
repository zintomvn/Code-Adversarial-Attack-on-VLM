"""Offline random-initialised CLIP parity worker; never loads pretrained checkpoints."""
import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import types
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['E27_NO_AUTORUN'] = '1'
parser = argparse.ArgumentParser()
parser.add_argument('--package', type=Path, required=True)
parser.add_argument('--arms', nargs='+', required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.package))
import torch
torch.set_num_threads(1)
import attack
from core import unit
from surrogates26 import Surrogate26
from transformers import CLIPConfig, CLIPModel


def model(seed):
    torch.manual_seed(seed)
    cfg = CLIPConfig(text_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                    num_attention_heads=2, vocab_size=99, max_position_embeddings=16),
                    vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                    num_attention_heads=2, image_size=224, patch_size=32), projection_dim=16)
    module = CLIPModel(cfg).eval().requires_grad_(False)
    def normalizer(x):
        mean = torch.tensor([.48, .46, .41]).reshape(1, 3, 1, 1)
        std = torch.tensor([.27, .26, .28]).reshape(1, 3, 1, 1)
        return (x.clamp(0, 255) / 255 - mean) / std
    return Surrogate26(types.SimpleNamespace(model=module, normalizer=normalizer, device='cpu', repo=f'fake/{seed}'))


models = [model(s) for s in range(3)]
rng = torch.Generator().manual_seed(1)
source = torch.randint(0, 256, (1, 3, 224, 224), generator=rng).float()
target = torch.randint(0, 256, (1, 3, 224, 224), generator=rng).float()
def rand(*shape):
    value = torch.randn(*shape, generator=rng)
    return value / value.norm(dim=-1, keepdim=True)
text = dict(target=[rand(16) for _ in models], source=[rand(16) for _ in models],
            entities=[rand(2, 16) for _ in models], background=[rand(16) for _ in models])
graph = dict(entities=['a dog', 'a toothbrush'], edges=[[1, 0, 'in the mouth of']])
context = attack.prepare_context(models, source, target, text, 20, graph)
results = {}
for arm in args.arms:
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        path = Path(tmp)
        run_args = argparse.Namespace(steps=3, fingerprint='offline-parity', diagnostics=True)
        receipt = attack.attack_pair(models, context, run_args, 20, path, arm)
        results[arm] = dict(adv_sha256=receipt['adv_sha256'],
                           rows=[json.loads(l) for l in (path / 'trajectory.jsonl').read_text().splitlines()])
print(json.dumps(results, allow_nan=False))
