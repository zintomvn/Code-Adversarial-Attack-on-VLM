"""Original FOA k-means/OT methods, with explicit minimizing attraction direction."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

_MODULE = None


def module():
    global _MODULE
    if _MODULE is None:
        spec = importlib.util.spec_from_file_location("osrt_fg_original_foa_base",
                    Path(__file__).parent / "vendor" / "foa_base.py")
        _MODULE = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_MODULE)
    return _MODULE


def clusters(patches, seed, role='target'):
    # kmeans_pytorch initializes through NumPy; isolate both RNGs from view draws.
    state = np.random.get_state()
    devices = [patches.device.index or 0] if patches.is_cuda else []
    try:
        np.random.seed(seed)
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if role not in ('target', 'adv'):
                raise ValueError('Unknown kmeans role')
            cls = (module().EnsembleFeatureLoss_OT_foa_attack if role == 'target'
                   else module().EnsembleFeatureExtractor_ot)
            return cls.get_cluster_center(SimpleNamespace(cluster_number=10), patches, patches.device)
    finally:
        np.random.set_state(state)


def loss(target_centers, adv_centers):
    cls = module().EnsembleFeatureLoss_OT_foa_attack
    instance = SimpleNamespace()
    instance.Sinkhorn = lambda *args: cls.Sinkhorn(instance, *args)
    similarity = cls.OT(instance, target_centers, adv_centers)
    if similarity is None or not torch.isfinite(similarity):
        raise FloatingPointError("Original FOA OT failed")
    return 1 - similarity
