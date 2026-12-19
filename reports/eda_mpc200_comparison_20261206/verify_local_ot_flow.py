"""Run the adapter's actual extracted historical flow on CPU arithmetic features."""
import ast
import importlib.util
from pathlib import Path
import random
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / 'src/exp/mpc200_comparison/local_ot.py'
FROZEN = ROOT / 'src/baseline-OSRT/S2PA_OSRT10_attack_source'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run():
    adapter = load(ADAPTER, 'local_adapter')
    tree = ast.parse(ADAPTER.read_text(encoding='utf8'))
    names = next(ast.literal_eval(n.value) for n in ast.walk(tree)
                 if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'names' for t in n.targets))
    pa = dict(random=random, GAIN_LO=.5, GAIN_HI=1.5, PHOTO_PURPOSE='photo')
    adapter.functions(FROZEN / 'h57_pa_worker_v1.py', ['gain_schedule_step', 'gain_schedule',
        'photometric_copy', 'share_ground_truth', 'apply_logged_crop'], pa)
    namespace = dict(random=random, PA=SimpleNamespace(**pa), OSR_EPS=1e-4)
    adapter.functions(FROZEN / 'h57_osr_worker_v4.py', names, namespace)
    original = load(ROOT / 'src/exp/exp1_osrt_no_ot/vendor/ladder.py', 'ladder_fixture')
    components = original.arm_components('S2_fused_text')

    def unit(x):
        return x / x.norm().clamp_min(1e-8)

    class Crop:
        def __init__(self, *args):
            self.step, self.log = 0, []

        def __call__(self, image):
            self.log.append([self.step, 0, 0, *image.shape[-2:]])
            return image

    class Extractor:
        extractors = (0, 1, 2)

        def __call__(self, image):
            values = image.mean((-1, -2))[0]
            features = {i: unit(values.roll(i) + .001 * values.square()) for i in self.extractors}
            return features, features

    class Loss:
        def __init__(self):
            self.ground_truth, self.ground_truth_local, self.calls = [], [], 0

        def set_ground_truth(self, image):
            self.ground_truth[:] = list(Extractor()(image)[0].values())
            self.ground_truth_local[:] = self.ground_truth

        def __call__(self, features, patches):
            self.calls += 1
            return sum((features[i] * t).sum() for i, t in enumerate(self.ground_truth))

    ladder = SimpleNamespace(arm_components=original.arm_components, rng_seeds=original.rng_seeds,
        step_seed=original.step_seed, ALPHA=1, EPSILON=16, SeededCrop=Crop)
    source = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4) + 30
    target = source.flip(1) + 10
    losses = [Loss() for _ in range(5)]
    gains = namespace['gain_schedule_for'](ladder, 0, 0, 3, 5)
    crops = namespace['seeded_crops'](ladder, 0, components, 0)
    direction = [unit(torch.tensor([.3, .8, .2])) for _ in range(3)]
    seen = []
    output, _, _ = namespace['attack_photometric'](ladder, Extractor(), losses, None, [],
        source, target, *crops, 0, components, (.25, .5, 1., 2., 4.), gains, 3, .5,
        osr_beta=1., osr_source=direction, on_step=lambda *args, **kw: seen.append(args[0]))
    assert seen == [1, 2, 3]
    assert all(loss.calls == 6 for loss in losses), 'Full and cropped controller calls required'
    assert torch.isfinite(output).all()
    assert float((output.detach() * 255 - source).abs().max()) <= 3.001
    print('PASS: actual extracted LocalOT historical flow; 3 CPU arithmetic steps; 30 controller calls; finite and bounded')


if __name__ == '__main__':
    run()
