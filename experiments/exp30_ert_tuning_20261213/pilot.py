"""Exp30 dev-only spatial-view ERT pilot; model execution is restricted to MoLab.

Objective: screen paired crop translations and local/relation strengths using
surrogate fixed-panel distance and separate entity/relation recovery. No held-out
or victim outputs select settings. Every VLM's clean-target caption remains its
benchmark scoring reference; the independent LLaVA bank supplies attack text.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = tuple(range(20, 28))
ARM = 'E27C_10V_ERT'
CONFIGS = {
    'plain': dict(mode='plain', rho=.30, lambda_rel=.50),
    'paired0': dict(mode='paired0', rho=.30, lambda_rel=.50),
    'shift': dict(mode='shift', rho=.30, lambda_rel=.50),
    'shift_r15_l25': dict(mode='shift', rho=.15, lambda_rel=.25),
    'shift_r15_l75': dict(mode='shift', rho=.15, lambda_rel=.75),
    'shift_r45_l25': dict(mode='shift', rho=.45, lambda_rel=.25),
    'shift_r45_l75': dict(mode='shift', rho=.45, lambda_rel=.75),
}
OBJECTIVE = ('Dev-only FOA20-27 screening of paired crop translations and ERT strengths using surrogate '
             'fixed-panel D and separate entity/relation recovery. Surrogates optimize; held-out encoders '
             'and victims are excluded from tuning. Independent LLaVA attack bank; each evaluated VLM '
             'uses its own clean-target caption as benchmark reference. No caption or judge calls here.')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def spatial_views(original, mode, pair, step, radius=8):
    """Five deterministic anchors; symmetric offsets preserve size and center.

    Axis alternates across anchors and steps; pair parity avoids a fixed axis for
    a given anchor across all pairs. Available slack caps both signs equally.
    """
    if mode == 'plain':
        return list(original), [dict(anchor=i, dy=0, dx=0) for i in range(10)]
    if mode not in ('paired0', 'shift') or len(original) != 10:
        raise ValueError('Expected ten rectangles and a declared spatial mode')
    rects, offsets = [], []
    for index, (top, left, height, width) in enumerate(original[:5]):
        slack = (min(top, 224 - top - height), min(left, 224 - left - width))
        axis = (pair + step + index) % 2  # 0 vertical, 1 horizontal
        if slack[axis] <= 0 and slack[1-axis] > 0:
            axis = 1-axis
        amount = min(radius, max(0, slack[axis])) if mode == 'shift' else 0
        for sign in (-1, 1):
            dy, dx = (sign*amount, 0) if axis == 0 else (0, sign*amount)
            rects.append((top+dy, left+dx, height, width))
            offsets.append(dict(anchor=index, dy=dy, dx=dx, axis='y' if axis == 0 else 'x',
                                available_slack=slack[axis]))
    return rects, offsets


def load_attack(base):
    """Load an immutable Exp28 scientific base in an isolated subprocess."""
    base = Path(base).resolve()
    if any(name in sys.modules for name in ('transport', 'core', 'models', 'surrogates26')):
        raise RuntimeError('Use a fresh subprocess for each configuration')
    sys.path.insert(0, str(base))
    spec = importlib.util.spec_from_file_location('exp30_frozen_attack', base / 'attack.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def allow_screen_steps(module, source):
    """Only change main's literal step admission, with exact AST match checks."""
    tree = ast.parse(source)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    matches = [n for n in ast.walk(function) if isinstance(n, ast.Compare)
               and ast.unparse(n) == 'args.steps not in (3, 300)']
    if len(matches) != 1:
        raise ValueError('Frozen main step validation changed')
    matches[0].comparators[0] = ast.Tuple(elts=[ast.Constant(3), ast.Constant(50)], ctx=ast.Load())
    # No other base function is recompiled or changed.
    code = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(code, '<exp30-main-step-admission>', 'exec'), module.__dict__)


def configure(module, name, output, adapter_sha):
    config = CONFIGS[name]
    original_rects = module.adv_rects
    original_protocol = module.build_protocol
    original_panel = module.fixed_panel
    module.COHORT_PAIRS = PAIRS
    module.ARMS = (ARM,)
    module.ARM_SPECS = {ARM: module.ARM_SPECS[ARM]}
    module.SCHEMA = 'exp30-spatial-ert-screen-v1'
    module.SAVE_STEPS = ()
    module.SCALES = (1.,) * 10
    module.DIAG_EVERY = module.PANEL_EVERY = 50
    module.T.RHO_LOCAL = config['rho']
    module.T.LAMBDA_REL = config['lambda_rel']
    # REL_COST and measurement transport stay frozen at .5.
    if module.T.REL_COST != .5:
        raise ValueError('Unexpected base relation cost')
    module.adv_rects = lambda pair, step: spatial_views(original_rects(pair, step), config['mode'], pair, step)[0]

    def build_views(source, delta, pair, step):
        originals = original_rects(pair, step)
        rects, offsets = spatial_views(originals, config['mode'], pair, step)
        path = Path(output) / 'view_offsets' / f'{pair:04d}.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w' if step == 0 else 'a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(pair_id=pair, step=step+1, mode=config['mode'],
                                         rects=rects, offsets=offsets))+'\n')
        return module.torch.cat([module.crop(source+delta, rect) for rect in rects], 0)

    def fixed_panel(models, image, pair, context):
        values = original_panel(models, image, pair, context)
        rects = [module.ladder().crop_rectangle(pair, module.PANEL_SEED_BASE+k, 'adv', 224, 224)
                 for k in range(module.PANEL_CROPS)]
        views = [image]+[module.crop(image, rect) for rect in rects]
        with module.torch.no_grad():
            values['panel_D'] = sum(module.distance_to_fixed(models, view,
                                    [c['fixed'] for c in context['models']]) for view in views)/len(views)
        return values

    def protocol(args, input_sha):
        value = original_protocol(args, input_sha)
        value.update(research_objective=OBJECTIVE, exp30_config=name, exp30_parameters=config,
                     adapter_sha256=adapter_sha, cohort=list(PAIRS), screen_only=True,
                     spatial=dict(radius=8, anchors=5, axis_rule='(pair+zero_based_step+anchor)%2',
                                  fallback='other axis if chosen has no slack', symmetric_cap=True,
                                  no_photo=True, target_unchanged=True),
                     selection=dict(primary='paired difference in fixed_panel.panel_D (lower better)',
                                    secondary=['entity_cos', 'edge_cos'], heldout_used=False, victims_used=False))
        value['weights'] = 'Uniform surrogate weights; adversarial crops contain no photometric transform or gains'
        value['photo_gains'] = None
        return value

    # Extra diagnostics are read-only and use no random stream.
    module.build_views = build_views
    module.fixed_panel = fixed_panel
    module.build_protocol = protocol


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-code', type=Path, required=True)
    parser.add_argument('--config', choices=CONFIGS, required=True)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--pairs', nargs='+', type=int, default=list(PAIRS))
    parser.add_argument('--steps', choices=(3, 50), type=int, default=50)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--allow-downloads', action='store_true')
    args = parser.parse_args(argv)
    if not args.pairs or len(set(args.pairs)) != len(args.pairs) or not set(args.pairs) <= set(PAIRS):
        raise ValueError('Unique dev pairs 20..27 required')
    output = args.output_root / args.config / f'steps{args.steps}'
    module = load_attack(args.base_code)
    allow_screen_steps(module, (args.base_code/'attack.py').read_text(encoding='utf-8'))
    configure(module, args.config, output, sha(Path(__file__).read_bytes()))
    command = ['--input-dir', str(args.input_dir), '--output-dir', str(output), '--pairs',
               *map(str, args.pairs), '--arms', ARM, '--steps', str(args.steps), '--device', args.device]
    if args.allow_downloads:
        command.append('--allow-downloads')
    return module.main(command)


if __name__ == '__main__':
    raise SystemExit(main())
