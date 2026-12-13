"""Exp19 CPU tests with fake encoders. No weights, no network, no CUDA, no real runs.

Run from the repository root:
    python -m unittest discover -s src/exp/exp19_step_momentum/tests -p "test_*.py" -v
"""
import argparse
import contextlib
import importlib.util
import io
import json
import math
import os
import random
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
ORIGINAL = PACKAGE.parent / 'exp15_18_support_optimization'
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

import attack  # noqa: E402
import analyze  # noqa: E402
import supervisor  # noqa: E402
import build_bundle  # noqa: E402
from core import unit  # noqa: E402


def sha(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


class FakeEncoder:
    """Deterministic differentiable map from pixels to unit vectors (CLIP-like interface)."""

    def __init__(self, seed, dim=16):
        generator = torch.Generator().manual_seed(seed)
        self.w_global = torch.randn(3 * 7 * 7, dim, generator=generator) * 0.1
        self.w_patch = torch.randn(3, dim, generator=generator) * 0.1
        self.device = torch.device('cpu')

    def image(self, pixels):
        pooled = F.adaptive_avg_pool2d(pixels / 255., (7, 7))
        global_feature = unit(pooled.reshape(1, -1) @ self.w_global)
        tokens = pooled.permute(0, 2, 3, 1).reshape(49, 3)
        patches = unit(tokens @ self.w_patch)
        return global_feature, patches


def make_case(seed=0):
    generator = torch.Generator().manual_seed(seed)
    source = torch.randint(0, 256, (1, 3, 224, 224), generator=generator).float()
    target = torch.randint(0, 256, (1, 3, 224, 224), generator=generator).float()
    models = [FakeEncoder(s) for s in (11, 22, 33)]
    text = [unit(torch.randn(1, 16, generator=generator)) for _ in models]
    with torch.no_grad():
        source_fused = [unit(.6 * m.image(source)[0] + .4 * t) for m, t in zip(models, text)]
    return models, source, target, text, source_fused


def load_original_attack():
    """Import the ORIGINAL exp15_18 attack.py under a unique name, isolating its flat imports."""
    names = ('core', 'models', 'support_ops', 'pixel_diagnostics', 'attack', 'historical_ladder')
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, str(ORIGINAL))
    try:
        spec = importlib.util.spec_from_file_location('exp15_original_attack', ORIGINAL / 'attack.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ORIGINAL))
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return module


class ParityTests(unittest.TestCase):
    def test_control_matches_original_e16_attack_pair(self):
        original = load_original_attack()
        original.ARM = 'E16_OSRT_feasible_pixels'
        models, source, target, text, source_fused = make_case(seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'e16').mkdir()
            (tmp / 'e19').mkdir()
            original_args = argparse.Namespace(steps=5, fingerprint='parity')
            e16 = original.attack_pair(models, source, target, text, source_fused, original_args, 0, tmp / 'e16')
            new_args = argparse.Namespace(steps=5, fingerprint='parity')
            e19 = attack.attack_pair(models, source, target, text, source_fused, new_args, 0, tmp / 'e19',
                                     attack.CONTROL)
            self.assertEqual(e16['adv_sha256'], e19['adv_sha256'])
            self.assertEqual(sha((tmp / 'e16' / 'adv.png').read_bytes()), sha((tmp / 'e19' / 'adv.png').read_bytes()))
            rows16 = [json.loads(x) for x in (tmp / 'e16' / 'trajectory.jsonl').read_text().splitlines()]
            rows19 = [json.loads(x) for x in (tmp / 'e19' / 'trajectory.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows16), 5)
            self.assertEqual(len(rows19), 5)
            for a, b in zip(rows16, rows19):
                self.assertEqual(a['raw_losses']['G'], b['raw_losses']['G'])
                self.assertEqual(a['raw_losses']['O'], b['raw_losses']['O'])
                self.assertEqual(a['fixed_distance_after'], b['fixed_distance_after'])
            self.assertEqual(e16['final_distance'], e19['final_distance'])

    def test_control_is_not_momentum_and_matches_sign_rule(self):
        models, source, target, text, source_fused = make_case(seed=6)
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(steps=2, fingerprint='x')
            result = attack.attack_pair(models, source, target, text, source_fused, args, 10, Path(tmp),
                                        attack.CONTROL)
            self.assertEqual(result['alpha'], 1.0)
            self.assertEqual(result['momentum'], 0.0)
            self.assertLessEqual(result['linf_pixel'], 16.0)


class UpdateTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(7)
        self.source = torch.full((1, 3, 4, 4), 128.)
        self.delta = torch.zeros_like(self.source)
        self.g1 = torch.randn(self.source.shape, generator=generator)
        self.g2 = torch.randn(self.source.shape, generator=generator)

    def test_mu_zero_is_sign_rule_with_e16_projection(self):
        after, direction, momentum = attack.e19_update(self.source, self.delta, self.g1, None, 1.0, 0.0)
        self.assertIsNone(momentum)
        expected = (self.delta - self.g1.sign()).clamp(-16, 16)
        self.assertTrue(torch.equal(after, expected))
        self.assertTrue(torch.equal(direction, self.g1.sign()))

    def test_momentum_formula(self):
        after1, d1, m1 = attack.e19_update(self.source, self.delta, self.g1, None, 1.0, 0.9)
        self.assertTrue(torch.allclose(m1, self.g1 / self.g1.abs().mean()))
        after2, d2, m2 = attack.e19_update(self.source, after1, self.g2, m1, 1.0, 0.9)
        expected_m2 = 0.9 * m1 + self.g2 / self.g2.abs().mean()
        self.assertTrue(torch.allclose(m2, expected_m2))
        self.assertTrue(torch.equal(d2, expected_m2.sign()))

    def test_uncovered_pixels_keep_momentum_and_keep_moving_with_mu(self):
        _, _, m1 = attack.e19_update(self.source, self.delta, self.g1, None, 1.0, 0.9)
        uncovered = torch.zeros_like(self.g2, dtype=torch.bool)
        uncovered[..., :2, :] = True
        g_partial = torch.where(uncovered, torch.zeros_like(self.g2), self.g2)
        after, direction, m2 = attack.e19_update(self.source, self.delta, g_partial, m1, 1.0, 0.9)
        self.assertTrue(torch.equal(direction[uncovered], m1[uncovered].sign()))
        self.assertTrue(bool((direction[uncovered] != 0).all()))
        self.assertTrue(bool(((after - self.delta)[uncovered] != 0).all()))

    def test_uncovered_pixels_stay_put_with_mu_zero(self):
        uncovered = torch.zeros_like(self.g2, dtype=torch.bool)
        uncovered[..., :2, :] = True
        g_partial = torch.where(uncovered, torch.zeros_like(self.g2), self.g2)
        after, direction, _ = attack.e19_update(self.source, self.delta, g_partial, None, 1.0, 0.0)
        self.assertTrue(bool((direction[uncovered] == 0).all()))
        self.assertTrue(bool((after[uncovered] == self.delta[uncovered]).all()))

    def test_alpha_two_bounded_step_and_projection_at_domain_edges(self):
        generator = torch.Generator().manual_seed(9)
        source = torch.randint(0, 256, (1, 3, 8, 8), generator=generator).float()
        source[..., 0, 0] = 0.
        source[..., 0, 1] = 255.
        raw = torch.rand(source.shape, generator=generator) * 32 - 16
        delta = torch.minimum(torch.maximum(raw.clamp(-16, 16), -source), 255 - source)  # feasible start
        gradient = torch.randn(source.shape, generator=generator)
        after, direction, _ = attack.e19_update(source, delta, gradient, None, 2.0, 0.0)
        self.assertLessEqual(float((after - delta).abs().max()), 2.0 + 1e-6)
        lower = torch.maximum(torch.full_like(source, -16), -source)
        upper = torch.minimum(torch.full_like(source, 16), 255 - source)
        self.assertTrue(bool((after >= lower).all()))
        self.assertTrue(bool((after <= upper).all()))
        # Edge pixels: source 0 cannot go below 0, source 255 cannot go above 255.
        zero_delta = torch.zeros_like(source)
        pushed_down, _, _ = attack.e19_update(source, zero_delta, torch.ones_like(source), None, 2.0, 0.0)
        self.assertEqual(float(pushed_down[..., 0, 0].max()), 0.0)
        pushed_up, _, _ = attack.e19_update(source, zero_delta, -torch.ones_like(source), None, 2.0, 0.0)
        self.assertEqual(float(pushed_up[..., 0, 1].min()), 0.0)
        self.assertEqual(float(pushed_up.max()), 2.0)
        self.assertEqual(float(pushed_down.min()), -2.0)

    def test_region_masks_cover_expected_pixels(self):
        masks = attack.region_masks()
        self.assertEqual(int(masks['center112'].sum()), 112 * 112)
        self.assertEqual(int(masks['corners16'].sum()), 4 * 16 * 16)
        self.assertTrue(bool((masks['border16'] & masks['center112']).sum() == 0))


class PanelIsolationTests(unittest.TestCase):
    def test_panel_and_sharpness_do_not_touch_global_rng(self):
        models, source, target, text, source_fused = make_case(seed=8)
        ladder = attack.historical()
        with torch.no_grad():
            fixed = [unit(.6 * m.image(target)[0] + .4 * t) for m, t in zip(models, text)]
        dirs = [attack.orthogonal_source(s, t, epsilon=1e-4) for s, t in zip(source_fused, fixed)]
        torch_state = torch.get_rng_state()
        py_state = random.getstate()
        values = attack.panel_values(models, source, 0, ladder, fixed, dirs)
        sharp = attack.sharpness(models, source, torch.zeros_like(source), 0, ladder, fixed, dirs)
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        self.assertEqual(py_state, random.getstate())
        self.assertTrue(math.isfinite(values['panel_total']))
        self.assertEqual(set(sharp), {'r1', 'r2', 'r4'})

    def test_trajectory_unchanged_when_panel_is_disabled(self):
        models, source, target, text, source_fused = make_case(seed=12)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'with').mkdir()
            (tmp / 'without').mkdir()
            args = argparse.Namespace(steps=4, fingerprint='p')
            with_panel = attack.attack_pair(models, source, target, text, source_fused, args, 0, tmp / 'with',
                                            attack.CONTROL)
            real_values, real_sharp = attack.panel_values, attack.sharpness
            dummy = dict(panel_G=None, panel_O=None, panel_total=None)
            try:
                attack.panel_values = lambda *a, **k: dummy
                attack.sharpness = lambda *a, **k: {'r1': None, 'r2': None, 'r4': None}
                without = attack.attack_pair(models, source, target, text, source_fused, args, 0, tmp / 'without',
                                             attack.CONTROL)
            finally:
                attack.panel_values, attack.sharpness = real_values, real_sharp
            self.assertEqual(with_panel['adv_sha256'], without['adv_sha256'])
            rows_a = [json.loads(x) for x in (tmp / 'with' / 'trajectory.jsonl').read_text().splitlines()]
            rows_b = [json.loads(x) for x in (tmp / 'without' / 'trajectory.jsonl').read_text().splitlines()]
            for a, b in zip(rows_a, rows_b):
                self.assertEqual(a['raw_losses'], b['raw_losses'])
                self.assertEqual(a['fixed_distance_after'], b['fixed_distance_after'])
            self.assertIsNotNone(rows_a[0]['panel_total'])
            self.assertIsNone(rows_a[1]['panel_total'])

    def test_momentum_arm_runs_and_logs_fields(self):
        models, source, target, text, source_fused = make_case(seed=13)
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(steps=3, fingerprint='m')
            result = attack.attack_pair(models, source, target, text, source_fused, args, 18, Path(tmp),
                                        'E19_a2_m09')
            self.assertEqual(result['alpha'], 2.0)
            self.assertEqual(result['momentum'], 0.9)
            rows = [json.loads(x) for x in (Path(tmp) / 'trajectory.jsonl').read_text().splitlines()]
            self.assertIsNone(rows[0]['cos_prev'])
            self.assertIsNotNone(rows[1]['cos_prev'])
            self.assertIsNotNone(rows[1]['sign_flip_fraction'])
            self.assertLessEqual(result['quantized_linf'], 16)


class ResumeAndInputTests(unittest.TestCase):
    def test_resume_skips_only_complete_matching_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / 'adv.png').write_bytes(b'png-bytes')
            receipt = dict(status='complete', fingerprint='f1', adv_sha256=sha(b'png-bytes'))
            (directory / 'receipt.json').write_text(json.dumps(receipt))
            self.assertTrue(attack.resume_complete(directory, 'f1'))
            (directory / 'adv.png').write_bytes(b'changed')
            self.assertFalse(attack.resume_complete(directory, 'f1'))
            with self.assertRaises(ValueError):
                attack.resume_complete(directory, 'other-fingerprint')
            (directory / 'receipt.json').write_text(json.dumps(dict(status='running', fingerprint='f1')))
            self.assertFalse(attack.resume_complete(directory, 'f1'))

    def test_load_inputs_checks_hashes(self):
        import numpy as np
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'images/source').mkdir(parents=True)
            (root / 'images/target').mkdir(parents=True)
            rgb = np.random.RandomState(0).randint(0, 256, (224, 224, 3)).astype('uint8')
            for role in ('source', 'target'):
                path = root / f'images/{role}/0000.png'
                Image.fromarray(rgb).save(path)
            png = (root / 'images/source/0000.png').read_bytes()
            entry = {}
            for role in ('source', 'target'):
                data = (root / f'images/{role}/0000.png').read_bytes()
                entry[role] = dict(png=f'images/{role}/0000.png', png_sha256=sha(data),
                                   rgb_sha256=sha(rgb.tobytes()), member=f'images/{role}/0000.png',
                                   caption='a cat', caption_sha256=sha(b'a cat'), bank_id='0000')
            doc = dict(schema='exp19-inputs-v1', input_zip_sha256='x', pairs={'0': entry}, reference={})
            (root / 'inputs.json').write_text(json.dumps(doc))
            rows, _ = attack.load_inputs(root, [0])
            self.assertEqual(tuple(rows[0]['images']['source'].shape), (1, 3, 224, 224))
            entry['source']['rgb_sha256'] = '0' * 64
            (root / 'inputs.json').write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                attack.load_inputs(root, [0])
            self.assertTrue(png)


def synthetic_rows(d_value, rms, path_value, steps=300, panel=None):
    rows = []
    for step in range(1, steps + 1):
        rows.append(dict(step=step, raw_losses=dict(G=-1.0, O=0.5), fixed_distance_after=d_value,
                         rms=rms, rms_corner16=rms, frac_ge15=0.1, cos_G_O=0.4,
                         sign_flip_fraction=0.3, path_efficiency_25=path_value if step % 25 == 0 else None,
                         updated_fraction=0.9,
                         panel_total=(panel if panel is not None else -1.0) if step % 10 == 0 else None))
    return rows


def write_run(run_root, arm, pair, rows, status='complete'):
    directory = run_root / arm / f'{pair:04d}'
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'trajectory.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    (directory / 'receipt.json').write_text(json.dumps(dict(status=status, sharpness=dict(r1=0.1, r2=0.2, r4=0.3))))


def metrics(d_value, rms, path_value):
    return dict(has_final=True, D=d_value, rms=rms, path_eff_late=path_value, steps_done=300)


class AnalysisTests(unittest.TestCase):
    def control(self, pairs, d=0.5, rms=10., path=0.2):
        return {p: metrics(d, rms, path) for p in pairs}

    def test_verdict_promote(self):
        pairs = [0, 10, 11, 12, 18]
        control = self.control(pairs)
        arm = {p: metrics(0.5, 11.0, 0.2) for p in pairs}  # rms +1.0 >= 0.8
        self.assertEqual(analyze.verdict(arm, control)['verdict'], 'PROMOTE')

    def test_verdict_promote_by_path_ratio(self):
        pairs = [0, 10, 11, 12, 18]
        control = self.control(pairs)
        arm = {p: metrics(0.5, 10.0, 0.26) for p in pairs}  # ratio 1.3
        self.assertEqual(analyze.verdict(arm, control)['verdict'], 'PROMOTE')

    def test_verdict_reject_on_mean_d(self):
        pairs = [0, 10, 11, 12, 18]
        control = self.control(pairs)
        arm = {p: metrics(0.52, 12.0, 0.3) for p in pairs}  # mean dD 0.02 > 0.015
        self.assertEqual(analyze.verdict(arm, control)['verdict'], 'REJECT')

    def test_verdict_reject_on_pair_count(self):
        pairs = [0, 10, 11, 12, 18]
        control = self.control(pairs)
        arm = {0: metrics(0.5 + 0.011, 12, 0.3), 10: metrics(0.5 + 0.011, 12, 0.3),
               11: metrics(0.5 + 0.011, 12, 0.3), 12: metrics(0.5 + 0.011, 12, 0.3),
               18: metrics(0.5 - 0.02, 12, 0.3)}  # mean dD 0.0048, four pairs > 0.01 -> REJECT by count
        result = analyze.verdict(arm, control)
        self.assertEqual(result['pairs_D_worse_over_0_01'], 4)
        self.assertLess(result['mean_D_diff'], 0.015)
        self.assertEqual(result['verdict'], 'REJECT')

    def test_verdict_unclear(self):
        pairs = [0, 10, 11, 12, 18]
        control = self.control(pairs)
        arm = {p: metrics(0.503, 10.1, 0.21) for p in pairs}  # dD 0.003, rms +0.1, ratio 1.05
        self.assertEqual(analyze.verdict(arm, control)['verdict'], 'UNCLEAR')

    def test_verdict_partial_is_provisional_and_missing_is_reported(self):
        pairs = [0, 10, 11, 12, 18]
        control = self.control(pairs)
        partial = {p: metrics(0.5, 11.0, 0.2) for p in (0, 10, 11)}
        result = analyze.verdict(partial, control)
        self.assertTrue(result['provisional'])
        self.assertEqual(result['n_pairs'], 3)
        self.assertEqual(analyze.verdict({}, control)['verdict'], 'MISSING')

    def test_run_analysis_on_partial_and_full_synthetic_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run'
            for pair in (0, 10):
                write_run(run, 'E19_a1_m0', pair, synthetic_rows(0.5, 10.0, 0.2))
                write_run(run, 'E19_a2_m0', pair, synthetic_rows(0.5, 11.0, 0.2))
            write_run(run, 'E19_a1_m09', 0, synthetic_rows(0.5, 10.0, 0.2, steps=120))
            summary, _ = analyze.run_analysis(run, None, pairs=(0, 10, 11))
            text = (run / 'SUMMARY.md').read_text(encoding='utf-8')
            self.assertTrue((run / 'summary.json').exists())
            self.assertIn('missing: E19_a1_m0 pair 0011', text)
            self.assertIn('unfinished: E19_a1_m09 pair 0000 at step 120', text)
            self.assertEqual(summary['verdicts']['E19_a2_m0']['n_pairs'], 2)
            self.assertTrue(summary['verdicts']['E19_a2_m0']['provisional'])
            self.assertEqual(summary['verdicts']['E19_a1_m09']['verdict'], 'MISSING')
            json.loads((run / 'summary.json').read_text())

    def test_parity_check_against_reference(self):
        control = {0: dict(step1_G=-1.0, step1_O=0.5, D=0.5, has_final=True)}
        reference = {0: {'1': dict(G=-1.0005, O=0.5, D=0.5), '300': dict(G=0, O=0, D=0.51)}}
        result = analyze.parity(control, reference)
        self.assertTrue(result['parity_ok'])
        reference[0]['1']['G'] = -1.01
        self.assertFalse(analyze.parity(control, reference)['parity_ok'])


class BuildAndRunnerTests(unittest.TestCase):
    def build_synthetic_runner(self, tmp):
        inputs = tmp / 'inputs'
        (inputs / 'images/source').mkdir(parents=True)
        (inputs / 'inputs.json').write_text(json.dumps(dict(schema='exp19-inputs-v1')))
        (inputs / 'images/source/0000.png').write_bytes(b'fake-png')
        zip_path = tmp / 'bundle.zip'
        zip_data, _ = build_bundle.build_zip(zip_path, inputs)
        runner = tmp / 'runner.py'
        build_bundle.build_runner(zip_data, '20261211T000000Z', runner)
        return runner, zip_data

    def exec_runner(self, runner, root):
        namespace = {'__name__': 'marimo_cell_test'}
        code = runner.read_text(encoding='utf-8')
        patcher = mock.patch.dict(os.environ, {'E19_NO_AUTORUN': '1', 'E19_MARIMO_ROOT': str(root)})
        patcher.start()
        self.addCleanup(patcher.stop)  # the runner reads these at call time, so keep them patched
        exec(compile(code, str(runner), 'exec'), namespace)
        return namespace

    def test_runner_compiles_and_bundle_sha_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            runner, zip_data = self.build_synthetic_runner(tmp)
            compile(runner.read_text(encoding='utf-8'), str(runner), 'exec')
            ns = self.exec_runner(runner, tmp / 'marimo')
            self.assertEqual(sha(ns['_e19_bundle_bytes']()), sha(zip_data))
            ns['_e19_SHA256'] = '0' * 64
            with self.assertRaises(ValueError):
                ns['_e19_bundle_bytes']()

    def test_runner_unpacks_and_preflight_reports_missing_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            runner, _ = self.build_synthetic_runner(tmp)
            root = tmp / 'marimo'
            ns = self.exec_runner(runner, root)
            exp_root = root / 'exp19_step_momentum_20261211'
            self.assertTrue(ns['_e19_unpack'](str(exp_root)))
            self.assertTrue((exp_root / 'code/attack.py').exists())
            ns['_e19_molab_guard'] = lambda: True  # the real guard needs linux + /marimo
            self.assertTrue((exp_root / 'inputs/inputs.json').exists())
            self.assertFalse(ns['_e19_unpack'](str(exp_root)))
            ns['_e19_REQUIRED'] = ('definitely_missing_e19_module',)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                ok = ns['_e19_preflight']()
            self.assertFalse(ok)
            self.assertIn('E19_MISSING_PACKAGES definitely_missing_e19_module', buffer.getvalue())

    def test_runner_does_not_relaunch_with_live_heartbeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            runner, _ = self.build_synthetic_runner(tmp)
            root = tmp / 'marimo'
            exp_root = root / 'exp19_step_momentum_20261211'
            exp_root.mkdir(parents=True)
            status = dict(state='running', phase='lanes', heartbeat_unix=time.time(),
                          heartbeat_utc='now', progress={'E19_a1_m0': {'0000': dict(steps=7, status='running')}})
            (exp_root / 'status.json').write_text(json.dumps(status))
            ns = self.exec_runner(runner, root)
            ns['_e19_molab_guard'] = lambda: True
            ns['_e19_unpack'] = mock.Mock(side_effect=AssertionError('a live run must not unpack'))
            buffer = io.StringIO()
            with mock.patch('subprocess.Popen') as popen, contextlib.redirect_stdout(buffer):
                result = ns['_e19_entry']()
            popen.assert_not_called()
            ns['_e19_unpack'].assert_not_called()
            self.assertFalse((exp_root / 'code').exists())
            self.assertEqual(result, 'live')
            self.assertIn('E19_LIVE_RUN', buffer.getvalue())
            self.assertIn('E19_a1_m0', buffer.getvalue())

    def test_runner_launches_detached_when_heartbeat_is_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            runner, _ = self.build_synthetic_runner(tmp)
            root = tmp / 'marimo'
            exp_root = root / 'exp19_step_momentum_20261211'
            exp_root.mkdir(parents=True)
            (exp_root / 'status.json').write_text(json.dumps(dict(state='running', heartbeat_unix=time.time() - 900)))
            ns = self.exec_runner(runner, root)
            ns['_e19_molab_guard'] = lambda: True
            ns['_e19_preflight'] = lambda: True
            buffer = io.StringIO()
            with mock.patch('subprocess.Popen') as popen, contextlib.redirect_stdout(buffer):
                popen.return_value.pid = 4242
                result = ns['_e19_entry']()
            self.assertEqual(result, 'launched')
            kwargs = popen.call_args.kwargs
            self.assertTrue(kwargs.get('start_new_session'))
            self.assertIn('E19_LAUNCHED', buffer.getvalue())

    def test_runner_refuses_outside_molab_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            runner, _ = self.build_synthetic_runner(tmp)
            ns = self.exec_runner(runner, tmp / 'marimo')
            buffer = io.StringIO()
            with mock.patch('subprocess.Popen') as popen, contextlib.redirect_stdout(buffer):
                result = ns['_e19_entry']()
            popen.assert_not_called()
            self.assertEqual(result, 'not_molab')
            self.assertIn('E19_NOT_MOLAB', buffer.getvalue())
            self.assertFalse((tmp / 'marimo').exists())

    def test_supervisor_guard_is_false_off_linux(self):
        # main() itself is never called in tests; the guard is the only piece that decides refusal.
        with mock.patch.object(supervisor.sys, 'platform', 'win32'):
            self.assertFalse(supervisor.molab_guard())

    def test_hf_cache_candidate_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            runner, _ = self.build_synthetic_runner(tmp)
            root = tmp / 'marimo'
            cache = root / '__marimo__/cache/abc/hf_cache/models--openai--clip-vit-base-patch16'
            cache.mkdir(parents=True)
            ns = self.exec_runner(runner, root)
            with mock.patch.dict(os.environ, {'HF_HUB_CACHE': ''}):
                self.assertEqual(ns['_e19_hf_cache'](), str(root / '__marimo__/cache/abc/hf_cache'))


class ProtocolTests(unittest.TestCase):
    def test_protocol_and_fingerprint_independent_of_lane_pairs_and_arms(self):
        def protocol_for(pairs, arms):
            args = argparse.Namespace(steps=300, pairs=pairs, arms=arms)
            proto = attack.build_protocol(args, 'a' * 64)
            return proto, sha(json.dumps(proto, sort_keys=True).encode())
        lane_a, fp_a = protocol_for([0, 11, 18], list(attack.ARMS))
        lane_b, fp_b = protocol_for([10, 12], ['E19_a1_m0', 'E19_a2_m09'])
        self.assertEqual(lane_a, lane_b)
        self.assertEqual(fp_a, fp_b)
        self.assertNotIn('pair_ids', lane_a)
        self.assertNotIn('arms', lane_a)
        smoke_args = argparse.Namespace(steps=3, pairs=[0], arms=list(attack.ARMS))
        smoke = attack.build_protocol(smoke_args, 'a' * 64)
        self.assertEqual(smoke['steps'], 3)
        self.assertNotEqual(sha(json.dumps(smoke, sort_keys=True).encode()), fp_a)


class SupervisorTests(unittest.TestCase):
    def test_progress_table_and_status_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'run'
            rows = synthetic_rows(0.5, 10.0, 0.2, steps=3)
            write_run(run, 'E19_a1_m0', 0, rows, status='running')
            table = supervisor.progress(run)
            self.assertEqual(table['E19_a1_m0']['0000']['steps'], 3)
            status = supervisor.Status(root / 'status.json')
            status.write(state='running')
            data = json.loads((root / 'status.json').read_text())
            self.assertEqual(data['state'], 'running')
            self.assertIn('heartbeat_unix', data)


def fake_row(step, d=0.5, linf=8.0):
    """One trajectory row with every field that analyze.py and the smoke gate read."""
    return dict(step=step, raw_losses=dict(G=-1.0, O=0.5), fixed_distance_after=d, linf=linf, rms=10.0,
                rms_corner16=10.0, frac_ge15=0.1, cos_G_O=0.4, sign_flip_fraction=0.3,
                path_efficiency_25=0.2 if step % 25 == 0 else None, updated_fraction=0.9,
                panel_total=-1.0 if step % 10 == 0 else None)


def write_arm_pair(run_root, arm, pair, steps, linf=8.0, status='complete'):
    directory = run_root / arm / f'{pair:04d}'
    directory.mkdir(parents=True, exist_ok=True)
    rows = [fake_row(s, linf=linf) for s in range(1, steps + 1)]
    (directory / 'trajectory.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    (directory / 'receipt.json').write_text(json.dumps(dict(status=status, sharpness=dict(r1=.1, r2=.2, r4=.3))),
                                            encoding='utf-8')


def option(args, name):
    return args[args.index(name) + 1]


def pairs_of(args):
    values = []
    for item in args[args.index('--pairs') + 1:]:
        if item.startswith('--'):
            break
        values.append(int(item))
    return values


class FakeProcess:
    def __init__(self, returncode, pid):
        self.returncode = returncode
        self.pid = pid

    def poll(self):
        return self.returncode

    def wait(self):
        return self.returncode


class FakeWorld:
    """Stands in for prefetch and for the attack processes. Writes the files attack.py would write."""

    def __init__(self, smoke_rc=0, lane_rc=None, fail_prefetch=False):
        self.smoke_rc = smoke_rc
        self.lane_rc = lane_rc or {'lane_a': 0, 'lane_b': 0}
        self.fail_prefetch = fail_prefetch
        self.commands = []
        self.prefetched = 0
        self.next_pid = 5000

    def prefetch(self, root):
        self.prefetched += 1
        if self.fail_prefetch:
            raise RuntimeError('fake prefetch failure')

    def spawn(self, command, log_path, root):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text('fake log\n', encoding='utf-8')
        args = list(command[1:])
        lane = option(args, '--lane')
        output = Path(option(args, '--output-dir'))
        pairs = pairs_of(args)
        self.commands.append(dict(lane=lane, pairs=pairs))
        self.next_pid += 1
        if lane == 'smoke':
            rc = self.smoke_rc
            if rc == 0:
                for arm in supervisor.ARMS:
                    write_arm_pair(output, arm, supervisor.SMOKE_PAIR, supervisor.SMOKE_STEPS)
        else:
            rc = self.lane_rc[lane]
            if rc == 0:
                for pair in pairs:
                    for arm in supervisor.ARMS:
                        write_arm_pair(output, arm, pair, supervisor.FINAL_STEPS)
        return FakeProcess(rc, self.next_pid)


class SupervisorFlowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'exp19_step_momentum_20261211'
        self.root.mkdir()
        self.world = FakeWorld()

    def supervise(self, world=None, lock_fn=None, prefetch_fn=None, spawn=None):
        world = world or self.world
        return supervisor.supervise(self.root, lock_fn or (lambda fd: None),
                                    prefetch_fn=prefetch_fn or world.prefetch, spawn=spawn or world.spawn)

    def status(self):
        return json.loads((self.root / 'status.json').read_text(encoding='utf-8'))

    def zip_status_and_names(self):
        with zipfile.ZipFile(self.root / 'exp19_results.zip') as archive:
            return json.loads(archive.read('status.json')), archive.namelist()

    def test_complete_flow_zips_the_final_status_and_records_lane_pids(self):
        code = self.supervise()
        self.assertEqual(code, 0)
        status = self.status()
        self.assertEqual(status['state'], 'complete')
        self.assertEqual(status['results_zip'], 'exp19_results.zip')
        self.assertEqual(status['pid'], os.getpid())
        self.assertEqual(set(status['lanes']), {'a', 'b'})
        self.assertTrue(all(isinstance(info['pid'], int) for info in status['lanes'].values()))
        embedded, names = self.zip_status_and_names()
        self.assertEqual(embedded['state'], 'complete')
        self.assertIn('run/SUMMARY.md', names)
        self.assertIn('run/E19_a1_m0/0000/trajectory.jsonl', names)
        self.assertIn('logs/lane_a.log', names)
        self.assertIn('status/lane_a.json', names)
        self.assertEqual([c['lane'] for c in self.world.commands], ['smoke', 'lane_a', 'lane_b'])

    def test_failed_smoke_still_yields_zip_with_the_error(self):
        world = FakeWorld(smoke_rc=1)
        code = self.supervise(world)
        self.assertEqual(code, 1)
        self.assertEqual(self.status()['state'], 'error')
        self.assertIn('smoke failed rc=1', self.status()['errors'][0])
        embedded, names = self.zip_status_and_names()
        self.assertEqual(embedded['state'], 'error')
        self.assertIn('smoke failed rc=1', embedded['errors'][0])
        self.assertIn('logs/smoke.log', names)
        self.assertEqual([c['lane'] for c in world.commands], ['smoke'])  # lanes never start after a failed smoke

    def test_run_root_exists_before_a_failure_and_zip_still_written(self):
        world = FakeWorld(fail_prefetch=True)
        code = self.supervise(world)
        self.assertEqual(code, 1)
        self.assertTrue((self.root / 'run').is_dir())
        embedded, names = self.zip_status_and_names()
        self.assertEqual(embedded['state'], 'error')
        self.assertIn('fake prefetch failure', embedded['errors'][0])
        self.assertIn('run/SUMMARY.md', names)

    def test_analysis_failure_is_independent_of_the_zip(self):
        with mock.patch.object(supervisor, 'run_analysis', side_effect=RuntimeError('analysis boom')):
            code = self.supervise()
        self.assertEqual(code, 1)
        embedded, names = self.zip_status_and_names()
        self.assertEqual(embedded['state'], 'error')
        self.assertIn('analysis boom', embedded['errors'][0])
        self.assertIn('logs/smoke.log', names)

    def test_zip_failure_leaves_error_status_and_no_zip(self):
        with mock.patch.object(supervisor, 'build_results_zip', side_effect=OSError('disk full')):
            code = self.supervise()
        self.assertEqual(code, 1)
        status = self.status()
        self.assertEqual(status['state'], 'error')
        self.assertIsNone(status['results_zip'])
        self.assertIn('disk full', status['errors'][0])
        self.assertFalse((self.root / 'exp19_results.zip').exists())

    def test_lane_failure_does_not_stop_the_other_lane(self):
        world = FakeWorld(lane_rc={'lane_a': 1, 'lane_b': 0})
        code = self.supervise(world)
        self.assertEqual(code, 1)
        self.assertEqual(sorted(c['lane'] for c in world.commands), ['lane_a', 'lane_b', 'smoke'])
        self.assertIn('lane_a rc=1', self.status()['errors'][0])
        _, names = self.zip_status_and_names()
        self.assertIn('run/E19_a1_m0/0010/trajectory.jsonl', names)

    def test_heartbeat_advances_while_prefetch_blocks(self):
        readings = []

        def slow_prefetch(root):
            first = json.loads((root / 'status.json').read_text(encoding='utf-8'))['heartbeat_unix']
            time.sleep(0.4)
            second = json.loads((root / 'status.json').read_text(encoding='utf-8'))['heartbeat_unix']
            readings.append((first, second))

        with mock.patch.object(supervisor, 'HEARTBEAT_SECONDS', 0.05):
            code = self.supervise(prefetch_fn=slow_prefetch)
        self.assertEqual(code, 0)
        first, second = readings[0]
        self.assertGreater(second, first + 0.2)

    def test_single_instance_lock_held_prints_and_writes_no_status(self):
        def busy(fd):
            raise BlockingIOError(11, 'busy')
        buffer = io.StringIO()

        def must_not_run(*args, **kwargs):
            raise AssertionError('a second supervisor must not run anything')

        with contextlib.redirect_stdout(buffer):
            code = supervisor.supervise(self.root, busy, prefetch_fn=must_not_run, spawn=must_not_run)
        self.assertEqual(code, 0)
        self.assertIn('E19_ALREADY_RUNNING', buffer.getvalue())
        self.assertFalse((self.root / 'status.json').exists())

    def test_take_lock_records_pid_and_reports_busy(self):
        path = self.root / 'supervisor.lock'
        handle = supervisor.take_lock(path, lambda fd: None)
        self.assertIsNotNone(handle)
        handle.close()
        self.assertEqual(path.read_text(encoding='utf-8').strip(), str(os.getpid()))

        def busy(fd):
            raise BlockingIOError(11, 'busy')
        self.assertIsNone(supervisor.take_lock(path, busy))


class HeartbeatAndStatusTests(unittest.TestCase):
    def test_heartbeat_stops_before_final_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'status.json'
            status = supervisor.Status(path)
            status.write()
            with mock.patch.object(supervisor, 'HEARTBEAT_SECONDS', 0.01):
                before = json.loads(path.read_text(encoding='utf-8'))['heartbeat_unix']
                heartbeat = supervisor.Heartbeat(status).start()
                time.sleep(0.15)
                heartbeat.stop()
                stopped_at = json.loads(path.read_text(encoding='utf-8'))['heartbeat_unix']
                time.sleep(0.1)
                after = json.loads(path.read_text(encoding='utf-8'))['heartbeat_unix']
            self.assertGreater(stopped_at, before)
            self.assertEqual(after, stopped_at)
            self.assertFalse(heartbeat._thread.is_alive())

    def test_concurrent_status_writes_produce_valid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'status.json'
            status = supervisor.Status(path)
            failures = []

            def worker(index):
                try:
                    for number in range(40):
                        status.write(phase=f'p{index}', pad='x' * 4000, number=number)
                except Exception as exc:  # collected and asserted below
                    failures.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(failures, [])
            data = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(len(data['pad']), 4000)

    def test_render_does_not_touch_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'status.json'
            status = supervisor.Status(path)
            status.write(state='running')
            text = status.render(state='complete')
            self.assertEqual(json.loads(text)['state'], 'complete')
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['state'], 'running')


class SmokeGateTests(unittest.TestCase):
    def test_smoke_gate_requires_exactly_three_rows_per_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            smoke = Path(tmp) / 'smoke'
            for arm in supervisor.ARMS:
                write_arm_pair(smoke, arm, 0, supervisor.SMOKE_STEPS)
            write_arm_pair(smoke, 'E19_a2_m0', 0, 1)  # an arm that stopped after one step
            report = supervisor.smoke_checks(smoke, Path(tmp) / 'inputs')
            self.assertFalse(report['arms']['E19_a2_m0']['ok'])
            self.assertTrue(report['arms']['E19_a1_m0']['ok'])

    def test_smoke_gate_rejects_linf_above_16(self):
        with tempfile.TemporaryDirectory() as tmp:
            smoke = Path(tmp) / 'smoke'
            for arm in supervisor.ARMS:
                write_arm_pair(smoke, arm, 0, supervisor.SMOKE_STEPS, linf=17.0)
            report = supervisor.smoke_checks(smoke, Path(tmp) / 'inputs')
            self.assertFalse(any(v['ok'] for v in report['arms'].values()))


class VerdictThresholdTests(unittest.TestCase):
    def control(self, pairs, d=0.5, rms=10., path=0.2):
        return {p: metrics(d, rms, path) for p in pairs}

    def test_exact_mean_dd_of_0_015_is_not_reject(self):
        pairs = [0, 10, 11, 12, 18]
        arm = {p: metrics(d, 12.0, 0.3) for p, d in zip(pairs, (0.525, 0.525, 0.525, 0.5, 0.5))}
        result = analyze.verdict(arm, self.control(pairs))
        self.assertAlmostEqual(result['mean_D_diff'], 0.015, places=12)
        self.assertEqual(result['pairs_D_worse_over_0_01'], 3)
        self.assertEqual(result['verdict'], 'UNCLEAR')  # reject needs strictly more than 0.015

    def test_exact_pair_diff_of_0_01_is_not_worse(self):
        pairs = [0, 10, 11, 12, 18]
        arm = {p: metrics(0.51, 10.0, 0.2) for p in pairs}
        result = analyze.verdict(arm, self.control(pairs))
        self.assertEqual(result['pairs_D_worse_over_0_01'], 0)
        self.assertEqual(result['verdict'], 'UNCLEAR')

    def test_exact_mean_dd_0_005_and_rms_0_8_promote(self):
        pairs = [0, 10, 11, 12, 18]
        arm = {p: metrics(0.505, 10.8, 0.2) for p in pairs}
        self.assertEqual(analyze.verdict(arm, self.control(pairs))['verdict'], 'PROMOTE')

    def test_exact_path_ratio_1_25_promotes(self):
        pairs = [0, 10, 11, 12, 18]
        arm = {p: metrics(0.505, 10.0, 0.25) for p in pairs}
        self.assertEqual(analyze.verdict(arm, self.control(pairs))['verdict'], 'PROMOTE')


def build_synthetic_runner(tmp):
    inputs = tmp / 'inputs'
    (inputs / 'images/source').mkdir(parents=True)
    (inputs / 'inputs.json').write_text(json.dumps(dict(schema='exp19-inputs-v1')))
    (inputs / 'images/source/0000.png').write_bytes(b'fake-png')
    zip_data, _ = build_bundle.build_zip(tmp / 'bundle.zip', inputs)
    runner = tmp / 'runner.py'
    build_bundle.build_runner(zip_data, '20261211T000000Z', runner)
    return runner, zip_data


def load_runner(test, tmp, root):
    runner, _ = build_synthetic_runner(tmp)
    patcher = mock.patch.dict(os.environ, {'E19_NO_AUTORUN': '1', 'E19_MARIMO_ROOT': str(root)})
    patcher.start()
    test.addCleanup(patcher.stop)
    namespace = {'__name__': 'marimo_cell_test'}
    exec(compile(runner.read_text(encoding='utf-8'), str(runner), 'exec'), namespace)
    return namespace


NAME = 'exp19_step_momentum_20261211'


class RunnerLiveCheckTests(unittest.TestCase):
    def test_stale_heartbeat_with_alive_pid_is_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = load_runner(self, Path(tmp), Path(tmp) / 'marimo')
            ns['_e19_read_cmdline'] = lambda pid: f'python /marimo/{NAME}/code/supervisor.py' if pid == 4242 else None
            status = dict(state='running', heartbeat_unix=time.time() - 900, pid=4242, lanes={})
            self.assertTrue(ns['_e19_is_live'](status))

    def test_pid_reuse_by_another_process_is_not_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = load_runner(self, Path(tmp), Path(tmp) / 'marimo')
            ns['_e19_read_cmdline'] = lambda pid: '/usr/bin/sleep 999'
            status = dict(state='running', heartbeat_unix=time.time() - 900, pid=4242, lanes={'a': dict(pid=4243)})
            self.assertFalse(ns['_e19_is_live'](status))

    def test_alive_lane_pid_keeps_an_error_state_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = load_runner(self, Path(tmp), Path(tmp) / 'marimo')
            ns['_e19_read_cmdline'] = lambda pid: f'python /marimo/{NAME}/code/attack.py' if pid == 7 else None
            status = dict(state='error', heartbeat_unix=0.0, pid=1, lanes={'a': dict(pid=7)})
            self.assertTrue(ns['_e19_is_live'](status))
            status['lanes'] = {'a': dict(pid=8)}
            self.assertFalse(ns['_e19_is_live'](status))

    def test_complete_is_never_live_and_fresh_heartbeat_is_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = load_runner(self, Path(tmp), Path(tmp) / 'marimo')
            ns['_e19_read_cmdline'] = lambda pid: f'/marimo/{NAME}/code/x.py'
            self.assertFalse(ns['_e19_is_live'](dict(state='complete', heartbeat_unix=time.time(), pid=3)))
            self.assertTrue(ns['_e19_is_live'](dict(state='running', heartbeat_unix=time.time(), pid=None)))
            self.assertFalse(ns['_e19_is_live'](None))

    def test_missing_proc_means_not_alive(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = load_runner(self, Path(tmp), Path(tmp) / 'marimo')
            self.assertFalse(ns['_e19_pid_alive'](None))
            if not os.path.isdir('/proc'):
                self.assertIsNone(ns['_e19_read_cmdline'](4242))
                self.assertFalse(ns['_e19_pid_alive'](4242))

    def test_live_and_complete_states_do_not_unpack(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'marimo'
            ns = load_runner(self, tmp, root)
            ns['_e19_molab_guard'] = lambda: True
            ns['_e19_unpack'] = mock.Mock(side_effect=AssertionError('must not unpack'))
            ns['_e19_preflight'] = mock.Mock(side_effect=AssertionError('must not preflight'))
            exp_root = root / NAME
            exp_root.mkdir(parents=True)
            (exp_root / 'status.json').write_text(json.dumps(dict(state='running', heartbeat_unix=time.time())))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns['_e19_entry'](), 'live')
            (exp_root / 'status.json').write_text(json.dumps(dict(state='complete', heartbeat_unix=0.0)))
            ns['_e19_show_results'] = mock.Mock(return_value='shown')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns['_e19_entry'](), 'shown')
            ns['_e19_unpack'].assert_not_called()
            ns['_e19_preflight'].assert_not_called()
            self.assertFalse((exp_root / 'code').exists())

    def test_order_is_preflight_then_unpack_then_launch_for_a_stale_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'marimo'
            ns = load_runner(self, tmp, root)
            ns['_e19_molab_guard'] = lambda: True
            exp_root = root / NAME
            exp_root.mkdir(parents=True)
            (exp_root / 'status.json').write_text(json.dumps(dict(state='running', heartbeat_unix=0.0)))
            order = []
            ns['_e19_preflight'] = lambda: order.append('preflight') or True
            ns['_e19_unpack'] = lambda path: order.append('unpack') or True
            ns['_e19_start_supervisor'] = lambda path, cache: order.append('launch') or (4242, 'log')
            ns['_e19_hf_cache'] = lambda: 'cache'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns['_e19_entry'](), 'launched')
            self.assertEqual(order, ['preflight', 'unpack', 'launch'])

    def test_outside_molab_nothing_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'marimo'
            ns = load_runner(self, tmp, root)
            with mock.patch('subprocess.Popen') as popen, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns['_e19_entry'](), 'not_molab')
            popen.assert_not_called()
            self.assertFalse(root.exists())

    def test_progress_table_starts_with_the_total_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = load_runner(self, Path(tmp), Path(tmp) / 'marimo')
            buffer = io.StringIO()
            status = dict(state='running', phase='lanes', heartbeat_utc='now',
                          progress={'E19_a1_m0': {'0000': dict(steps=300, status='complete')}})
            with contextlib.redirect_stdout(buffer):
                ns['_e19_progress_table'](status)
            self.assertEqual(buffer.getvalue().splitlines()[0], 'runs complete 1/20')


class RunnerUnpackAndResultsTests(unittest.TestCase):
    def test_stale_marker_is_removed_and_half_finished_unpack_is_redone(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ns = load_runner(self, tmp, tmp / 'marimo')
            exp_root = tmp / 'marimo' / NAME
            (exp_root / 'code').mkdir(parents=True)
            (exp_root / 'BUNDLE_SHA256').write_text('old-sha\n')
            self.assertTrue(ns['_e19_unpack'](str(exp_root)))
            self.assertEqual((exp_root / 'BUNDLE_SHA256').read_text(encoding='utf-8').strip(), ns['_e19_SHA256'])
            self.assertTrue((exp_root / 'code' / 'attack.py').exists())
            (exp_root / 'BUNDLE_SHA256').unlink()  # interrupted before the marker was written
            self.assertTrue(ns['_e19_unpack'](str(exp_root)))
            self.assertFalse(ns['_e19_unpack'](str(exp_root)))

    def test_bad_bundle_is_refused_before_the_marker_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ns = load_runner(self, tmp, tmp / 'marimo')
            exp_root = tmp / 'marimo' / NAME
            exp_root.mkdir(parents=True)
            (exp_root / 'BUNDLE_SHA256').write_text('old-sha\n')
            ns['_e19_SHA256'] = '0' * 64
            with self.assertRaises(ValueError):
                ns['_e19_unpack'](str(exp_root))
            self.assertEqual((exp_root / 'BUNDLE_SHA256').read_text(encoding='utf-8').strip(), 'old-sha')

    def test_download_is_returned_and_appended_to_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ns = load_runner(self, tmp, tmp / 'marimo')
            exp_root = tmp / 'marimo' / NAME
            exp_root.mkdir(parents=True)
            (exp_root / 'exp19_results.zip').write_bytes(b'zip-bytes')
            fake = types.ModuleType('marimo')
            fake.download = mock.Mock(return_value='ELEMENT')
            fake.output = types.SimpleNamespace(append=mock.Mock())
            with mock.patch.dict(sys.modules, {'marimo': fake}), mock.patch('subprocess.run'), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns['_e19_show_results'](str(exp_root)), 'ELEMENT')
            fake.output.append.assert_called_once_with('ELEMENT')

    def test_failed_output_append_still_returns_the_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ns = load_runner(self, tmp, tmp / 'marimo')
            exp_root = tmp / 'marimo' / NAME
            exp_root.mkdir(parents=True)
            (exp_root / 'exp19_results.zip').write_bytes(b'zip-bytes')
            fake = types.ModuleType('marimo')
            fake.download = mock.Mock(return_value='ELEMENT')
            fake.output = types.SimpleNamespace(append=mock.Mock(side_effect=RuntimeError('no output context')))
            with mock.patch.dict(sys.modules, {'marimo': fake}), mock.patch('subprocess.run'), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns['_e19_show_results'](str(exp_root)), 'ELEMENT')


class LineEndingTests(unittest.TestCase):
    def test_template_and_built_runner_use_lf_only(self):
        self.assertNotIn(b'\r', (PACKAGE / 'runner_template.py').read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            runner, _ = build_synthetic_runner(Path(tmp))
            self.assertNotIn(b'\r', runner.read_bytes())


if __name__ == '__main__':
    unittest.main()
