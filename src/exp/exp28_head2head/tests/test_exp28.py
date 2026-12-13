"""Exp28 CPU contract tests: fakes, tiny random tensors and synthetic PNGs only.

No model weights, no network, no pip, no API call, no judge. Run from the repository root:
  python -m unittest discover -s src/exp/exp28_head2head/tests -p "test_*.py"
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import types
import unittest
import zipfile
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
EXP27_DIR = REPO / 'src/exp/exp27_ert_transfer'
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import attack  # noqa: E402
import build_bundle  # noqa: E402
import captions  # noqa: E402
import compat_rules  # noqa: E402
import ert_launch  # noqa: E402
import heldout  # noqa: E402
import judge  # noqa: E402
import methods  # noqa: E402
import protocol  # noqa: E402
import receipts  # noqa: E402
import supervisor  # noqa: E402


def sha_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_shifted(source, destination, delta):
    """Adds delta to every channel of source (uint8 RGB) and writes destination. Keeps the linf exactly known."""
    array = np.asarray(Image.open(source).convert('RGB')).astype(np.int16)
    Image.fromarray(np.clip(array + delta, 0, 255).astype(np.uint8)).save(destination)


def make_pngs(folder, pairs, role):
    folder.mkdir(parents=True, exist_ok=True)
    for pair in pairs:
        Image.new('RGB', (224, 224), (60 + pair % 100, 120, 180)).save(folder / f'{pair:04d}.png')


# ------------------------------------------------------------------------------------------ copies and widening

class CopyTests(unittest.TestCase):
    def test_base_files_are_byte_identical_to_exp27(self):
        for name, original in build_bundle.COPIED.items():
            self.assertEqual((HERE / name).read_bytes(), original.read_bytes(), name)

    def test_attack_is_the_exp27_file(self):
        self.assertEqual(sha_of(HERE / 'attack.py'), sha_of(EXP27_DIR / 'attack.py'))

    def test_widening_changes_only_pair_range_and_logging_cadence(self):
        module = ert_launch.load_attack()
        self.assertEqual(module.SAVE_STEPS, (100, 200))
        ert_launch.widen(module)
        self.assertEqual(tuple(module.COHORT_PAIRS), tuple(range(0, 100)))
        self.assertEqual(module.DIAG_EVERY, 100)
        self.assertEqual(module.PANEL_EVERY, 100)
        self.assertEqual(module.N_VIEWS, 10)
        self.assertEqual(module.EPSILON, 16)


# ------------------------------------------------------------------------------------------ ERT per-step update

def _mentions(node, name):
    return any(isinstance(child, ast.Name) and child.id == name for child in ast.walk(node))


class ErtDiagnosticsGateTests(unittest.TestCase):
    UPDATE_NAMES = frozenset(('delta', 'total', 'direction', 'after', 'before', 'actual', 'value_g', 'value_o',
                              'distance', 'deltas', 'abs_steps', 'previous_direction', 'previous_total', 'x',
                              'views', 'encoded', 'features', 'loss_g', 'loss_o', 'local_total', 'base'))

    def test_diagnostic_blocks_never_assign_update_state_or_copy_delta(self):
        tree = ast.parse((HERE / 'attack.py').read_text(encoding='utf-8'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'attack_pair')
        gated = [n for n in ast.walk(function) if isinstance(n, ast.If) and _mentions(n.test, 'diagnostics')]
        self.assertTrue(gated, 'attack_pair has no diagnostics gate to check')
        for block in gated:
            for node in ast.walk(block):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    self.assertNotIn(node.id, self.UPDATE_NAMES, f'line {node.lineno} writes update state')
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, ('copy_', 'clamp_', 'add_'), f'line {node.lineno}')

    def test_update_statements_sit_outside_the_diagnostics_gate(self):
        tree = ast.parse((HERE / 'attack.py').read_text(encoding='utf-8'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'attack_pair')
        copies = [n for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                  and n.func.attr == 'copy_']
        gated_lines = set()
        for block in (n for n in ast.walk(function) if isinstance(n, ast.If) and _mentions(n.test, 'diagnostics')):
            gated_lines.update(range(block.lineno, block.end_lineno + 1))
        self.assertTrue(copies)
        for call in copies:
            self.assertNotIn(call.lineno, gated_lines)


class _Enc:
    def __init__(self, global_, full, patches):
        self.global_, self.full, self.patches = global_, full, patches


class FakeModel:
    """Tiny random encoder (pooled colour to tokens). Stands in for a surrogate; never loads weights."""

    def __init__(self, seed, dim=6, side=4):
        generator = torch.Generator().manual_seed(seed)
        self.w_patch = torch.randn(3, dim, generator=generator) * 0.5
        self.w_cls = torch.randn(3, dim, generator=generator) * 0.5
        self.side = side

    def encode(self, x):
        scaled = x / 255.0
        pooled = torch.nn.functional.adaptive_avg_pool2d(scaled, (self.side, self.side))
        patches = pooled.flatten(2).transpose(1, 2) @ self.w_patch
        cls = scaled.mean(dim=(2, 3)) @ self.w_cls
        full = torch.cat([cls[:, None, :], patches], dim=1)
        return _Enc(full[:, 0], full, patches)


def _unit(value):
    return torch.nn.functional.normalize(value, dim=-1, eps=1e-12)


def _context(models, source, target):
    dim = models[0].w_cls.shape[1]
    generator = torch.Generator().manual_seed(7)
    context = dict(pair=20, source=source, target=target, edges=[(0, 1)], models=[],
                   text_target=[_unit(torch.linspace(-1, 1, dim) + i) for i in range(len(models))])
    for model in models:
        enc_t, enc_s = model.encode(target), model.encode(source)
        node = SimpleNamespace(centre=_unit(torch.randn(dim, generator=generator)),
                               z=_unit(torch.randn(2, dim, generator=generator)), edges=[(0, 1)])
        context['models'].append(dict(fixed=_unit(enc_t.global_[0]), source_fused=_unit(enc_s.global_[0]),
                                      entity=node, kmeans=node, side=model.side))
    return context


def _fake_transport(kind, models, context, a_detached, pair, step, h_g, h_o):
    """Deterministic plans (rows sum to 1/P) standing in for the Sinkhorn solver, which is out of scope for this check."""
    plans, nodes = [], []
    for index, a in enumerate(a_detached):
        node = context['models'][index]['entity']
        logits = torch.einsum('vnd,kd->vnk', a.detach(), node.z)
        plans.append(torch.softmax(logits, dim=-1) / a.shape[1])
        nodes.append(node)
    return plans, nodes, {'entropy': 0.0}


def _run_ert(diagnostics, steps=3):
    models = [FakeModel(seed=1), FakeModel(seed=2)]
    source = torch.linspace(60, 200, 3 * 224 * 224).reshape(1, 3, 224, 224)
    target = torch.linspace(200, 60, 3 * 224 * 224).reshape(1, 3, 224, 224)
    context = _context(models, source, target)
    args = argparse.Namespace(steps=steps, diagnostics=diagnostics, fingerprint='exp28-test')
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        with mock.patch.object(attack, 'transport_for_arm', _fake_transport), \
                mock.patch.object(attack, 'er_values', lambda *a, **k: {}), \
                mock.patch.object(attack, 'fixed_panel', lambda *a, **k: {}):
            result = attack.attack_pair(models, context, args, 20, directory, 'E27C_10V_ERT')
        lines = (directory / 'trajectory.jsonl').read_text(encoding='utf-8').splitlines()
        return result, [json.loads(line) for line in lines]


class ErtFakeModelTests(unittest.TestCase):
    def test_diagnostics_on_and_off_give_the_same_erts_update(self):
        on_result, on_rows = _run_ert(True)
        off_result, off_rows = _run_ert(False)
        self.assertEqual(on_result['adv_sha256'], off_result['adv_sha256'])
        self.assertEqual(len(on_rows), 3)
        for left, right in zip(on_rows, off_rows):
            for key in ('G', 'O', 'L_E', 'L_R', 'L', 'D', 'linf', 'updated_fraction', 'sign_flip_fraction'):
                self.assertEqual(left.get(key), right.get(key), key)

    def test_erts_local_terms_are_present_and_diagnostics_only_log(self):
        _, on_rows = _run_ert(True)
        _, off_rows = _run_ert(False)
        self.assertIsNotNone(on_rows[0]['L_E'])
        self.assertIsNotNone(on_rows[0]['L_R'])
        self.assertIsNotNone(on_rows[0].get('views_diagnostic'))
        self.assertIsNone(off_rows[0].get('views_diagnostic'))


# ------------------------------------------------------------------------------------------ protocol

class ProtocolTests(unittest.TestCase):
    def test_lanes_cover_the_cohort_exactly_once(self):
        covered = sorted(p for lane in protocol.LANES.values() for p in lane)
        self.assertEqual(covered, list(range(100)))

    def test_lane_chunks_are_ordered_and_bounded(self):
        for lane in protocol.LANES:
            chunks = protocol.lane_chunks(lane)
            self.assertTrue(all(0 < len(chunk) <= protocol.CHUNK_PAIRS for chunk in chunks))
            self.assertEqual([p for chunk in chunks for p in chunk], list(protocol.LANES[lane]))

    def test_totals_match_the_spec(self):
        self.assertEqual(protocol.ATTACK_METHODS, ('ERT', 'PRAF'))
        self.assertEqual(protocol.BUNDLED_METHODS, ('MPC',))
        self.assertEqual(protocol.METHODS, ('ERT', 'MPC', 'PRAF'))
        self.assertEqual(protocol.RUN_TOTAL, 200)
        self.assertEqual(protocol.CAPTIONS_PER_MODEL, 400)
        self.assertEqual(protocol.JUDGE_TOTAL, 1200)
        self.assertEqual(protocol.CAPTION_MODELS, ('qwen3_vl', 'internvl', 'gemma4_e4b', 'gpt54'))
        self.assertEqual(len(protocol.SUBSET_60_99), 40)

    def test_epsilon_steps_and_smoke_gate(self):
        self.assertEqual(protocol.EPSILON, 16)
        self.assertEqual(protocol.FINAL_STEPS, 300)
        self.assertEqual((protocol.SMOKE_PAIR, protocol.SMOKE_STEPS), (20, 3))

    def test_no_mpc_attack_command_exists(self):
        self.assertFalse(hasattr(protocol, 'mpc_official_args'))
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            with self.assertRaises(ValueError):
                supervisor.command_for(root, 'MPC', staging=Path(tmp), raw=Path(tmp), inputs=Path(tmp), pairs=[0],
                                       steps=300, lane='a')

    def test_praf_arguments_match_the_spec(self):
        args = protocol.praf_official_args('/s', '/t', '/o', '/h')
        self.assertIn('optim.epsilon=16', args)
        self.assertIn('optim.steps=300', args)
        self.assertIn('data.cle_data_path=/s', args)
        self.assertEqual(protocol.PRAF_SCRIPT, '1_PRAF-Attack.py')

    def test_ert_command_flags(self):
        command = protocol.ert_command('python', '/in', '/out', [0, 3], 300, 'a', '/code')
        self.assertEqual(command[command.index('--arms') + 1], 'E27C_10V_ERT')
        self.assertEqual(command[command.index('--steps') + 1], '300')
        self.assertEqual(command[command.index('--pairs') + 1:command.index('--pairs') + 3], ['0', '3'])

    def test_frozen_surrogate_revisions(self):
        self.assertEqual(len(protocol.SURROGATE_PINS), 5)
        self.assertEqual(protocol.SURROGATE_PINS['openai/clip-vit-base-patch16'],
                         '57c216476eefef5ab752ec549e440a49ae4ae5f3')
        self.assertEqual(protocol.SURROGATE_PINS['facebook/dinov2-base'], 'f9e44c814b77203eaa57a6bdbbd535f21ede1415')
        for revision in protocol.SURROGATE_PINS.values():
            self.assertRegex(revision, r'^[0-9a-f]{40}$')

    def test_pair_check_refuses_out_of_cohort_and_duplicates(self):
        self.assertEqual(protocol.bundle_pairs_check([0, 99]), [0, 99])
        for bad in ([100], [1, 1], [-1]):
            with self.assertRaises(ValueError):
                protocol.bundle_pairs_check(bad)


class HeldoutRoleTests(unittest.TestCase):
    def test_held_out_encoders_are_never_surrogates(self):
        import models
        held = {m['repo'] for m in protocol.HELDOUT_MODELS}
        self.assertTrue(held.isdisjoint(set(protocol.SURROGATE_PINS)))
        self.assertTrue(held.isdisjoint(set(models.baseline().CLIP_SNAPSHOTS)))

    def test_all_three_encoders_form_the_main_held_out_metric(self):
        self.assertEqual(protocol.MAIN_HELDOUT, ('siglip2_b16', 'siglip_so400m', 'clip_l336'))
        self.assertEqual(protocol.REPORTED_HELDOUT, protocol.MAIN_HELDOUT)

    def test_revision_check_rejects_wrong_or_short_revisions(self):
        good = '75de2d55' + '0' * 32
        self.assertEqual(heldout.check_revision(good, '75de2d55'), good)
        with self.assertRaises(heldout.RevisionMismatch):
            heldout.check_revision('9' * 40, '75de2d55')
        with self.assertRaises(heldout.RevisionMismatch):
            heldout.check_revision('75de2d55', '75de2d55')


# ------------------------------------------------------------------------------------------ receipts and MPC import

class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='e28receipt')
        self.src = Path(self.tmp) / 'src.png'
        Image.new('RGB', (224, 224), (100, 100, 100)).save(self.src)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_linf_sixteen_passes_and_seventeen_fails(self):
        ok_png, bad_png = Path(self.tmp) / 'ok.png', Path(self.tmp) / 'bad.png'
        write_shifted(self.src, ok_png, 16)
        write_shifted(self.src, bad_png, 17)
        self.assertEqual(receipts.quantized_linf(self.src, ok_png), 16)
        self.assertTrue(receipts.check_pair(self.src, ok_png)['ok'])
        self.assertFalse(receipts.check_pair(self.src, bad_png)['ok'])

    def test_complete_receipt_over_epsilon_cannot_be_written(self):
        with self.assertRaises(ValueError):
            receipts.write_receipt(Path(self.tmp) / 'r', dict(status='complete', linf=17, epsilon=16))

    def test_complete_receipt_needs_the_current_adv_file(self):
        directory = Path(self.tmp) / 'r'
        directory.mkdir()
        adv = directory / 'adv.png'
        write_shifted(self.src, adv, 3)
        receipts.write_receipt(directory, dict(status='complete', linf=3, epsilon=16, adv_sha256=sha_of(adv)))
        self.assertTrue(receipts.is_complete(directory, self.src))
        write_shifted(self.src, adv, 5)            # the file changes after its receipt was written
        self.assertFalse(receipts.is_complete(directory, self.src))


class MpcBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='e28mpc')
        self.inputs = Path(self.tmp) / 'inputs'
        make_pngs(self.inputs / 'images' / 'source', protocol.PAIRS, 'source')
        self.bundle = self.inputs / 'mpc_adv'
        self.bundle.mkdir(parents=True)
        self.run = Path(self.tmp) / 'run'

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, deltas=None, sizes=None):
        rows = []
        for pid in protocol.PAIRS:
            source = self.inputs / 'images' / 'source' / f'{pid:04d}.png'
            target = self.bundle / f'{pid:04d}.png'
            if sizes and pid in sizes:
                Image.new('RGB', sizes[pid], (1, 2, 3)).save(target)
            else:
                write_shifted(source, target, (deltas or {}).get(pid, 2))
            rows.append(dict(pair_id=pid, position=pid, sha256=sha_of(target), size=[224, 224], mode='RGB'))
        return rows

    def _save_manifest(self, rows):
        (self.bundle / 'mpc_manifest.json').write_text(json.dumps(rows), encoding='utf-8')

    def test_accepts_verified_images_and_rejects_linf_seventeen(self):
        self._save_manifest(self._write(deltas={5: 17}))
        result = methods.import_mpc_bundle(self.run, self.inputs)
        self.assertEqual(len(result['complete']), 99)
        self.assertEqual(result['rejected'], [5])
        source = self.inputs / 'images' / 'source' / '0000.png'
        self.assertTrue(receipts.is_complete(self.run / 'MPC' / '0000', source))
        self.assertFalse(receipts.is_complete(self.run / 'MPC' / '0005', self.inputs / 'images' / 'source' / '0005.png'))

    def test_sha_mismatch_and_wrong_size_are_rejected(self):
        rows = self._write(sizes={3: (200, 200)})
        rows[7]['sha256'] = '0' * 64
        self._save_manifest(rows)
        result = methods.import_mpc_bundle(self.run, self.inputs)
        self.assertEqual(sorted(result['rejected']), [3, 7])

    def test_malformed_manifest_is_refused(self):
        self._save_manifest(self._write()[:-1])
        with self.assertRaises(ValueError):
            methods.import_mpc_bundle(self.run, self.inputs)


# ------------------------------------------------------------------------------------------ decision rules and analysis

def _judge_rows(run_root, scores):
    judge_dir = Path(run_root) / 'judge'
    judge_dir.mkdir(parents=True, exist_ok=True)
    by_model = {}
    for (model, pair, method), score in scores.items():
        by_model.setdefault(model, []).append(dict(identity=dict(model=model, pair_id=pair, method=method), score=score))
    for model, rows in by_model.items():
        (judge_dir / f'{model}.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')


def _scores(ert=0.9, mpc=0.5, praf=0.5, ert_60_99=None, models=None):
    table = {}
    for model in (models or protocol.CAPTION_MODELS):
        for pid in protocol.PAIRS:
            table[(model, pid, 'ERT')] = ert_60_99 if (ert_60_99 is not None and pid >= 60) else ert
            table[(model, pid, 'MPC')] = mpc
            table[(model, pid, 'PRAF')] = praf
    return table


class DecisionRuleTests(unittest.TestCase):
    def test_frozen_rule_boundaries(self):
        self.assertEqual(analyze.decide(dict(mean=0.0, low=-0.01, high=0.01, n=100)), 'REJECT')
        self.assertEqual(analyze.decide(dict(mean=0.02, low=0.005, high=0.03, n=100)), 'PASS')
        self.assertEqual(analyze.decide(dict(mean=0.0199999, low=0.005, high=0.03, n=100)), 'UNCLEAR')
        self.assertEqual(analyze.decide(dict(mean=0.03, low=0.0, high=0.05, n=100)), 'UNCLEAR')
        self.assertEqual(analyze.decide(dict(mean=0.02, low=1e-10, high=0.05, n=100)), 'UNCLEAR')
        self.assertEqual(analyze.decide(None), 'MISSING')

    def test_bootstrap_is_seeded_clustered_and_brackets_the_mean(self):
        values = {pid: float(pid % 7) / 10.0 for pid in range(100)}
        first, second = analyze.cluster_bootstrap(values), analyze.cluster_bootstrap(values)
        self.assertEqual(first, second)
        self.assertLessEqual(first['low'], first['mean'])
        self.assertLessEqual(first['mean'], first['high'])
        self.assertEqual(first['n'], 100)

    def test_h8_and_h9_pass_on_four_vlms_with_a_positive_60_99_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            _judge_rows(tmp, _scores(ert=0.9, mpc=0.5, praf=0.5))
            summary, _ = analyze.build(tmp)
        self.assertEqual(summary['verdicts']['H8']['verdict'], 'PASS')
        self.assertEqual(summary['verdicts']['H9']['verdict'], 'PASS')
        self.assertEqual(len(summary['secondary']['usable_models']), 4)
        self.assertFalse(summary['verdicts']['H8']['provisional'])

    def test_pass_is_withheld_when_pairs_60_99_are_not_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            _judge_rows(tmp, _scores(ert=0.9, mpc=0.5, praf=0.5, ert_60_99=0.4))
            summary, _ = analyze.build(tmp)
        block = summary['verdicts']['H8']
        self.assertEqual(block['verdict'], 'UNCLEAR')
        self.assertIsNotNone(block['guard_note'])
        self.assertLess(block['subset_60_99']['mean'], 0)

    def test_reject_when_ert_is_no_better_than_the_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            _judge_rows(tmp, _scores(ert=0.5, mpc=0.5, praf=0.5))
            summary, _ = analyze.build(tmp)
        self.assertEqual(summary['verdicts']['H8']['verdict'], 'REJECT')

    def test_three_vlms_only_is_provisional(self):
        with tempfile.TemporaryDirectory() as tmp:
            _judge_rows(tmp, _scores(ert=0.9, mpc=0.5, praf=0.5, models=('qwen3_vl', 'internvl', 'gemma4_e4b')))
            summary, _ = analyze.build(tmp)
        self.assertEqual(summary['secondary']['usable_models'], ['qwen3_vl', 'internvl', 'gemma4_e4b'])
        self.assertTrue(summary['verdicts']['H8']['provisional'])
        self.assertEqual(summary['verdicts']['H8']['verdict'], 'PASS')

    def test_gpt54_alone_and_subsets_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            _judge_rows(tmp, _scores(ert=0.9, mpc=0.5, praf=0.5))
            summary, _ = analyze.build(tmp)
        self.assertEqual(set(summary['secondary']['subsets']), {'0-19', '20-59', '60-99'})
        self.assertEqual(summary['secondary']['gpt54_alone']['MPC']['decision'], 'PASS')


class JudgeGateTests(unittest.TestCase):
    def _run(self, environ):
        calls = []

        def factory(key):
            calls.append(key)
            raise AssertionError('scorer must not be built without approval')

        with tempfile.TemporaryDirectory() as tmp:
            code = judge.main(['--captions-dir', tmp, '--output-dir', tmp], environ=environ, scorer_factory=factory)
        return code, calls

    def test_refuses_without_approval(self):
        code, calls = self._run({})
        self.assertEqual(code, 3)
        self.assertEqual(calls, [])

    def test_only_the_exact_value_one_approves(self):
        for value in ('true', 'yes', '0', ' 1'):
            code, calls = self._run({'E28_JUDGE_APPROVED': value})
            self.assertEqual(code, 3, value)
            self.assertEqual(calls, [])

    def test_approved_without_a_key_exits_four_and_builds_nothing(self):
        code, calls = self._run({'E28_JUDGE_APPROVED': '1'})
        self.assertEqual(code, 4)
        self.assertEqual(calls, [])

    def test_judge_covers_four_vlms(self):
        self.assertEqual(tuple(judge.MODELS), protocol.CAPTION_MODELS)


# ------------------------------------------------------------------------------------------ captions

class _FakeParam:
    def __init__(self, count, grad=False):
        self._count, self.requires_grad = count, grad

    def numel(self):
        return self._count


class _FakeGemma:
    def __init__(self, config_json, params):
        self.config = SimpleNamespace(model_type='gemma4', to_json_string=lambda: config_json)
        self._params = params

    def parameters(self):
        return iter(self._params)


class _FakeGpt:
    """Stands in for protocol.CaptionGenerator on the OpenAI path: the first call fails with a 404-style record."""

    def __init__(self, fail=True):
        self.fail = fail
        self.calls = 0
        self.official_endpoint = True
        self.last_error = (dict(error_type='NotFoundError', http_status=404, code='model_not_found',
                                type='invalid_request_error', param=None, request_id=None) if fail else {})

    def generate_batch(self, paths):
        self.calls += len(paths)
        if self.fail:
            return [dict(status='error', error=dict(error_type='NotFoundError', http_status=404))] * len(paths)
        return [dict(status='ok', caption=f'a picture number {self.calls}.') for _ in paths]


class CaptionGateTests(unittest.TestCase):
    def test_missing_packages_skip_the_model_with_exit_three(self):
        tmp = tempfile.mkdtemp(prefix='e28caption')
        try:
            with mock.patch.object(captions, 'require_molab', lambda: None), \
                    mock.patch.object(captions, 'missing_packages', lambda model='qwen3_vl': ['bitsandbytes']), \
                    mock.patch.object(captions, 'caption_model', side_effect=AssertionError('must not run')):
                code = captions.main(['--model', 'qwen3_vl', '--run-root', tmp, '--inputs-dir', tmp, '--output-dir', tmp])
            self.assertEqual(code, 3)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_pins_and_package_lists(self):
        self.assertTrue(captions.MODEL_SETTINGS['qwen3_vl']['revision'].startswith('0c351dd0'))
        self.assertTrue(captions.MODEL_SETTINGS['internvl']['revision'].startswith('259a3b64'))
        self.assertEqual(captions.MODEL_SETTINGS['gemma4_e4b']['revision'], '4ecc2ba63bcac23ba4a767fc87025b1450f84c9c')
        self.assertEqual(captions.MODEL_SETTINGS['gpt54']['model_id'], 'gpt-5.4')
        self.assertIn('bitsandbytes', captions.PACKAGES['qwen3_vl'])
        self.assertIn('sentencepiece', captions.PACKAGES['internvl'])
        self.assertNotIn('bitsandbytes', captions.PACKAGES['gemma4_e4b'])

    def test_gpt54_preflight_failure_stops_before_any_bulk_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_pngs(root / 'inputs' / 'images' / 'target', protocol.PAIRS, 'target')
            fake = _FakeGpt(fail=True)
            summary = captions.caption_model('gpt54', root / 'run', root / 'inputs', root / 'out',
                                             generator_factory=lambda model, allow: fake)
            preflight = json.loads((root / 'out' / captions.PREFLIGHT_NAME).read_text(encoding='utf-8'))
            self.assertEqual(summary['state'], 'preflight_failed')
            self.assertEqual(fake.calls, 1)
            self.assertEqual(preflight['state'], 'failed')
            self.assertEqual((preflight['http_status'], preflight['code']), (404, 'model_not_found'))
            self.assertEqual(preflight['bulk_calls_started'], 0)
            self.assertFalse((root / 'out' / 'gpt54.jsonl').exists())

    def test_gpt54_success_is_cached_and_never_paid_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_pngs(root / 'inputs' / 'images' / 'target', protocol.PAIRS, 'target')
            fake = _FakeGpt(fail=False)
            captions.caption_model('gpt54', root / 'run', root / 'inputs', root / 'out',
                                   generator_factory=lambda model, allow: fake)
            first_calls = fake.calls
            captions.caption_model('gpt54', root / 'run', root / 'inputs', root / 'out',
                                   generator_factory=lambda model, allow: fake)
            self.assertEqual(first_calls, 100)
            self.assertEqual(fake.calls, 100)

    def test_gemma_pins_refuse_a_changed_config_or_parameter_count(self):
        from gemma_captioner import GemmaRefused, check_model, CONFIG_SHA256, PARAMETERS
        self.assertTrue(CONFIG_SHA256.startswith('a8f48abc299a'))
        self.assertEqual(PARAMETERS, 7941100832)
        good_params = [_FakeParam(PARAMETERS)]
        with self.assertRaises(GemmaRefused):
            check_model(_FakeGemma('{"changed": true}', good_params))
        with self.assertRaises(GemmaRefused):
            check_model(_FakeGemma('{}', [_FakeParam(PARAMETERS - 1)]))
        with self.assertRaises(GemmaRefused):
            check_model(_FakeGemma('{}', [_FakeParam(PARAMETERS, grad=True)]))

    def test_gemma_pin_check_accepts_the_observed_config(self):
        from gemma_captioner import check_model
        import hashlib as _hashlib
        config_text = 'observed config'
        observed = _hashlib.sha256(config_text.encode()).hexdigest()
        import gemma_captioner as gc
        with mock.patch.object(gc, 'CONFIG_SHA256', observed):
            self.assertEqual(check_model(_FakeGemma(config_text, [_FakeParam(gc.PARAMETERS)])), observed)


# ------------------------------------------------------------------------------------------ compat tree (PRAF)

class CompatTreeTests(unittest.TestCase):
    def test_praf_compat_tree_uses_factories_and_no_mpc_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = compat_rules.build_praf_compat(Path(tmp))
            text = (Path(tmp) / 'config_schema.py').read_text(encoding='utf-8')
        self.assertIn('default_factory', text)
        self.assertTrue(records)
        self.assertFalse(any('MPCAttack' in r['upstream'] for r in records))

    def test_praf_wandb_premise_holds(self):
        self.assertTrue(compat_rules.check_wandb_unused_on_attack_path(
            (compat_rules.UPSTREAM_PRAF / '1_PRAF-Attack.py').read_text(encoding='utf-8'),
            (compat_rules.UPSTREAM_PRAF / 'utils.py').read_text(encoding='utf-8')))

    def test_pin_for_resolves_the_lower_case_laion_alias(self):
        self.assertEqual(compat_rules.pin_for('laion/CLIP-ViT-g-14-laion2B-s12B-b42K'),
                         '4b0305adc6802b2632e11cbe6606a9bdd43d35c9')


# ------------------------------------------------------------------------------------------ methods (PRAF and ERT)

class MethodsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='e28methods')
        self.inputs = Path(self.tmp) / 'inputs'
        make_pngs(self.inputs / 'images' / 'source', protocol.PAIRS, 'source')
        make_pngs(self.inputs / 'images' / 'target', protocol.PAIRS, 'target')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_staging_is_a_byte_copy_with_matching_names(self):
        staging = Path(self.tmp) / 'stage'
        rows = methods.stage_baseline_folder(self.inputs, staging, [20, 21])
        self.assertEqual(sorted(p.name for p in (staging / 'source').rglob('*.png')), ['0020.png', '0021.png'])
        self.assertEqual(rows[0]['source']['sha256'], sha_of(self.inputs / 'images' / 'source' / '0020.png'))
        self.assertEqual(sha_of(staging / 'target' / '1' / '0021.png'), sha_of(self.inputs / 'images' / 'target' / '0021.png'))

    def test_praf_loss_takes_the_last_logged_value(self):
        text = '[img=0][epoch=0] x loss=2.0\n[img=0][epoch=4] x loss=0.5\n'
        self.assertEqual(methods.loss_from_log('PRAF', text), dict(step=5, loss=0.5))
        self.assertIsNone(methods.loss_from_log('MPC', 'epoch:1 loss:0.5'))

    def test_smoke_check_praf_passes_with_finite_loss_and_small_linf(self):
        smoke = Path(self.tmp) / 'smoke'
        (smoke / 'PRAF' / '0020').mkdir(parents=True)
        write_shifted(self.inputs / 'images' / 'source' / '0020.png', smoke / 'PRAF' / '0020' / 'adv.png', 2)
        log = '\n'.join(f'[img=0][epoch={i}] x loss=1.0' for i in range(3))
        result = methods.smoke_check('PRAF', smoke, self.inputs, log)
        self.assertTrue(result['ok'], result)

    def test_smoke_check_rejects_a_nan_loss(self):
        smoke = Path(self.tmp) / 'smoke'
        (smoke / 'PRAF' / '0020').mkdir(parents=True)
        write_shifted(self.inputs / 'images' / 'source' / '0020.png', smoke / 'PRAF' / '0020' / 'adv.png', 2)
        log = '\n'.join(f'[img=0][epoch={i}] x loss=nan' for i in range(3))
        self.assertFalse(methods.smoke_check('PRAF', smoke, self.inputs, log)['ok'])

    def test_smoke_check_ert_needs_three_finite_rows(self):
        smoke = Path(self.tmp) / 'smoke'
        directory = smoke / 'E27C_10V_ERT' / '0020'
        directory.mkdir(parents=True)
        write_shifted(self.inputs / 'images' / 'source' / '0020.png', directory / 'adv.png', 2)
        (directory / 'trajectory.jsonl').write_text(''.join(
            json.dumps(dict(step=i, G=0.1, O=0.2, D=0.3, linf=2.0)) + '\n' for i in range(1, 4)), encoding='utf-8')
        self.assertTrue(methods.smoke_check('ERT', smoke, self.inputs)['ok'])

    def test_collect_baseline_completes_small_linf_and_rejects_large(self):
        raw = Path(self.tmp) / 'raw' / 'img' / 'nips17'
        raw.mkdir(parents=True)
        write_shifted(self.inputs / 'images' / 'source' / '0020.png', raw / '0020.png', 2)
        write_shifted(self.inputs / 'images' / 'source' / '0021.png', raw / '0021.png', 17)
        run = Path(self.tmp) / 'run'
        done = methods.collect_baseline('PRAF', Path(self.tmp) / 'raw', run, self.inputs, [20, 21], ['x'], 0)
        self.assertEqual(done, [20])
        self.assertTrue(receipts.is_complete(run / 'PRAF' / '0020', self.inputs / 'images' / 'source' / '0020.png'))
        self.assertFalse(receipts.is_complete(run / 'PRAF' / '0021', self.inputs / 'images' / 'source' / '0021.png'))


# ------------------------------------------------------------------------------------------ supervisor flow (fakes)

class FakeProcess:
    pid = 4242

    def __init__(self, returncode=0):
        self.returncode = returncode

    def poll(self):
        return self.returncode

    def wait(self):
        return self.returncode


def _flag(tokens, flag):
    return tokens[tokens.index(flag) + 1] if flag in tokens else None


def _script(command):
    return next((Path(token).name for token in command if str(token).endswith('.py')), '')


def _pairs(command):
    start = command.index('--pairs') + 1
    values = []
    for token in command[start:]:
        if token.startswith('--'):
            break
        values.append(int(token))
    return values


def _steps(command):
    value = _flag(command, '--steps')
    if value is None:
        for token in command:
            if str(token).startswith('optim.steps='):
                value = str(token).split('=', 1)[1]
    return None if value is None else int(value)


class FakeWorld:
    """Stands in for every child process. ERT writes attack-like outputs, PRAF writes an official-looking PNG and loss
    lines, held-out, captions and judge write nothing. broken: attacked methods whose official run writes no output."""

    def __init__(self, broken=()):
        self.commands = []
        self.extra = []
        self.broken = set(broken)

    def spawn(self, command, log_path, root):
        command = [str(token) for token in command]
        self.commands.append(command)
        script = _script(command)
        text = ''
        if script == 'ert_launch.py':
            text = self._ert(command)
        elif script == 'baseline_launch.py':
            text = self._praf(command)
        else:
            self.extra.append(script)
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(text, encoding='utf-8')
        return FakeProcess(0)

    def _ert(self, command):
        input_dir, output = Path(_flag(command, '--input-dir')), Path(_flag(command, '--output-dir'))
        steps = _steps(command)
        for pair in _pairs(command):
            directory = output / 'E27C_10V_ERT' / f'{pair:04d}'
            directory.mkdir(parents=True, exist_ok=True)
            write_shifted(input_dir / 'images' / 'source' / f'{pair:04d}.png', directory / 'adv.png', 2)
            (directory / 'receipt.json').write_text(json.dumps(dict(
                status='complete', pair_id=pair, steps=steps, adv_sha256=sha_of(directory / 'adv.png'))),
                encoding='utf-8')
            rows = steps if steps <= 3 else 1
            with (directory / 'trajectory.jsonl').open('w', encoding='utf-8') as stream:
                for step in range(1, rows + 1):
                    stream.write(json.dumps(dict(pair_id=pair, step=step, G=-0.5, O=0.25, D=0.1, linf=2.0)) + '\n')
        return 'ert ok\n'

    def _praf(self, command):
        official = command[command.index('--') + 1:]
        overrides = dict(token.split('=', 1) for token in official if '=' in token)
        source_root = Path(overrides['data.cle_data_path'])
        output = Path(overrides['data.output'])
        steps = int(overrides['optim.steps'])
        if 'praf' in self.broken:
            return ''
        target = output / 'img' / 'nips17'
        target.mkdir(parents=True, exist_ok=True)
        for png in sorted((source_root / 'nips17').glob('*.png')):
            shutil.copyfile(png, target / png.name)
        return '\n'.join(f'[img=0][epoch={i}] step loss={2.0 / (i + 1):.6f}' for i in range(steps)) + '\n'


def make_root(tmp):
    root = Path(tmp) / 'exp'
    code = root / 'code'
    (code / 'vendor').mkdir(parents=True)
    (root / 'BUNDLE_SHA256').write_text('f' * 64 + '\n', encoding='utf-8')
    for path in HERE.glob('*.py'):
        if path.name != 'build_bundle.py':
            shutil.copyfile(path, code / path.name)
    for path in (HERE / 'vendor').glob('*.py'):
        shutil.copyfile(path, code / 'vendor' / path.name)
    for role in ('source', 'target'):
        make_pngs(root / 'inputs' / 'images' / role, protocol.PAIRS, role)
    mpc = root / 'inputs' / 'mpc_adv'
    mpc.mkdir(parents=True)
    rows = []
    for pid in protocol.PAIRS:
        target = mpc / f'{pid:04d}.png'
        write_shifted(root / 'inputs' / 'images' / 'source' / f'{pid:04d}.png', target, 2)
        rows.append(dict(pair_id=pid, position=pid, sha256=sha_of(target), size=[224, 224], mode='RGB'))
    (mpc / 'mpc_manifest.json').write_text(json.dumps(rows), encoding='utf-8')
    return root


def _prefetch(root, note):
    note('fake', 'ok')


def _no_captions(root, model):
    return ['fake: captions not run in this test']


class SupervisorFlowTests(unittest.TestCase):
    def test_lane_plan_interleaves_the_two_attacked_methods_per_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            plan = supervisor.lane_plan(root, list(protocol.ATTACK_METHODS))
            first = list(plan['a'])[:2]
            self.assertEqual([(s['chunk'], s['method']) for s in first], [(0, 'ERT'), (0, 'PRAF')])
            self.assertEqual({s['method'] for s in plan['a']}, {'ERT', 'PRAF'})

    def test_full_flow_completes_200_attacks_and_imports_100_mpc_images_without_an_mpc_command(self):
        tmp = tempfile.mkdtemp(prefix='e28flow')
        self.addCleanup(shutil.rmtree, tmp, True)     # the checks below read the run folder, so it lives until the end
        root = make_root(tmp)
        world = FakeWorld()
        code = supervisor.run(root, prefetch_fn=_prefetch, spawn=world.spawn, missing_fn=_no_captions,
                              environ={}, poll_seconds=0)
        status = json.loads((root / 'status.json').read_text(encoding='utf-8'))
        self.assertEqual(status['mpc_bundle']['complete'], 100)
        self.assertEqual(status['mpc_bundle']['rejected'], [])
        attacks = [c for c in world.commands if _script(c) in ('ert_launch.py', 'baseline_launch.py')]
        self.assertFalse(any(c[c.index('--method') + 1] == 'mpc' for c in attacks if '--method' in c))
        self.assertFalse(any('MPCAttack' in ' '.join(c) for c in world.commands))
        chunks = sum(len(protocol.lane_chunks(lane)) for lane in protocol.LANES)
        self.assertEqual(len(attacks), len(protocol.ATTACK_METHODS) * (1 + chunks))   # one smoke + every chunk, per method
        self.assertEqual(status['incomplete_runs'], 0)
        _, protocol_mod, rc = supervisor._modules(root)
        for method in ('ERT', 'PRAF', 'MPC'):
            for pair in protocol_mod.PAIRS:
                directory = root / 'run' / protocol_mod.METHOD_DIRS[method] / f'{pair:04d}'
                self.assertTrue(rc.is_complete(directory, root / 'inputs' / 'images' / 'source' / f'{pair:04d}.png'),
                                (method, pair))
        self.assertTrue(status['summary_record']['within_limit'])
        self.assertEqual(status['captions']['states'], {m: 'skipped' for m in protocol.CAPTION_MODELS})
        self.assertEqual(status['judge']['state'], 'not_approved')
        self.assertIn(code, (0, 1))

    def test_resume_does_not_relaunch_finished_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            first = FakeWorld()
            supervisor.run(root, prefetch_fn=_prefetch, spawn=first.spawn, missing_fn=_no_captions, environ={},
                           poll_seconds=0)
            second = FakeWorld()
            supervisor.run(root, prefetch_fn=_prefetch, spawn=second.spawn, missing_fn=_no_captions, environ={},
                           poll_seconds=0)
            relaunched = [c for c in second.commands if _script(c) in ('ert_launch.py', 'baseline_launch.py')]
        # the smoke gate runs again (one 3-step run per attacked method); no finished pair is attacked again
        self.assertEqual(len(relaunched), len(protocol.ATTACK_METHODS))
        self.assertTrue(all(_steps(c) == protocol.SMOKE_STEPS for c in relaunched))

    def test_smoke_gate_excludes_a_failing_method_and_the_run_ends_in_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            world = FakeWorld(broken=('praf',))
            code = supervisor.run(root, prefetch_fn=_prefetch, spawn=world.spawn, missing_fn=_no_captions,
                                   environ={}, poll_seconds=0)
            status = json.loads((root / 'status.json').read_text(encoding='utf-8'))
            lane_praf = [c for c in world.commands if _script(c) == 'baseline_launch.py' and _steps(c) == 300]
        self.assertEqual(code, 1)
        self.assertEqual(status['state'], 'error')
        self.assertEqual(lane_praf, [])

    def test_second_instance_exits_without_spawning(self):
        def held_elsewhere(fd):
            raise OSError('locked by another supervisor')

        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            world = FakeWorld()
            code = supervisor.supervise(root, held_elsewhere, prefetch_fn=_prefetch, spawn=world.spawn,
                                        missing_fn=_no_captions, environ={})
        self.assertEqual(code, 0)
        self.assertEqual(world.commands, [])

    def test_command_lines_for_attacked_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            praf = supervisor.command_for(root, 'PRAF', staging=Path(tmp) / 's', raw=Path(tmp) / 'r',
                                          inputs=root / 'inputs', pairs=[20], steps=300, lane='a')
            ert = supervisor.command_for(root, 'ERT', staging=Path(tmp) / 's', raw=Path(tmp) / 'r',
                                         inputs=root / 'inputs', pairs=[20], steps=300, lane='a')
        self.assertIn('baseline_launch.py', ' '.join(praf))
        self.assertIn('optim.epsilon=16', praf)
        self.assertIn('optim.steps=300', praf)
        self.assertIn('ert_launch.py', ' '.join(ert))
        self.assertIn('E27C_10V_ERT', ert)

    def test_caption_stage_runs_the_four_vlms_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            world = FakeWorld()
            supervisor.run(root, prefetch_fn=_prefetch, spawn=world.spawn,
                           missing_fn=lambda root_, model: [], environ={}, poll_seconds=0)
            order = [c[c.index('--model') + 1] for c in world.commands if _script(c) == 'captions.py']
        self.assertEqual(order, list(protocol.CAPTION_MODELS))
        gemma = next(c for c in world.commands if _script(c) == 'captions.py' and '--model' in c
                     and c[c.index('--model') + 1] == 'gemma4_e4b')
        self.assertIn(str(supervisor.gemma_python(root)), gemma)


# ------------------------------------------------------------------------------------------ runner text and bundle

def _runner_constants():
    text = (HERE / 'runner_template.py').read_text(encoding='utf-8')
    tree = ast.parse(text)
    names = {'_e28_PAIRS', '_e28_PER_METHOD', '_e28_RUN_TOTAL', '_e28_CAPTION_TOTAL', '_e28_JUDGE_TOTAL', '_e28_LANES',
             '_e28_CAPTION_MODELS', '_e28_GEMMA_PINS', '_e28_BASE_INSTALLS', '_e28_ATTACK_METHODS', '_e28_METHODS',
             '_e28_REQUIRED', '_e28_GEMMA_IMPORTS'}
    namespace = {'len': len}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in names:
            exec(compile(ast.Module([node], []), 'runner_template', 'exec'), namespace)
    return namespace


class RunnerTextTests(unittest.TestCase):
    def setUp(self):
        self.text = (HERE / 'runner_template.py').read_text(encoding='utf-8')

    def test_template_is_lf_and_has_no_mpc_attack_or_old_package_left(self):
        self.assertNotIn('\r', self.text)
        self.assertNotIn('generate_adversarial_examples', self.text)
        self.assertNotIn('qwen_vl_utils', self.text)
        self.assertNotIn('"numba"', self.text)

    def test_constants_match_the_protocol(self):
        constants = _runner_constants()
        self.assertEqual(constants['_e28_PAIRS'], tuple(range(0, 100)))
        self.assertEqual(constants['_e28_RUN_TOTAL'], protocol.RUN_TOTAL)
        self.assertEqual(constants['_e28_CAPTION_TOTAL'], protocol.CAPTIONS_PER_MODEL)
        self.assertEqual(constants['_e28_JUDGE_TOTAL'], protocol.JUDGE_TOTAL)
        self.assertEqual(constants['_e28_LANES'], protocol.LANES)
        self.assertEqual(constants['_e28_CAPTION_MODELS'], protocol.CAPTION_MODELS)
        self.assertEqual(constants['_e28_ATTACK_METHODS'], protocol.ATTACK_METHODS)

    def test_only_the_approved_packages_are_installed(self):
        constants = _runner_constants()
        self.assertEqual(constants['_e28_GEMMA_PINS'], ('transformers==5.20.1', 'tokenizers==0.23.3', 'torch==2.11.0'))
        self.assertEqual(constants['_e28_BASE_INSTALLS'], ('bitsandbytes', 'accelerate', 'sentencepiece'))

    def test_live_run_is_attached_before_any_install_or_relaunch(self):
        # anchored on call sites (4-space indent, newline), so the def lines of the same helpers are not matched
        live = self.text.index('E28_LIVE_RUN')
        install = self.text.index('\n    install = _e28_install_approved(exp_root)\n')
        unpack = self.text.index('\n    _e28_unpack(exp_root)\n')
        start = self.text.index('\n    pid, log_path = _e28_start_supervisor(exp_root')
        self.assertLess(live, install)
        self.assertLess(install, unpack)
        self.assertLess(unpack, start)

    def _function(self, name):
        """One top-level function of the template, compiled alone (nothing else of the runner runs)."""
        tree = ast.parse(self.text)
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        namespace = {}
        exec(compile(ast.Module([node], []), 'runner_template', 'exec'), namespace)
        return namespace[name]

    def test_preflight_checks_openai_pil_and_the_attack_imports_before_any_install(self):
        import gemma_captioner
        constants = _runner_constants()
        for name in ('torch', 'transformers', 'hydra', 'omegaconf', 'yaml', 'openai', 'PIL', 'numpy', 'huggingface_hub'):
            self.assertIn(name, constants['_e28_REQUIRED'])
        self.assertEqual(constants['_e28_GEMMA_IMPORTS'], tuple(gemma_captioner.REQUIRED))

    def test_every_caption_import_is_checked_by_the_runner(self):
        constants = _runner_constants()
        checked = set(constants['_e28_REQUIRED']) | set(constants['_e28_BASE_INSTALLS'])
        for model, names in captions.PACKAGES.items():
            if model == 'gemma4_e4b':
                self.assertEqual(set(names), set(constants['_e28_GEMMA_IMPORTS']))
            else:
                self.assertLessEqual(set(names), checked, model)

    def test_order_is_preflight_then_install_then_after_install_check_then_unpack_then_launch(self):
        marks = ['\n    if not _e28_preflight():', '\n    install = _e28_install_approved(exp_root)\n',
                 '\n    if base and not base.get("ok"):', '\n    _e28_after_install_check(exp_root)\n',
                 '\n    _e28_unpack(exp_root)\n',
                 '\n    pid, log_path = _e28_start_supervisor(exp_root']
        positions = [self.text.index(mark) for mark in marks]
        self.assertEqual(positions, sorted(positions))

    def test_missing_helper_reports_only_names_that_are_not_importable(self):
        missing = self._function('_e28_missing')
        self.assertEqual(missing(['json', 'definitely_absent_e28_package']), ['definitely_absent_e28_package'])

    def test_no_tenacity_in_the_runner_or_the_gpt_path(self):
        self.assertNotIn('tenacity', self.text)
        self.assertNotIn('tenacity', captions.PACKAGES['gpt54'])

    def test_built_runner_is_complete_and_sorts_after_exp27(self):
        runners = sorted(p for p in build_bundle.OUT.glob('h57_ops_cur_zz*_exp28.py'))
        if not _built_with(build_bundle.OUT / 'BUILD_MANIFEST.json', build_bundle.BUNDLE_SCHEMA):
            self.skipTest('runner not rebuilt for this Exp28 cut yet')
        self.assertEqual(len(runners), 1, [p.name for p in runners])
        runner = runners[0]
        recorded = json.loads((build_bundle.OUT / 'BUILD_MANIFEST.json').read_text(encoding='utf-8'))['runner']
        self.assertEqual(runner.name, recorded)
        self.assertNotIn('__E28_', runner.read_text(encoding='utf-8'))
        self.assertGreater(runner.name, build_bundle.name_floor())
        self.assertNotIn('\r', runner.read_text(encoding='utf-8'))


def _built_with(path, schema):
    """True when the file exists and carries this build's schema name (stale outputs from an older cut do not count)."""
    try:
        return json.loads(Path(path).read_text(encoding='utf-8')).get('schema') == schema
    except (OSError, ValueError):
        return False


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.zip_path = build_bundle.OUT / 'exp28_bundle.zip'
        if not _built_with(build_bundle.OUT / 'BUILD_MANIFEST.json', build_bundle.BUNDLE_SCHEMA) or not self.zip_path.exists():
            self.skipTest('bundle not rebuilt for this Exp28 cut yet')

    def test_manifest_hashes_match_every_member(self):
        with zipfile.ZipFile(self.zip_path) as archive:
            manifest = json.loads(archive.read('code/BUNDLE_MANIFEST.json'))
            for name, info in manifest['files'].items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), info['sha256'], name)
            names = set(archive.namelist())
        for required in ('code/attack.py', 'code/ert_launch.py', 'code/baseline_launch.py', 'code/gemma_captioner.py',
                         'code/graphs.json', 'code/COPIES_SHA256.json', 'code/baselines/praf_compat/config_schema.py',
                         'inputs/inputs.json', 'inputs/mpc_adv/mpc_manifest.json'):
            self.assertIn(required, names)
        self.assertFalse(any(n.startswith('code/baselines/mpc') for n in names))
        self.assertEqual(sum(1 for n in names if n.startswith('inputs/images/') and n.endswith('.png')), 200)
        self.assertEqual(sum(1 for n in names if n.startswith('inputs/mpc_adv/') and n.endswith('.png')), 100)

    def test_bundled_attack_is_the_exp27_file(self):
        with zipfile.ZipFile(self.zip_path) as archive:
            self.assertEqual(hashlib.sha256(archive.read('code/attack.py')).hexdigest(), sha_of(EXP27_DIR / 'attack.py'))

    def test_saved_mpc_manifest_is_the_one_recorded_in_the_build(self):
        manifest_path = build_bundle.MPC_BUNDLE / 'mpc_manifest.json'
        build_path = build_bundle.OUT / 'BUILD_MANIFEST.json'
        if not build_path.exists():
            self.skipTest('build manifest not written yet')
        recorded = json.loads(build_path.read_text(encoding='utf-8'))['mpc_bundle']['manifest_sha256']
        self.assertEqual(recorded, sha_of(manifest_path))


class GraphTests(unittest.TestCase):
    def test_bank_validator_flags_bad_entries(self):
        bank = build_bundle.load_bank()
        caption = bank[(20, 'target')]['caption']
        bad = dict(pairs={'20': dict(target_caption=caption, entities=['zzqq unrelated'], edges=[])})
        errors = build_bundle.validate_graphs(bad, bank, (20,))
        self.assertTrue(any('not explicit' in e for e in errors))
        self.assertTrue(any('no edge' in e for e in errors))

    def test_frozen_graphs_match_the_bank_for_all_100_pairs(self):
        path = HERE / 'graphs.json'
        if not _built_with(path, build_bundle.GRAPHS_SCHEMA):
            self.skipTest('graphs.json not rebuilt for this Exp28 cut yet')
        graphs = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(sorted(int(k) for k in graphs['pairs']), list(range(100)))
        self.assertEqual(build_bundle.validate_graphs(graphs, build_bundle.load_bank(), protocol.PAIRS), [])


def _api_status_error(code):
    import httpx
    from openai import APIStatusError
    request = httpx.Request('POST', 'https://api.openai.com/v1/responses')
    return APIStatusError('synthetic', response=httpx.Response(code, request=request), body=None)


def _api_connection_error():
    import httpx
    from openai import APIConnectionError
    return APIConnectionError(request=httpx.Request('POST', 'https://api.openai.com/v1/responses'))


def _png(folder):
    path = Path(folder) / 'a.png'
    Image.new('RGB', (224, 224), (1, 2, 3)).save(path)
    return path


class OpenAIPathTests(unittest.TestCase):
    """The GPT-5.4 request and retry path of captions.py (no tenacity, no reasoning parameter). Fakes only: no API call."""

    def test_api_packages_drop_tenacity_and_the_reasoning_parameter_is_off(self):
        self.assertEqual(captions.API_PACKAGES, ('torch', 'openai'))
        self.assertIsNone(captions.REASONING_EFFORT)

    def test_retry_rule_matches_the_vendor_policy(self):
        self.assertTrue(captions.openai_retryable(_api_connection_error()))
        for code in (408, 409, 429, 500, 503):
            self.assertTrue(captions.openai_retryable(_api_status_error(code)), code)
        for code in (400, 401, 403, 404, 422):
            self.assertFalse(captions.openai_retryable(_api_status_error(code)), code)
        self.assertFalse(captions.openai_retryable(ValueError('not an API error')))

    def test_404_is_never_retried(self):
        from openai import APIStatusError
        calls, waits = [], []

        def call():
            calls.append(1)
            raise _api_status_error(404)

        with self.assertRaises(APIStatusError):
            captions.openai_call_with_retry(call, sleep=waits.append, uniform=lambda low, high: low)
        self.assertEqual(len(calls), 1)
        self.assertEqual(waits, [])

    def test_429_then_success_is_retried_once(self):
        outcomes = [_api_status_error(429), 'ok']
        waits = []

        def call():
            item = outcomes.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        self.assertEqual(captions.openai_call_with_retry(call, sleep=waits.append, uniform=lambda low, high: low), 'ok')
        self.assertEqual(waits, [1.0])

    def test_five_attempts_then_the_last_error_is_raised(self):
        from openai import APIStatusError
        calls, waits = [], []

        def call():
            calls.append(1)
            raise _api_status_error(500)

        with self.assertRaises(APIStatusError):
            captions.openai_call_with_retry(call, sleep=waits.append, uniform=lambda low, high: low)
        self.assertEqual(len(calls), 5)
        self.assertEqual(len(waits), 4)

    def test_request_has_no_reasoning_and_keeps_the_vendor_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _png(tmp)
            sent = []
            response = SimpleNamespace(status='completed', output_text='  A small picture.  ', id='resp_1',
                                       model='gpt-5.4', usage=None)

            def create(**kwargs):
                sent.append(kwargs)
                return response

            generator = SimpleNamespace(model_name='gpt-5.4', client=SimpleNamespace(
                responses=SimpleNamespace(create=create)))
            result = captions.make_openai_infer(generator, sleep=lambda seconds: None,
                                                uniform=lambda low, high: low)(path)
        self.assertEqual(len(sent), 1)
        request = sent[0]
        self.assertNotIn('reasoning', request)
        self.assertFalse(request['store'])
        self.assertEqual(request['max_output_tokens'], 2048)
        self.assertEqual(request['model'], 'gpt-5.4')
        image_part = request['input'][0]['content'][1]
        self.assertEqual(image_part['detail'], 'high')
        self.assertTrue(image_part['image_url'].startswith('data:image/png;base64,'))
        self.assertEqual(result, {'status': 'ok', 'caption': 'A small picture.',
                                  'response': {'response_id': 'resp_1', 'model': 'gpt-5.4', 'usage': None}})

    def test_incomplete_or_empty_responses_are_errors_and_are_not_retried(self):
        for response in (SimpleNamespace(status='incomplete', output_text='x'),
                         SimpleNamespace(status='completed', output_text='   ')):
            calls = []

            def create(response=response, **kwargs):
                calls.append(1)
                return response

            generator = SimpleNamespace(model_name='gpt-5.4', client=SimpleNamespace(
                responses=SimpleNamespace(create=create)))
            with tempfile.TemporaryDirectory() as tmp:
                infer = captions.make_openai_infer(generator, sleep=lambda seconds: None, uniform=lambda low, high: low)
                with self.assertRaises(ValueError):
                    infer(_png(tmp))
            self.assertEqual(len(calls), 1)


class GraphExceptionTests(unittest.TestCase):
    """The entity-explicitness exception is exact (two strings) and belongs to pair 11 only. Synthetic bank rows: no file."""

    @staticmethod
    def _bank(captions_by_pair):
        return {(pid, 'target'): dict(status='complete', caption=text, caption_sha256=hashlib.sha256(text.encode()).hexdigest())
                for pid, text in captions_by_pair.items()}

    @staticmethod
    def _graph(pid, caption, entities, edges):
        return {'pairs': {str(pid): dict(target_caption=caption, entities=entities, edges=edges)}}

    def test_exception_is_exact_and_names_only_pair_11(self):
        self.assertEqual(sorted(protocol.GRAPH_EXPLICITNESS_EXCEPTIONS), [11])
        self.assertEqual(sorted(protocol.GRAPH_EXPLICITNESS_EXCEPTIONS[11]), ['a railway track', 'mountains'])
        for reason in protocol.GRAPH_EXPLICITNESS_EXCEPTIONS[11].values():
            self.assertTrue(reason)

    def test_pair_11_passes_with_its_two_exact_entities(self):
        caption = 'A train is traveling down a track in a mountainous area.'
        graph = self._graph(11, caption, ['a train', 'a railway track', 'mountains'], [[0, 1, 'traveling down'], [1, 2, 'in']])
        self.assertEqual(build_bundle.validate_graphs(graph, self._bank({11: caption}), (11,)), [])

    def test_the_exception_does_not_cover_other_strings_of_pair_11(self):
        caption = 'A train is traveling down a track in a mountainous area.'
        for entity in ('a bridge', 'Mountains', 'railway track', 'a railway track '):
            graph = self._graph(11, caption, ['a train', entity], [[0, 1, 'x']])
            errors = build_bundle.validate_graphs(graph, self._bank({11: caption}), (11,))
            self.assertTrue(any('not explicit' in e for e in errors), entity)

    def test_the_exception_is_not_granted_to_other_pairs(self):
        caption = 'A train on a field.'
        for pid in (12, 20):
            graph = self._graph(pid, caption, ['a train', 'a railway track'], [[0, 1, 'x']])
            errors = build_bundle.validate_graphs(graph, self._bank({pid: caption}), (pid,))
            self.assertTrue(any("'a railway track'" in e for e in errors), pid)
            graph = self._graph(pid, caption, ['a train', 'mountains'], [[0, 1, 'x']])
            errors = build_bundle.validate_graphs(graph, self._bank({pid: caption}), (pid,))
            self.assertTrue(any("'mountains'" in e for e in errors), pid)

    def test_build_records_which_exceptions_the_graph_uses(self):
        graph = self._graph(11, 'unused', ['a train', 'a railway track', 'mountains'], [[0, 1, 'x'], [1, 2, 'y']])
        record = build_bundle.explicitness_record(graph)
        self.assertEqual(record['11']['used_by_graph'], ['a railway track', 'mountains'])
        self.assertEqual(sorted(record['11']['entities']), ['a railway track', 'mountains'])


# ------------------------------------------------------------------------------------------ attack root, cell, base env

def _runner_namespace():
    """The whole runner text executed with auto-run off: every _e28_ name is real, the tests replace only what they probe."""
    text = (HERE / 'runner_template.py').read_text(encoding='utf-8')
    namespace = {'__name__': 'runner_under_test'}
    with mock.patch.dict(os.environ, {'E28_NO_AUTORUN': '1'}):
        exec(compile(text, 'runner_template', 'exec'), namespace)
    return namespace


class AttackRunRootTests(unittest.TestCase):
    """The real attack.main protocol check, with the MoLab guard faked and load_surrogates stopping the run before any model."""

    class Stop(Exception):
        pass

    def _run_attack(self, tmp, run_dir):
        inputs = tmp / 'inputs'
        inputs.mkdir(parents=True, exist_ok=True)
        (inputs / 'inputs.json').write_text('{}\n', encoding='utf-8')
        real_is_dir = Path.is_dir

        def fake_is_dir(path, *args, **kwargs):
            return True if path.as_posix() == '/marimo' else real_is_dir(path, *args, **kwargs)

        def stop(*args, **kwargs):
            raise self.Stop()

        argv = ['--input-dir', str(inputs), '--output-dir', str(run_dir), '--pairs', '20', '--arms', 'E27C_10V_ERT',
                '--steps', '3', '--device', 'cpu', '--lane', 'a']
        with mock.patch.object(sys, 'platform', 'linux'), mock.patch.object(Path, 'is_dir', fake_is_dir), \
                mock.patch('torch.cuda.is_available', return_value=True), \
                mock.patch.object(attack, 'load_graphs', lambda: {'pairs': {}}), \
                mock.patch.object(attack, 'load_inputs',
                                  lambda input_dir, pairs: ([], dict(input_zip_sha256='0' * 64,
                                                                     caption_bank_sha256='1' * 64))), \
                mock.patch.object(attack, 'check_graphs', lambda *a, **k: None), \
                mock.patch.object(attack, 'load_surrogates', stop):
            return attack.main(argv)

    def test_supervisor_document_and_attack_protocol_share_the_run_root_without_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run_dir = tmp / 'run'
            with mock.patch.object(supervisor, '_code', lambda root: HERE):
                supervisor.write_protocol(tmp, dict(bundle_sha256='0' * 64))
            self.assertTrue((run_dir / 'exp28_protocol.json').exists())
            self.assertFalse((run_dir / 'protocol.json').exists())
            with self.assertRaises(self.Stop):
                self._run_attack(tmp, run_dir)   # the real protocol check ran and passed
            attack_doc = json.loads((run_dir / 'protocol.json').read_text(encoding='utf-8'))
            self.assertEqual(attack_doc['schema'], attack.SCHEMA)
            self.assertEqual(json.loads((run_dir / 'exp28_protocol.json').read_text(encoding='utf-8'))['schema'],
                             protocol.SCHEMA)

    def test_attack_refuses_a_foreign_document_at_the_run_root(self):
        # what the old supervisor name did: attack.py would refuse every ERT chunk
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run_dir = tmp / 'run'
            run_dir.mkdir()
            (run_dir / 'protocol.json').write_text(json.dumps({'schema': protocol.SCHEMA, 'pairs': [0]}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Output protocol differs'):
                self._run_attack(tmp, run_dir)

    def test_shared_run_root_names_are_disjoint_except_the_ert_arm_directory(self):
        attack_owned = {'protocol.json', 'clean', 'er', 'grounding'} | {f'attack_index_{lane}.json' for lane in 'abc'} \
            | set(attack.ARMS)
        supervisor_owned = {'exp28_protocol.json', 'smoke', '_staging', '_raw', 'heldout.json', 'captions', 'judge',
                            'figures', 'summary.json', 'SUMMARY.md', 'analysis'}
        self.assertEqual(attack_owned & supervisor_owned, set())
        self.assertIn(protocol.METHOD_DIRS['ERT'], attack.ARMS)   # the one shared directory, by design


class NotebookCellTests(unittest.TestCase):
    RUNNER = "def _helper():\n    return 'ok'\n\ndef _main():\n    return _helper()\n\nRESULT = _main()\n"

    def _cell(self, source):
        """The marimo cell body (def _(): ...) turned into a plain function named _cell."""
        tree = ast.parse(source)
        cell = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_')
        lines = []
        for statement in cell.body:
            lines.extend(ast.get_source_segment(source, statement).splitlines())
        return 'def _cell():\n' + ''.join('    ' + line + '\n' for line in lines)

    def _run(self, cell_source):
        with tempfile.TemporaryDirectory() as tmp:
            runner = Path(tmp) / 'h57_ops_cur_zz20261213T000000Z_test.py'
            runner.write_text(self.RUNNER, encoding='utf-8')
            namespace = {}
            exec(compile(cell_source, 'cell', 'exec'), namespace)
            with mock.patch('glob.glob', lambda pattern: [str(runner)]):
                namespace['_cell']()
        return namespace

    def test_built_cell_runs_a_runner_whose_functions_call_each_other(self):
        namespace = self._run(self._cell(build_bundle.NOTEBOOK_SOURCE))
        self.assertEqual(namespace['RESULT'], 'ok')

    def test_control_the_cell_without_globals_reproduces_the_nameerror(self):
        old = self._cell(build_bundle.NOTEBOOK_SOURCE).replace(', globals())', ')')
        with self.assertRaises(NameError):
            self._run(old)

    def test_runner_docstring_and_notebook_use_the_same_exec_form(self):
        text = (HERE / 'runner_template.py').read_text(encoding='utf-8')
        self.assertIn('exec(open(<this file>).read(), globals())', text)
        self.assertIn("exec(open(sorted(glob('/marimo/h57_ops_cur_*.py'))[-1]).read(), globals())",
                      build_bundle.NOTEBOOK_SOURCE)


class PrefetchTests(unittest.TestCase):
    def test_failing_fallback_download_is_recorded_and_does_not_abort(self):
        import models
        bad = next(iter(models.baseline().CLIP_SNAPSHOTS))

        def fake_snapshot(repo, revision=None, local_files_only=False, allow_patterns=None, ignore_patterns=None):
            if repo == bad:
                raise OSError('network down')
            if local_files_only:
                raise OSError('not cached')
            return '/cached'

        hub = types.ModuleType('huggingface_hub')
        hub.snapshot_download = fake_snapshot
        notes = {}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {'huggingface_hub': hub}), \
                mock.patch.object(supervisor, '_code', lambda root: HERE):
            supervisor.prefetch(Path(tmp), lambda repo, state: notes.__setitem__(repo, state))
        self.assertEqual(notes[bad], 'error: OSError')
        self.assertTrue(all(state == 'cached' for repo, state in notes.items() if repo != bad))


class TruncatedPngTests(unittest.TestCase):
    def test_truncated_and_missing_pngs_are_not_ok_and_never_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / 'source.png'
            Image.new('RGB', (224, 224), (10, 20, 30)).save(source)
            good = tmp / 'good.png'
            shutil.copyfile(source, good)
            truncated = tmp / 'truncated.png'
            truncated.write_bytes(source.read_bytes()[: len(source.read_bytes()) // 2])
            passed = receipts.check_pair(source, good)
            self.assertTrue(passed['ok'])
            self.assertEqual(passed['linf'], 0)
            self.assertIsNone(passed['error'])
            broken = receipts.check_pair(source, truncated)
            self.assertFalse(broken['ok'])
            self.assertIsNone(broken['linf'])
            self.assertIsNotNone(broken['error'])
            self.assertIn('PNG not readable', receipts.failure_reason(broken))
            missing = receipts.check_pair(source, tmp / 'missing.png')
            self.assertFalse(missing['ok'])
            self.assertIn('FileNotFoundError', missing['error'])

    def test_a_truncated_adv_is_never_trusted_for_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / 'source.png'
            Image.new('RGB', (224, 224), (10, 20, 30)).save(source)
            directory = tmp / 'method' / '0020'
            directory.mkdir(parents=True)
            data = source.read_bytes()
            (directory / 'adv.png').write_bytes(data[: len(data) // 2])
            receipts.write_receipt(directory, dict(status='complete', linf=0, epsilon=16,
                                                   adv_sha256=receipts.sha_file(directory / 'adv.png')))
            self.assertFalse(receipts.is_complete(directory, source))


class JudgeRetryTests(unittest.TestCase):
    MODEL = 'qwen3_vl'

    def _captions(self, root):
        rows = []
        for pair in (0, 1):
            rows.append(dict(pair_id=pair, method='clean_target', status='ok', caption=f'clean {pair}'))
            for method in protocol.METHODS:
                rows.append(dict(pair_id=pair, method=method, status='ok', caption=f'{method} caption {pair}'))
        root.mkdir(parents=True, exist_ok=True)
        (root / f'{self.MODEL}.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')

    class FlakyScorer:
        """'ERT caption 1' always fails; 'MPC caption 0' fails on its first call only; every other judgement is 0.5."""

        def __init__(self):
            self.calls = []
            self.count = {}

        def compute_similarity(self, reference, candidate):
            self.calls.append(candidate)
            self.count[candidate] = self.count.get(candidate, 0) + 1
            if candidate == 'ERT caption 1':
                raise RuntimeError('judge unavailable')
            if candidate == 'MPC caption 0' and self.count[candidate] == 1:
                raise RuntimeError('transient')
            return 0.5

    def test_failed_rows_are_recorded_retried_and_the_stage_goes_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._captions(tmp / 'captions')
            scorer = self.FlakyScorer()
            summary = judge.run_judge(tmp / 'captions', tmp / 'judge', scorer, 'f' * 64, attempts=3,
                                      sleep=lambda s: None, pairs=(0, 1))
            row = summary['models'][self.MODEL]
            self.assertEqual((row['new'], row['failed'], row['missing']), (5, 1, 1))
            self.assertEqual(scorer.count['MPC caption 0'], 2)          # one retry recovered it
            errors = [json.loads(line) for line in (tmp / 'judge' / judge.ERRORS_NAME).read_text().splitlines()]
            self.assertEqual([(e['method'], e['pair_id'], e['attempts']) for e in errors], [('ERT', 1, 3)])
            self.assertFalse(summary['complete'])
            self.assertEqual(summary['skipped'], [m for m in protocol.CAPTION_MODELS if m != self.MODEL])
            self.assertEqual(summary['missing'], 1 + 6 * len(summary['skipped']))
            self.assertTrue((tmp / 'judge' / judge.SUMMARY_NAME).exists())

    def test_a_rerun_fills_only_the_missing_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._captions(tmp / 'captions')
            judge.run_judge(tmp / 'captions', tmp / 'judge', self.FlakyScorer(), 'f' * 64, attempts=3,
                            sleep=lambda s: None, pairs=(0, 1))
            rerun = self.FlakyScorer()
            summary = judge.run_judge(tmp / 'captions', tmp / 'judge', rerun, 'f' * 64, attempts=3,
                                      sleep=lambda s: None, pairs=(0, 1))
            self.assertEqual(sorted(set(rerun.calls)), ['ERT caption 1'])   # scored rows were never sent again
            self.assertEqual(len(rerun.calls), 3)
            self.assertEqual(summary['models'][self.MODEL]['new'], 0)
            self.assertEqual(summary['models'][self.MODEL]['missing'], 1)

    def test_main_exits_five_when_the_stage_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._captions(tmp / 'captions')
            fake = SimpleNamespace(GPTScorer=lambda key, model=None: self.FlakyScorer())
            with mock.patch.object(captions, 'load_protocol', lambda path, trace_path=None: fake), \
                    mock.patch('time.sleep', lambda seconds: None):
                code = judge.main(['--captions-dir', str(tmp / 'captions'), '--output-dir', str(tmp / 'judge')],
                                  environ={'E28_JUDGE_APPROVED': '1', 'OPENAI_API_KEY': 'not-printed'})
            self.assertEqual(code, judge.INCOMPLETE_EXIT)


class LaneRetryTests(unittest.TestCase):
    def _fake_modules(self):
        methods_stub = SimpleNamespace(
            pending_pairs=lambda method, pairs, run_root, inputs: list(pairs),
            write_mapping=lambda staging, mapping: None,
            stage_baseline_folder=lambda inputs, staging, pairs: {},
            collect_baseline=lambda *args, **kwargs: [],
            finalize_ert=lambda run_root, inputs, pairs: ([], list(pairs)))
        return methods_stub, protocol, receipts

    def _spawn(self, returncodes):
        remaining = deque(returncodes)

        def spawn(command, log_path, root):
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text('attack output\n', encoding='utf-8')
            return FakeProcess(remaining.popleft())
        return spawn

    def _drive(self, returncodes):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(supervisor, '_modules', lambda root: self._fake_modules()), \
                mock.patch.object(supervisor, 'command_for', lambda *a, **k: ['python', 'x.py']):
            root = Path(tmp)
            spawn = self._spawn(returncodes)
            lane = dict(queue=deque([dict(method='PRAF', chunk=0, pairs=[20, 21])]), current=None, done_steps=[],
                        state='running')
            errors = []
            for _ in range(len(returncodes)):
                self.assertTrue(supervisor._start_next(root, 'a', lane, spawn))
                supervisor._finish_current(root, 'a', lane, errors)
            return lane, errors

    def test_a_failed_step_is_retried_once_then_recorded_as_an_error(self):
        lane, errors = self._drive([1, 1])
        self.assertEqual([s['attempt'] for s in lane['done_steps']], [1, 2])
        self.assertEqual(len(errors), 1)
        self.assertIn('attempt=2', errors[0])
        self.assertFalse(lane['queue'])

    def test_a_retry_that_succeeds_records_no_error(self):
        lane, errors = self._drive([1, 0])
        self.assertEqual([s['returncode'] for s in lane['done_steps']], [1, 0])
        self.assertEqual(errors, [])
        self.assertTrue(lane['done_steps'][0]['retry_queued'])
        self.assertFalse(lane['queue'])


class BaseEnvironmentTests(unittest.TestCase):
    BEFORE = {'torch': '2.5.1+cu121', 'torchvision': '0.20.1+cu121', 'transformers': '5.1.0', 'numpy': '2.1.2',
              'huggingface_hub': '0.30.0'}

    def _install(self, after, import_rc=0, pip_rc=0):
        namespace = _runner_namespace()
        commands = []
        pinned = namespace['_e28_BASE_PINNED']
        versions = deque([dict(self.BEFORE), dict(after)])

        def fake_versions(python, names):
            return dict(versions.popleft()) if tuple(names) == pinned else {name: None for name in names}

        def fake_logged(command, log_path):
            commands.append(list(command))
            if 'pip' in command:
                return pip_rc
            if command[-1].startswith('import torch'):
                return import_rc
            return 0

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {'E28_GEMMA_INSTALL_APPROVED': '1'}), \
                mock.patch.dict(namespace, {'_e28_venv_versions': fake_versions, '_e28_run_logged': fake_logged}), \
                mock.patch('importlib.util.find_spec', lambda name: None if name == 'bitsandbytes' else object()):
            receipt = namespace['_e28_install_approved'](tmp)
            constraints = Path(receipt['base_environment']['constraints']).read_text(encoding='utf-8')
        pip = [c for c in commands if 'pip' in c]
        return receipt['base_environment'], pip, constraints

    def test_base_install_is_constrained_and_passes_when_nothing_changed(self):
        base, pip, constraints = self._install(after=self.BEFORE)
        self.assertTrue(base['ok'])
        self.assertEqual(base['changed'], {})
        self.assertEqual(len(pip), 1)
        self.assertEqual(pip[0][pip[0].index('-c') + 1], base['constraints'])
        self.assertIn('torch==2.5.1+cu121\n', constraints)
        self.assertIn('huggingface_hub==0.30.0\n', constraints)
        self.assertNotIn('bitsandbytes', constraints)

    def test_a_changed_torch_stops_the_base_environment(self):
        after = dict(self.BEFORE, torch='2.6.0+cu124')
        base, _, _ = self._install(after=after)
        self.assertFalse(base['ok'])
        self.assertEqual(base['changed'], {'torch': ['2.5.1+cu121', '2.6.0+cu124']})

    def test_a_broken_import_stops_the_base_environment(self):
        base, _, _ = self._install(after=self.BEFORE, import_rc=1)
        self.assertFalse(base['ok'])

    def test_entry_stops_before_unpack_when_the_base_environment_is_not_ok(self):
        namespace = _runner_namespace()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}):
            namespace.update({
                '_e28_molab_guard': lambda: True, '_e28_exp_root': lambda: tmp,
                '_e28_read_marker': lambda exp_root: None, '_e28_read_status': lambda exp_root: None,
                '_e28_is_live': lambda status: False, '_e28_preflight': lambda: True,
                '_e28_install_approved': lambda exp_root: {'base_environment': {'ok': False, 'changed': {'torch': ['a', 'b']}}},
                '_e28_after_install_check': lambda exp_root: self.fail('after-install check must not run'),
                '_e28_unpack': lambda exp_root: self.fail('unpack must not run'),
                '_e28_start_supervisor': lambda *args: self.fail('launch must not run')})
            self.assertEqual(namespace['_e28_entry'](), 'base_env_changed')


class LiveBundleTests(unittest.TestCase):
    def _entry(self, marker, attach_calls):
        namespace = _runner_namespace()
        with tempfile.TemporaryDirectory() as tmp:
            namespace.update({
                '_e28_molab_guard': lambda: True, '_e28_exp_root': lambda: tmp,
                '_e28_read_marker': lambda exp_root: marker(namespace), '_e28_read_status': lambda exp_root: {'state': 'running'},
                '_e28_is_live': lambda status: True,
                '_e28_attach': lambda exp_root: attach_calls.append(exp_root) or None,
                '_e28_finish': lambda exp_root, final: None})
            return namespace['_e28_entry']()

    def test_a_live_run_from_another_bundle_is_not_attached(self):
        calls = []
        result = self._entry(lambda ns: 'f' * 64, calls)
        self.assertEqual(result, 'bundle_mismatch')
        self.assertEqual(calls, [])

    def test_a_live_run_from_this_bundle_is_attached(self):
        calls = []
        result = self._entry(lambda ns: ns['_e28_SHA256'], calls)
        self.assertEqual(result, 'live')
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
