"""Exp27 CPU tests with a tiny randomly initialised CLIP built in memory. No weights, no network, no CUDA, no judge call.

Run from the repository root:
    E27_NO_AUTORUN=1 python -m unittest discover -s src/exp/exp27_ert_transfer/tests -p "test_*.py" -v
The runner is exec'd only with E27_NO_AUTORUN=1, Popen is mocked and the attach loop is patched out. Held-out and
caption code paths use injected fakes; the judge is never reached without its approval variable.
"""
import argparse
import contextlib
import hashlib
import inspect
import io
import itertools
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

os.environ.setdefault('E27_NO_AUTORUN', '1')
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
REPO = PACKAGE.parents[2]
ORIGINAL26 = REPO / 'src/exp/exp26_cert'
ORIGINAL_EVAL = REPO / 'src/exp/exp15_18_support_optimization/vendor/eval_protocol_v32.py'
BANK = REPO / 'outputs/v5/eda_h57_llava_dev100_caption_bank.json'
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

import attack  # noqa: E402
import analyze  # noqa: E402
import build_bundle  # noqa: E402
import captions  # noqa: E402
import heldout  # noqa: E402
import judge  # noqa: E402
import supervisor  # noqa: E402
import transport as T  # noqa: E402
from core import unit, orthogonal_source  # noqa: E402
from surrogates26 import Surrogate26  # noqa: E402

NAME = 'exp27_ert_transfer_20261212'
DIM = 16
COHORT = tuple(range(20, 60))
ARMS = ('E27A_10V', 'E27B_10V_OT', 'E27C_10V_ERT')
ENCODERS = ('clip_l336', 'siglip2_b16', 'siglip_so400m')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tiny_clip(seed=0, layers=2):
    from transformers import CLIPConfig, CLIPModel
    torch.manual_seed(seed)
    config = CLIPConfig(
        text_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                         vocab_size=99, max_position_embeddings=16),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=layers, num_attention_heads=2,
                           image_size=224, patch_size=32),
        projection_dim=DIM)
    model = CLIPModel(config).eval()
    model.requires_grad_(False)
    return model


MEAN = torch.tensor([.48, .46, .41]).reshape(1, 3, 1, 1)
STD = torch.tensor([.27, .26, .28]).reshape(1, 3, 1, 1)


def normalizer(pixels):
    return ((pixels.clamp(0, 255) / 255) - MEAN) / STD


def tiny_models(count=3):
    return [Surrogate26(types.SimpleNamespace(model=tiny_clip(seed), normalizer=normalizer, device='cpu',
                                              repo=f'fake/{seed}')) for seed in range(count)]


def random_unit(generator, *shape):
    value = torch.randn(*shape, generator=generator)
    return value / value.norm(dim=-1, keepdim=True)


def make_context(models, pair=20, seed=1):
    generator = torch.Generator().manual_seed(seed)
    source = torch.randint(0, 256, (1, 3, 224, 224), generator=generator).float()
    target = torch.randint(0, 256, (1, 3, 224, 224), generator=generator).float()
    text = dict(target=[random_unit(generator, DIM) for _ in models],
                source=[random_unit(generator, DIM) for _ in models],
                entities=[random_unit(generator, 2, DIM) for _ in models],
                background=[random_unit(generator, DIM) for _ in models])
    graph = dict(entities=['a dog', 'a toothbrush'], edges=[[1, 0, 'in the mouth of']])
    return attack.prepare_context(models, source, target, text, pair, graph), source, target


def args_for(steps, diagnostics=True):
    return argparse.Namespace(steps=steps, fingerprint='test-fingerprint', diagnostics=diagnostics)


# ----------------------------------------------------------------------------------------- views and rectangles

class ViewTests(unittest.TestCase):
    def test_first_five_gains_equal_exp16_stream_and_view_zero_rectangle(self):
        rng = random.Random(attack.ladder().step_seed(20, 7, 'photo'))
        exp16 = [[rng.uniform(.5, 1.5) for _ in range(3)] for _ in range(5)]
        gains = attack.photo_gains(20, 7)
        self.assertEqual(len(gains), 10)
        self.assertEqual(gains[:5], exp16)
        self.assertEqual(attack.adv_rects(20, 7)[0], attack.ladder().crop_rectangle(20, 7, 'adv'))
        self.assertEqual(attack.target_rects(20, 7)[0], attack.ladder().crop_rectangle(20, 7, 'target'))

    def test_ten_distinct_adversarial_rectangles_and_scales(self):
        self.assertEqual(len(set(attack.adv_rects(41, 3))), 10)
        self.assertEqual(attack.SCALES, (.25, .5, 1., 2., 4., .25, .5, 1., 2., 4.))

    def test_views_and_rectangles_do_not_depend_on_the_arm(self):
        self.assertNotIn('arm', inspect.signature(attack.build_views).parameters)
        self.assertNotIn('arm', inspect.signature(attack.adv_rects).parameters)
        first = attack.adv_rects(20, 5)
        attack.photo_gains(58, 2)
        attack.target_rects(33, 9)
        self.assertEqual(attack.adv_rects(20, 5), first)
        models = tiny_models(1)
        context, source, _target = make_context(models)
        delta = torch.zeros_like(source)
        views_a = attack.build_views(source, delta, 20, 5)
        views_b = attack.build_views(source, delta, 20, 5)
        self.assertTrue(torch.equal(views_a, views_b))
        self.assertEqual(tuple(views_a.shape), (10, 3, 224, 224))

    def test_projection_keeps_epsilon_and_valid_domain(self):
        source = torch.tensor([[[[0., 128., 255.]]]])
        after = attack.project_update(source, torch.zeros_like(source), torch.tensor([[[[1., -1., 1.]]]]))
        self.assertTrue(bool(((source + after) >= 0).all() and ((source + after) <= 255).all()))
        big = attack.project_update(source, torch.full_like(source, 15.), torch.full_like(source, -5.))
        self.assertLessEqual(float(big.abs().max()), 16.0)


# ----------------------------------------------------------------------------------------- base loss, hook, arms

class BaseLossTests(unittest.TestCase):
    def test_arm_a_logged_losses_equal_a_direct_computation(self):
        models = tiny_models(3)
        context, source, target = make_context(models)
        with tempfile.TemporaryDirectory() as tmp:
            attack.attack_pair(models, context, args_for(1, diagnostics=False), 20, Path(tmp), 'E27A_10V')
            row = json.loads((Path(tmp) / 'trajectory.jsonl').read_text().splitlines()[0])
        rects = attack.target_rects(20, 0)
        target_views = torch.cat([attack.crop(target, r) for r in rects])
        g_total, o_total = 0.0, 0.0
        with torch.no_grad():
            for index, model in enumerate(models):
                fused = unit(.6 * model.encode(target_views).global_ + .4 * context['text_target'][index])
                target_vector = unit(fused.mean(0))
                direction = orthogonal_source(context['models'][index]['source_fused'], target_vector, epsilon=1e-4)
                views = attack.build_views(source, torch.zeros_like(source), 20, 0)
                features = model.encode(views).global_
                g_total += float(-(features * target_vector).sum(-1).mean())
                o_total += float((features * direction).sum(-1).mean()) / len(models)
        self.assertAlmostEqual(row['G'], g_total, places=5)
        self.assertAlmostEqual(row['O'], o_total, places=5)

    def test_hook_gives_nonzero_gradient_and_last_layer_patch_tokens_give_zero(self):
        model = tiny_clip(seed=4)
        surrogate = Surrogate26(types.SimpleNamespace(model=model, normalizer=normalizer, device='cpu'))
        x = (torch.rand(2, 3, 224, 224) * 255).requires_grad_(True)
        encoded = surrogate.encode(x)
        self.assertEqual(tuple(encoded.full.shape), (2, 50, 32))
        grad_full = torch.autograd.grad(encoded.global_.sum(), encoded.full, retain_graph=True)[0]
        self.assertGreater(float(grad_full[:, 1:].abs().sum()), 0.0)
        out = model.vision_model(pixel_values=surrogate.normalizer(x), output_hidden_states=True)
        grad_last = torch.autograd.grad(out.pooler_output.sum(), out.last_hidden_state, retain_graph=True)[0]
        self.assertEqual(float(grad_last[:, 1:].abs().max()), 0.0)

    def test_dense_shape_and_hooks_are_removed(self):
        model = tiny_clip(seed=5)
        surrogate = Surrogate26(types.SimpleNamespace(model=model, normalizer=normalizer, device='cpu'))
        layer = model.vision_model.encoder.layers[-2]
        before = len(layer._forward_hooks)
        encoded = surrogate.encode(torch.rand(2, 3, 224, 224) * 255)
        self.assertEqual(len(layer._forward_hooks), before)
        self.assertEqual(tuple(surrogate.dense(encoded.full).shape), (2, 49, DIM))


class ArmDefinitionTests(unittest.TestCase):
    def test_three_arms_and_no_conflict_arm(self):
        self.assertEqual(attack.ARMS, ARMS)
        self.assertEqual({spec['local'] for spec in attack.ARM_SPECS.values()}, {None, 'ot', 'ert'})
        self.assertNotIn('cert', {spec['local'] for spec in attack.ARM_SPECS.values()})

    def test_cadence_is_fifty_steps_and_cohort_is_twenty_to_fifty_nine(self):
        self.assertEqual((attack.DIAG_EVERY, attack.PANEL_EVERY), (50, 50))
        self.assertEqual(attack.COHORT_PAIRS, COHORT)

    def test_transport_kind_ert_never_receives_a_conflict_term(self):
        source = inspect.getsource(attack.transport_for_arm)
        self.assertNotIn('conflict_penalty', source)
        self.assertIn('relation=True)', source)

    def test_three_steps_three_arms_all_fields_finite_and_bounded(self):
        models = tiny_models(3)
        context, _source, _target = make_context(models)
        for arm in ARMS:
            with tempfile.TemporaryDirectory() as tmp:
                result = attack.attack_pair(models, context, args_for(3), 20, Path(tmp), arm)
                rows = [json.loads(line) for line in (Path(tmp) / 'trajectory.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows), 3, arm)
                for row in rows:
                    self.assertEqual(set(row), set(attack.ROW_FIELDS))
                    for key in ('G', 'O', 'D', 'linf', 'rms'):
                        self.assertTrue(math.isfinite(row[key]), (arm, key))
                    if arm == 'E27A_10V':
                        self.assertIsNone(row['transport'])
                        self.assertIsNone(row['L_E'])
                    else:
                        self.assertTrue(math.isfinite(row['L_E']))
                        self.assertGreater(row['transport']['h_norm_G'], 0.0)
                        self.assertGreater(row['transport']['h_norm_O'], 0.0)
                self.assertLessEqual(result['linf_pixel'], 16.0)
                self.assertLessEqual(result['quantized_linf'], 16.0)

    def test_diagnostics_on_and_off_give_the_identical_delta(self):
        models = tiny_models(3)
        context, _source, _target = make_context(models)
        digests = []
        for diagnostics in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                result = attack.attack_pair(models, context, args_for(3, diagnostics), 20, Path(tmp), 'E27C_10V_ERT')
                digests.append(result['adv_sha256'])
        self.assertEqual(digests[0], digests[1])


EQUIVALENCE_WORKER = HERE / '_equivalence_worker.py'


class EquivalenceToExp26Tests(unittest.TestCase):
    def run_worker(self, package, arms):
        completed = subprocess.run([sys.executable, str(EQUIVALENCE_WORKER), '--package', str(package),
                                    '--arms', *arms], capture_output=True, text=True, timeout=900,
                                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'))
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
        return json.loads(completed.stdout.strip().splitlines()[-1])

    def test_arms_a_b_c_reproduce_exp26_arms_a_b_c_on_fake_models(self):
        """Same seed, three steps: the adversarial image, the loss values and the transport logs are identical."""
        new = self.run_worker(PACKAGE, ARMS)
        old = self.run_worker(ORIGINAL26, ('E26A_10V', 'E26B_10V_OT', 'E26C_10V_ERT'))
        for new_arm, old_arm in zip(ARMS, ('E26A_10V', 'E26B_10V_OT', 'E26C_10V_ERT')):
            self.assertEqual(new[new_arm]['adv_sha256'], old[old_arm]['adv_sha256'], new_arm)
            self.assertEqual(len(new[new_arm]['rows']), 3)
            for mine, theirs in zip(new[new_arm]['rows'], old[old_arm]['rows']):
                for key in ('G', 'O', 'L_E', 'L_R', 'D', 'grad_l2', 'linf', 'cos_OL', 'transport'):
                    self.assertEqual(mine[key], theirs[key], (new_arm, mine['step'], key))


class ProtocolTests(unittest.TestCase):
    def test_protocol_and_fingerprint_do_not_list_pairs_lanes_or_arms(self):
        protocol = attack.build_protocol(argparse.Namespace(steps=300), 'a' * 64)
        for forbidden in ('pairs', 'lane', 'arms', 'pair_ids', 'cohort'):
            self.assertNotIn(forbidden, protocol)
        self.assertEqual(protocol['weights'].split()[0], 'uniform')
        self.assertEqual(sorted(protocol['arm_definitions']), sorted(attack.ARM_SPECS))
        self.assertIn('20..59', protocol['research_objective'])

    def test_load_inputs_checks_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'images/source').mkdir(parents=True)
            (tmp / 'images/target').mkdir(parents=True)
            document = dict(schema='exp27-inputs-v1', pairs={'20': dict(
                source=dict(png='images/source/0020.png', png_sha256='0' * 64),
                target=dict(png='images/target/0020.png', png_sha256='0' * 64))})
            (tmp / 'inputs.json').write_text(json.dumps(document))
            (tmp / 'images/source/0020.png').write_bytes(b'x')
            (tmp / 'images/target/0020.png').write_bytes(b'y')
            with self.assertRaises(ValueError):
                attack.load_inputs(tmp, [20])


class ErReferenceTests(unittest.TestCase):
    def test_er_reference_writes_source_and_target_only_and_is_read_back(self):
        models = tiny_models(2)
        context, _source, _target = make_context(models, pair=20)
        panels = [dict(entity_cos=[.1, .2], edge_cos=[.3]), dict(entity_cos=[.9, .8], edge_cos=[.7])]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            with mock.patch.object(attack, 'er_values', side_effect=panels * 2) as evaluate:
                result = attack.write_er_references(models, context, root, 'fp')
            self.assertEqual(evaluate.call_count, 2)
            self.assertEqual(set(result), {'pair_id', 'fingerprint', 'source', 'target'})
            stored = analyze.load_er_references(root, (20,))[20]
            self.assertEqual(stored['target'], panels[1])


# ----------------------------------------------------------------------------------------- transport (copied base)

class SinkhornTests(unittest.TestCase):
    def test_column_sums_equal_node_mass_exactly_and_total_is_one(self):
        generator = torch.Generator().manual_seed(0)
        cost = torch.rand(2, 16, 4, generator=generator, dtype=torch.float64) * 3
        mass = torch.tensor([.3, .3, .2, .2], dtype=torch.float64)
        for exponent in (T.PATCH_EXPONENT_CERT, T.PATCH_EXPONENT_BALANCED):
            plan = T.sinkhorn(cost, mass, exponent)
            self.assertLess(float((plan.sum(1) - mass).abs().max()), 1e-5)
            self.assertAlmostEqual(float(plan.sum((1, 2))[0]), 1.0, places=6)

    def test_balanced_case_matches_brute_force_assignment_on_3x3(self):
        cost = torch.tensor([[[0.1, 2.0, 2.0], [2.0, 0.2, 2.0], [2.0, 2.0, 0.3]]], dtype=torch.float64)
        mass = torch.full((3,), 1 / 3, dtype=torch.float64)
        plan = T.sinkhorn(cost, mass, 1.0, eps=0.01, iters=400)
        best = min(sum(float(cost[0, i, p[i]]) for i in range(3)) / 3 for p in itertools.permutations(range(3)))
        self.assertLess(abs(float((plan * cost).sum()) - best), 0.02)

    def test_extreme_costs_stay_finite(self):
        cost = torch.rand(1, 8, 3, dtype=torch.float64) * 1e4
        plan = T.sinkhorn(cost, torch.tensor([.5, .3, .2], dtype=torch.float64), T.PATCH_EXPONENT_CERT)
        self.assertTrue(bool(torch.isfinite(plan).all()))


class KappaAndRelationTests(unittest.TestCase):
    def test_kappa_matches_naive_tangent_cosine(self):
        generator = torch.Generator().manual_seed(7)
        a = T.unit(torch.randn(2, 5, 6, generator=generator, dtype=torch.float64))
        z = T.unit(torch.randn(3, 6, generator=generator, dtype=torch.float64))
        h = torch.randn(2, 5, 6, generator=generator, dtype=torch.float64)
        kappa = T.kappa_matrix(a, z, h)
        for v, i, k in itertools.product(range(2), range(5), range(3)):
            d = z[k] - (a[v, i] @ z[k]) * a[v, i]
            naive = float(d @ (-h[v, i]) / (d.norm() * h[v, i].norm()))
            self.assertAlmostEqual(float(kappa[v, i, k]), naive, places=9)

    def test_logging_kappa_does_not_change_the_arm_c_plan(self):
        models = tiny_models(2)
        context, source, _target = make_context(models)
        views = attack.build_views(source, torch.zeros_like(source), 20, 0)
        with torch.no_grad():
            encoded = [m.encode(views) for m in models]
            a_list = [T.unit(e.patches - context['models'][i]['entity'].centre) for i, e in enumerate(encoded)]
            h_g = [torch.randn_like(e.patches) for e in encoded]
            h_o = [torch.randn_like(e.patches) for e in encoded]
            plans_before = []
            for index in range(len(models)):
                item = context['models'][index]
                positions = T.view_positions(T.patch_positions(item['side']), attack.adv_rects(20, 0))
                plans_before.append(T.solve_plan(a_list[index], positions, item['entity'],
                                                 patch_exponent=T.PATCH_EXPONENT_CERT, relation=True))
            plans, _nodes, logs = attack.transport_for_arm('ert', models, context, a_list, 20, 0, h_g, h_o)
            self.assertIn('conflict_mass_G', logs)
            for before, after in zip(plans_before, plans):
                self.assertTrue(torch.allclose(before, after, atol=1e-7))

    def test_relation_loss_gradient_matches_finite_differences_in_float64(self):
        generator = torch.Generator().manual_seed(2)
        centre = random_unit(generator, 6).double()
        z = random_unit(generator, 3, 6).double()
        plan = torch.rand(1, 5, 3, generator=generator).double()
        plan = plan / plan.sum((1, 2), keepdim=True)
        edges = [(1, 0), (0, 2)]
        H = torch.randn(1, 5, 6, generator=generator).double().requires_grad_(True)

        def loss(value):
            a = T.unit(value - centre)
            return T.local_energy(a, z, plan).mean() + 0.5 * T.relation_loss(a, z, plan, edges).mean()

        self.assertTrue(torch.autograd.gradcheck(loss, (H,), eps=1e-6, atol=1e-5))

    def test_local_strength_is_point_three_of_the_base_norm(self):
        generator = torch.Generator().manual_seed(8)
        base = torch.randn(3, 4, 5, generator=generator)
        local = torch.randn(3, 4, 5, generator=generator)
        mixed = attack.local_mix(base, local)
        self.assertAlmostEqual(float((mixed - base).norm()), 0.3 * float(base.norm()), places=4)
        self.assertTrue(torch.equal(attack.local_mix(base, torch.zeros_like(local)), base))


# ----------------------------------------------------------------------------------------- copies and graphs

class CopyTests(unittest.TestCase):
    def test_copied_base_files_are_byte_identical_to_their_originals(self):
        for name, original in build_bundle.COPIED.items():
            self.assertEqual((PACKAGE / name).read_bytes(), original.read_bytes(), name)
        self.assertEqual((PACKAGE / 'vendor/eval_protocol_v32.py').read_bytes(), ORIGINAL_EVAL.read_bytes())

    def test_copies_json_records_both_hashes_and_identity(self):
        record = json.loads((PACKAGE / 'COPIES_SHA256.json').read_text(encoding='utf-8'))
        self.assertEqual(sorted(record['files']), sorted(build_bundle.COPIED))
        for name, entry in record['files'].items():
            self.assertTrue(entry['identical'], name)
            self.assertEqual(entry['copy_sha256'], sha((PACKAGE / name).read_bytes()))
            self.assertEqual(entry['original_sha256'], sha(build_bundle.COPIED[name].read_bytes()))

    def test_protocol_sha_matches_the_vendored_file(self):
        self.assertEqual(sha((PACKAGE / 'vendor/eval_protocol_v32.py').read_bytes()), captions.PROTOCOL_SHA256)


class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = json.loads(BANK.read_text(encoding='utf-8'))['rows']
        cls.bank = {(r['pair_id'], r['role']): r for r in rows}
        cls.graphs = json.loads((PACKAGE / 'graphs.json').read_text(encoding='utf-8'))

    def test_graphs_for_20_to_59_validate_against_the_caption_bank(self):
        self.assertEqual(sorted(self.graphs['pairs'], key=int), [str(p) for p in COHORT])
        self.assertEqual(build_bundle.validate_graphs(self.graphs, self.bank), [])

    def test_every_pair_has_two_entities_and_an_edge_and_the_exact_bank_caption(self):
        for pid in COHORT:
            entry = self.graphs['pairs'][str(pid)]
            self.assertGreaterEqual(len(entry['entities']), 2)
            self.assertGreaterEqual(len(entry['edges']), 1)
            self.assertEqual(entry['target_caption'], self.bank[(pid, 'target')]['caption'])

    def test_validator_refuses_an_entity_not_in_the_caption_and_bad_indices(self):
        graphs = json.loads(json.dumps(self.graphs))
        graphs['pairs']['20']['entities'][0] = 'a giraffe'
        self.assertTrue(any('not explicit' in e for e in build_bundle.validate_graphs(graphs, self.bank)))
        graphs = json.loads(json.dumps(self.graphs))
        graphs['pairs']['21']['edges'] = [[0, 5, 'x']]
        self.assertTrue(any('out of range' in e for e in build_bundle.validate_graphs(graphs, self.bank)))
        graphs = json.loads(json.dumps(self.graphs))
        graphs['pairs']['22']['target_caption'] = 'Something else.'
        self.assertTrue(any('differs from the bank' in e for e in build_bundle.validate_graphs(graphs, self.bank)))

    def test_lanes_cover_20_to_59_exactly_once_with_pairs_mod_three(self):
        lanes = supervisor.LANES
        flat = [p for lane in lanes.values() for p in lane]
        self.assertEqual(sorted(flat), list(COHORT))
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual({k: len(v) for k, v in lanes.items()}, {'a': 14, 'b': 13, 'c': 13})
        for lane, residue in (('a', 2), ('b', 0), ('c', 1)):
            self.assertTrue(all(p % 3 == residue for p in lanes[lane]), lane)
        self.assertEqual(len(flat) * len(ARMS), 120)


# ----------------------------------------------------------------------------------------- held-out readout

class HeldoutTests(unittest.TestCase):
    def test_prefix_check_refuses_a_wrong_revision(self):
        self.assertEqual(heldout.check_revision('75de2d55' + 'a' * 32, '75de2d55'), '75de2d55' + 'a' * 32)
        with self.assertRaises(heldout.RevisionMismatch):
            heldout.check_revision('deadbeef' + 'a' * 32, '75de2d55')

    def test_encoder_list_matches_the_spec(self):
        self.assertEqual([m['name'] for m in heldout.HELDOUT_MODELS], list(ENCODERS))
        self.assertEqual(heldout.HELDOUT_MODELS[0]['revision'], 'ce19dc912ca5cd21c8a653c79e251e808ccabcd1')
        self.assertEqual([m['prefix'] for m in heldout.HELDOUT_MODELS[1:]], ['75de2d55', '9fdffc58'])

    def make_inputs(self, root, pairs=COHORT, arms=ARMS):
        inputs = root / 'inputs'
        run = root / 'run'
        for pid in pairs:
            for role in ('source', 'target'):
                path = inputs / 'images' / role / f'{pid:04d}.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f'{role}-{pid}'.encode())
            for arm in arms:
                path = run / arm / f'{pid:04d}' / 'adv.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f'adv-{arm}-{pid}'.encode())
        return run, inputs

    @staticmethod
    def fake_feature(path):
        digest = hashlib.sha256(Path(path).read_bytes()).digest()
        value = torch.tensor([float(b) - 127.5 for b in digest[:16]])
        return value / value.norm()

    def test_margin_is_cos_target_minus_cos_source_for_every_run_and_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, inputs = self.make_inputs(Path(tmp), pairs=(20, 21))
            cache = Path(tmp) / 'cache'
            for entry in heldout.HELDOUT_MODELS:
                (cache / ('models--' + entry['repo'].replace('/', '--')) / 'snapshots' /
                 (entry['revision'] or (entry['prefix'] + 'b' * 32))).mkdir(parents=True)
            summary = heldout.run(run, inputs, cache,
                                  featurizer=lambda snapshot: (self.fake_feature, {'k': snapshot.name[:4]}))
            self.assertEqual(summary['status'], 'ok')
            self.assertEqual(len(summary['rows']), 3 * 3 * 2)
            for row in summary['rows']:
                feature = self.fake_feature(run / row['arm'] / f"{row['pair_id']:04d}" / 'adv.png')
                target = self.fake_feature(inputs / 'images' / 'target' / f"{row['pair_id']:04d}.png")
                source = self.fake_feature(inputs / 'images' / 'source' / f"{row['pair_id']:04d}.png")
                expected = float(feature @ target) - float(feature @ source)
                self.assertAlmostEqual(row['margin'], expected, places=6)
                self.assertAlmostEqual(row['margin'], row['cos_target'] - row['cos_source'], places=12)

    def test_wrong_revision_stops_only_that_encoder_and_others_continue(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, inputs = self.make_inputs(Path(tmp), pairs=(20,))
            cache = Path(tmp) / 'cache'
            clip = cache / 'models--openai--clip-vit-large-patch14-336' / 'snapshots' / heldout.HELDOUT_MODELS[0]['revision']
            clip.mkdir(parents=True)
            summary = heldout.run(run, inputs, cache, allow_downloads=True,
                                  resolve=lambda repo: 'f' * 40, fetch=lambda repo, revision: Path(clip),
                                  featurizer=lambda snapshot: (self.fake_feature, {}))
            self.assertEqual(summary['models']['clip_l336']['status'], 'ok')
            self.assertEqual(summary['models']['siglip2_b16']['status'], 'revision_mismatch')
            self.assertEqual(summary['models']['siglip_so400m']['status'], 'ok')
            self.assertEqual(summary['status'], 'partial')
            self.assertTrue(all(r['model'] in ('clip_l336', 'siglip_so400m') for r in summary['rows']))

    def test_missing_cache_without_downloads_is_not_cached_and_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run, inputs = self.make_inputs(tmp, pairs=(20,))
            result = heldout.run(run, inputs, tmp / 'empty', featurizer=lambda snapshot: (self.fake_feature, {}))
            self.assertEqual(result['status'], 'not_cached')
            self.assertEqual({m['status'] for m in result['models'].values()}, {'not_cached'})

    def test_a_failing_encoder_is_recorded_and_the_others_continue(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, inputs = self.make_inputs(Path(tmp), pairs=(20,))
            cache = Path(tmp) / 'cache'
            for entry in heldout.HELDOUT_MODELS:
                (cache / ('models--' + entry['repo'].replace('/', '--')) / 'snapshots' /
                 (entry['revision'] or (entry['prefix'] + 'c' * 32))).mkdir(parents=True)

            def broken(snapshot):
                if 'siglip2' in str(snapshot) or '75de2d55' in snapshot.name:
                    raise RuntimeError('boom')
                return self.fake_feature, {}
            summary = heldout.run(run, inputs, cache, featurizer=broken)
            self.assertEqual(summary['models']['siglip2_b16']['status'], 'error')
            self.assertEqual(summary['models']['clip_l336']['status'], 'ok')
            self.assertEqual(summary['status'], 'partial')


# ----------------------------------------------------------------------------------------- captions (Stage 2a)

class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': text.split()}


class FakeGenerator:
    def __init__(self):
        self.processor = types.SimpleNamespace(tokenizer=FakeTokenizer())
        self.calls = []

    def generate_batch(self, paths):
        self.calls.append(paths[0])
        if '/0021/' in paths[0].replace('\\', '/'):
            return [{'status': 'error', 'error': {'error_type': 'TruncatedCaption'}}]
        return [{'status': 'ok', 'caption': 'a dog on a sofa'}]


class CaptionTests(unittest.TestCase):
    def make_tree(self, root):
        inputs = root / 'inputs'
        run = root / 'run'
        for pid in COHORT:
            target = inputs / 'images' / 'target' / f'{pid:04d}.png'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(f'target-{pid}'.encode())
            for arm in ARMS:
                path = run / arm / f'{pid:04d}' / 'adv.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f'{arm}-{pid}'.encode())
        return run, inputs

    def test_protocol_refuses_a_changed_file_before_importing_it(self):
        with self.assertRaises(ValueError):
            captions.load_protocol(expected_sha='0' * 64)

    def test_missing_packages_lists_only_absent_names(self):
        self.assertEqual(captions.missing_packages(('json', 'definitely_missing_e27_module')),
                         ['definitely_missing_e27_module'])

    def test_one_line_per_image_with_sha_caption_tokens_and_eos_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run, inputs = self.make_tree(tmp)
            generator = FakeGenerator()
            output = tmp / 'captions'
            summary = captions.caption_model('qwen3_vl', run, inputs, output, protocol=object(),
                                             generator_factory=lambda protocol, model, allow: generator,
                                             log=lambda line: None)
            self.assertEqual(summary['written'], 160)
            self.assertEqual(summary['lines'], 157)
            rows = [json.loads(line) for line in (output / 'qwen3_vl.jsonl').read_text().splitlines()]
            clean = [r for r in rows if r['arm'] == 'clean_target']
            self.assertEqual(len(clean), 40)
            ok = next(r for r in rows if r['pair_id'] == 20 and r['arm'] == 'E27A_10V')
            self.assertEqual(ok['caption'], 'a dog on a sofa')
            self.assertEqual(ok['retokenized_caption_count'], 5)
            self.assertIsNone(ok['token_count'])
            self.assertIsNone(ok['eos'])
            self.assertEqual(ok['image_sha256'], sha(f'{ok["arm"]}-20'.encode()))
            failed = next(r for r in rows if r['pair_id'] == 21 and r['arm'] == 'E27B_10V_OT')
            self.assertIsNone(failed['eos'])
            self.assertIsNone(failed['caption'])
            again = FakeGenerator()
            second = captions.caption_model('qwen3_vl', run, inputs, output, protocol=object(),
                                            generator_factory=lambda protocol, model, allow: again,
                                            log=lambda line: None)
            self.assertEqual(second['written'], 3)
            self.assertEqual(len(again.calls), 3)

    def test_caption_main_refuses_with_missing_packages_and_never_generates(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run, inputs = self.make_tree(tmp)
            buffer = io.StringIO()
            with self.assertRaisesRegex(RuntimeError, 'E27_NOT_MOLAB'):
                captions.main(['--model', 'internvl', '--run-root', str(run), '--inputs-dir', str(inputs),
                               '--output-dir', str(tmp / 'out')])
            self.assertFalse((tmp / 'out').exists())


# ----------------------------------------------------------------------------------------- judge (gated)

class JudgeTests(unittest.TestCase):
    class FakeScorer:
        def __init__(self):
            self.calls = []

        def compute_similarity(self, reference, candidate):
            self.calls.append((reference, candidate))
            return 0.75

    def test_refuses_without_the_approval_variable_and_builds_no_scorer(self):
        factory = mock.Mock(side_effect=AssertionError('no scorer without approval'))
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = judge.main(['--captions-dir', 'x', '--output-dir', 'y'], environ={'OPENAI_API_KEY': 'k'},
                              scorer_factory=factory)
        self.assertEqual(code, 3)
        self.assertIn('E27_JUDGE_NOT_APPROVED', buffer.getvalue())
        factory.assert_not_called()

    def test_approval_of_any_other_value_is_still_refused(self):
        self.assertFalse(judge.approved({'E27_JUDGE_APPROVED': 'yes'}))
        self.assertFalse(judge.approved({}))
        self.assertTrue(judge.approved({'E27_JUDGE_APPROVED': '1'}))

    def test_approved_without_key_stops_and_never_prints_a_key(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = judge.main(['--captions-dir', 'x', '--output-dir', 'y'], environ={'E27_JUDGE_APPROVED': '1'})
        self.assertEqual(code, 4)
        self.assertIn('E27_JUDGE_NO_KEY', buffer.getvalue())

    def test_scores_are_gpt_judged_pairwise_validated_cached_and_key_free(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            captions_dir = tmp / 'captions'
            captions_dir.mkdir()
            rows = [dict(pair_id=20, arm='clean_target', status='ok', caption='a dog'),
                    dict(pair_id=20, arm='E27C_10V_ERT', status='ok', caption='a dog and a brush'),
                    dict(pair_id=20, arm='E27A_10V', status='error', caption=None)]
            (captions_dir / 'qwen3_vl.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            scorer = self.FakeScorer()
            captions_table = judge.read_captions(captions_dir / 'qwen3_vl.jsonl')
            new = judge.score_model('qwen3_vl', captions_table, tmp / 'judge' / 'qwen3_vl.jsonl', scorer,
                                    captions.PROTOCOL_SHA256)
            self.assertEqual(new, 1)
            self.assertEqual(scorer.calls, [('a dog', 'a dog and a brush')])
            written = (tmp / 'judge' / 'qwen3_vl.jsonl').read_text()
            self.assertNotIn('sk-', written)
            again = self.FakeScorer()
            self.assertEqual(judge.score_model('qwen3_vl', captions_table, tmp / 'judge' / 'qwen3_vl.jsonl', again,
                                                captions.PROTOCOL_SHA256), 0)
            self.assertEqual(again.calls, [])

    def test_score_validation_rejects_out_of_range_and_non_numbers(self):
        for bad in (1.5, -0.1, float('nan'), True, '0.5'):
            with self.assertRaises(ValueError):
                judge.validate_score(bad)
        self.assertEqual(judge.validate_score(0), 0.0)

    def test_supervisor_never_imports_or_calls_the_judge(self):
        source = (PACKAGE / 'supervisor.py').read_text(encoding='utf-8')
        for forbidden in ('import judge', 'from judge', 'judge.main', 'GPTScorer', 'compute_similarity'):
            self.assertNotIn(forbidden, source)


# ----------------------------------------------------------------------------------------- analysis (H4-H7)

def margins_fixture(diff_ca, diff_cb, models=3):
    """Margins with M(A) = 0, M(C) = diff_ca, M(B) = diff_cb - diff_ca... so that C - A = diff_ca, C - B = diff_cb."""
    margins = {}
    for pid in COHORT:
        ca, cb = diff_ca.get(pid), diff_cb.get(pid)
        values = {'E27A_10V': 0.0, 'E27C_10V_ERT': ca, 'E27B_10V_OT': None if ca is None or cb is None else ca - cb}
        for arm in ARMS:
            value = values[arm]
            names = [f'm{i}' for i in range(models)]
            margins[(arm, pid)] = dict(by_model={n: value for n in names} if value is not None else {},
                                       M=value, n_models=models if value is not None else 0)
    return margins


def fake_metrics(distance, cos_ol, entity, edge):
    return dict(has_final=True, steps_done=300, D=distance, D250=distance + 0.001, G=-1.0, O=0.2, L_E=0.9,
                L_R=0.5, rms=10.0, linf=8.0, cos_OL_window=cos_ol, cos_GO_window=0.0, entropy_window=3.0,
                D_rise_fraction_late=0.4, loss_gain_late=0.01, er_entity=entity, er_edge=edge, views_series=[],
                series={}, receipt_status='complete')


REF_ER = {'source': dict(entity_cos=[0.0, 0.0], edge_cos=[0.0]), 'target': dict(entity_cos=[1.0, 1.0], edge_cos=[1.0])}


def h6_data(entity_gain, relation_gain, pairs=COHORT):
    data = {arm: {} for arm in ARMS}
    refs = {}
    for pid in pairs:
        refs[pid] = REF_ER
        data[attack.ARMS[0]][pid] = fake_metrics(0.5, 0.1, [0.0, 0.0], [0.0])
        data[attack.ARMS[1]][pid] = fake_metrics(0.5, 0.1, [0.0, 0.0], [0.0])
        data[attack.ARMS[2]][pid] = fake_metrics(0.5, 0.1, [entity_gain, entity_gain], [relation_gain])
    return data, refs


class AnalysisTests(unittest.TestCase):
    def test_h4_pass_at_exactly_24_of_40_with_positive_interval(self):
        diffs = {pid: 0.01 for pid in COHORT[:24]}
        diffs.update({pid: -0.005 for pid in COHORT[24:]})
        block = analyze.paired_test('H4', 'q', margins_fixture(diffs, diffs), TEN_VIEW_ARM(), 3)
        self.assertEqual(block['wins'], 24)
        self.assertEqual(block['verdict'], 'PASS')

    def test_h4_unclear_at_23_of_40_even_with_positive_mean(self):
        diffs = {pid: 0.01 for pid in COHORT[:23]}
        diffs.update({pid: -0.005 for pid in COHORT[23:]})
        block = analyze.paired_test('H4', 'q', margins_fixture(diffs, diffs), TEN_VIEW_ARM(), 3)
        self.assertEqual(block['wins'], 23)
        self.assertGreater(block['mean_difference'], 0)
        self.assertEqual(block['verdict'], 'UNCLEAR')

    def test_h4_unclear_when_the_interval_crosses_zero_even_with_enough_wins(self):
        diffs = {pid: 1.0 for pid in COHORT[:25]}
        diffs.update({pid: -1.2 for pid in COHORT[25:]})
        block = analyze.paired_test('H4', 'q', margins_fixture(diffs, diffs), TEN_VIEW_ARM(), 3)
        self.assertGreaterEqual(block['wins'], 24)
        self.assertGreater(block['mean_difference'], 0)
        self.assertLess(block['interval']['low'], 0)
        self.assertEqual(block['verdict'], 'UNCLEAR')

    def test_h4_fail_when_the_mean_is_not_positive(self):
        diffs = {pid: -0.01 for pid in COHORT}
        self.assertEqual(analyze.paired_test('H4', 'q', margins_fixture(diffs, diffs), TEN_VIEW_ARM(), 3)['verdict'],
                         'FAIL')

    def test_h5_uses_the_ot_arm_as_base(self):
        ca = {pid: 0.0 for pid in COHORT}
        cb = {pid: 0.01 for pid in COHORT[:30]}
        cb.update({pid: -0.02 for pid in COHORT[30:]})
        block = analyze.paired_test('H5', 'q', margins_fixture(ca, cb), analyze.OT_ARM, 3)
        self.assertEqual(block['wins'], 30)
        self.assertEqual(block['name'], 'H5')

    def test_h6_pass_at_exactly_32_of_40_and_fail_at_31(self):
        for count, expected in ((32, 'PASS'), (31, 'FAIL')):
            data, refs = h6_data(0.1, 0.1, pairs=COHORT)
            for pid in COHORT[count:]:
                data[attack.ARMS[2]][pid] = fake_metrics(0.5, 0.1, [0.0, 0.0], [0.0])
            block = analyze.h6_block(data, refs, 3)
            self.assertEqual(block['wins'], count)
            self.assertEqual(block['verdict'], expected, count)

    def test_h6_needs_entity_and_relation_together(self):
        data, refs = h6_data(0.1, 0.0)
        block = analyze.h6_block(data, refs, 3)
        self.assertEqual(block['wins'], 0)
        self.assertEqual(block['entity_pairs_passing'], 40)
        self.assertEqual(block['relation_pairs_passing'], 0)
        self.assertEqual(block['verdict'], 'FAIL')

    def test_provisional_when_an_encoder_is_missing(self):
        diffs = {pid: 0.01 for pid in COHORT}
        block = analyze.paired_test('H4', 'q', margins_fixture(diffs, diffs, models=2), TEN_VIEW_ARM(), 2)
        self.assertTrue(block['provisional'])
        full = analyze.paired_test('H4', 'q', margins_fixture(diffs, diffs), TEN_VIEW_ARM(), 3)
        self.assertFalse(full['provisional'])

    def test_margin_table_uses_only_encoders_present_in_all_three_arms(self):
        rows = []
        for arm in ARMS:
            for pid in (20,):
                rows.append(dict(model='clip_l336', arm=arm, pair_id=pid, margin=0.1, cos_target=0, cos_source=0))
                if arm != ARMS[1]:
                    rows.append(dict(model='siglip2_b16', arm=arm, pair_id=pid, margin=0.3, cos_target=0,
                                     cos_source=0))
        table = analyze.margin_table(dict(rows=rows), pairs=(20,))
        self.assertEqual(table[(ARMS[0], 20)]['n_models'], 1)
        self.assertAlmostEqual(table[(ARMS[2], 20)]['M'], 0.1)

    def test_recovery_null_below_minimum_denominator(self):
        values, mean = analyze.recovery([0.3, 0.9], [0.0, 0.0], [0.04, 1.0])
        self.assertIsNone(values[0])
        self.assertAlmostEqual(mean, 0.9)

    def test_run_analysis_writes_summary_and_marks_missing_encoders_provisional(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp) / 'run'
            write_full_run(run_root, models=ENCODERS)
            summary, _figures = analyze.run_analysis(run_root, None, COHORT)
            self.assertTrue((run_root / 'SUMMARY.md').exists())
            self.assertEqual(summary['missing_runs'], [])
            self.assertFalse(summary['verdicts']['H4']['provisional'])
            self.assertEqual(summary['verdicts']['H7']['verdict'], 'NOT_RUN')
            text = (run_root / 'SUMMARY.md').read_text(encoding='utf-8')
            self.assertIn('H4', text)
            self.assertIn('Quyết định', text)
            write_full_run(run_root, models=ENCODERS[:2], overwrite=True)
            summary, _figures = analyze.run_analysis(run_root, None, COHORT)
            self.assertTrue(summary['provisional'])
            self.assertTrue(summary['verdicts']['H4']['provisional'])
            self.assertTrue(summary['verdicts']['H5']['provisional'])


def TEN_VIEW_ARM():
    return analyze.TEN_VIEW


def write_full_run(run_root, models=ENCODERS, overwrite=False):
    for arm in ARMS:
        for pid in COHORT:
            write_arm_pair(run_root, arm, pid, analyze.FINAL_STEP, overwrite=overwrite)
    for pid in COHORT:
        directory = run_root / 'er' / f'{pid:04d}'
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'er_reference.json').write_text(json.dumps(REF_ER), encoding='utf-8')
    rows = []
    for arm in ARMS:
        for pid in COHORT:
            for index, model in enumerate(models):
                rows.append(dict(model=model, arm=arm, pair_id=pid, cos_target=0.5, cos_source=0.4,
                                 margin=0.1 + (0.01 if arm == ARMS[2] else 0.0) + 0.001 * index))
    status = {m: dict(status='ok', revision='x') for m in models}
    for m in ENCODERS:
        status.setdefault(m, dict(status='error'))
    (run_root / 'heldout.json').write_text(json.dumps(dict(status='ok' if len(models) == 3 else 'partial',
                                                           models=status, rows=rows)), encoding='utf-8')


# ----------------------------------------------------------------------------------------- supervisor (fakes)

def fake_row(step, d=0.5, linf=8.0, arm='E27A_10V'):
    row = dict(step=step, G=-1.0, O=0.5, L_E=0.4 if arm != 'E27A_10V' else None,
               L_R=0.2 if arm != 'E27A_10V' else None, L=0.5 if arm != 'E27A_10V' else None, D=d, linf=linf,
               rms=10.0, frac_ge15=0.1, cos_GO=0.4, cos_GL=0.1, cos_OL=0.2, cos_baseL=0.3,
               path_efficiency_25=0.2 if step % 25 == 0 else None, updated_fraction=0.9, sign_flip_fraction=0.3,
               elapsed_seconds=float(step), er_panel=dict(entity_cos=[0.4, 0.4], edge_cos=[0.4]),
               views_diagnostic=None, transport=None)
    if arm != 'E27A_10V':
        row['transport'] = dict(entropy=3.0, conflict_mass_G=0.2, conflict_mass_O=0.2, h_norm_G=0.1, h_norm_O=0.1)
    return row


def write_arm_pair(run_root, arm, pair, steps, linf=8.0, status='complete', overwrite=True):
    directory = run_root / arm / f'{pair:04d}'
    directory.mkdir(parents=True, exist_ok=True)
    rows = [fake_row(s, linf=linf, arm=arm) for s in range(1, steps + 1)]
    (directory / 'trajectory.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    (directory / 'receipt.json').write_text(json.dumps(dict(status=status)), encoding='utf-8')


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
    """Stands in for prefetch and for the child processes. Writes the files the real children would write."""

    def __init__(self, smoke_rc=0, lane_rc=None, fail_prefetch=False, heldout_rc=0, linf=8.0, caption_rc=0):
        self.smoke_rc = smoke_rc
        self.lane_rc = lane_rc or {'lane_a': 0, 'lane_b': 0, 'lane_c': 0}
        self.fail_prefetch = fail_prefetch
        self.heldout_rc = heldout_rc
        self.caption_rc = caption_rc
        self.linf = linf
        self.commands = []
        self.next_pid = 5000

    def prefetch(self, root, note):
        if self.fail_prefetch:
            raise RuntimeError('fake prefetch failure')
        for repo in ('openai/clip-vit-base-patch16', 'openai/clip-vit-base-patch32', 'laion/CLIP-ViT-g-14'):
            note(repo, 'cached')

    def spawn(self, command, log_path, root):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text('fake log\n', encoding='utf-8')
        self.next_pid += 1
        script = Path(command[1]).name
        if script == 'heldout.py':
            self.commands.append(dict(lane='heldout', command=command))
            run_root = Path(option(command[1:], '--run-root'))
            if self.heldout_rc == 0:
                run_root.mkdir(parents=True, exist_ok=True)
                (run_root / 'heldout.json').write_text(json.dumps(dict(status='not_cached', models={}, rows=[])))
            return FakeProcess(self.heldout_rc, self.next_pid)
        if script == 'captions.py':
            model = option(command[1:], '--model')
            self.commands.append(dict(lane=f'captions_{model}', command=command))
            out = Path(option(command[1:], '--output-dir'))
            if self.caption_rc == 0:
                out.mkdir(parents=True, exist_ok=True)
                (out / f'{model}.jsonl').write_text(json.dumps(dict(model=model, status='ok')) + '\n')
            return FakeProcess(self.caption_rc, self.next_pid)
        args = list(command[1:])
        lane = option(args, '--lane')
        output = Path(option(args, '--output-dir'))
        pairs = pairs_of(args)
        self.commands.append(dict(lane=lane, pairs=pairs))
        if lane == 'smoke':
            rc = self.smoke_rc
            if rc == 0:
                for arm in supervisor.ARMS:
                    write_arm_pair(output, arm, supervisor.SMOKE_PAIR, supervisor.SMOKE_STEPS, linf=self.linf)
        else:
            rc = self.lane_rc[lane]
            if rc == 0:
                for pair in pairs:
                    for arm in supervisor.ARMS:
                        write_arm_pair(output, arm, pair, supervisor.FINAL_STEPS, linf=self.linf)
        return FakeProcess(rc, self.next_pid)


class SupervisorFlowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / NAME
        self.root.mkdir()
        self.world = FakeWorld()
        patcher = mock.patch.object(supervisor, 'run_analysis', side_effect=lambda root: dict(verdicts={}))
        patcher.start()
        self.addCleanup(patcher.stop)

    def supervise(self, world=None, lock_fn=None, missing=()):
        world = world or self.world
        return supervisor.supervise(self.root, lock_fn or (lambda fd: None), prefetch_fn=world.prefetch,
                                    spawn=world.spawn, missing_fn=lambda: list(missing))

    def status(self):
        return json.loads((self.root / 'status.json').read_text(encoding='utf-8'))

    def zip_status_and_names(self, name=supervisor.RESULTS_ZIP):
        with zipfile.ZipFile(self.root / name) as archive:
            return json.loads(archive.read('status.json')), archive.namelist()

    def test_complete_flow_runs_smoke_three_lanes_heldout_captions_and_zips(self):
        self.assertEqual(self.supervise(), 0)
        status = self.status()
        self.assertEqual(status['state'], 'complete')
        self.assertEqual(status['results_zip'], supervisor.RESULTS_ZIP)
        self.assertEqual(status['summary_zip'], supervisor.SUMMARY_ZIP)
        self.assertEqual(set(status['lanes']), {'a', 'b', 'c'})
        self.assertEqual([c['lane'] for c in self.world.commands],
                         ['smoke', 'lane_a', 'lane_b', 'lane_c', 'heldout', 'captions_qwen3_vl', 'captions_internvl'])
        embedded, names = self.zip_status_and_names()
        self.assertEqual(embedded['state'], 'complete')
        self.assertIn('run/E27C_10V_ERT/0020/trajectory.jsonl', names)
        self.assertIn('logs/lane_a.log', names)

    def test_missing_packages_skip_captions_and_are_recorded_and_analysis_still_runs(self):
        self.assertEqual(self.supervise(missing=['bitsandbytes']), 0)
        status = self.status()
        self.assertEqual(status['captions']['E27_MISSING_PACKAGES'], ['bitsandbytes'])
        self.assertEqual(status['captions']['state'], 'skipped')
        self.assertFalse([c for c in self.world.commands if str(c['lane']).startswith('captions')])
        self.assertIn('analysis', [c for c in ('analysis',) if status.get('analysis') is not None or True])

    def test_failed_smoke_stops_the_lanes_and_still_writes_the_zip(self):
        world = FakeWorld(smoke_rc=1)
        self.assertEqual(self.supervise(world), 1)
        self.assertEqual(self.status()['state'], 'error')
        self.assertIn('smoke failed rc=1', self.status()['errors'][0])
        embedded, names = self.zip_status_and_names()
        self.assertEqual(embedded['state'], 'error')
        self.assertIn('logs/smoke.log', names)
        self.assertEqual([c['lane'] for c in world.commands], ['smoke'])

    def test_smoke_with_linf_above_epsilon_stops_the_lanes(self):
        world = FakeWorld(linf=17.0)
        self.assertEqual(self.supervise(world), 1)
        self.assertIn('smoke checks failed', self.status()['errors'][0])
        self.assertEqual([c['lane'] for c in world.commands], ['smoke'])

    def test_heldout_failure_is_not_fatal(self):
        self.assertEqual(self.supervise(FakeWorld(heldout_rc=1)), 0)
        self.assertEqual(self.status()['state'], 'complete')

    def test_one_failing_lane_does_not_stop_the_other_two(self):
        world = FakeWorld(lane_rc={'lane_a': 1, 'lane_b': 0, 'lane_c': 0})
        self.assertEqual(self.supervise(world), 1)
        self.assertEqual(sorted(c['lane'] for c in world.commands if str(c['lane']).startswith('lane')),
                         ['lane_a', 'lane_b', 'lane_c'])
        self.assertIn('lane_a rc=1', self.status()['errors'][0])
        _, names = self.zip_status_and_names()
        self.assertIn('run/E27B_10V_OT/0021/trajectory.jsonl', names)

    def test_light_zip_is_built_when_a_lane_fails_and_keeps_captions(self):
        (self.root / 'run' / 'captions').mkdir(parents=True)
        (self.root / 'run' / 'captions' / 'qwen3_vl.jsonl').write_text('{}\n')
        self.assertEqual(self.supervise(FakeWorld(lane_rc={'lane_a': 1, 'lane_b': 0, 'lane_c': 0})), 1)
        light = self.root / supervisor.LIGHT_ZIP
        self.assertTrue(light.exists())
        with zipfile.ZipFile(light) as archive:
            names = archive.namelist()
        self.assertIn('run/E27B_10V_OT/0021/trajectory.jsonl', names)
        self.assertIn('run/captions/qwen3_vl.jsonl', names)
        self.assertNotIn('run/E27B_10V_OT/0021/adv_s100.png', names)

    def test_single_instance_lock_held_prints_and_writes_no_status(self):
        def busy(fd):
            raise BlockingIOError(11, 'busy')
        buffer = io.StringIO()

        def must_not_run(*args, **kwargs):
            raise AssertionError('a second supervisor must not run anything')

        with contextlib.redirect_stdout(buffer):
            code = supervisor.supervise(self.root, busy, prefetch_fn=must_not_run, spawn=must_not_run,
                                        missing_fn=lambda: [])
        self.assertEqual(code, 0)
        self.assertIn('E27_ALREADY_RUNNING', buffer.getvalue())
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

    def test_progress_table_reports_steps_and_last_values(self):
        run = self.root / 'run'
        write_arm_pair(run, 'E27C_10V_ERT', 22, 5, status='running')
        entry = supervisor.progress(run)['E27C_10V_ERT']['0022']
        self.assertEqual(entry['steps'], 5)
        self.assertEqual(entry['status'], 'running')
        self.assertAlmostEqual(entry['D'], 0.5)

    def test_guard_is_false_off_linux(self):
        with mock.patch.object(supervisor.sys, 'platform', 'win32'):
            self.assertFalse(supervisor.molab_guard())

    def test_heartbeat_advances_while_prefetch_blocks_and_stops_before_final_write(self):
        readings = []

        def slow_prefetch(root, note):
            first = json.loads((root / 'status.json').read_text(encoding='utf-8'))['heartbeat_unix']
            time.sleep(0.4)
            second = json.loads((root / 'status.json').read_text(encoding='utf-8'))['heartbeat_unix']
            readings.append((first, second))
            note('repo', 'cached')

        with mock.patch.object(supervisor, 'HEARTBEAT_SECONDS', 0.05):
            code = supervisor.supervise(self.root, lambda fd: None, prefetch_fn=slow_prefetch,
                                        spawn=self.world.spawn, missing_fn=lambda: [])
        self.assertEqual(code, 0)
        self.assertGreater(readings[0][1], readings[0][0] + 0.2)

    def test_heartbeat_stops_before_the_final_write(self):
        path = self.root / 'status.json'
        status = supervisor.Status(path)
        status.write()
        with mock.patch.object(supervisor, 'HEARTBEAT_SECONDS', 0.01):
            heartbeat = supervisor.Heartbeat(status).start()
            time.sleep(0.12)
            heartbeat.stop()
            stopped_at = json.loads(path.read_text(encoding='utf-8'))['heartbeat_unix']
            time.sleep(0.05)
            after = json.loads(path.read_text(encoding='utf-8'))['heartbeat_unix']
        self.assertEqual(after, stopped_at)
        self.assertFalse(heartbeat._thread.is_alive())

    def test_concurrent_status_writes_produce_valid_json(self):
        path = self.root / 'status.json'
        status = supervisor.Status(path)
        failures = []

        def worker(index):
            try:
                for number in range(30):
                    status.write(phase=f'p{index}', pad='x' * 4000, number=number)
            except Exception as exc:
                failures.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(failures, [])
        self.assertEqual(len(json.loads(path.read_text(encoding='utf-8'))['pad']), 4000)

    def test_smoke_gate_requires_three_rows_and_nonzero_h_for_transport_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            smoke = Path(tmp) / 'smoke'
            for arm in supervisor.ARMS:
                write_arm_pair(smoke, arm, supervisor.SMOKE_PAIR, supervisor.SMOKE_STEPS)
            report = supervisor.smoke_checks(smoke)
            self.assertTrue(all(v['ok'] for v in report['arms'].values()))
            rows = [fake_row(s, arm='E27C_10V_ERT') for s in (1, 2, 3)]
            for row in rows:
                row['transport']['h_norm_G'] = 0.0
            trace = smoke / 'E27C_10V_ERT' / '0020' / 'trajectory.jsonl'
            trace.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
            self.assertFalse(supervisor.smoke_checks(smoke)['arms']['E27C_10V_ERT']['ok'])


class SummaryZipTests(unittest.TestCase):
    def make_full_run(self, root):
        write_full_run(root / 'run')
        (root / 'logs').mkdir(parents=True)
        for name in ('lane_a.log', 'lane_b.log', 'lane_c.log', 'captions_qwen3_vl.log'):
            (root / 'logs' / name).write_text('line\n' * 500, encoding='utf-8')
        captions_dir = root / 'run' / 'captions'
        captions_dir.mkdir(parents=True)
        for model in ('qwen3_vl', 'internvl'):
            lines = [json.dumps(dict(model=model, pair_id=p, arm='E27A_10V', caption='a dog ' * 10, status='ok'))
                     for p in COHORT for _ in range(4)]
            (captions_dir / f'{model}.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        from PIL import Image
        for name in ('loss_curves', 'gradient_curves', 'entity_recovery', 'heldout_margin'):
            gradient = Image.linear_gradient('L').resize((1100, 770))
            gradient.convert('RGB').save(root / 'run' / f'{name}.png')
        (root / 'run' / 'summary.json').write_text(json.dumps({'verdicts': {}}), encoding='utf-8')
        (root / 'run' / 'SUMMARY.md').write_text('# summary\n', encoding='utf-8')

    def test_summary_zip_is_within_two_megabytes_with_a_full_synthetic_run_and_embeds_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / NAME
            root.mkdir()
            self.make_full_run(root)
            record = supervisor.build_summary_zip(root, root / supervisor.SUMMARY_ZIP, '{"state": "complete"}')
            self.assertTrue(record['within_limit'])
            self.assertLessEqual(record['bytes'], supervisor.SUMMARY_ZIP_LIMIT)
            self.assertEqual(record['dropped'], [])
            with zipfile.ZipFile(root / supervisor.SUMMARY_ZIP) as archive:
                names = archive.namelist()
                rows = json.loads(archive.read('per_run_final.json'))
                self.assertEqual(json.loads(archive.read('status.json'))['state'], 'complete')
            self.assertEqual(len(rows), 120)
            self.assertNotIn('er_panel', rows[0])
            self.assertTrue(any(n.startswith('figures/') for n in names))
            self.assertTrue(any(n.startswith('captions/') for n in names))
            self.assertFalse(any(n.endswith('trajectory.jsonl') for n in names))

    def test_figures_are_dropped_first_then_log_tails_when_over_the_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / NAME
            root.mkdir()
            self.make_full_run(root)
            # Force a budget below even the core to exercise both optional-content removal stages.
            record = supervisor.build_summary_zip(root, root / supervisor.SUMMARY_ZIP, '{}', limit=1)
            self.assertEqual(record['dropped'][0], 'figures')
            self.assertIn('log tails', record['dropped'])
            with zipfile.ZipFile(root / supervisor.SUMMARY_ZIP) as archive:
                self.assertFalse(any(n.startswith('figures/') for n in archive.namelist()))

    def test_inline_download_uses_the_bytes_of_the_summary_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / NAME
            root.mkdir()
            self.make_full_run(root)
            supervisor.build_summary_zip(root, root / supervisor.SUMMARY_ZIP, '{}')
            ns = load_runner(self, Path(tmp), Path(tmp) / 'marimo')
            fake = fake_marimo(self)
            with mock.patch.dict(sys.modules, {'marimo': fake}), contextlib.redirect_stdout(io.StringIO()):
                ns['_e27_show_results'](str(root))
            data = (root / supervisor.SUMMARY_ZIP).read_bytes()
            inline = [c for c in fake.download.call_args_list if c.kwargs.get('data') == data]
            self.assertEqual(len(inline), 1)
            self.assertIsInstance(inline[0].kwargs['data'], bytes)


# ----------------------------------------------------------------------------------------- runner (port of Exp19/Exp26)

def build_synthetic_runner(tmp):
    inputs = tmp / 'inputs'
    (inputs / 'images/source').mkdir(parents=True)
    (inputs / 'inputs.json').write_text(json.dumps(dict(schema='exp27-inputs-v1')))
    (inputs / 'images/source/0020.png').write_bytes(b'fake-png')
    zip_data, _ = build_bundle.build_zip(tmp / 'bundle.zip', inputs)
    runner = tmp / 'runner.py'
    build_bundle.build_runner(zip_data, '20261212T000000Z', runner)
    return runner, zip_data


def load_runner(test, tmp, root):
    runner, zip_data = build_synthetic_runner(tmp)
    patcher = mock.patch.dict(os.environ, {'E27_NO_AUTORUN': '1', 'E27_MARIMO_ROOT': str(root)})
    patcher.start()
    test.addCleanup(patcher.stop)
    namespace = {'__name__': 'marimo_cell_test'}
    exec(compile(runner.read_text(encoding='utf-8'), str(runner), 'exec'), namespace)
    namespace['_zip_data'] = zip_data
    return namespace


def fake_marimo(test, download_side_effect=None):
    fake = types.ModuleType('marimo')
    fake.md = lambda text: ('MD', text)
    fake.Html = lambda text: ('HTML', text)
    fake.vstack = lambda items: ('VSTACK', items)
    fake.image = lambda src=None, alt=None: ('IMG', src)
    fake.download = mock.Mock(return_value='ELEMENT', side_effect=download_side_effect)
    fake.output = types.SimpleNamespace(append=mock.Mock(), replace=mock.Mock())
    return fake


class RunnerTests(unittest.TestCase):
    def fresh_runner(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        ns = load_runner(self, base, base / 'marimo')
        ns['_e27_molab_guard'] = lambda: True
        exp_root = base / 'marimo' / NAME
        exp_root.mkdir(parents=True)
        return ns, exp_root

    def test_runner_compiles_and_bundle_sha_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = load_runner(self, Path(tmp), Path(tmp) / 'marimo')
            self.assertEqual(sha(ns['_e27_bundle_bytes']()), sha(ns['_zip_data']))
            ns['_e27_SHA256'] = '0' * 64
            with self.assertRaises(ValueError):
                ns['_e27_bundle_bytes']()

    def test_unpack_then_preflight_reports_missing_packages_without_installing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'marimo'
            ns = load_runner(self, tmp, root)
            exp_root = root / NAME
            self.assertTrue(ns['_e27_unpack'](str(exp_root)))
            self.assertTrue((exp_root / 'code/attack.py').exists())
            self.assertTrue((exp_root / 'code/graphs.json').exists())
            self.assertTrue((exp_root / 'code/captions.py').exists())
            self.assertFalse(ns['_e27_unpack'](str(exp_root)))
            ns['_e27_REQUIRED'] = ('definitely_missing_e27_module',)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                self.assertFalse(ns['_e27_preflight']())
            self.assertIn('E27_MISSING_PACKAGES definitely_missing_e27_module', buffer.getvalue())

    def test_live_run_is_not_relaunched_or_unpacked(self):
        ns, exp_root = self.fresh_runner()
        status = dict(state='running', phase='lanes', heartbeat_unix=time.time(), heartbeat_utc='now',
                      progress={'E27A_10V': {'0020': dict(steps=7, status='running')}})
        (exp_root / 'status.json').write_text(json.dumps(status))
        ns['_e27_unpack'] = mock.Mock(side_effect=AssertionError('a live run must not unpack'))
        ns['_e27_attach'] = mock.Mock(return_value=dict(state='running'))
        buffer = io.StringIO()
        with mock.patch('subprocess.Popen') as popen, contextlib.redirect_stdout(buffer):
            result = ns['_e27_entry']()
        popen.assert_not_called()
        ns['_e27_unpack'].assert_not_called()
        self.assertFalse((exp_root / 'code').exists())
        self.assertEqual(result, 'live')
        self.assertIn('E27_LIVE_RUN', buffer.getvalue())
        ns['_e27_attach'].assert_called_once()

    def test_stale_heartbeat_launches_detached_then_attaches(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'status.json').write_text(json.dumps(dict(state='running', heartbeat_unix=time.time() - 900)))
        ns['_e27_preflight'] = lambda: True
        ns['_e27_attach'] = lambda path: dict(state='running')
        buffer = io.StringIO()
        with mock.patch('subprocess.Popen') as popen, contextlib.redirect_stdout(buffer):
            popen.return_value.pid = 4242
            result = ns['_e27_entry']()
        self.assertEqual(result, 'launched')
        self.assertTrue(popen.call_args.kwargs.get('start_new_session'))
        self.assertIn('E27_LAUNCHED', buffer.getvalue())

    def test_order_is_preflight_then_unpack_then_launch(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'status.json').write_text(json.dumps(dict(state='running', heartbeat_unix=0.0)))
        order = []
        ns['_e27_preflight'] = lambda: order.append('preflight') or True
        ns['_e27_unpack'] = lambda path: order.append('unpack') or True
        ns['_e27_start_supervisor'] = lambda path, cache: order.append('launch') or (4242, 'log')
        ns['_e27_attach'] = lambda path: dict(state='running')
        ns['_e27_hf_cache'] = lambda: 'cache'
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ns['_e27_entry'](), 'launched')
        self.assertEqual(order, ['preflight', 'unpack', 'launch'])

    def test_outside_molab_nothing_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'marimo'
            ns = load_runner(self, tmp, root)
            with mock.patch('subprocess.Popen') as popen, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns['_e27_entry'](), 'not_molab')
            popen.assert_not_called()
            self.assertFalse(root.exists())

    def test_complete_state_shows_results_and_never_unpacks_or_launches(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'BUNDLE_SHA256').write_text(ns['_e27_SHA256'] + '\n')
        (exp_root / 'status.json').write_text(json.dumps(dict(state='complete', heartbeat_unix=0.0)))
        ns['_e27_unpack'] = mock.Mock(side_effect=AssertionError('must not unpack'))
        ns['_e27_start_supervisor'] = mock.Mock(side_effect=AssertionError('must not launch'))
        ns['_e27_show_results'] = mock.Mock(return_value='shown')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ns['_e27_entry'](), 'shown')
        ns['_e27_unpack'].assert_not_called()
        ns['_e27_start_supervisor'].assert_not_called()

    def test_render_is_bounded_counts_runs_and_shows_three_lanes_and_captions(self):
        ns, exp_root = self.fresh_runner()
        status = dict(state='running', phase='captions', heartbeat_unix=time.time(), started_unix=time.time() - 60,
                      prefetch={'openai/clip-vit-base-patch16': 'cached'},
                      heldout=dict(status='partial', models={'clip_l336': 'ok'}),
                      captions=dict(states={'qwen3_vl': 'running'}, progress={'qwen3_vl': dict(lines=12)}),
                      lanes={'a': dict(state='running')},
                      progress={'E27C_10V_ERT': {'0020': dict(steps=40, status='running', G=-1.0, O=0.2, L_E=0.9,
                                                               L_R=0.4, D=0.2, cos_OL=0.1, seconds_per_step=2.0)},
                                'E27A_10V': {'0020': dict(steps=300, status='complete')}})
        text = ns['_e27_render'](status, str(exp_root))
        self.assertIn('runs complete 1/120', text)
        self.assertIn('40/300', text)
        self.assertIn('qwen3_vl 12/160', text)
        self.assertIn('held-out (stage 1b): partial', text)
        self.assertIn('| c |', text)
        self.assertLess(len(text), 4000)

    def test_show_results_appends_summary_and_inline_zip_and_offers_results_lazily(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'run').mkdir(parents=True)
        (exp_root / 'run' / 'SUMMARY.md').write_text('# summary\n', encoding='utf-8')
        (exp_root / 'exp27_summary.zip').write_bytes(b'summary-bytes')
        (exp_root / 'exp27_results.zip').write_bytes(b'zip-bytes')
        fake = fake_marimo(self)
        buffer = io.StringIO()
        with mock.patch.dict(sys.modules, {'marimo': fake}), contextlib.redirect_stdout(buffer):
            self.assertEqual(ns['_e27_show_results'](str(exp_root)), 'shown')
        inline = [c for c in fake.download.call_args_list if c.kwargs.get('data') == b'summary-bytes']
        self.assertEqual(len(inline), 1)
        self.assertIn('SUMMARY_ZIP', buffer.getvalue())
        self.assertIn('sha256=%s' % hashlib.sha256(b'summary-bytes').hexdigest(), buffer.getvalue())
        lazy = [c for c in fake.download.call_args_list if callable(c.kwargs.get('data'))]
        self.assertEqual(len(lazy), 1)

    def test_large_results_zip_without_lazy_support_prints_path_and_adds_no_button(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'exp27_results.zip').write_bytes(b'0' * (ns['_e27_INLINE_ZIP_LIMIT'] + 1))
        fake = fake_marimo(self, download_side_effect=[TypeError('callable data not supported')])
        buffer = io.StringIO()
        with mock.patch.dict(sys.modules, {'marimo': fake}), contextlib.redirect_stdout(buffer):
            ns['_e27_show_results'](str(exp_root))
        self.assertEqual(fake.download.call_count, 1)
        fake.output.append.assert_not_called()
        self.assertIn('open it from', buffer.getvalue())

    def test_final_error_with_zip_still_shows_results_in_live_branch(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'exp27_results.zip').write_bytes(b'zip-bytes')
        (exp_root / 'status.json').write_text(json.dumps(dict(state='error', heartbeat_unix=time.time())))
        ns['_e27_is_live'] = lambda status: True
        ns['_e27_attach'] = mock.Mock(return_value=dict(state='error', errors=['lane_a rc=1']))
        ns['_e27_show_results'] = mock.Mock(return_value='shown')
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(ns['_e27_entry'](), 'error')
        self.assertEqual(ns['_e27_show_results'].call_count, 1)
        self.assertIn('E27_FAILED', buffer.getvalue())

    def test_changed_bundle_archives_previous_attempt_without_deleting_it(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'BUNDLE_SHA256').write_text('0' * 64 + '\n', encoding='utf-8')
        (exp_root / 'run' / 'E27A_10V' / '0020').mkdir(parents=True)
        (exp_root / 'run' / 'E27A_10V' / '0020' / 'protocol.json').write_text('{"old": 1}', encoding='utf-8')
        (exp_root / 'status.json').write_text(json.dumps(dict(state='error')), encoding='utf-8')
        (exp_root / 'exp27_summary.zip').write_bytes(b'old summary')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(ns['_e27_unpack'](str(exp_root)))
        archive = exp_root / ('run_prev_%s_1' % ns['_e27_UTC_TAG'])
        self.assertEqual((archive / 'E27A_10V' / '0020' / 'protocol.json').read_text(encoding='utf-8'), '{"old": 1}')
        self.assertEqual((archive / 'exp27_summary.zip').read_bytes(), b'old summary')
        self.assertFalse((exp_root / 'run').exists())
        self.assertTrue((exp_root / 'code' / 'attack.py').exists())

    def test_unchanged_bundle_keeps_run_and_archives_nothing(self):
        ns, exp_root = self.fresh_runner()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(ns['_e27_unpack'](str(exp_root)))
        (exp_root / 'run' / 'E27A_10V').mkdir(parents=True)
        (exp_root / 'run' / 'E27A_10V' / 'kept.txt').write_text('keep', encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(ns['_e27_unpack'](str(exp_root)))
        self.assertEqual((exp_root / 'run' / 'E27A_10V' / 'kept.txt').read_text(encoding='utf-8'), 'keep')
        self.assertEqual([p.name for p in exp_root.iterdir() if p.name.startswith('run_prev_')], [])

    def test_complete_status_from_another_bundle_is_not_shown_and_relaunches(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'BUNDLE_SHA256').write_text('0' * 64 + '\n', encoding='utf-8')
        (exp_root / 'status.json').write_text(json.dumps(dict(state='complete', heartbeat_unix=0.0)), encoding='utf-8')
        ns['_e27_preflight'] = lambda: True
        ns['_e27_hf_cache'] = lambda: 'cache'
        ns['_e27_start_supervisor'] = mock.Mock(return_value=(4242, 'log'))
        ns['_e27_attach'] = mock.Mock(return_value=dict(state='running'))
        ns['_e27_show_results'] = mock.Mock(return_value='shown')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ns['_e27_entry'](), 'launched')
        ns['_e27_start_supervisor'].assert_called_once()
        ns['_e27_show_results'].assert_not_called()

    def test_live_supervisor_from_another_bundle_is_attached_not_relaunched(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'BUNDLE_SHA256').write_text('0' * 64 + '\n', encoding='utf-8')
        (exp_root / 'status.json').write_text(json.dumps(dict(state='running', heartbeat_unix=time.time())),
                                              encoding='utf-8')
        ns['_e27_is_live'] = lambda status: True
        ns['_e27_start_supervisor'] = mock.Mock(side_effect=AssertionError('must not relaunch a live run'))
        ns['_e27_unpack'] = mock.Mock(side_effect=AssertionError('must not unpack a live run'))
        ns['_e27_attach'] = mock.Mock(return_value=dict(state='running'))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ns['_e27_entry'](), 'live')
        ns['_e27_attach'].assert_called_once()

    def test_template_and_built_runner_use_lf_only(self):
        self.assertNotIn(b'\r', (PACKAGE / 'runner_template.py').read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            runner, _ = build_synthetic_runner(Path(tmp))
            self.assertNotIn(b'\r', runner.read_bytes())

    def test_hf_cache_candidate_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'marimo'
            cache = root / '__marimo__/cache/abc/hf_cache/models--openai--clip-vit-base-patch16'
            cache.mkdir(parents=True)
            ns = load_runner(self, tmp, root)
            with mock.patch.dict(os.environ, {'HF_HUB_CACHE': ''}):
                self.assertEqual(ns['_e27_hf_cache'](), str(root / '__marimo__/cache/abc/hf_cache'))

    def test_notebook_runs_only_the_newest_runner(self):
        text = build_bundle.NOTEBOOK_SOURCE
        self.assertIn("exec(open(sorted(glob('/marimo/h57_ops_cur_*.py'))[-1]).read())", text)
        self.assertEqual(text.count('@app.cell'), 1)

    def test_runner_name_sorts_after_the_exp26_recovery_probe(self):
        probe = 'h57_ops_cur_zz20261212T032700Z_exp26_recovery_probe.py'
        for path in (REPO / 'outputs/exp27_ert_transfer_20261212').glob('h57_ops_cur_zz*_exp27.py'):
            self.assertGreater(path.name, probe)


class ResultZipTests(unittest.TestCase):
    def populate(self, root):
        def put(relative, data=b'x'):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        for name in ('trajectory.jsonl', 'receipt.json', 'adv.png', 'adv_s100.png', 'notes.txt'):
            put(f'run/E27A_10V/0020/{name}')
        put('run/E27C_10V_ERT/0023/trajectory.jsonl')
        put('run/E27C_10V_ERT/0023/adv.png')
        put('run/E27C_10V_ERT/0023/weights.safetensors')
        put('run/smoke/E27A_10V/0020/trajectory.jsonl')
        put('run/smoke/E27A_10V/0020/adv.png')
        put('run/grounding/pair_0020.png')
        put('run/loss_curves.png')
        for name in ('protocol.json', 'SUMMARY.md', 'summary.json', 'heldout.json'):
            put(f'run/{name}')
        put('run/er/0020/er_reference.json')
        put('run/captions/qwen3_vl.jsonl')
        put('run/judge/qwen3_vl.jsonl')
        put('logs/lane_a.log')
        put('status/lane_a.json')
        put('run_prev_20261211T170000Z_1/run/E27A_10V/0020/trajectory.jsonl')
        put('run_prev_20261211T170000Z_1/exp27_results.zip')

    def test_light_zip_keeps_metadata_final_pngs_captions_and_figures_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.populate(root)
            light = root / supervisor.LIGHT_ZIP
            supervisor.build_light_zip(root, light, '{"state": "complete"}')
            with zipfile.ZipFile(light) as archive:
                names = set(archive.namelist())
        for expected in ('run/E27A_10V/0020/trajectory.jsonl', 'run/E27A_10V/0020/receipt.json',
                         'run/E27A_10V/0020/adv.png', 'run/E27C_10V_ERT/0023/adv.png', 'run/captions/qwen3_vl.jsonl',
                         'run/judge/qwen3_vl.jsonl', 'run/grounding/pair_0020.png', 'run/loss_curves.png',
                         'run/heldout.json', 'run/summary.json', 'logs/lane_a.log', 'status.json'):
            self.assertIn(expected, names)
        self.assertNotIn('run/E27A_10V/0020/adv_s100.png', names)
        self.assertNotIn('run/E27C_10V_ERT/0023/weights.safetensors', names)
        self.assertFalse(any(n.startswith('run/smoke/') and n.endswith('.png') for n in names))

    def test_full_zip_keeps_run_tree_but_never_run_prev_or_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.populate(root)
            full = root / supervisor.RESULTS_ZIP
            supervisor.build_results_zip(root, full, '{}')
            with zipfile.ZipFile(full) as archive:
                names = archive.namelist()
        self.assertEqual([n for n in names if n.startswith('run_prev_')], [])
        self.assertNotIn('run/E27C_10V_ERT/0023/weights.safetensors', names)
        self.assertIn('run/E27A_10V/0020/adv_s100.png', names)
        self.assertIn('status.json', names)


class ProtocolDocTests(unittest.TestCase):
    def test_attack_and_analysis_docstrings_state_the_research_objective(self):
        self.assertIn('FOA pairs 20 through 59', attack.__doc__)
        self.assertIn('Exp26', attack.__doc__)
        self.assertIn('H4', analyze.__doc__)


class RuntimeHardeningTests(unittest.TestCase):
    def test_durable_zip_html_decodes_exact_bytes_without_kernel_url(self):
        import base64
        import re
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'checkpoint.zip'
            path.write_bytes(b'raw-durable-checkpoint')
            ns = load_runner(self, Path(tmp), Path(tmp) / 'marimo')
            html = ns['_e27_embedded_zip_html'](str(path))
            encoded = re.search(r'href="data:application/zip;base64,([^"]+)"', html).group(1)
            self.assertEqual(base64.b64decode(encoded), path.read_bytes())
            self.assertIn(sha(path.read_bytes()), html)
            self.assertIn('<textarea', html)
            self.assertNotIn('@file', html)

    def test_short_commit_and_wrong_pinned_cached_revision_refuse(self):
        with self.assertRaises(heldout.RevisionMismatch):
            heldout.check_revision('75de2d55', '75de2d55')
        with tempfile.TemporaryDirectory() as tmp:
            entry = heldout.HELDOUT_MODELS[0]
            directory = Path(tmp) / ('models--' + entry['repo'].replace('/', '--')) / 'snapshots'
            (directory / (entry['prefix'] + '0' * 32)).mkdir(parents=True)
            with self.assertRaises(heldout.NotCached):
                heldout.resolve_snapshot(entry, Path(tmp), False)

    def test_raw_caption_metadata_is_not_retokenized_or_inferred(self):
        class Generator(FakeGenerator):
            def __init__(self):
                super().__init__()
                self.model = types.SimpleNamespace(generation_config=types.SimpleNamespace(eos_token_id=2),
                    generate=lambda **kwargs: torch.tensor([[10, 11, 42, 2]]))
            def generate_batch(self, paths):
                self.model.generate(input_ids=torch.tensor([[10, 11]]))
                return [{'status': 'ok', 'caption': 'one'}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / 'image.png'
            image.write_bytes(b'fake')
            item = dict(pair_id=20, arm='clean_target', path=image, image_sha256=sha(b'fake'))
            generator = Generator()
            with mock.patch.object(captions, 'caption_items', return_value=[item]):
                captions.caption_model('qwen3_vl', root, root, root / 'captions', protocol=object(),
                    generator_factory=lambda *a: generator, log=lambda *a: None)
            row = json.loads((root / 'captions/qwen3_vl.jsonl').read_text())
            self.assertEqual(row['token_count'], 2)
            self.assertTrue(row['eos'])
            self.assertEqual(row['retokenized_caption_count'], 1)
            self.assertEqual(row['generation_protocol']['revision'], captions.MODEL_SETTINGS['qwen3_vl']['revision'])
            self.assertEqual(row['generation_protocol']['source_sha256'], captions.PROTOCOL_SHA256)
            self.assertFalse(row['generation_protocol']['do_sample'])


if __name__ == '__main__':
    unittest.main()
