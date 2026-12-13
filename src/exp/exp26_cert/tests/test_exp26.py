"""Exp26 CPU tests with a tiny randomly initialised CLIP built in memory. No weights, no network, no CUDA, no real runs.

Run from the repository root:
    python -m unittest discover -s src/exp/exp26_cert/tests -p "test_*.py" -v
The runner is exec'd only with E26_NO_AUTORUN=1, Popen is mocked and the attach loop is patched out.
"""
import argparse
import contextlib
import hashlib
import inspect
import io
import json
import math
import os
import random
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

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
REPO = PACKAGE.parents[2]
ORIGINAL = REPO / 'src/exp/exp15_18_support_optimization'
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

import attack  # noqa: E402
import analyze  # noqa: E402
import build_bundle  # noqa: E402
import heldout  # noqa: E402
import supervisor  # noqa: E402
import transport as T  # noqa: E402
from core import unit, orthogonal_source  # noqa: E402
from surrogates26 import Surrogate26  # noqa: E402

NAME = 'exp26_cert_20261212'
DIM = 16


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


def make_context(models, pair=0, seed=1):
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
    def test_first_five_gains_and_view_zero_rectangle_equal_exp16(self):
        rng = random.Random(attack.ladder().step_seed(0, 7, 'photo'))
        exp16 = [[rng.uniform(.5, 1.5) for _ in range(3)] for _ in range(5)]  # Exp16's loop, as in its attack.py
        gains = attack.photo_gains(0, 7)
        self.assertEqual(len(gains), 10)
        self.assertEqual(gains[:5], exp16)
        self.assertEqual(attack.adv_rects(0, 7)[0], attack.ladder().crop_rectangle(0, 7, 'adv'))
        self.assertEqual(attack.target_rects(0, 7)[0], attack.ladder().crop_rectangle(0, 7, 'target'))

    def test_ten_distinct_adversarial_rectangles_and_scales(self):
        rects = attack.adv_rects(10, 3)
        self.assertEqual(len(set(rects)), 10)
        self.assertEqual(attack.SCALES, (.25, .5, 1., 2., 4., .25, .5, 1., 2., 4.))

    def test_views_and_rectangles_do_not_depend_on_the_arm(self):
        self.assertNotIn('arm', inspect.signature(attack.build_views).parameters)
        self.assertNotIn('arm', inspect.signature(attack.adv_rects).parameters)
        first = attack.adv_rects(0, 5)
        attack.photo_gains(18, 2)  # interleaved calls for other pairs and steps must not move the stream
        attack.target_rects(12, 9)
        self.assertEqual(attack.adv_rects(0, 5), first)
        models = tiny_models(1)
        context, source, _target = make_context(models)
        delta = torch.zeros_like(source)
        views_a = attack.build_views(source, delta, 0, 5)
        views_b = attack.build_views(source, delta, 0, 5)
        self.assertTrue(torch.equal(views_a, views_b))
        self.assertEqual(tuple(views_a.shape), (10, 3, 224, 224))

    def test_projection_keeps_epsilon_and_valid_domain(self):
        source = torch.tensor([[[[0., 128., 255.]]]])
        delta = torch.zeros_like(source)
        after = attack.project_update(source, delta, torch.tensor([[[[1., -1., 1.]]]]))
        self.assertTrue(bool(((source + after) >= 0).all() and ((source + after) <= 255).all()))
        self.assertTrue(bool(after.abs().max() <= 1.0 + 1e-9))
        big = attack.project_update(source, torch.full_like(source, 15.), torch.full_like(source, -5.))
        self.assertLessEqual(float(big.abs().max()), 16.0)


# ----------------------------------------------------------------------------------------- base loss and hook

class BaseLossTests(unittest.TestCase):
    def test_arm_a_logged_losses_equal_a_direct_computation(self):
        models = tiny_models(3)
        context, source, target = make_context(models)
        with tempfile.TemporaryDirectory() as tmp:
            attack.attack_pair(models, context, args_for(1, diagnostics=False), 0, Path(tmp), 'E26A_10V')
            row = json.loads((Path(tmp) / 'trajectory.jsonl').read_text().splitlines()[0])
        rects = attack.target_rects(0, 0)
        target_views = torch.cat([attack.crop(target, r) for r in rects])
        g_total, o_total = 0.0, 0.0
        with torch.no_grad():
            for index, model in enumerate(models):
                fused = unit(.6 * model.encode(target_views).global_ + .4 * context['text_target'][index])
                target_vector = unit(fused.mean(0))
                direction = orthogonal_source(context['models'][index]['source_fused'], target_vector, epsilon=1e-4)
                views = attack.build_views(source, torch.zeros_like(source), 0, 0)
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
        self.assertEqual(tuple(encoded.patches.shape), (2, 49, 32))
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
        dense = surrogate.dense(encoded.full)
        self.assertEqual(tuple(dense.shape), (2, 49, DIM))


# ----------------------------------------------------------------------------------------- transport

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
        plan_cost = float((plan * cost).sum())
        best = min(sum(float(cost[0, i, p[i]]) for i in range(3)) / 3
                   for p in __import__('itertools').permutations(range(3)))
        self.assertLess(abs(plan_cost - best), 0.02)
        self.assertLess(float((plan.sum(2) - 1 / 3).abs().max()), 1e-3)

    def test_extreme_costs_stay_finite(self):
        cost = torch.rand(1, 8, 3, dtype=torch.float64) * 1e4
        plan = T.sinkhorn(cost, torch.tensor([.5, .3, .2], dtype=torch.float64), T.PATCH_EXPONENT_CERT)
        self.assertTrue(bool(torch.isfinite(plan).all()))
        self.assertLess(float((plan.sum(1) - torch.tensor([.5, .3, .2], dtype=torch.float64)).abs().max()), 1e-5)

    def test_penalty_is_nonnegative_and_mean_one_per_view(self):
        generator = torch.Generator().manual_seed(3)
        kg = torch.rand(2, 6, 3, generator=generator) * 2 - 1
        ko = torch.rand(2, 6, 3, generator=generator) * 2 - 1
        penalty = T.conflict_penalty(kg, ko)
        self.assertTrue(bool((penalty >= 0).all()))
        self.assertTrue(bool(torch.allclose(penalty.flatten(1).mean(1), torch.ones(2), atol=1e-4)))


class KappaTests(unittest.TestCase):
    def test_kappa_matches_naive_tangent_cosine(self):
        generator = torch.Generator().manual_seed(7)
        a = T.unit(torch.randn(2, 5, 6, generator=generator, dtype=torch.float64))   # unit in float64
        z = T.unit(torch.randn(3, 6, generator=generator, dtype=torch.float64))
        h = torch.randn(2, 5, 6, generator=generator, dtype=torch.float64)
        kappa = T.kappa_matrix(a, z, h)
        for v in range(2):
            for i in range(5):
                for k in range(3):
                    d = z[k] - (a[v, i] @ z[k]) * a[v, i]
                    naive = float(d @ (-h[v, i]) / (d.norm() * h[v, i].norm()))
                    self.assertAlmostEqual(float(kappa[v, i, k]), naive, places=9)

    def test_conflict_penalty_moves_mass_away_from_a_node_the_gradient_opposes(self):
        generator = torch.Generator().manual_seed(11)
        a = T.unit(torch.randn(1, 4, 8, generator=generator, dtype=torch.float64))
        z = T.unit(torch.randn(2, 8, generator=generator, dtype=torch.float64))
        mass = torch.tensor([.5, .5], dtype=torch.float64)
        base = T.feature_cost(a, z)
        tangent = z[1] - (a @ z[1])[..., None] * a                  # direction from each patch towards node 1
        sign = torch.tensor([1., 1., -1., -1.], dtype=torch.float64)[None, :, None]
        h = sign * tangent     # patches 0, 1: moving to node 1 raises the O loss; patches 2, 3: it lowers it
        kappa = T.kappa_matrix(a, z, h)
        self.assertLess(float(kappa[0, :2, 1].max()), -0.99)
        self.assertGreater(float(kappa[0, 2:, 1].min()), 0.99)
        penalty = T.conflict_penalty(kappa, kappa)
        plan_c = T.sinkhorn(base, mass, T.PATCH_EXPONENT_CERT)
        plan_d = T.sinkhorn(base + T.CONFLICT_COST * penalty, mass, T.PATCH_EXPONENT_CERT)
        self.assertLess(float(plan_d[0, :2, 1].sum()), float(plan_c[0, :2, 1].sum()))

    def test_logging_kappa_does_not_change_the_arm_c_plan(self):
        models = tiny_models(2)
        context, source, _target = make_context(models)
        views = attack.build_views(source, torch.zeros_like(source), 0, 0)
        with torch.no_grad():
            encoded = [m.encode(views) for m in models]
            a_list = [T.unit(e.patches - context['models'][i]['entity'].centre) for i, e in enumerate(encoded)]
            h_g = [torch.randn_like(e.patches) for e in encoded]
            h_o = [torch.randn_like(e.patches) for e in encoded]
            plans_before = []
            for index, model in enumerate(models):
                item = context['models'][index]
                positions = T.view_positions(T.patch_positions(item['side']), attack.adv_rects(0, 0))
                plans_before.append(T.solve_plan(a_list[index], positions, item['entity'],
                                                 patch_exponent=T.PATCH_EXPONENT_CERT, relation=True))
            plans, _nodes, logs = attack.transport_for_arm('ert', models, context, a_list, 0, 0, h_g, h_o)
            self.assertIn('conflict_mass_G', logs)
            for before, after in zip(plans_before, plans):
                self.assertTrue(torch.allclose(before, after, atol=1e-7))


class RelationTests(unittest.TestCase):
    def test_relative_position_cost_picks_the_correctly_arranged_patch(self):
        pos = T.patch_positions(4)[None]                       # 16 patch centres, row-major, 0.125 .. 0.875
        plan = torch.zeros(1, 16, 2)
        plan[0, 0, 0] = 1.0                                    # entity 0 sits on patch 0, barycentre pos[0]
        plan[0, 5, 1] = 1.0
        q = torch.tensor([[0.2, 0.2], [0.8, 0.8]])             # entity positions (y, x)
        rel = T.relation_cost(plan, pos, q, [[1], [0]], 2)
        predicted = pos[0, 0] + (q[1] - q[0])                  # where entity 1 should sit: (0.725, 0.725)
        expected = int(((pos[0] - predicted) ** 2).sum(-1).argmin())
        self.assertEqual(expected, 10)                         # row 2, column 2
        self.assertEqual(int(rel[0, :, 1].argmin()), expected)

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


class StructureTests(unittest.TestCase):
    def test_structure_weights_mass_and_scene_nodes(self):
        generator = torch.Generator().manual_seed(4)
        tokens_t = torch.randn(16, 8, generator=generator)
        tokens_s = torch.randn(16, 8, generator=generator)
        dense = unit(torch.randn(16, DIM, generator=generator))
        entity_text = unit(torch.randn(2, DIM, generator=generator))
        background = unit(torch.randn(DIM, generator=generator))
        structure = T.build_structure(tokens_t, tokens_s, dense, entity_text, background, 4,
                                      [(1, 0)])
        self.assertEqual(tuple(structure.z.shape), (6, 8))
        self.assertAlmostEqual(float(structure.mass.sum()), 1.0, places=6)
        self.assertTrue(bool(torch.allclose(structure.weights.sum(0), torch.ones(2), atol=1e-5)))
        self.assertEqual(structure.neighbours, [[1], [0]])
        kmeans_a = T.spherical_kmeans(unit(tokens_t - structure.centre), k=4)
        kmeans_b = T.spherical_kmeans(unit(tokens_t - structure.centre), k=4)
        self.assertTrue(torch.equal(kmeans_a, kmeans_b))
        self.assertTrue(bool(torch.allclose(kmeans_a.norm(dim=-1), torch.ones(4, dtype=kmeans_a.dtype), atol=1e-6)))


class LocalTests(unittest.TestCase):
    def test_local_strength_is_point_three_of_the_base_norm(self):
        generator = torch.Generator().manual_seed(8)
        base = torch.randn(3, 4, 5, generator=generator)
        local = torch.randn(3, 4, 5, generator=generator)
        mixed = attack.local_mix(base, local)
        self.assertAlmostEqual(float((mixed - base).norm()), 0.3 * float(base.norm()), places=4)
        self.assertTrue(torch.equal(attack.local_mix(base, torch.zeros_like(local)), base))


# ----------------------------------------------------------------------------------------- end to end (fakes)

class EndToEndTests(unittest.TestCase):
    def test_three_steps_four_arms_all_fields_finite_and_bounded(self):
        models = tiny_models(3)
        context, source, _target = make_context(models)
        for arm in attack.ARMS:
            with tempfile.TemporaryDirectory() as tmp:
                result = attack.attack_pair(models, context, args_for(3), 0, Path(tmp), arm)
                rows = [json.loads(line) for line in (Path(tmp) / 'trajectory.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows), 3, arm)
                for row in rows:
                    self.assertEqual(set(row), set(attack.ROW_FIELDS))
                    for key in ('G', 'O', 'D', 'linf', 'rms'):
                        self.assertTrue(math.isfinite(row[key]), (arm, key))
                    if arm == 'E26A_10V':
                        self.assertIsNone(row['transport'])
                        self.assertIsNone(row['L_E'])
                    else:
                        self.assertTrue(math.isfinite(row['L_E']))
                        self.assertTrue(math.isfinite(row['transport']['entropy']))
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
                result = attack.attack_pair(models, context, args_for(3, diagnostics), 0, Path(tmp), 'E26D_10V_CERT')
                digests.append(result['adv_sha256'])
        self.assertEqual(digests[0], digests[1])


class ProtocolAndInputTests(unittest.TestCase):
    def test_protocol_and_fingerprint_do_not_list_pairs_lanes_or_arms(self):
        args = argparse.Namespace(steps=300)
        protocol = attack.build_protocol(args, 'a' * 64)
        for forbidden in ('pairs', 'lane', 'arms', 'pair_ids'):
            self.assertNotIn(forbidden, protocol)
        self.assertEqual(protocol['weights'].split()[0], 'uniform')
        self.assertEqual(sorted(protocol['arm_definitions']), sorted(attack.ARM_SPECS))

    def test_graphs_match_the_frozen_specification(self):
        graphs = attack.load_graphs()
        self.assertEqual(sorted(graphs['pairs'], key=int), [str(p) for p in range(20)])
        expected = {'0': 2, '10': 3, '11': 3, '12': 3, '18': 2}
        for pid, count in expected.items():
            entry = graphs['pairs'][pid]
            self.assertEqual(len(entry['entities']), count)
            for first, second, _relation in entry['edges']:
                self.assertTrue(0 <= first < count and 0 <= second < count and first != second)
        self.assertEqual(graphs['pairs']['0']['edges'], [[1, 0, 'in the mouth of']])

    def test_copied_base_files_are_byte_identical(self):
        for name in build_bundle.COPIED:
            self.assertEqual((PACKAGE / name).read_bytes(), (ORIGINAL / name).read_bytes(), name)

    def test_load_inputs_checks_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'images/source').mkdir(parents=True)
            (tmp / 'images/target').mkdir(parents=True)
            document = dict(schema='exp26-inputs-v1', pairs={'0': dict(source=dict(png='images/source/0000.png',
                                                                                    png_sha256='0' * 64),
                                                                        target=dict(png='images/target/0000.png',
                                                                                    png_sha256='0' * 64))})
            (tmp / 'inputs.json').write_text(json.dumps(document))
            (tmp / 'images/source/0000.png').write_bytes(b'x')
            (tmp / 'images/target/0000.png').write_bytes(b'y')
            with self.assertRaises(ValueError):
                attack.load_inputs(tmp, [0])


# ----------------------------------------------------------------------------------------- analysis

def fake_metrics(distance, cos_ol, entity, edge, has_final=True):
    return dict(has_final=has_final, steps_done=300, D=distance, D250=distance + 0.001, G=-1.0, O=0.2, L_E=0.9,
                L_R=0.5, rms=10.0, linf=8.0, cos_OL_window=cos_ol, cos_GO_window=0.0, cos_GL_window=0.0,
                conflict_G_window=0.2, conflict_O_window=0.2, entropy_window=3.0, D_rise_fraction_late=0.4,
                loss_gain_late=0.01, er_entity=entity, er_edge=edge, views_series=[], series={},
                receipt_status='complete')


REF_ER = {'source': dict(entity_cos=[0.0, 0.0], edge_cos=[0.0]), 'target': dict(entity_cos=[1.0, 1.0],
                                                                                edge_cos=[1.0]),
          'exp16': dict(entity_cos=[0.5, 0.5], edge_cos=[0.5])}


def analysis_fixture(ten_view_offset=0.0, pairs=tuple(range(20)), cert_bonus=0.1, distance_offset=0.0):
    data = {arm: {} for arm in analyze.ARMS}
    reference, er_refs = {}, {}
    for pid in pairs:
        reference[pid] = {'300': dict(D=0.5)}
        er_refs[pid] = REF_ER
        data[analyze.TEN_VIEW][pid] = fake_metrics(0.5 + ten_view_offset, 0.1, [0.4, 0.4], [0.4])
        data[analyze.OT_ARM][pid] = fake_metrics(0.5, 0.1, [0.4, 0.4], [0.4])
        data[analyze.ERT_ARM][pid] = fake_metrics(0.5, 0.15, [0.5, 0.5], [0.5])
        data[analyze.CERT_ARM][pid] = fake_metrics(0.5 + distance_offset, 0.1 + cert_bonus,
                                                   [0.4 + 0.1 + 0.3, 0.8], [0.4 + 0.1 + 0.3])
    return data, reference, er_refs


class AnalysisTests(unittest.TestCase):
    def test_h1_boundaries(self):
        for offset, expected in ((-0.005, 'PASS'), (0.005, 'FAIL'), (0.0, 'UNCLEAR')):
            data, reference, er_refs = analysis_fixture(ten_view_offset=offset)
            verdict = analyze.verdicts(data, reference, er_refs)['H1']['verdict']
            self.assertEqual(verdict, expected, offset)

    def test_h2_and_h3_pass_on_a_clear_synthetic_case(self):
        data, reference, er_refs = analysis_fixture()
        result = analyze.verdicts(data, reference, er_refs)
        self.assertEqual(result['H2']['verdict'], 'PASS')
        self.assertEqual(result['H3']['verdict'], 'PASS')

    def test_h2_fails_when_cert_is_not_above_ot(self):
        data, reference, er_refs = analysis_fixture(cert_bonus=-0.02)
        self.assertEqual(analyze.verdicts(data, reference, er_refs)['H2']['verdict'], 'FAIL')

    def test_h3_fails_when_cert_does_not_recover_entities(self):
        data, reference, er_refs = analysis_fixture()
        for pid in analyze.PAIRS:
            data[analyze.CERT_ARM][pid]['er_entity'] = [0.1, 0.1]
        self.assertEqual(analyze.verdicts(data, reference, er_refs)['H3']['verdict'], 'FAIL')

    def test_run_analysis_writes_summary_files_and_flags_missing_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp) / 'run'
            for arm in analyze.ARMS:
                for pid in analyze.PAIRS:
                    write_arm_pair(run_root, arm, pid, analyze.FINAL_STEP)
            for pid in analyze.PAIRS:
                directory = run_root / 'er' / f'{pid:04d}'
                directory.mkdir(parents=True)
                (directory / 'er_reference.json').write_text(json.dumps(REF_ER), encoding='utf-8')
            summary, _figures = analyze.run_analysis(run_root)
            self.assertTrue((run_root / 'SUMMARY.md').exists())
            self.assertTrue((run_root / 'summary.json').exists())
            self.assertEqual(summary['missing_runs'], [])
            # All traces are complete, but no inputs/E16 reference was supplied: H1 remains provisional.
            self.assertTrue(summary['provisional'])
            self.assertTrue(summary['verdicts']['H1']['provisional'])
            for name in ('trajectory.jsonl', 'receipt.json'):
                (run_root / 'E26A_10V' / '0012' / name).unlink()
            write_arm_pair(run_root, 'E26B_10V_OT', 11, 100, status='running')
            summary, _figures = analyze.run_analysis(run_root)
            self.assertIn({'arm': 'E26A_10V', 'pair_id': 12, 'reason': 'no trajectory/receipt'},
                          summary['missing_runs'])
            self.assertTrue(summary['provisional'])
            self.assertIn({'arm': 'E26B_10V_OT', 'pair_id': 11, 'steps_done': 100}, summary['unfinished_runs'])

    def test_partial_data_is_provisional_and_missing_is_reported(self):
        data, reference, er_refs = analysis_fixture(pairs=(0, 10))
        result = analyze.verdicts(data, reference, er_refs)
        self.assertEqual(result['H1']['n'], 2)
        self.assertEqual(result['H1']['verdict'], 'UNCLEAR')
        self.assertEqual(result['H1']['interval']['label'], 'n=2')
        summary = dict(run_root='x', missing_runs=[dict(arm='E26A_10V', pair_id=11, reason='none')],
                       unfinished_runs=[], provisional=True, means=analyze.arm_means(data, (0, 10)),
                       convergence={arm: dict(converged=None) for arm in analyze.ARMS}, verdicts=result,
                       exp16_D300={}, heldout=None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'SUMMARY.md'
            analyze.write_markdown(summary, data, er_refs, path)
            text = path.read_text(encoding='utf-8')
        self.assertIn('Quyết định', text)
        self.assertIn('tạm thời', text)
        self.assertIn('thiếu', text)

    def test_recovery_null_below_minimum_denominator(self):
        values, mean = analyze.recovery([0.3, 0.9], [0.0, 0.0], [0.04, 1.0])
        self.assertIsNone(values[0])
        self.assertAlmostEqual(mean, 0.9)


# ----------------------------------------------------------------------------------------- held-out readout

class HeldoutTests(unittest.TestCase):
    def test_missing_cache_reports_not_cached_and_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'inputs/images/source').mkdir(parents=True)
            code = heldout.main(['--run-root', str(tmp / 'run'), '--inputs-dir', str(tmp / 'inputs'),
                                 '--cache', str(tmp / 'empty_cache')])
            self.assertEqual(code, 0)
            result = json.loads((tmp / 'run/heldout.json').read_text())
            self.assertEqual(result['status'], 'not_cached')
            self.assertEqual({m['status'] for m in result['models'].values()}, {'not_cached'})


# ----------------------------------------------------------------------------------------- supervisor (fakes)

def fake_row(step, d=0.5, linf=8.0, arm='E26A_10V'):
    row = dict(step=step, G=-1.0, O=0.5, L_E=0.4 if arm != 'E26A_10V' else None,
               L_R=0.2 if arm != 'E26A_10V' else None, L=0.5 if arm != 'E26A_10V' else None, D=d, linf=linf,
               rms=10.0, rms_corner16=10.0, frac_ge15=0.1, cos_GO=0.4, cos_GL=0.1, cos_OL=0.2, cos_baseL=0.3,
               path_efficiency_25=0.2 if step % 25 == 0 else None, updated_fraction=0.9,
               sign_flip_fraction=0.3, elapsed_seconds=float(step),
               er_panel=dict(entity_cos=[0.4, 0.4], edge_cos=[0.4]), views_diagnostic=None,
               transport=None)
    if arm != 'E26A_10V':
        row['transport'] = dict(entropy=3.0, conflict_mass_G=0.2, conflict_mass_O=0.2, h_norm_G=0.1, h_norm_O=0.1)
    return row


def write_arm_pair(run_root, arm, pair, steps, linf=8.0, status='complete'):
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

    def __init__(self, smoke_rc=0, lane_rc=None, fail_prefetch=False, heldout_rc=0, linf=8.0):
        self.smoke_rc = smoke_rc
        self.lane_rc = lane_rc or {'lane_a': 0, 'lane_b': 0}
        self.fail_prefetch = fail_prefetch
        self.heldout_rc = heldout_rc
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
        if command[1].endswith('heldout.py'):
            self.commands.append(dict(lane='heldout', pairs=[]))
            run_root = Path(option(command[1:], '--run-root'))
            if self.heldout_rc == 0:
                run_root.mkdir(parents=True, exist_ok=True)
                (run_root / 'heldout.json').write_text(json.dumps(dict(status='not_cached', models={}, rows=[])))
            return FakeProcess(self.heldout_rc, self.next_pid)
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

    def supervise(self, world=None, lock_fn=None):
        world = world or self.world
        return supervisor.supervise(self.root, lock_fn or (lambda fd: None), prefetch_fn=world.prefetch,
                                    spawn=world.spawn)

    def status(self):
        return json.loads((self.root / 'status.json').read_text(encoding='utf-8'))

    def zip_status_and_names(self):
        with zipfile.ZipFile(self.root / 'exp26_results.zip') as archive:
            return json.loads(archive.read('status.json')), archive.namelist()

    def test_complete_flow_zips_final_status_and_records_prefetch_and_lanes(self):
        code = self.supervise()
        self.assertEqual(code, 0)
        status = self.status()
        self.assertEqual(status['state'], 'complete')
        self.assertEqual(status['results_zip'], 'exp26_results.zip')
        self.assertEqual(set(status['lanes']), {'a', 'b'})
        self.assertEqual(status['prefetch']['openai/clip-vit-base-patch16'], 'cached')
        embedded, names = self.zip_status_and_names()
        self.assertEqual(embedded['state'], 'complete')
        self.assertIn('run/E26D_10V_CERT/0000/trajectory.jsonl', names)
        self.assertIn('logs/lane_a.log', names)
        self.assertEqual([c['lane'] for c in self.world.commands], ['smoke', 'lane_a', 'lane_b', 'heldout'])

    def test_failed_smoke_still_yields_zip_with_the_error_and_no_lanes(self):
        world = FakeWorld(smoke_rc=1)
        code = self.supervise(world)
        self.assertEqual(code, 1)
        self.assertEqual(self.status()['state'], 'error')
        self.assertIn('smoke failed rc=1', self.status()['errors'][0])
        embedded, names = self.zip_status_and_names()
        self.assertEqual(embedded['state'], 'error')
        self.assertIn('logs/smoke.log', names)
        self.assertEqual([c['lane'] for c in world.commands], ['smoke'])

    def test_smoke_with_a_wrong_row_count_stops_the_lanes(self):
        world = FakeWorld(linf=17.0)
        code = self.supervise(world)
        self.assertEqual(code, 1)
        self.assertIn('smoke checks failed', self.status()['errors'][0])
        self.assertEqual([c['lane'] for c in world.commands], ['smoke'])

    def test_run_root_exists_before_a_failure_and_zip_still_written(self):
        world = FakeWorld(fail_prefetch=True)
        code = self.supervise(world)
        self.assertEqual(code, 1)
        self.assertTrue((self.root / 'run').is_dir())
        embedded, names = self.zip_status_and_names()
        self.assertEqual(embedded['state'], 'error')
        self.assertIn('fake prefetch failure', embedded['errors'][0])

    def test_heldout_failure_is_not_fatal(self):
        code = self.supervise(FakeWorld(heldout_rc=1))
        self.assertEqual(code, 0)
        self.assertEqual(self.status()['state'], 'complete')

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
        self.assertFalse((self.root / 'exp26_results.zip').exists())

    def test_lane_failure_does_not_stop_the_other_lane(self):
        world = FakeWorld(lane_rc={'lane_a': 1, 'lane_b': 0})
        code = self.supervise(world)
        self.assertEqual(code, 1)
        self.assertEqual(sorted(c['lane'] for c in world.commands if c['lane'].startswith('lane')),
                         ['lane_a', 'lane_b'])
        self.assertIn('lane_a rc=1', self.status()['errors'][0])
        _, names = self.zip_status_and_names()
        self.assertIn('run/E26B_10V_OT/0001/trajectory.jsonl', names)

    def test_light_zip_is_built_when_a_lane_fails(self):
        code = self.supervise(FakeWorld(lane_rc={'lane_a': 1, 'lane_b': 0}))
        self.assertEqual(code, 1)
        light = self.root / supervisor.LIGHT_ZIP
        self.assertTrue(light.exists())
        with zipfile.ZipFile(light) as archive:
            names = archive.namelist()
        self.assertIn('run/E26B_10V_OT/0001/trajectory.jsonl', names)
        self.assertIn('status.json', names)
        self.assertEqual(self.status()['results_light_zip'], supervisor.LIGHT_ZIP)

    def test_heartbeat_advances_while_prefetch_blocks(self):
        readings = []

        def slow_prefetch(root, note):
            first = json.loads((root / 'status.json').read_text(encoding='utf-8'))['heartbeat_unix']
            time.sleep(0.4)
            second = json.loads((root / 'status.json').read_text(encoding='utf-8'))['heartbeat_unix']
            readings.append((first, second))
            note('repo', 'cached')

        with mock.patch.object(supervisor, 'HEARTBEAT_SECONDS', 0.05):
            code = supervisor.supervise(self.root, lambda fd: None, prefetch_fn=slow_prefetch,
                                        spawn=self.world.spawn)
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
        self.assertIn('E26_ALREADY_RUNNING', buffer.getvalue())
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
        write_arm_pair(run, 'E26D_10V_CERT', 10, 5, status='running')
        table = supervisor.progress(run)
        entry = table['E26D_10V_CERT']['0010']
        self.assertEqual(entry['steps'], 5)
        self.assertEqual(entry['status'], 'running')
        self.assertAlmostEqual(entry['D'], 0.5)

    def test_guard_is_false_off_linux(self):
        with mock.patch.object(supervisor.sys, 'platform', 'win32'):
            self.assertFalse(supervisor.molab_guard())

    def test_heartbeat_stops_before_final_write(self):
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


class SmokeGateTests(unittest.TestCase):
    def test_smoke_gate_requires_three_rows_and_nonzero_h_for_arm_d(self):
        with tempfile.TemporaryDirectory() as tmp:
            smoke = Path(tmp) / 'smoke'
            for arm in supervisor.ARMS:
                write_arm_pair(smoke, arm, 0, supervisor.SMOKE_STEPS)
            report = supervisor.smoke_checks(smoke)
            self.assertTrue(all(v['ok'] for v in report['arms'].values()))
            write_arm_pair(smoke, 'E26D_10V_CERT', 0, 1)
            self.assertFalse(supervisor.smoke_checks(smoke)['arms']['E26D_10V_CERT']['ok'])

    def test_smoke_gate_rejects_zero_h_in_arm_d(self):
        with tempfile.TemporaryDirectory() as tmp:
            smoke = Path(tmp) / 'smoke'
            for arm in supervisor.ARMS:
                write_arm_pair(smoke, arm, 0, supervisor.SMOKE_STEPS)
            rows = [fake_row(s, arm='E26D_10V_CERT') for s in (1, 2, 3)]
            for row in rows:
                row['transport']['h_norm_G'] = 0.0
            trace = smoke / 'E26D_10V_CERT' / '0000' / 'trajectory.jsonl'
            trace.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
            self.assertFalse(supervisor.smoke_checks(smoke)['arms']['E26D_10V_CERT']['ok'])


# ----------------------------------------------------------------------------------------- runner (port of Exp19)

def build_synthetic_runner(tmp):
    inputs = tmp / 'inputs'
    (inputs / 'images/source').mkdir(parents=True)
    (inputs / 'inputs.json').write_text(json.dumps(dict(schema='exp26-inputs-v1')))
    (inputs / 'images/source/0000.png').write_bytes(b'fake-png')
    zip_data, _ = build_bundle.build_zip(tmp / 'bundle.zip', inputs)
    runner = tmp / 'runner.py'
    build_bundle.build_runner(zip_data, '20261212T000000Z', runner)
    return runner, zip_data


def load_runner(test, tmp, root):
    runner, zip_data = build_synthetic_runner(tmp)
    patcher = mock.patch.dict(os.environ, {'E26_NO_AUTORUN': '1', 'E26_MARIMO_ROOT': str(root)})
    patcher.start()
    test.addCleanup(patcher.stop)
    namespace = {'__name__': 'marimo_cell_test'}
    exec(compile(runner.read_text(encoding='utf-8'), str(runner), 'exec'), namespace)
    namespace['_zip_data'] = zip_data
    return namespace


class RunnerTests(unittest.TestCase):
    def test_runner_compiles_and_bundle_sha_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ns = load_runner(self, tmp, tmp / 'marimo')
            self.assertEqual(sha(ns['_e26_bundle_bytes']()), sha(ns['_zip_data']))
            ns['_e26_SHA256'] = '0' * 64
            with self.assertRaises(ValueError):
                ns['_e26_bundle_bytes']()

    def test_unpack_then_preflight_reports_missing_packages_without_installing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'marimo'
            ns = load_runner(self, tmp, root)
            exp_root = root / NAME
            self.assertTrue(ns['_e26_unpack'](str(exp_root)))
            self.assertTrue((exp_root / 'code/attack.py').exists())
            self.assertTrue((exp_root / 'code/graphs.json').exists())
            self.assertFalse(ns['_e26_unpack'](str(exp_root)))
            ns['_e26_REQUIRED'] = ('definitely_missing_e26_module',)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                self.assertFalse(ns['_e26_preflight']())
            self.assertIn('E26_MISSING_PACKAGES definitely_missing_e26_module', buffer.getvalue())

    def test_live_run_is_not_relaunched_or_unpacked(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'marimo'
            ns = load_runner(self, tmp, root)
            exp_root = root / NAME
            exp_root.mkdir(parents=True)
            status = dict(state='running', phase='lanes', heartbeat_unix=time.time(), heartbeat_utc='now',
                          progress={'E26A_10V': {'0000': dict(steps=7, status='running')}})
            (exp_root / 'status.json').write_text(json.dumps(status))
            ns['_e26_molab_guard'] = lambda: True
            ns['_e26_unpack'] = mock.Mock(side_effect=AssertionError('a live run must not unpack'))
            ns['_e26_attach'] = mock.Mock(return_value=dict(state='running'))
            buffer = io.StringIO()
            with mock.patch('subprocess.Popen') as popen, contextlib.redirect_stdout(buffer):
                result = ns['_e26_entry']()
            popen.assert_not_called()
            ns['_e26_unpack'].assert_not_called()
            self.assertFalse((exp_root / 'code').exists())
            self.assertEqual(result, 'live')
            self.assertIn('E26_LIVE_RUN', buffer.getvalue())
            ns['_e26_attach'].assert_called_once()

    def test_stale_heartbeat_launches_detached_then_attaches(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'marimo'
            ns = load_runner(self, tmp, root)
            exp_root = root / NAME
            exp_root.mkdir(parents=True)
            (exp_root / 'status.json').write_text(json.dumps(dict(state='running', heartbeat_unix=time.time() - 900)))
            ns['_e26_molab_guard'] = lambda: True
            ns['_e26_preflight'] = lambda: True
            ns['_e26_attach'] = lambda path: dict(state='running')
            buffer = io.StringIO()
            with mock.patch('subprocess.Popen') as popen, contextlib.redirect_stdout(buffer):
                popen.return_value.pid = 4242
                result = ns['_e26_entry']()
            self.assertEqual(result, 'launched')
            self.assertTrue(popen.call_args.kwargs.get('start_new_session'))
            self.assertIn('E26_LAUNCHED', buffer.getvalue())

    def test_order_is_preflight_then_unpack_then_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'marimo'
            ns = load_runner(self, tmp, root)
            ns['_e26_molab_guard'] = lambda: True
            exp_root = root / NAME
            exp_root.mkdir(parents=True)
            (exp_root / 'status.json').write_text(json.dumps(dict(state='running', heartbeat_unix=0.0)))
            order = []
            ns['_e26_preflight'] = lambda: order.append('preflight') or True
            ns['_e26_unpack'] = lambda path: order.append('unpack') or True
            ns['_e26_start_supervisor'] = lambda path, cache: order.append('launch') or (4242, 'log')
            ns['_e26_attach'] = lambda path: dict(state='running')
            ns['_e26_hf_cache'] = lambda: 'cache'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns['_e26_entry'](), 'launched')
            self.assertEqual(order, ['preflight', 'unpack', 'launch'])

    def test_outside_molab_nothing_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'marimo'
            ns = load_runner(self, tmp, root)
            with mock.patch('subprocess.Popen') as popen, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns['_e26_entry'](), 'not_molab')
            popen.assert_not_called()
            self.assertFalse(root.exists())

    def test_complete_state_shows_results_and_never_unpacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'marimo'
            ns = load_runner(self, tmp, root)
            ns['_e26_molab_guard'] = lambda: True
            ns['_e26_unpack'] = mock.Mock(side_effect=AssertionError('must not unpack'))
            exp_root = root / NAME
            exp_root.mkdir(parents=True)
            (exp_root / 'BUNDLE_SHA256').write_text(ns['_e26_SHA256'] + '\n')  # same bundle: its status may be shown
            (exp_root / 'status.json').write_text(json.dumps(dict(state='complete', heartbeat_unix=0.0)))
            ns['_e26_show_results'] = mock.Mock(return_value='shown')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns['_e26_entry'](), 'shown')
            ns['_e26_unpack'].assert_not_called()

    def test_render_is_bounded_and_counts_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = load_runner(self, Path(tmp), Path(tmp) / 'marimo')
            status = dict(state='running', phase='lanes', heartbeat_unix=time.time(), started_unix=time.time() - 60,
                          prefetch={'openai/clip-vit-base-patch16': 'cached'},
                          lanes={'a': dict(state='running', pairs=[0, 11, 18])},
                          progress={'E26D_10V_CERT': {'0000': dict(steps=40, status='running', G=-1.0, O=0.2,
                                                               L_E=0.9, L_R=0.4, D=0.2, cos_OL=0.1,
                                                               seconds_per_step=2.0)},
                                    'E26A_10V': {'0000': dict(steps=300, status='complete')}})
            text = ns['_e26_render'](status, str(Path(tmp) / 'x'))
            self.assertIn('runs complete 1/80', text)
            self.assertIn('40/300', text)
            self.assertLess(len(text), 4000)

    def test_show_results_appends_summary_and_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ns = load_runner(self, tmp, tmp / 'marimo')
            exp_root = tmp / 'marimo' / NAME
            (exp_root / 'run').mkdir(parents=True)
            (exp_root / 'run' / 'SUMMARY.md').write_text('# summary\n', encoding='utf-8')
            (exp_root / 'exp26_results.zip').write_bytes(b'zip-bytes')
            fake = types.ModuleType('marimo')
            fake.md = lambda text: ('MD', text)
            fake.image = lambda src=None, alt=None: ('IMG', src)
            fake.download = mock.Mock(return_value='ELEMENT')
            fake.output = types.SimpleNamespace(append=mock.Mock(), replace=mock.Mock())
            with mock.patch.dict(sys.modules, {'marimo': fake}), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ns['_e26_show_results'](str(exp_root)), 'shown')
            fake.output.append.assert_any_call('ELEMENT')
            fake.download.assert_called_once()

    def error_runner(self, with_zip):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        ns = load_runner(self, base, base / 'marimo')
        ns['_e26_molab_guard'] = lambda: True
        exp_root = base / 'marimo' / NAME
        exp_root.mkdir(parents=True)
        if with_zip:
            (exp_root / 'exp26_results.zip').write_bytes(b'zip-bytes')
        ns['_e26_show_results'] = mock.Mock(return_value='shown')
        return ns, exp_root

    def test_final_error_with_zip_still_shows_results_in_live_branch(self):
        ns, exp_root = self.error_runner(with_zip=True)
        (exp_root / 'status.json').write_text(json.dumps(dict(state='error', heartbeat_unix=time.time())))
        ns['_e26_is_live'] = lambda status: True          # stands in for a live lane process
        ns['_e26_attach'] = mock.Mock(return_value=dict(state='error', errors=['lane_a rc=1']))
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(ns['_e26_entry'](), 'error')
        self.assertEqual(ns['_e26_show_results'].call_count, 1)
        self.assertIn('E26_FAILED', buffer.getvalue())
        self.assertIn('lane_a rc=1', buffer.getvalue())

    def test_final_error_with_zip_still_shows_results_in_launched_branch(self):
        ns, exp_root = self.error_runner(with_zip=True)
        (exp_root / 'status.json').write_text(json.dumps(dict(state='running', heartbeat_unix=0.0)))
        ns['_e26_is_live'] = lambda status: False
        ns['_e26_preflight'] = lambda: True
        ns['_e26_unpack'] = lambda path: True
        ns['_e26_hf_cache'] = lambda: 'cache'
        ns['_e26_start_supervisor'] = lambda path, cache: (4242, 'log')
        ns['_e26_attach'] = mock.Mock(return_value=dict(state='error', errors=['smoke failed rc=1']))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ns['_e26_entry'](), 'error')
        self.assertEqual(ns['_e26_show_results'].call_count, 1)

    def test_final_error_without_zip_does_not_show_results(self):
        ns, exp_root = self.error_runner(with_zip=False)
        (exp_root / 'status.json').write_text(json.dumps(dict(state='running', heartbeat_unix=0.0)))
        ns['_e26_is_live'] = lambda status: False
        ns['_e26_preflight'] = lambda: True
        ns['_e26_unpack'] = lambda path: True
        ns['_e26_hf_cache'] = lambda: 'cache'
        ns['_e26_start_supervisor'] = lambda path, cache: (4242, 'log')
        ns['_e26_attach'] = mock.Mock(return_value=dict(state='error', errors=['zip failed']))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ns['_e26_entry'](), 'error')
        self.assertEqual(ns['_e26_show_results'].call_count, 0)

    def test_render_tail_shows_smoke_and_supervisor_lines_only_before_lanes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ns = load_runner(self, tmp, tmp / 'marimo')
            exp_root = tmp / 'exp'
            (exp_root / 'logs').mkdir(parents=True)
            (exp_root / 'logs' / 'smoke.log').write_text(''.join('smoke line %d\n' % i for i in range(1, 6)))
            (exp_root / 'logs' / 'supervisor_20261211T174025Z.log').write_text(
                ''.join('sup line %d\n' % i for i in range(1, 6)))
            for phase in ('prefetch', 'smoke'):
                text = ns['_e26_render']({'phase': phase, 'state': 'running'}, str(exp_root))
                for expected in ('smoke line 3', 'smoke line 5', 'sup line 3', 'sup line 5'):
                    self.assertIn(expected, text, phase)
                for hidden in ('smoke line 2', 'sup line 2'):
                    self.assertNotIn(hidden, text, phase)
            text = ns['_e26_render']({'phase': 'lanes', 'state': 'running'}, str(exp_root))
            self.assertNotIn('smoke line', text)
            self.assertNotIn('sup line', text)

    def fresh_runner(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        ns = load_runner(self, base, base / 'marimo')
        ns['_e26_molab_guard'] = lambda: True
        exp_root = base / 'marimo' / NAME
        exp_root.mkdir(parents=True)
        return ns, exp_root

    def test_changed_bundle_archives_previous_attempt_without_deleting_it(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'BUNDLE_SHA256').write_text('0' * 64 + '\n', encoding='utf-8')
        (exp_root / 'run' / 'E26A_10V' / '0000').mkdir(parents=True)
        (exp_root / 'run' / 'E26A_10V' / '0000' / 'protocol.json').write_text('{"old": 1}', encoding='utf-8')
        (exp_root / 'logs').mkdir()
        (exp_root / 'logs' / 'smoke.log').write_text('crashed smoke\n', encoding='utf-8')
        (exp_root / 'status.json').write_text(json.dumps(dict(state='error')), encoding='utf-8')
        (exp_root / 'exp26_results.zip').write_bytes(b'old zip')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(ns['_e26_unpack'](str(exp_root)))
        archive = exp_root / ('run_prev_%s_1' % ns['_e26_UTC_TAG'])
        self.assertEqual((archive / 'E26A_10V' / '0000' / 'protocol.json').read_text(encoding='utf-8'), '{"old": 1}')
        self.assertEqual((archive / 'logs' / 'smoke.log').read_text(encoding='utf-8'), 'crashed smoke\n')
        self.assertTrue((archive / 'status.json').exists())
        self.assertEqual((archive / 'exp26_results.zip').read_bytes(), b'old zip')
        self.assertFalse((exp_root / 'run').exists())
        self.assertEqual((exp_root / 'BUNDLE_SHA256').read_text(encoding='utf-8').strip(), ns['_e26_SHA256'])
        self.assertTrue((exp_root / 'code' / 'attack.py').exists())

    def test_unchanged_bundle_keeps_run_and_archives_nothing(self):
        ns, exp_root = self.fresh_runner()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(ns['_e26_unpack'](str(exp_root)))
        (exp_root / 'run' / 'E26A_10V').mkdir(parents=True)
        (exp_root / 'run' / 'E26A_10V' / 'kept.txt').write_text('keep', encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(ns['_e26_unpack'](str(exp_root)))
        self.assertEqual((exp_root / 'run' / 'E26A_10V' / 'kept.txt').read_text(encoding='utf-8'), 'keep')
        self.assertEqual([p.name for p in exp_root.iterdir() if p.name.startswith('run_prev_')], [])

    def test_missing_marker_with_run_dir_is_archived(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'run' / 'E26A_10V').mkdir(parents=True)
        (exp_root / 'run' / 'E26A_10V' / 'trajectory.jsonl').write_text('{}\n', encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(ns['_e26_unpack'](str(exp_root)))
        archived = exp_root / ('run_prev_%s_1' % ns['_e26_UTC_TAG']) / 'E26A_10V' / 'trajectory.jsonl'
        self.assertTrue(archived.exists())

    def test_complete_status_from_another_bundle_is_not_shown_and_relaunches(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'BUNDLE_SHA256').write_text('0' * 64 + '\n', encoding='utf-8')
        (exp_root / 'status.json').write_text(json.dumps(dict(state='complete', heartbeat_unix=0.0)), encoding='utf-8')
        ns['_e26_is_live'] = lambda status: False
        ns['_e26_preflight'] = lambda: True
        ns['_e26_hf_cache'] = lambda: 'cache'
        ns['_e26_start_supervisor'] = mock.Mock(return_value=(4242, 'log'))
        ns['_e26_attach'] = mock.Mock(return_value=dict(state='running'))
        ns['_e26_show_results'] = mock.Mock(return_value='shown')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ns['_e26_entry'](), 'launched')
        ns['_e26_start_supervisor'].assert_called_once()
        ns['_e26_show_results'].assert_not_called()
        self.assertTrue((exp_root / ('run_prev_%s_1' % ns['_e26_UTC_TAG']) / 'status.json').exists())

    def test_complete_status_for_same_bundle_is_shown_without_launch(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'BUNDLE_SHA256').write_text(ns['_e26_SHA256'] + '\n', encoding='utf-8')
        (exp_root / 'status.json').write_text(json.dumps(dict(state='complete', heartbeat_unix=0.0)), encoding='utf-8')
        ns['_e26_is_live'] = lambda status: False
        ns['_e26_show_results'] = mock.Mock(return_value='shown')
        ns['_e26_start_supervisor'] = mock.Mock(side_effect=AssertionError('must not launch'))
        ns['_e26_unpack'] = mock.Mock(side_effect=AssertionError('must not unpack'))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ns['_e26_entry'](), 'shown')
        ns['_e26_show_results'].assert_called_once()

    def test_live_supervisor_from_another_bundle_is_attached_not_relaunched(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'BUNDLE_SHA256').write_text('0' * 64 + '\n', encoding='utf-8')
        (exp_root / 'status.json').write_text(json.dumps(dict(state='running', heartbeat_unix=time.time())),
                                              encoding='utf-8')
        ns['_e26_is_live'] = lambda status: True
        ns['_e26_start_supervisor'] = mock.Mock(side_effect=AssertionError('must not relaunch a live run'))
        ns['_e26_unpack'] = mock.Mock(side_effect=AssertionError('must not unpack a live run'))
        ns['_e26_attach'] = mock.Mock(return_value=dict(state='running'))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ns['_e26_entry'](), 'live')
        ns['_e26_attach'].assert_called_once()

    def fake_marimo(self, download_side_effect=None):
        fake = types.ModuleType('marimo')
        fake.md = lambda text: ('MD', text)
        fake.image = lambda src=None, alt=None: ('IMG', src)
        fake.download = mock.Mock(return_value='ELEMENT', side_effect=download_side_effect)
        fake.output = types.SimpleNamespace(append=mock.Mock(), replace=mock.Mock())
        return fake

    def test_show_results_offers_both_zips_lazily_with_path_size_and_sha(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'exp26_results.zip').write_bytes(b'zip-bytes')
        (exp_root / 'exp26_results_light.zip').write_bytes(b'light')
        fake = self.fake_marimo()
        buffer = io.StringIO()
        with mock.patch.dict(sys.modules, {'marimo': fake}), contextlib.redirect_stdout(buffer):
            self.assertEqual(ns['_e26_show_results'](str(exp_root)), 'shown')
        self.assertEqual(fake.download.call_count, 2)
        for call in fake.download.call_args_list:
            self.assertTrue(callable(call.kwargs['data']))
        self.assertIn('bytes=9 sha256=%s' % hashlib.sha256(b'zip-bytes').hexdigest(), buffer.getvalue())
        self.assertEqual(fake.output.append.call_count, 2)

    def test_show_results_falls_back_to_inline_bytes_only_when_small(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'exp26_results.zip').write_bytes(b'zip-bytes')
        fake = self.fake_marimo(download_side_effect=[TypeError('callable data not supported'), 'INLINE'])
        with mock.patch.dict(sys.modules, {'marimo': fake}), contextlib.redirect_stdout(io.StringIO()):
            ns['_e26_show_results'](str(exp_root))
        self.assertEqual(fake.download.call_count, 2)
        self.assertTrue(callable(fake.download.call_args_list[0].kwargs['data']))
        self.assertEqual(fake.download.call_args_list[1].kwargs['data'], b'zip-bytes')
        fake.output.append.assert_called_once_with('INLINE')

    def test_large_zip_without_lazy_support_prints_path_and_adds_no_button(self):
        ns, exp_root = self.fresh_runner()
        (exp_root / 'exp26_results.zip').write_bytes(b'0' * (ns['_e26_INLINE_ZIP_LIMIT'] + 1))
        fake = self.fake_marimo(download_side_effect=[TypeError('callable data not supported')])
        buffer = io.StringIO()
        with mock.patch.dict(sys.modules, {'marimo': fake}), contextlib.redirect_stdout(buffer):
            ns['_e26_show_results'](str(exp_root))
        self.assertEqual(fake.download.call_count, 1)
        fake.output.append.assert_not_called()
        self.assertIn('open it from', buffer.getvalue())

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
                self.assertEqual(ns['_e26_hf_cache'](), str(root / '__marimo__/cache/abc/hf_cache'))


class ResultZipTests(unittest.TestCase):
    def populate(self, root):
        def put(relative, data=b'x'):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        for name in ('trajectory.jsonl', 'receipt.json', 'adv.png', 'adv_s100.png', 'adv_s200.png', 'notes.txt'):
            put(f'run/E26A_10V/0000/{name}')
        put('run/E26D_10V_CERT/0010/trajectory.jsonl')
        put('run/E26D_10V_CERT/0010/adv.png')
        put('run/E26D_10V_CERT/0010/weights.safetensors')
        put('run/smoke/E26A_10V/0000/trajectory.jsonl')
        put('run/smoke/E26A_10V/0000/adv.png')
        put('run/grounding/pair_0000.png')
        for name in ('protocol.json', 'SUMMARY.md', 'summary.json', 'heldout.json'):
            put(f'run/{name}')
        put('run/er/0000/er_reference.json')
        put('logs/lane_a.log')
        put('status/lane_a.json')
        put('run_prev_20261211T170000Z_1/run/E26A_10V/0000/trajectory.jsonl')
        put('run_prev_20261211T170000Z_1/exp26_results.zip')

    def test_light_zip_keeps_metadata_final_pngs_and_grounding_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.populate(root)
            light = root / supervisor.LIGHT_ZIP
            supervisor.build_light_zip(root, light, '{"state": "complete"}')
            with zipfile.ZipFile(light) as archive:
                names = set(archive.namelist())
        self.assertEqual(names, {
            'run/E26A_10V/0000/trajectory.jsonl', 'run/E26A_10V/0000/receipt.json', 'run/E26A_10V/0000/adv.png',
            'run/E26D_10V_CERT/0010/trajectory.jsonl', 'run/E26D_10V_CERT/0010/adv.png',
            'run/smoke/E26A_10V/0000/trajectory.jsonl', 'run/grounding/pair_0000.png',
            'run/protocol.json', 'run/SUMMARY.md', 'run/summary.json', 'run/heldout.json',
            'run/er/0000/er_reference.json', 'logs/lane_a.log', 'status/lane_a.json', 'status.json'})

    def test_full_zip_keeps_run_tree_but_never_run_prev_or_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.populate(root)
            full = root / supervisor.RESULTS_ZIP
            supervisor.build_results_zip(root, full, '{}')
            with zipfile.ZipFile(full) as archive:
                names = archive.namelist()
        self.assertEqual([n for n in names if n.startswith('run_prev_')], [])
        self.assertNotIn('run/E26D_10V_CERT/0010/weights.safetensors', names)
        self.assertIn('run/E26A_10V/0000/adv_s100.png', names)
        self.assertIn('run/E26A_10V/0000/notes.txt', names)
        self.assertIn('status.json', names)


class NotebookTests(unittest.TestCase):
    def test_notebook_runs_only_the_newest_runner(self):
        text = build_bundle.NOTEBOOK_SOURCE
        self.assertIn("exec(open(sorted(glob('/marimo/h57_ops_cur_*.py'))[-1]).read())", text)
        self.assertEqual(text.count('@app.cell'), 1)


class Cohort20RegressionTests(unittest.TestCase):
    def test_null_or_missing_pairs_never_reduce_fixed_sixteen_pair_gate(self):
        data, reference, er_refs = analysis_fixture(pairs=tuple(range(15)))
        result = analyze.verdicts(data, reference, er_refs)
        self.assertEqual(result['H2']['required_pairs_above_ert'], 16)
        self.assertNotEqual(result['H2']['verdict'], 'PASS')
        self.assertNotEqual(result['H3']['verdict'], 'PASS')
        self.assertTrue(result['H3']['provisional'])
        self.assertEqual(result['H3']['missing_relation_pairs'], list(range(15, 20)))

    def test_relation_nulls_are_visible_even_when_all_entities_are_valid(self):
        data, reference, er_refs = analysis_fixture()
        for p in range(5):
            er_refs[p] = dict(REF_ER, target=dict(entity_cos=[1., 1.], edge_cos=[0.01]))
        result = analyze.verdicts(data, reference, er_refs)['H3']
        self.assertEqual(result['n'], 20)
        self.assertTrue(result['provisional'])
        self.assertEqual(result['missing_relation_pairs'], list(range(5)))
        self.assertNotEqual(result['verdict'], 'PASS')
        self.assertIn('tạm thời', analyze._verdict_line('H3', result))

    def test_twenty_pair_lanes_disjoint_and_complete(self):
        self.assertEqual(set(supervisor.LANES['a']) & set(supervisor.LANES['b']), set())
        self.assertEqual(set(supervisor.LANES['a']) | set(supervisor.LANES['b']), set(range(20)))
        self.assertEqual([len(v) for v in supervisor.LANES.values()], [10, 10])

    def test_er_reference_writer_exports_all_three_panels_and_checks_reference_hash(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / 'ref.png'
            Image.new('RGB', (224, 224), color=(1, 2, 3)).save(image)
            row = dict(pair_id=19, reference=dict(png='ref.png', png_sha256=sha(image.read_bytes())))
            context = dict(source=torch.zeros(1, 3, 224, 224), target=torch.ones(1, 3, 224, 224))
            panels = [dict(entity_cos=[.1], edge_cos=[.2]), dict(entity_cos=[.9], edge_cos=[.8]),
                      dict(entity_cos=[.5], edge_cos=[.4])]
            with mock.patch.object(attack, 'er_values', side_effect=panels) as evaluate:
                result = attack.write_er_references([], context, row, root, root / 'run', 'fp')
            self.assertEqual(evaluate.call_count, 3)
            self.assertEqual(result['exp16'], panels[2])
            path = root / 'run/er/0019/er_reference.json'
            self.assertEqual(analyze.load_er_reference(root / 'run', 19), json.loads(path.read_text()))
            row['reference']['png_sha256'] = 'bad'
            with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
                attack.write_er_references([], context, row, root, root / 'run', 'fp')


if __name__ == '__main__':
    unittest.main()
