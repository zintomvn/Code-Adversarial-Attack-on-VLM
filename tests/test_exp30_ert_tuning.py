"""CPU-only exp30 contract checks; no pretrained weights/network/API."""
import ast
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'experiments/exp30_ert_tuning_20261213'
spec = importlib.util.spec_from_file_location('exp30_pilot', HERE/'pilot.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.rects = [(20, 30, 160, 150)]*10

    def test_plain_retains_all_original_crops(self):
        rects, offsets = pilot.spatial_views(self.rects, 'plain', 20, 0)
        self.assertEqual(rects, self.rects)
        self.assertEqual(len(offsets), 10)

    def test_zero_repeats_five_anchors(self):
        original = [(i, i+1, 100+i, 100+i) for i in range(10)]
        rects, offsets = pilot.spatial_views(original, 'paired0', 20, 1)
        self.assertEqual(rects, [r for r in original[:5] for _ in range(2)])
        self.assertTrue(all(o['dy'] == o['dx'] == 0 for o in offsets))

    def test_shift_is_symmetric_bounded_and_preserves_extent(self):
        for step in range(50):
            rects, offsets = pilot.spatial_views(self.rects, 'shift', 20, step)
            for anchor in range(5):
                first, second = rects[2*anchor:2*anchor+2]
                self.assertEqual(first[2:], self.rects[anchor][2:])
                self.assertEqual(second[2:], self.rects[anchor][2:])
                self.assertEqual(first[0]+second[0], 2*self.rects[anchor][0])
                self.assertEqual(first[1]+second[1], 2*self.rects[anchor][1])
                self.assertEqual(abs(offsets[2*anchor]['dy'])+abs(offsets[2*anchor]['dx']), 8)

    def test_fallback_and_zero_slack_are_explicit(self):
        rects, offsets = pilot.spatial_views([(0, 10, 224, 200)]*10, 'shift', 20, 0)
        self.assertEqual(offsets[0]['axis'], 'x')
        self.assertEqual(offsets[0]['dx'], -8)
        _, offsets = pilot.spatial_views([(0, 0, 224, 224)]*10, 'shift', 20, 0)
        self.assertTrue(all(o['dy'] == o['dx'] == 0 for o in offsets))
        _, offsets = pilot.spatial_views([(2, 0, 220, 224)]*10, 'shift', 21, 0)
        self.assertEqual(offsets[0]['dy'], -2)

    def test_actual_historical_schedule_all_dev_pairs(self):
        path = ROOT/'src/exp/exp28_head2head/vendor/historical_ladder.py'
        # Extract only the pure crop schedule functions: no torch/models imported.
        tree = ast.parse(path.read_text(encoding='utf-8'))
        names = ('step_seed', 'crop_rectangle')
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        import hashlib
        import math
        import random
        namespace = dict(hashlib=hashlib, random=random, math=math, SEED=2023, INPUT_RES=224,
                         CROP_SCALE=(.5,.9), CROP_RATIO=(3./4.,4./3.))
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), namespace)
        for pair in pilot.PAIRS:
            for step in range(50):
                original = [namespace['crop_rectangle'](pair, step, 'adv' if v == 0 else f'adv_v{v}')
                            for v in range(10)]
                rects, offsets = pilot.spatial_views(original, 'shift', pair, step)
                self.assertEqual(len(rects), 10)
                for top, left, height, width in rects:
                    self.assertGreaterEqual(min(top, left), 0)
                    self.assertLessEqual(top+height, 224)
                    self.assertLessEqual(left+width, 224)
                self.assertEqual((rects, offsets), pilot.spatial_views(original, 'shift', pair, step))


class AdapterTests(unittest.TestCase):
    def test_main_changes_only_step_admission(self):
        source = (ROOT/'src/exp/exp28_head2head/attack.py').read_text(encoding='utf-8')
        module = types.SimpleNamespace(__dict__={})
        namespace = types.ModuleType('fixture')
        pilot.allow_screen_steps(namespace, source)
        self.assertIn(50, next(c for c in namespace.main.__code__.co_consts if isinstance(c, tuple) and 3 in c))
        with self.assertRaises(ValueError):
            pilot.allow_screen_steps(namespace, source.replace('(3, 300)', '(3, 200)'))

    def test_all_configs_and_shared_geometry(self):
        self.assertEqual(len(pilot.CONFIGS), 7)
        self.assertEqual({(c['rho'], c['lambda_rel']) for k, c in pilot.CONFIGS.items() if k.startswith('shift_r')},
                         {(.15, .25), (.15, .75), (.45, .25), (.45, .75)})
        for config in pilot.CONFIGS.values():
            self.assertEqual(pilot.spatial_views([(20,20,160,160)]*10, config['mode'], 20, 3),
                             pilot.spatial_views([(20,20,160,160)]*10, config['mode'], 20, 3))

    def test_build_views_uses_actual_rectangles_no_photo_and_restarts_offsets(self):
        originals = [(20, 30, 160, 150)]*10
        calls = []
        module = types.SimpleNamespace(
            adv_rects=lambda p,s: originals, build_protocol=lambda a,h: {},
            fixed_panel=lambda *a: {}, ARM_SPECS={pilot.ARM: {'local':'ert'}},
            T=types.SimpleNamespace(RHO_LOCAL=.3, LAMBDA_REL=.5, REL_COST=.5),
            torch=types.SimpleNamespace(cat=lambda values, dim: values),
            crop=lambda image, rect: calls.append((image, rect)) or rect)
        with tempfile.TemporaryDirectory() as folder:
            pilot.configure(module, 'shift_r15_l25', folder, 'fixture')
            rects = module.adv_rects(20, 0)
            module.build_views(100, 3, 20, 0)
            self.assertEqual([rect for image, rect in calls], rects)
            self.assertTrue(all(image == 103 for image, rect in calls))
            module.build_views(100, 3, 20, 1)
            module.build_views(100, 3, 20, 0)
            lines = (Path(folder)/'view_offsets/0020.jsonl').read_text().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])['step'], 1)
            self.assertEqual(module.T.RHO_LOCAL, .15)
            self.assertEqual(module.T.LAMBDA_REL, .25)
            self.assertEqual(module.T.REL_COST, .5)
            protocol = module.build_protocol(None, 'sha')
            self.assertTrue(protocol['spatial']['target_unchanged'])
            self.assertEqual(module.SCALES, (1.,)*10)
            self.assertIsNone(protocol['photo_gains'])

    def test_notebook_and_launcher_never_use_old_supervisor(self):
        source = (HERE/'notebook_template.py').read_text()
        ast.parse(source)
        self.assertNotIn('supervisor.py', source)
        self.assertIn('run_button', source)
        self.assertIn('ProcessLookupError', source)
        self.assertIn('hashlib.sha256', source)


class SummaryTests(unittest.TestCase):
    def test_incomplete_grid_never_ranks_and_complete_grid_ties_are_lexical(self):
        import hashlib
        summary_spec = importlib.util.spec_from_file_location('exp30_summary', HERE/'summarize.py')
        summary = importlib.util.module_from_spec(summary_spec)
        with mock.patch.dict(sys.modules, {'pilot': pilot}):
            summary_spec.loader.exec_module(summary)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(summary.summarize(root, 50)['ranking'], [])
            for config in pilot.CONFIGS:
                for pair in pilot.PAIRS:
                    directory = root/config/'steps50'/pilot.ARM/f'{pair:04d}'
                    directory.mkdir(parents=True)
                    png = b'fixture bytes: no model and no decoder used'
                    (directory/'adv.png').write_bytes(png)
                    (directory/'receipt.json').write_text(json.dumps(dict(status='complete', steps=50,
                        pair_id=pair, adv_sha256=hashlib.sha256(png).hexdigest())))
                    row = dict(step=50, linf=8, fixed_panel={'panel_D':.25},
                               er_panel={'entity_cos':[.4,.5], 'edge_cos':[.6]})
                    (directory/'trajectory.jsonl').write_text(('\n'.join(json.dumps(row) for _ in range(50)))+'\n')
            result = summary.summarize(root, 50)
            self.assertTrue(result['complete_dev_grid'])
            self.assertEqual([r['config'] for r in result['ranking']], sorted(pilot.CONFIGS))
            (root/'plain/steps50'/pilot.ARM/'0020/adv.png').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'PNG digest mismatch'):
                summary.summarize(root, 50)

    def test_configuration_export_excludes_model_cache_and_verifies_hashes(self):
        import hashlib
        import zipfile
        tree = ast.parse((HERE/'scheduler.py').read_text())
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('sha','archive_config')]
        namespace = dict(hashlib=hashlib, zipfile=zipfile, json=json)
        exec(compile(ast.Module(body=functions, type_ignores=[]), '<export-fixture>', 'exec'), namespace)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            task = root/'run/plain/steps50'
            task.mkdir(parents=True)
            (task/'receipt.json').write_text('{"status":"fixture"}')
            (root/'hf_cache').mkdir()
            (root/'hf_cache/fixture.safetensors').write_bytes(b'fixture, never a model')
            (root/'MANIFEST.json').write_text('{}')
            record = namespace['archive_config'](root, 'plain', 50)
            self.assertEqual(record['sha256'], hashlib.sha256(Path(record['path']).read_bytes()).hexdigest())
            with zipfile.ZipFile(record['path']) as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(set(archive.namelist()), {'run/plain/steps50/receipt.json',
                                                           'RELEASE_MANIFEST.json','EXPORT_MANIFEST.json'})


if __name__ == '__main__':
    unittest.main()
