"""Independent progressive-cohort contracts; no pretrained models or API calls."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EVALUATOR = load(ROOT / 'notebooks/evaluation/exp22_fixed_cache_recovery.py',
                 'mpc200_progressive_frozen_evaluator')


def fake_runs(count):
    return [dict(pair_id=i, config_id='MPC_original_n200',
                 hashes={role: f'{role}-sha-{i}' for role in ('source', 'target', 'adversarial')},
                 **{f'{role}_path': f'/fixture/{role}/{i:04d}.png'
                    for role in ('source', 'target', 'adversarial')}) for i in range(count)]


class CaptionCacheGrowth(unittest.TestCase):
    def test_prior_caption_realizations_reuse_across_monotone_growth(self):
        identity = EVALUATOR.caption_identity('qwen3_vl', 'frozen-protocol-sha')
        cache, prior_jobs = {}, {}
        for count in (20, 50, 100, 200):
            jobs, comparisons = EVALUATOR.build_jobs(fake_runs(count), identity, clean_controls=False)
            previous = copy.deepcopy(cache)
            EVALUATOR.validate_captions(cache, jobs)
            self.assertTrue(set(prior_jobs).issubset(jobs))
            for key, job in jobs.items():
                cache.setdefault(key, dict(identity=identity, image_sha256=job['image_sha256'],
                                          status='ok', caption='Exact cached realization ' + key))
            self.assertTrue(all(cache[key] == value for key, value in previous.items()))
            self.assertEqual({row['pair_id'] for row in comparisons}, set(range(count)))
            self.assertEqual(len(comparisons), count)
            EVALUATOR.validate_captions(cache, jobs)
            prior_jobs = jobs

    def test_changed_image_contract_rejects_existing_caption(self):
        identity = EVALUATOR.caption_identity('qwen3_vl', 'frozen-protocol-sha')
        jobs, _ = EVALUATOR.build_jobs(fake_runs(20), identity, clean_controls=False)
        key = next(iter(jobs))
        cache = {key: dict(identity=identity, image_sha256='changed', status='ok', caption='wrong image')}
        with self.assertRaisesRegex(ValueError, 'image hash mismatch'):
            EVALUATOR.validate_captions(cache, jobs)

    def test_identical_images_deduplicate_without_losing_pair_coverage(self):
        identity = EVALUATOR.caption_identity('qwen3_vl', 'frozen-protocol-sha')
        runs = fake_runs(20)
        runs[1]['hashes']['target'] = runs[0]['hashes']['target']
        jobs, comparisons = EVALUATOR.build_jobs(runs, identity, clean_controls=False)
        self.assertEqual(len(jobs), 39)
        self.assertEqual(len(comparisons), 20)
        self.assertEqual({row['pair_id'] for row in comparisons}, set(range(20)))
        self.assertEqual(comparisons[0]['reference'], comparisons[1]['reference'])


class ProgressivePanelContracts(unittest.TestCase):
    def setUp(self):
        self.api = load(ROOT / 'src/exp/mpc200_comparison/progressive.py',
                        'mpc200_progressive_contract_api')

    def index(self):
        return dict(protocol=dict(fingerprint='scientific-full-200', steps=300,
                                  pair_ids=list(range(200)), arbitrary={'source_sha': 'pinned'}),
                    runs=[dict(config_id=config, pair_id=i, status='complete',
                               receipt_path=f'/fixture/{config}/{i}.json')
                          for config in ('exp1', 'exp16') for i in reversed(range(200))])

    def score_rows(self, n=20):
        return {method: [dict(model=model, pair_id=i, kind='adversarial', score=.5)
                         for model in ('qwen3_vl', 'internvl', 'gpt5') for i in range(n)]
                for method in ('mpc', 'local_ot', 'exp1', 'exp16', 'exp15', 'cg1_a')}

    def test_partial_index_preserves_full_scientific_protocol_and_source(self):
        original = self.index()
        before = copy.deepcopy(original)
        panel = self.api.subset_index(original, list(range(20)))
        self.assertEqual(original, before)
        self.assertEqual(panel['protocol'], before['protocol'])
        self.assertEqual(panel['protocol']['pair_ids'], list(range(200)))
        self.assertEqual(len(panel['runs']), 40)
        for config in ('exp1', 'exp16'):
            self.assertEqual({r['pair_id'] for r in panel['runs'] if r['config_id'] == config},
                             set(range(20)))
        panel['protocol']['arbitrary']['source_sha'] = 'changed'
        self.assertEqual(original['protocol']['arbitrary']['source_sha'], 'pinned')

    def test_missing_or_duplicate_pair_cannot_form_partial_index(self):
        index = self.index()
        missing = copy.deepcopy(index)
        missing['runs'] = [r for r in missing['runs'] if (r['config_id'], r['pair_id']) != ('exp1', 0)]
        with self.assertRaises(ValueError):
            self.api.subset_index(missing, list(range(20)))
        duplicate = copy.deepcopy(index)
        duplicate['runs'].append(copy.deepcopy(duplicate['runs'][-1]))
        with self.assertRaises(ValueError):
            self.api.subset_index(duplicate, list(range(20)))
        incomplete = copy.deepcopy(index)
        next(r for r in incomplete['runs'] if r['pair_id'] == 0)['status'] = 'running'
        with self.assertRaises(ValueError):
            self.api.subset_index(incomplete, list(range(20)))

    def test_shifted_panel_or_nonfinal_endpoint_is_rejected(self):
        with self.assertRaises(ValueError):
            self.api.subset_index(self.index(), list(range(1, 21)))
        with self.assertRaises(ValueError):
            self.api.subset_index(self.index(), list(range(25)))
        incomplete = self.index()
        incomplete['protocol']['steps'] = 299
        with self.assertRaises(ValueError):
            self.api.subset_index(incomplete, list(range(20)))

    def test_complete_report_uses_same_prefix_despite_full_mpc_scores(self):
        data = self.score_rows()
        data['mpc'] = self.score_rows(200)['mpc']
        report = self.api.build_panel_report(data, 20)
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(report['expected_pairs'], 20)
        self.assertEqual(report['pair_ids'], list(range(20)))
        self.assertEqual(report['common_pair_ids'], list(range(20)))
        self.assertEqual(report['interpretation'], 'provisional')
        self.assertEqual(len(report['methods']), 6)
        for method in report['methods']:
            self.assertEqual(method['n_scores'], 60)
            self.assertEqual(method['mean_score'], .5)
            self.assertEqual(method['asr_ge_05'], 1.)
        self.assertNotIn('full200_complete', json.dumps(report))

    def test_equal_counts_with_shifted_pair_ids_is_not_a_matched_panel(self):
        data = self.score_rows()
        for row in data['exp15']:
            row['pair_id'] += 1
        report = self.api.build_panel_report(data, 20)
        self.assertNotEqual(report['status'], 'complete')
        self.assertEqual(report['common_pair_ids'], list(range(1, 20)))
        failed = next(r for r in report['methods'] if r['method'] == 'exp15')
        self.assertIsNone(failed['mean_score'])
        self.assertIsNone(failed['asr_ge_05'])

    def test_one_missing_vlm_score_prevents_complete_table(self):
        data = self.score_rows()
        data['cg1_a'].pop()
        report = self.api.build_panel_report(data, 20)
        self.assertNotEqual(report['status'], 'complete')
        self.assertEqual(len(report['common_pair_ids']), 19)

    def test_duplicate_and_nonfinite_scores_are_rejected(self):
        duplicate = self.score_rows()
        duplicate['exp1'].append(copy.deepcopy(duplicate['exp1'][0]))
        with self.assertRaises(ValueError):
            self.api.build_panel_report(duplicate, 20)
        for invalid in (float('nan'), float('inf'), -.1, 1.1):
            data = self.score_rows()
            data['exp1'][0]['score'] = invalid
            with self.assertRaises(ValueError):
                self.api.build_panel_report(data, 20)

    def test_restart_never_reduces_existing_non_mpc_caption_cache_panel(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mpc = root / 'evaluation/mpc/evaluation_protocol.json'
            mpc.parent.mkdir(parents=True)
            mpc.write_text(json.dumps({'expected_pairs': 200}))
            self.assertEqual(self.api.pending_milestones(root), [20, 50, 100, 200])
            for method, count in (('exp1', 50), ('exp16', 20)):
                path = root / 'evaluation' / method / 'evaluation_protocol.json'
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({'expected_pairs': count}))
            self.assertEqual(self.api.pending_milestones(root), [50, 100, 200])
            status = root / 'progressive_status.json'
            status.write_text(json.dumps(dict(stage='milestone_reported', milestone=50, status='incomplete')))
            self.assertEqual(self.api.pending_milestones(root), [100, 200])
            status.write_text(json.dumps(dict(stage='caption_judge', milestone=100)))
            self.assertEqual(self.api.pending_milestones(root), [50, 100, 200])
            path = root / 'evaluation/exp1/evaluation_protocol.json'
            path.write_text(json.dumps({'expected_pairs': 100}))
            self.assertEqual(self.api.pending_milestones(root), [100, 200])
            path.write_text(json.dumps({'expected_pairs': 25}))
            with self.assertRaises(ValueError):
                self.api.pending_milestones(root)

    def test_reported_final_milestone_does_not_repeat_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'progressive_status.json').write_text(json.dumps(
                dict(stage='milestone_reported', milestone=200, status='complete')))
            self.assertEqual(self.api.pending_milestones(root), [])


if __name__ == '__main__':
    unittest.main()
