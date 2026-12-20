"""CPU tests for evaluation gates, cache identity and paired statistics; no model/API."""
import importlib.util
import json
import types
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('exp32_evaluation_contract', HERE / 'eval_runner.py')
EVAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVAL)


class EvaluationTests(unittest.TestCase):
    def test_smoke_uses_one_call_persists_and_reuses_without_duplicate(self):
        protocol = {'model_id': 'fixture', 'prompt': EVAL.PROMPT}
        calls = []
        generator = types.SimpleNamespace(generate_batch=lambda paths: calls.append(paths) or
                                          [{'status': 'ok', 'caption': 'smoke caption'}])
        frozen = types.SimpleNamespace(_generation_protocol=lambda *_: protocol, missing_packages=lambda _: [],
                                       default_factory=lambda *a, **kw: generator, _free_gpu=lambda: None)
        items = [dict(pair_id=p, method='clean_target', image_sha256='a' * 64, path='fixture') for p in range(2)]
        with tempfile.TemporaryDirectory() as folder:
            EVAL.caption_one('internvl', Path(folder), frozen, items, smoke=True)
            EVAL.caption_one('internvl', Path(folder), frozen, items, smoke=True)
            self.assertEqual(len(calls), 1)
            path = Path(folder) / 'evaluation/captions/internvl.jsonl'
            self.assertEqual(len(EVAL.read_jsonl(path)), 1)

    def test_failed_local_smoke_stops_before_second_item(self):
        calls = []
        generator = types.SimpleNamespace(generate_batch=lambda paths: calls.append(paths) or
                                          [{'status': 'error', 'error': {'error_type': 'FixtureError'}}])
        frozen = types.SimpleNamespace(_generation_protocol=lambda *_: {}, missing_packages=lambda _: [],
                                       default_factory=lambda *a, **kw: generator, _free_gpu=lambda: None)
        items = [dict(pair_id=p, method='clean_target', image_sha256='a' * 64, path='fixture') for p in range(2)]
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(EVAL.EvaluationBlocked, 'smoke failed'):
                EVAL.caption_one('internvl', Path(folder), frozen, items, smoke=True)
        self.assertEqual(len(calls), 1)

    def test_judge_uses_same_vlm_clean_reference_and_explicit_gpt4o(self):
        code = HERE.parent / 'exp28_head2head/judge.py'
        spec = importlib.util.spec_from_file_location('exp32_judge_contract', code)
        judge = importlib.util.module_from_spec(spec)
        with patch.dict('sys.modules', {'protocol': types.SimpleNamespace(CAPTION_MODELS=EVAL.MODELS,
                                                                        METHODS=EVAL.METHODS, PAIRS=EVAL.PAIRS)}):
            spec.loader.exec_module(judge)
        judge.METHODS = EVAL.METHODS
        judge.JUDGE_MODEL = 'gpt-4o'
        seen = []
        scorer = types.SimpleNamespace(compute_similarity=lambda ref, candidate: seen.append((ref, candidate)) or .7)
        captions = {(0, 'clean_target'): 'own VLM clean caption',
                    **{(0, method): method + ' candidate' for method in EVAL.METHODS}}
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'scores.jsonl'
            result = judge.score_model('qwen3_vl', captions, output, scorer, 'rubric-hash', sleep=lambda _: None)
            self.assertEqual(result['new'], 4)
            self.assertTrue(all(ref == 'own VLM clean caption' for ref, _ in seen))
            self.assertTrue(all(json.loads(line)['identity']['judge'] == 'gpt-4o'
                                for line in output.read_text().splitlines()))

    def test_complete_cached_caption_phase_syncs_without_loading_generator(self):
        items = [dict(pair_id=p, method=m, image_sha256='a' * 64)
                 for p in EVAL.PAIRS for m in ('clean_target', *EVAL.METHODS)]
        protocol = {'model_id': 'fixture', 'prompt': EVAL.PROMPT}
        frozen = types.SimpleNamespace(_generation_protocol=lambda *_: protocol)
        synced = []
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / 'evaluation/captions/qwen3_vl.jsonl'
            output.parent.mkdir(parents=True)
            output.write_text(''.join(json.dumps(dict(item, model='qwen3_vl', status='ok', caption='cached',
                                                      generation_protocol=protocol)) + '\n' for item in items))
            store = types.SimpleNamespace(write_verified=lambda name, data: synced.append(name))
            EVAL.caption_one('qwen3_vl', root, frozen, items, store)
        self.assertEqual(synced, ['evaluation/evaluation/captions/qwen3_vl.jsonl'])

    def test_missing_artifact_manifest_blocks_before_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(EVAL.EvaluationBlocked, 'accepted Exp31 ERT'):
                EVAL.artifact_items(Path(folder))

    def test_cache_refuses_different_vlm_image_prompt_and_decoding(self):
        item = dict(pair_id=0, method='ERT', image_sha256='a' * 64)
        protocol = dict(model_id='gpt-5.4', prompt=EVAL.PROMPT, max_output_tokens=2048)
        good = dict(model='gpt54', status='ok', caption='caption', pair_id=0, method='ERT',
                    image_sha256='a' * 64, generation_protocol=protocol)
        self.assertEqual(len(EVAL.valid_cached_rows([good], 'gpt54', [item], protocol)), 1)
        bad = [dict(good, model='internvl'), dict(good, image_sha256='b' * 64),
               dict(good, generation_protocol=dict(protocol, prompt='changed')),
               dict(good, generation_protocol=dict(protocol, max_output_tokens=64))]
        self.assertEqual(EVAL.valid_cached_rows(bad, 'gpt54', [item], protocol), {})

    def test_statistics_use_all_four_vlms_paired_and_reject_old_judge(self):
        rows = []
        for model in EVAL.MODELS:
            for method in EVAL.METHODS:
                for pair in EVAL.PAIRS:
                    score = .8 if method == 'ERT' else .6
                    rows.append(dict(identity=dict(model=model, method=method, pair_id=pair, judge='gpt-4o'), score=score))
        report = EVAL.statistics(rows, draws=100, seed=0)
        for subset in ('all100', 'old40', 'new60'):
            delta = report['subsets'][subset]['contrasts']['ERT_minus_B_10V_OT']
            self.assertAlmostEqual(delta['delta_AvgSim'], .2)
            self.assertAlmostEqual(delta['ci95'][0], .2)
            self.assertAlmostEqual(delta['ci95'][1], .2)
        old_judge = [dict(row, identity=dict(row['identity'], judge='gpt-4o-mini')) for row in rows]
        with self.assertRaisesRegex(EVAL.EvaluationBlocked, 'got 0'):
            EVAL.statistics(old_judge, draws=10)


if __name__ == '__main__':
    unittest.main()
