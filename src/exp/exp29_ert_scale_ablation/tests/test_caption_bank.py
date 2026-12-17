"""CPU contract checks for the exp29 caption bank builder and row validation (no model, no GPU)."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

BANK_DIR = Path(__file__).resolve().parents[1] / 'bank'
sys.path.insert(0, str(BANK_DIR))
import build_input_zip as B  # noqa: E402
import protocol as P  # noqa: E402


def _expected(pid, role, image_bytes_sha='a' * 64):
    return dict(pair_id=pid, role=role, raw_sha256=image_bytes_sha, original_rgb_sha256='b' * 64,
                crop_rgb_sha256='c' * 64, original_size=[224, 224])


class ProtocolTests(unittest.TestCase):
    def test_pair_range_and_member_names(self):
        pids = P.pair_ids()
        self.assertEqual(len(pids), 900)
        self.assertEqual((pids[0], pids[-1]), (100, 999))
        self.assertEqual(P.member_name('source', 7), 'images/source/0007.png')
        self.assertEqual(P.member_name('target', 999, group='parity'), 'parity/target/0999.png')
        with self.assertRaises(ValueError):
            P.member_name('both', 1)

    def test_prepare_image_geometry_and_determinism(self):
        landscape = Image.new('RGB', (640, 478), (10, 20, 30))
        portrait = Image.new('RGB', (224, 224), (1, 2, 3))
        for image in (landscape, portrait):
            crop = P.prepare_image(image)
            self.assertEqual(crop.size, (224, 224))
            self.assertEqual(P.rgb_sha256(crop), P.rgb_sha256(P.prepare_image(image)))
        # 224x224 input is an identity crop: pixels unchanged
        self.assertEqual(P.rgb_sha256(P.prepare_image(portrait)), P.rgb_sha256(portrait))

    def test_classify_generation_outcomes(self):
        eos = P.EOS_TOKEN_ID
        ok = P.classify_generation([319, 4628, eos], 'A dog.')
        self.assertEqual((ok['status'], ok['invalid_reasons'], ok['eos_observed']), ('complete', [], eos))
        limit = P.classify_generation([5] * P.MAX_NEW_TOKENS, 'cut off')
        self.assertEqual((limit['status'], limit['invalid_reasons'], limit['limit_hit']), ('invalid', ['limit_hit'], True))
        missing = P.classify_generation([5, 6, 7], 'no stop')
        self.assertEqual(missing['invalid_reasons'], ['missing_eos'])
        blank = P.classify_generation([eos], '   ')
        self.assertEqual(blank['invalid_reasons'], ['blank_caption'])

    def test_validate_row_accepts_consistent_row_and_rejects_tampering(self):
        expected = _expected(100, 'source')
        ids = [1, 2, 3]
        row = P.build_row(pair_id=100, role='source', expected=expected, model_input_ids=ids,
                          generated_ids=[10, 11, P.EOS_TOKEN_ID], caption='A cat on a mat.')
        self.assertEqual(P.validate_row(row, expected), [])
        bad_hash = dict(row, crop_rgb_sha256='d' * 64)
        self.assertIn('crop_rgb_sha256 mismatch', P.validate_row(bad_hash, expected))
        bad_caption = dict(row, caption='Edited caption.')
        self.assertIn('caption_sha256 mismatch', P.validate_row(bad_caption, expected))
        bad_status = dict(row, status='complete', invalid_reasons=['limit_hit'])
        self.assertTrue(any('inconsistent with generated tokens' in p for p in P.validate_row(bad_status, expected)))
        wrong_pair = dict(row, pair_id=101, id='0101')
        self.assertIn('pair/role mismatch', P.validate_row(wrong_pair, expected))

    def test_resume_drops_partial_last_line_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.jsonl'
            path.write_text('{"a": 1}\n{"b": 2}\n{"c": 3', encoding='utf-8')
            self.assertEqual(P.read_rows_jsonl(path), [{'a': 1}, {'b': 2}])
            path.write_text('{"a": 1}\n{broken\n{"c": 3}\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                P.read_rows_jsonl(path)


class BuilderTests(unittest.TestCase):
    def _make_tree(self, root, ids):
        source = root / P.REPO_SOURCE_DIR
        target = root / P.REPO_TARGET_DIR
        source.mkdir(parents=True)
        target.mkdir(parents=True)
        for index, pid in enumerate(ids):
            Image.new('RGB', (224, 224), (index * 20, 5, 9)).save(source / f'{pid}.png')
            Image.new('RGB', (300, 200), (7, index * 30, 9)).save(target / f'{pid}.jpg')

    def test_build_small_range_writes_members_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            self._make_tree(root, [100, 101, 102, 0])
            out = Path(tmp) / 'out'
            receipt = B.build(root, out, pair_range=(100, 101), parity_pairs=(0,))
            self.assertEqual(receipt['image_count'], 4)
            self.assertEqual(receipt['parity_image_count'], 2)
            manifest = json.loads((out / 'exp29_bank_input_manifest_v1.json').read_text(encoding='utf-8'))
            self.assertEqual([r['member'] for r in manifest['rows']], [
                'images/source/0100.png', 'images/target/0100.png', 'images/source/0101.png', 'images/target/0101.png'])
            self.assertEqual([r['member'] for r in manifest['parity_rows']], [
                'parity/source/0000.png', 'parity/target/0000.png'])
            self.assertTrue((out / B.ZIP_NAME).exists())
            sha_line = (out / (B.ZIP_NAME + '.sha256')).read_text(encoding='utf-8').split()[0]
            self.assertEqual(sha_line, receipt['zip_sha256'])
            self.assertEqual(receipt['zip_sha256'], P.sha256_file(out / B.ZIP_NAME))

    def test_numeric_index_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / '5.png').write_bytes(b'x')
            (folder / '05.png').write_bytes(b'y')
            with self.assertRaises(ValueError):
                B.numeric_index(folder, ('.png',))

    def test_build_refuses_missing_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            self._make_tree(root, [100])
            with self.assertRaises(ValueError):
                B.build(root, Path(tmp) / 'out', pair_range=(100, 101), parity_pairs=())


def _row(pid, role='source', caption='A dog.'):
    expected = _expected(pid, role)
    return P.build_row(pair_id=pid, role=role, expected=expected, model_input_ids=[1, 2],
                       generated_ids=[10, P.EOS_TOKEN_ID], caption=caption)


class JsonlTailRepairTests(unittest.TestCase):
    def test_append_after_partial_line_rereads_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.jsonl'
            first, second, third = _row(100), _row(100, 'target'), _row(101)
            path.write_text(json.dumps(first) + '\n' + json.dumps(second) + '\n' + '{"pair_id": 10', encoding='utf-8')
            self.assertEqual(P.repair_jsonl_tail(path), 'truncated')
            with open(path, 'a', encoding='utf-8') as handle:
                P.append_row_jsonl(handle, third)
            self.assertEqual(P.read_rows_jsonl(path), [first, second, third])
            self.assertEqual(P.read_rows_jsonl(path), [first, second, third])  # second resume: no error
            self.assertEqual(P.repair_jsonl_tail(path), 'none')
            self.assertEqual(path.read_text(encoding='utf-8').count('\n'), 3)

    def test_complete_unterminated_row_is_kept_and_terminated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.jsonl'
            first, second = _row(100), _row(100, 'target')
            path.write_text(json.dumps(first) + '\n' + json.dumps(second), encoding='utf-8')
            self.assertEqual(P.repair_jsonl_tail(path), 'terminated')
            third = _row(101)
            with open(path, 'a', encoding='utf-8') as handle:
                P.append_row_jsonl(handle, third)
            self.assertEqual(P.read_rows_jsonl(path), [first, second, third])

    def test_clean_file_and_missing_file_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.jsonl'
            self.assertEqual(P.repair_jsonl_tail(path), 'none')
            path.write_text('{"a": 1}\n', encoding='utf-8')
            self.assertEqual(P.repair_jsonl_tail(path), 'none')
            self.assertEqual(path.read_text(encoding='utf-8'), '{"a": 1}\n')


class WorkerRunnerTests(unittest.TestCase):
    def setUp(self):
        import molab_caption_runner as R
        self.R = R
        self.tmp = tempfile.TemporaryDirectory()
        self.run_root = Path(self.tmp.name) / 'runs'
        self.patch = mock.patch.object(R, 'RUNS_DIR', self.run_root)
        self.patch.start()
        self.run_dir = self.run_root / 'testrun'
        self.run_dir.mkdir(parents=True)

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_single_instance_lock_blocks_second_and_reclaims_stale(self):
        R = self.R
        path = R.acquire_lock(self.run_dir, 'run')
        with mock.patch.object(R, 'pid_alive', return_value=True):
            with self.assertRaises(R.WorkerBusy):
                R.acquire_lock(self.run_dir, 'run')
        R.release_lock(path)
        self.assertFalse(path.exists())
        # stale lock (owner gone) is reclaimed
        path = R.acquire_lock(self.run_dir, 'parity')
        with mock.patch.object(R, 'pid_alive', return_value=False):
            again = R.acquire_lock(self.run_dir, 'run')
        self.assertEqual(json.loads(again.read_text(encoding='utf-8'))['job'], 'run')
        R.release_lock(again)

    def test_launch_refuses_when_worker_alive(self):
        R = self.R
        (self.run_dir / R.WORKER_LOCK).write_text(json.dumps(dict(pid=4242, job='run')), encoding='utf-8')
        args = R.parse_args(['--mode', 'run', '--run', 'testrun', '--expect-zip-sha256', 'a' * 64])
        with mock.patch.object(R, 'pid_alive', return_value=True), \
                mock.patch.object(R.subprocess, 'Popen', side_effect=AssertionError('must not spawn')):
            result = R.launch(args, 'run')
        self.assertFalse(result['launched'])
        self.assertEqual(result['busy_pid'], 4242)

    def test_status_is_read_only_and_flags_stale_heartbeat(self):
        R = self.R
        status_path = self.run_dir / 'status.json'
        status_path.write_text(json.dumps(dict(state='running', job='run', stage='caption', done=5, total=1800,
                                               heartbeat_epoch=time.time() - 500)), encoding='utf-8')
        (self.run_dir / R.WORKER_LOCK).write_text(json.dumps(dict(pid=os.getpid(), job='run')), encoding='utf-8')
        before = sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in self.run_dir.iterdir())
        args = R.parse_args(['--mode', 'status', '--run', 'testrun'])
        summary = R.status(args)
        after = sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in self.run_dir.iterdir())
        self.assertEqual(before, after)
        self.assertTrue(summary['worker_alive'])
        self.assertTrue(summary['stale'])
        self.assertEqual(summary['done'], 5)

    def test_status_on_missing_run_creates_nothing(self):
        R = self.R
        missing = R.parse_args(['--mode', 'status', '--run', 'nothere'])
        summary = R.status(missing)
        self.assertEqual(summary['state'], 'not_started')
        self.assertFalse((self.run_root / 'nothere').exists())

    def test_argument_errors_raise_valueerror_not_systemexit(self):
        with self.assertRaises(ValueError):
            self.R.parse_args(['--mode', 'bogus'])
        with self.assertRaises(ValueError):
            self.R.parse_args([])

    def test_worker_refuses_outside_child_context(self):
        R = self.R
        args = R.parse_args(['--mode', 'worker', '--job', 'run', '--expect-zip-sha256', 'a' * 64])
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('EXP29_BANK_CHILD', None)
            with self.assertRaises(RuntimeError):
                R.worker(args)

    def test_heartbeat_rewrites_status_while_idle(self):
        R = self.R
        monitor = R.Monitor(self.run_dir, total=10, label='t', job='run')
        heartbeat = R.Heartbeat(monitor, interval=0.05)
        heartbeat.start()
        try:
            time.sleep(0.25)
        finally:
            heartbeat.stop()
            monitor.close()
        status = json.loads((self.run_dir / 'status.json').read_text(encoding='utf-8'))
        self.assertEqual(status['state'], 'running')
        self.assertLess(time.time() - status['heartbeat_epoch'], 5)


if __name__ == '__main__':
    unittest.main()
