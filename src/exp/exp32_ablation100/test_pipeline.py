"""CPU watcher contracts; no MoLab guard bypass, model imports or network."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('exp32_pipeline_contract', HERE / 'pipeline.py')
PIPELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIPELINE)


class WatcherTests(unittest.TestCase):
    def test_local_complete_is_not_remote_commit_and_mismatched_ack_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root / 'run_ab100/E27A_10V/0000'
            directory.mkdir(parents=True)
            data = b'png fixture'
            (directory / 'adv.png').write_bytes(data)
            receipt = dict(status='complete', arm='E27A_10V', pair_id=0, steps=300,
                           adv_sha256=PIPELINE.sha(data), fingerprint='a' * 64)
            (directory / 'receipt.json').write_text(json.dumps(receipt))
            local = PIPELINE.local_attacks(root)
            self.assertEqual(len(local), 1)
            log = root / 'attack.log'
            log.write_text(json.dumps(dict(event='pair_complete', pair=0, arm='E27A_10V')))
            self.assertEqual(PIPELINE.log_acknowledgments(log, local), {})
            ack = dict(event='COMPLETE_REMOTE', state='COMPLETE_REMOTE', task='E27A_10V-0000', steps=300,
                       adv_sha256=receipt['adv_sha256'], fingerprint='b' * 64)
            log.write_text(json.dumps(ack))
            self.assertEqual(PIPELINE.log_acknowledgments(log, local), {})
            ack['fingerprint'] = receipt['fingerprint']
            log.write_text(json.dumps(ack))
            self.assertEqual(set(PIPELINE.log_acknowledgments(log, local)), {'E27A_10V-0000'})

    def test_resumed_remote_commits_count_without_current_log_ack(self):
        receipt = dict(adv_sha256='a' * 64, fingerprint='b' * 64)
        local = {'E27A_10V-0000': {'receipt': receipt}}
        commit = dict(state='COMPLETE_REMOTE', steps=300, task='E27A_10V-0000', **receipt)

        class FS:
            def cat_file(self, path):
                return json.dumps(commit).encode()

        store = type('StoreFixture', (), {'fs': FS()})()
        self.assertEqual(set(PIPELINE.verify_remote_commits(store, 'fixture', local)), {'E27A_10V-0000'})


if __name__ == '__main__':
    unittest.main()
