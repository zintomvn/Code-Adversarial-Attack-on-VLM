"""CPU contracts only: compile orchestration without importing Linux fcntl or any model."""
import ast
import hashlib
import io
import json
import tempfile
import types
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def load_contract():
    tree = ast.parse((HERE / 'run_attack.py').read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.Import) and any(x.name == 'fcntl' for x in node.names))
                 and not isinstance(node, ast.If)]
    module = types.ModuleType('exp32_cpu_contract')
    exec(compile(tree, str(HERE / 'run_attack.py'), 'exec'), module.__dict__)
    return module


class MemoryFS:
    def __init__(self):
        self.data = {}

    def makedirs(self, *args, **kwargs):
        pass

    def pipe_file(self, name, data):
        self.data[name] = data

    def cat_file(self, name):
        return self.data[name]

    def ls(self, prefix):
        return [n for n in self.data if n.startswith(prefix + '/')]


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.module = load_contract()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.module.ROOT = Path(self.temp.name)
        self.directory = self.module.ROOT / 'run_new60/E27A_10V/0000'
        self.directory.mkdir(parents=True)
        self.receipt = dict(status='complete', arm='E27A_10V', pair_id=0, fingerprint='a' * 64,
                            adv_sha256=hashlib.sha256(b'PNG fixture').hexdigest())
        (self.directory / 'receipt.json').write_text(json.dumps(self.receipt))
        (self.directory / 'adv.png').write_bytes(b'PNG fixture')
        (self.directory / 'trajectory.jsonl').write_text('{}\n')
        self.store = object.__new__(self.module.Store)
        self.store.fs = MemoryFS()

    def test_exact_new_cohort_and_arms(self):
        self.assertEqual(set(self.module.PAIRS), set(range(100)))
        self.assertEqual(len(self.module.PAIRS) * len(self.module.ARMS), 200)
        self.assertEqual(self.module.ARMS, ('E27A_10V', 'E27B_10V_OT'))

    def test_commit_requires_verified_remote_payload_before_marker(self):
        self.store.fs.cat_file = lambda name: b'corrupted readback'
        with self.assertRaises(IOError):
            self.store.commit(self.directory, self.receipt)
        self.assertFalse(any('/commits/' in n for n in self.store.fs.data))

    def test_restore_refuses_zip_corruption(self):
        self.store.commit(self.directory, self.receipt)
        name = next(n for n in self.store.fs.data if '/pairs/' in n)
        self.store.fs.data[name] += b'corrupt'
        with self.assertRaisesRegex(ValueError, 'ZIP hash'):
            self.store.restore(self.module.ROOT / 'restore')

    def test_restore_refuses_commit_receipt_identity_mismatch(self):
        self.store.commit(self.directory, self.receipt)
        name = next(n for n in self.store.fs.data if '/commits/' in n)
        commit = json.loads(self.store.fs.data[name])
        commit['fingerprint'] = 'b' * 64
        self.store.fs.data[name] = json.dumps(commit).encode()
        self.module.validate_pair = lambda directory, steps: self.receipt
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            self.store.restore(self.module.ROOT / 'restore')

    def test_restore_success_retains_payloads_and_ack_task(self):
        self.store.commit(self.directory, self.receipt)
        self.module.validate_pair = lambda directory, steps: self.receipt
        output = self.module.ROOT / 'restore'
        self.assertEqual(self.store.restore(output), {'E27A_10V-0000'})
        self.assertEqual((output / 'E27A_10V/0000/adv.png').read_bytes(), b'PNG fixture')

    def test_pair_archive_has_hash_manifest_and_omits_weights_and_secret(self):
        (self.directory / 'model.safetensors').write_bytes(b'not exported')
        (self.directory / '.env').write_text('not exported')
        with zipfile.ZipFile(io.BytesIO(self.module.pack_pair(self.directory))) as archive:
            self.assertNotIn('.env', archive.namelist())
            self.assertNotIn('model.safetensors', archive.namelist())
            manifest = json.loads(archive.read('MEMBER_HASHES.json'))
            for name, digest in manifest.items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), digest)


if __name__ == '__main__':
    unittest.main()
