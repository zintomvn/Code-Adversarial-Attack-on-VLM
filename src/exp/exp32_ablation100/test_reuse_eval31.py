"""CPU-only reuse adapter contracts, with no fcntl/model/API imports."""
import ast
import json
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_adapter():
    tree = ast.parse((HERE / 'reuse_eval31.py').read_text(encoding='utf8'))
    tree.body = [n for n in tree.body if not isinstance(n, ast.If)
                 and not (isinstance(n, ast.Import) and any(a.name == 'fcntl' for a in n.names))]
    module = types.ModuleType('reuse_contract')
    exec(compile(tree, 'reuse_eval31.py', 'exec'), module.__dict__)
    return module


class ReuseTests(unittest.TestCase):
    def test_seed_reference_tampering_is_rejected(self):
        m = load_adapter()
        protocol = {'prompt': 'fixture'}
        row = dict(model='gpt54', pair_id=0, method='clean_target', image_sha256='a', status='ok', caption='original')
        with tempfile.TemporaryDirectory() as folder:
            m.ROOT = Path(folder)
            (m.ROOT / 'out/captions').mkdir(parents=True)
            (m.ROOT / 'REUSE_AUTHORITY.json').write_text(json.dumps({'seed_caption_hashes': {'gpt54/clean_target/0': m.canonical(row)}}))
            row['caption'] = 'changed'
            (m.ROOT / 'out/captions/gpt54.jsonl').write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, 'Historical caption/reference was changed'):
                m.validate_captions('gpt54', [dict(pair_id=0, method='clean_target', image_sha256='a')],
                                    types.SimpleNamespace(_generation_protocol=lambda *_: protocol))

    def test_smoke_only_calls_new_ab_and_preserves_seed_rows(self):
        m = load_adapter()
        calls = []
        seeds = {(p, method): dict(model='internvl', pair_id=p, method=method, image_sha256='a', status='ok', caption='seed')
                 for p in range(100) for method in ('clean_target', 'Ours-ERT', 'MPC-Attack')}
        entries = [dict(pair_id=p, method=method, path=Path(method) / str(p), image_sha256='a')
                   for method in ('clean_target', *m.METHODS) for p in range(100)]
        generator = types.SimpleNamespace(generate_batch=lambda paths: calls.append(paths) or [{'status': 'ok', 'caption': 'new'}])
        captions = types.SimpleNamespace(missing_packages=lambda _: [], default_factory=lambda *a, **kw: generator,
                                         _generation_protocol=lambda *_: {'prompt': 'fixture'}, _free_gpu=lambda: None)
        m.modules = lambda: (None, captions, None)
        m.items = lambda: entries
        m.validate_captions = lambda *a: dict(seeds)
        m.Store = lambda: types.SimpleNamespace(sync=lambda _: None)
        with tempfile.TemporaryDirectory() as folder:
            m.ROOT = Path(folder)
            output = m.ROOT / 'out/captions/internvl.jsonl'
            output.parent.mkdir(parents=True)
            output.write_text(''.join(json.dumps(r) + '\n' for r in seeds.values()))
            m.caption('internvl', True)
            rows = [json.loads(l) for l in output.read_text().splitlines()]
            self.assertEqual(len(calls), 1)
            self.assertEqual(str(calls[0][0]), str(Path('A_10V') / '0'))
            self.assertEqual(rows[:300], list(seeds.values()))
            self.assertEqual(rows[-1]['method'], 'A_10V')


if __name__ == '__main__':
    unittest.main()
