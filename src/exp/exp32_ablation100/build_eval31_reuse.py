"""Offline packaging of existing Exp31 captions/scores; no model or API imports."""
import hashlib
import json
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / 'outputs/exp32_ablation100_20261219'
MODELS = ('gpt54', 'internvl', 'gemma4_e4b', 'qwen3_vl')
REUSED = ('clean_target', 'Ours-ERT', 'MPC-Attack')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    members, expected, source_files = {}, {}, {}
    for method, archive_name in (('clean_target', 'clean_target.zip'), ('Ours-ERT', 'Ours-ERT.zip'),
                                 ('MPC-Attack', 'MPC-Attack.zip')):
        path = REPO / 'outputs/exp31_eval_bundle' / archive_name
        source_files[str(path.relative_to(REPO))] = sha(path.read_bytes())
        expected[method] = {}
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.lower().endswith('.png') or not Path(name).stem.isdigit():
                    continue
                pair = int(Path(name).stem)
                if pair not in range(100):
                    continue
                data = archive.read(name)
                assert pair not in expected[method]
                expected[method][pair] = sha(data)
                if method == 'MPC-Attack':
                    members[f'inputs/MPC-Attack/{pair:04d}.png'] = data
        assert set(expected[method]) == set(range(100)), method
    raw_seed_hashes, seed_score_hashes = {}, {}
    for model in MODELS:
        path = REPO / 'outputs/exp31_eval_run/captions' / f'{model}.jsonl'
        source_files[str(path.relative_to(REPO))] = sha(path.read_bytes())
        rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
        rows = [row for row in rows if row['pair_id'] in range(100) and row['method'] in REUSED]
        table = {(row['pair_id'], row['method']): row for row in rows}
        assert len(rows) == len(table) == 300
        for row in rows:
            assert row['model'] == model and row['status'] == 'ok' and row['caption']
            assert row['image_sha256'] == expected[row['method']][row['pair_id']]
            raw_seed_hashes[f"{model}/{row['method']}/{row['pair_id']}"] = sha(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())
        members[f'seed/captions/{model}.jsonl'] = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode()
        path = REPO / 'outputs/exp31_eval_run/judge' / f'{model}.jsonl'
        source_files[str(path.relative_to(REPO))] = sha(path.read_bytes())
        scores = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
        scores = [r for r in scores if r['identity']['pair_id'] in range(100) and r['identity']['method'] in REUSED[1:]]
        assert len(scores) == 200 and len({r['key'] for r in scores}) == 200
        for row in scores:
            identity = row['identity']; pair, method = identity['pair_id'], identity['method']
            assert identity['judge'] == 'gpt-4o-mini' and identity['model'] == model
            assert identity['reference_caption'] == table[(pair, 'clean_target')]['caption']
            assert identity['candidate_caption'] == table[(pair, method)]['caption']
            assert sha(json.dumps(identity, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()) == row['key']
            seed_score_hashes[row['key']] = sha(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())
        members[f'seed/judge/{model}.jsonl'] = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in scores).encode()
    code_zip = REPO / 'outputs/exp31_eval_bundle/eval31_code.zip'
    source_files[str(code_zip.relative_to(REPO))] = sha(code_zip.read_bytes())
    with zipfile.ZipFile(code_zip) as archive:
        for name in archive.namelist():
            if not name.endswith('/'):
                members['code/' + name] = archive.read(name)
    authority = dict(schema='exp32-eval31-reuse-v1', pairs=list(range(100)), judge='gpt-4o-mini',
                     models=MODELS, methods=('A_10V', 'B_10V_OT', 'Ours-ERT', 'MPC-Attack'),
                     source_files=source_files, expected_images=expected, seed_caption_hashes=raw_seed_hashes,
                     seed_score_hashes=seed_score_hashes,
                     reused_captions=1200, reused_scores=800, new_captions=800, new_scores=800,
                     gpt54_missing_row_protocol_provenance='Unmodified eval31.py::_gpt_call in the source code ZIP; do not fabricate fields in historical rows')
    members['REUSE_AUTHORITY.json'] = json.dumps(authority, indent=1, ensure_ascii=False).encode()
    members['REUSE_BUNDLE_MANIFEST.json'] = json.dumps({name: sha(data) for name, data in members.items()}, indent=1).encode()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'exp32_eval31_reuse_seed.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    print(json.dumps(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path.read_bytes()), reused_scores=800)))


if __name__ == '__main__':
    main()
