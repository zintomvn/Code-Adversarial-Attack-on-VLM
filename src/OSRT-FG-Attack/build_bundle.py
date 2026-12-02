"""Build a code-only portable MoLab ZIP; never package credentials or weights."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    top_level = ('attack.py', 'augment.py', 'core.py', 'models.py', 'local_ot.py',
                 'phrases.py', 'grounding.py', 'evaluation.py', 'verify_run.py', 'build_bundle.py', 'requirements.txt',
                 'config_n20.json', 'README.md')
    files = [root / name for name in top_level]
    files.extend(sorted((root / 'tests').glob('test_*.py')))
    files.extend(root / 'vendor' / name for name in
                 ('ladder.py', 'foa_base.py', 'eval_protocol_v32.py', 'sit_provenance.json'))
    for path in files:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f'Missing or symlinked bundle source: {path}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {str(path.relative_to(root)).replace('\\', '/'): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in files}
    plan = root.parents[1] / 'docs/research/hypo/2026-11-29-osrt-finegrained-n20-plan.md'
    if not plan.is_file():
        raise ValueError('Research plan missing from repository')
    manifest['PROTOCOL_PLAN.md'] = hashlib.sha256(plan.read_bytes()).hexdigest()
    with ZipFile(args.output, 'w', ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, str(path.relative_to(root)))
        archive.write(plan, 'PROTOCOL_PLAN.md')
        archive.writestr('BUNDLE_SHA256.json', json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'path': str(args.output.resolve()), 'files': len(manifest),
                      'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
