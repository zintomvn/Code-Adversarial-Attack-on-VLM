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
    allowed = {'.py', '.md', '.txt', '.json', '.html'}
    files = [path for path in sorted(root.rglob('*')) if path.is_file() and
             path.suffix in allowed and not any(part in ('__pycache__', 'outputs', '.venv')
                                               for part in path.relative_to(root).parts)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {str(path.relative_to(root)).replace('\\', '/'): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in files}
    with ZipFile(args.output, 'w', ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, str(path.relative_to(root)))
        archive.writestr('BUNDLE_SHA256.json', json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'path': str(args.output.resolve()), 'files': len(files),
                      'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
