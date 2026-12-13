"""Bundle code and clean/saved image artifacts; never include model weights."""
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    repo = Path(__file__).resolve().parents[3]
    output = repo / 'outputs/mpc200_comparison_20261206'
    bundle = output / 'molab_bundle.zip'
    groups = ('mpc200_comparison', 'exp1_osrt_no_ot', 'exp15_18_support_optimization', 'exp25_cg1')
    with ZipFile(bundle, 'w', ZIP_DEFLATED, compresslevel=1) as archive:
        for group in groups:
            root = repo / 'src/exp' / group
            for path in root.rglob('*.py'):
                if '__pycache__' not in path.parts:
                    archive.write(path, 'code/' + group + '/' + path.relative_to(root).as_posix())
        archive.write(repo / 'notebooks/evaluation/exp22_fixed_cache_recovery.py', 'code/exp22_fixed_cache_recovery.py')
        for path in (output / 'cohort').rglob('*'):
            if path.is_file():
                archive.write(path, 'cohort/' + path.relative_to(output / 'cohort').as_posix())
    print(bundle)
    print(hashlib.sha256(bundle.read_bytes()).hexdigest(), bundle.stat().st_size)


if __name__ == '__main__':
    main()
