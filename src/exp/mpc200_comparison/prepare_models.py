"""Download only the pinned surrogate files on MoLab, before timed construction."""
import argparse
import importlib.util
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    if sys.platform != 'linux' or not Path('/marimo').is_dir():
        raise RuntimeError('Weight preparation is restricted to MoLab')
    spec = importlib.util.spec_from_file_location('prepare_ladder', a.root/'code/exp1_osrt_no_ot/vendor/ladder.py')
    ladder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ladder)
    ladder.prepare_snapshots(a.root/'hf_cache')
    print('PINNED_SURROGATE_PREPARATION_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
