"""Runs the official PRAF script with its compat copies first on sys.path (MoLab, inside the Exp28 bundle).

  python baseline_launch.py --method praf -- <official script arguments>

The bundle layout is code/baselines/praf/ (upstream files, byte-identical) and code/baselines/praf_compat/ (the compat
copies, see compat_rules.py). sys.path becomes [compat, upstream, ...] with this launcher's own folder removed, so
`import config_schema`, `import surrogates` and `import utils` resolve to the compat copies, and the upstream folder supplies
everything else (config/ for PRAF's Hydra). The launcher refuses to run when a module did not resolve into the compat
folder. Nothing is installed; a missing package stops the script with ImportError.

MPCAttack is not run in Exp28 (its 100 saved images are bundled and verified instead; see methods.import_mpc_bundle).
"""
import argparse
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = {
    'praf': dict(compat='baselines/praf_compat', upstream='baselines/praf',
                 script='1_PRAF-Attack.py', in_compat=False),
}


def prepare_path(method, code_dir=HERE):
    """Puts compat first and upstream second; returns (script path, compat dir, upstream dir)."""
    spec = METHODS[method]
    compat = (code_dir / spec['compat']).resolve()
    upstream = (code_dir / spec['upstream']).resolve()
    script_dir = compat if spec['in_compat'] else upstream
    script = script_dir / spec['script']
    if not script.is_file():
        raise FileNotFoundError(f'missing {script}')
    own = str(code_dir.resolve())
    rest = [p for p in sys.path if os.path.abspath(p or '.') != own]
    sys.path[:] = [str(compat), str(upstream)] + rest
    return script, compat, upstream


def check_resolved(compat):
    """config_schema and surrogates must come from the compat folder."""
    import config_schema  # noqa: F401  (compat copy)
    import surrogates  # noqa: F401
    for module in (sys.modules['config_schema'], sys.modules['surrogates']):
        location = Path(module.__file__).resolve()
        if compat not in location.parents:
            raise RuntimeError(f'{module.__name__} resolved to {location}, not to {compat}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=sorted(METHODS), required=True)
    parser.add_argument('official', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    official = args.official[1:] if args.official[:1] == ['--'] else args.official
    script, compat, upstream = prepare_path(args.method)
    check_resolved(compat)
    sys.argv = [str(script), *official]
    runpy.run_path(str(script), run_name='__main__')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
