"""Runs the unchanged Exp27 attack.py (arm E27C_10V_ERT) for the Exp28 cohort. Run from the bundle code folder:

  python ert_launch.py --input-dir <inputs> --output-dir <run> --pairs 0 3 ... --arms E27C_10V_ERT --steps 300 --lane a

attack.py is imported as-is (byte-identical copy, see COPIES_SHA256.json). Three module attributes are widened before
main() runs; none of them is part of the update:
  COHORT_PAIRS   20..59 -> 0..99 (main() checks the requested pairs against it)
  DIAG_EVERY, PANEL_EVERY  50 -> 100: diagnostics and panels are logging only (fake-model test in tests/test_exp28.py
                 proves the per-step update is identical with diagnostics on and off).
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP28_PAIRS = tuple(range(0, 100))
EXP28_DIAG_EVERY = 100
EXP28_PANEL_EVERY = 100


def load_attack(path=HERE / 'attack.py'):
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location('exp28_attack_copy', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def widen(module):
    module.COHORT_PAIRS = EXP28_PAIRS
    module.DIAG_EVERY = EXP28_DIAG_EVERY
    module.PANEL_EVERY = EXP28_PANEL_EVERY
    return module


def main(argv=None):
    module = widen(load_attack())
    return module.main(argv if argv is not None else sys.argv[1:])


if __name__ == '__main__':
    raise SystemExit(main())
