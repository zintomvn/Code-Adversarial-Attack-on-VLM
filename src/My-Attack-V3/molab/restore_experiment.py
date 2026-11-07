"""Restore completed samples from the experiment's supported Molab cache."""
import argparse
import fcntl
from pathlib import Path

from persistent_backup import PersistentBackup
from source_repairs import apply_source_repairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/marimo/outputs/n200_negatives_v3")
    parser.add_argument("--cache", default="/marimo/__marimo__/cache/my_attack_v3_n200_v3")
    parser.add_argument("--run_name", default="n200_v3_20261105")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        backup = PersistentBackup(root, args.cache, args.run_name)
        samples = backup.restore()
        repairs = apply_source_repairs(root, args.cache)
        print(f"Restored {len(samples)} completed samples to {root}")
        print(f"Applied verified source repairs: {repairs}")


if __name__ == "__main__":
    main()
