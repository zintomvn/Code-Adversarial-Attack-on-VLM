"""Persist the completed evaluation archive without embedding credentials or notebooks."""
import argparse
import base64
import hashlib
import json
import time
from pathlib import Path


def make_archive_cache(cache_dir):
    import marimo as mo

    @mo.persistent_cache(save_path=str(cache_dir), method="json")
    def archive(run_name, root_path):
        import base64
        import hashlib
        import io
        import json
        import zipfile
        from pathlib import Path
        root = Path(root_path)
        config = json.loads((root / "molab_config.json").read_text())
        expected = config["attack"]["num_samples"]
        markers = list((root / "checkpoints").glob("*/attack_complete.json"))
        if len(markers) != expected:
            raise ValueError("Cannot finalize an incomplete attack")
        for model in config["evaluation"]["models"]:
            summary = json.loads((root / "evaluation" / model.replace(" ", "_") / "summary.json").read_text())
            if not summary["complete"] or summary["judged"] != expected:
                raise ValueError("Cannot finalize an incomplete evaluation")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as output:
            for path in root.glob("*.json"):
                output.write(path, path.relative_to(root).as_posix())
            for directory in (root / "evaluation", root / "code", root / "img"):
                for path in directory.rglob("*"):
                    if path.is_file() and "__pycache__" not in path.parts:
                        output.write(path, path.relative_to(root).as_posix())
            for marker in markers:
                for path in marker.parent.rglob("*"):
                    if path.is_file() and (path.suffix == ".json" or path.name in {"source.png", "target.png"}):
                        output.write(path, path.relative_to(root).as_posix())
        value = buffer.getvalue()
        return dict(run_name=run_name, samples=expected, sha256=hashlib.sha256(value).hexdigest(),
                    zip_base64=base64.b64encode(value).decode())

    return archive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/marimo/outputs/n200_negatives_v3")
    parser.add_argument("--cache", default="/marimo/__marimo__/cache/my_attack_v3_n200_v3/final")
    parser.add_argument("--run_name", default="n200_v3_20261105")
    parser.add_argument("--output", default="/marimo/attack_results_n200_v3.zip")
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    if not args.restore:
        while True:
            path = root / "status.json"
            status = json.loads(path.read_text()) if path.exists() else {}
            if status.get("stage") == "complete":
                break
            if status.get("stage") == "failed":
                raise RuntimeError("Experiment stopped; completed checkpoints remain cached")
            time.sleep(20)
    cached = make_archive_cache(Path(args.cache))(args.run_name, str(root))
    data = base64.b64decode(cached["zip_base64"])
    if hashlib.sha256(data).hexdigest() != cached["sha256"]:
        raise ValueError("Final archive checksum mismatch")
    Path(args.output).write_bytes(data)
    print("FINAL_ARCHIVE_SAVED", args.output, "SAMPLES", cached["samples"], flush=True)


if __name__ == "__main__":
    main()
