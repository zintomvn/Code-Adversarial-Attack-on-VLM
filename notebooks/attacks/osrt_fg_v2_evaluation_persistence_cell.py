"""MoLab notebook cell: persist only v2 evaluation artifacts, never weights."""
import marimo as fgv2_eval_ui


@fgv2_eval_ui.persistent_cache
def fgv2_persist_evaluation_snapshot(run_name, snapshot_sha256, payload):
    import hashlib
    if run_name != "osrt_fg_v2_anchor_grounded_n20/evaluation":
        raise ValueError("Unexpected v2 evaluation run")
    if hashlib.sha256(payload).hexdigest() != snapshot_sha256:
        raise ValueError("Evaluation snapshot checksum differs")
    return {"schema": "osrt-fgv2-evaluation-cache-v1", "run": run_name,
            "zip_sha256": snapshot_sha256, "zip": payload}


def fgv2_start_evaluation_persistence(cache_function):
    import builtins
    from datetime import datetime, timezone
    from io import BytesIO
    from pathlib import Path
    from zipfile import ZipFile, ZIP_DEFLATED
    import hashlib
    import json
    import threading
    import time

    root = Path("/marimo/osrt_fg_v2_anchor_grounded_n20")

    def watch():
        previous = None
        snapshots = 0
        errors = []
        while True:
            try:
                paths = [p for p in sorted((root / "evaluation").rglob("*"))
                         if p.is_file() and p.suffix in (".json", ".jsonl", ".csv")]
                if paths:
                    blobs = {p.relative_to(root).as_posix(): p.read_bytes() for p in paths}
                    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in blobs.items()}
                    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
                    if identity != previous:
                        stream = BytesIO()
                        with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
                            for name, data in blobs.items():
                                archive.writestr(name, data)
                            archive.writestr("MANIFEST.json", json.dumps(manifest, indent=2))
                        payload = stream.getvalue()
                        digest = hashlib.sha256(payload).hexdigest()
                        saved = cache_function("osrt_fg_v2_anchor_grounded_n20/evaluation", digest, payload)
                        if saved["zip_sha256"] != digest:
                            raise ValueError("Persistent evaluation identity differs")
                        snapshots += 1
                        previous = identity
                        state = {"updated_utc": datetime.now(timezone.utc).isoformat(),
                                 "snapshots": snapshots, "last_zip_sha256": digest,
                                 "files": list(manifest), "bytes": len(payload), "errors": errors[-10:]}
                        temporary = root / "evaluation_persistence_status.tmp"
                        temporary.write_text(json.dumps(state, indent=2))
                        temporary.replace(root / "evaluation_persistence_status.json")
            except Exception as error:
                errors.append(type(error).__name__ + ": " + str(error)[:200])
                root.mkdir(parents=True, exist_ok=True)
                (root / "evaluation_persistence_status.json").write_text(json.dumps(
                    {"snapshots": snapshots, "errors": errors[-10:]}))
            time.sleep(20)

    existing = getattr(builtins, "_fgv2_evaluation_persistence_thread", None)
    if existing is None or not existing.is_alive():
        existing = threading.Thread(target=watch, name="fgv2_evaluation_persistence", daemon=True)
        builtins._fgv2_evaluation_persistence_thread = existing
        existing.start()
    return {"evaluation_watcher_alive": existing.is_alive()}


fgv2_start_evaluation_persistence(fgv2_persist_evaluation_snapshot)
