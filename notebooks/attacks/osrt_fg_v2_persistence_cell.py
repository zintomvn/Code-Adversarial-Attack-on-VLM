"""Paste as a MoLab notebook cell; model-free durable completed-pair snapshots."""
import marimo as fgv2_cache_ui


@fgv2_cache_ui.persistent_cache
def fgv2_persist_completed_pair(run_name, arm, pair_name, receipt_sha256):
    from pathlib import Path
    from io import BytesIO
    from zipfile import ZipFile, ZIP_DEFLATED
    import hashlib
    import json

    if run_name != "osrt_fg_v2_anchor_grounded_n20/production":
        raise ValueError("Unexpected v2 run")
    if arm != "FGV2_anchor" or pair_name not in {f"{i:04d}" for i in range(20)}:
        raise ValueError("Unexpected v2 arm or pair")
    root = Path("/marimo") / run_name
    pair = root / arm / pair_name
    receipt_path = pair / "receipt.json"
    receipt_raw = receipt_path.read_bytes()
    sha = lambda data: hashlib.sha256(data).hexdigest()
    if sha(receipt_raw) != receipt_sha256:
        raise ValueError("Completed receipt changed")
    receipt = json.loads(receipt_raw)
    if receipt.get("status") != "complete" or receipt.get("steps") != 300:
        raise ValueError("Pair is not a completed 300-step endpoint")
    if sha((pair / "adv.png").read_bytes()) != receipt["adv_sha256"]:
        raise ValueError("Adversarial image differs from its receipt")
    files = [p for p in pair.rglob("*") if p.is_file()]
    files += [root / "protocol.json", root / "attack_index.json"]
    files += [root / "clean" / role / (pair_name + ".png") for role in ("source", "target")]
    audit = root / "fact_audit" / (pair_name + ".json")
    if not audit.is_file():
        raise ValueError("Actual fact audit must accompany the checkpoint")
    files += [audit]
    code = root.parent / "code"
    files += [p for p in (code / "config_n20.json", code / "BUNDLE_SHA256.json") if p.is_file()]
    stream = BytesIO()
    manifest = {}
    with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            if not path.is_file() or not path.resolve().is_relative_to(root.parent.resolve()):
                raise ValueError("Checkpoint member escaped the isolated experiment")
            name = str(path.relative_to(Path("/marimo")))
            data = path.read_bytes()
            manifest[name] = sha(data)
            archive.writestr(name, data)
        archive.writestr("MANIFEST.json", json.dumps(manifest, indent=2))
    payload = stream.getvalue()
    return {"schema": "osrt-fgv2-completed-pair-cache-v1", "run": run_name,
            "config": arm, "pair": pair_name, "receipt_sha256": receipt_sha256,
            "zip_sha256": sha(payload), "zip": payload, "files": manifest}


def fgv2_start_persistence(cache_function):
    import builtins
    from pathlib import Path
    from datetime import datetime, timezone
    import hashlib
    import json
    import threading
    import time

    run_name = "osrt_fg_v2_anchor_grounded_n20/production"
    root = Path("/marimo") / run_name
    status_path = root.parent / "persistence_status.json"

    def watch():
        seen = {}
        errors = []
        while True:
            for receipt in sorted(root.glob("FGV2_anchor/*/receipt.json")):
                try:
                    raw = receipt.read_bytes()
                    value = json.loads(raw)
                    digest = hashlib.sha256(raw).hexdigest()
                    if value.get("status") != "complete" or seen.get(str(receipt)) == digest:
                        continue
                    payload = cache_function(run_name, "FGV2_anchor", receipt.parent.name, digest)
                    if payload["receipt_sha256"] != digest:
                        raise ValueError("Persistent receipt identity differs")
                    seen[str(receipt)] = digest
                except Exception as error:
                    errors.append({"pair": receipt.parent.name,
                                   "error": type(error).__name__ + ": " + str(error)[:200]})
            root.parent.mkdir(parents=True, exist_ok=True)
            state = {"updated_utc": datetime.now(timezone.utc).isoformat(),
                     "completed_cached": len(seen), "errors": errors[-10:]}
            temporary = status_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(state, indent=2))
            temporary.replace(status_path)
            time.sleep(20)

    existing = getattr(builtins, "_fgv2_persistence_thread", None)
    if existing is None or not existing.is_alive():
        existing = threading.Thread(target=watch, name="fgv2_pair_persistence", daemon=True)
        builtins._fgv2_persistence_thread = existing
        existing.start()
    return {"watcher_alive": existing.is_alive(), "status_path": str(status_path)}


fgv2_start_persistence(fgv2_persist_completed_pair)
