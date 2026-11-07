"""Version and persist source-only experiment repairs alongside checkpoint caches."""
import base64
import hashlib
from pathlib import Path

from workflow import read_json, write_json


def repair_cache(cache_dir):
    import marimo as mo

    @mo.persistent_cache(save_path=str(Path(cache_dir) / "repairs"), method="json")
    def cached_repair(repair_id, root_path):
        import json
        from pathlib import Path
        return json.loads((Path(root_path) / "repairs" / f"repair_{repair_id:03d}.json").read_text())

    return cached_repair


def record_source_repair(root, repair_id, relative_files, reason):
    root = Path(root).resolve()
    config = read_json(root / "molab_config.json")
    files = {}
    for relative in relative_files:
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path.suffix != ".py":
            raise ValueError("Only experiment Python source repairs can be recorded")
        data = path.read_bytes()
        files[relative] = dict(sha256=hashlib.sha256(data).hexdigest(), base64=base64.b64encode(data).decode())
    value = dict(repair_id=repair_id, reason=reason, files=files)
    path = root / "repairs" / f"repair_{repair_id:03d}.json"
    if path.exists() and read_json(path) != value:
        raise ValueError("Repair IDs are immutable")
    write_json(path, value)
    return repair_cache(config["persistent_cache_dir"])(repair_id, str(root))


def apply_source_repairs(root, cache_dir):
    root = Path(root).resolve()
    cached = repair_cache(cache_dir)
    applied = []
    for repair_id in range(1, 101):
        try:
            value = cached(repair_id, str(root))
        except FileNotFoundError:
            break
        for relative, record in value["files"].items():
            path = (root / relative).resolve()
            data = base64.b64decode(record["base64"])
            if not path.is_relative_to(root) or hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError("Source repair verification failed")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        write_json(root / "repairs" / f"repair_{repair_id:03d}.json", value)
        applied.append(repair_id)
    return applied
