"""Cache completed experiment artifacts through Molab's supported persistent cache."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

from workflow import digest, read_json, sha, write_json


def make_cached_snapshots(root, cache_dir):
    import marimo as mo

    @mo.persistent_cache(save_path=str(cache_dir / "metadata"), method="json")
    def metadata(run_name, root_path):
        import base64
        import hashlib
        import json
        from pathlib import Path
        root = Path(root_path)
        config = json.loads((root / "molab_config.json").read_text())
        source = root / "code"
        files = {str(p.relative_to(source)): base64.b64encode(p.read_bytes()).decode()
                 for p in source.rglob("*") if p.is_file()
                 and "__pycache__" not in p.parts and p.suffix in {".py", ".json", ".txt"}}
        from torchvision.datasets import ImageFolder
        args = config["attack"]
        samples = ImageFolder(args["cle_data_path"]).samples
        selected = samples[args["start_index"]:args["start_index"] + args["num_samples"]]
        return dict(run_name=run_name, config=config, source_files=files,
                    config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                    sample_ids=[Path(p).stem for p, _ in selected])

    @mo.persistent_cache(save_path=str(cache_dir / "samples"), method="json")
    def sample(sample_id, config_sha256, root_path):
        import base64
        import hashlib
        import io
        import json
        import zipfile
        from pathlib import Path
        root = Path(root_path)
        directory = root / "checkpoints" / sample_id
        marker = directory / "attack_complete.json"
        if not marker.is_file():
            raise FileNotFoundError(f"Sample {sample_id} is not complete")
        completion = json.loads(marker.read_text())
        adversarial = Path(completion["adversarial_path"])
        if hashlib.sha256(adversarial.read_bytes()).hexdigest() != completion["image_sha256"]:
            raise ValueError(f"Completed PNG changed before backup: {sample_id}")
        saved = json.loads((directory / "config.json").read_text())
        if saved["args"] != json.loads((root / "molab_config.json").read_text())["attack"]:
            raise ValueError("Checkpoint belongs to another attack configuration")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            archive.write(adversarial, adversarial.relative_to(root).as_posix())
            for path in directory.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(root).as_posix())
        data = buffer.getvalue()
        return dict(sample_id=sample_id, config_sha256=config_sha256,
                    archive_sha256=hashlib.sha256(data).hexdigest(),
                    archive_base64=base64.b64encode(data).decode())

    @mo.persistent_cache(save_path=str(cache_dir / "evaluation"), method="json")
    def evaluation(relative_path, file_sha256, root_path):
        import base64
        import hashlib
        from pathlib import Path
        root = Path(root_path)
        path = root / relative_path
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != file_sha256:
            raise ValueError("Evaluation file changed while backing up")
        return dict(relative_path=relative_path, sha256=file_sha256,
                    base64=base64.b64encode(data).decode())

    return metadata, sample, evaluation


class PersistentBackup:
    def __init__(self, root, cache_dir, run_name):
        self.root = Path(root).resolve()
        self.cache_dir = Path(cache_dir)
        self.metadata, self.sample, self.evaluation = make_cached_snapshots(self.root, self.cache_dir)
        self.run = self.metadata(run_name, str(self.root))
        self.saved = set()
        self.evaluation_saved = {}

    def sync(self):
        for marker in sorted((self.root / "checkpoints").glob("*/attack_complete.json")):
            sample_id = marker.parent.name
            if sample_id not in self.saved:
                cached = self.sample(sample_id, self.run["config_sha256"], str(self.root))
                archive = base64.b64decode(cached["archive_base64"])
                if hashlib.sha256(archive).hexdigest() != cached["archive_sha256"]:
                    raise ValueError("Persistent checkpoint cache verification failed")
                self.saved.add(sample_id)
        for path in (self.root / "evaluation").glob("*/*"):
            if path.is_file() and path.suffix in {".json", ".csv"}:
                relative = path.relative_to(self.root).as_posix()
                checksum = sha(path)
                if self.evaluation_saved.get(relative) != checksum:
                    try:
                        self.evaluation(relative, checksum, str(self.root))
                    except ValueError:
                        continue  # A writer atomically replaced this file; retry next heartbeat.
                    self.evaluation_saved[relative] = checksum
        write_json(self.root / "backup_status.json", dict(
            method="marimo.persistent_cache", cache_dir=str(self.cache_dir),
            completed_backed_up=len(self.saved), sample_ids=sorted(self.saved),
            evaluation_files=len(self.evaluation_saved)))
        return len(self.saved)

    def restore(self):
        self.root.mkdir(parents=True, exist_ok=True)
        write_json(self.root / "molab_config.json", self.run["config"])
        for relative, encoded in self.run["source_files"].items():
            path = self.root / "code" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(encoded))
        restored = []
        for sample_id in self.run["sample_ids"]:
            try:
                cached = self.sample(sample_id, self.run["config_sha256"], str(self.root))
            except FileNotFoundError:
                continue
            data = base64.b64decode(cached["archive_base64"])
            if hashlib.sha256(data).hexdigest() != cached["archive_sha256"]:
                raise ValueError("Cached checkpoint archive hash mismatch")
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for info in archive.infolist():
                    destination = (self.root / info.filename).resolve()
                    if not destination.is_relative_to(self.root):
                        raise ValueError("Checkpoint archive contains an unsafe path")
                    if info.is_dir():
                        continue
                    content = archive.read(info)
                    if destination.exists() and destination.read_bytes() != content:
                        raise ValueError(f"Conflicting local checkpoint: {destination}")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(content)
            restored.append(sample_id)
        self.saved.update(restored)
        return restored
