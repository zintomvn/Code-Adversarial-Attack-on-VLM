"""MoLab notebook definitions: explicit disk-backed pair archives and readable progress."""
import marimo as e741_ui

@e741_ui.persistent_cache(save_path="/marimo/__marimo__/cache/e741_pair_archive_store_v1")
def e741_persist_pair(stage, arm, pair_id, receipt_sha256):
    from pathlib import Path
    from zipfile import ZipFile, ZIP_DEFLATED
    from io import BytesIO
    import hashlib, json, re
    root = Path("/marimo/osrt_exp7_exp41_n20_20261202")
    allowed = ("E7_OSRT_full_frame_gradient", "E41_OSRT_crop_multi_resolution")
    is_smoke = bool(re.fullmatch(r"smoke_[0-9]{10,24}", stage))
    if (stage != "production" and not is_smoke) or arm not in allowed or pair_id not in range(20):
        raise ValueError("Unexpected checkpoint identity")
    run = root / "attempts" / stage.removeprefix("smoke_") / "smoke" / arm if is_smoke else root / stage / arm
    pair = run / arm / f"{pair_id:04d}"
    raw = (pair / "receipt.json").read_bytes()
    receipt = json.loads(raw)
    sha = lambda blob: hashlib.sha256(blob).hexdigest()
    expected_steps = 3 if is_smoke else 300
    if sha(raw) != receipt_sha256 or receipt.get("status") != "complete" or receipt.get("steps") != expected_steps:
        raise ValueError("Incomplete or changed checkpoint")
    if receipt.get("config_id") != arm or receipt.get("pair_id") != pair_id:
        raise ValueError("Receipt identity differs")
    protocol = json.loads((run/"protocol.json").read_text())
    index = json.loads((run/"attack_index.json").read_text())
    selected = [r for r in index.get("runs",[]) if (r.get("config_id"),r.get("pair_id")) == (arm,pair_id)]
    if len(selected) != 1 or index.get("protocol") != protocol:
        raise RuntimeError("Attack index not yet committed for completed pair; retry")
    entry = selected[0]
    if (protocol.get("fingerprint") != receipt["fingerprint"] or protocol.get("steps") != expected_steps
            or protocol.get("configs") != [arm] or entry.get("status") != "complete"
            or entry.get("steps") != expected_steps or entry.get("adv_sha256") != receipt["adv_sha256"]
            or Path(entry["receipt_path"]).resolve() != (pair/"receipt.json").resolve()
            or Path(entry["adversarial_path"]).resolve() != (pair/"adv.png").resolve()):
        raise ValueError("Protocol/index/receipt identities differ")
    code_manifest = json.loads((root/"code/BUNDLE_SHA256.json").read_text())
    if any(protocol.get("code_sha256",{}).get(n) != d for n,d in code_manifest.items() if n.endswith(".py")):
        raise ValueError("Protocol code identity differs")
    if sha((pair / "adv.png").read_bytes()) != receipt["adv_sha256"]:
        raise ValueError("PNG differs from receipt")
    for role in ("source","target"):
        path = run/"clean"/role/f"{pair_id:04d}.png"
        if (Path(entry[role+"_path"]).resolve() != path.resolve()
                or sha(path.read_bytes()) != receipt[role+"_sha256"]
                or receipt.get("saved_image_sha256",{}).get(role) != receipt[role+"_sha256"]):
            raise ValueError("Clean image identity differs")
    if receipt.get("saved_image_sha256",{}).get("adversarial") != receipt["adv_sha256"]:
        raise ValueError("Adversarial saved image identity differs")
    files = [p for p in pair.rglob("*") if p.is_file()]
    files += [run / "protocol.json", run / "attack_index.json", root / "code/BUNDLE_SHA256.json"]
    files += [run / "clean" / role / f"{pair_id:04d}.png" for role in ("source", "target")]
    stream = BytesIO()
    manifest = {}
    with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Missing or escaped checkpoint member")
            if path.suffix not in (".png", ".json", ".jsonl"):
                raise ValueError("Unexpected checkpoint file")
            name = path.relative_to(root).as_posix()
            data = path.read_bytes()
            manifest[name] = sha(data)
            archive.writestr(name, data)
        archive.writestr("MANIFEST.json", json.dumps(manifest, indent=2))
    payload = stream.getvalue()
    return dict(schema="e741-pair-archive-v1", stage=stage, arm=arm, pair=pair_id,
                receipt_sha256=receipt_sha256, zip_sha256=sha(payload), zip=payload, members=manifest,
                fingerprint=receipt["fingerprint"], adv_sha256=receipt["adv_sha256"],
                code_manifest_sha256=sha((root/"code/BUNDLE_SHA256.json").read_bytes()))

@e741_ui.persistent_cache(save_path="/marimo/__marimo__/cache/e741_eval_archive_store_v1")
def e741_persist_evaluation(identity, payload):
    import hashlib
    if hashlib.sha256(payload).hexdigest() != identity:
        raise ValueError("Evaluation archive identity changed")
    return dict(schema="e741-eval-archive-v1", zip_sha256=identity, zip=payload)

def e741_start_watchers(pair_cache, eval_cache):
    from pathlib import Path
    from zipfile import ZipFile, ZIP_DEFLATED
    from io import BytesIO
    from datetime import datetime, timezone
    import builtins, hashlib, json, pickle, threading, time
    root = Path("/marimo/osrt_exp7_exp41_n20_20261202")
    root.mkdir(exist_ok=True)
    store = Path("/marimo/__marimo__/cache/e741_pair_archive_store_v1")
    def atomic(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(value, indent=2))
        temp.replace(path)
    def verify_payload(payload):
        blob = payload["zip"]
        if hashlib.sha256(blob).hexdigest() != payload["zip_sha256"]:
            raise ValueError("Restored archive SHA mismatch")
        with ZipFile(BytesIO(blob)) as archive:
            if archive.testzip() is not None:
                raise ValueError("Restored archive CRC mismatch")
            manifest = json.loads(archive.read("MANIFEST.json"))
            for name, digest in manifest.items():
                if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                    raise ValueError("Restored member SHA mismatch")
            stage, arm, pair = payload["stage"], payload["arm"], payload["pair"]
            run = root/"attempts"/stage.removeprefix("smoke_")/"smoke"/arm if stage.startswith("smoke_") else root/"production"/arm
            prefix = run.relative_to(root).as_posix()+"/"
            pair_prefix = prefix+arm+f"/{pair:04d}/"
            receipt_raw = archive.read(pair_prefix+"receipt.json")
            receipt = json.loads(receipt_raw)
            protocol = json.loads(archive.read(prefix+"protocol.json"))
            index = json.loads(archive.read(prefix+"attack_index.json"))
            expected = 3 if stage.startswith("smoke_") else 300
            if (hashlib.sha256(receipt_raw).hexdigest() != payload["receipt_sha256"]
                    or receipt_raw != (run/arm/f"{pair:04d}/receipt.json").read_bytes()
                    or receipt.get("config_id") != arm or receipt.get("pair_id") != pair
                    or receipt.get("steps") != expected or receipt.get("status") != "complete"
                    or receipt["fingerprint"] != protocol.get("fingerprint")
                    or receipt["fingerprint"] != payload["fingerprint"] or index.get("protocol") != protocol):
                raise ValueError("Restored receipt/protocol identity differs")
            if archive.read("code/BUNDLE_SHA256.json") != (root/"code/BUNDLE_SHA256.json").read_bytes():
                raise ValueError("Restored code manifest differs")
            entry = [r for r in index["runs"] if (r["config_id"],r["pair_id"]) == (arm,pair)]
            if len(entry) != 1 or entry[0]["adv_sha256"] != receipt["adv_sha256"]:
                raise ValueError("Restored index missing pair")
            if hashlib.sha256(archive.read(pair_prefix+"adv.png")).hexdigest() != receipt["adv_sha256"]:
                raise ValueError("Restored PNG receipt identity differs")
            for role in ("source","target"):
                if hashlib.sha256(archive.read(prefix+f"clean/{role}/{pair:04d}.png")).hexdigest() != receipt[role+"_sha256"]:
                    raise ValueError("Restored clean PNG identity differs")
        return blob
    def disk_restore(sha):
        for path in sorted(store.rglob("*.pickle"), key=lambda p: p.stat().st_mtime, reverse=True):
            cached = pickle.loads(path.read_bytes())
            payload = cached.meta.get("return") if hasattr(cached, "meta") else None
            if isinstance(payload, dict) and payload.get("zip_sha256") == sha:
                return path, verify_payload(payload)
        raise RuntimeError("Cache returned but no matching on-disk pickle can be restored")
    def watch():
        seen = {}
        errors = []
        last_evaluation = None
        eval_snapshots = 0
        while not getattr(builtins, "_e741_checkpoint_stop", False):
            try:
                attempt = json.loads((root / "active_attempt.json").read_text())["attempt_id"]
            except (OSError, ValueError, KeyError):
                time.sleep(2)
                continue
            stages = [("smoke_"+attempt, root/"attempts"/attempt/"smoke"), ("production", root/"production")]
            for stage, stage_root in stages:
                for path in sorted(stage_root.glob("*/*/*/receipt.json")):
                    try:
                        raw = path.read_bytes()
                        receipt = json.loads(raw)
                        expected = 3 if stage.startswith("smoke_") else 300
                        digest = hashlib.sha256(raw).hexdigest()
                        if receipt.get("status") != "complete" or receipt.get("steps") != expected:
                            continue
                        if seen.get(str(path), {}).get("receipt_sha256") == digest:
                            continue
                        arm = receipt["config_id"]
                        pair = receipt["pair_id"]
                        payload = pair_cache(stage, arm, pair, digest)
                        blob = verify_payload(payload)
                        disk_path, restored = disk_restore(payload["zip_sha256"])
                        if restored != blob:
                            raise ValueError("Actual disk restoration differs")
                        export = root / "exports" / stage / arm / f"{pair:04d}.zip"
                        export.parent.mkdir(parents=True, exist_ok=True)
                        export.write_bytes(restored)
                        seen[str(path)] = dict(stage=stage, arm=arm, pair=pair,
                            fingerprint=receipt["fingerprint"], adv_sha256=receipt["adv_sha256"],
                            receipt_sha256=digest, zip_sha256=payload["zip_sha256"], bytes=len(blob),
                            cache_pickle=str(disk_path), cache_pickle_sha256=hashlib.sha256(disk_path.read_bytes()).hexdigest(),
                            export_path=str(export), disk_restore_verified=True)
                    except Exception as error:
                        errors.append(dict(path=str(path), error=type(error).__name__ + ": " + str(error)[:250]))
            smoke = [r for r in seen.values() if r["stage"] == "smoke_"+attempt]
            production = [r for r in seen.values() if r["stage"] == "production"]
            atomic(root / "pair_exports.json", dict(records=list(seen.values())))
            if len(smoke) == 4:
                atomic(root / "durability" / (attempt+".json"), dict(passed=True, verified_pairs=4,
                    attempt_id=attempt, code_manifest_sha256=hashlib.sha256((root/"code/BUNDLE_SHA256.json").read_bytes()).hexdigest(),
                    proof="Reloaded actual disk pickle, archive CRC and every member SHA; scoped ZIP export",
                    checked_utc=datetime.now(timezone.utc).isoformat(), checkpoints=smoke))
            try:
                paths = sorted(p for p in (root / "evaluation").rglob("*")
                               if p.is_file() and p.suffix in (".json", ".jsonl", ".log"))
                manifest = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
                identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
                if paths and identity != last_evaluation:
                    stream = BytesIO()
                    with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
                        for p in paths:
                            archive.writestr(p.relative_to(root).as_posix(), p.read_bytes())
                        archive.writestr("MANIFEST.json", json.dumps(manifest, indent=2))
                    blob = stream.getvalue()
                    digest = hashlib.sha256(blob).hexdigest()
                    saved = eval_cache(digest, blob)
                    if saved["zip_sha256"] != digest:
                        raise ValueError("Evaluation cache differs")
                    path = root / "exports/evaluation_snapshot.zip"
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(blob)
                    last_evaluation = identity
                    eval_snapshots += 1
            except Exception as error:
                errors.append(dict(stage="evaluation", error=type(error).__name__ + ": " + str(error)[:250]))
            atomic(root / "persistence_status.json", dict(checked_utc=datetime.now(timezone.utc).isoformat(),
                   smoke_pairs_disk_verified=len(smoke), production_pairs_disk_verified=len(production),
                   expected_production_pairs=40, evaluation_snapshots=eval_snapshots, errors=errors[-10:]))
            try:
                complete = json.loads((root / "pipeline_status.json").read_text()).get("status") == "complete"
                if complete and len(production) == 40 and eval_snapshots:
                    return
            except (ValueError, OSError):
                pass
            time.sleep(10)
    existing = getattr(builtins, "_e741_checkpoint_thread", None)
    if existing is None or not existing.is_alive():
        builtins._e741_checkpoint_stop = False
        existing = threading.Thread(target=watch, daemon=True, name="e741_disk_verified_checkpoints")
        builtins._e741_checkpoint_thread = existing
        existing.start()
    return dict(watcher_alive=existing.is_alive(), store=str(store), expected=40)

e741_watcher_status = e741_start_watchers(e741_persist_pair, e741_persist_evaluation)
e741_refresh = e741_ui.ui.refresh(options=[10,30,60], default_interval=10, label="E7/E41 progress")

def e741_live(tick):
    from pathlib import Path
    from collections import deque
    from datetime import datetime, timezone
    import json, html
    root = Path("/marimo/osrt_exp7_exp41_n20_20261202")
    arms = ("E7_OSRT_full_frame_gradient", "E41_OSRT_crop_multi_resolution")
    def read(path):
        try:
            return json.loads(path.read_text())
        except (ValueError, OSError):
            return {}
    counts = {arm: 0 for arm in arms}
    active = []
    for receipt_path in (root / "production").glob("*/*/*/receipt.json"):
        receipt = read(receipt_path)
        arm = receipt.get("config_id")
        if arm not in counts:
            continue
        if receipt.get("status") == "complete":
            counts[arm] += 1
            continue
        row = {}
        trace = receipt_path.parent / "trajectory.jsonl"
        if trace.is_file():
            with trace.open() as stream:
                for line in deque(stream, maxlen=2):
                    try:
                        row = json.loads(line)
                    except ValueError:
                        pass
        active.append(dict(arm=arm, pair=receipt.get("pair_id"), step=row.get("step",0),
            distance=row.get("fixed_distance_after"), losses=row.get("raw_losses"),
            gradnorm=row.get("gradient_raw_l2"), gradient_cos=row.get("gradient_G_O_cosine"),
            coordinate_diagnostics=row.get("coordinate_diagnostics"), coverage=row.get("geometric_coverage"),
            per_view_weights=[v.get("gradient_weights") for v in row.get("views",[])]))
    value = dict(checked_utc=datetime.now(timezone.utc).isoformat(),
                 completed=counts, expected_per_arm=20, active=active,
                 pipeline=read(root / "pipeline_status.json"), persistence=read(root / "persistence_status.json"),
                 durability_gate=read(root / "durability" / (read(root/"active_attempt.json").get("attempt_id", "pending")+".json")),
                 benchmark=read(root / "throughput_benchmark.json"),
                 caption_counts={str(p.relative_to(root)):len(read(p)) for p in (root / "evaluation").glob("*/*/captions.json")},
                 score_counts={str(p.relative_to(root)):len(read(p)) for p in (root / "evaluation").glob("*/*/scores.json")})
    logs = ""
    paths = [root / "pipeline.log"]
    paths += list((root / "production").glob("*.log"))
    paths += list((root / "attempts").glob("*/smoke/*.log"))
    paths += list((root / "evaluation").glob("*.log"))
    for path in paths:
        if path.is_file():
            with path.open(errors="replace") as stream:
                logs += path.relative_to(root).as_posix()+"\n"+"".join(deque(stream,maxlen=5))
    return e741_ui.vstack([e741_ui.md("## E7 and E41: 20 pairs x 300 steps each"),
          e741_refresh, e741_ui.Html("<pre style='max-height:600px;overflow:auto'>"+html.escape(json.dumps(value,indent=2))+"</pre>"),
          e741_ui.Html("<pre style='max-height:400px;overflow:auto'>"+html.escape(logs)+"</pre>")])

