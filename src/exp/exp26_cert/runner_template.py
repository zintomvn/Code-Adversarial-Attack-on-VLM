# Exp26 CERT self-contained runner. Use in a marimo cell:  exec(open(<this file>).read())
# Relies on no module-path variable; every top-level name is _e26_ prefixed. Installs nothing (never pip).
# Order: DISPATCH -> MoLab guard -> read status -> live? attach : complete? show : preflight -> unpack -> launch -> attach.
# Nothing is written to disk before the MoLab guard passes. Rerunning the cell re-attaches and never relaunches.
_e26_SHA256 = "__E26_ZIP_SHA256__"
_e26_UTC_TAG = "__E26_UTC_TAG__"
_e26_NAME = "exp26_cert_20261212"
_e26_REQUIRED = ("torch", "torchvision", "transformers", "huggingface_hub", "numpy", "PIL")
_e26_STALE_SECONDS = 180.0
_e26_MIN_FREE_GB = 5.0
_e26_REFRESH_SECONDS = 20
_e26_INLINE_ZIP_LIMIT = 3_000_000
_e26_ARMS = ("E26A_10V", "E26B_10V_OT", "E26C_10V_ERT", "E26D_10V_CERT")
_e26_LANES = {"a": tuple(range(0, 20, 2)), "b": tuple(range(1, 20, 2))}
_e26_PAIRS = tuple(range(20))
_e26_RUN_TOTAL = len(_e26_ARMS) * len(_e26_PAIRS)
_e26_FINAL_STEPS = 300
_e26_ZIP_B64 = """
__E26_ZIP_B64__
"""


def _e26_marimo_root():
    import os
    return os.environ.get("E26_MARIMO_ROOT", "/marimo")


def _e26_python():
    import os
    import sys
    return os.environ.get("E26_PYTHON", sys.executable)


def _e26_exp_root():
    import os
    return os.path.join(_e26_marimo_root(), _e26_NAME)


def _e26_molab_guard():
    import os
    import sys
    return sys.platform.startswith("linux") and os.path.isdir("/marimo")


def _e26_bundle_bytes():
    import base64
    import hashlib
    data = base64.b64decode("".join(_e26_ZIP_B64.split()))
    digest = hashlib.sha256(data).hexdigest()
    if digest != _e26_SHA256:
        raise ValueError("E26_BAD_BUNDLE sha256 " + digest + " != " + _e26_SHA256)
    return data


_e26_ARCHIVE_ITEMS = ("run", "logs", "status", "status.json", "exp26_results.zip", "exp26_results_light.zip")


def _e26_read_marker(exp_root):
    import os
    path = os.path.join(exp_root, "BUNDLE_SHA256")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as stream:
        return stream.read().strip()


def _e26_archive_previous(exp_root):
    """A changed bundle starts clean: run/ is renamed to run_prev_<UTC tag>_<n>/ and the logs, status, status.json
    and results zips of the previous attempt move into it. Nothing is deleted. Returns the folder, or None."""
    import os
    present = [name for name in _e26_ARCHIVE_ITEMS if os.path.lexists(os.path.join(exp_root, name))]
    if not present:
        return None
    index = 1
    while os.path.lexists(os.path.join(exp_root, "run_prev_%s_%d" % (_e26_UTC_TAG, index))):
        index += 1
    target = os.path.join(exp_root, "run_prev_%s_%d" % (_e26_UTC_TAG, index))
    if "run" in present:
        os.rename(os.path.join(exp_root, "run"), target)
    else:
        os.makedirs(target)
    for name in present:
        if name != "run":
            os.rename(os.path.join(exp_root, name), os.path.join(target, name))
    return target


def _e26_unpack(exp_root):
    import io
    import os
    import shutil
    import zipfile
    marker = os.path.join(exp_root, "BUNDLE_SHA256")
    code_dir = os.path.join(exp_root, "code")
    recorded = _e26_read_marker(exp_root)
    if recorded == _e26_SHA256 and os.path.isdir(code_dir):
        return False  # same bundle: run/ stays, so finished runs are skipped
    data = _e26_bundle_bytes()  # verified before anything on disk changes
    if recorded != _e26_SHA256:
        archived = _e26_archive_previous(exp_root)  # protocol.json holds code hashes: old run/ cannot be reused
        if archived:
            print("E26_ARCHIVED previous attempt -> " + archived)
    if os.path.lexists(marker):
        os.remove(marker)  # stale or half-finished unpack: the marker goes first and is written last
    os.makedirs(exp_root, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.namelist():
            if not member.startswith(("code/", "inputs/")):
                continue
            parts = member.split("/")
            if ".." in parts or member.startswith("/"):
                raise ValueError("E26_UNSAFE_MEMBER " + member)
            target = os.path.join(exp_root, *parts)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with archive.open(member) as source, open(target, "wb") as sink:
                shutil.copyfileobj(source, sink)
    with open(marker, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(_e26_SHA256 + "\n")
    return True


def _e26_cuda_ok():
    import torch
    return bool(torch.cuda.is_available())


def _e26_preflight():
    import importlib
    import os
    import shutil
    missing = []
    for name in _e26_REQUIRED:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
    if missing:
        print("E26_MISSING_PACKAGES " + " ".join(missing) + " (stopped; nothing installed)")
        return False
    os.makedirs(_e26_marimo_root(), exist_ok=True)
    free_gb = shutil.disk_usage(_e26_marimo_root()).free / 1e9
    if free_gb < _e26_MIN_FREE_GB:
        print("E26_LOW_DISK free_gb=%.2f need=%.1f" % (free_gb, _e26_MIN_FREE_GB))
        return False
    if not _e26_cuda_ok():
        print("E26_NO_CUDA torch.cuda.is_available() is False; pretrained execution needs the MoLab GPU")
        return False
    print("E26_PREFLIGHT_OK free_gb=%.1f" % free_gb)
    return True


def _e26_read_status(exp_root):
    import json
    import os
    path = os.path.join(exp_root, "status.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except Exception:
        return None


def _e26_read_cmdline(pid):
    """Command line of a pid from /proc, or None when unreadable (also when /proc does not exist, e.g. Windows)."""
    try:
        with open("/proc/%d/cmdline" % int(pid), "rb") as stream:
            return stream.read().decode("utf-8", "replace")
    except (OSError, TypeError, ValueError):
        return None


def _e26_pid_alive(pid):
    """Alive only if /proc shows this run's own name in the command line, so a reused pid does not count."""
    if pid is None:
        return False
    cmdline = _e26_read_cmdline(pid)
    return bool(cmdline) and _e26_NAME in cmdline


def _e26_is_live(status):
    import time
    if not status:
        return False
    state = status.get("state")
    lanes = status.get("lanes") or {}
    lane_alive = any(_e26_pid_alive(info.get("pid")) for info in lanes.values() if isinstance(info, dict))
    if state == "error":
        return lane_alive
    if state not in ("starting", "running"):
        return False
    heartbeat = float(status.get("heartbeat_unix") or 0.0)
    fresh = (time.time() - heartbeat) < _e26_STALE_SECONDS
    return fresh or _e26_pid_alive(status.get("pid")) or lane_alive


def _e26_hf_cache():
    import glob
    import os
    candidates = []
    if os.environ.get("HF_HUB_CACHE"):
        candidates.append(os.environ["HF_HUB_CACHE"])
    candidates.append(os.path.join(_e26_marimo_root(), "exp19_step_momentum_20261211", "hf_cache"))
    candidates += sorted(glob.glob(os.path.join(_e26_marimo_root(), "__marimo__", "cache", "*", "hf_cache")))
    candidates.append(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))
    for candidate in candidates:
        if os.path.isdir(os.path.join(candidate, "models--openai--clip-vit-base-patch16")):
            return candidate
    return os.path.join(_e26_exp_root(), "hf_cache")


def _e26_start_supervisor(exp_root, cache):
    import json
    import os
    import subprocess
    import time
    code = os.path.join(exp_root, "code")
    logs = os.path.join(exp_root, "logs")
    os.makedirs(logs, exist_ok=True)
    os.makedirs(os.path.join(exp_root, "status"), exist_ok=True)
    log_path = os.path.join(logs, "supervisor_%s.log" % _e26_UTC_TAG)
    now = time.time()
    with open(os.path.join(exp_root, "status.json"), "w", encoding="utf-8", newline="\n") as stream:
        json.dump(dict(state="starting", phase="launch", heartbeat_unix=now,
                       heartbeat_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
                       progress={}, lanes={}, prefetch={}, errors=[]), stream)
    env = dict(os.environ)
    env["PYTHONPATH"] = code
    env["HF_HUB_CACHE"] = cache
    env["PYTHONUNBUFFERED"] = "1"
    handle = open(log_path, "ab")
    process = subprocess.Popen([_e26_python(), os.path.join(code, "supervisor.py"), "--root", exp_root],
                               stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                               cwd=exp_root, env=env, start_new_session=True)
    handle.close()  # the child keeps its own copy of the log descriptor
    return process.pid, log_path


def _e26_last_row(path):
    import json
    import os
    if not os.path.isfile(path):
        return None
    size = os.path.getsize(path)
    with open(path, "rb") as stream:
        stream.seek(max(0, size - 65536))
        chunk = stream.read().decode("utf-8", "replace")
    for line in reversed([item for item in chunk.splitlines() if item.strip()]):
        try:
            return json.loads(line)
        except Exception:
            continue
    return None


def _e26_tail(path, lines=2):
    import os
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as stream:
        return [item.rstrip()[:160] for item in stream.read().splitlines()[-lines:]]


def _e26_eta(seconds):
    if seconds is None:
        return "NA"
    seconds = int(max(0, seconds))
    return "%d:%02d:%02d" % (seconds // 3600, (seconds % 3600) // 60, seconds % 60)


def _e26_supervisor_logs(exp_root):
    import os
    logs = os.path.join(exp_root, "logs")
    if not os.path.isdir(logs):
        return []
    return [os.path.join(logs, name) for name in sorted(os.listdir(logs))
            if name.startswith("supervisor_") and name.endswith(".log")]


def _e26_render(status, exp_root):
    """Bounded markdown: header, run count, prefetch, one row per lane (active run), log tail, errors."""
    import time
    status = status or {}
    now = time.time()
    started = float(status.get("started_unix") or now)
    beat = float(status.get("heartbeat_unix") or now)
    progress = status.get("progress") or {}
    complete = sum(1 for arm in _e26_ARMS for info in (progress.get(arm) or {}).values()
                   if info.get("status") == "complete")
    lines = ["**Exp26 CERT** `%s`" % _e26_NAME,
             "UTC %s · phase `%s` · state `%s` · elapsed %s · heartbeat %ds ago" % (
                 time.strftime("%H:%M:%S", time.gmtime(now)), status.get("phase"), status.get("state"),
                 _e26_eta(now - started), int(now - beat)),
             "", "**runs complete %d/%d**" % (complete, _e26_RUN_TOTAL)]
    prefetch = status.get("prefetch") or {}
    if prefetch:
        lines.append("prefetch: " + ", ".join("%s %s" % (repo.split("/")[-1], state)
                                              for repo, state in sorted(prefetch.items())))
    if status.get("smoke"):
        smoke = status["smoke"].get("arms", {})
        lines.append("smoke: " + ", ".join("%s %s" % (arm[:7], "ok" if v.get("ok") else "FAIL")
                                           for arm, v in sorted(smoke.items())))
    lines += ["", "| lane | state | arm | pair | step/300 | G | O | L_E | L_R | D | cos(O,L) | s/step | current run remaining |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lane, pairs in _e26_LANES.items():
        info = (status.get("lanes") or {}).get(lane, {})
        active = None
        for arm in _e26_ARMS:
            for pid in pairs:
                entry = (progress.get(arm) or {}).get("%04d" % pid)
                if entry and entry.get("status") == "running":
                    active = (arm, pid, entry)
                    break
            if active:
                break
        if active is None:
            lines.append("| %s | %s | - | - | - | - | - | - | - | - | - | - | - |" % (lane, info.get("state", "-")))
            continue
        arm, pid, entry = active
        def fmt(value, digits=4):
            return "NA" if value is None else ("%.*f" % (digits, value))
        remaining = None
        if entry.get("seconds_per_step") is not None:
            remaining = (_e26_FINAL_STEPS - int(entry.get("steps", 0))) * entry["seconds_per_step"]
        lines.append("| %s | %s | %s | %04d | %d/%d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            lane, info.get("state", "-"), arm, pid, int(entry.get("steps", 0)), _e26_FINAL_STEPS,
            fmt(entry.get("G")), fmt(entry.get("O")), fmt(entry.get("L_E")), fmt(entry.get("L_R")),
            fmt(entry.get("D")), fmt(entry.get("cos_OL")), fmt(entry.get("seconds_per_step"), 2),
            _e26_eta(remaining)))
    tail = []
    if status.get("phase") in ("prefetch", "smoke"):
        tail += _e26_tail("%s/logs/smoke.log" % exp_root, 3)
        for path in _e26_supervisor_logs(exp_root):
            tail += _e26_tail(path, 3)
    for lane in _e26_LANES:
        tail += _e26_tail("%s/logs/lane_%s.log" % (exp_root, lane), 2)
    if tail:
        lines += ["", "log tail:", "```"] + tail[-8:] + ["```"]
    errors = status.get("errors") or []
    if errors:
        lines += ["", "errors: `" + str(errors)[-600:] + "`"]
    return "\n".join(lines)


def _e26_attach(exp_root):
    """Refresh in place every _e26_REFRESH_SECONDS until the run is done. Ctrl-C leaves the supervisor running."""
    import time
    try:
        import marimo as mo
    except Exception:
        mo = None
    status = None
    while True:
        status = _e26_read_status(exp_root)
        if mo is not None:
            try:
                mo.output.replace(mo.md(_e26_render(status, exp_root)))
            except Exception as exc:
                print("refresh failed: " + str(exc)[:160])
        else:
            beat = (status or {}).get("heartbeat_utc")
            print("E26 state=%s phase=%s runs=%s heartbeat=%s" % (
                (status or {}).get("state"), (status or {}).get("phase"),
                sum(1 for a in _e26_ARMS for i in ((status or {}).get("progress", {}).get(a) or {}).values()
                    if i.get("status") == "complete"), beat))
        if status and status.get("phase") == "done" and status.get("state") in ("complete", "error"):
            return status
        if status and not _e26_is_live(status) and status.get("state") not in ("complete", "error"):
            print("E26_STOPPED: no live supervisor and no final state; see logs under " + exp_root)
            return status
        time.sleep(_e26_REFRESH_SECONDS)


def _e26_small_image(path, max_width, jpeg):
    import base64
    import io
    try:
        from PIL import Image
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.width > max_width:
                scale = max_width / float(image.width)
                image = image.resize((max_width, max(1, int(image.height * scale))))
            buffer = io.BytesIO()
            if jpeg:
                image.save(buffer, "JPEG", quality=72)
                mime = "image/jpeg"
            else:
                image.save(buffer, "PNG", optimize=True)
                mime = "image/png"
        return "data:%s;base64,%s" % (mime, base64.b64encode(buffer.getvalue()).decode("ascii"))
    except Exception:
        return None


def _e26_zip_sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _e26_offer_zip(mo, path):
    """One line with path, size and sha256, then one download button. Lazy (callable) data is tried first; inline
    bytes are used only when the zip is <= _e26_INLINE_ZIP_LIMIT. Returns how the button was offered."""
    import os
    name = os.path.basename(path)
    size = os.path.getsize(path)
    print("RESULTS_ZIP %s bytes=%d sha256=%s" % (path, size, _e26_zip_sha256(path)))
    if mo is None:
        return "none"

    def read_zip():
        with open(path, "rb") as stream:
            return stream.read()

    element = None
    try:
        element = mo.download(data=read_zip, filename=name, mimetype="application/zip", label="Download " + name)
    except Exception as exc:
        print("lazy download not used for %s: %s" % (name, str(exc)[:120]))
    if element is not None:
        mo.output.append(element)
        return "lazy"
    if size <= _e26_INLINE_ZIP_LIMIT:
        element = mo.download(data=read_zip(), filename=name, mimetype="application/zip", label="Download " + name)
        mo.output.append(element)
        return "inline"
    print("zip too large for an inline button; open it from " + path)
    return "path"


def _e26_show_results(exp_root):
    import glob
    import os
    run = os.path.join(exp_root, "run")
    print("E26_COMPLETE showing results")
    summary_path = os.path.join(run, "SUMMARY.md")
    try:
        import marimo as mo
    except Exception:
        mo = None
    if os.path.isfile(summary_path) and mo is not None:
        with open(summary_path, encoding="utf-8") as stream:
            mo.output.append(mo.md(stream.read()[:6000]))
    elif os.path.isfile(summary_path):
        with open(summary_path, encoding="utf-8") as stream:
            print(stream.read()[:1500])
    if mo is not None:
        for name, width in (("loss_curves.png", 640), ("gradient_curves.png", 640), ("entity_recovery.png", 640)):
            uri = _e26_small_image(os.path.join(run, name), width, True)
            if uri:
                mo.output.append(mo.image(src=uri, alt=name))
        for path in sorted(glob.glob(os.path.join(run, "grounding", "pair_*.png"))):
            uri = _e26_small_image(path, 480, True)
            if uri:
                mo.output.append(mo.image(src=uri, alt=os.path.basename(path)))
    for name in ("exp26_results.zip", "exp26_results_light.zip"):
        path = os.path.join(exp_root, name)
        if os.path.isfile(path):
            _e26_offer_zip(mo, path)
    return "shown"


def _e26_finish(exp_root, final):
    """Complete: show the results. Error: print the errors and, when a results zip was written, show it too.
    Returns None when there is no final state, so the caller decides what to report."""
    import os
    if final and final.get("state") == "complete":
        return _e26_show_results(exp_root)
    if final and final.get("state") == "error":
        print("E26_FAILED errors: " + str(final.get("errors"))[-800:])
        if os.path.isfile(os.path.join(exp_root, "exp26_results.zip")):
            _e26_show_results(exp_root)
        return "error"
    return None


def _e26_entry():
    print("DISPATCH " + _e26_NAME + " " + _e26_UTC_TAG)
    if not _e26_molab_guard():
        print("E26_NOT_MOLAB refusing: pretrained execution only in MoLab (linux + /marimo); nothing written")
        return "not_molab"
    exp_root = _e26_exp_root()
    same_bundle = _e26_read_marker(exp_root) == _e26_SHA256  # the bundle marker is checked before any status
    status = _e26_read_status(exp_root)
    if _e26_is_live(status):
        print("E26_LIVE_RUN heartbeat fresh or pid alive; not relaunching, not unpacking; attaching")
        final = _e26_attach(exp_root)
        result = _e26_finish(exp_root, final)
        return "live" if result is None else result
    if not same_bundle and status is not None:
        print("E26_STALE_STATUS written by another bundle; not shown, relaunching")
        status = None
    if status and status.get("state") == "complete":
        return _e26_show_results(exp_root)
    if not _e26_preflight():
        return "preflight_failed"
    _e26_unpack(exp_root)
    print("UNPACKED " + exp_root)
    if status and status.get("state") in ("starting", "running", "error"):
        print("E26_PREVIOUS_RUN state=%s; relaunching (finished runs are skipped)" % status.get("state"))
    pid, log_path = _e26_start_supervisor(exp_root, _e26_hf_cache())
    print("E26_LAUNCHED pid=%s log=%s" % (pid, log_path))
    final = _e26_attach(exp_root)
    result = _e26_finish(exp_root, final)
    return "launched" if result is None else result


if not __import__("os").environ.get("E26_NO_AUTORUN"):
    _e26_last = _e26_entry()
