# Exp19 self-contained runner. Use in a marimo cell:  exec(open(<this file>).read())
# Relies on no module-path variable; every top-level name is _e19_ prefixed. Installs nothing.
# Order: DISPATCH -> MoLab guard -> read status -> live check -> complete check -> preflight -> unpack -> launch.
# Nothing is written to disk before the MoLab guard passes.
_e19_SHA256 = "__E19_ZIP_SHA256__"
_e19_UTC_TAG = "__E19_UTC_TAG__"
_e19_NAME = "exp19_step_momentum_20261211"
_e19_REQUIRED = ("torch", "torchvision", "transformers", "huggingface_hub", "numpy", "PIL")
_e19_STALE_SECONDS = 180.0
_e19_MIN_FREE_GB = 5.0
_e19_ARMS = ("E19_a1_m0", "E19_a2_m0", "E19_a1_m09", "E19_a2_m09")
_e19_PAIRS = (0, 10, 11, 12, 18)
_e19_RUN_TOTAL = len(_e19_ARMS) * len(_e19_PAIRS)
_e19_ZIP_B64 = """
__E19_ZIP_B64__
"""


def _e19_marimo_root():
    import os
    return os.environ.get("E19_MARIMO_ROOT", "/marimo")


def _e19_python():
    import os
    import sys
    return os.environ.get("E19_PYTHON", sys.executable)


def _e19_exp_root():
    import os
    return os.path.join(_e19_marimo_root(), _e19_NAME)


def _e19_molab_guard():
    import os
    import sys
    return sys.platform.startswith("linux") and os.path.isdir("/marimo")


def _e19_bundle_bytes():
    import base64
    import hashlib
    data = base64.b64decode("".join(_e19_ZIP_B64.split()))
    digest = hashlib.sha256(data).hexdigest()
    if digest != _e19_SHA256:
        raise ValueError("E19_BAD_BUNDLE sha256 " + digest + " != " + _e19_SHA256)
    return data


def _e19_unpack(exp_root):
    import io
    import os
    import shutil
    import zipfile
    marker = os.path.join(exp_root, "BUNDLE_SHA256")
    code_dir = os.path.join(exp_root, "code")
    if os.path.isfile(marker) and os.path.isdir(code_dir):
        with open(marker, encoding="utf-8") as stream:
            if stream.read().strip() == _e19_SHA256:
                return False
    data = _e19_bundle_bytes()  # verified before anything on disk changes
    if os.path.lexists(marker):
        os.remove(marker)  # stale or half-finished unpack: the marker goes first and is written last
    os.makedirs(exp_root, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.namelist():
            if not member.startswith(("code/", "inputs/")):
                continue
            parts = member.split("/")
            if ".." in parts or member.startswith("/"):
                raise ValueError("E19_UNSAFE_MEMBER " + member)
            target = os.path.join(exp_root, *parts)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with archive.open(member) as source, open(target, "wb") as sink:
                shutil.copyfileobj(source, sink)
    with open(marker, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(_e19_SHA256 + "\n")
    return True


def _e19_cuda_ok():
    import torch
    return bool(torch.cuda.is_available())


def _e19_preflight():
    import importlib
    import os
    import shutil
    missing = []
    for name in _e19_REQUIRED:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
    if missing:
        print("E19_MISSING_PACKAGES " + " ".join(missing))
        return False
    os.makedirs(_e19_marimo_root(), exist_ok=True)
    free_gb = shutil.disk_usage(_e19_marimo_root()).free / 1e9
    if free_gb < _e19_MIN_FREE_GB:
        print("E19_LOW_DISK free_gb=%.2f need=%.1f" % (free_gb, _e19_MIN_FREE_GB))
        return False
    if not _e19_cuda_ok():
        print("E19_NO_CUDA torch.cuda.is_available() is False; pretrained execution needs MoLab GPU")
        return False
    print("E19_PREFLIGHT_OK free_gb=%.1f" % free_gb)
    return True


def _e19_read_status(exp_root):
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


def _e19_read_cmdline(pid):
    """Command line of a pid from /proc, or None when unreadable (also when /proc does not exist, e.g. Windows)."""
    try:
        with open("/proc/%d/cmdline" % int(pid), "rb") as stream:
            return stream.read().decode("utf-8", "replace")
    except (OSError, TypeError, ValueError):
        return None


def _e19_pid_alive(pid):
    """Alive only if /proc shows this run's own path in the command line, so a reused pid does not count."""
    if pid is None:
        return False
    cmdline = _e19_read_cmdline(pid)
    return bool(cmdline) and _e19_NAME in cmdline


def _e19_is_live(status):
    import time
    if not status:
        return False
    state = status.get("state")
    lanes = status.get("lanes") or {}
    lane_alive = any(_e19_pid_alive(info.get("pid")) for info in lanes.values() if isinstance(info, dict))
    if state == "error":
        return lane_alive
    if state not in ("starting", "running"):
        return False
    heartbeat = float(status.get("heartbeat_unix") or 0.0)
    fresh = (time.time() - heartbeat) < _e19_STALE_SECONDS
    return fresh or _e19_pid_alive(status.get("pid")) or lane_alive


def _e19_progress_table(status):
    progress = status.get("progress", {}) or {}
    complete = 0
    rows = []
    for arm in _e19_ARMS:
        for pair, info in sorted((progress.get(arm) or {}).items()):
            if info.get("status") == "complete":
                complete += 1
            rows.append("%-14s %-6s %-6s %s" % (arm, pair, info.get("steps"), info.get("status")))
    lines = ["runs complete %d/%d" % (complete, _e19_RUN_TOTAL),
             "phase=%s state=%s heartbeat_utc=%s" % (status.get("phase"), status.get("state"),
                                                     status.get("heartbeat_utc")),
             "%-14s %-6s %-6s %s" % ("arm", "pair", "steps", "status")]
    lines += rows
    for lane, info in sorted((status.get("lanes") or {}).items()):
        lines.append("lane_%s state=%s rc=%s pairs=%s" % (lane, info.get("state"), info.get("returncode"),
                                                          info.get("pairs")))
    if status.get("errors"):
        lines.append("errors: " + str(status.get("errors"))[-800:])
    print("\n".join(lines))


def _e19_hf_cache():
    import glob
    import os
    candidates = []
    if os.environ.get("HF_HUB_CACHE"):
        candidates.append(os.environ["HF_HUB_CACHE"])
    candidates += sorted(glob.glob(os.path.join(_e19_marimo_root(), "__marimo__", "cache", "*", "hf_cache")))
    candidates.append(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))
    for candidate in candidates:
        if os.path.isdir(os.path.join(candidate, "models--openai--clip-vit-base-patch16")):
            return candidate
    return os.path.join(_e19_exp_root(), "hf_cache")


def _e19_start_supervisor(exp_root, cache):
    import json
    import os
    import subprocess
    import time
    code = os.path.join(exp_root, "code")
    logs = os.path.join(exp_root, "logs")
    os.makedirs(logs, exist_ok=True)
    os.makedirs(os.path.join(exp_root, "status"), exist_ok=True)
    log_path = os.path.join(logs, "supervisor_%s.log" % _e19_UTC_TAG)
    now = time.time()
    with open(os.path.join(exp_root, "status.json"), "w", encoding="utf-8", newline="\n") as stream:
        json.dump(dict(state="starting", phase="launch", heartbeat_unix=now,
                       heartbeat_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
                       progress={}, lanes={}, errors=[]), stream)
    env = dict(os.environ)
    env["PYTHONPATH"] = code
    env["HF_HUB_CACHE"] = cache
    env["PYTHONUNBUFFERED"] = "1"
    handle = open(log_path, "ab")
    process = subprocess.Popen([_e19_python(), os.path.join(code, "supervisor.py"), "--root", exp_root],
                               stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                               cwd=exp_root, env=env, start_new_session=True)
    handle.close()  # the child keeps its own copy of the log descriptor
    return process.pid, log_path


def _e19_show_results(exp_root):
    import os
    import subprocess
    run = os.path.join(exp_root, "run")
    code = os.path.join(exp_root, "code")
    inputs = os.path.join(exp_root, "inputs")
    print("E19_COMPLETE showing results")
    subprocess.run([_e19_python(), os.path.join(code, "analyze.py"), "--run-root", run, "--inputs-dir", inputs],
                   check=False)
    summary = os.path.join(run, "SUMMARY.md")
    if os.path.isfile(summary):
        with open(summary, encoding="utf-8") as stream:
            print(stream.read())
    archive = os.path.join(exp_root, "exp19_results.zip")
    print("RESULTS_ZIP " + archive)
    try:
        import marimo as mo
        with open(archive, "rb") as stream:
            element = mo.download(data=stream.read(), filename="exp19_results.zip", mimetype="application/zip",
                                  label="Download exp19 results")
    except Exception as exc:
        print("mo.download unavailable: " + str(exc))
        return None
    try:
        mo.output.append(element)  # so the button also renders when this runs through exec()
    except Exception as exc:
        print("mo.output.append unavailable: " + str(exc))
    return element


def _e19_entry():
    print("DISPATCH " + _e19_NAME + " " + _e19_UTC_TAG)
    if not _e19_molab_guard():
        print("E19_NOT_MOLAB refusing: pretrained execution only in MoLab (linux + /marimo); nothing written")
        return "not_molab"
    exp_root = _e19_exp_root()
    status = _e19_read_status(exp_root)
    if _e19_is_live(status):
        print("E19_LIVE_RUN heartbeat fresh or pid alive; not relaunching, not unpacking")
        _e19_progress_table(status)
        return "live"
    if status and status.get("state") == "complete":
        return _e19_show_results(exp_root)
    if not _e19_preflight():
        return "preflight_failed"
    _e19_unpack(exp_root)
    print("UNPACKED " + exp_root)
    if status and status.get("state") in ("starting", "running", "error"):
        print("E19_PREVIOUS_RUN state=%s; relaunching (finished pairs are skipped)" % status.get("state"))
        _e19_progress_table(status)
    pid, log_path = _e19_start_supervisor(exp_root, _e19_hf_cache())
    print("E19_LAUNCHED pid=%s log=%s" % (pid, log_path))
    print("Run this cell again to see progress (status.json under " + exp_root + ")")
    return "launched"


if not __import__("os").environ.get("E19_NO_AUTORUN"):
    _e19_last = _e19_entry()
