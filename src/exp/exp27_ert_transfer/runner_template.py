# Exp27 ERT transfer self-contained runner. Use in a marimo cell:  exec(open(<this file>).read())
# Relies on no module-path variable; every top-level name is _e27_ prefixed. Installs nothing (never pip).
# Order: DISPATCH -> MoLab guard -> read status -> live? attach : complete? show : preflight -> unpack -> launch -> attach.
# Nothing is written to disk before the MoLab guard passes. Rerunning the cell re-attaches and never relaunches.
_e27_SHA256 = "__E27_ZIP_SHA256__"
_e27_UTC_TAG = "__E27_UTC_TAG__"
_e27_NAME = "exp27_ert_transfer_20261212"
_e27_REQUIRED = ("torch", "torchvision", "transformers", "huggingface_hub", "numpy", "PIL")
_e27_STALE_SECONDS = 180.0
_e27_MIN_FREE_GB = 5.0
_e27_REFRESH_SECONDS = 20
_e27_INLINE_ZIP_LIMIT = 3_000_000
_e27_ARMS = ("E27A_10V", "E27B_10V_OT", "E27C_10V_ERT")
_e27_LANES = {"a": tuple(range(20, 60, 3)), "b": tuple(range(21, 60, 3)), "c": tuple(range(22, 60, 3))}
_e27_PAIRS = tuple(range(20, 60))
_e27_RUN_TOTAL = len(_e27_ARMS) * len(_e27_PAIRS)
_e27_CAPTION_TOTAL = 40 + 40 * len(_e27_ARMS)
_e27_FINAL_STEPS = 300
_e27_ZIP_B64 = """
__E27_ZIP_B64__
"""


def _e27_marimo_root():
    import os
    return os.environ.get("E27_MARIMO_ROOT", "/marimo")


def _e27_python():
    import os
    import sys
    return os.environ.get("E27_PYTHON", sys.executable)


def _e27_exp_root():
    import os
    return os.path.join(_e27_marimo_root(), _e27_NAME)


def _e27_molab_guard():
    import os
    import sys
    return sys.platform.startswith("linux") and os.path.isdir("/marimo")


def _e27_bundle_bytes():
    import base64
    import hashlib
    data = base64.b64decode("".join(_e27_ZIP_B64.split()))
    digest = hashlib.sha256(data).hexdigest()
    if digest != _e27_SHA256:
        raise ValueError("E27_BAD_BUNDLE sha256 " + digest + " != " + _e27_SHA256)
    return data


_e27_ARCHIVE_ITEMS = ("run", "logs", "status", "status.json", "exp27_results.zip", "exp27_results_light.zip",
                      "exp27_summary.zip")


def _e27_read_marker(exp_root):
    import os
    path = os.path.join(exp_root, "BUNDLE_SHA256")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as stream:
        return stream.read().strip()


def _e27_archive_previous(exp_root):
    """A changed bundle starts clean: run/ is renamed to run_prev_<UTC tag>_<n>/ and the logs, status, status.json
    and results zips of the previous attempt move into it. Nothing is deleted. Returns the folder, or None."""
    import os
    present = [name for name in _e27_ARCHIVE_ITEMS if os.path.lexists(os.path.join(exp_root, name))]
    if not present:
        return None
    index = 1
    while os.path.lexists(os.path.join(exp_root, "run_prev_%s_%d" % (_e27_UTC_TAG, index))):
        index += 1
    target = os.path.join(exp_root, "run_prev_%s_%d" % (_e27_UTC_TAG, index))
    if "run" in present:
        os.rename(os.path.join(exp_root, "run"), target)
    else:
        os.makedirs(target)
    for name in present:
        if name != "run":
            os.rename(os.path.join(exp_root, name), os.path.join(target, name))
    return target


def _e27_unpack(exp_root):
    import io
    import os
    import shutil
    import zipfile
    marker = os.path.join(exp_root, "BUNDLE_SHA256")
    code_dir = os.path.join(exp_root, "code")
    recorded = _e27_read_marker(exp_root)
    if recorded == _e27_SHA256 and os.path.isdir(code_dir):
        return False  # same bundle: run/ stays, so finished runs are skipped
    data = _e27_bundle_bytes()  # verified before anything on disk changes
    if recorded != _e27_SHA256:
        archived = _e27_archive_previous(exp_root)  # protocol.json holds code hashes: old run/ cannot be reused
        if archived:
            print("E27_ARCHIVED previous attempt -> " + archived)
    if os.path.lexists(marker):
        os.remove(marker)  # stale or half-finished unpack: the marker goes first and is written last
    os.makedirs(exp_root, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.namelist():
            if not member.startswith(("code/", "inputs/")):
                continue
            parts = member.split("/")
            if ".." in parts or member.startswith("/"):
                raise ValueError("E27_UNSAFE_MEMBER " + member)
            target = os.path.join(exp_root, *parts)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with archive.open(member) as source, open(target, "wb") as sink:
                shutil.copyfileobj(source, sink)
    with open(marker, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(_e27_SHA256 + "\n")
    return True


def _e27_cuda_ok():
    import torch
    return bool(torch.cuda.is_available())


def _e27_preflight():
    import importlib
    import os
    import shutil
    missing = []
    for name in _e27_REQUIRED:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
    if missing:
        print("E27_MISSING_PACKAGES " + " ".join(missing) + " (stopped; nothing installed)")
        return False
    os.makedirs(_e27_marimo_root(), exist_ok=True)
    free_gb = shutil.disk_usage(_e27_marimo_root()).free / 1e9
    if free_gb < _e27_MIN_FREE_GB:
        print("E27_LOW_DISK free_gb=%.2f need=%.1f" % (free_gb, _e27_MIN_FREE_GB))
        return False
    if not _e27_cuda_ok():
        print("E27_NO_CUDA torch.cuda.is_available() is False; pretrained execution needs the MoLab GPU")
        return False
    print("E27_PREFLIGHT_OK free_gb=%.1f" % free_gb)
    return True


def _e27_read_status(exp_root):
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


def _e27_read_cmdline(pid):
    """Command line of a pid from /proc, or None when unreadable (also when /proc does not exist, e.g. Windows)."""
    try:
        with open("/proc/%d/cmdline" % int(pid), "rb") as stream:
            return stream.read().decode("utf-8", "replace")
    except (OSError, TypeError, ValueError):
        return None


def _e27_pid_alive(pid):
    """Alive only if /proc shows this run's own name in the command line, so a reused pid does not count."""
    if pid is None:
        return False
    cmdline = _e27_read_cmdline(pid)
    return bool(cmdline) and _e27_NAME in cmdline


def _e27_is_live(status):
    import time
    if not status:
        return False
    state = status.get("state")
    lanes = status.get("lanes") or {}
    lane_alive = any(_e27_pid_alive(info.get("pid")) for info in lanes.values() if isinstance(info, dict))
    if state == "error":
        return lane_alive
    if state not in ("starting", "running"):
        return False
    heartbeat = float(status.get("heartbeat_unix") or 0.0)
    fresh = (time.time() - heartbeat) < _e27_STALE_SECONDS
    return fresh or _e27_pid_alive(status.get("pid")) or lane_alive


def _e27_hf_cache():
    import glob
    import os
    candidates = []
    if os.environ.get("HF_HUB_CACHE"):
        candidates.append(os.environ["HF_HUB_CACHE"])
    candidates.append(os.path.join(_e27_marimo_root(), "exp19_step_momentum_20261211", "hf_cache"))
    candidates += sorted(glob.glob(os.path.join(_e27_marimo_root(), "__marimo__", "cache", "*", "hf_cache")))
    candidates.append(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))
    for candidate in candidates:
        if os.path.isdir(os.path.join(candidate, "models--openai--clip-vit-base-patch16")):
            return candidate
    return os.path.join(_e27_exp_root(), "hf_cache")


def _e27_start_supervisor(exp_root, cache):
    import json
    import os
    import subprocess
    import time
    code = os.path.join(exp_root, "code")
    logs = os.path.join(exp_root, "logs")
    os.makedirs(logs, exist_ok=True)
    os.makedirs(os.path.join(exp_root, "status"), exist_ok=True)
    log_path = os.path.join(logs, "supervisor_%s.log" % _e27_UTC_TAG)
    now = time.time()
    with open(os.path.join(exp_root, "status.json"), "w", encoding="utf-8", newline="\n") as stream:
        json.dump(dict(state="starting", phase="launch", heartbeat_unix=now,
                       heartbeat_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
                       progress={}, lanes={}, prefetch={}, captions={}, errors=[]), stream)
    env = dict(os.environ)
    env["PYTHONPATH"] = code
    env["HF_HUB_CACHE"] = cache
    env["PYTHONUNBUFFERED"] = "1"
    handle = open(log_path, "ab")
    process = subprocess.Popen([_e27_python(), os.path.join(code, "supervisor.py"), "--root", exp_root],
                               stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                               cwd=exp_root, env=env, start_new_session=True)
    handle.close()  # the child keeps its own copy of the log descriptor
    return process.pid, log_path


def _e27_tail(path, lines=2):
    import os
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as stream:
        return [item.rstrip()[:160] for item in stream.read().splitlines()[-lines:]]


def _e27_eta(seconds):
    if seconds is None:
        return "NA"
    seconds = int(max(0, seconds))
    return "%d:%02d:%02d" % (seconds // 3600, (seconds % 3600) // 60, seconds % 60)


def _e27_supervisor_logs(exp_root):
    import os
    logs = os.path.join(exp_root, "logs")
    if not os.path.isdir(logs):
        return []
    return [os.path.join(logs, name) for name in sorted(os.listdir(logs))
            if name.startswith("supervisor_") and name.endswith(".log")]


def _e27_render(status, exp_root):
    """Bounded markdown: header, run count, stage, prefetch, smoke, heldout, captions, one row per lane, log tail."""
    import time
    status = status or {}
    now = time.time()
    started = float(status.get("started_unix") or now)
    beat = float(status.get("heartbeat_unix") or now)
    progress = status.get("progress") or {}
    complete = sum(1 for arm in _e27_ARMS for info in (progress.get(arm) or {}).values()
                   if info.get("status") == "complete")
    lines = ["**Exp27 ERT transfer** `%s`" % _e27_NAME,
             "UTC %s · phase `%s` · state `%s` · elapsed %s · heartbeat %ds ago" % (
                 time.strftime("%H:%M:%S", time.gmtime(now)), status.get("phase"), status.get("state"),
                 _e27_eta(now - started), int(now - beat)),
             "", "**runs complete %d/%d**" % (complete, _e27_RUN_TOTAL)]
    prefetch = status.get("prefetch") or {}
    if prefetch:
        lines.append("prefetch: " + ", ".join("%s %s" % (repo.split("/")[-1], state)
                                              for repo, state in sorted(prefetch.items())))
    if status.get("smoke"):
        smoke = status["smoke"].get("arms", {})
        lines.append("smoke: " + ", ".join("%s %s" % (arm[:7], "ok" if v.get("ok") else "FAIL")
                                           for arm, v in sorted(smoke.items())))
    if status.get("heldout"):
        held = status["heldout"]
        lines.append("held-out (stage 1b): %s %s" % (held.get("status"), " ".join(
            "%s=%s" % (k, v) for k, v in sorted((held.get("models") or {}).items()))))
    captions = status.get("captions") or {}
    if captions.get("E27_MISSING_PACKAGES"):
        lines.append("captions (stage 2a): skipped, E27_MISSING_PACKAGES " + " ".join(captions["E27_MISSING_PACKAGES"]))
    elif captions:
        progress_c = captions.get("progress") or {}
        lines.append("captions (stage 2a): " + ", ".join(
            "%s %d/%d" % (model, int((progress_c.get(model) or {}).get("lines", 0)), _e27_CAPTION_TOTAL)
            for model in ("qwen3_vl", "internvl")) + " (per VLM: %d images, 40 clean targets + 120 adv)" % (
                _e27_CAPTION_TOTAL))
    lines += ["", "| lane | state | arm | pair | step/300 | G | O | L_E | L_R | D | cos(O,L) | s/step | current run remaining |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lane, pairs in _e27_LANES.items():
        info = (status.get("lanes") or {}).get(lane, {})
        active = None
        for arm in _e27_ARMS:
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
            remaining = (_e27_FINAL_STEPS - int(entry.get("steps", 0))) * entry["seconds_per_step"]
        lines.append("| %s | %s | %s | %04d | %d/%d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            lane, info.get("state", "-"), arm, pid, int(entry.get("steps", 0)), _e27_FINAL_STEPS,
            fmt(entry.get("G")), fmt(entry.get("O")), fmt(entry.get("L_E")), fmt(entry.get("L_R")),
            fmt(entry.get("D")), fmt(entry.get("cos_OL")), fmt(entry.get("seconds_per_step"), 2),
            _e27_eta(remaining)))
    tail = []
    if status.get("phase") in ("prefetch", "smoke"):
        tail += _e27_tail("%s/logs/smoke.log" % exp_root, 3)
        for path in _e27_supervisor_logs(exp_root):
            tail += _e27_tail(path, 3)
    for lane in _e27_LANES:
        tail += _e27_tail("%s/logs/lane_%s.log" % (exp_root, lane), 2)
    if status.get('phase') == 'heldout':
        tail += _e27_tail('%s/logs/heldout.log' % exp_root, 4)
    if status.get("phase") in ("captions", "heldout"):
        for model in ("qwen3_vl", "internvl"):
            tail += _e27_tail("%s/logs/captions_%s.log" % (exp_root, model), 1)
        tail += _e27_tail("%s/logs/heldout.log" % exp_root, 1)
    if tail:
        lines += ["", "log tail:", "```"] + tail[-8:] + ["```"]
    errors = status.get("errors") or []
    if errors:
        lines += ["", "errors: `" + str(errors)[-600:] + "`"]
    return "\n".join(lines)


def _e27_attach(exp_root):
    """Refresh in place every _e27_REFRESH_SECONDS until the run is done. Ctrl-C leaves the supervisor running."""
    import time
    try:
        import marimo as mo
    except Exception:
        mo = None
    status = None
    while True:
        status = _e27_read_status(exp_root)
        if mo is not None:
            try:
                panel = mo.md(_e27_render(status, exp_root))
                import os
                checkpoint = os.path.join(exp_root, 'exp27_checkpoint.zip')
                if os.path.isfile(checkpoint) and os.path.getsize(checkpoint) <= 2_000_000:
                    panel = mo.vstack([panel, mo.Html(_e27_embedded_zip_html(checkpoint))])
                mo.output.replace(panel)
            except Exception as exc:
                print("refresh failed: " + str(exc)[:160])
        else:
            beat = (status or {}).get("heartbeat_utc")
            print("E27 state=%s phase=%s heartbeat=%s" % ((status or {}).get("state"),
                                                          (status or {}).get("phase"), beat))
        if status and status.get("phase") == "done" and status.get("state") in ("complete", "error"):
            return status
        if status and not _e27_is_live(status) and status.get("state") not in ("complete", "error"):
            print("E27_STOPPED: no live supervisor and no final state; see logs under " + exp_root)
            return status
        time.sleep(_e27_REFRESH_SECONDS)


def _e27_small_image(path, max_width, jpeg):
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


def _e27_zip_sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _e27_offer_zip(mo, path):
    """One line with path, size and sha256, then one download button. Lazy (callable) data is tried first; inline
    bytes are used only when the zip is <= _e27_INLINE_ZIP_LIMIT. Returns how the button was offered."""
    import os
    name = os.path.basename(path)
    size = os.path.getsize(path)
    print("RESULTS_ZIP %s bytes=%d sha256=%s" % (path, size, _e27_zip_sha256(path)))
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
    if size <= _e27_INLINE_ZIP_LIMIT:
        element = mo.download(data=read_zip(), filename=name, mimetype="application/zip", label="Download " + name)
        mo.output.append(element)
        return "inline"
    print("zip too large for an inline button; open it from " + path)
    return "path"


def _e27_embedded_zip_html(path):
    """Literal ZIP bytes and SHA in saved HTML, independent of the running kernel."""
    import os
    import base64
    import html
    import hashlib
    with open(path, 'rb') as stream:
        data = stream.read()
    if len(data) > 2_000_000:
        raise ValueError('Summary exceeds the durable inline 2 MB limit')
    name = html.escape(os.path.basename(path), quote=True)
    encoded = base64.b64encode(data).decode('ascii')
    sha = hashlib.sha256(data).hexdigest()
    return ('<p>Embedded %s · %d bytes · SHA256 <code>%s</code></p>'
            '<a download="%s" href="data:application/zip;base64,%s">Save embedded ZIP</a>'
            '<details><summary>Copyable base64 fallback</summary><textarea readonly rows="2" style="width:100%%">%s</textarea></details>') % (
                name, len(data), sha, name, encoded, encoded)


def _e27_show_summary_inline(mo, path):
    """The summary zip (<= 2 MB) as an INLINE download: bytes in the cell output, never a lazy callable, so the button
    stays in the saved notebook. The sha256 of the zip is printed."""
    import os
    import base64
    import html
    name = os.path.basename(path)
    with open(path, "rb") as stream:
        data = stream.read()
    print("SUMMARY_ZIP %s bytes=%d sha256=%s" % (path, len(data), _e27_zip_sha256(path)))
    if mo is None:
        return "none"
    if len(data) > 2_000_000:
        raise ValueError('Summary exceeds the durable inline 2 MB limit')
    mo.output.append(mo.Html(_e27_embedded_zip_html(path)))
    element = mo.download(data=data, filename=name, mimetype="application/zip", label="Download " + name)
    mo.output.append(element)
    return "inline"


def _e27_show_results(exp_root):
    import glob
    import os
    run = os.path.join(exp_root, "run")
    print("E27_COMPLETE showing results")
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
        for name, width in (("loss_curves.png", 640), ("gradient_curves.png", 640), ("entity_recovery.png", 640),
                            ("heldout_margin.png", 640)):
            uri = _e27_small_image(os.path.join(run, name), width, True)
            if uri:
                mo.output.append(mo.image(src=uri, alt=name))
        for path in sorted(glob.glob(os.path.join(run, "grounding", "pair_*.png")))[:6]:
            uri = _e27_small_image(path, 480, True)
            if uri:
                mo.output.append(mo.image(src=uri, alt=os.path.basename(path)))
    summary_zip = os.path.join(exp_root, "exp27_summary.zip")
    if os.path.isfile(summary_zip):
        _e27_show_summary_inline(mo, summary_zip)
    for name in ("exp27_results.zip", "exp27_results_light.zip"):
        path = os.path.join(exp_root, name)
        if os.path.isfile(path):
            _e27_offer_zip(mo, path)
    return "shown"


def _e27_finish(exp_root, final):
    """Complete: show the results. Error: print the errors and, when a results zip was written, show it too.
    Returns None when there is no final state, so the caller decides what to report."""
    import os
    if final and final.get("state") == "complete":
        return _e27_show_results(exp_root)
    if final and final.get("state") == "error":
        print("E27_FAILED errors: " + str(final.get("errors"))[-800:])
        if os.path.isfile(os.path.join(exp_root, "exp27_results.zip")):
            _e27_show_results(exp_root)
        return "error"
    return None


def _e27_entry():
    print("DISPATCH " + _e27_NAME + " " + _e27_UTC_TAG)
    if not _e27_molab_guard():
        print("E27_NOT_MOLAB refusing: pretrained execution only in MoLab (linux + /marimo); nothing written")
        return "not_molab"
    exp_root = _e27_exp_root()
    same_bundle = _e27_read_marker(exp_root) == _e27_SHA256  # the bundle marker is checked before any status
    status = _e27_read_status(exp_root)
    if _e27_is_live(status):
        print("E27_LIVE_RUN heartbeat fresh or pid alive; not relaunching, not unpacking; attaching")
        final = _e27_attach(exp_root)
        result = _e27_finish(exp_root, final)
        return "live" if result is None else result
    if not same_bundle and status is not None:
        print("E27_STALE_STATUS written by another bundle; not shown, relaunching")
        status = None
    if status and status.get("state") == "complete":
        return _e27_show_results(exp_root)
    if not _e27_preflight():
        return "preflight_failed"
    _e27_unpack(exp_root)
    print("UNPACKED " + exp_root)
    if status and status.get("state") in ("starting", "running", "error"):
        print("E27_PREVIOUS_RUN state=%s; relaunching (finished runs are skipped)" % status.get("state"))
    pid, log_path = _e27_start_supervisor(exp_root, _e27_hf_cache())
    print("E27_LAUNCHED pid=%s log=%s" % (pid, log_path))
    final = _e27_attach(exp_root)
    result = _e27_finish(exp_root, final)
    return "launched" if result is None else result


if not __import__("os").environ.get("E27_NO_AUTORUN"):
    _e27_last = _e27_entry()
