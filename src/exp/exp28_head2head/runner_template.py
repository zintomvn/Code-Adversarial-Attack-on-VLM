# Exp28 head-to-head (ERT vs MPCAttack vs PRAF, 100 pairs, four VLMs) self-contained runner. Use in a marimo cell:
#   exec(open(<this file>).read(), globals())
# Relies on no module-path variable; every top-level name is _e28_ prefixed.
# Installs ONLY the packages approved on 2026-12-12 (IMPLEMENTATION_SPEC section 3d), inside MoLab, and nothing else:
#   a separate Gemma venv (<exp root>/venv_gemma): transformers==5.20.1, tokenizers==0.23.3, torch==2.11.0 (pip pulls their
#   dependencies); and bitsandbytes, accelerate, sentencepiece in the MoLab base environment, only the ones not importable.
# The runner sets E28_GEMMA_INSTALL_APPROVED=1 and E28_JUDGE_APPROVED=1 for itself and the supervisor (the user approved both).
# Order: DISPATCH -> MoLab guard -> read status -> live? attach : complete? show : preflight (attack and judge imports,
# before any install) -> approved installs -> preflight after installs (caption imports, recorded) -> unpack -> launch -> attach. Nothing is written to disk before the MoLab guard passes. Rerunning the cell re-attaches and never
# relaunches.
_e28_SHA256 = "__E28_ZIP_SHA256__"
_e28_UTC_TAG = "__E28_UTC_TAG__"
_e28_NAME = "exp28_head2head_20261212"
# Imports the attack and the judge/GPT path need in the base environment. Checked BEFORE any install (none of these is
# installed by the runner): a missing one stops the run in the first minutes. PRAF chain: omegaconf, yaml, hydra; judge and
# GPT-5.4 path: openai; the image stack: PIL, numpy.
_e28_REQUIRED = ("torch", "torchvision", "transformers", "huggingface_hub", "numpy", "PIL", "omegaconf", "yaml", "tqdm",
                 "hydra", "openai")
_e28_GEMMA_IMPORTS = ("torch", "transformers", "tokenizers", "huggingface_hub", "PIL", "numpy")  # = gemma_captioner.REQUIRED
_e28_GEMMA_VENV = "venv_gemma"
_e28_GEMMA_PINS = ("transformers==5.20.1", "tokenizers==0.23.3", "torch==2.11.0")
_e28_BASE_INSTALLS = ("bitsandbytes", "accelerate", "sentencepiece")
_e28_BASE_PINNED = ("torch", "torchvision", "transformers", "numpy", "huggingface_hub")   # constrained, never changed
_e28_STALE_SECONDS = 180.0
_e28_MIN_FREE_GB = 5.0
_e28_REFRESH_SECONDS = 20
_e28_INLINE_ZIP_LIMIT = 2_000_000
_e28_METHODS = ("ERT", "MPC", "PRAF")
_e28_ATTACK_METHODS = ("ERT", "PRAF")
_e28_CAPTION_MODELS = ("qwen3_vl", "internvl", "gemma4_e4b", "gpt54")
_e28_LANES = {"a": tuple(range(0, 100, 3)), "b": tuple(range(1, 100, 3)), "c": tuple(range(2, 100, 3))}
_e28_PAIRS = tuple(range(0, 100))
_e28_PER_METHOD = len(_e28_PAIRS)
_e28_RUN_TOTAL = len(_e28_ATTACK_METHODS) * _e28_PER_METHOD          # 200 attack runs
_e28_CAPTION_TOTAL = len(_e28_PAIRS) + len(_e28_PAIRS) * len(_e28_METHODS)   # 400 per VLM
_e28_JUDGE_TOTAL = len(_e28_CAPTION_MODELS) * len(_e28_METHODS) * _e28_PER_METHOD   # 1200
_e28_FINAL_STEPS = 300
_e28_ZIP_B64 = """
__E28_ZIP_B64__
"""


def _e28_marimo_root():
    import os
    return os.environ.get("E28_MARIMO_ROOT", "/marimo")


def _e28_python():
    import os
    import sys
    return os.environ.get("E28_PYTHON", sys.executable)


def _e28_exp_root():
    import os
    return os.path.join(_e28_marimo_root(), _e28_NAME)


def _e28_molab_guard():
    import os
    import sys
    return sys.platform.startswith("linux") and os.path.isdir("/marimo")


def _e28_bundle_bytes():
    import base64
    import hashlib
    data = base64.b64decode("".join(_e28_ZIP_B64.split()))
    digest = hashlib.sha256(data).hexdigest()
    if digest != _e28_SHA256:
        raise ValueError("E28_BAD_BUNDLE sha256 " + digest + " != " + _e28_SHA256)
    return data


_e28_ARCHIVE_ITEMS = ("run", "logs", "status", "status.json", "exp28_results.zip", "exp28_results_light.zip",
                      "exp28_summary.zip")


def _e28_read_marker(exp_root):
    import os
    path = os.path.join(exp_root, "BUNDLE_SHA256")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as stream:
        return stream.read().strip()


def _e28_archive_previous(exp_root):
    """A changed bundle starts clean: run/ is renamed to run_prev_<UTC tag>_<n>/ and the logs, status, status.json
    and results zips of the previous attempt move into it. Nothing is deleted. Returns the folder, or None."""
    import os
    present = [name for name in _e28_ARCHIVE_ITEMS if os.path.lexists(os.path.join(exp_root, name))]
    if not present:
        return None
    index = 1
    while os.path.lexists(os.path.join(exp_root, "run_prev_%s_%d" % (_e28_UTC_TAG, index))):
        index += 1
    target = os.path.join(exp_root, "run_prev_%s_%d" % (_e28_UTC_TAG, index))
    if "run" in present:
        os.rename(os.path.join(exp_root, "run"), target)
    else:
        os.makedirs(target)
    for name in present:
        if name != "run":
            os.rename(os.path.join(exp_root, name), os.path.join(target, name))
    return target


def _e28_unpack(exp_root):
    import io
    import os
    import shutil
    import zipfile
    marker = os.path.join(exp_root, "BUNDLE_SHA256")
    code_dir = os.path.join(exp_root, "code")
    recorded = _e28_read_marker(exp_root)
    if recorded == _e28_SHA256 and os.path.isdir(code_dir):
        return False  # same bundle: run/ stays, so finished runs are skipped
    data = _e28_bundle_bytes()  # verified before anything on disk changes
    if recorded != _e28_SHA256:
        archived = _e28_archive_previous(exp_root)  # protocol.json holds code hashes: old run/ cannot be reused
        if archived:
            print("E28_ARCHIVED previous attempt -> " + archived)
    if os.path.lexists(marker):
        os.remove(marker)  # stale or half-finished unpack: the marker goes first and is written last
    os.makedirs(exp_root, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.namelist():
            if not member.startswith(("code/", "inputs/")):
                continue
            parts = member.split("/")
            if ".." in parts or member.startswith("/"):
                raise ValueError("E28_UNSAFE_MEMBER " + member)
            target = os.path.join(exp_root, *parts)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with archive.open(member) as source, open(target, "wb") as sink:
                shutil.copyfileobj(source, sink)
    with open(marker, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(_e28_SHA256 + "\n")
    return True


def _e28_cuda_ok():
    import torch
    return bool(torch.cuda.is_available())


def _e28_run_logged(command, log_path):
    """Runs one approved install command; its output goes to log_path (the commands carry no secret)."""
    import subprocess
    with open(log_path, "a", encoding="utf-8") as stream:
        stream.write("$ " + " ".join(command) + "\n")
        stream.flush()
        return subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def _e28_venv_versions(python, names):
    """Versions as seen by one interpreter (None when a package is absent there)."""
    import json
    import subprocess
    code = ("import importlib.metadata as m, json, sys\n"
            "names = %r\n"
            "out = {}\n"
            "for n in names:\n"
            "    try:\n"
            "        out[n] = m.version(n)\n"
            "    except Exception:\n"
            "        out[n] = None\n"
            "print(json.dumps(out))\n") % (list(names),)
    try:
        return json.loads(subprocess.check_output([python, "-c", code], stderr=subprocess.DEVNULL).decode("utf-8"))
    except Exception:
        return {name: None for name in names}


def _e28_install_approved(exp_root):
    """Approved installs only (user approval 2026-12-12). Failures are recorded in install/install_receipt.json. A Gemma venv
    failure skips that VLM (E28_MISSING_PACKAGES); a base-environment change or failure is returned to the caller, which stops
    the run before unpack and launch.
    Returns the receipt dict."""
    import importlib.util
    import json
    import os
    import sys
    import time
    if os.environ.get("E28_GEMMA_INSTALL_APPROVED") != "1":
        return {"status": "not_approved"}
    folder = os.path.join(exp_root, "install")
    os.makedirs(folder, exist_ok=True)
    log = os.path.join(folder, "install_%s.log" % _e28_UTC_TAG)
    receipt = {"checked_unix": time.time(), "approval": "user 2026-12-12 (IMPLEMENTATION_SPEC 3c, 3d)",
               "gemma_venv": None, "base_environment": None}
    venv_dir = os.path.join(exp_root, _e28_GEMMA_VENV)
    venv_python = os.path.join(venv_dir, "bin", "python")
    gemma = {"path": venv_dir, "python": venv_python, "packages": list(_e28_GEMMA_PINS),
             "system_site_packages": True}
    try:
        if not os.path.isfile(venv_python):
            # --system-site-packages: the MoLab base packages (PIL, numpy, openai, ...) stay visible; only the pinned
            # packages above are installed into this venv.
            gemma["venv_returncode"] = _e28_run_logged([sys.executable, "-m", "venv", "--system-site-packages", venv_dir], log)
        if os.path.isfile(venv_python):
            gemma["pip_returncode"] = _e28_run_logged([venv_python, "-m", "pip", "install", *_e28_GEMMA_PINS], log)
        gemma["versions"] = _e28_venv_versions(venv_python, ("transformers", "tokenizers", "torch", "PIL", "numpy"))
        gemma["ok"] = bool(gemma.get("pip_returncode") == 0)
    except Exception as exc:
        gemma.update(ok=False, error=type(exc).__name__)
    receipt["gemma_venv"] = gemma
    base = {"packages": list(_e28_BASE_INSTALLS), "constrained_to": list(_e28_BASE_PINNED)}
    missing = [name for name in _e28_BASE_INSTALLS if importlib.util.find_spec(name) is None]
    base["installed_now"] = missing
    try:
        # The MoLab base versions are pinned with a constraints file: the approved installs may add the missing packages
        # but cannot upgrade or downgrade torch, torchvision, transformers, numpy or huggingface_hub.
        before = _e28_venv_versions(sys.executable, _e28_BASE_PINNED)
        constraints = os.path.join(folder, "base_constraints.txt")
        with open(constraints, "w", encoding="utf-8", newline="\n") as stream:
            for name in _e28_BASE_PINNED:
                if before.get(name):
                    stream.write("%s==%s\n" % (name, before[name]))
        base["constraints"] = constraints
        base["before"] = before
        if missing:
            base["pip_returncode"] = _e28_run_logged(
                [sys.executable, "-m", "pip", "install", "-c", constraints, *missing], log)
        base["after"] = _e28_venv_versions(sys.executable, _e28_BASE_PINNED)
        base["changed"] = {name: [before.get(name), base["after"].get(name)] for name in _e28_BASE_PINNED
                           if before.get(name) != base["after"].get(name)}
        base["import_returncode"] = _e28_run_logged(
            [sys.executable, "-c", "import torch, torchvision, transformers, numpy, huggingface_hub"], log)
        base["ok"] = bool(base.get("pip_returncode", 0) == 0 and not base["changed"]
                          and base["import_returncode"] == 0)
    except Exception as exc:
        base.update(ok=False, error=type(exc).__name__)
    receipt["base_environment"] = base
    temp = os.path.join(folder, "install_receipt.json.tmp")
    with open(temp, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, default=str)
    os.replace(temp, os.path.join(folder, "install_receipt.json"))
    print("E28_INSTALL gemma_venv ok=%s base ok=%s (receipt: install/install_receipt.json)" % (gemma.get("ok"), base.get("ok")))
    return receipt


def _e28_missing(names):
    """Names that cannot be found in this interpreter (find_spec: nothing is imported)."""
    import importlib.util
    return [name for name in names if importlib.util.find_spec(name) is None]


def _e28_after_install_check(exp_root):
    """Second early check, after the approved installs and still before any attack: the caption imports of the base
    environment and of the Gemma venv. Missing ones are printed and written to install/preflight.json. The supervisor then
    skips only the VLM that needs them (E28_MISSING_PACKAGES): nothing is substituted and nothing is installed here."""
    import json
    import os
    import subprocess
    venv_python = os.path.join(exp_root, _e28_GEMMA_VENV, "bin", "python")
    if os.path.isfile(venv_python):
        probe = "import importlib.util, sys\nprint(' '.join(n for n in sys.argv[1:] if importlib.util.find_spec(n) is None))"
        done = subprocess.run([venv_python, "-c", probe, *_e28_GEMMA_IMPORTS], capture_output=True, text=True)
        gemma_missing = done.stdout.split() if done.returncode == 0 else ["(venv probe rc=%s)" % done.returncode]
    else:
        gemma_missing = ["(venv python missing)"]
    record = {"base_missing": _e28_missing(_e28_BASE_INSTALLS), "gemma_missing": gemma_missing}
    folder = os.path.join(exp_root, "install")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "preflight.json"), "w", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
    print("E28_PREFLIGHT_AFTER_INSTALL base_missing=%s gemma_missing=%s" % (record["base_missing"], record["gemma_missing"]))
    return record


def _e28_preflight():
    import importlib
    import os
    import shutil
    missing = []
    for name in _e28_REQUIRED:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
    if missing:
        print("E28_MISSING_PACKAGES " + " ".join(missing) + " (stopped; nothing installed)")
        return False
    os.makedirs(_e28_marimo_root(), exist_ok=True)
    free_gb = shutil.disk_usage(_e28_marimo_root()).free / 1e9
    if free_gb < _e28_MIN_FREE_GB:
        print("E28_LOW_DISK free_gb=%.2f need=%.1f" % (free_gb, _e28_MIN_FREE_GB))
        return False
    if not _e28_cuda_ok():
        print("E28_NO_CUDA torch.cuda.is_available() is False; pretrained execution needs the MoLab GPU")
        return False
    print("E28_PREFLIGHT_OK free_gb=%.1f" % free_gb)
    return True


def _e28_read_status(exp_root):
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


def _e28_read_cmdline(pid):
    """Command line of a pid from /proc, or None when unreadable (also when /proc does not exist, e.g. Windows)."""
    try:
        with open("/proc/%d/cmdline" % int(pid), "rb") as stream:
            return stream.read().decode("utf-8", "replace")
    except (OSError, TypeError, ValueError):
        return None


def _e28_pid_alive(pid):
    """Alive only if /proc shows this run's own name in the command line, so a reused pid does not count."""
    if pid is None:
        return False
    cmdline = _e28_read_cmdline(pid)
    return bool(cmdline) and _e28_NAME in cmdline


def _e28_is_live(status):
    import time
    if not status:
        return False
    state = status.get("state")
    lanes = status.get("lanes") or {}
    lane_alive = any(_e28_pid_alive(info.get("pid")) for info in lanes.values() if isinstance(info, dict))
    if state == "error":
        return lane_alive
    if state not in ("starting", "running"):
        return False
    heartbeat = float(status.get("heartbeat_unix") or 0.0)
    fresh = (time.time() - heartbeat) < _e28_STALE_SECONDS
    return fresh or _e28_pid_alive(status.get("pid")) or lane_alive


def _e28_hf_cache():
    import glob
    import os
    candidates = []
    if os.environ.get("HF_HUB_CACHE"):
        candidates.append(os.environ["HF_HUB_CACHE"])
    candidates.append(os.path.join(_e28_marimo_root(), "exp19_step_momentum_20261211", "hf_cache"))
    candidates.append(os.path.join(_e28_marimo_root(), "exp27_ert_transfer_20261212", "hf_cache"))
    candidates += sorted(glob.glob(os.path.join(_e28_marimo_root(), "__marimo__", "cache", "*", "hf_cache")))
    candidates.append(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))
    for candidate in candidates:
        if os.path.isdir(os.path.join(candidate, "models--openai--clip-vit-base-patch16")):
            return candidate
    return os.path.join(_e28_exp_root(), "hf_cache")


def _e28_start_supervisor(exp_root, cache):
    import json
    import os
    import subprocess
    import time
    code = os.path.join(exp_root, "code")
    logs = os.path.join(exp_root, "logs")
    os.makedirs(logs, exist_ok=True)
    os.makedirs(os.path.join(exp_root, "status"), exist_ok=True)
    log_path = os.path.join(logs, "supervisor_%s.log" % _e28_UTC_TAG)
    now = time.time()
    with open(os.path.join(exp_root, "status.json"), "w", encoding="utf-8", newline="\n") as stream:
        json.dump(dict(state="starting", phase="launch", heartbeat_unix=now,
                       heartbeat_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
                       progress={}, lanes={}, prefetch={}, captions={}, errors=[]), stream)
    env = dict(os.environ)
    env["PYTHONPATH"] = code
    env["HF_HUB_CACHE"] = cache
    env["PYTHONUNBUFFERED"] = "1"
    env["E28_JUDGE_APPROVED"] = "1"          # user approval 2026-12-12; the supervisor still refuses without it
    handle = open(log_path, "ab")
    process = subprocess.Popen([_e28_python(), os.path.join(code, "supervisor.py"), "--root", exp_root],
                               stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                               cwd=exp_root, env=env, start_new_session=True)
    handle.close()  # the child keeps its own copy of the log descriptor
    return process.pid, log_path


def _e28_tail(path, lines=2):
    import os
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as stream:
        return [item.rstrip()[:160] for item in stream.read().splitlines()[-lines:]]


def _e28_eta(seconds):
    if seconds is None:
        return "NA"
    seconds = int(max(0, seconds))
    return "%d:%02d:%02d" % (seconds // 3600, (seconds % 3600) // 60, seconds % 60)


def _e28_supervisor_logs(exp_root):
    import os
    logs = os.path.join(exp_root, "logs")
    if not os.path.isdir(logs):
        return []
    return [os.path.join(logs, name) for name in sorted(os.listdir(logs))
            if name.startswith("supervisor_") and name.endswith(".log")]


def _e28_latest_lane_log(exp_root, lane):
    import glob
    import os
    logs = glob.glob(os.path.join(exp_root, "logs", "lane_%s_*.log" % lane))
    return max(logs, key=os.path.getmtime) if logs else os.path.join(exp_root, "logs", "none")


def _e28_render(status, exp_root):
    """Bounded markdown: header, stage, run counts (ERT and PRAF attacked, MPC bundled), smoke, held-out, captions for the
    four VLMs, judge, one row per lane, log tail."""
    import time
    status = status or {}
    now = time.time()
    started = float(status.get("started_unix") or now)
    beat = float(status.get("heartbeat_unix") or now)
    progress = status.get("progress") or {}
    lines = ["**Exp28 head-to-head (ERT vs MPC vs PRAF; 100 pairs; 4 VLMs)** `%s`" % _e28_NAME,
             "UTC %s · phase `%s` · state `%s` · elapsed %s · heartbeat %ds ago" % (
                 time.strftime("%H:%M:%S", time.gmtime(now)), status.get("phase"), status.get("state"),
                 _e28_eta(now - started), int(now - beat)), ""]
    counts = []
    total_complete = 0
    for method in _e28_ATTACK_METHODS:
        done = sum(1 for info in (progress.get(method) or {}).values() if info.get("status") == "complete")
        total_complete += done
        counts.append("%s %d/%d" % (method, done, _e28_PER_METHOD))
    bundle = status.get("mpc_bundle") or {}
    mpc_text = ("MPC bundled (not attacked) %s/%d" % (bundle.get("complete", "NA"), _e28_PER_METHOD)
                if bundle else "MPC bundled: pending")
    lines.append("**attack runs complete %d/%d** (per method: %s; %s)" % (
        total_complete, _e28_RUN_TOTAL, ", ".join(counts), mpc_text))
    prefetch = status.get("prefetch") or {}
    if prefetch:
        lines.append("prefetch: " + ", ".join("%s %s" % (repo.split("/")[-1], state)
                                              for repo, state in sorted(prefetch.items())))
    if status.get("smoke"):
        results = (status["smoke"].get("results") or {})
        lines.append("smoke (pair 20, 3 steps): " + (", ".join("%s %s" % (m, "ok" if v.get("ok") else "FAIL")
                                                              for m, v in sorted(results.items())) or "running"))
    if status.get("heldout"):
        held = status["heldout"]
        lines.append("held-out (stage 1b): %s %s" % (held.get("status"), " ".join(
            "%s=%s" % (k, v) for k, v in sorted((held.get("models") or {}).items()))))
    captions = status.get("captions") or {}
    if captions:
        progress_c = captions.get("progress") or {}
        states_c = captions.get("states") or {}
        lines.append("captions (stage 2a, caption k/%d per VLM): " % _e28_CAPTION_TOTAL + ", ".join(
            "%s %d/%d%s" % (model, int((progress_c.get(model) or {}).get("lines", 0)), _e28_CAPTION_TOTAL,
                            " [%s]" % states_c[model] if states_c.get(model) not in (None, "complete", "running") else "")
            for model in _e28_CAPTION_MODELS))
    judge = status.get("judge") or {}
    if judge:
        lines.append("judge (judge k/%d, gpt-4o-mini): %s %s/%d" % (_e28_JUDGE_TOTAL, judge.get("state"),
                                                                    judge.get("k", 0), _e28_JUDGE_TOTAL))
    lines += ["", "| lane | state | method | chunk pairs | steps done | current pid | loss (method's own) | log |",
              "|---|---|---|---|---|---|---|---|"]
    lanes_status = status.get("lanes") or {}
    for lane in _e28_LANES:
        info = lanes_status.get(lane) or {}
        loss = (info.get("loss") or {})
        loss_text = loss.get("text") or ("NA" if not loss else "step %s loss %s" % (loss.get("step"), loss.get("loss")))
        pairs = info.get("pairs") or []
        span = ("%04d..%04d" % (pairs[0], pairs[-1])) if pairs else "-"
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            lane, info.get("state", "-"), info.get("method") or "-", span, info.get("steps_done", "-"),
            info.get("pid") or "-", loss_text, (info.get("log") or "-")[-40:]))
    tail = []
    if status.get("phase") in ("prefetch", "smoke"):
        for method in _e28_ATTACK_METHODS:
            tail += _e28_tail("%s/logs/smoke_%s.log" % (exp_root, method), 1)
    for lane in _e28_LANES:
        tail += _e28_tail(_e28_latest_lane_log(exp_root, lane), 2)
    if status.get("phase") == "heldout":
        tail += _e28_tail("%s/logs/heldout.log" % exp_root, 4)
    if status.get("phase") in ("captions", "heldout"):
        for model in _e28_CAPTION_MODELS:
            tail += _e28_tail("%s/logs/captions_%s.log" % (exp_root, model), 1)
    if status.get("phase") == "judge":
        tail += _e28_tail("%s/logs/judge.log" % exp_root, 3)
    if tail:
        lines += ["", "log tail:", "```"] + tail[-8:] + ["```"]
    errors = status.get("errors") or []
    if errors:
        lines += ["", "errors: `" + str(errors)[-600:] + "`"]
    return "\n".join(lines)


def _e28_attach(exp_root):
    """Refresh in place every _e28_REFRESH_SECONDS until the run is done. Ctrl-C leaves the supervisor running."""
    import time
    try:
        import marimo as mo
    except Exception:
        mo = None
    status = None
    while True:
        status = _e28_read_status(exp_root)
        if mo is not None:
            try:
                panel = mo.md(_e28_render(status, exp_root))
                import os
                checkpoint = os.path.join(exp_root, 'exp28_checkpoint.zip')
                if os.path.isfile(checkpoint) and os.path.getsize(checkpoint) <= 2_000_000:
                    panel = mo.vstack([panel, mo.Html(_e28_embedded_zip_html(checkpoint))])
                mo.output.replace(panel)
            except Exception as exc:
                print("refresh failed: " + str(exc)[:160])
        else:
            beat = (status or {}).get("heartbeat_utc")
            print("E28 state=%s phase=%s heartbeat=%s" % ((status or {}).get("state"),
                                                          (status or {}).get("phase"), beat))
        if status and status.get("phase") == "done" and status.get("state") in ("complete", "error"):
            return status
        if status and not _e28_is_live(status) and status.get("state") not in ("complete", "error"):
            print("E28_STOPPED: no live supervisor and no final state; see logs under " + exp_root)
            return status
        time.sleep(_e28_REFRESH_SECONDS)


def _e28_small_image(path, max_width, jpeg):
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


def _e28_zip_sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _e28_offer_zip(mo, path):
    """One line with path, size and sha256, then one download button. Lazy (callable) data is tried first; inline
    bytes are used only when the zip is <= _e28_INLINE_ZIP_LIMIT. Returns how the button was offered."""
    import os
    name = os.path.basename(path)
    size = os.path.getsize(path)
    print("RESULTS_ZIP %s bytes=%d sha256=%s" % (path, size, _e28_zip_sha256(path)))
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
    if size <= _e28_INLINE_ZIP_LIMIT:
        element = mo.download(data=read_zip(), filename=name, mimetype="application/zip", label="Download " + name)
        mo.output.append(element)
        return "inline"
    print("zip too large for an inline button; open it from " + path)
    return "path"


def _e28_embedded_zip_html(path):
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


def _e28_show_summary_inline(mo, path):
    """The summary zip (<= 2 MB) as an INLINE download: bytes in the cell output, never a lazy callable, so the button
    stays in the saved notebook. The sha256 of the zip is printed."""
    import os
    import base64
    import html
    name = os.path.basename(path)
    with open(path, "rb") as stream:
        data = stream.read()
    print("SUMMARY_ZIP %s bytes=%d sha256=%s" % (path, len(data), _e28_zip_sha256(path)))
    if mo is None:
        return "none"
    if len(data) > 2_000_000:
        raise ValueError('Summary exceeds the durable inline 2 MB limit')
    mo.output.append(mo.Html(_e28_embedded_zip_html(path)))
    element = mo.download(data=data, filename=name, mimetype="application/zip", label="Download " + name)
    mo.output.append(element)
    return "inline"


def _e28_show_results(exp_root):
    import glob
    import os
    run = os.path.join(exp_root, "run")
    print("E28_COMPLETE showing results")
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
        for path in sorted(glob.glob(os.path.join(run, "figures", "*.png")))[:4]:
            uri = _e28_small_image(path, 720, True)
            if uri:
                mo.output.append(mo.image(src=uri, alt=os.path.basename(path)))
    summary_zip = os.path.join(exp_root, "exp28_summary.zip")
    if os.path.isfile(summary_zip):
        _e28_show_summary_inline(mo, summary_zip)
    for name in ("exp28_results.zip", "exp28_results_light.zip"):
        path = os.path.join(exp_root, name)
        if os.path.isfile(path):
            _e28_offer_zip(mo, path)
    return "shown"


def _e28_finish(exp_root, final):
    """Complete: show the results. Error: print the errors and, when a results zip was written, show it too.
    Returns None when there is no final state, so the caller decides what to report."""
    import os
    if final and final.get("state") == "complete":
        return _e28_show_results(exp_root)
    if final and final.get("state") == "error":
        print("E28_FAILED errors: " + str(final.get("errors"))[-800:])
        if os.path.isfile(os.path.join(exp_root, "exp28_results.zip")):
            _e28_show_results(exp_root)
        return "error"
    return None


def _e28_entry():
    import os
    print("DISPATCH " + _e28_NAME + " " + _e28_UTC_TAG)
    if not _e28_molab_guard():
        print("E28_NOT_MOLAB refusing: pretrained execution only in MoLab (linux + /marimo); nothing written")
        return "not_molab"
    exp_root = _e28_exp_root()
    live_sha = _e28_read_marker(exp_root)
    same_bundle = live_sha == _e28_SHA256  # the bundle marker is checked before any status
    status = _e28_read_status(exp_root)
    if _e28_is_live(status):
        print("E28_BUNDLE live_run=%s this_bundle=%s same=%s" % (live_sha, _e28_SHA256, same_bundle))
        if not same_bundle:
            print("E28_BUNDLE_MISMATCH the live run was started from another bundle; not attaching, not relaunching, "
                  "nothing written. Stop that run or attach from the cell that started it.")
            return "bundle_mismatch"
        print("E28_LIVE_RUN heartbeat fresh or pid alive; not relaunching, not unpacking; attaching")
        final = _e28_attach(exp_root)
        result = _e28_finish(exp_root, final)
        return "live" if result is None else result
    if not same_bundle and status is not None:
        print("E28_STALE_STATUS written by another bundle; not shown, relaunching")
        status = None
    if status and status.get("state") == "complete":
        return _e28_show_results(exp_root)
    if not _e28_preflight():
        return "preflight_failed"
    os.environ["E28_GEMMA_INSTALL_APPROVED"] = "1"   # user approval 2026-12-12: the approved installs run here
    os.environ["E28_JUDGE_APPROVED"] = "1"           # user approval 2026-12-12: the judge may run after captions
    install = _e28_install_approved(exp_root)
    base = install.get("base_environment") or {}
    if base and not base.get("ok"):
        print("E28_BASE_ENV_CHANGED base packages changed or broken (changed=%s); stopped before unpack and launch; "
              "see install/install_receipt.json" % (base.get("changed"),))
        return "base_env_changed"
    _e28_after_install_check(exp_root)
    _e28_unpack(exp_root)
    print("UNPACKED " + exp_root)
    if status and status.get("state") in ("starting", "running", "error"):
        print("E28_PREVIOUS_RUN state=%s; relaunching (finished runs are skipped)" % status.get("state"))
    pid, log_path = _e28_start_supervisor(exp_root, _e28_hf_cache())
    print("E28_LAUNCHED pid=%s log=%s" % (pid, log_path))
    final = _e28_attach(exp_root)
    result = _e28_finish(exp_root, final)
    return "launched" if result is None else result


if not __import__("os").environ.get("E28_NO_AUTORUN"):
    _e28_last = _e28_entry()
