import marimo

__generated_with = '0.19.0'
app = marimo.App(width='medium')


@app.cell
def _():
    import base64
    import hashlib
    import io
    import json
    import os
    import subprocess
    import sys
    import zipfile
    from pathlib import Path
    import marimo as mo
    if sys.platform != 'linux' or not Path('/marimo').is_dir():
        raise RuntimeError('MoLab only; no local model runs')
    bundle_bytes = base64.b64decode('__BUNDLE_BASE64__')
    bundle_sha = '__BUNDLE_SHA__'
    if hashlib.sha256(bundle_bytes).hexdigest() != bundle_sha:
        raise ValueError('Embedded bundle digest mismatch')
    pilot_root = Path('/marimo/exp30_ert_tuning_20261213') / bundle_sha[:16]
    pilot_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(bundle_bytes)) as archive:
        manifest = json.loads(archive.read('MANIFEST.json'))
        for name in archive.namelist():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe bundle path')
            data = archive.read(name)
            if name != 'MANIFEST.json' and hashlib.sha256(data).hexdigest() != manifest['files'][name]:
                raise ValueError('Member digest mismatch')
            destination = pilot_root/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and destination.read_bytes() != data:
                raise ValueError('Existing immutable member differs')
            destination.write_bytes(data)
    mo.md(f'Exp30 prepared at `{pilot_root}`. No models loaded. Use smoke only after bundle verification. '
          'The smoke runs all seven configurations on pairs20–21 for3steps. Weights stay in MoLab.')
    return Path, json, mo, os, pilot_root, subprocess, sys


@app.cell
def _(mo):
    smoke_button = mo.ui.run_button(label='Run verified 2-pair, 3-step technical smoke')
    mo.vstack([mo.md('Explicit technical smoke; permits missing weights to download inside MoLab.'), smoke_button])
    return (smoke_button,)


@app.cell
def _(Path, json, mo, os, pilot_root, smoke_button, subprocess, sys):
    mo.stop(not smoke_button.value)
    pid_file = pilot_root/'smoke.pid'
    active_pid = None
    if pid_file.exists():
        try:
            candidate = int(pid_file.read_text())
            os.kill(candidate, 0)
            active_pid = candidate
        except (ProcessLookupError, ValueError):
            pass
    if active_pid is None:
        log = (pilot_root/'smoke_launcher.log').open('a')
        process = subprocess.Popen([sys.executable, str(pilot_root/'code/run_pilot.py'), '--root',
                                    str(pilot_root), '--pairs', '20', '21', '--steps', '3', '--allow-downloads'],
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                   env={**os.environ, 'PYTHONPATH': str(pilot_root/'code'),
                                        'HF_HOME': '/marimo/exp30_model_cache'})
        log.close()
        active_pid = process.pid
        pid_file.write_text(str(active_pid))
    mo.md(f'Smoke PID `{active_pid}`. Log: `{pilot_root / "smoke_launcher.log"}`. '
          'Use the explicit CLI for the50step dev grid after smoke approval.')
    return


if __name__ == '__main__':
    app.run()
