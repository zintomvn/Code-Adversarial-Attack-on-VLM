"""Paste-in thin cells for the existing MoLab notebook; not a notebook reset.

Keep the current OAuth cell and its live object unchanged. These cells only
read the active five-method generation's files. They never authenticate,
download, prepare, launch, stop, or run a model.
"""

# Cell 1: retain an existing identical n200_ui import cell instead of duplicating it.
import marimo as n200_ui
import json as n200_json
import math as n200_math
import re as n200_re
from pathlib import Path as N200Path


# Cell 2: active generation only; no signed download URLs or credentials.
n200_root = N200Path('/marimo/__marimo__/cache/mpc200_scope5_recovery_20261206_r2')
n200_scope = ('mpc', 'local_ot', 'exp1', 'exp16', 'cg1_a')
n200_models = ('qwen3_vl', 'internvl', 'gpt5')
n200_source_sha256 = '38233e56e54067e178197d12f63ce36a28d84775194968e951cd8d00e1919499'
n200_private_folder_id = '1BVEL9rGQv8RzFz7iGRmYP60Ckr0F6kEZ'


def n200_read(relative, default):
    try:
        return n200_json.loads((n200_root / relative).read_text(encoding='utf8'))
    except (OSError, ValueError):
        return default


def n200_view():
    queue = n200_read('queue_status.json', {})
    progress = n200_read('progressive_status.json', {})
    storage = n200_read('external_storage_receipt.json', {})
    backup = n200_read('backup/last_flush.json', {})
    provider = n200_read('PROVIDER_SESSION.json', {})
    bank = n200_read('cohort/llava_bank.json', {})
    bank_rows = bank.get('rows', [])
    bank_count = len({(r.get('pair_id'), r.get('role')) for r in bank_rows
                      if r.get('status') == 'complete'})
    rows = [
        '# MPC200 · five-method comparison',
        '',
        'MPC · Local OT · Exp1 · Exp16 · H-CG1 A  |  Qwen3-VL · InternVL3 · GPT-5',
        '',
        '200 fixed pairs · 300 attack steps · judge gpt-4o-mini · 3,000 adversarial scores',
        '',
        f"Stage: **{queue.get('stage', 'not started / no current state file')}**",
        f"Panel: {progress.get('milestone', '—')}/200 · independent LLaVA bank: {bank_count}/400",
        f"External storage: {storage.get('status', 'not verified')} · last backup: {backup.get('status', 'none')}",
        f"Session: {provider.get('sandbox_id', 'not recorded')} · provider start: {provider.get('started_unix', '—')}",
        '',
        '| Method | Qwen3-VL scores | InternVL3 scores | GPT-5 scores | Total |',
        '|---|---:|---:|---:|---:|',
    ]
    for method in n200_scope:
        counts = []
        for model in n200_models:
            values = n200_read(f'evaluation/{method}/{model}/rows.json', [])
            valid = {r.get('pair_id') for r in values if r.get('kind') == 'adversarial'
                     and isinstance(r.get('score'), (int, float)) and not isinstance(r.get('score'), bool)
                     and n200_math.isfinite(r['score']) and 0 <= r['score'] <= 1
                     and isinstance(r.get('pair_id'), int) and 0 <= r['pair_id'] < 200}
            counts.append(len(valid))
        rows.append('| ' + method + ' | ' + ' | '.join(f'{n}/200' for n in counts)
                    + f' | {sum(counts)}/600 |')
    rows.extend(['', 'Counts come from the current generation’s raw score rows. Old MPC/CG1 outputs are not included.'])
    return '\n'.join(rows)


def n200_log_tail():
    try:
        folder = n200_root / 'logs'
        paths = [p for p in folder.glob('*.log') if p.is_file()]
        if not paths:
            return 'No current worker log.'
        latest = max(paths, key=lambda p: p.stat().st_mtime)
        with latest.open('rb') as stream:
            stream.seek(max(0, latest.stat().st_size - 3500))
            tail = stream.read().decode('utf8', errors='replace')
    except OSError:
        return 'Worker log is changing; refresh to read it.'
    tail = n200_re.sub(r'sk-[A-Za-z0-9_-]{10,}', '[redacted key]', tail)
    tail = n200_re.sub(r'(?i)(bearer\s+)\S+', r'\1[redacted]', tail)
    tail = n200_re.sub(r'(?i)((?:access_token|refresh_token|id_token|client_secret|authorization|api_key|openai_api_key|open_api_key|code|state|code_verifier)[\"\']?\s*[=:]\s*[\"\']?)[^\s&\"\']+', r'\1[redacted]', tail)
    tail = n200_re.sub(r'https?://\S*(?:oauth|authorize|callback|token)\S*', '[private authorization URL]', tail, flags=n200_re.I)
    return latest.name + '\n' + tail.replace('```', "'''")


def n200_controller_command(phase):
    """Return a guarded command only; this UI helper never starts a process."""
    if phase not in ('initial', 'prepare', 'smoke', 'production'):
        raise ValueError('Unknown reviewed controller phase')
    controller = n200_root / 'fresh_controller/controller.py'
    provider = n200_read('PROVIDER_SESSION.json', {})
    source = n200_read('fresh_source_review.json', {})
    storage = n200_read('external_storage_receipt.json', {})
    if not controller.is_file() or not provider.get('verified') or not provider.get('started_unix'):
        raise RuntimeError('Fresh controller and verified provider session are not ready')
    if source.get('passed') is not True or storage.get('status') != 'verified':
        raise RuntimeError('Reviewed source and external backup are required first')
    if phase == 'production' and n200_read('smoke/independent_review.json', {}).get('passed') is not True:
        raise RuntimeError('Fresh GPU review is required before production')
    return ['python', str(controller), '--root', str(n200_root), '--phase', phase,
            '--session-start-unix', str(provider['started_unix'])]


# Cell 3: render status. Retain a proven current refresh widget if one already exists.
n200_ui.md(n200_view())

# Cell 4: bounded current log, read-only.
n200_ui.md('### Current worker log\n\n```text\n' + n200_log_tail() + '\n```')

# Keep the CURRENT OAuth cell unchanged in the live notebook. Its class, flow,
# PKCE state, callback form, and instantiated mpc200_drive_connection are stateful.
# Keep any current launch control only if it targets n200_root/fresh_controller/controller.py
# and passes the verified actual provider start; never execute it during cleanup.
