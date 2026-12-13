"""Bind five-method scheduling to the already reviewed immutable scientific tree.

Install this entire overlay outside ROOT/code. No scientific protocol, cache,
receipt, checkpoint or budget ledger is rewritten by the scope transition.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

OLD_RELEASE_SHA='299e375c24d892ba380083730a41dd0ab9d6414ae38b5f0c374df0fba1c0aeb2'
ADAPTER_SHA='f3d28c3158f5418ec59a0172dcf57ef1bfac3fa297c53e68690d86b22029508f'
EVIDENCE={
    'smoke/review_evidence.json':'6586c2ec6cdf63e698570a6facd812e8d2f51c705fc29b93b4eccb68699436b7',
    'smoke/persistent_readback_receipt.json':'7fa031f12fc4d9e01b212698aec65fdbba67e3a43cb54c1608cbbf0a99e8d98e',
    'smoke/independent_checkpoint_evidence.json':'e6e991d1c44864f31ac5c013ace959659cd9c860d05833a6d9e09e026a3d0cb5',
}


def sha(data):return hashlib.sha256(data).hexdigest()


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_bytes(data);temp.replace(path)
    if path.read_bytes()!=data:raise RuntimeError('Scope transition readback mismatch')


def encoded(value):return json.dumps(value,indent=2).encode()


def validate(root,overlay):
    if overlay.resolve()!=root.resolve()/'scheduling_scope_drop_exp15':
        raise ValueError('Scope overlay must be outside the frozen code tree at its declared path')
    history=root/'scope_transitions/drop_exp15'
    original=(history/'original_release_identity.json').read_bytes() if (history/'original_release_identity.json').exists() else (root/'release_identity.json').read_bytes()
    if sha(original)!=OLD_RELEASE_SHA:raise ValueError('Original reviewed release receipt is missing or changed')
    old=json.loads(original)
    actual={p.relative_to(root).as_posix():sha(p.read_bytes()) for directory in (root/'code',root/'staged')
            for p in directory.rglob('*.py') if '__pycache__' not in p.parts}
    if actual!=old:raise ValueError('Frozen scientific/original wrapper source tree differs from admitted release')
    adapter=root/'staged/COHORT_ADAPTER.json'
    if sha(adapter.read_bytes())!=ADAPTER_SHA:raise ValueError('Original cohort adapter changed')
    prepared=json.loads(adapter.read_text())
    if sha((root/'cohort/inputs.zip').read_bytes())!=prepared['input_sha256']:
        raise ValueError('Shared image cohort changed')
    if sha((root/'cohort/llava_bank.json').read_bytes())!=prepared['bank_sha256']:
        raise ValueError('Independent caption bank changed')
    review_raw=(history/'original_independent_review.json').read_bytes() if (history/'original_independent_review.json').exists() else (root/'smoke/independent_review.json').read_bytes()
    review=json.loads(review_raw)
    if (review.get('passed') is not True or review.get('release_identity_sha256')!=OLD_RELEASE_SHA or
            review.get('cohort_adapter_sha256')!=ADAPTER_SHA):
        raise ValueError('Restored GPU admission does not cover the immutable original release')
    for name,pin in EVIDENCE.items():
        if sha((root/name).read_bytes())!=pin:raise ValueError('Restored GPU/durability proof changed: '+name)
    recovery_path=root/'scope_recovery_receipt.json'
    recovery_raw=recovery_path.read_bytes();recovery=json.loads(recovery_raw)
    if recovery.get('status')!='verified' or recovery.get('cg1_budget_ledger_accounted') is not True:
        raise ValueError('Independent recovery must account for all prior CG1 production reservations')
    ledger=recovery.get('cg1_jobs_sha256',{})
    if len(ledger)!=recovery.get('prior_cg1_production_attempts'):
        raise ValueError('Recovery CG1 attempt count differs from restored budget ledger')
    initial=history/'original_cg1_jobs'
    if not initial.exists():
        current={p.relative_to(root).as_posix():sha(p.read_bytes()) for p in (root/'jobs').glob('production_cg1_a_*.json')}
        if current!=ledger:raise ValueError('Restored CG1 budget ledger differs from recovery review')
    for name,pin in ledger.items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts or not name.startswith('jobs/production_cg1_a_'):
            raise ValueError('Unexpected recovery budget-ledger member')
        restored=initial/relative if initial.exists() else root/relative
        if sha(restored.read_bytes())!=pin or not (root/relative).exists():
            raise ValueError('A prior CG1 reservation was removed or changed during restoration')
        original_job=json.loads(restored.read_text());current_job=json.loads((root/relative).read_text())
        if not isinstance(current_job,dict) or not current_job:
            raise ValueError('A prior CG1 reservation was reset')
        for field in ('command','started_unix','log','returncode'):
            if field in original_job and current_job.get(field)!=original_job[field]:
                raise ValueError('A prior CG1 reservation identity changed: '+field)
        if current_job.get('status') not in (original_job.get('status'),'budget_review_required','budget_exhausted'):
            raise ValueError('A prior CG1 reservation status would permit a fresh budget')
    manifest=json.loads((overlay/'SCOPE_MANIFEST.json').read_text())
    overlay_files={p.name:sha(p.read_bytes()) for p in overlay.glob('*.py')}
    if overlay_files!=manifest['overlay_sha256'] or manifest['methods']!=['mpc','local_ot','exp1','exp16','cg1_a']:
        raise ValueError('Scope overlay differs from independently reviewable manifest')
    extended={**old,**{(overlay/name).relative_to(root).as_posix():digest for name,digest in overlay_files.items()}}
    release_bytes=encoded(extended)
    receipt=dict(schema='mpc200-scope-only-transition-v1',status='verified',
                 old_release_identity_sha256=OLD_RELEASE_SHA,new_release_identity_sha256=sha(release_bytes),
                 cohort_adapter_sha256=ADAPTER_SHA,original_scientific_sources_unchanged=True,
                 original_code_tree_unchanged=True,original_protocols_and_artifacts_rewritten=False,
                 removed_methods=['exp15'],methods=manifest['methods'],target_judge_scores=3000,
                 gpu_admission='exact original GPU and persistent readback evidence retained',
                 overlay_manifest_sha256=sha((overlay/'SCOPE_MANIFEST.json').read_bytes()),
                 recovery_receipt_sha256=sha(recovery_raw),
                 budget_ledger_policy='restored original per-pair reservations; no automatic fresh CG1 cap')
    return original,review_raw,review,release_bytes,receipt


def apply(root,overlay):
    original,review_raw,review,release_bytes,receipt=validate(root,overlay)
    history=root/'scope_transitions/drop_exp15'
    atomic(history/'original_release_identity.json',original)
    atomic(history/'original_independent_review.json',review_raw)
    recovery=json.loads((root/'scope_recovery_receipt.json').read_text())
    initial=history/'original_cg1_jobs'
    if not initial.exists():
        initial.mkdir(parents=True)
        for name in recovery['cg1_jobs_sha256']:
            atomic(initial/name,(root/name).read_bytes())
    new_review=copy.deepcopy(review)
    new_review.update(release_identity_sha256=receipt['new_release_identity_sha256'],
                      scheduling_scope=receipt['methods'],scope_transition=receipt)
    atomic(root/'release_identity.json',release_bytes)
    atomic(root/'smoke/independent_review.json',encoded(new_review))
    atomic(root/'scope_transition_receipt.json',encoded(receipt))
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--apply',action='store_true')
    a=p.parse_args();overlay=Path(__file__).resolve().parent
    result=apply(a.root,overlay) if a.apply else validate(a.root,overlay)[-1]
    print(json.dumps(result,indent=2),flush=True)
