"""Validate deduplicated GPT5 jobs and atomically publish a completed split run.

Run after the API producer exits. A 200-pair panel need not contain 400 unique
image jobs: image-hash deduplication is intentional in the frozen evaluator.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    root=a.root;source=root/'evaluation/mpc_api/gpt5';destination=root/'evaluation/mpc/gpt5'
    spec=importlib.util.spec_from_file_location('publish_frozen_eval',root/'code/caption_eval.py')
    ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
    protocol_sha=ev.sha_file(root/'code/exp1_osrt_no_ot/vendor/eval_protocol_v32.py')
    runs=ev.load_runs(root/'cohort/mpc_attack_index.json',200,{'MPC_original_n200'},300)
    identity=ev.caption_identity('gpt5',protocol_sha)
    jobs,comparisons=ev.build_jobs(runs,identity,clean_controls=False)
    folder=source if source.exists() else destination
    captions=ev.read_json(folder/'captions.json');scores=ev.read_json(folder/'scores.json')
    ev.validate_captions(captions,jobs)
    if set(captions)!=set(jobs) or any(captions[k].get('status')!='ok' for k in jobs):
        raise ValueError('GPT5 split lacks complete valid deduplicated caption jobs')
    rows=[]
    for comparison in comparisons:
        score_identity=ev.score_identity(comparison,captions,'gpt-4o-mini',protocol_sha)
        key=ev.digest(score_identity);saved=scores.get(key)
        if saved is None or saved.get('identity')!=score_identity:
            raise ValueError('GPT5 split score provenance missing/mismatched')
        rows.append(dict(model='gpt5',**comparison,score=ev.validate_score(saved['score']),score_key=key))
    if len(rows)!=200 or {r['pair_id'] for r in rows}!=set(range(200)):
        raise ValueError('GPT5 split pair coverage incomplete')
    if ev.read_json(folder/'rows.json')!=rows:
        raise ValueError('GPT5 split published rows differ from verified score cache')
    receipt=dict(status='verified',pairs=200,unique_caption_jobs=len(jobs),comparisons=len(comparisons),
                 protocol_sha256=protocol_sha,
                 caption_cache_sha256=ev.sha_file(folder/'captions.json'),
                 score_cache_sha256=ev.sha_file(folder/'scores.json'))
    if destination.exists() and source.exists():
        for name in ('captions.json','scores.json','rows.json'):
            if (source/name).read_bytes()!=(destination/name).read_bytes():
                raise ValueError('Existing canonical GPT5 directory conflicts with split realization')
    elif source.exists():
        destination.parent.mkdir(parents=True,exist_ok=True)
        os.replace(source,destination)
    ev.write_json(root/'evaluation/gpt5_publication_receipt.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
