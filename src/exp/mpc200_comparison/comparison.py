"""Render coverage and scores; incomplete methods are never ranked as full200."""
import argparse
import json
import math
from pathlib import Path
import statistics


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    models=('qwen3_vl','internvl','gpt5')
    methods=('mpc','local_ot','exp1','exp16','exp15','cg1_a')
    records=[];lines=['| Method | Qwen3-VL n / AvgSim / ASR≥.5 | InternVL3 | GPT-5 | All n/600 | All AvgSim | All ASR≥.5 |',
                      '|---|---|---|---|---|---|---|']
    for method in methods:
        bymodel={};all_scores=[];cells=[]
        for model in models:
            path=a.root/'evaluation'/method/model/'rows.json'
            rows=json.loads(path.read_text()) if path.exists() else []
            scores={r['pair_id']:float(r['score']) for r in rows if r['kind']=='adversarial'}
            if any(not math.isfinite(x) or not 0<=x<=1 for x in scores.values()):
                raise ValueError('Invalid score')
            bymodel[model]=scores;all_scores.extend(scores.values())
            cells.append(f'{len(scores)}/200 / {statistics.fmean(scores.values()):.4f} / {sum(x>=.5 for x in scores.values())/len(scores):.2%}' if scores else '0/200 / — / —')
        complete=len(all_scores)==600 and all(set(v)==set(range(200)) for v in bymodel.values())
        mean=statistics.fmean(all_scores) if complete else None
        asr=sum(x>=.5 for x in all_scores)/600 if complete else None
        records.append(dict(method=method,status='complete' if complete else 'incomplete',valid_scores=len(all_scores),
                            expected_scores=600,average_similarity=mean,asr_ge_05=asr))
        lines.append('| '+' | '.join([method,*cells,f'{len(all_scores)}/600',f'{mean:.4f}' if complete else '—',f'{asr:.2%}' if complete else '—'])+' |')
    (a.root/'comparison.json').write_text(json.dumps(records,indent=2))
    (a.root/'COMPARISON.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
