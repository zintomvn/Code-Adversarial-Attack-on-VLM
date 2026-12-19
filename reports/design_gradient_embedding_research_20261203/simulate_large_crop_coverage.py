"""Geometry-only control using logged crop dimensions; no encoder/attack imports."""
from pathlib import Path
import json
import numpy as np

ROOT=Path('C:/Users/Mario/Documents/ResearchReports/osrt_exp12_14_20261203/raw_results/production/E14_OSRT_unit_step_600')
OUT=Path(__file__).resolve().parent


def stats(counts,first,steps):
    center=np.zeros((224,224),bool);center[56:168,56:168]=True
    border=np.ones((224,224),bool);border[16:-16,16:-16]=False
    corner=np.zeros((224,224),bool)
    for y in(0,208):
        for x in(0,208):corner[y:y+16,x:x+16]=True
    found=first[first>0]
    return dict(mean_view_inclusion_fraction=float(counts.mean()/(5*steps)),
        center112=float(counts[center].mean()/(5*steps)),border16=float(counts[border].mean()/(5*steps)),
        corners16=float(counts[corner].mean()/(5*steps)),never_seen_fraction=float((first==0).mean()),
        first_hit_step_median=float(np.median(found)),first_hit_step_p95=float(np.quantile(found,.95)),
        first_hit_step_max=int(found.max()),seen_after_step1=float(((first>0)&(first<=1)).mean()),
        seen_after_step10=float(((first>0)&(first<=10)).mean()),seen_after_step50=float(((first>0)&(first<=50)).mean()))


def main():
    pairs=[]
    for path in sorted(ROOT.rglob('trajectory.jsonl')):
        rows=[json.loads(x)for x in path.read_bytes().splitlines()]
        for horizon in(300,600):
            old=np.zeros((224,224),np.int32);new=old.copy();fo=old.copy();fn=old.copy();old_union=[];new_union=[]
            for r in rows[:horizon]:
                step=r['step'];_,y,x,h,w=r['views'][0]['source_box'];old[y:y+h,x:x+w]+=5
                fo[y:y+h,x:x+w]=np.where(fo[y:y+h,x:x+w]==0,step,fo[y:y+h,x:x+w])
                seen=np.zeros_like(old,dtype=bool)
                for yy,xx in((0,0),(0,224-w),(224-h,0),(224-h,224-w),((224-h)//2,(224-w)//2)):
                    new[yy:yy+h,xx:xx+w]+=1;seen[yy:yy+h,xx:xx+w]=True
                fn[(fn==0)&seen]=step;old_union.append(h*w/224**2);new_union.append(float(seen.mean()))
            pairs.append(dict(pair_id=rows[0]['pair_id'],horizon=horizon,historical_same_crop=stats(old,fo,horizon),
                candidate_five_large_placements=stats(new,fn,horizon),mean_per_step_historical_union=float(np.mean(old_union)),
                mean_per_step_candidate_union=float(np.mean(new_union))))
    summaries={}
    for h in(300,600):
        pp=[p for p in pairs if p['horizon']==h]
        summaries[str(h)]={mode:{k:float(np.mean([p[mode][k]for p in pp]))for k in pp[0][mode]}for mode in('historical_same_crop','candidate_five_large_placements')}
        summaries[str(h)]['union']={mode:float(np.mean([p[mode]for p in pp]))for mode in('mean_per_step_historical_union','mean_per_step_candidate_union')}
    output=dict(scope='Counterfactual geometric exposure only; unchanged logged h/w, five placements instead of five copies of one crop. No model execution, gradient/semantic/transfer claim.',
        candidate_positions='four corners plus floor-centered crop; all five keep each step logged h/w',
        mean_view_support_is_not_uniform='Center can remain more exposed because large crops overlap there.',summaries=summaries,pairs=pairs)
    (OUT/'large_crop_coverage_simulation.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
